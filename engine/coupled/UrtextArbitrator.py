from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from engine.coupled.AcousticGrayZoneOracle import _queryTargetMagnitude, _resolveTranskunTimeScale
from engine.coupled.StateTensor import normalizeCalibratedS0
from engine.coupled.ScoreMotifGraph import ScoreMotifGraph, buildScoreMotifGraph
from engine.coupled.UrtextIdiomPriors import (  # noqa: F401
    IDIOM_PRIOR_TABLE,
    _BARLINE_ANTICIPATION_SEC,
    _RAW_PRIORS,
    IdiomPriorTuple,
    UrtextArbitrationResult,
    UrtextEditRecord,
    _accompanimentChroma,
    _BarIndex,
    _blendSequentialityIntoPriors,
    _clusterBarHandSlots,
    _computeSequentialityWithCache,
    _groupValidNotesByBar,
    _indexBarHands,
    _isOddMeter,
    _resolveBaseIdiomPrior,
    _resolveMotifBeatsPerBar,
    computeBarBounds,
    computeSequentialityPrior,
    resolveIdiomPriors,
)
from engine.Schema import CandidateNoteGraph, NoteEvent

if TYPE_CHECKING:
    from engine.conductor.RoutingPolicy import FeatureRoutingPlan
    from engine.dna.DNASolver import SongDNAProfile

LOG_PRIOR_ODDS, WITNESS_LOG_BF_PER_BAR, WITNESS_BF_CAP_BARS = -6.50, 3.48, 4
MIN_LOG_ODDS_NATS, MIN_MONO_FRAC, MIN_SEQ_SIM, MIN_ACC_CHROMA_COS = 3.89, 0.88, 0.90, 0.75
MAX_DT_ON_SEC, MAX_IOI_ON_FRAC, MAX_DT_OFF_SEC = 0.012, 0.22, 0.025
MIN_WITNESSES, MAX_PIECE_CLUSTER_RATE, MAX_GLOBAL_EDIT_FRAC = 2, 0.015, 0.02
MAX_IDIOM_RHO_VERT, MAX_IDIOM_RHO_IMP, MAX_IDIOM_RHO_ODD = 0.30, 0.40, 0.50
_MAX_TRANSPOSE_ST, _TRANSKUN_HOP_SEC = 36, 1024.0 / 44100.0


def _accompanimentMatches(accM: np.ndarray, accPeer: np.ndarray, deltaP: int) -> bool:
    hasM, hasP = float(np.linalg.norm(accM)) > 1e-6, float(np.linalg.norm(accPeer)) > 1e-6
    if not hasM and not hasP:
        return True
    if hasM != hasP:
        return False
    return float(np.dot(np.roll(accM, deltaP % 12), accPeer)) >= MIN_ACC_CHROMA_COS


def _backtrackSlotMapping(choice: list[list[int]], lSrc: int, lDst: int, candIdx: int) -> tuple[list[tuple[int, int]], int] | None:
    mapping, dstCandIdx, r, j = [], -1, lSrc, lDst
    while r > 0 and j > 0:
        ch = choice[r][j]
        if ch == 3:
            mapping.append((r - 1, j - 1))
            if r - 1 == candIdx:
                dstCandIdx = j - 1
            r -= 1
            j -= 1
        elif ch == 1:
            r -= 1
        else:
            j -= 1
    mapping.reverse()
    return (mapping, dstCandIdx) if dstCandIdx >= 0 else None


def _dpNearestTimeMapping(
    srcRel: list[float], dstRel: list[float], candIdx: int, maxTol: float,
) -> tuple[list[tuple[int, int]], int] | None:
    lSrc, lDst = len(srcRel), len(dstRel)
    dp: list[list[tuple[int, float]]] = [[(0, 0.0)] * (lDst + 1) for _ in range(lSrc + 1)]
    choice: list[list[int]] = [[0] * (lDst + 1) for _ in range(lSrc + 1)]
    for r in range(1, lSrc + 1):
        for j in range(1, lDst + 1):
            best, ch = dp[r - 1][j], 1
            if dp[r][j - 1] > best:
                best, ch = dp[r][j - 1], 2
            err = abs(srcRel[r - 1] - dstRel[j - 1])
            if err <= maxTol:
                cand = (dp[r - 1][j - 1][0] + 1, dp[r - 1][j - 1][1] - err)
                if cand > best:
                    best, ch = cand, 3
            dp[r][j], choice[r][j] = best, ch
    return _backtrackSlotMapping(choice, lSrc, lDst, candIdx)


def _buildSlotMapping(
    lSrc: int, lDst: int, candIdx: int,
    srcRelTimes: list[float] | None = None, dstRelTimes: list[float] | None = None,
) -> tuple[list[tuple[int, int]], int] | None:
    if lSrc < 4 or lDst < 4 or abs(lSrc - lDst) > 2:
        return None
    if srcRelTimes is not None and dstRelTimes is not None and len(srcRelTimes) == lSrc and len(dstRelTimes) == lDst:
        maxTol = 0.20 if lSrc == lDst else min(0.14, 0.78 / float(max(lSrc, lDst)))
        return _dpNearestTimeMapping(srcRelTimes, dstRelTimes, candIdx, maxTol)
    if lSrc == lDst:
        return [(r, r) for r in range(lSrc)], candIdx
    srcSynth = [(r + 0.5) / float(lSrc) for r in range(lSrc)]
    dstSynth = [(j + 0.5) / float(lDst) for j in range(lDst)]
    return _dpNearestTimeMapping(srcSynth, dstSynth, candIdx, 0.52 / float(max(lSrc, lDst)))


def _slotRelTimes(slots: list[list[int]], notes: list[NoteEvent], barSpan: tuple[float, float] | None) -> list[float] | None:
    if barSpan is None:
        return None
    dur = max(0.05, float(barSpan[1]) - float(barSpan[0]))
    return [(float(notes[sl[0]].onsetSec) - float(barSpan[0])) / dur for sl in slots]


def _alignPeerSlots(
    srcSlots: list[list[int]], dstSlots: list[list[int]], candIdx: int, notes: list[NoteEvent],
    srcBarSpan: tuple[float, float] | None = None, dstBarSpan: tuple[float, float] | None = None,
) -> tuple[int, int] | None:
    built = _buildSlotMapping(
        len(srcSlots), len(dstSlots), candIdx,
        _slotRelTimes(srcSlots, notes, srcBarSpan), _slotRelTimes(dstSlots, notes, dstBarSpan),
    )
    if built is None:
        return None
    mapping, dstCandIdx = built
    diffs = [
        dp for r, j in mapping
        if r != candIdx and len(srcSlots[r]) == 1 and len(dstSlots[j]) == 1
        and -_MAX_TRANSPOSE_ST <= (dp := notes[dstSlots[j][0]].midiPitch - notes[srcSlots[r][0]].midiPitch) <= _MAX_TRANSPOSE_ST
    ]
    if not diffs:
        return None
    deltaP = Counter(diffs).most_common(1)[0][0]
    return (deltaP, dstCandIdx) if (sum(1 for dp in diffs if dp == deltaP) / float(max(1, len(srcSlots) - 1))) >= MIN_SEQ_SIM else None


def _candidatePeersFromMotifGraph(motifGraph: ScoreMotifGraph, measureNum: int) -> list[int]:
    rawPeers = list(motifGraph.candidateBarsForMeasure(measureNum, minSeparation=1, earlierOnly=False, maxCandidates=64))
    peers, seen = [], {measureNum}
    for pm in rawPeers:
        if pm not in seen:
            seen.add(pm)
            peers.append(pm)
    if len(peers) < 16 and motifGraph.nMeasures > 1 and motifGraph.barChroma.shape[0] == motifGraph.nMeasures:
        mat = motifGraph.barChroma.astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        if float(norms[measureNum - 1, 0]) > 1e-4:
            matNorm = np.divide(mat, np.maximum(norms, 1e-9))
            cur = matNorm[measureNum - 1]
            bestCos = np.max(np.stack([matNorm @ np.roll(cur, sh) for sh in range(12)], axis=0), axis=0)
            bestCos[measureNum - 1] = -1.0
            for idx in np.argsort(-bestCos)[:32]:
                candM = int(idx) + 1
                if candM not in seen and float(bestCos[idx]) >= 0.78:
                    seen.add(candM)
                    peers.append(candM)
    return peers


def _collectPeerVotes(
    mNum: int, slotIdx: int, handId: str, pA: int, pB: int, peerBars: list[int],
    handSlotsByBar: dict[tuple[int, str], list[list[int]]], accByBarHand: dict[tuple[int, str], np.ndarray],
    notes: list[NoteEvent], boundsByBar: dict[int, tuple[float, float]] | None = None,
) -> tuple[dict[int, list[int]], int]:
    srcSlots, accM = handSlotsByBar[(mNum, handId)], accByBarHand[(mNum, handId)]
    srcSpan = boundsByBar.get(mNum) if boundsByBar is not None else None
    votes: dict[int, list[int]] = {pA: [], pB: []}
    nContra, seenPeers = 0, {mNum}
    for peerM in peerBars:
        if peerM in seenPeers:
            continue
        seenPeers.add(peerM)
        dstSlots = handSlotsByBar.get((peerM, handId))
        if not dstSlots:
            continue
        dstSpan = boundsByBar.get(peerM) if boundsByBar is not None else None
        aligned = _alignPeerSlots(srcSlots, dstSlots, slotIdx, notes, srcBarSpan=srcSpan, dstBarSpan=dstSpan)
        if aligned is None or not _accompanimentMatches(accM, accByBarHand[(peerM, handId)], aligned[0]):
            continue
        deltaP, dstIdx = aligned
        dstSlot = dstSlots[dstIdx]
        if len(dstSlot) >= 2:
            nContra += 1
        elif len(dstSlot) == 1 and (onlyP := notes[dstSlot[0]].midiPitch - deltaP) in votes:
            votes[onlyP].append(peerM)
    return votes, nContra


def _queryFrameS0AtPitch(stateTensor: Any, midiPitch: int, onsetSec: float) -> float | None:
    s0 = getattr(stateTensor, "transkunFrameS0", None) if stateTensor is not None else None
    pIdx = int(midiPitch) - 21
    if s0 is None or getattr(s0, "ndim", 0) != 2 or s0.shape[1] == 0 or not (0 <= pIdx < s0.shape[0]):
        return None
    rawHop = float(getattr(stateTensor, "transkunHopSec", _TRANSKUN_HOP_SEC) or _TRANSKUN_HOP_SEC)
    hop = rawHop if (math.isfinite(rawHop) and rawHop > 0.0) else _TRANSKUN_HOP_SEC
    fCenter = int(round((float(onsetSec) * _resolveTranskunTimeScale(stateTensor)) / hop))
    lo, hi = max(0, fCenter - 2), min(int(s0.shape[1]), fCenter + 3)
    if lo >= hi:
        return None
    val = float(np.max(s0[pIdx, lo:hi]))
    return normalizeCalibratedS0(val, stateTensor) if math.isfinite(val) else None


def _passesHotDbGuard(nDrop: NoteEvent, nKeep: NoteEvent, hotDb: Any) -> bool:
    if hotDb is None:
        return True
    if hasattr(hotDb, "queryPitchWindow"):
        dropDb = float(hotDb.queryPitchWindow(nDrop.midiPitch, nDrop.onsetSec, nDrop.offsetSec))
        keepDb = float(hotDb.queryPitchWindow(nKeep.midiPitch, nKeep.onsetSec, nKeep.offsetSec))
        return not (math.isfinite(dropDb + keepDb) and dropDb > -25.0 and dropDb >= keepDb - 1.5)
    if not (hasattr(hotDb, "pitchTonalMetrics") and hasattr(hotDb, "pitchMagH1")):
        return True
    dropCoh, dropSnr, _ = hotDb.pitchTonalMetrics(nDrop.midiPitch, nDrop.onsetSec, nDrop.offsetSec)
    dropMag, _ = _queryTargetMagnitude(hotDb, nDrop.midiPitch, nDrop.onsetSec, nDrop.offsetSec)
    keepMag, _ = _queryTargetMagnitude(hotDb, nKeep.midiPitch, nKeep.onsetSec, nKeep.offsetSec)
    if dropMag is None or keepMag is None or not math.isfinite(dropCoh + dropSnr):
        return True
    return not (dropSnr >= 6.0 and dropCoh >= 0.45 and dropMag > 0.0 and dropMag >= 0.70 * keepMag)


def _isStronglyConfirmedDropNote(nDrop: NoteEvent, nKeep: NoteEvent) -> bool:
    if nDrop.velocity >= 105 and nDrop.velocity >= nKeep.velocity + 15 and nDrop.confidence >= 0.95:
        return True
    return nDrop.confidence >= 0.99 and nKeep.confidence < 0.70


def _passesAcousticDeleteGuard(nDrop: NoteEvent, nKeep: NoteEvent, stateTensor: Any = None, hotDb: Any = None) -> bool:
    """Veto deletion of acoustically prominent/confirmed notes (Dual-Evidence protection)."""
    if _isStronglyConfirmedDropNote(nDrop, nKeep):
        return False
    s0Drop = _queryFrameS0AtPitch(stateTensor, nDrop.midiPitch, nDrop.onsetSec)
    s0Keep = _queryFrameS0AtPitch(stateTensor, nKeep.midiPitch, nKeep.onsetSec) if s0Drop is not None else None
    s0Veto = s0Drop is not None and s0Drop >= 3.0 and (s0Keep is None or s0Drop >= s0Keep - 0.5)
    hotChecked = hotDb is not None
    hotVeto = hotChecked and not _passesHotDbGuard(nDrop, nKeep, hotDb)
    if s0Drop is not None and hotChecked:
        return not (s0Veto and hotVeto)
    return not (s0Veto or hotVeto)


def _idiomAllowsSplitKeyDelete(priors: IdiomPriorTuple) -> bool:
    return priors.rhoVert < MAX_IDIOM_RHO_VERT and priors.rhoImp < MAX_IDIOM_RHO_IMP and priors.rhoOdd < MAX_IDIOM_RHO_ODD


def _computeSplitKeyLogOdds(
    witnessCount: int, absDp: int, dtOn: float, dtOff: float, priors: IdiomPriorTuple,
) -> float:
    phiPhys = 1.25 * max(0.0, 1.0 - dtOn / MAX_DT_ON_SEC) + 0.95 * max(0.0, 1.0 - dtOff / MAX_DT_OFF_SEC) + (0.25 if absDp == 1 else 0.10)
    rv = max(1e-4, min(0.999, priors.rhoVert))
    return LOG_PRIOR_ODDS + min(witnessCount, WITNESS_BF_CAP_BARS) * WITNESS_LOG_BF_PER_BAR + phiPhys + min(2.5, math.log((1.0 - rv) / rv)) - 4.5 * priors.rhoImp - 4.0 * priors.rhoOdd - 4.0 * max(0.0, rv - 0.18)


def _passesSplitKeyPairTiming(absDp: int, dtOn: float, dtOff: float, localIoi: float) -> bool:
    if not (math.isfinite(dtOn) and math.isfinite(dtOff)):
        return False
    return absDp in (1, 2) and dtOn <= min(MAX_DT_ON_SEC, MAX_IOI_ON_FRAC * localIoi) and dtOff <= MAX_DT_OFF_SEC


def _evaluateCandidateSlot(
    mNum: int, slotIdx: int, handId: str, pairIdxs: list[int], monoFrac: float, localIoi: float,
    handSlotsByBar: dict[tuple[int, str], list[list[int]]], accByBarHand: dict[tuple[int, str], np.ndarray],
    peerBars: list[int], notes: list[NoteEvent], priors: IdiomPriorTuple, pieceClusterRate: float,
    boundsByBar: dict[int, tuple[float, float]] | None = None, stateTensor: Any = None, hotDb: Any = None,
) -> tuple[UrtextEditRecord, int, int] | None:
    iA, iB = pairIdxs
    nA, nB = notes[iA], notes[iB]
    absDp, dtOn, dtOff = abs(nA.midiPitch - nB.midiPitch), abs(nA.onsetSec - nB.onsetSec), abs(nA.offsetSec - nB.offsetSec)
    if not _passesSplitKeyPairTiming(absDp, dtOn, dtOff, localIoi):
        return None
    votes, nContra = _collectPeerVotes(
        mNum, slotIdx, handId, nA.midiPitch, nB.midiPitch, peerBars, handSlotsByBar, accByBarHand, notes, boundsByBar=boundsByBar,
    )
    activeVotes = [(p, sorted(bars)) for p, bars in votes.items() if bars]
    if nContra >= 1 or len(activeVotes) != 1 or len(activeVotes[0][1]) < MIN_WITNESSES:
        return None
    keptPitch, witnessBars = activeVotes[0]
    dropIdx, keepIdx = (iB, iA) if keptPitch == nA.midiPitch else (iA, iB)
    nDrop, nKeep = notes[dropIdx], notes[keepIdx]
    if not _passesAcousticDeleteGuard(nDrop, nKeep, stateTensor=stateTensor, hotDb=hotDb):
        return None
    logOdds = _computeSplitKeyLogOdds(len(witnessBars), absDp, dtOn, dtOff, priors)
    if logOdds < MIN_LOG_ODDS_NATS:
        return None
    safeOn = round(max(0.0, float(nDrop.onsetSec)), 4)
    safeOff = round(max(safeOn + 1e-4, float(nDrop.offsetSec)), 4)
    rec = UrtextEditRecord(
        measure=mNum, slotIndex=slotIdx, instrumentId=handId, droppedPitch=nDrop.midiPitch, keptPitch=keptPitch,
        onsetSec=safeOn, offsetSec=safeOff, dtOnMs=round(dtOn * 1000.0, 2), dtOffMs=round(dtOff * 1000.0, 2),
        localMonophony=round(monoFrac, 4), witnessCount=len(witnessBars), witnessBars=witnessBars, contraCount=nContra,
        pieceClusterRate=round(pieceClusterRate, 5), logOddsNats=round(logOdds, 3),
        posteriorProb=round(1.0 / (1.0 + math.exp(-min(40.0, logOdds))), 5),
    )
    return rec, dropIdx, keepIdx


def _scanCandidateEdits(
    barIndex: _BarIndex, mGraph: ScoreMotifGraph, notes: list[NoteEvent], priors: IdiomPriorTuple,
    pieceRate: float, boundsByBar: dict[int, tuple[float, float]], stateTensor: Any = None, hotDb: Any = None,
) -> list[tuple[UrtextEditRecord, int, int]]:
    handSlots, handIoi, accByBarHand, totSlots, totM2 = barIndex
    if not _idiomAllowsSplitKeyDelete(priors) or totSlots < 4:
        return []
    if (max(0, totM2 - 1) / float(max(1, totSlots - 1))) > MAX_PIECE_CLUSTER_RATE:
        return []
    candidates: list[tuple[UrtextEditRecord, int, int]] = []
    peerCache: dict[int, list[int]] = {}
    for (mNum, handId), slots in sorted(handSlots.items()):
        if len(slots) < 4:
            continue
        monoFrac = sum(1 for sl in slots if len(sl) == 1) / float(len(slots))
        if monoFrac < MIN_MONO_FRAC:
            continue
        for sIdx, sl in enumerate(slots):
            if len(sl) != 2 or notes[sl[0]].midiPitch == notes[sl[1]].midiPitch:
                continue
            peers = peerCache.setdefault(mNum, _candidatePeersFromMotifGraph(mGraph, mNum))
            res = _evaluateCandidateSlot(
                mNum, sIdx, handId, sl, monoFrac, handIoi[(mNum, handId)], handSlots, accByBarHand,
                peers, notes, priors, pieceRate, boundsByBar=boundsByBar, stateTensor=stateTensor, hotDb=hotDb,
            )
            if res is not None:
                candidates.append(res)
    return candidates


def arbitrateUrtextGraph(
    graph: CandidateNoteGraph, routingPlan: "FeatureRoutingPlan",
    songDna: "SongDNAProfile | None" = None, motifGraph: ScoreMotifGraph | None = None, styleOverride: str | None = None,
    *, stateTensor: Any = None, hotDb: Any = None,
) -> UrtextArbitrationResult:
    """Run Stage-1A 6-Gate Hard Abstention Urtext Arbitrator (strictly dispatched on `primaryArchetype`)."""
    mode, arch = getattr(routingPlan, "urtextArbitratorMode", "off"), routingPlan.primaryArchetype
    basePrior = _resolveBaseIdiomPrior(songDna, styleOverride)
    if mode != "single_instrument" or arch != "hammered_plucked_poly" or not graph.notes:
        return UrtextArbitrationResult(applied=False, archetype=arch, mode=mode, idiomPriors=basePrior)
    bounds = computeBarBounds(graph)
    bpb = _resolveMotifBeatsPerBar(graph)
    mGraph = motifGraph if (motifGraph is not None and motifGraph.nMeasures == len(bounds)) else buildScoreMotifGraph(graph.notes, len(bounds), graph.beatTimesSec, graph.tempoBpm, bpb)
    barIndex = _indexBarHands(graph.notes, bounds)
    _, _, _, totSlots, totM2 = barIndex
    priors = _blendSequentialityIntoPriors(basePrior, graph, mGraph, bounds=bounds, barIndex=barIndex)
    pieceRate = round(totM2 / float(max(1, totSlots)), 5)
    boundsByBar = {m: (t0, t1) for m, t0, t1 in bounds}
    cands = _scanCandidateEdits(barIndex, mGraph, graph.notes, priors, pieceRate, boundsByBar, stateTensor=stateTensor, hotDb=hotDb)
    maxEdits = int(math.floor(MAX_GLOBAL_EDIT_FRAC * len(graph.notes)))
    if not cands or maxEdits <= 0:
        return UrtextArbitrationResult(applied=True, archetype=arch, mode=mode, idiomPriors=priors, pieceClusterRate=pieceRate)
    cands.sort(key=lambda c: (-c[0].logOddsNats, c[0].measure, c[0].onsetSec, c[0].droppedPitch))
    chosen = sorted(cands[:maxEdits], key=lambda c: (c[0].measure, c[0].onsetSec, c[0].droppedPitch, c[0].action))
    return UrtextArbitrationResult(
        applied=True, archetype=arch, mode=mode, idiomPriors=priors, pieceClusterRate=pieceRate,
        edits=[c[0] for c in chosen], removedNoteIndices=[c[1] for c in chosen], keptNoteIndices=[c[2] for c in chosen],
    )
