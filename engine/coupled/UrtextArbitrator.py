from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import Field

from engine.coupled.AcousticGrayZoneOracle import _queryTargetMagnitude, _tuningTimeScale
from engine.coupled.ScoreMotifGraph import ScoreMotifGraph, buildScoreMotifGraph
from engine.Schema import CamelModel, CandidateNoteGraph, FrozenCamelModel, NoteEvent
from engine.structure.BarGridSSOT import beatsPerBarForMeter, canonicalBarBoundsFromGraph, resolveBeatStepForMeter

if TYPE_CHECKING:
    from engine.conductor.RoutingPolicy import FeatureRoutingPlan
    from engine.dna.DNASolver import SongDNAProfile

LOG_PRIOR_ODDS, WITNESS_LOG_BF_PER_BAR, WITNESS_BF_CAP_BARS = -6.50, 3.48, 4
MIN_LOG_ODDS_NATS, MIN_MONO_FRAC, MIN_SEQ_SIM, MIN_ACC_CHROMA_COS = 3.89, 0.88, 0.90, 0.75
MAX_DT_ON_SEC, MAX_IOI_ON_FRAC, MAX_DT_OFF_SEC = 0.012, 0.22, 0.025
MIN_WITNESSES, MAX_PIECE_CLUSTER_RATE, MAX_GLOBAL_EDIT_FRAC = 2, 0.015, 0.02
MAX_IDIOM_RHO_VERT, MAX_IDIOM_RHO_IMP, MAX_IDIOM_RHO_ODD = 0.30, 0.40, 0.50
_MAX_TRANSPOSE_ST, _BARLINE_ANTICIPATION_SEC, _TRANSKUN_HOP_SEC = 36, 0.025, 1024.0 / 44100.0


class IdiomPriorTuple(FrozenCamelModel):
    """4 decoupled idiomatic priors (`rhoVert`, `rhoMel`, `rhoImp`, `rhoOdd`) in `[0, 1]^4`."""
    rhoVert: float = Field(ge=0.0, le=1.0)
    rhoMel: float = Field(ge=0.0, le=1.0)
    rhoImp: float = Field(ge=0.0, le=1.0)
    rhoOdd: float = Field(ge=0.0, le=1.0)


_RAW_PRIORS: dict[str, tuple[float, float, float, float]] = {
    "bach": (0.04, 0.18, 0.02, 0.02), "mozart": (0.03, 0.15, 0.02, 0.02), "chopin": (0.06, 0.45, 0.04, 0.04),
    "liszt": (0.08, 0.55, 0.05, 0.05), "mahler": (0.12, 0.58, 0.05, 0.08), "extended_modern": (0.38, 0.72, 0.15, 0.30),
    "jazz_bebop": (0.35, 0.75, 0.85, 0.12), "jazz_modal": (0.42, 0.68, 0.82, 0.20), "jazz_free": (0.65, 0.88, 0.95, 0.45),
    "prog_metal": (0.35, 0.65, 0.25, 0.85), "bartok_cluster": (0.58, 0.70, 0.10, 0.45), "atonal_serial": (0.62, 0.90, 0.12, 0.35),
    "unknown": (0.10, 0.35, 0.10, 0.10),
}
IDIOM_PRIOR_TABLE: dict[str, IdiomPriorTuple] = {
    k: IdiomPriorTuple(rhoVert=v[0], rhoMel=v[1], rhoImp=v[2], rhoOdd=v[3]) for k, v in _RAW_PRIORS.items()
}


class UrtextEditRecord(CamelModel):
    """Single verified Stage-1A Urtext edit emitted into deterministic `UrtextDiff.json`."""
    measure: int = Field(ge=1)
    slotIndex: int = Field(ge=0)
    instrumentId: str
    action: Literal["delete_split_key"] = "delete_split_key"
    droppedPitch: int = Field(ge=21, le=108)
    keptPitch: int = Field(ge=21, le=108)
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    dtOnMs: float = Field(ge=0.0)
    dtOffMs: float = Field(ge=0.0)
    localMonophony: float = Field(ge=0.0, le=1.0)
    witnessCount: int = Field(ge=0)
    witnessBars: list[int] = Field(default_factory=list)
    contraCount: int = Field(default=0, ge=0)
    pieceClusterRate: float = Field(ge=0.0, le=1.0)
    logOddsNats: float
    posteriorProb: float = Field(ge=0.0, le=1.0)


class UrtextArbitrationResult(CamelModel):
    """Complete Stage-1A 6-Gate Urtext Arbitration decision ledger."""
    applied: bool = False
    archetype: str = "hammered_plucked_poly"
    mode: str = "off"
    idiomPriors: IdiomPriorTuple = Field(default_factory=lambda: IDIOM_PRIOR_TABLE["unknown"])
    pieceClusterRate: float = 0.0
    edits: list[UrtextEditRecord] = Field(default_factory=list)
    removedNoteIndices: list[int] = Field(default_factory=list)
    keptNoteIndices: list[int] = Field(default_factory=list)


_BarIndex = tuple[dict[tuple[int, str], list[list[int]]], dict[tuple[int, str], float], dict[tuple[int, str], np.ndarray], int, int]


def _isOddMeter(timeSigNum: int, timeSigDen: int) -> bool:
    """Return True for irregular/additive meters (5/4, 7/8, 15/8, 5/16) and False for standard binary/compound meters."""
    beatsPerBarForMeter(timeSigNum, timeSigDen)
    num, den = int(timeSigNum), int(timeSigDen)
    if num in (1, 2, 3, 4) or (num == 8 and den == 8):
        return False
    return not (den in (4, 8, 16) and num in (6, 9, 12))


def _resolveMotifBeatsPerBar(graph: CandidateNoteGraph) -> int:
    spb = 60.0 / max(20.0, float(graph.tempoBpm))
    step = resolveBeatStepForMeter(int(graph.timeSigNum), int(graph.timeSigDen), graph.beatTimesSec, spb, None)
    return max(1, int(round(step)))


def computeBarBounds(graph: CandidateNoteGraph) -> list[tuple[int, float, float]]:
    """Compute exact 1-based `(measureNumber, startSec, endSec)` spans via `BarGridSSOT`."""
    maxNoteEnd = max((float(n.offsetSec) for n in graph.notes if math.isfinite(float(n.offsetSec))), default=0.0)
    return canonicalBarBoundsFromGraph(graph, minDurationSec=maxNoteEnd)


def _computeSequentialityWithCache(
    graph: CandidateNoteGraph,
    motifGraph: ScoreMotifGraph | None = None,
    bounds: list[tuple[int, float, float]] | None = None,
    barIndex: _BarIndex | None = None,
) -> dict[str, float]:
    oddMeter = 1.0 if _isOddMeter(graph.timeSigNum, graph.timeSigDen) else 0.0
    if not graph.notes:
        return {"motifRepeatFrac": 0.0, "oddMeterFrac": oddMeter, "verticalClusterRate": 0.0, "pcEntropy": 0.0}
    pcs = np.bincount([n.midiPitch % 12 for n in graph.notes], minlength=12).astype(np.float64)
    probs = pcs / max(1.0, float(pcs.sum()))
    nz = probs[probs > 0.0]
    pcEntropy = float(-np.sum(nz * np.log2(nz)) / math.log2(12.0))
    effBounds = bounds if bounds is not None else computeBarBounds(graph)
    bpb = _resolveMotifBeatsPerBar(graph)
    mg = (
        motifGraph
        if (motifGraph is not None and motifGraph.nMeasures == len(effBounds))
        else buildScoreMotifGraph(graph.notes, len(effBounds), graph.beatTimesSec, graph.tempoBpm, bpb)
    )
    repBars = sum(1 for m in range(1, len(effBounds) + 1) if mg.candidateBarsForMeasure(m))
    motifRepeatFrac = repBars / float(max(1, len(effBounds)))
    _, _, _, totSlots, totM2 = barIndex if barIndex is not None else _indexBarHands(graph.notes, effBounds)
    vertRate = totM2 / float(max(1, totSlots))
    return {
        "motifRepeatFrac": round(motifRepeatFrac, 4), "oddMeterFrac": oddMeter,
        "verticalClusterRate": round(vertRate, 4), "pcEntropy": round(pcEntropy, 4),
    }


def computeSequentialityPrior(graph: CandidateNoteGraph, motifGraph: ScoreMotifGraph | None = None) -> dict[str, float]:
    """H-05: Zero-shot sequentiality features separating sequential classical from Jazz/Prog/Modern."""
    return _computeSequentialityWithCache(graph, motifGraph=motifGraph)


def _blendSequentialityIntoPriors(
    base: IdiomPriorTuple,
    graph: CandidateNoteGraph,
    motifGraph: ScoreMotifGraph | None,
    bounds: list[tuple[int, float, float]] | None = None,
    barIndex: _BarIndex | None = None,
) -> IdiomPriorTuple:
    seq = _computeSequentialityWithCache(graph, motifGraph=motifGraph, bounds=bounds, barIndex=barIndex)
    rhoOdd = max(base.rhoOdd, 0.85 if seq["oddMeterFrac"] > 0.0 else base.rhoOdd)
    rhoVert = max(base.rhoVert, min(0.75, seq["verticalClusterRate"] * 6.0))
    if seq["motifRepeatFrac"] < 0.20 and seq["pcEntropy"] >= 0.88:
        impBoost = 0.45
    elif seq["oddMeterFrac"] > 0.0 and seq["motifRepeatFrac"] < 0.45:
        impBoost = 0.25
    else:
        impBoost = 0.0
    rhoImp = min(0.95, max(base.rhoImp, impBoost))
    return IdiomPriorTuple(rhoVert=round(rhoVert, 4), rhoMel=base.rhoMel, rhoImp=round(rhoImp, 4), rhoOdd=round(rhoOdd, 4))


def _resolveBaseIdiomPrior(songDna: "SongDNAProfile | None", styleOverride: str | None) -> IdiomPriorTuple:
    if styleOverride is not None and styleOverride != "":
        key = str(styleOverride).strip().lower()
        if key not in IDIOM_PRIOR_TABLE:
            raise ValueError(f"Unknown styleOverride {styleOverride!r}; expected one of {sorted(IDIOM_PRIOR_TABLE)}")
        return IDIOM_PRIOR_TABLE[key]
    if songDna is not None and songDna.composerAffinity:
        acc, totW = np.zeros(4, dtype=np.float64), 0.0
        for label, weight in songDna.composerAffinity.items():
            w = max(0.0, float(weight))
            normLabel = str(label).strip().lower()
            if w > 0.0 and normLabel in _RAW_PRIORS:
                acc += w * np.array(_RAW_PRIORS[normLabel], dtype=np.float64)
                totW += w
        if totW > 1e-6:
            v = acc / totW
            return IdiomPriorTuple(rhoVert=round(v[0], 4), rhoMel=round(v[1], 4), rhoImp=round(v[2], 4), rhoOdd=round(v[3], 4))
    if songDna is not None and songDna.dominantStyle:
        domKey = str(songDna.dominantStyle).strip().lower()
        if domKey in IDIOM_PRIOR_TABLE:
            return IDIOM_PRIOR_TABLE[domKey]
    return IDIOM_PRIOR_TABLE["unknown"]


def resolveIdiomPriors(
    songDna: "SongDNAProfile | None" = None,
    styleOverride: str | None = None,
    graph: CandidateNoteGraph | None = None,
    motifGraph: ScoreMotifGraph | None = None,
) -> IdiomPriorTuple:
    """Resolve 4 decoupled idiomatic priors (`rhoVert`, `rhoMel`, `rhoImp`, `rhoOdd`) from DNA + sequentiality."""
    base = _resolveBaseIdiomPrior(songDna, styleOverride)
    return _blendSequentialityIntoPriors(base, graph, motifGraph) if graph is not None else base


def _clusterBarHandSlots(noteIndices: list[int], notes: list[NoteEvent]) -> tuple[list[list[int]], float]:
    if not noteIndices:
        return [], 0.15
    ordered = sorted(noteIndices, key=lambda i: (notes[i].onsetSec, notes[i].midiPitch))
    sepDts: list[float] = []
    anchorT = notes[ordered[0]].onsetSec
    for i in ordered[1:]:
        dt = notes[i].onsetSec - anchorT
        if dt > 0.015:
            sepDts.append(dt)
            anchorT = notes[i].onsetSec
    localIoi = float(np.median(sepDts)) if sepDts else 0.15
    tol = min(0.015, max(0.004, 0.28 * localIoi))
    slots: list[list[int]] = [[ordered[0]]]
    slotT = notes[ordered[0]].onsetSec
    for i in ordered[1:]:
        if (notes[i].onsetSec - slotT) <= tol:
            slots[-1].append(i)
        else:
            slots.append([i])
            slotT = notes[i].onsetSec
    return slots, localIoi


def _accompanimentChroma(barIndices: list[int], handId: str, notes: list[NoteEvent]) -> np.ndarray:
    vec = np.zeros(12, dtype=np.float64)
    for idx in barIndices:
        if notes[idx].instrumentId != handId:
            vec[notes[idx].midiPitch % 12] += max(0.02, float(notes[idx].offsetSec - notes[idx].onsetSec))
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


def _accompanimentMatches(accM: np.ndarray, accPeer: np.ndarray, deltaP: int) -> bool:
    hasM, hasP = float(np.linalg.norm(accM)) > 1e-6, float(np.linalg.norm(accPeer)) > 1e-6
    if not hasM and not hasP:
        return True
    if hasM != hasP:
        return False
    return float(np.dot(np.roll(accM, deltaP % 12), accPeer)) >= MIN_ACC_CHROMA_COS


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
    tc = getattr(stateTensor, "tuningCents", 0.0)
    fCenter = int(round((float(onsetSec) * _tuningTimeScale(0.0 if tc is None else float(tc))) / hop))
    lo, hi = max(0, fCenter - 2), min(int(s0.shape[1]), fCenter + 3)
    if lo >= hi:
        return None
    val = float(np.max(s0[pIdx, lo:hi]))
    return val if math.isfinite(val) else None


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


def _passesAcousticDeleteGuard(nDrop: NoteEvent, nKeep: NoteEvent, stateTensor: Any = None, hotDb: Any = None) -> bool:
    """Veto deletion of acoustically prominent/confirmed notes (Dual-Evidence protection)."""
    if nDrop.velocity >= 105 and nDrop.velocity >= nKeep.velocity + 15 and nDrop.confidence >= 0.95:
        return False
    if nDrop.confidence >= 0.99 and nKeep.confidence < 0.70:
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


def _evaluateCandidateSlot(
    mNum: int, slotIdx: int, handId: str, pairIdxs: list[int], monoFrac: float, localIoi: float,
    handSlotsByBar: dict[tuple[int, str], list[list[int]]], accByBarHand: dict[tuple[int, str], np.ndarray],
    peerBars: list[int], notes: list[NoteEvent], priors: IdiomPriorTuple, pieceClusterRate: float,
    boundsByBar: dict[int, tuple[float, float]] | None = None, stateTensor: Any = None, hotDb: Any = None,
) -> tuple[UrtextEditRecord, int, int] | None:
    iA, iB = pairIdxs
    nA, nB = notes[iA], notes[iB]
    absDp, dtOn, dtOff = abs(nA.midiPitch - nB.midiPitch), abs(nA.onsetSec - nB.onsetSec), abs(nA.offsetSec - nB.offsetSec)
    if not (math.isfinite(dtOn) and math.isfinite(dtOff)):
        return None
    if absDp not in (1, 2) or dtOn > min(MAX_DT_ON_SEC, MAX_IOI_ON_FRAC * localIoi) or dtOff > MAX_DT_OFF_SEC:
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
    phiPhys = 1.25 * max(0.0, 1.0 - dtOn / MAX_DT_ON_SEC) + 0.95 * max(0.0, 1.0 - dtOff / MAX_DT_OFF_SEC) + (0.25 if absDp == 1 else 0.10)
    rv = max(1e-4, min(0.999, priors.rhoVert))
    logOdds = LOG_PRIOR_ODDS + min(len(witnessBars), WITNESS_BF_CAP_BARS) * WITNESS_LOG_BF_PER_BAR + phiPhys + min(2.5, math.log((1.0 - rv) / rv)) - 4.5 * priors.rhoImp - 4.0 * priors.rhoOdd - 4.0 * max(0.0, rv - 0.18)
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


def _groupValidNotesByBar(notes: list[NoteEvent], bounds: list[tuple[int, float, float]]) -> dict[int, list[int]]:
    nBars = len(bounds)
    byBar: dict[int, list[int]] = {m: [] for m in range(1, nBars + 1)}
    validIdxs = [i for i, n in enumerate(notes) if math.isfinite(float(n.onsetSec)) and math.isfinite(float(n.offsetSec))]
    if not validIdxs or nBars <= 0:
        return byBar
    starts = np.array([b[1] for b in bounds], dtype=np.float64)
    onsets = np.fromiter((notes[i].onsetSec for i in validIdxs), dtype=np.float64, count=len(validIdxs))
    meas = np.clip(np.searchsorted(starts, onsets + _BARLINE_ANTICIPATION_SEC, side="right"), 1, nBars)
    for idx, mNum in zip(validIdxs, meas.tolist()):
        byBar[mNum].append(idx)
    return byBar


def _indexBarHands(notes: list[NoteEvent], bounds: list[tuple[int, float, float]]) -> _BarIndex:
    byBar = _groupValidNotesByBar(notes, bounds)
    handSlots, handIoi, accByBarHand, totSlots, totM2 = {}, {}, {}, 0, 0
    for mNum, barIdxs in byBar.items():
        hands: dict[str, list[int]] = {}
        for idx in barIdxs:
            hands.setdefault(notes[idx].instrumentId, []).append(idx)
        for handId, hIdxs in hands.items():
            slots, localIoi = _clusterBarHandSlots(hIdxs, notes)
            handSlots[(mNum, handId)], handIoi[(mNum, handId)] = slots, localIoi
            accByBarHand[(mNum, handId)] = _accompanimentChroma(barIdxs, handId, notes)
            totSlots += len(slots)
            totM2 += sum(1 for sl in slots if len(sl) == 2 and abs(notes[sl[0]].midiPitch - notes[sl[1]].midiPitch) in (1, 2))
    return handSlots, handIoi, accByBarHand, totSlots, totM2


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
