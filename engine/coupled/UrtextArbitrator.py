from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field

from engine.coupled.ScoreMotifGraph import ScoreMotifGraph, buildScoreMotifGraph
from engine.Schema import CamelModel, CandidateNoteGraph, FrozenCamelModel, NoteEvent

if TYPE_CHECKING:
    from engine.conductor.RoutingPolicy import FeatureRoutingPlan
    from engine.dna.DNASolver import SongDNAProfile

LOG_PRIOR_ODDS, WITNESS_LOG_BF_PER_BAR, WITNESS_BF_CAP_BARS = -6.50, 3.48, 4
MIN_LOG_ODDS_NATS, MIN_MONO_FRAC, MIN_SEQ_SIM, MIN_ACC_CHROMA_COS = 3.89, 0.88, 0.90, 0.75
MAX_DT_ON_SEC, MAX_IOI_ON_FRAC, MAX_DT_OFF_SEC = 0.012, 0.22, 0.025
MIN_WITNESSES, MAX_PIECE_CLUSTER_RATE, MAX_GLOBAL_EDIT_FRAC = 2, 0.015, 0.02
_MAX_TRANSPOSE_ST, _BARLINE_ANTICIPATION_SEC = 36, 0.025


class IdiomPriorTuple(FrozenCamelModel):
    """4 decoupled idiomatic priors (rho_vert, rho_mel, rho_imp, rho_odd) in [0, 1]^4."""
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
    """Single verified Stage-1A Urtext edit emitted into deterministic UrtextDiff.json."""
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


def computeSequentialityPrior(
    graph: CandidateNoteGraph,
    motifGraph: ScoreMotifGraph | None = None,
) -> dict[str, float]:
    """H-05: Zero-shot sequentiality features separating sequential classical from Jazz/Prog/Modern."""
    oddMeter = 1.0 if (graph.timeSigNum in (5, 7, 11, 13) or (graph.timeSigDen == 8 and graph.timeSigNum % 3 != 0)) else 0.0
    if not graph.notes:
        return {"motifRepeatFrac": 0.0, "oddMeterFrac": oddMeter, "verticalClusterRate": 0.0, "pcEntropy": 0.0}
    pcs = np.bincount([n.midiPitch % 12 for n in graph.notes], minlength=12).astype(np.float64)
    probs = pcs / max(1.0, float(pcs.sum()))
    nz = probs[probs > 0.0]
    pcEntropy = float(-np.sum(nz * np.log2(nz)) / math.log2(12.0))
    bounds = computeBarBounds(graph)
    beatsPerBar = max(1, int(round(graph.timeSigNum * (4.0 / max(1, graph.timeSigDen)))))
    mg = motifGraph if (motifGraph is not None and motifGraph.nMeasures == len(bounds)) else buildScoreMotifGraph(graph.notes, len(bounds), graph.beatTimesSec, graph.tempoBpm, beatsPerBar)
    repBars = sum(1 for m in range(1, len(bounds) + 1) if mg.candidateBarsForMeasure(m))
    motifRepeatFrac = repBars / float(max(1, len(bounds)))
    _, _, _, totSlots, totM2 = _indexBarHands(graph.notes, bounds)
    vertRate = totM2 / float(max(1, totSlots))
    return {
        "motifRepeatFrac": round(motifRepeatFrac, 4),
        "oddMeterFrac": oddMeter,
        "verticalClusterRate": round(vertRate, 4),
        "pcEntropy": round(pcEntropy, 4),
    }


def _blendSequentialityIntoPriors(
    base: IdiomPriorTuple,
    graph: CandidateNoteGraph,
    motifGraph: ScoreMotifGraph | None,
) -> IdiomPriorTuple:
    seq = computeSequentialityPrior(graph, motifGraph=motifGraph)
    rhoOdd = max(base.rhoOdd, 0.85 if seq["oddMeterFrac"] > 0.0 else base.rhoOdd)
    rhoVert = max(base.rhoVert, min(0.75, seq["verticalClusterRate"] * 6.0))
    impBoost = (
        0.45 if (seq["motifRepeatFrac"] < 0.20 and seq["pcEntropy"] >= 0.88)
        else (0.25 if (seq["oddMeterFrac"] > 0.0 and seq["motifRepeatFrac"] < 0.45) else 0.0)
    )
    rhoImp = min(0.95, max(base.rhoImp, impBoost))
    return IdiomPriorTuple(rhoVert=round(rhoVert, 4), rhoMel=base.rhoMel, rhoImp=round(rhoImp, 4), rhoOdd=round(rhoOdd, 4))


def resolveIdiomPriors(
    songDna: "SongDNAProfile | None" = None,
    styleOverride: str | None = None,
    graph: CandidateNoteGraph | None = None,
    motifGraph: ScoreMotifGraph | None = None,
) -> IdiomPriorTuple:
    """Resolve 4 decoupled idiomatic priors (rho_vert, rho_mel, rho_imp, rho_odd) from Song DNA + zero-shot sequentiality."""
    if styleOverride and styleOverride in IDIOM_PRIOR_TABLE:
        return IDIOM_PRIOR_TABLE[styleOverride]
    base = IDIOM_PRIOR_TABLE["unknown"]
    if songDna is not None and songDna.composerAffinity:
        acc, totW = np.zeros(4, dtype=np.float64), 0.0
        for label, weight in songDna.composerAffinity.items():
            w = max(0.0, float(weight))
            if w > 0.0 and label in _RAW_PRIORS:
                acc += w * np.array(_RAW_PRIORS[label], dtype=np.float64)
                totW += w
        if totW > 1e-6:
            v = acc / totW
            base = IdiomPriorTuple(rhoVert=round(v[0], 4), rhoMel=round(v[1], 4), rhoImp=round(v[2], 4), rhoOdd=round(v[3], 4))
    elif songDna is not None and songDna.dominantStyle in IDIOM_PRIOR_TABLE:
        base = IDIOM_PRIOR_TABLE[songDna.dominantStyle]
    return _blendSequentialityIntoPriors(base, graph, motifGraph) if graph is not None else base


def _interpBeatTime(bts: list[float], beatPos: float, spb: float) -> float:
    if beatPos <= 0.0:
        return max(0.0, bts[0] + beatPos * spb)
    if beatPos >= len(bts) - 1:
        return bts[-1] + (beatPos - (len(bts) - 1)) * spb
    idx = int(math.floor(beatPos))
    return (1.0 - (beatPos - idx)) * bts[idx] + (beatPos - idx) * bts[idx + 1]


def computeBarBounds(graph: CandidateNoteGraph) -> list[tuple[int, float, float]]:
    """Compute exact 1-based `(measureNumber, startSec, endSec)` spans supporting odd/variable meters."""
    spb = 60.0 / max(20.0, float(graph.tempoBpm))
    bpmVal = max(0.25, float(graph.timeSigNum) * (4.0 / max(1, int(graph.timeSigDen))))
    bts = graph.beatTimesSec
    maxEnd = max(float(graph.durationSec), max((float(n.offsetSec) for n in graph.notes), default=0.0), spb * bpmVal)
    if len(bts) >= 2:
        medSpb = max(0.08, float(np.median(np.diff(np.asarray(bts, dtype=np.float64)))))
        dbs = sorted({int(i) for i in graph.downbeatBeatIndices if 0 <= int(i) < len(bts)})
        if len(dbs) >= 2:
            return [(k + 1, float(bts[db]), max(float(bts[db]) + 0.05, float(bts[dbs[k + 1]]) if k + 1 < len(dbs) else max(maxEnd, float(bts[db]) + bpmVal * medSpb))) for k, db in enumerate(dbs)]
        nBars = max(1, int(math.ceil(max(1.0, len(bts) - 1) / bpmVal)))
        return [(m + 1, (t0 := _interpBeatTime(bts, m * bpmVal, medSpb)), max(t0 + 0.05, _interpBeatTime(bts, (m + 1) * bpmVal, medSpb))) for m in range(nBars)]
    barDur = max(0.10, spb * bpmVal)
    return [(m + 1, m * barDur, (m + 1) * barDur) for m in range(max(1, int(math.ceil(maxEnd / barDur))))]


def _clusterBarHandSlots(noteIndices: list[int], notes: list[NoteEvent]) -> tuple[list[list[int]], float]:
    if not noteIndices:
        return [], 0.15
    ordered = sorted(noteIndices, key=lambda i: (notes[i].onsetSec, notes[i].midiPitch))
    sepDts, anchorT = [], notes[ordered[0]].onsetSec
    for i in ordered[1:]:
        if (dt := notes[i].onsetSec - anchorT) > 0.015:
            sepDts.append(dt); anchorT = notes[i].onsetSec
    localIoi = float(np.median(sepDts)) if sepDts else 0.15
    tol, slots, slotT = min(0.015, max(0.004, 0.28 * localIoi)), [[ordered[0]]], notes[ordered[0]].onsetSec
    for i in ordered[1:]:
        if (notes[i].onsetSec - slotT) <= tol:
            slots[-1].append(i)
        else:
            slots.append([i]); slotT = notes[i].onsetSec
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
    return True if (not hasM and not hasP) else (False if hasM != hasP else float(np.dot(np.roll(accM, deltaP % 12), accPeer)) >= MIN_ACC_CHROMA_COS)


def _buildSlotMapping(lSrc: int, lDst: int, candIdx: int) -> tuple[list[tuple[int, int]], int] | None:
    if lSrc < 4 or lDst < 4 or abs(lSrc - lDst) > 2:
        return None
    if lSrc == lDst:
        return [(r, r) for r in range(lSrc)], candIdx
    maxTol, mapping, dstCandIdx = 0.52 / float(max(lSrc, lDst)), [], -1
    for r in range(lSrc):
        fSrc = (r + 0.5) / float(lSrc)
        bestJ = max(0, min(lDst - 1, int(round(fSrc * lDst - 0.5))))
        if abs(fSrc - (bestJ + 0.5) / float(lDst)) <= maxTol:
            mapping.append((r, bestJ))
            if r == candIdx:
                dstCandIdx = bestJ
    return (mapping, dstCandIdx) if dstCandIdx >= 0 else None


def _alignPeerSlots(
    srcSlots: list[list[int]], dstSlots: list[list[int]], candIdx: int, notes: list[NoteEvent],
) -> tuple[int, int] | None:
    built = _buildSlotMapping(len(srcSlots), len(dstSlots), candIdx)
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
    peers = motifGraph.candidateBarsForMeasure(measureNum, minSeparation=1, earlierOnly=False, maxCandidates=64)
    seen = set(peers) | {measureNum}
    if len(peers) < 16 and motifGraph.nMeasures > 1 and motifGraph.barChroma.shape[0] == motifGraph.nMeasures:
        cur = motifGraph.barChroma[measureNum - 1].astype(np.float32)
        if float(np.linalg.norm(cur)) > 1e-4:
            mat = motifGraph.barChroma.astype(np.float32)
            bestCos = np.max(np.stack([mat @ np.roll(cur, sh) for sh in range(12)], axis=0), axis=0)
            bestCos[measureNum - 1] = -1.0
            peers.extend(int(idx) + 1 for idx in np.argsort(-bestCos)[:32] if (int(idx) + 1) not in seen and float(bestCos[idx]) >= 0.78)
    return peers


def _collectPeerVotes(
    mNum: int, slotIdx: int, handId: str, pA: int, pB: int, peerBars: list[int],
    handSlotsByBar: dict[tuple[int, str], list[list[int]]], accByBarHand: dict[tuple[int, str], np.ndarray], notes: list[NoteEvent],
) -> tuple[dict[int, list[int]], int]:
    srcSlots, accM, votes, nContra = handSlotsByBar[(mNum, handId)], accByBarHand[(mNum, handId)], {pA: [], pB: []}, 0
    for peerM in peerBars:
        dstSlots = handSlotsByBar.get((peerM, handId))
        aligned = _alignPeerSlots(srcSlots, dstSlots, slotIdx, notes) if dstSlots else None
        if aligned is None or not _accompanimentMatches(accM, accByBarHand[(peerM, handId)], aligned[0]):
            continue
        deltaP, dstIdx = aligned
        dstPitches = {notes[i].midiPitch - deltaP for i in dstSlots[dstIdx]}  # type: ignore[index]
        if pA in dstPitches and pB in dstPitches:
            nContra += 1
        elif len(dstSlots[dstIdx]) == 1 and (onlyP := next(iter(dstPitches))) in votes:  # type: ignore[index]
            votes[onlyP].append(peerM)
    return votes, nContra


def _evaluateCandidateSlot(
    mNum: int, slotIdx: int, handId: str, pairIdxs: list[int], monoFrac: float, localIoi: float,
    handSlotsByBar: dict[tuple[int, str], list[list[int]]], accByBarHand: dict[tuple[int, str], np.ndarray],
    peerBars: list[int], notes: list[NoteEvent], priors: IdiomPriorTuple, pieceClusterRate: float,
) -> tuple[UrtextEditRecord, int, int] | None:
    iA, iB = pairIdxs
    nA, nB = notes[iA], notes[iB]
    absDp, dtOn, dtOff = abs(nA.midiPitch - nB.midiPitch), abs(nA.onsetSec - nB.onsetSec), abs(nA.offsetSec - nB.offsetSec)
    if absDp not in (1, 2) or dtOn > min(MAX_DT_ON_SEC, MAX_IOI_ON_FRAC * localIoi) or dtOff > MAX_DT_OFF_SEC:
        return None
    votes, nContra = _collectPeerVotes(mNum, slotIdx, handId, nA.midiPitch, nB.midiPitch, peerBars, handSlotsByBar, accByBarHand, notes)
    activeVotes = [(p, sorted(bars)) for p, bars in votes.items() if bars]
    if nContra >= 1 or len(activeVotes) != 1 or len(activeVotes[0][1]) < MIN_WITNESSES:
        return None
    keptPitch, witnessBars = activeVotes[0]
    dropIdx, keepIdx = (iB, iA) if keptPitch == nA.midiPitch else (iA, iB)
    nDrop = notes[dropIdx]
    phiPhys = 1.25 * max(0.0, 1.0 - dtOn / MAX_DT_ON_SEC) + 0.95 * max(0.0, 1.0 - dtOff / MAX_DT_OFF_SEC) + (0.25 if absDp == 1 else 0.10)
    rv = max(1e-4, min(0.999, priors.rhoVert))
    logOdds = LOG_PRIOR_ODDS + min(len(witnessBars), WITNESS_BF_CAP_BARS) * WITNESS_LOG_BF_PER_BAR + phiPhys + min(2.5, math.log((1.0 - rv) / rv)) - 4.5 * priors.rhoImp
    if logOdds < MIN_LOG_ODDS_NATS:
        return None
    rec = UrtextEditRecord(
        measure=mNum, slotIndex=slotIdx, instrumentId=handId, droppedPitch=nDrop.midiPitch, keptPitch=keptPitch,
        onsetSec=round(float(nDrop.onsetSec), 4), offsetSec=round(float(nDrop.offsetSec), 4),
        dtOnMs=round(dtOn * 1000.0, 2), dtOffMs=round(dtOff * 1000.0, 2), localMonophony=round(monoFrac, 4),
        witnessCount=len(witnessBars), witnessBars=witnessBars, contraCount=nContra,
        pieceClusterRate=round(pieceClusterRate, 5), logOddsNats=round(logOdds, 3),
        posteriorProb=round(1.0 / (1.0 + math.exp(-min(40.0, logOdds))), 5),
    )
    return rec, dropIdx, keepIdx


def _indexBarHands(
    notes: list[NoteEvent], bounds: list[tuple[int, float, float]],
) -> tuple[dict[tuple[int, str], list[list[int]]], dict[tuple[int, str], float], dict[tuple[int, str], np.ndarray], int, int]:
    starts, nBars = np.array([b[1] for b in bounds], dtype=np.float64), len(bounds)
    onsets = np.fromiter((n.onsetSec for n in notes), dtype=np.float64, count=len(notes))
    meas = np.clip(np.searchsorted(starts, onsets + _BARLINE_ANTICIPATION_SEC, side="right"), 1, nBars)
    byBar: dict[int, list[int]] = {m: [] for m in range(1, nBars + 1)}
    for idx, mNum in enumerate(meas.tolist()):
        byBar[mNum].append(idx)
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
    handSlots: dict[tuple[int, str], list[list[int]]], handIoi: dict[tuple[int, str], float],
    accByBarHand: dict[tuple[int, str], np.ndarray], mGraph: ScoreMotifGraph,
    notes: list[NoteEvent], priors: IdiomPriorTuple, totSlots: int, totM2: int,
) -> list[tuple[UrtextEditRecord, int, int]]:
    exclRate = max(0, totM2 - 1) / float(max(1, totSlots - 1))
    if exclRate > MAX_PIECE_CLUSTER_RATE:
        return []
    candidates, peerCache = [], {}
    for (mNum, handId), slots in sorted(handSlots.items()):
        if len(slots) < 4 or (monoFrac := sum(1 for sl in slots if len(sl) == 1) / float(len(slots))) < MIN_MONO_FRAC:
            continue
        for sIdx, sl in enumerate(slots):
            if len(sl) != 2 or notes[sl[0]].midiPitch == notes[sl[1]].midiPitch:
                continue
            peers = peerCache.setdefault(mNum, _candidatePeersFromMotifGraph(mGraph, mNum))
            if (res := _evaluateCandidateSlot(mNum, sIdx, handId, sl, monoFrac, handIoi[(mNum, handId)], handSlots, accByBarHand, peers, notes, priors, exclRate)) is not None:
                candidates.append(res)
    return candidates


def arbitrateUrtextGraph(
    graph: CandidateNoteGraph, routingPlan: "FeatureRoutingPlan",
    songDna: "SongDNAProfile | None" = None, motifGraph: ScoreMotifGraph | None = None, styleOverride: str | None = None,
) -> UrtextArbitrationResult:
    """Run Stage-1A 6-Gate Hard Abstention Urtext Arbitrator (strictly dispatched on primaryArchetype)."""
    mode, arch = getattr(routingPlan, "urtextArbitratorMode", "off"), routingPlan.primaryArchetype
    priors = resolveIdiomPriors(songDna=songDna, styleOverride=styleOverride, graph=graph, motifGraph=motifGraph)
    if mode != "single_instrument" or arch != "hammered_plucked_poly" or not graph.notes:
        return UrtextArbitrationResult(applied=False, archetype=arch, mode=mode, idiomPriors=priors)
    bounds = computeBarBounds(graph)
    beatsPerBar = max(1, int(round(graph.timeSigNum * (4.0 / max(1, graph.timeSigDen)))))
    mGraph = motifGraph if (motifGraph is not None and motifGraph.nMeasures == len(bounds)) else buildScoreMotifGraph(graph.notes, len(bounds), graph.beatTimesSec, graph.tempoBpm, beatsPerBar)
    handSlots, handIoi, accByBarHand, totSlots, totM2 = _indexBarHands(graph.notes, bounds)
    pieceRate = round(totM2 / float(max(1, totSlots)), 5)
    cands, maxEdits = _scanCandidateEdits(handSlots, handIoi, accByBarHand, mGraph, graph.notes, priors, totSlots, totM2), int(math.floor(MAX_GLOBAL_EDIT_FRAC * len(graph.notes)))
    if not cands or maxEdits <= 0:
        return UrtextArbitrationResult(applied=True, archetype=arch, mode=mode, idiomPriors=priors, pieceClusterRate=pieceRate)
    cands.sort(key=lambda c: (-c[0].logOddsNats, c[0].measure, c[0].onsetSec, c[0].droppedPitch))
    chosen = sorted(cands[:maxEdits], key=lambda c: (c[0].measure, c[0].onsetSec, c[0].droppedPitch, c[0].action))
    return UrtextArbitrationResult(
        applied=True, archetype=arch, mode=mode, idiomPriors=priors, pieceClusterRate=pieceRate,
        edits=[c[0] for c in chosen], removedNoteIndices=[c[1] for c in chosen], keptNoteIndices=[c[2] for c in chosen],
    )
