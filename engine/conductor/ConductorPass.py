from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from engine.Config import ConductorConfig
from engine.conductor.ChordClusterSSOT import clusterNotesByOnset
from engine.conductor.RTree2D import RTree2D, SpatialNoteItem
from engine.structure.BarGridSSOT import canonicalBarBoundsFromGraph
from engine.Schema import (
    DYNAMICS_ORDER_8,
    CandidateNoteGraph,
    DynamicLevel,
    HairpinEvent,
    InstrumentationPreset,
    NoteEvent,
    StructureMap,
    TempoCurveEvent,
)

_RANK_TO_DYN: list[DynamicLevel] = list(DYNAMICS_ORDER_8)  # type: ignore[arg-type]
_DYN_TO_RANK: dict[str, int] = {d: i for i, d in enumerate(DYNAMICS_ORDER_8)}
_CHORD_ONSET_EPS_SEC: float = 0.025


@dataclass
class ConductorReport:
    familyPromotions: int
    hairpins: list[HairpinEvent]
    tempoCurves: list[TempoCurveEvent]


@dataclass(frozen=True)
class _OnsetChordEvent:
    onsetSec: float
    offsetSec: float
    rank: int


def _dynRank(dynamic: str) -> int | None:
    return _DYN_TO_RANK.get(dynamic)


def _roundHalfUp(val: float) -> int:
    return int(math.floor(val + 0.5))


def _evaluateBarFamilyConsensus(
    hits: list[SpatialNoteItem],
    notes: list[NoteEvent],
    minRatio: float,
) -> tuple[int, dict[str, int], set[str]] | None:
    """Compute dominant family rank, per-instrument median ranks, and ramping instruments from frozen notes."""
    byInst: dict[str, list[int]] = {}
    for it in hits:
        r = _dynRank(notes[it.noteIndex].dynamic)
        if r is not None:
            byInst.setdefault(it.note.instrumentId, []).append(r)
    if len(byInst) < 3:
        return None

    rampingInsts = {inst for inst, ranks in byInst.items() if (max(ranks) - min(ranks)) >= 2}
    instMedRank = {inst: _roundHalfUp(float(np.median(ranks))) for inst, ranks in byInst.items()}
    topCounts = Counter(instMedRank.values()).most_common(2)
    dominantRank, domCount = topCounts[0]
    if len(topCounts) > 1 and topCounts[1][1] == domCount:
        return None
    if (domCount / float(len(byInst))) < minRatio:
        return None
    return dominantRank, instMedRank, rampingInsts


def _applyBarFamilyPromotions(
    hits: list[SpatialNoteItem],
    notes: list[NoteEvent],
    updated: list[NoteEvent],
    promotedIndices: set[int],
    dominantRank: int,
    instMedRank: dict[str, int],
    rampingInsts: set[str],
) -> int:
    domDyn = _RANK_TO_DYN[max(0, min(len(_RANK_TO_DYN) - 1, dominantRank))]
    promotions = 0
    for it in hits:
        idx, instId = it.noteIndex, it.note.instrumentId
        if idx in promotedIndices or instId in rampingInsts or instMedRank.get(instId) == dominantRank:
            continue
        curRank = _dynRank(notes[idx].dynamic)
        # Upward masked-outlier promotion only (never demote a louder soloist!)
        if curRank is not None and 0 < (dominantRank - curRank) <= 2:
            updated[idx].dynamic = domDyn
            promotedIndices.add(idx)
            promotions += 1
    return promotions


def _resolvePromotionBarSpans(
    updated: list[NoteEvent],
    secPerBeat: float,
    beatsPerBar: float,
    barBounds: list[tuple[float, float]] | None,
) -> list[tuple[float, float]]:
    if not math.isfinite(secPerBeat) or secPerBeat <= 0.0 or not math.isfinite(beatsPerBar) or beatsPerBar <= 0.0:
        raise ValueError(f"Invalid bar timing: secPerBeat={secPerBeat}, beatsPerBar={beatsPerBar}")
    totalEnd = max(n.offsetSec for n in updated)
    if not math.isfinite(totalEnd) or totalEnd < 0.0:
        raise ValueError(f"Invalid totalEnd={totalEnd}")
    if barBounds:
        return barBounds
    barSec = max(0.25, beatsPerBar * secPerBeat)
    return [(b * barSec, (b + 1) * barSec) for b in range(max(1, int(math.ceil(totalEnd / barSec))))]


def _promoteFamilyDynamics(
    notes: list[NoteEvent],
    rtree: RTree2D,
    preset: InstrumentationPreset,
    secPerBeat: float,
    beatsPerBar: float,
    cfg: ConductorConfig,
    barBounds: list[tuple[float, float]] | None = None,
) -> tuple[list[NoteEvent], int]:
    """Circle 2 (Vertical Ensemble Sweep): promote lagging non-ramping outliers upward within each family."""
    del preset
    updated = [n.model_copy() for n in notes]
    if not updated:
        return updated, 0
    spans = _resolvePromotionBarSpans(updated, secPerBeat, beatsPerBar, barBounds)
    promotions = 0
    promotedIndices: set[int] = set()

    for fam, (rLo, rHi) in rtree.familySpans.items():
        if rHi - rLo < 1:
            continue
        for tStart, tEnd in spans:
            hits = rtree.queryFamilyRange(tStart, max(tStart, tEnd - 1e-4), fam)
            consensus = _evaluateBarFamilyConsensus(hits, notes, cfg.familyPromotionMinRatio) if hits else None
            if consensus is not None:
                domRank, instMedRank, rampingInsts = consensus
                promotions += _applyBarFamilyPromotions(
                    hits, notes, updated, promotedIndices, domRank, instMedRank, rampingInsts
                )
    return updated, promotions


def _aggregateOnsetChords(seq: list[NoteEvent]) -> list[_OnsetChordEvent]:
    """Cluster simultaneous chord notes into single onset events using peak (soprano-voiced) dynamic rank."""
    ordered = sorted(seq, key=lambda n: (n.onsetSec, -n.midiPitch))
    events: list[_OnsetChordEvent] = []
    for cl in clusterNotesByOnset(ordered, windowSec=_CHORD_ONSET_EPS_SEC):
        ranks = [r for x in cl if (r := _dynRank(x.dynamic)) is not None]
        if ranks:
            events.append(_OnsetChordEvent(onsetSec=cl[0].onsetSec, offsetSec=max(x.offsetSec for x in cl), rank=max(ranks)))
    return events


def _traceMonotonicRamp(
    events: list[_OnsetChordEvent],
    startIdx: int,
    maxGapSec: float,
) -> tuple[int, int]:
    """Advance from startIdx across a monotonic dynamic slope (+1 crescendo, -1 diminuendo)."""
    direction = 0
    j = startIdx
    nLen = len(events)
    maxOffsetSoFar = events[startIdx].offsetSec
    while j + 1 < nLen:
        gap = events[j + 1].onsetSec - maxOffsetSoFar
        if gap > maxGapSec:
            break
        diff = events[j + 1].rank - events[j].rank
        if direction == 0:
            if diff > 0:
                direction = 1
            elif diff < 0:
                direction = -1
            else:
                break
        elif (direction > 0 and diff < 0) or (direction < 0 and diff > 0):
            break
        j += 1
        if events[j].offsetSec > maxOffsetSoFar:
            maxOffsetSoFar = events[j].offsetSec
    return j, direction


def _buildHairpinFromSpan(
    instId: str,
    events: list[_OnsetChordEvent],
    i: int,
    j: int,
    direction: int,
    maxGapSec: float,
    sectionBoundariesSec: list[float] | None,
) -> tuple[HairpinEvent | None, int]:
    """Stop hairpin cleanly when target dynamic is reached or before a regime jump, matching endDynamic."""
    targetRank = events[j].rank
    endIdx = j
    while endIdx > i + 1 and events[endIdx - 1].rank == targetRank:
        endIdx -= 1
    hpStart = events[i].onsetSec
    hpEnd = min(events[endIdx].onsetSec, hpStart + max(2.8, 1.5 * maxGapSec))
    for bSec in sectionBoundariesSec or ():
        if hpStart < bSec < hpEnd:
            hpEnd = bSec - 0.05
    if hpEnd <= hpStart + 0.6:
        return None, i + 1

    actualEndIdx = endIdx
    while actualEndIdx > i and events[actualEndIdx].onsetSec > hpEnd + 1e-6:
        actualEndIdx -= 1
    sRank, eRank = events[i].rank, events[actualEndIdx].rank
    if (direction > 0 and eRank <= sRank) or (direction < 0 and eRank >= sRank):
        return None, max(i + 1, actualEndIdx)

    hp = HairpinEvent(
        instrumentId=instId,
        wedgeType="crescendo" if direction > 0 else "diminuendo",
        startSec=round(hpStart, 4),
        endSec=round(hpEnd, 4),
        startDynamic=_RANK_TO_DYN[sRank],
        endDynamic=_RANK_TO_DYN[eRank],
    )
    return hp, actualEndIdx + 1


def _extractStaffHairpins(
    instId: str,
    seq: list[NoteEvent],
    cfg: ConductorConfig,
    maxGapSec: float,
    sectionBoundariesSec: list[float] | None,
) -> list[HairpinEvent]:
    events = _aggregateOnsetChords(seq)
    staffHps: list[HairpinEvent] = []
    i = 0
    nLen = len(events)
    while i < nLen - 1:
        j, direction = _traceMonotonicRamp(events, i, maxGapSec)
        spanNotes = j - i + 1
        totalDelta = abs(events[j].rank - events[i].rank)
        if (
            direction != 0
            and spanNotes >= cfg.hairpinMinNotes
            and totalDelta >= cfg.hairpinMinStepDelta
            and (events[j].offsetSec - events[i].onsetSec) >= 1.2
        ):
            hp, nextI = _buildHairpinFromSpan(
                instId, events, i, j, direction, maxGapSec, sectionBoundariesSec
            )
            if hp is not None:
                staffHps.append(hp)
            i = max(i + 1, nextI)
        else:
            i += 1
    return staffHps


def _consolidateHairpins(
    notes: list[NoteEvent],
    rtree: RTree2D,
    preset: InstrumentationPreset,
    secPerBeat: float,
    cfg: ConductorConfig,
    sectionBoundariesSec: list[float] | None = None,
) -> list[HairpinEvent]:
    """
    Circle 1 (Horizontal Temporal Sweep):
    Detect monotonic dynamic ramps (crescendo / diminuendo) across all voices (1..4) and
    chordal voicings spanning >= hairpinMinNotes with delta >= hairpinMinStepDelta.
    """
    hairpins: list[HairpinEvent] = []
    maxGapSec = max(1.0, cfg.timeCircleBeats * secPerBeat)
    totalDur = max((n.offsetSec for n in notes), default=0.0)
    if totalDur <= 0.0:
        return hairpins

    seenInsts: set[str] = set()
    for inst in preset.instruments:
        if inst.id in seenInsts:
            continue
        seenInsts.add(inst.id)
        items = rtree.queryInstrumentRange(0.0, totalDur + 1.0, inst.id)
        byVoice: dict[int, list[NoteEvent]] = {}
        for it in items:
            note = notes[it.noteIndex]
            byVoice.setdefault(note.voice, []).append(note)

        seenKeys: set[tuple[str, float, float]] = set()
        for voiceId in sorted(byVoice):
            seq = byVoice[voiceId]
            if len(seq) < cfg.hairpinMinNotes:
                continue
            for hp in _extractStaffHairpins(inst.id, seq, cfg, maxGapSec, sectionBoundariesSec):
                key = (hp.wedgeType, hp.startSec, hp.endSec)
                if key not in seenKeys:
                    seenKeys.add(key)
                    hairpins.append(hp)

    hairpins.sort(key=lambda h: (h.startSec, h.instrumentId))
    return hairpins


def _collectTempoBeatTimes(
    structure: StructureMap | None,
    notes: list[NoteEvent],
) -> list[float]:
    del notes  # Never conflate raw rhythmic note IOIs with tempo beat trajectories (#109 F-06)
    if structure is None:
        return []
    beatTimes: list[float] = []
    for seg in structure.segments:
        if len(seg.beatTimesSec) >= 5:
            beatTimes.extend(t for t in seg.beatTimesSec if math.isfinite(t))
    if len(beatTimes) < 5 and len(structure.beatTimesSec) >= 5:
        beatTimes = [t for t in structure.beatTimesSec if math.isfinite(t)]
    return sorted(set(beatTimes))


def _evaluateTempoWindow(segDt: np.ndarray, meanDt: float) -> tuple[float, float, float]:
    """Linear regression slope, R^2 linearity check, and relative total change across a window."""
    win = len(segDt)
    x = np.arange(win, dtype=np.float64)
    x0 = x - np.mean(x)
    y0 = segDt - meanDt
    denom = float(np.dot(x0, x0))
    slope = float(np.dot(x0, y0) / (denom + 1e-12))
    yHat = np.mean(segDt) + slope * x0
    ssTot = float(np.sum(y0**2)) + 1e-12
    ssRes = float(np.sum((segDt - yHat) ** 2))
    r2 = 1.0 - (ssRes / ssTot)
    relTotalChange = (slope * (win - 1)) / meanDt
    return slope, r2, relTotalChange


def _isGradualNotSubito(segDt: np.ndarray, direction: int, meanDt: float) -> bool:
    """Reject discontinuous subito step tempo changes that algebraically satisfy R^2 >= 0.75."""
    stepD = np.diff(segDt)
    totalSpan = float(np.max(segDt) - np.min(segDt))
    if totalSpan <= 1e-9:
        return False
    maxStep = float(np.max(np.abs(stepD)))
    if (maxStep / totalSpan) > 0.72:
        return False
    alignedSteps = int(np.sum((direction * stepD) > (0.01 * meanDt)))
    minAligned = max(2, (len(stepD) + 1) // 2)
    return alignedSteps >= minAligned and bool(np.all((direction * stepD) >= (-0.02 * meanDt)))


def _extendTempoCurve(
    dts: np.ndarray,
    valid: np.ndarray,
    startEndK: int,
    direction: int,
    meanDt: float,
) -> int:
    """Extend curve strictly while beat intervals keep trending in the same direction (stop on plateau/reversal)."""
    nDt = len(dts)
    endK = startEndK
    minStep = 1e-6 * max(1e-6, abs(meanDt))
    while endK < nDt and valid[endK]:
        stepDelta = float(dts[endK] - dts[endK - 1])
        if direction * stepDelta <= minStep:
            break
        endK += 1
    return endK


def _buildDetectedTempoCurve(
    bt: np.ndarray, dts: np.ndarray, idx: int, endK: int, direction: int,
) -> TempoCurveEvent | None:
    startIdx = 1 if (direction > 0 and idx == 0 and endK - idx >= 4) else idx
    startBpm = round(60.0 / max(0.15, float(np.mean(dts[startIdx : startIdx + 2]))), 2)
    endBpm = round(60.0 / max(0.15, float(np.mean(dts[endK - 2 : endK]))), 2)
    if (direction > 0 and endBpm >= startBpm) or (direction < 0 and endBpm <= startBpm):
        return None
    return TempoCurveEvent(
        label="rit." if direction > 0 else "accel.",
        startSec=round(float(bt[startIdx]), 4),
        endSec=round(float(bt[endK]), 4),
        startBpm=startBpm,
        endBpm=endBpm,
    )


def _detectTempoCurves(
    structure: StructureMap | None, notes: list[NoteEvent], cfg: ConductorConfig,
) -> list[TempoCurveEvent]:
    """Detect sustained gradual rit./accel. curves from StructureMap beat trajectories."""
    beatTimes = _collectTempoBeatTimes(structure, notes)
    if len(beatTimes) < 5:
        return []

    bt = np.array(beatTimes, dtype=np.float64)
    dts = np.diff(bt)
    valid = (dts >= 0.15) & (dts <= 2.5)
    if int(np.sum(valid)) < 4:
        return []

    curves: list[TempoCurveEvent] = []
    win = max(4, int(round(cfg.timeCircleBeats)))
    idx = 0
    nDt = len(dts)

    while idx <= nDt - win:
        if not np.all(valid[idx : idx + win]):
            idx += 1
            continue
        segDt = dts[idx : idx + win]
        meanDt = float(np.mean(segDt))
        if meanDt <= 1e-6:
            idx += 1
            continue

        slope, r2, relTotalChange = _evaluateTempoWindow(segDt, meanDt)
        direction = 1 if slope > 0 else -1
        if (
            r2 >= 0.72
            and abs(relTotalChange) >= cfg.tempoCurveMinSlope
            and _isGradualNotSubito(segDt, direction, meanDt)
        ):
            endK = _extendTempoCurve(dts, valid, idx + win, direction, meanDt)
            curve = _buildDetectedTempoCurve(bt, dts, idx, endK, direction)
            if curve is not None:
                curves.append(curve)
                idx = endK
                continue
        idx += 1

    return curves


def _smoothWindowStaffOutliers(
    promotedNotes: list[NoteEvent],
    hits: list[SpatialNoteItem],
) -> None:
    """Smooth isolated 1-note >=2-rank dynamic outlier spikes chronologically per voice."""
    if len(hits) < 4:
        return
    byVoice: dict[int, list[SpatialNoteItem]] = {}
    for h in hits:
        byVoice.setdefault(promotedNotes[h.noteIndex].voice, []).append(h)

    for grp in byVoice.values():
        if len(grp) < 4:
            continue
        ordered = sorted(
            grp,
            key=lambda h: (promotedNotes[h.noteIndex].onsetSec, -promotedNotes[h.noteIndex].midiPitch, h.noteIndex),
        )
        origRanks = [_dynRank(promotedNotes[h.noteIndex].dynamic) for h in ordered]
        validRanks = [r for r in origRanks if r is not None]
        if len(validRanks) < 4:
            continue
        medR = _roundHalfUp(float(np.median(validRanks)))
        medDyn = _RANK_TO_DYN[max(0, min(len(_RANK_TO_DYN) - 1, medR))]
        for hI in range(1, len(ordered) - 1):
            rPrev, rCurr, rNext = origRanks[hI - 1], origRanks[hI], origRanks[hI + 1]
            if rPrev == rNext == medR and rCurr is not None and abs(rCurr - medR) >= 2:
                promotedNotes[ordered[hI].noteIndex].dynamic = medDyn


def _smoothOverlapWindowOutliers(
    promotedNotes: list[NoteEvent],
    preset: InstrumentationPreset,
    structure: StructureMap,
    rtree: RTree2D | None = None,
) -> None:
    """1-Beat-Hop Overlap Window boundary smoothing reusing a single RTree2D instance."""
    winRtree = rtree if rtree is not None else RTree2D(promotedNotes, preset)
    fallbackBpm = float(getattr(structure, "globalTempoBpm", 120.0) or 120.0)
    for seg in structure.segments:
        segBpm = float(getattr(seg, "tempoBpm", fallbackBpm) or fallbackBpm)
        minWinSec = min(0.35, 0.75 * (60.0 / max(20.0, segBpm)))
        for bw in seg.windows:
            if (bw.endSec - bw.startSec) < minWinSec:
                continue
            for inst in preset.instruments:
                hits = winRtree.queryInstrumentRange(bw.startSec, bw.endSec, inst.id)
                _smoothWindowStaffOutliers(promotedNotes, hits)


def _validateGraphForConductor(graph: CandidateNoteGraph) -> tuple[float, float]:
    if graph.timeSigNum <= 0 or graph.timeSigDen <= 0:
        raise ValueError(f"Invalid time signature: {graph.timeSigNum}/{graph.timeSigDen}")
    if not math.isfinite(float(graph.tempoBpm)) or float(graph.tempoBpm) <= 0.0:
        raise ValueError(f"Invalid tempoBpm: {graph.tempoBpm}")
    secPerBeat = 60.0 / max(20.0, float(graph.tempoBpm))
    beatsPerBar = graph.timeSigNum * (4.0 / float(graph.timeSigDen))
    return secPerBeat, beatsPerBar


def _resolveConductorHairpins(
    graph: CandidateNoteGraph,
    promotedNotes: list[NoteEvent],
    rtree: RTree2D,
    preset: InstrumentationPreset,
    secPerBeat: float,
    ccfg: ConductorConfig,
) -> list[HairpinEvent]:
    if any(h.source in ("sphere_print", "sphere_perform") for h in graph.hairpins):
        return [h.model_copy() for h in graph.hairpins]
    secBounds = [tc.timeSec for tc in graph.tempoChanges if tc.measureNumber > 1 and tc.label]
    return _consolidateHairpins(
        promotedNotes, rtree, preset, secPerBeat, ccfg, sectionBoundariesSec=secBounds
    )


def runConductorPass(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    structure: StructureMap | None = None,
    cfg: ConductorConfig | None = None,
    enableCircle2FamilyPromotion: bool = True,
) -> tuple[CandidateNoteGraph, ConductorReport]:
    """Execute Dual-Circle 2D R-Tree Conducting Pass with a single RTree2D build."""
    ccfg = cfg or ConductorConfig()
    if not ccfg.enableConductorPass or not graph.notes:
        return graph, ConductorReport(familyPromotions=0, hairpins=[], tempoCurves=[])

    secPerBeat, beatsPerBar = _validateGraphForConductor(graph)
    rtree = RTree2D(graph.notes, preset)
    if enableCircle2FamilyPromotion:
        barBounds = canonicalBarBoundsFromGraph(graph) if len(graph.beatTimesSec) >= 2 else None
        promotedNotes, promotions = _promoteFamilyDynamics(
            graph.notes, rtree, preset, secPerBeat, beatsPerBar, ccfg, barBounds=barBounds
        )
    else:
        promotedNotes, promotions = [n.model_copy() for n in graph.notes], 0

    if structure is not None and any(seg.windows for seg in structure.segments):
        _smoothOverlapWindowOutliers(promotedNotes, preset, structure, rtree=rtree)

    hairpins = _resolveConductorHairpins(graph, promotedNotes, rtree, preset, secPerBeat, ccfg)
    tempoCurves = (
        [c.model_copy() for c in graph.tempoCurves]
        if graph.tempoCurves
        else _detectTempoCurves(structure, promotedNotes, ccfg)
    )
    updatedGraph = graph.model_copy(
        update={"notes": promotedNotes, "hairpins": hairpins, "tempoCurves": tempoCurves}
    )
    return updatedGraph, ConductorReport(
        familyPromotions=promotions, hairpins=hairpins, tempoCurves=tempoCurves
    )
