from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from engine.Config import ConductorConfig
from engine.conductor.RTree2D import RTree2D
from engine.Schema import (
    CandidateNoteGraph,
    HairpinEvent,
    InstrumentationPreset,
    NoteEvent,
    StructureMap,
    TempoCurveEvent,
)

_DYN_TO_RANK: dict[str, int] = {"pp": 0, "p": 1, "mp": 2, "mf": 3, "f": 4, "ff": 5}
_RANK_TO_DYN: list[str] = ["pp", "p", "mp", "mf", "f", "ff"]


@dataclass
class ConductorReport:
    familyPromotions: int
    hairpins: list[HairpinEvent]
    tempoCurves: list[TempoCurveEvent]


def _promoteFamilyDynamics(
    notes: list[NoteEvent],
    rtree: RTree2D,
    preset: InstrumentationPreset,
    secPerBeat: float,
    beatsPerBar: float,
    cfg: ConductorConfig,
) -> tuple[list[NoteEvent], int]:
    """
    Circle 2 (Vertical Ensemble Sweep):
    Within each measure and orchestral family, if a clear majority (>= family_promotion_min_ratio)
    of active peer instruments agree on a dynamic level while a masked outlier lags by 1-2 ranks,
    promote the outlier to the cohesive family dynamic.
    """
    updated = [n.model_copy() for n in notes]
    if not updated:
        return updated, 0

    barSec = max(0.25, beatsPerBar * secPerBeat)
    totalEnd = max(n.offsetSec for n in updated)
    nBars = max(1, int(np.ceil(totalEnd / barSec)))
    promotions = 0

    for fam, (rLo, rHi) in rtree.familySpans.items():
        if rHi - rLo < 1:
            # Single-instrument family cannot cross-promote
            continue

        for bIdx in range(nBars):
            tMid = (bIdx + 0.5) * barSec
            # Inset slightly from exact barline so next measure's downbeat isn't pulled into this bar
            hits = rtree.queryEnsembleCircle(tMid, max(0.01, 0.5 * barSec - 1e-3), fam)
            if not hits:
                continue

            # Dominant dynamic per active instrument in this family & bar
            byInst: dict[str, list[int]] = {}
            for it in hits:
                rank = _DYN_TO_RANK.get(updated[it.noteIndex].dynamic, 3)
                byInst.setdefault(it.note.instrumentId, []).append(rank)

            if len(byInst) < 3:
                continue

            instModeRank = {
                inst: int(round(float(np.median(ranks)))) for inst, ranks in byInst.items()
            }
            rankCounts = Counter(instModeRank.values())
            dominantRank, domCount = rankCounts.most_common(1)[0]
            if (domCount / float(len(byInst))) < cfg.familyPromotionMinRatio:
                continue

            domDyn = _RANK_TO_DYN[max(0, min(5, dominantRank))]
            for it in hits:
                curRank = _DYN_TO_RANK.get(updated[it.noteIndex].dynamic, 3)
                if curRank != dominantRank and abs(curRank - dominantRank) <= 2:
                    updated[it.noteIndex].dynamic = domDyn
                    promotions += 1

    return updated, promotions


def _traceMonotonicRamp(
    seq: list[NoteEvent],
    ranks: list[int],
    startIdx: int,
    maxGapSec: float,
) -> tuple[int, int]:
    """Advance from `start_idx` across a monotonic dynamic slope (+1 crescendo, -1 diminuendo)."""
    direction = 0
    j = startIdx
    nLen = len(seq)
    while j + 1 < nLen:
        gap = seq[j + 1].onsetSec - seq[j].offsetSec
        if gap > maxGapSec:
            break
        diff = ranks[j + 1] - ranks[j]
        if direction == 0:
            if diff > 0:
                direction = 1
            elif diff < 0:
                direction = -1
            else:
                break
        else:
            if direction > 0 and diff < 0:
                break
            if direction < 0 and diff > 0:
                break
        j += 1
    return j, direction


def _buildHairpinFromSpan(
    instId: str,
    seq: list[NoteEvent],
    ranks: list[int],
    i: int,
    j: int,
    direction: int,
    maxGapSec: float,
    sectionBoundariesSec: list[float] | None,
) -> HairpinEvent | None:
    """Stop hairpin cleanly when target dynamic is first reached or before a major regime jump."""
    targetRank = ranks[j]
    endIdx = j
    while endIdx > i + 1 and ranks[endIdx - 1] == targetRank:
        endIdx -= 1
    hpStart = seq[i].onsetSec
    hpEnd = min(seq[endIdx].onsetSec, hpStart + max(2.8, 1.5 * maxGapSec))
    for bSec in sectionBoundariesSec or ():
        if hpStart < bSec < hpEnd:
            hpEnd = bSec - 0.05
    if hpEnd <= hpStart + 0.6:
        return None
    return HairpinEvent(
        instrumentId=instId,
        wedgeType="crescendo" if direction > 0 else "diminuendo",
        startSec=round(hpStart, 4),
        endSec=round(hpEnd, 4),
        startDynamic=_RANK_TO_DYN[ranks[i]],
        endDynamic=_RANK_TO_DYN[ranks[j]],
    )


def _extractStaffHairpins(
    instId: str,
    seq: list[NoteEvent],
    cfg: ConductorConfig,
    maxGapSec: float,
    sectionBoundariesSec: list[float] | None,
) -> list[HairpinEvent]:
    seq.sort(key=lambda n: (n.onsetSec, -n.midiPitch))
    ranks = [_DYN_TO_RANK.get(n.dynamic, 3) for n in seq]
    staffHps: list[HairpinEvent] = []
    i = 0
    nLen = len(seq)
    while i < nLen - 1:
        j, direction = _traceMonotonicRamp(seq, ranks, i, maxGapSec)
        spanNotes = j - i + 1
        totalDelta = abs(ranks[j] - ranks[i])
        if (
            direction != 0
            and spanNotes >= cfg.hairpinMinNotes
            and totalDelta >= cfg.hairpinMinStepDelta
            and (seq[j].offsetSec - seq[i].onsetSec) >= 1.2
        ):
            hp = _buildHairpinFromSpan(
                instId, seq, ranks, i, j, direction, maxGapSec, sectionBoundariesSec
            )
            if hp is not None:
                staffHps.append(hp)
            i = j + 1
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
    Detect monotonic dynamic ramps (crescendo / diminuendo) spanning >= hairpin_min_notes
    with total dynamic delta >= hairpin_min_step_delta and no multi-bar rest break.
    """
    hairpins: list[HairpinEvent] = []
    maxGapSec = max(1.0, cfg.timeCircleBeats * secPerBeat)
    totalDur = max((n.offsetSec for n in notes), default=0.0)
    if totalDur <= 0.0:
        return hairpins

    for inst in preset.instruments:
        # Query full staff chronologically via R-Tree temporal sweep
        items = rtree.queryTimeCircle(0.5 * totalDur, 0.5 * totalDur + 1.0, inst.id)
        # Use Voice 1 / lead line for clean hairpin tracking
        seq = [notes[it.noteIndex] for it in items if notes[it.noteIndex].voice == 1]
        if len(seq) < cfg.hairpinMinNotes:
            continue
        hairpins.extend(
            _extractStaffHairpins(inst.id, seq, cfg, maxGapSec, sectionBoundariesSec)
        )

    hairpins.sort(key=lambda h: (h.startSec, h.instrumentId))
    return hairpins


def _collectTempoBeatTimes(
    structure: StructureMap | None,
    notes: list[NoteEvent],
) -> list[float]:
    beatTimes: list[float] = []
    if structure is not None:
        for seg in structure.segments:
            if len(seg.beatTimesSec) >= 5:
                beatTimes.extend(seg.beatTimesSec)
    if len(beatTimes) < 5 and len(notes) >= 5:
        # Fallback: unique chronological note onsets separated by >= 0.15s
        rawOnsets = sorted({round(n.onsetSec, 3) for n in notes})
        beatTimes = [rawOnsets[0]]
        for t in rawOnsets[1:]:
            if t - beatTimes[-1] >= 0.15:
                beatTimes.append(t)
    return beatTimes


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


def _extendTempoCurve(
    dts: np.ndarray,
    valid: np.ndarray,
    startEndK: int,
    direction: int,
    meanDt: float,
) -> int:
    """Extend curve greedily while beat intervals keep trending in the same direction."""
    nDt = len(dts)
    endK = startEndK
    while endK < nDt and valid[endK]:
        stepDelta = dts[endK] - dts[endK - 1]
        if direction * stepDelta < -0.04 * meanDt:
            break
        endK += 1
    return endK


def _detectTempoCurves(
    structure: StructureMap | None,
    notes: list[NoteEvent],
    cfg: ConductorConfig,
) -> list[TempoCurveEvent]:
    """
    Detect sustained ritardando (`rit.`) and accelerando (`accel.`) tempo curves
    from beat interval trajectories (preferring StructureMap beat times, with IOI fallback).
    """
    beatTimes = _collectTempoBeatTimes(structure, notes)
    if len(beatTimes) < 5:
        return []

    bt = np.array(sorted(beatTimes), dtype=np.float64)
    dts = np.diff(bt)
    # Filter out multi-second movement gaps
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
        if r2 >= 0.72 and abs(relTotalChange) >= cfg.tempoCurveMinSlope:
            direction = 1 if slope > 0 else -1
            endK = _extendTempoCurve(dts, valid, idx + win, direction, meanDt)
            startDt = float(np.mean(dts[idx : idx + 2]))
            endDt = float(np.mean(dts[endK - 2 : endK]))
            curves.append(
                TempoCurveEvent(
                    label="rit." if slope > 0 else "accel.",  # type: ignore[arg-type]
                    startSec=round(float(bt[idx]), 4),
                    endSec=round(float(bt[endK]), 4),
                    startBpm=round(60.0 / max(0.15, startDt), 2),
                    endBpm=round(60.0 / max(0.15, endDt), 2),
                )
            )
            idx = endK
        else:
            idx += 1

    return curves


def _smoothWindowStaffOutliers(promotedNotes: list[NoteEvent], hits: list) -> None:
    """Smooth isolated 1-note >=2-rank dynamic outlier spikes inside one overlapping window."""
    if len(hits) < 4:
        return
    ranks = [_DYN_TO_RANK.get(promotedNotes[h.noteIndex].dynamic, 3) for h in hits]
    medR = int(round(float(np.median(ranks))))
    for hI in range(1, len(hits) - 1):
        rPrev = _DYN_TO_RANK.get(promotedNotes[hits[hI - 1].noteIndex].dynamic, 3)
        rCurr = _DYN_TO_RANK.get(promotedNotes[hits[hI].noteIndex].dynamic, 3)
        rNext = _DYN_TO_RANK.get(promotedNotes[hits[hI + 1].noteIndex].dynamic, 3)
        if rPrev == rNext == medR and abs(rCurr - medR) >= 2:
            promotedNotes[hits[hI].noteIndex].dynamic = _RANK_TO_DYN[medR]


def _smoothOverlapWindowOutliers(
    promotedNotes: list[NoteEvent],
    preset: InstrumentationPreset,
    structure: StructureMap,
) -> None:
    """1-Beat-Hop Overlap Window boundary smoothing consuming StructureMap BeatWindows."""
    winRtree = RTree2D(promotedNotes, preset)
    for seg in structure.segments:
        for bw in seg.windows:
            tMid = 0.5 * (bw.startSec + bw.endSec)
            rad = 0.5 * (bw.endSec - bw.startSec)
            if rad < 0.25:
                continue
            for inst in preset.instruments:
                hits = winRtree.queryTimeCircle(tMid, rad, inst.id)
                _smoothWindowStaffOutliers(promotedNotes, hits)


def runConductorPass(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    structure: StructureMap | None = None,
    cfg: ConductorConfig | None = None,
    enableCircle2FamilyPromotion: bool = True,
) -> tuple[CandidateNoteGraph, ConductorReport]:
    """
    Execute the Dual-Circle 2D R-Tree Conducting Pass:
      1. Build STR 2D R-Tree in (time_sec, instrument_rank) space.
      2. Vertical family sweep -> promote outlier dynamics within cohesive families.
      3. Horizontal temporal sweep -> consolidate monotonic crescendo/diminuendo hairpins.
      4. Beat-interval slope regression -> detect rit. / accel. tempo curves.
    """
    ccfg = cfg or ConductorConfig()
    if not ccfg.enableConductorPass or not graph.notes:
        return graph, ConductorReport(familyPromotions=0, hairpins=[], tempoCurves=[])

    secPerBeat = 60.0 / max(20.0, float(graph.tempoBpm))
    beatsPerBar = graph.timeSigNum * (4.0 / graph.timeSigDen)

    rtree = RTree2D(graph.notes, preset)
    if enableCircle2FamilyPromotion:
        promotedNotes, promotions = _promoteFamilyDynamics(
            graph.notes, rtree, preset, secPerBeat, beatsPerBar, ccfg
        )
    else:
        promotedNotes = [n.model_copy() for n in graph.notes]
        promotions = 0

    if structure is not None and any(seg.windows for seg in structure.segments):
        _smoothOverlapWindowOutliers(promotedNotes, preset, structure)

    # Rebuild R-Tree view over promoted notes for clean hairpin extraction
    rtreeAfter = RTree2D(promotedNotes, preset)
    secBounds = [tc.timeSec for tc in graph.tempoChanges if tc.measureNumber > 1 and tc.label]
    # WP1 Dual-Entity Sphere Preservation: if GlobalController already synthesized Dual-Entity
    # Sphere hairpins (`sphere_print` / `sphere_perform`), preserve them cleanly instead of wiping!
    hasDualSphereHp = any(
        h.source in ("sphere_print", "sphere_perform") for h in graph.hairpins
    )
    if hasDualSphereHp:
        hairpins = list(graph.hairpins)
    else:
        hairpins = _consolidateHairpins(
            promotedNotes, rtreeAfter, preset, secPerBeat, ccfg, sectionBoundariesSec=secBounds
        )
    tempoCurves = graph.tempoCurves if graph.tempoCurves else _detectTempoCurves(structure, promotedNotes, ccfg)

    updatedGraph = graph.model_copy(
        update={
            "notes": promotedNotes,
            "hairpins": hairpins,
            "tempoCurves": tempoCurves,
        }
    )
    return updatedGraph, ConductorReport(
        familyPromotions=promotions,
        hairpins=hairpins,
        tempoCurves=tempoCurves,
    )
