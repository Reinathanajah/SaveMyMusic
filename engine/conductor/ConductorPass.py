from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass

import numpy as np

from engine.Config import ConductorConfig
from engine.conductor.ChordClusterSSOT import clusterNotesByOnset
from engine.Schema import (
    DYNAMICS_ORDER_8,
    CandidateNoteGraph,
    DynamicLevel,
    HairpinEvent,
    InstrumentationPreset,
    NoteEvent,
    TempoCurveEvent,
)
from engine.structure.BarGridSSOT import canonicalBarBoundsFromGraph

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


class _NoteTimeIndex:
    """Lightweight dict+bisect temporal index replacing the 2D R-Tree."""

    def __init__(self, notes: list[NoteEvent], preset: InstrumentationPreset) -> None:
        famByInst = {i.id: i.family for i in preset.instruments}
        self.byFamily: dict[str, tuple[list[float], list[int]]] = {}
        self.byInst: dict[str, list[int]] = {}
        famBuckets: dict[str, list[tuple[float, int]]] = {}
        for idx, n in enumerate(notes):
            self.byInst.setdefault(n.instrumentId, []).append(idx)
            fam = famByInst.get(n.instrumentId)
            if fam is not None:
                famBuckets.setdefault(fam, []).append((float(n.onsetSec), idx))
        for fam, pairs in famBuckets.items():
            pairs.sort(key=lambda x: x[0])
            self.byFamily[fam] = ([p[0] for p in pairs], [p[1] for p in pairs])

    def queryFamilyIndices(self, tStart: float, tEnd: float, family: str) -> list[int]:
        entry = self.byFamily.get(family)
        if entry is None:
            return []
        times, idxs = entry
        lo = bisect_left(times, tStart)
        hi = bisect_right(times, tEnd)
        return idxs[lo:hi]


def _roundHalfUp(val: float) -> int:
    return int(math.floor(val + 0.5))


def _evaluateBarFamilyConsensus(
    hitIdxs: list[int], notes: list[NoteEvent], minRatio: float,
) -> tuple[int, dict[str, int], set[str]] | None:
    byInst: dict[str, list[int]] = {}
    for idx in hitIdxs:
        r = _DYN_TO_RANK.get(notes[idx].dynamic)
        if r is not None:
            byInst.setdefault(notes[idx].instrumentId, []).append(r)
    if len(byInst) < 3:
        return None
    rampingInsts = {inst for inst, ranks in byInst.items() if (max(ranks) - min(ranks)) >= 2}
    instMedRank = {inst: _roundHalfUp(float(np.median(ranks))) for inst, ranks in byInst.items()}
    topCounts = Counter(instMedRank.values()).most_common(2)
    dominantRank, domCount = topCounts[0]
    if (len(topCounts) > 1 and topCounts[1][1] == domCount) or (domCount / float(len(byInst))) < minRatio:
        return None
    return dominantRank, instMedRank, rampingInsts


def _promoteFamilyDynamics(
    notes: list[NoteEvent],
    index: _NoteTimeIndex,
    secPerBeat: float,
    beatsPerBar: float,
    cfg: ConductorConfig,
    barBounds: list[tuple[float, float]] | None = None,
) -> tuple[list[NoteEvent], int]:
    """Circle 2 (Vertical Ensemble Sweep): promote lagging non-ramping orchestral outliers upward within each family."""
    updated = [n.model_copy() for n in notes]
    if not updated:
        return updated, 0
    if barBounds:
        spans = barBounds
    else:
        totalEnd = max(n.offsetSec for n in updated)
        barSec = max(0.25, beatsPerBar * secPerBeat)
        spans = [(b * barSec, (b + 1) * barSec) for b in range(max(1, int(math.ceil(totalEnd / barSec))))]
    promotions = 0
    promotedIndices: set[int] = set()
    for fam in index.byFamily:
        for tStart, tEnd in spans:
            hits = index.queryFamilyIndices(tStart, max(tStart, tEnd - 1e-4), fam)
            consensus = _evaluateBarFamilyConsensus(hits, notes, cfg.familyPromotionMinRatio) if hits else None
            if consensus is None:
                continue
            domRank, instMedRank, rampingInsts = consensus
            domDyn = _RANK_TO_DYN[max(0, min(len(_RANK_TO_DYN) - 1, domRank))]
            for idx in hits:
                instId = notes[idx].instrumentId
                if idx in promotedIndices or instId in rampingInsts or instMedRank.get(instId) == domRank:
                    continue
                curRank = _DYN_TO_RANK.get(notes[idx].dynamic)
                if curRank is not None and 0 < (domRank - curRank) <= 2:
                    updated[idx].dynamic = domDyn
                    promotedIndices.add(idx)
                    promotions += 1
    return updated, promotions


def _aggregateOnsetChords(seq: list[NoteEvent]) -> list[_OnsetChordEvent]:
    ordered = sorted(seq, key=lambda n: (n.onsetSec, -n.midiPitch))
    events: list[_OnsetChordEvent] = []
    for cl in clusterNotesByOnset(ordered, windowSec=_CHORD_ONSET_EPS_SEC):
        ranks = [r for x in cl if (r := _DYN_TO_RANK.get(x.dynamic)) is not None]
        if ranks:
            events.append(_OnsetChordEvent(onsetSec=cl[0].onsetSec, offsetSec=max(x.offsetSec for x in cl), rank=max(ranks)))
    return events


def _traceMonotonicRamp(events: list[_OnsetChordEvent], startIdx: int, maxGapSec: float) -> tuple[int, int]:
    direction = 0
    j = startIdx
    nLen = len(events)
    maxOff = events[startIdx].offsetSec
    while j + 1 < nLen:
        if (events[j + 1].onsetSec - maxOff) > maxGapSec:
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
        maxOff = max(maxOff, events[j].offsetSec)
    return j, direction


def _extractStaffHairpins(
    instId: str, seq: list[NoteEvent], cfg: ConductorConfig, maxGapSec: float, sectionBoundariesSec: list[float] | None,
) -> list[HairpinEvent]:
    events = _aggregateOnsetChords(seq)
    out: list[HairpinEvent] = []
    i = 0
    nLen = len(events)
    while i < nLen - 1:
        j, direction = _traceMonotonicRamp(events, i, maxGapSec)
        hasEnoughNotes = (j - i + 1) >= cfg.hairpinMinNotes
        hasRankDelta = abs(events[j].rank - events[i].rank) >= cfg.hairpinMinStepDelta
        hasMinSpan = (events[j].offsetSec - events[i].onsetSec) >= 1.2
        if direction != 0 and hasEnoughNotes and hasRankDelta and hasMinSpan:
            targetRank = events[j].rank
            endIdx = j
            while endIdx > i + 1 and events[endIdx - 1].rank == targetRank:
                endIdx -= 1
            hpStart = events[i].onsetSec
            hpEnd = min(events[endIdx].onsetSec, hpStart + max(2.8, 1.5 * maxGapSec))
            for bSec in sectionBoundariesSec or ():
                if hpStart < bSec < hpEnd:
                    hpEnd = bSec - 0.05
            if hpEnd > hpStart + 0.6:
                actEnd = endIdx
                while actEnd > i and events[actEnd].onsetSec > hpEnd + 1e-6:
                    actEnd -= 1
                sRank = events[i].rank
                eRank = events[actEnd].rank
                if (direction > 0 and eRank > sRank) or (direction < 0 and eRank < sRank):
                    out.append(HairpinEvent(
                        instrumentId=instId,
                        wedgeType="crescendo" if direction > 0 else "diminuendo",
                        startSec=round(hpStart, 4), endSec=round(hpEnd, 4),
                        startDynamic=_RANK_TO_DYN[sRank], endDynamic=_RANK_TO_DYN[eRank],
                    ))
                    i = max(i + 1, actEnd + 1)
                    continue
        i += 1
    return out


def _consolidateHairpins(
    notes: list[NoteEvent], index: _NoteTimeIndex, preset: InstrumentationPreset,
    secPerBeat: float, cfg: ConductorConfig, sectionBoundariesSec: list[float] | None = None,
) -> list[HairpinEvent]:
    hairpins: list[HairpinEvent] = []
    maxGapSec = max(1.0, cfg.timeCircleBeats * secPerBeat)
    seenInsts: set[str] = set()
    for inst in preset.instruments:
        if inst.id in seenInsts:
            continue
        seenInsts.add(inst.id)
        byVoice: dict[int, list[NoteEvent]] = {}
        for idx in index.byInst.get(inst.id, ()):
            byVoice.setdefault(notes[idx].voice, []).append(notes[idx])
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


def runConductorPass(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    cfg: ConductorConfig | None = None,
    enableCircle2FamilyPromotion: bool = True,
) -> tuple[CandidateNoteGraph, ConductorReport]:
    """Execute lean conducting pass: Circle-2 family promotion (orchestra) + Circle-1 monotonic hairpins."""
    ccfg = cfg or ConductorConfig()
    if not ccfg.enableConductorPass or not graph.notes:
        return graph, ConductorReport(familyPromotions=0, hairpins=[], tempoCurves=list(graph.tempoCurves))
    if graph.timeSigNum <= 0 or graph.timeSigDen <= 0 or not math.isfinite(float(graph.tempoBpm)) or float(graph.tempoBpm) <= 0.0:
        raise ValueError(f"Invalid graph timing: {graph.timeSigNum}/{graph.timeSigDen} @ {graph.tempoBpm}")
    secPerBeat = 60.0 / max(20.0, float(graph.tempoBpm))
    beatsPerBar = graph.timeSigNum * (4.0 / float(graph.timeSigDen))
    index = _NoteTimeIndex(graph.notes, preset)
    if enableCircle2FamilyPromotion:
        rawBounds = canonicalBarBoundsFromGraph(graph) if len(graph.beatTimesSec) >= 2 else []
        barSpans = [(t0, t1) for _, t0, t1 in rawBounds] if rawBounds else None
        promotedNotes, promotions = _promoteFamilyDynamics(graph.notes, index, secPerBeat, beatsPerBar, ccfg, barBounds=barSpans)
    else:
        promotedNotes = [n.model_copy() for n in graph.notes]
        promotions = 0
    secBounds = [tc.timeSec for tc in graph.tempoChanges if tc.measureNumber > 1 and tc.label]
    hairpins = list(graph.hairpins) if graph.hairpins else _consolidateHairpins(promotedNotes, index, preset, secPerBeat, ccfg, sectionBoundariesSec=secBounds)
    tempoCurves = [c.model_copy() for c in graph.tempoCurves]
    updatedGraph = graph.model_copy(update={"notes": promotedNotes, "hairpins": hairpins, "tempoCurves": tempoCurves})
    return updatedGraph, ConductorReport(familyPromotions=promotions, hairpins=hairpins, tempoCurves=tempoCurves)
