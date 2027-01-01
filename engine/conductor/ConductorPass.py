from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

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
)
from engine.structure.BarGridSSOT import canonicalBarBoundsFromGraph
from engine.synthesis.NeuralDynamicsPrior import (
    DEFAULT_DYNAMICS_PRIOR_MODEL_PATH,
    extractBarDynamicsFeatures,
    predictBarWedgeAndSfzProbs,
)

_RANK_TO_DYN: list[DynamicLevel] = list(DYNAMICS_ORDER_8)  # type: ignore[arg-type]
_DYN_TO_RANK: dict[str, int] = {d: i for i, d in enumerate(DYNAMICS_ORDER_8)}
_CHORD_ONSET_EPS_SEC: float = 0.025


@dataclass
class ConductorReport:
    familyPromotions: int
    hairpins: list[HairpinEvent]


@dataclass(frozen=True)
class _OnsetChordEvent:
    onsetSec: float
    offsetSec: float
    rank: int
    velocity: int = 80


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
    instMedRank = {inst: int(math.floor(float(np.median(ranks)) + 0.5)) for inst, ranks in byInst.items()}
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
            maxVel = max(int(x.rawVelocity) if x.rawVelocity is not None else int(x.velocity) for x in cl)
            events.append(_OnsetChordEvent(onsetSec=cl[0].onsetSec, offsetSec=max(x.offsetSec for x in cl), rank=max(ranks), velocity=maxVel))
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


def _clipToSectionBounds(hpStart: float, hpEnd: float, sectionBoundariesSec: list[float] | None) -> float:
    clipped = hpEnd
    for bSec in sectionBoundariesSec or ():
        if hpStart < bSec < clipped:
            clipped = bSec - 0.05
    return clipped


def _overlapsAnySpan(t0: float, t1: float, spans: list[tuple[float, float]]) -> bool:
    return any(t0 < s1 - 1e-4 and t1 > s0 + 1e-4 for s0, s1 in spans)


def _traceMonotonicVelRamp(events: list[_OnsetChordEvent], startIdx: int, maxGapSec: float) -> tuple[int, int]:
    direction = 0
    j = startIdx
    nLen = len(events)
    maxOff = events[startIdx].offsetSec
    baseRank = events[startIdx].rank
    while j + 1 < nLen:
        if events[j + 1].rank != baseRank or (events[j + 1].onsetSec - maxOff) > maxGapSec:
            break
        diff = events[j + 1].velocity - events[j].velocity
        if direction == 0:
            if diff >= 3:
                direction = 1
            elif diff <= -3:
                direction = -1
            else:
                break
        elif (direction > 0 and diff < -2) or (direction < 0 and diff > 2):
            break
        j += 1
        maxOff = max(maxOff, events[j].offsetSec)
    return j, direction


def _findSameRankLeadStart(
    events: list[_OnsetChordEvent],
    edgeIdx: int,
    maxLeadSec: float,
    maxGapSec: float,
    sectionBoundariesSec: list[float] | None,
) -> int:
    """Walk backward across same-rank attacks preceding a 1-rank step to anchor a hidden lead-in ramp."""
    sRank = events[edgeIdx].rank
    targetEnd = events[edgeIdx + 1].onsetSec
    leadIdx = edgeIdx
    while leadIdx > 0:
        prevEv = events[leadIdx - 1]
        if prevEv.rank != sRank:
            break
        if (events[leadIdx].onsetSec - prevEv.offsetSec) > maxGapSec:
            break
        if (targetEnd - prevEv.onsetSec) > maxLeadSec:
            break
        if any(prevEv.onsetSec < bSec < targetEnd for bSec in sectionBoundariesSec or ()):
            break
        leadIdx -= 1
    return leadIdx


def _extractStaffHairpins(
    instId: str,
    seq: list[NoteEvent],
    cfg: ConductorConfig,
    maxGapSec: float,
    sectionBoundariesSec: list[float] | None,
    secPerBeat: float = 0.6,
) -> list[HairpinEvent]:
    events = _aggregateOnsetChords(seq)
    out: list[HairpinEvent] = []
    occupied: list[tuple[float, float]] = []
    nLen = len(events)
    minHiddenSpan = max(0.85, 1.5 * float(secPerBeat))

    # Pass 1: Visible multi-step printed-dynamic ramps (delta >= hairpinMinStepDelta).
    i = 0
    while i < nLen - 1:
        j, direction = _traceMonotonicRamp(events, i, maxGapSec)
        rankDelta = abs(events[j].rank - events[i].rank)
        hasEnoughNotes = (j - i + 1) >= cfg.hairpinMinNotes
        hasMinSpan = (events[j].offsetSec - events[i].onsetSec) >= 1.2
        if direction != 0 and hasEnoughNotes and rankDelta >= cfg.hairpinMinStepDelta and hasMinSpan:
            targetRank = events[j].rank
            endIdx = j
            while endIdx > i + 1 and events[endIdx - 1].rank == targetRank:
                endIdx -= 1
            hpStart = events[i].onsetSec
            hpEnd = min(events[endIdx].onsetSec, hpStart + max(2.8, 1.5 * maxGapSec))
            hpEnd = _clipToSectionBounds(hpStart, hpEnd, sectionBoundariesSec)
            if hpEnd > hpStart + 0.6:
                actEnd = endIdx
                while actEnd > i and events[actEnd].onsetSec > hpEnd + 1e-6:
                    actEnd -= 1
                sRank = events[i].rank
                eRank = events[actEnd].rank
                if (direction > 0 and eRank > sRank) or (direction < 0 and eRank < sRank):
                    visNow = abs(eRank - sRank) >= cfg.hairpinMinStepDelta
                    sR = round(hpStart, 4)
                    eR = round(hpEnd, 4)
                    if not _overlapsAnySpan(sR, eR, occupied):
                        out.append(HairpinEvent(
                            instrumentId=instId,
                            wedgeType="crescendo" if direction > 0 else "diminuendo",
                            startSec=sR,
                            endSec=eR,
                            startDynamic=_RANK_TO_DYN[sRank],
                            endDynamic=_RANK_TO_DYN[eRank],
                            hidden=not visNow,
                        ))
                        occupied.append((sR, eR))
                    i = max(i + 1, actEnd + 1)
                    continue
        i += 1

    # Pass 2: Hidden 1-rank gradual dynamic lead-in bridges (`print-object="no"`).
    maxLeadSec = max(1.8, 3.2 * float(secPerBeat))
    for edgeIdx in range(nLen - 1):
        diff = events[edgeIdx + 1].rank - events[edgeIdx].rank
        if abs(diff) != 1 or (events[edgeIdx + 1].onsetSec - events[edgeIdx].offsetSec) > maxGapSec:
            continue
        leadIdx = _findSameRankLeadStart(events, edgeIdx, maxLeadSec, maxGapSec, sectionBoundariesSec)
        if (edgeIdx + 1 - leadIdx + 1) < cfg.hairpinMinNotes:
            continue
        hpStart = events[leadIdx].onsetSec
        hpEnd = _clipToSectionBounds(hpStart, events[edgeIdx + 1].onsetSec, sectionBoundariesSec)
        if (hpEnd - hpStart) < minHiddenSpan:
            continue
        sR = round(hpStart, 4)
        eR = round(hpEnd, 4)
        if not _overlapsAnySpan(sR, eR, occupied):
            out.append(HairpinEvent(
                instrumentId=instId,
                wedgeType="crescendo" if diff > 0 else "diminuendo",
                startSec=sR,
                endSec=eR,
                startDynamic=_RANK_TO_DYN[events[leadIdx].rank],
                endDynamic=_RANK_TO_DYN[events[edgeIdx + 1].rank],
                hidden=True,
                source="phrase",
            ))
            occupied.append((sR, eR))

    # Pass 3: Intra-phrase acoustic velocity ramps inside constant-dynamic regions.
    minVelSpan = max(0.95, 1.6 * float(secPerBeat))
    k = 0
    while k < nLen - 1:
        endK, vDir = _traceMonotonicVelRamp(events, k, maxGapSec)
        velDelta = abs(events[endK].velocity - events[k].velocity)
        spanSec = events[endK].offsetSec - events[k].onsetSec
        if vDir != 0 and (endK - k + 1) >= cfg.hairpinMinNotes and velDelta >= 12 and spanSec >= minVelSpan:
            hpStart = events[k].onsetSec
            hpEnd = min(events[endK].offsetSec, hpStart + max(2.8, 1.5 * maxGapSec))
            if endK + 1 < nLen and events[endK + 1].rank != events[endK].rank:
                hpEnd = min(hpEnd, events[endK + 1].onsetSec)
            hpEnd = _clipToSectionBounds(hpStart, hpEnd, sectionBoundariesSec)
            if hpEnd > hpStart + max(0.65, 1.1 * float(secPerBeat)):
                sR = round(hpStart, 4)
                eR = round(hpEnd, 4)
                if not _overlapsAnySpan(sR, eR, occupied):
                    dynStr = _RANK_TO_DYN[events[k].rank]
                    out.append(HairpinEvent(
                        instrumentId=instId,
                        wedgeType="crescendo" if vDir > 0 else "diminuendo",
                        startSec=sR,
                        endSec=eR,
                        startDynamic=dynStr,
                        endDynamic=dynStr,
                        hidden=(velDelta < 20),
                        source="phrase",
                    ))
                    occupied.append((sR, eR))
                k = max(k + 1, endK + 1)
                continue
        k += 1

    out.sort(key=lambda h: (h.startSec, h.endSec))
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
            for hp in _extractStaffHairpins(inst.id, seq, cfg, maxGapSec, sectionBoundariesSec, secPerBeat=secPerBeat):
                key = (hp.wedgeType, hp.startSec, hp.endSec)
                if key not in seenKeys:
                    seenKeys.add(key)
                    hairpins.append(hp)
    hairpins.sort(key=lambda h: (h.startSec, h.instrumentId))
    return hairpins


def _applyNeuralDynamicsAndSfz(
    notes: list[NoteEvent],
    hairpins: list[HairpinEvent],
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    barSpans: list[tuple[float, float]],
    dynamicsPriorPath: Path | None,
) -> tuple[list[NoteEvent], list[HairpinEvent]]:
    """Fuse E-H9 Dynamics/Hairpin/sfz Dilated-TCN on pieces with >= 8 bars (preserves all existing hairpins)."""
    mBars = len(barSpans)
    if dynamicsPriorPath is None or mBars < 8 or not notes:
        return notes, hairpins
    unaSpans = [(float(p.startSec), float(p.endSec)) for p in graph.pedals if p.pedalType == "una_corda" or int(p.ccNumber) == 67]
    barStarts = [b0 for b0, _ in barSpans]
    barNotes: list[list[int]] = [[] for _ in range(mBars)]
    for idx, n in enumerate(notes):
        bIdx = max(0, min(mBars - 1, bisect_right(barStarts, float(n.onsetSec) + 1e-4) - 1))
        barNotes[bIdx].append(idx)
    ranks = np.full(mBars, 4.0, dtype=np.float64)
    velP95 = np.full(mBars, 80.0, dtype=np.float64)
    velMed = np.full(mBars, 75.0, dtype=np.float64)
    dens = np.zeros(mBars, dtype=np.float64)
    csz = np.ones(mBars, dtype=np.float64)
    medP = np.full(mBars, 60.0, dtype=np.float64)
    maxP = np.full(mBars, 60.0, dtype=np.float64)
    unas = np.zeros(mBars, dtype=np.float64)
    acts = np.zeros(mBars, dtype=np.float64)
    for bIdx, idxs in enumerate(barNotes):
        if not idxs:
            if bIdx > 0:
                ranks[bIdx] = ranks[bIdx - 1]
            continue
        acts[bIdx] = 1.0
        bNs = [notes[i] for i in idxs]
        rs = [_DYN_TO_RANK.get(x.dynamic, 4) for x in bNs]
        vs = [int(x.rawVelocity) if x.rawVelocity is not None else int(x.velocity) for x in bNs]
        ps = [int(x.midiPitch) for x in bNs]
        cls = clusterNotesByOnset(sorted(bNs, key=lambda x: x.onsetSec), windowSec=_CHORD_ONSET_EPS_SEC)
        ranks[bIdx] = float(np.median(rs))
        velP95[bIdx] = float(np.percentile(vs, 95))
        velMed[bIdx] = float(np.median(vs))
        dens[bIdx] = float(len(cls))
        csz[bIdx] = float(len(bNs)) / float(max(1, len(cls)))
        medP[bIdx] = float(np.median(ps))
        maxP[bIdx] = float(max(ps))
        bMid = 0.5 * (barSpans[bIdx][0] + barSpans[bIdx][1])
        if unaSpans and any(s0 <= bMid <= e0 for s0, e0 in unaSpans):
            unas[bIdx] = 1.0
    feats = extractBarDynamicsFeatures(ranks, velP95, velMed, dens, csz, medP, maxP, unas, acts)
    pred = predictBarWedgeAndSfzProbs(feats, modelPath=dynamicsPriorPath)
    if pred is None:
        return notes, hairpins
    wProbs, sfzLlr, _ = pred

    # 1. Tag acute transient `sfz` accents on peak attack cluster when E-H9 sfzLlr + physical velocity spike agree
    updatedNotes = list(notes)
    for bIdx, idxs in enumerate(barNotes):
        if not idxs or float(sfzLlr[bIdx]) < 1.25 or ranks[bIdx] < 2.5:
            continue
        bestIdx = max(idxs, key=lambda i: (int(notes[i].rawVelocity or notes[i].velocity), int(notes[i].midiPitch)))
        peakVel = int(notes[bestIdx].rawVelocity or notes[bestIdx].velocity)
        if peakVel >= 96 and (peakVel - velMed[bIdx]) >= 20.0 and notes[bestIdx].transientDynamic == "none":
            updatedNotes[bestIdx] = notes[bestIdx].model_copy(update={"transientDynamic": "sfz"})

    # 2. Rescue genuine multi-bar neural cresc./dim. hairpins where non-overlapping with existing hairpins
    primaryInst = preset.instruments[0].id
    occupied = [(h.startSec, h.endSec) for h in hairpins if h.instrumentId == primaryInst]
    rescued = list(hairpins)
    b = 0
    while b < mBars:
        clsIdx = int(np.argmax(wProbs[b]))
        if clsIdx in (1, 2) and float(wProbs[b, clsIdx]) >= 0.62 and acts[b] > 0.0:
            endB = b
            while endB + 1 < mBars and int(np.argmax(wProbs[endB + 1])) == clsIdx and float(wProbs[endB + 1, clsIdx]) >= 0.55:
                endB += 1
            if (endB - b + 1) >= 2:
                sSec = round(barSpans[b][0], 4)
                eSec = round(barSpans[endB][1], 4)
                if eSec > sSec + 1.0 and not _overlapsAnySpan(sSec, eSec, occupied):
                    rStart = max(0, min(7, int(round(ranks[b]))))
                    rEnd = max(0, min(7, int(round(ranks[endB]))))
                    if (clsIdx == 1 and rEnd >= rStart) or (clsIdx == 2 and rEnd <= rStart):
                        rescued.append(HairpinEvent(
                            instrumentId=primaryInst,
                            wedgeType="crescendo" if clsIdx == 1 else "diminuendo",
                            startSec=sSec,
                            endSec=eSec,
                            startDynamic=_RANK_TO_DYN[rStart],
                            endDynamic=_RANK_TO_DYN[rEnd],
                            hidden=(abs(rEnd - rStart) == 0),
                            source="phrase",
                        ))
                        occupied.append((sSec, eSec))
            b = endB + 1
            continue
        b += 1
    rescued.sort(key=lambda h: (h.startSec, h.instrumentId))
    return updatedNotes, rescued


def runConductorPass(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    cfg: ConductorConfig | None = None,
    enableCircle2FamilyPromotion: bool = True,
    dynamicsPriorPath: Path | None = DEFAULT_DYNAMICS_PRIOR_MODEL_PATH,
) -> tuple[CandidateNoteGraph, ConductorReport]:
    """Execute lean conducting pass: Circle-2 family promotion (orchestra) + Circle-1 monotonic & E-H9 hairpins/sfz."""
    ccfg = cfg or ConductorConfig()
    if not graph.notes:
        return graph, ConductorReport(familyPromotions=0, hairpins=[])
    if graph.timeSigNum <= 0 or graph.timeSigDen <= 0 or not math.isfinite(float(graph.tempoBpm)) or float(graph.tempoBpm) <= 0.0:
        raise ValueError(f"Invalid graph timing: {graph.timeSigNum}/{graph.timeSigDen} @ {graph.tempoBpm}")
    secPerBeat = 60.0 / max(20.0, float(graph.tempoBpm))
    beatsPerBar = graph.timeSigNum * (4.0 / float(graph.timeSigDen))
    index = _NoteTimeIndex(graph.notes, preset)
    rawBounds = canonicalBarBoundsFromGraph(graph) if len(graph.beatTimesSec) >= 2 else []
    barSpans = [(t0, t1) for _, t0, t1 in rawBounds] if rawBounds else []
    if enableCircle2FamilyPromotion:
        promotedNotes, promotions = _promoteFamilyDynamics(
            graph.notes, index, secPerBeat, beatsPerBar, ccfg, barBounds=barSpans or None
        )
    else:
        promotedNotes = [n.model_copy() for n in graph.notes]
        promotions = 0
    secBounds = [tc.timeSec for tc in graph.tempoChanges if tc.measureNumber > 1 and tc.label]
    hairpins = list(graph.hairpins) if graph.hairpins else _consolidateHairpins(promotedNotes, index, preset, secPerBeat, ccfg, sectionBoundariesSec=secBounds)
    if barSpans and not graph.hairpins:
        promotedNotes, hairpins = _applyNeuralDynamicsAndSfz(
            promotedNotes, hairpins, graph, preset, barSpans, dynamicsPriorPath=dynamicsPriorPath,
        )
    updatedGraph = graph.model_copy(update={"notes": promotedNotes, "hairpins": hairpins})
    return updatedGraph, ConductorReport(familyPromotions=promotions, hairpins=hairpins)
