from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from engine.conductor.CadenzaAndGraceHelpers import (
    GRACE_STAGE_GAP_SEC, _clusterGraceStageIndices, _clusterOrderedIndices as _clusterNoteIndices,
    _isInsideUniformFastRun, detectFreeCadenzaRuns, detectIsolatedFlourishes, matchDtAcciaccatura,
)
from engine.conductor.NeuralOrnamentPrior import (
    DEFAULT_ORNAMENT_PRIOR_MODEL_PATH, isRegularMetronomicRun, ornamentStageUnaryBias,
    predictOrnamentPosteriors, resolveOrnamentLogPriors,
)
from engine.coupled.DomainFusionContract import evaluate3TierCircuitBreaker
from engine.Schema import CandidateNoteGraph, NoteEvent, OrnamentEvent
from engine.structure.BarGridSSOT import buildCanonicalBarWindows

_ARP_STAGE_GAP_SEC: float = 0.018
_CADENZA_CLUSTER_GAP_SEC: float = 0.025


def _resolveBarBounds(graph: CandidateNoteGraph, barBounds: list[tuple[int, float, float]] | None) -> list[tuple[int, float, float]]:
    if barBounds:
        return list(barBounds)
    wins = buildCanonicalBarWindows(
        beatTimesSec=graph.beatTimesSec, downbeatBeatIndices=graph.downbeatBeatIndices,
        timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen, tempoBpm=graph.tempoBpm,
        durationSec=graph.durationSec, leadInSec=float(getattr(graph, "leadInSec", 0.0)),
    )
    return [(w.measureNumber, float(w.startSec), float(w.endSec)) for w in wins]


def _barForTime(tSec: float, bounds: list[tuple[int, float, float]]) -> int:
    return next((bNum for bNum, _, bEnd in bounds if tSec < bEnd - 0.015), bounds[-1][0] if bounds else 1)


def _localSpb(tSec: float, beatTimes: list[float], fallbackSpb: float) -> float:
    if len(beatTimes) < 2:
        return fallbackSpb
    idx = max(0, min(len(beatTimes) - 2, int(np.searchsorted(beatTimes, tSec, side="right")) - 1))
    dt = float(beatTimes[idx + 1] - beatTimes[idx])
    return dt if 0.15 <= dt <= 2.5 else fallbackSpb


def _nearestBeatAnchor(tFirst: float, tLast: float, beatTimes: list[float]) -> float:
    if not beatTimes:
        return round(tFirst, 4)
    arr = np.asarray(beatTimes, dtype=np.float64)
    return round(tFirst if float(np.min(np.abs(arr - tFirst))) <= float(np.min(np.abs(arr - tLast))) + 0.012 else tLast, 4)


def _sustainSpans(graph: CandidateNoteGraph) -> list[tuple[float, float]]:
    return sorted((float(p.startSec), float(p.endSec)) for p in graph.pedals if int(p.ccNumber) == 64 and float(p.endSec) > float(p.startSec))


def _effectiveSoundingOffset(note: NoteEvent, sustainSpans: list[tuple[float, float]], nextSamePitchOnset: float | None) -> float:
    eff, tOn = float(note.offsetSec), float(note.onsetSec)
    for pStart, pEnd in sustainSpans:
        if pStart - 0.04 <= tOn <= pEnd:
            return max(eff, pEnd if nextSamePitchOnset is None else min(pEnd, nextSamePitchOnset))
    return eff


def _contourTurnRatioAndSpan(notes: list[NoteEvent], clusters: list[list[int]]) -> tuple[float, int, str]:
    topP = [max(notes[i].midiPitch for i in cl) for cl in clusters]
    if len(topP) < 3:
        return 1.0, 0, "none"
    span, diffs = max(topP) - min(topP), [topP[i + 1] - topP[i] for i in range(len(topP) - 1) if topP[i + 1] != topP[i]]
    if len(diffs) < 2:
        return 1.0, span, "none"
    turns = sum(1 for i in range(len(diffs) - 1) if diffs[i] * diffs[i + 1] < 0)
    return turns / float(len(diffs) - 1), span, ("up" if topP[-1] >= topP[0] else "down")


def _scanCadenzaCandidates(
    notes: list[NoteEvent], byStaff: dict[str, list[int]], bounds: list[tuple[int, float, float]], capClusters: int, companionMin: int,
) -> tuple[dict[tuple[str, int], tuple[list[int], str]], dict[tuple[str, int], tuple[list[int], int, float, int, str]]]:
    rawHits: dict[tuple[str, int], tuple[list[int], str]] = {}
    barStats: dict[tuple[str, int], tuple[list[int], int, float, int, str]] = {}
    for instId, idxs in byStaff.items():
        for bNum, bStart, bEnd in bounds:
            bIdxs = [i for i in idxs if (bStart - 0.015) <= float(notes[i].onsetSec) < (bEnd - 0.015)]
            if len(bIdxs) < companionMin:
                continue
            cls = _clusterNoteIndices(notes, bIdxs, _CADENZA_CLUSTER_GAP_SEC)
            turnRatio, span, direction = _contourTurnRatioAndSpan(notes, cls)
            barStats[(instId, bNum)] = (bIdxs, len(cls), turnRatio, span, direction)
            minSpan = 24 if len(cls) == capClusters + 1 else 18
            maxTurn = 0.25 if len(cls) == capClusters + 1 else 0.35
            if len(cls) > capClusters and span >= minSpan and turnRatio <= maxTurn:
                rawHits[(instId, bNum)] = (bIdxs, direction)
    return rawHits, barStats


def _filterYoungGenPersistence(
    staffIds: list[str], rawHits: dict[tuple[str, int], tuple[list[int], str]],
) -> tuple[dict[tuple[str, int], tuple[list[int], str]], set[int]]:
    keptHits: dict[tuple[str, int], tuple[list[int], str]] = {}
    keptBars: set[int] = set()
    for instId in staffIds:
        hitNums = sorted(bNum for (iid, bNum) in rawHits if iid == instId)
        run: list[int] = []
        for bn in hitNums + [-1]:
            if run and bn == run[-1] + 1:
                run.append(bn)
                continue
            if 1 <= len(run) <= 2:
                for okBar in run:
                    keptHits[(instId, okBar)] = rawHits[(instId, okBar)]
                    keptBars.add(okBar)
            run = [bn] if bn > 0 else []
    return keptHits, keptBars


def _detectCadenzaBars(graph: CandidateNoteGraph, bounds: list[tuple[int, float, float]]) -> tuple[list[OrnamentEvent], set[int]]:
    beatsPerBar = float(graph.timeSigNum) * (4.0 / float(max(1, graph.timeSigDen)))
    capClusters, companionMin = int(round(beatsPerBar * 6.0)) + 1, int(round(beatsPerBar * 4.5))
    byStaff: dict[str, list[int]] = {}
    for idx, n in enumerate(graph.notes):
        if not n.isAdvisoryRedNote:
            byStaff.setdefault(n.instrumentId, []).append(idx)
    rawHits, barStats = _scanCadenzaCandidates(graph.notes, byStaff, bounds, capClusters, companionMin)
    keptHits, keptBars = _filterYoungGenPersistence(list(byStaff.keys()), rawHits)
    for bNum in sorted(keptBars):
        for instId in byStaff:
            st = barStats.get((instId, bNum))
            if (instId, bNum) not in keptHits and st is not None and st[1] >= companionMin and st[3] >= 18 and st[2] <= 0.35:
                keptHits[(instId, bNum)] = (st[0], st[4])
    freeHits = detectFreeCadenzaRuns(graph.notes, byStaff, bounds, beatsPerBar, keptBars)
    keptHits = {**freeHits, **keptHits}

    boundsByBar = {bNum: (bStart, bEnd) for bNum, bStart, bEnd in bounds}
    ornaments: list[OrnamentEvent] = []
    claimed: set[int] = set()
    for (instId, bNum), (bIdxs, direction) in sorted(keptHits.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        bStart, bEnd = boundsByBar[bNum]
        ordered = sorted(bIdxs, key=lambda i: (graph.notes[i].onsetSec, graph.notes[i].midiPitch))
        claimed.update(ordered)
        ornaments.append(OrnamentEvent(
            ornamentId=f"orn_cad_{bNum}_{instId}", ornamentType="cadenza_fioritura", instrumentId=instId,
            voice=int(graph.notes[ordered[0]].voice), startSec=round(bStart, 4), endSec=round(max(bStart + 0.05, bEnd), 4),
            anchorOnsetSec=round(bStart, 4), memberNoteIndices=tuple(ordered),
            memberPitches=tuple(int(graph.notes[i].midiPitch) for i in ordered),
            direction=direction if direction in ("up", "down") else "up", realizedNoteCount=len(ordered), barNumber=bNum,
        ))
    return ornaments, claimed


def _barMedianClusterIoi(notes: list[NoteEvent], stages: list[list[int]], bounds: list[tuple[int, float, float]]) -> dict[int, float]:
    byBar: dict[int, list[float]] = {}
    for st in stages:
        t0 = float(notes[st[0]].onsetSec)
        byBar.setdefault(_barForTime(t0, bounds), []).append(t0)
    out: dict[int, float] = {}
    for bNum, ts in byBar.items():
        if len(ts) >= 8:
            pos = np.diff(sorted(ts))
            pos = pos[pos > 0.015]
            if len(pos):
                out[bNum] = float(np.percentile(pos, 75))
    return out


def _stagePitchBounds(notes: list[NoteEvent], stage: list[int]) -> tuple[int, int]:
    ps = [int(notes[i].midiPitch) for i in stage]
    return min(ps), max(ps)


def _nextSamePitchLookup(notes: list[NoteEvent], staffIndices: list[int]) -> dict[int, float | None]:
    byPitch: dict[int, list[int]] = {}
    for idx in sorted(staffIndices, key=lambda i: notes[i].onsetSec):
        byPitch.setdefault(int(notes[idx].midiPitch), []).append(idx)
    return {idx: (float(notes[idxs[k + 1]].onsetSec) if (k + 1 < len(idxs)) else None) for idxs in byPitch.values() for k, idx in enumerate(idxs)}


def _arpTimeCaps(nPitches: int, span: int, spb: float) -> tuple[float, float]:
    if span >= 14 and nPitches >= 3:
        return min(0.22, 0.39 * spb), min(0.14, 0.26 * spb)
    return (min(0.195, 0.39 * spb), min(0.13, 0.26 * spb)) if span > 12 else (min(0.14, 0.28 * spb), min(0.095, 0.19 * spb))


def _passesArpSpanShape(nStages: int, nPitches: int, span: int, direction: str, tRoll: float, minDelta: float, spb: float) -> bool:
    if span > 22 or nStages < 3:
        return False
    minNarrowRoll, minNarrowStep = max(0.038, min(0.055, 0.11 * spb)), max(0.015, min(0.022, 0.044 * spb))
    if span <= 12:
        return nPitches >= 3 and tRoll >= minNarrowRoll and minDelta >= minNarrowStep
    return tRoll >= minNarrowRoll if direction == "down" else True


def _hasIsolatedHighLeak(
    notes: list[NoteEvent], chainStages: list[list[int]], stageOnsets: list[float],
) -> bool:
    if len(chainStages) < 2 or len(chainStages[-1]) != 1:
        return False
    topNote = notes[chainStages[-1][0]]
    lowerVels = [int(notes[i].velocity) for st in chainStages[:-1] for i in st]
    lastStep = stageOnsets[-1] - stageOnsets[-2]
    prevStep = (stageOnsets[-2] - stageOnsets[-3]) if len(chainStages) >= 3 else 0.0
    stepGate = max(0.06, 2.0 * max(0.015, prevStep)) if len(chainStages) >= 3 else 0.06
    durTop = max(0.0, float(topNote.offsetSec) - float(topNote.onsetSec))
    return int(topNote.velocity) <= max(lowerVels) - 25 and lastStep >= stepGate and durTop < 0.055


def _passesArpStreamRate(
    medDelta: float, barMedIoi: float | None, span: int, direction: str, spb: float,
) -> bool:
    if barMedIoi is None or barMedIoi > min(0.16, 0.30 * spb):
        return True
    if spb < 0.36 and barMedIoi <= 0.12:
        etaMax = 0.42
    elif barMedIoi <= min(0.14, 0.28 * spb):
        etaMax = 0.55
    else:
        etaMax = 0.90 if (span > 12 and direction == "up") else 0.65
    return (medDelta / max(1e-4, barMedIoi)) <= etaMax


def _checkArpTimingAndIsolation(
    stageOnsets: list[float], nPitches: int, span: int, direction: str,
    nextStageOnset: float | None, barMedIoi: float | None, spb: float,
) -> tuple[bool, float]:
    nStages = len(stageOnsets)
    deltas = [stageOnsets[k + 1] - stageOnsets[k] for k in range(nStages - 1)]
    tRoll = stageOnsets[-1] - stageOnsets[0]
    maxTotal, maxStep = _arpTimeCaps(nPitches, span, spb)
    minRoll = max(0.014, min(0.018, 0.036 * spb))
    if not (minRoll <= tRoll <= maxTotal) or max(deltas) > maxStep:
        return False, 0.0
    if not _passesArpSpanShape(nStages, nPitches, span, direction, tRoll, min(deltas), spb):
        return False, 0.0
    medDelta = float(np.median(deltas))
    if not _passesArpStreamRate(medDelta, barMedIoi, span, direction, spb):
        return False, 0.0
    if nextStageOnset is not None:
        nextGap = nextStageOnset - stageOnsets[-1]
        gammaMin = 1.6 if span > 12 else 2.2
        if nextGap < max(max(0.08, min(0.13, 0.26 * spb)), 1.15 * tRoll) or (nextGap / max(0.015, medDelta)) < gammaMin:
            return False, 0.0
    return True, tRoll


def _passesArpHoldContinuity(
    span: int, tRoll: float, stageOnsets: list[float], stageOffs: list[float],
    minOn: float, maxOn: float, minEffOff: float, maxEffOff: float, spb: float,
) -> bool:
    chordDwell = maxEffOff - minOn
    if span > 12:
        maxPivotGap = max(stageOnsets[j + 1] - stageOffs[j] for j in range(len(stageOnsets) - 1))
        return maxPivotGap <= min(0.08, max(0.05, 0.13 * spb)) and chordDwell >= max(0.08, 1.1 * tRoll)
    return ((minEffOff - maxOn) / max(1e-4, chordDwell)) >= 0.50 and chordDwell >= max(0.12, 1.8 * tRoll)


def _validateArpeggiateCandidate(
    notes: list[NoteEvent], chainStages: list[list[int]], direction: str, nextStageOnset: float | None,
    barMedIoi: float | None, sustainSpans: list[tuple[float, float]], nxtSamePitch: dict[int, float | None], spb: float,
) -> tuple[bool, float, float]:
    allIdxs = [i for st in chainStages for i in st]
    pitches = [int(notes[i].midiPitch) for i in allIdxs]
    if len(pitches) != len(set(pitches)) or len(pitches) < 2:
        return False, 0.0, 0.0
    span = max(pitches) - min(pitches)
    stageOnsets = [min(float(notes[i].onsetSec) for i in st) for st in chainStages]
    if _hasIsolatedHighLeak(notes, chainStages, stageOnsets):
        return False, 0.0, 0.0
    okTime, tRoll = _checkArpTimingAndIsolation(stageOnsets, len(pitches), span, direction, nextStageOnset, barMedIoi, spb)
    if not okTime:
        return False, 0.0, 0.0
    effOffs = [_effectiveSoundingOffset(notes[i], sustainSpans, nxtSamePitch.get(i)) for i in allIdxs]
    stageOffs = [max(_effectiveSoundingOffset(notes[i], sustainSpans, nxtSamePitch.get(i)) for i in st) for st in chainStages]
    if not _passesArpHoldContinuity(span, tRoll, stageOnsets, stageOffs, min(stageOnsets), max(stageOnsets), min(effOffs), max(effOffs), spb):
        return False, 0.0, 0.0
    return True, min(stageOnsets), max(effOffs)


def _canAppendArpStage(
    notes: list[NoteEvent], prevStage: list[int], nxtStage: list[int],
    seenPitches: set[int], t0: float, direction: str, spb: float,
) -> tuple[bool, set[int]]:
    curLo, curHi = _stagePitchBounds(notes, prevStage)
    nxtLo, nxtHi = _stagePitchBounds(notes, nxtStage)
    nxtPitches = {int(notes[i].midiPitch) for i in nxtStage}
    if (seenPitches & nxtPitches) or not ((curHi < nxtLo) if direction == "up" else (curLo > nxtHi)):
        return False, nxtPitches
    tNxt = min(float(notes[i].onsetSec) for i in nxtStage)
    dt = tNxt - min(float(notes[i].onsetSec) for i in prevStage)
    maxTot, maxStep = min(0.22, 0.39 * spb), min(0.14, 0.26 * spb)
    minStep = max(0.014, min(0.018, 0.036 * spb))
    return (minStep <= dt <= maxStep) and ((tNxt - t0) <= maxTot), nxtPitches


def _extendMonotonicRoll(
    notes: list[NoteEvent], stages: list[list[int]], startIdx: int, direction: str, spb: float,
) -> int:
    endIdx = startIdx
    seenPitches = {int(notes[i].midiPitch) for i in stages[startIdx]}
    t0 = min(float(notes[i].onsetSec) for i in stages[startIdx])
    while endIdx + 1 < len(stages) and (endIdx - startIdx + 1) < 6:
        ok, nxtP = _canAppendArpStage(notes, stages[endIdx], stages[endIdx + 1], seenPitches, t0, direction, spb)
        if not ok:
            break
        seenPitches |= nxtP
        endIdx += 1
    return endIdx


def _barNodeOrnamentBias(graph: CandidateNoteGraph, barNum: int, kind: str) -> float:
    priors = getattr(graph, "barNodePriors", None)
    barMap = getattr(priors, "ornamentBiases", {}).get(barNum) if priors is not None else None
    return max(0.0, min(0.35, float(barMap[kind]))) if (barMap and kind in barMap) else 0.0


def _buildArpOrnamentEvent(
    graph: CandidateNoteGraph, instId: str, chain: list[list[int]], direction: str,
    minOn: float, maxEffOff: float, bNum: int, arpSeq: int,
) -> OrnamentEvent:
    memIdxs = tuple(sorted((i for st in chain for i in st), key=lambda x: (graph.notes[x].onsetSec, graph.notes[x].midiPitch)))
    anchor = _nearestBeatAnchor(minOn, max(float(graph.notes[i].onsetSec) for i in memIdxs), graph.beatTimesSec)
    return OrnamentEvent(
        ornamentId=f"orn_arp_{arpSeq + 1}", ornamentType="arpeggiate", instrumentId=instId,
        voice=int(graph.notes[memIdxs[0]].voice), startSec=round(minOn, 4),
        endSec=round(max(minOn + 0.04, maxEffOff), 4), anchorOnsetSec=anchor,
        memberNoteIndices=memIdxs, memberPitches=tuple(int(graph.notes[i].midiPitch) for i in memIdxs),
        direction=direction, realizedNoteCount=len(memIdxs), barNumber=bNum,
    )


def _arpRejectedByPriors(
    graph: CandidateNoteGraph, bNum: int, bIoi: float | None,
    stageProbs: np.ndarray | None, k: int, endK: int,
    logPriors: tuple[float, ...] | None = None,
) -> bool:
    if bIoi is None or bIoi > 0.16:
        return False
    nnBias = (sum(ornamentStageUnaryBias(stageProbs, s, 2, logClassPriors=logPriors) for s in range(k, endK + 1)) / float(endK - k + 1)) if stageProbs is not None else 0.0
    return (nnBias + _barNodeOrnamentBias(graph, bNum, "arpeggiate")) <= -0.32


def _tryMatchArpAtStage(
    graph: CandidateNoteGraph, instId: str, stages: list[list[int]], k: int,
    bounds: list[tuple[int, float, float]], barMedIoi: dict[int, float],
    sustainSpans: list[tuple[float, float]], nxtSame: dict[int, float | None],
    fallbackSpb: float, arpSeq: int, stageProbs: np.ndarray | None = None,
    logPriors: tuple[float, ...] | None = None,
) -> tuple[OrnamentEvent, int] | None:
    tStage = min(float(graph.notes[i].onsetSec) for i in stages[k])
    spb = _localSpb(tStage, graph.beatTimesSec, fallbackSpb)
    for direction in ("up", "down"):
        endK = _extendMonotonicRoll(graph.notes, stages, k, direction, spb)
        if endK <= k:
            continue
        chain = stages[k : endK + 1]
        tNext = min(float(graph.notes[i].onsetSec) for i in stages[endK + 1]) if (endK + 1 < len(stages)) else None
        bNum, bIoi = _barForTime(tStage, bounds), barMedIoi.get(_barForTime(tStage, bounds))
        ok, minOn, maxEffOff = _validateArpeggiateCandidate(graph.notes, chain, direction, tNext, bIoi, sustainSpans, nxtSame, spb)
        if ok and not _arpRejectedByPriors(graph, bNum, bIoi, stageProbs, k, endK, logPriors=logPriors):
            return _buildArpOrnamentEvent(graph, instId, chain, direction, minOn, maxEffOff, bNum, arpSeq), endK
    return None


def _detectStaffArpeggiates(
    graph: CandidateNoteGraph, instId: str, idxs: list[int],
    bounds: list[tuple[int, float, float]], sustainSpans: list[tuple[float, float]],
    fallbackSpb: float, seqStart: int, ornamentPriorPath: Path | None = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
) -> tuple[list[OrnamentEvent], set[int], int]:
    stages = _clusterNoteIndices(graph.notes, idxs, _ARP_STAGE_GAP_SEC)
    if len(stages) < 2:
        return [], set(), seqStart
    stageProbs = predictOrnamentPosteriors(graph.notes, stages, graph.beatTimesSec, bounds, fallbackSpb, modelPath=ornamentPriorPath) if (ornamentPriorPath is not None and len(stages) >= 4) else None
    logPriors = resolveOrnamentLogPriors(ornamentPriorPath) if stageProbs is not None else None
    barMedIoi, nxtSame = _barMedianClusterIoi(graph.notes, stages, bounds), _nextSamePitchLookup(graph.notes, idxs)
    out, claimed, arpSeq, k = [], set(), seqStart, 0
    while k + 1 < len(stages):
        hit = _tryMatchArpAtStage(graph, instId, stages, k, bounds, barMedIoi, sustainSpans, nxtSame, fallbackSpb, arpSeq, stageProbs, logPriors)
        if hit is None:
            k += 1
            continue
        orn, endK = hit
        arpSeq += 1
        claimed.update(orn.memberNoteIndices)
        out.append(orn)
        k = endK + 1
    return out, claimed, arpSeq


def _detectArpeggiates(
    graph: CandidateNoteGraph, bounds: list[tuple[int, float, float]], claimed: set[int],
    sustainSpans: list[tuple[float, float]], ornamentPriorPath: Path | None = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
) -> tuple[list[OrnamentEvent], set[int]]:
    fallbackSpb = 60.0 / max(20.0, float(graph.tempoBpm))
    byStaff: dict[str, list[int]] = {}
    for idx, n in enumerate(graph.notes):
        if not n.isAdvisoryRedNote and idx not in claimed:
            byStaff.setdefault(n.instrumentId, []).append(idx)
    ornaments, arpClaimed, arpSeq = [], set(), 0
    for instId, idxs in byStaff.items():
        stOrns, stClaimed, arpSeq = _detectStaffArpeggiates(graph, instId, idxs, bounds, sustainSpans, fallbackSpb, arpSeq, ornamentPriorPath)
        ornaments.extend(stOrns)
        arpClaimed.update(stClaimed)
    return ornaments, arpClaimed


def _passesBoundedGraceTiming(
    gNote: NoteEvent, hNotes: list[NoteEvent], stageOnsets: list[float], idx: int, hOn: float, dt: float, spb: float, gBias: float,
) -> bool:
    hVel = max(int(h.velocity) for h in hNotes)
    if not (max(24, int(round(0.45 * hVel))) <= int(gNote.velocity) <= hVel + 12):
        return False
    relax = 1.0 - min(0.25, gBias)
    prevIoi = (float(gNote.onsetSec) - stageOnsets[idx - 1]) if idx > 0 else 9.9
    nextIoi = (stageOnsets[idx + 2] - hOn) if (idx + 2 < len(stageOnsets)) else 9.9
    dwell = max(max(float(h.offsetSec) - float(h.onsetSec) for h in hNotes), nextIoi)
    okGapDwell = (hOn - float(gNote.offsetSec)) <= min(0.055, 0.095 * spb) and dwell >= max(1.8 * dt, 0.24 * relax * spb)
    return okGapDwell and prevIoi >= max(1.8 * dt, min(0.16, 0.34 * spb) * relax) and nextIoi >= max(1.8 * dt, min(0.15, 0.30 * spb) * relax)


def _tryBoundedGraceRescue(
    gNote: NoteEvent, hNotes: list[NoteEvent], stageOnsets: list[float], idx: int, spb: float, gBias: float,
) -> tuple[str, bool, int] | None:
    if gBias < 0.14 or len(hNotes) > 4 or _isInsideUniformFastRun(stageOnsets, idx, spb):
        return None
    gP = int(gNote.midiPitch)
    stepTargets = [int(h.midiPitch) for h in hNotes if 1 <= abs(int(h.midiPitch) - gP) <= 2]
    hOn = min(float(h.onsetSec) for h in hNotes)
    dt, maxDt = hOn - float(gNote.onsetSec), (min(0.068, 0.145 * spb) if spb < 0.36 else min(0.085, 0.24 * spb))
    if not stepTargets or not (0.014 <= dt <= maxDt):
        return None
    if not _passesBoundedGraceTiming(gNote, hNotes, stageOnsets, idx, hOn, dt, spb, gBias):
        return None
    slash = dt <= min(0.065, 0.16 * spb)
    return ("acciaccatura" if slash else "appoggiatura"), slash, min(stepTargets, key=lambda hp: abs(hp - gP))


def _graceCircuitTripped(bNum: int, barGraceCount: dict[int, int], barStageCount: dict[int, int]) -> bool:
    tot = barStageCount.get(bNum, 0)
    if tot < 5:
        return False
    tripped, _ = evaluate3TierCircuitBreaker(barGraceFrac=float(barGraceCount.get(bNum, 0) + 1) / float(tot))
    return tripped


def _buildGraceEvent(gNote: NoteEvent, gIdx: int, instId: str, oType: str, slash: bool, hostPitch: int, hOn: float, bNum: int, gSeq: int) -> OrnamentEvent:
    return OrnamentEvent(
        ornamentId=f"orn_grc_{gSeq}", ornamentType=oType, instrumentId=instId, voice=int(gNote.voice),
        startSec=round(float(gNote.onsetSec), 4), endSec=round(max(float(gNote.onsetSec) + 0.02, hOn), 4),
        anchorOnsetSec=round(hOn, 4), memberNoteIndices=(gIdx,), memberPitches=(int(gNote.midiPitch),),
        slash=slash, auxPitch=hostPitch, realizedNoteCount=1, barNumber=bNum,
    )


def _evalGraceCandidate(
    graph: CandidateNoteGraph, gIdx: int, hNotes: list[NoteEvent], stageOnsets: list[float],
    k: int, bNum: int, spb: float, barMedIoi: dict[int, float],
    stageProbs: np.ndarray | None, logPriors: tuple[float, ...] | None,
) -> tuple[str, bool, int] | None:
    gBias = max(-0.35, min(0.35, ornamentStageUnaryBias(stageProbs, k, 1, logClassPriors=logPriors) + _barNodeOrnamentBias(graph, bNum, "acciaccatura")))
    res = matchDtAcciaccatura(graph.notes[gIdx], hNotes, stageOnsets, k, spb, barMedIoi.get(bNum))
    if res is not None and abs(res[2] - int(graph.notes[gIdx].midiPitch)) <= 2 and gBias <= -0.32:
        return None
    return res if res is not None else _tryBoundedGraceRescue(graph.notes[gIdx], hNotes, stageOnsets, k, spb, gBias)


def _countStagesPerBar(stageOnsets: list[float], bounds: list[tuple[int, float, float]]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for tOn in stageOnsets:
        bn = _barForTime(tOn, bounds)
        counts[bn] = counts.get(bn, 0) + 1
    return counts


def _detectStaffGraces(
    graph: CandidateNoteGraph, instId: str, idxs: list[int], bounds: list[tuple[int, float, float]],
    firstBarStart: float, fallbackSpb: float, seqStart: int, ornamentPriorPath: Path | None = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
) -> tuple[list[OrnamentEvent], set[int], int]:
    stages = _clusterGraceStageIndices(graph.notes, idxs, GRACE_STAGE_GAP_SEC)
    if len(stages) < 2:
        return [], set(), seqStart
    stageProbs = predictOrnamentPosteriors(graph.notes, stages, graph.beatTimesSec, bounds, fallbackSpb, modelPath=ornamentPriorPath) if (ornamentPriorPath is not None and len(stages) >= 4) else None
    logPriors = resolveOrnamentLogPriors(ornamentPriorPath) if stageProbs is not None else None
    barMedIoi, stageOnsets = _barMedianClusterIoi(graph.notes, stages, bounds), [min(float(graph.notes[i].onsetSec) for i in st) for st in stages]
    barStageCount, barGraceCount = _countStagesPerBar(stageOnsets, bounds), {}
    out, claimed, gSeq, k = [], set(), seqStart, 0
    while k + 1 < len(stages):
        if len(stages[k]) != 1 or stageOnsets[k + 1] <= firstBarStart + 0.08:
            k += 1
            continue
        gIdx, hNotes, hOn = stages[k][0], [graph.notes[i] for i in stages[k + 1]], stageOnsets[k + 1]
        bNum, spb = _barForTime(hOn, bounds), _localSpb(hOn, graph.beatTimesSec, fallbackSpb)
        if isRegularMetronomicRun(stageOnsets, k, spb) or _graceCircuitTripped(bNum, barGraceCount, barStageCount):
            k += 1
            continue
        res = _evalGraceCandidate(graph, gIdx, hNotes, stageOnsets, k, bNum, spb, barMedIoi, stageProbs, logPriors)
        if res is None:
            k += 1
            continue
        gSeq += 1
        claimed.add(gIdx)
        barGraceCount[bNum] = barGraceCount.get(bNum, 0) + 1
        out.append(_buildGraceEvent(graph.notes[gIdx], gIdx, instId, res[0], res[1], res[2], hOn, bNum, gSeq))
        k += 2
    return out, claimed, gSeq


def _detectGraces(
    graph: CandidateNoteGraph, bounds: list[tuple[int, float, float]], claimed: set[int],
    ornamentPriorPath: Path | None = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
) -> tuple[list[OrnamentEvent], set[int]]:
    fallbackSpb = 60.0 / max(20.0, float(graph.tempoBpm))
    firstBarStart = bounds[0][1] if bounds else 0.0
    byStaff: dict[str, list[int]] = {}
    for idx, n in enumerate(graph.notes):
        if not n.isAdvisoryRedNote and idx not in claimed:
            byStaff.setdefault(n.instrumentId, []).append(idx)
    ornaments, graceClaimed, gSeq = detectIsolatedFlourishes(graph, byStaff, bounds, fallbackSpb, 0)
    for instId, idxs in byStaff.items():
        remIdxs = [i for i in idxs if i not in graceClaimed]
        stOrns, stClaimed, gSeq = _detectStaffGraces(
            graph, instId, remIdxs, bounds, firstBarStart, fallbackSpb, gSeq, ornamentPriorPath
        )
        ornaments.extend(stOrns)
        graceClaimed.update(stClaimed)
    return ornaments, graceClaimed


def promoteHigherOrderOrnaments(
    graph: CandidateNoteGraph, *, barBounds: list[tuple[int, float, float]] | None = None,
    stateTensor: Any = None, ornamentPriorPath: Path | None = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
) -> tuple[CandidateNoteGraph, list[OrnamentEvent]]:
    """Wave-4 SSA Higher-Order Ornament Promoter (`localSpb`-scaled arpeggiate, grace, cadenza; 0 onsetSec mutation)."""
    if not graph.notes:
        if stateTensor is not None and "ornamentLedger" not in stateTensor.slots:
            stateTensor.commitSlot("ornamentLedger", "OrnamentPromoter", [])
        return graph, []
    bounds, sustainSpans = _resolveBarBounds(graph, barBounds), _sustainSpans(graph)
    cadOrns, cadClaimed = _detectCadenzaBars(graph, bounds)
    arpOrns, arpClaimed = _detectArpeggiates(graph, bounds, cadClaimed, sustainSpans, ornamentPriorPath)
    grcOrns, _ = _detectGraces(graph, bounds, cadClaimed | arpClaimed, ornamentPriorPath)
    allOrns = sorted(cadOrns + arpOrns + grcOrns, key=lambda o: (o.startSec, o.instrumentId, o.ornamentId))
    idxToOrnId = {mIdx: orn.ornamentId for orn in allOrns for mIdx in orn.memberNoteIndices}
    updatedNotes = [(n.model_copy(update={"ornamentId": idxToOrnId[i]}) if i in idxToOrnId else n) for i, n in enumerate(graph.notes)]
    protectedBars = sorted({o.barNumber for o in allOrns if o.ornamentType in ("cadenza_fioritura", "arpeggiate")})
    newGraph = graph.model_copy(update={"notes": updatedNotes, "ornaments": allOrns, "ornamentProtectedBars": protectedBars})
    if stateTensor is not None and "ornamentLedger" not in stateTensor.slots:
        stateTensor.commitSlot("ornamentLedger", "OrnamentPromoter", allOrns)
    return newGraph, allOrns
