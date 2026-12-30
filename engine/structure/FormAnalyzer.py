from __future__ import annotations

from bisect import bisect_left
import math
from operator import itemgetter
import numpy as np

from engine.coupled.StateTensor import MotifLedger, StateTensor
from engine.Schema import CandidateNoteGraph, FormMarkerEvent, InstrumentationPreset, OctaveShiftEvent
from engine.structure.BarGridSSOT import beatsPerBarForMeter, canonicalBarBoundsFromGraph, resolveBeatStepForMeter
from engine.structure.BeatTracker import mapTimeToFractionalBeat

_OCTAVE_DOWN_BASS_IDS = frozenset({"contrabass", "double_bass", "contrabassoon"})
_EXTREME_8VA_TRIGGER_MIDI: int = 95
_SUPER_EXTREME_8VA_MIDI: int = 96
_EXTREME_8VB_TRIGGER_MIDI: int = 27
_FERMATA_REL_RATIO: float = 1.65


def _safeMeterAndTempo(graph: CandidateNoteGraph) -> tuple[int, int, float]:
    tsNum = int(graph.timeSigNum) if (isinstance(graph.timeSigNum, (int, np.integer)) and int(graph.timeSigNum) > 0) else 4
    tsDen = int(graph.timeSigDen) if (isinstance(graph.timeSigDen, (int, np.integer)) and int(graph.timeSigDen) > 0) else 4
    bpmRaw = float(graph.tempoBpm)
    return tsNum, tsDen, (bpmRaw if (math.isfinite(bpmRaw) and bpmRaw > 0.0) else 100.0)


def _estimateTotalMeasures(graph: CandidateNoteGraph) -> int:
    tsNum, tsDen, bpm = _safeMeterAndTempo(graph)
    beatsPerBar = beatsPerBarForMeter(tsNum, tsDen)
    if graph.quantizedSlots:
        measureDivs = max(1, int(round(beatsPerBar * 24)))
        return max(1, int(math.ceil(max(s.endDiv for s in graph.quantizedSlots) / float(measureDivs))))
    if tsNum == graph.timeSigNum and tsDen == graph.timeSigDen and math.isfinite(float(graph.durationSec)):
        return max(1, len(canonicalBarBoundsFromGraph(graph)))
    bts = list(graph.beatTimesSec or ())
    if len(bts) >= 2:
        return max(1, int(math.ceil(len(bts) / max(1.0, beatsPerBar))))
    finiteEnd = max((n.offsetSec for n in graph.notes if math.isfinite(n.offsetSec)), default=0.0)
    return max(1, int(math.ceil((finiteEnd * bpm / 60.0) / max(1.0, beatsPerBar))))


def _measureIndexForSec(timeSec: float, graph: CandidateNoteGraph, totalMeasures: int) -> int:
    if totalMeasures <= 0 or not math.isfinite(timeSec):
        return 0
    tsNum, tsDen, bpm = _safeMeterAndTempo(graph)
    spb = 60.0 / max(20.0, bpm)
    bts = list(graph.beatTimesSec or ())
    stepBeats = max(1e-6, resolveBeatStepForMeter(tsNum, tsDen, bts, spb, None))
    b = mapTimeToFractionalBeat(timeSec, bts, bpm) if len(bts) >= 2 else max(0.0, (timeSec - max(0.0, float(getattr(graph, "leadInSec", 0.0)))) / spb)
    return max(0, min(totalMeasures - 1, int(max(0.0, b) // stepBeats))) if math.isfinite(b) else 0


def _buildBarChromaRhythmFeatures(graph: CandidateNoteGraph, totalMeasures: int) -> np.ndarray:
    """Build L2-normalized 16D feature vector per measure: 12D pitch-class chroma + balanced 4D density/register."""
    feats = np.zeros((max(0, totalMeasures), 16), dtype=np.float64)
    if not graph.notes or totalMeasures <= 0:
        return feats
    pitchesByBar: list[list[int]] = [[] for _ in range(totalMeasures)]
    velsByBar: list[list[int]] = [[] for _ in range(totalMeasures)]
    for n in graph.notes:
        if getattr(n, "isAdvisoryRedNote", False) or n.midiPitch < 0 or not math.isfinite(n.onsetSec):
            continue
        mI = _measureIndexForSec(n.onsetSec, graph, totalMeasures)
        feats[mI, n.midiPitch % 12] += max(0.05, min(2.0, n.durationSec)) * (n.velocity / 80.0)
        pitchesByBar[mI].append(n.midiPitch)
        velsByBar[mI].append(n.velocity)
    maxCnt = max((len(p) for p in pitchesByBar), default=1)
    for mI in range(totalMeasures):
        cNorm = float(np.linalg.norm(feats[mI, :12]))
        if cNorm > 1e-8:
            feats[mI, :12] /= cNorm
        ps, vs = pitchesByBar[mI], velsByBar[mI]
        if ps:
            sVec = np.array([
                len(ps) / float(max(1, maxCnt)),
                float(np.clip((float(np.mean(ps)) - 21.0) / 87.0, 0.0, 1.0)),
                float(np.clip((max(ps) - min(ps)) / 87.0, 0.0, 1.0)),
                float(np.clip(float(np.mean(vs)) / 127.0, 0.0, 1.0)),
            ], dtype=np.float64)
            sNorm = float(np.linalg.norm(sVec))
            if sNorm > 1e-8:
                feats[mI, 12:16] = 0.45 * (sVec / sNorm)
        rowNorm = float(np.linalg.norm(feats[mI]))
        if rowNorm > 1e-8:
            feats[mI] /= rowNorm
    return feats


def _secToBeat(tSec: float, graph: CandidateNoteGraph, spb: float) -> float:
    return mapTimeToFractionalBeat(tSec, graph.beatTimesSec, graph.tempoBpm) if len(graph.beatTimesSec) >= 2 else tSec / spb


def _beatSpan(t0: float, t1: float, graph: CandidateNoteGraph, spb: float) -> float:
    if len(graph.beatTimesSec) >= 2:
        return max(0.0, mapTimeToFractionalBeat(t1, graph.beatTimesSec, graph.tempoBpm) - mapTimeToFractionalBeat(t0, graph.beatTimesSec, graph.tempoBpm))
    return max(0.0, (t1 - t0) / spb)


def _clusterInstrumentNotes(notes: list, localSpb: float = 0.50) -> list[tuple[float, float, int, int]]:
    from engine.conductor.ChordClusterSSOT import clusterNotesByOnset

    notes.sort(key=lambda n: (n.onsetSec, -n.midiPitch))
    return [
        (grp[0].onsetSec, max(x.offsetSec for x in grp), min(x.midiPitch for x in grp), max(x.midiPitch for x in grp))
        for grp in clusterNotesByOnset(notes, 0.035, onsetKey=lambda n: float(n.onsetSec), localSpb=localSpb)
    ]


def _beatToSec(beatIdx: float, graph: CandidateNoteGraph, spb: float) -> float:
    if not math.isfinite(beatIdx):
        return 0.0
    bts = graph.beatTimesSec
    safeSpb = spb if (math.isfinite(spb) and spb > 0.0) else 0.5
    if len(bts) >= 2:
        posDiffs = [float(bts[i + 1]) - float(bts[i]) for i in range(len(bts) - 1) if float(bts[i + 1]) - float(bts[i]) > 1e-4]
        medStep = float(np.median(posDiffs)) if posDiffs else max(0.05, safeSpb)
        k = int(math.floor(beatIdx))
        if k < 0:
            step0 = (float(bts[1]) - float(bts[0])) if (float(bts[1]) - float(bts[0])) > 1e-4 else medStep
            return max(0.0, float(bts[0]) + beatIdx * step0)
        if k >= len(bts) - 1:
            stepEnd = (float(bts[-1]) - float(bts[-2])) if (float(bts[-1]) - float(bts[-2])) > 1e-4 else medStep
            return float(bts[-1]) + (beatIdx - (len(bts) - 1)) * stepEnd
        return float(bts[k]) + (beatIdx - k) * max(0.0, float(bts[k + 1]) - float(bts[k]))
    return max(0.0, beatIdx * safeSpb)


def _snapOctaveEndpoints(sT: float, eT: float, lastPeakT: float, graph: CandidateNoteGraph, spb: float) -> tuple[float, float]:
    tsNum, tsDen, _ = _safeMeterAndTempo(graph)
    bpb = max(1e-6, resolveBeatStepForMeter(tsNum, tsDen, graph.beatTimesSec, spb, None))
    bS, bE, bPk = _secToBeat(sT, graph, spb), _secToBeat(eT, graph, spb), _secToBeat(lastPeakT, graph, spb)
    barS = round(bS / bpb) * bpb
    bSSnap = float(barS) if abs(bS - barS) <= 0.35 else float(round(bS))
    barEFloor = math.floor(bE / bpb) * bpb
    bESnap = float(barEFloor) if (barEFloor > bSSnap and bPk < barEFloor - 0.05 and (bE - barEFloor) <= 2.2) else max(bSSnap + 1.0, float(math.ceil(bE - 0.05)))
    return _beatToSec(bSSnap, graph, spb), _beatToSec(bESnap, graph, spb)


def _isClusterUnsafe(c: tuple[float, float, int, int], isHigh: bool, minSafeHigh: int, maxSafeLow: int) -> bool:
    return (c[2] < minSafeHigh) if isHigh else (c[3] > maxSafeLow)


_CLUSTER_ONSET = itemgetter(0)


def _clustersInWindow(clusters: list[tuple[float, float, int, int]], sT: float, eT: float) -> list[tuple[float, float, int, int]]:
    lo = bisect_left(clusters, sT - 0.015, key=_CLUSTER_ONSET)
    hi = bisect_left(clusters, eT - 1e-4, key=_CLUSTER_ONSET)
    return clusters[lo:hi]


def _safeInnerRange(badMask: list[bool]) -> tuple[int, int] | None:
    lo, hi = 0, len(badMask)
    while lo < hi and badMask[lo]:
        lo += 1
    while hi > lo and badMask[hi - 1]:
        hi -= 1
    return None if (lo >= hi or any(badMask[lo:hi])) else (lo, hi)


def _trimUnsafeOctaveEndpoints(
    clusters: list[tuple[float, float, int, int]], sT: float, eT: float, isHigh: bool,
    graph: CandidateNoteGraph, spb: float, minSafeHigh: int = 67, maxSafeLow: int = 45,
) -> tuple[float, float] | None:
    inside = _clustersInWindow(clusters, sT, eT)
    if not inside:
        return None
    badMask = [_isClusterUnsafe(c, isHigh, minSafeHigh, maxSafeLow) for c in inside]
    if not any(badMask):
        return sT, eT
    bounds = _safeInnerRange(badMask)
    if bounds is None:
        return None
    lo, hi = bounds
    newS, newE = sT, eT
    if lo > 0:
        bNext = _secToBeat(inside[lo][0], graph, spb)
        newS = max(sT, _beatToSec(float(math.floor(bNext + 1e-4)), graph, spb))
        if inside[lo - 1][0] >= newS - 0.015:
            newS = _beatToSec(float(math.ceil(bNext - 1e-4)), graph, spb)
    if hi < len(inside):
        newE = min(eT, _beatToSec(float(math.floor(_secToBeat(inside[hi][0], graph, spb) + 1e-4)), graph, spb))
    if newE <= newS + 0.1:
        return None
    recheck = _clustersInWindow(clusters, newS, newE)
    return (newS, newE) if recheck and not any(_isClusterUnsafe(c, isHigh, minSafeHigh, maxSafeLow) for c in recheck) else None


def _flushOctaveRun(
    shifts: list[OctaveShiftEvent], clusters: list[tuple[float, float, int, int]],
    runStart: int, endIdx: int, runHasPeak: bool, runCount: int, lastPeakIdx: int,
    instId: str, shiftType: str, triggerMidi: int, minNotes: int, minBeats: float,
    graph: CandidateNoteGraph, spb: float, minSafeHigh: int = 67, maxSafeLow: int = 45,
) -> None:
    if runStart < 0 or not runHasPeak or runCount < minNotes:
        return
    isHigh = shiftType == "8va"
    sT, eT = _snapOctaveEndpoints(clusters[runStart][0], clusters[endIdx][1], clusters[max(runStart, lastPeakIdx)][0], graph, spb)
    trimmed = _trimUnsafeOctaveEndpoints(clusters, sT, eT, isHigh, graph, spb, minSafeHigh=minSafeHigh, maxSafeLow=maxSafeLow)
    if trimmed is None:
        return
    sT, eT = trimmed
    kept = _clustersInWindow(clusters, sT, eT)
    hasPeak = any((c[3] >= triggerMidi) if isHigh else (c[2] <= triggerMidi) for c in kept)
    if len(kept) < minNotes or not hasPeak or _beatSpan(sT, eT, graph, spb) < minBeats:
        return
    sR, eR = round(sT, 4), round(eT, 4)
    if eR > sR:
        shifts.append(OctaveShiftEvent(instrumentId=instId, shiftType=shiftType, startSec=sR, endSec=eR))  # type: ignore[arg-type]


def _scanOctaveShiftRuns(
    clusters: list[tuple[float, float, int, int]], instId: str, shiftType: str,
    triggerMidi: int, sustainMidi: int, isHigh: bool, minNotes: int, minBeats: float,
    graph: CandidateNoteGraph, spb: float, minSafeHigh: int = 67, maxSafeLow: int = 45,
) -> list[OctaveShiftEvent]:
    shifts: list[OctaveShiftEvent] = []
    runStart, runHasPeak, runCount, lastPeakIdx = -1, False, 0, -1
    for idx, (_, _, loP, hiP) in enumerate(clusters):
        qualifies = (loP >= sustainMidi and hiP >= sustainMidi) if isHigh else (hiP <= sustainMidi)
        isPeak = (hiP >= triggerMidi) if isHigh else (loP <= triggerMidi)
        if qualifies:
            if runStart < 0:
                runStart, runHasPeak, runCount, lastPeakIdx = idx, isPeak, 1, (idx if isPeak else -1)
            else:
                runCount += 1
                if isPeak:
                    runHasPeak, lastPeakIdx = True, idx
        else:
            _flushOctaveRun(shifts, clusters, runStart, idx - 1, runHasPeak, runCount, lastPeakIdx, instId, shiftType, triggerMidi, minNotes, minBeats, graph, spb, minSafeHigh, maxSafeLow)
            runStart, runHasPeak, runCount, lastPeakIdx = -1, False, 0, -1
    _flushOctaveRun(shifts, clusters, runStart, len(clusters) - 1, runHasPeak, runCount, lastPeakIdx, instId, shiftType, triggerMidi, minNotes, minBeats, graph, spb, minSafeHigh, maxSafeLow)
    return shifts


def _gapIsSafeForOctaveMerge(
    clusters: list[tuple[float, float, int, int]], t0: float, t1: float,
    isHigh: bool, minSafeHigh: int = 67, maxSafeLow: int = 45,
) -> bool:
    for cT0, _, loP, hiP in clusters:
        if (t0 - 0.015) <= cT0 < (t1 + 0.015):
            if (isHigh and loP < minSafeHigh) or ((not isHigh) and hiP > maxSafeLow):
                return False
    return True


def _mergeOctaveShifts(
    shifts: list[OctaveShiftEvent], graph: CandidateNoteGraph, spb: float,
    clustersByInst: dict[str, list[tuple[float, float, int, int]]] | None = None,
    minSafeHigh: int = 67, maxSafeLow: int = 45,
) -> list[OctaveShiftEvent]:
    shifts.sort(key=lambda s: (s.instrumentId, s.shiftType, s.startSec))
    merged: list[OctaveShiftEvent] = []
    for sh in shifts:
        canMerge = (
            bool(merged) and merged[-1].instrumentId == sh.instrumentId
            and merged[-1].shiftType == sh.shiftType and _beatSpan(merged[-1].endSec, sh.startSec, graph, spb) <= 1.0
        )
        if canMerge and clustersByInst is not None:
            canMerge = _gapIsSafeForOctaveMerge(clustersByInst.get(sh.instrumentId, []), merged[-1].endSec, sh.startSec, sh.shiftType == "8va", minSafeHigh, maxSafeLow)
        if canMerge:
            merged[-1] = merged[-1].model_copy(update={"endSec": max(merged[-1].endSec, sh.endSec)})
        else:
            merged.append(sh)
    return merged


def _resolveOctaveStaffIds(preset: InstrumentationPreset) -> tuple[set[str], set[str]]:
    trebleIds = {i.id for i in preset.instruments if i.clefSign == "G"}
    bassIds = {i.id for i in preset.instruments if i.clefSign == "F" and i.transposeSemitones > -12 and i.id not in _OCTAVE_DOWN_BASS_IDS}
    return trebleIds, bassIds


def _groupRealNotesByInstrument(notes: list) -> dict[str, list]:
    byInst: dict[str, list] = {}
    for n in notes:
        if not getattr(n, "isAdvisoryRedNote", False) and n.midiPitch >= 0:
            byInst.setdefault(n.instrumentId, []).append(n)
    return byInst


def _beatWindowsForGraph(
    graph: CandidateNoteGraph, spb: float, clusters: list[tuple[float, float, int, int]],
) -> list[tuple[float, float]]:
    bts = list(graph.beatTimesSec or ())
    if len(bts) >= 2:
        return [(float(bts[i]), float(bts[i + 1])) for i in range(len(bts) - 1) if float(bts[i + 1]) > float(bts[i]) + 0.05]
    tMax = max((c[1] for c in clusters), default=0.0)
    nB = max(1, int(math.ceil(tMax / max(0.05, spb))))
    return [(k * spb, (k + 1) * spb) for k in range(nB)]


def _hasCoveringOctaveShift(
    existing: list[OctaveShiftEvent], instId: str, shiftType: str, bS: float, bE: float,
) -> bool:
    return any(
        e.instrumentId == instId and e.shiftType == shiftType and e.startSec <= bS + 0.02 and e.endSec >= bE - 0.02
        for e in existing
    )


def _scanExtremeSingleBeat8va(
    clusters: list[tuple[float, float, int, int]], instId: str, existing: list[OctaveShiftEvent],
    graph: CandidateNoteGraph, spb: float, effMinSafeHigh: int,
) -> list[OctaveShiftEvent]:
    out: list[OctaveShiftEvent] = []
    for bS, bE in _beatWindowsForGraph(graph, spb, clusters):
        inside = _clustersInWindow(clusters, bS, bE)
        if not inside:
            continue
        hiP = max(c[3] for c in inside)
        minCnt = 1 if hiP >= _SUPER_EXTREME_8VA_MIDI else 3
        if len(inside) < minCnt or hiP < _EXTREME_8VA_TRIGGER_MIDI or min(c[2] for c in inside) < effMinSafeHigh:
            continue
        if _hasCoveringOctaveShift(existing, instId, "8va", bS, bE):
            continue
        sR, eR = round(bS, 4), round(bE, 4)
        if eR > sR:
            out.append(OctaveShiftEvent(instrumentId=instId, shiftType="8va", startSec=sR, endSec=eR))
    return out


def _scanExtremeSingleBeat8vb(
    clusters: list[tuple[float, float, int, int]], instId: str, existing: list[OctaveShiftEvent],
    graph: CandidateNoteGraph, spb: float, effMaxSafeLow: int,
) -> list[OctaveShiftEvent]:
    out: list[OctaveShiftEvent] = []
    for bS, bE in _beatWindowsForGraph(graph, spb, clusters):
        inside = _clustersInWindow(clusters, bS, bE)
        if not inside or min(c[2] for c in inside) > _EXTREME_8VB_TRIGGER_MIDI or max(c[3] for c in inside) > effMaxSafeLow:
            continue
        if _hasCoveringOctaveShift(existing, instId, "8vb", bS, bE):
            continue
        sR, eR = round(bS, 4), round(bE, 4)
        if eR > sR:
            out.append(OctaveShiftEvent(instrumentId=instId, shiftType="8vb", startSec=sR, endSec=eR))
    return out


def detectOctaveShifts(
    graph: CandidateNoteGraph, preset: InstrumentationPreset,
    highTriggerMidi: int = 91, highSustainMidi: int = 72, lowTriggerMidi: int = 31, lowSustainMidi: int = 43,
    minNotes: int = 4, minBeats: float = 2.0, minSafeHigh: int | None = None, maxSafeLow: int | None = None,
) -> list[OctaveShiftEvent]:
    """Detect publication-grade 8va/8vb spans plus 1-beat extreme-ledger (>=95 / <=27) tiers."""
    shifts: list[OctaveShiftEvent] = []
    trebleIds, bassIds = _resolveOctaveStaffIds(preset)
    _, _, bpm = _safeMeterAndTempo(graph)
    spb = 60.0 / max(20.0, bpm)
    effMinSafeHigh = int(minSafeHigh) if minSafeHigh is not None else min(67, int(highSustainMidi))
    effMaxSafeLow = int(maxSafeLow) if maxSafeLow is not None else max(45, int(lowSustainMidi))
    clustersByInst: dict[str, list[tuple[float, float, int, int]]] = {}
    for instId, notes in _groupRealNotesByInstrument(graph.notes).items():
        if not notes:
            continue
        clusters = _clusterInstrumentNotes(notes, localSpb=spb)
        clustersByInst[instId] = clusters
        if instId in trebleIds:
            base8va = _scanOctaveShiftRuns(clusters, instId, "8va", highTriggerMidi, highSustainMidi, True, minNotes, minBeats, graph, spb, effMinSafeHigh, effMaxSafeLow)
            shifts.extend(base8va)
            shifts.extend(_scanExtremeSingleBeat8va(clusters, instId, base8va, graph, spb, effMinSafeHigh))
        if instId in bassIds:
            base8vb = _scanOctaveShiftRuns(clusters, instId, "8vb", lowTriggerMidi, lowSustainMidi, False, minNotes, minBeats, graph, spb, effMinSafeHigh, effMaxSafeLow)
            shifts.extend(base8vb)
            shifts.extend(_scanExtremeSingleBeat8vb(clusters, instId, base8vb, graph, spb, effMaxSafeLow))
    return _mergeOctaveShifts(shifts, graph, spb, clustersByInst=clustersByInst, minSafeHigh=effMinSafeHigh, maxSafeLow=effMaxSafeLow)


def _addFormMarker(
    markers: list[FormMarkerEvent], seenKeys: set[tuple[int, str, str]], totalMeasures: int,
    mNum: int, mType: str, label: str = "", placement: str = "left",
) -> None:
    mClamped = max(1, min(totalMeasures, int(mNum)))
    k = (mClamped, mType, placement)
    if k not in seenKeys:
        seenKeys.add(k)
        markers.append(FormMarkerEvent(measureNumber=mClamped, markerType=mType, label=label, placement=placement))  # type: ignore[arg-type]


def _localPrevBeatMedian(bts: list[float], bStart: int, bEnd: int, excludePenultimate: bool = False) -> float | None:
    lo = max(0, bStart - 4)
    hi = max(lo + 1, bEnd - 2) if (excludePenultimate and (bEnd - 1 - lo) >= 4) else (bEnd - 1)
    prevDts = [float(bts[k + 1]) - float(bts[k]) for k in range(lo, hi) if float(bts[k + 1]) - float(bts[k]) > 0.05]
    return float(np.median(prevDts)) if prevDts else None


def _hasPreTransitionFermata(graph: CandidateNoteGraph, prevM: int, beatsPerBar: int) -> bool:
    from engine.structure.BarGridSSOT import measureBeatSpan

    bts = graph.beatTimesSec
    if prevM < 1 or len(bts) < 2:
        return False
    bStart, bEnd = measureBeatSpan(prevM, graph.downbeatBeatIndices, beatsPerBar, len(bts))
    if bEnd <= bStart or bEnd >= len(bts):
        return False
    lastBeatDt = float(bts[bEnd]) - float(bts[bEnd - 1])
    medPrevDt = _localPrevBeatMedian(bts, bStart, bEnd)
    return medPrevDt is not None and (lastBeatDt / medPrevDt) >= _FERMATA_REL_RATIO


def _countBarAttackClusters(realOnsets: list[float], t0: float, t1: float, localSpb: float = 0.50) -> int:
    from engine.conductor.ChordClusterSSOT import clusterNotesByOnset

    bOn = sorted(t for t in realOnsets if t0 - 0.05 <= t < t1)
    return len(clusterNotesByOnset(bOn, 0.04, onsetKey=float, localSpb=localSpb))


def _detectInteriorPhraseFermatas(
    graph: CandidateNoteGraph, beatsPerBar: int, markers: list[FormMarkerEvent], seenKeys: set[tuple[int, str, str]], totalMeasures: int,
) -> None:
    from engine.structure.BarGridSSOT import measureBeatSpan

    bts = graph.beatTimesSec
    if len(bts) < 2 * beatsPerBar + 1:
        return
    realOnsets = [n.onsetSec for n in graph.notes if not getattr(n, "isAdvisoryRedNote", False)]
    for mNum in range(2, totalMeasures):
        bStart, bEnd = measureBeatSpan(mNum, graph.downbeatBeatIndices, beatsPerBar, len(bts))
        if bEnd <= bStart or bEnd + 1 >= len(bts):
            break
        lastDt, nextDt = float(bts[bEnd] - bts[bEnd - 1]), float(bts[bEnd + 1] - bts[bEnd])
        medPrevDt = _localPrevBeatMedian(bts, bStart, bEnd, excludePenultimate=True)
        if medPrevDt is None or nextDt > 0.78 * lastDt:
            continue
        ratio = lastDt / medPrevDt
        if ratio < _FERMATA_REL_RATIO and not (ratio >= 1.45 and nextDt <= 0.72 * lastDt):
            continue
        if _countBarAttackClusters(realOnsets, float(bts[bStart]), float(bts[bEnd]), localSpb=medPrevDt) <= 8:
            _addFormMarker(markers, seenKeys, totalMeasures, mNum, "fermata", placement="right")


def _detectTempoBoundaryMarkers(
    graph: CandidateNoteGraph, markers: list[FormMarkerEvent], seenKeys: set[tuple[int, str, str]], totalMeasures: int,
) -> None:
    tcs = sorted(graph.tempoChanges, key=lambda t: t.measureNumber)
    tsNum, tsDen, bpm = _safeMeterAndTempo(graph)
    beatsPerBar = max(1, int(round(resolveBeatStepForMeter(tsNum, tsDen, graph.beatTimesSec, 60.0 / max(20.0, bpm), None))))
    for idx in range(1, len(tcs)):
        prevTc, curTc = tcs[idx - 1], tcs[idx]
        relJump = abs(curTc.tempoBpm - prevTc.tempoBpm) / max(20.0, prevTc.tempoBpm)
        if curTc.measureNumber > 1 and (bool(curTc.label.strip()) or relJump >= 0.45):
            _addFormMarker(markers, seenKeys, totalMeasures, curTc.measureNumber - 1, "double_barline", label=curTc.label, placement="right")
            if _hasPreTransitionFermata(graph, curTc.measureNumber - 1, beatsPerBar):
                _addFormMarker(markers, seenKeys, totalMeasures, curTc.measureNumber - 1, "fermata", placement="right")
    _detectInteriorPhraseFermatas(graph, beatsPerBar, markers, seenKeys, totalMeasures)


def _detectSsmRepeatMarkers(
    ssm: np.ndarray, totalMeasures: int, markers: list[FormMarkerEvent], seenKeys: set[tuple[int, str, str]],
) -> None:
    startM = 0
    while startM <= totalMeasures - 16:
        matchedL = 0
        for L in range(8, min(33, (totalMeasures - startM) // 2 + 1)):
            diagVals = [float(ssm[startM + k, startM + L + k]) for k in range(L)]
            bodySim = float(np.mean(diagVals[:-2])) if L > 4 else float(np.mean(diagVals))
            if bodySim >= 0.945 and float(np.min(diagVals[:-2])) >= 0.86:
                _addFormMarker(markers, seenKeys, totalMeasures, startM + 1, "repeat_start", placement="left")
                _addFormMarker(markers, seenKeys, totalMeasures, startM + L, "repeat_end", placement="right")
                if float(np.mean(diagVals[-2:])) < 0.85:
                    _addFormMarker(markers, seenKeys, totalMeasures, startM + L - 1, "ending_1", label="1.", placement="left")
                    _addFormMarker(markers, seenKeys, totalMeasures, startM + L, "ending_1", label="1.", placement="right")
                    e2Start = startM + L + 1
                    _addFormMarker(markers, seenKeys, totalMeasures, e2Start, "ending_2", label="2.", placement="left")
                    _addFormMarker(markers, seenKeys, totalMeasures, min(totalMeasures, e2Start + 1), "ending_2", label="2.", placement="right")
                matchedL = L
                break
        startM += (2 * matchedL) if matchedL > 0 else 1


def _detectOrchestralRehearsalMarkers(
    ssm: np.ndarray, totalMeasures: int, markers: list[FormMarkerEvent], seenKeys: set[tuple[int, str, str]],
) -> None:
    novelty = np.zeros(totalMeasures, dtype=np.float64)
    kRad = 4
    offDiag = ~np.eye(kRad, dtype=bool)
    for m in range(kRad, totalMeasures - kRad):
        aBlk, bBlk = ssm[m - kRad : m, m - kRad : m], ssm[m : m + kRad, m : m + kRad]
        if float(ssm[m, m]) < 0.5 or float(np.mean(np.diag(aBlk))) < 0.5 or float(np.mean(np.diag(bBlk))) < 0.5:
            continue
        novelty[m] = 0.5 * (float(np.mean(aBlk[offDiag])) + float(np.mean(bBlk[offDiag]))) - float(np.mean(ssm[m - kRad : m, m : m + kRad]))
    chosen: list[int] = []
    for m in sorted(range(8, totalMeasures - 6), key=lambda m: float(novelty[m]), reverse=True):
        if novelty[m] < 0.14:
            break
        if all(abs(m - c) >= 12 for c in chosen):
            chosen.append(m)
        if len(chosen) >= 26:
            break
    for idxL, m in enumerate(sorted(chosen)):
        _addFormMarker(markers, seenKeys, totalMeasures, m + 1, "rehearsal", label=chr(ord("A") + idxL), placement="left")


def analyzeMusicalForm(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    stateTensor: StateTensor | None = None,
    emitPlaybackRepeats: bool = False,
) -> tuple[list[FormMarkerEvent], list[OctaveShiftEvent]]:
    """Unit 1F Form Analyzer: double/final barlines, relative fermatas, optional SSM repeats, rehearsal marks, and 8va/8vb."""
    totalMeasures = _estimateTotalMeasures(graph)
    markers: list[FormMarkerEvent] = []
    seenKeys: set[tuple[int, str, str]] = set()
    _detectTempoBoundaryMarkers(graph, markers, seenKeys, totalMeasures)
    if totalMeasures >= 16 or stateTensor is not None:
        feats = _buildBarChromaRhythmFeatures(graph, totalMeasures)
        ssm = feats @ feats.T
        if stateTensor is not None:
            ledger = MotifLedger(barFeats16=feats.astype(np.float32), ssm=ssm.astype(np.float32))
            stateTensor.motifLedger = ledger
            stateTensor.commitSlot("motifLedger", "FormAnalyzer", ledger)
        if totalMeasures >= 16:
            if emitPlaybackRepeats:
                _detectSsmRepeatMarkers(ssm, totalMeasures, markers, seenKeys)
            if len(preset.instruments) >= 4 and totalMeasures >= 24:
                _detectOrchestralRehearsalMarkers(ssm, totalMeasures, markers, seenKeys)
    _addFormMarker(markers, seenKeys, totalMeasures, totalMeasures, "final_barline", placement="right")
    octaveShifts = detectOctaveShifts(graph, preset)
    markers.sort(key=lambda fm: (fm.measureNumber, 0 if fm.placement == "left" else 1, fm.markerType, fm.label))
    return markers, octaveShifts
