from __future__ import annotations

import math
import numpy as np

from engine.coupled.StateTensor import MotifLedger, StateTensor
from engine.Schema import (
    CandidateNoteGraph,
    FormMarkerEvent,
    InstrumentationPreset,
    OctaveShiftEvent,
)
from engine.structure.BarGridSSOT import (
    beatsPerBarForMeter,
    canonicalBarBoundsFromGraph,
    resolveBeatStepForMeter,
)
from engine.structure.BeatTracker import mapTimeToFractionalBeat


def _estimateTotalMeasures(graph: CandidateNoteGraph) -> int:
    beatsPerBar = beatsPerBarForMeter(graph.timeSigNum, graph.timeSigDen)
    if graph.quantizedSlots:
        measureDivs = max(1, int(round(beatsPerBar * 24)))
        maxDiv = max(s.endDiv for s in graph.quantizedSlots)
        return max(1, int(math.ceil(maxDiv / float(measureDivs))))
    return max(1, len(canonicalBarBoundsFromGraph(graph)))


def _measureIndexForSec(timeSec: float, graph: CandidateNoteGraph, totalMeasures: int) -> int:
    spb = 60.0 / max(20.0, float(graph.tempoBpm))
    bts = list(graph.beatTimesSec or ())
    stepBeats = resolveBeatStepForMeter(graph.timeSigNum, graph.timeSigDen, bts, spb, None)
    if len(bts) >= 2:
        b = mapTimeToFractionalBeat(timeSec, bts, graph.tempoBpm)
    else:
        origin = max(0.0, float(getattr(graph, "leadInSec", 0.0)))
        b = max(0.0, (timeSec - origin) / spb)
    return max(0, min(totalMeasures - 1, int(b // stepBeats)))


def _buildBarChromaRhythmFeatures(
    graph: CandidateNoteGraph,
    totalMeasures: int,
) -> np.ndarray:
    """Build L2-normalized 16D feature vector per measure: 12D pitch-class chroma + 4D density/register."""
    feats = np.zeros((totalMeasures, 16), dtype=np.float64)
    if not graph.notes:
        return feats

    pitchesByBar: list[list[int]] = [[] for _ in range(totalMeasures)]
    velsByBar: list[list[int]] = [[] for _ in range(totalMeasures)]
    for n in graph.notes:
        mI = _measureIndexForSec(n.onsetSec, graph, totalMeasures)
        durW = max(0.05, min(2.0, n.durationSec))
        feats[mI, n.midiPitch % 12] += durW * (n.velocity / 80.0)
        pitchesByBar[mI].append(n.midiPitch)
        velsByBar[mI].append(n.velocity)

    maxCnt = max((len(p) for p in pitchesByBar), default=1)
    for mI in range(totalMeasures):
        cNorm = float(np.linalg.norm(feats[mI, :12]))
        if cNorm > 1e-8:
            feats[mI, :12] /= cNorm
        ps = pitchesByBar[mI]
        vs = velsByBar[mI]
        if ps:
            feats[mI, 12] = len(ps) / float(max(1, maxCnt))
            feats[mI, 13] = (float(np.mean(ps)) - 21.0) / 87.0
            feats[mI, 14] = (float(max(ps) - min(ps))) / 87.0
            feats[mI, 15] = float(np.mean(vs)) / 127.0
        rowNorm = float(np.linalg.norm(feats[mI]))
        if rowNorm > 1e-8:
            feats[mI] /= rowNorm
    return feats


def _beatSpan(t0: float, t1: float, graph: CandidateNoteGraph, spb: float) -> float:
    if len(graph.beatTimesSec) >= 2:
        b0 = mapTimeToFractionalBeat(t0, graph.beatTimesSec, graph.tempoBpm)
        b1 = mapTimeToFractionalBeat(t1, graph.beatTimesSec, graph.tempoBpm)
        return max(0.0, b1 - b0)
    return max(0.0, (t1 - t0) / spb)


def _clusterInstrumentNotes(notes: list) -> list[tuple[float, float, int, int]]:
    notes.sort(key=lambda n: (n.onsetSec, -n.midiPitch))
    clusters: list[tuple[float, float, int, int]] = []
    i = 0
    while i < len(notes):
        t0 = notes[i].onsetSec
        j = i + 1
        while j < len(notes) and notes[j].onsetSec - t0 <= 0.035:
            j += 1
        grp = notes[i:j]
        clusters.append(
            (
                t0,
                max(x.offsetSec for x in grp),
                min(x.midiPitch for x in grp),
                max(x.midiPitch for x in grp),
            )
        )
        i = j
    return clusters


def _beatToSec(beatIdx: float, graph: CandidateNoteGraph, spb: float) -> float:
    bts = graph.beatTimesSec
    if len(bts) >= 2:
        k = int(math.floor(beatIdx))
        frac = beatIdx - k
        if k <= 0:
            return max(0.0, float(bts[0]) + beatIdx * (float(bts[1]) - float(bts[0])))
        if k >= len(bts) - 1:
            step = max(0.05, float(bts[-1]) - float(bts[-2]))
            return float(bts[-1]) + (beatIdx - (len(bts) - 1)) * step
        return float(bts[k]) + frac * (float(bts[k + 1]) - float(bts[k]))
    return max(0.0, beatIdx * spb)


def _snapOctaveEndpoints(
    sT: float,
    eT: float,
    lastPeakT: float,
    graph: CandidateNoteGraph,
    spb: float,
) -> tuple[float, float]:
    """FIX-11: Snap 8va/8vb start & end cleanly to beat/barline boundaries (never cut mid-tuplet!)."""
    bpb = max(1, int(round(graph.timeSigNum * (4.0 / max(1, graph.timeSigDen)))))
    bS = mapTimeToFractionalBeat(sT, graph.beatTimesSec, graph.tempoBpm) if len(graph.beatTimesSec) >= 2 else sT / spb
    bE = mapTimeToFractionalBeat(eT, graph.beatTimesSec, graph.tempoBpm) if len(graph.beatTimesSec) >= 2 else eT / spb
    bPk = mapTimeToFractionalBeat(lastPeakT, graph.beatTimesSec, graph.tempoBpm) if len(graph.beatTimesSec) >= 2 else lastPeakT / spb
    barS = round(bS / bpb) * bpb
    bSSnap = float(barS) if abs(bS - barS) <= 0.35 else float(round(bS))
    barEFloor = math.floor(bE / bpb) * bpb
    if barEFloor > bSSnap and bPk <= barEFloor + 0.05 and (bE - barEFloor) <= 2.2:
        bESnap = float(barEFloor)
    else:
        bESnap = max(bSSnap + 1.0, float(round(bE)))
    return _beatToSec(bSSnap, graph, spb), _beatToSec(bESnap, graph, spb)


def _isClusterUnsafe(c: tuple[float, float, int, int], isHigh: bool, minSafeHigh: int, maxSafeLow: int) -> bool:
    return (c[2] < minSafeHigh) if isHigh else (c[3] > maxSafeLow)


def _secToBeat(tSec: float, graph: CandidateNoteGraph, spb: float) -> float:
    return mapTimeToFractionalBeat(tSec, graph.beatTimesSec, graph.tempoBpm) if len(graph.beatTimesSec) >= 2 else tSec / spb


def _clustersInWindow(
    clusters: list[tuple[float, float, int, int]],
    sT: float,
    eT: float,
) -> list[tuple[float, float, int, int]]:
    return [c for c in clusters if (sT - 0.015) <= c[0] < (eT - 0.015)]


def _safeInnerRange(badMask: list[bool]) -> tuple[int, int] | None:
    lo, hi = 0, len(badMask)
    while lo < hi and badMask[lo]:
        lo += 1
    while hi > lo and badMask[hi - 1]:
        hi -= 1
    if lo >= hi or any(badMask[lo:hi]):
        return None
    return lo, hi


def _trimUnsafeOctaveEndpoints(
    clusters: list[tuple[float, float, int, int]],
    sT: float,
    eT: float,
    isHigh: bool,
    graph: CandidateNoteGraph,
    spb: float,
    minSafeHigh: int = 67,
    maxSafeLow: int = 45,
) -> tuple[float, float] | None:
    """Enforce safe pitch bounds inside snapped 8va (`minPitch >= 67`) / 8vb (`maxPitch <= 45`) spans."""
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
    shifts: list[OctaveShiftEvent],
    clusters: list[tuple[float, float, int, int]],
    runStart: int,
    endIdx: int,
    runHasPeak: bool,
    runCount: int,
    lastPeakIdx: int,
    instId: str,
    shiftType: str,
    minNotes: int,
    minBeats: float,
    graph: CandidateNoteGraph,
    spb: float,
) -> None:
    if runStart < 0 or not runHasPeak or runCount < minNotes:
        return
    sT, eT = _snapOctaveEndpoints(
        clusters[runStart][0],
        clusters[endIdx][1],
        clusters[max(runStart, lastPeakIdx)][0],
        graph,
        spb,
    )
    trimmed = _trimUnsafeOctaveEndpoints(clusters, sT, eT, shiftType == "8va", graph, spb)
    if trimmed is None:
        return
    sT, eT = trimmed
    if _beatSpan(sT, eT, graph, spb) >= minBeats:
        shifts.append(
            OctaveShiftEvent(
                instrumentId=instId,
                shiftType=shiftType,  # type: ignore[arg-type]
                startSec=round(sT, 4),
                endSec=round(max(sT + 0.1, eT), 4),
            )
        )


def _scanOctaveShiftRuns(
    clusters: list[tuple[float, float, int, int]],
    instId: str,
    shiftType: str,
    triggerMidi: int,
    sustainMidi: int,
    isHigh: bool,
    minNotes: int,
    minBeats: float,
    graph: CandidateNoteGraph,
    spb: float,
) -> list[OctaveShiftEvent]:
    shifts: list[OctaveShiftEvent] = []
    runStart = -1
    runHasPeak = False
    runCount = 0
    lastPeakIdx = -1
    for idx, (_, _, loP, hiP) in enumerate(clusters):
        qualifies = (loP >= sustainMidi and hiP >= sustainMidi) if isHigh else (hiP <= sustainMidi)
        isPeak = (hiP >= triggerMidi) if isHigh else (loP <= triggerMidi)
        if qualifies:
            if runStart < 0:
                runStart = idx
                runHasPeak = isPeak
                runCount = 1
                lastPeakIdx = idx if isPeak else -1
            else:
                runCount += 1
                if isPeak:
                    runHasPeak = True
                    lastPeakIdx = idx
        else:
            _flushOctaveRun(
                shifts, clusters, runStart, idx - 1, runHasPeak, runCount, lastPeakIdx,
                instId, shiftType, minNotes, minBeats, graph, spb,
            )
            runStart, runHasPeak, runCount, lastPeakIdx = -1, False, 0, -1
    _flushOctaveRun(
        shifts, clusters, runStart, len(clusters) - 1, runHasPeak, runCount, lastPeakIdx,
        instId, shiftType, minNotes, minBeats, graph, spb,
    )
    return shifts


def _gapIsSafeForOctaveMerge(
    clusters: list[tuple[float, float, int, int]],
    t0: float,
    t1: float,
    isHigh: bool,
    minSafeHigh: int = 67,
    maxSafeLow: int = 45,
) -> bool:
    for cT0, _, loP, hiP in clusters:
        if (t0 - 0.015) <= cT0 < (t1 + 0.015):
            if isHigh and loP < minSafeHigh:
                return False
            if (not isHigh) and hiP > maxSafeLow:
                return False
    return True


def _mergeOctaveShifts(
    shifts: list[OctaveShiftEvent],
    graph: CandidateNoteGraph,
    spb: float,
    clustersByInst: dict[str, list[tuple[float, float, int, int]]] | None = None,
) -> list[OctaveShiftEvent]:
    shifts.sort(key=lambda s: (s.instrumentId, s.shiftType, s.startSec))
    merged: list[OctaveShiftEvent] = []
    for sh in shifts:
        canMerge = (
            bool(merged)
            and merged[-1].instrumentId == sh.instrumentId
            and merged[-1].shiftType == sh.shiftType
            and _beatSpan(merged[-1].endSec, sh.startSec, graph, spb) <= 1.0
        )
        if canMerge and clustersByInst is not None:
            canMerge = _gapIsSafeForOctaveMerge(
                clustersByInst.get(sh.instrumentId, []), merged[-1].endSec, sh.startSec, sh.shiftType == "8va"
            )
        if canMerge:
            merged[-1] = merged[-1].model_copy(update={"endSec": max(merged[-1].endSec, sh.endSec)})
        else:
            merged.append(sh)
    return merged


def detectOctaveShifts(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    highTriggerMidi: int = 91,  # G6 (4 ledger lines above treble staff)
    highSustainMidi: int = 72,  # C5 (written C4 under 8va; safe floor enforced >= G4/67)
    lowTriggerMidi: int = 31,   # G1 (below bass staff)
    lowSustainMidi: int = 38,   # D2
    minNotes: int = 4,
    minBeats: float = 2.0,
) -> list[OctaveShiftEvent]:
    """
    Detect clean, publication-grade `8va` (treble) and `8vb` (bass) octave-shift spans
    so extreme virtuoso passages (e.g., Chopin Winter Wind E7/C7 cascades) avoid 5-6 stacked
    ledger lines while preserving exact concert sounding pitches in MusicXML 4.0!
    """
    shifts: list[OctaveShiftEvent] = []
    trebleIds = {i.id for i in preset.instruments if i.clefSign == "G"}
    bassIds = {i.id for i in preset.instruments if i.clefSign == "F"}
    spb = 60.0 / max(20.0, graph.tempoBpm)

    byInst: dict[str, list] = {}
    for n in graph.notes:
        byInst.setdefault(n.instrumentId, []).append(n)

    clustersByInst: dict[str, list[tuple[float, float, int, int]]] = {}
    for instId, notes in byInst.items():
        if not notes:
            continue
        clusters = _clusterInstrumentNotes(notes)
        clustersByInst[instId] = clusters
        if instId in trebleIds:
            shifts.extend(
                _scanOctaveShiftRuns(
                    clusters, instId, "8va", highTriggerMidi, highSustainMidi,
                    True, minNotes, minBeats, graph, spb,
                )
            )
        if instId in bassIds:
            shifts.extend(
                _scanOctaveShiftRuns(
                    clusters, instId, "8vb", lowTriggerMidi, lowSustainMidi,
                    False, minNotes, minBeats, graph, spb,
                )
            )

    return _mergeOctaveShifts(shifts, graph, spb, clustersByInst=clustersByInst)


def _addFormMarker(
    markers: list[FormMarkerEvent],
    seenKeys: set[tuple[int, str]],
    totalMeasures: int,
    mNum: int,
    mType: str,
    label: str = "",
    placement: str = "left",
) -> None:
    mClamped = max(1, min(totalMeasures, int(mNum)))
    k = (mClamped, mType)
    if k in seenKeys:
        return
    seenKeys.add(k)
    markers.append(
        FormMarkerEvent(
            measureNumber=mClamped,
            markerType=mType,  # type: ignore[arg-type]
            label=label,
            placement=placement,  # type: ignore[arg-type]
        )
    )


def _hasPreTransitionFermata(
    graph: CandidateNoteGraph,
    prevM: int,
    beatsPerBar: int,
) -> bool:
    if prevM < 1 or len(graph.beatTimesSec) <= prevM * beatsPerBar:
        return False
    bEnd = prevM * beatsPerBar
    bStart = max(0, (prevM - 1) * beatsPerBar)
    lastBeatDt = graph.beatTimesSec[bEnd] - graph.beatTimesSec[bEnd - 1]
    prevDts = [
        graph.beatTimesSec[k + 1] - graph.beatTimesSec[k]
        for k in range(max(0, bStart - 4), bEnd - 1)
    ]
    medPrevDt = float(np.median(prevDts)) if prevDts else lastBeatDt
    return lastBeatDt >= 1.45 * medPrevDt and lastBeatDt >= 1.20


def _detectTempoBoundaryMarkers(
    graph: CandidateNoteGraph,
    markers: list[FormMarkerEvent],
    seenKeys: set[tuple[int, str]],
    totalMeasures: int,
) -> None:
    tcs = sorted(graph.tempoChanges, key=lambda t: t.measureNumber)
    beatsPerBar = max(1, int(round(graph.timeSigNum * (4.0 / graph.timeSigDen))))
    for idx in range(1, len(tcs)):
        prevTc = tcs[idx - 1]
        curTc = tcs[idx]
        relJump = abs(curTc.tempoBpm - prevTc.tempoBpm) / max(20.0, prevTc.tempoBpm)
        isNamedShift = bool(curTc.label.strip())
        if curTc.measureNumber > 1 and (isNamedShift or relJump >= 0.45):
            _addFormMarker(
                markers, seenKeys, totalMeasures,
                curTc.measureNumber, "double_barline", label=curTc.label, placement="left",
            )
            prevM = curTc.measureNumber - 1
            if _hasPreTransitionFermata(graph, prevM, beatsPerBar):
                _addFormMarker(
                    markers, seenKeys, totalMeasures, prevM, "fermata", placement="right"
                )


def _detectSsmRepeatMarkers(
    ssm: np.ndarray,
    totalMeasures: int,
    markers: list[FormMarkerEvent],
    seenKeys: set[tuple[int, str]],
) -> None:
    for startM in range(0, totalMeasures - 16):
        for L in range(8, min(33, (totalMeasures - startM) // 2 + 1)):
            diagVals = [float(ssm[startM + k, startM + L + k]) for k in range(L)]
            bodySim = float(np.mean(diagVals[:-2])) if L > 4 else float(np.mean(diagVals))
            if bodySim >= 0.945 and float(np.min(diagVals[:-2])) >= 0.86:
                tailSim = float(np.mean(diagVals[-2:]))
                _addFormMarker(markers, seenKeys, totalMeasures, startM + 1, "repeat_start", placement="left")
                _addFormMarker(markers, seenKeys, totalMeasures, startM + L, "repeat_end", placement="right")
                if tailSim < 0.85:
                    _addFormMarker(
                        markers, seenKeys, totalMeasures, startM + L - 1, "ending_1", label="1.", placement="left"
                    )
                    _addFormMarker(
                        markers, seenKeys, totalMeasures, startM + 2 * L - 1, "ending_2", label="2.", placement="left"
                    )
                return


def _detectOrchestralRehearsalMarkers(
    ssm: np.ndarray,
    totalMeasures: int,
    markers: list[FormMarkerEvent],
    seenKeys: set[tuple[int, str]],
) -> None:
    novelty = np.zeros(totalMeasures, dtype=np.float64)
    kRad = 4
    for m in range(kRad, totalMeasures - kRad):
        aBlk = ssm[m - kRad : m, m - kRad : m]
        bBlk = ssm[m : m + kRad, m : m + kRad]
        cross = ssm[m - kRad : m, m : m + kRad]
        novelty[m] = 0.5 * (float(np.mean(aBlk)) + float(np.mean(bBlk))) - float(np.mean(cross))
    candBars = sorted(range(8, totalMeasures - 6), key=lambda m: float(novelty[m]), reverse=True)
    chosen: list[int] = []
    for m in candBars:
        if novelty[m] < 0.14:
            break
        if all(abs(m - c) >= 12 for c in chosen):
            chosen.append(m)
        if len(chosen) >= 6:
            break
    for idxL, m in enumerate(sorted(chosen)):
        letter = chr(ord("A") + idxL)
        _addFormMarker(markers, seenKeys, totalMeasures, m + 1, "rehearsal", label=letter, placement="left")


def analyzeMusicalForm(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    stateTensor: StateTensor | None = None,
) -> tuple[list[FormMarkerEvent], list[OctaveShiftEvent]]:
    """
    Unit 1F Musical Form & Structural Notation Analyzer:
      1. Structural Double Barlines (`light-light`) at major tempo/section shifts (e.g., Lento -> Allegro).
      2. Final Barline (`light-heavy`) at the closing measure.
      3. Fermata detection on dramatic pre-transition sustained breath holds (e.g., Bar 4 hold before Allegro).
      4. Self-Similarity Matrix (SSM) structural form detection (persisted to `StateTensor.motifLedger` per R13):
           - Exact contiguous repeats (`repeat_start` / `repeat_end` + optional `ending_1` / `ending_2`)
           - Recapitulation / Coda / Rehearsal Letters (`A, B, C...`) on large multi-section scores
      5. Automatic `8va` / `8vb` octave-shift detection (`detect_octave_shifts`).
    """
    totalMeasures = _estimateTotalMeasures(graph)
    markers: list[FormMarkerEvent] = []
    seenKeys: set[tuple[int, str]] = set()

    _detectTempoBoundaryMarkers(graph, markers, seenKeys, totalMeasures)

    if totalMeasures >= 16 or stateTensor is not None:
        feats = _buildBarChromaRhythmFeatures(graph, totalMeasures)
        ssm = feats @ feats.T  # [M, M] cosine similarity in [0, 1]
        if stateTensor is not None:
            ledger = MotifLedger(barFeats16=feats.astype(np.float32), ssm=ssm.astype(np.float32))
            stateTensor.motifLedger = ledger
            stateTensor.commitSlot("motifLedger", "FormAnalyzer", ledger)
        if totalMeasures >= 16:
            _detectSsmRepeatMarkers(ssm, totalMeasures, markers, seenKeys)
            if len(preset.instruments) >= 4 and totalMeasures >= 24:
                _detectOrchestralRehearsalMarkers(ssm, totalMeasures, markers, seenKeys)

    _addFormMarker(markers, seenKeys, totalMeasures, totalMeasures, "final_barline", placement="right")
    octaveShifts = detectOctaveShifts(graph, preset)
    markers.sort(key=lambda fm: (fm.measureNumber, 0 if fm.placement == "left" else 1))
    return markers, octaveShifts

