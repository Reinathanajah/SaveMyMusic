from __future__ import annotations

import math

import numpy as np

from engine.conductor.RoutingPolicy import _MUSESOUNDS_DYN_ORDER
from engine.conductor.TempoWaveSmoother import _noteBarIndex, _smoothConnectedEnergyWave
from engine.Schema import CandidateNoteGraph, HairpinEvent, InstrumentationPreset
from engine.structure.BeatTracker import mapTimeToFractionalBeat


def _buildRampSubSegments(
    nBeats: int,
    breakBeats: set[int],
    printedChangeBeats: set[int],
) -> list[tuple[int, int]]:
    suddenCuts = sorted({0, nBeats} | breakBeats)
    subSegments: list[tuple[int, int]] = []
    for ci in range(len(suddenCuts) - 1):
        segA, segBExcl = suddenCuts[ci], suddenCuts[ci + 1]
        if segBExcl - segA < 2:
            continue
        curA = segA
        for kp in sorted(kp for kp in printedChangeBeats if segA < kp < segBExcl):
            if kp > curA:
                subSegments.append((curA, kp))
            curA = kp
        if segBExcl - 1 > curA:
            subSegments.append((curA, segBExcl - 1))
    return subSegments


def _extendMonotonicRamp(idxs: list[int], kChg: int, p: int, bIncl: int, sgn: int) -> int:
    kEnd = kChg
    while kEnd < bIncl and (kEnd - max(p, kChg - 1)) < 6:
        foundExt = -1
        for q in range(kEnd + 1, min(bIncl, kEnd + 2) + 1):
            step = idxs[q] - idxs[kEnd]
            if sgn * step < 0:
                return kEnd
            if sgn * step > 0:
                foundExt = q
                break
        if foundExt < 0:
            break
        kEnd = foundExt
    return kEnd


def _pickFohRampStart(
    kChg: int,
    kEnd: int,
    loBound: int,
    sgn: int,
    eDb: np.ndarray,
) -> int:
    if kEnd > kChg:
        return max(loBound, kChg - 1)
    cand = kChg - 2
    if cand >= loBound:
        dTotal = sgn * (float(eDb[kChg]) - float(eDb[cand]))
        dMid = sgn * (float(eDb[kChg - 1]) - float(eDb[cand]))
        if dTotal >= 1.6 and (0.22 * dTotal) <= dMid <= (0.82 * dTotal):
            return cand
    return kChg


def _extractRawRamps(
    idxs: list[int],
    eDb: np.ndarray,
    subSegments: list[tuple[int, int]],
    printedChangeBeats: set[int],
) -> list[tuple[int, int, int, float, bool]]:
    rawRamps: list[tuple[int, int, int, float, bool]] = []
    lastEmittedEnd = -1
    for a, bIncl in subSegments:
        p = max(a, lastEmittedEnd)
        while p < bIncl:
            kChg = next((q for q in range(p + 1, bIncl + 1) if idxs[q] != idxs[p]), -1)
            if kChg < 0:
                break
            sgn = 1 if idxs[kChg] > idxs[p] else -1
            kEnd = _extendMonotonicRamp(idxs, kChg, p, bIncl, sgn)
            kStart = _pickFohRampStart(kChg, kEnd, max(p, lastEmittedEnd), sgn, eDb)
            if (kEnd - kStart) >= 2 and idxs[kEnd] != idxs[kStart]:
                dRms = abs(float(eDb[kEnd] - eDb[kStart]))
                rawRamps.append((kStart, kEnd, sgn, dRms, kEnd in printedChangeBeats))
                lastEmittedEnd = kEnd
                p = kEnd
            else:
                p = kChg
    return rawRamps


def _isVisibleRampEligible(dRungs: int, spanB: int, dRms: float, endsPrinted: bool) -> bool:
    if spanB < 2 or dRungs < 1:
        return False
    return (dRungs >= 2 and dRms >= 1.6) or dRms >= 2.2 or (endsPrinted and dRms >= 1.4)


def _selectVisiblePrintRamps(
    rawRamps: list[tuple[int, int, int, float, bool]],
    idxs: list[int],
    nBeats: int,
    bpb: int,
) -> set[int]:
    nBarsEst = max(1, int(math.ceil(nBeats / float(bpb))))
    maxVisible = max(6, min(32, int(round(nBarsEst * 0.32))))
    visCandidates = [
        (dRms + 1.4 * abs(idxs[k1] - idxs[k0]) + (1.2 if endsP else 0.0) + 0.15 * (k1 - k0), ri)
        for ri, (k0, k1, _sgn, dRms, endsP) in enumerate(rawRamps)
        if _isVisibleRampEligible(abs(idxs[k1] - idxs[k0]), k1 - k0, dRms, endsP)
    ]
    visCandidates.sort(key=lambda x: -x[0])
    chosenVis: set[int] = set()
    chosenSpans: list[tuple[int, int]] = []
    for _, ri in visCandidates:
        if len(chosenVis) >= maxVisible:
            break
        k0, k1 = rawRamps[ri][0], rawRamps[ri][1]
        if not any(not (k1 + 3 <= vk0 or k0 >= vk1 + 3) for vk0, vk1 in chosenSpans):
            chosenVis.add(ri)
            chosenSpans.append((k0, k1))
    return chosenVis


def _materializeSphereHairpins(
    rawRamps: list[tuple[int, int, int, float, bool]],
    chosenVis: set[int],
    beatPlaybackDynamics: list[str],
    beatSpans: list[tuple[float, float]],
    leadInstrumentId: str,
    nBeats: int,
) -> tuple[list[HairpinEvent], int, int, int]:
    hairpins: list[HairpinEvent] = []
    coveredInterior: set[int] = set()
    nPrint = nPerform = 0
    for ri, (k0, k1, sgn, _dRms, _endsP) in enumerate(rawRamps):
        t0, t1 = float(beatSpans[k0][0]), float(beatSpans[k1][0])
        if t1 <= t0 + 0.05:
            continue
        isVis = ri in chosenVis
        hairpins.append(
            HairpinEvent(
                instrumentId=leadInstrumentId,
                wedgeType="crescendo" if sgn > 0 else "diminuendo",
                startSec=round(t0, 4),
                endSec=round(t1, 4),
                startDynamic=beatPlaybackDynamics[k0],
                endDynamic=beatPlaybackDynamics[k1],
                hidden=not isVis,
                source="sphere_print" if isVis else "sphere_perform",
            )
        )
        nPrint += int(isVis)
        nPerform += int(not isVis)
        coveredInterior.update(range(k0 + 1, k1))

    nKnots = 0
    lastLv: str | None = None
    for k in range(nBeats):
        if k not in coveredInterior and beatPlaybackDynamics[k] != lastLv:
            nKnots += 1
            lastLv = beatPlaybackDynamics[k]
    return hairpins, nPrint, nPerform, nKnots


def buildDualEntitySphereHairpins(
    beatPlaybackDynamics: list[str],
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    printedBarDyns: list[str],
    suddenBeats: set[int],
    suddenBars: set[int],
    beatsPerBar: int,
    leadInstrumentId: str,
) -> tuple[list[HairpinEvent], int, int, int]:
    """WP1 Dual-Entity 3D Sphere (`Sphere_Print` + `Sphere_Perform`) Hairpin & Knot Synthesizer."""
    nBeats = min(len(beatPlaybackDynamics), len(beatSpans), len(smoothBeatRmsDb))
    if nBeats < 3 or not leadInstrumentId:
        return [], 0, 0, 0

    lvToIdx = {lv: i for i, lv in enumerate(_MUSESOUNDS_DYN_ORDER)}
    idxs = [lvToIdx.get(beatPlaybackDynamics[k], 4) for k in range(nBeats)]
    eDb = np.asarray(smoothBeatRmsDb[:nBeats], dtype=np.float64)
    bpb = max(1, int(beatsPerBar))

    breakBeats = {b for b in suddenBeats if 0 < b < nBeats} | {
        m * bpb for m in suddenBars if 0 < m * bpb < nBeats
    }
    printedChangeBeats = {
        mI * bpb
        for mI in range(1, len(printedBarDyns))
        if printedBarDyns[mI] != printedBarDyns[mI - 1] and 0 < mI * bpb < nBeats
    }
    subSegments = _buildRampSubSegments(nBeats, breakBeats, printedChangeBeats)
    rawRamps = _extractRawRamps(idxs, eDb, subSegments, printedChangeBeats)
    chosenVis = _selectVisiblePrintRamps(rawRamps, idxs, nBeats, bpb)
    return _materializeSphereHairpins(
        rawRamps, chosenVis, beatPlaybackDynamics, beatSpans, leadInstrumentId, nBeats
    )


def _measureBeatSpansAndRms(
    audio: np.ndarray,
    sampleRate: int,
    bts: list[float],
    durationSec: float,
    tempoBpm: float,
    nBeats: int,
) -> tuple[list[tuple[float, float]], np.ndarray]:
    tailDt = max(0.20, float(bts[-1] - bts[-2])) if len(bts) >= 2 else (60.0 / max(20.0, float(tempoBpm)))
    beatSpans: list[tuple[float, float]] = []
    beatRmsVals: list[float] = []
    for k in range(nBeats):
        if k == 0 and (not bts or bts[0] < 0.05):
            t0 = 0.0
        elif k < len(bts):
            t0 = float(bts[k])
        else:
            t0 = beatSpans[-1][1] if beatSpans else 0.0
        t1 = max(t0 + 0.06, float(bts[k + 1]) if (k + 1) < len(bts) else min(durationSec, t0 + tailDt))
        beatSpans.append((t0, t1))
        s0 = max(0, min(len(audio) - 1, int(round(t0 * sampleRate))))
        s1 = max(s0 + 1, min(len(audio), int(round(t1 * sampleRate))))
        seg = audio[s0:s1]
        rmsB = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if len(seg) else 1e-5
        beatRmsVals.append(max(1e-5, rmsB))
    return beatSpans, 20.0 * np.log10(np.maximum(np.asarray(beatRmsVals, dtype=np.float64), 1e-5))


def _extractPrintedBarDyns(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    leadId: str,
    nBars: int,
    beatsPerBar: int,
) -> list[str]:
    barFirstDyn: list[tuple[float, str] | None] = [None] * nBars
    for n in graph.notes:
        if (n.instrumentId == leadId or len(preset.instruments) == 1) and n.voice <= 1:
            mI = min(nBars - 1, _noteBarIndex(n.onsetSec, graph.beatTimesSec, graph.tempoBpm, beatsPerBar) - 1)
            prev = barFirstDyn[mI]
            if prev is None or n.onsetSec < prev[0]:
                barFirstDyn[mI] = (n.onsetSec, n.dynamic)
    printed: list[str] = []
    curPd = "mf"
    for item in barFirstDyn:
        if item is not None:
            curPd = item[1]
        printed.append(curPd)
    return printed


def syncDualEntitySphereHairpins(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
) -> CandidateNoteGraph:
    """Re-synchronize `Sphere_Print` + `Sphere_Perform` hairpins after F25 RMS calibration."""
    isGrandPiano = len(preset.instruments) == 2 and {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}
    nBeats = len(graph.beatPlaybackDynamics)
    if not (isGrandPiano or len(preset.instruments) == 1) or nBeats < 3 or len(graph.beatTimesSec) < 2:
        return graph

    leadId = "piano_rh" if isGrandPiano else preset.instruments[0].id
    beatsPerBar = max(1, int(round(graph.timeSigNum * (4.0 / graph.timeSigDen))))
    beatSpans, rawBeatRmsDb = _measureBeatSpansAndRms(
        audio, sampleRate, graph.beatTimesSec, graph.durationSec, graph.tempoBpm, nBeats
    )
    gcRep = dict(graph.globalControllerReport or {})
    suddenBeats = {int(x) for x in gcRep.get("sudden_tempo_breakpoints", [])}
    suddenBars = {int(x) - 1 for x in gcRep.get("sudden_dynamic_breakpoints", [])}
    smoothBeatRmsDb = _smoothConnectedEnergyWave(rawBeatRmsDb, suddenBeats, suddenBars, beatsPerBar, 1.35)
    nBars = max(1, int(math.ceil(nBeats / float(beatsPerBar))))
    printedBarDyns = _extractPrintedBarDyns(graph, preset, leadId, nBars, beatsPerBar)

    hpList, nPrint, nPerf, nKnots = buildDualEntitySphereHairpins(
        beatPlaybackDynamics=graph.beatPlaybackDynamics,
        beatSpans=beatSpans,
        smoothBeatRmsDb=smoothBeatRmsDb,
        printedBarDyns=printedBarDyns,
        suddenBeats=suddenBeats,
        suddenBars=suddenBars,
        beatsPerBar=beatsPerBar,
        leadInstrumentId=leadId,
    )
    gcRep.update(sphere_print_hairpins=nPrint, sphere_perform_hairpins=nPerf, sphere_perform_knots=nKnots)
    return graph.model_copy(update={"hairpins": hpList, "globalControllerReport": gcRep})


def reconcileHairpinsToCalibratedDynamics(graph: CandidateNoteGraph) -> CandidateNoteGraph:
    """Drop hairpins contradicting calibrated knot dynamics and refresh surviving hairpin labels."""
    if not graph.hairpins or not graph.beatPlaybackDynamics or not graph.beatTimesSec:
        return graph
    lvlRank = {lv: idx for idx, lv in enumerate(_MUSESOUNDS_DYN_ORDER)}
    nB, bts = len(graph.beatPlaybackDynamics), graph.beatTimesSec
    reconciled: list[HairpinEvent] = []
    for hp in graph.hairpins:
        k0 = max(0, min(nB - 1, int(round(mapTimeToFractionalBeat(hp.startSec, bts, graph.tempoBpm)))))
        k1 = max(k0, min(nB - 1, int(round(mapTimeToFractionalBeat(hp.endSec, bts, graph.tempoBpm)))))
        d0, d1 = graph.beatPlaybackDynamics[k0], graph.beatPlaybackDynamics[k1]
        r0, r1 = lvlRank.get(d0, 4), lvlRank.get(d1, 4)
        if (hp.wedgeType == "crescendo" and r1 <= r0) or (hp.wedgeType == "diminuendo" and r1 >= r0):
            continue
        reconciled.append(hp.model_copy(update={"startDynamic": d0, "endDynamic": d1}))
    if len(reconciled) == len(graph.hairpins) and all(
        a.startDynamic == b.startDynamic and a.endDynamic == b.endDynamic
        for a, b in zip(reconciled, graph.hairpins)
    ):
        return graph
    return graph.model_copy(update={"hairpins": reconciled})
