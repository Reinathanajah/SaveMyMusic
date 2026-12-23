from __future__ import annotations

import math

import numpy as np

from engine.conductor.RoutingPolicy import _MUSESOUNDS_DYN_ORDER
from engine.conductor.TempoWaveSmoother import _noteBarIndex, _smoothConnectedEnergyWave
from engine.Schema import CandidateNoteGraph, HairpinEvent, InstrumentationPreset
from engine.structure.BarGridSSOT import resolveBeatStepForMeter


def _buildRampSubSegments(
    nBeats: int,
    breakBeats: set[int],
    printedChangeBeats: set[int],
) -> list[tuple[int, int]]:
    validBreaks = {b for b in breakBeats if 0 < b < nBeats}
    suddenCuts = sorted({0, nBeats} | validBreaks)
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


def _extendMonotonicRamp(
    idxs: list[int],
    kChg: int,
    p: int,
    bIncl: int,
    sgn: int,
    maxSpan: int = 16,
    maxLookahead: int = 8,
) -> int:
    kEnd = kChg
    baseStart = max(p, kChg - 1)
    while kEnd < bIncl:
        qMax = min(bIncl, kEnd + maxLookahead, baseStart + maxSpan)
        if qMax <= kEnd:
            break
        foundExt = -1
        for q in range(kEnd + 1, qMax + 1):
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
        cand = max(loBound, kChg - 1)
        dStep = sgn * (float(eDb[kChg]) - float(eDb[cand]))
        return cand if (math.isfinite(dStep) and dStep >= 0.0) else kChg
    cand = kChg - 2
    if cand >= loBound:
        dTotal = sgn * (float(eDb[kChg]) - float(eDb[cand]))
        dMid = sgn * (float(eDb[kChg - 1]) - float(eDb[cand]))
        if math.isfinite(dTotal) and math.isfinite(dMid) and dTotal >= 1.6 and (0.22 * dTotal) <= dMid <= (0.82 * dTotal):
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
                signedDRms = float(sgn) * (float(eDb[kEnd]) - float(eDb[kStart]))
                if math.isfinite(signedDRms) and signedDRms > 0.0:
                    rawRamps.append((kStart, kEnd, sgn, signedDRms, kEnd in printedChangeBeats))
                    lastEmittedEnd = kEnd
                    p = kEnd
                    continue
            p = kChg
    return rawRamps


def _isVisibleRampEligible(dRungs: int, spanB: int, dRms: float, endsPrinted: bool) -> bool:
    if not math.isfinite(dRms) or spanB < 2 or dRungs < 1 or dRms < 2.8:
        return False
    return (dRungs >= 2) or dRms >= 3.2 or endsPrinted


def _conflictsWithVisible(
    k0: int,
    k1: int,
    sgn: int,
    chosenSpans: list[tuple[int, int, int]],
) -> bool:
    for vk0, vk1, vsgn in chosenSpans:
        if k0 < vk1 and vk0 < k1:
            return True
        if k1 <= vk0:
            if not (sgn > 0 and vsgn < 0) and (vk0 - k1) < 4:
                return True
        elif not (vsgn > 0 and sgn < 0) and (k0 - vk1) < 4:
            return True
    return False


def _selectVisiblePrintRamps(
    rawRamps: list[tuple[int, int, int, float, bool]],
    idxs: list[int],
    nBeats: int,
    bpb: int,
) -> set[int]:
    nBarsEst = max(1, int(math.ceil(nBeats / float(bpb))))
    maxVisible = max(4, int(round(nBarsEst * 0.22)))
    visCandidates = [
        (dRms + 1.4 * abs(idxs[k1] - idxs[k0]) + (1.2 if endsP else 0.0) + 0.15 * (k1 - k0), ri)
        for ri, (k0, k1, _sgn, dRms, endsP) in enumerate(rawRamps)
        if _isVisibleRampEligible(abs(idxs[k1] - idxs[k0]), k1 - k0, dRms, endsP)
    ]
    visCandidates.sort(key=lambda x: -x[0])
    chosenVis: set[int] = set()
    chosenSpans: list[tuple[int, int, int]] = []
    secBeats = 32 * bpb if nBarsEst > 64 else 0
    secCap = max(2, int(round(32 * 0.22))) if secBeats > 0 else maxVisible
    secCounts: dict[int, int] = {}
    for _, ri in visCandidates:
        if len(chosenVis) >= maxVisible:
            break
        k0, k1, sgn = rawRamps[ri][0], rawRamps[ri][1], rawRamps[ri][2]
        secIdx = (k0 // secBeats) if secBeats > 0 else 0
        if secCounts.get(secIdx, 0) >= secCap:
            continue
        if not _conflictsWithVisible(k0, k1, sgn, chosenSpans):
            chosenVis.add(ri)
            chosenSpans.append((k0, k1, sgn))
            secCounts[secIdx] = secCounts.get(secIdx, 0) + 1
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
        if hairpins and hairpins[-1].endSec >= round(t0, 4) - 1e-6:
            trimmed = round(t0 - 0.01, 4)
            if trimmed > hairpins[-1].startSec + 0.04:
                hairpins[-1] = hairpins[-1].model_copy(update={"endSec": trimmed})
            else:
                t0 = round(hairpins[-1].endSec + 0.01, 4)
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
    mfIdx = lvToIdx.get("mf", len(_MUSESOUNDS_DYN_ORDER) // 2)
    idxs = [lvToIdx.get(beatPlaybackDynamics[k], mfIdx) for k in range(nBeats)]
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


def _toMonoAudio(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            return np.zeros(0, dtype=np.float64)
        arr = np.mean(arr, axis=0) if arr.shape[0] <= arr.shape[1] else np.mean(arr, axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite audio sample (NaN/Inf) in _measureBeatSpansAndRms")
    return arr


def _measureBeatSpansAndRms(
    audio: np.ndarray,
    sampleRate: int,
    bts: list[float],
    durationSec: float,
    tempoBpm: float,
    nBeats: int,
) -> tuple[list[tuple[float, float]], np.ndarray]:
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if nBeats <= 0:
        return [], np.zeros(0, dtype=np.float64)
    mono = _toMonoAudio(audio)
    nS = len(mono)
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
        if nS == 0 or t0 >= float(nS) / float(sampleRate):
            beatRmsVals.append(1e-5)
            continue
        s0 = max(0, int(round(t0 * sampleRate)))
        s1 = min(nS, int(round(t1 * sampleRate)))
        seg = mono[s0:s1]
        rmsB = float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 1e-5
        beatRmsVals.append(max(1e-5, rmsB))
    return beatSpans, 20.0 * np.log10(np.maximum(np.asarray(beatRmsVals, dtype=np.float64), 1e-5))


def _updateEarliestBarDyn(
    slots: list[tuple[float, str] | None],
    mI: int,
    onsetSec: float,
    dynamic: str,
) -> None:
    prev = slots[mI]
    if prev is None or onsetSec < prev[0]:
        slots[mI] = (onsetSec, dynamic)


def _extractPrintedBarDyns(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    leadId: str,
    nBars: int,
    beatsPerBar: int,
) -> list[str]:
    if nBars <= 0:
        return []
    barFirstLead: list[tuple[float, str] | None] = [None] * nBars
    barFirstAny: list[tuple[float, str] | None] = [None] * nBars
    validIds = {inst.id for inst in preset.instruments}
    isSingle = len(preset.instruments) == 1
    for n in graph.notes:
        mI = max(0, min(nBars - 1, _noteBarIndex(n.onsetSec, graph.beatTimesSec, graph.tempoBpm, beatsPerBar) - 1))
        if not validIds or n.instrumentId in validIds:
            _updateEarliestBarDyn(barFirstAny, mI, n.onsetSec, n.dynamic)
        if (isSingle or n.instrumentId == leadId) and n.voice <= 1:
            _updateEarliestBarDyn(barFirstLead, mI, n.onsetSec, n.dynamic)
    printed: list[str] = []
    curPd = "mf"
    for leadItem, anyItem in zip(barFirstLead, barFirstAny):
        chosen = leadItem if leadItem is not None else anyItem
        if chosen is not None:
            curPd = chosen[1]
        printed.append(curPd)
    return printed


def _extractSyncBreakpoints(gcRep: dict, nBeats: int) -> tuple[set[int], set[int]]:
    tempoBps = list(gcRep.get("suddenTempoBreakpoints") or []) + list(gcRep.get("sudden_tempo_breakpoints") or [])
    dynBps = list(gcRep.get("suddenDynamicBreakpoints") or []) + list(gcRep.get("sudden_dynamic_breakpoints") or [])
    suddenBeats = {int(x) for x in tempoBps if 0 <= int(x) < nBeats}
    suddenBars = {int(x) - 1 for x in dynBps if int(x) >= 1}
    return suddenBeats, suddenBars


def _updateSyncReportCounts(gcRep: dict, nPrint: int, nPerf: int, nKnots: int | None = None) -> None:
    hasSnake = any(k in gcRep for k in ("sphere_print_hairpins", "sudden_tempo_breakpoints", "sudden_dynamic_breakpoints"))
    hasCamel = any(k in gcRep for k in ("spherePrintHairpins", "suddenTempoBreakpoints", "suddenDynamicBreakpoints"))
    if hasSnake and not hasCamel:
        gcRep["sphere_print_hairpins"] = nPrint
        gcRep["sphere_perform_hairpins"] = nPerf
        if nKnots is not None:
            gcRep["sphere_perform_knots"] = nKnots
    else:
        gcRep["spherePrintHairpins"] = nPrint
        gcRep["spherePerformHairpins"] = nPerf
        if nKnots is not None:
            gcRep["spherePerformKnots"] = nKnots


def _twoStaffPair(ids: list[str]) -> tuple[str, str] | None:
    if len(ids) != 2:
        return None
    idSet = set(ids)
    for candidate in sorted(idSet):
        if candidate.endswith("_rh") and f"{candidate[:-3]}_lh" in idSet:
            return candidate, f"{candidate[:-3]}_lh"
    return None


def _selectSyncLeadInstrument(preset: InstrumentationPreset, graph: CandidateNoteGraph) -> str | None:
    if not preset.instruments:
        return None
    ids = [inst.id for inst in preset.instruments]
    if len(ids) == 1:
        return ids[0]
    counts: dict[str, int] = {i: 0 for i in ids}
    for n in graph.notes:
        if n.instrumentId in counts:
            counts[n.instrumentId] += 1
    pair = _twoStaffPair(ids)
    if pair is not None:
        rhId, lhId = pair
        return lhId if (counts[rhId] == 0 and counts[lhId] > 0) else rhId
    return max(ids, key=lambda i: counts[i])


def syncDualEntitySphereHairpins(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
) -> CandidateNoteGraph:
    """Re-synchronize `Sphere_Print` + `Sphere_Perform` hairpins after F25 RMS calibration."""
    if graph.timeSigDen <= 0 or graph.timeSigNum <= 0:
        raise ValueError(f"Invalid time signature {graph.timeSigNum}/{graph.timeSigDen}")
    nBeats = len(graph.beatPlaybackDynamics)
    leadId = _selectSyncLeadInstrument(preset, graph)
    if leadId is None or nBeats < 3 or len(graph.beatTimesSec) < 2:
        return graph

    beatsPerBar = max(
        1,
        int(
            round(
                resolveBeatStepForMeter(
                    int(graph.timeSigNum),
                    int(graph.timeSigDen),
                    graph.beatTimesSec,
                    60.0 / max(15.0, float(graph.tempoBpm)),
                    None,
                )
            )
        ),
    )
    beatSpans, rawBeatRmsDb = _measureBeatSpansAndRms(
        audio, sampleRate, graph.beatTimesSec, graph.durationSec, graph.tempoBpm, nBeats
    )
    gcRep = dict(graph.globalControllerReport or {})
    suddenBeats, suddenBars = _extractSyncBreakpoints(gcRep, nBeats)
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
    _updateSyncReportCounts(gcRep, nPrint, nPerf, nKnots)
    keptOther = [
        h
        for h in graph.hairpins
        if h.instrumentId != leadId and h.source not in ("sphere_print", "sphere_perform")
    ]
    merged = sorted(keptOther + hpList, key=lambda h: (h.startSec, h.instrumentId))
    return graph.model_copy(update={"hairpins": merged, "globalControllerReport": gcRep})


def _mapSecToBeatIdx(sec: float, btsArr: np.ndarray, tempoBpm: float, nB: int) -> int:
    if btsArr.size >= 2:
        return max(0, min(nB - 1, int(np.argmin(np.abs(btsArr - sec)))))
    spb = 60.0 / max(20.0, float(tempoBpm))
    return max(0, min(nB - 1, int(round(sec / spb))))


def _isHairpinMonotonic(wedgeType: str, ranks: list[int]) -> bool:
    if len(ranks) < 2:
        return False
    r0, r1 = ranks[0], ranks[-1]
    if wedgeType == "crescendo":
        return r1 > r0 and all(ranks[i] <= ranks[i + 1] for i in range(len(ranks) - 1))
    if wedgeType == "diminuendo":
        return r1 < r0 and all(ranks[i] >= ranks[i + 1] for i in range(len(ranks) - 1))
    return False


def _windowPrintedRanks(notes: list, tLo: float, tHi: float, lvlRank: dict[str, int], mfIdx: int) -> list[int]:
    return [lvlRank.get(n.dynamic, mfIdx) for n in notes if tLo <= n.onsetSec <= tHi]


def _isVisiblePrintedConsistent(
    hp: HairpinEvent,
    graph: CandidateNoteGraph,
    lvlRank: dict[str, int],
    mfIdx: int,
) -> bool:
    if hp.hidden or not graph.notes:
        return True
    cand = [n for n in graph.notes if n.instrumentId == hp.instrumentId] or graph.notes
    startRanks = _windowPrintedRanks(cand, hp.startSec - 0.15, hp.startSec + 0.35, lvlRank, mfIdx)
    endRanks = _windowPrintedRanks(cand, hp.endSec - 0.35, hp.endSec + 0.15, lvlRank, mfIdx)
    if not startRanks or not endRanks:
        return True
    pr0, pr1 = startRanks[0], endRanks[-1]
    if hp.wedgeType == "crescendo" and pr1 < pr0:
        return False
    if hp.wedgeType == "diminuendo" and pr1 > pr0:
        return False
    return True


def _applyReconciledHairpins(graph: CandidateNoteGraph, reconciled: list[HairpinEvent]) -> CandidateNoteGraph:
    sameLen = len(reconciled) == len(graph.hairpins)
    if sameLen and all(
        a.startDynamic == b.startDynamic and a.endDynamic == b.endDynamic
        for a, b in zip(reconciled, graph.hairpins)
    ):
        return graph
    updates: dict = {"hairpins": reconciled}
    if graph.globalControllerReport is not None:
        gcRep = dict(graph.globalControllerReport)
        _updateSyncReportCounts(gcRep, sum(not h.hidden for h in reconciled), sum(h.hidden for h in reconciled))
        updates["globalControllerReport"] = gcRep
    return graph.model_copy(update=updates)


def reconcileHairpinsToCalibratedDynamics(graph: CandidateNoteGraph) -> CandidateNoteGraph:
    """Drop hairpins contradicting calibrated knot/printed dynamics and refresh surviving hairpin labels."""
    if not graph.hairpins or not graph.beatPlaybackDynamics:
        return graph
    lvlRank = {lv: idx for idx, lv in enumerate(_MUSESOUNDS_DYN_ORDER)}
    mfIdx = lvlRank.get("mf", len(_MUSESOUNDS_DYN_ORDER) // 2)
    nB = len(graph.beatPlaybackDynamics)
    btsArr = np.asarray(graph.beatTimesSec[:nB], dtype=np.float64) if graph.beatTimesSec else np.zeros(0, dtype=np.float64)
    reconciled: list[HairpinEvent] = []
    for hp in graph.hairpins:
        k0 = _mapSecToBeatIdx(hp.startSec, btsArr, graph.tempoBpm, nB)
        k1 = max(k0, _mapSecToBeatIdx(hp.endSec, btsArr, graph.tempoBpm, nB))
        ranks = [lvlRank.get(graph.beatPlaybackDynamics[k], mfIdx) for k in range(k0, k1 + 1)]
        if not _isHairpinMonotonic(hp.wedgeType, ranks) or not _isVisiblePrintedConsistent(hp, graph, lvlRank, mfIdx):
            continue
        reconciled.append(hp.model_copy(update={"startDynamic": graph.beatPlaybackDynamics[k0], "endDynamic": graph.beatPlaybackDynamics[k1]}))
    return _applyReconciledHairpins(graph, reconciled)
