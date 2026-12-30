from __future__ import annotations

import math

import numpy as np

from engine.conductor.ExcitationCurve import (  # noqa: F401
    _measureBeatSpansAndRms, _toMonoAudio, computeDeconfoundedExcitationCurve,
)
from engine.conductor.HairpinPlaSolver import (
    PlaSegment, applyAclRampCoupling, extractContinuousPavaRamps, solvePlane2HairpinPlaDp,
)
from engine.conductor.RoutingPolicy import MUSESOUNDS_1NOTE_DBFS, _MUSESOUNDS_DYN_ORDER, classifyInstrumentArchetype
from engine.conductor.SymbolicLexicon import syncMultibarDynamicTexts
from engine.conductor.TempoWaveSmoother import _noteBarIndex, _smoothConnectedEnergyWave
from engine.Schema import CandidateNoteGraph, HairpinEvent, InstrumentationPreset
from engine.structure.BarGridSSOT import (
    canonicalBarBeatRanges, canonicalBarBoundsFromGraph, canonicalMeasureStartBeats,
    canonicalMedianBeatsPerBar, canonicalSuddenBreakBeats, measureBeatToBeatIndex,
)

_MAX_VISIBLE_WEDGE_BEATS: int = 10
_BAROQUE_DNA_KEYS: tuple[str, ...] = ("bach", "baroque", "handel", "scarlatti", "vivaldi")


def _baroqueDnaWeight(softDnaSummary: object | None) -> float:
    if softDnaSummary is None:
        return 0.0
    alphaBar = float(getattr(softDnaSummary, "alphaBar", 0.0) or 0.0)
    if alphaBar < 0.15:
        return 0.0
    aff = getattr(softDnaSummary, "styleAffinities", None) or {}
    bShare = min(1.0, sum(float(aff.get(k, 0.0)) for k in _BAROQUE_DNA_KEYS))
    return min(1.0, alphaBar) * bShare


def _buildRampSubSegments(nBeats: int, breakBeats: set[int], printedChangeBeats: set[int]) -> list[tuple[int, int]]:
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
    idxs: list[int], kChg: int, p: int, bIncl: int, sgn: int, maxSpan: int = 16, maxLookahead: int = 8,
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


def _pickFohRampStart(kChg: int, kEnd: int, loBound: int, sgn: int, eDb: np.ndarray) -> int:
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
    idxs: list[int], eDb: np.ndarray, subSegments: list[tuple[int, int]], printedChangeBeats: set[int],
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


def _chooseGouldSplitBeat(
    cur: int, k1: int, sgn: int, idxs: list[int], printedChangeBeats: set[int], bpb: int, maxBeats: int,
    barStartSet: set[int] | None = None,
) -> int:
    lo, hi = cur + 2, min(k1 - 2, cur + maxBeats)
    if hi < lo:
        return min(k1 - 1, cur + maxBeats)
    mono = [q for q in range(lo, hi + 1) if sgn * (idxs[q] - idxs[cur]) >= 0 and sgn * (idxs[k1] - idxs[q]) >= 0]
    cands = mono if mono else list(range(lo, hi + 1))
    isBar = (lambda q: q in barStartSet) if barStartSet is not None else (lambda q: q % bpb == 0)
    anchors = [q for q in cands if q in printedChangeBeats or (isBar(q) and idxs[q] != idxs[cur])]
    if anchors:
        return anchors[-1]
    barlines = [q for q in cands if isBar(q)]
    return barlines[-1] if barlines else cands[len(cands) // 2]


def _decomposeGouldLongRamps(
    ramps: list[tuple[int, int, int, float, bool]], idxs: list[int], curveDb: np.ndarray,
    printedChangeBeats: set[int], bpb: int, maxBeats: int = _MAX_VISIBLE_WEDGE_BEATS,
    barStartSet: set[int] | None = None,
) -> list[tuple[int, int, int, float, bool]]:
    out: list[tuple[int, int, int, float, bool]] = []
    for k0, k1, sgn, dDb, endsP in ramps:
        if (k1 - k0) <= maxBeats:
            if sgn * (idxs[k1] - idxs[k0]) >= 0:
                out.append((k0, k1, sgn, dDb, endsP))
            continue
        cur = k0
        while (k1 - cur) > maxBeats:
            cut = _chooseGouldSplitBeat(cur, k1, sgn, idxs, printedChangeBeats, bpb, maxBeats, barStartSet)
            if cut <= cur:
                break
            if sgn * (idxs[cut] - idxs[cur]) >= 0:
                out.append((cur, cut, sgn, max(0.5, float(sgn) * (float(curveDb[cut]) - float(curveDb[cur]))), cut in printedChangeBeats))
            cur = cut
        if (k1 - cur) >= 2 and sgn * (idxs[k1] - idxs[cur]) >= 0:
            out.append((cur, k1, sgn, max(0.5, float(sgn) * (float(curveDb[k1]) - float(curveDb[cur]))), endsP))
    return out


def _isVisibleRampEligible(
    dRungs: int, spanB: int, dRms: float, endsPrinted: bool, baroqueW: float = 0.0,
) -> bool:
    minDb = 2.8 + 4.5 * baroqueW
    if not math.isfinite(dRms) or spanB < 2 or spanB > _MAX_VISIBLE_WEDGE_BEATS or dRungs < 1 or dRms < minDb:
        return False
    if baroqueW >= 0.45:
        return dRungs >= 2 and dRms >= minDb + 0.8
    return (dRungs >= 2) or dRms >= 3.2 or endsPrinted


def _conflictsWithVisible(k0: int, k1: int, sgn: int, chosenSpans: list[tuple[int, int, int]]) -> bool:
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
    rawRamps: list[tuple[int, int, int, float, bool]], idxs: list[int], nBeats: int, bpb: int,
    baroqueW: float = 0.0, hiddenOnlyKeys: set[tuple[int, int]] | None = None,
) -> set[int]:
    skipKeys = hiddenOnlyKeys or set()
    visCandidates = [
        (dRms + 1.4 * abs(idxs[k1] - idxs[k0]) + (1.2 if endsP else 0.0) + 0.15 * (k1 - k0), ri)
        for ri, (k0, k1, _sgn, dRms, endsP) in enumerate(rawRamps)
        if (k0, k1) not in skipKeys and _isVisibleRampEligible(abs(idxs[k1] - idxs[k0]), k1 - k0, dRms, endsP, baroqueW=baroqueW)
    ]
    visCandidates.sort(key=lambda x: -x[0])
    chosenVis: set[int] = set()
    chosenSpans: list[tuple[int, int, int]] = []
    for _, ri in visCandidates:
        k0, k1, sgn = rawRamps[ri][0], rawRamps[ri][1], rawRamps[ri][2]
        if not _conflictsWithVisible(k0, k1, sgn, chosenSpans):
            chosenVis.add(ri)
            chosenSpans.append((k0, k1, sgn))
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
        if hairpins and hairpins[-1].endSec > round(t0, 4) + 1e-6:
            t0 = hairpins[-1].endSec
        if t1 <= t0 + 0.05:
            continue
        isVis = ri in chosenVis
        hairpins.append(
            HairpinEvent(
                instrumentId=leadInstrumentId, wedgeType="crescendo" if sgn > 0 else "diminuendo",
                startSec=round(t0, 4), endSec=round(t1, 4), startDynamic=beatPlaybackDynamics[k0],
                endDynamic=beatPlaybackDynamics[k1], hidden=not isVis, source="sphere_print" if isVis else "sphere_perform",
            )
        )
        nPrint += int(isVis)
        nPerform += int(not isVis)
        coveredInterior.update(range(k0 + 1, k1))

    nKnots, lastLv = 0, None
    for k in range(nBeats):
        if k not in coveredInterior and beatPlaybackDynamics[k] != lastLv:
            nKnots += 1
            lastLv = beatPlaybackDynamics[k]
    return hairpins, nPrint, nPerform, nKnots


def _pruneOscillatingRamps(
    ramps: list[tuple[int, int, int, float, bool]],
) -> list[tuple[int, int, int, float, bool]]:
    out: list[tuple[int, int, int, float, bool]] = []
    for cur in ramps:
        if out:
            prev = out[-1]
            oppSign = prev[2] != cur[2]
            closeGap = (cur[0] - prev[1]) <= 2
            bothShort = (prev[1] - prev[0]) <= 3 and (cur[1] - cur[0]) <= 3
            if oppSign and closeGap and bothShort and min(prev[3], cur[3]) < 4.5:
                if cur[3] > prev[3]:
                    out[-1] = cur
                continue
        out.append(cur)
    return out


def _mergePlaAndPavaRamps(
    plaSegs: list[PlaSegment],
    pavaRamps: list[tuple[int, int, int, float]],
    idxs: list[int],
    printedChangeBeats: set[int],
    minDeltaDb: float = 1.5,
) -> list[tuple[int, int, int, float, bool]]:
    merged: list[tuple[int, int, int, float, bool]] = []
    for seg in plaSegs:
        if seg.regime != "R" or seg.endBeat <= seg.startBeat + 1:
            continue
        sgn = 1 if seg.endRank > seg.startRank else -1
        signedDelta = float(sgn) * float(seg.deltaDb)
        if sgn * (idxs[seg.endBeat] - idxs[seg.startBeat]) >= 0 and math.isfinite(signedDelta) and signedDelta >= minDeltaDb:
            merged.append((seg.startBeat, seg.endBeat, sgn, signedDelta, seg.endBeat in printedChangeBeats))
    for sB, eB, sgn, signedDelta in pavaRamps:
        if sgn * (idxs[eB] - idxs[sB]) >= 0 and not any(sB < me and ms < eB for ms, me, _, _, _ in merged):
            merged.append((sB, eB, sgn, signedDelta, eB in printedChangeBeats))
    merged.sort(key=lambda x: x[0])
    return _pruneOscillatingRamps(merged)


def _extractPlaRawRamps(
    excCurveLDyn: np.ndarray, hasNotes: np.ndarray | None, idxs: list[int], breakBeats: set[int],
    printedChangeBeats: set[int], bpb: int, baroqueW: float = 0.0, barStartSet: set[int] | None = None,
    primaryArchetype: str = "hammered_plucked_poly",
) -> list[tuple[int, int, int, float, bool]]:
    table = MUSESOUNDS_1NOTE_DBFS.get(primaryArchetype, MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"])
    levelDbs = np.array([table[lv] for lv in _MUSESOUNDS_DYN_ORDER], dtype=np.float64)
    nBeats = min(len(excCurveLDyn), len(idxs))
    if nBeats < 3:
        return []
    lSlice = np.asarray(excCurveLDyn[:nBeats], dtype=np.float64)
    if not np.all(np.isfinite(lSlice)):
        return []
    act = np.asarray(hasNotes[:nBeats], dtype=bool) if (hasNotes is not None and len(hasNotes) >= nBeats) else np.ones(nBeats, dtype=bool)
    medShift = float(np.median(levelDbs[np.asarray(idxs[:nBeats], dtype=np.int64)]) - np.median(lSlice))
    shifted = lSlice + medShift
    minDelta = 1.5 + 3.0 * baroqueW
    plaSegs = solvePlane2HairpinPlaDp(shifted, act, levelDbs, breakBeats)
    pavaRamps = extractContinuousPavaRamps(shifted, act, breakBeats, minDeltaDb=minDelta, minSpan=2)
    merged = _mergePlaAndPavaRamps(plaSegs, pavaRamps, idxs, printedChangeBeats, minDeltaDb=minDelta)
    return _decomposeGouldLongRamps(merged, idxs, shifted, printedChangeBeats, bpb, barStartSet=barStartSet)


def _trimSilentRampEdges(
    ramps: list[tuple[int, int, int, float, bool]],
    hasNotes: np.ndarray | None,
    printedChangeBeats: set[int],
) -> list[tuple[int, int, int, float, bool]]:
    if hasNotes is None or not ramps:
        return ramps
    nB = len(hasNotes)
    out: list[tuple[int, int, int, float, bool]] = []
    for k0, k1, sgn, dRms, _ in ramps:
        a, b = max(0, k0), min(nB, k1)
        while a < b and not bool(hasNotes[a]):
            a += 1
        while b > a and not bool(hasNotes[b - 1]):
            b -= 1
        if (b - a) >= 2:
            out.append((a, b, sgn, dRms, b in printedChangeBeats))
    return out


def _barStartBeatsForIndices(
    barIndices: list[int] | set[int], downbeatBeatIndices: list[int] | None, bpb: int, nBeats: int,
) -> set[int]:
    out: set[int] = set()
    for mI in barIndices:
        b = measureBeatToBeatIndex(mI + 1, 0, downbeatBeatIndices, bpb, nBeats)
        if 0 < b < nBeats:
            out.add(b)
    return out


def buildDualEntitySphereHairpins(
    beatPlaybackDynamics: list[str], beatSpans: list[tuple[float, float]], smoothBeatRmsDb: np.ndarray,
    printedBarDyns: list[str], suddenBeats: set[int], suddenBars: set[int], beatsPerBar: int,
    leadInstrumentId: str, excCurveLDyn: np.ndarray | None = None, hasNotes: np.ndarray | None = None,
    softDnaSummary: object | None = None, downbeatBeatIndices: list[int] | None = None,
    primaryArchetype: str = "hammered_plucked_poly",
) -> tuple[list[HairpinEvent], int, int, int]:
    """Dual-Entity 3-Law Gradual Hairpin Synthesizer (`Sphere_Print <= 10 beats` + `Sphere_Perform` hidden)."""
    nBeats = min(len(beatPlaybackDynamics), len(beatSpans), len(smoothBeatRmsDb))
    if nBeats < 3 or not leadInstrumentId:
        return [], 0, 0, 0
    lvToIdx = {lv: i for i, lv in enumerate(_MUSESOUNDS_DYN_ORDER)}
    mfIdx = lvToIdx.get("mf", len(_MUSESOUNDS_DYN_ORDER) // 2)
    idxs = [lvToIdx.get(beatPlaybackDynamics[k], mfIdx) for k in range(nBeats)]
    eDb = np.asarray(smoothBeatRmsDb[:nBeats], dtype=np.float64)
    bpb = max(1, int(beatsPerBar))
    baroqueW = _baroqueDnaWeight(softDnaSummary)
    barStartSet = set(canonicalMeasureStartBeats(nBeats, downbeatBeatIndices, bpb))
    dynBreakBeats = _barStartBeatsForIndices(suddenBars, downbeatBeatIndices, bpb, nBeats)
    breakBeats = {b for b in suddenBeats if 0 < b < nBeats} | dynBreakBeats
    chgBars = [mI for mI in range(1, len(printedBarDyns)) if printedBarDyns[mI] != printedBarDyns[mI - 1]]
    printedChangeBeats = _barStartBeatsForIndices(chgBars, downbeatBeatIndices, bpb, nBeats)
    if excCurveLDyn is not None and len(excCurveLDyn) >= nBeats:
        rawRamps = _extractPlaRawRamps(excCurveLDyn, hasNotes, idxs, breakBeats, printedChangeBeats, bpb, baroqueW=baroqueW, barStartSet=barStartSet, primaryArchetype=primaryArchetype)
        curveRef = np.asarray(excCurveLDyn[:nBeats], dtype=np.float64)
    else:
        subSegments = _buildRampSubSegments(nBeats, breakBeats, printedChangeBeats)
        rawRamps = _decomposeGouldLongRamps(
            _extractRawRamps(idxs, eDb, subSegments, printedChangeBeats), idxs, eDb, printedChangeBeats, bpb, barStartSet=barStartSet
        )
        curveRef = eDb
    rawRamps = _trimSilentRampEdges(rawRamps, hasNotes, printedChangeBeats)
    rawRamps, aclBridgeKeys = applyAclRampCoupling(
        rawRamps, idxs, curveRef, hasNotes, breakBeats, printedChangeBeats, baroqueW=baroqueW, maxVisibleBeats=_MAX_VISIBLE_WEDGE_BEATS, snapBreakBeats=dynBreakBeats,
    )
    chosenVis = _selectVisiblePrintRamps(rawRamps, idxs, nBeats, bpb, baroqueW=baroqueW, hiddenOnlyKeys=aclBridgeKeys)
    return _materializeSphereHairpins(rawRamps, chosenVis, beatPlaybackDynamics, beatSpans, leadInstrumentId, nBeats)


def _updateEarliestBarDyn(slots: list[tuple[float, str] | None], mI: int, onsetSec: float, dynamic: str) -> None:
    prev = slots[mI]
    if prev is None or onsetSec < prev[0]:
        slots[mI] = (onsetSec, dynamic)


def _extractPrintedBarDyns(
    graph: CandidateNoteGraph, preset: InstrumentationPreset, leadId: str, nBars: int, beatsPerBar: int,
) -> list[str]:
    if nBars <= 0:
        return []
    barFirstLead: list[tuple[float, str] | None] = [None] * nBars
    barFirstAny: list[tuple[float, str] | None] = [None] * nBars
    validIds = {inst.id for inst in preset.instruments}
    isSingle = len(preset.instruments) == 1
    dbs = graph.downbeatBeatIndices or None
    for n in graph.notes:
        mI = max(0, min(nBars - 1, _noteBarIndex(n.onsetSec, graph.beatTimesSec, graph.tempoBpm, beatsPerBar, dbs) - 1))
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
    return {int(x) for x in tempoBps if 0 <= int(x) < nBeats}, {int(x) - 1 for x in dynBps if int(x) >= 1}


def _updateSyncReportCounts(gcRep: dict, nPrint: int, nPerf: int, nKnots: int | None = None) -> None:
    hasSnake = any(k in gcRep for k in ("sphere_print_hairpins", "sudden_tempo_breakpoints", "sudden_dynamic_breakpoints"))
    hasCamel = any(k in gcRep for k in ("spherePrintHairpins", "suddenTempoBreakpoints", "suddenDynamicBreakpoints"))
    if hasSnake and not hasCamel:
        gcRep["sphere_print_hairpins"], gcRep["sphere_perform_hairpins"] = nPrint, nPerf
        if nKnots is not None:
            gcRep["sphere_perform_knots"] = nKnots
    else:
        gcRep["spherePrintHairpins"], gcRep["spherePerformHairpins"] = nPrint, nPerf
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
        return pair[1] if (counts[pair[0]] == 0 and counts[pair[1]] > 0) else pair[0]
    return max(ids, key=lambda i: counts[i])


def syncDualEntitySphereHairpins(
    graph: CandidateNoteGraph, audio: np.ndarray, preset: InstrumentationPreset, sampleRate: int = 44100,
) -> CandidateNoteGraph:
    """Re-synchronize `Sphere_Print` + `Sphere_Perform` hairpins & multi-bar `cresc.`/`dim.` after RMS calibration."""
    if graph.timeSigDen <= 0 or graph.timeSigNum <= 0:
        raise ValueError(f"Invalid time signature {graph.timeSigNum}/{graph.timeSigDen}")
    nBeats = len(graph.beatPlaybackDynamics)
    leadId = _selectSyncLeadInstrument(preset, graph)
    if leadId is None or nBeats < 3 or len(graph.beatTimesSec) < 2:
        return graph
    barBounds = canonicalBarBoundsFromGraph(graph)
    barBeatRanges = canonicalBarBeatRanges(barBounds, graph.beatTimesSec, nBeats)
    beatsPerBar = canonicalMedianBeatsPerBar(barBeatRanges, int(graph.timeSigNum), int(graph.timeSigDen))
    beatSpans, rawBeatRmsDb = _measureBeatSpansAndRms(
        audio, sampleRate, graph.beatTimesSec, graph.durationSec, graph.tempoBpm, nBeats
    )
    gcRep = dict(graph.globalControllerReport or {})
    suddenBeats, suddenBars = _extractSyncBreakpoints(gcRep, nBeats)
    dbs = graph.downbeatBeatIndices or None
    smoothBeatRmsDb = _smoothConnectedEnergyWave(rawBeatRmsDb, suddenBeats, suddenBars, beatsPerBar, 1.35, downbeatBeatIndices=dbs)
    printedBarDyns = _extractPrintedBarDyns(graph, preset, leadId, max(1, len(barBounds)), beatsPerBar)
    breakBeats = canonicalSuddenBreakBeats(suddenBeats, suddenBars, barBeatRanges, nBeats, beatsPerBar)
    excCurveLDyn, _, hasNotes = computeDeconfoundedExcitationCurve(graph.notes, graph.pedals, beatSpans, smoothBeatRmsDb, breakBeats)
    leadSpec = next((inst for inst in preset.instruments if inst.id == leadId), None)
    arch = classifyInstrumentArchetype(leadSpec) if leadSpec is not None else "hammered_plucked_poly"
    hpList, nPrint, nPerf, nKnots = buildDualEntitySphereHairpins(
        graph.beatPlaybackDynamics, beatSpans, smoothBeatRmsDb, printedBarDyns, suddenBeats, suddenBars, beatsPerBar, leadId,
        excCurveLDyn=excCurveLDyn, hasNotes=hasNotes, softDnaSummary=graph.softDnaSummary, downbeatBeatIndices=dbs, primaryArchetype=arch,
    )
    _updateSyncReportCounts(gcRep, nPrint, nPerf, nKnots)
    keptOther = [h for h in graph.hairpins if h.instrumentId != leadId and h.source not in ("sphere_print", "sphere_perform")]
    updated = graph.model_copy(update={"hairpins": sorted(keptOther + hpList, key=lambda h: (h.startSec, h.instrumentId)), "globalControllerReport": gcRep})
    return syncMultibarDynamicTexts(updated, preset)


def _mapSecToBeatIdx(sec: float, btsArr: np.ndarray, tempoBpm: float, nB: int) -> int:
    if btsArr.size >= 2:
        return max(0, min(nB - 1, int(np.argmin(np.abs(btsArr - sec)))))
    return max(0, min(nB - 1, int(round(sec / (60.0 / max(20.0, float(tempoBpm)))))))


def _isHairpinMonotonic(wedgeType: str, ranks: list[int], allowFlat: bool = False) -> bool:
    if len(ranks) < 2:
        return False
    r0, r1 = ranks[0], ranks[-1]
    if wedgeType == "crescendo":
        return ((r1 >= r0) if allowFlat else (r1 > r0)) and all(ranks[i] <= ranks[i + 1] for i in range(len(ranks) - 1))
    if wedgeType == "diminuendo":
        return ((r1 <= r0) if allowFlat else (r1 < r0)) and all(ranks[i] >= ranks[i + 1] for i in range(len(ranks) - 1))
    return False


def _windowPrintedRanks(notes: list, tLo: float, tHi: float, lvlRank: dict[str, int], mfIdx: int) -> list[int]:
    return [lvlRank.get(n.dynamic, mfIdx) for n in notes if tLo <= n.onsetSec <= tHi]


def _isVisiblePrintedConsistent(hp: HairpinEvent, graph: CandidateNoteGraph, lvlRank: dict[str, int], mfIdx: int) -> bool:
    if hp.hidden or not graph.notes:
        return True
    cand = [n for n in graph.notes if n.instrumentId == hp.instrumentId] or graph.notes
    startRanks = _windowPrintedRanks(cand, hp.startSec - 0.15, hp.startSec + 0.35, lvlRank, mfIdx)
    endRanks = _windowPrintedRanks(cand, hp.endSec - 0.35, hp.endSec + 0.15, lvlRank, mfIdx)
    if not startRanks or not endRanks:
        return True
    pr0, pr1 = startRanks[0], endRanks[-1]
    return not ((hp.wedgeType == "crescendo" and pr1 < pr0) or (hp.wedgeType == "diminuendo" and pr1 > pr0))


def _applyReconciledHairpins(graph: CandidateNoteGraph, reconciled: list[HairpinEvent]) -> CandidateNoteGraph:
    if len(reconciled) == len(graph.hairpins) and all(
        a.startDynamic == b.startDynamic and a.endDynamic == b.endDynamic for a, b in zip(reconciled, graph.hairpins)
    ):
        return graph
    updates: dict = {"hairpins": reconciled}
    if graph.globalControllerReport is not None:
        gcRep = dict(graph.globalControllerReport)
        _updateSyncReportCounts(gcRep, sum(not h.hidden for h in reconciled), sum(h.hidden for h in reconciled))
        updates["globalControllerReport"] = gcRep
    return graph.model_copy(update=updates)


def reconcileHairpinsToCalibratedDynamics(graph: CandidateNoteGraph) -> CandidateNoteGraph:
    """Drop hairpins contradicting calibrated knot/printed dynamics while preserving sub-rung hidden ramps."""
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
        if not _isHairpinMonotonic(hp.wedgeType, ranks, allowFlat=bool(hp.hidden)) or not _isVisiblePrintedConsistent(hp, graph, lvlRank, mfIdx):
            continue
        reconciled.append(hp.model_copy(update={"startDynamic": graph.beatPlaybackDynamics[k0], "endDynamic": graph.beatPlaybackDynamics[k1]}))
    return _applyReconciledHairpins(graph, reconciled)
