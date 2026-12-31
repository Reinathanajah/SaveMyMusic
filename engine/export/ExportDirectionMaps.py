"""Direction map planning for wedges, pedals, expressions, and beat/barline-snapped 8va/8vb spans."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

from engine.conductor.ChordClusterSSOT import clusterNotesByOnset
from engine.export.NoteXMLBuilder import _appendOctaveShiftDirection, _appendWedgeDirection
from engine.ingress.FFmpegLoader import toMonoFiniteFloat32
from engine.Schema import CandidateNoteGraph, ExpressionEvent, InstrumentationPreset, OctaveShiftEvent
from engine.structure.BarGridSSOT import (
    MeasureDivGrid,
    beatsPerBarForMeter,
    buildQuarterBeatTimes,
    divToMeasureAndRel,
    localSpbAt,
    resolveBeatStepForMeter,
)
from engine.structure.BeatTracker import mapTimeToFractionalBeat

_DOWNBEAT_ANTICIPATION_BEATS: float = 0.045
_MIN_TEMPO_BPM: float = 20.0
_EXTREME_8VA_TRIGGER_MIDI: int = 92
_SUPER_EXTREME_8VA_MIDI: int = 95
_EXTREME_8VB_TRIGGER_MIDI: int = 27
_BOWED_STRING_GM_PROGRAMS: frozenset[int] = frozenset({41, 42, 43, 44, 45, 46, 49, 50})

_PLAYING_TECHNIQUES: frozenset[str] = frozenset({
    "pizz.", "pizz", "arco", "con sord.", "con sord", "senza sord.", "senza sord",
    "con sordino", "senza sordino", "sul pont.", "sul pont", "sul tasto", "col legno",
    "div.", "divisi", "unis.", "a 2", "solo", "tutti", "open", "stopped", "mute", "harm.", "trem.",
})
_DYNAMIC_TEXT_MARKERS: frozenset[str] = frozenset({
    "cresc.", "dim.", "crescendo", "diminuendo", "poco a poco cresc.", "poco a poco dim.",
    "perdendosi", "mancando", "morendo", "smorzando", "subito p", "subito f", "subito pp", "subito ff",
})


def _validatePositiveGrid(divisions: int, measureDivs: int = 1, totalMeasures: int = 1) -> None:
    invalid = (
        isinstance(divisions, bool)
        or int(divisions) <= 0
        or isinstance(measureDivs, bool)
        or int(measureDivs) <= 0
        or isinstance(totalMeasures, bool)
        or int(totalMeasures) <= 0
    )
    if invalid:
        raise ValueError(f"Grid sizes must be positive, got ({divisions!r}, {measureDivs!r}, {totalMeasures!r})")


def _barInfoForDiv(
    absDiv: int,
    measureDivs: int,
    totalMeasures: int,
    divGrid: MeasureDivGrid | None,
) -> tuple[int, int, int, int]:
    if divGrid is not None:
        mIdx, _ = divToMeasureAndRel(absDiv, divGrid)
        mIdx = min(totalMeasures - 1, max(0, mIdx))
        bStart = divGrid.measureStartDivs[mIdx]
        bDivs = divGrid.measureDivsList[mIdx]
        return mIdx, bStart, bDivs, max(0, absDiv - bStart)
    mIdx = min(totalMeasures - 1, max(0, absDiv // measureDivs))
    bStart = mIdx * measureDivs
    return mIdx, bStart, measureDivs, max(0, absDiv - bStart)


def _barIndexForDiv(absDiv: int, measureDivs: int, divGrid: MeasureDivGrid | None) -> int:
    if divGrid is not None:
        return divToMeasureAndRel(absDiv, divGrid)[0]
    return max(0, absDiv // measureDivs)


def _barStartForIndex(mIdx: int, measureDivs: int, divGrid: MeasureDivGrid | None) -> int:
    if divGrid is not None:
        clamped = min(len(divGrid.measureStartDivs) - 1, max(0, mIdx))
        return divGrid.measureStartDivs[clamped]
    return max(0, mIdx) * measureDivs


def _timeToAbsDiv(timeSec: float, graph: CandidateNoteGraph, divisions: int) -> int:
    _validatePositiveGrid(divisions)
    tSec = float(timeSec)
    if not math.isfinite(tSec):
        raise ValueError(f"timeSec must be finite, got {timeSec!r}")
    spb = 60.0 / max(_MIN_TEMPO_BPM, float(graph.tempoBpm))
    if len(graph.beatTimesSec) >= 2:
        if graph.timeSigChanges:
            qBts, _ = buildQuarterBeatTimes(
                graph.beatTimesSec,
                graph.timeSigNum,
                graph.timeSigDen,
                spb,
                downbeatBeatIndices=graph.downbeatBeatIndices or None,
                timeSigChanges=graph.timeSigChanges,
            )
            b = mapTimeToFractionalBeat(tSec, qBts, graph.tempoBpm)
        else:
            b = mapTimeToFractionalBeat(tSec, graph.beatTimesSec, graph.tempoBpm)
            meterBpb = beatsPerBarForMeter(graph.timeSigNum, graph.timeSigDen)
            beatStep = max(
                0.25,
                resolveBeatStepForMeter(
                    graph.timeSigNum,
                    graph.timeSigDen,
                    graph.beatTimesSec,
                    spb,
                    None,
                    downbeatBeatIndices=graph.downbeatBeatIndices or None,
                ),
            )
            b = b * (meterBpb / beatStep)
    else:
        leadIn = max(0.0, float(graph.leadInSec))
        b = (tSec - leadIn) / spb
    ceilB = math.ceil(b)
    if 0.0 < (ceilB - b) <= _DOWNBEAT_ANTICIPATION_BEATS:
        b = float(ceilB)
    return max(0, int(round(b * divisions)))


def _finiteSpanDivs(
    startSec: float,
    endSec: float,
    graph: CandidateNoteGraph,
    divisions: int,
    maxTotal: int,
) -> tuple[int, int] | None:
    if not (math.isfinite(startSec) and math.isfinite(endSec)) or endSec <= startSec:
        return None
    rawS = _timeToAbsDiv(startSec, graph, divisions)
    rawE = _timeToAbsDiv(endSec, graph, divisions)
    if rawS >= maxTotal or rawE <= 0:
        return None
    return max(0, rawS), min(maxTotal, rawE)


def _snapToBeatOrBarline(
    posDiv: int,
    divisions: int,
    measureDivs: int,
    tol: int = 4,
    divGrid: MeasureDivGrid | None = None,
) -> int:
    _validatePositiveGrid(divisions, measureDivs)
    if posDiv <= 0:
        return 0
    if divGrid is not None:
        if posDiv >= divGrid.totalDivs:
            return posDiv
        mIdx, barRem = divToMeasureAndRel(posDiv, divGrid)
        curBarDivs = divGrid.measureDivsList[mIdx]
    else:
        barRem = posDiv % measureDivs
        curBarDivs = measureDivs
    if barRem <= tol:
        return posDiv - barRem
    if curBarDivs - barRem <= tol:
        return posDiv + (curBarDivs - barRem)
    beatRem = barRem % divisions
    if beatRem <= tol:
        return posDiv - beatRem
    upDelta = divisions - beatRem
    if upDelta <= tol and (barRem + upDelta) <= curBarDivs:
        return posDiv + upDelta
    return posDiv


def _buildWedgeMaps(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    cadenzaBars: set[int] | None = None,
    divGrid: MeasureDivGrid | None = None,
) -> tuple[dict[tuple[str, int], dict[int, tuple[str, bool]]], dict[tuple[str, int], dict[int, bool]]]:
    """Place clean non-overlapping hairpin wedges while preserving explicit `hidden` flags."""
    _validatePositiveGrid(divisions, measureDivs, totalMeasures)
    starts: dict[tuple[str, int], dict[int, tuple[str, bool]]] = {}
    stops: dict[tuple[str, int], dict[int, bool]] = {}
    maxTotal = divGrid.totalDivs if divGrid is not None else (totalMeasures * measureDivs)
    cadSet = cadenzaBars or set()
    byInst: dict[str, list[tuple[int, int, str, bool]]] = {}
    for hp in graph.hairpins:
        if hp.instrumentId not in validInstIds:
            continue
        span = _finiteSpanDivs(hp.startSec, hp.endSec, graph, divisions, maxTotal)
        if span is None or (span[1] - span[0]) < divisions:
            continue
        byInst.setdefault(hp.instrumentId, []).append((span[0], span[1], hp.wedgeType, bool(hp.hidden)))
    for iid, spans in byInst.items():
        lastEnd = -1
        for sAbs, eAbs, wType, isHid in sorted(spans):
            if sAbs < lastEnd:
                continue
            sm, smStart, _, _ = _barInfoForDiv(sAbs, measureDivs, totalMeasures, divGrid)
            em, emStart, _, _ = _barInfoForDiv(max(0, eAbs - 1), measureDivs, totalMeasures, divGrid)
            if any(m in cadSet for m in range(sm, em + 1)):
                continue
            starts.setdefault((iid, sm), {})[sAbs - smStart] = (wType, isHid)
            stops.setdefault((iid, em), {})[eAbs - emStart] = isHid
            lastEnd = eAbs
    return starts, stops


def _resolvePedaledStaffIds(
    buckets: dict | None,
    preset: InstrumentationPreset | None = None,
) -> tuple[str, ...]:
    if preset is not None and preset.instruments:
        fClefs = [inst.id for inst in preset.instruments if inst.clefSign == "F"]
        if fClefs:
            return tuple(fClefs)
        lowest = min(preset.instruments, key=lambda s: (s.midiMin + s.midiMax, s.id))
        return (lowest.id,)
    if not buckets:
        return ("piano_lh",)
    instIds = sorted({str(k[0]) for k in buckets})
    lhIds = [iid for iid in instIds if iid.endswith("_lh")]
    return tuple(lhIds) if lhIds else tuple(instIds)


def _dedupSustainSpans(sustainSpans: list[tuple[int, int]], minDur: int) -> list[tuple[int, int]]:
    dedup: list[tuple[int, int]] = []
    for sQ, eQ in sorted(sustainSpans):
        if eQ < sQ + minDur:
            continue
        if dedup and sQ < dedup[-1][1] and (sQ - dedup[-1][0]) < minDur:
            dedup[-1] = (dedup[-1][0], max(dedup[-1][1], eQ))
        else:
            dedup.append((sQ, eQ))
    return dedup


def _snapSinglePedalDiv(
    absDiv: int,
    buckets: dict,
    measureDivs: int,
    totalMeasures: int,
    isStart: bool,
    staffIds: tuple[str, ...],
    divGrid: MeasureDivGrid | None = None,
) -> int:
    maxTotal = divGrid.totalDivs if divGrid is not None else (totalMeasures * measureDivs)
    if absDiv <= 0:
        return 0
    if absDiv >= maxTotal:
        return maxTotal
    mIdx, barStart, curBarDivs, rel = _barInfoForDiv(absDiv, measureDivs, totalMeasures, divGrid)
    evts = [e for sid in staffIds for v in (1, 2, 3, 4) for e in buckets.get((sid, v, mIdx), ())]
    if not evts:
        if isStart:
            if rel >= curBarDivs // 2 and mIdx + 1 < totalMeasures:
                return barStart + curBarDivs
            return barStart
        return (barStart + curBarDivs) if rel > 0 else barStart
    pts = sorted({0, curBarDivs} | {max(0, min(curBarDivs, int(e[k]))) for e in evts for k in (0, 1)})
    return barStart + min(pts, key=lambda p: (abs(p - rel), p))


def _buildPedalMaps(
    graph: CandidateNoteGraph,
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    buckets: dict | None = None,
    preset: InstrumentationPreset | None = None,
    divGrid: MeasureDivGrid | None = None,
) -> tuple[dict[int, dict[int, list[str]]], dict[int, dict[int, list[str]]]]:
    _validatePositiveGrid(divisions, measureDivs, totalMeasures)
    pedalMap: dict[int, dict[int, list[str]]] = {}
    unaMap: dict[int, dict[int, list[str]]] = {}
    maxTotal = divGrid.totalDivs if divGrid is not None else (totalMeasures * measureDivs)
    qStep = max(1, divisions // 4)
    minDur = qStep
    chainGap = max(1, divisions // 2)
    sustainSpans: list[tuple[int, int]] = []
    unaSpans: list[tuple[int, int]] = []
    for ped in sorted(graph.pedals, key=lambda p: (p.startSec, p.endSec)):
        span = _finiteSpanDivs(ped.startSec, ped.endSec, graph, divisions, maxTotal)
        if span is None:
            continue
        sQ = max(0, min(maxTotal - qStep, int(round(span[0] / float(qStep))) * qStep))
        eQ = min(maxTotal, int(round(span[1] / float(qStep))) * qStep)
        if eQ <= sQ:
            continue
        if ped.pedalType == "sustain":
            _, _, _, barOver = _barInfoForDiv(eQ, measureDivs, totalMeasures, divGrid)
            if 0 < barOver <= qStep and (eQ - barOver) >= sQ + minDur:
                eQ -= barOver
            sustainSpans.append((sQ, eQ))
        elif ped.pedalType == "una_corda":
            unaSpans.append((sQ, eQ))

    staffIds = _resolvePedaledStaffIds(buckets, preset)
    dedup = _dedupSustainSpans(sustainSpans, minDur)
    if buckets is not None and dedup:
        snapped: list[tuple[int, int]] = []
        for sQ, eQ in dedup:
            ns = _snapSinglePedalDiv(sQ, buckets, measureDivs, totalMeasures, True, staffIds, divGrid=divGrid)
            ne = _snapSinglePedalDiv(eQ, buckets, measureDivs, totalMeasures, False, staffIds, divGrid=divGrid)
            if ne >= ns + minDur:
                snapped.append((ns, ne))
        dedup = _dedupSustainSpans(snapped, minDur)

    pedalOpen = False
    prevEnd = -999
    for sQ, eQ in dedup:
        sQ = max(sQ, prevEnd)
        if eQ < sQ + minDur:
            continue
        sm, smStart, _, _ = _barInfoForDiv(sQ, measureDivs, totalMeasures, divGrid)
        sd = sQ - smStart
        if pedalOpen and (sQ - prevEnd) <= chainGap:
            pedalMap.setdefault(sm, {}).setdefault(sd, []).append("change")
        else:
            if pedalOpen:
                pm, pmStart, _, _ = _barInfoForDiv(max(0, prevEnd - 1), measureDivs, totalMeasures, divGrid)
                pedalMap.setdefault(pm, {}).setdefault(prevEnd - pmStart, []).append("stop")
            pedalMap.setdefault(sm, {}).setdefault(sd, []).append("start")
            pedalOpen = True
        prevEnd = eQ
    if pedalOpen:
        pm, pmStart, _, _ = _barInfoForDiv(max(0, prevEnd - 1), measureDivs, totalMeasures, divGrid)
        pedalMap.setdefault(pm, {}).setdefault(prevEnd - pmStart, []).append("stop")

    mergedUna: list[tuple[int, int]] = []
    for sQ, eQ in sorted(unaSpans):
        if mergedUna and sQ <= mergedUna[-1][1] + 2 * divisions:
            mergedUna[-1] = (mergedUna[-1][0], max(mergedUna[-1][1], eQ))
        else:
            mergedUna.append((sQ, eQ))
    effMinUna = (2 * divisions) if totalMeasures >= 4 else min(2 * divisions, measureDivs // 2)
    for sQ, eQ in mergedUna:
        if (eQ - sQ) < effMinUna:
            continue
        sm, _, _, sRel = _barInfoForDiv(sQ, measureDivs, totalMeasures, divGrid)
        sd = (sRel // divisions) * divisions
        eBarIdx, eBarStart, eBarDivs, eRel = _barInfoForDiv(max(0, eQ - 1), measureDivs, totalMeasures, divGrid)
        if eQ >= eBarStart + eBarDivs:
            em = eBarIdx + 1
            ed = 0
            if em >= totalMeasures:
                em = totalMeasures - 1
                ed = eBarDivs
        else:
            em = eBarIdx
            ed = (eRel // divisions) * divisions
        if (em, ed) > (sm, sd):
            unaMap.setdefault(sm, {}).setdefault(sd, []).append("una corda")
            unaMap.setdefault(em, {}).setdefault(ed, []).append("tre corde")
    return pedalMap, unaMap


def _buildExpressionMap(
    graph: CandidateNoteGraph,
    totalMeasures: int,
    validInstIds: set[str] | None = None,
) -> dict[tuple[str, int], list[str]]:
    _validatePositiveGrid(1, 1, totalMeasures)
    exprMap: dict[tuple[str, int], list[str]] = {}
    lastCharBar: dict[tuple[str, str], int] = {}
    usedCharBar: dict[str, set[int]] = {}
    for expr in sorted(graph.expressions, key=lambda e: (e.measureNumber, e.instrumentId)):
        iid = expr.instrumentId
        if validInstIds is not None and iid != "all" and iid not in validInstIds:
            continue
        if not (1 <= expr.measureNumber <= totalMeasures):
            continue
        mIdx = expr.measureNumber - 1
        txt = expr.text.strip()
        key = txt.lower()
        if not txt:
            continue
        if key in _PLAYING_TECHNIQUES or key in _DYNAMIC_TEXT_MARKERS:
            existing = exprMap.setdefault((iid, mIdx), [])
            if not any(t.lower() == key for t in existing):
                existing.append(txt)
            continue
        usedInst = usedCharBar.setdefault(iid, set())
        prevBar = lastCharBar.get((iid, key))
        if mIdx in usedInst or (prevBar is not None and (mIdx - prevBar) < 8):
            continue
        exprMap.setdefault((iid, mIdx), []).append(txt)
        lastCharBar[(iid, key)] = mIdx
        usedInst.add(mIdx)
    return exprMap


def _spanBucketPitchSummary(
    buckets: dict | None,
    instId: str,
    sAbs: int,
    eAbs: int,
    measureDivs: int,
    divGrid: MeasureDivGrid | None = None,
) -> tuple[int, int, int]:
    if buckets is None:
        return 0, 127, 0
    sm = _barIndexForDiv(sAbs, measureDivs, divGrid)
    em = max(sm, _barIndexForDiv(max(0, eAbs - 1), measureDivs, divGrid))
    noteCount = 0
    minP = 127
    maxP = 0
    for mIdx in range(sm, em + 1):
        base = _barStartForIndex(mIdx, measureDivs, divGrid)
        for v in (1, 2):
            for ev in buckets.get((instId, v, mIdx), ()):
                evStart = base + ev[0]
                evEnd = base + ev[1]
                if evEnd > sAbs and evStart < eAbs:
                    p = int(ev[2])
                    noteCount += 1
                    minP = min(minP, p)
                    maxP = max(maxP, p)
    return noteCount, minP, maxP


def _spanHasSafeBucketPitches(
    buckets: dict | None,
    instId: str,
    sAbs: int,
    eAbs: int,
    measureDivs: int,
    is8va: bool,
    minSafeHigh: int = 67,
    maxSafeLow: int = 45,
    requireNotes: bool = True,
    minNotes: int = 1,
    divGrid: MeasureDivGrid | None = None,
) -> bool:
    if buckets is None:
        return True
    noteCount, minP, maxP = _spanBucketPitchSummary(buckets, instId, sAbs, eAbs, measureDivs, divGrid=divGrid)
    if noteCount > 0:
        if is8va and minP < minSafeHigh:
            return False
        if (not is8va) and maxP > maxSafeLow:
            return False
    return (noteCount >= minNotes) if requireNotes else True


def _spanHasExtreme8vaPeak(
    buckets: dict | None,
    instId: str,
    sAbs: int,
    eAbs: int,
    measureDivs: int,
    is8va: bool,
    divGrid: MeasureDivGrid | None = None,
) -> bool:
    if buckets is None:
        return False
    noteCount, minP, maxP = _spanBucketPitchSummary(buckets, instId, sAbs, eAbs, measureDivs, divGrid=divGrid)
    if noteCount <= 0:
        return False
    if is8va:
        return minP >= 67 and maxP >= _EXTREME_8VA_TRIGGER_MIDI and (noteCount >= 2 or maxP >= _SUPER_EXTREME_8VA_MIDI)
    return maxP <= 45 and minP <= _EXTREME_8VB_TRIGGER_MIDI


def _barHasOctavePeak(
    buckets: dict,
    instId: str,
    mIdx: int,
    is8va: bool,
    highPeak: int = 90,
    lowPeak: int = 31,
) -> bool:
    for v in (1, 2):
        for ev in buckets.get((instId, v, mIdx), ()):
            p = int(ev[2])
            if (is8va and p >= highPeak) or ((not is8va) and p <= lowPeak):
                return True
    return False


def _trimTrailingNonPeakBars(
    sAbs: int,
    eAbs: int,
    iid: str,
    sType: str,
    measureDivs: int,
    minSpanDivs: int,
    buckets: dict | None,
    divGrid: MeasureDivGrid | None = None,
) -> tuple[int, int]:
    if buckets is None:
        return sAbs, eAbs
    is8va = sType == "8va"
    sm = _barIndexForDiv(sAbs, measureDivs, divGrid)
    em = max(sm, _barIndexForDiv(max(0, eAbs - 1), measureDivs, divGrid))
    if em <= sm or not any(_barHasOctavePeak(buckets, iid, m, is8va) for m in range(sm, em)):
        return sAbs, eAbs
    while em > sm and not _barHasOctavePeak(buckets, iid, em, is8va):
        candEnd = _barStartForIndex(em, measureDivs, divGrid)
        if (candEnd - sAbs) < minSpanDivs:
            break
        eAbs = candEnd
        em -= 1
    return sAbs, eAbs


def _mergeSameTypeOctaveSpans(
    spans: list[tuple[int, int]],
    iid: str,
    sType: str,
    divisions: int,
    measureDivs: int,
    buckets: dict | None,
    cadBars: set[int] | None = None,
    divGrid: MeasureDivGrid | None = None,
) -> list[tuple[int, int, str]]:
    merged: list[tuple[int, int]] = []
    cBars = cadBars or set()
    for sAbs, eAbs in sorted(spans):
        gapBars: set[int] = set()
        if merged and sAbs > merged[-1][1]:
            gStart = _barIndexForDiv(merged[-1][1], measureDivs, divGrid)
            gEnd = max(gStart, _barIndexForDiv(max(0, sAbs - 1), measureDivs, divGrid))
            gapBars = set(range(gStart, gEnd + 1))
        canBridge = (
            bool(merged)
            and not (gapBars & cBars)
            and (sAbs - merged[-1][1]) <= (2 * divisions)
            and _spanHasSafeBucketPitches(
                buckets, iid, merged[-1][1], sAbs, measureDivs, sType == "8va", requireNotes=False, divGrid=divGrid
            )
        )
        if canBridge:
            merged[-1] = (merged[-1][0], max(merged[-1][1], eAbs))
        else:
            merged.append((sAbs, eAbs))
    return [(s, e, sType) for s, e in merged]


def _resolveMutuallyExclusiveOctaveSpans(
    spans: list[tuple[int, int, str]],
    minSpanDivs: int,
    divisions: int,
    measureDivs: int,
    iid: str,
    buckets: dict | None,
    divGrid: MeasureDivGrid | None = None,
) -> list[tuple[int, int, str]]:
    resolved: list[tuple[int, int, str]] = []
    for sAbs, eAbs, sType in sorted(spans, key=lambda x: (x[0], -(x[1] - x[0]))):
        if resolved and sAbs < resolved[-1][1]:
            sAbs = resolved[-1][1]
        isExtreme = _spanHasExtreme8vaPeak(buckets, iid, sAbs, eAbs, measureDivs, sType == "8va", divGrid=divGrid)
        effMin = divisions if isExtreme else minSpanDivs
        if (eAbs - sAbs) < effMin:
            continue
        resolved.append((sAbs, eAbs, sType))
    return resolved


def _cadenzaBarsByInst(graph: CandidateNoteGraph) -> dict[str, set[int]]:
    byInst: dict[str, set[int]] = {}
    for orn in graph.ornaments:
        if orn.ornamentType == "cadenza_fioritura":
            mIdx = int(orn.barNumber) - 1
            if mIdx >= 0:
                byInst.setdefault(orn.instrumentId, set()).add(mIdx)
    return byInst


def _splitSpanAroundCadenzaBars(
    sAbs: int,
    eAbs: int,
    cadBars: set[int],
    measureDivs: int,
    divGrid: MeasureDivGrid | None = None,
) -> list[tuple[int, int]]:
    if not cadBars or eAbs <= sAbs:
        return [(sAbs, eAbs)] if eAbs > sAbs else []
    sm = _barIndexForDiv(sAbs, measureDivs, divGrid)
    em = max(sm, _barIndexForDiv(max(0, eAbs - 1), measureDivs, divGrid))
    segments: list[tuple[int, int]] = []
    curStart: int | None = None
    for mIdx in range(sm, em + 1):
        mLo = max(sAbs, _barStartForIndex(mIdx, measureDivs, divGrid))
        if mIdx in cadBars:
            if curStart is not None and mLo > curStart:
                segments.append((curStart, mLo))
            curStart = None
        elif curStart is None:
            curStart = mLo
    if curStart is not None and eAbs > curStart:
        segments.append((curStart, eAbs))
    return segments


def closeOpenSpannersForCadenza(
    mEl: ET.Element,
    openOctaveByStaff: dict[int | None, tuple[str, int]] | None,
    activeWedgeRh: list[bool] | None = None,
    activeWedgeLh: list[bool] | None = None,
    cadenzaStaves: set[int] | None = None,
) -> None:
    """Close open wedges and cadenza-staff 8va/8vb spanners cleanly."""
    for stNum, actW in ((1, activeWedgeRh), (2, activeWedgeLh)):
        if actW is not None and actW[0]:
            _appendWedgeDirection(mEl, "stop", staffNum=stNum, hidden=False)
            actW[0] = False
    if openOctaveByStaff:
        targetStaves = (1, 2) if cadenzaStaves is None else tuple(sorted(cadenzaStaves))
        for stNum in targetStaves:
            if stNum in openOctaveByStaff:
                _appendOctaveShiftDirection(mEl, "stop", staffNum=stNum, openOctaveByStaff=openOctaveByStaff)


def _collectRawOctaveSpans(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    divisions: int,
    maxTotal: int,
    minSpanDivs: int,
    buckets: dict | None,
    divGrid: MeasureDivGrid | None = None,
) -> dict[tuple[str, str], list[tuple[int, int]]]:
    tol = max(1, divisions // 6)
    cadByInst = _cadenzaBarsByInst(graph)
    rawByInst: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for osh in graph.octaveShifts:
        if osh.instrumentId not in validInstIds:
            continue
        span = _finiteSpanDivs(osh.startSec, osh.endSec, graph, divisions, maxTotal)
        if span is None:
            continue
        rawS = max(0, min(maxTotal, _snapToBeatOrBarline(span[0], divisions, measureDivs, tol, divGrid=divGrid)))
        rawE = max(0, min(maxTotal, _snapToBeatOrBarline(span[1], divisions, measureDivs, tol, divGrid=divGrid)))
        if span[1] > span[0] and rawE <= rawS:
            rawE = min(maxTotal, max(rawE, span[1]))
        is8va = osh.shiftType == "8va"
        for sAbs, eAbs in _splitSpanAroundCadenzaBars(
            rawS, rawE, cadByInst.get(osh.instrumentId, set()), measureDivs, divGrid=divGrid
        ):
            isExtreme = _spanHasExtreme8vaPeak(buckets, osh.instrumentId, sAbs, eAbs, measureDivs, is8va, divGrid=divGrid)
            if is8va and isExtreme and (eAbs - sAbs) < divisions:
                mIdx = _barIndexForDiv(sAbs, measureDivs, divGrid)
                endM = _barIndexForDiv(max(0, eAbs - 1), measureDivs, divGrid)
                bStart = _barStartForIndex(mIdx, measureDivs, divGrid)
                endStart = _barStartForIndex(endM, measureDivs, divGrid)
                endDivs = (
                    divGrid.measureDivsList[endM]
                    if (divGrid is not None and endM < len(divGrid.measureDivsList))
                    else measureDivs
                )
                candS = bStart + (max(0, sAbs - bStart) // divisions) * divisions
                endRel = max(1, eAbs - endStart)
                candE = min(
                    min(maxTotal, endStart + endDivs),
                    max(candS + divisions, endStart + ((endRel + divisions - 1) // divisions) * divisions),
                )
                if (candE - candS) >= divisions and _spanHasSafeBucketPitches(
                    buckets, osh.instrumentId, candS, candE, measureDivs, True, minNotes=1, divGrid=divGrid
                ):
                    sAbs, eAbs = candS, candE
            effMin = divisions if isExtreme else minSpanDivs
            if (eAbs - sAbs) < effMin:
                continue
            sAbs, eAbs = _trimTrailingNonPeakBars(
                sAbs, eAbs, osh.instrumentId, osh.shiftType, measureDivs, effMin, buckets, divGrid=divGrid
            )
            minNotes = 1 if isExtreme else (3 if maxTotal >= 4 * measureDivs else 1)
            if not _spanHasSafeBucketPitches(
                buckets, osh.instrumentId, sAbs, eAbs, measureDivs, is8va, minNotes=minNotes, divGrid=divGrid
            ):
                continue
            rawByInst.setdefault((osh.instrumentId, osh.shiftType), []).append((sAbs, eAbs))
    return rawByInst


def _buildOctaveShiftMap(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    buckets: dict | None = None,
    divGrid: MeasureDivGrid | None = None,
) -> dict[tuple[str, int], dict[int, list[str]]]:
    """Map 8va/8vb spans cleanly to beat/barline boundaries with 1-beat extreme-ledger (>=95) support."""
    _validatePositiveGrid(divisions, measureDivs, totalMeasures)
    octaveMap: dict[tuple[str, int], dict[int, list[str]]] = {}
    maxTotal = divGrid.totalDivs if divGrid is not None else (totalMeasures * measureDivs)
    minSpanDivs = (2 * divisions) if totalMeasures >= 4 else divisions
    rawByInst = _collectRawOctaveSpans(
        graph, validInstIds, measureDivs, divisions, maxTotal, minSpanDivs, buckets, divGrid=divGrid
    )
    cadByInst = _cadenzaBarsByInst(graph)
    combinedByInst: dict[str, list[tuple[int, int, str]]] = {}
    for (iid, sType), spans in rawByInst.items():
        merged = _mergeSameTypeOctaveSpans(
            spans, iid, sType, divisions, measureDivs, buckets, cadBars=cadByInst.get(iid), divGrid=divGrid
        )
        combinedByInst.setdefault(iid, []).extend(merged)
    for iid, allSpans in combinedByInst.items():
        resolved = _resolveMutuallyExclusiveOctaveSpans(
            allSpans, minSpanDivs, divisions, measureDivs, iid, buckets, divGrid=divGrid
        )
        for sAbs, eAbs, sType in resolved:
            sm, smStart, _, _ = _barInfoForDiv(sAbs, measureDivs, totalMeasures, divGrid)
            em, emStart, _, _ = _barInfoForDiv(max(0, eAbs - 1), measureDivs, totalMeasures, divGrid)
            octaveMap.setdefault((iid, sm), {}).setdefault(sAbs - smStart, []).append(
                "down" if sType == "8va" else "up"
            )
            octaveMap.setdefault((iid, em), {}).setdefault(eAbs - emStart, []).append("stop")
    return octaveMap


def detectOctaveShifts(notes: list, preset: InstrumentationPreset) -> list[OctaveShiftEvent]:
    """Detect sustained extreme-register `8va` (>=86) / `8vb` (<=35) passages on keyboard staves."""
    kbIds = {
        inst.id
        for inst in preset.instruments
        if inst.family == "keyboard" or "piano" in inst.id.lower()
    }
    if not kbIds or not notes:
        return []
    out: list[OctaveShiftEvent] = []
    for iid in sorted(kbIds):
        seq = sorted((n for n in notes if n.instrumentId == iid), key=lambda n: (n.onsetSec, n.midiPitch))
        for shiftType, pred in (("8va", lambda p: p >= 86), ("8vb", lambda p: p <= 35)):
            run: list = []
            for n in (*seq, None):
                if n is not None and pred(int(n.midiPitch)) and (not run or (n.onsetSec - run[-1].offsetSec) <= 0.75):
                    run.append(n)
                    continue
                if (
                    n is not None
                    and run
                    and shiftType == "8va"
                    and int(n.midiPitch) >= 74
                    and (n.onsetSec - run[-1].offsetSec) <= 0.35
                ):
                    continue
                qualifies = len(run) >= 3 and (run[-1].offsetSec - run[0].onsetSec) >= 0.40
                if (not qualifies) and shiftType == "8va" and run:
                    peakPitch = max(int(x.midiPitch) for x in run)
                    qualifies = (peakPitch >= _EXTREME_8VA_TRIGGER_MIDI and len(run) >= 2) or (
                        peakPitch >= _SUPER_EXTREME_8VA_MIDI
                    )
                if qualifies:
                    out.append(
                        OctaveShiftEvent(
                            instrumentId=iid,
                            shiftType=shiftType,
                            startSec=round(run[0].onsetSec, 4),
                            endSec=round(run[-1].offsetSec, 4),
                        )
                    )
                run = [n] if (n is not None and pred(int(n.midiPitch))) else []
    return out


def _measureNumForTime(
    tSec: float,
    barBounds: list[tuple[int, float, float]] | None,
    beatTimesSec: list[float],
    tempoBpm: float,
    stepBeats: float,
) -> int:
    if barBounds:
        for mNum, bStart, bEnd in barBounds:
            if tSec < bEnd - 1e-4:
                return int(mNum)
        return int(barBounds[-1][0])
    spb = 60.0 / max(_MIN_TEMPO_BPM, float(tempoBpm))
    beatPos = mapTimeToFractionalBeat(tSec, beatTimesSec, tempoBpm) if len(beatTimesSec) >= 2 else max(0.0, tSec / spb)
    return max(1, int(beatPos // max(0.25, stepBeats)) + 1)


def _measureClusterDecayDb(
    mono: np.ndarray,
    sampleRate: int,
    onsetSec: float,
    ioiSec: float | None,
) -> float | None:
    """Scale-invariant peak-to-tail RMS decay (dB) over 120-320 ms after acoustic attack peak."""
    if sampleRate <= 0 or mono.size < 1024:
        return None
    tailEndOffset = min(0.32, max(0.18, (ioiSec - 0.05) if ioiSec is not None else 0.30))
    sLo = max(0, int(round((onsetSec - 0.03) * sampleRate)))
    sHi = min(mono.size, int(round((onsetSec + 0.14 + tailEndOffset) * sampleRate)))
    frameLen = max(64, int(round(0.020 * sampleRate)))
    hopLen = max(32, frameLen // 2)
    seg = mono[sLo:sHi]
    if seg.size < frameLen + hopLen * 4:
        return None
    nFrames = 1 + (seg.size - frameLen) // hopLen
    sq = seg.astype(np.float64, copy=False) ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(nFrames, dtype=np.int64) * hopLen
    rms = np.sqrt(np.maximum((csum[starts + frameLen] - csum[starts]) / float(frameLen), 1e-14))
    fps = float(sampleRate) / float(hopLen)
    pkLim = min(nFrames, max(1, int(round(0.17 * fps))))
    fPk = int(np.argmax(rms[:pkLim]))
    fA1 = min(nFrames, fPk + max(2, int(round(0.05 * fps))))
    fT0 = min(nFrames - 1, fPk + max(2, int(round(0.12 * fps))))
    fT1 = min(nFrames, fPk + max(fT0 - fPk + 1, int(round(tailEndOffset * fps))))
    if fT1 <= fT0:
        return None
    atkRms = float(np.max(rms[fPk:fA1]))
    tailRms = float(np.median(rms[fT0:fT1]))
    return 20.0 * math.log10(max(atkRms, 1e-7) / max(tailRms, 1e-7))


def detectPizzArcoExpressions(
    notes: list,
    preset: InstrumentationPreset,
    *,
    tempoBpm: float = 100.0,
    timeSigNum: int = 4,
    timeSigDen: int = 4,
    beatTimesSec: list[float] | None = None,
    barBounds: list[tuple[int, float, float]] | None = None,
    audio: np.ndarray | None = None,
    sampleRate: int = 44100,
) -> list[ExpressionEvent]:
    """Calibration-free heuristic `pizz.` / `arco` detector using note envelopes and optional solo-string decay."""
    bowedIds = sorted(
        inst.id
        for inst in preset.instruments
        if inst.family == "strings" and int(inst.midiProgram) in _BOWED_STRING_GM_PROGRAMS
    )
    if not bowedIds or not notes:
        return []
    bts = list(beatTimesSec or ())
    fallbackSpb = 60.0 / max(_MIN_TEMPO_BPM, float(tempoBpm))
    stepBeats = resolveBeatStepForMeter(timeSigNum, timeSigDen, bts, fallbackSpb, None)
    soloMono = (
        toMonoFiniteFloat32(audio)
        if (audio is not None and len(preset.instruments) == 1 and sampleRate > 0)
        else None
    )
    out: list[ExpressionEvent] = []

    for iid in bowedIds:
        seq = sorted((n for n in notes if n.instrumentId == iid), key=lambda n: (n.onsetSec, n.midiPitch))
        if len(seq) < 2:
            continue
        clusters = clusterNotesByOnset(seq, windowSec=0.042, onsetKey=lambda n: float(n.onsetSec))
        onsets = [min(float(n.onsetSec) for n in cl) for cl in clusters]
        perBar: dict[int, list[tuple[bool, bool, int]]] = {}
        pluckedFlags: list[bool] = []
        clusterBars: list[int] = []
        for idx, cl in enumerate(clusters):
            cOn = onsets[idx]
            cDur = max(
                float(n.rawDurationSec) if n.rawDurationSec is not None else max(0.0, float(n.offsetSec) - float(n.onsetSec))
                for n in cl
            )
            spb = localSpbAt(cOn, bts, fallbackSpb)
            ioi = (onsets[idx + 1] - cOn) if (idx + 1 < len(onsets)) else None
            decayDb = (
                _measureClusterDecayDb(soloMono, sampleRate, cOn, ioi)
                if (soloMono is not None and (ioi is None or ioi >= max(0.35, 0.65 * spb)))
                else None
            )
            isAcousticPluck = decayDb is not None and decayDb >= 7.5
            if ioi is not None:
                isShortPluck = cDur <= min(0.22, 0.44 * spb) and ioi >= max(0.18, 0.42 * spb) and (cDur / ioi) <= 0.45
                isPlucked = isShortPluck or isAcousticPluck
                if isAcousticPluck:
                    isBowed = False
                elif soloMono is not None and (not isShortPluck) and ioi < max(0.32, 0.58 * spb):
                    isBowed = True
                else:
                    isBowed = cDur >= max(0.30, 0.68 * spb) or (ioi > 1e-4 and (cDur / ioi) >= 0.72)
            else:
                isShortPluck = cDur <= min(0.18, 0.36 * spb) and (len(cl) >= 2 or (bool(pluckedFlags) and pluckedFlags[-1]))
                isPlucked = isShortPluck or isAcousticPluck
                isBowed = (not isAcousticPluck) and cDur >= max(0.30, 0.68 * spb)
            mNum = _measureNumForTime(cOn, barBounds, bts, tempoBpm, stepBeats)
            pluckedFlags.append(isPlucked)
            clusterBars.append(mNum)
            perBar.setdefault(mNum, []).append((isPlucked, isBowed, len(cl)))

        consecRunByBar: dict[int, int] = {}
        runLen = 0
        runBars: list[int] = []
        prevPluckOn: float | None = None
        for idx, (flag, mNum) in enumerate(zip(pluckedFlags, clusterBars)):
            cOn = onsets[idx]
            spb = localSpbAt(cOn, bts, fallbackSpb)
            contiguous = prevPluckOn is None or (cOn - prevPluckOn) <= 2.5 * spb
            if flag and contiguous:
                runLen += 1
                runBars.append(mNum)
                prevPluckOn = cOn
            else:
                for rb in runBars:
                    consecRunByBar[rb] = max(consecRunByBar.get(rb, 0), runLen)
                if flag:
                    runLen = 1
                    runBars = [mNum]
                    prevPluckOn = cOn
                else:
                    runLen = 0
                    runBars = []
                    prevPluckOn = None
        for rb in runBars:
            consecRunByBar[rb] = max(consecRunByBar.get(rb, 0), runLen)

        inPizz = False
        for mNum in sorted(perBar):
            rows = perBar[mNum]
            nTotal = len(rows)
            nPlucked = sum(1 for p, _, _ in rows if p)
            nPluckedChords = sum(1 for p, _, sz in rows if p and sz >= 2)
            hasBowed = any(b for _, b, _ in rows)
            if not inPizz:
                qualifies = (
                    not hasBowed
                    and nTotal > 0
                    and (float(nPlucked) / float(nTotal)) >= 0.70
                    and (nPluckedChords >= 2 or consecRunByBar.get(mNum, 0) >= 3)
                )
                if qualifies:
                    out.append(ExpressionEvent(instrumentId=iid, measureNumber=mNum, text="pizz."))
                    inPizz = True
            elif hasBowed:
                out.append(ExpressionEvent(instrumentId=iid, measureNumber=mNum, text="arco"))
                inPizz = False
    return out
