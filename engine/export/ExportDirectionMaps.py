from __future__ import annotations

import math

from engine.export.OctaveShiftPlanner import (  # noqa: F401
    _collectRawOctaveSpans,
    _mergeSameTypeOctaveSpans,
    _resolveMutuallyExclusiveOctaveSpans,
    _spanHasSafeBucketPitches,
    planOctaveShiftMap,
)
from engine.export.WedgeDirectionPlanner import (  # noqa: F401
    _selectNonOverlappingWedges,
    planWedgeMaps,
)
from engine.Schema import CandidateNoteGraph, InstrumentationPreset
from engine.structure.BarGridSSOT import beatsPerBarForMeter, resolveBeatStepForMeter
from engine.structure.BeatTracker import mapTimeToFractionalBeat

_DOWNBEAT_ANTICIPATION_BEATS: float = 0.045
_MIN_TEMPO_BPM: float = 20.0
_BAROQUE_DNA_KEYS: tuple[str, ...] = ("bach", "baroque", "handel", "scarlatti", "vivaldi")
_ROMANTIC_DNA_KEYS: tuple[str, ...] = ("chopin", "liszt", "mahler", "romantic", "romantic_lyric", "romantic_virtuoso", "late_romantic")


def _resolvePedalStyleWeights(softDnaSummary: object | None) -> tuple[float, float]:
    if softDnaSummary is None:
        return 0.0, 0.0
    alphaBar = float(getattr(softDnaSummary, "alphaBar", 0.0) or 0.0)
    if alphaBar < 0.15:
        return 0.0, 0.0
    aff = getattr(softDnaSummary, "styleAffinities", None) or {}
    gEff = min(1.0, alphaBar)
    bW = gEff * min(1.0, sum(float(aff.get(k, 0.0)) for k in _BAROQUE_DNA_KEYS))
    rW = gEff * min(1.0, sum(float(aff.get(k, 0.0)) for k in _ROMANTIC_DNA_KEYS))
    return bW, rW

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
    if isinstance(divisions, bool) or int(divisions) <= 0:
        raise ValueError(f"divisions must be positive, got {divisions!r}")
    if isinstance(measureDivs, bool) or int(measureDivs) <= 0:
        raise ValueError(f"measureDivs must be positive, got {measureDivs!r}")
    if isinstance(totalMeasures, bool) or int(totalMeasures) <= 0:
        raise ValueError(f"totalMeasures must be positive, got {totalMeasures!r}")


def _finiteSpanDivs(
    startSec: float, endSec: float, graph: CandidateNoteGraph, divisions: int, maxTotal: int
) -> tuple[int, int] | None:
    if not (math.isfinite(startSec) and math.isfinite(endSec)) or endSec <= startSec:
        return None
    rawS = _timeToAbsDiv(startSec, graph, divisions)
    rawE = _timeToAbsDiv(endSec, graph, divisions)
    if rawS >= maxTotal or rawE <= 0:
        return None
    return max(0, rawS), min(maxTotal, rawE)


def _timeToAbsDiv(timeSec: float, graph: CandidateNoteGraph, divisions: int) -> int:
    _validatePositiveGrid(divisions)
    tSec = float(timeSec)
    if not math.isfinite(tSec):
        raise ValueError(f"timeSec must be finite, got {timeSec!r}")
    spb = 60.0 / max(_MIN_TEMPO_BPM, float(graph.tempoBpm))
    if len(graph.beatTimesSec) >= 2:
        b = mapTimeToFractionalBeat(tSec, graph.beatTimesSec, graph.tempoBpm)
        meterBpb = beatsPerBarForMeter(graph.timeSigNum, graph.timeSigDen)
        beatStep = max(0.25, resolveBeatStepForMeter(graph.timeSigNum, graph.timeSigDen, graph.beatTimesSec, spb, None, downbeatBeatIndices=graph.downbeatBeatIndices or None))
        b = b * (meterBpb / beatStep)
    else:
        leadIn = max(0.0, float(getattr(graph, "leadInSec", 0.0) or 0.0))
        b = (tSec - leadIn) / spb
    ceilB = math.ceil(b)
    if 0.0 < (ceilB - b) <= _DOWNBEAT_ANTICIPATION_BEATS:
        b = float(ceilB)
    return max(0, int(round(b * divisions)))


def _snapToBeatOrBarline(posDiv: int, divisions: int, measureDivs: int, tol: int = 4) -> int:
    """Snap a division offset to the nearest barline or measure-relative beat boundary within `tol` divs."""
    _validatePositiveGrid(divisions, measureDivs)
    if posDiv <= 0:
        return 0
    barRem = posDiv % measureDivs
    if barRem <= tol:
        return posDiv - barRem
    if measureDivs - barRem <= tol:
        return posDiv + (measureDivs - barRem)
    beatRem = barRem % divisions
    if beatRem <= tol:
        return posDiv - beatRem
    upDelta = divisions - beatRem
    if upDelta <= tol and (barRem + upDelta) <= measureDivs:
        return posDiv + upDelta
    return posDiv


def _buildWedgeMaps(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    editorialUrtext: bool = False,
    buckets: dict | None = None,
    transientDynMap: dict[tuple[str, int], dict[int, str]] | None = None,
    hiddenDynByMeasure: dict[int, dict[int, str]] | None = None,
    hiddenDynByInstMeasure: dict[tuple[str, int], dict[int, str]] | None = None,
    cadenzaBars: set[int] | None = None,
    exprWordsMap: dict[tuple[str, int], list[str]] | None = None,
) -> tuple[dict[tuple[str, int], dict[int, tuple[str, bool]]], dict[tuple[str, int], dict[int, bool]]]:
    _validatePositiveGrid(divisions, measureDivs, totalMeasures)
    return planWedgeMaps(
        graph, validInstIds, measureDivs, totalMeasures, divisions, _finiteSpanDivs,
        editorialUrtext=editorialUrtext, buckets=buckets, transientDynMap=transientDynMap,
        hiddenDynByMeasure=hiddenDynByMeasure, hiddenDynByInstMeasure=hiddenDynByInstMeasure,
        cadenzaBars=cadenzaBars, exprWordsMap=exprWordsMap,
    )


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


def _measureNoteOnsets(buckets: dict, mIdx: int, staffIds: tuple[str, ...]) -> list[int]:
    pts = {
        int(e[0])
        for sid in staffIds
        for v in (1, 2, 3, 4)
        for e in buckets.get((sid, v, mIdx), ())
        if not e[3]
    }
    return sorted(pts)


def _snapUnaEofTick(
    buckets: dict | None, measureDivs: int, totalMeasures: int, divisions: int, staffIds: tuple[str, ...],
) -> tuple[int, int]:
    lastM = totalMeasures - 1
    if buckets is not None:
        onsets = _measureNoteOnsets(buckets, lastM, staffIds)
        if not onsets:
            onsets = _measureNoteOnsets(buckets, lastM, tuple(sorted({str(k[0]) for k in buckets})))
        if onsets:
            return lastM, min(measureDivs - 1, onsets[-1])
    return lastM, max(0, measureDivs - max(1, divisions))


def _snapUnaTickToOnset(
    absDiv: int,
    buckets: dict | None,
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    staffIds: tuple[str, ...],
) -> tuple[int, int]:
    maxTotal = totalMeasures * measureDivs
    clamped = max(0, min(maxTotal, int(absDiv)))
    if clamped >= maxTotal:
        return _snapUnaEofTick(buckets, measureDivs, totalMeasures, divisions, staffIds)
    mIdx = min(totalMeasures - 1, clamped // measureDivs)
    rel = clamped - mIdx * measureDivs
    if rel >= measureDivs - max(1, divisions // 2) and (mIdx + 1) < totalMeasures:
        return mIdx + 1, 0
    if buckets is None:
        return mIdx, rel
    onsets = _measureNoteOnsets(buckets, mIdx, staffIds)
    if not onsets:
        allIds = tuple(sorted({str(k[0]) for k in buckets}))
        onsets = _measureNoteOnsets(buckets, mIdx, allIds)
    if onsets:
        nearest = min(onsets, key=lambda p: (abs(p - rel), p))
        if abs(nearest - rel) <= divisions:
            return mIdx, nearest
    return mIdx, (rel // max(1, divisions)) * max(1, divisions)


def _dedupUnaCordaSpans(
    unaSpans: list[tuple[int, int]],
    measureDivs: int,
    totalMeasures: int,
    buckets: dict | None = None,
    minDurDivs: int = 48,
    minGapDivs: int = 48,
    divisions: int = 24,
    staffIds: tuple[str, ...] | None = None,
) -> dict[int, dict[int, list[str]]]:
    """Deduplicate CC67 `una corda`/`tre corde` spans, snap to note onsets & promote near-barline edges."""
    _validatePositiveGrid(divisions, measureDivs, totalMeasures)
    unaMap: dict[int, dict[int, list[str]]] = {}
    if not unaSpans:
        return unaMap
    merged: list[tuple[int, int]] = []
    for sQ, eQ in sorted(unaSpans):
        if merged and sQ <= merged[-1][1] + minGapDivs:
            merged[-1] = (merged[-1][0], max(merged[-1][1], eQ))
        else:
            merged.append((sQ, eQ))
    effMinDur = minDurDivs if totalMeasures >= 4 else min(minDurDivs, measureDivs // 2)
    effStaffIds = staffIds if staffIds is not None else _resolvePedaledStaffIds(buckets)
    for sQ, eQ in merged:
        if (eQ - sQ) < effMinDur:
            continue
        sm, sd = _snapUnaTickToOnset(sQ, buckets, measureDivs, totalMeasures, divisions, effStaffIds)
        em, ed = _snapUnaTickToOnset(eQ, buckets, measureDivs, totalMeasures, divisions, effStaffIds)
        if ed == measureDivs and em + 1 < totalMeasures:
            em, ed = em + 1, 0
        if (em, ed) <= (sm, sd):
            continue
        unaMap.setdefault(sm, {}).setdefault(sd, []).append("una corda")
        unaMap.setdefault(em, {}).setdefault(ed, []).append("tre corde")
    return unaMap


def _chainSustainPedalEvents(
    dedup: list[tuple[int, int]],
    pedalMap: dict[int, dict[int, list[str]]],
    measureDivs: int,
    totalMeasures: int,
    minPedalDurDivs: int = 6,
    chainGapDivs: int = 12,
) -> None:
    _validatePositiveGrid(1, measureDivs, totalMeasures)
    if not dedup:
        return
    pedalOpen, prevEnd = False, -999
    for sQ, eQ in dedup:
        sQ = max(sQ, prevEnd)
        if eQ < sQ + minPedalDurDivs:
            continue
        sm = min(totalMeasures - 1, sQ // measureDivs)
        sd = sQ - sm * measureDivs
        if pedalOpen and (sQ - prevEnd) <= chainGapDivs:
            pedalMap.setdefault(sm, {}).setdefault(sd, []).append("change")
        else:
            if pedalOpen:
                pm = min(totalMeasures - 1, max(0, prevEnd - 1) // measureDivs)
                pedalMap.setdefault(pm, {}).setdefault(prevEnd - pm * measureDivs, []).append("stop")
            pedalMap.setdefault(sm, {}).setdefault(sd, []).append("start")
            pedalOpen = True
        prevEnd = eQ
    if pedalOpen:
        pm = min(totalMeasures - 1, max(0, prevEnd - 1) // measureDivs)
        pedalMap.setdefault(pm, {}).setdefault(prevEnd - pm * measureDivs, []).append("stop")


def _pedaledMeasureBoundaries(
    buckets: dict,
    mIdx: int,
    measureDivs: int,
    staffIds: tuple[str, ...],
) -> tuple[list[int], bool]:
    evts = [
        e
        for sid in staffIds
        for v in (1, 2, 3, 4)
        for e in buckets.get((sid, v, mIdx), ())
    ]
    if not evts:
        return [0, measureDivs], True
    pts = {0, measureDivs}
    for e in evts:
        pts.add(max(0, min(measureDivs, int(e[0]))))
        pts.add(max(0, min(measureDivs, int(e[1]))))
    return sorted(pts), False


def _snapSinglePedalDiv(
    absDiv: int,
    buckets: dict,
    measureDivs: int,
    totalMeasures: int,
    isStart: bool,
    staffIds: tuple[str, ...],
) -> int:
    maxTotal = totalMeasures * measureDivs
    if absDiv <= 0:
        return 0
    if absDiv >= maxTotal:
        return maxTotal
    mIdx = min(totalMeasures - 1, absDiv // measureDivs)
    rel = absDiv - mIdx * measureDivs
    pts, isEmpty = _pedaledMeasureBoundaries(buckets, mIdx, measureDivs, staffIds)
    if isEmpty:
        if isStart:
            return (mIdx + 1) * measureDivs if (rel >= measureDivs // 2 and mIdx + 1 < totalMeasures) else (mIdx * measureDivs)
        return (mIdx + 1) * measureDivs if rel > 0 else (mIdx * measureDivs)
    nearest = min(pts, key=lambda p: (abs(p - rel), p))
    return mIdx * measureDivs + nearest


def _snapSustainSpansToBuckets(
    sustainSpans: list[tuple[int, int]],
    buckets: dict | None,
    measureDivs: int,
    totalMeasures: int,
    minDur: int,
    staffIds: tuple[str, ...],
) -> list[tuple[int, int]]:
    if buckets is None or not sustainSpans:
        return sustainSpans
    snapped: list[tuple[int, int]] = []
    for sQ, eQ in sustainSpans:
        ns = _snapSinglePedalDiv(sQ, buckets, measureDivs, totalMeasures, isStart=True, staffIds=staffIds)
        ne = _snapSinglePedalDiv(eQ, buckets, measureDivs, totalMeasures, isStart=False, staffIds=staffIds)
        if ne >= ns + minDur:
            snapped.append((ns, ne))
    return snapped


def _dedupSustainSpans(sustainSpans: list[tuple[int, int]], minDur: int) -> list[tuple[int, int]]:
    dedup: list[tuple[int, int]] = []
    for sQ, eQ in sorted(sustainSpans, key=lambda x: (x[0], x[1])):
        if eQ < sQ + minDur:
            continue
        if dedup and sQ < dedup[-1][1] and (sQ - dedup[-1][0]) < minDur:
            dedup[-1] = (dedup[-1][0], max(dedup[-1][1], eQ))
        else:
            dedup.append((sQ, eQ))
    return dedup


def _dropIsolatedShortPedals(
    dedup: list[tuple[int, int]], divisions: int, chainGap: int
) -> list[tuple[int, int]]:
    isoMinDur = int(round(divisions * 7 / 6))
    return [
        sp
        for i, sp in enumerate(dedup)
        if not (
            (sp[1] - sp[0]) < isoMinDur
            and (i == 0 or (sp[0] - dedup[i - 1][1]) > chainGap)
            and (i + 1 == len(dedup) or (dedup[i + 1][0] - sp[1]) > chainGap)
        )
    ]


def _resolvePedalDurations(
    graph: CandidateNoteGraph, divisions: int, editorialUrtext: bool,
) -> tuple[int, int, int]:
    qStep = max(1, divisions // 4)
    minDur = divisions if editorialUrtext else qStep
    chainGap = int(round(divisions * 5 / 4)) if editorialUrtext else max(1, divisions // 2)
    baroqueW, romanticW = _resolvePedalStyleWeights(getattr(graph, "softDnaSummary", None))
    if baroqueW > 0.0:
        chainGap = max(0, int(round(chainGap * (1.0 - 0.85 * baroqueW))))
        minDur = max(minDur, int(round(minDur + 0.5 * divisions * baroqueW)))
    elif romanticW > 0.0 and not editorialUrtext:
        chainGap = int(round(chainGap * (1.0 + 0.25 * romanticW)))
    return qStep, minDur, chainGap


def _buildPedalMaps(
    graph: CandidateNoteGraph,
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    editorialUrtext: bool = False,
    buckets: dict | None = None,
    preset: InstrumentationPreset | None = None,
) -> tuple[dict[int, dict[int, list[str]]], dict[int, dict[int, list[str]]]]:
    _validatePositiveGrid(divisions, measureDivs, totalMeasures)
    pedalMap: dict[int, dict[int, list[str]]] = {}
    maxTotal = totalMeasures * measureDivs
    qStep, minDur, chainGap = _resolvePedalDurations(graph, divisions, editorialUrtext)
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
            barOver = eQ % measureDivs
            if 0 < barOver <= qStep and (eQ - barOver) >= sQ + minDur:
                eQ -= barOver
            sustainSpans.append((sQ, eQ))
        elif ped.pedalType == "una_corda":
            unaSpans.append((sQ, eQ))

    staffIds = _resolvePedaledStaffIds(buckets, preset)
    dedup = _dedupSustainSpans(sustainSpans, minDur)
    if buckets is not None and dedup:
        dedup = _dedupSustainSpans(
            _snapSustainSpansToBuckets(dedup, buckets, measureDivs, totalMeasures, minDur, staffIds), minDur
        )
    if editorialUrtext and dedup:
        dedup = _dropIsolatedShortPedals(dedup, divisions, max(1, divisions // 2))
    _chainSustainPedalEvents(dedup, pedalMap, measureDivs, totalMeasures, minPedalDurDivs=minDur, chainGapDivs=chainGap)
    unaMap = _dedupUnaCordaSpans(
        unaSpans, measureDivs, totalMeasures, buckets=buckets,
        minDurDivs=2 * divisions, minGapDivs=2 * divisions, divisions=divisions, staffIds=staffIds,
    )
    return pedalMap, unaMap


def _buildExpressionMap(
    graph: CandidateNoteGraph,
    totalMeasures: int,
    validInstIds: set[str] | None = None,
) -> dict[tuple[str, int], list[str]]:
    """Map expressions across 3 orthogonal lanes (playing-technique, dynamic-text, character)."""
    _validatePositiveGrid(1, 1, totalMeasures)
    exprMap: dict[tuple[str, int], list[str]] = {}
    lastCharBarByInst: dict[tuple[str, str], int] = {}
    usedCharBarByInst: dict[str, set[int]] = {}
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
        usedInst = usedCharBarByInst.setdefault(iid, set())
        prevBar = lastCharBarByInst.get((iid, key))
        if mIdx in usedInst or (prevBar is not None and (mIdx - prevBar) < 8):
            continue
        exprMap.setdefault((iid, mIdx), []).append(txt)
        lastCharBarByInst[(iid, key)] = mIdx
        usedInst.add(mIdx)
    return exprMap


def _buildTransientDynMap(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
) -> dict[tuple[str, int], dict[int, str]]:
    _validatePositiveGrid(divisions, measureDivs, totalMeasures)
    out: dict[tuple[str, int], dict[int, str]] = {}
    maxTotal = totalMeasures * measureDivs
    for ev in graph.transientDynamics:
        if ev.instrumentId not in validInstIds or not math.isfinite(float(ev.onsetSec)):
            continue
        absDiv = _snapToBeatOrBarline(_timeToAbsDiv(ev.onsetSec, graph, divisions), divisions, measureDivs)
        if absDiv >= maxTotal:
            continue
        mIdx = absDiv // measureDivs
        out.setdefault((ev.instrumentId, mIdx), {})[absDiv - mIdx * measureDivs] = ev.mark
    return out


def _buildOctaveShiftMap(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    buckets: dict | None = None,
) -> dict[tuple[str, int], dict[int, list[str]]]:
    """Map 8va/8vb spans cleanly to beat/barline boundaries with mutual exclusion & safe pitch floor."""
    _validatePositiveGrid(divisions, measureDivs, totalMeasures)
    return planOctaveShiftMap(
        graph, validInstIds, measureDivs, totalMeasures, divisions, buckets, _finiteSpanDivs, _snapToBeatOrBarline
    )
