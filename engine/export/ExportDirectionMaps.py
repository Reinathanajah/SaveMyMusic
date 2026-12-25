from __future__ import annotations

import math

from engine.Schema import CandidateNoteGraph
from engine.structure.BarGridSSOT import beatsPerBarForMeter, resolveBeatStepForMeter
from engine.structure.BeatTracker import mapTimeToFractionalBeat

# Early-downbeat anticipation tolerance shared with GridViterbiDP / RhythmQuantizer / GlobalController
_DOWNBEAT_ANTICIPATION_BEATS: float = 0.045
_MIN_TEMPO_BPM: float = 20.0

# Playing-technique directives must never be throttled by character-expression 8-bar cooldowns
_PLAYING_TECHNIQUES: frozenset[str] = frozenset({
    "pizz.", "pizz", "arco", "con sord.", "con sord", "senza sord.", "senza sord",
    "con sordino", "senza sordino", "sul pont.", "sul pont", "sul tasto", "col legno",
    "div.", "divisi", "unis.", "a 2", "solo", "tutti", "open", "stopped", "mute", "harm.", "trem.",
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
        beatStep = max(0.25, resolveBeatStepForMeter(graph.timeSigNum, graph.timeSigDen, graph.beatTimesSec, spb, None))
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


def _selectNonOverlappingWedges(
    spans: list[tuple[int, int, str, bool]], measureDivs: int, minSpan: int
) -> list[tuple[int, int, str, bool]]:
    spans.sort(key=lambda x: (1 if x[3] else 0, x[0], -(x[1] - x[0])))
    accepted: list[tuple[int, int, str, bool]] = []
    for sAbs, eAbs, wType, isHid in spans:
        if not any(not (eAbs <= aS or sAbs >= aE) for aS, aE, _, _ in accepted):
            accepted.append((sAbs, eAbs, wType, isHid))
    ordered = sorted(accepted, key=lambda x: x[0])
    out: list[tuple[int, int, str, bool]] = []
    for idx, (sAbs, eAbs, wType, isHid) in enumerate(ordered):
        hasMidCollide = idx + 1 < len(ordered) and eAbs == ordered[idx + 1][0] and eAbs % measureDivs != 0
        if hasMidCollide and (eAbs - 1 - sAbs) >= minSpan:
            eAbs -= 1
        out.append((sAbs, eAbs, wType, isHid))
    return out


def _buildWedgeMaps(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    editorialUrtext: bool = False,
) -> tuple[dict[tuple[str, int], dict[int, tuple[str, bool]]], dict[tuple[str, int], dict[int, bool]]]:
    _validatePositiveGrid(divisions, measureDivs, totalMeasures)
    startsMap: dict[tuple[str, int], dict[int, tuple[str, bool]]] = {}
    stopsMap: dict[tuple[str, int], dict[int, bool]] = {}
    maxTotal = totalMeasures * measureDivs
    minSpan = max(1, divisions // 4)
    byInst: dict[str, list[tuple[int, int, str, bool]]] = {}
    for hp in graph.hairpins:
        if hp.instrumentId not in validInstIds or (editorialUrtext and hp.hidden):
            continue
        span = _finiteSpanDivs(hp.startSec, hp.endSec, graph, divisions, maxTotal)
        if span is None or (span[1] - span[0]) < minSpan:
            continue
        byInst.setdefault(hp.instrumentId, []).append((span[0], span[1], hp.wedgeType, bool(hp.hidden)))

    for iid, spans in byInst.items():
        for sAbs, eAbs, wType, isHid in _selectNonOverlappingWedges(spans, measureDivs, minSpan):
            sm = min(totalMeasures - 1, sAbs // measureDivs)
            em = min(totalMeasures - 1, max(0, eAbs - 1) // measureDivs)
            startsMap.setdefault((iid, sm), {})[sAbs - sm * measureDivs] = (wType, isHid)
            stopsMap.setdefault((iid, em), {})[eAbs - em * measureDivs] = isHid
    return startsMap, stopsMap


def _isLhMeasureEmpty(buckets: dict | None, mIdx: int) -> bool:
    if buckets is None:
        return False
    return not buckets.get(("piano_lh", 1, mIdx)) and not buckets.get(("piano_lh", 2, mIdx))


def _dedupUnaCordaSpans(
    unaSpans: list[tuple[int, int]],
    measureDivs: int,
    totalMeasures: int,
    buckets: dict | None = None,
    minDurDivs: int = 48,
    minGapDivs: int = 48,
) -> dict[int, dict[int, list[str]]]:
    """FIX-03b: Deduplicate CC67 `una corda`/`tre corde` spans & push empty-bar `@measureDivs` release to next `@0`."""
    _validatePositiveGrid(1, measureDivs, totalMeasures)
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
    for sQ, eQ in merged:
        if (eQ - sQ) < effMinDur:
            continue
        sm = min(totalMeasures - 1, sQ // measureDivs)
        sd = sQ - sm * measureDivs
        em = min(totalMeasures - 1, max(0, eQ - 1) // measureDivs)
        ed = eQ - em * measureDivs
        if ed == measureDivs and em + 1 < totalMeasures and _isLhMeasureEmpty(buckets, em):
            em, ed = em + 1, 0
        unaMap.setdefault(sm, {}).setdefault(sd, []).append("una corda")
        if not (em == sm and ed == sd):
            unaMap.setdefault(em, {}).setdefault(ed, []).append("tre corde")
    return unaMap


def _chainSustainPedalEvents(
    dedup: list[tuple[int, int]],
    pedalMap: dict[int, dict[int, list[str]]],
    measureDivs: int,
    totalMeasures: int,
    minPedalDurDivs: int = 12,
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


def _dedupSustainSpans(sustainSpans: list[tuple[int, int]], minDur: int) -> list[tuple[int, int]]:
    dedup: list[tuple[int, int]] = []
    for sQ, eQ in sorted(sustainSpans, key=lambda x: (x[0], x[1])):
        if eQ < sQ + minDur:
            continue
        # Only coalesce overlapping chatter starts; never merge consecutive harmonic re-pedals (sQ >= prevEnd)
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


def _buildPedalMaps(
    graph: CandidateNoteGraph,
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    editorialUrtext: bool = False,
    buckets: dict | None = None,
) -> tuple[dict[int, dict[int, list[str]]], dict[int, dict[int, list[str]]]]:
    _validatePositiveGrid(divisions, measureDivs, totalMeasures)
    pedalMap: dict[int, dict[int, list[str]]] = {}
    maxTotal = totalMeasures * measureDivs
    qStep = max(1, divisions // 4)
    minDur = divisions
    chainGap = divisions if editorialUrtext else max(1, divisions // 2)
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
            if 0 < barOver <= qStep and (eQ - barOver) >= sQ + divisions:
                eQ -= barOver
            sustainSpans.append((sQ, eQ))
        elif ped.pedalType == "una_corda":
            unaSpans.append((sQ, eQ))

    dedup = _dedupSustainSpans(sustainSpans, minDur)
    if editorialUrtext and dedup:
        dedup = _dropIsolatedShortPedals(dedup, divisions, chainGap)
    _chainSustainPedalEvents(dedup, pedalMap, measureDivs, totalMeasures, minPedalDurDivs=minDur, chainGapDivs=chainGap)
    unaMap = _dedupUnaCordaSpans(
        unaSpans, measureDivs, totalMeasures, buckets=buckets, minDurDivs=2 * divisions, minGapDivs=2 * divisions
    )
    return pedalMap, unaMap


def _buildExpressionMap(
    graph: CandidateNoteGraph,
    totalMeasures: int,
    validInstIds: set[str] | None = None,
) -> dict[tuple[str, int], list[str]]:
    _validatePositiveGrid(1, 1, totalMeasures)
    exprMap: dict[tuple[str, int], list[str]] = {}
    lastBarByInst: dict[tuple[str, str], int] = {}
    usedMByInst: dict[str, set[int]] = {}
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
        if key in _PLAYING_TECHNIQUES:
            existing = exprMap.setdefault((iid, mIdx), [])
            if not any(t.lower() == key for t in existing):
                existing.append(txt)
            continue
        usedInst = usedMByInst.setdefault(iid, set())
        prevBar = lastBarByInst.get((iid, key))
        if mIdx in usedInst or (prevBar is not None and (mIdx - prevBar) < 8):
            continue
        exprMap.setdefault((iid, mIdx), []).append(txt)
        lastBarByInst[(iid, key)] = mIdx
        usedInst.add(mIdx)
    return exprMap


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
) -> bool:
    if buckets is None:
        return True
    sm = sAbs // measureDivs
    em = max(sm, (eAbs - 1) // measureDivs)
    noteCount = 0
    for mIdx in range(sm, em + 1):
        base = mIdx * measureDivs
        for v in (1, 2):
            for ev in buckets.get((instId, v, mIdx), ()):
                evStart = base + ev[0]
                evEnd = base + (ev[1] if ev[1] > ev[0] else (ev[0] + max(1, ev[1])))
                if evEnd > sAbs and evStart < eAbs:
                    noteCount += 1
                    if is8va and ev[2] < minSafeHigh:
                        return False
                    if (not is8va) and ev[2] > maxSafeLow:
                        return False
    return (noteCount > 0) if requireNotes else True


def _mergeSameTypeOctaveSpans(
    spans: list[tuple[int, int]],
    iid: str,
    sType: str,
    divisions: int,
    measureDivs: int,
    buckets: dict | None,
) -> list[tuple[int, int, str]]:
    merged: list[tuple[int, int]] = []
    for sAbs, eAbs in sorted(spans):
        if (
            merged
            and (sAbs - merged[-1][1]) <= divisions
            and _spanHasSafeBucketPitches(
                buckets, iid, merged[-1][1], sAbs, measureDivs, sType == "8va", requireNotes=False
            )
        ):
            merged[-1] = (merged[-1][0], max(merged[-1][1], eAbs))
        else:
            merged.append((sAbs, eAbs))
    return [(s, e, sType) for s, e in merged]


def _resolveMutuallyExclusiveOctaveSpans(
    spans: list[tuple[int, int, str]],
    minSpanDivs: int,
) -> list[tuple[int, int, str]]:
    resolved: list[tuple[int, int, str]] = []
    for sAbs, eAbs, sType in sorted(spans, key=lambda x: (x[0], -(x[1] - x[0]))):
        if resolved and sAbs < resolved[-1][1]:
            sAbs = resolved[-1][1]
        if (eAbs - sAbs) < minSpanDivs:
            continue
        resolved.append((sAbs, eAbs, sType))
    return resolved


def _collectRawOctaveSpans(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    divisions: int,
    maxTotal: int,
    minSpanDivs: int,
    buckets: dict | None,
) -> dict[tuple[str, str], list[tuple[int, int]]]:
    tol = max(1, divisions // 6)
    rawByInst: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for osh in graph.octaveShifts:
        if osh.instrumentId not in validInstIds:
            continue
        span = _finiteSpanDivs(osh.startSec, osh.endSec, graph, divisions, maxTotal)
        if span is None:
            continue
        sAbs = max(0, min(maxTotal, _snapToBeatOrBarline(span[0], divisions, measureDivs, tol=tol)))
        eAbs = max(0, min(maxTotal, _snapToBeatOrBarline(span[1], divisions, measureDivs, tol=tol)))
        if (eAbs - sAbs) < minSpanDivs:
            continue
        if not _spanHasSafeBucketPitches(buckets, osh.instrumentId, sAbs, eAbs, measureDivs, osh.shiftType == "8va"):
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
) -> dict[tuple[str, int], dict[int, list[str]]]:
    """FIX-11 + S12: Map 8va/8vb spans cleanly to beat/barline boundaries with mutual exclusion & safe pitch floor."""
    _validatePositiveGrid(divisions, measureDivs, totalMeasures)
    octaveMap: dict[tuple[str, int], dict[int, list[str]]] = {}
    maxTotal = totalMeasures * measureDivs
    minSpanDivs = (2 * divisions) if totalMeasures >= 4 else divisions
    rawByInst = _collectRawOctaveSpans(graph, validInstIds, measureDivs, divisions, maxTotal, minSpanDivs, buckets)

    combinedByInst: dict[str, list[tuple[int, int, str]]] = {}
    for (iid, sType), spans in rawByInst.items():
        combinedByInst.setdefault(iid, []).extend(
            _mergeSameTypeOctaveSpans(spans, iid, sType, divisions, measureDivs, buckets)
        )

    for iid, allSpans in combinedByInst.items():
        for sAbs, eAbs, sType in _resolveMutuallyExclusiveOctaveSpans(allSpans, minSpanDivs):
            sm = min(totalMeasures - 1, sAbs // measureDivs)
            em = min(totalMeasures - 1, max(0, eAbs - 1) // measureDivs)
            octaveMap.setdefault((iid, sm), {}).setdefault(sAbs - sm * measureDivs, []).append(
                "down" if sType == "8va" else "up"
            )
            octaveMap.setdefault((iid, em), {}).setdefault(eAbs - em * measureDivs, []).append("stop")
    return octaveMap
