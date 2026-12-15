from __future__ import annotations

from engine.Schema import CandidateNoteGraph
from engine.structure.BeatTracker import mapTimeToFractionalBeat


def _timeToAbsDiv(timeSec: float, graph: CandidateNoteGraph, divisions: int) -> int:
    if len(graph.beatTimesSec) >= 2:
        b = mapTimeToFractionalBeat(timeSec, graph.beatTimesSec, graph.tempoBpm)
        return max(0, int(round(b * divisions)))
    return max(0, int(round((timeSec / (60.0 / max(1.0, graph.tempoBpm))) * divisions)))


def _snapToBeatOrBarline(posDiv: int, divisions: int, measureDivs: int, tol: int = 4) -> int:
    """Snap a division offset to the nearest barline or beat boundary within `tol` divs."""
    barRem = posDiv % measureDivs
    if barRem <= tol:
        return posDiv - barRem
    if measureDivs - barRem <= tol:
        return posDiv + (measureDivs - barRem)
    beatRem = posDiv % divisions
    if beatRem <= tol:
        return posDiv - beatRem
    if divisions - beatRem <= tol:
        return posDiv + (divisions - beatRem)
    return posDiv


def _buildWedgeMaps(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    editorialUrtext: bool = False,
) -> tuple[dict[tuple[str, int], dict[int, tuple[str, bool]]], dict[tuple[str, int], dict[int, bool]]]:
    startsMap: dict[tuple[str, int], dict[int, tuple[str, bool]]] = {}
    stopsMap: dict[tuple[str, int], dict[int, bool]] = {}
    maxTotal = totalMeasures * measureDivs
    byInst: dict[str, list[tuple[int, int, str, bool]]] = {}
    for hp in graph.hairpins:
        if hp.instrumentId not in validInstIds or (editorialUrtext and hp.hidden):
            continue
        sAbs = max(0, min(maxTotal - 6, _timeToAbsDiv(hp.startSec, graph, divisions)))
        eAbs = max(sAbs + 6, min(maxTotal, _timeToAbsDiv(hp.endSec, graph, divisions)))
        byInst.setdefault(hp.instrumentId, []).append((sAbs, eAbs, hp.wedgeType, bool(hp.hidden)))

    for iid, spans in byInst.items():
        spans.sort(key=lambda x: (1 if x[3] else 0, x[0], -(x[1] - x[0])))
        accepted: list[tuple[int, int, str, bool]] = []
        for sAbs, eAbs, wType, isHid in spans:
            if not any(not (eAbs <= aS or sAbs >= aE) for aS, aE, _, _ in accepted):
                accepted.append((sAbs, eAbs, wType, isHid))
        for sAbs, eAbs, wType, isHid in sorted(accepted, key=lambda x: x[0]):
            sm = min(totalMeasures - 1, sAbs // measureDivs)
            em, ed = (eAbs // measureDivs, eAbs % measureDivs) if eAbs < maxTotal else (totalMeasures - 1, measureDivs)
            startsMap.setdefault((iid, sm), {})[sAbs - sm * measureDivs] = (wType, isHid)
            stopsMap.setdefault((iid, em), {})[ed] = isHid
    return startsMap, stopsMap


def _dedupUnaCordaSpans(
    unaSpans: list[tuple[int, int]],
    measureDivs: int,
    totalMeasures: int,
    buckets: dict | None = None,
    minDurDivs: int = 48,
    minGapDivs: int = 48,
) -> dict[int, dict[int, list[str]]]:
    """FIX-03b: Deduplicate CC67 `una corda`/`tre corde` spans & push empty-bar `@96` release to next `@0`."""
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
        if ed == measureDivs and em + 1 < totalMeasures:
            isEmptyLh = buckets is not None and not buckets.get(("piano_lh", 1, em))
            if isEmptyLh:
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


def _buildPedalMaps(
    graph: CandidateNoteGraph,
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    editorialUrtext: bool = False,
    buckets: dict | None = None,
) -> tuple[dict[int, dict[int, list[str]]], dict[int, dict[int, list[str]]]]:
    pedalMap: dict[int, dict[int, list[str]]] = {}
    maxTotal = totalMeasures * measureDivs
    minDur = 28 if editorialUrtext else 24
    chainGap = 36 if editorialUrtext else 24
    sustainSpans: list[tuple[int, int]] = []
    unaSpans: list[tuple[int, int]] = []
    for ped in sorted(graph.pedals, key=lambda p: (p.startSec, p.endSec)):
        sAbs = max(0, min(maxTotal - 6, _timeToAbsDiv(ped.startSec, graph, divisions)))
        eAbs = max(sAbs + 6, min(maxTotal, _timeToAbsDiv(ped.endSec, graph, divisions)))
        sQ = (sAbs // 6) * 6
        eQ = max(sQ + 6, min(maxTotal, int(round(eAbs / 6.0)) * 6))
        if ped.pedalType == "sustain":
            barOver = eQ % measureDivs
            if 0 < barOver <= 6 and (eQ - barOver) >= sQ + minDur:
                eQ -= barOver
            sustainSpans.append((sQ, eQ))
        else:
            unaSpans.append((sQ, eQ))

    dedup: list[tuple[int, int]] = []
    for sQ, eQ in sustainSpans:
        if eQ < sQ + minDur:
            continue
        if dedup and sQ <= dedup[-1][0] + minDur:
            dedup[-1] = (dedup[-1][0], max(dedup[-1][1], eQ))
        else:
            dedup.append((sQ, eQ))
    _chainSustainPedalEvents(dedup, pedalMap, measureDivs, totalMeasures, minPedalDurDivs=minDur, chainGapDivs=chainGap)
    unaMap = _dedupUnaCordaSpans(unaSpans, measureDivs, totalMeasures, buckets=buckets)
    return pedalMap, unaMap


def _buildExpressionMap(graph: CandidateNoteGraph, totalMeasures: int) -> dict[tuple[str, int], list[str]]:
    exprMap: dict[tuple[str, int], list[str]] = {}
    lastBar: dict[str, int] = {}
    usedM: set[int] = set()
    for expr in sorted(graph.expressions, key=lambda e: (e.measureNumber, e.instrumentId)):
        mIdx = max(0, min(totalMeasures - 1, expr.measureNumber - 1))
        txt = expr.text.strip()
        key = txt.lower()
        if not txt or mIdx in usedM or (key in lastBar and (mIdx - lastBar[key]) < 8):
            continue
        exprMap.setdefault((expr.instrumentId, mIdx), []).append(txt)
        lastBar[key] = mIdx
        usedM.add(mIdx)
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
) -> bool:
    if buckets is None:
        return True
    sm = sAbs // measureDivs
    em = max(sm, (eAbs - 1) // measureDivs)
    for mIdx in range(sm, em + 1):
        base = mIdx * measureDivs
        for v in (1, 2):
            for ev in buckets.get((instId, v, mIdx), ()):
                absPos = base + ev[0]
                if sAbs <= absPos < eAbs:
                    if is8va and ev[2] < minSafeHigh:
                        return False
                    if (not is8va) and ev[2] > maxSafeLow:
                        return False
    return True


def _buildOctaveShiftMap(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    buckets: dict | None = None,
) -> dict[tuple[str, int], dict[int, list[str]]]:
    """FIX-11 + S12: Map 8va/8vb spans cleanly to beat/barline boundaries with safe pitch floor & >=2-beat span."""
    octaveMap: dict[tuple[str, int], dict[int, list[str]]] = {}
    maxTotal = totalMeasures * measureDivs
    minSpanDivs = (2 * divisions) if totalMeasures >= 4 else divisions
    rawByInst: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for osh in graph.octaveShifts:
        if osh.instrumentId not in validInstIds:
            continue
        rawS = max(0, min(maxTotal - 6, _timeToAbsDiv(osh.startSec, graph, divisions)))
        rawE = max(rawS + 6, min(maxTotal, _timeToAbsDiv(osh.endSec, graph, divisions)))
        sAbs = max(0, min(maxTotal - 6, _snapToBeatOrBarline(rawS, divisions, measureDivs, tol=4)))
        eAbs = max(sAbs + 6, min(maxTotal, _snapToBeatOrBarline(rawE, divisions, measureDivs, tol=4)))
        if (eAbs - sAbs) < minSpanDivs:
            continue
        if not _spanHasSafeBucketPitches(buckets, osh.instrumentId, sAbs, eAbs, measureDivs, osh.shiftType == "8va"):
            continue
        rawByInst.setdefault((osh.instrumentId, osh.shiftType), []).append((sAbs, eAbs))

    for (iid, sType), spans in rawByInst.items():
        merged: list[tuple[int, int]] = []
        for sAbs, eAbs in sorted(spans):
            if (
                merged
                and (sAbs - merged[-1][1]) <= divisions
                and _spanHasSafeBucketPitches(buckets, iid, merged[-1][1], sAbs, measureDivs, sType == "8va")
            ):
                merged[-1] = (merged[-1][0], max(merged[-1][1], eAbs))
            else:
                merged.append((sAbs, eAbs))
        for sAbs, eAbs in merged:
            sm = min(totalMeasures - 1, sAbs // measureDivs)
            em = min(totalMeasures - 1, max(0, eAbs - 1) // measureDivs)
            octaveMap.setdefault((iid, sm), {}).setdefault(sAbs - sm * measureDivs, []).append(
                "down" if sType == "8va" else "up"
            )
            octaveMap.setdefault((iid, em), {}).setdefault(eAbs - em * measureDivs, []).append("stop")
    return octaveMap
