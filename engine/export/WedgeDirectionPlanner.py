from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import Callable

from engine.Schema import CandidateNoteGraph

_DYN_RANK: dict[str, int] = {"ppp": 1, "pp": 2, "p": 3, "mp": 4, "mf": 5, "f": 6, "ff": 7, "fff": 8}
_TRANSIENT_FLOOR_RANK: dict[str, int] = {"fp": 3, "sfp": 3}


def _collectMeasureVisBarriers(
    iid: str, mIdx: int, base: int, buckets: dict | None,
    transientDynMap: dict[tuple[str, int], dict[int, str]] | None,
    visBarriers: dict[int, int], transientDivs: set[int], lastVis: str | None,
) -> str | None:
    if buckets is not None:
        for ev in sorted(buckets.get((iid, 1, mIdx), ()), key=lambda e: (int(e[0]), bool(e[3]))):
            dyn = str(ev[5])
            if not ev[3] and dyn in _DYN_RANK and dyn != lastVis:
                visBarriers[base + int(ev[0])] = _DYN_RANK[dyn]
                lastVis = dyn
    if transientDynMap is not None:
        for tDiv, mark in transientDynMap.get((iid, mIdx), {}).items():
            absD = base + int(tDiv)
            transientDivs.add(absD)
            if absD not in visBarriers:
                visBarriers[absD] = _TRANSIENT_FLOOR_RANK.get(mark, 0)
    return lastVis


def _collectMeasureHidBarriers(
    iid: str, mIdx: int, base: int,
    hiddenDynByMeasure: dict[int, dict[int, str]] | None,
    hiddenDynByInstMeasure: dict[tuple[str, int], dict[int, str]] | None,
    hidBarriers: dict[int, int], lastHid: str | None,
) -> str | None:
    hMap = (hiddenDynByInstMeasure or {}).get((iid, mIdx))
    if hMap is None and hiddenDynByMeasure is not None:
        hMap = hiddenDynByMeasure.get(mIdx)
    for hDiv in sorted(hMap or ()):
        hd = str(hMap[hDiv])
        if hd in _DYN_RANK and hd != lastHid:
            hidBarriers[base + int(hDiv)] = _DYN_RANK[hd]
            lastHid = hd
    return lastHid


def _collectDynamicBarriers(
    iid: str,
    buckets: dict | None,
    transientDynMap: dict[tuple[str, int], dict[int, str]] | None,
    hiddenDynByMeasure: dict[int, dict[int, str]] | None,
    hiddenDynByInstMeasure: dict[tuple[str, int], dict[int, str]] | None,
    measureDivs: int,
    totalMeasures: int,
) -> tuple[dict[int, int], dict[int, int], set[int]]:
    visBarriers: dict[int, int] = {}
    hidBarriers: dict[int, int] = {}
    transientDivs: set[int] = set()
    lastVis: str | None = None
    lastHid: str | None = None
    for mIdx in range(totalMeasures):
        base = mIdx * measureDivs
        lastVis = _collectMeasureVisBarriers(iid, mIdx, base, buckets, transientDynMap, visBarriers, transientDivs, lastVis)
        lastHid = _collectMeasureHidBarriers(iid, mIdx, base, hiddenDynByMeasure, hiddenDynByInstMeasure, hidBarriers, lastHid)
    return visBarriers, hidBarriers, transientDivs


def _rankAtOrBefore(pos: int, primary: dict[int, int], fallback: dict[int, int]) -> int:
    if pos in primary and primary[pos] > 0:
        return primary[pos]
    if pos in fallback and fallback[pos] > 0:
        return fallback[pos]
    bestDiv = -1
    bestRank = 0
    for src in (fallback, primary):
        for d, r in src.items():
            if d <= pos and r > 0 and d >= bestDiv:
                bestDiv, bestRank = d, r
    return bestRank


def _isSlopeContradictory(
    wType: str, a: int, b: int, isPostSplit: bool, isSubHid: bool,
    visBarriers: dict[int, int], hidBarriers: dict[int, int], transientDivs: set[int],
) -> bool:
    if a in transientDivs and visBarriers.get(a, 0) == 0:
        return False
    rA = _rankAtOrBefore(a, visBarriers, hidBarriers)
    rB = _rankAtOrBefore(b, visBarriers, hidBarriers)
    if rA <= 0 or rB <= 0:
        return False
    if wType == "crescendo" and rB < rA:
        return True
    if wType == "diminuendo" and rB > rA:
        return True
    return isPostSplit and (not isSubHid) and rA == rB


def _splitSingleWedgeAtBarriers(
    sAbs: int, eAbs: int, wType: str, isHid: bool, divisions: int,
    visBarriers: dict[int, int], hidBarriers: dict[int, int], transientDivs: set[int],
) -> list[tuple[int, int, str, bool]]:
    barrierKeys = set(visBarriers) | (set(hidBarriers) if isHid else set())
    cuts = sorted(d for d in barrierKeys if sAbs < d < eAbs)
    pts = [sAbs, *cuts, eAbs]
    minSeg = divisions if cuts else max(1, divisions // 4)
    out: list[tuple[int, int, str, bool]] = []
    for idx in range(len(pts) - 1):
        a, b = pts[idx], pts[idx + 1]
        if a in transientDivs and a > sAbs:
            a += divisions
        spanLen = b - a
        if spanLen < minSeg:
            continue
        subHid = isHid or (bool(cuts) and spanLen < 2 * divisions)
        if _isSlopeContradictory(wType, a, b, idx > 0, subHid, visBarriers, hidBarriers, transientDivs):
            continue
        out.append((a, b, wType, subHid))
    return out


def _collectInstOnsetDivs(
    iid: str, buckets: dict | None, measureDivs: int, totalMeasures: int,
) -> list[int]:
    if buckets is None:
        return []
    pts: set[int] = set()
    for mIdx in range(totalMeasures):
        base = mIdx * measureDivs
        for ev in buckets.get((iid, 1, mIdx), ()):
            if not ev[3]:
                pts.add(base + int(ev[0]))
    return sorted(pts)


def _trimSpanAtCadenzaBars(
    sAbs: int, eAbs: int, measureDivs: int, cadenzaBars: set[int] | None,
) -> tuple[int, int] | None:
    if not cadenzaBars:
        return sAbs, eAbs
    for cadM in sorted(cadenzaBars):
        cadStart = cadM * measureDivs
        cadEnd = cadStart + measureDivs
        if cadStart <= sAbs < cadEnd:
            return None
        if sAbs < cadStart < eAbs:
            eAbs = cadStart
    return (sAbs, eAbs) if eAbs > sAbs else None


def _nudgeStartOffDyn(sAbs: int, eAbs: int, onsets: list[int], divisions: int, minSpan: int) -> int:
    pad = max(1, divisions // 4)
    limit = min(eAbs - minSpan, sAbs + divisions)
    idx = bisect_right(onsets, sAbs)
    if idx < len(onsets) and onsets[idx] <= limit:
        return onsets[idx]
    return sAbs + pad


def _nudgeEndOffDyn(
    sAbs: int, eAbs: int, onsets: list[int], measureDivs: int, divisions: int, minSpan: int,
) -> int:
    pad = max(1, divisions // 4)
    win = (divisions // 2) if (eAbs % measureDivs == 0) else divisions
    lo = max(sAbs + minSpan, eAbs - max(1, win))
    idx = bisect_left(onsets, eAbs) - 1
    if idx >= 0 and onsets[idx] >= lo:
        return onsets[idx]
    return eAbs - pad


def _clearDynamicTips(
    spans: list[tuple[int, int, str, bool]],
    allDynDivs: set[int],
    onsets: list[int],
    measureDivs: int,
    divisions: int,
    minSpan: int,
) -> list[tuple[int, int, str, bool]]:
    if not allDynDivs:
        return spans
    out: list[tuple[int, int, str, bool]] = []
    for sAbs, eAbs, wType, isHid in spans:
        a, b = sAbs, eAbs
        if a in allDynDivs:
            a = _nudgeStartOffDyn(a, b, onsets, divisions, minSpan)
        if b in allDynDivs:
            b = _nudgeEndOffDyn(a, b, onsets, measureDivs, divisions, minSpan)
        if (b - a) >= minSpan and a not in allDynDivs and (b % measureDivs == 0 or b not in allDynDivs):
            out.append((a, b, wType, isHid))
    return out


def _selectNonOverlappingWedges(
    spans: list[tuple[int, int, str, bool]], minSpan: int,
) -> list[tuple[int, int, str, bool]]:
    spans.sort(key=lambda x: (1 if x[3] else 0, x[0], -(x[1] - x[0])))
    accepted: list[tuple[int, int, str, bool]] = []
    for sAbs, eAbs, wType, isHid in spans:
        if (eAbs - sAbs) < minSpan:
            continue
        if not any(not (eAbs <= aS or sAbs >= aE) for aS, aE, _, _ in accepted):
            accepted.append((sAbs, eAbs, wType, isHid))
    return sorted(accepted, key=lambda x: x[0])


def planWedgeMaps(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    finiteSpanFn: Callable[[float, float, CandidateNoteGraph, int, int], tuple[int, int] | None],
    editorialUrtext: bool = False,
    buckets: dict | None = None,
    transientDynMap: dict[tuple[str, int], dict[int, str]] | None = None,
    hiddenDynByMeasure: dict[int, dict[int, str]] | None = None,
    hiddenDynByInstMeasure: dict[tuple[str, int], dict[int, str]] | None = None,
    cadenzaBars: set[int] | None = None,
) -> tuple[dict[tuple[str, int], dict[int, tuple[str, bool]]], dict[tuple[str, int], dict[int, bool]]]:
    startsMap: dict[tuple[str, int], dict[int, tuple[str, bool]]] = {}
    stopsMap: dict[tuple[str, int], dict[int, bool]] = {}
    maxTotal = totalMeasures * measureDivs
    minSpan = max(1, divisions // 4)
    byInst: dict[str, list[tuple[int, int, str, bool]]] = {}
    for hp in graph.hairpins:
        if hp.instrumentId not in validInstIds or (editorialUrtext and hp.hidden):
            continue
        span = finiteSpanFn(hp.startSec, hp.endSec, graph, divisions, maxTotal)
        if span is None:
            continue
        trimmed = _trimSpanAtCadenzaBars(span[0], span[1], measureDivs, cadenzaBars)
        if trimmed is None or (trimmed[1] - trimmed[0]) < minSpan:
            continue
        byInst.setdefault(hp.instrumentId, []).append((trimmed[0], trimmed[1], hp.wedgeType, bool(hp.hidden)))

    hasBarriers = any(x is not None for x in (buckets, transientDynMap, hiddenDynByMeasure, hiddenDynByInstMeasure))
    for iid, spans in byInst.items():
        if hasBarriers:
            visB, hidB, trDivs = _collectDynamicBarriers(
                iid, buckets, transientDynMap, hiddenDynByMeasure, hiddenDynByInstMeasure, measureDivs, totalMeasures
            )
            splitSpans: list[tuple[int, int, str, bool]] = []
            for sAbs, eAbs, wType, isHid in spans:
                splitSpans.extend(_splitSingleWedgeAtBarriers(sAbs, eAbs, wType, isHid, divisions, visB, hidB, trDivs))
            onsets = _collectInstOnsetDivs(iid, buckets, measureDivs, totalMeasures)
            spans = _clearDynamicTips(
                splitSpans, set(visB) | set(hidB) | set(trDivs), onsets, measureDivs, divisions, minSpan
            )
        for sAbs, eAbs, wType, isHid in _selectNonOverlappingWedges(spans, minSpan):
            sm = min(totalMeasures - 1, sAbs // measureDivs)
            em = min(totalMeasures - 1, max(0, eAbs - 1) // measureDivs)
            startsMap.setdefault((iid, sm), {})[sAbs - sm * measureDivs] = (wType, isHid)
            stopsMap.setdefault((iid, em), {})[eAbs - em * measureDivs] = isHid
    return startsMap, stopsMap
