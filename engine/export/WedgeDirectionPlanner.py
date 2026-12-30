from __future__ import annotations

from typing import Callable

from engine.Schema import CandidateNoteGraph

_DYN_RANK: dict[str, int] = {"ppp": 1, "pp": 2, "p": 3, "mp": 4, "mf": 5, "f": 6, "ff": 7, "fff": 8}
_RANK_TO_DYN: dict[int, str] = {v: k for k, v in _DYN_RANK.items()}
_TRANSIENT_FLOOR_RANK: dict[str, int] = {"fp": 3, "sfp": 3}
_DIM_TEXT_KEYS: tuple[str, ...] = ("dim.", "diminuendo", "morendo", "perdendosi", "smorzando", "mancando")


def _collectMeasureVisBarriers(
    iid: str, mIdx: int, base: int, buckets: dict | None,
    transientDynMap: dict[tuple[str, int], dict[int, str]] | None,
    visBarriers: dict[int, int], transientDivs: set[int], lastVis: str | None,
) -> str | None:
    if buckets is not None:
        barEvs = [ev for v in (1, 2, 3, 4) for ev in buckets.get((iid, v, mIdx), ())]
        for ev in sorted(barEvs, key=lambda e: (int(e[0]), bool(e[3]))):
            dyn = str(ev[5])
            if not ev[3] and dyn in _DYN_RANK and dyn != lastVis:
                visBarriers[base + int(ev[0])] = _DYN_RANK[dyn]
                lastVis = dyn
    if transientDynMap is not None:
        for tDiv, mark in transientDynMap.get((iid, mIdx), {}).items():
            absD = base + int(tDiv)
            if absD not in visBarriers:
                transientDivs.add(absD)
                visBarriers[absD] = _TRANSIENT_FLOOR_RANK.get(mark, 0)
    return lastVis


def _collectMeasureHidBarriers(
    iid: str, mIdx: int, base: int,
    hiddenDynByMeasure: dict[int, dict[int, str]] | None,
    hiddenDynByInstMeasure: dict[tuple[str, int], dict[int, str]] | None,
    visBarriers: dict[int, int], hidBarriers: dict[int, int], lastEff: str | None,
    measureDivs: int,
) -> str | None:
    hMap = (hiddenDynByInstMeasure or {}).get((iid, mIdx))
    if hMap is None and hiddenDynByMeasure is not None:
        hMap = hiddenDynByMeasure.get(mIdx)
    visInBar = sorted((d - base, r) for d, r in visBarriers.items() if base <= d < base + measureDivs and r > 0)
    visIdx = 0
    for hDiv in sorted(hMap or ()):
        while visIdx < len(visInBar) and visInBar[visIdx][0] <= hDiv:
            lastEff = _RANK_TO_DYN.get(visInBar[visIdx][1], lastEff)
            visIdx += 1
        hd = str(hMap[hDiv])
        if hd in _DYN_RANK and (base + int(hDiv)) not in visBarriers and hd != lastEff:
            hidBarriers[base + int(hDiv)] = _DYN_RANK[hd]
            lastEff = hd
    if visIdx < len(visInBar):
        lastEff = _RANK_TO_DYN.get(visInBar[-1][1], lastEff)
    return lastEff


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
    lastEff: str | None = None
    for mIdx in range(totalMeasures):
        base = mIdx * measureDivs
        lastVis = _collectMeasureVisBarriers(iid, mIdx, base, buckets, transientDynMap, visBarriers, transientDivs, lastVis)
        lastEff = _collectMeasureHidBarriers(
            iid, mIdx, base, hiddenDynByMeasure, hiddenDynByInstMeasure, visBarriers, hidBarriers, lastEff, measureDivs
        )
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


def _effectiveStartRank(pos: int, visBarriers: dict[int, int], hidBarriers: dict[int, int]) -> int:
    if visBarriers.get(pos, 0) > 0:
        return visBarriers[pos]
    if hidBarriers.get(pos, 0) > 0:
        return hidBarriers[pos]
    return _rankAtOrBefore(pos, visBarriers, {})


def _pairContradictsSlope(wType: str, rStart: int, rEnd: int, rejectEqual: bool) -> bool:
    if rStart <= 0 or rEnd <= 0:
        return False
    if wType == "crescendo":
        return (rEnd <= rStart) if rejectEqual else (rEnd < rStart)
    if wType == "diminuendo":
        return (rEnd >= rStart) if rejectEqual else (rEnd > rStart)
    return False


def _nextBarrierRank(pos: int, maxDiv: int, visBarriers: dict[int, int], hidBarriers: dict[int, int]) -> int:
    bestD = maxDiv + 1
    bestR = 0
    for src in (hidBarriers, visBarriers):
        for d, r in src.items():
            if pos < d <= maxDiv and r > 0 and d <= bestD:
                bestD, bestR = d, r
    return bestR


def _isSlopeContradictory(
    wType: str, a: int, b: int, isPostSplit: bool, isSubHid: bool,
    visBarriers: dict[int, int], hidBarriers: dict[int, int], transientDivs: set[int],
    divisions: int = 24,
) -> bool:
    if a in transientDivs and visBarriers.get(a, 0) == 0:
        return False
    rA = _rankAtOrBefore(a, visBarriers, hidBarriers)
    rB = _rankAtOrBefore(b, visBarriers, hidBarriers)
    if _pairContradictsSlope(wType, rA, rB, rejectEqual=(isPostSplit and not isSubHid)):
        return True
    rVisB = visBarriers.get(b, 0)
    rEffA = _effectiveStartRank(a, visBarriers, hidBarriers)
    if _pairContradictsSlope(wType, rA, rVisB, rejectEqual=True) or _pairContradictsSlope(
        wType, rEffA, rVisB, rejectEqual=True
    ):
        return True
    if rVisB == 0 and hidBarriers.get(b, 0) == 0:
        rNext = _nextBarrierRank(b, b + max(1, divisions), visBarriers, hidBarriers)
        if _pairContradictsSlope(wType, rEffA, rNext, rejectEqual=False):
            return True
    return False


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
            a += max(1, divisions // 2)
        spanLen = b - a
        if spanLen < minSeg:
            continue
        subHid = isHid or (bool(cuts) and spanLen < 2 * divisions)
        if _isSlopeContradictory(wType, a, b, idx > 0, subHid, visBarriers, hidBarriers, transientDivs, divisions=divisions):
            continue
        out.append((a, b, wType, subHid))
    return out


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


def _wordClashesWithWedge(txt: str, wType: str, isHid: bool, atStartBar: bool) -> bool:
    low = txt.strip().lower()
    hasCresc = "cresc" in low
    hasDim = any(k in low for k in _DIM_TEXT_KEYS)
    if (wType == "diminuendo" and hasCresc) or (wType == "crescendo" and hasDim):
        return True
    return (not isHid) and atStartBar and ((wType == "crescendo" and hasCresc) or (wType == "diminuendo" and hasDim))


def _contradictsExprWords(
    iid: str,
    sAbs: int,
    eAbs: int,
    wType: str,
    measureDivs: int,
    exprWordsMap: dict[tuple[str, int], list[str]] | None,
    isHid: bool = False,
) -> bool:
    if not exprWordsMap or measureDivs <= 0:
        return False
    mStart = sAbs // measureDivs
    mEnd = max(mStart, (eAbs - 1) // measureDivs)
    mLo = max(0, mStart - 1) if (not isHid) else mStart
    for mIdx in range(mLo, mEnd + 1):
        words = list(exprWordsMap.get((iid, mIdx), ())) + list(exprWordsMap.get(("all", mIdx), ()))
        if any(_wordClashesWithWedge(txt, wType, isHid, mIdx <= mStart) for txt in words):
            return True
    return False


def _isCanonicalSwellAbutment(
    aS: int, aE: int, aType: str, sAbs: int, eAbs: int, wType: str,
) -> bool:
    if aType == "crescendo" and wType == "diminuendo" and sAbs == aE:
        return True
    return wType == "crescendo" and aType == "diminuendo" and eAbs == aS


def _hasUnanchoredOppositeAbutment(
    sAbs: int, eAbs: int, wType: str, isHid: bool, accepted: list[tuple[int, int, str, bool]], anchorDivs: set[int] | None,
) -> bool:
    if anchorDivs is None:
        return False
    for aS, aE, aType, aHid in accepted:
        if (isHid and aHid) or aType == wType or _isCanonicalSwellAbutment(aS, aE, aType, sAbs, eAbs, wType):
            continue
        if (sAbs == aE and sAbs not in anchorDivs) or (eAbs == aS and eAbs not in anchorDivs):
            return True
    return False


def _subtractIntervals(
    sAbs: int, eAbs: int, covered: list[tuple[int, int, str, bool]],
) -> list[tuple[int, int]]:
    rem = [(sAbs, eAbs)]
    for cS, cE, _, _ in covered:
        nxt: list[tuple[int, int]] = []
        for a, b in rem:
            if cE <= a or cS >= b:
                nxt.append((a, b))
            else:
                if a < cS:
                    nxt.append((a, cS))
                if cE < b:
                    nxt.append((cE, b))
        rem = nxt
        if not rem:
            break
    return rem


def _selectHiddenWedgeLane(
    hidRaw: list[tuple[int, int, str, bool]],
    visAcc: list[tuple[int, int, str, bool]],
    minSpan: int,
    anchorDivs: set[int] | None,
) -> list[tuple[int, int, str, bool]]:
    hidAcc: list[tuple[int, int, str, bool]] = []
    for sAbs, eAbs, wType, _ in hidRaw:
        for cS, cE in _subtractIntervals(sAbs, eAbs, visAcc):
            if (cE - cS) < minSpan or any(not (cE <= aS or cS >= aE) for aS, aE, _, _ in hidAcc):
                continue
            if _hasUnanchoredOppositeAbutment(cS, cE, wType, True, visAcc, anchorDivs):
                continue
            hidAcc.append((cS, cE, wType, True))
    return hidAcc


def _selectNonOverlappingWedges(
    spans: list[tuple[int, int, str, bool]], minSpan: int, anchorDivs: set[int] | None = None,
) -> list[tuple[int, int, str, bool]]:
    visRaw = sorted((s for s in spans if not s[3]), key=lambda x: (x[0], -(x[1] - x[0])))
    hidRaw = sorted((s for s in spans if s[3]), key=lambda x: (x[0], -(x[1] - x[0])))
    visAcc: list[tuple[int, int, str, bool]] = []
    for sAbs, eAbs, wType, _ in visRaw:
        if (eAbs - sAbs) < minSpan or any(not (eAbs <= aS or sAbs >= aE) for aS, aE, _, _ in visAcc):
            continue
        if _hasUnanchoredOppositeAbutment(sAbs, eAbs, wType, False, visAcc, anchorDivs):
            continue
        visAcc.append((sAbs, eAbs, wType, False))
    hidAcc = _selectHiddenWedgeLane(hidRaw, visAcc, minSpan, anchorDivs)
    return sorted(visAcc + hidAcc, key=lambda x: x[0])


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
    exprWordsMap: dict[tuple[str, int], list[str]] | None = None,
) -> tuple[dict[tuple[str, int], dict[int, tuple[str, bool]]], dict[tuple[str, int], dict[int, bool]]]:
    startsMap: dict[tuple[str, int], dict[int, tuple[str, bool]]] = {}
    stopsMap: dict[tuple[str, int], dict[int, bool]] = {}
    maxTotal = totalMeasures * measureDivs
    minSpan = max(1, divisions)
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
        anchorDivs: set[int] | None = None
        if hasBarriers:
            visB, hidB, trDivs = _collectDynamicBarriers(
                iid, buckets, transientDynMap, hiddenDynByMeasure, hiddenDynByInstMeasure, measureDivs, totalMeasures
            )
            anchorDivs = set(visB) | set(hidB)
            splitSpans: list[tuple[int, int, str, bool]] = []
            for sAbs, eAbs, wType, isHid in spans:
                splitSpans.extend(_splitSingleWedgeAtBarriers(sAbs, eAbs, wType, isHid, divisions, visB, hidB, trDivs))
            spans = splitSpans
        spans = [
            sp for sp in spans
            if not _contradictsExprWords(iid, sp[0], sp[1], sp[2], measureDivs, exprWordsMap, isHid=sp[3])
        ]
        for sAbs, eAbs, wType, isHid in _selectNonOverlappingWedges(spans, minSpan, anchorDivs=anchorDivs):
            sm = min(totalMeasures - 1, sAbs // measureDivs)
            em = min(totalMeasures - 1, max(0, eAbs - 1) // measureDivs)
            startsMap.setdefault((iid, sm), {})[sAbs - sm * measureDivs] = (wType, isHid)
            stopsMap.setdefault((iid, em), {})[eAbs - em * measureDivs] = isHid
    return startsMap, stopsMap
