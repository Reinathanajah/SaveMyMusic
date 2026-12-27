"""Plane-2 3-Law Gradual Hairpin Solver: Phrase Cutting, Exact PAVA, Persistence & Half-Open PLA DP."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class PlaSegment:
    startBeat: int
    endBeat: int
    regime: Literal["P", "R"]
    startRank: int
    endRank: int
    deltaDb: float


def _estimateNoiseSigma(arr: np.ndarray, act: np.ndarray) -> float:
    n = min(len(arr), len(act))
    diffs = [abs(float(arr[k + 1] - arr[k])) for k in range(n - 1) if act[k] and act[k + 1]]
    if not diffs:
        return 0.5
    return max(0.35, (1.4826 * float(np.median(diffs))) / math.sqrt(2.0))


def _pavaIsotonic(y: np.ndarray, w: np.ndarray, increasing: bool = True) -> np.ndarray:
    m = len(y)
    if m <= 1:
        return np.asarray(y, dtype=np.float64).copy()
    blocks: list[list[float]] = []
    for i in range(m):
        wi = max(1e-6, float(w[i]))
        blocks.append([float(y[i]) * wi, wi, float(i), float(i)])
        while len(blocks) >= 2:
            prevM = blocks[-2][0] / blocks[-2][1]
            curM = blocks[-1][0] / blocks[-1][1]
            viol = (prevM > curM) if increasing else (prevM < curM)
            if not viol:
                break
            bCur = blocks.pop()
            blocks[-1][0] += bCur[0]
            blocks[-1][1] += bCur[1]
            blocks[-1][3] = bCur[3]
    out = np.empty(m, dtype=np.float64)
    for swy, sw, sIdx, eIdx in blocks:
        out[int(sIdx) : int(eIdx) + 1] = swy / sw
    return out


def _stepUndecidedTrend(
    i: int,
    v: float,
    m: int,
    deltaProm: float,
    minIdx: int,
    minVal: float,
    maxIdx: int,
    maxVal: float,
    inflections: list[int],
) -> tuple[int, int, float, int, float, int, float]:
    if v < minVal:
        minIdx, minVal = i, v
    if v > maxVal:
        maxIdx, maxVal = i, v
    if v - minVal >= deltaProm:
        if 0 < minIdx < m - 1:
            inflections.append(minIdx)
        return 1, minIdx, minVal, maxIdx, maxVal, i, v
    if maxVal - v >= deltaProm:
        if 0 < maxIdx < m - 1:
            inflections.append(maxIdx)
        return -1, minIdx, minVal, maxIdx, maxVal, i, v
    return 0, minIdx, minVal, maxIdx, maxVal, i, v


def _findPersistentInflections(ySeg: np.ndarray, deltaProm: float) -> list[int]:
    m = len(ySeg)
    if m < 3:
        return []
    inflections: list[int] = []
    trend = 0
    minIdx = maxIdx = extIdx = 0
    minVal = maxVal = extVal = float(ySeg[0])
    for i in range(1, m):
        v = float(ySeg[i])
        if trend == 0:
            trend, minIdx, minVal, maxIdx, maxVal, extIdx, extVal = _stepUndecidedTrend(
                i, v, m, deltaProm, minIdx, minVal, maxIdx, maxVal, inflections
            )
            continue
        if (trend > 0 and v > extVal) or (trend < 0 and v < extVal):
            extIdx, extVal = i, v
        elif trend * (extVal - v) >= deltaProm:
            if 0 < extIdx < m - 1:
                inflections.append(extIdx)
            trend, extIdx, extVal = -trend, i, v
    ordered = sorted(set(inflections))
    pruned: list[int] = []
    for idx in ordered:
        if pruned and (idx - pruned[-1]) < 3:
            pruned.pop()
        else:
            pruned.append(idx)
    return pruned


def _collectActivePhraseSpans(n: int, act: np.ndarray, breakBeats: set[int]) -> list[tuple[int, int]]:
    cuts = {0, n} | {b for b in breakBeats if 0 < b < n}
    k = 0
    while k < n:
        if not act[k]:
            runEnd = k + 1
            while runEnd < n and not act[runEnd]:
                runEnd += 1
            if (runEnd - k) >= 2:
                cuts.add(k)
                cuts.add(runEnd)
            k = runEnd
        else:
            k += 1
    ordered = sorted(cuts)
    spans: list[tuple[int, int]] = []
    for a, b in zip(ordered[:-1], ordered[1:]):
        if b - a >= 2 and bool(np.any(act[a:b])):
            spans.append((a, b))
    return spans


def _buildMonotoneSubPhrases(
    arr: np.ndarray,
    act: np.ndarray,
    wAll: np.ndarray,
    breakBeats: set[int],
    sigmaEps: float,
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    n = min(len(arr), len(act))
    deltaProm = max(2.0 * sigmaEps, 1.8)
    subPhrases: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for a, b in _collectActivePhraseSpans(n, act, breakBeats):
        segY = arr[a:b]
        infl = _findPersistentInflections(segY, deltaProm)
        knots = [0, *infl, len(segY) - 1]
        for uRel, vRel in zip(knots[:-1], knots[1:]):
            if vRel - uRel < 1:
                continue
            u, v = a + uRel, a + vRel
            subY = arr[u : v + 1]
            subW = wAll[u : v + 1]
            inc = float(subY[-1]) >= float(subY[0])
            isoY = _pavaIsotonic(subY, subW, increasing=inc)
            subPhrases.append((u, v, isoY, subW))
    return subPhrases


def _buildPrefixSums(y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(y)
    t = np.arange(n, dtype=np.float64)
    pW = np.concatenate(([0.0], np.cumsum(w)))
    pWY = np.concatenate(([0.0], np.cumsum(w * y)))
    pWY2 = np.concatenate(([0.0], np.cumsum(w * y * y)))
    pWT = np.concatenate(([0.0], np.cumsum(w * t)))
    pWT2 = np.concatenate(([0.0], np.cumsum(w * t * t)))
    pWTY = np.concatenate(([0.0], np.cumsum(w * t * y)))
    return pW, pWY, pWY2, pWT, pWT2, pWTY


def _linearSseO1(
    s: int,
    e: int,
    y0: float,
    y1: float,
    prefixes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    includeEnd: bool = False,
) -> float:
    pW, pWY, pWY2, pWT, pWT2, pWTY = prefixes
    eExcl = (e + 1) if includeEnd else e
    if eExcl <= s:
        return 0.0
    sw = float(pW[eExcl] - pW[s])
    if sw <= 1e-9:
        return 0.0
    swy = float(pWY[eExcl] - pWY[s])
    swy2 = float(pWY2[eExcl] - pWY2[s])
    if e <= s or abs(y1 - y0) <= 1e-12:
        return max(0.0, swy2 - 2.0 * y0 * swy + y0 * y0 * sw)
    slope = (y1 - y0) / float(e - s)
    intercept = y0 - slope * float(s)
    swt = float(pWT[eExcl] - pWT[s])
    swt2 = float(pWT2[eExcl] - pWT2[s])
    swty = float(pWTY[eExcl] - pWTY[s])
    sse = (
        swy2
        + intercept * intercept * sw
        + slope * slope * swt2
        + 2.0 * intercept * slope * swt
        - 2.0 * intercept * swy
        - 2.0 * slope * swty
    )
    return max(0.0, sse)


def _tryRampTransitions(
    s: int,
    e: int,
    m: int,
    r0: int,
    baseCost: float,
    rawDelta: float,
    levelDbs: np.ndarray,
    prefixes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    lambdaRamp: float,
    minSlopeDbPerBeat: float,
    dp: np.ndarray,
    back: dict[tuple[int, int], tuple[int, int, Literal["P", "R"]]],
) -> None:
    y0 = float(levelDbs[r0])
    span = float(e - s)
    incEnd = e == (m - 1)
    for r1 in range(len(levelDbs)):
        if r1 == r0:
            continue
        y1 = float(levelDbs[r1])
        if (y1 - y0) * rawDelta <= 0.0 or abs(y1 - y0) / span < minSlopeDbPerBeat:
            continue
        rCost = baseCost + _linearSseO1(s, e, y0, y1, prefixes, includeEnd=incEnd) + lambdaRamp
        if rCost < dp[e, r1]:
            dp[e, r1] = rCost
            back[(e, r1)] = (s, r0, "R")


def _reconstructPlaSegments(
    ySeg: np.ndarray,
    segOffset: int,
    endR: int,
    back: dict[tuple[int, int], tuple[int, int, Literal["P", "R"]]],
) -> list[PlaSegment]:
    segs: list[PlaSegment] = []
    curE, curR = len(ySeg) - 1, endR
    while curE > 0 and (curE, curR) in back:
        prevS, prevR, reg = back[(curE, curR)]
        segs.append(
            PlaSegment(
                startBeat=segOffset + prevS,
                endBeat=segOffset + curE,
                regime=reg,
                startRank=prevR,
                endRank=curR,
                deltaDb=round(float(ySeg[curE] - ySeg[prevS]), 3),
            )
        )
        curE, curR = prevS, prevR
    segs.reverse()
    return segs


def _solveSingleSegmentPla(
    ySeg: np.ndarray,
    wSeg: np.ndarray,
    levelDbs: np.ndarray,
    segOffset: int,
    maxSpan: int,
    lambdaPlateau: float,
    lambdaRamp: float,
    minSlopeDbPerBeat: float,
    minRampDeltaDb: float,
) -> list[PlaSegment]:
    m = len(ySeg)
    nLv = len(levelDbs)
    if m < 2 or nLv == 0:
        return []
    prefixes = _buildPrefixSums(ySeg, wSeg)
    inf = 1e18
    dp = np.full((m, nLv), inf, dtype=np.float64)
    back: dict[tuple[int, int], tuple[int, int, Literal["P", "R"]]] = {}
    dp[0, :] = 0.0

    for e in range(1, m):
        incEnd = e == (m - 1)
        for s in range(max(0, e - maxSpan), e):
            rawDelta = float(ySeg[e] - ySeg[s])
            canRamp = (e - s) >= 2 and abs(rawDelta) >= minRampDeltaDb
            for r0 in range(nLv):
                baseCost = float(dp[s, r0])
                if baseCost >= inf * 0.5:
                    continue
                y0 = float(levelDbs[r0])
                pCost = baseCost + _linearSseO1(s, e, y0, y0, prefixes, includeEnd=incEnd) + lambdaPlateau
                if pCost < dp[e, r0]:
                    dp[e, r0] = pCost
                    back[(e, r0)] = (s, r0, "P")
                if canRamp:
                    _tryRampTransitions(
                        s, e, m, r0, baseCost, rawDelta, levelDbs, prefixes, lambdaRamp, minSlopeDbPerBeat, dp, back
                    )

    return _reconstructPlaSegments(ySeg, segOffset, int(np.argmin(dp[m - 1])), back)


def solvePlane2HairpinPlaDp(
    lDyn: np.ndarray,
    hasNotes: np.ndarray,
    levelDbs: np.ndarray,
    breakBeats: set[int],
    maxSpan: int = 24,
    lambdaPlateau: float | None = None,
    lambdaRamp: float | None = None,
    minSlopeDbPerBeat: float = 0.45,
    minRampDeltaDb: float = 2.4,
) -> list[PlaSegment]:
    """3-Law Gradual PLA DP: phrase cut (`B_sudden|B_rest|B_inflection`), PAVA, noise-adaptive BIC, half-open SSE."""
    arr = np.asarray(lDyn, dtype=np.float64)
    act = np.asarray(hasNotes, dtype=bool)
    lvs = np.asarray(levelDbs, dtype=np.float64)
    n = min(len(arr), len(act))
    if n < 2 or lvs.size == 0:
        return []
    if not (np.all(np.isfinite(arr[:n])) and np.all(np.isfinite(lvs))):
        raise ValueError("Non-finite input in solvePlane2HairpinPlaDp")
    wAll = np.where(act[:n], 1.0, 0.05)
    sigmaEps = _estimateNoiseSigma(arr[:n], act[:n])
    lnN = math.log(max(3.0, float(np.sum(act[:n]))))
    effLamP = max(2.0, 2.0 * sigmaEps * sigmaEps * lnN) if lambdaPlateau is None else float(lambdaPlateau)
    effLamR = max(effLamP + 1.5, 3.0 * sigmaEps * sigmaEps * lnN) if lambdaRamp is None else float(lambdaRamp)

    out: list[PlaSegment] = []
    for u, _v, isoY, subW in _buildMonotoneSubPhrases(arr[:n], act[:n], wAll, breakBeats, sigmaEps):
        out.extend(
            _solveSingleSegmentPla(
                isoY, subW, lvs, u, maxSpan, effLamP, effLamR, minSlopeDbPerBeat, minRampDeltaDb
            )
        )
    return out


def extractContinuousPavaRamps(
    lDyn: np.ndarray,
    hasNotes: np.ndarray,
    breakBeats: set[int],
    minDeltaDb: float = 1.5,
    minSpan: int = 2,
) -> list[tuple[int, int, int, float]]:
    """Extract all monotonic continuous ramps `(startBeat, endBeat, sgn, signedDeltaDb)` via PAVA + persistence."""
    arr = np.asarray(lDyn, dtype=np.float64)
    act = np.asarray(hasNotes, dtype=bool)
    n = min(len(arr), len(act))
    if n < 3 or not np.all(np.isfinite(arr[:n])):
        return []
    wAll = np.where(act[:n], 1.0, 0.05)
    sigmaEps = _estimateNoiseSigma(arr[:n], act[:n])
    effMinDelta = max(float(minDeltaDb), 1.5 * sigmaEps)
    ramps: list[tuple[int, int, int, float]] = []
    for u, _v, isoY, _subW in _buildMonotoneSubPhrases(arr[:n], act[:n], wAll, breakBeats, sigmaEps):
        m = len(isoY)
        if m < minSpan + 1:
            continue
        rawDiff = float(isoY[-1] - isoY[0])
        if abs(rawDiff) < effMinDelta:
            continue
        sgn = 1 if rawDiff > 0.0 else -1
        lo = 0
        while lo + 1 < m and abs(float(isoY[lo + 1] - isoY[0])) <= 0.15:
            lo += 1
        hi = m - 1
        while hi - 1 > lo and abs(float(isoY[-1] - isoY[hi - 1])) <= 0.15:
            hi -= 1
        if (hi - lo) >= minSpan:
            delta = float(sgn) * float(isoY[hi] - isoY[lo])
            if math.isfinite(delta) and delta >= effMinDelta:
                ramps.append((u + lo, u + hi, sgn, delta))
    return ramps


def _canExtendStartToKnot(
    cand: int, k0: int, k1: int, sgn: int, prevEnd: int, idxs: list[int],
    hasNotes: np.ndarray | None, breakBeats: set[int], maxBeats: int,
) -> bool:
    if cand < prevEnd or (k1 - cand) > maxBeats:
        return False
    if any(b in breakBeats for b in range(cand + 1, k0 + 1)):
        return False
    if hasNotes is not None and not bool(np.all(hasNotes[cand : k0 + 1])):
        return False
    return all(sgn * (idxs[q + 1] - idxs[q]) >= 0 for q in range(cand, k0)) and sgn * (idxs[k1] - idxs[cand]) >= 0


def _canExtendEndToKnot(
    k0: int, k1: int, candEnd: int, sgn: int, nextStart: int, idxs: list[int],
    hasNotes: np.ndarray | None, breakBeats: set[int], maxBeats: int,
) -> bool:
    if candEnd > nextStart or (candEnd - k0) > maxBeats or candEnd in breakBeats:
        return False
    if hasNotes is not None and not bool(np.all(hasNotes[k1 : candEnd + 1])):
        return False
    return sgn * (idxs[candEnd] - idxs[k1]) > 0


def snapRampStartsToDynamicKnots(
    ramps: list[tuple[int, int, int, float, bool]], idxs: list[int], hasNotes: np.ndarray | None,
    breakBeats: set[int], knotBeats: set[int], printedChangeBeats: set[int],
    maxExtendBeats: int = 2, maxVisibleBeats: int = 10,
) -> list[tuple[int, int, int, float, bool]]:
    """Snap ramp starts/ends cleanly onto adjacent dynamic knots so hairpins form an ACL network."""
    if not ramps:
        return []
    nBeats = len(idxs)
    snapped: list[tuple[int, int, int, float, bool]] = []
    for ri, (k0, k1, sgn, dDb, endsP) in enumerate(ramps):
        prevEnd = snapped[-1][1] if snapped else 0
        newK0 = k0
        for cand in range(k0 - 1, max(prevEnd - 1, k0 - maxExtendBeats - 1), -1):
            if cand in knotBeats and _canExtendStartToKnot(
                cand, k0, k1, sgn, prevEnd, idxs, hasNotes, breakBeats, maxVisibleBeats
            ):
                newK0 = cand
                break
        nextStart = ramps[ri + 1][0] if ri + 1 < len(ramps) else (nBeats - 1)
        newK1 = k1
        if k1 + 1 < nBeats and (k1 + 1) in knotBeats and _canExtendEndToKnot(
            newK0, k1, k1 + 1, sgn, nextStart, idxs, hasNotes, breakBeats, maxVisibleBeats
        ):
            newK1 = k1 + 1
        snapped.append((newK0, newK1, sgn, dDb, endsP or (newK1 in printedChangeBeats)))
    return snapped


def _isSubitoCliffTransition(
    k: int, sgn: int, curveDb: np.ndarray, hasNotes: np.ndarray | None, breakBeats: set[int],
) -> bool:
    if hasNotes is not None and (not bool(hasNotes[k]) or not bool(hasNotes[k - 1])):
        return True
    preSlope = float(sgn) * (float(curveDb[k - 1]) - float(curveDb[max(0, k - 2)]))
    if k in breakBeats:
        return preSlope < 0.8
    stepMag = abs(float(curveDb[k]) - float(curveDb[k - 1]))
    return stepMag >= 8.0 and preSlope < 0.8


def _findAclBridgeStart(
    k: int, sgn: int, idxs: list[int], hasNotes: np.ndarray | None,
    breakBeats: set[int], knotBeats: set[int], occFloor: int, maxBridgeBeats: int = 4,
) -> int:
    loLim = max(occFloor, k - maxBridgeBeats)
    bestStart = k - 1
    for cand in range(k - 1, loLim - 1, -1):
        if cand < k - 1 and (cand + 1) in breakBeats:
            break
        if hasNotes is not None and not bool(hasNotes[cand]):
            break
        if sgn * (idxs[cand + 1] - idxs[cand]) < 0:
            break
        bestStart = cand
        if cand in knotBeats and (k - cand) >= 2:
            return cand
    return bestStart


def _tryBuildAclBridgeAtBeat(
    k: int, idxs: list[int], curveDb: np.ndarray, hasNotes: np.ndarray | None,
    breakBeats: set[int], printedChangeBeats: set[int], knotBeats: set[int],
    existing: list[tuple[int, int, int, float, bool]],
) -> tuple[int, int, int, float, bool] | None:
    if idxs[k] == idxs[k - 1]:
        return None
    sgn = 1 if idxs[k] > idxs[k - 1] else -1
    if any((r0 < k <= r1 and rSgn == sgn) or (r0 < k < r1) for r0, r1, rSgn, _, _ in existing):
        return None
    if _isSubitoCliffTransition(k, sgn, curveDb, hasNotes, breakBeats):
        return None
    prevEnds = [r1 for _, r1, _, _, _ in existing if r1 <= k]
    startB = _findAclBridgeStart(k, sgn, idxs, hasNotes, breakBeats, knotBeats, max(prevEnds) if prevEnds else 0)
    if startB >= k:
        return None
    dDb = max(1.0, abs(float(curveDb[k]) - float(curveDb[startB])))
    return (startB, k, sgn, dDb, k in printedChangeBeats)


def bridgeDynamicTransitionsAcl(
    ramps: list[tuple[int, int, int, float, bool]], idxs: list[int], curveDb: np.ndarray,
    hasNotes: np.ndarray | None, breakBeats: set[int], printedChangeBeats: set[int],
    knotBeats: set[int], baroqueW: float = 0.0,
) -> tuple[list[tuple[int, int, int, float, bool]], set[tuple[int, int]]]:
    """Ensure every non-subito dynamic rung transition is bridged by a monotonic hairpin into target beat `k`."""
    nBeats = min(len(idxs), len(curveDb))
    if baroqueW >= 0.45 or nBeats < 2:
        return list(ramps), set()
    ordered = sorted(ramps, key=lambda x: x[0])
    bridges: list[tuple[int, int, int, float, bool]] = []
    bridgeKeys: set[tuple[int, int]] = set()
    for k in range(1, nBeats):
        cand = _tryBuildAclBridgeAtBeat(
            k, idxs, curveDb, hasNotes, breakBeats, printedChangeBeats, knotBeats, ordered + bridges
        )
        if cand is not None:
            bridges.append(cand)
            bridgeKeys.add((cand[0], cand[1]))
    if not bridges:
        return ordered, set()
    return sorted(ordered + bridges, key=lambda x: x[0]), bridgeKeys


def applyAclRampCoupling(
    ramps: list[tuple[int, int, int, float, bool]], idxs: list[int], curveDb: np.ndarray,
    hasNotes: np.ndarray | None, breakBeats: set[int], printedChangeBeats: set[int],
    baroqueW: float = 0.0, maxVisibleBeats: int = 10, snapBreakBeats: set[int] | None = None,
) -> tuple[list[tuple[int, int, int, float, bool]], set[tuple[int, int]]]:
    """Snap extracted ramps onto dynamic knots and insert hidden ACL bridges for unbridged gradual transitions."""
    knotBeats = {0} | set(printedChangeBeats) | {k for k in range(1, len(idxs)) if idxs[k] != idxs[k - 1]}
    snapped = snapRampStartsToDynamicKnots(
        ramps, idxs, hasNotes,
        breakBeats if snapBreakBeats is None else snapBreakBeats,
        knotBeats, printedChangeBeats, maxVisibleBeats=maxVisibleBeats,
    )
    return bridgeDynamicTransitionsAcl(
        snapped, idxs, curveDb, hasNotes, breakBeats, printedChangeBeats, knotBeats, baroqueW=baroqueW
    )
