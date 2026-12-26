"""Plane-2 Penalized 3-Regime Piecewise-Linear Approximation (PLA) DP for continuous hairpins."""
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
) -> float:
    pW, pWY, pWY2, pWT, pWT2, pWTY = prefixes
    eExcl = e + 1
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
    for r1 in range(len(levelDbs)):
        if r1 == r0:
            continue
        y1 = float(levelDbs[r1])
        if (y1 - y0) * rawDelta <= 0.0 or abs(y1 - y0) / span < minSlopeDbPerBeat:
            continue
        rCost = baseCost + _linearSseO1(s, e, y0, y1, prefixes) + lambdaRamp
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

    for r in range(nLv):
        dp[0, r] = float(wSeg[0]) * ((float(ySeg[0]) - float(levelDbs[r])) ** 2)

    for e in range(1, m):
        for s in range(max(0, e - maxSpan), e):
            rawDelta = float(ySeg[e] - ySeg[s])
            canRamp = (e - s) >= 2 and abs(rawDelta) >= minRampDeltaDb
            for r0 in range(nLv):
                baseCost = float(dp[s, r0])
                if baseCost >= inf * 0.5:
                    continue
                y0 = float(levelDbs[r0])
                pCost = baseCost + _linearSseO1(s, e, y0, y0, prefixes) + lambdaPlateau
                if pCost < dp[e, r0]:
                    dp[e, r0] = pCost
                    back[(e, r0)] = (s, r0, "P")
                if canRamp:
                    _tryRampTransitions(
                        s, e, r0, baseCost, rawDelta, levelDbs, prefixes, lambdaRamp, minSlopeDbPerBeat, dp, back
                    )

    return _reconstructPlaSegments(ySeg, segOffset, int(np.argmin(dp[m - 1])), back)


def solvePlane2HairpinPlaDp(
    lDyn: np.ndarray,
    hasNotes: np.ndarray,
    levelDbs: np.ndarray,
    breakBeats: set[int],
    maxSpan: int = 24,
    lambdaPlateau: float = 4.0,
    lambdaRamp: float = 10.0,
    minSlopeDbPerBeat: float = 0.45,
    minRampDeltaDb: float = 2.4,
) -> list[PlaSegment]:
    """Exact O(N * L_max * K^2) 3-regime PLA DP (Plateau P, Inclined Ramp R, Subito Cliff C at breakBeats)."""
    arr = np.asarray(lDyn, dtype=np.float64)
    act = np.asarray(hasNotes, dtype=bool)
    lvs = np.asarray(levelDbs, dtype=np.float64)
    n = min(len(arr), len(act))
    if n < 2 or lvs.size == 0:
        return []
    if not (np.all(np.isfinite(arr[:n])) and np.all(np.isfinite(lvs))):
        raise ValueError("Non-finite input in solvePlane2HairpinPlaDp")
    wAll = np.where(act[:n], 1.0, 0.05)
    cuts = sorted({0, n} | {b for b in breakBeats if 0 < b < n})
    out: list[PlaSegment] = []
    for ci in range(len(cuts) - 1):
        a, b = cuts[ci], cuts[ci + 1]
        if b - a < 2:
            continue
        segY = arr[a:b]
        if not bool(np.any(act[a:b])):
            continue
        out.extend(
            _solveSingleSegmentPla(
                segY, wAll[a:b], lvs, a, maxSpan, lambdaPlateau, lambdaRamp, minSlopeDbPerBeat, minRampDeltaDb
            )
        )
    return out
