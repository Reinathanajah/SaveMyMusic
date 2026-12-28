from __future__ import annotations

import math

import numpy as np

from engine.Schema import NoteEvent
from engine.structure.OnsetEnvelopes import _clusterNoteOnsets


def bilateralSmoothTempo1d(
    arr: np.ndarray,
    sigmaTime: float = 1.8,
    sigmaLogBpm: float = 0.08,
    radius: int = 6,
) -> np.ndarray:
    """Row-stochastic edge-preserving bilateral smoother in log-BPM space (||W||_inf = 1, zero overshoot)."""
    vals = np.asarray(arr, dtype=np.float64)
    n = int(vals.size)
    if n < 3:
        return vals.copy()
    logV = np.log(np.maximum(1e-6, vals))
    out = np.empty(n, dtype=np.float64)
    inv2st = 1.0 / (2.0 * max(1e-6, float(sigmaTime)) ** 2)
    inv2sv = 1.0 / (2.0 * max(1e-6, float(sigmaLogBpm)) ** 2)
    rad = max(1, int(radius))
    for i in range(n):
        lo, hi = max(0, i - rad), min(n, i + rad + 1)
        dt = np.arange(lo, hi, dtype=np.float64) - float(i)
        dv = logV[lo:hi] - logV[i]
        w = np.exp(-(dt * dt) * inv2st - (dv * dv) * inv2sv)
        wSum = float(np.sum(w))
        out[i] = math.exp(float(np.dot(w, logV[lo:hi])) / wSum) if wSum > 1e-12 else float(vals[i])
    return out


def _nonRedNotes(grp: list[NoteEvent]) -> list[NoteEvent]:
    return [n for n in grp if not getattr(n, "isAdvisoryRedNote", False)]


def _collectWithinHandIois(
    clusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    regimeEndSec: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    byInst: dict[str, list[NoteEvent]] = {}
    for tC, grp in clusters:
        if regimeStartSec <= tC < regimeEndSec:
            for n in _nonRedNotes(grp):
                byInst.setdefault(n.instrumentId, []).append(n)
    pairsT: list[np.ndarray] = []
    pairsDt: list[np.ndarray] = []
    for ins in byInst.values():
        clI = _clusterNoteOnsets(ins, windowSec=0.032)
        if len(clI) >= 4:
            tsI = np.array([c[0] for c in clI], dtype=np.float64)
            pairsDt.append(np.diff(tsI))
            pairsT.append(0.5 * (tsI[:-1] + tsI[1:]))
    if not pairsT:
        return None
    return np.concatenate(pairsT), np.concatenate(pairsDt)


def _extractCadenceIntervals(winCt: np.ndarray, minGap: float) -> np.ndarray:
    clusters: list[tuple[float, float, float]] = [(float(winCt[0]), float(winCt[0]), 0.0)]
    for xT in winCt[1:]:
        val = float(xT)
        step = val - clusters[-1][1]
        if step >= minGap:
            clusters.append((val, val, 0.0))
        else:
            clusters[-1] = (clusters[-1][0], val, max(clusters[-1][2], step))
    if len(clusters) < 2:
        return np.empty(0, dtype=np.float64)
    dts = [
        (clusters[i + 1][0] - clusters[i][0])
        if ((clusters[i][1] - clusters[i][0]) <= 0.12 and clusters[i][2] <= 0.075)
        else (clusters[i + 1][0] - clusters[i][1])
        for i in range(len(clusters) - 1)
    ]
    return np.array(dts, dtype=np.float64)


def _foldCadenceInterval(dV: float, refBeatSec: float) -> float:
    if abs((dV / 4.0) - refBeatSec) <= 0.10 * refBeatSec:
        return dV / 4.0
    if abs((dV / 3.0) - refBeatSec) <= 0.10 * refBeatSec:
        return dV / 3.0
    if dV >= 1.85 * refBeatSec and (dV >= 2.15 * refBeatSec or abs((dV / 2.0) - refBeatSec) <= 0.18 * refBeatSec):
        return dV / 2.0
    return dV


def _sparseCadenceLocalBpm(
    allCtReg: np.ndarray, tC: float, refBeatSec: float, priorCenterBpm: float,
) -> float:
    winHalf = max(1.9, 3.2 * refBeatSec)
    lo = int(np.searchsorted(allCtReg, tC - winHalf, side="left"))
    hi = int(np.searchsorted(allCtReg, tC + winHalf, side="right"))
    winCt = allCtReg[lo:hi]
    if len(winCt) < 2:
        return priorCenterBpm
    minGap = max(0.28, min(0.30, 0.65 * refBeatSec))
    cadDts = _extractCadenceIntervals(winCt, minGap)
    if len(cadDts) < 1:
        return priorCenterBpm
    folded = [_foldCadenceInterval(float(dV), refBeatSec) for dV in cadDts]
    return float(np.clip(60.0 / float(np.median(folded)), priorCenterBpm * 0.54, priorCenterBpm * 1.02))


def _isUnimodalMotorClock(fastPd: np.ndarray, medFast: float, rawM: float, bestM: int) -> bool:
    if abs(rawM - bestM) / float(bestM) > 0.22:
        return False
    q25, q75 = np.percentile(fastPd, [25.0, 75.0])
    return (float(q75 - q25) / max(1e-4, medFast)) <= 0.42


def _estimateMotorSubdivisionClock(
    clusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    regimeEndSec: float,
    nSteps: int,
    hopTg: int,
    fps: int,
    priorCenterBpm: float,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Pillar A (Sprint 5): Self-calibrating within-hand motor subdivision clock (O(S log N))."""
    defaultCenter = np.full(nSteps, priorCenterBpm, dtype=np.float64)
    isSparseCadence = np.zeros(nSteps, dtype=bool)
    collected = _collectWithinHandIois(clusters, regimeStartSec, regimeEndSec)
    if collected is None:
        return defaultCenter, isSparseCadence, False
    pt, pd = collected
    fastPd = pd[(pd >= 0.045) & (pd <= 0.220)]
    if len(fastPd) < 40 or (len(fastPd) / max(1, len(pd))) < 0.45:
        return defaultCenter, isSparseCadence, False
    medFast = float(np.median(fastPd))
    rawM = (60.0 / max(30.0, priorCenterBpm)) / max(1e-4, medFast)
    bestM = min((2, 3, 4, 6, 8), key=lambda m_v: abs(rawM - m_v))
    if not _isUnimodalMotorClock(fastPd, medFast, rawM, bestM):
        return defaultCenter, isSparseCadence, False

    refBeatSec = 60.0 / max(30.0, priorCenterBpm)
    halfBarW = max(0.75, min(1.15, 2.0 * refBeatSec))
    tSteps = regimeStartSec + (np.arange(nSteps, dtype=np.float64) * hopTg) / float(fps)
    fastMask = (pd >= 0.55 * medFast) & (pd <= 1.55 * medFast)
    order = np.argsort(pt[fastMask])
    ptFast, pdFast = pt[fastMask][order], pd[fastMask][order]
    fastCounts1bar = (
        np.searchsorted(ptFast, tSteps + halfBarW, side="right")
        - np.searchsorted(ptFast, tSteps - halfBarW, side="left")
    ).astype(np.int32)
    nzFc = fastCounts1bar[fastCounts1bar > 0]
    sparseFcThr = max(4, int(round(0.32 * (float(np.percentile(nzFc, 65)) if len(nzFc) else 12.0))))

    allCtReg = np.sort(
        np.array([c[0] for c in clusters if regimeStartSec <= c[0] < regimeEndSec and _nonRedNotes(c[1])], dtype=np.float64)
    )
    rawMotor = np.full(nSteps, np.nan, dtype=np.float64)
    loM, hiM = priorCenterBpm * 0.72, priorCenterBpm * 1.24
    sStarts = np.searchsorted(ptFast, tSteps - 1.50, side="left")
    sEnds = np.searchsorted(ptFast, tSteps + 1.50, side="right")
    for sIdx, tC in enumerate(tSteps):
        if fastCounts1bar[sIdx] >= sparseFcThr:
            sf = pdFast[sStarts[sIdx] : sEnds[sIdx]]
            if len(sf) >= 6:
                locMed = float(np.median(sf))
                if locMed >= 0.74 * medFast:
                    rawMotor[sIdx] = float(np.clip(60.0 / (float(bestM) * locMed), loM, hiM))
                continue
        isSparseCadence[sIdx] = True
        rawMotor[sIdx] = _sparseCadenceLocalBpm(allCtReg, float(tC), refBeatSec, priorCenterBpm)

    validIdx = np.where(np.isfinite(rawMotor))[0]
    if len(validIdx) < max(4, int(0.35 * nSteps)):
        return defaultCenter, isSparseCadence, False
    interpM = np.interp(np.arange(nSteps, dtype=np.float64), validIdx, rawMotor[validIdx])
    if len(interpM) >= 5:
        smM = bilateralSmoothTempo1d(interpM, sigmaTime=1.8, sigmaLogBpm=0.08, radius=6)
        interpM = np.where(isSparseCadence, np.minimum(interpM, smM), smM)
    return interpM, isSparseCadence, True
