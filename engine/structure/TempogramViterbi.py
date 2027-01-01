"""Unbiased FFT tempogram + Viterbi tempo curve tracker with bilateral smoothing."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from engine.Schema import NoteEvent
from engine.structure.OnsetEnvelopes import _coalesceSparseBeatAnchors


def bilateralSmoothTempo1d(
    bpmSteps: np.ndarray,
    sigmaTime: float = 2.2,
    sigmaLogBpm: float = 0.08,
    radius: int = 7,
) -> np.ndarray:
    arr = np.asarray(bpmSteps, dtype=np.float64)
    n = len(arr)
    if n < 3:
        return arr.copy()
    logB = np.log2(np.maximum(arr, 1.0))
    out = np.empty(n, dtype=np.float64)
    sT2 = 2.0 * max(1e-6, float(sigmaTime)) ** 2
    sV2 = 2.0 * max(1e-6, float(sigmaLogBpm)) ** 2
    rad = max(1, int(radius))
    for i in range(n):
        lo = max(0, i - rad)
        hi = min(n, i + rad + 1)
        idx = np.arange(lo, hi, dtype=np.float64) - float(i)
        diffV = logB[lo:hi] - logB[i]
        w = np.exp(-(idx * idx) / sT2 - (diffV * diffV) / sV2)
        wSum = float(np.sum(w))
        if wSum > 1e-12:
            out[i] = float(2.0 ** (float(np.dot(w, logB[lo:hi])) / wSum))
        else:
            out[i] = arr[i]
    return out


def _estimateSparseRegimeCurve(
    clusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    regimeEndSec: float,
    clusterRateHz: float,
    i0: int,
    nSeg: int,
    fps: int,
    bpmMin: float,
    bpmMax: float = 252.0,
) -> np.ndarray:
    segClusters = [
        c for c in clusters
        if regimeStartSec - 0.05 <= c[0] < regimeEndSec - 0.05 and c[1]
    ]
    if len(segClusters) >= 3:
        anchors, _ = _coalesceSparseBeatAnchors(np.array([c[0] for c in segClusters], dtype=np.float64))
        if len(anchors) >= 3:
            aIois = np.diff(anchors)
            mask = (aIois >= 60.0 / max(bpmMin, bpmMax)) & (aIois <= 60.0 / max(20.0, bpmMin))
            if np.sum(mask) >= 2:
                midT = 0.5 * (anchors[:-1] + anchors[1:])
                localBpms = np.clip(60.0 / aIois[mask], bpmMin, bpmMax)
                if len(localBpms) >= 3:
                    localBpms = median_filter(localBpms, size=3, mode="nearest")
                tAxis = (i0 + np.arange(nSeg, dtype=np.float64)) / float(fps)
                sigma = min(55.0 * (fps / 100.0), max(5.0 * (fps / 100.0), nSeg * 0.05))
                return gaussian_filter1d(np.interp(tAxis, midT[mask], localBpms), sigma=sigma, mode="nearest")
    return np.full(nSeg, float(np.clip(clusterRateHz * 60.0, bpmMin, bpmMax)), dtype=np.float64)


def _estimateBassPrior(
    clusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    regimeEndSec: float,
    bpmMin: float = 36.0,
    bpmMax: float = 252.0,
) -> tuple[float, float]:
    if not clusters:
        return 110.0, 0.65
    ioiLo = max(0.22, 60.0 / bpmMax)
    ioiHi = min(1.75, 60.0 / max(20.0, bpmMin))
    bassList: list[float] = []
    for tC, grp in clusters:
        if not (regimeStartSec <= tC < regimeEndSec) or not grp:
            continue
        hasBass = any(n.instrumentId == "piano_lh" and n.midiPitch <= 72 for n in grp) or min(n.midiPitch for n in grp) <= 52
        if hasBass:
            bassList.append(tC)
    bassT = np.sort(np.array(bassList, dtype=np.float64))
    validB = np.diff(bassT) if len(bassT) >= 8 else np.empty(0, dtype=np.float64)
    validB = validB[(validB >= ioiLo) & (validB <= ioiHi)]
    if len(validB) < 5:
        return 110.0, 0.65
    medBBpm = 60.0 / float(np.median(validB))
    segTimes = np.sort(
        np.array([c[0] for c in clusters if regimeStartSec <= c[0] < regimeEndSec and c[1]], dtype=np.float64)
    )
    clusterRateHz = float(len(segTimes)) / max(1.0, float(regimeEndSec - regimeStartSec))
    clustersPerBassBeat = clusterRateHz / max(1e-6, medBBpm / 60.0)
    priorSigma = 0.48 if len(validB) >= 24 else 0.58
    if medBBpm >= 175.0 and clustersPerBassBeat < 2.2 and (0.5 * medBBpm) >= max(bpmMin, 70.0):
        # Surface-rate bass (solo bass instrument or running counterpoint) reflects subdivision IOI, not beat pulse.
        medBBpm *= 0.5
        priorSigma = 0.70
    if medBBpm < 43.0 and clusterRateHz >= 2.2 and (2.0 * medBBpm) <= bpmMax:
        medBBpm *= 2.0
    while medBBpm < bpmMin:
        medBBpm *= 2.0
    while medBBpm > bpmMax:
        medBBpm *= 0.5
    return medBBpm, priorSigma


def _sampleAcMultiple(ac: np.ndarray, lags: np.ndarray, mult: int, limit: int) -> np.ndarray:
    idx = mult * lags
    ok = (lags >= 1) & (idx < limit)
    return np.where(ok, ac[np.where(ok, idx, 0)], 0.0)


def _scoreAcRow(ac: np.ndarray, W: int, bpms: np.ndarray, lags: np.ndarray, priorCenterBpm: float) -> np.ndarray:
    valid = (lags >= 1) & (lags < W)
    c1 = np.where(valid, ac[np.where(valid, lags, 0)], 0.0)
    c2 = _sampleAcMultiple(ac, lags, 2, int(0.75 * W))
    c3 = _sampleAcMultiple(ac, lags, 3, int(0.78 * W))
    c4 = _sampleAcMultiple(ac, lags, 4, int(0.78 * W))
    val = c1 + 0.38 * c2 + 0.20 * np.maximum(c3, c4)
    halfL = lags // 2
    halfOk = valid & (bpms < 0.62 * priorCenterBpm) & (halfL >= 2) & (halfL < W)
    halfAc = np.where(halfOk, ac[np.where(halfOk, halfL, 0)], 0.0)
    val = np.where(halfOk & (halfAc > 0.55 * c1), val * 0.45, val)
    lag34 = np.rint(0.75 * lags).astype(int)
    l34Ok = valid & (bpms >= 0.68 * priorCenterBpm) & (bpms <= 0.82 * priorCenterBpm) & (lag34 >= 2) & (lag34 < W)
    ac34 = np.where(l34Ok, ac[np.where(l34Ok, lag34, 0)], 0.0)
    val = np.where(l34Ok & (ac34 >= 0.60 * np.maximum(c1, 1e-6)), val * 0.45, val)
    lag15 = np.rint(1.5 * lags).astype(int)
    l15Ok = valid & (bpms > 1.20 * priorCenterBpm) & (lag15 < W)
    ac15 = np.where(l15Ok, ac[np.where(l15Ok, lag15, 0)], 0.0)
    val = np.where(l15Ok & (ac15 >= 0.55 * np.maximum(c1, 1e-6)), val * 0.45, val)
    return np.where(valid, val, 0.0)


def _buildTempoGrid(bpmMin: float, bpmMax: float, fps: int, nBins: int = 92) -> tuple[np.ndarray, np.ndarray]:
    baseMax = min(float(bpmMax), 220.0)
    rawBpms = np.geomspace(bpmMin, max(float(bpmMin) + 1.0, baseMax), nBins)
    rawLags = np.rint(float(fps) * 60.0 / rawBpms).astype(int)
    if float(bpmMax) > 220.0:
        hiLo = max(2, int(math.floor(float(fps) * 60.0 / float(bpmMax))))
        hiHi = max(hiLo, int(round(float(fps) * 60.0 / baseMax)))
        rawLags = np.concatenate((rawLags, np.arange(hiLo, hiHi, dtype=int)))
    uniqueLags = np.unique(rawLags[rawLags >= 2])[::-1]
    if uniqueLags.size == 0:
        return rawBpms, np.maximum(1, rawLags)
    return np.clip(float(fps) * 60.0 / uniqueLags.astype(np.float64), bpmMin, bpmMax), uniqueLags


def _computeUnbiasedTempogram(
    useEnv: np.ndarray,
    nSeg: int,
    nSteps: int,
    hopTg: int,
    winTg: int,
    bpms: np.ndarray,
    lags: np.ndarray,
    priorCenterBpm: float,
    fps: int = 100,
) -> np.ndarray:
    rawMat = np.zeros((nSteps, len(bpms)), dtype=np.float64)
    halfWin = winTg // 2
    minW = max(16, int(round(0.40 * float(fps))))
    for sIdx in range(nSteps):
        center = sIdx * hopTg
        seg = useEnv[max(0, center - halfWin) : min(nSeg, center + halfWin)]
        W = len(seg)
        if W < minW or float(np.sum(seg)) < 1e-6:
            continue
        seg0 = seg - float(np.mean(seg))
        nFft = 1 << int(math.ceil(math.log2(2 * W)))
        spec = np.fft.rfft(seg0, n=nFft)
        acBiased = np.maximum(np.fft.irfft(spec * np.conj(spec), n=nFft)[:W], 0.0)
        if acBiased[0] <= 1e-9:
            continue
        overlap = np.maximum(0.35 * W, W - np.arange(W, dtype=np.float64))
        ac = np.clip((acBiased / overlap) / (acBiased[0] / float(W)), 0.0, 1.0)
        rawMat[sIdx] = _scoreAcRow(ac, W, bpms, lags, priorCenterBpm)
    return rawMat


def _viterbiTempoPath(scoreMat: np.ndarray, bpms: np.ndarray, logBpms: np.ndarray) -> np.ndarray:
    nSteps, nBins = scoreMat.shape
    if nSteps == 0 or nBins == 0:
        return np.empty(0, dtype=np.float64)
    cleanScore = np.nan_to_num(np.asarray(scoreMat, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    dp = np.zeros((nSteps, nBins), dtype=np.float64)
    back = np.zeros((nSteps, nBins), dtype=np.int32)
    dp[0] = cleanScore[0]
    diffOct = logBpms[:, None] - logBpms[None, :]
    stepCap = max(0.065, 1.5 * (float(np.max(np.diff(logBpms))) if nBins >= 2 else 0.05))
    transPen = np.where(np.abs(diffOct) > stepCap, 1e6, 200.0 * (diffOct**2))
    for sIdx in range(1, nSteps):
        cand = dp[sIdx - 1][:, None] - transPen
        bestPrev = np.argmax(cand, axis=0)
        dp[sIdx] = cleanScore[sIdx] + cand[bestPrev, np.arange(nBins)]
        back[sIdx] = bestPrev
    path = np.zeros(nSteps, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for sIdx in range(nSteps - 2, -1, -1):
        path[sIdx] = back[sIdx + 1, path[sIdx + 1]]
    bpmSteps = bpms[path]
    if len(bpmSteps) >= 5:
        bpmSteps = bilateralSmoothTempo1d(bpmSteps, sigmaTime=2.2, sigmaLogBpm=0.08, radius=7)
    return np.nan_to_num(bpmSteps, nan=float(np.median(bpms)))


def _buildMotoricStepPriors(
    clusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    regimeEndSec: float,
    nSteps: int,
    hopTg: int,
    winTg: int,
    fpsInt: int,
    bpms: np.ndarray,
    logBpms: np.ndarray,
    priorCenterBpm: float,
    basePrior: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Anchor fast motoric tempogram steps to local note-stream IOI ratio so 3:4 bass subharmonics cannot drag tempo."""
    stepPriors = np.repeat(basePrior[None, :], nSteps, axis=0)
    stepConf = np.ones(nSteps, dtype=np.float64)
    hasMotorAnchor = np.zeros(nSteps, dtype=bool)
    segOnsets = np.sort(
        np.array([c[0] for c in clusters if regimeStartSec <= c[0] < regimeEndSec and c[1]], dtype=np.float64)
    )
    if segOnsets.size < 24:
        return stepPriors, stepConf, hasMotorAnchor
    allIois = np.diff(segOnsets)
    validIois = allIois[(allIois >= 0.035) & (allIois <= 0.35)]
    if validIois.size < 24:
        return stepPriors, stepConf, hasMotorAnchor
    medRegIoi = float(np.median(validIois))
    if medRegIoi > 0.20:
        return stepPriors, stepConf, hasMotorAnchor
    halfWinSec = 0.5 * (float(winTg) / float(fpsInt))
    stepCenters = regimeStartSec + (np.arange(nSteps, dtype=np.float64) * float(hopTg)) / float(fpsInt)
    loIdxs = np.searchsorted(segOnsets, stepCenters - halfWinSec, side="left")
    hiIdxs = np.searchsorted(segOnsets, stepCenters + halfWinSec, side="right")
    medWinCnt = float(np.median((hiIdxs - loIdxs).astype(np.float64)))
    for sIdx in range(nSteps):
        locOn = segOnsets[loIdxs[sIdx] : hiIdxs[sIdx]]
        if medWinCnt >= 10.0 and locOn.size < 0.65 * medWinCnt:
            stepConf[sIdx] = max(0.25, float(locOn.size) / (0.65 * medWinCnt))
        if locOn.size < 13:
            continue
        locIois = np.diff(locOn)
        locValid = locIois[(locIois >= 0.035) & (locIois <= 0.35)]
        if locValid.size < 12:
            continue
        locMed = float(np.median(locValid))
        if not (0.75 * medRegIoi <= locMed <= 1.25 * medRegIoi):
            continue
        ioiBpm = float(np.clip(priorCenterBpm * (medRegIoi / locMed), priorCenterBpm * 0.78, priorCenterBpm * 1.28))
        dLoc = np.abs(logBpms - math.log2(ioiBpm))
        distLoc = np.where((bpms >= 0.88 * ioiBpm) & (bpms <= 1.14 * ioiBpm), 0.35 * dLoc, 3.40 * dLoc)
        stepPriors[sIdx] = np.exp(-0.5 * (distLoc / 0.18) ** 2)
        hasMotorAnchor[sIdx] = True
    return stepPriors, stepConf, hasMotorAnchor


def _estimateRegimeTempoCurve(
    envMain: np.ndarray,
    envBass: np.ndarray,
    regimeStartSec: float,
    regimeEndSec: float,
    clusterRateHz: float,
    clusters: list[tuple[float, list[NoteEvent]]],
    fps: int = 100,
    bpmMin: float = 36.0,
    bpmMax: float = 252.0,
    envHarm: np.ndarray | None = None,
) -> np.ndarray:
    invalid = (
        isinstance(fps, bool)
        or int(fps) <= 0
        or float(regimeEndSec) <= float(regimeStartSec)
        or float(bpmMin) <= 0.0
        or float(bpmMin) >= float(bpmMax)
    )
    if invalid:
        raise ValueError(
            f"Invalid regime tempo arguments: start={regimeStartSec}, end={regimeEndSec}, bpm=({bpmMin},{bpmMax}), fps={fps}"
        )
    fpsInt = int(fps)
    rateHz = float(clusterRateHz) if math.isfinite(float(clusterRateHz)) else 0.0
    eMain = np.nan_to_num(np.asarray(envMain, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    eBass = np.nan_to_num(np.asarray(envBass, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    i0 = max(0, int(round(regimeStartSec * fpsInt)))
    i1 = min(len(eMain), int(round(regimeEndSec * fpsInt)))
    nSeg = max(1, i1 - i0)
    fallbackBpm = float(np.clip(110.0, bpmMin, bpmMax))
    if len(eMain) == 0 or i1 <= i0:
        return np.full(nSeg, fallbackBpm, dtype=np.float64)
    if rateHz < 2.2 and clusters:
        return _estimateSparseRegimeCurve(
            clusters, regimeStartSec, regimeEndSec, rateHz, i0, nSeg, fpsInt, bpmMin, bpmMax=bpmMax
        )
    if rateHz >= 4.5 and len(eBass) >= i1:
        if envHarm is not None and len(envHarm) >= i1:
            eHarm = np.nan_to_num(np.asarray(envHarm, dtype=np.float64), nan=0.0)[i0:i1]
            useEnv = 0.74 * eBass[i0:i1] + 0.26 * eHarm
        else:
            useEnv = eBass[i0:i1]
    else:
        useEnv = eMain[i0:i1]
    if (nSeg / float(fpsInt)) < 3.0 or float(np.max(useEnv)) < 1e-6:
        return np.full(nSeg, fallbackBpm, dtype=np.float64)

    hopTg = max(1, int(round(0.25 * fpsInt)))
    winTg = min(nSeg, int(round(6.0 * fpsInt)))
    nSteps = max(1, 1 + (nSeg - 1) // hopTg)
    bpms, lags = _buildTempoGrid(bpmMin, bpmMax, fpsInt, nBins=92)
    priorCenterBpm, priorSigmaOct = _estimateBassPrior(
        clusters, regimeStartSec, regimeEndSec, bpmMin=bpmMin, bpmMax=bpmMax
    )
    rawMat = _computeUnbiasedTempogram(useEnv, nSeg, nSteps, hopTg, winTg, bpms, lags, priorCenterBpm, fps=fpsInt)
    if rawMat.shape[0] >= 8:
        rowPeaks = np.max(rawMat, axis=1)
        strong = rowPeaks >= float(np.percentile(rowPeaks, 45))
        band = (bpms >= max(float(bpms[0]), priorCenterBpm * 0.80)) & (bpms <= min(float(bpms[-1]), priorCenterBpm * 1.22))
        if np.any(strong) and np.any(band):
            perRow = [
                float(bpms[int(np.argmax(rawMat[sI] * band))])
                for sI in np.where(strong)[0]
                if float(np.max(rawMat[sI] * band)) > 1e-6
            ]
            if perRow:
                priorCenterBpm = float(np.median(perRow))

    logBpms = np.log2(bpms)
    loRub = priorCenterBpm * 0.80
    hiRub = priorCenterBpm * 1.24
    d = np.abs(logBpms - math.log2(priorCenterBpm))
    dist = np.where((bpms >= loRub) & (bpms <= hiRub), 0.28 * d, np.where(bpms > hiRub, 3.20 * d, 2.60 * d))
    priorLogS = np.exp(-0.5 * (dist / priorSigmaOct) ** 2)
    if rateHz >= 4.5 and clusters:
        stepPriors, stepConf, hasMotorAnchor = _buildMotoricStepPriors(
            clusters, regimeStartSec, regimeEndSec, nSteps, hopTg, winTg, fpsInt, bpms, logBpms, priorCenterBpm, priorLogS
        )
    else:
        stepPriors = np.repeat(priorLogS[None, :], nSteps, axis=0)
        stepConf = np.ones(nSteps, dtype=np.float64)
        hasMotorAnchor = np.zeros(nSteps, dtype=bool)
    scoreMat = np.zeros((nSteps, len(bpms)), dtype=np.float64)
    for sIdx in range(nSteps):
        locPrior = stepPriors[sIdx]
        priorFloor = 0.12 if hasMotorAnchor[sIdx] else 0.40
        row = rawMat[sIdx] * (priorFloor + (1.0 - priorFloor) * locPrior)
        rMax = float(np.max(row))
        if rMax <= 1e-9:
            scoreMat[sIdx] = 0.55 * locPrior
        else:
            conf = min(1.0, float(np.max(rawMat[sIdx])) / 0.45) * float(stepConf[sIdx])
            scoreMat[sIdx] = (row / rMax) * conf + (1.0 - conf) * 0.55 * locPrior

    bpmSteps = _viterbiTempoPath(scoreMat, bpms, logBpms)
    return np.interp(np.arange(nSeg, dtype=np.float64), np.arange(nSteps, dtype=np.float64) * hopTg, bpmSteps)
