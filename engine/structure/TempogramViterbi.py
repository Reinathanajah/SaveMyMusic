from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from engine.Schema import NoteEvent
from engine.structure.OnsetEnvelopes import _clusterNoteOnsets, _coalesceSparseBeatAnchors


def _estimateSparseRegimeCurve(
    clusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    regimeEndSec: float,
    clusterRateHz: float,
    i0: int,
    i1: int,
    nSeg: int,
    fps: int,
    bpmMin: float,
) -> np.ndarray:
    segClusters = [c for c in clusters if regimeStartSec - 0.05 <= c[0] < regimeEndSec - 0.05]
    if len(segClusters) >= 3:
        anchors, _ = _coalesceSparseBeatAnchors(np.array([c[0] for c in segClusters], dtype=np.float64))
        if len(anchors) >= 3:
            aIois = np.diff(anchors)
            mask = (aIois >= 0.45) & (aIois <= 2.30)
            if np.sum(mask) >= 2:
                midT = 0.5 * (anchors[:-1] + anchors[1:])
                localBpms = np.clip(60.0 / aIois[mask], bpmMin, 92.0)
                if len(localBpms) >= 3:
                    localBpms = median_filter(localBpms, size=3, mode="nearest")
                tAxis = np.arange(i0, i1, dtype=np.float64) / float(fps)
                return gaussian_filter1d(np.interp(tAxis, midT[mask], localBpms), sigma=min(55.0, max(5.0, nSeg * 0.05)))
    return np.full(nSeg, float(np.clip(clusterRateHz * 60.0, 42.0, 82.0)), dtype=np.float64)


def _detectSustainedAccelerando(
    clusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    regimeEndSec: float,
) -> bool:
    allT = np.array([c[0] for c in clusters if regimeStartSec <= c[0] < regimeEndSec], dtype=np.float64)
    spanEff = max(10.0, (regimeEndSec - regimeStartSec) - 10.0)
    tE0, tE1 = regimeStartSec, regimeStartSec + spanEff * 0.33
    tM1, tL1 = regimeStartSec + spanEff * 0.66, regimeStartSec + spanEff * 0.98
    if len(allT) < 32 or (tE1 - tE0) < 8.0 or (tL1 - tM1) < 8.0:
        return False
    rE = float(np.sum((allT >= tE0) & (allT < tE1))) / max(1.0, tE1 - tE0)
    rM = float(np.sum((allT >= tE1) & (allT < tM1))) / max(1.0, tM1 - tE1)
    rL = float(np.sum((allT >= tM1) & (allT < tL1))) / max(1.0, tL1 - tM1)
    return rE > 0.45 and (rL / rE) >= 1.35 and (rM / rE) >= 1.08 and (rL / max(0.25, rM)) >= 1.12


def _estimateBassPriorAndAccelerando(
    clusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    regimeEndSec: float,
) -> tuple[float, float, bool]:
    if not clusters:
        return 110.0, 0.65, True
    priorCenterBpm, priorSigmaOct = 110.0, 0.65
    bassT = np.array(
        [
            c[0]
            for c in clusters
            if regimeStartSec <= c[0] < regimeEndSec
            and (any(n.instrumentId == "piano_lh" for n in c[1]) or min(n.midiPitch for n in c[1]) <= 52)
        ],
        dtype=np.float64,
    )
    if len(bassT) >= 8:
        validB = np.diff(bassT)
        validB = validB[(validB >= 0.40) & (validB <= 1.35)]
        if len(validB) >= 5:
            medBBpm = 60.0 / float(np.median(validB))
            while medBBpm < 58.0:
                medBBpm *= 2.0
            while medBBpm > 150.0:
                medBBpm *= 0.5
            priorCenterBpm = medBBpm
            priorSigmaOct = 0.48 if len(validB) >= 24 else 0.58
    return priorCenterBpm, priorSigmaOct, _detectSustainedAccelerando(clusters, regimeStartSec, regimeEndSec)


def _scoreAcRow(
    ac: np.ndarray,
    W: int,
    bpms: np.ndarray,
    lags: np.ndarray,
    priorCenterBpm: float,
    hasSustainedAccelerando: bool,
) -> np.ndarray:
    row = np.zeros(len(bpms), dtype=np.float64)
    for bI, lag in enumerate(lags):
        if lag >= W:
            continue
        c1 = ac[lag]
        c2 = ac[2 * lag] if 2 * lag < int(0.75 * W) else 0.0
        c4 = ac[4 * lag] if 4 * lag < int(0.78 * W) else 0.0
        c3 = ac[3 * lag] if 3 * lag < int(0.78 * W) else 0.0
        val = (max(c1, 0.78 * c2) + 0.45 * c2 + 0.25 * c4) if (hasSustainedAccelerando and bpms[bI] >= 135.0) else (c1 + 0.38 * c2 + 0.20 * max(c3, c4))
        halfLag = lag // 2
        if bpms[bI] < 68.0 and halfLag >= 26 and ac[halfLag] > 0.55 * ac[lag]:
            val *= 0.45
        lag15 = int(round(1.5 * lag))
        if (not hasSustainedAccelerando) and bpms[bI] > 1.20 * priorCenterBpm and lag15 < W and ac[lag15] >= 0.55 * max(c1, 1e-6):
            val *= 0.45
        row[bI] = val
    return row


def _computeUnbiasedTempogram(
    useEnv: np.ndarray,
    nSeg: int,
    nSteps: int,
    hopTg: int,
    winTg: int,
    bpms: np.ndarray,
    lags: np.ndarray,
    priorCenterBpm: float,
    hasSustainedAccelerando: bool,
) -> np.ndarray:
    rawMat = np.zeros((nSteps, len(bpms)), dtype=np.float64)
    halfWin = winTg // 2
    for sIdx in range(nSteps):
        w0 = max(0, sIdx * hopTg - halfWin)
        w1 = min(nSeg, w0 + winTg)
        w0 = max(0, w1 - winTg)
        seg = useEnv[w0:w1]
        W = len(seg)
        if W < 40 or float(np.sum(seg)) < 1e-6:
            continue
        seg0 = seg - float(np.mean(seg))
        nFft = 1 << int(math.ceil(math.log2(2 * W)))
        spec = np.fft.rfft(seg0, n=nFft)
        acBiased = np.maximum(np.fft.irfft(spec * np.conj(spec), n=nFft)[:W], 0.0)
        if acBiased[0] <= 1e-9:
            continue
        overlap = np.maximum(0.35 * W, W - np.arange(W, dtype=np.float64))
        ac = np.clip((acBiased / overlap) / (acBiased[0] / float(W)), 0.0, 1.0)
        rawMat[sIdx] = _scoreAcRow(ac, W, bpms, lags, priorCenterBpm, hasSustainedAccelerando)
    return rawMat


def _refineSteadyPriorCenter(rawMat: np.ndarray, bpms: np.ndarray, priorCenterBpm: float) -> float:
    if rawMat.shape[0] < 8:
        return priorCenterBpm
    rowPeaks = np.max(rawMat, axis=1)
    strongRows = rowPeaks >= float(np.percentile(rowPeaks, 45))
    bandMask = (bpms >= max(62.0, priorCenterBpm * 0.68)) & (bpms <= min(138.0, priorCenterBpm * 1.22))
    if not (np.any(strongRows) and np.any(bandMask)):
        return priorCenterBpm
    perRowBest = [
        float(bpms[int(np.argmax(rawMat[sI] * bandMask))])
        for sI in np.where(strongRows)[0]
        if float(np.max(rawMat[sI] * bandMask)) > 1e-6
    ]
    return float(np.median(perRowBest)) if perRowBest else priorCenterBpm


def _collectWithinHandIois(
    clusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    regimeEndSec: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    byInst: dict[str, list[NoteEvent]] = {}
    for tC, grp in clusters:
        if regimeStartSec <= tC < regimeEndSec:
            for n in grp:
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


def _sparseCadenceLocalBpm(
    allCtReg: np.ndarray,
    tC: float,
    refBeatSec: float,
    priorCenterBpm: float,
) -> float:
    winCt = allCtReg[(allCtReg >= tC - 1.9) & (allCtReg <= tC + 1.9)]
    if len(winCt) < 2:
        return priorCenterBpm * 0.58
    cadPts = [float(winCt[0])]
    for xT in winCt[1:]:
        if float(xT) - cadPts[-1] >= 0.30:
            cadPts.append(float(xT))
    if len(cadPts) < 2:
        return priorCenterBpm * 0.62
    cadDts = np.diff(np.array(cadPts, dtype=np.float64))
    folded = [(dV * 0.5 if dV >= 2.15 * refBeatSec else dV) for dV in cadDts]
    return float(np.clip(60.0 / float(np.median(folded)), priorCenterBpm * 0.54, priorCenterBpm * 0.92))


def _estimateMotorSubdivisionClock(
    clusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    regimeEndSec: float,
    nSteps: int,
    hopTg: int,
    fps: int,
    priorCenterBpm: float,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Pillar A (Sprint 5): Self-calibrating within-hand motor subdivision clock."""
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
    if abs(rawM - bestM) / float(bestM) > 0.14:
        return defaultCenter, isSparseCadence, False

    refBeatSec = 60.0 / max(30.0, priorCenterBpm)
    halfBarW = max(0.75, min(1.15, 2.0 * refBeatSec))
    tSteps = regimeStartSec + (np.arange(nSteps, dtype=np.float64) * hopTg) / float(fps)
    fastMask = (pd >= 0.62 * medFast) & (pd <= 1.55 * medFast)
    ptFast, pdFast = pt[fastMask], pd[fastMask]
    fastCounts1bar = np.array(
        [int(np.sum((ptFast >= tC - halfBarW) & (ptFast <= tC + halfBarW))) for tC in tSteps], dtype=np.int32
    )
    nzFc = fastCounts1bar[fastCounts1bar > 0]
    sparseFcThr = max(4, int(round(0.32 * (float(np.percentile(nzFc, 65)) if len(nzFc) else 12.0))))

    allCtReg = np.array([c[0] for c in clusters if regimeStartSec <= c[0] < regimeEndSec], dtype=np.float64)
    rawMotor = np.full(nSteps, np.nan, dtype=np.float64)
    loM, hiM = priorCenterBpm * 0.78, priorCenterBpm * 1.10
    for sIdx, tC in enumerate(tSteps):
        if fastCounts1bar[sIdx] >= sparseFcThr:
            sf = pdFast[(ptFast >= tC - 1.50) & (ptFast <= tC + 1.50)]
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
        smM = gaussian_filter1d(interpM, sigma=1.8, mode="nearest")
        interpM = np.where(isSparseCadence, np.minimum(interpM, smM), smM)
    return interpM, isSparseCadence, True


def _buildTempogramScoreMatrix(
    rawMat: np.ndarray,
    bpms: np.ndarray,
    logBpms: np.ndarray,
    motorCenter: np.ndarray,
    isSparseCadence: np.ndarray,
    priorCenterBpm: float,
    priorSigmaOct: float,
    hasSustainedAccelerando: bool,
    hasMotorClock: bool,
) -> np.ndarray:
    nSteps, nBins = rawMat.shape
    scoreMat = np.zeros((nSteps, nBins), dtype=np.float64)
    loRubato, hiRubato = priorCenterBpm * 0.76, priorCenterBpm * 1.12
    wPrior = 0.78 if hasMotorClock else 0.60

    for sIdx in range(nSteps):
        if hasSustainedAccelerando:
            dist = np.abs(logBpms - math.log2(priorCenterBpm))
            priorLogS = np.exp(-0.5 * (np.where((bpms >= min(priorCenterBpm, 95.0)) & (bpms <= 198.0), 0.35 * dist, dist) / priorSigmaOct) ** 2)
        elif hasMotorClock:
            pMotor = np.exp(-0.5 * (np.abs(logBpms - math.log2(float(motorCenter[sIdx]))) / 0.11) ** 2)
            loEff = (priorCenterBpm * 0.54) if isSparseCadence[sIdx] else loRubato
            priorLogS = np.where((bpms < loEff) | (bpms > hiRubato), pMotor * 0.12, pMotor)
        else:
            d = np.abs(logBpms - math.log2(priorCenterBpm))
            dist = np.where((bpms >= loRubato) & (bpms <= hiRubato), 0.28 * d, np.where(bpms > hiRubato, 3.20 * d, 2.60 * d))
            priorLogS = np.exp(-0.5 * (dist / priorSigmaOct) ** 2)

        row = rawMat[sIdx] * ((1.0 - wPrior) + wPrior * priorLogS)
        rowMax = float(np.max(row))
        if rowMax <= 1e-9:
            scoreMat[sIdx] = 0.55 * priorLogS
        elif hasMotorClock and isSparseCadence[sIdx]:
            scoreMat[sIdx] = 0.25 * (row / rowMax) + 0.75 * priorLogS
        else:
            conf = min(1.0, float(np.max(rawMat[sIdx])) / 0.45)
            scoreMat[sIdx] = (row / rowMax) * conf + (1.0 - conf) * 0.55 * priorLogS
    return scoreMat


def _viterbiTempoPath(
    scoreMat: np.ndarray,
    bpms: np.ndarray,
    logBpms: np.ndarray,
    isSparseCadence: np.ndarray,
    hasSustainedAccelerando: bool,
    hasMotorClock: bool,
) -> np.ndarray:
    nSteps, nBins = scoreMat.shape
    dp = np.zeros((nSteps, nBins), dtype=np.float64)
    back = np.zeros((nSteps, nBins), dtype=np.int32)
    dp[0] = scoreMat[0]

    diffOct = logBpms[:, None] - logBpms[None, :]
    stepCap = 0.045 if hasSustainedAccelerando else 0.065
    transPen = np.where(np.abs(diffOct) > stepCap, 1e6, (450.0 if hasSustainedAccelerando else 200.0) * (diffOct**2))
    cadTransPen = np.where(np.abs(diffOct) > 0.25, 1e6, 32.0 * (diffOct**2))

    for sIdx in range(1, nSteps):
        useCad = hasMotorClock and (bool(isSparseCadence[sIdx]) or bool(isSparseCadence[sIdx - 1]))
        cand = dp[sIdx - 1][:, None] - (cadTransPen if useCad else transPen)
        bestPrev = np.argmax(cand, axis=0)
        dp[sIdx] = scoreMat[sIdx] + cand[bestPrev, np.arange(nBins)]
        back[sIdx] = bestPrev

    path = np.zeros(nSteps, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for sIdx in range(nSteps - 2, -1, -1):
        path[sIdx] = back[sIdx + 1, path[sIdx + 1]]

    bpmSteps = bpms[path]
    if len(bpmSteps) >= 5:
        smSteps = gaussian_filter1d(bpmSteps, sigma=2.5)
        bpmSteps = np.where(isSparseCadence, np.minimum(bpmSteps, smSteps), smSteps) if (hasMotorClock and np.any(isSparseCadence)) else smSteps
    return bpmSteps


def _estimateRegimeTempoCurve(
    envMain: np.ndarray,
    envBass: np.ndarray,
    regimeStartSec: float,
    regimeEndSec: float,
    clusterRateHz: float,
    clusters: list[tuple[float, list[NoteEvent]]],
    fps: int = 100,
    bpmMin: float = 36.0,
    bpmMax: float = 220.0,
    envHarm: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate smooth time-varying BPM trajectory `bpm_curve[f]` across one macro-regime."""
    i0 = max(0, int(round(regimeStartSec * fps)))
    i1 = min(len(envMain), int(round(regimeEndSec * fps)))
    nSeg = max(1, i1 - i0)
    if clusterRateHz < 2.2:
        return _estimateSparseRegimeCurve(clusters, regimeStartSec, regimeEndSec, clusterRateHz, i0, i1, nSeg, fps, bpmMin)

    if clusterRateHz >= 4.5:
        useEnv = (0.74 * envBass[i0:i1] + 0.26 * envHarm[i0:i1]) if (envHarm is not None and len(envHarm) >= i1) else envBass[i0:i1]
    else:
        useEnv = envMain[i0:i1]
    if (nSeg / float(fps)) < 3.0 or float(np.max(useEnv)) < 1e-6:
        return np.full(nSeg, 110.0, dtype=np.float64)

    hopTg = max(1, int(round(0.25 * fps)))
    winTg = min(nSeg, int(round(6.0 * fps)))
    nSteps = max(1, 1 + (nSeg - 1) // hopTg)
    bpms = np.geomspace(bpmMin, bpmMax, 92)
    lags = np.round(fps * 60.0 / bpms).astype(int)

    priorCenterBpm, priorSigmaOct, hasAccel = _estimateBassPriorAndAccelerando(clusters, regimeStartSec, regimeEndSec)
    rawMat = _computeUnbiasedTempogram(useEnv, nSeg, nSteps, hopTg, winTg, bpms, lags, priorCenterBpm, hasAccel)
    if not hasAccel:
        priorCenterBpm = _refineSteadyPriorCenter(rawMat, bpms, priorCenterBpm)

    if not hasAccel and clusters:
        motorCenter, isSparseCadence, hasMotorClock = _estimateMotorSubdivisionClock(
            clusters, regimeStartSec, regimeEndSec, nSteps, hopTg, fps, priorCenterBpm
        )
    else:
        motorCenter = np.full(nSteps, priorCenterBpm, dtype=np.float64)
        isSparseCadence = np.zeros(nSteps, dtype=bool)
        hasMotorClock = False

    logBpms = np.log2(bpms)
    scoreMat = _buildTempogramScoreMatrix(
        rawMat, bpms, logBpms, motorCenter, isSparseCadence, priorCenterBpm, priorSigmaOct, hasAccel, hasMotorClock
    )
    bpmSteps = _viterbiTempoPath(scoreMat, bpms, logBpms, isSparseCadence, hasAccel, hasMotorClock)
    return np.interp(np.arange(nSeg, dtype=np.float64), np.arange(nSteps, dtype=np.float64) * hopTg, bpmSteps)
