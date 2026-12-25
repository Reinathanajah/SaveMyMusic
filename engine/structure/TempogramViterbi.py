from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from engine.Schema import NoteEvent
from engine.structure.OnsetEnvelopes import _clusterNoteOnsets, _coalesceSparseBeatAnchors


def _nonRedNotes(grp: list[NoteEvent]) -> list[NoteEvent]:
    return [n for n in grp if not getattr(n, "isAdvisoryRedNote", False)]


def _estimateSparseRegimeCurve(
    clusters: list[tuple[float, list[NoteEvent]]], regimeStartSec: float, regimeEndSec: float,
    clusterRateHz: float, i0: int, i1: int, nSeg: int, fps: int, bpmMin: float, bpmMax: float = 220.0,
) -> np.ndarray:
    segClusters = [
        c for c in clusters
        if regimeStartSec - 0.05 <= c[0] < regimeEndSec - 0.05 and _nonRedNotes(c[1])
    ]
    if len(segClusters) >= 3:
        anchors, _ = _coalesceSparseBeatAnchors(np.array([c[0] for c in segClusters], dtype=np.float64))
        if len(anchors) >= 3:
            aIois = np.diff(anchors)
            ioiLo = 60.0 / max(bpmMin, bpmMax)
            ioiHi = 60.0 / max(20.0, bpmMin)
            mask = (aIois >= ioiLo) & (aIois <= ioiHi)
            if np.sum(mask) >= 2:
                midT = 0.5 * (anchors[:-1] + anchors[1:])
                localBpms = np.clip(60.0 / aIois[mask], bpmMin, bpmMax)
                if len(localBpms) >= 3:
                    localBpms = median_filter(localBpms, size=3, mode="nearest")
                tAxis = (i0 + np.arange(nSeg, dtype=np.float64)) / float(fps)
                sigma = min(55.0 * (fps / 100.0), max(5.0 * (fps / 100.0), nSeg * 0.05))
                return gaussian_filter1d(np.interp(tAxis, midT[mask], localBpms), sigma=sigma, mode="nearest")
    return np.full(nSeg, float(np.clip(clusterRateHz * 60.0, bpmMin, bpmMax)), dtype=np.float64)


def _isContinuousRateRamp(rates: np.ndarray) -> bool:
    """Distinguish true continuous accelerando from piecewise-constant Theme & Variations subdivision jumps."""
    if len(rates) < 6 or rates[0] <= 0.40 or (rates[-1] / rates[0]) < 1.35:
        return False
    adjUp = int(np.sum(rates[1:] >= 1.025 * rates[:-1]))
    withinThirdUp = sum(1 for g in range(3) if rates[2 * g + 1] >= 1.02 * rates[2 * g])
    return adjUp >= 4 and withinThirdUp >= 2


def _hasSteadyBassIoi(clean: list[tuple[float, list[NoteEvent]]]) -> bool:
    bassList = [
        t for t, grp in clean
        if any(n.instrumentId == "piano_lh" and n.midiPitch <= 72 for n in grp) or min(n.midiPitch for n in grp) <= 52
    ]
    if len(bassList) < 12:
        return False
    bassT = np.sort(np.array(bassList, dtype=np.float64))
    half = len(bassT) // 2
    eIoi = np.diff(bassT[:half])
    lIoi = np.diff(bassT[half:])
    eIoi = eIoi[(eIoi >= 0.25) & (eIoi <= 2.0)]
    lIoi = lIoi[(lIoi >= 0.25) & (lIoi <= 2.0)]
    return len(eIoi) >= 4 and len(lIoi) >= 4 and (float(np.median(eIoi)) / max(1e-4, float(np.median(lIoi)))) < 1.18


def _detectSustainedAccelerando(
    clusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    regimeEndSec: float,
) -> bool:
    clean = [(t, grp) for t, grp in ((c[0], _nonRedNotes(c[1])) for c in clusters if regimeStartSec <= c[0] < regimeEndSec) if grp]
    span = regimeEndSec - regimeStartSec
    if len(clean) < 24 or span < 15.0 or _hasSteadyBassIoi(clean):
        return False
    allT = np.sort(np.array([t for t, _ in clean], dtype=np.float64))
    edges = np.linspace(regimeStartSec, regimeEndSec, 7)
    counts = np.diff(np.searchsorted(allT, edges, side="left"))
    return _isContinuousRateRamp(counts.astype(np.float64) / max(1.0, span / 6.0))


def _estimateBassPriorAndAccelerando(
    clusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    regimeEndSec: float,
    bpmMin: float = 36.0,
    bpmMax: float = 220.0,
) -> tuple[float, float, bool]:
    if not clusters:
        return 110.0, 0.65, False
    priorCenterBpm, priorSigmaOct = 110.0, 0.65
    bassList: list[float] = []
    for tC, grp in clusters:
        if not (regimeStartSec <= tC < regimeEndSec):
            continue
        cleanGrp = _nonRedNotes(grp)
        if not cleanGrp:
            continue
        if any(n.instrumentId == "piano_lh" and n.midiPitch <= 72 for n in cleanGrp) or min(
            n.midiPitch for n in cleanGrp
        ) <= 52:
            bassList.append(tC)
    bassT = np.sort(np.array(bassList, dtype=np.float64))
    if len(bassT) >= 8:
        validB = np.diff(bassT)
        ioiLo = max(0.28, 60.0 / bpmMax)
        ioiHi = min(1.75, 60.0 / max(20.0, bpmMin))
        validB = validB[(validB >= ioiLo) & (validB <= ioiHi)]
        if len(validB) >= 5:
            medBBpm = 60.0 / float(np.median(validB))
            while medBBpm < bpmMin:
                medBBpm *= 2.0
            while medBBpm > bpmMax:
                medBBpm *= 0.5
            priorCenterBpm = medBBpm
            priorSigmaOct = 0.48 if len(validB) >= 24 else 0.58
    return priorCenterBpm, priorSigmaOct, _detectSustainedAccelerando(clusters, regimeStartSec, regimeEndSec)


def _sampleAcMultiple(ac: np.ndarray, lags: np.ndarray, mult: int, limit: int) -> np.ndarray:
    idx = mult * lags
    ok = (lags >= 1) & (idx < limit)
    return np.where(ok, ac[np.where(ok, idx, 0)], 0.0)


def _scoreAcRow(
    ac: np.ndarray,
    W: int,
    bpms: np.ndarray,
    lags: np.ndarray,
    priorCenterBpm: float,
    hasSustainedAccelerando: bool,
) -> np.ndarray:
    valid = (lags >= 1) & (lags < W)
    safeL = np.where(valid, lags, 0)
    c1 = np.where(valid, ac[safeL], 0.0)
    c2 = _sampleAcMultiple(ac, lags, 2, int(0.75 * W))
    c3 = _sampleAcMultiple(ac, lags, 3, int(0.78 * W))
    c4 = _sampleAcMultiple(ac, lags, 4, int(0.78 * W))

    baseVal = c1 + 0.38 * c2 + 0.20 * np.maximum(c3, c4)
    if hasSustainedAccelerando:
        accelVal = np.maximum(c1, 0.78 * c2) + 0.45 * c2 + 0.25 * c4
        val = np.where(bpms >= 135.0, accelVal, baseVal)
    else:
        val = baseVal

    halfL = lags // 2
    subCut = min(68.0, 0.78 * priorCenterBpm)
    halfOk = valid & (bpms < subCut) & (halfL >= 2) & (halfL < W)
    halfAc = np.where(halfOk, ac[np.where(halfOk, halfL, 0)], 0.0)
    val = np.where(halfOk & (halfAc > 0.55 * c1), val * 0.45, val)

    if not hasSustainedAccelerando:
        lag15 = np.rint(1.5 * lags).astype(int)
        l15Ok = valid & (bpms > 1.20 * priorCenterBpm) & (lag15 < W)
        ac15 = np.where(l15Ok, ac[np.where(l15Ok, lag15, 0)], 0.0)
        val = np.where(l15Ok & (ac15 >= 0.55 * np.maximum(c1, 1e-6)), val * 0.45, val)
    return np.where(valid, val, 0.0)


def _buildTempoGrid(
    bpmMin: float,
    bpmMax: float,
    fps: int,
    nBins: int = 92,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly increasing BPM bins with deduplicated integer lags (0 lag collisions)."""
    rawBpms = np.geomspace(bpmMin, bpmMax, nBins)
    rawLags = np.rint(float(fps) * 60.0 / rawBpms).astype(int)
    uniqueLags = np.unique(rawLags[rawLags >= 2])[::-1]
    if uniqueLags.size == 0:
        return rawBpms, np.maximum(1, rawLags)
    exactBpms = np.clip(float(fps) * 60.0 / uniqueLags.astype(np.float64), bpmMin, bpmMax)
    return exactBpms, uniqueLags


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
    fps: int = 100,
) -> np.ndarray:
    rawMat = np.zeros((nSteps, len(bpms)), dtype=np.float64)
    halfWin = winTg // 2
    minW = max(16, int(round(0.40 * float(fps))))
    for sIdx in range(nSteps):
        center = sIdx * hopTg
        w0 = max(0, center - halfWin)
        w1 = min(nSeg, center + halfWin)
        seg = useEnv[w0:w1]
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
        if fps > 100:
            ac = gaussian_filter1d(ac, sigma=0.008 * float(fps), mode="nearest")
        rawMat[sIdx] = _scoreAcRow(ac, W, bpms, lags, priorCenterBpm, hasSustainedAccelerando)
    return rawMat


def _refineSteadyPriorCenter(rawMat: np.ndarray, bpms: np.ndarray, priorCenterBpm: float) -> float:
    if rawMat.shape[0] < 8:
        return priorCenterBpm
    rowPeaks = np.max(rawMat, axis=1)
    strongRows = rowPeaks >= float(np.percentile(rowPeaks, 45))
    bpmLo, bpmHi = float(bpms[0]), float(bpms[-1])
    bandMask = (bpms >= max(bpmLo, priorCenterBpm * 0.72)) & (bpms <= min(bpmHi, priorCenterBpm * 1.22))
    if not (np.any(strongRows) and np.any(bandMask)):
        return priorCenterBpm
    perRowBest = [
        float(bpms[int(np.argmax(rawMat[sI] * bandMask))])
        for sI in np.where(strongRows)[0]
        if float(np.max(rawMat[sI] * bandMask)) > 1e-6
    ]
    return float(np.median(perRowBest)) if perRowBest else priorCenterBpm


def _detectAudioTempogramAccelerando(rawMat: np.ndarray, bpms: np.ndarray) -> tuple[bool, float]:
    """Detect genuine sustained audio-only accelerando (e.g., Mountain King) from tempogram slices."""
    nSteps = rawMat.shape[0]
    if nSteps < 36:
        return False, 110.0
    bandMask = (bpms >= 60.0) & (bpms <= 205.0)
    if not np.any(bandMask):
        return False, 110.0
    masked = rawMat * bandMask[None, :]
    rowPeak = np.max(masked, axis=1)
    thr = max(1e-6, float(np.percentile(rowPeak, 25)))
    edges = np.linspace(0, nSteps, 7, dtype=int)
    sliceBpms = np.zeros(6, dtype=np.float64)
    for k in range(6):
        sub = masked[edges[k] : edges[k + 1]]
        subPk = rowPeak[edges[k] : edges[k + 1]]
        good = subPk >= thr
        if not np.any(good):
            return False, 110.0
        bK = float(np.median(bpms[np.argmax(sub[good], axis=1)]))
        sliceBpms[k] = 2.0 * bK if (k > 0 and bK < 0.72 * sliceBpms[k - 1] and 2.0 * bK <= 210.0) else bK
    return _isContinuousRateRamp(sliceBpms / 60.0), float(sliceBpms[0])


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
    rawDts = np.diff(winCt)
    sparseDts = rawDts[rawDts >= minGap]
    if len(sparseDts) >= 2:
        cadDts = sparseDts
    else:
        cadPts = [float(winCt[0])]
        for xT in winCt[1:]:
            if float(xT) - cadPts[-1] >= minGap:
                cadPts.append(float(xT))
        if len(cadPts) < 2:
            return priorCenterBpm
        cadDts = np.diff(np.array(cadPts, dtype=np.float64))
    folded = [
        (float(dV) / bestD)
        if (dV >= 1.85 * refBeatSec and abs((float(dV) / bestD) - refBeatSec) <= 0.22 * refBeatSec)
        else float(dV)
        for dV in cadDts
        for bestD in (float(min((2, 3, 4), key=lambda d: abs((dV / float(d)) - refBeatSec))),)
    ]
    return float(np.clip(60.0 / float(np.median(folded)), priorCenterBpm * 0.54, priorCenterBpm * 1.02))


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
    if abs(rawM - bestM) / float(bestM) > 0.22:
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
    loRubato, hiRubato = priorCenterBpm * 0.72, priorCenterBpm * 1.24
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
    if nSteps == 0 or nBins == 0:
        return np.empty(0, dtype=np.float64)
    cleanScore = np.nan_to_num(np.asarray(scoreMat, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    dp = np.zeros((nSteps, nBins), dtype=np.float64)
    back = np.zeros((nSteps, nBins), dtype=np.int32)
    dp[0] = cleanScore[0]

    diffOct = logBpms[:, None] - logBpms[None, :]
    maxBinStep = float(np.max(np.diff(logBpms))) if nBins >= 2 else 0.05
    stepCap = max(0.085 if hasSustainedAccelerando else 0.065, 1.5 * maxBinStep)
    transPen = np.where(np.abs(diffOct) > stepCap, 1e6, (450.0 if hasSustainedAccelerando else 200.0) * (diffOct**2))
    cadTransPen = np.where(np.abs(diffOct) > max(0.25, stepCap), 1e6, 32.0 * (diffOct**2))

    for sIdx in range(1, nSteps):
        useCad = hasMotorClock and (bool(isSparseCadence[sIdx]) or bool(isSparseCadence[sIdx - 1]))
        cand = dp[sIdx - 1][:, None] - (cadTransPen if useCad else transPen)
        bestPrev = np.argmax(cand, axis=0)
        dp[sIdx] = cleanScore[sIdx] + cand[bestPrev, np.arange(nBins)]
        back[sIdx] = bestPrev

    path = np.zeros(nSteps, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for sIdx in range(nSteps - 2, -1, -1):
        path[sIdx] = back[sIdx + 1, path[sIdx + 1]]

    bpmSteps = bpms[path]
    if len(bpmSteps) >= 5:
        smSteps = gaussian_filter1d(bpmSteps, sigma=2.5, mode="nearest")
        bpmSteps = np.where(isSparseCadence, np.minimum(bpmSteps, smSteps), smSteps) if (hasMotorClock and np.any(isSparseCadence)) else smSteps
    return np.nan_to_num(bpmSteps, nan=float(np.median(bpms)))


def _validateRegimeArgs(
    regimeStartSec: float, regimeEndSec: float, fps: int, bpmMin: float, bpmMax: float
) -> int:
    if isinstance(fps, bool) or not isinstance(fps, (int, np.integer)) or int(fps) <= 0:
        raise ValueError(f"fps must be a positive int, got {fps!r}")
    for name, val in (("regimeStartSec", regimeStartSec), ("regimeEndSec", regimeEndSec), ("bpmMin", bpmMin), ("bpmMax", bpmMax)):
        if isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite, got {val!r}")
    if float(regimeEndSec) <= float(regimeStartSec):
        raise ValueError(f"regimeEndSec ({regimeEndSec}) must exceed regimeStartSec ({regimeStartSec})")
    if float(bpmMin) <= 0.0 or float(bpmMin) >= float(bpmMax):
        raise ValueError(f"Expected 0 < bpmMin < bpmMax, got ({bpmMin}, {bpmMax})")
    return int(fps)


def _selectRegimeEnv(
    envMain: np.ndarray,
    envBass: np.ndarray,
    envHarm: np.ndarray | None,
    regimeStartSec: float,
    regimeEndSec: float,
    rateHz: float,
    fpsInt: int,
) -> tuple[np.ndarray, int, int, int]:
    """Sanitize envelopes and extract the safe active slice for [regimeStartSec, regimeEndSec)."""
    eMain = np.nan_to_num(np.asarray(envMain, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    eBass = np.nan_to_num(np.asarray(envBass, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    i0 = max(0, int(round(regimeStartSec * fpsInt)))
    i1 = min(len(eMain), int(round(regimeEndSec * fpsInt)))
    nSeg = max(1, i1 - i0)
    if len(eMain) == 0 or i1 <= i0:
        return np.empty(0, dtype=np.float64), i0, i1, nSeg
    if rateHz >= 4.5 and len(eBass) >= i1:
        if envHarm is not None and len(envHarm) >= i1:
            eHarm = np.nan_to_num(np.asarray(envHarm, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            return 0.74 * eBass[i0:i1] + 0.26 * eHarm[i0:i1], i0, i1, nSeg
        return eBass[i0:i1], i0, i1, nSeg
    return eMain[i0:i1], i0, i1, nSeg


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
    """Estimate smooth time-varying BPM trajectory `bpmCurve[f]` across one macro-regime."""
    fpsInt = _validateRegimeArgs(regimeStartSec, regimeEndSec, fps, bpmMin, bpmMax)
    rateHz = float(clusterRateHz) if math.isfinite(float(clusterRateHz)) else 0.0
    useEnv, i0, i1, nSeg = _selectRegimeEnv(envMain, envBass, envHarm, regimeStartSec, regimeEndSec, rateHz, fpsInt)
    fallbackBpm = float(np.clip(110.0, bpmMin, bpmMax))
    if useEnv.size == 0:
        return np.full(nSeg, fallbackBpm, dtype=np.float64)
    if rateHz < 2.2 and clusters:
        return _estimateSparseRegimeCurve(clusters, regimeStartSec, regimeEndSec, rateHz, i0, i1, nSeg, fpsInt, bpmMin, bpmMax=bpmMax)
    if (nSeg / float(fpsInt)) < 3.0 or float(np.max(useEnv)) < 1e-6:
        return np.full(nSeg, fallbackBpm, dtype=np.float64)

    hopTg = max(1, int(round(0.25 * fpsInt)))
    winTg = min(nSeg, int(round(6.0 * fpsInt)))
    nSteps = max(1, 1 + (nSeg - 1) // hopTg)
    bpms, lags = _buildTempoGrid(bpmMin, bpmMax, fpsInt, nBins=92)
    priorCenterBpm, priorSigmaOct, hasAccel = _estimateBassPriorAndAccelerando(clusters, regimeStartSec, regimeEndSec, bpmMin=bpmMin, bpmMax=bpmMax)
    rawMat = _computeUnbiasedTempogram(useEnv, nSeg, nSteps, hopTg, winTg, bpms, lags, priorCenterBpm, hasAccel, fps=fpsInt)
    if (not clusters) and (not hasAccel):
        audioAccel, audioStartBpm = _detectAudioTempogramAccelerando(rawMat, bpms)
        if audioAccel:
            hasAccel, priorCenterBpm = True, audioStartBpm
            rawMat = _computeUnbiasedTempogram(useEnv, nSeg, nSteps, hopTg, winTg, bpms, lags, priorCenterBpm, True, fps=fpsInt)
    if not hasAccel:
        priorCenterBpm = _refineSteadyPriorCenter(rawMat, bpms, priorCenterBpm)

    if not hasAccel and clusters:
        motorCenter, isSparseCadence, hasMotorClock = _estimateMotorSubdivisionClock(clusters, regimeStartSec, regimeEndSec, nSteps, hopTg, fpsInt, priorCenterBpm)
    else:
        motorCenter, isSparseCadence, hasMotorClock = np.full(nSteps, priorCenterBpm, dtype=np.float64), np.zeros(nSteps, dtype=bool), False

    logBpms = np.log2(bpms)
    scoreMat = _buildTempogramScoreMatrix(rawMat, bpms, logBpms, motorCenter, isSparseCadence, priorCenterBpm, priorSigmaOct, hasAccel, hasMotorClock)
    bpmSteps = _viterbiTempoPath(scoreMat, bpms, logBpms, isSparseCadence, hasAccel, hasMotorClock)
    return np.interp(np.arange(nSeg, dtype=np.float64), np.arange(nSteps, dtype=np.float64) * hopTg, bpmSteps)
