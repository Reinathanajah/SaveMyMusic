"""Pure-NumPy zero-alloc folded-BN Dilated-TCN piano hand-split prior (`E-H1`)."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engine.Config import DATA_DIR
from engine.spectral.DilatedTcn import (
    TcnBlockWeights,
    cacheKeyForPath,
    forwardTcnHidden,
    loadTcnBlocks,
    parseDilationsMeta,
    parsePositiveMeta,
    readTcnArtifact,
    requireTcnTensor,
)

DEFAULT_HAND_PRIOR_MODEL_PATH: Path = DATA_DIR / "models" / "hand_split" / "piano_tcn_v1.safetensors"
HAND_PRIOR_FEATURE_DIM: int = 24
HAND_PRIOR_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
HAND_PRIOR_PROB_MIN: float = 0.02
HAND_PRIOR_PROB_MAX: float = 0.98
_CLUSTER_WIN_SEC: float = 0.035
_CONTEXT_HALF_WIN_SEC: float = 0.75
_PHRASE_HALF_WIN_SEC: float = 3.0
_RHYTHM_HALF_WIN_SEC: float = 1.5
_MAX_CLUSTER_SPAN: int = 24
_JEFFREYS_LOG_BF_MIN: float = math.log(3.0)


@dataclass(frozen=True, slots=True)
class DilatedTcnHandWeights:
    stemWeightT: np.ndarray
    stemBias: np.ndarray
    blocks: tuple[TcnBlockWeights, ...]
    headWeightT: np.ndarray
    headBias: np.ndarray
    temperature: float
    defaultLambda: float
    featureVersion: int = 1


_WEIGHT_CACHE: dict[tuple[str, int, int], DilatedTcnHandWeights] = {}


def _computeClusterFeaturesByIds(
    p32: np.ndarray,
    clusterIds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(p32.shape[0])
    sizeNorm = np.zeros(n, dtype=np.float32)
    rankInCl = np.full(n, 0.5, dtype=np.float32)
    diffMin = np.zeros(n, dtype=np.float32)
    diffMax = np.zeros(n, dtype=np.float32)
    spanNorm = np.zeros(n, dtype=np.float32)
    byCid: dict[int, list[int]] = {}
    for i, cid in enumerate(clusterIds):
        byCid.setdefault(int(cid), []).append(i)
    for idxs in byCid.values():
        m = len(idxs)
        if m <= 1:
            continue
        ps = p32[idxs]
        cMin = float(np.min(ps))
        cMax = float(np.max(ps))
        sz = min(1.0, float(m - 1) / 7.0)
        sp = min(3.0, (cMax - cMin) / 24.0)
        for i in idxs:
            pi = float(p32[i])
            sizeNorm[i] = sz
            spanNorm[i] = sp
            nBelow = int(np.sum(ps < pi - 0.5))
            nTie = int(np.sum(np.abs(ps - pi) <= 0.5))
            rankInCl[i] = float(nBelow + 0.5 * (nTie - 1)) / float(m - 1)
            diffMin[i] = min(3.0, (pi - cMin) / 12.0)
            diffMax[i] = min(3.0, (cMax - pi) / 12.0)
    return sizeNorm, rankInCl, diffMin, diffMax, spanNorm


def _computeClusterFeatures(
    pitches: np.ndarray,
    onsets: np.ndarray,
    clusterWindowSec: float,
    chordClusterIds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(pitches.shape[0])
    p32 = pitches.astype(np.float32, copy=False)
    if chordClusterIds is not None and len(chordClusterIds) == n and bool(np.all(chordClusterIds >= 0)):
        return _computeClusterFeaturesByIds(p32, chordClusterIds)
    halfWin = 0.5 * clusterWindowSec
    lo = np.searchsorted(onsets, onsets - halfWin, side="left")
    hi = np.searchsorted(onsets, onsets + halfWin, side="right")
    m = hi - lo
    maxW = min(int(np.max(m)), _MAX_CLUSTER_SPAN) if n > 0 else 1
    if maxW <= 1:
        z = np.zeros(n, dtype=np.float32)
        return z, np.full(n, 0.5, dtype=np.float32), z, z, z
    idx = lo[:, None] + np.arange(maxW, dtype=np.intp)[None, :]
    valid = idx < hi[:, None]
    winP = p32[np.minimum(idx, n - 1)]
    cMin = np.min(np.where(valid, winP, np.float32(1e6)), axis=1)
    cMax = np.max(np.where(valid, winP, np.float32(-1e6)), axis=1)
    strictBelow = np.sum(valid & (winP < p32[:, None] - np.float32(0.5)), axis=1)
    tieCount = np.sum(valid & (np.abs(winP - p32[:, None]) <= np.float32(0.5)), axis=1)
    effM = np.minimum(m, maxW)
    rankDenom = np.maximum(1, effM - 1).astype(np.float32)
    rankInCl = np.where(effM > 1, (strictBelow + 0.5 * (tieCount - 1)) / rankDenom, 0.5).astype(np.float32)
    return (
        np.minimum(1.0, (m - 1).astype(np.float32) / 7.0),
        rankInCl,
        np.where(m > 1, np.minimum(3.0, (p32 - cMin) / 12.0), 0.0).astype(np.float32),
        np.where(m > 1, np.minimum(3.0, (cMax - p32) / 12.0), 0.0).astype(np.float32),
        np.where(m > 1, np.minimum(3.0, (cMax - cMin) / 24.0), 0.0).astype(np.float32),
    )


def _computeActivePolyphonyFeatures(
    pitches: np.ndarray,
    onsets: np.ndarray,
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(pitches.shape[0])
    if n <= 1:
        z = np.zeros(n, dtype=np.float32)
        return z, z, z, z
    pList = pitches.tolist()
    onList = onsets.tolist()
    offList = offsets.tolist()
    dMin = [0.0] * n
    dMax = [0.0] * n
    cBel = [0.0] * n
    cAbv = [0.0] * n
    activeHeap: list[tuple[float, float]] = []
    actCounts: dict[float, int] = {}
    heappop = heapq.heappop
    heappush = heapq.heappush
    for i in range(n):
        thr = onList[i] + 0.015
        while activeHeap and activeHeap[0][0] <= thr:
            _, oldP = heappop(activeHeap)
            rem = actCounts[oldP] - 1
            if rem <= 0:
                del actCounts[oldP]
            else:
                actCounts[oldP] = rem
        pi = pList[i]
        if actCounts:
            loP = pi
            hiP = pi
            blw = 0
            abv = 0
            for ap, c in actCounts.items():
                if ap < loP:
                    loP = ap
                if ap > hiP:
                    hiP = ap
                if ap < pi - 0.5:
                    blw += c
                elif ap > pi + 0.5:
                    abv += c
            vLo = (pi - loP) * (1.0 / 12.0)
            vHi = (hiP - pi) * (1.0 / 12.0)
            dMin[i] = 3.0 if vLo > 3.0 else vLo
            dMax[i] = 3.0 if vHi > 3.0 else vHi
            cBel[i] = 1.0 if blw >= 4 else blw * 0.25
            cAbv[i] = 1.0 if abv >= 4 else abv * 0.25
        offI = offList[i]
        if offI > thr:
            heappush(activeHeap, (offI, pi))
            actCounts[pi] = actCounts.get(pi, 0) + 1
    return (
        np.asarray(dMin, dtype=np.float32),
        np.asarray(dMax, dtype=np.float32),
        np.asarray(cBel, dtype=np.float32),
        np.asarray(cAbv, dtype=np.float32),
    )


def _computePhraseContextFeatures(
    p: np.ndarray,
    on: np.ndarray,
    dur: np.ndarray,
    dtPrev: np.ndarray,
    csP: np.ndarray,
    csP2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pLo = np.searchsorted(on, on - _PHRASE_HALF_WIN_SEC, side="left")
    pHi = np.searchsorted(on, on + _PHRASE_HALF_WIN_SEC, side="right")
    pCnt = np.maximum(1, pHi - pLo).astype(np.float64)
    pMean = (csP[pHi] - csP[pLo]) / pCnt
    pStd = np.sqrt(np.maximum(0.0, (csP2[pHi] - csP2[pLo]) / pCnt - pMean * pMean))
    rLo = np.searchsorted(on, on - _RHYTHM_HALF_WIN_SEC, side="left")
    rHi = np.searchsorted(on, on + _RHYTHM_HALF_WIN_SEC, side="right")
    rCnt = np.maximum(1, rHi - rLo).astype(np.float64)
    csDur = np.concatenate(([0.0], np.cumsum(dur)))
    clampedIoi = np.minimum(2.0, dtPrev)
    csIoi = np.concatenate(([0.0], np.cumsum(clampedIoi)))
    locDur = np.maximum(0.0, (csDur[rHi] - csDur[rLo]) / rCnt)
    locIoi = np.maximum(0.0, (csIoi[rHi] - csIoi[rLo]) / rCnt)
    return (
        np.clip((p - pMean) / 12.0, -3.0, 3.0).astype(np.float32),
        np.clip((p - pMean) / (pStd + 6.0), -3.0, 3.0).astype(np.float32),
        np.clip(np.log((dur + 0.02) / (locDur + 0.02)) / 3.0, -1.5, 1.5).astype(np.float32),
        np.clip(np.log((clampedIoi + 0.015) / (locIoi + 0.015)) / 3.0, -1.5, 1.5).astype(np.float32),
    )


def _computeSmoothRegisterFeatures(
    p: np.ndarray,
    on: np.ndarray,
    csP: np.ndarray,
    csP2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rLo = np.searchsorted(on, on - _RHYTHM_HALF_WIN_SEC, side="left")
    rHi = np.searchsorted(on, on + _RHYTHM_HALF_WIN_SEC, side="right")
    rCnt = np.maximum(1, rHi - rLo).astype(np.float64)
    rMean = (csP[rHi] - csP[rLo]) / rCnt
    rStd = np.sqrt(np.maximum(0.0, (csP2[rHi] - csP2[rLo]) / rCnt - rMean * rMean))
    z = np.clip((p - rMean) / np.maximum(4.0, rStd), -12.0, 12.0)
    return np.tanh((p - rMean) / 8.0).astype(np.float32), (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def extractNoteHandFeatures(
    pitches: np.ndarray,
    onsets: np.ndarray,
    offsets: np.ndarray,
    clusterWindowSec: float = _CLUSTER_WIN_SEC,
    featureVersion: int = 1,
    chordClusterIds: np.ndarray | None = None,
    localSpb: float | None = None,
) -> np.ndarray:
    """Extract 24 tempo- and key-invariant float32 features `[N, 24]` for notes sorted by `(onset, pitch)`."""
    p = np.asarray(pitches, dtype=np.float64)
    on = np.asarray(onsets, dtype=np.float64)
    off = np.asarray(offsets, dtype=np.float64)
    n = int(p.shape[0])
    if p.ndim != 1 or on.shape != (n,) or off.shape != (n,):
        raise ValueError(f"Expected 1D arrays of equal length, got {p.shape}, {on.shape}, {off.shape}")
    if n == 0:
        return np.zeros((0, HAND_PRIOR_FEATURE_DIM), dtype=np.float32)
    if not (bool(np.all(np.isfinite(p))) and bool(np.all(np.isfinite(on))) and bool(np.all(np.isfinite(off)))):
        raise ValueError("extractNoteHandFeatures received non-finite values")
    feats = np.zeros((n, HAND_PRIOR_FEATURE_DIM), dtype=np.float32)
    feats[:, 0] = ((p - 60.0) / 24.0).astype(np.float32)
    if int(featureVersion) < 2:
        feats[:, 1] = (p < 60.0).astype(np.float32)
        feats[:, 2] = (p >= 60.0).astype(np.float32)
    dtPrev = np.full(n, 0.5, dtype=np.float64)
    dtNext = np.full(n, 0.5, dtype=np.float64)
    if n > 1:
        diffs = np.maximum(0.0, np.diff(on))
        dtPrev[1:] = diffs
        dtNext[:-1] = diffs
        dp = np.clip(np.diff(p) / 12.0, -3.0, 3.0).astype(np.float32)
        feats[1:, 6] = dp
        feats[:-1, 7] = dp
    dur = np.clip(off - on, 0.02, 4.0)
    feats[:, 3] = (np.log1p(np.minimum(2.0, dtPrev) / 0.05) / 3.7).astype(np.float32)
    feats[:, 4] = (np.log1p(np.minimum(2.0, dtNext) / 0.05) / 3.7).astype(np.float32)
    feats[:, 5] = (np.log1p(dur / 0.10) / 3.7).astype(np.float32)
    if localSpb is not None:
        effWin = min(float(clusterWindowSec), 0.08 * max(0.12, float(localSpb)))
    else:
        effWin = float(clusterWindowSec)
    cSz, cRk, cDMin, cDMax, cSp = _computeClusterFeatures(p, on, effWin, chordClusterIds=chordClusterIds)
    feats[:, 8] = cSz
    feats[:, 9] = cRk
    feats[:, 10] = cDMin
    feats[:, 11] = cDMax
    feats[:, 12] = cSp
    loIdx = np.searchsorted(on, on - _CONTEXT_HALF_WIN_SEC, side="left")
    hiIdx = np.searchsorted(on, on + _CONTEXT_HALF_WIN_SEC, side="right")
    cnt = np.maximum(1, hiIdx - loIdx).astype(np.float64)
    csP = np.concatenate(([0.0], np.cumsum(p)))
    csP2 = np.concatenate(([0.0], np.cumsum(p * p)))
    if int(featureVersion) >= 2:
        regTanh, regSig = _computeSmoothRegisterFeatures(p, on, csP, csP2)
        feats[:, 1] = regTanh
        feats[:, 2] = regSig
    locMean = (csP[hiIdx] - csP[loIdx]) / cnt
    locVar = np.maximum(0.0, (csP2[hiIdx] - csP2[loIdx]) / cnt - locMean * locMean)
    feats[:, 13] = np.clip((p - locMean) / 12.0, -3.0, 3.0)
    feats[:, 14] = np.minimum(2.0, np.sqrt(locVar) / 12.0)
    feats[:, 15] = np.log1p(cnt / (2.0 * _CONTEXT_HALF_WIN_SEC)) / 4.0
    apDMin, apDMax, apBel, apAbv = _computeActivePolyphonyFeatures(p, on, off)
    feats[:, 16] = apDMin
    feats[:, 17] = apDMax
    feats[:, 18] = apBel
    feats[:, 19] = apAbv
    phMean, phZ, phDur, phIoi = _computePhraseContextFeatures(p, on, dur, dtPrev, csP, csP2)
    feats[:, 20] = phMean
    feats[:, 21] = phZ
    feats[:, 22] = phDur
    feats[:, 23] = phIoi
    return feats


def loadNeuralHandPrior(modelPath: Path | None = None) -> DilatedTcnHandWeights | None:
    """Load cached calibrated folded-BN Dilated-TCN hand-split weights; fail loud if missing."""
    path = Path(modelPath) if modelPath is not None else DEFAULT_HAND_PRIOR_MODEL_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Hand-split TCN weights not found: {path}")
    cacheKey = cacheKeyForPath(path)
    if cacheKey in _WEIGHT_CACHE:
        return _WEIGHT_CACHE[cacheKey]
    tensors, meta = readTcnArtifact(path)
    dilations = parseDilationsMeta(meta, HAND_PRIOR_DILATIONS)
    temperature = parsePositiveMeta(meta, "temperature", "1.0", 0.05)
    defaultLambda = parsePositiveMeta(meta, "default_lambda", "1.8", 0.0)
    featureVersion = int(meta.get("feature_version", "1"))
    stemW = requireTcnTensor(tensors, "stem.weight", 2)
    stemB = requireTcnTensor(tensors, "stem.bias", 1)
    headW = requireTcnTensor(tensors, "head.weight", 2)
    headB = requireTcnTensor(tensors, "head.bias", 1)
    if stemW.shape[1] != HAND_PRIOR_FEATURE_DIM:
        raise ValueError(f"Expected {HAND_PRIOR_FEATURE_DIM} input features, got {stemW.shape[1]}")
    loaded = DilatedTcnHandWeights(
        stemWeightT=np.ascontiguousarray(stemW.T),
        stemBias=np.ascontiguousarray(stemB),
        blocks=loadTcnBlocks(tensors, dilations),
        headWeightT=np.ascontiguousarray(headW.T),
        headBias=np.ascontiguousarray(headB),
        temperature=temperature,
        defaultLambda=defaultLambda,
        featureVersion=featureVersion,
    )
    _WEIGHT_CACHE[cacheKey] = loaded
    return loaded


def predictRightHandProbs(
    pitches: np.ndarray,
    onsets: np.ndarray,
    offsets: np.ndarray,
    *,
    weights: DilatedTcnHandWeights | None = None,
    modelPath: Path | None = None,
    clusterWindowSec: float = _CLUSTER_WIN_SEC,
    chordClusterIds: np.ndarray | None = None,
    localSpb: float | None = None,
) -> tuple[np.ndarray, float] | None:
    """Return calibrated `(P(RH | ctx) in [0.02, 0.98], defaultLambda)` or None when absent."""
    w = weights if weights is not None else loadNeuralHandPrior(modelPath)
    if w is None:
        return None
    feats = extractNoteHandFeatures(
        pitches,
        onsets,
        offsets,
        clusterWindowSec=clusterWindowSec,
        featureVersion=w.featureVersion,
        chordClusterIds=chordClusterIds,
        localSpb=localSpb,
    )
    if feats.shape[0] == 0:
        return np.zeros(0, dtype=np.float64), w.defaultLambda
    h = forwardTcnHidden(feats, w.stemWeightT, w.stemBias, w.blocks, headName="hand")
    logits = (h @ w.headWeightT + w.headBias).reshape(-1).astype(np.float64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits / w.temperature, -40.0, 40.0)))
    return np.clip(probs, HAND_PRIOR_PROB_MIN, HAND_PRIOR_PROB_MAX), w.defaultLambda


def clusterNeuralPriorCosts(clusterProbs: np.ndarray, lam: float) -> np.ndarray:
    """Compute `[m + 1]` Jeffreys log-Bayes-factor soft-thresholded split costs `k in 0..m` in O(m) time."""
    p = np.clip(np.asarray(clusterProbs, dtype=np.float64), HAND_PRIOR_PROB_MIN, HAND_PRIOR_PROB_MAX)
    m = int(p.shape[0])
    if lam <= 0.0 or m == 0:
        return np.zeros(m + 1, dtype=np.float64)
    llr = np.log(p / (1.0 - p))
    shrunk = np.sign(llr) * np.maximum(0.0, np.abs(llr) - _JEFFREYS_LOG_BF_MIN)
    prefLh = np.concatenate(([0.0], np.cumsum(np.maximum(0.0, shrunk))))
    suffRh = np.concatenate((np.cumsum(np.maximum(0.0, -shrunk)[::-1])[::-1], [0.0]))
    return float(lam) * (prefLh + suffRh)


__all__ = [
    "DEFAULT_HAND_PRIOR_MODEL_PATH",
    "DilatedTcnHandWeights",
    "HAND_PRIOR_DILATIONS",
    "HAND_PRIOR_FEATURE_DIM",
    "HAND_PRIOR_PROB_MAX",
    "HAND_PRIOR_PROB_MIN",
    "TcnBlockWeights",
    "clusterNeuralPriorCosts",
    "extractNoteHandFeatures",
    "loadNeuralHandPrior",
    "predictRightHandProbs",
]
