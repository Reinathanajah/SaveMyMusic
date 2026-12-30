"""Pure-NumPy zero-alloc folded-BN Dilated-TCN piano hand-split prior inference."""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open

from engine.Config import DATA_DIR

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
_MAX_POLY_LOOKBACK: int = 40
_JEFFREYS_LOG_BF_MIN: float = math.log(3.0)


@dataclass(frozen=True, slots=True)
class TcnBlockWeights:
    dilation: int
    dwW0: np.ndarray
    dwW1: np.ndarray
    dwW2: np.ndarray
    dwBias: np.ndarray
    pwWeightT: np.ndarray
    pwBias: np.ndarray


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
    p32: np.ndarray, clusterIds: np.ndarray,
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
        cMin, cMax = float(np.min(ps)), float(np.max(ps))
        sz = min(1.0, float(m - 1) / 7.0)
        sp = min(3.0, (cMax - cMin) / 24.0)
        for i in idxs:
            pi = float(p32[i])
            sb = int(np.sum(ps < pi - 0.5))
            tc = int(np.sum(np.abs(ps - pi) <= 0.5))
            sizeNorm[i] = sz
            rankInCl[i] = float(sb + 0.5 * (tc - 1)) / float(m - 1)
            diffMin[i] = min(3.0, (pi - cMin) / 12.0)
            diffMax[i] = min(3.0, (cMax - pi) / 12.0)
            spanNorm[i] = sp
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
    denom = np.maximum(1, effM - 1).astype(np.float32)
    rankInCl = np.where(effM > 1, (strictBelow + 0.5 * (tieCount - 1)) / denom, 0.5).astype(np.float32)
    sizeNorm = np.minimum(1.0, (m - 1).astype(np.float32) / 7.0)
    diffMin = np.where(m > 1, np.minimum(3.0, (p32 - cMin) / 12.0), 0.0).astype(np.float32)
    diffMax = np.where(m > 1, np.minimum(3.0, (cMax - p32) / 12.0), 0.0).astype(np.float32)
    spanNorm = np.where(m > 1, np.minimum(3.0, (cMax - cMin) / 24.0), 0.0).astype(np.float32)
    return sizeNorm, rankInCl, diffMin, diffMax, spanNorm


def _computeActivePolyphonyFeatures(
    pitches: np.ndarray,
    onsets: np.ndarray,
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(N log K) active-interval sweep tracking arbitrarily long bass pedal-points without lookback truncation."""
    n = int(pitches.shape[0])
    if n <= 1:
        z = np.zeros(n, dtype=np.float32)
        return z, z, z, z
    distMin = np.zeros(n, dtype=np.float32)
    distMax = np.zeros(n, dtype=np.float32)
    cntBelow = np.zeros(n, dtype=np.float32)
    cntAbove = np.zeros(n, dtype=np.float32)
    activeHeap: list[tuple[float, float]] = []
    actCounts: dict[float, int] = {}
    for i in range(n):
        thr = float(onsets[i]) + 0.015
        while activeHeap and activeHeap[0][0] <= thr:
            _, oldP = heapq.heappop(activeHeap)
            rem = actCounts.get(oldP, 0) - 1
            if rem <= 0:
                actCounts.pop(oldP, None)
            else:
                actCounts[oldP] = rem
        pi = float(pitches[i])
        if actCounts:
            pLo = min(pi, min(actCounts))
            pHi = max(pi, max(actCounts))
            blw = sum(c for ap, c in actCounts.items() if ap < pi - 0.5)
            abv = sum(c for ap, c in actCounts.items() if ap > pi + 0.5)
            distMin[i] = min(3.0, (pi - pLo) / 12.0)
            distMax[i] = min(3.0, (pHi - pi) / 12.0)
            cntBelow[i] = min(1.0, float(blw) / 4.0)
            cntAbove[i] = min(1.0, float(abv) / 4.0)
        offI = float(offsets[i])
        if offI > thr:
            heapq.heappush(activeHeap, (offI, pi))
            actCounts[pi] = actCounts.get(pi, 0) + 1
    return distMin, distMax, cntBelow, cntAbove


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
    phraseOff = np.clip((p - pMean) / 12.0, -3.0, 3.0).astype(np.float32)
    phraseZ = np.clip((p - pMean) / (pStd + 6.0), -3.0, 3.0).astype(np.float32)

    rLo = np.searchsorted(on, on - _RHYTHM_HALF_WIN_SEC, side="left")
    rHi = np.searchsorted(on, on + _RHYTHM_HALF_WIN_SEC, side="right")
    rCnt = np.maximum(1, rHi - rLo).astype(np.float64)
    csDur = np.concatenate(([0.0], np.cumsum(dur)))
    clampedIoi = np.minimum(2.0, dtPrev)
    csIoi = np.concatenate(([0.0], np.cumsum(clampedIoi)))
    locDur = (csDur[rHi] - csDur[rLo]) / rCnt
    locIoi = (csIoi[rHi] - csIoi[rLo]) / rCnt
    relDur = np.clip(np.log((dur + 0.02) / (locDur + 0.02)) / 3.0, -1.5, 1.5).astype(np.float32)
    relIoi = np.clip(np.log((clampedIoi + 0.015) / (locIoi + 0.015)) / 3.0, -1.5, 1.5).astype(np.float32)
    return phraseOff, phraseZ, relDur, relIoi


def _computeSmoothRegisterFeatures(
    p: np.ndarray, on: np.ndarray, csP: np.ndarray, csP2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rLo = np.searchsorted(on, on - _RHYTHM_HALF_WIN_SEC, side="left")
    rHi = np.searchsorted(on, on + _RHYTHM_HALF_WIN_SEC, side="right")
    rCnt = np.maximum(1, rHi - rLo).astype(np.float64)
    rMean = (csP[rHi] - csP[rLo]) / rCnt
    rStd = np.sqrt(np.maximum(0.0, (csP2[rHi] - csP2[rLo]) / rCnt - rMean * rMean))
    relTanh = np.tanh((p - rMean) / 8.0).astype(np.float32)
    z = np.clip((p - rMean) / np.maximum(4.0, rStd), -12.0, 12.0)
    relPct = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
    return relTanh, relPct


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

    dtPrev = np.empty(n, dtype=np.float64)
    dtNext = np.empty(n, dtype=np.float64)
    dtPrev[0] = 0.5
    dtNext[-1] = 0.5
    if n > 1:
        diffs = np.maximum(0.0, np.diff(on))
        dtPrev[1:] = diffs
        dtNext[:-1] = diffs
    dur = np.clip(off - on, 0.02, 4.0)
    feats[:, 3] = (np.log1p(np.minimum(2.0, dtPrev) / 0.05) / 3.7).astype(np.float32)
    feats[:, 4] = (np.log1p(np.minimum(2.0, dtNext) / 0.05) / 3.7).astype(np.float32)
    feats[:, 5] = (np.log1p(dur / 0.10) / 3.7).astype(np.float32)

    if n > 1:
        dp = np.diff(p) / 12.0
        feats[1:, 6] = np.clip(dp, -3.0, 3.0).astype(np.float32)
        feats[:-1, 7] = np.clip(dp, -3.0, 3.0).astype(np.float32)

    effWin = min(float(clusterWindowSec), 0.08 * max(0.12, float(localSpb))) if localSpb is not None else float(clusterWindowSec)
    feats[:, 8], feats[:, 9], feats[:, 10], feats[:, 11], feats[:, 12] = _computeClusterFeatures(
        p, on, effWin, chordClusterIds=chordClusterIds,
    )

    loIdx = np.searchsorted(on, on - _CONTEXT_HALF_WIN_SEC, side="left")
    hiIdx = np.searchsorted(on, on + _CONTEXT_HALF_WIN_SEC, side="right")
    cnt = np.maximum(1, hiIdx - loIdx).astype(np.float64)
    csP = np.concatenate(([0.0], np.cumsum(p)))
    csP2 = np.concatenate(([0.0], np.cumsum(p * p)))
    if int(featureVersion) >= 2:
        feats[:, 1], feats[:, 2] = _computeSmoothRegisterFeatures(p, on, csP, csP2)
    locMean = (csP[hiIdx] - csP[loIdx]) / cnt
    locVar = np.maximum(0.0, (csP2[hiIdx] - csP2[loIdx]) / cnt - locMean * locMean)
    feats[:, 13] = np.clip((p - locMean) / 12.0, -3.0, 3.0).astype(np.float32)
    feats[:, 14] = np.minimum(2.0, np.sqrt(locVar) / 12.0).astype(np.float32)
    feats[:, 15] = (np.log1p(cnt / (2.0 * _CONTEXT_HALF_WIN_SEC)) / 4.0).astype(np.float32)
    feats[:, 16], feats[:, 17], feats[:, 18], feats[:, 19] = _computeActivePolyphonyFeatures(p, on, off)
    feats[:, 20], feats[:, 21], feats[:, 22], feats[:, 23] = _computePhraseContextFeatures(
        p, on, dur, dtPrev, csP, csP2,
    )
    return feats


def _forwardDilatedTcnLogits(feats: np.ndarray, weights: DilatedTcnHandWeights) -> np.ndarray:
    n = int(feats.shape[0])
    zero = np.float32(0.0)
    h = feats @ weights.stemWeightT
    h += weights.stemBias
    np.maximum(h, zero, out=h)
    z = np.empty_like(h)
    tmp = np.empty_like(h)
    for blk in weights.blocks:
        np.multiply(h, blk.dwW1, out=z)
        z += blk.dwBias
        d = blk.dilation
        if d < n:
            np.multiply(h[:-d], blk.dwW0, out=tmp[:-d])
            z[d:] += tmp[:-d]
            np.multiply(h[d:], blk.dwW2, out=tmp[:-d])
            z[:-d] += tmp[:-d]
        np.maximum(z, zero, out=z)
        np.matmul(z, blk.pwWeightT, out=tmp)
        tmp += blk.pwBias
        h += tmp
    return (h @ weights.headWeightT + weights.headBias).reshape(-1).astype(np.float64)


def _requireTensor(reader: safe_open, key: str, expectedNdim: int) -> np.ndarray:
    arr = np.asarray(reader.get_tensor(key), dtype=np.float32)
    if arr.ndim != expectedNdim or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Invalid TCN tensor '{key}': shape={arr.shape}, expected ndim={expectedNdim}")
    return arr


def _loadTcnBlocks(reader: safe_open, dilations: tuple[int, ...]) -> tuple[TcnBlockWeights, ...]:
    blocks: list[TcnBlockWeights] = []
    for idx, dil in enumerate(dilations):
        dwW = _requireTensor(reader, f"blocks.{idx}.dw.weight", 3)[:, 0, :]
        dwB = _requireTensor(reader, f"blocks.{idx}.dw.bias", 1)
        pwW = _requireTensor(reader, f"blocks.{idx}.pw.weight", 3)[:, :, 0]
        pwB = _requireTensor(reader, f"blocks.{idx}.pw.bias", 1)
        blocks.append(
            TcnBlockWeights(
                dilation=dil,
                dwW0=np.ascontiguousarray(dwW[:, 0]),
                dwW1=np.ascontiguousarray(dwW[:, 1]),
                dwW2=np.ascontiguousarray(dwW[:, 2]),
                dwBias=np.ascontiguousarray(dwB),
                pwWeightT=np.ascontiguousarray(pwW.T),
                pwBias=np.ascontiguousarray(pwB),
            )
        )
    return tuple(blocks)


def _parsePositiveMeta(meta: dict[str, str], key: str, defaultVal: str, minVal: float) -> float:
    val = float(meta.get(key, defaultVal))
    if not (math.isfinite(val) and val >= minVal):
        raise ValueError(f"Invalid TCN metadata '{key}': {val!r}")
    return val


def loadNeuralHandPrior(modelPath: Path | None = None) -> DilatedTcnHandWeights | None:
    """Load cached calibrated folded-BN Dilated-TCN weights; return None if absent, fail loud on corruption."""
    path = Path(modelPath) if modelPath is not None else DEFAULT_HAND_PRIOR_MODEL_PATH
    if not path.is_file():
        return None
    st = path.stat()
    cacheKey = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    cached = _WEIGHT_CACHE.get(cacheKey)
    if cached is not None:
        return cached
    with safe_open(str(path), framework="numpy") as reader:
        meta = reader.metadata() or {}
        dilRaw = meta.get("dilations", ",".join(str(d) for d in HAND_PRIOR_DILATIONS))
        dilations = tuple(int(tok.strip()) for tok in dilRaw.split(",") if tok.strip())
        temperature = _parsePositiveMeta(meta, "temperature", "1.0", 0.05)
        defaultLambda = _parsePositiveMeta(meta, "default_lambda", "1.8", 0.0)
        featureVersion = int(meta.get("feature_version", "1"))
        stemW = _requireTensor(reader, "stem.weight", 2)
        stemB = _requireTensor(reader, "stem.bias", 1)
        if stemW.shape[1] != HAND_PRIOR_FEATURE_DIM:
            raise ValueError(f"Expected {HAND_PRIOR_FEATURE_DIM} input features, got {stemW.shape[1]}")
        blocks = _loadTcnBlocks(reader, dilations)
        headW = _requireTensor(reader, "head.weight", 2)
        headB = _requireTensor(reader, "head.bias", 1)
    loaded = DilatedTcnHandWeights(
        stemWeightT=np.ascontiguousarray(stemW.T),
        stemBias=np.ascontiguousarray(stemB),
        blocks=blocks,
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
    """Return calibrated `(P(RH | ctx) in [0.02, 0.98], defaultLambda)` or None when model file is absent."""
    w = weights if weights is not None else loadNeuralHandPrior(modelPath)
    if w is None:
        return None
    feats = extractNoteHandFeatures(
        pitches, onsets, offsets, clusterWindowSec=clusterWindowSec, featureVersion=w.featureVersion,
        chordClusterIds=chordClusterIds, localSpb=localSpb,
    )
    if feats.shape[0] == 0:
        return np.zeros(0, dtype=np.float64), w.defaultLambda
    scaledLogits = np.clip(_forwardDilatedTcnLogits(feats, w) / w.temperature, -40.0, 40.0)
    probs = 1.0 / (1.0 + np.exp(-scaledLogits))
    return np.clip(probs, HAND_PRIOR_PROB_MIN, HAND_PRIOR_PROB_MAX), w.defaultLambda


def clusterNeuralPriorCosts(clusterProbs: np.ndarray, lam: float) -> np.ndarray:
    """Compute `[m + 1]` Jeffreys log-Bayes-factor soft-thresholded split costs `k in 0..m` in O(m) time."""
    p = np.clip(np.asarray(clusterProbs, dtype=np.float64), HAND_PRIOR_PROB_MIN, HAND_PRIOR_PROB_MAX)
    m = int(p.shape[0])
    if lam <= 0.0 or m == 0:
        return np.zeros(m + 1, dtype=np.float64)
    llr = np.log(p / (1.0 - p))
    shrunk = np.sign(llr) * np.maximum(0.0, np.abs(llr) - _JEFFREYS_LOG_BF_MIN)
    penLh = np.maximum(0.0, shrunk)
    penRh = np.maximum(0.0, -shrunk)
    prefLh = np.concatenate(([0.0], np.cumsum(penLh)))
    suffRh = np.concatenate((np.cumsum(penRh[::-1])[::-1], [0.0]))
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
