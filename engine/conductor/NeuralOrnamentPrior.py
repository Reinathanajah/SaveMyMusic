"""Pure-NumPy zero-alloc folded-BN Dilated-TCN ornament & cadenza prior (`E-H4`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from engine.Config import DATA_DIR
from engine.coupled.DomainFusionContract import calibrateLogitToLlr
from engine.Schema import NoteEvent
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

DEFAULT_ORNAMENT_PRIOR_MODEL_PATH: Path = DATA_DIR / "models" / "edge_heads" / "ornament_cadenza_tcn_v2.npz"
ORNAMENT_PRIOR_FEATURE_DIM: int = 20
ORNAMENT_PRIOR_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
_ORNAMENT_NUM_CLASSES: int = 6
_DEFAULT_ORNAMENT_LOG_PRIORS: tuple[float, ...] = (
    math.log(0.976),
    math.log(0.005),
    math.log(0.003),
    math.log(0.004),
    math.log(0.007),
    math.log(0.005),
)


@dataclass(frozen=True, slots=True)
class DilatedTcnOrnamentWeights:
    stemWeightT: np.ndarray
    stemBias: np.ndarray
    blocks: tuple[TcnBlockWeights, ...]
    headWeightT: np.ndarray
    headBias: np.ndarray
    temperature: float
    logClassPriors: tuple[float, ...] | None = None


_ORNAMENT_WEIGHT_CACHE: dict[tuple[str, int, int], DilatedTcnOrnamentWeights] = {}


def _stageBasicArrays(
    notes: Sequence[NoteEvent], stages: Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(stages)
    onsets = [0.0] * n
    minPitches = [0.0] * n
    maxPitches = [0.0] * n
    maxVels = [0.0] * n
    cardinalities = [1.0] * n
    stagePitches: list[tuple[int, ...]] = []
    for k, st in enumerate(stages):
        if len(st) == 1:
            nd = notes[st[0]]
            p0 = int(nd.midiPitch)
            onsets[k] = float(nd.onsetSec)
            minPitches[k] = float(p0)
            maxPitches[k] = float(p0)
            maxVels[k] = float(nd.velocity)
            stagePitches.append((p0,))
        else:
            ps = tuple(int(notes[i].midiPitch) for i in st)
            stagePitches.append(ps)
            onsets[k] = min(float(notes[i].onsetSec) for i in st)
            minPitches[k] = float(min(ps))
            maxPitches[k] = float(max(ps))
            maxVels[k] = float(max(int(notes[i].velocity) for i in st))
            cardinalities[k] = float(len(st))
    minSteps = [24.0] * n
    for k in range(n - 1):
        pa = stagePitches[k]
        pb = stagePitches[k + 1]
        if len(pa) == 1 and len(pb) == 1:
            minSteps[k] = float(abs(pa[0] - pb[0]))
        else:
            minSteps[k] = float(min(abs(a - b) for a in pa for b in pb))
    return (
        np.asarray(onsets, dtype=np.float64),
        np.asarray(minPitches, dtype=np.float64),
        np.asarray(maxPitches, dtype=np.float64),
        np.asarray(maxVels, dtype=np.float64),
        np.asarray(cardinalities, dtype=np.float64),
        np.asarray(minSteps, dtype=np.float64),
    )


def _localSpbVector(onsets: np.ndarray, beatTimesSec: Sequence[float], fallbackSpb: float) -> np.ndarray:
    fb = max(0.15, float(fallbackSpb))
    if len(beatTimesSec) < 2:
        return np.full(onsets.shape[0], fb, dtype=np.float64)
    bts = np.asarray(beatTimesSec, dtype=np.float64)
    idx = np.clip(np.searchsorted(bts, onsets, side="right") - 1, 0, len(bts) - 2)
    dts = bts[idx + 1] - bts[idx]
    return np.where((dts >= 0.15) & (dts <= 2.5), dts, fb)


def _barDensityArrays(onsets: np.ndarray, spbs: np.ndarray, bounds: Sequence[tuple[int, float, float]]) -> tuple[np.ndarray, np.ndarray]:
    n = int(onsets.shape[0])
    if not bounds or n == 0:
        return np.ones(n, dtype=np.float64), np.full(n, 2.0, dtype=np.float64)
    ends = np.asarray([float(b[2]) - 0.015 for b in bounds], dtype=np.float64)
    barDurs = np.maximum(0.25, np.asarray([float(b[2]) - float(b[1]) for b in bounds], dtype=np.float64))
    bIdx = np.clip(np.searchsorted(ends, onsets, side="right"), 0, len(bounds) - 1)
    counts = np.bincount(bIdx, minlength=len(bounds)).astype(np.float64)
    medSpb = float(np.median(spbs)) if spbs.size else 0.5
    barSpb = np.where(counts > 0.0, np.bincount(bIdx, weights=spbs, minlength=len(bounds)) / np.maximum(1.0, counts), medSpb)
    barDens = counts / np.maximum(1.0, barDurs / np.maximum(0.15, barSpb))
    pos = barDens[counts > 0]
    medDens = float(np.median(pos)) if pos.size else 2.0
    densAtStage = barDens[bIdx]
    return densAtStage / max(1.0, medDens), densAtStage


def _windowContourAndIoi(pMax: np.ndarray, dtNext: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(pMax.shape[0])
    w9 = np.lib.stride_tricks.sliding_window_view(np.pad(pMax, 4, mode="edge"), 9)
    spanArr = w9.max(axis=1) - w9.min(axis=1)
    sWin = np.lib.stride_tricks.sliding_window_view(
        np.pad(np.sign(np.diff(pMax)), (4, 4), mode="constant") if n > 1 else np.zeros(8), 8
    )[:n]
    prevS = np.zeros(n)
    turns = np.zeros(n)
    nzCnt = np.zeros(n)
    for j in range(8):
        col = sWin[:, j]
        nz = col != 0.0
        turns += (nz & (prevS != 0.0) & (col * prevS < 0.0))
        nzCnt += nz
        prevS = np.where(nz, col, prevS)
    turnRate = np.where(nzCnt >= 2.0, turns / np.maximum(1.0, nzCnt - 1.0), 0.0)
    clean = np.where((dtNext > 0.012) & (dtNext < 2.0), dtNext, np.nan)
    w13 = np.sort(np.lib.stride_tricks.sliding_window_view(np.pad(clean, 6, mode="constant", constant_values=np.nan), 13), axis=1)
    cnt = np.sum(~np.isnan(w13), axis=1)
    rows = np.arange(n)
    locIoi = np.where(cnt > 0, 0.5 * (w13[rows, np.maximum(0, (cnt - 1) // 2)] + w13[rows, np.maximum(0, cnt // 2)]), 0.25)
    return turnRate, spanArr, locIoi


def extractOrnamentStageFeatures(
    notes: Sequence[NoteEvent], stages: Sequence[Sequence[int]],
    beatTimesSec: Sequence[float], bounds: Sequence[tuple[int, float, float]], fallbackSpb: float,
) -> np.ndarray:
    """Extract 20 pedal-duration-invariant inter-onset features `[S, 20]` (float32)."""
    n = len(stages)
    if n == 0:
        return np.zeros((0, ORNAMENT_PRIOR_FEATURE_DIM), dtype=np.float32)
    onsets, pMin, pMax, vMax, cards, minStepNext = _stageBasicArrays(notes, stages)
    spbs = _localSpbVector(onsets, beatTimesSec, fallbackSpb)
    dtNext = np.full(n, 2.0)
    dtPrev = np.full(n, 2.0)
    dtNext2 = np.full(n, 2.0)
    dpNext = np.zeros(n)
    dpPrev = np.zeros(n)
    velNext = np.zeros(n)
    nxtCards = np.ones(n)
    if n > 1:
        diffs = np.maximum(0.0, np.diff(onsets))
        dp = np.diff(pMax)
        dtNext[:-1] = diffs
        dtPrev[1:] = diffs
        dpNext[:-1] = dp
        dpPrev[1:] = dp
        velNext[:-1] = vMax[:-1] - vMax[1:]
        nxtCards[:-1] = cards[1:]
    if n > 2:
        dtNext2[:-2] = dtNext[1:-1]
    turnRate, spanArr, locIoi = _windowContourAndIoi(pMax, dtNext)
    densRatio, barDens = _barDensityArrays(onsets, spbs, bounds)
    feats = np.zeros((n, ORNAMENT_PRIOR_FEATURE_DIM), dtype=np.float32)
    feats[:, 0] = np.clip(dtNext / spbs, 0.0, 2.5)
    feats[:, 1] = np.clip(np.log1p(dtNext / 0.025) / 3.5, 0.0, 2.0)
    feats[:, 2] = np.clip(dtPrev / spbs, 0.0, 2.5)
    feats[:, 3] = np.clip(np.log1p(dtPrev / 0.025) / 3.5, 0.0, 2.0)
    feats[:, 4] = np.clip(np.log((dtNext + 0.01) / (locIoi + 0.01)) / 2.5, -2.0, 2.0)
    feats[:, 5] = np.clip(np.log((dtPrev + 0.01) / (locIoi + 0.01)) / 2.5, -2.0, 2.0)
    feats[:, 6] = np.clip(np.log((dtNext2 + 0.01) / (dtNext + 0.01)) / 2.5, -2.0, 2.0)
    feats[:, 7] = np.clip(dpNext / 12.0, -3.0, 3.0)
    feats[:, 8] = np.clip(minStepNext / 12.0, 0.0, 3.0)
    feats[:, 9] = ((minStepNext >= 1.0) & (minStepNext <= 2.0)).astype(np.float32)
    feats[:, 10] = np.clip(dpPrev / 12.0, -3.0, 3.0)
    feats[:, 11] = np.where(dpPrev * dpNext > 0.0, 1.0, np.where(dpPrev * dpNext < 0.0, -1.0, 0.0))
    feats[:, 12] = np.minimum(1.0, (cards - 1.0) / 4.0)
    feats[:, 13] = np.minimum(1.0, (nxtCards - 1.0) / 4.0)
    feats[:, 14] = np.clip(velNext / 40.0, -2.0, 2.0)
    feats[:, 15] = np.clip((pMin - 60.0) / 24.0, -2.0, 2.0)
    feats[:, 16] = np.clip(densRatio / 3.0, 0.0, 2.0)
    feats[:, 17] = np.clip(barDens / 12.0, 0.0, 2.0)
    feats[:, 18] = np.clip(turnRate, 0.0, 1.0)
    feats[:, 19] = np.clip(spanArr / 24.0, 0.0, 2.5)
    return feats


def loadNeuralOrnamentPrior(
    modelPath: Path | None = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
) -> DilatedTcnOrnamentWeights | None:
    """Load cached folded-BN Ornament & Cadenza TCN `.npz` weights; None disables, missing path fails loud."""
    if modelPath is None:
        return None
    path = Path(modelPath)
    if not path.is_file():
        raise FileNotFoundError(f"OrnamentTCN weights not found: {path}")
    cacheKey = cacheKeyForPath(path)
    if cacheKey in _ORNAMENT_WEIGHT_CACHE:
        return _ORNAMENT_WEIGHT_CACHE[cacheKey]
    tensors, meta = readTcnArtifact(path)
    dilations = parseDilationsMeta(meta, ORNAMENT_PRIOR_DILATIONS)
    temp = parsePositiveMeta(meta, "temperature", "1.0", 0.05)
    stemW = requireTcnTensor(tensors, "stem.weight", 2)
    stemB = requireTcnTensor(tensors, "stem.bias", 1)
    headW = requireTcnTensor(tensors, "head.weight", 2)
    headB = requireTcnTensor(tensors, "head.bias", 1)
    if stemW.shape[1] != ORNAMENT_PRIOR_FEATURE_DIM or headW.shape[0] != _ORNAMENT_NUM_CLASSES:
        raise ValueError(f"Bad OrnamentTCN dims: stem={stemW.shape}, head={headW.shape}")
    lpRaw = meta.get("log_class_priors", "").strip()
    logPriors: tuple[float, ...] | None = None
    if lpRaw:
        vals = [float(t.strip()) for t in lpRaw.split(",") if t.strip()]
        if len(vals) != _ORNAMENT_NUM_CLASSES or not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Invalid OrnamentTCN metadata 'log_class_priors': {lpRaw!r}")
        logPriors = tuple(vals)
    loaded = DilatedTcnOrnamentWeights(
        np.ascontiguousarray(stemW.T), np.ascontiguousarray(stemB), loadTcnBlocks(tensors, dilations),
        np.ascontiguousarray(headW.T), np.ascontiguousarray(headB), temp, logPriors,
    )
    _ORNAMENT_WEIGHT_CACHE[cacheKey] = loaded
    return loaded


def predictOrnamentPosteriors(
    notes: Sequence[NoteEvent], stages: Sequence[Sequence[int]], beatTimesSec: Sequence[float],
    bounds: Sequence[tuple[int, float, float]], fallbackSpb: float,
    *, weights: DilatedTcnOrnamentWeights | None = None, modelPath: Path | None = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
) -> np.ndarray | None:
    """Return calibrated `[S, 6]` probabilities over `(normal, grace, arp, cadenza, trill_osc, mordent_turn)` or None."""
    w = weights if weights is not None else loadNeuralOrnamentPrior(modelPath)
    if w is None or not stages:
        return None
    h = forwardTcnHidden(extractOrnamentStageFeatures(notes, stages, beatTimesSec, bounds, fallbackSpb), w.stemWeightT, w.stemBias, w.blocks, headName="ornament")
    logits = np.clip((h @ w.headWeightT + w.headBias).astype(np.float64) / w.temperature, -30.0, 30.0)
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs /= np.sum(probs, axis=1, keepdims=True)
    return probs


def resolveOrnamentLogPriors(modelPath: Path | None = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH) -> tuple[float, ...]:
    w = loadNeuralOrnamentPrior(modelPath)
    return w.logClassPriors if (w is not None and w.logClassPriors is not None) else _DEFAULT_ORNAMENT_LOG_PRIORS


def ornamentStageUnaryBias(
    probs: np.ndarray | None, stageIdx: int, classIdx: int, *, logClassPriors: Sequence[float] | None = None,
) -> float:
    """Bounded pure Bayes-factor unary adjustment in `[-0.35, +0.35]`."""
    if probs is None:
        return 0.0
    if not (0 <= stageIdx < int(probs.shape[0])):
        raise ValueError(f"stageIdx {stageIdx} out of bounds for probs shape {probs.shape}")
    if logClassPriors is None:
        priors: Sequence[float] = _DEFAULT_ORNAMENT_LOG_PRIORS
    elif len(logClassPriors) == _ORNAMENT_NUM_CLASSES:
        priors = logClassPriors
    else:
        raise ValueError(f"Expected {_ORNAMENT_NUM_CLASSES} logClassPriors, got {len(logClassPriors)}")
    pCls = float(np.clip(probs[stageIdx, classIdx], 1e-6, 1.0 - 1e-6))
    pNorm = float(np.clip(probs[stageIdx, 0], 1e-6, 1.0 - 1e-6))
    bfLlr = calibrateLogitToLlr(math.log(pCls), math.log(pNorm), 1.0, float(priors[classIdx]), float(priors[0]))
    return float(np.clip(0.12 * bfLlr, -0.35, 0.35))


def isRegularMetronomicRun(stageOnsets: Sequence[float], idx: int, spb: float) -> bool:
    """Regularity guard: veto acciaccatura inside >=4-note uniform rhythmic runs (`CV(IOI) < 0.18`)."""
    n = len(stageOnsets)
    if n < 4 or idx < 0 or idx + 1 >= n:
        return False
    fastCap = min(0.18, 0.42 * max(0.15, float(spb)))
    lo = idx
    while lo > 0 and (float(stageOnsets[lo]) - float(stageOnsets[lo - 1])) <= fastCap:
        lo -= 1
    hi = idx + 1
    while hi + 1 < n and (float(stageOnsets[hi + 1]) - float(stageOnsets[hi])) <= fastCap:
        hi += 1
    if (hi - lo + 1) < 4:
        return False
    iois = np.diff(np.asarray(stageOnsets[lo : hi + 1], dtype=np.float64))
    meanIoi = float(np.mean(iois))
    return meanIoi > 1e-4 and (float(np.std(iois)) / meanIoi) < 0.18
