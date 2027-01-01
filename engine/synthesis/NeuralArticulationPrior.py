"""Pure-NumPy zero-alloc folded-BN Dilated-TCN Articulation, Marcato & Slur-Phrase Prior (`E-H8`)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from engine.Config import DATA_DIR
from engine.coupled.DomainFusionContract import calibrateLogitToLlr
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

DEFAULT_ARTICULATION_PRIOR_MODEL_PATH: Path = DATA_DIR / "models" / "edge_heads" / "articulation_slur_tcn_v1.npz"
ART_PRIOR_FEATURE_DIM: int = 20
ART_PRIOR_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
ART_CLASSES: tuple[str, ...] = ("none", "staccato", "staccatissimo", "tenuto", "accent", "strong_accent")
SLUR_CLASSES: tuple[str, ...] = ("outside", "inside", "start")
_ART_NUM_CLASSES: int = len(ART_CLASSES)
_SLUR_NUM_CLASSES: int = len(SLUR_CLASSES)
_DEFAULT_ART_LOG_PRIORS: tuple[float, ...] = (
    math.log(0.76), math.log(0.11), math.log(0.015), math.log(0.045), math.log(0.055), math.log(0.015),
)
_DEFAULT_SLUR_LOG_PRIORS: tuple[float, ...] = (math.log(0.50), math.log(0.40), math.log(0.10))


@dataclass(frozen=True, slots=True)
class DilatedTcnArticulationWeights:
    stemWeightT: np.ndarray
    stemBias: np.ndarray
    blocks: tuple[TcnBlockWeights, ...]
    artHeadWeightT: np.ndarray
    artHeadBias: np.ndarray
    slurHeadWeightT: np.ndarray
    slurHeadBias: np.ndarray
    artTemperature: float
    slurTemperature: float
    artLogPriors: tuple[float, ...]
    slurLogPriors: tuple[float, ...]


_ART_WEIGHT_CACHE: dict[tuple[str, int, int], DilatedTcnArticulationWeights] = {}


def _rollingMedian(arr: np.ndarray, halfWin: int, fallback: float) -> np.ndarray:
    n = int(arr.shape[0])
    w = 2 * halfWin + 1
    clean = np.where(np.isfinite(arr) & (arr > 0.0), arr, np.nan)
    padded = np.pad(clean, halfWin, mode="constant", constant_values=np.nan)
    views = np.sort(np.lib.stride_tricks.sliding_window_view(padded, w), axis=1)
    cnt = np.sum(~np.isnan(views), axis=1)
    rows = np.arange(n)
    lo = views[rows, np.maximum(0, (cnt - 1) // 2)]
    hi = views[rows, np.maximum(0, cnt // 2)]
    return np.where(cnt > 0, 0.5 * (lo + hi), fallback)


def _rollingVelMedAndMad(vels: np.ndarray, halfWin: int = 4) -> tuple[np.ndarray, np.ndarray]:
    n = int(vels.shape[0])
    w = 2 * halfWin + 1
    padded = np.pad(vels.astype(np.float64), halfWin, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, w)
    med = np.median(win, axis=1)
    mad = np.median(np.abs(win - med[:, None]), axis=1)
    return med, mad


def extractClusterArticulationFeatures(
    onsets: np.ndarray,
    durs: np.ndarray,
    pitches: np.ndarray,
    vels: np.ndarray,
    cards: np.ndarray,
    sustainFlags: np.ndarray,
    beatPhases: np.ndarray,
    spbs: np.ndarray,
) -> np.ndarray:
    """Extract `[N, 20]` tempo- and key-invariant float32 features per onset cluster."""
    on = np.asarray(onsets, dtype=np.float64)
    du = np.maximum(0.015, np.asarray(durs, dtype=np.float64))
    p = np.asarray(pitches, dtype=np.float64)
    v = np.asarray(vels, dtype=np.float64)
    c = np.maximum(1.0, np.asarray(cards, dtype=np.float64))
    sus = np.asarray(sustainFlags, dtype=np.float64)
    bp = np.asarray(beatPhases, dtype=np.float64)
    sp = np.maximum(0.15, np.asarray(spbs, dtype=np.float64))
    n = int(on.shape[0])
    if n == 0:
        return np.zeros((0, ART_PRIOR_FEATURE_DIM), dtype=np.float32)

    dtPrev = np.full(n, 1.0, dtype=np.float64)
    dtNext = np.full(n, 1.0, dtype=np.float64)
    dpPrev = np.zeros(n, dtype=np.float64)
    dpNext = np.zeros(n, dtype=np.float64)
    dvPrev = np.zeros(n, dtype=np.float64)
    dvNext = np.zeros(n, dtype=np.float64)
    if n > 1:
        diffs = np.maximum(0.0, np.diff(on))
        dtPrev[1:] = diffs
        dtNext[:-1] = diffs
        dp = np.diff(p)
        dpPrev[1:] = dp
        dpNext[:-1] = dp
        dv = np.diff(v)
        dvPrev[1:] = dv
        dvNext[:-1] = -dv

    locIoi = _rollingMedian(np.where((dtNext > 0.02) & (dtNext < 2.5), dtNext, np.nan), halfWin=6, fallback=0.25)
    locDur = _rollingMedian(du, halfWin=6, fallback=0.25)
    medVel, madVel = _rollingVelMedAndMad(v, halfWin=4)

    feats = np.zeros((n, ART_PRIOR_FEATURE_DIM), dtype=np.float32)
    feats[:, 0] = np.clip((p - 60.0) / 24.0, -2.5, 2.5)
    feats[:, 1] = np.clip(dpPrev / 12.0, -3.0, 3.0)
    feats[:, 2] = np.clip(dpNext / 12.0, -3.0, 3.0)
    feats[:, 3] = ((np.abs(dpPrev) >= 1.0) & (np.abs(dpPrev) <= 2.0)).astype(np.float32)
    feats[:, 4] = ((np.abs(dpNext) >= 1.0) & (np.abs(dpNext) <= 2.0)).astype(np.float32)
    feats[:, 5] = np.where(dpPrev * dpNext < 0.0, 1.0, np.where(dpPrev * dpNext > 0.0, -1.0, 0.0))
    feats[:, 6] = np.clip(dtPrev / sp, 0.0, 4.0)
    feats[:, 7] = np.clip(dtNext / sp, 0.0, 4.0)
    feats[:, 8] = np.clip(np.log((dtPrev + 0.015) / (locIoi + 0.015)) / 2.5, -2.0, 2.0)
    feats[:, 9] = np.clip(np.log((dtNext + 0.015) / (locIoi + 0.015)) / 2.5, -2.0, 2.0)
    feats[:, 10] = np.clip(du / np.maximum(0.03, dtNext), 0.0, 2.0)
    feats[:, 11] = np.clip(np.log((du + 0.02) / (locDur + 0.02)) / 2.5, -2.0, 2.0)
    feats[:, 12] = np.clip(sus, 0.0, 1.0)
    feats[:, 13] = np.minimum(1.0, (c - 1.0) / 4.0)
    feats[:, 14] = np.clip((v - medVel) / np.maximum(5.0, 1.4826 * madVel), -4.0, 4.0)
    feats[:, 15] = np.clip(dvPrev / 30.0, -2.0, 2.0)
    feats[:, 16] = np.clip(dvNext / 30.0, -2.0, 2.0)
    ang = 2.0 * math.pi * bp
    feats[:, 17] = np.sin(ang)
    feats[:, 18] = np.cos(ang)
    feats[:, 19] = np.clip((sp / np.maximum(0.04, locIoi)) / 8.0, 0.0, 2.0)
    return feats


def _parseLogPriors(meta: dict[str, str], key: str, expected: int, defaultVal: tuple[float, ...]) -> tuple[float, ...]:
    raw = meta.get(key, "").strip()
    if not raw:
        return defaultVal
    vals = tuple(float(t.strip()) for t in raw.split(",") if t.strip())
    if len(vals) != expected or not all(math.isfinite(x) for x in vals):
        raise ValueError(f"Invalid ArticulationTCN metadata '{key}': {raw!r}")
    return vals


def loadNeuralArticulationPrior(
    modelPath: Path | None = DEFAULT_ARTICULATION_PRIOR_MODEL_PATH,
) -> DilatedTcnArticulationWeights | None:
    """Load cached folded-BN Articulation & Slur TCN `.npz`; None disables, missing path fails loud."""
    if modelPath is None:
        return None
    path = Path(modelPath)
    if not path.is_file():
        raise FileNotFoundError(f"ArticulationTCN weights not found: {path}")
    cacheKey = cacheKeyForPath(path)
    if cacheKey in _ART_WEIGHT_CACHE:
        return _ART_WEIGHT_CACHE[cacheKey]
    tensors, meta = readTcnArtifact(path)
    dilations = parseDilationsMeta(meta, ART_PRIOR_DILATIONS)
    stemW = requireTcnTensor(tensors, "stem.weight", 2)
    stemB = requireTcnTensor(tensors, "stem.bias", 1)
    artW = requireTcnTensor(tensors, "art_head.weight", 2)
    artB = requireTcnTensor(tensors, "art_head.bias", 1)
    slurW = requireTcnTensor(tensors, "slur_head.weight", 2)
    slurB = requireTcnTensor(tensors, "slur_head.bias", 1)
    if stemW.shape[1] != ART_PRIOR_FEATURE_DIM or artW.shape[0] != _ART_NUM_CLASSES or slurW.shape[0] != _SLUR_NUM_CLASSES:
        raise ValueError(f"Bad ArticulationTCN dims: stem={stemW.shape}, art={artW.shape}, slur={slurW.shape}")
    loaded = DilatedTcnArticulationWeights(
        stemWeightT=np.ascontiguousarray(stemW.T),
        stemBias=np.ascontiguousarray(stemB),
        blocks=loadTcnBlocks(tensors, dilations),
        artHeadWeightT=np.ascontiguousarray(artW.T),
        artHeadBias=np.ascontiguousarray(artB),
        slurHeadWeightT=np.ascontiguousarray(slurW.T),
        slurHeadBias=np.ascontiguousarray(slurB),
        artTemperature=parsePositiveMeta(meta, "art_temperature", "1.0", 0.05),
        slurTemperature=parsePositiveMeta(meta, "slur_temperature", "1.0", 0.05),
        artLogPriors=_parseLogPriors(meta, "art_log_priors", _ART_NUM_CLASSES, _DEFAULT_ART_LOG_PRIORS),
        slurLogPriors=_parseLogPriors(meta, "slur_log_priors", _SLUR_NUM_CLASSES, _DEFAULT_SLUR_LOG_PRIORS),
    )
    _ART_WEIGHT_CACHE[cacheKey] = loaded
    return loaded


def _softmaxRows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=1, keepdims=True)


def predictArticulationAndSlurProbs(
    feats: np.ndarray,
    *,
    weights: DilatedTcnArticulationWeights | None = None,
    modelPath: Path | None = DEFAULT_ARTICULATION_PRIOR_MODEL_PATH,
) -> tuple[np.ndarray, np.ndarray, DilatedTcnArticulationWeights] | None:
    """Return calibrated `(artProbs[N, 6], slurProbs[N, 3], weights)` or None if disabled."""
    w = weights if weights is not None else loadNeuralArticulationPrior(modelPath)
    if w is None or feats.shape[0] == 0:
        return None
    h = forwardTcnHidden(feats, w.stemWeightT, w.stemBias, w.blocks, headName="articulation")
    artLogits = np.clip((h @ w.artHeadWeightT + w.artHeadBias).astype(np.float64) / w.artTemperature, -30.0, 30.0)
    slurLogits = np.clip((h @ w.slurHeadWeightT + w.slurHeadBias).astype(np.float64) / w.slurTemperature, -30.0, 30.0)
    return _softmaxRows(artLogits), _softmaxRows(slurLogits), w


def classBayesFactorLlr(
    probs: np.ndarray,
    idx: int,
    classIdx: int,
    logPriors: tuple[float, ...],
) -> float:
    """Calibrated log-Bayes-factor `log(P(c|x)/P(0|x)) - log(pi_c/pi_0)`."""
    pC = float(np.clip(probs[idx, classIdx], 1e-6, 1.0 - 1e-6))
    p0 = float(np.clip(probs[idx, 0], 1e-6, 1.0 - 1e-6))
    return calibrateLogitToLlr(math.log(pC), math.log(p0), 1.0, float(logPriors[classIdx]), float(logPriors[0]))


__all__ = [
    "ART_CLASSES",
    "ART_PRIOR_DILATIONS",
    "ART_PRIOR_FEATURE_DIM",
    "DEFAULT_ARTICULATION_PRIOR_MODEL_PATH",
    "DilatedTcnArticulationWeights",
    "SLUR_CLASSES",
    "classBayesFactorLlr",
    "extractClusterArticulationFeatures",
    "loadNeuralArticulationPrior",
    "predictArticulationAndSlurProbs",
]
