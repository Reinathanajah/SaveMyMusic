"""Pure-NumPy zero-alloc folded-BN Dilated-TCN Dynamics, Hairpin & Transient `sfz` Prior (`E-H9`)."""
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

DEFAULT_DYNAMICS_PRIOR_MODEL_PATH: Path = DATA_DIR / "models" / "edge_heads" / "dynamics_hairpin_tcn_v1.npz"
DYN_PRIOR_FEATURE_DIM: int = 14
DYN_PRIOR_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16)
WEDGE_CLASSES: tuple[str, ...] = ("steady", "crescendo", "diminuendo")
_WEDGE_NUM_CLASSES: int = len(WEDGE_CLASSES)
_DEFAULT_WEDGE_LOG_PRIORS: tuple[float, ...] = (math.log(0.84), math.log(0.08), math.log(0.08))


@dataclass(frozen=True, slots=True)
class DilatedTcnDynamicsWeights:
    stemWeightT: np.ndarray
    stemBias: np.ndarray
    blocks: tuple[TcnBlockWeights, ...]
    wedgeHeadWeightT: np.ndarray
    wedgeHeadBias: np.ndarray
    sfzHeadWeightT: np.ndarray
    sfzHeadBias: np.ndarray
    wedgeTemperature: float
    sfzTemperature: float
    wedgeLogPriors: tuple[float, ...]
    sfzLogPrior: float


_DYN_WEIGHT_CACHE: dict[tuple[str, int, int], DilatedTcnDynamicsWeights] = {}


def extractBarDynamicsFeatures(
    ranks: np.ndarray,
    velP95: np.ndarray,
    velMed: np.ndarray,
    densities: np.ndarray,
    chordSizes: np.ndarray,
    medPitches: np.ndarray,
    maxPitches: np.ndarray,
    unaFlags: np.ndarray,
    activeFlags: np.ndarray,
) -> np.ndarray:
    """Extract `[M, 14]` bar-level float32 features for musical hairpin & transient `sfz` phrasing."""
    r = np.asarray(ranks, dtype=np.float64)
    vp = np.asarray(velP95, dtype=np.float64)
    vm = np.asarray(velMed, dtype=np.float64)
    dn = np.asarray(densities, dtype=np.float64)
    cs = np.asarray(chordSizes, dtype=np.float64)
    mp = np.asarray(medPitches, dtype=np.float64)
    xp = np.asarray(maxPitches, dtype=np.float64)
    un = np.asarray(unaFlags, dtype=np.float64)
    ac = np.asarray(activeFlags, dtype=np.float64)
    m = int(r.shape[0])
    if m == 0:
        return np.zeros((0, DYN_PRIOR_FEATURE_DIM), dtype=np.float32)

    dPrev = np.zeros(m, dtype=np.float64)
    dNext = np.zeros(m, dtype=np.float64)
    dPrev2 = np.zeros(m, dtype=np.float64)
    dNext2 = np.zeros(m, dtype=np.float64)
    dVp = np.zeros(m, dtype=np.float64)
    dXp = np.zeros(m, dtype=np.float64)
    if m > 1:
        dr = np.diff(r)
        dPrev[1:] = dr
        dNext[:-1] = dr
        dVp[1:] = np.diff(vp)
        dXp[1:] = np.diff(xp)
    if m > 2:
        dr2 = r[2:] - r[:-2]
        dPrev2[2:] = dr2
        dNext2[:-2] = dr2

    padR = np.pad(r, 2, mode="edge")
    locMean = np.mean(np.lib.stride_tricks.sliding_window_view(padR, 5), axis=1)

    feats = np.zeros((m, DYN_PRIOR_FEATURE_DIM), dtype=np.float32)
    feats[:, 0] = np.clip((r - 3.5) / 3.5, -1.5, 1.5)
    feats[:, 1] = np.clip(dPrev / 3.0, -2.0, 2.0)
    feats[:, 2] = np.clip(dNext / 3.0, -2.0, 2.0)
    feats[:, 3] = np.clip(dPrev2 / 4.0, -2.0, 2.0)
    feats[:, 4] = np.clip(dNext2 / 4.0, -2.0, 2.0)
    feats[:, 5] = np.clip((r - locMean) / 2.5, -2.0, 2.0)
    feats[:, 6] = np.clip((vp - vm) / 30.0, 0.0, 2.5)
    feats[:, 7] = np.clip(dVp / 30.0, -2.0, 2.0)
    feats[:, 8] = np.clip(dn / 12.0, 0.0, 2.5)
    feats[:, 9] = np.clip((cs - 1.0) / 4.0, 0.0, 2.0)
    feats[:, 10] = np.clip((mp - 60.0) / 24.0, -2.0, 2.0)
    feats[:, 11] = np.clip(dXp / 18.0, -2.0, 2.0)
    feats[:, 12] = np.clip(un, 0.0, 1.0)
    feats[:, 13] = np.clip(ac, 0.0, 1.0)
    return feats


def loadNeuralDynamicsPrior(
    modelPath: Path | None = DEFAULT_DYNAMICS_PRIOR_MODEL_PATH,
) -> DilatedTcnDynamicsWeights | None:
    """Load cached folded-BN Dynamics/Hairpin TCN `.npz`; None disables, missing path fails loud."""
    if modelPath is None:
        return None
    path = Path(modelPath)
    if not path.is_file():
        raise FileNotFoundError(f"DynamicsTCN weights not found: {path}")
    cacheKey = cacheKeyForPath(path)
    if cacheKey in _DYN_WEIGHT_CACHE:
        return _DYN_WEIGHT_CACHE[cacheKey]
    tensors, meta = readTcnArtifact(path)
    dilations = parseDilationsMeta(meta, DYN_PRIOR_DILATIONS)
    stemW = requireTcnTensor(tensors, "stem.weight", 2)
    stemB = requireTcnTensor(tensors, "stem.bias", 1)
    wW = requireTcnTensor(tensors, "wedge_head.weight", 2)
    wB = requireTcnTensor(tensors, "wedge_head.bias", 1)
    sW = requireTcnTensor(tensors, "sfz_head.weight", 2)
    sB = requireTcnTensor(tensors, "sfz_head.bias", 1)
    if stemW.shape[1] != DYN_PRIOR_FEATURE_DIM or wW.shape[0] != _WEDGE_NUM_CLASSES or sW.shape[0] != 1:
        raise ValueError(f"Bad DynamicsTCN dims: stem={stemW.shape}, wedge={wW.shape}, sfz={sW.shape}")
    lpRaw = meta.get("wedge_log_priors", "").strip()
    if lpRaw:
        wPriors = tuple(float(t.strip()) for t in lpRaw.split(",") if t.strip())
        if len(wPriors) != _WEDGE_NUM_CLASSES or not all(math.isfinite(x) for x in wPriors):
            raise ValueError(f"Invalid DynamicsTCN wedge_log_priors: {lpRaw!r}")
    else:
        wPriors = _DEFAULT_WEDGE_LOG_PRIORS
    sfzLp = float(meta.get("sfz_log_prior", str(math.log(0.03))))
    loaded = DilatedTcnDynamicsWeights(
        stemWeightT=np.ascontiguousarray(stemW.T),
        stemBias=np.ascontiguousarray(stemB),
        blocks=loadTcnBlocks(tensors, dilations),
        wedgeHeadWeightT=np.ascontiguousarray(wW.T),
        wedgeHeadBias=np.ascontiguousarray(wB),
        sfzHeadWeightT=np.ascontiguousarray(sW.T),
        sfzHeadBias=np.ascontiguousarray(sB),
        wedgeTemperature=parsePositiveMeta(meta, "wedge_temperature", "1.0", 0.05),
        sfzTemperature=parsePositiveMeta(meta, "sfz_temperature", "1.0", 0.05),
        wedgeLogPriors=wPriors,
        sfzLogPrior=sfzLp,
    )
    _DYN_WEIGHT_CACHE[cacheKey] = loaded
    return loaded


def predictBarWedgeAndSfzProbs(
    feats: np.ndarray,
    *,
    weights: DilatedTcnDynamicsWeights | None = None,
    modelPath: Path | None = DEFAULT_DYNAMICS_PRIOR_MODEL_PATH,
) -> tuple[np.ndarray, np.ndarray, DilatedTcnDynamicsWeights] | None:
    """Return `(wedgeProbs[M, 3], sfzLlr[M], weights)` or None if disabled."""
    w = weights if weights is not None else loadNeuralDynamicsPrior(modelPath)
    if w is None or feats.shape[0] == 0:
        return None
    h = forwardTcnHidden(feats, w.stemWeightT, w.stemBias, w.blocks, headName="dynamics")
    wLog = np.clip((h @ w.wedgeHeadWeightT + w.wedgeHeadBias).astype(np.float64) / w.wedgeTemperature, -30.0, 30.0)
    wSh = wLog - np.max(wLog, axis=1, keepdims=True)
    wEx = np.exp(wSh)
    wProbs = wEx / np.sum(wEx, axis=1, keepdims=True)
    sLog = np.clip((h @ w.sfzHeadWeightT + w.sfzHeadBias).reshape(-1).astype(np.float64) / w.sfzTemperature, -30.0, 30.0)
    sLlr = np.array([calibrateLogitToLlr(float(z), 0.0, 1.0, w.sfzLogPrior, 0.0) for z in sLog], dtype=np.float64)
    return wProbs, sLlr, w


__all__ = [
    "DEFAULT_DYNAMICS_PRIOR_MODEL_PATH",
    "DYN_PRIOR_DILATIONS",
    "DYN_PRIOR_FEATURE_DIM",
    "DilatedTcnDynamicsWeights",
    "WEDGE_CLASSES",
    "extractBarDynamicsFeatures",
    "loadNeuralDynamicsPrior",
    "predictBarWedgeAndSfzProbs",
]
