"""Pure-NumPy zero-alloc folded-BN Dilated-TCN bar-level key & modulation prior."""
from __future__ import annotations

from dataclasses import dataclass
import math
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

DEFAULT_KEY_PRIOR_MODEL_PATH: Path = DATA_DIR / "models" / "edge_heads" / "key_mod_tcn_v1.safetensors"
KEY_PRIOR_FEATURE_DIM: int = 52
KEY_PRIOR_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16)
KEY_PRIOR_NUM_STATES: int = 24
_LOG12: float = math.log(12.0)

_TEMPERLEY_MAJOR = np.array(
    [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0],
    dtype=np.float64,
)
_TEMPERLEY_MINOR = np.array(
    [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0],
    dtype=np.float64,
)
_LEGACY_KS1982_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_LEGACY_KS1982_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)


def _buildKsTemplateMatrixT(
    majProf: np.ndarray = _TEMPERLEY_MAJOR,
    minProf: np.ndarray = _TEMPERLEY_MINOR,
) -> np.ndarray:
    rows: list[np.ndarray] = []
    for base in (majProf, minProf):
        for pc in range(12):
            v = np.roll(base, pc)
            v0 = v - float(np.mean(v))
            rows.append(v0 / max(1e-12, float(np.linalg.norm(v0))))
    return np.ascontiguousarray(np.vstack(rows).T)


_KS_TEMPLATES_24_T: np.ndarray = _buildKsTemplateMatrixT(_TEMPERLEY_MAJOR, _TEMPERLEY_MINOR)
_LEGACY_KS_TEMPLATES_24_T: np.ndarray = _buildKsTemplateMatrixT(_LEGACY_KS1982_MAJOR, _LEGACY_KS1982_MINOR)


@dataclass(frozen=True, slots=True)
class DilatedTcnKeyWeights:
    stemWeightT: np.ndarray
    stemBias: np.ndarray
    blocks: tuple[TcnBlockWeights, ...]
    keyHeadWeightT: np.ndarray
    keyHeadBias: np.ndarray
    modHeadWeightT: np.ndarray
    modHeadBias: np.ndarray
    keyTemperature: float
    modTemperature: float
    defaultLocalLambda: float
    defaultGlobalLambda: float
    profileVersion: str = "ks1982"


_KEY_WEIGHT_CACHE: dict[tuple[str, int, int], DilatedTcnKeyWeights] = {}


def _l1NormRows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.maximum(0.0, np.nan_to_num(np.asarray(mat, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    sums = np.sum(arr, axis=1)
    active = sums > 1e-9
    normed = np.zeros_like(arr, dtype=np.float64)
    normed[active] = arr[active] / sums[active, None]
    return normed, active


def extractBarKeyFeatures(
    barChroma: np.ndarray,
    barBass: np.ndarray,
    *,
    profileVersion: str = "temperley1999",
) -> np.ndarray:
    """Extract 52-D key/modulation features `[M, 52]` from per-bar 12-PC chroma & bass matrices."""
    cArr = np.asarray(barChroma, dtype=np.float64)
    bArr = np.asarray(barBass, dtype=np.float64)
    if cArr.ndim != 2 or bArr.ndim != 2 or cArr.shape != bArr.shape or cArr.shape[1] != 12:
        raise ValueError(f"Expected [M, 12] barChroma/barBass, got {cArr.shape} and {bArr.shape}")
    m = int(cArr.shape[0])
    if m == 0:
        return np.zeros((0, KEY_PRIOR_FEATURE_DIM), dtype=np.float32)
    cNorm, cAct = _l1NormRows(cArr)
    bNorm, _ = _l1NormRows(bArr)
    feats = np.zeros((m, KEY_PRIOR_FEATURE_DIM), dtype=np.float32)
    feats[:, 0:12] = cNorm.astype(np.float32)
    feats[:, 12:24] = bNorm.astype(np.float32)
    feats[:, 24] = cAct.astype(np.float32)

    ent = -np.sum(np.where(cNorm > 1e-12, cNorm * np.log(np.maximum(cNorm, 1e-12)), 0.0), axis=1) / _LOG12
    feats[:, 25] = np.where(cAct, np.clip(ent, 0.0, 1.0), 0.0).astype(np.float32)

    l2 = np.linalg.norm(cNorm, axis=1)
    cUnit = np.zeros_like(cNorm)
    ok = l2 > 1e-9
    cUnit[ok] = cNorm[ok] / l2[ok, None]
    if m > 1:
        cosAdj = np.clip(np.sum(cUnit[1:] * cUnit[:-1], axis=1), 0.0, 1.0)
        bothOk = ok[1:] & ok[:-1]
        change = np.where(bothOk, 1.0 - cosAdj, 0.0).astype(np.float32)
        feats[1:, 26] = change
        feats[:-1, 27] = change

    cZeroMean = cNorm - np.mean(cNorm, axis=1, keepdims=True)
    cStdNorm = np.linalg.norm(cZeroMean, axis=1, keepdims=True)
    cCentered = np.where(cStdNorm > 1e-9, cZeroMean / np.maximum(cStdNorm, 1e-9), 0.0)
    templatesT = _LEGACY_KS_TEMPLATES_24_T if profileVersion == "ks1982" else _KS_TEMPLATES_24_T
    ksCorr = np.clip(cCentered @ templatesT, -1.0, 1.0)
    feats[:, 28:52] = np.where(cAct[:, None], ksCorr, 0.0).astype(np.float32)
    return feats


def loadNeuralKeyPrior(modelPath: Path | None = None) -> DilatedTcnKeyWeights | None:
    """Load cached folded-BN Key/Modulation TCN weights; fail loud on missing or corrupt files."""
    path = Path(modelPath) if modelPath is not None else DEFAULT_KEY_PRIOR_MODEL_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Key/Modulation TCN weights not found: {path}")
    cacheKey = cacheKeyForPath(path)
    cached = _KEY_WEIGHT_CACHE.get(cacheKey)
    if cached is not None:
        return cached
    tensors, meta = readTcnArtifact(path)
    dilations = parseDilationsMeta(meta, KEY_PRIOR_DILATIONS)
    keyTemp = parsePositiveMeta(meta, "key_temperature", "1.0", 0.05)
    modTemp = parsePositiveMeta(meta, "mod_temperature", "1.0", 0.05)
    locLam = parsePositiveMeta(meta, "default_local_lambda", "0.35", 0.0)
    globLam = parsePositiveMeta(meta, "default_global_lambda", "0.28", 0.0)
    profVer = str(meta.get("profile_version", "ks1982")).strip() or "ks1982"
    stemW = requireTcnTensor(tensors, "stem.weight", 2)
    stemB = requireTcnTensor(tensors, "stem.bias", 1)
    if stemW.shape[1] != KEY_PRIOR_FEATURE_DIM:
        raise ValueError(f"Expected {KEY_PRIOR_FEATURE_DIM} key features, got {stemW.shape[1]}")
    blocks = loadTcnBlocks(tensors, dilations)
    kW = requireTcnTensor(tensors, "key_head.weight", 2)
    kB = requireTcnTensor(tensors, "key_head.bias", 1)
    mW = requireTcnTensor(tensors, "mod_head.weight", 2)
    mB = requireTcnTensor(tensors, "mod_head.bias", 1)
    if kW.shape[0] != KEY_PRIOR_NUM_STATES or mW.shape[0] != 1:
        raise ValueError(f"Invalid KeyTCN head shapes: key={kW.shape}, mod={mW.shape}")
    loaded = DilatedTcnKeyWeights(
        stemWeightT=np.ascontiguousarray(stemW.T),
        stemBias=np.ascontiguousarray(stemB),
        blocks=blocks,
        keyHeadWeightT=np.ascontiguousarray(kW.T),
        keyHeadBias=np.ascontiguousarray(kB),
        modHeadWeightT=np.ascontiguousarray(mW.T),
        modHeadBias=np.ascontiguousarray(mB),
        keyTemperature=keyTemp,
        modTemperature=modTemp,
        defaultLocalLambda=locLam,
        defaultGlobalLambda=globLam,
        profileVersion=profVer,
    )
    _KEY_WEIGHT_CACHE[cacheKey] = loaded
    return loaded


def predictBarKeyPosteriors(
    barChroma: np.ndarray,
    barBass: np.ndarray,
    *,
    weights: DilatedTcnKeyWeights | None = None,
    modelPath: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Return `(keyProbs[M, 24], modProbs[M], localLambda, globalLambda)` or None if weights absent."""
    w = weights if weights is not None else loadNeuralKeyPrior(modelPath)
    if w is None:
        return None
    feats = extractBarKeyFeatures(barChroma, barBass, profileVersion=w.profileVersion)
    if feats.shape[0] == 0:
        return (
            np.zeros((0, KEY_PRIOR_NUM_STATES), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            w.defaultLocalLambda,
            w.defaultGlobalLambda,
        )
    h = forwardTcnHidden(feats, w.stemWeightT, w.stemBias, w.blocks, headName="key")
    kLogits = (h @ w.keyHeadWeightT + w.keyHeadBias).astype(np.float64)
    mLogits = (h @ w.modHeadWeightT + w.modHeadBias).reshape(-1).astype(np.float64)
    kScaled = np.clip(kLogits / w.keyTemperature, -40.0, 40.0)
    kShift = kScaled - np.max(kScaled, axis=1, keepdims=True)
    kExp = np.exp(kShift)
    kProbs = np.clip(kExp / np.sum(kExp, axis=1, keepdims=True), 1e-4, 1.0)
    kProbs /= np.sum(kProbs, axis=1, keepdims=True)
    mProbs = 1.0 / (1.0 + np.exp(-np.clip(mLogits / w.modTemperature, -40.0, 40.0)))
    return kProbs, np.clip(mProbs, 0.01, 0.99), w.defaultLocalLambda, w.defaultGlobalLambda


__all__ = [
    "DEFAULT_KEY_PRIOR_MODEL_PATH",
    "DilatedTcnKeyWeights",
    "KEY_PRIOR_DILATIONS",
    "KEY_PRIOR_FEATURE_DIM",
    "KEY_PRIOR_NUM_STATES",
    "extractBarKeyFeatures",
    "loadNeuralKeyPrior",
    "predictBarKeyPosteriors",
]
