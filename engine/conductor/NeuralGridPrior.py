"""Pure-NumPy zero-alloc folded-BN Dilated-TCN per-beat subdivision grid prior."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open

from engine.Config import DATA_DIR
from engine.conductor.GridGateRules import _snapBeatFractionError

DEFAULT_GRID_PRIOR_MODEL_PATH: Path = DATA_DIR / "models" / "edge_heads" / "grid_subdiv_tcn_v1.safetensors"
GRID_PRIOR_FEATURE_DIM: int = 24
GRID_PRIOR_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16)
GRID_PRIOR_CLASSES: tuple[str, ...] = ("1/16", "1/12", "1/24", "1/32")
_GRID_PRIOR_NUM_CLASSES: int = 4
_GRID_PRIOR_STEPS: tuple[int, ...] = (6, 8, 4, 3)


@dataclass(frozen=True, slots=True)
class GridTcnBlockWeights:
    dilation: int
    dwW0: np.ndarray
    dwW1: np.ndarray
    dwW2: np.ndarray
    dwBias: np.ndarray
    pwWeightT: np.ndarray
    pwBias: np.ndarray


@dataclass(frozen=True, slots=True)
class DilatedTcnGridWeights:
    stemWeightT: np.ndarray
    stemBias: np.ndarray
    blocks: tuple[GridTcnBlockWeights, ...]
    headWeightT: np.ndarray
    headBias: np.ndarray
    temperature: float
    defaultLambda: float


_GRID_WEIGHT_CACHE: dict[tuple[str, int, int], DilatedTcnGridWeights] = {}


def _fillExclusiveTupletHits(row: np.ndarray, att: list[float], invCnt: float) -> None:
    t3 = sum(1 for f in att if abs(f - 1.0 / 3.0) <= 0.045 or abs(f - 2.0 / 3.0) <= 0.045)
    t6 = sum(1 for f in att if abs(f - 1.0 / 6.0) <= 0.035 or abs(f - 5.0 / 6.0) <= 0.035)
    t8 = sum(1 for f in att if any(abs(f - t) <= 0.030 for t in (0.125, 0.375, 0.625, 0.875)))
    row[21], row[22], row[23] = float(t3) * invCnt, float(t6) * invCnt, float(t8) * invCnt


def _singleBeatGridFeatures(att: list[float], spb: float, localMedSpb: float) -> np.ndarray:
    row = np.zeros(GRID_PRIOR_FEATURE_DIM, dtype=np.float32)
    cnt = len(att)
    row[12] = min(1.0, float(cnt) / 8.0)
    row[13] = 1.0 if cnt == 0 else 0.0
    row[19] = float(np.clip(math.log2(max(0.12, spb) / 0.50) / 2.0, -1.5, 1.5))
    row[20] = float(np.clip((spb / max(0.12, localMedSpb)) - 1.0, -1.0, 1.0))
    if cnt == 0:
        return row
    invCnt = 1.0 / float(cnt)
    for gIdx, step in enumerate(_GRID_PRIOR_STEPS):
        errs = [_snapBeatFractionError(f, step) for f in att]
        row[gIdx] = float(sum(errs) * invCnt)
        row[4 + gIdx] = float(max(errs))
        snapped = {int(round(f * 24.0 / float(step))) * step for f in att}
        row[8 + gIdx] = float(cnt - len(snapped)) * invCnt
    if cnt >= 2:
        dts = sorted(max(0.0, att[k + 1] - att[k]) for k in range(cnt - 1))
        mid = len(dts) // 2
        med = dts[mid] if len(dts) % 2 == 1 else 0.5 * (dts[mid - 1] + dts[mid])
        row[14], row[15], row[16] = min(1.0, float(med)), min(1.0, float(dts[0])), min(1.0, float(dts[-1]))
        row[17] = min(1.0, max(0.0, float(att[-1] - att[0])))
    row[18] = float(np.clip(att[0], 0.0, 1.0))
    _fillExclusiveTupletHits(row, att, invCnt)
    return row


def extractBeatGridFeatures(
    beatAttacks: list[list[float]],
    beatDurs: list[float],
    medianSpb: float,
) -> np.ndarray:
    """Extract 24-D tempo-aware subdivision features `[B, 24]` for a beat sequence."""
    nBeats = len(beatAttacks)
    if nBeats == 0:
        return np.zeros((0, GRID_PRIOR_FEATURE_DIM), dtype=np.float32)
    feats = np.zeros((nBeats, GRID_PRIOR_FEATURE_DIM), dtype=np.float32)
    fbSpb = max(0.12, float(medianSpb))
    for bIdx in range(nBeats):
        spb = float(beatDurs[bIdx]) if bIdx < len(beatDurs) else fbSpb
        lo, hi = max(0, bIdx - 2), min(len(beatDurs), bIdx + 3)
        win = sorted(beatDurs[lo:hi]) if hi > lo else [fbSpb]
        locMed = float(win[len(win) // 2])
        feats[bIdx] = _singleBeatGridFeatures(beatAttacks[bIdx], spb, locMed)
    return feats


def _forwardGridTcn(feats: np.ndarray, w: DilatedTcnGridWeights) -> np.ndarray:
    n = int(feats.shape[0])
    zero = np.float32(0.0)
    h = feats @ w.stemWeightT
    h += w.stemBias
    np.maximum(h, zero, out=h)
    z = np.empty_like(h)
    tmp = np.empty_like(h)
    for blk in w.blocks:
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
    return (h @ w.headWeightT + w.headBias).astype(np.float64)


def _requireTensor(reader: safe_open, key: str, expectedNdim: int) -> np.ndarray:
    arr = np.asarray(reader.get_tensor(key), dtype=np.float32)
    if arr.ndim != expectedNdim or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Invalid GridTCN tensor '{key}': shape={arr.shape}, expected ndim={expectedNdim}")
    return arr


def _parsePosMeta(meta: dict[str, str], key: str, defaultVal: str, minVal: float) -> float:
    val = float(meta.get(key, defaultVal))
    if not (math.isfinite(val) and val >= minVal):
        raise ValueError(f"Invalid GridTCN metadata '{key}': {val!r}")
    return val


def _loadGridBlocks(reader: safe_open, dilations: tuple[int, ...]) -> tuple[GridTcnBlockWeights, ...]:
    blocks: list[GridTcnBlockWeights] = []
    for idx, dil in enumerate(dilations):
        dwW = _requireTensor(reader, f"blocks.{idx}.dw.weight", 3)[:, 0, :]
        dwB = _requireTensor(reader, f"blocks.{idx}.dw.bias", 1)
        pwW = _requireTensor(reader, f"blocks.{idx}.pw.weight", 3)[:, :, 0]
        pwB = _requireTensor(reader, f"blocks.{idx}.pw.bias", 1)
        blocks.append(
            GridTcnBlockWeights(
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


def loadNeuralGridPrior(modelPath: Path | None = None) -> DilatedTcnGridWeights | None:
    """Load cached folded-BN Beat-Subdivision TCN weights; return None if absent, fail loud on corruption."""
    path = Path(modelPath) if modelPath is not None else DEFAULT_GRID_PRIOR_MODEL_PATH
    if not path.is_file():
        return None
    st = path.stat()
    cacheKey = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    cached = _GRID_WEIGHT_CACHE.get(cacheKey)
    if cached is not None:
        return cached
    with safe_open(str(path), framework="numpy") as reader:
        meta = reader.metadata() or {}
        dilRaw = meta.get("dilations", ",".join(str(d) for d in GRID_PRIOR_DILATIONS))
        dilations = tuple(int(tok.strip()) for tok in dilRaw.split(",") if tok.strip())
        temperature = _parsePosMeta(meta, "temperature", "1.0", 0.05)
        defaultLambda = _parsePosMeta(meta, "default_lambda", "0.024", 0.0)
        stemW = _requireTensor(reader, "stem.weight", 2)
        stemB = _requireTensor(reader, "stem.bias", 1)
        if stemW.shape[1] != GRID_PRIOR_FEATURE_DIM:
            raise ValueError(f"Expected {GRID_PRIOR_FEATURE_DIM} grid features, got {stemW.shape[1]}")
        blocks = _loadGridBlocks(reader, dilations)
        headW = _requireTensor(reader, "head.weight", 2)
        headB = _requireTensor(reader, "head.bias", 1)
        if headW.shape[0] != _GRID_PRIOR_NUM_CLASSES:
            raise ValueError(f"Expected {_GRID_PRIOR_NUM_CLASSES} grid classes, got {headW.shape}")
    loaded = DilatedTcnGridWeights(
        stemWeightT=np.ascontiguousarray(stemW.T),
        stemBias=np.ascontiguousarray(stemB),
        blocks=blocks,
        headWeightT=np.ascontiguousarray(headW.T),
        headBias=np.ascontiguousarray(headB),
        temperature=temperature,
        defaultLambda=defaultLambda,
    )
    _GRID_WEIGHT_CACHE[cacheKey] = loaded
    return loaded


def predictBeatGridPotentials(
    beatAttacks: list[list[float]],
    beatDurs: list[float],
    medianSpb: float,
    *,
    weights: DilatedTcnGridWeights | None = None,
    modelPath: Path | None = None,
) -> np.ndarray | None:
    """Return bounded per-beat unary cost adjustments `[B, 4]` for `("1/16","1/12","1/24","1/32")` or None."""
    w = weights if weights is not None else loadNeuralGridPrior(modelPath)
    if w is None or not beatAttacks:
        return None
    feats = extractBeatGridFeatures(beatAttacks, beatDurs, medianSpb)
    logits = np.clip(_forwardGridTcn(feats, w) / w.temperature, -30.0, 30.0)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=1, keepdims=True)
    probs = np.clip(probs, 0.01, 0.99)
    logOdds = np.log(probs / 0.25)
    rawAdj = -float(w.defaultLambda) * logOdds
    out = np.clip(rawAdj, -0.036, 0.052)
    emptyMask = np.array([len(att) == 0 for att in beatAttacks], dtype=bool)
    if bool(np.any(emptyMask)):
        out[emptyMask] = 0.0
    return out


__all__ = [
    "DEFAULT_GRID_PRIOR_MODEL_PATH",
    "DilatedTcnGridWeights",
    "GRID_PRIOR_CLASSES",
    "GRID_PRIOR_DILATIONS",
    "GRID_PRIOR_FEATURE_DIM",
    "GridTcnBlockWeights",
    "extractBeatGridFeatures",
    "loadNeuralGridPrior",
    "predictBeatGridPotentials",
]
