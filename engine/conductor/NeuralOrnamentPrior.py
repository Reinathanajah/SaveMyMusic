"""Pure-NumPy zero-alloc folded-BN Dilated-TCN ornament & cadenza prior (`E-H4`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import zipfile

import numpy as np

from engine.Config import DATA_DIR
from engine.coupled.DomainFusionContract import DOMAIN_BUDGETS, calibrateLogitToLlr
from engine.Schema import NoteEvent

DEFAULT_ORNAMENT_PRIOR_MODEL_PATH: Path = DATA_DIR / "models" / "edge_heads" / "ornament_cadenza_tcn_v1.npz"
ORNAMENT_PRIOR_FEATURE_DIM: int = 20
ORNAMENT_PRIOR_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
ORNAMENT_PRIOR_CLASSES: tuple[str, ...] = ("normal", "acciaccatura", "arp_roll", "free_cadenza")
_ORNAMENT_NUM_CLASSES: int = 4
_DEFAULT_ORNAMENT_LOG_PRIORS: tuple[float, ...] = (
    math.log(0.990), math.log(0.004), math.log(0.002), math.log(0.004),
)


@dataclass(frozen=True, slots=True)
class OrnamentTcnBlockWeights:
    dilation: int
    dwW0: np.ndarray
    dwW1: np.ndarray
    dwW2: np.ndarray
    dwBias: np.ndarray
    pwWeightT: np.ndarray
    pwBias: np.ndarray


@dataclass(frozen=True, slots=True)
class DilatedTcnOrnamentWeights:
    stemWeightT: np.ndarray
    stemBias: np.ndarray
    blocks: tuple[OrnamentTcnBlockWeights, ...]
    headWeightT: np.ndarray
    headBias: np.ndarray
    temperature: float
    logClassPriors: tuple[float, ...] | None = None


_ORNAMENT_WEIGHT_CACHE: dict[tuple[str, int, int], DilatedTcnOrnamentWeights] = {}


def _stageBasicArrays(
    notes: Sequence[NoteEvent], stages: Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(stages)
    onL, pMinL, pMaxL, vMaxL, cL = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n, [1.0] * n
    sP: list[tuple[int, ...]] = []
    for k, st in enumerate(stages):
        if len(st) == 1:
            nd = notes[st[0]]
            p0 = int(nd.midiPitch)
            onL[k], pMinL[k], pMaxL[k], vMaxL[k] = float(nd.onsetSec), float(p0), float(p0), float(nd.velocity)
            sP.append((p0,))
        else:
            ps = tuple(int(notes[i].midiPitch) for i in st)
            sP.append(ps)
            onL[k], pMinL[k], pMaxL[k] = min(float(notes[i].onsetSec) for i in st), float(min(ps)), float(max(ps))
            vMaxL[k], cL[k] = float(max(int(notes[i].velocity) for i in st)), float(len(st))
    minStepL = [24.0] * n
    for k in range(n - 1):
        pa, pb = sP[k], sP[k + 1]
        minStepL[k] = float(abs(pa[0] - pb[0])) if (len(pa) == 1 and len(pb) == 1) else float(min(abs(a - b) for a in pa for b in pb))
    return (
        np.asarray(onL, dtype=np.float64), np.asarray(pMinL, dtype=np.float64), np.asarray(pMaxL, dtype=np.float64),
        np.asarray(vMaxL, dtype=np.float64), np.asarray(cL, dtype=np.float64), np.asarray(minStepL, dtype=np.float64),
    )


def _localSpbVector(onsets: np.ndarray, beatTimesSec: Sequence[float], fallbackSpb: float) -> np.ndarray:
    fb = max(0.15, float(fallbackSpb))
    if len(beatTimesSec) < 2:
        return np.full(onsets.shape[0], fb, dtype=np.float64)
    bts = np.asarray(beatTimesSec, dtype=np.float64)
    idx = np.clip(np.searchsorted(bts, onsets, side="right") - 1, 0, len(bts) - 2)
    dts = bts[idx + 1] - bts[idx]
    return np.where((dts >= 0.15) & (dts <= 2.5), dts, fb)


def _barDensityArrays(
    onsets: np.ndarray, spbs: np.ndarray, bounds: Sequence[tuple[int, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    n = int(onsets.shape[0])
    if not bounds or n == 0:
        return np.ones(n, dtype=np.float64), np.full(n, 2.0, dtype=np.float64)
    ends = np.asarray([float(b[2]) - 0.015 for b in bounds], dtype=np.float64)
    barDurs = np.maximum(0.25, np.asarray([float(b[2]) - float(b[1]) for b in bounds], dtype=np.float64))
    bIdx = np.clip(np.searchsorted(ends, onsets, side="right"), 0, len(bounds) - 1)
    counts = np.bincount(bIdx, minlength=len(bounds)).astype(np.float64)
    medSpb = float(np.median(spbs)) if spbs.size else 0.5
    sumSpb = np.bincount(bIdx, weights=spbs, minlength=len(bounds)).astype(np.float64)
    barSpb = np.where(counts > 0.0, sumSpb / np.maximum(1.0, counts), medSpb)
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
    prevS, turns, nzCnt = np.zeros(n), np.zeros(n), np.zeros(n)
    for j in range(8):
        col = sWin[:, j]
        nz = col != 0.0
        turns += (nz & (prevS != 0.0) & (col * prevS < 0.0))
        nzCnt += nz
        prevS = np.where(nz, col, prevS)
    turnRate = np.where(nzCnt >= 2.0, turns / np.maximum(1.0, nzCnt - 1.0), 0.0)
    clean = np.where((dtNext > 0.012) & (dtNext < 2.0), dtNext, np.nan)
    w13 = np.sort(np.lib.stride_tricks.sliding_window_view(np.pad(clean, 6, mode="constant", constant_values=np.nan), 13), axis=1)
    cnt, rows = np.sum(~np.isnan(w13), axis=1), np.arange(n)
    locIoi = np.where(cnt > 0, 0.5 * (w13[rows, np.maximum(0, (cnt - 1) // 2)] + w13[rows, np.maximum(0, cnt // 2)]), 0.25)
    return turnRate, spanArr, locIoi


def extractOrnamentStageFeatures(
    notes: Sequence[NoteEvent], stages: Sequence[Sequence[int]],
    beatTimesSec: Sequence[float], bounds: Sequence[tuple[int, float, float]], fallbackSpb: float,
) -> np.ndarray:
    """Extract 20 pedal-duration-invariant inter-onset features `[S, 20]` (float32) over ordered onset stages."""
    n = len(stages)
    if n == 0:
        return np.zeros((0, ORNAMENT_PRIOR_FEATURE_DIM), dtype=np.float32)
    onsets, pMin, pMax, vMax, cards, minStepNext = _stageBasicArrays(notes, stages)
    spbs = _localSpbVector(onsets, beatTimesSec, fallbackSpb)
    dtNext, dtPrev, dtNext2 = np.full(n, 2.0), np.full(n, 2.0), np.full(n, 2.0)
    dpNext, dpPrev, velNext, nxtCards = np.zeros(n), np.zeros(n), np.zeros(n), np.ones(n)
    if n > 1:
        diffs, dp = np.maximum(0.0, np.diff(onsets)), np.diff(pMax)
        dtNext[:-1], dtPrev[1:], dpNext[:-1], dpPrev[1:] = diffs, diffs, dp, dp
        velNext[:-1], nxtCards[:-1] = vMax[:-1] - vMax[1:], cards[1:]
    if n > 2:
        dtNext2[:-2] = dtNext[1:-1]
    turnRate, spanArr, locIoi = _windowContourAndIoi(pMax, dtNext)
    densRatio, barDens = _barDensityArrays(onsets, spbs, bounds)
    feats = np.zeros((n, ORNAMENT_PRIOR_FEATURE_DIM), dtype=np.float32)
    feats[:, 0], feats[:, 1] = np.clip(dtNext / spbs, 0.0, 2.5), np.clip(np.log1p(dtNext / 0.025) / 3.5, 0.0, 2.0)
    feats[:, 2], feats[:, 3] = np.clip(dtPrev / spbs, 0.0, 2.5), np.clip(np.log1p(dtPrev / 0.025) / 3.5, 0.0, 2.0)
    feats[:, 4], feats[:, 5] = np.clip(np.log((dtNext + 0.01) / (locIoi + 0.01)) / 2.5, -2.0, 2.0), np.clip(np.log((dtPrev + 0.01) / (locIoi + 0.01)) / 2.5, -2.0, 2.0)
    feats[:, 6] = np.clip(np.log((dtNext2 + 0.01) / (dtNext + 0.01)) / 2.5, -2.0, 2.0)
    feats[:, 7], feats[:, 8], feats[:, 9] = np.clip(dpNext / 12.0, -3.0, 3.0), np.clip(minStepNext / 12.0, 0.0, 3.0), ((minStepNext >= 1.0) & (minStepNext <= 2.0)).astype(np.float32)
    feats[:, 10], feats[:, 11] = np.clip(dpPrev / 12.0, -3.0, 3.0), np.where(dpPrev * dpNext > 0.0, 1.0, np.where(dpPrev * dpNext < 0.0, -1.0, 0.0))
    feats[:, 12], feats[:, 13] = np.minimum(1.0, (cards - 1.0) / 4.0), np.minimum(1.0, (nxtCards - 1.0) / 4.0)
    feats[:, 14], feats[:, 15] = np.clip(velNext / 40.0, -2.0, 2.0), np.clip((pMin - 60.0) / 24.0, -2.0, 2.0)
    feats[:, 16], feats[:, 17] = np.clip(densRatio / 3.0, 0.0, 2.0), np.clip(barDens / 12.0, 0.0, 2.0)
    feats[:, 18], feats[:, 19] = np.clip(turnRate, 0.0, 1.0), np.clip(spanArr / 24.0, 0.0, 2.5)
    return feats


def _forwardOrnamentTcn(feats: np.ndarray, w: DilatedTcnOrnamentWeights) -> np.ndarray:
    n, zero = int(feats.shape[0]), np.float32(0.0)
    h = feats @ w.stemWeightT
    h += w.stemBias
    np.maximum(h, zero, out=h)
    z, tmp = np.empty_like(h), np.empty_like(h)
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


def _requireTensor(archive: np.lib.npyio.NpzFile, key: str, expectedNdim: int) -> np.ndarray:
    if key not in archive.files:
        raise ValueError(f"Missing OrnamentTCN tensor '{key}'")
    arr = np.asarray(archive[key], dtype=np.float32)
    if arr.ndim != expectedNdim or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Invalid OrnamentTCN tensor '{key}': shape={arr.shape}, expected ndim={expectedNdim}")
    return arr


def _loadOrnamentBlocks(archive: np.lib.npyio.NpzFile, dilations: tuple[int, ...]) -> tuple[OrnamentTcnBlockWeights, ...]:
    out: list[OrnamentTcnBlockWeights] = []
    for idx, dil in enumerate(dilations):
        dwW = _requireTensor(archive, f"blocks.{idx}.dw.weight", 3)[:, 0, :]
        pwW = _requireTensor(archive, f"blocks.{idx}.pw.weight", 3)[:, :, 0]
        out.append(OrnamentTcnBlockWeights(
            dil, np.ascontiguousarray(dwW[:, 0]), np.ascontiguousarray(dwW[:, 1]), np.ascontiguousarray(dwW[:, 2]),
            np.ascontiguousarray(_requireTensor(archive, f"blocks.{idx}.dw.bias", 1)),
            np.ascontiguousarray(pwW.T), np.ascontiguousarray(_requireTensor(archive, f"blocks.{idx}.pw.bias", 1)),
        ))
    return tuple(out)


def _readPositiveTemp(archive: np.lib.npyio.NpzFile) -> float:
    temp = float(np.asarray(archive["meta_temperature"]).reshape(-1)[0]) if "meta_temperature" in archive.files else 1.0
    if not (math.isfinite(temp) and temp >= 0.05):
        raise ValueError(f"Invalid OrnamentTCN temperature: {temp!r}")
    return temp


def loadNeuralOrnamentPrior(modelPath: Path | None = None) -> DilatedTcnOrnamentWeights | None:
    """Load cached folded-BN Ornament & Cadenza TCN `.npz` weights; return None if absent, fail loud on corruption."""
    if modelPath is None or not Path(modelPath).is_file():
        return None
    path = Path(modelPath)
    st = path.stat()
    cacheKey = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    if cacheKey in _ORNAMENT_WEIGHT_CACHE:
        return _ORNAMENT_WEIGHT_CACHE[cacheKey]
    try:
        with np.load(str(path), allow_pickle=False) as archive:
            dilRaw = archive["meta_dilations"] if "meta_dilations" in archive.files else np.asarray(ORNAMENT_PRIOR_DILATIONS)
            dilations = tuple(int(v) for v in np.asarray(dilRaw).reshape(-1))
            temp = _readPositiveTemp(archive)
            stemW, stemB = _requireTensor(archive, "stem.weight", 2), _requireTensor(archive, "stem.bias", 1)
            headW, headB = _requireTensor(archive, "head.weight", 2), _requireTensor(archive, "head.bias", 1)
            if stemW.shape[1] != ORNAMENT_PRIOR_FEATURE_DIM or headW.shape[0] != _ORNAMENT_NUM_CLASSES:
                raise ValueError(f"Bad OrnamentTCN dims: stem={stemW.shape}, head={headW.shape}")
            blocks = _loadOrnamentBlocks(archive, dilations)
            logPriors: tuple[float, ...] | None = None
            if "meta_log_class_priors" in archive.files:
                lpArr = np.asarray(archive["meta_log_class_priors"], dtype=np.float64).reshape(-1)
                if lpArr.shape == (_ORNAMENT_NUM_CLASSES,) and bool(np.all(np.isfinite(lpArr))):
                    logPriors = tuple(float(v) for v in lpArr)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Corrupt OrnamentTCN artifact '{path}': {exc}") from exc
    loaded = DilatedTcnOrnamentWeights(
        np.ascontiguousarray(stemW.T), np.ascontiguousarray(stemB), blocks,
        np.ascontiguousarray(headW.T), np.ascontiguousarray(headB), temp, logPriors,
    )
    _ORNAMENT_WEIGHT_CACHE[cacheKey] = loaded
    return loaded


def predictOrnamentPosteriors(
    notes: Sequence[NoteEvent], stages: Sequence[Sequence[int]], beatTimesSec: Sequence[float],
    bounds: Sequence[tuple[int, float, float]], fallbackSpb: float,
    *, weights: DilatedTcnOrnamentWeights | None = None, modelPath: Path | None = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
) -> np.ndarray | None:
    """Return calibrated `[S, 4]` probabilities over `(normal, acciaccatura, arp_roll, free_cadenza)` or None."""
    w = weights if weights is not None else loadNeuralOrnamentPrior(modelPath)
    if w is None or not stages:
        return None
    logits = np.clip(_forwardOrnamentTcn(extractOrnamentStageFeatures(notes, stages, beatTimesSec, bounds, fallbackSpb), w) / w.temperature, -30.0, 30.0)
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs /= np.sum(probs, axis=1, keepdims=True)
    return probs


def resolveOrnamentLogPriors(modelPath: Path | None = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH) -> tuple[float, ...]:
    w = loadNeuralOrnamentPrior(modelPath)
    if w is not None and w.logClassPriors is not None:
        return w.logClassPriors
    return _DEFAULT_ORNAMENT_LOG_PRIORS


def ornamentStageUnaryBias(
    probs: np.ndarray | None, stageIdx: int, classIdx: int,
    *, logClassPriors: Sequence[float] | None = None,
) -> float:
    """Bounded pure Bayes-factor unary adjustment in `[-0.35, +0.35]` (exact 0.0 when probs is None)."""
    if probs is None or stageIdx < 0 or stageIdx >= int(probs.shape[0]):
        return 0.0
    pCls = float(np.clip(probs[stageIdx, classIdx], 1e-6, 1.0 - 1e-6))
    pNorm = float(np.clip(probs[stageIdx, 0], 1e-6, 1.0 - 1e-6))
    priors = logClassPriors if (logClassPriors is not None and len(logClassPriors) == _ORNAMENT_NUM_CLASSES) else _DEFAULT_ORNAMENT_LOG_PRIORS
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
    if meanIoi <= 1e-4:
        return False
    return (float(np.std(iois)) / meanIoi) < 0.18


def fuseCadenzaPriorBudget(
    eh4Prob: float | None = None, bh2Prob: float | None = None, barNodeBias: float = 0.0,
) -> float:
    """Unify B-H2 + E-H4 into one Domain-2 cadenza slot (`<= B2`) plus positive-only Domain-3 slot (`<= B3Pos`)."""
    ornBud = DOMAIN_BUDGETS["ornament"]
    b2Cap, b3Cap = float(ornBud["B2"]), float(ornBud["B3Pos"])
    llrs: list[float] = []
    if eh4Prob is not None:
        pe = float(np.clip(eh4Prob, 1e-4, 1.0 - 1e-4))
        llrs.append(math.log(pe / (1.0 - pe)))
    if bh2Prob is not None:
        pb = float(np.clip(bh2Prob, 1e-4, 1.0 - 1e-4))
        llrs.append(math.log(pb / (1.0 - pb)))
    d2 = max(-b2Cap, min(b2Cap, sum(llrs) / float(len(llrs)))) if llrs else 0.0
    d3 = max(0.0, min(b3Cap, float(barNodeBias)))
    return float(d2 + d3)
