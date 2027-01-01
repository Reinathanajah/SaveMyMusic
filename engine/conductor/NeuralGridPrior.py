"""Pure-NumPy zero-alloc folded-BN Dilated-TCN per-beat subdivision grid prior (`E-H3`)."""
from __future__ import annotations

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

DEFAULT_GRID_PRIOR_MODEL_PATH: Path = DATA_DIR / "models" / "edge_heads" / "grid_subdiv_tcn_v3.npz"
GRID_PRIOR_FEATURE_DIM: int = 24
GRID_PRIOR_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16)
_GRID_PRIOR_NUM_CLASSES: int = 4
_GRID_PRIOR_STEPS: tuple[int, ...] = (6, 8, 4, 3)
_GRID_B2_CAP: float = 0.045


@dataclass(frozen=True, slots=True)
class DilatedTcnGridWeights:
    stemWeightT: np.ndarray
    stemBias: np.ndarray
    blocks: tuple[TcnBlockWeights, ...]
    headWeightT: np.ndarray
    headBias: np.ndarray
    temperature: float
    defaultLambda: float
    logClassPriors: np.ndarray | None = None


_GRID_WEIGHT_CACHE: dict[tuple[str, int, int], DilatedTcnGridWeights] = {}


def _fillVectorizedSnapAndTuplets(
    feats: np.ndarray, bIds: np.ndarray, flat: np.ndarray, invCnt: np.ndarray, nBeats: int,
) -> None:
    p24 = flat * 24.0
    sameBeat = (bIds[1:] == bIds[:-1]) if bIds.size > 1 else np.empty(0, dtype=bool)
    for gIdx, step in enumerate(_GRID_PRIOR_STEPS):
        snapped = np.rint(p24 / float(step)) * float(step)
        errs = np.abs(p24 - snapped) * (1.0 / 24.0)
        feats[:, gIdx] = (np.bincount(bIds, weights=errs, minlength=nBeats) * invCnt).astype(np.float32)
        maxErr = np.zeros(nBeats, dtype=np.float64)
        np.maximum.at(maxErr, bIds, errs)
        feats[:, 4 + gIdx] = maxErr.astype(np.float32)
        if sameBeat.size:
            coll = (sameBeat & (snapped[1:] == snapped[:-1])).astype(np.float64)
            feats[:, 8 + gIdx] = (np.bincount(bIds[1:], weights=coll, minlength=nBeats) * invCnt).astype(np.float32)
    t3 = ((np.abs(flat - 1.0 / 3.0) <= 0.045) | (np.abs(flat - 2.0 / 3.0) <= 0.045)).astype(np.float64)
    t6 = ((np.abs(flat - 1.0 / 6.0) <= 0.035) | (np.abs(flat - 5.0 / 6.0) <= 0.035)).astype(np.float64)
    t8 = (
        (np.abs(flat - 0.125) <= 0.030) | (np.abs(flat - 0.375) <= 0.030)
        | (np.abs(flat - 0.625) <= 0.030) | (np.abs(flat - 0.875) <= 0.030)
    ).astype(np.float64)
    feats[:, 21] = (np.bincount(bIds, weights=t3, minlength=nBeats) * invCnt).astype(np.float32)
    feats[:, 22] = (np.bincount(bIds, weights=t6, minlength=nBeats) * invCnt).astype(np.float32)
    feats[:, 23] = (np.bincount(bIds, weights=t8, minlength=nBeats) * invCnt).astype(np.float32)


def _fillBeatIntervalStats(feats: np.ndarray, beatAttacks: list[list[float]]) -> tuple[list[int], list[float]]:
    n = len(beatAttacks)
    bIdList: list[int] = []
    flatList: list[float] = []
    medDts = [0.0] * n
    minDts = [0.0] * n
    maxDts = [0.0] * n
    spans = [0.0] * n
    firstOnsets = [0.0] * n
    for bIdx, rawAtt in enumerate(beatAttacks):
        cnt = len(rawAtt)
        if cnt == 0:
            continue
        att = sorted(rawAtt) if cnt >= 2 else rawAtt
        bIdList.extend([bIdx] * cnt)
        flatList.extend(att)
        firstOnsets[bIdx] = max(0.0, min(1.0, att[0]))
        if cnt >= 2:
            dts = sorted(max(0.0, att[k + 1] - att[k]) for k in range(cnt - 1))
            mid = len(dts) // 2
            med = dts[mid] if (len(dts) & 1) else 0.5 * (dts[mid - 1] + dts[mid])
            medDts[bIdx] = min(1.0, med)
            minDts[bIdx] = min(1.0, dts[0])
            maxDts[bIdx] = min(1.0, dts[-1])
            spans[bIdx] = min(1.0, max(0.0, att[-1] - att[0]))
    feats[:, 14] = medDts
    feats[:, 15] = minDts
    feats[:, 16] = maxDts
    feats[:, 17] = spans
    feats[:, 18] = firstOnsets
    return bIdList, flatList


def extractBeatGridFeatures(beatAttacks: list[list[float]], beatDurs: list[float], medianSpb: float) -> np.ndarray:
    """Extract 24-D tempo-aware subdivision features `[B, 24]` for a beat sequence."""
    nBeats = len(beatAttacks)
    if nBeats == 0:
        return np.zeros((0, GRID_PRIOR_FEATURE_DIM), dtype=np.float32)
    feats = np.zeros((nBeats, GRID_PRIOR_FEATURE_DIM), dtype=np.float32)
    fbSpb = max(0.12, float(medianSpb))
    nD = len(beatDurs)
    spbs = np.full(nBeats, fbSpb, dtype=np.float64)
    if nD > 0:
        spbs[: min(nBeats, nD)] = np.asarray(beatDurs[: min(nBeats, nD)], dtype=np.float64)
    if nD >= 5:
        medW = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(spbs[: min(nBeats, nD)], 2, mode="edge"), 5), axis=1)
        locMed = np.full(nBeats, fbSpb, dtype=np.float64)
        locMed[: len(medW)] = medW
    else:
        locMed = np.full(nBeats, float(np.median(spbs[:nD])) if nD > 0 else fbSpb, dtype=np.float64)
    cnts = np.fromiter((len(a) for a in beatAttacks), dtype=np.float64, count=nBeats)
    feats[:, 12] = np.minimum(1.0, cnts * 0.125).astype(np.float32)
    feats[:, 13] = (cnts == 0.0).astype(np.float32)
    feats[:, 19] = np.clip(np.log2(np.maximum(0.12, spbs) / 0.50) * 0.5, -1.5, 1.5).astype(np.float32)
    feats[:, 20] = np.clip((spbs / np.maximum(0.12, locMed)) - 1.0, -1.0, 1.0).astype(np.float32)
    bIdList, flatList = _fillBeatIntervalStats(feats, beatAttacks)
    if flatList:
        invCnt = np.where(cnts > 0.0, 1.0 / np.maximum(1.0, cnts), 0.0)
        _fillVectorizedSnapAndTuplets(
            feats, np.asarray(bIdList, dtype=np.intp), np.asarray(flatList, dtype=np.float64), invCnt, nBeats,
        )
    return feats


def loadNeuralGridPrior(modelPath: Path | None = DEFAULT_GRID_PRIOR_MODEL_PATH) -> DilatedTcnGridWeights | None:
    """Load cached folded-BN Beat-Subdivision TCN weights (.npz or .safetensors); None disables."""
    if modelPath is None:
        return None
    path = Path(modelPath)
    if not path.is_file():
        raise FileNotFoundError(f"GridSubdiv TCN weights not found: {path}")
    cacheKey = cacheKeyForPath(path)
    if cacheKey in _GRID_WEIGHT_CACHE:
        return _GRID_WEIGHT_CACHE[cacheKey]
    tensors, meta = readTcnArtifact(path)
    dilations = parseDilationsMeta(meta, GRID_PRIOR_DILATIONS)
    temperature = parsePositiveMeta(meta, "temperature", "1.0", 0.05)
    defaultLambda = parsePositiveMeta(meta, "default_lambda", "0.024", 0.0)
    stemW = requireTcnTensor(tensors, "stem.weight", 2)
    stemB = requireTcnTensor(tensors, "stem.bias", 1)
    headW = requireTcnTensor(tensors, "head.weight", 2)
    headB = requireTcnTensor(tensors, "head.bias", 1)
    if stemW.shape[1] != GRID_PRIOR_FEATURE_DIM or headW.shape[0] != _GRID_PRIOR_NUM_CLASSES:
        raise ValueError(f"Invalid GridTCN dims: stem={stemW.shape}, head={headW.shape}")
    logPriorsRaw = meta.get("log_class_priors", "").strip()
    logClassPriors: np.ndarray | None = None
    if logPriorsRaw:
        vals = np.array([float(t.strip()) for t in logPriorsRaw.split(",") if t.strip()], dtype=np.float64)
        if vals.shape != (_GRID_PRIOR_NUM_CLASSES,) or not bool(np.all(np.isfinite(vals))):
            raise ValueError(f"Invalid GridTCN metadata 'log_class_priors': {logPriorsRaw!r}")
        logClassPriors = vals
    loaded = DilatedTcnGridWeights(
        np.ascontiguousarray(stemW.T), np.ascontiguousarray(stemB), loadTcnBlocks(tensors, dilations),
        np.ascontiguousarray(headW.T), np.ascontiguousarray(headB), temperature, defaultLambda, logClassPriors,
    )
    _GRID_WEIGHT_CACHE[cacheKey] = loaded
    return loaded


def _clampPrestissimoSpilloverBias(out: np.ndarray, beatAttacks: list[list[float]], beatDurs: list[float]) -> None:
    nB = len(beatAttacks)
    for b, att in enumerate(beatAttacks):
        if len(att) < 4 or float(beatDurs[b]) >= 0.36:
            continue
        norm16 = (sum(abs(f - round(f * 4) / 4.0) for f in att) / float(len(att))) * 4.0
        norm24 = (sum(abs(f - round(f * 6) / 6.0) for f in att) / float(len(att))) * 6.0
        ternNbrs = 0
        for nb in (b - 1, b + 1):
            if 0 <= nb < nB and len(beatAttacks[nb]) in (3, 6):
                nbAtt = beatAttacks[nb]
                nbNorm24 = (sum(abs(f - round(f * 6) / 6.0) for f in nbAtt) / float(len(nbAtt))) * 6.0
                nbNorm16 = (sum(abs(f - round(f * 4) / 4.0) for f in nbAtt) / float(len(nbAtt))) * 4.0
                if nbNorm24 + 0.04 < nbNorm16:
                    ternNbrs += 1
        if not (len(att) == 6 and norm24 < 0.16 and norm24 + 0.05 < norm16 and ternNbrs >= 1):
            damp = 0.010 if (len(att) <= 5 and norm16 <= norm24 + 0.08) else 0.0
            out[b, 2] = min(_GRID_B2_CAP, max(damp, float(out[b, 2])))
            out[b, 0] = max(-_GRID_B2_CAP, min(0.0, float(out[b, 0])))


def predictBeatGridPotentials(
    beatAttacks: list[list[float]], beatDurs: list[float], medianSpb: float,
    *, weights: DilatedTcnGridWeights | None = None, modelPath: Path | None = DEFAULT_GRID_PRIOR_MODEL_PATH,
) -> np.ndarray | None:
    """Return bounded per-beat unary cost adjustments `[B, 4]` for `("1/16","1/12","1/24","1/32")` or None."""
    w = weights if weights is not None else loadNeuralGridPrior(modelPath)
    if w is None or not beatAttacks:
        return None
    h = forwardTcnHidden(extractBeatGridFeatures(beatAttacks, beatDurs, medianSpb), w.stemWeightT, w.stemBias, w.blocks, headName="grid")
    logits = np.clip((h @ w.headWeightT + w.headBias).astype(np.float64) / w.temperature, -30.0, 30.0)
    if w.logClassPriors is not None:
        logits = logits - w.logClassPriors[None, :]
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = np.clip(probs / np.sum(probs, axis=1, keepdims=True), 0.01, 0.99)
    out = np.clip(-float(w.defaultLambda) * np.log(probs / 0.25), -_GRID_B2_CAP, _GRID_B2_CAP)
    _clampPrestissimoSpilloverBias(out, beatAttacks, beatDurs)
    emptyMask = np.array([len(att) == 0 for att in beatAttacks], dtype=bool)
    if bool(np.any(emptyMask)):
        out[emptyMask] = 0.0
    return out


__all__ = [
    "DEFAULT_GRID_PRIOR_MODEL_PATH", "DilatedTcnGridWeights",
    "GRID_PRIOR_DILATIONS", "GRID_PRIOR_FEATURE_DIM",
    "extractBeatGridFeatures", "loadNeuralGridPrior", "predictBeatGridPotentials",
]
