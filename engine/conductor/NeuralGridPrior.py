"""Pure-NumPy zero-alloc folded-BN Dilated-TCN per-beat subdivision grid prior."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import zipfile

import numpy as np
from safetensors import safe_open

from engine.Config import DATA_DIR
from engine.coupled.DomainFusionContract import DOMAIN_BUDGETS

DEFAULT_GRID_PRIOR_MODEL_PATH: Path = DATA_DIR / "models" / "edge_heads" / "grid_subdiv_tcn_v3.npz"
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
    bIdList: list[int] = []
    flatList: list[float] = []
    r14, r15, r16, r17, r18 = [0.0] * len(beatAttacks), [0.0] * len(beatAttacks), [0.0] * len(beatAttacks), [0.0] * len(beatAttacks), [0.0] * len(beatAttacks)
    for bIdx, rawAtt in enumerate(beatAttacks):
        cnt = len(rawAtt)
        if cnt == 0:
            continue
        att = sorted(rawAtt) if cnt >= 2 else rawAtt
        bIdList.extend([bIdx] * cnt)
        flatList.extend(att)
        f0 = att[0]
        r18[bIdx] = 0.0 if f0 < 0.0 else (1.0 if f0 > 1.0 else f0)
        if cnt >= 2:
            dts = sorted(max(0.0, att[k + 1] - att[k]) for k in range(cnt - 1))
            mid = len(dts) // 2
            med = dts[mid] if (len(dts) & 1) else 0.5 * (dts[mid - 1] + dts[mid])
            r14[bIdx], r15[bIdx], r16[bIdx] = min(1.0, med), min(1.0, dts[0]), min(1.0, dts[-1])
            r17[bIdx] = min(1.0, max(0.0, att[-1] - att[0]))
    feats[:, 14], feats[:, 15], feats[:, 16], feats[:, 17], feats[:, 18] = r14, r15, r16, r17, r18
    return bIdList, flatList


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


def _requireTensor(tensors: dict[str, np.ndarray], key: str, expectedNdim: int) -> np.ndarray:
    if key not in tensors:
        raise ValueError(f"Missing GridTCN tensor '{key}'")
    arr = np.asarray(tensors[key], dtype=np.float32)
    if arr.ndim != expectedNdim or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Invalid GridTCN tensor '{key}': shape={arr.shape}, expected ndim={expectedNdim}")
    return arr


def _parsePosMeta(meta: dict[str, str], key: str, defaultVal: str, minVal: float) -> float:
    val = float(meta.get(key, defaultVal))
    if not (math.isfinite(val) and val >= minVal):
        raise ValueError(f"Invalid GridTCN metadata '{key}': {val!r}")
    return val


def _loadGridBlocks(tensors: dict[str, np.ndarray], dilations: tuple[int, ...]) -> tuple[GridTcnBlockWeights, ...]:
    blocks: list[GridTcnBlockWeights] = []
    for idx, dil in enumerate(dilations):
        dwW = _requireTensor(tensors, f"blocks.{idx}.dw.weight", 3)[:, 0, :]
        dwB = _requireTensor(tensors, f"blocks.{idx}.dw.bias", 1)
        pwW = _requireTensor(tensors, f"blocks.{idx}.pw.weight", 3)[:, :, 0]
        pwB = _requireTensor(tensors, f"blocks.{idx}.pw.bias", 1)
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


def _readGridPayload(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    if path.suffix.lower() == ".npz":
        try:
            with np.load(str(path), allow_pickle=False) as archive:
                tensors: dict[str, np.ndarray] = {}
                meta: dict[str, str] = {}
                for k in archive.files:
                    arr = np.asarray(archive[k])
                    if k == "meta_dilations":
                        meta["dilations"] = ",".join(str(int(v)) for v in arr.reshape(-1))
                    elif k == "meta_log_class_priors":
                        meta["log_class_priors"] = ",".join(str(float(v)) for v in arr.reshape(-1))
                    elif k.startswith("meta_"):
                        meta[k[5:]] = str(float(arr.reshape(-1)[0]))
                    else:
                        tensors[k] = arr
                return tensors, meta
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            raise ValueError(f"Corrupt GridTCN .npz artifact '{path}': {exc}") from exc
    with safe_open(str(path), framework="numpy") as reader:
        meta = dict(reader.metadata() or {})
        tensors = {k: np.asarray(reader.get_tensor(k)) for k in reader.keys()}
        return tensors, meta


def loadNeuralGridPrior(modelPath: Path | None = DEFAULT_GRID_PRIOR_MODEL_PATH) -> DilatedTcnGridWeights | None:
    """Load cached folded-BN Beat-Subdivision TCN weights (.npz or .safetensors); None disables, fail loud on corruption."""
    if modelPath is None:
        return None
    path = Path(modelPath)
    if not path.is_file():
        return None
    st = path.stat()
    cacheKey = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    cached = _GRID_WEIGHT_CACHE.get(cacheKey)
    if cached is not None:
        return cached
    tensors, meta = _readGridPayload(path)
    dilRaw = meta.get("dilations", ",".join(str(d) for d in GRID_PRIOR_DILATIONS))
    dilations = tuple(int(tok.strip()) for tok in dilRaw.split(",") if tok.strip())
    temperature = _parsePosMeta(meta, "temperature", "1.0", 0.05)
    defaultLambda = _parsePosMeta(meta, "default_lambda", "0.024", 0.0)
    stemW = _requireTensor(tensors, "stem.weight", 2)
    stemB = _requireTensor(tensors, "stem.bias", 1)
    if stemW.shape[1] != GRID_PRIOR_FEATURE_DIM:
        raise ValueError(f"Expected {GRID_PRIOR_FEATURE_DIM} grid features, got {stemW.shape[1]}")
    blocks = _loadGridBlocks(tensors, dilations)
    headW = _requireTensor(tensors, "head.weight", 2)
    headB = _requireTensor(tensors, "head.bias", 1)
    if headW.shape[0] != _GRID_PRIOR_NUM_CLASSES:
        raise ValueError(f"Expected {_GRID_PRIOR_NUM_CLASSES} grid classes, got {headW.shape}")
    logPriorsRaw = meta.get("log_class_priors", "")
    logClassPriors: np.ndarray | None = None
    if logPriorsRaw.strip():
        vals = np.array([float(tok.strip()) for tok in logPriorsRaw.split(",") if tok.strip()], dtype=np.float64)
        if vals.shape != (_GRID_PRIOR_NUM_CLASSES,) or not bool(np.all(np.isfinite(vals))):
            raise ValueError(f"Invalid GridTCN metadata 'log_class_priors': {logPriorsRaw!r}")
        logClassPriors = vals
    loaded = DilatedTcnGridWeights(
        stemWeightT=np.ascontiguousarray(stemW.T),
        stemBias=np.ascontiguousarray(stemB),
        blocks=blocks,
        headWeightT=np.ascontiguousarray(headW.T),
        headBias=np.ascontiguousarray(headB),
        temperature=temperature,
        defaultLambda=defaultLambda,
        logClassPriors=logClassPriors,
    )
    _GRID_WEIGHT_CACHE[cacheKey] = loaded
    return loaded


def _beatPhaseErr(att: list[float], subdiv: int) -> float:
    return sum(abs(f - round(f * subdiv) / float(subdiv)) for f in att) / float(len(att))


def _clampPrestissimoSpilloverBias(
    out: np.ndarray, beatAttacks: list[list[float]], beatDurs: list[float],
) -> None:
    nB = len(beatAttacks)
    b2Cap = float(DOMAIN_BUDGETS["grid"]["B2"])
    for b, att in enumerate(beatAttacks):
        if len(att) < 4 or float(beatDurs[b]) >= 0.36:
            continue
        norm16 = _beatPhaseErr(att, 4) * 4.0
        norm24 = _beatPhaseErr(att, 6) * 6.0
        ternNbrs = 0
        for nb in (b - 1, b + 1):
            if 0 <= nb < nB and len(beatAttacks[nb]) in (3, 6):
                if _beatPhaseErr(beatAttacks[nb], 6) * 6.0 + 0.04 < _beatPhaseErr(beatAttacks[nb], 4) * 4.0:
                    ternNbrs += 1
        trueTern = len(att) == 6 and norm24 < 0.16 and norm24 + 0.05 < norm16 and ternNbrs >= 1
        if not trueTern:
            damp = 0.010 if (len(att) <= 5 and norm16 <= norm24 + 0.08) else 0.0
            out[b, 2] = min(b2Cap, max(damp, float(out[b, 2])))
            out[b, 0] = max(-b2Cap, min(0.0, float(out[b, 0])))


def predictBeatGridPotentials(
    beatAttacks: list[list[float]],
    beatDurs: list[float],
    medianSpb: float,
    *,
    weights: DilatedTcnGridWeights | None = None,
    modelPath: Path | None = DEFAULT_GRID_PRIOR_MODEL_PATH,
) -> np.ndarray | None:
    """Return bounded per-beat unary cost adjustments `[B, 4]` for `("1/16","1/12","1/24","1/32")` or None."""
    w = weights if weights is not None else loadNeuralGridPrior(modelPath)
    if w is None or not beatAttacks:
        return None
    feats = extractBeatGridFeatures(beatAttacks, beatDurs, medianSpb)
    logits = np.clip(_forwardGridTcn(feats, w) / w.temperature, -30.0, 30.0)
    if w.logClassPriors is not None:
        logits = logits - w.logClassPriors[None, :]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=1, keepdims=True)
    probs = np.clip(probs, 0.01, 0.99)
    logOdds = np.log(probs / 0.25)
    b2Cap = float(DOMAIN_BUDGETS["grid"]["B2"])
    out = np.clip(-float(w.defaultLambda) * logOdds, -b2Cap, b2Cap)
    _clampPrestissimoSpilloverBias(out, beatAttacks, beatDurs)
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
