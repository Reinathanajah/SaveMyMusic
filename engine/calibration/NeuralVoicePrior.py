"""Pure-NumPy zero-alloc folded-BN Dilated-TCN voice-allocation prior (`E-H5`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import zipfile

import numpy as np

from engine.Config import DATA_DIR
from engine.Schema import NoteEvent

DEFAULT_VOICE_PRIOR_MODEL_PATH: Path = DATA_DIR / "models" / "edge_heads" / "voice_alloc_tcn_v1.npz"
VOICE_PRIOR_FEATURE_DIM: int = 20
VOICE_PRIOR_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
_MAX_OVERLAP_LOOK: int = 24


@dataclass(frozen=True, slots=True)
class VoiceTcnBlockWeights:
    dilation: int
    dwW0: np.ndarray
    dwW1: np.ndarray
    dwW2: np.ndarray
    dwBias: np.ndarray
    pwWeightT: np.ndarray
    pwBias: np.ndarray


@dataclass(frozen=True, slots=True)
class DilatedTcnVoiceWeights:
    stemWeightT: np.ndarray
    stemBias: np.ndarray
    blocks: tuple[VoiceTcnBlockWeights, ...]
    splitHeadWeightT: np.ndarray
    splitHeadBias: np.ndarray
    v2HeadWeightT: np.ndarray
    v2HeadBias: np.ndarray
    splitTemperature: float
    v2Temperature: float


_VOICE_WEIGHT_CACHE: dict[tuple[str, int, int], DilatedTcnVoiceWeights] = {}


def _overlapAndRestrikeFeatures(
    p: np.ndarray, on: np.ndarray, off: np.ndarray, spbArr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(p.shape[0])
    abv, blw = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    remAbv, remBlw = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    futCov, restrike = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    for k in range(1, min(_MAX_OVERLAP_LOOK, max(0, n - 1)) + 1):
        rem, dt = off[:-k] - on[k:], on[k:] - on[:-k]
        act = (rem > 0.025) & (dt > 0.025)
        sameP = (np.abs(p[:-k] - p[k:]) < 0.5) & (on[k:] < off[:-k] + 0.04) & (dt > 0.02)
        restrike[:-k] = np.where(sameP, 1.0, restrike[:-k])
        if not bool(np.any(act)):
            continue
        hi, lo = act & (p[:-k] > p[k:] + 0.5), act & (p[:-k] < p[k:] - 0.5)
        abv[k:] += hi.astype(np.float32)
        blw[k:] += lo.astype(np.float32)
        remRatio = np.clip(rem / spbArr[k:], 0.0, 3.0).astype(np.float32)
        remAbv[k:] = np.where(hi, np.maximum(remAbv[k:], remRatio), remAbv[k:])
        remBlw[k:] = np.where(lo, np.maximum(remBlw[k:], remRatio), remBlw[k:])
        futCov[:-k] += act.astype(np.float32)
    return (
        np.minimum(1.0, abv / 3.0), np.minimum(1.0, blw / 3.0),
        remAbv, remBlw, np.minimum(1.0, futCov / 3.0), restrike,
    )


def _clusterNoteStats(
    p: np.ndarray, on: np.ndarray, dur: np.ndarray, effChordWindow: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n, win = int(p.shape[0]), max(0.005, float(effChordWindow))
    cSize, cRank, cSpan = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    cTopP, cMaxD, cMinD, cTopD = p.copy(), dur.copy(), dur.copy(), dur.copy()
    sIdx = 0
    while sIdx < n:
        eIdx = sIdx + 1
        while eIdx < n and (on[eIdx] - on[sIdx]) <= win:
            eIdx += 1
        m = eIdx - sIdx
        if m > 1:
            ps, ds = p[sIdx:eIdx], dur[sIdx:eIdx]
            topIdx = int(np.argmax(ps))
            order = np.argsort(-ps, kind="mergesort")
            ranks = np.empty(m, dtype=np.float32)
            ranks[order] = np.arange(m, dtype=np.float32) / float(m - 1)
            cSize[sIdx:eIdx], cRank[sIdx:eIdx] = min(1.0, float(m - 1) / 4.0), ranks
            cSpan[sIdx:eIdx] = min(2.0, float(np.max(ps) - np.min(ps)) / 24.0)
            cTopP[sIdx:eIdx], cTopD[sIdx:eIdx] = float(ps[topIdx]), float(ds[topIdx])
            cMaxD[sIdx:eIdx], cMinD[sIdx:eIdx] = float(np.max(ds)), float(np.min(ds))
        sIdx = eIdx
    return cSize, cRank, cSpan, cTopP, cMaxD, cMinD, cTopD


def computeNoteLocalSpbs(
    notes: Sequence[NoteEvent], beatTimesSec: Sequence[float] | None, tempoBpm: float | None,
) -> np.ndarray:
    fb = (60.0 / max(20.0, float(tempoBpm))) if (tempoBpm is not None and math.isfinite(float(tempoBpm)) and float(tempoBpm) > 0.0) else 0.50
    fb = float(np.clip(fb, 0.15, 2.5))
    n = len(notes)
    if n == 0 or not beatTimesSec or len(beatTimesSec) < 2:
        return np.full(n, fb, dtype=np.float64)
    bts = np.asarray(beatTimesSec, dtype=np.float64)
    on = np.asarray([float(x.onsetSec) for x in notes], dtype=np.float64)
    idx = np.clip(np.searchsorted(bts, on, side="right") - 1, 0, len(bts) - 2)
    dts = bts[idx + 1] - bts[idx]
    return np.where((dts >= 0.15) & (dts <= 2.5), dts, fb)


def extractVoiceNoteFeatures(
    notes: Sequence[NoteEvent], effChordWindow: float = 0.045, localSpb: float = 0.5,
    localSpbs: Sequence[float] | None = None,
) -> np.ndarray:
    """Extract 20 overlap, register, duration-ratio, and melodic-continuity features `[N, 20]` (float32)."""
    n = len(notes)
    if n == 0:
        return np.zeros((0, VOICE_PRIOR_FEATURE_DIM), dtype=np.float32)
    spb = max(0.15, float(localSpb))
    spbArr = np.clip(np.asarray(localSpbs, dtype=np.float64), 0.15, 2.5) if (localSpbs is not None and len(localSpbs) == n) else np.full(n, spb, dtype=np.float64)
    p = np.asarray([float(x.midiPitch) for x in notes], dtype=np.float64)
    on = np.asarray([float(x.onsetSec) for x in notes], dtype=np.float64)
    off = np.asarray([max(float(x.onsetSec) + 0.02, float(x.offsetSec)) for x in notes], dtype=np.float64)
    dur = np.maximum(0.02, off - on)
    abv, blw, remAbv, remBlw, futCov, restrike = _overlapAndRestrikeFeatures(p, on, off, spbArr)
    cSize, cRank, cSpan, cTopP, cMaxD, cMinD, cTopD = _clusterNoteStats(p, on, dur, effChordWindow)
    dtPrev, dtNext, dpPrev, dpNext = spbArr.copy(), spbArr.copy(), np.zeros(n), np.zeros(n)
    if n > 1:
        diffs, dp = np.maximum(0.0, np.diff(on)), np.diff(p)
        dtPrev[1:], dtNext[:-1], dpPrev[1:], dpNext[:-1] = diffs, diffs, dp, dp

    feats = np.zeros((n, VOICE_PRIOR_FEATURE_DIM), dtype=np.float32)
    feats[:, 0], feats[:, 1], feats[:, 2], feats[:, 3], feats[:, 4], feats[:, 5] = abv, blw, remAbv, remBlw, futCov, restrike
    feats[:, 6], feats[:, 7] = ((p - 60.0) / 24.0), np.clip((p - float(np.median(p))) / 12.0, -3.0, 3.0)
    feats[:, 8], feats[:, 9], feats[:, 10] = cSize, cRank, cSpan
    feats[:, 11], feats[:, 12] = np.clip((cTopP - p) / 12.0, 0.0, 3.0), np.clip(dur / spbArr, 0.0, 4.0)
    feats[:, 13] = np.clip(np.log((dur + 0.02) / (cMaxD + 0.02)) / 2.5, -2.0, 2.0)
    feats[:, 14] = np.clip(np.log((dur + 0.02) / (cMinD + 0.02)) / 2.5, -2.0, 2.0)
    feats[:, 15] = np.clip((dur - cTopD) / spbArr, -3.0, 3.0)
    feats[:, 16] = np.clip(np.log1p(dtPrev / 0.05) / 3.5, 0.0, 2.0)
    feats[:, 17] = np.clip(np.log1p(dtNext / 0.05) / 3.5, 0.0, 2.0)
    feats[:, 18] = np.clip(dpPrev / 12.0, -3.0, 3.0)
    feats[:, 19] = np.clip(np.minimum(np.abs(dpPrev), np.abs(dpNext)) / 12.0, 0.0, 2.0)
    return feats


def _forwardVoiceTcn(feats: np.ndarray, w: DilatedTcnVoiceWeights) -> tuple[np.ndarray, np.ndarray]:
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
    return (
        (h @ w.splitHeadWeightT + w.splitHeadBias).reshape(-1).astype(np.float64),
        (h @ w.v2HeadWeightT + w.v2HeadBias).reshape(-1).astype(np.float64),
    )


def _requireTensor(archive: np.lib.npyio.NpzFile, key: str, expectedNdim: int) -> np.ndarray:
    if key not in archive.files:
        raise ValueError(f"Missing VoiceTCN tensor '{key}'")
    arr = np.asarray(archive[key], dtype=np.float32)
    if arr.ndim != expectedNdim or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Invalid VoiceTCN tensor '{key}': shape={arr.shape}, expected ndim={expectedNdim}")
    return arr


def _loadVoiceBlocks(archive: np.lib.npyio.NpzFile, dilations: tuple[int, ...]) -> tuple[VoiceTcnBlockWeights, ...]:
    out: list[VoiceTcnBlockWeights] = []
    for idx, dil in enumerate(dilations):
        dwW = _requireTensor(archive, f"blocks.{idx}.dw.weight", 3)[:, 0, :]
        pwW = _requireTensor(archive, f"blocks.{idx}.pw.weight", 3)[:, :, 0]
        out.append(VoiceTcnBlockWeights(
            dil, np.ascontiguousarray(dwW[:, 0]), np.ascontiguousarray(dwW[:, 1]), np.ascontiguousarray(dwW[:, 2]),
            np.ascontiguousarray(_requireTensor(archive, f"blocks.{idx}.dw.bias", 1)),
            np.ascontiguousarray(pwW.T), np.ascontiguousarray(_requireTensor(archive, f"blocks.{idx}.pw.bias", 1)),
        ))
    return tuple(out)


def _readPosScalar(archive: np.lib.npyio.NpzFile, key: str, defaultVal: float) -> float:
    val = float(np.asarray(archive[key]).reshape(-1)[0]) if key in archive.files else defaultVal
    if not (math.isfinite(val) and val >= 0.05):
        raise ValueError(f"Invalid VoiceTCN metadata '{key}': {val!r}")
    return val


def loadNeuralVoicePrior(modelPath: Path | None = None) -> DilatedTcnVoiceWeights | None:
    """Load cached folded-BN Voice Allocation TCN `.npz` weights; return None if absent, fail loud on corruption."""
    if modelPath is None or not Path(modelPath).is_file():
        return None
    path = Path(modelPath)
    st = path.stat()
    cacheKey = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    if cacheKey in _VOICE_WEIGHT_CACHE:
        return _VOICE_WEIGHT_CACHE[cacheKey]
    try:
        with np.load(str(path), allow_pickle=False) as archive:
            dilRaw = archive["meta_dilations"] if "meta_dilations" in archive.files else np.asarray(VOICE_PRIOR_DILATIONS)
            dilations = tuple(int(v) for v in np.asarray(dilRaw).reshape(-1))
            sTemp, vTemp = _readPosScalar(archive, "meta_split_temperature", 1.0), _readPosScalar(archive, "meta_v2_temperature", 1.0)
            stemW, stemB = _requireTensor(archive, "stem.weight", 2), _requireTensor(archive, "stem.bias", 1)
            if stemW.shape[1] != VOICE_PRIOR_FEATURE_DIM:
                raise ValueError(f"Expected {VOICE_PRIOR_FEATURE_DIM} voice features, got {stemW.shape[1]}")
            blocks = _loadVoiceBlocks(archive, dilations)
            sHeadW, sHeadB = _requireTensor(archive, "split_head.weight", 2), _requireTensor(archive, "split_head.bias", 1)
            vHeadW, vHeadB = _requireTensor(archive, "v2_head.weight", 2), _requireTensor(archive, "v2_head.bias", 1)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Corrupt VoiceTCN artifact '{path}': {exc}") from exc
    loaded = DilatedTcnVoiceWeights(
        np.ascontiguousarray(stemW.T), np.ascontiguousarray(stemB), blocks,
        np.ascontiguousarray(sHeadW.T), np.ascontiguousarray(sHeadB),
        np.ascontiguousarray(vHeadW.T), np.ascontiguousarray(vHeadB), sTemp, vTemp,
    )
    _VOICE_WEIGHT_CACHE[cacheKey] = loaded
    return loaded


def predictVoiceAllocationProbs(
    notes: Sequence[NoteEvent], effChordWindow: float = 0.045, localSpb: float = 0.5,
    *, weights: DilatedTcnVoiceWeights | None = None, modelPath: Path | None = DEFAULT_VOICE_PRIOR_MODEL_PATH,
    localSpbs: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return calibrated `(P(split_v1_v2)[N], P(voice_2_member)[N])` in `[0, 1]` or None when absent."""
    w = weights if weights is not None else loadNeuralVoicePrior(modelPath)
    if w is None or not notes:
        return None
    sLog, vLog = _forwardVoiceTcn(
        extractVoiceNoteFeatures(notes, effChordWindow=effChordWindow, localSpb=localSpb, localSpbs=localSpbs), w
    )
    return (
        1.0 / (1.0 + np.exp(-np.clip(sLog / w.splitTemperature, -30.0, 30.0))),
        1.0 / (1.0 + np.exp(-np.clip(vLog / w.v2Temperature, -30.0, 30.0))),
    )


def resolveNeuralSplitTier(
    voicePriors: tuple[np.ndarray, np.ndarray] | None, startIdx: int, clLen: int, localSpb: float | None,
) -> tuple[float, float]:
    """Return bounded `(minDiff, minRatio)` duration split thresholds modulated by `E-H5` (default `(0.50, 2.5)`)."""
    if voicePriors is None or clLen < 2:
        return 0.50, 2.5
    pS, pV = voicePriors[0][startIdx : startIdx + clLen], voicePriors[1][startIdx : startIdx + clLen]
    meanSplit, maxV2, minV2 = float(np.mean(pS)), float(np.max(pV)), float(np.min(pV))
    if meanSplit >= 0.65 and maxV2 >= 0.60 and minV2 <= 0.45:
        spb = float(localSpb) if localSpb is not None else 0.50
        return max(0.28, min(0.45, 0.65 * spb)), 2.0
    if meanSplit <= 0.12 and maxV2 <= 0.15:
        return 0.65, 3.0
    return 0.50, 2.5


def resolveNeuralCounterpointFlags(
    voicePriors: tuple[np.ndarray, np.ndarray] | None, startIdx: int, clLen: int,
) -> tuple[bool, bool]:
    """Return bounded `(boostLhCounterpoint, vetoFalseCounterpoint)` flags from `E-H5`."""
    if voicePriors is None or clLen <= 0:
        return False, False
    pS = float(np.mean(voicePriors[0][startIdx : startIdx + clLen]))
    pV = float(np.mean(voicePriors[1][startIdx : startIdx + clLen]))
    return (pS >= 0.72 and pV >= 0.68), (pS <= 0.08 and pV <= 0.08)
