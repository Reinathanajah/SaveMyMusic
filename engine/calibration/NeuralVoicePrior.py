"""Pure-NumPy zero-alloc folded-BN Dilated-TCN voice-allocation prior (`E-H5`)."""
from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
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

DEFAULT_VOICE_PRIOR_MODEL_PATH: Path = DATA_DIR / "models" / "edge_heads" / "voice_alloc_tcn_v1.npz"
VOICE_PRIOR_FEATURE_DIM: int = 20
VOICE_PRIOR_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True, slots=True)
class DilatedTcnVoiceWeights:
    stemWeightT: np.ndarray
    stemBias: np.ndarray
    blocks: tuple[TcnBlockWeights, ...]
    splitHeadWeightT: np.ndarray
    splitHeadBias: np.ndarray
    v2HeadWeightT: np.ndarray
    v2HeadBias: np.ndarray
    splitTemperature: float
    v2Temperature: float
    splitLogPrior: float | None = None
    v2LogPrior: float | None = None


_VOICE_WEIGHT_CACHE: dict[tuple[str, int, int], DilatedTcnVoiceWeights] = {}


def _overlapAndRestrikeFeatures(
    p: np.ndarray,
    on: np.ndarray,
    off: np.ndarray,
    spbArr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(p.shape[0])
    abv = np.zeros(n, dtype=np.float32)
    blw = np.zeros(n, dtype=np.float32)
    remAbv = np.zeros(n, dtype=np.float32)
    remBlw = np.zeros(n, dtype=np.float32)
    futCov = np.zeros(n, dtype=np.float32)
    restrike = np.zeros(n, dtype=np.float32)
    activeHeap: list[tuple[float, int]] = []
    active: dict[int, tuple[float, float, float]] = {}
    for i in range(n):
        oi = float(on[i])
        pi = float(p[i])
        spbi = float(spbArr[i])
        while activeHeap and activeHeap[0][0] <= oi - 0.04:
            _, oldJ = heapq.heappop(activeHeap)
            active.pop(oldJ, None)
        for j, (pj, oj, offj) in active.items():
            dt = oi - oj
            rem = offj - oi
            if abs(pj - pi) < 0.5 and oi < offj + 0.04 and dt > 0.02:
                restrike[j] = 1.0
            if rem > 0.025 and dt > 0.025:
                rRatio = min(3.0, max(0.0, rem / spbi))
                if pj > pi + 0.5:
                    abv[i] += 1.0
                    remAbv[i] = max(remAbv[i], rRatio)
                elif pj < pi - 0.5:
                    blw[i] += 1.0
                    remBlw[i] = max(remBlw[i], rRatio)
                futCov[j] += 1.0
        offi = float(off[i])
        if offi > oi - 0.04:
            heapq.heappush(activeHeap, (offi, i))
            active[i] = (pi, oi, offi)
    return (
        np.minimum(1.0, abv / 3.0),
        np.minimum(1.0, blw / 3.0),
        remAbv,
        remBlw,
        np.minimum(1.0, futCov / 3.0),
        restrike,
    )


def _clusterNoteStats(
    p: np.ndarray,
    on: np.ndarray,
    dur: np.ndarray,
    effChordWindow: float,
    chordClusterIds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(p.shape[0])
    win = max(0.005, float(effChordWindow))
    cSize = np.zeros(n, dtype=np.float32)
    cRank = np.zeros(n, dtype=np.float32)
    cSpan = np.zeros(n, dtype=np.float32)
    cTopP = p.copy()
    cMaxD = dur.copy()
    cMinD = dur.copy()
    cTopD = dur.copy()
    groups: list[list[int]] = []
    if chordClusterIds is not None and len(chordClusterIds) == n and bool(np.all(chordClusterIds >= 0)):
        byCid: dict[int, list[int]] = {}
        for i, cid in enumerate(chordClusterIds):
            byCid.setdefault(int(cid), []).append(i)
        groups = [idxs for idxs in byCid.values() if len(idxs) > 1]
    else:
        sIdx = 0
        while sIdx < n:
            eIdx = sIdx + 1
            while eIdx < n and (on[eIdx] - on[sIdx]) <= win:
                eIdx += 1
            if eIdx - sIdx > 1:
                groups.append(list(range(sIdx, eIdx)))
            sIdx = eIdx
    for idxs in groups:
        m = len(idxs)
        ps = p[idxs]
        ds = dur[idxs]
        order = np.argsort(-ps, kind="mergesort")
        ranks = np.empty(m, dtype=np.float32)
        ranks[order] = np.arange(m, dtype=np.float32) / float(m - 1)
        cSize[idxs] = min(1.0, float(m - 1) / 4.0)
        cRank[idxs] = ranks
        cSpan[idxs] = min(2.0, float(np.max(ps) - np.min(ps)) / 24.0)
        topIdx = int(np.argmax(ps))
        cTopP[idxs] = float(ps[topIdx])
        cTopD[idxs] = float(ds[topIdx])
        cMaxD[idxs] = float(np.max(ds))
        cMinD[idxs] = float(np.min(ds))
    return cSize, cRank, cSpan, cTopP, cMaxD, cMinD, cTopD


def computeNoteLocalSpbs(
    notes: Sequence[NoteEvent],
    beatTimesSec: Sequence[float] | None,
    tempoBpm: float | None,
) -> np.ndarray:
    if tempoBpm is not None and math.isfinite(float(tempoBpm)) and float(tempoBpm) > 0.0:
        fbRaw = 60.0 / max(20.0, float(tempoBpm))
    else:
        fbRaw = 0.50
    fb = float(np.clip(fbRaw, 0.15, 2.5))
    n = len(notes)
    if n == 0 or not beatTimesSec or len(beatTimesSec) < 2:
        return np.full(n, fb, dtype=np.float64)
    bts = np.asarray(beatTimesSec, dtype=np.float64)
    on = np.asarray([float(x.onsetSec) for x in notes], dtype=np.float64)
    idx = np.clip(np.searchsorted(bts, on, side="right") - 1, 0, len(bts) - 2)
    dts = bts[idx + 1] - bts[idx]
    return np.where((dts >= 0.15) & (dts <= 2.5), dts, fb)


def extractVoiceNoteFeatures(
    notes: Sequence[NoteEvent],
    effChordWindow: float = 0.045,
    localSpb: float = 0.5,
    localSpbs: Sequence[float] | None = None,
) -> np.ndarray:
    """Extract 20 overlap, register, duration-ratio, and melodic-continuity features `[N, 20]` (float32)."""
    n = len(notes)
    if n == 0:
        return np.zeros((0, VOICE_PRIOR_FEATURE_DIM), dtype=np.float32)
    spb = max(0.15, float(localSpb))
    if localSpbs is not None and len(localSpbs) == n:
        spbArr = np.clip(np.asarray(localSpbs, dtype=np.float64), 0.15, 2.5)
    else:
        spbArr = np.full(n, spb, dtype=np.float64)
    p = np.asarray([float(x.midiPitch) for x in notes], dtype=np.float64)
    on = np.asarray([float(x.onsetSec) for x in notes], dtype=np.float64)
    off = np.asarray(
        [
            max(float(x.onsetSec) + 0.02, float(x.notatedOffsetSec) if x.notatedOffsetSec is not None else float(x.offsetSec))
            for x in notes
        ],
        dtype=np.float64,
    )
    dur = np.maximum(0.02, off - on)
    abv, blw, remAbv, remBlw, futCov, restrike = _overlapAndRestrikeFeatures(p, on, off, spbArr)
    rawCids = [getattr(x, "chordClusterId", None) for x in notes]
    cidsArr = np.asarray(rawCids, dtype=np.int64) if all(c is not None for c in rawCids) else None
    effWin = min(float(effChordWindow), 0.08 * float(np.median(spbArr)))
    cSize, cRank, cSpan, cTopP, cMaxD, cMinD, cTopD = _clusterNoteStats(p, on, dur, effWin, chordClusterIds=cidsArr)
    dtPrev = spbArr.copy()
    dtNext = spbArr.copy()
    dpPrev = np.zeros(n)
    dpNext = np.zeros(n)
    if n > 1:
        diffs = np.maximum(0.0, np.diff(on))
        dp = np.diff(p)
        dtPrev[1:] = diffs
        dtNext[:-1] = diffs
        dpPrev[1:] = dp
        dpNext[:-1] = dp
    feats = np.zeros((n, VOICE_PRIOR_FEATURE_DIM), dtype=np.float32)
    feats[:, 0] = abv
    feats[:, 1] = blw
    feats[:, 2] = remAbv
    feats[:, 3] = remBlw
    feats[:, 4] = futCov
    feats[:, 5] = restrike
    feats[:, 6] = (p - 60.0) / 24.0
    feats[:, 7] = np.clip((p - float(np.median(p))) / 12.0, -3.0, 3.0)
    feats[:, 8] = cSize
    feats[:, 9] = cRank
    feats[:, 10] = cSpan
    feats[:, 11] = np.clip((cTopP - p) / 12.0, 0.0, 3.0)
    feats[:, 12] = np.clip(dur / spbArr, 0.0, 4.0)
    feats[:, 13] = np.clip(np.log((dur + 0.02) / (cMaxD + 0.02)) / 2.5, -2.0, 2.0)
    feats[:, 14] = np.clip(np.log((dur + 0.02) / (cMinD + 0.02)) / 2.5, -2.0, 2.0)
    feats[:, 15] = np.clip((dur - cTopD) / spbArr, -3.0, 3.0)
    feats[:, 16] = np.clip(np.log1p(dtPrev / 0.05) / 3.5, 0.0, 2.0)
    feats[:, 17] = np.clip(np.log1p(dtNext / 0.05) / 3.5, 0.0, 2.0)
    feats[:, 18] = np.clip(dpPrev / 12.0, -3.0, 3.0)
    feats[:, 19] = np.clip(np.minimum(np.abs(dpPrev), np.abs(dpNext)) / 12.0, 0.0, 2.0)
    return feats


def loadNeuralVoicePrior(
    modelPath: Path | None = DEFAULT_VOICE_PRIOR_MODEL_PATH,
) -> DilatedTcnVoiceWeights | None:
    """Load cached folded-BN Voice Allocation TCN `.npz` weights; None disables, missing path fails loud."""
    if modelPath is None:
        return None
    path = Path(modelPath)
    if not path.is_file():
        raise FileNotFoundError(f"VoiceAllocation TCN weights not found: {path}")
    cacheKey = cacheKeyForPath(path)
    if cacheKey in _VOICE_WEIGHT_CACHE:
        return _VOICE_WEIGHT_CACHE[cacheKey]
    tensors, meta = readTcnArtifact(path)
    dilations = parseDilationsMeta(meta, VOICE_PRIOR_DILATIONS)
    stemW = requireTcnTensor(tensors, "stem.weight", 2)
    stemB = requireTcnTensor(tensors, "stem.bias", 1)
    if stemW.shape[1] != VOICE_PRIOR_FEATURE_DIM:
        raise ValueError(f"Expected {VOICE_PRIOR_FEATURE_DIM} voice features, got {stemW.shape[1]}")
    sHeadW = requireTcnTensor(tensors, "split_head.weight", 2)
    sHeadB = requireTcnTensor(tensors, "split_head.bias", 1)
    vHeadW = requireTcnTensor(tensors, "v2_head.weight", 2)
    vHeadB = requireTcnTensor(tensors, "v2_head.bias", 1)
    sPrior = float(meta["split_log_prior"]) if "split_log_prior" in meta else None
    vPrior = float(meta["v2_log_prior"]) if "v2_log_prior" in meta else None
    loaded = DilatedTcnVoiceWeights(
        stemWeightT=np.ascontiguousarray(stemW.T),
        stemBias=np.ascontiguousarray(stemB),
        blocks=loadTcnBlocks(tensors, dilations),
        splitHeadWeightT=np.ascontiguousarray(sHeadW.T),
        splitHeadBias=np.ascontiguousarray(sHeadB),
        v2HeadWeightT=np.ascontiguousarray(vHeadW.T),
        v2HeadBias=np.ascontiguousarray(vHeadB),
        splitTemperature=parsePositiveMeta(meta, "split_temperature", "1.0", 0.05),
        v2Temperature=parsePositiveMeta(meta, "v2_temperature", "1.0", 0.05),
        splitLogPrior=sPrior,
        v2LogPrior=vPrior,
    )
    _VOICE_WEIGHT_CACHE[cacheKey] = loaded
    return loaded


def predictVoiceAllocationProbs(
    notes: Sequence[NoteEvent],
    effChordWindow: float = 0.045,
    localSpb: float = 0.5,
    *,
    weights: DilatedTcnVoiceWeights | None = None,
    modelPath: Path | None = DEFAULT_VOICE_PRIOR_MODEL_PATH,
    localSpbs: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return calibrated `(P(split_v1_v2)[N], P(voice_2_member)[N])` in `[0, 1]` or None."""
    w = weights if weights is not None else loadNeuralVoicePrior(modelPath)
    if w is None or not notes:
        return None
    feats = extractVoiceNoteFeatures(notes, effChordWindow=effChordWindow, localSpb=localSpb, localSpbs=localSpbs)
    h = forwardTcnHidden(feats, w.stemWeightT, w.stemBias, w.blocks, headName="voice")
    sScaled = np.clip((h @ w.splitHeadWeightT + w.splitHeadBias).reshape(-1).astype(np.float64) / w.splitTemperature, -30.0, 30.0)
    vScaled = np.clip((h @ w.v2HeadWeightT + w.v2HeadBias).reshape(-1).astype(np.float64) / w.v2Temperature, -30.0, 30.0)
    if w.splitLogPrior is not None:
        sScaled = np.array([calibrateLogitToLlr(float(z), 0.0, 1.0, w.splitLogPrior, 0.0) for z in sScaled], dtype=np.float64)
    if w.v2LogPrior is not None:
        vScaled = np.array([calibrateLogitToLlr(float(z), 0.0, 1.0, w.v2LogPrior, 0.0) for z in vScaled], dtype=np.float64)
    sProbs = 1.0 / (1.0 + np.exp(-np.clip(sScaled, -30.0, 30.0)))
    vProbs = 1.0 / (1.0 + np.exp(-np.clip(vScaled, -30.0, 30.0)))
    return sProbs, vProbs


def resolveNeuralSplitTier(
    voicePriors: tuple[np.ndarray, np.ndarray] | None,
    startIdx: int,
    clLen: int,
    localSpb: float | None,
) -> tuple[float, float]:
    if voicePriors is None or clLen < 2:
        return 0.50, 2.5
    pS = voicePriors[0][startIdx : startIdx + clLen]
    pV = voicePriors[1][startIdx : startIdx + clLen]
    meanSplit = float(np.mean(pS))
    maxV2 = float(np.max(pV))
    minV2 = float(np.min(pV))
    if meanSplit >= 0.65 and maxV2 >= 0.60 and minV2 <= 0.45:
        effSpb = float(localSpb) if localSpb is not None else 0.50
        return max(0.28, min(0.45, 0.65 * effSpb)), 2.0
    if meanSplit <= 0.12 and maxV2 <= 0.15:
        return 0.65, 3.0
    return 0.50, 2.5


def resolveNeuralCounterpointFlags(
    voicePriors: tuple[np.ndarray, np.ndarray] | None,
    startIdx: int,
    clLen: int,
) -> tuple[bool, bool]:
    if voicePriors is None or clLen <= 0:
        return False, False
    pS = float(np.mean(voicePriors[0][startIdx : startIdx + clLen]))
    pV = float(np.mean(voicePriors[1][startIdx : startIdx + clLen]))
    return (pS >= 0.72 and pV >= 0.68), (pS <= 0.08 and pV <= 0.08)
