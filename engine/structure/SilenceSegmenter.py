from __future__ import annotations

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfilt, sosfilt_zi

_MIN_FRAME_SAMPLES: int = 64
_MIN_HOP_SAMPLES: int = 32
_HPF_ORDER: int = 6
_HPF_CUTOFF_HZ: float = 65.0
_BASS_HPF_ORDER: int = 2
_BASS_HPF_CUTOFF_HZ: float = 25.0
_ADAPTIVE_DYNAMIC_RANGE_DB: float = 42.0
_ADAPTIVE_FLOOR_DB: float = -58.0
_RMS_EPS: float = 1e-12
_CHUNK_FRAMES: int = 2048


def _requireFiniteFloat(name: str, val: float, minVal: float | None = None, strict: bool = False) -> float:
    if isinstance(val, bool) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be finite, got {val!r}")
    out = float(val)
    if minVal is not None and (out <= minVal if strict else out < minVal):
        op = ">" if strict else ">="
        raise ValueError(f"{name} must be {op} {minVal}, got {val!r}")
    return out


def _validateParams(
    sampleRate: int,
    minSilenceSec: float,
    thresholdDbfs: float,
    minSegmentSec: float,
    frameSec: float,
    hopSec: float,
) -> None:
    if isinstance(sampleRate, bool) or not isinstance(sampleRate, (int, np.integer)) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be a positive int, got {sampleRate!r}")
    _requireFiniteFloat("minSilenceSec", minSilenceSec, minVal=0.0, strict=True)
    fSec = _requireFiniteFloat("frameSec", frameSec, minVal=0.0, strict=True)
    hSec = _requireFiniteFloat("hopSec", hopSec, minVal=0.0, strict=True)
    _requireFiniteFloat("minSegmentSec", minSegmentSec, minVal=0.0, strict=False)
    _requireFiniteFloat("thresholdDbfs", thresholdDbfs)
    if hSec > fSec:
        raise ValueError(f"hopSec ({hopSec}) must be <= frameSec ({frameSec}) to avoid blind gaps")


def _toMonoFloat32(audio: np.ndarray) -> tuple[np.ndarray, bool]:
    """Normalize 1D/2D (N, C) or (C, N) audio into 1D finite float32 mono without 2x float64 copies."""
    arr = np.asarray(audio)
    if arr.ndim == 0 or arr.ndim > 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if arr.size == 0:
        return np.empty(0, dtype=np.float32), False

    if np.issubdtype(arr.dtype, np.signedinteger):
        scale = np.float32(-np.iinfo(arr.dtype).min)
        arr = arr.astype(np.float32) / scale
    elif np.issubdtype(arr.dtype, np.unsignedinteger):
        mid = np.float32(0.5 * float(np.iinfo(arr.dtype).max + 1))
        arr = (arr.astype(np.float32) - mid) / mid
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 2:
        chAxis = 0 if (arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]) else 1
        mono = np.mean(arr, axis=chAxis, dtype=np.float32)
    else:
        mono = arr

    if not bool(np.all(np.isfinite(mono))):
        if not bool(np.any(np.isfinite(mono))):
            return np.empty(0, dtype=np.float32), True
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0, copy=True)
    return mono, False


def _frameStartSample(idx: int, hopLen: int, nMain: int, tailStart: int) -> int:
    return tailStart if idx >= nMain else idx * hopLen


def _frameEndSample(idx: int, hopLen: int, frameLen: int, nMain: int, nSamples: int) -> int:
    return nSamples if idx >= nMain else min(nSamples, idx * hopLen + frameLen)


def _computeBandRmsDbfs(
    mono: np.ndarray,
    sampleRate: int,
    frameLen: int,
    hopLen: int,
    hpfOrder: int,
    hpfCutoffHz: float,
) -> tuple[np.ndarray, int]:
    """Chunked sliding_window_view RMS (dBFS) with causal HPF & min(raw, hpf) zero-ringing gate."""
    n = len(mono)
    nMain = 1 + (n - frameLen) // hopLen
    hasTail = ((nMain - 1) * hopLen + frameLen) < n
    nTotal = nMain + (1 if hasTail else 0)
    rmsOut = np.empty(nTotal, dtype=np.float64)

    nyq = 0.5 * float(sampleRate)
    useHpf = nyq > (hpfCutoffHz * 1.5)
    sos = butter(hpfOrder, hpfCutoffHz / nyq, btype="high", output="sos") if useHpf else None
    zi = (sosfilt_zi(sos) * float(mono[0])) if sos is not None else None
    dcOffset = np.float32(0.0 if useHpf else float(np.mean(mono, dtype=np.float64)))

    filteredUpTo = 0
    hpPrev = np.empty(0, dtype=np.float32)
    hpPrevStart = 0

    for fStart in range(0, nMain, _CHUNK_FRAMES):
        fEnd = min(nMain, fStart + _CHUNK_FRAMES)
        s0 = fStart * hopLen
        s1 = (fEnd - 1) * hopLen + frameLen
        rawSlice = mono[s0:s1]

        if sos is not None:
            prefix = hpPrev[s0 - hpPrevStart :] if filteredUpTo > s0 else np.empty(0, dtype=np.float32)
            hpNew64, zi = sosfilt(sos, mono[filteredUpTo:s1].astype(np.float64), zi=zi)
            hpNew = hpNew64.astype(np.float32)
            hpBuf = np.concatenate((prefix, hpNew)) if prefix.size > 0 else hpNew
            hpPrev, hpPrevStart, filteredUpTo = hpBuf, s0, s1
        else:
            hpBuf = rawSlice - dcOffset

        rawFrames = sliding_window_view(rawSlice, frameLen)[::hopLen]
        hpFrames = sliding_window_view(hpBuf, frameLen)[::hopLen]
        rawMeanSq = np.einsum("ij,ij->i", rawFrames, rawFrames) / float(frameLen)
        hpMeanSq = np.einsum("ij,ij->i", hpFrames, hpFrames) / float(frameLen)
        rmsOut[fStart:fEnd] = np.sqrt(np.maximum(np.minimum(rawMeanSq, hpMeanSq), 0.0))

    if hasTail:
        s0 = n - frameLen
        rawTail = mono[s0:n]
        if sos is not None:
            prefix = hpPrev[s0 - hpPrevStart :]
            hpNew64, _ = sosfilt(sos, mono[filteredUpTo:n].astype(np.float64), zi=zi)
            hpTail = np.concatenate((prefix, hpNew64.astype(np.float32)))
        else:
            hpTail = rawTail - dcOffset
        rawSq = float(np.dot(rawTail, rawTail)) / float(frameLen)
        hpSq = float(np.dot(hpTail, hpTail)) / float(frameLen)
        rmsOut[nMain] = math.sqrt(max(min(rawSq, hpSq), 0.0))

    return 20.0 * np.log10(np.maximum(rmsOut, _RMS_EPS)), nMain


def _computeFrameRmsDbfs(
    mono: np.ndarray,
    sampleRate: int,
    frameLen: int,
    hopLen: int,
) -> tuple[np.ndarray, int]:
    """Primary 65 Hz rumble-rejecting RMS (dBFS) preserving C2/A1 and rejecting 40-45 Hz HVAC rumble."""
    return _computeBandRmsDbfs(mono, sampleRate, frameLen, hopLen, _HPF_ORDER, _HPF_CUTOFF_HZ)


def _computeBassActivityMask(
    lowDb: np.ndarray,
    effThreshold: float,
    hopSec: float,
) -> np.ndarray:
    """Rescue genuine A0..E1 bass notes (dynamic contrast or articulated envelope) without triggering on steady HVAC hum."""
    if lowDb.size == 0:
        return np.zeros(0, dtype=bool)
    lowFloorDb = float(np.percentile(lowDb, 15))
    jumpActive = (lowDb >= max(effThreshold, lowFloorDb + 12.0)) & (lowDb > -48.0)
    winFr = max(5, int(round(0.8 / max(1e-3, hopSec))))
    if lowDb.size < winFr:
        return jumpActive
    padL = winFr // 2
    padded = np.pad(lowDb, (padL, winFr - 1 - padL), mode="edge")
    localStd = np.std(sliding_window_view(padded, winFr), axis=1)
    articulatedBass = (lowDb >= max(effThreshold, lowFloorDb + 3.0, -42.0)) & (localStd >= 0.45)
    return jumpActive | articulatedBass


def _computeSilenceMask(
    dbfs: np.ndarray,
    thresholdDbfs: float,
    lowDb: np.ndarray | None = None,
    hopSec: float = 0.025,
) -> np.ndarray:
    """Classify silent frames using an adaptive floor bounded above by thresholdDbfs with low-bass rescue."""
    peakDb = float(np.percentile(dbfs, 95))
    effThreshold = min(float(thresholdDbfs), max(peakDb - _ADAPTIVE_DYNAMIC_RANGE_DB, _ADAPTIVE_FLOOR_DB))
    isSilent = dbfs <= effThreshold
    if lowDb is not None and lowDb.shape == dbfs.shape:
        isSilent = isSilent & (~_computeBassActivityMask(lowDb, effThreshold, hopSec))
    return isSilent


def _findSplitSilenceRuns(
    isSilent: np.ndarray,
    minSilentFrames: int,
) -> list[tuple[int, int]]:
    """Return contiguous silent frame runs [i, j) meeting minSilentFrames."""
    nFrames = len(isSilent)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < nFrames:
        if not isSilent[i]:
            i += 1
            continue
        j = i
        while j < nFrames and isSilent[j]:
            j += 1
        if (j - i) >= minSilentFrames:
            runs.append((i, j))
        i = j
    return runs


def _extractActiveSpans(
    isSilent: np.ndarray,
    splitRuns: list[tuple[int, int]],
    hopLen: int,
    frameLen: int,
    nMain: int,
    nSamples: int,
    sampleRate: int,
) -> list[tuple[float, float]]:
    """Partition frames by splitRuns into exact-sample active (t0, t1) spans with 0 <= t0 < t1 <= duration."""
    nTotal = len(isSilent)
    tailStart = nSamples - frameLen
    srF = float(sampleRate)

    chunks: list[tuple[int, int, int, int]] = []
    cursor = 0
    clampLo = 0
    for sI, sJ in splitRuns:
        sStart = _frameStartSample(sI, hopLen, nMain, tailStart)
        sEnd = _frameEndSample(sJ - 1, hopLen, frameLen, nMain, nSamples)
        if sI > cursor:
            chunks.append((cursor, sI, clampLo, sStart))
        cursor = sJ
        clampLo = sEnd
    if cursor < nTotal:
        chunks.append((cursor, nTotal, clampLo, nSamples))

    spans: list[tuple[float, float]] = []
    for cStart, cEnd, cLo, cHi in chunks:
        subActive = np.flatnonzero(~isSilent[cStart:cEnd])
        if subActive.size == 0:
            continue
        firstF = cStart + int(subActive[0])
        lastF = cStart + int(subActive[-1])
        aSample = max(cLo, _frameStartSample(firstF, hopLen, nMain, tailStart))
        bSample = min(cHi, _frameEndSample(lastF, hopLen, frameLen, nMain, nSamples))
        if bSample > aSample:
            spans.append((aSample / srF, bSample / srF))
    return spans


def _mergeShortSpans(
    spans: list[tuple[float, float]],
    minSegmentSec: float,
) -> list[tuple[float, float]]:
    """Merge active spans shorter than minSegmentSec into their nearest neighbor instead of dropping motifs."""
    if len(spans) <= 1 or minSegmentSec <= 0.0:
        return spans
    merged = list(spans)
    while len(merged) > 1:
        idx = min(range(len(merged)), key=lambda k: merged[k][1] - merged[k][0])
        if (merged[idx][1] - merged[idx][0]) >= minSegmentSec:
            break
        if idx == 0:
            mergeLeft = False
        elif idx == len(merged) - 1:
            mergeLeft = True
        else:
            gapLeft = merged[idx][0] - merged[idx - 1][1]
            gapRight = merged[idx + 1][0] - merged[idx][1]
            mergeLeft = gapLeft <= gapRight
        if mergeLeft:
            merged[idx - 1 : idx + 1] = [(merged[idx - 1][0], merged[idx][1])]
        else:
            merged[idx : idx + 2] = [(merged[idx][0], merged[idx + 1][1])]
    return merged


def segmentBySilence(
    audio: np.ndarray,
    sampleRate: int,
    minSilenceSec: float = 1.5,
    thresholdDbfs: float = -50.0,
    minSegmentSec: float = 1.0,
    frameSec: float = 0.05,
    hopSec: float = 0.025,
) -> list[tuple[float, float]]:
    """Split movements/themes at long pauses (>= minSilenceSec and <= adaptive thresholdDbfs)."""
    _validateParams(sampleRate, minSilenceSec, thresholdDbfs, minSegmentSec, frameSec, hopSec)
    sr = int(sampleRate)
    mono, allNonFinite = _toMonoFloat32(audio)
    n = len(mono)
    if n == 0 or allNonFinite:
        return []

    duration = n / float(sr)
    frameLen = max(_MIN_FRAME_SAMPLES, int(round(frameSec * sr)))
    hopLen = max(_MIN_HOP_SAMPLES, int(round(hopSec * sr)))

    if n < frameLen:
        return [(0.0, duration)]

    dbfs, nMain = _computeFrameRmsDbfs(mono, sr, frameLen, hopLen)
    lowDb, _ = _computeBandRmsDbfs(mono, sr, frameLen, hopLen, _BASS_HPF_ORDER, _BASS_HPF_CUTOFF_HZ)
    isSilent = _computeSilenceMask(dbfs, thresholdDbfs, lowDb=lowDb, hopSec=float(hopLen) / float(sr))

    # A true silence of length S guarantees at least floor((S*sr - frameLen) / hopLen) strictly interior frames
    minSilenceSamples = int(round(minSilenceSec * sr))
    minSilentFrames = max(1, (minSilenceSamples - frameLen) // hopLen)
    splitRuns = _findSplitSilenceRuns(isSilent, minSilentFrames)

    spans = _extractActiveSpans(isSilent, splitRuns, hopLen, frameLen, nMain, n, sr)
    if not spans:
        return []
    return _mergeShortSpans(spans, minSegmentSec)
