from __future__ import annotations

import numpy as np


def _computeSilenceMask(
    audio: np.ndarray,
    frameLen: int,
    hopLen: int,
    thresholdDbfs: float,
) -> np.ndarray:
    nFrames = 1 + (len(audio) - frameLen) // hopLen
    stride = audio.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        audio, shape=(nFrames, frameLen), strides=(hopLen * stride, stride)
    )
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    dbfs = 20.0 * np.log10(rms + 1e-12)
    return dbfs <= thresholdDbfs


def _findSplitSilences(
    isSilent: np.ndarray,
    minSilentFrames: int,
    hopSec: float,
    frameSec: float,
    duration: float,
) -> list[tuple[float, float]]:
    nFrames = len(isSilent)
    splitSilences: list[tuple[float, float]] = []
    i = 0
    while i < nFrames:
        if not isSilent[i]:
            i += 1
            continue
        j = i
        while j < nFrames and isSilent[j]:
            j += 1
        if (j - i) >= minSilentFrames:
            tStart = i * hopSec
            tEnd = min(duration, j * hopSec + frameSec * 0.5)
            splitSilences.append((tStart, tEnd))
        i = j
    return splitSilences


def _buildIntervalsFromSilences(
    splitSilences: list[tuple[float, float]],
    duration: float,
    minSegmentSec: float,
) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    cursor = 0.0
    for sStart, sEnd in splitSilences:
        if sStart - cursor >= minSegmentSec:
            intervals.append((cursor, sStart))
        cursor = max(cursor, sEnd)
    if duration - cursor >= minSegmentSec:
        intervals.append((cursor, duration))
    return intervals


def _refineIntervalBoundaries(
    intervals: list[tuple[float, float]],
    isSilent: np.ndarray,
    hopSec: float,
    frameSec: float,
    minSegmentSec: float,
) -> list[tuple[float, float]]:
    nFrames = len(isSilent)
    refined: list[tuple[float, float]] = []
    for a, b in intervals:
        f0 = max(0, int(np.floor(a / hopSec)))
        f1 = min(nFrames, int(np.ceil(b / hopSec)))
        subActive = np.where(~isSilent[f0:f1])[0]
        if len(subActive) > 0:
            ra = max(a, (f0 + int(subActive[0])) * hopSec)
            rb = min(b, (f0 + int(subActive[-1])) * hopSec + frameSec)
            if rb - ra >= minSegmentSec * 0.5:
                refined.append((ra, rb))
    return refined if refined else intervals


def segmentBySilence(
    audio: np.ndarray,
    sampleRate: int,
    minSilenceSec: float = 1.5,
    thresholdDbfs: float = -50.0,
    minSegmentSec: float = 1.0,
    frameSec: float = 0.05,
    hopSec: float = 0.025,
) -> list[tuple[float, float]]:
    """Split movements/themes at long pauses (>= min_silence_sec and <= threshold_dbfs)."""
    n = len(audio)
    if n == 0:
        return []

    duration = n / float(sampleRate)
    frameLen = max(64, int(round(frameSec * sampleRate)))
    hopLen = max(32, int(round(hopSec * sampleRate)))

    if n < frameLen:
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        db = 20.0 * np.log10(rms + 1e-12)
        return [(0.0, duration)] if db > thresholdDbfs else [(0.0, duration)]

    isSilent = _computeSilenceMask(audio, frameLen, hopLen, thresholdDbfs)
    minSilentFrames = max(1, int(np.ceil(minSilenceSec / hopSec)))
    splitSilences = _findSplitSilences(isSilent, minSilentFrames, hopSec, frameSec, duration)

    if not splitSilences:
        active = np.where(~isSilent)[0]
        if len(active) == 0:
            return [(0.0, duration)]
        t0 = max(0.0, active[0] * hopSec)
        t1 = min(duration, active[-1] * hopSec + frameSec)
        return [(t0, t1)]

    intervals = _buildIntervalsFromSilences(splitSilences, duration, minSegmentSec)
    if not intervals:
        return [(0.0, duration)]
    return _refineIntervalBoundaries(intervals, isSilent, hopSec, frameSec, minSegmentSec)
