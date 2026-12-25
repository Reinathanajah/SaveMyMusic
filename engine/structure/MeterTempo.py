from __future__ import annotations

import math

import librosa
import numpy as np

from engine.Schema import BeatWindow


def _prepareMonoFloatAudio(audio: np.ndarray) -> np.ndarray:
    """Coerce 1D/2D float or integer PCM audio into finite 1D float32 in [-1, 1]."""
    arr = np.asarray(audio)
    if arr.ndim == 0 or arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.ndim > 2:
        raise ValueError(f"audio must be 1D or 2D, got ndim={arr.ndim}")
    if np.issubdtype(arr.dtype, np.signedinteger):
        scale = float(-np.iinfo(arr.dtype).min)
        arrF = arr.astype(np.float32) / (scale if scale > 0.0 else 1.0)
    elif np.issubdtype(arr.dtype, np.unsignedinteger):
        mid = 0.5 * float(np.iinfo(arr.dtype).max + 1)
        arrF = (arr.astype(np.float32) - mid) / mid
    else:
        arrF = arr.astype(np.float32, copy=False)
    if arrF.ndim == 2:
        chAxis = 1 if arrF.shape[1] <= arrF.shape[0] else 0
        arrF = np.mean(arrF, axis=chAxis, dtype=np.float32)
    return np.nan_to_num(arrF, nan=0.0, posinf=0.0, neginf=0.0)


def _foldBpmToSweetspot(
    bpm: float,
    bpmMin: float,
    bpmMax: float,
    defaultBpm: float = 100.0,
) -> float:
    if not (math.isfinite(bpmMin) and math.isfinite(bpmMax)) or bpmMin <= 0.0 or bpmMax <= bpmMin:
        raise ValueError(f"Invalid BPM bounds: bpmMin={bpmMin!r}, bpmMax={bpmMax!r}")
    fallback = float(defaultBpm) if (math.isfinite(defaultBpm) and defaultBpm > 1.0) else 100.0
    val = float(bpm) if (math.isfinite(bpm) and bpm > 1.0) else fallback
    while val < bpmMin:
        val *= 2.0
    while val > bpmMax:
        val *= 0.5
    if val < bpmMin:
        hiCand = val * 2.0
        val = bpmMin if abs(math.log(val / bpmMin)) <= abs(math.log(hiCand / bpmMax)) else bpmMax
    return float(np.clip(val, bpmMin, bpmMax))


def _syncBeatFramesForFold(
    beatFrames: np.ndarray,
    onsetEnv: np.ndarray,
    foldRatio: float,
    nFrames: int,
) -> np.ndarray:
    """Keep beat frames octave-synchronized when tempo is folded by 2^k (0.5x decimate / 2x subdivide)."""
    frames = np.asarray(beatFrames, dtype=np.int64).ravel()
    if frames.size < 2 or not math.isfinite(foldRatio) or foldRatio <= 0.0:
        return frames
    octShift = int(round(math.log2(foldRatio)))
    if octShift == 0:
        return frames
    if octShift < 0:
        stride = 2 ** (-octShift)
        if frames.size < stride:
            return frames[:1]
        bestPhase = 0
        bestScore = -1.0
        envLen = len(onsetEnv)
        for p in range(stride):
            cand = frames[p::stride]
            valid = cand[(cand >= 0) & (cand < envLen)]
            score = float(np.mean(onsetEnv[valid])) if valid.size > 0 else 0.0
            if score > bestScore:
                bestScore = score
                bestPhase = p
        return frames[bestPhase::stride]

    subdiv = 2**octShift
    out: list[int] = []
    maxIdx = max(0, nFrames - 1)
    for i in range(frames.size - 1):
        f0, f1 = float(frames[i]), float(frames[i + 1])
        for j in range(subdiv):
            out.append(int(round(f0 + (f1 - f0) * (j / float(subdiv)))))
    out.append(int(frames[-1]))
    arr = np.clip(np.asarray(out, dtype=np.int64), 0, maxIdx)
    return np.unique(arr)


def _unbiasedAutocorr(x: np.ndarray, lag: int) -> float:
    """Overlap-normalized Pearson autocorrelation at `lag`, free of (N-3)/(N-4) term-count bias."""
    if lag <= 0 or lag >= len(x):
        return 0.0
    a = x[:-lag]
    b = x[lag:]
    denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    return float(np.dot(a, b)) / denom if denom > 1e-12 else 0.0


def _detrendLinear(y: np.ndarray) -> np.ndarray:
    n = len(y)
    if n < 3:
        return y - float(np.mean(y))
    t = np.arange(n, dtype=np.float64)
    tCentered = t - float(np.mean(t))
    yCentered = y - float(np.mean(y))
    tDen = float(np.dot(tCentered, tCentered))
    slope = float(np.dot(tCentered, yCentered)) / tDen if tDen > 1e-12 else 0.0
    return yCentered - slope * tCentered


def _estimateMeterFromBeats(
    audioMono: np.ndarray,
    beatFrames: np.ndarray,
    sampleRate: int,
    hopLength: int,
) -> tuple[int, int]:
    """Estimate 3/4, 6/8, or 4/4 via detrended, overlap-normalized RMS accent autocorrelation."""
    if len(beatFrames) < 9:
        return 4, 4
    frameLen = max(256, int(2 ** round(math.log2(max(256.0, 0.046 * sampleRate)))))
    rmsEnv = librosa.feature.rms(y=audioMono, frame_length=frameLen, hop_length=hopLength)[0]
    if len(rmsEnv) == 0:
        return 4, 4
    medianStep = max(2, int(round(float(np.median(np.diff(beatFrames))))))
    winAfter = max(2, int(round(0.45 * medianStep)))
    maxRmsIdx = len(rmsEnv) - 1
    beatStrengths = np.array(
        [
            float(np.max(rmsEnv[max(0, min(maxRmsIdx, int(f)) - 1) : min(len(rmsEnv), min(maxRmsIdx, int(f)) + winAfter)]))
            for f in beatFrames
        ],
        dtype=np.float64,
    )
    if len(beatStrengths) < 9:
        return 4, 4
    detrended = _detrendLinear(beatStrengths)
    corr1 = _unbiasedAutocorr(detrended, 1)
    corr2 = _unbiasedAutocorr(detrended, 2)
    corr3 = _unbiasedAutocorr(detrended, 3)
    corr4 = _unbiasedAutocorr(detrended, 4)
    if corr3 > corr4 + 0.15 and corr3 > 0.25 and corr3 > max(corr1, corr2) + 0.10:
        if len(detrended) >= 12:
            corr6 = _unbiasedAutocorr(detrended, 6)
            if corr6 > corr3 + 0.08 and corr6 > 0.35:
                return 6, 8
        return 3, 4
    return 4, 4


def _validateTempoArgs(sampleRate: int, defaultBpm: float, bpmMin: float, bpmMax: float, hopLength: int) -> None:
    if isinstance(sampleRate, bool) or not isinstance(sampleRate, (int, np.integer)) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be a positive int, got {sampleRate!r}")
    if isinstance(hopLength, bool) or not isinstance(hopLength, (int, np.integer)) or int(hopLength) <= 0:
        raise ValueError(f"hopLength must be a positive int, got {hopLength!r}")
    if not math.isfinite(defaultBpm) or defaultBpm <= 0.0:
        raise ValueError(f"defaultBpm must be finite and > 0, got {defaultBpm!r}")
    _foldBpmToSweetspot(defaultBpm, bpmMin, bpmMax, defaultBpm=defaultBpm)


def estimateTempoAndMeter(
    audio: np.ndarray,
    sampleRate: int,
    defaultBpm: float = 100.0,
    bpmMin: float = 48.0,
    bpmMax: float = 180.0,
    hopLength: int = 512,
) -> tuple[float, int, int, list[float]]:
    """Estimate sweetspot BPM, time signature (3/4, 6/8, or 4/4), and octave-synced beat times (sec)."""
    _validateTempoArgs(sampleRate, defaultBpm, bpmMin, bpmMax, hopLength)
    srInt, hopInt = int(sampleRate), int(hopLength)
    mono = _prepareMonoFloatAudio(audio)
    duration = len(mono) / float(srInt) if len(mono) else 0.0
    foldedDefault = _foldBpmToSweetspot(defaultBpm, bpmMin, bpmMax, defaultBpm=defaultBpm)
    if duration < 0.8 or float(np.max(np.abs(mono))) < 1e-6:
        return foldedDefault, 4, 4, []

    onsetEnv = librosa.onset.onset_strength(y=mono, sr=srInt, hop_length=hopInt)
    tempoRaw, beatFrames = librosa.beat.beat_track(
        onset_envelope=onsetEnv,
        sr=srInt,
        hop_length=hopInt,
        start_bpm=defaultBpm,
        tightness=100,
    )
    tempoArr = np.atleast_1d(tempoRaw).ravel()
    bpmVal = float(tempoArr[0]) if tempoArr.size > 0 else float(defaultBpm)
    bpmBase = bpmVal if (math.isfinite(bpmVal) and bpmVal > 1.0) else float(defaultBpm)
    bpm = _foldBpmToSweetspot(bpmBase, bpmMin, bpmMax, defaultBpm=defaultBpm)

    syncedFrames = _syncBeatFramesForFold(beatFrames, onsetEnv, bpm / bpmBase, len(onsetEnv))
    beatTimes = librosa.frames_to_time(syncedFrames, sr=srInt, hop_length=hopInt)
    if len(beatTimes) < 2:
        beatStep = 60.0 / bpm
        beatTimes = np.arange(0.0, duration, beatStep)
        syncedFrames = librosa.time_to_frames(beatTimes, sr=srInt, hop_length=hopInt)

    timeSigNum, timeSigDen = _estimateMeterFromBeats(mono, syncedFrames, srInt, hopInt)
    if (timeSigNum, timeSigDen) == (6, 8):
        bpm = float(bpm) * (4.0 / float(timeSigDen))
    return float(bpm), timeSigNum, timeSigDen, [float(t) for t in beatTimes]


def _formatBeatLabel(startBeatIdx: int, actualEndBeat: float, timeSigDen: int) -> str:
    """Format half-open 1-indexed musical beat span label (e.g. '1/4-4/4', '1/8-7/8', '1/4-3.4/4')."""
    if abs(actualEndBeat - round(actualEndBeat)) < 1e-3:
        endTok = str(int(round(actualEndBeat)) + 1)
    else:
        endTok = f"{actualEndBeat + 1.0:.2f}".rstrip("0").rstrip(".")
    return f"{startBeatIdx + 1}/{timeSigDen}-{endTok}/{timeSigDen}"


def _validateWindowMeterArgs(timeSigNum: int, timeSigDen: int, hopBeats: int) -> tuple[int, int, int]:
    if isinstance(timeSigNum, bool) or not isinstance(timeSigNum, (int, np.integer)) or int(timeSigNum) <= 0:
        raise ValueError(f"timeSigNum must be a positive int, got {timeSigNum!r}")
    if isinstance(timeSigDen, bool) or not isinstance(timeSigDen, (int, np.integer)) or int(timeSigDen) <= 0:
        raise ValueError(f"timeSigDen must be a positive int, got {timeSigDen!r}")
    if isinstance(hopBeats, bool) or not isinstance(hopBeats, (int, np.integer)) or int(hopBeats) <= 0:
        raise ValueError(f"hopBeats must be a positive int, got {hopBeats!r}")
    return int(timeSigNum), int(timeSigDen), int(hopBeats)


def _resolveWindowGridStart(
    segmentStartSec: float,
    segmentEndSec: float,
    secPerUnit: float,
    anchorSec: float | None,
) -> float:
    if (
        anchorSec is not None
        and math.isfinite(anchorSec)
        and segmentStartSec <= anchorSec < segmentEndSec
        and (anchorSec - segmentStartSec) < secPerUnit
    ):
        return float(anchorSec)
    return float(segmentStartSec)


def buildOverlappingWindows(
    segmentStartSec: float,
    segmentEndSec: float,
    tempoBpm: float,
    timeSigNum: int = 4,
    timeSigDen: int = 4,
    hopBeats: int = 1,
    anchorSec: float | None = None,
) -> list[BeatWindow]:
    """
    Generate overlapping bar-length windows using denominator-scaled musical units (`4 / timeSigDen`).
    Labels use half-open 1-indexed unit spans (e.g. '1/4-4/4' for 3/4, '1/8-7/8' for 6/8).
    """
    windowBeats, denInt, hop = _validateWindowMeterArgs(timeSigNum, timeSigDen, hopBeats)
    if not (math.isfinite(segmentStartSec) and math.isfinite(segmentEndSec) and math.isfinite(tempoBpm)):
        return []
    if segmentStartSec < 0.0:
        raise ValueError(f"segmentStartSec must be >= 0, got {segmentStartSec!r}")
    duration = segmentEndSec - segmentStartSec
    if duration <= 0.0 or tempoBpm <= 0.0:
        return []

    secPerUnit = (60.0 / float(tempoBpm)) * (4.0 / float(denInt))
    gridStart = _resolveWindowGridStart(segmentStartSec, segmentEndSec, secPerUnit, anchorSec)

    windows: list[BeatWindow] = []
    b = 0
    idx = 0
    while True:
        bEnd = b + windowBeats
        t0 = gridStart + b * secPerUnit
        t1 = min(segmentEndSec, gridStart + bEnd * secPerUnit)
        t0R, t1R = round(t0, 4), round(t1, 4)
        if t1 <= t0 + 1e-4 or t1R <= t0R:
            break
        actualEndBeat = round(min(float(bEnd), (t1 - gridStart) / secPerUnit), 4)
        if actualEndBeat <= float(b):
            break
        windows.append(
            BeatWindow(
                windowIndex=idx,
                startBeat=float(b),
                endBeat=actualEndBeat,
                startSec=t0R,
                endSec=t1R,
                label=_formatBeatLabel(b, actualEndBeat, denInt),
            )
        )
        idx += 1
        if t1 >= segmentEndSec - 1e-4:
            break
        b += hop

    return windows
