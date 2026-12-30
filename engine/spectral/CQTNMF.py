"""Phase-invariant CQT magnitude extraction and multi-window circular tuning estimation."""
from __future__ import annotations

import math

import librosa
import numpy as np

from engine.Config import CQTConfig

_MIN_CQT_SAMPLES = 131072


def tuningBinsToCents(tuningBins: float, binsPerOctave: int = 36) -> float:
    return float(tuningBins) * (1200.0 / float(max(1, binsPerOctave)))


def tuningBinsToA4Hz(tuningBins: float, binsPerOctave: int = 36) -> float:
    cents = tuningBinsToCents(tuningBins, binsPerOctave=binsPerOctave)
    return float(440.0 * (2.0 ** (cents / 1200.0)))


def _prepareMonoAudio(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr <= 0:
        raise ValueError(f"sampleRate must be positive, got {sr}")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] <= 2:
            arr = np.mean(arr, axis=0, dtype=np.float32)
        elif arr.shape[1] <= 2:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        else:
            raise ValueError(f"Unsupported 2D audio shape {arr.shape}; expected mono or stereo")
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D/stereo audio array, got ndim={arr.ndim}")
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise ValueError("audio contains non-finite values (NaN or Inf)")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _circularMedianSemitones(semiEsts: list[float]) -> float:
    vals = np.asarray(semiEsts, dtype=np.float64)
    angles = 2.0 * math.pi * vals
    mu = math.atan2(float(np.sum(np.sin(angles))), float(np.sum(np.cos(angles)))) / (2.0 * math.pi)
    diffs = ((vals - mu + 0.5) % 1.0) - 0.5
    med = ((mu + float(np.median(diffs)) + 0.5) % 1.0) - 0.5
    if abs(med + 0.5) < 1e-12 and mu >= 0.0:
        return 0.5
    return med


def _selectTuningSegments(yF32: np.ndarray, sr: int) -> list[np.ndarray]:
    n = len(yF32)
    winLen = sr * 10
    if n <= int(sr * 14):
        return [yF32]
    maxStart = max(0, n - winLen)
    segments: list[np.ndarray] = []
    for frac in (0.15, 0.35, 0.55, 0.75):
        i0 = int(round(frac * maxStart))
        seg = yF32[i0 : min(n, i0 + winLen)]
        if len(seg) < sr * 2:
            continue
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        if rms > 1e-4:
            segments.append(seg)
    if segments:
        return segments
    bestSeg = yF32[: min(n, winLen)]
    bestRms = 0.0
    for i0 in range(0, n, winLen):
        seg = yF32[i0 : min(n, i0 + winLen)]
        if len(seg) < sr:
            continue
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        if rms > bestRms:
            bestRms = rms
            bestSeg = seg
    return [bestSeg] if bestRms > 1e-4 else []


def estimateAudioTuningBins(audio: np.ndarray, cqtCfg: CQTConfig) -> float:
    """Multi-window tuning estimator with circular median on `[-50c, +50c]`."""
    sr = int(cqtCfg.sampleRate)
    yF32 = _prepareMonoAudio(audio, sr)
    if len(yF32) < sr or float(np.max(np.abs(yF32))) < 1e-4:
        return 0.0
    nFft = max(2048, 1 << int(round(math.log2(max(2048.0, 4096.0 * sr / 44100.0)))))
    semiEsts: list[float] = []
    for seg in _selectTuningSegments(yF32, sr):
        if len(seg) < nFft:
            continue
        t12 = float(
            librosa.estimate_tuning(
                y=seg,
                sr=sr,
                bins_per_octave=12,
                n_fft=nFft,
                resolution=0.01,
            )
        )
        if math.isfinite(t12):
            semiEsts.append(t12)
    if not semiEsts:
        return 0.0
    medSemi = _circularMedianSemitones(semiEsts)
    if abs(medSemi) < 0.025:
        return 0.0
    scale = float(cqtCfg.binsPerOctave) / 12.0
    return float(np.clip(medSemi * scale, -0.5 * scale, 0.5 * scale))


def computePhaseInvariantCqt(audio: np.ndarray, cqtCfg: CQTConfig, tuning: float = 0.0) -> np.ndarray:
    """Compute non-negative, phase-invariant CQT magnitude spectrogram `V [nBins, nFrames]`."""
    sr = int(cqtCfg.sampleRate)
    hop = int(cqtCfg.hopLength)
    if hop <= 0 or not math.isfinite(float(tuning)):
        raise ValueError(f"Invalid CQT params: hopLength={hop}, tuning={tuning}")
    y = _prepareMonoAudio(audio, sr)
    nOrig = len(y)
    expectedFrames = 1 + (nOrig // hop) if nOrig > 0 else 0
    if expectedFrames == 0:
        return np.zeros((cqtCfg.nBins, 0), dtype=np.float64)
    if nOrig < _MIN_CQT_SAMPLES:
        yIn = np.pad(y, (0, _MIN_CQT_SAMPLES - nOrig), mode="constant")
    else:
        yIn = y
    C = librosa.cqt(
        y=yIn,
        sr=sr,
        hop_length=hop,
        fmin=float(librosa.midi_to_hz(cqtCfg.fminMidi)),
        n_bins=cqtCfg.nBins,
        bins_per_octave=cqtCfg.binsPerOctave,
        tuning=float(tuning),
    )
    return np.maximum(np.abs(C[:, :expectedFrames]).astype(np.float64), 0.0)


__all__ = [
    "computePhaseInvariantCqt",
    "estimateAudioTuningBins",
    "tuningBinsToA4Hz",
    "tuningBinsToCents",
]
