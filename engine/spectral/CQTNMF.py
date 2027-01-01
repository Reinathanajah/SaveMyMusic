"""Phase-invariant CQT magnitude extraction and multi-window circular tuning estimation."""
from __future__ import annotations

import math

import librosa
import numpy as np

from engine.Config import CQTConfig
from engine.Schema import InstrumentationPreset, NoteEvent

_MIN_CQT_SAMPLES = 131072
_MICRO_MIN_DUR_SEC = 0.14
_MICRO_BODY_INSET_START_SEC = 0.035
_MICRO_BODY_INSET_END_SEC = 0.025
_MICRO_SEARCH_CENTS = 70.0
_MICRO_MIN_BAND_CENTS = 35.0
_MICRO_MAX_BAND_CENTS = 65.0
_MICRO_FRAME_SIGN_FLOOR_CENTS = 28.0
_MICRO_MAX_IQR_CENTS = 35.0
_MICRO_HARMONIC_AGREE_CENTS = 18.0
_MICRO_MIN_SNR_DB = 12.0
_MICRO_MIN_H2_SNR_DB = 10.0
_MICRO_MIN_FRAMES = 4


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


def _parabolicPeakCents(
    mag: np.ndarray,
    frameIdx: int,
    fTargetHz: float,
    df: float,
    searchCents: float,
) -> tuple[float, float] | None:
    """Return `(deviationCents, snrDb)` around `fTargetHz` using log-magnitude parabolic interpolation."""
    nFreq = mag.shape[0]
    loHz = fTargetHz * (2.0 ** (-searchCents / 1200.0))
    hiHz = fTargetHz * (2.0 ** (searchCents / 1200.0))
    lo = max(1, min(nFreq - 2, int(math.floor(loHz / df))))
    hi = max(lo, min(nFreq - 2, int(math.ceil(hiHz / df))))
    if lo >= hi:
        return None
    col = mag[:, frameIdx]
    rel = int(np.argmax(col[lo : hi + 1]))
    pk = lo + rel
    pVal = float(col[pk])
    if pVal <= 1e-7:
        return None
    sideLo = col[max(1, lo - 12) : max(1, lo - 2)]
    sideHi = col[min(nFreq - 1, hi + 3) : min(nFreq, hi + 13)]
    if sideLo.size and sideHi.size:
        noise = float(np.median(np.concatenate([sideLo, sideHi])))
    elif sideLo.size or sideHi.size:
        noise = float(np.median(sideLo if sideLo.size else sideHi))
    else:
        noise = 1e-7
    snrDb = 20.0 * math.log10((pVal + 1e-7) / (max(noise, 1e-7) + 1e-7))
    y0 = math.log(max(float(col[pk - 1]), 1e-9))
    y1 = math.log(max(pVal, 1e-9))
    y2 = math.log(max(float(col[pk + 1]), 1e-9))
    denom = y0 - 2.0 * y1 + y2
    delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
    delta = max(-0.5, min(0.5, delta))
    fEst = (float(pk) + delta) * df
    if fEst <= 0.0:
        return None
    return 1200.0 * math.log2(fEst / fTargetHz), snrDb


def _hasBodyChordOverlap(note: NoteEvent, peers: list[NoteEvent], bStart: float, bEnd: float) -> bool:
    bodyDur = max(1e-6, bEnd - bStart)
    for other in peers:
        if other is note:
            continue
        ov = min(bEnd, float(other.offsetSec)) - max(bStart, float(other.onsetSec))
        if ov >= 0.40 * bodyDur:
            return True
    return False


def estimateStringMicrotones(
    notes: list[NoteEvent],
    audio: np.ndarray,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
    referenceA4Hz: float = 440.0,
) -> list[NoteEvent]:
    """Detect sustained quarter-tone deviations (`+-0.5` semitone) on monophonic bowed-string notes with anti-vibrato guards."""
    if not notes:
        return []
    if not math.isfinite(float(referenceA4Hz)) or float(referenceA4Hz) <= 0.0:
        raise ValueError(f"referenceA4Hz must be positive finite, got {referenceA4Hz!r}")
    stringInstIds = {inst.id for inst in preset.instruments if inst.family == "strings"}
    if not stringInstIds:
        return list(notes)
    y = _prepareMonoAudio(audio, sampleRate)
    if y.size < 2048 or float(np.max(np.abs(y))) < 1e-4:
        return list(notes)

    byInst: dict[str, list[NoteEvent]] = {}
    for n in notes:
        if n.instrumentId in stringInstIds:
            byInst.setdefault(n.instrumentId, []).append(n)
    eligibleIdx: list[int] = []
    for idx, n in enumerate(notes):
        if n.instrumentId not in stringInstIds or n.durationSec < _MICRO_MIN_DUR_SEC:
            continue
        bStart = float(n.onsetSec) + _MICRO_BODY_INSET_START_SEC
        bEnd = float(n.offsetSec) - _MICRO_BODY_INSET_END_SEC
        if bEnd - bStart < 0.06:
            continue
        if not _hasBodyChordOverlap(n, byInst[n.instrumentId], bStart, bEnd):
            eligibleIdx.append(idx)
    if not eligibleIdx:
        return list(notes)

    nFft = max(4096, 1 << int(round(math.log2(max(4096.0, 8192.0 * float(sampleRate) / 44100.0)))))
    hop = max(128, int(round(256.0 * float(sampleRate) / 44100.0)))
    mag = np.abs(librosa.stft(y=y, n_fft=nFft, hop_length=hop, window="hann", center=True)).astype(np.float32)
    nFrames = mag.shape[1]
    df = float(sampleRate) / float(nFft)
    nyq = 0.5 * float(sampleRate)

    out = list(notes)
    for idx in eligibleIdx:
        n = out[idx]
        bStart = float(n.onsetSec) + _MICRO_BODY_INSET_START_SEC
        bEnd = float(n.offsetSec) - _MICRO_BODY_INSET_END_SEC
        f0 = float(referenceA4Hz) * (2.0 ** ((float(n.midiPitch) - 69.0) / 12.0))
        if f0 < 50.0 or f0 >= 0.45 * nyq:
            continue
        k0 = max(0, min(nFrames - 1, int(round(bStart * sampleRate / hop))))
        k1 = max(k0 + 1, min(nFrames, int(round(bEnd * sampleRate / hop))))
        devs: list[float] = []
        for fi in range(k0, k1):
            r1 = _parabolicPeakCents(mag, fi, f0, df, _MICRO_SEARCH_CENTS)
            if r1 is None or r1[1] < _MICRO_MIN_SNR_DB:
                continue
            devCents = r1[0]
            if 2.0 * f0 < 0.90 * nyq:
                r2 = _parabolicPeakCents(mag, fi, 2.0 * f0, df, _MICRO_SEARCH_CENTS)
                if r2 is not None and r2[1] >= _MICRO_MIN_H2_SNR_DB:
                    if abs(r1[0] - r2[0]) > _MICRO_HARMONIC_AGREE_CENTS:
                        continue
                    devCents = r2[0] if f0 < 220.0 else 0.5 * (r1[0] + r2[0])
            devs.append(devCents)
        if len(devs) < _MICRO_MIN_FRAMES:
            continue
        arr = np.asarray(devs, dtype=np.float64)
        iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
        med = float(np.median(arr))
        if iqr > _MICRO_MAX_IQR_CENTS or not (_MICRO_MIN_BAND_CENTS <= abs(med) <= _MICRO_MAX_BAND_CENTS):
            continue
        sign = 1.0 if med > 0.0 else -1.0
        if float(np.mean((arr * sign) >= _MICRO_FRAME_SIGN_FLOOR_CENTS)) < 0.75:
            continue
        out[idx] = n.model_copy(update={"microtoneAlter": 0.5 if sign > 0.0 else -0.5})
    return out


__all__ = [
    "computePhaseInvariantCqt",
    "estimateAudioTuningBins",
    "estimateStringMicrotones",
    "tuningBinsToA4Hz",
    "tuningBinsToCents",
]
