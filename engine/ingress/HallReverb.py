from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import Field
from scipy.signal import butter, sosfiltfilt

from engine.Config import CQTConfig
from engine.Schema import CamelModel


class HallAcousticProfile(CamelModel):
    """Measured concert hall acoustics & live pitch calibration extracted from target recording."""

    rt60Sec: float = Field(default=1.1, ge=0.10, le=4.5)
    preDelayMs: float = Field(default=18.0, ge=2.0, le=80.0)
    wetDryRatio: float = Field(default=0.30, ge=0.0, le=0.80)
    hfDampingRatio: float = Field(default=0.68, ge=0.25, le=1.05)
    tuningBins: float = Field(default=0.0, ge=-60.0, le=60.0)
    tuningCents: float = Field(default=0.0, ge=-50.0, le=50.0)
    referenceA4Hz: float = Field(default=440.0, ge=415.0, le=465.0)
    decaySegmentsUsed: int = Field(default=0, ge=0)
    hallClass: Literal["dry_studio", "chamber_room", "recital_hall", "concert_hall", "cathedral"] = "recital_hall"


def _prepareHallAudio(audio: np.ndarray, sampleRate: int) -> np.ndarray:
    if int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    y = np.asarray(audio, dtype=np.float32)
    if y.size > 0 and not np.all(np.isfinite(y)):
        raise ValueError("audio contains non-finite (NaN or Inf) values")
    if y.ndim == 2:
        y = np.mean(y, axis=(0 if (y.shape[0] <= 8 and y.shape[0] < y.shape[1]) else 1), dtype=np.float32)
    elif y.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {y.shape}")
    return y


def _adaptiveHopForSr(sr: int) -> int:
    if int(sr) <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sr}")
    return max(64, int(round(float(sr) * (512.0 / 44100.0))))


def _bandpassRmsDb(y: np.ndarray, sr: int, fLo: float, fHi: float, hop: int | None = None) -> np.ndarray:
    y64 = np.asarray(y, dtype=np.float64)
    if y64.ndim != 1:
        raise ValueError(f"_bandpassRmsDb expects 1D mono audio, got shape {y64.shape}")
    if y64.size > 0 and not np.all(np.isfinite(y64)):
        raise ValueError("_bandpassRmsDb audio contains non-finite values")
    fLoF = float(fLo)
    fHiF = float(fHi)
    if not (math.isfinite(fLoF) and math.isfinite(fHiF)) or not (0.0 < fLoF < fHiF):
        raise ValueError(f"Invalid bandpass bounds: require finite 0 < fLo < fHi, got ({fLo}, {fHi})")
    effHop = _adaptiveHopForSr(sr) if hop is None else int(hop)
    if effHop <= 0:
        raise ValueError(f"hop must be > 0, got {hop}")
    nyq = 0.5 * float(sr)
    if nyq <= 25.0:
        raise ValueError(f"sampleRate ({sr}) too low for bandpass filter (Nyquist={nyq} Hz)")
    lo = max(20.0, min(fLoF, nyq * 0.90)) / nyq
    hi = min(0.99, max(lo + 0.01, min(fHiF, nyq * 0.95) / nyq))
    sos = butter(3, [lo, hi], btype="bandpass", output="sos")
    if y64.size == 0:
        return np.empty(0, dtype=np.float64)
    yb = sosfiltfilt(sos, y64) if len(y64) > 21 else y64
    if len(yb) < effHop:
        return np.array([20.0 * math.log10(float(np.sqrt(np.mean(yb * yb) + 1e-12)) + 1e-9)], dtype=np.float64)
    nFrames = len(yb) // effHop
    rms = np.sqrt(np.mean(yb[: nFrames * effHop].reshape(nFrames, effHop) ** 2, axis=1) + 1e-12)
    return 20.0 * np.log10(rms + 1e-9)


def _fitDecayRt60(seg: np.ndarray, frameSec: float) -> float | None:
    p0 = float(seg[0])
    below5 = np.flatnonzero(seg <= p0 - 5.0)
    k0 = int(below5[0]) if (len(seg) >= 6 and below5.size > 0 and len(seg) - int(below5[0]) >= 3) else 0
    b35 = np.flatnonzero(seg[k0:] <= p0 - 35.0)
    b25 = np.flatnonzero(seg[k0:] <= p0 - 25.0)
    if b35.size > 0 and int(b35[0]) >= 3:
        k1 = k0 + int(b35[0]) + 1
    elif b25.size > 0 and int(b25[0]) >= 2:
        k1 = k0 + int(b25[0]) + 1
    else:
        k1 = len(seg)
    fitSeg = seg[k0:k1]
    t = np.arange(len(fitSeg), dtype=np.float64) * frameSec
    t0 = t - np.mean(t)
    den = float(np.dot(t0, t0))
    if den <= 1e-9:
        return None
    slope = float(np.dot(t0, fitSeg - np.mean(fitSeg)) / den)
    if not (-620.0 <= slope <= -12.0):
        return None
    rt60Val = -60.0 / slope
    return rt60Val if 0.10 <= rt60Val <= 4.5 else None


def _traceReleaseTail(smooth: np.ndarray, peakIdx: int, maxFrames: int, noiseFloorDb: float) -> tuple[int, float]:
    peakDb = float(smooth[peakIdx])
    stopDb = max(noiseFloorDb + 3.0, peakDb - 38.0)
    j = peakIdx + 1
    minSeen = peakDb
    limit = min(len(smooth), peakIdx + maxFrames)
    while j < limit:
        cur = float(smooth[j])
        if cur < minSeen:
            minSeen = cur
        elif cur > minSeen + 3.0:
            break
        if cur <= stopDb:
            j += 1
            break
        j += 1
    return j, peakDb - minSeen


def _scanReleaseDecays(
    smooth: np.ndarray, fastSmooth: np.ndarray, minFrames: int, maxFrames: int,
    frameSec: float, noiseFloorDb: float, peakGateDb: float,
) -> list[float]:
    n = len(smooth)
    rt60Samples: list[float] = []
    i = 2
    while i < n - minFrames - 2:
        if smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1] and smooth[i] > peakGateDb:
            j, drop = _traceReleaseTail(smooth, i, maxFrames, noiseFloorDb)
            if (j - i) >= minFrames and drop >= 10.0:
                val = _fitDecayRt60((fastSmooth if (j - i) * frameSec < 0.22 else smooth)[i:j], frameSec)
                if val is not None:
                    rt60Samples.append(val)
            i = max(i + 1, j)
        else:
            i += 1
    return rt60Samples


def _estimateEndingTailRt60(smooth: np.ndarray, minFrames: int, frameSec: float, noiseFloorDb: float) -> float | None:
    tail = smooth[len(smooth) - min(len(smooth), int(round(6.0 / frameSec))) :]
    if len(tail) < minFrames:
        return None
    pkRel = int(np.argmax(tail[: max(1, len(tail) - minFrames)]))
    if float(tail[pkRel]) <= noiseFloorDb + 16.0:
        return None
    endSeg = tail[pkRel:]
    floorCut = np.where(endSeg <= noiseFloorDb + 4.0)[0]
    cut = int(floorCut[0]) if len(floorCut) > 0 else len(endSeg)
    if cut >= minFrames and float(endSeg[0] - endSeg[cut - 1]) >= 12.0:
        return _fitDecayRt60(endSeg[:cut], frameSec)
    return None


def _estimateBandRt60FromDecays(dbEnv: np.ndarray, frameSec: float, noiseFloorDb: float) -> tuple[float, int]:
    if len(dbEnv) < 20:
        return 1.0, 0
    ker7 = np.array([0.05, 0.12, 0.20, 0.26, 0.20, 0.12, 0.05], dtype=np.float64)
    ker3 = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    smooth7 = np.convolve(np.pad(dbEnv, 3, mode="edge"), ker7, mode="valid")
    smooth3 = np.convolve(np.pad(dbEnv, 1, mode="edge"), ker3, mode="valid")
    peakGateDb = max(noiseFloorDb + 14.0, float(np.percentile(smooth7, 95)) - 24.0)
    minFrames = max(5, int(round(0.14 / frameSec)))
    maxFrames = max(9, int(round(4.5 / frameSec)))
    rt60Samples = _scanReleaseDecays(smooth7, smooth3, minFrames, maxFrames, frameSec, noiseFloorDb, peakGateDb)
    rtEnd = _estimateEndingTailRt60(smooth7, minFrames, frameSec, noiseFloorDb)
    if not rt60Samples and rtEnd is None:
        shortMin = max(4, int(round(0.05 / frameSec)))
        rt60Samples = _scanReleaseDecays(smooth7, smooth3, shortMin, maxFrames, frameSec, noiseFloorDb, peakGateDb)
        rtEnd = _estimateEndingTailRt60(smooth7, shortMin, frameSec, noiseFloorDb)
    if not rt60Samples and rtEnd is None:
        fastMin = max(3, int(round(0.035 / frameSec)))
        fastGate = max(noiseFloorDb + 14.0, float(np.percentile(smooth3, 95)) - 24.0)
        rt60Samples = _scanReleaseDecays(smooth3, smooth3, fastMin, maxFrames, frameSec, noiseFloorDb, fastGate)
        rtEnd = _estimateEndingTailRt60(smooth3, fastMin, frameSec, noiseFloorDb)
    uniqueCount = len(rt60Samples) + (1 if rtEnd is not None else 0)
    if rtEnd is not None:
        rt60Samples.extend([rtEnd, rtEnd])
    if not rt60Samples:
        return 0.95, 0
    return round(float(np.clip(float(np.percentile(rt60Samples, 38)), 0.10, 4.5)), 3), uniqueCount


def _classifyHallAcoustics(
    rt60Eff: float,
) -> tuple[Literal["dry_studio", "chamber_room", "recital_hall", "concert_hall", "cathedral"], float, float]:
    if rt60Eff < 0.45:
        return "dry_studio", 6.0, 0.12
    if rt60Eff < 0.90:
        return "chamber_room", 12.0, 0.24
    if rt60Eff < 1.65:
        return "recital_hall", 20.0, 0.34
    if rt60Eff < 2.55:
        return "concert_hall", 28.0, 0.44
    return "cathedral", 40.0, 0.56


def estimateHallAcoustics(audio: np.ndarray, sampleRate: int = 44100, cqtCfg: CQTConfig | None = None) -> HallAcousticProfile:
    """Estimate live tuning offset (A4 Hz / cents) and 2-band RT60 reverb decay."""
    sr = int(sampleRate)
    if sr <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if cqtCfg is not None and int(cqtCfg.sampleRate) != sr:
        raise ValueError(f"sampleRate ({sr}) does not match cqtCfg.sampleRate ({cqtCfg.sampleRate})")
    ccfg = cqtCfg or CQTConfig(sampleRate=sr)
    y = _prepareHallAudio(audio, sr)
    if len(y) < sr or float(np.max(np.abs(y))) < 1e-5:
        return HallAcousticProfile()

    from engine.spectral.CQTNMF import estimateAudioTuningBins

    maxBins = 50.0 * float(ccfg.binsPerOctave) / 1200.0
    tuningBins = float(np.clip(float(estimateAudioTuningBins(y, ccfg)), -maxBins, maxBins))
    tuningCents = round(float(np.clip(tuningBins * (1200.0 / float(ccfg.binsPerOctave)), -50.0, 50.0)), 2)
    refA4 = round(float(np.clip(440.0 * (2.0 ** (tuningCents / 1200.0)), 415.0, 465.0)), 2)

    hop = _adaptiveHopForSr(sr)
    frameSec = hop / float(sr)
    nyq = 0.5 * float(sr)
    dbLo = _bandpassRmsDb(y, sr, min(150.0, nyq * 0.20), min(1400.0, nyq * 0.45), hop=hop)
    dbHi = _bandpassRmsDb(y, sr, min(1500.0, nyq * 0.48), min(6000.0, nyq * 0.95), hop=hop)
    rt60Lo, nLo = _estimateBandRt60FromDecays(dbLo, frameSec, float(np.percentile(dbLo, 5)))
    rt60Hi, nHi = _estimateBandRt60FromDecays(dbHi, frameSec, float(np.percentile(dbHi, 5)))
    if nLo == 0 and nHi > 0:
        rt60Lo = round(float(np.clip(rt60Hi / 0.72, 0.10, 4.5)), 3)
    hfDamp = round(float(np.clip(rt60Hi / max(0.10, rt60Lo), 0.35, 1.0)), 3)
    rt60Eff = round(0.50 * rt60Lo + 0.50 * rt60Hi, 3) if (rt60Lo > 1.8 and rt60Hi < 0.85 * rt60Lo) else rt60Lo
    hClass, preMs, wet = _classifyHallAcoustics(rt60Eff)
    return HallAcousticProfile(
        rt60Sec=rt60Eff, preDelayMs=preMs, wetDryRatio=wet, hfDampingRatio=hfDamp,
        tuningBins=round(tuningBins, 4), tuningCents=tuningCents, referenceA4Hz=refA4,
        decaySegmentsUsed=nLo + nHi, hallClass=hClass,
    )
