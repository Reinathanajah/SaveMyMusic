from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import Field
from scipy.optimize import nnls
from scipy.signal import butter, fftconvolve, sosfiltfilt

from engine.Config import CQTConfig
from engine.ingress.CodecProfile import MIN_CODEC_WEIGHT
from engine.Schema import CamelModel

_LN_1E6 = 13.815510557964274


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
    rt60BandsSec: dict[str, float] = Field(default_factory=dict)
    drrDb: float | None = Field(default=None, ge=-25.0, le=35.0)
    alreadyDereverbedFraction: float = Field(default=0.0, ge=0.0, le=1.0)


def _adaptiveHopForSr(sr: int) -> int:
    """Scale analysis hop proportionally to sampleRate (~11.61 ms frame period, 512 @ 44.1 kHz)."""
    if int(sr) <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sr}")
    return max(64, int(round(float(sr) * (512.0 / 44100.0))))


def _prepareHallAudio(audio: np.ndarray, sampleRate: int) -> np.ndarray:
    """Validate finiteness and downmix 1D or 2D stereo (C, N)/(N, C) audio to 1D float32 mono."""
    if int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    y = np.asarray(audio, dtype=np.float32)
    if y.size > 0 and not np.all(np.isfinite(y)):
        raise ValueError("audio contains non-finite (NaN or Inf) values")
    if y.ndim == 2:
        y = np.mean(y, axis=0, dtype=np.float32) if (y.shape[0] <= 8 and y.shape[0] < y.shape[1]) else np.mean(y, axis=1, dtype=np.float32)
    elif y.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {y.shape}")
    return y


def _bandpassRmsDb(y: np.ndarray, sr: int, fLo: float, fHi: float, hop: int | None = None) -> np.ndarray:
    y64 = np.asarray(y, dtype=np.float64)
    if y64.ndim != 1:
        raise ValueError(f"_bandpassRmsDb expects 1D mono audio, got shape {y64.shape}")
    if y64.size > 0 and not np.all(np.isfinite(y64)):
        raise ValueError("_bandpassRmsDb audio contains non-finite values")
    fLoF, fHiF = float(fLo), float(fHi)
    if not (math.isfinite(fLoF) and math.isfinite(fHiF)) or not (0.0 < fLoF < fHiF):
        raise ValueError(f"Invalid bandpass bounds: require finite 0 < fLo < fHi, got fLo={fLo}, fHi={fHi}")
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
        rmsVal = float(np.sqrt(np.mean(yb * yb) + 1e-12))
        return np.array([20.0 * math.log10(rmsVal + 1e-9)], dtype=np.float64)
    nFrames = len(yb) // effHop
    sq = yb[: nFrames * effHop].reshape(nFrames, effHop) ** 2
    rms = np.sqrt(np.mean(sq, axis=1) + 1e-12)
    return 20.0 * np.log10(rms + 1e-9)


def _fitDecayRt60(seg: np.ndarray, frameSec: float) -> float | None:
    """Fit ISO-3382 T30 ([-5, -35] dB) with T20 ([-5, -25] dB) fallback on [0.10, 4.5] s."""
    p0 = float(seg[0])
    k0 = 0
    if len(seg) >= 6:
        below5 = np.flatnonzero(seg <= p0 - 5.0)
        if below5.size > 0 and len(seg) - int(below5[0]) >= 3:
            k0 = int(below5[0])
    below35 = np.flatnonzero(seg[k0:] <= p0 - 35.0)
    below25 = np.flatnonzero(seg[k0:] <= p0 - 25.0)
    if below35.size > 0 and int(below35[0]) >= 3:
        k1 = k0 + int(below35[0]) + 1
    elif below25.size > 0 and int(below25[0]) >= 2:
        k1 = k0 + int(below25[0]) + 1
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
    """Follow downward decay from `peakIdx` until ISO-3382 floor (-38 dB / noise floor) or > +3.0 dB re-attack."""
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


def _estimateEndingTailRt60(smooth: np.ndarray, minFrames: int, frameSec: float, noiseFloorDb: float) -> float | None:
    """Estimate RT60 from the final natural concert room decay at the end of the piece."""
    n = len(smooth)
    tailWin = min(n, int(round(6.0 / frameSec)))
    tail = smooth[n - tailWin :]
    if len(tail) < minFrames:
        return None
    pkRel = int(np.argmax(tail[: max(1, len(tail) - minFrames)]))
    if float(tail[pkRel]) <= noiseFloorDb + 16.0:
        return None
    endSeg = tail[pkRel:]
    floorCut = np.where(endSeg <= noiseFloorDb + 4.0)[0]
    cut = int(floorCut[0]) if len(floorCut) > 0 else len(endSeg)
    if cut < minFrames:
        return None
    seg = endSeg[:cut]
    if float(seg[0] - seg[-1]) < 12.0:
        return None
    return _fitDecayRt60(seg, frameSec)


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
                srcEnv = fastSmooth if (j - i) * frameSec < 0.22 else smooth
                rt60Val = _fitDecayRt60(srcEnv[i:j], frameSec)
                if rt60Val is not None:
                    rt60Samples.append(rt60Val)
            i = max(i + 1, j)
        else:
            i += 1
    return rt60Samples


def _estimateBandRt60FromDecays(dbEnv: np.ndarray, frameSec: float, noiseFloorDb: float) -> tuple[float, int]:
    """Estimate reverberation time T60 (seconds to drop 60 dB) via T30/T20 release tail fitting."""
    if len(dbEnv) < 20:
        return 1.0, 0

    ker7 = np.array([0.05, 0.12, 0.20, 0.26, 0.20, 0.12, 0.05], dtype=np.float64)
    ker3 = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    smooth7 = np.convolve(np.pad(dbEnv, 3, mode="edge"), ker7, mode="valid")
    smooth3 = np.convolve(np.pad(dbEnv, 1, mode="edge"), ker3, mode="valid")
    peakGateDb = max(noiseFloorDb + 14.0, float(np.percentile(smooth7, 95)) - 24.0)

    minFrames = max(5, int(round(0.14 / frameSec)))
    maxFrames = max(minFrames + 4, int(round(4.5 / frameSec)))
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
    """Map effective RT60 (sec) to canonical (hallClass, preDelayMs, wetDryRatio)."""
    if rt60Eff < 0.45:
        return "dry_studio", 6.0, 0.12
    if rt60Eff < 0.90:
        return "chamber_room", 12.0, 0.24
    if rt60Eff < 1.65:
        return "recital_hall", 20.0, 0.34
    if rt60Eff < 2.55:
        return "concert_hall", 28.0, 0.44
    return "cathedral", 40.0, 0.56


def _estimateBandDrrDb(y: np.ndarray, hop: int, frameSec: float) -> float | None:
    y64 = np.asarray(y, dtype=np.float64)
    nFrames = len(y64) // hop
    if nFrames < 20:
        return None
    pwr = np.mean(y64[: nFrames * hop].reshape(nFrames, hop) ** 2, axis=1) + 1e-12
    db, p70 = 10.0 * np.log10(pwr), float(np.percentile(10.0 * np.log10(pwr), 70))
    dF, r0 = max(1, int(round(0.030 / frameSec))), max(2, int(round(0.050 / frameSec)))
    r1, step = max(r0 + 2, int(round(0.180 / frameSec))), max(r0 + 4, int(round(0.250 / frameSec)))
    ratios, i = [], 1
    while i < nFrames - r1:
        if db[i] >= p70 and (db[i] - db[i - 1]) >= 5.0:
            eDir, eRev = float(np.sum(pwr[i : i + dF])), float(np.sum(pwr[i + r0 : i + r1]))
            if eDir > 1e-10 and eRev > 1e-12:
                ratios.append(float(np.clip(10.0 * math.log10(eDir / eRev), -20.0, 30.0)))
            i += step
            continue
        i += 1
    return round(float(np.median(ratios)), 2) if ratios else None


def _estimateFourBandRt60AndDrr(
    y: np.ndarray, sr: int, hop: int, frameSec: float, rt60Lo: float, rt60Hi: float,
) -> tuple[dict[str, float], float | None]:
    nyq, bands = 0.5 * float(sr), {}
    for name, fLo, fHi, fb in (("low", 60.0, 250.0, rt60Lo), ("low_mid", 250.0, 1000.0, rt60Lo), ("high_mid", 1000.0, 4000.0, rt60Hi), ("high", 4000.0, 12000.0, rt60Hi)):
        effLo, effHi = min(fLo, nyq * 0.85), min(fHi, nyq * 0.95)
        if effHi <= effLo * 1.15:
            bands[name] = round(float(fb), 3)
            continue
        dbB = _bandpassRmsDb(y, sr, effLo, effHi, hop=hop)
        rtB, nB = _estimateBandRt60FromDecays(dbB, frameSec, float(np.percentile(dbB, 5)))
        bands[name] = round(float(rtB if nB > 0 else fb), 3)
    return bands, _estimateBandDrrDb(y, hop, frameSec)


def estimateHallAcoustics(
    audio: np.ndarray,
    sampleRate: int = 44100,
    cqtCfg: CQTConfig | None = None,
) -> HallAcousticProfile:
    """
    Unit 1A Concert Hall Acoustic Profiler:
      1. Measures live concert tuning deviation (`A4` Hz & cents) via CQT sub-semitone histogram.
      2. Measures low/mid-band (`150-1400 Hz`) and high-band (`1500-6000 Hz`) natural RT60 decay.
      3. Estimates early-reflection pre-delay and diffuse wet/dry ratio for hall-matched residual verification.
    """
    sr = int(sampleRate)
    if sr <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if cqtCfg is not None and int(cqtCfg.sampleRate) != sr:
        raise ValueError(f"sampleRate ({sr}) does not match cqtCfg.sampleRate ({cqtCfg.sampleRate})")
    ccfg = cqtCfg or CQTConfig(sampleRate=sr)
    y = _prepareHallAudio(audio, sr)
    if len(y) < sr or float(np.max(np.abs(y))) < 1e-5:
        return HallAcousticProfile()

    from engine.spectral.CQTNMF import estimateAudioTuningBins  # lazy: breaks ingress<->spectral import cycle

    maxTuningBins = 50.0 * float(ccfg.binsPerOctave) / 1200.0
    tuningBins = float(np.clip(float(estimateAudioTuningBins(y, ccfg)), -maxTuningBins, maxTuningBins))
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
    if rt60Lo > 1.8 and rt60Hi < 0.85 * rt60Lo:
        rt60Eff = round(0.50 * rt60Lo + 0.50 * rt60Hi, 3)
    else:
        rt60Eff = rt60Lo

    hClass, preMs, wet = _classifyHallAcoustics(rt60Eff)
    rt60Bands, drrDb = _estimateFourBandRt60AndDrr(y, sr, hop, frameSec, rt60Lo, rt60Hi)
    return HallAcousticProfile(
        rt60Sec=rt60Eff, preDelayMs=preMs, wetDryRatio=wet, hfDampingRatio=hfDamp,
        tuningBins=round(tuningBins, 4), tuningCents=tuningCents, referenceA4Hz=refA4,
        decaySegmentsUsed=nLo + nHi, hallClass=hClass, rt60BandsSec=rt60Bands, drrDb=drrDb,
    )


def _synthesizeMultibandDiffuse(noise: np.ndarray, t: np.ndarray, sr: int, profile: HallAcousticProfile) -> np.ndarray:
    nyq = 0.5 * float(sr)
    bands = profile.rt60BandsSec or {}
    if bands and nyq > 4500.0 and len(noise) > 24:
        specs = (("low", None, 250.0, 0.85), ("low_mid", 250.0, 1000.0, 1.00), ("high_mid", 1000.0, 4000.0, 0.88), ("high", 4000.0, None, 0.62))
        acc = np.zeros_like(noise)
        for name, fLo, fHi, gain in specs:
            envB = np.exp(-6.907755 * t / max(0.08, float(bands.get(name, profile.rt60Sec))))
            sos = butter(2, min(0.85, float(fHi) / nyq), btype="lowpass", output="sos") if fLo is None else (
                butter(2, min(0.85, float(fLo) / nyq), btype="highpass", output="sos") if fHi is None
                else butter(2, [min(0.85, fLo / nyq), min(0.92, fHi / nyq)], btype="bandpass", output="sos")
            )
            acc += gain * sosfiltfilt(sos, noise) * envB
        return acc
    envLo, envHi = np.exp(-6.907755 * t / max(0.10, profile.rt60Sec)), np.exp(-6.907755 * t / max(0.08, profile.rt60Sec * profile.hfDampingRatio))
    if nyq > 1700.0 and len(noise) > 24:
        cut = min(0.85, 1500.0 / nyq)
        return sosfiltfilt(butter(2, cut, btype="lowpass", output="sos"), noise) * envLo + 0.72 * sosfiltfilt(butter(2, cut, btype="highpass", output="sos"), noise) * envHi
    return noise * envLo


def _effectiveWetRatio(profile: HallAcousticProfile) -> float:
    baseWet = float(profile.wetDryRatio)
    if profile.drrDb is None or not math.isfinite(float(profile.drrDb)):
        return baseWet
    drrWet = 1.0 / (1.0 + 10.0 ** (float(profile.drrDb) / 10.0))
    return float(np.clip(0.55 * baseWet + 0.45 * drrWet, 0.0, 0.80))


def synthesizeHallRir(
    profile: HallAcousticProfile,
    sampleRate: int = 44100,
    maxRirSec: float = 2.4,
) -> np.ndarray:
    sr = int(sampleRate)
    if sr <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    maxSec = float(maxRirSec)
    if not math.isfinite(maxSec) or maxSec <= 0.0:
        raise ValueError(f"maxRirSec must be finite and > 0, got {maxRirSec}")

    maxBandRt = max((float(v) for v in (profile.rt60BandsSec or {}).values()), default=float(profile.rt60Sec))
    rirSec = min(maxSec, max(0.25, max(float(profile.rt60Sec), maxBandRt) * 1.15))
    n = max(256, int(round(rirSec * sr)))
    rng = np.random.default_rng(seed=20261211)
    t = np.arange(n, dtype=np.float64) / float(sr)
    diffuse = _synthesizeMultibandDiffuse(rng.standard_normal(n), t, sr, profile)

    preIdx = max(1, min(n - 16, int(round((profile.preDelayMs / 1000.0) * sr)))) if n > 20 else 1
    diffuse[:preIdx] = 0.0
    ramp = min(256, max(1, n - preIdx))
    diffuse[preIdx : preIdx + ramp] *= np.linspace(0.0, 1.0, ramp)
    diffuse = diffuse / float(np.sqrt(np.sum(diffuse**2)) + 1e-12)

    early = np.zeros(n, dtype=np.float64)
    for mult, gain in ((1.0, 0.32), (1.37, 0.24), (1.89, 0.19), (2.41, 0.14), (3.13, 0.10)):
        rIdx = int(round(preIdx * mult))
        if 0 < rIdx < n:
            early[rIdx] += gain
    earlyNorm = float(np.sqrt(np.sum(early**2)))
    if earlyNorm > 1e-12:
        diffuse = 0.90 * diffuse + 0.35 * (early / earlyNorm)
        diffuse /= float(np.sqrt(np.sum(diffuse**2)) + 1e-12)

    effWet = _effectiveWetRatio(profile)
    rir = np.zeros(n, dtype=np.float64)
    rir[0] = 1.0 - 0.5 * effWet
    rir += effWet * diffuse
    rir /= float(np.sqrt(np.sum(rir**2)) + 1e-12)
    return rir.astype(np.float32)


def applyHallConvolution(
    dryAudio: np.ndarray,
    profile: HallAcousticProfile,
    sampleRate: int = 44100,
) -> np.ndarray:
    """Convolve dry audio causally (`mode='full'[:N]`) with Concert Hall RIR, preserving length and RMS."""
    y = _prepareHallAudio(dryAudio, sampleRate)
    if len(y) == 0 or profile.wetDryRatio <= 1e-4:
        return y.copy()
    rir = synthesizeHallRir(profile, sampleRate=sampleRate)
    wet = fftconvolve(y, rir, mode="full")[: len(y)]
    rmsIn = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-9)
    rmsOut = float(np.sqrt(np.mean(wet.astype(np.float64) ** 2)) + 1e-9)
    wet = wet * (rmsIn / rmsOut)
    return wet.astype(np.float32)


def _smoothDereverbGain(gain: np.ndarray) -> np.ndarray:
    """Separable 3-bin x 3-frame edge-padded smoothing to suppress Wiener musical noise."""
    kernel = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    out = gain
    if out.shape[0] >= 3:
        padF = np.pad(out, ((1, 1), (0, 0)), mode="edge")
        out = kernel[0] * padF[:-2, :] + kernel[1] * padF[1:-1, :] + kernel[2] * padF[2:, :]
    if out.shape[1] >= 3:
        padT = np.pad(out, ((0, 0), (1, 1)), mode="edge")
        out = kernel[0] * padT[:, :-2] + kernel[1] * padT[:, 1:-1] + kernel[2] * padT[:, 2:]
    return out


def computeDereverbAlphaSub(profile: HallAcousticProfile) -> float:
    remFrac = max(0.0, 1.0 - float(profile.alreadyDereverbedFraction))
    if remFrac <= 0.015:
        return 0.0
    drrAdj = (
        float(np.clip((4.0 - float(profile.drrDb)) * 0.015, -0.10, 0.14))
        if (profile.drrDb is not None and math.isfinite(float(profile.drrDb)))
        else 0.0
    )
    baseAlpha = float(np.clip(0.28 + 0.12 * (float(profile.rt60Sec) - 1.0) + drrAdj, 0.18, 0.52))
    return round(float(np.clip(baseAlpha * remFrac, 0.0, 0.52)), 4)


def _buildPerBinDereverbDecay(nFft: int, sr: int, hop: int, profile: HallAcousticProfile) -> np.ndarray:
    freqs = np.fft.rfftfreq(nFft, d=1.0 / float(sr))
    bands = profile.rt60BandsSec or {}
    baseRt = float(profile.rt60Sec)
    rtVec = np.full(freqs.shape, baseRt, dtype=np.float64)
    if bands:
        rtVec = np.where(freqs < 250.0, float(bands.get("low", baseRt)), rtVec)
        rtVec = np.where((freqs >= 250.0) & (freqs < 1000.0), float(bands.get("low_mid", baseRt)), rtVec)
        rtVec = np.where((freqs >= 1000.0) & (freqs < 4000.0), float(bands.get("high_mid", baseRt)), rtVec)
        rtVec = np.where(freqs >= 4000.0, float(bands.get("high", baseRt)), rtVec)
    tauPowerSec = np.maximum(0.05, rtVec / _LN_1E6)
    tauFrames = np.maximum(2.0, tauPowerSec / (hop / float(sr)))
    return np.exp(-1.0 / tauFrames)


def applyCausalHallDereverb(
    audio: np.ndarray,
    profile: HallAcousticProfile,
    sampleRate: int = 44100,
    minRt60Sec: float = 1.25,
) -> np.ndarray:
    sr = int(sampleRate)
    if sr <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    minRt = float(minRt60Sec)
    if not math.isfinite(minRt) or minRt < 0.0:
        raise ValueError(f"minRt60Sec must be finite and >= 0, got {minRt60Sec}")
    y = _prepareHallAudio(audio, sr)
    alphaSub = computeDereverbAlphaSub(profile)
    if len(y) < 4096 or profile.rt60Sec < minRt or alphaSub <= 1e-4 or float(np.max(np.abs(y))) < 1e-8:
        return y.copy()

    import librosa

    hop = _adaptiveHopForSr(sr)
    nFft = max(512, 1 << int(round(math.log2(max(512.0, hop * 4.0)))))
    delay = max(2, int(round((0.0464 * float(sr)) / float(hop))))
    S = librosa.stft(y, n_fft=nFft, hop_length=hop, window="hann")
    mag2 = (np.abs(S) ** 2).astype(np.float64)
    if mag2.shape[1] <= delay + 2:
        return y.copy()

    decayVec = _buildPerBinDereverbDecay(nFft, sr, hop, profile)
    lateRev = np.zeros_like(mag2)
    acc = np.zeros(mag2.shape[0], dtype=np.float64)
    for tI in range(delay, mag2.shape[1]):
        acc = decayVec * acc + (1.0 - decayVec) * mag2[:, tI - delay]
        lateRev[:, tI] = acc

    rawGain = np.sqrt(np.clip((mag2 - alphaSub * lateRev) / (mag2 + 1e-12), 0.38**2, 1.0))
    gain = _smoothDereverbGain(rawGain)
    yOut = librosa.istft(S * gain, hop_length=hop, length=len(y), window="hann")
    return np.nan_to_num(yOut, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def computeHallMatchedCqtResidual(
    liveAudio: np.ndarray, dryRenderAudio: np.ndarray, hallProfile: HallAcousticProfile,
    cqtCfg: CQTConfig, codecWeights: np.ndarray | None = None, synTuningBins: float = 0.0,
) -> tuple[float, float, float]:
    from engine.spectral.CQTNMF import computePhaseInvariantCqt

    yLiveAll = _prepareHallAudio(liveAudio, cqtCfg.sampleRate)
    yDryAll = _prepareHallAudio(dryRenderAudio, cqtCfg.sampleRate)
    n = min(len(yLiveAll), len(yDryAll))
    if n < 2048:
        return 1.0, 0.0, 0.0
    yLive, yDry = yLiveAll[:n], yDryAll[:n]
    yWet = applyHallConvolution(yDry, hallProfile, sampleRate=cqtCfg.sampleRate)
    vLive = computePhaseInvariantCqt(yLive, cqtCfg, tuning=hallProfile.tuningBins)
    vDry = computePhaseInvariantCqt(yDry, cqtCfg, tuning=synTuningBins)
    vWet = computePhaseInvariantCqt(yWet, cqtCfg, tuning=synTuningBins)
    tMin = min(vLive.shape[1], vDry.shape[1], vWet.shape[1])
    if tMin == 0:
        return 1.0, 0.0, 0.0
    vLive, vDry, vWet = vLive[:, :tMin], vDry[:, :tMin], vWet[:, :tMin]
    nBins = vLive.shape[0]
    if codecWeights is not None:
        wArr = np.asarray(codecWeights, dtype=np.float64)
        if wArr.ndim != 1 or len(wArr) != nBins:
            raise ValueError(f"codecWeights must be 1D with length {nBins}, got shape {wArr.shape}")
        if not np.all(np.isfinite(wArr)):
            raise ValueError("codecWeights contains non-finite (NaN or Inf) values")
        w = np.sqrt(np.clip(wArr, MIN_CODEC_WEIGHT, 1.0))[:, None]
        vLive, vDry, vWet = vLive * w, vDry * w, vWet * w
    denom = float(np.linalg.norm(vLive))
    if denom < 1e-8:
        synNorm = max(float(np.linalg.norm(vDry)), float(np.linalg.norm(vWet)))
        return (0.0, 0.0, 0.0) if synNorm < 1e-8 else (1.0, 0.0, 0.0)
    coeffs, _ = nnls(np.column_stack([vDry.ravel(), vWet.ravel()]), vLive.ravel())
    alpha, beta = float(coeffs[0]), float(coeffs[1])
    res = float(np.linalg.norm(vLive - (alpha * vDry + beta * vWet)) / denom)
    return round(res, 5), round(alpha, 4), round(beta, 4)
