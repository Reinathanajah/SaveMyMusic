from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import Field
from engine.Schema import CamelModel
from scipy.optimize import nnls
from scipy.signal import butter, fftconvolve, sosfiltfilt

from engine.Config import CQTConfig


class HallAcousticProfile(CamelModel):
    """Measured concert hall acoustics & live pitch calibration extracted from target recording."""

    rt60Sec: float = Field(default=1.1, ge=0.10, le=4.5)
    preDelayMs: float = Field(default=18.0, ge=2.0, le=80.0)
    wetDryRatio: float = Field(default=0.30, ge=0.0, le=0.80)
    hfDampingRatio: float = Field(default=0.68, ge=0.25, le=1.05)
    tuningBins: float = Field(default=0.0, ge=-1.5, le=1.5)
    tuningCents: float = Field(default=0.0, ge=-50.0, le=50.0)
    referenceA4Hz: float = Field(default=440.0, ge=415.0, le=465.0)
    decaySegmentsUsed: int = Field(default=0, ge=0)
    hallClass: Literal["dry_studio", "chamber_room", "recital_hall", "concert_hall", "cathedral"] = "recital_hall"


def _bandpassRmsDb(
    y: np.ndarray,
    sr: int,
    fLo: float,
    fHi: float,
    hop: int = 512,
) -> np.ndarray:
    nyq = 0.5 * sr
    lo = max(20.0, min(fLo, nyq * 0.90)) / nyq
    hi = max(lo + 0.01, min(fHi, nyq * 0.95)) / nyq
    sos = butter(3, [lo, hi], btype="bandpass", output="sos")
    yb = sosfiltfilt(sos, y.astype(np.float64))
    nFrames = max(1, (len(yb) - hop) // hop)
    sq = yb[: nFrames * hop].reshape(nFrames, hop) ** 2
    rms = np.sqrt(np.mean(sq, axis=1) + 1e-12)
    return 20.0 * np.log10(rms + 1e-9)


def _fitDecayRt60(seg: np.ndarray, frameSec: float) -> float | None:
    """Fit linear dB/sec decay slope on `seg` and return valid RT60 in [0.15, 4.5] s."""
    t = np.arange(len(seg), dtype=np.float64) * frameSec
    t0 = t - np.mean(t)
    den = float(np.dot(t0, t0))
    if den <= 1e-9:
        return None
    slope = float(np.dot(t0, seg - np.mean(seg)) / den)
    if not (-250.0 <= slope <= -12.0):
        return None
    rt60Val = -60.0 / slope
    return rt60Val if 0.15 <= rt60Val <= 4.5 else None


def _traceReleaseTail(
    smooth: np.ndarray,
    peakIdx: int,
    maxFrames: int,
    noiseFloorDb: float,
) -> tuple[int, float]:
    """Follow downward decay from `peak_idx` until noise floor or re-attack (> +2.5 dB bounce)."""
    peakDb = float(smooth[peakIdx])
    j = peakIdx + 1
    minSeen = peakDb
    limit = min(len(smooth), peakIdx + maxFrames)
    while j < limit:
        cur = float(smooth[j])
        if cur < minSeen:
            minSeen = cur
        elif cur > minSeen + 2.5:
            break
        if cur <= noiseFloorDb + 3.0:
            j += 1
            break
        j += 1
    return j, peakDb - minSeen


def _estimateEndingTailRt60(
    smooth: np.ndarray,
    minFrames: int,
    frameSec: float,
    noiseFloorDb: float,
) -> float | None:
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


def _estimateBandRt60FromDecays(
    dbEnv: np.ndarray,
    frameSec: float,
    noiseFloorDb: float,
) -> tuple[float, int]:
    """
    Estimate reverberation time T60 (seconds to drop 60 dB) from natural post-peak release tails
    and the ending decay tail of a musical recording using robust median decay-slope fitting.
    """
    n = len(dbEnv)
    if n < 20:
        return 1.0, 0

    # Light 3-frame smoothing to remove fast vibrato/beating ripples
    smooth = np.convolve(dbEnv, np.array([0.25, 0.50, 0.25]), mode="same")
    rt60Samples: list[float] = []

    # 1. Scan internal release tails (local peaks followed by >= 10 dB downward decay over >= 0.22s)
    minFrames = max(5, int(round(0.22 / frameSec)))
    maxFrames = max(minFrames + 4, int(round(2.2 / frameSec)))
    i = 2
    while i < n - minFrames - 2:
        if smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1] and smooth[i] > noiseFloorDb + 14.0:
            j, drop = _traceReleaseTail(smooth, i, maxFrames, noiseFloorDb)
            if (j - i) >= minFrames and drop >= 10.0:
                rt60Val = _fitDecayRt60(smooth[i:j], frameSec)
                if rt60Val is not None:
                    rt60Samples.append(rt60Val)
            i = max(i + 1, j)
        else:
            i += 1

    # 2. Final ending decay tail (highest-signal pure concert room decay at the end of a piece!)
    rtEnd = _estimateEndingTailRt60(smooth, minFrames, frameSec, noiseFloorDb)
    if rtEnd is not None:
        # Weight final natural hall decay heavily (3 votes)
        rt60Samples.extend([rtEnd, rtEnd, rtEnd])

    if not rt60Samples:
        return 0.95, 0
    # 35th percentile separates genuine room reverberation tail from long sustained piano/organ strings
    est = float(np.percentile(rt60Samples, 35))
    return round(float(np.clip(est, 0.15, 3.6)), 3), len(rt60Samples)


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
    ccfg = cqtCfg or CQTConfig(sampleRate=sampleRate)
    if len(audio) < sampleRate or float(np.max(np.abs(audio))) < 1e-5:
        return HallAcousticProfile()

    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 2:
        y = np.mean(y, axis=1).astype(np.float32)

    # 1. Exact concert tuning estimation (across full piece up to 60s active region)
    from engine.spectral.CQTNMF import estimateAudioTuningBins  # lazy: breaks ingress<->spectral import cycle

    tuningBins = estimateAudioTuningBins(y, ccfg)
    # 1 bin at 36 bins/oct = 100/3 cents = 33.33 cents
    centsPerBin = 1200.0 / float(ccfg.binsPerOctave)
    tuningCents = round(tuningBins * centsPerBin, 2)
    refA4 = round(440.0 * (2.0 ** (tuningCents / 1200.0)), 2)

    # 2. Dual-band RT60 decay estimation
    hop = 512
    frameSec = hop / float(sampleRate)
    dbLo = _bandpassRmsDb(y, sampleRate, 150.0, 1400.0, hop=hop)
    dbHi = _bandpassRmsDb(y, sampleRate, 1500.0, 6000.0, hop=hop)

    floorLo = float(np.percentile(dbLo, 5))
    floorHi = float(np.percentile(dbHi, 5))

    rt60Lo, nLo = _estimateBandRt60FromDecays(dbLo, frameSec, floorLo)
    rt60Hi, nHi = _estimateBandRt60FromDecays(dbHi, frameSec, floorHi)

    hfDamp = round(float(np.clip(rt60Hi / max(0.15, rt60Lo), 0.35, 1.0)), 3)
    # Blend mid/high bands when low strings sustain far longer than room air absorption (piano pedal!)
    rt60Eff = (
        round(0.45 * rt60Lo + 0.55 * rt60Hi, 3)
        if (rt60Lo > 1.8 and rt60Hi < rt60Lo * 0.88)
        else rt60Lo
    )
    # Map RT60 cleanly to pre-delay, wet/dry ratio, and canonical hall class
    if rt60Eff < 0.45:
        hClass: Literal["dry_studio", "chamber_room", "recital_hall", "concert_hall", "cathedral"] = "dry_studio"
        preMs = 6.0
        wet = 0.12
    elif rt60Eff < 0.90:
        hClass = "chamber_room"
        preMs = 12.0
        wet = 0.24
    elif rt60Eff < 1.65:
        hClass = "recital_hall"
        preMs = 20.0
        wet = 0.34
    elif rt60Eff < 2.55:
        hClass = "concert_hall"
        preMs = 28.0
        wet = 0.44
    else:
        hClass = "cathedral"
        preMs = 40.0
        wet = 0.56

    return HallAcousticProfile(
        rt60Sec=rt60Eff,
        preDelayMs=preMs,
        wetDryRatio=wet,
        hfDampingRatio=hfDamp,
        tuningBins=round(tuningBins, 4),
        tuningCents=tuningCents,
        referenceA4Hz=refA4,
        decaySegmentsUsed=nLo + nHi,
        hallClass=hClass,
    )


def synthesizeHallRir(
    profile: HallAcousticProfile,
    sampleRate: int = 44100,
    maxRirSec: float = 2.4,
) -> np.ndarray:
    """
    Synthesize a deterministic dual-band frequency-damped Concert Hall Room Impulse Response (RIR)
    for matching dry MuseSounds Core slice renders to a live concert hall recording.
    """
    rirSec = min(maxRirSec, max(0.25, profile.rt60Sec * 1.15))
    n = max(1024, int(round(rirSec * sampleRate)))
    rng = np.random.default_rng(seed=20261211)

    t = np.arange(n, dtype=np.float64) / float(sampleRate)
    # Exponential decay constants: -60 dB at t = RT60 => exp(-6.9078 * t / RT60)
    tauLo = max(0.10, profile.rt60Sec)
    tauHi = max(0.08, profile.rt60Sec * profile.hfDampingRatio)
    envLo = np.exp(-6.907755 * t / tauLo)
    envHi = np.exp(-6.907755 * t / tauHi)

    noise = rng.standard_normal(n)
    # Split noise into low (< 1.5 kHz) and high (> 1.5 kHz) diffuse tails for realistic air absorption
    nyq = 0.5 * sampleRate
    cut = min(0.85, 1500.0 / nyq)
    sosLp = butter(2, cut, btype="lowpass", output="sos")
    sosHp = butter(2, cut, btype="highpass", output="sos")
    tailLo = sosfiltfilt(sosLp, noise) * envLo
    tailHi = sosfiltfilt(sosHp, noise) * envHi
    diffuse = tailLo + 0.72 * tailHi

    # Pre-delay ramp-in for realistic hall early reflections
    preIdx = max(1, min(n - 16, int(round((profile.preDelayMs / 1000.0) * sampleRate))))
    diffuse[:preIdx] = 0.0
    ramp = min(256, n - preIdx)
    diffuse[preIdx : preIdx + ramp] *= np.linspace(0.0, 1.0, ramp)

    # Add 5 deterministic early reflections (side walls + ceiling)
    for mult, gain in ((1.0, 0.32), (1.37, 0.24), (1.89, 0.19), (2.41, 0.14), (3.13, 0.10)):
        rIdx = int(round(preIdx * mult))
        if 0 < rIdx < n:
            diffuse[rIdx] += gain

    # Normalize diffuse energy relative to unit direct impulse
    diffNorm = float(np.sqrt(np.sum(diffuse**2)) + 1e-12)
    diffuse = diffuse / diffNorm

    rir = np.zeros(n, dtype=np.float64)
    rir[0] = 1.0 - 0.5 * profile.wetDryRatio
    rir += profile.wetDryRatio * diffuse
    rir /= float(np.sqrt(np.sum(rir**2)) + 1e-12)
    return rir.astype(np.float32)


def applyHallConvolution(
    dryAudio: np.ndarray,
    profile: HallAcousticProfile,
    sampleRate: int = 44100,
) -> np.ndarray:
    """Convolve dry audio with the estimated Concert Hall RIR, preserving length and RMS scale."""
    if len(dryAudio) == 0 or profile.wetDryRatio <= 1e-4:
        return dryAudio.astype(np.float32, copy=False)
    rir = synthesizeHallRir(profile, sampleRate=sampleRate)
    wet = fftconvolve(dryAudio.astype(np.float32), rir, mode="full")[: len(dryAudio)]
    # Match RMS safely to avoid volume drift
    rmsIn = float(np.sqrt(np.mean(dryAudio.astype(np.float64) ** 2)) + 1e-9)
    rmsOut = float(np.sqrt(np.mean(wet.astype(np.float64) ** 2)) + 1e-9)
    wet = wet * (rmsIn / rmsOut)
    return wet.astype(np.float32)


def applyCausalHallDereverb(
    audio: np.ndarray,
    profile: HallAcousticProfile,
    sampleRate: int = 44100,
    minRt60Sec: float = 1.25,
) -> np.ndarray:
    """
    F03 Pure-DSP Causal Late-Reverb Wiener Dereverberation Operator:
      Activated automatically in reverberant concert halls (`rt60_sec >= min_rt60_sec`).
      Delays the exponential late-reverb power estimator by 4 STFT frames (~46 ms) so direct
      hammer/bow attacks are NEVER attenuated, while uncovering quiet/masked notes buried
      under diffuse concert hall tails. Returns audio unchanged in dry/chamber rooms.
    """
    if len(audio) < 4096 or profile.rt60Sec < minRt60Sec:
        return audio.astype(np.float32, copy=False)

    import librosa

    y = np.asarray(audio, dtype=np.float32)
    nFft = 2048
    hop = 512
    delay = 4
    S = librosa.stft(y, n_fft=nFft, hop_length=hop, window="hann")
    mag2 = (np.abs(S) ** 2).astype(np.float64)
    if mag2.shape[1] <= delay + 2:
        return y

    tauFrames = max(4.0, (float(profile.rt60Sec) * 0.18) / (hop / float(sampleRate)))
    decay = float(np.exp(-1.0 / tauFrames))
    alphaSub = float(np.clip(0.28 + 0.12 * (float(profile.rt60Sec) - 1.0), 0.20, 0.48))

    lateRev = np.zeros_like(mag2)
    acc = np.zeros(mag2.shape[0], dtype=np.float64)
    for tI in range(delay, mag2.shape[1]):
        acc = decay * acc + (1.0 - decay) * mag2[:, tI - delay]
        lateRev[:, tI] = acc

    # Smooth Wiener dereverb gain with 0.38 spectral floor to preserve natural piano body
    gain = np.sqrt(np.clip((mag2 - alphaSub * lateRev) / (mag2 + 1e-12), 0.38**2, 1.0))
    yOut = librosa.istft(S * gain, hop_length=hop, length=len(y), window="hann")
    return yOut.astype(np.float32)


def computeHallMatchedCqtResidual(
    liveAudio: np.ndarray,
    dryRenderAudio: np.ndarray,
    hallProfile: HallAcousticProfile,
    cqtCfg: CQTConfig,
    codecWeights: np.ndarray | None = None,
    synTuningBins: float = 0.0,
) -> tuple[float, float, float]:
    """
    Compute tuning-compensated, Hall-RT60-matched, codec-weighted CQT residual between
    live concert audio and a MuseSounds Core slice render.
    Solves NNLS: `V_live ~= alpha_dry * V_dry + beta_wet * V_hall` so residual reflects true
    pitch/rhythm/pedal errors rather than dry-vs-concert-hall acoustics!
    Returns `(residual_hall_matched, alpha_dry, beta_wet)`.
    """
    from engine.spectral.CQTNMF import computePhaseInvariantCqt  # lazy: breaks ingress<->spectral import cycle

    n = min(len(liveAudio), len(dryRenderAudio))
    if n < 2048:
        return 1.0, 0.0, 0.0
    yLive = liveAudio[:n]
    yDry = dryRenderAudio[:n]
    yWet = applyHallConvolution(yDry, hallProfile, sampleRate=cqtCfg.sampleRate)

    # Align BOTH live audio (hall_profile.tuning_bins) and synth audio (syn_tuning_bins, e.g.
    # MuseSounds Core A4=442.3 Hz) onto the exact canonical A4=440.00 Hz CQT bin lattice!
    vLive = computePhaseInvariantCqt(yLive, cqtCfg, tuning=hallProfile.tuningBins)
    vDry = computePhaseInvariantCqt(yDry, cqtCfg, tuning=synTuningBins)
    vWet = computePhaseInvariantCqt(yWet, cqtCfg, tuning=synTuningBins)

    tMin = min(vLive.shape[1], vDry.shape[1], vWet.shape[1])
    if tMin == 0:
        return 1.0, 0.0, 0.0
    vLive = vLive[:, :tMin]
    vDry = vDry[:, :tMin]
    vWet = vWet[:, :tMin]

    if codecWeights is not None and len(codecWeights) == vLive.shape[0]:
        w = np.sqrt(np.clip(codecWeights, 0.1, 1.0))[:, None]
        vLive = vLive * w
        vDry = vDry * w
        vWet = vWet * w

    denom = float(np.linalg.norm(vLive))
    if denom < 1e-8:
        return 0.0, 0.0, 0.0

    # Non-negative 2-component mix: V_live ~= alpha * V_dry + beta * V_wet
    A = np.column_stack([vDry.ravel(), vWet.ravel()])
    coeffs, _ = nnls(A, vLive.ravel())
    alpha, beta = float(coeffs[0]), float(coeffs[1])
    vHat = alpha * vDry + beta * vWet
    res = float(np.linalg.norm(vLive - vHat) / denom)
    return round(res, 5), round(alpha, 4), round(beta, 4)
