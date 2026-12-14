from __future__ import annotations

import numpy as np
from pydantic import Field
from engine.Schema import CamelModel


class Basis1MelodicVector(CamelModel):
    """
    Basis 1 (20D): Melodic contour, rhythmic complexity, voice-leading, and harmonic tension
    for a single (bar, instrument) node.
    """

    noteDensity: float = Field(default=0.0, ge=0.0, le=1.0)
    pitchCenterNorm: float = Field(default=0.5, ge=0.0, le=1.0)
    pitchSpanNorm: float = Field(default=0.0, ge=0.0, le=1.0)
    contourUpRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    contourDownRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    contourRepeatRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    stepwiseRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    leapRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    chromaticRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    harmonicTension: float = Field(default=0.0, ge=0.0, le=1.0)
    syncopationRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    tripletRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    polyphonyRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    pitchClassEntropy: float = Field(default=0.0, ge=0.0, le=1.0)
    # 6-bin melodic interval histogram: [unison, 1-2st, 3-4st, 5-6st, 7st, >=8st]
    intervalHist6: list[float] = Field(default_factory=lambda: [0.0] * 6, min_length=6, max_length=6)

    def toArray(self) -> np.ndarray:
        return np.array(
            [
                self.noteDensity,
                self.pitchCenterNorm,
                self.pitchSpanNorm,
                self.contourUpRatio,
                self.contourDownRatio,
                self.contourRepeatRatio,
                self.stepwiseRatio,
                self.leapRatio,
                self.chromaticRatio,
                self.harmonicTension,
                self.syncopationRatio,
                self.tripletRatio,
                self.polyphonyRatio,
                self.pitchClassEntropy,
                *self.intervalHist6,
            ],
            dtype=np.float32,
        )


class Basis2OrnamentVector(CamelModel):
    """
    Basis 2 (12D): Ornamentation, articulation FSM profile, dynamics/hairpins, tempo curve,
    and mixer branch state for a single (bar, instrument) node.
    """

    dynamicLevelNorm: float = Field(default=0.6, ge=0.0, le=1.0)
    dynamicVariance: float = Field(default=0.0, ge=0.0, le=1.0)
    hasCrescendo: float = Field(default=0.0, ge=0.0, le=1.0)
    hasDiminuendo: float = Field(default=0.0, ge=0.0, le=1.0)
    staccatoRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    legatoRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    tenutoRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    accentRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    appoggiaturaRatio: float = Field(default=0.0, ge=0.0, le=1.0)
    tempoCurveNorm: float = Field(default=0.5, ge=0.0, le=1.0)  # 0.0=rit, 0.5=steady, 1.0=accel
    mixerGainNorm: float = Field(default=0.5, ge=0.0, le=1.0)
    durationDutyCycle: float = Field(default=0.0, ge=0.0, le=1.0)

    def toArray(self) -> np.ndarray:
        return np.array(
            [
                self.dynamicLevelNorm,
                self.dynamicVariance,
                self.hasCrescendo,
                self.hasDiminuendo,
                self.staccatoRatio,
                self.legatoRatio,
                self.tenutoRatio,
                self.accentRatio,
                self.appoggiaturaRatio,
                self.tempoCurveNorm,
                self.mixerGainNorm,
                self.durationDutyCycle,
            ],
            dtype=np.float32,
        )


class Basis3SoundVector(CamelModel):
    """
    Basis 3 (16D): Core internal instrument handling, orchestral family domain, register,
    spectral centroid, de-tail decay, and H1..H8 harmonic overtone fingerprint.
    """

    # One-hot family: [strings, woodwinds, brass, percussion, keyboard]
    familyOnehot5: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0, 0.0], min_length=5, max_length=5)
    registerNorm: float = Field(default=0.5, ge=0.0, le=1.0)
    spectralCentroidLogNorm: float = Field(default=0.5, ge=0.0, le=1.0)
    tailDecayNorm: float = Field(default=0.25, ge=0.0, le=1.0)
    harmonicProfile8: list[float] = Field(default_factory=lambda: [1.0] + [0.0] * 7, min_length=8, max_length=8)

    def toArray(self) -> np.ndarray:
        return np.array(
            [
                *self.familyOnehot5,
                self.registerNorm,
                self.spectralCentroidLogNorm,
                self.tailDecayNorm,
                *self.harmonicProfile8,
            ],
            dtype=np.float32,
        )


class LaplaceComplexShard(CamelModel):
    """
    Phase-invariant 3D Laplace s-plane acoustic shard (s = sigma + j*d_omega) across K=8
    harmonic bands:
      - magnitudes A_k: normalized harmonic energy [0, 1]
      - damping_sigmas sigma_k <= 0 (1/s): exponential post-peak decay rate (steep negative for
        staccato/percussive, near-zero for sustained legato)
      - freq_mod_domega d_omega_k >= 0: local sub-semitone vibrato/rubato spectral spread
      - onset_sharpness >= 0: normalized attack transient rise rate
    """

    magnitudes: list[float] = Field(default_factory=lambda: [0.0] * 8, min_length=8, max_length=8)
    dampingSigmas: list[float] = Field(default_factory=lambda: [0.0] * 8, min_length=8, max_length=8)
    freqModDomega: list[float] = Field(default_factory=lambda: [0.0] * 8, min_length=8, max_length=8)
    onsetSharpness: float = Field(default=0.0, ge=0.0, le=1.0)
    meanDampingSigma: float = 0.0
    meanVibratoCents: float = 0.0

    def toComplexArray(self) -> np.ndarray:
        """
        Map (A_k, sigma_k, d_omega_k) onto complex Laplace pole coordinates:
          z_k = A_k * exp(clip(sigma_k / 6.0, -2.0, 0.0) + j * clip(d_omega_k * 1.5, 0.0, pi/2))
        Strictly invariant to raw audio phase scrambling while preserving 3D magnitude +
        attack-decay damping + vibrato/modulation geometry.
        """
        amps = np.asarray(self.magnitudes, dtype=np.float64)
        sigScaled = np.clip(np.asarray(self.dampingSigmas, dtype=np.float64) / 6.0, -2.0, 0.0)
        angle = np.clip(np.asarray(self.freqModDomega, dtype=np.float64) * 1.5, 0.0, np.pi / 2.0)
        return amps * np.exp(sigScaled + 1j * angle)


class BarFootprintNode(CamelModel):
    """
    Packed 3-basis planar bar-instrument footprint node paired with its Laplace complex
    acoustic shard and locality-preserving integer keys (64-bit partitioned SimHash +
    24-bit interleaved Morton Z-order key for vEB integer universe indexing).
    """

    pieceId: str = "target"
    styleLabel: str = "unknown"
    measureNumber: int = Field(ge=1)
    instrumentId: str
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    noteCount: int = Field(default=0, ge=0)
    basis1: Basis1MelodicVector
    basis2: Basis2OrnamentVector
    basis3: Basis3SoundVector
    laplaceShard: LaplaceComplexShard
    bitstringU64: int = Field(ge=0, le=(1 << 64) - 1)
    mortonU24: int = Field(ge=0, le=(1 << 24) - 1)
    relRegisterNorm: float = Field(default=0.5, ge=0.0, le=1.0)

    def planarVector48(self) -> np.ndarray:
        return np.concatenate(
            [self.basis1.toArray(), self.basis2.toArray(), self.basis3.toArray()]
        ).astype(np.float32)
