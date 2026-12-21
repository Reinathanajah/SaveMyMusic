from __future__ import annotations

import math

import numpy as np
from pydantic import Field, field_validator, model_validator

from engine.Schema import FrozenCamelModel

DIM_BASIS1: int = 20
DIM_BASIS2: int = 12
DIM_BASIS3: int = 16
DIM_PLANAR: int = DIM_BASIS1 + DIM_BASIS2 + DIM_BASIS3  # 48
DIM_LAPLACE: int = 8
DIM_LAPLACE_SCALARS: int = DIM_LAPLACE * 3 + 3  # 27
_SIMPLEX_TOL: float = 1e-4

_BAD_ID_CHARS: frozenset[str] = frozenset({"|", "\t", "\n", "\r"})


def _validateFiniteVec(
    vals: tuple[float, ...] | list[float],
    expectedLen: int,
    name: str,
    minVal: float | None = None,
    maxVal: float | None = None,
) -> tuple[float, ...]:
    if len(vals) != expectedLen:
        raise ValueError(f"{name} must have length {expectedLen}, got {len(vals)}")
    out: list[float] = []
    for idx, raw in enumerate(vals):
        v = float(raw)
        if not math.isfinite(v):
            raise ValueError(f"{name}[{idx}] must be finite, got {raw}")
        if minVal is not None and v < minVal:
            raise ValueError(f"{name}[{idx}]={v} < {minVal}")
        if maxVal is not None and v > maxVal:
            raise ValueError(f"{name}[{idx}]={v} > {maxVal}")
        out.append(v)
    return tuple(out)


def _validateCleanId(value: str, fieldName: str) -> str:
    if not value or not value.strip():
        raise ValueError(f"{fieldName} must be non-empty")
    if any(ch in _BAD_ID_CHARS for ch in value):
        raise ValueError(f"{fieldName} contains forbidden delimiter character: {value!r}")
    return value


class Basis1MelodicVector(FrozenCamelModel):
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
    intervalHist6: tuple[float, ...] = Field(default=(0.0,) * 6, min_length=6, max_length=6)

    @field_validator("intervalHist6")
    @classmethod
    def _checkIntervalHist6(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        res = _validateFiniteVec(v, 6, "intervalHist6", minVal=0.0, maxVal=1.0)
        if sum(res) > 1.0 + _SIMPLEX_TOL:
            raise ValueError(f"intervalHist6 simplex sum ({sum(res):.6f}) exceeds 1.0")
        return res

    @model_validator(mode="after")
    def _validateBasis1Simplex(self) -> Basis1MelodicVector:
        contourSum = self.contourUpRatio + self.contourDownRatio + self.contourRepeatRatio
        if contourSum > 1.0 + _SIMPLEX_TOL:
            raise ValueError(f"Basis1 contour ratios sum ({contourSum:.6f}) exceeds 1.0")
        stepLeapSum = self.stepwiseRatio + self.leapRatio
        if stepLeapSum > 1.0 + _SIMPLEX_TOL:
            raise ValueError(f"Basis1 stepwiseRatio + leapRatio ({stepLeapSum:.6f}) exceeds 1.0")
        return self

    def toArray(self) -> np.ndarray:
        arr = np.array(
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
            dtype=np.float64,
        )
        if arr.shape != (DIM_BASIS1,):
            raise ValueError(f"Basis1MelodicVector shape mismatch: {arr.shape} != ({DIM_BASIS1},)")
        return arr


class Basis2OrnamentVector(FrozenCamelModel):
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
        arr = np.array(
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
            dtype=np.float64,
        )
        if arr.shape != (DIM_BASIS2,):
            raise ValueError(f"Basis2OrnamentVector shape mismatch: {arr.shape} != ({DIM_BASIS2},)")
        return arr


class Basis3SoundVector(FrozenCamelModel):
    """
    Basis 3 (16D): Core internal instrument handling, orchestral family domain, register,
    spectral centroid, de-tail decay, and H1..H8 harmonic overtone fingerprint.
    """

    # One-hot family: [strings, woodwinds, brass, percussion, keyboard]
    familyOnehot5: tuple[float, ...] = Field(default=(1.0, 0.0, 0.0, 0.0, 0.0), min_length=5, max_length=5)
    registerNorm: float = Field(default=0.5, ge=0.0, le=1.0)
    spectralCentroidLogNorm: float = Field(default=0.5, ge=0.0, le=1.0)
    tailDecayNorm: float = Field(default=0.25, ge=0.0, le=1.0)
    harmonicProfile8: tuple[float, ...] = Field(default=(1.0,) + (0.0,) * 7, min_length=8, max_length=8)

    @field_validator("familyOnehot5")
    @classmethod
    def _checkFamilyOnehot5(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        res = _validateFiniteVec(v, 5, "familyOnehot5", minVal=0.0, maxVal=1.0)
        if sum(res) > 1.0 + _SIMPLEX_TOL:
            raise ValueError(f"familyOnehot5 simplex sum ({sum(res):.6f}) exceeds 1.0")
        return res

    @field_validator("harmonicProfile8")
    @classmethod
    def _checkHarmonicProfile8(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        return _validateFiniteVec(v, 8, "harmonicProfile8", minVal=0.0, maxVal=1.0)

    def toArray(self) -> np.ndarray:
        arr = np.array(
            [
                *self.familyOnehot5,
                self.registerNorm,
                self.spectralCentroidLogNorm,
                self.tailDecayNorm,
                *self.harmonicProfile8,
            ],
            dtype=np.float64,
        )
        if arr.shape != (DIM_BASIS3,):
            raise ValueError(f"Basis3SoundVector shape mismatch: {arr.shape} != ({DIM_BASIS3},)")
        return arr


class LaplaceComplexShard(FrozenCamelModel):
    """
    Phase-invariant 3D Laplace s-plane acoustic shard (s = sigma + j*d_omega) across K=8
    harmonic bands:
      - magnitudes A_k: normalized harmonic energy [0, 1]
      - damping_sigmas sigma_k <= 0 (1/s): exponential post-peak decay rate (steep negative for
        staccato/percussive, near-zero for sustained legato)
      - freq_mod_domega d_omega_k >= 0: local sub-semitone vibrato/rubato spectral spread
      - onset_sharpness >= 0: normalized attack transient rise rate
    """

    magnitudes: tuple[float, ...] = Field(default=(0.0,) * DIM_LAPLACE, min_length=DIM_LAPLACE, max_length=DIM_LAPLACE)
    dampingSigmas: tuple[float, ...] = Field(default=(0.0,) * DIM_LAPLACE, min_length=DIM_LAPLACE, max_length=DIM_LAPLACE)
    freqModDomega: tuple[float, ...] = Field(default=(0.0,) * DIM_LAPLACE, min_length=DIM_LAPLACE, max_length=DIM_LAPLACE)
    onsetSharpness: float = Field(default=0.0, ge=0.0, le=1.0)
    meanDampingSigma: float = Field(default=0.0, le=0.0)
    meanVibratoCents: float = Field(default=0.0, ge=0.0)

    @field_validator("magnitudes")
    @classmethod
    def _checkMagnitudes(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        return _validateFiniteVec(v, DIM_LAPLACE, "magnitudes", minVal=0.0, maxVal=1.0)

    @field_validator("dampingSigmas")
    @classmethod
    def _checkDampingSigmas(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        return _validateFiniteVec(v, DIM_LAPLACE, "dampingSigmas", maxVal=0.0)

    @field_validator("freqModDomega")
    @classmethod
    def _checkFreqModDomega(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        return _validateFiniteVec(v, DIM_LAPLACE, "freqModDomega", minVal=0.0)

    @model_validator(mode="after")
    def _validateMeanSigmaConsistency(self) -> LaplaceComplexShard:
        minSig = min(self.dampingSigmas)
        maxSig = max(self.dampingSigmas)
        if self.meanDampingSigma < minSig - 1e-3:
            raise ValueError(
                f"meanDampingSigma ({self.meanDampingSigma}) < min(dampingSigmas) ({minSig})"
            )
        if (
            "meanDampingSigma" in self.model_fields_set
            and sum(self.magnitudes) > 1e-6
            and self.meanDampingSigma > maxSig + 1e-3
        ):
            raise ValueError(
                f"meanDampingSigma ({self.meanDampingSigma}) > max(dampingSigmas) ({maxSig})"
            )
        return self

    def _extractBoundedCoords(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        amps = np.asarray(self.magnitudes, dtype=np.float64)
        sigmas = np.asarray(self.dampingSigmas, dtype=np.float64)
        domega = np.asarray(self.freqModDomega, dtype=np.float64)
        if amps.shape != (DIM_LAPLACE,) or sigmas.shape != (DIM_LAPLACE,) or domega.shape != (DIM_LAPLACE,):
            raise ValueError(f"LaplaceComplexShard vectors must each have length {DIM_LAPLACE}")
        if not (np.all(np.isfinite(amps)) and np.all(np.isfinite(sigmas)) and np.all(np.isfinite(domega))):
            raise ValueError("LaplaceComplexShard contains non-finite values")
        absSigma = np.abs(np.minimum(sigmas, 0.0))
        uSigma = absSigma / (12.0 + absSigma)
        posOmega = np.maximum(domega, 0.0)
        uOmega = posOmega / (0.5 + posOmega)
        return amps, uSigma, uOmega

    def toRealTensor3d(self) -> np.ndarray:
        """Return lossless, strictly injective 3-channel coordinates (A_k, u_sigma, u_omega) in R^(8x3)."""
        amps, uSigma, uOmega = self._extractBoundedCoords()
        return np.column_stack([amps, uSigma, uOmega]).astype(np.float64, copy=False)

    def toComplexArray(self) -> np.ndarray:
        """
        Project (A_k, sigma_k, d_omega_k) onto non-saturating complex coordinates in C^8:
          u_sigma = |sigma_k| / (12 + |sigma_k|) in [0, 1)   (no saturation on [-18, -12])
          u_omega = d_omega_k / (0.5 + d_omega_k) in [0, 1)  (well-scaled for concert vibrato)
          z_k = A_k * exp(-0.35 * u_sigma + j * (pi/2 * u_omega - pi/3 * u_sigma))
        Injective on (A_k, sigma_k) at fixed d_omega_k with bounded staccato norm ratio <= e^0.35 (1.42x).
        Because R^3 -> C is a 3D-to-2D projection, cross-channel (A_k, sigma_k, d_omega_k) fibers are
        disambiguated downstream via `sigmaDist` (`meanDampingSigma`) in `complexShardDistance`, or
        losslessly via `toRealTensor3d()` in R^(8x3). Fails loud on non-finite entries.
        """
        amps, uSigma, uOmega = self._extractBoundedCoords()
        logMod = -0.35 * uSigma
        phase = (0.5 * np.pi) * uOmega - (np.pi / 3.0) * uSigma
        return amps * np.exp(logMod + 1j * phase)


class BarFootprintNode(FrozenCamelModel):
    """
    Packed 3-basis planar bar-instrument footprint node paired with its Laplace complex
    acoustic shard and locality-preserving integer keys (64-bit partitioned SimHash +
    24-bit interleaved Morton Z-order key for vEB integer universe indexing).
    """

    pieceId: str = Field(default="target", min_length=1)
    styleLabel: str = Field(default="unknown", min_length=1)
    measureNumber: int = Field(ge=1)
    instrumentId: str = Field(min_length=1)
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

    @field_validator("pieceId", "styleLabel", "instrumentId")
    @classmethod
    def _checkIds(cls, v: str, info) -> str:
        return _validateCleanId(v, str(info.field_name))

    @model_validator(mode="after")
    def _validateNodeInvariants(self) -> BarFootprintNode:
        if self.endSec <= self.startSec:
            raise ValueError(f"endSec ({self.endSec}) must be > startSec ({self.startSec})")
        if self.noteCount == 0:
            onsetMetrics = (
                self.basis1.noteDensity,
                self.basis1.pitchSpanNorm,
                self.basis1.contourUpRatio,
                self.basis1.contourDownRatio,
                self.basis1.contourRepeatRatio,
                self.basis1.stepwiseRatio,
                self.basis1.leapRatio,
                self.basis1.chromaticRatio,
                self.basis1.harmonicTension,
                self.basis1.syncopationRatio,
                self.basis1.tripletRatio,
                self.basis1.polyphonyRatio,
                self.basis1.pitchClassEntropy,
                sum(self.basis1.intervalHist6),
            )
            if any(r > 0.0 for r in onsetMetrics):
                raise ValueError("noteCount == 0 contradicts non-zero Basis1 onset metrics")
            if self.basis2.durationDutyCycle == 0.0:
                silentBasis2 = (
                    self.basis2.dynamicVariance,
                    self.basis2.staccatoRatio,
                    self.basis2.legatoRatio,
                    self.basis2.tenutoRatio,
                    self.basis2.accentRatio,
                    self.basis2.appoggiaturaRatio,
                )
                if any(r > 0.0 for r in silentBasis2):
                    raise ValueError("noteCount == 0 and durationDutyCycle == 0.0 contradicts active Basis2 metrics")
        return self

    def planarVector48(self) -> np.ndarray:
        vec = np.concatenate(
            [self.basis1.toArray(), self.basis2.toArray(), self.basis3.toArray()]
        )
        if vec.shape != (DIM_PLANAR,):
            raise ValueError(f"planarVector48 shape mismatch: {vec.shape} != ({DIM_PLANAR},)")
        return vec
