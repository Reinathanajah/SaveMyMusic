from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import Field, field_validator, model_validator
from engine.Schema import CamelModel

if TYPE_CHECKING:
    from engine.coupled.StateTensor import FrozenBarNuisance
    from engine.Schema import InstrumentationPreset

BUS_NOTE_FEAT_DIM = 6
BUS_NOTE_FEAT_NAMES: tuple[str, ...] = (
    "cqt_surplus_db",
    "cqt_deficit_db",
    "polar_coherence",
    "harmonic_comb",
    "d_res_i2",
    "bus_state_ratio",
)

BusStopReason = Literal[
    "clean_freeze",
    "empty_bar_carryover",
    "zero_curvature",
    "monotonic_floor",
    "hysteresis_converged",
    "fixed_point_reached",
    "max_iters",
]

# Aligned with `CodecProfile._CODEC_CURVE_PARAMS["youtube_opus128"][0]` so G2 guard
# protects high piano treble (`<= 4186.01 Hz`) under default lossy recordings.
DEFAULT_ROB_CODEC_BANDWIDTH_HZ: float = 2600.0
_MIN_ROB_BANDWIDTH_HZ: float = 1500.0
_MAX_ROB_BANDWIDTH_HZ: float = 24000.0


_AUX_INSTRUMENT_PITCH_BOUNDS: tuple[tuple[str, tuple[int, int]], ...] = (
    ("contrabassoon", (22, 58)), ("english_horn", (52, 81)), ("cor_anglais", (52, 81)),
    ("bass_clarinet", (38, 84)), ("double_bass", (28, 67)), ("piccolo", (74, 108)),
)

_ROB_CODEC_BANDWIDTH_HZ: dict[str, float] = {
    "youtube_opus128": 2600.0, "youtube_aac128": 2450.0, "social_lossy_mix": 2350.0,
    "repost_mp3_128": 2150.0, "tiktok_aac96": 1900.0,
}


def resolveInstrumentPitchBounds(
    instId: str,
    preset: InstrumentationPreset | None = None,
    rejectUnknownWithPreset: bool = False,
) -> tuple[int, int]:
    """Return canonical MIDI `[lo, hi]` bounds for `instId` from `preset` or InstrumentTaxonomy SSOT."""
    if preset is not None:
        for inst in preset.instruments:
            if inst.id == instId:
                return int(inst.midiMin), int(inst.midiMax)
        if rejectUnknownWithPreset:
            return (1, 0)
    low = instId.lower()
    for tok, bounds in _AUX_INSTRUMENT_PITCH_BOUNDS:
        if tok in low:
            return bounds
    from engine.dna.InstrumentTaxonomy import CANONICAL_INSTRUMENTS

    for spec in sorted(CANONICAL_INSTRUMENTS, key=lambda s: len(s.canonicalName), reverse=True):
        if spec.canonicalName in low:
            return (int(spec.midiMin), int(spec.midiMax))
    return (21, 108)


def resolveRobCodecBandwidthHz(codecProfile: str = "youtube_opus128", sampleRate: int = 44100) -> float:
    """Resolve G2 `codecBandwidthHz` for lossy profiles clamped to Nyquist."""
    if isinstance(sampleRate, bool) or not isinstance(sampleRate, (int, np.integer)) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be a positive int, got {sampleRate!r}")
    nyquistHz = 0.5 * float(int(sampleRate))
    if codecProfile == "none":
        bw = min(_MAX_ROB_BANDWIDTH_HZ, nyquistHz)
    elif codecProfile in _ROB_CODEC_BANDWIDTH_HZ:
        bw = min(nyquistHz, _ROB_CODEC_BANDWIDTH_HZ[codecProfile])
    else:
        from engine.ingress.CodecProfile import _CODEC_CURVE_PARAMS

        params = _CODEC_CURVE_PARAMS.get(codecProfile)
        if params is None:
            raise ValueError(f"Unknown codecProfile: {codecProfile!r}")
        bw = min(nyquistHz, float(params[0]))
    if bw < _MIN_ROB_BANDWIDTH_HZ:
        raise ValueError(
            f"Resolved codecBandwidthHz={bw:.1f} Hz is below minimum {_MIN_ROB_BANDWIDTH_HZ:.1f} Hz"
        )
    return float(bw)


class RobConfig(CamelModel):
    """Configuration for the 4-Gate Frozen-Nuisance ROB (anchored to un-gated `S_0`, `diag_0`, `R_max <= 3`)."""

    lambdaFlux: float = Field(default=0.18, ge=0.0, le=2.0)
    lambdaMdl: float = Field(default=0.015, ge=0.0, le=0.5)
    lambdaCrf: float = Field(default=0.025, ge=0.0, le=0.5)
    epsRob: float = Field(default=0.002, ge=0.0, le=0.1)
    tauFluxDb: float = Field(default=3.0, ge=0.0, le=30.0)
    tauS0Floor: float = Field(default=4.0, ge=0.0, le=20.0)
    maxRounds: int = Field(default=3, ge=1, le=3)
    minFragmentGapSec: float = Field(default=0.035, ge=0.005, le=0.2)
    carryRt60Min: float = Field(default=0.8, ge=0.1, le=4.0)
    codecBandwidthHz: float = Field(
        default=DEFAULT_ROB_CODEC_BANDWIDTH_HZ,
        ge=_MIN_ROB_BANDWIDTH_HZ,
        le=_MAX_ROB_BANDWIDTH_HZ,
    )
    maxHandSpanSemitones: int = Field(default=16, ge=12, le=24)
    extrapolatedPitches: tuple[int, ...] = ()

    @field_validator("extrapolatedPitches", mode="before")
    @classmethod
    def _validateExtrapolatedPitches(cls, value: Any) -> tuple[int, ...]:
        if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
            raise ValueError(f"extrapolatedPitches must be an iterable of MIDI ints, got {value!r}")
        out: list[int] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                raise ValueError(f"extrapolatedPitches entries must be ints in [0, 127], got {item!r}")
            pitchInt = int(item)
            if pitchInt < 0 or pitchInt > 127:
                raise ValueError(f"extrapolatedPitches entry out of MIDI range [0, 127]: {pitchInt}")
            out.append(pitchInt)
        return tuple(out)

    @classmethod
    def forCodecProfile(
        cls,
        codecProfile: str = "youtube_opus128",
        sampleRate: int = 44100,
        **overrides: Any,
    ) -> RobConfig:
        """Build a `RobConfig` with `codecBandwidthHz` aligned to `CodecProfile` and Nyquist."""
        overrides.setdefault("codecBandwidthHz", resolveRobCodecBandwidthHz(codecProfile, sampleRate))
        return cls(**overrides)


class RobGateVerdict(CamelModel):
    """Deterministic per-bar 4-Gate Frozen-Nuisance ROB commit/reject verdict."""

    committed: bool
    g1GlobalPass: bool
    g2NarrowbandPass: bool
    g3PlayabilityPass: bool
    g4CarryInPass: bool
    jRobBase: float
    jRobSpec: float
    deltaJRob: float = Field(alias="delta_j_rob")
    rCqtFrozenBase: float = Field(ge=0.0)
    rCqtFrozenSpec: float = Field(ge=0.0)
    nextBarRegression: float = 0.0
    rejectReason: str = ""

    @model_validator(mode="after")
    def _validateGateConsistency(self) -> RobGateVerdict:
        for fname in (
            "jRobBase",
            "jRobSpec",
            "deltaJRob",
            "rCqtFrozenBase",
            "rCqtFrozenSpec",
            "nextBarRegression",
        ):
            if not math.isfinite(float(getattr(self, fname))):
                raise ValueError(f"RobGateVerdict.{fname} must be finite")
        expectedCommit = bool(
            self.g1GlobalPass and self.g2NarrowbandPass and self.g3PlayabilityPass and self.g4CarryInPass
        )
        if self.committed != expectedCommit:
            raise ValueError(
                f"RobGateVerdict.committed={self.committed} contradicts gate results ({expectedCommit})"
            )
        expectedDelta = float(self.jRobBase) - float(self.jRobSpec)
        if abs(float(self.deltaJRob) - expectedDelta) > 1e-4:
            raise ValueError(
                f"RobGateVerdict.deltaJRob={self.deltaJRob} mismatches jRobBase-jRobSpec={expectedDelta:.6f}"
            )
        return self


class DualClockBusConfig(CamelModel):
    """Pure stateless configuration for the Dual-Clock Von Neumann Single-Bus."""

    # Krasnoselskii-Mann `I/2` half-step damping factor (0.5 = exact I/2)
    dampingLambda: float = Field(default=0.5, gt=0.0, le=1.0)
    # Non-expansive operator step factor (1.90 gives eigenvalues in [-0.90, 1] for lam=1,
    # and strictly positive contractive [0.05, 1] under lam=0.5 `I/2` damping!)
    operatorStepGamma: float = Field(default=1.90, gt=0.1, le=1.98)
    maxInnerIters: int = Field(default=8, ge=1, le=32)
    hysteresisEps: float = Field(default=0.0020, ge=1e-6, le=0.1)
    minStateScale: float = Field(default=0.0, ge=0.0, le=8.0)
    maxStateScale: float = Field(default=2.8, ge=1.0, le=8.0)

    # Clean-bar freeze & dirty-bar refinement thresholds (safe default: discrete mutations opt-in)
    dirtyBarThreshold: float = Field(default=0.28, ge=0.05, le=0.95)
    enableDiscreteRefinement: bool = False
    enableEqTilt: bool = True
    maxEqTiltDb: float = Field(default=6.0, ge=0.0, le=12.0)

    # Discrete refinement physical gates (dirty bars ONLY)
    pruneStateRatioMax: float = Field(default=0.22, ge=0.0, le=0.6)
    pruneNominalDropMin: float = Field(default=0.012, ge=0.0, le=0.2)
    swapStateRatioMax: float = Field(default=0.48, ge=0.05, le=0.95)
    swapPolarCohMin: float = Field(default=0.45, ge=0.0, le=1.0)
    swapBusDropMin: float = Field(default=0.008, ge=0.0, le=0.2)
    swapNominalDropMin: float = Field(default=0.008, ge=0.0, le=0.2)

    # Anti-reverb missing-note recovery gates (strictly rejects RT60=2.0s diffuse tails!)
    addPolarCohMin: float = Field(default=0.60, ge=0.2, le=1.0)
    addFluxMin: float = Field(default=0.22, ge=0.05, le=1.0)
    addFluxPeakRatioMin: float = Field(default=1.65, ge=1.05, le=5.0)
    addBusDropMin: float = Field(default=0.020, ge=0.002, le=0.25)
    addNominalDropMin: float = Field(default=0.015, ge=0.002, le=0.25)
    maxAddsPerBar: int = Field(default=4, ge=0, le=12)

    # Outer Checkpoint Bus (Real MuseScore4.exe -j dry WAV on top-K dirty bars)
    enableOuterMs4: bool = False
    maxOuterRounds: int = Field(default=2, ge=1, le=2)
    topKDirtyBars: int = Field(default=4, ge=1, le=12)
    outerRollbackTol: float = Field(default=0.002, ge=0.0, le=0.05)

    # 4-Gate Frozen-Nuisance ROB guard on speculative discrete bar mutations
    enableFrozenRob: bool = False
    robConfig: RobConfig = Field(default_factory=RobConfig)

    @model_validator(mode="after")
    def _validateCrossFieldBounds(self) -> DualClockBusConfig:
        kmProduct = float(self.dampingLambda) * float(self.operatorStepGamma)
        if kmProduct >= 1.0:
            raise ValueError(
                f"Unstable Krasnoselskii-Mann parameters: dampingLambda * operatorStepGamma = "
                f"{kmProduct:.4f} >= 1.0 (requires < 1.0 for contractive positive spectrum)"
            )
        if float(self.minStateScale) > float(self.maxStateScale):
            raise ValueError(
                f"minStateScale ({self.minStateScale}) must be <= maxStateScale ({self.maxStateScale})"
            )
        if float(self.pruneStateRatioMax) >= float(self.swapStateRatioMax):
            raise ValueError(
                f"pruneStateRatioMax ({self.pruneStateRatioMax}) must be < "
                f"swapStateRatioMax ({self.swapStateRatioMax})"
            )
        return self


class BusBarTrace(CamelModel):
    """Per-bar diagnostic trace of Inner Fast Bus + Outer Checkpoint Bus execution."""

    measureNumber: int = Field(ge=1)
    startSec: float = Field(ge=0.0)
    endSec: float = Field(gt=0.0)
    noteCountBefore: int = Field(default=0, ge=0)
    noteCountAfter: int = Field(default=0, ge=0)
    dirty: bool = False
    frozen: bool = True
    nominalResidualBefore: float = Field(default=0.0, ge=0.0)
    nominalResidualAfter: float = Field(default=0.0, ge=0.0)
    initialResidual: float = Field(default=0.0, ge=0.0)
    finalResidual: float = Field(default=0.0, ge=0.0)
    residualHistory: list[float] = Field(default_factory=list)
    stateSignFlips: int = Field(default=0, ge=0)
    itersExecuted: int = Field(default=0, ge=0)
    stopReason: BusStopReason = "clean_freeze"
    alphaDry: float = Field(default=1.0, ge=0.0)
    betaHall: float = Field(default=0.0, ge=0.0)
    betaCarry: float = Field(default=0.0, ge=0.0)
    eqTiltDb: float = 0.0
    elapsedMs: float = Field(default=0.0, ge=0.0)
    notesPruned: int = Field(default=0, ge=0)
    notesSwapped: int = Field(default=0, ge=0)
    notesAdded: int = Field(default=0, ge=0)
    outerChecked: bool = False
    outerMs4ResidualBefore: float | None = Field(default=None, ge=0.0)
    outerMs4ResidualAfter: float | None = Field(default=None, ge=0.0)
    outerRolledBack: bool = False

    @model_validator(mode="after")
    def _validateBarTrace(self) -> BusBarTrace:
        if float(self.endSec) <= float(self.startSec):
            raise ValueError(f"BusBarTrace.endSec ({self.endSec}) must be > startSec ({self.startSec})")
        if self.dirty and self.frozen:
            raise ValueError("BusBarTrace cannot be both dirty=True and frozen=True")
        if self.outerRolledBack and not self.outerChecked:
            raise ValueError("BusBarTrace.outerRolledBack=True requires outerChecked=True")
        for val in self.residualHistory:
            if not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"BusBarTrace.residualHistory must contain finite values >= 0, got {val!r}")
        return self


class DualClockBusReport(CamelModel):
    """Aggregate report returned by `runDualClockBus`."""

    totalBars: int = Field(default=0, ge=0)
    dirtyBarsProcessed: int = Field(default=0, ge=0)
    cleanBarsFrozen: int = Field(default=0, ge=0)
    meanInnerMsPerBar: float = Field(default=0.0, ge=0.0)
    maxInnerMsPerBar: float = Field(default=0.0, ge=0.0)
    meanResidualBefore: float = Field(default=0.0, ge=0.0)
    meanResidualAfter: float = Field(default=0.0, ge=0.0)
    meanNominalBefore: float = Field(default=0.0, ge=0.0)
    meanNominalAfter: float = Field(default=0.0, ge=0.0)
    monotonicBarsRatio: float = Field(default=1.0, ge=0.0, le=1.0)
    totalStateSignFlips: int = Field(default=0, ge=0)
    outerRoundsExecuted: int = Field(default=0, ge=0)
    outerBarsChecked: int = Field(default=0, ge=0)
    outerBarsRolledBack: int = Field(default=0, ge=0)
    surrogateGapBefore: float | None = None
    surrogateGapAfter: float | None = None
    totalPruned: int = Field(default=0, ge=0)
    totalSwapped: int = Field(default=0, ge=0)
    totalAdded: int = Field(default=0, ge=0)
    barTraces: list[BusBarTrace] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validateReportCounts(self) -> DualClockBusReport:
        if self.dirtyBarsProcessed + self.cleanBarsFrozen > self.totalBars:
            raise ValueError(
                f"dirtyBarsProcessed ({self.dirtyBarsProcessed}) + cleanBarsFrozen "
                f"({self.cleanBarsFrozen}) cannot exceed totalBars ({self.totalBars})"
            )
        if self.outerBarsChecked > self.totalBars or self.outerBarsRolledBack > self.outerBarsChecked:
            raise ValueError(
                f"Invalid outer bar counts: rolledBack={self.outerBarsRolledBack}, "
                f"checked={self.outerBarsChecked}, totalBars={self.totalBars}"
            )
        if self.barTraces and len(self.barTraces) != self.totalBars:
            raise ValueError(f"len(barTraces)={len(self.barTraces)} must match totalBars={self.totalBars}")
        return self


@dataclass
class _BarAcousticFactors:
    """Factorized rank-1 templates & envelopes for fast BLAS Inner Bus iterations."""

    uDry: np.ndarray        # [F, N_b] weighted (w * G * u_dry)
    uTail: np.ndarray       # [F, N_b] weighted (w * G * u_tail)
    uHall: np.ndarray       # [F, N_b] weighted (w * G * u_hall)
    uDryRaw: np.ndarray    # [F, N_b] unweighted u_dry (for carryover & outer surrogate)
    uTailRaw: np.ndarray   # [F, N_b] unweighted u_tail
    uHallRaw: np.ndarray   # [F, N_b] unweighted u_hall
    eDry: np.ndarray        # [N_b, T_b] dry sustain envelopes
    eTail: np.ndarray       # [N_b, T_b] instrument release-tail envelopes
    eHall: np.ndarray       # [N_b, T_b] causal hall reverberation envelopes
    sNominal: np.ndarray    # [N_b] score-faithful nominal activation vector
    noteF0: np.ndarray      # [N_b] bar-local start frames
    noteF1: np.ndarray      # [N_b] bar-local end frames
    # Precomputed [N_b, N_b] Hadamard Gram blocks
    gDd: np.ndarray
    gDt: np.ndarray
    gDh: np.ndarray
    gTt: np.ndarray
    gTh: np.ndarray
    gHh: np.ndarray
    # Precomputed [N_b] linear correlations with Y_w = w * V_obs
    cD: np.ndarray
    cT: np.ndarray
    cH: np.ndarray


@dataclass
class _InnerSolveResult:
    sFinal: np.ndarray
    sNominal: np.ndarray
    residualHistory: list[float]
    nominalResidual: float
    finalResidual: float
    alphaDry: float
    betaHall: float
    betaCarry: float
    eqTiltDb: float
    itersExecuted: int
    stopReason: BusStopReason
    stateSignFlips: int
    vHatUnweighted: np.ndarray
    vSurrDryTail: np.ndarray
    carryOut: np.ndarray
    fac: _BarAcousticFactors | None = None


def _validateFinite1d(arr: np.ndarray, name: str) -> np.ndarray:
    """Return a writable finite 1D float64 copy or fail loud."""
    out = np.array(arr, dtype=np.float64, copy=True)
    if out.ndim != 1:
        raise ValueError(f"FrozenBarNuisanceState.{name} must be 1D, got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"FrozenBarNuisanceState.{name} contains non-finite values (NaN or Inf)")
    return out


def _validateFiniteScalar(val: float, name: str) -> float:
    """Return finite float scalar (rejecting booleans and NaN/Inf)."""
    if isinstance(val, bool) or not math.isfinite(float(val)):
        raise ValueError(f"FrozenBarNuisanceState.{name} must be a finite float, got {val!r}")
    return float(val)


def _validateNonNegativeScalar(val: float, name: str) -> float:
    out = _validateFiniteScalar(val, name)
    if out < 0.0:
        raise ValueError(f"FrozenBarNuisanceState.{name} must be >= 0.0, got {out!r}")
    return out


def _validatePositive1d(arr: np.ndarray, name: str) -> np.ndarray:
    out = _validateFinite1d(arr, name)
    if not np.all(out > 0.0):
        raise ValueError(f"FrozenBarNuisanceState.{name} must be strictly positive (> 0.0)")
    return out


@dataclass
class FrozenBarNuisanceState:
    """Pass-1 frozen acoustic nuisance scalars & `diag_0` per bar (never re-fit by speculative ROB trials)."""

    measureNumber: int
    startSec: float
    endSec: float
    alphaDry: float
    betaHall: float
    betaCarry: float
    eqTiltDb: float
    gainCurve: np.ndarray  # [F] float64
    carryIn: np.ndarray  # [F] float64
    carryOut: np.ndarray  # [F] float64
    diag0: np.ndarray  # [F] or [N_0] frozen Pass-1 energy scale / Jacobi diagonal
    baselineResidual: float
    baselineJRob: float = 0.0

    def toStateTensorNuisance(self) -> FrozenBarNuisance:
        """Convert to immutable `StateTensor.FrozenBarNuisance` with full scalar/shape validation."""
        from engine.coupled.StateTensor import FrozenBarNuisance

        if isinstance(self.measureNumber, bool) or int(self.measureNumber) < 1:
            raise ValueError(f"measureNumber must be >= 1, got {self.measureNumber!r}")
        startSec = _validateFiniteScalar(self.startSec, "startSec")
        endSec = _validateFiniteScalar(self.endSec, "endSec")
        if startSec < 0.0 or endSec <= startSec:
            raise ValueError(f"Invalid bar span: startSec={startSec}, endSec={endSec}")
        alphaDry = _validateNonNegativeScalar(self.alphaDry, "alphaDry")
        betaHall = _validateNonNegativeScalar(self.betaHall, "betaHall")
        betaCarry = _validateNonNegativeScalar(self.betaCarry, "betaCarry")
        eqTiltDb = _validateFiniteScalar(self.eqTiltDb, "eqTiltDb")
        baselineResidual = _validateNonNegativeScalar(self.baselineResidual, "baselineResidual")
        _validateFiniteScalar(self.baselineJRob, "baselineJRob")

        carryIn = _validateFinite1d(self.carryIn, "carryIn")
        carryOut = _validateFinite1d(self.carryOut, "carryOut")
        gainCurve = _validatePositive1d(self.gainCurve, "gainCurve")
        diag0 = _validatePositive1d(self.diag0, "diag0")
        if carryIn.shape != carryOut.shape or gainCurve.shape != carryIn.shape:
            raise ValueError(
                f"Mismatched 1D spectral vector shapes: carryIn={carryIn.shape}, "
                f"carryOut={carryOut.shape}, gainCurve={gainCurve.shape}"
            )
        return FrozenBarNuisance(
            measureNumber=int(self.measureNumber),
            startSec=startSec,
            endSec=endSec,
            alphaDry=alphaDry,
            betaHall=betaHall,
            betaCarry=betaCarry,
            eqTiltDb=eqTiltDb,
            baselineResidual=baselineResidual,
            carryIn=carryIn,
            carryOut=carryOut,
            diag0=diag0,
        )

    @classmethod
    def fromStateTensorNuisance(
        cls,
        nuisance: FrozenBarNuisance,
        *,
        gainCurve: np.ndarray | None = None,
        baselineJRob: float = 0.0,
    ) -> FrozenBarNuisanceState:
        """Construct a validated mutable `FrozenBarNuisanceState` from `StateTensor.FrozenBarNuisance`."""
        from engine.coupled.StateTensor import FrozenBarNuisance

        if not isinstance(nuisance, FrozenBarNuisance):
            raise TypeError(f"Expected StateTensor.FrozenBarNuisance, got {type(nuisance).__name__}")
        jRob = _validateFiniteScalar(baselineJRob, "baselineJRob")
        alphaDry = _validateNonNegativeScalar(nuisance.alphaDry, "alphaDry")
        betaHall = _validateNonNegativeScalar(nuisance.betaHall, "betaHall")
        betaCarry = _validateNonNegativeScalar(nuisance.betaCarry, "betaCarry")
        eqTiltDb = _validateFiniteScalar(nuisance.eqTiltDb, "eqTiltDb")
        baselineResidual = _validateNonNegativeScalar(nuisance.baselineResidual, "baselineResidual")
        carryIn = _validateFinite1d(nuisance.carryIn, "carryIn")
        carryOut = _validateFinite1d(nuisance.carryOut, "carryOut")
        if carryIn.shape != carryOut.shape:
            raise ValueError(f"Mismatched carry shapes: carryIn={carryIn.shape}, carryOut={carryOut.shape}")
        if gainCurve is None:
            gainArr = (
                np.power(10.0, (eqTiltDb / 20.0) * np.linspace(-0.5, 0.5, carryIn.size, dtype=np.float64))
                if abs(eqTiltDb) >= 1e-4 and carryIn.size > 0
                else np.ones(carryIn.shape, dtype=np.float64)
            )
        else:
            gainArr = _validatePositive1d(gainCurve, "gainCurve")
            if gainArr.shape != carryIn.shape:
                raise ValueError(
                    f"gainCurve shape {gainArr.shape} must match carryIn shape {carryIn.shape}"
                )
        diagArr = (
            np.ones(carryIn.shape, dtype=np.float64)
            if nuisance.diag0 is None
            else _validatePositive1d(nuisance.diag0, "diag0")
        )
        return cls(
            measureNumber=int(nuisance.measureNumber),
            startSec=float(nuisance.startSec),
            endSec=float(nuisance.endSec),
            alphaDry=alphaDry,
            betaHall=betaHall,
            betaCarry=betaCarry,
            eqTiltDb=eqTiltDb,
            gainCurve=gainArr,
            carryIn=carryIn,
            carryOut=carryOut,
            diag0=diagArr,
            baselineResidual=baselineResidual,
            baselineJRob=jRob,
        )


@dataclass
class RobLoopResult:
    """Output of cycle-safe discrete ROB refinement (`seenHashes` + `bestCandidate` + `R_max <= 3`)."""

    committedNotes: list[Any]
    bestCandidateNotes: list[Any]
    verdict: RobGateVerdict
    roundsExecuted: int
    cycleDetected: bool
    seenHashes: tuple[str, ...]
    carryOut: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
