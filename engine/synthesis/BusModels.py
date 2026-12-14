from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import Field
from engine.Schema import CamelModel

BUS_NOTE_FEAT_DIM = 6
BUS_NOTE_FEAT_NAMES: tuple[str, ...] = (
    "cqt_surplus_db",
    "cqt_deficit_db",
    "polar_coherence",
    "harmonic_comb",
    "d_res_i2",
    "bus_state_ratio",
)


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
    codecBandwidthHz: float = Field(default=22050.0, ge=2000.0, le=24000.0)
    maxHandSpanSemitones: int = Field(default=16, ge=12, le=24)
    extrapolatedPitches: tuple[int, ...] = ()


class RobGateVerdict(CamelModel):
    """Deterministic per-bar 4-Gate Frozen-Nuisance ROB commit/reject verdict."""

    committed: bool
    g1GlobalPass: bool
    g2NarrowbandPass: bool
    g3PlayabilityPass: bool
    g4CarryInPass: bool
    jRobBase: float
    jRobSpec: float
    deltaJRob: float
    rCqtFrozenBase: float
    rCqtFrozenSpec: float
    nextBarRegression: float = 0.0
    rejectReason: str = ""


class DualClockBusConfig(CamelModel):
    """Pure stateless configuration for the Dual-Clock Von Neumann Single-Bus."""

    # Krasnoselskii-Mann `I/2` half-step damping factor (0.5 = exact I/2)
    dampingLambda: float = Field(default=0.5, gt=0.0, le=1.0)
    # Non-expansive operator step factor (1.90 gives eigenvalues in [-0.90, 1] for lam=1,
    # and strictly positive contractive [0.05, 1] under lam=0.5 `I/2` damping!)
    operatorStepGamma: float = Field(default=1.90, gt=0.1, le=1.98)
    maxInnerIters: int = Field(default=8, ge=1, le=32)
    hysteresisEps: float = Field(default=0.0020, ge=1e-6, le=0.1)
    maxStateScale: float = Field(default=2.8, ge=1.0, le=8.0)

    # Clean-bar freeze & dirty-bar refinement thresholds
    dirtyBarThreshold: float = Field(default=0.28, ge=0.05, le=0.95)
    enableDiscreteRefinement: bool = True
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
    stopReason: str = "clean_freeze"
    alphaDry: float = Field(default=1.0, ge=0.0)
    betaHall: float = Field(default=0.0, ge=0.0)
    betaCarry: float = Field(default=0.0, ge=0.0)
    eqTiltDb: float = 0.0
    elapsedMs: float = Field(default=0.0, ge=0.0)
    notesPruned: int = Field(default=0, ge=0)
    notesSwapped: int = Field(default=0, ge=0)
    notesAdded: int = Field(default=0, ge=0)
    outerChecked: bool = False
    outerMs4ResidualBefore: float | None = None
    outerMs4ResidualAfter: float | None = None
    outerRolledBack: bool = False


class DualClockBusReport(CamelModel):
    """Aggregate report returned by `run_dual_clock_bus`."""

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
    stopReason: str
    stateSignFlips: int
    vHatUnweighted: np.ndarray
    vSurrDryTail: np.ndarray
    carryOut: np.ndarray
    fac: _BarAcousticFactors | None = None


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
