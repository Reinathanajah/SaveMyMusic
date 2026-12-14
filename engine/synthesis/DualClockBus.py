"""
WP3: Dual-Clock Von Neumann Single-Bus (`I/2` Krasnoselskii-Mann Damped Exchange +
Acoustic Forward Transfer Operator H_{hall,EQ,codec}).

Public facade re-exporting modular components:
  - `bus_models`: configuration, bar trace, report, and internal factor/result containers
  - `bus_physics`: causal hall operator, EQ curve, NNLS/Gram solvers, template interpolation
  - `bus_inner_solver`: Gram-domain Krasnoselskii-Mann `I/2` inner bus per bar
  - `bus_discrete_refiner`: polar+transient-gated discrete swap/prune/add on dirty bars
  - `bus_outer_loop`: real `MuseScore4.exe -j` outer checkpoint calibration & rollback guard
  - `bus_feature_extract`: zero-NaN `[N, 6]` per-note acoustic bus feature & target extractors
"""
from __future__ import annotations

from engine.synthesis.BusDiscreteRefiner import (  # noqa: F401
    _computePitchHarmonicComb,
    _refineDirtyBarDiscrete,
)
from engine.synthesis.BusFeatureExtract import (  # noqa: F401
    computeBusSelfSupervisedTargets,
    extractBusNoteFeatures,
)
from engine.synthesis.BusInnerSolver import (  # noqa: F401
    _solveFromFactors,
    _solveInnerKrasnoselskiiMann,
    captureFrozenBarNuisance,
    runInnerFastBusBar,
)
from engine.synthesis.BusModels import (  # noqa: F401
    BUS_NOTE_FEAT_DIM,
    BUS_NOTE_FEAT_NAMES,
    BusBarTrace,
    DualClockBusConfig,
    DualClockBusReport,
    FrozenBarNuisanceState,
    RobConfig,
    RobGateVerdict,
    RobLoopResult,
    _BarAcousticFactors,
    _InnerSolveResult,
)
from engine.synthesis.BusOuterLoop import (  # noqa: F401
    _evaluateMs4CqtWithHallOperator,
    _fitSurrogateCalibrationCurve,
    _renderBarsMusescoreCqt,
    runDualClockBus,
)
from engine.synthesis.BusPhysics import (  # noqa: F401
    _buildBarFactors,
    _buildCarryoverMatrix,
    _causalExpFilter1d,
    _causalExpFilterMatrix,
    _evaluateBarState,
    _fitBarEqTiltDb,
    _hallDecayPerBin,
    _interpolateCalibratedTemplate,
    _makeEqGainCurve,
    _materializeSpecOutputs,
    _midiToCqtBin,
    _sliceBarFactors,
    _solveGramNnls3x3,
    _solveSmallNnls,
    evaluateFrozenNuisanceResidual,
)
from engine.synthesis.BusRobGate import (  # noqa: F401
    computeJRob,
    computeMicroFluxResidual,
    evaluateRob4Gate,
    hashBarNotes,
    runCycleSafeRobBar,
)
