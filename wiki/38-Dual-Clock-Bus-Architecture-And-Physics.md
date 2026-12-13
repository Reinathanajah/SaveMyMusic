# 38. Dual-Clock Von Neumann Bus: Architecture & Physics

> Fast/slow coupled convergence loop (`DualClockBus.py`, `BusModels.py`) and causal hall transfer operator (`BusPhysics.py`).

## Dual-Clock Architecture

Directly wrapping every single gradient step inside a full `MuseScore4.exe` audio render would take hours on CPU. `engine/synthesis/DualClockBus.py` separates optimization into **two coupled clocks** (a Von Neumann fast-memory / slow-oracle bus):

```mermaid
flowchart TD
  Obs["Observed Audio + HotSpectralDB"] --> Fast["Fast Inner Clock (< 50 ms/bar): BusPhysics + Krasnoselskii-Mann I/2 Solver"]
  Fast --> Disc["Dirty-Bar Discrete Refiner + Missing-Note Recovery"]
  Disc --> Slow["Slow Outer Clock: Batched MuseScore 4 (-j) Ground-Truth Render"]
  Slow --> Guard{"Monotonic Rollback Guard (CQT residual improved?)"}
  Guard -- Yes --> Commit["Commit Updated Bar Notes & Velocities"]
  Guard -- No --> Rollback["Rollback Bar to Best Verified Checkpoint"]
```

## Causal Hall Transfer Operator (`BusPhysics.py`)

Inside the fast inner clock, `BusPhysics.py` synthesizes bar spectrograms directly from `MultiDynamicBasis` templates and convolves them with a **causal exponential concert-hall transfer kernel** parameterized by `(rt60Sec, wetDryRatio, hfDampingRatio)` from `HallReverb.py`. Critically, it propagates **bar-to-bar carry-in reverb tails** (`carryInByBar[m]`) from measure $m-1$ into measure $m$, eliminating false "missing note" hallucinations caused by decaying reverberation tails spilling across barlines (`test_wp3_3_zero_reverb_tail_hallucination`).

## Mathematical Formulations & Causal Concert-Hall Forward Physics

`DualClockBus.py`, `BusModels.py`, and `BusPhysics.py` couple a **fast inner acoustic bus** (`< 50 ms/bar`) to a **slow outer MuseScore 4 oracle**. Inside measure `m`, `BusPhysics.py` models the observed CQT spectrogram `V_m` via **factorized rank-1 dry, tail, and causal hall components** plus **carry-in reverb** `C_{m-1}` from measure `m - 1`:

$$
\hat{V}_m(\mathbf{s}) = \alpha_{\text{dry}} \sum_{j} s_j \, \mathbf{u}_j^{\text{dry}} \mathbf{e}_j^{\text{dry}\top} + \beta_{\text{tail}} \sum_{j} s_j \, \mathbf{u}_j^{\text{tail}} \mathbf{e}_j^{\text{tail}\top} + \beta_{\text{hall}} \sum_{j} s_j \, \mathbf{u}_j^{\text{hall}} \mathbf{e}_j^{\text{hall}\top} + \beta_{\text{carry}} C_{m-1}
$$

- **Zero Hall-Tail Hallucination**: Propagating `carryOut -> carryInByBar[m + 1]` accounts for decaying `RT60 = 2.0 s` reverb across barlines so decaying tails never spawn false ghost notes.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `3` module(s) (`BusModels.py, BusPhysics.py, DualClockBus.py`)
- **Graphify Community Membership**: `Community 8`, `Community 10`, `Community 39`, `Community 58`, `Community 79`
- **Live AST Footprint**: `22` Graphify symbol nodes, `313` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_synthesis_BusInnerSolver_py["BusInnerSolver.py (41)"]
    UP_engine_synthesis_BusDiscreteRefiner_py["BusDiscreteRefiner.py (30)"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (29)"]
    UP_engine_synthesis_BusFeatureExtract_py["BusFeatureExtract.py (13)"]
    UP_engine_synthesis_BusMissingNoteRecovery_py["BusMissingNoteRecovery.py (9)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_BusModels_py["BusModels.py"]
    OW_engine_synthesis_BusPhysics_py["BusPhysics.py"]
    OW_engine_synthesis_DualClockBus_py["DualClockBus.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (8)"]
    DN_engine_Config_py["Config.py (6)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (5)"]
    DN_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (5)"]
    DN_engine_synthesis_BusInnerSolver_py["BusInnerSolver.py (4)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (3)"]
  end
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusInnerSolver_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusDiscreteRefiner_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusFeatureExtract_py --> OW_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusPhysics_py --> OW_engine_synthesis_BusModels_py
  OW_engine_synthesis_DualClockBus_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusMissingNoteRecovery_py --> OW_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusModels_py --> DN_engine_Schema_py
  UP_engine_synthesis_BusInnerSolver_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusDiscreteRefiner_py --> OW_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_DualClockBus_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusMissingNoteRecovery_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusFeatureExtract_py --> OW_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusPhysics_py --> DN_engine_Config_py
  OW_engine_synthesis_BusPhysics_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_synthesis_BusPhysics_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_BusPhysics_py --> DN_engine_Schema_py
  OW_engine_synthesis_DualClockBus_py --> DN_engine_synthesis_BusOuterLoop_py
  OW_engine_synthesis_DualClockBus_py --> DN_engine_synthesis_BusInnerSolver_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusInnerSolver.py` | `41` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `30` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusOuterLoop.py` | `29` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusFeatureExtract.py` | `13` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusMissingNoteRecovery.py` | `9` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `8` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `6` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/DeTailStore.py` | `5` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/synthesis/BusOuterLoop.py` | `5` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusInnerSolver.py` | `4` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/ingress/HallReverb.py` | `3` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/synthesis/BusFeatureExtract.py` | `3` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `2` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_wp3_dual_clock_bus.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/BusModels.py` | `engine.synthesis.BusModels` | `164` | `0` | `C79` | `101` | `2` | `5` | `0` / `0` |
| `engine/synthesis/BusPhysics.py` | `engine.synthesis.BusPhysics` | `484` | `15` | `C10` | `175` | `0` | `0` | `0` / `14` |
| `engine/synthesis/DualClockBus.py` | `engine.synthesis.DualClockBus` | `58` | `0` | `C10` | `37` | `0` | `0` | `0` / `0` |

### `engine/synthesis/BusModels.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `BUS_NOTE_FEAT_DIM` | `L9` | `6` |
| `BUS_NOTE_FEAT_NAMES` | `L10` | `('cqt_surplus_db', 'cqt_deficit_db', 'polar_coherence', 'harmonic_comb', 'd_res_i2', 'bus_state_ratio')` |

#### Classes & Complete Data Contracts

##### `DualClockBusConfig(CamelModel)` (`L20`) — Pure stateless configuration for the Dual-Clock Von Neumann Single-Bus.

| Field | Type | Default |
|---|---|---|
| `dampingLambda` | `float` | `Field(default=0.5, gt=0.0, le=1.0)` |
| `operatorStepGamma` | `float` | `Field(default=1.9, gt=0.1, le=1.98)` |
| `maxInnerIters` | `int` | `Field(default=8, ge=1, le=32)` |
| `hysteresisEps` | `float` | `Field(default=0.002, ge=1e-06, le=0.1)` |
| `maxStateScale` | `float` | `Field(default=2.8, ge=1.0, le=8.0)` |
| `dirtyBarThreshold` | `float` | `Field(default=0.28, ge=0.05, le=0.95)` |
| `enableDiscreteRefinement` | `bool` | `True` |
| `enableEqTilt` | `bool` | `True` |
| `maxEqTiltDb` | `float` | `Field(default=6.0, ge=0.0, le=12.0)` |
| `pruneStateRatioMax` | `float` | `Field(default=0.22, ge=0.0, le=0.6)` |
| `pruneNominalDropMin` | `float` | `Field(default=0.012, ge=0.0, le=0.2)` |
| `swapStateRatioMax` | `float` | `Field(default=0.48, ge=0.05, le=0.95)` |
| `swapPolarCohMin` | `float` | `Field(default=0.45, ge=0.0, le=1.0)` |
| `swapBusDropMin` | `float` | `Field(default=0.008, ge=0.0, le=0.2)` |
| `swapNominalDropMin` | `float` | `Field(default=0.008, ge=0.0, le=0.2)` |
| `addPolarCohMin` | `float` | `Field(default=0.6, ge=0.2, le=1.0)` |
| `addFluxMin` | `float` | `Field(default=0.22, ge=0.05, le=1.0)` |
| `addFluxPeakRatioMin` | `float` | `Field(default=1.65, ge=1.05, le=5.0)` |
| `addBusDropMin` | `float` | `Field(default=0.02, ge=0.002, le=0.25)` |
| `addNominalDropMin` | `float` | `Field(default=0.015, ge=0.002, le=0.25)` |
| `maxAddsPerBar` | `int` | `Field(default=4, ge=0, le=12)` |
| `enableOuterMs4` | `bool` | `False` |
| `maxOuterRounds` | `int` | `Field(default=2, ge=1, le=2)` |
| `topKDirtyBars` | `int` | `Field(default=4, ge=1, le=12)` |
| `outerRollbackTol` | `float` | `Field(default=0.002, ge=0.0, le=0.05)` |

##### `BusBarTrace(CamelModel)` (`L61`) — Per-bar diagnostic trace of Inner Fast Bus + Outer Checkpoint Bus execution.

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `noteCountBefore` | `int` | `Field(default=0, ge=0)` |
| `noteCountAfter` | `int` | `Field(default=0, ge=0)` |
| `dirty` | `bool` | `False` |
| `frozen` | `bool` | `True` |
| `nominalResidualBefore` | `float` | `Field(default=0.0, ge=0.0)` |
| `nominalResidualAfter` | `float` | `Field(default=0.0, ge=0.0)` |
| `initialResidual` | `float` | `Field(default=0.0, ge=0.0)` |
| `finalResidual` | `float` | `Field(default=0.0, ge=0.0)` |
| `residualHistory` | `list[float]` | `Field(default_factory=list)` |
| `stateSignFlips` | `int` | `Field(default=0, ge=0)` |
| `itersExecuted` | `int` | `Field(default=0, ge=0)` |
| `stopReason` | `str` | `'clean_freeze'` |
| `alphaDry` | `float` | `Field(default=1.0, ge=0.0)` |
| `betaHall` | `float` | `Field(default=0.0, ge=0.0)` |
| `betaCarry` | `float` | `Field(default=0.0, ge=0.0)` |
| `eqTiltDb` | `float` | `0.0` |
| `elapsedMs` | `float` | `Field(default=0.0, ge=0.0)` |
| `notesPruned` | `int` | `Field(default=0, ge=0)` |
| `notesSwapped` | `int` | `Field(default=0, ge=0)` |
| `notesAdded` | `int` | `Field(default=0, ge=0)` |
| `outerChecked` | `bool` | `False` |
| `outerMs4ResidualBefore` | `float \| None` | `None` |
| `outerMs4ResidualAfter` | `float \| None` | `None` |
| `outerRolledBack` | `bool` | `False` |

##### `DualClockBusReport(CamelModel)` (`L93`) — Aggregate report returned by `runDualClockBus`.

| Field | Type | Default |
|---|---|---|
| `totalBars` | `int` | `Field(default=0, ge=0)` |
| `dirtyBarsProcessed` | `int` | `Field(default=0, ge=0)` |
| `cleanBarsFrozen` | `int` | `Field(default=0, ge=0)` |
| `meanInnerMsPerBar` | `float` | `Field(default=0.0, ge=0.0)` |
| `maxInnerMsPerBar` | `float` | `Field(default=0.0, ge=0.0)` |
| `meanResidualBefore` | `float` | `Field(default=0.0, ge=0.0)` |
| `meanResidualAfter` | `float` | `Field(default=0.0, ge=0.0)` |
| `meanNominalBefore` | `float` | `Field(default=0.0, ge=0.0)` |
| `meanNominalAfter` | `float` | `Field(default=0.0, ge=0.0)` |
| `monotonicBarsRatio` | `float` | `Field(default=1.0, ge=0.0, le=1.0)` |
| `totalStateSignFlips` | `int` | `Field(default=0, ge=0)` |
| `outerRoundsExecuted` | `int` | `Field(default=0, ge=0)` |
| `outerBarsChecked` | `int` | `Field(default=0, ge=0)` |
| `outerBarsRolledBack` | `int` | `Field(default=0, ge=0)` |
| `surrogateGapBefore` | `float \| None` | `None` |
| `surrogateGapAfter` | `float \| None` | `None` |
| `totalPruned` | `int` | `Field(default=0, ge=0)` |
| `totalSwapped` | `int` | `Field(default=0, ge=0)` |
| `totalAdded` | `int` | `Field(default=0, ge=0)` |
| `barTraces` | `list[BusBarTrace]` | `Field(default_factory=list)` |

##### `_BarAcousticFactors` (`L119`) — Factorized rank-1 templates & envelopes for fast BLAS Inner Bus iterations.

| Field | Type | Default |
|---|---|---|
| `uDry` | `np.ndarray` | `-` |
| `uTail` | `np.ndarray` | `-` |
| `uHall` | `np.ndarray` | `-` |
| `uDryRaw` | `np.ndarray` | `-` |
| `uTailRaw` | `np.ndarray` | `-` |
| `uHallRaw` | `np.ndarray` | `-` |
| `eDry` | `np.ndarray` | `-` |
| `eTail` | `np.ndarray` | `-` |
| `eHall` | `np.ndarray` | `-` |
| `sNominal` | `np.ndarray` | `-` |
| `noteF0` | `np.ndarray` | `-` |
| `noteF1` | `np.ndarray` | `-` |
| `gDd` | `np.ndarray` | `-` |
| `gDt` | `np.ndarray` | `-` |
| `gDh` | `np.ndarray` | `-` |
| `gTt` | `np.ndarray` | `-` |
| `gTh` | `np.ndarray` | `-` |
| `gHh` | `np.ndarray` | `-` |
| `cD` | `np.ndarray` | `-` |
| `cT` | `np.ndarray` | `-` |
| `cH` | `np.ndarray` | `-` |

##### `_InnerSolveResult` (`L148`)

| Field | Type | Default |
|---|---|---|
| `sFinal` | `np.ndarray` | `-` |
| `sNominal` | `np.ndarray` | `-` |
| `residualHistory` | `list[float]` | `-` |
| `nominalResidual` | `float` | `-` |
| `finalResidual` | `float` | `-` |
| `alphaDry` | `float` | `-` |
| `betaHall` | `float` | `-` |
| `betaCarry` | `float` | `-` |
| `eqTiltDb` | `float` | `-` |
| `itersExecuted` | `int` | `-` |
| `stopReason` | `str` | `-` |
| `stateSignFlips` | `int` | `-` |
| `vHatUnweighted` | `np.ndarray` | `-` |
| `vSurrDryTail` | `np.ndarray` | `-` |
| `carryOut` | `np.ndarray` | `-` |
| `fac` | `_BarAcousticFactors \| None` | `None` |

### `engine/synthesis/BusPhysics.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_midiToCqtBin` | internal | `L16` | `1` | `(midiPitch, cqtCfg) -> int` | - |
| `_hallDecayPerBin` | internal | `L21` | `1` | `(nBins, frameSec, rt60Sec, hfDampingRatio) -> tuple[np.ndarray, np.ndarray]` | Compute per-CQT-bin causal exponential hall decay factor `gamma_f` and HF air-absorption spectral shaping curve `hf_curve`. |
| `_causalExpFilter1d` | internal | `L41` | `2` | `(env, gamma) -> np.ndarray` | Causal first-order exponential hall accumulator along a 1D envelope (C-compiled SciPy): |
| `_causalExpFilterMatrix` | internal | `L51` | `3` | `(vDry, gammaF) -> np.ndarray` | Causal per-bin exponential hall filter across a `[F, T]` spectrogram. |
| `_makeEqGainCurve` | internal | `L65` | `2` | `(nBins, eqTiltDb) -> np.ndarray` | Smooth 1-DOF linear dB tilt across log-frequency CQT bins (cannot absorb single notes). |
| `_solveGramNnls3x3` | internal | `L73` | `6` | `(gFull, bFull, yNorm2) -> tuple[float, float, float, float]` | Exact non-negative least squares from a precomputed 3x3 Gram matrix `G_full` and RHS `b_full` (zero `[F, T]` matrix materializations -> <... |
| `_solveSmallNnls` | internal | `L108` | `3` | `(yW, xDryW, xTailHallW, xCarryW) -> tuple[float, float, float, float]` | Exact non-negative least squares for (alpha_dry, beta_hall, beta_carry) minimizing \\|\\| Y_w - alpha * X_dry_w - beta * X_tail_hall_w -... |
| `_buildCarryoverMatrix` | internal | `L132` | `3` | `(carryVecIn, gammaF, tBar) -> np.ndarray` | Expand previous-bar carryover vector `[F]` into decaying `[F, T_bar]` matrix. |
| `_interpolateCalibratedTemplate` | internal | `L146` | `13` | `(multiBasis, instrumentId, midiPitch, velocity) -> tuple[np.ndarray, np.ndarray, float] \| None` | Return physically loudness-calibrated `(u_s_phys, u_t_phys, tail_decay_sec)` by weighting each calibrated dynamic layer (`p`, `mf`, `f`)... |
| `_buildBarFactors` | internal | `L207` | `15` | `(barNotes, barStartSec, tBar, yW, weights, gainCurve, multiBasis, cqtCfg, hallProfile, gamma...` | Construct factorized rank-1 dry/tail/hall matrices and precomputed Hadamard Gram blocks for a single bar so Inner Fast Bus iterations run... |
| `_evaluateBarState` | internal | `L373` | `2` | `(s, fac, yW, vCarryW) -> tuple[float, float, float, float, np.ndarray, np.ndarray]` | Evaluate weighted residual + exact 3-var NNLS (alpha, beta, gamma) for state `s`. |
| `_fitBarEqTiltDb` | internal | `L393` | `4` | `(vObsBar, vHatUnweighted, weights, maxTiltDb) -> float` | Estimate a gentle 1-DOF linear dB spectral tilt between observed concert audio and calibrated MuseSounds surrogate (models Steinway brill... |
| `_sliceBarFactors` | internal | `L422` | `1` | `(fac, keep) -> _BarAcousticFactors` | Zero-rebuild O(N^2) factor slice for instant ghost-pruning trials (~0.05 ms). |
| `_materializeSpecOutputs` | internal | `L451` | `4` | `(fac, sK, alpha, beta, gamma, gainCurve, vCarryRaw, gammaF) -> tuple[np.ndarray, np.ndarray,...` | - |

### `engine/synthesis/DualClockBus.py`

> WP3: Dual-Clock Von Neumann Single-Bus (`I/2` Krasnoselskii-Mann Damped Exchange + Acoustic Forward Transfer Operator H_{hall,EQ,codec}).

**Package Re-Exports**:

- From `engine.synthesis.BusDiscreteRefiner`: `_computePitchHarmonicComb`, `_refineDirtyBarDiscrete`
- From `engine.synthesis.BusFeatureExtract`: `computeBusSelfSupervisedTargets`, `extractBusNoteFeatures`
- From `engine.synthesis.BusInnerSolver`: `_solveFromFactors`, `_solveInnerKrasnoselskiiMann`, `runInnerFastBusBar`
- From `engine.synthesis.BusModels`: `BUS_NOTE_FEAT_DIM`, `BUS_NOTE_FEAT_NAMES`, `BusBarTrace`, `DualClockBusConfig`, `DualClockBusReport`, `_BarAcousticFactors`, `_InnerSolveResult`
- From `engine.synthesis.BusOuterLoop`: `_evaluateMs4CqtWithHallOperator`, `_fitSurrogateCalibrationCurve`, `_renderBarsMusescoreCqt`, `runDualClockBus`
- From `engine.synthesis.BusPhysics`: `_buildBarFactors`, `_buildCarryoverMatrix`, `_causalExpFilter1d`, `_causalExpFilterMatrix`, `_evaluateBarState`, `_fitBarEqTiltDb`, `_hallDecayPerBin`, `_interpolateCalibratedTemplate`, `_makeEqGainCurve`, `_materializeSpecOutputs`, `_midiToCqtBin`, `_sliceBarFactors`, `_solveGramNnls3x3`, `_solveSmallNnls`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [37. Sphere Emotional Manifold](37-Sphere-Emotional-Manifold.md) | Next: [39. Bus Inner Krasnoselskii-Mann Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md)
