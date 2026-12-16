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

## Mathematical Formulations & Causal Concert-Hall Forward Physics + 4-Gate Frozen-Nuisance ROB

`DualClockBus.py`, `BusModels.py`, `BusPhysics.py`, and `BusRobGate.py` couple a **fast inner acoustic bus** (`< 50 ms/bar`) to a **slow outer MuseScore 4 oracle**, resurrected into `Pipeline.py` (`R1`) to populate `StateTensor.busBaseline`. Inside measure `m`, `BusPhysics.py` models the observed CQT spectrogram `V_m` via **factorized rank-1 dry, tail, and causal hall components** plus **carry-in reverb** `C_{m-1}` from measure `m - 1`:

$$
\hat{V}_m(\mathbf{s}) = \alpha_{\text{dry}} \sum_{j} s_j \, \mathbf{u}_j^{\text{dry}} \mathbf{e}_j^{\text{dry}\top} + \beta_{\text{tail}} \sum_{j} s_j \, \mathbf{u}_j^{\text{tail}} \mathbf{e}_j^{\text{tail}\top} + \beta_{\text{hall}} \sum_{j} s_j \, \mathbf{u}_j^{\text{hall}} \mathbf{e}_j^{\text{hall}\top} + \beta_{\text{carry}} C_{m-1}
$$

- **4-Gate Frozen-Nuisance ROB (`BusRobGate.py`, `S04 / WP-N2`)**: Holding Pass-1 nuisance scalars `(\alpha_m^{(0)}, \beta_m^{(0)}, \gamma_m^{(0)}, g_{\text{eq},m}^{(0)}, \text{diag}_0)` strictly frozen with nominal amplitudes `s == 1` and anchoring strictly to **un-gated Pass-1 `S_0`**, every speculative bar edit `Y_m^{\text{spec}}` is scored by:

$$
J_{\text{ROB}}(Y_m) = r_{\text{CQT}}^{\text{frozen}}(Y_m) + \lambda_{\text{flux}} \, r_{\text{5.8ms-flux}}(Y_m) + \lambda_{\text{MDL}} \frac{|Y_m|}{T_m} - \lambda_{\text{CRF}} \frac{\operatorname{evalPath}(Y_m;\, S_0)}{|Y_m| + 1}
$$

- **Commit IFF All 4 Gates Hold**: **(G1)** frozen global drop `J_ROB(Y_spec) < J_ROB(Y_base) - epsRob`; **(G2)** per-changed-note local `[t_on - 15ms, t_on + 45ms]` `(f0, 2f0, 3f0)` narrowband drop + `5.8ms` micro-flux jump `>= tauFluxDb` + `S_0 > -tauS0Floor` + `codecBandwidthHz` & `extrapolatedPitches` delete immunity; **(G3)** preset `[midiMin, midiMax]`, hand span `<= maxHandSpanSemitones`, and zero `< 35ms` un-attacked fragmentation; **(G4)** downstream `carryOut(m -> m+1)` non-regression under `RT60 >= 0.8s`. `runCycleSafeRobBar` enforces **`seenHashes`**, **`bestCandidate`**, and **`R_max <= 3`** to break discrete limit cycles deterministically.
- **Zero Hall-Tail Hallucination**: Propagating `carryOut -> carryInByBar[m + 1]` accounts for decaying `RT60 = 2.0 s` reverb across barlines so decaying tails never spawn false ghost notes.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `4` module(s) (`BusModels.py, BusPhysics.py, BusRobGate.py, DualClockBus.py`)
- **Graphify Community Membership**: `Community 10`, `Community 13`, `Community 30`, `Community 56`, `Community 87`, `Community 91`
- **Live AST Footprint**: `41` Graphify symbol nodes, `544` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_synthesis_BusInnerSolver_py["BusInnerSolver.py (48)"]
    UP_engine_synthesis_BusDiscreteRefiner_py["BusDiscreteRefiner.py (30)"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (30)"]
    UP_engine_synthesis_BusFeatureExtract_py["BusFeatureExtract.py (13)"]
    UP_engine_synthesis_BusMissingNoteRecovery_py["BusMissingNoteRecovery.py (9)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_BusModels_py["BusModels.py"]
    OW_engine_synthesis_BusPhysics_py["BusPhysics.py"]
    OW_engine_synthesis_BusRobGate_py["BusRobGate.py"]
    OW_engine_synthesis_DualClockBus_py["DualClockBus.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (30)"]
    DN_engine_Config_py["Config.py (15)"]
    DN_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (11)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (10)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (8)"]
    DN_engine_synthesis_BusInnerSolver_py["BusInnerSolver.py (5)"]
  end
  UP_engine_synthesis_BusInnerSolver_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusRobGate_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusDiscreteRefiner_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusFeatureExtract_py --> OW_engine_synthesis_BusModels_py
  OW_engine_synthesis_DualClockBus_py --> OW_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusPhysics_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusMissingNoteRecovery_py --> OW_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusModels_py --> DN_engine_Schema_py
  UP_engine_synthesis_BusInnerSolver_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusDiscreteRefiner_py --> OW_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_DualClockBus_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusRobGate_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusMissingNoteRecovery_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusFeatureExtract_py --> OW_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusPhysics_py --> DN_engine_Config_py
  OW_engine_synthesis_BusPhysics_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_synthesis_BusPhysics_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_BusPhysics_py --> DN_engine_Schema_py
  OW_engine_synthesis_DualClockBus_py --> OW_engine_synthesis_BusRobGate_py
  UP_engine_synthesis_BusInnerSolver_py --> OW_engine_synthesis_BusRobGate_py
  OW_engine_synthesis_BusRobGate_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusRobGate_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_synthesis_BusRobGate_py --> DN_engine_Config_py
  OW_engine_synthesis_BusRobGate_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_BusRobGate_py --> DN_engine_calibration_DeTailStore_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_synthesis_DualClockBus_py
  OW_engine_synthesis_DualClockBus_py --> DN_engine_synthesis_BusInnerSolver_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusInnerSolver.py` | `48` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `30` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusOuterLoop.py` | `30` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusFeatureExtract.py` | `13` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusMissingNoteRecovery.py` | `9` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/coupled/CoupledGraphRunner.py` | `1` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `30` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `15` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/spectral/HotSpectralDB.py` | `11` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/calibration/DeTailStore.py` | `10` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/ingress/HallReverb.py` | `8` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/synthesis/BusInnerSolver.py` | `5` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusOuterLoop.py` | `5` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusFeatureExtract.py` | `3` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `2` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s04_statetensor_transkun_rob.py` | `1` |
| `tests/test_wp3_dual_clock_bus.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/BusModels.py` | `engine.synthesis.BusModels` | `235` | `0` | `C87` | `142` | `2` | `9` | `0` / `0` |
| `engine/synthesis/BusPhysics.py` | `engine.synthesis.BusPhysics` | `533` | `15` | `C10` | `202` | `0` | `0` | `1` / `14` |
| `engine/synthesis/BusRobGate.py` | `engine.synthesis.BusRobGate` | `450` | `12` | `C30` | `149` | `0` | `0` | `5` / `8` |
| `engine/synthesis/DualClockBus.py` | `engine.synthesis.DualClockBus` | `71` | `0` | `C87` | `51` | `0` | `0` | `0` / `0` |

### `engine/synthesis/BusModels.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `BUS_NOTE_FEAT_DIM` | `L10` | `6` |
| `BUS_NOTE_FEAT_NAMES` | `L11` | `('cqt_surplus_db', 'cqt_deficit_db', 'polar_coherence', 'harmonic_comb', 'd_res_i2', 'bus_state_ratio')` |

#### Classes & Complete Data Contracts

##### `RobConfig(CamelModel)` (`L21`) — Configuration for the 4-Gate Frozen-Nuisance ROB (anchored to un-gated `S_0`, `diag_0`, `R_max <= 3`).

| Field | Type | Default |
|---|---|---|
| `lambdaFlux` | `float` | `Field(default=0.18, ge=0.0, le=2.0)` |
| `lambdaMdl` | `float` | `Field(default=0.015, ge=0.0, le=0.5)` |
| `lambdaCrf` | `float` | `Field(default=0.025, ge=0.0, le=0.5)` |
| `epsRob` | `float` | `Field(default=0.002, ge=0.0, le=0.1)` |
| `tauFluxDb` | `float` | `Field(default=3.0, ge=0.0, le=30.0)` |
| `tauS0Floor` | `float` | `Field(default=4.0, ge=0.0, le=20.0)` |
| `maxRounds` | `int` | `Field(default=3, ge=1, le=3)` |
| `minFragmentGapSec` | `float` | `Field(default=0.035, ge=0.005, le=0.2)` |
| `carryRt60Min` | `float` | `Field(default=0.8, ge=0.1, le=4.0)` |
| `codecBandwidthHz` | `float` | `Field(default=22050.0, ge=2000.0, le=24000.0)` |
| `maxHandSpanSemitones` | `int` | `Field(default=16, ge=12, le=24)` |
| `extrapolatedPitches` | `tuple[int, ...]` | `()` |

##### `RobGateVerdict(CamelModel)` (`L38`) — Deterministic per-bar 4-Gate Frozen-Nuisance ROB commit/reject verdict.

| Field | Type | Default |
|---|---|---|
| `committed` | `bool` | `-` |
| `g1GlobalPass` | `bool` | `-` |
| `g2NarrowbandPass` | `bool` | `-` |
| `g3PlayabilityPass` | `bool` | `-` |
| `g4CarryInPass` | `bool` | `-` |
| `jRobBase` | `float` | `-` |
| `jRobSpec` | `float` | `-` |
| `deltaJRob` | `float` | `-` |
| `rCqtFrozenBase` | `float` | `-` |
| `rCqtFrozenSpec` | `float` | `-` |
| `nextBarRegression` | `float` | `0.0` |
| `rejectReason` | `str` | `''` |

##### `DualClockBusConfig(CamelModel)` (`L55`) — Pure stateless configuration for the Dual-Clock Von Neumann Single-Bus.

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
| `enableFrozenRob` | `bool` | `False` |
| `robConfig` | `RobConfig` | `Field(default_factory=RobConfig)` |

##### `BusBarTrace(CamelModel)` (`L100`) — Per-bar diagnostic trace of Inner Fast Bus + Outer Checkpoint Bus execution.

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

##### `DualClockBusReport(CamelModel)` (`L132`) — Aggregate report returned by `runDualClockBus`.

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

##### `_BarAcousticFactors` (`L158`) — Factorized rank-1 templates & envelopes for fast BLAS Inner Bus iterations.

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

##### `_InnerSolveResult` (`L187`)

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

##### `FrozenBarNuisanceState` (`L207`) — Pass-1 frozen acoustic nuisance scalars & `diag_0` per bar (never re-fit by speculative ROB trials).

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `-` |
| `startSec` | `float` | `-` |
| `endSec` | `float` | `-` |
| `alphaDry` | `float` | `-` |
| `betaHall` | `float` | `-` |
| `betaCarry` | `float` | `-` |
| `eqTiltDb` | `float` | `-` |
| `gainCurve` | `np.ndarray` | `-` |
| `carryIn` | `np.ndarray` | `-` |
| `carryOut` | `np.ndarray` | `-` |
| `diag0` | `np.ndarray` | `-` |
| `baselineResidual` | `float` | `-` |
| `baselineJRob` | `float` | `0.0` |

##### `RobLoopResult` (`L226`) — Output of cycle-safe discrete ROB refinement (`seenHashes` + `bestCandidate` + `R_max <= 3`).

| Field | Type | Default |
|---|---|---|
| `committedNotes` | `list[Any]` | `-` |
| `bestCandidateNotes` | `list[Any]` | `-` |
| `verdict` | `RobGateVerdict` | `-` |
| `roundsExecuted` | `int` | `-` |
| `cycleDetected` | `bool` | `-` |
| `seenHashes` | `tuple[str, ...]` | `-` |
| `carryOut` | `np.ndarray` | `field(default_factory=lambda: np.empty(0, dtype=np.float64))` |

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
| `_evaluateBarState` | internal | `L357` | `2` | `(s, fac, yW, vCarryW) -> tuple[float, float, float, float, np.ndarray, np.ndarray]` | Evaluate weighted residual + exact 3-var NNLS (alpha, beta, gamma) for state `s`. |
| `_fitBarEqTiltDb` | internal | `L377` | `4` | `(vObsBar, vHatUnweighted, weights, maxTiltDb) -> float` | Estimate a gentle 1-DOF linear dB spectral tilt between observed concert audio and calibrated MuseSounds surrogate (models Steinway brill... |
| `_sliceBarFactors` | internal | `L406` | `1` | `(fac, keep) -> _BarAcousticFactors` | Zero-rebuild O(N^2) factor slice for instant ghost-pruning trials (~0.05 ms). |
| `_materializeSpecOutputs` | internal | `L435` | `4` | `(fac, sK, alpha, beta, gamma, gainCurve, vCarryRaw, gammaF) -> tuple[np.ndarray, np.ndarray,...` | - |
| `evaluateFrozenNuisanceResidual` | **public** | `L471` | `5` | `(barNotes, barStartSec, vObsBar, weights, multiBasis, cqtCfg, hallProfile, frozenState, carr...` | Evaluate un-gameable `r_CQT_frozen(Y_m)` using FROZEN Pass-1 nuisance scalars `(alpha0, beta0, gamma0, eq0, gainCurve0, diag_0)` and nomi... |

### `engine/synthesis/BusRobGate.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `hashBarNotes` | **public** | `L23` | `3` | `(notes) -> str` | Deterministic canonical SHA-256 digest of a bar's note set (breaks discrete limit cycles). |
| `_noteS0Lookup` | internal | `L39` | `4` | `(note, s0ByNoteKey) -> float \| None` | Lookup un-gated Pass-1 Semi-CRF score `S_0` by `(midiPitch, onsetMs // 25)`. |
| `computeMicroFluxResidual` | **public** | `L54` | `7` | `(barNotes, barStartSec, barEndSec, hotDb) -> float` | Compute `[0, 1]` `5.805 ms` micro-flux residual measuring mismatch between `barNotes` onsets and pitch-resolved observed attack peaks in... |
| `computeJRob` | **public** | `L89` | `4` | `(barNotes, barStartSec, barEndSec, rCqtFrozen, hotDb, s0ByNoteKey, robCfg) -> float` | Frozen-Nuisance ROB objective anchored strictly to un-gated `S_0`: |
| `_diffBarNotes` | internal | `L116` | `9` | `(baseNotes, specNotes, tolSec) -> tuple[list[NoteEvent], list[NoteEvent]]` | Return `(deltaPlus, deltaMinus)` matched by `(midiPitch, \\|dt\\| <= tolSec)`. |
| `_localNarrowbandError` | internal | `L138` | `5` | `(note, barStartSec, vObsBar, vHatBar, cqtCfg) -> float` | Measure local `[t_on - 15ms, t_on + 45ms]` `(f0, 2f0, 3f0)` narrowband L2 residual. |
| `_checkGate2Narrowband` | internal | `L164` | `10` | `(deltaPlus, deltaMinus, barStartSec, vObsBar, vHatBase, vHatSpec, hotDb, cqtCfg, s0ByNoteKey...` | Gate G2: Per-changed-note local `(f0, 2f0, 3f0)` narrowband, micro-flux, `S_0` floor, `f_bw` & silent-pitch immunity. |
| `_maxChordSpan` | internal | `L203` | `7` | `(notes, instId) -> int` | - |
| `_shortGapKeys` | internal | `L218` | `4` | `(notes, minGapSec) -> set[tuple[int, int]]` | - |
| `_findFragmentedRestrike` | internal | `L229` | `6` | `(baseNotes, specNotes, hotDb, robCfg) -> int \| None` | - |
| `_checkGate3Playability` | internal | `L248` | `9` | `(baseNotes, specNotes, hotDb, preset, robCfg) -> tuple[bool, str]` | Gate G3: Preset `[midiMin, midiMax]`, valid hand span, and zero newly fragmented `< 35ms` re-strikes. |
| `evaluateRob4Gate` | **public** | `L274` | `12` | `(baseNotes, specNotes, barStartSec, barEndSec, vObsBar, weights, hotDb, multiBasis, cqtCfg,...` | Evaluate all 4 Frozen-Nuisance ROB gates (`G1`, `G2`, `G3`, `G4`) for a speculative bar edit. |
| `runCycleSafeRobBar` | **public** | `L355` | `12` | `(baseNotes, candidateGenerator, barStartSec, barEndSec, vObsBar, weights, hotDb, multiBasis,...` | Cycle-safe discrete speculative bar loop enforcing `R_max <= 3`, `seenHashes: set[str]`, and `bestCandidate` register (breaks period-2 li... |

### `engine/synthesis/DualClockBus.py`

> WP3: Dual-Clock Von Neumann Single-Bus (`I/2` Krasnoselskii-Mann Damped Exchange + Acoustic Forward Transfer Operator H_{hall,EQ,codec}).

**Package Re-Exports**:

- From `engine.synthesis.BusDiscreteRefiner`: `_computePitchHarmonicComb`, `_refineDirtyBarDiscrete`
- From `engine.synthesis.BusFeatureExtract`: `computeBusSelfSupervisedTargets`, `extractBusNoteFeatures`
- From `engine.synthesis.BusInnerSolver`: `_solveFromFactors`, `_solveInnerKrasnoselskiiMann`, `captureFrozenBarNuisance`, `runInnerFastBusBar`
- From `engine.synthesis.BusModels`: `BUS_NOTE_FEAT_DIM`, `BUS_NOTE_FEAT_NAMES`, `BusBarTrace`, `DualClockBusConfig`, `DualClockBusReport`, `FrozenBarNuisanceState`, `RobConfig`, `RobGateVerdict`, `RobLoopResult`, `_BarAcousticFactors`, `_InnerSolveResult`
- From `engine.synthesis.BusOuterLoop`: `_evaluateMs4CqtWithHallOperator`, `_fitSurrogateCalibrationCurve`, `_renderBarsMusescoreCqt`, `runDualClockBus`
- From `engine.synthesis.BusPhysics`: `_buildBarFactors`, `_buildCarryoverMatrix`, `_causalExpFilter1d`, `_causalExpFilterMatrix`, `_evaluateBarState`, `_fitBarEqTiltDb`, `_hallDecayPerBin`, `_interpolateCalibratedTemplate`, `_makeEqGainCurve`, `_materializeSpecOutputs`, `_midiToCqtBin`, `_sliceBarFactors`, `_solveGramNnls3x3`, `_solveSmallNnls`, `evaluateFrozenNuisanceResidual`
- From `engine.synthesis.BusRobGate`: `computeJRob`, `computeMicroFluxResidual`, `evaluateRob4Gate`, `hashBarNotes`, `runCycleSafeRobBar`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [37. Sphere Emotional Manifold](37-Sphere-Emotional-Manifold.md) | Next: [39. Bus Inner Krasnoselskii-Mann Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md)
