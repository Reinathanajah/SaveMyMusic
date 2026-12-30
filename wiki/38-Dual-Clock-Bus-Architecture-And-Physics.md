# 38. Dual-Clock Von Neumann Bus: Architecture, Physics & 4-Gate ROB

> Fast/slow coupled convergence bus (`DualClockBus.py`, `BusModels.py`), causal hall transfer operator (`BusPhysics.py`), and un-gameable 4-Gate Frozen-Nuisance Reorder Buffer (`BusRobGate.py`).

## Dual-Clock Architecture

`engine/synthesis/DualClockBus.py`, `BusModels.py`, `BusPhysics.py`, and `BusRobGate.py` separate fast inner spectral optimization (`< 50 ms/bar`) from slow outer `MuseScore4.exe -j` checkpoints, guarded by the S02-validated 4-Gate Frozen-Nuisance ROB (`Spearman rho = -0.8167, p < 1e-6` vs `dtw88KeyF1`):

```mermaid
flowchart TD
  Obs["Observed Audio + 264-bin HotSpectralDB"] --> Fast["Fast Inner Clock (< 50 ms/bar): BusPhysics + KM I/2 Gram Solver"]
  Fast --> Disc["Dirty-Bar Discrete Refiner + Missing-Note Recovery"]
  Disc --> ROB["BusRobGate.py (4-Gate Frozen-Nuisance ROB + Cycle-Safe Hash)"]
  ROB --> Slow["Slow Outer Clock: Batched MuseScore 4 (-j) Verification"]
  Slow --> Guard{"All 4 ROB Gates + Outer Residual Improved?"}
  Guard -- Yes --> Commit["Commit Verified Bar Notes & Carry-Out"]
  Guard -- No --> Rollback["Atomic Rollback to Best Verified Checkpoint"]
```

> **Live Wiring Note (`PRE_GPU_B.md` `BUG-1` & `BUG-7`)**: On `HEAD 7134099`, Track A runs Pass-1 baseline capture (`enableDiscreteRefinement=False, enableOuterMs4=False, enableEqTilt=False`), and `_hallDecayPerBin` requires `alreadyDereverbedFraction` parity across all 7 non-ROB call sites (`BUG-1`) before activating Selective Dirty-Bar Pass-2.

## Mathematical Formulations & Causal Concert-Hall Forward Physics + 4-Gate Frozen-Nuisance ROB

`DualClockBus.py`, `BusModels.py`, `BusPhysics.py`, and `BusRobGate.py` couple a **fast inner acoustic bus** (`< 50 ms/bar`) to a **slow outer MuseScore 4 oracle** over `StateTensor.busBaseline`. Inside measure `m`, `BusPhysics.py` models the `264`-bin observed CQT spectrogram `V_m` via **factorized rank-1 dry, tail, and causal hall components** plus **carry-in reverb** `C_{m-1}` from measure `m - 1`:

$$
\hat{V}_m(\mathbf{s}) = \alpha_{\text{dry}} \sum_{j} s_j \, \mathbf{u}_j^{\text{dry}} \mathbf{e}_j^{\text{dry}\top} + \beta_{\text{tail}} \sum_{j} s_j \, \mathbf{u}_j^{\text{tail}} \mathbf{e}_j^{\text{tail}\top} + \beta_{\text{hall}} \sum_{j} s_j \, \mathbf{u}_j^{\text{hall}} \mathbf{e}_j^{\text{hall}\top} + \beta_{\text{carry}} C_{m-1}
$$

- **4-Gate Frozen-Nuisance ROB (`BusRobGate.py`, validated `Spearman rho = -0.8167, p < 1e-6` vs `dtw88KeyF1` in `S02`)**: Holding Pass-1 nuisance scalars `(\alpha_m^{(0)}, \beta_m^{(0)}, \gamma_m^{(0)}, g_{\text{eq},m}^{(0)}, \text{diag}_0)` strictly frozen with nominal amplitudes `s == 1` and anchoring to un-gated Pass-1 `S_0`, every speculative bar edit `Y_m^{\text{spec}}` is scored by:

$$
J_{\text{ROB}}(Y_m) = r_{\text{CQT}}^{\text{frozen}}(Y_m) + \lambda_{\text{flux}} \, r_{\text{5.8ms-flux}}(Y_m) + \lambda_{\text{MDL}} \frac{|Y_m|}{T_m} - \lambda_{\text{CRF}} \frac{\operatorname{evalPath}(Y_m;\, S_0)}{|Y_m| + 1}
$$

- **Commit IFF All 4 Gates Hold**: **(G1)** frozen global drop `J_ROB(Y_spec) < J_ROB(Y_base) - epsRob`; **(G2)** local `[t_on - 15ms, t_on + 45ms]` `(f0, 2f0, 3f0)` narrowband drop + `5.8ms` micro-flux jump + `S_0 > -tauS0Floor` + `codecBandwidthHz` delete immunity; **(G3)** preset `[midiMin, midiMax]`, hand span `<= maxHandSpanSemitones`, zero `< 35ms` fragmentation; **(G4)** downstream `carryOut(m -> m+1)` non-regression under `RT60 >= 0.8s`. `runCycleSafeRobBar` enforces `seenHashes`, `bestCandidate`, and `R_max <= 3`.
- **Anti-Double-Damping Consistency Invariant (`BUG-1` Tracked in `PRE_GPU_B.md`)**: `_hallDecayPerBin` MUST receive `alreadyDereverbedFraction` uniformly across `BusPhysics.evaluateFrozenNuisanceResidual`, `BusInnerSolver`, `BusOuterLoop`, `BusDiscreteRefiner`, and `BusFeatureExtract` so solver and ROB never mismatch when causal dereverb (`alphaSub > 0`) runs.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `4` module(s) (`BusModels.py, BusPhysics.py, BusRobGate.py, DualClockBus.py`)
- **Graphify Community Membership**: `Community 6`, `Community 11`, `Community 26`, `Community 31`, `Community 49`, `Community 93`, `Community 111`, `Community 147`
- **Live AST Footprint**: `76` Graphify symbol nodes, `1066` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_synthesis_BusDiscreteRefiner_py["BusDiscreteRefiner.py (45)"]
    UP_engine_synthesis_BusInnerSolver_py["BusInnerSolver.py (45)"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (38)"]
    UP_engine_synthesis_BusGramSolver_py["BusGramSolver.py (23)"]
    UP_engine_synthesis_BusFeatureExtract_py["BusFeatureExtract.py (21)"]
    UP_engine_synthesis_BusMissingNoteRecovery_py["BusMissingNoteRecovery.py (11)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_BusModels_py["BusModels.py"]
    OW_engine_synthesis_BusPhysics_py["BusPhysics.py"]
    OW_engine_synthesis_BusRobGate_py["BusRobGate.py"]
    OW_engine_synthesis_DualClockBus_py["DualClockBus.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (38)"]
    DN_engine_Config_py["Config.py (23)"]
    DN_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (14)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (13)"]
    DN_engine_calibration_DeTailBasis_py["DeTailBasis.py (10)"]
    DN_engine_coupled_StateTensor_py["StateTensor.py (9)"]
  end
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusRobGate_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusDiscreteRefiner_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusInnerSolver_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusGramSolver_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusFeatureExtract_py --> OW_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusPhysics_py --> OW_engine_synthesis_BusModels_py
  UP_engine_synthesis_BusMissingNoteRecovery_py --> OW_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusModels_py --> DN_engine_coupled_StateTensor_py
  OW_engine_synthesis_BusModels_py --> DN_engine_Schema_py
  UP_engine_synthesis_BusDiscreteRefiner_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusInnerSolver_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusFeatureExtract_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusGramSolver_py --> OW_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusRobGate_py --> OW_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusMissingNoteRecovery_py --> OW_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusPhysics_py --> DN_engine_Config_py
  OW_engine_synthesis_BusPhysics_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_BusPhysics_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusPhysics_py --> DN_engine_calibration_DeTailBasis_py
  UP_engine_synthesis_BusInnerSolver_py --> OW_engine_synthesis_BusRobGate_py
  OW_engine_synthesis_BusRobGate_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusRobGate_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_synthesis_BusRobGate_py --> DN_engine_Config_py
  OW_engine_synthesis_BusRobGate_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_BusRobGate_py --> DN_engine_coupled_StateTensor_py
  OW_engine_synthesis_BusRobGate_py --> DN_engine_calibration_DeTailBasis_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusDiscreteRefiner.py` | `45` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusInnerSolver.py` | `45` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusOuterLoop.py` | `38` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusGramSolver.py` | `23` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusFeatureExtract.py` | `21` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusMissingNoteRecovery.py` | `11` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `4` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/spectral/EigenNewton.py` | `3` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/PipelineRefinement.py` | `1` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `1` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `38` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `23` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/spectral/HotSpectralDB.py` | `14` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/ingress/HallReverb.py` | `13` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/calibration/DeTailBasis.py` | `10` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/coupled/StateTensor.py` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/SchemaBase.py` | `5` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/calibration/DeTailStore.py` | `2` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_bus_rob_gate_unit.py` | `50` |
| `tests/test_bus_physics_unit.py` | `45` |
| `tests/test_bus_discrete_refiner_unit.py` | `29` |
| `tests/test_bus_outer_loop_unit.py` | `27` |
| `tests/test_synthesis_lazy_exports.py` | `23` |
| `tests/test_bus_inner_solver_unit.py` | `20` |
| `tests/test_w4d2_11_monotonic_bus_and_dag.py` | `19` |
| `tests/test_bus_models_unit.py` | `18` |
| `tests/test_bus_feature_extract_unit.py` | `14` |
| `tests/test_bus_missing_note_unit.py` | `12` |
| `tests/test_w1_foundation_and_physics_parity.py` | `10` |
| `tests/test_cp4b_core_acoustics_unit.py` | `3` |
| `tests/test_ornament_promoter_unit.py` | `3` |
| `tests/test_s04_statetensor_transkun_rob.py` | `1` |
| `tests/test_wp3_dual_clock_bus.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/BusModels.py` | `engine.synthesis.BusModels` | `546` | `9` | `C11` | `383` | `7` | `9` | `2` / `4` |
| `engine/synthesis/BusPhysics.py` | `engine.synthesis.BusPhysics` | `500` | `13` | `C31` | `392` | `1` | `0` | `1` / `23` |
| `engine/synthesis/BusRobGate.py` | `engine.synthesis.BusRobGate` | `532` | `12` | `C111` | `279` | `1` | `0` | `5` / `18` |
| `engine/synthesis/DualClockBus.py` | `engine.synthesis.DualClockBus` | `61` | `3` | `C26` | `12` | `2` | `0` | `0` / `2` |

### `engine/synthesis/BusModels.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `BUS_NOTE_FEAT_DIM` | `L15` | `6` |
| `BUS_NOTE_FEAT_NAMES` | `L16` | `('cqt_surplus_db', 'cqt_deficit_db', 'polar_coherence', 'harmonic_comb', 'd_res_i2', 'bus_state_ratio')` |
| `DEFAULT_ROB_CODEC_BANDWIDTH_HZ` | `L37` | `2600.0` |
| `_MIN_ROB_BANDWIDTH_HZ` | `L38` | `1500.0` |
| `_MAX_ROB_BANDWIDTH_HZ` | `L39` | `24000.0` |
| `_AUX_INSTRUMENT_PITCH_BOUNDS` | `L42` | `(('contrabassoon', (22, 58)), ('english_horn', (52, 81)), ('cor_anglais', (52, 81)), ('bass_clarinet', (38, 84)), ('double_bass', (28, 67)), ('piccolo', (74, 108)))` |
| `_ROB_CODEC_BANDWIDTH_HZ` | `L47` | `{'youtube_opus128': 2600.0, 'youtube_aac128': 2450.0, 'social_lossy_mix': 2350.0, 'repost_mp3_128': 2150.0, 'tiktok_aac96': 1900.0}` |

#### Classes & Complete Data Contracts

##### `RobConfig(CamelModel)` (`L100`) — Configuration for the 4-Gate Frozen-Nuisance ROB (anchored to un-gated `S_0`, `diag_0`, `R_max <= 3`).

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
| `codecBandwidthHz` | `float` | `Field(default=DEFAULT_ROB_CODEC_BANDWIDTH_HZ, ge=_MIN_ROB_BANDWIDTH_HZ, le=_M...` |
| `maxHandSpanSemitones` | `int` | `Field(default=16, ge=12, le=24)` |
| `extrapolatedPitches` | `tuple[int, ...]` | `()` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateExtrapolatedPitches` | internal | `L122` | `8` | `(value) -> tuple[int, ...]` | - |
| `forCodecProfile` | **public** | `L136` | `1` | `(codecProfile, sampleRate, **overrides) -> RobConfig` | Build a `RobConfig` with `codecBandwidthHz` aligned to `CodecProfile` and Nyquist. |

##### `RobGateVerdict(CamelModel)` (`L147`) — Deterministic per-bar 4-Gate Frozen-Nuisance ROB commit/reject verdict.

| Field | Type | Default |
|---|---|---|
| `committed` | `bool` | `-` |
| `g1GlobalPass` | `bool` | `-` |
| `g2NarrowbandPass` | `bool` | `-` |
| `g3PlayabilityPass` | `bool` | `-` |
| `g4CarryInPass` | `bool` | `-` |
| `jRobBase` | `float` | `-` |
| `jRobSpec` | `float` | `-` |
| `deltaJRob` | `float` | `Field(alias='delta_j_rob')` |
| `rCqtFrozenBase` | `float` | `Field(ge=0.0)` |
| `rCqtFrozenSpec` | `float` | `Field(ge=0.0)` |
| `nextBarRegression` | `float` | `0.0` |
| `rejectReason` | `str` | `''` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateGateConsistency` | internal | `L164` | `8` | `() -> RobGateVerdict` | - |

##### `DualClockBusConfig(CamelModel)` (`L190`) — Pure stateless configuration for the Dual-Clock Von Neumann Single-Bus.

| Field | Type | Default |
|---|---|---|
| `dampingLambda` | `float` | `Field(default=0.5, gt=0.0, le=1.0)` |
| `operatorStepGamma` | `float` | `Field(default=1.9, gt=0.1, le=1.98)` |
| `maxInnerIters` | `int` | `Field(default=8, ge=1, le=32)` |
| `hysteresisEps` | `float` | `Field(default=0.002, ge=1e-06, le=0.1)` |
| `minStateScale` | `float` | `Field(default=0.0, ge=0.0, le=8.0)` |
| `maxStateScale` | `float` | `Field(default=2.8, ge=1.0, le=8.0)` |
| `dirtyBarThreshold` | `float` | `Field(default=0.28, ge=0.05, le=0.95)` |
| `enableDiscreteRefinement` | `bool` | `False` |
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

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateCrossFieldBounds` | internal | `L236` | `4` | `() -> DualClockBusConfig` | - |

##### `BusBarTrace(CamelModel)` (`L255`) — Per-bar diagnostic trace of Inner Fast Bus + Outer Checkpoint Bus execution.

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
| `stopReason` | `BusStopReason` | `'clean_freeze'` |
| `alphaDry` | `float` | `Field(default=1.0, ge=0.0)` |
| `betaHall` | `float` | `Field(default=0.0, ge=0.0)` |
| `betaCarry` | `float` | `Field(default=0.0, ge=0.0)` |
| `eqTiltDb` | `float` | `0.0` |
| `elapsedMs` | `float` | `Field(default=0.0, ge=0.0)` |
| `notesPruned` | `int` | `Field(default=0, ge=0)` |
| `notesSwapped` | `int` | `Field(default=0, ge=0)` |
| `notesAdded` | `int` | `Field(default=0, ge=0)` |
| `outerChecked` | `bool` | `False` |
| `outerMs4ResidualBefore` | `float \| None` | `Field(default=None, ge=0.0)` |
| `outerMs4ResidualAfter` | `float \| None` | `Field(default=None, ge=0.0)` |
| `outerRolledBack` | `bool` | `False` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateBarTrace` | internal | `L287` | `9` | `() -> BusBarTrace` | - |

##### `DualClockBusReport(CamelModel)` (`L300`) — Aggregate report returned by `runDualClockBus`.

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

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateReportCounts` | internal | `L325` | `6` | `() -> DualClockBusReport` | - |

##### `_BarAcousticFactors` (`L342`) — Factorized rank-1 templates & envelopes for fast BLAS Inner Bus iterations.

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

##### `_InnerSolveResult` (`L371`)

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
| `stopReason` | `BusStopReason` | `-` |
| `stateSignFlips` | `int` | `-` |
| `vHatUnweighted` | `np.ndarray` | `-` |
| `vSurrDryTail` | `np.ndarray` | `-` |
| `carryOut` | `np.ndarray` | `-` |
| `fac` | `_BarAcousticFactors \| None` | `None` |

##### `FrozenBarNuisanceState` (`L422`) — Pass-1 frozen acoustic nuisance scalars & `diag_0` per bar (never re-fit by speculative ROB trials).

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

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `toStateTensorNuisance` | **public** | `L439` | `7` | `() -> FrozenBarNuisance` | Convert to immutable `StateTensor.FrozenBarNuisance` with full scalar/shape validation. |
| `fromStateTensorNuisance` | **public** | `L480` | `8` | `(nuisance, *, gainCurve, baselineJRob) -> FrozenBarNuisanceState` | Construct a validated mutable `FrozenBarNuisanceState` from `StateTensor.FrozenBarNuisance`. |

##### `RobLoopResult` (`L537`) — Output of cycle-safe discrete ROB refinement (`seenHashes` + `bestCandidate` + `R_max <= 3`).

| Field | Type | Default |
|---|---|---|
| `committedNotes` | `list[Any]` | `-` |
| `bestCandidateNotes` | `list[Any]` | `-` |
| `verdict` | `RobGateVerdict` | `-` |
| `roundsExecuted` | `int` | `-` |
| `cycleDetected` | `bool` | `-` |
| `seenHashes` | `tuple[str, ...]` | `-` |
| `carryOut` | `np.ndarray` | `field(default_factory=lambda: np.empty(0, dtype=np.float64))` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `resolveInstrumentPitchBounds` | **public** | `L53` | `9` | `(instId, preset, rejectUnknownWithPreset) -> tuple[int, int]` | Return canonical MIDI `[lo, hi]` bounds for `instId` from `preset` or InstrumentTaxonomy SSOT. |
| `resolveRobCodecBandwidthHz` | **public** | `L77` | `8` | `(codecProfile, sampleRate) -> float` | Resolve G2 `codecBandwidthHz` for lossy profiles clamped to Nyquist. |
| `_validateFinite1d` | internal | `L390` | `3` | `(arr, name) -> np.ndarray` | Return a writable finite 1D float64 copy or fail loud. |
| `_validateFiniteScalar` | internal | `L400` | `3` | `(val, name) -> float` | Return finite float scalar (rejecting booleans and NaN/Inf). |
| `_validateNonNegativeScalar` | internal | `L407` | `2` | `(val, name) -> float` | - |
| `_validatePositive1d` | internal | `L414` | `2` | `(arr, name) -> np.ndarray` | - |

### `engine/synthesis/BusPhysics.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_PERCUSSIVE_HINTS` | `L16` | `('piano', 'harpsichord', 'celesta', 'harp', 'guitar', 'pizz', 'marimba', 'vibraphone', 'xylophone', 'timpani', 'perc', 'glock')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isPercussiveInstrument` | internal | `L22` | `2` | `(instrumentId) -> bool` | - |
| `_midiToCqtBin` | internal | `L27` | `7` | `(midiPitch, cqtCfg, hotDb) -> int` | Map MIDI pitch to clamped non-negative CQT bin index, following `hotDb` when supplied. |
| `_hallDecayPerBin` | internal | `L40` | `10` | `(nBins, frameSec, rt60Sec, hfDampingRatio, alreadyDereverbedFraction) -> tuple[np.ndarray, n...` | Compute per-CQT-bin causal exponential hall decay `gammaF` and HF air-absorption `hfCurve`. |
| `_hallDecayFromProfile` | internal | `L65` | `1` | `(nBins, frameSec, hallProfile) -> tuple[np.ndarray, np.ndarray]` | Derive per-bin causal hall decay `(gammaF, hfCurve)` from `hallProfile` with dereverb parity. |
| `_causalExpFilter1d` | internal | `L75` | `3` | `(env, gamma) -> np.ndarray` | Causal first-order exponential hall accumulator along a 1D envelope (C-compiled SciPy). |
| `_causalExpFilterMatrix` | internal | `L85` | `7` | `(vDry, gammaF) -> np.ndarray` | Causal per-bin exponential hall filter across `[F, T]` using C-compiled `scipy.signal.lfilter`. |
| `_makeEqGainCurve` | internal | `L101` | `2` | `(nBins, eqTiltDb) -> np.ndarray` | Smooth 1-DOF linear dB tilt across log-frequency CQT bins (cannot absorb single notes). |
| `_solveSubGramNnls` | internal | `L109` | `2` | `(gSub, bSub) -> np.ndarray` | Solve PSD Gram NNLS via truncated ridge-stabilized eigenfactorization. |
| `_solveGramNnls3x3` | internal | `L123` | `12` | `(gFull, bFull, yNorm2) -> tuple[float, float, float, float]` | Exact 3x3 Gram NNLS with NaN guard, null-space ridge, and 2x2 re-solve on `coeffs[2] > 1.6`. |
| `_solveSmallNnls` | internal | `L146` | `3` | `(yW, xDryW, xTailHallW, xCarryW) -> tuple[float, float, float, float]` | Exact 3-var NNLS for `(alphaDry, betaHall, betaCarry)` minimizing Frobenius norm. |
| `_buildCarryoverMatrix` | internal | `L159` | `4` | `(carryVecIn, gammaF, tBar) -> np.ndarray` | Expand non-negative previous-bar carryover vector `[F]` into decaying `[F, T_bar]` matrix. |
| `_velocityExtrapolationFactor` | internal | `L171` | `5` | `(dynAnchors, velocity) -> float` | Gentle physical velocity scaling relative to sorted calibrated dynamic anchors. |
| `_fallbackSameInstrumentLayer` | internal | `L186` | `7` | `(multiBasis, instrumentId, midiPitch) -> tuple[np.ndarray, np.ndarray, float] \| None` | Fallback to any other calibrated layer of the exact same `instrumentId` (preferring `mf`). |
| `_interpolateCalibratedTemplate` | internal | `L202` | `11` | `(multiBasis, instrumentId, midiPitch, velocity) -> tuple[np.ndarray, np.ndarray, float] \| None` | Return instrument-isolated loudness-calibrated `(uSPhys, uTPhys, tailDecaySec)`. |
| `_resolveNoteTemplateForSpec` | internal | `L235` | `13` | `(note, multiBasis, cqtCfg, hfCurve, tplCache, hallProfile) -> tuple[np.ndarray, np.ndarray,...` | Resolve instrument-isolated template (piano hand fallback only) with hall-aware `tplCache` key. |
| `_computeNoteEnvelopes` | internal | `L269` | `12` | `(note, barStartSec, tBar, fsec, tailDecaySec, gammaF, cqtCfg) -> tuple[int, int, np.ndarray,...` | Compute `(f0, f1, eDry, eTail, eHall)` guarding out-of-bar notes, orchestra sustain, and release reverb. |
| `_buildBarFactors` | internal | `L304` | `9` | `(barNotes, barStartSec, tBar, yW, weights, gainCurve, multiBasis, cqtCfg, hallProfile, gamma...` | Construct factorized rank-1 dry/tail/hall matrices and Hadamard Gram blocks for a bar. |
| `_evaluateBarState` | internal | `L354` | `2` | `(s, fac, yW, vCarryW) -> tuple[float, float, float, float, np.ndarray, np.ndarray]` | Evaluate weighted residual + exact 3-var NNLS `(alpha, beta, gamma)` for state `s`. |
| `_fitBarEqTiltDb` | internal | `L367` | `8` | `(vObsBar, vHatUnweighted, weights, maxTiltDb) -> float` | Estimate exact 1-DOF linear dB spectral tilt (`y_f = tiltDb * u_f + c`) over shared active bins. |
| `_sliceBarFactors` | internal | `L393` | `1` | `(fac, keep) -> _BarAcousticFactors` | Zero-rebuild O(N^2) factor slice for instant ghost-pruning trials (~0.05 ms). |
| `_materializeSpecOutputs` | internal | `L407` | `4` | `(fac, sK, alpha, beta, gamma, gainCurve, vCarryRaw, gammaF) -> tuple[np.ndarray, np.ndarray,...` | - |
| `_synthesizeFrozenRawSpec` | internal | `L431` | `4` | `(barNotes, barStartSec, tBar, multiBasis, cqtCfg, gammaF, hfCurve, tplCache, hallProfile) ->...` | Build raw `(vDryRaw, vTailRaw, vHallRaw)` at nominal `s == 1.0` without computing Gram blocks. |
| `_resolveFrozenWhitenedWeights` | internal | `L451` | `6` | `(weights, diag0, nBins) -> np.ndarray` | - |
| `evaluateFrozenNuisanceResidual` | **public** | `L466` | `10` | `(barNotes, barStartSec, vObsBar, weights, multiBasis, cqtCfg, hallProfile, frozenState, carr...` | Evaluate un-gameable `r_CQT_frozen` using Pass-1 frozen nuisances and `1/diag0` whitening. |

### `engine/synthesis/BusRobGate.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_SUSTAINED_ARCHETYPES` | `L22` | `frozenset(('bowed_strings', 'sustained_winds', 'vocal'))` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_effVelocity` | internal | `L25` | `2` | `(note) -> int` | - |
| `hashBarNotes` | **public** | `L29` | `3` | `(notes) -> str` | Deterministic canonical SHA-256 digest of a bar's acoustically active note set. |
| `_noteS0Lookup` | internal | `L42` | `4` | `(note, s0ByNoteKey) -> float \| None` | Lookup un-gated Pass-1 Semi-CRF score `S_0` by nearest `25 ms` bucket `(midiPitch, round(onsetSec / 0.025))`. |
| `_accumulateInBarFluxSupport` | internal | `L59` | `7` | `(barNotes, barStartSec, barEndSec, dt, obsFlux) -> tuple[np.ndarray, float, int]` | - |
| `computeMicroFluxResidual` | **public** | `L83` | `10` | `(barNotes, barStartSec, barEndSec, hotDb) -> float` | Compute smooth symmetric `[0, 1]` `5.805 ms` micro-flux residual across in-bar note onsets. |
| `computeJRob` | **public** | `L114` | `8` | `(barNotes, barStartSec, barEndSec, rCqtFrozen, hotDb, s0ByNoteKey, robCfg, s0Temperature, s0...` | Frozen-Nuisance ROB objective with fixed baseline denominator & sustained-archetype flux scaling. |
| `_notesMatchForDiff` | internal | `L142` | `6` | `(bn, sn, tolSec) -> bool` | - |
| `_diffBarNotes` | internal | `L153` | `11` | `(baseNotes, specNotes, tolSec) -> tuple[list[NoteEvent], list[NoteEvent]]` | Return `(deltaPlus, deltaMinus)` matched 1-to-1 by nearest onset with inst/offset/vel/voice parity. |
| `_localNarrowbandError` | internal | `L176` | `8` | `(note, barStartSec, vObsBar, vHatBar, cqtCfg, weights) -> float` | Measure codec-weighted `[t_on - 15ms, t_on + 45ms]` `(f0, 2f0, 3f0)` narrowband L2 residual. |
| `_passesAddOnsetOrTonalGate` | internal | `L209` | `7` | `(note, hotDb, robCfg, archetype) -> tuple[bool, str]` | - |
| `_checkGate2AddNote` | internal | `L221` | `8` | `(note, barStartSec, vObsBar, vHatBase, vHatSpec, hotDb, cqtCfg, s0ByNoteKey, robCfg, weights...` | - |
| `_checkGate2Narrowband` | internal | `L244` | `9` | `(deltaPlus, deltaMinus, barStartSec, vObsBar, vHatBase, vHatSpec, hotDb, cqtCfg, s0ByNoteKey...` | Gate G2: Per-changed-note codec-weighted narrowband, micro-flux/tonal, `S_0` floor, `f_bw` & silent-pitch immunity. |
| `_isSingleArpeggiateRoll` | internal | `L273` | `5` | `(activeNotes) -> bool` | - |
| `_handSoundingMetrics` | internal | `L278` | `11` | `(notes, handId, maxSpan) -> tuple[int, int, int, int]` | Return `(maxFingers, maxSpanSemitones, wideEventCount, overFiveCount)` across simultaneous & held notes. |
| `_shortGapOnsets` | internal | `L300` | `5` | `(notes, minGapSec) -> dict[tuple[str, int], list[float]]` | Collect per-`(instrumentId, midiPitch)` short-gap / nested-overlap onset times. |
| `_findFragmentedRestrike` | internal | `L313` | `7` | `(baseNotes, specNotes, hotDb, robCfg) -> int \| None` | - |
| `_resolveDefaultRange` | internal | `L330` | `1` | `(instrumentId) -> tuple[int, int]` | - |
| `_checkGate3Playability` | internal | `L334` | `12` | `(baseNotes, specNotes, hotDb, preset, robCfg) -> tuple[bool, str]` | Gate G3: Preset/fallback pitch range, `<=5` fingers & held-note span, and per-inst nested restrike guard. |
| `_checkGate4CarryIn` | internal | `L361` | `10` | `(carryOutBase, carryOutSpec, frozenState, deltaJ, weights, multiBasis, cqtCfg, hallProfile,...` | Gate G4: Scale-aligned carry-in regression check on bar `m+1` with NaN rejection. |
| `evaluateRob4Gate` | **public** | `L392` | `12` | `(baseNotes, specNotes, barStartSec, barEndSec, vObsBar, weights, hotDb, multiBasis, cqtCfg,...` | Evaluate all 4 Frozen-Nuisance ROB gates (`G1`..`G4`) and return `(verdict, carryOutSpec)`. |
| `_cloneNotes` | internal | `L439` | `2` | `(notes) -> list[NoteEvent]` | - |
| `_initialCarryScale` | internal | `L443` | `3` | `(baseNotes, barStartSec, vObsBar, weights, multiBasis, cqtCfg, hallProfile, frozenState, tpl...` | - |
| `runCycleSafeRobBar` | **public** | `L458` | `9` | `(baseNotes, candidateGenerator, barStartSec, barEndSec, vObsBar, weights, hotDb, multiBasis,...` | Cycle-safe speculative bar loop (`R_max <= 3`, `seenHashes`, cumulative `deltaJRob`, & updated `carryOut`). |

### `engine/synthesis/DualClockBus.py`

> WP3: Dual-Clock Von Neumann Single-Bus (`I/2` Krasnoselskii-Mann Damped Exchange + Acoustic Forward Transfer Operator H_{hall,EQ,codec}).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_PUBLIC_EXPORTS` | `L19` | `{'BUS_NOTE_FEAT_DIM': ('engine.synthesis.BusModels', 'BUS_NOTE_FEAT_DIM'), 'BUS_NOTE_FEAT_NAMES': ('engine.synthesis.BusModels', 'BUS_NOTE_FEAT_NAMES'), 'BusBarTrace': ('engine.synthesis.BusModels', 'BusBarTrace'), 'D...` |
| `_LEGACY_HELPER_EXPORTS` | `L43` | `{'_solveInnerKrasnoselskiiMann': ('engine.synthesis.BusInnerSolver', '_solveInnerKrasnoselskiiMann')}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__getattr__` | internal | `L50` | `3` | `(name) -> Any` | - |
| `__dir__` | internal | `L60` | `1` | `() -> list[str]` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [37. Sphere Emotional Manifold](37-Sphere-Emotional-Manifold.md) | Next: [39. Bus Inner Krasnoselskii-Mann Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md)
