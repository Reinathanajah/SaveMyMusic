# 39. Bus Inner Krasnoselskii-Mann (`I/2`) Solver, Gram Blocks & Bus Feature Extract

> Contractive inner fixed-point solver (`BusInnerSolver.py`), Gram-block normal solver (`BusGramSolver.py`), and per-note physical bus telemetry + self-supervised targets (`BusFeatureExtract.py`).

## Three-Module Fast Inner Clock Stack

1. **`engine/synthesis/BusGramSolver.py`**: Constructs weighted Gram blocks (`_buildGramBlocks`) and executes averaged Krasnoselskii-Mann `I/2` steps (`_kmGramStep`) guaranteeing non-oscillatory descent (`monotonicBarsRatio = 1.0`).
2. **`engine/synthesis/BusInnerSolver.py`**: Orchestrates `runInnerFastBusBar`, optional 1-DOF smooth EQ tilt (`_maybeApplyEqTilt`), and Pass-1 frozen nuisance capture (`captureFrozenBarNuisance`) for `StateTensor.busBaseline`.
3. **`engine/synthesis/BusFeatureExtract.py`**: Extracts `BUS_NOTE_FEAT_DIM` physical features per note (including `HotSpectralDB.pitchSteadyMagH1` steady-state bass comb lift for `MIDI 21..53`, `P4D-22`) and self-supervised keep/prune targets (`computeBusSelfSupervisedTargets`) ready for Domain-1 bidirectional GPU coupling (`B-H4`).

## Mathematical Formulations & Krasnoselskii-Mann `I/2` Gram Solver + Physical Bus Features

`BusInnerSolver.py` and `BusGramSolver.py` solve the per-bar continuous amplitude state vector `s in R_+^N` via **Gram-block Krasnoselskii-Mann `I/2` averaged non-expansive iteration** (`dampingLambda = 0.5`), guaranteeing strict monotonic convergence (`monotonicBarsRatio = 1.0`) without 2-cycle oscillation:

$$
\mathbf{s}^{(k+1)} = (1 - \lambda)\, \mathbf{s}^{(k)} + \lambda \, \Pi_{[0, s_{\max}]}\!\Big( \mathbf{s}^{(k)} - \gamma \nabla_{\mathbf{s}} \mathcal{L}_m(\mathbf{s}^{(k)}) \Big), \qquad \lambda = \frac{1}{2}
$$

- **Physical Bus Telemetry (`BusFeatureExtract.py`, `P4D-22`)**: Extracts `BUS_NOTE_FEAT_DIM` finite per-note physical features including `HotSpectralDB.pitchSteadyMagH1` steady-state bass comb lift (`MIDI 21..53`), nominal residual drop, dry/hall attribution ratio, and self-supervised `soft_keep_prob in [0, 1]` targets for Stage-2/3 GPU coupling (`B-H4`).

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `3` module(s) (`BusFeatureExtract.py, BusGramSolver.py, BusInnerSolver.py`)
- **Graphify Community Membership**: `Community 6`, `Community 11`, `Community 31`, `Community 197`
- **Live AST Footprint**: `31` Graphify symbol nodes, `454` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (11)"]
    UP_engine_synthesis_BusDiscreteRefiner_py["BusDiscreteRefiner.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_BusFeatureExtract_py["BusFeatureExtract.py"]
    OW_engine_synthesis_BusGramSolver_py["BusGramSolver.py"]
    OW_engine_synthesis_BusInnerSolver_py["BusInnerSolver.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_synthesis_BusModels_py["BusModels.py (45)"]
    DN_engine_synthesis_BusPhysics_py["BusPhysics.py (41)"]
    DN_engine_Config_py["Config.py (21)"]
    DN_engine_Schema_py["Schema.py (19)"]
    DN_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (16)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (10)"]
  end
  OW_engine_synthesis_BusFeatureExtract_py --> DN_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusFeatureExtract_py --> DN_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusFeatureExtract_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_synthesis_BusFeatureExtract_py --> DN_engine_Config_py
  OW_engine_synthesis_BusFeatureExtract_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusFeatureExtract_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_BusInnerSolver_py --> OW_engine_synthesis_BusGramSolver_py
  UP_engine_synthesis_BusDiscreteRefiner_py --> OW_engine_synthesis_BusGramSolver_py
  OW_engine_synthesis_BusGramSolver_py --> DN_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusGramSolver_py --> DN_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_synthesis_BusInnerSolver_py
  OW_engine_synthesis_BusFeatureExtract_py --> OW_engine_synthesis_BusInnerSolver_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_Config_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_spectral_HotSpectralDB_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusOuterLoop.py` | `11` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `3` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusModels.py` | `45` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusPhysics.py` | `41` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/Config.py` | `21` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/Schema.py` | `19` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/spectral/HotSpectralDB.py` | `16` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/ingress/HallReverb.py` | `10` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/calibration/DeTailBasis.py` | `6` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/synthesis/BusOuterLoop.py` | `5` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusMissingNoteRecovery.py` | `4` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/SchemaBase.py` | `3` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ingress/CodecProfile.py` | `3` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/synthesis/BusRobGate.py` | `3` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/calibration/DeTailStore.py` | `2` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `2` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_bus_feature_extract_unit.py` | `16` |
| `tests/test_bus_inner_solver_unit.py` | `10` |
| `tests/test_w1_foundation_and_physics_parity.py` | `6` |
| `tests/test_w4d2_11_monotonic_bus_and_dag.py` | `6` |
| `tests/test_bus_discrete_refiner_unit.py` | `4` |
| `tests/test_synthesis_lazy_exports.py` | `4` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/BusFeatureExtract.py` | `engine.synthesis.BusFeatureExtract` | `377` | `14` | `C197` | `161` | `0` | `0` | `5` / `6` |
| `engine/synthesis/BusGramSolver.py` | `engine.synthesis.BusGramSolver` | `218` | `11` | `C31` | `86` | `0` | `0` | `0` / `7` |
| `engine/synthesis/BusInnerSolver.py` | `engine.synthesis.BusInnerSolver` | `370` | `15` | `C31` | `207` | `0` | `0` | `4` / `7` |

### `engine/synthesis/BusFeatureExtract.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_mapNoteIndicesToBars` | internal | `L33` | `12` | `(notes, barBounds) -> tuple[dict[int, list[int]], dict[int, list[int]], np.ndarray]` | Map non-advisory note indices to onset bars and cross-bar active bars. |
| `_computeGaugeScale` | internal | `L58` | `5` | `(solve, yW, vCarryW) -> float` | Compute dimensionless bilinear gauge normalization factor `\\|\\|a,b\\|\\| / \\|\\|a_nom,b_nom\\|\\|`. |
| `_bassSteadyCombLift` | internal | `L68` | `12` | `(hotDb, midiPitch, onsetSec, offsetSec) -> float` | - |
| `_fillBarNoteFeatures` | internal | `L93` | `14` | `(feats, notes, idxs, bS, f0G, vObsBar, solve, dResBar, hotDb, cqtCfg, weights, tuningCents,...` | Populate `[N, 6]` codec-weighted, tuning-aligned, gauge-invariant Bus note features for one bar. |
| `extractBusNoteFeatures` | **public** | `L167` | `1` | `(notes, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, codecProfile, empiricalWeights, c...` | - |
| `extractBusNoteFeatures` | **public** | `L183` | `1` | `(notes, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, codecProfile, empiricalWeights, c...` | - |
| `extractBusNoteFeatures` | **public** | `L199` | `11` | `(notes, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, codecProfile, empiricalWeights, c...` | Stateless Bus feature extractor returning `(busFeats [N, 6] float32, report[, noteValidMask])`: |
| `computeBusSelfSupervisedTargets` | **public** | `L269` | `3` | `(notes, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, codecProfile, empiricalWeights, c...` | Physics-derived self-supervised acoustic consistency targets with explicit `note_valid_mask`. |
| `_findBaselineBarForTime` | internal | `L311` | `4` | `(onsetSec, orderedBars) -> Any \| None` | - |
| `_scoreOneCandidateRow` | internal | `L320` | `6` | `(n, bn, hotDb, cqtCfg, wVec, binShift, archetype, isExist) -> tuple[float, float, float, flo...` | - |
| `extractBusCandidateGridFeatures` | **public** | `L346` | `12` | `(candidates, busBaseline, hotDb, cqtCfg, weights, tuningCents, archetype, existingNoteKeys)...` | Zero-re-solve `[M, 6]` float32 candidate features from Wave-3 `busBaseline` over `<= 140 ms` attack windows. |

### `engine/synthesis/BusGramSolver.py`

> Gram-domain Krasnoselskii-Mann `I/2` solver helpers shared by `BusInnerSolver` & `BusDiscreteRefiner`.

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_emptyBarResult` | internal | `L21` | `1` | `(fac, yW, vCarryW, vCarryRaw, gainCurve, gammaF, eqTiltDb) -> _InnerSolveResult` | - |
| `_kmGramStep` | internal | `L43` | `6` | `(sK, qMat, cVec, lam, opGamma, sMax, sMin) -> np.ndarray \| None` | One Jacobi-preconditioned Krasnoselskii-Mann `I/2` step, or None on zero curvature. |
| `_buildGramBlocks` | internal | `L69` | `2` | `(fac, vCarryW, carryNorm2) -> Any` | - |
| `_countSignFlips` | internal | `L88` | `2` | `(delta, prevDelta) -> int` | - |
| `_acceptKmTrial` | internal | `L95` | `4` | `(sK, sNext, resCur, lam, evalFn) -> tuple[bool, np.ndarray, float, float, float, float]` | Evaluate trial `sNext` with midpoint backtracking when `lam <= 0.55`. |
| `_solveFromFactors` | internal | `L113` | `11` | `(fac, yW, vCarryW, vCarryRaw, gainCurve, gammaF, config, eqTiltDb, materializeSpec) -> _Inne...` | Pure Gram-domain Krasnoselskii-Mann `I/2` solver over prebuilt `_BarAcousticFactors`. |
| `_solveFactorsLocal` | internal | `L194` | `2` | `(fac, yW, vCarryW, vCarryRaw, gainCurve, gammaF, config, eqTiltDb) -> _InnerSolveResult` | Gram-domain KM solver delegating to `_solveFromFactors` (enforces `lNorm` Banach contraction). |

### `engine/synthesis/BusInnerSolver.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `extractBusRuntimeGuards` | **public** | `L37` | `15` | `(stateTensor) -> tuple[dict[tuple[int, int], float] \| None, float, float, str, dict[int, li...` | Extract calibrated S0 map, calibration params, archetype, and DNA sibling probes from StateTensor. |
| `buildNextBarContextFromBaseline` | **public** | `L59` | `6` | `(nextM, nextBounds, barNotesInit, hotDb, cqtCfg, stateTensor) -> tuple[list[NoteEvent], np.n...` | Build Gate-G4 next-bar context from Wave-3 Pass-1 `StateTensor.busBaseline`. |
| `_validateSpectralInputs` | internal | `L83` | `7` | `(vObsBar, weights, carryIn, calCurve) -> tuple[int, int]` | Validate `[F, T]` observation and `[F]` vectors for shape parity and finiteness. |
| `_solveInnerKrasnoselskiiMann` | internal | `L104` | `4` | `(barNotes, barStartSec, vObsBar, carryVecIn, weights, calGainCurve, multiBasis, cqtCfg, hall...` | Core Inner Fast Bus solver implementing Krasnoselskii-Mann `I/2` fixed-point exchange. |
| `_maybeApplyEqTilt` | internal | `L143` | `8` | `(solve, barNotes, barStartSec, vObsBar, carryIn, weights, calCurve, multiBasis, cqtCfg, hall...` | Optional 1-DOF smooth acoustic EQ tilt fit (computes hall decay & carryover once). |
| `_computeGaugeScale` | internal | `L189` | `6` | `(solve) -> float` | Normalize bilinear `(k*s, alpha/k, beta/k)` gauge drift back to nominal `s == 1.0`. |
| `captureFrozenBarNuisance` | **public** | `L200` | `14` | `(measureNumber, barStartSec, barEndSec, solve, carryIn, calGainCurve, baselineJRob, vObsBar)...` | Snapshot gauge-normalized Pass-1 frozen nuisance scalars with observation-floored `diag_0 >= 1` on surplus bins. |
| `_notesDiffer` | internal | `L245` | `3` | `(baseNotes, candNotes) -> bool` | - |
| `_runDirtyRefinementWithRob` | internal | `L249` | `7` | `(barNotes, solve, measureNumber, barStartSec, barEndSec, f0G, vObsBar, hotDb, carryIn, weigh...` | Run dirty-bar discrete refinement gated by 4-Gate Frozen-Nuisance ROB with atomic rollback. |
| `_sliceValidatedBarObs` | internal | `L290` | `7` | `(hotDb, barStartSec, barEndSec, fsec) -> tuple[int, np.ndarray]` | Validate bar time bounds and slice `[F, T_bar]` from `hotDb.vCqt`. |
| `runInnerFastBusBar` | **public** | `L306` | `12` | `(barNotes, measureNumber, barStartSec, barEndSec, hotDb, multiBasis, cqtCfg, hallProfile, we...` | Execute the complete Inner Fast Bus (`I/2` Krasnoselskii-Mann continuous exchange + clean-bar freeze + dirty-bar polar/transient-gated re... |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [38. Dual-Clock Bus Architecture & Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) | Next: [40. Bus Discrete Refiner & Note Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md)
