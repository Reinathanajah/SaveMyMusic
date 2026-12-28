# 39. Bus Inner Krasnoselskii-Mann (I/2) Fixed-Point Solver

> Contractive non-oscillatory inner fixed-point solver (`BusInnerSolver.py`) executing in under 50 ms/bar on CPU.

## Why Krasnoselskii-Mann Damping ($\lambda = 0.5$)?

Undamped Gauss-Seidel or alternating projection updates ($\lambda = 1.0$) on overlapping polyphonic templates can oscillate between competing chord voicings or shared harmonics. `engine/synthesis/BusInnerSolver.py` applies a **Krasnoselskii-Mann averaged fixed-point operator**:

$$
x^{(k+1)} = (1 - \lambda) x^{(k)} + \lambda T\!\left(x^{(k)}\right), \quad \lambda \in (0, 1), \text{ default } \lambda = 0.5
$$

By the Krasnoselskii-Mann fixed-point theorem for nonexpansive operators $T$, half-averaging ($I/2$) guarantees **asymptotic regularity** $\|x^{(k+1)} - x^{(k)}\| \to 0$ and eliminates 2-cycle oscillation on densely voiced piano chords and reverberant passages.

## Performance & Convergence Guarantees

- Operates strictly on precomputed `HotSpectralDB` float64 slices and unit templates in RAM (`< 50 ms/bar` on CPU).
- Clean bars whose initial weighted CQT residual already sits below `cleanFreezeResidual` are frozen immediately (`0` inner iterations), focusing CPU budget exclusively on dirty bars.

## Mathematical Formulations & Krasnoselskii-Mann `I/2` Fixed-Point Solver

`BusInnerSolver.py` solves the per-bar continuous amplitude state vector `s in R_+^N` using **Krasnoselskii-Mann `I/2` averaged non-expansive iteration** (`dampingLambda = 0.5`), guaranteeing **strict monotonic convergence** (`monotonicBarsRatio = 1.0`) without undamped oscillation:

$$
\mathbf{s}^{(k+1)} = (1 - \lambda)\, \mathbf{s}^{(k)} + \lambda \, \Pi_{[0, s_{\max}]}\!\Big( \mathbf{s}^{(k)} - \gamma \nabla_{\mathbf{s}} \mathcal{L}_m(\mathbf{s}^{(k)}) \Big), \qquad \lambda = \frac{1}{2}
$$

- **Physical Bus Telemetry (`BusFeatureExtract.py`)**: Extracts `BUS_NOTE_FEAT_DIM` finite per-note physical features (polar coherence, nominal residual drop, dry/hall attribution ratio, and `soft_keep_prob` in `[0, 1]`) for every bar.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `3` module(s) (`BusFeatureExtract.py, BusGramSolver.py, BusInnerSolver.py`)
- **Graphify Community Membership**: `Community 14`, `Community 17`, `Community 46`, `Community 56`, `Community 101`
- **Live AST Footprint**: `26` Graphify symbol nodes, `388` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (6)"]
    UP_engine_synthesis_BusDiscreteRefiner_py["BusDiscreteRefiner.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_BusFeatureExtract_py["BusFeatureExtract.py"]
    OW_engine_synthesis_BusGramSolver_py["BusGramSolver.py"]
    OW_engine_synthesis_BusInnerSolver_py["BusInnerSolver.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_synthesis_BusModels_py["BusModels.py (44)"]
    DN_engine_synthesis_BusPhysics_py["BusPhysics.py (38)"]
    DN_engine_Config_py["Config.py (16)"]
    DN_engine_Schema_py["Schema.py (16)"]
    DN_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (12)"]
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
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_Config_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_spectral_HotSpectralDB_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusOuterLoop.py` | `6` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `3` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusModels.py` | `44` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusPhysics.py` | `38` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/Config.py` | `16` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/Schema.py` | `16` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/spectral/HotSpectralDB.py` | `12` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/ingress/HallReverb.py` | `10` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/calibration/DeTailBasis.py` | `6` | [01-Architecture-Overview](01-Architecture-Overview.md) |
| `engine/synthesis/BusOuterLoop.py` | `5` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/SchemaBase.py` | `3` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ingress/CodecProfile.py` | `3` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/synthesis/BusMissingNoteRecovery.py` | `3` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusRobGate.py` | `3` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/calibration/DeTailStore.py` | `2` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `2` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_bus_feature_extract_unit.py` | `16` |
| `tests/test_bus_inner_solver_unit.py` | `10` |
| `tests/test_bus_discrete_refiner_unit.py` | `4` |
| `tests/test_synthesis_lazy_exports.py` | `4` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/BusFeatureExtract.py` | `engine.synthesis.BusFeatureExtract` | `305` | `14` | `C46` | `126` | `0` | `0` | `4` / `4` |
| `engine/synthesis/BusGramSolver.py` | `engine.synthesis.BusGramSolver` | `218` | `11` | `C14` | `86` | `0` | `0` | `0` / `7` |
| `engine/synthesis/BusInnerSolver.py` | `engine.synthesis.BusInnerSolver` | `337` | `12` | `C101` | `176` | `0` | `0` | `2` / `7` |

### `engine/synthesis/BusFeatureExtract.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_mapNoteIndicesToBars` | internal | `L33` | `12` | `(notes, barBounds) -> tuple[dict[int, list[int]], dict[int, list[int]], np.ndarray]` | Map non-advisory note indices to onset bars and cross-bar active bars. |
| `_computeGaugeScale` | internal | `L58` | `5` | `(solve, yW, vCarryW) -> float` | Compute dimensionless bilinear gauge normalization factor `\\|\\|a,b\\|\\| / \\|\\|a_nom,b_nom\\|\\|`. |
| `_bassSteadyCombLift` | internal | `L68` | `11` | `(hotDb, midiPitch, onsetSec, offsetSec) -> float` | - |
| `_fillBarNoteFeatures` | internal | `L90` | `14` | `(feats, notes, idxs, bS, f0G, vObsBar, solve, dResBar, hotDb, cqtCfg, weights, tuningCents,...` | Populate `[N, 6]` codec-weighted, tuning-aligned, gauge-invariant Bus note features for one bar. |
| `extractBusNoteFeatures` | **public** | `L164` | `1` | `(notes, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, codecProfile, empiricalWeights, c...` | - |
| `extractBusNoteFeatures` | **public** | `L180` | `1` | `(notes, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, codecProfile, empiricalWeights, c...` | - |
| `extractBusNoteFeatures` | **public** | `L196` | `11` | `(notes, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, codecProfile, empiricalWeights, c...` | Stateless Bus feature extractor returning `(busFeats [N, 6] float32, report[, noteValidMask])`: |
| `computeBusSelfSupervisedTargets` | **public** | `L266` | `3` | `(notes, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, codecProfile, empiricalWeights, c...` | Physics-derived self-supervised acoustic consistency targets with explicit `note_valid_mask`. |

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
| `_validateSpectralInputs` | internal | `L43` | `7` | `(vObsBar, weights, carryIn, calCurve) -> tuple[int, int]` | Validate `[F, T]` observation and `[F]` vectors for shape parity and finiteness. |
| `_solveInnerKrasnoselskiiMann` | internal | `L64` | `4` | `(barNotes, barStartSec, vObsBar, carryVecIn, weights, calGainCurve, multiBasis, cqtCfg, hall...` | Core Inner Fast Bus solver implementing Krasnoselskii-Mann `I/2` fixed-point exchange. |
| `_maybeApplyEqTilt` | internal | `L103` | `8` | `(solve, barNotes, barStartSec, vObsBar, carryIn, weights, calCurve, multiBasis, cqtCfg, hall...` | Optional 1-DOF smooth acoustic EQ tilt fit (computes hall decay & carryover once). |
| `_computeGaugeScale` | internal | `L149` | `6` | `(solve) -> float` | Normalize bilinear `(k*s, alpha/k, beta/k)` gauge drift back to nominal `s == 1.0`. |
| `captureFrozenBarNuisance` | **public** | `L160` | `6` | `(measureNumber, barStartSec, barEndSec, solve, carryIn, calGainCurve, baselineJRob) -> Froze...` | Snapshot gauge-normalized Pass-1 frozen nuisance scalars `(alpha0, beta0, gamma0, eq0, diag_0)`. |
| `_notesDiffer` | internal | `L198` | `3` | `(baseNotes, candNotes) -> bool` | - |
| `_runDirtyRefinementWithRob` | internal | `L202` | `7` | `(barNotes, solve, measureNumber, barStartSec, barEndSec, f0G, vObsBar, hotDb, carryIn, weigh...` | Run dirty-bar discrete refinement gated by 4-Gate Frozen-Nuisance ROB with atomic rollback. |
| `_sliceValidatedBarObs` | internal | `L252` | `7` | `(hotDb, barStartSec, barEndSec, fsec) -> tuple[int, np.ndarray]` | Validate bar time bounds and slice `[F, T_bar]` from `hotDb.vCqt`. |
| `runInnerFastBusBar` | **public** | `L268` | `12` | `(barNotes, measureNumber, barStartSec, barEndSec, hotDb, multiBasis, cqtCfg, hallProfile, we...` | Execute the complete Inner Fast Bus (`I/2` Krasnoselskii-Mann continuous exchange + clean-bar freeze + dirty-bar polar/transient-gated re... |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [38. Dual-Clock Bus Architecture & Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) | Next: [40. Bus Discrete Refiner & Note Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md)
