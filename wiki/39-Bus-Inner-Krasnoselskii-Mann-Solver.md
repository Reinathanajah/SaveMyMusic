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
- **Owned Tree Nodes**: `2` module(s) (`BusFeatureExtract.py, BusInnerSolver.py`)
- **Graphify Community Membership**: `Community 10`, `Community 13`, `Community 56`
- **Live AST Footprint**: `15` Graphify symbol nodes, `230` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (8)"]
    UP_engine_synthesis_DualClockBus_py["DualClockBus.py (8)"]
    UP_engine_synthesis_BusDiscreteRefiner_py["BusDiscreteRefiner.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_BusFeatureExtract_py["BusFeatureExtract.py"]
    OW_engine_synthesis_BusInnerSolver_py["BusInnerSolver.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_synthesis_BusModels_py["BusModels.py (31)"]
    DN_engine_synthesis_BusPhysics_py["BusPhysics.py (27)"]
    DN_engine_Config_py["Config.py (15)"]
    DN_engine_Schema_py["Schema.py (11)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (9)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (9)"]
  end
  UP_engine_synthesis_DualClockBus_py --> OW_engine_synthesis_BusFeatureExtract_py
  OW_engine_synthesis_BusFeatureExtract_py --> DN_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusFeatureExtract_py --> DN_engine_Config_py
  OW_engine_synthesis_BusFeatureExtract_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusFeatureExtract_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_BusFeatureExtract_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_synthesis_BusFeatureExtract_py --> DN_engine_synthesis_BusPhysics_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_synthesis_BusInnerSolver_py
  UP_engine_synthesis_DualClockBus_py --> OW_engine_synthesis_BusInnerSolver_py
  UP_engine_synthesis_BusDiscreteRefiner_py --> OW_engine_synthesis_BusInnerSolver_py
  OW_engine_synthesis_BusFeatureExtract_py --> OW_engine_synthesis_BusInnerSolver_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_Config_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_synthesis_BusInnerSolver_py --> DN_engine_ingress_HallReverb_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusOuterLoop.py` | `8` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/DualClockBus.py` | `8` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `4` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusModels.py` | `31` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusPhysics.py` | `27` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/Config.py` | `15` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/Schema.py` | `11` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/calibration/DeTailStore.py` | `9` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/ingress/HallReverb.py` | `9` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/spectral/HotSpectralDB.py` | `4` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `4` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/ingress/CodecProfile.py` | `3` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/synthesis/BusOuterLoop.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusRobGate.py` | `3` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/spectral/EigenNewton.py` | `2` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |

### Verifying Test Suites (`tests/`)

- **Indirectly verified**: exercised via end-to-end pipeline suites (`test_export_roundtrip.py`, `test_stage3b_heatmap_and_ensemble.py`, `test_wp1_stateless_dual_sphere.py`).

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/BusFeatureExtract.py` | `engine.synthesis.BusFeatureExtract` | `149` | `7` | `C13` | `78` | `0` | `0` | `2` / `2` |
| `engine/synthesis/BusInnerSolver.py` | `engine.synthesis.BusInnerSolver` | `434` | `14` | `C10` | `152` | `0` | `0` | `2` / `6` |

### `engine/synthesis/BusFeatureExtract.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_mapNoteIndicesToBars` | internal | `L26` | `7` | `(notes, barBounds) -> dict[int, list[int]]` | - |
| `_fillBarNoteFeatures` | internal | `L40` | `2` | `(feats, notes, idxs, bS, f0G, vObsBar, solve, dResBar, hotDb, cqtCfg) -> None` | - |
| `extractBusNoteFeatures` | **public** | `L73` | `4` | `(notes, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, codecProfile, empiricalWeights, c...` | Stateless Bus feature extractor returning `(bus_feats [N, 6] float32, report)`: |
| `computeBusSelfSupervisedTargets` | **public** | `L120` | `2` | `(notes, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, codecProfile, empiricalWeights, c...` | Pure physics-derived self-supervised acoustic consistency targets with zero fake labels. |

### `engine/synthesis/BusInnerSolver.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_emptyBarResult` | internal | `L33` | `1` | `(fac, yW, vCarryW, vCarryRaw, gainCurve, gammaF, eqTiltDb) -> _InnerSolveResult` | - |
| `_kmGramStep` | internal | `L67` | `4` | `(sK, Q, cVec, lam, opGamma, sMax) -> np.ndarray \| None` | One Jacobi-preconditioned Krasnoselskii-Mann `I/2` step, or None on zero curvature. |
| `_buildGramBlocks` | internal | `L92` | `2` | `(fac, vCarryW, carryNorm2) -> Any` | - |
| `_solveFromFactors` | internal | `L111` | `14` | `(fac, yW, vCarryW, vCarryRaw, gainCurve, gammaF, config, eqTiltDb, materializeSpec) -> _Inne...` | Pure Gram-domain Krasnoselskii-Mann `I/2` solver over prebuilt `_BarAcousticFactors`. |
| `_solveInnerKrasnoselskiiMann` | internal | `L208` | `1` | `(barNotes, barStartSec, vObsBar, carryVecIn, weights, calGainCurve, multiBasis, cqtCfg, hall...` | Core Inner Fast Bus solver implementing Krasnoselskii-Mann `I/2` fixed-point exchange. |
| `_maybeApplyEqTilt` | internal | `L258` | `8` | `(solve, barNotes, barStartSec, vObsBar, carryIn, weights, calCurve, multiBasis, cqtCfg, hall...` | Optional 1-DOF smooth acoustic EQ tilt fit (reuses bar factors -> < 1 ms!). |
| `captureFrozenBarNuisance` | **public** | `L307` | `3` | `(measureNumber, barStartSec, barEndSec, solve, carryIn, calGainCurve) -> FrozenBarNuisanceState` | Snapshot Pass-1 frozen nuisance scalars `(alpha0, beta0, gamma0, eq0, diag_0)` for ROB. |
| `runInnerFastBusBar` | **public** | `L340` | `14` | `(barNotes, measureNumber, barStartSec, barEndSec, hotDb, multiBasis, cqtCfg, hallProfile, we...` | Execute the complete Inner Fast Bus (`I/2` Krasnoselskii-Mann continuous exchange + clean-bar freeze + dirty-bar polar/transient-gated re... |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [38. Dual-Clock Bus Architecture & Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) | Next: [40. Bus Discrete Refiner & Note Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md)
