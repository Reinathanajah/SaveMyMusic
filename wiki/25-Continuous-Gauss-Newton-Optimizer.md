# 25. Continuous Gauss-Newton Acoustic Optimizer

> Bounded continuous refinement of note velocities and timing against MuseSounds templates in `GaussNewtonSolver.py`.

## Continuous Residual Minimization

Discrete symbolic transcription quantizes velocities and timing coarsely. `engine/spectral/GaussNewtonSolver.py` performs bounded damped **Gauss-Newton** optimization directly over the continuous acoustic residual against `HotSpectralDB` and calibrated `MultiDynamicBasis` templates:

$$
\min_{\theta} \; \frac{1}{2} \left\| W_f \odot \left(V_{\text{obs}} - \hat{V}(\theta)\right) \right\|_F^2 + \frac{\mu}{2} \|\theta - \theta_0\|_2^2
$$

where:
- $\theta$ parameterizes per-note gain/velocity scaling and micro-timing alignment within safe musical bounds,
- $W_f$ applies the empirical codec weighting vector $w_{\text{emp}}(f)$ from `CodecProfile.py`,
- Tikhonov damping $\mu$ prevents overfitting to reverberant room noise or uncalibrated transient artifacts.

## Safety & Reporting

Every Gauss-Newton pass emits `GaussNewtonReport` (`objectiveBefore`, `objectiveAfter`, `iterations`, `notesAdjusted`) and enforces strict monotonic non-regression: if an update fails to reduce the weighted CQT objective, the bar retains its baseline parameters cleanly.

## Mathematical Formulations & Levenberg-Marquardt Gauss-Newton Solver

`GaussNewtonSolver.py` refines continuous **note onset offsets** `delta_t` and **log-amplitudes** `a_j` by minimizing the **weighted spectral residual** `r(theta) = W^{1/2} (V_obs - V_hat(theta))` via **damped Gauss-Newton normal equations**:

$$
\big(J(\theta)^\top W J(\theta) + \mu I\big)\, \Delta\theta = -J(\theta)^\top W r(\theta), \qquad \theta^{(k+1)} = \theta^{(k)} + \alpha_k \Delta\theta
$$

- **Trust-Region Bound**: Backtracking line search guarantees **strict residual descent** `||r(theta^(k+1))||_2 <= ||r(theta^(k))||_2` while clamping onset shifts within `|delta_t| <= maxShiftSec`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `1` module(s) (`GaussNewtonSolver.py`)
- **Graphify Community Membership**: `Community 53`, `Community 112`
- **Live AST Footprint**: `10` Graphify symbol nodes, `88` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_spectral_EigenNewton_py["EigenNewton.py (10)"]
    UP_engine_spectral_EigenModels_py["EigenModels.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_GaussNewtonSolver_py["GaussNewtonSolver.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (8)"]
    DN_engine_Config_py["Config.py (7)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (6)"]
    DN_engine_synthesis_SphereManifold_py["SphereManifold.py (3)"]
  end
  UP_engine_spectral_EigenNewton_py --> OW_engine_spectral_GaussNewtonSolver_py
  UP_engine_spectral_EigenModels_py --> OW_engine_spectral_GaussNewtonSolver_py
  OW_engine_spectral_GaussNewtonSolver_py --> DN_engine_Schema_py
  OW_engine_spectral_GaussNewtonSolver_py --> DN_engine_Config_py
  OW_engine_spectral_GaussNewtonSolver_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_spectral_GaussNewtonSolver_py --> DN_engine_synthesis_SphereManifold_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/spectral/EigenNewton.py` | `10` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/EigenModels.py` | `3` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `8` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `7` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/DeTailStore.py` | `6` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/synthesis/SphereManifold.py` | `3` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |

### Verifying Test Suites (`tests/`)

- **Indirectly verified**: exercised via end-to-end pipeline suites (`test_export_roundtrip.py`, `test_stage3b_heatmap_and_ensemble.py`, `test_wp1_stateless_dual_sphere.py`).

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/GaussNewtonSolver.py` | `engine.spectral.GaussNewtonSolver` | `288` | `7` | `C112` | `88` | `0` | `1` | `2` / `5` |

### `engine/spectral/GaussNewtonSolver.py`

#### Classes & Complete Data Contracts

##### `GaussNewtonAcousticSolution(CamelModel)` (`L14`) — Result of local Inner Continuous Gauss-Newton (TRF) acoustic alignment.

| Field | Type | Default |
|---|---|---|
| `alphaDry` | `float` | `-` |
| `betaWet` | `float` | `-` |
| `lowShelfDb` | `float` | `-` |
| `midGainDb` | `float` | `-` |
| `trebleShelfDb` | `float` | `-` |
| `velocityGamma` | `float` | `-` |
| `objectiveBefore` | `float` | `-` |
| `objectiveAfter` | `float` | `-` |
| `relativeImprovementPct` | `float` | `-` |
| `iterations` | `int` | `-` |
| `converged` | `bool` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_cqt3bandEqCurve` | internal | `L30` | `1` | `(cqtFreqsHz, lowDb, midDb, trebleDb) -> np.ndarray` | Smooth differentiable 3-band EQ magnitude response across CQT frequency bins (264 bins, A0..C8). |
| `optimizeContinuousAcousticsGaussNewton` | **public** | `L46` | `5` | `(vObs, vSynDry, vSynWet, cqtFreqsHz, codecWeights, maxTimeSamples) -> GaussNewtonAcousticSol...` | Inner Continuous Gauss-Newton (Trust-Region Reflective Nonlinear Least Squares) Optimizer: |
| `applyGaussNewtonToMixTarget` | **public** | `L156` | `1` | `(mix, gn) -> VirtualAcousticMixTarget` | Fuse continuous Gauss-Newton optimal EQ & wet/dry balance into the MuseScore Mix Target. |
| `_paintNoteIntoMultiBasis` | internal | `L176` | `7` | `(n, multiBasis, hDryByD, hTailByD, nFrames, fsec) -> None` | - |
| `_projectMultiDynamicBasis` | internal | `L207` | `5` | `(notes, vObs, multiBasis, cqtCfg) -> tuple[np.ndarray, np.ndarray]` | - |
| `_projectSingleBasis` | internal | `L231` | `7` | `(notes, vObs, wSustain, wTail, keys, cqtCfg) -> tuple[np.ndarray, np.ndarray]` | - |
| `_fastProjectGraphBasis` | internal | `L273` | `3` | `(notes, vObs, wSustain, wTail, keys, cqtCfg, multiBasis) -> tuple[np.ndarray, np.ndarray]` | Fast `float64` CQT forward projection using 3-dynamic (`p`, `mf`, `f`) velocity-interpolated calibrated MuseSounds De-Tail basis template... |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [24. Hot Float64 Spectral DB](24-Hot-Float64-Spectral-DB.md) | Next: [26. Eigen Anomalies & Dual-Band Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md)
