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

`GaussNewtonSolver.py` refines continuous **acoustic mix parameters**, **3-band EQ tilt**, and **causal hall RT60** by minimizing the **weighted spectral residual** `r(theta) = W^{1/2}(V_obs - V_hat(theta))` via **damped Gauss-Newton normal equations**:

$$
\big(J(\theta)^\top W J(\theta) + \mu I\big)\, \Delta\theta = -J(\theta)^\top W r(\theta), \qquad \theta^{(k+1)} = \theta^{(k)} + \alpha_k \Delta\theta
$$

- **Trust-Region Bound**: Backtracking line search guarantees strict residual descent `||r(theta^(k+1))||_2 <= ||r(theta^(k))||_2` over finite positive-power spectral envelopes.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `1` module(s) (`GaussNewtonSolver.py`)
- **Graphify Community Membership**: `Community 10`
- **Live AST Footprint**: `20` Graphify symbol nodes, `197` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_spectral_EigenNewton_py["EigenNewton.py (8)"]
    UP_engine_export_MuseScoreAdapter_py["MuseScoreAdapter.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_GaussNewtonSolver_py["GaussNewtonSolver.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Config_py["Config.py (7)"]
    DN_engine_Schema_py["Schema.py (7)"]
    DN_engine_spectral_EigenModels_py["EigenModels.py (6)"]
    DN_engine_calibration_DeTailBasis_py["DeTailBasis.py (3)"]
    DN_engine_synthesis_SphereManifold_py["SphereManifold.py (3)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (1)"]
  end
  UP_engine_spectral_EigenNewton_py --> OW_engine_spectral_GaussNewtonSolver_py
  UP_engine_export_MuseScoreAdapter_py --> OW_engine_spectral_GaussNewtonSolver_py
  OW_engine_spectral_GaussNewtonSolver_py --> DN_engine_Config_py
  OW_engine_spectral_GaussNewtonSolver_py --> DN_engine_Schema_py
  OW_engine_spectral_GaussNewtonSolver_py --> DN_engine_spectral_EigenModels_py
  OW_engine_spectral_GaussNewtonSolver_py --> DN_engine_synthesis_SphereManifold_py
  OW_engine_spectral_GaussNewtonSolver_py --> DN_engine_calibration_DeTailBasis_py
  OW_engine_spectral_GaussNewtonSolver_py --> DN_engine_calibration_DeTailStore_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/spectral/EigenNewton.py` | `8` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/export/MuseScoreAdapter.py` | `3` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Config.py` | `7` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/Schema.py` | `7` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/spectral/EigenModels.py` | `6` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/calibration/DeTailBasis.py` | `3` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/synthesis/SphereManifold.py` | `3` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |
| `engine/calibration/DeTailStore.py` | `1` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_gauss_newton_unit.py` | `23` |
| `tests/test_cp4b_core_acoustics_unit.py` | `5` |
| `tests/test_musescore_adapter_unit.py` | `3` |
| `tests/test_w4d2_07_spectral_and_articulation.py` | `3` |
| `tests/test_eigen_models_unit.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/GaussNewtonSolver.py` | `engine.spectral.GaussNewtonSolver` | `434` | `14` | `C10` | `197` | `1` | `0` | `2` / `16` |

### `engine/spectral/GaussNewtonSolver.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MIX_GAMMA_EPS` | `L15` | `0.0001` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_mixPowerSafe` | internal | `L18` | `1` | `(mix, gamma) -> np.ndarray` | Smooth eps-floored power `(max(0, mix) + eps)**gamma - eps**gamma` avoiding Jacobian singularity for gamma < 1. |
| `_resolveEffectiveHallRt60` | internal | `L24` | `8` | `(hallProfile, defaultRt60) -> float` | - |
| `_causalHallTail` | internal | `L38` | `4` | `(vDry, fsec, rt60Sec) -> np.ndarray` | Strictly causal 1-frame-delayed exponential hall reverberation tail parameterized by RT60. |
| `_cqt3bandEqCurve` | internal | `L47` | `1` | `(cqtFreqsHz, lowDb, midDb, trebleDb) -> np.ndarray` | Smooth differentiable 3-band EQ magnitude response across CQT frequency bins. |
| `_blockAverageTime` | internal | `L63` | `3` | `(mat, maxTimeSamples) -> np.ndarray` | Downsample `[F, T]` along time into `<= maxTimeSamples` blocks while preserving trailing frames. |
| `_stratifiedSubsampleIndices` | internal | `L78` | `4` | `(vObs, maxTimeSamples) -> np.ndarray` | Select native-rate 50% onset-flux + 50% uniform sustain frame indices avoiding Jensen block bias. |
| `_sanitizeNonNeg2d` | internal | `L98` | `1` | `(mat, nBins, tLen) -> np.ndarray` | Slice `[nBins, tLen]`, replace NaN/Inf with 0.0, and clamp negative noise to 0.0. |
| `_unconvergedSolution` | internal | `L104` | `1` | `(objVal, alphaDry) -> GaussNewtonAcousticSolution` | - |
| `_prepareGaussNewtonInputs` | internal | `L121` | `11` | `(vObs, vSynDry, vSynWet, cqtFreqsHz, codecWeights, maxTimeSamples) -> tuple[np.ndarray, np.n...` | - |
| `optimizeContinuousAcousticsGaussNewton` | **public** | `L165` | `8` | `(vObs, vSynDry, vSynWet, cqtFreqsHz, codecWeights, maxTimeSamples) -> GaussNewtonAcousticSol...` | Inner Continuous Gauss-Newton (Trust-Region Reflective Nonlinear Least Squares) Optimizer: |
| `applyGaussNewtonToMixTarget` | **public** | `L250` | `4` | `(mix, gn) -> VirtualAcousticMixTarget` | Fuse converged Gauss-Newton optimal EQ & wet/dry balance into the MuseScore Mix Target. |
| `_noteEffectiveVelocity` | internal | `L276` | `4` | `(n) -> float` | Consistent positive raw-velocity lookup across multi-basis and single-basis projections. |
| `_lookupStrictColumn` | internal | `L283` | `6` | `(keyMap, instId, pitch) -> int \| None` | Strict `(instrumentId, midiPitch)` lookup with piano LH/RH-only fallback (never hijacks orchestral timbres). |
| `_buildCausalNoteEnvelopes` | internal | `L295` | `2` | `(vel, durF, tailF, fsec, tailDecaySec) -> tuple[np.ndarray, np.ndarray \| None]` | Duration-scaled sustain decay & continuous release tail (zero release jump). |
| `_paintNoteIntoMultiBasis` | internal | `L310` | `8` | `(n, multiBasis, hDryByD, hTailByD, nFrames, fsec) -> None` | - |
| `_projectMultiDynamicBasis` | internal | `L340` | `7` | `(notes, vObs, multiBasis, cqtCfg, rt60Sec) -> tuple[np.ndarray, np.ndarray]` | - |
| `_projectSingleBasis` | internal | `L370` | `14` | `(notes, vObs, wSustain, wTail, keys, cqtCfg, rt60Sec, recs) -> tuple[np.ndarray, np.ndarray]` | - |
| `_fastProjectGraphBasis` | internal | `L417` | `3` | `(notes, vObs, wSustain, wTail, keys, cqtCfg, multiBasis, hallProfile) -> tuple[np.ndarray, n...` | Fast `float64` CQT forward projection using 3-dynamic (`p`, `mf`, `f`) velocity-interpolated calibrated MuseSounds De-Tail basis template... |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [24. Hot Float64 Spectral DB](24-Hot-Float64-Spectral-DB.md) | Next: [26. Eigen Anomalies & Dual-Band Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md)
