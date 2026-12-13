# 25. Continuous Gauss-Newton Acoustic Optimizer

> Bounded continuous refinement of note velocities and timing against MuseSounds templates in `GaussNewtonSolver.py`.

## Continuous Residual Minimization

Discrete symbolic transcription quantizes velocities and timing coarsely. `engine/spectral/GaussNewtonSolver.py` performs bounded damped **Gauss-Newton** optimization directly over the continuous acoustic residual against `HotSpectralDB` and calibrated `MultiDynamicBasis` templates:

$$\min_{\theta} \; \frac{1}{2} \left\| W_f \odot \left(V_{\text{obs}} - \hat{V}(\theta)\right) \right\|_F^2 + \frac{\mu}{2} \|\theta - \theta_0\|_2^2$$

where:
- $\theta$ parameterizes per-note gain/velocity scaling and micro-timing alignment within safe musical bounds,
- $W_f$ applies the empirical codec weighting vector $w_{\text{emp}}(f)$ from `CodecProfile.py`,
- Tikhonov damping $\mu$ prevents overfitting to reverberant room noise or uncalibrated transient artifacts.

## Safety & Reporting

Every Gauss-Newton pass emits `GaussNewtonReport` (`objectiveBefore`, `objectiveAfter`, `iterations`, `notesAdjusted`) and enforces strict monotonic non-regression: if an update fails to reduce the weighted CQT objective, the bar retains its baseline parameters cleanly.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/spectral/GaussNewtonSolver.py` | `engine.spectral.GaussNewtonSolver` | 288 | 7 | 1 | 7 |

### `engine/spectral/GaussNewtonSolver.py`
#### Classes & Data Contracts

- **`GaussNewtonAcousticSolution(CamelModel)`**: Result of local Inner Continuous Gauss-Newton (TRF) acoustic alignment.
  - Fields: `alphaDry`, `betaWet`, `lowShelfDb`, `midGainDb`, `trebleShelfDb`, `velocityGamma`, `objectiveBefore`, `objectiveAfter`, `relativeImprovementPct`, `iterations`, `converged`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `optimizeContinuousAcousticsGaussNewton` | `(vObs, vSynDry, vSynWet, cqtFreqsHz, codecWeights, maxTimeSamples)` -> `GaussNewtonAcousticSolution` | 5 | Inner Continuous Gauss-Newton (Trust-Region Reflective Nonlinear Least Squares) Optimizer: |
| `applyGaussNewtonToMixTarget` | `(mix, gn)` -> `VirtualAcousticMixTarget` | 1 | Fuse continuous Gauss-Newton optimal EQ & wet/dry balance into the MuseScore Mix Target. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [24. Hot Float64 Spectral DB](24-Hot-Float64-Spectral-DB.md) | Next: [26. Eigen Anomalies & Dual-Band Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md)
