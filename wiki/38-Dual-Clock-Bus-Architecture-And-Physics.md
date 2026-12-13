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

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/synthesis/DualClockBus.py` | `engine.synthesis.DualClockBus` | 58 | 0 | 0 | 0 |
| `engine/synthesis/BusModels.py` | `engine.synthesis.BusModels` | 164 | 0 | 5 | 0 |
| `engine/synthesis/BusPhysics.py` | `engine.synthesis.BusPhysics` | 484 | 15 | 0 | 14 |

### `engine/synthesis/DualClockBus.py`

WP3: Dual-Clock Von Neumann Single-Bus (`I/2` Krasnoselskii-Mann Damped Exchange +

### `engine/synthesis/BusModels.py`
**Constants:** `BUS_NOTE_FEAT_DIM`

#### Classes & Data Contracts

- **`DualClockBusConfig(CamelModel)`**: Pure stateless configuration for the Dual-Clock Von Neumann Single-Bus.
  - Fields: `dampingLambda`, `operatorStepGamma`, `maxInnerIters`, `hysteresisEps`, `maxStateScale`, `dirtyBarThreshold`, `enableDiscreteRefinement`, `enableEqTilt`, `maxEqTiltDb`, `pruneStateRatioMax`, `pruneNominalDropMin`, `swapStateRatioMax`, `swapPolarCohMin`, `swapBusDropMin`, `swapNominalDropMin`, `addPolarCohMin`, `addFluxMin`, `addFluxPeakRatioMin` *(+7 more)*
- **`BusBarTrace(CamelModel)`**: Per-bar diagnostic trace of Inner Fast Bus + Outer Checkpoint Bus execution.
  - Fields: `measureNumber`, `startSec`, `endSec`, `noteCountBefore`, `noteCountAfter`, `dirty`, `frozen`, `nominalResidualBefore`, `nominalResidualAfter`, `initialResidual`, `finalResidual`, `residualHistory`, `stateSignFlips`, `itersExecuted`, `stopReason`, `alphaDry`, `betaHall`, `betaCarry` *(+9 more)*
- **`DualClockBusReport(CamelModel)`**: Aggregate report returned by `run_dual_clock_bus`.
  - Fields: `totalBars`, `dirtyBarsProcessed`, `cleanBarsFrozen`, `meanInnerMsPerBar`, `maxInnerMsPerBar`, `meanResidualBefore`, `meanResidualAfter`, `meanNominalBefore`, `meanNominalAfter`, `monotonicBarsRatio`, `totalStateSignFlips`, `outerRoundsExecuted`, `outerBarsChecked`, `outerBarsRolledBack`, `surrogateGapBefore`, `surrogateGapAfter`, `totalPruned`, `totalSwapped` *(+2 more)*
- **`_BarAcousticFactors`**: Factorized rank-1 templates & envelopes for fast BLAS Inner Bus iterations.
  - Fields: `uDry`, `uTail`, `uHall`, `uDryRaw`, `uTailRaw`, `uHallRaw`, `eDry`, `eTail`, `eHall`, `sNominal`, `noteF0`, `noteF1`, `gDd`, `gDt`, `gDh`, `gTt`, `gTh`, `gHh` *(+3 more)*
- **`_InnerSolveResult`**
  - Fields: `sFinal`, `sNominal`, `residualHistory`, `nominalResidual`, `finalResidual`, `alphaDry`, `betaHall`, `betaCarry`, `eqTiltDb`, `itersExecuted`, `stopReason`, `stateSignFlips`, `vHatUnweighted`, `vSurrDryTail`, `carryOut`, `fac`

### `engine/synthesis/BusPhysics.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [37. Sphere Emotional Manifold](37-Sphere-Emotional-Manifold.md) | Next: [39. Bus Inner Krasnoselskii-Mann Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md)
