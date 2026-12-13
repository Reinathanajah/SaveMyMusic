# 40. Bus Discrete Refiner & Guarded Missing-Note Recovery

> Strict multi-criterion deletion and missing-note addition guards in `BusDiscreteRefiner.py` and `BusMissingNoteRecovery.py`.

## Discrete Dirty-Bar Repair (`BusDiscreteRefiner.py`)

Continuous velocity updates cannot fix missing pitches or phantom ghost notes. On dirty bars exceeding `dirtyResidualThreshold`, `BusDiscreteRefiner.py` evaluates bounded discrete edits under strict physical confirmation gates:

- **Ghost-Note Pruning**: A candidate deletion is accepted ONLY when removing the note strictly improves the hall-compensated CQT residual beyond `deleteMinDrop` AND its fundamental energy shows genuine acoustic deficit.
- **Clean-Bar Freeze**: Bars below the residual threshold are never mutated, preventing over-editing of clean passages.

## Guarded Missing-Note Recovery (`BusMissingNoteRecovery.py`)

Adding notes purely from spectral surplus is dangerous in reverberant halls because decaying tails from previous bars create positive residual energy. `BusMissingNoteRecovery.py` requires **four simultaneous independent confirmations** before proposing a missing note:
1. Residual CQT objective drop exceeds `addBusDropMin` (and nominal drop exceeds `addNominalDropMin`).
2. Local onset spectral flux exceeds both `addFluxMin` and `addFluxPeakRatioMin` (rejecting smooth carry-in reverb tails with zero attack transient!).
3. Complex CQT phase coherence from `HotSpectralDB` exceeds `addPolarCohMin`.
4. Pitch falls within playable instrument bounds and is not explained by carry-in reverberation from the preceding bar.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/synthesis/BusDiscreteRefiner.py` | `engine.synthesis.BusDiscreteRefiner` | 377 | 15 | 1 | 7 |
| `engine/synthesis/BusMissingNoteRecovery.py` | `engine.synthesis.BusMissingNoteRecovery` | 323 | 14 | 0 | 10 |

### `engine/synthesis/BusDiscreteRefiner.py`
#### Classes & Data Contracts

- **`_RefineContext`**
  - Fields: `barStartSec`, `barEndSec`, `barF0Global`, `vObsBar`, `hotDb`, `carryVecIn`, `weights`, `calGainCurve`, `multiBasis`, `cqtCfg`, `hallProfile`, `config`, `eqTilt`, `gammaF`, `gainCurve`, `yW`, `vCarryRaw`, `vCarryW` *(+1 more)*
  - Methods: `F()`, `tBar()`, `fsec()`, `ensureMaterialized(resObj)`, `localWindowResidual(vHatMat, f0L, f1L, bLo, bHi)`, `nominalVHat(resObj)`, `evalCandidate(candNotes)`

### `engine/synthesis/BusMissingNoteRecovery.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [39. Bus Inner Krasnoselskii-Mann Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) | Next: [41. Bus Outer MS4 Loop & Residual Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md)
