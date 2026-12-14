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

## Mathematical Formulations & Discrete Prune / Pitch-Swap / Add Gates

`BusDiscreteRefiner.py` and `BusMissingNoteRecovery.py` apply **strict physical verification gates** on dirty bars (`dirty = True`) to prune ghost notes, repair semitone/octave swaps, or recover missing notes **only when nominal CQT residual strictly drops**:

$$
\text{prune}(j) \iff \frac{s_j^{\text{final}}}{s_j^{\text{nom}}} \le \tau_{\text{prune}} \;\land\; \Delta r_{\text{nom}}^{(-j)} \ge \delta_{\text{prune}}
$$

$$
\text{add}(p, t) \iff \text{coh}_{\text{polar}}(p, t) \ge \tau_{\text{coh}} \;\land\; \text{flux}(p, t) \ge \tau_{\text{flux}} \;\land\; \Delta r_{\text{nom}}^{(+p)} > 0
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `2` module(s) (`BusDiscreteRefiner.py, BusMissingNoteRecovery.py`)
- **Graphify Community Membership**: `Community 56`, `Community 76`
- **Live AST Footprint**: `27` Graphify symbol nodes, `220` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_synthesis_BusInnerSolver_py["BusInnerSolver.py (3)"]
    UP_engine_synthesis_DualClockBus_py["DualClockBus.py (2)"]
    UP_engine_synthesis_BusFeatureExtract_py["BusFeatureExtract.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_BusDiscreteRefiner_py["BusDiscreteRefiner.py"]
    OW_engine_synthesis_BusMissingNoteRecovery_py["BusMissingNoteRecovery.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_synthesis_BusPhysics_py["BusPhysics.py (20)"]
    DN_engine_synthesis_BusModels_py["BusModels.py (19)"]
    DN_engine_Schema_py["Schema.py (17)"]
    DN_engine_Config_py["Config.py (5)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (4)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (4)"]
  end
  UP_engine_synthesis_BusInnerSolver_py --> OW_engine_synthesis_BusDiscreteRefiner_py
  UP_engine_synthesis_DualClockBus_py --> OW_engine_synthesis_BusDiscreteRefiner_py
  UP_engine_synthesis_BusFeatureExtract_py --> OW_engine_synthesis_BusDiscreteRefiner_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> DN_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> DN_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> DN_engine_Config_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> OW_engine_synthesis_BusMissingNoteRecovery_py
  OW_engine_synthesis_BusMissingNoteRecovery_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusMissingNoteRecovery_py --> DN_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusMissingNoteRecovery_py --> DN_engine_synthesis_BusPhysics_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusInnerSolver.py` | `3` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/DualClockBus.py` | `2` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusFeatureExtract.py` | `1` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusPhysics.py` | `20` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusModels.py` | `19` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/Schema.py` | `17` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `5` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/DeTailStore.py` | `4` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/ingress/HallReverb.py` | `4` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/synthesis/BusInnerSolver.py` | `4` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/spectral/HotSpectralDB.py` | `2` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/spectral/EigenNewton.py` | `1` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |

### Verifying Test Suites (`tests/`)

- **Indirectly verified**: exercised via end-to-end pipeline suites (`test_export_roundtrip.py`, `test_stage3b_heatmap_and_ensemble.py`, `test_wp1_stateless_dual_sphere.py`).

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/BusDiscreteRefiner.py` | `engine.synthesis.BusDiscreteRefiner` | `377` | `15` | `C56` | `143` | `0` | `1` | `0` / `7` |
| `engine/synthesis/BusMissingNoteRecovery.py` | `engine.synthesis.BusMissingNoteRecovery` | `323` | `14` | `C76` | `77` | `0` | `0` | `0` / `10` |

### `engine/synthesis/BusDiscreteRefiner.py`

#### Classes & Complete Data Contracts

##### `_RefineContext` (`L28`)

| Field | Type | Default |
|---|---|---|
| `barStartSec` | `float` | `-` |
| `barEndSec` | `float` | `-` |
| `barF0Global` | `int` | `-` |
| `vObsBar` | `np.ndarray` | `-` |
| `hotDb` | `HotSpectralDB` | `-` |
| `carryVecIn` | `np.ndarray` | `-` |
| `weights` | `np.ndarray` | `-` |
| `calGainCurve` | `np.ndarray` | `-` |
| `multiBasis` | `MultiDynamicBasis` | `-` |
| `cqtCfg` | `CQTConfig` | `-` |
| `hallProfile` | `HallAcousticProfile` | `-` |
| `config` | `DualClockBusConfig` | `-` |
| `eqTilt` | `float` | `-` |
| `gammaF` | `np.ndarray` | `-` |
| `gainCurve` | `np.ndarray` | `-` |
| `yW` | `np.ndarray` | `-` |
| `vCarryRaw` | `np.ndarray` | `-` |
| `vCarryW` | `np.ndarray` | `-` |
| `tplCache` | `dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float]] \| None` | `-` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `F` | **public** | `L50` | `1` | `() -> int` | - |
| `tBar` | **public** | `L54` | `1` | `() -> int` | - |
| `fsec` | **public** | `L58` | `1` | `() -> float` | - |
| `ensureMaterialized` | **public** | `L61` | `3` | `(resObj) -> _InnerSolveResult` | - |
| `localWindowResidual` | **public** | `L79` | `3` | `(vHatMat, f0L, f1L, bLo, bHi) -> float` | - |
| `nominalVHat` | **public** | `L97` | `2` | `(resObj) -> np.ndarray` | - |
| `evalCandidate` | **public** | `L112` | `1` | `(candNotes) -> _InnerSolveResult` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_rankSwapCandidates` | internal | `L132` | `12` | `(ctx, notes, idx, n, rPosBar, nf0L, nf1L) -> list[tuple[float, float, float, int]]` | - |
| `_localSwapBandDrop` | internal | `L175` | `1` | `(ctx, cur, trial, pFrom, pTo, nf0L, nf1L) -> float` | - |
| `_evaluateSwapTrial` | internal | `L192` | `14` | `(ctx, notes, idx, cur, curRatioI, pCand, cohC, obsBoost, nf0L, nf1L) -> tuple[float, _InnerS...` | - |
| `_stage1PairedSwaps` | internal | `L224` | `8` | `(ctx, notes, cur) -> tuple[list[NoteEvent], _InnerSolveResult, int]` | Stage 1: Paired Pitch Swap (`±1, ±12`) on weak/collapsed notes (max 3 trials/bar). |
| `_findWeakestGhostCandidate` | internal | `L262` | `15` | `(ctx, notes, cur, triedIds) -> tuple[int, float, float] \| None` | - |
| `_stage2GhostPruning` | internal | `L298` | `15` | `(ctx, notes, cur) -> tuple[list[NoteEvent], _InnerSolveResult, int]` | Stage 2: Ghost note pruning via zero-rebuild factor slicing. |
| `_refineDirtyBarDiscrete` | internal | `L341` | `2` | `(barNotes, solveCur, barStartSec, barEndSec, barF0Global, vObsBar, hotDb, carryVecIn, weight...` | Strictly monotonic, polar+transient-gated discrete refinement on DIRTY bars ONLY. |

### `engine/synthesis/BusMissingNoteRecovery.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_computePitchHarmonicComb` | internal | `L12` | `5` | `(vSlice, midiPitch, cqtCfg) -> float` | Measure calibrated H1+H2+H3 harmonic-comb energy ratio `[0, 1]` on a CQT slice. |
| `_findMissingOnsetFrames` | internal | `L38` | `8` | `(ctx, barFlux, obsBarFrameNorm, obsExtNorm, prePad, obsEnergyFloor, resFrameNorm) -> list[tu...` | - |
| `_framePassesOnsetGate` | internal | `L64` | `8` | `(ctx, t, barFlux, obsBarFrameNorm, obsExtNorm, prePad, obsEnergyFloor) -> bool` | - |
| `_isBlockedByExistingOrReverb` | internal | `L90` | `14` | `(notes, recentPrevNotes, rt60GuardSec, rProfNorm, colScore, pCand, onsetSec, obsJump, fluxVa...` | - |
| `_estimateMissingNoteDurationFrames` | internal | `L119` | `4` | `(ctx, rPos, pCand, tPk) -> int` | - |
| `_buildMissingNoteCandidate` | internal | `L131` | `7` | `(ctx, notes, recentPrevNotes, rt60GuardSec, rPos, rProfNorm, colScore, instId, pCand, pitchT...` | - |
| `_tryAcceptMissingNote` | internal | `L175` | `8` | `(ctx, notes, cur, newNote, tPk, tEndLoc) -> tuple[list[NoteEvent], _InnerSolveResult] \| None` | - |
| `_prepareAddSearchArrays` | internal | `L202` | `12` | `(ctx) -> Any` | - |
| `_tryAddAtFrame` | internal | `L234` | `6` | `(ctx, notes, cur, tPk, rPos, rPosW, barFlux, obsExtNorm, prePad, keysMf, pitchToTpl, wW, wWS...` | - |
| `_stage3MissingNoteRecovery` | internal | `L281` | `12` | `(ctx, notes, cur, prevBarNotes) -> tuple[list[NoteEvent], _InnerSolveResult, int]` | Stage 3: Anti-reverb missing-note recovery (transient + polar gated). |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [39. Bus Inner Krasnoselskii-Mann Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) | Next: [41. Bus Outer MS4 Loop & Residual Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md)
