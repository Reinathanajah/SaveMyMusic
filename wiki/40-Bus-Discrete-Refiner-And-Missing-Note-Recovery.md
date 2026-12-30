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

## Mathematical Formulations & Discrete Prune / Pitch-Swap / Missing-Note Gates

`BusDiscreteRefiner.py` and `BusMissingNoteRecovery.py` propose targeted prune, semitone/octave swap, and missing-note candidates strictly on dirty bars (`dirty = True`), verified by nominal CQT residual drop and 4-Gate ROB:

$$
\text{prune}(j) \iff \frac{s_j^{\text{final}}}{s_j^{\text{nom}}} \le \tau_{\text{prune}} \;\land\; \Delta r_{\text{nom}}^{(-j)} \ge \delta_{\text{prune}}
$$

$$
\text{add}(p, t) \iff \text{coh}_{\text{polar}}(p, t) \ge \tau_{\text{coh}} \;\land\; \text{flux}(p, t) \ge \tau_{\text{flux}} \;\land\; \Delta r_{\text{nom}}^{(+p)} > 0
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `2` module(s) (`BusDiscreteRefiner.py, BusMissingNoteRecovery.py`)
- **Graphify Community Membership**: `Community 31`, `Community 34`, `Community 49`
- **Live AST Footprint**: `48` Graphify symbol nodes, `469` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_synthesis_BusFeatureExtract_py["BusFeatureExtract.py (4)"]
    UP_engine_synthesis_BusInnerSolver_py["BusInnerSolver.py (2)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_BusDiscreteRefiner_py["BusDiscreteRefiner.py"]
    OW_engine_synthesis_BusMissingNoteRecovery_py["BusMissingNoteRecovery.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (33)"]
    DN_engine_synthesis_BusModels_py["BusModels.py (30)"]
    DN_engine_synthesis_BusPhysics_py["BusPhysics.py (26)"]
    DN_engine_Config_py["Config.py (9)"]
    DN_engine_coupled_DomainFusionContract_py["DomainFusionContract.py (5)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (4)"]
  end
  UP_engine_synthesis_BusInnerSolver_py --> OW_engine_synthesis_BusDiscreteRefiner_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> DN_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> DN_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> DN_engine_Config_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> DN_engine_ingress_HallReverb_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> DN_engine_coupled_DomainFusionContract_py
  OW_engine_synthesis_BusDiscreteRefiner_py --> OW_engine_synthesis_BusMissingNoteRecovery_py
  UP_engine_synthesis_BusFeatureExtract_py --> OW_engine_synthesis_BusMissingNoteRecovery_py
  OW_engine_synthesis_BusMissingNoteRecovery_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusMissingNoteRecovery_py --> DN_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusMissingNoteRecovery_py --> DN_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusMissingNoteRecovery_py --> DN_engine_coupled_DomainFusionContract_py
  OW_engine_synthesis_BusMissingNoteRecovery_py --> DN_engine_Config_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusFeatureExtract.py` | `4` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusInnerSolver.py` | `2` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `33` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/synthesis/BusModels.py` | `30` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusPhysics.py` | `26` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/Config.py` | `9` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/coupled/DomainFusionContract.py` | `5` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ingress/HallReverb.py` | `4` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/spectral/HotSpectralDB.py` | `4` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/synthesis/BusGramSolver.py` | `3` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/calibration/DeTailBasis.py` | `1` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/DeTailStore.py` | `1` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_bus_missing_note_unit.py` | `35` |
| `tests/test_bus_discrete_refiner_unit.py` | `23` |
| `tests/test_w1_foundation_and_physics_parity.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/BusDiscreteRefiner.py` | `engine.synthesis.BusDiscreteRefiner` | `490` | `14` | `C49` | `270` | `0` | `1` | `0` / `18` |
| `engine/synthesis/BusMissingNoteRecovery.py` | `engine.synthesis.BusMissingNoteRecovery` | `478` | `14` | `C34` | `199` | `0` | `0` | `0` / `19` |

### `engine/synthesis/BusDiscreteRefiner.py`

#### Classes & Complete Data Contracts

##### `_RefineContext` (`L44`)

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
| `tplCache` | `dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] \| None` | `-` |
| `preset` | `InstrumentationPreset \| None` | `None` |
| `stateTensor` | `Any \| None` | `None` |
| `dnaSiblingProbes` | `list[dict[str, Any]] \| None` | `None` |
| `solveCandidateFn` | `Callable[[list[NoteEvent]], _InnerSolveResult] \| None` | `None` |
| `solveFactorsFn` | `Callable[[_BarAcousticFactors], _InnerSolveResult] \| None` | `None` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `F` | **public** | `L71` | `1` | `() -> int` | - |
| `tBar` | **public** | `L75` | `1` | `() -> int` | - |
| `fsec` | **public** | `L79` | `1` | `() -> float` | - |
| `ensureMaterialized` | **public** | `L82` | `3` | `(resObj) -> _InnerSolveResult` | - |
| `localWindowResidual` | **public** | `L91` | `4` | `(vHatMat, f0L, f1L, bLo, bHi) -> float` | - |
| `nominalVHat` | **public** | `L105` | `2` | `(resObj) -> np.ndarray` | Gauge-invariant nominal reconstruction fitted directly at `resObj.sNominal`. |
| `evalFactors` | **public** | `L118` | `2` | `(fac) -> _InnerSolveResult` | - |
| `evalCandidate` | **public** | `L125` | `2` | `(candNotes) -> _InnerSolveResult` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_instrumentPitchBounds` | internal | `L39` | `1` | `(instrumentId, preset) -> tuple[int, int]` | - |
| `_hasSameInstrumentCollision` | internal | `L137` | `5` | `(notes, idx, n, pCand) -> bool` | - |
| `_rankSwapCandidates` | internal | `L144` | `14` | `(ctx, notes, idx, n, rPosBar, nf0L, nf1L) -> list[tuple[float, float, float, int]]` | - |
| `_pitchHarmonicBins` | internal | `L191` | `5` | `(pitches, cqtCfg, nBins) -> list[int]` | - |
| `_localBinsResidual` | internal | `L204` | `5` | `(ctx, vHatMat, f0L, f1L, bins) -> float` | - |
| `_localSwapBandDrop` | internal | `L217` | `1` | `(ctx, cur, trial, pFrom, pTo, nf0L, nf1L) -> float` | Measure local drop strictly across `(f0, 2f0, 3f0)` narrow harmonic bands of `pFrom` and `pTo`. |
| `_evaluateSwapTrial` | internal | `L233` | `13` | `(ctx, notes, idx, cur, curRatioI, pCand, cohC, obsBoost, nf0L, nf1L) -> tuple[float, _InnerS...` | - |
| `_noteFrameBounds` | internal | `L265` | `4` | `(ctx, n) -> tuple[int, int] \| None` | - |
| `_syncSwappedNoteHandAndPosterior` | internal | `L276` | `12` | `(notes, oldNote, newPitch, stateTensor) -> NoteEvent` | - |
| `_stage1PairedSwaps` | internal | `L297` | `14` | `(ctx, notes, cur) -> tuple[list[NoteEvent], _InnerSolveResult, int]` | Stage 1: Strictly monotonic Paired Pitch Swap (`±1, ±12`) checking top-2 candidates. |
| `_isProtectedFromPrune` | internal | `L341` | `10` | `(obsRatio, polarCoh, ratioVal, isOvertone) -> bool` | - |
| `_isOvertoneOfActiveLower` | internal | `L349` | `5` | `(notes, ratios, ci, nChk) -> bool` | - |
| `_findWeakestGhostCandidate` | internal | `L357` | `14` | `(ctx, notes, cur, triedIndices, protectedIndices) -> tuple[int, float, float] \| None` | - |
| `_shouldAcceptPrune` | internal | `L396` | `7` | `(note, cur, trial, worstObsRatio, worstRatioVal, cfg) -> bool` | - |
| `_remapProtectedAfterPrune` | internal | `L407` | `4` | `(protected, prunedIdx) -> set[int]` | - |
| `_ensureFactorizedForPrune` | internal | `L415` | `2` | `(ctx, notes, cur) -> _InnerSolveResult` | - |
| `_stage2GhostPruning` | internal | `L423` | `12` | `(ctx, notes, cur, protectedIndices) -> tuple[list[NoteEvent], _InnerSolveResult, int]` | Stage 2: Strictly monotonic symmetric ghost note pruning via factor slicing. |
| `_refineDirtyBarDiscrete` | internal | `L454` | `8` | `(barNotes, solveCur, barStartSec, barEndSec, barF0Global, vObsBar, hotDb, carryVecIn, weight...` | Strictly monotonic, polar+transient-gated discrete refinement on DIRTY bars ONLY. |

### `engine/synthesis/BusMissingNoteRecovery.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_secToFrames` | internal | `L15` | `3` | `(sec, fsec, minFrames) -> int` | - |
| `_instrumentPitchBounds` | internal | `L21` | `1` | `(instrumentId, preset) -> tuple[int, int]` | - |
| `_computePitchHarmonicComb` | internal | `L25` | `11` | `(vSlice, midiPitch, cqtCfg) -> float` | Measure Nyquist-normalized H1+H2+H3 harmonic-comb ratio `[0, 1]` on a `[F, T]` CQT slice. |
| `_passesEnergyJumpGate` | internal | `L60` | `6` | `(obsExtNorm, eIdx, preWin, fluxT, addFluxMin) -> bool` | - |
| `_framePassesOnsetGate` | internal | `L76` | `10` | `(ctx, t, barFlux, obsBarFrameNorm, obsExtNorm, prePad, obsEnergyFloor) -> bool` | - |
| `_findMissingOnsetFrames` | internal | `L103` | `9` | `(ctx, barFlux, obsBarFrameNorm, obsExtNorm, prePad, obsEnergyFloor, resFrameNorm) -> list[tu...` | - |
| `_hasReverbOrSympatheticBlock` | internal | `L131` | `10` | `(notes, recentPrevNotes, rt60GuardSec, rProfNorm, colScore, pCand, onsetSec, obsJump, fluxVa...` | - |
| `_isBlockedByExistingOrReverb` | internal | `L149` | `8` | `(notes, recentPrevNotes, rt60GuardSec, rProfNorm, colScore, pCand, onsetSec, obsJump, fluxVa...` | - |
| `_estimateMissingNoteDurationFrames` | internal | `L177` | `5` | `(ctx, rPos, pCand, tPk) -> int` | - |
| `_resolveCandidateInstrument` | internal | `L195` | `4` | `(instId, pCand, pitchToTpl, preset) -> str` | Keep winning orchestral `instId`; only apply RH/LH hand split for solo piano. |
| `_estimateRecoveredVelocity` | internal | `L211` | `6` | `(ctx, notes, rProfNorm) -> int` | - |
| `_buildMissingNoteCandidate` | internal | `L218` | `11` | `(ctx, notes, recentPrevNotes, rt60GuardSec, rPos, rProfNorm, colScore, instId, pCand, pitchT...` | - |
| `_tryAcceptMissingNote` | internal | `L264` | `12` | `(ctx, notes, cur, newNote, tPk, tEndLoc) -> tuple[list[NoteEvent], _InnerSolveResult] \| None` | - |
| `_buildPitchToTplMap` | internal | `L296` | `8` | `(keysMf, splitPitch) -> dict[int, tuple[str, int]]` | - |
| `_buildMultiDynamicTemplateBank` | internal | `L306` | `7` | `(ctx, wCol) -> tuple[list[tuple[str, int]], np.ndarray, np.ndarray]` | Stack all available dynamic layers (`pp/mf/ff`) so soft/bright missing notes match their true timbre. |
| `_prepareAddSearchArrays` | internal | `L324` | `10` | `(ctx, splitPitch) -> Any` | - |
| `_prioritizedCandidateCols` | internal | `L369` | `9` | `(ctx, scores, keysMf) -> list[int]` | - |
| `_tryAddAtFrame` | internal | `L379` | `8` | `(ctx, notes, cur, tPk, rPos, rPosW, barFlux, obsExtNorm, prePad, keysMf, pitchToTpl, wW, wWS...` | - |
| `_stage3MissingNoteRecovery` | internal | `L433` | `14` | `(ctx, notes, cur, prevBarNotes) -> tuple[list[NoteEvent], _InnerSolveResult, int]` | Stage 3: Anti-reverb missing-note recovery (transient + polar gated). |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [39. Bus Inner Krasnoselskii-Mann Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) | Next: [41. Bus Outer MS4 Loop & Residual Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md)
