# 42. Adaptive RopeTree Data Structure & Coordinator

> O(log N) breadth-vs-depth slice indexing (`RopeTree.py`), density-driven refinement (`RopeCoordinator.py`), and candidate proposal (`SliceCandidateProposer.py`).

## Breadth x Depth Adaptive CPU Scheduling

Full-orchestra scores can span hundreds of measures, but acoustic difficulty is highly localized: solo passages resolve cleanly on pass 1, whereas dense `ff` tutti climaxes require deeper multi-family NMF iterations and beam search.

`engine/ropetree/RopeTree.py` implements a balanced binary **RopeTree** over `2-4` bar `RopeSlice` leaves supporting:
- **$O(\log N)$ lookup and in-place slice update** (`getSlice`, `updateSlice`),
- **Prioritized dirty-slice queue** (`getDirtySlicesPrioritized`) ordered by descending `cqtResidual`,
- **Hierarchical family expansion/contraction** (`expandDepth`, `contractDepth`) across three depth levels:
  - `depthLevel = 1`: Contracted solo/sparse slice (`tuttiDensity <= 0.25`).
  - `depthLevel = 2`: Active-family expanded NMF (`+30` iterations, tighter L1 sparsity).
  - `depthLevel = 3`: Full-ensemble high-resolution NMF (`+60` iterations) + prior-guided beam search (`beamWidth = 4`).

## Adaptive Refinement Loop (`RopeCoordinator.py`)

`runAdaptiveRefinementLoop` evaluates ONLY dirty slices via `residualEvalFn` (skipping already-clean slices completely), commits per-slice monotonic rollback checkpoints (`bestBySlice`), stops early when residual improvement drops below `minResidualImprovement`, and expands dirty slices dynamically while `SliceCandidateProposer.py` generates constrained re-transcription proposals.

## Mathematical Formulations & Adaptive `O(log N)` RopeTree Scheduling

`RopeTree.py`, `RopeCoordinator.py`, and `SliceCandidateProposer.py` represent the score as a **balanced binary Rope-Tree** of `2-4` bar leaves (`N` total slices), supporting **`O(log N)` dirty-slice priority updates** and **tutti-density-driven depth expansion**:

$$
\text{depth}(s) = \operatorname{clip}\!\Big( d_{\min} + \lfloor \alpha_{\text{tutti}} \cdot \rho_{\text{poly}}(s) \rfloor,\; d_{\min},\; d_{\max} \Big), \qquad T_{\text{update}}(N) = O(\log N)
$$

- **Compute Allocation**: Solo passages contract to minimal depth (`O(1)` verification), concentrating high-resolution CQT and candidate hand-resplit / beam search onto high-residual tutti leaves.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5A: Adaptive RopeTree**
- **Owned Tree Nodes**: `4` module(s) (`RopeCoordinator.py, RopeTree.py, SliceCandidateProposer.py, __init__.py`)
- **Graphify Community Membership**: `Community 19`, `Community 57`
- **Live AST Footprint**: `70` Graphify symbol nodes, `647` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (21)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (5)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_ropetree_RopeCoordinator_py["RopeCoordinator.py"]
    OW_engine_ropetree_RopeTree_py["RopeTree.py"]
    OW_engine_ropetree_SliceCandidateProposer_py["SliceCandidateProposer.py"]
    OW_engine_ropetree___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (77)"]
    DN_engine_Config_py["Config.py (28)"]
    DN_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py (11)"]
    DN_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (10)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (7)"]
    DN_engine_spectral_CQTNMF_py["CQTNMF.py (5)"]
  end
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_ropetree_RopeCoordinator_py
  OW_engine_ropetree___init___py --> OW_engine_ropetree_RopeCoordinator_py
  UP_engine_PipelineFrontend_py --> OW_engine_ropetree_RopeCoordinator_py
  OW_engine_ropetree_RopeCoordinator_py --> DN_engine_Schema_py
  OW_engine_ropetree_RopeCoordinator_py --> DN_engine_Config_py
  OW_engine_ropetree_RopeCoordinator_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_ropetree_RopeCoordinator_py --> DN_engine_spectral_CQTNMF_py
  OW_engine_ropetree_RopeCoordinator_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_ropetree_RopeCoordinator_py --> OW_engine_ropetree_RopeTree_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_ropetree_RopeTree_py
  OW_engine_ropetree___init___py --> OW_engine_ropetree_RopeTree_py
  OW_engine_ropetree_RopeTree_py --> DN_engine_Schema_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_ropetree_SliceCandidateProposer_py
  OW_engine_ropetree_SliceCandidateProposer_py --> DN_engine_Schema_py
  OW_engine_ropetree_SliceCandidateProposer_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_ropetree_SliceCandidateProposer_py --> DN_engine_Config_py
  OW_engine_ropetree_SliceCandidateProposer_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_ropetree___init___py --> DN_engine_ropetree_OrchestrationPrior_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ropetree/HybridRefiner.py` | `21` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/PipelineFrontend.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `77` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `28` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/ropetree/OrchestrationPrior.py` | `11` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/spectral/HotSpectralDB.py` | `10` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/calibration/DeTailStore.py` | `7` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/spectral/CQTNMF.py` | `5` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/calibration/VoiceAllocator.py` | `4` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/ingress/CodecProfile.py` | `3` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/spectral/PianoHandSplitter.py` | `3` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/structure/BarGridSSOT.py` | `3` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_rope_coordinator_unit.py` | `22` |
| `tests/test_slice_candidate_proposer_unit.py` | `13` |
| `tests/test_rope_tree.py` | `11` |
| `tests/test_hybrid_refiner_unit.py` | `10` |
| `tests/test_rope_tree_hardening.py` | `8` |
| `tests/test_sprint6_zero_loss_quantizer.py` | `4` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_bar_grid_ssot.py` | `2` |
| `tests/test_detail_store_contracts.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/ropetree/RopeCoordinator.py` | `engine.ropetree.RopeCoordinator` | `485` | `14` | `C19` | `242` | `2` | `0` | `5` / `13` |
| `engine/ropetree/RopeTree.py` | `engine.ropetree.RopeTree` | `472` | `13` | `C19` | `244` | `2` | `2` | `1` / `5` |
| `engine/ropetree/SliceCandidateProposer.py` | `engine.ropetree.SliceCandidateProposer` | `301` | `13` | `C57` | `148` | `0` | `0` | `0` / `15` |
| `engine/ropetree/__init__.py` | `engine.ropetree` | `21` | `0` | `C19` | `13` | `0` | `0` | `0` / `0` |

### `engine/ropetree/RopeCoordinator.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L26` | `logging.getLogger(__name__)` |
| `_NOISE_FLOOR_RMS` | `L27` | `0.00316` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_toMonoAudioSlice` | internal | `L30` | `10` | `(audio, sampleRate) -> np.ndarray` | - |
| `_computeMaxPolyphony` | internal | `L43` | `4` | `(notes) -> int` | - |
| `computeSliceTuttiDensity` | **public** | `L57` | `12` | `(sliceNotes, audioSlice, sampleRate, preset) -> tuple[float, list[str]]` | Score local tutti density in `[0.0, 1.0]` and active families (calibrated for solo piano & -50 dBFS floor). |
| `chooseAdaptiveDepth` | **public** | `L96` | `5` | `(tuttiDensity, cfg) -> Literal[1, 2, 3]` | Contract depth on solo passages; expand depth on dense tutti passages. |
| `_computeBarBounds` | internal | `L112` | `1` | `(graph) -> list[tuple[int, float, float]]` | - |
| `_groupBarBoundsIntoSpans` | internal | `L116` | `5` | `(barBounds, barsPerSlice) -> list[tuple[int, int, float, float]]` | - |
| `partitionGraphIntoRopeTree` | **public** | `L135` | `10` | `(graph, audio, sampleRate, preset, ropeCfg) -> RopeTree` | Partition a CandidateNoteGraph into 2-4 bar RopeSlices aligned to BarGridSSOT with zero dropped notes. |
| `_resolveLoopTempo` | internal | `L179` | `3` | `(tree, tempoBpm) -> float \| None` | - |
| `_buildBeamThreshGrid` | internal | `L186` | `4` | `(baseThresh, beamWidth) -> list[float]` | - |
| `_beamSearchTuttiSlice` | internal | `L195` | `10` | `(sliceObj, V, wSustain, hClean, keys, preset, store, prior, cqtCfg, nmfCfg, localNmfCfg, rop...` | - |
| `_selectSliceInstIds` | internal | `L248` | `7` | `(sliceObj, preset) -> list[str]` | - |
| `_sliceObsCqt` | internal | `L256` | `7` | `(segAudio, sliceObj, cqtCfg, vObsPrecomputed, tuningBins) -> np.ndarray` | R15: Slice precomputed tuning-aligned `HotSpectralDB.vCqt` when valid; else compute tuning-aligned CQT. |
| `_loadBasisWithCodecFallback` | internal | `L282` | `3` | `(store, presetName, instIds, dynamic, codecProfile, cqtCfg) -> tuple[np.ndarray, list[tuple[...` | - |
| `refineDirtySlice` | **public** | `L307` | `14` | `(sliceObj, fullAudio, sampleRate, preset, store, prior, cqtCfg, nmfCfg, ropeCfg, dynamic, vO...` | Adaptive slice refiner governed by `sliceObj.depthLevel` (1=solo, 2=family, 3=tutti beam). |
| `_shiftNotesToSlice` | internal | `L363` | `3` | `(localNotes, sliceStartSec, sliceEndSec) -> list[NoteEvent]` | - |
| `_notesCanonicalSignature` | internal | `L382` | `2` | `(notes) -> list[tuple[str, int, int, float, float, int, str, bool]]` | - |
| `_commitSliceResiduals` | internal | `L401` | `12` | `(tree, dirtySlices, residuals, bestBySlice, dirtyThreshold) -> list[RopeSlice]` | - |
| `runAdaptiveRefinementLoop` | **public** | `L432` | `13` | `(tree, fullAudio, sampleRate, preset, store, prior, cqtCfg, nmfCfg, ropeCfg, residualEvalFn,...` | Bounded closed-loop refinement over dirty slices in `RopeTree`. |

### `engine/ropetree/RopeTree.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_NMF_SOURCES` | `L9` | `frozenset({'nmf'})` |
| `_VALID_DEPTHS` | `L10` | `(1, 2, 3)` |

#### Classes & Complete Data Contracts

##### `RopeNode` (`L53`) — Internal or leaf node of a balanced O(log N) Adaptive Rope-Tree over bar slices.

| Field | Type | Default |
|---|---|---|
| `startSec` | `float` | `-` |
| `endSec` | `float` | `-` |
| `startMeasure` | `int` | `-` |
| `endMeasure` | `int` | `-` |
| `minSliceIndex` | `int` | `0` |
| `maxSliceIndex` | `int` | `0` |
| `leafCount` | `int` | `1` |
| `dirtyCount` | `int` | `0` |
| `maxResidual` | `float` | `0.0` |
| `sliceData` | `RopeSlice \| None` | `None` |
| `left` | `'RopeNode \| None'` | `None` |
| `right` | `'RopeNode \| None'` | `None` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `isLeaf` | **public** | `L70` | `1` | `() -> bool` | - |
| `_recomputeInternalAggregates` | internal | `L73` | `2` | `(children) -> None` | - |
| `recomputeAggregates` | **public** | `L95` | `10` | `() -> None` | - |

##### `RopeTree` (`L136`) — Balanced O(log N) Rope-Tree spanning 2-4 bar time slices (breadth) and orchestral family/instrument expansion depth (depth).

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L142` | `1` | `(root, familyHierarchy, maxDepth) -> None` | - |
| `fromSlices` | **public** | `L153` | `5` | `(slices, preset, maxDepth) -> 'RopeTree'` | - |
| `_buildRecursive` | internal | `L175` | `2` | `(slices) -> RopeNode` | - |
| `__len__` | **public** | `L206` | `2` | `() -> int` | - |
| `dirtyCount` | **public** | `L210` | `2` | `() -> int` | - |
| `height` | **public** | `L214` | `3` | `() -> int` | - |
| `findSliceAtTime` | **public** | `L224` | `13` | `(tSec) -> tuple[RopeSlice \| None, int]` | O(log N) time lookup returning `(matching RopeSlice copy \\| None, treeHopsVisited)`. |
| `getSlice` | **public** | `L250` | `11` | `(sliceIndex) -> tuple[RopeSlice, int]` | O(log N) exact `sliceIndex` lookup returning a defensive copy of `RopeSlice`. |
| `_validateSlicePatch` | internal | `L272` | `7` | `(notes, cqtResidual, depthLevel, tuttiDensity) -> tuple[list[NoteEvent] \| None, float...` | - |
| `_applySlicePatch` | internal | `L290` | `9` | `(s, notes, cqtResidual, dirty, depthLevel, tuttiDensity, activeFamilies, incrementIter)...` | - |
| `updateSlice` | **public** | `L322` | `10` | `(sliceIndex, *, notes, cqtResidual, dirty, depthLevel, tuttiDensity, activeFamilies, in...` | O(log N) exact `sliceIndex` update with transactional validation & bottom-up propagation. |
| `getDirtySlicesPrioritized` | **public** | `L359` | `10` | `(limit) -> list[RopeSlice]` | Traverse only dirty subtrees and return defensive copies sorted descending by `cqtResidual`. |
| `allSlices` | **public** | `L380` | `4` | `() -> list[RopeSlice]` | - |
| `expandDepth` | **public** | `L395` | `2` | `(sliceIndex, maxDepth) -> Literal[1, 2, 3]` | - |
| `contractDepth` | **public** | `L404` | `2` | `(sliceIndex) -> Literal[1, 2, 3]` | - |
| `_classifyFlattenMerge` | internal | `L411` | `8` | `(prevSIdx, prevSEnd, origOffset, prevNote, sIdx, sStart, note, tol) -> tuple[bool, bool]` | - |
| `flattenNotes` | **public** | `L437` | `10` | `(boundaryStitchTolSec) -> list[NoteEvent]` | Merge all slice notes into a chronologically ordered list: |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `buildFamilyHierarchy` | **public** | `L13` | `3` | `(preset) -> dict[str, list[str]]` | Group unique instrument IDs by orchestral family (depth axis of the Adaptive Rope-Tree). |
| `_cloneSlice` | internal | `L24` | `2` | `(s) -> RopeSlice` | - |
| `_requireFiniteNonNeg` | internal | `L33` | `3` | `(name, val) -> float` | - |
| `_requireValidDepth` | internal | `L40` | `3` | `(name, val) -> Literal[1, 2, 3]` | - |
| `_validateSliceIndexArg` | internal | `L46` | `3` | `(sliceIndex) -> int` | - |
| `_mergeNoteMetadata` | internal | `L117` | `5` | `(prevNote, incoming) -> NoteEvent` | - |

### `engine/ropetree/SliceCandidateProposer.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_probeH1` | internal | `L15` | `12` | `(vFull, nB, fminHz, bpo, p, f0, f1) -> tuple[float, float]` | Return `(onsetDeltaH1, postMeanH1)` with `bpo`-scaled bin window and empty/NaN guards. |
| `_diffH1` | internal | `L44` | `1` | `(vFull, nB, fminHz, bpo, p, f0, f1) -> float` | - |
| `_isGrandStaffPianoPreset` | internal | `L56` | `2` | `(preset) -> bool` | - |
| `_proposeHandResplitCandidate` | internal | `L60` | `13` | `(baseline, preset, adaptedPrior, *, neuralPriorWeight, pedalIntervals, barBounds, barNodeHan...` | Propose DNA-guided grand-staff hand resplit while preserving voice, Track-B red notes, and exact indices. |
| `_resolveSwapRange` | internal | `L96` | `4` | `(n, preset) -> tuple[int, int]` | - |
| `_hasSameInstPitchCollision` | internal | `L104` | `5` | `(n, npP, occupied) -> bool` | - |
| `_isOvertoneOfChordTone` | internal | `L114` | `6` | `(n, npP, baseline) -> bool` | - |
| `_isOctaveUpOvertoneTrap` | internal | `L125` | `6` | `(n, vFull, nB, fminHz, bpo, f0, f1, post0, coh0, postd, minDhd) -> bool` | Block +12 swap when fundamental H1 or odd harmonic H3 (+19) proves `n.midiPitch` is the true fundamental. |
| `_resolveHotDbGrid` | internal | `L149` | `4` | `(hotDb, cqtCfg) -> tuple[float, float, float]` | - |
| `_extractSwapFrameWindow` | internal | `L156` | `13` | `(n, hotDb, cqtCfg) -> tuple[np.ndarray, int, int, float, float, float, int, int, float] \| None` | - |
| `_evaluateSwapCandidateGain` | internal | `L184` | `9` | `(n, d, npP, baseline, hotDb, ctx) -> float` | - |
| `_bestSpectralSwapPitch` | internal | `L204` | `12` | `(n, baseline, hotDb, cqtCfg, preset, emitted) -> int` | - |
| `_proposeSpectralSwapCandidate` | internal | `L239` | `7` | `(baseline, hotDb, vObsSlice, cqtCfg, preset) -> list[NoteEvent] \| None` | - |
| `_isLowConfGhostNote` | internal | `L260` | `6` | `(n) -> bool` | - |
| `_proposeHybridSliceCandidates` | internal | `L268` | `9` | `(sliceObj, preset, adaptedPrior, vObsSlice, cqtCfg, hotDb, *, neuralPriorWeight, pedalInterv...` | Generate DNA-adapted hybrid candidate refinements for one dirty RopeSlice (depth 3). |

### `engine/ropetree/__init__.py`

**Package Re-Exports**:

- From `engine.ropetree.OrchestrationPrior`: `OrchestrationPrior`
- From `engine.ropetree.RopeCoordinator`: `chooseAdaptiveDepth`, `computeSliceTuttiDensity`, `partitionGraphIntoRopeTree`, `refineDirtySlice`, `runAdaptiveRefinementLoop`
- From `engine.ropetree.RopeTree`: `RopeNode`, `RopeTree`, `buildFamilyHierarchy`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [41. Bus Outer MS4 Loop & Residual Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) | Next: [43. Orchestration Prior & Hybrid Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md)
