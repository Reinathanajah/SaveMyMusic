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
\text{depth}(s) = \text{clip}\!\Big( d_{\min} + \lfloor \alpha_{\text{tutti}} \cdot \rho_{\text{poly}}(s) \rfloor,\; d_{\min},\; d_{\max} \Big), \qquad T_{\text{update}}(N) = O(\log N)
$$

- **Compute Allocation**: Solo passages contract to minimal depth (`O(1)` verification), concentrating high-resolution CQT and beam search onto **high-residual tutti leaves**.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5A: Adaptive RopeTree**
- **Owned Tree Nodes**: `4` module(s) (`RopeCoordinator.py, RopeTree.py, SliceCandidateProposer.py, __init__.py`)
- **Graphify Community Membership**: `Community 15`, `Community 19`, `Community 85`, `Community 113`, `Community 125`
- **Live AST Footprint**: `45` Graphify symbol nodes, `406` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (18)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (5)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_ropetree_RopeCoordinator_py["RopeCoordinator.py"]
    OW_engine_ropetree_RopeTree_py["RopeTree.py"]
    OW_engine_ropetree_SliceCandidateProposer_py["SliceCandidateProposer.py"]
    OW_engine_ropetree___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (59)"]
    DN_engine_Config_py["Config.py (24)"]
    DN_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py (11)"]
    DN_engine_spectral_CQTNMF_py["CQTNMF.py (10)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (6)"]
    DN_engine_spectral_NeuralPiano_py["NeuralPiano.py (5)"]
  end
  OW_engine_ropetree___init___py --> OW_engine_ropetree_RopeCoordinator_py
  UP_engine_PipelineFrontend_py --> OW_engine_ropetree_RopeCoordinator_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_ropetree_RopeCoordinator_py
  OW_engine_ropetree_RopeCoordinator_py --> DN_engine_Schema_py
  OW_engine_ropetree_RopeCoordinator_py --> DN_engine_Config_py
  OW_engine_ropetree_RopeCoordinator_py --> DN_engine_spectral_CQTNMF_py
  OW_engine_ropetree_RopeCoordinator_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_ropetree_RopeCoordinator_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_ropetree_RopeCoordinator_py --> OW_engine_ropetree_RopeTree_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_ropetree_RopeTree_py
  OW_engine_ropetree___init___py --> OW_engine_ropetree_RopeTree_py
  OW_engine_ropetree_RopeTree_py --> DN_engine_Schema_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_ropetree_SliceCandidateProposer_py
  OW_engine_ropetree_SliceCandidateProposer_py --> DN_engine_Schema_py
  OW_engine_ropetree_SliceCandidateProposer_py --> DN_engine_Config_py
  OW_engine_ropetree_SliceCandidateProposer_py --> DN_engine_spectral_NeuralPiano_py
  OW_engine_ropetree_SliceCandidateProposer_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_ropetree___init___py --> DN_engine_ropetree_OrchestrationPrior_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ropetree/HybridRefiner.py` | `18` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/PipelineFrontend.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `59` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `24` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/ropetree/OrchestrationPrior.py` | `11` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/spectral/CQTNMF.py` | `10` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/calibration/DeTailStore.py` | `6` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/spectral/NeuralPiano.py` | `5` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/spectral/HotSpectralDB.py` | `3` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/spectral/EigenNewton.py` | `1` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_rope_tree.py` | `12` |
| `tests/test_sprint6_zero_loss_quantizer.py` | `4` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/ropetree/RopeCoordinator.py` | `engine.ropetree.RopeCoordinator` | `319` | `14` | `C15` | `167` | `0` | `0` | `5` / `6` |
| `engine/ropetree/RopeTree.py` | `engine.ropetree.RopeTree` | `324` | `12` | `C19` | `162` | `0` | `2` | `1` / `0` |
| `engine/ropetree/SliceCandidateProposer.py` | `engine.ropetree.SliceCandidateProposer` | `151` | `15` | `C85` | `65` | `0` | `0` | `0` / `5` |
| `engine/ropetree/__init__.py` | `engine.ropetree` | `21` | `0` | `C19` | `12` | `0` | `0` | `0` / `0` |

### `engine/ropetree/RopeCoordinator.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `computeSliceTuttiDensity` | **public** | `L23` | `9` | `(sliceNotes, audioSlice, sampleRate, preset) -> tuple[float, list[str]]` | Score local tutti density in [0.0, 1.0] and active instrument families. |
| `chooseAdaptiveDepth` | **public** | `L57` | `3` | `(tuttiDensity, cfg) -> Literal[1, 2, 3]` | Contract depth on solo passages; expand depth on dense tutti passages. |
| `_computeBarBounds` | internal | `L66` | `12` | `(graph) -> list[tuple[int, float, float]]` | - |
| `partitionGraphIntoRopeTree` | **public** | `L91` | `8` | `(graph, audio, sampleRate, preset, ropeCfg) -> RopeTree` | Partition a CandidateNoteGraph into 2-4 bar RopeSlices aligned to dynamic beats. |
| `_beamSearchTuttiSlice` | internal | `L130` | `14` | `(sliceObj, V, wSustain, hClean, keys, preset, store, prior, cqtCfg, nmfCfg, localNmfCfg, rop...` | - |
| `_selectSliceInstIds` | internal | `L176` | `7` | `(sliceObj, preset) -> list[str]` | - |
| `_sliceObsCqt` | internal | `L184` | `3` | `(segAudio, sliceObj, cqtCfg, vObsPrecomputed) -> np.ndarray` | R15: Slice precomputed tuning-aligned HotSpectralDB.vCqt when available. |
| `refineDirtySlice` | **public** | `L199` | `12` | `(sliceObj, fullAudio, sampleRate, preset, store, prior, cqtCfg, nmfCfg, ropeCfg, dynamic, vO...` | Adaptive slice refiner governed by `slice_obj.depth_level` (1=solo, 2=family, 3=tutti beam). |
| `_shiftNotesToSlice` | internal | `L239` | `3` | `(localNotes, sliceStartSec, sliceEndSec) -> list[NoteEvent]` | - |
| `_commitSliceResiduals` | internal | `L252` | `6` | `(tree, dirtySlices, residuals, bestBySlice, dirtyThreshold) -> None` | - |
| `runAdaptiveRefinementLoop` | **public** | `L269` | `14` | `(tree, fullAudio, sampleRate, preset, store, prior, cqtCfg, nmfCfg, ropeCfg, residualEvalFn,...` | Bounded closed-loop refinement over dirty slices in `RopeTree`. |

### `engine/ropetree/RopeTree.py`

#### Classes & Complete Data Contracts

##### `RopeNode` (`L18`) — Internal or leaf node of a balanced O(log N) Adaptive Rope-Tree over bar slices.

| Field | Type | Default |
|---|---|---|
| `startSec` | `float` | `-` |
| `endSec` | `float` | `-` |
| `startMeasure` | `int` | `-` |
| `endMeasure` | `int` | `-` |
| `leafCount` | `int` | `1` |
| `dirtyCount` | `int` | `0` |
| `maxResidual` | `float` | `0.0` |
| `sliceData` | `RopeSlice \| None` | `None` |
| `left` | `'RopeNode \| None'` | `None` |
| `right` | `'RopeNode \| None'` | `None` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `isLeaf` | **public** | `L33` | `1` | `() -> bool` | - |
| `recomputeAggregates` | **public** | `L36` | `11` | `() -> None` | - |

##### `RopeTree` (`L59`) — Balanced O(log N) Rope-Tree spanning 2-4 bar time slices (breadth) and orchestral family/instrument expansion depth (depth).

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L65` | `1` | `(root, familyHierarchy) -> None` | - |
| `fromSlices` | **public** | `L70` | `2` | `(slices, preset) -> 'RopeTree'` | - |
| `_buildRecursive` | internal | `L83` | `2` | `(slices) -> RopeNode` | - |
| `__len__` | **public** | `L110` | `2` | `() -> int` | - |
| `dirtyCount` | **public** | `L114` | `2` | `() -> int` | - |
| `height` | **public** | `L118` | `3` | `() -> int` | - |
| `findSliceAtTime` | **public** | `L128` | `6` | `(tSec) -> tuple[RopeSlice \| None, int]` | O(log N) time lookup returning (matching RopeSlice, tree_hops_visited). |
| `getSlice` | **public** | `L144` | `10` | `(sliceIndex) -> tuple[RopeSlice, int]` | O(log N) indexed slice retrieval via subtree leaf counts. |
| `_applySlicePatch` | internal | `L164` | `8` | `(s, notes, cqtResidual, dirty, depthLevel, tuttiDensity, activeFamilies, incrementIter)...` | - |
| `updateSlice` | **public** | `L190` | `10` | `(sliceIndex, *, notes, cqtResidual, dirty, depthLevel, tuttiDensity, activeFamilies, in...` | O(log N) slice update with bottom-up aggregate propagation to the root. |
| `getDirtySlicesPrioritized` | **public** | `L225` | `10` | `(limit) -> list[RopeSlice]` | Traverse only dirty subtrees (pruning clean branches where dirty_count == 0) and return dirty slices sorted descending by cqt_residual. |
| `allSlices` | **public** | `L252` | `4` | `() -> list[RopeSlice]` | - |
| `expandDepth` | **public** | `L267` | `2` | `(sliceIndex) -> Literal[1, 2, 3]` | - |
| `contractDepth` | **public** | `L273` | `2` | `(sliceIndex) -> Literal[1, 2, 3]` | - |
| `flattenNotes` | **public** | `L279` | `12` | `(boundaryStitchTolSec) -> list[NoteEvent]` | Merge all slice notes into a chronologically ordered list, stitching ONLY genuine artificial slice-boundary splits (where NMF slice re-tr... |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `buildFamilyHierarchy` | **public** | `L9` | `2` | `(preset) -> dict[str, list[str]]` | Group instrument IDs by orchestral family (depth axis of the Adaptive Rope-Tree). |

### `engine/ropetree/SliceCandidateProposer.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_diffH1` | internal | `L15` | `2` | `(vFull, nB, fminHz, bpo, p, f0, f1) -> float` | - |
| `_proposeHandResplitCandidate` | internal | `L33` | `8` | `(baseline, preset, adaptedPrior) -> list[NoteEvent] \| None` | - |
| `_bestSpectralSwapPitch` | internal | `L65` | `15` | `(n, baseline, hotDb, cqtCfg) -> int` | - |
| `_proposeSpectralSwapCandidate` | internal | `L99` | `6` | `(baseline, hotDb, vObsSlice, cqtCfg) -> list[NoteEvent] \| None` | - |
| `_proposeHybridSliceCandidates` | internal | `L119` | `11` | `(sliceObj, preset, adaptedPrior, vObsSlice, wSustain, keys, cqtCfg, hotDb) -> list[tuple[str...` | Generate DNA-adapted hybrid candidate refinements for one dirty RopeSlice (depth 3). |

### `engine/ropetree/__init__.py`

**Package Re-Exports**:

- From `engine.ropetree.OrchestrationPrior`: `OrchestrationPrior`
- From `engine.ropetree.RopeCoordinator`: `chooseAdaptiveDepth`, `computeSliceTuttiDensity`, `partitionGraphIntoRopeTree`, `refineDirtySlice`, `runAdaptiveRefinementLoop`
- From `engine.ropetree.RopeTree`: `RopeNode`, `RopeTree`, `buildFamilyHierarchy`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [41. Bus Outer MS4 Loop & Residual Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) | Next: [43. Orchestration Prior & Hybrid Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md)
