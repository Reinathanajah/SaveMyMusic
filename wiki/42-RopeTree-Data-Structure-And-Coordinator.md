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

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/ropetree/RopeTree.py` | `engine.ropetree.RopeTree` | 324 | 12 | 2 | 1 |
| `engine/ropetree/RopeCoordinator.py` | `engine.ropetree.RopeCoordinator` | 298 | 14 | 0 | 10 |
| `engine/ropetree/SliceCandidateProposer.py` | `engine.ropetree.SliceCandidateProposer` | 151 | 15 | 0 | 5 |
| `engine/ropetree/__init__.py` | `engine.ropetree` | 21 | 0 | 0 | 0 |

### `engine/ropetree/RopeTree.py`
#### Classes & Data Contracts

- **`RopeNode`**: Internal or leaf node of a balanced O(log N) Adaptive Rope-Tree over bar slices.
  - Fields: `startSec`, `endSec`, `startMeasure`, `endMeasure`, `leafCount`, `dirtyCount`, `maxResidual`, `sliceData`, `left`, `right`
  - Methods: `isLeaf()`, `recomputeAggregates()`
- **`RopeTree`**: Balanced O(log N) Rope-Tree spanning 2-4 bar time slices (breadth) and
  - Methods: `fromSlices(slices, preset)`, `dirtyCount()`, `height()`, `findSliceAtTime(tSec)`, `getSlice(sliceIndex)`, `updateSlice(sliceIndex)`, `getDirtySlicesPrioritized(limit)`, `allSlices()`, `expandDepth(sliceIndex)`, `contractDepth(sliceIndex)`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `buildFamilyHierarchy` | `(preset)` -> `dict[str, list[str]]` | 2 | Group instrument IDs by orchestral family (depth axis of the Adaptive Rope-Tree). |

### `engine/ropetree/RopeCoordinator.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `computeSliceTuttiDensity` | `(sliceNotes, audioSlice, sampleRate, preset)` -> `tuple[float, list[str]]` | 8 | Score local tutti density in [0.0, 1.0] and active instrument families. |
| `chooseAdaptiveDepth` | `(tuttiDensity, cfg)` -> `Literal[1, 2, 3]` | 3 | Contract depth on solo passages; expand depth on dense tutti passages. |
| `partitionGraphIntoRopeTree` | `(graph, audio, sampleRate, preset, ropeCfg)` -> `RopeTree` | 7 | Partition a CandidateNoteGraph into 2-4 bar RopeSlices aligned to dynamic beats. |
| `refineDirtySlice` | `(sliceObj, fullAudio, sampleRate, preset, store, prior, ...)` -> `list[NoteEvent]` | 12 | Adaptive slice refiner governed by `slice_obj.depth_level` (1=solo, 2=family, 3=tutti beam). |
| `runAdaptiveRefinementLoop` | `(tree, fullAudio, sampleRate, preset, store, prior, ...)` -> `tuple[RopeTree, int, list[float]]` | 14 | Bounded closed-loop refinement over dirty slices in `RopeTree`. |

### `engine/ropetree/SliceCandidateProposer.py`
### `engine/ropetree/__init__.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [41. Bus Outer MS4 Loop & Residual Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) | Next: [43. Orchestration Prior & Hybrid Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md)
