# 31. 2D R-Tree Conductor & Circle-2 Family Promotion

> 2D (time, instrument) spatial index (`RTree2D.py`) and dual-circle conducting sweep (`ConductorPass.py`).

## Dual-Circle 2D Spatial Conducting

Musical expression is inherently two-dimensional across **(horizontal time)** and **(vertical instrument family)**. `engine/conductor/RTree2D.py` indexes every note as an axis-aligned bounding box `SpatialBox(tStart, tEnd, instIdx)` inside an $O(\log N)$ 2D R-Tree (`ConductorRTree`), enabling two orthogonal sweeps inside `engine/conductor/ConductorPass.py`:

```mermaid
flowchart LR
  N["CandidateNoteGraph notes"] --> RT["ConductorRTree (time x instrumentIdx)"]
  RT --> C1["Circle 1: Horizontal Time Sweep (radius = timeCircleBeats)"]
  RT --> C2["Circle 2: Vertical Family Sweep (same orchestral family)"]
  C1 --> HP["Crescendo / Diminuendo Hairpins + rit./accel. Tempo Curves"]
  C2 --> PR["Same-Family Dynamic Outlier Promotion (>= 60% peer consensus)"]
```

1. **Circle 1 (Horizontal Time Sweep)**: Scans consecutive dynamic trajectories within `timeCircleBeats = 4.0` to consolidate monotonic slopes (`>= hairpinMinNotes` and `>= hairpinMinStepDelta`) into `<wedge>` hairpins and monotonic inter-beat duration slopes (`>= tempoCurveMinSlope = 0.14`) into `rit.` / `accel.` tempo curves.
2. **Circle 2 (Vertical Family Promotion)**: On multi-instrument families (e.g., `strings`: Violin/Viola/Cello/Contrabass), if `>= 60%` of simultaneous same-family peers share a dynamic mark while one outlier sits adjacent, the outlier is promoted to match ensemble balance. Automatically disabled on solo piano (`enableCircle2FamilyPromotion = False`) via `RoutingPolicy.py` so independent RH melody vs LH accompaniment dynamics are preserved!

## Mathematical Formulations & Dual-Circle 2D Spatial R-Tree

`RTree2D.py` and `ConductorPass.py` index every musical event as a **2D minimum bounding rectangle** `R_i = ([t_start, t_end], [instIdx, instIdx])` enabling `$O(\log N + k)$` spatiotemporal neighborhood queries:

$$
\mathcal{N}_{\text{C2}}(e) = \Big\{ e' \;\Big|\; |t_{e'} - t_e| \le \Delta t_{\text{win}} \;\land\; \text{family}(e') = \text{family}(e) \Big\}
$$

- **Circle-2 Same-Family Promotion**: Consolidates local dynamic slopes into `<wedge type="crescendo|diminuendo">` hairpins and promotes **unanimous family dynamic shifts** across strings, woodwinds, and brass.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `2` module(s) (`ConductorPass.py, RTree2D.py`)
- **Graphify Community Membership**: `Community 3`, `Community 24`, `Community 84`, `Community 86`
- **Live AST Footprint**: `33` Graphify symbol nodes, `253` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor___init___py["__init__.py (8)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (3)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_ConductorPass_py["ConductorPass.py"]
    OW_engine_conductor_RTree2D_py["RTree2D.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (40)"]
    DN_engine_Config_py["Config.py (7)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_conductor_ConductorPass_py
  UP_engine_conductor___init___py --> OW_engine_conductor_ConductorPass_py
  UP_engine_PipelineRMSExport_py --> OW_engine_conductor_ConductorPass_py
  OW_engine_conductor_ConductorPass_py --> DN_engine_Schema_py
  OW_engine_conductor_ConductorPass_py --> DN_engine_Config_py
  OW_engine_conductor_ConductorPass_py --> OW_engine_conductor_RTree2D_py
  UP_engine_conductor___init___py --> OW_engine_conductor_RTree2D_py
  OW_engine_conductor_RTree2D_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/__init__.py` | `8` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/PipelineRMSExport.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `40` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `7` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_conductor_rtree.py` | `9` |
| `tests/test_gate4_piano_e2e.py` | `3` |
| `tests/test_gate5_neural_orchestra.py` | `3` |
| `tests/test_sprint1_routing_and_raw_anchors.py` | `3` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `3` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/ConductorPass.py` | `engine.conductor.ConductorPass` | `424` | `15` | `C84` | `144` | `2` | `1` | `1` / `11` |
| `engine/conductor/RTree2D.py` | `engine.conductor.RTree2D` | `238` | `9` | `C3` | `109` | `0` | `4` | `1` / `0` |

### `engine/conductor/ConductorPass.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DYN_TO_RANK` | `L19` | `{'pp': 0, 'p': 1, 'mp': 2, 'mf': 3, 'f': 4, 'ff': 5}` |
| `_RANK_TO_DYN` | `L20` | `['pp', 'p', 'mp', 'mf', 'f', 'ff']` |

#### Classes & Complete Data Contracts

##### `ConductorReport` (`L24`)

| Field | Type | Default |
|---|---|---|
| `familyPromotions` | `int` | `-` |
| `hairpins` | `list[HairpinEvent]` | `-` |
| `tempoCurves` | `list[TempoCurveEvent]` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_promoteFamilyDynamics` | internal | `L30` | `15` | `(notes, rtree, preset, secPerBeat, beatsPerBar, cfg) -> tuple[list[NoteEvent], int]` | Circle 2 (Vertical Ensemble Sweep): |
| `_traceMonotonicRamp` | internal | `L92` | `10` | `(seq, ranks, startIdx, maxGapSec) -> tuple[int, int]` | Advance from `start_idx` across a monotonic dynamic slope (+1 crescendo, -1 diminuendo). |
| `_buildHairpinFromSpan` | internal | `L123` | `8` | `(instId, seq, ranks, i, j, direction, maxGapSec, sectionBoundariesSec) -> HairpinEvent \| None` | Stop hairpin cleanly when target dynamic is first reached or before a major regime jump. |
| `_extractStaffHairpins` | internal | `L155` | `8` | `(instId, seq, cfg, maxGapSec, sectionBoundariesSec) -> list[HairpinEvent]` | - |
| `_consolidateHairpins` | internal | `L188` | `7` | `(notes, rtree, preset, secPerBeat, cfg, sectionBoundariesSec) -> list[HairpinEvent]` | Circle 1 (Horizontal Temporal Sweep): |
| `_collectTempoBeatTimes` | internal | `L222` | `9` | `(structure, notes) -> list[float]` | - |
| `_evaluateTempoWindow` | internal | `L241` | `1` | `(segDt, meanDt) -> tuple[float, float, float]` | Linear regression slope, R^2 linearity check, and relative total change across a window. |
| `_extendTempoCurve` | internal | `L257` | `4` | `(dts, valid, startEndK, direction, meanDt) -> int` | Extend curve greedily while beat intervals keep trending in the same direction. |
| `_detectTempoCurves` | internal | `L275` | `10` | `(structure, notes, cfg) -> list[TempoCurveEvent]` | Detect sustained ritardando (`rit.`) and accelerando (`accel.`) tempo curves from beat interval trajectories (preferring StructureMap bea... |
| `_smoothWindowStaffOutliers` | internal | `L332` | `6` | `(promotedNotes, hits) -> None` | Smooth isolated 1-note >=2-rank dynamic outlier spikes inside one overlapping window. |
| `_smoothOverlapWindowOutliers` | internal | `L346` | `5` | `(promotedNotes, preset, structure) -> None` | 1-Beat-Hop Overlap Window boundary smoothing consuming StructureMap BeatWindows. |
| `runConductorPass` | **public** | `L364` | `15` | `(graph, preset, structure, cfg, enableCircle2FamilyPromotion) -> tuple[CandidateNoteGraph, C...` | Execute the Dual-Circle 2D R-Tree Conducting Pass: |

### `engine/conductor/RTree2D.py`

#### Classes & Complete Data Contracts

##### `Rect2D` (`L10`) — Axis-aligned 2D bounding box in (time_sec, instrument_rank) score space.

| Field | Type | Default |
|---|---|---|
| `tMin` | `float` | `-` |
| `tMax` | `float` | `-` |
| `yMin` | `float` | `-` |
| `yMax` | `float` | `-` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `intersects` | **public** | `L18` | `4` | `(other) -> bool` | - |
| `union` | **public** | `L27` | `5` | `(rects) -> 'Rect2D'` | - |

##### `SpatialNoteItem` (`L37`)

| Field | Type | Default |
|---|---|---|
| `noteIndex` | `int` | `-` |
| `note` | `NoteEvent` | `-` |
| `instRank` | `int` | `-` |
| `family` | `str` | `-` |
| `bbox` | `Rect2D` | `-` |

##### `_RTreeNode` (`L46`)

| Field | Type | Default |
|---|---|---|
| `bbox` | `Rect2D` | `-` |
| `children` | `list['_RTreeNode']` | `field(default_factory=list)` |
| `items` | `list[SpatialNoteItem]` | `field(default_factory=list)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `isLeaf` | **public** | `L52` | `1` | `() -> bool` | - |

##### `RTree2D` (`L84`) — Sort-Tile-Recursive (STR) 2D R-Tree over (time_sec, instrument_rank) note geometry.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L92` | `4` | `(notes, preset, maxEntries) -> None` | - |
| `__len__` | **public** | `L125` | `1` | `() -> int` | - |
| `height` | **public** | `L129` | `4` | `() -> int` | - |
| `_bulkLoadStr` | internal | `L139` | `9` | `(items) -> _RTreeNode` | - |
| `queryRect` | **public** | `L176` | `7` | `(tMin, tMax, yMin, yMax) -> list[SpatialNoteItem]` | Return all SpatialNoteItems intersecting the 2D query box in O(log N + k). |
| `queryTimeCircle` | **public** | `L198` | `2` | `(tCenter, radiusSec, instrumentId) -> list[SpatialNoteItem]` | Horizontal temporal circle query along a single instrument staff. |
| `queryEnsembleCircle` | **public** | `L210` | `2` | `(tCenter, radiusSec, family) -> list[SpatialNoteItem]` | Vertical ensemble circle query across all instruments in a given orchestral family. |
| `queryDualCircle` | **public** | `L227` | `1` | `(tCenter, timeRadiusSec, verticalRadiusSec, instrumentId, family) -> tuple[list[Spatial...` | Execute orthogonal temporal (Circle 1) and vertical-family (Circle 2) R-Tree queries. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `buildInstrumentRankMap` | **public** | `L56` | `8` | `(preset) -> tuple[dict[str, int], dict[str, tuple[int, int]]]` | Assign contiguous vertical 2D Y-ranks grouped by orchestral family (woodwinds -> brass -> percussion -> keyboard -> strings) so vertical |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [30. Standard Meter Beaming Rules](30-Standard-Meter-Beaming-Rules.md) | Next: [32. GlobalController Routing Policy](32-GlobalController-Routing-Policy.md)
