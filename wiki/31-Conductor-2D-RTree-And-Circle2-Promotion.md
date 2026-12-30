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

`RTree2D.py` and `ConductorPass.py` index every musical event as a **2D minimum bounding rectangle** `R_i = ([t_start, t_end], [instIdx, instIdx])` via STR bulk-packing, enabling `$O(\log N + k)$` spatiotemporal neighborhood queries:

$$
\mathcal{N}_{\text{C2}}(e) = \Big\{ e' \;\Big|\; |t_{e'} - t_e| \le \Delta t_{\text{win}} \;\land\; \text{family}(e') = \text{family}(e) \Big\}
$$

- **Circle-2 Same-Family Promotion**: Consolidates local dynamic slopes into `<wedge>` hairpins and promotes unanimous family dynamic shifts across multi-instrument strings, woodwinds, and brass (bypassed on solo piano to protect RH/LH voicing contrast).

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `2` module(s) (`ConductorPass.py, RTree2D.py`)
- **Graphify Community Membership**: `Community 17`, `Community 50`
- **Live AST Footprint**: `48` Graphify symbol nodes, `428` incident edges, **`0` circular imports**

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
    DN_engine_Schema_py["Schema.py (48)"]
    DN_engine_Config_py["Config.py (8)"]
    DN_engine_conductor_ChordClusterSSOT_py["ChordClusterSSOT.py (3)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (3)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_conductor_ConductorPass_py
  UP_engine_conductor___init___py --> OW_engine_conductor_ConductorPass_py
  UP_engine_PipelineRMSExport_py --> OW_engine_conductor_ConductorPass_py
  OW_engine_conductor_ConductorPass_py --> DN_engine_Schema_py
  OW_engine_conductor_ConductorPass_py --> DN_engine_Config_py
  OW_engine_conductor_ConductorPass_py --> DN_engine_conductor_ChordClusterSSOT_py
  OW_engine_conductor_ConductorPass_py --> DN_engine_structure_BarGridSSOT_py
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
| `engine/Schema.py` | `48` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `8` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/conductor/ChordClusterSSOT.py` | `3` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/structure/BarGridSSOT.py` | `3` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_conductor_pass_and_rtree_unit.py` | `37` |
| `tests/test_conductor_rtree.py` | `13` |
| `tests/test_w4d2_05_dynamics_mscx_and_ms4.py` | `8` |
| `tests/test_pipeline_rms_export_contracts.py` | `4` |
| `tests/test_w2_chord_ssot_and_grid_cascade.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/ConductorPass.py` | `engine.conductor.ConductorPass` | `548` | `14` | `C17` | `260` | `3` | `2` | `1` / `21` |
| `engine/conductor/RTree2D.py` | `engine.conductor.RTree2D` | `305` | `11` | `C17` | `168` | `1` | `4` | `1` / `1` |

### `engine/conductor/ConductorPass.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_RANK_TO_DYN` | `L24` | `list(DYNAMICS_ORDER_8)` |
| `_DYN_TO_RANK` | `L25` | `{d: i for i, d in enumerate(DYNAMICS_ORDER_8)}` |
| `_CHORD_ONSET_EPS_SEC` | `L26` | `0.025` |

#### Classes & Complete Data Contracts

##### `ConductorReport` (`L30`)

| Field | Type | Default |
|---|---|---|
| `familyPromotions` | `int` | `-` |
| `hairpins` | `list[HairpinEvent]` | `-` |
| `tempoCurves` | `list[TempoCurveEvent]` | `-` |

##### `_OnsetChordEvent` (`L37`)

| Field | Type | Default |
|---|---|---|
| `onsetSec` | `float` | `-` |
| `offsetSec` | `float` | `-` |
| `rank` | `int` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_dynRank` | internal | `L43` | `1` | `(dynamic) -> int \| None` | - |
| `_roundHalfUp` | internal | `L47` | `1` | `(val) -> int` | - |
| `_evaluateBarFamilyConsensus` | internal | `L51` | `10` | `(hits, notes, minRatio) -> tuple[int, dict[str, int], set[str]] \| None` | Compute dominant family rank, per-instrument median ranks, and ramping instruments from frozen notes. |
| `_applyBarFamilyPromotions` | internal | `L76` | `7` | `(hits, notes, updated, promotedIndices, dominantRank, instMedRank, rampingInsts) -> int` | - |
| `_resolvePromotionBarSpans` | internal | `L100` | `10` | `(updated, secPerBeat, beatsPerBar, barBounds) -> list[tuple[float, float]]` | - |
| `_promoteFamilyDynamics` | internal | `L117` | `8` | `(notes, rtree, preset, secPerBeat, beatsPerBar, cfg, barBounds) -> tuple[list[NoteEvent], int]` | Circle 2 (Vertical Ensemble Sweep): promote lagging non-ramping outliers upward within each family. |
| `_aggregateOnsetChords` | internal | `L149` | `6` | `(seq) -> list[_OnsetChordEvent]` | Cluster simultaneous chord notes into single onset events using peak (soprano-voiced) dynamic rank. |
| `_traceMonotonicRamp` | internal | `L160` | `11` | `(events, startIdx, maxGapSec) -> tuple[int, int]` | Advance from startIdx across a monotonic dynamic slope (+1 crescendo, -1 diminuendo). |
| `_buildHairpinFromSpan` | internal | `L190` | `14` | `(instId, events, i, j, direction, maxGapSec, sectionBoundariesSec) -> tuple[HairpinEvent \|...` | Stop hairpin cleanly when target dynamic is reached or before a regime jump, matching endDynamic. |
| `_extractStaffHairpins` | internal | `L230` | `7` | `(instId, seq, cfg, maxGapSec, sectionBoundariesSec) -> list[HairpinEvent]` | - |
| `_consolidateHairpins` | internal | `L262` | `10` | `(notes, rtree, preset, secPerBeat, cfg, sectionBoundariesSec) -> list[HairpinEvent]` | Circle 1 (Horizontal Temporal Sweep): |
| `_collectTempoBeatTimes` | internal | `L307` | `10` | `(structure, notes) -> list[float]` | - |
| `_evaluateTempoWindow` | internal | `L323` | `1` | `(segDt, meanDt) -> tuple[float, float, float]` | Linear regression slope, R^2 linearity check, and relative total change across a window. |
| `_isGradualNotSubito` | internal | `L339` | `4` | `(segDt, direction, meanDt) -> bool` | Reject discontinuous subito step tempo changes that algebraically satisfy R^2 >= 0.75. |
| `_extendTempoCurve` | internal | `L353` | `4` | `(dts, valid, startEndK, direction, meanDt) -> int` | Extend curve strictly while beat intervals keep trending in the same direction (stop on plateau/reversal). |
| `_buildDetectedTempoCurve` | internal | `L372` | `9` | `(bt, dts, idx, endK, direction) -> TempoCurveEvent \| None` | - |
| `_detectTempoCurves` | internal | `L389` | `11` | `(structure, notes, cfg) -> list[TempoCurveEvent]` | Detect sustained gradual rit./accel. curves from StructureMap beat trajectories. |
| `_smoothWindowStaffOutliers` | internal | `L436` | `13` | `(promotedNotes, hits) -> None` | Smooth isolated 1-note >=2-rank dynamic outlier spikes chronologically per voice. |
| `_smoothOverlapWindowOutliers` | internal | `L466` | `8` | `(promotedNotes, preset, structure, rtree) -> None` | 1-Beat-Hop Overlap Window boundary smoothing reusing a single RTree2D instance. |
| `_validateGraphForConductor` | internal | `L486` | `5` | `(graph) -> tuple[float, float]` | - |
| `_resolveConductorHairpins` | internal | `L496` | `7` | `(graph, promotedNotes, rtree, preset, secPerBeat, ccfg) -> list[HairpinEvent]` | - |
| `runConductorPass` | **public** | `L512` | `12` | `(graph, preset, structure, cfg, enableCircle2FamilyPromotion) -> tuple[CandidateNoteGraph, C...` | Execute Dual-Circle 2D R-Tree Conducting Pass with a single RTree2D build. |

### `engine/conductor/RTree2D.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_T` | `L9` | `TypeVar('_T')` |

#### Classes & Complete Data Contracts

##### `Rect2D` (`L13`) — Axis-aligned 2D bounding box in (timeSec, instRank) score space.

| Field | Type | Default |
|---|---|---|
| `tMin` | `float` | `-` |
| `tMax` | `float` | `-` |
| `yMin` | `float` | `-` |
| `yMax` | `float` | `-` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__post_init__` | **public** | `L21` | `7` | `() -> None` | - |
| `intersects` | **public** | `L36` | `4` | `(other) -> bool` | - |
| `union` | **public** | `L45` | `6` | `(rects) -> 'Rect2D'` | - |

##### `SpatialNoteItem` (`L57`)

| Field | Type | Default |
|---|---|---|
| `noteIndex` | `int` | `-` |
| `note` | `NoteEvent` | `-` |
| `instRank` | `int` | `-` |
| `family` | `str` | `-` |
| `bbox` | `Rect2D` | `-` |

##### `_RTreeNode` (`L66`)

| Field | Type | Default |
|---|---|---|
| `bbox` | `Rect2D` | `-` |
| `children` | `list['_RTreeNode']` | `field(default_factory=list)` |
| `items` | `list[SpatialNoteItem]` | `field(default_factory=list)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `isLeaf` | **public** | `L72` | `1` | `() -> bool` | - |

##### `RTree2D` (`L136`) — Sort-Tile-Recursive (STR) 2D R-Tree over (timeSec, instRank) note geometry.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L144` | `10` | `(notes, preset, maxEntries) -> None` | - |
| `__len__` | **public** | `L180` | `1` | `() -> int` | - |
| `height` | **public** | `L184` | `4` | `() -> int` | - |
| `_bulkLoadStr` | internal | `L194` | `4` | `(items) -> _RTreeNode` | - |
| `queryRect` | **public** | `L211` | `7` | `(tMin, tMax, yMin, yMax) -> list[SpatialNoteItem]` | Return all SpatialNoteItems intersecting the validated 2D query box, sorted deterministically. |
| `queryInstrumentRange` | **public** | `L241` | `7` | `(tStart, tEnd, instrumentId) -> list[SpatialNoteItem]` | Exact [tStart, tEnd] range query along a single instrument staff (no center/radius drift). |
| `queryFamilyRange` | **public** | `L255` | `7` | `(tStart, tEnd, family) -> list[SpatialNoteItem]` | Exact [tStart, tEnd] range query across all instruments in a normalized orchestral family. |
| `queryTimeCircle` | **public** | `L270` | `4` | `(tCenter, radiusSec, instrumentId) -> list[SpatialNoteItem]` | Horizontal temporal sweep along a single instrument staff. |
| `queryEnsembleCircle` | **public** | `L282` | `4` | `(tCenter, radiusSec, family) -> list[SpatialNoteItem]` | Vertical ensemble sweep across all instruments in a given orchestral family. |
| `queryDualCircle` | **public** | `L294` | `1` | `(tCenter, timeRadiusSec, verticalRadiusSec, instrumentId, family) -> tuple[list[Spatial...` | Execute orthogonal temporal (Circle 1) and vertical-family (Circle 2) R-Tree queries. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `buildInstrumentRankMap` | **public** | `L76` | `11` | `(preset) -> tuple[dict[str, int], dict[str, tuple[int, int]]]` | Assign contiguous vertical 2D Y-ranks grouped by orchestral family (woodwinds -> brass -> percussion -> keyboard -> strings) so vertical |
| `_packStrLevel` | internal | `L112` | `4` | `(entries, getBbox, makeNode, maxEntries) -> list[_RTreeNode]` | Apply full 2D Sort-Tile-Recursive (STR) strip tiling preserving both T and Y locality. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [30. Standard Meter Beaming Rules](30-Standard-Meter-Beaming-Rules.md) | Next: [32. GlobalController Routing Policy](32-GlobalController-Routing-Policy.md)
