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

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/conductor/RTree2D.py` | `engine.conductor.RTree2D` | 238 | 9 | 4 | 1 |
| `engine/conductor/ConductorPass.py` | `engine.conductor.ConductorPass` | 424 | 15 | 1 | 12 |

### `engine/conductor/RTree2D.py`
#### Classes & Data Contracts

- **`Rect2D`**: Axis-aligned 2D bounding box in (time_sec, instrument_rank) score space.
  - Fields: `tMin`, `tMax`, `yMin`, `yMax`
  - Methods: `intersects(other)`, `union(rects)`
- **`SpatialNoteItem`**
  - Fields: `noteIndex`, `note`, `instRank`, `family`, `bbox`
- **`_RTreeNode`**
  - Fields: `bbox`, `children`, `items`
  - Methods: `isLeaf()`
- **`RTree2D`**: Sort-Tile-Recursive (STR) 2D R-Tree over (time_sec, instrument_rank) note geometry.
  - Methods: `height()`, `queryRect(tMin, tMax, yMin, yMax)`, `queryTimeCircle(tCenter, radiusSec, instrumentId)`, `queryEnsembleCircle(tCenter, radiusSec, family)`, `queryDualCircle(tCenter, timeRadiusSec, verticalRadiusSec, instrumentId, family)`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `buildInstrumentRankMap` | `(preset)` | 6 | Assign contiguous vertical 2D Y-ranks grouped by orchestral family |

### `engine/conductor/ConductorPass.py`
#### Classes & Data Contracts

- **`ConductorReport`**
  - Fields: `familyPromotions`, `hairpins`, `tempoCurves`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `runConductorPass` | `(graph, preset, structure, cfg, enableCircle2FamilyPromotion)` -> `tuple[CandidateNoteGraph, ConductorReport]` | 14 | Execute the Dual-Circle 2D R-Tree Conducting Pass: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [30. Standard Meter Beaming Rules](30-Standard-Meter-Beaming-Rules.md) | Next: [32. GlobalController Routing Policy](32-GlobalController-Routing-Policy.md)
