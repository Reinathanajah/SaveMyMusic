# 27. Grid Viterbi DP Quantizer

> Bar-adaptive Viterbi dynamic programming across 1/16, 1/12, 1/24 (sextuplet), and 1/32 rhythmic grids in `GridViterbiDP.py`.

## Adaptive Rhythmic Grid Selection

A single fixed 16th-note grid destroys triplets and Chopin/Liszt sextuplets (`1/24`), whereas an unconstrained `1/32` grid turns slight human rubato into unreadable 32nd-note rest soup. `engine/conductor/GridViterbiDP.py` models rhythmic grid selection per measure (and per staff/instrument) as a **4-state Viterbi Dynamic Program** over exact integer division grids (`divisionsPerQuarter = 24`):

| Grid State | Division Step (`div`) | Musical Meaning | Complexity Prior |
|---|---:|---|---|
| `1/16` | `6` | Standard duple 16th-note grid | Baseline (`0.0`) |
| `1/12` | `8` | Triplet 8th-note grid (3 per quarter) | Mild penalty |
| `1/24` | `4` | Sextuplet 16th-note grid (6 per quarter) | Density-gated |
| `1/32` | `3` | Virtuoso 32nd-note subdivision | Density-gated + `dpComplexityPenalty` |

## Objective Formulation

For bar $m$ and candidate grid $g \in \{\text{1/16}, \text{1/12}, \text{1/24}, \text{1/32}\}$:

$$
J(m, g) = \text{SnapRMSE}(m, g) + \lambda_{\text{complex}}(g) + \min_{g'} \left[ J(m-1, g') + \lambda_{\text{switch}} \cdot \mathbb{I}[g \neq g'] \right]
$$

where `dpSwitchPenalty = 0.025` prevents jittery bar-by-bar oscillation between duple and tuple grids, and Populis thematic motif anchors (`populisPreferredGrids`) reinforce consistent rhythmic notation across recapitulated phrases.

## Mathematical Formulations & Subdivision Grid Viterbi DP

`GridViterbiDP.py` selects the **optimal per-beat rhythmic grid** `g_b in {1/4, 1/8, 1/12, 1/16, 1/24, 1/32}` (binary vs triplet/sextuplet) by minimizing **timing snap error** plus **subdivision complexity** and **grid-switching penalty**:

$$
E(g_{1:B}) = \sum_{b=1}^{B} \left[ \sum_{n \in b} \left(\frac{t_n - Q_{g_b}(t_n)}{\Delta_b}\right)^2 + \lambda_{\text{comp}} C(g_b) + \lambda_{\text{sw}} \mathbb{1}[g_b \neq g_{b-1}] \right]
$$

- **Tuplet Preservation**: Explicit `1/12` (triplet) and `1/24` (sextuplet) states prevent virtuoso Chopin/Liszt sextuplets from collapsing onto ragged `1/16` grids.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `2` module(s) (`GridViterbiDP.py, __init__.py`)
- **Graphify Community Membership**: `Community 0`, `Community 3`, `Community 32`, `Community 89`
- **Live AST Footprint**: `21` Graphify symbol nodes, `148` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py (9)"]
    UP_engine_conductor_ChordSlotHelpers_py["ChordSlotHelpers.py (6)"]
    UP_engine_conductor_VoiceSlotCleaner_py["VoiceSlotCleaner.py (4)"]
    UP_engine_coupled_RedNoteSlotOverlay_py["RedNoteSlotOverlay.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_GridViterbiDP_py["GridViterbiDP.py"]
    OW_engine_conductor___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_conductor_RTree2D_py["RTree2D.py (5)"]
    DN_engine_Schema_py["Schema.py (4)"]
    DN_engine_conductor_BeamingRules_py["BeamingRules.py (4)"]
    DN_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py (4)"]
    DN_engine_Config_py["Config.py (3)"]
    DN_engine_conductor_ConductorPass_py["ConductorPass.py (3)"]
  end
  UP_engine_conductor_RhythmQuantizer_py --> OW_engine_conductor_GridViterbiDP_py
  UP_engine_conductor_ChordSlotHelpers_py --> OW_engine_conductor_GridViterbiDP_py
  UP_engine_conductor_VoiceSlotCleaner_py --> OW_engine_conductor_GridViterbiDP_py
  UP_engine_coupled_RedNoteSlotOverlay_py --> OW_engine_conductor_GridViterbiDP_py
  OW_engine_conductor_GridViterbiDP_py --> DN_engine_Schema_py
  OW_engine_conductor_GridViterbiDP_py --> DN_engine_Config_py
  OW_engine_conductor___init___py --> DN_engine_conductor_RTree2D_py
  OW_engine_conductor___init___py --> DN_engine_conductor_BeamingRules_py
  OW_engine_conductor___init___py --> DN_engine_conductor_RhythmQuantizer_py
  OW_engine_conductor___init___py --> DN_engine_conductor_ConductorPass_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/RhythmQuantizer.py` | `9` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/ChordSlotHelpers.py` | `6` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/VoiceSlotCleaner.py` | `4` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `1` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/RTree2D.py` | `5` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/Schema.py` | `4` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/conductor/BeamingRules.py` | `4` | [30-Standard-Meter-Beaming-Rules](30-Standard-Meter-Beaming-Rules.md) |
| `engine/conductor/RhythmQuantizer.py` | `4` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/Config.py` | `3` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/conductor/ConductorPass.py` | `3` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/GlobalController.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/structure/BeatTracker.py` | `3` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s09_5a_forensic_repairs.py` | `6` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/GridViterbiDP.py` | `engine.conductor.GridViterbiDP` | `457` | `12` | `C32` | `129` | `4` | `0` | `1` / `18` |
| `engine/conductor/__init__.py` | `engine.conductor` | `49` | `0` | `C3` | `19` | `0` | `0` | `0` / `0` |

### `engine/conductor/GridViterbiDP.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DIVISIONS_PER_QUARTER` | `L10` | `24` |
| `_GRID_STEPS` | `L13` | `{'1/16': 6, '1/12': 8, '1/24': 4, '1/32': 3}` |
| `_GRID_BASE_PENALTY` | `L21` | `{'1/16': 0.0, '1/12': 0.022, '1/24': 0.055, '1/32': 0.14}` |
| `_GRIDS` | `L27` | `('1/16', '1/12', '1/24', '1/32')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_snapBeatFractionError` | internal | `L30` | `1` | `(fracBeats, stepDivs) -> float` | Mean quantization error (in quarter-note beat units) for a fractional beat position. |
| `_clusterBeatOnsets` | internal | `L37` | `4` | `(fracs, tolBeats) -> list[float]` | Collapse simultaneous chord notes into unique rhythmic attack positions inside one beat. |
| `_shouldSplitAttackGroup` | internal | `L54` | `10` | `(grp, it, tolBeats, stepwiseTolBeats) -> bool` | - |
| `_clusterBeatNoteAttacks` | internal | `L73` | `6` | `(items, tolBeats, stepwiseTolBeats) -> list[float]` | Pitch-motion-aware attack clustering inside one beat: |
| `_bucketRawBeatOnsets` | internal | `L102` | `5` | `(notes, tempoBpm, nBeats, bts) -> list[list[tuple[float, int, float]]]` | - |
| `_computeBeatMedianDts` | internal | `L126` | `5` | `(beatAttacks) -> list[float]` | - |
| `_detectClearTripletBeats` | internal | `L138` | `11` | `(beatAttacks) -> list[bool]` | Identify unmistakable triple-subdivision (`1/12`) beats (e.g., isolated 3:2 march/melodic triplets). |
| `_neighborDensityFlags` | internal | `L155` | `7` | `(bIdx, nAttacks) -> tuple[bool, bool]` | - |
| `_computeBeatDurationsAndMedian` | internal | `L166` | `7` | `(nBeats, tempoBpm, beatTimesSec) -> tuple[list[float], float]` | - |
| `_isGenuine32ndBeat` | internal | `L189` | `12` | `(bIdx, cnt, mdt, nAttacks, beatDurs, medianSpb, inSextupletCtx) -> bool` | - |
| `_gateSextupletPenalty` | internal | `L205` | `10` | `(cnt, isGenuine32nd, nbrDense, bothNbrDense, basePen) -> tuple[float \| None, float]` | - |
| `_gateGridBasePenalty` | internal | `L223` | `10` | `(gName, cnt, isGenuine32nd, nbrDense, bothNbrDense, isTriplet) -> tuple[float \| None, float]` | Strict density + cadence gating separating 1/32, 1/24 sextuplets, 1/12 triplets, and 1/16. |
| `_computePopulisGridBonus` | internal | `L248` | `12` | `(bIdx, gName, cnt, isGenuine32nd, isTriplet, populisPreferredGrids, beatsPerMeasure, attacks...` | Per-staff compatibility guard: never let RH sextuplets force 1/24 onto a sparse LH or 4-note 1/16 beat! |
| `_beatGridEmissionCost` | internal | `L276` | `11` | `(bIdx, gName, beatAttacks, nAttacks, medDts, isClearTriplet, populisPreferredGrids, beatsPer...` | - |
| `_viterbiTransitionCost` | internal | `L325` | `6` | `(ps, s, g, b, isClearTriplet, switchPen) -> float` | - |
| `_runViterbiGridDp` | internal | `L341` | `10` | `(nBeats, beatAttacks, nAttacks, medDts, isClearTriplet, switchPen, populisPreferredGrids, be...` | - |
| `selectOptimalBeatGridsDp` | **public** | `L386` | `5` | `(notes, tempoBpm, totalBeats, cfg, beatTimesSec, populisPreferredGrids, beatsPerMeasure) ->...` | Sprint 6 Per-Staff Deterministic Viterbi DP Beat-Grid Selector over {'1/16', '1/12', '1/24', '1/32'}. |
| `_snapBeatPosToGrid` | internal | `L430` | `2` | `(beatPos, beatGrids, beatsPerMeasure, isRunNote) -> tuple[int, GridName]` | - |
| `_snapDivToOwnBeatGrid` | internal | `L449` | `1` | `(absDiv, beatGrids) -> tuple[int, GridName]` | Guarantee `abs_div` lies strictly on the grid step of the beat it inhabits (divides 24). |

### `engine/conductor/__init__.py`

**Package Re-Exports**:

- From `engine.conductor.BeamingRules`: `BeamableToken`, `computeMeasureBeams`, `meterBeatGroupsDivs`
- From `engine.conductor.ConductorPass`: `ConductorReport`, `runConductorPass`
- From `engine.conductor.GlobalController`: `EnsembleTier`, `FeatureRoutingPlan`, `GlobalControllerReport`, `InstrumentArchetype`, `classifyInstrumentArchetype`, `planFeatureRouting`, `runGlobalController`
- From `engine.conductor.RhythmQuantizer`: `DIVISIONS_PER_QUARTER`, `BarlineSegment`, `GridName`, `quantizeGraphDp`, `selectOptimalBeatGridsDp`, `splitSlotAcrossBarlines`
- From `engine.conductor.RTree2D`: `Rect2D`, `RTree2D`, `SpatialNoteItem`, `buildInstrumentRankMap`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [26. Eigen Anomalies & Dual-Band Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) | Next: [28. Rhythm Quantizer & Tie Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md)
