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
- **Owned Tree Nodes**: `3` module(s) (`GridGateRules.py, GridViterbiDP.py, __init__.py`)
- **Graphify Community Membership**: `Community 140`, `Community 150`, `Community 180`
- **Live AST Footprint**: `45` Graphify symbol nodes, `371` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py (11)"]
    UP_engine_conductor_ChordSlotHelpers_py["ChordSlotHelpers.py (6)"]
    UP_engine_conductor_VoiceSlotCleaner_py["VoiceSlotCleaner.py (3)"]
    UP_engine_conductor_ChordClusterMerger_py["ChordClusterMerger.py (1)"]
    UP_engine_conductor_VoiceSlotFillHelpers_py["VoiceSlotFillHelpers.py (1)"]
    UP_engine_coupled_RedNoteSlotOverlay_py["RedNoteSlotOverlay.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_GridGateRules_py["GridGateRules.py"]
    OW_engine_conductor_GridViterbiDP_py["GridViterbiDP.py"]
    OW_engine_conductor___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (8)"]
    DN_engine_conductor_RTree2D_py["RTree2D.py (5)"]
    DN_engine_Config_py["Config.py (4)"]
    DN_engine_conductor_BeamingRules_py["BeamingRules.py (4)"]
    DN_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py (4)"]
    DN_engine_conductor_ConductorPass_py["ConductorPass.py (3)"]
  end
  OW_engine_conductor_GridViterbiDP_py --> OW_engine_conductor_GridGateRules_py
  UP_engine_conductor_ChordClusterMerger_py --> OW_engine_conductor_GridGateRules_py
  OW_engine_conductor_GridGateRules_py --> DN_engine_Schema_py
  UP_engine_conductor_RhythmQuantizer_py --> OW_engine_conductor_GridViterbiDP_py
  UP_engine_conductor_ChordSlotHelpers_py --> OW_engine_conductor_GridViterbiDP_py
  UP_engine_conductor_VoiceSlotCleaner_py --> OW_engine_conductor_GridViterbiDP_py
  UP_engine_conductor_VoiceSlotFillHelpers_py --> OW_engine_conductor_GridViterbiDP_py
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
| `engine/conductor/RhythmQuantizer.py` | `11` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/ChordSlotHelpers.py` | `6` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/VoiceSlotCleaner.py` | `3` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/ChordClusterMerger.py` | `1` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/VoiceSlotFillHelpers.py` | `1` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `1` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `8` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/conductor/RTree2D.py` | `5` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/Config.py` | `4` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/conductor/BeamingRules.py` | `4` | [30-Standard-Meter-Beaming-Rules](30-Standard-Meter-Beaming-Rules.md) |
| `engine/conductor/RhythmQuantizer.py` | `4` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/ConductorPass.py` | `3` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/GlobalController.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/structure/BeatTracker.py` | `3` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_grid_viterbi_dp_unit.py` | `27` |
| `tests/test_cp4d_6_5b_rhythm_anatomy_downbeat.py` | `7` |
| `tests/test_cp4d_w4_rhythm_quantization_flow.py` | `6` |
| `tests/test_s09_5a_forensic_repairs.py` | `6` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_cp4d_w7a_rhythm_cadenza_unchord.py` | `2` |
| `tests/test_rhythm_quantizer_hardening.py` | `2` |
| `tests/test_conductor_pass_and_rtree_unit.py` | `1` |
| `tests/test_global_controller_unit.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/GridGateRules.py` | `engine.conductor.GridGateRules` | `325` | `13` | `C140` | `152` | `6` | `0` | `0` / `26` |
| `engine/conductor/GridViterbiDP.py` | `engine.conductor.GridViterbiDP` | `475` | `15` | `C140` | `204` | `3` | `0` | `4` / `14` |
| `engine/conductor/NeuralGridPrior.py` | `engine.conductor.NeuralGridPrior` | `235` | `9` | `C159` | `95` | `7` | `2` | `3` / `6` |
| `engine/conductor/__init__.py` | `engine.conductor` | `49` | `0` | `C150` | `22` | `0` | `0` | `0` / `0` |

### `engine/conductor/GridGateRules.py`

> Beat-attack clustering, 32nd/triplet gating, and duration helpers for `GridViterbiDP`.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DIVISIONS_PER_QUARTER` | `L10` | `24` |
| `_GRID_STEPS` | `L13` | `{'1/16': 6, '1/12': 8, '1/24': 4, '1/32': 3}` |
| `_GRID_SUBDIVS` | `L14` | `{'1/16': 4, '1/12': 3, '1/24': 6, '1/32': 8}` |
| `_GRID_BASE_PENALTY` | `L15` | `{'1/16': 0.0, '1/12': 0.022, '1/24': 0.055, '1/32': 0.14}` |
| `_GRIDS` | `L16` | `('1/16', '1/12', '1/24', '1/32')` |
| `_BINARY_3SUBSETS` | `L17` | `((0.25, 0.5), (0.25, 0.75), (0.5, 0.75))` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_gridStepForDivisions` | internal | `L20` | `2` | `(gName, divisionsPerQuarter) -> float` | - |
| `_snapBeatFractionError` | internal | `L26` | `1` | `(fracBeats, stepDivs) -> float` | Mean quantization error (in quarter-note beat units) for a fractional beat position. |
| `_shouldSplitAttackGroup` | internal | `L33` | `10` | `(grp, it, tolBeats, stepwiseTolBeats) -> bool` | - |
| `_clusterBeatNoteAttacks` | internal | `L51` | `6` | `(items, tolBeats, stepwiseTolBeats) -> list[float]` | Pitch-motion-aware single-voice attack clustering inside one beat (`(fracInBeat, midiPitch, durBeats)`). |
| `_bucketRawBeatOnsets` | internal | `L70` | `7` | `(notes, tempoBpm, nBeats, bts) -> list[dict[int, list[tuple[float, int, float]]]]` | Bucket note onsets into `[0, nBeats)` per `voice` in beat units, skipping out-of-range anacrusis/tail. |
| `_selectDominantBeatAttacks` | internal | `L89` | `3` | `(voiceBuckets) -> list[float]` | Cluster each voice independently and return the densest voice's attacks for this beat. |
| `_computeBeatMedianDts` | internal | `L97` | `5` | `(beatAttacks) -> list[float]` | - |
| `_isCleanBinary16thBeat` | internal | `L109` | `3` | `(att) -> bool` | - |
| `_hasBinaryNeighborContext` | internal | `L116` | `5` | `(bi, beatAttacks) -> tuple[bool, bool]` | - |
| `_trimLateAnticipationForTriplet` | internal | `L123` | `6` | `(att) -> list[float]` | - |
| `_isBinaryAlignedTriple` | internal | `L133` | `4` | `(att) -> bool` | - |
| `_isBriskIsolatedTriplet3` | internal | `L139` | `6` | `(f0, loD, span, ratio, anyBinNbr, att) -> bool` | - |
| `_isShiftInvariantTriplet3` | internal | `L145` | `11` | `(att, anyBinNbr) -> bool` | - |
| `_isContextualTriplet2` | internal | `L164` | `14` | `(att, bothBinNbr, hasTripletNbr) -> bool` | - |
| `_isCompactSextupletCell` | internal | `L180` | `11` | `(att) -> bool` | - |
| `_detectClearTripletBeats` | internal | `L195` | `10` | `(beatAttacks) -> list[bool]` | Shift-invariant relative-IOI triple-subdivision (`1/12`) detector with neighbor-binary guard. |
| `_neighborDensityFlags` | internal | `L211` | `7` | `(bIdx, nAttacks) -> tuple[bool, bool]` | - |
| `_computeBeatDurationsAndMedian` | internal | `L222` | `13` | `(nBeats, tempoBpm, beatTimesSec) -> tuple[list[float], float]` | - |
| `_localMedianBeatDur` | internal | `L252` | `3` | `(beatDurs, bIdx, fallback) -> float` | Compute local 5-beat window median duration so multi-tempo Adagio sections stay tempo-relative. |
| `_hasBothDenseNeighbors` | internal | `L264` | `4` | `(bIdx, nAttacks, minCnt) -> bool` | - |
| `_hasAnyDenseNeighbor` | internal | `L268` | `4` | `(bIdx, nAttacks, minCnt) -> bool` | - |
| `_isMetronomic32ndAttacks` | internal | `L272` | `3` | `(attacks) -> bool` | - |
| `_isGenuine32ndBeat` | internal | `L279` | `15` | `(bIdx, cnt, mdt, nAttacks, beatDurs, medianSpb, inSextupletCtx, pop124, attacks) -> bool` | - |
| `_isBinary16thWithGrace` | internal | `L302` | `9` | `(attacks) -> bool` | Detect a crisp 4-sixteenth beat carrying 1 extra short grace/ornament attack (cnt == 5). |

### `engine/conductor/GridViterbiDP.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_CROSS_HAND_SYNC_BONUS` | `L34` | `-0.028` |
| `_CROSS_HAND_SYNC_MIN_RHO` | `L35` | `0.65` |
| `_CROSS_HAND_SYNC_TOL_FRAC` | `L36` | `0.22` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_hasExclusiveTupletSync` | internal | `L39` | `13` | `(attacks, pGrid, tol) -> bool` | - |
| `_computeCrossHandSyncBonus` | internal | `L61` | `15` | `(bIdx, gName, attacks, partnerBeatGrids, partnerBeatAttacks) -> tuple[float, bool]` | Bilateral cross-hand subdivision synchrony prior (0.0 on true 3:4 / 2:3 / 6:4 polyrhythms). |
| `_gateSextupletPenalty` | internal | `L92` | `13` | `(cnt, isGenuine32nd, nbrDense, bothNbrDense, basePen, isGrace16th, partnerSyncActive, isComp...` | - |
| `_gateGridBasePenalty` | internal | `L115` | `14` | `(gName, cnt, isGenuine32nd, nbrDense, bothNbrDense, isTriplet, isGrace16th, partnerSyncActiv...` | Strict density + cadence gating separating 1/32, 1/24 sextuplets, 1/12 triplets, and 1/16. |
| `_resolveMeasureNumber` | internal | `L146` | `5` | `(bIdx, beatsPerMeasure, attacks, downbeatBeatIndices) -> int` | Map beat index to 1-based measure number supporting fractional /8 meters and anacrusis. |
| `_computePopulisGridBonus` | internal | `L162` | `12` | `(bIdx, gName, cnt, isGenuine32nd, isTriplet, populisPreferredGrids, beatsPerMeasure, attacks...` | Per-staff compatibility guard preventing RH sextuplets from forcing 1/24 onto sparse LH beats. |
| `_isPopulisSextupletBar` | internal | `L190` | `6` | `(populisPreferredGrids, mNum) -> bool` | - |
| `_resolveCrossHandSyncForBeat` | internal | `L199` | `5` | `(bIdx, gName, attacks, nAttacks, partnerBeatGrids, partnerBeatAttacks) -> tuple[float, bool]` | - |
| `_beatGridEmissionCost` | internal | `L214` | `12` | `(bIdx, gName, beatAttacks, nAttacks, medDts, isClearTriplet, populisPreferredGrids, beatsPer...` | - |
| `_viterbiTransitionCost` | internal | `L269` | `8` | `(ps, s, g, b, isClearTriplet, switchPen) -> float` | - |
| `_validateViterbiInputs` | internal | `L282` | `14` | `(nBeats, switchPen, medianSpb, beatsPerMeasure, beatDurs, beatAttacks) -> None` | - |
| `_runViterbiGridDp` | internal | `L300` | `12` | `(nBeats, beatAttacks, nAttacks, medDts, isClearTriplet, switchPen, populisPreferredGrids, be...` | - |
| `extractBeatAttackGrid` | **public** | `L343` | `3` | `(notes, tempoBpm, totalBeats, beatTimesSec) -> list[list[float]]` | Extract per-beat dominant-voice fractional onset attacks for cross-hand synchrony coupling. |
| `selectOptimalBeatGridsDp` | **public** | `L355` | `4` | `(notes, tempoBpm, totalBeats, cfg, beatTimesSec, populisPreferredGrids, beatsPerMeasure, div...` | Per-staff deterministic Viterbi DP beat-grid selector with optional bilateral cross-hand sync. |
| `resolvePairedHandMap` | **public** | `L380` | `4` | `(instIds) -> dict[str, str]` | - |
| `precomputeBilateralPartnerGrids` | **public** | `L391` | `2` | `(normalNotesByInst, pairMap, tempoBpm, totalBeats, cfg, beatTimesSec, populisPreferredGrids,...` | - |
| `_snapBeatPosToGrid` | internal | `L415` | `7` | `(beatPos, beatGrids, beatsPerMeasure, isRunNote, clampEof, divisionsPerQuarter) -> tuple[int...` | - |
| `_snapDivToOwnBeatGrid` | internal | `L454` | `5` | `(absDiv, beatGrids, clampEof, divisionsPerQuarter) -> tuple[int, GridName]` | Guarantee `absDiv` lies strictly on the grid step of the beat it inhabits. |

### `engine/conductor/NeuralGridPrior.py`

> Pure-NumPy zero-alloc folded-BN Dilated-TCN per-beat rhythmic subdivision prior (`[B, 24] -> bounded potentials [B, 4]` in `[-0.036, +0.052]`, empty beats strictly `0.0`, calibrated unweighted Bayes `(T=1.4759, priorBias)`, `val_acc = 90.77%`, `0%` piece-leak split, `17` holdouts excluded, suppressing `23.2 ms` hop-aliasing sextuplets).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_GRID_PRIOR_MODEL_PATH` | `L14` | `DATA_DIR / 'models' / 'edge_heads' / 'grid_subdiv_tcn_v1.safetensors'` |
| `GRID_PRIOR_FEATURE_DIM` | `L15` | `24` |
| `GRID_PRIOR_DILATIONS` | `L16` | `(1, 2, 4, 8, 16)` |
| `GRID_PRIOR_CLASSES` | `L17` | `('1/16', '1/12', '1/24', '1/32')` |
| `_GRID_PRIOR_NUM_CLASSES` | `L18` | `4` |
| `_GRID_PRIOR_STEPS` | `L19` | `(6.0, 8.0, 4.0, 3.0)` |
| `_GRID_WEIGHT_CACHE` | `L44` | `{}` |

#### Classes & Complete Data Contracts

##### `GridTcnBlockWeights` (`L23`)

| Field | Type | Default |
|---|---|---|
| `dilation` | `int` | `-` |
| `dwW0` | `np.ndarray` | `-` |
| `dwW1` | `np.ndarray` | `-` |
| `dwW2` | `np.ndarray` | `-` |
| `dwBias` | `np.ndarray` | `-` |
| `pwWeightT` | `np.ndarray` | `-` |
| `pwBias` | `np.ndarray` | `-` |

##### `DilatedTcnGridWeights` (`L34`)

| Field | Type | Default |
|---|---|---|
| `stemWeightT` | `np.ndarray` | `-` |
| `stemBias` | `np.ndarray` | `-` |
| `blocks` | `tuple[GridTcnBlockWeights, ...]` | `-` |
| `headWeightT` | `np.ndarray` | `-` |
| `headBias` | `np.ndarray` | `-` |
| `temperature` | `float` | `-` |
| `defaultLambda` | `float` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_fillExclusiveTupletHits` | internal | `L47` | `10` | `(row, att, invCnt) -> None` | Compute exclusive triplet/sextuplet slot hit fractions. |
| `_singleBeatGridFeatures` | internal | `L54` | `9` | `(att, spb, localMedSpb) -> np.ndarray` | Extract 24-D subdivision/IOI/grid-residual feature vector for one beat. |
| `extractBeatGridFeatures` | **public** | `L81` | `5` | `(beatAttacks, beatDurs, medianSpb) -> np.ndarray` | Extract `[B, 24]` float32 per-beat rhythmic features for `NeuralGridPrior`. |
| `_forwardGridTcn` | internal | `L101` | `3` | `(feats, w) -> np.ndarray` | Folded-BN Dilated-TCN forward pass producing `[B, 4]` grid logits. |
| `_requireTensor` | internal | `L125` | `3` | `(reader, key, expectedNdim) -> np.ndarray` | Fail-loud finite float32 tensor loader. |
| `_parsePosMeta` | internal | `L132` | `3` | `(meta, key, defaultVal, minVal) -> float` | Fail-loud positive metadata parser. |
| `_loadGridBlocks` | internal | `L139` | `2` | `(reader, dilations) -> tuple[GridTcnBlockWeights, ...]` | Load all folded depthwise/pointwise TCN blocks. |
| `loadNeuralGridPrior` | **public** | `L160` | `10` | `(modelPath) -> DilatedTcnGridWeights \| None` | Cached fail-loud loader for `grid_subdiv_tcn_v1.safetensors` (`None` only if absent). |
| `predictBeatGridPotentials` | **public** | `L198` | `4` | `(beatAttacks, beatDurs, medianSpb, *, weights, modelPath) -> np.ndarray \| None` | Return bounded `[B, 4]` unary potentials in `[-0.036, +0.052]` for `GridViterbiDP`. |

### `engine/conductor/__init__.py`

**Package Re-Exports**:

- From `engine.conductor.BeamingRules`: `BeamableToken`, `computeMeasureBeams`, `meterBeatGroupsDivs`
- From `engine.conductor.ConductorPass`: `ConductorReport`, `runConductorPass`
- From `engine.conductor.GlobalController`: `EnsembleTier`, `FeatureRoutingPlan`, `GlobalControllerReport`, `InstrumentArchetype`, `classifyInstrumentArchetype`, `planFeatureRouting`, `runGlobalController`
- From `engine.conductor.RhythmQuantizer`: `DIVISIONS_PER_QUARTER`, `BarlineSegment`, `GridName`, `quantizeGraphDp`, `selectOptimalBeatGridsDp`, `splitSlotAcrossBarlines`
- From `engine.conductor.RTree2D`: `Rect2D`, `RTree2D`, `SpatialNoteItem`, `buildInstrumentRankMap`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [26. Eigen Anomalies & Dual-Band Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) | Next: [28. Rhythm Quantizer & Tie Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md)
