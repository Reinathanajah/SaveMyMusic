# 27. Grid Viterbi DP Quantizer, Gate Rules & `GridSubdivPrior v2`

> Per-beat 4-state Viterbi DP (`GridViterbiDP.py`), shift-invariant tuplet/binary gate rules (`GridGateRules.py`), and pure-NumPy dilated-TCN `GridSubdivPrior v2` (`NeuralGridPrior.py`).

## Adaptive Rhythmic Grid Architecture

1. **`engine/conductor/GridGateRules.py`**: Performs attack clustering, shift-invariant relative-IOI triplet detection with neighbor-binary context guard (`P4D-13`), binary 16th-with-grace detection (`minDt = 0.14`), compact sextuplet checks, and genuine 32nd-note gating.
2. **`engine/conductor/NeuralGridPrior.py` (Track-2 `T4` Edge Head)**: Runs pure-NumPy folded-BN Dilated-TCN `GridSubdivPrior v2` (`15,172` params, `57.2 KB`, `24D` beat snap/collision/IOI/exclusive-tuplet features, `dilations=(1,2,4,8,16)`, `90.77%` Val, empty-beat potentials zeroed).
3. **`engine/conductor/GridViterbiDP.py`**: Solves exact 4-state Viterbi DP across `{"1/16", "1/12", "1/24", "1/32"}` (`divisionsPerQuarter = 24`, steps `{6, 8, 4, 3}`) fusing `GridGateRules`, `NeuralGridPrior` potentials, Populis anchors, and **bilateral cross-hand subdivision synchrony coupling** (`_computeCrossHandSyncBonus`, `rhoSync >= 0.65 -> -0.028`, `0.0` on true polyrhythms, `P4D-15`).

## Mathematical Formulations & Subdivision Grid Viterbi DP + Track-2 `T4` `GridSubdivPrior v2`

`GridViterbiDP.py`, `GridGateRules.py`, and `NeuralGridPrior.py` select the optimal per-beat rhythmic grid `g_b in {1/16, 1/12, 1/24, 1/32}` (`divisionsPerQuarter = 24`, steps `{6, 8, 4, 3}`) by minimizing **snap RMSE**, **density-gated complexity**, **cross-hand synchrony**, **switch penalty**, and **neural log-prior**:

$$
E(g_{1:B}) = \sum_{b=1}^{B} \left[ \text{SnapRMSE}(b, g_b) + C_{\text{gate}}(b, g_b) + B_{\text{sync}}(b, g_b) - \lambda_{\text{NN}} \ln p_{\text{TCN}}(g_b \mid X_b) + \lambda_{\text{sw}} \mathbb{1}[g_b \neq g_{b-1}] \right]
$$

- **Bilateral Cross-Hand Subdivision Synchrony Coupling (`GridViterbiDP._computeCrossHandSyncBonus`, `P4D-15`)**: Computes the fraction `rho_sync` of the sparser hand's attacks falling within `+-0.22 * slotDur` of the denser partner hand's locked grid (`1/24`, `1/12`, or `1/16`) with exclusive-tuplet verification:

$$
B_{\text{sync}}(b, g) = \begin{cases} -0.028 & g = g_{\text{partner}} \;\land\; \rho_{\text{sync}} \ge 0.65 \;\land\; \text{exclusiveTupletSync}(b, g) \\ 0.0 & \text{otherwise (preserves true 3:4 / 2:3 polyrhythms!)} \end{cases}
$$

- **Shift-Invariant Relative-IOI Triplet & Neighbor-Binary Context Guard (`GridGateRules.py`, `P4D-13`)**: Evaluates triplet beat regularity via relative inter-onset ratios (invariant to rubato onset shift) while rejecting false `3:2` beats sitting on binary `{0, 0.25, 0.50, 0.75}` slots inside neighboring `4x16th` bars; offset-centered uniform subdivision veto (`1.65x`) blocks gap-collapse artifacts.
- **Domain-2 `E-H3` `GridSubdivPrior v3` Folded-BN Dilated-TCN (`NeuralGridPrior.py`, `W4A-01`, `15,172` params, `62.9 KB` `.npz`, `91.57%` Val)**: Trained directly on `W2` `ChordClusterSSOT` chord-atomic beat streams with Bayes-corrected checkpoint selection (`vLog - ln(clsW)`), executing vectorized `[B, 24]` feature extraction and `5` dilated blocks `d in (1, 2, 4, 8, 16)` in `< 2 ms` pure NumPy (`default_lambda = 0.0240`, bounded unary adjustment in `[-0.036, +0.052]`, retaining `.safetensors` backward compatibility).

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `4` module(s) (`GridGateRules.py, GridViterbiDP.py, NeuralGridPrior.py, __init__.py`)
- **Graphify Community Membership**: `Community 4`, `Community 17`, `Community 23`, `Community 40`, `Community 114`, `Community 120`, `Community 157`
- **Live AST Footprint**: `70` Graphify symbol nodes, `602` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py (14)"]
    UP_engine_conductor_ChordSlotHelpers_py["ChordSlotHelpers.py (6)"]
    UP_engine_conductor_VoiceSlotCleaner_py["VoiceSlotCleaner.py (3)"]
    UP_engine_conductor_ChordClusterMerger_py["ChordClusterMerger.py (1)"]
    UP_engine_conductor_VoiceSlotFillHelpers_py["VoiceSlotFillHelpers.py (1)"]
    UP_engine_coupled_RedNoteSlotOverlay_py["RedNoteSlotOverlay.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_GridGateRules_py["GridGateRules.py"]
    OW_engine_conductor_GridViterbiDP_py["GridViterbiDP.py"]
    OW_engine_conductor_NeuralGridPrior_py["NeuralGridPrior.py"]
    OW_engine_conductor___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (10)"]
    DN_engine_Config_py["Config.py (5)"]
    DN_engine_conductor_RTree2D_py["RTree2D.py (5)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (5)"]
    DN_engine_conductor_BeamingRules_py["BeamingRules.py (4)"]
    DN_engine_conductor_ChordClusterSSOT_py["ChordClusterSSOT.py (4)"]
  end
  OW_engine_conductor_GridViterbiDP_py --> OW_engine_conductor_GridGateRules_py
  UP_engine_conductor_RhythmQuantizer_py --> OW_engine_conductor_GridGateRules_py
  UP_engine_conductor_ChordClusterMerger_py --> OW_engine_conductor_GridGateRules_py
  OW_engine_conductor_GridGateRules_py --> DN_engine_structure_BeatTracker_py
  OW_engine_conductor_GridGateRules_py --> DN_engine_Schema_py
  OW_engine_conductor_GridGateRules_py --> DN_engine_conductor_ChordClusterSSOT_py
  UP_engine_conductor_RhythmQuantizer_py --> OW_engine_conductor_GridViterbiDP_py
  UP_engine_conductor_ChordSlotHelpers_py --> OW_engine_conductor_GridViterbiDP_py
  UP_engine_conductor_VoiceSlotCleaner_py --> OW_engine_conductor_GridViterbiDP_py
  UP_engine_conductor_VoiceSlotFillHelpers_py --> OW_engine_conductor_GridViterbiDP_py
  UP_engine_coupled_RedNoteSlotOverlay_py --> OW_engine_conductor_GridViterbiDP_py
  OW_engine_conductor_GridViterbiDP_py --> DN_engine_Schema_py
  OW_engine_conductor_GridViterbiDP_py --> DN_engine_Config_py
  OW_engine_conductor_GridViterbiDP_py --> OW_engine_conductor_NeuralGridPrior_py
  OW_engine_conductor_NeuralGridPrior_py --> DN_engine_Config_py
  OW_engine_conductor___init___py --> DN_engine_conductor_RTree2D_py
  OW_engine_conductor___init___py --> DN_engine_conductor_BeamingRules_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/RhythmQuantizer.py` | `14` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/ChordSlotHelpers.py` | `6` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/VoiceSlotCleaner.py` | `3` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/ChordClusterMerger.py` | `1` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/VoiceSlotFillHelpers.py` | `1` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `1` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `10` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `5` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/conductor/RTree2D.py` | `5` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/structure/BeatTracker.py` | `5` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/conductor/BeamingRules.py` | `4` | [30-Standard-Meter-Beaming-Rules](30-Standard-Meter-Beaming-Rules.md) |
| `engine/conductor/ChordClusterSSOT.py` | `4` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/RhythmQuantizer.py` | `4` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/ConductorPass.py` | `3` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/GlobalController.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/structure/BarGridSSOT.py` | `3` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/coupled/DomainFusionContract.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_grid_viterbi_dp_unit.py` | `27` |
| `tests/test_w4a_domain2_cpu_edge_heads.py` | `11` |
| `tests/test_blok3_edge_neural_heads.py` | `10` |
| `tests/test_w4d2_08_chord_ssot_and_grid_budget.py` | `9` |
| `tests/test_cp4d_6_5b_rhythm_anatomy_downbeat.py` | `7` |
| `tests/test_cp4d_w4_rhythm_quantization_flow.py` | `6` |
| `tests/test_s09_5a_forensic_repairs.py` | `6` |
| `tests/test_w2_chord_ssot_and_grid_cascade.py` | `6` |
| `tests/test_pre_t5b_blok1_blok2.py` | `5` |
| `tests/test_w4d_core_remediation.py` | `5` |
| `tests/test_cpu_trainer_bugfixes.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_w4b_domain3_dna_matrix_and_kmgat.py` | `3` |
| `tests/test_w4d2_03_bargrid_structure_and_frontend.py` | `3` |
| `tests/test_cp4d_w7a_rhythm_cadenza_unchord.py` | `2` |
| `tests/test_rhythm_quantizer_hardening.py` | `2` |
| `tests/test_conductor_pass_and_rtree_unit.py` | `1` |
| `tests/test_global_controller_unit.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/GridGateRules.py` | `engine.conductor.GridGateRules` | `407` | `15` | `C157` | `197` | `6` | `0` | `1` / `28` |
| `engine/conductor/GridViterbiDP.py` | `engine.conductor.GridViterbiDP` | `530` | `15` | `C157` | `259` | `3` | `0` | `4` / `19` |
| `engine/conductor/NeuralGridPrior.py` | `engine.conductor.NeuralGridPrior` | `332` | `14` | `C120` | `124` | `7` | `2` | `3` / `9` |
| `engine/conductor/__init__.py` | `engine.conductor` | `49` | `0` | `C17` | `22` | `0` | `0` | `0` / `0` |

### `engine/conductor/GridGateRules.py`

> Beat-attack clustering, 32nd/triplet gating, and duration helpers for `GridViterbiDP`.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DIVISIONS_PER_QUARTER` | `L12` | `24` |
| `_GRID_STEPS` | `L15` | `{'1/16': 6, '1/12': 8, '1/24': 4, '1/32': 3}` |
| `_GRID_SUBDIVS` | `L16` | `{'1/16': 4, '1/12': 3, '1/24': 6, '1/32': 8}` |
| `_GRID_BASE_PENALTY` | `L17` | `{'1/16': 0.0, '1/12': 0.022, '1/24': 0.055, '1/32': 0.14}` |
| `_GRIDS` | `L18` | `('1/16', '1/12', '1/24', '1/32')` |
| `_BINARY_3SUBSETS` | `L19` | `((0.25, 0.5), (0.25, 0.75), (0.5, 0.75))` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_gridStepForDivisions` | internal | `L22` | `2` | `(gName, divisionsPerQuarter) -> float` | - |
| `_snapBeatFractionError` | internal | `L28` | `1` | `(fracBeats, stepDivs) -> float` | Mean quantization error (in quarter-note beat units) for a fractional beat position. |
| `_shouldSplitAttackGroup` | internal | `L35` | `10` | `(grp, it, tolBeats, stepwiseTolBeats) -> bool` | - |
| `_clusterBeatNoteAttacks` | internal | `L53` | `6` | `(items, tolBeats, stepwiseTolBeats) -> list[float]` | Pitch-motion-aware single-voice attack clustering inside one beat (`(fracInBeat, midiPitch, durBeats)`). |
| `_bucketRawBeatOnsets` | internal | `L72` | `7` | `(notes, tempoBpm, nBeats, bts) -> list[dict[int, list[tuple[float, int, float]]]]` | Bucket note onsets into `[0, nBeats)` per `voice` in beat units, skipping out-of-range anacrusis/tail. |
| `_selectDominantBeatAttacks` | internal | `L91` | `3` | `(voiceBuckets) -> list[float]` | Cluster each voice independently and return the densest voice's attacks for this beat. |
| `alignNoteOnsetsWithCardPriors` | **public** | `L99` | `12` | `(normalNotes, cardPriors, quarterBts, tempoBpm, secPerBeat, useDynamic, beatsPerMeasure, sca...` | - |
| `_barNumberForBeatIndex` | internal | `L129` | `1` | `(bIdx, beatsPerMeasure, downbeatBeatIndices) -> int` | - |
| `_extractChordAtomicBeatAttacks` | internal | `L136` | `15` | `(notes, tempoBpm, nBeats, bts, barNodeChordCardPriors, beatsPerMeasure, downbeatBeatIndices,...` | Extract per-beat dominant-voice attack positions on canonical chord-atomic clusters. |
| `_computeBeatMedianDts` | internal | `L179` | `5` | `(beatAttacks) -> list[float]` | - |
| `_isCleanBinary16thBeat` | internal | `L191` | `3` | `(att) -> bool` | - |
| `_hasBinaryNeighborContext` | internal | `L198` | `5` | `(bi, beatAttacks) -> tuple[bool, bool]` | - |
| `_trimLateAnticipationForTriplet` | internal | `L205` | `6` | `(att) -> list[float]` | - |
| `_isBinaryAlignedTriple` | internal | `L215` | `4` | `(att) -> bool` | - |
| `_isBriskIsolatedTriplet3` | internal | `L221` | `6` | `(f0, loD, span, ratio, anyBinNbr, att) -> bool` | - |
| `_isShiftInvariantTriplet3` | internal | `L227` | `11` | `(att, anyBinNbr) -> bool` | - |
| `_isContextualTriplet2` | internal | `L246` | `14` | `(att, bothBinNbr, hasTripletNbr) -> bool` | - |
| `_isCompactSextupletCell` | internal | `L262` | `10` | `(att) -> bool` | - |
| `_detectClearTripletBeats` | internal | `L276` | `10` | `(beatAttacks) -> list[bool]` | Shift-invariant relative-IOI triple-subdivision (`1/12`) detector with neighbor-binary guard. |
| `_neighborDensityFlags` | internal | `L292` | `7` | `(bIdx, nAttacks) -> tuple[bool, bool]` | - |
| `_computeBeatDurationsAndMedian` | internal | `L303` | `13` | `(nBeats, tempoBpm, beatTimesSec) -> tuple[list[float], float]` | - |
| `_localMedianBeatDur` | internal | `L333` | `3` | `(beatDurs, bIdx, fallback) -> float` | Compute local 5-beat window median duration so multi-tempo Adagio sections stay tempo-relative. |
| `_hasBothDenseNeighbors` | internal | `L345` | `4` | `(bIdx, nAttacks, minCnt) -> bool` | - |
| `_hasAnyDenseNeighbor` | internal | `L349` | `4` | `(bIdx, nAttacks, minCnt) -> bool` | - |
| `_isMetronomic32ndAttacks` | internal | `L353` | `3` | `(attacks) -> bool` | - |
| `_isCleanAlternating32nd` | internal | `L360` | `8` | `(cnt, mdt, attacks) -> bool` | - |
| `_isSextupletCtx32ndCandidate` | internal | `L368` | `9` | `(bIdx, cnt, mdt, nAttacks, attacks) -> bool` | - |
| `_isGenuine32ndBeat` | internal | `L379` | `8` | `(bIdx, cnt, mdt, nAttacks, beatDurs, medianSpb, inSextupletCtx, pop124, attacks) -> bool` | - |
| `_isBinary16thWithGrace` | internal | `L399` | `9` | `(attacks) -> bool` | Detect a crisp 4-sixteenth beat carrying 1 extra short grace/ornament attack (cnt == 5). |

### `engine/conductor/GridViterbiDP.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_CROSS_HAND_SYNC_BONUS` | `L38` | `-0.028` |
| `_CROSS_HAND_SYNC_MIN_RHO` | `L39` | `0.65` |
| `_CROSS_HAND_SYNC_TOL_FRAC` | `L40` | `0.22` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_matchesTupletSyncMargins` | internal | `L43` | `7` | `(attacks, pGrid, meanErrP, meanErr16) -> bool` | - |
| `_hasExclusiveTupletSync` | internal | `L54` | `11` | `(attacks, pGrid, tol) -> bool` | - |
| `_crossHandPartnerThreshold` | internal | `L70` | `4` | `(pGrid, nAttacks) -> tuple[int, float, float]` | - |
| `_computeCrossHandSyncBonus` | internal | `L77` | `13` | `(bIdx, gName, attacks, partnerBeatGrids, partnerBeatAttacks) -> tuple[float, bool]` | Bilateral cross-hand subdivision synchrony prior (0.0 on true 3:4 / 2:3 / 6:4 polyrhythms). |
| `_gateSextupletPenalty` | internal | `L101` | `13` | `(cnt, isGenuine32nd, nbrDense, bothNbrDense, basePen, isGrace16th, partnerSyncActive, isComp...` | - |
| `_gateGridBasePenalty` | internal | `L124` | `14` | `(gName, cnt, isGenuine32nd, nbrDense, bothNbrDense, isTriplet, isGrace16th, partnerSyncActiv...` | Strict density + cadence gating separating 1/32, 1/24 sextuplets, 1/12 triplets, and 1/16. |
| `_resolveMeasureNumber` | internal | `L155` | `5` | `(bIdx, beatsPerMeasure, attacks, downbeatBeatIndices) -> int` | Map beat index to 1-based measure number supporting fractional /8 meters and anacrusis. |
| `_isStaffCompatibleGrid` | internal | `L171` | `6` | `(gName, cnt, isGenuine32nd, isTriplet) -> bool` | - |
| `_computePopulisGridBonus` | internal | `L181` | `4` | `(bIdx, gName, cnt, isGenuine32nd, isTriplet, populisPreferredGrids, beatsPerMeasure, attacks...` | Per-staff compatibility guard preventing RH sextuplets from forcing 1/24 onto sparse LH beats. |
| `_isPopulisSextupletBar` | internal | `L195` | `6` | `(populisPreferredGrids, mNum) -> bool` | - |
| `_resolveCrossHandSyncForBeat` | internal | `L204` | `9` | `(bIdx, gName, beatAttacks, nAttacks, isClearTriplet, partnerBeatGrids, partnerBeatAttacks) -...` | - |
| `_computeBarNodeGridBias` | internal | `L225` | `9` | `(bIdx, gName, cnt, isGenuine32nd, isTriplet, barNodeGridPriors, beatsPerMeasure, attacks, do...` | - |
| `_combineGridDomainPriors` | internal | `L245` | `4` | `(neuralAdj, barNodeAdj, popBonus) -> tuple[float, float]` | - |
| `_beatGridEmissionCost` | internal | `L256` | `12` | `(bIdx, gName, beatAttacks, nAttacks, medDts, isClearTriplet, populisPreferredGrids, beatsPer...` | - |
| `_viterbiTransitionCost` | internal | `L318` | `8` | `(ps, s, g, b, isClearTriplet, switchPen) -> float` | - |
| `_validateViterbiInputs` | internal | `L331` | `14` | `(nBeats, switchPen, medianSpb, beatsPerMeasure, beatDurs, beatAttacks) -> None` | - |
| `_runViterbiGridDp` | internal | `L349` | `15` | `(nBeats, beatAttacks, nAttacks, medDts, isClearTriplet, switchPen, populisPreferredGrids, be...` | - |
| `extractBeatAttackGrid` | **public** | `L398` | `2` | `(notes, tempoBpm, totalBeats, beatTimesSec, barNodeChordCardPriors, beatsPerMeasure, downbea...` | Extract per-beat dominant-voice chord-atomic fractional onset attacks for DP and cross-hand sync. |
| `selectOptimalBeatGridsDp` | **public** | `L411` | `4` | `(notes, tempoBpm, totalBeats, cfg, beatTimesSec, populisPreferredGrids, beatsPerMeasure, div...` | Per-staff deterministic Viterbi DP beat-grid selector with optional bilateral cross-hand sync. |
| `resolvePairedHandMap` | **public** | `L438` | `4` | `(instIds) -> dict[str, str]` | - |
| `precomputeBilateralPartnerGrids` | **public** | `L449` | `2` | `(normalNotesByInst, pairMap, tempoBpm, totalBeats, cfg, beatTimesSec, populisPreferredGrids,...` | - |
| `_snapBeatPosToGrid` | internal | `L475` | `7` | `(beatPos, beatGrids, beatsPerMeasure, isRunNote, clampEof, divisionsPerQuarter) -> tuple[int...` | - |
| `_snapDivToOwnBeatGrid` | internal | `L509` | `5` | `(absDiv, beatGrids, clampEof, divisionsPerQuarter) -> tuple[int, GridName]` | Guarantee `absDiv` lies strictly on the grid step of the beat it inhabits. |

### `engine/conductor/NeuralGridPrior.py`

> Pure-NumPy zero-alloc folded-BN Dilated-TCN per-beat subdivision grid prior.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_GRID_PRIOR_MODEL_PATH` | `L15` | `DATA_DIR / 'models' / 'edge_heads' / 'grid_subdiv_tcn_v3.npz'` |
| `GRID_PRIOR_FEATURE_DIM` | `L16` | `24` |
| `GRID_PRIOR_DILATIONS` | `L17` | `(1, 2, 4, 8, 16)` |
| `GRID_PRIOR_CLASSES` | `L18` | `('1/16', '1/12', '1/24', '1/32')` |
| `_GRID_PRIOR_NUM_CLASSES` | `L19` | `4` |
| `_GRID_PRIOR_STEPS` | `L20` | `(6, 8, 4, 3)` |
| `_GRID_WEIGHT_CACHE` | `L46` | `{}` |

#### Classes & Complete Data Contracts

##### `GridTcnBlockWeights` (`L24`)

| Field | Type | Default |
|---|---|---|
| `dilation` | `int` | `-` |
| `dwW0` | `np.ndarray` | `-` |
| `dwW1` | `np.ndarray` | `-` |
| `dwW2` | `np.ndarray` | `-` |
| `dwBias` | `np.ndarray` | `-` |
| `pwWeightT` | `np.ndarray` | `-` |
| `pwBias` | `np.ndarray` | `-` |

##### `DilatedTcnGridWeights` (`L35`)

| Field | Type | Default |
|---|---|---|
| `stemWeightT` | `np.ndarray` | `-` |
| `stemBias` | `np.ndarray` | `-` |
| `blocks` | `tuple[GridTcnBlockWeights, ...]` | `-` |
| `headWeightT` | `np.ndarray` | `-` |
| `headBias` | `np.ndarray` | `-` |
| `temperature` | `float` | `-` |
| `defaultLambda` | `float` | `-` |
| `logClassPriors` | `np.ndarray \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_fillVectorizedSnapAndTuplets` | internal | `L49` | `4` | `(feats, bIds, flat, invCnt, nBeats) -> None` | - |
| `_fillBeatIntervalStats` | internal | `L75` | `9` | `(feats, beatAttacks) -> tuple[list[int], list[float]]` | - |
| `extractBeatGridFeatures` | **public** | `L98` | `7` | `(beatAttacks, beatDurs, medianSpb) -> np.ndarray` | Extract 24-D tempo-aware subdivision features `[B, 24]` for a beat sequence. |
| `_forwardGridTcn` | internal | `L133` | `3` | `(feats, w) -> np.ndarray` | - |
| `_requireTensor` | internal | `L157` | `4` | `(tensors, key, expectedNdim) -> np.ndarray` | - |
| `_parsePosMeta` | internal | `L166` | `3` | `(meta, key, defaultVal, minVal) -> float` | - |
| `_loadGridBlocks` | internal | `L173` | `2` | `(tensors, dilations) -> tuple[GridTcnBlockWeights, ...]` | - |
| `_readGridPayload` | internal | `L194` | `11` | `(path) -> tuple[dict[str, np.ndarray], dict[str, str]]` | - |
| `loadNeuralGridPrior` | **public** | `L219` | `14` | `(modelPath) -> DilatedTcnGridWeights \| None` | Load cached folded-BN Beat-Subdivision TCN weights (.npz or .safetensors); None disables, fail loud on corruption. |
| `_beatPhaseErr` | internal | `L266` | `2` | `(att, subdiv) -> float` | - |
| `_clampPrestissimoSpilloverBias` | internal | `L270` | `14` | `(out, beatAttacks, beatDurs) -> None` | - |
| `predictBeatGridPotentials` | **public** | `L292` | `7` | `(beatAttacks, beatDurs, medianSpb, *, weights, modelPath) -> np.ndarray \| None` | Return bounded per-beat unary cost adjustments `[B, 4]` for `("1/16","1/12","1/24","1/32")` or None. |

### `engine/conductor/__init__.py`

**Package Re-Exports**:

- From `engine.conductor.BeamingRules`: `BeamableToken`, `computeMeasureBeams`, `meterBeatGroupsDivs`
- From `engine.conductor.ConductorPass`: `ConductorReport`, `runConductorPass`
- From `engine.conductor.GlobalController`: `EnsembleTier`, `FeatureRoutingPlan`, `GlobalControllerReport`, `InstrumentArchetype`, `classifyInstrumentArchetype`, `planFeatureRouting`, `runGlobalController`
- From `engine.conductor.RhythmQuantizer`: `DIVISIONS_PER_QUARTER`, `BarlineSegment`, `GridName`, `quantizeGraphDp`, `selectOptimalBeatGridsDp`, `splitSlotAcrossBarlines`
- From `engine.conductor.RTree2D`: `Rect2D`, `RTree2D`, `SpatialNoteItem`, `buildInstrumentRankMap`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [26. Eigen Anomalies & Dual-Band Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) | Next: [28. Rhythm Quantizer & Tie Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md)
