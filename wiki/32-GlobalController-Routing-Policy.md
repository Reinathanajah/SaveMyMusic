# 32. GlobalController, Routing Policy, Symbolic Lexicon & Voicing Shaper

> Adaptive feature routing (`RoutingPolicy.py`), 42-entry ABRSM expressive catalog & Lagrangian DP (`SymbolicCatalog.py`, `SymbolicLexicon.py`), melody voicing (`VoicingVelocityShaper.py`), and unified global orchestration (`GlobalController.py`).

## Five-Module Global Control Stack

1. **`engine/conductor/RoutingPolicy.py`**: Emits deterministic `FeatureRoutingPlan` classifying instrument archetypes (`hammered_plucked_poly`, `bowed_string`, etc.) and ensemble tiers (`tier_1a_solo_melodic` .. `tier_3_orchestra`) so LSQ mixing, pedal demudding, and Circle-2 promotion activate strictly where acoustically valid.
2. **`engine/conductor/GlobalController.py`**: Coordinates `TempoWaveSmoother`, `SphereManifold`, `SphereHairpinBuilder`, `PopulisConsensus`, `VoicingVelocityShaper`, and `RMSGainCalibrator` over canonical `BarGridSSOT` measure bounds.
3. **`engine/SymbolicCatalog.py` & `engine/conductor/SymbolicLexicon.py`**: Maintain the 42-entry ABRSM expressive character/tempo catalog and run Wave-10a O(1) prefix-sum regime DP with Lagrangian span bisection (`_bisectLagrangianBeta`, zero `-11.5 dB` re-centering, multi-bar `cresc.`/`dim.` synchronization, `P4D-12`).
4. **`engine/conductor/VoicingVelocityShaper.py`**: Flags top melodic chord voices and applies bounded voicing deltas coupled with mixer gains (replacing deleted `SphereVelocityShaper.py`).

## Mathematical Formulations & Routing Policy, 42-Entry Symbolic Lexicon & Voicing Shaper

`GlobalController.py`, `RoutingPolicy.py`, `SymbolicCatalog.py`, `SymbolicLexicon.py`, and `VoicingVelocityShaper.py` govern adaptive feature routing, expressive character words, and melody voicing:

- **Adaptive Feature Routing (`RoutingPolicy.py`)**: Maps `(preset, durationSec, hallRt60Sec, archetype)` to a deterministic `FeatureRoutingPlan` controlling ensemble tier (`tier_1a_solo_melodic`, `tier_1b_solo_polyphonic`, `tier_2_chamber`, `tier_3_orchestra`), LSQ mixer, pedal demudding, and Circle-2 promotion.
- **42-Entry Multi-Axis Continuous ABRSM Character DP + Lagrangian Span Bisection (`SymbolicCatalog.py` + `SymbolicLexicon.py`, `P4D-12`)**: Purges legacy `-11.5 dB` re-centering (so quiet `pp` Satie stays *dolce*/*tranquillo*, never *con fuoco*!) and partitions the score into expressive character regimes using exact `O(1)` prefix-sum variance + weighted archetype distance with bisected Lagrangian span penalty `betaSpan` (no `[:k]` truncation!):

$$
\text{Cost}(r, m) = \sum_{j=1}^{d} w_j \, \text{Var}_{[r, m)}(z_j) + (m - r)\min_{k}\!\left(\sum_{j=1}^{d} w_j (\bar{z}_{[r,m),j} - \mu_{k,j})^2 + B_{\text{era}}(k)\right) + \beta_{\text{span}} \cdot \mathbb{1}\big[r \notin \mathcal{B}_{\text{break}}\big]
$$

- **Top-Voice Projection (`VoicingVelocityShaper.py`)**: Flags upper-register chord melody voices (`_flagTopVoiceNotes`) and applies bounded positive voicing delta `Delta_voice` relative to mixer-scaled accompaniment velocities.

## Graphify Tree Observability

- **Architectural Layer**: **Core & Contracts**
- **Owned Tree Nodes**: `5` module(s) (`SymbolicCatalog.py, GlobalController.py, RoutingPolicy.py, SymbolicLexicon.py, VoicingVelocityShaper.py`)
- **Graphify Community Membership**: `Community 0`, `Community 13`, `Community 15`, `Community 24`, `Community 66`, `Community 119`, `Community 141`
- **Live AST Footprint**: `78` Graphify symbol nodes, `842` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (6)"]
    UP_engine_conductor_SphereHairpinBuilder_py["SphereHairpinBuilder.py (6)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (6)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (5)"]
    UP_engine_structure_MeterTempoMap_py["MeterTempoMap.py (4)"]
    UP_engine_conductor_RMSGainCalibrator_py["RMSGainCalibrator.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_SymbolicCatalog_py["SymbolicCatalog.py"]
    OW_engine_conductor_GlobalController_py["GlobalController.py"]
    OW_engine_conductor_RoutingPolicy_py["RoutingPolicy.py"]
    OW_engine_conductor_SymbolicLexicon_py["SymbolicLexicon.py"]
    OW_engine_conductor_VoicingVelocityShaper_py["VoicingVelocityShaper.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (74)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (20)"]
    DN_engine_conductor_TempoWaveSmoother_py["TempoWaveSmoother.py (13)"]
    DN_engine_synthesis_SphereManifold_py["SphereManifold.py (11)"]
    DN_engine_coupled_PosteriorAttributeFuser_py["PosteriorAttributeFuser.py (9)"]
    DN_engine_coupled_StateTensor_py["StateTensor.py (9)"]
  end
  OW_engine_conductor_SymbolicLexicon_py --> OW_engine_SymbolicCatalog_py
  UP_engine_structure_MeterTempoMap_py --> OW_engine_SymbolicCatalog_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_conductor_GlobalController_py
  UP_engine_PipelineFrontend_py --> OW_engine_conductor_GlobalController_py
  UP_engine_PipelineRMSExport_py --> OW_engine_conductor_GlobalController_py
  OW_engine_conductor_GlobalController_py --> DN_engine_Schema_py
  OW_engine_conductor_GlobalController_py --> DN_engine_conductor_TempoWaveSmoother_py
  OW_engine_conductor_GlobalController_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_conductor_GlobalController_py --> DN_engine_synthesis_SphereManifold_py
  OW_engine_conductor_GlobalController_py --> DN_engine_coupled_StateTensor_py
  OW_engine_conductor_GlobalController_py --> OW_engine_conductor_RoutingPolicy_py
  UP_engine_PipelineFrontend_py --> OW_engine_conductor_RoutingPolicy_py
  UP_engine_PipelineRMSExport_py --> OW_engine_conductor_RoutingPolicy_py
  UP_engine_conductor_RMSGainCalibrator_py --> OW_engine_conductor_RoutingPolicy_py
  UP_engine_conductor_SphereHairpinBuilder_py --> OW_engine_conductor_RoutingPolicy_py
  OW_engine_conductor_VoicingVelocityShaper_py --> OW_engine_conductor_RoutingPolicy_py
  OW_engine_conductor_RoutingPolicy_py --> DN_engine_Schema_py
  UP_engine_conductor_SphereHairpinBuilder_py --> OW_engine_conductor_SymbolicLexicon_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_conductor_SymbolicLexicon_py
  OW_engine_conductor_SymbolicLexicon_py --> DN_engine_Schema_py
  OW_engine_conductor_SymbolicLexicon_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_conductor_GlobalController_py --> OW_engine_conductor_VoicingVelocityShaper_py
  OW_engine_conductor_VoicingVelocityShaper_py --> DN_engine_coupled_PosteriorAttributeFuser_py
  OW_engine_conductor_VoicingVelocityShaper_py --> DN_engine_Schema_py
  OW_engine_conductor_VoicingVelocityShaper_py --> DN_engine_coupled_StateTensor_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineFrontend.py` | `6` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/conductor/SphereHairpinBuilder.py` | `6` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/coupled/CoupledGraphRunner.py` | `6` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineRMSExport.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/structure/MeterTempoMap.py` | `4` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/conductor/RMSGainCalibrator.py` | `3` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/__init__.py` | `3` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/CorpusBuilder.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/DNASolver.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/PipelineRefinement.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/UrtextArbitrator.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/conductor/TempoWaveSmoother.py` | `1` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `74` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BarGridSSOT.py` | `20` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/conductor/TempoWaveSmoother.py` | `13` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/synthesis/SphereManifold.py` | `11` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |
| `engine/coupled/PosteriorAttributeFuser.py` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/StateTensor.py` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/conductor/PopulisConsensus.py` | `7` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/ExcitationCurve.py` | `6` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/ChordClusterSSOT.py` | `5` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/SphereHairpinBuilder.py` | `5` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/SchemaBase.py` | `4` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/coupled/ScoreMotifGraph.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ingress/HallReverb.py` | `3` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/Config.py` | `2` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/VoiceAllocator.py` | `2` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/conductor/RMSGainCalibrator.py` | `2` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_global_controller_unit.py` | `17` |
| `tests/test_cp4d_w2_rhythm_structure.py` | `11` |
| `tests/test_cp4d_w3_dynamics_hairpins_lexicon.py` | `11` |
| `tests/test_routing_policy_unit.py` | `11` |
| `tests/test_w4d2_03_bargrid_structure_and_frontend.py` | `8` |
| `tests/test_symbolic_lexicon_unit.py` | `7` |
| `tests/test_pipeline_refinement_contracts.py` | `6` |
| `tests/test_s09_urtext_dual_output.py` | `6` |
| `tests/test_pipeline_frontend_contracts.py` | `5` |
| `tests/test_sprint2_musesounds_gain_curve.py` | `5` |
| `tests/test_cp5_1_cpu_polish.py` | `3` |
| `tests/test_hairpin_pla_and_excitation_unit.py` | `3` |
| `tests/test_pipeline_rms_export_contracts.py` | `3` |
| `tests/test_pre_t5b_blok1_blok2.py` | `3` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `3` |
| `tests/test_urtext_arbitrator_unit.py` | `3` |
| `tests/test_urtext_track_builder_unit.py` | `3` |
| `tests/test_w2_chord_ssot_and_grid_cascade.py` | `3` |
| `tests/test_w4d2_05_dynamics_mscx_and_ms4.py` | `3` |
| `tests/test_w4d_core_remediation.py` | `3` |
| `tests/test_wave3_risk_cleansing.py` | `3` |
| `tests/test_cpu_trainer_bugfixes.py` | `2` |
| `tests/test_dna_part_d.py` | `2` |
| `tests/test_sprint10_dna_byok_closedloop_rms.py` | `2` |
| `tests/test_cp4d_w7b_dynamics_spelling_clefs_hand.py` | `1` |
| `tests/test_dna_solver_unit.py` | `1` |
| `tests/test_rms_gain_calibrator_unit.py` | `1` |
| `tests/test_s12_coupled_graph_runner.py` | `1` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `1` |
| `tests/test_tempo_wave_smoother_unit.py` | `1` |
| `tests/test_wp1_stateless_dual_sphere.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/SymbolicCatalog.py` | `engine.SymbolicCatalog` | `338` | `12` | `C15` | `84` | `10` | `1` | `6` / `3` |
| `engine/conductor/GlobalController.py` | `engine.conductor.GlobalController` | `464` | `15` | `C119` | `260` | `0` | `1` | `1` / `12` |
| `engine/conductor/RoutingPolicy.py` | `engine.conductor.RoutingPolicy` | `445` | `12` | `C66` | `197` | `11` | `1` | `3` / `14` |
| `engine/conductor/SymbolicLexicon.py` | `engine.conductor.SymbolicLexicon` | `502` | `15` | `C15` | `211` | `3` | `2` | `3` / `17` |
| `engine/conductor/VoicingVelocityShaper.py` | `engine.conductor.VoicingVelocityShaper` | `185` | `15` | `C119` | `90` | `0` | `0` | `0` / `9` |

### `engine/SymbolicCatalog.py`

> Layer-0 ABRSM Grade 1-5+ Pure Data Catalog & Continuous 42-Word Acoustic Classifier (zero engine.* imports).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `BAR_FEAT_DIM` | `L11` | `6` |
| `ABRSM_SYMBOL_CATALOG` | `L120` | `_buildCatalog()` |
| `_TEMPO_BINS` | `L122` | `((40.0, 'Larghissimo'), (46.0, 'Grave'), (52.0, 'Largo'), (62.0, 'Lento'), (72.0, 'Adagio'), (86.0, 'Andante'), (102.0, 'Moderato'), (114.0, 'Allegretto'), (144.0, 'Allegro'), (166.0, 'Vivace'), (192.0, 'Presto'))` |
| `CHARACTER_ARCHETYPES` | `L128` | `('arch_sorrowful_grave', 'arch_serene_lyric', 'arch_expressive_warm', 'arch_light_playful', 'arch_fiery_passionate', 'arch_heroic_weighty', 'arch_hushed_mysterious', 'arch_baroque_clear', 'arch_impressionist_color')` |
| `ARCHETYPE_PROTOTYPES` | `L140` | `np.array([[-0.65, -4.9, 1.05, 0.3, 0.1, 1.25], [-0.22, -4.65, 2.0, 0.45, 0.25, 1.5], [0.02, -3.7, 2.35, 0.25, 0.15, 2.0], [0.32, -4.55, 2.65, -0.35, 0.4, 1.5], [0.52, -2.45, 3.35, -0.05, 0.25, 1.85], [0.05, -2.2, 2.0,...` |
| `_ARCH_INDEX` | `L155` | `{a: i for i, a in enumerate(CHARACTER_ARCHETYPES)}` |
| `_CHAR_SUB_OFFSETS` | `L157` | `{'mesto': (0.0, -0.35, 0.0, 0.0, 0.0, 0.0), 'dolente': (0.15, 0.35, 0.25, 0.15, 0.2, 0.2), 'lagrimoso': (-0.25, -0.45, -0.25, 0.45, -0.35, 0.5), 'flebilmente': (-0.1, -0.25, -0.15, -0.25, 0.55, -0.35), 'cantabile': (0...` |
| `FEAT_WEIGHTS` | `L202` | `np.array([2.2, 1.15, 1.45, 1.1, 0.45, 0.45], dtype=np.float64)` |
| `_STYLE_TO_ERA` | `L204` | `{'bach': 'baroque', 'baroque': 'baroque', 'mozart': 'classical', 'classical': 'classical', 'chopin': 'romantic', 'liszt': 'romantic', 'mahler': 'romantic', 'romantic_lyric': 'romantic', 'romantic_virtuoso': 'romantic'...` |
| `_STYLE_DEFAULT_ARCHETYPE` | `L213` | `{'bach': 'arch_baroque_clear', 'mozart': 'arch_light_playful', 'chopin': 'arch_serene_lyric', 'liszt': 'arch_fiery_passionate', 'mahler': 'arch_expressive_warm', 'extended_modern': 'arch_impressionist_color'}` |

#### Classes & Complete Data Contracts

##### `AbrsmSymbolEntry` (`L15`)

| Field | Type | Default |
|---|---|---|
| `symbol` | `str` | `-` |
| `category` | `str` | `-` |
| `track` | `SymbolTrack` | `-` |
| `archetypeId` | `str` | `-` |
| `eraAffinity` | `str` | `-` |
| `ms4NativePlayback` | `bool` | `-` |
| `spanPriorKind` | `str` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_buildCatalog` | internal | `L25` | `5` | `() -> tuple[AbrsmSymbolEntry, ...]` | - |
| `classifyTempoHeading` | **public** | `L223` | `5` | `(bpm) -> str` | Monotonic 1D log2-ordered ABRSM Grade 1-5 tempo heading lookup. |
| `resolveEra` | **public** | `L234` | `1` | `(styleOrEra) -> str` | - |
| `_pickClosestCharacterEntry` | internal | `L238` | `8` | `(cands, archetypeId, era, featVec, meanDynRank) -> AbrsmSymbolEntry` | - |
| `selectSymbolForArchetype` | **public** | `L255` | `10` | `(archetypeId, era, featVec, meanDynRank) -> AbrsmSymbolEntry` | - |
| `defaultEraExpression` | **public** | `L273` | `1` | `(styleLabel) -> str` | Single source of truth for corpus exemplar hint default character word. |
| `_dynamicRankArchetypePenalty` | internal | `L280` | `6` | `(arch, meanDynRank) -> float` | - |
| `archetypeEraBias` | **public** | `L290` | `12` | `(archIdx, era, modeMinorFrac, meanNps, meanDynRank) -> float` | - |
| `classifyBarCharacterSymbol` | **public** | `L308` | `4` | `(tempoBpm, lDynDb, perStaffNps, legMinusStac, meanPitch, polyDensity, keyMode, styleOrEra) -...` | Pure 6D continuous acoustic prototype classification across all 42 ABRSM character symbols. |

### `engine/conductor/GlobalController.py`

#### Classes & Complete Data Contracts

##### `GlobalControllerReport(CamelModel)` (`L68`) — Centralized telemetry from `GlobalController` (unified conductor/captain).

| Field | Type | Default |
|---|---|---|
| `totalBars` | `int` | `Field(default=0, ge=0)` |
| `totalBeats` | `int` | `Field(default=0, ge=0)` |
| `suddenTempoBreakpoints` | `list[int]` | `Field(default_factory=list)` |
| `suddenDynamicBreakpoints` | `list[int]` | `Field(default_factory=list)` |
| `tempoJitterBeforeBpm` | `float` | `Field(default=0.0, ge=0.0, allow_inf_nan=False)` |
| `tempoJitterAfterBpm` | `float` | `Field(default=0.0, ge=0.0, allow_inf_nan=False)` |
| `timeIntegralDriftMs` | `float` | `Field(default=0.0, allow_inf_nan=False)` |
| `populisChainsCount` | `int` | `Field(default=0, ge=0)` |
| `populisPreferredBars` | `int` | `Field(default=0, ge=0)` |
| `scalarOctaveSplitsFixed` | `int` | `Field(default=0, ge=0)` |
| `scalarHandFlipsSmoothed` | `int` | `Field(default=0, ge=0)` |
| `populisArticulationGlitchesCleared` | `int` | `Field(default=0, ge=0)` |
| `printedDynamicChanges` | `int` | `Field(default=0, ge=0)` |
| `musesoundsHiddenDynTransitions` | `int` | `Field(default=0, ge=0)` |
| `spherePrintHairpins` | `int` | `Field(default=0, ge=0)` |
| `spherePerformHairpins` | `int` | `Field(default=0, ge=0)` |
| `spherePerformKnots` | `int` | `Field(default=0, ge=0)` |
| `velocitySpreadP90P10` | `float` | `Field(default=0.0, ge=0.0, allow_inf_nan=False)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_smoothSphereBarNodes` | internal | `L91` | `13` | `(baseBars, smoothBeatBpms, suddenBars, nBars, beatsPerBar, downbeatBeatIndices) -> tuple[lis...` | - |
| `_collectBarVelocityStats` | internal | `L130` | `7` | `(ergNotes, bts, tempoBpm, nBars, beatsPerBar, downbeatBeatIndices) -> tuple[list[int], np.nd...` | - |
| `_twoStaffPairIds` | internal | `L149` | `10` | `(preset) -> tuple[str, str] \| None` | Return `(rhId, lhId)` for any solo 2-staff keyboard/harp/organ preset, else None. |
| `_selectSphereLeadInstrument` | internal | `L161` | `9` | `(preset, notes) -> str \| None` | Choose a non-empty staff for dual-entity sphere hairpins on solo 1- or 2-staff presets. |
| `_beatHasRawNoteMask` | internal | `L174` | `10` | `(notes, beatSpans) -> np.ndarray` | - |
| `_buildSphereHairpinsForPreset` | internal | `L194` | `4` | `(baseGraph, preset, hiddenBeatDyns, hiddenDynTransitions, beatSpans, smoothBeatRmsDb, printe...` | - |
| `_resolveDominantArchetype` | internal | `L231` | `6` | `(preset, notes) -> InstrumentArchetype` | Select dominant active instrument archetype so mixed ensembles do not lock onto `instruments[0]`. |
| `_fermataBeatIndices` | internal | `L247` | `4` | `(formMarkers, beatsPerBar, nBeats, downbeatBeatIndices) -> set[int]` | - |
| `_countNotesByInst` | internal | `L259` | `6` | `(notes, preset) -> tuple[dict[str, int], float]` | - |
| `_assembleGcOutput` | internal | `L268` | `9` | `(baseGraph, baseProfile, preset, finalNotes, sphereHairpins, smoothBeatBpms, hiddenBeatDyns,...` | - |
| `_solvePlaybackAndHairpins` | internal | `L310` | `11` | `(baseGraph, audio, preset, sampleRate, shapedNotes, beatSpans, smoothBeatRmsDb, printedBarDy...` | - |
| `_computeBlendedPrintedBarDb` | internal | `L356` | `6` | `(notes, pedals, beatSpans, smoothBeatRmsDb, barRmsDb, barBeatRanges, suddenBeats, suddenBars...` | - |
| `runGlobalController` | **public** | `L383` | `15` | `(graph, audio, preset, sampleRate, hallProfile, referenceDryAudio, stateTensor, mixerSolutio...` | Central Captain (`GlobalController`) coordinating expressive & structural internal features. |

### `engine/conductor/RoutingPolicy.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DYN_LEVELS` | `L14` | `('pp', 'p', 'mp', 'mf', 'f', 'ff')` |
| `MUSESOUNDS_DYN_ORDER` | `L15` | `('ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff')` |
| `_DYN_LEVELS` | `L17` | `DYN_LEVELS` |
| `_MUSESOUNDS_DYN_ORDER` | `L18` | `MUSESOUNDS_DYN_ORDER` |
| `MUSESOUNDS_1NOTE_DBFS` | `L20` | `{'hammered_plucked_poly': {'ppp': -60.35, 'pp': -55.19, 'p': -49.64, 'mp': -43.3, 'mf': -37.09, 'f': -33.67, 'ff': -31.99, 'fff': -31.45}, 'bowed_strings': {'ppp': -56.0, 'pp': -50.0, 'p': -44.5, 'mp': -39.0, 'mf': -3...` |
| `_WOODWIND_KW` | `L66` | `('flute', 'piccolo', 'oboe', 'english_horn', 'cor_anglais', 'basset_horn', 'clarinet', 'bassoon', 'saxophone', 'sax')` |
| `_BRASS_KW` | `L70` | `('horn', 'trumpet', 'trombone', 'tuba')` |
| `_STRING_KW` | `L71` | `('violin', 'viola', 'cello', 'contrabass', 'double_bass')` |
| `_HAMMERED_PLUCKED_KW` | `L72` | `('piano', 'harp', 'organ', 'harpsichord', 'celesta', 'guitar')` |
| `_ARCH_TIE_ORDER` | `L73` | `('bowed_strings', 'hammered_plucked_poly', 'woodwinds', 'brass', 'unpitched_percussion')` |
| `_MULTI_STAFF_SUFFIXES` | `L76` | `('_rh', '_lh', '_ped', '_pedal')` |

#### Classes & Complete Data Contracts

##### `FeatureRoutingPlan(CamelModel)` (`L79`) — Self-Aware GlobalController Front-Gate Plan (Tier 1A / 1B / 2 / 3 x 5 Acoustic Archetypes).

| Field | Type | Default |
|---|---|---|
| `ensembleTier` | `EnsembleTier` | `-` |
| `presetName` | `str` | `-` |
| `presetInstrumentCount` | `int` | `Field(ge=1)` |
| `logicalPlayerCount` | `int` | `Field(ge=1)` |
| `archetypesPresent` | `list[InstrumentArchetype]` | `Field(default_factory=list)` |
| `primaryArchetype` | `InstrumentArchetype` | `'hammered_plucked_poly'` |
| `hasPianoOrHarp` | `bool` | `False` |
| `tuningCentsDetected` | `float` | `Field(default=0.0, allow_inf_nan=False)` |
| `hallRt60Sec` | `float` | `Field(default=0.0, allow_inf_nan=False)` |
| `hfRolloffRatio` | `float` | `Field(default=0.0, ge=0.0, allow_inf_nan=False)` |
| `enableTuningShift` | `bool` | `False` |
| `enableLossyCodecWeights` | `bool` | `True` |
| `pitchFrontend` | `PitchFrontendMode` | `'nmf_spectral'` |
| `neuralBusFeedbackMode` | `Literal['off', 'light', 'standard', 'full']` | `'off'` |
| `enableBeamViterbiHandSplit` | `bool` | `False` |
| `enablePedalDemudder` | `bool` | `False` |
| `enableBowBreathVibratoGuard` | `bool` | `False` |
| `enableLsqMultitrackMixer` | `bool` | `False` |
| `enableRtreeCircle2FamilyPromotion` | `bool` | `False` |
| `ropetreeMaxDepth` | `int` | `Field(default=1, ge=1, le=3)` |
| `eigenNewtonMode` | `Literal['light', 'targeted_swap', 'medium', 'full']` | `'light'` |
| `enableConnectedSphere` | `bool` | `True` |
| `enablePopulisNode` | `bool` | `True` |
| `enableLayer2AcousticMixer` | `bool` | `False` |
| `urtextArbitratorMode` | `Literal['off', 'single_instrument', 'orchestral_cross_inst']` | `'off'` |
| `featuresSleeping` | `list[str]` | `Field(default_factory=list)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isHammeredOrPlucked` | internal | `L114` | `6` | `(iid, iname, fam, sound) -> bool` | - |
| `classifyInstrumentArchetype` | **public** | `L120` | `12` | `(inst) -> InstrumentArchetype` | Map any orchestral/solo instrument deterministically to one of the 5 acoustic archetypes. |
| `_uniqueInstruments` | internal | `L135` | `4` | `(preset) -> list[InstrumentSpec]` | - |
| `_logicalPlayerKey` | internal | `L148` | `4` | `(iidLower) -> str` | - |
| `_hasPianoSoloist` | internal | `L155` | `8` | `(uniqInsts) -> bool` | - |
| `_countLogicalPlayers` | internal | `L165` | `9` | `(preset) -> tuple[int, bool, bool]` | Compute logical player count (collapsing multi-staff `_rh`/`_lh`/`_ped`), `hasPianoOrHarp`, and `isPureSoloPoly`. |
| `_toMonoAudio` | internal | `L181` | `8` | `(audio) -> np.ndarray` | - |
| `_probeHfRolloffRatio` | internal | `L194` | `8` | `(audio, sampleRate) -> float` | Fast (< 20 ms) bandwidth-normalized spectral rolloff ratio `E(11..18 kHz) / E(1..8 kHz)`. |
| `_determineEnsembleTier` | internal | `L225` | `4` | `(logicalN, isPureSoloPoly) -> EnsembleTier` | - |
| `_selectPrimaryArchetype` | internal | `L231` | `5` | `(uniqInsts, logicalN) -> tuple[list[InstrumentArchetype], InstrumentArchetype]` | - |
| `_ensembleTierSwitches` | internal | `L248` | `7` | `(isChamber, hasPiano, hasPianoOrHarp, hasPianoSplit, hasBowOrWindOrBrass, neuralOrchAvailabl...` | - |
| `_tierRoutingSwitches` | internal | `L276` | `6` | `(tier, hasPiano, hasPianoOrHarp, hasPianoSplit, hasBowOrWindOrBrass, neuralOrchAvailable, du...` | Compute tier-specific feature switches using canonical `camelCase` field names. |
| `_collectSleepingFeatures` | internal | `L320` | `3` | `(enableTuning, enableLossy, enableLayer2, switches) -> list[str]` | - |
| `_validateRoutingInputs` | internal | `L344` | `6` | `(sampleRate, tuningCents, hallRt60Sec, durationSec) -> None` | - |
| `_resolveLossyFlag` | internal | `L353` | `5` | `(cfg, monoAudio, hfRatio) -> bool` | - |
| `planFeatureRouting` | **public** | `L362` | `10` | `(preset, audio, sampleRate, cfg, hallRt60Sec, tuningCents, neuralOrchAvailable, durationSec)...` | GlobalController Front-Gate Decision Engine: Ensemble Tier x 5 Acoustic Archetypes. |
| `validateRoutingPlanExecutable` | **public** | `L426` | `7` | `(plan, *, soloPianoMode, neuralOrchAvailable, durationSec, nInstruments) -> None` | Fail-loud guard verifying that the planned `pitchFrontend` has an executable handler (`PROD-44`). |

### `engine/conductor/SymbolicLexicon.py`

> Wave-10a Feed-Forward ABRSM Symbolic Lexicon & Lagrangian Prefix-Sum Fastest-Span DP.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_OOD_ALPHA_FLOOR` | `L28` | `0.15` |
| `_DYNAMIC_TEXT_SET` | `L29` | `frozenset({'cresc.', 'dim.'})` |
| `_DYN_RANK_MAP` | `L30` | `{'ppp': 0.0, 'pp': 1.0, 'p': 2.0, 'mp': 3.0, 'mf': 4.0, 'f': 5.0, 'ff': 6.0, 'fff': 7.0}` |

#### Classes & Complete Data Contracts

##### `SymbolicRegimeSpan` (`L36`)

| Field | Type | Default |
|---|---|---|
| `startBar` | `int` | `-` |
| `endBar` | `int` | `-` |
| `archetypeId` | `str` | `-` |
| `symbol` | `str` | `-` |
| `cost` | `float` | `-` |
| `spanPriorKind` | `str` | `-` |

##### `SymbolicRegimeLedger` (`L46`)

| Field | Type | Default |
|---|---|---|
| `spans` | `tuple[SymbolicRegimeSpan, ...]` | `-` |
| `dominantEra` | `str` | `-` |
| `alphaBar` | `float` | `-` |
| `multibarDynamicTexts` | `tuple[tuple[int, str], ...]` | `-` |
| `resumptionMarkers` | `tuple[tuple[int, str], ...]` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_openingSpanDynRank` | internal | `L54` | `6` | `(dynPrefix, r, m) -> float \| None` | - |
| `_spanBestArchetype` | internal | `L66` | `6` | `(r, m, p1, p2, minorPrefix, era, dynPrefix) -> tuple[int, float]` | - |
| `_mergeAdjacentDuplicateSpans` | internal | `L95` | `4` | `(spans) -> list[SymbolicRegimeSpan]` | - |
| `_reconstructSpans` | internal | `L106` | `2` | `(nBars, back, p1, era, dynPrefix) -> list[SymbolicRegimeSpan]` | - |
| `_runSpanDp` | internal | `L127` | `10` | `(nBars, p1, p2, minorPrefix, breakBars, era, betaSpan, minInteriorSpan, dynPrefix) -> list[t...` | - |
| `_bisectLagrangianBeta` | internal | `L154` | `6` | `(nBars, p1, p2, minorPrefix, breakBars, era, initBeta, minInteriorSpan, maxSpans, dynPrefix)...` | - |
| `solveSymbolicRegimeSpans` | **public** | `L189` | `11` | `(barFeats6d, breakBars, barModes, dominantEra, alphaBar, minInteriorSpan, barDynRanks) -> li...` | Exact prefix-sum fastest-span DP over 6D features with Lagrangian `betaSpan` bisection & OOD guard. |
| `_collectBreakBars` | internal | `L223` | `10` | `(graph, starts, nBars) -> set[int]` | - |
| `_meanChordPolyphony` | internal | `L238` | `2` | `(bn, localSpb) -> float` | - |
| `_computeSingleBarFeat6d` | internal | `L248` | `13` | `(bn, dur, b0, b1, nStaves, fallbackBpm, beatBpms, excCurveLDyn) -> list[float]` | - |
| `_extractBarFeatures6d` | internal | `L277` | `12` | `(graph, barBounds, excCurveLDyn) -> tuple[np.ndarray, list[str], set[int]]` | - |
| `_collectBarDynRanks` | internal | `L315` | `5` | `(graph, t0, t1) -> list[tuple[float, float]]` | - |
| `_multibarDynamicContradicts` | internal | `L327` | `11` | `(graph, barBounds, m0, m1, wType) -> bool` | - |
| `_detectMultibarDynamicTexts` | internal | `L344` | `15` | `(graph, barBounds) -> list[tuple[int, str]]` | Emit italic `cresc.` / `dim.` text for continuous monotone ramps or chained Gould sub-wedges spanning >= 3 bars. |
| `_detectATempoResumptions` | internal | `L373` | `14` | `(graph, barBounds) -> list[TempoCurveEvent]` | Emit `a tempo` when tempo cleanly resumes after a `rit.`/`rall.` transition. |
| `_selectLeadInstrumentId` | internal | `L401` | `2` | `(preset) -> str` | - |
| `_mergeWave10aExpressions` | internal | `L405` | `9` | `(existing, leadId, spans, multibarTexts) -> list[ExpressionEvent]` | - |
| `syncMultibarDynamicTexts` | **public** | `L424` | `8` | `(graph, preset) -> CandidateNoteGraph` | Re-synchronize multi-bar `cresc.`/`dim.` text directives after Wave-11 RMS hairpin calibration. |
| `_extractBarDynamicRanks` | internal | `L444` | `14` | `(graph, barBounds) -> list[float]` | - |
| `applySymbolicLexiconWave10a` | **public** | `L466` | `14` | `(graph, preset, songDna, stateTensor) -> tuple[CandidateNoteGraph, SymbolicRegimeLedger]` | Wave-10a feed-forward ABRSM Symbolic Lexicon pass (Lagrangian DP + multi-bar text + a tempo). |

### `engine/conductor/VoicingVelocityShaper.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_flagGroupTopVoices` | internal | `L17` | `5` | `(indices, notes, out) -> None` | - |
| `_flagTopVoiceNotes` | internal | `L26` | `5` | `(notes, isMultiInst) -> list[bool]` | - |
| `_noteVoicingDelta` | internal | `L41` | `5` | `(instrumentId, isTop, isTwoHandPiano) -> float` | - |
| `_resolveNoteDynamicWithMixer` | internal | `L49` | `5` | `(baseDyn, instrumentId, isMultiInst, mixerDynamics) -> str` | R11: Blend per-instrument `MixerSolution.instrumentDynamics` across full 8-level `ppp..fff`. |
| `_noteBeatIndex` | internal | `L68` | `5` | `(onsetSec, beatStarts, beatSpans, maxIdx) -> int` | Match GridViterbiDP's +0.045-beat early-downbeat wraparound guard so bar dynamics land on div 0. |
| `_validateBeatSpansAndRms` | internal | `L85` | `9` | `(beatSpans, smoothBeatRmsDb, phisArr) -> None` | - |
| `_blendSingleNoteVelocity` | internal | `L101` | `6` | `(n, eDb, bP06, relSpan, spanTrust, phiDelta, voicingDelta, barDyn, isMultiInst, mixerDyns, p...` | - |
| `_shapeConnectedNoteVelocities` | internal | `L119` | `15` | `(ergNotes, beatSpans, smoothBeatRmsDb, phisArr, printedBarDyns, suddenBeats, suddenBars, nBa...` | - |
| `_buildAlignedPosteriorProxy` | internal | `L160` | `14` | `(origNotes, ergNotes, stateTensor) -> StateTensor \| None` | Preserve posterior velocity matching after ergonomics octave shifts without mutating `stateTensor`. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [31. 2D R-Tree Conductor & Circle-2 Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) | Next: [33. Tempo Wave Smoother & Sphere Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md)
