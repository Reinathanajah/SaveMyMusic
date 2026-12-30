# 05. Schema, SchemaBase & CamelModel IR

> Typed Intermediate Representation (IR) contracts (`engine/Schema.py`) and dual `camelCase`/`snake_case` wire compatibility, finite guards, and transient enums (`engine/SchemaBase.py`).

## `CamelModel`, `FrozenCamelModel` & `SchemaBase.py`

Every Pydantic model in `engine/` inherits from `CamelModel` (or immutable `FrozenCamelModel` for hashable neural notes `RawPianoNote`, `PedalSpan`, `RawMT3Note`) defined in `engine/SchemaBase.py` and composed across `engine/Schema.py`. `SchemaBase.py` also centralizes `_validateNoNonFiniteAny`, `SoftDnaSummary`, `CodecMetadataVersion`, `AudioMetadata`, `isAdvisoryNote`, and `toPascalStem`.

### Wire Compatibility Contract

`CamelModel` configures Pydantic v2 with:
- `alias_generator = _camelToSnakeAlias` (with explicit exact mapping for digit-boundary keys such as `raw20msEnvCorr -> raw_20ms_env_corr`, `topKMatches -> top_k_matches`, `familyOnehot5 -> family_onehot_5`).
- `populate_by_name = True` so constructors and `model_validate(...)` accept **both** `camelCase` and legacy `snake_case`.
- `model_dump()` and `model_dump_json()` default to `by_alias=True`, guaranteeing 100% backwards compatibility with JSON presets, CLI JSON contracts, and SQLite fixtures.

## Core IR Entity Graph

```mermaid
classDiagram
  class CandidateNoteGraph {
    +str presetName
    +float durationSec
    +float tempoBpm
    +int timeSigNum
    +int timeSigDen
    +int keyFifths
    +list~NoteEvent~ notes
    +list~QuantizedSlot~ quantizedSlots
    +list~HairpinEvent~ hairpins
    +list~TransientDynamicEvent~ transientDynamics
    +list~PedalEvent~ pedals
    +list~FormMarkerEvent~ formMarkers
    +list~OctaveShiftEvent~ octaveShifts
    +SoftDnaSummary softDnaSummary
    +list~ResidualBar~ residualBars
  }
  class NoteEvent {
    +str instrumentId
    +int midiPitch
    +float onsetSec
    +float offsetSec
    +int velocity
    +int voice
    +str dynamic
    +str articulation
    +str source
  }
  class StructureMap {
    +float durationSec
    +float globalTempoBpm
    +int globalTimeSigNum
    +int globalKeyFifths
    +float leadInSec
    +list~SegmentStructure~ segments
  }
  CandidateNoteGraph *-- NoteEvent
  CandidateNoteGraph ..> StructureMap
```

### Non-Destructive Raw Anchor Invariant (`NoteEvent`)

`NoteEvent` captures immutable `rawVelocity` and `rawDurationSec` at creation time so downstream quantization, articulation, and velocity-shaping passes never suffer cumulative drift.

## Mathematical Formulations & Bijective Wire-Schema Mapping

`CamelModel` and `FrozenCamelModel` (`engine/SchemaBase.py`) enforce a **bijective naming isomorphism** `phi` between **internal Transkun-aligned Python fields** (`camelCase`) and **external JSON/SQLite wire keys** (`snake_case`), with `populate_by_name = True`, default `by_alias = True`, and recursive non-finite (`NaN`/`Inf`) rejection (`_validateNoNonFiniteAny`):

$$
\phi : \mathcal{K}_{\text{camel}} \xrightarrow{\sim} \mathcal{K}_{\text{snake}}, \qquad \text{dump}\big(\text{validate}(\phi(x))\big) = \phi(x)
$$

- **Explicit Digit-Boundary Alias Table**: `_EXPLICIT_SNAKE_ALIASES` locks digit-adjacent fields (`familyOnehot5`, `harmonicProfile8`, `intervalHist6`, `raw20msEnvCorr`, `topKDirtyBars`, `topKMatches`) so **zero wire-contract breakage** occurs across cached SQLite/JSON artifacts.
- **Note & Transient Contracts (`Schema.py`, `SchemaBase.py`)**: Every `NoteEvent` enforces `onsetSec < offsetSec`, `21 <= midiPitch <= 108`, `1 <= velocity <= 127`, and preserves immutable `rawVelocity` / `rawDurationSec`; `TransientDynamicEvent` supports all **7 MusicXML 4.0 transient marks** `{sf, sfz, sffz, fz, fp, sfp, rfz}`.

## Graphify Tree Observability

- **Architectural Layer**: **Core & Contracts**
- **Owned Tree Nodes**: `2` module(s) (`Schema.py, SchemaBase.py`)
- **Graphify Community Membership**: `Community 1`, `Community 13`, `Community 17`, `Community 19`, `Community 24`, `Community 30`, `Community 45`, `Community 46`, `Community 50`, `Community 55`, `Community 61`, `Community 69`, `Community 70`, `Community 75`, `Community 84`, `Community 88`, `Community 96`, `Community 110`, `Community 116`, `Community 122`, `Community 153`, `Community 158`, `Community 159`, `Community 207`
- **Live AST Footprint**: `65` Graphify symbol nodes, `4258` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (49)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (45)"]
    UP_engine_structure_FormAnalyzer_py["FormAnalyzer.py (42)"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (40)"]
    UP_engine_conductor_ConductorPass_py["ConductorPass.py (39)"]
    UP_engine_conductor_OrnamentPromoter_py["OrnamentPromoter.py (39)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_Schema_py["Schema.py"]
    OW_engine_SchemaBase_py["SchemaBase.py"]
  end
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_Schema_py
  UP_engine_PipelineFrontend_py --> OW_engine_Schema_py
  UP_engine_structure_FormAnalyzer_py --> OW_engine_Schema_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_Schema_py
  UP_engine_conductor_ConductorPass_py --> OW_engine_Schema_py
  UP_engine_conductor_OrnamentPromoter_py --> OW_engine_Schema_py
  OW_engine_Schema_py --> OW_engine_SchemaBase_py
  UP_engine_conductor_OrnamentPromoter_py --> OW_engine_SchemaBase_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/UrtextTrackBuilder.py` | `49` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineFrontend.py` | `45` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/structure/FormAnalyzer.py` | `42` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/ropetree/HybridRefiner.py` | `40` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/conductor/ConductorPass.py` | `39` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/OrnamentPromoter.py` | `39` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/GlobalController.py` | `38` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/RhythmQuantizer.py` | `37` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `36` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/spectral/EigenNewton.py` | `34` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/PipelineRMSExport.py` | `32` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ropetree/RopeCoordinator.py` | `30` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/synthesis/BusOuterLoop.py` | `30` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/ResidualEvaluator.py` | `29` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/calibration/VoiceAllocator.py` | `28` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/dna/BarNodeMatrix.py` | `28` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/BarPackerFeatures.py` | `28` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/synthesis/BusRobGate.py` | `28` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/dna/BarPacker.py` | `27` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `27` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/PipelineRefinement.py` | `26` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/ScoreParsers.py` | `26` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/export/ScoreXMLAssembler.py` | `25` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/ropetree/RopeTree.py` | `25` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/dna/CorpusBuilder.py` | `24` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/Config.py` | `11` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/dna/DNASolver.py` | `7` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/export/OrnamentXMLBuilder.py` | `6` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/dna/DNABridge.py` | `5` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/Schema.py` | `5` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/spectral/EigenModels.py` | `5` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/synthesis/BusModels.py` | `5` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/coupled/YourMT3LogitController.py` | `4` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/Pipeline.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/DampedBeliefReinforcement.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/StateTensor.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextDiffIO.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextIdiomPriors.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/synthesis/BusFeatureExtract.py` | `3` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/SphereManifold.py` | `3` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |
| `engine/conductor/CadenzaAndGraceHelpers.py` | `2` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/ExcitationCurve.py` | `2` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/ingress/FFmpegLoader.py` | `2` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |

### Downstream Dependencies & Callees (`engine/`)

- **Leaf foundation module**: depends only on Python stdlib / scientific libraries (`numpy`, `scipy`, `librosa`, `pydantic`).

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_schema_contracts.py` | `72` |
| `tests/test_pipeline_frontend_contracts.py` | `36` |
| `tests/test_residual_evaluator_unit.py` | `36` |
| `tests/test_global_controller_unit.py` | `32` |
| `tests/test_urtext_track_builder_unit.py` | `30` |
| `tests/test_dna_solver_unit.py` | `28` |
| `tests/test_hybrid_refiner_unit.py` | `26` |
| `tests/test_score_xml_assembler_unit.py` | `26` |
| `tests/test_eigen_newton_unit.py` | `25` |
| `tests/test_red_note_slot_overlay_unit.py` | `25` |
| `tests/test_bar_grid_ssot.py` | `24` |
| `tests/test_cp4d_w3_dynamics_hairpins_lexicon.py` | `24` |
| `tests/test_sphere_hairpin_builder_unit.py` | `24` |
| `tests/test_dna_part_a.py` | `23` |
| `tests/test_bus_discrete_refiner_unit.py` | `22` |
| `tests/test_coupled_runner_coherence.py` | `22` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `22` |
| `tests/test_engraving_layout_pass_unit.py` | `22` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `20` |
| `tests/test_dynamic_mixer_solver.py` | `19` |
| `tests/test_w4d_core_remediation.py` | `19` |
| `tests/test_bus_rob_gate_unit.py` | `18` |
| `tests/test_dynamic_mixer_unit.py` | `18` |
| `tests/test_w4b_domain3_dna_matrix_and_kmgat.py` | `18` |
| `tests/test_w4d2_05_dynamics_mscx_and_ms4.py` | `18` |
| `tests/test_symbolic_lexicon_unit.py` | `4` |
| `tests/test_cp4b_core_acoustics_unit.py` | `3` |
| `tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py` | `3` |
| `tests/test_cp4d_w8_tuplet_unchord_and_acl_hairpin.py` | `3` |
| `tests/test_w1_foundation_and_physics_parity.py` | `3` |
| `tests/test_damped_bp_unit.py` | `2` |
| `tests/test_dna_bridge_unit.py` | `2` |
| `tests/test_yourmt3_runner_unit.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/Schema.py` | `engine.Schema` | `514` | `9` | `C158` | `3972` | `0` | `20` | `0` / `1` |
| `engine/SchemaBase.py` | `engine.SchemaBase` | `225` | `9` | `C159` | `286` | `7` | `9` | `2` / `3` |

### `engine/Schema.py`

#### Classes & Complete Data Contracts

##### `InstrumentSpec(CamelModel)` (`L35`)

| Field | Type | Default |
|---|---|---|
| `id` | `NonEmptyStr` | `-` |
| `name` | `NonEmptyStr` | `-` |
| `abbreviation` | `NonEmptyStr` | `-` |
| `family` | `Literal['strings', 'woodwinds', 'brass', 'percussion', 'keyboard']` | `-` |
| `musicxmlSound` | `NonEmptyStr` | `-` |
| `midiProgram` | `int` | `Field(ge=1, le=128)` |
| `clefSign` | `Literal['G', 'F', 'C', 'percussion']` | `'G'` |
| `clefLine` | `int` | `Field(default=2, ge=1, le=5)` |
| `midiMin` | `int` | `Field(ge=0, le=127)` |
| `midiMax` | `int` | `Field(ge=0, le=127)` |
| `transposeSemitones` | `int` | `0` |
| `maxPolyphony` | `int \| None` | `Field(default=None, ge=1)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateRange` | internal | `L50` | `2` | `() -> 'InstrumentSpec'` | - |

##### `InstrumentationPreset(CamelModel)` (`L56`)

| Field | Type | Default |
|---|---|---|
| `name` | `NonEmptyStr` | `-` |
| `description` | `str` | `''` |
| `instruments` | `list[InstrumentSpec]` | `Field(min_length=1)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateUniqueIds` | internal | `L62` | `3` | `() -> 'InstrumentationPreset'` | - |
| `byId` | **public** | `L70` | `3` | `(instrumentId) -> InstrumentSpec` | - |

##### `SegmentStructure(CamelModel)` (`L77`)

| Field | Type | Default |
|---|---|---|
| `segmentIndex` | `int` | `-` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `tempoBpm` | `float` | `Field(gt=0.0)` |
| `timeSigNum` | `int` | `Field(default=4, gt=0)` |
| `timeSigDen` | `int` | `Field(default=4, gt=0)` |
| `keyTonic` | `str` | `'C'` |
| `keyMode` | `Literal['major', 'minor']` | `'major'` |
| `keyFifths` | `int` | `Field(default=0, ge=-7, le=7)` |
| `keyConfidence` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `beatTimesSec` | `list[float]` | `Field(default_factory=list)` |
| `windows` | `list[BeatWindow]` | `Field(default_factory=list)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateSegmentTimes` | internal | `L92` | `2` | `() -> 'SegmentStructure'` | - |
| `durationSec` | **public** | `L98` | `1` | `() -> float` | - |

##### `StructureMap(CamelModel)` (`L102`)

| Field | Type | Default |
|---|---|---|
| `sourcePath` | `Path` | `-` |
| `durationSec` | `float` | `Field(gt=0.0)` |
| `sampleRate` | `int` | `Field(gt=0)` |
| `globalTempoBpm` | `float` | `Field(gt=0.0)` |
| `globalTimeSigNum` | `int` | `Field(default=4, gt=0)` |
| `globalTimeSigDen` | `int` | `Field(default=4, gt=0)` |
| `globalKeyTonic` | `str` | `'C'` |
| `globalKeyMode` | `Literal['major', 'minor']` | `'major'` |
| `globalKeyFifths` | `int` | `Field(default=0, ge=-7, le=7)` |
| `globalKeyConfidence` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `beatTimesSec` | `list[float]` | `Field(default_factory=list)` |
| `downbeatBeatIndices` | `list[int]` | `Field(default_factory=list)` |
| `tempoChanges` | `list[TempoChangeEvent]` | `Field(default_factory=list)` |
| `regimeBoundariesSec` | `list[float]` | `Field(default_factory=list)` |
| `leadInSec` | `float` | `Field(default=0.0, ge=0.0)` |
| `segments` | `list[SegmentStructure]` | `-` |

##### `DeTailRecord(CamelModel)` (`L121`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `NonEmptyStr` | `-` |
| `midiPitch` | `int` | `Field(ge=0, le=127)` |
| `dynamic` | `str` | `'mf'` |
| `sampleRate` | `int` | `Field(default=44100, gt=0)` |
| `nCqtBins` | `int` | `Field(default=264, gt=0)` |
| `spectralCentroidHz` | `float` | `Field(ge=0.0)` |
| `attackRms` | `float` | `Field(ge=0.0)` |
| `sustainRms` | `float` | `Field(ge=0.0)` |
| `sustainCqtNorm` | `float` | `Field(default=0.0, ge=0.0)` |
| `tailCqtNorm` | `float` | `Field(default=0.0, ge=0.0)` |
| `tailDecaySec` | `float` | `Field(ge=0.0)` |
| `harmonicRatios` | `list[float]` | `Field(default_factory=list)` |

##### `NoteEvent(CamelModel)` (`L136`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `NonEmptyStr` | `-` |
| `midiPitch` | `int` | `Field(ge=0, le=127)` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `offsetSec` | `float` | `Field(gt=0.0)` |
| `velocity` | `int` | `Field(default=80, ge=1, le=127)` |
| `rawVelocity` | `int \| None` | `Field(default=None, ge=1, le=127)` |
| `rawDurationSec` | `float \| None` | `Field(default=None, gt=0.0)` |
| `confidence` | `float` | `Field(default=0.5, ge=0.0, le=1.0)` |
| `voice` | `int` | `Field(default=1, ge=1, le=4)` |
| `dynamic` | `DynamicLevel` | `'mf'` |
| `articulation` | `ArticulationType` | `'none'` |
| `source` | `Literal['nmf', 'midi_seed', 'fused', 'neural_piano', 'neural_orchestra', 'hyb...` | `'nmf'` |
| `isAdvisoryRedNote` | `bool` | `False` |
| `advisoryReason` | `str \| None` | `None` |
| `advisoryConfidence` | `float \| None` | `Field(default=None, ge=0.0, le=1.0)` |
| `ornamentId` | `str \| None` | `None` |
| `chordClusterId` | `int \| None` | `Field(default=None, ge=0)` |
| `noteUid` | `int \| None` | `Field(default=None, ge=0)` |
| `notatedOffsetSec` | `float \| None` | `Field(default=None, gt=0.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateTimes` | internal | `L158` | `5` | `() -> 'NoteEvent'` | - |
| `durationSec` | **public** | `L170` | `1` | `() -> float` | - |

##### `HairpinEvent(CamelModel)` (`L174`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `NonEmptyStr` | `-` |
| `wedgeType` | `Literal['crescendo', 'diminuendo']` | `-` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `startDynamic` | `DynamicLevel` | `'p'` |
| `endDynamic` | `DynamicLevel` | `'f'` |
| `hidden` | `bool` | `False` |
| `source` | `Literal['conductor', 'sphere_print', 'sphere_perform']` | `'conductor'` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateHairpinTimes` | internal | `L185` | `9` | `() -> 'HairpinEvent'` | - |

##### `TempoCurveEvent(CamelModel)` (`L198`)

| Field | Type | Default |
|---|---|---|
| `label` | `Literal['rit.', 'rall.', 'allargando', 'morendo', 'accel.', 'stringendo', 'ru...` | `-` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `startBpm` | `float` | `Field(gt=0.0)` |
| `endBpm` | `float` | `Field(gt=0.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateTempoCurve` | internal | `L206` | `6` | `() -> 'TempoCurveEvent'` | - |

##### `TempoChangeEvent(CamelModel)` (`L216`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `timeSec` | `float` | `Field(ge=0.0)` |
| `tempoBpm` | `float` | `Field(gt=0.0)` |
| `label` | `str` | `''` |

##### `ExpressionEvent(CamelModel)` (`L223`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `NonEmptyStr` | `-` |
| `measureNumber` | `int` | `Field(ge=1)` |
| `text` | `ExpressionText` | `-` |

##### `PedalEvent(CamelModel)` (`L229`)

| Field | Type | Default |
|---|---|---|
| `ccNumber` | `Literal[64, 66, 67]` | `64` |
| `pedalType` | `Literal['sustain', 'sostenuto', 'una_corda']` | `'sustain'` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `confidence` | `float` | `Field(default=0.85, ge=0.0, le=1.0)` |
| `source` | `Literal['neural_piano', 'hybrid_acoustic']` | `'neural_piano'` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validatePedalTimes` | internal | `L238` | `7` | `() -> 'PedalEvent'` | - |

##### `FormMarkerEvent(CamelModel)` (`L254`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `markerType` | `Literal['double_barline', 'final_barline', 'fermata', 'repeat_start', 'repeat...` | `-` |
| `label` | `str` | `''` |
| `placement` | `Literal['left', 'right']` | `'left'` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_defaultPlacement` | internal | `L264` | `3` | `() -> 'FormMarkerEvent'` | - |

##### `OctaveShiftEvent(CamelModel)` (`L270`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `NonEmptyStr` | `-` |
| `shiftType` | `Literal['8va', '8vb']` | `'8va'` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateOctaveTimes` | internal | `L277` | `2` | `() -> 'OctaveShiftEvent'` | - |

##### `QuantizedSlot(CamelModel)` (`L283`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `NonEmptyStr` | `-` |
| `voice` | `int` | `Field(default=1, ge=1, le=4)` |
| `midiPitch` | `int` | `Field(ge=0, le=127)` |
| `startDiv` | `int` | `Field(ge=0)` |
| `endDiv` | `int` | `Field(gt=0)` |
| `gridName` | `Literal['1/16', '1/12', '1/20', '1/24', '1/32']` | `'1/16'` |
| `dynamic` | `DynamicLevel` | `'mf'` |
| `articulation` | `ArticulationType` | `'none'` |
| `velocity` | `int` | `Field(default=80, ge=1, le=127)` |
| `isAdvisoryRedNote` | `bool` | `False` |
| `ornamentId` | `str \| None` | `None` |
| `arpeggiateDirection` | `Literal['up', 'down', 'none']` | `'none'` |
| `arpeggiateNumber` | `int \| None` | `Field(default=None, ge=1, le=6)` |
| `leadingGraces` | `list[GraceNoteSpec]` | `Field(default_factory=list)` |
| `isCueSized` | `bool` | `False` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateSlotDivs` | internal | `L301` | `2` | `() -> 'QuantizedSlot'` | - |

##### `BarNodeStructuralPriors(CamelModel)` (`L311`) — Domain-3 bounded soft structural priors propagated via KM-damped Banach GAT (0 pitch mutation).

| Field | Type | Default |
|---|---|---|
| `level0Dim` | `int` | `Field(default=0, ge=0)` |
| `level1Dim` | `int` | `Field(default=0, ge=0)` |
| `totalBars` | `int` | `Field(default=0, ge=0)` |
| `sectionRoots` | `list[int]` | `Field(default_factory=list)` |
| `exemplarBarByBar` | `dict[int, int]` | `Field(default_factory=dict)` |
| `anchorScores` | `dict[int, float]` | `Field(default_factory=dict)` |
| `preferredGrids` | `dict[int, str]` | `Field(default_factory=dict)` |
| `gridBiases` | `dict[int, dict[str, float]]` | `Field(default_factory=dict)` |
| `chordCardPriors` | `dict[int, float]` | `Field(default_factory=dict)` |
| `handSymmetryBiases` | `dict[int, float]` | `Field(default_factory=dict)` |
| `handSplitPitchPriors` | `dict[int, float]` | `Field(default_factory=dict)` |
| `ornamentBiases` | `dict[int, dict[str, float]]` | `Field(default_factory=dict)` |
| `externalOodClamped` | `bool` | `False` |
| `kmIterations` | `int` | `Field(default=0, ge=0)` |
| `maxContractionRatio` | `float` | `Field(default=0.0, ge=0.0)` |
| `empiricalLipschitz` | `float` | `Field(default=0.0, ge=0.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `sliceToSubgraph` | **public** | `L331` | `7` | `(baseBar, nSubBars) -> 'BarNodeStructuralPriors'` | Re-index bar-keyed priors `[baseBar .. baseBar + nSubBars - 1]` to 1-based local subgraph bars. |

##### `CandidateNoteGraph(CamelModel)` (`L351`)

| Field | Type | Default |
|---|---|---|
| `presetName` | `NonEmptyStr` | `-` |
| `durationSec` | `float` | `Field(gt=0.0)` |
| `tempoBpm` | `float` | `Field(gt=0.0)` |
| `timeSigNum` | `int` | `Field(default=4, gt=0)` |
| `timeSigDen` | `int` | `Field(default=4, gt=0)` |
| `keyFifths` | `int` | `Field(default=0, ge=-7, le=7)` |
| `keyMode` | `Literal['major', 'minor']` | `'major'` |
| `notes` | `list[NoteEvent]` | `Field(default_factory=list)` |
| `nmfReconstructionError` | `float` | `Field(default=0.0, ge=0.0)` |
| `notesPerInstrument` | `dict[str, int]` | `Field(default_factory=dict)` |
| `instrumentGains` | `dict[str, float]` | `Field(default_factory=dict)` |
| `mixerBypassed` | `bool` | `True` |
| `residualBars` | `list['ResidualBar']` | `Field(default_factory=list)` |
| `hairpins` | `list[HairpinEvent]` | `Field(default_factory=list)` |
| `tempoCurves` | `list[TempoCurveEvent]` | `Field(default_factory=list)` |
| `tempoChanges` | `list[TempoChangeEvent]` | `Field(default_factory=list)` |
| `beatTimesSec` | `list[float]` | `Field(default_factory=list)` |
| `downbeatBeatIndices` | `list[int]` | `Field(default_factory=list)` |
| `regimeBoundariesSec` | `list[float]` | `Field(default_factory=list)` |
| `leadInSec` | `float` | `Field(default=0.0, ge=0.0)` |
| `expressions` | `list[ExpressionEvent]` | `Field(default_factory=list)` |
| `quantizedSlots` | `list[QuantizedSlot]` | `Field(default_factory=list)` |
| `pedals` | `list[PedalEvent]` | `Field(default_factory=list)` |
| `formMarkers` | `list[FormMarkerEvent]` | `Field(default_factory=list)` |
| `octaveShifts` | `list[OctaveShiftEvent]` | `Field(default_factory=list)` |
| `hallProfile` | `dict[str, Any] \| None` | `None` |
| `beatTemposBpm` | `list[float]` | `Field(default_factory=list)` |
| `beatPlaybackDynamics` | `list[str]` | `Field(default_factory=list)` |
| `beatPlaybackDynamicsByInstrument` | `dict[str, list[str]]` | `Field(default_factory=dict)` |
| `transientDynamics` | `list[TransientDynamicEvent]` | `Field(default_factory=list)` |
| `sphereProfile` | `dict[str, Any] \| None` | `None` |
| `populisPreferredGrids` | `dict[int, str]` | `Field(default_factory=dict)` |
| `populisMotifAnchors` | `dict[int, int]` | `Field(default_factory=dict)` |
| `barLocalKeys` | `dict[int, tuple[int, str]]` | `Field(default_factory=dict)` |
| `globalControllerReport` | `dict[str, Any] \| None` | `None` |
| `featureRoutingPlan` | `dict[str, Any] \| None` | `None` |
| `softDnaSummary` | `SoftDnaSummary \| None` | `None` |
| `barNodePriors` | `BarNodeStructuralPriors \| None` | `None` |
| `ornaments` | `list[OrnamentEvent]` | `Field(default_factory=list)` |
| `ornamentProtectedBars` | `list[int]` | `Field(default_factory=list)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateFiniteAnyPayloads` | internal | `L395` | `1` | `(v) -> dict[str, Any] \| None` | - |
| `_validateGraphGains` | internal | `L400` | `3` | `(v) -> dict[str, float]` | - |

##### `ResidualBar(CamelModel)` (`L407`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `cqtResidual` | `float` | `Field(ge=0.0)` |
| `confidence` | `float` | `Field(ge=0.0, le=1.0)` |
| `flagged` | `bool` | `False` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateBarTimes` | internal | `L416` | `2` | `() -> 'ResidualBar'` | - |

##### `RopeSlice(CamelModel)` (`L422`)

| Field | Type | Default |
|---|---|---|
| `sliceIndex` | `int` | `Field(ge=0)` |
| `startMeasure` | `int` | `Field(ge=1)` |
| `endMeasure` | `int` | `Field(ge=1)` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `tuttiDensity` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `depthLevel` | `Literal[1, 2, 3]` | `1` |
| `activeFamilies` | `list[str]` | `Field(default_factory=list)` |
| `cqtResidual` | `float` | `Field(default=1.0, ge=0.0)` |
| `dirty` | `bool` | `True` |
| `iterations` | `int` | `Field(default=0, ge=0)` |
| `notes` | `list[NoteEvent]` | `Field(default_factory=list)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateSliceBounds` | internal | `L437` | `3` | `() -> 'RopeSlice'` | - |
| `durationSec` | **public** | `L445` | `1` | `() -> float` | - |

##### `MixerSolution(CamelModel)` (`L449`)

| Field | Type | Default |
|---|---|---|
| `instrumentGains` | `dict[str, float]` | `Field(default_factory=dict)` |
| `instrumentDynamics` | `dict[str, str]` | `Field(default_factory=dict)` |
| `predictedErrorBefore` | `float` | `Field(default=0.0, ge=0.0)` |
| `predictedErrorAfter` | `float` | `Field(default=0.0, ge=0.0)` |
| `mixerBypassed` | `bool` | `True` |
| `reason` | `str` | `''` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateGains` | internal | `L458` | `3` | `() -> 'MixerSolution'` | - |

##### `RecoveryResult(CamelModel)` (`L465`)

| Field | Type | Default |
|---|---|---|
| `inputAudio` | `Path` | `-` |
| `musicxmlPath` | `Path` | `-` |
| `msczPath` | `Path \| None` | `None` |
| `urtextMusicxmlPath` | `Path \| None` | `None` |
| `urtextMsczPath` | `Path \| None` | `None` |
| `urtextDiffPath` | `Path \| None` | `None` |
| `urtextEditsApplied` | `int` | `0` |
| `urtextNoteCount` | `int \| None` | `None` |
| `heatmapJsonPath` | `Path \| None` | `None` |
| `heatmapHtmlPath` | `Path \| None` | `None` |
| `structure` | `StructureMap` | `-` |
| `noteCount` | `int` | `Field(ge=0)` |
| `notesPerInstrument` | `dict[str, int]` | `Field(default_factory=dict)` |
| `nmfReconstructionError` | `float` | `0.0` |
| `meanSliceResidual` | `float \| None` | `None` |
| `stage2Iterations` | `int` | `0` |
| `youtubeCodec` | `str` | `'youtube_opus128'` |
| `frontendMode` | `str` | `''` |
| `hairpinCount` | `int` | `0` |
| `tempoCurveCount` | `int` | `0` |
| `familyPromotions` | `int` | `0` |
| `dnaDominantStyle` | `str \| None` | `None` |
| `dnaIsHybrid` | `bool` | `False` |
| `dnaHex` | `str \| None` | `None` |
| `dnaComposerAffinity` | `dict[str, float]` | `Field(default_factory=dict)` |
| `dnaChromaticTolerance` | `float \| None` | `None` |
| `dnaProtectedBars` | `list[int]` | `Field(default_factory=list)` |
| `dnaNormBefore` | `float \| None` | `None` |
| `dnaNormAfter` | `float \| None` | `None` |
| `dnaUniversePath` | `Path \| None` | `None` |
| `mixerBypassed` | `bool` | `True` |
| `instrumentGains` | `dict[str, float]` | `Field(default_factory=dict)` |
| `residualBars` | `list[ResidualBar]` | `Field(default_factory=list)` |
| `pedalCount` | `int` | `0` |
| `formMarkerCount` | `int` | `0` |
| `hallRt60Sec` | `float \| None` | `None` |
| `hallTuningA4Hz` | `float \| None` | `None` |
| `sphereHiddenBeats` | `int` | `0` |
| `gaussNewtonObjBefore` | `float \| None` | `None` |
| `gaussNewtonObjAfter` | `float \| None` | `None` |
| `eigenMissingCandidates` | `int` | `0` |
| `eigenSpuriousCandidates` | `int` | `0` |
| `reverbAuxSend` | `float \| None` | `None` |
| `trebleShelfDb` | `float \| None` | `None` |
| `elapsedSec` | `float` | `Field(default=0.0, ge=0.0)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_remapBarDict` | internal | `L307` | `4` | `(src, remap, copyVal) -> dict[int, Any]` | - |

### `engine/SchemaBase.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_SNAKE_ALIAS_EXCEPTIONS` | `L12` | `{'familyOnehot5': 'family_onehot_5', 'harmonicProfile8': 'harmonic_profile_8', 'intervalHist6': 'interval_hist_6', 'raw20msEnvCorr': 'raw_20ms_env_corr'}` |
| `DYNAMICS_ORDER_8` | `L93` | `('ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff')` |
| `_DYNAMICS_RANK` | `L94` | `{d: i for i, d in enumerate(DYNAMICS_ORDER_8)}` |
| `TRANSIENT_DYNAMIC_MARKS` | `L96` | `('sf', 'sfz', 'sffz', 'fz', 'fp', 'sfp', 'rfz')` |
| `_PEDAL_CC_TO_TYPE` | `L105` | `{64: 'sustain', 66: 'sostenuto', 67: 'una_corda'}` |
| `_PEDAL_TYPE_TO_CC` | `L106` | `{v: k for k, v in _PEDAL_CC_TO_TYPE.items()}` |
| `_RIGHT_DEFAULT_MARKERS` | `L107` | `frozenset({'double_barline', 'final_barline', 'fermata', 'repeat_end'})` |

#### Classes & Complete Data Contracts

##### `CamelModel(BaseModel)` (`L48`) — Transkun-style camelCase Pydantic base preserving snake_case JSON wire compatibility.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_rejectBoolOnNumericFields` | internal | `L58` | `5` | `(val, info) -> Any` | - |
| `__setattr__` | **public** | `L65` | `4` | `(name, value) -> None` | - |
| `model_dump` | **public** | `L77` | `1` | `(*args, **kwargs) -> dict[str, Any]` | - |
| `model_dump_json` | **public** | `L81` | `1` | `(*args, **kwargs) -> str` | - |

##### `FrozenCamelModel(CamelModel)` (`L86`) — Shallow-immutable CamelModel inheriting all CamelModel validation contracts with frozen=True.

- *Marker / exception class with no additional fields or methods.*

##### `AudioMetadata(CamelModel)` (`L128`)

| Field | Type | Default |
|---|---|---|
| `sourcePath` | `Path` | `-` |
| `durationSec` | `float` | `Field(gt=0.0)` |
| `sampleRate` | `int` | `Field(gt=0)` |
| `channels` | `int` | `Field(gt=0)` |
| `codec` | `str` | `'unknown'` |
| `bitRate` | `int \| None` | `Field(default=None, ge=0)` |

##### `CodecMetadataVersion(FrozenCamelModel)` (`L137`)

| Field | Type | Default |
|---|---|---|
| `metadataVersion` | `int` | `Field(default=1, ge=1)` |
| `taskName` | `NonEmptyStr` | `'mc13_full_plus_256'` |
| `vocabSize` | `int` | `Field(ge=1)` |
| `programVocabHash` | `NonEmptyStr` | `-` |
| `trainedProgramsCount` | `int` | `Field(ge=1)` |
| `maxShiftTicks` | `int` | `Field(default=1000, ge=1)` |
| `logitTemp` | `float` | `Field(default=1.0, gt=0.0)` |

##### `BeatWindow(CamelModel)` (`L147`)

| Field | Type | Default |
|---|---|---|
| `windowIndex` | `int` | `Field(ge=0)` |
| `startBeat` | `float` | `-` |
| `endBeat` | `float` | `-` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `label` | `str` | `-` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateWindowTimes` | internal | `L156` | `3` | `() -> 'BeatWindow'` | - |

##### `SoftDnaSummary(FrozenCamelModel)` (`L164`)

| Field | Type | Default |
|---|---|---|
| `dominantStyle` | `NonEmptyStr` | `'unknown'` |
| `alphaBar` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `chromaticTolerance` | `float` | `Field(default=0.35, ge=0.0, le=1.0)` |
| `barAlphas` | `dict[int, float]` | `Field(default_factory=dict)` |
| `barStyles` | `dict[int, str]` | `Field(default_factory=dict)` |
| `styleAffinities` | `dict[str, float]` | `Field(default_factory=dict)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateBarAlphas` | internal | `L174` | `5` | `(v) -> dict[int, float]` | - |
| `_validateStyleAffinities` | internal | `L182` | `5` | `(v) -> dict[str, float]` | - |

##### `GraceNoteSpec(FrozenCamelModel)` (`L189`)

| Field | Type | Default |
|---|---|---|
| `midiPitch` | `int` | `Field(ge=0, le=127)` |
| `slash` | `bool` | `True` |
| `velocity` | `int` | `Field(default=72, ge=1, le=127)` |
| `onsetSec` | `float` | `Field(default=0.0, ge=0.0)` |
| `durationSec` | `float` | `Field(default=0.04, gt=0.0)` |

##### `TransientDynamicEvent(FrozenCamelModel)` (`L197`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `NonEmptyStr` | `-` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `mark` | `TransientDynamicMark` | `'fz'` |
| `impulseDb` | `float` | `Field(default=0.0, allow_inf_nan=False)` |

##### `OrnamentEvent(FrozenCamelModel)` (`L204`)

| Field | Type | Default |
|---|---|---|
| `ornamentId` | `NonEmptyStr` | `-` |
| `ornamentType` | `OrnamentType` | `-` |
| `instrumentId` | `NonEmptyStr` | `-` |
| `voice` | `int` | `Field(default=1, ge=1, le=4)` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `anchorOnsetSec` | `float` | `Field(ge=0.0)` |
| `memberNoteIndices` | `tuple[int, ...]` | `()` |
| `memberPitches` | `tuple[int, ...]` | `()` |
| `direction` | `Literal['up', 'down', 'none']` | `'none'` |
| `slash` | `bool` | `False` |
| `crossStaff` | `bool` | `False` |
| `auxPitch` | `int \| None` | `Field(default=None, ge=0, le=127)` |
| `realizedNoteCount` | `int` | `Field(default=1, ge=1)` |
| `barNumber` | `int` | `Field(default=1, ge=1)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateOrnamentTimes` | internal | `L222` | `2` | `() -> 'OrnamentEvent'` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_camelToSnakeAlias` | internal | `L18` | `2` | `(fieldName) -> str` | - |
| `_validateNoNonFiniteAny` | internal | `L25` | `8` | `(val) -> Any` | - |
| `_isNumericAnnotation` | internal | `L39` | `4` | `(ann) -> bool` | - |
| `isAdvisoryNote` | **public** | `L110` | `3` | `(note) -> bool` | Layer-0 SSOT predicate for Tier-1 Red (`isAdvisoryRedNote`) and Tier-2 Amber (`advisoryTier > 0`) notes. |
| `toPascalStem` | **public** | `L115` | `9` | `(stem) -> str` | Convert any filename stem cleanly into deterministic Transkun-aligned PascalCase. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [04. Configuration & Presets](04-Configuration-And-Presets.md) | Next: [06. FFmpeg Audio Ingress & Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md)
