# 05. Schema & CamelModel IR

> Typed Intermediate Representation (IR) contracts and dual camelCase/snake_case wire compatibility via `CamelModel`.

## `CamelModel` and `FrozenCamelModel`

Following the codebase migration to Transkun-style `PascalCase`/`camelCase`, every Pydantic model in `engine/` inherits from `CamelModel` (or immutable `FrozenCamelModel` for hashable raw neural notes `RawPianoNote`, `PedalSpan`, `RawMT3Note`) defined in `engine/Schema.py`.

### Wire Compatibility Contract

`CamelModel` configures Pydantic v2 with:
- `alias_generator = _camelToSnakeAlias` (with explicit exact mapping for 6 digit-boundary keys such as `raw20msEnvCorr -> raw_20ms_env_corr`, `topKMatches -> top_k_matches`, `familyOnehot5 -> family_onehot_5`).
- `populate_by_name = True` so constructors and `model_validate(...)` accept **both** `camelCase` (`NoteEvent(midiPitch=72, ...)`) and legacy `snake_case` (`NoteEvent.model_validate({"midiPitch": 72, ...})`).
- `model_dump()` and `model_dump_json()` default to `by_alias=True`, guaranteeing 100% backwards compatibility with existing JSON instrumentation presets, CLI JSON contracts, cached disk fixtures, and BYOK LLM JSON schemas.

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
    +list~PedalEvent~ pedals
    +list~FormMarkerEvent~ formMarkers
    +list~OctaveShiftEvent~ octaveShifts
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

`NoteEvent._validateTimes` automatically captures `rawVelocity` and `rawDurationSec` at creation time if omitted. Downstream quantization, articulation, and velocity-shaping passes read these immutable raw anchors so repeated refinement passes never suffer cumulative drift or quantization erosion.

## Mathematical Formulations & Bijective Wire-Schema Mapping

`CamelModel` and `FrozenCamelModel` enforce a **bijective naming isomorphism** `phi` between **internal Transkun-aligned Python fields** (`camelCase`) and **external JSON/SQLite wire keys** (`snake_case`), with `populate_by_name = True` and default `by_alias = True`:

$$
\phi : \mathcal{K}_{\text{camel}} \xrightarrow{\sim} \mathcal{K}_{\text{snake}}, \qquad \text{dump}(\text{validate}(\phi(x))) = \phi(x)
$$

- **Explicit Exception Table**: `_EXPLICIT_SNAKE_ALIASES` protects the **6 digit-adjacent fields** (`familyOnehot5`, `harmonicProfile8`, `intervalHist6`, `raw20msEnvCorr`, `topKDirtyBars`, `topKMatches`) so **zero wire-contract breakage** occurs across cached SQLite/JSON artifacts.
- **Note Geometry Invariant**: Every `NoteEvent` enforces `onsetSec < offsetSec`, `21 <= midiPitch <= 108`, and `1 <= velocity <= 127`.

## Graphify Tree Observability

- **Architectural Layer**: **Core & Contracts**
- **Owned Tree Nodes**: `1` module(s) (`Schema.py`)
- **Graphify Community Membership**: `Community 6`, `Community 7`, `Community 9`, `Community 15`, `Community 20`, `Community 22`, `Community 25`, `Community 40`, `Community 42`, `Community 51`, `Community 52`, `Community 53`, `Community 55`, `Community 66`, `Community 84`, `Community 86`, `Community 89`, `Community 100`, `Community 101`, `Community 111`, `Community 113`, `Community 114`
- **Live AST Footprint**: `35` Graphify symbol nodes, `1812` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (34)"]
    UP_engine_refiner_PatchApplier_py["PatchApplier.py (33)"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (33)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (32)"]
    UP_engine_structure_FormAnalyzer_py["FormAnalyzer.py (32)"]
    UP_engine_conductor_ConductorPass_py["ConductorPass.py (31)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_Schema_py["Schema.py"]
  end
  UP_engine_PipelineFrontend_py --> OW_engine_Schema_py
  UP_engine_refiner_PatchApplier_py --> OW_engine_Schema_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_Schema_py
  UP_engine_structure_FormAnalyzer_py --> OW_engine_Schema_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_Schema_py
  UP_engine_conductor_ConductorPass_py --> OW_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineFrontend.py` | `34` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/refiner/PatchApplier.py` | `33` | [49-BYOK-Symbolic-Patch-Applier-And-Guardrails](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md) |
| `engine/ropetree/HybridRefiner.py` | `33` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `32` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/structure/FormAnalyzer.py` | `32` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/conductor/ConductorPass.py` | `31` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/PipelineRMSExport.py` | `28` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRefinement.py` | `27` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ropetree/RopeCoordinator.py` | `27` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/spectral/EigenNewton.py` | `27` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/export/ScoreXMLAssembler.py` | `26` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/conductor/GlobalController.py` | `24` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/synthesis/ResidualEvaluator.py` | `24` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/dna/ScoreParsers.py` | `23` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/refiner/Prompts.py` | `23` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `23` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/dna/BarPackerFeatures.py` | `21` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/ropetree/RopeTree.py` | `21` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/coupled/UrtextArbitrator.py` | `20` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `19` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/Benchmark.py` | `19` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/spectral/NeuralOrchestraRouting.py` | `19` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/synthesis/BusRobGate.py` | `19` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/conductor/PopulisConsensus.py` | `18` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/dna/DNABridge.py` | `18` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |

### Downstream Dependencies & Callees (`engine/`)

- **Leaf foundation module**: depends only on Python stdlib / scientific libraries (`numpy`, `scipy`, `librosa`, `pydantic`).

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `18` |
| `tests/test_dna_part_a.py` | `17` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `17` |
| `tests/test_rope_tree.py` | `15` |
| `tests/test_s09_5a_forensic_repairs.py` | `14` |
| `tests/test_s12_coupled_graph_runner.py` | `14` |
| `tests/test_refiner.py` | `13` |
| `tests/test_conductor_rtree.py` | `12` |
| `tests/test_dynamic_mixer_solver.py` | `12` |
| `tests/test_dna_part_d.py` | `11` |
| `tests/test_export_roundtrip.py` | `11` |
| `tests/test_s09_urtext_dual_output.py` | `11` |
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `11` |
| `tests/test_sprint4_leadin_and_fermata.py` | `11` |
| `tests/test_sprint6_zero_loss_quantizer.py` | `11` |
| `tests/test_s08_t5_stitching_r8.py` | `10` |
| `tests/test_sprint10_dna_byok_closedloop_rms.py` | `10` |
| `tests/test_all_features_and_byok_isolated.py` | `9` |
| `tests/test_s01_hygiene_bugs_polar.py` | `9` |
| `tests/test_s05_yourmt3_wpn4.py` | `9` |
| `tests/test_spectral.py` | `9` |
| `tests/test_sprint1_routing_and_raw_anchors.py` | `9` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `9` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `9` |
| `tests/test_wp3_dual_clock_bus.py` | `9` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/Schema.py` | `engine.Schema` | `402` | `4` | `C40` | `1812` | `1` | `23` | `0` / `1` |

### `engine/Schema.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_SNAKE_ALIAS_EXCEPTIONS` | `L9` | `{'familyOnehot5': 'family_onehot_5', 'harmonicProfile8': 'harmonic_profile_8', 'intervalHist6': 'interval_hist_6', 'raw20msEnvCorr': 'raw_20ms_env_corr', 'topKDirtyBars': 'top_k_dirty_bars', 'topKMatches': 'top_k_matc...` |

#### Classes & Complete Data Contracts

##### `CamelModel(BaseModel)` (`L25`) — Transkun-style camelCase Pydantic base preserving snake_case JSON wire compatibility.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `model_dump` | **public** | `L30` | `1` | `(*args, **kwargs) -> dict[str, Any]` | - |
| `model_dump_json` | **public** | `L34` | `1` | `(*args, **kwargs) -> str` | - |

##### `FrozenCamelModel(CamelModel)` (`L39`) — Immutable hashable CamelModel accepting both camelCase and legacy snake_case JSON kwargs.

- *Marker / exception class with no additional fields or methods.*

##### `InstrumentSpec(CamelModel)` (`L46`)

| Field | Type | Default |
|---|---|---|
| `id` | `str` | `-` |
| `name` | `str` | `-` |
| `abbreviation` | `str` | `-` |
| `family` | `Literal['strings', 'woodwinds', 'brass', 'percussion', 'keyboard']` | `-` |
| `musicxmlSound` | `str` | `-` |
| `midiProgram` | `int` | `Field(ge=1, le=128)` |
| `clefSign` | `Literal['G', 'F', 'C']` | `'G'` |
| `clefLine` | `int` | `Field(default=2, ge=1, le=5)` |
| `midiMin` | `int` | `Field(ge=21, le=108)` |
| `midiMax` | `int` | `Field(ge=21, le=108)` |
| `transposeSemitones` | `int` | `0` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateRange` | internal | `L60` | `2` | `() -> 'InstrumentSpec'` | - |

##### `InstrumentationPreset(CamelModel)` (`L66`)

| Field | Type | Default |
|---|---|---|
| `name` | `str` | `-` |
| `description` | `str` | `''` |
| `instruments` | `list[InstrumentSpec]` | `-` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `byId` | **public** | `L71` | `3` | `(instrumentId) -> InstrumentSpec` | - |

##### `AudioMetadata(CamelModel)` (`L78`)

| Field | Type | Default |
|---|---|---|
| `sourcePath` | `Path` | `-` |
| `durationSec` | `float` | `-` |
| `sampleRate` | `int` | `-` |
| `channels` | `int` | `-` |
| `codec` | `str` | `'unknown'` |
| `bitRate` | `int \| None` | `None` |

##### `BeatWindow(CamelModel)` (`L87`)

| Field | Type | Default |
|---|---|---|
| `windowIndex` | `int` | `-` |
| `startBeat` | `float` | `-` |
| `endBeat` | `float` | `-` |
| `startSec` | `float` | `-` |
| `endSec` | `float` | `-` |
| `label` | `str` | `-` |

##### `SegmentStructure(CamelModel)` (`L96`)

| Field | Type | Default |
|---|---|---|
| `segmentIndex` | `int` | `-` |
| `startSec` | `float` | `-` |
| `endSec` | `float` | `-` |
| `tempoBpm` | `float` | `-` |
| `timeSigNum` | `int` | `4` |
| `timeSigDen` | `int` | `4` |
| `keyTonic` | `str` | `'C'` |
| `keyMode` | `Literal['major', 'minor']` | `'major'` |
| `keyFifths` | `int` | `0` |
| `keyConfidence` | `float` | `0.0` |
| `beatTimesSec` | `list[float]` | `Field(default_factory=list)` |
| `windows` | `list[BeatWindow]` | `Field(default_factory=list)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `durationSec` | **public** | `L111` | `1` | `() -> float` | - |

##### `StructureMap(CamelModel)` (`L115`)

| Field | Type | Default |
|---|---|---|
| `sourcePath` | `Path` | `-` |
| `durationSec` | `float` | `-` |
| `sampleRate` | `int` | `-` |
| `globalTempoBpm` | `float` | `-` |
| `globalTimeSigNum` | `int` | `4` |
| `globalTimeSigDen` | `int` | `4` |
| `globalKeyTonic` | `str` | `'C'` |
| `globalKeyMode` | `Literal['major', 'minor']` | `'major'` |
| `globalKeyFifths` | `int` | `0` |
| `globalKeyConfidence` | `float` | `0.0` |
| `beatTimesSec` | `list[float]` | `Field(default_factory=list)` |
| `downbeatBeatIndices` | `list[int]` | `Field(default_factory=list)` |
| `tempoChanges` | `list[TempoChangeEvent]` | `Field(default_factory=list)` |
| `regimeBoundariesSec` | `list[float]` | `Field(default_factory=list)` |
| `leadInSec` | `float` | `Field(default=0.0, ge=0.0)` |
| `segments` | `list[SegmentStructure]` | `-` |

##### `DeTailRecord(CamelModel)` (`L134`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `str` | `-` |
| `midiPitch` | `int` | `Field(ge=21, le=108)` |
| `dynamic` | `str` | `'mf'` |
| `sampleRate` | `int` | `44100` |
| `nCqtBins` | `int` | `264` |
| `spectralCentroidHz` | `float` | `-` |
| `attackRms` | `float` | `-` |
| `sustainRms` | `float` | `-` |
| `sustainCqtNorm` | `float` | `0.0` |
| `tailDecaySec` | `float` | `-` |
| `harmonicRatios` | `list[float]` | `Field(default_factory=list)` |

##### `NoteEvent(CamelModel)` (`L148`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `str` | `-` |
| `midiPitch` | `int` | `Field(ge=21, le=108)` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `offsetSec` | `float` | `Field(gt=0.0)` |
| `velocity` | `int` | `Field(default=80, ge=1, le=127)` |
| `rawVelocity` | `int \| None` | `Field(default=None, ge=1, le=127)` |
| `rawDurationSec` | `float \| None` | `Field(default=None, gt=0.0)` |
| `confidence` | `float` | `Field(default=0.5, ge=0.0, le=1.0)` |
| `voice` | `int` | `Field(default=1, ge=1, le=4)` |
| `dynamic` | `str` | `'mf'` |
| `articulation` | `Literal['none', 'staccato', 'legato', 'accent', 'tenuto', 'appoggiatura']` | `'none'` |
| `source` | `Literal['nmf', 'midi_seed', 'fused', 'refiner', 'neural_piano', 'neural_orche...` | `'nmf'` |
| `isAdvisoryRedNote` | `bool` | `False` |
| `advisoryReason` | `str \| None` | `None` |
| `advisoryConfidence` | `float \| None` | `Field(default=None, ge=0.0, le=1.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateTimes` | internal | `L176` | `4` | `() -> 'NoteEvent'` | - |
| `durationSec` | **public** | `L186` | `1` | `() -> float` | - |

##### `HairpinEvent(CamelModel)` (`L190`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `str` | `-` |
| `wedgeType` | `Literal['crescendo', 'diminuendo']` | `-` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `startDynamic` | `str` | `'p'` |
| `endDynamic` | `str` | `'f'` |
| `hidden` | `bool` | `False` |
| `source` | `Literal['conductor', 'sphere_print', 'sphere_perform']` | `'conductor'` |

##### `TempoCurveEvent(CamelModel)` (`L201`)

| Field | Type | Default |
|---|---|---|
| `label` | `Literal['rit.', 'accel.']` | `-` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `startBpm` | `float` | `Field(gt=0.0)` |
| `endBpm` | `float` | `Field(gt=0.0)` |

##### `TempoChangeEvent(CamelModel)` (`L209`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `timeSec` | `float` | `Field(ge=0.0)` |
| `tempoBpm` | `float` | `Field(gt=0.0)` |
| `label` | `str` | `''` |

##### `ExpressionEvent(CamelModel)` (`L216`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `str` | `-` |
| `measureNumber` | `int` | `Field(ge=1)` |
| `text` | `str` | `Field(min_length=1, max_length=48)` |

##### `PedalEvent(CamelModel)` (`L222`)

| Field | Type | Default |
|---|---|---|
| `ccNumber` | `Literal[64, 67]` | `64` |
| `pedalType` | `Literal['sustain', 'una_corda']` | `'sustain'` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `confidence` | `float` | `Field(default=0.85, ge=0.0, le=1.0)` |
| `source` | `Literal['neural_piano', 'hybrid_acoustic', 'refiner']` | `'neural_piano'` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validatePedalTimes` | internal | `L231` | `2` | `() -> 'PedalEvent'` | - |

##### `FormMarkerEvent(CamelModel)` (`L237`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `markerType` | `Literal['double_barline', 'final_barline', 'fermata', 'repeat_start', 'repeat...` | `-` |
| `label` | `str` | `''` |
| `placement` | `Literal['left', 'right']` | `'left'` |

##### `OctaveShiftEvent(CamelModel)` (`L255`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `str` | `-` |
| `shiftType` | `Literal['8va', '8vb']` | `'8va'` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateOctaveTimes` | internal | `L262` | `2` | `() -> 'OctaveShiftEvent'` | - |

##### `QuantizedSlot(CamelModel)` (`L268`)

| Field | Type | Default |
|---|---|---|
| `instrumentId` | `str` | `-` |
| `voice` | `int` | `Field(default=1, ge=1, le=4)` |
| `midiPitch` | `int` | `Field(ge=21, le=108)` |
| `startDiv` | `int` | `Field(ge=0)` |
| `endDiv` | `int` | `Field(gt=0)` |
| `gridName` | `Literal['1/16', '1/12', '1/24', '1/32']` | `'1/16'` |
| `dynamic` | `str` | `'mf'` |
| `articulation` | `Literal['none', 'staccato', 'legato', 'accent', 'tenuto', 'appoggiatura']` | `'none'` |
| `velocity` | `int` | `Field(default=80, ge=1, le=127)` |
| `isAdvisoryRedNote` | `bool` | `False` |

##### `CandidateNoteGraph(CamelModel)` (`L281`)

| Field | Type | Default |
|---|---|---|
| `presetName` | `str` | `-` |
| `durationSec` | `float` | `-` |
| `tempoBpm` | `float` | `-` |
| `timeSigNum` | `int` | `4` |
| `timeSigDen` | `int` | `4` |
| `keyFifths` | `int` | `0` |
| `keyMode` | `Literal['major', 'minor']` | `'major'` |
| `notes` | `list[NoteEvent]` | `Field(default_factory=list)` |
| `nmfReconstructionError` | `float` | `0.0` |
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
| `hallProfile` | `dict[str, float \| str \| int] \| None` | `None` |
| `beatTemposBpm` | `list[float]` | `Field(default_factory=list)` |
| `beatPlaybackDynamics` | `list[str]` | `Field(default_factory=list)` |
| `sphereProfile` | `dict[str, Any] \| None` | `None` |
| `populisPreferredGrids` | `dict[int, str]` | `Field(default_factory=dict)` |
| `populisMotifAnchors` | `dict[int, int]` | `Field(default_factory=dict)` |
| `barLocalKeys` | `dict[int, tuple[int, str]]` | `Field(default_factory=dict)` |
| `globalControllerReport` | `dict[str, Any] \| None` | `None` |
| `featureRoutingPlan` | `dict[str, Any] \| None` | `None` |

##### `ResidualBar(CamelModel)` (`L318`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `-` |
| `startSec` | `float` | `-` |
| `endSec` | `float` | `-` |
| `cqtResidual` | `float` | `-` |
| `confidence` | `float` | `-` |
| `flagged` | `bool` | `False` |

##### `RopeSlice(CamelModel)` (`L327`)

| Field | Type | Default |
|---|---|---|
| `sliceIndex` | `int` | `-` |
| `startMeasure` | `int` | `Field(ge=1)` |
| `endMeasure` | `int` | `Field(ge=1)` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `tuttiDensity` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `depthLevel` | `Literal[1, 2, 3]` | `1` |
| `activeFamilies` | `list[str]` | `Field(default_factory=list)` |
| `cqtResidual` | `float` | `Field(default=1.0, ge=0.0)` |
| `dirty` | `bool` | `True` |
| `iterations` | `int` | `0` |
| `notes` | `list[NoteEvent]` | `Field(default_factory=list)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `durationSec` | **public** | `L342` | `1` | `() -> float` | - |

##### `MixerSolution(CamelModel)` (`L346`)

| Field | Type | Default |
|---|---|---|
| `instrumentGains` | `dict[str, float]` | `Field(default_factory=dict)` |
| `instrumentDynamics` | `dict[str, str]` | `Field(default_factory=dict)` |
| `predictedErrorBefore` | `float` | `0.0` |
| `predictedErrorAfter` | `float` | `0.0` |
| `mixerBypassed` | `bool` | `True` |
| `reason` | `str` | `''` |

##### `RecoveryResult(CamelModel)` (`L355`)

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
| `noteCount` | `int` | `-` |
| `notesPerInstrument` | `dict[str, int]` | `Field(default_factory=dict)` |
| `nmfReconstructionError` | `float` | `0.0` |
| `meanSliceResidual` | `float \| None` | `None` |
| `stage2Iterations` | `int` | `0` |
| `youtubeCodec` | `str` | `'youtube_opus128'` |
| `frontendMode` | `str` | `''` |
| `hairpinCount` | `int` | `0` |
| `tempoCurveCount` | `int` | `0` |
| `familyPromotions` | `int` | `0` |
| `byokProvider` | `str \| None` | `None` |
| `refinerPatchesApplied` | `int` | `0` |
| `dnaDominantStyle` | `str \| None` | `None` |
| `dnaIsHybrid` | `bool` | `False` |
| `dnaHex` | `str \| None` | `None` |
| `dnaComposerAffinity` | `dict[str, float]` | `Field(default_factory=dict)` |
| `dnaChromaticTolerance` | `float \| None` | `None` |
| `dnaProtectedBars` | `list[int]` | `Field(default_factory=list)` |
| `dnaOvercorrectionsBlocked` | `int` | `0` |
| `dnaNormBefore` | `float \| None` | `None` |
| `dnaNormAfter` | `float \| None` | `None` |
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
| `elapsedSec` | `float` | `0.0` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_camelToSnakeAlias` | internal | `L19` | `2` | `(fieldName) -> str` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [04. Configuration & Presets](04-Configuration-And-Presets.md) | Next: [06. FFmpeg Audio Ingress & Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md)
