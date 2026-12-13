# 05. Schema & CamelModel IR

> Typed Intermediate Representation (IR) contracts and dual camelCase/snake_case wire compatibility via `CamelModel`.

## `CamelModel` and `FrozenCamelModel`

Following the codebase migration to Transkun-style `PascalCase`/`camelCase`, every Pydantic model in `engine/` inherits from `CamelModel` (or immutable `FrozenCamelModel` for hashable raw neural notes `RawPianoNote`, `PedalSpan`, `RawMT3Note`) defined in `engine/Schema.py`.

### Wire Compatibility Contract

`CamelModel` configures Pydantic v2 with:
- `alias_generator = _camelToSnakeAlias` (with explicit exact mapping for 6 digit-boundary keys such as `raw20msEnvCorr -> raw_20ms_env_corr`, `topKMatches -> top_k_matches`, `familyOnehot5 -> family_onehot_5`).
- `populate_by_name = True` so constructors and `model_validate(...)` accept **both** `camelCase` (`NoteEvent(midiPitch=72, ...)`) and legacy `snake_case` (`NoteEvent.model_validate({"midi_pitch": 72, ...})`).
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

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/Schema.py` | `engine.Schema` | 388 | 4 | 23 | 1 |

### `engine/Schema.py`
#### Classes & Data Contracts

- **`CamelModel(BaseModel)`**: Transkun-style camelCase Pydantic base preserving snake_case JSON wire compatibility.
  - Methods: `model_dump()`, `model_dump_json()`
- **`FrozenCamelModel(CamelModel)`**: Immutable hashable CamelModel accepting both camelCase and legacy snake_case JSON kwargs.
- **`InstrumentSpec(CamelModel)`**
  - Fields: `id`, `name`, `abbreviation`, `family`, `musicxmlSound`, `midiProgram`, `clefSign`, `clefLine`, `midiMin`, `midiMax`, `transposeSemitones`
- **`InstrumentationPreset(CamelModel)`**
  - Fields: `name`, `description`, `instruments`
  - Methods: `byId(instrumentId)`
- **`AudioMetadata(CamelModel)`**
  - Fields: `sourcePath`, `durationSec`, `sampleRate`, `channels`, `codec`, `bitRate`
- **`BeatWindow(CamelModel)`**
  - Fields: `windowIndex`, `startBeat`, `endBeat`, `startSec`, `endSec`, `label`
- **`SegmentStructure(CamelModel)`**
  - Fields: `segmentIndex`, `startSec`, `endSec`, `tempoBpm`, `timeSigNum`, `timeSigDen`, `keyTonic`, `keyMode`, `keyFifths`, `keyConfidence`, `beatTimesSec`, `windows`
  - Methods: `durationSec()`
- **`StructureMap(CamelModel)`**
  - Fields: `sourcePath`, `durationSec`, `sampleRate`, `globalTempoBpm`, `globalTimeSigNum`, `globalTimeSigDen`, `globalKeyTonic`, `globalKeyMode`, `globalKeyFifths`, `beatTimesSec`, `downbeatBeatIndices`, `tempoChanges`, `leadInSec`, `segments`
- **`DeTailRecord(CamelModel)`**
  - Fields: `instrumentId`, `midiPitch`, `dynamic`, `sampleRate`, `nCqtBins`, `spectralCentroidHz`, `attackRms`, `sustainRms`, `sustainCqtNorm`, `tailDecaySec`, `harmonicRatios`
- **`NoteEvent(CamelModel)`**
  - Fields: `instrumentId`, `midiPitch`, `onsetSec`, `offsetSec`, `velocity`, `rawVelocity`, `rawDurationSec`, `confidence`, `voice`, `dynamic`, `articulation`, `source`
  - Methods: `durationSec()`
- **`HairpinEvent(CamelModel)`**
  - Fields: `instrumentId`, `wedgeType`, `startSec`, `endSec`, `startDynamic`, `endDynamic`, `hidden`, `source`
- **`TempoCurveEvent(CamelModel)`**
  - Fields: `label`, `startSec`, `endSec`, `startBpm`, `endBpm`
- **`TempoChangeEvent(CamelModel)`**
  - Fields: `measureNumber`, `timeSec`, `tempoBpm`, `label`
- **`ExpressionEvent(CamelModel)`**
  - Fields: `instrumentId`, `measureNumber`, `text`
- **`PedalEvent(CamelModel)`**
  - Fields: `ccNumber`, `pedalType`, `startSec`, `endSec`, `confidence`, `source`
- **`FormMarkerEvent(CamelModel)`**
  - Fields: `measureNumber`, `markerType`, `label`, `placement`
- **`OctaveShiftEvent(CamelModel)`**
  - Fields: `instrumentId`, `shiftType`, `startSec`, `endSec`
- **`QuantizedSlot(CamelModel)`**
  - Fields: `instrumentId`, `voice`, `midiPitch`, `startDiv`, `endDiv`, `gridName`, `dynamic`, `articulation`, `velocity`
- **`CandidateNoteGraph(CamelModel)`**
  - Fields: `presetName`, `durationSec`, `tempoBpm`, `timeSigNum`, `timeSigDen`, `keyFifths`, `keyMode`, `notes`, `nmfReconstructionError`, `notesPerInstrument`, `instrumentGains`, `mixerBypassed`, `residualBars`, `hairpins`, `tempoCurves`, `tempoChanges`, `beatTimesSec`, `downbeatBeatIndices` *(+15 more)*
- **`ResidualBar(CamelModel)`**
  - Fields: `measureNumber`, `startSec`, `endSec`, `cqtResidual`, `confidence`, `flagged`
- **`RopeSlice(CamelModel)`**
  - Fields: `sliceIndex`, `startMeasure`, `endMeasure`, `startSec`, `endSec`, `tuttiDensity`, `depthLevel`, `activeFamilies`, `cqtResidual`, `dirty`, `iterations`, `notes`
  - Methods: `durationSec()`
- **`MixerSolution(CamelModel)`**
  - Fields: `instrumentGains`, `instrumentDynamics`, `predictedErrorBefore`, `predictedErrorAfter`, `mixerBypassed`, `reason`
- **`RecoveryResult(CamelModel)`**
  - Fields: `inputAudio`, `musicxmlPath`, `msczPath`, `heatmapJsonPath`, `heatmapHtmlPath`, `structure`, `noteCount`, `notesPerInstrument`, `nmfReconstructionError`, `meanSliceResidual`, `stage2Iterations`, `youtubeCodec`, `frontendMode`, `hairpinCount`, `tempoCurveCount`, `familyPromotions`, `byokProvider`, `refinerPatchesApplied` *(+24 more)*

---**Navigation:** [Wiki Home](Home.md) | Prev: [04. Configuration & Presets](04-Configuration-And-Presets.md) | Next: [06. FFmpeg Audio Ingress & Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md)
