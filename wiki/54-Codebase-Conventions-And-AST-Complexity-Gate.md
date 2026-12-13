# 54. Codebase Naming Conventions & AST Complexity Gate

> Transkun-aligned PascalCase/camelCase architecture, strict McCabe CC <= 15 & LOC <= 550 structural gates, and zero circular imports.

## Transkun-Aligned Naming Standard

To prepare for tight head-to-head integration with **Transkun V2** (whose modules and APIs follow `PascalCase.py` / `camelCase`), the entire SaveMyMusic codebase (`engine/` and `tests/`) enforces a uniform naming specification:

| Element | Convention | Examples |
|---|---|---|
| Package directories | `lowercase` | `engine/spectral/`, `engine/conductor/`, `engine/synthesis/` |
| Module filenames | `PascalCase.py` (except `__init__.py`, `tests/test_*.py`) | `CQTNMF.py`, `GlobalController.py`, `DualClockBus.py`, `MusicXMLWriter.py` |
| Classes | `PascalCase` | `CandidateNoteGraph`, `SparseVEBTree`, `CamelModel`, `DeTailStore` |
| Functions, methods, params, fields, locals | `camelCase` (`_camelCase` private) | `runRecoveryStage2`, `decodeActivationsToNotes`, `midiPitch`, `onsetSec` |
| Constants | `UPPER_SNAKE_CASE` | `PROJECT_ROOT`, `MUSESCORE_FERMATA_STRETCH`, `BLACKBOX_SCHEMA_VERSION` |
| CLI flags / MusicXML tags / SQLite columns / JSON wire aliases | Preserved external standards | `--youtube-codec`, `<time-modification>`, `calibration_templates`, `CamelModel` aliases |

## Automated Structural Quality Gates

Every commit to `main` must pass four automated static checks across all **100 modules** in `engine/`:

1. **File Length Gate**: Every `.py` file strictly `<= 550 LOC` (verified maximum: `549 LOC`, total `29,778 LOC`).
2. **McCabe Cyclomatic Complexity Gate**: Every function and method strictly `<= 15` (verified maximum: `15`, `0` violations).
3. **Standalone Import Gate**: Every single one of the `100` modules in `engine/` imports cleanly standalone in a fresh Python subprocess (`checked=100, failed=0`, zero circular imports).
4. **Naming Compliance Gate**: AST verification confirming `0` bad module names, `0` non-PascalCase classes, `0` snake_case functions/methods, and `0` snake_case model fields.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/CLI.py` | `engine.CLI` | 298 | 12 | 0 | 2 |
| `engine/Config.py` | `engine.Config` | 250 | 8 | 11 | 5 |
| `engine/Schema.py` | `engine.Schema` | 388 | 4 | 23 | 1 |

### `engine/CLI.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `main` | `(argv)` -> `int` | 12 | Internal pipeline helper. |

### `engine/Config.py`
**Constants:** `PROJECT_ROOT`, `DATA_DIR`, `PRESETS_DIR`, `REFERENCE_SCORES_DIR`, `DEFAULT_CALIBRATION_DB`, `DEFAULT_DNA_UNIVERSE_DB`

#### Classes & Data Contracts

- **`CQTConfig(CamelModel)`**
  - Fields: `sampleRate`, `hopLength`, `fminMidi`, `binsPerOctave`, `nOctaves`
  - Methods: `nBins()`, `frameDurationSec()`
- **`StructureConfig(CamelModel)`**
  - Fields: `silenceMinDurationSec`, `silenceThresholdDbfs`, `minSegmentDurationSec`, `defaultBpm`, `bpmMin`, `bpmMax`, `windowOverlapHopBeats`
- **`CalibrationConfig(CamelModel)`**
  - Fields: `probeBpm`, `noteDurationBeats`, `tailRestBeats`, `pitchStepSemitones`, `probeDynamic`, `youtubeCodec`, `calibrationDbPath`
- **`NMFConfig(CamelModel)`**
  - Fields: `nIter`, `sparsityL1`, `noiseBasisCols`, `activationRelThreshold`, `activationAbsFloor`, `instrumentActivityRatio`, `minNoteDurationSec`, `mergeGapSec`, `maxPolyphonyPerInstrument`, `enableLowRegisterAnchor`, `enableTopDownPeeling`, `seedMidiBoost`
- **`RopeTreeConfig(CamelModel)`**
  - Fields: `barsPerSlice`, `soloDensityThreshold`, `tuttiDensityThreshold`, `residualDirtyThreshold`, `maxLoopIterations`, `minResidualImprovement`, `beamWidth`, `priorWeight`
- **`SynthesisConfig(CamelModel)`**
  - Fields: `dynamicLevels`, `mixerRidgeLambda`, `mixerGainMin`, `mixerGainMax`, `mixerBypassTolerance`, `staccatoRatioMax`, `legatoRatioMin`, `legatoRatioMax`, `tenutoRatioMin`, `appoggiaturaMaxSec`, `accentVelocityMin`, `renderDirtySlices`
- **`ConductorConfig(CamelModel)`**
  - Fields: `timeCircleBeats`, `familyPromotionMinRatio`, `hairpinMinNotes`, `hairpinMinStepDelta`, `tempoCurveMinSlope`, `dpGridSwitchPenalty`, `dpComplexityPenalty`, `enableConductorPass`, `enableDpQuantizer`
- **`RefinerConfig(CamelModel)`**
  - Fields: `enabled`, `provider`, `model`, `baseUrl`, `timeoutSec`, `maxFlaggedBars`, `temperature`
- **`DNAUniverseConfig(CamelModel)`**
  - Fields: `universeDbPath`, `codecProfile`, `piecesPerStyle`, `barsPerPiece`, `autoFetchExternal`, `downloadLiveAudio`, `enableDnaBridge`, `vebCandidateRadius`, `topKMatches`
- **`ExportConfig(CamelModel)`**
  - Fields: `divisionsPerQuarter`, `gridSubdivision`, `minQuantizedBeats`, `applyMusescoreMixerAdapter`, `acousticStageBaseline`, `externalVst3PluginPath`
- **`EngineConfig(CamelModel)`**
  - Fields: `preset`, `cqt`, `structure`, `calibration`, `nmf`, `ropetree`, `synthesis`, `conductor`, `refiner`, `dna`, `export`, `musescorePath`, `ffmpegPath`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `resolveMusescorePath` | `(explicit)` -> `Path` | 6 | Internal pipeline helper. |
| `resolveFfmpegPath` | `(explicit)` -> `Path` | 8 | Internal pipeline helper. |
| `resolveFfprobePath` | `(ffmpegPath)` -> `Path | None` | 6 | Internal pipeline helper. |
| `loadPreset` | `(presetNameOrPath)` -> `InstrumentationPreset` | 4 | Internal pipeline helper. |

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

---**Navigation:** [Wiki Home](Home.md) | Prev: [53. Virtual Acoustic Layer & MS4 Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) | Next: [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md)
