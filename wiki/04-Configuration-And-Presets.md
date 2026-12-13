# 04. Configuration & Instrumentation Presets

> Typed Pydantic configuration hierarchy in `engine/Config.py` and instrumentation presets in `data/instrumentation_presets/`.

## Configuration Hierarchy

`EngineConfig` composes nine specialized `CamelModel` sub-configurations so every subsystem exposes explicit, validated numeric thresholds with zero hidden globals:

```mermaid
flowchart LR
  EC["EngineConfig"] --> CQT["CQTConfig (44.1kHz, 36 bpo, 7 oct)"]
  EC --> STR["StructureConfig (silence, BPM bounds)"]
  EC --> CAL["CalibrationConfig (probe BPM, dynamic, codec)"]
  EC --> NMF["NMFConfig (L1 sparsity, polyphony, floors)"]
  EC --> ROP["RopeTreeConfig (slice bars, density gates, beam)"]
  EC --> SYN["SynthesisConfig (dynamics, LSQ ridge, FSM ratios)"]
  EC --> CND["ConductorConfig (R-Tree radius, DP grid penalties)"]
  EC --> REF["RefinerConfig (BYOK provider, timeout, flagged bars)"]
  EC --> DNA["DNAUniverseConfig (.smmdna path, vEB radius, topK)"]
  EC --> EXP["ExportConfig (24 divs/quarter, acoustic baseline)"]
```

## Tool Path Discovery

- `resolveMusescorePath`: Checks explicit CLI override, `MUSESCORE4_PATH` env var, local `.env`, `PATH`, and standard Windows/macOS/Linux installation directories.
- `resolveFfmpegPath` & `resolveFfprobePath`: Resolves `ffmpeg` and sibling `ffprobe` executables identically.
- `_loadDotenv`: Lightweight zero-dependency `.env` parser used strictly for local executable paths and optional BYOK keys (never committed to Git).

## Built-In Instrumentation Presets

Located under `data/instrumentation_presets/`:

| Preset File | Instruments | MIDI Pitch Span | Primary Frontend |
|---|---|---|---|
| `solo_piano.json` | `piano_rh` (G2), `piano_lh` (F4) | 21..108 (full 88-key) | Transkun V2 Semi-CRF + Beam-Viterbi Hand Splitter |
| `chamber_strings.json` | `violin`, `viola`, `cello`, `contrabass` | 28..93 | Calibrated CQT-NMF / YourMT3+ MoE |
| `full_orchestra.json` | Strings, Woodwinds, Brass, Timpani/Percussion | 24..103 | YourMT3+ MoE + Calibrated CQT-NMF + RopeTree |

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/Config.py` | `engine.Config` | 250 | 8 | 11 | 5 |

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

---**Navigation:** [Wiki Home](Home.md) | Prev: [03. CLI Reference](03-CLI-Reference.md) | Next: [05. Schema & CamelModel IR](05-Schema-And-CamelModel-IR.md)
