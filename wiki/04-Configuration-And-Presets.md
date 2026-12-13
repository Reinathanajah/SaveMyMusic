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

## Mathematical Formulations & Frequency Grid Geometry

`CQTConfig` anchors the **canonical logarithmic frequency lattice** shared by `CQTNMF.py`, `DeTailStore.py`, `HotSpectralDB.py`, and `ResidualEvaluator.py`. For bin index `k` in `[0, nBins - 1]` (`nBins = 252`, `binsPerOctave = 36`, `fminMidi = 24`):

$$
f_k = f_{\min} \cdot 2^{k / B}, \qquad f_{\min} = 440 \cdot 2^{(24 - 69)/12} \approx 32.703\,\text{Hz}, \qquad B = 36
$$

- **Time-Resolution Hop**: With `sampleRate = 44100` and `hopLength = 512`, each **spectral frame step** `dtFrame` equals:

$$
\Delta t_{\text{frame}} = \frac{\texttt{hopLength}}{\texttt{sampleRate}} = \frac{512}{44100} \approx 11.610\,\text{ms}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Core & Contracts**
- **Owned Tree Nodes**: `1` module(s) (`Config.py`)
- **Graphify Community Membership**: `Community 7`, `Community 8`, `Community 9`, `Community 18`, `Community 22`, `Community 26`, `Community 34`, `Community 45`, `Community 49`, `Community 56`, `Community 59`, `Community 65`
- **Live AST Footprint**: `19` Graphify symbol nodes, `747` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (20)"]
    UP_engine_ropetree_RopeCoordinator_py["RopeCoordinator.py (16)"]
    UP_engine_Pipeline_py["Pipeline.py (15)"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (15)"]
    UP_engine_spectral_CQTNMF_py["CQTNMF.py (15)"]
    UP_engine_calibration_OracleTemplates_py["OracleTemplates.py (14)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_Config_py["Config.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (15)"]
  end
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_Config_py
  UP_engine_ropetree_RopeCoordinator_py --> OW_engine_Config_py
  UP_engine_Pipeline_py --> OW_engine_Config_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_Config_py
  UP_engine_spectral_CQTNMF_py --> OW_engine_Config_py
  UP_engine_calibration_OracleTemplates_py --> OW_engine_Config_py
  OW_engine_Config_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusOuterLoop.py` | `20` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/ropetree/RopeCoordinator.py` | `16` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/Pipeline.py` | `15` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ropetree/HybridRefiner.py` | `15` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/spectral/CQTNMF.py` | `15` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/calibration/OracleTemplates.py` | `14` | [10-Oracle-Templates-And-Shifted-CQT](10-Oracle-Templates-And-Shifted-CQT.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `14` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/calibration/MuseScoreOracle.py` | `13` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/CLI.py` | `9` | [03-CLI-Reference](03-CLI-Reference.md) |
| `engine/PipelineFrontend.py` | `8` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRefinement.py` | `8` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/Benchmark.py` | `8` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/ingress/CodecProfile.py` | `8` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/synthesis/BusInnerSolver.py` | `8` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/ResidualEvaluator.py` | `8` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/conductor/ConductorPass.py` | `7` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/dna/CorpusBuilder.py` | `7` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/LaplaceShard.py` | `7` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/spectral/DualBandInterpolator.py` | `7` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/GaussNewtonSolver.py` | `7` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |
| `engine/synthesis/ArticulationFSM.py` | `7` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/synthesis/BusFeatureExtract.py` | `7` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/PipelineRMSExport.py` | `6` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ingress/FFmpegLoader.py` | `6` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/refiner/LLMClient.py` | `6` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `15` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_unit1g_full_fase1_winter_wind.py` | `23` |
| `tests/test_real_world_blind_benchmarks.py` | `17` |
| `tests/test_dna_part_d.py` | `14` |
| `tests/test_sprint8_tuning_detail_codec.py` | `14` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `13` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `13` |
| `tests/test_internal_dry_grid_subtraction_dual.py` | `12` |
| `tests/test_wp1_stateless_dual_sphere.py` | `12` |
| `tests/test_wp3_dual_clock_bus.py` | `12` |
| `tests/test_gate4_piano_e2e.py` | `11` |
| `tests/test_gate5_neural_orchestra.py` | `11` |
| `tests/test_conductor_rtree.py` | `10` |
| `tests/test_dna_part_e_benchmark.py` | `10` |
| `tests/test_rope_tree.py` | `10` |
| `tests/test_sprint6_zero_loss_quantizer.py` | `10` |
| `tests/test_transition_step3_sphere_and_musescore_adapter.py` | `10` |
| `tests/test_transition_step5_dual_winter_wind_full.py` | `10` |
| `tests/test_unit1a_ingress_hall_tuning_codec.py` | `10` |
| `tests/conftest.py` | `9` |
| `tests/test_all_features_and_byok_isolated.py` | `9` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `9` |
| `tests/test_dynamic_mixer_solver.py` | `8` |
| `tests/test_refiner.py` | `8` |
| `tests/test_unit1b_musesounds_cal_and_prior.py` | `8` |
| `tests/test_gate3_quantizer_engraving.py` | `7` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/Config.py` | `engine.Config` | `250` | `8` | `C65` | `747` | `6` | `11` | `4` / `1` |

### `engine/Config.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `PROJECT_ROOT` | `L14` | `Path(__file__).resolve().parent.parent` |
| `DATA_DIR` | `L15` | `PROJECT_ROOT / 'data'` |
| `PRESETS_DIR` | `L16` | `DATA_DIR / 'instrumentation_presets'` |
| `REFERENCE_SCORES_DIR` | `L17` | `DATA_DIR / 'reference_scores'` |
| `DEFAULT_CALIBRATION_DB` | `L18` | `DATA_DIR / 'calibration.sqlite'` |
| `DEFAULT_DNA_UNIVERSE_DB` | `L19` | `DATA_DIR / 'dna_universe.smmdna'` |

#### Classes & Complete Data Contracts

##### `CQTConfig(CamelModel)` (`L115`)

| Field | Type | Default |
|---|---|---|
| `sampleRate` | `int` | `44100` |
| `hopLength` | `int` | `512` |
| `fminMidi` | `int` | `24` |
| `binsPerOctave` | `int` | `36` |
| `nOctaves` | `int` | `7` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `nBins` | **public** | `L123` | `1` | `() -> int` | - |
| `frameDurationSec` | **public** | `L127` | `1` | `() -> float` | - |

##### `StructureConfig(CamelModel)` (`L131`)

| Field | Type | Default |
|---|---|---|
| `silenceMinDurationSec` | `float` | `1.5` |
| `silenceThresholdDbfs` | `float` | `-50.0` |
| `minSegmentDurationSec` | `float` | `1.0` |
| `defaultBpm` | `float` | `100.0` |
| `bpmMin` | `float` | `48.0` |
| `bpmMax` | `float` | `180.0` |
| `windowOverlapHopBeats` | `int` | `1` |

##### `CalibrationConfig(CamelModel)` (`L141`)

| Field | Type | Default |
|---|---|---|
| `probeBpm` | `float` | `60.0` |
| `noteDurationBeats` | `int` | `2` |
| `tailRestBeats` | `int` | `2` |
| `pitchStepSemitones` | `int` | `1` |
| `probeDynamic` | `Literal['pp', 'p', 'mp', 'mf', 'f', 'ff']` | `'mf'` |
| `youtubeCodec` | `Literal['none', 'youtube_opus128', 'youtube_aac128', 'social_lossy_mix']` | `'youtube_opus128'` |
| `calibrationDbPath` | `Path` | `DEFAULT_CALIBRATION_DB` |

##### `NMFConfig(CamelModel)` (`L151`)

| Field | Type | Default |
|---|---|---|
| `nIter` | `int` | `80` |
| `sparsityL1` | `float` | `0.05` |
| `noiseBasisCols` | `int` | `2` |
| `activationRelThreshold` | `float` | `0.28` |
| `activationAbsFloor` | `float` | `0.015` |
| `instrumentActivityRatio` | `float` | `0.09` |
| `minNoteDurationSec` | `float` | `0.1` |
| `mergeGapSec` | `float` | `0.08` |
| `maxPolyphonyPerInstrument` | `int` | `2` |
| `enableLowRegisterAnchor` | `bool` | `True` |
| `enableTopDownPeeling` | `bool` | `True` |
| `seedMidiBoost` | `float` | `2.0` |

##### `RopeTreeConfig(CamelModel)` (`L166`)

| Field | Type | Default |
|---|---|---|
| `barsPerSlice` | `int` | `2` |
| `soloDensityThreshold` | `float` | `0.25` |
| `tuttiDensityThreshold` | `float` | `0.55` |
| `residualDirtyThreshold` | `float` | `0.3` |
| `maxLoopIterations` | `int` | `3` |
| `minResidualImprovement` | `float` | `0.015` |
| `beamWidth` | `int` | `4` |
| `priorWeight` | `float` | `0.15` |

##### `SynthesisConfig(CamelModel)` (`L177`)

| Field | Type | Default |
|---|---|---|
| `dynamicLevels` | `tuple[str, ...]` | `('pp', 'p', 'mp', 'mf', 'f', 'ff')` |
| `mixerRidgeLambda` | `float` | `0.08` |
| `mixerGainMin` | `float` | `0.25` |
| `mixerGainMax` | `float` | `2.5` |
| `mixerBypassTolerance` | `float` | `0.12` |
| `staccatoRatioMax` | `float` | `0.5` |
| `legatoRatioMin` | `float` | `0.88` |
| `legatoRatioMax` | `float` | `1.18` |
| `tenutoRatioMin` | `float` | `0.72` |
| `appoggiaturaMaxSec` | `float` | `0.08` |
| `accentVelocityMin` | `int` | `105` |
| `renderDirtySlices` | `bool` | `True` |

##### `ConductorConfig(CamelModel)` (`L192`)

| Field | Type | Default |
|---|---|---|
| `timeCircleBeats` | `float` | `4.0` |
| `familyPromotionMinRatio` | `float` | `0.6` |
| `hairpinMinNotes` | `int` | `3` |
| `hairpinMinStepDelta` | `int` | `2` |
| `tempoCurveMinSlope` | `float` | `0.14` |
| `dpGridSwitchPenalty` | `float` | `0.025` |
| `dpComplexityPenalty` | `float` | `0.012` |
| `enableConductorPass` | `bool` | `True` |
| `enableDpQuantizer` | `bool` | `True` |

##### `RefinerConfig(CamelModel)` (`L204`)

| Field | Type | Default |
|---|---|---|
| `enabled` | `bool` | `False` |
| `provider` | `Literal['auto', 'deepseek', 'openai', 'gemini', 'anthropic', 'generic', 'none']` | `'auto'` |
| `model` | `str \| None` | `None` |
| `baseUrl` | `str \| None` | `None` |
| `timeoutSec` | `float` | `120.0` |
| `maxFlaggedBars` | `int` | `8` |
| `temperature` | `float` | `0.15` |

##### `DNAUniverseConfig(CamelModel)` (`L214`)

| Field | Type | Default |
|---|---|---|
| `universeDbPath` | `Path` | `DEFAULT_DNA_UNIVERSE_DB` |
| `codecProfile` | `Literal['none', 'youtube_opus128', 'youtube_aac128', 'social_lossy_mix']` | `'youtube_opus128'` |
| `piecesPerStyle` | `int` | `4` |
| `barsPerPiece` | `int` | `16` |
| `autoFetchExternal` | `bool` | `True` |
| `downloadLiveAudio` | `bool` | `True` |
| `enableDnaBridge` | `bool` | `True` |
| `vebCandidateRadius` | `int` | `24` |
| `topKMatches` | `int` | `8` |

##### `ExportConfig(CamelModel)` (`L226`)

| Field | Type | Default |
|---|---|---|
| `divisionsPerQuarter` | `int` | `24` |
| `gridSubdivision` | `int` | `4` |
| `minQuantizedBeats` | `float` | `0.25` |
| `applyMusescoreMixerAdapter` | `bool` | `False` |
| `acousticStageBaseline` | `Literal['berlin_philharmonie', 'live_matched']` | `'berlin_philharmonie'` |
| `externalVst3PluginPath` | `Path \| None` | `None` |

##### `EngineConfig(CamelModel)` (`L235`)

| Field | Type | Default |
|---|---|---|
| `preset` | `str` | `'chamber_strings'` |
| `cqt` | `CQTConfig` | `Field(default_factory=CQTConfig)` |
| `structure` | `StructureConfig` | `Field(default_factory=StructureConfig)` |
| `calibration` | `CalibrationConfig` | `Field(default_factory=CalibrationConfig)` |
| `nmf` | `NMFConfig` | `Field(default_factory=NMFConfig)` |
| `ropetree` | `RopeTreeConfig` | `Field(default_factory=RopeTreeConfig)` |
| `synthesis` | `SynthesisConfig` | `Field(default_factory=SynthesisConfig)` |
| `conductor` | `ConductorConfig` | `Field(default_factory=ConductorConfig)` |
| `refiner` | `RefinerConfig` | `Field(default_factory=RefinerConfig)` |
| `dna` | `DNAUniverseConfig` | `Field(default_factory=DNAUniverseConfig)` |
| `export` | `ExportConfig` | `Field(default_factory=lambda: ExportConfig(divisionsPerQuarter=24, gridSubdiv...` |
| `musescorePath` | `Path \| None` | `None` |
| `ffmpegPath` | `Path \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_loadDotenv` | internal | `L22` | `6` | `(envPath) -> dict[str, str]` | - |
| `resolveMusescorePath` | **public** | `L35` | `6` | `(explicit) -> Path` | - |
| `resolveFfmpegPath` | **public** | `L65` | `8` | `(explicit) -> Path` | - |
| `resolveFfprobePath` | **public** | `L88` | `6` | `(ffmpegPath) -> Path \| None` | - |
| `loadPreset` | **public** | `L99` | `4` | `(presetNameOrPath) -> InstrumentationPreset` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [03. CLI Reference](03-CLI-Reference.md) | Next: [05. Schema & CamelModel IR](05-Schema-And-CamelModel-IR.md)
