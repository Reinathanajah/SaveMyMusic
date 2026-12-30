# 04. Configuration & Instrumentation Presets

> Typed Pydantic configuration hierarchy in `engine/Config.py` (`264`-bin `A0..C8` CQT lattice) and instrumentation presets in `data/instrumentation_presets/`.

## Configuration Hierarchy

`EngineConfig` composes specialized `CamelModel` sub-configurations so every subsystem exposes explicit, validated numeric thresholds with zero hidden globals:

```mermaid
flowchart LR
  EC["EngineConfig"] --> CQT["CQTConfig (44.1kHz, 36 bpo, 264 bins A0..C8)"]
  EC --> STR["StructureConfig (silence, BPM bounds)"]
  EC --> CAL["CalibrationConfig (probe BPM, dynamic, codec)"]
  EC --> NMF["NMFConfig (L1 sparsity, polyphony, floors)"]
  EC --> ROP["RopeTreeConfig (slice bars, density gates, beam)"]
  EC --> SYN["SynthesisConfig (dynamics, LSQ ridge, FSM ratios)"]
  EC --> CND["ConductorConfig (R-Tree radius, DP grid penalties)"]
  EC --> DNA["DNAUniverseConfig (.smmdna path, CSR-IVF topK)"]
  EC --> EXP["ExportConfig (24 divs/quarter, acoustic layer, Urtext flag)"]
```

## Tool Path Discovery

- `resolveMusescorePath`: Checks explicit CLI override, `MUSESCORE4_PATH` env var, local `.env`, `PATH`, and standard Windows/macOS/Linux installation directories.
- `resolveFfmpegPath` & `resolveFfprobePath`: Resolves `ffmpeg` and sibling `ffprobe` executables identically.
- `_loadDotenv`: Lightweight zero-dependency `.env` parser used strictly for local executable paths (never committed to Git).

## Built-In Instrumentation Presets

Located under `data/instrumentation_presets/`:

| Preset File | Instruments | MIDI Pitch Span | Primary Frontend |
|---|---|---|---|
| `solo_piano.json` | `piano_rh` (G2), `piano_lh` (F4) | `21..108` (full 88-key `A0..C8`) | Transkun V2 Semi-CRF + `PianoHandPrior v2.1` Viterbi DP |
| `chamber_strings.json` | `violin`, `viola`, `cello`, `contrabass` | `28..93` | YourMT3+ MoE (`b80_ps2`) / Calibrated 264-bin CQT-NMF |
| `full_orchestra.json` | Strings, Woodwinds, Brass, Timpani/Percussion | `24..103` | YourMT3+ MoE (`b80_ps2`) + Calibrated CQT-NMF + RopeTree |

## Mathematical Formulations & Full 88-Key Frequency Grid Geometry

`CQTConfig` anchors the **canonical logarithmic frequency lattice** shared across `CQTNMF.py`, `DeTailStore.py`, `HotSpectralDB.py`, `BusPhysics.py`, and `ResidualEvaluator.py`. For bin index `k` in `[0, nBins - 1]` (`nBins = 264`, `binsPerOctave = 36`, `fminMidi = 21` = `A0` through `C8`, `3` bins/semitone):

$$
f_k = f_{\min} \cdot 2^{k / B}, \qquad f_{\min} = 440 \cdot 2^{(21 - 69)/12} = 27.500\,\text{Hz}, \qquad B = 36, \qquad k \in \{0, \dots, 263\}
$$

- **Multi-Clock Time-Resolution Hops**: With `sampleRate = 44100`, CQT frame step `dtCqt`, `HotSpectralDB` 3-band Gabor micro-hop `dtMicro`, and `Transkun V2` frame hop `dtTk` form an exact **`1 : 2 : 4` harmonic clock hierarchy**:

$$
\Delta t_{\text{micro}} = \frac{256}{44100} \approx 5.805\,\text{ms}, \qquad \Delta t_{\text{CQT}} = \frac{512}{44100} \approx 11.610\,\text{ms}, \qquad \Delta t_{\text{Transkun}} = \frac{1024}{44100} \approx 23.220\,\text{ms}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Core & Contracts**
- **Owned Tree Nodes**: `1` module(s) (`Config.py`)
- **Graphify Community Membership**: `Community 7`, `Community 17`, `Community 19`, `Community 33`, `Community 46`, `Community 78`, `Community 81`, `Community 94`, `Community 98`, `Community 122`, `Community 131`, `Community 134`, `Community 160`, `Community 197`
- **Live AST Footprint**: `36` Graphify symbol nodes, `1982` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_CLI_py["CLI.py (28)"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (22)"]
    UP_engine_ropetree_RopeCoordinator_py["RopeCoordinator.py (20)"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (19)"]
    UP_engine_calibration_OracleTemplates_py["OracleTemplates.py (18)"]
    UP_engine_synthesis_DynamicMixerSolver_py["DynamicMixerSolver.py (16)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_Config_py["Config.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_SchemaBase_py["SchemaBase.py (11)"]
    DN_engine_Schema_py["Schema.py (3)"]
  end
  UP_engine_CLI_py --> OW_engine_Config_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_Config_py
  UP_engine_ropetree_RopeCoordinator_py --> OW_engine_Config_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_Config_py
  UP_engine_calibration_OracleTemplates_py --> OW_engine_Config_py
  UP_engine_synthesis_DynamicMixerSolver_py --> OW_engine_Config_py
  OW_engine_Config_py --> DN_engine_SchemaBase_py
  OW_engine_Config_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/CLI.py` | `28` | [03-CLI-Reference](03-CLI-Reference.md) |
| `engine/synthesis/BusOuterLoop.py` | `22` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/ropetree/RopeCoordinator.py` | `20` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/HybridRefiner.py` | `19` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/calibration/OracleTemplates.py` | `18` | [10-Oracle-Templates-And-Shifted-CQT](10-Oracle-Templates-And-Shifted-CQT.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `16` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/calibration/MuseScoreOracle.py` | `15` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/Pipeline.py` | `14` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `13` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/synthesis/BusPhysics.py` | `13` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/dna/Benchmark.py` | `11` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/CorpusBuilder.py` | `11` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/LaplaceShard.py` | `11` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/synthesis/BusInnerSolver.py` | `11` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/spectral/CQTNMF.py` | `10` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/synthesis/BusFeatureExtract.py` | `10` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusRobGate.py` | `10` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/ResidualEvaluator.py` | `10` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/PipelineRefinement.py` | `9` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/BarPacker.py` | `9` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/export/MusicXMLWriter.py` | `9` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/ingress/CodecProfile.py` | `9` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/spectral/NMFActivationDecoder.py` | `9` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/synthesis/ArticulationFSM.py` | `9` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/conductor/ConductorPass.py` | `8` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/SchemaBase.py` | `11` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Schema.py` | `3` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_config_contracts.py` | `52` |
| `tests/test_bus_discrete_refiner_unit.py` | `34` |
| `tests/test_detail_store_contracts.py` | `32` |
| `tests/test_bus_physics_unit.py` | `30` |
| `tests/test_bus_missing_note_unit.py` | `26` |
| `tests/test_cqtnmf_unit.py` | `26` |
| `tests/test_bus_feature_extract_unit.py` | `24` |
| `tests/test_pipeline_frontend_contracts.py` | `24` |
| `tests/test_bus_outer_loop_unit.py` | `23` |
| `tests/test_rope_coordinator_unit.py` | `21` |
| `tests/test_bus_inner_solver_unit.py` | `18` |
| `tests/test_bus_rob_gate_unit.py` | `18` |
| `tests/test_coupled_runner_coherence.py` | `18` |
| `tests/test_pipeline_refinement_contracts.py` | `18` |
| `tests/test_hybrid_refiner_unit.py` | `16` |
| `tests/test_dynamic_mixer_solver.py` | `15` |
| `tests/test_pipeline_contracts.py` | `15` |
| `tests/test_s01_hygiene_bugs_polar.py` | `15` |
| `tests/test_urtext_track_builder_unit.py` | `15` |
| `tests/test_conductor_rtree.py` | `14` |
| `tests/test_real_world_blind_benchmarks.py` | `14` |
| `tests/test_score_part_routing.py` | `14` |
| `tests/test_hot_spectral_db_unit.py` | `13` |
| `tests/test_slice_candidate_proposer_unit.py` | `13` |
| `tests/test_sprint8_tuning_detail_codec.py` | `13` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/Config.py` | `engine.Config` | `477` | `13` | `C131` | `1982` | `6` | `12` | `4` / `5` |

### `engine/Config.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `PROJECT_ROOT` | `L16` | `Path(__file__).resolve().parent.parent` |
| `DATA_DIR` | `L17` | `PROJECT_ROOT / 'data'` |
| `PRESETS_DIR` | `L18` | `DATA_DIR / 'instrumentation_presets'` |
| `REFERENCE_SCORES_DIR` | `L19` | `DATA_DIR / 'reference_scores'` |
| `DEFAULT_CALIBRATION_DB` | `L20` | `DATA_DIR / 'calibration.sqlite'` |
| `DEFAULT_DNA_UNIVERSE_DB` | `L21` | `DATA_DIR / 'dna_universe.smmdna'` |

#### Classes & Complete Data Contracts

##### `CQTConfig(FrozenCamelModel)` (`L209`)

| Field | Type | Default |
|---|---|---|
| `sampleRate` | `int` | `Field(default=44100, gt=0)` |
| `hopLength` | `int` | `Field(default=512, gt=0)` |
| `fminMidi` | `int` | `Field(default=21, ge=0, le=127)` |
| `fmaxMidi` | `int` | `Field(default=108, ge=0, le=127)` |
| `binsPerOctave` | `int` | `Field(default=36, ge=12)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateCqtBounds` | internal | `L217` | `4` | `() -> CQTConfig` | - |
| `nBins` | **public** | `L236` | `1` | `() -> int` | - |
| `frameDurationSec` | **public** | `L241` | `1` | `() -> float` | - |

##### `StructureConfig(CamelModel)` (`L245`)

| Field | Type | Default |
|---|---|---|
| `silenceMinDurationSec` | `float` | `Field(default=1.5, gt=0.0)` |
| `silenceThresholdDbfs` | `float` | `Field(default=-50.0, le=0.0)` |
| `minSegmentDurationSec` | `float` | `Field(default=1.0, gt=0.0)` |
| `defaultBpm` | `float` | `Field(default=100.0, gt=0.0)` |
| `bpmMin` | `float` | `Field(default=48.0, gt=0.0)` |
| `bpmMax` | `float` | `Field(default=180.0, gt=0.0)` |
| `neuralBpmMax` | `float` | `Field(default=260.0, gt=0.0)` |
| `windowOverlapHopBeats` | `int` | `Field(default=1, ge=1)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateTempoRange` | internal | `L256` | `3` | `() -> StructureConfig` | - |

##### `_OwnerRef` (`L266`) — Non-propagating weakref carrier so deepcopy/model_copy never aliases the original parent.

| Field | Type | Default |
|---|---|---|
| `__slots__` | `tuple` | `('ref',)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L271` | `1` | `(owner) -> None` | - |
| `__deepcopy__` | **public** | `L274` | `1` | `(memo) -> None` | - |

##### `CalibrationConfig(CamelModel)` (`L278`)

| Field | Type | Default |
|---|---|---|
| `probeBpm` | `float` | `Field(default=60.0, gt=0.0)` |
| `noteDurationBeats` | `int` | `Field(default=2, ge=1, le=4)` |
| `tailRestBeats` | `int` | `Field(default=2, ge=1, le=4)` |
| `pitchStepSemitones` | `int` | `Field(default=1, ge=1, le=24)` |
| `probeDynamic` | `DynamicLevel` | `'mf'` |
| `youtubeCodec` | `CodecProfileName` | `'youtube_opus128'` |
| `calibrationDbPath` | `Path` | `DEFAULT_CALIBRATION_DB` |
| `_ownerRef` | `_OwnerRef \| None` | `PrivateAttr(default=None)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__setattr__` | **public** | `L288` | `5` | `(name, value) -> None` | - |

##### `NMFConfig(CamelModel)` (`L297`)

| Field | Type | Default |
|---|---|---|
| `nIter` | `int` | `Field(default=80, ge=1)` |
| `sparsityL1` | `float` | `Field(default=0.05, ge=0.0)` |
| `noiseBasisCols` | `int` | `Field(default=2, ge=0)` |
| `activationRelThreshold` | `float` | `Field(default=0.28, gt=0.0, le=1.0)` |
| `activationAbsFloor` | `float` | `Field(default=0.015, ge=0.0)` |
| `instrumentActivityRatio` | `float` | `Field(default=0.09, ge=0.0, le=1.0)` |
| `minNoteDurationSec` | `float` | `Field(default=0.04, gt=0.0)` |
| `mergeGapSec` | `float` | `Field(default=0.08, ge=0.0)` |
| `maxPolyphonyPerInstrument` | `int` | `Field(default=2, ge=1)` |
| `enableLowRegisterAnchor` | `bool` | `True` |
| `enableTopDownPeeling` | `bool` | `True` |
| `seedMidiBoost` | `float` | `Field(default=2.0, ge=0.0)` |

##### `RopeTreeConfig(CamelModel)` (`L312`)

| Field | Type | Default |
|---|---|---|
| `barsPerSlice` | `int` | `Field(default=2, ge=1)` |
| `soloDensityThreshold` | `float` | `Field(default=0.25, ge=0.0, le=1.0)` |
| `tuttiDensityThreshold` | `float` | `Field(default=0.55, ge=0.0, le=1.0)` |
| `residualDirtyThreshold` | `float` | `Field(default=0.3, ge=0.0, le=1.0)` |
| `maxLoopIterations` | `int` | `Field(default=3, ge=1)` |
| `minResidualImprovement` | `float` | `Field(default=0.015, ge=0.0)` |
| `beamWidth` | `int` | `Field(default=4, ge=1)` |
| `priorWeight` | `float` | `Field(default=0.15, ge=0.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateDensityThresholds` | internal | `L323` | `2` | `() -> RopeTreeConfig` | - |

##### `SynthesisConfig(CamelModel)` (`L332`)

| Field | Type | Default |
|---|---|---|
| `mixerRidgeLambda` | `float` | `Field(default=0.08, ge=0.0)` |
| `mixerGainMin` | `float` | `Field(default=0.25, gt=0.0)` |
| `mixerGainMax` | `float` | `Field(default=2.5, gt=0.0)` |
| `mixerBypassTolerance` | `float` | `Field(default=0.12, ge=0.0)` |
| `staccatoRatioMax` | `float` | `Field(default=0.5, gt=0.0)` |
| `legatoRatioMin` | `float` | `Field(default=0.88, gt=0.0)` |
| `legatoRatioMax` | `float` | `Field(default=1.18, gt=0.0)` |
| `tenutoRatioMin` | `float` | `Field(default=0.72, gt=0.0)` |
| `appoggiaturaMaxSec` | `float` | `Field(default=0.08, gt=0.0)` |
| `accentVelocityMin` | `int` | `Field(default=105, ge=1, le=127)` |
| `renderDirtySlices` | `bool` | `True` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateSynthesisBounds` | internal | `L346` | `3` | `() -> SynthesisConfig` | - |

##### `ConductorConfig(CamelModel)` (`L358`)

| Field | Type | Default |
|---|---|---|
| `timeCircleBeats` | `float` | `Field(default=4.0, gt=0.0)` |
| `familyPromotionMinRatio` | `float` | `Field(default=0.6, gt=0.0, le=1.0)` |
| `hairpinMinNotes` | `int` | `Field(default=3, ge=2)` |
| `hairpinMinStepDelta` | `int` | `Field(default=2, ge=1)` |
| `tempoCurveMinSlope` | `float` | `Field(default=0.14, gt=0.0)` |
| `dpGridSwitchPenalty` | `float` | `Field(default=0.025, ge=0.0)` |
| `enableConductorPass` | `bool` | `True` |
| `enableDpQuantizer` | `bool` | `True` |

##### `DNAUniverseConfig(CamelModel)` (`L369`)

| Field | Type | Default |
|---|---|---|
| `universeDbPath` | `Path` | `DEFAULT_DNA_UNIVERSE_DB` |
| `codecProfile` | `CodecProfileName` | `'youtube_opus128'` |
| `piecesPerStyle` | `int` | `Field(default=4, ge=1)` |
| `barsPerPiece` | `int` | `Field(default=16, ge=1)` |
| `autoFetchExternal` | `bool` | `True` |
| `downloadLiveAudio` | `bool` | `True` |
| `enableDnaBridge` | `bool` | `True` |
| `allowedStyles` | `list[str] \| None` | `None` |
| `vebCandidateRadius` | `int` | `Field(default=24, ge=1)` |
| `topKMatches` | `int` | `Field(default=8, ge=1)` |
| `_ownerRef` | `_OwnerRef \| None` | `PrivateAttr(default=None)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__setattr__` | **public** | `L382` | `5` | `(name, value) -> None` | - |

##### `ExportConfig(CamelModel)` (`L391`)

| Field | Type | Default |
|---|---|---|
| `divisionsPerQuarter` | `int` | `Field(default=24, ge=1)` |
| `gridSubdivision` | `int` | `Field(default=4, ge=1)` |
| `minQuantizedBeats` | `float` | `Field(default=0.125, gt=0.0)` |
| `enableDualUrtextOutput` | `bool` | `False` |
| `enableRedNoteImputation` | `bool` | `False` |
| `redNotePlayback` | `Literal['off', 'on']` | `'off'` |
| `applyMusescoreMixerAdapter` | `bool` | `False` |
| `acousticStageBaseline` | `Literal['berlin_philharmonie', 'live_matched']` | `'berlin_philharmonie'` |
| `externalVst3PluginPath` | `Path \| None` | `None` |

##### `DomainFusionFlags(CamelModel)` (`L403`)

| Field | Type | Default |
|---|---|---|
| `enableD1DiscreteBus` | `bool` | `False` |
| `enableD2HandTcn` | `bool` | `True` |
| `enableD2KeyTcn` | `bool` | `True` |
| `enableD2GridTcn` | `bool` | `True` |
| `enableD2OrnamentTcn` | `bool` | `True` |
| `enableD2VoiceTcn` | `bool` | `True` |
| `enableD3BarNodeMatrix` | `bool` | `True` |
| `enableD3ExternalDna` | `bool` | `True` |
| `enableD3TrackBRedNotes` | `bool` | `False` |
| `enablePass2PreUpCache` | `bool` | `False` |

##### `EngineConfig(CamelModel)` (`L416`)

| Field | Type | Default |
|---|---|---|
| `preset` | `NonEmptyStr` | `'chamber_strings'` |
| `cqt` | `CQTConfig` | `Field(default_factory=CQTConfig)` |
| `structure` | `StructureConfig` | `Field(default_factory=StructureConfig)` |
| `calibration` | `CalibrationConfig` | `Field(default_factory=CalibrationConfig)` |
| `nmf` | `NMFConfig` | `Field(default_factory=NMFConfig)` |
| `ropetree` | `RopeTreeConfig` | `Field(default_factory=RopeTreeConfig)` |
| `synthesis` | `SynthesisConfig` | `Field(default_factory=SynthesisConfig)` |
| `conductor` | `ConductorConfig` | `Field(default_factory=ConductorConfig)` |
| `dna` | `DNAUniverseConfig` | `Field(default_factory=DNAUniverseConfig)` |
| `export` | `ExportConfig` | `Field(default_factory=ExportConfig)` |
| `fusionFlags` | `DomainFusionFlags` | `Field(default_factory=DomainFusionFlags)` |
| `inferenceDevice` | `Literal['auto', 'cpu', 'cuda']` | `'auto'` |
| `musescorePath` | `Path \| None` | `None` |
| `ffmpegPath` | `Path \| None` | `None` |
| `transkunAdapterPath` | `Path \| None` | `None` |
| `yourmt3AdapterPath` | `Path \| None` | `None` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateCrossConfig` | internal | `L435` | `8` | `() -> EngineConfig` | - |
| `_bindCodecSync` | internal | `L463` | `1` | `() -> None` | - |
| `__deepcopy__` | **public** | `L468` | `1` | `(memo) -> EngineConfig` | - |
| `model_copy` | **public** | `L473` | `2` | `(*, update, deep) -> EngineConfig` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_parseDotenvValue` | internal | `L33` | `13` | `(rawVal) -> str` | - |
| `_loadDotenv` | internal | `L62` | `12` | `(envPath, allowedKeys) -> dict[str, str]` | - |
| `_loadProjectEnvKeys` | internal | `L87` | `1` | `(allowedKeys) -> dict[str, str]` | - |
| `_resolveCandidateBinary` | internal | `L93` | `8` | `(candidate) -> Path \| None` | - |
| `_resolveExplicitBinary` | internal | `L111` | `2` | `(explicit, toolName) -> Path` | - |
| `resolveMusescorePath` | **public** | `L118` | `5` | `(explicit) -> Path` | - |
| `resolveFfmpegPath` | **public** | `L145` | `5` | `(explicit) -> Path` | - |
| `resolveFfprobePath` | **public** | `L165` | `13` | `(ffmpegPath) -> Path \| None` | - |
| `loadPreset` | **public** | `L193` | `4` | `(presetNameOrPath) -> InstrumentationPreset` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [03. CLI Reference](03-CLI-Reference.md) | Next: [05. Schema & CamelModel IR](05-Schema-And-CamelModel-IR.md)
