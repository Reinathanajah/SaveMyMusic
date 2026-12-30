# 02. Pipeline Orchestration

> End-to-end execution across `Pipeline`, `PipelineFrontend`, `PipelineRefinement`, `PipelineRMSExport`, and the 12-Wave Hazard-Free Coupled DAG (`CoupledGraphRunner`).

## Decomposition of the Pipeline Coordinator

To keep Standard McCabe complexity strictly bounded (`<= 15`) and every module `<= 550 LOC` while supporting three distinct transcription frontends (`calibrated_cqt_nmf`, `neural_piano_transkun`, `neural_orchestra_yourmt3`), the orchestration layer is decomposed into four focused root modules driving `engine/coupled/CoupledGraphRunner.py`:

1. **`engine/Pipeline.py`**: Public entrypoints (`runCalibration`, `runTrainPrior`, `runBuildDnaUniverse`, `runAnalyzeSongDna`, `runRecoveryStage1`, `runRecoveryStage2`), delegating Stage 2 recovery directly to the 12-Wave Coupled DAG (`runCoupled12WaveGraph`).
2. **`engine/PipelineFrontend.py`**: Calibration template validation, `FeatureRoutingPlan` generation, 440 Hz tuning-calibrated neural/NMF frontend execution (`Transkun V2 + Adapter`, `YourMT3+`, `CQT-NMF`), beat/key/form synchronization (`MeterTempoMap`, `KeyDetector + NeuralKeyPrior`, `FormAnalyzer`), and Stage 3++ CSR-IVF DNA bridge initialization.
3. **`engine/PipelineRefinement.py`**: Continuous Gauss-Newton + Eigen-anomaly diagnostics (`runEigenAndDnaJudgeStage`), `ScoreMotifGraph` anchor consensus, and Stage 3++ DNA harmonic pruning (`applyDnaHarmonicPruning`). *(Legacy Wave-9 BYOK symbolic refiner `engine/refiner/` was purged in Wave 28.)*
4. **`engine/PipelineRMSExport.py`**: Deterministic DP quantization (`quantizeGraphDp`), closed-loop dry-WAV RMS gain calibration (`F25`) with dynamic-to-hairpin reconciliation, batched `1x MuseScore4.exe -j` `.mscz` export, interactive heatmap generation, and final `RecoveryResult` assembly.

## 12-Wave Coupled Execution Sequence

```mermaid
sequenceDiagram
  participant User as CLI / Caller
  participant Pipe as Pipeline.runRecoveryStage2
  participant DAG as CoupledGraphRunner (StateTensor Z)
  participant FE as PipelineFrontend
  participant Cond as GlobalController & Conductor
  participant Ref as PipelineRefinement & DNA
  participant Exp as PipelineRMSExport & MusicXMLWriter

  User->>Pipe: audio path + EngineConfig
  Pipe->>DAG: runCoupled12WaveGraph (W1..W12)
  DAG->>FE: W1-W2 Ingress, HallReverb, HotSpectralDB & Neural/NMF Frontend
  FE-->>DAG: FrontendStageOutput (notes, structure, residualBars)
  DAG->>Cond: W3-W5 ArticulationFSM, DualClockBus, LSQ Mixer & GlobalController
  DAG->>Ref: W6-W8 CSR-IVF DNA Governor 1R, RopeTree & Eigen/Gauss-Newton
  DAG->>Exp: W10-W12 SymbolicLexicon, GridViterbiDP, Closed-Loop RMS & MS4 Export
  Exp-->>User: RecoveryResult (.musicxml, .mscz, heatmap.html)
```

## Stage 1 vs Stage 2 Mode Selection

- **Stage 1 (`runRecoveryStage1`)**: Fast deterministic baseline (`FFmpeg -> Structure -> CQT-NMF -> Optional MIDI Seed Fusion -> MusicXML 4.0 / .mscz`). Used for rapid calibration verification and unit roundtrips.
- **Stage 2 (`runRecoveryStage2`)**: Full 12-Wave closed-loop pipeline (`Track A` Recovered-only default; optional `--urtext` / `--red-notes` Track B isolated behind a strict firewall). Automatically selects:
  - `neural_piano_transkun` when `isSoloPianoPreset(preset)` is true (2-staff Grand Piano with `Transkun V2 + Adapter` + `PianoHandPrior v2.1`).
  - `neural_orchestra_yourmt3` when multi-instrument orchestral preset is active and `DEFAULT_YOURMT3_CKPT` exists.
  - `calibrated_cqt_nmf` with Adaptive RopeTree dirty-slice MS4 refinement for calibrated chamber/duet ensembles or when neural orchestra weights are absent.

## Mathematical Formulations & 12-Wave Coupled DAG Contracts

`runRecoveryStage1` (`engine/Pipeline.py`) delegates directly to the **12-Wave Hazard-Free Coupled DAG** (`runCoupled12WaveGraph` in `engine/coupled/CoupledGraphRunner.py`) over a run-local `StateTensor Z`, orchestrating `PipelineFrontend.py`, `PipelineRefinement.py`, and `PipelineRMSExport.py`. All `32` musical features `A1..A32` are partitioned into `15` Global + `9` Per-Line + `8` Hybrid features with single-writer SSA slots (`0` RAW/WAR/WAW hazards):

$$
G^{(0)} \xrightarrow{\text{W1--W2 Ingress + Frontend}} G^{(1)} \xrightarrow{\text{W3--W5 Bus/Mixer/Global}} G^{(2)} \xrightarrow{\text{W6--W8 DNA/Rope/Eigen}} G^{(3)} \xrightarrow{\text{W10--W12 Lexicon/RMS/Export}} \texttt{Recovered.mscz}
$$

- **Monotonic Bar-Residual & Closed-Loop RMS Guard**: Outer checkpoints and closed-loop MuseScore dry-WAV RMS passes commit a candidate score `G'` **if and only if** discrepancy improves beyond strict hysteresis without degrading fine-envelope correlation:

$$
\text{commit}(m) \iff r_m^{\text{after}} < r_m^{\text{before}} - \varepsilon_{\text{hyst}}
$$

- **Known Architectural Ordering Defect Logged (`BUG-5` in `PRE_GPU_B.md`)**: On `HEAD 7134099`, Wave 5 (`runGlobalController` / `SphereHairpinBuilder`) currently executes before Wave 6 (`runDnaBridgeStage`), leaving `graph.softDnaSummary = None` on the initial Wave-5 pass; Stage 0 swaps Domain-3 DNA ahead of `GlobalController` and removes ghost Wave 9 (`byok_symbolic_refiner`).

## Graphify Tree Observability

- **Architectural Layer**: **Core & Contracts**
- **Owned Tree Nodes**: `4` module(s) (`Pipeline.py, PipelineFrontend.py, PipelineRMSExport.py, PipelineRefinement.py`)
- **Graphify Community Membership**: `Community 13`, `Community 30`, `Community 46`, `Community 50`, `Community 52`, `Community 73`, `Community 78`, `Community 98`, `Community 131`, `Community 151`
- **Live AST Footprint**: `61` Graphify symbol nodes, `929` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (27)"]
    UP_engine_dna_Benchmark_py["Benchmark.py (2)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_Pipeline_py["Pipeline.py"]
    OW_engine_PipelineFrontend_py["PipelineFrontend.py"]
    OW_engine_PipelineRMSExport_py["PipelineRMSExport.py"]
    OW_engine_PipelineRefinement_py["PipelineRefinement.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (106)"]
    DN_engine_Config_py["Config.py (39)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (33)"]
    DN_engine_dna_DNASolver_py["DNASolver.py (25)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (24)"]
    DN_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py (21)"]
  end
  UP_engine_dna_Benchmark_py --> OW_engine_Pipeline_py
  OW_engine_Pipeline_py --> DN_engine_Config_py
  OW_engine_Pipeline_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_Pipeline_py --> DN_engine_Schema_py
  OW_engine_Pipeline_py --> DN_engine_dna_DNASolver_py
  OW_engine_Pipeline_py --> DN_engine_ropetree_OrchestrationPrior_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_PipelineFrontend_py
  OW_engine_Pipeline_py --> OW_engine_PipelineFrontend_py
  OW_engine_PipelineFrontend_py --> DN_engine_Schema_py
  OW_engine_PipelineFrontend_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_PipelineFrontend_py --> DN_engine_Config_py
  OW_engine_PipelineFrontend_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_PipelineFrontend_py --> DN_engine_dna_DNASolver_py
  OW_engine_PipelineFrontend_py --> DN_engine_ingress_HallReverb_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_PipelineRMSExport_py
  OW_engine_PipelineRMSExport_py --> DN_engine_Schema_py
  OW_engine_PipelineRMSExport_py --> DN_engine_ingress_HallReverb_py
  OW_engine_PipelineRMSExport_py --> DN_engine_Config_py
  OW_engine_PipelineRMSExport_py --> DN_engine_dna_DNASolver_py
  OW_engine_PipelineRMSExport_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_PipelineRMSExport_py --> DN_engine_ropetree_OrchestrationPrior_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_PipelineRefinement_py
  OW_engine_PipelineRefinement_py --> DN_engine_Schema_py
  OW_engine_PipelineRefinement_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_PipelineRefinement_py --> DN_engine_Config_py
  OW_engine_PipelineRefinement_py --> DN_engine_dna_DNASolver_py
  OW_engine_PipelineRefinement_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_PipelineRefinement_py --> DN_engine_ingress_HallReverb_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/CoupledGraphRunner.py` | `27` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/Benchmark.py` | `2` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `106` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `39` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/DeTailStore.py` | `33` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/dna/DNASolver.py` | `25` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/ingress/HallReverb.py` | `24` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/ropetree/OrchestrationPrior.py` | `21` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/export/MusicXMLWriter.py` | `12` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/ingress/CodecProfile.py` | `12` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/coupled/ScoreMotifGraph.py` | `11` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/VEBUniverse.py` | `11` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/synthesis/SphereManifold.py` | `11` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |
| `engine/calibration/MuseScoreOracle.py` | `10` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/conductor/RoutingPolicy.py` | `10` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/dna/DNABridge.py` | `9` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/coupled/StateTensor.py` | `8` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/spectral/EigenModels.py` | `8` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/spectral/HotSpectralDB.py` | `8` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/spectral/MIDISeed.py` | `8` | [23-MIDI-Seed-Fusion](23-MIDI-Seed-Fusion.md) |
| `engine/structure/BarGridSSOT.py` | `8` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/SchemaBase.py` | `6` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ingress/FFmpegLoader.py` | `6` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/spectral/CQTNMF.py` | `6` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/spectral/NeuralPiano.py` | `6` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/ropetree/RopeCoordinator.py` | `5` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/spectral/EigenNewton.py` | `5` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/structure/BeatTracker.py` | `5` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/spectral/NeuralOrchestra.py` | `4` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/structure/KeyDetector.py` | `4` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/synthesis/ResidualEvaluator.py` | `4` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/conductor/ConductorPass.py` | `3` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/RhythmQuantizer.py` | `3` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/DomainFusionContract.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/PosteriorAttributeFuser.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/CorpusBuilder.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/export/ResidualHeatmap.py` | `3` | [52-Residual-Heatmap-Diagnostics](52-Residual-Heatmap-Diagnostics.md) |
| `engine/spectral/AcousticBleedAndEchoSanitizer.py` | `3` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/structure/__init__.py` | `3` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/conductor/GlobalController.py` | `2` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextDiffIO.py` | `1` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/ExternalFetcher.py` | `1` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/synthesis/DualClockBus.py` | `1` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_pipeline_frontend_contracts.py` | `27` |
| `tests/test_pipeline_refinement_contracts.py` | `17` |
| `tests/test_pipeline_rms_export_contracts.py` | `14` |
| `tests/test_pipeline_contracts.py` | `9` |
| `tests/test_s09_urtext_dual_output.py` | `6` |
| `tests/test_export_roundtrip.py` | `5` |
| `tests/test_w4d2_03_bargrid_structure_and_frontend.py` | `5` |
| `tests/test_real_world_blind_benchmarks.py` | `4` |
| `tests/test_dna_part_d.py` | `3` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `3` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `3` |
| `tests/test_w4d2_05_dynamics_mscx_and_ms4.py` | `3` |
| `tests/test_wp1_stateless_dual_sphere.py` | `3` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `2` |
| `tests/test_eigen_newton_unit.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/Pipeline.py` | `engine.Pipeline` | `265` | `11` | `C78` | `165` | `0` | `0` | `6` / `1` |
| `engine/PipelineFrontend.py` | `engine.PipelineFrontend` | `541` | `15` | `C13` | `310` | `1` | `2` | `4` / `13` |
| `engine/PipelineRMSExport.py` | `engine.PipelineRMSExport` | `523` | `9` | `C50` | `224` | `3` | `1` | `5` / `7` |
| `engine/PipelineRefinement.py` | `engine.PipelineRefinement` | `443` | `14` | `C52` | `230` | `2` | `1` | `5` / `10` |

### `engine/Pipeline.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_managedStore` | internal | `L34` | `2` | `(store) -> Iterator[_TStore]` | Ensure SQLite-backed stores close cleanly on exit (prevents Windows file locks). |
| `runCalibration` | **public** | `L44` | `1` | `(cfg, pitchesByInstrument) -> int` | Calibrate all instrument patches in `cfg.preset` via batched MuseScore 4 CLI. |
| `runTrainPrior` | **public** | `L62` | `4` | `(cfg, scoresDir) -> tuple[int, Path]` | Fit empirical Bayesian orchestration prior from .mid/.musicxml files into SQLite. |
| `runBuildDnaUniverse` | **public** | `L83` | `6` | `(cfg, scoresDir) -> tuple[UniverseManifest, dict[str, int]]` | Compile real open-source scores + live recordings into the invariant .smmdna blackbox. |
| `runAnalyzeSongDna` | **public** | `L110` | `8` | `(graph, cfg, audio, sampleRate, pieceId) -> SongDNAProfile` | Dynamically pack bar footprints against the vEB blackbox and solve SongDNAProfile. |
| `runRecoveryStage1` | **public** | `L152` | `11` | `(inputAudio, outDir, cfg, seedMidi, exportMscz, autoCalibrate, title) -> RecoveryResult` | Execute Stage 1 End-to-End Core Pipeline (FFmpeg -> Structure -> CQT-NMF -> MusicXML/.mscz). |
| `runRecoveryStage2` | **public** | `L231` | `2` | `(inputAudio, outDir, cfg, seedMidi, exportMscz, autoCalibrate, title, runId, precomputedView...` | Execute Pure-Stateless 12-Wave Coupled DAG Recovery Pipeline (`CoupledGraphRunner`). |

### `engine/PipelineFrontend.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DNA_ERA_STYLE_ALIASES` | `L71` | `{'baroque': ('bach', 'baroque'), 'classical': ('mozart', 'classical'), 'romantic': ('chopin', 'liszt', 'mahler', 'romantic'), 'modern': ('extended_modern', 'modern')}` |

#### Classes & Complete Data Contracts

##### `FrontendStageOutput` (`L49`)

| Field | Type | Default |
|---|---|---|
| `graph` | `CandidateNoteGraph` | `-` |
| `structure` | `StructureMap` | `-` |
| `refinedNotes` | `list[NoteEvent]` | `-` |
| `frontendMode` | `str` | `-` |
| `soloPianoMode` | `bool` | `-` |
| `neuralOrchMode` | `bool` | `-` |
| `itersDone` | `int` | `-` |
| `meanSliceRes` | `float \| None` | `-` |
| `latestBarsByMeasure` | `dict[int, ResidualBar]` | `-` |

##### `DnaStageOutput` (`L62`)

| Field | Type | Default |
|---|---|---|
| `graph` | `CandidateNoteGraph` | `-` |
| `prior` | `OrchestrationPrior` | `-` |
| `songDna` | `SongDNAProfile \| None` | `-` |
| `universeStore` | `DNAUniverseStore \| None` | `-` |
| `dnaNormBefore` | `float \| None` | `-` |
| `universePath` | `Path \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_hasCompleteInstrumentTemplates` | internal | `L79` | `8` | `(store, preset, dynKey) -> bool` | - |
| `ensureCalibrationTemplates` | **public** | `L94` | `10` | `(preset, store, cfg, codecProfile, autoCalibrate) -> str` | - |
| `computeRoutingPlan` | **public** | `L123` | `3` | `(preset, audio, sr, cfg, hallProf, durationSec) -> FeatureRoutingPlan` | - |
| `_trimTailPedalsAndPosteriors` | internal | `L136` | `11` | `(pedals, cleanNotes, stateTensor) -> list[PedalEvent]` | - |
| `_rebuildSegmentWindows` | internal | `L156` | `5` | `(segBeats, timeSigNum, timeSigDen) -> list[BeatWindow]` | - |
| `_buildSyncedSegments` | internal | `L167` | `4` | `(segments, beatRes, kTonic, kMode, kFifths, effKeyConf) -> list[Any]` | - |
| `_countNotesPerInstrument` | internal | `L186` | `3` | `(cleanNotes, baseKeys) -> dict[str, int]` | - |
| `_resolveSafeLeadInSec` | internal | `L193` | `10` | `(baseLeadIn, beatTimesSec, cleanNotes) -> float` | - |
| `_syncNeuralBeatsAndKeys` | internal | `L210` | `11` | `(graph, structure, audio, sr, soloPianoMode, hallProf, stateTensor, bpmMax) -> tuple[Candida...` | - |
| `_mergeConcertoGraphs` | internal | `L278` | `12` | `(pianoGraph, orchGraph, preset) -> CandidateNoteGraph` | - |
| `_runConcertoFrontends` | internal | `L295` | `8` | `(audio, sr, structure, preset, hallProf, effDevice, prior, stateTensor, adapterPath, yourmt3...` | - |
| `_runNeuralFrontend` | internal | `L317` | `15` | `(audio, sr, structure, preset, hallProf, soloPianoMode, seedNotes, prior, stateTensor, adapt...` | - |
| `_runNmfRopetreeFrontend` | internal | `L374` | `11` | `(audio, sr, structure, preset, store, prior, cfg, codecProfile, effectiveDynKey, effectiveRu...` | - |
| `runFrontendStage` | **public** | `L419` | `10` | `(audio, sr, structure, preset, store, prior, hallProf, routingPlan, cfg, codecProfile, effec...` | - |
| `_resolveUniversePath` | internal | `L470` | `8` | `(cfg, preset, soloPianoMode) -> Path` | - |
| `_expandAllowedStyleAliases` | internal | `L489` | `5` | `(rawStyles) -> set[str] \| None` | - |
| `runDnaBridgeStage` | **public** | `L502` | `8` | `(graph, preset, prior, cfg, audio, sr, store, effectiveDynKey, pieceStem, soloPianoMode, cod...` | - |

### `engine/PipelineRMSExport.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L49` | `logging.getLogger(__name__)` |
| `_MIN_VALID_WAV_BYTES` | `L50` | `44` |
| `_POLISH_PASS_SCHEDULE` | `L51` | `((0.78, 2.8, 3.4, 0.65, 0.9), (0.65, 2.8, 3.4, 0.45, 0.75))` |

#### Classes & Complete Data Contracts

##### `DualExportOutput` (`L69`) — Outputs of single-run Track A (`Recovered`) + optional Track B (`Urtext`) batched export.

| Field | Type | Default |
|---|---|---|
| `graphA` | `CandidateNoteGraph` | `-` |
| `xmlPathA` | `Path` | `-` |
| `msczPathA` | `Path \| None` | `-` |
| `urtextXmlPath` | `Path \| None` | `-` |
| `urtextMsczPath` | `Path \| None` | `-` |
| `urtextDiffPath` | `Path \| None` | `-` |
| `urtextEditsApplied` | `int` | `-` |
| `urtextNoteCount` | `int \| None` | `-` |
| `rmsIters` | `int` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_computeRmsBeatsPerBar` | internal | `L57` | `6` | `(timeSigNum, timeSigDen) -> int` | Resolve measure beat count for RMS bar framing; guards timeSigDen<=0, 3/8, and compound meters. |
| `shouldRunClosedLoopRms` | **public** | `L83` | `9` | `(graph, audio, sr, routingPlan, cfg) -> bool` | - |
| `_applyOptionalHallMatch` | internal | `L102` | `4` | `(synY, hallProfile, sr) -> np.ndarray` | - |
| `_renderAndMeasureDryWav` | internal | `L112` | `4` | `(graph, preset, xmlPath, wavPath, title, liveAudio, sr, beatsPerBar, cfg, writeXml, hallProf...` | - |
| `_isRmsPassImproved` | internal | `L154` | `8` | `(candM, prevM, maeDrop, maeSlack, dbCorrGain, envTol, linTol) -> bool` | - |
| `_runPolishPasses` | internal | `L178` | `5` | `(graph, curY, curM, tmpDir, liveAudio, preset, sr, beatsPerBar, title, cfg, hallProfile) ->...` | - |
| `runClosedLoopRmsCalibration` | **public** | `L232` | `7` | `(graph, audio, sr, preset, routingPlan, xmlOut, title, cfg, hallProfile, maxMs4Passes) -> tu...` | - |
| `exportOptionalHeatmap` | **public** | `L294` | `7` | `(residualBars, outRoot, stem, title, preset, codecProfile, graph, structure, frontendMode, m...` | - |
| `_appendOptionalUrtextTrackB` | internal | `L341` | `5` | `(specs, trackAPreQuant, graphA, outRoot, stem, pStem, scoreTitle, preset, routingPlan, cfg,...` | - |
| `finalizeAndExportDualTracks` | **public** | `L383` | `4` | `(trackAPreQuant, outRoot, stem, scoreTitle, preset, routingPlan, cfg, audio, sr, exportMscz,...` | Quantize + Closed-Loop RMS Track A, optionally fork Track B (`--urtext`), and export in 1x MS4 `-j` batch. |
| `_optionalTelemetryFields` | internal | `L453` | `4` | `(songDna, eigenReport, sphereProf) -> dict[str, object]` | - |
| `assembleRecoveryResult` | **public** | `L487` | `3` | `(src, xmlPath, msczPath, heatmapJsonPath, heatmapHtmlPath, structure, graph, meanSliceRes, i...` | - |

### `engine/PipelineRefinement.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MIN_AUDIO_SAMPLES_FOR_HOT_DB` | `L33` | `4096` |
| `_EIGEN_MODE_MAX_BARS` | `L34` | `{'light': 8, 'targeted_swap': 12, 'medium': 12, 'full': 24}` |

#### Classes & Complete Data Contracts

##### `EigenJudgeStageOutput` (`L43`)

| Field | Type | Default |
|---|---|---|
| `graph` | `CandidateNoteGraph` | `-` |
| `hotDb` | `HotSpectralDB \| None` | `-` |
| `sphereProf` | `SphereManifoldProfile \| None` | `-` |
| `eigenReport` | `EigenAnomalyReport \| None` | `-` |
| `eigenByokCtx` | `dict \| None` | `-` |
| `dnaJudgmentsDicts` | `list[dict]` | `-` |
| `motifAnchorComps` | `list[dict]` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_audioSampleCount` | internal | `L53` | `3` | `(audio) -> int` | - |
| `_resolveCodecForDynKey` | internal | `L59` | `4` | `(effectiveDynKey, codecProfile) -> CodecProfile` | - |
| `_hasValidMs4Override` | internal | `L69` | `6` | `(vSynDryOverride, vSynWetOverride) -> bool` | - |
| `_fuseSphereWithEigen` | internal | `L80` | `3` | `(graph, baseSphereProf, eigenReport) -> tuple[CandidateNoteGraph, SphereManifoldProfile \| N...` | - |
| `_runEigenProjection` | internal | `L93` | `7` | `(graph, hotDb, sphereProf, audio, hallProf, preset, store, prior, residualBars, cfg, codecPr...` | - |
| `_evalBasisObjective` | internal | `L138` | `2` | `(graph, hotDb, preset, store, prior, residualBars, cfg, codecProfile, stateTensor, maxBarsTo...` | - |
| `_isDnaPruningRejected` | internal | `L164` | `5` | `(preEigen, postDnaEigen) -> bool` | - |
| `_isDnaPruningRobVetoed` | internal | `L176` | `14` | `(graph, prunedGraph, stateTensor) -> bool` | Frozen-nuisance D1 delete veto: block DNA pruning from dropping notes with strong calibrated `s0Cal >= +3.0`. |
| `_tryCommitDnaPruning` | internal | `L198` | `12` | `(graph, prunedGraph, dnaSwaps, dnaGhosts, hotDb, eigenReport, preset, store, prior, songDna,...` | - |
| `runEigenAndDnaJudgeStage` | **public** | `L250` | `9` | `(graph, hotDb, sphereProf, audio, hallProf, preset, store, prior, songDna, residualBars, rou...` | - |
| `buildMotifGraphWithBarBounds` | **public** | `L343` | `11` | `(graph, barBounds, nBars, beatsPerBar) -> Any` | Build SSOT bar-indexed ScoreMotifGraph aligned to canonical `barBounds`. |
| `runOptionalWave7DiscreteBus` | **public** | `L364` | `11` | `(graph, preset, store, hallProf, cfg, codecProfile, hotDb, stateTensor) -> CandidateNoteGraph` | Run opt-in Wave-7 discrete DualClockBus refinement when `fusionFlags.enableD1DiscreteBus=True`. |
| `_solveDnaNormWithStore` | internal | `L391` | `2` | `(storeObj, finalGraph, preset, store, cfg, effectiveDynKey, sr, pieceStem) -> float \| None` | - |
| `computePostRefinementDnaNorm` | **public** | `L405` | `9` | `(dnaOut, finalGraph, preNoteSig, preset, store, cfg, effectiveDynKey, sr, pieceStem) -> floa...` | Recompute genuine post-refinement `dnaNormAfter` if notes changed (never tautologically copy `Before`). |
| `auditAndReadUnconsumedSlots` | **public** | `L433` | `4` | `(stateTensor) -> None` | Ensure every committed canonical SSA slot is read at least once by its downstream owner. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [01. Architecture Overview](01-Architecture-Overview.md) | Next: [03. CLI Reference](03-CLI-Reference.md)
