# 02. Pipeline Orchestration

> Stage 1 and Stage 2 end-to-end execution split across Pipeline, PipelineFrontend, PipelineRefinement, and PipelineRMSExport.

## Decomposition of the Pipeline Coordinator

To keep McCabe complexity bounded (`<= 13` across all root pipeline modules) while supporting three distinct transcription frontends (`calibrated_cqt_nmf`, `neural_piano_transkun`, `neural_orchestra_yourmt3`), the orchestration layer is decomposed into four focused modules:

1. **`engine/Pipeline.py`**: Public entrypoints (`runCalibration`, `runTrainPrior`, `runBuildDnaUniverse`, `runAnalyzeSongDna`, `runRecoveryStage1`, `runRecoveryStage2`).
2. **`engine/PipelineFrontend.py`**: Calibration template validation, `FeatureRoutingPlan` generation, neural/NMF frontend execution, beat/key synchronization, and Stage 3++ DNA bridge initialization.
3. **`engine/PipelineRefinement.py`**: Continuous Gauss-Newton + Eigen-anomaly diagnostics (`runEigenAndDnaJudgeStage`) and guarded BYOK symbolic patching (`runByokRefinerStage`).
4. **`engine/PipelineRMSExport.py`**: Closed-loop dry-WAV RMS gain calibration (`F25`), BYOK audit receipt writing, interactive heatmap export, and final `RecoveryResult` assembly.

## Stage 2 Execution Sequence

```mermaid
sequenceDiagram
  participant User as CLI / Caller
  participant Pipe as Pipeline.runRecoveryStage2
  participant FE as PipelineFrontend
  participant Cond as GlobalController & Conductor
  participant Ref as PipelineRefinement
  participant Exp as PipelineRMSExport & MusicXMLWriter

  User->>Pipe: audio path + EngineConfig
  Pipe->>Pipe: decodeAudio + estimateHallAcoustics + buildHotSpectralDb
  Pipe->>FE: computeRoutingPlan + runFrontendStage
  FE-->>Pipe: FrontendStageOutput (notes, structure, residualBars)
  Pipe->>Cond: applyArticulationFsm + solveDynamicsAndMixer + runConductorPass
  Pipe->>Cond: applyDualBandPerNoteInterpolation + runGlobalController
  Pipe->>FE: runDnaBridgeStage (vEB Song DNA + prior adaptation)
  Pipe->>Pipe: runHybridRopetreeDnaLoop (neural modes)
  Pipe->>Ref: runEigenAndDnaJudgeStage + runByokRefinerStage
  Pipe->>Exp: quantizeGraphDp + runClosedLoopRmsCalibration + exportCandidateGraph
  Exp-->>User: RecoveryResult (.musicxml, .mscz, heatmap.html)
```

## Stage 1 vs Stage 2 Mode Selection

- **Stage 1 (`runRecoveryStage1`)**: Fast deterministic baseline (`FFmpeg -> Structure -> CQT-NMF -> Optional MIDI Seed Fusion -> MusicXML 4.0 / .mscz`). Used for rapid calibration verification and unit roundtrips.
- **Stage 2 (`runRecoveryStage2`)**: Full closed-loop pipeline. Automatically selects:
  - `neural_piano_transkun` when `isSoloPianoPreset(preset)` is true (2-staff Grand Piano).
  - `neural_orchestra_yourmt3` when multi-instrument orchestral preset is active and `DEFAULT_YOURMT3_CKPT` exists.
  - `calibrated_cqt_nmf` with Adaptive RopeTree dirty-slice MS4 refinement for calibrated chamber/duet ensembles or when neural orchestra weights are absent.

## Mathematical Formulations & Pipeline Stage Contracts

`runRecoveryStage2` executes a **deterministic staged contraction** across `PipelineFrontend.py`, `PipelineRefinement.py`, and `PipelineRMSExport.py`. Each measure `m` transitions from **raw acoustic proposal** `G^(0)` through **Dual-Clock Bus refinement** `G^(bus)`, **RopeTree + DNA grounding** `G^(dna)`, and **engraving quantization** `G^(eng)`:

$$
G^{(0)} \xrightarrow{\text{Frontend}} G^{(1)} \xrightarrow{\text{DualClockBus}} G^{(2)} \xrightarrow{\text{RopeTree + DNA}} G^{(3)} \xrightarrow{\text{Conductor + Quantizer}} G^{(4)} \xrightarrow{\text{Export}} \texttt{.mscz}
$$

- **Monotonic Bar-Residual Guard**: At every outer checkpoint, a refined measure `m` is committed **if and only if** its **gain-invariant CQT residual** `r_m` strictly decreases beyond hysteresis `eps`:

$$
\text{commit}(m) \iff r_m^{\text{after}} < r_m^{\text{before}} - \varepsilon_{\text{hyst}}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Core & Contracts**
- **Owned Tree Nodes**: `4` module(s) (`Pipeline.py, PipelineFrontend.py, PipelineRMSExport.py, PipelineRefinement.py`)
- **Graphify Community Membership**: `Community 6`, `Community 11`, `Community 15`, `Community 24`, `Community 36`, `Community 54`, `Community 128`
- **Live AST Footprint**: `42` Graphify symbol nodes, `734` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_CLI_py["CLI.py (11)"]
    UP_engine_dna_Benchmark_py["Benchmark.py (2)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_Pipeline_py["Pipeline.py"]
    OW_engine_PipelineFrontend_py["PipelineFrontend.py"]
    OW_engine_PipelineRMSExport_py["PipelineRMSExport.py"]
    OW_engine_PipelineRefinement_py["PipelineRefinement.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (90)"]
    DN_engine_Config_py["Config.py (39)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (29)"]
    DN_engine_dna_DNASolver_py["DNASolver.py (24)"]
    DN_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py (23)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (18)"]
  end
  UP_engine_CLI_py --> OW_engine_Pipeline_py
  UP_engine_dna_Benchmark_py --> OW_engine_Pipeline_py
  OW_engine_Pipeline_py --> DN_engine_Config_py
  OW_engine_Pipeline_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_Pipeline_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_Pipeline_py --> DN_engine_dna_DNASolver_py
  OW_engine_Pipeline_py --> DN_engine_Schema_py
  OW_engine_Pipeline_py --> DN_engine_ingress_HallReverb_py
  OW_engine_Pipeline_py --> OW_engine_PipelineFrontend_py
  OW_engine_PipelineFrontend_py --> DN_engine_Schema_py
  OW_engine_PipelineFrontend_py --> DN_engine_Config_py
  OW_engine_PipelineFrontend_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_PipelineFrontend_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_PipelineFrontend_py --> DN_engine_ingress_HallReverb_py
  OW_engine_PipelineFrontend_py --> DN_engine_dna_DNASolver_py
  OW_engine_Pipeline_py --> OW_engine_PipelineRMSExport_py
  OW_engine_PipelineRMSExport_py --> DN_engine_Schema_py
  OW_engine_PipelineRMSExport_py --> DN_engine_Config_py
  OW_engine_PipelineRMSExport_py --> DN_engine_dna_DNASolver_py
  OW_engine_PipelineRMSExport_py --> DN_engine_ingress_HallReverb_py
  OW_engine_PipelineRMSExport_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_PipelineRMSExport_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_Pipeline_py --> OW_engine_PipelineRefinement_py
  OW_engine_PipelineRefinement_py --> DN_engine_Schema_py
  OW_engine_PipelineRefinement_py --> DN_engine_dna_DNASolver_py
  OW_engine_PipelineRefinement_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_PipelineRefinement_py --> DN_engine_Config_py
  OW_engine_PipelineRefinement_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_PipelineRefinement_py --> DN_engine_ingress_HallReverb_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/CLI.py` | `11` | [03-CLI-Reference](03-CLI-Reference.md) |
| `engine/dna/Benchmark.py` | `2` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `90` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `39` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/DeTailStore.py` | `29` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/dna/DNASolver.py` | `24` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/ropetree/OrchestrationPrior.py` | `23` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/ingress/HallReverb.py` | `18` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/dna/VEBUniverse.py` | `13` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/DNABridge.py` | `11` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/export/MusicXMLWriter.py` | `11` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/refiner/LLMClient.py` | `11` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |
| `engine/calibration/MuseScoreOracle.py` | `10` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `10` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ingress/CodecProfile.py` | `10` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/spectral/MIDISeed.py` | `10` | [23-MIDI-Seed-Fusion](23-MIDI-Seed-Fusion.md) |
| `engine/coupled/StateTensor.py` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/synthesis/SphereManifold.py` | `9` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |
| `engine/spectral/HotSpectralDB.py` | `8` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/ingress/FFmpegLoader.py` | `7` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/conductor/ConductorPass.py` | `6` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/GlobalController.py` | `6` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/RoutingPolicy.py` | `6` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/spectral/CQTNMF.py` | `6` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/spectral/EigenModels.py` | `6` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/spectral/EigenNewton.py` | `6` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/ropetree/RopeCoordinator.py` | `5` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/spectral/NeuralPiano.py` | `5` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/structure/BeatTracker.py` | `5` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/structure/__init__.py` | `5` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/structure/KeyDetector.py` | `4` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/synthesis/ResidualEvaluator.py` | `4` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/conductor/RhythmQuantizer.py` | `3` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/coupled/PosteriorAttributeFuser.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/ScoreMotifGraph.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/CorpusBuilder.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/export/ResidualHeatmap.py` | `3` | [52-Residual-Heatmap-Diagnostics](52-Residual-Heatmap-Diagnostics.md) |
| `engine/spectral/DualBandInterpolator.py` | `3` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/NeuralOrchestra.py` | `3` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/synthesis/ArticulationFSM.py` | `3` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `3` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_real_world_blind_benchmarks.py` | `6` |
| `tests/test_s09_urtext_dual_output.py` | `6` |
| `tests/test_export_roundtrip.py` | `5` |
| `tests/test_dna_part_d.py` | `3` |
| `tests/test_internal_dry_grid_subtraction_dual.py` | `3` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `3` |
| `tests/test_transition_step5_dual_winter_wind_full.py` | `3` |
| `tests/test_unit1g_full_fase1_winter_wind.py` | `3` |
| `tests/test_wp1_stateless_dual_sphere.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/Pipeline.py` | `engine.Pipeline` | `548` | `13` | `C24` | `226` | `0` | `0` | `6` / `2` |
| `engine/PipelineFrontend.py` | `engine.PipelineFrontend` | `450` | `10` | `C11` | `189` | `0` | `2` | `4` / `4` |
| `engine/PipelineRMSExport.py` | `engine.PipelineRMSExport` | `517` | `13` | `C36` | `169` | `0` | `1` | `6` / `3` |
| `engine/PipelineRefinement.py` | `engine.PipelineRefinement` | `441` | `11` | `C6` | `150` | `0` | `2` | `2` / `5` |

### `engine/Pipeline.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_buildBarBoundsForBus` | internal | `L54` | `8` | `(structure, durationSec) -> list[tuple[int, float, float]]` | Derive measure `(measureNumber, startSec, endSec)` spans from StructureMap beats. |
| `_capturePipelineBusBaseline` | internal | `L75` | `9` | `(stateTensor, graph, structure, hotDb, preset, store, hallProf, cfg, codecProfile) -> None` | Resurrected `R1` Pass-1 DualClockBus baseline: snapshots frozen `(alpha0, beta0, gamma0, eq0, diag_0)`. |
| `runCalibration` | **public** | `L121` | `1` | `(cfg, pitchesByInstrument) -> int` | Calibrate all instrument patches in `cfg.preset` via batched MuseScore 4 CLI. |
| `runTrainPrior` | **public** | `L139` | `2` | `(cfg, scoresDir) -> tuple[int, Path]` | Fit empirical Bayesian orchestration prior from .mid/.musicxml files into SQLite. |
| `runBuildDnaUniverse` | **public** | `L153` | `3` | `(cfg, scoresDir) -> tuple[UniverseManifest, dict[str, int]]` | Compile real open-source scores + live recordings into the invariant .smmdna blackbox. |
| `runAnalyzeSongDna` | **public** | `L178` | `2` | `(graph, cfg, audio, sampleRate, pieceId) -> SongDNAProfile` | Dynamically pack bar footprints against the vEB blackbox and solve SongDNAProfile. |
| `runRecoveryStage1` | **public** | `L206` | `7` | `(inputAudio, outDir, cfg, seedMidi, exportMscz, autoCalibrate, title) -> RecoveryResult` | Execute Stage 1 End-to-End Core Pipeline (FFmpeg -> Structure -> CQT-NMF -> MusicXML/.mscz). |
| `runRecoveryStage2` | **public** | `L275` | `13` | `(inputAudio, outDir, cfg, seedMidi, exportMscz, autoCalibrate, title, runId, precomputedView...` | Execute Pure-Stateless Full Recovery Pipeline (Ingress -> Frontend -> Sphere/DNA -> Export). |

### `engine/PipelineFrontend.py`

#### Classes & Complete Data Contracts

##### `FrontendStageOutput` (`L53`)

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

##### `DnaStageOutput` (`L66`)

| Field | Type | Default |
|---|---|---|
| `graph` | `CandidateNoteGraph` | `-` |
| `prior` | `OrchestrationPrior` | `-` |
| `songDna` | `SongDNAProfile \| None` | `-` |
| `universeStore` | `DNAUniverseStore \| None` | `-` |
| `dnaNormBefore` | `float \| None` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `ensureCalibrationTemplates` | **public** | `L74` | `6` | `(preset, store, cfg, codecProfile, autoCalibrate) -> str` | - |
| `computeRoutingPlan` | **public** | `L104` | `3` | `(preset, audio, sr, cfg, hallProf, durationSec) -> FeatureRoutingPlan` | - |
| `_syncNeuralBeatsAndKeys` | internal | `L127` | `4` | `(graph, structure, audio, sr, soloPianoMode, hallProf) -> tuple[CandidateNoteGraph, Structur...` | - |
| `_runNeuralFrontend` | internal | `L189` | `7` | `(audio, sr, structure, preset, hallProf, soloPianoMode, seedNotes, prior, stateTensor) -> tu...` | - |
| `_runNmfRopetreeFrontend` | internal | `L247` | `7` | `(audio, sr, structure, preset, store, prior, cfg, codecProfile, effectiveDynKey, effectiveRu...` | - |
| `runFrontendStage` | **public** | `L319` | `10` | `(audio, sr, structure, preset, store, prior, hallProf, routingPlan, cfg, codecProfile, effec...` | - |
| `_resolveUniversePath` | internal | `L400` | `6` | `(cfg, preset, soloPianoMode) -> Path` | - |
| `runDnaBridgeStage` | **public** | `L413` | `3` | `(graph, preset, prior, cfg, audio, sr, store, effectiveDynKey, pieceStem, soloPianoMode) ->...` | - |

### `engine/PipelineRMSExport.py`

#### Classes & Complete Data Contracts

##### `DualExportOutput` (`L52`) — Outputs of single-run Track A (`Recovered`) + optional Track B (`Urtext`) batched export.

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
| `shouldRunClosedLoopRms` | **public** | `L66` | `5` | `(graph, audio, sr, routingPlan, cfg) -> bool` | - |
| `_renderAndMeasureDryWav` | internal | `L82` | `2` | `(graph, preset, xmlPath, wavPath, title, liveAudio, sr, beatsPerBar, cfg, writeXml) -> tuple...` | - |
| `_isRmsPassImproved` | internal | `L118` | `5` | `(candM, prevM, maeDrop, maeSlack, dbCorrGain, envTol, linTol) -> bool` | - |
| `_runPolishPasses` | internal | `L139` | `5` | `(graph, curY, curM, tmpDir, liveAudio, preset, sr, beatsPerBar, title, cfg) -> tuple[Candida...` | - |
| `runClosedLoopRmsCalibration` | **public** | `L195` | `5` | `(graph, audio, sr, preset, routingPlan, xmlOut, title, cfg) -> tuple[CandidateNoteGraph, int]` | - |
| `writeByokAuditTrace` | **public** | `L270` | `3` | `(outRoot, stem, src, preset, byokProviderUsed, byokReceipts) -> None` | - |
| `exportOptionalHeatmap` | **public** | `L296` | `7` | `(residualBars, outRoot, stem, title, preset, codecProfile, graph, structure, frontendMode, m...` | - |
| `finalizeAndExportDualTracks` | **public** | `L343` | `7` | `(trackAPreQuant, outRoot, stem, scoreTitle, preset, routingPlan, cfg, audio, sr, exportMscz,...` | Quantize + Closed-Loop RMS Track A, fork Track B (<80 ms), and export both in 1x MS4 `-j` batch. |
| `assembleRecoveryResult` | **public** | `L438` | `13` | `(src, xmlPath, msczPath, heatmapJsonPath, heatmapHtmlPath, structure, graph, meanSliceRes, i...` | - |

### `engine/PipelineRefinement.py`

#### Classes & Complete Data Contracts

##### `EigenJudgeStageOutput` (`L32`)

| Field | Type | Default |
|---|---|---|
| `graph` | `CandidateNoteGraph` | `-` |
| `hotDb` | `HotSpectralDB \| None` | `-` |
| `sphereProf` | `SphereManifoldProfile \| None` | `-` |
| `eigenReport` | `EigenAnomalyReport \| None` | `-` |
| `eigenByokCtx` | `dict \| None` | `-` |
| `dnaJudgmentsDicts` | `list[dict]` | `-` |
| `motifAnchorComps` | `list[dict]` | `-` |

##### `ByokStageOutput` (`L43`)

| Field | Type | Default |
|---|---|---|
| `graph` | `CandidateNoteGraph` | `-` |
| `songDna` | `SongDNAProfile \| None` | `-` |
| `eigenReport` | `EigenAnomalyReport \| None` | `-` |
| `byokProviderUsed` | `str \| None` | `-` |
| `refinerPatches` | `int` | `-` |
| `byokReceipts` | `list[BYOKCallReceipt]` | `-` |
| `dnaOvercorrectionsBlocked` | `int` | `-` |
| `dnaNormAfter` | `float \| None` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_runEigenProjection` | internal | `L54` | `5` | `(graph, hotDb, sphereProf, audio, hallProf, preset, store, prior, residualBars, cfg, codecPr...` | - |
| `_tryCommitDnaPruning` | internal | `L90` | `8` | `(graph, prunedGraph, dnaSwaps, dnaGhosts, hotDb, eigenReport, preset, store, prior, songDna,...` | - |
| `runEigenAndDnaJudgeStage` | **public** | `L130` | `7` | `(graph, hotDb, sphereProf, audio, hallProf, preset, store, prior, songDna, residualBars, rou...` | - |
| `_evaluateByokGaussNewton` | internal | `L209` | `6` | `(refinedGraph, noteStructuralChange, hotDb, eigenReport, preset, store, prior, residualBars,...` | - |
| `_commitByokWithDna` | internal | `L242` | `11` | `(preByokGraph, refinedGraph, refinerReport, noteStructuralChange, gnRegressed, rollbackReaso...` | - |
| `_commitByokWithoutDna` | internal | `L312` | `5` | `(preByokGraph, refinedGraph, refinerReport, gnRegressed, rollbackReason, byokReceipts) -> tu...` | - |
| `runByokRefinerStage` | **public** | `L338` | `7` | `(graph, preset, cfg, songDna, universeStore, hotDb, eigenReport, eigenByokCtx, dnaJudgmentsD...` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [01. Architecture Overview](01-Architecture-Overview.md) | Next: [03. CLI Reference](03-CLI-Reference.md)
