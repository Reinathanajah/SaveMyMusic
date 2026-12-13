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

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/Pipeline.py` | `engine.Pipeline` | 468 | 13 | 0 | 6 |
| `engine/PipelineFrontend.py` | `engine.PipelineFrontend` | 411 | 7 | 2 | 8 |
| `engine/PipelineRefinement.py` | `engine.PipelineRefinement` | 441 | 11 | 2 | 7 |
| `engine/PipelineRMSExport.py` | `engine.PipelineRMSExport` | 384 | 13 | 0 | 8 |

### `engine/Pipeline.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `runCalibration` | `(cfg, pitchesByInstrument)` -> `int` | 1 | Calibrate all instrument patches in `cfg.preset` via batched MuseScore 4 CLI. |
| `runTrainPrior` | `(cfg, scoresDir)` -> `tuple[int, Path]` | 2 | Fit empirical Bayesian orchestration prior from .mid/.musicxml files into SQLite. |
| `runBuildDnaUniverse` | `(cfg, scoresDir)` -> `tuple[UniverseManifest, dict[str, int]]` | 3 | Compile real open-source scores + live recordings into the invariant .smmdna blackbox. |
| `runAnalyzeSongDna` | `(graph, cfg, audio, sampleRate, pieceId)` -> `SongDNAProfile` | 2 | Dynamically pack bar footprints against the vEB blackbox and solve SongDNAProfile. |
| `runRecoveryStage1` | `(inputAudio, outDir, cfg, seedMidi, exportMscz, autoCalibrate, ...)` -> `RecoveryResult` | 7 | Execute Stage 1 End-to-End Core Pipeline (FFmpeg -> Structure -> CQT-NMF -> MusicXML/.mscz). |
| `runRecoveryStage2` | `(inputAudio, outDir, cfg, seedMidi, exportMscz, autoCalibrate, ...)` -> `RecoveryResult` | 13 | Execute Pure-Stateless Full Recovery Pipeline (Ingress -> Frontend -> Sphere/DNA -> Export). |

### `engine/PipelineFrontend.py`
#### Classes & Data Contracts

- **`FrontendStageOutput`**
  - Fields: `graph`, `structure`, `refinedNotes`, `frontendMode`, `soloPianoMode`, `neuralOrchMode`, `itersDone`, `meanSliceRes`, `latestBarsByMeasure`
- **`DnaStageOutput`**
  - Fields: `graph`, `prior`, `songDna`, `universeStore`, `dnaNormBefore`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `ensureCalibrationTemplates` | `(preset, store, cfg, codecProfile, autoCalibrate)` -> `str` | 4 | Internal pipeline helper. |
| `computeRoutingPlan` | `(preset, audio, sr, cfg, hallProf, durationSec)` -> `FeatureRoutingPlan` | 3 | Internal pipeline helper. |
| `runFrontendStage` | `(audio, sr, structure, preset, store, prior, ...)` -> `FrontendStageOutput` | 7 | Internal pipeline helper. |
| `runDnaBridgeStage` | `(graph, preset, prior, cfg, audio, sr, ...)` -> `DnaStageOutput` | 3 | Internal pipeline helper. |

### `engine/PipelineRefinement.py`
#### Classes & Data Contracts

- **`EigenJudgeStageOutput`**
  - Fields: `graph`, `hotDb`, `sphereProf`, `eigenReport`, `eigenByokCtx`, `dnaJudgmentsDicts`, `motifAnchorComps`
- **`ByokStageOutput`**
  - Fields: `graph`, `songDna`, `eigenReport`, `byokProviderUsed`, `refinerPatches`, `byokReceipts`, `dnaOvercorrectionsBlocked`, `dnaNormAfter`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `runEigenAndDnaJudgeStage` | `(graph, hotDb, sphereProf, audio, hallProf, preset, ...)` -> `EigenJudgeStageOutput` | 6 | Internal pipeline helper. |
| `runByokRefinerStage` | `(graph, preset, cfg, songDna, universeStore, hotDb, ...)` -> `ByokStageOutput` | 7 | Internal pipeline helper. |

### `engine/PipelineRMSExport.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `shouldRunClosedLoopRms` | `(graph, audio, sr, routingPlan, cfg)` -> `bool` | 5 | Internal pipeline helper. |
| `runClosedLoopRmsCalibration` | `(graph, audio, sr, preset, routingPlan, xmlOut, ...)` -> `tuple[CandidateNoteGraph, int]` | 6 | Internal pipeline helper. |
| `writeByokAuditTrace` | `(outRoot, stem, src, preset, byokProviderUsed, byokReceipts)` -> `None` | 3 | Internal pipeline helper. |
| `exportOptionalHeatmap` | `(residualBars, outRoot, stem, title, preset, codecProfile, ...)` -> `tuple[Path | None, Path | None]` | 7 | Internal pipeline helper. |
| `assembleRecoveryResult` | `(src, xmlPath, msczPath, heatmapJsonPath, heatmapHtmlPath, structure, ...)` -> `RecoveryResult` | 13 | Internal pipeline helper. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [01. Architecture Overview](01-Architecture-Overview.md) | Next: [03. CLI Reference](03-CLI-Reference.md)
