# 41. Bus Outer MuseScore 4 Loop, Feature Extraction & Residual Evaluator

> Outer real-MS4 checkpointing (`BusOuterLoop.py`), telemetry extraction (`BusFeatureExtract.py`), and gain-invariant CQT evaluation (`ResidualEvaluator.py`).

## Outer MuseScore 4 Verification & Rollback (`BusOuterLoop.py`)

While the fast inner bus uses linearized template superposition + hall transfer, real MuseSounds Core synthesis includes sympathetically coupled string resonances, legato transitions, and dynamic sample-layer crossfades. `engine/synthesis/BusOuterLoop.py`:
- Renders ONLY modified dirty bars through a single batched `MuseScore4.exe -j` invocation.
- Evaluates the true hall-compensated CQT residual of the real MuseScore 4 render against the observed audio.
- Applies a **strict per-bar monotonic rollback guard**: if the real MuseScore 4 render fails to improve (or degrades) a bar's residual, that bar reverts atomically to its pre-edit checkpoint.

## Bus Telemetry & Feature Extraction (`BusFeatureExtract.py`)

`BusFeatureExtract.py` extracts structured per-note and per-bar diagnostic vectors (soft keep probabilities, local residual drops, harmonic support, flux ratios, carry-in reverb ratios) used for telemetry reporting and future neural-bus coupling.

## Gain-Invariant CQT Residual Evaluator (`ResidualEvaluator.py`)

`computeGainInvariantCqtResidual` measures scale-invariant spectral fidelity between observed audio $V_{\text{obs}}$ and synthesized audio $V_{\text{syn}}$ under codec weights $w(f)$ and concert tuning shift `obsTuningBins`:

$$
\alpha^* = \frac{\langle W \odot V_{\text{obs}},\; W \odot V_{\text{syn}} \rangle}{\|W \odot V_{\text{syn}}\|_F^2 + \epsilon}, \qquad r = \frac{\|W \odot (V_{\text{obs}} - \alpha^* V_{\text{syn}})\|_F}{\|W \odot V_{\text{obs}}\|_F + \epsilon}
$$

Projection onto optimal gain $\alpha^*$ guarantees that global playback volume differences never masquerade as wrong pitches.

## Mathematical Formulations & Gain-Invariant CQT Residual & Rollback Guard

`BusOuterLoop.py` and `ResidualEvaluator.py` render **only dirty slices** via batched `MuseScore4.exe -j` and evaluate the **gain-invariant cosine-weighted `264`-bin CQT residual** `r_CQT` between observed spectrogram `V_obs` and rendered oracle `V_syn`:

$$
r_{\text{CQT}}(V_{\text{obs}}, V_{\text{syn}}) = 1 - \frac{\langle \tilde{W} \odot V_{\text{obs}},\; \tilde{W} \odot V_{\text{syn}} \rangle_F}{\|\tilde{W} \odot V_{\text{obs}}\|_F \, \|\tilde{W} \odot V_{\text{syn}}\|_F + \epsilon} \in [0, 1]
$$

- **Strict Monotonic Rollback**: Every outer checkpoint compares `r_CQT_after` against `r_CQT_before`; any bar whose real MuseScore 4 render worsens is immediately rolled back to its last verified checkpoint.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `2` module(s) (`BusOuterLoop.py, ResidualEvaluator.py`)
- **Graphify Community Membership**: `Community 6`, `Community 46`, `Community 78`, `Community 153`
- **Live AST Footprint**: `44` Graphify symbol nodes, `568` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_synthesis_BusFeatureExtract_py["BusFeatureExtract.py (5)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (4)"]
    UP_engine_dna_Benchmark_py["Benchmark.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py"]
    OW_engine_synthesis_ResidualEvaluator_py["ResidualEvaluator.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (59)"]
    DN_engine_Config_py["Config.py (32)"]
    DN_engine_synthesis_BusModels_py["BusModels.py (25)"]
    DN_engine_synthesis_BusPhysics_py["BusPhysics.py (13)"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (12)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (11)"]
  end
  UP_engine_synthesis_BusFeatureExtract_py --> OW_engine_synthesis_BusOuterLoop_py
  OW_engine_synthesis_BusOuterLoop_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusOuterLoop_py --> DN_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusOuterLoop_py --> DN_engine_Config_py
  OW_engine_synthesis_BusOuterLoop_py --> DN_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusOuterLoop_py --> DN_engine_ingress_CodecProfile_py
  OW_engine_synthesis_BusOuterLoop_py --> DN_engine_calibration_DeTailStore_py
  UP_engine_PipelineFrontend_py --> OW_engine_synthesis_ResidualEvaluator_py
  UP_engine_dna_Benchmark_py --> OW_engine_synthesis_ResidualEvaluator_py
  OW_engine_synthesis_ResidualEvaluator_py --> DN_engine_Schema_py
  OW_engine_synthesis_ResidualEvaluator_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_synthesis_ResidualEvaluator_py --> DN_engine_Config_py
  OW_engine_synthesis_ResidualEvaluator_py --> DN_engine_ingress_CodecProfile_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/BusFeatureExtract.py` | `5` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/PipelineFrontend.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/Benchmark.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `59` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `32` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/synthesis/BusModels.py` | `25` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusPhysics.py` | `13` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/ingress/CodecProfile.py` | `12` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/calibration/DeTailStore.py` | `11` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/synthesis/BusInnerSolver.py` | `11` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/spectral/HotSpectralDB.py` | `10` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/ingress/HallReverb.py` | `9` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/calibration/MuseScoreOracle.py` | `6` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/export/MusicXMLWriter.py` | `6` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/spectral/CQTNMF.py` | `6` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/structure/BarGridSSOT.py` | `5` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/calibration/DeTailBasis.py` | `4` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/coupled/DomainFusionContract.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/StateTensor.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ingress/FFmpegLoader.py` | `3` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_bus_outer_loop_unit.py` | `22` |
| `tests/test_residual_evaluator_unit.py` | `16` |
| `tests/test_real_world_blind_benchmarks.py` | `4` |
| `tests/test_full_e2e_live_cli.py` | `3` |
| `tests/test_sprint8_tuning_detail_codec.py` | `3` |
| `tests/test_w1_foundation_and_physics_parity.py` | `3` |
| `tests/test_w4d2_11_monotonic_bus_and_dag.py` | `3` |
| `tests/test_synthesis_lazy_exports.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/BusOuterLoop.py` | `engine.synthesis.BusOuterLoop` | `541` | `14` | `C6` | `335` | `0` | `0` | `1` / `23` |
| `engine/synthesis/ResidualEvaluator.py` | `engine.synthesis.ResidualEvaluator` | `505` | `15` | `C78` | `233` | `3` | `0` | `2` / `16` |

### `engine/synthesis/BusOuterLoop.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_sliceTimeWindow` | internal | `L31` | `4` | `(events, bStart, sliceDur) -> list[Any]` | - |
| `_buildSliceGraph` | internal | `L35` | `14` | `(measNum, bStart, bEnd, bDur, localNotes, baseGraph, preset) -> CandidateNoteGraph` | - |
| `_renderBarsMusescoreCqt` | internal | `L64` | `6` | `(barSpecs, baseGraph, preset, cqtCfg, codecProfile, synTuningBins, exportCfg, musescorePath,...` | Render selected dirty bars in ONE batched `MuseScore4.exe -j` call -> `{measure: V_ms4_cqt}`. |
| `_localizeBarNotes` | internal | `L92` | `6` | `(bNotes, bStart, bDur) -> list[NoteEvent]` | - |
| `_decodeRenderedBarCqt` | internal | `L105` | `5` | `(wavP, nFramesTarget, cqtCfg, codecProfile, synTuningBins, ffmpegPath) -> np.ndarray` | - |
| `_evaluateMs4CqtWithHallOperator` | internal | `L117` | `10` | `(vObsBar, vMs4Dry, carryVecIn, weights, cqtCfg, hallProfile) -> float` | Evaluate real MuseSounds Core CQT through the exact H_{hall,EQ,codec} transfer operator. |
| `_collectValidCalPairs` | internal | `L137` | `10` | `(ms4Cqts, surrCqts, nBins) -> tuple[list[np.ndarray], list[np.ndarray]]` | - |
| `_fitSurrogateCalibrationCurve` | internal | `L153` | `12` | `(ms4Cqts, surrCqts, weights) -> tuple[np.ndarray, float, float]` | Fit energy- & codec-weighted frequency transfer curve `g_cal(f)` aligning DeTailStore to MS4 WAVs. |
| `_partitionNotesByBar` | internal | `L192` | `10` | `(notes, barBounds) -> tuple[dict[int, list[NoteEvent]], list[NoteEvent]]` | - |
| `_normalizeBarBounds` | internal | `L206` | `4` | `(barBounds) -> list[tuple[int, float, float]]` | Sort `barBounds` chronologically by `(startSec, measureNumber)` and deduplicate `measureNumber`. |
| `_runClock1InnerChain` | internal | `L220` | `6` | `(barBounds, barNotesInit, hotDb, multiBasis, cqtCfg, hallProfile, weights, cfg, preset, tplC...` | - |
| `_runOuterRound2Repass` | internal | `L251` | `8` | `(selected, barNotesInit, barNotesRefined, barTraces, barSolves, carryInByBar, prevNotesInByB...` | - |
| `_rollbackBarTrace` | internal | `L281` | `4` | `(m, barNotesInit, barNotesRefined, barTraces, rBef) -> None` | - |
| `_evalAfterMs4Res` | internal | `L294` | `8` | `(m, bS, bE, rBef, tr, ms4AfterCqts, barNotesInit, barNotesRefined, carryInByBar, hotDb, weig...` | - |
| `_verifyAndCommitOuterBars` | internal | `L311` | `9` | `(selected, ms4ResBefore, ms4AfterCqts, barNotesInit, barNotesRefined, barTraces, carryInByBa...` | - |
| `_runClock2OuterCheckpoint` | internal | `L340` | `13` | `(graph, barBounds, barNotesInit, barNotesRefined, barTraces, barSolves, carryInByBar, prevNo...` | - |
| `_meanOrZero` | internal | `L408` | `2` | `(vals, ndigits) -> float` | - |
| `_isMonotonicHistory` | internal | `L412` | `3` | `(hist) -> bool` | - |
| `_buildBusReport` | internal | `L416` | `5` | `(orderedTraces, outerRounds, outerChecked, outerRolledBack, surrGapBefore, surrGapAfter) ->...` | - |
| `_recordFrozenBaselineToStateTensor` | internal | `L440` | `7` | `(stateTensor, barBounds, barSolves, carryInByBar, nBins, hotDb, cqtCfg) -> None` | Commit Pass-1 frozen nuisance map to `StateTensor.busBaseline` with strict Single-Writer SSA. |
| `_mergeBarNotesDedup` | internal | `L460` | `5` | `(outsideNotes, barBounds, barNotesRefined, barTraces) -> tuple[list[NoteEvent], list[BusBarT...` | - |
| `_validateBusInputs` | internal | `L476` | `8` | `(graph, hotDb, weights, cfg, preset, normBounds) -> None` | - |
| `_countNotesByInstrument` | internal | `L490` | `5` | `(allOutNotes, graph, preset) -> dict[str, int]` | - |
| `runDualClockBus` | **public** | `L502` | `12` | `(graph, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, codecProfile, empiricalWeights, p...` | Full stateless Dual-Clock Von Neumann Single-Bus (`I/2` Inner Fast Bus + Optional Outer MS4 Checkpoint Bus). |

### `engine/synthesis/ResidualEvaluator.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_SILENCE_RMS_FLOOR` | `L31` | `0.0005` |
| `_SILENCE_CQT_BIN_FLOOR` | `L32` | `0.0005` |
| `_SMOOTH_KERNEL_3` | `L33` | `np.array([0.25, 0.5, 0.25], dtype=np.float64)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_toMonoFiniteAudio` | internal | `L36` | `6` | `(audio, label) -> np.ndarray` | Fold 1D or stereo `(2, N)` / `(N, 2)` audio to 1D `float64`; fail-loud on NaN/Inf. |
| `_alignAudioLength` | internal | `L48` | `2` | `(synMono, nTarget) -> np.ndarray` | Pad or truncate `synMono` to exact `nTarget` samples. |
| `_shortGainInvariantResidual` | internal | `L55` | `11` | `(obsMono, synMono) -> float` | Gain-invariant STFT magnitude residual for short clips (`< 0.40s`) and empty `nTarget == 0`. |
| `_validateEmpiricalWeights` | internal | `L93` | `4` | `(empiricalWeights) -> None` | - |
| `_weightedCqtMatrixResidual` | internal | `L101` | `15` | `(vObs, vSyn, cqtCfg, codecProfile, empiricalWeights) -> float` | Validate, reflect-smooth, codec-weight, and score gain-invariant CQT residual in `[0, 1]`. |
| `computeGainInvariantCqtResidual` | **public** | `L136` | `10` | `(obsAudio, synAudio, cqtCfg, codecProfile, empiricalWeights, obsTuningBins, synTuningBins, a...` | Compute phase-invariant, master-gain-invariant, tuning-compensated CQT magnitude residual: |
| `_validateSlice` | internal | `L183` | `4` | `(s) -> None` | - |
| `_persistResidualBarsAtomic` | internal | `L190` | `9` | `(store, runId, bars) -> None` | Persist all per-measure `ResidualBar`s atomically inside one SQLite transaction. |
| `evaluateDirtySlicesMusescore` | **public** | `L211` | `14` | `(dirtySlices, fullAudio, sampleRate, baseGraph, preset, cqtCfg, exportCfg, store, runId, mus...` | Render `dirtySlices` in one batched MuseScore 4 CLI call, evaluate phase-invariant CQT residuals against `fullAudio` (including missed-pa... |
| `_loadEmpiricalWeights` | internal | `L302` | `7` | `(store, preset, codecProfile, cqtCfg) -> np.ndarray \| None` | - |
| `_effectiveSynTuning` | internal | `L319` | `4` | `(store, preset, synTuningBins) -> float` | - |
| `_sliceLocalNotes` | internal | `L330` | `6` | `(s) -> list[NoteEvent]` | Shift overlapping notes into slice-local `[0, s.durationSec]` without phantom resurrection. |
| `_emptySliceResidual` | internal | `L347` | `1` | `(s, fullAudio, sampleRate, cqtCfg, codecProfile, empiricalWeights, obsTuningBins) -> float` | Empty slice hypothesis: compute directly against observed slice without MS4 overhead. |
| `_shiftIntervalEvents` | internal | `L367` | `5` | `(events, sStart, sDur) -> list` | Clip and shift `[startSec, endSec]` expressive events into `[0, sDur]`. |
| `_sliceMeasureEvents` | internal | `L381` | `3` | `(events, startMeasure, endMeasure) -> list` | - |
| `_buildSliceGraph` | internal | `L389` | `11` | `(s, baseGraph, preset, localNotes) -> CandidateNoteGraph` | Build slice-local `CandidateNoteGraph` preserving hairpins, pedals, tempo curves, and local tempo. |
| `_resolveSliceBarSpans` | internal | `L442` | `10` | `(s, baseGraph) -> list[tuple[int, float, float]]` | Compute rubato-aware `(measureNumber, barStartSec, barEndSec)` spans for `s`. |
| `_perMeasureResidualBars` | internal | `L469` | `2` | `(s, obsSlice, synSlice, baseGraph, sampleRate, cqtCfg, codecProfile, empW, obsTuningBins, ef...` | Break a rendered slice down into rubato-aware per-measure `ResidualBar` diagnostics. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [40. Bus Discrete Refiner & Note Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) | Next: [42. RopeTree Structure & Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md)
