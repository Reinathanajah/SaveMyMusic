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

`BusOuterLoop.py` and `ResidualEvaluator.py` render **only dirty slices** via batched `MuseScore4.exe -j` and evaluate the **gain-invariant cosine-weighted CQT residual** `r_CQT` between observed spectrogram `V_obs` and rendered oracle `V_syn`:

$$
r_{\text{CQT}}(V_{\text{obs}}, V_{\text{syn}}) = 1 - \frac{\langle \tilde{W} \odot V_{\text{obs}},\; \tilde{W} \odot V_{\text{syn}} \rangle_F}{\|\tilde{W} \odot V_{\text{obs}}\|_F \, \|\tilde{W} \odot V_{\text{syn}}\|_F + \epsilon} \in [0, 1]
$$

- **Strict Monotonic Rollback**: Every outer checkpoint compares `r_CQT_after` against `r_CQT_before`; any bar whose real MuseScore 4 render worsens is **immediately rolled back** to its last verified checkpoint.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `2` module(s) (`BusOuterLoop.py, ResidualEvaluator.py`)
- **Graphify Community Membership**: `Community 4`, `Community 10`, `Community 13`, `Community 15`, `Community 55`, `Community 100`
- **Live AST Footprint**: `25` Graphify symbol nodes, `356` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_synthesis_DualClockBus_py["DualClockBus.py (5)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (4)"]
    UP_engine_dna_Benchmark_py["Benchmark.py (3)"]
    UP_engine_synthesis_BusFeatureExtract_py["BusFeatureExtract.py (3)"]
    UP_engine_synthesis___init___py["__init__.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py"]
    OW_engine_synthesis_ResidualEvaluator_py["ResidualEvaluator.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (41)"]
    DN_engine_Config_py["Config.py (28)"]
    DN_engine_synthesis_BusModels_py["BusModels.py (21)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (15)"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (10)"]
    DN_engine_synthesis_BusPhysics_py["BusPhysics.py (9)"]
  end
  UP_engine_synthesis_DualClockBus_py --> OW_engine_synthesis_BusOuterLoop_py
  UP_engine_synthesis_BusFeatureExtract_py --> OW_engine_synthesis_BusOuterLoop_py
  OW_engine_synthesis_BusOuterLoop_py --> DN_engine_synthesis_BusModels_py
  OW_engine_synthesis_BusOuterLoop_py --> DN_engine_Config_py
  OW_engine_synthesis_BusOuterLoop_py --> DN_engine_Schema_py
  OW_engine_synthesis_BusOuterLoop_py --> DN_engine_synthesis_BusPhysics_py
  OW_engine_synthesis_BusOuterLoop_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_synthesis_BusOuterLoop_py --> DN_engine_ingress_CodecProfile_py
  UP_engine_PipelineFrontend_py --> OW_engine_synthesis_ResidualEvaluator_py
  UP_engine_dna_Benchmark_py --> OW_engine_synthesis_ResidualEvaluator_py
  UP_engine_synthesis___init___py --> OW_engine_synthesis_ResidualEvaluator_py
  OW_engine_synthesis_ResidualEvaluator_py --> DN_engine_Schema_py
  OW_engine_synthesis_ResidualEvaluator_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_synthesis_ResidualEvaluator_py --> DN_engine_Config_py
  OW_engine_synthesis_ResidualEvaluator_py --> DN_engine_ingress_CodecProfile_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/synthesis/DualClockBus.py` | `5` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/PipelineFrontend.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/Benchmark.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/synthesis/BusFeatureExtract.py` | `3` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/__init__.py` | `3` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `41` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `28` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/synthesis/BusModels.py` | `21` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/calibration/DeTailStore.py` | `15` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/ingress/CodecProfile.py` | `10` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/synthesis/BusPhysics.py` | `9` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/ingress/HallReverb.py` | `8` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/synthesis/BusInnerSolver.py` | `8` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/calibration/MuseScoreOracle.py` | `6` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/export/MusicXMLWriter.py` | `6` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/spectral/CQTNMF.py` | `6` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/spectral/HotSpectralDB.py` | `5` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/coupled/StateTensor.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ingress/FFmpegLoader.py` | `3` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/spectral/EigenNewton.py` | `1` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_real_world_blind_benchmarks.py` | `4` |
| `tests/test_sprint8_tuning_detail_codec.py` | `4` |
| `tests/test_full_e2e_live_cli.py` | `3` |
| `tests/test_unit1a_ingress_hall_tuning_codec.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/BusOuterLoop.py` | `engine.synthesis.BusOuterLoop` | `540` | `14` | `C13` | `221` | `0` | `0` | `1` / `14` |
| `engine/synthesis/ResidualEvaluator.py` | `engine.synthesis.ResidualEvaluator` | `289` | `12` | `C15` | `135` | `0` | `0` | `2` / `6` |

### `engine/synthesis/BusOuterLoop.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_renderBarsMusescoreCqt` | internal | `L38` | `6` | `(barSpecs, baseGraph, preset, cqtCfg, codecProfile, synTuningBins, exportCfg, musescorePath,...` | Render selected dirty bars in ONE batched `MuseScore4.exe -j` call -> `{measure: V_ms4_cqt}`. |
| `_localizeBarNotes` | internal | `L96` | `3` | `(bNotes, bStart, bDur) -> list[NoteEvent]` | - |
| `_decodeRenderedBarCqt` | internal | `L106` | `4` | `(wavP, nFramesTarget, cqtCfg, codecProfile, synTuningBins, ffmpegPath) -> np.ndarray` | - |
| `_evaluateMs4CqtWithHallOperator` | internal | `L126` | `2` | `(vObsBar, vMs4Dry, carryVecIn, weights, cqtCfg, hallProfile) -> float` | Evaluate real MuseSounds Core CQT through the exact H_{hall,EQ,codec} transfer operator. |
| `_fitSurrogateCalibrationCurve` | internal | `L148` | `9` | `(ms4Cqts, surrCqts, weights) -> tuple[np.ndarray, float, float]` | Fit smooth frequency transfer calibration curve `g_cal(f)` aligning DeTailStore to real MS4 WAVs. |
| `_partitionNotesByBar` | internal | `L194` | `8` | `(notes, barBounds) -> tuple[dict[int, list[NoteEvent]], list[NoteEvent]]` | - |
| `_runClock1InnerChain` | internal | `L213` | `3` | `(barBounds, barNotesInit, hotDb, multiBasis, cqtCfg, hallProfile, weights, cfg) -> Any` | - |
| `_runOuterRound2Repass` | internal | `L250` | `3` | `(selected, barNotesInit, barNotesRefined, barTraces, barSolves, carryInByBar, prevNotesInByB...` | - |
| `_verifyAndCommitOuterBars` | internal | `L279` | `8` | `(selected, ms4ResBefore, ms4AfterCqts, barNotesInit, barNotesRefined, barTraces, carryInByBa...` | - |
| `_runClock2OuterCheckpoint` | internal | `L329` | `11` | `(graph, barBounds, barNotesInit, barNotesRefined, barTraces, barSolves, carryInByBar, prevNo...` | - |
| `_meanOrZero` | internal | `L412` | `2` | `(vals, ndigits) -> float` | - |
| `_isMonotonicHistory` | internal | `L416` | `2` | `(hist) -> bool` | - |
| `_buildBusReport` | internal | `L420` | `14` | `(orderedTraces, outerRounds, outerChecked, outerRolledBack, surrGapBefore, surrGapAfter) ->...` | - |
| `_recordFrozenBaselineToStateTensor` | internal | `L457` | `3` | `(stateTensor, barBounds, barSolves, carryInByBar, nBins) -> None` | Populate `StateTensor.busBaseline` with Pass-1 frozen `(alpha0, beta0, gamma0, eq0, diag_0)`. |
| `runDualClockBus` | **public** | `L488` | `9` | `(graph, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, codecProfile, empiricalWeights, p...` | Full stateless Dual-Clock Von Neumann Single-Bus (`I/2` Inner Fast Bus + Optional Outer MS4 Checkpoint Bus). |

### `engine/synthesis/ResidualEvaluator.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `computeGainInvariantCqtResidual` | **public** | `L27` | `12` | `(obsAudio, synAudio, cqtCfg, codecProfile, empiricalWeights, obsTuningBins, synTuningBins) -...` | Compute phase-invariant, master-gain-invariant, tuning-compensated CQT magnitude residual: |
| `evaluateDirtySlicesMusescore` | **public** | `L89` | `6` | `(dirtySlices, fullAudio, sampleRate, baseGraph, preset, cqtCfg, exportCfg, store, runId, mus...` | Render ONLY `dirty_slices` in a single batched `MuseScore4.exe -j batch.json` invocation, compute phase-invariant, tuning-compensated CQT... |
| `_loadEmpiricalWeights` | internal | `L176` | `4` | `(store, preset, codecProfile) -> np.ndarray \| None` | - |
| `_effectiveSynTuning` | internal | `L187` | `3` | `(store, preset, synTuningBins) -> float` | - |
| `_sliceLocalNotes` | internal | `L197` | `3` | `(s) -> list[NoteEvent]` | Shift notes into slice-local coordinates [0, s.duration_sec]. |
| `_emptySliceResidual` | internal | `L208` | `1` | `(s, fullAudio, sampleRate, cqtCfg) -> float` | Empty slice hypothesis: compute directly against observed slice without MS4 overhead. |
| `_buildSliceGraph` | internal | `L216` | `1` | `(s, baseGraph, preset, localNotes) -> CandidateNoteGraph` | - |
| `_perMeasureResidualBars` | internal | `L236` | `4` | `(s, obsSlice, synSlice, cqtCfg, codecProfile, empW, obsTuningBins, effSynTuning, dirtyThresh...` | Break a rendered slice down into per-measure `ResidualBar` diagnostics. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [40. Bus Discrete Refiner & Note Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) | Next: [42. RopeTree Structure & Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md)
