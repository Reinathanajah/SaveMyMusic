# 34. Populis Consensus & Closed-Loop Dry-WAV RMS Calibrator (F25)

> Cross-bar thematic motif consensus (`PopulisConsensus.py`) and MuseScore 4 dry-WAV envelope alignment (`RMSGainCalibrator.py`).

## Populis Node Thematic Consensus (`PopulisConsensus.py`)

Classical and Romantic scores repeat thematic motifs across expositions, developments, and recapitulations (e.g., Chopin *Winter Wind* opening A-minor motif recurring throughout the Etude). When audio compression or reverberation degrades one occurrence of a motif, `engine/conductor/PopulisConsensus.py`:
1. Computes pitch-class and rhythmic similarity signatures across all measures to cluster recurrent thematic passages.
2. Identifies high-confidence **Populis motif anchor bars** (`populisMotifAnchors`) and preferred rhythmic grids (`populisPreferredGrids`).
3. Provides cross-bar evidence to `DNABridge` and `EigenNewton` so missing pitches in a noisy reprise are corroborated against their clean anchor bar, while genuine harmonic variations remain protected.

## Closed-Loop Dry-WAV RMS Calibration (`RMSGainCalibrator.py`, F25)

Even after exact symbolic pitch recovery, MuseScore 4's MuseSounds playback loudness can deviate from the live recording's dynamic contour (e.g., an overly loud *Lento* intro or compressed climax). `RMSGainCalibrator.py`:
- Evaluates 20 ms fine envelope correlation (`raw_20ms_env_corr`), per-bar linear/dB RMS correlation (`bar_rms_corr`, `bar_db_corr`), per-bar MAE in dB (`bar_rms_mae_db`), and intro loudness balance (`intro_diff_db`) directly between live audio and real `MuseScore4.exe` dry WAV renders.
- Runs bounded closed-loop beat dynamic calibration iterations (`calibrateBeatDynamicsClosedLoop`) with strict monotonic rollback protection (`tests/test_wp1_stateless_dual_sphere.py` verifies `raw_20ms_env_corr >= 0.655`, `bar_rms_mae_db <= 1.45 dB`, `bar_db_corr >= 0.800` on real Kissin audio).

## Mathematical Formulations & Populis Consensus + Closed-Loop RMS Calibration

`PopulisConsensus.py` combines multi-view note hypotheses `\{V_1, \dots, V_M\}` via **weighted democratic voting** keeping notes whose **consensus support** exceeds quorum `theta_pop`:

$$
\text{keep}(n) \iff \frac{\sum_{m=1}^{M} w_m \, \mathbb{1}[n \in V_m]}{\sum_{m=1}^{M} w_m} \ge \theta_{\text{pop}}
$$

- **O(1) `ScoreMotifGraph` Anchor Lookup & `B20` Per-Instrument `nxtDt` (`S07 / WP-E1`)**: `_findMotifAnchor` queries `ScoreMotifGraph.candidateBarsForMeasure` (`<= 32` IDF-capped CSR hub + Factor Oracle witness bars in `O(1)`) instead of brute-force `O(12 M^2)` scanning across all prior bars, and `_clearBarStaccatoGlitches` groups bar indices strictly by `instrumentId` so cross-instrument notes never wipe genuine staccatos (`B20`).
- **Closed-Loop RMS Alignment (`RMSGainCalibrator.py`)**: Matches rendered MuseScore 4 loudness `RMS_syn` to target concert audio `RMS_obs` via **log-domain gain adjustment**:

$$
\Delta G_{\text{dB}} = \text{clip}\!\left( 20 \log_{10} \frac{\text{RMS}_{\text{obs}} + \epsilon}{\text{RMS}_{\text{syn}} + \epsilon},\; -18,\; +18 \right)
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `3` module(s) (`PopulisConsensus.py, RMSGainCalibrator.py, RmsEnvelopeMetrics.py`)
- **Graphify Community Membership**: `Community 43`, `Community 133`
- **Live AST Footprint**: `54` Graphify symbol nodes, `487` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_evaluation_AudioFlowPolarEvaluator_py["AudioFlowPolarEvaluator.py (12)"]
    UP_engine_conductor_GlobalController_py["GlobalController.py (9)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_PopulisConsensus_py["PopulisConsensus.py"]
    OW_engine_conductor_RMSGainCalibrator_py["RMSGainCalibrator.py"]
    OW_engine_conductor_RmsEnvelopeMetrics_py["RmsEnvelopeMetrics.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (32)"]
    DN_engine_conductor_TempoWaveSmoother_py["TempoWaveSmoother.py (12)"]
    DN_engine_coupled_ScoreMotifGraph_py["ScoreMotifGraph.py (9)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (6)"]
    DN_engine_ingress_FFmpegLoader_py["FFmpegLoader.py (5)"]
    DN_engine_conductor_ExcitationCurve_py["ExcitationCurve.py (3)"]
  end
  UP_engine_conductor_GlobalController_py --> OW_engine_conductor_PopulisConsensus_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_conductor_PopulisConsensus_py
  OW_engine_conductor_PopulisConsensus_py --> DN_engine_Schema_py
  OW_engine_conductor_PopulisConsensus_py --> DN_engine_coupled_ScoreMotifGraph_py
  OW_engine_conductor_PopulisConsensus_py --> DN_engine_conductor_TempoWaveSmoother_py
  UP_engine_conductor_GlobalController_py --> OW_engine_conductor_RMSGainCalibrator_py
  OW_engine_conductor_RMSGainCalibrator_py --> DN_engine_conductor_TempoWaveSmoother_py
  OW_engine_conductor_RMSGainCalibrator_py --> DN_engine_Schema_py
  OW_engine_conductor_RMSGainCalibrator_py --> DN_engine_conductor_ExcitationCurve_py
  OW_engine_conductor_RMSGainCalibrator_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_conductor_RMSGainCalibrator_py --> DN_engine_ingress_FFmpegLoader_py
  OW_engine_conductor_RMSGainCalibrator_py --> OW_engine_conductor_RmsEnvelopeMetrics_py
  UP_engine_evaluation_AudioFlowPolarEvaluator_py --> OW_engine_conductor_RmsEnvelopeMetrics_py
  OW_engine_conductor_RmsEnvelopeMetrics_py --> DN_engine_ingress_FFmpegLoader_py
  OW_engine_conductor_RmsEnvelopeMetrics_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_conductor_RmsEnvelopeMetrics_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/evaluation/AudioFlowPolarEvaluator.py` | `12` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/conductor/GlobalController.py` | `9` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `32` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/conductor/TempoWaveSmoother.py` | `12` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/coupled/ScoreMotifGraph.py` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/structure/BarGridSSOT.py` | `6` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/ingress/FFmpegLoader.py` | `5` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/conductor/ExcitationCurve.py` | `3` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/RoutingPolicy.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/SchemaBase.py` | `2` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_populis_consensus_unit.py` | `27` |
| `tests/test_rms_gain_calibrator_unit.py` | `10` |
| `tests/test_sprint7_hand_articulation_populis_key.py` | `5` |
| `tests/test_cp5_1_cpu_polish.py` | `3` |
| `tests/test_pre_t5b_blok1_blok2.py` | `3` |
| `tests/test_s07_taxonomy_motif_graph_populis.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/PopulisConsensus.py` | `engine.conductor.PopulisConsensus` | `550` | `15` | `C43` | `240` | `2` | `1` | `0` / `26` |
| `engine/conductor/RMSGainCalibrator.py` | `engine.conductor.RMSGainCalibrator` | `340` | `15` | `C133` | `133` | `0` | `0` | `1` / `12` |
| `engine/conductor/RmsEnvelopeMetrics.py` | `engine.conductor.RmsEnvelopeMetrics` | `215` | `15` | `C133` | `114` | `0` | `1` | `1` / `9` |

### `engine/conductor/PopulisConsensus.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `ONSET_CLUSTER_WINDOW_SEC` | `L14` | `0.032` |
| `GRID_PRIORITY` | `L15` | `{'1/16': 0, '1/12': 1, '1/24': 2, '1/32': 3}` |

#### Classes & Complete Data Contracts

##### `PopulisBarDescriptor(CamelModel)` (`L18`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `chainId` | `int` | `Field(ge=0)` |
| `dominantGrid` | `GridLabel` | `'1/16'` |
| `noteCount` | `int` | `Field(default=0, ge=0)` |
| `medianIoiSec` | `float` | `Field(default=0.25, ge=0.0, allow_inf_nan=False)` |
| `polyphonyRatio` | `float` | `Field(default=1.0, ge=0.0, allow_inf_nan=False)` |
| `similarityToPrev` | `float` | `Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)` |
| `motifAnchorBar` | `int \| None` | `Field(default=None, ge=1)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateNoteTimesFinite` | internal | `L31` | `6` | `(notes) -> None` | - |
| `_clusterIndicesByOnset` | internal | `L39` | `4` | `(notes, indices, windowSec) -> list[list[int]]` | - |
| `_clusterNotesForErgonomics` | internal | `L63` | `1` | `(work) -> list[list[int]]` | - |
| `_resolveTwoStaffPair` | internal | `L67` | `7` | `(work) -> tuple[str, str] \| None` | - |
| `_splitParallelOctaveRuns` | internal | `L79` | `15` | `(work, clusters, cTimes, lhId, rhId) -> int` | - |
| `_applyOctaveRunSplit` | internal | `L115` | `11` | `(work, clusters, cTimes, i, j, lhId, rhId) -> int` | - |
| `_repairIsolatedHandFlips` | internal | `L145` | `13` | `(work, clusters, i, j, dirs) -> int` | - |
| `_smoothMonophonicScaleHandFlips` | internal | `L163` | `10` | `(work, clusters, cTimes) -> int` | - |
| `_runPairErgonomics` | internal | `L191` | `6` | `(pairNotes, lhId, rhId) -> tuple[int, int]` | - |
| `_enforceScalarRunErgonomics` | internal | `L201` | `12` | `(notes, isTwoHandPiano) -> tuple[list[NoteEvent], int, int]` | Generalized Populis Scalar-Run & Two-Hand Ergonomics Engine. |
| `_inferGridFromDensity` | internal | `L221` | `14` | `(maxInstPerBeat, ioisSec, tempoBpm) -> GridLabel` | - |
| `_barChromaAndInstGroups` | internal | `L250` | `3` | `(bNotes) -> tuple[np.ndarray, dict[str, list[NoteEvent]]]` | - |
| `_textureSimilarity` | internal | `L264` | `3` | `(tA, tB) -> float` | - |
| `_collectInstAttackIois` | internal | `L270` | `6` | `(byInst, windowSec) -> tuple[int, list[float]]` | - |
| `_computeBarThematicFeatures` | internal | `L286` | `12` | `(bNotes, beatsPerBar, tempoBpm) -> tuple[np.ndarray, np.ndarray, np.ndarray, GridLabel, tupl...` | - |
| `_motifCandidateBars` | internal | `L330` | `5` | `(mNum, barVecs, motifGraph) -> list[int]` | - |
| `_scoreMotifCandidate` | internal | `L337` | `5` | `(cCur, tCur, cPrev, tPrev) -> float` | - |
| `_findMotifAnchor` | internal | `L347` | `8` | `(mNum, barVecs, barChromas, barTexVecs, motifGraph) -> int \| None` | - |
| `_clearInstBarStaccatoGlitches` | internal | `L364` | `14` | `(grp, workNotes) -> int` | - |
| `_clearBarStaccatoGlitches` | internal | `L384` | `4` | `(bIdxs, workNotes) -> int` | Clear isolated rapid staccato glitches per instrument chord-atomically (B20). |
| `_clearChainStaccatoGlitches` | internal | `L393` | `9` | `(ch, barNotesIdx, workNotes) -> int` | - |
| `_propagateChainConsensus` | internal | `L407` | `13` | `(chains, barInferredGrid, barNotesIdx, descriptors, workNotes) -> tuple[dict[int, GridLabel]...` | - |
| `_indexNotesByBarAndFeatures` | internal | `L441` | `8` | `(notes, nBars, beatTimesSec, tempoBpm, beatsPerBar) -> tuple[dict[int, list[int]], dict[int,...` | - |
| `_adjacentBarSimilarity` | internal | `L476` | `3` | `(mNum, barChromas, barTexVecs, barInferredGrid) -> float` | - |
| `_buildPopulisChainsAndDescriptors` | internal | `L490` | `9` | `(nBars, barVecs, barChromas, barTexVecs, barInferredGrid, barStats, suddenBars, graph) -> tu...` | - |
| `_runPopulisNodeConsensus` | internal | `L526` | `11` | `(notes, nBars, beatTimesSec, tempoBpm, beatsPerBar, suddenBars, motifGraph) -> tuple[list[No...` | Populis Node: 16D thematic descriptors, chains, O(1) ScoreMotifGraph reprises, and consensus grids. |

### `engine/conductor/RMSGainCalibrator.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_buildAlignedBeatSpans` | internal | `L39` | `7` | `(graph, nBeats) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]` | - |
| `_computeBlendedBeatRms` | internal | `L64` | `5` | `(aLive, bSyn, liveSpans, synSpans, beatsPerBar, sampleRate) -> tuple[np.ndarray, np.ndarray]` | - |
| `_printedBarDynsFromNotes` | internal | `L88` | `10` | `(graph, beatsPerBar, nBars) -> list[str]` | - |
| `_minCalibDwellBeats` | internal | `L111` | `2` | `(errVal) -> int` | - |
| `_stepCalibratedBeatRank` | internal | `L115` | `15` | `(k, p1Idx, prevIdx, tgtDb, errVal, cShift, loB, hiB, isBreak, isSlowOrSparse, lastChgBeat, l...` | - |
| `_resolveNeutralPass1Idx` | internal | `L149` | `5` | `(k, p1Lv, p1Dyns, p1Idx, prevIdx, loB, hiB, isBreak, lastChgBeat) -> int` | - |
| `_resolveCalibratedBeatIdx` | internal | `L159` | `11` | `(k, p1Lv, p1Dyns, p1Idx, prevIdx, targetDb, errDb, cShift, isActive, loB, hiB, isBreak, isSp...` | - |
| `_quantizeCalibratedLadder` | internal | `L180` | `7` | `(graph, targets, effErr, active, breakBeats, levelDbs, cShift, hysteresisDb, beatsPerBar, pr...` | - |
| `_extractBreakBeatsFromReport` | internal | `L219` | `11` | `(gcRep, beatsPerBar, nBeats) -> tuple[set[int], list[int]]` | - |
| `_smoothActiveError` | internal | `L230` | `4` | `(errDb, active, cuts, sigmaSmooth) -> np.ndarray` | Smooth active-beat error segments without bleeding 0.0 from adjacent silent beats. |
| `_syncInstrumentDynamics` | internal | `L244` | `3` | `(byInst, newDyns) -> dict[str, list[str]]` | - |
| `_computeHeadroomShiftDb` | internal | `L250` | `2` | `(actT, table) -> float` | - |
| `calibrateBeatDynamicsClosedLoopRms` | **public** | `L256` | `14` | `(graph, liveAudio, synAudio, preset, sampleRate, damping, deadbandDb, hysteresisDb, sigmaSmo...` | Sprint 10 (`F25`) 1-Pass Deadband Closed-Loop Bar/Beat RMS Calibration against real MS4 WAV. |

### `engine/conductor/RmsEnvelopeMetrics.py`

> Time-locked bar/20ms RMS envelope metrics and telemetry model for `RMSGainCalibrator`.

#### Classes & Complete Data Contracts

##### `ClosedLoopRMSCalibrationReport(CamelModel)` (`L13`) — Telemetry from Sprint 10 (`F25`) 1-Pass Closed-Loop MuseSounds Core Bar RMS Calibration.

| Field | Type | Default |
|---|---|---|
| `beatsCalibrated` | `int` | `0` |
| `barsMeasured` | `int` | `0` |
| `headroomShiftDb` | `float` | `0.0` |
| `dynamicLevelsChanged` | `int` | `0` |
| `barRmsMaeDb` | `float` | `0.0` |
| `barRmsRmseDb` | `float` | `0.0` |
| `barRmsCorr` | `float` | `0.0` |
| `raw20msEnvCorr` | `float` | `0.0` |
| `introDiffDb` | `float` | `0.0` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_toMonoFloat64` | internal | `L27` | `8` | `(audio) -> np.ndarray` | - |
| `_rmsDb` | internal | `L40` | `2` | `(seg) -> float` | - |
| `_segDb` | internal | `L47` | `7` | `(arr, t0, t1, sampleRate) -> float` | - |
| `_safeCorr` | internal | `L61` | `8` | `(x, y, minStd) -> float` | - |
| `_compute20msFrameCorrs` | internal | `L71` | `4` | `(a, b, sampleRate) -> tuple[float, float]` | - |
| `_unmeasurableMetrics` | internal | `L93` | `1` | `() -> dict[str, float]` | - |
| `_validateBeatTempos` | internal | `L100` | `5` | `(beatTemposBpm) -> None` | - |
| `_resolveCalibratorBeatsPerBar` | internal | `L106` | `1` | `(graph) -> int` | - |
| `_measureBarRmsPairs` | internal | `L114` | `15` | `(liveAudio, aAligned, bMatched, beatTemposBpm, beatsPerBar, sampleRate, liveBeatTimesSec) ->...` | - |
| `evaluateDryWavEnvelopeMetrics` | **public** | `L160` | `7` | `(liveAudio, synAudio, beatTemposBpm, beatsPerBar, leadInSec, sampleRate, liveBeatTimesSec) -...` | Measure exact time-locked acoustic envelope metrics on a real MuseScore 4.7.8 dry WAV. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [33. Tempo Wave Smoother & Sphere Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) | Next: [35. Articulation FSM (Look-Ahead)](35-Articulation-FSM-Lookahead.md)
