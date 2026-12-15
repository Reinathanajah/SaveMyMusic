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
- **Owned Tree Nodes**: `2` module(s) (`PopulisConsensus.py, RMSGainCalibrator.py`)
- **Graphify Community Membership**: `Community 30`, `Community 43`, `Community 48`, `Community 50`
- **Live AST Footprint**: `33` Graphify symbol nodes, `247` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_GlobalController_py["GlobalController.py (11)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_PopulisConsensus_py["PopulisConsensus.py"]
    OW_engine_conductor_RMSGainCalibrator_py["RMSGainCalibrator.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (28)"]
    DN_engine_conductor_TempoWaveSmoother_py["TempoWaveSmoother.py (12)"]
    DN_engine_coupled_ScoreMotifGraph_py["ScoreMotifGraph.py (7)"]
    DN_engine_conductor_RoutingPolicy_py["RoutingPolicy.py (3)"]
    DN_engine_ingress_FFmpegLoader_py["FFmpegLoader.py (2)"]
  end
  UP_engine_conductor_GlobalController_py --> OW_engine_conductor_PopulisConsensus_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_conductor_PopulisConsensus_py
  OW_engine_conductor_PopulisConsensus_py --> DN_engine_Schema_py
  OW_engine_conductor_PopulisConsensus_py --> DN_engine_coupled_ScoreMotifGraph_py
  OW_engine_conductor_PopulisConsensus_py --> DN_engine_conductor_TempoWaveSmoother_py
  UP_engine_conductor_GlobalController_py --> OW_engine_conductor_RMSGainCalibrator_py
  OW_engine_conductor_RMSGainCalibrator_py --> DN_engine_Schema_py
  OW_engine_conductor_RMSGainCalibrator_py --> DN_engine_conductor_TempoWaveSmoother_py
  OW_engine_conductor_RMSGainCalibrator_py --> DN_engine_conductor_RoutingPolicy_py
  OW_engine_conductor_RMSGainCalibrator_py --> DN_engine_ingress_FFmpegLoader_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/GlobalController.py` | `11` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `28` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/conductor/TempoWaveSmoother.py` | `12` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/coupled/ScoreMotifGraph.py` | `7` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/conductor/RoutingPolicy.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/ingress/FFmpegLoader.py` | `2` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s07_taxonomy_motif_graph_populis.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/PopulisConsensus.py` | `engine.conductor.PopulisConsensus` | `430` | `14` | `C43` | `127` | `0` | `1` | `0` / `16` |
| `engine/conductor/RMSGainCalibrator.py` | `engine.conductor.RMSGainCalibrator` | `374` | `13` | `C50` | `120` | `0` | `1` | `2` / `11` |

### `engine/conductor/PopulisConsensus.py`

#### Classes & Complete Data Contracts

##### `PopulisBarDescriptor(CamelModel)` (`L13`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `chainId` | `int` | `Field(ge=0)` |
| `dominantGrid` | `str` | `'1/16'` |
| `noteCount` | `int` | `0` |
| `medianIoiSec` | `float` | `0.25` |
| `polyphonyRatio` | `float` | `1.0` |
| `similarityToPrev` | `float` | `0.0` |
| `motifAnchorBar` | `int \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_clusterNotesForErgonomics` | internal | `L24` | `3` | `(work) -> list[list[int]]` | - |
| `_splitParallelOctaveRuns` | internal | `L42` | `11` | `(work, clusters, cTimes) -> int` | - |
| `_applyOctaveRunSplit` | internal | `L76` | `9` | `(work, clusters, cTimes, i, j) -> int` | - |
| `_repairIsolatedHandFlips` | internal | `L104` | `8` | `(work, clusters, i, j, dirs) -> int` | - |
| `_smoothMonophonicScaleHandFlips` | internal | `L118` | `10` | `(work, clusters, cTimes) -> int` | - |
| `_enforceScalarRunErgonomics` | internal | `L146` | `6` | `(notes, isTwoHandPiano) -> tuple[list[NoteEvent], int, int]` | Generalized Populis Scalar-Run & Two-Hand Ergonomics Engine. |
| `_inferGridFromDensity` | internal | `L162` | `4` | `(maxInstPerBeat) -> str` | - |
| `_barChromaAndInstGroups` | internal | `L172` | `5` | `(bNotes) -> tuple[np.ndarray, dict[str, int], dict[str, list[NoteEvent]]]` | - |
| `_countInstClusterAttacks` | internal | `L188` | `4` | `(grpS) -> int` | - |
| `_computeBarThematicFeatures` | internal | `L199` | `13` | `(bNotes, beatsPerBar) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, tuple[int, float, fl...` | - |
| `_findMotifAnchor` | internal | `L246` | `14` | `(mNum, barVecs, barChromas, barTexVecs, motifGraph) -> int \| None` | - |
| `_clearBarStaccatoGlitches` | internal | `L277` | `8` | `(bIdxs, workNotes) -> int` | Clear isolated rapid staccato glitches per instrument stream (B20: never cross-instrument nxtDt). |
| `_clearChainStaccatoGlitches` | internal | `L295` | `8` | `(ch, barNotesIdx, workNotes) -> int` | - |
| `_propagateChainConsensus` | internal | `L309` | `14` | `(chains, barInferredGrid, barNotesIdx, descriptors, workNotes) -> tuple[dict[int, str], int]` | - |
| `_indexNotesByBarAndFeatures` | internal | `L344` | `5` | `(notes, nBars, beatTimesSec, tempoBpm, beatsPerBar) -> tuple[dict[int, list[int]], dict[int,...` | - |
| `_runPopulisNodeConsensus` | internal | `L375` | `11` | `(notes, nBars, beatTimesSec, tempoBpm, beatsPerBar, suddenBars, motifGraph) -> tuple[list[No...` | Populis Node: 16D thematic descriptors, chains, O(1) ScoreMotifGraph reprises, and consensus grids. |

### `engine/conductor/RMSGainCalibrator.py`

#### Classes & Complete Data Contracts

##### `ClosedLoopRMSCalibrationReport(CamelModel)` (`L23`) — Telemetry from Sprint 10 (`F25`) 1-Pass Closed-Loop MuseSounds Core Bar RMS Calibration.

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
| `_rmsDb` | internal | `L37` | `1` | `(seg) -> float` | - |
| `_segDb` | internal | `L41` | `1` | `(arr, t0, t1, sampleRate) -> float` | - |
| `_safeCorr` | internal | `L48` | `4` | `(x, y, minStd) -> float` | - |
| `_compute20msFrameCorrs` | internal | `L54` | `3` | `(a, b, sampleRate) -> tuple[float, float]` | - |
| `_measureBarRmsPairs` | internal | `L71` | `13` | `(liveAudio, aAligned, bMatched, beatTemposBpm, beatsPerBar, sampleRate, liveBeatTimesSec) ->...` | - |
| `evaluateDryWavEnvelopeMetrics` | **public** | `L112` | `3` | `(liveAudio, synAudio, beatTemposBpm, beatsPerBar, leadInSec, sampleRate, liveBeatTimesSec) -...` | Measure exact time-locked acoustic envelope metrics on a real MuseScore 4.7.8 dry WAV. |
| `_buildAlignedBeatSpans` | internal | `L164` | `7` | `(graph, nBeats) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]` | - |
| `_computeBlendedBeatRms` | internal | `L188` | `5` | `(aLive, bSyn, liveSpans, synSpans, beatsPerBar, sampleRate) -> tuple[np.ndarray, np.ndarray]` | - |
| `_printedBarDynsFromNotes` | internal | `L212` | `5` | `(graph, beatsPerBar, nBars) -> list[str]` | - |
| `_stepCalibratedBeatRank` | internal | `L226` | `8` | `(k, p1Idx, tgtDb, errVal, loB, hiB, isBreak, isSlowOrSparse, lastChgBeat, levelDbs, hysteres...` | - |
| `_quantizeCalibratedLadder` | internal | `L249` | `13` | `(graph, targets, effErr, active, breakBeats, levelDbs, cShift, hysteresisDb, beatsPerBar, pr...` | - |
| `_extractBreakBeatsFromReport` | internal | `L288` | `6` | `(gcRep, beatsPerBar, nBeats) -> tuple[set[int], list[int]]` | - |
| `calibrateBeatDynamicsClosedLoopRms` | **public** | `L297` | `12` | `(graph, liveAudio, synAudio, preset, sampleRate, damping, deadbandDb, hysteresisDb, sigmaSmo...` | Sprint 10 (`F25`) 1-Pass Deadband Closed-Loop Bar/Beat RMS Calibration against real MS4 WAV. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [33. Tempo Wave Smoother & Sphere Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) | Next: [35. Articulation FSM (Look-Ahead)](35-Articulation-FSM-Lookahead.md)
