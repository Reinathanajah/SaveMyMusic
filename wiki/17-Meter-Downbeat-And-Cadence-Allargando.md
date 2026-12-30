# 17. Generalized Meter BIC, BarGridSSOT & Final Cadence Allargando

> 6-meter BIC selector & downbeat alignment (`MeterTempoMap.py`), canonical bar-window single source of truth (`BarGridSSOT.py`), and final-cadence allargando alignment (`ClosingCadenceAligner.py`).

## Metrical Grid & Downbeat Architecture

1. **`engine/structure/MeterTempoMap.py`**: Selects meters across `{2/4, 3/4, 4/4, 6/8, 5/4, 7/8}` via unbiased autocorrelation + sub-beat duple/triple ratio + multi-segment Schwarz BIC (`P4D-07`), aligns per-regime downbeats, and universally emits Bar-1 tempo headings scaled by `_metronomeBeatUnitQuarters`.
2. **`engine/structure/BarGridSSOT.py`**: Provides `CanonicalBarWindow`, `beatsPerBarForMeter`, `buildCanonicalBarWindows`, and `canonicalBarBoundsFromGraph` (`P4D-08`) as the single source of truth for bar timing across `CoupledGraphRunner`, `SymbolicLexicon`, `GlobalController`, `SphereHairpinBuilder`, and `VoiceAllocator` (eliminating integer-rounding drift on `6/8`, `9/8`, `5/4`, `7/8`, and anacrusis pickups).
3. **`engine/structure/ClosingCadenceAligner.py`**: Detects rapid penultimate runs leading into final held cadential chords (`_alignFinalCadenceAllargando`) and rescales penultimate bars cleanly so closing cadences land on the exact final downbeat without phantom trailing bars.

## Mathematical Formulations & 6-Meter BIC Selector + BarGridSSOT + Cadence Allargando

`MeterTempoMap.py` infers **time signature across 6 generalized meters `{2/4, 3/4, 4/4, 6/8, 5/4, 7/8}` (`P4D-07`)** from a standardized bass + harmonic-change composite signal `c[k] = 0.55 * beatBass[k] + 0.45 * beatHarm[k]`, using unbiased autocorrelation `r(m)`, sub-beat duple-vs-triple ratio `rho_3`, and **BIC period selection** across regime segments:

$$
\text{BIC}(m) = N_{\text{beats}} \ln\!\left(\max\!\left(\frac{\text{RSS}(m)}{N_{\text{beats}}},\, 10^{-4}\right)\right) + k_m \ln N_{\text{beats}}, \qquad m^* = \arg\min_{m \in \mathcal{E}} \text{BIC}(m)
$$

$$
(N_{\text{sig}}, D_{\text{sig}}) = \begin{cases} (6, 8) & m^* = 2 \;\land\; \rho_3 > 0.58 \\ (2, 4) & m^* = 2 \;\land\; \rho_3 \le 0.58 \\ (m^*, 8) & m^* \in \{6, 7\} \\ (m^*, 4) & m^* \in \{3, 4, 5\} \end{cases}
$$

- **Universal Bar-1 Tempo Heading (`P4D-07`)**: Always emits Bar-1 `classifyTempoHeading` scaled by `_metronomeBeatUnitQuarters(timeSigNum, timeSigDen)` (`1.5` for compound `6/8, 9/8, 12/8`; `0.5` for `7/8`; `2.0` for `2/2`; `1.0` for quarter meters) with zero piece-specific BPM hardcoding.
- **Canonical Bar Bounds SSOT (`BarGridSSOT.py`, `P4D-08`)**: Single source of truth consumed by `CoupledGraphRunner`, `SymbolicLexicon`, `GlobalController`, `SphereHairpinBuilder`, and `VoiceAllocator`, eliminating integer-rounded `beatsPerBar` drift on `6/8`, `9/8`, `5/4`, `7/8`, and anacrusis pickups:

$$
\text{beatsPerBar}(N_{\text{sig}}, D_{\text{sig}}) = N_{\text{sig}} \cdot \frac{4}{D_{\text{sig}}}
$$

- **Final Cadence Allargando (`ClosingCadenceAligner.py`)**: Detects rapid penultimate runs approaching a held final tonic chord and rescales the penultimate measure cleanly onto the closing downbeat.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `3` module(s) (`BarGridSSOT.py, ClosingCadenceAligner.py, MeterTempoMap.py`)
- **Graphify Community Membership**: `Community 70`, `Community 92`, `Community 114`, `Community 119`, `Community 171`, `Community 179`
- **Live AST Footprint**: `65` Graphify symbol nodes, `749` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (18)"]
    UP_engine_dna_BarPacker_py["BarPacker.py (15)"]
    UP_engine_conductor_TempoWaveSmoother_py["TempoWaveSmoother.py (14)"]
    UP_engine_conductor_GlobalController_py["GlobalController.py (13)"]
    UP_engine_conductor_SphereHairpinBuilder_py["SphereHairpinBuilder.py (13)"]
    UP_engine_structure_BeatTracker_py["BeatTracker.py (12)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_structure_BarGridSSOT_py["BarGridSSOT.py"]
    OW_engine_structure_ClosingCadenceAligner_py["ClosingCadenceAligner.py"]
    OW_engine_structure_MeterTempoMap_py["MeterTempoMap.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (21)"]
    DN_engine_structure_MeterTempo_py["MeterTempo.py (5)"]
    DN_engine_SymbolicCatalog_py["SymbolicCatalog.py (4)"]
    DN_engine_conductor_ChordClusterSSOT_py["ChordClusterSSOT.py (2)"]
  end
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_structure_BarGridSSOT_py
  UP_engine_dna_BarPacker_py --> OW_engine_structure_BarGridSSOT_py
  UP_engine_conductor_TempoWaveSmoother_py --> OW_engine_structure_BarGridSSOT_py
  UP_engine_conductor_GlobalController_py --> OW_engine_structure_BarGridSSOT_py
  UP_engine_conductor_SphereHairpinBuilder_py --> OW_engine_structure_BarGridSSOT_py
  OW_engine_structure_MeterTempoMap_py --> OW_engine_structure_ClosingCadenceAligner_py
  UP_engine_structure_BeatTracker_py --> OW_engine_structure_ClosingCadenceAligner_py
  OW_engine_structure_ClosingCadenceAligner_py --> DN_engine_Schema_py
  OW_engine_structure_ClosingCadenceAligner_py --> DN_engine_conductor_ChordClusterSSOT_py
  UP_engine_structure_BeatTracker_py --> OW_engine_structure_MeterTempoMap_py
  OW_engine_structure_MeterTempoMap_py --> DN_engine_Schema_py
  OW_engine_structure_MeterTempoMap_py --> DN_engine_structure_MeterTempo_py
  OW_engine_structure_MeterTempoMap_py --> DN_engine_SymbolicCatalog_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/UrtextTrackBuilder.py` | `18` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/BarPacker.py` | `15` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/conductor/TempoWaveSmoother.py` | `14` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/GlobalController.py` | `13` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/SphereHairpinBuilder.py` | `13` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/structure/BeatTracker.py` | `12` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/structure/FormAnalyzer.py` | `12` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/conductor/RMSGainCalibrator.py` | `10` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/coupled/DampedBeliefReinforcement.py` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/GapMotifWitness.py` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextIdiomPriors.py` | `8` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/conductor/SymbolicLexicon.py` | `7` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/coupled/CoupledGraphRunner.py` | `7` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `7` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/calibration/VoiceAllocator.py` | `6` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/export/ScoreMapBuilder.py` | `6` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/synthesis/PhraseDynamics.py` | `6` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/PipelineFrontend.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/conductor/RhythmQuantizer.py` | `5` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/dna/BarNodeMatrix.py` | `5` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/DNABridge.py` | `5` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/DNASolver.py` | `5` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/export/ExportDirectionMaps.py` | `5` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/ropetree/HybridRefiner.py` | `5` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/synthesis/ResidualEvaluator.py` | `5` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/SphereManifold.py` | `5` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `21` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/MeterTempo.py` | `5` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/SymbolicCatalog.py` | `4` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/ChordClusterSSOT.py` | `2` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_meter_tempo_map_unit.py` | `31` |
| `tests/test_bar_grid_ssot.py` | `14` |
| `tests/test_w4d2_03_bargrid_structure_and_frontend.py` | `14` |
| `tests/test_cp4d_w2_rhythm_structure.py` | `12` |
| `tests/test_pre_t5b_blok1_blok2.py` | `6` |
| `tests/test_t4_meter_tempo_stabilization.py` | `5` |
| `tests/test_wave1_t1_t4_bugfixes.py` | `5` |
| `tests/test_s12_coupled_graph_runner.py` | `3` |
| `tests/test_wave2_t2_t3_t5a_bugfixes.py` | `3` |
| `tests/test_wp3_dual_clock_bus.py` | `3` |
| `tests/test_cpu_trainer_bugfixes.py` | `2` |
| `tests/test_meter_tempo_unit.py` | `2` |
| `tests/test_wp1_stateless_dual_sphere.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/BarGridSSOT.py` | `engine.structure.BarGridSSOT` | `464` | `12` | `C171` | `400` | `0` | `1` | `15` / `7` |
| `engine/structure/ClosingCadenceAligner.py` | `engine.structure.ClosingCadenceAligner` | `169` | `15` | `C70` | `62` | `0` | `0` | `1` / `7` |
| `engine/structure/MeterTempoMap.py` | `engine.structure.MeterTempoMap` | `538` | `14` | `C70` | `287` | `2` | `0` | `0` / `31` |

### `engine/structure/BarGridSSOT.py`

#### Classes & Complete Data Contracts

##### `CanonicalBarWindow(NamedTuple)` (`L11`) — Canonical single-source-of-truth measure window (`mNum`, `[t0, t1]`, local `secPerBeat`, `actualBeatsInBar`).

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `-` |
| `startSec` | `float` | `-` |
| `endSec` | `float` | `-` |
| `secPerBeat` | `float` | `-` |
| `actualBeatsInBar` | `float` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `beatsPerBarForMeter` | **public** | `L21` | `5` | `(timeSigNum, timeSigDen) -> float` | Return quarter-note beats per measure with fail-loud validation on invalid meter components. |
| `isOddAsymmetricMeter` | **public** | `L34` | `5` | `(timeSigNum, timeSigDen) -> bool` | Canonical SSOT: True for irregular/additive meters (5/4, 7/8, 10/8, 14/8, 15/8, 5/16), False for standard binary/compound. |
| `_resolveDownbeatStep8` | internal | `L43` | `9` | `(num, downbeatBeatIndices) -> float \| None` | - |
| `resolveBeatStepForMeter` | **public** | `L54` | `12` | `(timeSigNum, timeSigDen, beats, secPerBeat, beatsPerBarOverride, *, downbeatBeatIndices) ->...` | - |
| `interpBeatTime` | **public** | `L85` | `9` | `(bts, beatPos, fallbackSpb) -> float` | Linearly interpolate wall-clock seconds at a fractional beat position (preserves 7/8 & 13/16 precision). |
| `resolveCanonicalDownbeats` | **public** | `L106` | `8` | `(downbeatBeatIndices, nBeats, stepBeats) -> list[float]` | Sanitize (filter OOB/negative, dedup, sort) downbeat indices; fall back to fractional stepping if none valid. |
| `_regularGridFallback` | internal | `L127` | `4` | `(originSec, totalSec, nominalBarSec, step) -> list[CanonicalBarWindow]` | - |
| `_validateFiniteScalar` | internal | `L149` | `6` | `(name, val, strictPositive) -> None` | - |
| `_validateGridScalars` | internal | `L158` | `3` | `(tempoBpm, durationSec, leadInSec, beatsPerBarOverride, secPerBeatOverride) -> None` | - |
| `_sanitizeBeatsAndDownbeats` | internal | `L174` | `11` | `(beatTimesSec, downbeatBeatIndices) -> tuple[list[float], list[int] \| None]` | Fail-loud on bool/non-finite beats; filter negative pre-roll, sort ascending, and remap downbeatBeatIndices. |
| `_resolveWindowEndAndBeats` | internal | `L196` | `9` | `(idxI, bStartPos, t0W, t0Raw, dbPos, beats, medBeatDt, step, totalSec, fullBarDurs, allowFul...` | - |
| `_medianPositiveDiff` | internal | `L226` | `2` | `(beats, fallback) -> float` | - |
| `buildCanonicalBarWindows` | **public** | `L232` | `11` | `(beatTimesSec, downbeatBeatIndices, timeSigNum, timeSigDen, tempoBpm, durationSec, leadInSec...` | Single Source of Truth for measure windows shared by `BarPacker` and `CoupledGraphRunner`. |
| `canonicalBarBoundsFromGraph` | **public** | `L290` | `3` | `(graph, *, minDurationSec) -> list[tuple[int, float, float]]` | Derive 1-based `(measureNumber, startSec, endSec)` spans for a graph via `buildCanonicalBarWindows`. |
| `canonicalBarBeatRanges` | **public** | `L311` | `8` | `(barBounds, beatTimesSec, nBeats) -> list[tuple[int, int]]` | Map canonical bar time bounds to half-open `[b0, b1)` beat index slices without meter-rounding drift. |
| `canonicalMedianBeatsPerBar` | **public** | `L334` | `4` | `(barBeatRanges, timeSigNum, timeSigDen) -> int` | Return canonical integer beats-per-bar from actual SSOT bar beat spans with meter fallback. |
| `canonicalSuddenBreakBeats` | **public** | `L346` | `7` | `(suddenBeats, suddenBars, barBeatRanges, nBeats, beatsPerBar) -> set[int]` | Map bar-level and beat-level breakpoints to canonical beat indices without meter-rounding drift. |
| `canonicalMeasureStartBeats` | **public** | `L362` | `6` | `(nBeats, downbeatBeatIndices, beatsPerBar) -> list[int]` | Return 0-based beat index where each 1-based measure starts (prepends 0 when pickup downbeats[0] > 0). |
| `beatIndexToMeasureBeat` | **public** | `L376` | `7` | `(beatIdx, downbeatBeatIndices, beatsPerBar, nBeats) -> tuple[int, int]` | Map 0-based `beatIdx` to `(measureNumber [1-based], beatInBar [0-based])` safely across pickups. |
| `measureBeatToBeatIndex` | **public** | `L398` | `5` | `(measureNumber, beatInBar, downbeatBeatIndices, beatsPerBar, nBeats) -> int` | Map 1-based `measureNumber` and 0-based `beatInBar` back to 0-based beat index safely across pickups. |
| `measureBeatSpan` | **public** | `L418` | `5` | `(measureNumber, downbeatBeatIndices, beatsPerBar, nBeats) -> tuple[int, int]` | Return half-open `[b0, b1)` beat index slice for 1-based `measureNumber`, clamped to `[0, nBeats]`. |
| `measureTimeBounds` | **public** | `L442` | `4` | `(measureNumber, beatTimesSec, downbeatBeatIndices, beatsPerBar, fallbackTempoBpm) -> tuple[f...` | Return `(startSec, endSec)` wall-clock bounds for 1-based `measureNumber`, pickup-safe. |

### `engine/structure/ClosingCadenceAligner.py`

> Final cadence *allargando* barline alignment helpers for `MeterTempoMap`.

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_extractClosingCadenceCluster` | internal | `L9` | `11` | `(ordered) -> list[NoteEvent]` | - |
| `_clusterPrecedingRun` | internal | `L33` | `1` | `(preNotes, localSpb) -> list[list[NoteEvent]]` | - |
| `_isRapidRunToCadence` | internal | `L39` | `10` | `(runClusters, cadCluster) -> bool` | - |
| `_detectClosingCadenceRun` | internal | `L49` | `13` | `(ordered, localSpb) -> tuple[float, float] \| None` | Return `(tCad, gapToCad)` if the piece ends with a rapid run into a closing cadence, else None. |
| `_rescalePenultimateBar` | internal | `L68` | `9` | `(allBeats, downbeats, dbIdx, tsNum, tAnchor, shift, medDt) -> tuple[list[float], list[int]]` | - |
| `_tailMedianSpb` | internal | `L94` | `2` | `(allBeats, tsNum) -> float` | - |
| `_alignFinalCadenceAllargando` | internal | `L99` | `15` | `(allBeats, downbeats, tsNum, cleanNotes) -> tuple[list[float], list[int]]` | WP1 Generalized Final Cadence *Allargando* Barline Alignment. |
| `detectBassReentryPhaseResets` | **public** | `L129` | `14` | `(beatTimes, envDeepBass, fps, minSilentBeats, minSilentSec) -> list[int]` | Detect strong bass re-entry beats after extended bassless solo cadenzas to reset downbeat phase. |

### `engine/structure/MeterTempoMap.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BPM_MIN` | `L13` | `36.0` |
| `_BPM_MAX` | `L14` | `252.0` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validatePositiveInt` | internal | `L17` | `4` | `(val, name) -> int` | - |
| `_extractActiveBeatChroma` | internal | `L23` | `12` | `(beatTimes, mono, chroma, srInt, hopLen, rmsFloor) -> tuple[np.ndarray, np.ndarray]` | - |
| `_beatSyncHarmonicChange` | internal | `L49` | `11` | `(beatTimes, audio, sampleRate) -> np.ndarray` | - |
| `_bestPhaseForMeter` | internal | `L75` | `10` | `(combined, m, regimeBoundaryBeats) -> tuple[float, int]` | Select strongest downbeat phase for meter `m` across regimes with a meter-neutral p==0 tie-breaker. |
| `_buildPerRegimeDownbeats` | internal | `L101` | `7` | `(combined, bestMeter, bestPhase, regimeBoundaryBeats) -> list[int]` | - |
| `_metronomeBeatUnitQuarters` | internal | `L118` | `6` | `(timeSigNum, timeSigDen) -> float` | - |
| `_sampleEnvWindowMax` | internal | `L128` | `2` | `(sig, centerSec, fpsInt, rad) -> float` | - |
| `_subBeatTripleRatio` | internal | `L134` | `6` | `(beatTimes, bassClean, fpsInt) -> float` | - |
| `_meterPeriodBic` | internal | `L152` | `14` | `(combined, m, regimeBoundaryBeats) -> float` | Shared-profile phase-aligned Rissanen MDL / Schwarz BIC. |
| `_mapPeriodToMeter` | internal | `L170` | `4` | `(bestM, tripleRatio) -> tuple[int, int, int]` | - |
| `_isMeter2Eligible` | internal | `L178` | `3` | `(corrs, phaseScores) -> bool` | - |
| `_selectMeterWithBic` | internal | `L185` | `12` | `(combined, corrs, phaseScores, tripleRatio, regimeBoundaryBeats) -> tuple[int, int, int]` | - |
| `_alignMeterAndDownbeats` | internal | `L208` | `10` | `(beatTimes, envBass, audio, sampleRate, regimeBoundaryBeats, fps) -> tuple[int, int, list[int]]` | Estimate meter ({2/4, 3/4, 4/4, 6/8, 5/4, 7/8}) and per-regime downbeats via autocorr + sub-beat grouping + BIC. |
| `_resolveDownbeatStepPeriod` | internal | `L236` | `6` | `(timeSigNum, downbeats) -> int` | - |
| `_measureBeatUnitScale` | internal | `L241` | `1` | `(timeSigNum, timeSigDen, downbeats) -> float` | - |
| `_resolveMeasureBeatStarts` | internal | `L245` | `6` | `(nBeats, timeSigNum, downbeats) -> list[int]` | - |
| `_mapRegimeBarBounds` | internal | `L253` | `7` | `(regimeBoundaryBeats, barBeatStarts, nMeasures) -> list[int]` | - |
| `_smoothRegimeBarBpms` | internal | `L272` | `8` | `(barBpms, regimeBarBounds) -> np.ndarray` | - |
| `_computeRawBarBpms` | internal | `L288` | `12` | `(bts, barBeatStarts, unitScale, fallbackBpm) -> tuple[list[float], list[float]]` | - |
| `_computeSmoothBarBpms` | internal | `L305` | `2` | `(bts, timeSigNum, globalBpm, regimeBoundaryBeats, downbeats, timeSigDen) -> tuple[np.ndarray...` | - |
| `_tempoJumpLabel` | internal | `L320` | `4` | `(isJump, curBpm, activeBpm, unitQuarters) -> str` | - |
| `_isSustainedInteriorTempoShift` | internal | `L328` | `8` | `(smoothBpms, mIdx, activeBpm, regimeBarSet, minBars) -> bool` | - |
| `_filterConflictingChangesInCurves` | internal | `L345` | `8` | `(changes, curves) -> list[TempoChangeEvent]` | - |
| `_emitTempoChangeEvents` | internal | `L361` | `8` | `(smoothBpms, barStarts, regimeBarBounds, curves, timeSigNum, timeSigDen) -> list[TempoChange...` | - |
| `_tempoChangeDirectionByBar` | internal | `L385` | `6` | `(changes) -> dict[int, int]` | Map 0-based measure index -> +1 (faster BPM) / -1 (slower BPM) for metronome changes. |
| `_isLinearMonotonicCurve` | internal | `L401` | `6` | `(vals, direction) -> bool` | Require OLS R^2 >= 0.72 and sustained directional progression (rejects flat jumps & oscillations). |
| `_extendTempoCurveEnd` | internal | `L422` | `8` | `(smoothBpms, m, direction, regimeBarSet) -> int` | - |
| `_buildCurveEvent` | internal | `L442` | `10` | `(smoothBpms, barStarts, startM, endM, direction, quartersPerBar, rawBarBpms) -> TempoCurveEv...` | - |
| `_skipRawOppositeCurveStart` | internal | `L463` | `6` | `(rawBarBpms, startM, endM, direction) -> int` | Never open an `accel.`/`rit.` on a bar whose raw unsmoothed tempo moves strongly opposite. |
| `_detectTempoCurves` | internal | `L471` | `12` | `(smoothBpms, barStarts, timeSigNum, regimeBarSet, tempoChanges, timeSigDen, rawBarBpms) -> l...` | - |
| `_buildPiecewiseTempoMap` | internal | `L502` | `3` | `(beatTimes, timeSigNum, regimeBoundaryBeats, downbeats, timeSigDen) -> tuple[float, list[Tem...` | Build clean human-readable MusicXML measure-level `TempoChangeEvent`s and `TempoCurveEvent`s. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [16. Bar-Phase DP Beat Tracker](16-Bar-Phase-DP-Beat-Tracker.md) | Next: [18. Key Viterbi HMM & Form Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md)
