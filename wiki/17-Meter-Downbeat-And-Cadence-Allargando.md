# 17. Meter, Downbeat Alignment & Final Cadence Allargando

> Downbeat phase inference, structural tempo-change markers, and post-concert applause / cadence barline alignment in `MeterTempoMap.py`.

## Metrical Downbeat & Tempo Map Assembly

Once raw beat times are extracted, `engine/structure/MeterTempoMap.py` converts them into a score-ready metrical structure:

1. **Downbeat Phase Inference**: Scores every candidate bar phase offset $r \in \{0..M-1\}$ against bass harmonic-change density, chord-root stability, and macro-regime cliff alignment (ensuring a *Lento -> Allegro* cliff lands strictly on Beat 1 of a new measure).
2. **Tempo-Change Event Extraction (`TempoChangeEvent`)**: Emits clean editorial metronome transitions (e.g., `Lento`, `Allegro`) at verified macro cliffs rather than cluttering every measure with noisy BPM labels.
3. **Final Cadence *Allargando* & Post-Concert Applause Guard (`_alignFinalCadenceAllargando`)**:
   - Detects dramatic final-bar ritardando/fermata deceleration so the final tonic chord aligns cleanly on the last measure's downbeat rather than spilling into phantom trailing bars.
   - Rejects post-concert audience applause tails so closing cadences stay crisp (verified in `tests/test_wp1_stateless_dual_sphere.py`: exact `96/96` bars on Kissin *Winter Wind*, Bar 96 `<= 3` attacks, `F1 >= 0.85`).

## Mathematical Formulations & Meter Scoring + Cadential Allargando

`MeterTempoMap.py` infers **time signature** `M in {2, 3, 4, 6}` by comparing **periodic bass/harmonic accent autocorrelation** at lag `M` beats against competing meters:

$$
M^* = \arg\max_{M \in \{2,3,4,6\}} \frac{1}{|\mathcal{B}_M|} \sum_{k} \Big( A_{\text{bass}}(kM) + w_{\text{harm}} \Delta C_{\text{chroma}}(kM) \Big)
$$

- **Cadential Allargando Detection**: Phrase-ending **ritardando / fermata stretches** are detected when consecutive **inter-beat intervals** `IBI_k = b_{k+1} - b_k` expand monotonically beyond threshold `rho_allarg`:

$$
\frac{\text{IBI}_k}{\text{median}(\text{IBI}_{k-4:k-1})} \ge \rho_{\text{allarg}} \implies \text{emit } \texttt{allargando / fermata}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `3` module(s) (`BarGridSSOT.py, ClosingCadenceAligner.py, MeterTempoMap.py`)
- **Graphify Community Membership**: `Community 0`, `Community 3`, `Community 15`, `Community 24`, `Community 38`, `Community 45`, `Community 97`, `Community 119`, `Community 139`, `Community 176`
- **Live AST Footprint**: `58` Graphify symbol nodes, `640` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (17)"]
    UP_engine_dna_BarPacker_py["BarPacker.py (14)"]
    UP_engine_structure_BeatTracker_py["BeatTracker.py (12)"]
    UP_engine_conductor_GlobalController_py["GlobalController.py (10)"]
    UP_engine_conductor_SphereHairpinBuilder_py["SphereHairpinBuilder.py (9)"]
    UP_engine_coupled_GapMotifWitness_py["GapMotifWitness.py (9)"]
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
  end
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_structure_BarGridSSOT_py
  UP_engine_dna_BarPacker_py --> OW_engine_structure_BarGridSSOT_py
  UP_engine_conductor_GlobalController_py --> OW_engine_structure_BarGridSSOT_py
  UP_engine_conductor_SphereHairpinBuilder_py --> OW_engine_structure_BarGridSSOT_py
  UP_engine_coupled_GapMotifWitness_py --> OW_engine_structure_BarGridSSOT_py
  OW_engine_structure_MeterTempoMap_py --> OW_engine_structure_ClosingCadenceAligner_py
  UP_engine_structure_BeatTracker_py --> OW_engine_structure_ClosingCadenceAligner_py
  OW_engine_structure_ClosingCadenceAligner_py --> DN_engine_Schema_py
  UP_engine_structure_BeatTracker_py --> OW_engine_structure_MeterTempoMap_py
  OW_engine_structure_MeterTempoMap_py --> DN_engine_Schema_py
  OW_engine_structure_MeterTempoMap_py --> DN_engine_structure_MeterTempo_py
  OW_engine_structure_MeterTempoMap_py --> DN_engine_SymbolicCatalog_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/UrtextTrackBuilder.py` | `17` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/BarPacker.py` | `14` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/structure/BeatTracker.py` | `12` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/conductor/GlobalController.py` | `10` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/SphereHairpinBuilder.py` | `9` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/coupled/GapMotifWitness.py` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/structure/FormAnalyzer.py` | `9` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/coupled/UrtextIdiomPriors.py` | `8` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/conductor/SymbolicLexicon.py` | `7` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/coupled/DampedBeliefReinforcement.py` | `7` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `7` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/CoupledGraphRunner.py` | `6` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/synthesis/PhraseDynamics.py` | `6` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/PipelineFrontend.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/calibration/VoiceAllocator.py` | `5` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/conductor/RhythmQuantizer.py` | `5` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/dna/DNABridge.py` | `5` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/export/ExportDirectionMaps.py` | `5` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/ropetree/HybridRefiner.py` | `5` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/synthesis/ResidualEvaluator.py` | `5` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/export/ScoreMapBuilder.py` | `4` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/conductor/OrnamentPromoter.py` | `3` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/RMSGainCalibrator.py` | `3` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/RmsEnvelopeMetrics.py` | `3` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/coupled/ScoreMotifGraph.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/DNASolver.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `21` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/MeterTempo.py` | `5` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/SymbolicCatalog.py` | `4` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_meter_tempo_map_unit.py` | `31` |
| `tests/test_bar_grid_ssot.py` | `14` |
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
| `engine/structure/BarGridSSOT.py` | `engine.structure.BarGridSSOT` | `342` | `11` | `C0` | `304` | `0` | `1` | `10` / `6` |
| `engine/structure/ClosingCadenceAligner.py` | `engine.structure.ClosingCadenceAligner` | `166` | `15` | `C139` | `55` | `0` | `0` | `1` / `6` |
| `engine/structure/MeterTempoMap.py` | `engine.structure.MeterTempoMap` | `545` | `12` | `C139` | `281` | `2` | `0` | `0` / `31` |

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
| `resolveBeatStepForMeter` | **public** | `L43` | `11` | `(timeSigNum, timeSigDen, beats, secPerBeat, beatsPerBarOverride) -> float` | - |
| `interpBeatTime` | **public** | `L68` | `9` | `(bts, beatPos, fallbackSpb) -> float` | Linearly interpolate wall-clock seconds at a fractional beat position (preserves 7/8 & 13/16 precision). |
| `resolveCanonicalDownbeats` | **public** | `L89` | `8` | `(downbeatBeatIndices, nBeats, stepBeats) -> list[float]` | Sanitize (filter OOB/negative, dedup, sort) downbeat indices; fall back to fractional stepping if none valid. |
| `_regularGridFallback` | internal | `L110` | `4` | `(originSec, totalSec, nominalBarSec, step) -> list[CanonicalBarWindow]` | - |
| `_validateFiniteScalar` | internal | `L132` | `6` | `(name, val, strictPositive) -> None` | - |
| `_validateGridScalars` | internal | `L141` | `3` | `(tempoBpm, durationSec, leadInSec, beatsPerBarOverride, secPerBeatOverride) -> None` | - |
| `_sanitizeBeatsAndDownbeats` | internal | `L157` | `11` | `(beatTimesSec, downbeatBeatIndices) -> tuple[list[float], list[int] \| None]` | Fail-loud on bool/non-finite beats; filter negative pre-roll, sort ascending, and remap downbeatBeatIndices. |
| `_resolveWindowEndAndBeats` | internal | `L179` | `9` | `(idxI, bStartPos, t0W, t0Raw, dbPos, beats, medBeatDt, step, totalSec, fullBarDurs, allowFul...` | - |
| `_medianPositiveDiff` | internal | `L209` | `2` | `(beats, fallback) -> float` | - |
| `buildCanonicalBarWindows` | **public** | `L215` | `11` | `(beatTimesSec, downbeatBeatIndices, timeSigNum, timeSigDen, tempoBpm, durationSec, leadInSec...` | Single Source of Truth for measure windows shared by `BarPacker` and `CoupledGraphRunner`. |
| `canonicalBarBoundsFromGraph` | **public** | `L273` | `3` | `(graph, *, minDurationSec) -> list[tuple[int, float, float]]` | Derive 1-based `(measureNumber, startSec, endSec)` spans for a graph via `buildCanonicalBarWindows`. |
| `canonicalBarBeatRanges` | **public** | `L294` | `8` | `(barBounds, beatTimesSec, nBeats) -> list[tuple[int, int]]` | Map canonical bar time bounds to half-open `[b0, b1)` beat index slices without meter-rounding drift. |
| `canonicalMedianBeatsPerBar` | **public** | `L317` | `4` | `(barBeatRanges, timeSigNum, timeSigDen) -> int` | Return canonical integer beats-per-bar from actual SSOT bar beat spans with meter fallback. |
| `canonicalSuddenBreakBeats` | **public** | `L329` | `7` | `(suddenBeats, suddenBars, barBeatRanges, nBeats, beatsPerBar) -> set[int]` | Map bar-level and beat-level breakpoints to canonical beat indices without meter-rounding drift. |

### `engine/structure/ClosingCadenceAligner.py`

> Final cadence *allargando* barline alignment helpers for `MeterTempoMap`.

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_extractClosingCadenceCluster` | internal | `L9` | `11` | `(ordered) -> list[NoteEvent]` | - |
| `_clusterPrecedingRun` | internal | `L33` | `3` | `(preNotes) -> list[list[NoteEvent]]` | - |
| `_isRapidRunToCadence` | internal | `L43` | `10` | `(runClusters, cadCluster) -> bool` | - |
| `_detectClosingCadenceRun` | internal | `L53` | `13` | `(ordered) -> tuple[float, float] \| None` | Return `(tCad, gapToCad)` if the piece ends with a rapid run into a closing cadence, else None. |
| `_rescalePenultimateBar` | internal | `L72` | `9` | `(allBeats, downbeats, dbIdx, tsNum, tAnchor, shift, medDt) -> tuple[list[float], list[int]]` | - |
| `_alignFinalCadenceAllargando` | internal | `L98` | `15` | `(allBeats, downbeats, tsNum, cleanNotes) -> tuple[list[float], list[int]]` | WP1 Generalized Final Cadence *Allargando* Barline Alignment. |
| `detectBassReentryPhaseResets` | **public** | `L126` | `14` | `(beatTimes, envDeepBass, fps, minSilentBeats, minSilentSec) -> list[int]` | Detect strong bass re-entry beats after extended bassless solo cadenzas to reset downbeat phase. |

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
| `_metronomeBeatUnitQuarters` | internal | `L121` | `6` | `(timeSigNum, timeSigDen) -> float` | - |
| `_sampleEnvWindowMax` | internal | `L131` | `2` | `(sig, centerSec, fpsInt, rad) -> float` | - |
| `_subBeatTripleRatio` | internal | `L137` | `6` | `(beatTimes, bassClean, fpsInt) -> float` | - |
| `_meterPeriodBic` | internal | `L155` | `7` | `(combined, m, regimeBoundaryBeats) -> float` | - |
| `_mapPeriodToMeter` | internal | `L172` | `4` | `(bestM, tripleRatio) -> tuple[int, int, int]` | - |
| `_isMeter2Eligible` | internal | `L180` | `3` | `(corrs, phaseScores) -> bool` | - |
| `_selectMeterWithBic` | internal | `L187` | `12` | `(combined, corrs, phaseScores, tripleRatio, regimeBoundaryBeats) -> tuple[int, int, int]` | - |
| `_alignMeterAndDownbeats` | internal | `L210` | `10` | `(beatTimes, envBass, audio, sampleRate, regimeBoundaryBeats, fps) -> tuple[int, int, list[int]]` | Estimate meter ({2/4, 3/4, 4/4, 6/8, 5/4, 7/8}) and per-regime downbeats via autocorr + sub-beat grouping + BIC. |
| `_resolveDownbeatStepPeriod` | internal | `L238` | `6` | `(timeSigNum, downbeats) -> int` | - |
| `_measureBeatUnitScale` | internal | `L243` | `1` | `(timeSigNum, timeSigDen, downbeats) -> float` | - |
| `_resolveMeasureBeatStarts` | internal | `L247` | `6` | `(nBeats, timeSigNum, downbeats) -> list[int]` | - |
| `_mapRegimeBarBounds` | internal | `L255` | `7` | `(regimeBoundaryBeats, barBeatStarts, nMeasures) -> list[int]` | - |
| `_smoothRegimeBarBpms` | internal | `L274` | `8` | `(barBpms, regimeBarBounds) -> np.ndarray` | - |
| `_computeRawBarBpms` | internal | `L290` | `12` | `(bts, barBeatStarts, unitScale, fallbackBpm) -> tuple[list[float], list[float]]` | - |
| `_computeSmoothBarBpms` | internal | `L307` | `2` | `(bts, timeSigNum, globalBpm, regimeBoundaryBeats, downbeats, timeSigDen) -> tuple[np.ndarray...` | - |
| `_tempoJumpLabel` | internal | `L322` | `4` | `(isJump, curBpm, activeBpm, unitQuarters) -> str` | - |
| `_isSustainedInteriorTempoShift` | internal | `L330` | `8` | `(smoothBpms, mIdx, activeBpm, regimeBarSet, minBars) -> bool` | - |
| `_filterConflictingChangesInCurves` | internal | `L347` | `8` | `(changes, curves) -> list[TempoChangeEvent]` | - |
| `_emitTempoChangeEvents` | internal | `L363` | `8` | `(smoothBpms, barStarts, regimeBarBounds, curves, timeSigNum, timeSigDen) -> list[TempoChange...` | - |
| `_tempoChangeDirectionByBar` | internal | `L387` | `6` | `(changes) -> dict[int, int]` | Map 0-based measure index -> +1 (faster BPM) / -1 (slower BPM) for metronome changes. |
| `_isLinearMonotonicCurve` | internal | `L403` | `6` | `(vals, direction) -> bool` | Require OLS R^2 >= 0.72 and sustained directional progression (rejects flat jumps & oscillations). |
| `_extendTempoCurveEnd` | internal | `L424` | `8` | `(smoothBpms, m, direction, regimeBarSet) -> int` | - |
| `_buildCurveEvent` | internal | `L444` | `10` | `(smoothBpms, barStarts, startM, endM, direction, timeSigNum, unitScale, rawBarBpms) -> Tempo...` | - |
| `_skipRawOppositeCurveStart` | internal | `L466` | `6` | `(rawBarBpms, startM, endM, direction) -> int` | Never open an `accel.`/`rit.` on a bar whose raw unsmoothed tempo moves strongly opposite. |
| `_detectTempoCurves` | internal | `L478` | `12` | `(smoothBpms, barStarts, timeSigNum, regimeBarSet, tempoChanges, timeSigDen, rawBarBpms) -> l...` | - |
| `_buildPiecewiseTempoMap` | internal | `L509` | `3` | `(beatTimes, timeSigNum, regimeBoundaryBeats, downbeats, timeSigDen) -> tuple[float, list[Tem...` | Build clean human-readable MusicXML measure-level `TempoChangeEvent`s and `TempoCurveEvent`s. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [16. Bar-Phase DP Beat Tracker](16-Bar-Phase-DP-Beat-Tracker.md) | Next: [18. Key Viterbi HMM & Form Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md)
