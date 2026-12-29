# 16. 4-State Bar-Phase DP Beat Tracker

> Time-varying dynamic programming beat alignment (`BeatDPTracker.py`) and high-level `BeatTracker.py` facade.

## Time-Varying Bar-Phase Dynamic Programming

Given a time-varying target beat period $P(t) = 60 / \text{BPM}(t)$ from `TempogramViterbi.py`, `engine/structure/BeatDPTracker.py` tracks exact beat timestamps using an Ellis-style dynamic program augmented with explicit **metrical bar-phase state** (`phase in {0, 1, 2, 3}` for `4/4` or `{0, 1, 2}` for `3/4`):

$$
C(t, \phi) = O_{\text{phase}}(t, \phi) + \max_{\tau} \left[ C(\tau, (\phi - 1) \bmod M) - \lambda_{\text{tempo}} \left(\log \frac{t - \tau}{P(t)}\right)^2 \right]
$$

where Beat 1 (`phase == 0`) rewards strong bass-register harmonic changes and bar-level downbeat accents, while inner beats (`phase > 0`) follow regular subdivisions smoothly across expressive rubato.

## Facade & Fractional Beat Mapping (`BeatTracker.py`)

`engine/structure/BeatTracker.py` exposes:
- `trackDynamicBeatsAndTempo`: Full 4-stage pipeline (`OnsetEnvelopes -> TempogramViterbi -> BeatDPTracker -> MeterTempoMap`) returning `DynamicBeatResult`.
- `mapTimeToFractionalBeat`: Piecewise-linear interpolation mapping any continuous timestamp `t_sec` onto fractional musical beats `b` (anchored strictly to the tracked dynamic beat array `beatTimesSec`, with monotonic extrapolation beyond the first/last beat).

## Mathematical Formulations & 4-State Bar-Phase Motor-Lock Beat DP + Anacrusis Pickup Alignment (`W3-01`)

`BeatDPTracker.py`, `BeatTracker.py`, and `PickupAndCadenzaHelpers.py` solve **4-state bar-phase dynamic programming**, maximizing cumulative onset alignment minus quadratic log-period rubato penalty relative to local target period `tauStar(t)`:

$$
V(t, \phi) = O_{\text{hyb}}[t] + \max_{\tau \in [\tau_{\min}, \tau_{\max}]} \left\{ V\big(t - \tau,\, (\phi - 1)\bmod M\big) - \alpha_{\text{rubato}}(\phi) \left( \ln \frac{\tau}{\tau^*(t)} \right)^2 + \beta_{\text{phase}} \Phi_{\text{bar}}(t, \phi) - \lambda_{\text{sub}} \Delta N_{\text{sub}}(t, \tau) \right\}
$$

- **Anacrusis Pickup Alignment (`PickupAndCadenzaHelpers.py`, `W3-01 / RC-C1`)**: Suppresses the artificial `D4[0, 0] += 0.25 * downbeatWeight` tie-breaker (`isOpeningAnacrusisPulse`) when frame `0` has `db0 < 0.15` while a strong downbeat peak (`>= max(1.5, 4.0 * db0)`) lands near beat offset `p * tau100` (`p in 1..nPhases-1`). Post-meter, `detectAnacrusisPickupDownbeats` corrects opening-regime downbeat phase ONLY when `deep[0] < 0.25 * medDeep`, immediate strong target downbeat `deep[p*] >= max(0.35, 0.65 * medDeep)` and `bass[p*] > bass[0] + 0.20`, and consistent bar-phase dominance across bars `1..12` (`winFrac >= 0.65`, `first4Wins >= 3`), prepending virtual lead-in beats via `dtLead = min(dt0, medDt)` (`shiftBeatsForPickupWithMedianDt`) while preserving 100% of non-pickup works (including RH-solo intros like Kissin `B1-2` and Beat-1 bass entries like Yuja):

$$
S_{\text{bar}}(k) = 0.50\,z(\text{deep}_k) + 0.35\,z(\text{bass}_k) + 0.15\,z(\text{harm}_k), \qquad \Delta t_{\text{lead}} = \operatorname{clip}\!\big(\min(b_1 - b_0,\, \operatorname{median}(\Delta b_{0:7})),\, 0.25,\, 1.50\big)
$$

- **Motor-Lock Tightening (`P4D-06`)**: Inside continuous motor passages (`not isSparseCadence` and `M >= 4`), `tightSlowBar/Mid >= 0.75 * tightFast` combined with soft adjacent subdivision-count consistency `lambda_sub * Delta N_sub` prevents 5 real motor beats from compressing into 4 beats (eliminating false BPM plunges while leaving sparse rubato cadences free).
- **Relative Tail Applause Cutoff (`BeatTracker.py`)**: Trims post-concert applause bursts via relative inter-onset gap ratio (`_isRelativeApplauseGap`) before barline finalization.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `3` module(s) (`BeatDPTracker.py, BeatTracker.py, PickupAndCadenzaHelpers.py`)
- **Graphify Community Membership**: `Community 0`, `Community 41`, `Community 68`, `Community 165`, `Community 175`, `Community 176`, `Community 183`
- **Live AST Footprint**: `60` Graphify symbol nodes, `573` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (5)"]
    UP_engine_conductor_ChordSlotHelpers_py["ChordSlotHelpers.py (5)"]
    UP_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py (5)"]
    UP_engine_structure_FormAnalyzer_py["FormAnalyzer.py (5)"]
    UP_engine_conductor_GridGateRules_py["GridGateRules.py (4)"]
    UP_engine_conductor_TempoWaveSmoother_py["TempoWaveSmoother.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_structure_BeatDPTracker_py["BeatDPTracker.py"]
    OW_engine_structure_BeatTracker_py["BeatTracker.py"]
    OW_engine_structure_PickupAndCadenzaHelpers_py["PickupAndCadenzaHelpers.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (28)"]
    DN_engine_structure_OnsetEnvelopes_py["OnsetEnvelopes.py (11)"]
    DN_engine_structure_MeterTempoMap_py["MeterTempoMap.py (9)"]
    DN_engine_structure_ClosingCadenceAligner_py["ClosingCadenceAligner.py (3)"]
    DN_engine_structure_TempogramViterbi_py["TempogramViterbi.py (3)"]
  end
  OW_engine_structure_BeatTracker_py --> OW_engine_structure_BeatDPTracker_py
  OW_engine_structure_BeatDPTracker_py --> DN_engine_Schema_py
  UP_engine_conductor_ChordSlotHelpers_py --> OW_engine_structure_BeatTracker_py
  UP_engine_conductor_RhythmQuantizer_py --> OW_engine_structure_BeatTracker_py
  UP_engine_PipelineFrontend_py --> OW_engine_structure_BeatTracker_py
  UP_engine_structure_FormAnalyzer_py --> OW_engine_structure_BeatTracker_py
  UP_engine_conductor_GridGateRules_py --> OW_engine_structure_BeatTracker_py
  UP_engine_conductor_TempoWaveSmoother_py --> OW_engine_structure_BeatTracker_py
  OW_engine_structure_BeatTracker_py --> DN_engine_Schema_py
  OW_engine_structure_BeatTracker_py --> DN_engine_structure_OnsetEnvelopes_py
  OW_engine_structure_BeatTracker_py --> DN_engine_structure_MeterTempoMap_py
  OW_engine_structure_BeatTracker_py --> DN_engine_structure_ClosingCadenceAligner_py
  OW_engine_structure_BeatTracker_py --> DN_engine_structure_TempogramViterbi_py
  OW_engine_structure_BeatTracker_py --> OW_engine_structure_PickupAndCadenzaHelpers_py
  OW_engine_structure_BeatDPTracker_py --> OW_engine_structure_PickupAndCadenzaHelpers_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineFrontend.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/conductor/ChordSlotHelpers.py` | `5` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/RhythmQuantizer.py` | `5` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/structure/FormAnalyzer.py` | `5` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/conductor/GridGateRules.py` | `4` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/conductor/TempoWaveSmoother.py` | `4` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/coupled/GapMotifWitness.py` | `4` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `4` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/structure/__init__.py` | `4` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/synthesis/PhraseDynamics.py` | `4` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/conductor/ChordClusterMerger.py` | `3` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/VoiceSlotCleaner.py` | `3` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/coupled/DampedBeliefReinforcement.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/export/ExportDirectionMaps.py` | `3` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/structure/KeyDetector.py` | `2` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `28` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/OnsetEnvelopes.py` | `11` | [14-Hybrid-Onset-Envelopes-And-Macro-Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md) |
| `engine/structure/MeterTempoMap.py` | `9` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/ClosingCadenceAligner.py` | `3` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/TempogramViterbi.py` | `3` | [15-Unbiased-Tempogram-And-Subdivision-Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_beat_dp_tracker_unit.py` | `16` |
| `tests/test_beat_tracker_unit.py` | `16` |
| `tests/test_w3_pickup_cadenza_and_ornaments.py` | `10` |
| `tests/test_s09_5a_forensic_repairs.py` | `6` |
| `tests/test_sprint5_structural_bass_and_phaselock.py` | `6` |
| `tests/test_wp1_stateless_dual_sphere.py` | `6` |
| `tests/test_cp4d_w2_rhythm_structure.py` | `5` |
| `tests/test_cp5_1_cpu_polish.py` | `4` |
| `tests/test_wave1_t1_t4_bugfixes.py` | `4` |
| `tests/test_cp4d_w7a_rhythm_cadenza_unchord.py` | `3` |
| `tests/test_t4_meter_tempo_stabilization.py` | `3` |
| `tests/test_wave3_risk_cleansing.py` | `3` |
| `tests/test_wp3_dual_clock_bus.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/BeatDPTracker.py` | `engine.structure.BeatDPTracker` | `461` | `14` | `C41` | `165` | `3` | `0` | `0` / `18` |
| `engine/structure/BeatTracker.py` | `engine.structure.BeatTracker` | `534` | `14` | `C176` | `336` | `2` | `1` | `2` / `22` |
| `engine/structure/PickupAndCadenzaHelpers.py` | `engine.structure.PickupAndCadenzaHelpers` | `157` | `12` | `C176` | `72` | `0` | `0` | `3` / `8` |

### `engine/structure/BeatDPTracker.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MIN_BEAT_SPACING_SEC` | `L10` | `0.15` |
| `_DP_NEG_INF` | `L11` | `-1000000000.0` |
| `_DP_VALID_FLOOR` | `L12` | `-100000000.0` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_cleanSortedClusters` | internal | `L15` | `6` | `(clusters) -> list[tuple[float, list[NoteEvent]]]` | Filter Track-B advisory red notes & non-finite timestamps and sort chronologically. |
| `_downsamplePair` | internal | `L30` | `6` | `(arr, nDp, decim, mode, fillValue) -> np.ndarray` | Safely sanitize, length-pad, and decimate a 1D envelope/curve to length nDp without broadcast errors. |
| `_applyCaesuraGuard` | internal | `L54` | `4` | `(obs, segClusters, tOrigin, dpFps) -> np.ndarray` | F12 Silent-Caesura Phantom-Beat Guard: discourage phantom beats in silent dramatic pauses. |
| `_buildPhaseBonuses` | internal | `L73` | `4` | `(segDb, nDp, nPhases, downbeatWeight, decim) -> np.ndarray` | - |
| `_buildClusterCumCounts` | internal | `L90` | `5` | `(segClusters, tOrigin, nDp, dpFps) -> np.ndarray \| None` | - |
| `_computeMotorLockProfile` | internal | `L108` | `4` | `(cumCounts, tauClean, nDp) -> np.ndarray` | - |
| `_buildTransitionPenalties` | internal | `L127` | `3` | `(t, sLo, sHi, tau, nPhases, tightFast, slowMid, slowBar, prevPhaseOrder, prevCnt4, emaCnt4,...` | - |
| `_solve4stateBarPhaseDp` | internal | `L167` | `11` | `(obs, tau50, segDb100, tightness, downbeatWeight, beatsPerBar, decim, clusterCumCounts) -> l...` | Multi-phase (3/4, 4/4, etc.) bar-phase Viterbi DP supporting anacrusis initial phases. |
| `_solve1stateEllisDp` | internal | `L248` | `7` | `(obs, tau50, tightness) -> list[int]` | - |
| `_isBassSnapNote` | internal | `L283` | `3` | `(n) -> bool` | - |
| `_microSnapBeatsToClusters` | internal | `L287` | `14` | `(beatsSec, segClusters) -> list[float]` | - |
| `_resolveRegimeAttackBounds` | internal | `L318` | `3` | `(segEnv, segClusters, regimeStartSec, fps) -> tuple[float, float] \| None` | - |
| `_prepareDpObs` | internal | `L332` | `5` | `(subEnv, segClusters, tOrigin, nDp, dpFps, useGentleBase, decim) -> np.ndarray` | - |
| `_buildDpTauCurve` | internal | `L352` | `2` | `(bpmCurve, startRel, endRel, nDp, decim, dpFps, bpmMin, bpmMax) -> np.ndarray` | - |
| `_validateTrackingFps` | internal | `L372` | `4` | `(fps) -> int` | - |
| `_filterMinBeatSpacing` | internal | `L378` | `4` | `(beatsSec) -> list[float]` | - |
| `_dispatchBeatDp` | internal | `L386` | `5` | `(obs, tauDp, downbeatEnv, i0, i1, startRel, endRel, enablePhaseLock, tightness, downbeatWeig...` | - |
| `_trackBeatsTimeVaryingDp` | internal | `L411` | `12` | `(env, bpmCurve, regimeStartSec, regimeEndSec, clusters, fps, tightness, downbeatEnv, enableP...` | Time-varying Ellis / Multi-Phase Viterbi DP beat tracker along local `bpmCurve`. |

### `engine/structure/BeatTracker.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BEAT_GRID_CACHE` | `L470` | `{}` |
| `_MAX_BEAT_GRID_CACHE` | `L471` | `32` |

#### Classes & Complete Data Contracts

##### `DynamicBeatResult` (`L33`)

| Field | Type | Default |
|---|---|---|
| `beatTimesSec` | `list[float]` | `-` |
| `downbeatBeatIndices` | `list[int]` | `-` |
| `timeSigNum` | `int` | `-` |
| `timeSigDen` | `int` | `-` |
| `globalTempoBpm` | `float` | `-` |
| `tempoChanges` | `list[TempoChangeEvent]` | `-` |
| `tempoCurves` | `list[TempoCurveEvent]` | `-` |
| `regimeBoundariesSec` | `list[float]` | `-` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__post_init__` | **public** | `L43` | `5` | `() -> None` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_sanitizeBeatAudio` | internal | `L50` | `4` | `(audio, sampleRate) -> tuple[np.ndarray, int]` | - |
| `_tailRecentMedIoi` | internal | `L56` | `4` | `(orderedN, idxG) -> float` | - |
| `_isRelativeApplauseGap` | internal | `L66` | `6` | `(tailSeg, maxDur, prevEnd, gap, orderedN, idxG) -> bool` | - |
| `_findTailCutPoint` | internal | `L76` | `12` | `(orderedN, prefixMaxEnd, tailCut, strictGap) -> int \| None` | - |
| `_trimTailApplauseGlitches` | internal | `L96` | `12` | `(notes, strictGap) -> list[NoteEvent]` | Deterministic O(N) tail applause / chair-noise trimmer that preserves sustained pedals and fermata codas. |
| `_estimateFastRegimeBarPhase` | internal | `L126` | `10` | `(envDownbeat, bpmCurve, rStart, rEnd, fps) -> int` | - |
| `_tryTrackSparseClusterBeats` | internal | `L153` | `8` | `(rStart, rEnd, clusters, isFinalRegime) -> list[float] \| None` | - |
| `_trackSingleRegimeBeats` | internal | `L164` | `10` | `(rStart, rEnd, rRate, envBeat, envBass, envHarm, envDownbeat, clusters, fps, bpmMin, bpmMax,...` | - |
| `_popWeakTailBeats` | internal | `L201` | `6` | `(allBeats, floorIdx, beatsPerBar, nPop, envBeat, fps) -> None` | - |
| `_alignRegimeBoundaryBeats` | internal | `L225` | `11` | `(allBeats, newT0, envBeat, fps, beatsPerBar, prevBoundaryIdx) -> None` | - |
| `_shiftBeatsForPickupDownbeat` | internal | `L248` | `1` | `(allBeats, downbeats, regimeBoundaryBeats, tsNum) -> tuple[list[float], list[int], list[int]]` | - |
| `_extendTailBeatsToMusicalEnd` | internal | `L257` | `7` | `(allBeats, musicalNotes, durationSec) -> None` | - |
| `_stitchRegimeBeats` | internal | `L273` | `8` | `(regimes, envBeat, envBass, envHarm, envDownbeat, clusters, mono, sr, fps, bpmMin, bpmMax) -...` | - |
| `_unbiasedEnvAutocorr` | internal | `L313` | `4` | `(sig) -> np.ndarray \| None` | - |
| `_findStrongestTatumLag` | internal | `L328` | `7` | `(acBeat, loLag, maxScan) -> float \| None` | - |
| `_detectAsymmetricSevenEightTatum` | internal | `L341` | `13` | `(envBeat, envBass, fps) -> float \| None` | - |
| `_trackSevenEightTatumBeats` | internal | `L368` | `1` | `(tatumLag7, regime, envBeat, envBass, envDownbeat, clusters, fps, bpmMin, bpmMax) -> list[fl...` | - |
| `_computeTrackDurationSec` | internal | `L384` | `4` | `(mono, sr, cleanNotes) -> float` | - |
| `_emptyDynamicBeatResult` | internal | `L391` | `1` | `() -> DynamicBeatResult` | - |
| `trackDynamicBeatsAndTempo` | **public** | `L399` | `14` | `(audio, sampleRate, notes, bpmMin, bpmMax) -> DynamicBeatResult` | Gate 2 Hybrid Symbolic + Acoustic Dynamic Beat, Downbeat & Multi-Tempo Tracker. |
| `_lookupCachedBeatGrid` | internal | `L474` | `5` | `(beatTimesSec) -> list[float] \| None` | - |
| `_sanitizeBeatGridCached` | internal | `L483` | `13` | `(beatTimesSec) -> list[float]` | - |
| `_medianPositiveInterval` | internal | `L500` | `4` | `(bts, startIdx, endIdx, fallbackDt) -> float` | - |
| `mapTimeToFractionalBeat` | **public** | `L505` | `9` | `(timeSec, beatTimesSec, fallbackTempoBpm) -> float` | Map any continuous audio timestamp `timeSec` into musical beat coordinates via piecewise linear interp. |

### `engine/structure/PickupAndCadenzaHelpers.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_samplePeak` | internal | `L6` | `3` | `(env, tSec, fps, rad) -> float` | - |
| `_zNormalize` | internal | `L15` | `1` | `(arr) -> np.ndarray` | - |
| `_hasStrongPickupPeak` | internal | `L19` | `4` | `(segDb100, tau100, zeroSpan, nPhases, thresh) -> bool` | - |
| `isOpeningAnacrusisPulse` | **public** | `L32` | `5` | `(segDb100, tauClean, nPhases, decim) -> bool` | Return True when frame 0 lacks a downbeat accent while a strong downbeat lands at beat offset 1..nPhases-1. |
| `_openingRegimeEnd` | internal | `L49` | `4` | `(nBeats, phaseResetBeats, stepPeriod) -> int` | - |
| `_sampleOpeningEnvelopes` | internal | `L54` | `4` | `(beatTimes, envDeepBass, envBass, envHarm, nSample, fps) -> tuple[np.ndarray, np.ndarray, np...` | - |
| `_anacrusisPhaseWins` | internal | `L63` | `5` | `(deep, bass, harm, stepPeriod, nBars, bestP) -> tuple[float, int]` | - |
| `_passesPickupPhaseDominance` | internal | `L78` | `6` | `(deep, bass, harm, phaseDeep, stepPeriod, nBars, bestP, medDeep) -> bool` | - |
| `_applyPickupPhaseToDownbeats` | internal | `L94` | `6` | `(downbeats, bestP, regEnd, stepPeriod) -> list[int]` | - |
| `detectAnacrusisPickupDownbeats` | **public** | `L102` | `12` | `(beatTimes, downbeats, phaseResetBeats, envDeepBass, envBass, envHarm, stepPeriod, fps) -> l...` | Correct opening-regime downbeat phase when a bassless anacrusis precedes consistent strong downbeats. |
| `shiftBeatsForPickupWithMedianDt` | **public** | `L134` | `11` | `(allBeats, downbeats, regimeBoundaryBeats, tsNum) -> tuple[list[float], list[int], list[int]]` | Prepend virtual lead-in beats for an anacrusis using median opening tempo when pre-roll space exists. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [15. Unbiased Tempogram & Subdivision Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) | Next: [17. Meter, Downbeat & Cadence Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md)
