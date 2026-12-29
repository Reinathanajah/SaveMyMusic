# 33. Tempo Wave Smoother & Dual-Entity Sphere Hairpins

> Connected beat-tempo/energy wave smoothing (`TempoWaveSmoother.py`) and Dual-Entity Print/Perform hairpins (`SphereHairpinBuilder.py`).

## Connected Tempo & Energy Wave Smoothing (`TempoWaveSmoother.py`)

Raw beat-to-beat durations fluctuate slightly from micro-rubato and onset jitter. `TempoWaveSmoother.py`:
- Computes smooth, connected beat-level tempo waves (`beatTemposBpm`) while preserving **sudden tempo breakpoints** (e.g., *Lento -> Allegro* cliffs) and **sudden dynamic breakpoints** (*subito ff* / *subito p*) without blurring across structural edges.
- Maps continuous acoustic RMS envelopes through an **empirical MuseSounds Core inverse dynamics curve**, translating target dB loudness into exact MuseScore 4 dynamic steps (`ppp..fff`) and per-note playback velocity percentages so MuseSounds playback reproduces the concert recording's true macro dynamic arc.

## Dual-Entity 3D Sphere Hairpins (`SphereHairpinBuilder.py`)

Studio engraving and realistic acoustic playback have opposing needs:
- **Engraving (`Sphere_Print`, `hidden=False`)**: A performer wants clean, readable crescendo/diminuendo wedges at major phrase swells (typically `14-40` visible hairpins in a 96-bar Etude).
- **Acoustic Playback (`Sphere_Perform`, `hidden=True`)**: MuseSounds Core interpolates dynamic loudness continuously along hidden hairpins between inflection knots, eliminating blocky step-function loudness jumps between bars.

`buildDualEntitySphereHairpins` generates BOTH streams cleanly while enforcing the **strict interior dynamic invariant**: no hidden dynamic mark is ever emitted strictly inside an active `<HairPin>` span (`hidden_dyn_inside_hairpin == 0`, verified directly on `.mscx` XML inside `.mscz` archives in `tests/test_wp1_stateless_dual_sphere.py`).

## Mathematical Formulations & Smooth Tempo Waves + Manifold Hairpins

`TempoWaveSmoother.py` filters raw beat-to-beat BPM jitter `bpmRaw[b]` into a **musically readable expressive tempo curve** `bpmSmooth[b]` minimizing **second-difference curvature**:

$$
\mathbf{b}^* = \arg\min_{\mathbf{b}} \left\{ \|\mathbf{b} - \mathbf{b}_{\text{raw}}\|_2^2 + \lambda_{\text{curv}} \|D_2 \mathbf{b}\|_2^2 \right\}
$$

- **Sphere-Driven Hairpins (`SphereHairpinBuilder.py`)**: Emits `<wedge>` hairpins whenever the **radial arousal gradient** `dR/dt` on the emotional sphere sustains monotonic growth or decay for `>= 2` beats above threshold `deltaRMin`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `4` module(s) (`ExcitationCurve.py, HairpinPlaSolver.py, SphereHairpinBuilder.py, TempoWaveSmoother.py`)
- **Graphify Community Membership**: `Community 24`, `Community 93`, `Community 114`, `Community 133`, `Community 136`, `Community 176`
- **Live AST Footprint**: `99` Graphify symbol nodes, `784` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_GlobalController_py["GlobalController.py (24)"]
    UP_engine_conductor_RMSGainCalibrator_py["RMSGainCalibrator.py (12)"]
    UP_engine_conductor_PopulisConsensus_py["PopulisConsensus.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_ExcitationCurve_py["ExcitationCurve.py"]
    OW_engine_conductor_HairpinPlaSolver_py["HairpinPlaSolver.py"]
    OW_engine_conductor_SphereHairpinBuilder_py["SphereHairpinBuilder.py"]
    OW_engine_conductor_TempoWaveSmoother_py["TempoWaveSmoother.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (40)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (9)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (4)"]
    DN_engine_conductor_SymbolicLexicon_py["SymbolicLexicon.py (3)"]
    DN_engine_SchemaBase_py["SchemaBase.py (2)"]
    DN_engine_conductor_RoutingPolicy_py["RoutingPolicy.py (2)"]
  end
  OW_engine_conductor_TempoWaveSmoother_py --> OW_engine_conductor_ExcitationCurve_py
  UP_engine_conductor_GlobalController_py --> OW_engine_conductor_ExcitationCurve_py
  OW_engine_conductor_SphereHairpinBuilder_py --> OW_engine_conductor_ExcitationCurve_py
  UP_engine_conductor_RMSGainCalibrator_py --> OW_engine_conductor_ExcitationCurve_py
  OW_engine_conductor_ExcitationCurve_py --> DN_engine_Schema_py
  OW_engine_conductor_ExcitationCurve_py --> DN_engine_SchemaBase_py
  OW_engine_conductor_SphereHairpinBuilder_py --> OW_engine_conductor_HairpinPlaSolver_py
  UP_engine_conductor_GlobalController_py --> OW_engine_conductor_SphereHairpinBuilder_py
  OW_engine_conductor_SphereHairpinBuilder_py --> DN_engine_Schema_py
  OW_engine_conductor_SphereHairpinBuilder_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_conductor_SphereHairpinBuilder_py --> DN_engine_conductor_SymbolicLexicon_py
  OW_engine_conductor_SphereHairpinBuilder_py --> DN_engine_conductor_RoutingPolicy_py
  UP_engine_conductor_GlobalController_py --> OW_engine_conductor_TempoWaveSmoother_py
  UP_engine_conductor_RMSGainCalibrator_py --> OW_engine_conductor_TempoWaveSmoother_py
  OW_engine_conductor_SphereHairpinBuilder_py --> OW_engine_conductor_TempoWaveSmoother_py
  UP_engine_conductor_PopulisConsensus_py --> OW_engine_conductor_TempoWaveSmoother_py
  OW_engine_conductor_TempoWaveSmoother_py --> DN_engine_Schema_py
  OW_engine_conductor_TempoWaveSmoother_py --> DN_engine_structure_BeatTracker_py
  OW_engine_conductor_TempoWaveSmoother_py --> DN_engine_conductor_RoutingPolicy_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/GlobalController.py` | `24` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/RMSGainCalibrator.py` | `12` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/PopulisConsensus.py` | `3` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `40` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BarGridSSOT.py` | `9` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/BeatTracker.py` | `4` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/conductor/SymbolicLexicon.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/SchemaBase.py` | `2` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/conductor/RoutingPolicy.py` | `2` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_sphere_hairpin_builder_unit.py` | `23` |
| `tests/test_cp4d_w3_dynamics_hairpins_lexicon.py` | `18` |
| `tests/test_tempo_wave_smoother_unit.py` | `18` |
| `tests/test_hairpin_pla_and_excitation_unit.py` | `11` |
| `tests/test_cp4d_w7b_dynamics_spelling_clefs_hand.py` | `6` |
| `tests/test_cp4d_w8_tuplet_unchord_and_acl_hairpin.py` | `6` |
| `tests/test_cp4d_w2_rhythm_structure.py` | `3` |
| `tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py` | `3` |
| `tests/test_cp5_1_cpu_polish.py` | `3` |
| `tests/test_pre_t5b_blok1_blok2.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_s12_coupled_graph_runner.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_wave3_risk_cleansing.py` | `3` |
| `tests/test_cpu_trainer_bugfixes.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/ExcitationCurve.py` | `engine.conductor.ExcitationCurve` | `444` | `15` | `C136` | `183` | `2` | `0` | `2` / `19` |
| `engine/conductor/HairpinPlaSolver.py` | `engine.conductor.HairpinPlaSolver` | `518` | `14` | `C93` | `152` | `0` | `1` | `5` / `16` |
| `engine/conductor/SphereHairpinBuilder.py` | `engine.conductor.SphereHairpinBuilder` | `547` | `14` | `C24` | `237` | `2` | `0` | `3` / `26` |
| `engine/conductor/TempoWaveSmoother.py` | `engine.conductor.TempoWaveSmoother` | `520` | `15` | `C114` | `212` | `0` | `0` | `1` / `22` |

### `engine/conductor/ExcitationCurve.py`

> Plane-1 beat acoustic RMS, physical string-decay polyphony, and 7-symbol transient detector.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_VELOCITY_POWER_EXP` | `L11` | `1.3` |
| `_CHORD_CLUSTER_TOL_SEC` | `L12` | `0.035` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_extractSustainSpans` | internal | `L15` | `11` | `(pedals) -> tuple[np.ndarray, np.ndarray]` | - |
| `_validateBeatSpans` | internal | `L34` | `7` | `(beatSpans) -> tuple[np.ndarray, np.ndarray]` | - |
| `_extendOffsetBySustain` | internal | `L44` | `4` | `(onT, offT, pedStarts, pedEnds) -> float` | - |
| `_estimateBeatEffectivePolyphony` | internal | `L53` | `11` | `(notes, pedals, beatSpans) -> tuple[np.ndarray, np.ndarray]` | - |
| `_smoothSegmentArray` | internal | `L89` | `12` | `(arr, cuts, sigma) -> np.ndarray` | - |
| `_toMonoAudio` | internal | `L105` | `8` | `(audio) -> np.ndarray` | - |
| `_measureBeatSpansAndRms` | internal | `L118` | `14` | `(audio, sampleRate, bts, durationSec, tempoBpm, nBeats) -> tuple[list[tuple[float, float]],...` | - |
| `_pitchDecayTauSec` | internal | `L155` | `4` | `(midiPitch, hallRt60Sec) -> float` | - |
| `_meanDecayIntegral` | internal | `L163` | `2` | `(tA, tB, onT, tau) -> float` | - |
| `_computePhysicalPolyphony` | internal | `L170` | `11` | `(notes, pedals, beatSpans, hallRt60Sec) -> tuple[np.ndarray, np.ndarray]` | - |
| `_beatOnsetMask` | internal | `L220` | `10` | `(notes, beatSpans) -> np.ndarray` | - |
| `computeDeconfoundedExcitationCurve` | **public** | `L237` | `5` | `(notes, pedals, beatSpans, smoothBeatRmsDb, breakBeats, sigmaBeats, hallRt60Sec) -> tuple[np...` | Plane-1 continuous de-confounded excitation curve `L_dyn(b) = E_audio(b) - 10 log10(max(floor, N_phys(b)))`. |
| `_segmentRmsDb` | internal | `L262` | `4` | `(mono, sr, t0, t1) -> float` | - |
| `_collectBeatChordClusters` | internal | `L273` | `13` | `(notes, beatSpans) -> tuple[list[tuple[float, int, int, float] \| None], list[list[int]]]` | - |
| `_measureClusterImpulse` | internal | `L304` | `4` | `(k, cluster, mono, sampleRate, beatSpans, beatRms) -> tuple[float, float, float, float]` | - |
| `_classifyDropTransient` | internal | `L326` | `5` | `(impDb, zImp, isOffBeat) -> str` | - |
| `_classifyTransientMark` | internal | `L332` | `15` | `(impDb, zImp, maxVelK, isDrop, isOffBeat, chordSize, maxDurSec, spb) -> str` | - |
| `_measureAllBeatImpulses` | internal | `L355` | `5` | `(clusters, mono, sampleRate, beatSpans, beatRms) -> tuple[dict[int, tuple[float, float, floa...` | - |
| `_evaluateTransientCandidate` | internal | `L375` | `13` | `(k, cl, stat, beatStartSec, beatVels, medImp, madImp, velP85, globalMedVel, leadInstrumentId...` | - |
| `_validateTransientInputs` | internal | `L402` | `6` | `(notes, audio, sampleRate, beatSpans, leadInstrumentId) -> np.ndarray \| None` | - |
| `detectTransientSpikes` | **public** | `L411` | `12` | `(notes, audio, sampleRate, beatSpans, leadInstrumentId, cooldownBeats) -> list[TransientDyna...` | Per-chord-cluster beat-relative local-MAD 7-symbol transient impulse detector. |

### `engine/conductor/HairpinPlaSolver.py`

> Plane-2 3-Law Gradual Hairpin Solver: Phrase Cutting, Exact PAVA, Persistence & Half-Open PLA DP.

#### Classes & Complete Data Contracts

##### `PlaSegment` (`L12`)

| Field | Type | Default |
|---|---|---|
| `startBeat` | `int` | `-` |
| `endBeat` | `int` | `-` |
| `regime` | `Literal['P', 'R']` | `-` |
| `startRank` | `int` | `-` |
| `endRank` | `int` | `-` |
| `deltaDb` | `float` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_estimateNoiseSigma` | internal | `L21` | `5` | `(arr, act) -> float` | - |
| `_pavaIsotonic` | internal | `L29` | `7` | `(y, w, increasing) -> np.ndarray` | - |
| `_stepUndecidedTrend` | internal | `L53` | `7` | `(i, v, m, deltaProm, minIdx, minVal, maxIdx, maxVal, inflections) -> tuple[int, int, float,...` | - |
| `_findPersistentInflections` | internal | `L79` | `13` | `(ySeg, deltaProm) -> list[int]` | - |
| `_collectActivePhraseSpans` | internal | `L110` | `11` | `(n, act, breakBeats) -> list[tuple[int, int]]` | - |
| `_buildMonotoneSubPhrases` | internal | `L132` | `4` | `(arr, act, wAll, breakBeats, sigmaEps) -> list[tuple[int, int, np.ndarray, np.ndarray]]` | - |
| `_buildPrefixSums` | internal | `L158` | `1` | `(y, w) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]` | - |
| `_linearSseO1` | internal | `L170` | `6` | `(s, e, y0, y1, prefixes, includeEnd) -> float` | - |
| `_tryRampTransitions` | internal | `L205` | `6` | `(s, e, m, r0, baseCost, rawDelta, levelDbs, prefixes, lambdaRamp, minSlopeDbPerBeat, dp, bac...` | - |
| `_reconstructPlaSegments` | internal | `L234` | `3` | `(ySeg, segOffset, endR, back) -> list[PlaSegment]` | - |
| `_solveSingleSegmentPla` | internal | `L259` | `10` | `(ySeg, wSeg, levelDbs, segOffset, maxSpan, lambdaPlateau, lambdaRamp, minSlopeDbPerBeat, min...` | - |
| `solvePlane2HairpinPlaDp` | **public** | `L302` | `8` | `(lDyn, hasNotes, levelDbs, breakBeats, maxSpan, lambdaPlateau, lambdaRamp, minSlopeDbPerBeat...` | 3-Law Gradual PLA DP: phrase cut (`B_sudden\\|B_rest\\|B_inflection`), PAVA, noise-adaptive BIC, half-open SSE. |
| `extractContinuousPavaRamps` | **public** | `L338` | `14` | `(lDyn, hasNotes, breakBeats, minDeltaDb, minSpan) -> list[tuple[int, int, int, float]]` | Extract all monotonic continuous ramps `(startBeat, endBeat, sgn, signedDeltaDb)` via PAVA + persistence. |
| `_canExtendStartToKnot` | internal | `L376` | `9` | `(cand, k0, k1, sgn, prevEnd, idxs, hasNotes, breakBeats, maxBeats) -> bool` | - |
| `_canExtendEndToKnot` | internal | `L389` | `6` | `(k0, k1, candEnd, sgn, nextStart, idxs, hasNotes, breakBeats, maxBeats) -> bool` | - |
| `snapRampStartsToDynamicKnots` | **public** | `L400` | `12` | `(ramps, idxs, hasNotes, breakBeats, knotBeats, printedChangeBeats, maxExtendBeats, maxVisibl...` | Snap ramp starts/ends cleanly onto adjacent dynamic knots so hairpins form an ACL network. |
| `_isSubitoCliffTransition` | internal | `L429` | `6` | `(k, sgn, curveDb, hasNotes, breakBeats) -> bool` | - |
| `_findAclBridgeStart` | internal | `L441` | `9` | `(k, sgn, idxs, hasNotes, breakBeats, knotBeats, occFloor, maxBridgeBeats) -> int` | - |
| `_tryBuildAclBridgeAtBeat` | internal | `L460` | `12` | `(k, idxs, curveDb, hasNotes, breakBeats, printedChangeBeats, knotBeats, existing) -> tuple[i...` | - |
| `bridgeDynamicTransitionsAcl` | **public** | `L480` | `6` | `(ramps, idxs, curveDb, hasNotes, breakBeats, printedChangeBeats, knotBeats, baroqueW) -> tup...` | Ensure every non-subito dynamic rung transition is bridged by a monotonic hairpin into target beat `k`. |
| `applyAclRampCoupling` | **public** | `L504` | `4` | `(ramps, idxs, curveDb, hasNotes, breakBeats, printedChangeBeats, baroqueW, maxVisibleBeats,...` | Snap extracted ramps onto dynamic knots and insert hidden ACL bridges for unbridged gradual transitions. |

### `engine/conductor/SphereHairpinBuilder.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MAX_VISIBLE_WEDGE_BEATS` | `L21` | `10` |
| `_BAROQUE_DNA_KEYS` | `L22` | `('bach', 'baroque', 'handel', 'scarlatti', 'vivaldi')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_baroqueDnaWeight` | internal | `L25` | `6` | `(softDnaSummary) -> float` | - |
| `_buildRampSubSegments` | internal | `L36` | `10` | `(nBeats, breakBeats, printedChangeBeats) -> list[tuple[int, int]]` | - |
| `_extendMonotonicRamp` | internal | `L54` | `7` | `(idxs, kChg, p, bIncl, sgn, maxSpan, maxLookahead) -> int` | - |
| `_pickFohRampStart` | internal | `L77` | `9` | `(kChg, kEnd, loBound, sgn, eDb) -> int` | - |
| `_extractRawRamps` | internal | `L91` | `11` | `(idxs, eDb, subSegments, printedChangeBeats) -> list[tuple[int, int, int, float, bool]]` | - |
| `_chooseGouldSplitBeat` | internal | `L116` | `14` | `(cur, k1, sgn, idxs, printedChangeBeats, bpb, maxBeats) -> int` | - |
| `_decomposeGouldLongRamps` | internal | `L132` | `9` | `(ramps, idxs, curveDb, printedChangeBeats, bpb, maxBeats) -> list[tuple[int, int, int, float...` | - |
| `_isVisibleRampEligible` | internal | `L159` | `10` | `(dRungs, spanB, dRms, endsPrinted, baroqueW) -> bool` | - |
| `_conflictsWithVisible` | internal | `L170` | `11` | `(k0, k1, sgn, chosenSpans) -> bool` | - |
| `_selectVisiblePrintRamps` | internal | `L182` | `8` | `(rawRamps, idxs, nBeats, bpb, baroqueW, hiddenOnlyKeys) -> set[int]` | - |
| `_materializeSphereHairpins` | internal | `L203` | `10` | `(rawRamps, chosenVis, beatPlaybackDynamics, beatSpans, leadInstrumentId, nBeats) -> tuple[li...` | - |
| `_pruneOscillatingRamps` | internal | `L240` | `9` | `(ramps) -> list[tuple[int, int, int, float, bool]]` | - |
| `_mergePlaAndPavaRamps` | internal | `L258` | `13` | `(plaSegs, pavaRamps, idxs, printedChangeBeats, minDeltaDb) -> list[tuple[int, int, int, floa...` | - |
| `_extractPlaRawRamps` | internal | `L280` | `6` | `(excCurveLDyn, hasNotes, idxs, breakBeats, printedChangeBeats, bpb, baroqueW) -> list[tuple[...` | - |
| `_trimSilentRampEdges` | internal | `L307` | `9` | `(ramps, hasNotes, printedChangeBeats) -> list[tuple[int, int, int, float, bool]]` | - |
| `buildDualEntitySphereHairpins` | **public** | `L327` | `14` | `(beatPlaybackDynamics, beatSpans, smoothBeatRmsDb, printedBarDyns, suddenBeats, suddenBars,...` | Dual-Entity 3-Law Gradual Hairpin Synthesizer (`Sphere_Print <= 10 beats` + `Sphere_Perform` hidden). |
| `_updateEarliestBarDyn` | internal | `L374` | `3` | `(slots, mI, onsetSec, dynamic) -> None` | - |
| `_extractPrintedBarDyns` | internal | `L380` | `12` | `(graph, preset, leadId, nBars, beatsPerBar) -> list[str]` | - |
| `_extractSyncBreakpoints` | internal | `L405` | `9` | `(gcRep, nBeats) -> tuple[set[int], set[int]]` | - |
| `_updateSyncReportCounts` | internal | `L411` | `7` | `(gcRep, nPrint, nPerf, nKnots) -> None` | - |
| `_twoStaffPair` | internal | `L424` | `5` | `(ids) -> tuple[str, str] \| None` | - |
| `_selectSyncLeadInstrument` | internal | `L434` | `10` | `(preset, graph) -> str \| None` | - |
| `syncDualEntitySphereHairpins` | **public** | `L450` | `10` | `(graph, audio, preset, sampleRate) -> CandidateNoteGraph` | Re-synchronize `Sphere_Print` + `Sphere_Perform` hairpins & multi-bar `cresc.`/`dim.` after RMS calibration. |
| `_mapSecToBeatIdx` | internal | `L485` | `2` | `(sec, btsArr, tempoBpm, nB) -> int` | - |
| `_isHairpinMonotonic` | internal | `L491` | `10` | `(wedgeType, ranks, allowFlat) -> bool` | - |
| `_windowPrintedRanks` | internal | `L502` | `3` | `(notes, tLo, tHi, lvlRank, mfIdx) -> list[int]` | - |
| `_isVisiblePrintedConsistent` | internal | `L506` | `11` | `(hp, graph, lvlRank, mfIdx) -> bool` | - |
| `_applyReconciledHairpins` | internal | `L518` | `8` | `(graph, reconciled) -> CandidateNoteGraph` | - |
| `reconcileHairpinsToCalibratedDynamics` | **public** | `L531` | `9` | `(graph) -> CandidateNoteGraph` | Drop hairpins contradicting calibrated knot/printed dynamics while preserving sub-rung hidden ramps. |

### `engine/conductor/TempoWaveSmoother.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_noteBarIndex` | internal | `L25` | `4` | `(onsetSec, beatTimesSec, tempoBpm, beatsPerBar) -> int` | Return 1-based measure number for `onsetSec`. |
| `_addBarCut` | internal | `L41` | `3` | `(barIdx, bpb, nBeats, nBars, suddenBeats, suddenBars) -> None` | - |
| `_addFormMarkerBreakpoints` | internal | `L48` | `9` | `(formMarkers, beatsPerBar, nBeats, nBars, suddenBeats, suddenBars) -> None` | - |
| `_addTempoCliffBreakpoints` | internal | `L72` | `11` | `(beatBpms, beatsPerBar, nBars, suddenBeats, suddenBars) -> None` | - |
| `_addRegimeBoundaryBreakpoints` | internal | `L101` | `8` | `(regimeBoundariesSec, beatTimesSec, tempoBpm, beatsPerBar, nBeats, nBars, suddenBeats, sudde...` | R14: Honor BeatTracker macro regime boundaries so tempo smoothing never blurs rubato transitions. |
| `_detectIntentionalBreakpoints` | internal | `L128` | `10` | `(beatBpms, barRmsDb, barPeakVel, beatsPerBar, formMarkers, regimeBoundariesSec, beatTimesSec...` | Identify genuine performer-intended sudden discontinuities (never blurred by Sphere wave). |
| `_meanNonBreakTempoJitter` | internal | `L162` | `6` | `(arr, suddenBeats, fermataBeatIndices) -> float` | - |
| `_conserveSegmentTempoDuration` | internal | `L175` | `5` | `(segRaw, segSm) -> np.ndarray` | - |
| `_smoothConnectedTempoWave` | internal | `L186` | `15` | `(rawBpms, suddenBeats, fermataBeatIndices, sigmaBeats) -> tuple[list[float], float, float, f...` | Smooth per-beat tempo trajectory per segment while conserving segment wall-clock duration in [15, 240] BPM. |
| `_smoothConnectedEnergyWave` | internal | `L229` | `12` | `(beatRmsDb, suddenBeats, suddenBars, beatsPerBar, sigmaBeats) -> np.ndarray` | Piecewise-C^1 connected loudness wave across beats, preserving sharp subito contrasts. |
| `_printedRankBoundsForBeat` | internal | `L259` | `4` | `(beatIdx, beatsPerBar, printedBarDyns, levels, maxDelta) -> tuple[int, int]` | Symmetric timbral ceiling guard clamping hidden rank to `[printedBarRank - maxDelta, printedBarRank + maxDelta]`. |
| `_isPrintedBarTransition` | internal | `L277` | `5` | `(k, bpb, printedBarDyns) -> bool` | - |
| `_stepSingleInverseBeat` | internal | `L284` | `7` | `(k, curIdx, bestIdx, req1noteDb, levelDbs, loB, hiB, isBreak, seenActive, lastChgBeat, effHy...` | - |
| `_printedBarAnchorIdx` | internal | `L308` | `6` | `(k, bpb, printedBarDyns, levels) -> int \| None` | - |
| `_stepInverseBeatDynamics` | internal | `L321` | `10` | `(hasNotes, smoothBeatRmsDb, boostDb, breakBeats, levelDbs, climaxTotalSynDb, liveP95Db, hyst...` | - |
| `_resolveUnifiedClimaxAnchorDb` | internal | `L368` | `3` | `(liveP95Db, table, printedBarDyns) -> float` | - |
| `solveMusesoundsInverseBeatDynamics` | **public** | `L380` | `9` | `(notes, pedals, beatSpans, smoothBeatRmsDb, suddenBeats, suddenBars, beatsPerBar, primaryArc...` | Unified Plane-1 MuseSounds Inverse Transfer Solver (`<dynamics print-object="no">`). |
| `_barCombinedRank` | internal | `L417` | `5` | `(rmsN, velN, noteCount, mI, nBars, maxRank) -> float` | - |
| `_smoothBarRankTrajectory` | internal | `L423` | `9` | `(rawRanks, activeMask, suddenBars, nBars) -> np.ndarray` | - |
| `_computeRawPrintedRanks` | internal | `L434` | `11` | `(nBars, barRmsDb, barPeakVel, barNoteCounts, suddenBars) -> tuple[np.ndarray, np.ndarray]` | - |
| `_shouldStepPrintedDynamic` | internal | `L474` | `9` | `(mI, curRank, tgt, barsSince, isSudden, nxtConfirms, minHoldBars) -> bool` | - |
| `_roundRank` | internal | `L486` | `1` | `(val, maxRank) -> int` | - |
| `_solveGlobalPrintedDynamics` | internal | `L490` | `10` | `(nBars, barRmsDb, barPeakVel, barNoteCounts, suddenBars, minHoldBars) -> tuple[list[str], int]` | Generalized Urtext Global Printed Dynamics Solver (8-level ppp..fff + subito + last-bar support). |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [32. GlobalController Routing Policy](32-GlobalController-Routing-Policy.md) | Next: [34. Populis Consensus & RMS Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md)
