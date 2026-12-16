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
- **Owned Tree Nodes**: `2` module(s) (`SphereHairpinBuilder.py, TempoWaveSmoother.py`)
- **Graphify Community Membership**: `Community 35`, `Community 44`, `Community 50`, `Community 96`
- **Live AST Footprint**: `30` Graphify symbol nodes, `226` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_GlobalController_py["GlobalController.py (22)"]
    UP_engine_conductor_RMSGainCalibrator_py["RMSGainCalibrator.py (9)"]
    UP_engine_conductor_PopulisConsensus_py["PopulisConsensus.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_SphereHairpinBuilder_py["SphereHairpinBuilder.py"]
    OW_engine_conductor_TempoWaveSmoother_py["TempoWaveSmoother.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (16)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (7)"]
    DN_engine_conductor_RoutingPolicy_py["RoutingPolicy.py (2)"]
  end
  UP_engine_conductor_GlobalController_py --> OW_engine_conductor_SphereHairpinBuilder_py
  OW_engine_conductor_SphereHairpinBuilder_py --> DN_engine_Schema_py
  OW_engine_conductor_SphereHairpinBuilder_py --> DN_engine_structure_BeatTracker_py
  OW_engine_conductor_SphereHairpinBuilder_py --> DN_engine_conductor_RoutingPolicy_py
  UP_engine_conductor_GlobalController_py --> OW_engine_conductor_TempoWaveSmoother_py
  UP_engine_conductor_RMSGainCalibrator_py --> OW_engine_conductor_TempoWaveSmoother_py
  OW_engine_conductor_SphereHairpinBuilder_py --> OW_engine_conductor_TempoWaveSmoother_py
  UP_engine_conductor_PopulisConsensus_py --> OW_engine_conductor_TempoWaveSmoother_py
  OW_engine_conductor_TempoWaveSmoother_py --> DN_engine_structure_BeatTracker_py
  OW_engine_conductor_TempoWaveSmoother_py --> DN_engine_Schema_py
  OW_engine_conductor_TempoWaveSmoother_py --> DN_engine_conductor_RoutingPolicy_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/GlobalController.py` | `22` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/RMSGainCalibrator.py` | `9` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/PopulisConsensus.py` | `3` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `16` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BeatTracker.py` | `7` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/conductor/RoutingPolicy.py` | `2` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_s12_coupled_graph_runner.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/SphereHairpinBuilder.py` | `engine.conductor.SphereHairpinBuilder` | `314` | `14` | `C96` | `86` | `0` | `0` | `3` / `9` |
| `engine/conductor/TempoWaveSmoother.py` | `engine.conductor.TempoWaveSmoother` | `431` | `13` | `C44` | `140` | `0` | `0` | `1` / `15` |

### `engine/conductor/SphereHairpinBuilder.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_buildRampSubSegments` | internal | `L13` | `8` | `(nBeats, breakBeats, printedChangeBeats) -> list[tuple[int, int]]` | - |
| `_extendMonotonicRamp` | internal | `L34` | `7` | `(idxs, kChg, p, bIncl, sgn) -> int` | - |
| `_pickFohRampStart` | internal | `L51` | `5` | `(kChg, kEnd, loBound, sgn, eDb) -> int` | - |
| `_extractRawRamps` | internal | `L69` | `9` | `(idxs, eDb, subSegments, printedChangeBeats) -> list[tuple[int, int, int, float, bool]]` | - |
| `_isVisibleRampEligible` | internal | `L96` | `6` | `(dRungs, spanB, dRms, endsPrinted) -> bool` | - |
| `_selectVisiblePrintRamps` | internal | `L102` | `9` | `(rawRamps, idxs, nBeats, bpb) -> set[int]` | - |
| `_materializeSphereHairpins` | internal | `L128` | `8` | `(rawRamps, chosenVis, beatPlaybackDynamics, beatSpans, leadInstrumentId, nBeats) -> tuple[li...` | - |
| `buildDualEntitySphereHairpins` | **public** | `L169` | `12` | `(beatPlaybackDynamics, beatSpans, smoothBeatRmsDb, printedBarDyns, suddenBeats, suddenBars,...` | WP1 Dual-Entity 3D Sphere (`Sphere_Print` + `Sphere_Perform`) Hairpin & Knot Synthesizer. |
| `_measureBeatSpansAndRms` | internal | `L205` | `10` | `(audio, sampleRate, bts, durationSec, tempoBpm, nBeats) -> tuple[list[tuple[float, float]],...` | - |
| `_extractPrintedBarDyns` | internal | `L233` | `9` | `(graph, preset, leadId, nBars, beatsPerBar) -> list[str]` | - |
| `syncDualEntitySphereHairpins` | **public** | `L256` | `11` | `(graph, audio, preset, sampleRate) -> CandidateNoteGraph` | Re-synchronize `Sphere_Print` + `Sphere_Perform` hairpins after F25 RMS calibration. |
| `reconcileHairpinsToCalibratedDynamics` | **public** | `L294` | `14` | `(graph) -> CandidateNoteGraph` | Drop hairpins contradicting calibrated knot dynamics and refresh surviving hairpin labels. |

### `engine/conductor/TempoWaveSmoother.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_noteBarIndex` | internal | `L19` | `2` | `(onsetSec, beatTimesSec, tempoBpm, beatsPerBar) -> int` | Return 1-based measure number for `onsetSec`. |
| `_addFormMarkerBreakpoints` | internal | `L33` | `9` | `(formMarkers, beatsPerBar, nBeats, nBars, suddenBeats, suddenBars) -> None` | - |
| `_addTempoCliffBreakpoints` | internal | `L56` | `6` | `(beatBpms, beatsPerBar, nBars, suddenBeats, suddenBars) -> None` | - |
| `_addRegimeBoundaryBreakpoints` | internal | `L79` | `7` | `(regimeBoundariesSec, beatTimesSec, tempoBpm, beatsPerBar, nBeats, nBars, suddenBeats, sudde...` | R14: Honor BeatTracker macro regime boundaries so tempo smoothing never blurs rubato transitions. |
| `_detectIntentionalBreakpoints` | internal | `L104` | `5` | `(beatBpms, barRmsDb, barPeakVel, beatsPerBar, formMarkers, regimeBoundariesSec, beatTimesSec...` | Identify genuine performer-intended sudden discontinuities (never blurred by Sphere wave). |
| `_meanNonBreakTempoJitter` | internal | `L134` | `6` | `(arr, suddenBeats, fermataBeatIndices) -> float` | - |
| `_smoothConnectedTempoWave` | internal | `L147` | `13` | `(rawBpms, suddenBeats, fermataBeatIndices, sigmaBeats) -> tuple[list[float], float, float, f...` | Smooth per-beat tempo trajectory into a piecewise-C^1 connected wave inside every continuous phrase segment bounded by `sudden_beats`, wh... |
| `_smoothConnectedEnergyWave` | internal | `L193` | `8` | `(beatRmsDb, suddenBeats, suddenBars, beatsPerBar, sigmaBeats) -> np.ndarray` | Piecewise-C^1 connected loudness wave across beats, preserving sharp subito contrasts. |
| `_estimateBeatEffectivePolyphony` | internal | `L217` | `13` | `(notes, pedals, beatSpans) -> tuple[np.ndarray, np.ndarray]` | - |
| `_smoothSegmentArray` | internal | `L244` | `3` | `(arr, cuts, sigma) -> np.ndarray` | - |
| `_printedRankBoundsForBeat` | internal | `L253` | `4` | `(beatIdx, beatsPerBar, printedBarDyns, levels) -> tuple[int, int]` | FIX-05 Hard Timbral Ceiling Guard: clamp hidden rank to `[printedBarRank - 1, printedBarRank + 2]`. |
| `_stepInverseBeatDynamics` | internal | `L269` | `10` | `(hasNotes, smoothBeatRmsDb, boostDb, breakBeats, levelDbs, climaxTotalSynDb, liveP95Db, hyst...` | - |
| `solveMusesoundsInverseBeatDynamics` | **public** | `L308` | `9` | `(notes, pedals, beatSpans, smoothBeatRmsDb, suddenBeats, suddenBars, beatsPerBar, primaryArc...` | Sprint 2 + FIX-05 Empirical MuseSounds Inverse Transfer Solver (`<dynamics print-object="no">`). |
| `_computeRawPrintedRanks` | internal | `L349` | `12` | `(nBars, barRmsDb, barPeakVel, barNoteCounts, suddenBars) -> tuple[np.ndarray, np.ndarray]` | - |
| `_shouldStepPrintedDynamic` | internal | `L383` | `10` | `(mI, curRank, tgt, barsSince, isSudden, nxtConfirms, minHoldBars) -> bool` | - |
| `_solveGlobalPrintedDynamics` | internal | `L400` | `8` | `(nBars, barRmsDb, barPeakVel, barNoteCounts, suddenBars, minHoldBars) -> tuple[list[str], int]` | Generalized Urtext Global Printed Dynamics Solver (4-bar hysteresis + subito + sparse-climax protection). |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [32. GlobalController Routing Policy](32-GlobalController-Routing-Policy.md) | Next: [34. Populis Consensus & RMS Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md)
