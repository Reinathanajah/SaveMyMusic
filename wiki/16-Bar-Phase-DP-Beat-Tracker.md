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

## Mathematical Formulations & Bar-Phase Rubato Beat DP

`BeatDPTracker.py` and `BeatTracker.py` solve **Ellis-style dynamic programming with phase-locked bar priors**, maximizing cumulative **onset alignment** minus **quadratic log-period rubato penalty** relative to the local target beat period `tauStar(t)`:

$$
V(t) = O_{\text{hyb}}[t] + \max_{\tau \in [\tau_{\min}, \tau_{\max}]} \left\{ V(t - \tau) - \alpha_{\text{rubato}} \left( \ln \frac{\tau}{\tau^*(t)} \right)^2 + \beta_{\text{phase}} \Phi_{\text{bar}}(t) \right\}
$$

- **Structural Bass Phase-Lock**: Low-register bass attacks (`midiPitch <= 52`) inject positive **downbeat phase bonus** `Phi_bar(t)` so expressive concert rubato (Kissin / Volodos) stays phase-locked to authentic barlines.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `2` module(s) (`BeatDPTracker.py, BeatTracker.py`)
- **Graphify Community Membership**: `Community 0`, `Community 9`, `Community 59`, `Community 118`
- **Live AST Footprint**: `19` Graphify symbol nodes, `238` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_structure_FormAnalyzer_py["FormAnalyzer.py (6)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (5)"]
    UP_engine_conductor_ChordSlotHelpers_py["ChordSlotHelpers.py (5)"]
    UP_engine_conductor_TempoWaveSmoother_py["TempoWaveSmoother.py (4)"]
    UP_engine_structure___init___py["__init__.py (4)"]
    UP_engine_synthesis_PhraseDynamics_py["PhraseDynamics.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_structure_BeatDPTracker_py["BeatDPTracker.py"]
    OW_engine_structure_BeatTracker_py["BeatTracker.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (19)"]
    DN_engine_structure_OnsetEnvelopes_py["OnsetEnvelopes.py (10)"]
    DN_engine_structure_MeterTempoMap_py["MeterTempoMap.py (7)"]
    DN_engine_structure_TempogramViterbi_py["TempogramViterbi.py (3)"]
  end
  OW_engine_structure_BeatTracker_py --> OW_engine_structure_BeatDPTracker_py
  OW_engine_structure_BeatDPTracker_py --> DN_engine_Schema_py
  UP_engine_structure_FormAnalyzer_py --> OW_engine_structure_BeatTracker_py
  UP_engine_conductor_ChordSlotHelpers_py --> OW_engine_structure_BeatTracker_py
  UP_engine_PipelineFrontend_py --> OW_engine_structure_BeatTracker_py
  UP_engine_conductor_TempoWaveSmoother_py --> OW_engine_structure_BeatTracker_py
  UP_engine_synthesis_PhraseDynamics_py --> OW_engine_structure_BeatTracker_py
  UP_engine_structure___init___py --> OW_engine_structure_BeatTracker_py
  OW_engine_structure_BeatTracker_py --> DN_engine_Schema_py
  OW_engine_structure_BeatTracker_py --> DN_engine_structure_OnsetEnvelopes_py
  OW_engine_structure_BeatTracker_py --> DN_engine_structure_MeterTempoMap_py
  OW_engine_structure_BeatTracker_py --> DN_engine_structure_TempogramViterbi_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/structure/FormAnalyzer.py` | `6` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/PipelineFrontend.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/conductor/ChordSlotHelpers.py` | `5` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/TempoWaveSmoother.py` | `4` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/structure/__init__.py` | `4` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/synthesis/PhraseDynamics.py` | `4` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/conductor/GridViterbiDP.py` | `3` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/conductor/RhythmQuantizer.py` | `3` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/SphereHairpinBuilder.py` | `3` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/VoiceSlotCleaner.py` | `3` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/coupled/DampedBeliefReinforcement.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/GapMotifWitness.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/DNABridge.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/export/ExportDirectionMaps.py` | `3` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/structure/KeyDetector.py` | `2` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `19` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/OnsetEnvelopes.py` | `10` | [14-Hybrid-Onset-Envelopes-And-Macro-Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md) |
| `engine/structure/MeterTempoMap.py` | `7` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/TempogramViterbi.py` | `3` | [15-Unbiased-Tempogram-And-Subdivision-Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_sprint5_structural_bass_and_phaselock.py` | `7` |
| `tests/test_s09_5a_forensic_repairs.py` | `6` |
| `tests/test_gate2_dynamic_tempo.py` | `5` |
| `tests/test_gate3_quantizer_engraving.py` | `3` |
| `tests/test_unit1d_gate2_exact_96bars.py` | `3` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `3` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `3` |
| `tests/test_wp1_stateless_dual_sphere.py` | `3` |
| `tests/test_wp3_dual_clock_bus.py` | `3` |
| `tests/test_all_features_and_byok_isolated.py` | `2` |
| `tests/test_gate4_piano_e2e.py` | `2` |
| `tests/test_gate5_neural_orchestra.py` | `2` |
| `tests/test_transition_step2_forensic_fixes.py` | `2` |
| `tests/test_transition_step3_sphere_and_musescore_adapter.py` | `2` |
| `tests/test_transition_step4_eigen_newton_byok.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/BeatDPTracker.py` | `engine.structure.BeatDPTracker` | `219` | `15` | `C59` | `60` | `0` | `0` | `0` / `8` |
| `engine/structure/BeatTracker.py` | `engine.structure.BeatTracker` | `232` | `15` | `C59` | `178` | `0` | `1` | `2` / `5` |

### `engine/structure/BeatDPTracker.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_applyCaesuraGuard` | internal | `L8` | `3` | `(obs, segClusters, tOrigin, dpFps) -> np.ndarray` | F12 Silent-Caesura Phantom-Beat Guard: discourage phantom beats in silent dramatic pauses. |
| `_solve4stateBarPhaseDp` | internal | `L26` | `6` | `(obs, tau50, segDb100, tightness, downbeatWeight) -> list[int]` | - |
| `_solve1stateEllisDp` | internal | `L82` | `6` | `(obs, tau50, tightness) -> list[int]` | - |
| `_isBassSnapNote` | internal | `L110` | `3` | `(n) -> bool` | - |
| `_microSnapBeatsToClusters` | internal | `L114` | `13` | `(beatsSec, segClusters) -> list[float]` | - |
| `_resolveRegimeAttackBounds` | internal | `L141` | `3` | `(segEnv100, segClusters, regimeStartSec, fps) -> tuple[float, float] \| None` | - |
| `_prepareDpObs` | internal | `L155` | `4` | `(subEnv, segClusters, tOrigin, nDp, dpFps, useGentleBase) -> np.ndarray` | - |
| `_trackBeatsTimeVaryingDp` | internal | `L172` | `15` | `(env, bpmCurve, regimeStartSec, regimeEndSec, clusters, fps, tightness, downbeatEnv, enableP...` | Time-varying Ellis / 4-State Bar-Phase Viterbi DP beat tracker along local `bpm_curve`. |

### `engine/structure/BeatTracker.py`

#### Classes & Complete Data Contracts

##### `DynamicBeatResult` (`L25`)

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

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_findTailCutPoint` | internal | `L36` | `12` | `(orderedN, tailCut, strictGap) -> int \| None` | - |
| `_trimTailApplauseGlitches` | internal | `L48` | `5` | `(notes, strictGap) -> list[NoteEvent]` | Trim isolated post-piece concert applause / chair-noise glitches at the tail. |
| `_trackSingleRegimeBeats` | internal | `L64` | `13` | `(rStart, rEnd, rRate, envBeat, envBass, envHarm, envDownbeat, clusters, fps, bpmMin, bpmMax)...` | - |
| `_alignRegimeBoundaryBeats` | internal | `L98` | `9` | `(allBeats, newT0, envBeat, fps) -> None` | - |
| `_shiftBeatsForPickupDownbeat` | internal | `L121` | `8` | `(allBeats, downbeats, regimeBoundaryBeats, tsNum) -> tuple[list[float], list[int], list[int]]` | - |
| `trackDynamicBeatsAndTempo` | **public** | `L139` | `15` | `(audio, sampleRate, notes, bpmMin, bpmMax) -> DynamicBeatResult` | Gate 2 Hybrid Symbolic + Acoustic Dynamic Beat, Downbeat & Multi-Tempo Tracker. |
| `mapTimeToFractionalBeat` | **public** | `L212` | `6` | `(timeSec, beatTimesSec, fallbackTempoBpm) -> float` | Map any continuous audio timestamp `time_sec` into musical beat coordinates via piecewise linear interp. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [15. Unbiased Tempogram & Subdivision Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) | Next: [17. Meter, Downbeat & Cadence Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md)
