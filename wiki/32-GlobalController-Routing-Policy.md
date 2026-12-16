# 32. GlobalController & 4-Tier x 5-Archetype Routing Policy

> Self-aware feature routing (`RoutingPolicy.py`) and unified global phrase/tempo/sphere/Populis orchestration (`GlobalController.py`).

## Why Adaptive Routing Matters

Not every musical feature applies equally to every recording. For example, Circle-2 same-family dynamic promotion helps a 4-part string quartet blend, but would destroy solo piano RH/LH voicing contrast; similarly, LSQ multi-track gain solving is essential for NMF-separated stems but unnecessary on single-instrument solo piano.

## 4-Tier x 5-Archetype Routing Matrix (`RoutingPolicy.py`)

`planFeatureRouting` inspects the preset, audio duration, hall RT60, tuning deviation, and neural backend availability to emit a deterministic, auditable `FeatureRoutingPlan`:

- **5 Acoustic/Ensemble Archetypes**: `solo_piano_dry`, `solo_piano_concert_hall`, `chamber_acoustic`, `orchestra_neural`, `orchestra_nmf`.
- **4 Feature Tiers**:
  - **Tier 1 (Always-On Core)**: Unwrapped concert tuning, DP beat/tempo tracking, key HMM, zero-loss DP quantization, beaming.
  - **Tier 2 (Acoustic-Gated)**: Hall RT60 operator & pedal demudding (activated when `hallRt60Sec >= 0.45 s`).
  - **Tier 3 (Ensemble-Gated)**: Circle-2 family promotion & SciPy LSQ mixer (activated strictly for multi-instrument presets).
  - **Tier 4 (Closed-Loop Refinement)**: Hybrid RopeTree-DNA loop, Dual-Entity 3D Sphere hairpins, Populis thematic consensus, F25 closed-loop dry-WAV RMS calibration, and optional BYOK patching.

## GlobalController Execution (`GlobalController.py`)

`runGlobalController` coordinates five extracted specialist submodules:
1. `TempoWaveSmoother.py`: Beat-level tempo & energy waves plus MuseSounds inverse dynamics calibration.
2. `SphereManifold.py` + `SphereVelocityShaper.py`: 3D emotional trajectory on $S^2 \times \mathbb{R}_+$ and per-note velocity shaping.
3. `SphereHairpinBuilder.py`: Dual-entity visible (`Sphere_Print`) + hidden (`Sphere_Perform`) hairpin geometry.
4. `PopulisConsensus.py`: Thematic motif consistency across repeated sections.
5. `RMSGainCalibrator.py`: Closed-loop MuseScore 4 dry-WAV envelope alignment (`F25`).

## Mathematical Formulations & Per-Bar Routing Policy

`GlobalController.py` and `RoutingPolicy.py` compute a **composite per-bar health score** `Q_m` combining **CQT spectral residual** `r_m`, **polyphonic density** `rho_m`, and **anomalous onset conflict** `c_m` to classify each measure into `CLEAN`, `REFINE_INNER`, or `REFINE_OUTER_MS4`:

$$
Q_m = w_r (1 - r_m) + w_d \, \sigma(-\rho_m) + w_c (1 - c_m), \qquad \text{route}(m) = \begin{cases} \texttt{FREEZE} & r_m < \tau_{\text{clean}} \\ \texttt{INNER\_BUS} & \tau_{\text{clean}} \le r_m < \tau_{\text{outer}} \\ \texttt{OUTER\_MS4} & r_m \ge \tau_{\text{outer}} \end{cases}
$$

- **Zero-Regression Freeze**: Bars classified as `FREEZE` are **locked immutable** so refining dirty bars never degrades already-clean passages.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `2` module(s) (`GlobalController.py, RoutingPolicy.py`)
- **Graphify Community Membership**: `Community 24`, `Community 52`, `Community 121`
- **Live AST Footprint**: `24` Graphify symbol nodes, `287` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (7)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (4)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (3)"]
    UP_engine_conductor_RMSGainCalibrator_py["RMSGainCalibrator.py (3)"]
    UP_engine_conductor___init___py["__init__.py (3)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_GlobalController_py["GlobalController.py"]
    OW_engine_conductor_RoutingPolicy_py["RoutingPolicy.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (33)"]
    DN_engine_conductor_TempoWaveSmoother_py["TempoWaveSmoother.py (15)"]
    DN_engine_synthesis_SphereManifold_py["SphereManifold.py (9)"]
    DN_engine_conductor_PopulisConsensus_py["PopulisConsensus.py (7)"]
    DN_engine_conductor_SphereHairpinBuilder_py["SphereHairpinBuilder.py (7)"]
    DN_engine_coupled_PosteriorAttributeFuser_py["PosteriorAttributeFuser.py (7)"]
  end
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_conductor_GlobalController_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_conductor_GlobalController_py
  UP_engine_conductor___init___py --> OW_engine_conductor_GlobalController_py
  UP_engine_PipelineFrontend_py --> OW_engine_conductor_GlobalController_py
  UP_engine_PipelineRMSExport_py --> OW_engine_conductor_GlobalController_py
  OW_engine_conductor_GlobalController_py --> DN_engine_Schema_py
  OW_engine_conductor_GlobalController_py --> DN_engine_conductor_TempoWaveSmoother_py
  OW_engine_conductor_GlobalController_py --> DN_engine_synthesis_SphereManifold_py
  OW_engine_conductor_GlobalController_py --> DN_engine_conductor_SphereHairpinBuilder_py
  OW_engine_conductor_GlobalController_py --> DN_engine_conductor_PopulisConsensus_py
  OW_engine_conductor_GlobalController_py --> DN_engine_coupled_PosteriorAttributeFuser_py
  OW_engine_conductor_GlobalController_py --> OW_engine_conductor_RoutingPolicy_py
  UP_engine_conductor_RMSGainCalibrator_py --> OW_engine_conductor_RoutingPolicy_py
  UP_engine_PipelineRMSExport_py --> OW_engine_conductor_RoutingPolicy_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_conductor_RoutingPolicy_py
  UP_engine_PipelineFrontend_py --> OW_engine_conductor_RoutingPolicy_py
  OW_engine_conductor_RoutingPolicy_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/UrtextTrackBuilder.py` | `7` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineRMSExport.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/conductor/RMSGainCalibrator.py` | `3` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/__init__.py` | `3` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineRefinement.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/UrtextArbitrator.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/conductor/SphereHairpinBuilder.py` | `1` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/TempoWaveSmoother.py` | `1` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `33` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/conductor/TempoWaveSmoother.py` | `15` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/synthesis/SphereManifold.py` | `9` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |
| `engine/conductor/PopulisConsensus.py` | `7` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/SphereHairpinBuilder.py` | `7` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/coupled/PosteriorAttributeFuser.py` | `7` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/conductor/RMSGainCalibrator.py` | `4` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/coupled/StateTensor.py` | `4` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/ScoreMotifGraph.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ingress/HallReverb.py` | `3` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/Config.py` | `2` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s09_urtext_dual_output.py` | `6` |
| `tests/test_s12_coupled_graph_runner.py` | `3` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_sprint1_routing_and_raw_anchors.py` | `3` |
| `tests/test_sprint2_musesounds_gain_curve.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `2` |
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `2` |
| `tests/test_sprint10_dna_byok_closedloop_rms.py` | `1` |
| `tests/test_sprint7_hand_articulation_populis_key.py` | `1` |
| `tests/test_wp1_stateless_dual_sphere.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/GlobalController.py` | `engine.conductor.GlobalController` | `412` | `14` | `C52` | `192` | `0` | `1` | `1` / `11` |
| `engine/conductor/RoutingPolicy.py` | `engine.conductor.RoutingPolicy` | `326` | `14` | `C121` | `95` | `6` | `1` | `2` / `6` |

### `engine/conductor/GlobalController.py`

#### Classes & Complete Data Contracts

##### `GlobalControllerReport(CamelModel)` (`L62`) — Centralized telemetry from `GlobalController` (unified conductor/captain).

| Field | Type | Default |
|---|---|---|
| `totalBars` | `int` | `0` |
| `totalBeats` | `int` | `0` |
| `suddenTempoBreakpoints` | `list[int]` | `Field(default_factory=list)` |
| `suddenDynamicBreakpoints` | `list[int]` | `Field(default_factory=list)` |
| `tempoJitterBeforeBpm` | `float` | `0.0` |
| `tempoJitterAfterBpm` | `float` | `0.0` |
| `timeIntegralDriftMs` | `float` | `0.0` |
| `populisChainsCount` | `int` | `0` |
| `populisPreferredBars` | `int` | `0` |
| `scalarOctaveSplitsFixed` | `int` | `0` |
| `scalarHandFlipsSmoothed` | `int` | `0` |
| `populisArticulationGlitchesCleared` | `int` | `0` |
| `printedDynamicChanges` | `int` | `0` |
| `musesoundsHiddenDynTransitions` | `int` | `0` |
| `spherePrintHairpins` | `int` | `0` |
| `spherePerformHairpins` | `int` | `0` |
| `spherePerformKnots` | `int` | `0` |
| `velocitySpreadP90P10` | `float` | `0.0` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_smoothSphereBarNodes` | internal | `L85` | `8` | `(baseBars, smoothBeatBpms, suddenBars, nBars, beatsPerBar) -> tuple[list[SphereBarNode], np....` | - |
| `_flagTopVoiceNotes` | internal | `L114` | `4` | `(notes) -> list[bool]` | - |
| `_noteVoicingDelta` | internal | `L129` | `5` | `(instrumentId, isTop, isTwoHandPiano) -> float` | - |
| `_resolveNoteDynamicWithMixer` | internal | `L137` | `5` | `(baseDyn, instrumentId, isMultiInst, mixerDynamics) -> str` | R11: Blend per-instrument `MixerSolution.instrumentDynamics` on multi-instrument ensembles. |
| `_noteBeatIndex` | internal | `L156` | `3` | `(onsetSec, beatStarts, beatSpans, maxIdx) -> int` | Match GridViterbiDP's +0.045-beat early-downbeat wraparound guard so bar dynamics land on div 0. |
| `_shapeConnectedNoteVelocities` | internal | `L171` | `14` | `(ergNotes, beatSpans, smoothBeatRmsDb, phisArr, printedBarDyns, suddenBeats, suddenBars, nBa...` | - |
| `_collectBarVelocityStats` | internal | `L219` | `6` | `(ergNotes, bts, tempoBpm, nBars, beatsPerBar) -> tuple[list[int], np.ndarray]` | - |
| `_buildSphereHairpinsForPreset` | internal | `L235` | `6` | `(baseGraph, preset, hiddenBeatDyns, hiddenDynTransitions, beatSpans, smoothBeatRmsDb, printe...` | - |
| `_fermataBeatIndices` | internal | `L263` | `4` | `(formMarkers, beatsPerBar, nBeats) -> set[int]` | - |
| `_countNotesByInst` | internal | `L271` | `6` | `(notes, preset) -> tuple[dict[str, int], float]` | - |
| `_assembleGcOutput` | internal | `L280` | `6` | `(baseGraph, baseProfile, preset, finalNotes, sphereHairpins, smoothBeatBpms, hiddenBeatDyns,...` | - |
| `runGlobalController` | **public** | `L335` | `8` | `(graph, audio, preset, sampleRate, hallProfile, referenceDryAudio, stateTensor, mixerSolutio...` | Central Captain (`GlobalController`) coordinating expressive & structural internal features. |

### `engine/conductor/RoutingPolicy.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DYN_LEVELS` | `L13` | `('pp', 'p', 'mp', 'mf', 'f', 'ff')` |
| `_MUSESOUNDS_DYN_ORDER` | `L14` | `('ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff')` |
| `MUSESOUNDS_1NOTE_DBFS` | `L18` | `{'hammered_plucked_poly': {'ppp': -60.35, 'pp': -55.19, 'p': -49.64, 'mp': -43.3, 'mf': -37.09, 'f': -33.67, 'ff': -31.99, 'fff': -31.45}, 'bowed_strings': {'ppp': -56.0, 'pp': -50.0, 'p': -44.5, 'mp': -39.0, 'mf': -3...` |
| `_WOODWIND_KW` | `L64` | `('flute', 'piccolo', 'oboe', 'english_horn', 'cor_anglais', 'clarinet', 'bassoon')` |
| `_BRASS_KW` | `L65` | `('horn', 'trumpet', 'trombone', 'tuba')` |
| `_STRING_KW` | `L66` | `('violin', 'viola', 'cello', 'contrabass', 'double_bass')` |

#### Classes & Complete Data Contracts

##### `FeatureRoutingPlan(CamelModel)` (`L69`) — Self-Aware GlobalController Front-Gate Plan (Tier 1A / 1B / 2 / 3 x 5 Acoustic Archetypes).

| Field | Type | Default |
|---|---|---|
| `ensembleTier` | `EnsembleTier` | `-` |
| `presetName` | `str` | `-` |
| `presetInstrumentCount` | `int` | `Field(ge=1)` |
| `logicalPlayerCount` | `int` | `Field(ge=1)` |
| `archetypesPresent` | `list[InstrumentArchetype]` | `Field(default_factory=list)` |
| `primaryArchetype` | `InstrumentArchetype` | `'hammered_plucked_poly'` |
| `hasPianoOrHarp` | `bool` | `False` |
| `tuningCentsDetected` | `float` | `0.0` |
| `hallRt60Sec` | `float` | `0.0` |
| `hfRolloffRatio` | `float` | `0.0` |
| `enableTuningShift` | `bool` | `False` |
| `enableLossyCodecWeights` | `bool` | `True` |
| `pitchFrontend` | `PitchFrontendMode` | `'nmf_spectral'` |
| `neuralBusFeedbackMode` | `Literal['off', 'light', 'standard', 'full']` | `'off'` |
| `enableBeamViterbiHandSplit` | `bool` | `False` |
| `enablePedalDemudder` | `bool` | `False` |
| `enableBowBreathVibratoGuard` | `bool` | `False` |
| `enableLsqMultitrackMixer` | `bool` | `False` |
| `enableRtreeCircle2FamilyPromotion` | `bool` | `False` |
| `ropetreeMaxDepth` | `int` | `Field(default=1, ge=1, le=3)` |
| `eigenNewtonMode` | `Literal['light', 'targeted_swap', 'medium', 'full']` | `'light'` |
| `byokMode` | `Literal['light', 'targeted_swap', 'medium', 'full_xhigh']` | `'light'` |
| `enableConnectedSphere` | `bool` | `True` |
| `enablePopulisNode` | `bool` | `True` |
| `enableLayer2AcousticMixer` | `bool` | `False` |
| `urtextArbitratorMode` | `Literal['off', 'single_instrument', 'orchestral_cross_inst']` | `'off'` |
| `featuresSleeping` | `list[str]` | `Field(default_factory=list)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isHammeredOrPlucked` | internal | `L105` | `6` | `(iid, iname, fam, sound) -> bool` | - |
| `classifyInstrumentArchetype` | **public** | `L111` | `11` | `(inst) -> InstrumentArchetype` | Map any orchestral/solo instrument deterministically to one of the 5 acoustic archetypes. |
| `_countLogicalPlayers` | internal | `L126` | `8` | `(preset) -> tuple[int, bool, bool]` | Compute logical player count (collapsing `piano_rh`+`piano_lh`), `has_piano_or_harp`, and `is_pure_solo_poly`. |
| `_probeHfRolloffRatio` | internal | `L137` | `7` | `(audio, sampleRate) -> float` | Fast (< 20 ms) spectral rolloff ratio `E(11..18 kHz) / E(1..8 kHz)` to detect lossy compression. |
| `_determineEnsembleTier` | internal | `L159` | `4` | `(logicalN, isPureSoloPoly) -> EnsembleTier` | - |
| `_ensembleTierSwitches` | internal | `L165` | `10` | `(isChamber, hasPianoOrHarp, hasPianoSplit, hasBowOrWindOrBrass, neuralOrchAvailable, duratio...` | - |
| `_tierRoutingSwitches` | internal | `L205` | `6` | `(tier, preset, hasPianoOrHarp, hasPianoSplit, hasBowOrWindOrBrass, neuralOrchAvailable, dura...` | Compute tier-specific feature switches and sleeping feature tags. |
| `planFeatureRouting` | **public** | `L262` | `14` | `(preset, audio, sampleRate, cfg, hallRt60Sec, tuningCents, neuralOrchAvailable, durationSec)...` | GlobalController Front-Gate Decision Engine: Ensemble Tier x 5 Acoustic Archetypes. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [31. 2D R-Tree Conductor & Circle-2 Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) | Next: [33. Tempo Wave Smoother & Sphere Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md)
