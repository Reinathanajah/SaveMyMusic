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

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/conductor/GlobalController.py` | `engine.conductor.GlobalController` | 353 | 9 | 1 | 10 |
| `engine/conductor/RoutingPolicy.py` | `engine.conductor.RoutingPolicy` | 322 | 14 | 1 | 8 |

### `engine/conductor/GlobalController.py`
#### Classes & Data Contracts

- **`GlobalControllerReport(CamelModel)`**: Centralized telemetry from `GlobalController` (unified conductor/captain).
  - Fields: `totalBars`, `totalBeats`, `suddenTempoBreakpoints`, `suddenDynamicBreakpoints`, `tempoJitterBeforeBpm`, `tempoJitterAfterBpm`, `timeIntegralDriftMs`, `populisChainsCount`, `populisPreferredBars`, `scalarOctaveSplitsFixed`, `scalarHandFlipsSmoothed`, `populisArticulationGlitchesCleared`, `printedDynamicChanges`, `musesoundsHiddenDynTransitions`, `spherePrintHairpins`, `spherePerformHairpins`, `spherePerformKnots`, `velocitySpreadP90P10`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `runGlobalController` | `(graph, audio, preset, sampleRate, hallProfile, referenceDryAudio)` | 6 | Central Captain (`GlobalController`) coordinating expressive & structural internal features. |

### `engine/conductor/RoutingPolicy.py`
#### Classes & Data Contracts

- **`FeatureRoutingPlan(CamelModel)`**: Self-Aware GlobalController Front-Gate Plan (Tier 1A / 1B / 2 / 3 x 5 Acoustic Archetypes).
  - Fields: `ensembleTier`, `presetName`, `presetInstrumentCount`, `logicalPlayerCount`, `archetypesPresent`, `primaryArchetype`, `hasPianoOrHarp`, `tuningCentsDetected`, `hallRt60Sec`, `hfRolloffRatio`, `enableTuningShift`, `enableLossyCodecWeights`, `pitchFrontend`, `neuralBusFeedbackMode`, `enableBeamViterbiHandSplit`, `enablePedalDemudder`, `enableBowBreathVibratoGuard`, `enableLsqMultitrackMixer` *(+8 more)*

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `classifyInstrumentArchetype` | `(inst)` -> `InstrumentArchetype` | 11 | Map any orchestral/solo instrument deterministically to one of the 5 acoustic archetypes. |
| `planFeatureRouting` | `(preset, audio, sampleRate, cfg, hallRt60Sec, tuningCents, ...)` -> `FeatureRoutingPlan` | 14 | GlobalController Front-Gate Decision Engine: Ensemble Tier x 5 Acoustic Archetypes. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [31. 2D R-Tree Conductor & Circle-2 Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) | Next: [33. Tempo Wave Smoother & Sphere Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md)
