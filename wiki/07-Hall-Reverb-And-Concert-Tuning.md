# 07. Hall Reverb Acoustics & Unwrapped Concert Tuning

> Blind concert-hall RT60 estimation, wet/dry ratio, HF damping, and unwrapped concert A4 pitch calibration in `HallReverb.py`.

## Acoustic Environment Profiling

Live concert recordings (e.g., Berlin Philharmonie or Carnegie Hall) exhibit 1.2-2.6 s reverberation tails and concert pitch raised to `A4 = 442-445 Hz` (+8 to +20 cents). Comparing dry MuseScore 4 playback directly against a reverberant, raised-pitch hall recording without compensation produces severe false CQT residuals.

`estimateHallAcoustics` computes a `HallAcousticProfile` directly from the mono PCM waveform:

1. **RT60 Reverberation Time (`rt60Sec`)**: Identifies decay segments after strong energy drops and applies Schroeder backward-integration linear regression in dB space, extrapolating the $-60\text{ dB}$ decay time:

$$
T_{60} = \frac{-60}{\text{slope}_{\text{dB/s}}}
$$

2. **Wet/Dry Ratio (`wetDryRatio`)**: Estimates sustained diffuse-tail energy relative to transient direct attacks.
3. **High-Frequency Damping (`hfDampingRatio`)**: Compares decay rate above `2.5 kHz` against mid-band `250-1500 Hz` decay to characterize air absorption and hall warmth.
4. **Unwrapped Concert Pitch (`tuningBins`, `referenceA4Hz`)**: Calls `estimateAudioTuningBins` (via lazy import to avoid circular dependency with `CQTNMF`), resolving historical wrapping artifacts at `binsPerOctave = 36` (where $\pm 16.7\text{ cents}$ previously wrapped backwards) so `+16.5c` (`A4 = 444.2 Hz`) and `+22.0c` (`A4 = 445.6 Hz`) are measured accurately.

## Downstream Consumers

- `HotSpectralDB`: Builds a tuning-shifted 36-bpo CQT frequency grid matched to `referenceA4Hz`.
- `BusPhysics`: Applies a causal exponential hall transfer operator parameterized by `rt60Sec`, `wetDryRatio`, and `hfDampingRatio` during Dual-Clock Bus synthesis comparisons.
- `MuseScoreAdapter` & `AcousticLayer`: Configures post-notation reverb aux send and treble-shelf damping.

## Mathematical Formulations & 4-Band Concert Hall Acoustics + Tuning Alignment

`HallReverb.py` estimates **global and 4-band reverberation times** (`rt60Sec`, `rt60BandsSec` across `low <250 Hz`, `low_mid 250-1000 Hz`, `high_mid 1000-4000 Hz`, `high >4000 Hz`), **Direct-to-Reverberant Ratio** (`drrDb`), and **concert pitch deviation** (`tuningCents`, `referenceA4Hz`).

- **Multi-Band Diffuse RIR & Effective Wet Ratio (`synthesizeHallRir`, `P4D-22`)**: Blends base `wetDryRatio` with `drrDb` and decays each frequency band `b` at its own measured `RT60_b` (`-60 dB` corresponds to `ln(1000) = 6.907755`):

$$
w_{\text{drr}} = \frac{1}{1 + 10^{\texttt{drrDb}/20}}, \qquad w_{\text{eff}} = \operatorname{clip}\!\big(0.55\,w_{\text{base}} + 0.45\,w_{\text{drr}},\, 0,\, 0.80\big), \qquad h_{\text{diff}}(t) = \sum_{b=1}^{4} g_b \, \mathcal{F}_b(\eta)(t) \, e^{-6.907755\, t / \text{RT}_{60,b}}
$$

- **Anti-Double-Damping Causal Dereverb Gain (`computeDereverbAlphaSub`, `P4D-22`)**: Scales spectral-subtraction factor `alphaSub` by remaining reverberant fraction `(1 - alreadyDereverbedFraction)` and `drrDb` adjustment:

$$
\alpha_{\text{sub}} = \operatorname{clip}\!\Big(\operatorname{clip}\big(0.28 + 0.12(\text{RT}_{60} - 1.0) + \operatorname{clip}(0.015(4 - \text{DRR}_{\text{dB}}), -0.10, 0.14),\, 0.18,\, 0.52\big) \cdot (1 - f_{\text{derev}}),\; 0,\; 0.52\Big)
$$

- **Concert Pitch Deviation & 440 Hz Resampling Roundtrip (`P4D-04`)**: Given unwrapped CQT shift `tuningBins` at `B = 36`, whenever `|tuningCents| >= 6.0` (e.g., Baroque `415 Hz`, `432 Hz`, or concert grand `444+ Hz`), `NeuralPiano.py` resamples **1x** via `soxr` by ratio `r` to `A4 = 440 Hz` and maps decoded note timestamps back by `1 / r`:

$$
\texttt{tuningCents} = \frac{1200 \cdot \texttt{tuningBins}}{36}, \qquad r = 2^{\texttt{tuningCents}/1200}, \qquad f_{A4} = 440 \cdot r, \qquad t_{\text{wall}} = \frac{t_{440}}{r}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 0: Ingress & Acoustics**
- **Owned Tree Nodes**: `1` module(s) (`HallReverb.py`)
- **Graphify Community Membership**: `Community 12`, `Community 46`, `Community 174`
- **Live AST Footprint**: `23` Graphify symbol nodes, `478` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (15)"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (8)"]
    UP_engine_export_AcousticLayer_py["AcousticLayer.py (7)"]
    UP_engine_ingress___init___py["__init__.py (7)"]
    UP_engine_synthesis_BusPhysics_py["BusPhysics.py (7)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (6)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_ingress_HallReverb_py["HallReverb.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Config_py["Config.py (4)"]
    DN_engine_spectral_CQTNMF_py["CQTNMF.py (4)"]
    DN_engine_Schema_py["Schema.py (1)"]
    DN_engine_SchemaBase_py["SchemaBase.py (1)"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (1)"]
  end
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_ingress_HallReverb_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_ingress_HallReverb_py
  UP_engine_ingress___init___py --> OW_engine_ingress_HallReverb_py
  UP_engine_export_AcousticLayer_py --> OW_engine_ingress_HallReverb_py
  UP_engine_synthesis_BusPhysics_py --> OW_engine_ingress_HallReverb_py
  UP_engine_PipelineFrontend_py --> OW_engine_ingress_HallReverb_py
  OW_engine_ingress_HallReverb_py --> DN_engine_spectral_CQTNMF_py
  OW_engine_ingress_HallReverb_py --> DN_engine_Config_py
  OW_engine_ingress_HallReverb_py --> DN_engine_ingress_CodecProfile_py
  OW_engine_ingress_HallReverb_py --> DN_engine_Schema_py
  OW_engine_ingress_HallReverb_py --> DN_engine_SchemaBase_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ropetree/HybridRefiner.py` | `15` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/synthesis/BusOuterLoop.py` | `8` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/export/AcousticLayer.py` | `7` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/ingress/__init__.py` | `7` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/synthesis/BusPhysics.py` | `7` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/PipelineFrontend.py` | `6` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `6` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/spectral/NeuralPiano.py` | `6` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/synthesis/BusInnerSolver.py` | `6` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusRobGate.py` | `6` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/evaluation/AudioFlowPolarEvaluator.py` | `5` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/synthesis/SphereManifold.py` | `5` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |
| `engine/PipelineRefinement.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/export/MuseScoreAdapter.py` | `4` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `4` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusFeatureExtract.py` | `4` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/conductor/GlobalController.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/spectral/HotSpectralDB.py` | `3` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Config.py` | `4` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/spectral/CQTNMF.py` | `4` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/Schema.py` | `1` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/SchemaBase.py` | `1` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ingress/CodecProfile.py` | `1` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_ingress_hall_reverb.py` | `32` |
| `tests/test_bus_physics_unit.py` | `11` |
| `tests/test_bus_inner_solver_unit.py` | `8` |
| `tests/test_pipeline_refinement_contracts.py` | `8` |
| `tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py` | `7` |
| `tests/test_wp3_dual_clock_bus.py` | `7` |
| `tests/test_bus_rob_gate_unit.py` | `6` |
| `tests/test_cp4b_core_acoustics_unit.py` | `6` |
| `tests/test_posterior_fuser_unit.py` | `6` |
| `tests/test_acoustic_layer_unit.py` | `4` |
| `tests/test_bus_discrete_refiner_unit.py` | `4` |
| `tests/test_hybrid_refiner_unit.py` | `4` |
| `tests/test_pipeline_frontend_contracts.py` | `4` |
| `tests/test_pipeline_rms_export_contracts.py` | `4` |
| `tests/test_s04_statetensor_transkun_rob.py` | `4` |
| `tests/test_s08_t5_stitching_r8.py` | `4` |
| `tests/test_bus_feature_extract_unit.py` | `3` |
| `tests/test_bus_missing_note_unit.py` | `3` |
| `tests/test_bus_outer_loop_unit.py` | `3` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `3` |
| `tests/test_hot_spectral_db_unit.py` | `3` |
| `tests/test_s01_hygiene_bugs_polar.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_s09_urtext_dual_output.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/ingress/HallReverb.py` | `engine.ingress.HallReverb` | `522` | `13` | `C12` | `478` | `1` | `1` | `6` / `15` |

### `engine/ingress/HallReverb.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LN_1E6` | `L15` | `13.815510557964274` |

#### Classes & Complete Data Contracts

##### `HallAcousticProfile(CamelModel)` (`L18`) — Measured concert hall acoustics & live pitch calibration extracted from target recording.

| Field | Type | Default |
|---|---|---|
| `rt60Sec` | `float` | `Field(default=1.1, ge=0.1, le=4.5)` |
| `preDelayMs` | `float` | `Field(default=18.0, ge=2.0, le=80.0)` |
| `wetDryRatio` | `float` | `Field(default=0.3, ge=0.0, le=0.8)` |
| `hfDampingRatio` | `float` | `Field(default=0.68, ge=0.25, le=1.05)` |
| `tuningBins` | `float` | `Field(default=0.0, ge=-60.0, le=60.0)` |
| `tuningCents` | `float` | `Field(default=0.0, ge=-50.0, le=50.0)` |
| `referenceA4Hz` | `float` | `Field(default=440.0, ge=415.0, le=465.0)` |
| `decaySegmentsUsed` | `int` | `Field(default=0, ge=0)` |
| `hallClass` | `Literal['dry_studio', 'chamber_room', 'recital_hall', 'concert_hall', 'cathed...` | `'recital_hall'` |
| `rt60BandsSec` | `dict[str, float]` | `Field(default_factory=dict)` |
| `drrDb` | `float \| None` | `Field(default=None, ge=-25.0, le=35.0)` |
| `alreadyDereverbedFraction` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_adaptiveHopForSr` | internal | `L35` | `2` | `(sr) -> int` | Scale analysis hop proportionally to sampleRate (~11.61 ms frame period, 512 @ 44.1 kHz). |
| `_prepareHallAudio` | internal | `L42` | `8` | `(audio, sampleRate) -> np.ndarray` | Validate finiteness and downmix 1D or 2D stereo (C, N)/(N, C) audio to 1D float32 mono. |
| `_bandpassRmsDb` | internal | `L56` | `13` | `(y, sr, fLo, fHi, hop) -> np.ndarray` | - |
| `_fitDecayRt60` | internal | `L86` | `11` | `(seg, frameSec) -> float \| None` | Fit ISO-3382 T30 ([-5, -35] dB) with T20 ([-5, -25] dB) fallback on [0.10, 4.5] s. |
| `_traceReleaseTail` | internal | `L115` | `5` | `(smooth, peakIdx, maxFrames, noiseFloorDb) -> tuple[int, float]` | Follow downward decay from `peakIdx` until ISO-3382 floor (-38 dB / noise floor) or > +3.0 dB re-attack. |
| `_estimateEndingTailRt60` | internal | `L135` | `6` | `(smooth, minFrames, frameSec, noiseFloorDb) -> float \| None` | Estimate RT60 from the final natural concert room decay at the end of the piece. |
| `_scanReleaseDecays` | internal | `L156` | `9` | `(smooth, fastSmooth, minFrames, maxFrames, frameSec, noiseFloorDb, peakGateDb) -> list[float]` | - |
| `_estimateBandRt60FromDecays` | internal | `L177` | `9` | `(dbEnv, frameSec, noiseFloorDb) -> tuple[float, int]` | Estimate reverberation time T60 (seconds to drop 60 dB) via T30/T20 release tail fitting. |
| `_classifyHallAcoustics` | internal | `L212` | `5` | `(rt60Eff) -> tuple[Literal['dry_studio', 'chamber_room', 'recital_hall', 'concert_hall', 'ca...` | Map effective RT60 (sec) to canonical (hallClass, preDelayMs, wetDryRatio). |
| `_estimateBandDrrDb` | internal | `L227` | `8` | `(y, hop, frameSec) -> float \| None` | - |
| `_estimateFourBandRt60AndDrr` | internal | `L248` | `4` | `(y, sr, hop, frameSec, rt60Lo, rt60Hi) -> tuple[dict[str, float], float \| None]` | - |
| `estimateHallAcoustics` | **public** | `L263` | `11` | `(audio, sampleRate, cqtCfg) -> HallAcousticProfile` | Unit 1A Concert Hall Acoustic Profiler: |
| `_synthesizeMultibandDiffuse` | internal | `L316` | `10` | `(noise, t, sr, profile) -> np.ndarray` | - |
| `_effectiveWetRatio` | internal | `L337` | `3` | `(profile) -> float` | - |
| `synthesizeHallRir` | **public** | `L345` | `10` | `(profile, sampleRate, maxRirSec) -> np.ndarray` | - |
| `applyHallConvolution` | **public** | `L388` | `3` | `(dryAudio, profile, sampleRate) -> np.ndarray` | Convolve dry audio causally (`mode='full'[:N]`) with Concert Hall RIR, preserving length and RMS. |
| `_smoothDereverbGain` | internal | `L405` | `3` | `(gain) -> np.ndarray` | Separable 3-bin x 3-frame edge-padded smoothing to suppress Wiener musical noise. |
| `computeDereverbAlphaSub` | **public** | `L418` | `4` | `(profile) -> float` | - |
| `_buildPerBinDereverbDecay` | internal | `L431` | `3` | `(nFft, sr, hop, profile) -> np.ndarray` | - |
| `applyCausalHallDereverb` | **public** | `L446` | `10` | `(audio, profile, sampleRate, minRt60Sec) -> np.ndarray` | - |
| `computeHallMatchedCqtResidual` | **public** | `L486` | `9` | `(liveAudio, dryRenderAudio, hallProfile, cqtCfg, codecWeights, synTuningBins) -> tuple[float...` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [06. FFmpeg Audio Ingress & Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) | Next: [08. Social Lossy Codec Profiles](08-Social-Lossy-Codec-Profiles.md)
