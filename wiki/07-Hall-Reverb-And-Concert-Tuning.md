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

## Mathematical Formulations & Concert Hall Acoustics

`HallReverb.py` estimates **reverberation time** `rt60Sec` via **Schroeder backward energy integration** over decaying note tails, fitting the **log-energy decay slope** `alpha` in dB/s:

$$
E_{\text{Schroeder}}(t) = \int_{t}^{T} y^2(\tau)\,d\tau, \qquad \texttt{rt60Sec} = \frac{-60}{\text{slope}_{\text{dB/s}}\big(10 \log_{10} E_{\text{Schroeder}}(t)\big)}
$$

- **Concert Pitch Deviation**: Given **unwrapped CQT bin shift** `tuningBins` at `binsPerOctave = 36`, `tuningCents` and **concert reference frequency** `a4Hz` follow:

$$
\texttt{tuningCents} = \frac{1200 \cdot \texttt{tuningBins}}{B}, \qquad f_{A4} = 440 \cdot 2^{\texttt{tuningCents} / 1200}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 0: Ingress & Acoustics**
- **Owned Tree Nodes**: `1` module(s) (`HallReverb.py`)
- **Graphify Community Membership**: `Community 11`, `Community 13`, `Community 78`
- **Live AST Footprint**: `12` Graphify symbol nodes, `239` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (12)"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (8)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (6)"]
    UP_engine_ingress___init___py["__init__.py (6)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (5)"]
    UP_engine_synthesis_BusInnerSolver_py["BusInnerSolver.py (5)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_ingress_HallReverb_py["HallReverb.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Config_py["Config.py (4)"]
    DN_engine_spectral_CQTNMF_py["CQTNMF.py (4)"]
    DN_engine_Schema_py["Schema.py (3)"]
  end
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_ingress_HallReverb_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_ingress_HallReverb_py
  UP_engine_ingress___init___py --> OW_engine_ingress_HallReverb_py
  UP_engine_PipelineFrontend_py --> OW_engine_ingress_HallReverb_py
  UP_engine_PipelineRMSExport_py --> OW_engine_ingress_HallReverb_py
  UP_engine_synthesis_BusInnerSolver_py --> OW_engine_ingress_HallReverb_py
  OW_engine_ingress_HallReverb_py --> DN_engine_spectral_CQTNMF_py
  OW_engine_ingress_HallReverb_py --> DN_engine_Config_py
  OW_engine_ingress_HallReverb_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ropetree/HybridRefiner.py` | `12` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/synthesis/BusOuterLoop.py` | `8` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/PipelineFrontend.py` | `6` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ingress/__init__.py` | `6` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/PipelineRMSExport.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/synthesis/BusInnerSolver.py` | `5` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/SphereManifold.py` | `5` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |
| `engine/PipelineRefinement.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/export/AcousticLayer.py` | `4` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/export/MuseScoreAdapter.py` | `4` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/spectral/NeuralPiano.py` | `4` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `4` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusFeatureExtract.py` | `4` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusPhysics.py` | `4` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusRobGate.py` | `4` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/conductor/GlobalController.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/spectral/HotSpectralDB.py` | `3` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Config.py` | `4` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/spectral/CQTNMF.py` | `4` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/Schema.py` | `3` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_wp3_dual_clock_bus.py` | `7` |
| `tests/test_unit1a_ingress_hall_tuning_codec.py` | `5` |
| `tests/test_s08_t5_stitching_r8.py` | `4` |
| `tests/test_all_features_and_byok_isolated.py` | `3` |
| `tests/test_internal_dry_grid_subtraction_dual.py` | `3` |
| `tests/test_s04_statetensor_transkun_rob.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_s09_urtext_dual_output.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_sprint1_routing_and_raw_anchors.py` | `3` |
| `tests/test_sprint8_tuning_detail_codec.py` | `3` |
| `tests/test_transition_step3_sphere_and_musescore_adapter.py` | `3` |
| `tests/test_transition_step4_eigen_newton_byok.py` | `3` |
| `tests/test_transition_step5_dual_winter_wind_full.py` | `3` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `3` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/ingress/HallReverb.py` | `engine.ingress.HallReverb` | `404` | `11` | `C78` | `239` | `0` | `1` | `5` / `5` |

### `engine/ingress/HallReverb.py`

#### Classes & Complete Data Contracts

##### `HallAcousticProfile(CamelModel)` (`L15`) — Measured concert hall acoustics & live pitch calibration extracted from target recording.

| Field | Type | Default |
|---|---|---|
| `rt60Sec` | `float` | `Field(default=1.1, ge=0.1, le=4.5)` |
| `preDelayMs` | `float` | `Field(default=18.0, ge=2.0, le=80.0)` |
| `wetDryRatio` | `float` | `Field(default=0.3, ge=0.0, le=0.8)` |
| `hfDampingRatio` | `float` | `Field(default=0.68, ge=0.25, le=1.05)` |
| `tuningBins` | `float` | `Field(default=0.0, ge=-1.5, le=1.5)` |
| `tuningCents` | `float` | `Field(default=0.0, ge=-50.0, le=50.0)` |
| `referenceA4Hz` | `float` | `Field(default=440.0, ge=415.0, le=465.0)` |
| `decaySegmentsUsed` | `int` | `Field(default=0, ge=0)` |
| `hallClass` | `Literal['dry_studio', 'chamber_room', 'recital_hall', 'concert_hall', 'cathed...` | `'recital_hall'` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_bandpassRmsDb` | internal | `L29` | `1` | `(y, sr, fLo, fHi, hop) -> np.ndarray` | - |
| `_fitDecayRt60` | internal | `L47` | `4` | `(seg, frameSec) -> float \| None` | Fit linear dB/sec decay slope on `seg` and return valid RT60 in [0.15, 4.5] s. |
| `_traceReleaseTail` | internal | `L61` | `5` | `(smooth, peakIdx, maxFrames, noiseFloorDb) -> tuple[int, float]` | Follow downward decay from `peak_idx` until noise floor or re-attack (> +2.5 dB bounce). |
| `_estimateEndingTailRt60` | internal | `L85` | `6` | `(smooth, minFrames, frameSec, noiseFloorDb) -> float \| None` | Estimate RT60 from the final natural concert room decay at the end of the piece. |
| `_estimateBandRt60FromDecays` | internal | `L111` | `11` | `(dbEnv, frameSec, noiseFloorDb) -> tuple[float, int]` | Estimate reverberation time T60 (seconds to drop 60 dB) from natural post-peak release tails and the ending decay tail of a musical recor... |
| `estimateHallAcoustics` | **public** | `L156` | `11` | `(audio, sampleRate, cqtCfg) -> HallAcousticProfile` | Unit 1A Concert Hall Acoustic Profiler: |
| `synthesizeHallRir` | **public** | `L238` | `3` | `(profile, sampleRate, maxRirSec) -> np.ndarray` | Synthesize a deterministic dual-band frequency-damped Concert Hall Room Impulse Response (RIR) for matching dry MuseSounds Core slice ren... |
| `applyHallConvolution` | **public** | `L291` | `3` | `(dryAudio, profile, sampleRate) -> np.ndarray` | Convolve dry audio with the estimated Concert Hall RIR, preserving length and RMS scale. |
| `applyCausalHallDereverb` | **public** | `L308` | `5` | `(audio, profile, sampleRate, minRt60Sec) -> np.ndarray` | F03 Pure-DSP Causal Late-Reverb Wiener Dereverberation Operator: |
| `computeHallMatchedCqtResidual` | **public** | `L351` | `6` | `(liveAudio, dryRenderAudio, hallProfile, cqtCfg, codecWeights, synTuningBins) -> tuple[float...` | Compute tuning-compensated, Hall-RT60-matched, codec-weighted CQT residual between live concert audio and a MuseSounds Core slice render. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [06. FFmpeg Audio Ingress & Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) | Next: [08. Social Lossy Codec Profiles](08-Social-Lossy-Codec-Profiles.md)
