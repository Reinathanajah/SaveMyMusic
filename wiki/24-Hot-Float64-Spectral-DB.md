# 24. Pitch-Compressed Float32 Multi-Res Hot Spectral DB

> Tuning-shifted pitch-compressed `float32` 3-band Gabor STFT (`hop=256`, `5.805 ms`) + CQT (`A0..C8`, `264` bins) and fixed `A10` tonal coherence (`coh_s4` + `SNR_local`) in `HotSpectralDB.py`.

## Motivation: Zero-Recomputation Acoustic Evidence (Zero OOM on Long Symphonies)

During coupled refinement, multiple subsystems (`DualBandInterpolator`, `GaussNewtonSolver`, `EigenNewton`, `DualClockBus`, and `PolarEvaluator`) need fast magnitude, attack-flux, and tonal-coherence queries at arbitrary `(midiPitch, timeRange)` slices without holding giant `[2049, T]` `float64` STFT tensors in RAM (~`67x` RAM reduction on 20-minute symphonies).

## Architecture of `HotSpectralDB`

`engine/spectral/HotSpectralDB.py` precomputes **once per recovery run** in `30 s` streaming `float32` chunks:

1. **Tuning-Shifted 88-Key CQT (`vCqt`, `cqtFreqsHz`)**: Computed in `float32` across full `A0..C8` (`fminMidi=21..108`, `264` bins) shifted precisely by `hallProfile.tuningBins`.
2. **3-Band Gabor Pitch-Compressed Bank (`hop=256` = `5.805 ms`, exact `4:1` Transkun / `2:1` CQT sub-clock)**:
   - **Band L+M (`MIDI 21..77`, `n_fft=4096`, `df=10.77 Hz`)** and **Band H (`MIDI 78..108`, `n_fft=2048`, `df=21.53 Hz`)** with **Railsback `±max(1 bin, 40c)`** fundamental tracking (`pitchMagH1`) and full-bandwidth `H2` locking (`pitchMagH2`, `[2*f1, 2*f1*1.035]`), plus `n_fft=1024` fast attack flux (`pitchAttackFlux`).
3. **Fixed `A10` Tonal Gate (`pitchTonalMetrics` & `pitchPhaseCoherence`)**:
   - **Local Spectral Prominence `SNR_local` (`pitchSnrDb`)**: Peak vs median of sidebands `[lo-6..lo-2] U [hi+2..hi+6]` (with `1e-4` silence floor).
   - **Critical-Overlap (50%) Stride-`s` Phase Coherence (`pitchD2PhiS4`)**: Differenced along fixed FFT bins (`s = n_fft / (2 * hop_micro)`) before peak-bin selection, eliminating white-noise false positives (`< 0.20`) while preserving pure tones (`~1.00`) and bypassing `coh_s4` on vibrated `bowed_strings` (`medFrameSnrDb >= 10 dB`).

$$
\Delta^2_s \phi_k(t) = \operatorname{wrap}\!\big(\phi_k(t + s) - 2\phi_k(t) + \phi_k(t - s)\big), \qquad \text{Coh}_s(p) = \left|\frac{1}{M}\sum_{m} e^{j \Delta^2_s \phi(t_m)}\right| \in [0, 1]
$$

4. **Exact Transkun Frame-Center Clock (`transkunFrameToWallSec`)**: Maps Transkun `(segIdx, frameIdx)` to exact wall-clock seconds (`0` drift for `|tuningCents| <= 25c`).

## Mathematical Formulations & Float64 Hot Spectral Cache

`HotSpectralDB.py` and `EigenModels.py` precompute **float64 Constant-Q energy tensors**, **log-magnitude gradients**, and **harmonic-comb projections** once per recording so inner-bus and Gauss-Newton queries run in `$O(1)$` slice lookups:

$$
E_{\text{harm}}(p, t) = \sum_{h=1}^{H} w_h \, V\big(k(p) + \lfloor 36 \log_2 h \rceil,\; t\big), \qquad \nabla_t V_{k,t} = \frac{V_{k, t+1} - V_{k, t-1}}{2 \Delta t_{\text{frame}}}
$$

- **Tuning-Shifted Lookup**: Shifts `k(p)` continuously by `hallProfile.tuningBins` so every downstream energy query operates in **zero-detuning concert coordinates**.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `2` module(s) (`EigenModels.py, HotSpectralDB.py`)
- **Graphify Community Membership**: `Community 10`, `Community 13`, `Community 33`, `Community 41`, `Community 53`, `Community 91`, `Community 92`
- **Live AST Footprint**: `21` Graphify symbol nodes, `230` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_spectral_EigenNewton_py["EigenNewton.py (22)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (12)"]
    UP_engine_synthesis_BusRobGate_py["BusRobGate.py (11)"]
    UP_engine_coupled_PosteriorAttributeFuser_py["PosteriorAttributeFuser.py (8)"]
    UP_engine_coupled_AcousticGrayZoneOracle_py["AcousticGrayZoneOracle.py (7)"]
    UP_engine_evaluation_PolarEvaluator_py["PolarEvaluator.py (6)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_EigenModels_py["EigenModels.py"]
    OW_engine_spectral_HotSpectralDB_py["HotSpectralDB.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_spectral_CQTNMF_py["CQTNMF.py (7)"]
    DN_engine_Schema_py["Schema.py (6)"]
    DN_engine_Config_py["Config.py (4)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (3)"]
    DN_engine_spectral_GaussNewtonSolver_py["GaussNewtonSolver.py (3)"]
  end
  UP_engine_spectral_EigenNewton_py --> OW_engine_spectral_EigenModels_py
  UP_engine_PipelineRefinement_py --> OW_engine_spectral_EigenModels_py
  OW_engine_spectral_EigenModels_py --> DN_engine_Schema_py
  OW_engine_spectral_EigenModels_py --> DN_engine_spectral_GaussNewtonSolver_py
  UP_engine_synthesis_BusRobGate_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_coupled_PosteriorAttributeFuser_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_coupled_AcousticGrayZoneOracle_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_PipelineRefinement_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_evaluation_PolarEvaluator_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_spectral_EigenNewton_py --> OW_engine_spectral_HotSpectralDB_py
  OW_engine_spectral_HotSpectralDB_py --> DN_engine_spectral_CQTNMF_py
  OW_engine_spectral_HotSpectralDB_py --> DN_engine_Config_py
  OW_engine_spectral_HotSpectralDB_py --> DN_engine_ingress_HallReverb_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/spectral/EigenNewton.py` | `22` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/PipelineRefinement.py` | `12` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/synthesis/BusRobGate.py` | `11` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/coupled/PosteriorAttributeFuser.py` | `8` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/AcousticGrayZoneOracle.py` | `7` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/evaluation/PolarEvaluator.py` | `6` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/coupled/DampedBeliefReinforcement.py` | `5` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/synthesis/BusOuterLoop.py` | `5` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/coupled/CoupledGraphRunner.py` | `4` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `3` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/synthesis/BusFeatureExtract.py` | `3` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/PipelineFrontend.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ropetree/HybridRefiner.py` | `2` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/spectral/DualBandInterpolator.py` | `2` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `2` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusInnerSolver.py` | `1` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/spectral/CQTNMF.py` | `7` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/Schema.py` | `6` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `4` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/ingress/HallReverb.py` | `3` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/spectral/GaussNewtonSolver.py` | `3` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s01_hygiene_bugs_polar.py` | `6` |
| `tests/test_s08_t5_stitching_r8.py` | `4` |
| `tests/test_s04_statetensor_transkun_rob.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_live_kissin_truth_gate.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/EigenModels.py` | `engine.spectral.EigenModels` | `126` | `4` | `C53` | `53` | `0` | `4` | `0` / `0` |
| `engine/spectral/HotSpectralDB.py` | `engine.spectral.HotSpectralDB` | `391` | `9` | `C91` | `177` | `8` | `1` | `2` / `3` |

### `engine/spectral/EigenModels.py`

#### Classes & Complete Data Contracts

##### `MissingNoteEigenCandidate(CamelModel)` (`L11`) — Physical surplus eigenmode anomaly indicating a likely missed note.

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `offsetSec` | `float` | `Field(gt=0.0)` |
| `midiPitch` | `int` | `Field(ge=21, le=108)` |
| `suggestedInstrumentId` | `str` | `-` |
| `surplusDb` | `float` | `-` |
| `harmonicCombScore` | `float` | `Field(ge=0.0, le=1.0)` |
| `phaseCoherence` | `float` | `Field(ge=0.0, le=1.0)` |
| `transientFluxRatio` | `float` | `Field(ge=0.0)` |
| `confidence` | `float` | `Field(ge=0.0, le=1.0)` |

##### `SpuriousNoteEigenCandidate(CamelModel)` (`L26`) — Physical deficit eigenmode anomaly indicating a likely false-positive ghost note.

| Field | Type | Default |
|---|---|---|
| `noteIndex` | `int` | `Field(ge=0)` |
| `measureNumber` | `int` | `Field(ge=1)` |
| `instrumentId` | `str` | `-` |
| `midiPitch` | `int` | `Field(ge=21, le=108)` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `offsetSec` | `float` | `Field(gt=0.0)` |
| `velocity` | `int` | `Field(ge=1, le=127)` |
| `deficitDb` | `float` | `-` |
| `h1SupportRatio` | `float` | `Field(ge=0.0, le=1.0)` |
| `phaseCoherence` | `float` | `Field(ge=0.0, le=1.0)` |
| `confidence` | `float` | `Field(ge=0.0, le=1.0)` |

##### `PairedSwapEigenCandidate(CamelModel)` (`L42`) — F28 Paired +-1 semitone or +-12 octave swap diagnostic (Zero-Audio-Egress safe).

| Field | Type | Default |
|---|---|---|
| `noteIndex` | `int` | `Field(ge=0)` |
| `measureNumber` | `int` | `Field(ge=1)` |
| `instrumentId` | `str` | `-` |
| `fromPitch` | `int` | `Field(ge=21, le=108)` |
| `toPitch` | `int` | `Field(ge=21, le=108)` |
| `swapKind` | `str` | `-` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `offsetSec` | `float` | `Field(gt=0.0)` |
| `surplusDb` | `float` | `-` |
| `deficitDb` | `float` | `-` |
| `coherenceDelta` | `float` | `-` |
| `confidence` | `float` | `Field(ge=0.0, le=1.0)` |

##### `EigenAnomalyReport(CamelModel)` (`L59`) — Compact symbolic eigen-anomaly summary (Zero-Audio-Egress safe for BYOK).

| Field | Type | Default |
|---|---|---|
| `gaussNewton` | `GaussNewtonAcousticSolution` | `-` |
| `missingNoteCandidates` | `list[MissingNoteEigenCandidate]` | `Field(default_factory=list)` |
| `spuriousNoteCandidates` | `list[SpuriousNoteEigenCandidate]` | `Field(default_factory=list)` |
| `pairedSwapCandidates` | `list[PairedSwapEigenCandidate]` | `Field(default_factory=list)` |
| `barsAudited` | `int` | `0` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `toByokContext` | **public** | `L68` | `4` | `(maxMissing, maxSpurious, maxSwaps) -> dict[str, Any]` | Serialize ONLY compact symbolic anomaly summaries (NEVER raw DFT/CQT arrays!). |

### `engine/spectral/HotSpectralDB.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `MIDI_MIN_88` | `L17` | `21` |
| `MIDI_MAX_88` | `L18` | `108` |
| `N_KEYS_88` | `L19` | `88` |
| `MICRO_HOP_LENGTH` | `L20` | `256` |
| `_RAILSBACK_CENTS` | `L21` | `40.0` |
| `_TRANSKUN_HOP` | `L22` | `1024` |
| `_TRANSKUN_STEP_FRAMES` | `L23` | `345` |
| `_TRANSKUN_PAD_SAMPLES` | `L24` | `352800` |

#### Classes & Complete Data Contracts

##### `HotSpectralDB` (`L35`) — Local-only pitch-compressed `float32` 3-band Multi-Resolution Spectral Database (`hop_micro=256`):

| Field | Type | Default |
|---|---|---|
| `sampleRate` | `int` | `-` |
| `hopLength` | `int` | `-` |
| `frameDurationSec` | `float` | `-` |
| `microHopLength` | `int` | `-` |
| `microFrameDurationSec` | `float` | `-` |
| `tuningBins` | `float` | `-` |
| `vCqt` | `np.ndarray` | `-` |
| `cqtFreqsHz` | `np.ndarray` | `-` |
| `pitchMagH1` | `np.ndarray` | `-` |
| `pitchMagH2` | `np.ndarray` | `-` |
| `pitchSnrDb` | `np.ndarray` | `-` |
| `pitchD2PhiS4` | `np.ndarray` | `-` |
| `pitchAttackFlux` | `np.ndarray` | `-` |
| `transientFlux` | `np.ndarray` | `-` |
| `tuningCents` | `float` | `0.0` |
| `referenceA4Hz` | `float` | `440.0` |
| `binsPerOctave` | `int` | `36` |
| `fminMidi` | `int` | `MIDI_MIN_88` |
| `frameRmsDb` | `np.ndarray \| None` | `None` |
| `globalMedianRmsDb` | `float` | `-30.0` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `midiToCqtBin` | **public** | `L68` | `1` | `(midiPitch) -> int` | Map MIDI pitch onto the canonical `A4=440 Hz` CQT bin index. |
| `wallSecToMicroCoord` | **public** | `L75` | `1` | `(tWallSec) -> float` | Continuous micro-frame coordinate `u = t_wall * (sampleRate / microHopLength)`. |
| `_pitchStride` | internal | `L79` | `2` | `(midiPitch) -> int` | - |
| `pitchTonalMetrics` | **public** | `L83` | `9` | `(midiPitch, t0Sec, t1Sec, archetype) -> tuple[float, float, float]` | Fixed `A10` tonal gate returning `(cohS4, medFrameSnrDb, gTonal)` on `[t0Sec, t1Sec)`. |
| `pitchPhaseCoherence` | **public** | `L116` | `1` | `(midiPitch, f0Idx, f1Idx) -> float` | Backward-compatible `A10` tonal evidence on CQT frame indices `[f0Idx, f1Idx)`. |
| `pitchAttackJumpDb` | **public** | `L128` | `6` | `(midiPitch, tSec, preWinSec, atkWinSec) -> float` | Measure `5.805 ms`-resolved attack energy jump `Delta_atk` in dB around `tSec` (silence-floor guarded). |
| `frameRmsRelDb` | **public** | `L154` | `3` | `(t0Sec, t1Sec) -> tuple[float, float]` | H-08: Return `(localRmsDb, localRmsDb - globalMedianRmsDb)` over `[t0Sec, t1Sec)`. |
| `bandMaskingRatioDb` | **public** | `L164` | `7` | `(midiPitch, t0Sec, t1Sec) -> float` | H-08: Simultaneous Band Masking Ratio (dB) of nearby & sub-octave maskers vs target `midiPitch`. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `transkunFrameToWallSec` | **public** | `L27` | `2` | `(segIdx, frameIdx, tuningCents) -> float` | Map Transkun V2 `(segIdx, frameIdx)` to exact wall-clock seconds (`0` drift for \\|cents\\|<=25c). |
| `_bandSearchBounds` | internal | `L189` | `1` | `(fHz, df, nFreqBins) -> tuple[int, int]` | Railsback `+-max(1 bin, 40 cents)` bin search window `[lo, hi]` inclusive. |
| `_extractBandFeatures` | internal | `L199` | `8` | `(stftComplex, midiList, sr, nFft, microHop, tuneScale, outH1, outH2, outSnr, outD2) -> None` | Compress one STFT band `[nFreq, T]` (`complex64`) into `[88, T]` `float32` pitch features. |
| `_computeMicroPitchBank` | internal | `L260` | `6` | `(audioF32, sr, microHop, tuneScale) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,...` | Compute pitch-compressed 3-band Gabor STFT bank `[88, T_micro]` in `float32` via 30s chunks. |
| `buildHotSpectralDb` | **public** | `L328` | `6` | `(audio, cqtCfg, hallProfile, vObsPrecomputed) -> HotSpectralDB` | Build the pitch-compressed `float32` 3-band Multi-Resolution Hot Spectral Database (`hop=256`). |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [23. MIDI Seed Fusion](23-MIDI-Seed-Fusion.md) | Next: [25. Continuous Gauss-Newton Optimizer](25-Continuous-Gauss-Newton-Optimizer.md)
