# 24. Pitch-Compressed Float32 Multi-Res Hot Spectral DB & Eigen Models

> Tuning-shifted pitch-compressed `float32` 3-band Gabor STFT (`hop=256`, `5.805 ms`) + `264`-bin CQT (`HotSpectralDB.py`) and structured eigen-anomaly dataclasses (`EigenModels.py`).

## Architecture of `HotSpectralDB.py` & `EigenModels.py`

`engine/spectral/HotSpectralDB.py` precomputes **once per recovery run** in `30 s` streaming `float32` chunks (`~67x` RAM reduction vs dense `[2049, T]` `float64` STFTs):
1. **Tuning-Shifted 88-Key CQT (`vCqt`, `264` bins `A0..C8`)**: Shifted continuously by `hallProfile.tuningBins`.
2. **3-Band Gabor Pitch-Compressed Bank (`hop = 256 = 5.805 ms`)**: Band L+M (`n_fft=4096`), Band H (`n_fft=2048`), fast attack flux (`n_fft=1024`), Railsback `+-40c` + `H2` locking (`pitchMagH1`, `pitchMagH2`), plus **steady-state bass `pitchSteadyMagH1` (`MIDI 21..53`, `P4D-22`)** consumed by `AcousticGrayZoneOracle` & `BusFeatureExtract`.
3. **Fixed `A10` Tonal Coherence (`pitchTonalMetrics`)**: Local spectral prominence `SNR_local` + critical-overlap stride-`s` phase coherence `pitchD2PhiS4`, plus exact `transkunFrameToWallSec`.
4. **`engine/spectral/EigenModels.py`**: Defines typed `GaussNewtonAcousticSolution`, `MissingNoteEigenCandidate`, `SpuriousNoteEigenCandidate`, `PairedSwapEigenCandidate`, and `EigenAnomalyReport` consumed by `EigenNewton.py` and `PipelineRefinement.py`.

## Mathematical Formulations & Pitch-Compressed 3-Band Gabor + 264-Bin Spectral DB

`HotSpectralDB.py` and `EigenModels.py` precompute **once per run** in streaming `30 s` `float32` chunks (`~67x` lower RAM than dense `[2049, T]` `float64` STFTs):

1. **Tuning-Shifted 88-Key CQT (`vCqt`, `264` bins `A0..C8`)**: Shifted continuously by `hallProfile.tuningBins` so harmonic-comb queries operate in zero-detuning concert coordinates:

$$
E_{\text{harm}}(p, t) = \sum_{h=1}^{H} w_h \, V\!\big(k(p) + \lfloor 36 \log_2 h \rceil,\; t\big), \qquad k(p) = 3(p - 21) + \texttt{tuningBins}
$$

2. **3-Band Gabor Pitch-Compressed Bank (`hop = 256 = 5.805 ms`)**:
   - **STFT Attack (`pitchMagH1`) & Fast Flux (`pitchAttackFlux`, `n_fft = 1024`)**: Tracks Railsback `+-max(1 bin, 40c)` fundamental + full-band `H2` (`[2 f_1, 2.035 f_1]`).
   - **Steady-State Bass Magnitudes (`pitchSteadyMagH1`, `MIDI 21..53`, `P4D-22`)**: Provides long-window steady-state bass SNR/masking to `AcousticGrayZoneOracle` & `BusFeatureExtract` without smearing fast STFT attack transients.
3. **Fixed `A10` Tonal Coherence (`pitchSnrDb` + `pitchD2PhiS4`)**: Critical-overlap (`50%`) stride-`s` second phase difference along fixed FFT bins (`s = n_fft / (2 * hop_micro)`) rejects white noise (`< 0.20`) while preserving pure tones (`>= 0.95`):

$$
\Delta^2_s \phi_k(t) = \operatorname{wrap}\!\big(\phi_k(t + s) - 2\phi_k(t) + \phi_k(t - s)\big), \qquad \text{Coh}_s(p) = \left|\frac{1}{M}\sum_{m} e^{j \Delta^2_s \phi(t_m)}\right| \in [0, 1]
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `2` module(s) (`EigenModels.py, HotSpectralDB.py`)
- **Graphify Community Membership**: `Community 6`, `Community 10`, `Community 18`, `Community 46`, `Community 57`, `Community 87`, `Community 149`, `Community 194`, `Community 215`
- **Live AST Footprint**: `35` Graphify symbol nodes, `477` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_spectral_EigenNewton_py["EigenNewton.py (25)"]
    UP_engine_synthesis_BusRobGate_py["BusRobGate.py (14)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (11)"]
    UP_engine_coupled_AcousticGrayZoneOracle_py["AcousticGrayZoneOracle.py (11)"]
    UP_engine_coupled_PosteriorAttributeFuser_py["PosteriorAttributeFuser.py (10)"]
    UP_engine_ropetree_SliceCandidateProposer_py["SliceCandidateProposer.py (10)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_EigenModels_py["EigenModels.py"]
    OW_engine_spectral_HotSpectralDB_py["HotSpectralDB.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Config_py["Config.py (7)"]
    DN_engine_spectral_CQTNMF_py["CQTNMF.py (7)"]
    DN_engine_SchemaBase_py["SchemaBase.py (5)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (3)"]
    DN_engine_Schema_py["Schema.py (1)"]
  end
  UP_engine_spectral_EigenNewton_py --> OW_engine_spectral_EigenModels_py
  UP_engine_PipelineRefinement_py --> OW_engine_spectral_EigenModels_py
  OW_engine_spectral_EigenModels_py --> DN_engine_SchemaBase_py
  OW_engine_spectral_EigenModels_py --> DN_engine_Schema_py
  UP_engine_synthesis_BusRobGate_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_coupled_AcousticGrayZoneOracle_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_coupled_PosteriorAttributeFuser_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_ropetree_SliceCandidateProposer_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_spectral_EigenNewton_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_PipelineRefinement_py --> OW_engine_spectral_HotSpectralDB_py
  OW_engine_spectral_HotSpectralDB_py --> DN_engine_spectral_CQTNMF_py
  OW_engine_spectral_HotSpectralDB_py --> DN_engine_Config_py
  OW_engine_spectral_HotSpectralDB_py --> DN_engine_ingress_HallReverb_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/spectral/EigenNewton.py` | `25` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/synthesis/BusRobGate.py` | `14` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/PipelineRefinement.py` | `11` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/AcousticGrayZoneOracle.py` | `11` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/PosteriorAttributeFuser.py` | `10` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `10` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/synthesis/BusFeatureExtract.py` | `10` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusOuterLoop.py` | `10` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/evaluation/PolarEvaluator.py` | `7` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/spectral/DamperOffsetRefiner.py` | `6` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/GaussNewtonSolver.py` | `6` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |
| `engine/synthesis/BusInnerSolver.py` | `6` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/coupled/CoupledGraphRunner.py` | `5` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/DampedBeliefReinforcement.py` | `5` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/spectral/DualBandInterpolator.py` | `5` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/ropetree/HybridRefiner.py` | `4` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `4` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/PipelineRMSExport.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/evaluation/AudioFlowPolarEvaluator.py` | `1` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Config.py` | `7` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/spectral/CQTNMF.py` | `7` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/SchemaBase.py` | `5` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ingress/HallReverb.py` | `3` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/Schema.py` | `1` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_eigen_models_unit.py` | `17` |
| `tests/test_hot_spectral_db_unit.py` | `14` |
| `tests/test_eigen_newton_unit.py` | `12` |
| `tests/test_s01_hygiene_bugs_polar.py` | `7` |
| `tests/test_pipeline_refinement_contracts.py` | `6` |
| `tests/test_posterior_fuser_unit.py` | `6` |
| `tests/test_w4d2_07_spectral_and_articulation.py` | `6` |
| `tests/test_bus_discrete_refiner_unit.py` | `4` |
| `tests/test_bus_missing_note_unit.py` | `4` |
| `tests/test_cp4b_core_acoustics_unit.py` | `4` |
| `tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py` | `4` |
| `tests/test_s08_t5_stitching_r8.py` | `4` |
| `tests/test_acoustic_gray_zone_unit.py` | `3` |
| `tests/test_bus_feature_extract_unit.py` | `3` |
| `tests/test_dual_band_interpolator_unit.py` | `3` |
| `tests/test_hybrid_refiner_unit.py` | `3` |
| `tests/test_polar_evaluator_unit.py` | `3` |
| `tests/test_s04_statetensor_transkun_rob.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_slice_candidate_proposer_unit.py` | `3` |
| `tests/test_w1_foundation_and_physics_parity.py` | `3` |
| `tests/test_w4d2_11_monotonic_bus_and_dag.py` | `3` |
| `tests/test_bus_inner_solver_unit.py` | `2` |
| `tests/test_bus_outer_loop_unit.py` | `2` |
| `tests/test_urtext_arbitrator_unit.py` | `2` |
| `tests/test_live_kissin_truth_gate.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/EigenModels.py` | `engine.spectral.EigenModels` | `212` | `8` | `C87` | `123` | `0` | `5` | `0` / `3` |
| `engine/spectral/HotSpectralDB.py` | `engine.spectral.HotSpectralDB` | `515` | `13` | `C18` | `354` | `9` | `1` | `2` / `8` |

### `engine/spectral/EigenModels.py`

#### Classes & Complete Data Contracts

##### `GaussNewtonAcousticSolution(FrozenCamelModel)` (`L24`) — Immutable summary of local Inner Continuous Gauss-Newton (TRF) acoustic alignment.

| Field | Type | Default |
|---|---|---|
| `alphaDry` | `float` | `Field(ge=0.0)` |
| `betaWet` | `float` | `Field(ge=0.0)` |
| `lowShelfDb` | `float` | `-` |
| `midGainDb` | `float` | `-` |
| `trebleShelfDb` | `float` | `-` |
| `velocityGamma` | `float` | `Field(gt=0.0)` |
| `objectiveBefore` | `float` | `Field(ge=0.0)` |
| `objectiveAfter` | `float` | `Field(ge=0.0)` |
| `relativeImprovementPct` | `float` | `-` |
| `iterations` | `int` | `Field(ge=0)` |
| `converged` | `bool` | `-` |

##### `MissingNoteEigenCandidate(FrozenCamelModel)` (`L42`) — Physical surplus eigenmode anomaly indicating a likely missed note.

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `offsetSec` | `float` | `Field(gt=0.0)` |
| `midiPitch` | `int` | `Field(ge=21, le=108)` |
| `suggestedInstrumentId` | `NonEmptyStr` | `-` |
| `surplusDb` | `float` | `-` |
| `harmonicCombScore` | `float` | `Field(ge=0.0, le=1.0)` |
| `phaseCoherence` | `float` | `Field(ge=0.0, le=1.0)` |
| `transientFluxRatio` | `float` | `Field(ge=0.0)` |
| `confidence` | `float` | `Field(ge=0.0, le=1.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateSpan` | internal | `L57` | `2` | `() -> MissingNoteEigenCandidate` | - |

##### `SpuriousNoteEigenCandidate(FrozenCamelModel)` (`L63`) — Physical deficit eigenmode anomaly indicating a likely false-positive ghost note.

| Field | Type | Default |
|---|---|---|
| `noteIndex` | `int` | `Field(ge=0)` |
| `measureNumber` | `int` | `Field(ge=1)` |
| `instrumentId` | `NonEmptyStr` | `-` |
| `midiPitch` | `int` | `Field(ge=21, le=108)` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `offsetSec` | `float` | `Field(gt=0.0)` |
| `velocity` | `int` | `Field(ge=1, le=127)` |
| `deficitDb` | `float` | `-` |
| `h1SupportRatio` | `float` | `Field(ge=0.0, le=1.0)` |
| `phaseCoherence` | `float` | `Field(ge=0.0, le=1.0)` |
| `confidence` | `float` | `Field(ge=0.0, le=1.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateSpan` | internal | `L79` | `2` | `() -> SpuriousNoteEigenCandidate` | - |

##### `PairedSwapEigenCandidate(FrozenCamelModel)` (`L85`) — F28 Paired +-1 semitone or +-12 octave swap diagnostic (Zero-Audio-Egress safe).

| Field | Type | Default |
|---|---|---|
| `noteIndex` | `int` | `Field(ge=0)` |
| `measureNumber` | `int` | `Field(ge=1)` |
| `instrumentId` | `NonEmptyStr` | `-` |
| `fromPitch` | `int` | `Field(ge=21, le=108)` |
| `toPitch` | `int` | `Field(ge=21, le=108)` |
| `swapKind` | `Literal['semitone', 'octave']` | `-` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `offsetSec` | `float` | `Field(gt=0.0)` |
| `surplusDb` | `float` | `-` |
| `deficitDb` | `float` | `-` |
| `coherenceDelta` | `float` | `Field(ge=-1.0, le=1.0)` |
| `confidence` | `float` | `Field(ge=0.0, le=1.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateSwap` | internal | `L102` | `4` | `() -> PairedSwapEigenCandidate` | - |

##### `EigenAnomalyReport(FrozenCamelModel)` (`L126`) — Compact immutable symbolic eigen-anomaly summary (Zero-Audio-Egress safe).

| Field | Type | Default |
|---|---|---|
| `gaussNewton` | `GaussNewtonAcousticSolution` | `-` |
| `missingNoteCandidates` | `tuple[MissingNoteEigenCandidate, ...]` | `()` |
| `spuriousNoteCandidates` | `tuple[SpuriousNoteEigenCandidate, ...]` | `()` |
| `pairedSwapCandidates` | `tuple[PairedSwapEigenCandidate, ...]` | `()` |
| `barsAudited` | `int` | `Field(default=0, ge=0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `toAnomalyContext` | **public** | `L135` | `8` | `(maxMissing, maxSpurious, maxSwaps) -> dict[str, Any]` | Serialize ONLY compact symbolic anomaly summaries (NEVER raw DFT/CQT arrays!). |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_cleanRound` | internal | `L10` | `2` | `(val, ndigits) -> float` | Round float cleanly without negative-zero `-0.0` serialization. |
| `_roundSpan` | internal | `L16` | `2` | `(onsetSec, offsetSec) -> tuple[float, float]` | Round `(onsetSec, offsetSec)` to 3 decimals, upgrading precision if rounding collapses duration. |
| `_dedupSpuriousByNote` | internal | `L114` | `3` | `(cands) -> list[SpuriousNoteEigenCandidate]` | Sort spurious candidates strongest-first and retain strongest evidence per `noteIndex`. |

### `engine/spectral/HotSpectralDB.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `MIDI_MIN_88` | `L13` | `21` |
| `MIDI_MAX_88` | `L14` | `108` |
| `N_KEYS_88` | `L15` | `88` |
| `MICRO_HOP_LENGTH` | `L16` | `256` |
| `_RAILSBACK_CENTS` | `L17` | `40.0` |
| `_TRANSKUN_HOP` | `L18` | `1024` |
| `_TRANSKUN_STEP_FRAMES` | `L19` | `345` |
| `_TRANSKUN_PAD_SAMPLES` | `L20` | `352800` |
| `TUNING_RESAMPLE_MIN_CENTS` | `L21` | `6.0` |

#### Classes & Complete Data Contracts

##### `HotSpectralDB` (`L47`) — Local pitch-compressed `float32` spectral database: decimated/CQT bass (`21..53`) + 2-band Hann STFT (`54..108`, `hop=256`).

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
| `pitchSteadyMagH1` | `np.ndarray \| None` | `None` |
| `_globalH1P95` | `float` | `field(default=0.0, init=False, repr=False)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__post_init__` | **public** | `L73` | `3` | `() -> None` | - |
| `_validateMidi88` | internal | `L76` | `2` | `(midiPitch) -> int` | - |
| `midiToCqtBin` | **public** | `L82` | `1` | `(midiPitch) -> int` | Map MIDI pitch onto the canonical `A4=440 Hz` CQT bin index. |
| `wallSecToMicroCoord` | **public** | `L88` | `1` | `(tWallSec) -> float` | - |
| `_pitchStride` | internal | `L91` | `2` | `(midiPitch) -> int` | - |
| `pitchTonalMetrics` | **public** | `L94` | `13` | `(midiPitch, t0Sec, t1Sec, archetype) -> tuple[float, float, float]` | Fixed `A10` tonal gate returning `(cohS4, medFrameSnrDb, gTonal)` on `[t0Sec, t1Sec)`. |
| `pitchPhaseCoherence` | **public** | `L112` | `2` | `(midiPitch, f0Idx, f1Idx, archetype) -> float` | Backward-compatible `A10` tonal evidence on CQT frame indices `[f0Idx, f1Idx)`. |
| `pitchAttackJumpDb` | **public** | `L120` | `9` | `(midiPitch, tSec, preWinSec, atkWinSec) -> float` | Measure `5.805 ms`-resolved attack energy jump `DeltaAtk` (dB) around `tSec` using cached `_globalH1P95`. |
| `frameRmsRelDb` | **public** | `L138` | `5` | `(t0Sec, t1Sec) -> tuple[float, float]` | H-08: Return `(localRmsDb, localRmsDb - globalMedianRmsDb)` over `[t0Sec, t1Sec)`. |
| `bandMaskingRatioDb` | **public** | `L150` | `13` | `(midiPitch, t0Sec, t1Sec) -> float` | H-08: Simultaneous Band Masking Ratio (dB) of nearby & sub-octave maskers vs target `midiPitch`. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `transkunFrameToWallSec` | **public** | `L24` | `8` | `(segIdx, frameIdx, tuningCents, sampleRate, timeScale) -> float` | Map Transkun V2 `(segIdx, frameIdx)` to non-negative wall-clock seconds aligned with `NeuralPiano`. |
| `_bandSearchBounds` | internal | `L171` | `1` | `(fHz, df, nFreqBins) -> tuple[int, int]` | Railsback `+-max(1 bin, 40 cents)` bin search window `[lo, hi]` inclusive. |
| `_padShortSegment` | internal | `L181` | `4` | `(ySeg, minLen) -> np.ndarray` | Pad ultra-short segments with reflect mode (matching STFT center=True) instead of abrupt zero-padding. |
| `_extractBandFeatures` | internal | `L189` | `8` | `(stftComplex, midiList, sr, nFft, winLength, microHop, tuneScale, outH1, outH2, outSnr, outD...` | Compress one STFT band `[nFreq, T]` (`complex64`) into coherent-gain normalized `[88, T]` `float32` features. |
| `_computeMicroPitchBank` | internal | `L233` | `9` | `(audioF32, sr, microHop, tuneScale) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,...` | Compute coherent-gain normalized multi-resolution Gabor STFT bank `[88, T_micro]` (`float32`). |
| `_applyDecimatedBassH1` | internal | `L328` | `12` | `(audioF32, sr, microHop, tuneScale, outH1) -> None` | Resolve `MIDI 21..53` semitone selectivity via 4x decimated STFT (`df=0.67/1.35 Hz`) preserving sharp attack. |
| `_applyCqtBassFeatures` | internal | `L361` | `12` | `(vCqt, cqtCfg, cqtFreqs, sr, microHop, outH2, outSnr, outSteadyH1) -> None` | Populate semitone-resolved steady-state bass SNR & H2 (`MIDI 21..53`) from calibrated `vCqt`. |
| `_prepareMonoAudioF32` | internal | `L430` | `9` | `(audio, sr, hop) -> np.ndarray` | Validate audio & CQT sampling parameters and return contiguous finite mono `float32` waveform. |
| `_validatePrecomputedCqt` | internal | `L451` | `10` | `(vObsPrecomputed, cqtCfg, nSamples, tuning, vObsTuningBins) -> np.ndarray` | Validate shape, finiteness, non-negativity, and tuning alignment of `vObsPrecomputed` against `cqtCfg`. |
| `buildHotSpectralDb` | **public** | `L475` | `7` | `(audio, cqtCfg, hallProfile, vObsPrecomputed, vObsTuningBins) -> HotSpectralDB` | Build pitch-compressed `float32` Multi-Resolution Hot Spectral Database (`hop=256`). |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [23. MIDI Seed Fusion](23-MIDI-Seed-Fusion.md) | Next: [25. Continuous Gauss-Newton Optimizer](25-Continuous-Gauss-Newton-Optimizer.md)
