# 24. Hot Float64 Complex Spectral DB

> Tuning-shifted 64-bit complex CQT store and harmonic phase-coherence queries in `HotSpectralDB.py`.

## Motivation: Zero-Recomputation Acoustic Evidence

During Stage 2 refinement, multiple subsystems (Dual-Band Interpolator, Gauss-Newton Optimizer, Eigen-Anomaly Detector, and Dual-Clock Bus) need high-precision magnitude and phase queries at arbitrary `(midiPitch, frameRange)` slices. Computing `librosa.cqt` repeatedly would bottleneck CPU execution.

## Architecture of `HotSpectralDB`

`engine/spectral/HotSpectralDB.py` precomputes **once per recovery run**:

1. **Tuning-Shifted Complex CQT (`cqtComplex`, `cqtMag`)**: Computed in `complex128` / `float64` on a frequency grid shifted precisely by `hallProfile.tuningBins` so `cqtFreqsHz[0] = fmin_440 * 2^(tuningBins / binsPerOctave)`.
2. **Instantaneous Frequency & Phase Coherence (`pitchPhaseCoherence`)**: Measures temporal phase stability of a candidate pitch's fundamental bin across frames `[f0, f1]`:

$$
\text{Coh}(p, f_0, f_1) = \left|\frac{1}{f_1 - f_0} \sum_{t=f_0}^{f_1-1} \exp\!\left(j \left(\Delta\phi_p(t) - \bar{\omega}_p\right)\right)\right| \in [0, 1]
$$

   Real struck/bowed notes exhibit crisp phase coherence (`>= 0.55`), whereas concert-hall diffuse noise or reverb tails exhibit low phase coherence (`< 0.35`).
3. **Bar-Slice Energy & Harmonic Support Queries**: Provides $O(1)$ NumPy slice lookups for fundamental `H1` support, surplus/deficit dB residuals, and spectral flux onset peaks.

## Mathematical Formulations & Float64 Hot Spectral Cache

`HotSpectralDB.py` and `EigenModels.py` precompute **float64 Constant-Q energy tensors**, **log-magnitude gradients**, and **harmonic-comb projections** once per recording so inner-bus and Gauss-Newton queries run in `$O(1)$` slice lookups:

$$
E_{\text{harm}}(p, t) = \sum_{h=1}^{H} w_h \, V\big(k(p) + \lfloor 36 \log_2 h \rceil,\; t\big), \qquad \nabla_t V_{k,t} = \frac{V_{k, t+1} - V_{k, t-1}}{2 \Delta t_{\text{frame}}}
$$

- **Tuning-Shifted Lookup**: Shifts `k(p)` continuously by `hallProfile.tuningBins` so every downstream energy query operates in **zero-detuning concert coordinates**.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `2` module(s) (`EigenModels.py, HotSpectralDB.py`)
- **Graphify Community Membership**: `Community 5`, `Community 8`, `Community 14`, `Community 102`
- **Live AST Footprint**: `11` Graphify symbol nodes, `115` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_spectral_EigenNewton_py["EigenNewton.py (22)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (10)"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (5)"]
    UP_engine_ropetree_SliceCandidateProposer_py["SliceCandidateProposer.py (3)"]
    UP_engine_synthesis_BusFeatureExtract_py["BusFeatureExtract.py (3)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (2)"]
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
  UP_engine_PipelineRMSExport_py --> OW_engine_spectral_EigenModels_py
  OW_engine_spectral_EigenModels_py --> DN_engine_Schema_py
  OW_engine_spectral_EigenModels_py --> DN_engine_spectral_GaussNewtonSolver_py
  UP_engine_spectral_EigenNewton_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_PipelineRefinement_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_ropetree_SliceCandidateProposer_py --> OW_engine_spectral_HotSpectralDB_py
  UP_engine_synthesis_BusFeatureExtract_py --> OW_engine_spectral_HotSpectralDB_py
  OW_engine_spectral_HotSpectralDB_py --> DN_engine_spectral_CQTNMF_py
  OW_engine_spectral_HotSpectralDB_py --> DN_engine_Config_py
  OW_engine_spectral_HotSpectralDB_py --> DN_engine_ingress_HallReverb_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/spectral/EigenNewton.py` | `22` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/PipelineRefinement.py` | `10` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/synthesis/BusOuterLoop.py` | `5` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `3` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/synthesis/BusFeatureExtract.py` | `3` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/PipelineRMSExport.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ropetree/HybridRefiner.py` | `2` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/spectral/DualBandInterpolator.py` | `2` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `2` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/Pipeline.py` | `1` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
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

- **Indirectly verified**: exercised via end-to-end pipeline suites (`test_export_roundtrip.py`, `test_stage3b_heatmap_and_ensemble.py`, `test_wp1_stateless_dual_sphere.py`).

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/EigenModels.py` | `engine.spectral.EigenModels` | `126` | `4` | `C5` | `49` | `0` | `4` | `0` / `0` |
| `engine/spectral/HotSpectralDB.py` | `engine.spectral.HotSpectralDB` | `166` | `6` | `C8` | `66` | `0` | `1` | `1` / `0` |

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

#### Classes & Complete Data Contracts

##### `HotSpectralDB` (`L19`) — Local-only highest-precision `float64` Multi-Resolution Spectral Database:

| Field | Type | Default |
|---|---|---|
| `sampleRate` | `int` | `-` |
| `hopLength` | `int` | `-` |
| `frameDurationSec` | `float` | `-` |
| `tuningBins` | `float` | `-` |
| `vCqt` | `np.ndarray` | `-` |
| `cqtFreqsHz` | `np.ndarray` | `-` |
| `stftHiMag` | `np.ndarray` | `-` |
| `stftHiPhaseCoh` | `np.ndarray` | `-` |
| `stftHiFreqsHz` | `np.ndarray` | `-` |
| `transientFlux` | `np.ndarray` | `-` |
| `tuningCents` | `float` | `0.0` |
| `referenceA4Hz` | `float` | `440.0` |
| `binsPerOctave` | `int` | `36` |
| `fminMidi` | `int` | `24` |
| `barCache` | `dict[int, dict[str, np.ndarray]]` | `field(default_factory=dict)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `midiToCqtBin` | **public** | `L45` | `1` | `(midiPitch) -> int` | Map MIDI pitch onto the tuning-compensated canonical `A4=440 Hz` CQT bin index. |
| `pitchPhaseCoherence` | **public** | `L52` | `4` | `(midiPitch, f0Idx, f1Idx) -> float` | Measure narrowband sinusoidal phase coherence (instantaneous-frequency circular resultant length `\\|mean_t exp(j * d2phi_t)\\|`) around... |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `buildHotSpectralDb` | **public** | `L82` | `6` | `(audio, cqtCfg, hallProfile, vObsPrecomputed) -> HotSpectralDB` | Build the local-only `float64` Multi-Resolution Reassigned DFT + CQT Hot Database. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [23. MIDI Seed Fusion](23-MIDI-Seed-Fusion.md) | Next: [25. Continuous Gauss-Newton Optimizer](25-Continuous-Gauss-Newton-Optimizer.md)
