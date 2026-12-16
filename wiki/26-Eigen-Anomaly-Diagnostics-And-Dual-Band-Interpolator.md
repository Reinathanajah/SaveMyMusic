# 26. Eigen-Anomaly Diagnostics & Dual-Band Pedal Interpolator

> Residual eigen-decomposition (`EigenNewton.py`, `EigenModels.py`) and dual-band per-note pedal demudding (`DualBandInterpolator.py`).

## Eigen-Anomaly Diagnostics (`EigenNewton.py` & `EigenModels.py`)

After Gauss-Newton continuous alignment, remaining high-residual bars contain discrete transcription errors (missing notes, spurious ghost notes, or +-1 semitone / octave pitch swaps). `engine/spectral/EigenNewton.py` analyzes the signed residual spectrogram $R = V_{\text{obs}} - \hat{V}$ and its principal spectral modes to produce strictly typed `EigenAnomalyReport` diagnostics (models extracted into `engine/spectral/EigenModels.py`):

- **`MissingNoteCandidate`**: Positive residual surplus (`surplusDb >= +4.5 dB`) backed by strong `HotSpectralDB.pitchPhaseCoherence` and local onset flux.
- **`SpuriousNoteCandidate`**: Negative residual deficit (`deficitDb <= -6.0 dB`) with weak fundamental `h1Support`.
- **`PairedSwapCandidate`**: Simultaneous nearby deficit on predicted pitch $p_{\text{from}}$ and surplus on pitch $p_{\text{to}}$ with positive `coherenceDelta`, pinpointing exact semitone/octave mis-assignments for DNA-verified or BYOK symbolic review.

## Dual-Band Per-Note Interpolation & Pedal Demudder (`DualBandInterpolator.py`)

Heavy concert-hall reverberation and sustain pedal (`CC64`) wash together sustained harmonic decay with crisp foreground note attacks. `engine/spectral/DualBandInterpolator.py` separates each note's acoustic evidence into:
- **Transient / Attack Band**: Drives sharp articulation and onset energy measurements.
- **Sustain / Decay Band**: Compensates for `hallRt60Sec` tail overlap and active sustain pedal de-mudding (`enablePedalDemudder`), refining per-note effective duration and dynamic energy without erasing genuine legato phrasing.

## Mathematical Formulations & Spectral Hessian Eigen-Anomalies

`EigenNewton.py` and `DualBandInterpolator.py` inspect the **local Gauss-Newton Hessian** `H_GN = J^T W J` to flag **ill-conditioned pitch collisions** (e.g., octave/fifth masking or hall smear) via its **condition number** `kappa(H_GN)` and **minimum eigenvalue** `lambda_min`:

$$
\kappa(H_{\text{GN}}) = \frac{\lambda_{\max}(H_{\text{GN}})}{\lambda_{\min}(H_{\text{GN}}) + \epsilon}
$$

- **Dual-Band Envelope Interpolation & `R8` RT60 Pedal Consolidation (`S08 / WP-N3`)**: Separates **low-frequency harmonic fundamental energy** (`f <= fSplit`) from **high-frequency attack transient brilliance** (`f > fSplit`), removes concert-hall sustain overhang (`min(0.18, 0.08 * hallRt60Sec)` when `hallRt60Sec >= 1.0 s`) + RT60-scaled harmonic flush gap (`flushGapSec`) inside `_demudPedalsHarmonicHalfpedal`, adds causal hall-decay threshold compensation (`hallBias = min(0.16, 0.08 * max(0, hallRt60Sec - 0.8))`) to gap-bridge articulation refinement, and supports `skipOnsetShift = True` on solo piano so `T5` remains the sole onset writer.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `3` module(s) (`DualBandInterpolator.py, EigenNewton.py, PedalCleaner.py`)
- **Graphify Community Membership**: `Community 25`, `Community 53`, `Community 76`, `Community 82`
- **Live AST Footprint**: `43` Graphify symbol nodes, `418` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (4)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (4)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (1)"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (1)"]
    UP_engine_ropetree_SliceCandidateProposer_py["SliceCandidateProposer.py (1)"]
    UP_engine_synthesis_BusDiscreteRefiner_py["BusDiscreteRefiner.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_DualBandInterpolator_py["DualBandInterpolator.py"]
    OW_engine_spectral_EigenNewton_py["EigenNewton.py"]
    OW_engine_spectral_PedalCleaner_py["PedalCleaner.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (50)"]
    DN_engine_spectral_EigenModels_py["EigenModels.py (16)"]
    DN_engine_Config_py["Config.py (10)"]
    DN_engine_spectral_GaussNewtonSolver_py["GaussNewtonSolver.py (10)"]
    DN_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (8)"]
    DN_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py (7)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_spectral_DualBandInterpolator_py
  OW_engine_spectral_DualBandInterpolator_py --> DN_engine_Schema_py
  OW_engine_spectral_DualBandInterpolator_py --> DN_engine_Config_py
  OW_engine_spectral_DualBandInterpolator_py --> DN_engine_spectral_HotSpectralDB_py
  UP_engine_PipelineRefinement_py --> OW_engine_spectral_EigenNewton_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_spectral_EigenNewton_py
  UP_engine_PipelineRMSExport_py --> OW_engine_spectral_EigenNewton_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_spectral_EigenNewton_py
  UP_engine_ropetree_SliceCandidateProposer_py --> OW_engine_spectral_EigenNewton_py
  OW_engine_spectral_DualBandInterpolator_py --> OW_engine_spectral_EigenNewton_py
  UP_engine_synthesis_BusDiscreteRefiner_py --> OW_engine_spectral_EigenNewton_py
  OW_engine_spectral_EigenNewton_py --> DN_engine_Schema_py
  OW_engine_spectral_EigenNewton_py --> DN_engine_spectral_EigenModels_py
  OW_engine_spectral_EigenNewton_py --> DN_engine_spectral_GaussNewtonSolver_py
  OW_engine_spectral_EigenNewton_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_spectral_EigenNewton_py --> DN_engine_spectral_HotSpectralDB_py
  OW_engine_spectral_EigenNewton_py --> DN_engine_Config_py
  OW_engine_spectral_DualBandInterpolator_py --> OW_engine_spectral_PedalCleaner_py
  OW_engine_spectral_PedalCleaner_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineRefinement.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `4` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineRMSExport.py` | `1` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ropetree/HybridRefiner.py` | `1` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `1` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `1` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusFeatureExtract.py` | `1` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusInnerSolver.py` | `1` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusOuterLoop.py` | `1` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `50` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/spectral/EigenModels.py` | `16` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/Config.py` | `10` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/spectral/GaussNewtonSolver.py` | `10` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |
| `engine/spectral/HotSpectralDB.py` | `8` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/ropetree/OrchestrationPrior.py` | `7` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/calibration/DeTailStore.py` | `5` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/ingress/CodecProfile.py` | `3` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `7` |
| `tests/test_all_features_and_byok_isolated.py` | `6` |
| `tests/test_s08_t5_stitching_r8.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_transition_step4_eigen_newton_byok.py` | `3` |
| `tests/test_sprint3_pedal_deinflation.py` | `1` |
| `tests/test_sprint8_tuning_detail_codec.py` | `1` |
| `tests/test_wp3_dual_clock_bus.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/DualBandInterpolator.py` | `engine.spectral.DualBandInterpolator` | `307` | `12` | `C25` | `100` | `0` | `1` | `1` / `9` |
| `engine/spectral/EigenNewton.py` | `engine.spectral.EigenNewton` | `540` | `12` | `C53` | `245` | `0` | `1` | `1` / `16` |
| `engine/spectral/PedalCleaner.py` | `engine.spectral.PedalCleaner` | `224` | `10` | `C76` | `73` | `0` | `0` | `0` / `9` |

### `engine/spectral/DualBandInterpolator.py`

#### Classes & Complete Data Contracts

##### `DualBandInterpolationReport` (`L16`)

| Field | Type | Default |
|---|---|---|
| `notesInterpolated` | `int` | `-` |
| `fakeStaccatosCleared` | `int` | `-` |
| `legatoSlursRestored` | `int` | `-` |
| `softStemsClarified` | `int` | `-` |
| `pedalsBefore` | `int` | `-` |
| `pedalsAfter` | `int` | `-` |
| `pedalCoverageBeforePct` | `float` | `-` |
| `pedalCoverageAfterPct` | `float` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_harmonicEnergyProfile` | internal | `L27` | `3` | `(vCqt, midiPitch, f0, f1, cqtCfg) -> np.ndarray` | Extract 1D frame-by-frame harmonic energy (`0.65*H1 + 0.35*H2`) for one note in `[f0, f1)`. |
| `_clusterChordNotes` | internal | `L52` | `3` | `(seq) -> list[list[NoteEvent]]` | Group simultaneous chord notes (<= 16 ms) so inter-note interpolation acts on sequential events. |
| `_transientOnsetShift` | internal | `L66` | `5` | `(flux, fOn, nFrames, fluxP50, fsec) -> float` | Band 1 (Fast 1024-pt Transient): gentle sub-frame onset snap (+-1 frame) onto a crisp isolated hammer peak. |
| `_gapBridgeRatio` | internal | `L77` | `4` | `(vCqt, lead, fOn, tOn, ioi, fsec, nFrames, cqtCfg) -> float` | Band 2 (High-Freq 4096-pt / CQT Harmonic Sustain): dual-band bridge ratio across [n_i .. n_{i+1}]. |
| `_refineStaccato` | internal | `L99` | `12` | `(lead, instId, ioi, dpNext, gapBridgeRatio, attackSharpness, hallBias) -> tuple[str, bool, b...` | Returns `(new_articulation, slur_restored, fake_staccato_cleared)`. |
| `_refineSoftConnection` | internal | `L122` | `7` | `(lead, ioi, dpNext, gapBridgeRatio, leadRawDur, hallBias) -> bool` | Restore cantabile/melodic legato slurs where Band 2 harmonic energy bridges across the boundary. |
| `_refineClusterArticulation` | internal | `L138` | `7` | `(lead, instId, nxtGrp, ioi, gapBridgeRatio, attackSharpness, hallBias) -> tuple[str, int, int]` | Dual-Band Articulation Refinement. Returns `(new_art, slurs_restored, fake_staccatos_cleared)`. |
| `_emitClusterNotes` | internal | `L159` | `5` | `(grp, onsetShift, newArt, attackSharpness) -> tuple[list[NoteEvent], int]` | Soft-Stem Clarity & Attack Preservation (no muffled < 38 velocity wash on melodic notes!). |
| `_interpolateStream` | internal | `L189` | `6` | `(instId, seq, hotDb, fluxP50, cqtCfg, counts, hallRt60Sec, skipOnsetShift) -> list[NoteEvent]` | - |
| `applyDualBandPerNoteInterpolation` | **public** | `L227` | `11` | `(graph, hotDb, audio, sampleRate, cqtCfg, hallRt60Sec, enablePedalDemudder, skipOnsetShift)...` | Dual-Band Per-Note Interpolator (Fast-Time 1024-pt Transient Band + High-Freq 4096-pt Harmonic Sustain Band) operating directly between n... |

### `engine/spectral/EigenNewton.py`

#### Classes & Complete Data Contracts

##### `_EigenContext` (`L33`) — Shared read-only spectral state for one eigen-anomaly audit.

| Field | Type | Default |
|---|---|---|
| `hotDb` | `HotSpectralDB` | `-` |
| `Vo` | `np.ndarray` | `-` |
| `vPred` | `np.ndarray` | `-` |
| `rSigned` | `np.ndarray` | `-` |
| `nBins` | `int` | `-` |
| `T` | `int` | `-` |
| `wPitch` | `np.ndarray` | `-` |
| `pitchHasCol` | `np.ndarray` | `-` |
| `fsec` | `float` | `-` |
| `fluxMed` | `float` | `-` |
| `noiseFloor` | `float` | `-` |
| `bpo` | `float` | `-` |
| `fminHz` | `float` | `-` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `midiBin` | **public** | `L50` | `1` | `(p) -> int` | - |
| `hzBin` | **public** | `L54` | `1` | `(fHz) -> int` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_buildPitchEigenmodes` | internal | `L58` | `4` | `(keys, wSustain, weights, nBins) -> tuple[np.ndarray, np.ndarray]` | Composite unit-L2 pitch eigenmode matrix W_pitch (nBins x 88) across all preset instruments. |
| `_selectAuditBars` | internal | `L80` | `4` | `(graph, flaggedBars, maxBarsToAudit) -> list[ResidualBar]` | Select top dirty bars (or synthetic 4-beat bars across the duration if none supplied). |
| `_missingAlreadyProposed` | internal | `L106` | `7` | `(candPitch, tOn, rb, barNotesIndexed, missingCands) -> bool` | Skip if this pitch already exists within +-0.22s OR was already proposed in this bar. |
| `_isSympatheticOvertone` | internal | `L123` | `4` | `(barNotesIndexed, candPitch, tOn) -> bool` | Candidate sits +12/+19/+24/+28/+31 above a loud, still-sounding active note. |
| `_harmonicCombHits` | internal | `L137` | `4` | `(ctx, candPitch, absF0, absF1, barPeak) -> float` | Weighted H1 + H2 + H3 harmonic comb support. |
| `_onsetSurplusDb` | internal | `L151` | `4` | `(ctx, candPitch, absF0, absF1, barPeak) -> float \| None` | Fresh-attack surplus in dB over the prediction, or None when rejected by the onset/surplus guards. |
| `_suggestInstrument` | internal | `L166` | `8` | `(preset, candPitch) -> str` | Assign best playable preset instrument by pitch range (RH vs LH for piano). |
| `_missingPriorAdjust` | internal | `L175` | `5` | `(prior, suggInst, candPitch, tOn, barNotesIndexed) -> float` | R3: Mild bounded Bayesian voice-leading prior calibration for missing-note candidates. |
| `_evaluateMissingWindow` | internal | `L193` | `10` | `(ctx, rb, eProj, relF, winF, bf0, barPeak, barNotesIndexed, preset, missingCands, prior) ->...` | - |
| `_detectMissingInBar` | internal | `L250` | `4` | `(ctx, rb, bf0, bf1, barNotesIndexed, preset, missingCands, prior) -> None` | A. Positive eigenmode surplus (likely missing notes) via beat-scale sub-windows (~0.35s). |
| `_observedNoteEnergy` | internal | `L278` | `3` | `(ctx, n, nf0, nf1) -> tuple[float, float, int, int]` | Fundamental H1 (and H2 for low bass notes <= 45 whose energy peaks at H2) observed energy. |
| `_evaluateSpuriousNote` | internal | `L292` | `12` | `(ctx, rb, nIdx, n, barPeakObs, codecProfile) -> SpuriousNoteEigenCandidate \| None` | - |
| `_detectSpuriousInBar` | internal | `L345` | `3` | `(ctx, rb, bf0, bf1, barNotesIndexed, codecProfile, spuriousCands) -> None` | B. Negative eigenmode deficit (likely false-positive ghost notes). |
| `_pairSwapCandidates` | internal | `L362` | `9` | `(spuriousCands, missingCands) -> list[PairedSwapEigenCandidate]` | C. Pair simultaneous (spurious, missing) candidates at +-1 semitone or +-12 octave into swap diagnostics. |
| `_buildEigenContext` | internal | `L406` | `2` | `(graph, hotDb, cqtCfg, gn, vObs, vDry, vWet, weights, keys, wSustain) -> _EigenContext` | Build EQ- and gain-aligned predicted spectrogram for clean physical residual extraction. |
| `_captureEigenPitchEnergy` | internal | `L448` | `2` | `(ctx) -> np.ndarray` | H-08: Compress `[nBins, T_cqt]` Vo & vPred into `float16[2, 88, T_cqt]` (~3.3 MB). |
| `analyzeEigenAnomaliesAndGaussNewton` | **public** | `L459` | `11` | `(graph, hotDb, preset, store, cqtCfg, codecProfile, prior, flaggedBars, maxBarsToAudit, vSyn...` | Unified Hot `float64` Reassigned-DFT Eigenmode + Inner Gauss-Newton Acoustic Analyzer: |

### `engine/spectral/PedalCleaner.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_mergeTinySustainFragments` | internal | `L8` | `4` | `(rawSustain) -> list[list[float]]` | Keep real pianist foot lifts intact; only coalesce ultra-tiny (< 0.04s) duplicate fragments. |
| `_harmonicBassCuts` | internal | `L21` | `8` | `(notes) -> list[float]` | Harmonic bass change flutter cuts (`midi <= 54`, >= 0.35s) flush old harmony every half-bar/beat. |
| `_isRapidStepwiseRun` | internal | `L39` | `3` | `(allPitches, idxLo, idxHi, localRate) -> bool` | Rapid stepwise scale detector (e.g. concert octave/monophonic scale run): lift pedal! |
| `_applyHalfPedalDuty` | internal | `L49` | `5` | `(a, segEnd, localRate) -> float` | Concert half-pedal clarity duty-cycle on dense chromatic washes (62% duty, max 0.68s). |
| `_splitSustainSpan` | internal | `L58` | `8` | `(s0, e0, conf, harmCuts, allOnsets, allPitches, durationSec, flushGapSec) -> list[PedalEvent]` | - |
| `_trimHallOverhangSpan` | internal | `L95` | `10` | `(s0, e0, audio, sampleRate, hallRt60Sec) -> float` | R8: Remove concert-hall tail overhang (`min(0.18, 0.08 * RT60)`) & silent tail fade on CC64 spans. |
| `_unaCordaSpanVelocityOk` | internal | `L119` | `10` | `(sF, eF, notes, maxMedianVel, durationSec) -> bool` | Reject bogus loud una_corda spans (median vel > 78, or full-piece >=65% span with median >= 64). |
| `_debounceUnaCorda` | internal | `L144` | `9` | `(rawUna, durationSec, minGapSec, minSpanSec, notes, maxMedianVel) -> list[PedalEvent]` | FIX-03b + H-06: Merge CC67 gaps < 1.5s, drop micro-chatter < 1.5s, and reject loud (vel > 78) spans. |
| `_demudPedalsHarmonicHalfpedal` | internal | `L182` | `10` | `(pedals, notes, audio, sampleRate, durationSec, hallRt60Sec) -> list[PedalEvent]` | Sprint 3 + R8 + FIX-03b RT60-Aware Sustain & Una Corda Pedal Cleaner: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [25. Continuous Gauss-Newton Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) | Next: [27. Grid Viterbi DP Quantizer](27-Grid-Viterbi-DP-Quantizer.md)
