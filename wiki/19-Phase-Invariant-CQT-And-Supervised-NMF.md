# 19. Phase-Invariant CQT & BLAS Supervised NMF

> 36-bpo 7-octave CQT, locked-basis KL-NMF, overtone peeling (+12/+19/+28), sustained-peak clamping, and bow-attack onset backtracking.

## Phase-Invariant Multi-Resolution CQT

`engine/spectral/CQTNMF.py` transforms mono 44.1 kHz audio into a non-negative, phase-invariant Constant-Q magnitude spectrogram $V \in \mathbb{R}_+^{252 \times T}$ (`fmin = C1 = 32.70 Hz`, `binsPerOctave = 36` = 3 bins/semitone, `nOctaves = 7`, `hopLength = 512` = `11.61 ms/frame`). Zero-padding guarantees `_MIN_CQT_SAMPLES = 131072` so lowest-octave windows never underflow on short clips.

## BLAS-Vectorized Locked-Basis Supervised NMF

Given calibrated instrument sustain basis $W_{\text{fixed}} \in \mathbb{R}_+^{252 \times K}$ from `DeTailStore` (each column L1-normalized) plus $K_{\text{noise}}$ free adaptive noise columns $W_{\text{noise}}$, `runSupervisedNmf` minimizes KL divergence with L1 sparsity $\lambda_1$ via pure BLAS `dgemm` multiplicative updates:

$$
H \leftarrow H \odot \frac{W^\top (V / (WH + \epsilon))}{W^\top \mathbf{1} + \lambda_1 + \epsilon}
$$

$W_{\text{fixed}}$ stays strictly locked while only $W_{\text{noise}}$ adapts (under stronger `2.5x` sparsity penalty so real pitched energy prefers calibrated instrument columns).

## Acoustic De-Ghosting & Slow-Attack Decoding

`decodeActivationsToNotes` converts continuous activations $H$ into clean `NoteEvent` objects through six physical stages:

1. **Bottom-Up Low-Register Anchoring**: Attenuates bass templates (`midi <= 55`) lacking local $f_0$ energy (`< 4%` of frame peak).
2. **Top-Down Harmonic Overtone Peeling (`_peelHarmonicOvertones`)**: Suppresses cross-instrument `+12/+19` overtones (`< 0.42x`), same-instrument `+12/+19` self-overtones (`< 0.58x`), and ultra-weak `+28` bass 5th-harmonic bleed (`< 0.09x`) by `0.10x`.
3. **7-Frame Median Smoothing + Cross-Instrument & Vibrato Sideband Pruning**: Removes transient jitter, same-pitch cross-instrument bleed (`< 58%`), and $\pm 1$ semitone vibrato sidebands (`< 50%`).
4. **Transient-Clamped Sustained Peaks (`_effectiveInstrumentPeaks`)**: Uses `minimum_filter1d` of width `minFrames` to cap single-frame boundary/click spikes at `2.0x` sustained peak so brief clicks cannot inflate thresholds and erase steady notes.
5. **Coherent Per-Instrument Thresholding**: Active instruments passing `instPeak >= instrumentActivityRatio * globalPeak` use `threshOn = max(absFloor, activationRelThreshold * instrumentActivityRatio * gpEff, activationRelThreshold * instPeak)` so loud bass instruments (e.g., MuseSounds Cello) never starve quieter upper melodies (Violin).
6. **Hysteresis (`0.40 * threshOn`) + Bow-Attack Onset Backtracking (`_backtrackAttackRamps`)**: Walks confirmed spans leftward down to `0.25 * threshOn` to recover true string/wind bow-touch onsets without introducing false positives.

## Mathematical Formulations & Physical De-Ghosting Equations

`CQTNMF.py` solves **locked-basis KL-divergence Supervised NMF** minimizing `D_KL(V || W H) + lambda_1 ||H||_1` with fixed calibrated templates `W_fixed` (`252 x K`) and adaptive residual noise basis `W_noise`:

$$
H \leftarrow H \odot \frac{W^\top \big(V \oslash (W H + \epsilon)\big)}{W^\top \mathbf{1} + \lambda_1 + \epsilon}, \qquad W_{\text{noise}} \leftarrow W_{\text{noise}} \odot \frac{\big(V \oslash (W H + \epsilon)\big) H_{\text{noise}}^\top}{\mathbf{1} H_{\text{noise}}^\top + 2.5 \lambda_1 + \epsilon}
$$

- **Transient-Clamped Sustained Peak (`_effectiveInstrumentPeaks`)**: Prevents brief 3-4 frame CQT clicks from inflating thresholds and erasing steady notes:

$$
p_i^{\text{sus}} = \max_t \big(\operatorname{min\_filter}_{L_{\min}}(H_i)[t]\big), \qquad \tilde{p}_i = \min\big(p_i^{\text{raw}},\; 2.0 \cdot p_i^{\text{sus}}\big)
$$

- **Coherent Per-Instrument Onset Gate**: Prevents loud instruments (MuseSounds Cello) from starving quiet upper lines (Violin):

$$
\theta_{\text{on}}(i) = \max\!\big(\theta_{\text{abs}},\; \alpha_{\text{rel}} \cdot r_{\text{act}} \cdot g_{\text{eff}},\; \alpha_{\text{rel}} \cdot \tilde{p}_i\big), \qquad \theta_{\text{off}}(i) = 0.40\,\theta_{\text{on}}(i), \qquad \theta_{\text{ramp}}(i) = 0.25\,\theta_{\text{on}}(i)
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `2` module(s) (`CQTNMF.py, __init__.py`)
- **Graphify Community Membership**: `Community 4`, `Community 36`, `Community 90`
- **Live AST Footprint**: `20` Graphify symbol nodes, `252` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_ropetree_RopeCoordinator_py["RopeCoordinator.py (10)"]
    UP_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (7)"]
    UP_engine_calibration_MuseScoreOracle_py["MuseScoreOracle.py (5)"]
    UP_engine_ingress_HallReverb_py["HallReverb.py (4)"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (4)"]
    UP_engine_synthesis_DynamicMixerSolver_py["DynamicMixerSolver.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_CQTNMF_py["CQTNMF.py"]
    OW_engine_spectral___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Config_py["Config.py (15)"]
    DN_engine_Schema_py["Schema.py (11)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (4)"]
    DN_engine_spectral_MIDISeed_py["MIDISeed.py (3)"]
    DN_engine_calibration_VoiceAllocator_py["VoiceAllocator.py (1)"]
  end
  UP_engine_ropetree_RopeCoordinator_py --> OW_engine_spectral_CQTNMF_py
  UP_engine_spectral_HotSpectralDB_py --> OW_engine_spectral_CQTNMF_py
  UP_engine_calibration_MuseScoreOracle_py --> OW_engine_spectral_CQTNMF_py
  OW_engine_spectral___init___py --> OW_engine_spectral_CQTNMF_py
  UP_engine_ingress_HallReverb_py --> OW_engine_spectral_CQTNMF_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_spectral_CQTNMF_py
  UP_engine_synthesis_DynamicMixerSolver_py --> OW_engine_spectral_CQTNMF_py
  OW_engine_spectral_CQTNMF_py --> DN_engine_Config_py
  OW_engine_spectral_CQTNMF_py --> DN_engine_Schema_py
  OW_engine_spectral_CQTNMF_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_spectral_CQTNMF_py --> DN_engine_calibration_VoiceAllocator_py
  OW_engine_spectral___init___py --> DN_engine_spectral_MIDISeed_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ropetree/RopeCoordinator.py` | `10` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/spectral/HotSpectralDB.py` | `7` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/calibration/MuseScoreOracle.py` | `5` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/ingress/HallReverb.py` | `4` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/ropetree/HybridRefiner.py` | `4` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `4` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/Pipeline.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/BarPacker.py` | `3` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/LaplaceShard.py` | `3` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/synthesis/BusOuterLoop.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/ResidualEvaluator.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Config.py` | `15` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/Schema.py` | `11` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/calibration/DeTailStore.py` | `4` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/spectral/MIDISeed.py` | `3` | [23-MIDI-Seed-Fusion](23-MIDI-Seed-Fusion.md) |
| `engine/calibration/VoiceAllocator.py` | `1` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_spectral.py` | `9` |
| `tests/test_sprint8_tuning_detail_codec.py` | `9` |
| `tests/test_dynamic_mixer_solver.py` | `3` |
| `tests/test_internal_dry_grid_subtraction_dual.py` | `3` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `3` |
| `tests/test_transition_step3_sphere_and_musescore_adapter.py` | `3` |
| `tests/test_transition_step5_dual_winter_wind_full.py` | `3` |
| `tests/test_unit1a_ingress_hall_tuning_codec.py` | `3` |
| `tests/test_yourmt3_loader_and_cache.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/CQTNMF.py` | `engine.spectral.CQTNMF` | `522` | `13` | `C36` | `243` | `2` | `0` | `7` / `11` |
| `engine/spectral/__init__.py` | `engine.spectral` | `16` | `0` | `C36` | `9` | `0` | `0` | `0` / `0` |

### `engine/spectral/CQTNMF.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MIN_CQT_SAMPLES` | `L17` | `131072` |
| `_LOGGER` | `L18` | `logging.getLogger(__name__)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `tuningBinsToCents` | **public** | `L21` | `1` | `(tuningBins, binsPerOctave) -> float` | Convert CQT tuning deviation (fractions of a bin at `binsPerOctave`) to cents. |
| `tuningBinsToA4Hz` | **public** | `L26` | `1` | `(tuningBins, binsPerOctave) -> float` | Convert CQT tuning deviation to exact concert reference frequency A4 in Hz. |
| `estimateAudioTuningBins` | **public** | `L32` | `13` | `(audio, cqtCfg) -> float` | F04 Multi-Window Unwrapped Concert-Pitch Tuning Estimator: |
| `computePhaseInvariantCqt` | **public** | `L93` | `4` | `(audio, cqtCfg, tuning) -> np.ndarray` | Compute non-negative, phase-invariant CQT magnitude spectrogram V [nBins, nFrames]. |
| `runSupervisedNmf` | **public** | `L123` | `10` | `(V, wFixed, nmfCfg, seedPriorH) -> tuple[np.ndarray, float]` | BLAS-vectorized KL-divergence Supervised NMF (V ~= wFixed @ hNotes + wNoise @ hNoise) with fixed calibrated basis wFixed and L1 sparsity... |
| `_peelHarmonicOvertones` | internal | `L196` | `7` | `(hOut, keys) -> None` | Suppress +12/+19 octave/fifth overtones (both cross- and same-instrument) and weak +28 bass 5th harmonics. |
| `_applyLowAnchorAndHarmonicPeeling` | internal | `L219` | `5` | `(H, V, keys, cqtCfg, nmfCfg) -> np.ndarray` | Bottom-up low-register f0 anchoring and top-down harmonic overtone ghost peeling. |
| `_suppressCrossInstrumentBleed` | internal | `L245` | `5` | `(hSmooth, keys) -> None` | Cross-instrument same-pitch winner-take-most suppression (< 58% of dominant owner). |
| `_suppressVibratoSidebands` | internal | `L259` | `6` | `(hSmooth, keys) -> None` | Intra-instrument +-1 semitone vibrato sideband suppression (phantom neighbors from +-35-cent vibrato). |
| `_enforcePolyphonyCap` | internal | `L276` | `9` | `(hSmooth, keys, cfg, T) -> None` | Enforce per-instrument polyphony cap and suppress weak secondary bleed (< 48% of primary). |
| `_backtrackAttackRamps` | internal | `L298` | `4` | `(row, spans, threshOn) -> list[tuple[int, int]]` | Backtrack confirmed-note onsets leftward along slow rising bow/breath attack ramps. |
| `_hysteresisSpans` | internal | `L316` | `7` | `(row, threshOn, threshOff, T) -> list[tuple[int, int]]` | Dual-threshold hysteresis state machine with bow-attack onset backtracking. |
| `_mergeMicroGaps` | internal | `L334` | `4` | `(spans, mergeFrames) -> list[tuple[int, int]]` | - |
| `_spansToNoteEvents` | internal | `L344` | `3` | `(row, merged, instId, midiPitch, instPeak, frameSec, minFrames, maxTime) -> list[NoteEvent]` | - |
| `_perInstrumentPeaks` | internal | `L380` | `3` | `(hSmooth, keys) -> dict[str, float]` | Per-instrument peaks keep loud bass from starving quieter upper voices while tacet instruments stay gated. |
| `_effectiveInstrumentPeaks` | internal | `L390` | `4` | `(hSmooth, keys, minFrames) -> tuple[dict[str, float], dict[str, float]]` | Compute raw and transient-clamped sustained per-instrument peaks. |
| `decodeActivationsToNotes` | **public** | `L406` | `12` | `(H, keys, cqtCfg, nmfCfg, durationSec) -> list[NoteEvent]` | Decode continuous NMF activations H [K, T] into pruned, hysteresis-gated NoteEvents. |
| `transcribeAudioNmf` | **public** | `L454` | `11` | `(audio, structure, preset, store, cqtCfg, nmfCfg, dynamic, seedNotes, vObsPrecomputed) -> Ca...` | Full Stage 1 phase-invariant CQT + BLAS Supervised NMF transcription. |

### `engine/spectral/__init__.py`

**Package Re-Exports**:

- From `engine.spectral.CQTNMF`: `computePhaseInvariantCqt`, `decodeActivationsToNotes`, `runSupervisedNmf`, `transcribeAudioNmf`
- From `engine.spectral.MIDISeed`: `fuseSeedMidi`, `loadSeedMidi`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [18. Key Viterbi HMM & Form Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) | Next: [20. Neural Piano (Transkun V2) Frontend](20-Neural-Piano-Transkun-Frontend.md)
