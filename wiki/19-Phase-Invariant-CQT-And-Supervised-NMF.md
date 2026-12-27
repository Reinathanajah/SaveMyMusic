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
- **Owned Tree Nodes**: `3` module(s) (`CQTNMF.py, NMFActivationDecoder.py, __init__.py`)
- **Graphify Community Membership**: `Community 3`, `Community 47`, `Community 78`, `Community 148`, `Community 158`, `Community 167`, `Community 182`
- **Live AST Footprint**: `29` Graphify symbol nodes, `360` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (7)"]
    UP_engine_calibration_MuseScoreOracle_py["MuseScoreOracle.py (5)"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (5)"]
    UP_engine_ropetree_RopeCoordinator_py["RopeCoordinator.py (5)"]
    UP_engine_ingress_HallReverb_py["HallReverb.py (4)"]
    UP_engine_synthesis_DynamicMixerSolver_py["DynamicMixerSolver.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_CQTNMF_py["CQTNMF.py"]
    OW_engine_spectral_NMFActivationDecoder_py["NMFActivationDecoder.py"]
    OW_engine_spectral___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Config_py["Config.py (19)"]
    DN_engine_Schema_py["Schema.py (15)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (4)"]
    DN_engine_calibration_VoiceAllocator_py["VoiceAllocator.py (2)"]
  end
  UP_engine_spectral_HotSpectralDB_py --> OW_engine_spectral_CQTNMF_py
  UP_engine_calibration_MuseScoreOracle_py --> OW_engine_spectral_CQTNMF_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_spectral_CQTNMF_py
  UP_engine_ropetree_RopeCoordinator_py --> OW_engine_spectral_CQTNMF_py
  UP_engine_ingress_HallReverb_py --> OW_engine_spectral_CQTNMF_py
  UP_engine_synthesis_DynamicMixerSolver_py --> OW_engine_spectral_CQTNMF_py
  OW_engine_spectral_CQTNMF_py --> DN_engine_Schema_py
  OW_engine_spectral_CQTNMF_py --> DN_engine_Config_py
  OW_engine_spectral_CQTNMF_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_spectral_CQTNMF_py --> DN_engine_calibration_VoiceAllocator_py
  OW_engine_spectral_CQTNMF_py --> OW_engine_spectral_NMFActivationDecoder_py
  OW_engine_spectral_NMFActivationDecoder_py --> DN_engine_Config_py
  OW_engine_spectral_NMFActivationDecoder_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/spectral/HotSpectralDB.py` | `7` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/calibration/MuseScoreOracle.py` | `5` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/ropetree/HybridRefiner.py` | `5` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/ropetree/RopeCoordinator.py` | `5` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ingress/HallReverb.py` | `4` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `4` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/Pipeline.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/BarPacker.py` | `3` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/synthesis/BusOuterLoop.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/ResidualEvaluator.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/dna/LaplaceShard.py` | `2` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Config.py` | `19` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/Schema.py` | `15` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/calibration/DeTailStore.py` | `4` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/VoiceAllocator.py` | `2` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_cqtnmf_unit.py` | `24` |
| `tests/test_spectral.py` | `11` |
| `tests/test_sprint8_tuning_detail_codec.py` | `7` |
| `tests/test_dynamic_mixer_solver.py` | `3` |
| `tests/test_dynamic_mixer_unit.py` | `3` |
| `tests/test_hot_spectral_db_unit.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `3` |
| `tests/test_detail_store_contracts.py` | `2` |
| `tests/test_eigen_models_unit.py` | `1` |
| `tests/test_neural_orchestra_unit.py` | `1` |
| `tests/test_s04_statetensor_transkun_rob.py` | `1` |
| `tests/test_yourmt3_loader_and_cache.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/CQTNMF.py` | `engine.spectral.CQTNMF` | `306` | `13` | `C182` | `234` | `2` | `0` | `6` / `6` |
| `engine/spectral/NMFActivationDecoder.py` | `engine.spectral.NMFActivationDecoder` | `267` | `14` | `C78` | `116` | `1` | `0` | `1` / `11` |
| `engine/spectral/__init__.py` | `engine.spectral` | `34` | `2` | `C148` | `10` | `1` | `0` | `0` / `2` |

### `engine/spectral/CQTNMF.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MIN_CQT_SAMPLES` | `L32` | `131072` |
| `_LOGGER` | `L33` | `logging.getLogger(__name__)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `tuningBinsToCents` | **public** | `L36` | `1` | `(tuningBins, binsPerOctave) -> float` | Convert CQT tuning deviation (fractions of a bin at `binsPerOctave`) to cents. |
| `tuningBinsToA4Hz` | **public** | `L41` | `1` | `(tuningBins, binsPerOctave) -> float` | Convert CQT tuning deviation to exact concert reference frequency A4 in Hz. |
| `_prepareMonoAudio` | internal | `L46` | `8` | `(audio, sr) -> np.ndarray` | Validate sampleRate & finiteness and downmix stereo `(2, N)` / `(N, 2)` to contiguous `float32`. |
| `_circularMedianSemitones` | internal | `L65` | `3` | `(semiEsts) -> float` | True circular median on `[-0.5, 0.5]` semitones (`mod 1` circle) avoiding +-50c branch-cut collapse. |
| `_selectTuningSegments` | internal | `L75` | `10` | `(yF32, sr) -> list[np.ndarray]` | Select up to 4 energy-rich 10s windows, falling back to the loudest block across the full recording. |
| `estimateAudioTuningBins` | **public** | `L100` | `8` | `(audio, cqtCfg) -> float` | F04 unwrapped multi-window tuning estimator with circular median on `[-50c, +50c]`. |
| `computePhaseInvariantCqt` | **public** | `L125` | `6` | `(audio, cqtCfg, tuning) -> np.ndarray` | Compute non-negative, phase-invariant CQT magnitude spectrogram `V [nBins, nFrames]`. |
| `_validateNmfInputs` | internal | `L148` | `12` | `(V, wFixed, cfg, seedPriorH) -> tuple[np.ndarray, np.ndarray]` | - |
| `runSupervisedNmf` | **public** | `L170` | `11` | `(V, wFixed, nmfCfg, seedPriorH) -> tuple[np.ndarray, float]` | BLAS KL-NMF with locked `wFixed`, active MAP `seedPriorH`, and true `\\|\\|V - wFixed@H\\|\\|/\\|\\|V\\|\\|` error. |
| `_buildSeedPriorH` | internal | `L232` | `6` | `(seedNotes, keys, nFrames, frameSec) -> np.ndarray \| None` | - |
| `_consistentStructureBeats` | internal | `L248` | `5` | `(structure) -> list[float]` | - |
| `transcribeAudioNmf` | **public** | `L258` | `13` | `(audio, structure, preset, store, cqtCfg, nmfCfg, dynamic, seedNotes, vObsPrecomputed) -> Ca...` | Full Stage 1 phase-invariant CQT + BLAS Supervised NMF transcription preserving StructureMap. |

### `engine/spectral/NMFActivationDecoder.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_NON_VIBRATO_PREFIXES` | `L10` | `('piano', 'harpsichord', 'celesta', 'harp', 'organ', 'timpani', 'percussion')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_peelHarmonicOvertones` | internal | `L13` | `8` | `(hOut, keys) -> None` | Order-invariant single-pass peeling of weak +12/+19/+24/+28 overtone ghosts using a pre-peel snapshot. |
| `_applyLowAnchorAndHarmonicPeeling` | internal | `L42` | `6` | `(H, V, keys, cqtCfg, nmfCfg) -> np.ndarray` | Bottom-up low-register f0 anchoring (weak-f0 acoustic bass safe) and single-pass harmonic ghost peeling. |
| `_suppressCrossInstrumentBleed` | internal | `L62` | `5` | `(hSmooth, keys) -> None` | Suppress weak cross-instrument same-pitch bleed (< 40% of dominant) while preserving orchestral unisons. |
| `_suppressVibratoSidebands` | internal | `L76` | `7` | `(hSmooth, keys) -> None` | Prune weak +-1 semitone vibrato skirts (< 50% of neighbor) on vibrato-capable instruments only. |
| `_enforcePolyphonyCap` | internal | `L90` | `9` | `(hSmooth, keys, cfg, T) -> None` | Vectorized per-instrument polyphony cap with weak-bleed pruning for sparse/melodic voices. |
| `_backtrackAttackRamps` | internal | `L112` | `13` | `(row, spans, threshOn, strictMonotone, rawRow) -> list[tuple[int, int]]` | Backtrack confirmed onsets leftward along attack ramps without merging percussive re-strikes. |
| `_hysteresisSpans` | internal | `L135` | `11` | `(row, threshOn, threshOff, T, allowValleySplit, rawRow) -> list[tuple[int, int]]` | Dual-threshold hysteresis state machine with percussive valley re-onset splitting and attack backtracking. |
| `_mergeMicroGaps` | internal | `L163` | `5` | `(spans, mergeFrames, allowZeroGap) -> list[tuple[int, int]]` | - |
| `_spansToNoteEvents` | internal | `L174` | `8` | `(row, merged, instId, midiPitch, instPeak, frameSec, minFrames, maxTime, minMean) -> list[No...` | - |
| `_effectiveInstrumentPeaks` | internal | `L203` | `7` | `(hSmooth, keys, minFrames) -> tuple[dict[str, float], dict[str, float]]` | Compute raw and spike-immune sustained p98 per-instrument peaks (zero-padded boundary). |
| `_resolveInstMinFrames` | internal | `L221` | `3` | `(isPerc, minFrames, minDurSec, frameSec) -> int` | - |
| `decodeActivationsToNotes` | **public** | `L225` | `14` | `(H, keys, cqtCfg, nmfCfg, durationSec) -> list[NoteEvent]` | Decode continuous NMF activations `H [K, T]` into pruned, hysteresis-gated `NoteEvent`s. |

### `engine/spectral/__init__.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LAZY_EXPORTS` | `L6` | `{'computePhaseInvariantCqt': ('engine.spectral.CQTNMF', 'computePhaseInvariantCqt'), 'decodeActivationsToNotes': ('engine.spectral.CQTNMF', 'decodeActivationsToNotes'), 'runSupervisedNmf': ('engine.spectral.CQTNMF', '...` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__getattr__` | internal | `L23` | `2` | `(name) -> Any` | - |
| `__dir__` | internal | `L33` | `1` | `() -> list[str]` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [18. Key Viterbi HMM & Form Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) | Next: [20. Neural Piano (Transkun V2) Frontend](20-Neural-Piano-Transkun-Frontend.md)
