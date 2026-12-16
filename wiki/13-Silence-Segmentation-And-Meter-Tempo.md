# 13. Silence Segmentation & Baseline Meter/Tempo

> Long-pause movement/theme splitting in `SilenceSegmenter.py` and baseline BPM/meter windowing in `MeterTempo.py`.

## Movement & Theme Segmentation (`SilenceSegmenter.py`)

Multi-movement orchestral recordings or solo recitals frequently contain silent transitions between movements or themes. `segmentBySilence` scans short-time RMS energy in dBFS and splits the timeline whenever sustained silence exceeds `minSilenceSec = 1.5 s` below `thresholdDbfs = -50.0 dBFS`, discarding fragments shorter than `minSegmentSec = 1.0 s`.

## Baseline Sweetspot BPM & Overlapping Windows (`MeterTempo.py`)

For Stage 1 and short chamber passages, `estimateTempoAndMeter` provides a fast, deterministic structural estimate:

1. **Octave Folding (`_foldBpmToSweetspot`)**: Folds raw `librosa.beat.beat_track` BPM cleanly into `[bpmMin, bpmMax]` (`[48.0, 180.0]` BPM) to avoid sub-harmonic halving or double-time inflation.
2. **3/4 vs 4/4 Meter Autocorrelation**: Computes linear RMS accent envelopes (preserving strong/weak downbeat contrast better than log-dB spectral flux) and compares lag-3 vs lag-4 autocorrelation (`corr3 > corr4 + 0.15` and `corr3 > 0.25`).
3. **1-Beat-Hop Overlapping Windows (`buildOverlappingWindows`)**: Generates sliding bar-length windows (e.g., `1/4-4/4`, `2/4-5/4`, `3/4-6/4`) across each segment for downstream structural verification.

## Mathematical Formulations & Silence Split + Overlap Windows

`SilenceSegmenter.py` partitions multi-movement recordings at **macro-silence boundaries** where **frame RMS drops below** `silenceThresholdDb = -50 dBFS` continuously for at least `minSilenceSec = 1.5 s`:

$$
\text{Split}(t_a, t_b) \iff (t_b - t_a) \ge 1.5\,\text{s} \;\land\; \forall t \in [t_a, t_b],\; 20 \log_{10}(\text{RMS}(t)) \le -50\,\text{dBFS}
$$

- **1-Beat-Hop Overlapping Windows (`MeterTempo.py`)**: For meter numerator `M` (`beatsPerBar`), sliding windows advance by **1 beat** (`hop = 1`) with span `M` beats so measure boundaries remain smooth across tempo fluctuations:

$$
W_k = \big[ b_k,\; b_{k + M} \big], \qquad k = 0, 1, 2, \dots
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `3` module(s) (`MeterTempo.py, SilenceSegmenter.py, __init__.py`)
- **Graphify Community Membership**: `Community 9`, `Community 86`, `Community 134`
- **Live AST Footprint**: `12` Graphify symbol nodes, `122` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_Pipeline_py["Pipeline.py (3)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_structure_MeterTempo_py["MeterTempo.py"]
    OW_engine_structure_SilenceSegmenter_py["SilenceSegmenter.py"]
    OW_engine_structure___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (8)"]
    DN_engine_structure_KeyDetector_py["KeyDetector.py (5)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (4)"]
    DN_engine_Config_py["Config.py (3)"]
    DN_engine_ingress_FFmpegLoader_py["FFmpegLoader.py (3)"]
    DN_engine_structure_FormAnalyzer_py["FormAnalyzer.py (3)"]
  end
  OW_engine_structure___init___py --> OW_engine_structure_MeterTempo_py
  OW_engine_structure_MeterTempo_py --> DN_engine_Schema_py
  OW_engine_structure___init___py --> OW_engine_structure_SilenceSegmenter_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_structure___init___py
  UP_engine_Pipeline_py --> OW_engine_structure___init___py
  UP_engine_PipelineFrontend_py --> OW_engine_structure___init___py
  OW_engine_structure___init___py --> DN_engine_structure_KeyDetector_py
  OW_engine_structure___init___py --> DN_engine_Schema_py
  OW_engine_structure___init___py --> DN_engine_structure_BeatTracker_py
  OW_engine_structure___init___py --> DN_engine_Config_py
  OW_engine_structure___init___py --> DN_engine_ingress_FFmpegLoader_py
  OW_engine_structure___init___py --> DN_engine_structure_FormAnalyzer_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Pipeline.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineFrontend.py` | `1` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `8` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/KeyDetector.py` | `5` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/structure/BeatTracker.py` | `4` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/Config.py` | `3` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/ingress/FFmpegLoader.py` | `3` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/structure/FormAnalyzer.py` | `3` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_structure.py` | `11` |
| `tests/test_s01_hygiene_bugs_polar.py` | `3` |
| `tests/test_s09_urtext_dual_output.py` | `3` |
| `tests/test_all_features_and_byok_isolated.py` | `1` |
| `tests/test_gate4_piano_e2e.py` | `1` |
| `tests/test_gate5_neural_orchestra.py` | `1` |
| `tests/test_transition_step2_forensic_fixes.py` | `1` |
| `tests/test_transition_step3_sphere_and_musescore_adapter.py` | `1` |
| `tests/test_transition_step4_eigen_newton_byok.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/MeterTempo.py` | `engine.structure.MeterTempo` | `130` | `15` | `C9` | `29` | `0` | `0` | `2` / `1` |
| `engine/structure/SilenceSegmenter.py` | `engine.structure.SilenceSegmenter` | `120` | `6` | `C134` | `36` | `0` | `0` | `1` / `4` |
| `engine/structure/__init__.py` | `engine.structure` | `111` | `12` | `C9` | `57` | `0` | `0` | `1` / `0` |

### `engine/structure/MeterTempo.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_foldBpmToSweetspot` | internal | `L9` | `5` | `(bpm, bpmMin, bpmMax) -> float` | - |
| `estimateTempoAndMeter` | **public** | `L19` | `15` | `(audio, sampleRate, defaultBpm, bpmMin, bpmMax, hopLength) -> tuple[float, int, int, list[fl...` | Estimate sweetspot BPM, time signature (3/4 vs 4/4), and beat times (sec). |
| `buildOverlappingWindows` | **public** | `L84` | `6` | `(segmentStartSec, segmentEndSec, tempoBpm, timeSigNum, timeSigDen, hopBeats) -> list[BeatWin...` | Generate 1-beat-hop overlapping bar-length windows (e.g. 1/4-4/4, 2/4-5/4, 3/4-6/4 in 3/4). |

### `engine/structure/SilenceSegmenter.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_computeSilenceMask` | internal | `L6` | `1` | `(audio, frameLen, hopLen, thresholdDbfs) -> np.ndarray` | - |
| `_findSplitSilences` | internal | `L22` | `6` | `(isSilent, minSilentFrames, hopSec, frameSec, duration) -> list[tuple[float, float]]` | - |
| `_buildIntervalsFromSilences` | internal | `L47` | `4` | `(splitSilences, duration, minSegmentSec) -> list[tuple[float, float]]` | - |
| `_refineIntervalBoundaries` | internal | `L63` | `5` | `(intervals, isSilent, hopSec, frameSec, minSegmentSec) -> list[tuple[float, float]]` | - |
| `segmentBySilence` | **public** | `L84` | `6` | `(audio, sampleRate, minSilenceSec, thresholdDbfs, minSegmentSec, frameSec, hopSec) -> list[t...` | Split movements/themes at long pauses (>= min_silence_sec and <= threshold_dbfs). |

### `engine/structure/__init__.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `analyzeStructure` | **public** | `L21` | `12` | `(audio, sampleRate, sourcePath, cfg) -> StructureMap` | Run silence splitting, tempo/meter tracking, overlapping windows, and key detection. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [12. Voice Allocator & Counterpoint](12-Voice-Allocator-And-Counterpoint-Splitting.md) | Next: [14. Hybrid Onset Envelopes & Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md)
