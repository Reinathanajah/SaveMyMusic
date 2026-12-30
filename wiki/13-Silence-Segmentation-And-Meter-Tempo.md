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

- **Unbiased Autocorrelation & Tempo Sweet-Spot Folding (`MeterTempo.py`)**: Detrends onset envelopes linearly and folds raw autocorrelation BPM candidates into the canonical perceptual tactus range via octave-ratio multipliers `2^k`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `3` module(s) (`MeterTempo.py, SilenceSegmenter.py, __init__.py`)
- **Graphify Community Membership**: `Community 33`, `Community 56`, `Community 98`, `Community 109`
- **Live AST Footprint**: `32` Graphify symbol nodes, `300` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_structure_MeterTempoMap_py["MeterTempoMap.py (5)"]
    UP_engine_Pipeline_py["Pipeline.py (3)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
    UP_engine_structure_KeyDetector_py["KeyDetector.py (3)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_structure_MeterTempo_py["MeterTempo.py"]
    OW_engine_structure_SilenceSegmenter_py["SilenceSegmenter.py"]
    OW_engine_structure___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (9)"]
    DN_engine_Config_py["Config.py (5)"]
    DN_engine_structure_KeyDetector_py["KeyDetector.py (5)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (4)"]
    DN_engine_ingress_FFmpegLoader_py["FFmpegLoader.py (3)"]
    DN_engine_structure_FormAnalyzer_py["FormAnalyzer.py (3)"]
  end
  OW_engine_structure___init___py --> OW_engine_structure_MeterTempo_py
  UP_engine_structure_MeterTempoMap_py --> OW_engine_structure_MeterTempo_py
  UP_engine_structure_KeyDetector_py --> OW_engine_structure_MeterTempo_py
  OW_engine_structure_MeterTempo_py --> DN_engine_Schema_py
  OW_engine_structure___init___py --> OW_engine_structure_SilenceSegmenter_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_structure___init___py
  UP_engine_Pipeline_py --> OW_engine_structure___init___py
  UP_engine_PipelineFrontend_py --> OW_engine_structure___init___py
  OW_engine_structure___init___py --> DN_engine_Schema_py
  OW_engine_structure___init___py --> DN_engine_structure_KeyDetector_py
  OW_engine_structure___init___py --> DN_engine_Config_py
  OW_engine_structure___init___py --> DN_engine_structure_BeatTracker_py
  OW_engine_structure___init___py --> DN_engine_ingress_FFmpegLoader_py
  OW_engine_structure___init___py --> DN_engine_structure_FormAnalyzer_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/structure/MeterTempoMap.py` | `5` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/Pipeline.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/structure/KeyDetector.py` | `3` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/PipelineFrontend.py` | `1` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `9` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `5` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/structure/KeyDetector.py` | `5` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/structure/BeatTracker.py` | `4` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/ingress/FFmpegLoader.py` | `3` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/structure/FormAnalyzer.py` | `3` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/SchemaBase.py` | `1` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_meter_tempo_unit.py` | `16` |
| `tests/test_structure.py` | `12` |
| `tests/test_silence_segmenter_unit.py` | `10` |
| `tests/test_s01_hygiene_bugs_polar.py` | `3` |
| `tests/test_s09_urtext_dual_output.py` | `3` |
| `tests/test_w4d2_02_ingress_and_physics.py` | `3` |
| `tests/test_w4d2_03_bargrid_structure_and_frontend.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/MeterTempo.py` | `engine.structure.MeterTempo` | `295` | `13` | `C109` | `113` | `0` | `0` | `2` / `10` |
| `engine/structure/SilenceSegmenter.py` | `engine.structure.SilenceSegmenter` | `320` | `11` | `C56` | `102` | `10` | `0` | `1` / `12` |
| `engine/structure/__init__.py` | `engine.structure` | `161` | `11` | `C33` | `85` | `0` | `0` | `2` / `2` |

### `engine/structure/MeterTempo.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_prepareMonoFloatAudio` | internal | `L11` | `9` | `(audio) -> np.ndarray` | Coerce 1D/2D float or integer PCM audio into finite 1D float32 in [-1, 1]. |
| `_foldBpmToSweetspot` | internal | `L32` | `13` | `(bpm, bpmMin, bpmMax, defaultBpm) -> float` | - |
| `_syncBeatFramesForFold` | internal | `L52` | `12` | `(beatFrames, onsetEnv, foldRatio, nFrames) -> np.ndarray` | Keep beat frames octave-synchronized when tempo is folded by 2^k (0.5x decimate / 2x subdivide). |
| `_unbiasedAutocorr` | internal | `L93` | `4` | `(x, lag) -> float` | Overlap-normalized Pearson autocorrelation at `lag`, free of (N-3)/(N-4) term-count bias. |
| `_detrendLinear` | internal | `L103` | `3` | `(y) -> np.ndarray` | - |
| `_estimateMeterFromBeats` | internal | `L115` | `11` | `(audioMono, beatFrames, sampleRate, hopLength) -> tuple[int, int]` | Estimate 3/4, 6/8, or 4/4 via detrended, overlap-normalized RMS accent autocorrelation. |
| `_validateTempoArgs` | internal | `L154` | `9` | `(sampleRate, defaultBpm, bpmMin, bpmMax, hopLength) -> None` | - |
| `estimateTempoAndMeter` | **public** | `L164` | `10` | `(audio, sampleRate, defaultBpm, bpmMin, bpmMax, hopLength) -> tuple[float, int, int, list[fl...` | Estimate sweetspot BPM, time signature (3/4, 6/8, or 4/4), and octave-synced beat times (sec). |
| `_formatBeatLabel` | internal | `L207` | `2` | `(startBeatIdx, actualEndBeat, timeSigDen) -> str` | Format half-open 1-indexed musical beat span label (e.g. '1/4-4/4', '1/8-7/8', '1/4-3.4/4'). |
| `_validateWindowMeterArgs` | internal | `L216` | `10` | `(timeSigNum, timeSigDen, hopBeats) -> tuple[int, int, int]` | - |
| `_resolveWindowGridStart` | internal | `L226` | `5` | `(segmentStartSec, segmentEndSec, secPerUnit, anchorSec) -> float` | - |
| `buildOverlappingWindows` | **public** | `L242` | `12` | `(segmentStartSec, segmentEndSec, tempoBpm, timeSigNum, timeSigDen, hopBeats, anchorSec) -> l...` | Generate overlapping bar-length windows using denominator-scaled musical units (`4 / timeSigDen`). |

### `engine/structure/SilenceSegmenter.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MIN_FRAME_SAMPLES` | `L9` | `64` |
| `_MIN_HOP_SAMPLES` | `L10` | `32` |
| `_HPF_ORDER` | `L11` | `6` |
| `_HPF_CUTOFF_HZ` | `L12` | `65.0` |
| `_BASS_HPF_ORDER` | `L13` | `2` |
| `_BASS_HPF_CUTOFF_HZ` | `L14` | `25.0` |
| `_ADAPTIVE_DYNAMIC_RANGE_DB` | `L15` | `42.0` |
| `_ADAPTIVE_FLOOR_DB` | `L16` | `-58.0` |
| `_RMS_EPS` | `L17` | `1e-12` |
| `_CHUNK_FRAMES` | `L18` | `2048` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_requireFiniteFloat` | internal | `L21` | `7` | `(name, val, minVal, strict) -> float` | - |
| `_validateParams` | internal | `L31` | `5` | `(sampleRate, minSilenceSec, thresholdDbfs, minSegmentSec, frameSec, hopSec) -> None` | - |
| `_toMonoFloat32` | internal | `L50` | `11` | `(audio) -> tuple[np.ndarray, bool]` | Normalize 1D/2D (N, C) or (C, N) audio into 1D finite float32 mono without 2x float64 copies. |
| `_frameStartSample` | internal | `L80` | `2` | `(idx, hopLen, nMain, tailStart) -> int` | - |
| `_frameEndSample` | internal | `L84` | `2` | `(idx, hopLen, frameLen, nMain, nSamples) -> int` | - |
| `_computeBandRmsDbfs` | internal | `L88` | `11` | `(mono, sampleRate, frameLen, hopLen, hpfOrder, hpfCutoffHz) -> tuple[np.ndarray, int]` | Chunked sliding_window_view RMS (dBFS) with causal HPF & min(raw, hpf) zero-ringing gate. |
| `_computeFrameRmsDbfs` | internal | `L150` | `1` | `(mono, sampleRate, frameLen, hopLen) -> tuple[np.ndarray, int]` | Primary 65 Hz rumble-rejecting RMS (dBFS) preserving C2/A1 and rejecting 40-45 Hz HVAC rumble. |
| `_computeBassActivityMask` | internal | `L160` | `3` | `(lowDb, effThreshold, hopSec) -> np.ndarray` | Rescue genuine A0..E1 bass notes (dynamic contrast or articulated envelope) without triggering on steady HVAC hum. |
| `_computeSilenceMask` | internal | `L180` | `3` | `(dbfs, thresholdDbfs, lowDb, hopSec) -> np.ndarray` | Classify silent frames using an adaptive floor bounded above by thresholdDbfs with low-bass rescue. |
| `_findSplitSilenceRuns` | internal | `L195` | `6` | `(isSilent, minSilentFrames) -> list[tuple[int, int]]` | Return contiguous silent frame runs [i, j) meeting minSilentFrames. |
| `_extractActiveSpans` | internal | `L216` | `7` | `(isSilent, splitRuns, hopLen, frameLen, nMain, nSamples, sampleRate) -> list[tuple[float, fl...` | Partition frames by splitRuns into exact-sample active (t0, t1) spans with 0 <= t0 < t1 <= duration. |
| `_mergeShortSpans` | internal | `L257` | `8` | `(spans, minSegmentSec) -> list[tuple[float, float]]` | Merge active spans shorter than minSegmentSec into their nearest neighbor instead of dropping motifs. |
| `segmentBySilence` | **public** | `L284` | `5` | `(audio, sampleRate, minSilenceSec, thresholdDbfs, minSegmentSec, frameSec, hopSec) -> list[t...` | Split movements/themes at long pauses (>= minSilenceSec and <= adaptive thresholdDbfs). |

### `engine/structure/__init__.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateStructureSampleRate` | internal | `L25` | `4` | `(sampleRate) -> int` | - |
| `_assembleStructureMap` | internal | `L31` | `11` | `(sourcePath, durationSec, srInt, scfg, segments, leadInSec) -> StructureMap` | - |
| `analyzeStructure` | **public** | `L58` | `7` | `(audio, sampleRate, sourcePath, cfg, *, skipBeatAndKey) -> StructureMap` | Run silence splitting, lead-in probing, and (unless `skipBeatAndKey=True`) tempo/meter/key analysis. |
| `analyzeIngressStructure` | **public** | `L137` | `1` | `(audio, sampleRate, sourcePath, cfg) -> StructureMap` | Lightweight Wave-1 structure ingress (silence + lead-in only) when Wave-2 neural frontend syncs beats/keys. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [12. Voice Allocator & Counterpoint](12-Voice-Allocator-And-Counterpoint-Splitting.md) | Next: [14. Hybrid Onset Envelopes & Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md)
