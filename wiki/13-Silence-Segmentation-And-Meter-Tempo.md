# 13. Silence Segmentation & Baseline Meter/Tempo

> Long-pause movement/theme splitting in `SilenceSegmenter.py` and baseline BPM/meter windowing in `MeterTempo.py`.

## Movement & Theme Segmentation (`SilenceSegmenter.py`)

Multi-movement orchestral recordings or solo recitals frequently contain silent transitions between movements or themes. `segmentBySilence` scans short-time RMS energy in dBFS and splits the timeline whenever sustained silence exceeds `minSilenceSec = 1.5 s` below `thresholdDbfs = -50.0 dBFS`, discarding fragments shorter than `minSegmentSec = 1.0 s`.

## Baseline Sweetspot BPM & Overlapping Windows (`MeterTempo.py`)

For Stage 1 and short chamber passages, `estimateTempoAndMeter` provides a fast, deterministic structural estimate:

1. **Octave Folding (`_foldBpmToSweetspot`)**: Folds raw `librosa.beat.beat_track` BPM cleanly into `[bpmMin, bpmMax]` (`[48.0, 180.0]` BPM) to avoid sub-harmonic halving or double-time inflation.
2. **3/4 vs 4/4 Meter Autocorrelation**: Computes linear RMS accent envelopes (preserving strong/weak downbeat contrast better than log-dB spectral flux) and compares lag-3 vs lag-4 autocorrelation (`corr3 > corr4 + 0.15` and `corr3 > 0.25`).
3. **1-Beat-Hop Overlapping Windows (`buildOverlappingWindows`)**: Generates sliding bar-length windows (e.g., `1/4-4/4`, `2/4-5/4`, `3/4-6/4`) across each segment for downstream structural verification.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/structure/SilenceSegmenter.py` | `engine.structure.SilenceSegmenter` | 122 | 7 | 0 | 5 |
| `engine/structure/MeterTempo.py` | `engine.structure.MeterTempo` | 130 | 14 | 0 | 3 |
| `engine/structure/__init__.py` | `engine.structure` | 111 | 12 | 0 | 1 |

### `engine/structure/SilenceSegmenter.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `segmentBySilence` | `(audio, sampleRate, minSilenceSec, thresholdDbfs, minSegmentSec, frameSec, ...)` -> `list[tuple[float, float]]` | 7 | Split movements/themes at long pauses (>= min_silence_sec and <= threshold_dbfs). |

### `engine/structure/MeterTempo.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `estimateTempoAndMeter` | `(audio, sampleRate, defaultBpm, bpmMin, bpmMax, hopLength)` -> `tuple[float, int, int, list[float]]` | 14 | Estimate sweetspot BPM, time signature (3/4 vs 4/4), and beat times (sec). |
| `buildOverlappingWindows` | `(segmentStartSec, segmentEndSec, tempoBpm, timeSigNum, timeSigDen, hopBeats)` -> `list[BeatWindow]` | 6 | Generate 1-beat-hop overlapping bar-length windows (e.g. 1/4-4/4, 2/4-5/4, 3/4-6/4 in 3/4). |

### `engine/structure/__init__.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `analyzeStructure` | `(audio, sampleRate, sourcePath, cfg)` -> `StructureMap` | 12 | Run silence splitting, tempo/meter tracking, overlapping windows, and key detection. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [12. Voice Allocator & Counterpoint](12-Voice-Allocator-And-Counterpoint-Splitting.md) | Next: [14. Hybrid Onset Envelopes & Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md)
