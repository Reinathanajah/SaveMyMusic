# 06. FFmpeg Audio Ingress & Lead-In Detection

> Deterministic media probing, 44.1 kHz mono PCM decoding, silence lead-in trimming, and lossless slicing via `FFmpegLoader.py`.

## Media Ingress Pipeline

`engine/ingress/FFmpegLoader.py` abstracts all container formats (`.mp4`, `.m4a`, `.webm`, `.ogg`, `.mp3`, `.wav`, `.flac`) into normalized `float32` mono PCM at `44,100 Hz` (`CQTConfig.sampleRate`).

### Key Operations

1. **`probeAudio`**: Invokes `ffprobe -v error -print_format json -show_format -show_streams` to populate `AudioMetadata` (`durationSec`, `sampleRate`, `channels`, `codec`, `bitRate`). Falls back cleanly to `soundfile.info` when probing local WAV/FLAC without `ffprobe`.
2. **`decodeAudio`**: Executes headless `ffmpeg -nostdin -i <input> -vn -ac 1 -ar 44100 -f f32le pipe:1` directly into a NumPy `float32` buffer with zero temporary WAV files on disk.
3. **`exportAudioSlice`**: Extracts exact `[startSec, endSec]` segments for dirty-slice acoustic comparison and debugging.
4. **`detectAudioLeadInSec`**: Measures initial studio silence or concert-hall audience room noise before the first musical attack so Bar 1 Beat 1 aligns cleanly without accumulating phantom leading rests in MusicXML.

## Lead-In & Applause Guard Interaction

Accurate `leadInSec` estimation feeds into both `StructureMap.leadInSec` and MusicXML metadata (`<miscellaneous-field name="savemymusic:lead-in-sec">`), enabling `evaluateDryWavEnvelopeMetrics` to align MuseScore 4 dry playback against live concert recordings down to 20 ms resolution.

## Mathematical Formulations & Tonal Lead-In Alignment

`FFmpegLoader.py` decodes arbitrary media containers to **44.1 kHz mono float32 PCM** `y[n]` and detects **true musical onset lead-in** `tLeadIn` (`detectAudioLeadInSec`) by locating the earliest tonal candidate window whose **high-passed short-time RMS energy** exceeds the **adaptive noise floor** `rmsFloor` by margin `deltaDb` while rejecting pre-performance room thumps and applause:

$$
\text{RMS}[t] = \sqrt{\frac{1}{W} \sum_{n=0}^{W-1} y_{\text{hp}}[t \cdot H + n]^2}, \qquad t_{\text{lead}} = \min\Big\{ t \cdot \Delta t \;\Big|\; 20 \log_{10}\!\left(\frac{\text{RMS}[t]}{\text{RMS}_{\text{floor}} + \epsilon}\right) \ge \Delta_{\text{dB}} \;\land\; \text{tonal}(t) \Big\}
$$

- **Zero-Drift Alignment**: `alignAudioToLeadIn` trims pre-music silence cleanly while preserving upbeat anacruses and passing exact `leadInSec` into `StructureMap` and `BarGridSSOT`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 0: Ingress & Acoustics**
- **Owned Tree Nodes**: `2` module(s) (`FFmpegLoader.py, __init__.py`)
- **Graphify Community Membership**: `Community 68`, `Community 98`, `Community 128`, `Community 153`
- **Live AST Footprint**: `30` Graphify symbol nodes, `431` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_ingress_CodecProfile_py["CodecProfile.py (5)"]
    UP_engine_Pipeline_py["Pipeline.py (3)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (3)"]
    UP_engine_conductor_RmsEnvelopeMetrics_py["RmsEnvelopeMetrics.py (3)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
    UP_engine_dna_Benchmark_py["Benchmark.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_ingress_FFmpegLoader_py["FFmpegLoader.py"]
    OW_engine_ingress___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (8)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (7)"]
    DN_engine_Config_py["Config.py (6)"]
    DN_engine_SchemaBase_py["SchemaBase.py (2)"]
    DN_engine_Schema_py["Schema.py (1)"]
  end
  OW_engine_ingress___init___py --> OW_engine_ingress_FFmpegLoader_py
  UP_engine_ingress_CodecProfile_py --> OW_engine_ingress_FFmpegLoader_py
  UP_engine_conductor_RmsEnvelopeMetrics_py --> OW_engine_ingress_FFmpegLoader_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_ingress_FFmpegLoader_py
  UP_engine_dna_Benchmark_py --> OW_engine_ingress_FFmpegLoader_py
  UP_engine_Pipeline_py --> OW_engine_ingress_FFmpegLoader_py
  UP_engine_PipelineRMSExport_py --> OW_engine_ingress_FFmpegLoader_py
  OW_engine_ingress_FFmpegLoader_py --> DN_engine_Config_py
  OW_engine_ingress_FFmpegLoader_py --> DN_engine_SchemaBase_py
  OW_engine_ingress_FFmpegLoader_py --> DN_engine_Schema_py
  OW_engine_ingress___init___py --> DN_engine_ingress_CodecProfile_py
  OW_engine_ingress___init___py --> DN_engine_ingress_HallReverb_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ingress/CodecProfile.py` | `5` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/Pipeline.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/conductor/RmsEnvelopeMetrics.py` | `3` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/Benchmark.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/CorpusBuilder.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/ExternalFetcher.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/neural/yourmt3/YourMT3Runner.py` | `3` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/spectral/NeuralOrchestra.py` | `3` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/structure/__init__.py` | `3` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/synthesis/BusOuterLoop.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/conductor/RMSGainCalibrator.py` | `2` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/spectral/NeuralPiano.py` | `2` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ingress/CodecProfile.py` | `8` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/ingress/HallReverb.py` | `7` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/Config.py` | `6` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/SchemaBase.py` | `2` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Schema.py` | `1` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_ingress_ffmpeg.py` | `26` |
| `tests/test_sprint4_leadin_and_fermata.py` | `8` |
| `tests/test_structure.py` | `7` |
| `tests/test_wp3_dual_clock_bus.py` | `6` |
| `tests/test_sprint8_tuning_detail_codec.py` | `5` |
| `tests/test_w4d2_02_ingress_and_physics.py` | `5` |
| `tests/test_dna_part_a.py` | `4` |
| `tests/test_real_world_blind_benchmarks.py` | `4` |
| `tests/test_sprint5_structural_bass_and_phaselock.py` | `4` |
| `tests/test_full_e2e_live_cli.py` | `3` |
| `tests/test_s04_statetensor_transkun_rob.py` | `3` |
| `tests/test_s05_yourmt3_wpn4.py` | `3` |
| `tests/test_s09_urtext_dual_output.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_sprint2_musesounds_gain_curve.py` | `3` |
| `tests/test_wp1_stateless_dual_sphere.py` | `3` |
| `tests/test_cp4b_core_acoustics_unit.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/ingress/FFmpegLoader.py` | `engine.ingress.FFmpegLoader` | `545` | `15` | `C68` | `409` | `9` | `0` | `7` / `21` |
| `engine/ingress/__init__.py` | `engine.ingress` | `55` | `0` | `C153` | `22` | `0` | `0` | `0` / `0` |

### `engine/ingress/FFmpegLoader.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L18` | `logging.getLogger(__name__)` |
| `_FFPROBE_TIMEOUT_SEC` | `L19` | `30.0` |
| `_FFMPEG_TIMEOUT_SEC` | `L20` | `300.0` |
| `_SOUNDFILE_FAST_EXTS` | `L21` | `frozenset({'.wav', '.flac', '.ogg', '.aiff', '.aif'})` |
| `_LEAD_IN_HPF_HZ` | `L23` | `65.0` |
| `_IMMEDIATE_TONAL_MIN_HZ` | `L24` | `65.0` |
| `_TONAL_LOCAL_SNR_MIN_DB` | `L25` | `24.0` |
| `_IMPULSIVE_CREST_MIN_DB` | `L26` | `14.0` |
| `_DURATION_TAG_RE` | `L27` | `re.compile('^(\\d+):([0-5]?\\d):([0-5]?\\d(?:\\.\\d+)?)$')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_toMonoSanitized` | internal | `L30` | `5` | `(audio) -> np.ndarray` | Convert 1D or 2D stereo (C, N)/(N, C) audio to finite 1D float64 mono. |
| `_highpassLeadWindow` | internal | `L40` | `3` | `(audio, sampleRate, maxScanSec, cutoffHz, order) -> np.ndarray` | Causal HPF on leading window: rejects DC/rumble with zero pre-ringing. |
| `_isLowBassTonalWindow` | internal | `L53` | `3` | `(headLow, startSample, sampleRate) -> bool` | Confirm narrowband A0..E1 fundamental peak in 25..100 Hz (rejects broadband applause/rumble). |
| `_findBassOnsetFrame` | internal | `L68` | `9` | `(mono, sr, scanSec, hop, win, gP95Db, rmsHp35) -> tuple[int, np.ndarray, float]` | Detect genuine sub-35 Hz A0..E1 bass attacks with >=2.5 dB sub-HPF excess and tonal peak SNR >=18 dB. |
| `_computeFrameRmsDb` | internal | `L89` | `4` | `(samples, win, hop) -> np.ndarray` | Vectorized per-frame RMS envelope in dBFS via sliding_window_view (0 loops, spike-cancellation immune). |
| `_maxLocalPeakSnrDb` | internal | `L101` | `7` | `(band) -> float` | Compute highest local peak-to-median narrowband SNR (dB) against +-12 bin neighborhood. |
| `_isTonalCandidateWindow` | internal | `L123` | `7` | `(headHp, startSample, sampleRate, minPeakHz) -> bool` | Pass narrowband tonal ppp/bass/pizzicato attacks or high-crest impulsive percussion; reject room rumble. |
| `_findSustainedOnsetFrame` | internal | `L150` | `8` | `(rmsDb, thrDb, headHp, hop, sampleRate, quietZoneDb) -> int` | Find first frame with 3 consecutive frames >= thrDb (applies tonality gate in quiet room-tone zone). |
| `_refineLeadInAttack` | internal | `L169` | `9` | `(headHp, tCoarse, thrDb, sampleRate) -> float` | Forward-scanning sub-5 ms attack-edge refinement (preserves soft pickups & eliminates early bias). |
| `_estimateAmbientFloorDb` | internal | `L211` | `4` | `(rmsDb, gP95Db) -> float` | Estimate leading ambient floor (dBFS) using p10 so early 0.05s ppp above hall noise cannot inflate it. |
| `_requirePositiveSampleRate` | internal | `L221` | `3` | `(sampleRate) -> int` | - |
| `detectAudioLeadInSec` | **public** | `L227` | `15` | `(audio, sampleRate, maxScanSec) -> float` | F01 Ingress Lead-In Detector preserving ppp intros, A0..E1 bass, 25 ms pizzicato & soft pickups while rejecting hum. |
| `_safeFfmpegPath` | internal | `L262` | `2` | `(path) -> str` | Resolve path to an absolute path so filenames starting with '-' cannot inject FFmpeg CLI flags. |
| `_parsePositiveFloat` | internal | `L268` | `7` | `(raw) -> float \| None` | - |
| `_parsePositiveInt` | internal | `L281` | `3` | `(raw) -> int \| None` | - |
| `_parseDurationTag` | internal | `L289` | `5` | `(raw) -> float \| None` | - |
| `_extractTagDuration` | internal | `L300` | `7` | `(container) -> float \| None` | - |
| `_extractFfprobeDuration` | internal | `L312` | `7` | `(src, st, fmt) -> float \| None` | - |
| `_runSubprocess` | internal | `L328` | `2` | `(cmd, *, timeoutSec, text, context) -> subprocess.CompletedProcess` | - |
| `_pickDefaultAudioStream` | internal | `L337` | `9` | `(streams) -> dict \| None` | - |
| `_sanitizeDecodedPcm` | internal | `L348` | `3` | `(pcm, src) -> np.ndarray` | - |
| `applySoftKneeQuietGain` | **public** | `L355` | `5` | `(y, *, peakCap) -> np.ndarray` | Continuous C^1 soft-knee gain without the -8.94 dB cliff at peak=0.025 (rolls off smoothly below 0.005). |
| `prepareAudio16kForYourmt3` | **public** | `L373` | `10` | `(audio, sampleRate, targetSr, applyQuietGain) -> np.ndarray` | Shared deterministic mono finite float32 + soxr 16k resampling + continuous soft-knee quiet-peak scaling. |
| `alignAudioToLeadIn` | **public** | `L398` | `13` | `(audio, sampleRate, leadInSec) -> np.ndarray` | Trim exact `leadInSec` leading silence along the time axis (1D or 2D stereo; returns copy). |
| `_probeViaFfprobe` | internal | `L422` | `11` | `(src, ffprobe) -> AudioMetadata \| None` | - |
| `probeAudio` | **public** | `L452` | `7` | `(sourcePath, ffmpegPath) -> AudioMetadata` | - |
| `decodeAudio` | **public** | `L468` | `9` | `(sourcePath, sampleRate, ffmpegPath) -> tuple[np.ndarray, int]` | Decode MP4/WAV/MP3/FLAC/OGG/AIFF into mono float32 PCM in [-1.0, 1.0]. |
| `exportSlice` | **public** | `L506` | `11` | `(sourcePath, outWav, startSec, endSec, sampleRate, ffmpegPath) -> Path` | Slice an audio/video file cleanly to a mono WAV segment (validates inputs & binary before mkdir). |

### `engine/ingress/__init__.py`

**Package Re-Exports**:

- From `engine.ingress.CodecProfile`: `LOSSLESS_EXTENSIONS`, `LOSSY_EXTENSIONS`, `MIN_CODEC_WEIGHT`, `SOCIAL_CODEC_CHANNELS`, `CodecProfileName`, `applyForwardCodecArray`, `applyForwardCodecFile`, `applySocialLossyEnsembleFile`, `computeCodecCqtWeights`, `computeEmpiricalCodecWeights`, `dynamicStorageKey`, `resolveEffectiveCodecProfile`
- From `engine.ingress.FFmpegLoader`: `alignAudioToLeadIn`, `decodeAudio`, `detectAudioLeadInSec`, `exportSlice`, `probeAudio`
- From `engine.ingress.HallReverb`: `HallAcousticProfile`, `applyCausalHallDereverb`, `applyHallConvolution`, `computeHallMatchedCqtResidual`, `estimateHallAcoustics`, `synthesizeHallRir`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [05. Schema & CamelModel IR](05-Schema-And-CamelModel-IR.md) | Next: [07. Hall Reverb & Concert Tuning](07-Hall-Reverb-And-Concert-Tuning.md)
