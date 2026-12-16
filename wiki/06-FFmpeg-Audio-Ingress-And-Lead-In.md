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

## Mathematical Formulations & Lead-In Alignment

`FFmpegLoader.py` decodes arbitrary media containers to **44.1 kHz mono float32 PCM** `y[n]` and detects **true musical onset lead-in** `tLeadIn` (`detectAudioLeadInSec`) by locating the earliest frame whose **short-time RMS energy** exceeds the **adaptive noise floor** `rmsFloor` by margin `deltaDb`:

$$
\text{RMS}[t] = \sqrt{\frac{1}{W} \sum_{n=0}^{W-1} y[t \cdot H + n]^2}, \qquad t_{\text{lead}} = \min\Big\{ t \cdot \Delta t \;\Big|\; 20 \log_{10}\!\left(\frac{\text{RMS}[t]}{\text{RMS}_{\text{floor}} + \epsilon}\right) \ge \Delta_{\text{dB}} \Big\}
$$

- **Zero-Drift Alignment**: `alignAudioToLeadIn` slices `y` starting at `sampleStart = round(tLeadIn * sampleRate)` so Measure 1 Beat 1 aligns cleanly with the **true acoustic attack** without clipping upbeat anacruses.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 0: Ingress & Acoustics**
- **Owned Tree Nodes**: `2` module(s) (`FFmpegLoader.py, __init__.py`)
- **Graphify Community Membership**: `Community 4`, `Community 9`, `Community 50`, `Community 55`, `Community 86`
- **Live AST Footprint**: `11` Graphify symbol nodes, `246` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_dna_CorpusBuilder_py["CorpusBuilder.py (5)"]
    UP_engine_ingress_CodecProfile_py["CodecProfile.py (5)"]
    UP_engine_CLI_py["CLI.py (3)"]
    UP_engine_Pipeline_py["Pipeline.py (3)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (3)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_ingress_FFmpegLoader_py["FFmpegLoader.py"]
    OW_engine_ingress___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (7)"]
    DN_engine_Config_py["Config.py (6)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (6)"]
    DN_engine_Schema_py["Schema.py (3)"]
  end
  UP_engine_dna_CorpusBuilder_py --> OW_engine_ingress_FFmpegLoader_py
  UP_engine_ingress_CodecProfile_py --> OW_engine_ingress_FFmpegLoader_py
  OW_engine_ingress___init___py --> OW_engine_ingress_FFmpegLoader_py
  UP_engine_CLI_py --> OW_engine_ingress_FFmpegLoader_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_ingress_FFmpegLoader_py
  UP_engine_Pipeline_py --> OW_engine_ingress_FFmpegLoader_py
  UP_engine_PipelineRMSExport_py --> OW_engine_ingress_FFmpegLoader_py
  OW_engine_ingress_FFmpegLoader_py --> DN_engine_Config_py
  OW_engine_ingress_FFmpegLoader_py --> DN_engine_Schema_py
  OW_engine_ingress___init___py --> DN_engine_ingress_CodecProfile_py
  OW_engine_ingress___init___py --> DN_engine_ingress_HallReverb_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/CorpusBuilder.py` | `5` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/ingress/CodecProfile.py` | `5` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/CLI.py` | `3` | [03-CLI-Reference](03-CLI-Reference.md) |
| `engine/Pipeline.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/Benchmark.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/ExternalFetcher.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/structure/__init__.py` | `3` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/synthesis/BusOuterLoop.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/conductor/RMSGainCalibrator.py` | `2` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ingress/CodecProfile.py` | `7` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/Config.py` | `6` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/ingress/HallReverb.py` | `6` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/Schema.py` | `3` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_sprint4_leadin_and_fermata.py` | `7` |
| `tests/test_structure.py` | `7` |
| `tests/test_sprint8_tuning_detail_codec.py` | `6` |
| `tests/test_wp3_dual_clock_bus.py` | `6` |
| `tests/test_real_world_blind_benchmarks.py` | `5` |
| `tests/test_dna_part_a.py` | `4` |
| `tests/test_gate2_dynamic_tempo.py` | `4` |
| `tests/test_sprint10_dna_byok_closedloop_rms.py` | `4` |
| `tests/test_sprint5_structural_bass_and_phaselock.py` | `4` |
| `tests/test_wp1_stateless_dual_sphere.py` | `4` |
| `tests/test_all_features_and_byok_isolated.py` | `3` |
| `tests/test_full_e2e_live_cli.py` | `3` |
| `tests/test_gate1_neural_piano.py` | `3` |
| `tests/test_gate3_quantizer_engraving.py` | `3` |
| `tests/test_gate4_piano_e2e.py` | `3` |
| `tests/test_gate5_neural_orchestra.py` | `3` |
| `tests/test_gate6_dna_scale.py` | `3` |
| `tests/test_internal_dry_grid_subtraction_dual.py` | `3` |
| `tests/test_s04_statetensor_transkun_rob.py` | `3` |
| `tests/test_s05_yourmt3_wpn4.py` | `3` |
| `tests/test_s09_urtext_dual_output.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_sprint1_routing_and_raw_anchors.py` | `3` |
| `tests/test_sprint2_musesounds_gain_curve.py` | `3` |
| `tests/test_transition_step2_forensic_fixes.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/ingress/FFmpegLoader.py` | `engine.ingress.FFmpegLoader` | `286` | `12` | `C55` | `229` | `1` | `0` | `5` / `4` |
| `engine/ingress/__init__.py` | `engine.ingress` | `37` | `0` | `C4` | `17` | `0` | `0` | `0` / `0` |

### `engine/ingress/FFmpegLoader.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L15` | `logging.getLogger(__name__)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_highpassLeadWindow` | internal | `L18` | `3` | `(audio, sampleRate, maxScanSec) -> np.ndarray` | High-pass filter (> 80 Hz) the leading window to reject concert hall rumble / pedal thumps. |
| `_computeFrameRmsDb` | internal | `L33` | `2` | `(samples, win, hop) -> np.ndarray` | Compute sliding-window RMS envelope in dBFS over a 1D float64 signal. |
| `_findSustainedOnsetFrame` | internal | `L43` | `5` | `(rmsDb, thrDb) -> int` | Find the first frame index with 3 consecutive frames at or above `thr_db`. |
| `_refineLeadInAttack` | internal | `L51` | `4` | `(headHp, tCoarse, thrDb, sampleRate) -> float` | Sub-10 ms attack-edge refinement via 2 ms fine envelope around `t_coarse`. |
| `detectAudioLeadInSec` | **public** | `L75` | `8` | `(audio, sampleRate, maxScanSec) -> float` | F01 Ingress Lead-In Detector: |
| `alignAudioToLeadIn` | **public** | `L130` | `5` | `(audio, sampleRate, leadInSec) -> np.ndarray` | Trim exact `lead_in_sec` leading silence so sample 0 aligns with Measure 1 Beat 1. |
| `probeAudio` | **public** | `L146` | `12` | `(sourcePath, ffmpegPath) -> AudioMetadata` | - |
| `decodeAudio` | **public** | `L195` | `6` | `(sourcePath, sampleRate, ffmpegPath) -> tuple[np.ndarray, int]` | Decode MP4/WAV/MP3/FLAC into 44.1 kHz mono float32 PCM in [-1.0, 1.0]. |
| `exportSlice` | **public** | `L244` | `3` | `(sourcePath, outWav, startSec, endSec, sampleRate, ffmpegPath) -> Path` | Slice an audio/video file cleanly to a 44.1 kHz mono WAV segment. |

### `engine/ingress/__init__.py`

**Package Re-Exports**:

- From `engine.ingress.CodecProfile`: `SOCIAL_CODEC_CHANNELS`, `CodecProfile`, `applyForwardCodecArray`, `applyForwardCodecFile`, `applySocialLossyEnsembleFile`, `computeCodecCqtWeights`, `computeEmpiricalCodecWeights`, `dynamicStorageKey`
- From `engine.ingress.FFmpegLoader`: `decodeAudio`, `exportSlice`, `probeAudio`
- From `engine.ingress.HallReverb`: `HallAcousticProfile`, `applyHallConvolution`, `computeHallMatchedCqtResidual`, `estimateHallAcoustics`, `synthesizeHallRir`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [05. Schema & CamelModel IR](05-Schema-And-CamelModel-IR.md) | Next: [07. Hall Reverb & Concert Tuning](07-Hall-Reverb-And-Concert-Tuning.md)
