# 08. Social Lossy Codec Profiles & Empirical CQT Weighting

> Forward lossy codec simulation (`youtube_opus128`, `youtube_aac128`, `social_lossy_mix`) and empirical cross-codec frequency weights.

## Problem: Psychoacoustic Codec Distortion

YouTube (Opus 128k / AAC 128k), TikTok (AAC 96k), and social reposts (MP3 128k) apply psychoacoustic masking, high-frequency low-pass roll-off, and sub-bass phase distortion. Matching lossy audio directly against lossless MuseScore 4 WAV templates causes systematic spectral mismatch above `3 kHz` and below `55 Hz`.

## Four-Platform Generalized Ensemble (`social_lossy_mix`)

`engine/ingress/CodecProfile.py` implements forward codec matching during calibration and residual evaluation:

1. **Container-Aware Resolution (`resolveEffectiveCodecProfile`)**: Lossless containers (`.wav`, `.flac`, `.aiff`) automatically resolve to `none`; lossy uploads (`.m4a`, `.mp3`, `.ogg`, `.webm`, `.mp4`) resolve to the configured lossy profile (upgrading `.m4a` to `social_lossy_mix` when `youtube_opus128` is default).
2. **Empirical Cross-Codec Variance Weighting (`computeEmpiricalCodecWeights`)**: During `social_lossy_mix` calibration, each MuseScore 4 probe is passed through 4 real FFmpeg encoders (YouTube Opus 128k, YouTube AAC 128k, TikTok AAC 96k, Repost MP3 128k). Across channels $c \in \{1..4\}$, frequency bin $f$ receives stability weight:

$$
w_{\text{emp}}(f) = \exp\!\left(-\alpha \cdot \text{CV}_c(V_c(f))\right)
$$

   Bins where lossy codecs disagree heavily (e.g., high-frequency pre-echo or MP3 bandwidth cutoff) are automatically downweighted, while stable fundamental and mid-harmonic bins (`250-2000 Hz`) retain weights $\ge 0.85$.
3. **Persistence**: Stored per `(preset_name, codec_profile)` in SQLite `codec_weights` via `DeTailStore.saveCodecWeights`.

## Verified Generalization

In `tests/test_stage3b_heatmap_and_ensemble.py::test_live_musescore4_cross_platform_social_lossy_generalization`, a single `social_lossy_mix` calibration recovers both unseen **TikTok AAC 96 kbps** and unseen **Repost MP3 128 kbps** duet renders at **`pitch_F1 = 0.923` (`Recall = 1.000`)**.

## Mathematical Formulations & Cross-Codec Empirical Weights

`CodecProfile.py` passes calibration probes through **four real social-media lossy channels** (`youtube_opus128`, `youtube_aac128`, `tiktok_aac96`, `repost_mp3_128`) and computes **empirical per-bin stability weights** `wEmp[f]` across all `264` CQT bins from the **normalized cross-codec spectral stack** `S[c, f]`:

$$
\mu_f = \frac{1}{C} \sum_{c=1}^{C} S_{c,f}, \qquad \sigma_f = \sqrt{\frac{1}{C} \sum_{c=1}^{C} (S_{c,f} - \mu_f)^2}, \qquad w_{\text{emp}}(f) = \operatorname{clip}\!\left(\frac{\mu_f}{\mu_f + \kappa \sigma_f + \epsilon},\; w_{\min},\; 1.0\right)
$$

- **Bandwidth Ceiling & Artifact Suppression**: Bins exhibiting **high inter-codec variance** (`sigma_f >> 0`, e.g., SBR/MDCT high-frequency ringing above `codecBandwidthCeilingHz`) are attenuated toward `wMin = 0.12`, while harmonic core bins retain weight `> 0.85` and ROB Gate G2 grants delete-immunity above `codecBandwidthHz`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 0: Ingress & Acoustics**
- **Owned Tree Nodes**: `1` module(s) (`CodecProfile.py`)
- **Graphify Community Membership**: `Community 9`, `Community 17`, `Community 68`, `Community 84`, `Community 141`
- **Live AST Footprint**: `14` Graphify symbol nodes, `242` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_ingress___init___py["__init__.py (8)"]
    UP_engine_calibration_OracleTemplates_py["OracleTemplates.py (7)"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (7)"]
    UP_engine_synthesis_ResidualEvaluator_py["ResidualEvaluator.py (7)"]
    UP_engine_Pipeline_py["Pipeline.py (6)"]
    UP_engine_dna_CorpusBuilder_py["CorpusBuilder.py (6)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_ingress_CodecProfile_py["CodecProfile.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Config_py["Config.py (9)"]
    DN_engine_ingress_FFmpegLoader_py["FFmpegLoader.py (5)"]
  end
  UP_engine_ingress___init___py --> OW_engine_ingress_CodecProfile_py
  UP_engine_calibration_OracleTemplates_py --> OW_engine_ingress_CodecProfile_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_ingress_CodecProfile_py
  UP_engine_synthesis_ResidualEvaluator_py --> OW_engine_ingress_CodecProfile_py
  UP_engine_dna_CorpusBuilder_py --> OW_engine_ingress_CodecProfile_py
  UP_engine_Pipeline_py --> OW_engine_ingress_CodecProfile_py
  OW_engine_ingress_CodecProfile_py --> DN_engine_Config_py
  OW_engine_ingress_CodecProfile_py --> DN_engine_ingress_FFmpegLoader_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ingress/__init__.py` | `8` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/calibration/OracleTemplates.py` | `7` | [10-Oracle-Templates-And-Shifted-CQT](10-Oracle-Templates-And-Shifted-CQT.md) |
| `engine/ropetree/HybridRefiner.py` | `7` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/synthesis/ResidualEvaluator.py` | `7` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/Pipeline.py` | `6` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/CorpusBuilder.py` | `6` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/calibration/MuseScoreOracle.py` | `5` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/synthesis/BusOuterLoop.py` | `5` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/PipelineFrontend.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/calibration/DeTailStore.py` | `3` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/Benchmark.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/ropetree/RopeCoordinator.py` | `3` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/spectral/EigenNewton.py` | `3` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/synthesis/BusFeatureExtract.py` | `3` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/PipelineRMSExport.py` | `1` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRefinement.py` | `1` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ingress/HallReverb.py` | `1` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Config.py` | `9` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/ingress/FFmpegLoader.py` | `5` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_ingress_codec_profile.py` | `16` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `7` |
| `tests/test_sprint8_tuning_detail_codec.py` | `5` |
| `tests/test_pipeline_contracts.py` | `4` |
| `tests/test_dna_part_a.py` | `3` |
| `tests/test_dna_part_b.py` | `3` |
| `tests/test_dna_part_c.py` | `3` |
| `tests/test_dna_part_d.py` | `3` |
| `tests/test_wp3_dual_clock_bus.py` | `3` |
| `tests/test_musescore_oracle_unit.py` | `2` |
| `tests/test_yourmt3_runner_unit.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/ingress/CodecProfile.py` | `engine.ingress.CodecProfile` | `484` | `13` | `C68` | `242` | `10` | `0` | `8` / `5` |

### `engine/ingress/CodecProfile.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_VALID_CODEC_PROFILES` | `L28` | `frozenset({'none', 'youtube_opus128', 'youtube_aac128', 'tiktok_aac96', 'repost_mp3_128', 'social_lossy_mix'})` |
| `_EXPLICIT_SINGLE_CODECS` | `L38` | `frozenset({'youtube_aac128', 'tiktok_aac96', 'repost_mp3_128'})` |
| `_LOSSLESS_CODECS` | `L41` | `frozenset({'flac', 'alac', 'wavpack'})` |
| `_LOSSY_CODEC_HINTS` | `L42` | `('aac', 'opus', 'mp3', 'vorbis', 'adpcm', 'ac3', 'eac3', 'wma', 'speex', 'mp2')` |
| `DEFAULT_CODEC_TIMEOUT_SEC` | `L54` | `120.0` |
| `MIN_CODEC_WEIGHT` | `L55` | `0.12` |
| `_CODEC_CURVE_PARAMS` | `L58` | `{'youtube_opus128': (5500.0, 15000.0, 0.24, 0.74), 'youtube_aac128': (5200.0, 14000.0, 0.18, 0.7), 'social_lossy_mix': (5000.0, 13500.0, 0.16, 0.68), 'repost_mp3_128': (4600.0, 12800.0, 0.14, 0.66), 'tiktok_aac96': (4...` |
| `SOCIAL_CODEC_CHANNELS` | `L77` | `(('youtube_opus128', '.webm', ('-c:a', 'libopus', '-b:a', '128k', '-vbr', 'on')), ('youtube_aac128', '.m4a', ('-c:a', 'aac', '-b:a', '128k')), ('tiktok_aac96', '.m4a', ('-c:a', 'aac', '-b:a', '96k')), ('repost_mp3_128...` |
| `LOSSLESS_EXTENSIONS` | `L85` | `frozenset({'.wav', '.flac', '.aif', '.aiff', '.alac', '.wv'})` |
| `LOSSY_EXTENSIONS` | `L86` | `frozenset({'.m4a', '.mp4', '.webm', '.opus', '.ogg', '.oga', '.mp3', '.mp2', '.aac', '.mkv', '.mov', '.wma', '.m4b', '.flv', '.ts', '.3gp', '.amr'})` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `codecBandwidthCeilingHz` | **public** | `L67` | `2` | `(codecProfile, sampleRate) -> float` | Return canonical upper acoustic bandwidth ceiling (Hz) for `codecProfile` bounded by Nyquist. |
| `_extractCleanSuffix` | internal | `L109` | `3` | `(sourcePath) -> str` | - |
| `resolveEffectiveCodecProfile` | **public** | `L119` | `12` | `(sourcePath, configuredProfile, audioCodec) -> CodecProfile` | F02 Container- & Codec-Aware Lossy Profile Resolver: |
| `dynamicStorageKey` | **public** | `L155` | `10` | `(dynamic, codecProfile) -> str` | Idempotently partition SQLite calibration templates by codec profile without breaking schema: |
| `_transcodeSingleChannel` | internal | `L182` | `9` | `(src, tmpDir, channelId, ext, encArgs, sampleRate, ffmpeg, timeoutSec) -> tuple[np.ndarray,...` | - |
| `_validateTimeoutSec` | internal | `L228` | `3` | `(timeoutSec) -> float` | - |
| `applyForwardCodecFile` | **public** | `L235` | `9` | `(srcWav, codecProfile, sampleRate, ffmpegPath, timeoutSec) -> tuple[np.ndarray, int]` | Apply forward lossy codec operator T(x) via FFmpeg encode -> decode so MuseScore 4 calibration probes and dirty-slice renders match lossy... |
| `applySocialLossyEnsembleFile` | **public** | `L275` | `8` | `(srcWav, sampleRate, ffmpegPath, timeoutSec) -> dict[str, np.ndarray]` | Pass a lossless MuseScore 4 calibration probe WAV through all 4 social-media lossy channels (YouTube Opus 128k, YouTube/IG AAC 128k, TikT... |
| `applyForwardCodecArray` | **public** | `L326` | `11` | `(audio, codecProfile, sampleRate, ffmpegPath, timeoutSec) -> np.ndarray` | Apply forward lossy codec operator directly to an in-memory float32 PCM waveform. |
| `_validateCqtCfgForCodec` | internal | `L375` | `3` | `(cqtCfg) -> int` | - |
| `_validateEmpiricalWeights` | internal | `L384` | `4` | `(empiricalWeights, nBins) -> np.ndarray` | - |
| `computeCodecCqtWeights` | **public** | `L393` | `7` | `(cqtCfg, codecProfile, empiricalWeights) -> np.ndarray` | Psychoacoustic frequency weighting vector w(f) [nBins] in [MIN_CODEC_WEIGHT=0.12, 1.0]: |
| `computeEmpiricalCodecWeights` | **public** | `L434` | `13` | `(channelTemplates, cqtCfg, gamma) -> np.ndarray` | Compute pure data-driven per-bin reliability weights across M >= 1 social-media lossy channels: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [07. Hall Reverb & Concert Tuning](07-Hall-Reverb-And-Concert-Tuning.md) | Next: [09. MuseScore 4 Batch Oracle](09-MuseScore4-Batch-Oracle.md)
