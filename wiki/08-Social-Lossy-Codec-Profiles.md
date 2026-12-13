# 08. Social Lossy Codec Profiles & Empirical CQT Weighting

> Forward lossy codec simulation (`youtube_opus128`, `youtube_aac128`, `social_lossy_mix`) and empirical cross-codec frequency weights.

## Problem: Psychoacoustic Codec Distortion

YouTube (Opus 128k / AAC 128k), TikTok (AAC 96k), and social reposts (MP3 128k) apply psychoacoustic masking, high-frequency low-pass roll-off, and sub-bass phase distortion. Matching lossy audio directly against lossless MuseScore 4 WAV templates causes systematic spectral mismatch above `3 kHz` and below `55 Hz`.

## Four-Platform Generalized Ensemble (`social_lossy_mix`)

`engine/ingress/CodecProfile.py` implements forward codec matching during calibration and residual evaluation:

1. **Container-Aware Resolution (`resolveEffectiveCodecProfile`)**: Lossless containers (`.wav`, `.flac`, `.aiff`) automatically resolve to `none`; lossy uploads (`.m4a`, `.mp3`, `.ogg`, `.webm`, `.mp4`) resolve to the configured lossy profile (upgrading `.m4a` to `social_lossy_mix` when `youtube_opus128` is default).
2. **Empirical Cross-Codec Variance Weighting (`computeEmpiricalCodecWeights`)**: During `social_lossy_mix` calibration, each MuseScore 4 probe is passed through 4 real FFmpeg encoders (YouTube Opus 128k, YouTube AAC 128k, TikTok AAC 96k, Repost MP3 128k). Across channels $c \in \{1..4\}$, frequency bin $f$ receives stability weight:
   $$w_{\text{emp}}(f) = \exp\!\left(-\alpha \cdot \text{CV}_c(V_c(f))\right)$$
   Bins where lossy codecs disagree heavily (e.g., high-frequency pre-echo or MP3 bandwidth cutoff) are automatically downweighted, while stable fundamental and mid-harmonic bins (`250-2000 Hz`) retain weights $\ge 0.85$.
3. **Persistence**: Stored per `(preset_name, codec_profile)` in SQLite `codec_weights` via `DeTailStore.saveCodecWeights`.

## Verified Generalization

In `tests/test_stage3b_heatmap_and_ensemble.py::test_live_musescore4_cross_platform_social_lossy_generalization`, a single `social_lossy_mix` calibration recovers both unseen **TikTok AAC 96 kbps** and unseen **Repost MP3 128 kbps** duet renders at **`pitch_F1 = 0.923` (`Recall = 1.000`)**.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/ingress/CodecProfile.py` | `engine.ingress.CodecProfile` | 274 | 12 | 0 | 8 |

### `engine/ingress/CodecProfile.py`
**Constants:** `LOSSLESS_EXTENSIONS`, `LOSSY_EXTENSIONS`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `resolveEffectiveCodecProfile` | `(sourcePath, configuredProfile, audioCodec)` -> `CodecProfile` | 12 | F02 Container- & Codec-Aware Lossy Profile Resolver: |
| `dynamicStorageKey` | `(dynamic, codecProfile)` -> `str` | 2 | Partition SQLite calibration templates by codec profile without breaking schema: |
| `applyForwardCodecFile` | `(srcWav, codecProfile, sampleRate, ffmpegPath)` -> `tuple[np.ndarray, int]` | 6 | Apply forward lossy codec operator T(x) via FFmpeg encode -> decode so MuseScore 4 |
| `applySocialLossyEnsembleFile` | `(srcWav, sampleRate, ffmpegPath)` -> `dict[str, np.ndarray]` | 6 | Pass a lossless MuseScore 4 calibration probe WAV through all 4 social-media lossy |
| `applyForwardCodecArray` | `(audio, codecProfile, sampleRate, ffmpegPath)` -> `np.ndarray` | 5 | Apply forward lossy codec operator directly to an in-memory float32 PCM waveform. |
| `computeCodecCqtWeights` | `(cqtCfg, codecProfile, empiricalWeights)` -> `np.ndarray` | 6 | Psychoacoustic frequency weighting vector w(f) [n_bins] for CQT residual & peeling: |
| `computeEmpiricalCodecWeights` | `(channelTemplates, cqtCfg, gamma)` -> `np.ndarray` | 5 | Compute data-driven per-bin reliability weights across M social-media lossy channels: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [07. Hall Reverb & Concert Tuning](07-Hall-Reverb-And-Concert-Tuning.md) | Next: [09. MuseScore 4 Batch Oracle](09-MuseScore4-Batch-Oracle.md)
