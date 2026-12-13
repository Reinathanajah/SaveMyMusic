# 55. Testing Suite & Real-Oracle Verification

> Zero-mock verification pyramid covering unit DSP invariants, real MuseScore 4.7.8 roundtrips, social lossy codecs, DNA vEB, and concert recordings.

## Zero-Mock Real-Oracle Testing Philosophy

SaveMyMusic tests avoid mocked synthesis or synthetic audio fakes wherever the real local toolchain (`MuseScore4.exe` + `ffmpeg` + `Transkun` + `SQLite`) can verify ground truth directly.

## Verification Pyramid (`tests/`)

| Layer | Representative Test Suites | Verified Assertions |
|---|---|---|
| **DSP & Structure Units** | `test_structure.py`, `test_spectral.py`, `test_rhythm_quantizer.py`, `test_articulation_fsm.py`, `test_dynamic_mixer_solver.py`, `test_conductor_rtree.py` | Phase-invariant CQT, locked-basis NMF recovery, beat/key detection, look-ahead FSM, ridge LSQ mixer, 2D R-Tree hairpins & family promotion |
| **Calibration & Roundtrip** | `test_calibration.py`, `test_rope_tree.py`, `test_export_roundtrip.py` | Real MS4 `-j` batch probes, chord-preserving Voice 1/2 split, `O(log N)` RopeTree convergence, lossless duet roundtrip (`pitch_F1 = 0.960`, `onset+pitch+inst_F1 = 0.880`, `R = 1.000`) |
| **Cross-Platform Lossy** | `test_stage3b_heatmap_and_ensemble.py` | Single `social_lossy_mix` calibration generalizing to unseen TikTok AAC 96k (`pitch_F1 = 0.923`, `R = 1.000`) & Repost MP3 128k (`pitch_F1 = 0.923`, `R = 1.000`) + interactive HTML heatmap |
| **Stage 3++ vEB DNA** | `test_dna_part_a.py`, `test_dna_part_b.py`, `test_dna_part_c.py`, `test_dna_part_d.py` | 2,013-key exact vEB oracle, SHA-256 tamper rejection, real MS4 + Opus 128k Laplace invariance, Bach vs Extended-Modern top-1 retrieval |
| **Stateless & Concert Gates** | `test_wp1_stateless_dual_sphere.py`, `test_sprint4..8*.py`, `test_refiner.py` | Byte-identical `stateless=True` determinism, zero-audio-egress firewall, real Kissin & Neeman 96-bar Chopin *Winter Wind* (`Global F1 >= 0.978`, `0` duration errors, `0` hidden dynamics inside hairpins, `RAW_Env >= 0.655`) |

## Running the Test Suite

```bash
# Core unit & live MuseScore 4 verification
.venv/Scripts/python.exe -m pytest tests/test_calibration.py tests/test_spectral.py tests/test_rope_tree.py tests/test_export_roundtrip.py tests/test_stage3b_heatmap_and_ensemble.py -q

# Stateless WP1 + Sprint engraving/physics gates
.venv/Scripts/python.exe -m pytest tests/test_wp1_stateless_dual_sphere.py tests/test_sprint5_structural_bass_and_phaselock.py tests/test_sprint6_zero_loss_quantizer.py tests/test_sprint7_hand_articulation_populis_key.py -q
```

## Mathematical Formulations & Real-Oracle Evaluation Metrics

All transcription and roundtrip suites evaluate **precision** `P`, **recall** `R`, and **harmonic `F_1` score** against ground-truth notes from real `MuseScore4.exe` renders and blind concert recordings:

$$
P = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad R = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = \frac{2 P R}{P + R}
$$

- **Verified Post-Migration Baseline**: `62/62` (`100%`) fresh real-oracle + unit tests passing across `18` suites, `test_export_roundtrip` `pitch_F1 = 0.960` (`R = 1.000`), and `test_stage3b` TikTok AAC 96k + Repost MP3 128k `pitch_F1 = 0.923` (`R = 1.000`).

## Graphify Tree Observability

This engineering reference page governs the **global SaveMyMusic codebase tree** tracked by **Graphify** (`2964` AST nodes, `11281` directed edges, `110` Leiden communities, **`0` circular imports**).

### Top-10 Architectural God Nodes (Live Graphify Centrality)

| Rank | Symbol | Owning Module | Community | Edges | Owning Wiki Page |
|---:|---|---|---|---:|---|
| `1` | `NoteEvent` | `engine/Schema.py` (`L146`) | `Community 22` | `359` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `2` | `CandidateNoteGraph` | `engine/Schema.py` (`L273`) | `Community 40` | `251` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `3` | `InstrumentationPreset` | `engine/Schema.py` (`L66`) | `Community 28` | `197` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `4` | `CQTConfig` | `engine/Config.py` (`L115`) | `Community 26` | `175` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `5` | `engine/Schema.py` | `engine/Schema.py` (`L1`) | `Community 6` | `148` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `6` | `DeTailStore` | `engine/calibration/DeTailStore.py` (`L205`) | `Community 7` | `127` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `7` | `Config.py` | `engine/Config.py` (`L1`) | `Community 65` | `113` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `8` | `loadPreset()` | `engine/Config.py` (`L99`) | `Community 45` | `104` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `9` | `decodeAudio()` | `engine/ingress/FFmpegLoader.py` (`L192`) | `Community 9` | `97` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `10` | `CamelModel` | `engine/Schema.py` (`L25`) | `Community 5` | `97` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [54. Naming Conventions & AST Complexity Gate](54-Codebase-Conventions-And-AST-Complexity-Gate.md) | Next: [56. Next-Phase Roadmap: 3-Way Transkun Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md)
