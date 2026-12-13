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

---**Navigation:** [Wiki Home](Home.md) | Prev: [54. Naming Conventions & AST Complexity Gate](54-Codebase-Conventions-And-AST-Complexity-Gate.md) | Next: [56. Next-Phase Roadmap: 3-Way Transkun Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md)
