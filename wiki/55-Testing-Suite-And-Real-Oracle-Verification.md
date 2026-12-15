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

- **Architectural Layer**: **Layer 8: Polar Evaluation & Audits**
- **Owned Tree Nodes**: `2` module(s) (`PolarEvaluator.py, __init__.py`)
- **Graphify Community Membership**: `Community 41`, `Community 85`
- **Live AST Footprint**: `10` Graphify symbol nodes, `92` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_evaluation_PolarEvaluator_py["PolarEvaluator.py"]
    OW_engine_evaluation___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (13)"]
    DN_engine_spectral_HotSpectralDB_py["HotSpectralDB.py (6)"]
  end
  OW_engine_evaluation___init___py --> OW_engine_evaluation_PolarEvaluator_py
  OW_engine_evaluation_PolarEvaluator_py --> DN_engine_Schema_py
  OW_engine_evaluation_PolarEvaluator_py --> DN_engine_spectral_HotSpectralDB_py
```

### Upstream Callers & Importers (`engine/`)

- **Root entrypoint or top-level facade**: no upstream `engine/` callers outside this page.

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `13` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/spectral/HotSpectralDB.py` | `6` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s01_hygiene_bugs_polar.py` | `5` |
| `tests/test_live_kissin_truth_gate.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/evaluation/PolarEvaluator.py` | `engine.evaluation.PolarEvaluator` | `183` | `11` | `C41` | `85` | `0` | `1` | `5` / `2` |
| `engine/evaluation/__init__.py` | `engine.evaluation` | `17` | `0` | `C41` | `7` | `0` | `0` | `0` / `0` |

### `engine/evaluation/PolarEvaluator.py`

#### Classes & Complete Data Contracts

##### `PolarEvaluationReport(CamelModel)` (`L11`) — Zero-illusion polar report (`dtw_88key_F1`, `mir_eval`, polar acoustic & MS4 residuals; NO `pc_cosine`).

| Field | Type | Default |
|---|---|---|
| `predNoteCount` | `int` | `0` |
| `gtNoteCount` | `int` | `0` |
| `noteDensityRatio` | `float` | `0.0` |
| `dtw88KeyPrecision` | `float` | `0.0` |
| `dtw88KeyRecall` | `float` | `0.0` |
| `dtw88KeyF1` | `float` | `0.0` |
| `mirEvalOnsetPrecision` | `float` | `0.0` |
| `mirEvalOnsetRecall` | `float` | `0.0` |
| `mirEvalOnsetF1` | `float` | `0.0` |
| `mirEvalOffsetPrecision` | `float` | `0.0` |
| `mirEvalOffsetRecall` | `float` | `0.0` |
| `mirEvalOffsetF1` | `float` | `0.0` |
| `matchedOnsetMaeMs` | `float` | `0.0` |
| `dtwTimeAligned` | `bool` | `False` |
| `meanTonalSnrDb` | `float \| None` | `None` |
| `meanPhaseCoherence` | `float \| None` | `None` |
| `lowSnrNoteFraction` | `float \| None` | `None` |
| `meanAttackJumpDb` | `float \| None` | `None` |
| `polarResidualScore` | `float \| None` | `None` |
| `meanBarOuterResidual` | `float \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `buildPianoRoll88` | **public** | `L36` | `7` | `(notes, frameSec, totalDurationSec) -> np.ndarray` | Rasterize `notes` onto an 88-key binary matrix `[88, T]` (`float32`, `MIDI 21..108`). |
| `computeDtw88KeyMetrics` | **public** | `L53` | `6` | `(predNotes, gtNotes, frameSec, bandRad) -> tuple[float, float, float, np.ndarray \| None]` | Compute DTW-aligned 88-key piano-roll `(precision, recall, f1, warpingPath)`. |
| `_warpNotesByDtwPath` | internal | `L73` | `2` | `(notes, wp, frameSec) -> list[NoteEvent]` | - |
| `_notesToMirEvalArrays` | internal | `L84` | `4` | `(notes) -> tuple[np.ndarray, np.ndarray]` | - |
| `computeMirEvalMetrics` | **public** | `L92` | `5` | `(predNotes, gtNotes, onsetToleranceSec, pitchToleranceCents, offsetRatio, offsetMinTolerance...` | Run exact `mir_eval.transcription` onset+pitch and onset+pitch+offset evaluation. |
| `computePolarAcousticResidual` | **public** | `L123` | `6` | `(predNotes, hotDb, archetype) -> dict[str, float]` | Compute per-note polar acoustic grounding residual directly from `HotSpectralDB` (`hop=256`). |
| `evaluatePolarTranscription` | **public** | `L147` | `11` | `(predNotes, gtNotes, hotDb, residualBars, archetype, dtwAlignForMirEval, frameSec) -> PolarE...` | Unified zero-illusion polar evaluator (`dtw_88key_F1`, `mir_eval`, polar acoustic & MS4 residuals). |

### `engine/evaluation/__init__.py`

**Package Re-Exports**:

- From `engine.evaluation.PolarEvaluator`: `PolarEvaluationReport`, `buildPianoRoll88`, `computeDtw88KeyMetrics`, `computeMirEvalMetrics`, `computePolarAcousticResidual`, `evaluatePolarTranscription`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [54. Naming Conventions & AST Complexity Gate](54-Codebase-Conventions-And-AST-Complexity-Gate.md) | Next: [56. Next-Phase Roadmap: 3-Way Transkun Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md)
