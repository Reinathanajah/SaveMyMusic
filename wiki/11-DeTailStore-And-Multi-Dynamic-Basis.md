# 11. DeTailStore SQLite & Multi-Dynamic Basis

> Persistent SQLite timbre/residual/codec database and continuous `[1..127]` velocity template interpolation.

## SQLite Storage Schema (`data/calibration.sqlite`)

`engine/calibration/DeTailStore.py` manages five relational tables under WAL journal mode:

```mermaid
erDiagram
  calibration_templates {
    TEXT preset_name PK
    TEXT instrumentId PK
    INTEGER midiPitch PK
    TEXT dynamic PK
    REAL spectral_centroid_hz
    REAL attack_rms
    REAL sustain_rms
    REAL sustain_cqt_norm
    REAL tail_decay_sec
    TEXT harmonic_ratios_json
    BLOB sustain_cqt_blob
    BLOB tail_cqt_blob
  }
  slice_residuals {
    TEXT run_id PK
    INTEGER measure_number PK
    REAL start_sec
    REAL end_sec
    REAL cqt_residual
    REAL confidence
  }
  codec_weights {
    TEXT preset_name PK
    TEXT codec_profile PK
    INTEGER n_cqt_bins
    TEXT channels_json
    BLOB weights_blob
  }
  calibration_meta {
    TEXT preset_name PK
    TEXT meta_key PK
    TEXT meta_value
  }
```

## Continuous Velocity Interpolation (`MultiDynamicBasis`)

Real acoustic instruments change spectral brightness continuously with velocity (warm felt harmonics at `p`, bright metallic upper partials at `f`). `MultiDynamicBasis.interpolateNoteTemplate(instrumentId, midiPitch, velocity)` blends calibrated dynamic layers (`p` centered at vel 54, `mf` at 86, `f` at 112) via piecewise linear velocity weights:

$$
W(p, v) = \frac{\sum_{d} \alpha_d(v) W_d(p)}{\left\|\sum_{d} \alpha_d(v) W_d(p)\right\|_2}
$$

Gracefully falls back to `pp/mf/ff` or single-layer `mf` when calibrating lightweight chamber presets.

## Mathematical Formulations & Multi-Dynamic Basis Matrix

`DeTailStore.py` persists calibrated instrument templates inside SQLite (`data/calibration.sqlite`) keyed by `(presetName, instrumentId, midiPitch, dynamicKey)` where `dynamicKey` encodes both **dynamic layer** (`p`, `mf`, `f`) and **codec profile** (`mf@social_lossy_mix`). Loading a `MultiDynamicBasis` stacks `K` L1-normalized template columns per dynamic level `d`:

$$
W^{(d)} = \big[ \mathbf{w}_1^{(d)},\; \mathbf{w}_2^{(d)},\; \dots,\; \mathbf{w}_K^{(d)} \big] \in \mathbb{R}_+^{252 \times K}, \qquad \|\mathbf{w}_j^{(d)}\|_1 = 1
$$

- **Dynamic Timbre Interpolation**: Any continuous MIDI velocity `v in [1, 127]` smoothly interpolates between calibrated `p`, `mf`, and `f` spectral color columns via **piecewise-linear barycentric weights** `alpha(v)`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1: Calibration & Oracle**
- **Owned Tree Nodes**: `1` module(s) (`DeTailStore.py`)
- **Graphify Community Membership**: `Community 7`, `Community 11`, `Community 13`, `Community 69`, `Community 100`
- **Live AST Footprint**: `23` Graphify symbol nodes, `385` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_calibration_MuseScoreOracle_py["MuseScoreOracle.py (10)"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (10)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (9)"]
    UP_engine_synthesis_DynamicMixerSolver_py["DynamicMixerSolver.py (9)"]
    UP_engine_synthesis_ResidualEvaluator_py["ResidualEvaluator.py (9)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (8)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_calibration_DeTailStore_py["DeTailStore.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (11)"]
    DN_engine_Config_py["Config.py (5)"]
    DN_engine_calibration_VoiceAllocator_py["VoiceAllocator.py (2)"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (2)"]
  end
  UP_engine_calibration_MuseScoreOracle_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_PipelineRefinement_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_synthesis_DynamicMixerSolver_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_synthesis_ResidualEvaluator_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_calibration_DeTailStore_py
  OW_engine_calibration_DeTailStore_py --> DN_engine_Schema_py
  OW_engine_calibration_DeTailStore_py --> DN_engine_Config_py
  OW_engine_calibration_DeTailStore_py --> DN_engine_ingress_CodecProfile_py
  OW_engine_calibration_DeTailStore_py --> DN_engine_calibration_VoiceAllocator_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/calibration/MuseScoreOracle.py` | `10` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/ropetree/HybridRefiner.py` | `10` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/PipelineRefinement.py` | `9` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `9` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/synthesis/ResidualEvaluator.py` | `9` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/coupled/CoupledGraphRunner.py` | `8` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/Pipeline.py` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/CorpusBuilder.py` | `6` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/ropetree/RopeCoordinator.py` | `6` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/spectral/GaussNewtonSolver.py` | `6` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |
| `engine/synthesis/BusOuterLoop.py` | `6` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusPhysics.py` | `6` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/dna/BarPacker.py` | `5` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/spectral/EigenNewton.py` | `5` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/synthesis/BusInnerSolver.py` | `5` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/spectral/CQTNMF.py` | `4` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `4` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusFeatureExtract.py` | `4` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusRobGate.py` | `4` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/dna/DNASolver.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/synthesis/ArticulationFSM.py` | `3` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/calibration/VoiceAllocator.py` | `2` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/calibration/__init__.py` | `2` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `11` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `5` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/VoiceAllocator.py` | `2` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/ingress/CodecProfile.py` | `2` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_wp3_dual_clock_bus.py` | `16` |
| `tests/test_sprint8_tuning_detail_codec.py` | `9` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `8` |
| `tests/test_s01_hygiene_bugs_polar.py` | `7` |
| `tests/test_calibration.py` | `6` |
| `tests/test_unit1b_musesounds_cal_and_prior.py` | `6` |
| `tests/test_unit1a_ingress_hall_tuning_codec.py` | `5` |
| `tests/test_dna_part_e_benchmark.py` | `4` |
| `tests/test_dynamic_mixer_solver.py` | `4` |
| `tests/test_export_roundtrip.py` | `4` |
| `tests/test_real_world_blind_benchmarks.py` | `4` |
| `tests/test_s04_statetensor_transkun_rob.py` | `4` |
| `tests/conftest.py` | `3` |
| `tests/test_all_features_and_byok_isolated.py` | `3` |
| `tests/test_dna_part_a.py` | `3` |
| `tests/test_dna_part_d.py` | `3` |
| `tests/test_gate6_dna_scale.py` | `3` |
| `tests/test_rope_tree.py` | `3` |
| `tests/test_transition_step4_eigen_newton_byok.py` | `3` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `3` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `3` |
| `tests/test_spectral.py` | `2` |
| `tests/test_gate3_quantizer_engraving.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/DeTailStore.py` | `engine.calibration.DeTailStore` | `505` | `14` | `C100` | `385` | `2` | `2` | `0` / `3` |

### `engine/calibration/DeTailStore.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_SCHEMA_SQL` | `L111` | `"\nCREATE TABLE IF NOT EXISTS calibration_templates (\n    preset_name TEXT NOT NULL,\n    instrumentId TEXT NOT NULL,\n    midiPitch INTEGER NOT NULL,\n    dynamic TEXT NOT NULL DEFAULT 'mf',\n    sampleRate INTEG...` |
| `_UPSERT_TEMPLATE_SQL` | `L158` | `'\nINSERT INTO calibration_templates (\n    preset_name, instrumentId, midiPitch, dynamic,\n    sampleRate, n_cqt_bins, spectral_centroid_hz,\n    attack_rms, sustain_rms, sustain_cqt_norm, tail_decay_sec,\n    har...` |

#### Classes & Complete Data Contracts

##### `MultiDynamicBasis` (`L18`) — F06/F07 3-Dynamic MuseSounds Core Basis (`p`, `mf`, `f`, with clean fallback to `pp/mf/ff` or single `mf` when a preset only has 1 dynamic layer calibrated).

| Field | Type | Default |
|---|---|---|
| `presetName` | `str` | `-` |
| `codecProfile` | `str` | `-` |
| `synTuningBins` | `float` | `-` |
| `layers` | `dict[str, tuple[np.ndarray, list[tuple[str, int]], list[DeTailRecord], np.nda...` | `-` |
| `keyMaps` | `dict[str, dict[tuple[str, int], int]]` | `-` |
| `pitchMaps` | `dict[str, dict[int, int]]` | `-` |
| `dynAnchors` | `tuple[tuple[str, float], ...]` | `-` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `primaryLayer` | **public** | `L35` | `2` | `() -> tuple[np.ndarray, list[tuple[str, int]], list[DeTailRecord], np.ndarray]` | - |
| `velocityWeights` | **public** | `L40` | `8` | `(velocity) -> list[tuple[str, float]]` | Compute continuous linear blend weights over available calibrated dynamic layers. |
| `interpolateNoteTemplate` | **public** | `L62` | `14` | `(instrumentId, midiPitch, velocity) -> tuple[np.ndarray, np.ndarray, float, list[float]...` | Return velocity-interpolated `(sustain_cqt_unit, tail_cqt_unit, tail_decay_sec, harmonic_ratios)` for a single `(instrumentId, midiPitch,... |

##### `DeTailStore` (`L229`) — SQLite storage for MuseScore 4 timbre/de-tail spectral templates and slice residuals.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L232` | `3` | `(dbPath) -> None` | - |
| `_connect` | internal | `L245` | `2` | `() -> Iterator[sqlite3.Connection]` | - |
| `upsertTemplate` | **public** | `L258` | `1` | `(presetName, record, sustainCqt, tailCqt) -> None` | - |
| `upsertMany` | **public** | `L269` | `2` | `(presetName, items) -> int` | - |
| `countTemplates` | **public** | `L282` | `2` | `(presetName, dynamic) -> int` | - |
| `listInstruments` | **public** | `L290` | `2` | `(presetName, dynamic) -> list[str]` | - |
| `loadBasisMatrix` | **public** | `L298` | `7` | `(presetName, instrumentIds, dynamic) -> tuple[np.ndarray, list[tuple[str, int]], list[D...` | Return (W_sustain [nBins, K], keys [(inst, midi)], records, W_tail [nBins, K]). |
| `saveResidualBar` | **public** | `L358` | `1` | `(runId, measureNumber, startSec, endSec, cqtResidual, confidence) -> None` | - |
| `saveCodecWeights` | **public** | `L370` | `1` | `(presetName, codecProfile, weights, channels) -> None` | - |
| `loadCodecWeights` | **public** | `L382` | `6` | `(presetName, codecProfile) -> tuple[np.ndarray, list[str]] \| None` | - |
| `saveMeta` | **public** | `L411` | `1` | `(presetName, metaKey, metaValue) -> None` | - |
| `loadMeta` | **public** | `L422` | `2` | `(presetName, metaKey, default) -> str \| None` | - |
| `loadSynTuningBins` | **public** | `L430` | `3` | `(presetName) -> float` | - |
| `loadMultiDynamicBasis` | **public** | `L439` | `11` | `(presetName, instrumentIds, codecProfile) -> MultiDynamicBasis` | Load available calibrated dynamic layers for `presetName` under `codecProfile` (preferring `p/mf/f`, `pp/mf/ff`, then single `mf`, fallin... |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_codecFallbackOrder` | internal | `L180` | `2` | `(codecProfile) -> tuple[str, ...]` | - |
| `_buildBasisIndexMaps` | internal | `L189` | `4` | `(layers) -> tuple[dict[str, dict[tuple[str, int], int]], dict[str, dict[int, int]]]` | - |
| `_serializeTemplateRow` | internal | `L203` | `2` | `(presetName, record, sustainCqt, tailCqt) -> tuple[object, ...]` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [10. Oracle Templates & Shifted CQT](10-Oracle-Templates-And-Shifted-CQT.md) | Next: [12. Voice Allocator & Counterpoint](12-Voice-Allocator-And-Counterpoint-Splitting.md)
