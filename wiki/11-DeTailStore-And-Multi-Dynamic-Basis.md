# 11. DeTailStore SQLite & Multi-Dynamic Basis

> Persistent native `264`-bin SQLite timbre/residual/codec store (`DeTailStore.py`) and continuous `[1..127]` velocity template interpolation with codec fallback (`DeTailBasis.py`).

## SQLite Storage Schema (`data/calibration.sqlite`)

`engine/calibration/DeTailStore.py` manages relational timbre, residual, codec-weight, and metadata tables under WAL journal mode (100% native `264`-bin `A0..C8` templates; legacy `252`-bin padding purged in `S01` with fail-loud bin-count validation):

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

## Continuous Velocity Interpolation & Codec Fallback (`DeTailBasis.py`)

`engine/calibration/DeTailBasis.py` extracts `MultiDynamicBasis`, `velocityWeights`, `_blendMatchedLayers`, and `_codecFallbackOrder` (`social_lossy_mix -> youtube_opus128 -> none`) so real acoustic instruments smoothly interpolate spectral brightness across calibrated `p / mf / f` layers without crashing on partial lossy-codec calibration tables.

## Mathematical Formulations & Multi-Dynamic 264-Bin Basis Matrix

`DeTailStore.py` and `DeTailBasis.py` persist native **`264`-bin (`A0..C8`)** calibrated instrument templates inside SQLite (`data/calibration.sqlite`) keyed by `(presetName, instrumentId, midiPitch, dynamicKey)` with fail-loud bin-count validation (legacy `252`-bin padding purged in `S01`). Loading a `MultiDynamicBasis` stacks `K` unit-norm template columns per dynamic layer `d in {p, mf, f}`:

$$
W^{(d)} = \big[ \mathbf{w}_1^{(d)},\; \mathbf{w}_2^{(d)},\; \dots,\; \mathbf{w}_K^{(d)} \big] \in \mathbb{R}_+^{264 \times K}, \qquad \|\mathbf{w}_j^{(d)}\|_2 = 1
$$

- **Continuous Velocity Blending (`DeTailBasis.MultiDynamicBasis.velocityWeights`)**: Maps any MIDI velocity `v in [1, 127]` smoothly across calibrated `p / mf / f` timbral layers via piecewise-linear barycentric weights `alpha_d(v)` with ordered codec fallback (`social_lossy_mix -> youtube_opus128 -> none`):

$$
\mathbf{w}(p, v) = \frac{\sum_{d} \alpha_d(v)\, \mathbf{w}_p^{(d)}}{\left\|\sum_{d} \alpha_d(v)\, \mathbf{w}_p^{(d)}\right\|_2 + \epsilon}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1: Calibration & Oracle**
- **Owned Tree Nodes**: `2` module(s) (`DeTailBasis.py, DeTailStore.py`)
- **Graphify Community Membership**: `Community 46`, `Community 78`, `Community 197`
- **Live AST Footprint**: `36` Graphify symbol nodes, `634` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (14)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (13)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (11)"]
    UP_engine_calibration_MuseScoreOracle_py["MuseScoreOracle.py (11)"]
    UP_engine_synthesis_ResidualEvaluator_py["ResidualEvaluator.py (10)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (9)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_calibration_DeTailBasis_py["DeTailBasis.py"]
    OW_engine_calibration_DeTailStore_py["DeTailStore.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (19)"]
    DN_engine_Config_py["Config.py (7)"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (3)"]
    DN_engine_calibration_VoiceAllocator_py["VoiceAllocator.py (2)"]
  end
  OW_engine_calibration_DeTailStore_py --> OW_engine_calibration_DeTailBasis_py
  OW_engine_calibration_DeTailBasis_py --> DN_engine_Schema_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_PipelineRefinement_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_calibration_MuseScoreOracle_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_PipelineFrontend_py --> OW_engine_calibration_DeTailStore_py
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
| `engine/ropetree/HybridRefiner.py` | `14` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/PipelineRefinement.py` | `13` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `11` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/calibration/MuseScoreOracle.py` | `11` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/synthesis/ResidualEvaluator.py` | `10` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/coupled/CoupledGraphRunner.py` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/CorpusBuilder.py` | `9` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `9` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/Pipeline.py` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ropetree/RopeCoordinator.py` | `7` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/synthesis/BusPhysics.py` | `6` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/dna/BarPacker.py` | `5` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/spectral/EigenNewton.py` | `5` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/synthesis/BusInnerSolver.py` | `5` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusOuterLoop.py` | `5` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/spectral/CQTNMF.py` | `4` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/spectral/GaussNewtonSolver.py` | `4` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |
| `engine/synthesis/BusRobGate.py` | `4` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/dna/Benchmark.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/DNASolver.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/synthesis/ArticulationFSM.py` | `3` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/synthesis/BusFeatureExtract.py` | `3` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/PipelineRMSExport.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/calibration/VoiceAllocator.py` | `2` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/calibration/__init__.py` | `2` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `2` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/spectral/MIDISeed.py` | `1` | [23-MIDI-Seed-Fusion](23-MIDI-Seed-Fusion.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `19` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `7` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/ingress/CodecProfile.py` | `3` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/calibration/VoiceAllocator.py` | `2` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_detail_store_contracts.py` | `51` |
| `tests/test_musescore_oracle_unit.py` | `10` |
| `tests/test_wp3_dual_clock_bus.py` | `10` |
| `tests/test_bus_physics_unit.py` | `9` |
| `tests/test_sprint8_tuning_detail_codec.py` | `9` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `8` |
| `tests/test_bus_outer_loop_unit.py` | `7` |
| `tests/test_bus_inner_solver_unit.py` | `6` |
| `tests/test_bus_rob_gate_unit.py` | `6` |
| `tests/test_calibration.py` | `6` |
| `tests/test_residual_evaluator_unit.py` | `6` |
| `tests/test_s01_hygiene_bugs_polar.py` | `6` |
| `tests/test_s04_statetensor_transkun_rob.py` | `6` |
| `tests/test_w1_foundation_and_physics_parity.py` | `6` |
| `tests/test_dna_part_a.py` | `5` |
| `tests/conftest.py` | `4` |
| `tests/test_articulation_fsm.py` | `4` |
| `tests/test_bus_discrete_refiner_unit.py` | `4` |
| `tests/test_bus_missing_note_unit.py` | `4` |
| `tests/test_dna_part_e_benchmark.py` | `4` |
| `tests/test_dynamic_mixer_solver.py` | `4` |
| `tests/test_export_roundtrip.py` | `4` |
| `tests/test_orchestration_prior_unit.py` | `4` |
| `tests/test_real_world_blind_benchmarks.py` | `4` |
| `tests/test_synthesis_lazy_exports.py` | `4` |
| `tests/test_bus_feature_extract_unit.py` | `3` |
| `tests/test_coupled_runner_coherence.py` | `3` |
| `tests/test_dna_part_d.py` | `3` |
| `tests/test_w4d2_11_monotonic_bus_and_dag.py` | `2` |
| `tests/test_gauss_newton_unit.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/DeTailBasis.py` | `engine.calibration.DeTailBasis` | `267` | `10` | `C46` | `138` | `4` | `1` | `0` / `8` |
| `engine/calibration/DeTailStore.py` | `engine.calibration.DeTailStore` | `358` | `11` | `C46` | `496` | `0` | `1` | `0` / `1` |

### `engine/calibration/DeTailBasis.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_SINGLE_DYNAMIC_FALLBACKS` | `L13` | `(('mf', 86.0), ('f', 112.0), ('p', 54.0), ('ff', 118.0), ('pp', 40.0), ('mp', 68.0), ('fff', 124.0), ('ppp', 28.0))` |
| `_ALL_LOSSY_FALLBACKS` | `L18` | `('social_lossy_mix', 'youtube_opus128', 'youtube_aac128', 'tiktok_aac96', 'repost_mp3_128')` |
| `_SCHEMA_SQL` | `L26` | `"\nCREATE TABLE IF NOT EXISTS calibration_templates (\n    preset_name TEXT NOT NULL,\n    instrumentId TEXT NOT NULL,\n    midiPitch INTEGER NOT NULL,\n    dynamic TEXT NOT NULL DEFAULT 'mf',\n    sampleRate INTEG...` |
| `_UPSERT_TEMPLATE_SQL` | `L70` | `'\nINSERT INTO calibration_templates (\n    preset_name, instrumentId, midiPitch, dynamic,\n    sampleRate, n_cqt_bins, spectral_centroid_hz,\n    attack_rms, sustain_rms, sustain_cqt_norm, tail_cqt_norm, tail_deca...` |

#### Classes & Complete Data Contracts

##### `MultiDynamicBasis` (`L89`) — F06/F07 3-Dynamic MuseSounds Core Basis (`p`, `mf`, `f`, with clean fallback to `pp/mf/ff` or single dynamic layer). Supports continuous velocity interpolation across `[1..127]`.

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
| `primaryLayer` | **public** | `L104` | `3` | `() -> tuple[np.ndarray, list[tuple[str, int]], list[DeTailRecord], np.ndarray]` | - |
| `velocityWeights` | **public** | `L111` | `10` | `(velocity) -> list[tuple[str, float]]` | Compute continuous linear blend weights over available calibrated dynamic layers. |
| `_lookupTemplateIndex` | internal | `L138` | `1` | `(dName, instrumentId, midiPitch) -> int \| None` | - |
| `interpolateNoteTemplate` | **public** | `L141` | `8` | `(instrumentId, midiPitch, velocity) -> tuple[np.ndarray, np.ndarray, float, list[float]...` | Return velocity-interpolated `(sustainCqtUnit, tailCqtUnit, tailDecaySec, harmonicRatios)`. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_blendMatchedLayers` | internal | `L162` | `6` | `(matched) -> tuple[np.ndarray, np.ndarray, float, list[float]]` | - |
| `_codecFallbackOrder` | internal | `L179` | `2` | `(codecProfile) -> tuple[str, ...]` | - |
| `_codecWeightCandidates` | internal | `L188` | `2` | `(codecProfile) -> tuple[str, ...]` | - |
| `_normalizeInstrumentIds` | internal | `L194` | `3` | `(instrumentIds, presetName) -> list[str] \| None` | - |
| `_decodeFloat32Blob` | internal | `L203` | `3` | `(blob, label) -> np.ndarray` | - |
| `_decodeTemplateRow` | internal | `L210` | `7` | `(presetName, row, expectedBins, expectedSr) -> tuple[np.ndarray, np.ndarray, tuple[str, int]...` | - |
| `_buildBasisIndexMaps` | internal | `L232` | `6` | `(layers) -> tuple[dict[str, dict[tuple[str, int], int]], dict[str, dict[int, int]]]` | - |
| `_serializeTemplateRow` | internal | `L246` | `8` | `(presetName, record, sustainCqt, tailCqt) -> tuple[object, ...]` | - |

### `engine/calibration/DeTailStore.py`

#### Classes & Complete Data Contracts

##### `DeTailStore` (`L45`) — SQLite storage for MuseScore 4 timbre/de-tail spectral templates and slice residuals.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L48` | `8` | `(dbPath) -> None` | - |
| `close` | **public** | `L77` | `2` | `() -> None` | - |
| `_connect` | internal | `L83` | `10` | `(readonly) -> Iterator[sqlite3.Connection]` | - |
| `upsertTemplate` | **public** | `L108` | `1` | `(presetName, record, sustainCqt, tailCqt) -> None` | - |
| `upsertMany` | **public** | `L115` | `2` | `(presetName, items) -> int` | - |
| `countTemplates` | **public** | `L123` | `4` | `(presetName, dynamic, instrumentIds) -> int` | - |
| `listInstruments` | **public** | `L136` | `2` | `(presetName, dynamic) -> list[str]` | - |
| `_queryTemplateRows` | internal | `L144` | `5` | `(presetName, dynamic, reqInsts) -> list[tuple[object, ...]]` | - |
| `loadBasisMatrix` | **public** | `L163` | `11` | `(presetName, instrumentIds, dynamic, cqtCfg) -> tuple[np.ndarray, list[tuple[str, int]]...` | Return (W_sustain [nBins, K], keys [(inst, midi)], records, W_tail [nBins, K]). |
| `saveResidualBar` | **public** | `L183` | `3` | `(runId, measureNumber, startSec, endSec, cqtResidual, confidence) -> None` | - |
| `loadResidualBars` | **public** | `L202` | `2` | `(runId) -> list[ResidualBar]` | Load saved per-measure CQT residual bars for `runId`, ordered by measure number. |
| `saveCodecWeights` | **public** | `L215` | `9` | `(presetName, codecProfile, weights, channels) -> None` | - |
| `loadCodecWeights` | **public** | `L234` | `9` | `(presetName, codecProfile, cqtCfg) -> tuple[np.ndarray, list[str]] \| None` | - |
| `saveMeta` | **public** | `L258` | `1` | `(presetName, metaKey, metaValue) -> None` | - |
| `loadMeta` | **public** | `L266` | `2` | `(presetName, metaKey, default) -> str \| None` | - |
| `loadSynTuningBins` | **public** | `L274` | `4` | `(presetName) -> float` | - |
| `_hasTemplatesFor` | internal | `L284` | `4` | `(presetName, dynamic, reqInsts) -> bool` | - |
| `_loadSingleDynamicFallback` | internal | `L292` | `4` | `(presetName, reqInsts, codecOrder, cqtCfg) -> tuple[dict[str, tuple[np.ndarray, list[tu...` | - |
| `loadMultiDynamicBasis` | **public** | `L304` | `10` | `(presetName, instrumentIds, codecProfile, cqtCfg) -> MultiDynamicBasis` | Load calibrated dynamic layers for `presetName` under `codecProfile` (triples or single layer). |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_configureDiskConnection` | internal | `L32` | `4` | `(conn, readonly) -> None` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [10. Oracle Templates & Shifted CQT](10-Oracle-Templates-And-Shifted-CQT.md) | Next: [12. Voice Allocator & Counterpoint](12-Voice-Allocator-And-Counterpoint-Splitting.md)
