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
- **Graphify Community Membership**: `Community 40`, `Community 47`, `Community 50`, `Community 148`, `Community 184`
- **Live AST Footprint**: `22` Graphify symbol nodes, `483` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (14)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (11)"]
    UP_engine_calibration_MuseScoreOracle_py["MuseScoreOracle.py (11)"]
    UP_engine_synthesis_ResidualEvaluator_py["ResidualEvaluator.py (10)"]
    UP_engine_dna_CorpusBuilder_py["CorpusBuilder.py (9)"]
    UP_engine_synthesis_DynamicMixerSolver_py["DynamicMixerSolver.py (9)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_calibration_DeTailStore_py["DeTailStore.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_calibration_DeTailBasis_py["DeTailBasis.py (22)"]
    DN_engine_Schema_py["Schema.py (11)"]
    DN_engine_Config_py["Config.py (7)"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (3)"]
    DN_engine_calibration_VoiceAllocator_py["VoiceAllocator.py (2)"]
  end
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_calibration_MuseScoreOracle_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_PipelineFrontend_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_synthesis_ResidualEvaluator_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_dna_CorpusBuilder_py --> OW_engine_calibration_DeTailStore_py
  UP_engine_synthesis_DynamicMixerSolver_py --> OW_engine_calibration_DeTailStore_py
  OW_engine_calibration_DeTailStore_py --> DN_engine_calibration_DeTailBasis_py
  OW_engine_calibration_DeTailStore_py --> DN_engine_Schema_py
  OW_engine_calibration_DeTailStore_py --> DN_engine_Config_py
  OW_engine_calibration_DeTailStore_py --> DN_engine_ingress_CodecProfile_py
  OW_engine_calibration_DeTailStore_py --> DN_engine_calibration_VoiceAllocator_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ropetree/HybridRefiner.py` | `14` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/PipelineFrontend.py` | `11` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/calibration/MuseScoreOracle.py` | `11` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/synthesis/ResidualEvaluator.py` | `10` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/dna/CorpusBuilder.py` | `9` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `9` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/coupled/CoupledGraphRunner.py` | `8` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/Pipeline.py` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRefinement.py` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ropetree/RopeCoordinator.py` | `7` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/dna/BarPacker.py` | `5` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/spectral/EigenNewton.py` | `5` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/CQTNMF.py` | `4` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/dna/Benchmark.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/DNASolver.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/synthesis/ArticulationFSM.py` | `3` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/PipelineRMSExport.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/calibration/VoiceAllocator.py` | `2` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/spectral/GaussNewtonSolver.py` | `1` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |
| `engine/spectral/MIDISeed.py` | `1` | [23-MIDI-Seed-Fusion](23-MIDI-Seed-Fusion.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `1` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusFeatureExtract.py` | `1` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusInnerSolver.py` | `1` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusOuterLoop.py` | `1` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/calibration/DeTailBasis.py` | `22` | [01-Architecture-Overview](01-Architecture-Overview.md) |
| `engine/Schema.py` | `11` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `7` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/ingress/CodecProfile.py` | `3` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/calibration/VoiceAllocator.py` | `2` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_detail_store_contracts.py` | `47` |
| `tests/test_musescore_oracle_unit.py` | `10` |
| `tests/test_wp3_dual_clock_bus.py` | `10` |
| `tests/test_bus_physics_unit.py` | `8` |
| `tests/test_sprint8_tuning_detail_codec.py` | `8` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `8` |
| `tests/test_calibration.py` | `6` |
| `tests/test_residual_evaluator_unit.py` | `6` |
| `tests/test_s01_hygiene_bugs_polar.py` | `6` |
| `tests/test_bus_inner_solver_unit.py` | `5` |
| `tests/test_bus_rob_gate_unit.py` | `5` |
| `tests/test_dna_part_a.py` | `5` |
| `tests/test_s04_statetensor_transkun_rob.py` | `5` |
| `tests/conftest.py` | `4` |
| `tests/test_articulation_fsm.py` | `4` |
| `tests/test_bus_outer_loop_unit.py` | `4` |
| `tests/test_dna_part_e_benchmark.py` | `4` |
| `tests/test_dynamic_mixer_solver.py` | `4` |
| `tests/test_export_roundtrip.py` | `4` |
| `tests/test_orchestration_prior_unit.py` | `4` |
| `tests/test_real_world_blind_benchmarks.py` | `4` |
| `tests/test_synthesis_lazy_exports.py` | `4` |
| `tests/test_coupled_runner_coherence.py` | `3` |
| `tests/test_dna_part_d.py` | `3` |
| `tests/test_hybrid_refiner_unit.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/DeTailStore.py` | `engine.calibration.DeTailStore` | `358` | `11` | `C40` | `483` | `0` | `1` | `0` / `1` |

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
