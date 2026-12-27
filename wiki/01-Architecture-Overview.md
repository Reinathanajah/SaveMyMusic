# 01. Architecture Overview

> Layered local CPU-only design connecting signal physics, neural frontends, closed-loop MuseScore 4 verification, and concert engraving.

## Design Philosophy

SaveMyMusic is engineered as a **closed-loop physical and symbolic score recovery engine** that runs entirely on a local CPU workstation without daemon servers, cloud GPUs, or C++ compilation toolchains. Rather than trusting a single one-way neural transcriber, every layer produces typed, auditable intermediate representations (`CamelModel` Pydantic schemas) verified against the actual acoustic rendering engine (**MuseScore 4 CLI** with **MuseSounds Core**).

### Core Architectural Invariants

1. **Physical Grounding via Local Oracle**: Every instrument timbre in an instrumentation preset (`solo_piano`, `chamber_strings`, `full_orchestra`) is calibrated directly through headless `MuseScore4.exe -j batch.json` probes and cached in SQLite (`DeTailStore`).
2. **Pure Stateless Determinism**: `runRecoveryStage2(..., stateless=True)` isolates each invocation from external scratch caches so repeated runs on identical audio yield reproducible symbolic MusicXML output.
3. **Hard Modularity & Complexity Discipline**: Every module under `engine/` obeys `LOC <= 550`, `McCabe CC <= 15`, Transkun-style `PascalCase`/`camelCase` naming, and zero circular imports.
4. **Zero-Audio-Egress BYOK Boundary**: When optional Stage 3C LLM refinement is enabled, `assertZeroAudioEgress` strictly forbids raw PCM, spectrograms, or binary blobs from ever leaving the local host.

## Package Topology

```mermaid
flowchart TD
  Root["engine/ (CLI, Config, Schema, Pipeline*)"] --> Ing["ingress/ (FFmpeg, HallReverb, CodecProfile)"]
  Root --> Cal["calibration/ (MuseScoreOracle, DeTailStore, VoiceAllocator)"]
  Root --> Str["structure/ (BeatTracker, TempogramViterbi, KeyDetector, FormAnalyzer)"]
  Root --> Spc["spectral/ (CQTNMF, NeuralPiano, NeuralOrchestra, EigenNewton)"]
  Root --> Cnd["conductor/ (GlobalController, RTree2D, RhythmQuantizer, BeamingRules)"]
  Root --> Syn["synthesis/ (ArticulationFSM, DynamicMixerSolver, SphereManifold, DualClockBus)"]
  Root --> Rop["ropetree/ (RopeTree, RopeCoordinator, OrchestrationPrior, HybridRefiner)"]
  Root --> DNA["dna/ (VEBTree, VEBUniverse, DNASolver, DNABridge, LaplaceShard)"]
  Root --> Ref["refiner/ (Prompts, LLMClient, PatchApplier)"]
  Root --> Exp["export/ (MusicXMLWriter, DurationDecomposer, ResidualHeatmap, AcousticLayer)"]
```

## Subpackage Metrics

| Subpackage | Files | Total LOC | Max File LOC | Max Function CC | Primary Responsibility |
|---|---:|---:|---:|---:|---|
| `engine/` (root) | 8 | 2,643 | 468 | 13 | CLI, Config, Schema IR, Pipeline orchestration |
| `engine/ingress/` | 4 | 998 | 404 | 12 | FFmpeg PCM decode, Hall RT60 acoustics, social codec weights |
| `engine/calibration/` | 5 | 1,382 | 532 | 15 | Batched MS4 oracle rendering, SQLite DeTailStore, voice splitting |
| `engine/structure/` | 10 | 2,566 | 395 | 15 | Silence split, DP beat/tempo tracking, 24-state key HMM, form |
| `engine/spectral/` | 11 | 3,386 | 515 | 15 | CQT-NMF, Transkun V2, YourMT3+, HotSpectralDB, Gauss-Newton |
| `engine/conductor/` | 14 | 4,280 | 424 | 15 | 2D R-Tree, GlobalController routing, DP quantizer, beaming, RMS F25 |
| `engine/synthesis/` | 15 | 4,103 | 498 | 15 | Articulation FSM, LSQ mixer, Sphere manifold, Dual-Clock Bus |
| `engine/ropetree/` | 6 | 1,736 | 495 | 15 | O(log N) RopeTree slices, Bayesian prior, hybrid refinement loop |
| `engine/dna/` | 14 | 4,810 | 549 | 15 | Sparse vEB tree, Morton/SimHash, Laplace shards, Song DNA solver |
| `engine/refiner/` | 4 | 1,286 | 543 | 10 | Zero-audio-egress BYOK client, symbolic patch applier & guards |
| `engine/export/` | 9 | 2,588 | 499 | 15 | MusicXML 4.0 writer, `.mscz` export, heatmap HTML, acoustic layer |

## Mathematical Formulations & System Invariants

SaveMyMusic formulates **closed-loop score recovery** as minimizing the **multi-resolution perceptual spectrogram discrepancy** between observed concert audio `yObs` and the **MuseScore 4 oracle rendering** `S(G)` of candidate symbolic score `G`, subject to **symbolic playability** and **harmonic prior constraints**:

$$
G^* = \arg\min_{G \in \mathcal{G}_{\text{playable}}} \Big\{ \mathcal{L}_{\text{CQT}}\big(V(y_{\text{obs}}),\, \mathcal{H}_{\text{hall}}(V(S(G)))\big) + \lambda_{\text{prior}} \mathcal{R}_{\text{prior}}(G) + \lambda_{\text{DNA}} \mathcal{R}_{\text{DNA}}(G) \Big\}
$$

- **Observable Input Tensor**: `V(yObs)` is the **phase-invariant Constant-Q magnitude spectrogram** with `nBins = 252` (`binsPerOctave = 36`, 7 octaves from `C1` to `C8`).
- **Causal Acoustic Operator**: `H_hall` models **concert-hall reverberation** (`rt60Sec`, `wetDryRatio`) and **social lossy codec attenuation** (`wEmp`).
- **Structural Complexity Bound**: Every module `m` across all `100` files in `engine/` satisfies **strict McCabe and size invariants**:

$$
\forall m \in \text{engine/}, \quad \text{LOC}(m) \le 550 \quad \land \quad \max_{f \in m} \text{CC}(f) \le 15
$$

## Graphify Tree Observability

- **Architectural Layer**: **Core & Contracts**
- **Owned Tree Nodes**: `3` module(s) (`__init__.py, DeTailBasis.py, OracleProbeXml.py`)
- **Graphify Community Membership**: `Community 5`, `Community 40`, `Community 42`, `Community 71`, `Community 184`, `Community 211`
- **Live AST Footprint**: `24` Graphify symbol nodes, `194` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_calibration_DeTailStore_py["DeTailStore.py (22)"]
    UP_engine_calibration_MuseScoreOracle_py["MuseScoreOracle.py (15)"]
    UP_engine_synthesis_BusPhysics_py["BusPhysics.py (6)"]
    UP_engine_synthesis_BusInnerSolver_py["BusInnerSolver.py (4)"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (4)"]
    UP_engine_synthesis_BusRobGate_py["BusRobGate.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine___init___py["__init__.py"]
    OW_engine_calibration_DeTailBasis_py["DeTailBasis.py"]
    OW_engine_calibration_OracleProbeXml_py["OracleProbeXml.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (13)"]
    DN_engine_calibration_OracleTemplates_py["OracleTemplates.py (3)"]
  end
  UP_engine_calibration_DeTailStore_py --> OW_engine_calibration_DeTailBasis_py
  UP_engine_synthesis_BusPhysics_py --> OW_engine_calibration_DeTailBasis_py
  UP_engine_synthesis_BusInnerSolver_py --> OW_engine_calibration_DeTailBasis_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_calibration_DeTailBasis_py
  UP_engine_synthesis_BusRobGate_py --> OW_engine_calibration_DeTailBasis_py
  OW_engine_calibration_DeTailBasis_py --> DN_engine_Schema_py
  UP_engine_calibration_MuseScoreOracle_py --> OW_engine_calibration_OracleProbeXml_py
  OW_engine_calibration_OracleProbeXml_py --> DN_engine_Schema_py
  OW_engine_calibration_OracleProbeXml_py --> DN_engine_calibration_OracleTemplates_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/calibration/DeTailStore.py` | `22` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/MuseScoreOracle.py` | `15` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/synthesis/BusPhysics.py` | `6` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusInnerSolver.py` | `4` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusOuterLoop.py` | `4` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusRobGate.py` | `4` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/spectral/GaussNewtonSolver.py` | `3` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |
| `engine/calibration/__init__.py` | `2` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/synthesis/BusFeatureExtract.py` | `2` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `1` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `13` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/calibration/OracleTemplates.py` | `3` | [10-Oracle-Templates-And-Shifted-CQT](10-Oracle-Templates-And-Shifted-CQT.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_bus_discrete_refiner_unit.py` | `4` |
| `tests/test_bus_missing_note_unit.py` | `4` |
| `tests/test_detail_store_contracts.py` | `4` |
| `tests/test_bus_feature_extract_unit.py` | `3` |
| `tests/test_bus_outer_loop_unit.py` | `3` |
| `tests/test_bus_inner_solver_unit.py` | `1` |
| `tests/test_bus_physics_unit.py` | `1` |
| `tests/test_bus_rob_gate_unit.py` | `1` |
| `tests/test_gauss_newton_unit.py` | `1` |
| `tests/test_s04_statetensor_transkun_rob.py` | `1` |
| `tests/test_sprint8_tuning_detail_codec.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/__init__.py` | `engine` | `3` | `0` | `C71` | `1` | `0` | `0` | `0` / `0` |
| `engine/calibration/DeTailBasis.py` | `engine.calibration.DeTailBasis` | `267` | `10` | `C184` | `136` | `4` | `1` | `0` / `8` |
| `engine/calibration/OracleProbeXml.py` | `engine.calibration.OracleProbeXml` | `200` | `10` | `C42` | `57` | `4` | `0` | `1` / `7` |

### `engine/__init__.py`

> SaveMyMusic CPU-only orchestral audio-to-MuseScore 4 recovery engine.

**Package Initializer**: Marks `engine` as a clean Python subpackage with `0` side-effect imports.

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

### `engine/calibration/OracleProbeXml.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BEAT_TYPE_MAP` | `L13` | `{1: ('quarter', False), 2: ('half', False), 3: ('half', True), 4: ('whole', False)}` |
| `_DYNAMIC_MIDI_VEL` | `L19` | `{'ppp': 24, 'pp': 40, 'p': 54, 'mp': 70, 'mf': 86, 'f': 112, 'ff': 118, 'fff': 127}` |
| `DEFAULT_MS4_BATCH_TIMEOUT_SEC` | `L22` | `300` |
| `DEFAULT_MS4_CONVERT_TIMEOUT_SEC` | `L23` | `120` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_sanitizeFilenameToken` | internal | `L26` | `2` | `(token) -> str` | - |
| `_validateTimeoutSec` | internal | `L31` | `3` | `(timeoutSec) -> float` | - |
| `_resolveProbePitches` | internal | `L38` | `7` | `(inst, step, pitchesByInstrument) -> tuple[list[int], list[int]]` | - |
| `_appendDurationAndType` | internal | `L57` | `3` | `(el, beats, divisions) -> None` | - |
| `_appendProbeSetupAttributes` | internal | `L68` | `2` | `(measure, divisions, beatsPerMeasure, instrument, bpm, dynamic, transposeSemitones) -> None` | - |
| `_validateProbeInputs` | internal | `L109` | `9` | `(pitches, bpm, noteBeats, tailRestBeats, dynamic) -> None` | - |
| `buildCalibrationProbeMusicxml` | **public** | `L122` | `8` | `(instrument, pitches, bpm, noteBeats, tailRestBeats, dynamic) -> str` | Build a MusicXML 4.0 multi-measure probe score (1 pitch + release tail per measure). |
| `_validateRenderedOutput` | internal | `L176` | `10` | `(dst) -> str \| None` | - |

---

**Navigation:** [Wiki Home](Home.md) | Next: [02. Pipeline Orchestration](02-Pipeline-Orchestration.md)
