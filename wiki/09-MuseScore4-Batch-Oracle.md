# 09. MuseScore 4 Batch Oracle

> Headless single-invocation `MuseScore4.exe -j batch.json` synthesis and chromatic calibration driver.

## Headless Batch Rendering Architecture

Launching MuseScore 4 once per note or once per measure would incur massive Qt/MuseSounds startup latency (`~5-8 seconds` per process). `engine/calibration/MuseScoreOracle.py` eliminates this overhead using MuseScore 4's native JSON batch queue (`MuseScore4.exe -j batch.json`), rendering dozens of probe scores or dirty-slice MusicXML files inside **one single process invocation**.

```mermaid
flowchart LR
  P["InstrumentationPreset"] --> XML["buildCalibrationProbeMusicxml (1 score per instrument x dynamic)"]
  XML --> BJ["batch.json job list"]
  BJ --> MS4["MuseScore4.exe -j batch.json (MuseSounds Core)"]
  MS4 --> WAV["Probe WAV renders"]
  WAV --> COD["Optional Forward Codec (social_lossy_mix / opus128)"]
  COD --> TPL["OracleTemplates extraction + DeTailStore SQLite"]
```

## Calibration Workflows

1. **`calibratePreset`**: Standard single-dynamic (`mf`) calibration across all instruments in a preset with configurable chromatic `pitchStepSemitones` (`1` = full chromatic, `2-3` = fast probe + automatic shifted-CQT chromatic interpolation).
2. **`calibratePresetMultiDynamic`**: Full 3-dynamic (`p`, `mf`, `f`) MuseSounds Core calibration storing both lossless (`p`, `mf`, `f`) and lossy (`p@social_lossy_mix`, `mf@social_lossy_mix`, `f@social_lossy_mix`) layers plus the oracle's own measured `syn_tuning_bins` metadata.
3. **`runMusescoreBatch`**: Generic fault-tolerant batch runner shared by Calibration, RopeTree dirty-slice evaluation, Dual-Clock Bus outer verification, and MusicXML-to-`.mscz` export.

## Mathematical Formulations & Single-Invocation Batch Oracle

`MuseScoreOracle.py` eliminates Qt/MuseSounds cold-start overhead (`T_boot ~ 6s`) by packing `M` instrument-dynamic probe scores into a **single headless `MuseScore4.exe -j batch.json` call**. Total calibration runtime scales as:

$$
T_{\text{batch}}(M) = T_{\text{boot}} + \sum_{j=1}^{M} T_{\text{render}}(j) \ll M \cdot T_{\text{boot}} + \sum_{j=1}^{M} T_{\text{render}}(j)
$$

- **Deterministic Probe Grid Timing**: Each chromatic probe pitch `p` occupies one measure of `noteBeats` sustain plus `tailRestBeats` release at tempo `bpm`:

$$
t_{\text{start}}(i) = i \cdot \frac{60}{\texttt{bpm}} (\texttt{noteBeats} + \texttt{tailRestBeats}), \qquad t_{\text{off}}(i) = t_{\text{start}}(i) + \frac{60}{\texttt{bpm}} \cdot \texttt{noteBeats}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1: Calibration & Oracle**
- **Owned Tree Nodes**: `2` module(s) (`MuseScoreOracle.py, __init__.py`)
- **Graphify Community Membership**: `Community 8`, `Community 30`
- **Live AST Footprint**: `13` Graphify symbol nodes, `259` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_export_MusicXMLWriter_py["MusicXMLWriter.py (5)"]
    UP_engine_Pipeline_py["Pipeline.py (4)"]
    UP_engine_dna_Benchmark_py["Benchmark.py (4)"]
    UP_engine_dna_CorpusBuilder_py["CorpusBuilder.py (4)"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (4)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_calibration_MuseScoreOracle_py["MuseScoreOracle.py"]
    OW_engine_calibration___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (14)"]
    DN_engine_Config_py["Config.py (13)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (12)"]
    DN_engine_calibration_OracleTemplates_py["OracleTemplates.py (12)"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (6)"]
    DN_engine_spectral_CQTNMF_py["CQTNMF.py (5)"]
  end
  OW_engine_calibration___init___py --> OW_engine_calibration_MuseScoreOracle_py
  UP_engine_export_MusicXMLWriter_py --> OW_engine_calibration_MuseScoreOracle_py
  UP_engine_dna_Benchmark_py --> OW_engine_calibration_MuseScoreOracle_py
  UP_engine_dna_CorpusBuilder_py --> OW_engine_calibration_MuseScoreOracle_py
  UP_engine_Pipeline_py --> OW_engine_calibration_MuseScoreOracle_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_calibration_MuseScoreOracle_py
  UP_engine_PipelineFrontend_py --> OW_engine_calibration_MuseScoreOracle_py
  OW_engine_calibration_MuseScoreOracle_py --> DN_engine_Schema_py
  OW_engine_calibration_MuseScoreOracle_py --> DN_engine_Config_py
  OW_engine_calibration_MuseScoreOracle_py --> DN_engine_calibration_OracleTemplates_py
  OW_engine_calibration_MuseScoreOracle_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_calibration_MuseScoreOracle_py --> DN_engine_ingress_CodecProfile_py
  OW_engine_calibration_MuseScoreOracle_py --> DN_engine_spectral_CQTNMF_py
  OW_engine_calibration___init___py --> DN_engine_calibration_DeTailStore_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/export/MusicXMLWriter.py` | `5` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/Pipeline.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/Benchmark.py` | `4` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/CorpusBuilder.py` | `4` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/ropetree/HybridRefiner.py` | `4` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/PipelineFrontend.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/synthesis/BusOuterLoop.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/ResidualEvaluator.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/export/NoteXMLBuilder.py` | `1` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `14` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `13` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/DeTailStore.py` | `12` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/OracleTemplates.py` | `12` | [10-Oracle-Templates-And-Shifted-CQT](10-Oracle-Templates-And-Shifted-CQT.md) |
| `engine/ingress/CodecProfile.py` | `6` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/spectral/CQTNMF.py` | `5` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_dna_part_d.py` | `7` |
| `tests/test_dna_part_e_benchmark.py` | `6` |
| `tests/test_real_world_blind_benchmarks.py` | `6` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `5` |
| `tests/test_dna_part_a.py` | `4` |
| `tests/test_dna_part_c.py` | `4` |
| `tests/test_export_roundtrip.py` | `4` |
| `tests/test_wp3_dual_clock_bus.py` | `4` |
| `tests/conftest.py` | `3` |
| `tests/test_dna_part_b.py` | `3` |
| `tests/test_full_e2e_live_cli.py` | `3` |
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `3` |
| `tests/test_sprint2_musesounds_gain_curve.py` | `3` |
| `tests/test_sprint3_pedal_deinflation.py` | `3` |
| `tests/test_sprint4_leadin_and_fermata.py` | `3` |
| `tests/test_sprint8_tuning_detail_codec.py` | `3` |
| `tests/test_unit1a_ingress_hall_tuning_codec.py` | `3` |
| `tests/test_unit1b_musesounds_cal_and_prior.py` | `3` |
| `tests/test_wp1_stateless_dual_sphere.py` | `3` |
| `tests/test_sprint10_dna_byok_closedloop_rms.py` | `1` |
| `tests/test_sprint7_hand_articulation_populis_key.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/MuseScoreOracle.py` | `engine.calibration.MuseScoreOracle` | `377` | `11` | `C30` | `251` | `0` | `0` | `5` / `6` |
| `engine/calibration/__init__.py` | `engine.calibration` | `18` | `0` | `C30` | `8` | `0` | `0` | `0` / `0` |

### `engine/calibration/MuseScoreOracle.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_resolveProbePitches` | internal | `L27` | `4` | `(inst, step, pitchesByInstrument) -> tuple[list[int], list[int]]` | - |
| `_expandSemitoneTemplates` | internal | `L41` | `3` | `(measured, probePitches, targetPitches, binsPerOctave) -> list[tuple[DeTailRecord, np.ndarra...` | - |
| `_renderProbeJobs` | internal | `L69` | `7` | `(jobList, maxPitches, mscore) -> None` | - |
| `_measureAndStoreTuning` | internal | `L89` | `3` | `(jobList, ccfg, ffmpegPath, store, presetName, dynamics) -> float` | - |
| `_appendProbeSetupAttributes` | internal | `L112` | `1` | `(measure, divisions, beatsPerMeasure, instrument, bpm, dynamic) -> None` | - |
| `buildCalibrationProbeMusicxml` | **public** | `L142` | `6` | `(instrument, pitches, bpm, noteBeats, tailRestBeats, dynamic) -> str` | Build a MusicXML 4.0 multi-measure probe score (1 pitch + release tail per measure). |
| `runMusescoreBatch` | **public** | `L190` | `10` | `(jobs, musescorePath, timeoutSec) -> list[Path]` | Execute multiple MuseScore 4 conversions/renders in a single `-j batch.json` invocation. |
| `convertMusicxmlToMscz` | **public** | `L222` | `4` | `(musicxmlPath, msczPath, musescorePath, timeoutSec) -> Path` | Convert MusicXML 4.0 cleanly to native MuseScore 4 `.mscz`. |
| `calibratePreset` | **public** | `L241` | `8` | `(preset, store, cqtCfg, calCfg, musescorePath, ffmpegPath, pitchesByInstrument) -> int` | Calibrate every instrument in `preset` via single batched `MuseScore4.exe -j` render. |
| `_prepareMultiDynamicJobs` | internal | `L286` | `4` | `(preset, dynamics, step, baseKcfg, pitchesByInstrument, tmp) -> tuple[list[tuple[Path, Path]...` | - |
| `calibratePresetMultiDynamic` | **public** | `L312` | `11` | `(preset, store, dynamics, codecProfiles, cqtCfg, calCfg, musescorePath, ffmpegPath, pitchesB...` | Calibrate every instrument in `preset` across dynamic layers onto canonical A4=440 CQT grid. |

### `engine/calibration/__init__.py`

**Package Re-Exports**:

- From `engine.calibration.DeTailStore`: `DeTailStore`, `assignDuplicateTailVoices`
- From `engine.calibration.MuseScoreOracle`: `buildCalibrationProbeMusicxml`, `calibratePreset`, `calibratePresetMultiDynamic`, `convertMusicxmlToMscz`, `runMusescoreBatch`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [08. Social Lossy Codec Profiles](08-Social-Lossy-Codec-Profiles.md) | Next: [10. Oracle Templates & Shifted CQT](10-Oracle-Templates-And-Shifted-CQT.md)
