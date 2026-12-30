# 09. MuseScore 4 Batch Oracle & Probe XML Generator

> Headless single-invocation `MuseScore4.exe -j batch.json` synthesis driver (`MuseScoreOracle.py`) and deterministic calibration probe XML builder (`OracleProbeXml.py`).

## Headless Batch Rendering Architecture

Launching MuseScore 4 concurrently on Windows triggers Qt single-instance IPC contention and `~5-8 s` cold-start overhead per process. `engine/calibration/MuseScoreOracle.py` paired with `engine/calibration/OracleProbeXml.py` eliminates both hazards using MuseScore 4's native JSON batch queue (`MuseScore4.exe -j batch.json`):

```mermaid
flowchart LR
  P["InstrumentationPreset"] --> XML["OracleProbeXml.py (build probe MusicXML + validate WAV)"]
  XML --> BJ["batch.json job list"]
  BJ --> MS4["MuseScore4.exe -j batch.json (MuseSounds Core)"]
  MS4 --> WAV["Probe WAV renders"]
  WAV --> COD["Optional Forward Codec (social_lossy_mix / opus128)"]
  COD --> TPL["OracleTemplates extraction + 264-bin DeTailStore SQLite"]
```

## Calibration Workflows

1. **`OracleProbeXml.py`**: Generates deterministic probe MusicXML files across chromatic instrument ranges (`_resolveProbePitches`, `_appendProbeSetupAttributes`) and enforces strict post-render WAV integrity (`_validateRenderedOutput`).
2. **`MuseScoreOracle.py`**: Orchestrates `calibratePreset`, `calibratePresetMultiDynamic` (`p`, `mf`, `f` + lossy codec profiles + `syn_tuning_bins` measurement), and fault-tolerant `runMusescoreBatch` shared across Calibration, RopeTree, Dual-Clock Bus outer verification, Closed-Loop RMS, and `.mscz` export.

## Mathematical Formulations & Single-Invocation Batch Oracle

`MuseScoreOracle.py` and `OracleProbeXml.py` eliminate Qt/MuseSounds cold-start overhead (`T_boot ~ 6 s`) and Windows single-instance Qt IPC contention by packing `M` probe scores or dirty-slice MusicXML renders into **one headless `MuseScore4.exe -j batch.json` invocation**:

$$
T_{\text{batch}}(M) = T_{\text{boot}} + \sum_{j=1}^{M} T_{\text{render}}(j) \ll M \cdot T_{\text{boot}} + \sum_{j=1}^{M} T_{\text{render}}(j)
$$

- **Deterministic Probe Grid Timing (`OracleProbeXml.py`)**: Each chromatic probe pitch `p` occupies one measure of `noteBeats` sustain plus `tailRestBeats` release at tempo `bpm`, validated strictly via `_validateRenderedOutput` (`> 44 bytes` finite WAV):

$$
t_{\text{start}}(i) = i \cdot \frac{60}{\texttt{bpm}} (\texttt{noteBeats} + \texttt{tailRestBeats}), \qquad t_{\text{off}}(i) = t_{\text{start}}(i) + \frac{60}{\texttt{bpm}} \cdot \texttt{noteBeats}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1: Calibration & Oracle**
- **Owned Tree Nodes**: `3` module(s) (`MuseScoreOracle.py, OracleProbeXml.py, __init__.py`)
- **Graphify Community Membership**: `Community 45`, `Community 46`, `Community 178`
- **Live AST Footprint**: `25` Graphify symbol nodes, `358` incident edges, **`0` circular imports**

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
    OW_engine_calibration_OracleProbeXml_py["OracleProbeXml.py"]
    OW_engine_calibration___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (17)"]
    DN_engine_Config_py["Config.py (15)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (11)"]
    DN_engine_calibration_OracleTemplates_py["OracleTemplates.py (10)"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (5)"]
    DN_engine_spectral_CQTNMF_py["CQTNMF.py (5)"]
  end
  UP_engine_export_MusicXMLWriter_py --> OW_engine_calibration_MuseScoreOracle_py
  OW_engine_calibration___init___py --> OW_engine_calibration_MuseScoreOracle_py
  UP_engine_dna_Benchmark_py --> OW_engine_calibration_MuseScoreOracle_py
  UP_engine_dna_CorpusBuilder_py --> OW_engine_calibration_MuseScoreOracle_py
  UP_engine_Pipeline_py --> OW_engine_calibration_MuseScoreOracle_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_calibration_MuseScoreOracle_py
  UP_engine_PipelineFrontend_py --> OW_engine_calibration_MuseScoreOracle_py
  OW_engine_calibration_MuseScoreOracle_py --> DN_engine_Config_py
  OW_engine_calibration_MuseScoreOracle_py --> DN_engine_Schema_py
  OW_engine_calibration_MuseScoreOracle_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_calibration_MuseScoreOracle_py --> DN_engine_calibration_OracleTemplates_py
  OW_engine_calibration_MuseScoreOracle_py --> DN_engine_spectral_CQTNMF_py
  OW_engine_calibration_MuseScoreOracle_py --> DN_engine_ingress_CodecProfile_py
  OW_engine_calibration_MuseScoreOracle_py --> OW_engine_calibration_OracleProbeXml_py
  OW_engine_calibration_OracleProbeXml_py --> DN_engine_Schema_py
  OW_engine_calibration_OracleProbeXml_py --> DN_engine_calibration_OracleTemplates_py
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
| `engine/Schema.py` | `17` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `15` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/DeTailStore.py` | `11` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/OracleTemplates.py` | `10` | [10-Oracle-Templates-And-Shifted-CQT](10-Oracle-Templates-And-Shifted-CQT.md) |
| `engine/ingress/CodecProfile.py` | `5` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/spectral/CQTNMF.py` | `5` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/calibration/DeTailBasis.py` | `2` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/VoiceAllocator.py` | `2` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_musescore_oracle_unit.py` | `13` |
| `tests/test_dna_part_d.py` | `6` |
| `tests/test_dna_part_e_benchmark.py` | `6` |
| `tests/test_real_world_blind_benchmarks.py` | `6` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `5` |
| `tests/test_dna_part_a.py` | `4` |
| `tests/test_dna_part_c.py` | `4` |
| `tests/test_export_roundtrip.py` | `4` |
| `tests/test_wp3_dual_clock_bus.py` | `4` |
| `tests/test_dna_part_b.py` | `3` |
| `tests/test_full_e2e_live_cli.py` | `3` |
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `3` |
| `tests/test_sprint2_musesounds_gain_curve.py` | `3` |
| `tests/test_sprint3_pedal_deinflation.py` | `3` |
| `tests/test_sprint4_leadin_and_fermata.py` | `3` |
| `tests/test_t1_octave_urtext_and_audio_flow.py` | `3` |
| `tests/test_w4d2_05_dynamics_mscx_and_ms4.py` | `3` |
| `tests/test_wp1_stateless_dual_sphere.py` | `3` |
| `tests/conftest.py` | `2` |
| `tests/test_sprint10_dna_byok_closedloop_rms.py` | `1` |
| `tests/test_sprint7_hand_articulation_populis_key.py` | `1` |
| `tests/test_sprint8_tuning_detail_codec.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/MuseScoreOracle.py` | `engine.calibration.MuseScoreOracle` | `478` | `11` | `C178` | `293` | `3` | `0` | `4` / `10` |
| `engine/calibration/OracleProbeXml.py` | `engine.calibration.OracleProbeXml` | `200` | `10` | `C178` | `56` | `4` | `0` | `1` / `7` |
| `engine/calibration/__init__.py` | `engine.calibration` | `19` | `0` | `C178` | `9` | `0` | `0` | `0` / `0` |

### `engine/calibration/MuseScoreOracle.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_SINGLE_LOSSY_CODECS` | `L41` | `frozenset({'youtube_opus128', 'youtube_aac128', 'tiktok_aac96', 'repost_mp3_128'})` |
| `_MS4_BATCH_CHUNK_MAX` | `L116` | `12` |
| `_MS4_LOCK_POLL_SEC` | `L117` | `0.05` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_shiftSingleTemplate` | internal | `L46` | `1` | `(p, refPitch, entry, binsPerOctave) -> tuple[DeTailRecord, np.ndarray, np.ndarray]` | - |
| `_blendMidpointTemplates` | internal | `L64` | `4` | `(p, loPitch, hiPitch, loEntry, hiEntry, binsPerOctave) -> tuple[DeTailRecord, np.ndarray, np...` | - |
| `_expandSemitoneTemplates` | internal | `L93` | `8` | `(measured, probePitches, targetPitches, binsPerOctave) -> list[tuple[DeTailRecord, np.ndarra...` | - |
| `_musescoreProcessLock` | internal | `L121` | `9` | `(timeoutSec) -> Iterator[None]` | Serialize `MuseScore4.exe` launches across OS processes to prevent Windows Qt single-instance IPC contention. |
| `_partitionMusescoreBatch` | internal | `L166` | `10` | `(resolvedPairs, maxChunkSize) -> list[list[tuple[Path, Path, Path]]]` | Split batch jobs so `.png` never mixes with non-`.png`, no input repeats per chunk, and chunk size <= maxChunkSize. |
| `_renderProbeJobs` | internal | `L191` | `3` | `(jobList, maxPitches, mscore, timeoutSec) -> None` | - |
| `_measureAndStoreTuning` | internal | `L204` | `9` | `(jobList, ccfg, ffmpegPath, store, presetName, dynamics) -> float` | - |
| `_runSingleMusescoreChunk` | internal | `L235` | `8` | `(mscore, chunk, batchJson, tSec) -> None` | - |
| `runMusescoreBatch` | **public** | `L258` | `8` | `(jobs, musescorePath, timeoutSec) -> list[Path]` | Execute multiple MuseScore 4 conversions/renders in a single `-j batch.json` invocation. |
| `convertMusicxmlToMscz` | **public** | `L293` | `8` | `(musicxmlPath, msczPath, musescorePath, timeoutSec) -> Path` | Convert MusicXML 4.0 cleanly to native MuseScore 4 `.mscz`. |
| `calibratePreset` | **public** | `L328` | `2` | `(preset, store, cqtCfg, calCfg, musescorePath, ffmpegPath, pitchesByInstrument) -> int` | Calibrate every instrument in `preset` via the unified tuning/OOM-guarded calibration pipeline. |
| `_prepareMultiDynamicJobs` | internal | `L353` | `6` | `(preset, dynamics, step, baseKcfg, pitchesByInstrument, tmp) -> tuple[list[tuple[Path, Path]...` | - |
| `_saveCalibratedCodecWeights` | internal | `L384` | `11` | `(store, presetName, codecProfiles, socialEntries, ccfg) -> None` | - |
| `calibratePresetMultiDynamic` | **public** | `L416` | `10` | `(preset, store, dynamics, codecProfiles, cqtCfg, calCfg, musescorePath, ffmpegPath, pitchesB...` | Calibrate every instrument in `preset` across dynamic layers onto canonical A4=440 CQT grid. |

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

### `engine/calibration/__init__.py`

**Package Re-Exports**:

- From `engine.calibration.DeTailBasis`: `MultiDynamicBasis`
- From `engine.calibration.MuseScoreOracle`: `buildCalibrationProbeMusicxml`, `calibratePreset`, `calibratePresetMultiDynamic`, `convertMusicxmlToMscz`, `runMusescoreBatch`
- From `engine.calibration.VoiceAllocator`: `assignDuplicateTailVoices`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [08. Social Lossy Codec Profiles](08-Social-Lossy-Codec-Profiles.md) | Next: [10. Oracle Templates & Shifted CQT](10-Oracle-Templates-And-Shifted-CQT.md)
