# 53. Virtual Acoustic Layer & MuseScore Mixer Adapter

> Post-notation acoustic staging (`AcousticLayer.py`) and optional `.mscz` mixer/FX patching (`MuseScoreAdapter.py`).

## Separation of Notation Truth vs Acoustic Staging

Symbolic MusicXML notation should remain a clean, urtext-grade score that musicians can read and edit. Acoustic hall reverberation, treble air damping, and stereo staging belong in a **separate post-notation layer**:

- **`engine/export/AcousticLayer.py`**: Resolves target acoustic mix parameters (`VirtualAcousticMixTarget`: `reverbAuxSend`, `trebleShelfDb`, `stereoWidth`) from either the `berlin_philharmonie` concert baseline or `live_matched` hall acoustics (`HallAcousticProfile` + `SphereProfile`), plus optional external VST3 plugin hook configuration.
- **`engine/export/MuseScoreAdapter.py`**: Gated strictly behind `ExportConfig.applyMusescoreMixerAdapter` (default `False` during dry-baseline verification so dry WAV acoustic envelopes stay pure and uncolored). When enabled, safely injects mixer gain/reverb staging parameters into the `.mscz` archive without altering a single symbolic pitch or rhythm.
  - **WP-S0 Live MuseScore 4.7.8 Empirical Invariants (`S03`)**:
    1. **`audiosettings.json` Track Key**: `ProjectAudioSettings::read` binds `tracks[].instrumentId` strictly to the **`.mscx` `<Instrument id="...">` XML attribute** (`"violin"`, `"violoncello"`, `"piano"`), NOT the `<instrumentId>` child element text (`"strings.violin"`). Live `-j` A/B rendering proved `<instrumentId>` text is a **100% bit-identical no-op**, whereas `<Instrument id>` attribute immediately applies `volumeDb` and `balance` (scheduled for surgical fix in `WP-S1`).
    2. **Direct `.flac` Export & 5-Bus vs 25-Stem Envelope**: `MuseScore4.exe -j` natively supports direct `.musicxml -> .flac` export (`FLAC PCM_16`, `44.1 kHz`, `2 ch`, **`0`-sample length delta** vs WAV, **`5.26×` smaller disk**). On a 25-stave orchestra (`8` bars), isolated `-j` batches measured **`737.73 MB` peak RSS / `39.10 s` / `37.98 MB` WAV** for **5-Bus** vs **`447.04 MB` peak RSS / `76.67 s` (`1.96×` slower) / `189.91 MB` WAV (`5.0×` disk)** for **25-Stem**.
    3. **`P1` Rest-Cloned Tempo-Carrier Lock**: Prepending a silenced rest-cloned `P1` carrier to sliced buses preserves **`0`-sample (`0.000 ms`) parity** across rubato (`90 -> 126 -> 72 -> 110 BPM`), fermata, and tacet bars (`xcorrLag = 0`, `corr = 0.9830`), preventing the **`-106,722`-sample (`-2.420 s`) drift** measured on naive slicing.

## Mathematical Formulations & Virtual Acoustic Playback Layer

`AcousticLayer.py` and `MuseScoreAdapter.py` decouple **engraved visual dynamics** (clean sheet music) from **MuseSounds Core playback calibration** via 3-band EQ tilt PCM processing and native `.mscz` conversion:

$$
v_{\text{play}} = \operatorname{clip}\!\Big(\operatorname{round}\big(g_{\text{MS4}}(\texttt{instrumentId},\, v_{\text{eng}})\big),\; 1,\; 127\Big)
$$

- **WP-S0 Live MuseScore 4.7.8 Empirical Invariants (`S03`)**:
  1. **`audiosettings.json` Track Key**: `ProjectAudioSettings::read` binds `tracks[].instrumentId` strictly to the **`.mscx` `<Instrument id="...">` XML attribute** (`"violin"`, `"violoncello"`), NOT the `<instrumentId>` child element text (`"strings.violin"`, proven `100.000%` no-op).
  2. **Direct `.flac` Export & 5-Bus vs 25-Stem Envelope**: `MuseScore4.exe -j` natively supports direct `.musicxml -> .flac` (`FLAC PCM_16`, `0`-sample delta vs WAV, `5.26x` smaller disk). On a 25-stave orchestra (`8` bars): `737.73 MB` peak RSS / `39.10 s` (5-Bus) vs `447.04 MB` peak RSS / `76.67 s` (25-Stem).
  3. **`P1` Rest-Cloned Tempo-Carrier Sync**: Prepending a silenced rest-cloned `P1` carrier enforces **`0`-sample (`0.000 ms`) lock** across rubato, fermata, and tacet bars (`corr = 0.9830`, `xcorrLag = 0`), eliminating `-106,722`-sample (`-2.420 s`) drift.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 7: MusicXML & MS4 Export**
- **Owned Tree Nodes**: `2` module(s) (`AcousticLayer.py, MuseScoreAdapter.py`)
- **Graphify Community Membership**: `Community 98`, `Community 101`, `Community 106`
- **Live AST Footprint**: `38` Graphify symbol nodes, `347` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_export_MusicXMLWriter_py["MusicXMLWriter.py (4)"]
    UP_engine_export___init___py["__init__.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_export_AcousticLayer_py["AcousticLayer.py"]
    OW_engine_export_MuseScoreAdapter_py["MuseScoreAdapter.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (20)"]
    DN_engine_synthesis_SphereManifold_py["SphereManifold.py (13)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (11)"]
    DN_engine_spectral_GaussNewtonSolver_py["GaussNewtonSolver.py (3)"]
    DN_engine_SchemaBase_py["SchemaBase.py (2)"]
  end
  UP_engine_export_MusicXMLWriter_py --> OW_engine_export_AcousticLayer_py
  UP_engine_export___init___py --> OW_engine_export_AcousticLayer_py
  OW_engine_export_AcousticLayer_py --> DN_engine_Schema_py
  OW_engine_export_AcousticLayer_py --> DN_engine_ingress_HallReverb_py
  OW_engine_export_AcousticLayer_py --> DN_engine_synthesis_SphereManifold_py
  OW_engine_export_AcousticLayer_py --> DN_engine_SchemaBase_py
  OW_engine_export_AcousticLayer_py --> OW_engine_export_MuseScoreAdapter_py
  OW_engine_export_MuseScoreAdapter_py --> DN_engine_Schema_py
  OW_engine_export_MuseScoreAdapter_py --> DN_engine_synthesis_SphereManifold_py
  OW_engine_export_MuseScoreAdapter_py --> DN_engine_ingress_HallReverb_py
  OW_engine_export_MuseScoreAdapter_py --> DN_engine_spectral_GaussNewtonSolver_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/export/MusicXMLWriter.py` | `4` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/__init__.py` | `4` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `20` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/synthesis/SphereManifold.py` | `13` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |
| `engine/ingress/HallReverb.py` | `11` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/spectral/GaussNewtonSolver.py` | `3` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |
| `engine/SchemaBase.py` | `2` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_acoustic_layer_unit.py` | `20` |
| `tests/test_musescore_adapter_unit.py` | `12` |
| `tests/test_w4d2_05_dynamics_mscx_and_ms4.py` | `7` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/export/AcousticLayer.py` | `engine.export.AcousticLayer` | `330` | `13` | `C101` | `140` | `5` | `2` | `1` / `10` |
| `engine/export/MuseScoreAdapter.py` | `engine.export.MuseScoreAdapter` | `531` | `15` | `C106` | `207` | `5` | `1` | `4` / `17` |

### `engine/export/AcousticLayer.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DETERMINISTIC_ZIP_DATE` | `L22` | `(2020, 1, 1, 0, 0, 0)` |
| `_VALID_STAGE_BASELINES` | `L23` | `frozenset({'berlin_philharmonie', 'live_matched'})` |
| `_EQ_BLEND_CLAMP_DB` | `L24` | `3.0` |
| `_EQ_LIVE_WEIGHT` | `L25` | `0.35` |
| `BERLIN_PHILHARMONIE_BASELINE` | `L30` | `VirtualAcousticMixTarget(hallRt60Sec=1.95, wetDryRatio=0.34, hfDampingRatio=0.72, reverbAuxSend=0.46, reverbAuxReturnDb=0.4, masterVolumeDb=0.0, lowShelfDb=0.0, midGainDb=0.0, trebleShelfDb=0.0, liveSpectralCentroidHz...` |

#### Classes & Complete Data Contracts

##### `ExternalVST3Spec(FrozenCamelModel)` (`L47`) — Declarative immutable spec for attaching an installed `.vst3` plugin into MuseScore 4 `audiosettings.json`.

| Field | Type | Default |
|---|---|---|
| `pluginId` | `NonEmptyStr` | `-` |
| `vendor` | `NonEmptyStr` | `-` |
| `vst3Path` | `Path` | `-` |
| `category` | `NonEmptyStr` | `'Fx\|Reverb'` |
| `targetBus` | `Literal['aux0', 'master']` | `'aux0'` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateVst3Suffix` | internal | `L58` | `2` | `(val) -> Path` | - |

##### `AcousticLayerReport(FrozenCamelModel)` (`L64`)

| Field | Type | Default |
|---|---|---|
| `layerMode` | `Literal['berlin_philharmonie', 'live_matched']` | `-` |
| `adapterReport` | `MuseScoreAdapterReport` | `-` |
| `externalVst3Attached` | `bool` | `False` |
| `externalVst3Id` | `str \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_rejectNonFiniteJson` | internal | `L73` | `1` | `(token) -> Any` | - |
| `_resolveHallProfile` | internal | `L77` | `5` | `(graph, hallProfile) -> HallAcousticProfile \| None` | - |
| `_hallProfileToMixTarget` | internal | `L93` | `3` | `(hall) -> VirtualAcousticMixTarget` | - |
| `_extractLiveMix` | internal | `L112` | `6` | `(graph, hallProfile) -> tuple[VirtualAcousticMixTarget \| None, bool]` | Return `(liveMix, alreadyPreBlendedBySphere)`. |
| `_blendBerlinPhilharmonieTarget` | internal | `L129` | `6` | `(graph, hallProfile, mode) -> VirtualAcousticMixTarget` | Build the Layer-2 acoustic mix target while keeping internal mixer coloration bounded: |
| `_resolveTargetFxChain` | internal | `L179` | `8` | `(audioCfg, targetBus) -> dict[str, Any] \| None` | - |
| `_copyDeterministicZipInfo` | internal | `L196` | `1` | `(info) -> zipfile.ZipInfo` | - |
| `_atomicWriteZip` | internal | `L207` | `4` | `(dst, entries) -> None` | - |
| `_insertVst3IntoFxChain` | internal | `L222` | `12` | `(fxChain, spec) -> bool` | Insert VST3 spec into `fxChain` without overwriting existing slots; returns False if already attached. |
| `_attachExternalVst3Plugin` | internal | `L253` | `13` | `(msczPath, spec) -> bool` | Atomically attach an installed `.vst3` plugin into MuseScore 4 `audiosettings.json` (`aux[0].out.fxChain` or `master.fxChain`). Idempoten... |
| `applyAcousticLayerToMscz` | **public** | `L287` | `6` | `(msczPath, graph, preset, hallProfile, stageBaseline, externalVst3, soundProfile) -> Acousti...` | Layer 2 (Separate Post-Notation Acoustic & Stage Layer): |

### `engine/export/MuseScoreAdapter.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L24` | `logging.getLogger(__name__)` |
| `_DETERMINISTIC_ZIP_DATE` | `L25` | `(2020, 1, 1, 0, 0, 0)` |
| `_ROMAN_SUFFIX_MAP` | `L26` | `{'i': '1', 'ii': '2', 'iii': '3', 'iv': '4', 'v': '5', 'vi': '6'}` |
| `_CONCERT_STAGE_BALANCE` | `L29` | `{'piano_rh': 0.0, 'piano_lh': 0.0, 'piano': 0.0, 'violin_solo': -0.35, 'violin_1': -0.45, 'violin': -0.42, 'violin_2': -0.22, 'viola': 0.12, 'cello': 0.36, 'cello_1': 0.32, 'cello_2': 0.4, 'contrabass': 0.48, 'flute':...` |
| `_MUSEFX_PROEQ_PATHS` | `L407` | `(Path('C:\\Program Files\\Common Files\\VST3\\MuseFX\\ProEQ.vst3'), Path('/Library/Audio/Plug-Ins/VST3/MuseFX/ProEQ.vst3'))` |

#### Classes & Complete Data Contracts

##### `MuseScoreAdapterReport` (`L78`)

| Field | Type | Default |
|---|---|---|
| `msczPath` | `Path` | `-` |
| `partsConfigured` | `int` | `-` |
| `activeSoundProfile` | `str` | `-` |
| `reverbAuxSend` | `float` | `-` |
| `reverbAuxReturnDb` | `float` | `-` |
| `masterVolumeDb` | `float` | `-` |
| `lowShelfDb` | `float` | `-` |
| `midGainDb` | `float` | `-` |
| `trebleShelfDb` | `float` | `-` |
| `musefxEqAttached` | `bool` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_rejectNonFiniteJson` | internal | `L91` | `1` | `(token) -> Any` | - |
| `_requireFiniteFloat` | internal | `L95` | `3` | `(name, val) -> float` | - |
| `_hallValuesToMixTarget` | internal | `L104` | `1` | `(rt60, wet, hf) -> VirtualAcousticMixTarget` | - |
| `_selectRootMscxBytes` | internal | `L119` | `7` | `(entries, dst) -> bytes` | Pick the archive-root `.mscx` score (strictly preferring root over `Excerpts/*.mscx`). |
| `_extractPartsFromMscx` | internal | `L138` | `11` | `(mscxXml, msczPath) -> list[tuple[str, str, str]]` | Parse native MuseScore 4 `.mscx` XML to recover exact `(partId, instrumentId, trackName)` pairs. |
| `_extractMixTarget` | internal | `L160` | `9` | `(graph, hallProfile, mixTarget) -> VirtualAcousticMixTarget` | - |
| `_normalizeDeskToken` | internal | `L182` | `5` | `(text) -> str` | - |
| `_resolveStagePan` | internal | `L189` | `3` | `(matchedId) -> float` | - |
| `_matchByNameOrToken` | internal | `L199` | `6` | `(trackName, preset) -> str \| None` | - |
| `_matchPresetInstrumentId` | internal | `L213` | `11` | `(trackName, instId, preset) -> str \| None` | - |
| `_matchTrackGainAndPan` | internal | `L228` | `10` | `(trackName, instId, graph, preset) -> tuple[float, float]` | Compute calibrated track `volumeDb` and stereo stage `balance` for one `.mscx` Part. |
| `apply3bandEqTiltPcm` | **public** | `L254` | `15` | `(audio, sampleRate, lowShelfDb, midGainDb, trebleShelfDb) -> np.ndarray` | Zero-phase 3-band acoustic EQ matching `GaussNewtonSolver._cqt3bandEqCurve` (Low < 250 Hz, Mid 250..2000 Hz, Treble > 2000 Hz) across mon... |
| `_copyDeterministicZipInfo` | internal | `L300` | `1` | `(info) -> zipfile.ZipInfo` | - |
| `_buildAuxList` | internal | `L311` | `8` | `(existingAudioCfg, mix) -> list[dict[str, Any]]` | - |
| `_buildMergedTrackEntry` | internal | `L341` | `12` | `(pid, instId, tname, existingTrack, auxCount, mix, graph, preset, isGrandPiano) -> dict[str,...` | - |
| `_atomicWriteAdaptedZip` | internal | `L380` | `6` | `(dst, entries, newAudioBytes) -> None` | - |
| `hasInstalledMuseFxEq` | **public** | `L413` | `2` | `() -> bool` | Return True when the native MuseFX ProEQ VST3 plugin binary is installed locally. |
| `buildMuseFxProEqChainEntry` | **public** | `L418` | `1` | `(lowShelfDb, midGainDb, trebleShelfDb, chainOrder) -> dict[str, Any]` | Build MuseScore 4 `audiosettings.json` `fxChain` entry for MuseFX `ProEQ` (`vst_plugin`, JUCE `VC2!` state). |
| `_loadExistingAudioCfg` | internal | `L453` | `5` | `(entries, dst) -> dict[str, Any]` | - |
| `_buildMasterAudioObj` | internal | `L464` | `8` | `(existingAudioCfg, mix, attachMuseFxEq) -> tuple[dict[str, Any], bool]` | - |
| `adaptMsczVirtualAcoustics` | **public** | `L484` | `9` | `(msczPath, graph, preset, hallProfile, mixTarget, soundProfile, attachMuseFxEq) -> MuseScore...` | Surgically update `audiosettings.json` inside `.mscz`, preserving MuseSounds patches & deterministic ZIP. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [52. Residual Heatmap Diagnostics](52-Residual-Heatmap-Diagnostics.md) | Next: [54. Naming Conventions & AST Complexity Gate](54-Codebase-Conventions-And-AST-Complexity-Gate.md)
