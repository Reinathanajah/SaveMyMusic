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

`AcousticLayer.py` and `MuseScoreAdapter.py` decouple **engraved visual dynamics** (clean sheet music) from **MuseSounds Core playback calibration** by emitting hidden playback velocity/dynamics offsets `v_play = f_MS4(v_eng, inst)` and converting `score.musicxml` to native `.mscz`:

$$
v_{\text{play}} = \text{clip}\!\Big(\text{round}\big(g_{\text{MS4}}(\texttt{instrumentId},\, v_{\text{eng}})\big),\; 1,\; 127\Big)
$$

- **WP-S0 Live MuseScore 4.7.8 Empirical Invariants (`S03`)**:
  1. **`audiosettings.json` Track Key**: `ProjectAudioSettings::read` binds `tracks[].instrumentId` strictly to the **`.mscx` `<Instrument id="...">` XML attribute** (`"violin"`, `"violoncello"`), NOT the `<instrumentId>` child element text (`"strings.violin"`, proven `100.000%` bit-identical no-op).
  2. **Direct `.flac` Export & 5-Bus vs 25-Stem Envelope**: `MuseScore4.exe -j` natively supports direct `.musicxml -> .flac` (`FLAC PCM_16`, `0`-sample delta vs WAV, `5.26×` smaller disk). On a 25-stave orchestra (`8` bars), isolated `-j` batches measured `737.73 MB` peak RSS / `39.10 s` / `37.98 MB` WAV (5-Bus) vs `447.04 MB` peak RSS / `76.67 s` / `189.91 MB` WAV (25-Stem).
  3. **`P1` Rest-Cloned Tempo-Carrier Sync**: Prepending a silenced rest-cloned `P1` carrier to sliced buses enforces **`0`-sample (`0.000 ms`) lock** across rubato, fermata, and tacet bars (`corr = 0.9830`, `xcorrLag = 0`), eliminating the `-106,722`-sample (`-2.420 s`) drift observed without a carrier.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 7: MusicXML & MS4 Export**
- **Owned Tree Nodes**: `2` module(s) (`AcousticLayer.py, MuseScoreAdapter.py`)
- **Graphify Community Membership**: `Community 46`, `Community 86`, `Community 102`
- **Live AST Footprint**: `13` Graphify symbol nodes, `130` incident edges, **`0` circular imports**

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
    DN_engine_Schema_py["Schema.py (14)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (8)"]
    DN_engine_synthesis_SphereManifold_py["SphereManifold.py (7)"]
  end
  UP_engine_export_MusicXMLWriter_py --> OW_engine_export_AcousticLayer_py
  UP_engine_export___init___py --> OW_engine_export_AcousticLayer_py
  OW_engine_export_AcousticLayer_py --> DN_engine_Schema_py
  OW_engine_export_AcousticLayer_py --> DN_engine_ingress_HallReverb_py
  OW_engine_export_AcousticLayer_py --> DN_engine_synthesis_SphereManifold_py
  OW_engine_export_AcousticLayer_py --> OW_engine_export_MuseScoreAdapter_py
  OW_engine_export_MuseScoreAdapter_py --> DN_engine_Schema_py
  OW_engine_export_MuseScoreAdapter_py --> DN_engine_synthesis_SphereManifold_py
  OW_engine_export_MuseScoreAdapter_py --> DN_engine_ingress_HallReverb_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/export/MusicXMLWriter.py` | `4` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/__init__.py` | `4` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `14` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ingress/HallReverb.py` | `8` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/synthesis/SphereManifold.py` | `7` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_transition_step3_sphere_and_musescore_adapter.py` | `4` |
| `tests/test_transition_step5_dual_winter_wind_full.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/export/AcousticLayer.py` | `engine.export.AcousticLayer` | `204` | `11` | `C46` | `61` | `1` | `2` | `1` / `2` |
| `engine/export/MuseScoreAdapter.py` | `engine.export.MuseScoreAdapter` | `326` | `13` | `C46` | `69` | `2` | `1` | `2` / `3` |

### `engine/export/AcousticLayer.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `BERLIN_PHILHARMONIE_BASELINE` | `L24` | `VirtualAcousticMixTarget(hallRt60Sec=1.95, wetDryRatio=0.34, hfDampingRatio=0.72, reverbAuxSend=0.46, reverbAuxReturnDb=0.4, masterVolumeDb=0.0, lowShelfDb=0.0, midGainDb=0.0, trebleShelfDb=0.0, liveSpectralCentroidHz...` |

#### Classes & Complete Data Contracts

##### `ExternalVST3Spec` (`L42`) — Declarative hook for attaching a separate-layer external VST3 audio plugin (installed under `C:\Program Files\Common Files\VST3\`) into MuseScore 4.7.8's

| Field | Type | Default |
|---|---|---|
| `pluginId` | `str` | `-` |
| `vendor` | `str` | `-` |
| `vst3Path` | `Path` | `-` |
| `category` | `str` | `'Fx\|Reverb'` |
| `targetBus` | `Literal['aux0', 'master']` | `'aux0'` |

##### `AcousticLayerReport` (`L57`)

| Field | Type | Default |
|---|---|---|
| `layerMode` | `Literal['berlin_philharmonie', 'live_matched']` | `-` |
| `adapterReport` | `MuseScoreAdapterReport` | `-` |
| `externalVst3Attached` | `bool` | `False` |
| `externalVst3Id` | `str \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_blendBerlinPhilharmonieTarget` | internal | `L64` | `7` | `(graph, hallProfile, mode) -> VirtualAcousticMixTarget` | Build the Layer-2 acoustic mix target while MINIMIZING internal MuseScore mixer edits: |
| `_attachExternalVst3Plugin` | internal | `L114` | `11` | `(msczPath, spec) -> bool` | Optional separate-layer VST3 hook: inserts an installed `.vst3` plugin into MuseScore 4.7.8's `audiosettings.json` (`aux[0].out.fxChain`... |
| `applyAcousticLayerToMscz` | **public** | `L167` | `4` | `(msczPath, graph, preset, hallProfile, stageBaseline, externalVst3) -> AcousticLayerReport` | Layer 2 (Separate Post-Notation Acoustic & Stage Layer): |

### `engine/export/MuseScoreAdapter.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L18` | `logging.getLogger(__name__)` |
| `_CONCERT_STAGE_BALANCE` | `L22` | `{'piano_rh': 0.0, 'piano_lh': 0.0, 'piano': 0.0, 'violin_1': -0.45, 'violin': -0.42, 'violin_2': -0.22, 'viola': 0.12, 'cello': 0.36, 'contrabass': 0.48, 'flute': -0.14, 'piccolo': -0.18, 'oboe': 0.08, 'english_horn':...` |

#### Classes & Complete Data Contracts

##### `MuseScoreAdapterReport` (`L52`)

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
| `_extractPartsFromMscx` | internal | `L65` | `9` | `(mscxXml) -> list[tuple[str, str, str]]` | Parse native MuseScore 4 `.mscx` XML to recover exact `(part_id, instrumentId, track_name)` pairs required by MuseScore 4.7.8's `ProjectA... |
| `_extractMixTarget` | internal | `L89` | `6` | `(graph, hallProfile, mixTarget) -> VirtualAcousticMixTarget` | - |
| `_matchTrackGainAndPan` | internal | `L124` | `13` | `(trackName, instId, graph, preset) -> tuple[float, float]` | Compute calibrated track `volumeDb` and stereo stage `balance` for one `.mscx` Part. |
| `apply3bandEqTiltPcm` | **public** | `L156` | `6` | `(audio, sampleRate, lowShelfDb, midGainDb, trebleShelfDb) -> np.ndarray` | Zero-phase 3-band Linkwitz-style acoustic EQ filter (Low < 250 Hz, Mid 250..2000 Hz, Treble > 2000 Hz) used by the continuous Gauss-Newto... |
| `adaptMsczVirtualAcoustics` | **public** | `L195` | `13` | `(msczPath, graph, preset, hallProfile, mixTarget, soundProfile) -> MuseScoreAdapterReport` | Native MuseScore 4.7.8 Virtual Acoustic & Mixer Adapter: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [52. Residual Heatmap Diagnostics](52-Residual-Heatmap-Diagnostics.md) | Next: [54. Naming Conventions & AST Complexity Gate](54-Codebase-Conventions-And-AST-Complexity-Gate.md)
