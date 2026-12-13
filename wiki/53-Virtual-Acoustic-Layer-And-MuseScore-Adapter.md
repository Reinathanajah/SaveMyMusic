# 53. Virtual Acoustic Layer & MuseScore Mixer Adapter

> Post-notation acoustic staging (`AcousticLayer.py`) and optional `.mscz` mixer/FX patching (`MuseScoreAdapter.py`).

## Separation of Notation Truth vs Acoustic Staging

Symbolic MusicXML notation should remain a clean, urtext-grade score that musicians can read and edit. Acoustic hall reverberation, treble air damping, and stereo staging belong in a **separate post-notation layer**:

- **`engine/export/AcousticLayer.py`**: Resolves target acoustic mix parameters (`VirtualAcousticMixTarget`: `reverbAuxSend`, `trebleShelfDb`, `stereoWidth`) from either the `berlin_philharmonie` concert baseline or `live_matched` hall acoustics (`HallAcousticProfile` + `SphereProfile`), plus optional external VST3 plugin hook configuration.
- **`engine/export/MuseScoreAdapter.py`**: Gated strictly behind `ExportConfig.applyMusescoreMixerAdapter` (default `False` during dry-baseline verification so dry WAV acoustic envelopes stay pure and uncolored). When enabled, safely injects mixer gain/reverb staging parameters into the `.mscz` archive without altering a single symbolic pitch or rhythm.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/export/AcousticLayer.py` | `engine.export.AcousticLayer` | 204 | 13 | 2 | 3 |
| `engine/export/MuseScoreAdapter.py` | `engine.export.MuseScoreAdapter` | 322 | 15 | 1 | 5 |

### `engine/export/AcousticLayer.py`
**Constants:** `BERLIN_PHILHARMONIE_BASELINE`

#### Classes & Data Contracts

- **`ExternalVST3Spec`**: Declarative hook for attaching a separate-layer external VST3 audio plugin
  - Fields: `pluginId`, `vendor`, `vst3Path`, `category`, `targetBus`
- **`AcousticLayerReport`**
  - Fields: `layerMode`, `adapterReport`, `externalVst3Attached`, `externalVst3Id`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `applyAcousticLayerToMscz` | `(msczPath, graph, preset, hallProfile, stageBaseline, externalVst3)` -> `AcousticLayerReport` | 4 | Layer 2 (Separate Post-Notation Acoustic & Stage Layer): |

### `engine/export/MuseScoreAdapter.py`
#### Classes & Data Contracts

- **`MuseScoreAdapterReport`**
  - Fields: `msczPath`, `partsConfigured`, `activeSoundProfile`, `reverbAuxSend`, `reverbAuxReturnDb`, `masterVolumeDb`, `lowShelfDb`, `midGainDb`, `trebleShelfDb`, `musefxEqAttached`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `apply3bandEqTiltPcm` | `(audio, sampleRate, lowShelfDb, midGainDb, trebleShelfDb)` -> `np.ndarray` | 6 | Zero-phase 3-band Linkwitz-style acoustic EQ filter (Low < 250 Hz, Mid 250..2000 Hz, |
| `adaptMsczVirtualAcoustics` | `(msczPath, graph, preset, hallProfile, mixTarget, soundProfile)` -> `MuseScoreAdapterReport` | 15 | Native MuseScore 4.7.8 Virtual Acoustic & Mixer Adapter: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [52. Residual Heatmap Diagnostics](52-Residual-Heatmap-Diagnostics.md) | Next: [54. Naming Conventions & AST Complexity Gate](54-Codebase-Conventions-And-AST-Complexity-Gate.md)
