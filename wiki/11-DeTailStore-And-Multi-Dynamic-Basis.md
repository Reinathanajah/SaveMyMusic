# 11. DeTailStore SQLite & Multi-Dynamic Basis

> Persistent SQLite timbre/residual/codec database and continuous `[1..127]` velocity template interpolation.

## SQLite Storage Schema (`data/calibration.sqlite`)

`engine/calibration/DeTailStore.py` manages five relational tables under WAL journal mode:

```mermaid
erDiagram
  calibration_templates {
    TEXT preset_name PK
    TEXT instrument_id PK
    INTEGER midi_pitch PK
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

$$W(p, v) = \frac{\sum_{d} \alpha_d(v) W_d(p)}{\left\|\sum_{d} \alpha_d(v) W_d(p)\right\|_2}$$

Gracefully falls back to `pp/mf/ff` or single-layer `mf` when calibrating lightweight chamber presets.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/calibration/DeTailStore.py` | `engine.calibration.DeTailStore` | 532 | 14 | 2 | 1 |

### `engine/calibration/DeTailStore.py`
#### Classes & Data Contracts

- **`MultiDynamicBasis`**: F06/F07 3-Dynamic MuseSounds Core Basis (`p`, `mf`, `f`, with clean fallback to `pp/mf/ff`
  - Fields: `presetName`, `codecProfile`, `synTuningBins`, `layers`, `keyMaps`, `pitchMaps`, `dynAnchors`
  - Methods: `primaryLayer()`, `velocityWeights(velocity)`, `interpolateNoteTemplate(instrumentId, midiPitch, velocity)`
- **`DeTailStore`**: SQLite storage for MuseScore 4 timbre/de-tail spectral templates and slice residuals.
  - Methods: `upsertTemplate(presetName, record, sustainCqt, tailCqt)`, `upsertMany(presetName, items)`, `countTemplates(presetName, dynamic)`, `listInstruments(presetName, dynamic)`, `loadBasisMatrix(presetName, instrumentIds, dynamic)`, `saveResidualBar(runId, measureNumber, startSec, endSec, cqtResidual)`, `saveCodecWeights(presetName, codecProfile, weights, channels)`, `loadCodecWeights(presetName, codecProfile)`, `saveMeta(presetName, metaKey, metaValue)`, `loadMeta(presetName, metaKey, default)`

---**Navigation:** [Wiki Home](Home.md) | Prev: [10. Oracle Templates & Shifted CQT](10-Oracle-Templates-And-Shifted-CQT.md) | Next: [12. Voice Allocator & Counterpoint](12-Voice-Allocator-And-Counterpoint-Splitting.md)
