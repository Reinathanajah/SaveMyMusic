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
2. **`calibrateMultiDynamicPreset`**: Full 3-dynamic (`p`, `mf`, `f`) MuseSounds Core calibration storing both lossless (`p`, `mf`, `f`) and lossy (`p@social_lossy_mix`, `mf@social_lossy_mix`, `f@social_lossy_mix`) layers plus the oracle's own measured `syn_tuning_bins` metadata.
3. **`runMusescoreBatch`**: Generic fault-tolerant batch runner shared by Calibration, RopeTree dirty-slice evaluation, Dual-Clock Bus outer verification, and MusicXML-to-`.mscz` export.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/calibration/MuseScoreOracle.py` | `engine.calibration.MuseScoreOracle` | 377 | 12 | 0 | 11 |
| `engine/calibration/__init__.py` | `engine.calibration` | 18 | 0 | 0 | 0 |

### `engine/calibration/MuseScoreOracle.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `buildCalibrationProbeMusicxml` | `(instrument, pitches, bpm, noteBeats, tailRestBeats, dynamic)` -> `str` | 6 | Build a MusicXML 4.0 multi-measure probe score (1 pitch + release tail per measure). |
| `runMusescoreBatch` | `(jobs, musescorePath, timeoutSec)` -> `list[Path]` | 10 | Execute multiple MuseScore 4 conversions/renders in a single `-j batch.json` invocation. |
| `convertMusicxmlToMscz` | `(musicxmlPath, msczPath, musescorePath, timeoutSec)` -> `Path` | 4 | Convert MusicXML 4.0 cleanly to native MuseScore 4 `.mscz`. |
| `calibratePreset` | `(preset, store, cqtCfg, calCfg, musescorePath, ffmpegPath, ...)` -> `int` | 9 | Calibrate every instrument in `preset` via single batched `MuseScore4.exe -j` render. |
| `calibratePresetMultiDynamic` | `(preset, store, dynamics, codecProfiles, cqtCfg, calCfg, ...)` -> `dict[str, int]` | 12 | Calibrate every instrument in `preset` across dynamic layers onto canonical A4=440 CQT grid. |

### `engine/calibration/__init__.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [08. Social Lossy Codec Profiles](08-Social-Lossy-Codec-Profiles.md) | Next: [10. Oracle Templates & Shifted CQT](10-Oracle-Templates-And-Shifted-CQT.md)
