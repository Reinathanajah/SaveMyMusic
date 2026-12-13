# 51. Note, Measure & Score MusicXML 4.0 Emitters

> Four-module MusicXML 4.0 serialization stack (`NoteXMLBuilder`, `MeasureXMLEmitter`, `ScoreXMLAssembler`, `MusicXMLWriter`) and native `.mscz` export.

## Modular MusicXML 4.0 Architecture

To maintain `LOC <= 550` and `McCabe CC <= 15` across every engraving helper, MusicXML 4.0 serialization is decomposed into four cleanly layered modules:

```mermaid
flowchart LR
  W["MusicXMLWriter.py (Public Facade + MS4 .mscz CLI)"] --> A["ScoreXMLAssembler.py (Parts, Grand Staff Braces, Clefs, Measures)"]
  A --> M["MeasureXMLEmitter.py (Voice Streams, Dual-Entity Dynamics/Wedges, Backup)"]
  M --> D["DurationDecomposer.py (Midpoint Splits, 6:4 Sextuplets)"]
  M --> N["NoteXMLBuilder.py (Key-Aware Enharmonic Spelling, Ties, Slurs, Pedals, 8va)"]
```

### Key Engraving Features

- **Key-Aware & Melodic-Direction Enharmonic Spelling (`NoteXMLBuilder.py`)**: Spells accidentals according to local bar key signatures (`barLocalKeys`) and ascending/descending chromatic passing-tone direction (`_passingToneMelodicDir`).
- **Dual-Entity Playback Control (`MeasureXMLEmitter.py`)**: Emits visible engraving directions alongside hidden `<direction print-object="no">` beat-level tempo and playback-dynamic markings (strictly skipping hidden dynamics inside active wedges so MuseScore 4 hairpins interpolate smoothly).
- **Braced Piano Grand Staff (`ScoreXMLAssembler.py`)**: Merges `piano_rh` (Staff 1, G2 clef) and `piano_lh` (Staff 2, F4 clef) into a single braced `<part id="P1">` with `<staves>2</staves>`, `<pedal line="yes"/>`, `una corda`, and automatic `8va`/`8vb` octave shifts.
- **Measure Duration Conservation Invariant**: Every voice in every measure is guaranteed to sum strictly to `measureDivs` (`0` duration errors verified by `test_musicxml_measure_durations_invariant` and real `MuseScore4.exe --score-meta` sanity checks).

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/export/NoteXMLBuilder.py` | `engine.export.NoteXMLBuilder` | 338 | 11 | 0 | 14 |
| `engine/export/MeasureXMLEmitter.py` | `engine.export.MeasureXMLEmitter` | 432 | 14 | 1 | 13 |
| `engine/export/ScoreXMLAssembler.py` | `engine.export.ScoreXMLAssembler` | 499 | 12 | 1 | 17 |
| `engine/export/MusicXMLWriter.py` | `engine.export.MusicXMLWriter` | 106 | 8 | 0 | 2 |

### `engine/export/NoteXMLBuilder.py`
### `engine/export/MeasureXMLEmitter.py`
#### Classes & Data Contracts

- **`_MeasureEmitContext`**
  - Fields: `measureEl`, `measureDivs`, `voice`, `timeSigNum`, `timeSigDen`, `divisions`, `staffNum`, `keyFifths`, `keyMode`, `emitDynamics`, `slurNumber`, `emitNoteVelocity`, `fermataEnd`, `tempoChangeEvent`, `fallbackMeasureBpm`, `fermataStretch`, `dynState`, `slurState` *(+16 more)*
  - Methods: `emitTokenTempo(tokIdxCur, posDiv, durDivs, isFerm)`, `emitInlineDirectionsUpTo(posDiv)`, `collectWedgesUpTo(posDiv, collectStarts)`, `emitWedgeStops(stops)`, `emitWedgeStarts(starts, skipIfActive)`

### `engine/export/ScoreXMLAssembler.py`
#### Classes & Data Contracts

- **`_ScoreMaps`**
  - Fields: `totalMeasures`, `measureDivs`, `divisions`, `buckets`, `wedgeStartsMap`, `wedgeStopsMap`, `tempoChangeByMeasure`, `tempoWordsByMeasure`, `exprWordsMap`, `pedalMapByMeasure`, `unaCordaMapByMeasure`, `octaveMap`, `hiddenTempoByMeasure`, `hiddenDynByMeasure`, `formByMeasure`, `useSphereVelocity`

### `engine/export/MusicXMLWriter.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `writeMusicxmlScore` | `(graph, preset, outMusicxml, title, exportCfg)` -> `Path` | 4 | Serialize a CandidateNoteGraph into publication-clean MusicXML 4.0. |
| `exportCandidateGraph` | `(graph, preset, outMusicxml, outMscz, title, exportCfg, ...)` -> `tuple[Path, Path | None]` | 8 | Write MusicXML 4.0 and optionally convert to native `.mscz` via MuseScore 4 CLI. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [50. Duration Decomposer & Tuplet Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) | Next: [52. Residual Heatmap Diagnostics](52-Residual-Heatmap-Diagnostics.md)
