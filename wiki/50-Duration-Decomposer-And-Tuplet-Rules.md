# 50. Duration Decomposer & Tuplet/Sextuplet Rules

> Exact integer division decomposition, bar-midpoint tie splitting, 6:4 sextuplet grouping, and fermata tempo realization in `DurationDecomposer.py`.

## Exact Integer Division Arithmetic (`divisions = 24`)

Using `divisionsPerQuarter = 24` (`96` divisions per `4/4` measure) gives exact integer representations for EVERY standard and tuplet subdivision without floating-point rounding drift:

| Duration | Divisions (`divs`) | MusicXML `<type>` + `<dot/>` | Tuplet Ratio |
|---|---:|---|---|
| Whole | `96` | `whole` | - |
| Dotted Half / Half | `72` / `48` | `half` + dot / `half` | - |
| Dotted Quarter / Quarter | `36` / `24` | `quarter` + dot / `quarter` | - |
| Dotted 8th / 8th | `18` / `12` | `eighth` + dot / `eighth` | - |
| Triplet 8th | `8` | `eighth` | `3:2` |
| 16th | `6` | `16th` | - |
| Sextuplet 16th | `4` | `16th` | `6:4` |
| 32nd | `3` | `32nd` | - |

## Engraving Rules Implemented

- **Bar-Midpoint Splitting (`_decomposeWithMidpoint`)**: In `4/4` time, durations crossing the invisible Beat 3 midpoint (`div = 48`) are split cleanly into tied rhythmic atoms so syncopations stay legible to sight-readers.
- **True `6:4` Beamed Sextuplet Marks (`_computeTupletMarks`)**: Groups six contiguous `4`-div 16th tokens within a quarter beat into a single clean `6:4` sextuplet (`tupletActual=6, tupletNormal=4`) instead of clunky paired `3` + `3` brackets.
- **MuseScore Fermata Tempo Compensation (`computeTokenEffectiveTempo`)**: Accounts for `MUSESCORE_FERMATA_STRETCH` so `<fermata/>` notation realizes exact acoustic duration during MuseScore 4 playback.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/export/DurationDecomposer.py` | `engine.export.DurationDecomposer` | 246 | 14 | 0 | 12 |
| `engine/export/__init__.py` | `engine.export` | 24 | 0 | 0 | 0 |

### `engine/export/DurationDecomposer.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `computeTokenEffectiveTempo` | `(posDiv, durDivs, measureBeatTempos, divisions, fallbackBpm, isFermata, ...)` -> `float` | 6 | F14 Exact Duration-Aware Token Tempo & Fermata Compensator. |

### `engine/export/__init__.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [49. BYOK Patch Applier & Guardrails](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md) | Next: [51. Note, Measure & Score XML Emitters](51-Note-Measure-And-Score-XML-Emitters.md)
