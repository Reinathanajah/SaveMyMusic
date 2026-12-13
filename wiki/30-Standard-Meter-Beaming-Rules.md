# 30. Standard Meter Beaming Rules

> Deterministic music-engraving beaming engine for simple, compound, and tuplet meters in `BeamingRules.py`.

## Engraving Grammar for Note Beaming

Standard orchestral and piano engraving breaks beams strictly at metrical beat boundaries (including the "invisible barline" between Beat 2 and Beat 3 in `4/4` time, dotted-quarter groups in `6/8`, `9/8`, `12/8`, and unbroken 6-note groups for `6:4` sextuplets).

`engine/conductor/BeamingRules.py` operates on sequential `BeamableToken(startDiv, durDivs, noteType, isRest)` streams per measure and emits exact MusicXML `<beam number="k">begin|continue|end|forward hook|backward hook</beam>` directives across beam levels `1` (8th), `2` (16th), and `3` (32nd):

- **Simple Meters (`4/4`, `3/4`, `2/4`)**: Groups eighth and sixteenth beams strictly within beat boundaries (or half-bar `48`-div spans in `4/4` for pure eighth groups without crossing Beat 3).
- **Compound Meters (`6/8`, `9/8`, `12/8`)**: Groups beams in `3`-eighth (`36`-div) compound beats.
- **Sextuplets & Triplets**: Keeps `6:4` sextuplet 16ths (`4` divs each) cleanly beamed per quarter beat without fragmented broken hooks.
- **Rests**: Strictly break primary and secondary beams at every rest token.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/conductor/BeamingRules.py` | `engine.conductor.BeamingRules` | 152 | 11 | 1 | 6 |

### `engine/conductor/BeamingRules.py`
#### Classes & Data Contracts

- **`BeamableToken`**: Single emitted non-chord rhythmic slot inside one voice of one measure.
  - Fields: `startDiv`, `durationDiv`, `noteType`, `isRest`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `meterBeatGroupsDivs` | `(timeSigNum, timeSigDen, divisions)` -> `list[tuple[int, int]]` | 7 | Return standard musical engraving beaming groups (start_div, end_div) for one measure. |
| `computeMeasureBeams` | `(tokens, timeSigNum, timeSigDen, divisions)` -> `list[list[tuple[int, str]]]` | 4 | Compute MusicXML `<beam number="level">begin\|continue\|end\|forward hook\|backward hook</beam>` |

---**Navigation:** [Wiki Home](Home.md) | Prev: [29. Voice Slot Cleaner & Chord Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) | Next: [31. 2D R-Tree Conductor & Circle-2 Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md)
