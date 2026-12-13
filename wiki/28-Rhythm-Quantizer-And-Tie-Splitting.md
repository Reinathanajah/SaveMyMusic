# 28. Rhythm Quantizer & Zero-Loss Tie Splitting

> Beat-relative quantization, zero-note-drop re-articulation preservation, and exact division conservation in `RhythmQuantizer.py`.

## Zero-Loss Beat-Relative Quantization

`engine/conductor/RhythmQuantizer.py` transforms continuous `NoteEvent` timestamps into exact integer `QuantizedSlot(startDiv, endDiv, gridName)` records at `24 divisions/quarter` (`96 divisions` per `4/4` bar):

1. **Dynamic Beat Anchoring**: Converts each note's `onsetSec` and `offsetSec` to fractional beats via `mapTimeToFractionalBeat` so expressive rubato and *ritardandi* stay locked to musical beats rather than drifting across barlines.
2. **Zero-Loss Re-Articulation Invariant**: Rapid same-pitch re-articulations (`35 ms` apart) and dense cross-hand repeated notes (`piano_lh` -> `piano_rh`) are guaranteed **never to be dropped** during grid snapping (`tests/test_sprint6_zero_loss_quantizer.py` strictly verifies `len(quantizedSlots) == len(notes)`).
3. **Barline Tie Splitting**: Notes crossing barlines are split cleanly during MusicXML emission with paired `<tie type="start"/>` / `<tie type="stop"/>` elements so every measure in every voice sums strictly to `measureDivs` (`0` duration errors).

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/conductor/RhythmQuantizer.py` | `engine.conductor.RhythmQuantizer` | 252 | 11 | 1 | 6 |

### `engine/conductor/RhythmQuantizer.py`
#### Classes & Data Contracts

- **`BarlineSegment`**
  - Fields: `measureIndex`, `startDiv`, `endDiv`, `midiPitch`, `tiedFromPrev`, `tiedToNext`, `dynamic`, `articulation`, `gridName`, `velocity`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `quantizeGraphDp` | `(graph, cfg)` -> `tuple[CandidateNoteGraph, list[GridName]]` | 11 | Sprint 6 Zero-Loss Beat-Relative Per-Staff DP Rhythm Quantizer: |
| `splitSlotAcrossBarlines` | `(slot, measureDivs, totalMeasures)` -> `list[BarlineSegment]` | 4 | Deterministically split any quantized note slot crossing barlines with exact tie flags. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [27. Grid Viterbi DP Quantizer](27-Grid-Viterbi-DP-Quantizer.md) | Next: [29. Voice Slot Cleaner & Chord Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md)
