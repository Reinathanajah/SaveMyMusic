# 29. Voice Slot Cleaner & Chord Collapsing

> Simultaneous chord snapping, micro-overlap trimming, and multi-voice slot hygiene in `VoiceSlotCleaner.py` and `ChordSlotHelpers.py`.

## Clean Engraving from Dense Neural Chords

Human pianists roll chords slightly (`15-40 ms` spread between thumb and fifth finger) and overlap legato releases. Without post-quantization slot hygiene, rolled chord notes land on adjacent 32nd-note slots and shatter clean block chords into unreadable tied fragments.

## Two-Module Decomposition

To maintain strict McCabe CC `<= 15`, slot cleaning is decomposed into:

1. **`engine/conductor/ChordSlotHelpers.py`**:
   - Clusters near-simultaneous quantized onsets within chord snapping tolerances.
   - Aligns simultaneous chord attacks to a shared `startDiv` and reconciles mismatched micro-tails while protecting distinct contrapuntal voices.
   - Deduplicates identical `(instrumentId, voice, midiPitch, startDiv)` collisions by retaining the stronger/longer note.
2. **`engine/conductor/VoiceSlotCleaner.py`**:
   - Enforces non-overlapping monotonic timelines within each `(instrumentId, voice)` stream.
   - Trims subtle legato tails cleanly before the next attack on the same voice without shortening staccato notes or deleting short ornament notes.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/conductor/VoiceSlotCleaner.py` | `engine.conductor.VoiceSlotCleaner` | 314 | 14 | 0 | 11 |
| `engine/conductor/ChordSlotHelpers.py` | `engine.conductor.ChordSlotHelpers` | 388 | 13 | 0 | 17 |

### `engine/conductor/VoiceSlotCleaner.py`
### `engine/conductor/ChordSlotHelpers.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [28. Rhythm Quantizer & Tie Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) | Next: [30. Standard Meter Beaming Rules](30-Standard-Meter-Beaming-Rules.md)
