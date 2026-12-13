# 12. Voice Allocator & Counterpoint Splitting

> Chord-preserving Voice 1 grouping vs true polyphonic Voice 2 and sustained lower pedal separation in `VoiceAllocator.py`.

## Engraving Problem: Chord Fragmentation vs True Counterpoint

Naive overlap-based voice splitters push every simultaneous chord tone or legato overlap onto Voice 2, flooding MusicXML measures with colliding stems and redundant Voice 2 rests. Conversely, collapsing everything into Voice 1 destroys polyphonic passages where a sustained pedal or held soprano melody sounds over moving inner voices.

## Two-Rule Splitting Algorithm (`assignDuplicateTailVoices`)

`engine/calibration/VoiceAllocator.py` processes each instrument's sorted notes by clustering near-simultaneous onsets within `chordWindowSec = 0.045 s`:

1. **Simultaneous Pedal Split (`_splitClusterPedalNotes`)**: Within one onset cluster of `>= 2` notes, any lower note whose duration exceeds the top note by **both** `>= 0.50 s` AND `>= 2.5x` ratio is routed to **Voice 2**, while equal-duration simultaneous notes remain together in **Voice 1** so MusicXML emits crisp `<chord/>` stacks.
2. **Mid-Sustain Counterpoint Entry (`_isTrueCounterpointEntry`)**: A subsequent cluster entering while Voice 1 is still sounding is routed to **Voice 2** strictly when:
   - Voice 1 has total duration `>= 0.65 s` and remaining sustain `>= 0.38 s`,
   - Entry occurs at least `0.12 s` after Voice 1 onset,
   - The moving line sits strictly below Voice 1 (`cMaxPitch < v1MinPitch - 2`),
   - The inner entry finishes within `0.10 s` of Voice 1's release.

Legato overlaps and normal chord stacks stay cleanly in Voice 1 with zero rest clutter.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/calibration/VoiceAllocator.py` | `engine.calibration.VoiceAllocator` | 155 | 15 | 0 | 5 |

### `engine/calibration/VoiceAllocator.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `assignDuplicateTailVoices` | `(notes, store, presetName, overlapToleranceSec, chordWindowSec)` -> `list[NoteEvent]` | 4 | Chord-preserving Voice 1 / Voice 2 splitter: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [11. DeTailStore & Multi-Dynamic Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) | Next: [13. Silence Segmentation & Meter Tempo](13-Silence-Segmentation-And-Meter-Tempo.md)
