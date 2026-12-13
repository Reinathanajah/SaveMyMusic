# 23. MIDI Seed Fusion

> External AMT MIDI ingestion (`--seed-midi`), preset instrument mapping, and NMF prior fusion in `MIDISeed.py`.

## Hybrid External AMT Seed Workflow

Composers who run an external Automatic Music Transcription pass (e.g., on a cloud GPU or DAW plugin) can supply `--seed-midi score.mid` to `savemymusic recover`. `engine/spectral/MIDISeed.py` ingests standard Type 0/1 MIDI files via `mido` and fuses them cleanly with SaveMyMusic's calibrated NMF solver:

1. **`loadSeedMidi`**: Parses MIDI tracks, maps GM program numbers and pitch registers to the closest playable instrument in the active `InstrumentationPreset`, and constructs typed `NoteEvent(source="midi_seed")` objects.
2. **Soft NMF Prior Boosting**: Inside `CQTNMF.transcribeAudioNmf`, seeded `(instrument, pitch, frame)` cells receive a bounded initialization boost (`seedMidiBoost = 2.0`), guiding KL-NMF convergence without locking out calibrated acoustic evidence.
3. **Graph Fusion (`fuseSeedMidi`)**: Deduplicates matching `(instrument, pitch, onset)` notes (marking corroborated hits `source="fused"`) while preserving corroborated timing and confidence.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/spectral/MIDISeed.py` | `engine.spectral.MIDISeed` | 136 | 12 | 0 | 4 |

### `engine/spectral/MIDISeed.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `loadSeedMidi` | `(midiPath, preset, minDurationSec)` -> `list[NoteEvent]` | 12 | Load an external AMT MIDI file (`--seed-midi`) into typed NoteEvents mapped to `preset`. |
| `fuseSeedMidi` | `(graph, seedNotes, onsetTolSec)` -> `CandidateNoteGraph` | 11 | Fuse external `--seed-midi` events with NMF proposals: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [22. Neural Orchestra (YourMT3+ MoE)](22-Neural-Orchestra-YourMT3-Frontend.md) | Next: [24. Hot Float64 Spectral DB](24-Hot-Float64-Spectral-DB.md)
