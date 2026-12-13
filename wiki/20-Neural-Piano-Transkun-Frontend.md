# 20. Neural Piano (Transkun V2 Semi-CRF) Frontend

> CPU solo piano transcription with sustain (CC64) and una corda (CC67) extraction in `NeuralPiano.py`.

## Transkun V2 Transformer + Neural Semi-CRF Integration

When `isSoloPianoPreset(preset)` detects a 2-staff Grand Piano preset (`piano_rh` + `piano_lh`), `engine/spectral/NeuralPiano.py` runs the pretrained **Transkun V2 (MAESTRO v3)** model directly on CPU:

- **Input**: 44.1 kHz audio chunked into overlapping 16-second windows (`segmentHopSizeInSecond = 8 s`) via Transkun's internal framewise Mel-spectrum + Transformer + Neural Semi-CRF interval decoder.
- **Outputs**:
  - `RawPianoNote(FrozenCamelModel)`: Exact continuous `(midiPitch, onsetSec, offsetSec, velocity)` for all 88 piano keys (`MIDI 21..108`).
  - `PedalSpan(FrozenCamelModel)`: Decoded damper sustain (`CC64`) and soft una corda (`CC67`) intervals (`pedalType` mapped directly to `PedalEvent` on `CandidateNoteGraph`).

## Dereverberated / Dual-Pass Hygiene & Removed Post-Hoc Hacks

As mandated by the pre-next-phase architectural cleanup, legacy post-hoc `catch_and_grab.py` / `hybrid_merger.py` note-pasting modules were removed because pasting raw NMF peaks after Transkun finished lacked neural onset/velocity coherence and introduced ghost notes. `NeuralPiano.py` now delivers clean `RawPianoNote` + `PedalSpan` outputs directly into `PianoHandSplitter.py`, `GlobalController`, and `DualClockBus` (setting the clean foundation for the planned 3-way fused Transkun Semi-CRF feedback bus in [Page 56](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md)).

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/spectral/NeuralPiano.py` | `engine.spectral.NeuralPiano` | 291 | 15 | 2 | 5 |

### `engine/spectral/NeuralPiano.py`
#### Classes & Data Contracts

- **`RawPianoNote(FrozenCamelModel)`**
  - Fields: `midiPitch`, `onsetSec`, `offsetSec`, `velocity`
- **`PedalSpan(FrozenCamelModel)`**
  - Fields: `ccNumber`, `startSec`, `endSec`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `transcribePianoRawTranskun` | `(audio, sampleRate, minDurationSec, minVelocity, device)` -> `tuple[list[RawPianoNote], list[PedalSpan]]` | 15 | Transcribe unified 88-key piano performance using pretrained Transkun 2.0 (MAESTRO v3). |
| `transcribePianoPhysicsMultiview` | `(audio, sampleRate, tuningCents, hallRt60Sec, device, enableMultiview, ...)` | 11 | Sprint 9 Physics-Guided Multi-View Neural Frontend (ZERO extra external models!): |
| `isSoloPianoPreset` | `(preset)` -> `bool` | 3 | Return True when the active preset represents a solo keyboard/piano score. |
| `transcribeSoloPianoNeural` | `(audio, structure, preset, sampleRate, device)` -> `tuple[CandidateNoteGraph, list[PedalSpan]]` | 8 | Gate 1 Solo Piano Neural AMT Frontend: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [19. Phase-Invariant CQT & Supervised NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) | Next: [21. Piano Hand Splitter (Viterbi DP)](21-Piano-Hand-Splitter-Viterbi-DP.md)
