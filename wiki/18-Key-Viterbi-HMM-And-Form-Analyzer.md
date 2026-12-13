# 18. 24-State Key Viterbi HMM & Structural Form Analyzer

> Overtone-debiased key detection, per-bar modulation tracking (`KeyDetector.py`), and concert barlines/8va/fermata (`FormAnalyzer.py`).

## Global Key & Local 24-State Modulation HMM (`KeyDetector.py`)

Acoustic chromagrams often misclassify minor keys as their dominant or relative major due to strong 3rd-harmonic overtones (`+7` semitones). `engine/structure/KeyDetector.py` provides three complementary estimators:

1. **`detectKey`**: Audio-domain Krumhansl-Schmuckler chromagram correlation for Stage 1 audio-only segmentation.
2. **`detectKeyFromNotes`**: Symbolic key estimation weighted by note duration, bass-register prominence (`midiPitch <= 55`), and final-cadence tonic weighting (accurately identifying A minor on Chopin *Winter Wind* and B minor on Grieg *Hall of the Mountain King*).
3. **`detectLocalBarKeysViterbi`**: 24-state Hidden Markov Model (`12 major + 12 minor` keys) across measures with Circle-of-Fifths transition probabilities. Local per-bar key signatures drive key-aware enharmonic accidental spelling in `NoteXMLBuilder.py` (preventing spurious `D#` vs `Eb` enharmonic clashes during Romantic modulations).

## Structural Form & Octave Shift Engraving (`FormAnalyzer.py`)

`engine/structure/FormAnalyzer.py` scans the assembled `CandidateNoteGraph` to emit concert-grade urtext engraving markers:
- **Double Barlines & Final Barline**: Placed at major tempo/key/section boundaries and the closing cadence.
- **Fermatas**: Detected on sustained held cadence notes preceding tempo cliffs or piece endings.
- **Auto `8va` / `8vb` Octave Shifts (`detectOctaveShifts`)**: Identifies sustained extreme-register runs (`>= 5` consecutive notes above `C6` for treble `8va` or below `E2` for bass `8vb`) to keep ledger lines readable without altering sounding MIDI pitch.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/structure/KeyDetector.py` | `engine.structure.KeyDetector` | 325 | 12 | 0 | 8 |
| `engine/structure/FormAnalyzer.py` | `engine.structure.FormAnalyzer` | 390 | 10 | 0 | 15 |

### `engine/structure/KeyDetector.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `detectKeyFromNotes` | `(notes)` | 10 | Gate 4 Symbolic Key Detector (100% immune to acoustic 3rd-harmonic overtone fifth-shift!). |
| `detectKey` | `(audio, sampleRate, hopLength)` | 7 | Estimate musical key via overtone-debiased CQT chromagram + low-register bass anchor. |
| `detectLocalBarKeysViterbi` | `(notes, beatTimesSec, tempoBpm, beatsPerMeasure, globalFifths, globalMode, ...)` | 12 | Sprint 7 (`F11`) Conservative 24-State Local Key / Modulation Viterbi HMM: |

### `engine/structure/FormAnalyzer.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `detectOctaveShifts` | `(graph, preset, highTriggerMidi, highSustainMidi, lowTriggerMidi, lowSustainMidi, ...)` -> `list[OctaveShiftEvent]` | 8 | Detect clean, publication-grade `8va` (treble) and `8vb` (bass) octave-shift spans |
| `analyzeMusicalForm` | `(graph, preset)` | 5 | Unit 1F Musical Form & Structural Notation Analyzer: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [17. Meter, Downbeat & Cadence Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) | Next: [19. Phase-Invariant CQT & Supervised NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md)
