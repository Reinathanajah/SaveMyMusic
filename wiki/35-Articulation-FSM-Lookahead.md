# 35. Look-Ahead Articulation FSM

> 1-step look-ahead duty-cycle (`D_i / IOI`) finite state machine for staccato, legato, tenuto, accent, and appoggiatura in `ArticulationFSM.py`.

## Duty-Cycle Finite State Machine

Note articulation cannot be judged from absolute duration alone: a `120 ms` note is *legato* in a fast 16th-note run (`IOI = 125 ms`) but *staccato* in a slow Adagio (`IOI = 600 ms`). `engine/synthesis/ArticulationFSM.py` runs a 1-step look-ahead FSM over each instrument's voice-sorted note sequence using the dimensionless ratio $r_i = D_i / \text{IOI}_i$:

```mermaid
stateDiagram-v2
  [*] --> EvaluateNote
  EvaluateNote --> Appoggiatura: rawDurationSec <= 0.080s and next interval <= 2st
  EvaluateNote --> Staccato: D_i / IOI <= 0.50 (fast-run guarded)
  EvaluateNote --> Legato: 0.88 <= D_i / IOI <= 1.18
  EvaluateNote --> Tenuto: 0.72 <= D_i / IOI < 0.88
  EvaluateNote --> Accent: velocity >= accentVelocityMin (105)
  EvaluateNote --> Neutral: otherwise
```

### Fast-Run & Sustain-Pedal Guards

- **Raw Anchor Usage**: Evaluates `rawDurationSec` and `rawVelocity` rather than post-quantized slot durations so rhythmic snapping never erases true staccato detachments.
- **Fast-Run Staccato Guard**: Prevents rapid virtuoso 16th/sextuplet runs from receiving wall-to-wall staccato dots when short physical key-release gaps are merely mechanical finger transitions.
- **Voice Assignment Integration**: Automatically invokes `assignDuplicateTailVoices` when needed so slurs track coherent single-voice lines cleanly.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/synthesis/ArticulationFSM.py` | `engine.synthesis.ArticulationFSM` | 214 | 13 | 0 | 10 |
| `engine/synthesis/__init__.py` | `engine.synthesis` | 20 | 0 | 0 | 0 |

### `engine/synthesis/ArticulationFSM.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `applyArticulationFsm` | `(notes, tempoBpm, synthCfg, store, presetName)` -> `list[NoteEvent]` | 7 | Two-step Articulation & Voice Assignment FSM: |
| `extractLegatoSlurGroups` | `(notes)` | 9 | Identify contiguous runs of 'legato' notes within each (instrument_id, voice) stream |

### `engine/synthesis/__init__.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [34. Populis Consensus & RMS Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) | Next: [36. Phrase Dynamics & SciPy LSQ Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md)
