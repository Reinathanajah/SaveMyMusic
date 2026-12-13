# 22. Neural Orchestra (YourMT3+ MoE) Frontend

> Multi-instrument Mixture-of-Experts neural transcription and preset slot mapping in `NeuralOrchestra.py`.

## Pretrained YourMT3+ Mixture-of-Experts Integration

For large multi-family ensembles (`full_orchestra`, `chamber_strings`) where dense tutti masking challenges pure CQT-NMF, `engine/spectral/NeuralOrchestra.py` integrates **YourMT3+ MoE** (`mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops`, checkpoint stored locally outside Git under `data/models/yourmt3/`).

### Key Pipeline Steps

1. **Lazy Checkpoint Provisioning (`ensureYourmt3Checkpoint`)**: Loads cached local `.ckpt` without bloating Git or startup imports.
2. **Chunked Multi-Track Decoding (`RawMT3Note`)**: Produces frozen `RawMT3Note(gmProgram, isDrum, midiPitch, onsetSec, offsetSec, velocity)` events across General MIDI instrument programs.
3. **Preset-Constrained Family Mapping**: Projects GM programs and MIDI pitches strictly onto the active `InstrumentationPreset` instruments (respecting each instrument's `[midiMin, midiMax]` playable range, family affinity, and orchestral doubling priorities), handing the resulting `CandidateNoteGraph` directly into Stage 2 dynamic/conductor/RopeTree refinement.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/spectral/NeuralOrchestra.py` | `engine.spectral.NeuralOrchestra` | 493 | 14 | 1 | 17 |

### `engine/spectral/NeuralOrchestra.py`
**Constants:** `DEFAULT_YOURMT3_CKPT`

#### Classes & Data Contracts

- **`RawMT3Note(FrozenCamelModel)`**
  - Fields: `gmProgram`, `isDrum`, `midiPitch`, `onsetSec`, `offsetSec`, `velocity`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `ensureYourmt3Checkpoint` | `(ckptPath)` -> `Path` | 8 | Ensure the pretrained YourMT3+ MoE checkpoint exists locally (downloads once if missing). |
| `transcribeOrchestraRawYourmt3` | `(audio, sampleRate, minDurationSec, device, ckptPath)` -> `list[RawMT3Note]` | 14 | Transcribe multi-instrument orchestral audio using pretrained YourMT3+ MoE (YPTF.MoE+Multi). |
| `mapYourmt3ToOrchestraPreset` | `(rawNotes, preset)` -> `list[NoteEvent]` | 5 | Route raw multi-track YourMT3+ notes into `preset` instruments with: |
| `transcribeOrchestraNeural` | `(audio, structure, preset, sampleRate, device, ckptPath)` -> `CandidateNoteGraph` | 3 | Gate 5 Multi-Instrument Orchestral Neural AMT Frontend: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [21. Piano Hand Splitter (Viterbi DP)](21-Piano-Hand-Splitter-Viterbi-DP.md) | Next: [23. MIDI Seed Fusion](23-MIDI-Seed-Fusion.md)
