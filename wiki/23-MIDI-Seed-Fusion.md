# 23. MIDI Seed Fusion

> External AMT MIDI ingestion (`--seed-midi`), preset instrument mapping, and NMF prior fusion in `MIDISeed.py`.

## Hybrid External AMT Seed Workflow

Composers who run an external Automatic Music Transcription pass (e.g., on a cloud GPU or DAW plugin) can supply `--seed-midi score.mid` to `savemymusic recover`. `engine/spectral/MIDISeed.py` ingests standard Type 0/1 MIDI files via `mido` and fuses them cleanly with SaveMyMusic's calibrated NMF solver:

1. **`loadSeedMidi`**: Parses MIDI tracks, maps GM program numbers and pitch registers to the closest playable instrument in the active `InstrumentationPreset`, and constructs typed `NoteEvent(source="midi_seed")` objects.
2. **Soft NMF Prior Boosting**: Inside `CQTNMF.transcribeAudioNmf`, seeded `(instrument, pitch, frame)` cells receive a bounded initialization boost (`seedMidiBoost = 2.0`), guiding KL-NMF convergence without locking out calibrated acoustic evidence.
3. **Graph Fusion (`fuseSeedMidi`)**: Deduplicates matching `(instrument, pitch, onset)` notes (marking corroborated hits `source="fused"`) while preserving corroborated timing and confidence.

## Mathematical Formulations & External MIDI Seed Prior

`MIDISeed.py` ingests optional external AMT `.mid` transcriptions (`--seed-midi`) and projects note spans onto a **soft NMF initialization prior matrix** `H_seed in R_+^{K x T}`:

$$
H^{(0)}_{k, t} = (1 - \alpha_{\text{seed}}) H_{\text{uniform}} + \alpha_{\text{seed}} \cdot \mathbb{1}\big[t \in [t_{\text{on}}^{(k)}, t_{\text{off}}^{(k)}]\big] \cdot \frac{v_k}{127}
$$

- **Acoustic Override Safety**: Because `H_seed` initializes `runSupervisedNmf` rather than locking output notes, **ghost notes lacking CQT energy** decay rapidly under KL multiplicative updates.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `1` module(s) (`MIDISeed.py`)
- **Graphify Community Membership**: `Community 24`, `Community 100`
- **Live AST Footprint**: `5` Graphify symbol nodes, `50` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_Pipeline_py["Pipeline.py (5)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (4)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
    UP_engine_spectral___init___py["__init__.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_MIDISeed_py["MIDISeed.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (11)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (1)"]
  end
  UP_engine_Pipeline_py --> OW_engine_spectral_MIDISeed_py
  UP_engine_PipelineFrontend_py --> OW_engine_spectral_MIDISeed_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_spectral_MIDISeed_py
  UP_engine_spectral___init___py --> OW_engine_spectral_MIDISeed_py
  OW_engine_spectral_MIDISeed_py --> DN_engine_Schema_py
  OW_engine_spectral_MIDISeed_py --> DN_engine_calibration_DeTailStore_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Pipeline.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/spectral/__init__.py` | `3` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `11` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/calibration/DeTailStore.py` | `1` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_spectral.py` | `5` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/MIDISeed.py` | `engine.spectral.MIDISeed` | `136` | `12` | `C100` | `50` | `0` | `0` | `2` / `2` |

### `engine/spectral/MIDISeed.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_mapProgramToInstrument` | internal | `L11` | `7` | `(midiProgram1based, midiPitch, preset) -> str` | - |
| `_closeSeedNote` | internal | `L30` | `3` | `(item, pitch, endT, minDurationSec, preset, confidence, notes) -> None` | - |
| `loadSeedMidi` | **public** | `L56` | `12` | `(midiPath, preset, minDurationSec) -> list[NoteEvent]` | Load an external AMT MIDI file (`--seed-midi`) into typed NoteEvents mapped to `preset`. |
| `fuseSeedMidi` | **public** | `L95` | `11` | `(graph, seedNotes, onsetTolSec) -> CandidateNoteGraph` | Fuse external `--seed-midi` events with NMF proposals: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [22. Neural Orchestra (YourMT3+ MoE)](22-Neural-Orchestra-YourMT3-Frontend.md) | Next: [24. Hot Float64 Spectral DB](24-Hot-Float64-Spectral-DB.md)
