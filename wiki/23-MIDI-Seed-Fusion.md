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
- **Graphify Community Membership**: `Community 16`, `Community 49`, `Community 156`
- **Live AST Footprint**: `23` Graphify symbol nodes, `174` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_Pipeline_py["Pipeline.py (5)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (3)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_MIDISeed_py["MIDISeed.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (21)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (1)"]
    DN_engine_spectral_PianoHandSplitter_py["PianoHandSplitter.py (1)"]
  end
  UP_engine_Pipeline_py --> OW_engine_spectral_MIDISeed_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_spectral_MIDISeed_py
  UP_engine_PipelineFrontend_py --> OW_engine_spectral_MIDISeed_py
  OW_engine_spectral_MIDISeed_py --> DN_engine_Schema_py
  OW_engine_spectral_MIDISeed_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_spectral_MIDISeed_py --> DN_engine_spectral_PianoHandSplitter_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Pipeline.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `21` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/calibration/DeTailStore.py` | `1` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/spectral/PianoHandSplitter.py` | `1` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_midi_seed_unit.py` | `9` |
| `tests/test_spectral.py` | `8` |
| `tests/test_eigen_models_unit.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/MIDISeed.py` | `engine.spectral.MIDISeed` | `468` | `13` | `C49` | `174` | `3` | `1` | `2` / `19` |

### `engine/spectral/MIDISeed.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DEFAULT_TEMPO_US` | `L14` | `500000` |
| `_MAX_EOF_ZOMBIE_SEC` | `L15` | `4.0` |
| `_FAMILY_TIE_RANK` | `L16` | `{'strings': 0, 'keyboard': 1, 'woodwinds': 2, 'brass': 3, 'percussion': 4}` |

#### Classes & Complete Data Contracts

##### `_TrackState` (`L27`)

| Field | Type | Default |
|---|---|---|
| `preset` | `InstrumentationPreset` | `-` |
| `minDurationSec` | `float` | `-` |
| `trackName` | `str` | `-` |
| `channelPrograms` | `dict[int, int]` | `-` |
| `notes` | `list[NoteEvent]` | `-` |
| `active` | `dict[tuple[int, int], deque[_NoteItem]]` | `field(default_factory=dict)` |
| `sustainDown` | `dict[int, bool]` | `field(default_factory=dict)` |
| `sustained` | `dict[int, list[tuple[int, _NoteItem]]]` | `field(default_factory=dict)` |
| `sostenutoDown` | `dict[int, bool]` | `field(default_factory=dict)` |
| `sostenutoLatched` | `dict[int, set[int]]` | `field(default_factory=dict)` |
| `sostenutoHeld` | `dict[int, list[tuple[int, _NoteItem]]]` | `field(default_factory=dict)` |
| `lastMusicalSec` | `float` | `0.0` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_gmProgramToFamily` | internal | `L42` | `9` | `(prog1Based) -> str \| None` | - |
| `_pianoHandFromTrackName` | internal | `L56` | `8` | `(trackName) -> str \| None` | - |
| `_pickByPitch` | internal | `L70` | `12` | `(pool, midiPitch, trackName) -> str` | - |
| `_mapProgramToInstrument` | internal | `L87` | `12` | `(midiProgram1based, midiPitch, preset, trackName) -> str` | - |
| `_closeSeedNote` | internal | `L110` | `7` | `(item, pitch, endT, minDurationSec, preset, confidence, notes, trackName) -> None` | - |
| `_buildTempoMap` | internal | `L148` | `12` | `(mid) -> tuple[list[int], list[tuple[int, float, int]]]` | - |
| `_ticksToSec` | internal | `L178` | `1` | `(tick, segTicks, segs, tpb) -> float` | - |
| `_scanTrackHeader` | internal | `L184` | `8` | `(track) -> tuple[str, dict[int, int]]` | - |
| `_flushHeld` | internal | `L199` | `2` | `(st, ch, tSec, heldMap) -> None` | - |
| `_handleAllNotesOff` | internal | `L204` | `5` | `(st, ch, tSec) -> None` | - |
| `_handleControlChange` | internal | `L213` | `13` | `(st, ch, cc, val, tSec) -> None` | - |
| `_handleNoteOn` | internal | `L231` | `5` | `(st, ch, pitch, vel, tSec) -> None` | - |
| `_handleNoteOff` | internal | `L245` | `5` | `(st, ch, pitch, tSec) -> None` | - |
| `_flushTrackEof` | internal | `L258` | `6` | `(st) -> None` | - |
| `_parseTrackNotes` | internal | `L271` | `12` | `(track, segTicks, segs, ticksPerBeat, preset, minDurationSec, hasPercussion, notes) -> None` | - |
| `loadSeedMidi` | **public** | `L304` | `6` | `(midiPath, preset, minDurationSec) -> list[NoteEvent]` | Load an external AMT MIDI file (`--seed-midi`) into typed NoteEvents mapped to `preset`. |
| `_countPitchMatches` | internal | `L334` | `5` | `(baseByPitch, seedNotes, shiftSec, onsetTolSec) -> int` | - |
| `_estimateLeadInShift` | internal | `L352` | `8` | `(graph, seedNotes, onsetTolSec) -> float` | - |
| `_searchBucketNearest` | internal | `L371` | `6` | `(bucket, targetOnset, onsetTolSec, matchedBase) -> int \| None` | - |
| `_findBestBaseMatch` | internal | `L392` | `6` | `(sn, buckets, matchedBase, onsetTolSec) -> int \| None` | - |
| `fuseSeedMidi` | **public** | `L411` | `11` | `(graph, seedNotes, onsetTolSec) -> CandidateNoteGraph` | Fuse external `--seed-midi` events with frontend proposals: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [22. Neural Orchestra (YourMT3+ MoE)](22-Neural-Orchestra-YourMT3-Frontend.md) | Next: [24. Hot Float64 Spectral DB](24-Hot-Float64-Spectral-DB.md)
