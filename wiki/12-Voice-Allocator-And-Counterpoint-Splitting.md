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

## Mathematical Formulations & Counterpoint vs Chord Criterion

`VoiceAllocator.py` separates **true polyphonic counterpoint** into `voice = 2` while preserving **equal-duration homophonic chords** inside `voice = 1`. Two simultaneous notes `i` and `j` on the same staff share Voice 1 if and only if both their **onset** and **offset** match within quantization tolerance `tau`:

$$
\text{sameChord}(i, j) \iff |t_{\text{on}}^{(i)} - t_{\text{on}}^{(j)}| \le \tau \;\land\; |t_{\text{off}}^{(i)} - t_{\text{off}}^{(j)}| \le \tau
$$

- **Mid-Sustain Contrapuntal Entry**: Whenever note `j` begins strictly during the active sustain of note `i` (or terminates asynchronously), it is promoted to **Voice 2**:

$$
\text{voice}(j) = 2 \iff \exists i \in \text{Voice}_1 : t_{\text{on}}^{(i)} < t_{\text{on}}^{(j)} < t_{\text{off}}^{(i)} - \tau
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1: Calibration & Oracle**
- **Owned Tree Nodes**: `1` module(s) (`VoiceAllocator.py`)
- **Graphify Community Membership**: `Community 25`
- **Live AST Footprint**: `8` Graphify symbol nodes, `51` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_calibration_DeTailStore_py["DeTailStore.py (2)"]
    UP_engine_spectral_CQTNMF_py["CQTNMF.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_calibration_VoiceAllocator_py["VoiceAllocator.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (8)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (2)"]
  end
  UP_engine_calibration_DeTailStore_py --> OW_engine_calibration_VoiceAllocator_py
  UP_engine_spectral_CQTNMF_py --> OW_engine_calibration_VoiceAllocator_py
  OW_engine_calibration_VoiceAllocator_py --> DN_engine_Schema_py
  OW_engine_calibration_VoiceAllocator_py --> DN_engine_calibration_DeTailStore_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/calibration/DeTailStore.py` | `2` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/spectral/CQTNMF.py` | `1` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `8` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/calibration/DeTailStore.py` | `2` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/VoiceAllocator.py` | `engine.calibration.VoiceAllocator` | `183` | `15` | `C25` | `51` | `0` | `0` | `1` / `6` |

### `engine/calibration/VoiceAllocator.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_clusterChordOnsets` | internal | `L13` | `3` | `(instNotes, chordWindowSec) -> list[list[NoteEvent]]` | Group simultaneous or near-simultaneous onsets into chord clusters. |
| `_splitClusterPedalNotes` | internal | `L32` | `9` | `(cluster) -> tuple[list[NoteEvent], list[NoteEvent]] \| None` | Detect a simultaneous cluster mixing a sustained lower pedal (>= 0.50s longer AND >= 2.5x duration) with a short upper melody note. |
| `_isTrueCounterpointEntry` | internal | `L54` | `5` | `(cOnset, cOffset, cMaxPitch, v1Onset, v1Offset, v1MinPitch) -> bool` | Return True when Voice 1 holds a genuinely long sustained note (>= 0.65s total with >= 0.38s remaining after this entry) while an indepen... |
| `_pianoLhPedalHasMovingUpperVoice` | internal | `L78` | `12` | `(clusters, cIdx, pedalNotes) -> bool` | Only split a piano_lh pedal into Voice 2 if it genuinely holds >= 1.2s under >= 4 moving upper attacks. |
| `_appendClusterVoice` | internal | `L102` | `2` | `(assigned, notes, voice) -> None` | - |
| `_assignInstrumentVoices` | internal | `L108` | `15` | `(instNotes, chordWindowSec, instrumentId) -> list[NoteEvent]` | Assign Voice 1 / Voice 2 across sorted clusters of a single instrument. |
| `assignDuplicateTailVoices` | **public** | `L155` | `4` | `(notes, store, presetName, overlapToleranceSec, chordWindowSec) -> list[NoteEvent]` | Chord-preserving Voice 1 / Voice 2 splitter: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [11. DeTailStore & Multi-Dynamic Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) | Next: [13. Silence Segmentation & Meter Tempo](13-Silence-Segmentation-And-Meter-Tempo.md)
