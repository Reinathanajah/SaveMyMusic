# 28. Rhythm Quantizer & Zero-Loss Tie Splitting

> Beat-relative quantization, zero-note-drop re-articulation preservation, and exact division conservation in `RhythmQuantizer.py`.

## Zero-Loss Beat-Relative Quantization

`engine/conductor/RhythmQuantizer.py` transforms continuous `NoteEvent` timestamps into exact integer `QuantizedSlot(startDiv, endDiv, gridName)` records at `24 divisions/quarter` (`96 divisions` per `4/4` bar):

1. **Dynamic Beat Anchoring**: Converts each note's `onsetSec` and `offsetSec` to fractional beats via `mapTimeToFractionalBeat` so expressive rubato and *ritardandi* stay locked to musical beats rather than drifting across barlines.
2. **Zero-Loss Re-Articulation Invariant**: Rapid same-pitch re-articulations (`35 ms` apart) and dense cross-hand repeated notes (`piano_lh` -> `piano_rh`) are guaranteed **never to be dropped** during grid snapping (`tests/test_sprint6_zero_loss_quantizer.py` strictly verifies `len(quantizedSlots) == len(notes)`).
3. **Barline Tie Splitting**: Notes crossing barlines are split cleanly during MusicXML emission with paired `<tie type="start"/>` / `<tie type="stop"/>` elements so every measure in every voice sums strictly to `measureDivs` (`0` duration errors).

## Mathematical Formulations & Zero-Loss Barline Tie Splitting

`RhythmQuantizer.py` maps every quantized note span `[s_i, e_i]` in **integer MusicXML divisions** (`divisions = 24` or `48` per quarter note) across measure boundaries `M_k = [k D_{\text{bar}}, (k+1) D_{\text{bar}})` via **exact interval partitioning**:

$$
[s_i, e_i] = \bigsqcup_{k=k_0}^{k_1} \Big( [s_i, e_i] \cap [k D_{\text{bar}}, (k+1) D_{\text{bar}}) \Big), \qquad \sum_{j} d_j = e_i - s_i
$$

- **Zero-Loss Duration Conservation**: Every split segment preserves **exact cumulative duration** (`sum(d_j) == e_i - s_i`) and links adjacent segments with paired `<tie type="start"/>` and `<tie type="stop"/>` elements.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `1` module(s) (`RhythmQuantizer.py`)
- **Graphify Community Membership**: `Community 32`, `Community 51`, `Community 86`
- **Live AST Footprint**: `10` Graphify symbol nodes, `143` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor___init___py["__init__.py (4)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (4)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (3)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
    UP_engine_coupled_RedNoteSlotOverlay_py["RedNoteSlotOverlay.py (3)"]
    UP_engine_export_ScoreXMLAssembler_py["ScoreXMLAssembler.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (16)"]
    DN_engine_conductor_GridViterbiDP_py["GridViterbiDP.py (9)"]
    DN_engine_Config_py["Config.py (4)"]
    DN_engine_conductor_VoiceSlotCleaner_py["VoiceSlotCleaner.py (4)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (3)"]
  end
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_conductor___init___py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_coupled_RedNoteSlotOverlay_py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_export_ScoreXMLAssembler_py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_PipelineRMSExport_py --> OW_engine_conductor_RhythmQuantizer_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_Schema_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_conductor_GridViterbiDP_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_Config_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_conductor_VoiceSlotCleaner_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_structure_BeatTracker_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/__init__.py` | `4` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `4` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineRMSExport.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/export/ScoreXMLAssembler.py` | `3` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/MusicXMLWriter.py` | `1` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `16` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/conductor/GridViterbiDP.py` | `9` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/Config.py` | `4` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/conductor/VoiceSlotCleaner.py` | `4` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/structure/BeatTracker.py` | `3` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_rhythm_quantizer.py` | `6` |
| `tests/test_s09_5a_forensic_repairs.py` | `4` |
| `tests/test_s09_urtext_dual_output.py` | `4` |
| `tests/test_sprint6_zero_loss_quantizer.py` | `4` |
| `tests/test_all_features_and_byok_isolated.py` | `3` |
| `tests/test_gate3_quantizer_engraving.py` | `3` |
| `tests/test_gate4_piano_e2e.py` | `3` |
| `tests/test_gate5_neural_orchestra.py` | `3` |
| `tests/test_sprint1_routing_and_raw_anchors.py` | `3` |
| `tests/test_transition_step2_forensic_fixes.py` | `3` |
| `tests/test_transition_step3_sphere_and_musescore_adapter.py` | `3` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `3` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/RhythmQuantizer.py` | `engine.conductor.RhythmQuantizer` | `301` | `14` | `C32` | `143` | `0` | `1` | `2` / `6` |

### `engine/conductor/RhythmQuantizer.py`

#### Classes & Complete Data Contracts

##### `BarlineSegment` (`L54`)

| Field | Type | Default |
|---|---|---|
| `measureIndex` | `int` | `-` |
| `startDiv` | `int` | `-` |
| `endDiv` | `int` | `-` |
| `midiPitch` | `int` | `-` |
| `tiedFromPrev` | `bool` | `-` |
| `tiedToNext` | `bool` | `-` |
| `dynamic` | `str` | `-` |
| `articulation` | `str` | `-` |
| `gridName` | `GridName` | `-` |
| `velocity` | `int` | `80` |
| `isAdvisoryRedNote` | `bool` | `False` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_computeTotalBeats` | internal | `L68` | `3` | `(graph, useDynamic, secPerBeat) -> int` | - |
| `_quantizeInstrumentStaff` | internal | `L83` | `9` | `(instNotes, graph, totalBeats, measureDivs, beatsPerMeasure, secPerBeat, useDynamic, sustain...` | - |
| `_pianoHandPriority` | internal | `L141` | `2` | `(sl) -> int` | - |
| `_dedupPianoCrossHandSlots` | internal | `L146` | `5` | `(allSlotPairs) -> list[QuantizedSlot]` | Drop ONLY true simultaneous cross-hand duplicate triggers (<= 25 ms apart). |
| `_fixOneBarBoundaryDynamics` | internal | `L166` | `14` | `(out, idxs, prevIdxs, nextIdxs, measureDivs, earlyLim) -> None` | - |
| `_alignBarBoundarySlotDynamics` | internal | `L191` | `5` | `(slots, measureDivs) -> list[QuantizedSlot]` | Snap quantization boundary-spill slots (<1/4 or >=3/4 bar carrying adjacent-bar dynamic) to bar dynamic. |
| `quantizeGraphDp` | **public** | `L210` | `12` | `(graph, cfg) -> tuple[CandidateNoteGraph, list[GridName]]` | Sprint 6 Zero-Loss Beat-Relative Per-Staff DP Rhythm Quantizer: |
| `splitSlotAcrossBarlines` | **public** | `L264` | `4` | `(slot, measureDivs, totalMeasures) -> list[BarlineSegment]` | Deterministically split any quantized note slot crossing barlines with exact tie flags. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [27. Grid Viterbi DP Quantizer](27-Grid-Viterbi-DP-Quantizer.md) | Next: [29. Voice Slot Cleaner & Chord Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md)
