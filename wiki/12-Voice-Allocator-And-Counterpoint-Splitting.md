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

## Mathematical Formulations & Symmetrical Counterpoint + Pedal-Bass Allocation

`VoiceAllocator.py` separates **true polyphonic counterpoint** into `voice = 2` while preventing false V2 collisions on homophonic chords and moving single-voice melodies. Bar boundaries strictly consume **`BarGridSSOT.canonicalBarBoundsFromGraph` (`P4D-08`)**.

- **Homophonic Chord vs Contrapuntal Split**: Simultaneous notes share Voice 1 when onsets and offsets match within tolerance `tau`, while a mid-sustain entry or sustained pedal bass under a moving upper line promotes cleanly to Voice 2:

$$
\text{sameChord}(i, j) \iff |t_{\text{on}}^{(i)} - t_{\text{on}}^{(j)}| \le \tau \;\land\; |t_{\text{off}}^{(i)} - t_{\text{off}}^{(j)}| \le \tau
$$

- **Symmetrical Moving-Upper + Restrike Veto & Beat-Relative LH Pedal Polyphony (`P4D-19`)**: Suppresses false RH Voice-2 collisions when an upper line moves cleanly against a restrike, while enabling genuine polyphonic LH pedal basses when duration and pitch separation satisfy beat-relative bounds:

$$
d_{\text{ped}} \ge \max(0.70\,\text{s},\; 1.75 \cdot \text{spb}), \qquad \Delta p_{\text{gap}} \ge 5\text{ semitones}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1: Calibration & Oracle**
- **Owned Tree Nodes**: `1` module(s) (`VoiceAllocator.py`)
- **Graphify Community Membership**: `Community 54`, `Community 77`, `Community 92`, `Community 184`, `Community 191`
- **Live AST Footprint**: `32` Graphify symbol nodes, `253` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_ropetree_RopeCoordinator_py["RopeCoordinator.py (4)"]
    UP_engine_synthesis_ArticulationFSM_py["ArticulationFSM.py (3)"]
    UP_engine_calibration_DeTailStore_py["DeTailStore.py (2)"]
    UP_engine_calibration___init___py["__init__.py (2)"]
    UP_engine_spectral_CQTNMF_py["CQTNMF.py (2)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_calibration_VoiceAllocator_py["VoiceAllocator.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (26)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (5)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (2)"]
    DN_engine_conductor_ChordClusterSSOT_py["ChordClusterSSOT.py (2)"]
  end
  UP_engine_ropetree_RopeCoordinator_py --> OW_engine_calibration_VoiceAllocator_py
  UP_engine_synthesis_ArticulationFSM_py --> OW_engine_calibration_VoiceAllocator_py
  UP_engine_spectral_CQTNMF_py --> OW_engine_calibration_VoiceAllocator_py
  UP_engine_calibration___init___py --> OW_engine_calibration_VoiceAllocator_py
  UP_engine_calibration_DeTailStore_py --> OW_engine_calibration_VoiceAllocator_py
  OW_engine_calibration_VoiceAllocator_py --> DN_engine_Schema_py
  OW_engine_calibration_VoiceAllocator_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_calibration_VoiceAllocator_py --> DN_engine_conductor_ChordClusterSSOT_py
  OW_engine_calibration_VoiceAllocator_py --> DN_engine_calibration_DeTailStore_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ropetree/RopeCoordinator.py` | `4` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/synthesis/ArticulationFSM.py` | `3` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/calibration/DeTailStore.py` | `2` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/__init__.py` | `2` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/spectral/CQTNMF.py` | `2` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `26` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BarGridSSOT.py` | `5` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/calibration/DeTailStore.py` | `2` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/conductor/ChordClusterSSOT.py` | `2` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_voice_allocator.py` | `19` |
| `tests/test_cp4c_multivoice_l3_unit.py` | `5` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `3` |
| `tests/test_cp4d_w2_rhythm_structure.py` | `3` |
| `tests/test_cp4d_w5_harmony_engraving_biomechanics.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_w2_chord_ssot_and_grid_cascade.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/VoiceAllocator.py` | `engine.calibration.VoiceAllocator` | `533` | `13` | `C92` | `253` | `1` | `0` | `1` / `30` |

### `engine/calibration/VoiceAllocator.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LH_TOKEN_RE` | `L15` | `re.compile('[^a-z0-9]+')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_clusterChordOnsets` | internal | `L18` | `1` | `(instNotes, chordWindowSec) -> list[list[NoteEvent]]` | Group simultaneous or near-simultaneous onsets into chord clusters via `ChordClusterSSOT`. |
| `_partitionCluster` | internal | `L28` | `3` | `(cluster, primaryIdx) -> tuple[list[NoteEvent], list[NoteEvent]]` | - |
| `_collectContiguousSustainedIndices` | internal | `L36` | `4` | `(cluster, orderedIndices, refDur) -> set[int]` | Collect a contiguous prefix of indices whose duration exceeds `refDur` by >= 0.50s and >= 2.5x. |
| `_clusterOrnamentIds` | internal | `L52` | `3` | `(cluster) -> set[str]` | - |
| `_splitClusterPedalNotes` | internal | `L56` | `10` | `(cluster) -> tuple[list[NoteEvent], list[NoteEvent]] \| None` | Detect a simultaneous/rolled cluster mixing two distinct duration tiers: |
| `_localSpbAt` | internal | `L89` | `6` | `(tSec, beatTimesSec, tempoBpm) -> float \| None` | - |
| `_isTrueCounterpointEntry` | internal | `L103` | `5` | `(cOnset, cMaxPitch, v1Onset, v1Offset, v1MinPitch, localSpb) -> bool` | Return True when Voice 1 holds a genuinely long sustained note while an independent inner/bass voice moves. |
| `_isLeftHandStaff` | internal | `L131` | `10` | `(instrumentId) -> bool` | - |
| `_resolveEffectiveChordWindow` | internal | `L140` | `6` | `(chordWindowSec, tempoBpm) -> float` | - |
| `_pianoLhPedalHasMovingUpperVoice` | internal | `L151` | `12` | `(clusters, cIdx, pedalNotes, tempoBpm) -> bool` | Split a left-hand pedal into Voice 2 when it holds under >= 2 moving upper attacks (Waltz 3/4 & 4/4). |
| `_pianoLhUpperHasMovingLowerVoice` | internal | `L179` | `13` | `(clusters, cIdx, upperNotes, tempoBpm) -> bool` | Split a left-hand upper held note only when >= 2 independent lower attacks move beneath it. |
| `_appendClusterVoice` | internal | `L205` | `2` | `(assigned, notes, voice) -> None` | - |
| `_updateV1State` | internal | `L210` | `3` | `(cOnset, cOffset, cMinPitch, v1Onset, v1Offset, v1MinPitch) -> tuple[float, float, int]` | Update Voice 1 envelope without letting a shorter overlapping note clobber a held v1Offset. |
| `_clusterBounds` | internal | `L227` | `5` | `(notes) -> tuple[float, float, int, int]` | Return (meanOnset, maxOffset >= meanOnset+0.03, minPitch, maxPitch) for a non-empty note group. |
| `_validateTimingParams` | internal | `L236` | `5` | `(chordWindowSec, overlapToleranceSec) -> None` | - |
| `_hasPitchRestrikeBeforeEnd` | internal | `L243` | `7` | `(clusters, cIdx, heldNotes) -> bool` | - |
| `_rhPedalHasMovingUpperVoice` | internal | `L257` | `7` | `(clusters, cIdx, lowerCand) -> bool` | - |
| `_canSplitRhCluster` | internal | `L274` | `9` | `(clusters, cIdx, upperCand, lowerCand, maxUpperDur, maxLowerDur, tempoBpm) -> bool` | - |
| `_canSplitCluster` | internal | `L289` | `11` | `(clusters, cIdx, pedalSplit, instrumentId, v2Offset, overlapToleranceSec, tempoBpm) -> tuple...` | - |
| `_partitionAdvisoryNotes` | internal | `L314` | `5` | `(instNotes) -> tuple[list[NoteEvent], list[NoteEvent]]` | - |
| `_buildBarSpansFromBeats` | internal | `L327` | `11` | `(beatTimesSec, beatsPerBar, barBounds, tempoBpm) -> list[tuple[float, float]]` | - |
| `_barHasPrimaryVoice` | internal | `L351` | `6` | `(assigned, b0, b1) -> bool` | - |
| `_collectBarV2PromotionIndices` | internal | `L358` | `5` | `(assigned, b0, b1) -> set[int]` | - |
| `_promoteVoicesToPrimary` | internal | `L366` | `6` | `(assigned, indices) -> list[NoteEvent]` | - |
| `_ensureNonEmptyPrimaryVoice` | internal | `L372` | `11` | `(assigned, beatTimesSec, beatsPerBar, barBounds, tempoBpm) -> list[NoteEvent]` | - |
| `_resolveLockedOrnamentVoice` | internal | `L392` | `3` | `(cluster, ornamentVoice) -> int \| None` | - |
| `_recordOrnamentVoices` | internal | `L399` | `4` | `(ornamentVoice, notes, voice, overwrite) -> None` | - |
| `_selectUnsplitClusterVoice` | internal | `L405` | `9` | `(clusters, cIdx, cluster, cOnset, cMaxPitch, lockedVoice, isLhStaff, v2Offset, overlapTolera...` | - |
| `_assignValidatedInstrumentVoices` | internal | `L422` | `10` | `(instNotes, effChordWindow, instrumentId, overlapToleranceSec, tempoBpm, beatTimesSec, beats...` | Core single-instrument voice allocator assuming timing params are pre-validated. |
| `_assignInstrumentVoices` | internal | `L495` | `1` | `(instNotes, chordWindowSec, instrumentId, overlapToleranceSec, tempoBpm, beatTimesSec, beats...` | Assign Voice 1 / Voice 2 across sorted clusters of a single instrument without in-place mutation. |
| `assignDuplicateTailVoices` | **public** | `L509` | `6` | `(notes, store, presetName, overlapToleranceSec, chordWindowSec, tempoBpm, beatTimesSec, beat...` | Tempo-aware, chord-preserving Voice 1 / Voice 2 splitter returning notes in chronological order. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [11. DeTailStore & Multi-Dynamic Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) | Next: [13. Silence Segmentation & Meter Tempo](13-Silence-Segmentation-And-Meter-Tempo.md)
