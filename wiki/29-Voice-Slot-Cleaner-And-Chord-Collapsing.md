# 29. Voice Slot Cleaner & Chord Collapsing

> Simultaneous chord snapping, micro-overlap trimming, and multi-voice slot hygiene in `VoiceSlotCleaner.py` and `ChordSlotHelpers.py`.

## Clean Engraving from Dense Neural Chords

Human pianists roll chords slightly (`15-40 ms` spread between thumb and fifth finger) and overlap legato releases. Without post-quantization slot hygiene, rolled chord notes land on adjacent 32nd-note slots and shatter clean block chords into unreadable tied fragments.

## Two-Module Decomposition

To maintain strict McCabe CC `<= 15`, slot cleaning is decomposed into:

1. **`engine/conductor/ChordSlotHelpers.py`**:
   - Clusters near-simultaneous quantized onsets within chord snapping tolerances.
   - Aligns simultaneous chord attacks to a shared `startDiv` and reconciles mismatched micro-tails while protecting distinct contrapuntal voices.
   - Deduplicates identical `(instrumentId, voice, midiPitch, startDiv)` collisions by retaining the stronger/longer note.
2. **`engine/conductor/VoiceSlotCleaner.py`**:
   - Enforces non-overlapping monotonic timelines within each `(instrumentId, voice)` stream.
   - Trims subtle legato tails cleanly before the next attack on the same voice without shortening staccato notes or deleting short ornament notes.

## Mathematical Formulations & Non-Overlapping Voice Slot Invariant

`VoiceSlotCleaner.py` and `ChordSlotHelpers.py` guarantee **strict temporal monotonicity** within every `(partId, staff, voice)` stream. For consecutive chord slots `C_r` and `C_{r+1}` in the same voice:

$$
\text{startDiv}(C_r) + \text{durDiv}(C_r) \le \text{startDiv}(C_{r+1}) \quad \forall r
$$

- **Chord Collapsing**: Simultaneous notes sharing `(staff, voice, startDiv, durDiv)` merge into a single **chord slot** (`isChord = True` on secondary notes), preventing corrupt MusicXML `<backup>` cursor drift.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `2` module(s) (`ChordSlotHelpers.py, VoiceSlotCleaner.py`)
- **Graphify Community Membership**: `Community 0`, `Community 84`
- **Live AST Footprint**: `37` Graphify symbol nodes, `243` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_ChordSlotHelpers_py["ChordSlotHelpers.py"]
    OW_engine_conductor_VoiceSlotCleaner_py["VoiceSlotCleaner.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (18)"]
    DN_engine_conductor_GridViterbiDP_py["GridViterbiDP.py (10)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (8)"]
  end
  OW_engine_conductor_VoiceSlotCleaner_py --> OW_engine_conductor_ChordSlotHelpers_py
  OW_engine_conductor_ChordSlotHelpers_py --> DN_engine_Schema_py
  OW_engine_conductor_ChordSlotHelpers_py --> DN_engine_conductor_GridViterbiDP_py
  OW_engine_conductor_ChordSlotHelpers_py --> DN_engine_structure_BeatTracker_py
  UP_engine_conductor_RhythmQuantizer_py --> OW_engine_conductor_VoiceSlotCleaner_py
  OW_engine_conductor_VoiceSlotCleaner_py --> DN_engine_Schema_py
  OW_engine_conductor_VoiceSlotCleaner_py --> DN_engine_conductor_GridViterbiDP_py
  OW_engine_conductor_VoiceSlotCleaner_py --> DN_engine_structure_BeatTracker_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/RhythmQuantizer.py` | `4` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `18` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/conductor/GridViterbiDP.py` | `10` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/structure/BeatTracker.py` | `8` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |

### Verifying Test Suites (`tests/`)

- **Indirectly verified**: exercised via end-to-end pipeline suites (`test_export_roundtrip.py`, `test_stage3b_heatmap_and_ensemble.py`, `test_wp1_stateless_dual_sphere.py`).

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/ChordSlotHelpers.py` | `engine.conductor.ChordSlotHelpers` | `449` | `13` | `C0` | `139` | `0` | `0` | `0` / `20` |
| `engine/conductor/VoiceSlotCleaner.py` | `engine.conductor.VoiceSlotCleaner` | `356` | `13` | `C84` | `104` | `3` | `0` | `0` / `15` |

### `engine/conductor/ChordSlotHelpers.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isTightStepwiseScalePair` | internal | `L18` | `6` | `(curCluster, nextItem, pNext, dt, minDp) -> bool` | - |
| `_isFastShortMelodicPair` | internal | `L32` | `5` | `(curCluster, nextItem, dt, minDp) -> bool` | - |
| `_shouldMergeIntoChord` | internal | `L45` | `7` | `(curCluster, nextItem) -> bool` | Adaptive pitch-motion-aware chord window preserving rapid stepwise runs and repeated pitches. |
| `_bucketClustersByBeat` | internal | `L61` | `3` | `(clusters, nBeats, beatTimesSec, tempoBpm, beatsPerMeasure) -> tuple[list[float], dict[int,...` | - |
| `_leftAlignLeadingSextupletBeat` | internal | `L86` | `9` | `(aligned, cIndices, clBeats, bIdx) -> None` | Left-align 5-attack 1/24 beats when slot @0 is empty and first attack is <= 0.22 beat late. |
| `_alignEqualCardinalityBeatClusters` | internal | `L113` | `13` | `(clusters, beatGrids, beatTimesSec, tempoBpm, beatsPerMeasure) -> list[list[_RawSlot]]` | Snap exact-cardinality sextuplet/triplet/32nd beats onto exact equal slots. |
| `_localSpb` | internal | `L147` | `2` | `(absDiv, bts, spbFallback) -> float` | - |
| `_activeSustainEndSec` | internal | `L154` | `6` | `(t0, pedSpans) -> float \| None` | - |
| `_groupOnsetClusters` | internal | `L164` | `3` | `(rawSlots) -> list[list[_RawSlot]]` | - |
| `_guardBarlineScaleSpillover` | internal | `L177` | `12` | `(cl, anchor, sDiv, gName, chords, measureDivs, beatGrids, bts, tempoBpm) -> tuple[int, GridN...` | Keep rapid stepwise scale notes whose true raw onset precedes a barline inside their measure. |
| `_dedupClusterByPitch` | internal | `L208` | `9` | `(cl, sDiv, gName, beatGrids) -> list[_ChordSlot]` | - |
| `_isFastStepwisePair` | internal | `L237` | `13` | `(prevNotes, notesU, dtSep) -> bool` | - |
| `_isSequentialCollision` | internal | `L252` | `9` | `(prevNotes, notesU) -> tuple[bool, float]` | - |
| `_findRapidRunStart` | internal | `L269` | `6` | `(chords, rawBarStart) -> int` | - |
| `_isBar124Consensus` | internal | `L281` | `3` | `(beatGrids, rawBarIdx, bpbInt, lastBiBar) -> bool` | - |
| `_packRunIntoBar` | internal | `L286` | `9` | `(chords, runStart, rawBarStart, rawBarEnd, notesU, step, gridName, beatGrids) -> bool` | - |
| `_tryPackTrailing32ndRun` | internal | `L322` | `10` | `(chords, candS, prevS, prevStep, curTMin, notesU, measureDivs, beatGrids, bts, tempoBpm, spb...` | In-Bar Cadenza/Scale Anti-Spillover Guard: pack trailing rapid runs cleanly inside their bar. |
| `_mergeSimultaneousCollision` | internal | `L360` | `8` | `(chords, prevS, prevE, prevG, prevNotes, prevStep, eDiv, notesU, beatGrids) -> None` | - |
| `_appendResolvedGroup` | internal | `L392` | `7` | `(chords, sDiv, eDiv, gName, notesU, measureDivs, beatGrids, bts, tempoBpm, spbFallback) -> None` | - |
| `_collapseClustersToChords` | internal | `L430` | `3` | `(clusters, measureDivs, beatGrids, bts, tempoBpm, spbFallback) -> list[_ChordSlot]` | - |

### `engine/conductor/VoiceSlotCleaner.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_CLEAN_DUR_DIVS` | `L25` | `(4, 6, 8, 12, 16, 18, 24, 36, 48, 72, 96)` |
| `_BEAT_METRIC_FILL_DIVS` | `L26` | `(96, 72, 48, 36, 24, 18, 12)` |
| `_HALFBEAT_METRIC_FILL_DIVS` | `L27` | `(24, 18, 12)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_roundIsolatedDuration` | internal | `L30` | `6` | `(durDivs, gridStep) -> int` | Round an isolated/phrase-end note duration to a clean readable standard value. |
| `_computeChordRawDurDivs` | internal | `L44` | `4` | `(notesU, sDiv, bts, spbFallback) -> tuple[float, float, float]` | - |
| `_isSextupletMicroBridge` | internal | `L61` | `6` | `(step, gap, spanToNext, isPedaled, rawDivs, bridgeCrossesBarline) -> bool` | - |
| `_canBridgeMicroGap` | internal | `L78` | `11` | `(eDiv, nxtS, gap, spanToNext, step, rawDivs, isPedaled, bridgeCrossesBarline, rawCrossesBarl...` | - |
| `_canBridgeAlignedBeatGap` | internal | `L98` | `13` | `(sDiv, eDiv, nxtS, gap, spanToNext, rawDivs, isPedaled) -> bool` | - |
| `_bridgeDurationToNext` | internal | `L126` | `8` | `(sDiv, eDiv, nxtS, step, rawDivs, isPedaled, mEndStart, rawCrossesBarline, beatGrids) -> tup...` | - |
| `_mapSecToAbsDiv` | internal | `L157` | `2` | `(tSec, bts, spbFallback) -> int` | - |
| `_pedCoversSlot` | internal | `L166` | `6` | `(sDiv, slotCap, avail, pedEndDiv) -> bool` | - |
| `_pedaledFillAvailDivs` | internal | `L177` | `7` | `(sDiv, nxtS, mEndStart, pedEndDiv, localSpb, rDurSec) -> int` | - |
| `_isStaccatoFillBlocked` | internal | `L194` | `6` | `(sDiv, nxtS, mEndStart, pedEndDiv, notesU) -> bool` | - |
| `_fillPedaledMetricDuration` | internal | `L208` | `9` | `(sDiv, nxtS, mEndStart, pedEndDiv, localSpb, rDurSec, notesU) -> int \| None` | Fill pedaled or slow-Lento sustained slots strictly on QuantizedSlot.endDiv without crossing barlines. |
| `_computeRawDurationCapDivs` | internal | `L229` | `7` | `(sDiv, curDur, step, rawDivs, isPedaled) -> int` | - |
| `_applyPedaledDurationCap` | internal | `L245` | `9` | `(sDiv, eDiv, step, rawDivs, rDurSec, isPedaled) -> int` | Sprint 6 Raw-Duration Cap preventing unpedaled short strikes from stretching into drones. |
| `_cleanSingleChordSlot` | internal | `L265` | `13` | `(sDiv, eDiv, gName, notesU, nxtS, measureDivs, beatGrids, bts, pedSpans, spbFallback) -> lis...` | - |
| `_cleanVoiceSlots` | internal | `L326` | `6` | `(rawSlots, measureDivs, beatGrids, beatTimesSec, tempoBpm, sustainSpansSec) -> list[tuple[Qu...` | Sprint 6 Zero-Loss Engraving & Strict Raw-Duration Cap Pass for one `(instrumentId, voice)`. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [28. Rhythm Quantizer & Tie Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) | Next: [30. Standard Meter Beaming Rules](30-Standard-Meter-Beaming-Rules.md)
