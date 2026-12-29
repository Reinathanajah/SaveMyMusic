# 29. Voice Slot Cleaner, Gould Staccato Conservation & Chord Collapsing

> Four-module post-quantization slot hygiene stack: `ChordClusterMerger.py`, `ChordSlotHelpers.py`, `VoiceSlotCleaner.py`, and `VoiceSlotFillHelpers.py`.

## Four-Module Decomposition

1. **`engine/conductor/ChordClusterMerger.py`**: Merges simultaneous rolled chords while applying beat-relative fast-run un-chording (`dt > 0.30 * slotDur` in runs `>= 4` attacks/beat, `P4D-15`) and equal-cardinality beat cluster alignment. *(Note: `PRE_GPU_B.md` `BUG-4` / `RC-A` tracks replacing static chord IOI thresholds with the unified `B-H1 ChordAtomicityHead`.)*
2. **`engine/conductor/ChordSlotHelpers.py`**: Groups onset clusters, deduplicates same-pitch collisions, guards barline scale spillover (`_guardBarlineScaleSpillover`), and detects fast-slot collisions.
3. **`engine/conductor/VoiceSlotCleaner.py`**: Enforces monotonic non-overlapping voice timelines, cleans sextuplet micro-bridges, and applies Baroque DNA pedal-fill suppression (`_baroquePedalFillSuppression`, `P4D-21`).
4. **`engine/conductor/VoiceSlotFillHelpers.py`**: Implements **Gould Beat-Unit Staccato Conservation (`_applyGouldBeatUnitStaccatoPass`, `P4D-14`)** turning isolated `pos % 24 == 0, dur <= 12` notes into clean staccato quarter notes (`dur = 24`) and conserving tuplet metric families under sustain pedal fill.

## Mathematical Formulations & Gould Beat-Unit Staccato Conservation + Fast-Run Un-Chording

`VoiceSlotCleaner.py`, `VoiceSlotFillHelpers.py`, `ChordSlotHelpers.py`, and `ChordClusterMerger.py` guarantee strict voice monotonicity (`startDiv(C_r) + durDiv(C_r) <= startDiv(C_{r+1})`) and Gould-readable note durations:

- **Gould Beat-Unit Staccato Conservation (`VoiceSlotFillHelpers._applyGouldBeatUnitStaccatoPass`, `P4D-14`)**: Following Elaine Gould (*Behind Bars*, p. 117), an isolated downbeat/on-beat note (`pos % 24 == 0`, `dur <= 12` divs, with no subsequent note before the next beat/barline) is engraved as a **quarter note staccato (`dur = 24`, `articulation = "staccato"`)** rather than choppy `16th + 16th-rest + 8th-rest`:

$$
\big(\text{pos} \bmod 24 = 0\big) \;\land\; \big(\text{dur} \le 12\big) \;\land\; \big(\text{nextPos} \ge \text{pos} + 24\big) \implies (\text{dur} \leftarrow 24,\; \text{art} \leftarrow \texttt{staccato})
$$

- **Baroque DNA Pedal-Fill Suppression (`VoiceSlotCleaner._baroquePedalFillSuppression`, `P4D-21`)**: Suppresses Romantic sustain-pedal metric fill proportionally to `baroqueDnaWeight` (`0.0` when `alphaBar < 0.15`), preserving crisp Bach detachments.
- **Beat-Relative Fast-Run Un-Chording (`ChordClusterMerger.py`, `P4D-15`)**: Inside dense melodic runs (`>= 4` attacks/beat), refuses to crush 2 distinct pitches into a vertical chord when `dt > 0.30 * slotDur`. *(Note: `PRE_GPU_B.md` `BUG-4` / `RC-A` tracks replacing all 20 heuristic chord windows with the unified `B-H1 ChordAtomicityHead`.)*

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `4` module(s) (`ChordClusterMerger.py, ChordSlotHelpers.py, VoiceSlotCleaner.py, VoiceSlotFillHelpers.py`)
- **Graphify Community Membership**: `Community 23`, `Community 42`, `Community 76`, `Community 124`
- **Live AST Footprint**: `75` Graphify symbol nodes, `596` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_ChordClusterMerger_py["ChordClusterMerger.py"]
    OW_engine_conductor_ChordSlotHelpers_py["ChordSlotHelpers.py"]
    OW_engine_conductor_VoiceSlotCleaner_py["VoiceSlotCleaner.py"]
    OW_engine_conductor_VoiceSlotFillHelpers_py["VoiceSlotFillHelpers.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (31)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (11)"]
    DN_engine_conductor_GridViterbiDP_py["GridViterbiDP.py (10)"]
    DN_engine_conductor_GridGateRules_py["GridGateRules.py (1)"]
  end
  OW_engine_conductor_ChordSlotHelpers_py --> OW_engine_conductor_ChordClusterMerger_py
  OW_engine_conductor_ChordClusterMerger_py --> DN_engine_Schema_py
  OW_engine_conductor_ChordClusterMerger_py --> DN_engine_structure_BeatTracker_py
  OW_engine_conductor_ChordClusterMerger_py --> DN_engine_conductor_GridGateRules_py
  OW_engine_conductor_VoiceSlotCleaner_py --> OW_engine_conductor_ChordSlotHelpers_py
  OW_engine_conductor_ChordSlotHelpers_py --> DN_engine_Schema_py
  OW_engine_conductor_ChordSlotHelpers_py --> DN_engine_conductor_GridViterbiDP_py
  OW_engine_conductor_ChordSlotHelpers_py --> DN_engine_structure_BeatTracker_py
  UP_engine_conductor_RhythmQuantizer_py --> OW_engine_conductor_VoiceSlotCleaner_py
  OW_engine_conductor_VoiceSlotCleaner_py --> DN_engine_Schema_py
  OW_engine_conductor_VoiceSlotCleaner_py --> DN_engine_structure_BeatTracker_py
  OW_engine_conductor_VoiceSlotCleaner_py --> DN_engine_conductor_GridViterbiDP_py
  OW_engine_conductor_VoiceSlotCleaner_py --> OW_engine_conductor_VoiceSlotFillHelpers_py
  OW_engine_conductor_VoiceSlotFillHelpers_py --> DN_engine_Schema_py
  OW_engine_conductor_VoiceSlotFillHelpers_py --> DN_engine_conductor_GridViterbiDP_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/conductor/RhythmQuantizer.py` | `4` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `31` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BeatTracker.py` | `11` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/conductor/GridViterbiDP.py` | `10` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/conductor/GridGateRules.py` | `1` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_chord_slot_helpers_unit.py` | `27` |
| `tests/test_voice_slot_cleaner_unit.py` | `21` |
| `tests/test_cp4d_w4_rhythm_quantization_flow.py` | `12` |
| `tests/test_cp4d_w8_tuplet_unchord_and_acl_hairpin.py` | `11` |
| `tests/test_pre_t5b_blok1_blok2.py` | `11` |
| `tests/test_cp4d_w7a_rhythm_cadenza_unchord.py` | `10` |
| `tests/test_cp4d_6_5b_rhythm_anatomy_downbeat.py` | `5` |
| `tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py` | `3` |
| `tests/test_cp5_1_cpu_polish.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/ChordClusterMerger.py` | `engine.conductor.ChordClusterMerger` | `342` | `13` | `C76` | `138` | `0` | `0` | `0` / `18` |
| `engine/conductor/ChordSlotHelpers.py` | `engine.conductor.ChordSlotHelpers` | `528` | `14` | `C23` | `211` | `0` | `0` | `0` / `21` |
| `engine/conductor/VoiceSlotCleaner.py` | `engine.conductor.VoiceSlotCleaner` | `459` | `15` | `C124` | `166` | `4` | `0` | `0` / `19` |
| `engine/conductor/VoiceSlotFillHelpers.py` | `engine.conductor.VoiceSlotFillHelpers` | `251` | `14` | `C124` | `81` | `4` | `0` | `0` / `13` |

### `engine/conductor/ChordClusterMerger.py`

> Pitch-motion-aware chord clustering, fast-run un-chording, and equal-cardinality beat alignment.

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isTightStepwiseScalePair` | internal | `L14` | `9` | `(curCluster, nextItem, pNext, dt, minDp, localMedIoi) -> bool` | - |
| `_isFastShortMelodicPair` | internal | `L31` | `5` | `(curCluster, nextItem, dt, minDp) -> bool` | - |
| `_isBlockedByFastLocalIoi` | internal | `L44` | `3` | `(curCluster, dt, localMedIoi) -> bool` | - |
| `_isSustainedStepwiseChord` | internal | `L50` | `10` | `(curCluster, nextItem, dt, minDp, localMedIoi) -> bool` | - |
| `_shouldMergeIntoChord` | internal | `L63` | `8` | `(curCluster, nextItem, localMedIoi) -> bool` | Adaptive pitch-motion-aware chord window with beat-relative fast-run un-chording (`dt > 0.30 * slotDur`). |
| `_localMedianIoiSec` | internal | `L81` | `5` | `(rawSlots, idx) -> float \| None` | - |
| `_canAbsorbInteriorLateTone` | internal | `L94` | `11` | `(prevCl, curItem, nextCl) -> bool` | - |
| `_absorbInteriorLateChordTones` | internal | `L115` | `6` | `(clusters) -> list[list[_RawSlot]]` | - |
| `_bucketClustersByBeat` | internal | `L130` | `5` | `(clusters, nBeats, beatTimesSec, tempoBpm) -> tuple[list[float], dict[int, list[int]]]` | - |
| `_leftAlignLeadingSextupletBeat` | internal | `L153` | `10` | `(aligned, cIndices, clBeats, bIdx, prevBeatDense) -> None` | Left-align 4-5 attack 1/24 beats when slot @0 is empty (up to f0 <= 0.34 after dense beat). |
| `_isUniformSubdivisionBeat` | internal | `L183` | `9` | `(cIndices, clBeats, bIdx, kReq) -> bool` | Offset-centered uniformity check with 1.65x gap-collapse veto protecting syncopation & echoes. |
| `_isShiftedUniformSextuplet` | internal | `L203` | `10` | `(cIndices, clBeats, bIdx) -> bool` | - |
| `_snapBeatClustersToSlots` | internal | `L220` | `4` | `(aligned, cIndices, bIdx, step, gName) -> None` | - |
| `_alignEqualCardinalityBeatClusters` | internal | `L237` | `13` | `(clusters, beatGrids, beatTimesSec, tempoBpm, beatsPerMeasure) -> list[list[_RawSlot]]` | Snap exact-cardinality sextuplet/triplet/32nd/16th beats onto exact equal slots. |
| `_findInBeatFreeLeftPackStart` | internal | `L271` | `9` | `(chords, beatStart, step, endIdx) -> int` | - |
| `_leftPackBeatSuffix` | internal | `L286` | `3` | `(chords, runStart, endIdx, step, gridName) -> None` | - |
| `_mergeNotesByPitchKeepLoudest` | internal | `L300` | `6` | `(baseNotes, extraNotes) -> list[NoteEvent]` | - |
| `_applySpilledTailPlacement` | internal | `L309` | `10` | `(chords, prevS, prevBp, targetBeat, prevBeatG, prevStep, prevNotes, clampedE, gName, notesU,...` | - |

### `engine/conductor/ChordSlotHelpers.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_localSpb` | internal | `L33` | `6` | `(absDiv, bts, spbFallback) -> float` | - |
| `_activeSustainEndSec` | internal | `L45` | `7` | `(t0, pedSpans, offsetSec) -> float \| None` | Return latest sustain pedal release active before/at note release (no +160ms future lookahead). |
| `_groupOnsetClusters` | internal | `L64` | `4` | `(rawSlots) -> list[list[_RawSlot]]` | - |
| `_interpBarTimeSec` | internal | `L80` | `5` | `(bts, beatPos) -> float \| None` | - |
| `_guardBarlineScaleSpillover` | internal | `L92` | `13` | `(cl, anchor, sDiv, gName, chords, measureDivs, beatGrids, bts, tempoBpm) -> tuple[int, GridN...` | Keep rapid stepwise scale notes whose true raw onset precedes a barline inside their exact measure. |
| `_dedupClusterByPitch` | internal | `L123` | `8` | `(cl, sDiv, gName, beatGrids) -> list[_ChordSlot]` | - |
| `_isFastStepwisePair` | internal | `L146` | `13` | `(prevNotes, notesU, dtSep) -> bool` | - |
| `_isFastSlotCollision` | internal | `L161` | `6` | `(prevNotes, notesU, dtSep, slotDurSec) -> bool` | - |
| `_isSequentialCollision` | internal | `L175` | `14` | `(prevNotes, notesU, slotDurSec) -> tuple[bool, float]` | - |
| `_findRapidRunStart` | internal | `L200` | `6` | `(chords, rawBarStart) -> int` | - |
| `_isBar124Consensus` | internal | `L212` | `3` | `(beatGrids, barStartBi, lastBiBar) -> bool` | - |
| `_packRunIntoBar` | internal | `L216` | `9` | `(chords, runStart, rawBarStart, rawBarEnd, notesU, step, gridName, beatGrids, curEndDiv) ->...` | - |
| `_tryPackTrailing32ndRun` | internal | `L255` | `11` | `(chords, candS, prevS, prevStep, curTMin, notesU, measureDivs, beatGrids, bts, tempoBpm, spb...` | In-Bar Cadenza/Scale Anti-Spillover Guard: pack trailing rapid runs cleanly inside their exact bar. |
| `_clampAdvanceStart` | internal | `L297` | `5` | `(prevS, prevStep, eDiv, beatGrids) -> tuple[int, int, GridName]` | Advance a colliding chord strictly past `prevS` while staying within `[0, maxTotalDivs)`. |
| `_mergeSimultaneousCollision` | internal | `L316` | `8` | `(chords, prevS, prevE, prevG, prevNotes, prevStep, eDiv, notesU, beatGrids) -> None` | Zero-loss collision resolver: keeps colliding multi-note chords intact and bounded <= maxTotalDivs. |
| `_spilledTailBeatPos` | internal | `L349` | `10` | `(chords, prevS, prevNotes, notesU, bts, tempoBpm, spbFallback) -> tuple[float, float, float]...` | - |
| `_tryPullSpilledTailBeforeDownbeat` | internal | `L370` | `8` | `(chords, prevS, prevG, prevNotes, eDiv, gName, notesU, measureDivs, beatGrids, bts, tempoBpm...` | - |
| `_resolveCollisionSlotTiming` | internal | `L404` | `7` | `(chords, prevS, prevG, prevStep, allowFastUnchord, bts, spbFallback) -> tuple[bool, int, flo...` | - |
| `_appendResolvedGroup` | internal | `L426` | `10` | `(chords, sDiv, eDiv, gName, notesU, measureDivs, beatGrids, bts, tempoBpm, spbFallback, allo...` | - |
| `_computeBeatClusterCountsAndRem` | internal | `L475` | `5` | `(clusters, beatGrids) -> tuple[dict[int, int], list[int]]` | - |
| `_collapseClustersToChords` | internal | `L499` | `5` | `(clusters, measureDivs, beatGrids, bts, tempoBpm, spbFallback) -> list[_ChordSlot]` | - |

### `engine/conductor/VoiceSlotCleaner.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BINARY_CLEAN_DUR_DIVS` | `L38` | `(3, 6, 12, 18, 24, 36, 48, 72, 96, 120, 144)` |
| `_TUPLET_CLEAN_DUR_DIVS` | `L39` | `(4, 8, 12, 16, 20, 24, 36, 48, 72, 96, 120, 144)` |
| `_CLEAN_DUR_DIVS` | `L40` | `_BINARY_CLEAN_DUR_DIVS` |
| `_BAROQUE_DNA_KEYS` | `L41` | `('bach', 'baroque', 'handel', 'scarlatti', 'vivaldi')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_baroquePedalFillSuppression` | internal | `L44` | `6` | `(softDnaSummary) -> float` | - |
| `_roundIsolatedDuration` | internal | `L54` | `13` | `(durDivs, gridStep) -> int` | Round an isolated/phrase-end note duration to a clean standard value matching `gridStep`'s family. |
| `_computeChordRawDurDivs` | internal | `L73` | `5` | `(notesU, sDiv, bts, spbFallback) -> tuple[float, float, float]` | - |
| `_isSextupletMicroBridge` | internal | `L97` | `11` | `(step, gap, spanToNext, isPedaled, rawDivs, bridgeCrossesBarline) -> bool` | - |
| `_isOffbeat16thCrossBlocked` | internal | `L112` | `10` | `(sDiv, nxtS, gap, spanToNext, step, rawDivs, isPedaled, bridgeCrossesBarline) -> bool` | - |
| `_canBridgeMicroGap` | internal | `L124` | `12` | `(eDiv, nxtS, gap, spanToNext, step, rawDivs, isPedaled, bridgeCrossesBarline, rawCrossesBarl...` | - |
| `_canBridgeAlignedBeatGap` | internal | `L147` | `15` | `(sDiv, eDiv, nxtS, gap, spanToNext, rawDivs, isPedaled, measureDivs, bridgeCrossesBarline) -...` | - |
| `_snapNonBarlineEndDiv` | internal | `L181` | `4` | `(eDiv, mEndStart, measureDivs, beatGrids) -> int` | - |
| `_bridgeDurationToNext` | internal | `L193` | `8` | `(sDiv, eDiv, nxtS, step, rawDivs, isPedaled, mEndStart, rawCrossesBarline, beatGrids, measur...` | - |
| `_mapSecToAbsDiv` | internal | `L227` | `5` | `(tSec, bts, spbFallback) -> int` | - |
| `_normalizeMonotonicChords` | internal | `L238` | `8` | `(chords) -> list[_ChordSlot]` | Guarantee strictly increasing chord start divisions with deduplicated pitches per chord. |
| `_clampSlotEndBound` | internal | `L258` | `6` | `(sDiv, eDiv, step, origNxtS, maxTotalDivs) -> int` | - |
| `_snapBarlineEndDiv` | internal | `L269` | `6` | `(sDiv, eDiv, measureDivs, origNxtS, maxTotalDivs, rawDivs) -> int` | - |
| `_snapTrailingTupletEnd` | internal | `L283` | `10` | `(sDiv, eDiv, origNxtS, mEndStart, maxTotalDivs) -> int` | - |
| `_snapAndBoundEndDiv` | internal | `L297` | `3` | `(sDiv, eDiv, step, origNxtS, mEndStart, maxTotalDivs, rawCrossesBarline, beatGrids, measureD...` | - |
| `_effectivePedaledRawDur` | internal | `L308` | `7` | `(notesU, rDurSec, rawDivs, localSpb, isPedaled) -> tuple[float, float]` | - |
| `_applySlotFillOrCap` | internal | `L327` | `4` | `(sDiv, eDiv, origNxtS, mEndStart, pedEndDiv, localSpb, effDurSec, effRawDivs, notesU, step,...` | - |
| `_cleanSingleChordSlot` | internal | `L348` | `12` | `(sDiv, eDiv, gName, notesU, nxtS, measureDivs, beatGrids, bts, pedSpans, spbFallback, baroqu...` | - |
| `_cleanVoiceSlots` | internal | `L414` | `14` | `(rawSlots, measureDivs, beatGrids, beatTimesSec, tempoBpm, sustainSpansSec, softDnaSummary)...` | Zero-loss engraving, tuplet-family conservation, and Gould beat-unit staccato pass for one voice. |

### `engine/conductor/VoiceSlotFillHelpers.py`

> Pedaled metric-fill, raw-duration cap, and Gould beat-unit staccato conservation helpers for `VoiceSlotCleaner`.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BEAT_METRIC_FILL_DIVS` | `L9` | `(96, 72, 48, 36, 24, 18, 12)` |
| `_TUPLET_BEAT_METRIC_FILL_DIVS` | `L10` | `(96, 72, 48, 36, 24, 16, 12)` |
| `_HALFBEAT_METRIC_FILL_DIVS` | `L11` | `(24, 18, 12)` |
| `_TUPLET_HALFBEAT_METRIC_FILL_DIVS` | `L12` | `(24, 16, 12)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_pedCoversSlot` | internal | `L15` | `7` | `(sDiv, slotCap, avail, pedEndDiv) -> bool` | - |
| `_pedaledFillAvailDivs` | internal | `L22` | `9` | `(sDiv, nxtS, mEndStart, pedEndDiv, localSpb, rDurSec) -> int` | - |
| `_isStaccatoFillBlocked` | internal | `L43` | `2` | `(sDiv, nxtS, mEndStart, pedEndDiv, notesU) -> bool` | - |
| `_selectMetricFillTarget` | internal | `L54` | `10` | `(sDiv, avail, isBeat, curEndDiv, step) -> int \| None` | - |
| `_fillPedaledMetricDuration` | internal | `L73` | `8` | `(sDiv, nxtS, mEndStart, pedEndDiv, localSpb, rDurSec, notesU, curEndDiv, rawCrossesBarline,...` | Extend short pedaled slots to readable metric durations while conserving tuplet family purity. |
| `_computeRawDurationCapDivs` | internal | `L99` | `10` | `(sDiv, curDur, step, rawDivs, isPedaled, measureDivs) -> int` | - |
| `_shouldKeepBridgedAntiChoppy` | internal | `L119` | `12` | `(sDiv, eDiv, capEnd, origNxtS, mEndStart, isStaccato, step) -> bool` | - |
| `_applyPedaledDurationCap` | internal | `L138` | `12` | `(sDiv, eDiv, step, rawDivs, rDurSec, isPedaled, measureDivs, origNxtS, mEndStart, isStaccato...` | Raw-duration cap preventing unpedaled short strikes from stretching into drones while preserving tuplet bridges. |
| `_gouldBinaryOriginTarget` | internal | `L165` | `12` | `(sDiv, curDur, nxtS, beatCap) -> tuple[int, bool] \| None` | - |
| `_gouldTargetAtBeatOrigin` | internal | `L176` | `6` | `(sDiv, curDur, nxtS, beatCap, isBinaryGroup) -> tuple[int, bool] \| None` | - |
| `_gouldTargetAtHalfBeat` | internal | `L185` | `10` | `(sDiv, curDur, nxtS, beatCap, isBinaryGroup) -> tuple[int, bool] \| None` | - |
| `_gouldTargetForBeatStartGroup` | internal | `L197` | `9` | `(sDiv, curEnd, nxtS, measureDivs, maxTotalDivs, isBinaryGroup) -> tuple[int, bool] \| None` | - |
| `_applyGouldBeatUnitStaccatoPass` | internal | `L219` | `14` | `(cleanedSlots, measureDivs, maxTotalDivs) -> list[tuple[QuantizedSlot, float]]` | Gould (Behind Bars p.117) beat-unit staccato conservation eliminating choppy `16th + 16th-rest + 8th-rest`. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [28. Rhythm Quantizer & Tie Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) | Next: [30. Standard Meter Beaming Rules](30-Standard-Meter-Beaming-Rules.md)
