# 28. Rhythm Quantizer, Ornament Promotion & Tie Splitting

> Beat-relative zero-loss quantization & leading-grace attachment (`RhythmQuantizer.py`) paired with higher-order grace, arpeggiate, and cadenza promotion (`OrnamentPromoter.py`).

## Two-Module Rhythmic & Ornament Pipeline

1. **`engine/conductor/OrnamentPromoter.py`**: Promotes structural leading graces (`ornamentId`), wide rolled arpeggiates (`span >= 14 st`, beat-relative `maxTotal = min(0.22, 0.39 * spb)`, `P4D-16`), and free cadenza bars (`_detectCadenzaBars`, populating `graph.ornamentProtectedBars`).
2. **`engine/conductor/RhythmQuantizer.py`**: Converts continuous timestamps onto exact integer divisions (`24` divs/quarter) via `mapTimeToFractionalBeat`, attaches leading graces (`_attachLeadingGraces`, allowing Bar-1 Beat-1 `startDiv >= 0`, tempo-scaled `dt <= min(0.38, 0.72 * localSpb)`, zero silent deletion, `P4D-02`), packs cadenza slots (`_packCadenzaOrnamentSlots`), and enforces zero-note-drop barline tie splitting (`len(quantizedSlots) == len(notes)`).

## Mathematical Formulations & Beat-Relative Ornaments + Zero-Loss Barline Tie Splitting

`RhythmQuantizer.py` and `OrnamentPromoter.py` map continuous note spans onto exact integer divisions (`24` divs/quarter) while promoting structural graces, arpeggiates, and cadenzas without ever dropping notes:

- **Zero-Loss Barline Interval Partitioning**: Every note span `[s_i, e_i]` splits across bar boundaries `M_k = [k D_bar, (k+1) D_bar)` conserving exact total duration (`sum(d_j) == e_i - s_i`) with paired `<tie type="start"/>` / `<tie type="stop"/>`:

$$
[s_i, e_i] = \bigsqcup_{k=k_0}^{k_1} \Big( [s_i, e_i] \cap [k D_{\text{bar}}, (k+1) D_{\text{bar}}) \Big), \qquad \sum_{j} d_j = e_i - s_i
$$

- **Beat-Relative Leading-Grace Attachment (`RhythmQuantizer._attachLeadingGraces`, `P4D-02`)**: Allows `sl.startDiv >= 0` (including Bar-1 Beat-1!), scales attachment tolerance to local tempo `dt <= min(0.38, 0.72 * localSpb)`, allows same-staff fallback, and **never deletes** unattached grace notes (emitting them cleanly as normal short slots; single writer = `OrnamentPromoter -> leadingGraces -> OrnamentXMLBuilder`).
- **Beat-Relative Wide-Roll Arpeggiate & Cadenza Promotion (`OrnamentPromoter.py`, `P4D-16`)**: Detects wide `>= 3`-note rolled chords (`span >= 14 st`, `maxTotal = min(0.22, 0.39 * spb)`, `maxStep = min(0.14, 0.26 * spb)`) and free cadenza bars (`ornamentProtectedBars`).

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `2` module(s) (`OrnamentPromoter.py, RhythmQuantizer.py`)
- **Graphify Community Membership**: `Community 16`, `Community 28`, `Community 61`, `Community 198`
- **Live AST Footprint**: `55` Graphify symbol nodes, `473` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (6)"]
    UP_engine_conductor___init___py["__init__.py (4)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (4)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (3)"]
    UP_engine_coupled_RedNoteSlotOverlay_py["RedNoteSlotOverlay.py (3)"]
    UP_engine_export_ScoreMapBuilder_py["ScoreMapBuilder.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_OrnamentPromoter_py["OrnamentPromoter.py"]
    OW_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (53)"]
    DN_engine_SchemaBase_py["SchemaBase.py (12)"]
    DN_engine_conductor_GridViterbiDP_py["GridViterbiDP.py (11)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (8)"]
    DN_engine_Config_py["Config.py (5)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (5)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_conductor_OrnamentPromoter_py
  OW_engine_conductor_OrnamentPromoter_py --> DN_engine_Schema_py
  OW_engine_conductor_OrnamentPromoter_py --> DN_engine_SchemaBase_py
  OW_engine_conductor_OrnamentPromoter_py --> DN_engine_structure_BarGridSSOT_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_conductor___init___py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_coupled_RedNoteSlotOverlay_py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_export_ScoreMapBuilder_py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_PipelineRMSExport_py --> OW_engine_conductor_RhythmQuantizer_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_Schema_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_conductor_GridViterbiDP_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_structure_BeatTracker_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_Config_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_SchemaBase_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/CoupledGraphRunner.py` | `6` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/conductor/__init__.py` | `4` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `4` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineRMSExport.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/export/ScoreMapBuilder.py` | `3` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `53` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/SchemaBase.py` | `12` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/conductor/GridViterbiDP.py` | `11` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/structure/BarGridSSOT.py` | `8` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/Config.py` | `5` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/structure/BeatTracker.py` | `5` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/conductor/VoiceSlotCleaner.py` | `4` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_rhythm_quantizer_hardening.py` | `14` |
| `tests/test_ornament_promoter_unit.py` | `10` |
| `tests/test_rhythm_quantizer.py` | `8` |
| `tests/test_cp4d_w7a_rhythm_cadenza_unchord.py` | `7` |
| `tests/test_urtext_track_builder_unit.py` | `7` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `6` |
| `tests/test_cp4d_w4_rhythm_quantization_flow.py` | `6` |
| `tests/test_s09_5a_forensic_repairs.py` | `4` |
| `tests/test_s09_urtext_dual_output.py` | `4` |
| `tests/test_sprint6_zero_loss_quantizer.py` | `4` |
| `tests/test_cp4d_6_5a_layout_accents_wiring.py` | `3` |
| `tests/test_cp5_1_cpu_polish.py` | `3` |
| `tests/test_w2_chord_ssot_and_grid_cascade.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/OrnamentPromoter.py` | `engine.conductor.OrnamentPromoter` | `531` | `14` | `C28` | `194` | `2` | `0` | `1` / `30` |
| `engine/conductor/RhythmQuantizer.py` | `engine.conductor.RhythmQuantizer` | `540` | `15` | `C16` | `279` | `1` | `1` | `2` / `19` |

### `engine/conductor/OrnamentPromoter.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_ARP_STAGE_GAP_SEC` | `L10` | `0.018` |
| `_CADENZA_CLUSTER_GAP_SEC` | `L11` | `0.025` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_resolveBarBounds` | internal | `L14` | `3` | `(graph, barBounds) -> list[tuple[int, float, float]]` | - |
| `_barForTime` | internal | `L25` | `4` | `(tSec, bounds) -> int` | - |
| `_localSpb` | internal | `L32` | `3` | `(tSec, beatTimes, fallbackSpb) -> float` | - |
| `_nearestBeatAnchor` | internal | `L40` | `3` | `(tFirst, tLast, beatTimes) -> float` | - |
| `_sustainSpans` | internal | `L47` | `4` | `(graph) -> list[tuple[float, float]]` | - |
| `_effectiveSoundingOffset` | internal | `L51` | `4` | `(note, sustainSpans, nextSamePitchOnset) -> float` | - |
| `_clusterNoteIndices` | internal | `L59` | `4` | `(notes, indices, gapSec) -> list[list[int]]` | - |
| `_contourTurnRatioAndSpan` | internal | `L72` | `10` | `(notes, clusters) -> tuple[float, int, str]` | - |
| `_scanCadenzaCandidates` | internal | `L84` | `11` | `(notes, byStaff, bounds, capClusters, companionMin) -> tuple[dict[tuple[str, int], tuple[lis...` | - |
| `_filterYoungGenPersistence` | internal | `L104` | `10` | `(staffIds, rawHits) -> tuple[dict[tuple[str, int], tuple[list[int], str]], set[int]]` | - |
| `_detectCadenzaBars` | internal | `L124` | `14` | `(graph, bounds) -> tuple[list[OrnamentEvent], set[int]]` | - |
| `_barMedianClusterIoi` | internal | `L160` | `5` | `(notes, stages, bounds) -> dict[int, float]` | - |
| `_stagePitchBounds` | internal | `L175` | `2` | `(notes, stage) -> tuple[int, int]` | - |
| `_nextSamePitchLookup` | internal | `L180` | `5` | `(notes, staffIndices) -> dict[int, float \| None]` | - |
| `_arpTimeCaps` | internal | `L191` | `4` | `(nPitches, span, spb) -> tuple[float, float]` | - |
| `_passesArpSpanShape` | internal | `L199` | `10` | `(nStages, nPitches, span, direction, tRoll, minDelta, spb) -> bool` | - |
| `_hasIsolatedHighLeak` | internal | `L215` | `9` | `(notes, chainStages, stageOnsets) -> bool` | - |
| `_passesArpStreamRate` | internal | `L229` | `8` | `(medDelta, barMedIoi, span, direction, spb) -> bool` | - |
| `_checkArpTimingAndIsolation` | internal | `L243` | `10` | `(stageOnsets, nPitches, span, direction, nextStageOnset, barMedIoi, spb) -> tuple[bool, float]` | - |
| `_passesArpHoldContinuity` | internal | `L267` | `5` | `(span, tRoll, stageOnsets, stageOffs, minOn, maxOn, minEffOff, maxEffOff, spb) -> bool` | - |
| `_validateArpeggiateCandidate` | internal | `L278` | `14` | `(notes, chainStages, direction, nextStageOnset, barMedIoi, sustainSpans, nxtSamePitch, spb)...` | - |
| `_canAppendArpStage` | internal | `L302` | `8` | `(notes, prevStage, nxtStage, seenPitches, t0, direction, spb) -> tuple[bool, set[int]]` | - |
| `_extendMonotonicRoll` | internal | `L318` | `6` | `(notes, stages, startIdx, direction, spb) -> int` | - |
| `_tryMatchArpAtStage` | internal | `L333` | `11` | `(graph, instId, stages, k, bounds, barMedIoi, sustainSpans, nxtSame, fallbackSpb, arpSeq) ->...` | - |
| `_detectStaffArpeggiates` | internal | `L368` | `4` | `(graph, instId, idxs, bounds, sustainSpans, fallbackSpb, seqStart) -> tuple[list[OrnamentEve...` | - |
| `_detectArpeggiates` | internal | `L394` | `5` | `(graph, bounds, claimed, sustainSpans) -> tuple[list[OrnamentEvent], set[int]]` | - |
| `_matchStepwiseGrace` | internal | `L410` | `13` | `(gP, hostPitches, dt, gDur, hOn, gOff, hDur, prevIoi, spb, barMedIoi) -> tuple[str, bool, in...` | - |
| `_classifyGracePair` | internal | `L427` | `14` | `(graceNote, hostStage, prevOn, nextOn, spb, barMedIoi) -> tuple[str, bool, int] \| None` | - |
| `_detectStaffGraces` | internal | `L452` | `12` | `(graph, instId, idxs, bounds, firstBarStart, fallbackSpb, seqStart) -> tuple[list[OrnamentEv...` | - |
| `_detectGraces` | internal | `L497` | `6` | `(graph, bounds, claimed) -> tuple[list[OrnamentEvent], set[int]]` | - |
| `promoteHigherOrderOrnaments` | **public** | `L512` | `12` | `(graph, *, barBounds, stateTensor) -> tuple[CandidateNoteGraph, list[OrnamentEvent]]` | Wave-4 SSA Higher-Order Ornament Promoter (`localSpb`-scaled arpeggiate, grace, cadenza; 0 onsetSec mutation). |

### `engine/conductor/RhythmQuantizer.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_PEDALED_INST_TOKENS` | `L41` | `('piano', 'pno', 'keyboard', 'harp', 'celesta', 'harpsichord', 'organ')` |

#### Classes & Complete Data Contracts

##### `BarlineSegment` (`L47`)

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
| `_isPedaledInstrument` | internal | `L61` | `2` | `(instrumentId) -> bool` | Return True only for keyboard/harp instruments physically affected by CC64 sustain. |
| `_validateQuantizeInputs` | internal | `L67` | `11` | `(graph, divisionsPerQuarter) -> tuple[float, list[float]]` | Fail-loud validation for meter, tempo, `divisionsPerQuarter`, and monotonic `beatTimesSec`. |
| `_normalizeBeatGridToQuarters` | internal | `L84` | `7` | `(bts, timeSigNum, timeSigDen, secPerBeat, downbeatBeatIndices) -> tuple[list[float], float,...` | Convert compound-meter beat grids (e.g., `6/8` dotted-quarter beats) into quarter-note beat timestamps preserving rubato so `measureDivs... |
| `_computeTotalBeats` | internal | `L110` | `5` | `(graph, useDynamic, secPerBeat, quarterBeatTimes) -> int` | Compute full piece beat span including trailing notes past `beatTimesSec[-1]`. |
| `_packCadenzaOrnamentSlots` | internal | `L129` | `4` | `(cadNotes, orn, measureDivs) -> list[tuple[QuantizedSlot, float]]` | - |
| `_localSpbAt` | internal | `L159` | `4` | `(tSec, quarterBts, fallbackSpb) -> float` | - |
| `_findGraceHostIndex` | internal | `L167` | `9` | `(updated, gNote, orn, maxDt) -> int` | - |
| `_fallbackGraceSlot` | internal | `L182` | `4` | `(gNote, secPerBeat, quarterBts, beatGrids, beatsPerMeasure, tempoBpm, useDynamic) -> tuple[Q...` | - |
| `_attachLeadingGraces` | internal | `L201` | `5` | `(slotPairs, graceEntries, secPerBeat, quarterBts, beatGrids, beatsPerMeasure, tempoBpm, useD...` | - |
| `_partitionStaffOrnamentNotes` | internal | `L225` | `9` | `(instNotes, ornById) -> tuple[list[NoteEvent], dict[tuple[str, int, int, float], OrnamentEve...` | - |
| `_stampCleanedSlotMetadata` | internal | `L248` | `5` | `(cleaned, redNoteKeys, arpMetaByKey) -> list[tuple[QuantizedSlot, float]]` | - |
| `_quantizeInstrumentStaff` | internal | `L268` | `12` | `(instNotes, graph, quarterBts, totalBeats, measureDivs, beatsPerMeasure, secPerBeat, useDyna...` | - |
| `_pianoHandPriority` | internal | `L319` | `2` | `(sl) -> int` | - |
| `_dedupPianoCrossHandSlots` | internal | `L324` | `9` | `(allSlotPairs) -> list[QuantizedSlot]` | Drop ONLY true simultaneous CROSS-HAND duplicate triggers (`<= 25 ms` apart between `piano_rh` and `piano_lh`), while preserving valid sa... |
| `_fixOneBarBoundaryDynamics` | internal | `L354` | `14` | `(orig, out, idxs, prevIdxs, nextIdxs, measureDivs, earlyLim) -> None` | - |
| `_alignBarBoundarySlotDynamics` | internal | `L380` | `6` | `(slots, measureDivs) -> list[QuantizedSlot]` | Snap ONLY tight quantization boundary-spill slots (`<= 4` divs from barline carrying an adjacent bar's dynamic) using chronological bar o... |
| `_scaleSlotsToDivisions` | internal | `L407` | `3` | `(slots, divisionsPerQuarter) -> list[QuantizedSlot]` | - |
| `_extractSustainSpans` | internal | `L419` | `6` | `(pedals) -> list[tuple[float, float]]` | - |
| `_quantizeAllStaves` | internal | `L427` | `15` | `(graph, quarterBts, scaledDownbeats, totalBeats, internalMeasureDivs, beatsPerMeasure, secPe...` | - |
| `quantizeGraphDp` | **public** | `L475` | `4` | `(graph, cfg, divisionsPerQuarter) -> tuple[CandidateNoteGraph, list[GridName]]` | Sprint 6 Zero-Loss Beat-Relative Per-Staff DP Rhythm Quantizer: |
| `splitSlotAcrossBarlines` | **public** | `L510` | `6` | `(slot, measureDivs, totalMeasures) -> list[BarlineSegment]` | Deterministically split any quantized note slot crossing barlines with exact tie flags. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [27. Grid Viterbi DP Quantizer](27-Grid-Viterbi-DP-Quantizer.md) | Next: [29. Voice Slot Cleaner & Chord Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md)
