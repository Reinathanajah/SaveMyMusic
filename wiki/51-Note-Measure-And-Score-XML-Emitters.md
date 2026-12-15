# 51. Note, Measure & Score MusicXML 4.0 Emitters

> Four-module MusicXML 4.0 serialization stack (`NoteXMLBuilder`, `MeasureXMLEmitter`, `ScoreXMLAssembler`, `MusicXMLWriter`) and native `.mscz` export.

## Modular MusicXML 4.0 Architecture

To maintain `LOC <= 550` and `McCabe CC <= 15` across every engraving helper, MusicXML 4.0 serialization is decomposed into four cleanly layered modules:

```mermaid
flowchart LR
  W["MusicXMLWriter.py (Public Facade + MS4 .mscz CLI)"] --> A["ScoreXMLAssembler.py (Parts, Grand Staff Braces, Clefs, Measures)"]
  A --> M["MeasureXMLEmitter.py (Voice Streams, Dual-Entity Dynamics/Wedges, Backup)"]
  M --> D["DurationDecomposer.py (Midpoint Splits, 6:4 Sextuplets)"]
  M --> N["NoteXMLBuilder.py (Key-Aware Enharmonic Spelling, Ties, Slurs, Pedals, 8va)"]
```

### Key Engraving Features

- **Key-Aware & Melodic-Direction Enharmonic Spelling (`NoteXMLBuilder.py`)**: Spells accidentals according to local bar key signatures (`barLocalKeys`) and ascending/descending chromatic passing-tone direction (`_passingToneMelodicDir`).
- **Dual-Entity Playback Control (`MeasureXMLEmitter.py`)**: Emits visible engraving directions alongside hidden `<direction print-object="no">` beat-level tempo and playback-dynamic markings (strictly skipping hidden dynamics inside active wedges so MuseScore 4 hairpins interpolate smoothly).
- **Braced Piano Grand Staff (`ScoreXMLAssembler.py`)**: Merges `piano_rh` (Staff 1, G2 clef) and `piano_lh` (Staff 2, F4 clef) into a single braced `<part id="P1">` with `<staves>2</staves>`, `<pedal line="yes"/>`, `una corda`, and automatic `8va`/`8vb` octave shifts.
- **Measure Duration Conservation Invariant**: Every voice in every measure is guaranteed to sum strictly to `measureDivs` (`0` duration errors verified by `test_musicxml_measure_durations_invariant` and real `MuseScore4.exe --score-meta` sanity checks).

## Mathematical Formulations & MusicXML 4.0 Cursor Conservation Law

`MusicXMLWriter.py`, `NoteXMLBuilder.py`, `MeasureXMLEmitter.py`, and `ScoreXMLAssembler.py` enforce **exact MusicXML measure duration conservation** across every part `p`, measure `m`, and voice `v`:

$$
\forall p, m, v : \quad \sum_{e \in \text{stream}(p, m, v)} \text{dur}(e) = D_{\text{measure}}(m) = \texttt{divisions} \cdot \texttt{timeSigNum} \cdot \frac{4}{\texttt{timeSigDen}}
$$

- **Backup/Forward Integrity**: Transitions between voices emit exact `<backup><duration>D_measure</duration></backup>` offsets so MuseScore 4 imports every measure with **zero corrupted barlines**.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 7: MusicXML & MS4 Export**
- **Owned Tree Nodes**: `4` module(s) (`MeasureXMLEmitter.py, MusicXMLWriter.py, NoteXMLBuilder.py, ScoreXMLAssembler.py`)
- **Graphify Community Membership**: `Community 2`, `Community 36`, `Community 37`, `Community 49`, `Community 69`, `Community 98`, `Community 112`
- **Live AST Footprint**: `60` Graphify symbol nodes, `596` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (8)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (5)"]
    UP_engine_export___init___py["__init__.py (5)"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (5)"]
    UP_engine_dna_CorpusBuilder_py["CorpusBuilder.py (4)"]
    UP_engine_Pipeline_py["Pipeline.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_export_MeasureXMLEmitter_py["MeasureXMLEmitter.py"]
    OW_engine_export_MusicXMLWriter_py["MusicXMLWriter.py"]
    OW_engine_export_NoteXMLBuilder_py["NoteXMLBuilder.py"]
    OW_engine_export_ScoreXMLAssembler_py["ScoreXMLAssembler.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (48)"]
    DN_engine_export_DurationDecomposer_py["DurationDecomposer.py (15)"]
    DN_engine_Config_py["Config.py (10)"]
    DN_engine_calibration_MuseScoreOracle_py["MuseScoreOracle.py (6)"]
    DN_engine_conductor_BeamingRules_py["BeamingRules.py (6)"]
    DN_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py (4)"]
  end
  OW_engine_export_ScoreXMLAssembler_py --> OW_engine_export_MeasureXMLEmitter_py
  OW_engine_export_MusicXMLWriter_py --> OW_engine_export_MeasureXMLEmitter_py
  OW_engine_export_MeasureXMLEmitter_py --> DN_engine_export_DurationDecomposer_py
  OW_engine_export_MeasureXMLEmitter_py --> DN_engine_conductor_BeamingRules_py
  OW_engine_export_MeasureXMLEmitter_py --> DN_engine_Schema_py
  UP_engine_PipelineRMSExport_py --> OW_engine_export_MusicXMLWriter_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_export_MusicXMLWriter_py
  UP_engine_export___init___py --> OW_engine_export_MusicXMLWriter_py
  UP_engine_dna_CorpusBuilder_py --> OW_engine_export_MusicXMLWriter_py
  UP_engine_Pipeline_py --> OW_engine_export_MusicXMLWriter_py
  OW_engine_export_MusicXMLWriter_py --> DN_engine_Schema_py
  OW_engine_export_MusicXMLWriter_py --> DN_engine_Config_py
  OW_engine_export_MusicXMLWriter_py --> DN_engine_calibration_MuseScoreOracle_py
  OW_engine_export_MusicXMLWriter_py --> DN_engine_export_DurationDecomposer_py
  OW_engine_export_MusicXMLWriter_py --> DN_engine_conductor_RhythmQuantizer_py
  OW_engine_export_MeasureXMLEmitter_py --> OW_engine_export_NoteXMLBuilder_py
  OW_engine_export_ScoreXMLAssembler_py --> OW_engine_export_NoteXMLBuilder_py
  OW_engine_export_MusicXMLWriter_py --> OW_engine_export_NoteXMLBuilder_py
  OW_engine_export_NoteXMLBuilder_py --> DN_engine_Schema_py
  OW_engine_export_NoteXMLBuilder_py --> DN_engine_calibration_MuseScoreOracle_py
  OW_engine_export_NoteXMLBuilder_py --> DN_engine_export_DurationDecomposer_py
  OW_engine_export_MusicXMLWriter_py --> OW_engine_export_ScoreXMLAssembler_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_export_ScoreXMLAssembler_py
  OW_engine_export_ScoreXMLAssembler_py --> DN_engine_Schema_py
  OW_engine_export_ScoreXMLAssembler_py --> DN_engine_Config_py
  OW_engine_export_ScoreXMLAssembler_py --> DN_engine_conductor_RhythmQuantizer_py
  OW_engine_export_ScoreXMLAssembler_py --> DN_engine_export_DurationDecomposer_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineRMSExport.py` | `8` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `5` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/export/__init__.py` | `5` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |
| `engine/ropetree/HybridRefiner.py` | `5` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/dna/CorpusBuilder.py` | `4` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/Pipeline.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/Benchmark.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/synthesis/BusOuterLoop.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/ResidualEvaluator.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `48` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/export/DurationDecomposer.py` | `15` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |
| `engine/Config.py` | `10` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/MuseScoreOracle.py` | `6` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/conductor/BeamingRules.py` | `6` | [30-Standard-Meter-Beaming-Rules](30-Standard-Meter-Beaming-Rules.md) |
| `engine/conductor/RhythmQuantizer.py` | `4` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/export/AcousticLayer.py` | `4` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/structure/BeatTracker.py` | `3` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_dna_part_d.py` | `5` |
| `tests/test_export_roundtrip.py` | `5` |
| `tests/test_conductor_rtree.py` | `4` |
| `tests/test_dna_part_a.py` | `4` |
| `tests/test_dna_part_c.py` | `4` |
| `tests/test_wp3_dual_clock_bus.py` | `4` |
| `tests/test_dna_part_b.py` | `3` |
| `tests/test_dna_part_e_benchmark.py` | `3` |
| `tests/test_full_e2e_live_cli.py` | `3` |
| `tests/test_gate3_quantizer_engraving.py` | `3` |
| `tests/test_gate4_piano_e2e.py` | `3` |
| `tests/test_gate5_neural_orchestra.py` | `3` |
| `tests/test_refiner.py` | `3` |
| `tests/test_rhythm_quantizer.py` | `3` |
| `tests/test_rope_tree.py` | `3` |
| `tests/test_sprint2_musesounds_gain_curve.py` | `3` |
| `tests/test_sprint3_pedal_deinflation.py` | `3` |
| `tests/test_sprint4_leadin_and_fermata.py` | `3` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `3` |
| `tests/test_transition_step2_forensic_fixes.py` | `3` |
| `tests/test_transition_step3_sphere_and_musescore_adapter.py` | `3` |
| `tests/test_unit1a_ingress_hall_tuning_codec.py` | `3` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `3` |
| `tests/test_wp1_stateless_dual_sphere.py` | `3` |
| `tests/test_sprint6_zero_loss_quantizer.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/export/MeasureXMLEmitter.py` | `engine.export.MeasureXMLEmitter` | `432` | `14` | `C2` | `129` | `0` | `1` | `0` / `13` |
| `engine/export/MusicXMLWriter.py` | `engine.export.MusicXMLWriter` | `178` | `7` | `C36` | `201` | `0` | `1` | `3` / `1` |
| `engine/export/NoteXMLBuilder.py` | `engine.export.NoteXMLBuilder` | `338` | `12` | `C112` | `99` | `2` | `0` | `0` / `14` |
| `engine/export/ScoreXMLAssembler.py` | `engine.export.ScoreXMLAssembler` | `504` | `12` | `C49` | `167` | `0` | `1` | `0` / `17` |

### `engine/export/MeasureXMLEmitter.py`

#### Classes & Complete Data Contracts

##### `_MeasureEmitContext` (`L28`)

| Field | Type | Default |
|---|---|---|
| `measureEl` | `ET.Element` | `-` |
| `measureDivs` | `int` | `-` |
| `voice` | `int` | `-` |
| `timeSigNum` | `int` | `-` |
| `timeSigDen` | `int` | `-` |
| `divisions` | `int` | `-` |
| `staffNum` | `int \| None` | `-` |
| `keyFifths` | `int` | `-` |
| `keyMode` | `str` | `-` |
| `emitDynamics` | `bool` | `-` |
| `slurNumber` | `int` | `-` |
| `emitNoteVelocity` | `bool` | `-` |
| `fermataEnd` | `bool` | `-` |
| `tempoChangeEvent` | `TempoChangeEvent \| None` | `-` |
| `fallbackMeasureBpm` | `float` | `-` |
| `fermataStretch` | `float` | `-` |
| `dynState` | `list[str \| None] \| None` | `-` |
| `slurState` | `list[bool] \| None` | `-` |
| `activeWedgeState` | `list[bool] \| None` | `-` |
| `lastSoundTempo` | `list[float \| None] \| None` | `-` |
| `lastPlaybackDyn` | `list[str \| None] \| None` | `-` |
| `pEvts` | `dict[int, list[str]]` | `-` |
| `oEvts` | `dict[int, list[str]]` | `-` |
| `uEvts` | `dict[int, list[str]]` | `-` |
| `tEvts` | `dict[int, float]` | `-` |
| `hdEvts` | `dict[int, str]` | `-` |
| `wStarts` | `dict[int, tuple[str, bool]]` | `-` |
| `wStops` | `dict[int, bool]` | `-` |
| `usedPDivs` | `set[int]` | `field(default_factory=set)` |
| `usedODivs` | `set[int]` | `field(default_factory=set)` |
| `usedUDivs` | `set[int]` | `field(default_factory=set)` |
| `usedHdDivs` | `set[int]` | `field(default_factory=set)` |
| `usedWedgeStarts` | `set[int]` | `field(default_factory=set)` |
| `usedWedgeStops` | `set[int]` | `field(default_factory=set)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `emitTokenTempo` | **public** | `L64` | `13` | `(tokIdxCur, posDiv, durDivs, isFerm) -> None` | - |
| `emitInlineDirectionsUpTo` | **public** | `L92` | `13` | `(posDiv) -> None` | - |
| `collectWedgesUpTo` | **public** | `L109` | `8` | `(posDiv, collectStarts) -> tuple[list[tuple[str, bool]], list[bool]]` | - |
| `emitWedgeStops` | **public** | `L123` | `3` | `(stops) -> None` | - |
| `emitWedgeStarts` | **public** | `L129` | `6` | `(starts, skipIfActive) -> None` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_emitEmptyVoiceMeasure` | internal | `L138` | `6` | `(ctx) -> None` | - |
| `_appendRestGap` | internal | `L148` | `2` | `(ctx, cursor, gapDivs, collectStarts, emittedTokens, plan) -> int` | - |
| `_resolveLeadDynAndSlur` | internal | `L166` | `12` | `(ctx, lead) -> tuple[str \| None, bool, bool]` | - |
| `_buildChunkChordSpecs` | internal | `L180` | `14` | `(chordGroup, cIdx, nChunks, emitNoteVelocity, slurStartFlag, slurStopFlag) -> list[tuple]` | - |
| `_collectSimultaneousChordGroup` | internal | `L208` | `5` | `(events, idx, cursor, s, measureDivs) -> tuple[list[_MeasureEvent], int]` | - |
| `_buildVoicePlan` | internal | `L225` | `13` | `(ctx, events) -> tuple[list[BeamableToken], list[tuple]]` | - |
| `_popHiddenDynUpTo` | internal | `L267` | `5` | `(ctx, tokPosDiv) -> str \| None` | - |
| `_latestHiddenDyn` | internal | `L277` | `6` | `(hdEvts, tokPosDiv) -> str \| None` | - |
| `_maybeEmitHiddenPlaybackDyn` | internal | `L286` | `12` | `(ctx, tokPosDiv, emitDyn, wedgeJustStopped) -> None` | - |
| `_neighborNotePitches` | internal | `L309` | `9` | `(plan, tokIdx) -> tuple[list[int], list[int]]` | - |
| `_passingToneMelodicDir` | internal | `L315` | `7` | `(cPitch, isChord, nChord, prevP, nextP) -> int` | - |
| `_emitPlannedToken` | internal | `L325` | `10` | `(ctx, plan, tokIdx, beamMap, tupletMarks, tupletNormTypes, tupletRatios, lastNoteTokIdx) ->...` | - |
| `_emitVoiceMeasure` | internal | `L372` | `13` | `(measureEl, events, measureDivs, voice, timeSigNum, timeSigDen, divisions, dynState, slurSta...` | Emit a strictly sequential, gap-filled MusicXML voice stream for one measure. |

### `engine/export/MusicXMLWriter.py`

#### Classes & Complete Data Contracts

##### `BatchExportSpec` (`L44`) — One score target for single-process batched `exportCandidateGraphBatch`.

| Field | Type | Default |
|---|---|---|
| `graph` | `CandidateNoteGraph` | `-` |
| `preset` | `InstrumentationPreset` | `-` |
| `outMusicxml` | `str \| Path` | `-` |
| `outMscz` | `str \| Path \| None` | `None` |
| `title` | `str` | `'SaveMyMusic Recovered Score'` |
| `lockedTotalMeasures` | `int \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `writeMusicxmlScore` | **public** | `L55` | `4` | `(graph, preset, outMusicxml, title, exportCfg, lockedTotalMeasures) -> Path` | Serialize a CandidateNoteGraph into publication-clean MusicXML 4.0. |
| `_maybeApplyAcousticLayer` | internal | `L89` | `7` | `(msczResult, graph, preset, exportCfg) -> None` | - |
| `exportCandidateGraph` | **public** | `L118` | `2` | `(graph, preset, outMusicxml, outMscz, title, exportCfg, musescorePath, lockedTotalMeasures)...` | Write MusicXML 4.0 and optionally convert to native `.mscz` via MuseScore 4 CLI. |
| `exportCandidateGraphBatch` | **public** | `L144` | `7` | `(specs, exportCfg, musescorePath) -> list[tuple[Path, Path \| None]]` | Write multiple MusicXML 4.0 scores and convert all `.mscz` targets in 1x `MuseScore4.exe -j`. |

### `engine/export/NoteXMLBuilder.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BARLINE_TYPES` | `L9` | `{'double_barline', 'final_barline', 'repeat_start', 'repeat_end', 'ending_1', 'ending_2'}` |
| `_BAR_STYLE_PRIORITY` | `L10` | `(('final_barline', 'light-heavy'), ('repeat_start', 'heavy-light'), ('repeat_end', 'light-heavy'), ('double_barline', 'light-light'))` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_appendDynamicDirection` | internal | `L18` | `4` | `(measureEl, dynamic, staffNum, hidden) -> None` | - |
| `_appendWedgeDirection` | internal | `L35` | `3` | `(measureEl, wedgeType, staffNum, hidden) -> None` | - |
| `_appendTempoWordDirection` | internal | `L50` | `2` | `(measureEl, word, staffNum, placement) -> None` | - |
| `_appendPedalDirection` | internal | `L65` | `3` | `(measureEl, pedalType, staffNum) -> None` | - |
| `_appendOctaveShiftDirection` | internal | `L80` | `3` | `(measureEl, shiftAction, staffNum, number) -> None` | - |
| `_appendFormDirection` | internal | `L94` | `6` | `(measureEl, marker, staffNum) -> None` | - |
| `_appendBarlineElements` | internal | `L112` | `12` | `(measureEl, markers, location) -> None` | - |
| `_appendTempoChangeDirection` | internal | `L135` | `4` | `(measureEl, tempoBpm, label, staffNum, playbackTempoBpm) -> None` | - |
| `_appendPitchOrRest` | internal | `L158` | `4` | `(noteEl, midiPitch, measureRest, keyFifths, keyMode, melodicDir) -> None` | - |
| `_appendPitchedNotations` | internal | `L179` | `8` | `(notations, tieStart, tieStop, articulation, slurStart, slurStop, slurNumber, hasArt, hasOrn...` | - |
| `_resolveNotationFlags` | internal | `L207` | `10` | `(isPitched, chord, tieStop, articulation, slurStart, slurStop, tupletMark, fermata, measureR...` | - |
| `_appendNoteNotations` | internal | `L227` | `7` | `(noteEl, isPitched, chord, tieStart, tieStop, articulation, slurStart, slurStop, slurNumber,...` | - |
| `_appendNoteTimingAndBeams` | internal | `L257` | `11` | `(noteEl, isPitched, chord, nType, dots, isTriplet, tripletNormalType, tupletActual, tupletNo...` | - |
| `_appendNoteElement` | internal | `L288` | `8` | `(measureEl, midiPitch, divs, nType, dots, voice, tieStart, tieStop, chord, articulation, slu...` | - |

### `engine/export/ScoreXMLAssembler.py`

#### Classes & Complete Data Contracts

##### `_ScoreMaps` (`L32`)

| Field | Type | Default |
|---|---|---|
| `totalMeasures` | `int` | `-` |
| `measureDivs` | `int` | `-` |
| `divisions` | `int` | `-` |
| `buckets` | `dict[tuple[str, int, int], list[_MeasureEvent]]` | `-` |
| `wedgeStartsMap` | `dict[tuple[str, int], dict[int, tuple[str, bool]]]` | `-` |
| `wedgeStopsMap` | `dict[tuple[str, int], dict[int, bool]]` | `-` |
| `tempoChangeByMeasure` | `dict[int, TempoChangeEvent]` | `-` |
| `tempoWordsByMeasure` | `dict[int, list[str]]` | `-` |
| `exprWordsMap` | `dict[tuple[str, int], list[str]]` | `-` |
| `pedalMapByMeasure` | `dict[int, dict[int, list[str]]]` | `-` |
| `unaCordaMapByMeasure` | `dict[int, dict[int, list[str]]]` | `-` |
| `octaveMap` | `dict[tuple[str, int], dict[int, list[str]]]` | `-` |
| `hiddenTempoByMeasure` | `dict[int, dict[int, float]]` | `-` |
| `hiddenDynByMeasure` | `dict[int, dict[int, str]]` | `-` |
| `formByMeasure` | `dict[int, list[FormMarkerEvent]]` | `-` |
| `useSphereVelocity` | `bool` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isGrandStaffPiano` | internal | `L20` | `3` | `(preset) -> bool` | - |
| `_timeToAbsDiv` | internal | `L24` | `2` | `(timeSec, graph, divisions) -> int` | - |
| `_computeTotalMeasures` | internal | `L51` | `5` | `(graph, measureDivs, beatsPerMeasure) -> int` | - |
| `_bucketGraphEvents` | internal | `L62` | `12` | `(graph, validInstIds, measureDivs, totalMeasures, divisions, cfg) -> dict[tuple[str, int, in...` | - |
| `_buildWedgeMaps` | internal | `L103` | `11` | `(graph, validInstIds, measureDivs, totalMeasures, divisions) -> tuple[dict[tuple[str, int],...` | - |
| `_buildPedalMaps` | internal | `L135` | `7` | `(graph, measureDivs, totalMeasures, divisions) -> tuple[dict[int, dict[int, list[str]]], dic...` | - |
| `_chainSustainPedalEvents` | internal | `L169` | `8` | `(dedup, pedalMap, measureDivs, totalMeasures) -> None` | - |
| `_buildExpressionMap` | internal | `L198` | `6` | `(graph, totalMeasures) -> dict[tuple[str, int], list[str]]` | - |
| `_buildBeatIndexedMap` | internal | `L214` | `3` | `(seq, bpbInt, totalMeasures, divisions, cast) -> dict[int, dict[int, object]]` | - |
| `_prepareScoreMaps` | internal | `L224` | `10` | `(graph, preset, divisions, cfg, lockedTotalMeasures) -> _ScoreMaps` | - |
| `_appendMeasureAttributes` | internal | `L280` | `4` | `(mEl, graph, divisions, staves, clefs) -> None` | - |
| `_appendBackup` | internal | `L303` | `1` | `(mEl, measureDivs) -> None` | - |
| `_writeGrandStaffPiano` | internal | `L307` | `8` | `(score, partList, graph, preset, smaps) -> None` | - |
| `_emitGrandStaffMeasureVoices` | internal | `L354` | `10` | `(mEl, mIdx, mForms, graph, smaps, dynState, slurs, lastSoundTempo, lastPlaybackDyn, activeWe...` | - |
| `_writeMultipartEnsemble` | internal | `L408` | `6` | `(score, partList, graph, preset, smaps) -> None` | - |
| `_emitEnsembleMeasureHeaders` | internal | `L436` | `7` | `(mEl, mIdx, pIdx, instId, mForms, smaps) -> None` | - |
| `_writeSingleEnsemblePart` | internal | `L457` | `10` | `(score, pid, pIdx, inst, graph, preset, smaps) -> None` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [50. Duration Decomposer & Tuplet Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) | Next: [52. Residual Heatmap Diagnostics](52-Residual-Heatmap-Diagnostics.md)
