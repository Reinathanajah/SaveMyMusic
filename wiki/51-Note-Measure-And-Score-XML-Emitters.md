# 51. Concert MusicXML 4.0 & MSCX Engraving Stack (`13` Modules)

> Complete 13-module deterministic engraving pipeline from `HarmonicPitchSpeller` and `EngravingLayoutPass` through `MusicXMLWriter` and `MscxLayoutPatcher`.

## 13-Module Modular Engraving Architecture

```mermaid
flowchart LR
  HPS["HarmonicPitchSpeller.py (90% Tonal DP + 10% DNA)"] --> LAY["EngravingLayoutPass.py + OctaveShiftPlanner.py"]
  LAY --> MAP["ScoreMapBuilder.py + ExportDirectionMaps.py + WedgeDirectionPlanner.py"]
  MAP --> ASM["ScoreXMLAssembler.py + OrnamentXMLBuilder.py"]
  ASM --> MEAS["MeasureXMLEmitter.py + DirectionXMLBuilder.py + NoteXMLBuilder.py"]
  MEAS --> WR["MusicXMLWriter.py (1x MS4 -j) -> MscxLayoutPatcher.py (.mscz)"]
```

### Module Responsibilities

- **`HarmonicPitchSpeller.py`**: 90% music-theory Viterbi DP (`alter in {-2..+2}`, line-of-fifths, tertian stacking, chromatic resolution `F## -> G#`) + 10% Soft DNA orthographic prior (`P4D-17`).
- **`EngravingLayoutPass.py` & `OctaveShiftPlanner.py`**: DNA-governed printed key-change hysteresis (`P4D-21`), cross-bar Beat-4 clef lookahead, mid-bar clef switches, and 1-beat extreme-ledger `8va`/`8vb` (`P4D-18`).
- **`ScoreMapBuilder.py`, `ExportDirectionMaps.py`, & `WedgeDirectionPlanner.py`**: Pre-bucket events, separate character/dynamic-text/technique lanes (`>= divisions//4` pedal release), enforce ACL hairpin-to-dynamic non-overlap, and filter contradictory hidden tempo words (`P4D-12`, `P4D-22`).
- **`OrnamentXMLBuilder.py`**: Resolves cadenza notes by `ornamentId`, computes dynamic `lcm` `<divisions>` (`0` mixed `[77,76]`), flushes EOF pedals (`0` unclosed pedals), and carries `(endRhClef, endLhClef)` across barlines (`P4D-01`).
- **`ScoreXMLAssembler.py`, `MeasureXMLEmitter.py`, `DirectionXMLBuilder.py`, & `NoteXMLBuilder.py`**: Emit braced grand-staff MusicXML 4.0 preserving all 7 transient marks (`{sf..rfz}`), single-writer graces, and exact `measureDivs` conservation (`E0:durErr == 0`).
- **`MusicXMLWriter.py` & `MscxLayoutPatcher.py`**: Run single-process `1x MuseScore4.exe -j` `.mscz` export, assert Track-A Firewall (`0` red notes), and patch `.mscx` style (`snapToDynamics`, `autoplaceHairpinDynamicsDistance`, `_INVIS_DYN_CLEAR_SP`, beam-side tuplet placement).

## Mathematical Formulations & Concert Engraving Stack (`13` Active Modules)

`MusicXMLWriter.py`, `ScoreXMLAssembler.py`, `MeasureXMLEmitter.py`, `NoteXMLBuilder.py`, `HarmonicPitchSpeller.py`, `OrnamentXMLBuilder.py`, `DirectionXMLBuilder.py`, `ExportDirectionMaps.py`, `EngravingLayoutPass.py`, `OctaveShiftPlanner.py`, `WedgeDirectionPlanner.py`, `ScoreMapBuilder.py`, and `MscxLayoutPatcher.py` enforce concert-grade MusicXML 4.0 and `.mscz` engraving:

### 1. Exact Measure Duration Conservation Law (`E0:durErr == 0`)

$$
\forall p, m, v : \quad \sum_{e \in \text{stream}(p, m, v)} \text{dur}(e) = D_{\text{measure}}(m) = \texttt{divisions} \cdot \texttt{timeSigNum} \cdot \frac{4}{\texttt{timeSigDen}}
$$

### 2. Harmonic Pitch-Spelling Viterbi DP (`HarmonicPitchSpeller.py`, `P4D-17`)

Decodes exact `alter in {-2, -1, 0, +1, +2}` (clamped to `{-1, 0, +1}` when OOD `alphaBar < 0.15`) minimizing **90% tonal harmony** (line-of-fifths TPC distance `0.24 * |tpc - keyCenter|`, diatonic `-0.55`, leading-tone `-1.45`, vertical tertian stacking `-1.35` vs `+1.50`, and adjacent-letter chromatic resolution `-1.55` e.g. `F## -> G#`) + **10% Soft DNA orthographic double-accidental prior**:

$$
E_{\text{spell}}(c_{1:N}) = \sum_{t=1}^{N} \Big( C_{\text{unary}}(c_t;\, K_t, b_{\text{DNA}}) + \sum_{i < j} C_{\text{vert}}(c_{t,i}, c_{t,j}) + C_{\text{trans}}(c_{t-1}, c_t) \Big)
$$

$$
b_{\text{DNA}} = 0.10 \cdot \mathbb{1}[\alpha_{\text{bar}} \ge 0.15] \cdot \min(1, \alpha_{\text{bar}}) \cdot \min\!\Big(1,\; \sum_{k \in \text{Classical/Romantic}} a_k\Big)
$$

### 3. Dynamic LCM Cadenza Divisions, Clef Lookahead, 1-Beat `8va` & ACL Layout

- **LCM Cadenza Divisions, Full-Bar Companion Chords, Flourish Beaming & Clef Carry-Over (`OrnamentXMLBuilder.py`, `P4D-01`, `W3-03`)**: Resolves cadenza notes strictly by `n.ornamentId == orn.ornamentId`, computes dynamic `<divisions>` via `lcm` up to `_MAX_CADENZA_DIV_SCALE = 4096` without discarding valid single-staff scale on overflow, renders 1-group sustained companion chords under solo free cadenzas as clean full-measure notes (`_appendFullBarCompanionNoteXml`, preventing `divScale`-mismatched rest shattering), emits dual-beamed 16th `<grace slash="no"/>` groups for `>= 4`-note flourishes (`appendLeadingGraces`), flushes all pedals `d >= measureDivs` (`0` unclosed EOF pedals), and carries `(endRhClef, endLhClef)` across multi-bar & extreme-register `>= 2`-group plunges (`_resolveCadenzaMidClef`).
- **1-Beat Extreme-Ledger `8va` & Cross-Bar Clef Lookahead (`OctaveShiftPlanner.py`, `EngravingLayoutPass.py`, `P4D-18`, `P4D-21`)**: Activates 1-beat `8va` when `maxPitch >= 95` with `>= 3` notes and safe bucket `>= 67`; applies `effectiveChromaticTolerance` key hysteresis (`0` spurious key changes!) and Beat-4 cross-bar clef lookahead.
- **ACL Hairpin-Dynamic Non-Overlap & `.mscx` Patching (`WedgeDirectionPlanner.py`, `MscxLayoutPatcher.py`, `ExportDirectionMaps.py`, `CP4D-7B`)**: Enforces monotonic dynamic barriers (`E7:dynamicWedgeOverlaps == 0`), sets `snapToDynamics=1`, `dynamicsHairpinsAutoCenterOnGrandStaff=1`, `autoplaceHairpinDynamicsDistance=0.5`, invisible-dynamic clearance `_INVIS_DYN_CLEAR_SP`, beam-side tuplet placement (`0` false brackets!), lane separation (`character / dynamic-text / playing-technique`), and 16th-note pedal release floor `max(divisions // 4, ...)`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 7: MusicXML & MS4 Export**
- **Owned Tree Nodes**: `13` module(s) (`DirectionXMLBuilder.py, EngravingLayoutPass.py, ExportDirectionMaps.py, HarmonicPitchSpeller.py, MeasureXMLEmitter.py, MscxLayoutPatcher.py, MusicXMLWriter.py, NoteXMLBuilder.py, OctaveShiftPlanner.py, OrnamentXMLBuilder.py, ScoreMapBuilder.py, ScoreXMLAssembler.py, WedgeDirectionPlanner.py`)
- **Graphify Community Membership**: `Community 2`, `Community 69`, `Community 98`, `Community 116`, `Community 123`, `Community 134`, `Community 140`, `Community 144`, `Community 145`, `Community 146`, `Community 163`, `Community 166`, `Community 187`
- **Live AST Footprint**: `275` Graphify symbol nodes, `2250` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (9)"]
    UP_engine_export___init___py["__init__.py (5)"]
    UP_engine_ropetree_HybridRefiner_py["HybridRefiner.py (5)"]
    UP_engine_dna_CorpusBuilder_py["CorpusBuilder.py (4)"]
    UP_engine_Pipeline_py["Pipeline.py (3)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_export_DirectionXMLBuilder_py["DirectionXMLBuilder.py"]
    OW_engine_export_EngravingLayoutPass_py["EngravingLayoutPass.py"]
    OW_engine_export_ExportDirectionMaps_py["ExportDirectionMaps.py"]
    OW_engine_export_HarmonicPitchSpeller_py["HarmonicPitchSpeller.py"]
    OW_engine_export_MeasureXMLEmitter_py["MeasureXMLEmitter.py"]
    OW_engine_export_MscxLayoutPatcher_py["MscxLayoutPatcher.py"]
    OW_engine_export_MusicXMLWriter_py["MusicXMLWriter.py"]
    OW_engine_export_NoteXMLBuilder_py["NoteXMLBuilder.py"]
    OW_engine_export_OctaveShiftPlanner_py["OctaveShiftPlanner.py"]
    OW_engine_export_OrnamentXMLBuilder_py["OrnamentXMLBuilder.py"]
    OW_engine_export_ScoreMapBuilder_py["ScoreMapBuilder.py"]
    OW_engine_export_ScoreXMLAssembler_py["ScoreXMLAssembler.py"]
    OW_engine_export_WedgeDirectionPlanner_py["WedgeDirectionPlanner.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (107)"]
    DN_engine_export_DurationDecomposer_py["DurationDecomposer.py (15)"]
    DN_engine_Config_py["Config.py (13)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (11)"]
    DN_engine_SchemaBase_py["SchemaBase.py (7)"]
    DN_engine_calibration_MuseScoreOracle_py["MuseScoreOracle.py (6)"]
  end
  OW_engine_export_NoteXMLBuilder_py --> OW_engine_export_DirectionXMLBuilder_py
  OW_engine_export_OctaveShiftPlanner_py --> OW_engine_export_DirectionXMLBuilder_py
  OW_engine_export_DirectionXMLBuilder_py --> DN_engine_Schema_py
  OW_engine_export_DirectionXMLBuilder_py --> DN_engine_export_DurationDecomposer_py
  OW_engine_export_ScoreXMLAssembler_py --> OW_engine_export_EngravingLayoutPass_py
  OW_engine_export_MeasureXMLEmitter_py --> OW_engine_export_EngravingLayoutPass_py
  OW_engine_export_MusicXMLWriter_py --> OW_engine_export_EngravingLayoutPass_py
  OW_engine_export_OrnamentXMLBuilder_py --> OW_engine_export_EngravingLayoutPass_py
  OW_engine_export_EngravingLayoutPass_py --> DN_engine_Schema_py
  OW_engine_export_EngravingLayoutPass_py --> DN_engine_export_DurationDecomposer_py
  OW_engine_export_ScoreMapBuilder_py --> OW_engine_export_ExportDirectionMaps_py
  OW_engine_export_ExportDirectionMaps_py --> DN_engine_Schema_py
  OW_engine_export_ExportDirectionMaps_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_export_OrnamentXMLBuilder_py --> OW_engine_export_HarmonicPitchSpeller_py
  OW_engine_export_ScoreXMLAssembler_py --> OW_engine_export_HarmonicPitchSpeller_py
  OW_engine_export_MeasureXMLEmitter_py --> OW_engine_export_HarmonicPitchSpeller_py
  OW_engine_export_ScoreXMLAssembler_py --> OW_engine_export_MeasureXMLEmitter_py
  OW_engine_export_MeasureXMLEmitter_py --> DN_engine_export_DurationDecomposer_py
  OW_engine_export_MeasureXMLEmitter_py --> DN_engine_Schema_py
  OW_engine_export_MeasureXMLEmitter_py --> DN_engine_SchemaBase_py
  OW_engine_export_EngravingLayoutPass_py --> OW_engine_export_MscxLayoutPatcher_py
  UP_engine_PipelineRMSExport_py --> OW_engine_export_MusicXMLWriter_py
  UP_engine_ropetree_HybridRefiner_py --> OW_engine_export_MusicXMLWriter_py
  UP_engine_export___init___py --> OW_engine_export_MusicXMLWriter_py
  UP_engine_dna_CorpusBuilder_py --> OW_engine_export_MusicXMLWriter_py
  UP_engine_Pipeline_py --> OW_engine_export_MusicXMLWriter_py
  OW_engine_export_MusicXMLWriter_py --> DN_engine_Schema_py
  OW_engine_export_MusicXMLWriter_py --> DN_engine_Config_py
  OW_engine_export_MusicXMLWriter_py --> DN_engine_calibration_MuseScoreOracle_py
  OW_engine_export_MusicXMLWriter_py --> DN_engine_export_DurationDecomposer_py
  OW_engine_export_OrnamentXMLBuilder_py --> OW_engine_export_NoteXMLBuilder_py
  OW_engine_export_MeasureXMLEmitter_py --> OW_engine_export_NoteXMLBuilder_py
  OW_engine_export_MusicXMLWriter_py --> OW_engine_export_NoteXMLBuilder_py
  OW_engine_export_ScoreXMLAssembler_py --> OW_engine_export_NoteXMLBuilder_py
  OW_engine_export_NoteXMLBuilder_py --> DN_engine_calibration_MuseScoreOracle_py
  OW_engine_export_ExportDirectionMaps_py --> OW_engine_export_OctaveShiftPlanner_py
  OW_engine_export_ScoreXMLAssembler_py --> OW_engine_export_OctaveShiftPlanner_py
  OW_engine_export_OctaveShiftPlanner_py --> DN_engine_Schema_py
  OW_engine_export_ScoreXMLAssembler_py --> OW_engine_export_OrnamentXMLBuilder_py
  OW_engine_export_MeasureXMLEmitter_py --> OW_engine_export_OrnamentXMLBuilder_py
  OW_engine_export_ScoreMapBuilder_py --> OW_engine_export_OrnamentXMLBuilder_py
  OW_engine_export_OrnamentXMLBuilder_py --> DN_engine_Schema_py
  OW_engine_export_OrnamentXMLBuilder_py --> DN_engine_SchemaBase_py
  OW_engine_export_ScoreXMLAssembler_py --> OW_engine_export_ScoreMapBuilder_py
  OW_engine_export_ScoreMapBuilder_py --> DN_engine_Schema_py
  OW_engine_export_ScoreMapBuilder_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_export_ScoreMapBuilder_py --> DN_engine_Config_py
  OW_engine_export_ScoreMapBuilder_py --> DN_engine_export_DurationDecomposer_py
  OW_engine_export_MusicXMLWriter_py --> OW_engine_export_ScoreXMLAssembler_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_export_ScoreXMLAssembler_py
  OW_engine_export_ScoreXMLAssembler_py --> DN_engine_Schema_py
  OW_engine_export_ScoreXMLAssembler_py --> DN_engine_export_DurationDecomposer_py
  OW_engine_export_ExportDirectionMaps_py --> OW_engine_export_WedgeDirectionPlanner_py
  OW_engine_export_WedgeDirectionPlanner_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineRMSExport.py` | `9` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/export/__init__.py` | `5` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |
| `engine/ropetree/HybridRefiner.py` | `5` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/dna/CorpusBuilder.py` | `4` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/Pipeline.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/Benchmark.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/synthesis/BusOuterLoop.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/ResidualEvaluator.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `107` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/export/DurationDecomposer.py` | `15` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |
| `engine/Config.py` | `13` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/structure/BarGridSSOT.py` | `11` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/SchemaBase.py` | `7` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/calibration/MuseScoreOracle.py` | `6` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/conductor/BeamingRules.py` | `6` | [30-Standard-Meter-Beaming-Rules](30-Standard-Meter-Beaming-Rules.md) |
| `engine/export/AcousticLayer.py` | `4` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/conductor/ChordClusterSSOT.py` | `3` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/RhythmQuantizer.py` | `3` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/structure/BeatTracker.py` | `3` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_pre_t5b_blok1_blok2.py` | `33` |
| `tests/test_engraving_layout_pass_unit.py` | `21` |
| `tests/test_musicxml_writer_unit.py` | `18` |
| `tests/test_export_direction_maps_unit.py` | `17` |
| `tests/test_cp4d_w5_harmony_engraving_biomechanics.py` | `15` |
| `tests/test_cp4d_w7b_dynamics_spelling_clefs_hand.py` | `14` |
| `tests/test_cp4d_w8_tuplet_unchord_and_acl_hairpin.py` | `14` |
| `tests/test_cp5_1_cpu_polish.py` | `14` |
| `tests/test_cp4d_w3_dynamics_hairpins_lexicon.py` | `11` |
| `tests/test_measure_xml_emitter_unit.py` | `10` |
| `tests/test_note_xml_builder_unit.py` | `10` |
| `tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py` | `9` |
| `tests/test_cpu_trainer_bugfixes.py` | `9` |
| `tests/test_score_xml_assembler_unit.py` | `9` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `8` |
| `tests/test_cp4c_multivoice_l3_unit.py` | `7` |
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `7` |
| `tests/test_w4d_core_remediation.py` | `7` |
| `tests/test_cp4d_6_5a_layout_accents_wiring.py` | `6` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `6` |
| `tests/test_s12_coupled_graph_runner.py` | `6` |
| `tests/test_conductor_rtree.py` | `5` |
| `tests/test_export_roundtrip.py` | `5` |
| `tests/test_ornament_promoter_unit.py` | `5` |
| `tests/test_rhythm_quantizer.py` | `5` |
| `tests/test_w4d2_03_bargrid_structure_and_frontend.py` | `5` |
| `tests/test_wave3_risk_cleansing.py` | `5` |
| `tests/test_dna_part_a.py` | `4` |
| `tests/test_dna_part_c.py` | `4` |
| `tests/test_dna_part_d.py` | `4` |
| `tests/test_sprint2_musesounds_gain_curve.py` | `4` |
| `tests/test_sprint4_leadin_and_fermata.py` | `4` |
| `tests/test_wp3_dual_clock_bus.py` | `4` |
| `tests/test_dna_part_b.py` | `3` |
| `tests/test_dna_part_e_benchmark.py` | `3` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `3` |
| `tests/test_wave1_t1_t4_bugfixes.py` | `3` |
| `tests/test_symbolic_lexicon_unit.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/export/DirectionXMLBuilder.py` | `engine.export.DirectionXMLBuilder` | `267` | `13` | `C123` | `102` | `8` | `0` | `0` / `16` |
| `engine/export/EngravingLayoutPass.py` | `engine.export.EngravingLayoutPass` | `549` | `13` | `C140` | `255` | `5` | `0` | `16` / `22` |
| `engine/export/ExportDirectionMaps.py` | `engine.export.ExportDirectionMaps` | `494` | `14` | `C69` | `213` | `6` | `0` | `0` / `22` |
| `engine/export/HarmonicPitchSpeller.py` | `engine.export.HarmonicPitchSpeller` | `288` | `15` | `C146` | `92` | `9` | `0` | `4` / `11` |
| `engine/export/MeasureXMLEmitter.py` | `engine.export.MeasureXMLEmitter` | `547` | `13` | `C2` | `267` | `0` | `1` | `0` / `25` |
| `engine/export/MscxLayoutPatcher.py` | `engine.export.MscxLayoutPatcher` | `368` | `14` | `C145` | `154` | `5` | `0` | `1` / `22` |
| `engine/export/MusicXMLWriter.py` | `engine.export.MusicXMLWriter` | `429` | `15` | `C134` | `368` | `3` | `1` | `4` / `14` |
| `engine/export/NoteXMLBuilder.py` | `engine.export.NoteXMLBuilder` | `317` | `15` | `C123` | `123` | `6` | `0` | `0` / `16` |
| `engine/export/OctaveShiftPlanner.py` | `engine.export.OctaveShiftPlanner` | `237` | `11` | `C69` | `78` | `3` | `0` | `2` / `10` |
| `engine/export/OrnamentXMLBuilder.py` | `engine.export.OrnamentXMLBuilder` | `438` | `13` | `C144` | `147` | `4` | `0` | `6` / `13` |
| `engine/export/ScoreMapBuilder.py` | `engine.export.ScoreMapBuilder` | `263` | `15` | `C69` | `111` | `2` | `1` | `0` / `8` |
| `engine/export/ScoreXMLAssembler.py` | `engine.export.ScoreXMLAssembler` | `544` | `14` | `C116` | `254` | `1` | `0` | `0` / `25` |
| `engine/export/WedgeDirectionPlanner.py` | `engine.export.WedgeDirectionPlanner` | `297` | `15` | `C163` | `86` | `4` | `0` | `1` / `14` |

### `engine/export/DirectionXMLBuilder.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BARLINE_TYPES` | `L9` | `{'double_barline', 'final_barline', 'repeat_start', 'repeat_end', 'ending_1', 'ending_2'}` |
| `_BAR_STYLE_PRIORITY` | `L10` | `(('final_barline', 'light-heavy'), ('repeat_start', 'heavy-light'), ('repeat_end', 'light-heavy'), ('double_barline', 'light-light'))` |
| `_VALID_WEDGE_TYPES` | `L16` | `frozenset({'crescendo', 'diminuendo', 'stop', 'continue'})` |
| `_VALID_TRANSIENT_DYNAMICS` | `L17` | `frozenset({'sf', 'sfz', 'sffz', 'fz', 'fp', 'sfp', 'rfz'})` |
| `_VALID_PEDAL_TYPES` | `L18` | `frozenset({'start', 'stop', 'change', 'continue', 'sostenuto', 'resume'})` |
| `_VALID_OCTAVE_ACTIONS` | `L19` | `frozenset({'up', 'down', 'stop', 'continue'})` |
| `_ENDING_BARLINE_ATTRS` | `L20` | `{('ending_1', 'left'): ('1', 'start'), ('ending_1', 'right'): ('1', 'stop'), ('ending_2', 'left'): ('2', 'start'), ('ending_2', 'right'): ('2', 'discontinue')}` |
| `_REPEAT_BARLINE_DIR` | `L24` | `{('repeat_start', 'left'): 'forward', ('repeat_end', 'right'): 'backward'}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_sanitizeXmlText` | internal | `L29` | `5` | `(text) -> str` | Strip illegal XML 1.0 control characters while preserving tab/newline/CR. |
| `_requirePositiveFinite` | internal | `L37` | `3` | `(name, val) -> float` | - |
| `_canonicalBarlineSide` | internal | `L44` | `3` | `(marker) -> str` | - |
| `_metronomeBeatUnit` | internal | `L52` | `6` | `(timeSigNum, timeSigDen) -> tuple[str, bool, float]` | - |
| `_findOpenOctaveShift` | internal | `L62` | `11` | `(measureEl, staffNum) -> tuple[str, int] \| None` | - |
| `_defaultStaffDirectionNumber` | internal | `L80` | `3` | `(staffNum) -> int` | - |
| `_resolveOctavePlacementAndNumber` | internal | `L86` | `13` | `(measureEl, shiftAction, staffNum, number, placement, shiftType, openOctaveByStaff) -> tuple...` | - |
| `_appendDynamicDirection` | internal | `L106` | `6` | `(measureEl, dynamic, staffNum, hidden, offsetDivs) -> None` | - |
| `_appendWedgeDirection` | internal | `L122` | `6` | `(measureEl, wedgeType, staffNum, hidden, number, offsetDivs) -> None` | - |
| `_appendTempoWordDirection` | internal | `L140` | `4` | `(measureEl, word, staffNum, placement, offsetDivs) -> None` | - |
| `_appendPedalDirection` | internal | `L157` | `6` | `(measureEl, pedalType, staffNum, offsetDivs) -> None` | - |
| `_appendOctaveShiftDirection` | internal | `L176` | `4` | `(measureEl, shiftAction, staffNum, number, placement, shiftType, openOctaveByStaff, offsetDi...` | - |
| `_appendHiddenTempoDirection` | internal | `L195` | `3` | `(measureEl, tempoBpm, staffNum, offsetDivs) -> None` | - |
| `_appendFormDirection` | internal | `L209` | `7` | `(measureEl, marker, staffNum) -> None` | - |
| `_appendBarlineElements` | internal | `L225` | `13` | `(measureEl, markers, location) -> None` | - |
| `_appendTempoChangeDirection` | internal | `L247` | `5` | `(measureEl, tempoBpm, label, staffNum, playbackTempoBpm, timeSigNum, timeSigDen) -> None` | - |

### `engine/export/EngravingLayoutPass.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_PEDAL_PAIR_REDUCE` | `L18` | `{('start', 'stop'): None, ('change', 'stop'): 'stop', ('stop', 'start'): 'change', ('start', 'change'): 'start', ('change', 'change'): 'change', ('start', 'start'): 'start', ('stop', 'stop'): 'stop', ('stop', 'change'...` |
| `_ARTICULATION_PRIORITY` | `L23` | `{'accent': 4, 'staccatissimo': 3, 'staccato': 2, 'tenuto': 1}` |
| `_SIMILE_ACTIVATE_RUN` | `L24` | `6` |
| `_MIN_PERSISTENT_KEY_BARS` | `L25` | `8` |
| `_OOD_ALPHA_FLOOR` | `L26` | `0.15` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_dnaEffectiveChromaticTolerance` | internal | `L29` | `5` | `(softDnaSummary) -> float` | - |
| `_requiredKeyRunBars` | internal | `L40` | `8` | `(candFifths, curFifths, globalFifths, runEnd, totalMeasures, minRun, dnaCt) -> int` | - |
| `estimateChromaticTension` | **public** | `L51` | `6` | `(graph) -> float` | - |
| `_scanKeyGapEnd` | internal | `L59` | `6` | `(seq, pos, totalMeasures, candFifths, curFifths, maxGap) -> int` | - |
| `_extendedKeyRunEnd` | internal | `L70` | `12` | `(seq, mIdx, totalMeasures, candFifths, curFifths, globalFifths) -> tuple[int, int]` | - |
| `_resolveOpeningPrintedKey` | internal | `L93` | `9` | `(seq, totalMeasures, globalKey, minRun, dnaCt) -> tuple[int, str]` | - |
| `computePrintedKeyChanges` | **public** | `L107` | `8` | `(barLocalKeys, totalMeasures, globalKey, ctEff, softDnaSummary) -> dict[int, tuple[int, str]]` | - |
| `_barTupletBeatSet` | internal | `L147` | `5` | `(evts, divisions) -> set[int]` | - |
| `planSharedTupletBeats` | **public** | `L157` | `6` | `(buckets, totalMeasures, divisions) -> dict[int, set[int]]` | - |
| `resolveTupletStyle` | **public** | `L177` | `10` | `(staffNum, posDiv, divisions, sharedTupletBeats, isBeamed, ratio, simileState) -> tuple[str...` | - |
| `_rawRhClefTarget` | internal | `L198` | `9` | `(curClef, p) -> tuple[str, str]` | - |
| `_rawLhClefTarget` | internal | `L207` | `9` | `(curClef, p) -> tuple[str, str]` | - |
| `_barOpeningBeatsPitches` | internal | `L216` | `3` | `(evts, maxDiv) -> list[int]` | - |
| `_shouldHoldDelayedClefReturn` | internal | `L220` | `12` | `(cur, nxt, evts, isRh) -> bool` | - |
| `_shouldOpenLhTrebleEarly` | internal | `L233` | `13` | `(cur, nxt, evts, isRh) -> bool` | - |
| `_rawBarClefTarget` | internal | `L243` | `4` | `(curClef, evts, isRh) -> tuple[str, str]` | - |
| `_isDeepClefSwitchBar` | internal | `L252` | `4` | `(evts, isRh) -> bool` | - |
| `_planSingleStaffBarClefs` | internal | `L259` | `9` | `(evtsByBar, initClef, isRh) -> dict[int, tuple[str, str]]` | - |
| `planGrandStaffBarClefs` | **public** | `L282` | `7` | `(buckets, totalMeasures) -> tuple[dict[int, tuple[str, str]], dict[int, tuple[str, str]]]` | - |
| `_beatNeedsClefSwitch` | internal | `L299` | `8` | `(pitches, curClef) -> tuple[str, str] \| None` | - |
| `_beatExtremeLedgerClefSwitch` | internal | `L310` | `8` | `(pitches, curClef) -> tuple[str, str] \| None` | - |
| `_beatConfirmsMidClef` | internal | `L321` | `5` | `(b, nBeats, byBeat, curClef, cand, nextBarClef) -> bool` | - |
| `_subBeatSplitMatchesClef` | internal | `L332` | `5` | `(headP, tailP, cand) -> bool` | - |
| `_findSubBeatExtremeClefSwitch` | internal | `L340` | `12` | `(beatEvts, curClef, nextBeatPitches, nextBarClef, isLastBeat) -> tuple[int, tuple[str, str]]...` | - |
| `_findBeatClefSwitch` | internal | `L362` | `4` | `(b, nBeats, divisions, byBeat, evtsByBeat, curClef, nextBarClef) -> tuple[int, tuple[str, st...` | - |
| `planMidMeasureClefs` | **public** | `L375` | `9` | `(evts, startClef, measureDivs, divisions, nextBarClef) -> dict[int, tuple[str, str]]` | - |
| `resolveChordArticulation` | **public** | `L402` | `3` | `(chordGroup) -> str` | - |
| `reducePedalActionsAtDiv` | **public** | `L413` | `4` | `(actions) -> list[str]` | - |
| `emitMidBarClefsUpTo` | **public** | `L420` | `6` | `(measureEl, staffNum, midBarClefs, usedMidClefs, posDiv) -> None` | - |
| `_isUniformTupletGroup` | internal | `L435` | `9` | `(plan, tokIdx, tupletMarks) -> bool` | - |
| `resolveTokenTupletStyle` | **public** | `L449` | `8` | `(staffNum, divisions, sharedTupletBeats, simileState, isRest, isTrip, tMark, tokPosDiv, tokB...` | - |
| `appendScoreDefaults` | **public** | `L474` | `2` | `(scoreEl, isGrandStaff) -> None` | - |
| `_mergeActiveDivSpans` | internal | `L483` | `8` | `(evts, measureDivs) -> list[tuple[int, int]]` | - |
| `computeSecondaryActiveDivs` | **public** | `L500` | `5` | `(secondaryEvtsList, measureDivs) -> list[tuple[int, int]]` | - |
| `isRestCoveredBySecondary` | **public** | `L505` | `5` | `(tokStartDiv, tokDurDivs, secActiveSpans) -> bool` | - |
| `computeMultiVoiceOverlapDivs` | **public** | `L512` | `10` | `(primaryEvts, secondaryEvtsList, measureDivs) -> list[tuple[int, int]]` | Compute sorted non-empty `[s, e)` division spans where primary and secondary voices overlap. |
| `resolveChunkSlurFlags` | **public** | `L533` | `9` | `(slurStartFlag, slurStopFlag, isFirst, isLast, isLead, nChunks, tsStart, tsStop) -> tuple[bo...` | - |
| `resolveMultiVoiceStemAndSlur` | **public** | `L544` | `6` | `(tokStartDiv, tokDurDivs, isSecondaryVoice, overlapIntervals) -> tuple[str \| None, str \| N...` | - |

### `engine/export/ExportDirectionMaps.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DOWNBEAT_ANTICIPATION_BEATS` | `L20` | `0.045` |
| `_MIN_TEMPO_BPM` | `L21` | `20.0` |
| `_BAROQUE_DNA_KEYS` | `L22` | `('bach', 'baroque', 'handel', 'scarlatti', 'vivaldi')` |
| `_ROMANTIC_DNA_KEYS` | `L23` | `('chopin', 'liszt', 'mahler', 'romantic', 'romantic_lyric', 'romantic_virtuoso', 'late_romantic')` |
| `_PLAYING_TECHNIQUES` | `L38` | `frozenset({'pizz.', 'pizz', 'arco', 'con sord.', 'con sord', 'senza sord.', 'senza sord', 'con sordino', 'senza sordino', 'sul pont.', 'sul pont', 'sul tasto', 'col legno', 'div.', 'divisi', 'unis.', 'a 2', 'solo', 't...` |
| `_DYNAMIC_TEXT_MARKERS` | `L44` | `frozenset({'cresc.', 'dim.', 'crescendo', 'diminuendo', 'poco a poco cresc.', 'poco a poco dim.', 'perdendosi', 'mancando', 'morendo', 'smorzando', 'subito p', 'subito f', 'subito pp', 'subito ff'})` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_resolvePedalStyleWeights` | internal | `L26` | `7` | `(softDnaSummary) -> tuple[float, float]` | - |
| `_validatePositiveGrid` | internal | `L50` | `7` | `(divisions, measureDivs, totalMeasures) -> None` | - |
| `_finiteSpanDivs` | internal | `L59` | `6` | `(startSec, endSec, graph, divisions, maxTotal) -> tuple[int, int] \| None` | - |
| `_timeToAbsDiv` | internal | `L71` | `6` | `(timeSec, graph, divisions) -> int` | - |
| `_snapToBeatOrBarline` | internal | `L91` | `7` | `(posDiv, divisions, measureDivs, tol) -> int` | Snap a division offset to the nearest barline or measure-relative beat boundary within `tol` divs. |
| `_buildWedgeMaps` | internal | `L110` | `1` | `(graph, validInstIds, measureDivs, totalMeasures, divisions, editorialUrtext, buckets, trans...` | - |
| `_resolvePedaledStaffIds` | internal | `L133` | `11` | `(buckets, preset) -> tuple[str, ...]` | - |
| `_measureNoteOnsets` | internal | `L150` | `5` | `(buckets, mIdx, staffIds) -> list[int]` | - |
| `_snapUnaEofTick` | internal | `L161` | `5` | `(buckets, measureDivs, totalMeasures, divisions, staffIds) -> tuple[int, int]` | - |
| `_snapUnaTickToOnset` | internal | `L174` | `9` | `(absDiv, buckets, measureDivs, totalMeasures, divisions, staffIds) -> tuple[int, int]` | - |
| `_dedupUnaCordaSpans` | internal | `L203` | `12` | `(unaSpans, measureDivs, totalMeasures, buckets, minDurDivs, minGapDivs, divisions, staffIds)...` | Deduplicate CC67 `una corda`/`tre corde` spans, snap to note onsets & promote near-barline edges. |
| `_chainSustainPedalEvents` | internal | `L240` | `8` | `(dedup, pedalMap, measureDivs, totalMeasures, minPedalDurDivs, chainGapDivs) -> None` | - |
| `_pedaledMeasureBoundaries` | internal | `L272` | `6` | `(buckets, mIdx, measureDivs, staffIds) -> tuple[list[int], bool]` | - |
| `_snapSinglePedalDiv` | internal | `L293` | `8` | `(absDiv, buckets, measureDivs, totalMeasures, isStart, staffIds) -> int` | - |
| `_snapSustainSpansToBuckets` | internal | `L317` | `5` | `(sustainSpans, buckets, measureDivs, totalMeasures, minDur, staffIds) -> list[tuple[int, int]]` | - |
| `_dedupSustainSpans` | internal | `L336` | `6` | `(sustainSpans, minDur) -> list[tuple[int, int]]` | - |
| `_dropIsolatedShortPedals` | internal | `L348` | `7` | `(dedup, divisions, chainGap) -> list[tuple[int, int]]` | - |
| `_resolvePedalDurations` | internal | `L363` | `6` | `(graph, divisions, editorialUrtext) -> tuple[int, int, int]` | - |
| `_buildPedalMaps` | internal | `L378` | `12` | `(graph, measureDivs, totalMeasures, divisions, editorialUrtext, buckets, preset) -> tuple[di...` | - |
| `_buildExpressionMap` | internal | `L425` | `14` | `(graph, totalMeasures, validInstIds) -> dict[tuple[str, int], list[str]]` | Map expressions across 3 orthogonal lanes (playing-technique, dynamic-text, character). |
| `_buildTransientDynMap` | internal | `L461` | `5` | `(graph, validInstIds, measureDivs, totalMeasures, divisions) -> dict[tuple[str, int], dict[i...` | - |
| `_buildOctaveShiftMap` | internal | `L482` | `1` | `(graph, validInstIds, measureDivs, totalMeasures, divisions, buckets) -> dict[tuple[str, int...` | Map 8va/8vb spans cleanly to beat/barline boundaries with mutual exclusion & safe pitch floor. |

### `engine/export/HarmonicPitchSpeller.py`

> Harmonic Pitch-Spelling Viterbi DP (90% Music Theory + 10% SoftDnaSummary orthographic prior).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_STEP_NAT_PC` | `L6` | `{'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}` |
| `_LETTER_IDX` | `L7` | `{'C': 0, 'D': 1, 'E': 2, 'F': 3, 'G': 4, 'A': 5, 'B': 6}` |
| `_LETTER_BASE_TPC` | `L8` | `{'F': -1, 'C': 0, 'G': 1, 'D': 2, 'A': 3, 'E': 4, 'B': 5}` |
| `_SHARP_LETTERS` | `L9` | `('F', 'C', 'G', 'D', 'A', 'E', 'B')` |
| `_FLAT_LETTERS` | `L10` | `('B', 'E', 'A', 'D', 'G', 'C', 'F')` |
| `_MINOR_SUBTONIC_BY_FIFTHS` | `L11` | `('G', 'D', 'A', 'E', 'B', 'F', 'C')` |
| `_WHITE_ENHARMONICS` | `L12` | `frozenset({('E', 1), ('B', 1), ('C', -1), ('F', -1)})` |
| `_CLASSICAL_STYLE_KEYS` | `L13` | `('classical', 'romantic', 'baroque', 'late_romantic', 'impressionist')` |
| `_VERTICAL_INTERVAL_COSTS` | `L86` | `{3: (2, -1.35, 1.5), 4: (2, -1.35, 1.5), 5: (3, -0.5, 0.5), 7: (4, -0.8, 1.2), 8: (5, -0.95, 1.15), 9: (5, -0.95, 1.15)}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_buildCandidatesByPc` | internal | `L18` | `8` | `() -> tuple[dict[int, tuple[SpellingCand, ...]], dict[int, tuple[SpellingCand, ...]]]` | - |
| `resolveDoubleAccidentalPrior` | **public** | `L38` | `7` | `(softDnaSummary) -> tuple[bool, float]` | Return `(allowDoubleAccidentals, dnaBonus)` using SoftDnaSummary as a 10% orthographic prior. |
| `_keyScaleInfo` | internal | `L50` | `7` | `(keyFifths, keyMode) -> tuple[float, set[tuple[str, int]], tuple[str, int] \| None]` | - |
| `_unaryPitchCost` | internal | `L66` | `7` | `(cand, keyCenter, diatonic, leadTone, dnaBonus) -> float` | - |
| `_pairVerticalCost` | internal | `L96` | `10` | `(pLo, cLo, pHi, cHi) -> float` | - |
| `_buildSliceStates` | internal | `L109` | `6` | `(pitches, candTable, keyCenter, diatonic, leadTone, dnaBonus, beamWidth) -> list[tuple[float...` | - |
| `_stepDirectionMatches` | internal | `L137` | `4` | `(dp, dLet) -> bool` | - |
| `_chromaticDirBias` | internal | `L141` | `7` | `(dp, prevAlt, curAlt) -> float` | - |
| `_chromaticHalfStepCost` | internal | `L148` | `15` | `(dp, dLet, prevAlt, curAlt) -> float` | - |
| `_pairTransitionCost` | internal | `L161` | `6` | `(pPrev, cPrev, pCur, cCur) -> float` | - |
| `_sliceTransitionCost` | internal | `L173` | `4` | `(prevPitches, prevState, curPitches, curState) -> float` | - |
| `_toStepAlterOctave` | internal | `L188` | `1` | `(midi, cand) -> tuple[str, int, int]` | - |
| `spellPitchSequenceViterbi` | **public** | `L194` | `13` | `(chordSlices, keyFifths, keyMode, softDnaSummary, allowDoubleAccidentals) -> list[list[tuple...` | Spell a chronological sequence of chord pitch slices via Viterbi DP over `alter in {-2..+2}`. |
| `reconcileSpellingFifths` | **public** | `L246` | `5` | `(localFifths, printedFifths) -> int` | Reconcile suppressed local fifths against printed key signature across enharmonic seam. |
| `spellMeasurePlan` | **public** | `L257` | `11` | `(plan, keyFifths, keyMode, softDnaSummary) -> dict[int, list[tuple[str, int, int]]]` | Spell all pitched tokens in a MeasureXMLEmitter voice plan with tied-note invariance. |

### `engine/export/MeasureXMLEmitter.py`

#### Classes & Complete Data Contracts

##### `_MeasureEmitContext` (`L56`)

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
| `activeWedgeHidden` | `list[bool \| None] \| None` | `-` |
| `lastSoundTempo` | `list[float \| None] \| None` | `-` |
| `lastPlaybackDyn` | `list[str \| None] \| None` | `-` |
| `pEvts` | `dict[int, list[str]]` | `-` |
| `oEvts` | `dict[int, list[str]]` | `-` |
| `uEvts` | `dict[int, list[str]]` | `-` |
| `tEvts` | `dict[int, float]` | `-` |
| `hdEvts` | `dict[int, str]` | `-` |
| `wStarts` | `dict[int, tuple[str, bool]]` | `-` |
| `wStops` | `dict[int, bool]` | `-` |
| `closeSlurAtMeasureEnd` | `bool` | `False` |
| `arpMap` | `dict[tuple[int, int], tuple[str, int]]` | `field(default_factory=dict)` |
| `graceMap` | `dict[int, list[GraceNoteSpec]]` | `field(default_factory=dict)` |
| `trEvts` | `dict[int, str]` | `field(default_factory=dict)` |
| `scoreKeyFifths` | `int \| None` | `None` |
| `openOctaveByStaff` | `dict[int \| None, tuple[str, int]] \| None` | `None` |
| `midBarClefs` | `dict[int, tuple[str, str]]` | `field(default_factory=dict)` |
| `sharedTupletBeats` | `set[int]` | `field(default_factory=set)` |
| `tupletSimileState` | `list[object] \| None` | `None` |
| `wedgeStaffNum` | `int \| None` | `None` |
| `hideFillerRests` | `bool` | `False` |
| `multiVoiceOverlaps` | `list[tuple[int, int]]` | `field(default_factory=list)` |
| `secActiveSpans` | `list[tuple[int, int]]` | `field(default_factory=list)` |
| `measureOnsetDivs` | `set[int]` | `field(default_factory=set)` |
| `accidentalState` | `dict[tuple[int \| None, str, int], int]` | `field(default_factory=dict)` |
| `spelledByTok` | `dict[int, list[tuple[str, int, int]]]` | `field(default_factory=dict)` |
| `usedPDivs` | `set[int]` | `field(default_factory=set)` |
| `usedODivs` | `set[int]` | `field(default_factory=set)` |
| `usedUDivs` | `set[int]` | `field(default_factory=set)` |
| `usedHdDivs` | `set[int]` | `field(default_factory=set)` |
| `usedTrDivs` | `set[int]` | `field(default_factory=set)` |
| `usedMidClefs` | `set[int]` | `field(default_factory=set)` |
| `usedWedgeStarts` | `set[int]` | `field(default_factory=set)` |
| `usedWedgeStops` | `set[int]` | `field(default_factory=set)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_fermataSegDivs` | internal | `L111` | `6` | `(posDiv, durDivs, isFerm) -> int \| None` | - |
| `_recordSoundTempo` | internal | `L117` | `3` | `(effBpm, isFerm) -> None` | - |
| `emitTokenTempo` | **public** | `L121` | `11` | `(tokIdxCur, posDiv, durDivs, isFerm, isRest) -> None` | - |
| `_emitOffsetDirections` | internal | `L138` | `11` | `(evts, used, posDiv, cursorDiv, isPedal) -> None` | - |
| `emitInlineDirectionsUpTo` | **public** | `L153` | `6` | `(posDiv, curCursorDiv) -> None` | - |
| `emitTransientDynsUpTo` | **public** | `L164` | `8` | `(posDiv, printedAtDiv) -> None` | - |
| `collectChronologicalWedgesUpTo` | **public** | `L175` | `8` | `(posDiv, collectStarts) -> list[tuple[int, int, object]]` | Collect `(div, kind, payload)` where `kind=0` is stop and `kind=1` is start, sorted chronologically. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_findSlurAttackChunkIdx` | internal | `L24` | `6` | `(plan, lastIdx) -> int` | - |
| `_closeOpenSlurBeforeRest` | internal | `L35` | `12` | `(ctx, plan) -> None` | R10 hard rest-barrier & EOF slur closer: close on last black pitched note (never on rests). |
| `_popHiddenDynUpTo` | internal | `L191` | `5` | `(ctx, tokPosDiv) -> str \| None` | - |
| `_maybeEmitHiddenPlaybackDyn` | internal | `L201` | `10` | `(ctx, tokPosDiv, emitDyn, offsetDivs) -> None` | - |
| `_emitVisibleDyn` | internal | `L216` | `2` | `(ctx, emitDyn) -> None` | - |
| `_emitWedgeStop` | internal | `L222` | `7` | `(ctx, wStaff, payload, offsetDivs) -> None` | - |
| `_emitWedgeStart` | internal | `L233` | `5` | `(ctx, wStaff, wt, wHid, offsetDivs) -> None` | - |
| `_emitWedgeAndDynGroup` | internal | `L243` | `12` | `(ctx, posDiv, wedges, emitDyn, emitHiddenDyn, offsetDivs) -> None` | - |
| `_collectEmptyMeasureCutDivs` | internal | `L265` | `7` | `(ctx) -> list[int]` | - |
| `_emitOffsetEmptyCut` | internal | `L272` | `9` | `(ctx, cutDiv) -> None` | - |
| `_emitEmptyVoiceMeasure` | internal | `L287` | `4` | `(ctx) -> None` | - |
| `_appendRestGap` | internal | `L300` | `2` | `(ctx, cursor, gapDivs, collectStarts, emittedTokens, plan) -> int` | - |
| `_resolveSlurTransition` | internal | `L313` | `11` | `(ctx, art, plan) -> tuple[bool, bool]` | - |
| `_resolveLeadDynAndSlur` | internal | `L326` | `11` | `(ctx, chordGroup, plan) -> tuple[str \| None, bool, bool]` | - |
| `_computeNoteDynPct` | internal | `L341` | `4` | `(cVel, emitNoteVelocity, isFirstChunk, tsStop) -> float \| None` | - |
| `_buildSingleNoteSpec` | internal | `L347` | `9` | `(ev, nIdx, cIdx, nChunks, emitNoteVelocity, slurStartFlag, slurStopFlag, allowTieFromPrev, a...` | - |
| `_buildChunkChordSpecs` | internal | `L361` | `3` | `(chordGroup, cIdx, nChunks, emitNoteVelocity, slurStartFlag, slurStopFlag, allowTieFromPrev,...` | - |
| `_collectSimultaneousChordGroup` | internal | `L369` | `8` | `(events, idx, cursor, s, measureDivs) -> tuple[list[_MeasureEvent], int]` | - |
| `_buildVoicePlan` | internal | `L383` | `13` | `(ctx, events) -> tuple[list[BeamableToken], list[tuple]]` | - |
| `_emitChordNotes` | internal | `L424` | `13` | `(ctx, tokIdx, tokPosDiv, cDivs, cType, cDots, isTrip, tMark, tNorm, tAct, tNor, tokBeams, is...` | - |
| `_emitPlannedToken` | internal | `L453` | `8` | `(ctx, plan, tokIdx, beamMap, tupletMarks, tupletNormTypes, tupletRatios, lastNoteTokIdx) ->...` | - |
| `_validateMeasureGrid` | internal | `L482` | `5` | `(measureDivs, divisions) -> None` | - |
| `_resolveFermataTokenIdx` | internal | `L487` | `6` | `(plan, fermataEnd) -> int` | - |
| `_d` | internal | `L494` | `2` | `(val) -> dict` | - |
| `_emitVoiceMeasure` | internal | `L498` | `8` | `(measureEl, events, measureDivs, voice, timeSigNum, timeSigDen, divisions, dynState, slurSta...` | - |

### `engine/export/MscxLayoutPatcher.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DETERMINISTIC_ZIP_DATE` | `L11` | `(2020, 1, 1, 0, 0, 0)` |
| `_DURATION_FRACS` | `L12` | `{'long': Fraction(4, 1), 'breve': Fraction(2, 1), 'whole': Fraction(1, 1), 'half': Fraction(1, 2), 'quarter': Fraction(1, 4), 'eighth': Fraction(1, 8), '16th': Fraction(1, 16), '32nd': Fraction(1, 32), '64th': Fractio...` |
| `_GRACE_TAGS` | `L18` | `frozenset({'appoggiatura', 'acciaccatura', 'grace4', 'grace8', 'grace16', 'grace32', 'grace8after', 'grace16after', 'grace32after'})` |
| `_INVIS_DYN_CLEAR_SP` | `L22` | `{'p': 1.25, 'f': 1.25, 'pp': 1.75, 'mp': 1.75, 'mf': 1.75, 'ff': 1.75, 'fp': 1.75, 'sf': 1.75, 'fz': 1.75, 'ppp': 2.2, 'fff': 2.2, 'sfz': 2.2, 'rfz': 2.2, 'sfp': 2.2, 'rf': 2.2, 'sffz': 2.55, 'pppp': 2.55, 'ffff': 2.55}` |
| `_MSS_HAIRPIN_DEFAULTS` | `L27` | `(('snapToDynamics', '1'), ('dynamicsHairpinsAutoCenterOnGrandStaff', '1'), ('autoplaceHairpinDynamicsDistance', '0.5'), ('hairpinMinDistance', '0.8'), ('dynamicsMinDistance', '0.8'))` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_patchStyleTag` | internal | `L36` | `3` | `(xmlText, tag, value) -> tuple[str, bool]` | - |
| `_copyZipInfoDet` | internal | `L47` | `1` | `(info) -> zipfile.ZipInfo` | - |
| `_extractXmlTupletMeta` | internal | `L54` | `11` | `(xmlPath) -> dict[tuple[int, int, int], tuple[str \| None, str \| None, str \| None]]` | - |
| `_setChildText` | internal | `L73` | `2` | `(parent, tag, val) -> None` | - |
| `_applyTupletPatchesToRoot` | internal | `L80` | `10` | `(root, xmlMeta) -> bool` | - |
| `_parseFrac` | internal | `L106` | `3` | `(text) -> Fraction` | - |
| `_fmtSp` | internal | `L111` | `2` | `(val) -> str` | - |
| `_invisDynClearSp` | internal | `L117` | `2` | `(subtype, isShortSpan) -> float` | - |
| `_measureLengthsForStaff` | internal | `L122` | `8` | `(measures) -> list[Fraction]` | - |
| `_chordOrRestDuration` | internal | `L134` | `11` | `(el, measureLen, tupletStack) -> Fraction` | - |
| `_normalizeMeasureTick` | internal | `L152` | `5` | `(mIdx, tick, measureLens) -> tuple[int, Fraction]` | - |
| `_recordSpannerHairpin` | internal | `L163` | `5` | `(el, mIdx, tick, measureLens, hairpins) -> None` | - |
| `_scanVoiceForDynAndHairpins` | internal | `L181` | `14` | `(voiceEl, mIdx, measureLens, invisDyns, hairpins) -> None` | - |
| `_setPointAttr` | internal | `L209` | `4` | `(parent, tag, xStr, yStr) -> bool` | - |
| `_applyHairpinSegmentOffsets` | internal | `L221` | `10` | `(hpEl, dL, dR) -> bool` | - |
| `_hairpinSpanFrac` | internal | `L242` | `3` | `(startPos, endPos, measureLens) -> Fraction` | - |
| `_applyHairpinPatchesToRoot` | internal | `L254` | `9` | `(root) -> bool` | - |
| `_serializeMscx` | internal | `L277` | `1` | `(root) -> bytes` | - |
| `_patchMscxTuplets` | internal | `L282` | `3` | `(mscxBytes, xmlMeta) -> tuple[bytes, bool]` | - |
| `_patchMscxHairpinDynamics` | internal | `L293` | `2` | `(mscxBytes) -> tuple[bytes, bool]` | - |
| `_patchMscxScoreXml` | internal | `L300` | `3` | `(mscxBytes, xmlMeta) -> tuple[bytes, bool]` | - |
| `_applyMsczEntryPatches` | internal | `L311` | `10` | `(entries, xmlMeta, maxAkkoladeDistance, staffDistance) -> tuple[list[tuple[zipfile.ZipInfo,...` | - |
| `patchMsczLayoutStyle` | **public** | `L341` | `7` | `(msczPath, maxAkkoladeDistance, staffDistance, xmlPath) -> bool` | - |

### `engine/export/MusicXMLWriter.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DETERMINISTIC_ZIP_DATE` | `L34` | `(2020, 1, 1, 0, 0, 0)` |
| `_VALID_RED_NOTE_PLAYBACK` | `L35` | `frozenset({'off', 'on'})` |
| `_RED_RGB_STR` | `L36` | `(str(ADVISORY_RED_RGB[0]), str(ADVISORY_RED_RGB[1]), str(ADVISORY_RED_RGB[2]))` |

#### Classes & Complete Data Contracts

##### `BatchExportSpec` (`L40`) — One score target for single-process batched `exportCandidateGraphBatch`.

| Field | Type | Default |
|---|---|---|
| `graph` | `CandidateNoteGraph` | `-` |
| `preset` | `InstrumentationPreset` | `-` |
| `outMusicxml` | `str \| Path` | `-` |
| `outMscz` | `str \| Path \| None` | `None` |
| `title` | `str` | `'SaveMyMusic Recovered Score'` |
| `lockedTotalMeasures` | `int \| None` | `None` |
| `editorialUrtext` | `bool` | `False` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_hasAdvisoryRedNote` | internal | `L52` | `10` | `(graph) -> bool` | - |
| `_assertTrackAFirewall` | internal | `L71` | `3` | `(graph, editorialUrtext) -> None` | Hard Track-A Firewall: advisory red notes are strictly forbidden on non-editorial Track A. |
| `_validateWriteInputs` | internal | `L79` | `9` | `(graph, preset, exportCfg, lockedTotalMeasures, editorialUrtext) -> tuple[ExportConfig, int,...` | - |
| `_isMscxRedColor` | internal | `L103` | `3` | `(el) -> bool` | - |
| `_isMscxRedNote` | internal | `L110` | `3` | `(noteEl) -> bool` | - |
| `_applyRedNotePolicyToMscxBytes` | internal | `L117` | `15` | `(mscxBytes, redNotePlayback, entryName, msczPath) -> tuple[bytes, int, bool]` | - |
| `_copyDeterministicZipInfo` | internal | `L153` | `1` | `(info) -> zipfile.ZipInfo` | - |
| `_atomicWriteZip` | internal | `L164` | `4` | `(dst, entries) -> None` | - |
| `applyRedNotePlaybackPolicyToMscz` | **public** | `L179` | `14` | `(msczPath, redNotePlayback, expectedMinRedNotes) -> int` | Atomically apply `<play>0\\|1</play>` on `#CC0000` `<Note>` elements inside `.mscz` with deterministic ZipInfo. |
| `_applyRedNoteXmlPlaybackParity` | internal | `L219` | `7` | `(score, ident, redNotePlayback) -> None` | Sync MusicXML 4.0 red-note playback metadata with `.mscz` without adding `dynamics` attr. |
| `_atomicWriteText` | internal | `L234` | `3` | `(dst, text) -> None` | - |
| `writeMusicxmlScore` | **public** | `L248` | `4` | `(graph, preset, outMusicxml, title, exportCfg, lockedTotalMeasures, editorialUrtext) -> Path` | Serialize a CandidateNoteGraph into publication-clean MusicXML 4.0. |
| `_maybeApplyAcousticLayer` | internal | `L290` | `8` | `(msczResult, graph, preset, exportCfg) -> None` | - |
| `_countXmlRedNotes` | internal | `L327` | `3` | `(xmlPath) -> int` | - |
| `_postprocessMscz` | internal | `L332` | `5` | `(msczPath, graph, preset, exportCfg, editorialUrtext, xmlPath) -> None` | - |
| `exportCandidateGraph` | **public** | `L350` | `3` | `(graph, preset, outMusicxml, outMscz, title, exportCfg, musescorePath, lockedTotalMeasures,...` | Write MusicXML 4.0 and optionally convert to native `.mscz` via MuseScore 4 CLI. |
| `_preflightValidateBatch` | internal | `L378` | `5` | `(specs, exportCfg) -> None` | - |
| `exportCandidateGraphBatch` | **public** | `L393` | `7` | `(specs, exportCfg, musescorePath) -> list[tuple[Path, Path \| None]]` | Write multiple MusicXML 4.0 scores and convert all `.mscz` targets in 1x `MuseScore4.exe -j`. |

### `engine/export/NoteXMLBuilder.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `ADVISORY_RED_RGB` | `L31` | `(204, 0, 0)` |
| `ADVISORY_RED_HEX` | `L32` | `f'#{ADVISORY_RED_RGB[0]:02X}{ADVISORY_RED_RGB[1]:02X}{ADVISORY_RED_RGB[2]:02X}'` |
| `_NON_BEAMABLE_TYPES` | `L33` | `frozenset({'whole', 'half', 'quarter', 'breve', 'long'})` |
| `_SHARP_ORDER` | `L34` | `('F', 'C', 'G', 'D', 'A', 'E', 'B')` |
| `_FLAT_ORDER` | `L35` | `('B', 'E', 'A', 'D', 'G', 'C', 'F')` |
| `_ALTER_TO_ACCIDENTAL` | `L36` | `{-2: 'flat-flat', -1: 'flat', 0: 'natural', 1: 'sharp', 2: 'double-sharp'}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_keySignatureAlter` | internal | `L39` | `5` | `(step, fifths) -> int` | - |
| `_activeMeasureAlter` | internal | `L48` | `9` | `(measureEl, step, octave, refFifths, staffNum) -> int` | - |
| `_resolveAccidentalText` | internal | `L63` | `6` | `(measureEl, pitchInfo, refFifths, tieStop, staffNum, accidentalState) -> str \| None` | - |
| `_hasOpenTupletInMeasure` | internal | `L80` | `6` | `(measureEl, voice) -> bool` | - |
| `_prevNoteHasTimeMod` | internal | `L95` | `4` | `(measureEl, voice) -> bool` | - |
| `_appendPitchOrRest` | internal | `L103` | `5` | `(noteEl, midiPitch, measureRest, keyFifths, keyMode, melodicDir, spelledPitch) -> tuple[str,...` | - |
| `_appendPitchedNotations` | internal | `L123` | `8` | `(notations, tieStart, tieStop, articulation, slurStart, slurStop, slurNumber, hasArt, isAdvi...` | - |
| `_resolveNotationFlags` | internal | `L152` | `10` | `(isPitched, chord, tieStop, articulation, slurStart, slurStop, tupletMark, fermata, measureR...` | - |
| `_buildTupletAttrs` | internal | `L164` | `7` | `(tupletMark, bracketTuplet, tupletPlacement, tupletShowNumber) -> dict[str, str]` | - |
| `_appendNoteNotations` | internal | `L178` | `10` | `(noteEl, isPitched, chord, tieStart, tieStop, articulation, slurStart, slurStop, slurNumber,...` | - |
| `_appendNoteTimingAndBeams` | internal | `L204` | `15` | `(noteEl, isPitched, chord, nType, dots, emitTimeMod, tripletNormalType, tupletActual, tuplet...` | - |
| `_resolveTupletEmission` | internal | `L231` | `8` | `(measureEl, voice, chord, measureRest, isTriplet, tupletMark, tupletActual, tupletNormal) ->...` | - |
| `_buildNoteAttributes` | internal | `L246` | `8` | `(isPitched, tieStop, playbackDynamicsPct, isAdvisoryRedNote, hideRest) -> dict[str, str]` | - |
| `_validateNoteTiming` | internal | `L261` | `5` | `(divs, voice, tupletActual, tupletNormal) -> None` | - |
| `_appendDurationAndTies` | internal | `L266` | `4` | `(noteEl, divs, isPitched, tieStart, tieStop) -> None` | - |
| `_appendNoteElement` | internal | `L276` | `5` | `(measureEl, midiPitch, divs, nType, dots, voice, tieStart, tieStop, chord, articulation, slu...` | - |

### `engine/export/OctaveShiftPlanner.py`

> Beat/barline-snapped `8va`/`8vb` octave-shift span planning and pitch-safety checks.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_EXTREME_8VA_TRIGGER_MIDI` | `L10` | `95` |
| `_SUPER_EXTREME_8VA_MIDI` | `L11` | `96` |
| `_EXTREME_8VB_TRIGGER_MIDI` | `L12` | `27` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_spanBucketPitchSummary` | internal | `L15` | `8` | `(buckets, instId, sAbs, eAbs, measureDivs) -> tuple[int, int, int]` | - |
| `_spanHasSafeBucketPitches` | internal | `L36` | `8` | `(buckets, instId, sAbs, eAbs, measureDivs, is8va, minSafeHigh, maxSafeLow, requireNotes, min...` | - |
| `_spanHasExtreme8vaPeak` | internal | `L48` | `8` | `(buckets, instId, sAbs, eAbs, measureDivs, is8va) -> bool` | - |
| `_barHasOctavePeak` | internal | `L61` | `7` | `(buckets, instId, mIdx, is8va, highPeak, lowPeak) -> bool` | - |
| `_trimTrailingNonPeakBars` | internal | `L72` | `8` | `(sAbs, eAbs, iid, sType, measureDivs, minSpanDivs, buckets) -> tuple[int, int]` | - |
| `_mergeSameTypeOctaveSpans` | internal | `L90` | `10` | `(spans, iid, sType, divisions, measureDivs, buckets, cadBars) -> list[tuple[int, int, str]]` | - |
| `_resolveMutuallyExclusiveOctaveSpans` | internal | `L110` | `6` | `(spans, minSpanDivs, divisions, measureDivs, iid, buckets) -> list[tuple[int, int, str]]` | - |
| `_cadenzaBarsByInst` | internal | `L125` | `4` | `(graph) -> dict[str, set[int]]` | - |
| `_splitSpanAroundCadenzaBars` | internal | `L135` | `11` | `(sAbs, eAbs, cadBars, measureDivs) -> list[tuple[int, int]]` | - |
| `closeOpenSpannersForCadenza` | **public** | `L157` | `10` | `(mEl, openOctaveByStaff, activeWedgeRh, activeWedgeLh, activeWedgeRhHid, activeWedgeLhHid) -...` | Close any open wedges and 8va/8vb octave-shift spanners cleanly before a cadenza measure. |
| `_collectRawOctaveSpans` | internal | `L179` | `10` | `(graph, validInstIds, measureDivs, divisions, maxTotal, minSpanDivs, buckets, finiteSpanFn,...` | - |
| `planOctaveShiftMap` | **public** | `L212` | `6` | `(graph, validInstIds, measureDivs, totalMeasures, divisions, buckets, finiteSpanFn, snapFn)...` | Map 8va/8vb spans cleanly to beat/barline boundaries with 1-beat extreme-ledger (>=95) support. |

### `engine/export/OrnamentXMLBuilder.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `CADENZA_DIV_SCALE` | `L19` | `20` |
| `CADENZA_DIVISIONS` | `L20` | `480` |
| `_MAX_CADENZA_DIV_SCALE` | `L21` | `4096` |
| `_CADENZA_CHORD_GAP_SEC` | `L22` | `0.022` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `buildOrnamentEmitMaps` | **public** | `L25` | `13` | `(graph, measureDivs, totalMeasures) -> tuple[dict[tuple[str, int, int], dict[tuple[int, int]...` | Index per-(staff, voice, measure) arpeggiates, leading graces, and cadenza bars. |
| `appendLeadingGraces` | **public** | `L66` | `12` | `(measureEl, graces, voice, staffNum, keyFifths, keyMode, scoreKeyFifths) -> None` | Emit zero-duration MusicXML 4.0 `<grace slash='yes\\|no'/>` notes right before their host. |
| `attachArpeggiateToLastNote` | **public** | `L97` | `6` | `(measureEl, direction, number) -> None` | Attach `<arpeggiate direction='up\\|down' number='N'/>` to the just-emitted `<note>`. |
| `appendDivisionsChange` | **public** | `L114` | `1` | `(measureEl, divisions) -> None` | Switch `<attributes><divisions>` locally at a measure boundary. |
| `_groupCadenzaStrikes` | internal | `L120` | `3` | `(notes) -> list[list[NoteEvent]]` | - |
| `_emitCadenzaTempoDir` | internal | `L132` | `9` | `(measureEl, staffNum, timeSigNum, timeSigDen, fallbackBpm, tempoChangeEvent, hiddenBeatTempo...` | - |
| `_resolveCadenzaNotes` | internal | `L160` | `7` | `(orn, graph) -> list[NoteEvent]` | - |
| `computeCadenzaMeasureDivScale` | **public** | `L168` | `6` | `(rhCad, lhCad, graph, measureDivs) -> int` | Compute minimal exact LCM division scale so all cadenza voices have uniform integer durations. |
| `_emitCadenzaPedalAndUna` | internal | `L190` | `13` | `(measureEl, staffNum, pedalEvents, unaCordaEvents, usedPed, usedUna, curScaledDiv, divScale,...` | - |
| `_groupsPitchBounds` | internal | `L215` | `5` | `(groups) -> tuple[int, int]` | - |
| `_shouldSwitchCadenzaToTreble` | internal | `L227` | `6` | `(remCount, curLo, remLo, remHi) -> bool` | - |
| `_shouldSwitchCadenzaToBass` | internal | `L233` | `6` | `(remCount, curHi, remLo, remHi) -> bool` | - |
| `_resolveCadenzaMidClef` | internal | `L239` | `7` | `(curClef, groups, grpIdx) -> tuple[str, str] \| None` | - |
| `_appendCadenzaClefChange` | internal | `L256` | `2` | `(measureEl, staffNum, clef) -> None` | - |
| `_emitCadenzaHeaderDirections` | internal | `L262` | `6` | `(measureEl, staffNum, timeSigNum, timeSigDen, fallbackBpm, tempoChangeEvent, hiddenBeatTempo...` | - |
| `_fullBarNoteType` | internal | `L285` | `4` | `(beatsPerMeasure) -> tuple[str, bool]` | - |
| `_appendFullBarCompanionNoteXml` | internal | `L295` | `6` | `(measureEl, note, dur, voice, staffNum, isChord, beatsPerMeasure, keyFifths, keyMode, scoreK...` | - |
| `_appendCadenzaNoteXml` | internal | `L325` | `13` | `(measureEl, note, dur, voice, staffNum, isChord, nGroups, normalSixteenths, grpIdx, keyFifth...` | - |
| `emitCadenzaMeasureVoice` | **public** | `L369` | `9` | `(measureEl, orn, graph, measureDivs, voice, staffNum, keyFifths, keyMode, scoreKeyFifths, dy...` | Emit a `cadenza_fioritura` staff with LCM-scaled divisions, proportional pedals, and mid-bar clef carry-over. |

### `engine/export/ScoreMapBuilder.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_T` | `L17` | `TypeVar('_T')` |
| `_MIN_TEMPO_BPM` | `L18` | `20.0` |

#### Classes & Complete Data Contracts

##### `_ScoreMaps` (`L22`)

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
| `hiddenDynByInstMeasure` | `dict[tuple[str, int], dict[int, str]]` | `-` |
| `formByMeasure` | `dict[int, list[FormMarkerEvent]]` | `-` |
| `useSphereVelocity` | `bool` | `-` |
| `arpMaps` | `dict[tuple[str, int, int], dict[tuple[int, int], tuple[str, int]]]` | `-` |
| `graceMaps` | `dict[tuple[str, int, int], dict[int, list[GraceNoteSpec]]]` | `-` |
| `cadenzaByStaffBar` | `dict[tuple[str, int], OrnamentEvent]` | `-` |
| `transientDynMap` | `dict[tuple[str, int], dict[int, str]]` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_computeTotalMeasures` | internal | `L46` | `6` | `(graph, measureDivs, beatsPerMeasure, stepBeats) -> int` | - |
| `_bucketGraphEvents` | internal | `L63` | `10` | `(graph, validInstIds, measureDivs, totalMeasures, divisions, cfg) -> dict[tuple[str, int, in...` | - |
| `_buildBeatIndexedMap` | internal | `L103` | `7` | `(seq, measureDivs, totalMeasures, divPerBeat, cast, downbeatBeatIndices, beatsPerBar) -> dic...` | Map beat-indexed values onto exact `(measureIdx, divInMeasure)` with 0 drift on odd `/8` & pickup meters. |
| `_isHiddenTempoContradiction` | internal | `L124` | `15` | `(label, mIdx, hiddenTempoByM) -> bool` | - |
| `_filterContradictoryTempoWords` | internal | `L146` | `13` | `(tempoWords, tempoChangeByM, hiddenTempoByM) -> dict[int, list[str]]` | Suppress `accel.`/`rit.` contradicting either printed metronomes or actual emitted `beatTemposBpm`. |
| `_collectMeasureMarkers` | internal | `L176` | `11` | `(graph, totalMeasures, measureDivs, divisions, dropOutOfRange, hiddenTempoByM) -> tuple[dict...` | - |
| `_buildInstBeatDynMap` | internal | `L209` | `6` | `(byInst, validInstIds, measureDivs, totalMeasures, divPerBeat, downbeatBeatIndices, beatsPer...` | - |
| `_prepareScoreMaps` | internal | `L222` | `13` | `(graph, preset, divisions, cfg, lockedTotalMeasures, editorialUrtext) -> _ScoreMaps` | - |

### `engine/export/ScoreXMLAssembler.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MELODIC_MIDI_CHANNELS` | `L23` | `(1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_joinUniqueWords` | internal | `L26` | `5` | `(groups) -> str` | - |
| `_isGrandStaffPiano` | internal | `L39` | `3` | `(preset) -> bool` | - |
| `_shouldCloseSlurAtBarEnd` | internal | `L43` | `12` | `(buckets, instId, voiceIdx, mIdx, totalMeasures) -> bool` | R10: Close open slurs cleanly at EOF, polyphonic bar splits, or when next bar starts with a rest. |
| `_writtenKeyFifths` | internal | `L59` | `5` | `(concertFifths, transposeSemitones) -> int` | - |
| `_appendScorePart` | internal | `L72` | `1` | `(partList, pid, name, abbr, sound, channel, program, volume) -> None` | - |
| `_appendStaffClefChange` | internal | `L87` | `1` | `(mEl, staffNum, clef) -> None` | - |
| `_appendKeyChangeAttributes` | internal | `L92` | `1` | `(mEl, fifths, mode) -> None` | - |
| `_appendMeasureAttributes` | internal | `L97` | `8` | `(mEl, graph, divisions, staves, clefs, transposeSemitones, keyFifths, keyMode) -> None` | - |
| `_appendBackup` | internal | `L125` | `1` | `(mEl, measureDivs) -> None` | - |
| `_allVoiceEvents` | internal | `L129` | `2` | `(buckets, instId, mIdx) -> list[_MeasureEvent]` | - |
| `_collectMeasureOnsetDivs` | internal | `L136` | `4` | `(buckets, instIds, mIdx) -> set[int]` | - |
| `_emitSecondaryVoices` | internal | `L142` | `4` | `(mEl, instId, mIdx, voiceOffset, staffNum, slurOffset, locFifths, locMode, graph, smaps, slu...` | - |
| `_emitGrandStaffMeasureAttrs` | internal | `L174` | `7` | `(mEl, mIdx, targetDivs, curDivs, printedKey, targetRhClef, targetLhClef, rhClef, lhClef, gra...` | - |
| `_resolveGrandStaffTargetClefs` | internal | `L201` | `5` | `(mIdx, rhClef, lhClef, rhBarClefs, lhBarClefs, buckets) -> tuple[tuple[str, str], tuple[str,...` | - |
| `_writeGrandStaffPiano` | internal | `L211` | `12` | `(score, partList, graph, preset, smaps) -> None` | - |
| `_scaleEventsForCadenza` | internal | `L281` | `2` | `(evts, divScale) -> list[_MeasureEvent]` | - |
| `_scaleDirMapForCadenza` | internal | `L285` | `4` | `(dMap, divScale) -> dict[int, list[str]] \| None` | - |
| `_emitGrandStaffCadenzaVoices` | internal | `L291` | `5` | `(mEl, mIdx, rhCad, lhCad, graph, smaps, dynState, lastSoundTempo, locKey, scoreKeyFifths, di...` | - |
| `_emitGrandStaffMeasureVoices` | internal | `L343` | `14` | `(mEl, mIdx, mForms, graph, smaps, dynState, slurs, lastSoundTempo, lastPlaybackDyn, activeWe...` | - |
| `_partAcceptsPedals` | internal | `L418` | `6` | `(inst, preset) -> bool` | - |
| `_transposeMeasureEvents` | internal | `L425` | `6` | `(events, transposeSemitones) -> list[_MeasureEvent]` | - |
| `_writeMultipartEnsemble` | internal | `L433` | `8` | `(score, partList, graph, preset, smaps) -> None` | - |
| `_emitEnsembleMeasureHeaders` | internal | `L458` | `7` | `(mEl, mIdx, pIdx, instId, mForms, smaps) -> None` | - |
| `_emitEnsembleMeasureAttrs` | internal | `L474` | `4` | `(mEl, mIdx, curLocalKey, pKey, curPrintedFifths, tSemi, inst, graph, divisions) -> int` | - |
| `_writeSingleEnsemblePart` | internal | `L491` | `13` | `(score, pid, pIdx, inst, graph, preset, smaps) -> None` | - |

### `engine/export/WedgeDirectionPlanner.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DYN_RANK` | `L7` | `{'ppp': 1, 'pp': 2, 'p': 3, 'mp': 4, 'mf': 5, 'f': 6, 'ff': 7, 'fff': 8}` |
| `_RANK_TO_DYN` | `L8` | `{v: k for k, v in _DYN_RANK.items()}` |
| `_TRANSIENT_FLOOR_RANK` | `L9` | `{'fp': 3, 'sfp': 3}` |
| `_DIM_TEXT_KEYS` | `L10` | `('dim.', 'diminuendo', 'morendo', 'perdendosi', 'smorzando', 'mancando')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_collectMeasureVisBarriers` | internal | `L13` | `9` | `(iid, mIdx, base, buckets, transientDynMap, visBarriers, transientDivs, lastVis) -> str \| None` | - |
| `_collectMeasureHidBarriers` | internal | `L33` | `15` | `(iid, mIdx, base, hiddenDynByMeasure, hiddenDynByInstMeasure, visBarriers, hidBarriers, last...` | - |
| `_collectDynamicBarriers` | internal | `L58` | `2` | `(iid, buckets, transientDynMap, hiddenDynByMeasure, hiddenDynByInstMeasure, measureDivs, tot...` | - |
| `_rankAtOrBefore` | internal | `L81` | `10` | `(pos, primary, fallback) -> int` | - |
| `_effectiveStartRank` | internal | `L95` | `3` | `(pos, visBarriers, hidBarriers) -> int` | - |
| `_pairContradictsSlope` | internal | `L103` | `7` | `(wType, rStart, rEnd, rejectEqual) -> bool` | - |
| `_nextBarrierRank` | internal | `L113` | `6` | `(pos, maxDiv, visBarriers, hidBarriers) -> int` | - |
| `_isSlopeContradictory` | internal | `L123` | `10` | `(wType, a, b, isPostSplit, isSubHid, visBarriers, hidBarriers, transientDivs, divisions) ->...` | - |
| `_splitSingleWedgeAtBarriers` | internal | `L147` | `12` | `(sAbs, eAbs, wType, isHid, divisions, visBarriers, hidBarriers, transientDivs) -> list[tuple...` | - |
| `_trimSpanAtCadenzaBars` | internal | `L170` | `6` | `(sAbs, eAbs, measureDivs, cadenzaBars) -> tuple[int, int] \| None` | - |
| `_wordClashesWithWedge` | internal | `L185` | `11` | `(txt, wType, isHid, atStartBar) -> bool` | - |
| `_contradictsExprWords` | internal | `L194` | `7` | `(iid, sAbs, eAbs, wType, measureDivs, exprWordsMap, isHid) -> bool` | - |
| `_hasUnanchoredOppositeAbutment` | internal | `L215` | `10` | `(sAbs, eAbs, wType, isHid, accepted, anchorDivs) -> bool` | - |
| `_selectNonOverlappingWedges` | internal | `L229` | `8` | `(spans, minSpan, anchorDivs) -> list[tuple[int, int, str, bool]]` | - |
| `planWedgeMaps` | **public** | `L245` | `15` | `(graph, validInstIds, measureDivs, totalMeasures, divisions, finiteSpanFn, editorialUrtext,...` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [50. Duration Decomposer & Tuplet Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) | Next: [52. Residual Heatmap Diagnostics](52-Residual-Heatmap-Diagnostics.md)
