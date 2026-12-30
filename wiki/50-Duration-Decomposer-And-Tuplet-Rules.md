# 50. Duration Decomposer & Tuplet/Sextuplet Rules

> Exact integer division decomposition, bar-midpoint tie splitting, 6:4 sextuplet grouping, and fermata tempo realization in `DurationDecomposer.py`.

## Exact Integer Division Arithmetic (`divisions = 24`)

Using `divisionsPerQuarter = 24` (`96` divisions per `4/4` measure) gives exact integer representations for EVERY standard and tuplet subdivision without floating-point rounding drift:

| Duration | Divisions (`divs`) | MusicXML `<type>` + `<dot/>` | Tuplet Ratio |
|---|---:|---|---|
| Whole | `96` | `whole` | - |
| Dotted Half / Half | `72` / `48` | `half` + dot / `half` | - |
| Dotted Quarter / Quarter | `36` / `24` | `quarter` + dot / `quarter` | - |
| Dotted 8th / 8th | `18` / `12` | `eighth` + dot / `eighth` | - |
| Triplet 8th | `8` | `eighth` | `3:2` |
| 16th | `6` | `16th` | - |
| Sextuplet 16th | `4` | `16th` | `6:4` |
| 32nd | `3` | `32nd` | - |

## Engraving Rules Implemented

- **Bar-Midpoint Splitting (`_decomposeWithMidpoint`)**: In `4/4` time, durations crossing the invisible Beat 3 midpoint (`div = 48`) are split cleanly into tied rhythmic atoms so syncopations stay legible to sight-readers.
- **True `6:4` Beamed Sextuplet Marks (`_computeTupletMarks`)**: Groups six contiguous `4`-div 16th tokens within a quarter beat into a single clean `6:4` sextuplet (`tupletActual=6, tupletNormal=4`) instead of clunky paired `3` + `3` brackets.
- **MuseScore Fermata Tempo Compensation (`computeTokenEffectiveTempo`)**: Accounts for `MUSESCORE_FERMATA_STRETCH` so `<fermata/>` notation realizes exact acoustic duration during MuseScore 4 playback.

## Mathematical Formulations & Exact Greedy-Exact Duration Decomposition

`DurationDecomposer.py` decomposes any positive integer division count `D > 0` into a **minimal sequence of valid MusicXML notehead durations** `\{d_1, \dots, d_k\}` (including dotted durations, midpoint barline splits, half-beat triplet spans, and exact tuplet ratios `a : b`):

$$
D = \sum_{j=1}^{k} d_j, \qquad d_j \in \mathcal{D}_{\text{valid}}(\texttt{divisions}) \implies \text{exact visual sum with } 0 \text{ rounding error}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 7: MusicXML & MS4 Export**
- **Owned Tree Nodes**: `2` module(s) (`DurationDecomposer.py, __init__.py`)
- **Graphify Community Membership**: `Community 2`, `Community 106`, `Community 115`
- **Live AST Footprint**: `26` Graphify symbol nodes, `170` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_export_MeasureXMLEmitter_py["MeasureXMLEmitter.py (8)"]
    UP_engine_export_MusicXMLWriter_py["MusicXMLWriter.py (2)"]
    UP_engine_export_DirectionXMLBuilder_py["DirectionXMLBuilder.py (1)"]
    UP_engine_export_EngravingLayoutPass_py["EngravingLayoutPass.py (1)"]
    UP_engine_export_ScoreMapBuilder_py["ScoreMapBuilder.py (1)"]
    UP_engine_export_ScoreXMLAssembler_py["ScoreXMLAssembler.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_export_DurationDecomposer_py["DurationDecomposer.py"]
    OW_engine_export___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_export_MusicXMLWriter_py["MusicXMLWriter.py (5)"]
    DN_engine_export_AcousticLayer_py["AcousticLayer.py (4)"]
    DN_engine_export_ResidualHeatmap_py["ResidualHeatmap.py (4)"]
  end
  UP_engine_export_MeasureXMLEmitter_py --> OW_engine_export_DurationDecomposer_py
  UP_engine_export_MusicXMLWriter_py --> OW_engine_export_DurationDecomposer_py
  UP_engine_export_DirectionXMLBuilder_py --> OW_engine_export_DurationDecomposer_py
  UP_engine_export_EngravingLayoutPass_py --> OW_engine_export_DurationDecomposer_py
  UP_engine_export_ScoreMapBuilder_py --> OW_engine_export_DurationDecomposer_py
  UP_engine_export_ScoreXMLAssembler_py --> OW_engine_export_DurationDecomposer_py
  OW_engine_export___init___py --> DN_engine_export_MusicXMLWriter_py
  OW_engine_export___init___py --> DN_engine_export_AcousticLayer_py
  OW_engine_export___init___py --> DN_engine_export_ResidualHeatmap_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/export/MeasureXMLEmitter.py` | `8` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/MusicXMLWriter.py` | `2` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/DirectionXMLBuilder.py` | `1` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/EngravingLayoutPass.py` | `1` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/ScoreMapBuilder.py` | `1` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/ScoreXMLAssembler.py` | `1` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/export/MusicXMLWriter.py` | `5` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/AcousticLayer.py` | `4` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/export/ResidualHeatmap.py` | `4` | [52-Residual-Heatmap-Diagnostics](52-Residual-Heatmap-Diagnostics.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_duration_decomposer_unit.py` | `12` |
| `tests/test_w4d2_04_export_xml_integrity.py` | `3` |
| `tests/test_w4d_core_remediation.py` | `3` |
| `tests/test_wave1_t1_t4_bugfixes.py` | `3` |
| `tests/test_w4d2_03_bargrid_structure_and_frontend.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/export/DurationDecomposer.py` | `engine.export.DurationDecomposer` | `474` | `14` | `C115` | `157` | `5` | `0` | `1` / `23` |
| `engine/export/__init__.py` | `engine.export` | `31` | `0` | `C106` | `13` | `0` | `0` | `0` / `0` |

### `engine/export/DurationDecomposer.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DURATION_TABLE` | `L7` | `[(96, 'whole', 0), (72, 'half', 1), (48, 'half', 0), (36, 'quarter', 1), (24, 'quarter', 0), (18, 'eighth', 1), (12, 'eighth', 0), (9, '16th', 1), (6, '16th', 0), (3, '32nd', 0)]` |
| `_SUB_32ND_TABLE` | `L21` | `[(2, '32nd', 0, '32nd'), (1, '64th', 0, '64th')]` |
| `_VALID_DYNAMICS` | `L26` | `{'ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff'}` |
| `MUSESCORE_FERMATA_STRETCH` | `L29` | `2.0` |
| `_METER_SPLIT_RULES` | `L222` | `{(4, 4, 96): ((48,), frozenset({(0, 96), (0, 72), (24, 72)})), (2, 2, 96): ((48,), frozenset({(0, 96), (0, 72), (24, 72)})), (3, 4, 72): ((24, 48), frozenset({(0, 72), (0, 48), (24, 72), (12, 36), (36, 60)})), (2, 4, ...` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validatePositiveFinite` | internal | `L38` | `3` | `(name, val) -> float` | - |
| `_resolveMeasureTempoStep` | internal | `L45` | `9` | `(measureBeatTempos, divs) -> int` | - |
| `computeTokenEffectiveTempo` | **public** | `L55` | `11` | `(posDiv, durDivs, measureBeatTempos, divisions, fallbackBpm, isFermata, fermataStretch, ferm...` | F14 Exact Duration-Aware Token Tempo & Multi-Voice Segment Fermata Compensator. |
| `_appendBinaryChunks` | internal | `L97` | `5` | `(parts, rem) -> int` | - |
| `_absorbRest32ndTail` | internal | `L109` | `1` | `(parts, rem) -> int` | Preserve exact metrical boundaries (never rewrite clean 12+3 into off-grid 9+6). |
| `_decomposeDuration` | internal | `L114` | `9` | `(divs, isRest, tripletBase) -> list[_DurationChunk]` | Decompose any positive integer duration (24/quarter divs) with exact `sum(cDivs) == divs`. |
| `_tupletOrigin` | internal | `L141` | `5` | `(pos, timeSigNum, timeSigDen) -> int` | - |
| `_isHalfBeatTripletSpan` | internal | `L149` | `13` | `(startDiv, endDiv, dur, timeSigNum, timeSigDen) -> bool` | - |
| `_cellEndAfter` | internal | `L166` | `3` | `(pos, timeSigNum, timeSigDen, halfBeat) -> tuple[int, str]` | - |
| `_cellStartBefore` | internal | `L177` | `3` | `(pos, timeSigNum, timeSigDen, halfBeat) -> tuple[int, str]` | - |
| `_decomposeTupletContained` | internal | `L185` | `7` | `(startDiv, endDiv, dur, measureDivs, timeSigNum, timeSigDen, isRest) -> list[_DurationChunk]` | Isolate only off-grid head/tail tuplet cells; keep binary interior unshattered. |
| `_isLegalSimpleMetricRest` | internal | `L235` | `9` | `(startDiv, endDiv, measureDivs, timeSigNum, timeSigDen) -> bool` | - |
| `_simpleMeterRestSplit` | internal | `L246` | `8` | `(startDiv, endDiv, measureDivs, timeSigNum, timeSigDen) -> int \| None` | - |
| `_meterSplitPoints` | internal | `L263` | `8` | `(startDiv, endDiv, measureDivs, timeSigNum, timeSigDen, isRest) -> int \| None` | Return a single metrical midpoint/beat split inside `(startDiv, endDiv)`, or None if valid unsplit. |
| `_scaleBase24Chunks` | internal | `L281` | `2` | `(startDiv, dur, measureDivs, timeSigNum, timeSigDen, isRest, scale) -> list[_DurationChunk]` | - |
| `_decomposeWithMidpoint` | internal | `L290` | `11` | `(startDiv, dur, measureDivs, timeSigNum, timeSigDen, isRest, divisions) -> list[_DurationChunk]` | Decompose `(startDiv, dur)` respecting tuplet containment, non-4/4 midpoints, `divisions`, and exact conservation. |
| `_matchTupletSpan` | internal | `L319` | `5` | `(plan, i, groupSpan) -> tuple[int, int]` | - |
| `_applyTupletRange` | internal | `L328` | `2` | `(marks, normTypes, ratios, covered, i, j, ntype, ratio) -> None` | - |
| `_isValidBeat24Origin` | internal | `L345` | `5` | `(startPos, timeSigNum, timeSigDen) -> bool` | - |
| `_matchBeat24Tuplet` | internal | `L351` | `11` | `(plan, i, marks, normTypes, ratios, covered, timeSigNum, timeSigDen) -> int \| None` | - |
| `_matchSpanTuplet` | internal | `L377` | `9` | `(plan, i, groupSpan, ntype, maxAllowed, marks, normTypes, ratios, covered, strictEighthOnly)...` | - |
| `_matchSubBeatTupletAt` | internal | `L399` | `4` | `(plan, i, startPos, marks, normTypes, ratios, covered) -> int \| None` | - |
| `_tryMatchTupletAt` | internal | `L417` | `11` | `(plan, i, marks, normTypes, ratios, covered, timeSigNum, timeSigDen) -> int` | - |
| `_computeTupletMarks` | internal | `L448` | `14` | `(plan, timeSigNum, timeSigDen, divisions) -> tuple[list[str \| None], list[str \| None], lis...` | Assign valid `<tuplet type="start\\|stop"/>`, `normal_type`, and ratios; strip any orphan tuplet flags. |

### `engine/export/__init__.py`

**Package Re-Exports**:

- From `engine.export.AcousticLayer`: `BERLIN_PHILHARMONIE_BASELINE`, `AcousticLayerReport`, `ExternalVST3Spec`, `applyAcousticLayerToMscz`
- From `engine.export.MusicXMLWriter`: `BatchExportSpec`, `exportCandidateGraph`, `exportCandidateGraphBatch`, `writeMusicxmlScore`
- From `engine.export.ResidualHeatmap`: `buildHeatmapPayload`, `exportResidualHeatmap`, `renderResidualHeatmapHtml`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [49. BYOK Patch Applier & Guardrails](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md) | Next: [51. Note, Measure & Score XML Emitters](51-Note-Measure-And-Score-XML-Emitters.md)
