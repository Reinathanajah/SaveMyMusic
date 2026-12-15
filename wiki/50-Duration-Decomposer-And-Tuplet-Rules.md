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

`DurationDecomposer.py` decomposes any positive integer division count `D > 0` into a **minimal sequence of valid MusicXML notehead durations** `\{d_1, \dots, d_k\}` (including dotted notes and exact tuplet ratios `a : b`):

$$
D = \sum_{j=1}^{k} d_j, \qquad d_j \in \mathcal{D}_{\text{valid}}(\texttt{divisions}) \implies \text{exact visual sum with } 0 \text{ rounding error}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 7: MusicXML & MS4 Export**
- **Owned Tree Nodes**: `2` module(s) (`DurationDecomposer.py, __init__.py`)
- **Graphify Community Membership**: `Community 76`, `Community 95`, `Community 112`
- **Live AST Footprint**: `14` Graphify symbol nodes, `83` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_export_MeasureXMLEmitter_py["MeasureXMLEmitter.py (8)"]
    UP_engine_export_MusicXMLWriter_py["MusicXMLWriter.py (5)"]
    UP_engine_export_NoteXMLBuilder_py["NoteXMLBuilder.py (1)"]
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
  UP_engine_export_NoteXMLBuilder_py --> OW_engine_export_DurationDecomposer_py
  UP_engine_export_ScoreXMLAssembler_py --> OW_engine_export_DurationDecomposer_py
  OW_engine_export___init___py --> DN_engine_export_MusicXMLWriter_py
  OW_engine_export___init___py --> DN_engine_export_AcousticLayer_py
  OW_engine_export___init___py --> DN_engine_export_ResidualHeatmap_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/export/MeasureXMLEmitter.py` | `8` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/MusicXMLWriter.py` | `5` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/NoteXMLBuilder.py` | `1` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/ScoreXMLAssembler.py` | `1` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/export/MusicXMLWriter.py` | `5` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/AcousticLayer.py` | `4` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/export/ResidualHeatmap.py` | `4` | [52-Residual-Heatmap-Diagnostics](52-Residual-Heatmap-Diagnostics.md) |

### Verifying Test Suites (`tests/`)

- **Indirectly verified**: exercised via end-to-end pipeline suites (`test_export_roundtrip.py`, `test_stage3b_heatmap_and_ensemble.py`, `test_wp1_stateless_dual_sphere.py`).

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/export/DurationDecomposer.py` | `engine.export.DurationDecomposer` | `246` | `14` | `C76` | `70` | `3` | `0` | `1` / `11` |
| `engine/export/__init__.py` | `engine.export` | `31` | `0` | `C95` | `13` | `0` | `0` | `0` / `0` |

### `engine/export/DurationDecomposer.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DURATION_TABLE` | `L5` | `[(96, 'whole', 0), (72, 'half', 1), (48, 'half', 0), (36, 'quarter', 1), (24, 'quarter', 0), (18, 'eighth', 1), (12, 'eighth', 0), (9, '16th', 1), (6, '16th', 0), (3, '32nd', 0)]` |
| `_VALID_DYNAMICS` | `L18` | `{'ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff'}` |
| `MUSESCORE_FERMATA_STRETCH` | `L21` | `2.0` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `computeTokenEffectiveTempo` | **public** | `L30` | `6` | `(posDiv, durDivs, measureBeatTempos, divisions, fallbackBpm, isFermata, fermataStretch) -> f...` | F14 Exact Duration-Aware Token Tempo & Fermata Compensator. |
| `_peelTripletRemainder` | internal | `L61` | `9` | `(rem, tripletBase) -> tuple[int, list[_DurationChunk], bool]` | Peel a leading tuplet chunk when `rem % 3 != 0`; returns `(new_rem, prefix, early_return)`. |
| `_absorbRest32ndTail` | internal | `L77` | `7` | `(parts, rem) -> int` | - |
| `_appendBinaryChunks` | internal | `L91` | `5` | `(parts, rem, skip32nd) -> int` | - |
| `_decomposeDuration` | internal | `L101` | `10` | `(divs, isRest, tripletBase) -> list[_DurationChunk]` | Decompose any positive integer duration (24/quarter divs) into valid MusicXML note types. |
| `_isHalfBeatTripletSpan` | internal | `L129` | `6` | `(startDiv, endDiv, dur) -> bool` | - |
| `_decomposeTupletContained` | internal | `L137` | `9` | `(startDiv, endDiv, dur, measureDivs, timeSigNum, timeSigDen, isRest) -> list[_DurationChunk]` | - |
| `_decomposeWithMidpoint` | internal | `L166` | `10` | `(startDiv, dur, measureDivs, timeSigNum, timeSigDen, isRest) -> list[_DurationChunk]` | Decompose `(start_div, dur)` respecting strict tuplet-boundary containment and 4/4 midpoint. |
| `_matchTupletSpan` | internal | `L186` | `4` | `(plan, i, groupSpan) -> tuple[int, int]` | - |
| `_applyTupletRange` | internal | `L194` | `2` | `(marks, normTypes, ratios, i, j, ntype, ratio) -> None` | - |
| `_tryMatchTupletAt` | internal | `L209` | `14` | `(plan, i, marks, normTypes, ratios) -> int` | - |
| `_computeTupletMarks` | internal | `L235` | `4` | `(plan) -> tuple[list[str \| None], list[str \| None], list[tuple[int, int]]]` | Assign strictly valid `<tuplet type="start\\|stop"/>`, `normal_type`, and `(actual, normal)` ratios. |

### `engine/export/__init__.py`

**Package Re-Exports**:

- From `engine.export.AcousticLayer`: `BERLIN_PHILHARMONIE_BASELINE`, `AcousticLayerReport`, `ExternalVST3Spec`, `applyAcousticLayerToMscz`
- From `engine.export.MusicXMLWriter`: `BatchExportSpec`, `exportCandidateGraph`, `exportCandidateGraphBatch`, `writeMusicxmlScore`
- From `engine.export.ResidualHeatmap`: `buildHeatmapPayload`, `exportResidualHeatmap`, `renderResidualHeatmapHtml`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [49. BYOK Patch Applier & Guardrails](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md) | Next: [51. Note, Measure & Score XML Emitters](51-Note-Measure-And-Score-XML-Emitters.md)
