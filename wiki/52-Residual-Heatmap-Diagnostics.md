# 52. Interactive Residual Heatmap Diagnostics

> Zero-CDN offline HTML and JSON per-measure fidelity dashboard in `ResidualHeatmap.py`.

## Composer-in-the-Loop Quality Visibility

Automated transcription of lossy or reverberant recordings inevitably leaves a small subset of ambiguous measures (e.g., dense `ff` tutti chords masked by YouTube Opus 128k). Rather than hiding uncertainty, `engine/export/ResidualHeatmap.py` exports two companion artifacts alongside every recovered `.mscz`:

1. **`<stem>_residual_heatmap.json`**: Structured summary (`total_measures`, `clean_measures`, `review_measures`, `flagged_measures`, metadata, optional Song DNA summary) plus per-bar `cqt_residual`, `confidence`, and status (`clean` / `review` / `flagged`).
2. **`<stem>_residual_heatmap.html`**: Self-contained zero-CDN offline interactive HTML page with color-coded measure tiles, one-click `Flagged Only` filtering, measure inspection tooltips, and DNA/acoustic telemetry headers so the composer can jump straight to the exact measures needing manual polish in MuseScore 4.

## Mathematical Formulations & Per-Measure Confidence & Triage

`ResidualHeatmap.py` maps each measure's **CQT residual** `r_m in [0, 1]` to a **calibrated confidence score** `c_m = 1 - r_m` and triages every measure into `clean`, `review`, or `flagged`:

$$
c_m = \text{clip}(1 - r_m, 0, 1), \qquad \text{status}(m) = \begin{cases} \texttt{clean} & r_m < 0.25 \\ \texttt{review} & 0.25 \le r_m < 0.40 \\ \texttt{flagged} & r_m \ge 0.40 \end{cases}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 7: MusicXML & MS4 Export**
- **Owned Tree Nodes**: `1` module(s) (`ResidualHeatmap.py`)
- **Graphify Community Membership**: `Community 34`, `Community 46`
- **Live AST Footprint**: `6` Graphify symbol nodes, `52` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_export___init___py["__init__.py (4)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_export_ResidualHeatmap_py["ResidualHeatmap.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (5)"]
  end
  UP_engine_export___init___py --> OW_engine_export_ResidualHeatmap_py
  UP_engine_PipelineRMSExport_py --> OW_engine_export_ResidualHeatmap_py
  OW_engine_export_ResidualHeatmap_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/export/__init__.py` | `4` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |
| `engine/PipelineRMSExport.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `5` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_dna_part_d.py` | `3` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `3` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/export/ResidualHeatmap.py` | `engine.export.ResidualHeatmap` | `417` | `15` | `C46` | `52` | `0` | `0` | `3` / `2` |

### `engine/export/ResidualHeatmap.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_fmtTimecode` | internal | `L11` | `1` | `(sec) -> str` | - |
| `_classifyBarStatus` | internal | `L18` | `4` | `(bar, reviewThreshold, flagThreshold) -> str` | - |
| `buildHeatmapPayload` | **public** | `L26` | `15` | `(residualBars, title, metadata, reviewThreshold, flagThreshold, songDna) -> dict[str, Any]` | Build structured JSON diagnostic payload summarizing per-measure CQT residuals, confidence, and optional Song DNA. |
| `renderResidualHeatmapHtml` | **public** | `L102` | `15` | `(payload) -> str` | Render a self-contained, zero-CDN interactive per-measure CQT residual heatmap HTML. |
| `exportResidualHeatmap` | **public** | `L392` | `1` | `(residualBars, outDir, stem, title, metadata, reviewThreshold, flagThreshold, songDna) -> tu...` | Write both `<stem>_residual_heatmap.json` and `<stem>_residual_heatmap.html`. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [51. Note, Measure & Score XML Emitters](51-Note-Measure-And-Score-XML-Emitters.md) | Next: [53. Virtual Acoustic Layer & MS4 Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md)
