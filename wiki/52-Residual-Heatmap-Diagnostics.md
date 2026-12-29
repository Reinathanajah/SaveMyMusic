# 52. Interactive Residual Heatmap Diagnostics

> Zero-CDN offline HTML and JSON per-measure fidelity dashboard in `ResidualHeatmap.py`.

## Composer-in-the-Loop Quality Visibility

Automated transcription of lossy or reverberant recordings inevitably leaves a small subset of ambiguous measures (e.g., dense `ff` tutti chords masked by YouTube Opus 128k). Rather than hiding uncertainty, `engine/export/ResidualHeatmap.py` exports two companion artifacts alongside every recovered `.mscz`:

1. **`<stem>_residual_heatmap.json`**: Structured summary (`total_measures`, `clean_measures`, `review_measures`, `flagged_measures`, metadata, optional Song DNA summary) plus per-bar `cqt_residual`, `confidence`, and status (`clean` / `review` / `flagged`).
2. **`<stem>_residual_heatmap.html`**: Self-contained zero-CDN offline interactive HTML page with color-coded measure tiles, one-click `Flagged Only` filtering, measure inspection tooltips, and DNA/acoustic telemetry headers so the composer can jump straight to the exact measures needing manual polish in MuseScore 4.

## Mathematical Formulations & Per-Measure Confidence & Triage

`ResidualHeatmap.py` maps each measure's **gain-invariant `264`-bin CQT residual** `r_m in [0, 1]` to a **calibrated confidence score** `c_m = 1 - r_m` and triages every measure into `clean`, `review`, or `flagged` (neural-mode thresholds `0.66 / 0.76`, NMF-mode `0.25 / 0.38`):

$$
c_m = \operatorname{clip}(1 - r_m, 0, 1), \qquad \text{status}(m) = \begin{cases} \texttt{clean} & r_m < \tau_{\text{review}} \\ \texttt{review} & \tau_{\text{review}} \le r_m < \tau_{\text{flag}} \\ \texttt{flagged} & r_m \ge \tau_{\text{flag}} \end{cases}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 7: MusicXML & MS4 Export**
- **Owned Tree Nodes**: `1` module(s) (`ResidualHeatmap.py`)
- **Graphify Community Membership**: `Community 106`, `Community 134`
- **Live AST Footprint**: `20` Graphify symbol nodes, `181` incident edges, **`0` circular imports**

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
    DN_engine_Schema_py["Schema.py (7)"]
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
| `engine/Schema.py` | `7` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_residual_heatmap_unit.py` | `16` |
| `tests/test_dna_part_d.py` | `3` |
| `tests/test_stage3b_heatmap_and_ensemble.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/export/ResidualHeatmap.py` | `engine.export.ResidualHeatmap` | `533` | `13` | `C106` | `181` | `3` | `0` | `3` / `16` |

### `engine/export/ResidualHeatmap.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_VALID_STATUSES` | `L14` | `frozenset({'clean', 'review', 'flagged'})` |
| `_ILLEGAL_STEM_RE` | `L15` | `re.compile('[<>:"/\\\\\|?*\\x00-\\x1f]')` |
| `_DNA_KEY_ALIASES` | `L16` | `{'songDnaHex': 'song_dna_hex', 'dominantStyle': 'dominant_style', 'isHybridStyle': 'is_hybrid_style', 'composerAffinity': 'composer_affinity', 'chromaticTolerance': 'chromatic_tolerance', 'dissonanceProtectionBars': '...` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_safeInt` | internal | `L29` | `5` | `(val, default) -> int` | - |
| `_safeFiniteFloat` | internal | `L39` | `5` | `(val, default) -> float` | - |
| `_safeClamp01` | internal | `L49` | `3` | `(val, default) -> float` | Convert to finite float clamped to `[0.0, 1.0]`, avoiding Python's `min(1.0, NaN) == 1.0` trap. |
| `_safeResidual` | internal | `L60` | `4` | `(val) -> float` | - |
| `_safeStatus` | internal | `L70` | `2` | `(rawStatus) -> str` | - |
| `_fmtTimecode` | internal | `L75` | `2` | `(sec) -> str` | - |
| `_classifyBarStatus` | internal | `L84` | `6` | `(bar, reviewThreshold, flagThreshold) -> str` | Classify strictly from finite `cqtResidual` against `(reviewThreshold, flagThreshold)` (non-finite -> flagged). |
| `_sanitizeJsonValue` | internal | `L97` | `11` | `(val) -> Any` | - |
| `_dedupResidualBars` | internal | `L115` | `5` | `(residualBars) -> list[ResidualBar]` | Sort and deduplicate by `measureNumber`, keeping worst-case residual (tie-break: later entry). |
| `_buildDnaPayloadBlock` | internal | `L126` | `12` | `(songDna) -> dict[str, Any] \| None` | - |
| `_buildMeasureRow` | internal | `L152` | `4` | `(b, reviewThreshold, flagThreshold, dnaByMeasure) -> tuple[dict[str, Any], str, float, float]` | - |
| `buildHeatmapPayload` | **public** | `L184` | `13` | `(residualBars, title, metadata, reviewThreshold, flagThreshold, songDna) -> dict[str, Any]` | Build structured RFC-8259-safe JSON diagnostic payload summarizing per-measure CQT residuals and Song DNA. |
| `_formatProtectedBars` | internal | `L242` | `8` | `(rawBars) -> str` | - |
| `_renderDnaSection` | internal | `L252` | `10` | `(songDna) -> str` | - |
| `_renderMeasureTilesAndRows` | internal | `L291` | `7` | `(measures) -> tuple[list[str], list[str], bool]` | - |
| `renderResidualHeatmapHtml` | **public** | `L331` | `11` | `(payload) -> str` | Render a self-contained, zero-CDN, XSS-safe interactive per-measure CQT residual heatmap HTML. |
| `_validateSafeStem` | internal | `L481` | `4` | `(stem) -> str` | - |
| `_atomicWriteText` | internal | `L488` | `3` | `(dst, content) -> None` | - |
| `exportResidualHeatmap` | **public** | `L501` | `3` | `(residualBars, outDir, stem, title, metadata, reviewThreshold, flagThreshold, songDna) -> tu...` | Validate `stem`, render RFC-8259 JSON + XSS-safe HTML in memory, and atomically write both files. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [51. Note, Measure & Score XML Emitters](51-Note-Measure-And-Score-XML-Emitters.md) | Next: [53. Virtual Acoustic Layer & MS4 Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md)
