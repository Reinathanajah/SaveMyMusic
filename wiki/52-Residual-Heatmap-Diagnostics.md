# 52. Interactive Residual Heatmap Diagnostics

> Zero-CDN offline HTML and JSON per-measure fidelity dashboard in `ResidualHeatmap.py`.

## Composer-in-the-Loop Quality Visibility

Automated transcription of lossy or reverberant recordings inevitably leaves a small subset of ambiguous measures (e.g., dense `ff` tutti chords masked by YouTube Opus 128k). Rather than hiding uncertainty, `engine/export/ResidualHeatmap.py` exports two companion artifacts alongside every recovered `.mscz`:

1. **`<stem>_residual_heatmap.json`**: Structured summary (`total_measures`, `clean_measures`, `review_measures`, `flagged_measures`, metadata, optional Song DNA summary) plus per-bar `cqt_residual`, `confidence`, and status (`clean` / `review` / `flagged`).
2. **`<stem>_residual_heatmap.html`**: Self-contained zero-CDN offline interactive HTML page with color-coded measure tiles, one-click `Flagged Only` filtering, measure inspection tooltips, and DNA/acoustic telemetry headers so the composer can jump straight to the exact measures needing manual polish in MuseScore 4.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/export/ResidualHeatmap.py` | `engine.export.ResidualHeatmap` | 417 | 15 | 0 | 5 |

### `engine/export/ResidualHeatmap.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `buildHeatmapPayload` | `(residualBars, title, metadata, reviewThreshold, flagThreshold, songDna)` -> `dict[str, Any]` | 15 | Build structured JSON diagnostic payload summarizing per-measure CQT residuals, confidence, and optional Song DNA. |
| `renderResidualHeatmapHtml` | `(payload)` -> `str` | 15 | Render a self-contained, zero-CDN interactive per-measure CQT residual heatmap HTML. |
| `exportResidualHeatmap` | `(residualBars, outDir, stem, title, metadata, reviewThreshold, ...)` -> `tuple[Path, Path]` | 1 | Write both `<stem>_residual_heatmap.json` and `<stem>_residual_heatmap.html`. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [51. Note, Measure & Score XML Emitters](51-Note-Measure-And-Score-XML-Emitters.md) | Next: [53. Virtual Acoustic Layer & MS4 Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md)
