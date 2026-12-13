from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from engine.Schema import ResidualBar


def _fmtTimecode(sec: float) -> str:
    s = max(0.0, float(sec))
    mins = int(s // 60)
    rem = s - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def _classifyBarStatus(bar: ResidualBar, reviewThreshold: float = 0.25, flagThreshold: float = 0.38) -> str:
    if bar.flagged or bar.cqtResidual > flagThreshold:
        return "flagged"
    if bar.cqtResidual >= reviewThreshold:
        return "review"
    return "clean"


def buildHeatmapPayload(
    residualBars: list[ResidualBar],
    title: str = "SaveMyMusic Residual Diagnostics",
    metadata: dict[str, Any] | None = None,
    reviewThreshold: float = 0.25,
    flagThreshold: float = 0.38,
    songDna: Any | None = None,
) -> dict[str, Any]:
    """Build structured JSON diagnostic payload summarizing per-measure CQT residuals, confidence, and optional Song DNA."""
    ordered = sorted(residualBars, key=lambda b: b.measureNumber)
    rows: list[dict[str, Any]] = []
    counts = {"clean": 0, "review": 0, "flagged": 0}

    dnaByMeasure: dict[int, Any] = {}
    if songDna is not None and hasattr(songDna, "barDna"):
        dnaByMeasure = {b.measureNumber: b for b in songDna.barDna}

    for b in ordered:
        status = _classifyBarStatus(b, reviewThreshold=reviewThreshold, flagThreshold=flagThreshold)
        counts[status] += 1
        rowDict: dict[str, Any] = {
            "measure_number": b.measureNumber,
            "start_sec": round(b.startSec, 3),
            "end_sec": round(b.endSec, 3),
            "timecode": f"{_fmtTimecode(b.startSec)} - {_fmtTimecode(b.endSec)}",
            "cqt_residual": round(b.cqtResidual, 4),
            "confidence": round(b.confidence, 4),
            "flagged": status == "flagged",
            "status": status,
        }
        dnaBar = dnaByMeasure.get(b.measureNumber)
        if dnaBar is not None:
            rowDict["dna_style"] = str(dnaBar.dominantStyle)
            rowDict["dna_confidence"] = round(float(dnaBar.recursiveConfidence), 4)
            rowDict["dna_protected"] = bool(dnaBar.protectChromaticHarmony)
            rowDict["dna_expression"] = str(dnaBar.recommendedExpression)
        rows.append(rowDict)

    n = len(rows)
    meanRes = round(sum(r["cqt_residual"] for r in rows) / n, 4) if n else 0.0
    maxRes = round(max((r["cqt_residual"] for r in rows), default=0.0), 4)
    meanConf = round(sum(r["confidence"] for r in rows) / n, 4) if n else 1.0

    dnaBlock: dict[str, Any] | None = None
    if songDna is not None and hasattr(songDna, "songDnaHex"):
        dnaBlock = {
            "dominant_style": str(songDna.dominantStyle),
            "is_hybrid_style": bool(songDna.isHybridStyle),
            "song_dna_hex": str(songDna.songDnaHex),
            "composer_affinity": dict(songDna.composerAffinity),
            "chromatic_tolerance": round(float(songDna.chromaticTolerance), 4),
            "dissonance_protection_bars": list(songDna.dissonanceProtectionBars),
            "mean_internal_norm": round(float(songDna.meanInternalNorm), 5),
            "mean_recursive_confidence": round(float(songDna.meanRecursiveConfidence), 4),
            "universe_digest": str(songDna.universeDigest),
        }

    out: dict[str, Any] = {
        "title": title,
        "summary": {
            "total_measures": n,
            "clean_measures": counts["clean"],
            "review_measures": counts["review"],
            "flagged_measures": counts["flagged"],
            "mean_cqt_residual": meanRes,
            "max_cqt_residual": maxRes,
            "mean_confidence": meanConf,
        },
        "metadata": metadata or {},
        "measures": rows,
    }
    if dnaBlock is not None:
        out["song_dna"] = dnaBlock
    return out


def renderResidualHeatmapHtml(payload: dict[str, Any]) -> str:
    """Render a self-contained, zero-CDN interactive per-measure CQT residual heatmap HTML."""
    titleEsc = html.escape(str(payload.get("title", "SaveMyMusic Residual Heatmap")))
    summary = payload.get("summary", {})
    meta = payload.get("metadata", {})
    measures: list[dict[str, Any]] = payload.get("measures", [])
    songDna: dict[str, Any] | None = payload.get("song_dna")

    metaPills: list[str] = []
    for key, label in (
        ("preset", "Preset"),
        ("youtube_codec", "Codec"),
        ("tempo_bpm", "Tempo"),
        ("key", "Key"),
        ("time_signature", "Meter"),
        ("frontend_mode", "Frontend"),
        ("mixer_bypassed", "Mixer Bypass"),
    ):
        if key in meta and meta[key] is not None:
            metaPills.append(
                f'<span class="pill"><strong>{html.escape(label)}:</strong> '
                f'{html.escape(str(meta[key]))}</span>'
            )

    dnaSectionHtml = ""
    if songDna is not None:
        affBars: list[str] = []
        for stName, share in songDna.get("composer_affinity", {}).items():
            pct = int(round(max(0.0, min(1.0, float(share))) * 100))
            affBars.append(
                f'<div class="dna-row"><span class="dna-lbl">{html.escape(str(stName))}</span>'
                f'<div class="bar-wrap" style="width:160px"><div class="bar-fill" style="width:{pct}%;background:var(--accent)"></div></div>'
                f'<span class="pct">{pct}%</span></div>'
            )
        hybridTag = "HYBRID" if songDna.get("is_hybrid_style") else "UNIFIED"
        protBars = songDna.get("dissonance_protection_bars", [])
        protStr = ", ".join(str(x) for x in protBars) if protBars else "None"
        dnaSectionHtml = (
            '<div class="section">'
            '<div class="section-head"><h2>Dynamic Song DNA (vEB Blackbox)</h2>'
            f'<span class="badge badge-clean">{hybridTag}: {html.escape(str(songDna.get("dominant_style", "unknown")).upper())}</span></div>'
            '<div class="pills">'
            f'<span class="pill"><strong>DNA Bitstring:</strong> <code>0x{html.escape(str(songDna.get("song_dna_hex", "")))}</code></span>'
            f'<span class="pill"><strong>Chromatic Tolerance:</strong> {int(round(float(songDna.get("chromatic_tolerance", 0.0)) * 100))}%</span>'
            f'<span class="pill"><strong>Protected Dissonance Bars:</strong> {html.escape(protStr)}</span>'
            f'<span class="pill"><strong>Mean Internal Norm:</strong> {float(songDna.get("mean_internal_norm", 0.0)):.3f}</span>'
            '</div>'
            f'<div class="dna-grid">{"".join(affBars)}</div>'
            '</div>'
        )

    tilesHtml: list[str] = []
    rowsHtml: list[str] = []
    hasBarDna = any("dna_style" in m for m in measures)
    for m in measures:
        mNum = m["measure_number"]
        status = m["status"]
        res = m["cqt_residual"]
        conf = m["confidence"]
        tc = html.escape(str(m["timecode"]))
        confPct = int(round(max(0.0, min(1.0, conf)) * 100))
        dnaCell = ""
        if hasBarDna:
            stTxt = html.escape(str(m.get("dna_style", "-")))
            protBadge = ' <span class="badge badge-review">PROTECTED</span>' if m.get("dna_protected") else ""
            dnaCell = f"<td><code>{stTxt}</code>{protBadge}</td>"

        tilesHtml.append(
            f'<button class="tile tile-{status}" data-status="{status}" data-measure="{mNum}" '
            f'title="Bar {mNum} ({tc}) | Residual: {res:.3f} | Confidence: {confPct}%">'
            f'<span class="tile-num">{mNum}</span>'
            f'<span class="tile-val">{res:.2f}</span>'
            f"</button>"
        )

        rowsHtml.append(
            f'<tr id="row-m-{mNum}" data-status="{status}">'
            f"<td><strong>Bar {mNum}</strong></td>"
            f"<td><code>{tc}</code></td>"
            f"<td><code>{res:.4f}</code></td>"
            f'<td><div class="bar-wrap"><div class="bar-fill fill-{status}" style="width:{confPct}%"></div></div>'
            f'<span class="pct">{confPct}%</span></td>'
            f"{dnaCell}"
            f'<td><span class="badge badge-{status}">{status.upper()}</span></td>'
            f"</tr>"
        )
    dnaTh = "<th>DNA Style</th>" if hasBarDna else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{titleEsc}</title>
  <style>
    :root {{
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --clean: #10b981;
      --review: #f59e0b;
      --flagged: #ef4444;
      --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    h1 {{ margin: 0 0 8px 0; font-size: 1.5rem; font-weight: 700; }}
    .sub {{ color: var(--muted); font-size: 0.92rem; margin-bottom: 18px; }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }}
    .pill {{
      background: var(--card);
      border: 1px solid var(--border);
      padding: 5px 10px;
      border-radius: 6px;
      font-size: 0.82rem;
      color: var(--text);
    }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-bottom: 24px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-val {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; }}
    .section {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px;
      margin-bottom: 20px;
    }}
    .section-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 14px;
    }}
    .section h2 {{ margin: 0; font-size: 1.05rem; }}
    .filters {{ display: flex; gap: 8px; }}
    .fbtn {{
      background: transparent;
      color: var(--text);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 0.82rem;
    }}
    .fbtn.active {{ background: var(--accent); color: #0f172a; border-color: var(--accent); font-weight: 600; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(64px, 1fr));
      gap: 8px;
    }}
    .tile {{
      border: none;
      border-radius: 8px;
      padding: 8px 4px;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      align-items: center;
      color: #0f172a;
      font-weight: 700;
      transition: transform 0.1s ease;
    }}
    .tile:hover {{ transform: translateY(-2px); }}
    .tile-clean {{ background: var(--clean); }}
    .tile-review {{ background: var(--review); }}
    .tile-flagged {{ background: var(--flagged); color: #fff; }}
    .tile-num {{ font-size: 0.92rem; }}
    .tile-val {{ font-size: 0.72rem; opacity: 0.88; font-weight: 600; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
    tr.highlight {{ background: rgba(56, 189, 248, 0.16); }}
    .hidden {{ display: none !important; }}
    .bar-wrap {{
      display: inline-block;
      width: 110px;
      height: 8px;
      background: #0f172a;
      border-radius: 99px;
      overflow: hidden;
      vertical-align: middle;
      margin-right: 8px;
    }}
    .bar-fill {{ height: 100%; border-radius: 99px; }}
    .fill-clean {{ background: var(--clean); }}
    .fill-review {{ background: var(--review); }}
    .fill-flagged {{ background: var(--flagged); }}
    .pct {{ font-size: 0.82rem; color: var(--muted); }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
    }}
    .badge-clean {{ background: rgba(16,185,129,0.2); color: #34d399; }}
    .badge-review {{ background: rgba(245,158,11,0.2); color: #fbbf24; }}
    .badge-flagged {{ background: rgba(239,68,68,0.2); color: #f87171; }}
    .dna-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 8px; margin-top: 8px; }}
    .dna-row {{ display: flex; align-items: center; gap: 8px; font-size: 0.84rem; }}
    .dna-lbl {{ width: 120px; color: var(--text); font-weight: 600; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>{titleEsc}</h1>
    <div class="sub">Per-measure phase-invariant CQT residual and recovery confidence diagnostics for MuseScore 4 inspection.</div>
    <div class="pills">{"".join(metaPills)}</div>

    <div class="kpis">
      <div class="kpi"><div class="kpi-label">Total Measures</div><div class="kpi-val">{summary.get("total_measures", 0)}</div></div>
      <div class="kpi"><div class="kpi-label">Mean CQT Residual</div><div class="kpi-val">{summary.get("mean_cqt_residual", 0.0):.3f}</div></div>
      <div class="kpi"><div class="kpi-label">Mean Confidence</div><div class="kpi-val">{int(round(summary.get("mean_confidence", 0.0) * 100))}%</div></div>
      <div class="kpi"><div class="kpi-label">Clean / Review / Flagged</div><div class="kpi-val">{summary.get("clean_measures", 0)} / {summary.get("review_measures", 0)} / {summary.get("flagged_measures", 0)}</div></div>
    </div>

    {dnaSectionHtml}

    <div class="section">
      <div class="section-head">
        <h2>Measure Heatmap</h2>
        <div class="filters">
          <button class="fbtn active" data-filter="all">All Measures</button>
          <button class="fbtn" data-filter="review">Review + Flagged</button>
          <button class="fbtn" data-filter="flagged">Flagged Only</button>
        </div>
      </div>
      <div class="grid">{"".join(tilesHtml) or '<div class="sub">No per-measure residuals recorded.</div>'}</div>
    </div>

    <div class="section">
      <div class="section-head"><h2>Per-Measure Breakdown</h2></div>
      <table>
        <thead>
          <tr><th>Measure</th><th>Timecode</th><th>CQT Residual</th><th>Confidence</th>{dnaTh}<th>Status</th></tr>
        </thead>
        <tbody>
          {"".join(rowsHtml)}
        </tbody>
      </table>
    </div>
  </div>
  <script>
    const buttons = document.querySelectorAll('.fbtn');
    const tiles = document.querySelectorAll('.tile');
    const rows = document.querySelectorAll('tbody tr');
    function applyFilter(mode) {{
      buttons.forEach(b => b.classList.toggle('active', b.dataset.filter === mode));
      const keep = (st) => mode === 'all' || (mode === 'flagged' && st === 'flagged') || (mode === 'review' && (st === 'review' || st === 'flagged'));
      tiles.forEach(t => t.classList.toggle('hidden', !keep(t.dataset.status)));
      rows.forEach(r => r.classList.toggle('hidden', !keep(r.dataset.status)));
    }}
    buttons.forEach(b => b.addEventListener('click', () => applyFilter(b.dataset.filter)));
    tiles.forEach(t => t.addEventListener('click', () => {{
      rows.forEach(r => r.classList.remove('highlight'));
      const row = document.getElementById('row-m-' + t.dataset.measure);
      if (row) {{
        row.classList.add('highlight');
        row.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
      }}
    }}));
  </script>
</body>
</html>
"""


def exportResidualHeatmap(
    residualBars: list[ResidualBar],
    outDir: str | Path,
    stem: str = "score",
    title: str = "SaveMyMusic Residual Heatmap",
    metadata: dict[str, Any] | None = None,
    reviewThreshold: float = 0.25,
    flagThreshold: float = 0.38,
    songDna: Any | None = None,
) -> tuple[Path, Path]:
    """Write both `<stem>_residual_heatmap.json` and `<stem>_residual_heatmap.html`."""
    outRoot = Path(outDir)
    outRoot.mkdir(parents=True, exist_ok=True)
    payload = buildHeatmapPayload(
        residualBars=residualBars,
        title=title,
        metadata=metadata,
        reviewThreshold=reviewThreshold,
        flagThreshold=flagThreshold,
        songDna=songDna,
    )
    jsonPath = outRoot / f"{stem}_residual_heatmap.json"
    htmlPath = outRoot / f"{stem}_residual_heatmap.html"
    jsonPath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    htmlPath.write_text(renderResidualHeatmapHtml(payload), encoding="utf-8")
    return jsonPath, htmlPath
