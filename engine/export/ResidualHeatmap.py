from __future__ import annotations

import html
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from engine.Schema import ResidualBar

_VALID_STATUSES: frozenset[str] = frozenset({"clean", "review", "flagged"})
_ILLEGAL_STEM_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_DNA_KEY_ALIASES: dict[str, str] = {
    "songDnaHex": "song_dna_hex",
    "dominantStyle": "dominant_style",
    "isHybridStyle": "is_hybrid_style",
    "composerAffinity": "composer_affinity",
    "chromaticTolerance": "chromatic_tolerance",
    "dissonanceProtectionBars": "dissonance_protection_bars",
    "meanInternalNorm": "mean_internal_norm",
    "meanRecursiveConfidence": "mean_recursive_confidence",
    "universeDigest": "universe_digest",
}


def _safeInt(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return int(f) if math.isfinite(f) else default


def _safeFiniteFloat(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _safeClamp01(val: Any, default: float = 0.0) -> float:
    """Convert to finite float clamped to `[0.0, 1.0]`, avoiding Python's `min(1.0, NaN) == 1.0` trap."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(0.0, min(1.0, f))


def _safeResidual(val: Any) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(f) or f < 0.0:
        return 1.0
    return f


def _safeStatus(rawStatus: Any) -> str:
    s = str(rawStatus).strip().lower()
    return s if s in _VALID_STATUSES else "flagged"


def _fmtTimecode(sec: float) -> str:
    f = float(sec)
    if not math.isfinite(f):
        return "--:--.-"
    tenths = int(round(max(0.0, f) * 10.0))
    mins, remTenths = divmod(tenths, 600)
    return f"{mins:02d}:{remTenths / 10.0:04.1f}"


def _classifyBarStatus(bar: ResidualBar, reviewThreshold: float = 0.25, flagThreshold: float = 0.38) -> str:
    """Classify strictly from finite `cqtResidual` against `(reviewThreshold, flagThreshold)` (non-finite -> flagged)."""
    res = float(bar.cqtResidual)
    conf = float(bar.confidence)
    if not math.isfinite(res) or res < 0.0 or not math.isfinite(conf):
        return "flagged"
    if res >= flagThreshold:
        return "flagged"
    if res >= reviewThreshold:
        return "review"
    return "clean"


def _sanitizeJsonValue(val: Any) -> Any:
    if val is None or isinstance(val, (bool, str, int)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, dict):
        return {str(k): _sanitizeJsonValue(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitizeJsonValue(x) for x in val]
    # NumPy scalar / generic fallback
    itemFn = getattr(val, "item", None)
    if callable(itemFn):
        return _sanitizeJsonValue(itemFn())
    return str(val)


def _dedupResidualBars(residualBars: list[ResidualBar]) -> list[ResidualBar]:
    """Sort and deduplicate by `measureNumber`, keeping worst-case residual (tie-break: later entry)."""
    byMeasure: dict[int, ResidualBar] = {}
    for b in residualBars:
        mNum = int(b.measureNumber)
        prev = byMeasure.get(mNum)
        if prev is None or _safeResidual(b.cqtResidual) >= _safeResidual(prev.cqtResidual):
            byMeasure[mNum] = b
    return [byMeasure[k] for k in sorted(byMeasure)]


def _buildDnaPayloadBlock(songDna: Any) -> dict[str, Any] | None:
    if songDna is None:
        return None
    if isinstance(songDna, dict):
        if "song_dna_hex" not in songDna and "songDnaHex" not in songDna:
            return None
        normalized = {_DNA_KEY_ALIASES.get(str(k), str(k)): v for k, v in songDna.items()}
        return _sanitizeJsonValue(normalized)
    if not hasattr(songDna, "songDnaHex"):
        return None
    aff = {str(k): round(_safeClamp01(v, 0.0), 4) for k, v in (songDna.composerAffinity or {}).items()}
    prot = [int(x) for x in (songDna.dissonanceProtectionBars or [])]
    normVal = float(songDna.meanInternalNorm)
    return {
        "dominant_style": str(songDna.dominantStyle),
        "is_hybrid_style": bool(songDna.isHybridStyle),
        "song_dna_hex": str(songDna.songDnaHex),
        "composer_affinity": aff,
        "chromatic_tolerance": round(_safeClamp01(songDna.chromaticTolerance, 0.0), 4),
        "dissonance_protection_bars": prot,
        "mean_internal_norm": round(normVal if math.isfinite(normVal) else 0.0, 5),
        "mean_recursive_confidence": round(_safeClamp01(songDna.meanRecursiveConfidence, 0.0), 4),
        "universe_digest": str(songDna.universeDigest),
    }


def _buildMeasureRow(
    b: ResidualBar,
    reviewThreshold: float,
    flagThreshold: float,
    dnaByMeasure: dict[int, Any],
) -> tuple[dict[str, Any], str, float, float]:
    status = _classifyBarStatus(b, reviewThreshold=reviewThreshold, flagThreshold=flagThreshold)
    resVal = _safeResidual(b.cqtResidual)
    confVal = _safeClamp01(b.confidence, default=0.0)
    startVal = float(b.startSec) if math.isfinite(float(b.startSec)) else 0.0
    endVal = float(b.endSec) if math.isfinite(float(b.endSec)) else startVal
    mNum = int(b.measureNumber)
    rowDict: dict[str, Any] = {
        "measure_number": mNum,
        "start_sec": round(startVal, 3),
        "end_sec": round(endVal, 3),
        "timecode": f"{_fmtTimecode(b.startSec)} - {_fmtTimecode(b.endSec)}",
        "cqt_residual": round(resVal, 4),
        "confidence": round(confVal, 4),
        "flagged": status == "flagged",
        "evaluator_flagged": bool(b.flagged),
        "status": status,
    }
    dnaBar = dnaByMeasure.get(mNum)
    if dnaBar is not None:
        rowDict["dna_style"] = str(dnaBar.dominantStyle)
        rowDict["dna_confidence"] = round(_safeClamp01(dnaBar.recursiveConfidence, 0.0), 4)
        rowDict["dna_protected"] = bool(dnaBar.protectChromaticHarmony)
        rowDict["dna_expression"] = str(dnaBar.recommendedExpression)
    return rowDict, status, resVal, confVal


def buildHeatmapPayload(
    residualBars: list[ResidualBar],
    title: str = "SaveMyMusic Residual Heatmap",
    metadata: dict[str, Any] | None = None,
    reviewThreshold: float = 0.25,
    flagThreshold: float = 0.38,
    songDna: Any | None = None,
) -> dict[str, Any]:
    """Build structured RFC-8259-safe JSON diagnostic payload summarizing per-measure CQT residuals and Song DNA."""
    if not (math.isfinite(reviewThreshold) and math.isfinite(flagThreshold)) or reviewThreshold < 0.0 or reviewThreshold > flagThreshold:
        raise ValueError(f"Invalid thresholds: reviewThreshold={reviewThreshold!r}, flagThreshold={flagThreshold!r}")

    ordered = _dedupResidualBars(residualBars)
    rows: list[dict[str, Any]] = []
    counts = {"clean": 0, "review": 0, "flagged": 0}
    rawResiduals: list[float] = []
    rawConfs: list[float] = []

    dnaByMeasure: dict[int, Any] = (
        {int(b.measureNumber): b for b in songDna.barDna}
        if (songDna is not None and getattr(songDna, "barDna", None))
        else {}
    )

    for b in ordered:
        rowDict, status, resVal, confVal = _buildMeasureRow(b, reviewThreshold, flagThreshold, dnaByMeasure)
        counts[status] += 1
        rawResiduals.append(resVal)
        rawConfs.append(confVal)
        rows.append(rowDict)

    n = len(rows)
    meanRes = round(sum(rawResiduals) / n, 4) if n else 0.0
    maxRes = round(max(rawResiduals, default=0.0), 4)
    meanConf = round(sum(rawConfs) / n, 4) if n else 0.0

    dnaBlock = _buildDnaPayloadBlock(songDna)
    out: dict[str, Any] = {
        "title": str(title),
        "thresholds": {"review": float(reviewThreshold), "flag": float(flagThreshold)},
        "summary": {
            "has_data": n > 0,
            "total_measures": n,
            "clean_measures": counts["clean"],
            "review_measures": counts["review"],
            "flagged_measures": counts["flagged"],
            "mean_cqt_residual": meanRes,
            "max_cqt_residual": maxRes,
            "mean_confidence": meanConf,
        },
        "metadata": _sanitizeJsonValue(dict(metadata)) if metadata else {},
        "measures": rows,
    }
    if dnaBlock is not None:
        out["song_dna"] = dnaBlock
    return out


def _formatProtectedBars(rawBars: Any) -> str:
    if not isinstance(rawBars, (list, tuple)):
        return "None"
    vals = [_safeInt(x, -1) for x in rawBars if x is not None]
    kept = [str(v) for v in vals if v >= 0]
    if not kept:
        return "None"
    return ", ".join(kept[:24]) + (" ..." if len(kept) > 24 else "")


def _renderDnaSection(songDna: dict[str, Any] | None) -> str:
    if not isinstance(songDna, dict):
        return ""
    affMap = songDna.get("composer_affinity") or {}
    affItems = sorted(
        [(str(k), _safeClamp01(v, 0.0)) for k, v in affMap.items()],
        key=lambda kv: -kv[1],
    )
    affBars = [
        f'<div class="dna-row"><span class="dna-lbl">{html.escape(stName, quote=True)}</span>'
        f'<div class="bar-wrap" style="width:160px"><div class="bar-fill" style="width:{int(round(share * 100))}%;background:var(--accent)"></div></div>'
        f'<span class="pct">{int(round(share * 100))}%</span></div>'
        for stName, share in affItems
    ]
    hybridTag = "HYBRID" if songDna.get("is_hybrid_style") else "UNIFIED"
    protStr = _formatProtectedBars(songDna.get("dissonance_protection_bars"))
    rawHexVal = songDna.get("song_dna_hex")
    rawHex = "" if rawHexVal is None else str(rawHexVal).strip()
    cleanHex = rawHex[2:] if rawHex.lower().startswith("0x") else rawHex
    hexDisplay = f"0x{html.escape(cleanHex, quote=True)}" if cleanHex else "-"
    chromPct = int(round(_safeClamp01(songDna.get("chromatic_tolerance", 0.0), 0.0) * 100))
    safeNorm = _safeFiniteFloat(songDna.get("mean_internal_norm"), 0.0)
    rawDom = songDna.get("dominant_style")
    domStyle = html.escape(str("unknown" if rawDom is None else rawDom).upper(), quote=True)
    return (
        '<div class="section">'
        '<div class="section-head"><h2>Dynamic Song DNA (vEB Blackbox)</h2>'
        f'<span class="badge badge-clean">{hybridTag}: {domStyle}</span></div>'
        '<div class="pills">'
        f'<span class="pill"><strong>DNA Bitstring:</strong> <code>{hexDisplay}</code></span>'
        f'<span class="pill"><strong>Chromatic Tolerance:</strong> {chromPct}%</span>'
        f'<span class="pill"><strong>Protected Dissonance Bars:</strong> {html.escape(protStr, quote=True)}</span>'
        f'<span class="pill"><strong>Mean Internal Norm:</strong> {safeNorm:.3f}</span>'
        '</div>'
        f'<div class="dna-grid">{"".join(affBars)}</div>'
        '</div>'
    )


def _renderMeasureTilesAndRows(measures: list[dict[str, Any]]) -> tuple[list[str], list[str], bool]:
    tilesHtml: list[str] = []
    rowsHtml: list[str] = []
    hasBarDna = any(isinstance(m, dict) and "dna_style" in m for m in measures)
    seenMeasures: set[int] = set()
    for idx, m in enumerate(measures):
        mNum = _safeInt(m.get("measure_number"), idx + 1)
        if mNum in seenMeasures:
            continue
        seenMeasures.add(mNum)
        status = _safeStatus(m.get("status", "flagged"))
        res = _safeResidual(m.get("cqt_residual", 1.0))
        confPct = int(round(_safeClamp01(m.get("confidence", 0.0), 0.0) * 100))
        tc = html.escape(str(m.get("timecode", "--:--.- - --:--.-")), quote=True)
        dnaCell = ""
        if hasBarDna:
            stTxt = html.escape(str(m.get("dna_style", "-")), quote=True)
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
    return tilesHtml, rowsHtml, hasBarDna


def renderResidualHeatmapHtml(payload: dict[str, Any]) -> str:
    """Render a self-contained, zero-CDN, XSS-safe interactive per-measure CQT residual heatmap HTML."""
    titleEsc = html.escape(str(payload.get("title", "SaveMyMusic Residual Heatmap")), quote=True)
    summary = payload.get("summary") or {}
    meta = payload.get("metadata") or {}
    measures: list[dict[str, Any]] = payload.get("measures") or []
    dnaSectionHtml = _renderDnaSection(payload.get("song_dna"))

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
                f'<span class="pill"><strong>{html.escape(label, quote=True)}:</strong> {html.escape(str(meta[key]), quote=True)}</span>'
            )

    tilesHtml, rowsHtml, hasBarDna = _renderMeasureTilesAndRows(measures)
    dnaTh = "<th>DNA Style</th>" if hasBarDna else ""
    totM = _safeInt(summary.get("total_measures"), len(tilesHtml))
    cleanM = _safeInt(summary.get("clean_measures"), 0)
    revM = _safeInt(summary.get("review_measures"), 0)
    flagM = _safeInt(summary.get("flagged_measures"), 0)
    meanResVal = _safeResidual(summary.get("mean_cqt_residual", 0.0)) if totM > 0 else 0.0
    meanConfPct = int(round(_safeClamp01(summary.get("mean_confidence", 0.0), 0.0) * 100)) if totM > 0 else 0

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{titleEsc}</title>
  <style>
    :root {{
      --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #e2e8f0;
      --muted: #94a3b8; --clean: #10b981; --review: #f59e0b; --flagged: #ef4444; --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    h1 {{ margin: 0 0 8px 0; font-size: 1.5rem; font-weight: 700; }}
    .sub {{ color: var(--muted); font-size: 0.92rem; margin-bottom: 18px; }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }}
    .pill {{ background: var(--card); border: 1px solid var(--border); padding: 5px 10px; border-radius: 6px; font-size: 0.82rem; color: var(--text); }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 24px; }}
    .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
    .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-val {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; }}
    .section {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; margin-bottom: 20px; }}
    .section-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }}
    .section h2 {{ margin: 0; font-size: 1.05rem; }}
    .filters {{ display: flex; gap: 8px; }}
    .fbtn {{ background: transparent; color: var(--text); border: 1px solid var(--border); padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 0.82rem; }}
    .fbtn.active {{ background: var(--accent); color: #0f172a; border-color: var(--accent); font-weight: 600; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(64px, 1fr)); gap: 8px; }}
    .tile {{ border: none; border-radius: 8px; padding: 8px 4px; cursor: pointer; display: flex; flex-direction: column; align-items: center; color: #0f172a; font-weight: 700; transition: transform 0.1s ease; }}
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
    .bar-wrap {{ display: inline-block; width: 110px; height: 8px; background: #0f172a; border-radius: 99px; overflow: hidden; vertical-align: middle; margin-right: 8px; }}
    .bar-fill {{ height: 100%; border-radius: 99px; }}
    .fill-clean {{ background: var(--clean); }}
    .fill-review {{ background: var(--review); }}
    .fill-flagged {{ background: var(--flagged); }}
    .pct {{ font-size: 0.82rem; color: var(--muted); }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }}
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
      <div class="kpi"><div class="kpi-label">Total Measures</div><div class="kpi-val">{totM}</div></div>
      <div class="kpi"><div class="kpi-label">Mean CQT Residual</div><div class="kpi-val">{meanResVal:.3f}</div></div>
      <div class="kpi"><div class="kpi-label">Mean Confidence</div><div class="kpi-val">{meanConfPct}%</div></div>
      <div class="kpi"><div class="kpi-label">Clean / Review / Flagged</div><div class="kpi-val">{cleanM} / {revM} / {flagM}</div></div>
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
        <tbody>{"".join(rowsHtml)}</tbody>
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


def _validateSafeStem(stem: str) -> str:
    cleaned = str(stem).strip()
    if not cleaned or ".." in cleaned or _ILLEGAL_STEM_RE.search(cleaned):
        raise ValueError(f"Invalid export stem (path traversal or illegal OS characters forbidden): {stem!r}")
    return cleaned


def _atomicWriteText(dst: Path, content: str) -> None:
    fd, tmpStr = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.stem}.", suffix=".tmp")
    tmpPath = Path(tmpStr)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.replace(tmpPath, dst)
    except Exception:
        if tmpPath.exists():
            tmpPath.unlink()
        raise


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
    """Validate `stem`, render RFC-8259 JSON + XSS-safe HTML in memory, and atomically write both files."""
    safeStem = _validateSafeStem(stem)
    outRoot = Path(outDir).resolve()
    payload = buildHeatmapPayload(
        residualBars=residualBars,
        title=title,
        metadata=metadata,
        reviewThreshold=reviewThreshold,
        flagThreshold=flagThreshold,
        songDna=songDna,
    )
    jsonText = json.dumps(payload, indent=2, allow_nan=False)
    htmlText = renderResidualHeatmapHtml(payload)

    jsonPath = (outRoot / f"{safeStem}_residual_heatmap.json").resolve()
    htmlPath = (outRoot / f"{safeStem}_residual_heatmap.html").resolve()
    if jsonPath.parent != outRoot or htmlPath.parent != outRoot:
        raise ValueError(f"Export stem escaped target directory {outRoot}: {stem!r}")

    outRoot.mkdir(parents=True, exist_ok=True)
    _atomicWriteText(jsonPath, jsonText)
    _atomicWriteText(htmlPath, htmlText)
    return jsonPath, htmlPath
