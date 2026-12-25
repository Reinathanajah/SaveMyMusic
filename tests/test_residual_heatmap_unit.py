from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from engine.export.ResidualHeatmap import (
    _classifyBarStatus,
    _fmtTimecode,
    buildHeatmapPayload,
    exportResidualHeatmap,
    renderResidualHeatmapHtml,
)
from engine.Schema import ResidualBar


def _nsBar(m: int, s0: float, s1: float, res: float, conf: float, flagged: bool) -> SimpleNamespace:
    return SimpleNamespace(
        measureNumber=m, startSec=s0, endSec=s1,
        cqtResidual=res, confidence=conf, flagged=flagged,
    )


def test_fx171_1_flag_threshold_nan_safety_rfc8259_and_empty_honesty(tmp_path: Path) -> None:
    """FX171.1: Respect flagThreshold (no stale bar.flagged hijack), NaN->flagged/0%/RFC8259 JSON, & honest empty 0.0 confidence."""
    # (a) _classifyBarStatus MUST evaluate cqtResidual >= flagThreshold, NOT be hijacked by stale bar.flagged=True!
    bar032 = ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.32, confidence=0.68, flagged=True)
    assert _classifyBarStatus(bar032, reviewThreshold=0.25, flagThreshold=0.38) == "review", "bar.flagged hijacked flagThreshold=0.38!"
    assert _classifyBarStatus(bar032, reviewThreshold=0.25, flagThreshold=0.50) == "review", "bar.flagged hijacked flagThreshold=0.50!"
    bar038 = ResidualBar(measureNumber=2, startSec=2.0, endSec=4.0, cqtResidual=0.38, confidence=0.62, flagged=False)
    assert _classifyBarStatus(bar038, reviewThreshold=0.25, flagThreshold=0.38) == "flagged", "cqtResidual == flagThreshold must be flagged!"

    # (b) NaN/Inf chain: MUST NOT classify as 'clean', MUST NOT render 100%, MUST write strict RFC 8259 JSON (no NaN token!)
    barNan = _nsBar(1, 0.0, 2.0, float("nan"), float("nan"), False)
    assert _classifyBarStatus(barNan) == "flagged", "NaN residual was misclassified as 'clean'!"
    payloadNan = buildHeatmapPayload([barNan])  # type: ignore[list-item]
    assert payloadNan["measures"][0]["status"] == "flagged"
    assert payloadNan["summary"]["clean_measures"] == 0 and payloadNan["summary"]["flagged_measures"] == 1
    assert payloadNan["measures"][0]["confidence"] == 0.0

    jsonP, htmlP = exportResidualHeatmap([barNan], tmp_path, stem="nan_safe")  # type: ignore[list-item]
    rawJson = jsonP.read_text(encoding="utf-8")
    assert "NaN" not in rawJson and "Infinity" not in rawJson
    # Strict RFC 8259 check
    json.loads(rawJson, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Illegal JSON constant {c}")))
    htmlNan = htmlP.read_text(encoding="utf-8")
    assert ">100%<" not in htmlNan, "NaN confidence fell into min(1.0, NaN)==1.0 100% trap!"

    # (c) Empty residualBars=[] MUST report mean_confidence=0.0 (NOT fake 1.0 / 100%!)
    payloadEmpty = buildHeatmapPayload([])
    assert payloadEmpty["summary"]["mean_confidence"] == 0.0, f"Empty input lied with mean_confidence={payloadEmpty['summary']['mean_confidence']}"
    assert payloadEmpty["summary"]["total_measures"] == 0
    htmlEmpty = renderResidualHeatmapHtml(payloadEmpty)
    assert ">100%<" not in htmlEmpty

    # (d) _fmtTimecode must NOT produce illegal '00:60.0' or crash on inf/nan
    assert _fmtTimecode(59.95) == "01:00.0"
    assert _fmtTimecode(float("inf")) == "--:--.-"


def test_fx171_2_xss_escaping_path_traversal_atomic_write_and_dedup_measures(tmp_path: Path) -> None:
    """FX171.2: Escape HTML anti-XSS, reject ../ & illegal OS chars in stem, atomic write, & deduplicate measureNumber."""
    # (a) Stored XSS in title, metadata, status, and song_dna MUST be escaped / allowlisted (0 <script>!)
    xssPayload = {
        "title": "<script>alert('title')</script>",
        "summary": {
            "total_measures": 1, "clean_measures": 1, "review_measures": 0, "flagged_measures": 0,
            "mean_cqt_residual": 0.12, "max_cqt_residual": 0.12, "mean_confidence": 0.88,
        },
        "metadata": {"preset": "<img src=x onerror=alert(1)>", "youtube_codec": "opus"},
        "song_dna": {
            "dominant_style": "chopin<script>x</script>",
            "is_hybrid_style": False,
            "song_dna_hex": "0xabcd<script>",
            "composer_affinity": {"<b>evil</b>": float("nan"), "chopin": 0.9},
            "chromatic_tolerance": 0.25,
            "dissonance_protection_bars": [1],
            "mean_internal_norm": 0.1,
            "mean_recursive_confidence": 0.9,
            "universe_digest": "abc",
        },
        "measures": [
            {
                "measure_number": 1,
                "timecode": "00:00.0 - 00:02.0",
                "cqt_residual": 0.12,
                "confidence": 0.88,
                "status": 'clean"><script>alert(1)</script><span class="',
                "dna_style": "<script>dna</script>",
                "dna_protected": False,
            }
        ],
    }
    rendered = renderResidualHeatmapHtml(xssPayload)
    assert "<script>alert" not in rendered and "<script>dna" not in rendered and "<script>x" not in rendered
    assert "<img src=x onerror=" not in rendered
    assert "0x0x" not in rendered, "Double 0x0x prefix rendered on song_dna_hex!"

    # (b) Path traversal & OS-illegal chars in stem MUST fail loud before touching disk
    bar1 = ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.10, confidence=0.90, flagged=False)
    for badStem in ("../../escape", "../evil", "sub/dir", "sub\\dir", "bad:stem", "bad*stem", ""):
        with pytest.raises(ValueError):
            exportResidualHeatmap([bar1], tmp_path, stem=badStem)

    # (c) Atomic write leaves 0 orphan .tmp files if os.replace fails
    with patch("engine.export.ResidualHeatmap.os.replace", side_effect=PermissionError("locked")):
        with pytest.raises(PermissionError):
            exportResidualHeatmap([bar1], tmp_path, stem="atomic_check")
    assert not (tmp_path / "atomic_check_residual_heatmap.json").exists()
    assert not (tmp_path / "atomic_check_residual_heatmap.html").exists()
    assert list(tmp_path.glob("*.tmp")) == []

    # (d) Deduplicate repeated measureNumber so DOM row IDs are strictly unique & flagged pass is preserved
    dupBars = [
        ResidualBar(measureNumber=5, startSec=8.0, endSec=10.0, cqtResidual=0.10, confidence=0.90, flagged=False),
        ResidualBar(measureNumber=5, startSec=8.0, endSec=10.0, cqtResidual=0.55, confidence=0.45, flagged=True),
    ]
    dupPayload = buildHeatmapPayload(dupBars)
    assert dupPayload["summary"]["total_measures"] == 1
    assert dupPayload["measures"][0]["status"] == "flagged"
    dupHtml = renderResidualHeatmapHtml(dupPayload)
    row5Count = dupHtml.count('id="row-m-5"')
    assert row5Count == 1, f"Duplicate DOM id='row-m-5' found: {row5Count}"


def test_rf2b4_51_dna_camel_case_dict_and_none_safe_rendering() -> None:
    """[RF2B4-51] Normalize camelCase songDna dict keys to snake_case and guard None in float/int HTML rendering."""
    bar1 = ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.12, confidence=0.88, flagged=False)
    camelDna = {
        "songDnaHex": "0xdeadbeef",
        "dominantStyle": "romantic",
        "isHybridStyle": True,
        "composerAffinity": {"chopin": 0.72, "liszt": 0.28},
        "chromaticTolerance": 0.35,
        "dissonanceProtectionBars": [1, 4],
        "meanInternalNorm": float("nan"),
    }
    payload = buildHeatmapPayload([bar1], songDna=camelDna)
    dnaOut = payload["song_dna"]
    assert dnaOut["song_dna_hex"] == "0xdeadbeef"
    assert dnaOut["dominant_style"] == "romantic"
    assert dnaOut["is_hybrid_style"] is True
    assert dnaOut["composer_affinity"] == {"chopin": 0.72, "liszt": 0.28}
    assert dnaOut["chromatic_tolerance"] == pytest.approx(0.35)
    assert dnaOut["dissonance_protection_bars"] == [1, 4]
    assert dnaOut["mean_internal_norm"] is None

    rendered = renderResidualHeatmapHtml(payload)
    assert "HYBRID: ROMANTIC" in rendered
    assert "0xdeadbeef" in rendered
    assert "0.000" in rendered

    nonePayload = {
        "title": "Null Guard Test",
        "summary": {
            "total_measures": None,
            "clean_measures": None,
            "review_measures": None,
            "flagged_measures": None,
            "mean_cqt_residual": None,
            "mean_confidence": None,
        },
        "song_dna": {
            "song_dna_hex": None,
            "dominant_style": None,
            "mean_internal_norm": None,
            "dissonance_protection_bars": [1, None, 3],
        },
        "measures": [{"measure_number": None, "status": "clean", "cqt_residual": None, "confidence": None}],
    }
    htmlNone = renderResidualHeatmapHtml(nonePayload)
    assert "Null Guard Test" in htmlNone and "0.000" in htmlNone
