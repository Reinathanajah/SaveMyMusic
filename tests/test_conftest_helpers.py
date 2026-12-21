"""FX35 unit tests for tests/conftest.py, tests/_audio_helpers.py, and test_dna_part_a..d hygiene (zero live MS4)."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from engine.Config import PROJECT_ROOT, loadPreset


def test_fx35_1_duet_preset_ssot_and_conftest_lazy_isolated() -> None:
    """FX35.1: makeDuetPreset derives Violin & Cello ranges from chamber_strings.json; conftest avoids eager heavy imports and isolates DB per function."""
    import tests.conftest as cf

    chamber = loadPreset("chamber_strings")
    chamberById = {inst.id: inst for inst in chamber.instruments}
    duet = cf.makeDuetPreset()
    duetById = {inst.id: inst for inst in duet.instruments}

    assert set(duetById.keys()) == {"violin", "cello"}
    for instId in ("violin", "cello"):
        assert duetById[instId].midiMin == chamberById[instId].midiMin, f"{instId} midiMin mismatch vs chamber_strings"
        assert duetById[instId].midiMax == chamberById[instId].midiMax, f"{instId} midiMax mismatch vs chamber_strings"
        assert duetById[instId].midiProgram == chamberById[instId].midiProgram

    # Conftest top-level AST must not eagerly import heavy MuseScoreOracle or DeTailStore
    conftestSrc = (PROJECT_ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    tree = ast.parse(conftestSrc)
    topImports = [
        node.module or ""
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
    ]
    assert not any("MuseScoreOracle" in m or "DeTailStore" in m for m in topImports), (
        f"conftest.py still eagerly imports heavy calibration modules at top-level: {topImports}"
    )

    # calibrated_duet_store must copy DB per-function (not share mutable session DB)
    assert "shutil.copy" in conftestSrc or "copy2" in conftestSrc, (
        "calibrated_duet_store must copy SQLite DB per function to prevent session mutation poisoning"
    )
    assert "(88 - 55 + 1)" not in conftestSrc, "conftest.py still hardcodes stale magic MIDI range counts"


def test_fx35_1_audio_helpers_synthesize_validation_and_post_envelope_norm() -> None:
    """FX35.1: synthesizeHarmonicTone lives in tests/_audio_helpers.py, validates inputs/Nyquist, and normalizes post-envelope."""
    from tests._audio_helpers import SR, synthesizeHarmonicTone
    import tests.conftest as cf

    assert cf.SR == SR == 44100
    assert cf.synthesizeHarmonicTone is synthesizeHarmonicTone

    # Reject sr <= 0, durationSec <= 0, phases length mismatch, and all harmonics >= Nyquist (silent all-zero!)
    with pytest.raises(ValueError, match="sr"):
        synthesizeHarmonicTone(69, 0.5, sr=0)
    with pytest.raises(ValueError, match="durationSec"):
        synthesizeHarmonicTone(69, 0.0)
    with pytest.raises(ValueError, match="durationSec"):
        synthesizeHarmonicTone(69, -0.5)
    with pytest.raises(ValueError, match="phases"):
        synthesizeHarmonicTone(69, 0.5, harmonics=(1.0, 0.5, 0.25), phases=(0.0, 0.1))
    with pytest.raises(ValueError, match="Nyquist"):
        synthesizeHarmonicTone(135, 0.2, sr=44100)  # f0 ~ 19.9 kHz >= 0.45 * 44100 Hz
    with pytest.raises(ValueError, match="Nyquist"):
        synthesizeHarmonicTone(108, 0.2, sr=8000)   # f0 = 4186 Hz >= 0.45 * 8000 Hz

    # Post-envelope peak normalization on short staccato note (attack 20ms + release 40ms > 30ms duration)
    yShort = synthesizeHarmonicTone(69, 0.030, sr=44100, amplitude=0.30, attackSec=0.02, releaseSec=0.04)
    assert yShort.dtype == np.float32 and yShort.ndim == 1
    assert np.all(np.isfinite(yShort))
    assert abs(float(np.max(np.abs(yShort))) - 0.30) < 1e-4, (
        f"Post-envelope peak mismatch: expected 0.30, got {float(np.max(np.abs(yShort))):.4f}"
    )


def test_fx35_2_3_dna_part_tests_hygiene_contracts() -> None:
    """FX35.2 & FX35.3: 0 keyTonic= in test_dna_part_a..d, no double note-off in part_b, sys.executable CLI, FFmpeg timeout=60."""
    testsDir = PROJECT_ROOT / "tests"
    for suffix in ("a", "b", "c", "d"):
        p = testsDir / f"test_dna_part_{suffix}.py"
        txt = p.read_text(encoding="utf-8")
        assert "keyTonic=" not in txt, f"Invalid extra field keyTonic= still present in {p.name}"
        assert "savemymusic.exe" not in txt or '"""' in txt and 'Path(".venv/Scripts/savemymusic.exe")' not in txt, (
            f"Hardcoded Windows-only .venv/Scripts/savemymusic.exe still in {p.name}"
        )

    # Double note-off removed in part_b
    partB = (testsDir / "test_dna_part_b.py").read_text(encoding="utf-8")
    assert 'Message("note_on", channel=0, note=p, velocity=0' not in partB
    assert 'Message("note_on", channel=1, note=p, velocity=0' not in partB

    # FFmpeg subprocess calls in part_c and part_d include timeout=60
    for name in ("test_dna_part_c.py", "test_dna_part_d.py"):
        src = (testsDir / name).read_text(encoding="utf-8")
        assert "timeout=60" in src, f"Missing timeout=60 on FFmpeg subprocess.run in {name}"


def test_rf18_r7_12_audio_helper_rejects_nan_bool_and_negative_envelope() -> None:
    """[RF18 / R7-12] synthesizeHarmonicTone rejects bool/NaN midiPitch, non-finite harmonics/phases, and invalid attack/release."""
    from tests._audio_helpers import synthesizeHarmonicTone

    with pytest.raises(ValueError, match="midiPitch"):
        synthesizeHarmonicTone(True, 0.2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="midiPitch"):
        synthesizeHarmonicTone(float("nan"), 0.2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="harmonics"):
        synthesizeHarmonicTone(69, 0.2, harmonics=(float("nan"),))
    with pytest.raises(ValueError, match="harmonics"):
        synthesizeHarmonicTone(69, 0.2, harmonics=(1.0, float("inf")))
    with pytest.raises(ValueError, match="phases"):
        synthesizeHarmonicTone(69, 0.2, harmonics=(1.0,), phases=(float("nan"),))
    with pytest.raises(ValueError, match="attackSec"):
        synthesizeHarmonicTone(69, 0.2, attackSec=-0.01)
    with pytest.raises(ValueError, match="attackSec"):
        synthesizeHarmonicTone(69, 0.2, attackSec=float("nan"))
    with pytest.raises(ValueError, match="releaseSec"):
        synthesizeHarmonicTone(69, 0.2, releaseSec=-0.01)
    with pytest.raises(ValueError, match="releaseSec"):
        synthesizeHarmonicTone(69, 0.2, releaseSec=float("inf"))


def _checkDnaPartAst(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "savemymusic.exe" not in node.value.lower(), (
                f"Stale savemymusic.exe literal in {path.name}:{node.lineno}: {node.value!r}"
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run":
            kwNames = {kw.arg for kw in node.keywords}
            assert "timeout" in kwNames, f"subprocess.run missing timeout= in {path.name}:{node.lineno}"


def test_rf18_r7_13_r7_14_conftest_closing_and_ast_cli_hygiene() -> None:
    """[RF18 / R7-13 & R7-14] conftest wraps sqlite3.connect in contextlib.closing; AST verifies zero savemymusic.exe & CLI timeouts."""
    testsDir = PROJECT_ROOT / "tests"
    conftestTree = ast.parse((testsDir / "conftest.py").read_text(encoding="utf-8"))
    hasClosingConnect = any(
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "closing")
            or (isinstance(node.func, ast.Name) and node.func.id == "closing")
        )
        and node.args
        and isinstance(node.args[0], ast.Call)
        and isinstance(node.args[0].func, ast.Attribute)
        and node.args[0].func.attr == "connect"
        for node in ast.walk(conftestTree)
    )
    assert hasClosingConnect, "tests/conftest.py must wrap sqlite3.connect(...) in contextlib.closing(...)"

    for suffix in ("a", "b", "c", "d"):
        _checkDnaPartAst(testsDir / f"test_dna_part_{suffix}.py")
