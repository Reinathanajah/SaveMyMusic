"""Unit tests for shared test helpers (`tests/conftest.py` and `tests/_audio_helpers.py`)."""
from __future__ import annotations

import ast

import numpy as np
import pytest

from engine.Config import PROJECT_ROOT, loadPreset


def test_duet_preset_ssot_and_conftest_lean_imports() -> None:
    """makeDuetPreset derives Violin & Cello ranges from chamber_strings.json; conftest stays lean."""
    import tests.conftest as cf

    chamber = loadPreset("chamber_strings")
    chamberById = {inst.id: inst for inst in chamber.instruments}
    duet = cf.makeDuetPreset()
    duetById = {inst.id: inst for inst in duet.instruments}

    assert set(duetById.keys()) == {"violin", "cello"}
    for instId in ("violin", "cello"):
        assert duetById[instId].midiMin == chamberById[instId].midiMin
        assert duetById[instId].midiMax == chamberById[instId].midiMax
        assert duetById[instId].midiProgram == chamberById[instId].midiProgram

    conftestSrc = (PROJECT_ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    tree = ast.parse(conftestSrc)
    topImports = [node.module or "" for node in tree.body if isinstance(node, ast.ImportFrom)]
    assert not any("MuseScoreOracle" in m or "DeTailStore" in m for m in topImports)
    assert "(88 - 55 + 1)" not in conftestSrc


def test_audio_helpers_synthesize_validation_and_post_envelope_norm() -> None:
    """synthesizeHarmonicTone validates inputs/Nyquist and normalizes post-envelope."""
    import tests.conftest as cf
    from tests._audio_helpers import SR, synthesizeHarmonicTone

    assert cf.SR == SR == 44100
    assert cf.synthesizeHarmonicTone is synthesizeHarmonicTone

    with pytest.raises(ValueError, match="sr"):
        synthesizeHarmonicTone(69, 0.5, sr=0)
    with pytest.raises(ValueError, match="durationSec"):
        synthesizeHarmonicTone(69, 0.0)
    with pytest.raises(ValueError, match="durationSec"):
        synthesizeHarmonicTone(69, -0.5)
    with pytest.raises(ValueError, match="phases"):
        synthesizeHarmonicTone(69, 0.5, harmonics=(1.0, 0.5, 0.25), phases=(0.0, 0.1))
    with pytest.raises(ValueError, match="Nyquist"):
        synthesizeHarmonicTone(135, 0.2, sr=44100)
    with pytest.raises(ValueError, match="Nyquist"):
        synthesizeHarmonicTone(108, 0.2, sr=8000)

    yShort = synthesizeHarmonicTone(69, 0.030, sr=44100, amplitude=0.30, attackSec=0.02, releaseSec=0.04)
    assert yShort.dtype == np.float32 and yShort.ndim == 1
    assert np.all(np.isfinite(yShort))
    assert abs(float(np.max(np.abs(yShort))) - 0.30) < 1e-4


def test_audio_helper_rejects_nan_bool_and_negative_envelope() -> None:
    """synthesizeHarmonicTone rejects bool/NaN midiPitch, non-finite harmonics/phases, and invalid envelopes."""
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
