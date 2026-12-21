from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from engine.calibration.DeTailStore import DeTailStore, assignDuplicateTailVoices
from engine.Config import CQTConfig
from engine.Schema import InstrumentationPreset, NoteEvent


def _assertBasisMatrixValid(wSus: np.ndarray, wTail: np.ndarray, keys: list, records: list) -> None:
    assert wSus.shape[0] == CQTConfig().nBins  # full 88-key A0..C8 (264 bins)
    assert wSus.shape == wTail.shape and len(keys) == len(records) == wSus.shape[1]
    assert np.all(np.isfinite(wSus)) and np.all(wSus >= 0.0)
    assert np.allclose(np.linalg.norm(wSus, axis=0), 1.0, atol=1e-3), "All wSus columns must be unit L2-normalized"
    assert np.all(np.isfinite(wTail)) and np.all(wTail >= 0.0)
    assert float(np.linalg.norm(wTail)) > 0.0, "wTail matrix must not be identically zero"


def _assertC4HarmonicRatios(recMap: dict) -> None:
    vlnC4, vcC4 = recMap[("violin", 60)], recMap[("cello", 60)]
    assert vlnC4.sustainRms > 1e-4 and vcC4.sustainRms > 1e-4
    assert vlnC4.tailDecaySec > 0.0 and vcC4.tailDecaySec > 0.0
    for label, rec in (("violin", vlnC4), ("cello", vcC4)):
        assert len(rec.harmonicRatios) == 10, f"{label} C4 expected 10 harmonic ratios, got {len(rec.harmonicRatios)}"
        assert all(math.isfinite(h) and 0.0 <= h <= 1.0 for h in rec.harmonicRatios)
        assert math.isclose(max(rec.harmonicRatios), 1.0, abs_tol=1e-5)


def _assertC4OverlapAndTimbreContrast(wSus: np.ndarray, keys: list, records: list) -> None:
    recMap = {(r.instrumentId, r.midiPitch): r for r in records}
    colMap = {k: idx for idx, k in enumerate(keys)}
    _assertC4HarmonicRatios(recMap)
    vlnVec, vcVec = wSus[:, colMap[("violin", 60)]], wSus[:, colMap[("cello", 60)]]
    assert abs(float(np.linalg.norm(vlnVec)) - 1.0) < 1e-3 and abs(float(np.linalg.norm(vcVec)) - 1.0) < 1e-3
    cosSim = float(np.dot(vlnVec, vcVec) / (np.linalg.norm(vlnVec) * np.linalg.norm(vcVec)))
    assert cosSim < 0.99, f"Violin and Cello C4 spectral templates are not distinct (cosine={cosSim:.5f})"
    assert recMap[("violin", 76)].spectralCentroidHz > recMap[("cello", 48)].spectralCentroidHz * 1.5


@pytest.mark.live_ms4
def test_real_musescore4_batched_calibration_templates(
    calibrated_duet_store: tuple[DeTailStore, Path],
    duet_preset: InstrumentationPreset,
) -> None:
    store, dbPath = calibrated_duet_store
    assert dbPath.exists(), f"Expected calibration SQLite DB at {dbPath}"
    assert store.listInstruments(duet_preset.name) == ["cello", "violin"]
    wSus, keys, records, wTail = store.loadBasisMatrix(duet_preset.name)
    _assertBasisMatrixValid(wSus, wTail, keys, records)
    _assertC4OverlapAndTimbreContrast(wSus, keys, records)


def test_duplicate_tail_voice_assignment() -> None:
    """Fast pure unit test (zero live MS4 dependency): double-stop chord vs contrapuntal Voice 2."""
    # 1. Equal-duration simultaneous double-stop notes stay together as a Voice 1 chord (including repeated pitch)
    chordNotes = [
        NoteEvent(instrumentId="violin", midiPitch=64, onsetSec=0.0, offsetSec=1.0, velocity=80, confidence=0.9),
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=1.0, velocity=80, confidence=0.9),
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=1.0, offsetSec=2.0, velocity=80, confidence=0.9),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=1.0, offsetSec=2.0, velocity=80, confidence=0.9),
    ]
    assignedChord = assignDuplicateTailVoices(chordNotes)
    byKeyChord = {(n.onsetSec, n.midiPitch): n.voice for n in assignedChord}
    assert len(byKeyChord) == len(assignedChord), "Duplicate (onsetSec, midiPitch) collision in chord test"
    assert byKeyChord[(0.0, 72)] == 1 and byKeyChord[(0.0, 64)] == 1
    assert byKeyChord[(1.0, 72)] == 1 and byKeyChord[(1.0, 74)] == 1

    # 2. True contrapuntal inner/bass voice entering mid-sustain of a held upper note goes to Voice 2
    contraNotes = [
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=0.0, offsetSec=2.0, velocity=85, confidence=0.9),
        NoteEvent(instrumentId="violin", midiPitch=64, onsetSec=0.5, offsetSec=1.0, velocity=80, confidence=0.9),
        NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=1.0, offsetSec=1.5, velocity=80, confidence=0.9),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=2.0, offsetSec=3.0, velocity=85, confidence=0.9),
    ]
    assignedContra = assignDuplicateTailVoices(contraNotes)
    byKeyContra = {(n.onsetSec, n.midiPitch): n.voice for n in assignedContra}
    assert len(byKeyContra) == len(assignedContra), "Duplicate (onsetSec, midiPitch) collision in counterpoint test"
    assert byKeyContra[(0.0, 76)] == 1 and byKeyContra[(0.5, 64)] == 2
    assert byKeyContra[(1.0, 67)] == 2 and byKeyContra[(2.0, 74)] == 1


def test_slice_residual_persistence(tmp_path: Path) -> None:
    dbPath = tmp_path / "res.sqlite"
    store = DeTailStore(dbPath)
    store.saveResidualBar("run_001", 1, 0.0, 2.0, 0.123, 0.877)
    store.saveResidualBar("run_001", 2, 2.0, 4.0, 0.456, 0.544)
    # Upsert update must overwrite measure 2 cleanly without duplicating rows
    store.saveResidualBar("run_001", 2, 2.0, 4.0, 0.111, 0.889)

    # Re-open from disk to prove real SQLite persistence & upsert semantics
    reloaded = DeTailStore(dbPath)
    bars = reloaded.loadResidualBars("run_001")
    assert len(bars) == 2, f"Expected 2 upserted residual bars, got {len(bars)}: {bars}"

    assert bars[0].measureNumber == 1
    assert math.isclose(bars[0].startSec, 0.0, abs_tol=1e-6)
    assert math.isclose(bars[0].endSec, 2.0, abs_tol=1e-6)
    assert math.isclose(bars[0].cqtResidual, 0.123, abs_tol=1e-6)
    assert math.isclose(bars[0].confidence, 0.877, abs_tol=1e-6)

    assert bars[1].measureNumber == 2
    assert math.isclose(bars[1].startSec, 2.0, abs_tol=1e-6)
    assert math.isclose(bars[1].endSec, 4.0, abs_tol=1e-6)
    assert math.isclose(bars[1].cqtResidual, 0.111, abs_tol=1e-6)
    assert math.isclose(bars[1].confidence, 0.889, abs_tol=1e-6)

    assert reloaded.loadResidualBars("run_nonexistent") == []
