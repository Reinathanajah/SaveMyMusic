"""Unit tests for lean `engine.spectral.CQTNMF` tuning estimation and phase-invariant CQT."""
from __future__ import annotations

import librosa
import numpy as np
import pytest

from engine.Config import CQTConfig
from engine.spectral.CQTNMF import (
    computePhaseInvariantCqt,
    estimateAudioTuningBins,
    tuningBinsToCents,
)


def _detunedChord(cents: float, durSec: float = 3.0, sr: int = 44100) -> np.ndarray:
    t = np.arange(int(sr * durSec), dtype=np.float64) / float(sr)
    scale = 2.0 ** (cents / 1200.0)
    y = np.zeros_like(t)
    for midi in (45, 52, 57, 64, 69):
        f0 = float(librosa.midi_to_hz(midi)) * scale
        y += 0.35 * np.sin(2.0 * np.pi * f0 * t) + 0.18 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
    return (y / (np.max(np.abs(y)) + 1e-9) * 0.5).astype(np.float32)


def test_estimate_tuning_circular_median_branch_cut_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Circular median around +-50c must not collapse to 0.0; handles stereo 2D and rejects NaN."""
    ccfg = CQTConfig()
    sr = ccfg.sampleRate

    vals = iter([-0.49, -0.48, 0.48, 0.49])
    monkeypatch.setattr(librosa, "estimate_tuning", lambda **kwargs: next(vals))
    yLong = _detunedChord(0.0, durSec=45.0, sr=sr)
    tbWrap = estimateAudioTuningBins(yLong, ccfg)
    assert abs(tuningBinsToCents(tbWrap, ccfg.binsPerOctave)) >= 45.0
    monkeypatch.undo()

    cPos = tuningBinsToCents(estimateAudioTuningBins(_detunedChord(45.0, sr=sr), ccfg), ccfg.binsPerOctave)
    cNeg = tuningBinsToCents(estimateAudioTuningBins(_detunedChord(-45.0, sr=sr), ccfg), ccfg.binsPerOctave)
    assert 38.0 <= cPos <= 50.0
    assert -50.0 <= cNeg <= -38.0

    y22 = _detunedChord(22.0, durSec=2.5, sr=sr)
    stereo = np.stack([y22, y22], axis=0)
    cStereo = tuningBinsToCents(estimateAudioTuningBins(stereo, ccfg), ccfg.binsPerOctave)
    assert 17.0 <= cStereo <= 27.0

    yNan = y22.copy()
    yNan[10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        estimateAudioTuningBins(yNan, ccfg)


def test_compute_phase_invariant_cqt_guards() -> None:
    """Phase-invariant CQT rejects invalid hopLength and produces non-negative finite frames."""
    badCqtCfg = CQTConfig.model_construct(sampleRate=44100, hopLength=0, fminMidi=21, fmaxMidi=108, binsPerOctave=36)
    with pytest.raises(ValueError):
        computePhaseInvariantCqt(np.zeros(4096, dtype=np.float32), badCqtCfg)

    ccfg = CQTConfig()
    y = _detunedChord(0.0, durSec=0.5, sr=ccfg.sampleRate)
    vObs = computePhaseInvariantCqt(y, ccfg)
    assert vObs.shape[0] == ccfg.nBins
    assert np.all(np.isfinite(vObs)) and float(np.min(vObs)) >= 0.0
