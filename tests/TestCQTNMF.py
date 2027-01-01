"""Unit tests for lean `engine.spectral.CQTNMF` tuning estimation and phase-invariant CQT."""
from __future__ import annotations

import librosa
import numpy as np
import pytest

from engine.Config import CQTConfig, loadPreset
from engine.Schema import NoteEvent
from engine.spectral.CQTNMF import (
    computePhaseInvariantCqt,
    estimateAudioTuningBins,
    estimateStringMicrotones,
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


def _synthStringTone(
    midi: int,
    cents: float,
    durSec: float = 0.6,
    sr: int = 44100,
    refA4Hz: float = 440.0,
    vibCents: float = 0.0,
    vibHz: float = 5.5,
) -> np.ndarray:
    t = np.arange(int(round(sr * durSec)), dtype=np.float64) / float(sr)
    fBase = refA4Hz * (2.0 ** ((float(midi) - 69.0 + cents / 100.0) / 12.0))
    if vibCents > 0.0:
        instFreq = fBase * (2.0 ** ((vibCents * np.sin(2.0 * np.pi * vibHz * t)) / 1200.0))
        phase = 2.0 * np.pi * np.cumsum(instFreq) / float(sr)
    else:
        phase = 2.0 * np.pi * fBase * t
    sig = 0.55 * np.sin(phase) + 0.30 * np.sin(2.0 * phase) + 0.15 * np.sin(3.0 * phase)
    return (sig / (np.max(np.abs(sig)) + 1e-9) * 0.5).astype(np.float32)


def test_estimate_string_microtones_detects_quarter_tones_and_rejects_vibrato_and_pythagorean() -> None:
    """Quarter-tones (+-50c) fire cleanly on bowed strings; vibrato (+-32c), Pythagorean (+18c), and piano stay 0.0."""
    sr = 44100
    cello = loadPreset("solo_cello")
    segs = [
        _synthStringTone(57, cents=50.0, durSec=0.6, sr=sr),                 # 0.0..0.6 -> +0.5 (quarter-sharp)
        _synthStringTone(57, cents=-50.0, durSec=0.6, sr=sr),                # 0.6..1.2 -> -0.5 (quarter-flat)
        _synthStringTone(57, cents=0.0, durSec=0.6, sr=sr, vibCents=32.0),   # 1.2..1.8 -> 0.0 (normal vibrato)
        _synthStringTone(57, cents=18.0, durSec=0.6, sr=sr),                 # 1.8..2.4 -> 0.0 (Pythagorean sharp)
        _synthStringTone(45, cents=50.0, durSec=0.6, sr=sr),                 # 2.4..3.0 -> +0.5 (low cello H2-verified)
    ]
    audio = np.concatenate(segs)
    notes = [
        NoteEvent(instrumentId="cello", midiPitch=57, onsetSec=0.0, offsetSec=0.6, velocity=80),
        NoteEvent(instrumentId="cello", midiPitch=57, onsetSec=0.6, offsetSec=1.2, velocity=80),
        NoteEvent(instrumentId="cello", midiPitch=57, onsetSec=1.2, offsetSec=1.8, velocity=80),
        NoteEvent(instrumentId="cello", midiPitch=57, onsetSec=1.8, offsetSec=2.4, velocity=80),
        NoteEvent(instrumentId="cello", midiPitch=45, onsetSec=2.4, offsetSec=3.0, velocity=80),
    ]
    out = estimateStringMicrotones(notes, audio, cello, sampleRate=sr, referenceA4Hz=440.0)
    assert [n.microtoneAlter for n in out] == [0.5, -0.5, 0.0, 0.0, 0.5]

    # Concert tuning A4=444 Hz (+15.7c) with an in-tune 12-TET note must NOT trigger a quarter-tone.
    y444 = _synthStringTone(57, cents=0.0, durSec=0.6, sr=sr, refA4Hz=444.0)
    n444 = [NoteEvent(instrumentId="cello", midiPitch=57, onsetSec=0.0, offsetSec=0.6, velocity=80)]
    assert estimateStringMicrotones(n444, y444, cello, sampleRate=sr, referenceA4Hz=444.0)[0].microtoneAlter == 0.0

    # Non-string instrument (solo_piano) must remain strictly 12-TET.
    piano = loadPreset("solo_piano")
    pNotes = [NoteEvent(instrumentId="piano_rh", midiPitch=57, onsetSec=0.0, offsetSec=0.6, velocity=80)]
    assert estimateStringMicrotones(pNotes, segs[0], piano, sampleRate=sr)[0].microtoneAlter == 0.0
