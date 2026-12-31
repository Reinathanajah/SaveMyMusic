"""Unit tests for lean `PosteriorAttributeFuser` (A9/A3 onset, A7 dual offsets, velocity fusion, s0 calibration)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from engine.Config import CQTConfig
from engine.coupled.PosteriorAttributeFuser import (
    _estimateSubFrameRiseSec,
    _mergeSustainSpans,
    _trimUnpedaledHallTail,
    applyT5OnsetAndDualOffsetFusion,
    computeDualOffsetsA7,
    fuseVelocityA9A20,
    refineOnsetA9A3,
)
from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.spectral.HotSpectralDB import MIDI_MIN_88, buildHotSpectralDb


def _synthTone(notes: list[tuple[int, float, float, float]], durationSec: float = 2.5, sr: int = 44100) -> np.ndarray:
    t = np.arange(int(round(durationSec * sr)), dtype=np.float64) / float(sr)
    y = np.zeros_like(t)
    for midi, t0, t1, decay in notes:
        f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
        mask = (t >= t0) & (t < t1)
        dt = np.maximum(0.0, t[mask] - t0)
        env = np.minimum(1.0, dt / 0.004) * np.exp(-decay * dt)
        y[mask] += 0.35 * env * (np.sin(2.0 * math.pi * f0 * t[mask]) + 0.30 * np.sin(4.0 * math.pi * f0 * t[mask]))
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.95:
        y = y * (0.95 / peak)
    return y.astype(np.float32)


def test_subframe_onset_alignment_and_nan_guards() -> None:
    microSec = 256.0 / 44100.0
    nMicro = 200
    tGrid = np.arange(nMicro, dtype=np.float64) * microSec
    t0 = 0.500
    fluxRow = np.exp(-0.5 * ((tGrid - t0) / 0.016) ** 2).astype(np.float32)
    fluxRow[fluxRow < 1e-3] = 0.0
    tRise = _estimateSubFrameRiseSec(fluxRow, microSec, t0)
    assert tRise is not None and abs(tRise - t0) <= 0.004
    assert _estimateSubFrameRiseSec(fluxRow, 0.0, t0) is None
    assert _estimateSubFrameRiseSec(fluxRow, microSec, nMicro * microSec + 0.5) is None

    flux = np.zeros((88, 600), dtype=np.float32)
    m0 = int(round(1.000 / microSec))
    flux[60 - MIDI_MIN_88, m0 - 2 : m0 + 3] = np.array([0.3, 0.7, 1.0, 0.6, 0.2], dtype=np.float32)
    stub = SimpleNamespace(
        pitchAttackFlux=flux, microFrameDurationSec=microSec,
        pitchAttackJumpDb=lambda p, t: 18.0,
        pitchTonalMetrics=lambda p, t0s, t1s, archetype="hammered_plucked_poly": (0.9, 20.0, 1.0),
    )
    uncPost = NotePosteriorRecord(60, 1.008, 1.40, 1.40, 1.40, 0.70, 0.70, 1.10, 2.0, 80.0, 0.5)
    with pytest.raises(ValueError):
        refineOnsetA9A3(60, float("nan"), 1.40, uncPost, stub)
    with pytest.raises(ValueError):
        fuseVelocityA9A20(80.0, float("nan"), 0.0, None)

    nanBound = NotePosteriorRecord(60, 1.008, 1.40, 1.40, 1.40, 0.70, 0.70, float("nan"), 2.0, 80.0, 0.5)
    with pytest.raises(ValueError, match="hBound"):
        refineOnsetA9A3(60, 1.008, 1.40, nanBound, stub)


def test_per_inst_isolation_sustain_spans_and_raw_duration_immutability() -> None:
    assert _mergeSustainSpans([(0.45, 1.15), (1.05, 1.40)]) == [(0.45, 1.40)]
    cqtCfg = CQTConfig()
    audio = _synthTone([(60, 0.50, 1.30, 0.5)], durationSec=2.2, sr=cqtCfg.sampleRate)
    hotDb = buildHotSpectralDb(audio, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=0.4))

    nRh = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.500, offsetSec=1.200, velocity=85, confidence=0.98)
    nLh = NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.700, offsetSec=1.100, velocity=82, confidence=0.98)
    graph = CandidateNoteGraph(presetName="solo_piano", durationSec=2.2, tempoBpm=120.0, notes=[nRh, nLh])
    with StateTensor.openRun("t5_iso") as z:
        z.posteriors = [
            NotePosteriorRecord(60, 0.500, 1.200, 1.200, 1.200, 0.98, 0.95, 0.10, 4.0, 85.0, 0.2),
            NotePosteriorRecord(60, 0.700, 1.100, 1.100, 1.100, 0.98, 0.95, 0.10, 4.0, 82.0, 0.2),
        ]
        fused = applyT5OnsetAndDualOffsetFusion(graph, hotDb, z, hallRt60Sec=0.4)
        outRh = next(n for n in fused.notes if n.instrumentId == "piano_rh")
        assert abs(outRh.offsetSec - 1.200) < 1e-3

    fastNotated, _, _ = computeDualOffsetsA7(60, 0.500, 0.530, [], 0.515, hotDb, hallRt60Sec=0.4)
    assert 0.500 < fastNotated <= 0.515

    audioTrim = _synthTone([(60, 0.50, 0.72, 3.0)], durationSec=2.0, sr=cqtCfg.sampleRate)
    hotTrim = buildHotSpectralDb(audioTrim, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=1.6))
    nFixed = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.50, offsetSec=0.95, velocity=80, confidence=0.98, rawDurationSec=0.4321)
    with StateTensor.openRun("t5_rawdur") as z2:
        z2.posteriors = [NotePosteriorRecord(60, 0.50, 0.95, 0.95, 0.95, 0.98, 0.95, 0.15, 4.0, 80.0, 0.2)]
        fusedTrim = applyT5OnsetAndDualOffsetFusion(CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=[nFixed]), hotTrim, z2, hallRt60Sec=1.6)
        assert fusedTrim.notes[0].rawDurationSec == 0.4321

    microSec = 256.0 / 44100.0
    mag = np.zeros(400, dtype=np.float32)
    snr = np.zeros(400, dtype=np.float32)
    mOn = int(round(0.50 / microSec))
    mOff = int(round(0.95 / microSec))
    mag[mOn : mOff + 1] = np.linspace(1.0, 0.06, mOff - mOn + 1, dtype=np.float32)
    snr[mOn : mOff + 1] = 4.0
    keptOff, trimmed = _trimUnpedaledHallTail(mag, snr, microSec, 0.50, 0.95, hallRt60Sec=1.6, midiPitch=84)
    assert not trimmed and abs(keptOff - 0.95) < 1e-4


def test_velocity_bounds_and_s0_calibration_normalization() -> None:
    assert fuseVelocityA9A20(18.0, 16.0, 0.0, None) == 28
    assert fuseVelocityA9A20(125.0, 126.0, 0.0, None) == 122
    maxEnt = NotePosteriorRecord(60, 0.5, 1.0, 1.0, 1.0, 0.70, 0.70, 1.0, 1.0, 100.0, 1.0)
    assert 65 <= fuseVelocityA9A20(100.0, 40.0, 0.0, maxEnt) <= 67

    cqtCfg = CQTConfig()
    audio = _synthTone([(60, 0.50, 1.10, 0.5)], durationSec=1.8, sr=cqtCfg.sampleRate)
    hotDb = buildHotSpectralDb(audio, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=0.3))
    note = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.50, offsetSec=1.10, velocity=85, confidence=0.98)
    graph = CandidateNoteGraph(presetName="solo_piano", durationSec=1.8, tempoBpm=120.0, notes=[note])
    temp = 1.5
    bias = -0.25
    with StateTensor.openRun("t5_s0") as z:
        z.s0Temperature = temp
        z.s0Bias = bias
        z.posteriors = [NotePosteriorRecord(60, 0.50, 1.10, 1.10, 1.10, 0.98, 0.95, 0.10, 3.0 * temp + bias, 85.0, 0.2)]
        applyT5OnsetAndDualOffsetFusion(graph, hotDb, z, hallRt60Sec=0.3)
        assert len(z.posteriors) == 1 and z.posteriors[0].s0Cal == pytest.approx(3.0, abs=1e-5)
