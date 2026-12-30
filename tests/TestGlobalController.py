"""Unit tests for lean `GlobalController` (`runGlobalController`, voicing, ergonomics, and RMS telemetry)."""
from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

import engine.conductor.GlobalController as gcMod
from engine.conductor.GlobalController import (
    GlobalControllerReport,
    _extractPrintedBarDyns,
    _measureBeatSpansAndRms,
    runGlobalController,
)
from engine.Config import loadPreset
from engine.Schema import CandidateNoteGraph, NoteEvent


def _makeSineAudio(durationSec: float, sr: int = 22050, ampLow: float = 0.04, ampHigh: float = 0.28) -> np.ndarray:
    n = int(round(durationSec * sr))
    t = np.linspace(0.0, durationSec, n, endpoint=False)
    env = np.linspace(ampLow, ampHigh, n)
    return (env * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def test_global_controller_preserves_audio_beats_and_shapes_dynamics() -> None:
    preset = loadPreset("solo_piano")
    bts = [k * 0.5 for k in range(16)]
    dur = 8.0
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + (k % 8), onsetSec=bts[k], offsetSec=bts[k] + 0.35, velocity=50 + k * 4)
        for k in range(16)
    ]
    g = CandidateNoteGraph(presetName=preset.name, durationSec=dur, tempoBpm=120.0, beatTimesSec=bts, notes=notes)
    gOut, rep = runGlobalController(g, _makeSineAudio(dur), preset, sampleRate=22050)
    assert gOut.beatTimesSec == bts
    assert rep.totalBars >= 4
    assert len(gOut.notes) == len(notes)
    assert len(gOut.beatTemposBpm) == len(bts)


def test_global_controller_multi_instrument_and_cello_no_mix_rms_bleed() -> None:
    ensPreset = loadPreset("chamber_strings")
    bts = [k * 0.5 for k in range(16)]
    notes = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4, velocity=96)
        for k in range(16)
    ] + [
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4, velocity=48)
        for k in range(16)
    ]
    gEns = CandidateNoteGraph(presetName=ensPreset.name, durationSec=8.0, tempoBpm=120.0, beatTimesSec=bts, notes=notes)
    gOut, rep = runGlobalController(gEns, _makeSineAudio(8.0), ensPreset, sampleRate=22050)
    assert rep.totalBars >= 4
    vlnVel = np.mean([n.velocity for n in gOut.notes if n.instrumentId == "violin"])
    cloVel = np.mean([n.velocity for n in gOut.notes if n.instrumentId == "cello"])
    assert vlnVel > cloVel


def test_report_bounds_helpers_and_public_all() -> None:
    assert hasattr(gcMod, "__all__")
    assert all(not name.startswith("_") for name in gcMod.__all__)
    with pytest.raises(ValidationError):
        GlobalControllerReport(totalBars=-1)
    with pytest.raises(ValidationError):
        GlobalControllerReport(velocitySpreadP90P10=float("nan"))

    spans, rms = _measureBeatSpansAndRms(_makeSineAudio(2.0), 22050, [0.0, 0.5, 1.0, 1.5], 2.0, 120.0)
    assert len(spans) == 4 and len(rms) == 4 and np.all(np.isfinite(rms))
    dyns, ch = _extractPrintedBarDyns(
        [
            NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.5, dynamic="p"),
            NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=2.1, offsetSec=2.5, dynamic="f"),
        ],
        [(1, 0.0, 2.0), (2, 2.0, 4.0)],
    )
    assert dyns == ["p", "f"] and ch == 1
