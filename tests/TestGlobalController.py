"""Unit tests for lean `GlobalController` (`runGlobalController`, voicing, ergonomics, and RMS telemetry)."""
from __future__ import annotations

import numpy as np
import pytest

from engine.conductor.GlobalController import (
    _measureBeatSpansAndRms,
    _shapeConnectedNoteVelocities,
    runGlobalController,
)
from engine.Config import loadPreset
from engine.Schema import DYNAMICS_ORDER_8, CandidateNoteGraph, NoteEvent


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
    gOut = runGlobalController(g, _makeSineAudio(dur), preset, sampleRate=22050)
    assert gOut.beatTimesSec == bts
    assert len(gOut.notes) == len(notes)
    assert len(gOut.beatTemposBpm) == len(bts)
    assert len(gOut.beatDynamics) == len(bts)
    assert len(set(gOut.beatDynamics)) >= 2

    # Compressed-audio piano velocity blend: soft rawVelocity (~52) on hot RMS must stay aligned with PhraseDynamics (not spike to fff).
    rankOf = {d: i for i, d in enumerate(DYNAMICS_ORDER_8)}
    softLoudNotes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=64,
            onsetSec=bts[k],
            offsetSec=bts[k] + 0.45,
            velocity=52 if k < 8 else 112,
            rawVelocity=52 if k < 8 else 112,
        )
        for k in range(16)
    ]
    gComp = CandidateNoteGraph(presetName=preset.name, durationSec=dur, tempoBpm=120.0, beatTimesSec=bts, notes=softLoudNotes)
    gCompOut = runGlobalController(gComp, _makeSineAudio(dur, ampLow=0.25, ampHigh=0.28), preset, sampleRate=22050)
    assert abs(rankOf[gCompOut.beatDynamics[1]] - rankOf[gCompOut.notes[1].dynamic]) <= 1
    assert gCompOut.beatDynamics[1] != "fff"


def test_global_controller_solo_cello_emits_smooth_hidden_tempos_and_hidden_dynamics() -> None:
    """Solo cello must emit duration-conserving hidden beat tempos and beat-level hidden dynamics."""
    cello = loadPreset("solo_cello")
    bts = [0.0, 0.58, 1.19, 1.79, 2.40, 2.97, 3.55, 4.21, 4.82, 5.40, 5.98, 6.60]
    dur = 7.20
    notes = [
        NoteEvent(instrumentId="cello", midiPitch=45 + (k % 7), onsetSec=bts[k], offsetSec=bts[k] + 0.50, velocity=85)
        for k in range(len(bts))
    ]
    g = CandidateNoteGraph(presetName=cello.name, durationSec=dur, tempoBpm=100.0, timeSigNum=3, timeSigDen=4, beatTimesSec=bts, notes=notes)
    gOut = runGlobalController(g, _makeSineAudio(dur, ampLow=0.012, ampHigh=0.28), cello, sampleRate=22050)
    assert len(gOut.beatTemposBpm) == len(bts)
    assert len(gOut.beatDynamics) == len(bts)
    assert len(set(gOut.beatDynamics)) >= 2
    rawDur = sum(max(0.10, (bts[i + 1] if i + 1 < len(bts) else dur) - bts[i]) for i in range(len(bts)))
    smoothDur = sum(60.0 / bpm for bpm in gOut.beatTemposBpm)
    assert abs(smoothDur - rawDur) <= 0.05, f"Smoothed hidden tempos drifted wall-clock duration: {smoothDur} vs {rawDur}"
    # Scale alignment: final loud beat hidden dynamic must stay within 1 rank of printed phrase dynamic (no 2-rank drop!)
    rankOf = {d: i for i, d in enumerate(DYNAMICS_ORDER_8)}
    assert abs(rankOf[gOut.beatDynamics[-1]] - rankOf[gOut.notes[-1].dynamic]) <= 1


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
    gOut = runGlobalController(gEns, _makeSineAudio(8.0), ensPreset, sampleRate=22050)
    vlnVel = np.mean([n.velocity for n in gOut.notes if n.instrumentId == "violin"])
    cloVel = np.mean([n.velocity for n in gOut.notes if n.instrumentId == "cello"])
    assert vlnVel > cloVel
    assert len(gOut.beatTemposBpm) == len(bts)
    assert gOut.beatDynamics == []


def test_measure_beat_spans_and_empty_span_fail_loud() -> None:
    spans, rms = _measureBeatSpansAndRms(_makeSineAudio(2.0), 22050, [0.0, 0.5, 1.0, 1.5], 2.0, 120.0)
    assert len(spans) == 4 and len(rms) == 4 and np.all(np.isfinite(rms))

    n = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.5, velocity=80)
    with pytest.raises(ValueError, match="beatSpans"):
        _shapeConnectedNoteVelocities(
            [n],
            beatSpans=[],
            smoothBeatRmsDb=np.zeros(0, dtype=np.float64),
            isTwoHandPiano=True,
        )
