from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.conductor.GlobalController import GlobalControllerReport, runGlobalController
from engine.Config import loadPreset
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent
from tests._xml_helpers import auditMusicxmlDurationConservation, parseXmlRootNoNs

_SR = 44100
_BEAT_DUR = 0.5
_N_BEATS = 16
_LIVE_GAP_DB = -12.4


def _buildTwoSectionScore() -> tuple[CandidateNoteGraph, np.ndarray, InstrumentationPreset]:
    """Build 16-beat solo piano score: Beats 0..7 sparse -12.4 dB Lento; Beats 8..15 dense 0 dB Allegro."""
    preset = loadPreset("solo_piano")
    y = np.zeros(int(_N_BEATS * _BEAT_DUR * _SR), dtype=np.float32)
    tAx = np.linspace(0.0, _N_BEATS * _BEAT_DUR, len(y), endpoint=False)
    halfS = len(y) // 2
    # 20 * log10(0.06 / 0.25) = -12.3958 dB (~ -12.4 dB)
    y[:halfS] = (0.06 * np.sin(2.0 * np.pi * 329.63 * tAx[:halfS])).astype(np.float32)
    y[halfS:] = (0.25 * np.sin(2.0 * np.pi * 440.0 * tAx[halfS:])).astype(np.float32)

    notes: list[NoteEvent] = []
    for k in range(0, 8, 2):
        notes.append(
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=64,
                onsetSec=k * _BEAT_DUR,
                offsetSec=(k + 2) * _BEAT_DUR - 0.02,
                velocity=68,
                source="neural_piano",
            )
        )
    for k in range(8, 16):
        for p in (64, 69, 72, 76):
            notes.append(
                NoteEvent(
                    instrumentId="piano_rh",
                    midiPitch=p,
                    onsetSec=k * _BEAT_DUR,
                    offsetSec=(k + 1) * _BEAT_DUR - 0.02,
                    velocity=92,
                    source="neural_piano",
                )
            )
        for p in (45, 52):
            notes.append(
                NoteEvent(
                    instrumentId="piano_lh",
                    midiPitch=p,
                    onsetSec=k * _BEAT_DUR,
                    offsetSec=(k + 1) * _BEAT_DUR - 0.02,
                    velocity=88,
                    source="neural_piano",
                )
            )

    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=_N_BEATS * _BEAT_DUR,
        tempoBpm=120.0,
        notes=notes,
        beatTimesSec=[k * _BEAT_DUR for k in range(_N_BEATS)],
    )
    return graph, y, preset


def _runControlledFixture() -> tuple[CandidateNoteGraph, GlobalControllerReport, InstrumentationPreset]:
    graph, y, preset = _buildTwoSectionScore()
    gOut, _, gcRep = runGlobalController(graph, y, preset, sampleRate=_SR)
    return gOut, gcRep, preset


def _assertVelocityDistribution(notes: list[NoteEvent]) -> None:
    vels = np.array([n.velocity for n in notes], dtype=np.float64)
    introVels = [n.velocity for n in notes if n.onsetSec < 4.0]
    lhVels = [n.velocity for n in notes if n.instrumentId == "piano_lh"]
    rhVels = [n.velocity for n in notes if n.instrumentId == "piano_rh" and n.onsetSec >= 4.0]
    assert 30.0 <= float(np.min(vels)) < float(np.max(vels)) <= 116.0, (
        f"Velocity distribution out of [30..116] or collapsed: min={np.min(vels)}, max={np.max(vels)}"
    )
    assert float(np.mean(rhVels)) > float(np.mean(introVels)) + 10.0, (
        f"Insufficient climax-vs-intro velocity contrast: climax={np.mean(rhVels):.1f} vs intro={np.mean(introVels):.1f}"
    )
    assert abs(float(np.mean(rhVels)) - float(np.mean(lhVels))) <= 5.5, (
        f"Excessive RH-LH voicing gap: RH={np.mean(rhVels):.1f} vs LH={np.mean(lhVels):.1f}"
    )


def test_sprint2_gain_curve_unit(tmp_path: Path) -> None:
    """FX134.1: Verify all 16 beat playback dynamics, velocity contrast, and XML visible/hidden dynamics."""
    gOut, gcRep, preset = _runControlledFixture()

    assert gcRep.totalBars == 4 and gcRep.totalBeats == _N_BEATS, (
        f"Expected 4 bars / {_N_BEATS} beats in GlobalControllerReport, got {gcRep.totalBars}/{gcRep.totalBeats}"
    )
    dyns = gOut.beatPlaybackDynamics
    assert len(dyns) == _N_BEATS, f"Expected {_N_BEATS} beatPlaybackDynamics, got {len(dyns)} ({dyns})"
    assert all(d in ("mp", "mf", "f") for d in dyns[:8]), (
        f"Sparse -12.4 dB intro (beats 0..7) must compensate to mp/mf/f (not pp/p!), got {dyns[:8]}"
    )
    assert all(d in ("f", "ff", "fff") for d in dyns[8:]), (
        f"Dense 0 dB climax (beats 8..15) must sit at f/ff/fff across all 8 beats, got {dyns[8:]}"
    )
    _assertVelocityDistribution(gOut.notes)

    xmlP = tmp_path / "s2_isolated_verify.musicxml"
    writeMusicxmlScore(gOut, preset, xmlP, title="Sprint 2 Isolated Gain Verify")
    audit = auditMusicxmlDurationConservation(xmlP)
    assert audit["durErr"] == 0, f"MusicXML duration conservation failed: {audit['errors']}"

    root = parseXmlRootNoNs(xmlP)
    hidEls = root.findall(".//dynamics[@print-object='no']")
    visEls = [el for el in root.findall(".//dynamics") if el.get("print-object") != "no"]
    assert len(hidEls) >= 1, f"Expected >= 1 hidden <dynamics print-object='no'> in MusicXML, got {len(hidEls)}"
    assert 2 <= len(visEls) <= 3, (
        f"Expected 2..3 visible printed dynamics (Bar 1 intro + Bar 3 climax), got {len(visEls)}"
    )


@pytest.mark.live_ms4
def test_sprint2_ms4_wav_gain_curve(tmp_path: Path) -> None:
    """FX134.2: Live MuseScore 4 render verifies non-silent WAV intro-to-climax gap matches -12.4 dB within +-4.0 dB."""
    gOut, _, preset = _runControlledFixture()
    xmlP = tmp_path / "s2_live_verify.musicxml"
    wavP = tmp_path / "s2_live_verify.wav"
    writeMusicxmlScore(gOut, preset, xmlP, title="Sprint 2 Live MS4 Gain Verify")

    runMusescoreBatch([(xmlP, wavP)])
    assert wavP.exists() and wavP.stat().st_size > 44, (
        f"MuseScore 4 failed to produce valid non-empty WAV header+data at {wavP}"
    )

    yMs, srMs = decodeAudio(wavP, sampleRate=_SR)
    assert len(yMs) >= int(7.8 * srMs), f"Rendered WAV truncated: len={len(yMs)} < {int(7.8 * srMs)}"
    segIntro = yMs[int(0.1 * srMs) : int(3.8 * srMs)].astype(np.float64)
    segAllg = yMs[int(4.1 * srMs) : int(7.8 * srMs)].astype(np.float64)
    dbIntro = 20.0 * math.log10(float(np.sqrt(np.mean(segIntro**2) + 1e-12)))
    dbAllg = 20.0 * math.log10(float(np.sqrt(np.mean(segAllg**2) + 1e-12)))
    assert dbAllg > -40.0 and dbIntro > -60.0, (
        f"Rendered WAV is silent/near-silent: intro={dbIntro:+.2f} dBFS, climax={dbAllg:+.2f} dBFS"
    )

    gapSyn = dbIntro - dbAllg
    gapErr = abs(gapSyn - _LIVE_GAP_DB)
    assert math.isfinite(gapErr) and gapErr <= 4.0, (
        f"MS4 intro-to-climax gap ({gapSyn:+.2f} dB) deviated > 4.0 dB from live ({_LIVE_GAP_DB:+.2f} dB, err={gapErr:.2f} dB)"
    )
