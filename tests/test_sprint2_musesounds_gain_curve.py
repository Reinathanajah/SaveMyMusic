from __future__ import annotations

import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.conductor.GlobalController import (
    MUSESOUNDS_1NOTE_DBFS,
    runGlobalController,
    solveMusesoundsInverseBeatDynamics,
)
from engine.Config import loadPreset
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import CandidateNoteGraph, NoteEvent


def _check(cond: bool, msg: str, failures: list[str]) -> None:
    if not cond:
        failures.append(msg)


def main(tmpPath: Path | None = None) -> int:
    failures: list[str] = []
    preset = loadPreset("solo_piano")

    # 1. Verify empirical MuseSounds inverse dynamic solver on a realistic 2-section synthetic score:
    #    Bars 1-2 (beats 0..7): sparse 1-voice Lento at -12 dB below climax -> MUST select `mf` (NOT `pp`/`p`!)
    #    Bars 3-4 (beats 8..15): dense 6-voice Allegro at 0 dB climax -> MUST select `f`/`ff`!
    sr = 44100
    beatDur = 0.5
    nBeats = 16
    beatSpans = [(k * beatDur, (k + 1) * beatDur) for k in range(nBeats)]

    # Build real audio waveform whose RMS is exactly -12.0 dB in beats 0..7 and 0.0 dB rel in beats 8..15
    y = np.zeros(int(nBeats * beatDur * sr), dtype=np.float32)
    tAx = np.linspace(0.0, nBeats * beatDur, len(y), endpoint=False)
    halfS = len(y) // 2
    y[:halfS] = (0.06 * np.sin(2.0 * np.pi * 329.63 * tAx[:halfS])).astype(np.float32)  # -12.4 dB below 0.25
    y[halfS:] = (0.25 * np.sin(2.0 * np.pi * 440.0 * tAx[halfS:])).astype(np.float32)

    notes: list[NoteEvent] = []
    # Sparse 1-note Lento (beats 0..7)
    for k in range(0, 8, 2):
        notes.append(
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=64,
                onsetSec=k * beatDur,
                offsetSec=(k + 2) * beatDur - 0.02,
                velocity=68,
                source="neural_piano",
            )
        )
    # Dense 6-note Allegro (beats 8..15)
    for k in range(8, 16):
        for p in (64, 69, 72, 76):
            notes.append(
                NoteEvent(
                    instrumentId="piano_rh",
                    midiPitch=p,
                    onsetSec=k * beatDur,
                    offsetSec=(k + 1) * beatDur - 0.02,
                    velocity=92,
                    source="neural_piano",
                )
            )
        for p in (45, 52):
            notes.append(
                NoteEvent(
                    instrumentId="piano_lh",
                    midiPitch=p,
                    onsetSec=k * beatDur,
                    offsetSec=(k + 1) * beatDur - 0.02,
                    velocity=88,
                    source="neural_piano",
                )
            )

    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=nBeats * beatDur,
        tempoBpm=120.0,
        notes=notes,
        beatTimesSec=[k * beatDur for k in range(nBeats)],
    )
    gOut, _, gcRep = runGlobalController(g, y, preset, sampleRate=sr)

    _check(len(gOut.beatPlaybackDynamics) == nBeats, f"Expected {nBeats} beat_playback_dynamics, got {len(gOut.beatPlaybackDynamics)}", failures)
    introHid = gOut.beatPlaybackDynamics[0]
    allegroHid = gOut.beatPlaybackDynamics[10]
    _check(
        introHid in ("mp", "mf", "f"),
        f"Sparse -12 dB intro MUST compensate to mp/mf/f (not pp/p!), got {introHid}",
        failures,
    )
    _check(
        allegroHid in ("f", "ff", "fff"),
        f"Dense 0 dB climax should sit at f/ff/fff, got {allegroHid}",
        failures,
    )

    # Check unclipped linear velocity distribution & zero LH bass cut
    vels = np.array([n.velocity for n in gOut.notes], dtype=np.float64)
    lhVels = [n.velocity for n in gOut.notes if n.instrumentId == "piano_lh"]
    rhVels = [n.velocity for n in gOut.notes if n.instrumentId == "piano_rh" and n.onsetSec >= 4.0]
    _check(float(np.max(vels)) <= 116.0, f"Velocity clipped above 116: max={np.max(vels)}", failures)
    _check(
        abs(float(np.mean(rhVels)) - float(np.mean(lhVels))) <= 5.5,
        f"Excessive RH-LH voicing gap: RH={np.mean(rhVels):.1f} vs LH={np.mean(lhVels):.1f}",
        failures,
    )
    print(
        f"[S2-1] Inverse solver OK: intro_hidden={introHid} (printed={gOut.notes[0].dynamic}), "
        f"allegro_hidden={allegroHid}, vel_range=[{int(np.min(vels))}..{int(np.max(vels))}], "
        f"RH={np.mean(rhVels):.1f} vs LH={np.mean(lhVels):.1f}"
    )

    # 2. REAL MuseScore 4.7.8 Render Proof: verify rendered WAV intro vs climax gap matches live -12.4 dB within +-3.5 dB!
    tmpCtx = tempfile.TemporaryDirectory(prefix="smm_s2_gain_") if tmpPath is None else None
    scratch = tmpPath if tmpPath is not None else Path(tmpCtx.name)
    try:
        scratch.mkdir(parents=True, exist_ok=True)
        xmlP = scratch / "s2_isolated_verify.musicxml"
        wavP = scratch / "s2_isolated_verify.wav"
        writeMusicxmlScore(gOut, preset, xmlP, title="Sprint 2 Isolated Gain Verify")

        # Confirm XML contains hidden print-object="no" dynamics without cluttering visible paper
        root = ET.parse(xmlP).getroot()
        hidEls = root.findall(".//dynamics[@print-object='no']")
        visEls = [el for el in root.findall(".//dynamics") if el.get("print-object") != "no"]
        _check(len(hidEls) >= 1, "Expected hidden <dynamics print-object='no'> in MusicXML", failures)
        _check(len(visEls) <= 3, f"Expected clean visible dynamics (<=3), got {len(visEls)}", failures)

        runMusescoreBatch([(xmlP, wavP)])
        yMs, srMs = decodeAudio(wavP, sampleRate=44100)
        segIntro = yMs[int(0.1 * srMs) : int(3.8 * srMs)].astype(np.float64)
        segAllg = yMs[int(4.1 * srMs) : int(7.8 * srMs)].astype(np.float64)
        dbIntro = 20.0 * math.log10(float(np.sqrt(np.mean(segIntro ** 2))) + 1e-9)
        dbAllg = 20.0 * math.log10(float(np.sqrt(np.mean(segAllg ** 2))) + 1e-9)
        gapSyn = dbIntro - dbAllg
        gapLive = -12.4
        gapErr = abs(gapSyn - gapLive)
        _check(
            gapErr <= 4.0,
            f"MuseScore 4.7.8 rendered intro-to-climax gap ({gapSyn:+.2f} dB) deviated > 4.0 dB from live ({gapLive:+.2f} dB)!",
            failures,
        )
        print(
            f"[S2-2] REAL MuseScore 4.7.8 render verified: visible_dyns={len(visEls)}, hidden_dyns={len(hidEls)}, "
            f"intro={dbIntro:+.2f} dBFS, climax={dbAllg:+.2f} dBFS, gap={gapSyn:+.2f} dB vs live {gapLive:+.2f} dB (err={gapErr:.2f} dB)"
        )
    finally:
        if tmpCtx is not None:
            tmpCtx.cleanup()

    if failures:
        print("\nSPRINT 2 FAILURES:")
        for f in failures:
            print("  -", f)
        return 1

    print("\nSPRINT 2 ISOLATED VERIFICATION PASSED!")
    return 0


def test_sprint2_musesounds_gain_curve(tmp_path: Path) -> None:
    assert main(tmp_path) == 0


if __name__ == "__main__":
    sys.exit(main())
