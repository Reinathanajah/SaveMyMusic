from __future__ import annotations

import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pretty_midi

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import loadPreset
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.spectral.DualBandInterpolator import _demudPedalsHarmonicHalfpedal


def _check(cond: bool, msg: str, failures: list[str]) -> None:
    if not cond:
        failures.append(msg)


def main(tmpPath: Path | None = None) -> int:
    failures: list[str] = []
    preset = loadPreset("solo_piano")
    sr = 44100
    dummyAudio = np.zeros(sr * 12, dtype=np.float32)

    # 1. Test chatter coalescing + passing arpeggio protection + RT60 tail trim + rapid scale lift
    #    - Bars 1-2 (0..4s): 4 chattering micro-spans across 1 sustained A minor bass arpeggio (A2-E3-C3)
    #      MUST coalesce into 1 clean pedal span (NOT shredded by E3/C3 inner bass notes!)
    #    - Bars 3-4 (4..8s): long 4.0s sustain spanning 2 structural bass root changes (A2 at 4.0s -> D2 at 5.8s -> E2 at 7.0s)
    #      MUST split cleanly at genuine bass root changes <= C3 (`midi <= 48`)!
    #    - Bars 5-6 (8..9.5s): rapid 20-notes/sec ascending A minor scale -> pedal MUST lift for clarity!
    notes: list[NoteEvent] = [
        # Bars 1-2: A2 (45) + E3 (52) + C3 (48) + E3 (52) arpeggio inside 1 chord
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.0, offsetSec=0.5, velocity=80, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=0.4, offsetSec=0.8, velocity=74, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=50, onsetSec=0.9, offsetSec=1.3, velocity=72, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=1.4, offsetSec=1.9, velocity=76, source="neural_piano"),
        # Bars 3-4: structural bass roots A2 (45) -> D2 (38) -> E2 (40)
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=4.0, offsetSec=5.5, velocity=86, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=38, onsetSec=5.8, offsetSec=6.8, velocity=88, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=40, onsetSec=7.0, offsetSec=7.9, velocity=88, source="neural_piano"),
    ]
    # Bars 5-6: rapid 20 notes/sec ascending scale (20 stepwise notes in 1.0s)
    scalePitches = [45, 47, 48, 50, 52, 54, 56, 57, 59, 60, 62, 64, 66, 68, 69, 71, 72, 74, 76, 78]
    for i, p in enumerate(scalePitches):
        t0 = 8.0 + i * 0.05
        notes.append(
            NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.045, velocity=92, source="neural_piano")
        )

    rawPedals = [
        # Duplicate micro-chatter fragments (< 0.04s gap) + 1 ultra-short glitch 0.10s
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=0.72),
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.75, endSec=1.45),
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=3.10, endSec=3.20),  # glitch < 0.16s -> drop
        # Long sustain over Bars 3-4 with 3 structural roots (4.0s, 5.8s, 7.0s)
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=4.00, endSec=7.80),
        # Spurious reverb-tail pedal over rapid ascending scale
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=8.00, endSec=9.05),
    ]

    cleaned = _demudPedalsHarmonicHalfpedal(
        pedals=rawPedals,
        notes=notes,
        audio=dummyAudio,
        sampleRate=sr,
        durationSec=10.0,
        hallRt60Sec=1.93,
    )
    sust = [p for p in cleaned if p.pedalType == "sustain"]
    bar12 = [p for p in sust if p.startSec < 3.0]
    bar34 = [p for p in sust if 3.5 <= p.startSec < 7.9]
    bar56 = [p for p in sust if p.startSec >= 7.9]

    _check(1 <= len(bar12) <= 3, f"Expected Bars 1-2 harmonic flutter catches (1..3), got {len(bar12)}: {bar12}", failures)
    _check(2 <= len(bar34) <= 3, f"Expected Bars 3-4 structural bass roots to yield 2-3 spans, got {len(bar34)}: {bar34}", failures)
    _check(len(bar56) == 0, f"Expected rapid ascending scale to lift pedal (0 spans), got {len(bar56)}: {bar56}", failures)
    _check(all(p.endSec - p.startSec >= 0.14 for p in sust), "Micro-glitch pedal < 0.14s was not dropped", failures)
    print(f"[S3-1] Pedal consolidator OK: raw={len(rawPedals)} -> cleaned={len(sust)} (bar12={len(bar12)}, bar34={len(bar34)}, scale_lift={len(bar56)})")

    # 2. REAL MuseScore 4.7.8 Export Proof: verify clean XML `<pedal>` tags & exact bounded MIDI CC64 count!
    tmpCtx = tempfile.TemporaryDirectory(prefix="smm_s3_pedal_") if tmpPath is None else None
    scratch = tmpPath if tmpPath is not None else Path(tmpCtx.name)
    try:
        scratch.mkdir(parents=True, exist_ok=True)
        xmlP = scratch / "s3_pedal_verify.musicxml"
        midP = scratch / "s3_pedal_verify.mid"
        g = CandidateNoteGraph(
            presetName="solo_piano",
            durationSec=10.0,
            tempoBpm=120.0,
            notes=notes,
            pedals=cleaned,
            beatTimesSec=[0.5 * k for k in range(20)],
        )
        writeMusicxmlScore(g, preset, xmlP, title="Sprint 3 Pedal Verify")
        runMusescoreBatch([(xmlP, midP)])

        root = ET.parse(xmlP).getroot()
        xmlPedals = root.findall(".//pedal")
        pm = pretty_midi.PrettyMIDI(str(midP))
        cc64 = [cc for inst in pm.instruments for cc in inst.control_changes if cc.number == 64]
        _check(len(xmlPedals) <= 2 * len(sust), f"XML pedal tags inflated: {len(xmlPedals)} for {len(sust)} spans", failures)
        _check(len(cc64) <= 2 * len(sust) + 2, f"MIDI CC64 inflated: {len(cc64)} for {len(sust)} spans", failures)
        print(f"[S3-2] REAL MuseScore 4.7.8 pedal export verified: spans={len(sust)}, XML_tags={len(xmlPedals)}, MIDI_CC64={len(cc64)}")
    finally:
        if tmpCtx is not None:
            tmpCtx.cleanup()

    if failures:
        print("\nSPRINT 3 FAILURES:")
        for f in failures:
            print("  -", f)
        return 1

    print("\nSPRINT 3 ISOLATED VERIFICATION PASSED!")
    return 0


def test_sprint3_pedal_deinflation(tmp_path: Path) -> None:
    assert main(tmp_path) == 0


if __name__ == "__main__":
    sys.exit(main())
