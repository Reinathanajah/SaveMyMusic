"""
Sprint 4 Isolated Verification (`S4`: F01 Lead-In Alignment + F14 Exact Fermata & Tempo Realization).
ZERO mocks, ZERO `assert` statements — renders real MusicXML through `MuseScore4.exe` 4.7.8
and verifies real millisecond arrival times on MIDI + real concert audio lead-in detection!
"""
from __future__ import annotations

import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pretty_midi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import ExportConfig, loadPreset
from engine.export.MusicXMLWriter import (
    MUSESCORE_FERMATA_STRETCH,
    computeTokenEffectiveTempo,
    writeMusicxmlScore,
)
from engine.ingress.FFmpegLoader import alignAudioToLeadIn, decodeAudio, detectAudioLeadInSec
from engine.Schema import (
    CandidateNoteGraph,
    FormMarkerEvent,
    NoteEvent,
    QuantizedSlot,
    TempoChangeEvent,
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"SPRINT 4 VERIFICATION FAILED: {msg}")


def test_f01_lead_in_detection_real_and_synthetic() -> None:
    sr = 44100
    # 1. Synthetic immediate-start signal (t=0.000s) -> must return 0.0
    tArr = np.arange(sr * 2, dtype=np.float64) / float(sr)
    sigImm = (0.35 * np.sin(2.0 * np.pi * 440.0 * tArr)).astype(np.float32)
    liImm = detectAudioLeadInSec(sigImm, sr)
    _require(liImm <= 0.010, f"Immediate-start lead_in should be ~0.0s, got {liImm:.4f}s")

    # 2. Synthetic 0.500s silence + subtle 45 Hz rumble (-38 dBFS) + 330 Hz E4 onset at 0.500s
    sig500 = (0.012 * np.sin(2.0 * np.pi * 45.0 * tArr)).astype(np.float64)
    n0 = int(round(0.500 * sr))
    sig500[n0:] += 0.30 * np.sin(2.0 * np.pi * 329.63 * tArr[: len(tArr) - n0])
    li500 = detectAudioLeadInSec(sig500.astype(np.float32), sr)
    _require(abs(li500 - 0.500) <= 0.012, f"0.500s synthetic lead_in err > 12ms: got {li500:.4f}s")
    trimmed = alignAudioToLeadIn(sig500.astype(np.float32), sr, li500)
    _require(len(trimmed) < len(sig500) and abs((len(sig500) - len(trimmed)) / float(sr) - li500) <= 0.001,
             "align_audio_to_lead_in sample count mismatch")

    # 3. Real Kissin M4A (room rumble at 0.215s, true E4 attack at 0.730s)
    kissinPath = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind_kissin" / "live_recording.m4a"
    _require(kissinPath.exists(), f"Missing Kissin benchmark: {kissinPath}")
    yK, srK = decodeAudio(kissinPath, sampleRate=44100)
    liK = detectAudioLeadInSec(yK, srK)
    _require(0.68 <= liK <= 0.76, f"Kissin lead_in must reject 0.215s rumble and hit ~0.73s, got {liK:.4f}s")

    print(
        f"[PASS] Check 1 (F01 Lead-In): immediate={liImm:.4f}s, "
        f"synth_0.500s={li500:.4f}s (err={abs(li500-0.5)*1000:.1f}ms), "
        f"kissin_live={liK:.4f}s (vs E4 0.730s)"
    )


def test_f14_exact_musescore4_tempo_and_fermata_realization() -> None:
    preset = loadPreset("solo_piano")

    # 6-bar Piano Grand Staff exercising EVERY Sprint 4 edge case simultaneously:
    #   Bar 1 (0..96): Printed `Lento 42` at pos=0, true human Sphere beat tempos [58, 56, 54, 52]
    #   Bar 2 (96..192): Quarter + Quarter + Half note (beats 3-4 spanned!) at [50, 46, 40, 32]
    #   Bar 3 (192..288): Dotted-half + Eighth + EIGHTH FERMATA at [45, 44, 42, 30]
    #   Bar 4 (288..384): 4 Quarters with QUARTER FERMATA (RH+LH) at [48, 44, 36, 26.56]
    #   Bar 5 (384..480): Printed `Allegro 128` at pos=0, Half + HALF FERMATA at [125.81, 120.0, 48.0, 36.0]
    #   Bar 6 (480..576): Marker note at [124.0, 124.0, 124.0, 124.0]
    beatBpms = [
        58.0, 56.0, 54.0, 52.0,       # Bar 1
        50.0, 46.0, 40.0, 32.0,       # Bar 2
        45.0, 44.0, 42.0, 30.0,       # Bar 3 (8th fermata on beat 4.5)
        48.0, 44.0, 36.0, 26.56,      # Bar 4 (quarter fermata on beat 4)
        125.81, 120.0, 48.0, 36.0,    # Bar 5 (half fermata on beats 3-4)
        124.0, 124.0, 124.0, 124.0,   # Bar 6
    ]
    # Exact analytical cumulative start time (sec) of each bar!
    targetBarStarts = [0.0]
    for bI in range(0, len(beatBpms), 4):
        barDur = sum(60.0 / b for b in beatBpms[bI : bI + 4])
        targetBarStarts.append(targetBarStarts[-1] + barDur)

    slots: list[QuantizedSlot] = [
        # Bar 1: 4 quarters
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=0, endDiv=24, velocity=70),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=24, endDiv=48, velocity=70),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=48, endDiv=72, velocity=70),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=65, startDiv=72, endDiv=96, velocity=70),
        # Bar 2: quarter, quarter, HALF (beats 3-4!)
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=96, endDiv=120, velocity=72),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=120, endDiv=144, velocity=72),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=144, endDiv=192, velocity=72),
        # Bar 3: dotted half (0..72), eighth (72..84), eighth fermata (84..96)
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=67, startDiv=192, endDiv=264, velocity=74),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=65, startDiv=264, endDiv=276, velocity=74),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=276, endDiv=288, velocity=74),
        # Bar 4: 4 quarters on BOTH RH & LH, quarter fermata at beat 4 (pos=72..96)
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=288, endDiv=312, velocity=76),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=312, endDiv=336, velocity=76),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=336, endDiv=360, velocity=76),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=62, startDiv=360, endDiv=384, velocity=68),
        QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=36, startDiv=288, endDiv=312, velocity=72),
        QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=41, startDiv=312, endDiv=336, velocity=72),
        QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=36, startDiv=336, endDiv=360, velocity=72),
        QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=35, startDiv=360, endDiv=384, velocity=66),
        # Bar 5: Allegro 128 printed, half note (0..48) + HALF FERMATA (48..96)
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=101, startDiv=384, endDiv=432, velocity=96),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=93, startDiv=432, endDiv=480, velocity=90),
        QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=33, startDiv=384, endDiv=432, velocity=88),
        # Bar 6: Marker note C6
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=84, startDiv=480, endDiv=576, velocity=88),
    ]

    # Dummy notes list matching slots for schema validity
    notes = [
        NoteEvent(
            instrumentId=s.instrumentId,
            midiPitch=s.midiPitch,
            onsetSec=s.startDiv * 0.02,
            offsetSec=s.endDiv * 0.02,
            velocity=s.velocity,
        )
        for s in slots
    ]

    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=targetBarStarts[-1],
        tempoBpm=55.0,
        timeSigNum=4,
        timeSigDen=4,
        keyFifths=0,
        keyMode="minor",
        leadInSec=0.7300,
        notes=notes,
        quantizedSlots=slots,
        beatTemposBpm=beatBpms,
        tempoChanges=[
            TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=42.0, label="Lento"),
            TempoChangeEvent(measureNumber=5, timeSec=targetBarStarts[4], tempoBpm=128.0, label="Allegro"),
        ],
        formMarkers=[
            FormMarkerEvent(measureNumber=3, markerType="fermata", placement="right"),
            FormMarkerEvent(measureNumber=4, markerType="fermata", placement="right"),
            FormMarkerEvent(measureNumber=5, markerType="fermata", placement="right"),
            FormMarkerEvent(measureNumber=5, markerType="double_barline", placement="left"),
            FormMarkerEvent(measureNumber=6, markerType="final_barline", placement="right"),
        ],
    )

    with tempfile.TemporaryDirectory(prefix="smm_s4_verify_") as td:
        xmlPath = Path(td) / "s4_verify.musicxml"
        midPath = Path(td) / "s4_verify.mid"
        writeMusicxmlScore(
            graph=graph,
            preset=preset,
            outMusicxml=xmlPath,
            title="S4 Timing & Fermata Verification",
            exportCfg=ExportConfig(applyMusescoreMixerAdapter=False),
        )

        # Verify lead_in_sec persisted in MusicXML <miscellaneous> AND zero pos=0 tempo collisions
        root = ET.parse(xmlPath).getroot()
        mf = root.find("./identification/miscellaneous/miscellaneous-field[@name='savemymusic:lead-in-sec']")
        _require(mf is not None and mf.text == "0.7300", f"Missing lead-in-sec metadata in XML: {mf}")
        for m in root.find("part").findall("measure"):
            pos = 0
            dirT = 0
            bareT = 0
            for ch in m:
                if ch.tag == "sound" and "tempo" in ch.attrib and pos == 0:
                    bareT += 1
                elif ch.tag == "direction" and pos == 0 and ch.find("sound[@tempo]") is not None:
                    dirT += 1
                elif ch.tag == "backup":
                    pos -= int(ch.findtext("duration", "0"))
                elif ch.tag == "note" and ch.find("chord") is None:
                    pos += int(ch.findtext("duration", "0"))
            _require(not (dirT > 0 and bareT > 0),
                     f"Bar {m.attrib['number']} has colliding pos=0 <direction><sound> and bare <sound>!")

        # Real MuseScore 4.7.8 render to MIDI!
        runMusescoreBatch([(xmlPath, midPath)])
        pm = pretty_midi.PrettyMIDI(str(midPath))
        rhNotes = sorted(
            [n for inst in pm.instruments for n in inst.notes if n.pitch >= 60],
            key=lambda x: x.start,
        )
        # Map exact first note of each bar:
        # Bar 1: idx 0 (E4)
        # Bar 2: idx 4 (E4)
        # Bar 3: idx 7 (G4)
        # Bar 4: idx 10 (E4)
        # Bar 5: idx 14 (F7, pitch 101)
        # Bar 6: idx 16 (C6, pitch 84)
        barNoteIndices = [0, 4, 7, 10, 14, 16]
        _require(len(rhNotes) >= 17, f"Expected >=17 RH notes, got {len(rhNotes)}")
        maxErrMs = 0.0
        for barI, nI in enumerate(barNoteIndices):
            actualT = float(rhNotes[nI].start)
            targetT = float(targetBarStarts[barI])
            errMs = abs(actualT - targetT) * 1000.0
            maxErrMs = max(maxErrMs, errMs)
            print(
                f"  Bar {barI + 1}: pitch={pretty_midi.note_number_to_name(rhNotes[nI].pitch):3s} "
                f"target={targetT:7.3f}s  ms4_actual={actualT:7.3f}s  err={errMs:5.1f} ms"
            )
            _require(
                errMs <= 25.0,
                f"Bar {barI + 1} timing error {errMs:.1f} ms > 25 ms (target={targetT:.3f}s, actual={actualT:.3f}s)",
            )
        # Also verify printed Lento=42 did NOT override Bar 1 Beat 1 (must take 60/58 = 1.034s, NOT 1.429s!)
        b1Step = float(rhNotes[1].start - rhNotes[0].start)
        _require(abs(b1Step - 60.0 / 58.0) <= 0.015,
                 f"Bar 1 Beat 1 clobbered by printed Lento 42: step={b1Step:.3f}s vs {60.0/58.0:.3f}s")
        print(
            f"[PASS] Check 2 (F14 MS4.7.8 Exact Fermata & Tempo): 6/6 bars locked across printed Lento/Allegro, "
            f"half-note harmonic mean, and 8th/quarter/half fermatas (max_err={maxErrMs:.1f} ms <= 25 ms!)"
        )


def main() -> None:
    test_f01_lead_in_detection_real_and_synthetic()
    test_f14_exact_musescore4_tempo_and_fermata_realization()
    print("\nALL SPRINT 4 ISOLATED CHECKS PASSED!")


if __name__ == "__main__":
    main()
