from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from types import SimpleNamespace

from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.Config import SynthesisConfig, loadPreset
from engine.export.EngravingLayoutPass import (
    _planSingleStaffBarClefs,
    _rawLhClefTarget,
    patchMsczLayoutStyle,
    planMidMeasureClefs,
)
from engine.export.ExportDirectionMaps import _buildOctaveShiftMap
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.Schema import CandidateNoteGraph, NoteEvent, OctaveShiftEvent, QuantizedSlot, TempoChangeEvent
from engine.spectral.HandAnatomyCosts import _fastStreamChordPenalty, _rightHandCost, _streamContinuityCost
from engine.structure.FormAnalyzer import analyzeMusicalForm, detectOctaveShifts
from engine.synthesis.ArticulationFSM import applyArticulationFsm


def test_p4d17_harmonic_viterbi_speller_dna_prior_and_beamed_tuplet_zero_brackets(tmp_path: Path) -> None:
    """[P4D-17] D#7->G#m spells F##4 with alphaBar>=0.15 & G with OOD alphaBar=0; D#-C##-D#; 0 .mscx brackets on beamed tuplets."""
    from engine.export.HarmonicPitchSpeller import spellPitchSequenceViterbi

    dnaRom = SimpleNamespace(alphaBar=0.45, styleAffinities={"romantic": 0.85, "classical": 0.15})
    dnaOod = SimpleNamespace(alphaBar=0.0, styleAffinities={"unknown": 1.0})

    slicesD7 = [[73, 70, 67, 63], [75, 71, 68]]
    spRom = spellPitchSequenceViterbi(slicesD7, keyFifths=4, keyMode="major", softDnaSummary=dnaRom)
    spOod = spellPitchSequenceViterbi(slicesD7, keyFifths=4, keyMode="major", softDnaSummary=dnaOod)
    assert ("F", 2, 4) in spRom[0], f"D#7->G#m Romantic failed to spell F##4: {spRom}"
    assert ("G", 0, 4) in spOod[0], f"OOD Jazz alphaBar=0 leaked double accidental instead of G4: {spOod}"

    slicesNeigh = [[63, 54], [62, 53], [63, 54]]
    spNeigh = spellPitchSequenceViterbi(slicesNeigh, keyFifths=2, keyMode="major", softDnaSummary=dnaRom)
    assert spNeigh[1][0] == ("C", 2, 4), f"D#-C##-D# chromatic neighbor failed to spell C##4: {spNeigh}"
    assert spNeigh[1][1] == ("E", 1, 3), f"F#-E#-F# chromatic neighbor failed to spell E#3: {spNeigh}"

    slotsSolo = [
        QuantizedSlot(instrumentId="piano_rh", midiPitch=74 + (k % 3), startDiv=k * 4, endDiv=(k + 1) * 4, gridName="1/24", voice=1)
        for k in range(6)
    ]
    gSolo = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, quantizedSlots=slotsSolo)
    xmlSolo = writeMusicxmlScore(gSolo, loadPreset("solo_piano"), tmp_path / "solo_tup.musicxml")
    rootSolo = ET.parse(xmlSolo).getroot()
    tupSolo = next(t for t in rootSolo.findall(".//notations/tuplet") if t.attrib.get("type") == "start")
    assert tupSolo.attrib.get("placement") != "above", f"Solo stems-down sextuplet forced placement='above': {ET.tostring(tupSolo, 'unicode')}"

    slotsBoth = list(slotsSolo) + [
        QuantizedSlot(instrumentId="piano_lh", midiPitch=48 + (k % 3), startDiv=k * 4, endDiv=(k + 1) * 4, gridName="1/24", voice=1)
        for k in range(6)
    ]
    gBoth = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, quantizedSlots=slotsBoth)
    xmlBoth = writeMusicxmlScore(gBoth, loadPreset("solo_piano"), tmp_path / "both_tup.musicxml")
    mscz = tmp_path / "both_tup.mscz"
    with zipfile.ZipFile(mscz, "w") as zout:
        zout.writestr("score_style.mss", "<museScore><Style></Style></museScore>")
        zout.writestr("score.mscx", "<museScore><Score><Staff><Measure><Tuplet/></Measure></Staff><Staff><Measure><Tuplet/></Measure></Staff></Score></museScore>")
    assert patchMsczLayoutStyle(mscz, xmlPath=xmlBoth) is True
    with zipfile.ZipFile(mscz, "r") as zin:
        mscx = ET.fromstring(zin.read("score.mscx"))
    assert all(t.findtext("bracketType") == "2" for t in mscx.findall(".//Tuplet")), (
        f"Beamed tuplet in .mscx missing bracketType=2 (NONE): {ET.tostring(mscx, 'unicode')}"
    )


def test_p4d18_1beat_extreme_8va_relative_fermata_and_clef_lookahead() -> None:
    """[P4D-18] 1-beat extreme 8va at C7; relative fermata at 50 & 160 BPM; Beat-4 clef lookahead, delayed return, LH minP>=58."""
    piano = loadPreset("solo_piano")
    bts = [k * 0.5 for k in range(20)]
    notes1b = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.45),
        NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=0.5, offsetSec=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=88, onsetSec=1.00, offsetSec=1.14),
        NoteEvent(instrumentId="piano_rh", midiPitch=96, onsetSec=1.16, offsetSec=1.30),
        NoteEvent(instrumentId="piano_rh", midiPitch=92, onsetSec=1.32, offsetSec=1.46),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.50, offsetSec=1.95),
    ]
    g1b = CandidateNoteGraph(presetName="solo_piano", durationSec=10.0, tempoBpm=120.0, beatTimesSec=bts, notes=notes1b)
    sh1b = detectOctaveShifts(g1b, piano)
    assert len(sh1b) == 1 and sh1b[0].shiftType == "8va", f"1-beat C7 extreme 8va missed in FormAnalyzer: {sh1b}"

    buckets = {
        ("piano_rh", 1, 0): [(0, 24, 60), (24, 48, 62), (48, 56, 88), (56, 64, 96), (64, 72, 92), (72, 96, 60)],
    }
    gMap = g1b.model_copy(update={"octaveShifts": [OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=1.0, endSec=1.5)]})
    octMap = _buildOctaveShiftMap(gMap, {"piano_rh"}, measureDivs=96, totalMeasures=5, divisions=24, buckets=buckets)
    assert "down" in octMap.get(("piano_rh", 0), {}).get(48, []), f"1-beat C7 extreme 8va dropped by OctaveShiftPlanner: {octMap}"

    for bpm in (50.0, 160.0):
        spb = 60.0 / bpm
        btsF = [k * spb for k in range(8)] + [7 * spb + 1.9 * spb + k * spb for k in range(9)]
        gF = CandidateNoteGraph(
            presetName="solo_piano", durationSec=btsF[-1] + 0.5, tempoBpm=bpm, beatTimesSec=btsF,
            tempoChanges=[
                TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=bpm, label="Tema"),
                TempoChangeEvent(measureNumber=3, timeSec=btsF[8], tempoBpm=bpm * 1.5, label="Allegro"),
            ],
            notes=[NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=btsF[k], offsetSec=btsF[k] + 0.4 * spb) for k in range(12)],
        )
        markers, _ = analyzeMusicalForm(gF, piano)
        assert any(m.markerType == "fermata" and m.measureNumber == 2 for m in markers), (
            f"Relative fermata missed at {bpm} BPM: {markers}"
        )

    assert _rawLhClefTarget(("F", "4"), [58, 67, 72]) == ("G", "2")
    b4Evts = [(0, 24, 72), (24, 48, 74), (48, 72, 68), (72, 84, 54), (84, 96, 48)]
    midB4 = planMidMeasureClefs(b4Evts, startClef=("G", "2"), measureDivs=96, divisions=24, nextBarClef=("F", "4"))
    assert midB4 == {72: ("F", "4")}, f"Cross-bar Beat-4 clef lookahead failed: {midB4}"

    barClefs = _planSingleStaffBarClefs(
        [
            [(0, 24, 52), (24, 48, 50), (48, 72, 48), (72, 96, 45)],
            [(0, 24, 45), (24, 48, 60), (48, 72, 69), (72, 96, 72)],
        ],
        initClef=("F", "4"),
        isRh=True,
    )
    assert barClefs[1] == ("F", "4"), f"Delayed Beat-2 return failed to hold bass clef on Bar 2 Beat 1 A2: {barClefs}"


def test_p4d19_two_hand_middle_register_parity_bass_floor_and_voice_allocator() -> None:
    """[P4D-19] Two-hand streaming parity at C4..G4; RH p<=48 floor; no empty-RH bypass; Bar-3 single-voice & relaxed LH pedal."""
    cSplit = _streamContinuityCost([52], [58], 51.0, 59.0, (True, True, False, False))
    cSteal = _streamContinuityCost([], [52, 58], 51.0, 59.0, (True, True, False, False))
    assert cSplit < 0.0 and cSteal > 0.0, f"Middle-register two-hand parity failed: split={cSplit}, steal={cSteal}"

    cRhLowStream = _rightHandCost([44], True, 54.0, 0.10, True, False, False)
    cRhLowPar = _rightHandCost([44], True, 54.0, 0.10, True, True, False)
    assert cRhLowStream > cRhLowPar + 1.5, f"RH p<=48 bass floor not enforced vs parallel octave: {cRhLowStream} vs {cRhLowPar}"

    penEmptyRh = _fastStreamChordPenalty([60, 70], [], lhStreaming=True, lhDominantFast=True)
    assert penEmptyRh > 4.0, f"_fastStreamChordPenalty bypassed when rhPitches empty: {penEmptyRh}"

    bar3Rh = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.00, offsetSec=0.45, velocity=78),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.00, offsetSec=1.05, velocity=74),
        NoteEvent(instrumentId="piano_rh", midiPitch=55, onsetSec=0.00, offsetSec=1.05, velocity=72),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.95, offsetSec=1.40, velocity=78),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.95, offsetSec=1.45, velocity=74),
        NoteEvent(instrumentId="piano_rh", midiPitch=55, onsetSec=0.95, offsetSec=1.45, velocity=72),
    ]
    outBar3 = assignDuplicateTailVoices(bar3Rh, tempoBpm=60.0)
    assert all(n.voice == 1 for n in outBar3), f"Bar-3 restrike RH chord spawned false Voice 2: {[(n.midiPitch, n.onsetSec, n.voice) for n in outBar3]}"

    lhPoly = [
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.00, offsetSec=0.92, velocity=86),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=0.25, offsetSec=0.45, velocity=76),
        NoteEvent(instrumentId="piano_lh", midiPitch=55, onsetSec=0.50, offsetSec=0.70, velocity=76),
    ]
    outLh = assignDuplicateTailVoices(lhPoly, tempoBpm=120.0)
    assert {n.midiPitch: n.voice for n in outLh} == {45: 2, 52: 1, 55: 1}, f"Relaxed LH pedal (gap>=5st, dur>=0.875s) failed: {outLh}"


def test_p4d20_articulation_local_spb_zscore_accents_and_no_isolated_legato_islands() -> None:
    """[P4D-20] ArticulationFSM uses beatTimesSec localSpb, detects quiet-passage z-score accent, & kills 1-note legato islands."""
    bts = [0.0, 1.0, 2.0, 3.0, 4.0, 4.35, 4.70, 5.05, 5.40, 5.75]
    quietPhrase = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64 + (i % 4), onsetSec=i * 0.50, offsetSec=i * 0.50 + 0.30, velocity=(82 if i == 5 else 54))
        for i in range(10)
    ]
    outQ = applyArticulationFsm(quietPhrase, tempoBpm=120.0, synthCfg=SynthesisConfig(accentVelocityMin=95))
    assert outQ[5].articulation == "accent", f"Local z-score accent in quiet p/mp passage missed: {[n.articulation for n in outQ]}"

    fastRun = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=72 + (i % 6),
            onsetSec=round(i * 0.16, 4),
            offsetSec=round(i * 0.16 + (0.155 if i == 4 else 0.10), 4),
            velocity=80,
        )
        for i in range(9)
    ]
    outRun = applyArticulationFsm(fastRun, tempoBpm=120.0, synthCfg=SynthesisConfig(), beatTimesSec=[k * 0.5 for k in range(6)])
    assert outRun[4].articulation != "legato", f"Isolated 1-note legato island survived in fast run: {[n.articulation for n in outRun]}"
