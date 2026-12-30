from __future__ import annotations

import xml.etree.ElementTree as ET

from engine.export.DurationDecomposer import _decomposeWithMidpoint
from engine.export.EngravingLayoutPass import _requiredKeyRunBars
from engine.export.HarmonicPitchSpeller import resolveDoubleAccidentalPrior
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure
from engine.export.OctaveShiftPlanner import closeOpenSpannersForCadenza
from engine.export.OrnamentXMLBuilder import _fullBarNoteSegments, _fullBarNoteType, emitCadenzaMeasureVoice
from engine.export.ScoreMapBuilder import _isHiddenTempoContradiction
from engine.Schema import CandidateNoteGraph, NoteEvent, OrnamentEvent, SoftDnaSummary


def test_w4d2_04_zero_orphan_slurs_on_tied_barline_legato() -> None:
    """[PROD-21] Tied legato chord across barline must NEVER leave orphan <slur type='stop'/>."""
    slurState = [False]
    partEl = ET.Element("part", id="P1")
    m1 = ET.SubElement(partEl, "measure", number="1")
    m2 = ET.SubElement(partEl, "measure", number="2")
    _emitVoiceMeasure(
        m1, [(0, 48, 60, False, True, "mf", "legato", 80, False)],
        measureDivs=48, voice=1, timeSigNum=2, timeSigDen=4, divisions=24, slurState=slurState,
    )
    assert slurState[0] is False
    _emitVoiceMeasure(
        m2,
        [
            (0, 24, 60, True, False, "mf", "legato", 80, False),
            (24, 48, 62, False, False, "mf", "none", 80, False),
        ],
        measureDivs=48, voice=1, timeSigNum=2, timeSigDen=4, divisions=24, slurState=slurState,
    )
    slurs = [(s.attrib["number"], s.attrib["type"]) for s in partEl.findall(".//notations/slur")]
    openCnt = 0
    for _, st in slurs:
        if st == "start":
            openCnt += 1
        else:
            openCnt -= 1
            assert openCnt >= 0, f"Orphan slur stop detected: {slurs}"
    assert openCnt == 0


def test_w4d2_04_zero_illegal_dur2_and_34_24_splits() -> None:
    """[PROD-22] dur=4 + dur=2 in a 6-div cell must emit legal 3:2 of 32nd time-modification (0 illegal dur=2)."""
    mEl = ET.Element("measure", number="11")
    evts = [
        (0, 6, 60, False, False, "mf", "none", 80, False),
        (6, 12, 62, False, False, "mf", "none", 80, False),
        (12, 16, 64, False, False, "mf", "none", 80, False),
        (18, 24, 65, False, False, "mf", "none", 80, False),
    ]
    _emitVoiceMeasure(mEl, evts, measureDivs=24, voice=1, timeSigNum=1, timeSigDen=4, divisions=24)
    for nEl in mEl.findall("note"):
        d = int(nEl.findtext("duration") or "0")
        if d in (1, 2, 4, 8, 16):
            tm = nEl.find("time-modification")
            assert tm is not None, f"Illegal non-tuplet duration={d} emitted: {ET.tostring(nEl, encoding='unicode')}"
            assert tm.findtext("actual-notes") == "3" and tm.findtext("normal-notes") == "2"
    assert [c[0] for c in _decomposeWithMidpoint(12, 24, 48, 2, 4, isRest=False)] == [12, 12]
    assert [c[0] for c in _decomposeWithMidpoint(12, 48, 72, 3, 4, isRest=False)] == [12, 24, 12]


def test_w4d2_04_companion_8vb_no_orphan_and_empty_rest_tempo_zero(tmp_path) -> None:
    """[PROD-73 / PROD-76] Single-staff RH cadenza must not close LH 8vb prematurely; empty rest bars emit 0 hidden tempos."""
    openOct = {1: ("down", 1), 2: ("up", 2)}
    mEl = ET.Element("measure", number="2")
    closeOpenSpannersForCadenza(mEl, openOct, cadenzaStaves={1})
    assert 1 not in openOct and 2 in openOct

    emptyEl = ET.Element("measure", number="20")
    lastT: list[float | None] = [96.0]
    _emitVoiceMeasure(
        emptyEl, [], measureDivs=48, voice=1, timeSigNum=2, timeSigDen=4, divisions=24,
        hiddenBeatTempos={0: 90.6, 24: 91.2}, lastSoundTempo=lastT,
    )
    assert emptyEl.findall(".//sound") == [], "Silent empty measure must not emit hidden <sound tempo>"


def test_w4d2_04_cadenza_rubato_and_non44_companion_segments() -> None:
    """[PROD-75] Cadenza emits beat 2..bpb rubato tempos & exact tied full-bar companion notes for 3/8, 5/4, 7/8."""
    assert _fullBarNoteType(1.5) == ("quarter", True)
    assert [(t, d) for t, d, _ in _fullBarNoteSegments(5.0)] == [("whole", False), ("quarter", False)]
    assert [(t, d) for t, d, _ in _fullBarNoteSegments(3.5)] == [("half", False), ("quarter", True)]
    assert [(t, d) for t, d, _ in _fullBarNoteSegments(3.0)] == [("half", True)]
    assert [(t, d) for t, d, _ in _fullBarNoteSegments(4.0)] == [("whole", False)]

    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + k, onsetSec=0.1 * k, offsetSec=0.1 * k + 0.08, velocity=80, ornamentId="cad1")
        for k in range(12)
    ]
    orn = OrnamentEvent(
        ornamentId="cad1", ornamentType="cadenza_fioritura", instrumentId="piano_rh", voice=1,
        startSec=0.0, endSec=2.0, anchorOnsetSec=0.0, memberNoteIndices=tuple(range(12)),
        memberPitches=tuple(60 + k for k in range(12)), direction="up", realizedNoteCount=12, barNumber=1,
    )
    graph = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=2.0, notes=notes, ornaments=[orn])
    mEl = ET.Element("measure", number="1")
    emitCadenzaMeasureVoice(
        mEl, orn, graph, measureDivs=96, voice=1, staffNum=1, keyFifths=0, keyMode="major",
        hiddenBeatTempos={0: 120.0, 24: 108.0, 48: 96.0, 72: 112.0}, lastSoundTempo=[None], divScale=1,
    )
    tempos = [float(s.attrib["tempo"]) for s in mEl.findall("sound") if "tempo" in s.attrib]
    assert len(tempos) >= 3 and 96.0 in tempos and 108.0 in tempos


def test_w4d2_04_absolute_key_run_dna_spelling_and_rit_preservation() -> None:
    """[PROD-33 / PROD-35 / LIVE-26] Key run <= 16 bars, live DNA style spelling bonus & margin, rit. before a tempo."""
    assert _requiredKeyRunBars(1, 0, 0, 50, 172, 9, 0.55) <= 16
    assert _requiredKeyRunBars(1, 0, 0, 50, 500, 9, 0.85) <= 16

    chopinDna = SoftDnaSummary(dominantStyle="chopin", alphaBar=0.80, chromaticTolerance=0.55, styleAffinities={"chopin": 0.90, "bach": 0.10})
    ambigDna = SoftDnaSummary(dominantStyle="chopin", alphaBar=0.80, chromaticTolerance=0.55, styleAffinities={"chopin": 0.52, "extended_modern": 0.48})
    mozartDna = SoftDnaSummary(dominantStyle="mozart", alphaBar=0.80, chromaticTolerance=0.35, styleAffinities={"mozart": 0.95})
    okC, bonusC = resolveDoubleAccidentalPrior(chopinDna)
    okA, bonusA = resolveDoubleAccidentalPrior(ambigDna)
    okM, bonusM = resolveDoubleAccidentalPrior(mozartDna)
    assert okC and bonusC > 0.10 and bonusC <= 0.2125
    assert okM and bonusM > 0.10
    assert okA and bonusA < 0.02

    # Legitimate rit. slowing inside bar 5 (90 -> 78 -> 70) followed by a tempo bar 6 (90) must NOT be treated as contradiction
    hTempos = {5: {0: 90.0, 24: 78.0, 48: 70.0}, 6: {0: 90.0, 24: 90.0, 48: 90.0}}
    assert _isHiddenTempoContradiction("rit.", 5, hTempos) is False
    # Speeding inside bar 5 (70 -> 85 -> 95) labeled rit. IS a genuine contradiction
    hBad = {5: {0: 70.0, 24: 85.0, 48: 95.0}, 6: {0: 96.0, 24: 96.0, 48: 96.0}}
    assert _isHiddenTempoContradiction("rit.", 5, hBad) is True
