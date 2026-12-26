from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from engine.export.NoteXMLBuilder import (
    ADVISORY_RED_HEX,
    _appendBarlineElements,
    _appendFormDirection,
    _appendNoteElement,
    _appendOctaveShiftDirection,
    _appendTempoChangeDirection,
    _appendTempoWordDirection,
    _appendWedgeDirection,
)
from engine.Schema import FormMarkerEvent


def test_fx165_1_appoggiatura_tuplet_balance_fermata_rest_and_no_empty_tags() -> None:
    """FX165.1: appoggiatura emits <grace/> (never inverted-mordent), balanced <tuplet>, fermata rest, no empty tags."""
    # (a) appoggiatura MUST emit <grace/> (NO <duration> on grace note, NO <inverted-mordent/>!)
    mGrace = ET.Element("measure", number="1")
    _appendNoteElement(mGrace, midiPitch=62, divs=6, nType="eighth", dots=0, voice=1, articulation="appoggiatura")
    assert mGrace.find(".//inverted-mordent") is None, "appoggiatura must NEVER emit <inverted-mordent/>!"
    notes = mGrace.findall("note")
    assert len(notes) == 1 and notes[0].find("grace") is not None, f"Expected <grace/> note, got {ET.tostring(mGrace, 'unicode')}"
    assert notes[0].find("duration") is None, "XSD MusicXML 4.0 forbids <duration> inside a <grace/> <note>"
    assert mGrace.find("forward") is None, "Grace note must NOT emit broken <forward> metric hole"

    # (b) Orphan <time-modification> (isTriplet=True, tupletMark=None with no open tuplet) MUST NOT be emitted;
    #     orphan <tuplet> (isTriplet=False, tupletMark='start') MUST NOT be emitted;
    #     real 3-note triplet (start, None, stop) MUST keep balanced <time-modification> + <tuplet>
    mOrphan = ET.Element("measure", number="1")
    _appendNoteElement(mOrphan, midiPitch=60, divs=8, nType="eighth", dots=0, voice=1, isTriplet=True, tupletMark=None)
    assert mOrphan.find(".//time-modification") is None, "Orphan <time-modification> without open <tuplet> leaked"

    mOrphanTup = ET.Element("measure", number="1")
    _appendNoteElement(mOrphanTup, midiPitch=60, divs=12, nType="eighth", dots=0, voice=1, isTriplet=False, tupletMark="start")
    assert mOrphanTup.find(".//tuplet") is None, "Orphan <tuplet> without isTriplet/<time-modification> leaked"

    mTriplet = ET.Element("measure", number="1")
    _appendNoteElement(mTriplet, 60, 8, "eighth", 0, 1, isTriplet=True, tripletNormalType="eighth", tupletMark="start")
    _appendNoteElement(mTriplet, 62, 8, "eighth", 0, 1, isTriplet=True, tripletNormalType="eighth", tupletMark=None)
    _appendNoteElement(mTriplet, 64, 8, "eighth", 0, 1, isTriplet=True, tripletNormalType="eighth", tupletMark="stop")
    assert len(mTriplet.findall(".//time-modification")) == 3
    tups = [t.attrib.get("type") for t in mTriplet.findall(".//tuplet")]
    assert tups == ["start", "stop"], f"Unbalanced tuplet marks: {tups}"

    # (c) Fermata on rest (including Grand Pause measureRest=True) MUST emit <fermata/>
    mRestFerm = ET.Element("measure", number="1")
    _appendNoteElement(mRestFerm, None, 96, "whole", 0, 1, fermata=True, measureRest=True)
    assert mRestFerm.find(".//notations/fermata") is not None, "Fermata on measure rest was dropped!"

    # (d) NO empty <notations/> on rest with tie flags, NO empty <direction-type/> on non-direction FormMarkerEvent
    mEmptyNot = ET.Element("measure", number="1")
    _appendNoteElement(mEmptyNot, None, 24, "quarter", 0, 1, tieStart=True, tieStop=True)
    for notEl in mEmptyNot.findall(".//notations"):
        assert len(list(notEl)) > 0, "Illegal empty <notations/> emitted on rest!"

    mEmptyDir = ET.Element("measure", number="1")
    _appendFormDirection(mEmptyDir, FormMarkerEvent(markerType="double_barline", measureNumber=1))
    assert mEmptyDir.find(".//direction-type") is None, "Illegal empty <direction-type/> emitted for barline marker!"

    # (e) Articulations on untied chord notes (chord=True) & <wedge number="1">
    mChord = ET.Element("measure", number="1")
    _appendNoteElement(mChord, 64, 24, "quarter", 0, 1, chord=True, articulation="staccato")
    assert mChord.find(".//notations/articulations/staccato") is not None, "Chord note articulation was dropped!"

    mWedge = ET.Element("measure", number="1")
    _appendWedgeDirection(mWedge, "crescendo", staffNum=1)
    wEl = mWedge.find(".//wedge")
    assert wEl is not None and wEl.attrib.get("number") == "1", f"Missing wedge number='1': {ET.tostring(mWedge, 'unicode')}"


def test_fx165_2_xsd_barlines_8vb_placement_beat_unit_and_nan_guards() -> None:
    """FX165.2: XSD barline canonical side & maxOccurs=1, 8vb placement='below' + unique number, meter beat-unit, NaN guard."""
    # (a) Default placement='left' on final_barline/double_barline/repeat_end MUST emit on right, NEVER left
    mBar = ET.Element("measure", number="4")
    markers = [
        FormMarkerEvent(markerType="final_barline", measureNumber=4),
        FormMarkerEvent(markerType="repeat_end", measureNumber=4),
        FormMarkerEvent(markerType="ending_1", measureNumber=4, placement="right"),
        FormMarkerEvent(markerType="ending_2", measureNumber=4, placement="right"),
    ]
    _appendBarlineElements(mBar, markers, location="left")
    assert mBar.find("barline[@location='left']") is None, "final_barline/repeat_end leaked to left barline!"

    _appendBarlineElements(mBar, markers, location="right")
    bl = mBar.find("barline[@location='right']")
    assert bl is not None
    tags = [ch.tag for ch in list(bl)]
    assert tags.count("bar-style") <= 1
    assert tags.count("ending") <= 1, f"XSD violation (>1 <ending> in <barline>): {tags}"
    assert tags.count("repeat") <= 1, f"XSD violation (>1 <repeat> in <barline>): {tags}"
    # XSD order: bar-style before ending before repeat
    order = {"bar-style": 0, "ending": 1, "repeat": 2}
    assert [order[t] for t in tags] == sorted(order[t] for t in tags), f"Invalid XSD <barline> child order: {tags}"

    # (b) 8vb ('up' + matching 'stop') MUST use placement='below' and consistent number='1' per staff
    mOct = ET.Element("measure", number="1")
    _appendOctaveShiftDirection(mOct, "down", staffNum=1)
    _appendOctaveShiftDirection(mOct, "up", staffNum=2)
    _appendOctaveShiftDirection(mOct, "stop", staffNum=2)
    dirs = mOct.findall("direction")
    assert len(dirs) == 3
    num8va = dirs[0].find(".//octave-shift").attrib["number"]
    num8vbStart = dirs[1].find(".//octave-shift").attrib["number"]
    num8vbStop = dirs[2].find(".//octave-shift").attrib["number"]
    assert num8va == "1" and num8vbStart == "1", f"Expected consistent number='1', got 8va={num8va}, 8vb={num8vbStart}"
    assert num8vbStart == num8vbStop, f"8vb stop number {num8vbStop} != start number {num8vbStart}"
    assert dirs[1].attrib["placement"] == "below"
    assert dirs[2].attrib["placement"] == "below", f"8vb stop wrongly forced above: {ET.tostring(dirs[2], 'unicode')}"

    # (c) Meter-aware <beat-unit> for 6/8 (dotted quarter) & 2/2 (half) + fail-loud on NaN/Inf
    m68 = ET.Element("measure", number="1")
    _appendTempoChangeDirection(m68, 84.0, label="Allegretto", timeSigNum=6, timeSigDen=8)
    met68 = m68.find(".//metronome")
    assert met68 is not None and met68.findtext("beat-unit") == "quarter" and met68.find("beat-unit-dot") is not None

    m22 = ET.Element("measure", number="1")
    _appendTempoChangeDirection(m22, 96.0, timeSigNum=2, timeSigDen=2)
    met22 = m22.find(".//metronome")
    assert met22 is not None and met22.findtext("beat-unit") == "half"

    for badBpm in (float("nan"), float("inf"), 0.0, -60.0):
        with pytest.raises(ValueError):
            _appendTempoChangeDirection(ET.Element("measure"), badBpm)
        with pytest.raises(ValueError):
            _appendTempoChangeDirection(ET.Element("measure"), 120.0, playbackTempoBpm=badBpm)


def test_fx165_3_local_key_accidental_red_hex_dynamics_and_xml_sanitizing() -> None:
    """FX165.3: Emit <accidental> on barLocalKeys shift, preserve red-note dynamics, and strip XML 1.0 control chars."""
    # (a) Local key shift (score C major scoreKeyFifths=0, bar local D major keyFifths=2) on F#4 (midi 66) -> <accidental>sharp
    mAcc = ET.Element("measure", number="5")
    _appendNoteElement(mAcc, 66, 24, "quarter", 0, 1, keyFifths=2, keyMode="major", scoreKeyFifths=0)
    assert mAcc.findtext(".//accidental") == "sharp", f"Missing <accidental>sharp: {ET.tostring(mAcc, 'unicode')}"

    # Local key shift back to C major (keyFifths=0) from score D major (scoreKeyFifths=2) on F4 (midi 65) -> <accidental>natural
    mNat = ET.Element("measure", number="6")
    _appendNoteElement(mNat, 65, 24, "quarter", 0, 1, keyFifths=0, keyMode="major", scoreKeyFifths=2)
    assert mNat.findtext(".//accidental") == "natural", f"Missing <accidental>natural: {ET.tostring(mNat, 'unicode')}"

    # (b) Advisory red note preserves BOTH color=ADVISORY_RED_HEX AND playbackDynamicsPct (no if/elif erasure!)
    mRed = ET.Element("measure", number="1")
    _appendNoteElement(mRed, 60, 24, "quarter", 0, 1, playbackDynamicsPct=88.5, isAdvisoryRedNote=True)
    nRed = mRed.find("note")
    assert nRed is not None
    assert nRed.attrib.get("color") == ADVISORY_RED_HEX == "#CC0000"
    assert nRed.attrib.get("dynamics") == "88.5", f"Red note dropped playbackDynamicsPct: {nRed.attrib}"

    # Invalid playbackDynamicsPct (NaN / <=0) must fail loud
    with pytest.raises(ValueError):
        _appendNoteElement(ET.Element("measure"), 60, 24, "quarter", 0, 1, playbackDynamicsPct=float("nan"))

    # (c) Strip illegal XML 1.0 control characters (\x00, \x07, \x0b, \x1f) from text fields
    mCtrl = ET.Element("measure", number="1")
    _appendTempoWordDirection(mCtrl, "dolce\x00\x07\x0b\x1f")
    wText = mCtrl.findtext(".//words")
    assert wText == "dolce", f"Illegal XML 1.0 control chars leaked: {wText!r}"


def test_rf2b4_38_39_40_41_multibar_8vb_grace_chord_accidentals_tempo_and_orphan_stop() -> None:
    """[RF2B4-38..41] Multi-bar 8vb stop parity, grace+tie/chord XSD safety, active accidentals & meter BPM, orphan tuplet stop."""
    from engine.export.ExportDirectionMaps import _buildOctaveShiftMap
    from engine.Schema import CandidateNoteGraph, OctaveShiftEvent

    # RF2B4-38: Multi-bar 8vb (Bar 1 -> Bar 2) via ExportDirectionMaps -> NoteXMLBuilder
    g8vb = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=4.0,
        octaveShifts=[OctaveShiftEvent(instrumentId="piano_lh", shiftType="8vb", startSec=0.0, endSec=3.0)],
    )
    octMap = _buildOctaveShiftMap(g8vb, {"piano_lh"}, measureDivs=96, totalMeasures=2, divisions=24, buckets=None)
    m1 = ET.Element("measure", number="1")
    m2 = ET.Element("measure", number="2")
    openOctByStaff: dict[int | None, tuple[str, int]] = {}
    for d in sorted(octMap.get(("piano_lh", 0), {})):
        for act in octMap[("piano_lh", 0)][d]:
            _appendOctaveShiftDirection(m1, act, staffNum=2, openOctaveByStaff=openOctByStaff)
    for d in sorted(octMap.get(("piano_lh", 1), {})):
        for act in octMap[("piano_lh", 1)][d]:
            _appendOctaveShiftDirection(m2, act, staffNum=2, openOctaveByStaff=openOctByStaff)
    d1 = m1.find("direction")
    d2 = m2.find("direction")
    assert d1 is not None and d2 is not None
    os1 = d1.find(".//octave-shift")
    os2 = d2.find(".//octave-shift")
    assert os1 is not None and os2 is not None
    assert os1.attrib["type"] == "up" and os2.attrib["type"] == "stop"
    assert os1.attrib["number"] == os2.attrib["number"] == "1"
    assert d1.attrib["placement"] == "below" and d2.attrib["placement"] == "below"

    # Also verify without openOctaveByStaff (unmodified caller like MeasureXMLEmitter): stop number STILL matches start!
    m1Plain, m2Plain = ET.Element("measure", number="1"), ET.Element("measure", number="2")
    _appendOctaveShiftDirection(m1Plain, "up", staffNum=2)
    _appendOctaveShiftDirection(m2Plain, "stop", staffNum=2)
    assert m1Plain.find(".//octave-shift").attrib["number"] == m2Plain.find(".//octave-shift").attrib["number"] == "1"

    # RF2B4-39 (a): tieStart=True with articulation='appoggiatura' must NOT become <grace/> (must preserve <tie type='start'/>)
    mTieGrace = ET.Element("measure", number="1")
    _appendNoteElement(mTieGrace, 62, 6, "eighth", 0, 1, tieStart=True, articulation="appoggiatura")
    assert mTieGrace.find(".//grace") is None, "tieStart=True note wrongly converted to <grace/>!"
    assert mTieGrace.find(".//tie[@type='start']") is not None, "tieStart=True dropped on appoggiatura!"
    assert mTieGrace.find(".//duration").text == "6"

    # RF2B4-39 (b): appoggiatura lead followed by <chord/> MUST NOT leave <forward> before <chord/>
    mChordGrace = ET.Element("measure", number="1")
    _appendNoteElement(mChordGrace, 62, 6, "eighth", 0, 1, articulation="appoggiatura")
    _appendNoteElement(mChordGrace, 65, 6, "eighth", 0, 1, chord=True)
    children = list(mChordGrace)
    assert [c.tag for c in children] == ["note", "note"], (
        f"<forward> leaked before <chord/> breaking XSD: {[c.tag for c in children]}"
    )
    assert children[0].find("grace") is None and children[0].findtext("duration") == "6"
    assert children[1].find("chord") is not None and children[1].findtext("duration") == "6"

    # RF2B4-40 (a): Active accidental tracking per (step, octave) in measure: F#4 -> F#4 (no dup) -> F4 (natural!)
    mAccTrack = ET.Element("measure", number="1")
    _appendNoteElement(mAccTrack, 66, 24, "quarter", 0, 1, keyFifths=0, keyMode="major", scoreKeyFifths=0, staffNum=1)
    _appendNoteElement(mAccTrack, 66, 24, "quarter", 0, 1, keyFifths=0, keyMode="major", scoreKeyFifths=0, staffNum=1)
    _appendNoteElement(mAccTrack, 65, 24, "quarter", 0, 1, keyFifths=0, keyMode="major", scoreKeyFifths=0, staffNum=1)
    _appendNoteElement(mAccTrack, 65, 24, "quarter", 0, 1, keyFifths=0, keyMode="major", scoreKeyFifths=0, staffNum=1)
    accs = [n.findtext("accidental") for n in mAccTrack.findall("note")]
    assert accs == ["sharp", None, "natural", None], f"Measure accidental state broken for F#4->F#4->F4->F4: {accs}"

    # RF2B4-40 (b): Meter-scaled per-minute while <sound tempo> stays quarter-BPM
    m68 = ET.Element("measure", number="1")
    _appendTempoChangeDirection(m68, 120.0, timeSigNum=6, timeSigDen=8)
    assert m68.findtext(".//per-minute") == "80" and m68.find(".//sound").attrib["tempo"] == "120.00"

    m22 = ET.Element("measure", number="1")
    _appendTempoChangeDirection(m22, 120.0, timeSigNum=2, timeSigDen=2)
    assert m22.findtext(".//per-minute") == "60" and m22.find(".//sound").attrib["tempo"] == "120.00"

    m58 = ET.Element("measure", number="1")
    _appendTempoChangeDirection(m58, 60.0, timeSigNum=5, timeSigDen=8)
    assert m58.findtext(".//per-minute") == "120" and m58.find(".//sound").attrib["tempo"] == "60.00"

    # RF2B4-41: Orphan tupletMark='stop' without open tuplet start must NOT emit <tuplet type='stop'/> or <time-modification>
    mOrphanStop = ET.Element("measure", number="1")
    _appendNoteElement(mOrphanStop, 60, 8, "eighth", 0, 1, isTriplet=True, tripletNormalType="eighth", tupletMark="stop")
    assert mOrphanStop.find(".//tuplet") is None, "Orphan <tuplet type='stop'/> leaked without open start!"
    assert mOrphanStop.find(".//time-modification") is None, "Orphan <time-modification> leaked on unmatched stop!"


def test_rf2b4_59_pedal_and_tempo_word_direction_offset_divs() -> None:
    """[RF2B4-59] _appendPedalDirection & _appendTempoWordDirection emit <offset> right after <direction-type> when non-zero."""
    from engine.export.NoteXMLBuilder import _appendPedalDirection, _appendTempoWordDirection

    mEl = ET.Element("measure", number="1")
    _appendPedalDirection(mEl, "start", staffNum=2, offsetDivs=-24)
    _appendPedalDirection(mEl, "stop", staffNum=2, offsetDivs=0)
    _appendTempoWordDirection(mEl, "una corda", staffNum=2, placement="below", offsetDivs=-72)

    dirs = mEl.findall("direction")
    assert len(dirs) == 3
    assert [ch.tag for ch in dirs[0]] == ["direction-type", "offset", "staff"]
    assert dirs[0].findtext("offset") == "-24"
    assert [ch.tag for ch in dirs[1]] == ["direction-type", "staff"]
    assert [ch.tag for ch in dirs[2]] == ["direction-type", "offset", "staff"]
    assert dirs[2].findtext("offset") == "-72"


def test_cp3a_r09_staccatissimo_xml_emission() -> None:
    """[CP3A R-09] NoteXMLBuilder emits <articulations><staccatissimo/></articulations> on untied pitched notes."""
    mStac = ET.Element("measure", number="1")
    _appendNoteElement(mStac, midiPitch=72, divs=12, nType="eighth", dots=0, voice=1, articulation="staccatissimo")
    assert mStac.find(".//notations/articulations/staccatissimo") is not None, (
        f"Missing <staccatissimo/> in MusicXML: {ET.tostring(mStac, 'unicode')}"
    )

