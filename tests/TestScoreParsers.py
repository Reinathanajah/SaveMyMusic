from __future__ import annotations

import ast
from pathlib import Path
import zipfile

import mido
import pytest

from engine.Config import loadPreset
from engine.dna.ScoreParsers import (
    _loadMusicxmlRoot,
    parseExternalMidiToGraph,
    parseExternalMusicxmlToGraph,
)
from engine.Schema import InstrumentationPreset


def test_fx155_1_midi_multitrack_piano_hands_legato_type2_and_tempo_changes(tmp_path: Path) -> None:
    """[FX155.1 / F-01, F-04, F-05] Multi-track SMF Type-1 RH/LH isolation, legato overlap, Type-2 guard, dynamic tempo."""
    piano = loadPreset("solo_piano")
    orch = loadPreset("full_orchestra")

    # (a) SMF Type-1 multi-track Piano on ch=0 (Track 1 RH + Track 2 LH) + legato same-pitch overlap
    midPath = tmp_path / "piano_2hand_legato.mid"
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    trMeta = mido.MidiTrack()
    trMeta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    trMeta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    trRh = mido.MidiTrack()
    trRh.append(mido.MetaMessage("track_name", name="Piano Right Hand", time=0))
    trRh.append(mido.Message("program_change", channel=0, program=0, time=0))
    # First C5 (72) 0..0.5s, then legato overlapping re-strike on same pitch 72:
    # on @ 0.5s, on @ 0.9s, off @ 0.95s, off @ 1.40s -> MUST produce 3 total notes of MIDI 72!
    trRh.append(mido.Message("note_on", channel=0, note=72, velocity=90, time=0))
    trRh.append(mido.Message("note_off", channel=0, note=72, velocity=0, time=480))
    trRh.append(mido.Message("note_on", channel=0, note=72, velocity=80, time=0))
    trRh.append(mido.Message("note_on", channel=0, note=72, velocity=88, time=384))
    trRh.append(mido.Message("note_off", channel=0, note=72, velocity=0, time=48))
    trRh.append(mido.Message("note_off", channel=0, note=72, velocity=0, time=432))

    trLh = mido.MidiTrack()
    trLh.append(mido.MetaMessage("track_name", name="Piano Left Hand", time=0))
    trLh.append(mido.Message("program_change", channel=0, program=0, time=0))
    trLh.append(mido.Message("note_on", channel=0, note=36, velocity=85, time=0))
    trLh.append(mido.Message("note_off", channel=0, note=36, velocity=0, time=480))
    trLh.append(mido.Message("note_on", channel=0, note=43, velocity=82, time=0))
    trLh.append(mido.Message("note_off", channel=0, note=43, velocity=0, time=480))
    mid.tracks.extend([trMeta, trRh, trLh])
    mid.save(str(midPath))

    gPiano = parseExternalMidiToGraph(midPath, piano, maxBars=8)
    assert gPiano is not None
    instIds = {n.instrumentId for n in gPiano.notes}
    assert "piano_rh" in instIds and "piano_lh" in instIds, f"Expected both hands, got {instIds}"
    c5Notes = [n for n in gPiano.notes if n.midiPitch == 72]
    assert len(c5Notes) == 3, f"Legato overlap dropped note: got {len(c5Notes)} C5 notes"

    # (b) Multi-track orchestra on ch=0 (Track 1 Flute, Track 2 Violin) must NOT clobber program_change
    orchPath = tmp_path / "orch_ch0_multitrack.mid"
    midO = mido.MidiFile(type=1, ticks_per_beat=480)
    tFl = mido.MidiTrack()
    tFl.append(mido.Message("program_change", channel=0, program=73, time=0))  # GM 74 Flute
    tFl.append(mido.Message("note_on", channel=0, note=76, velocity=80, time=0))
    tFl.append(mido.Message("note_off", channel=0, note=76, velocity=0, time=480))
    tVl = mido.MidiTrack()
    tVl.append(mido.Message("program_change", channel=0, program=40, time=0))  # GM 41 Violin
    tVl.append(mido.Message("note_on", channel=0, note=67, velocity=80, time=0))
    tVl.append(mido.Message("note_off", channel=0, note=67, velocity=0, time=480))
    midO.tracks.extend([tFl, tVl])
    midO.save(str(orchPath))

    gOrch = parseExternalMidiToGraph(orchPath, orch, maxBars=8)
    assert gOrch is not None
    assert {n.instrumentId for n in gOrch.notes} == {"flute", "violin"}

    # (c) SMF Type-2 MIDI must NOT crash with uncaught TypeError
    t2Path = tmp_path / "smf_type2.mid"
    midT2 = mido.MidiFile(type=2, ticks_per_beat=480)
    trA = mido.MidiTrack()
    trA.append(mido.Message("note_on", channel=0, note=60, velocity=80, time=0))
    trA.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
    midT2.tracks.append(trA)
    midT2.save(str(t2Path))
    assert parseExternalMidiToGraph(t2Path, piano, maxBars=4) is None

    # (d) Dynamic tempo (40 BPM for 2 bars = 12s -> 160 BPM for 8 bars = 12s) with maxBars=4
    tchgPath = tmp_path / "tempo_change.mid"
    midT = mido.MidiFile(type=1, ticks_per_beat=480)
    trT = mido.MidiTrack()
    trT.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(40), time=0))
    trT.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    # 2 bars at 40 BPM = 8 beats = 3840 ticks (12.0s)
    for _ in range(2):
        trT.append(mido.Message("note_on", channel=0, note=60, velocity=80, time=0))
        trT.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
        trT.append(mido.Message("note_on", channel=0, note=64, velocity=80, time=1440))
        trT.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=0))
    # Tempo jump to 160 BPM at bar 3 (tick 3840, t=12.0s) followed by 8 bars (1 note per bar)
    trT.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(160), time=0))
    for _ in range(8):
        trT.append(mido.Message("note_on", channel=0, note=72, velocity=90, time=0))
        trT.append(mido.Message("note_off", channel=0, note=72, velocity=0, time=480))
        trT.append(mido.Message("note_on", channel=0, note=74, velocity=90, time=1440))
        trT.append(mido.Message("note_off", channel=0, note=74, velocity=0, time=0))
    midT.tracks.append(trT)
    midT.save(str(tchgPath))

    gTchg = parseExternalMidiToGraph(tchgPath, piano, maxBars=4)
    assert gTchg is not None
    # 2 bars @ 40 BPM (12.0s) + 2 bars @ 160 BPM (3.0s) = 15.0s (NOT 24.0s / 10 bars!)
    assert gTchg.durationSec <= 15.5, f"maxBars=4 drifted to {gTchg.durationSec}s (2.5x bar misalignment!)"
    assert len(gTchg.tempoChanges) >= 1 and any(abs(tc.tempoBpm - 160.0) < 1.0 for tc in gTchg.tempoChanges)
    assert len(gTchg.beatTimesSec) >= 16


def test_fx155_2_xml_xmlns_whole_rest_backup_tempo_and_crash_guards(tmp_path: Path) -> None:
    """[FX155.2 / F-02, F-04, F-05] Strip xmlns, whole-measure rest advance, mid-measure tempo backup, crash guards."""
    piano = loadPreset("solo_piano")
    orch = loadPreset("full_orchestra")

    # (a) Namespaced MusicXML must parse cleanly (NOT return None!)
    xmlNs = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1" xmlns="http://www.musicxml.org/ns/score-partwise">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name><midi-instrument id="P1-I1"><midi-program> 1 </midi-program></midi-instrument></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats> 3 </beats><beat-type> 8 </beat-type></time></attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>24</duration><voice> 2 </voice><staff> 1 </staff></note>
    </measure>
  </part>
</score-partwise>"""
    pNs = tmp_path / "ns.musicxml"
    pNs.write_text(xmlNs, encoding="utf-8")
    gNs = parseExternalMusicxmlToGraph(pNs, piano, maxBars=4)
    assert gNs is not None, "Namespaced MusicXML silently returned None!"
    assert gNs.timeSigNum == 3 and gNs.timeSigDen == 8
    assert gNs.notes[0].voice == 2

    # (b) <rest measure="yes"/> without <duration> must advance cursor by full measure duration (6/8 @ 120 BPM = 1.5s)
    xmlRest = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Flute</part-name><midi-instrument id="P1-I1"><midi-program>74</midi-program></midi-instrument></score-part>
    <score-part id="P2"><part-name>Cello</part-name><midi-instrument id="P2-I1"><midi-program>43</midi-program></midi-instrument></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>6</beats><beat-type>8</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>72</duration></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>72</duration></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes><divisions>24</divisions></attributes>
      <note><rest measure="yes"/></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>72</duration></note>
    </measure>
  </part>
</score-partwise>"""
    pRest = tmp_path / "whole_rest.musicxml"
    pRest.write_text(xmlRest, encoding="utf-8")
    gRest = parseExternalMusicxmlToGraph(pRest, orch, maxBars=4)
    assert gRest is not None
    celloNotes = [n for n in gRest.notes if n.instrumentId == "cello"]
    assert len(celloNotes) == 1
    assert abs(celloNotes[0].onsetSec - 1.5) < 1e-3, f"Cello Bar 2 drifted to {celloNotes[0].onsetSec}s"
    assert [n.onsetSec for n in gRest.notes] == sorted(n.onsetSec for n in gRest.notes)

    # (c) Mid-measure tempo change (60 -> 120 BPM) + <backup> must NOT desync Piano LH!
    xmlBackup = """<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name><midi-instrument id="P1-I1"><midi-program>1</midi-program></midi-instrument></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><direction-type><dynamics><ppp/></dynamics></direction-type><sound tempo="60"/></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><staff>1</staff></note>
      <direction><direction-type><dynamics><ff/></dynamics></direction-type><sound tempo="120"/></direction>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>96</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>48</duration><voice>5</voice><staff>2</staff></note>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>48</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="2">
      <sound tempo="180"/>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>96</duration><voice>1</voice><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>"""
    pBak = tmp_path / "backup_tempo.musicxml"
    pBak.write_text(xmlBackup, encoding="utf-8")
    gBak = parseExternalMusicxmlToGraph(pBak, piano, maxBars=4)
    assert gBak is not None
    lhC3 = next(n for n in gBak.notes if n.instrumentId == "piano_lh" and n.midiPitch == 48)
    lhG3 = next(n for n in gBak.notes if n.instrumentId == "piano_lh" and n.midiPitch == 55)
    assert abs(lhC3.onsetSec - 0.0) < 1e-3 and abs(lhC3.offsetSec - 2.0) < 1e-3, f"LH C3 desynced: {lhC3}"
    assert abs(lhG3.onsetSec - 2.0) < 1e-3 and abs(lhG3.offsetSec - 3.0) < 1e-3, f"LH G3 desynced: {lhG3}"
    assert len(gBak.tempoChanges) >= 1 and len(gBak.beatTimesSec) >= 8

    # (d) Crash guards: <octave>4.0</octave>, <fifths>nan</fifths>, <sound tempo="nan"/>, empty preset, lowercase meta-inf
    xmlOct = '<score-partwise><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>24</divisions><key><fifths>nan</fifths></key></attributes><direction><sound tempo="nan"/></direction><note><pitch><step>C</step><octave>4.0</octave></pitch><duration>24</duration></note></measure></part></score-partwise>'
    pOct = tmp_path / "malformed_tags.musicxml"
    pOct.write_text(xmlOct, encoding="utf-8")
    gOct = parseExternalMusicxmlToGraph(pOct, piano, maxBars=4)
    assert gOct is not None and gOct.notes[0].midiPitch == 60 and gOct.keyFifths == 0

    emptyPreset = InstrumentationPreset.model_construct(name="empty", instruments=[])
    assert parseExternalMusicxmlToGraph(pOct, emptyPreset, maxBars=4) is None

    pMxl = tmp_path / "case.mxl"
    with zipfile.ZipFile(pMxl, "w") as zf:
        zf.writestr("meta-inf/container.xml", "<container><rootfiles><rootfile full-path='score.musicxml'/></rootfiles></container>")
        zf.writestr("score.musicxml", xmlNs)
    rootMxl = _loadMusicxmlRoot(pMxl)
    assert rootMxl is not None and rootMxl.tag == "score-partwise"


def test_fx155_3_orchestra_part_filtering_and_68_meter(tmp_path: Path) -> None:
    """Orchestra XML parsing maps matched flute/cello parts, drops unmatched vocal part, and preserves 6/8 meter & BPM."""
    orch = loadPreset("full_orchestra")

    xmlOrch = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Flute</part-name><midi-instrument id="P1-I1"><midi-program>74</midi-program></midi-instrument></score-part>
    <score-part id="P2"><part-name>Cello</part-name><midi-instrument id="P2-I1"><midi-program>43</midi-program></midi-instrument></score-part>
    <score-part id="P3"><part-name>Soprano Voice</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>6</beats><beat-type>8</beat-type></time></attributes>
      <direction><direction-type><words>Spiritoso</words></direction-type><sound tempo="120"/></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>72</duration></note>
    </measure>
    <measure number="2">
      <direction><direction-type><words>rit.</words></direction-type></direction>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>72</duration></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes><divisions>24</divisions></attributes>
      <note><rest measure="yes"/></note>
    </measure>
    <measure number="2">
      <direction><direction-type><words>rit.</words></direction-type></direction>
      <direction><direction-type><wedge type="crescendo" number="1"/></direction-type></direction>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>72</duration></note>
      <direction><direction-type><wedge type="stop" number="1"/></direction-type></direction>
    </measure>
  </part>
  <part id="P3">
    <measure number="1">
      <attributes><divisions>24</divisions></attributes>
      <direction><direction-type><wedge type="diminuendo" number="1"/></direction-type></direction>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>72</duration></note>
      <direction><direction-type><wedge type="stop" number="1"/></direction-type></direction>
    </measure>
  </part>
</score-partwise>"""
    pOrch = tmp_path / "orch_spiritoso.musicxml"
    pOrch.write_text(xmlOrch, encoding="utf-8")
    gOrch = parseExternalMusicxmlToGraph(pOrch, orch, maxBars=4)
    assert gOrch is not None
    assert {n.instrumentId for n in gOrch.notes} == {"flute", "cello"}
    assert gOrch.timeSigNum == 6 and gOrch.timeSigDen == 8
    assert gOrch.tempoBpm == pytest.approx(120.0)
    celloNotes = [n for n in gOrch.notes if n.instrumentId == "cello"]
    assert len(celloNotes) == 1 and celloNotes[0].onsetSec == pytest.approx(1.5, abs=1e-3)
    assert (celloNotes[0].offsetSec - celloNotes[0].onsetSec) == pytest.approx(1.5, abs=1e-3)


def test_rf2b4_23_24_25_anacrusis_beats_midbar_tempo_propagation_and_backup_order(tmp_path: Path) -> None:
    """[RF2B4-23..25] Anacrusis monotonic beats + 5/8 stepQ=0.5, Part-1 tempo flow to next bar & Part 2, sorted _recordSegTempo."""
    piano = loadPreset("solo_piano")
    orch = loadPreset("full_orchestra")

    xmlAnac = """<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name><midi-instrument id="P1-I1"><midi-program>1</midi-program></midi-instrument></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>24</duration></note>
    </measure>
    <measure number="1">
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>96</duration></note>
    </measure>
  </part>
</score-partwise>"""
    pAnac = tmp_path / "anacrusis.musicxml"
    pAnac.write_text(xmlAnac, encoding="utf-8")
    gAnac = parseExternalMusicxmlToGraph(pAnac, piano, maxBars=4)
    assert gAnac is not None
    assert all(gAnac.beatTimesSec[i] < gAnac.beatTimesSec[i + 1] for i in range(len(gAnac.beatTimesSec) - 1)), (
        f"Anacrusis beatTimesSec jumped backwards: {gAnac.beatTimesSec}"
    )

    xml58 = """<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name><midi-instrument id="P1-I1"><midi-program>1</midi-program></midi-instrument></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>5</beats><beat-type>8</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>60</duration></note>
    </measure>
  </part>
</score-partwise>"""
    p58 = tmp_path / "m58.musicxml"
    p58.write_text(xml58, encoding="utf-8")
    g58 = parseExternalMusicxmlToGraph(p58, piano, maxBars=4)
    assert g58 is not None and len(g58.beatTimesSec) == 5, f"5/8 did not emit 5 eighth-note beats: {g58.beatTimesSec if g58 else None}"

    xmlFlow = """<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Flute</part-name><midi-instrument id="P1-I1"><midi-program>74</midi-program></midi-instrument></score-part>
    <score-part id="P2"><part-name>Cello</part-name><midi-instrument id="P2-I1"><midi-program>43</midi-program></midi-instrument></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="60"/></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>48</duration></note>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>48</duration></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>96</duration></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes><divisions>24</divisions></attributes>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>48</duration></note>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>48</duration></note>
    </measure>
    <measure number="2">
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>96</duration></note>
    </measure>
  </part>
</score-partwise>"""
    pFlow = tmp_path / "tempo_flow.musicxml"
    pFlow.write_text(xmlFlow, encoding="utf-8")
    gFlow = parseExternalMusicxmlToGraph(pFlow, orch, maxBars=4)
    assert gFlow is not None
    flBar2 = next(n for n in gFlow.notes if n.instrumentId == "flute" and n.midiPitch == 79)
    vcM1B3 = next(n for n in gFlow.notes if n.instrumentId == "cello" and n.midiPitch == 55)
    assert abs((flBar2.offsetSec - flBar2.onsetSec) - 2.0) < 1e-3, f"Bar 2 reverted to 60 BPM instead of 120 BPM: {flBar2}"
    assert abs(vcM1B3.onsetSec - 2.0) < 1e-3 and abs(vcM1B3.offsetSec - 3.0) < 1e-3, f"Part 2 missed Part 1 mid-bar tempo: {vcM1B3}"

    from engine.dna.ScoreParsers import _recordSegTempo

    seg = [(0.0, 60.0), (3.0, 120.0)]
    _recordSegTempo(seg, 1.5, 90.0)
    assert seg == [(0.0, 60.0), (1.5, 90.0), (3.0, 120.0)], f"_recordSegTempo dropped post-backup qPos: {seg}"


def test_b5_06_eight_level_ppp_fff_dynamics_lossless_xml_and_midi(tmp_path: Path) -> None:
    """[B5-06] Preserve full 8-level ppp..fff dynamics losslessly in MusicXML & MIDI without ppp->pp / fff->ff collapse."""
    from engine.dna.ScoreParsers import _dynFromVelocity, _velFromDyn
    from engine.Schema import DYNAMICS_ORDER_8

    piano = loadPreset("solo_piano")

    # 1. Round-trip velocity <-> dynamic across all 8 canonical levels
    for dyn in DYNAMICS_ORDER_8:
        assert _dynFromVelocity(_velFromDyn(dyn)) == dyn, f"Lost 8-level dynamic {dyn!r} via vel={_velFromDyn(dyn)}"

    # 2. MusicXML containing all 8 dynamics ppp..fff must survive verbatim on parsed NoteEvents
    steps = [("C", 4), ("D", 4), ("E", 4), ("F", 4), ("G", 4), ("A", 4), ("B", 4), ("C", 5)]
    bodyParts: list[str] = []
    for dyn, (st, oc) in zip(DYNAMICS_ORDER_8, steps):
        bodyParts.append(
            f'<direction><direction-type><dynamics><{dyn}/></dynamics></direction-type></direction>'
            f'<note><pitch><step>{st}</step><octave>{oc}</octave></pitch><duration>12</duration></note>'
        )
    xmlAll8 = (
        '<score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>Piano</part-name>'
        '<midi-instrument id="P1-I1"><midi-program>1</midi-program></midi-instrument></score-part></part-list>'
        '<part id="P1"><measure number="1">'
        '<attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>'
        '<direction><sound tempo="120"/></direction>'
        + "".join(bodyParts)
        + "</measure></part></score-partwise>"
    )
    pXml = tmp_path / "all_8_dyns.musicxml"
    pXml.write_text(xmlAll8, encoding="utf-8")
    gXml = parseExternalMusicxmlToGraph(pXml, piano, maxBars=4)
    assert gXml is not None
    assert [n.dynamic for n in gXml.notes] == list(DYNAMICS_ORDER_8), f"XML collapsed 8-level dyns: {[n.dynamic for n in gXml.notes]}"

    # 3. MIDI containing 8 velocities spanning ppp(24)..fff(124) must preserve all 8 dynamic levels
    midPath = tmp_path / "all_8_vel.mid"
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tr.append(mido.Message("program_change", channel=0, program=0, time=0))
    for idx, vel in enumerate((24, 36, 52, 68, 84, 100, 116, 124)):
        tr.append(mido.Message("note_on", channel=0, note=60 + idx, velocity=vel, time=0))
        tr.append(mido.Message("note_off", channel=0, note=60 + idx, velocity=0, time=240))
    mid.tracks.append(tr)
    mid.save(str(midPath))
    gMid = parseExternalMidiToGraph(midPath, piano, maxBars=4)
    assert gMid is not None
    assert [n.dynamic for n in gMid.notes] == list(DYNAMICS_ORDER_8), f"MIDI collapsed 8-level dyns: {[n.dynamic for n in gMid.notes]}"


def _makePianoTrioPreset() -> InstrumentationPreset:
    piano = loadPreset("solo_piano")
    strings = loadPreset("chamber_strings")
    violin = next(i for i in strings.instruments if i.id == "violin")
    cello = next(i for i in strings.instruments if i.id == "cello")
    return InstrumentationPreset(
        name="piano_trio",
        description="Mixed preset: Violin + Cello + Piano (RH/LH)",
        instruments=[violin, cello, *piano.instruments],
    )


def test_part_routing_mixed_preset_firewall_and_aliases() -> None:
    """Merged ScorePartRouting contracts: mixed presets, firewalls, NFKD aliases, NaN safety, ordinals."""
    import engine.dna.ScoreParsers as spr
    from engine.Schema import InstrumentSpec

    piano = loadPreset("solo_piano")
    orch = loadPreset("full_orchestra")
    strings = loadPreset("chamber_strings")
    trio = _makePianoTrioPreset()

    assert spr.mapInstrumentForExternal(41, 72.0, trio, partName="Violin").id == "violin"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(43, 48.0, trio, partName="Cello").id == "cello"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(1, 72.0, trio, staffNum=1, partName="Piano").id == "piano_rh"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(1, 48.0, trio, staffNum=2, partName="Piano").id == "piano_lh"  # type: ignore[union-attr]

    for gm, pitch, name in (
        (12, 65.0, "Vibraphone"), (13, 60.0, "Marimba"), (10, 76.0, "Glockenspiel"),
        (15, 64.0, "Tubular Bells"), (22, 62.0, "Accordion"), (23, 67.0, "Harmonica"),
        (None, 70.0, "Violin (Forte)"), (None, 74.0, "Flute (Piano cues)"),
        (None, 55.0, "Acoustic Guitar"), (None, 64.0, "Soprano Voice"),
        (None, 70.0, "Violon"), (None, 68.0, "Hautbois"),
    ):
        assert spr.mapInstrumentForExternal(gm, pitch, piano, partName=name) is None

    assert spr._gmProgramFamily(17) == "keyboard"
    assert spr._gmProgramFamily(47) == "strings"
    assert spr._gmProgramFamily(12) == "percussion"
    assert spr._gmProgramFamily(0) == "keyboard"

    assert spr.mapInstrumentForExternal(1, 76.0, piano, staffNum=1, partName="Philharmonic Piano").id == "piano_rh"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(1, 45.0, piano, staffNum=None, partName="Rhapsody Piano").id == "piano_lh"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(None, 40.0, orch, partName="Contrabassoon").id == "bassoon"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(None, 62.0, orch, partName="English Horn").id == "oboe"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(None, 62.0, orch, partName="Corno Inglese").id == "oboe"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(None, 48.0, orch, partName="Bass Clarinet").id == "clarinet"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(None, 72.0, orch, partName="Piccolo Trumpet").id == "trumpet"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(None, 76.0, orch, partName="Flûte").id == "flute"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(None, 70.0, orch, partName="Violon").id == "violin"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(None, 68.0, orch, partName="Hautbois").id == "oboe"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(None, 68.0, piano, partName="Clavecin").id == "piano_rh"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(None, 68.0, orch, partName="Clavecin") is None

    assert spr._nearestByMidpoint([], 60.0) is None
    assert spr.mapInstrumentForExternal(1, float("nan"), piano, staffNum=None, partName="Piano") is None
    assert spr.mapInstrumentForExternal(49, float("nan"), orch, partName="") is None
    assert spr.mapInstrumentForExternal(0, 68.0, piano, partName="Piano").id == "piano_rh"  # type: ignore[union-attr]

    multiPreset = InstrumentationPreset(
        name="multi_part_test",
        description="Multi-part identical GM preset",
        instruments=[
            InstrumentSpec(id="violin_1", name="Violin I", abbreviation="Vln. I", family="strings", musicxmlSound="strings.violin", midiProgram=41, clefSign="G", clefLine=2, midiMin=55, midiMax=93),
            InstrumentSpec(id="violin_2", name="Violin II", abbreviation="Vln. II", family="strings", musicxmlSound="strings.violin", midiProgram=41, clefSign="G", clefLine=2, midiMin=55, midiMax=93),
            InstrumentSpec(id="horn_1", name="Horn 1", abbreviation="Hn. 1", family="brass", musicxmlSound="brass.french-horn", midiProgram=61, clefSign="G", clefLine=2, midiMin=41, midiMax=77),
            InstrumentSpec(id="horn_2", name="Horn 2", abbreviation="Hn. 2", family="brass", musicxmlSound="brass.french-horn", midiProgram=61, clefSign="G", clefLine=2, midiMin=41, midiMax=77),
            InstrumentSpec(id="horn_3", name="Horn 3", abbreviation="Hn. 3", family="brass", musicxmlSound="brass.french-horn", midiProgram=61, clefSign="G", clefLine=2, midiMin=41, midiMax=77),
        ],
    )
    assert spr.mapInstrumentForExternal(41, 72.0, multiPreset, partName="Violin I").id == "violin_1"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(41, 68.0, multiPreset, partName="2nd Violin").id == "violin_2"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(61, 58.0, multiPreset, partName="Horn in F 3").id == "horn_3"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(61, 60.0, multiPreset, partName="Horn II").id == "horn_2"  # type: ignore[union-attr]

    for gm, pitch, name in ((None, 64.0, "Soprano Voice"), (57, 68.0, "Trumpet in Bb"), (48, 48.0, "Timpani"), (None, 74.0, "Flute"), (1, 74.0, "Piano")):
        assert spr.mapInstrumentForExternal(gm, pitch, strings, partName=name) is None

    for name in (
        "Snare Drum", "Bass Drum", "Cymbals", "Triangle", "Tambourine", "Gong",
        "Pipe Organ", "Hammond Organ", "Cornet", "Flugelhorn", "Euphonium",
        "Basso", "Mezzo-Soprano", "Contralto", "Banjo", "Mandolin", "Synth Pad",
    ):
        assert spr.mapInstrumentForExternal(None, 60.0, piano, partName=name) is None
        assert spr.mapInstrumentForExternal(None, 60.0, strings, partName=name) is None

    for gm, name in ((17, "Drawbar Organ"), (20, "Church Organ"), (22, "Accordion"), (None, "Pipe Organ")):
        assert spr.mapInstrumentForExternal(gm, 60.0, trio, partName=name) is None

    assert spr.mapInstrumentForExternal(1, 48.0, piano, staffNum=None, partName="Bass").id == "piano_lh"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(1, 72.0, piano, staffNum=None, partName="Treble").id == "piano_rh"  # type: ignore[union-attr]
    assert spr.mapInstrumentForExternal(None, 48.0, piano, partName="Bass") is None
    assert spr.mapInstrumentForExternal(1, 40.0, piano, partName="Electric Bass") is None
    assert spr.mapInstrumentForExternal(47, 60.0, strings, partName="Harp") is None
    assert spr._extractPartOrdinal("Violin I (divisi in 2)") == 1
    assert spr._extractPartOrdinal("Horn II (2nd desk, 4 players)") == 2

    for idx, name in enumerate(("Voice", "Soprano", "Flute", "Trumpet", "Timpani", "Guitar", "Church Organ", "Harp")):
        assert spr.mapInstrumentForExternal((0, 1, 2)[idx % 3], 60.0, trio, partName=name) is None
    for name in ("Voice", "Soprano", "Flute", "Timpani"):
        assert spr.mapInstrumentForExternal(41, 72.0, strings, partName=name) is None


