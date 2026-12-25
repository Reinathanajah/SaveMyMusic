from __future__ import annotations

import ast
from pathlib import Path
import zipfile

import mido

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


def test_fx155_3_spiritoso_regex_wedge_isolation_hairpin_inst_and_68_duration(tmp_path: Path) -> None:
    """[FX155.3 / F-03] Word-boundary anti-Spiritoso, per-(part,staff,num) wedge, non-hardcoded instId, 6/8 dur, no dead imports."""
    orch = loadPreset("full_orchestra")
    piano = loadPreset("solo_piano")

    # (a) Spiritoso != rit., 6/8 curve dur == 1.5s, deduplicated curves, Cello hairpin -> 'cello', Vocal hairpin dropped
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
    # No false 'rit.' at t=0.0 from 'Spiritoso'; only 1 deduplicated 'rit.' at Bar 2 (t=1.5s) of 6/8 duration 1.5s!
    assert len(gOrch.tempoCurves) == 1, f"Bad tempoCurves: {gOrch.tempoCurves}"
    tc = gOrch.tempoCurves[0]
    assert tc.label == "rit." and abs(tc.startSec - 1.5) < 1e-3 and abs((tc.endSec - tc.startSec) - 1.5) < 1e-3
    # Hairpin belongs to 'cello' (NOT hardcoded 'flute'), and rejected vocal hairpin is dropped!
    assert len(gOrch.hairpins) == 1, f"Bad hairpins: {gOrch.hairpins}"
    assert gOrch.hairpins[0].instrumentId == "cello" and gOrch.hairpins[0].wedgeType == "crescendo"

    # (b) Dual-staff simultaneous openWedge tracked per (part, staff, number)
    xmlWedge = """<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name><midi-instrument id="P1-I1"><midi-program>1</midi-program></midi-instrument></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <direction><direction-type><wedge type="crescendo" number="1"/></direction-type><staff>1</staff></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>48</duration><staff>1</staff></note>
      <direction><direction-type><wedge type="diminuendo" number="2"/></direction-type><staff>2</staff></direction>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>48</duration><staff>1</staff></note>
      <direction><direction-type><wedge type="stop" number="1"/></direction-type><staff>1</staff></direction>
      <direction><direction-type><wedge type="stop" number="2"/></direction-type><staff>2</staff></direction>
      <backup><duration>96</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>96</duration><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""
    pWedge = tmp_path / "dual_wedge.musicxml"
    pWedge.write_text(xmlWedge, encoding="utf-8")
    gWedge = parseExternalMusicxmlToGraph(pWedge, piano, maxBars=4)
    assert gWedge is not None
    byType = {h.wedgeType: h for h in gWedge.hairpins}
    assert set(byType.keys()) == {"crescendo", "diminuendo"}, f"Wedge clobbered: {gWedge.hairpins}"
    assert byType["crescendo"].instrumentId == "piano_rh"
    assert byType["diminuendo"].instrumentId == "piano_lh"

    # (c) 7 dead imports from ScorePartRouting must be removed
    src = Path("engine/dna/ScoreParsers.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    importedNames = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "engine.dna.ScorePartRouting"
        for alias in node.names
    }
    deadSyms = {
        "_PART_NAME_KEYWORDS",
        "_fallbackStringsTranscription",
        "_gmProgramFamily",
        "_isNonKeyboardPart",
        "_matchPresetByPartName",
        "_nearestByMidpoint",
        "_routePianoStaff",
    }
    assert importedNames.isdisjoint(deadSyms), f"Dead imports still present: {importedNames & deadSyms}"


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
    from engine.SchemaBase import DYNAMICS_ORDER_8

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


