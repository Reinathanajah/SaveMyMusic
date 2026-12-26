from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.Config import loadPreset
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.export.NoteXMLBuilder import _appendNoteElement
from engine.Schema import CandidateNoteGraph, NoteEvent, QuantizedSlot


def _mkNote(
    pitch: int,
    onset: float,
    offset: float,
    inst: str = "piano_rh",
    voice: int = 1,
    ornamentId: str | None = None,
) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=offset,
        velocity=80,
        confidence=0.9,
        voice=voice,
        ornamentId=ornamentId,
    )


def test_cp4c_voice_allocator_ornament_id_atomic_never_splits_across_voices() -> None:
    arpChord = [
        _mkNote(76, 0.000, 0.300, inst="piano_rh", ornamentId="arp_1"),
        _mkNote(60, 0.015, 1.800, inst="piano_rh", ornamentId="arp_1"),
        _mkNote(48, 0.030, 1.800, inst="piano_rh", ornamentId="arp_1"),
    ]
    out = assignDuplicateTailVoices(arpChord, tempoBpm=120.0)
    voices = {n.voice for n in out if n.ornamentId == "arp_1"}
    assert voices == {1}, f"Ornament arp_1 was split across voices: {[(n.midiPitch, n.voice) for n in out]}"

    cadenzaRun = [
        _mkNote(76, 0.00, 1.80, inst="piano_rh", ornamentId="cad_1"),
        _mkNote(64, 0.25, 0.50, inst="piano_rh", ornamentId="cad_1"),
        _mkNote(67, 0.50, 0.75, inst="piano_rh", ornamentId="cad_1"),
    ]
    outCad = assignDuplicateTailVoices(cadenzaRun, tempoBpm=120.0)
    assert {n.voice for n in outCad} == {1}, f"Sequential ornament cad_1 split across voices: {[(n.midiPitch, n.voice) for n in outCad]}"


def test_cp4c_voice_allocator_local_beat_times_rubato_scaling() -> None:
    # Slow Lento region (beat = 1.10s -> ~54.5 BPM) followed by fast Allegro region (beat = 0.42s -> ~143 BPM).
    # In fast Allegro (t=4.40..6.08s), a held 0.56s soprano (>1.3x local spb) with an inner voice entering at +0.16s
    # is genuine counterpoint ONLY when local beatTimesSec is respected (global tempoBpm=60 would reject v1Total=0.56 < 0.65).
    beatTimes = [0.0, 1.1, 2.2, 3.3, 4.4, 4.82, 5.24, 5.66, 6.08, 6.50]
    notes = [
        _mkNote(76, 4.40, 4.96, inst="piano_rh"),  # 0.56s held (~1.33 beats in Allegro)
        _mkNote(64, 4.56, 4.78, inst="piano_rh"),  # inner voice entering +0.16s with 0.40s remaining
    ]
    outGlobalSlow = assignDuplicateTailVoices(notes, tempoBpm=60.0)
    outLocalBeats = assignDuplicateTailVoices(notes, tempoBpm=60.0, beatTimesSec=beatTimes)
    assert {n.midiPitch: n.voice for n in outGlobalSlow} == {76: 1, 64: 1}
    assert {n.midiPitch: n.voice for n in outLocalBeats} == {76: 1, 64: 2}


def test_cp4c_voice_allocator_non_empty_primary_voice_per_bar() -> None:
    # Bar 1 has Waltz V2 bass + V1 chords; Bar 2 starts a long bass note spanning into Bar 3 where 2 upper
    # chords enter (Bar 2 itself has ZERO Voice 1 notes!) -> Bar 2 bass must NOT leave Voice 1 empty in Bar 2.
    beatTimes = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
    notes = [
        _mkNote(36, 0.0, 1.6, inst="piano_lh"),
        _mkNote(52, 0.5, 0.9, inst="piano_lh"),
        _mkNote(55, 1.0, 1.4, inst="piano_lh"),
        # Bar 2 (t=2.0..4.0): bass starts at 2.0 and holds into Bar 3 (4.0..6.0) where 2 upper attacks occur
        _mkNote(38, 2.0, 5.6, inst="piano_lh"),
        _mkNote(53, 4.5, 4.9, inst="piano_lh"),
        _mkNote(57, 5.0, 5.4, inst="piano_lh"),
    ]
    out = assignDuplicateTailVoices(notes, tempoBpm=120.0, beatTimesSec=beatTimes)
    bar2Notes = [n for n in out if 2.0 <= n.onsetSec < 4.0]
    assert any(n.voice == 1 for n in bar2Notes), f"Bar 2 had empty Voice 1 while placing solo note in Voice 2: {bar2Notes}"


def test_cp4c_l3_invisible_v2_filler_rests_and_explicit_opposing_stems(tmp_path: Path) -> None:
    # Exact Bar-3 geometry:
    # Beats 1-2 (div 0..48): ONLY Voice 1 has notes -> Voice 2 filler rest MUST be print-object="no",
    # and Beats 1-2 Voice 1 notes should NOT have forced stems.
    # Beats 3-4 (div 48..96): Voice 1 has E4 (48..72) & F4 (72..96), Voice 2 has C4+G3 (48..96) ->
    # Voice 1 MUST have <stem>up</stem>, Voice 2 MUST have <stem>down</stem>!
    preset = loadPreset("solo_piano")
    slots = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=0, endDiv=48, velocity=76),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=48, endDiv=72, velocity=76, articulation="legato"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=65, startDiv=72, endDiv=96, velocity=76),
        QuantizedSlot(instrumentId="piano_rh", voice=2, midiPitch=60, startDiv=48, endDiv=96, velocity=72, articulation="legato"),
        QuantizedSlot(instrumentId="piano_rh", voice=2, midiPitch=55, startDiv=48, endDiv=96, velocity=72),
        QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=48, startDiv=0, endDiv=96, velocity=74),
    ]
    graph = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=4, quantizedSlots=slots
    )
    outXml = tmp_path / "cp4c_l3.musicxml"
    writeMusicxmlScore(graph, preset, outXml, title="CP4C_L3_Test")
    root = ET.fromstring(outXml.read_text(encoding="utf-8"))
    m1 = root.find(".//measure[@number='1']")
    assert m1 is not None

    v2Rests = [n for n in m1.findall("note") if n.findtext("voice") == "2" and n.find("rest") is not None]
    assert len(v2Rests) == 1
    assert v2Rests[0].attrib.get("print-object") == "no", "Secondary-voice filler rest must be invisible (print-object='no')"

    v1Notes = [n for n in m1.findall("note") if n.findtext("voice") == "1" and n.find("pitch") is not None]
    v2Notes = [n for n in m1.findall("note") if n.findtext("voice") == "2" and n.find("pitch") is not None]
    assert v1Notes[0].find("stem") is None, "Single-voice Beat 1-2 note must not get forced <stem>"
    assert all(n.findtext("stem") == "up" for n in v1Notes[1:]), "Active multi-voice V1 notes must emit <stem>up</stem>"
    assert all(n.findtext("stem") == "down" for n in v2Notes), "Active multi-voice V2 notes must emit <stem>down</stem>"

    # XSD element ordering: <stem> must come BEFORE <staff>
    for n in (*v1Notes[1:], *v2Notes):
        tags = [child.tag for child in n]
        assert tags.index("stem") < tags.index("staff"), f"Invalid MusicXML XSD order: {tags}"


def test_cp4c_l3_slur_number_strictly_clamped_1_to_6_xsd(tmp_path: Path) -> None:
    mEl = ET.Element("measure", number="1")
    _appendNoteElement(
        mEl, midiPitch=60, divs=24, nType="quarter", dots=0, voice=7,
        slurStart=True, slurNumber=7, staffNum=2,
    )
    _appendNoteElement(
        mEl, midiPitch=62, divs=24, nType="quarter", dots=0, voice=8,
        slurStop=True, slurNumber=8, staffNum=2,
    )
    slurs = mEl.findall(".//slur")
    assert len(slurs) == 2
    for sl in slurs:
        num = int(sl.attrib["number"])
        assert 1 <= num <= 6, f"MusicXML 4.0 XSD violation: slur number={num} outside 1..6"

    # Full grand-staff XML with LH Voice 3 & Voice 4 (voiceOffset=4 -> voice=7, 8) must also emit slur numbers in 1..6
    preset = loadPreset("solo_piano")
    lhSlots = [
        QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=48, startDiv=0, endDiv=48, velocity=76),
        QuantizedSlot(instrumentId="piano_lh", voice=3, midiPitch=43, startDiv=0, endDiv=24, velocity=76, articulation="legato"),
        QuantizedSlot(instrumentId="piano_lh", voice=3, midiPitch=45, startDiv=24, endDiv=48, velocity=76),
        QuantizedSlot(instrumentId="piano_lh", voice=4, midiPitch=36, startDiv=0, endDiv=24, velocity=76, articulation="legato"),
        QuantizedSlot(instrumentId="piano_lh", voice=4, midiPitch=38, startDiv=24, endDiv=48, velocity=76),
    ]
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=4, quantizedSlots=lhSlots)
    outXsd = tmp_path / "cp4c_xsd.musicxml"
    writeMusicxmlScore(g, preset, outXsd, title="CP4C_SlurXSD")
    root = ET.fromstring(outXsd.read_text(encoding="utf-8"))
    allSlurNums = [int(sl.attrib["number"]) for sl in root.findall(".//slur")]
    assert len(allSlurNums) >= 2
    assert all(1 <= num <= 6 for num in allSlurNums), f"Invalid MusicXML slur numbers > 6 emitted: {allSlurNums}"
