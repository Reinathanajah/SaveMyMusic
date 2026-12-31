from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import ExportConfig, loadPreset
from engine.export.ScoreXMLAssembler import (
    _bucketGraphEvents,
    _prepareScoreMaps,
    _writeGrandStaffPiano,
    _writeMultipartEnsemble,
)
from engine.Schema import (
    CandidateNoteGraph,
    ExpressionEvent,
    HairpinEvent,
    InstrumentationPreset,
    InstrumentSpec,
    NoteEvent,
    PedalEvent,
    QuantizedSlot,
    TempoCurveEvent,
    TimeSigChangeEvent,
)


def _inst(
    iid: str,
    name: str,
    family: str = "strings",
    midiProgram: int = 41,
    clefSign: str = "G",
    clefLine: int = 2,
    transposeSemitones: int = 0,
) -> InstrumentSpec:
    return InstrumentSpec(
        id=iid,
        name=name,
        abbreviation=iid[:4],
        family=family,  # type: ignore[arg-type]
        musicxmlSound=f"{family}.{iid}",
        midiProgram=midiProgram,
        clefSign=clefSign,  # type: ignore[arg-type]
        clefLine=clefLine,
        midiMin=21,
        midiMax=108,
        transposeSemitones=transposeSemitones,
    )


def test_fx167_1_voice_3_4_separation_and_midi_channel_10_skip() -> None:
    """FX167.1: Voices 1..4 stay separate (no voice 3/4 -> 2 merge) & pitched instruments NEVER get MIDI channel 10."""
    # (a) 4 distinct voices in quantizedSlots MUST stay in 4 separate voice buckets (no merging 3/4 into 2!)
    slots = [
        QuantizedSlot(instrumentId="piano_rh", midiPitch=72, startDiv=0, endDiv=96, gridName="1/16", voice=1, velocity=80),
        QuantizedSlot(instrumentId="piano_rh", midiPitch=67, startDiv=0, endDiv=96, gridName="1/16", voice=2, velocity=76),
        QuantizedSlot(instrumentId="piano_rh", midiPitch=64, startDiv=0, endDiv=96, gridName="1/16", voice=3, velocity=72),
        QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=0, endDiv=96, gridName="1/16", voice=4, velocity=70),
    ]
    g4v = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, quantizedSlots=slots)
    buckets = _bucketGraphEvents(g4v, {"piano_rh"}, measureDivs=96, totalMeasures=1, divisions=24, cfg=ExportConfig())
    for v in (1, 2, 3, 4):
        assert len(buckets.get(("piano_rh", v, 0), [])) == 1, f"Voice {v} merged or dropped: {buckets}"

    # Verify grand-staff emission actually emits all 4 RH voices with conserved duration (96 divs each)
    presetPiano = loadPreset("solo_piano")
    smaps = _prepareScoreMaps(g4v, presetPiano, divisions=24, cfg=ExportConfig())
    scoreEl = ET.Element("score-partwise", version="4.0")
    partList = ET.SubElement(scoreEl, "part-list")
    _writeGrandStaffPiano(scoreEl, partList, g4v, presetPiano, smaps)
    m1 = scoreEl.find("./part/measure[@number='1']")
    assert m1 is not None
    rhVoices = {n.findtext("voice") for n in m1.findall("note") if n.findtext("staff") == "1"}
    assert {"1", "2", "3", "4"}.issubset(rhVoices), f"RH voices 3/4 missing in XML: {rhVoices}"

    # (b) 26-instrument orchestra: NO pitched instrument (especially #10 and #25!) may EVER receive MIDI channel 10!
    orchInsts = [_inst(f"inst_{i:02d}", f"Inst {i}", family="strings", midiProgram=41) for i in range(1, 27)]
    orchPreset = InstrumentationPreset(name="orch26", description="26 pitched instruments", instruments=orchInsts)
    gOrch = CandidateNoteGraph(presetName="orch26", durationSec=2.0, tempoBpm=120.0, notes=[])
    smapsOrch = _prepareScoreMaps(gOrch, orchPreset, divisions=24, cfg=ExportConfig())
    scOrch = ET.Element("score-partwise", version="4.0")
    plOrch = ET.SubElement(scOrch, "part-list")
    _writeMultipartEnsemble(scOrch, plOrch, gOrch, orchPreset, smapsOrch)

    channels = [int(el.text or "0") for el in plOrch.findall(".//midi-channel")]
    assert len(channels) == 26
    assert 10 not in channels, f"Pitched orchestra instrument hijacked GM Percussion MIDI channel 10: {channels}"


def test_fx167_2_ensemble_pedals_transpose_and_grand_staff_lh() -> None:
    """FX167.2: Ensemble emits pedals/<transpose>; grand-staff preserves LH dynamics/hairpins/expressions & auto treble clef."""
    # (a) Multipart ensemble with Clarinet in Bb (transposeSemitones=-2) + Piano Concerto 1-staff (keyboard)
    ensPreset = InstrumentationPreset(
        name="clarinet_piano",
        description="Clarinet in Bb + Piano",
        instruments=[
            _inst("clarinet_bb", "Clarinet in Bb", family="woodwinds", midiProgram=72, transposeSemitones=-2),
            _inst("piano", "Piano", family="keyboard", midiProgram=1),
        ],
    )
    gEns = CandidateNoteGraph(
        presetName="clarinet_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="clarinet_bb", midiPitch=60, onsetSec=0.0, offsetSec=1.0, velocity=80),
            NoteEvent(instrumentId="piano", midiPitch=48, onsetSec=0.0, offsetSec=2.0, velocity=80),
        ],
        pedals=[PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=2.0)],
    )
    smapsEns = _prepareScoreMaps(gEns, ensPreset, divisions=24, cfg=ExportConfig())
    scEns = ET.Element("score-partwise", version="4.0")
    plEns = ET.SubElement(scEns, "part-list")
    _writeMultipartEnsemble(scEns, plEns, gEns, ensPreset, smapsEns)

    p1 = scEns.find("part[@id='P1']")
    p2 = scEns.find("part[@id='P2']")
    assert p1 is not None and p2 is not None
    tr = p1.find("./measure[@number='1']/attributes/transpose")
    assert tr is not None and tr.findtext("chromatic") == "-2"
    assert p2.find(".//pedal[@type='start']") is not None

    # (b) Grand-staff piano: when RH is tacet in Bar 1, LH dynamics, hairpins, & expressions MUST be preserved;
    #     and when LH climbs high above bass clef (Bar 2 coda >= C4/G4/C5), LH switches to treble clef!
    presetPiano = loadPreset("solo_piano")
    gLh = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        notes=[
            # Bar 1: RH tacet, LH plays ff bass melody
            NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.0, offsetSec=1.0, velocity=100, dynamic="ff"),
            NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=1.0, offsetSec=2.0, velocity=100, dynamic="ff"),
            # Bar 2: LH climbs high (C4..E5) -> triggers auto treble-clef switch on staff 2
            NoteEvent(instrumentId="piano_lh", midiPitch=64, onsetSec=2.0, offsetSec=2.5, velocity=115, dynamic="fff"),
            NoteEvent(instrumentId="piano_lh", midiPitch=69, onsetSec=2.5, offsetSec=3.0, velocity=115, dynamic="fff"),
            NoteEvent(instrumentId="piano_lh", midiPitch=72, onsetSec=3.0, offsetSec=3.5, velocity=115, dynamic="fff"),
            NoteEvent(instrumentId="piano_lh", midiPitch=76, onsetSec=3.5, offsetSec=4.0, velocity=115, dynamic="fff"),
        ],
        hairpins=[HairpinEvent(instrumentId="piano_lh", wedgeType="crescendo", startSec=0.0, endSec=2.0)],
        expressions=[ExpressionEvent(instrumentId="piano_lh", measureNumber=1, text="pesante")],
    )
    smapsLh = _prepareScoreMaps(gLh, presetPiano, divisions=24, cfg=ExportConfig())
    scLh = ET.Element("score-partwise", version="4.0")
    plLh = ET.SubElement(scLh, "part-list")
    _writeGrandStaffPiano(scLh, plLh, gLh, presetPiano, smapsLh)
    m1Lh = scLh.find("./part/measure[@number='1']")
    m2Lh = scLh.find("./part/measure[@number='2']")
    assert m1Lh is not None and m2Lh is not None
    assert m1Lh.find(".//dynamics/ff") is not None, "LH dynamic dropped when RH is tacet!"
    assert m1Lh.find(".//wedge[@type='crescendo']") is not None, "LH hairpin dropped in grand-staff piano!"
    assert any((w.text or "").strip() == "pesante" for w in m1Lh.findall(".//words")), "LH expression dropped!"
    lhClefM2 = m2Lh.find("./attributes/clef[@number='2']")
    assert lhClefM2 is not None and lhClefM2.findtext("sign") == "G", "LH high register failed to switch to treble clef!"


def test_fx167_3_unique_slur_numbers_odd_eighths_guard_and_key_changes() -> None:
    """FX167.3: Unique slurNumber per voice, drift-free /8 hiddenTempo/Dyn, timeSigDen==0 guard, key changes & anacrusis tempoWords."""
    presetPiano = loadPreset("solo_piano")

    # (a) Unique slurNumber between RH voice 1 and RH voice 2 (no collision on number="1"!)
    gSlur = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=0.0, offsetSec=1.0, voice=1, articulation="legato"),
            NoteEvent(instrumentId="piano_rh", midiPitch=77, onsetSec=1.0, offsetSec=2.0, voice=1, articulation="legato"),
            NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=1.0, voice=2, articulation="legato"),
            NoteEvent(instrumentId="piano_rh", midiPitch=65, onsetSec=1.0, offsetSec=2.0, voice=2, articulation="legato"),
        ],
    )
    smapsSl = _prepareScoreMaps(gSlur, presetPiano, divisions=24, cfg=ExportConfig())
    scSl = ET.Element("score-partwise", version="4.0")
    _writeGrandStaffPiano(scSl, ET.SubElement(scSl, "part-list"), gSlur, presetPiano, smapsSl)
    v1Slurs = {s.attrib["number"] for n in scSl.findall(".//note") if n.findtext("voice") == "1" for s in n.findall(".//slur")}
    v2Slurs = {s.attrib["number"] for n in scSl.findall(".//note") if n.findtext("voice") == "2" for s in n.findall(".//slur")}
    assert v1Slurs and v2Slurs and v1Slurs.isdisjoint(v2Slurs), f"Voice 1 and Voice 2 collided on slurNumber: {v1Slurs} vs {v2Slurs}"

    # (b) Odd /8 meter (3/8: measureDivs=36, 1.5 quarter beats/bar): ZERO cumulative drift in hiddenTempoByMeasure!
    #     Beat 0 -> (bar 0, div 0), Beat 1 -> (bar 0, div 24), Beat 2 -> (bar 1, div 12), Beat 3 -> (bar 2, div 0)
    g38 = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=3.0,
        tempoBpm=120.0,
        timeSigNum=3,
        timeSigDen=8,
        beatTemposBpm=[100.0, 110.0, 120.0, 130.0],
        barLocalKeys={1: (0, "major"), 2: (2, "major")},
        tempoCurves=[TempoCurveEvent(label="rit.", startSec=0.0, endSec=1.0, startBpm=120.0, endBpm=100.0)],
    )
    smaps38 = _prepareScoreMaps(g38, presetPiano, divisions=24, cfg=ExportConfig())
    assert smaps38.hiddenTempoByMeasure[0].get(0) == 100.0
    assert smaps38.hiddenTempoByMeasure[0].get(24) == 110.0
    assert smaps38.hiddenTempoByMeasure[1].get(12) == 120.0
    assert smaps38.hiddenTempoByMeasure[2].get(0) == 130.0

    scKey = ET.Element("score-partwise", version="4.0")
    _writeGrandStaffPiano(scKey, ET.SubElement(scKey, "part-list"), g38, presetPiano, smaps38)
    m2Key = scKey.find("./part/measure[@number='2']/attributes/key/fifths")
    assert m2Key is not None and m2Key.text == "2"

    gBadDen = CandidateNoteGraph.model_construct(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=0,
        notes=[], quantizedSlots=[], beatTimesSec=[], hairpins=[], pedals=[], expressions=[],
        tempoChanges=[], tempoCurves=[], octaveShifts=[], formMarkers=[], beatTemposBpm=[], barLocalKeys={},
    )
    with pytest.raises(ValueError):
        _prepareScoreMaps(gBadDen, presetPiano, divisions=24, cfg=ExportConfig())


def test_rf2b4_44_45_68_eighth_beat_grid_and_transposing_written_key() -> None:
    """[RF2B4-44/45] 6/8 eighth-note grid computes exact 2 bars + Bar 2 tempo; transposing parts emit written <key> & keyFifths."""
    presetPiano = loadPreset("solo_piano")

    # RF2B4-44: 6/8 eighth-note beatTimesSec (13 timestamps = 12 eighth intervals = exactly 2 bars of 6/8 @ 120 quarter-BPM)
    g68 = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=3.0,
        tempoBpm=120.0,
        timeSigNum=6,
        timeSigDen=8,
        beatTimesSec=[0.25 * k for k in range(13)],
        beatTemposBpm=[110.0] * 6 + [125.0] * 6,
    )
    smaps68 = _prepareScoreMaps(g68, presetPiano, divisions=24, cfg=ExportConfig())
    assert smaps68.totalMeasures == 2
    assert smaps68.measureDivs == 72
    assert smaps68.hiddenTempoByMeasure.get(0) == {d: 110.0 for d in (0, 12, 24, 36, 48, 60)}
    assert smaps68.hiddenTempoByMeasure.get(1) == {d: 125.0 for d in (0, 12, 24, 36, 48, 60)}

    # RF2B4-45: Bb Clarinet (-2) & F Horn (-7) in concert C major (Bar 1) -> concert G major (Bar 2)
    ensPreset = InstrumentationPreset(
        name="winds",
        description="Bb Clarinet + F Horn",
        instruments=[
            _inst("clarinet_bb", "Clarinet in Bb", family="woodwinds", midiProgram=72, transposeSemitones=-2),
            _inst("horn_f", "Horn in F", family="brass", midiProgram=61, transposeSemitones=-7),
        ],
    )
    gTrans = CandidateNoteGraph(
        presetName="winds",
        durationSec=4.0,
        tempoBpm=120.0,
        keyFifths=0,
        keyMode="major",
        barLocalKeys={1: (0, "major"), 2: (1, "major")},
        notes=[
            NoteEvent(instrumentId="clarinet_bb", midiPitch=64, onsetSec=0.0, offsetSec=1.0),
            NoteEvent(instrumentId="horn_f", midiPitch=64, onsetSec=0.0, offsetSec=1.0),
        ],
    )
    smapsTr = _prepareScoreMaps(gTrans, ensPreset, divisions=24, cfg=ExportConfig())
    scTr = ET.Element("score-partwise", version="4.0")
    _writeMultipartEnsemble(scTr, ET.SubElement(scTr, "part-list"), gTrans, ensPreset, smapsTr)

    pClar = scTr.find("part[@id='P1']")
    pHorn = scTr.find("part[@id='P2']")
    assert pClar is not None and pHorn is not None
    assert pClar.findtext("./measure[@number='1']/attributes/key/fifths") == "2", (
        f"Bb Clarinet concert C must have written key fifths=2 (D major): {ET.tostring(pClar, 'unicode')}"
    )
    assert pClar.findtext("./measure[@number='2']/attributes/key/fifths") == "3", (
        f"Bb Clarinet concert G must have written key fifths=3 (A major): {ET.tostring(pClar, 'unicode')}"
    )
    assert pHorn.findtext("./measure[@number='1']/attributes/key/fifths") == "1", (
        f"F Horn concert C must have written key fifths=1 (G major): {ET.tostring(pHorn, 'unicode')}"
    )
    assert pHorn.findtext("./measure[@number='2']/attributes/key/fifths") == "2", (
        f"F Horn concert G must have written key fifths=2 (D major): {ET.tostring(pHorn, 'unicode')}"
    )
    # Concert E4 (64) -> written F#4 (66) in written D major (fifths=2) must NOT emit redundant <accidental>sharp</accidental>
    clarNote = pClar.find("./measure[@number='1']/note")
    assert clarNote is not None and clarNote.findtext("./pitch/step") == "F" and clarNote.findtext("./pitch/alter") == "1"
    assert clarNote.find("accidental") is None, f"Written F#4 in D major emitted redundant sharp: {ET.tostring(clarNote, 'unicode')}"

    # Enharmonic wrap check: concert F# major (+6) for Bb Clarinet (-2 -> +8 wraps to -4 Ab major in [-7..+7])
    gWrap = CandidateNoteGraph(presetName="winds", durationSec=2.0, tempoBpm=120.0, keyFifths=6, keyMode="major")
    smapsW = _prepareScoreMaps(gWrap, ensPreset, divisions=24, cfg=ExportConfig())
    scW = ET.Element("score-partwise", version="4.0")
    _writeMultipartEnsemble(scW, ET.SubElement(scW, "part-list"), gWrap, ensPreset, smapsW)
    clarWrapFifths = int(scW.findtext("./part[@id='P1']/measure[@number='1']/attributes/key/fifths") or "99")
    assert clarWrapFifths == -4, f"Enharmonic wrap failed for concert +6 Bb Clarinet: got {clarWrapFifths}"


def test_grand_staff_preserves_hidden_hairpin_print_object_and_dynamic_layout() -> None:
    """End-to-end grand-staff assembly emits print-object='no' on hidden hairpins without dynamic-wedge collision."""
    presetPiano = loadPreset("solo_piano")
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=1.0, velocity=64, dynamic="p"),
            NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.0, offsetSec=2.0, velocity=96, dynamic="f"),
            NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=2.0, velocity=70, dynamic="p"),
        ],
        hairpins=[
            HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=0.0, endSec=1.0, hidden=True),
            HairpinEvent(instrumentId="piano_rh", wedgeType="diminuendo", startSec=1.0, endSec=2.0, hidden=False),
        ],
    )
    smaps = _prepareScoreMaps(graph, presetPiano, divisions=24, cfg=ExportConfig())
    scoreEl = ET.Element("score-partwise", version="4.0")
    _writeGrandStaffPiano(scoreEl, ET.SubElement(scoreEl, "part-list"), graph, presetPiano, smaps)

    m1 = scoreEl.find("./part/measure[@number='1']")
    assert m1 is not None
    wedges = m1.findall(".//wedge")
    assert len(wedges) == 4
    assert wedges[0].attrib.get("type") == "crescendo" and wedges[0].attrib.get("print-object") == "no"
    assert wedges[1].attrib.get("type") == "stop" and wedges[1].attrib.get("print-object") == "no"
    assert wedges[2].attrib.get("type") == "diminuendo" and "print-object" not in wedges[2].attrib
    assert wedges[3].attrib.get("type") == "stop" and "print-object" not in wedges[3].attrib


def test_percussion_timpani_suppresses_key_signature_and_midpiece_modulations() -> None:
    """Percussion parts (e.g. Timpani) emit fifths=0 and suppress mid-piece key changes."""
    ensPreset = InstrumentationPreset(
        name="timp_vln",
        description="Violin + Timpani",
        instruments=[
            _inst("violin", "Violin", family="strings", midiProgram=41),
            _inst("timpani", "Timpani", family="percussion", midiProgram=48, clefSign="F", clefLine=4),
        ],
    )
    g = CandidateNoteGraph(
        presetName="timp_vln",
        durationSec=4.0,
        tempoBpm=120.0,
        keyFifths=4,
        keyMode="major",
        barLocalKeys={1: (4, "major"), 2: (6, "major")},
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=64, onsetSec=0.0, offsetSec=1.0),
            NoteEvent(instrumentId="violin", midiPitch=66, onsetSec=2.0, offsetSec=3.0),
            NoteEvent(instrumentId="timpani", midiPitch=40, onsetSec=0.0, offsetSec=1.0),
        ],
    )
    smaps = _prepareScoreMaps(g, ensPreset, divisions=24, cfg=ExportConfig())
    sc = ET.Element("score-partwise", version="4.0")
    _writeMultipartEnsemble(sc, ET.SubElement(sc, "part-list"), g, ensPreset, smaps)
    pVln = sc.find("part[@id='P1']")
    pTimp = sc.find("part[@id='P2']")
    assert pVln is not None and pTimp is not None
    assert pVln.findtext("./measure[@number='1']/attributes/key/fifths") == "4"
    assert pVln.findtext("./measure[@number='2']/attributes/key/fifths") == "6"
    assert pTimp.findtext("./measure[@number='1']/attributes/key/fifths") == "0"
    assert pTimp.find("./measure[@number='2']/attributes/key") is None


def test_solo_cello_bar1_respects_planned_treble_clef_and_returns_to_bass() -> None:
    """High-register cello Bar 1 starts in Treble clef (not hardcoded Bass) and switches back to Bass in Bar 2."""
    celloPreset = loadPreset("solo_cello")
    g = CandidateNoteGraph(
        presetName="solo_cello",
        durationSec=4.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="cello", midiPitch=72, onsetSec=0.0, offsetSec=0.5),
            NoteEvent(instrumentId="cello", midiPitch=74, onsetSec=0.5, offsetSec=1.0),
            NoteEvent(instrumentId="cello", midiPitch=76, onsetSec=1.0, offsetSec=1.5),
            NoteEvent(instrumentId="cello", midiPitch=79, onsetSec=1.5, offsetSec=2.0),
            NoteEvent(instrumentId="cello", midiPitch=36, onsetSec=2.0, offsetSec=3.0),
            NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=3.0, offsetSec=4.0),
        ],
    )
    smaps = _prepareScoreMaps(g, celloPreset, divisions=24, cfg=ExportConfig())
    sc = ET.Element("score-partwise", version="4.0")
    _writeMultipartEnsemble(sc, ET.SubElement(sc, "part-list"), g, celloPreset, smaps)
    m1Clef = sc.find("./part[@id='P1']/measure[@number='1']/attributes/clef")
    m2Clef = sc.find("./part[@id='P1']/measure[@number='2']/attributes/clef")
    assert m1Clef is not None and m1Clef.findtext("sign") == "G" and m1Clef.findtext("line") == "2"
    assert m2Clef is not None and m2Clef.findtext("sign") == "F" and m2Clef.findtext("line") == "4"


def _assertExactMeasureDurations(partEl: ET.Element, expectedDivsByMeasure: list[int]) -> None:
    measures = partEl.findall("measure")
    assert len(measures) == len(expectedDivsByMeasure), f"Expected {len(expectedDivsByMeasure)} bars, got {len(measures)}"
    for mEl, expDivs in zip(measures, expectedDivsByMeasure):
        voiceTotals: dict[str, int] = {}
        for noteEl in mEl.findall("note"):
            if noteEl.find("grace") is not None or noteEl.find("chord") is not None:
                continue
            v = noteEl.findtext("voice") or "1"
            dur = int(noteEl.findtext("duration") or "0")
            voiceTotals[v] = voiceTotals.get(v, 0) + dur
        assert voiceTotals, f"Measure {mEl.attrib['number']} has no voice durations"
        for v, tot in voiceTotals.items():
            assert tot == expDivs, f"Measure {mEl.attrib['number']} voice {v}: {tot} != {expDivs}"


def test_dynamic_time_signature_changes_grand_staff_and_ensemble_conservation() -> None:
    """Mid-piece 4/4 -> 6/4 -> 2/2 emits exact <time> changes, 0 duration mismatches, cross-bar ties, and hidden hairpins."""
    tsChanges = [
        TimeSigChangeEvent(measureNumber=2, timeSec=2.0, timeSigNum=6, timeSigDen=4),
        TimeSigChangeEvent(measureNumber=3, timeSec=5.0, timeSigNum=2, timeSigDen=2),
    ]
    beats = [0.5 * k for k in range(15)]  # 4 + 6 + 4 = 14 quarter beats (7.0s @ 120 BPM)
    pianoPreset = loadPreset("solo_piano")
    gPiano = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=7.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=beats,
        downbeatBeatIndices=[0, 4, 10],
        timeSigChanges=tsChanges,
        notes=[
            NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.0, offsetSec=1.5, dynamic="p"),
            NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=1.5, offsetSec=2.5, dynamic="mf"),
            NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=2.5, offsetSec=5.0, dynamic="f"),
            NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=5.0, offsetSec=7.0, dynamic="ff"),
            NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=2.0, dynamic="p"),
            NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=2.0, offsetSec=5.0, dynamic="f"),
            NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=5.0, offsetSec=7.0, dynamic="ff"),
        ],
        hairpins=[
            HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=2.0, endSec=4.5, hidden=True),
        ],
        pedals=[
            PedalEvent(ccNumber=64, pedalType="sustain", startSec=2.0, endSec=5.0),
        ],
    )
    gQuant, _ = quantizeGraphDp(gPiano, divisionsPerQuarter=24)
    smaps = _prepareScoreMaps(gQuant, pianoPreset, divisions=24, cfg=ExportConfig())
    sc = ET.Element("score-partwise", version="4.0")
    _writeGrandStaffPiano(sc, ET.SubElement(sc, "part-list"), gQuant, pianoPreset, smaps)
    p1 = sc.find("part[@id='P1']")
    assert p1 is not None
    _assertExactMeasureDurations(p1, [96, 144, 96])
    assert (p1.findtext("./measure[@number='1']/attributes/time/beats"), p1.findtext("./measure[@number='1']/attributes/time/beat-type")) == ("4", "4")
    assert (p1.findtext("./measure[@number='2']/attributes/time/beats"), p1.findtext("./measure[@number='2']/attributes/time/beat-type")) == ("6", "4")
    assert (p1.findtext("./measure[@number='3']/attributes/time/beats"), p1.findtext("./measure[@number='3']/attributes/time/beat-type")) == ("2", "2")
    assert p1.findtext("./measure[@number='2']/backup/duration") == "144"
    # Hidden hairpin inside the 6/4 measure remains intact with print-object="no"
    m2Wedges = p1.findall("./measure[@number='2']//wedge")
    assert any(w.attrib.get("type") == "crescendo" and w.attrib.get("print-object") == "no" for w in m2Wedges)
    assert any(w.attrib.get("type") == "stop" and w.attrib.get("print-object") == "no" for w in m2Wedges)

    # Ensemble path (solo cello) with identical mid-piece time signature changes
    celloPreset = loadPreset("solo_cello")
    gCello = CandidateNoteGraph(
        presetName="solo_cello",
        durationSec=7.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=beats,
        downbeatBeatIndices=[0, 4, 10],
        timeSigChanges=tsChanges,
        notes=[
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=2.0),
            NoteEvent(instrumentId="cello", midiPitch=55, onsetSec=2.0, offsetSec=5.0),
            NoteEvent(instrumentId="cello", midiPitch=60, onsetSec=5.0, offsetSec=7.0),
        ],
    )
    gCelloQ, _ = quantizeGraphDp(gCello, divisionsPerQuarter=24)
    smapsC = _prepareScoreMaps(gCelloQ, celloPreset, divisions=24, cfg=ExportConfig())
    scC = ET.Element("score-partwise", version="4.0")
    _writeMultipartEnsemble(scC, ET.SubElement(scC, "part-list"), gCelloQ, celloPreset, smapsC)
    pC = scC.find("part[@id='P1']")
    assert pC is not None
    _assertExactMeasureDurations(pC, [96, 144, 96])
    assert (pC.findtext("./measure[@number='2']/attributes/time/beats"), pC.findtext("./measure[@number='2']/attributes/time/beat-type")) == ("6", "4")
    assert (pC.findtext("./measure[@number='3']/attributes/time/beats"), pC.findtext("./measure[@number='3']/attributes/time/beat-type")) == ("2", "2")


def test_fix02_timpani_melodic_midi_vs_unpitched_drums_xml_and_noteheads() -> None:
    """Timpani uses melodic MIDI channel + <pitch>; unpitched Percussion uses ch 10 + <unpitched> + x noteheads."""
    symPreset = loadPreset("symphonic_orchestra_percussion")
    g = CandidateNoteGraph(
        presetName="symphonic_orchestra_percussion",
        durationSec=2.0,
        tempoBpm=120.0,
        keyFifths=3,
        keyMode="major",
        notes=[
            NoteEvent(instrumentId="timpani", midiPitch=45, onsetSec=0.0, offsetSec=1.0, articulation="legato"),
            NoteEvent(instrumentId="percussion", midiPitch=36, onsetSec=0.0, offsetSec=0.5, articulation="legato"),
            NoteEvent(instrumentId="percussion", midiPitch=42, onsetSec=0.0, offsetSec=0.5, articulation="legato"),
            NoteEvent(instrumentId="percussion", midiPitch=38, onsetSec=0.5, offsetSec=1.0, articulation="legato"),
            NoteEvent(instrumentId="percussion", midiPitch=49, onsetSec=1.0, offsetSec=1.5, articulation="legato"),
        ],
    )
    gQ, _ = quantizeGraphDp(g, divisionsPerQuarter=24)
    smaps = _prepareScoreMaps(gQ, symPreset, divisions=24, cfg=ExportConfig())
    sc = ET.Element("score-partwise", version="4.0")
    pl = ET.SubElement(sc, "part-list")
    _writeMultipartEnsemble(sc, pl, gQ, symPreset, smaps)

    timpIdx = next(i + 1 for i, inst in enumerate(symPreset.instruments) if inst.id == "timpani")
    percIdx = next(i + 1 for i, inst in enumerate(symPreset.instruments) if inst.id == "percussion")
    spTimp = pl.find(f"./score-part[@id='P{timpIdx}']")
    spPerc = pl.find(f"./score-part[@id='P{percIdx}']")
    assert spTimp is not None and spPerc is not None
    assert spTimp.findtext("./midi-instrument/midi-channel") != "10"
    assert spTimp.findtext("./midi-instrument/midi-program") == "48"
    assert spPerc.findtext("./midi-instrument/midi-channel") == "10"
    assert spPerc.findtext("./midi-instrument/midi-program") == "1"

    pTimp = sc.find(f"./part[@id='P{timpIdx}']")
    pPerc = sc.find(f"./part[@id='P{percIdx}']")
    assert pTimp is not None and pPerc is not None
    _assertExactMeasureDurations(pTimp, [96])
    _assertExactMeasureDurations(pPerc, [96])
    assert pTimp.find(".//pitch") is not None and pTimp.find(".//unpitched") is None
    assert pPerc.findtext("./measure[@number='1']/attributes/clef/sign") == "percussion"
    assert pPerc.find(".//pitch") is None
    assert pPerc.find(".//accidental") is None
    assert pPerc.find(".//slur") is None
    unpNotes = pPerc.findall(".//unpitched")
    assert len(unpNotes) == 4
    xHeads = [nh.text for nh in pPerc.findall(".//notehead")]
    assert xHeads.count("x") == 2


