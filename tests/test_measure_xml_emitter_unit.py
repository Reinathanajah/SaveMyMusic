from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from engine.export.MeasureXMLEmitter import _emitVoiceMeasure


def _ev(
    start: int,
    end: int,
    pitch: int,
    *,
    tStop: bool = False,
    tStart: bool = False,
    dyn: str = "mf",
    art: str = "none",
    vel: int = 80,
    isRed: bool = False,
):
    return (start, end, pitch, tStop, tStart, dyn, art, vel, isRed)


def test_fx166_1_empty_voice_measure_preserves_hidden_dyn_rubato_fermata_and_spanners() -> None:
    """FX166.1: _emitEmptyVoiceMeasure preserves hiddenBeatDynamics, intra-bar rubato, fermata, and chronological spanners."""
    mEl = ET.Element("measure", number="3")
    activeWedge = [True]
    lastSoundTempo: list[float | None] = [None]
    lastPlaybackDyn: list[str | None] = [None]
    slurState = [True]

    _emitVoiceMeasure(
        mEl,
        events=[],
        measureDivs=96,
        voice=1,
        divisions=24,
        slurState=slurState,
        wedgeStarts={48: ("crescendo", False)},
        wedgeStops={24: False},
        activeWedgeState=activeWedge,
        pedalEvents={24: ["start"], 72: ["stop"]},
        fermataEnd=True,
        staffNum=1,
        hiddenBeatTempos={0: 60.0, 24: 75.0, 48: 90.0, 72: 110.0},
        lastSoundTempo=lastSoundTempo,
        hiddenBeatDynamics={0: "pp", 48: "f"},
        lastPlaybackDyn=lastPlaybackDyn,
        fallbackMeasureBpm=60.0,
    )

    # (a) Hidden dynamics preserved on empty measure (pp and f emitted)
    hidDyns = [
        next(iter(d)).tag
        for d in mEl.findall(".//direction/direction-type/dynamics")
        if d.attrib.get("print-object") == "no"
    ]
    assert len(hidDyns) >= 1, f"Empty voice measure dropped 100% of hiddenBeatDynamics: {ET.tostring(mEl, 'unicode')}"

    # (b) Intra-measure rubato preserved (>= 2 distinct <sound tempo=...> values, not collapsed into 1 average!)
    tempos = [float(s.attrib["tempo"]) for s in mEl.findall(".//sound") if "tempo" in s.attrib]
    assert len(set(tempos)) >= 2, f"Empty measure crushed intra-bar rubato into single tempo: {tempos}"

    # (c) Fermata preserved on rest
    assert mEl.find(".//notations/fermata") is not None, "Empty measure dropped Grand Pause fermata!"

    # (d) Wedge order chronological: stop@24 MUST come BEFORE crescendo@48 (never inverted!)
    wTypes = [w.attrib["type"] for w in mEl.findall(".//wedge")]
    assert wTypes == ["stop", "crescendo"], f"Empty measure inverted wedge order: {wTypes}"

    # (e) Pedals at distinct timestamps (start@24, stop@72) MUST NOT cancel each other out to []
    pTypes = [p.attrib["type"] for p in mEl.findall(".//pedal")]
    assert pTypes == ["start", "stop"], f"Multi-timestamp sweep erased pedal start@24/stop@72: {pTypes}"

    # (f) Open slur entering an empty rest measure must NEVER attach <slur type='stop'/> to <rest/> (RF2B4-42)
    assert mEl.find(".//notations/slur[@type='stop']") is None, "Illegal <slur type='stop'/> attached to <note><rest/>"
    assert slurState[0] is False

    # (g) Measure duration conservation strictly 96 divs
    totDur = sum(int(n.findtext("duration") or "0") for n in mEl.findall("note"))
    assert totDur == 96, f"Empty measure duration conservation broken: {totDur} != 96"


def test_fx166_2_wedge_order_pedal_8va_sweep_and_no_dur_inflation() -> None:
    """FX166.2: Chronological wedge stop/start on tied bars, per-timestamp pedal/8va, no max(3,...) inflation or <3 drop."""
    # (a) All-tied measure (seenUntied stays False) with crescendo@0 and stop@72 MUST emit crescendo BEFORE stop!
    mTie = ET.Element("measure", number="2")
    activeWedge = [False]
    _emitVoiceMeasure(
        mTie,
        events=[_ev(0, 96, 60, tStop=True, tStart=False)],
        measureDivs=96,
        voice=1,
        divisions=24,
        wedgeStarts={0: ("crescendo", False)},
        wedgeStops={72: False},
        activeWedgeState=activeWedge,
        pedalEvents={24: ["start"], 72: ["stop"]},
        octaveEvents={24: ["down"], 72: ["stop"]},
        staffNum=1,
    )
    wTypes = [w.attrib["type"] for w in mTie.findall(".//wedge")]
    assert wTypes == ["crescendo", "stop"], f"Tied measure inverted/teleported wedge order: {wTypes}"
    assert activeWedge[0] is False, "Wedge left open after stop!"

    # Pedals at distinct timestamps 24 and 72 inside a whole-note bar must NOT erase each other
    pTypes = [p.attrib["type"] for p in mTie.findall(".//pedal")]
    assert pTypes == ["start", "stop"], f"Whole-note measure erased start@24/stop@72 pedals: {pTypes}"
    oTypes = [o.attrib["type"] for o in mTie.findall(".//octave-shift")]
    assert oTypes == ["down", "stop"], f"Whole-note measure corrupted octave-shift events: {oTypes}"

    # (b) No max(3, ...) duration inflation (1-2 div gap must NOT push next note into fake chord or overflow)
    #     AND no silent drop of valid < 3 div note at end of measure (94..96)
    mShort = ET.Element("measure", number="1")
    shortEvents = [
        _ev(0, 2, 60),    # 2 divs (< 3!)
        _ev(2, 24, 62),   # starts at div 2 -> must NOT be pushed to div 3 or merged into chord!
        _ev(24, 94, 64),  # 70 divs
        _ev(94, 96, 67),  # 2 divs at measure end -> must NOT be silently dropped!
    ]
    _emitVoiceMeasure(mShort, events=shortEvents, measureDivs=96, voice=1, divisions=24, staffNum=1)
    notes = mShort.findall("note")
    assert all(n.find("chord") is None for n in notes), "max(3,...) inflation merged sequential notes into fake chord!"
    pitches = [
        n.findtext("./pitch/step")
        for n in notes
        if n.find("pitch") is not None and not any(t.attrib.get("type") == "stop" for t in n.findall("tie"))
    ]
    assert pitches == ["C", "D", "E", "G"], f"Short <3 div notes dropped or corrupted: {pitches}"
    totDur = sum(int(n.findtext("duration") or "0") for n in notes if n.find("chord") is None)
    assert totDur == 96, f"Short-note measure duration conservation broken: {totDur} != 96"


def test_fx166_3_red_vs_black_safety_slur_tie_no_mutation_and_guards() -> None:
    """FX166.3: Red notes never overwrite black notes or steal slurs, slur stops on final tie chunk, no staccato on tie start, no mutation, guard <=0."""
    # (a) Red note longer than black note at SAME pitch & onset MUST NOT overwrite the real black note!
    mRed = ET.Element("measure", number="1")
    origEvents = [
        _ev(0, 48, 64, isRed=True, art="none"),      # advisory red (longer!)
        _ev(0, 24, 64, isRed=False, art="legato"),   # real black note
        _ev(24, 48, 67, isRed=True, art="none"),     # advisory red right before rest
    ]
    snapshot = list(origEvents)
    slurState = [False]
    _emitVoiceMeasure(
        mRed, events=origEvents, measureDivs=96, voice=1, divisions=24, slurState=slurState, staffNum=1
    )
    # Caller's events list must NOT be mutated in-place
    assert origEvents == snapshot, "Caller's events list was mutated in-place!"

    pitchedNotes = [n for n in mRed.findall("note") if n.find("pitch") is not None]
    assert pitchedNotes[0].attrib.get("color") is None, "Advisory red note overwrote real black note at same pitch!"
    # Red note at div 24..48 must NOT receive a slur stop (Track-A/B slur symmetry)
    for n in pitchedNotes:
        if n.attrib.get("color") == "#CC0000":
            assert n.find(".//notations/slur") is None, f"Advisory red note received illegal slur: {ET.tostring(n, 'unicode')}"

    # (b) Slur stop on a multi-chunk tied note (dur=60 -> 48+12) MUST sit on the FINAL chunk (not chunk 0!)
    #     AND staccato MUST NOT be attached to the first chunk of a tied note!
    mTieSlur = ET.Element("measure", number="2")
    slurOpen = [True]
    _emitVoiceMeasure(
        mTieSlur,
        events=[_ev(0, 60, 60, art="none"), _ev(60, 96, 62, art="staccato", tStart=True)],
        measureDivs=96,
        voice=1,
        divisions=24,
        slurState=slurOpen,
        staffNum=1,
    )
    cChunks = [n for n in mTieSlur.findall("note") if n.findtext("./pitch/step") == "C"]
    assert len(cChunks) >= 2, "Expected 60-div note to decompose into >= 2 tied chunks"
    assert cChunks[0].find(".//notations/slur[@type='stop']") is None, "Slur stop placed prematurely on chunk 0 of tied note!"
    assert cChunks[-1].find(".//notations/slur[@type='stop']") is not None, "Slur stop missing on final chunk of tied note!"

    dChunks = [n for n in mTieSlur.findall("note") if n.findtext("./pitch/step") == "D"]
    assert all(n.find(".//notations/articulations/staccato") is None for n in dChunks if any(t.attrib.get("type") == "start" for t in n.findall("tie"))), (
        "Staccato attached to tied-start chunk!"
    )

    # (c) Open slur entering a bar that starts with a rest must NEVER attach <slur type='stop'/> to <rest/> (RF2B4-42)
    mLeadRest = ET.Element("measure", number="3")
    slurLead = [True]
    _emitVoiceMeasure(
        mLeadRest,
        events=[_ev(24, 96, 60)],
        measureDivs=96,
        voice=1,
        divisions=24,
        slurState=slurLead,
        staffNum=1,
    )
    firstNote = mLeadRest.find("note")
    assert firstNote is not None and firstNote.find("rest") is not None
    assert firstNote.find(".//notations/slur[@type='stop']") is None, "Illegal <slur type='stop'/> attached to leading <rest/>!"
    assert slurLead[0] is False

    # (d) Guard measureDivs <= 0 and divisions <= 0 fail-loud ValueError
    with pytest.raises(ValueError):
        _emitVoiceMeasure(ET.Element("measure"), [], measureDivs=0, voice=1, divisions=24)
    with pytest.raises(ValueError):
        _emitVoiceMeasure(ET.Element("measure"), [], measureDivs=96, voice=1, divisions=0)


def test_rf2b4_42_43_no_rest_slur_stop_red_bar_boundary_and_empty_tuplet_rest(tmp_path) -> None:
    """[RF2B4-42/43] Red note at Bar 2 div 0 closes Bar 1 slur cleanly (0 floating/unclosed) & div=8 empty rest keeps <time-modification>."""
    from engine.Config import loadPreset
    from engine.export.MusicXMLWriter import writeMusicxmlScore
    from engine.Schema import CandidateNoteGraph, QuantizedSlot
    from tests.test_s09_5b_engraving_urtext_dynamics import _auditVoiceScopedSlurs

    # RF2B4-42: Bar 1 black legato notes; Bar 2 div 0 has ONLY an advisory red note followed by rest -> Bar 1 MUST close slur!
    gSlurRed = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        quantizedSlots=[
            QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=0, endDiv=48, gridName="1/16", voice=1, articulation="legato"),
            QuantizedSlot(instrumentId="piano_rh", midiPitch=62, startDiv=48, endDiv=96, gridName="1/16", voice=1, articulation="legato"),
            QuantizedSlot(instrumentId="piano_rh", midiPitch=64, startDiv=96, endDiv=120, gridName="1/16", voice=1, isAdvisoryRedNote=True),
        ],
    )
    outXml = writeMusicxmlScore(gSlurRed, loadPreset("solo_piano"), tmp_path / "red_bar_slur.musicxml", editorialUrtext=True)
    starts, floating, unclosed, orphanStops = _auditVoiceScopedSlurs(outXml)
    assert starts == 1 and floating == 0 and unclosed == 0 and orphanStops == 0, (
        f"Red note at Bar 2 div 0 broke slur closure: {(starts, floating, unclosed, orphanStops)}"
    )
    root = ET.parse(outXml).getroot()
    m1Stops = root.findall("./part/measure[@number='1']//notations/slur[@type='stop']")
    assert len(m1Stops) == 1, "Slur did not close at end of Bar 1 before Bar 2 red-only measure!"
    for nEl in root.findall(".//note"):
        if nEl.find("rest") is not None:
            assert nEl.find(".//notations/slur") is None, "Slur tag attached to <rest/>!"

    # RF2B4-43: Empty voice measure split at div=8 (triplet boundary) must keep <time-modification> on div=8 rest!
    mEmptyTrip = ET.Element("measure", number="2")
    _emitVoiceMeasure(
        mEmptyTrip, events=[], measureDivs=96, voice=1, divisions=24,
        wedgeStops={8: False}, staffNum=2,
    )
    rests = mEmptyTrip.findall("note")
    assert sum(int(r.findtext("duration") or "0") for r in rests) == 96
    div8Rests = [r for r in rests if int(r.findtext("duration") or "0") == 8]
    assert len(div8Rests) >= 1, f"Expected div=8 rest chunk: {ET.tostring(mEmptyTrip, 'unicode')}"
    for r8 in div8Rests:
        tm = r8.find("time-modification")
        assert tm is not None and tm.findtext("actual-notes") == "3" and tm.findtext("normal-notes") == "2", (
            f"div=8 rest lost <time-modification>: {ET.tostring(r8, 'unicode')}"
        )
    tups = [t.attrib["type"] for t in mEmptyTrip.findall(".//tuplet")]
    assert tups == ["start", "stop"], f"Unbalanced tuplet marks on empty measure rest: {tups}"


def test_rf2b4_59_mid_note_and_empty_bar_pedals_emit_negative_offset_and_whole_rest() -> None:
    """[RF2B4-59] Mid-note/tail pedals emit negative <offset> (0 stacked) & empty bar pedals keep whole-measure rest."""
    # (a) Half-note [0..48] with pedal start@24 and stop@48 -> start@24 gets <offset>-24</offset>, stop@48 has no offset
    mMid = ET.Element("measure", number="94")
    _emitVoiceMeasure(
        mMid,
        events=[_ev(0, 48, 45), _ev(48, 96, 52)],
        measureDivs=96,
        voice=5,
        divisions=24,
        pedalEvents={24: ["start"], 48: ["stop"]},
        staffNum=2,
    )
    pedDirs = [d for d in mMid.findall("direction") if d.find(".//pedal") is not None]
    assert len(pedDirs) == 2
    assert pedDirs[0].findtext("offset") == "-24", f"Mid-note start@24 missing <offset>-24: {ET.tostring(pedDirs[0], 'unicode')}"
    assert pedDirs[1].find("offset") is None

    # (b) Whole-note [0..96] with pedal start@24 and stop@72 flushed at measure end (curCursorDiv=96)
    mTail = ET.Element("measure", number="58")
    _emitVoiceMeasure(
        mTail,
        events=[_ev(0, 96, 45)],
        measureDivs=96,
        voice=5,
        divisions=24,
        pedalEvents={24: ["start"], 72: ["stop"]},
        staffNum=2,
    )
    tailDirs = [d for d in mTail.findall("direction") if d.find(".//pedal") is not None]
    assert [d.findtext("offset") for d in tailDirs] == ["-72", "-24"], (
        f"End-of-measure flushed pedals lacked distinct negative offsets: {[ET.tostring(d, 'unicode') for d in tailDirs]}"
    )

    # (c) Empty measure with ONLY pedals & una-corda stays a single whole-measure rest with negative <offset>
    mEmpty = ET.Element("measure", number="1")
    _emitVoiceMeasure(
        mEmpty,
        events=[],
        measureDivs=96,
        voice=5,
        divisions=24,
        pedalEvents={24: ["start"], 72: ["stop"]},
        unaCordaEvents={24: ["una corda"]},
        staffNum=2,
    )
    rests = mEmpty.findall("note")
    assert len(rests) == 1 and rests[0].find("rest[@measure='yes']") is not None, (
        f"Empty measure with pedals/una-corda shattered whole-measure rest into {len(rests)} rests"
    )
    emptyPedOffsets = [d.findtext("offset") for d in mEmpty.findall("direction") if d.find(".//pedal") is not None]
    emptyUnaOffsets = [d.findtext("offset") for d in mEmpty.findall("direction") if d.find(".//words") is not None]
    assert emptyPedOffsets == ["-72", "-24"]
    assert emptyUnaOffsets == ["-72"]


def test_b5_11_fermata_bar_boundary_tre_corde_zero_negative_offset() -> None:
    """[B5-11] Fermata bar final chord (48..96) with boundary tre corde emits NO negative <offset> (0 ms shift) and 0 post-barline hidDyn."""
    mFerm = ET.Element("measure", number="4")
    _emitVoiceMeasure(
        mFerm,
        events=[_ev(0, 48, 45), _ev(48, 96, 52)],
        measureDivs=96,
        voice=5,
        divisions=24,
        unaCordaEvents={90: ["tre corde"]},
        fermataEnd=True,
        staffNum=2,
    )
    treDirs = [d for d in mFerm.findall("direction") if d.findtext(".//words") == "tre corde"]
    assert len(treDirs) == 1
    assert treDirs[0].find("offset") is None, (
        f"Fermata bar emitted negative <offset> on tre corde: {ET.tostring(treDirs[0], 'unicode')}"
    )

    mWedgeEnd = ET.Element("measure", number="7")
    activeWedge = [False]
    lastPlaybackDyn: list[str | None] = [None]
    _emitVoiceMeasure(
        mWedgeEnd,
        events=[_ev(0, 48, 64, dyn="mf"), _ev(48, 96, 67, dyn="mf")],
        measureDivs=96,
        voice=1,
        divisions=24,
        wedgeStarts={48: ("diminuendo", False)},
        wedgeStops={96: False},
        activeWedgeState=activeWedge,
        hiddenBeatDynamics={0: "f"},
        lastPlaybackDyn=lastPlaybackDyn,
        staffNum=1,
    )
    endHidDyns = [
        d for d in list(mWedgeEnd)[-2:]
        if d.tag == "direction" and d.find(".//dynamics[@print-object='no']") is not None
    ]
    assert not endHidDyns, f"Bogus post-barline hidden dynamic emitted at @96 after wedge stop: {ET.tostring(mWedgeEnd, 'unicode')}"


def test_cp3a_zero_gap_touching_transient_fz_fp_and_tie_slur_clash() -> None:
    """[CP3A R-06b + N5 + E7] 0-div touching wedge order, transient fz/fp non-mutation, and 0 tie_slur_clash on multi-chunk legato."""
    mTouch = ET.Element("measure", number="5")
    dynState: list[str | None] = ["mf"]
    lastPlaybackDyn: list[str | None] = ["mf"]
    activeWedge = [False]
    _emitVoiceMeasure(
        mTouch,
        events=[_ev(0, 24, 60, dyn="mf"), _ev(24, 48, 62, dyn="mf"), _ev(48, 72, 64, dyn="f"), _ev(72, 96, 62, dyn="f")],
        measureDivs=96,
        voice=1,
        divisions=24,
        dynState=dynState,
        wedgeStarts={0: ("crescendo", True), 48: ("diminuendo", True)},
        wedgeStops={48: True, 96: True},
        activeWedgeState=activeWedge,
        hiddenBeatDynamics={0: "mf", 48: "ff", 72: "mf"},
        lastPlaybackDyn=lastPlaybackDyn,
        transientDyns={24: "fz", 72: "fp"},
        staffNum=1,
    )
    seqKinds: list[str] = []
    for ch in mTouch:
        if ch.tag == "direction":
            w = ch.find("./direction-type/wedge")
            d = ch.find("./direction-type/dynamics")
            if w is not None:
                seqKinds.append(f"w:{w.attrib['type']}")
            elif d is not None:
                seqKinds.append(f"d:{next(iter(d)).tag}")
    assert seqKinds.index("w:stop") < seqKinds.index("w:diminuendo"), f"0-div touching wedge order inverted: {seqKinds}"
    assert "d:fz" in seqKinds and "d:fp" in seqKinds, f"Transient fz/fp missing from MusicXML: {seqKinds}"
    assert dynState[0] == "f", f"Transient fp/fz corrupted dynState: {dynState}"
    assert lastPlaybackDyn[0] in ("f", "ff", "mf"), f"Transient fp/fz corrupted lastPlaybackDyn: {lastPlaybackDyn}"
    assert activeWedge[0] is False

    # E7:tie_slur_clash fix: multi-chunk legato note [0..60] (48+12) starting a slur MUST NOT collide with tie="start" on chunk 0
    mClash = ET.Element("measure", number="92")
    slurState = [False]
    _emitVoiceMeasure(
        mClash,
        events=[_ev(0, 60, 54, art="legato"), _ev(60, 96, 53, art="none")],
        measureDivs=96,
        voice=1,
        divisions=24,
        slurState=slurState,
        staffNum=1,
    )
    fSharpChunks = [n for n in mClash.findall("note") if n.findtext("./pitch/step") == "F" and n.findtext("./pitch/alter") == "1"]
    assert len(fSharpChunks) >= 2
    assert fSharpChunks[0].find(".//notations/slur[@type='start']") is None, (
        f"E7:tie_slur_clash on chunk 0 (tie=start + slur=start): {ET.tostring(fSharpChunks[0], 'unicode')}"
    )
    assert fSharpChunks[-1].find(".//notations/slur[@type='start']") is not None, (
        f"Slur start missing on final tie chunk: {ET.tostring(fSharpChunks[-1], 'unicode')}"
    )
    eNote = [n for n in mClash.findall("note") if n.findtext("./pitch/step") == "F" and n.find("pitch/alter") is None][0]
    assert eNote.find(".//notations/slur[@type='stop']") is not None
    assert slurState[0] is False


def test_cp3b_no_sound_tempo_on_trailing_rests_in_pitched_measure() -> None:
    """[CP3B E5b] Trailing rests after final pitched chord (e.g. Bar 96) must NOT emit bare <sound tempo>."""
    mTrail = ET.Element("measure", number="96")
    lastTempo: list[float | None] = [105.0]
    _emitVoiceMeasure(
        mTrail,
        events=[_ev(0, 12, 81), _ev(12, 24, 93)],
        measureDivs=96,
        voice=1,
        divisions=24,
        hiddenBeatTempos={0: 105.0, 24: 116.23, 48: 121.29, 72: 121.29},
        lastSoundTempo=lastTempo,
        staffNum=1,
    )
    tempos = [float(s.attrib["tempo"]) for s in mTrail.findall("sound") if "tempo" in s.attrib]
    assert all(abs(t - 116.23) > 0.1 and abs(t - 121.29) > 0.1 for t in tempos), (
        f"Trailing rests emitted phantom <sound tempo>: {tempos}"
    )


