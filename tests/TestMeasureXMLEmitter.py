"""Unit tests for lean `MeasureXMLEmitter` (`_emitVoiceMeasure` 8-tuple events, slurs, wedges, pedals, rests)."""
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
):
    return (start, end, pitch, tStop, tStart, dyn, art, vel)


def test_empty_voice_measure_preserves_rubato_fermata_and_spanners() -> None:
    mEl = ET.Element("measure", number="3")
    activeWedge = [True]
    lastSoundTempo: list[float | None] = [None]
    slurState = [True]
    _emitVoiceMeasure(
        mEl, events=[], measureDivs=96, voice=1, divisions=24, slurState=slurState,
        wedgeStarts={48: ("crescendo", False)}, wedgeStops={24: False}, activeWedgeState=activeWedge,
        pedalEvents={24: ["start"], 72: ["stop"]}, fermataEnd=True, staffNum=1,
        hiddenBeatTempos={0: 60.0, 24: 75.0, 48: 90.0, 72: 110.0}, lastSoundTempo=lastSoundTempo,
        fallbackMeasureBpm=60.0,
    )
    tempos = [float(s.attrib["tempo"]) for s in mEl.findall(".//sound") if "tempo" in s.attrib]
    assert len(set(tempos)) >= 2
    assert mEl.find(".//notations/fermata") is not None
    assert [w.attrib["type"] for w in mEl.findall(".//wedge")] == ["stop", "crescendo"]
    assert [p.attrib["type"] for p in mEl.findall(".//pedal")] == ["start", "stop"]
    assert mEl.find(".//notations/slur[@type='stop']") is None and slurState[0] is False
    assert sum(int(n.findtext("duration") or "0") for n in mEl.findall("note")) == 96


def test_wedge_order_pedal_8va_sweep_and_short_notes() -> None:
    mTie = ET.Element("measure", number="2")
    activeWedge = [False]
    _emitVoiceMeasure(
        mTie, events=[_ev(0, 96, 60, tStop=True)], measureDivs=96, voice=1, divisions=24,
        wedgeStarts={0: ("crescendo", False)}, wedgeStops={72: False}, activeWedgeState=activeWedge,
        pedalEvents={24: ["start"], 72: ["stop"]}, octaveEvents={24: ["down"], 72: ["stop"]}, staffNum=1,
    )
    assert [w.attrib["type"] for w in mTie.findall(".//wedge")] == ["crescendo", "stop"]
    assert activeWedge[0] is False
    assert [p.attrib["type"] for p in mTie.findall(".//pedal")] == ["start", "stop"]
    assert [o.attrib["type"] for o in mTie.findall(".//octave-shift")] == ["down", "stop"]

    mShort = ET.Element("measure", number="1")
    shortEvents = [_ev(0, 2, 60), _ev(2, 24, 62), _ev(24, 94, 64), _ev(94, 96, 67)]
    _emitVoiceMeasure(mShort, events=shortEvents, measureDivs=96, voice=1, divisions=24, staffNum=1)
    notes = mShort.findall("note")
    assert all(n.find("chord") is None for n in notes)
    assert sum(int(n.findtext("duration") or "0") for n in notes) == 96


def test_slur_on_tied_chunk_no_rest_slur_no_mutation_and_guards() -> None:
    origEvents = [_ev(0, 60, 60), _ev(60, 96, 62, art="staccato", tStart=True)]
    snap = list(origEvents)
    mTieSlur = ET.Element("measure", number="2")
    _emitVoiceMeasure(mTieSlur, events=origEvents, measureDivs=96, voice=1, divisions=24, slurState=[True], staffNum=1)
    assert origEvents == snap
    cChunks = [n for n in mTieSlur.findall("note") if n.findtext("./pitch/step") == "C"]
    assert len(cChunks) >= 2 and cChunks[0].find(".//notations/slur[@type='stop']") is None
    assert cChunks[-1].find(".//notations/slur[@type='stop']") is not None
    dTieStarts = [n for n in mTieSlur.findall("note") if n.findtext("./pitch/step") == "D" and any(t.attrib.get("type") == "start" for t in n.findall("tie"))]
    assert all(n.find(".//notations/articulations/staccato") is None for n in dTieStarts)

    mLeadRest = ET.Element("measure", number="3")
    slurLead = [True]
    _emitVoiceMeasure(mLeadRest, events=[_ev(24, 96, 60)], measureDivs=96, voice=1, divisions=24, slurState=slurLead, staffNum=1)
    assert mLeadRest.find("note").find(".//notations/slur[@type='stop']") is None and slurLead[0] is False  # type: ignore[union-attr]

    with pytest.raises(ValueError):
        _emitVoiceMeasure(ET.Element("measure"), [], measureDivs=0, voice=1, divisions=24)
    with pytest.raises(ValueError):
        _emitVoiceMeasure(ET.Element("measure"), [], measureDivs=96, voice=1, divisions=0)


def test_hidden_hairpin_print_object_and_stop_dyn_start_order() -> None:
    """Hidden wedges emit print-object='no' and shared boundary emits stop -> dynamic -> start with zero overlap."""
    mEl = ET.Element("measure", number="1")
    activeWedge = [False]
    dynState: list[str | None] = [None]
    events = [_ev(0, 48, 60, dyn="p"), _ev(48, 96, 64, dyn="f")]
    _emitVoiceMeasure(
        mEl,
        events=events,
        measureDivs=96,
        voice=1,
        divisions=24,
        dynState=dynState,
        wedgeStarts={0: ("crescendo", True), 48: ("diminuendo", False)},
        wedgeStops={48: True, 96: False},
        activeWedgeState=activeWedge,
        staffNum=1,
        emitDynamics=True,
    )
    assert activeWedge[0] is False
    dirKinds: list[tuple[str, str | None]] = []
    for dEl in mEl.findall("direction"):
        wEl = dEl.find(".//wedge")
        if wEl is not None:
            dirKinds.append((f"wedge:{wEl.attrib['type']}", wEl.attrib.get("print-object")))
        dynEl = dEl.find(".//dynamics")
        if dynEl is not None and len(dynEl) > 0:
            dirKinds.append((f"dyn:{dynEl[0].tag}", dynEl.attrib.get("print-object")))
    assert dirKinds == [
        ("dyn:p", None),
        ("wedge:crescendo", "no"),
        ("wedge:stop", "no"),
        ("dyn:f", None),
        ("wedge:diminuendo", None),
        ("wedge:stop", None),
    ]


def test_interior_pedal_positive_offset_and_intermediate_dynamic_suppressed_inside_wedge() -> None:
    """Mid-note pedals use positive <offset> (zero negative offsets) and open wedges suppress intermediate dynamics."""
    mPed = ET.Element("measure", number="1")
    _emitVoiceMeasure(
        mPed,
        events=[_ev(0, 96, 48, dyn="p")],
        measureDivs=96,
        voice=1,
        divisions=24,
        pedalEvents={48: ["stop"]},
        staffNum=2,
    )
    pedDir = next(d for d in mPed.findall("direction") if d.find(".//pedal") is not None)
    assert int(pedDir.findtext("offset") or "0") == 48

    activeWedge = [False]
    dynState: list[str | None] = [None]
    m1 = ET.Element("measure", number="1")
    _emitVoiceMeasure(
        m1, events=[_ev(0, 96, 60, dyn="p")], measureDivs=96, voice=1, divisions=24,
        dynState=dynState, wedgeStarts={0: ("crescendo", False)}, activeWedgeState=activeWedge, staffNum=1,
    )
    m2 = ET.Element("measure", number="2")
    _emitVoiceMeasure(
        m2, events=[_ev(0, 96, 62, dyn="mp")], measureDivs=96, voice=1, divisions=24,
        dynState=dynState, activeWedgeState=activeWedge, staffNum=1,
    )
    m3 = ET.Element("measure", number="3")
    _emitVoiceMeasure(
        m3, events=[_ev(0, 96, 64, dyn="f")], measureDivs=96, voice=1, divisions=24,
        dynState=dynState, wedgeStops={0: False}, activeWedgeState=activeWedge, staffNum=1,
    )
    assert m1.find(".//dynamics/p") is not None
    assert m2.find(".//dynamics") is None
    assert m3.find(".//wedge[@type='stop']") is not None and m3.find(".//dynamics/f") is not None
    assert activeWedge[0] is False and dynState[0] == "f"


def test_hidden_beat_dynamics_and_hidden_tempos_emit_cleanly_without_wedge_overlap() -> None:
    """Hidden beat dynamics (`print-object='no'`) emit on transitions, never inside open wedges or duplicating visible marks."""
    mEl = ET.Element("measure", number="1")
    activeWedge = [False]
    dynState: list[str | None] = [None]
    lastPlaybackDyn: list[str | None] = [None]
    lastSoundTempo: list[float | None] = [None]
    events = [
        _ev(0, 24, 60, dyn="mf", vel=72),
        _ev(24, 48, 62, dyn="mf", vel=88),
        _ev(48, 72, 64, dyn="mf", vel=102),
        _ev(72, 96, 67, dyn="mf", vel=110),
    ]
    _emitVoiceMeasure(
        mEl,
        events=events,
        measureDivs=96,
        voice=1,
        divisions=24,
        dynState=dynState,
        activeWedgeState=activeWedge,
        wedgeStarts={48: ("crescendo", True)},
        wedgeStops={72: True},
        hiddenBeatTempos={0: 98.0, 24: 101.5, 48: 104.0, 72: 107.0},
        lastSoundTempo=lastSoundTempo,
        hiddenBeatDynamics={0: "mf", 24: "f", 48: "f", 72: "ff"},
        lastPlaybackDyn=lastPlaybackDyn,
        emitNoteVelocity=True,
        staffNum=1,
    )
    hiddenDyns = [d[0].tag for d in mEl.findall(".//dynamics[@print-object='no']") if len(d) > 0]
    visibleDyns = [d[0].tag for d in mEl.findall(".//dynamics") if d.attrib.get("print-object") != "no" and len(d) > 0]
    tempos = [float(s.attrib["tempo"]) for s in mEl.findall("sound") if "tempo" in s.attrib]
    noteDyns = [n.attrib["dynamics"] for n in mEl.findall("note") if "dynamics" in n.attrib]
    assert visibleDyns == ["mf"]
    assert hiddenDyns == ["f", "ff"], f"Expected hidden dynamics f (beat 2) and ff (beat 4 after wedge stop), got {hiddenDyns}"
    assert len(tempos) == 4
    assert len(noteDyns) == 4

    # A hidden beat dynamic strictly inside an open wedge must be superseded, NOT flushed late when the wedge stops.
    mWedgeFlush = ET.Element("measure", number="2")
    _emitVoiceMeasure(
        mWedgeFlush,
        events=[_ev(0, 24, 60, dyn="ff"), _ev(24, 42, 62, dyn="ff"), _ev(42, 48, 64, dyn="ff"), _ev(48, 72, 65, dyn="ff")],
        measureDivs=72,
        voice=1,
        timeSigNum=3,
        timeSigDen=4,
        divisions=24,
        dynState=[None],
        activeWedgeState=[False],
        wedgeStarts={0: ("crescendo", False)},
        wedgeStops={42: False},
        hiddenBeatDynamics={0: "ff", 24: "f", 48: "ff"},
        lastPlaybackDyn=[None],
        staffNum=1,
    )
    staleHidden = [d[0].tag for d in mWedgeFlush.findall(".//dynamics[@print-object='no']") if len(d) > 0]
    assert staleHidden == [], f"Stale inside-wedge hidden dynamic leaked onto wedge stop: {staleHidden}"


def test_microtone_alter_emits_quarter_tone_accidental_tie_preservation_and_natural_cancel() -> None:
    """Quarter-tone alter emits MusicXML 4.0 <alter>0.5</alter> + quarter-sharp, preserves across ties, and cancels cleanly."""
    mEl = ET.Element("measure", number="1")
    _emitVoiceMeasure(
        mEl,
        events=[_ev(0, 60, 60), _ev(60, 96, 60)],
        measureDivs=96,
        voice=1,
        divisions=24,
        microtoneMap={(0, 60): 0.5},
        staffNum=1,
    )
    notes = mEl.findall("note")
    assert len(notes) >= 3
    firstChunk, tiedChunk, cancelNote = notes[0], notes[1], notes[-1]
    assert firstChunk.findtext("./pitch/alter") == "0.5"
    assert firstChunk.findtext("accidental") == "quarter-sharp"
    assert tiedChunk.findtext("./pitch/alter") == "0.5"
    assert tiedChunk.findtext("accidental") is None
    assert cancelNote.findtext("./pitch/alter") is None
    assert cancelNote.findtext("accidental") == "natural"
