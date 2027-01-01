from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from engine.Config import ExportConfig, SynthesisConfig, loadPreset
from engine.conductor.OrnamentPromoter import _tryBoundedGraceRescue, promoteHigherOrderOrnaments
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.synthesis.ArticulationFSM import applyArticulationFsm


def _soloPianoGraph(
    notes: list[NoteEvent],
    *,
    tempoBpm: float = 120.0,
    durationSec: float = 8.0,
    pedals: list[PedalEvent] | None = None,
    beatTimesSec: list[float] | None = None,
) -> CandidateNoteGraph:
    spb = 60.0 / tempoBpm
    bts = beatTimesSec if beatTimesSec is not None else [round(k * spb, 4) for k in range(int(round(durationSec / spb)) + 1)]
    counts: dict[str, int] = {"piano_rh": 0, "piano_lh": 0}
    for n in notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=durationSec,
        tempoBpm=tempoBpm,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=bts,
        downbeatBeatIndices=list(range(0, len(bts), 4)),
        notes=notes,
        notesPerInstrument=counts,
        pedals=pedals or [],
    )


def test_cp2a_arpeggiate_detection_pedal_overlap_and_bach_anti_fp() -> None:
    """Rolled wide/multi-stage chords promote to <arpeggiate/> without shifting Wave-4 onsetSec; Bach broken 16ths do NOT."""
    # 1. Wide 3-stage rolled chord under CC64 sustain (C2->G2->Ab3, span=20st, held by pedal) + narrow 3-stage roll
    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.000, offsetSec=0.047, velocity=72),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=0.030, offsetSec=0.075, velocity=75),
        NoteEvent(instrumentId="piano_lh", midiPitch=56, onsetSec=0.065, offsetSec=0.120, velocity=78),
        NoteEvent(instrumentId="piano_lh", midiPitch=40, onsetSec=2.000, offsetSec=2.500, velocity=75),
        NoteEvent(instrumentId="piano_lh", midiPitch=47, onsetSec=2.035, offsetSec=2.500, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=55, onsetSec=2.095, offsetSec=2.500, velocity=88),
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=2.600, offsetSec=3.100, velocity=82),
    ]
    pedals = [PedalEvent(ccNumber=64, startSec=0.0, endSec=0.95)]
    graph = _soloPianoGraph(notes, tempoBpm=120.0, durationSec=4.0, pedals=pedals)
    origOnsets = [n.onsetSec for n in graph.notes]

    promoted, ornaments = promoteHigherOrderOrnaments(graph)
    arps = [o for o in ornaments if o.ornamentType == "arpeggiate"]
    assert len(arps) == 2, f"Expected 2 arpeggiate chords (wide 3-stage + narrow 3-stage), got {arps}"
    assert all(o.direction == "up" for o in arps)
    assert [n.onsetSec for n in promoted.notes] == origOnsets, "Wave-4 OrnamentPromoter MUST NOT mutate NoteEvent.onsetSec!"

    # Quantize & export: rolled chords collapse onto single startDiv with <arpeggiate direction="up"/>
    preset = loadPreset("solo_piano")
    qGraph, _ = quantizeGraphDp(promoted)
    xmlPath = None
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        xmlPath = Path(td) / "arp.musicxml"
        writeMusicxmlScore(qGraph, preset, xmlPath, exportCfg=ExportConfig())
        root = ET.parse(xmlPath).getroot()
    arpEls = root.findall(".//notations/arpeggiate")
    assert len(arpEls) >= 5, f"Expected >=5 <arpeggiate/> noteheads (2+3), got {len(arpEls)}"
    assert all(a.attrib.get("direction") == "up" for a in arpEls)

    # 2. Anti-FP: Continuous Bach BWV 846 broken-chord 16th pattern (uniform 125ms IOI, Gamma_apex == 1.0) -> 0 arpeggiates
    bachPitches = [48, 52, 55, 60, 64, 55, 60, 64] * 4
    bachNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=round(i * 0.125, 4), offsetSec=round(i * 0.125 + 0.12, 4), velocity=70)
        for i, p in enumerate(bachPitches)
    ]
    bachGraph = _soloPianoGraph(bachNotes, tempoBpm=120.0, durationSec=4.0)
    _, bachOrns = promoteHigherOrderOrnaments(bachGraph)
    assert [o for o in bachOrns if o.ornamentType == "arpeggiate"] == [], f"False arpeggiate on Bach 16ths: {bachOrns}"

    # 3. Anti-FP: Natural pianist melody-lead voicing asynchrony (span <= 12st, top note 23ms early) -> 0 arpeggiates
    voicingNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.000, offsetSec=1.900, velocity=78),
        NoteEvent(instrumentId="piano_rh", midiPitch=55, onsetSec=1.023, offsetSec=1.900, velocity=68),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.023, offsetSec=1.900, velocity=70),
    ]
    _, vOrns = promoteHigherOrderOrnaments(_soloPianoGraph(voicingNotes, tempoBpm=60.0, durationSec=4.0))
    assert [o for o in vOrns if o.ornamentType == "arpeggiate"] == [], f"False arpeggiate on melody-lead chord: {vOrns}"

    # 4. Unpedaled wide 16-st 3-stage wrist-pivot roll (C2 -> G2 +35ms -> E3 +80ms) -> detected; 2-stage rejected!
    widePivot = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=1.000, offsetSec=1.050, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=1.035, offsetSec=1.085, velocity=86),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=1.080, offsetSec=1.135, velocity=90),
        NoteEvent(instrumentId="piano_lh", midiPitch=41, onsetSec=1.500, offsetSec=1.600, velocity=82),
    ]
    _, wpOrns = promoteHigherOrderOrnaments(_soloPianoGraph(widePivot, tempoBpm=120.0, durationSec=4.0))
    wpArps = [o for o in wpOrns if o.ornamentType == "arpeggiate"]
    assert len(wpArps) == 1 and wpArps[0].direction == "up" and len(wpArps[0].memberPitches) == 3


def test_cp2a_grace_detection_zero_forward_and_running_octave_anti_fp() -> None:
    """Stepwise acciaccatura & isolated bass octave pickup (B59 E1->E2) emit <grace/> with 0 <forward>; running octaves do NOT."""
    notes = [
        # Bar 1 Beat 1..4: anchor chord then isolated bass octave grace at Bar 2 Beat 1 (t=2.0 -> 2.30s, held 3.0s)
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.0, offsetSec=0.4, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=28, onsetSec=2.00, offsetSec=2.45, velocity=56),
        NoteEvent(instrumentId="piano_lh", midiPitch=40, onsetSec=2.30, offsetSec=5.20, velocity=52),
        # Stepwise 1-st acciaccatura on RH Bar 2 Beat 3 (t=3.00 -> 3.045s host held 0.8s)
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.5, velocity=75),
        NoteEvent(instrumentId="piano_rh", midiPitch=71, onsetSec=3.00, offsetSec=3.042, velocity=70),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=3.045, offsetSec=3.85, velocity=88),
    ]
    graph = _soloPianoGraph(notes, tempoBpm=120.0, durationSec=6.0)
    promoted, ornaments = promoteHigherOrderOrnaments(graph)
    graces = [o for o in ornaments if o.ornamentType in ("acciaccatura", "appoggiatura")]
    assert len(graces) == 2, f"Expected 2 graces (bass octave + stepwise), got {graces}"

    qGraph, _ = quantizeGraphDp(promoted)
    preset = loadPreset("solo_piano")
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        xmlPath = Path(td) / "grace.musicxml"
        writeMusicxmlScore(qGraph, preset, xmlPath, exportCfg=ExportConfig())
        root = ET.parse(xmlPath).getroot()
    assert len(root.findall(".//note/grace")) == 2, "Expected 2 <grace/> elements in exported MusicXML"
    assert root.findall(".//forward") == [], "Broken <forward> duration hole leaked after <grace/>!"

    # Anti-FP: Fast running LH octaves must NOT trigger grace notes
    runOcts = [
        NoteEvent(instrumentId="piano_lh", midiPitch=(33 if i % 2 == 0 else 45), onsetSec=round(i * 0.125, 4), offsetSec=round(i * 0.125 + 0.11, 4), velocity=90)
        for i in range(16)
    ]
    _, runOrns = promoteHigherOrderOrnaments(_soloPianoGraph(runOcts, tempoBpm=120.0, durationSec=4.0))
    assert [o for o in runOrns if o.ornamentType in ("acciaccatura", "appoggiatura")] == [], f"False grace on running octaves: {runOrns}"


def test_cp2a_cadenza_fioritura_bar95_zero_spill_divisions480_size_cue() -> None:
    """Young-Gen 27-note ascending scale packs inside Bar 5 (divisions=480, size='cue', 0 <cue/>, 0 spill to Bar 6); Old-Gen sextuplets immune."""
    notes: list[NoteEvent] = []
    # Bars 1..4 (t=0..8s): Old-Gen steady zig-zag sextuplets (24 notes/bar, turnRatio ~ 1.0)
    for barIdx in range(4):
        t0 = barIdx * 2.0
        for k in range(24):
            p = 72 + (6 if k % 2 == 0 else 0) + (k % 3)
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=round(t0 + k * (2.0 / 24.0), 4), offsetSec=round(t0 + (k + 0.9) * (2.0 / 24.0), 4), velocity=84))
            if k % 6 == 0:
                notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=round(t0 + k * (2.0 / 24.0), 4), offsetSec=round(t0 + k * (2.0 / 24.0) + 0.35, 4), velocity=88))
    # Bar 5 (t=8..10s): Young-Gen lightning ascending scale (27 sequential attacks, 45st span, monotonic!)
    t5 = 8.0
    for k in range(27):
        on = round(t5 + k * (1.92 / 27.0), 4)
        pLh = 33 + min(45, int(round(k * 45 / 26)))
        pRh = min(92, pLh + 12)
        notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=pLh, onsetSec=on, offsetSec=round(on + 0.06, 4), velocity=92))
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=pRh, onsetSec=on, offsetSec=round(on + 0.06, 4), velocity=95))
    # Bar 6 (t=10..12s): Final 2-note cadence chord (A5 + A6)
    notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=81, onsetSec=10.0, offsetSec=10.4, velocity=105))
    notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=10.0, offsetSec=10.4, velocity=110))

    graph = _soloPianoGraph(notes, tempoBpm=120.0, durationSec=12.0)
    promoted, ornaments = promoteHigherOrderOrnaments(graph)
    cads = [o for o in ornaments if o.ornamentType == "cadenza_fioritura"]
    assert {o.barNumber for o in cads} == {5}, f"Expected cadenza_fioritura ONLY on Bar 5 (Old-Gen B1..4 immune), got {cads}"

    qGraph, _ = quantizeGraphDp(promoted)
    preset = loadPreset("solo_piano")
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        xmlPath = Path(td) / "cadenza.musicxml"
        writeMusicxmlScore(qGraph, preset, xmlPath, exportCfg=ExportConfig())
        root = ET.parse(xmlPath).getroot()
    m5 = root.find(".//measure[@number='5']")
    m6 = root.find(".//measure[@number='6']")
    assert m5 is not None and m6 is not None
    div5 = int(m5.findtext("./attributes/divisions") or "0")
    assert div5 > 24 and div5 % 24 == 0 and (4 * div5) % 27 == 0, f"Bar 5 divisions={div5} not exact LCM multiple for 27 groups"
    assert m6.findtext("./attributes/divisions") == "24", "Bar after cadenza must restore divisions=24"
    assert m5.findall(".//cue") == [], "NEVER emit <cue/> (mutes MS4 playback); use <type size='cue'>!"
    cueTyped = [t for t in m5.findall(".//note/type") if t.attrib.get("size") == "cue"]
    assert len(cueTyped) >= 27, f"Expected >=27 sounding cue-sized notes in Bar 5, got {len(cueTyped)}"
    for v in ("1", "5"):
        durs5 = [int(n.findtext("duration") or "0") for n in m5.findall("note") if n.findtext("voice") == v and n.find("chord") is None and n.find("grace") is None]
        dur6 = sum(int(n.findtext("duration") or "0") for n in m6.findall("note") if n.findtext("voice") == v and n.find("chord") is None and n.find("grace") is None)
        assert sum(durs5) == 4 * div5, f"Bar 5 voice {v} duration {sum(durs5)} != {4 * div5}"
        assert len(set(durs5)) == 1, f"Bar 5 voice {v} emitted mixed cadenza durations: {set(durs5)}"
        assert dur6 == 96, f"Bar 6 voice {v} duration {dur6} != 96"
    # Zero spill into Bar 6!
    b6Pitched = [n for n in m6.findall("note") if n.find("pitch") is not None]
    assert len(b6Pitched) == 2, f"Bar 5 cadenza spilled into Bar 6: found {len(b6Pitched)} pitched notes in Bar 6!"


def test_cp2a_ornament_notes_bypass_articulation_fsm() -> None:
    """Ornament-owned notes bypass ArticulationFSM staccato/legato tagging."""
    arpNotes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.00, offsetSec=0.10, velocity=80, ornamentId="orn_arp_1"),
        NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.04, offsetSec=0.12, velocity=82, ornamentId="orn_arp_1"),
    ]
    artOut = applyArticulationFsm(arpNotes, tempoBpm=120.0, synthCfg=SynthesisConfig())
    assert all(n.articulation == "none" for n in artOut), f"ArticulationFSM overwrote ornament-owned notes: {artOut}"


def test_wide_arpeggiate_leak_filter_cadenza_threshold_and_running_stream_guard() -> None:
    """Wide 3-note roll promotes, weak leak rejected, 26-cluster cadenza promotes (25 immune), running stream not arp."""
    spb100 = 60.0 / 100.0
    bts100 = [k * spb100 for k in range(9)]
    wide3 = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=1.20, offsetSec=1.29, velocity=86),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=1.30, offsetSec=1.39, velocity=88),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=1.395, offsetSec=1.52, velocity=90),
        NoteEvent(instrumentId="piano_lh", midiPitch=41, onsetSec=2.40, offsetSec=2.90, velocity=82),
    ]
    gWide = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.8, tempoBpm=100.0, beatTimesSec=bts100,
        downbeatBeatIndices=[0, 4, 8], notes=wide3,
    )
    _, ornsWide = promoteHigherOrderOrnaments(gWide)
    arpsWide = [o for o in ornsWide if o.ornamentType == "arpeggiate"]
    assert len(arpsWide) == 1 and len(arpsWide[0].memberPitches) == 3

    leak3 = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=1.20, offsetSec=1.35, velocity=96),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=1.23, offsetSec=1.38, velocity=94),
        NoteEvent(instrumentId="piano_lh", midiPitch=58, onsetSec=1.34, offsetSec=1.38, velocity=50),
        NoteEvent(instrumentId="piano_lh", midiPitch=41, onsetSec=2.40, offsetSec=2.90, velocity=82),
    ]
    _, ornsLeak = promoteHigherOrderOrnaments(gWide.model_copy(update={"notes": leak3}))
    assert [o for o in ornsLeak if o.ornamentType == "arpeggiate"] == []

    bts = [k * 0.5 for k in range(13)]
    notes25 = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36 + k, onsetSec=round(k * (1.94 / 25.0), 4), offsetSec=round(k * (1.94 / 25.0) + 0.06, 4), velocity=84)
        for k in range(25)
    ]
    notes26 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=52 + int(round(k * 36 / 25.0)), onsetSec=round(2.0 + k * (1.94 / 26.0), 4), offsetSec=round(2.0 + k * (1.94 / 26.0) + 0.06, 4), velocity=94)
        for k in range(26)
    ] + [
        NoteEvent(instrumentId="piano_lh", midiPitch=36 + int(round(k * 36 / 23.0)), onsetSec=round(2.0 + k * (1.94 / 24.0), 4), offsetSec=round(2.0 + k * (1.94 / 24.0) + 0.06, 4), velocity=90)
        for k in range(24)
    ]
    notesEnd = [
        NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=4.0, offsetSec=4.4, velocity=106),
        NoteEvent(instrumentId="piano_lh", midiPitch=81, onsetSec=4.0, offsetSec=4.4, velocity=104),
    ]
    gCad = CandidateNoteGraph(
        presetName="solo_piano", durationSec=6.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        beatTimesSec=bts, downbeatBeatIndices=[0, 4, 8, 12], notes=notes25 + notes26 + notesEnd,
    )
    _, ornsCad = promoteHigherOrderOrnaments(gCad)
    assert {o.barNumber for o in ornsCad if o.ornamentType == "cadenza_fioritura"} == {2}

    spb = 0.48
    btsRoll = [k * spb for k in range(9)]
    runNotes: list[NoteEvent] = []
    for bi in range(8):
        tB = bi * spb
        pitches = [55, 60, 71, 64, 67, 72] if bi == 2 else [57, 64, 60, 69, 64, 72]
        offsets = [0.000, 0.058, 0.116, 0.260, 0.340, 0.420] if bi == 2 else [k * (spb / 6.0) for k in range(6)]
        for p, off in zip(pitches, offsets):
            runNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=round(tB + off, 4), offsetSec=round(tB + off + 0.09, 4), velocity=82))
    gRun = CandidateNoteGraph(
        presetName="solo_piano", durationSec=8 * spb, tempoBpm=60.0 / spb, beatTimesSec=btsRoll,
        downbeatBeatIndices=[0, 4, 8], notes=runNotes, pedals=[PedalEvent(ccNumber=64, startSec=0.0, endSec=4.0)],
    )
    _, ornsRun = promoteHigherOrderOrnaments(gRun)
    assert [o for o in ornsRun if o.ornamentType == "arpeggiate"] == []

    rollNotes: list[NoteEvent] = []
    for bi in range(4):
        tB = bi * spb
        rollNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=36 + bi * 2, onsetSec=round(tB, 4), offsetSec=round(tB + 0.06, 4), velocity=86))
        rollNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=43 + bi * 2, onsetSec=round(tB + 0.035, 4), offsetSec=round(tB + 0.095, 4), velocity=86))
        rollNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=52 + bi * 2, onsetSec=round(tB + 0.075, 4), offsetSec=round(tB + 0.140, 4), velocity=90))
    gRolls = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4 * spb + 0.5, tempoBpm=60.0 / spb, beatTimesSec=btsRoll[:5],
        downbeatBeatIndices=[0, 4], notes=rollNotes, pedals=[PedalEvent(ccNumber=64, startSec=0.0, endSec=2.5)],
    )
    _, rollOrns = promoteHigherOrderOrnaments(gRolls)
    assert len([o for o in rollOrns if o.ornamentType == "arpeggiate"]) == 4


def test_steady_sextuplet_companion_blocks_false_cadenza_and_wide_two_stage_roll_promotes() -> None:
    # 1. Steady RH zig-zag sextuplets over 4 PCs while LH surges above midiPitch 55 must NOT promote to free cadenza
    cadNotes: list[NoteEvent] = []
    rhCycle = [72, 79, 76, 79, 74, 79]
    for barIdx in range(4):
        t0 = barIdx * 2.0
        for k in range(24):
            # Include expressive concert rubato jitter so companion check does not require metronome-flat IOI
            jitter = 0.018 if (k % 2 == 1) else 0.0
            t = round(t0 + k * (2.0 / 24.0) + jitter, 4)
            cadNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=rhCycle[k % 6], onsetSec=t, offsetSec=t + 0.07, velocity=82))
        if barIdx != 2:
            for b in range(4):
                tb = round(t0 + b * 0.5, 4)
                cadNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=tb, offsetSec=tb + 0.35, velocity=86))
        else:
            for k in range(30):
                t = round(t0 + k * (1.92 / 30.0), 4)
                # Monotonic sweeping LH scale (turnRatio=0) underneath steady RH sextuplets must NOT trigger cadenza
                cadNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=45 + k, onsetSec=t, offsetSec=t + 0.05, velocity=84))
    _, cadOrns = promoteHigherOrderOrnaments(_soloPianoGraph(cadNotes, tempoBpm=120.0, durationSec=8.0))
    assert [o for o in cadOrns if o.ornamentType == "cadenza_fioritura"] == []

    # 2. Wide 2-stage 3-note upward roll (C2 -> {G2, E3}, span=16) promotes; 2-note stride jump (C2 -> E3) stays rejected
    rollNotes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=1.000, offsetSec=1.250, velocity=84),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=1.060, offsetSec=1.350, velocity=86),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=1.060, offsetSec=1.350, velocity=88),
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=2.500, offsetSec=2.750, velocity=84),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=2.560, offsetSec=2.850, velocity=86),
    ]
    _, rollOrns2 = promoteHigherOrderOrnaments(_soloPianoGraph(rollNotes, tempoBpm=120.0, durationSec=4.0))
    arps2 = [o for o in rollOrns2 if o.ornamentType == "arpeggiate"]
    assert len(arps2) == 1 and arps2[0].memberPitches == (36, 43, 52) and arps2[0].direction == "up"


def test_phase3_d2_detached_coda_chord_wide_24st_roll_grace_guard_and_archetype_filtering() -> None:
    """D2: Detached final coda chord survives last-bar cadenza, 24st upward roll promotes, fast-bar grace rescue gated, presets filter ornaments."""
    # 1. Stretched final Bar 2 [2.0..5.0s] contains 26-note scale [2.0..3.85s] + detached final A5+A6 chord at 4.30s
    codaNotes: list[NoteEvent] = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.8, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=1.8, velocity=80),
    ]
    for k in range(26):
        on = round(2.0 + k * (1.82 / 26.0), 4)
        codaNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=52 + int(round(k * 36 / 25.0)), onsetSec=on, offsetSec=on + 0.05, velocity=92))
        codaNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=36 + int(round(k * 36 / 25.0)), onsetSec=on, offsetSec=on + 0.05, velocity=90))
    codaNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=4.30, offsetSec=4.90, velocity=112))
    codaNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=81, onsetSec=4.30, offsetSec=4.90, velocity=108))
    gCoda = _soloPianoGraph(codaNotes, tempoBpm=120.0, durationSec=5.0, beatTimesSec=[k * 0.5 for k in range(9)])
    promCoda, ornsCoda = promoteHigherOrderOrnaments(gCoda, barBounds=[(1, 0.0, 2.0), (2, 2.0, 5.0)], preset=loadPreset("solo_piano"))
    cads = [o for o in ornsCoda if o.ornamentType == "cadenza_fioritura"]
    assert len(cads) == 2
    finalA5 = next(n for n in promCoda.notes if n.instrumentId == "piano_lh" and n.onsetSec == 4.30)
    finalA6 = next(n for n in promCoda.notes if n.instrumentId == "piano_rh" and n.onsetSec == 4.30)
    assert finalA5.ornamentId is None and finalA6.ornamentId is None

    # 2. Wide 24-semitone upward 3-stage LH roll (A1=33 -> E2=40 -> A3=57) promotes
    wide24 = [
        NoteEvent(instrumentId="piano_lh", midiPitch=33, onsetSec=1.00, offsetSec=1.08, velocity=86),
        NoteEvent(instrumentId="piano_lh", midiPitch=40, onsetSec=1.05, offsetSec=1.14, velocity=86),
        NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=1.10, offsetSec=1.22, velocity=90),
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=1.50, offsetSec=1.90, velocity=82),
    ]
    _, w24Orns = promoteHigherOrderOrnaments(_soloPianoGraph(wide24, tempoBpm=120.0, durationSec=4.0), preset=loadPreset("solo_piano"))
    assert len([o for o in w24Orns if o.ornamentType == "arpeggiate"]) == 1

    # 3. _tryBoundedGraceRescue rejects fast-accompaniment bar (barMedIoi=0.10) when prevIoi=0.18 < 0.22
    gN = NoteEvent(instrumentId="piano_lh", midiPitch=59, onsetSec=1.00, offsetSec=1.04, velocity=72)
    hN = [NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=1.045, offsetSec=1.24, velocity=84)]
    assert _tryBoundedGraceRescue(gN, hN, [0.82, 1.00, 1.045, 1.24], 1, spb=0.50, gBias=0.35, barMedIoi=0.10) is None

    # 4. Preset physics filtering: Horn blocks arpeggiate; Drums block Kick(36)->Snare(38) fake stepwise grace
    hornNotes = [
        NoteEvent(instrumentId="horn", midiPitch=48, onsetSec=1.00, offsetSec=1.40, velocity=85),
        NoteEvent(instrumentId="horn", midiPitch=55, onsetSec=1.04, offsetSec=1.40, velocity=85),
        NoteEvent(instrumentId="horn", midiPitch=64, onsetSec=1.08, offsetSec=1.40, velocity=88),
    ]
    gHorn = CandidateNoteGraph(presetName="solo_horn", durationSec=4.0, tempoBpm=120.0, notes=hornNotes)
    assert promoteHigherOrderOrnaments(gHorn, preset=loadPreset("solo_horn"))[1] == []

    drumNotes = [
        NoteEvent(instrumentId="drums", midiPitch=36, onsetSec=0.0, offsetSec=0.10, velocity=80),
        NoteEvent(instrumentId="drums", midiPitch=36, onsetSec=2.00, offsetSec=2.04, velocity=75),
        NoteEvent(instrumentId="drums", midiPitch=38, onsetSec=2.045, offsetSec=2.50, velocity=95),
    ]
    gDrums = CandidateNoteGraph(presetName="solo_drums", durationSec=4.0, tempoBpm=120.0, notes=drumNotes)
    assert promoteHigherOrderOrnaments(gDrums, preset=loadPreset("solo_drums"))[1] == []

    # 5. Fast wide 2-stage upward roll (span=16, tRoll=28ms >= 24ms) promotes to <arpeggiate/>
    fastWide2 = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=1.000, offsetSec=1.250, velocity=86),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=1.028, offsetSec=1.300, velocity=88),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=1.028, offsetSec=1.300, velocity=90),
    ]
    _, fwOrns = promoteHigherOrderOrnaments(_soloPianoGraph(fastWide2, tempoBpm=120.0, durationSec=4.0))
    assert len([o for o in fwOrns if o.ornamentType == "arpeggiate"]) == 1

    # 6. Near-bar-end detached final cadence chord (gap=0.19s after 20-note scale) detaches cleanly from last-bar cadenza
    nearEndNotes: list[NoteEvent] = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.8, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=1.8, velocity=80),
    ]
    for k in range(20):
        on = round(2.0 + k * 0.06, 4)
        nearEndNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=52 + k, onsetSec=on, offsetSec=on + 0.05, velocity=90))
        nearEndNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=36 + k, onsetSec=on, offsetSec=on + 0.05, velocity=88))
    nearEndNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=81, onsetSec=3.75, offsetSec=4.10, velocity=110))
    nearEndNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=3.75, offsetSec=4.10, velocity=112))
    nearEndNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=69, onsetSec=3.75, offsetSec=4.10, velocity=108))
    nearEndNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=81, onsetSec=3.75, offsetSec=4.10, velocity=108))
    gNear = _soloPianoGraph(nearEndNotes, tempoBpm=120.0, durationSec=4.2, beatTimesSec=[k * 0.5 for k in range(9)])
    promNear, _ = promoteHigherOrderOrnaments(gNear, barBounds=[(1, 0.0, 2.0), (2, 2.0, 4.2)], preset=loadPreset("solo_piano"))
    endChords = [n for n in promNear.notes if n.onsetSec == 3.75]
    assert len(endChords) == 4 and all(n.ornamentId is None for n in endChords)


def test_neural_eh4_wide_unison_cadenza_scale_promotes_under_26_notes() -> None:
    """Dual-hand 20-note 3-octave monotonic unison scale promotes to cadenza_fioritura via E-H4 sweep gate."""
    notes: list[NoteEvent] = []
    for barIdx in range(2):
        t0 = barIdx * 2.0
        for b in range(4):
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=t0 + b * 0.5, offsetSec=t0 + b * 0.5 + 0.4, velocity=80))
            notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=t0 + b * 0.5, offsetSec=t0 + b * 0.5 + 0.4, velocity=82))
    # Bar 3: 20-note ascending 3-octave unison scale (36 semitones, 0 turns) + detached final A6/A5 chord in Bar 4
    for k in range(20):
        on = round(4.0 + k * (1.88 / 20.0), 4)
        pLh = 33 + int(round(k * 36 / 19.0))
        notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=pLh, onsetSec=on, offsetSec=round(on + 0.07, 4), velocity=94))
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=pLh + 12, onsetSec=on, offsetSec=round(on + 0.07, 4), velocity=96))
    notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=81, onsetSec=6.0, offsetSec=6.5, velocity=110))
    notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=6.0, offsetSec=6.5, velocity=112))
    gScale = _soloPianoGraph(notes, tempoBpm=120.0, durationSec=8.0)
    _, orns = promoteHigherOrderOrnaments(gScale, preset=loadPreset("solo_piano"))
    cads = [o for o in orns if o.ornamentType == "cadenza_fioritura"]
    assert {o.barNumber for o in cads} == {3} and {o.instrumentId for o in cads} == {"piano_rh", "piano_lh"}
