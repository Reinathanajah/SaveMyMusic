from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from engine.conductor.OrnamentPromoter import promoteHigherOrderOrnaments
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import ExportConfig, loadPreset
from engine.evaluation.EngravingForensicGate import evaluateEngravingForensics
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.structure.BeatDPTracker import _solve4stateBarPhaseDp
from engine.structure.BeatTracker import _shiftBeatsForPickupDownbeat


def _makeGraph(
    notes: list[NoteEvent],
    *,
    tempoBpm: float,
    timeSigNum: int = 4,
    timeSigDen: int = 4,
    durationSec: float,
    pedals: list[PedalEvent] | None = None,
    beatTimesSec: list[float] | None = None,
    downbeatBeatIndices: list[int] | None = None,
) -> CandidateNoteGraph:
    spb = 60.0 / tempoBpm
    bts = beatTimesSec if beatTimesSec is not None else [round(k * spb, 4) for k in range(int(round(durationSec / spb)) + 1)]
    dbs = downbeatBeatIndices if downbeatBeatIndices is not None else list(range(0, len(bts), timeSigNum))
    counts: dict[str, int] = {"piano_rh": 0, "piano_lh": 0}
    for n in notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=durationSec,
        tempoBpm=tempoBpm,
        timeSigNum=timeSigNum,
        timeSigDen=timeSigDen,
        beatTimesSec=bts,
        downbeatBeatIndices=dbs,
        notes=notes,
        notesPerInstrument=counts,
        pedals=pedals or [],
    )


def _exportAndAuditXml(graph: CandidateNoteGraph, tmpPath: Path, filename: str) -> tuple[ET.Element, int, int]:
    qGraph, _ = quantizeGraphDp(graph)
    xmlPath = tmpPath / filename
    writeMusicxmlScore(qGraph, loadPreset("solo_piano"), xmlPath, exportCfg=ExportConfig())
    forensic = evaluateEngravingForensics(xmlPath)
    root = ET.parse(xmlPath).getroot()
    openPedals = 0
    for ped in root.findall(".//direction-type/pedal"):
        pType = ped.attrib.get("type", "")
        if pType == "start":
            openPedals += 1
        elif pType == "stop":
            openPedals = max(0, openPedals - 1)
    return root, forensic.durErr, openPedals


@pytest.mark.parametrize("tempoBpm", [60.0, 140.0])
def test_w3_01_anacrusis_pickup_aligns_across_tempos_and_preserves_non_pickup(tempoBpm: float) -> None:
    """[W3-01] Anacrusis 2/4 pickup aligns cleanly across tempos while non-pickup 4/4 (incl. RH-solo intro) stays unshifted."""
    from engine.structure.PickupAndCadenzaHelpers import detectAnacrusisPickupDownbeats

    fps = 100
    spb = 60.0 / tempoBpm
    nBeats = 32
    t0 = 1.35 * spb
    beats = [round(t0 + k * spb, 4) for k in range(nBeats)]
    beats[0] = round(beats[1] - 1.18 * spb, 4)
    nFrames = int(round((beats[-1] + 2.0) * fps))
    envDeep = np.zeros(nFrames, dtype=np.float64)
    envBass = np.full(nFrames, 0.15, dtype=np.float64)
    envHarm = np.full(nFrames, 0.25, dtype=np.float64)
    for k in range(nBeats):
        f = int(round(beats[k] * fps))
        if k % 2 == 1:
            envDeep[max(0, f - 1) : min(nFrames, f + 2)] = 1.25
            envBass[max(0, f - 1) : min(nFrames, f + 2)] = 1.90
            envHarm[max(0, f - 1) : min(nFrames, f + 2)] = 0.90
        else:
            envBass[max(0, f - 1) : min(nFrames, f + 2)] = 0.30

    wrongDbs = list(range(0, 24, 2)) + list(range(25, nBeats, 2))
    fixedDbs = detectAnacrusisPickupDownbeats(
        beats, wrongDbs, [24], envDeep, envBass, envHarm, stepPeriod=2, fps=fps,
    )
    assert fixedDbs[0] == 1, f"Expected anacrusis downbeat at beat 1 (not absorbed at 0), got {fixedDbs[:6]}"
    assert all((fixedDbs[i + 1] - fixedDbs[i]) == 2 for i in range(len(fixedDbs) - 1)), (
        f"Non-uniform bar jump remained after pickup alignment: {fixedDbs}"
    )

    shiftedBeats, shiftedDbs, shiftedRb = _shiftBeatsForPickupDownbeat(beats, fixedDbs, [24], 2)
    assert len(shiftedBeats) == len(beats) + 1, "Pickup with stretched dt0 must still prepend 1 lead beat via median dt"
    assert shiftedDbs[0] == 0 and shiftedDbs[1] == 2
    assert shiftedRb == [25]
    assert shiftedBeats[2] == pytest.approx(beats[1], abs=1e-4)

    nBeats4 = 48
    beats4 = [round(1.5 * spb + k * spb, 4) for k in range(nBeats4)]
    nFrames4 = int(round((beats4[-1] + 2.0) * fps))
    kissinDeep = np.zeros(nFrames4, dtype=np.float64)
    kissinBass = np.full(nFrames4, 0.20, dtype=np.float64)
    kissinHarm = np.full(nFrames4, 0.30, dtype=np.float64)
    for k in range(8, nBeats4, 4):
        f = int(round(beats4[k] * fps))
        kissinDeep[max(0, f - 1) : min(nFrames4, f + 2)] = 1.40
        kissinBass[max(0, f - 1) : min(nFrames4, f + 2)] = 2.00
        kissinHarm[max(0, f - 1) : min(nFrames4, f + 2)] = 1.00
    dbs4 = list(range(0, nBeats4, 4))
    kissinOut = detectAnacrusisPickupDownbeats(
        beats4, dbs4, [], kissinDeep, kissinBass, kissinHarm, stepPeriod=4, fps=fps,
    )
    assert kissinOut == dbs4, f"Non-pickup 4/4 with 2-bar RH-solo intro shifted falsely: {kissinOut[:6]}"

    yujaDeep = kissinDeep.copy()
    yujaBass = kissinBass.copy()
    f0 = int(round(beats4[0] * fps))
    yujaDeep[max(0, f0 - 1) : min(nFrames4, f0 + 2)] = 2.80
    yujaBass[max(0, f0 - 1) : min(nFrames4, f0 + 2)] = 2.80
    yujaOut = detectAnacrusisPickupDownbeats(
        beats4, dbs4, [], yujaDeep, yujaBass, kissinHarm, stepPeriod=4, fps=fps,
    )
    assert yujaOut == dbs4, f"Non-pickup 4/4 with strong Beat-1 bass shifted falsely: {yujaOut[:6]}"


def test_w3_01_beat_dp_tracker_does_not_force_anacrusis_to_phase_zero() -> None:
    """[W3-01] BeatDPTracker suppresses D4[0,0] tie-breaker on bassless opening anacrusis followed by strong beat-1 downbeat."""
    from engine.structure.PickupAndCadenzaHelpers import isOpeningAnacrusisPulse

    tau = 25.0
    nDp = 250
    obs = np.zeros(nDp, dtype=np.float64)
    tau50 = np.full(nDp, tau, dtype=np.float64)
    segDb100 = np.zeros(nDp * 2, dtype=np.float64)
    for k in range(10):
        f = int(round(k * tau))
        if f < nDp:
            obs[f] = 1.6
            if k % 2 == 1:
                segDb100[2 * f] = 2.6
    assert isOpeningAnacrusisPulse(segDb100, tau50, nPhases=2, decim=2) is True
    frames = _solve4stateBarPhaseDp(obs, tau50, segDb100, tightness=24.0, downbeatWeight=1.0, beatsPerBar=2, decim=2)
    assert 0 in frames and 25 in frames and 50 in frames

    segDbDownbeat0 = segDb100.copy()
    segDbDownbeat0[0] = 2.6
    assert isOpeningAnacrusisPulse(segDbDownbeat0, tau50, nPhases=2, decim=2) is False


@pytest.mark.parametrize("tempoBpm", [60.0, 140.0])
def test_w3_02_dt_based_pedaled_acciaccatura_vs_uniform_fast_run(tempoBpm: float, tmp_path: Path) -> None:
    """[W3-02] Pedaled acciaccatura (dt=35ms, gDur=140ms) promotes cleanly; uniform 4x16th run & louder pre-note are rejected."""
    spb = 60.0 / tempoBpm
    tBar2 = 4.0 * spb
    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.0, offsetSec=0.8 * spb, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=tBar2, offsetSec=tBar2 + 0.140, velocity=74),
        NoteEvent(instrumentId="piano_lh", midiPitch=53, onsetSec=tBar2 + 0.035, offsetSec=tBar2 + 0.195, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.2 * spb, velocity=75),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=tBar2 + 2.0 * spb, offsetSec=tBar2 + 2.0 * spb + 0.250, velocity=70),
        NoteEvent(instrumentId="piano_rh", midiPitch=77, onsetSec=tBar2 + 2.0 * spb + 0.015, offsetSec=tBar2 + 2.0 * spb + 0.300, velocity=72),
    ]
    g = _makeGraph(notes, tempoBpm=tempoBpm, durationSec=8.0 * spb)
    promoted, orns = promoteHigherOrderOrnaments(g)
    graces = [o for o in orns if o.ornamentType in ("acciaccatura", "appoggiatura")]
    assert len(graces) == 2, f"Expected 2 pedaled dt-based acciaccaturas at {tempoBpm} BPM, got {graces}"
    assert all(o.slash for o in graces), f"Expected slashed acciaccaturas for dt<=35ms: {graces}"

    root, durErr, _ = _exportAndAuditXml(promoted, tmp_path, f"grace_{int(tempoBpm)}.musicxml")
    assert durErr == 0
    assert len(root.findall(".//note/grace[@slash='yes']")) == 2
    assert root.findall(".//forward") == []

    stepSec = min(0.075, 0.25 * spb)
    runPitches = [60, 62, 64, 65, 67, 69, 71, 72]
    runNotes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=p,
            onsetSec=round(tBar2 + k * stepSec, 4),
            offsetSec=round(tBar2 + k * stepSec + 0.140, 4),
            velocity=78,
        )
        for k, p in enumerate(runPitches)
    ]
    _, runOrns = promoteHigherOrderOrnaments(_makeGraph(runNotes, tempoBpm=tempoBpm, durationSec=8.0 * spb))
    assert [o for o in runOrns if o.ornamentType in ("acciaccatura", "appoggiatura")] == [], (
        f"Uniform fast run falsely promoted to grace notes at {tempoBpm} BPM: {runOrns}"
    )

    loudGraceNotes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.0, offsetSec=0.8 * spb, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=tBar2, offsetSec=tBar2 + 0.140, velocity=96),
        NoteEvent(instrumentId="piano_lh", midiPitch=53, onsetSec=tBar2 + 0.035, offsetSec=tBar2 + 0.250, velocity=78),
    ]
    _, loudOrns = promoteHigherOrderOrnaments(_makeGraph(loudGraceNotes, tempoBpm=tempoBpm, durationSec=8.0 * spb))
    assert [o for o in loudOrns if o.ornamentType in ("acciaccatura", "appoggiatura")] == [], (
        f"Overly loud pre-note (gVel > hVel + 12) falsely promoted: {loudOrns}"
    )


def test_w3_03_non_monotone_and_alternating_hand_free_cadenza_and_flourish(tmp_path: Path) -> None:
    """[W3-03] Non-monotone solo cadenza, alternating-hand coda cadenza (w/ clef switch & EOF pedal flush), and 8-note flourish promote cleanly."""
    spb = 0.50
    barSec = 2.0 * spb
    notes: list[NoteEvent] = []
    for b in range(6):
        t0 = b * barSec
        for k in range(4):
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=72 + (k % 3) * 2, onsetSec=round(t0 + k * 0.25, 4), offsetSec=round(t0 + k * 0.25 + 0.18, 4), velocity=78))
        for k in range(2):
            notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=40 + k * 7, onsetSec=round(t0 + k * 0.50, 4), offsetSec=round(t0 + k * 0.50 + 0.35, 4), velocity=82))

    # Bars 7..10 (indices 6..9): 4-bar non-monotone zigzag solo RH free cadenza (18 notes/bar, turnRatio > 0.50, 0 LH bass)
    # Bar 7 also holds a 1-chord companion LH anchor (Volodos B125 topology) which must emit 1 clean half-note chord, 0 rests!
    notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=64, onsetSec=round(6 * barSec, 4), offsetSec=round(6 * barSec + 0.50, 4), velocity=82))
    notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=68, onsetSec=round(6 * barSec + 0.004, 4), offsetSec=round(6 * barSec + 0.50, 4), velocity=82))
    for bOff in range(4):
        t0 = (6 + bOff) * barSec
        baseP = 88 - bOff * 6
        for k in range(18):
            p = baseP - (k // 3) * 2 + (4 if k % 2 == 0 else -1)
            on = round(t0 + k * (barSec / 18.0), 4)
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=on, offsetSec=round(on + 0.05, 4), velocity=84))

    # Bars 11..12: regular metrical transition with 8-note flourish on Bar 12 Beat 1 -> landing chord on Beat 2
    t10 = 10 * barSec
    for k in range(4):
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=74 + k, onsetSec=round(t10 + k * 0.25, 4), offsetSec=round(t10 + k * 0.25 + 0.18, 4), velocity=80))
    notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=t10, offsetSec=t10 + 0.40, velocity=85))
    t11 = 11 * barSec
    flourishPitches = [56, 57, 59, 60, 62, 64, 65, 68]
    for k, fp in enumerate(flourishPitches):
        on = round(t11 + 0.04 + k * 0.042, 4)
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=fp, onsetSec=on, offsetSec=round(on + 0.04, 4), velocity=76))
    notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=round(t11 + 0.44, 4), offsetSec=round(t11 + 0.65, 4), velocity=90))
    notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=81, onsetSec=round(t11 + 0.444, 4), offsetSec=round(t11 + 0.65, 4), velocity=92))
    notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=round(t11 + 0.75, 4), offsetSec=round(t11 + 0.95, 4), velocity=84))

    # Bars 13..15 (indices 12..14): 3-bar alternating-hand coda cadenza (LH surges in treble -> plunges to 37 in Bar 15)
    for bOff in range(3):
        t0 = (12 + bOff) * barSec
        for k in range(16):
            on = round(t0 + k * (barSec / 16.0), 4)
            if bOff < 2:
                lhP = 76 - bOff * 8 - (k // 2) + (3 if k % 2 == 0 else 0)
            else:
                lhP = max(37, 64 - k * 2 + (2 if k % 2 == 0 else 0))
            notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=lhP, onsetSec=on, offsetSec=round(on + 0.05, 4), velocity=86))
        for k in range(6):
            on = round(t0 + 0.03 + k * (barSec / 6.0), 4)
            rhP = [69, 73, 76, 81][k % 4]
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=rhP, onsetSec=on, offsetSec=round(on + 0.09, 4), velocity=82))

    # Bar 16 (index 15): final closing low bass chord
    t15 = 15 * barSec
    notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=33, onsetSec=t15, offsetSec=t15 + 0.80, velocity=100))
    notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=t15, offsetSec=t15 + 0.80, velocity=100))

    pedals = [PedalEvent(ccNumber=64, startSec=12 * barSec, endSec=15 * barSec - 0.02)]
    g = _makeGraph(notes, tempoBpm=120.0, timeSigNum=2, timeSigDen=4, durationSec=16 * barSec, pedals=pedals)
    promoted, orns = promoteHigherOrderOrnaments(g)

    cadBars = {o.barNumber for o in orns if o.ornamentType == "cadenza_fioritura"}
    assert {7, 8, 9, 10}.issubset(cadBars), f"Non-monotone 4-bar solo cadenza missed: {cadBars}"
    assert {13, 14, 15}.issubset(cadBars), f"Alternating-hand 3-bar coda cadenza missed: {cadBars}"
    assert cadBars.isdisjoint({1, 2, 3, 4, 5, 6, 11, 16}), f"Steady bars falsely promoted to cadenza: {cadBars}"

    flourishes = [o for o in orns if o.ornamentType == "appoggiatura" and o.realizedNoteCount >= 6]
    assert len(flourishes) == 1 and flourishes[0].barNumber == 12 and flourishes[0].realizedNoteCount == 8, (
        f"Expected 8-note Bar-12 flourish, got {flourishes}"
    )

    root, durErr, openPedals = _exportAndAuditXml(promoted, tmp_path, "w3_cadenza_flourish.musicxml")
    assert durErr == 0, f"Cadenza/flourish MusicXML emitted duration errors: {durErr}"
    assert openPedals == 0, f"Unclosed pedal left after multi-bar cadenza: {openPedals}"

    m7 = root.find(".//measure[@number='7']")
    assert m7 is not None
    m7LhNotes = [n for n in m7.findall("note") if n.findtext("staff") == "2"]
    assert len(m7LhNotes) == 2 and all(n.find("rest") is None for n in m7LhNotes), (
        f"Bar 7 companion LH chord shattered or gained trailing rests: {len(m7LhNotes)}"
    )
    assert all(n.findtext("type") == "half" for n in m7LhNotes), "Bar 7 2/4 companion chord must be clean full-bar half-note"

    m12 = root.find(".//measure[@number='12']")
    assert m12 is not None
    m12Graces = [n for n in m12.findall("note") if n.find("grace") is not None]
    assert len(m12Graces) == 8, f"Expected 8 exported flourish <grace/> notes in Bar 12, got {len(m12Graces)}"
    assert all(n.findtext("type") == "16th" for n in m12Graces), "Multi-note flourish must render as 16th beamed group"
    assert any(b.attrib.get("number") == "2" for n in m12Graces for b in n.findall("beam"))

    m15 = root.find(".//measure[@number='15']")
    assert m15 is not None
    lhClefsM15 = [
        cl.findtext("sign")
        for cl in m15.findall("./attributes/clef")
        if cl.attrib.get("number") == "2"
    ]
    assert "F" in lhClefsM15, f"Expected LH mid-bar bass clef switch in Bar 15 coda plunge, got {lhClefsM15}"


@pytest.mark.parametrize("tempoBpm", [60.0, 140.0])
def test_w3_04_three_stage_minimum_vertical_arpeggio_guard(tempoBpm: float, tmp_path: Path) -> None:
    """[W3-04] Wide 2-stage chord (span>12, nStages==2) is rejected; genuine 3-stage roll (nStages>=3) promotes cleanly."""
    spb = 60.0 / tempoBpm
    twoStageNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.000, offsetSec=0.500, velocity=78),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.004, offsetSec=0.500, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=0.045, offsetSec=0.500, velocity=86),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=2.0 * spb, offsetSec=2.6 * spb, velocity=78),
    ]
    g2 = _makeGraph(
        twoStageNotes,
        tempoBpm=tempoBpm,
        durationSec=4.0 * spb,
        pedals=[PedalEvent(ccNumber=64, startSec=0.0, endSec=1.5 * spb)],
    )
    _, orns2 = promoteHigherOrderOrnaments(g2)
    assert [o for o in orns2 if o.ornamentType == "arpeggiate"] == [], (
        f"2-stage wide chord falsely promoted to <arpeggiate/> at {tempoBpm} BPM: {orns2}"
    )

    threeStageNotes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.000, offsetSec=0.600, velocity=74),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=0.032, offsetSec=0.600, velocity=78),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=0.068, offsetSec=0.600, velocity=86),
        NoteEvent(instrumentId="piano_lh", midiPitch=41, onsetSec=2.0 * spb, offsetSec=2.6 * spb, velocity=80),
    ]
    g3 = _makeGraph(
        threeStageNotes,
        tempoBpm=tempoBpm,
        durationSec=4.0 * spb,
        pedals=[PedalEvent(ccNumber=64, startSec=0.0, endSec=1.5 * spb)],
    )
    promoted3, orns3 = promoteHigherOrderOrnaments(g3)
    arps3 = [o for o in orns3 if o.ornamentType == "arpeggiate"]
    assert len(arps3) == 1 and arps3[0].direction == "up" and len(arps3[0].memberPitches) == 3

    root, durErr, _ = _exportAndAuditXml(promoted3, tmp_path, f"arp3_{int(tempoBpm)}.musicxml")
    assert durErr == 0
    assert len(root.findall(".//notations/arpeggiate[@direction='up']")) == 3
