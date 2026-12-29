from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

from engine.conductor.ChordClusterMerger import _isUniformSubdivisionBeat, _shouldMergeIntoChord
from engine.conductor.ChordSlotHelpers import _collapseClustersToChords
from engine.conductor.HairpinPlaSolver import applyAclRampCoupling
from engine.conductor.SphereHairpinBuilder import buildDualEntitySphereHairpins
from engine.conductor.VoiceSlotCleaner import _cleanVoiceSlots
from engine.Config import EngineConfig, loadPreset
from engine.evaluation.EngravingForensicGate import evaluateEngravingForensics
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure
from engine.export.MscxLayoutPatcher import _patchMscxHairpinDynamics, patchMsczLayoutStyle
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.export.WedgeDirectionPlanner import planWedgeMaps
from engine.Schema import CandidateNoteGraph, ExpressionEvent, HairpinEvent, NoteEvent, PedalEvent
from engine.SchemaBase import SoftDnaSummary
from engine.spectral.AcousticBleedAndEchoSanitizer import sanitizeAcousticBleedAndEchoes


def _note(
    pitch: int,
    onset: float,
    offset: float,
    vel: int = 84,
    inst: str = "piano_rh",
    dyn: str = "mf",
) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=offset,
        velocity=vel,
        rawVelocity=vel,
        rawDurationSec=max(0.01, offset - onset),
        dynamic=dyn,
        confidence=0.95,
    )


def test_cp4d_w8_t1_slot20_left_pack_prevents_chord_crush_and_overflow() -> None:
    """[CP4D-8 T1.1/T1.2] Slot-@20 collision & spilled-tail downbeat both left-pack cleanly inside [0..24) with 0 crush."""
    bts = [0.0, 0.5, 1.0, 1.5, 2.0]
    beatGrids = ["1/24", "1/24", "1/24", "1/24"]
    pitches = [69, 64, 67, 61, 65, 62]
    tOnsetsCollide20 = [0.095, 0.175, 0.255, 0.335, 0.400, 0.445]
    rawSlots = [
        (t, t + 0.06, _note(p, t, t + 0.06), int(round((t / 0.5) * 24)), int(round(((t + 0.06) / 0.5) * 24)), "1/24")
        for p, t in zip(pitches, tOnsetsCollide20)
    ]
    chords = _collapseClustersToChords([[s] for s in rawSlots], measureDivs=96, beatGrids=beatGrids, bts=bts, tempoBpm=120.0, spbFallback=0.5)
    assert len(chords) == 6, f"Slot-@20 blindspot crushed notes into chord: {[(c[0], [n.midiPitch for n in c[3]]) for c in chords]}"
    assert [c[0] for c in chords] == [0, 4, 8, 12, 16, 20], f"Left-pack did not fill exact sextuplet slots: {[c[0] for c in chords]}"
    assert all(len(c[3]) == 1 for c in chords)

    tOnsetsSpillPull = [0.095, 0.175, 0.255, 0.335, 0.415, 0.465, 0.502]
    pitchesSpill = [69, 64, 67, 61, 65, 62, 76]
    rawSpill = [
        (t, t + 0.05, _note(p, t, t + 0.05), int(round((t / 0.5) * 24)), int(round(((t + 0.05) / 0.5) * 24)), "1/24")
        for p, t in zip(pitchesSpill, tOnsetsSpillPull)
    ]
    chordsSpill = _collapseClustersToChords([[s] for s in rawSpill], measureDivs=96, beatGrids=beatGrids, bts=bts, tempoBpm=120.0, spbFallback=0.5)
    assert [c[0] for c in chordsSpill] == [0, 4, 8, 12, 16, 20, 24], f"Spilled tail did not left-pack cleanly: {[c[0] for c in chordsSpill]}"
    assert all(len(c[3]) == 1 for c in chordsSpill)

    b1 = [
        (0.00, 0.05, _note(72, 0.00, 0.05), 0, 4, "1/24"),
        (0.08, 0.13, _note(67, 0.08, 0.13), 4, 8, "1/24"),
        (0.16, 0.21, _note(70, 0.16, 0.21), 8, 12, "1/24"),
        (0.24, 0.29, _note(64, 0.24, 0.29), 12, 16, "1/24"),
        (0.32, 0.37, _note(67, 0.32, 0.37), 16, 20, "1/24"),
        (0.41, 0.46, _note(62, 0.41, 0.46), 20, 24, "1/24"),
        (0.46, 0.51, _note(60, 0.46, 0.51), 24, 28, "1/24"),
        (0.50, 0.55, _note(76, 0.50, 0.55), 24, 28, "1/24"),
        (0.58, 0.63, _note(71, 0.58, 0.63), 28, 32, "1/24"),
        (0.66, 0.71, _note(74, 0.66, 0.71), 32, 36, "1/24"),
        (0.74, 0.79, _note(68, 0.74, 0.79), 36, 40, "1/24"),
        (0.82, 0.87, _note(71, 0.82, 0.87), 40, 44, "1/24"),
        (0.90, 0.95, _note(65, 0.90, 0.95), 44, 48, "1/24"),
    ]
    chords2 = _collapseClustersToChords([[s] for s in b1], 96, beatGrids, bts, 120.0, 0.5)
    assert all(len(c[3]) <= 2 for c in chords2), f"3-note chord crush occurred on spilled tail: {[len(c[3]) for c in chords2]}"


def test_cp4d_w8_t1_fast_ioi_unchord_rubato_sextuplet_and_intervening_repeat() -> None:
    """[CP4D-8 T1.3/T1.4] Tight 0.26*IOI fast unchord, rubato 1.80x sextuplet tolerance, & alternating arpeggio protection."""
    n1 = _note(69, 0.000, 0.060)
    n2 = _note(64, 0.025, 0.085)
    cur = [(0.000, 0.060, n1, 0, 4, "1/24")]
    nxt = (0.025, 0.085, n2, 0, 4, "1/24")
    assert _shouldMergeIntoChord(cur, nxt, localMedIoi=0.075) is False

    clBeatsRubato = [0.02, 0.16, 0.30, 0.45, 0.60, 0.89]
    assert _isUniformSubdivisionBeat([0, 1, 2, 3, 4, 5], clBeatsRubato, 0, 6) is True
    clBeatsEcho = [0.00, 0.04, 0.20, 0.38, 0.56, 0.76]
    assert _isUniformSubdivisionBeat([0, 1, 2, 3, 4, 5], clBeatsEcho, 0, 6) is False

    sr = 22050
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    audioFlat = (0.15 * np.sin(2.0 * np.pi * 164.81 * t)).astype(np.float32)
    ped = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=2.0)]
    arpNotes = [
        _note(40, 0.00, 0.12, vel=88, inst="piano_lh"),
        _note(41, 0.08, 0.16, vel=86, inst="piano_lh"),
        _note(40, 0.16, 0.28, vel=84, inst="piano_lh"),
    ]
    gArp = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=arpNotes, pedals=ped)
    cleanedArp, _ = sanitizeAcousticBleedAndEchoes(gArp, audioFlat, sr)
    e2Attacks = [n for n in cleanedArp.notes if n.midiPitch == 40]
    assert len(e2Attacks) == 2, f"Alternating E2-F2-E2 arpeggio return was falsely erased as fracture: {cleanedArp.notes}"

    fracNotes = [
        _note(40, 0.00, 0.22, vel=90, inst="piano_lh"),
        _note(40, 0.14, 0.32, vel=74, inst="piano_lh"),
    ]
    gFrac = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=fracNotes, pedals=ped)
    cleanedFrac, _ = sanitizeAcousticBleedAndEchoes(gFrac, audioFlat, sr)
    assert len(cleanedFrac.notes) == 1, f"Genuine sustained same-pitch fracture was not merged: {cleanedFrac.notes}"


def test_cp4d_w8_t1_nonbinary_relbeat12_no_split_when_followed_by_notes() -> None:
    """[CP4D-8 T1.5] On 1/24 grid, isolated note at relBeat=12 followed by next beat stays clean unless phrase-end before rest."""
    bts = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    grids = ["1/24", "1/24", "1/24", "1/24", "1/24"]
    rawCont = [
        (1.75, 1.85, _note(45, 1.75, 1.85, inst="piano_lh"), 84, 88, "1/24"),
        (2.00, 2.40, _note(40, 2.00, 2.40, inst="piano_lh"), 96, 120, "1/24"),
    ]
    slCont = _cleanVoiceSlots(rawCont, measureDivs=96, beatGrids=grids, beatTimesSec=bts, tempoBpm=120.0)
    assert slCont[0][0].endDiv <= 96, f"Non-binary relBeat=12 spilled past barline into Beat 1: {slCont[0][0]}"

    rawPhraseEnd = [
        (1.75, 1.85, _note(45, 1.75, 1.85, inst="piano_lh"), 84, 88, "1/24"),
    ]
    slEnd = _cleanVoiceSlots(rawPhraseEnd, measureDivs=96, beatGrids=grids, beatTimesSec=bts, tempoBpm=120.0)
    assert slEnd[0][0].endDiv == 96, f"Phrase-end relBeat=12 before rest did not fill to beat end: {slEnd[0][0]}"


def test_cp4d_w8_t2_acl_knot_snap_gradual_bridge_subito_and_baroque_guard() -> None:
    """[CP4D-8 T2.1] Knot snap cures Bar-59 plateau; gradual transitions get hidden ACL bridge; subito & Baroque stay clean."""
    idxs = [4, 4, 4, 5, 5, 6, 6, 5, 4, 2, 2, 2]
    curve = np.array([-26.0, -26.0, -25.8, -24.0, -22.5, -20.5, -20.5, -23.0, -26.0, -34.0, -34.0, -34.0])
    hasNotes = np.ones(len(idxs), dtype=bool)
    rawRamps = [(2, 5, 1, 5.3, False)]
    coupled, bridgeKeys = applyAclRampCoupling(
        rawRamps, idxs, curve, hasNotes, breakBeats=set(), printedChangeBeats={0, 9}, baroqueW=0.0
    )
    assert coupled[0][0] == 0 and coupled[0][1] == 5, f"2-beat plateau ramp did not snap back to mf@0: {coupled}"
    assert any(r[1] == 9 and r[2] == -1 and (r[0], r[1]) in bridgeKeys for r in coupled), (
        f"Gradual drop into pp@9 missing hidden ACL diminuendo bridge: {coupled}"
    )

    idxsStepUp = [5, 6, 6, 7, 7]
    curveStepUp = np.array([-24.0, -21.0, -20.5, -18.0, -18.0])
    coupledStepUp, _ = applyAclRampCoupling(
        [(1, 4, 1, 3.0, False)], idxsStepUp, curveStepUp, np.ones(5, dtype=bool),
        breakBeats=set(), printedChangeBeats={0}, baroqueW=0.0,
    )
    assert coupledStepUp[0][0] == 0 and coupledStepUp[0][1] == 4, (
        f"Monotonic rising knot snap f(0)->ff(1) failed: {coupledStepUp}"
    )

    curveSubito = np.array([-20.0, -19.5, -19.0, -18.5, -36.0, -36.0])
    idxsSubito = [6, 6, 7, 7, 2, 2]
    coupledSub, bridgesSub = applyAclRampCoupling(
        [(0, 3, 1, 1.5, False)], idxsSubito, curveSubito, np.ones(6, dtype=bool),
        breakBeats={4}, printedChangeBeats={4}, baroqueW=0.0,
    )
    assert not any(r[1] == 4 for r in coupledSub), f"True subito cliff got fake bridge: {coupledSub}, {bridgesSub}"

    coupledBach, bridgesBach = applyAclRampCoupling(
        [], idxs, curve, hasNotes, breakBeats=set(), printedChangeBeats={0, 9}, baroqueW=0.75
    )
    assert coupledBach == [] and bridgesBach == set(), f"Baroque terraced dynamics received ACL bridge: {coupledBach}"

    beatSpans = [(k * 0.5, (k + 1) * 0.5) for k in range(len(idxs))]
    dyns = ["mf", "mf", "mf", "f", "f", "ff", "ff", "f", "mf", "pp", "pp", "pp"]
    dnaOod = SoftDnaSummary(dominantStyle="unknown", alphaBar=0.05, styleAffinities={"bach": 0.95})
    hpNone = buildDualEntitySphereHairpins(dyns, beatSpans, curve, ["mf", "ff", "pp"], set(), set(), 4, "piano_rh", excCurveLDyn=curve, hasNotes=hasNotes, softDnaSummary=None)
    hpOod = buildDualEntitySphereHairpins(dyns, beatSpans, curve, ["mf", "ff", "pp"], set(), set(), 4, "piano_rh", excCurveLDyn=curve, hasNotes=hasNotes, softDnaSummary=dnaOod)
    assert hpOod == hpNone, "OOD alphaBar < 0.15 broke byte-parity with Arm A!"


def test_cp4d_w8_t2_emitter_hidden_target_and_expr_contradiction_veto(tmp_path: Path) -> None:
    """[CP4D-8 T2.2/T2.3] Wedge stop emits target hidden dynamic, XML order has 0 overlaps, and cresc. vetoes hidden dim."""
    mEl = ET.Element("measure", number="60")
    evts = [(k * 24, (k + 1) * 24, 64 + k, False, False, "mf", "none", 85, False) for k in range(4)]
    activeW = [True]
    lastPlay: list[str | None] = ["mf"]
    _emitVoiceMeasure(
        mEl, evts, measureDivs=96, voice=1, staffNum=1,
        wedgeStops={72: True}, wedgeStarts={72: ("diminuendo", False)},
        activeWedgeState=activeW, hiddenBeatDynamics={72: "f"}, lastPlaybackDyn=lastPlay,
        emitDynamics=False,
    )
    seq: list[tuple[str, str, bool]] = []
    for d in mEl.findall("direction"):
        for dt in d.findall("direction-type"):
            w = dt.find("wedge")
            dy = dt.find("dynamics")
            if w is not None:
                seq.append(("wedge", w.attrib.get("type", ""), w.attrib.get("print-object") == "no"))
            if dy is not None:
                seq.append(("dyn", next(iter(dy)).tag, dy.attrib.get("print-object") == "no"))
    assert seq == [("wedge", "stop", True), ("dyn", "f", True), ("wedge", "diminuendo", False)], (
        f"ACL stop->hiddenDyn->start order broken: {seq}"
    )

    mElStopOnly = ET.Element("measure", number="64")
    activeW2 = [True]
    lastPlay2: list[str | None] = ["mf"]
    _emitVoiceMeasure(
        mElStopOnly, evts, measureDivs=96, voice=1, staffNum=1,
        wedgeStops={24: True}, activeWedgeState=activeW2, hiddenBeatDynamics={24: "f"},
        lastPlaybackDyn=lastPlay2, emitDynamics=False,
    )
    stopOnlyDyns = [ch.tag for ch in mElStopOnly.findall("./direction/direction-type/dynamics/*")]
    assert stopOnlyDyns == ["f"], f"Stop-only wedge still suppressed target hidden dynamic f(H): {stopOnlyDyns}"

    gExpr = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        notes=[_note(64, k * 0.5, k * 0.5 + 0.4) for k in range(8)],
        expressions=[ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="cresc.")],
        hairpins=[HairpinEvent(instrumentId="piano_rh", startSec=0.0, endSec=2.0, wedgeType="diminuendo", hidden=True)],
    )
    wStarts, wStops = planWedgeMaps(
        gExpr, {"piano_rh"}, measureDivs=96, totalMeasures=2, divisions=24,
        finiteSpanFn=lambda s, e, _g, d, _m: (int(round(s * 2 * d)), int(round(e * 2 * d))),
        exprWordsMap={("piano_rh", 0): ["cresc."]},
    )
    assert wStarts == {} and wStops == {}, f"Hidden diminuendo contradicted printed cresc. on same bar: {wStarts}, {wStops}"

    preset = loadPreset("solo_piano")
    gFull = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        beatTimesSec=[0.5 * k for k in range(9)],
        beatPlaybackDynamics=["mf", "mf", "mf", "f", "f", "f", "f", "f"],
        notes=[_note(64 + (k % 5), k * 0.5, k * 0.5 + 0.4, dyn="mf" if k < 4 else "mf") for k in range(8)],
        hairpins=[
            HairpinEvent(instrumentId="piano_rh", startSec=0.0, endSec=3.5, wedgeType="crescendo", hidden=True),
            HairpinEvent(instrumentId="piano_rh", startSec=3.5, endSec=4.0, wedgeType="diminuendo", hidden=False),
        ],
    )
    xmlPath, _ = exportCandidateGraph(gFull, preset, tmp_path / "acl_full.musicxml", exportCfg=EngineConfig().export)
    rep = evaluateEngravingForensics(xmlPath)
    assert rep.dynamicWedgeOverlaps == 0, f"Forensic gate reported overlap on ACL export: {rep.dynamicWedgeOverlaps}"


def test_cp4d_w8_t2_mscx_hairpin_patcher_baseline_clearance_and_multisystem(tmp_path: Path) -> None:
    """[CP4D-8 T2.4] MscxLayoutPatcher strips y=1.75, clears invisible Dynamics accurately, leaves visible alone, handles multisystem."""
    mscx = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<museScore version=\"4.60\"><Score><Staff id=\"1\">"
        "<Measure><voice>"
        "<TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>"
        "<Dynamic><subtype>mf</subtype></Dynamic>"
        "<Spanner type=\"HairPin\">"
        "<HairPin><subtype>0</subtype><visible>0</visible>"
        "<Segment><subtype>1</subtype><offset x=\"0\" y=\"1.75\"/><off2 x=\"0\" y=\"0\"/></Segment>"
        "<Segment><subtype>3</subtype><offset x=\"0\" y=\"1.75\"/><off2 x=\"0\" y=\"0\"/></Segment>"
        "</HairPin>"
        "<next><location><measures>1</measures><fractions>3/4</fractions></location></next>"
        "</Spanner>"
        "<Chord><durationType>whole</durationType></Chord>"
        "</voice></Measure>"
        "<Measure><voice>"
        "<Chord><durationType>half</durationType></Chord>"
        "<Chord><durationType>quarter</durationType></Chord>"
        "<Spanner type=\"HairPin\"><prev><location><measures>-1</measures><fractions>-3/4</fractions></location></prev></Spanner>"
        "<Dynamic><subtype>f</subtype><visible>0</visible></Dynamic>"
        "<Spanner type=\"HairPin\">"
        "<HairPin><subtype>1</subtype></HairPin>"
        "<next><location><fractions>1/4</fractions></location></next>"
        "</Spanner>"
        "<Chord><durationType>quarter</durationType></Chord>"
        "</voice></Measure>"
        "<Measure><voice>"
        "<Spanner type=\"HairPin\"><prev><location><measures>-1</measures><fractions>3/4</fractions></location></prev></Spanner>"
        "<Dynamic><subtype>mp</subtype><visible>0</visible></Dynamic>"
        "<Chord><durationType>whole</durationType></Chord>"
        "</voice></Measure>"
        "</Staff></Score></museScore>"
    ).encode("utf-8")

    patched, changed = _patchMscxHairpinDynamics(mscx)
    assert changed is True
    root = ET.fromstring(patched)
    hps = root.findall(".//HairPin")
    assert len(hps) == 2

    segs0 = hps[0].findall("Segment")
    assert segs0[0].find("offset").attrib == {"x": "0", "y": "0"}
    assert segs0[0].find("off2").attrib == {"x": "0", "y": "0"}
    assert segs0[1].find("offset").attrib == {"x": "0", "y": "0"}
    assert segs0[1].find("off2").attrib == {"x": "-1.25", "y": "0"}

    segs1 = hps[1].findall("Segment")
    assert len(segs1) == 1
    assert segs1[0].find("offset").attrib == {"x": "1.15", "y": "0"}
    assert segs1[0].find("off2").attrib == {"x": "-2.3", "y": "0"}

    mscz = tmp_path / "acl_patch.mscz"
    with zipfile.ZipFile(mscz, "w") as zout:
        zout.writestr("score_style.mss", "<museScore><Style><staffDistance>6.5</staffDistance></Style></museScore>")
        zout.writestr("score.mscx", mscx)
    assert patchMsczLayoutStyle(mscz) is True
    with zipfile.ZipFile(mscz, "r") as zin:
        mss = zin.read("score_style.mss").decode("utf-8")
        outMscx = ET.fromstring(zin.read("score.mscx"))
    assert "<snapToDynamics>1</snapToDynamics>" in mss
    assert "<dynamicsHairpinsAutoCenterOnGrandStaff>1</dynamicsHairpinsAutoCenterOnGrandStaff>" in mss
    hpOffs = outMscx.findall(".//HairPin/Segment/offset")
    assert len(hpOffs) >= 2 and all(off.attrib.get("y") == "0" for off in hpOffs)
