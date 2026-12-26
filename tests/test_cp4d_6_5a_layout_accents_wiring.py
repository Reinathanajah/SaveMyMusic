"""Wave CP4D-6.5A RED->GREEN unit tests: dynamic-wedge zero overlap, una/tre corde snap, cross-hand accents & wiring."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import EngineConfig, loadPreset
from engine.evaluation.EngravingForensicGate import evaluateEngravingForensics
from engine.export.ExportDirectionMaps import _dedupUnaCordaSpans
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.Schema import (
    CandidateNoteGraph,
    HairpinEvent,
    NoteEvent,
    PedalEvent,
    SoftDnaSummary,
    TransientDynamicEvent,
)
from engine.synthesis.ArticulationFSM import applyArticulationFsm


def _n(
    inst: str, pitch: int, onset: float, offset: float, vel: int, dyn: str = "mf",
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


def test_p65_01_forensic_gate_detects_visible_and_hidden_dynamic_wedge_overlaps(tmp_path: Path) -> None:
    xmlBad = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1">
  <measure number="1">
    <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
    <direction placement="below"><direction-type><wedge type="crescendo" number="1"/></direction-type><staff>1</staff></direction>
    <note><pitch><step>C</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><staff>1</staff></note>
    <direction placement="below"><direction-type><dynamics><mf/></dynamics></direction-type><staff>1</staff></direction>
    <note><pitch><step>D</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><staff>1</staff></note>
    <direction placement="below"><direction-type><wedge type="stop" number="1"/></direction-type><staff>1</staff></direction>
  </measure>
  <measure number="2">
    <direction placement="below"><direction-type><wedge type="diminuendo" number="1" print-object="no"/></direction-type><staff>1</staff></direction>
    <note><pitch><step>E</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><staff>1</staff></note>
    <direction placement="below"><direction-type><dynamics print-object="no"><p/></dynamics></direction-type><staff>1</staff></direction>
    <note><pitch><step>F</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><staff>1</staff></note>
    <direction placement="below"><direction-type><wedge type="stop" number="1" print-object="no"/></direction-type><staff>1</staff></direction>
  </measure>
</part></score-partwise>"""
    pBad = tmp_path / "overlap_bad.musicxml"
    pBad.write_text(xmlBad, encoding="utf-8")
    rep = evaluateEngravingForensics(pBad)
    assert rep.dynamicWedgeOverlaps == 2, f"Expected 2 dynamic-wedge overlaps, got {rep.dynamicWedgeOverlaps}"


def test_p65_01_exported_wedges_split_at_dynamics_and_veto_contradictory_tail(tmp_path: Path) -> None:
    preset = loadPreset("solo_piano")
    cfg = EngineConfig()
    notes: list[NoteEvent] = []
    # 4 bars at 120 BPM (spb=0.5s, 2.0s/bar): Bar 1 mp, Bar 2 f, Bar 3 mf, Bar 4 sf on beat 1
    barDyns = ["mp", "f", "mf", "mf"]
    for bIdx, dMark in enumerate(barDyns):
        for q in range(4):
            t0 = bIdx * 2.0 + q * 0.5
            notes.append(_n("piano_rh", 64 + q, t0, t0 + 0.45, 80, dyn=dMark))
            notes.append(_n("piano_lh", 48, t0, t0 + 0.45, 75, dyn=dMark))
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=8.0,
        tempoBpm=120.0,
        beatTimesSec=[i * 0.5 for i in range(17)],
        beatPlaybackDynamics=["mp"] * 4 + ["f"] * 4 + ["mf"] * 8,
        notes=notes,
        hairpins=[
            # Visible crescendo starts Bar 1 beat 3 (mp), crosses Bar 2 beat 1 (f), ends Bar 3 beat 4 (mf -> contradictory tail!)
            HairpinEvent(instrumentId="piano_rh", startSec=1.0, endSec=6.0, wedgeType="crescendo", hidden=False),
            # Hidden crescendo starts Bar 3 beat 2 (mf), crosses Bar 4 beat 1 transient sf, ends Bar 4 beat 3
            HairpinEvent(instrumentId="piano_rh", startSec=4.5, endSec=7.0, wedgeType="crescendo", hidden=True),
        ],
        transientDynamics=[
            TransientDynamicEvent(instrumentId="piano_rh", onsetSec=6.0, mark="sf"),
        ],
    )
    xmlOut, _ = exportCandidateGraph(graph, preset, tmp_path / "split_test.musicxml", exportCfg=cfg.export)
    rep = evaluateEngravingForensics(xmlOut)
    assert rep.durErr == 0
    assert rep.dynamicWedgeOverlaps == 0, f"Found dynamic-wedge overlaps: {rep.barFindings}"


def test_p65_02_una_corda_snaps_to_note_onsets_and_promotes_near_barline() -> None:
    buckets = {
        ("piano_lh", 1, 0): [(0, 48, 40, False, False, "p", "none", 50, False), (48, 96, 40, False, False, "p", "none", 50, False)],
        ("piano_lh", 1, 1): [(0, 96, 40, False, False, "p", "none", 50, False)],
        ("piano_lh", 1, 3): [(0, 24, 47, False, False, "f", "none", 90, False)],
        ("piano_lh", 1, 4): [(0, 12, 64, False, False, "pp", "none", 45, False), (48, 60, 65, False, False, "pp", "none", 45, False)],
    }
    # Span 1: B0@72 -> B1@84 (near barline >= 96 - 12 => promote stop to B2@0; B0@72 snaps to B0@48!)
    # Span 2: B3@6 -> B4@30 (B3@6 snaps to B3@0; B4@30 inside rest snaps to B4@48!)
    unaMap = _dedupUnaCordaSpans(
        [(72, 96 + 84), (3 * 96 + 6, 4 * 96 + 30)],
        measureDivs=96,
        totalMeasures=6,
        buckets=buckets,
        minDurDivs=48,
        minGapDivs=48,
    )
    assert 0 in unaMap and 48 in unaMap[0] and "una corda" in unaMap[0][48]
    assert 2 in unaMap and 0 in unaMap[2] and "tre corde" in unaMap[2][0]
    assert 3 in unaMap and 0 in unaMap[3] and "una corda" in unaMap[3][0]
    assert 4 in unaMap and 48 in unaMap[4] and "tre corde" in unaMap[4][48]


def test_p65_03_cross_hand_melodic_accents_recover_consecutive_melody_without_ff_spam() -> None:
    # 1. Consecutive accented LH melody (vel 97, 101, 111, 111) under active softer RH sextuplets (vel 70..84)
    notes: list[NoteEvent] = []
    beatTimes = [i * 0.5 for i in range(17)]
    for b in range(12):
        for s in range(6):
            t0 = b * 0.5 + s * (0.5 / 6.0)
            rhVel = 68 if b < 6 else 78
            notes.append(_n("piano_rh", 72 + (s % 4), t0, t0 + 0.06, rhVel))
    # Early normal LH notes (establish baseline) + 4 consecutive accented melody notes in bars 2-3
    notes.append(_n("piano_lh", 40, 0.0, 1.8, 52))
    notes.append(_n("piano_lh", 53, 2.0, 2.45, 74))
    accentTargets = [(2.5, 55, 97), (3.0, 53, 101), (3.5, 50, 111), (4.0, 53, 111)]
    for t0, p, v in accentTargets:
        notes.append(_n("piano_lh", p, t0, t0 + 0.45, v))
    out = applyArticulationFsm(notes, tempoBpm=120.0, beatTimesSec=beatTimes)
    lhOut = [n for n in out if n.instrumentId == "piano_lh" and n.onsetSec >= 2.49]
    assert len(lhOut) == 4
    assert all(n.articulation == "accent" for n in lhOut), f"Missed consecutive LH accents: {[(n.onsetSec, n.articulation) for n in lhOut]}"

    # 2. Equal-loudness ff passage: both hands loud -> 0 false cross-hand accent spam
    ffNotes: list[NoteEvent] = []
    for b in range(8):
        for s in range(6):
            t0 = b * 0.5 + s * (0.5 / 6.0)
            ffNotes.append(_n("piano_rh", 76 + (s % 3), t0, t0 + 0.06, 102))
        ffNotes.append(_n("piano_lh", 43, b * 0.5, b * 0.5 + 0.45, 104))
    ffOut = applyArticulationFsm(ffNotes, tempoBpm=120.0, beatTimesSec=beatTimes)
    ffLhAcc = [n for n in ffOut if n.instrumentId == "piano_lh" and n.articulation == "accent"]
    assert len(ffLhAcc) == 0, f"Equal-loudness ff spammed cross-hand accents: {len(ffLhAcc)}"

    # 3. Quiet pp passage (Satie): 0 false cross-hand accents
    ppNotes: list[NoteEvent] = []
    for b in range(8):
        for s in range(6):
            t0 = b * 0.5 + s * (0.5 / 6.0)
            ppNotes.append(_n("piano_rh", 70 + (s % 3), t0, t0 + 0.06, 36))
        ppNotes.append(_n("piano_lh", 48, b * 0.5, b * 0.5 + 0.45, 50))
    ppOut = applyArticulationFsm(ppNotes, tempoBpm=120.0, beatTimesSec=beatTimes)
    assert not any(n.articulation == "accent" for n in ppOut)


def test_p65_04_rhythm_quantizer_forwards_soft_dna_summary_live() -> None:
    dna = SoftDnaSummary(alphaBar=0.82, styleAffinities={"bach": 0.90}, chromaticTolerance=0.12)
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        beatTimesSec=[i * 0.5 for i in range(9)],
        softDnaSummary=dna,
        notes=[_n("piano_lh", 48, 0.0, 0.20, 72), _n("piano_lh", 55, 1.0, 1.20, 72)],
        pedals=[PedalEvent(pedalType="sustain", ccNumber=64, startSec=0.0, endSec=2.0)],
    )
    captured: list[object] = []
    from engine.conductor import RhythmQuantizer as rq_mod
    origClean = rq_mod._cleanVoiceSlots

    def _spyClean(*args, **kwargs):
        captured.append(kwargs.get("softDnaSummary"))
        return origClean(*args, **kwargs)

    with patch.object(rq_mod, "_cleanVoiceSlots", side_effect=_spyClean):
        quantizeGraphDp(graph)
    assert captured and captured[0] is dna, f"softDnaSummary not forwarded to _cleanVoiceSlots: {captured}"
