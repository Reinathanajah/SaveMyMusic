from __future__ import annotations

import xml.etree.ElementTree as ET

from engine.Config import loadPreset
from engine.conductor.ExcitationCurve import computeDeconfoundedExcitationCurve
from engine.conductor.SymbolicLexicon import _detectMultibarDynamicTexts
from engine.dna.BarPacker import _canonicalQuarterBasisMeter, estimateBarTripletRatioFromNotes
from engine.evaluation.EngravingForensicGate import evaluateEngravingForensics
from engine.export.MeasureXMLEmitter import _MeasureEmitContext, _emitWedgeAndDynGroup
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.Schema import CandidateNoteGraph, HairpinEvent, NoteEvent
from engine.structure.BeatTracker import _trimTailApplauseGlitches


def test_fix1_compound_meter_eighths_not_misclassified_as_triplets() -> None:
    barSpbDottedQuarter = 0.75
    refSpb, refBeats = _canonicalQuarterBasisMeter(barSpbDottedQuarter, 6, 8, 2.0)
    assert abs(refSpb - 0.50) < 1e-9 and abs(refBeats - 3.0) < 1e-9
    eighths = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + i, onsetSec=i * 0.25, offsetSec=i * 0.25 + 0.22, velocity=75)
        for i in range(6)
    ]
    assert estimateBarTripletRatioFromNotes(eighths, refSpb) == 0.0
    triplets = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + i, onsetSec=i * (0.50 / 6.0), offsetSec=i * (0.50 / 6.0) + 0.07, velocity=75)
        for i in range(6)
    ]
    assert estimateBarTripletRatioFromNotes(triplets, refSpb) > 0.85


def test_fix2_same_tick_visible_dyn_suppresses_contradicting_hidden_dyn() -> None:
    mEl = ET.Element("measure", number="1")
    ctx = _MeasureEmitContext(
        measureEl=mEl, measureDivs=48, voice=1, timeSigNum=2, timeSigDen=4, divisions=24, staffNum=1,
        keyFifths=0, keyMode="major", emitDynamics=True, slurNumber=1, emitNoteVelocity=False,
        fermataEnd=False, tempoChangeEvent=None, fallbackMeasureBpm=120.0, fermataStretch=1.0,
        dynState=["mf"], slurState=[False], activeWedgeState=[False], activeWedgeHidden=[None],
        lastSoundTempo=[120.0], lastPlaybackDyn=["mf"],
        pEvts={}, oEvts={}, uEvts={}, tEvts={}, hdEvts={0: "ff"},
        wStarts={0: ("crescendo", True)}, wStops={}, wedgeStaffNum=1,
    )
    _emitWedgeAndDynGroup(ctx, posDiv=0, wedges=[(0, 1, ("crescendo", True))], emitDyn="f", emitHiddenDyn=True)
    dyns = mEl.findall(".//direction-type/dynamics")
    assert len(dyns) == 1
    assert dyns[0].attrib.get("print-object") != "no"
    assert list(dyns[0])[0].tag == "f"


def test_fix3_multibar_dim_suppressed_when_starting_bar_jumps_to_fff() -> None:
    barBounds = [(m + 1, float(m) * 1.0, float(m + 1) * 1.0) for m in range(4)]
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.4, velocity=110, dynamic="ff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=0.5, offsetSec=0.9, velocity=120, dynamic="fff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=1.0, offsetSec=1.8, velocity=120, dynamic="fff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=2.0, offsetSec=2.8, velocity=120, dynamic="fff"),
    ]
    gBad = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, timeSigNum=2, timeSigDen=4,
        notes=notes, hairpins=[HairpinEvent(instrumentId="piano_rh", wedgeType="diminuendo", startSec=0.0, endSec=3.0, hidden=False)],
    )
    assert _detectMultibarDynamicTexts(gBad, barBounds) == []

    goodNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.8, velocity=95, dynamic="f"),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=1.0, offsetSec=1.8, velocity=78, dynamic="mf"),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=2.0, offsetSec=2.8, velocity=62, dynamic="mp"),
    ]
    gGood = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, timeSigNum=2, timeSigDen=4,
        notes=goodNotes, hairpins=[HairpinEvent(instrumentId="piano_rh", wedgeType="diminuendo", startSec=0.0, endSec=3.0, hidden=False)],
    )
    assert _detectMultibarDynamicTexts(gGood, barBounds) == [(1, "dim.")]


def test_fix4_tempo_relative_tail_applause_trims_prestissimo_blips_preserves_adagio_coda() -> None:
    fastNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72 + (i % 7), onsetSec=10.0 + i * 0.08, offsetSec=10.0 + i * 0.08 + 0.07, velocity=70)
        for i in range(100)
    ]
    finalChordT = fastNotes[-1].offsetSec + 0.35
    for p in (33, 40, 102, 105):
        fastNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=finalChordT, offsetSec=finalChordT + 0.14, velocity=55))
    applause1 = finalChordT + 0.14 + 1.70
    applause2 = applause1 + 0.07 + 1.15
    fastNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=80, onsetSec=applause1, offsetSec=applause1 + 0.067, velocity=73))
    fastNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=98, onsetSec=applause2, offsetSec=applause2 + 0.074, velocity=82))
    trimmedFast = _trimTailApplauseGlitches(fastNotes, strictGap=True)
    assert len(trimmedFast) == len(fastNotes) - 2
    assert trimmedFast[-1].midiPitch == 105

    adagioNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + (i % 5), onsetSec=i * 0.65, offsetSec=i * 0.65 + 0.55, velocity=55)
        for i in range(30)
    ]
    codaT = adagioNotes[-1].offsetSec + 1.30
    adagioNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=codaT, offsetSec=codaT + 0.09, velocity=48))
    trimmedAdagio = _trimTailApplauseGlitches(adagioNotes, strictGap=True)
    assert len(trimmedAdagio) == len(adagioNotes)


def test_fix5_empty_rh_sounding_lh_emits_zero_beat0_hidden_visible_clash(tmp_path) -> None:
    preset = loadPreset("solo_piano")
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.45, velocity=82, dynamic="mf"),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.5, offsetSec=0.95, velocity=82, dynamic="mf"),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=1.0, offsetSec=1.45, velocity=62, dynamic="mp"),
        NoteEvent(instrumentId="piano_lh", midiPitch=50, onsetSec=1.5, offsetSec=1.95, velocity=62, dynamic="mp"),
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, timeSigNum=2, timeSigDen=4,
        notes=notes, beatTimesSec=[0.0, 0.5, 1.0, 1.5], beatPlaybackDynamics=["mf", "mf", "mp", "mp"],
    )
    xmlP = tmp_path / "empty_rh_lh_dyn.musicxml"
    writeMusicxmlScore(g, preset, xmlP, title="Empty RH Dynamic Ownership")
    rep = evaluateEngravingForensics(xmlP)
    assert rep.beat0HiddenVisInversions == 0, f"Empty-RH bar leaked beat-0 hidden/vis clash: {rep.beat0HiddenVisIssues}"


def test_fix6_weinreich_coupled_string_decay_attenuates_held_piano_beat() -> None:
    import numpy as np

    halfNote = [NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=0.98, velocity=70)]
    spans = [(0.0, 0.5), (0.5, 1.0)]
    lDyn, nPhys, hasNotes = computeDeconfoundedExcitationCurve(halfNote, [], spans, np.array([-27.5, -27.5]), set())
    assert bool(np.all(hasNotes))
    assert float(nPhys[0]) > float(nPhys[1]) * 2.0, f"Held beat must decay physically below attack beat: {nPhys}"
    assert float(lDyn[1]) > float(lDyn[0]) + 1.5, f"Deconfounded L_dyn must compensate held-beat decay: {lDyn}"
