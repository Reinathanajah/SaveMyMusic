from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from engine.Config import loadPreset
from engine.conductor.OrnamentPromoter import promoteHigherOrderOrnaments
from engine.conductor.RMSGainCalibrator import calibrateBeatDynamicsClosedLoopRms
from engine.conductor.SymbolicLexicon import solveSymbolicRegimeSpans
from engine.conductor.TempoWaveSmoother import _solveGlobalPrintedDynamics
from engine.conductor.VoiceSlotFillHelpers import _applyGouldBeatUnitStaccatoPass
from engine.evaluation.EngravingForensicGate import evaluateEngravingForensics
from engine.export.EngravingLayoutPass import computePrintedKeyChanges, planGrandStaffBarClefs, planMidMeasureClefs
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure
from engine.export.WedgeDirectionPlanner import planWedgeMaps
from engine.Schema import CandidateNoteGraph, HairpinEvent, NoteEvent, QuantizedSlot
from engine.spectral.NeuralPiano import RawPianoNote
from engine.spectral.PianoHandSplitter import splitPianoHandsDp
from engine.structure.BeatTracker import _detectAsymmetricSevenEightTatum, trackDynamicBeatsAndTempo
from engine.structure.FormAnalyzer import detectOctaveShifts
from engine.structure.TempogramViterbi import _estimateBassPriorAndAccelerando


def test_cp5_1_gould_half_beat_binary_staccato_preserves_tuplets() -> None:
    binSlots = [
        (QuantizedSlot(instrumentId="piano_lh", midiPitch=45, startDiv=0, endDiv=6, voice=1, gridName="1/16"), 0.0),
        (QuantizedSlot(instrumentId="piano_lh", midiPitch=52, startDiv=12, endDiv=18, voice=1, gridName="1/16"), 0.25),
        (QuantizedSlot(instrumentId="piano_lh", midiPitch=45, startDiv=24, endDiv=30, voice=1, gridName="1/16"), 0.50),
    ]
    cleaned = _applyGouldBeatUnitStaccatoPass(binSlots, measureDivs=96, maxTotalDivs=96)
    assert cleaned[0][0].endDiv == 12 and cleaned[0][0].articulation == "staccato"
    assert cleaned[1][0].endDiv == 24 and cleaned[1][0].articulation == "staccato"
    assert cleaned[2][0].endDiv == 48 and cleaned[2][0].articulation == "staccato"

    tupSlots = [
        (QuantizedSlot(instrumentId="piano_rh", midiPitch=72, startDiv=0, endDiv=4, voice=1, gridName="1/24"), 0.0),
        (QuantizedSlot(instrumentId="piano_rh", midiPitch=74, startDiv=12, endDiv=16, voice=1, gridName="1/24"), 0.25),
    ]
    tupCleaned = _applyGouldBeatUnitStaccatoPass(tupSlots, measureDivs=96, maxTotalDivs=96)
    assert tupCleaned[0][0].endDiv == 4


def test_cp5_1_empty_measure_whole_rest_consolidation_and_prerest_dyn_dedup(tmp_path) -> None:
    score = ET.Element("score-partwise", version="4.0")
    pList = ET.SubElement(score, "part-list")
    sp = ET.SubElement(pList, "score-part", id="P1")
    ET.SubElement(sp, "part-name").text = "Piano"
    part = ET.SubElement(score, "part", id="P1")

    m1 = ET.SubElement(part, "measure", number="1")
    attr = ET.SubElement(m1, "attributes")
    ET.SubElement(attr, "divisions").text = "24"
    tm = ET.SubElement(attr, "time")
    ET.SubElement(tm, "beats").text, ET.SubElement(tm, "beat-type").text = "4", "4"
    ET.SubElement(attr, "staves").text = "2"
    c1 = ET.SubElement(attr, "clef", number="1")
    ET.SubElement(c1, "sign").text, ET.SubElement(c1, "line").text = "G", "2"
    c2 = ET.SubElement(attr, "clef", number="2")
    ET.SubElement(c2, "sign").text, ET.SubElement(c2, "line").text = "F", "4"
    _emitVoiceMeasure(
        m1, [], measureDivs=96, voice=1, staffNum=1,
        hiddenBeatTempos={0: 180.0, 24: 184.0, 48: 188.0, 72: 192.0},
        hiddenBeatDynamics={0: "f", 48: "ff"},
        lastPlaybackDyn=["mf"], lastSoundTempo=[None],
    )
    restsM1 = [n for n in m1.findall("note") if n.find("rest") is not None]
    assert len(restsM1) == 1 and restsM1[0].find("rest").attrib.get("measure") == "yes"
    assert int(restsM1[0].findtext("duration") or "0") == 96

    m2 = ET.SubElement(part, "measure", number="2")
    dynState = ["ff"]
    playDyn = ["ff"]
    evts = [(6, 12, 72, False, False, "fff", "none", 118, False)]
    _emitVoiceMeasure(
        m2, evts, measureDivs=96, voice=1, staffNum=1,
        dynState=dynState, lastPlaybackDyn=playDyn,
        hiddenBeatDynamics={0: "fff", 24: "fff"},
    )
    allDyns = [d.attrib.get("print-object", "yes") for d in m2.findall(".//dynamics")]
    assert allDyns == ["yes"], f"Expected single visible fff without pre-rest hidden duplicate, got {allDyns}"

    xmlPath = tmp_path / "empty_rest.musicxml"
    ET.ElementTree(score).write(xmlPath, encoding="utf-8", xml_declaration=True)
    rep = evaluateEngravingForensics(xmlPath)
    assert rep.adjacentUnconsolidatedRests == 0, f"Unconsolidated rest on empty measure: {rep}"


def test_cp5_1_wedge_planner_blocks_hidden_to_visible_diminuendo_into_higher_hidden_dyn() -> None:
    g = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=6.0,
        beatTimesSec=[k * 0.5 for k in range(13)],
        hairpins=[HairpinEvent(instrumentId="piano_rh", wedgeType="diminuendo", startSec=2.0, endSec=4.0, hidden=True)],
    )
    buckets = {
        ("piano_rh", 1, 0): [(0, 24, 72, False, False, "fff", "none", 118, False)],
        ("piano_rh", 1, 1): [(0, 24, 72, False, False, "ff", "none", 104, False)],
        ("piano_rh", 1, 2): [(0, 24, 72, False, False, "ff", "none", 116, False)],
    }
    hidDyn = {0: {0: "fff"}, 1: {0: "fff"}, 2: {0: "fff"}}

    def _span(s: float, e: float, _g: CandidateNoteGraph, divs: int, maxTot: int) -> tuple[int, int] | None:
        return int(round(s * 2 * divs)), min(maxTot, int(round(e * 2 * divs)))

    starts, _ = planWedgeMaps(
        g, {"piano_rh"}, measureDivs=96, totalMeasures=3, divisions=24,
        finiteSpanFn=_span, buckets=buckets, hiddenDynByMeasure=hidDyn,
    )
    assert starts.get(("piano_rh", 1)) is None, f"Inverted hidden diminuendo ff -> hidden fff leaked: {starts}"


def test_cp5_1_bass_octave_preserved_in_lh_when_rh_plays_treble_while_2hand_cadenza_splits() -> None:
    rawMixed: list[RawPianoNote] = []
    t = 0.0
    for k, bassP in enumerate((38, 37, 35, 33, 32, 30)):
        rawMixed.append(RawPianoNote(midiPitch=bassP, onsetSec=t, offsetSec=t + 0.08, velocity=95))
        rawMixed.append(RawPianoNote(midiPitch=bassP + 12, onsetSec=t, offsetSec=t + 0.08, velocity=95))
        if k % 2 == 1:
            rawMixed.append(RawPianoNote(midiPitch=73, onsetSec=t + 0.05, offsetSec=t + 0.10, velocity=95))
            rawMixed.append(RawPianoNote(midiPitch=85, onsetSec=t + 0.05, offsetSec=t + 0.10, velocity=95))
        t += 0.11
    splitMixed = splitPianoHandsDp(rawMixed)
    bassTops = [n for n in splitMixed if n.midiPitch in (50, 49, 47, 45, 44, 42)]
    assert len(bassTops) == 6 and all(n.instrumentId == "piano_lh" for n in bassTops), f"Bass octave tops stolen by RH: {bassTops}"

    rawCad: list[RawPianoNote] = []
    t = 0.0
    for p in range(33, 75, 2):
        rawCad.append(RawPianoNote(midiPitch=p, onsetSec=t, offsetSec=t + 0.07, velocity=96))
        rawCad.append(RawPianoNote(midiPitch=p + 12, onsetSec=t, offsetSec=t + 0.07, velocity=96))
        t += 0.08
    splitCad = splitPianoHandsDp(rawCad)
    rhCount = sum(1 for n in splitCad if n.instrumentId == "piano_rh")
    lhCount = sum(1 for n in splitCad if n.instrumentId == "piano_lh")
    assert rhCount >= 18 and lhCount >= 18, f"Two-hand parallel octave cadenza stopped splitting: RH={rhCount}, LH={lhCount}"


def test_cp5_1_arpeggiate_span_cap_and_presto_stream_guard() -> None:
    strideNotes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=28, onsetSec=0.50, offsetSec=0.72, velocity=92),
        NoteEvent(instrumentId="piano_lh", midiPitch=56, onsetSec=0.55, offsetSec=0.76, velocity=90),
        NoteEvent(instrumentId="piano_lh", midiPitch=64, onsetSec=0.60, offsetSec=0.80, velocity=88),
    ]
    gStride = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=140.0, timeSigNum=4, timeSigDen=4, durationSec=2.0,
        beatTimesSec=[k * (60.0 / 140.0) for k in range(6)], notes=strideNotes,
    )
    _, ornsStride = promoteHigherOrderOrnaments(gStride)
    assert not any(o.ornamentType == "arpeggiate" for o in ornsStride), f"3-octave stride became arpeggiate: {ornsStride}"

    prestoNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64 + (k % 5) * 3, onsetSec=k * 0.075, offsetSec=k * 0.075 + 0.08, velocity=90)
        for k in range(16)
    ]
    gPresto = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=195.0, timeSigNum=4, timeSigDen=4, durationSec=2.0,
        beatTimesSec=[k * (60.0 / 195.0) for k in range(8)], notes=prestoNotes,
    )
    _, ornsPresto = promoteHigherOrderOrnaments(gPresto)
    assert not any(o.ornamentType == "arpeggiate" for o in ornsPresto), f"Presto 16th run became arpeggiate: {ornsPresto}"


def test_cp5_1_safe_bass_8vb_and_subbeat_clef_switch() -> None:
    piano = loadPreset("solo_piano")
    bts = [k * 0.5 for k in range(12)]
    bassNotes = []
    for k, loP in enumerate((28, 26, 28, 30, 28, 26)):
        bassNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=loP, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.42, velocity=96))
        bassNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=loP + 12, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.42, velocity=96))
    g8vb = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=4.0, beatTimesSec=bts, notes=bassNotes,
    )
    shifts = detectOctaveShifts(g8vb, piano)
    assert any(s.shiftType == "8vb" and s.instrumentId == "piano_lh" for s in shifts), f"Deep bass octave run missed 8vb: {shifts}"

    evtsSub = [
        (0, 12, 74, False, False, "mf", "none", 85, False),
        (24, 28, 66, False, False, "mf", "none", 85, False),
        (28, 32, 60, False, False, "mf", "none", 85, False),
        (36, 40, 45, False, False, "mf", "none", 85, False),
        (40, 44, 46, False, False, "mf", "none", 85, False),
        (48, 56, 45, False, False, "mf", "none", 85, False),
        (56, 64, 46, False, False, "mf", "none", 85, False),
    ]
    midClefs = planMidMeasureClefs(evtsSub, startClef=("G", "2"), measureDivs=96, divisions=24, nextBarClef=("F", "4"))
    assert midClefs.get(36) == ("F", "4"), f"Expected sub-beat bass clef at div=36 before A2/Bb2, got {midClefs}"

    bucketsB0 = {
        ("piano_lh", 1, 0): [
            (0, 12, 87, False, False, "f", "none", 92, False),
            (24, 48, 45, False, False, "f", "none", 92, False),
        ],
    }
    _, lhClefs = planGrandStaffBarClefs(bucketsB0, totalMeasures=1)
    assert lhClefs[0] == ("G", "2"), f"Opening Eb6(87) in LH should open in treble clef, got {lhClefs}"


def test_cp5_1_expression_lexicon_dynamic_coherence_and_quiet_audio_cap() -> None:
    feats = np.tile(np.array([0.85, -2.5, 3.2, -0.2, 0.25, 1.8], dtype=np.float64), (16, 1))
    softSpans = solveSymbolicRegimeSpans(
        feats, set(), ["minor"] * 16, dominantEra="romantic", alphaBar=0.8, barDynRanks=[2.0] * 16,
    )
    assert softSpans and softSpans[0].symbol.lower() not in ("con fuoco", "brillante", "feroce", "tempestoso", "con forza"), (
        f"Soft p passage got loud fiery expression: {softSpans}"
    )

    loudSpans = solveSymbolicRegimeSpans(
        feats, set(), ["minor"] * 16, dominantEra="romantic", alphaBar=0.8, barDynRanks=[6.0] * 16,
    )
    assert loudSpans and loudSpans[0].symbol.lower() not in ("sotto voce", "mesto", "dolce", "tranquillo"), (
        f"Loud ff passage got soft hushed expression: {loudSpans}"
    )

    crescSpanRanks = [2.0] * 4 + [6.0] * 12
    crescSpans = solveSymbolicRegimeSpans(
        feats, set(), ["minor"] * 16, dominantEra="romantic", alphaBar=0.8, barDynRanks=crescSpanRanks,
    )
    assert crescSpans and crescSpans[0].symbol.lower() not in ("con fuoco", "brillante", "feroce", "tempestoso", "con forza"), (
        f"Soft-opening crescendo span leaked fiery expression at bar 1: {crescSpans}"
    )

    quietRms = np.full(8, -46.0, dtype=np.float64)
    inflatedVel = np.array([54.0, 62.0, 74.0, 68.0, 58.0, 76.0, 64.0, 70.0], dtype=np.float64)
    dynsQuiet, _ = _solveGlobalPrintedDynamics(8, quietRms, inflatedVel, [8] * 8, set(), minHoldBars=4)
    assert len(dynsQuiet) == 8 and all(d in ("ppp", "pp", "p") for d in dynsQuiet), f"Quiet -46 dBFS piece printed loud dynamics: {dynsQuiet}"


def test_cp5_1_seven_eight_tatum_detector_and_halfnote_bass_prior_guard() -> None:
    fps = 100
    dur = 22.0
    nFr = int(dur * fps)
    envBeat = np.zeros(nFr, dtype=np.float64)
    envBass = np.zeros(nFr, dtype=np.float64)
    t = 0.0
    step = 0
    while t < dur - 0.1:
        idx = int(round(t * fps))
        if idx < nFr:
            envBeat[idx] = 1.0 if (step % 7 in (0, 2, 4)) else 0.45
            if step % 7 == 0:
                envBass[idx] = 2.0
            elif step % 7 in (2, 4):
                envBass[idx] = 1.1
        t += 0.2273
        step += 1
    lag7 = _detectAsymmetricSevenEightTatum(envBeat, envBass, fps)
    assert lag7 is not None and 21.5 <= lag7 <= 24.0, f"Failed to detect 7/8 tatum lag (~22.73): {lag7}"

    env4 = np.zeros(nFr, dtype=np.float64)
    for k in range(int(dur / 0.25)):
        idx = int(round(k * 0.25 * fps))
        if idx < nFr:
            env4[idx] = 2.0 if (k % 8 == 0) else (1.2 if k % 2 == 0 else 0.5)
    assert _detectAsymmetricSevenEightTatum(env4, env4, fps) is None, "4/4 falsely triggered 7/8 tatum detector!"

    clusters = []
    for k in range(60):
        tC = k * 0.395
        grp = [NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=tC, offsetSec=tC + 0.35, velocity=55)]
        if k % 4 == 0:
            grp.append(NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=tC, offsetSec=tC + 1.4, velocity=55))
        clusters.append((tC, grp))
    priorBpm, _, _ = _estimateBassPriorAndAccelerando(clusters, 0.0, 24.0, bpmMin=36.0, bpmMax=220.0)
    assert 68.0 <= priorBpm <= 84.0, f"Half-note bass chords halved 76 BPM prior to {priorBpm:.2f} BPM"


def test_cp5_1_rms_calibrator_syncs_beat_playback_dynamics_by_instrument() -> None:
    sr = 8000
    nBeats = 16
    t = np.arange(int(nBeats * 0.5 * sr), dtype=np.float64) / float(sr)
    ampLive = np.where(t < 4.0, 0.04, 0.35)
    ampSyn = np.full_like(t, 0.12)
    liveAudio = ampLive * np.sin(2.0 * np.pi * 440.0 * t)
    synAudio = ampSyn * np.sin(2.0 * np.pi * 440.0 * t)
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4, velocity=80, dynamic="p" if k < 8 else "f")
        for k in range(nBeats)
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=8.0,
        beatTimesSec=[k * 0.5 for k in range(nBeats + 1)],
        beatTemposBpm=[120.0] * nBeats,
        beatPlaybackDynamics=["mf"] * nBeats,
        beatPlaybackDynamicsByInstrument={"piano_rh": ["mf"] * nBeats},
        notes=notes,
    )
    calG, rep = calibrateBeatDynamicsClosedLoopRms(g, liveAudio, synAudio, loadPreset("solo_piano"), sampleRate=sr)
    assert rep.dynamicLevelsChanged > 0
    assert calG.beatPlaybackDynamicsByInstrument["piano_rh"] == calG.beatPlaybackDynamics


def test_cp5_2_bass_octave_adjacent_to_wide_chord_and_beat0_subbeat_clef_and_key_bridge() -> None:
    raw = [
        RawPianoNote(midiPitch=76, onsetSec=0.00, offsetSec=0.08, velocity=95),
        RawPianoNote(midiPitch=88, onsetSec=0.00, offsetSec=0.08, velocity=95),
        RawPianoNote(midiPitch=32, onsetSec=0.14, offsetSec=0.22, velocity=95),
        RawPianoNote(midiPitch=44, onsetSec=0.14, offsetSec=0.22, velocity=95),
        RawPianoNote(midiPitch=31, onsetSec=0.26, offsetSec=0.34, velocity=95),
        RawPianoNote(midiPitch=43, onsetSec=0.26, offsetSec=0.34, velocity=95),
        RawPianoNote(midiPitch=30, onsetSec=0.38, offsetSec=0.46, velocity=95),
        RawPianoNote(midiPitch=42, onsetSec=0.38, offsetSec=0.46, velocity=95),
        RawPianoNote(midiPitch=50, onsetSec=0.38, offsetSec=0.46, velocity=95),
        RawPianoNote(midiPitch=59, onsetSec=0.38, offsetSec=0.46, velocity=95),
        RawPianoNote(midiPitch=76, onsetSec=0.52, offsetSec=0.60, velocity=95),
        RawPianoNote(midiPitch=88, onsetSec=0.52, offsetSec=0.60, velocity=95),
    ]
    split = splitPianoHandsDp(raw)
    bassOctTops = [n for n in split if n.midiPitch in (44, 43)]
    assert len(bassOctTops) == 2 and all(n.instrumentId == "piano_lh" for n in bassOctTops), f"Deep bass octave stolen by RH: {bassOctTops}"

    evtsB0 = [
        (0, 16, 40, False, False, "ff", "none", 104, False),
        (0, 16, 44, False, False, "ff", "none", 104, False),
        (0, 16, 47, False, False, "ff", "none", 104, False),
        (0, 16, 52, False, False, "ff", "none", 104, False),
        (16, 24, 87, False, False, "ff", "none", 104, False),
        (24, 28, 86, False, False, "ff", "none", 104, False),
        (24, 28, 74, False, False, "ff", "none", 104, False),
        (28, 32, 85, False, False, "ff", "none", 104, False),
    ]
    midClefs = planMidMeasureClefs(evtsB0, startClef=("F", "4"), measureDivs=96, divisions=24, nextBarClef=("F", "4"))
    assert midClefs.get(16) == ("G", "2"), f"Expected Beat-0 sub-beat treble switch at div=16 before Eb6, got {midClefs}"

    lk = {m: (0, "minor") for m in range(1, 34)}
    lk.update({m: (3, "major") for m in range(34, 80)})
    lk.update({m: (0, "minor") for m in range(80, 88)})
    lk.update({88: (-1, "minor"), 89: (-1, "minor")})
    lk.update({m: (0, "minor") for m in range(90, 98)})
    lk.update({m: (3, "major") for m in range(98, 120)})
    pKeys = computePrintedKeyChanges(lk, totalMeasures=119, globalKey=(3, "major"), ctEff=0.65)
    assert pKeys.get(34) == (3, "major") and pKeys.get(80) == (0, "minor") and pKeys.get(98) == (3, "major"), f"Missed 3#->0#->3# key return: {pKeys}"
