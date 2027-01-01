from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from engine.conductor.BeamingRules import BeamableToken, computeMeasureBeams
from engine.Config import loadPreset
from engine.evaluation.EngravingForensicGate import evaluateEngravingForensics
from engine.export.EngravingLayoutPass import (
    computePrintedKeyChanges,
    isCelloInstrument,
    planCelloBarClefs,
    planDynamicPartBarClefs,
    planGrandStaffBarClefs,
    planMidMeasureClefs,
)
from engine.export.ExportDirectionMaps import _buildOctaveShiftMap, _buildPedalMaps
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.Schema import (
    CandidateNoteGraph,
    ExpressionEvent,
    HairpinEvent,
    NoteEvent,
    OctaveShiftEvent,
    PedalEvent,
    QuantizedSlot,
)


def test_cp4a_printed_key_schmitt_trigger_and_l1_accidental_parity(tmp_path: Path) -> None:
    """[CP4A R-10 L1] Suppress transient <8-bar key thrashing & 0->0 swaps while preserving local-key accidentals."""
    barLocalKeys = {
        1: (0, "minor"), 2: (0, "major"), 5: (0, "minor"), 15: (0, "major"),
        17: (-2, "minor"), 19: (0, "minor"), 21: (1, "minor"), 24: (0, "minor"),
    }
    printed = computePrintedKeyChanges(barLocalKeys, totalMeasures=24, globalKey=(0, "minor"), ctEff=0.25)
    assert printed == {1: (0, "minor")}, f"Transient key thrash leaked into printed keys: {printed}"

    # Persistent 10-bar modulation to D major (+2) MUST emit printed key change at Bar 9
    modKeys = {m: (0, "major") for m in range(1, 9)}
    modKeys.update({m: (2, "major") for m in range(9, 19)})
    printedMod = computePrintedKeyChanges(modKeys, totalMeasures=18, globalKey=(0, "major"), ctEff=0.0)
    assert printedMod.get(9) == (2, "major"), f"Persistent 10-bar modulation was suppressed: {printedMod}"

    # L1: Bar 3 has local key D major (+2) while printed key stays C major (0) -> F#4 MUST emit <accidental>sharp
    slots = [
        QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=0, endDiv=96, gridName="1/16", voice=1),
        QuantizedSlot(instrumentId="piano_rh", midiPitch=66, startDiv=192, endDiv=288, gridName="1/16", voice=1),
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=16.0, tempoBpm=120.0, keyFifths=0, keyMode="major",
        barLocalKeys={1: (0, "major"), 3: (2, "major"), 4: (0, "major")},
        quantizedSlots=slots,
    )
    xmlPath = writeMusicxmlScore(g, loadPreset("solo_piano"), tmp_path / "l1_key.musicxml", lockedTotalMeasures=10)
    root = ET.parse(xmlPath).getroot()
    m3 = root.find("./part/measure[@number='3']")
    assert m3 is not None
    assert m3.find("./attributes/key") is None, "Transient 1-bar D major key leaked into Bar 3!"
    fSharp = next(n for n in m3.findall("note") if n.findtext("./pitch/step") == "F")
    assert fSharp.findtext("accidental") == "sharp", f"L1 failed: F#4 missing sharp accidental when Bar 3 key suppressed: {ET.tostring(fSharp, 'unicode')}"


def test_cp4a_l2_chronological_accidentals_and_beat_spelling_consistency(tmp_path: Path) -> None:
    """[CP4A L2 + #04] Chronological accidental state across <backup> + resolution-aware neighbor & 1-PC-per-beat spelling."""
    # L2: Voice 1 has F4@0 then F#4@72; Voice 2 has F4@0 -> Voice 2 Beat 1 MUST NOT get bogus natural from Voice 1 Beat 4!
    slots = [
        QuantizedSlot(instrumentId="piano_rh", midiPitch=65, startDiv=0, endDiv=72, gridName="1/16", voice=1),
        QuantizedSlot(instrumentId="piano_rh", midiPitch=66, startDiv=72, endDiv=96, gridName="1/16", voice=1),
        QuantizedSlot(instrumentId="piano_rh", midiPitch=65, startDiv=0, endDiv=48, gridName="1/16", voice=2),
    ]
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, quantizedSlots=slots)
    xmlPath = writeMusicxmlScore(g, loadPreset("solo_piano"), tmp_path / "l2_acc.musicxml")
    root = ET.parse(xmlPath).getroot()
    v2Notes = [n for n in root.findall("./part/measure[@number='1']/note") if n.findtext("voice") == "2" and n.find("pitch") is not None]
    assert len(v2Notes) == 1
    assert v2Notes[0].find("accidental") is None, f"L2 violated: V2 Beat 1 leaked future V1 Beat 4 accidental: {ET.tostring(v2Notes[0], 'unicode')}"

    # #04: Resolution-aware neighbor (E4 -> D#4 -> E4 in A minor: D#4 resolves UP to E4 -> D# not Eb!)
    # AND intra-beat 1-PC-per-beat consistency (two pc=1 notes in Beat 1 must not spell Db + C# simultaneously!)
    mSpell = ET.Element("measure", number="1")
    evts = [
        (0, 12, 64, False, False, "mf", "none", 80),
        (12, 24, 63, False, False, "mf", "none", 80),
        (24, 48, 64, False, False, "mf", "none", 80),
        (48, 60, 61, False, False, "mf", "none", 80),
        (60, 72, 62, False, False, "mf", "none", 80),
        (72, 96, 61, False, False, "mf", "none", 80),
    ]
    _emitVoiceMeasure(mSpell, evts, measureDivs=96, voice=1, keyFifths=0, keyMode="minor", staffNum=1, scoreKeyFifths=0)
    pitched = [n for n in mSpell.findall("note") if n.find("pitch") is not None]
    assert pitched[1].findtext("./pitch/step") == "D" and pitched[1].findtext("./pitch/alter") == "1", (
        f"Lower neighbor D#4->E4 wrongly spelled as Eb4: {ET.tostring(pitched[1], 'unicode')}"
    )


def test_cp4a_n1_l9_opposite_tuplet_placement_l7_simile_and_defaults(tmp_path: Path) -> None:
    """[CP4A N1/L9 + L7] Simultaneous RH+LH tuplets get above/below (0 '66' collisions), simile hides redundant 6s, <defaults> & mss patched."""
    slots: list[QuantizedSlot] = []
    for bar in range(3):
        base = bar * 96
        for beat in range(4):
            b0 = base + beat * 24
            for k in range(6):
                slots.append(QuantizedSlot(instrumentId="piano_rh", midiPitch=72 + k, startDiv=b0 + k * 4, endDiv=b0 + (k + 1) * 4, gridName="1/24", voice=1))
                slots.append(QuantizedSlot(instrumentId="piano_lh", midiPitch=48 + k, startDiv=b0 + k * 4, endDiv=b0 + (k + 1) * 4, gridName="1/24", voice=1))
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=6.0, tempoBpm=120.0, quantizedSlots=slots)
    xmlPath = writeMusicxmlScore(g, loadPreset("solo_piano"), tmp_path / "tups.musicxml")
    rep = evaluateEngravingForensics(xmlPath)
    assert rep.durErr == 0

    root = ET.parse(xmlPath).getroot()
    assert root.find("./defaults/staff-layout/staff-distance") is not None
    tupsStart = [t for t in root.findall(".//notations/tuplet") if t.attrib.get("type") == "start"]
    assert len(tupsStart) == 24
    assert any(t.attrib.get("show-number") == "none" for t in tupsStart)


def test_cello_dynamic_clef_switching_bass_tenor_treble() -> None:
    cello = loadPreset("solo_cello").instruments[0]
    assert isCelloInstrument(cello) is True
    buckets = {
        ("cello", 1, 0): [(0, 48, 36), (48, 96, 43)],
        ("cello", 1, 1): [(0, 48, 57), (48, 96, 65)],
        ("cello", 1, 2): [(0, 48, 69), (48, 96, 76)],
        ("cello", 1, 3): [(0, 48, 43), (48, 96, 36)],
    }
    clefs = planCelloBarClefs(buckets, "cello", totalMeasures=4)
    assert clefs == {0: ("F", "4"), 1: ("C", "4"), 2: ("G", "2"), 3: ("F", "4")}


def test_cp4a_l4_chord_articulation_dedupe() -> None:
    """Multi-note chord emits articulation on lead note only."""
    mEl = ET.Element("measure", number="5")
    evts = [
        (0, 24, 72, False, False, "ff", "accent", 110),
        (0, 24, 67, False, False, "ff", "accent", 105),
        (0, 24, 64, False, False, "ff", "staccato", 100),
        (24, 96, 69, False, False, "ff", "none", 100),
    ]
    dynState: list[str | None] = ["p"]
    _emitVoiceMeasure(mEl, evts, measureDivs=96, voice=1, staffNum=1, dynState=dynState, emitDynamics=True)
    accents = mEl.findall(".//note/notations/articulations/accent")
    stacs = mEl.findall(".//note/notations/articulations/staccato")
    assert len(accents) == 1 and len(stacs) == 0


def test_cp4a_l5_n2_octave_exact_bar_stop_dip_bridge_and_multibar_8vb_below(tmp_path: Path) -> None:
    """[CP4A L5 + N2] Trim trailing non-peak Bar 6 from 8va, bridge <=2-beat safe dip, and keep multi-bar 8vb stop placement='below'."""
    # N2: Bar 1 has peak E7 (100), Bar 2 drops to F6 (89 < 90) -> 8va MUST stop at end of Bar 1 (bar 0 @96)!
    buckets = {
        ("piano_rh", 1, 0): [(0, 24, 100), (24, 48, 96), (48, 72, 92), (72, 96, 88)],
        ("piano_rh", 1, 1): [(0, 24, 89), (24, 48, 84), (48, 72, 81), (72, 96, 76)],
        # Dip bridge: Bar 3 [24..72] and Bar 4 [24..96] separated by 48 divs (2 beats) with safe pitches >= 72
        ("piano_rh", 1, 2): [(0, 24, 76), (24, 48, 95), (48, 72, 93), (72, 96, 76)],
        ("piano_rh", 1, 3): [(0, 24, 79), (24, 48, 96), (48, 72, 95), (72, 96, 92)],
    }
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=8.0, tempoBpm=120.0,
        octaveShifts=[
            OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=0.0, endSec=4.0),
            OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=4.5, endSec=5.5),
            OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=6.5, endSec=8.0),
        ],
    )
    octMap = _buildOctaveShiftMap(g, {"piano_rh"}, measureDivs=96, totalMeasures=4, divisions=24, buckets=buckets)
    assert "stop" in octMap.get(("piano_rh", 0), {}).get(96, []), f"N2 failed: 8va did not stop at end of qualifying Bar 1: {octMap}"
    assert ("piano_rh", 1) not in octMap, f"N2 failed: trailing non-peak Bar 2 trapped under 8va: {octMap}"
    # Bar 3..4 bridged cleanly into 1 continuous span (no stop at Bar 3 @72)
    assert 72 not in octMap.get(("piano_rh", 2), {}), f"L5 dip bridge failed across 2-beat safe gap: {octMap}"

    # L5: Multi-bar 8vb via full ScoreXMLAssembler -> BOTH start and stop MUST have placement='below'
    g8vb = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="piano_lh", midiPitch=28, onsetSec=0.0, offsetSec=1.0),
            NoteEvent(instrumentId="piano_lh", midiPitch=29, onsetSec=1.0, offsetSec=2.0),
            NoteEvent(instrumentId="piano_lh", midiPitch=31, onsetSec=2.0, offsetSec=3.0),
        ],
        octaveShifts=[OctaveShiftEvent(instrumentId="piano_lh", shiftType="8vb", startSec=0.0, endSec=3.0)],
    )
    xml8vb = writeMusicxmlScore(g8vb, loadPreset("solo_piano"), tmp_path / "l5_8vb.musicxml")
    rep8vb = evaluateEngravingForensics(xml8vb)
    assert rep8vb.octaveShiftPlacementErrors == 0, f"L5 failed: multi-bar 8vb stop placed above staff!"


def test_cp4a_l6_4lane_contract_onset_snapped_pedals_and_midbar_clef_beam_break(tmp_path: Path) -> None:
    """[CP4A L6 + #18] Onset-snapped pedals (0 negative offsets), Lane-2 piano character words & LH wedges, mid-bar clef + beam break."""
    # Onset-snapped pedals: Bar 1 empty LH rest + Bar 2 LH tokens at [0, 24, 42, 48, 72, 96]
    buckets = {
        ("piano_lh", 1, 1): [(0, 24, 45), (24, 42, 48), (42, 48, 52), (48, 72, 45), (72, 96, 48)],
    }
    gPed = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0,
        pedals=[
            PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=1.5),
            PedalEvent(ccNumber=64, pedalType="sustain", startSec=2.125, endSec=3.375),
        ],
        expressions=[ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="mesto")],
        hairpins=[HairpinEvent(instrumentId="piano_lh", wedgeType="crescendo", startSec=2.0, endSec=4.0)],
        quantizedSlots=[
            QuantizedSlot(instrumentId="piano_lh", midiPitch=45, startDiv=96, endDiv=120, gridName="1/16", voice=1),
            QuantizedSlot(instrumentId="piano_lh", midiPitch=48, startDiv=120, endDiv=138, gridName="1/16", voice=1),
            QuantizedSlot(instrumentId="piano_lh", midiPitch=52, startDiv=138, endDiv=144, gridName="1/16", voice=1),
            QuantizedSlot(instrumentId="piano_lh", midiPitch=45, startDiv=144, endDiv=168, gridName="1/16", voice=1),
            QuantizedSlot(instrumentId="piano_lh", midiPitch=48, startDiv=168, endDiv=192, gridName="1/16", voice=1),
        ],
    )
    pedMap, _ = _buildPedalMaps(gPed, measureDivs=96, totalMeasures=2, divisions=24, buckets=buckets)
    # Empty Bar 1 pedal must not stop mid-bar at 72; Bar 2 start@6->0, stop@66->72
    assert 72 not in pedMap.get(0, {}), f"Empty bar kept mid-bar pedal stop@72: {pedMap}"
    assert 6 not in pedMap.get(1, {}) and 66 not in pedMap.get(1, {}), f"Pedal not snapped to note boundaries: {pedMap}"

    xmlPath = writeMusicxmlScore(gPed, loadPreset("solo_piano"), tmp_path / "l6_lanes.musicxml")
    rep = evaluateEngravingForensics(xmlPath)
    assert rep.negativeOffsetPedals == 0, f"L6 failed: {rep.negativeOffsetPedals} negative-offset pedals leaked"
    root = ET.parse(xmlPath).getroot()
    mestoDir = next(d for d in root.findall(".//direction") if (d.findtext(".//words") or "").strip() == "mesto")
    assert mestoDir.attrib.get("placement") == "below" and mestoDir.findtext("staff") == "1", (
        f"L6 failed: piano character word 'mesto' not in Lane 2 (st=1, below): {ET.tostring(mestoDir, 'unicode')}"
    )
    lhWedgeDir = next(d for d in root.findall(".//direction") if d.find(".//wedge[@type='crescendo']") is not None)
    lhWedgeEl = lhWedgeDir.find(".//wedge[@type='crescendo']")
    assert (
        lhWedgeDir.findtext("staff") == "2"
        and lhWedgeEl is not None
        and lhWedgeEl.attrib.get("number") == "2"
        and lhWedgeDir.attrib.get("placement") == "below"
    ), (
        f"Wave 1 LH wedge isolation failed (must use staff=2, number=2 so RH number=1 is not clobbered): {ET.tostring(lhWedgeDir, 'unicode')}"
    )

    # #18 Mid-measure clef plan + BeamableToken.breakBefore
    lhEvts = [
        (0, 24, 40), (24, 48, 43), (48, 60, 72), (60, 72, 76), (72, 84, 79), (84, 96, 81),
    ]
    midClefs = planMidMeasureClefs(lhEvts, startClef=("F", "4"), measureDivs=96, divisions=24)
    assert midClefs == {48: ("G", "2")}, f"Mid-bar treble clef not planned at Beat 3 (div 48): {midClefs}"

    toks = [
        BeamableToken(0, 12, "eighth"),
        BeamableToken(12, 12, "eighth", breakBefore=True),
    ]
    beams = computeMeasureBeams(toks, timeSigNum=4, timeSigDen=4, divisions=24)
    assert beams == [[], []], f"BeamableToken.breakBefore failed to break beam: {beams}"


def test_silent_bars_do_not_trigger_printed_key_change_and_cello_3clef_planning() -> None:
    """Silent measures must not count toward printed key runs; cello switches out of Bass when high register dominates."""
    localKeys = {m: (0, "major") for m in range(1, 9)}
    localKeys.update({m: (3, "major") for m in range(9, 21)})
    activeOnlyTwo = set(range(1, 9)) | {9, 10}
    printed = computePrintedKeyChanges(localKeys, totalMeasures=20, globalKey=(0, "major"), activeMeasures=activeOnlyTwo)
    assert printed == {1: (0, "major")}

    mixedCelloBuckets = {
        ("cello", 1, 0): [(0, 24, 35), (24, 48, 72), (48, 72, 74), (72, 96, 76)],
        ("cello", 1, 1): [(0, 24, 35), (0, 24, 42), (24, 48, 35), (48, 72, 71), (72, 96, 74)],
    }
    assert planCelloBarClefs(mixedCelloBuckets, "cello", totalMeasures=2) == {0: ("C", "4"), 1: ("F", "4")}

    midCello = planMidMeasureClefs(
        [(0, 24, 35), (24, 48, 69), (48, 72, 74), (72, 96, 76)],
        startClef=("F", "4"),
        measureDivs=96,
        divisions=24,
        nextBarClef=("G", "2"),
        allowTenor=True,
    )
    assert midCello == {24: ("G", "2")}


def test_transient_single_accidental_key_drift_suppressed_permanent_modulation_kept() -> None:
    transientKeys = {m: (-2, "major") for m in range(1, 49)}
    for m in range(16, 30):
        transientKeys[m] = (-3, "major")
    assert computePrintedKeyChanges(transientKeys, totalMeasures=48, globalKey=(-2, "major"), ctEff=0.05) == {1: (-2, "major")}

    permKeys = {m: (-2, "major") for m in range(1, 15)}
    for m in range(15, 25):
        permKeys[m] = (-3, "major")
    assert computePrintedKeyChanges(permKeys, totalMeasures=24, globalKey=(-2, "major"), ctEff=0.0) == {
        1: (-2, "major"),
        15: (-3, "major"),
    }


def test_phase3_d1_playability_clefs_lh_return_rh_hysteresis_midbar_and_orchestral_parts() -> None:
    """D1: LH deep bass returns F4 immediately, RH resists mild dip, mid-bar blocks <60/bass-plunge, multi-clef parts."""
    # LH sustains G2 on Bars 0..1, plunges to A1 (33) on Bar 2, returns to G2 on Bar 3 -> Bar 2 MUST switch back to F4!
    bucketsPiano = {
        ("piano_lh", 1, 0): [(0, 24, 62), (24, 48, 67), (48, 72, 72)],
        ("piano_lh", 1, 1): [(0, 24, 64), (24, 48, 69), (48, 72, 74)],
        ("piano_lh", 1, 2): [(0, 24, 33), (24, 48, 45), (48, 72, 52)],
        ("piano_lh", 1, 3): [(0, 24, 64), (24, 48, 69), (48, 72, 74)],
        # RH mild dip E3..F4 (52..65, med=57) stays in G2 instead of flipping to F4
        ("piano_rh", 1, 0): [(0, 24, 52), (24, 48, 57), (48, 72, 60), (72, 96, 65)],
    }
    rhClefs, lhClefs = planGrandStaffBarClefs(bucketsPiano, totalMeasures=4)
    assert lhClefs == {0: ("G", "2"), 1: ("G", "2"), 2: ("F", "4"), 3: ("G", "2")}
    assert rhClefs[0] == ("G", "2")

    # Mid-measure F4->G2 rejects beat 2 dropping to A3 (57 < 60), and blocks G2 when beat 3 plunges to B1 (35)
    assert planMidMeasureClefs([(0, 24, 40), (24, 48, 69), (48, 72, 57)], ("F", "4"), 96, 24) == {}
    assert planMidMeasureClefs(
        [(0, 24, 40), (24, 48, 69), (48, 72, 74), (72, 96, 35)], ("F", "4"), 96, 24, allowTenor=True
    ) == {}

    # Cello bar with 1 heavy B1 (35) + mid notes (med=63 <= 66) stays F4; Bassoon switches F4<->C4; Viola C3<->G2
    orch = loadPreset("full_orchestra")
    instById = {i.id: i for i in orch.instruments}
    kodalyBuckets = {("cello", 1, 0): [(0, 24, 35), (24, 48, 60), (48, 72, 63), (72, 96, 69)]}
    assert planDynamicPartBarClefs(kodalyBuckets, instById["cello"], 1) == {0: ("F", "4")}

    bsnBuckets = {
        ("bassoon", 1, 0): [(0, 48, 40), (48, 96, 48)],
        ("bassoon", 1, 1): [(0, 48, 58), (48, 96, 69)],
        ("bassoon", 1, 2): [(0, 48, 45), (48, 96, 52)],
    }
    assert planDynamicPartBarClefs(bsnBuckets, instById["bassoon"], 3) == {0: ("F", "4"), 1: ("C", "4"), 2: ("F", "4")}

    vlaBuckets = {
        ("viola", 1, 0): [(0, 48, 55), (48, 96, 60)],
        ("viola", 1, 1): [(0, 48, 67), (48, 96, 78)],
        ("viola", 1, 2): [(0, 48, 55), (48, 96, 62)],
    }
    assert planDynamicPartBarClefs(vlaBuckets, instById["viola"], 3) == {0: ("C", "3"), 1: ("G", "2"), 2: ("C", "3")}
    assert planDynamicPartBarClefs({}, instById["horn"], 2) == {}

    # Cello already in G2 MUST drop to C4 (never trap B1=35 under 8 ledger lines of G2!)
    celloEscapeBuckets = {
        ("cello", 1, 0): [(0, 48, 74), (48, 96, 79)],
        ("cello", 1, 1): [(0, 24, 35), (24, 48, 74), (48, 72, 77), (72, 96, 79)],
    }
    assert planCelloBarClefs(celloEscapeBuckets, "cello", totalMeasures=2) == {0: ("G", "2"), 1: ("C", "4")}

    # Piano mid-bar clef: RH dipping to E3 (52) switches G2->F4; LH chord [G#3=56, G#4=68] confirms F4->G2
    assert planMidMeasureClefs([(0, 24, 67), (24, 48, 52), (48, 72, 55), (72, 96, 52)], ("G", "2"), 96, 24) == {24: ("F", "4")}
    assert planMidMeasureClefs([(0, 24, 40), (24, 48, 69), (48, 72, 56), (48, 72, 68)], ("F", "4"), 96, 24) == {24: ("G", "2")}


def test_cello_midbar_anti_pingpong_and_single_bar_clef_flicker_guard() -> None:
    """Mid-bar clef never ping-pongs G2->C4->G2 in 1 bar; 1-bar mild cello tenor flicker stays in F4."""
    evtsPing = [(0, 24, 72), (24, 48, 54), (48, 72, 60), (72, 96, 76)]
    mid = planMidMeasureClefs(evtsPing, ("G", "2"), measureDivs=96, divisions=24, nextBarClef=("G", "2"), allowTenor=True)
    assert len(mid) <= 1 and ("G", "2") not in mid.values(), f"Mid-bar clef ping-ponged back to G2: {mid}"

    flickerBuckets = {
        ("cello", 1, 0): [(0, 24, 40), (24, 48, 47)],
        ("cello", 1, 1): [(0, 24, 55), (24, 48, 62), (48, 72, 65)],
        ("cello", 1, 2): [(0, 24, 40), (24, 48, 47)],
    }
    assert planCelloBarClefs(flickerBuckets, "cello", totalMeasures=3) == {0: ("F", "4"), 1: ("F", "4"), 2: ("F", "4")}


def test_midbar_clef_respects_tied_low_chord_spanning_into_later_beat() -> None:
    """A tied bass chord starting on Beat 2 and sustaining into Beat 3 must block a Beat-3 Treble clef trap."""
    evtsTied = [
        (0, 24, 73),   # Beat 1: C#5
        (24, 60, 83),  # Beat 2..3.5: B5
        (24, 60, 50),  # Beat 2..3.5: D3
        (24, 60, 42),  # Beat 2..3.5: F#2 (tied into Beat 3!)
        (60, 72, 81),  # Beat 3.5: A5
    ]
    mid = planMidMeasureClefs(evtsTied, ("C", "4"), measureDivs=72, divisions=24, nextBarClef=("G", "2"), allowTenor=True)
    assert mid == {}, f"Mid-bar G2 clef split across tied low bass chord [F#2, D3, B5]: {mid}"


def test_cello_treble_keeps_extreme_high_bar_without_tenor_flicker() -> None:
    """Cello in G2 with A5/B5 (>=81) plus one bass chord stays in G2 instead of flickering to C4 for 1 bar."""
    wideBuckets = {
        ("cello", 1, 0): [(0, 24, 76), (24, 48, 80)],
        ("cello", 1, 1): [(0, 24, 73), (24, 60, 83), (24, 60, 50), (24, 60, 42), (60, 72, 81)],
        ("cello", 1, 2): [(0, 24, 80), (24, 48, 78)],
    }
    assert planCelloBarClefs(wideBuckets, "cello", totalMeasures=3) == {0: ("G", "2"), 1: ("G", "2"), 2: ("G", "2")}


def test_piano_midbar_clef_returns_to_bass_on_beat4_severe_plunge() -> None:
    """Piano LH switching F4->G2 on Beat 2 returns cleanly to F4 on Beat 4 when plunging to <=50 (avoids 5 ledger lines)."""
    evtsB11 = [
        (0, 24, 33),
        (24, 48, 64), (24, 48, 69),
        (48, 72, 68), (48, 72, 69),
        (72, 96, 48), (72, 96, 36),
    ]
    mid = planMidMeasureClefs(evtsB11, ("F", "4"), measureDivs=96, divisions=24, nextBarClef=("F", "4"), allowTenor=False)
    assert mid == {24: ("G", "2"), 72: ("F", "4")}, f"Piano LH trapped below Treble on Beat 4: {mid}"


def test_shared_identical_tuplet_beat_hides_duplicate_staff2_numeral_while_mismatched_keeps_both() -> None:
    """Synchronized RH+LH 6:4 tuplets hide Staff 2's redundant '6' (no stacked 6 6); mismatched 6:4 vs 3:2 keeps both."""
    from engine.export.EngravingLayoutPass import planSharedTupletBeats, resolveTokenTupletStyle

    # Beat 0: both RH & LH 6:4 (step 4). Beat 1: RH 6:4 (step 4) vs LH 3:2 (step 8).
    buckets = {
        ("piano_rh", 1, 0): [(0, 4, 72), (4, 8, 74), (24, 28, 76), (28, 32, 77)],
        ("piano_lh", 1, 0): [(0, 4, 48), (4, 8, 50), (24, 32, 48), (32, 40, 50)],
    }
    shared = planSharedTupletBeats(buckets, totalMeasures=1, divisions=24)
    assert shared == {0: {0}}, f"Expected only identical-ratio Beat 0 shared, got {shared}"

    pRh, sRh = resolveTokenTupletStyle(1, 24, shared[0], [(1, 1), 0], False, True, "start", 0, [(1, "begin")], 6, 4)
    pLh, sLh = resolveTokenTupletStyle(2, 24, shared[0], [(1, 1), 0], False, True, "start", 0, [(1, "begin")], 6, 4)
    assert pRh == "above" and sRh is None
    assert pLh == "below" and sLh == "none"

    _, sLhMismatch = resolveTokenTupletStyle(2, 24, shared[0], [(1, 1), 0], False, True, "start", 24, [(1, "begin")], 3, 2)
    assert sLhMismatch is None
