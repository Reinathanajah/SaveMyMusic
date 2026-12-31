from __future__ import annotations

import pytest

from engine.Config import loadPreset
from engine.export.ExportDirectionMaps import (
    _buildExpressionMap,
    _buildOctaveShiftMap,
    _buildPedalMaps,
    _buildWedgeMaps,
    _snapToBeatOrBarline,
    _timeToAbsDiv,
    detectOctaveShifts,
    detectPizzArcoExpressions,
)
from engine.Schema import (
    CandidateNoteGraph,
    ExpressionEvent,
    HairpinEvent,
    NoteEvent,
    OctaveShiftEvent,
    PedalEvent,
)


def _baseGraph(**kwargs) -> CandidateNoteGraph:
    defaults = dict(
        presetName="solo_piano",
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=8.0,
        notes=[],
    )
    defaults.update(kwargs)
    return CandidateNoteGraph(**defaults)


def test_fx164_1_pedals_repedal_dry_gap_and_downbeat_drift() -> None:
    """FX164.1: Consecutive 1-beat harmonic re-pedals don't merge, dry gaps stop, downbeat doesn't drift."""
    # (a) Four consecutive 1-beat harmonic pedals at 120 BPM (0.5s/beat): [0..0.5], [0.5..1.0], [1.0..1.5], [1.5..2.0]
    fourBeats = [
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=0.5),
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.5, endSec=1.0),
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=1.0, endSec=1.5),
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=1.5, endSec=2.0),
    ]
    g4 = _baseGraph(pedals=fourBeats)

    # Track-A: consecutive beat-1 & beat-2 harmonic changes MUST NOT be merged into (0, 48)
    pedA, _ = _buildPedalMaps(g4, measureDivs=96, totalMeasures=4, divisions=24)
    assert "start" in pedA[0].get(0, []), f"Track-A erased 1-beat pedals: {pedA}"
    assert "change" in pedA[0].get(24, []), f"Track-A merged beat-1/beat-2 harmonic re-pedal: {pedA}"
    assert "change" in pedA[0].get(48, []), f"Track-A missed beat-3 harmonic re-pedal: {pedA}"
    assert "change" in pedA[0].get(72, []), f"Track-A merged beat-3/beat-4 harmonic re-pedal: {pedA}"
    assert "stop" in pedA[0].get(96, []), f"Track-A missed bar-end pedal stop: {pedA}"

    # (b) Dry staccato passage of 1 full beat (0.5..1.0s = divs 24..48)
    gDryA = _baseGraph(
        pedals=[
            PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=0.5),
            PedalEvent(ccNumber=64, pedalType="sustain", startSec=1.0, endSec=2.0),
        ]
    )
    pedDryA, _ = _buildPedalMaps(gDryA, measureDivs=96, totalMeasures=4, divisions=24)
    assert "stop" in pedDryA[0].get(24, []), f"Track-A chained across 1-beat dry staccato gap: {pedDryA}"
    assert "start" in pedDryA[0].get(48, []), f"Track-A failed to restart after dry gap: {pedDryA}"

    # (c) Early downbeat anticipation (12 ms early at 120 BPM -> b = 3.976 beats -> Bar 2 div 0 = absDiv 96)
    beatTimes = [0.5 * k for k in range(17)]
    gBeat = _baseGraph(
        beatTimesSec=beatTimes,
        pedals=[PedalEvent(ccNumber=64, pedalType="sustain", startSec=1.988, endSec=3.0)],
    )
    assert _timeToAbsDiv(1.988, gBeat, 24) == 96, "Downbeat 12ms early must align to Bar 2 div 0 (+0.045-beat guard)"
    pedEarly, _ = _buildPedalMaps(gBeat, measureDivs=96, totalMeasures=4, divisions=24)
    assert 0 not in pedEarly, f"Early downbeat pedal drifted back into Bar 1: {pedEarly}"
    assert "start" in pedEarly.get(1, {}).get(0, []), f"Early downbeat pedal missed Bar 2 div 0: {pedEarly}"

    # (d) CC66 sostenuto must NOT be misclassified into una corda; NaN timeSec must fail loud
    gSost = _baseGraph(pedals=[PedalEvent(ccNumber=66, pedalType="sostenuto", startSec=0.0, endSec=2.0)])
    _, unaSost = _buildPedalMaps(gSost, measureDivs=96, totalMeasures=4, divisions=24)
    assert unaSost == {}, f"CC66 sostenuto leaked into una_corda map: {unaSost}"
    with pytest.raises(ValueError):
        _timeToAbsDiv(float("nan"), gBeat, 24)


def test_fx164_2_expression_map_per_instrument_and_technique_protection() -> None:
    """FX164.2: Isolate usedM & lastBar per instrumentId and never throttle playing techniques (pizz./arco)."""
    # (a) Grand-staff piano: piano_lh + piano_rh on same measure must NOT erase piano_rh
    gPiano = _baseGraph(
        expressions=[
            ExpressionEvent(instrumentId="piano_lh", measureNumber=1, text="marcato"),
            ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="dolce"),
        ]
    )
    exprPiano = _buildExpressionMap(gPiano, totalMeasures=8)
    assert exprPiano.get(("piano_rh", 0)) == ["dolce"], f"piano_lh erased piano_rh expression: {exprPiano}"
    assert exprPiano.get(("piano_lh", 0)) == ["marcato"]

    # (b) Orchestra multi-instrument same bar: all instruments keep their own expression
    gOrch = _baseGraph(
        expressions=[
            ExpressionEvent(instrumentId="all", measureNumber=2, text="espressivo"),
            ExpressionEvent(instrumentId="violin_1", measureNumber=2, text="cantabile"),
            ExpressionEvent(instrumentId="cello", measureNumber=2, text="sostenuto"),
            ExpressionEvent(instrumentId="flute", measureNumber=2, text="dolce"),
        ]
    )
    exprOrch = _buildExpressionMap(gOrch, totalMeasures=8)
    assert exprOrch.get(("violin_1", 1)) == ["cantabile"], f"Global usedM erased violin_1: {exprOrch}"
    assert exprOrch.get(("cello", 1)) == ["sostenuto"], f"Global usedM erased cello: {exprOrch}"
    assert exprOrch.get(("flute", 1)) == ["dolce"], f"Global usedM erased flute: {exprOrch}"

    # (c) Playing techniques (pizz./arco) must survive < 8 bar switches & cross-instrument entries
    gTech = _baseGraph(
        expressions=[
            ExpressionEvent(instrumentId="violin_1", measureNumber=1, text="pizz."),
            ExpressionEvent(instrumentId="violin_1", measureNumber=3, text="arco"),
            ExpressionEvent(instrumentId="violin_1", measureNumber=5, text="pizz."),
            ExpressionEvent(instrumentId="cello", measureNumber=4, text="pizz."),
        ]
    )
    exprTech = _buildExpressionMap(gTech, totalMeasures=8)
    assert exprTech.get(("violin_1", 0)) == ["pizz."]
    assert exprTech.get(("violin_1", 2)) == ["arco"]
    assert exprTech.get(("violin_1", 4)) == ["pizz."], f"8-bar cooldown erased violin_1 pizz. at Bar 5: {exprTech}"
    assert exprTech.get(("cello", 3)) == ["pizz."], f"Global lastBar erased cello pizz. at Bar 4: {exprTech}"


def test_fx164_3_wedges_eof_inverted_octave_exclusion_rests_and_odd_eighths() -> None:
    """FX164.3: Wedge EOF/inverted drop, 8va/8vb mutual exclusion & no rest brackets, odd /8 beat snapping."""
    # (a) Hairpin past EOF and inverted hairpin (endSec < startSec) MUST be dropped, never teleported/fabricated
    gWedge = _baseGraph(
        durationSec=4.0,
        hairpins=[HairpinEvent(instrumentId="piano_rh", startSec=10.0, endSec=12.0, wedgeType="crescendo")],
    )
    gWedge.hairpins.append(
        HairpinEvent.model_construct(
            instrumentId="piano_rh", startSec=3.0, endSec=1.0, wedgeType="diminuendo", hidden=False
        )
    )
    wStarts, wStops = _buildWedgeMaps(gWedge, {"piano_rh"}, measureDivs=96, totalMeasures=2, divisions=24)
    assert wStarts == {} and wStops == {}, f"Post-EOF or inverted hairpin leaked/teleported: {wStarts}, {wStops}"

    # Back-to-back barline hairpins must NOT collide at (m=1, d=0)
    gB2B = _baseGraph(
        durationSec=4.0,
        hairpins=[
            HairpinEvent(instrumentId="piano_rh", startSec=0.0, endSec=2.0, wedgeType="crescendo"),
            HairpinEvent(instrumentId="piano_rh", startSec=2.0, endSec=4.0, wedgeType="diminuendo"),
        ],
    )
    bStarts, bStops = _buildWedgeMaps(gB2B, {"piano_rh"}, measureDivs=96, totalMeasures=2, divisions=24)
    assert 0 not in bStops.get(("piano_rh", 1), {}), f"Barline stop collided with next bar start@0: {bStops}"
    assert 96 in bStops.get(("piano_rh", 0), {}), f"Expected Bar 1 end stop@96: {bStops}"

    # (b) 8va vs 8vb mutual exclusion on same instrument & NO bracket over pure rest measures
    buckets = {
        ("piano_rh", 1, 0): [(0, 48, 88), (48, 96, 90)],
        ("piano_rh", 1, 1): [(0, 48, 89), (48, 96, 91)],
        # Measure 2 is completely empty (rests only!)
        ("piano_rh", 1, 3): [(0, 48, 36), (48, 96, 38)],
    }
    gOct = _baseGraph(
        durationSec=8.0,
        octaveShifts=[
            # Overlapping 8va & 8vb on Bar 1..2 (buckets have high pitches -> 8va valid; also test buckets=None exclusion)
            OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=0.0, endSec=4.0),
            # Standalone 8va over completely empty rest Measure 3 (4.0..6.0s) -> MUST be rejected!
            OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=4.0, endSec=6.0),
        ],
    )
    octRest = _buildOctaveShiftMap(gOct, {"piano_rh"}, measureDivs=96, totalMeasures=4, divisions=24, buckets=buckets)
    assert ("piano_rh", 2) not in octRest, f"Empty rest bar received an 8va bracket: {octRest}"

    # Mutual exclusion when buckets is None and 8va + 8vb overlap simultaneously on same instrument
    gOverlap = _baseGraph(
        durationSec=8.0,
        octaveShifts=[
            OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=0.0, endSec=4.0),
            OctaveShiftEvent(instrumentId="piano_rh", shiftType="8vb", startSec=1.0, endSec=5.0),
        ],
    )
    octExcl = _buildOctaveShiftMap(gOverlap, {"piano_rh"}, measureDivs=96, totalMeasures=4, divisions=24, buckets=None)
    # Track active shift state chronologically: must never open a second shift while one is already active!
    active = 0
    startsSeen = 0
    for m in range(4):
        evByDiv = octExcl.get(("piano_rh", m), {})
        for d in sorted(evByDiv):
            for act in evByDiv[d]:
                if act in ("down", "up"):
                    assert active == 0, f"Simultaneous overlapping 8va/8vb detected at m={m}, d={d}: {octExcl}"
                    active += 1
                    startsSeen += 1
                elif act == "stop":
                    assert active == 1, f"Unbalanced stop at m={m}, d={d}: {octExcl}"
                    active -= 1
    assert startsSeen >= 1 and active == 0, f"Missing or unclosed octave shift: starts={startsSeen}, active={active}, {octExcl}"

    # (c) Odd /8 meter beat snapping relative to measure start (3/8: measureDivs=36, Bar 2 is [36..72])
    assert _snapToBeatOrBarline(58, divisions=24, measureDivs=36, tol=4) == 60
    assert _snapToBeatOrBarline(47, divisions=24, measureDivs=36, tol=4) == 47
    # 5/8 (measureDivs=60, Bar 2 is [60..120]): 82 snaps to 84 (60+24), 71 stays 71 (NOT 72!)
    assert _snapToBeatOrBarline(82, divisions=24, measureDivs=60, tol=4) == 84
    assert _snapToBeatOrBarline(71, divisions=24, measureDivs=60, tol=4) == 71
    # 9/8 (measureDivs=108, Bar 2 is [108..216]): 130 snaps to 132 (108+24), 119 stays 119 (NOT 120!)
    assert _snapToBeatOrBarline(130, divisions=24, measureDivs=108, tol=4) == 132
    assert _snapToBeatOrBarline(119, divisions=24, measureDivs=108, tol=4) == 119


def test_rf2b4_36_37_meter_scaled_time_to_abs_div_and_oob_expression_drop() -> None:
    """[RF2B4-36/37] Scale /8 beat grids cleanly in _timeToAbsDiv and skip out-of-range expressions without teleporting."""
    # RF2B4-36 (a): 6/8 with compound dotted-quarter beat grid (spb=0.5s -> dotted-quarter dt=0.75s, 2 beats/bar, 72 divs/bar)
    g68Comp = _baseGraph(
        tempoBpm=120.0,
        timeSigNum=6,
        timeSigDen=8,
        durationSec=6.0,
        beatTimesSec=[0.0, 0.75, 1.50, 2.25, 3.00],
    )
    assert _timeToAbsDiv(0.75, g68Comp, 24) == 36, f"6/8 compound Beat 2 mis-scaled: {_timeToAbsDiv(0.75, g68Comp, 24)}"
    assert _timeToAbsDiv(1.50, g68Comp, 24) == 72, f"6/8 compound Bar 2 mis-scaled: {_timeToAbsDiv(1.50, g68Comp, 24)}"

    # RF2B4-36 (b): 6/8 with eighth-note beat grid (dt=0.25s, 6 beats/bar, 72 divs/bar)
    g68Eighth = _baseGraph(
        tempoBpm=120.0,
        timeSigNum=6,
        timeSigDen=8,
        durationSec=6.0,
        beatTimesSec=[0.25 * k for k in range(13)],
    )
    assert _timeToAbsDiv(1.50, g68Eighth, 24) == 72, f"6/8 eighth-grid Bar 2 off by 2x: {_timeToAbsDiv(1.50, g68Eighth, 24)}"

    # RF2B4-36 (c): 5/8 with eighth-note beat grid (dt=0.25s, 5 beats/bar, 60 divs/bar) & 7/8 (84 divs/bar)
    g58 = _baseGraph(
        tempoBpm=120.0,
        timeSigNum=5,
        timeSigDen=8,
        durationSec=6.0,
        beatTimesSec=[0.25 * k for k in range(11)],
    )
    assert _timeToAbsDiv(1.25, g58, 24) == 60, f"5/8 Bar 2 mis-scaled: {_timeToAbsDiv(1.25, g58, 24)}"

    g78 = _baseGraph(
        tempoBpm=120.0,
        timeSigNum=7,
        timeSigDen=8,
        durationSec=6.0,
        beatTimesSec=[0.25 * k for k in range(15)],
    )
    assert _timeToAbsDiv(1.75, g78, 24) == 84, f"7/8 Bar 2 mis-scaled: {_timeToAbsDiv(1.75, g78, 24)}"

    # RF2B4-37: Out-of-range ExpressionEvent (measureNumber > totalMeasures or <= 0) must be skipped, NOT teleported to last bar
    gExpr = _baseGraph(
        expressions=[
            ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="dolce"),
            ExpressionEvent(instrumentId="piano_rh", measureNumber=99, text="furioso"),
        ]
    )
    gExpr.expressions.append(ExpressionEvent.model_construct(instrumentId="piano_lh", measureNumber=0, text="mesto"))
    exprMap = _buildExpressionMap(gExpr, totalMeasures=4)
    assert exprMap.get(("piano_rh", 0)) == ["dolce"]
    assert ("piano_rh", 3) not in exprMap, f"Out-of-range measureNumber=99 teleported to last bar: {exprMap}"
    assert ("piano_lh", 0) not in exprMap, f"Out-of-range measureNumber=0 teleported to bar 1: {exprMap}"


def test_b5_08_b5_11_urtext_pedal_isolated_blip_drop_and_boundary_tre_corde_advance() -> None:
    """[B5-11] Non-empty Bar 4 ending una_corda at exact barline @96 advances tre corde to Bar 5 @0."""
    gUna = _baseGraph(
        durationSec=12.0,
        pedals=[PedalEvent(ccNumber=67, pedalType="una_corda", startSec=0.0, endSec=8.0)],  # Bar 1..4 exact [0..384]
    )
    nonEmptyBuckets = {("piano_lh", 1, 3): [(48, 96, 45)]}
    _, unaMap = _buildPedalMaps(gUna, measureDivs=96, totalMeasures=6, divisions=24, buckets=nonEmptyBuckets)
    assert "tre corde" not in unaMap.get(3, {}).get(96, []), f"Boundary tre corde stayed at Bar 4 @96: {unaMap}"
    assert "tre corde" in unaMap.get(4, {}).get(0, []), f"Boundary tre corde did not advance to Bar 5 @0: {unaMap}"


def test_cp3a_zero_div_touching_hairpins_preserve_midpoint_and_hidden_flag() -> None:
    """Mid-measure touching hairpins [0..48] + [48..96] preserve exact midpoint posDiv=48 and explicit hidden flags."""
    gTouch = _baseGraph(
        durationSec=4.0,
        hairpins=[
            HairpinEvent(instrumentId="piano_rh", startSec=0.0, endSec=1.0, wedgeType="crescendo", hidden=True),
            HairpinEvent(instrumentId="piano_rh", startSec=1.0, endSec=2.0, wedgeType="diminuendo", hidden=False),
        ],
    )
    starts, stops = _buildWedgeMaps(gTouch, {"piano_rh"}, measureDivs=96, totalMeasures=2, divisions=24)
    assert starts[("piano_rh", 0)].get(0) == ("crescendo", True)
    assert stops[("piano_rh", 0)].get(48) is True, f"Mid-measure hidden stop lost at div 48: {stops}"
    assert 47 not in stops[("piano_rh", 0)], f"Legacy 1-div gap trim still active at div 47: {stops}"
    assert starts[("piano_rh", 0)].get(48) == ("diminuendo", False)
    assert stops[("piano_rh", 0)].get(96) is False


def test_phase3_d3_extreme_high_8va_peaks_detect_and_expand_safely() -> None:
    """D3: 2-note >=92 peak & 1-note >=95 peak emit 8va and expand to 1 safe beat without bracketing low notes."""
    piano = loadPreset("solo_piano")
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=92, onsetSec=0.50, offsetSec=0.62, velocity=90),
        NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=0.62, offsetSec=0.74, velocity=92),
        NoteEvent(instrumentId="piano_rh", midiPitch=95, onsetSec=2.50, offsetSec=2.62, velocity=96),
        # Non-extreme 2-note 88-89 peak (< 92, dur < 0.40s) stays unbracketed
        NoteEvent(instrumentId="piano_rh", midiPitch=88, onsetSec=4.50, offsetSec=4.62, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=89, onsetSec=4.62, offsetSec=4.74, velocity=85),
    ]
    shifts = detectOctaveShifts(notes, piano)
    assert len(shifts) == 2 and all(s.shiftType == "8va" for s in shifts)

    # Half-beat peak in Bar 0 Beat 2 [24..36] expands cleanly to Beat 2 [24..48] when Beat 2 notes >= 67;
    # Bar 1 Beat 2 [24..36] has a low note 60 (< 67) in [36..48] -> must NOT bracket low note!
    buckets = {
        ("piano_rh", 1, 0): [(0, 24, 60), (24, 30, 92), (30, 36, 93), (36, 48, 84), (48, 96, 64)],
        ("piano_rh", 1, 1): [(0, 24, 60), (24, 36, 95), (36, 48, 60), (48, 96, 64)],
    }
    g = _baseGraph(durationSec=8.0, octaveShifts=shifts)
    octMap = _buildOctaveShiftMap(g, {"piano_rh"}, measureDivs=96, totalMeasures=4, divisions=24, buckets=buckets)
    assert "down" in octMap.get(("piano_rh", 0), {}).get(24, [])
    assert "stop" in octMap.get(("piano_rh", 0), {}).get(48, [])
    assert ("piano_rh", 1) not in octMap

    # Zig-zag 8va (E6=88 -> G#5=80 -> F6=89 -> A5=81 -> F#6=90 -> B5=83 -> G6=91) stays ONE continuous span
    zigPitches = [88, 80, 89, 81, 90, 83, 91, 80]
    zigNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=round(k * 0.08, 4), offsetSec=round(k * 0.08 + 0.07, 4), velocity=90)
        for k, p in enumerate(zigPitches)
    ]
    zigShifts = detectOctaveShifts(zigNotes, piano)
    assert len(zigShifts) == 1 and zigShifts[0].shiftType == "8va"
    assert zigShifts[0].startSec == pytest.approx(0.0, abs=1e-4)
    assert zigShifts[0].endSec == pytest.approx(0.55, abs=1e-4)


def test_pizz_arco_heuristic_detector_bowed_strings_only_and_spiccato_guard() -> None:
    """Audio-free pizz./arco detector triggers on plucked chords/beats, switches back to arco, ignores bowed 16ths & piano."""
    cello = loadPreset("solo_cello")
    piano = loadPreset("solo_piano")

    # Bar 1 (0..2s): bowed 16th-note run (ioi=0.125s, dur=0.10s) -> must stay arco (0 pizz!)
    # Bar 2 (2..4s): 3 detached pizzicato chords (ioi=0.50s, dur=0.11s) -> emits pizz. at m2
    # Bar 3 (4..6s): sustained bowed chord (dur=0.90s) -> emits arco at m3
    celloNotes: list[NoteEvent] = []
    for k in range(16):
        t = round(k * 0.125, 4)
        celloNotes.append(NoteEvent(instrumentId="cello", midiPitch=50 + (k % 5), onsetSec=t, offsetSec=t + 0.10, rawDurationSec=0.10, velocity=80))
    for b in range(3):
        t = round(2.0 + b * 0.50, 4)
        for p in (44, 51, 58, 65):
            celloNotes.append(NoteEvent(instrumentId="cello", midiPitch=p, onsetSec=t, offsetSec=t + 0.11, rawDurationSec=0.11, velocity=88))
    celloNotes.append(NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=4.0, offsetSec=4.90, rawDurationSec=0.90, velocity=92))
    celloNotes.append(NoteEvent(instrumentId="cello", midiPitch=55, onsetSec=4.0, offsetSec=4.90, rawDurationSec=0.90, velocity=92))

    exprs = detectPizzArcoExpressions(celloNotes, cello, tempoBpm=120.0, timeSigNum=4, timeSigDen=4)
    assert [(e.instrumentId, e.measureNumber, e.text) for e in exprs] == [
        ("cello", 2, "pizz."),
        ("cello", 3, "arco"),
    ]

    # Non-string preset (solo_piano) never emits pizz./arco even on detached chords
    pianoNotes = [n.model_copy(update={"instrumentId": "piano_rh"}) for n in celloNotes]
    assert detectPizzArcoExpressions(pianoNotes, piano, tempoBpm=120.0) == []

    # Sparse isolated detached hits separated by >2.5 beats across bars must NOT falsely trigger pizz.
    sparseHits = [
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=0.10, rawDurationSec=0.10, velocity=84),
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=2.0, offsetSec=2.10, rawDurationSec=0.10, velocity=84),
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=4.0, offsetSec=4.10, rawDurationSec=0.10, velocity=84),
    ]
    assert detectPizzArcoExpressions(sparseHits, cello, tempoBpm=120.0) == []


def test_pizz_arco_acoustic_decay_detects_resonant_pizz_and_rejects_bowed_chords() -> None:
    """Resonant decaying pizz. chords (dur=0.65s, >10 dB drop) trigger pizz.->arco; flat bowed chords stay arco."""
    import numpy as np

    cello = loadPreset("solo_cello")
    sr = 22050
    durSec = 6.0
    tAll = np.arange(int(durSec * sr), dtype=np.float64) / float(sr)
    sigPizz = np.zeros_like(tAll)
    sigBowed = np.zeros_like(tAll)
    notes: list[NoteEvent] = []
    # Bar 1 (0..1.8s): sustained bowed chords (0 dB decay)
    # Bar 2 (1.8..3.6s): 3 resonant pizzicato chords (fast exponential decay -14 dB by 200ms, yet ringing 0.65s)
    # Bar 3 (3.6..5.4s): sustained bowed melody back to arco
    for k in range(3):
        t0 = k * 0.60
        m = (tAll >= t0) & (tAll < t0 + 0.55)
        tone = 0.25 * np.sin(2.0 * np.pi * 130.81 * (tAll[m] - t0))
        sigPizz[m] += tone
        sigBowed[m] += tone
        for p in (48, 55):
            notes.append(NoteEvent(instrumentId="cello", midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.55, rawDurationSec=0.55, velocity=90))
    for k in range(3):
        t0 = 1.80 + k * 0.60
        m = (tAll >= t0) & (tAll < t0 + 0.60)
        dt = tAll[m] - t0
        envDecay = np.exp(-dt / 0.08)
        sigPizz[m] += 0.35 * envDecay * np.sin(2.0 * np.pi * 116.54 * dt)
        sigBowed[m] += 0.25 * np.sin(2.0 * np.pi * 116.54 * dt)
        for p in (46, 53, 58):
            notes.append(NoteEvent(instrumentId="cello", midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.65, rawDurationSec=0.65, velocity=92))
    mEnd = (tAll >= 3.60) & (tAll < 5.20)
    sigPizz[mEnd] += 0.25 * np.sin(2.0 * np.pi * 220.0 * (tAll[mEnd] - 3.60))
    sigBowed[mEnd] += 0.25 * np.sin(2.0 * np.pi * 220.0 * (tAll[mEnd] - 3.60))
    notes.append(NoteEvent(instrumentId="cello", midiPitch=57, onsetSec=3.60, offsetSec=5.20, rawDurationSec=1.60, velocity=88))

    exprPizz = detectPizzArcoExpressions(
        notes, cello, tempoBpm=100.0, timeSigNum=3, timeSigDen=4, audio=sigPizz.astype(np.float32), sampleRate=sr
    )
    assert [(e.instrumentId, e.measureNumber, e.text) for e in exprPizz] == [
        ("cello", 2, "pizz."),
        ("cello", 3, "arco"),
    ]
    exprBowed = detectPizzArcoExpressions(
        notes, cello, tempoBpm=100.0, timeSigNum=3, timeSigDen=4, audio=sigBowed.astype(np.float32), sampleRate=sr
    )
    assert exprBowed == [], f"Sustained bowed chords falsely marked pizz.: {exprBowed}"

