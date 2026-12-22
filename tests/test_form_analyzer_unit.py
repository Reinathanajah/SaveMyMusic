from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from engine.Config import loadPreset
from engine.Schema import CandidateNoteGraph, FormMarkerEvent, NoteEvent
from engine.structure.FormAnalyzer import (
    _beatToSec,
    _buildBarChromaRhythmFeatures,
    _clustersInWindow,
    _detectOrchestralRehearsalMarkers,
    _detectSsmRepeatMarkers,
    _estimateTotalMeasures,
    _measureIndexForSec,
    _snapOctaveEndpoints,
    analyzeMusicalForm,
    detectOctaveShifts,
)


def test_fx53_ssm_repeat_markers_volta_closure_ending2_location_and_16bars() -> None:
    """FX53.1: Close ending_1/ending_2 voltas, place ending_2 at startM+L+1 (not +2L-1), support totalMeasures==16 & 2nd repeat."""
    # 1) Exact 16-bar repeat (8+8) must NOT be missed by off-by-one range(0, totalMeasures - 16)
    ssm16 = np.eye(16, dtype=np.float64)
    for k in range(8):
        ssm16[k, k + 8] = ssm16[k + 8, k] = 0.99
    m16: list[FormMarkerEvent] = []
    _detectSsmRepeatMarkers(ssm16, 16, m16, set())
    types16 = {(m.measureNumber, m.markerType, m.placement) for m in m16}
    assert (1, "repeat_start", "left") in types16 and (8, "repeat_end", "right") in types16, (
        f"16-bar exact 8+8 repeat missed: {m16}"
    )

    # 2) 18-bar repeat (8+8) with different 2-bar ending (tailSim < 0.85):
    #    ending_1 must OPEN at Bar 7 (left) AND CLOSE at Bar 8 (right);
    #    ending_2 must OPEN at Bar 9 (startM+L+1, NOT Bar 15!) AND CLOSE at Bar 10 (right)!
    ssmVolta = np.eye(18, dtype=np.float64)
    for k in range(6):
        ssmVolta[k, k + 8] = ssmVolta[k + 8, k] = 0.98
    ssmVolta[6, 14] = ssmVolta[14, 6] = 0.20
    ssmVolta[7, 15] = ssmVolta[15, 7] = 0.20
    mVolta: list[FormMarkerEvent] = []
    _detectSsmRepeatMarkers(ssmVolta, 18, mVolta, set())
    vSet = {(m.measureNumber, m.markerType, m.placement) for m in mVolta}
    assert (7, "ending_1", "left") in vSet and (8, "ending_1", "right") in vSet, f"Unclosed ending_1 volta: {mVolta}"
    assert (9, "ending_2", "left") in vSet and (10, "ending_2", "right") in vSet, (
        f"ending_2 wrong bar or unclosed (expected Bar 9..10): {mVolta}"
    )

    # 3) 32-bar score with TWO separate 8+8 repeats must detect BOTH (no premature return!)
    ssm32 = np.eye(32, dtype=np.float64)
    for k in range(8):
        ssm32[k, k + 8] = ssm32[k + 8, k] = 0.99
        ssm32[16 + k, 24 + k] = ssm32[24 + k, 16 + k] = 0.99
    m32: list[FormMarkerEvent] = []
    _detectSsmRepeatMarkers(ssm32, 32, m32, set())
    starts32 = sorted(m.measureNumber for m in m32 if m.markerType == "repeat_start")
    assert starts32 == [1, 17], f"Second repeat dropped by early return: {starts32}"


def test_fx53_rehearsal_markers_no_diagonal_bias_silence_and_above_6_letters() -> None:
    """FX53.2a: Orthogonal/silent bars emit 0 rehearsal letters (no +0.250 diagonal bias) & symphonies support >6 (A..Z)."""
    # 1) Pure identity matrix (0% off-diagonal similarity) must emit ZERO rehearsal letters!
    mOrth: list[FormMarkerEvent] = []
    _detectOrchestralRehearsalMarkers(np.eye(32, dtype=np.float64), 32, mOrth, set())
    assert mOrth == [], f"Diagonal +0.250 bias fabricated rehearsal letters on orthogonal bars: {mOrth}"

    # 2) Uniform music with a 4-bar silent grand pause (bars 12..15 zero) must NOT put letter 'A' on silence!
    ssmPause = np.ones((32, 32), dtype=np.float64)
    ssmPause[12:16, :] = 0.0
    ssmPause[:, 12:16] = 0.0
    mPause: list[FormMarkerEvent] = []
    _detectOrchestralRehearsalMarkers(ssmPause, 32, mPause, set())
    assert all(m.measureNumber not in (13, 14, 15, 16) for m in mPause), (
        f"Rehearsal letter placed on silent grand pause: {mPause}"
    )

    # 3) Long 160-bar symphony with 10 distinct 16-bar sections must emit > 6 rehearsal letters (beyond A..F!)
    nSec, secLen = 10, 16
    totalM = nSec * secLen
    ssmSym = np.zeros((totalM, totalM), dtype=np.float64)
    for s in range(nSec):
        ssmSym[s * secLen : (s + 1) * secLen, s * secLen : (s + 1) * secLen] = 1.0
    mSym: list[FormMarkerEvent] = []
    _detectOrchestralRehearsalMarkers(ssmSym, totalM, mSym, set())
    letters = [m.label for m in mSym if m.markerType == "rehearsal"]
    assert len(letters) >= 8 and letters[0] == "A" and letters[7] == "H", (
        f"Rehearsal letters capped at 6 (A..F) instead of A..Z: {letters}"
    )


def test_fx53_bar_chroma_rhythm_features_pitch_below_21_and_12d_vs_4d_balance() -> None:
    """FX53.2b: midiPitch < 21 produces non-negative features (SSM in [0,1]) and 12D chroma dominates over 4D scalars."""
    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=12, onsetSec=0.0, offsetSec=0.5, velocity=100),
        NoteEvent(instrumentId="piano_rh", midiPitch=100, onsetSec=2.0, offsetSec=2.5, velocity=120),
    ]
    graph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=4.0, beatTimesSec=[k * 0.5 for k in range(8)], notes=notes,
    )
    feats = _buildBarChromaRhythmFeatures(graph, totalMeasures=2)
    assert float(np.min(feats)) >= 0.0, f"midiPitch<21 produced negative feature {float(np.min(feats)):.4f}"
    ssm = feats @ feats.T
    assert float(np.min(ssm)) >= -1e-9

    # Two bars with orthogonal harmony (C major vs F# major) at identical register/velocity/density
    # must have low cosine similarity (< 0.35), NOT dominated by 80% 4D scalar energy!
    cNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=0.0 + i * 0.4, offsetSec=0.35 + i * 0.4, velocity=110)
        for i, p in enumerate((60, 64, 67, 72))
    ]
    fsNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=2.0 + i * 0.4, offsetSec=2.35 + i * 0.4, velocity=110)
        for i, p in enumerate((61, 66, 70, 73))
    ]
    gOrth = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=4.0, beatTimesSec=[k * 0.5 for k in range(8)], notes=cNotes + fsNotes,
    )
    fOrth = _buildBarChromaRhythmFeatures(gOrth, totalMeasures=2)
    cosOrth = float(np.dot(fOrth[0], fOrth[1]))
    assert cosOrth < 0.35, f"4D scalars overwhelmed 12D orthogonal harmony: cos={cosOrth:.3f}"


def test_fx53_bar_bounds_guards_and_deterministic_marker_sort() -> None:
    """FX53.3: Guard timeSigDen==0, tempoBpm<=0, +inf/NaN, dup beatTimesSec, beatIdx<0, and deterministic sort."""
    badGraph = SimpleNamespace(
        timeSigNum=4,
        timeSigDen=0,
        tempoBpm=0.0,
        durationSec=float("inf"),
        beatTimesSec=[1.0, 1.0, 1.5, 2.0, 2.0],
        quantizedSlots=[],
        notes=[],
        leadInSec=0.0,
    )
    tot = _estimateTotalMeasures(badGraph)  # type: ignore[arg-type]
    assert tot >= 1
    mIdx = _measureIndexForSec(float("nan"), badGraph, tot)  # type: ignore[arg-type]
    assert 0 <= mIdx < tot
    tNeg = _beatToSec(-1.0, badGraph, spb=0.5)  # type: ignore[arg-type]
    tDupEnd = _beatToSec(6.0, badGraph, spb=0.5)  # type: ignore[arg-type]
    assert math.isfinite(tNeg) and tNeg >= 0.0 and tNeg < 1.0
    assert math.isfinite(tDupEnd) and tDupEnd > 2.0

    # Deterministic marker sort with markerType tie-breaker (same measure & placement)
    piano = loadPreset("solo_piano")
    bts = [k * 0.5 for k in range(18 * 4)]
    notes: list[NoteEvent] = []
    for bar in range(18):
        baseBar = bar - 8 if 8 <= bar < 14 else bar
        pitches = [60 + (baseBar % 7), 64 + (baseBar % 5)]
        for b in range(4):
            t0 = (bar * 4 + b) * 0.5
            for p in pitches:
                notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.4, velocity=85))
    gSort = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=36.0, beatTimesSec=bts, notes=notes,
    )
    m1, _ = analyzeMusicalForm(gSort, piano)
    m2, _ = analyzeMusicalForm(gSort, piano)
    assert [(x.measureNumber, x.placement, x.markerType, x.label) for x in m1] == [
        (x.measureNumber, x.placement, x.markerType, x.label) for x in m2
    ]
    keys1 = [(x.measureNumber, 0 if x.placement == "left" else 1, x.markerType, x.label) for x in m1]
    assert keys1 == sorted(keys1), f"Markers not sorted deterministically with markerType tie-breaker: {m1}"


def test_fx54_octave_shifts_post_trim_peak_minsafe_and_window_boundary() -> None:
    """FX54.1: Cancel 0-peak span after trim, honor caller minSafeHigh/highSustainMidi, & close -0.015s window hole."""
    piano = loadPreset("solo_piano")
    bts = [k * 0.5 for k in range(12)]

    # (a) Single peak G6 (91) sits right after unsafe C4 (60) in beat 0; after trimming beat 0,
    #     remaining notes are only C5..E5 (72..76 < 91) -> MUST cancel 8va (NOT emit 0-peak 8va!)
    notesPeakTrimmed = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.12, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=91, onsetSec=0.16, offsetSec=0.35, velocity=95),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.50, offsetSec=0.90, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=1.00, offsetSec=1.40, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=1.50, offsetSec=1.90, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=2.00, offsetSec=2.40, velocity=85),
    ]
    gTrim = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=4.0, beatTimesSec=bts, notes=notesPeakTrimmed,
    )
    assert detectOctaveShifts(gTrim, piano) == [], (
        f"Emitted 0-peak 8va after trimming peak note: {detectOctaveShifts(gTrim, piano)}"
    )

    # (b) Caller passing highSustainMidi=62 (below old hardcoded 67) must be honored!
    notesCustomSafe = [
        NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=0.0, offsetSec=0.45, velocity=92),
        NoteEvent(instrumentId="piano_rh", midiPitch=63, onsetSec=0.5, offsetSec=0.95, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.0, offsetSec=1.45, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=92, onsetSec=1.5, offsetSec=1.95, velocity=92),
    ]
    gCustom = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=4.0, beatTimesSec=bts, notes=notesCustomSafe,
    )
    shCustom = detectOctaveShifts(gCustom, piano, highTriggerMidi=91, highSustainMidi=62)
    assert len(shCustom) == 1 and shCustom[0].shiftType == "8va", (
        f"Hardcoded minSafeHigh=67 rejected caller highSustainMidi=62: {shCustom}"
    )

    # (c) Low C3 (48) at t=1.99s inside [0.00, 2.00] MUST be caught by _clustersInWindow (no -0.015s hole!)
    clusters = [(0.0, 0.4, 91, 91), (1.99, 2.2, 48, 48)]
    inside = _clustersInWindow(clusters, 0.0, 2.0)
    assert any(c[2] == 48 for c in inside), f"Low C3(48) at t=1.99s slipped past _clustersInWindow(-0.015s hole): {inside}"


def test_fx54_contrabass_no_false_8vb_safe_snap_and_red_note_exclusion() -> None:
    """FX54.2 & FX54.3: No false Contrabass 8vb, _snapOctaveEndpoints never cuts final note, & exclude red notes."""
    # (d) Contrabass normal E1..G1 (28..31) in chamber_strings MUST NOT trigger false 8vb
    chamber = loadPreset("chamber_strings")
    bts = [k * 0.5 for k in range(12)]
    cbNotes = [
        NoteEvent(instrumentId="contrabass", midiPitch=p, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.45, velocity=90)
        for k, p in enumerate((28, 29, 30, 31, 28, 30))
    ]
    gCb = CandidateNoteGraph(
        presetName="chamber_strings", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=4.0, beatTimesSec=bts, notes=cbNotes,
    )
    assert detectOctaveShifts(gCb, chamber) == [], (
        f"Contrabass E1..G1 wrongly triggered 8vb: {detectOctaveShifts(gCb, chamber)}"
    )

    # (e) _snapOctaveEndpoints must NOT chop off the final 0.20s of a run ending at t=1.20s (bE=2.4 -> NOT 2.0!)
    gSnap = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=4.0, beatTimesSec=bts, notes=[],
    )
    sSnap, eSnap = _snapOctaveEndpoints(0.0, 1.20, 1.05, gSnap, spb=0.5)
    assert eSnap >= 1.20 - 1e-4, f"_snapOctaveEndpoints chopped off final 0.20s via round(bE): {sSnap}..{eSnap}"

    # (f) Track-B isAdvisoryRedNote=True must NOT trigger 8va on Track A!
    piano = loadPreset("solo_piano")
    redNotes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=96, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.45,
            velocity=95, source="advisory_red_imputation", isAdvisoryRedNote=True,
        )
        for k in range(6)
    ]
    gRed = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=4.0, beatTimesSec=bts, notes=redNotes,
    )
    assert detectOctaveShifts(gRed, piano) == [], (
        f"Track-B advisory red notes wrongly triggered 8va: {detectOctaveShifts(gRed, piano)}"
    )


def test_rf2b2_11_6_8_eighth_beat_fermata_and_8va_bar_snap() -> None:
    """[RF2B2-11] 6/8 eighth-note beat grid resolves 6 beats/bar for both pre-transition fermata and 8va bar snapping."""
    from engine.Schema import TempoChangeEvent

    piano = loadPreset("solo_piano")
    # 6/8 @ quarter=120 BPM (spb=0.50s), eighth-note beatTimesSec spacing=0.25s -> 6 beats/bar!
    # Bar 1: beats 0..5 (0.00..1.50s), Bar 2: beats 6..11 (1.50..2.75s) with fermata hold 1.60s on beat 11->12 (4.35s)
    bts68 = [0.25 * k for k in range(12)] + [2.75 + 1.60 + 0.25 * k for k in range(18)]
    g68 = CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=120.0,
        timeSigNum=6,
        timeSigDen=8,
        durationSec=9.0,
        beatTimesSec=bts68,
        tempoChanges=[
            TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=120.0, label="Lento"),
            TempoChangeEvent(measureNumber=3, timeSec=4.35, tempoBpm=180.0, label="Allegro"),
        ],
        notes=[],
    )
    markers, _ = analyzeMusicalForm(g68, piano)
    fermatas = [m for m in markers if m.markerType == "fermata"]
    assert any(m.measureNumber == 2 for m in fermatas), f"Missed 6/8 Bar 2 fermata on 6-beat grid: {markers}"

    # 8va snap on uniform 6/8 eighth-note grid (bar 2 = beats 6..12 = 1.50..3.00s)
    bts68Uni = [0.25 * k for k in range(25)]
    g68Uni = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=6, timeSigDen=8,
        durationSec=6.0, beatTimesSec=bts68Uni, notes=[],
    )
    # Run starts near bar 2 (t=1.55s -> b=6.2), ends at t=3.30s (b=13.2) with last peak at 2.85s (b=11.4 <= 12.0)
    # With bpb=6 (Bar 2 = beats 6..12), barEFloor=12 (t=3.00s); with broken bpb=3, barEFloor=12 or b=9 differs!
    # Even clearer: run from t=0.80s (b=3.2, mid-bar 1!) to t=1.60s (b=6.4, peak at 1.40s b=5.6):
    # With bpb=6: barS=6 is far (|3.2-6|=2.8 > 0.35) -> snaps to beat 3 (0.75s), NOT bar 1.5;
    # and run from t=0.70s (b=2.8) with bpb=3 snapped to barS=3 (0.75s), while run ending at t=2.70s (b=10.8, peak=2.10 b=8.4)
    # under bpb=3 falsely snaps barEFloor=9 (2.25s < 2.70s!), whereas under bpb=6 barEFloor=6 < bSSnap=6 -> ceil(10.8)=11 (2.75s)!
    sSnap, eSnap = _snapOctaveEndpoints(1.52, 2.70, 2.10, g68Uni, spb=0.50)
    assert math.isclose(sSnap, 1.50, abs_tol=1e-4)
    assert eSnap >= 2.70 - 1e-4, f"6/8 8va snap used 3-beat half-bar and truncated run at 2.25s: {sSnap}..{eSnap}"
