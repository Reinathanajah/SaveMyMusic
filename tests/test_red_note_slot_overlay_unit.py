from __future__ import annotations

import pytest

from engine.coupled.DampedBeliefReinforcement import RedNoteDecision
from engine.coupled.RedNoteSlotOverlay import (
    _assertStreamBarZeroOverlap,
    _computeMeterContext,
    _inferBeatGridStep,
    _syncTrimmedBlackNotes,
    applyRedNoteSlotOverlay,
)
from engine.Schema import CandidateNoteGraph, NoteEvent, QuantizedSlot

_VALID_ENGRAVABLE_DIVS = frozenset({3, 4, 6, 8, 9, 12, 16, 18, 24, 36, 48, 72, 96})


def _makeDecision(
    measureNumber: int = 1,
    beatInBar: int = 0,
    slotIndex: int = 0,
    instrumentId: str = "piano_rh",
    midiPitch: int = 72,
    onsetSec: float = 0.0,
    expectedDurSec: float = 0.125,
    sourceKind: str = "S1_subset4",
) -> RedNoteDecision:
    return RedNoteDecision(
        measureNumber=measureNumber,
        beatInBar=beatInBar,
        slotIndex=slotIndex,
        instrumentId=instrumentId,
        midiPitch=midiPitch,
        onsetSec=onsetSec,
        expectedDurSec=expectedDurSec,
        sourceKind=sourceKind,
        witnessCount=3,
        contraCount=0,
        witnessBars=(2, 3, 4),
        acousticChannel="A1_signal",
        acousticZScore=1.8,
        bpDeltaNats=0.3,
        finalLogOdds=2.2,
        posteriorProb=0.90,
        reason="fx145_unit",
    )


def test_fx145_1a_infer_beat_grid_step_triplet_1_12_and_32nd_1_32() -> None:
    """[FX145.1|FATAL] Pure triplet (1/12, step=8) and 32nd (1/32, step=3) beats must not collapse to 1/24 or 1/16."""
    tripletTagged = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=0, endDiv=8, gridName="1/12"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=8, endDiv=16, gridName="1/12"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=67, startDiv=16, endDiv=24, gridName="1/12"),
    ]
    assert _inferBeatGridStep(tripletTagged, "S1_subset4") == 8

    tripletByOffsets = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=24, endDiv=32, gridName="1/16"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=67, startDiv=40, endDiv=48, gridName="1/16"),
    ]
    assert _inferBeatGridStep(tripletByOffsets, "S1_subset4") == 8

    thirtySecondSlots = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=0, endDiv=3, gridName="1/32"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=62, startDiv=3, endDiv=6, gridName="1/32"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=9, endDiv=12, gridName="1/32"),
    ]
    assert _inferBeatGridStep(thirtySecondSlots, "S1_subset4") == 3

    sextupletSlots = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=0, endDiv=4, gridName="1/24"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=62, startDiv=4, endDiv=8, gridName="1/24"),
    ]
    assert _inferBeatGridStep(sextupletSlots, "S1_subset4") == 4


def test_fx145_1b_odd_eighth_meters_measure_divs_and_no_drift() -> None:
    """[FX145.1|FATAL] Odd-eighth meters (3/8, 5/8, 7/8, 9/8, 11/8) must use exact measureDivs with 0 bar drift."""
    for num, expMeasureDivs, targetBeat in ((3, 36, 2), (5, 60, 4), (7, 84, 6), (9, 108, 8), (11, 132, 10)):
        # 3 measures at 120 BPM (eighth note = 0.25s, quarter = 0.5s); beatTimesSec ticks in eighth notes
        nEighths = 3 * num
        bts = [round(k * 0.25, 4) for k in range(nEighths + 1)]
        bar1Slot = QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=0, endDiv=12, gridName="1/16")
        g = CandidateNoteGraph(
            presetName="solo_piano",
            durationSec=bts[-1],
            tempoBpm=120.0,
            timeSigNum=num,
            timeSigDen=8,
            beatTimesSec=bts,
            quantizedSlots=[bar1Slot],
            notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.25, velocity=80)],
        )
        # Target bar 3, last eighth-note beat (targetBeat = num - 1) -> exact startDiv inside Bar 3 [2*mDivs, 3*mDivs)
        mBase = 2 * expMeasureDivs
        tOn = round((2 * num + targetBeat) * 0.25, 4)
        dec = _makeDecision(measureNumber=3, beatInBar=targetBeat, slotIndex=0, midiPitch=74, onsetSec=tOn, expectedDurSec=0.25, sourceKind="S3_vertical_octave")
        ov = applyRedNoteSlotOverlay(g, g, [dec], totalMeasuresA=3)
        assert len(ov.records) == 1, f"{num}/8 failed to place Bar 3 beat {targetBeat}: {ov}"
        rec = ov.records[0]
        assert mBase <= rec.startDiv < mBase + expMeasureDivs, (
            f"{num}/8 drifted outside Bar 3 [{mBase}, {mBase + expMeasureDivs}): got {rec.startDiv}"
        )
        assert rec.startDiv == mBase + targetBeat * 12, (
            f"{num}/8 wrong beat offset: expected {mBase + targetBeat * 12}, got {rec.startDiv}"
        )


def test_fx145_1c_s3_voice2_and_fallback_plus_quintuplet_placement() -> None:
    """[FX145.1|FATAL] S3 pairs Voice-2 chords & uses onsetSec fallback; quintuplet S1 places slot 4 near 0.80 beat."""
    # 1. S3 pairing with a Voice-2 chord (Voice 1 holds whole note [0, 96))
    slotsV2 = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=84, startDiv=0, endDiv=96, gridName="1/16", dynamic="p", velocity=64),
        QuantizedSlot(instrumentId="piano_rh", voice=2, midiPitch=60, startDiv=24, endDiv=36, gridName="1/16", dynamic="mf", velocity=82),
    ]
    gV2 = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, quantizedSlots=slotsV2)
    decS3V2 = _makeDecision(measureNumber=1, beatInBar=1, slotIndex=0, midiPitch=72, onsetSec=0.5, expectedDurSec=0.25, sourceKind="S3_vertical_octave")
    ovV2 = applyRedNoteSlotOverlay(gV2, gV2, [decS3V2], totalMeasuresA=1)
    assert len(ovV2.records) == 1
    assert ovV2.records[0].overlayMode == "mode3_mixed_chord" and ovV2.records[0].voice == 2 and ovV2.records[0].startDiv == 24

    # 2. Quintuplet S1 (5 equal slots per 0.5s beat -> expectedDurSec=0.10, slot 4 at onset=0.40s -> ~19.2 divs, NOT 16!)
    gQuint = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        quantizedSlots=[QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=0, endDiv=6, gridName="1/16")],
    )
    decQuint = _makeDecision(measureNumber=1, beatInBar=0, slotIndex=4, midiPitch=76, onsetSec=0.40, expectedDurSec=0.10, sourceKind="S1_subset4")
    ovQ = applyRedNoteSlotOverlay(gQuint, gQuint, [decQuint], totalMeasuresA=1)
    assert len(ovQ.records) == 1
    assert ovQ.records[0].startDiv >= 18, f"Quintuplet slot 4 forced onto sextuplet div 16: got {ovQ.records[0].startDiv}"


def test_fx145_2a_mode2_protects_cross_bar_tie_grid_mismatch_and_caps_red_dur() -> None:
    """[FX145.2|FATAL] Mode 2 must never break cross-bar ties, chop mismatched grids, silently mutate notesB, or bloat red dur."""
    # 1. Cross-bar tied black slot [84, 108) across barline 96 -> MUST NOT be truncated by Mode 2!
    tiedBlack = QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=72, startDiv=84, endDiv=108, gridName="1/24", dynamic="mf", velocity=80)
    gTie = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, quantizedSlots=[tiedBlack],
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=1.75, offsetSec=2.25, velocity=80)],
    )
    decTie = _makeDecision(measureNumber=1, beatInBar=3, slotIndex=4, midiPitch=76, onsetSec=1.8333, expectedDurSec=0.0833, sourceKind="S1_subset4")
    ovTie = applyRedNoteSlotOverlay(gTie, gTie, [decTie], totalMeasuresA=2)
    blackAfter = [sl for sl in ovTie.graphB.quantizedSlots if not sl.isAdvisoryRedNote and sl.midiPitch == 72]
    assert len(blackAfter) == 1 and blackAfter[0].endDiv == 108, f"Cross-bar tie destroyed by Mode 2: {blackAfter}"
    assert ovTie.records and ovTie.records[0].overlayMode == "mode4_voice2_fallback"

    # 2. Grid-mismatch black slot [0, 12) on 1/16 with 1/24 red note at startDiv=4 -> MUST NOT chop 1/16 note!
    straightBlack = QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=0, endDiv=12, gridName="1/16", dynamic="mf", velocity=80)
    gGrid = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, quantizedSlots=[straightBlack])
    decSext = _makeDecision(measureNumber=1, beatInBar=0, slotIndex=1, midiPitch=69, onsetSec=0.0833, expectedDurSec=0.0833, sourceKind="S1_subset4")
    ovGrid = applyRedNoteSlotOverlay(gGrid, gGrid, [decSext], totalMeasuresA=1)
    blackGridAfter = [sl for sl in ovGrid.graphB.quantizedSlots if not sl.isAdvisoryRedNote and sl.midiPitch == 64]
    assert blackGridAfter[0].endDiv == 12 and blackGridAfter[0].gridName == "1/16", f"Grid-mismatched black note chopped: {blackGridAfter}"

    # 3. Single red note inside eligible stretched 1/24 slot [0, 16) at absStart=4 -> red dur must be 4 (NOT bloated 12!), notesB synced & audited!
    stretchedBlack = QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=72, startDiv=0, endDiv=16, gridName="1/24", dynamic="mf", velocity=80)
    gStretch = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, quantizedSlots=[stretchedBlack],
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=round(16 / 48.0, 4), velocity=80)],
    )
    ovSt = applyRedNoteSlotOverlay(gStretch, gStretch, [decSext], totalMeasuresA=1)
    assert ovSt.records and ovSt.records[0].overlayMode == "mode2_stretched_split"
    assert ovSt.records[0].endDiv - ovSt.records[0].startDiv == 4, (
        f"Mode 2 bloated single red note to {ovSt.records[0].endDiv - ovSt.records[0].startDiv} divs!"
    )
    blackNoteAfter = [n for n in ovSt.graphB.notes if not n.isAdvisoryRedNote and n.midiPitch == 72][0]
    assert abs(blackNoteAfter.offsetSec - (4.0 / 48.0)) < 0.01, f"Mode 2 left black NoteEvent unsynced: {blackNoteAfter}"
    assert len(ovSt.trimmedBlackSlots) == 1


def test_fx145_2b_mode1_and_mode4_engravable_durations_only_and_multi_voice() -> None:
    """[FX145.2|FATAL] Mode 1 & Mode 4 never emit non-musical 5/7/11 div durations and support Voices 2..4."""
    # Mode 1 rest gaps of 5 divs ([6, 11)), 7 divs ([24, 31)), and 11 divs ([48, 59))
    slotsGap = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=0, endDiv=6, gridName="1/16"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=62, startDiv=11, endDiv=24, gridName="1/16"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=31, endDiv=48, gridName="1/16"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=65, startDiv=59, endDiv=72, gridName="1/16"),
    ]
    gGap = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, quantizedSlots=slotsGap)
    decsGap = [
        _makeDecision(1, 0, 1, "piano_rh", 70, 0.125, 0.125, "S3_vertical_octave"),  # gap [6, 11) = 5 divs
        _makeDecision(1, 1, 0, "piano_rh", 71, 0.500, 0.166, "S1_subset4"),          # gap [24, 31) = 7 divs
        _makeDecision(1, 2, 0, "piano_rh", 73, 1.000, 0.250, "S3_vertical_octave"),  # gap [48, 59) = 11 divs
    ]
    ovGap = applyRedNoteSlotOverlay(gGap, gGap, decsGap, totalMeasuresA=1)
    assert len(ovGap.records) >= 2
    for rec in ovGap.records:
        dur = rec.endDiv - rec.startDiv
        assert dur in _VALID_ENGRAVABLE_DIVS, f"Non-engravable red duration {dur} divs in {rec}"

    # Multi-voice fallback: Voice 1 and Voice 2 BOTH occupied across [0, 24) -> red note placed in Voice 3!
    slotsPoly = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=0, endDiv=24, gridName="1/16"),
        QuantizedSlot(instrumentId="piano_rh", voice=2, midiPitch=64, startDiv=0, endDiv=24, gridName="1/16"),
    ]
    gPoly = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, quantizedSlots=slotsPoly)
    decPoly = _makeDecision(1, 0, 1, "piano_rh", 79, 0.125, 0.125, "S1_subset4")
    ovPoly = applyRedNoteSlotOverlay(gPoly, gPoly, [decPoly], totalMeasuresA=1)
    assert len(ovPoly.records) == 1 and ovPoly.records[0].voice == 3, f"Multi-voice fallback failed to use Voice 3: {ovPoly.records}"


def test_fx145_3a_slot_note_sync_and_notes_per_instrument_recompute() -> None:
    """[FX145.3|FATAL] Inserted QuantizedSlot & NoteEvent must match 100% in timing/dynamic/velocity/voice & recompute counts."""
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=108, dynamic="ff")],
        quantizedSlots=[QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=0, endDiv=24, gridName="1/16", dynamic="ff", velocity=108)],
        notesPerInstrument={"piano_rh": 999},  # deliberately stale count!
    )
    # Decision has raw onsetSec=1.019 (off-grid) and expectedDurSec=0.25 -> snapped to [48, 52) => [1.0000, 1.0833) at 120 BPM
    dec = _makeDecision(1, 2, 0, "piano_rh", 81, onsetSec=1.019, expectedDurSec=0.25, sourceKind="S1_subset4")
    ov = applyRedNoteSlotOverlay(g, g, [dec], totalMeasuresA=1)
    assert len(ov.records) == 1
    redSlot = [sl for sl in ov.graphB.quantizedSlots if sl.isAdvisoryRedNote][0]
    redNote = [n for n in ov.graphB.notes if n.isAdvisoryRedNote][0]

    assert redNote.dynamic == redSlot.dynamic == "ff", f"Dynamic split-brain: note={redNote.dynamic} vs slot={redSlot.dynamic}"
    assert redNote.velocity == redSlot.velocity == 108, f"Velocity split-brain: note={redNote.velocity} vs slot={redSlot.velocity}"
    assert redNote.voice == redSlot.voice
    expOn = round((redSlot.startDiv / 24.0) * 0.5, 4)
    expOff = round((redSlot.endDiv / 24.0) * 0.5, 4)
    assert abs(redNote.onsetSec - expOn) < 1e-3 and abs(redNote.offsetSec - expOff) < 1e-3, (
        f"Timing split-brain: note=[{redNote.onsetSec}, {redNote.offsetSec}] vs slot=[{expOn}, {expOff}]"
    )
    assert ov.graphB.notesPerInstrument == {"piano_rh": 2}, f"Stale notesPerInstrument not recomputed: {ov.graphB.notesPerInstrument}"


def test_fx145_3b_assert_bar_overflow_alive_and_zero_decisions_safe() -> None:
    """[FX145.3|FATAL] Bar overflow assertion must actually trigger; 0 decisions returns graphB safely without crashing."""
    # 1. Dead assertion bug: span ending at 108 > measureDivs=96 MUST raise AssertionError!
    with pytest.raises(AssertionError, match="overflow"):
        _assertStreamBarZeroOverlap(("piano_rh", 1, 0), [(0, 24), (24, 108)], measureDivs=96)

    # 2. 0 WP-E2 decisions with pre-existing Track-A quantizer overlap on untouched graphB MUST NOT crash!
    overlapSlots = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=0, endDiv=30, gridName="1/16"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=24, endDiv=48, gridName="1/16"),
    ]
    gUntouched = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, quantizedSlots=overlapSlots)
    ovZero = applyRedNoteSlotOverlay(gUntouched, gUntouched, [], totalMeasuresA=1)
    assert ovZero.records == [] and ovZero.graphB is gUntouched

    # 3. Empty quantizedSlots with black notes present: must NOT emit red-only quantizedSlots!
    gNoQuant = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80)],
        quantizedSlots=[],
    )
    ovEmptyQ = applyRedNoteSlotOverlay(gNoQuant, gNoQuant, [_makeDecision(1, 2, 0, "piano_rh", 81, 1.0, 0.25)], totalMeasuresA=1)
    assert ovEmptyQ.graphB.quantizedSlots == [], f"Created red-only quantizedSlots when black notes unquantized: {ovEmptyQ.graphB.quantizedSlots}"


def test_rf2b4_09_infer_beat_grid_step_preserves_binary_16th_on_compound_6_8() -> None:
    """[RF2B4-09|HIGH] Binary 1/16 slots in 6/8 dotted-quarter beat must infer step=6, placing slot 3 at div 18."""
    slots68 = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60 + k, startDiv=k * 6, endDiv=(k + 1) * 6, gridName="1/16")
        for k in (0, 1, 2, 4, 5)
    ]
    assert _inferBeatGridStep(slots68, "S1_subset4") == 6

    g68 = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=3.0,
        tempoBpm=120.0,
        timeSigNum=6,
        timeSigDen=8,
        beatTimesSec=[0.0, 0.75, 1.5, 2.25, 3.0],
        quantizedSlots=slots68,
    )
    dec = _makeDecision(1, 0, 3, "piano_rh", 74, onsetSec=0.375, expectedDurSec=0.125, sourceKind="S1_subset4")
    ov = applyRedNoteSlotOverlay(g68, g68, [dec], totalMeasuresA=2)
    assert len(ov.records) == 1
    assert ov.records[0].startDiv == 18 and ov.records[0].endDiv == 24, f"6/8 binary 1/16 mis-snapped: {ov.records[0]}"


def test_rf2b4_10_sync_trimmed_black_never_inflates_staccato_and_rejects_bad_tempo() -> None:
    """[RF2B4-10|MED] _syncTrimmedBlackNotes must never inflate staccato offsetSec; _computeMeterContext validates tempoBpm."""
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0)
    staccato = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.05, velocity=80)
    notesB = [staccato]
    _syncTrimmedBlackNotes(notesB, [("piano_rh", 1, 72, 0, 16, 4)], g, 24)
    assert notesB[0].offsetSec == 0.05, f"Staccato note was inflated from 0.05s to {notesB[0].offsetSec}s!"

    longNote = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.3333, velocity=80)
    notesLong = [longNote]
    _syncTrimmedBlackNotes(notesLong, [("piano_rh", 1, 72, 0, 16, 4)], g, 24)
    assert abs(notesLong[0].offsetSec - (4.0 / 48.0)) < 1e-3

    for badBpm in (0.0, -90.0, float("nan"), float("inf"), True):
        badG = g.model_copy(update={"tempoBpm": badBpm})
        with pytest.raises(ValueError, match="tempoBpm"):
            _computeMeterContext(badG)

