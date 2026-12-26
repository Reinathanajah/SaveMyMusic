"""
Sprint 6 Isolated Unit Verification (`S6`: F16, F17, F18 — Zero-Loss DP Quantizer,
Pedal-Aware Raw-Duration Cap, Authentic 1/24 Sextuplets & Isolated 1/12 Triplets).
"""
from __future__ import annotations

from collections import defaultdict

from engine.conductor.BeamingRules import BeamableToken, computeMeasureBeams
from engine.conductor.RhythmQuantizer import (
    DIVISIONS_PER_QUARTER,
    quantizeGraphDp,
    selectOptimalBeatGridsDp,
)
from engine.Config import ConductorConfig, loadPreset
from engine.ropetree.RopeTree import RopeTree
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent, QuantizedSlot, RopeSlice


def test_s6_zero_loss_quantizer_and_ropetree() -> None:
    """FX136.1: Verify 3 rapid E5 re-articulations get strictly increasing non-overlapping startDivs and RopeTree keeps boundary notes."""
    preset = loadPreset("solo_piano")

    # 1. Rapid same-pitch re-articulations (35 ms apart) + cross-hand middle C MUST lose 0 notes!
    notes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=76, onsetSec=0.000, offsetSec=0.030,
            velocity=85, rawVelocity=85, rawDurationSec=0.030, source="hybrid_verified",
        ),
        NoteEvent(
            instrumentId="piano_rh", midiPitch=76, onsetSec=0.035, offsetSec=0.070,
            velocity=88, rawVelocity=88, rawDurationSec=0.035, source="hybrid_verified",
        ),
        NoteEvent(
            instrumentId="piano_rh", midiPitch=76, onsetSec=0.075, offsetSec=0.120,
            velocity=90, rawVelocity=90, rawDurationSec=0.045, source="hybrid_verified",
        ),
        # Cross-hand re-articulation of middle C separated by 35 ms -> must keep BOTH!
        NoteEvent(
            instrumentId="piano_lh", midiPitch=60, onsetSec=0.500, offsetSec=0.530,
            velocity=82, rawVelocity=82, rawDurationSec=0.030, source="hybrid_verified",
        ),
        NoteEvent(
            instrumentId="piano_rh", midiPitch=60, onsetSec=0.535, offsetSec=0.620,
            velocity=84, rawVelocity=84, rawDurationSec=0.085, source="hybrid_verified",
        ),
    ]
    g = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=2.0,
        tempoBpm=120.0,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0],
        notes=notes,
    )
    gq, _ = quantizeGraphDp(g, cfg=ConductorConfig())
    assert len(gq.quantizedSlots) == len(notes), (
        f"Quantizer dropped notes on dense re-articulation: {len(gq.quantizedSlots)} != {len(notes)}"
    )

    e5Slots = sorted([s for s in gq.quantizedSlots if s.midiPitch == 76], key=lambda s: s.startDiv)
    assert len(e5Slots) == 3, f"Expected 3 E5 re-articulation slots, got {e5Slots}"
    assert e5Slots[0].startDiv < e5Slots[1].startDiv < e5Slots[2].startDiv, (
        f"E5 re-articulations collapsed onto duplicate startDivs: {[s.startDiv for s in e5Slots]}"
    )
    assert e5Slots[0].endDiv <= e5Slots[1].startDiv and e5Slots[1].endDiv <= e5Slots[2].startDiv, (
        f"E5 re-articulations overlap: {[(s.startDiv, s.endDiv) for s in e5Slots]}"
    )

    c4Hands = {s.instrumentId for s in gq.quantizedSlots if s.midiPitch == 60}
    assert c4Hands == {"piano_lh", "piano_rh"}, f"Cross-hand C4 lost one hand: {c4Hands}"

    # 2. RopeTree slice-boundary re-articulated hybrid notes MUST NEVER be deleted by flattenNotes()
    s0 = RopeSlice(
        sliceIndex=0, startMeasure=1, endMeasure=2, startSec=0.0, endSec=4.0,
        notes=[
            NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=3.91, offsetSec=3.98, velocity=90, source="hybrid_verified")
        ],
    )
    s1 = RopeSlice(
        sliceIndex=1, startMeasure=3, endMeasure=4, startSec=4.0, endSec=8.0,
        notes=[
            NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=4.01, offsetSec=4.09, velocity=92, source="hybrid_verified")
        ],
    )
    flat = RopeTree.fromSlices([s0, s1], preset).flattenNotes()
    assert len(flat) == 2, f"RopeTree.flattenNotes() falsely merged boundary hybrid notes: {len(flat)} != 2"
    assert [round(n.onsetSec, 2) for n in flat] == [3.91, 4.01], (
        f"Boundary hybrid onsets distorted: {[n.onsetSec for n in flat]}"
    )


def test_s6_tuplet_grid_wraparound_and_beaming() -> None:
    """FX136.1: Verify isolated 1/12 triplet, rolled-dyad 1/24 guard, and ALL 6 sextuplet beam indices (0..5)."""
    beat = 0.5  # 120 BPM
    bts = [k * beat for k in range(5)]

    # Bar 1: Beat 1=1/16, Beat 2=isolated 3:2 triplet WITH -5 ms early Beat 3 downbeat wraparound
    notesTrip = [
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.000, offsetSec=0.25, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=0.502, offsetSec=0.64, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=0.667, offsetSec=0.80, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.833, offsetSec=0.96, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=0.995, offsetSec=1.35, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=1.500, offsetSec=1.90, velocity=85),
    ]
    gridsLh = selectOptimalBeatGridsDp(notesTrip, 120.0, 4, beatTimesSec=bts)
    assert gridsLh == ["1/16", "1/12", "1/16", "1/16"], (
        f"Expected isolated 1/12 triplet on beat 1 only, got {gridsLh}"
    )

    # Bar 2: 1/24 sextuplet cascade WITH 1 slightly rolled 12 ms dyad -> MUST stay '1/24'
    notesSext: list[NoteEvent] = []
    for b in range(4):
        for k in range(6):
            t0 = (b + k / 6.0) * beat
            notesSext.append(
                NoteEvent(instrumentId="piano_rh", midiPitch=72 + (k % 5), onsetSec=t0, offsetSec=t0 + 0.075, velocity=88)
            )
            if b == 1 and k == 3:
                notesSext.append(
                    NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=t0 + 0.012, offsetSec=t0 + 0.075, velocity=80)
                )
    gridsRh = selectOptimalBeatGridsDp(notesSext, 120.0, 4, beatTimesSec=bts)
    assert all(g == "1/24" for g in gridsRh), (
        f"Rolled dyad inside sextuplet cascade triggered false 1/32 or 1/16 flip: {gridsRh}"
    )

    # Verify ALL 6 indices (0..5) of a beamed sextuplet have continuous Level 1 & Level 2 beams
    sextToks = [BeamableToken(k * 4, 4, "16th", isRest=False) for k in range(6)]
    beams = computeMeasureBeams(sextToks, 4, 4, DIVISIONS_PER_QUARTER)
    expectedBeams = (
        [[(1, "begin"), (2, "begin")]]
        + [[(1, "continue"), (2, "continue")]] * 4
        + [[(1, "end"), (2, "end")]]
    )
    assert beams == expectedBeams, f"6-note sextuplet beams mismatch across indices 0..5: got {beams}"


def _indexSlotsByStart(slots: list[QuantizedSlot]) -> dict[int, list[QuantizedSlot]]:
    byStart: dict[int, list[QuantizedSlot]] = defaultdict(list)
    for sl in slots:
        byStart[sl.startDiv].append(sl)
    return byStart


def test_s6_raw_duration_cap_and_barline_guard() -> None:
    """FX136.2: Use defaultdict(list), check lower+upper duration bounds, Bar 2 @108, and pedal-aware contrast."""
    preset = loadPreset("solo_piano")
    beat = 0.5  # 120 BPM (4/4 = 2.0 s/bar)
    bts = [k * beat for k in range(9)]

    notes = [
        # Bar 1 Beat 1 (startDiv=0): unpedaled crisp 75 ms strike -> cap in [3..12] divs
        NoteEvent(
            instrumentId="piano_lh", midiPitch=45, onsetSec=0.00, offsetSec=0.075,
            velocity=85, rawVelocity=85, rawDurationSec=0.075,
        ),
        # Bar 1 Beat 2 (startDiv=24): genuine 480 ms sustained quarter -> exact 24 divs
        NoteEvent(
            instrumentId="piano_lh", midiPitch=52, onsetSec=0.50, offsetSec=0.98,
            velocity=85, rawVelocity=85, rawDurationSec=0.48,
        ),
        # Bar 1 Beat 4.5 (startDiv=84): short 90 ms note near barline -> MUST NOT cross div 96
        NoteEvent(
            instrumentId="piano_lh", midiPitch=48, onsetSec=1.75, offsetSec=1.84,
            velocity=85, rawVelocity=85, rawDurationSec=0.09,
        ),
        # Bar 2 Beat 1.5 (startDiv=108): 450 ms note in Bar 2 -> duration in [12..24] divs
        NoteEvent(
            instrumentId="piano_lh", midiPitch=45, onsetSec=2.25, offsetSec=2.70,
            velocity=85, rawVelocity=85, rawDurationSec=0.45,
        ),
    ]
    g = CandidateNoteGraph(presetName=preset.name, durationSec=4.0, tempoBpm=120.0, beatTimesSec=bts, notes=notes)
    gq, _ = quantizeGraphDp(g, cfg=ConductorConfig())
    assert len(gq.quantizedSlots) == 4, f"Expected 4 quantized slots, got {len(gq.quantizedSlots)}"

    byStart = _indexSlotsByStart(gq.quantizedSlots)

    assert len(byStart[0]) == 1 and (byStart[0][0].endDiv - byStart[0][0].startDiv) == 24 and byStart[0][0].articulation == "staccato", (
        f"Unpedaled Beat-1 75 ms strike should use Gould staccato quarter conservation: {byStart[0]}"
    )
    assert len(byStart[24]) == 1 and (byStart[24][0].endDiv - byStart[24][0].startDiv) == 24, (
        f"Genuine 480 ms quarter note not 24 divs: {byStart[24]}"
    )
    assert len(byStart[84]) == 1 and 3 <= (byStart[84][0].endDiv - byStart[84][0].startDiv) <= 12, (
        f"Short 90 ms note before barline out of [3..12] divs: {byStart[84]}"
    )
    assert byStart[84][0].endDiv <= 96, f"Short 90 ms note crossed barline: {byStart[84][0]}"
    assert len(byStart[108]) == 1 and 12 <= (byStart[108][0].endDiv - byStart[108][0].startDiv) <= 24, (
        f"Bar 2 note @108 missing or out of [12..24] divs: {byStart[108]}"
    )

    # Pedal-aware control: same 75 ms strike under active CC64 sustain fills metric duration (> 12 divs)
    gPed = g.model_copy(update={"pedals": [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=0.95)]})
    gqPed, _ = quantizeGraphDp(gPed, cfg=ConductorConfig())
    pedBeat1 = _indexSlotsByStart(gqPed.quantizedSlots)[0]
    assert len(pedBeat1) == 1 and (pedBeat1[0].endDiv - pedBeat1[0].startDiv) == 24, (
        f"Pedaled Bar 1 Beat 1 failed to fill 24-div metric duration: {pedBeat1}"
    )
