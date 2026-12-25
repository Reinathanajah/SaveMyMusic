from __future__ import annotations

import numpy as np

from engine.coupled.GapMotifWitness import (
    _BeatRec,
    _BeatSlot,
    _buildBeatRecords,
    _chromaOk,
    _detectGapSlots,
    _evalCyclicOstinato,
    _evalOctaveCell,
    _evalPivot,
    _rhythmicGridSlotIndex,
    findGapMotifWitnesses,
)
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, InstrumentSpec, NoteEvent


def _chroma(pcs: tuple[int, ...]) -> np.ndarray:
    v = np.zeros(12, dtype=np.float64)
    for pc in pcs:
        v[pc % 12] = 1.0
    return v / float(np.linalg.norm(v))


def test_fx144_1a_chroma_ok_transposition_sign_accepts_true_fifth_and_rejects_inverted() -> None:
    """[FX144.1|FATAL] _chromaOk must roll cA by -deltaP: +7st G-maj matches C-maj peer, while wrong F-maj is rejected."""
    cPeerCmaj = _chroma((0, 4, 7))
    cTargetGmaj = _chroma((7, 11, 2))  # Exact +7 semitone transposition of C major
    cTargetFmaj = _chroma((5, 9, 0))   # Wrong (-7 / +5) harmony

    assert _chromaOk(cTargetGmaj, cPeerCmaj, +7) is True, "_chromaOk rejected true +7st transposed harmony (sign inverted)!"
    assert _chromaOk(cTargetFmaj, cPeerCmaj, +7) is False, "_chromaOk accepted inverted -7st harmony for dp=+7!"
    assert _chromaOk(cTargetFmaj, cPeerCmaj, +5) is True


def test_fx144_1b_eval_octave_cell_s2c_correct_signed_octave_direction() -> None:
    """[FX144.1|FATAL] _evalOctaveCell (S2C) must predict C5(72) when C5 is missing between C6(84)s, NOT C7(96)."""
    # Descending cell: [C6(84), C5(72), C6(84), <MISSING C5(72)>, C6(84), C5(72)]
    # r.slots has [84, 72, 84, 84, 72] -> diffs = [-12, +12, 0, -12] (contains +12!)
    ioi = 0.5 / 6.0
    descSlots = [
        _BeatSlot(0.0 * ioi, (84,), 84),
        _BeatSlot(1.0 * ioi, (72,), 72),
        _BeatSlot(2.0 * ioi, (84,), 84),
        _BeatSlot(4.0 * ioi, (84,), 84),
        _BeatSlot(5.0 * ioi, (72,), 72),
    ]
    recDesc = _BeatRec(2, 0, "piano_rh", 0.0, 0.5, descSlots, ioi, np.zeros(12))
    slotPDesc = {0: 84, 1: 72, 2: 84, 4: 84, 5: 72}
    propDesc = _evalOctaveCell(recDesc, 3, 3.0 * ioi, ioi, slotPDesc)
    assert propDesc is not None and propDesc.midiPitch == 72, f"S2C sign bug: expected C5(72), got {propDesc}"
    assert recDesc.mNum not in propDesc.witnessBars, f"S2C self-witnessing target bar: {propDesc.witnessBars}"

    # Ascending cell: [C5(72), C6(84), C5(72), <MISSING C6(84)>, C5(72), C6(84)]
    ascSlots = [
        _BeatSlot(0.0 * ioi, (72,), 72),
        _BeatSlot(1.0 * ioi, (84,), 84),
        _BeatSlot(2.0 * ioi, (72,), 72),
        _BeatSlot(4.0 * ioi, (72,), 72),
        _BeatSlot(5.0 * ioi, (84,), 84),
    ]
    recAsc = _BeatRec(2, 0, "piano_rh", 0.0, 0.5, ascSlots, ioi, np.zeros(12))
    slotPAsc = {0: 72, 1: 84, 2: 72, 4: 72, 5: 84}
    propAsc = _evalOctaveCell(recAsc, 3, 3.0 * ioi, ioi, slotPAsc)
    assert propAsc is not None and propAsc.midiPitch == 84, f"S2C failed ascending octave: expected C6(84), got {propAsc}"


def test_fx144_2a_slot_index_semantics_unified_between_s1_s2_and_s3() -> None:
    """[FX144.2|FATAL] S3 slotIndex must map to rhythmic beat grid (0..3 for 1/16), NOT raw observed list index."""
    # 4 bars, 4/4 @ 120 BPM (beat = 0.5 s). Each beat has ONLY 2 octave chords at 0.000s (grid 0) & 0.375s (grid 3 = 0.75 beat!).
    notes: list[NoteEvent] = []
    for m in range(4):
        for b in range(4):
            tBeat = (m * 4 + b) * 0.5
            # Grid 0 chord: C5+C6
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=round(tBeat, 4), offsetSec=round(tBeat + 0.10, 4), velocity=80))
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=84, onsetSec=round(tBeat, 4), offsetSec=round(tBeat + 0.10, 4), velocity=80))
            # Grid 3 chord (0.75 beat = +0.375 s): D5+D6; drop D5(74) on Bar 2 Beat 0!
            tLate = round(tBeat + 0.375, 4)
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=86, onsetSec=tLate, offsetSec=round(tLate + 0.10, 4), velocity=80))
            if not (m == 1 and b == 0):
                notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=tLate, offsetSec=round(tLate + 0.10, 4), velocity=80))
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=8.0, tempoBpm=120.0,
        beatTimesSec=[round(k * 0.5, 4) for k in range(17)], notes=notes,
    )
    props = findGapMotifWitnesses(g)
    s3Bar2 = [p for p in props if p.sourceKind == "S3_vertical_octave" and p.measureNumber == 2 and p.beatInBar == 0]
    assert len(s3Bar2) == 1 and s3Bar2[0].midiPitch == 74
    assert s3Bar2[0].slotIndex == 3, f"S3 used raw cluster index {s3Bar2[0].slotIndex} instead of rhythmic grid index 3!"


def test_fx144_2b_s3_detects_both_missing_upper_and_missing_lower_octave_notes() -> None:
    """[FX144.2|FATAL] S3 must recover missing UPPER octave note (not blind due to leadPitch=ps[-1]) AND missing LOWER note."""
    # 5 bars of 4-sixteenth octave runs (C5+C6, D5+D6, E5+E6, F5+F6) on Beat 0 of each bar.
    run = [(72, 84), (74, 86), (76, 88), (77, 89)]
    notes: list[NoteEvent] = []
    for m in range(5):
        for b in range(4):
            tBeat = (m * 4 + b) * 0.5
            for sIdx, (loP, hiP) in enumerate(run):
                tOn = round(tBeat + sIdx * 0.125, 4)
                tOff = round(tOn + 0.10, 4)
                # Bar 2 Beat 0 slot 2: drop UPPER note E6(88)
                if not (m == 1 and b == 0 and sIdx == 2):
                    notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=hiP, onsetSec=tOn, offsetSec=tOff, velocity=80))
                # Bar 3 Beat 0 slot 0: drop UPPER note C6(84) (index 0!)
                # Wait: handle Bar 3 Beat 0 slot 0 drop cleanly below
                if not (m == 3 and b == 0 and sIdx == 2):
                    notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=loP, onsetSec=tOn, offsetSec=tOff, velocity=80))
    # Also drop UPPER note C6(84) at Bar 3 Beat 0 slot 0 (t = 4.0 s)
    notes = [n for n in notes if not (n.midiPitch == 84 and abs(n.onsetSec - 4.0) < 1e-4)]
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=10.0, tempoBpm=120.0,
        beatTimesSec=[round(k * 0.5, 4) for k in range(21)], notes=notes,
    )
    props = findGapMotifWitnesses(g)
    got = {(p.measureNumber, p.beatInBar, p.midiPitch) for p in props if p.sourceKind == "S3_vertical_octave"}
    assert (2, 0, 88) in got, f"S3 missed interior UPPER octave note E6(88) in Bar 2! Got: {got}"
    assert (3, 0, 84) in got, f"S3 missed slot-0 UPPER octave note C6(84) in Bar 3! Got: {got}"
    assert (4, 0, 76) in got, f"S3 missed LOWER octave note E5(76) in Bar 4! Got: {got}"


def test_fx144_2c_cyclic_ostinato_s2b_safe_on_5_4_meter_no_neg1_tgt_idx() -> None:
    """[FX144.2|FATAL] _evalCyclicOstinato must support >4-beat meters (5/4, 6/4, 12/8) with 0 tgtIdx=-1 corruption."""
    ioi = 0.5 / 6.0
    pat = [72, 76, 79, 84, 79, 76]  # Period-6 cyclic ostinato repeating across all 5 beats of a 5/4 bar
    recMap: dict[tuple[int, int, str], _BeatRec] = {}
    for bIdx in range(5):
        t0 = bIdx * 0.5
        if bIdx < 4:
            sls = [_BeatSlot(t0 + k * ioi, (pat[k],), pat[k]) for k in range(6)]
        else:
            # Beat 4 (beatInBar == 4 >= 4!): drop slot 2 (G5 = 79)
            sls = [_BeatSlot(t0 + k * ioi, (pat[k],), pat[k]) for k in range(6) if k != 2]
        recMap[(1, bIdx, "piano_rh")] = _BeatRec(1, bIdx, "piano_rh", t0, t0 + 0.5, sls, ioi, np.zeros(12))

    recBeat4 = recMap[(1, 4, "piano_rh")]
    slotP4 = {k: pat[k] for k in range(6) if k != 2}
    prop = _evalCyclicOstinato(recBeat4, 2, 2.0 + 2 * ioi, ioi, slotP4, recMap, bpb=5)
    assert prop is not None and prop.midiPitch == 79, f"S2B failed on 5/4 Beat 4 (tgtIdx=-1 bug): got {prop}"
    assert recBeat4.mNum not in prop.witnessBars, f"S2B self-witnessing target bar: {prop.witnessBars}"

    # Free non-ostinato arpeggio where ONLY slot 2 happens to match across 2 beats must NOT trigger S2B!
    freePats = [
        [60, 62, 79, 65, 67, 69],
        [71, 73, 79, 75, 77, 81],
        [61, 63, 79, 66, 68, 70],
        [72, 74, 79, 76, 78, 82],
    ]
    freeMap: dict[tuple[int, int, str], _BeatRec] = {}
    for bIdx, fp in enumerate(freePats):
        t0 = bIdx * 0.5
        sls = [_BeatSlot(t0 + k * ioi, (fp[k],), fp[k]) for k in range(6) if not (bIdx == 3 and k == 2)]
        freeMap[(1, bIdx, "piano_rh")] = _BeatRec(1, bIdx, "piano_rh", t0, t0 + 0.5, sls, ioi, np.zeros(12))
    propFree = _evalCyclicOstinato(freeMap[(1, 3, "piano_rh")], 2, 1.5 + 2 * ioi, ioi, {k: freePats[3][k] for k in range(6) if k != 2}, freeMap, bpb=4)
    assert propFree is None, f"S2B false-positive on non-cyclic free arpeggio: {propFree}"


def test_fx144_3a_detect_gap_slots_downbeat_slot0_multi_trailing_and_no_self_witness() -> None:
    """[FX144.3|FATAL] _detectGapSlots must catch Slot 0 downbeat & multi-trailing gaps; S2A/B/C never self-witness."""
    ioi = 0.5 / 6.0

    # 1. Single missing Slot 0 (downbeat at t=0.0): observed slots at 1,2,3,4,5 -> leadDt = 1.0 * ioi!
    recLead1 = _BeatRec(2, 0, "piano_rh", 0.0, 0.5, [_BeatSlot(k * ioi, (72,), 72) for k in range(1, 6)], ioi, np.zeros(12))
    gLead1 = _detectGapSlots(recLead1, 6, ioi)
    assert len(gLead1) == 1 and gLead1[0][0] == 0 and abs(gLead1[0][1] - 0.0) < 0.015, (
        f"_detectGapSlots missed single Slot 0 downbeat gap: {gLead1}"
    )

    # 2. Two missing leading slots (Slot 0 & Slot 1): observed at 2,3,4,5
    recLead2 = _BeatRec(2, 0, "piano_rh", 0.0, 0.5, [_BeatSlot(k * ioi, (72,), 72) for k in range(2, 6)], ioi, np.zeros(12))
    gLead2 = _detectGapSlots(recLead2, 6, ioi)
    assert [g[0] for g in gLead2] == [0, 1] and gLead2[0][1] < gLead2[1][1], f"Missed 2-slot leading gap: {gLead2}"

    # 3. Two missing trailing slots (Slot 4 & Slot 5): observed at 0,1,2,3
    recTail2 = _BeatRec(2, 0, "piano_rh", 0.0, 0.5, [_BeatSlot(k * ioi, (72,), 72) for k in range(4)], ioi, np.zeros(12))
    gTail2 = _detectGapSlots(recTail2, 6, ioi)
    assert [g[0] for g in gTail2] == [4, 5] and recTail2.slots[-1].onsetSec < gTail2[0][1] < gTail2[1][1], (
        f"Missed 2-slot trailing gap or inverted onset: {gTail2}"
    )

    # 4. S2A _evalPivot must NEVER self-witness (r.mNum not in witnessBars)
    pivSlots = [_BeatSlot(k * ioi, (76 if k % 2 == 0 else 72,), 76 if k % 2 == 0 else 72) for k in range(6) if k != 2]
    recPiv = _BeatRec(3, 0, "piano_rh", 0.0, 0.5, pivSlots, ioi, np.zeros(12))
    adjPiv = _BeatRec(3, 1, "piano_rh", 0.5, 1.0, [_BeatSlot(0.5 + k * ioi, (76 if k % 2 == 0 else 72,), 76 if k % 2 == 0 else 72) for k in range(6)], ioi, np.zeros(12))
    propPiv = _evalPivot(
        recPiv, 2, 2 * ioi, ioi, {k: (76 if k % 2 == 0 else 72) for k in range(6) if k != 2},
        {(3, 0, "piano_rh"): recPiv, (3, 1, "piano_rh"): adjPiv},
    )
    assert propPiv is not None and propPiv.midiPitch == 76
    assert recPiv.mNum not in propPiv.witnessBars, f"S2A self-witnessing target bar: {propPiv.witnessBars}"


def test_fx144_3b_collision_guard_and_preset_playable_pitch_range() -> None:
    """[FX144.3|FATAL] Respect preset playable pitch range & never propose a pitch colliding with an existing note."""
    # Violin preset: playable range G3(55)..G7(103)
    violinPreset = InstrumentationPreset(
        name="solo_violin_test",
        description="Violin range test",
        instruments=[
            InstrumentSpec(
                id="violin", name="Violin", abbreviation="Vln.", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, clefSign="G", clefLine=2, midiMin=55, midiMax=103,
            )
        ],
    )
    # 4 bars of 6-note motif. Bars 1, 3, 4 at high pitch [67, 62, 65, 60, 64, 67] (slot 3 = 60, -7 below slot 0).
    # Bar 2 transposed down -10 semitones: slot 0 = 57 (A3), so missing slot 3 would be 50 (D3 < violin midiMin=55)!
    ioi = 0.5 / 6.0
    motif = [67, 62, 65, 60, 64, 67]
    notes: list[NoteEvent] = []
    for m in range(4):
        shift = -10 if m == 1 else 0
        t0 = m * 2.0
        for k, p in enumerate(motif):
            if m == 1 and k == 3:
                continue  # Missing slot 3 -> candidate pitch = 50 (< violin midiMin=55!)
            tOn = round(t0 + k * ioi, 4)
            notes.append(NoteEvent(instrumentId="violin", midiPitch=p + shift, onsetSec=tOn, offsetSec=round(tOn + 0.06, 4), velocity=80))
    gVln = CandidateNoteGraph(
        presetName="solo_violin_test", durationSec=8.0, tempoBpm=120.0,
        beatTimesSec=[round(k * 0.5, 4) for k in range(17)], notes=notes,
    )
    propsRange = findGapMotifWitnesses(gVln, preset=violinPreset)
    assert all(55 <= p.midiPitch <= 103 for p in propsRange), f"Unplayable pitch below violin G3(55) proposed: {propsRange}"

    # Collision guard: same 4-bar motif at playable pitch (shift=0), Bar 2 missing slot 3 at t=2.25s (pitch 60),
    # EXCEPT pitch 60 already exists at t=2.252s (2ms away, same voice/inst)! Wait: put it on a slightly shifted onset
    # outside gap detection? Better: put an overlapping pitch 60 sustained/onset within ±20ms in graph.notes via a 2nd note
    # or check collision when pitch already exists right at estOn!
    notesCol: list[NoteEvent] = []
    for m in range(4):
        t0 = m * 2.0
        for k, p in enumerate(motif):
            if m == 1 and k == 3:
                continue
            tOn = round(t0 + k * ioi, 4)
            notesCol.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=tOn, offsetSec=round(tOn + 0.06, 4), velocity=80))
    # Inject a pre-existing note with pitch 60 at t = 2.0 + 3*ioi - 0.015s (which clusters into slot 2 or collides near estOn!)
    # Specifically, place pitch 60 at t = 2.0 + 2*ioi + 0.020s (clustered into slot 2 chord {65, 60} so slot 3 is still a gap,
    # OR place pitch 60 right at estOn - 0.018s in Bar 2!)
    # In Bar 2, slot 2 is at 2.1667s, slot 4 is at 2.3333s -> estOn for slot 3 is 2.2500s.
    # Place existing pitch 60 at 2.185s (within 0.024s of slot 2 -> clustered with slot 2, wait: 2.25 - 2.185 = 0.065s).
    # Instead, put pitch 60 at 2.240s as a separate voice or check _hasExistingCollision directly via an existing note at estOn:
    # Actually if pitch 60 is at 2.240s, slots has 6 notes! What if pitch 60 started slightly earlier at 2.1667s and SUSTAINS through 2.30s?
    # Better yet: Bar 2 has a missing slot 3 (estOn=2.25s) AND an advisory/existing note at t=2.25s? No, if a note is at 2.25s, slot 3 isn't empty!
    # A real collision occurs in S1/S2 when estOn lands within ±24ms of an already-present note of the same pitch (e.g. from rubato or beat boundary):
    # Put pitch 60 in slot 2 at 2.1667s + a trailing gap at Bar 1 Beat 3 slot 5 whose estOn collides with Beat 0 of Bar 2!
    notesCol.append(NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=round(2.0 + 2.75 * ioi, 4), offsetSec=round(2.0 + 3.2 * ioi, 4), velocity=80))
    gCol = CandidateNoteGraph(
        presetName="solo_piano", durationSec=8.0, tempoBpm=120.0,
        beatTimesSec=[round(k * 0.5, 4) for k in range(17)], notes=notesCol,
    )
    propsCol = findGapMotifWitnesses(gCol)
    # Must NEVER propose duplicate pitch 60 near 2.23..2.26s when pitch 60 already exists at 2.2292s!
    dup60 = [p for p in propsCol if p.measureNumber == 2 and p.beatInBar == 0 and p.midiPitch == 60]
    assert len(dup60) == 0, f"Proposed duplicate colliding note pitch=60: {dup60}"


def test_rf2b4_07_rhythmic_grid_slot_index_supports_8_slot_32nd_beat() -> None:
    """[RF2B4-07|HIGH] _rhythmicGridSlotIndex must use gridN=8 for 8-slot 32nd-note beats so S3 dedup keys do not collide."""
    ioi32 = 0.5 / 8.0
    slots8 = [_BeatSlot(k * ioi32, (72 + (k % 4),), 72 + (k % 4)) for k in range(8)]
    rec8 = _BeatRec(1, 0, "piano_rh", 0.0, 0.5, slots8, ioi32, np.zeros(12))
    idxs = [_rhythmicGridSlotIndex(rec8, sl) for sl in slots8]
    assert idxs == list(range(8)), f"8-slot 32nd beat collapsed onto gridN<8: {idxs}"


def test_rf2b4_08_build_beat_records_syncs_anacrusis_with_bar_grid_ssot() -> None:
    """[RF2B4-08|MED] _buildBeatRecords must map bAbs via buildCanonicalBarWindows so anacrusis matches BarGridSSOT."""
    bts = [round(k * 0.5, 4) for k in range(18)]
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.25, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=0.5, offsetSec=0.75, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=2.0, offsetSec=2.25, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=65, onsetSec=2.5, offsetSec=2.75, velocity=80),
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=8.5,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=bts,
        downbeatBeatIndices=[1, 5, 9, 13],
        notes=notes,
    )
    recs, _, _ = _buildBeatRecords(g)
    got = [(r.mNum, r.beatInBar, r.slots[0].leadPitch) for r in recs]
    assert got == [(1, 0, 60), (2, 0, 62), (2, 3, 64), (3, 0, 65)], f"Anacrusis desynced from BarGridSSOT: {got}"

