from __future__ import annotations

import pytest

from engine.conductor.VoiceSlotCleaner import (
    _canBridgeAlignedBeatGap,
    _cleanSingleChordSlot,
    _cleanVoiceSlots,
    _computeChordRawDurDivs,
    _computeRawDurationCapDivs,
    _fillPedaledMetricDuration,
    _pedCoversSlot,
    _pedaledFillAvailDivs,
    _roundIsolatedDuration,
)
from engine.Schema import NoteEvent


def test_fx113_1_no_backward_truncation_crossbar_halfbeat_and_54_64() -> None:
    """
    Audit #30 [F-01]:
      (a) Cross-bar tied pedaled note (sDiv=0, eDiv=144 in 4/4) MUST NOT be truncated back to 96.
      (b) Half-beat long pedaled note (sDiv=12, eDiv=60, dur=48) MUST NOT be truncated back to 36.
      (c) Whole-bar pedaled notes in 5/4 (120 divs) and 6/4 (144 divs) MUST NOT be truncated to 96.
    """
    bts8 = [k * 0.5 for k in range(9)]  # 120 BPM, 8 beats = 192 divs

    # (a) Cross-bar tie: 6 beats = 3.0s = 144 divs under sustain pedal
    nTie = NoteEvent(
        instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=3.0,
        rawDurationSec=3.0, velocity=80,
    )
    slotsTie = _cleanSingleChordSlot(
        sDiv=0, eDiv=144, gName="1/16", notesU=[nTie], nxtS=None,
        measureDivs=96, beatGrids=["1/16"] * 8, bts=bts8,
        pedSpans=[(0.0, 3.0)], spbFallback=0.5,
    )
    assert len(slotsTie) == 1
    assert slotsTie[0][0].startDiv == 0 and slotsTie[0][0].endDiv == 144

    # (b) Half-beat syncopation: sDiv=12 (0.25s), dur=48 divs (1.0s -> eDiv=60) under pedal
    nHalf = NoteEvent(
        instrumentId="piano_lh", midiPitch=52, onsetSec=0.25, offsetSec=1.25,
        rawDurationSec=1.0, velocity=80,
    )
    assert _fillPedaledMetricDuration(12, 96, 96, 72, 0.5, 1.0, [nHalf], curEndDiv=60) is None
    slotsHalf = _cleanSingleChordSlot(
        sDiv=12, eDiv=60, gName="1/16", notesU=[nHalf], nxtS=96,
        measureDivs=96, beatGrids=["1/16"] * 8, bts=bts8,
        pedSpans=[(0.0, 1.5)], spbFallback=0.5,
    )
    assert slotsHalf[0][0].startDiv == 12 and slotsHalf[0][0].endDiv == 60

    # (c) 5/4 (120 divs) and 6/4 (144 divs) whole-bar pedaled notes
    n54 = NoteEvent(
        instrumentId="piano_lh", midiPitch=45, onsetSec=0.0, offsetSec=2.5,
        rawDurationSec=2.5, velocity=80,
    )
    slots54 = _cleanSingleChordSlot(
        sDiv=0, eDiv=120, gName="1/16", notesU=[n54], nxtS=None,
        measureDivs=120, beatGrids=["1/16"] * 5, bts=[k * 0.5 for k in range(6)],
        pedSpans=[(0.0, 2.5)], spbFallback=0.5,
    )
    assert slots54[0][0].endDiv == 120

    n64 = NoteEvent(
        instrumentId="piano_lh", midiPitch=45, onsetSec=0.0, offsetSec=3.0,
        rawDurationSec=3.0, velocity=80,
    )
    slots64 = _cleanSingleChordSlot(
        sDiv=0, eDiv=144, gName="1/16", notesU=[n64], nxtS=None,
        measureDivs=144, beatGrids=["1/16"] * 6, bts=[k * 0.5 for k in range(7)],
        pedSpans=[(0.0, 3.0)], spbFallback=0.5,
    )
    assert slots64[0][0].endDiv == 144


def test_fx113_2_close_slow_unpedaled_15x_bypass_staccato_and_short_pedal() -> None:
    """
    Audit #30 [F-02, H-01]:
      (a) Dry unpedaled 0.22s strike at slow 65 BPM (localSpb=0.923s) MUST NOT bypass
          _applyPedaledDurationCap or inflate 15x into a 96-div whole note.
      (b) piano_lh staccato note under sustain pedal MUST block metric fill (stay short).
      (c) Short 10-div sustain pedal MUST NOT claim full coverage of a 48-div half-note slot.
    """
    # (a) 65 BPM dry unpedaled short note (0.22s ~= 5.72 divs)
    spb65 = 60.0 / 65.0
    bts65 = [k * spb65 for k in range(5)]
    nDry = NoteEvent(
        instrumentId="violin", midiPitch=69, onsetSec=0.0, offsetSec=0.22,
        rawDurationSec=0.22, velocity=78,
    )
    assert _pedaledFillAvailDivs(0, None, 96, None, spb65, 0.22) == 0
    slotsDry = _cleanSingleChordSlot(
        sDiv=0, eDiv=96, gName="1/16", notesU=[nDry], nxtS=None,
        measureDivs=96, beatGrids=["1/16"] * 4, bts=bts65,
        pedSpans=[], spbFallback=spb65,
    )
    assert (slotsDry[0][0].endDiv - slotsDry[0][0].startDiv) <= 12

    # (b) LH staccato under pedal must stay blocked from metric fill
    nStac = NoteEvent(
        instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=0.08,
        rawDurationSec=0.08, velocity=82, articulation="staccato",
    )
    assert _fillPedaledMetricDuration(0, 48, 96, 94, 0.5, 0.08, [nStac]) is None
    slotsStac = _cleanSingleChordSlot(
        sDiv=0, eDiv=48, gName="1/16", notesU=[nStac], nxtS=48,
        measureDivs=96, beatGrids=["1/16"] * 8, bts=[k * 0.5 for k in range(9)],
        pedSpans=[(0.0, 1.95)], spbFallback=0.5,
    )
    assert (slotsStac[0][0].endDiv - slotsStac[0][0].startDiv) <= 12

    # (c) Short 10-div pedal cannot cover 48-div slot (no 4.8x inflation)
    assert _pedCoversSlot(sDiv=0, slotCap=48, avail=48, pedEndDiv=10) is False
    assert _pedaledFillAvailDivs(sDiv=0, nxtS=48, mEndStart=96, pedEndDiv=10, localSpb=0.5, rDurSec=0.08) <= 16


def test_fx113_3_strict_overlap_and_eof_max_total_divs_invariant() -> None:
    """
    Audit #30 [F-03, H-03]:
      (a) _cleanSingleChordSlot fails loud if given nxtS <= sDiv (never injects overlap).
      (b) Final-bar note with rawCrossesBarline=True is strictly clamped to eDiv <= maxTotalDivs.
      (c) _cleanVoiceSlots guarantees strict 0 <= sDiv < eDiv <= min(nxtS, maxTotalDivs).
    """
    bts8 = [k * 0.5 for k in range(9)]
    n = NoteEvent(
        instrumentId="piano_rh", midiPitch=72, onsetSec=1.0, offsetSec=1.5,
        rawDurationSec=0.5, velocity=80,
    )

    # (a) Non-increasing nxtS <= sDiv MUST raise ValueError (not mutate nxtS = sDiv + step and overlap!)
    with pytest.raises(ValueError, match="nxtS"):
        _cleanSingleChordSlot(
            sDiv=48, eDiv=72, gName="1/16", notesU=[n], nxtS=42,
            measureDivs=96, beatGrids=["1/16"] * 8, bts=bts8,
            pedSpans=[], spbFallback=0.5,
        )
    with pytest.raises(ValueError, match="nxtS"):
        _cleanSingleChordSlot(
            sDiv=48, eDiv=72, gName="1/16", notesU=[n], nxtS=48,
            measureDivs=96, beatGrids=["1/16"] * 8, bts=bts8,
            pedSpans=[], spbFallback=0.5,
        )

    # (b) EOF overflow guard: last beat sDiv=168 with 1.5s tail (rawCrossesBarline=True) clamped to maxTotalDivs=192
    nEof = NoteEvent(
        instrumentId="piano_rh", midiPitch=76, onsetSec=3.5, offsetSec=5.0,
        rawDurationSec=1.5, velocity=80,
    )
    slotsEof = _cleanSingleChordSlot(
        sDiv=168, eDiv=216, gName="1/16", notesU=[nEof], nxtS=None,
        measureDivs=96, beatGrids=["1/16"] * 8, bts=bts8,
        pedSpans=[], spbFallback=0.5,
    )
    assert slotsEof[0][0].startDiv == 168
    assert slotsEof[0][0].endDiv <= 192
    assert slotsEof[0][0].startDiv < slotsEof[0][0].endDiv

    # (c) End-to-end _cleanVoiceSlots invariant: strictly monotonic, zero overlap, bounded <= maxTotalDivs
    rawSlots = [
        (0.0, 0.4, NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.4), 0, 18, "1/16"),
        (0.04, 0.44, NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=0.04, offsetSec=0.44), 0, 24, "1/16"),
        (0.5, 1.2, NoteEvent(instrumentId="piano_rh", midiPitch=79, onsetSec=0.5, offsetSec=1.2), 24, 54, "1/16"),
        (3.5, 5.2, NoteEvent(instrumentId="piano_rh", midiPitch=84, onsetSec=3.5, offsetSec=5.2), 168, 228, "1/16"),
    ]
    cleaned = _cleanVoiceSlots(rawSlots, measureDivs=96, beatGrids=["1/16"] * 8, beatTimesSec=bts8, tempoBpm=120.0)
    maxTotalDivs = 8 * 24
    byStart: dict[int, list[int]] = {}
    for sl, _ in cleaned:
        assert 0 <= sl.startDiv < sl.endDiv <= maxTotalDivs
        byStart.setdefault(sl.startDiv, []).append(sl.endDiv)
    starts = sorted(byStart.keys())
    for idx in range(len(starts) - 1):
        assert max(byStart[starts[idx]]) <= starts[idx + 1]


def test_fx114_1_dynamic_measure_divs_for_34_54_68_and_78() -> None:
    """
    Audit #30 [F-04]:
      (a) 3/4 (72 divs): no cross-bar bridge at 48->96; bridges 24->72 cleanly.
      (b) 5/4 (120 divs): bridges 72->120 cleanly to barline 120.
      (c) 6/8 (72 divs): barline at 72 (not 96) allows 24->72 bridge.
      (d) 7/8 (84 divs): Bar 2 downbeat sDiv=84 (84 % 24 == 12) is recognized as a beat downbeat
          and fills beyond half-beat 24-div limit (e.g. 48/72 divs).
    """
    # (a) 3/4 (measureDivs=72)
    assert _canBridgeAlignedBeatGap(
        sDiv=48, eDiv=80, nxtS=96, gap=16, spanToNext=48, rawDivs=30.0, isPedaled=False,
        measureDivs=72, bridgeCrossesBarline=True,
    ) is False
    assert _canBridgeAlignedBeatGap(
        sDiv=24, eDiv=56, nxtS=72, gap=16, spanToNext=48, rawDivs=30.0, isPedaled=False,
        measureDivs=72, bridgeCrossesBarline=False,
    ) is True

    # (b) 5/4 (measureDivs=120)
    assert _canBridgeAlignedBeatGap(
        sDiv=72, eDiv=104, nxtS=120, gap=16, spanToNext=48, rawDivs=30.0, isPedaled=False,
        measureDivs=120, bridgeCrossesBarline=False,
    ) is True

    # (c) 6/8 (measureDivs=72)
    assert _canBridgeAlignedBeatGap(
        sDiv=24, eDiv=56, nxtS=72, gap=16, spanToNext=48, rawDivs=30.0, isPedaled=False,
        measureDivs=72, bridgeCrossesBarline=False,
    ) is True

    # (d) 7/8 (measureDivs=84): Bar 2 downbeat sDiv=84, mEndStart=168 -> must fill > 24 divs (e.g. 72 -> 156)!
    n78 = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=1.75, offsetSec=1.83, velocity=80)
    filled78 = _fillPedaledMetricDuration(
        sDiv=84, nxtS=168, mEndStart=168, pedEndDiv=166, localSpb=0.5, rDurSec=0.08,
        notesU=[n78], measureDivs=84,
    )
    assert filled78 is not None and (filled78 - 84) >= 72


def test_fx114_2_no_triplet_binary_pollution_and_duration_source_alignment() -> None:
    """
    Audit #30 [F-05, F-06]:
      (a) _roundIsolatedDuration never pollutes binary grids (3, 6) with tuplets (4, 8, 16)
          or tuplet grids (4, 8) with binary (6, 18).
      (b) _computeRawDurationCapDivs keeps cap divisible by step for triplet (8) & sextuplet (4).
      (c) _computeChordRawDurDivs uses trimmed durationSec rather than stale pre-trim rawDurationSec.
    """
    # (a) Subdivision family purity
    assert _roundIsolatedDuration(9, 6) % 6 == 0
    assert _roundIsolatedDuration(15, 6) % 6 == 0
    assert _roundIsolatedDuration(5, 3) % 3 == 0 and _roundIsolatedDuration(5, 3) != 4
    assert _roundIsolatedDuration(9, 3) % 3 == 0 and _roundIsolatedDuration(9, 3) != 8
    assert _roundIsolatedDuration(20, 4) % 4 == 0 and _roundIsolatedDuration(20, 4) != 18
    assert _roundIsolatedDuration(12, 8) % 8 == 0

    # (b) Cap purity on triplet/sextuplet grids
    capTrip = _computeRawDurationCapDivs(sDiv=0, curDur=24, step=8, rawDivs=7.0, isPedaled=True)
    assert capTrip % 8 == 0
    capSext = _computeRawDurationCapDivs(sDiv=0, curDur=24, step=4, rawDivs=10.0, isPedaled=True)
    assert capSext % 4 == 0

    # (c) Trimmed durationSec (0.12s) respected over stale hall-tail rawDurationSec (0.60s)
    nTrimmed = NoteEvent(
        instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.12,
        rawDurationSec=0.60, velocity=80,
    )
    rDur, rawDivs, _ = _computeChordRawDurDivs([nTrimmed], sDiv=0, bts=[0.0, 0.5, 1.0], spbFallback=0.5)
    assert rDur == pytest.approx(0.12, abs=1e-4)
    assert rawDivs == pytest.approx(0.12 / 0.5 * 24.0, abs=0.05)


def test_fx114_3_preserve_red_note_no_inplace_mutation_and_guards() -> None:
    """
    Audit #30 [H-05, M-02]:
      (a) _cleanVoiceSlots does NOT mutate caller's rawSlots list in-place.
      (b) Empty notesU returns []; measureDivs <= 0 raises ValueError; staccato blocked across bass staves.
    """
    bts4 = [0.0, 0.5, 1.0, 1.5, 2.0]

    # (a) No in-place mutation of rawSlots
    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.5, offsetSec=0.9)
    n2 = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=0.4)
    rawSlots = [(0.5, 0.9, n1, 24, 42, "1/16"), (0.0, 0.4, n2, 0, 18, "1/16")]
    snapshot = list(rawSlots)
    _cleanVoiceSlots(rawSlots, measureDivs=96, beatGrids=["1/16"] * 4, beatTimesSec=bts4, tempoBpm=120.0)
    assert rawSlots == snapshot

    # (c) Empty notesU, measureDivs <= 0, and generic bass-staff staccato guard
    assert _cleanSingleChordSlot(
        sDiv=0, eDiv=24, gName="1/16", notesU=[], nxtS=None,
        measureDivs=96, beatGrids=["1/16"] * 4, bts=bts4, pedSpans=[], spbFallback=0.5,
    ) == []
    with pytest.raises(ValueError, match="measureDivs"):
        _cleanVoiceSlots(rawSlots, measureDivs=0, beatGrids=["1/16"] * 4, beatTimesSec=bts4, tempoBpm=120.0)
    with pytest.raises(ValueError, match="measureDivs"):
        _cleanSingleChordSlot(
            sDiv=0, eDiv=24, gName="1/16", notesU=[n2], nxtS=None,
            measureDivs=0, beatGrids=["1/16"] * 4, bts=bts4, pedSpans=[], spbFallback=0.5,
        )

    for instId in ("piano_lh", "piano", "organ_lh"):
        nSt = NoteEvent(instrumentId=instId, midiPitch=48, onsetSec=0.0, offsetSec=0.08, articulation="staccato")
        assert _fillPedaledMetricDuration(0, 48, 96, 94, 0.5, 0.08, [nSt]) is None


def test_rf2b3_30_odd_eighth_meter_barline_not_leaked_by_triplet_grid() -> None:
    """[RF2B3-30] 5/8 (60 divs) & 7/8 (84 divs) barlines under 1/12 triplet beat grid must NOT leak +4 divs."""
    bts6 = [k * 0.5 for k in range(6)]
    n58 = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=1.25, velocity=80)
    slots58 = _cleanSingleChordSlot(
        sDiv=0, eDiv=60, gName="1/16", notesU=[n58], nxtS=None,
        measureDivs=60, beatGrids=["1/16", "1/16", "1/12", "1/16", "1/16"],
        bts=bts6, pedSpans=[], spbFallback=0.5,
    )
    assert slots58[0][0].endDiv == 60

    bts8 = [k * 0.5 for k in range(8)]
    n78 = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.0, offsetSec=1.75, velocity=80)
    slots78 = _cleanSingleChordSlot(
        sDiv=0, eDiv=84, gName="1/16", notesU=[n78], nxtS=None,
        measureDivs=84, beatGrids=["1/16", "1/16", "1/16", "1/12", "1/16", "1/16", "1/16"],
        bts=bts8, pedSpans=[], spbFallback=0.5,
    )
    assert slots78[0][0].endDiv == 84


def test_rf2b3_31_clean_voice_slots_invalid_tempo_fails_loud() -> None:
    """[RF2B3-31] _cleanVoiceSlots rejects tempoBpm <= 0, NaN, Inf, and bool with ValueError."""
    n = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.4)
    raw = [(0.0, 0.4, n, 0, 18, "1/16")]
    for badTempo in (0.0, -60.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="tempoBpm"):
            _cleanVoiceSlots(raw, measureDivs=96, beatGrids=["1/16"] * 4, tempoBpm=badTempo)  # type: ignore[arg-type]


def test_rf2b3_32_syncopated_legato_pedal_detected_via_offset_sec_while_released_staccato_excluded() -> None:
    """[RF2B3-32] Syncopated legato pedal (+80ms after attack, while held) fills bar; pre-pedal released note stays dry."""
    bts5 = [k * 0.5 for k in range(5)]
    nLegato = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=0.45, velocity=80)
    slotsLegato = _cleanSingleChordSlot(
        sDiv=0, eDiv=24, gName="1/16", notesU=[nLegato], nxtS=None,
        measureDivs=96, beatGrids=["1/16"] * 4, bts=bts5,
        pedSpans=[(0.08, 2.00)], spbFallback=0.5,
    )
    assert slotsLegato[0][0].endDiv == 96

    nDryStac = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=0.04, velocity=80)
    slotsDry = _cleanSingleChordSlot(
        sDiv=0, eDiv=6, gName="1/16", notesU=[nDryStac], nxtS=None,
        measureDivs=96, beatGrids=["1/16"] * 4, bts=bts5,
        pedSpans=[(0.12, 2.00)], spbFallback=0.5,
    )
    assert slotsDry[0][0].endDiv <= 12


def test_ghp06_pedaled_non_staccato_uses_raw_duration_p75_while_dry_respects_trimmed() -> None:
    """[GHP-06] Pedaled non-staccato chord uses rawDurationSec p75 to avoid rest inflation; dry chord still uses durationSec."""
    bts5 = [k * 0.5 for k in range(5)]
    nPed = NoteEvent(
        instrumentId="piano_lh", midiPitch=48, onsetSec=0.125, offsetSec=0.220,
        rawDurationSec=0.50, velocity=80,
    )
    slotsPed = _cleanSingleChordSlot(
        sDiv=6, eDiv=24, gName="1/16", notesU=[nPed], nxtS=30,
        measureDivs=96, beatGrids=["1/16"] * 4, bts=bts5,
        pedSpans=[(0.0, 0.70)], spbFallback=0.5,
    )
    assert slotsPed[0][0].endDiv >= 24, f"Pedaled chord chopped despite rawDurationSec=0.50: {slotsPed[0][0]}"

    slotsDry = _cleanSingleChordSlot(
        sDiv=6, eDiv=24, gName="1/16", notesU=[nPed], nxtS=30,
        measureDivs=96, beatGrids=["1/16"] * 4, bts=bts5,
        pedSpans=[], spbFallback=0.5,
    )
    assert slotsDry[0][0].endDiv <= 18, f"Dry chord failed raw-duration cap: {slotsDry[0][0]}"


def test_b5_10_pedaled_crossbar_uses_eff_raw_divs_and_keeps_raw_dur_immutable() -> None:
    """[B5-10] Pedaled chord starting near barline uses effRawDivs for rawCrossesBarline without mutating rawDurationSec."""
    bts8 = [k * 0.5 for k in range(9)]
    # Beat 4 of Bar 1 (sDiv=72, mEndStart=96): trimmed durationSec=0.20s (9.6 divs), rawDurationSec=0.75s (36 divs -> crosses barline!)
    nCross = NoteEvent(
        instrumentId="piano_lh", midiPitch=45, onsetSec=1.50, offsetSec=1.70,
        rawDurationSec=0.75, velocity=82,
    )
    slotsPed = _cleanSingleChordSlot(
        sDiv=72, eDiv=108, gName="1/16", notesU=[nCross], nxtS=120,
        measureDivs=96, beatGrids=["1/16"] * 8, bts=bts8,
        pedSpans=[(1.45, 2.30)], spbFallback=0.5,
    )
    assert nCross.rawDurationSec == pytest.approx(0.75, abs=1e-9)
    assert slotsPed[0][0].endDiv > 96, f"Pedaled cross-bar chord was truncated at barline 96: {slotsPed[0][0]}"


def test_cp2b_r07b_syncopation_ban_choppy_rest_guard_n6_pedaled_ring_and_tuplet_tail() -> None:
    """[CP2B R-07b] Ban false off-beat 16th pedal syncopation, preserve bridged anti-choppy slots, N6 ring, & tuplet tails."""
    bts5 = [k * 0.5 for k in range(5)]

    # (a) B91 LH Beat 2: off-beat 16th (sDiv=30, %12==6) with short 0.07s strike MUST NOT bridge across half-beat @36 via pedal
    nOff16 = NoteEvent(instrumentId="piano_lh", midiPitch=40, onsetSec=0.625, offsetSec=0.695, rawDurationSec=0.07, velocity=62)
    slotsOff16 = _cleanSingleChordSlot(
        sDiv=30, eDiv=36, gName="1/16", notesU=[nOff16], nxtS=42,
        measureDivs=96, beatGrids=["1/16"] * 4, bts=bts5,
        pedSpans=[(0.50, 1.00)], spbFallback=0.5,
    )
    assert slotsOff16[0][0].endDiv == 36, f"Off-beat 16th bridged across half-beat into fake 16-8-16: {slotsOff16[0][0]}"

    # (b) Anti-choppy micro-rest guard: non-staccato on-beat/half-beat note bridged to nxtS (gap <= 6) NOT chopped back to re-open rest
    nChop = NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=0.0, offsetSec=0.14, rawDurationSec=0.14, velocity=82)
    slotsChop = _cleanSingleChordSlot(
        sDiv=0, eDiv=12, gName="1/16", notesU=[nChop], nxtS=16,
        measureDivs=96, beatGrids=["1/24", "1/16", "1/16", "1/16"], bts=bts5,
        pedSpans=[(0.0, 0.70)], spbFallback=0.5,
    )
    assert slotsChop[0][0].endDiv == 16, f"Cap chopped bridged note and re-opened 4-div tuplet rest: {slotsChop[0][0]}"

    # (c) N6 pedaled half-beat+ accompaniment chord (B6/B14 Beat 3 sDiv=48, pedEndDiv=60, avail=48) extends to quarter (24 divs)
    nChord = [
        NoteEvent(instrumentId="piano_lh", midiPitch=p, onsetSec=1.0, offsetSec=1.10, rawDurationSec=0.10, velocity=85)
        for p in (57, 60, 64)
    ]
    slotsN6 = _cleanSingleChordSlot(
        sDiv=48, eDiv=54, gName="1/16", notesU=nChord, nxtS=None,
        measureDivs=96, beatGrids=["1/16"] * 4, bts=bts5,
        pedSpans=[(0.50, 1.25)], spbFallback=0.5,
    )
    assert slotsN6[0][0].endDiv == 72, f"N6 Beat-3 pedaled chord stopped short of quarter note: {slotsN6[0][0]}"

    # (d) Trailing 4-div tuplet-rest elimination: note [4..8] followed by rest to @24 snaps to @12 (zero 4-div tuplet rest!)
    nTrail = NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.083, offsetSec=0.166, rawDurationSec=0.083, velocity=76)
    slotsTrail = _cleanSingleChordSlot(
        sDiv=4, eDiv=8, gName="1/24", notesU=[nTrail], nxtS=24,
        measureDivs=96, beatGrids=["1/24", "1/16", "1/16", "1/16"], bts=bts5,
        pedSpans=[], spbFallback=0.5,
    )
    assert slotsTrail[0][0].endDiv == 12, f"Trailing tuplet note left 4-div tuplet rest before @12: {slotsTrail[0][0]}"

    # (e) Triplet 8-div micro-bridge: [24..32] before nxtS=40 bridges to 40 (no mid-triplet rest!)
    nTrip = NoteEvent(instrumentId="piano_lh", midiPitch=69, onsetSec=0.50, offsetSec=0.68, rawDurationSec=0.18, velocity=78)
    slotsTrip = _cleanSingleChordSlot(
        sDiv=24, eDiv=32, gName="1/12", notesU=[nTrip], nxtS=40,
        measureDivs=96, beatGrids=["1/16", "1/12", "1/16", "1/16"], bts=bts5,
        pedSpans=[], spbFallback=0.5,
    )
    assert slotsTrip[0][0].endDiv == 40, f"Triplet 8-div gap left middle triplet rest: {slotsTrip[0][0]}"





def test_gould_beat_unit_staccato_conservation_and_half_beat_sextuplet_fill() -> None:
    """Gould p.117 beat-start short note -> quarter staccato across 4/4, 3/4, 60/160 BPM, and half-beat sextuplet fill."""
    from engine.conductor.VoiceSlotCleaner import _applyGouldBeatUnitStaccatoPass
    from engine.Schema import QuantizedSlot

    for measureDivs, nBeats in ((96, 4), (72, 3)):
        for bpm in (60.0, 160.0):
            spb = 60.0 / bpm
            bts = [k * spb for k in range(nBeats + 1)]
            nDown = NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.0, offsetSec=0.22 * spb, velocity=86)
            nBeat2 = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=spb, offsetSec=spb + 0.20 * spb, velocity=82)
            nDot16 = NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=spb + 0.75 * spb, offsetSec=spb + 0.95 * spb, velocity=80)
            raw = [
                (nDown.onsetSec, nDown.offsetSec, nDown, 0, 6, "1/16"),
                (nBeat2.onsetSec, nBeat2.offsetSec, nBeat2, 24, 30, "1/16"),
                (nDot16.onsetSec, nDot16.offsetSec, nDot16, 42, 48, "1/16"),
            ]
            cleaned = _cleanVoiceSlots(raw, measureDivs=measureDivs, beatGrids=["1/16"] * nBeats, beatTimesSec=bts, tempoBpm=bpm)
            byStart = {sl.startDiv: sl for sl, _ in cleaned}
            assert byStart[0].endDiv == 24 and byStart[0].articulation == "staccato"
            assert byStart[24].endDiv == 42

    nTerm = NoteEvent(instrumentId="piano_rh", midiPitch=81, onsetSec=0.0, offsetSec=0.10, velocity=105)
    cleanedTerm = _cleanVoiceSlots(
        [(0.0, 0.10, nTerm, 0, 6, "1/16")], measureDivs=96, beatGrids=["1/16"] * 4,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0], tempoBpm=120.0,
    )
    assert cleanedTerm[0][0].endDiv == 24 and cleanedTerm[0][0].articulation == "staccato"

    sextCell = [
        (QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=77, startDiv=48, endDiv=52, gridName="1/24"), 1.00),
        (QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=74, startDiv=52, endDiv=56, gridName="1/24"), 1.08),
        (QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=76, startDiv=56, endDiv=60, gridName="1/24"), 1.16),
        (QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=68, startDiv=60, endDiv=64, gridName="1/24", articulation="staccato"), 1.24),
    ]
    filled = _applyGouldBeatUnitStaccatoPass(sextCell, measureDivs=96, maxTotalDivs=96)
    assert filled[-1][0].endDiv == 72


def test_cross_grid_adjacent_chord_never_shatters_into_1_or_2_div_micro_rest() -> None:
    """A 1/32 slot [54,57) in a 1/24 beat or 1/24 slot [4,8) in a 1/16 beat must preserve endDiv==nxtS (no 64th rest)."""
    bts5 = [k * 0.5 for k in range(5)]
    n32 = NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=1.125, offsetSec=1.188, rawDurationSec=0.063, velocity=84)
    sl32 = _cleanSingleChordSlot(
        sDiv=54, eDiv=57, gName="1/32", notesU=[n32], nxtS=57,
        measureDivs=96, beatGrids=["1/16", "1/16", "1/24", "1/16"], bts=bts5, pedSpans=[], spbFallback=0.5,
    )
    assert sl32[0][0].startDiv == 54 and sl32[0][0].endDiv == 57

    n24 = NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=0.083, offsetSec=0.166, rawDurationSec=0.083, velocity=88)
    sl24 = _cleanSingleChordSlot(
        sDiv=4, eDiv=8, gName="1/24", notesU=[n24], nxtS=8,
        measureDivs=96, beatGrids=["1/16", "1/16", "1/16", "1/16"], bts=bts5, pedSpans=[], spbFallback=0.5,
    )
    assert sl24[0][0].startDiv == 4 and sl24[0][0].endDiv == 8
