from __future__ import annotations

import pytest

from engine.spectral.NeuralPiano import RawPianoNote
from engine.spectral.PianoHandSplitter import _pruneBeam, splitPianoHandsDp


def test_fx60_single_hand_triads_6ths_and_octaves_not_torn_apart() -> None:
    """[FX60.1] Single-hand RH/LH triads, RH parallel 6ths, and LH bass octaves must stay intact in one hand."""
    # (a) Solo RH triad C5-E5-G5 repeated at 0.20s (LH rests) -> 100% piano_rh
    rhTriads = [
        RawPianoNote(midiPitch=p, onsetSec=i * 0.20, offsetSec=i * 0.20 + 0.16, velocity=80)
        for i in range(6)
        for p in (72, 76, 79)
    ]
    evRhTri = splitPianoHandsDp(rhTriads)
    assert all(n.instrumentId == "piano_rh" for n in evRhTri), (
        f"Solo RH C5-E5-G5 triad torn apart: {[(n.midiPitch, n.instrumentId) for n in evRhTri if n.instrumentId != 'piano_rh']}"
    )

    # (b) Solo LH triad C3-E3-G3 repeated at 0.20s (RH rests) -> 100% piano_lh
    lhTriads = [
        RawPianoNote(midiPitch=p, onsetSec=i * 0.20, offsetSec=i * 0.20 + 0.16, velocity=80)
        for i in range(6)
        for p in (48, 52, 55)
    ]
    evLhTri = splitPianoHandsDp(lhTriads)
    assert all(n.instrumentId == "piano_lh" for n in evLhTri), (
        f"Solo LH C3-E3-G3 triad torn apart: {[(n.midiPitch, n.instrumentId) for n in evLhTri if n.instrumentId != 'piano_lh']}"
    )

    # (c) Solo RH parallel 6ths E5-C6..A5-F6 (Chopin Op. 25 No. 8 style, LH rests) -> 100% piano_rh
    rhSixths = [
        RawPianoNote(midiPitch=p, onsetSec=i * 0.15, offsetSec=i * 0.15 + 0.12, velocity=82)
        for i, (lo, hi) in enumerate(((76, 84), (77, 86), (79, 88), (81, 89), (79, 88), (77, 86)))
        for p in (lo, hi)
    ]
    evSixths = splitPianoHandsDp(rhSixths)
    assert all(n.instrumentId == "piano_rh" for n in evSixths), (
        f"Solo RH parallel 6ths torn apart: {[(n.midiPitch, n.instrumentId) for n in evSixths if n.instrumentId != 'piano_rh']}"
    )

    # (d) Solo LH bass octaves C2-C3..A2-A3 (RH rests) -> 100% piano_lh
    lhOctaves = [
        RawPianoNote(midiPitch=p, onsetSec=i * 0.18, offsetSec=i * 0.18 + 0.14, velocity=86)
        for i, base in enumerate((36, 38, 40, 41, 43, 45))
        for p in (base, base + 12)
    ]
    evLhOct = splitPianoHandsDp(lhOctaves)
    assert all(n.instrumentId == "piano_lh" for n in evLhOct), (
        f"Solo LH bass octaves torn apart: {[(n.midiPitch, n.instrumentId) for n in evLhOct if n.instrumentId != 'piano_lh']}"
    )


def test_fx60_hand_crossing_chopin_lh_arpeggio_and_fast_lh_octaves() -> None:
    """[FX60.2] Allow valid hand-crossing over sustained RH, keep Chopin LH arpeggio C5 peak, and keep fast LH octaves."""
    # (e1) Valid hand-crossing: RH holds sustained G4(67) [0.0..1.2s] while LH alternates C3(48) <-> C6(84)
    crossingNotes = [
        RawPianoNote(midiPitch=67, onsetSec=0.00, offsetSec=1.20, velocity=78),
        RawPianoNote(midiPitch=48, onsetSec=0.00, offsetSec=0.14, velocity=80),
        RawPianoNote(midiPitch=84, onsetSec=0.25, offsetSec=0.40, velocity=80),
        RawPianoNote(midiPitch=48, onsetSec=0.50, offsetSec=0.64, velocity=80),
        RawPianoNote(midiPitch=84, onsetSec=0.75, offsetSec=0.90, velocity=80),
    ]
    evCross = splitPianoHandsDp(crossingNotes)
    c6Notes = [n for n in evCross if n.midiPitch == 84]
    g4Note = [n for n in evCross if n.midiPitch == 67][0]
    assert g4Note.instrumentId == "piano_rh"
    assert all(n.instrumentId == "piano_lh" for n in c6Notes), (
        f"LH hand-crossing C6(84) over sustained RH G4(67) was stolen by RH: {[(n.onsetSec, n.instrumentId) for n in c6Notes]}"
    )

    # (e2) Chopin Nocturne LH arpeggio C3-G3-E4-C5 [48,55,64,72] under RH melody E5(76) -> C5(72) stays in piano_lh
    arpNotes: list[RawPianoNote] = []
    arpSeq = [48, 55, 64, 72, 64, 55] * 2
    for i, p in enumerate(arpSeq):
        t0 = i * 0.12
        arpNotes.append(RawPianoNote(midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.10, velocity=74))
        if i % 6 == 3:  # RH melody E5(76) enters simultaneously with LH peak C5(72)
            arpNotes.append(RawPianoNote(midiPitch=76, onsetSec=t0, offsetSec=t0 + 0.50, velocity=86))
    evArp = splitPianoHandsDp(arpNotes)
    c5Notes = [n for n in evArp if n.midiPitch == 72]
    assert all(n.instrumentId == "piano_lh" for n in c5Notes), (
        f"Chopin LH arpeggio peak C5(72) was stolen by RH: {[(n.onsetSec, n.instrumentId) for n in c5Notes]}"
    )

    # (e3) Fast LH octaves [48, 60] under slower RH melody G4(67) -> C4(60) stays in piano_lh
    lhFastOct: list[RawPianoNote] = []
    for i in range(8):
        t0 = i * 0.10
        lhFastOct.append(RawPianoNote(midiPitch=48, onsetSec=t0, offsetSec=t0 + 0.08, velocity=84))
        lhFastOct.append(RawPianoNote(midiPitch=60, onsetSec=t0, offsetSec=t0 + 0.08, velocity=84))
        if i % 4 == 0:
            lhFastOct.append(RawPianoNote(midiPitch=67, onsetSec=t0, offsetSec=t0 + 0.35, velocity=88))
    evFastOct = splitPianoHandsDp(lhFastOct)
    c4Notes = [n for n in evFastOct if n.midiPitch == 60]
    assert all(n.instrumentId == "piano_lh" for n in c4Notes), (
        f"Fast LH octave upper note C4(60) was ripped into RH: {[(n.onsetSec, n.instrumentId) for n in c4Notes]}"
    )


def test_fx60_prune_beam_preserves_distinct_ioi_and_run_regimes() -> None:
    """[FX60.3] _pruneBeam must not collapse distinct IOI speed regimes or run depths > 2 at the same hand centers."""
    # Two states with identical (pLh=48, pRh=68, rLh=2, rRh=2) but different ioiRh (0.08s fast vs 0.35s slow)
    slowCheaper = (1.0, 48.0, 68.0, 1.0, 1.0, 2, 2, 0.35, 0.35, 0, 1)
    fastSlightlyCostlier = (1.5, 48.0, 68.0, 1.0, 1.0, 2, 2, 0.35, 0.08, 1, 1)
    deepRunState = (1.8, 48.0, 68.0, 1.0, 1.0, 2, 5, 0.35, 0.08, 2, 1)

    pruned = _pruneBeam([slowCheaper, fastSlightlyCostlier, deepRunState], beamWidth=8)
    assert len(pruned) == 3, f"_pruneBeam collapsed distinct IOI/run states into {len(pruned)} state(s)"

    with pytest.raises(ValueError):
        _pruneBeam([slowCheaper], beamWidth=0)


def test_fx61_cluster_piano_onsets_2nd_chords_dtprev_dup_and_guard() -> None:
    """[FX61.1] Keep 2nd chords with 18ms spread, compute dtPrev from cluster onset, avoid dup dt=0 split, guard <0."""
    from engine.spectral.PianoHandSplitter import _clusterPianoOnsets

    # (a1) Major/minor 2nd chord C4-D4-E4-G4 with 18ms natural micro-asynchrony -> 1 cluster (not split at 14ms!)
    add2Chord = [
        RawPianoNote(midiPitch=60, onsetSec=0.000, offsetSec=0.5, velocity=80),
        RawPianoNote(midiPitch=62, onsetSec=0.018, offsetSec=0.5, velocity=80),
        RawPianoNote(midiPitch=64, onsetSec=0.020, offsetSec=0.5, velocity=80),
        RawPianoNote(midiPitch=67, onsetSec=0.022, offsetSec=0.5, velocity=80),
    ]
    clsAdd2 = _clusterPianoOnsets(add2Chord, 0.035)
    assert len(clsAdd2) == 1 and len(clsAdd2[0]) == 4, f"Add2 chord split into {len(clsAdd2)} clusters"

    # (a2) dtPrev must use cluster onset (0.000), NOT lowest-pitch note struck last (0.040)!
    # Next chord at 0.260..0.304 (44ms roll) has true dtPrev=0.260 > 0.25 -> maxWin=0.048 -> stays 1 cluster!
    twoChords = [
        RawPianoNote(midiPitch=64, onsetSec=0.000, offsetSec=0.20, velocity=80),
        RawPianoNote(midiPitch=36, onsetSec=0.040, offsetSec=0.20, velocity=80),  # lowest pitch struck 40ms later
        RawPianoNote(midiPitch=48, onsetSec=0.260, offsetSec=0.70, velocity=80),
        RawPianoNote(midiPitch=55, onsetSec=0.304, offsetSec=0.70, velocity=80),  # 44ms roll, minDp=7
    ]
    clsTwo = _clusterPianoOnsets(twoChords, 0.035)
    assert len(clsTwo) == 2 and len(clsTwo[1]) == 2, f"dtPrev used lowest pitch instead of cluster onset: {[len(c) for c in clsTwo]}"

    # (a3) Exact simultaneous duplicate pitch (dt=0.0) must not create a phantom 0-gap second cluster
    dupNotes = [
        RawPianoNote(midiPitch=60, onsetSec=0.500, offsetSec=0.90, velocity=80),
        RawPianoNote(midiPitch=60, onsetSec=0.500, offsetSec=0.90, velocity=78),
    ]
    assert len(_clusterPianoOnsets(dupNotes, 0.035)) == 1

    # (f) Negative clusterWindowSec rejected loudly
    with pytest.raises(ValueError):
        _clusterPianoOnsets(dupNotes, -0.01)


def test_fx61_hand_anatomy_10th_playable_and_8_level_dynamics() -> None:
    """[FX61.3] 10th (16 st) must have playable stretch cost (<25, not +99.6) and dynamics cover all 8 levels ppp..fff."""
    from engine.Schema import DYNAMICS_ORDER_8
    from engine.spectral.PianoHandSplitter import _handAnatomyCost, _velocityToInitialDynamic

    c10 = _handAnatomyCost([48, 64])  # Major 10th = 16 semitones
    assert 0.0 < c10 < 25.0, f"Major 10th penalized excessively: {c10:.2f}"
    assert _handAnatomyCost([64, 48]) == pytest.approx(c10)  # unsorted-safe!

    gotDyns = tuple(_velocityToInitialDynamic(v) for v in (16, 32, 48, 64, 80, 96, 110, 124))
    assert gotDyns == DYNAMICS_ORDER_8, f"Expected full 8-level {DYNAMICS_ORDER_8}, got {gotDyns}"


def test_fx61_prior_uses_custom_rh_lh_ids_and_guards_nonfinite() -> None:
    """[FX61.2] _priorCost must query custom rhId/lhId (never hardcode piano_rh/piano_lh) & guard non-finite returns."""
    seenInsts: set[str] = set()

    class _SpyPrior:
        def logProbVoiceLeading(self, instId: str, dl: int) -> float:
            seenInsts.add(instId)
            return -0.5

        def logProbCooccurrence(self, instA: str, instB: str, ic: int) -> float:
            seenInsts.add(instA)
            seenInsts.add(instB)
            return float("-inf")  # must not poison beam!

    raw = [
        RawPianoNote(midiPitch=48, onsetSec=0.0, offsetSec=0.4, velocity=80),
        RawPianoNote(midiPitch=72, onsetSec=0.0, offsetSec=0.4, velocity=80),
        RawPianoNote(midiPitch=50, onsetSec=0.5, offsetSec=0.9, velocity=80),
        RawPianoNote(midiPitch=74, onsetSec=0.5, offsetSec=0.9, velocity=80),
    ]
    out = splitPianoHandsDp(raw, rhId="harp_upper", lhId="harp_lower", prior=_SpyPrior())  # type: ignore[arg-type]
    assert len(out) == 4
    assert "harp_upper" in seenInsts and "harp_lower" in seenInsts
    assert "piano_rh" not in seenInsts and "piano_lh" not in seenInsts


def test_fx61_reassign_filters_red_notes_resets_stale_voice_and_duration_clamp() -> None:
    """[FX61.2] reassignPianoHandsOnNotes isolates Track-B red notes & resets stale voice=2; split clamps durationSec."""
    from engine.Schema import NoteEvent
    from engine.spectral.PianoHandSplitter import reassignPianoHandsOnNotes

    # Track-A treble note currently mislabeled piano_lh with stale voice=2, plus an advisory red note
    misplaced = NoteEvent(
        instrumentId="piano_lh", midiPitch=84, onsetSec=0.5, offsetSec=1.0, velocity=80, voice=2, source="neural_piano"
    )
    bassNote = NoteEvent(
        instrumentId="piano_lh", midiPitch=36, onsetSec=0.5, offsetSec=1.0, velocity=80, voice=1, source="neural_piano"
    )
    redNote = NoteEvent(
        instrumentId="piano_lh",
        midiPitch=79,
        onsetSec=0.5,
        offsetSec=1.0,
        velocity=75,
        voice=2,
        source="advisory_red_imputation",
        isAdvisoryRedNote=True,
        advisoryReason="test",
        advisoryConfidence=0.6,
    )
    reassigned = reassignPianoHandsOnNotes([bassNote, misplaced, redNote])
    moved = [n for n in reassigned if n.midiPitch == 84][0]
    keptRed = [n for n in reassigned if n.isAdvisoryRedNote][0]
    assert moved.instrumentId == "piano_rh" and moved.voice == 1, f"Stale voice=2 survived cross-staff move: {moved}"
    assert keptRed.instrumentId == "piano_lh" and keptRed.voice == 2, "Advisory red note was mutated by Track-A resplit"

    # durationSec clamping on splitPianoHandsDp
    rawLate = [
        RawPianoNote(midiPitch=60, onsetSec=0.80, offsetSec=1.50, velocity=80),
        RawPianoNote(midiPitch=64, onsetSec=1.20, offsetSec=1.60, velocity=80),
    ]
    clamped = splitPianoHandsDp(rawLate, durationSec=1.0)
    assert len(clamped) == 1 and clamped[0].offsetSec <= 1.0 and clamped[0].confidence == pytest.approx(0.5)


def test_rf2b2_16_add2_chord_25ms_spread_and_5ms_dup_jitter() -> None:
    """[RF2B2-16] Isolated Add2 chord with 25ms spread stays 1 cluster, fast scale splits, & <=5ms dup jitter merges."""
    from engine.spectral.PianoHandSplitter import _clusterPianoOnsets

    # Add2 chord with 25ms spread (dtPrev > 0.15) -> 1 cluster
    add2Slow = [
        RawPianoNote(midiPitch=60, onsetSec=0.000, offsetSec=0.5, velocity=80),
        RawPianoNote(midiPitch=62, onsetSec=0.025, offsetSec=0.5, velocity=80),
        RawPianoNote(midiPitch=64, onsetSec=0.026, offsetSec=0.5, velocity=80),
        RawPianoNote(midiPitch=67, onsetSec=0.028, offsetSec=0.5, velocity=80),
    ]
    clsSlow = _clusterPianoOnsets(add2Slow, 0.035)
    assert len(clsSlow) == 1 and len(clsSlow[0]) == 4, f"Isolated 25ms Add2 chord split into {[len(c) for c in clsSlow]}"

    # Fast stepwise run (dtPrev = 0.08 <= 0.15) with 25ms gap between C4 and D4 -> still splits
    fastRun = [
        RawPianoNote(midiPitch=59, onsetSec=0.000, offsetSec=0.07, velocity=80),
        RawPianoNote(midiPitch=60, onsetSec=0.080, offsetSec=0.15, velocity=80),
        RawPianoNote(midiPitch=62, onsetSec=0.105, offsetSec=0.18, velocity=80),
    ]
    clsFast = _clusterPianoOnsets(fastRun, 0.035)
    assert len(clsFast) == 3, f"Fast stepwise run merged at 25ms: {[len(c) for c in clsFast]}"

    # Duplicate pitch with 3ms jitter (<= 0.005) stays 1 cluster; 10ms re-strike (> 0.005) splits
    dupJitter = [
        RawPianoNote(midiPitch=60, onsetSec=0.500, offsetSec=0.90, velocity=80),
        RawPianoNote(midiPitch=60, onsetSec=0.503, offsetSec=0.90, velocity=78),
    ]
    assert len(_clusterPianoOnsets(dupJitter, 0.035)) == 1

    dupRestrike = [
        RawPianoNote(midiPitch=60, onsetSec=0.500, offsetSec=0.508, velocity=80),
        RawPianoNote(midiPitch=60, onsetSec=0.510, offsetSec=0.900, velocity=78),
    ]
    assert len(_clusterPianoOnsets(dupRestrike, 0.035)) == 2


def test_rf3b2_08_fast_parallel_run_with_narrow_mid_cluster_and_025s_dt_stays_two_hand() -> None:
    """[RF3B2-08] Fast two-hand cascade at dt=0.25s with 1 narrow mid-run convergence stays masked as two-hand."""
    from engine.spectral.PianoHandSplitter import _clusterPianoOnsets, _fastDualVoiceMask, _handAnatomyCost

    # 1) Non-octave stretch span=14 (M9th) has stronger 1.8x stretch cost while M10th stays < 25.0
    assert _handAnatomyCost([48, 62]) >= 9.0, f"M9th stretch penalty too weak: {_handAnatomyCost([48, 62]):.2f}"
    assert _handAnatomyCost([48, 64]) < 25.0

    # 2) Winter Wind-like two-hand cascade at dt=0.25s with 1 momentary narrow span=10 in the middle
    pairs = [(59, 75), (60, 76), (62, 72), (61, 76), (59, 75), (57, 72)]
    raw = [
        RawPianoNote(midiPitch=p, onsetSec=round(i * 0.25, 4), offsetSec=round(i * 0.25 + 0.18, 4), velocity=86)
        for i, (lo, hi) in enumerate(pairs)
        for p in (lo, hi)
    ]
    cls = _clusterPianoOnsets(sorted(raw, key=lambda n: (n.onsetSec, n.midiPitch)), 0.035)
    clTimes = [float(sum(n.onsetSec for n in c) / len(c)) for c in cls]
    mask = _fastDualVoiceMask(cls, clTimes)
    assert all(mask), f"Narrow mid-run cluster or dt=0.25s broke two-hand fastDualVoiceMask: {mask}"


def test_ghp11_dual_streaming_seven_semitone_span_incentivizes_two_hand_split() -> None:
    """[GHP-11] When both RH and LH are actively streaming, spans >=7 semitones stay split rather than collapsing to RH."""
    from engine.spectral.PianoHandSplitter import _streamContinuityCost

    cSplit = _streamContinuityCost([55], [62], prevLh=53.0, prevRh=64.0, flags=(True, True, False, False))
    cCollapse = _streamContinuityCost([], [55, 62], prevLh=53.0, prevRh=64.0, flags=(True, True, False, False))
    assert cSplit < 0.0 and cCollapse > 0.0, f"Dual-streaming 7-st span lost split incentive: split={cSplit}, collapse={cCollapse}"


def test_cp2b_r08_dual_streaming_solo_upper_octave_not_stolen_by_faster_lh() -> None:
    """[CP2B R-08] In a fast parallel two-hand scale, a solo RH note when LH drops a note must NOT jump +12st into LH."""
    from engine.spectral.PianoHandSplitter import _streamContinuityCost

    # Unit-level cost check: both streaming, LH slightly faster (lhDominantFast=True), solo A3(57) near prevRh=56 vs prevLh=44
    cStealLh = _streamContinuityCost([57], [], prevLh=44.0, prevRh=56.0, flags=(True, True, True, False))
    cKeepRh = _streamContinuityCost([], [57], prevLh=44.0, prevRh=56.0, flags=(True, True, True, False))
    assert cStealLh >= cKeepRh, f"Dominant LH bonus stole solo RH A3(57) across octave: lh={cStealLh}, rh={cKeepRh}"

    # End-to-end Bar 95-style parallel ascending scale where LH plays solo C2/D2 (so ioiLh < ioiRh) then RH plays solo A3(57)
    raw = [
        RawPianoNote(midiPitch=33, onsetSec=0.000, offsetSec=0.075, velocity=80),
        RawPianoNote(midiPitch=35, onsetSec=0.030, offsetSec=0.120, velocity=77),
        RawPianoNote(midiPitch=47, onsetSec=0.031, offsetSec=0.080, velocity=68),
        RawPianoNote(midiPitch=36, onsetSec=0.055, offsetSec=0.125, velocity=76),
        RawPianoNote(midiPitch=38, onsetSec=0.145, offsetSec=0.195, velocity=74),
        RawPianoNote(midiPitch=42, onsetSec=0.265, offsetSec=0.355, velocity=76),
        RawPianoNote(midiPitch=54, onsetSec=0.264, offsetSec=0.335, velocity=78),
        RawPianoNote(midiPitch=44, onsetSec=0.332, offsetSec=0.400, velocity=76),
        RawPianoNote(midiPitch=56, onsetSec=0.331, offsetSec=0.380, velocity=77),
        RawPianoNote(midiPitch=57, onsetSec=0.405, offsetSec=0.470, velocity=81),
        RawPianoNote(midiPitch=47, onsetSec=0.450, offsetSec=0.520, velocity=76),
        RawPianoNote(midiPitch=59, onsetSec=0.451, offsetSec=0.520, velocity=82),
        RawPianoNote(midiPitch=48, onsetSec=0.515, offsetSec=0.585, velocity=76),
        RawPianoNote(midiPitch=60, onsetSec=0.514, offsetSec=0.585, velocity=82),
        RawPianoNote(midiPitch=50, onsetSec=0.566, offsetSec=0.635, velocity=76),
        RawPianoNote(midiPitch=62, onsetSec=0.609, offsetSec=0.680, velocity=81),
        RawPianoNote(midiPitch=64, onsetSec=0.634, offsetSec=0.705, velocity=82),
        RawPianoNote(midiPitch=54, onsetSec=0.700, offsetSec=0.770, velocity=76),
        RawPianoNote(midiPitch=66, onsetSec=0.701, offsetSec=0.770, velocity=84),
    ]
    ev = splitPianoHandsDp(raw)
    byOnsetPitch = {(round(n.onsetSec, 3), n.midiPitch): n.instrumentId for n in ev}
    assert byOnsetPitch[(0.405, 57)] == "piano_rh", f"Solo A3(57) stolen by LH: {byOnsetPitch[(0.405, 57)]}"
    assert byOnsetPitch[(0.609, 62)] == "piano_rh", f"Solo D4(62) stolen by LH: {byOnsetPitch[(0.609, 62)]}"
    assert byOnsetPitch[(0.634, 64)] == "piano_rh", f"Solo E4(64) stolen by LH: {byOnsetPitch[(0.634, 64)]}"


def test_t4_free_hand_crossing_requires_gt_octave_not_smooth_tension() -> None:
    """Smooth 7..12st held tension must NOT trigger _isFreeHandCrossing (would cancel crossing cost on pedaled octaves)."""
    from engine.spectral.PianoHandSplitter import _isFreeHandCrossing

    heldB3 = (59, 59, 1.80)
    assert not _isFreeHandCrossing([47, 56], [], heldB3, 0.0, 1.30), "12st octave triggered free-hand-crossing"
    heldG4 = (67, 67, 1.20)
    assert _isFreeHandCrossing([84], [], heldG4, 0.0, 0.25), "17st (>1 octave) crossing must still trigger free crossing"






