"""FX163 unit tests for engine/export/DurationDecomposer.py (Audit #50 F-01..F-06, H-01..H-03)."""
from __future__ import annotations

import pytest

from engine.export.DurationDecomposer import (
    _computeTupletMarks,
    _decomposeDuration,
    _decomposeWithMidpoint,
    computeTokenEffectiveTempo,
)


def _makePlanFromChunks(startDiv: int, chunks: list[tuple]) -> list[tuple]:
    """Build a MeasureXMLEmitter-compatible 10-element plan list from duration chunks."""
    plan: list[tuple] = []
    cur = startDiv
    for cDivs, cType, cDots, isTrip, tNorm in chunks:
        plan.append((False, cur, cDivs, cType, cDots, isTrip, tNorm, None, [], []))
        cur += cDivs
    return plan


def test_fx163_1_exact_duration_conservation_and_rest_32nd_tail() -> None:
    """[FX163.1] Exhaustive sum(cDivs) == dur for ALL dur in 1..144 & start in 0..95, plus clean 12+3 rest."""
    # Direct _decomposeDuration conservation for all dur in 1..144 (incl. rem in {1, 2, 5})
    for dur in range(1, 145):
        for tBase in (None, "16th", "eighth"):
            chunks = _decomposeDuration(dur, tripletBase=tBase)
            assert sum(c[0] for c in chunks) == dur, (
                f"_decomposeDuration({dur}, tBase={tBase}) violated conservation: {chunks}"
            )
            assert all(c[0] > 0 for c in chunks)

    # Exhaustive _decomposeWithMidpoint conservation across 4/4 (all start in 0..95, dur in 1..96-start)
    for start in range(0, 96):
        for dur in range(1, 97 - start):
            for isRest in (False, True):
                chunks = _decomposeWithMidpoint(start, dur, 96, 4, 4, isRest=isRest)
                assert sum(c[0] for c in chunks) == dur, (
                    f"_decomposeWithMidpoint(start={start}, dur={dur}, isRest={isRest}) leaked {sum(c[0] for c in chunks)} != {dur}: {chunks}"
                )

    # 15 divs decomposes as 12+3 (never 9+6 breaking sub-beat metric!)
    rest15 = _decomposeDuration(15)
    assert [c[0] for c in rest15] == [12, 3], f"Rest 15 divs corrupted metric into {rest15}"


def test_fx163_2_zero_orphan_tuplets_non_44_midpoints_and_no_shattering() -> None:
    """[FX163.2] 0 orphan <time-modification>, 6/8 & non-4/4 midpoints/tuplets, and no 6-7 tie shattering."""
    # (a) Zero orphan <time-modification>: for ALL dur in 1..48 at start=0, after _computeTupletMarks,
    # NO token may have isTrip=True unless it belongs to a matched start..stop tuplet group!
    for dur in range(1, 49):
        chunks = _decomposeWithMidpoint(0, dur, 96, 4, 4, isRest=False)
        plan = _makePlanFromChunks(0, chunks)
        marks, _, _ = _computeTupletMarks(plan)
        inGroup = False
        for idx, tok in enumerate(plan):
            if marks[idx] == "start":
                assert not inGroup, f"Nested tuplet start at dur={dur}: {plan}"
                inGroup = True
            if tok[5]:  # isTriplet
                assert inGroup, f"Orphan <time-modification> (isTrip=True, mark={marks[idx]}) at dur={dur}: {plan}"
            if marks[idx] == "stop":
                assert inGroup, f"Unmatched tuplet stop at dur={dur}: {plan}"
                inGroup = False
        assert not inGroup, f"Unclosed tuplet at dur={dur}: {plan}"

    # (b) 6/8 Beat 2 eighth-triplet (36..44, 44..52, 52..60): middle note 44..52 must NOT be split into 4+4,
    # and all 3 notes must form ONE clean 3:2 eighth-triplet!
    c0 = _decomposeWithMidpoint(36, 8, 72, 6, 8, isRest=False)
    c1 = _decomposeWithMidpoint(44, 8, 72, 6, 8, isRest=False)
    c2 = _decomposeWithMidpoint(52, 8, 72, 6, 8, isRest=False)
    assert [c[0] for c in c0] == [8] and [c[0] for c in c1] == [8] and [c[0] for c in c2] == [8], (
        f"6/8 Beat 2 triplet shattered: c0={c0}, c1={c1}, c2={c2}"
    )
    plan68 = _makePlanFromChunks(36, c0 + c1 + c2)
    marks68, norms68, ratios68 = _computeTupletMarks(plan68, timeSigNum=6, timeSigDen=8)
    assert marks68 == ["start", None, "stop"], f"6/8 Beat 2 triplet marks wrong: {marks68}"
    assert norms68 == ["eighth", "eighth", "eighth"] and ratios68 == [(3, 2), (3, 2), (3, 2)]

    # (c) Non-4/4 midpoints:
    # 6/8 (72 divs, midpoint 36): note [12..60] & rest [0..48] must split at 36
    assert [c[0] for c in _decomposeWithMidpoint(12, 48, 72, 6, 8, isRest=False)] == [24, 24]
    assert [c[0] for c in _decomposeWithMidpoint(0, 48, 72, 6, 8, isRest=True)] == [36, 12]
    # 3/4 (72 divs): rest [24..72] must split into two quarter rests [24, 24]
    assert [c[0] for c in _decomposeWithMidpoint(24, 48, 72, 3, 4, isRest=True)] == [24, 24]
    # 2/2 (96 divs, midpoint 48): rest [24..72] must split at 48
    assert [c[0] for c in _decomposeWithMidpoint(24, 48, 96, 2, 2, isRest=True)] == [24, 24]
    # 12/8 (144 divs, midpoint 72): note [36..108] allowed, rest [36..108] splits at 72
    assert [c[0] for c in _decomposeWithMidpoint(36, 72, 144, 12, 8, isRest=True)] == [36, 36]
    # 5/4 (120 divs, midpoint 72) & 7/8 (84 divs, midpoint 48)
    assert [c[0] for c in _decomposeWithMidpoint(48, 48, 120, 5, 4, isRest=True)] == [24, 24]
    assert [c[0] for c in _decomposeWithMidpoint(24, 48, 84, 7, 8, isRest=True)] == [24, 24]

    # (d) No 6-7 tie shattering on long notes entering/leaving tuplet grids:
    # [0..76] -> [72, 4] (2 chunks, NOT 7!)
    ch0_76 = _decomposeWithMidpoint(0, 76, 96, 4, 4, isRest=False)
    assert len(ch0_76) <= 3 and sum(c[0] for c in ch0_76) == 76, f"[0..76] shattered into {len(ch0_76)} chunks: {ch0_76}"
    # [4..96] -> [8, 36, 48] (3 chunks, NOT 8!)
    ch4_96 = _decomposeWithMidpoint(4, 92, 96, 4, 4, isRest=False)
    assert len(ch4_96) <= 4 and sum(c[0] for c in ch4_96) == 92, f"[4..96] shattered into {len(ch4_96)} chunks: {ch4_96}"


def test_fx163_3_compute_token_effective_tempo_nan_inf_and_bounds() -> None:
    """[FX163.3] Reject NaN/Inf/<=0 fallbackBpm, beat tempo, divisions, and fermataStretch."""
    # NaN in beat tempo or fallbackBpm must raise ValueError (NOT silently clamp to 480.0 BPM!)
    with pytest.raises(ValueError):
        computeTokenEffectiveTempo(0, 24, {0: float("nan")})
    with pytest.raises(ValueError):
        computeTokenEffectiveTempo(0, 24, {0: float("inf")})
    with pytest.raises(ValueError):
        computeTokenEffectiveTempo(0, 24, {0: -60.0})
    with pytest.raises(ValueError):
        computeTokenEffectiveTempo(0, 24, {}, fallbackBpm=float("nan"))
    with pytest.raises(ValueError):
        computeTokenEffectiveTempo(0, 0, {}, fallbackBpm=0.0)
    with pytest.raises(ValueError):
        computeTokenEffectiveTempo(0, 24, {0: 100.0}, divisions=0)
    with pytest.raises(ValueError):
        computeTokenEffectiveTempo(0, 24, {0: 100.0}, isFermata=True, fermataStretch=0.0)
    with pytest.raises(ValueError):
        computeTokenEffectiveTempo(0, 24, {0: 100.0}, isFermata=True, fermataStretch=float("nan"))

    # Valid nominal & fermata calculations remain exact
    assert computeTokenEffectiveTempo(0, 24, {0: 60.0}) == 60.0
    assert computeTokenEffectiveTempo(0, 48, {0: 40.0, 24: 60.0}) == 48.0
    assert computeTokenEffectiveTempo(0, 24, {0: 40.0}, isFermata=True) == 80.0


def test_rf2b4_35_offbeat_44_never_merges_cross_beat_24div_tuplet_and_keeps_68_beat2() -> None:
    """[RF2B4-35] In 4/4 off-beat pos=12,36,60,84 must only match 12-div triplets; 6/8 Beat 2 pos=36 stays valid."""
    # Case A: [12..24] (4,4,4) + [24..36] (4,4,4) in 4/4 -> TWO 3:2 16th-triplets, NEVER one cross-beat 6:4 sextuplet
    chunksA = [(4, "16th", 0, True, "16th")] * 6
    planA = _makePlanFromChunks(12, chunksA)
    marksA, normsA, ratiosA = _computeTupletMarks(planA, timeSigNum=4, timeSigDen=4)
    assert marksA == ["start", None, "stop", "start", None, "stop"], (
        f"[12..24]+[24..36] merged across beatline in 4/4: marks={marksA}, ratios={ratiosA}"
    )
    assert normsA == ["16th"] * 6 and ratiosA == [(3, 2)] * 6

    # Default 4/4 call matches explicit timeSigNum=4, timeSigDen=4
    planA1 = _makePlanFromChunks(12, chunksA)
    marksA1, _, ratiosA1 = _computeTupletMarks(planA1)
    assert marksA1 == ["start", None, "stop", "start", None, "stop"] and ratiosA1 == [(3, 2)] * 6

    # Case B: [12..24] (4,4,4) + [24..48] (4,4,4,4,4,4) and (8,8,8) in 4/4 -> beat-aligned split
    chunksB1 = [(4, "16th", 0, True, "16th")] * 3 + [(8, "eighth", 0, True, "eighth")] * 3
    planB1 = _makePlanFromChunks(12, chunksB1)
    marksB1, normsB1, ratiosB1 = _computeTupletMarks(planB1, timeSigNum=4, timeSigDen=4)
    assert marksB1 == ["start", None, "stop", "start", None, "stop"], f"[12..24]+[24..48] failed: {marksB1}"
    assert normsB1 == ["16th", "16th", "16th", "eighth", "eighth", "eighth"] and ratiosB1 == [(3, 2)] * 6

    chunksB2 = [(4, "16th", 0, True, "16th")] * 3 + [(4, "16th", 0, True, "16th")] * 6
    planB2 = _makePlanFromChunks(12, chunksB2)
    marksB2, _, ratiosB2 = _computeTupletMarks(planB2, timeSigNum=4, timeSigDen=4)
    assert marksB2[:3] == ["start", None, "stop"] and ratiosB2[:3] == [(3, 2)] * 3
    assert marksB2[3:] == ["start", None, None, None, None, "stop"] and ratiosB2[3:] == [(6, 4)] * 6

    # Case C: Off-beat pos=36 with [8,8,8] in explicit 4/4 must NOT match a cross-beat 24-div triplet
    plan44Off36 = _makePlanFromChunks(36, [(8, "eighth", 0, True, "eighth")] * 3)
    marks44Off, _, _ = _computeTupletMarks(plan44Off36, timeSigNum=4, timeSigDen=4)
    assert marks44Off == [None, None, None], f"Off-beat pos=36 matched 24-div triplet in 4/4: {marks44Off}"

    # Case D: 6/8 Beat 2 pos=36 with [8,8,8] MUST still match cleanly as 3:2 eighth-triplet
    plan68B2 = _makePlanFromChunks(36, [(8, "eighth", 0, True, "eighth")] * 3)
    marks68B2, norms68B2, ratios68B2 = _computeTupletMarks(plan68B2, timeSigNum=6, timeSigDen=8)
    assert marks68B2 == ["start", None, "stop"] and norms68B2 == ["eighth"] * 3 and ratios68B2 == [(3, 2)] * 3


def test_cp2b_gould_three_level_simple_meter_rest_partition_and_compound_preservation() -> None:
    """[CP2B R-07a] Simple-meter rests follow Elaine Gould 3-level partitioning; compound & whole/half rests stay intact."""
    # Off-beat dotted-quarter rests crossing beat boundary in 4/4 -> beat-split (zero dotted rests!)
    assert [c[0] for c in _decomposeWithMidpoint(60, 36, 96, 4, 4, isRest=True)] == [12, 24]
    assert [c[0] for c in _decomposeWithMidpoint(12, 36, 96, 4, 4, isRest=True)] == [12, 24]
    assert [c[0] for c in _decomposeWithMidpoint(54, 36, 96, 4, 4, isRest=True)] == [6, 12, 12, 6]
    # Intra-beat dotted-eighth rests crossing half-beat boundary in 4/4 -> half-beat split
    assert [c[0] for c in _decomposeWithMidpoint(54, 18, 96, 4, 4, isRest=True)] == [6, 12]
    assert [c[0] for c in _decomposeWithMidpoint(6, 18, 96, 4, 4, isRest=True)] == [6, 12]
    assert [c[0] for c in _decomposeWithMidpoint(78, 18, 96, 4, 4, isRest=True)] == [6, 12]
    assert [c[0] for c in _decomposeWithMidpoint(30, 18, 96, 4, 4, isRest=True)] == [6, 12]
    assert [c[0] for c in _decomposeWithMidpoint(0, 18, 96, 4, 4, isRest=True)] == [12, 6]
    # Sub-half-beat dotted-16th rest in 4/4 -> split at 6-div 16th boundary
    assert [c[0] for c in _decomposeWithMidpoint(3, 9, 96, 4, 4, isRest=True)] == [3, 6]
    assert [c[0] for c in _decomposeWithMidpoint(0, 9, 96, 4, 4, isRest=True)] == [6, 3]
    # Legal macro rests preserved: whole-bar, half-bar [0..48]/[48..96], and 4/4 [24..96] -> [24, 48]
    assert [c[0] for c in _decomposeWithMidpoint(0, 96, 96, 4, 4, isRest=True)] == [96]
    assert [c[0] for c in _decomposeWithMidpoint(0, 48, 96, 4, 4, isRest=True)] == [48]
    assert [c[0] for c in _decomposeWithMidpoint(48, 48, 96, 4, 4, isRest=True)] == [48]
    assert [c[0] for c in _decomposeWithMidpoint(24, 72, 96, 4, 4, isRest=True)] == [24, 48]
    assert [c[0] for c in _decomposeWithMidpoint(0, 72, 96, 4, 4, isRest=True)] == [48, 24]
    # Compound meters (6/8, 12/8) preserve dotted-quarter rests!
    assert [c[0] for c in _decomposeWithMidpoint(0, 48, 72, 6, 8, isRest=True)] == [36, 12]
    assert [c[0] for c in _decomposeWithMidpoint(36, 72, 144, 12, 8, isRest=True)] == [36, 36]
    # Simple-meter notes (isRest=False) are NOT over-split (dotted-quarter note [0..36] stays [36]!)
    assert [c[0] for c in _decomposeWithMidpoint(0, 36, 96, 4, 4, isRest=False)] == [36]
    assert [c[0] for c in _decomposeWithMidpoint(0, 18, 96, 4, 4, isRest=False)] == [18]
    # Exhaustive simple-meter Gould invariant: ZERO dotted rests anywhere in 4/4 (0..96) for binary rests!
    for s in range(0, 96, 3):
        for d in range(3, 97 - s, 3):
            chunks = _decomposeWithMidpoint(s, d, 96, 4, 4, isRest=True)
            assert sum(c[0] for c in chunks) == d
            assert all(c[2] == 0 for c in chunks), f"Dotted rest emitted in 4/4 at ({s}, +{d}): {chunks}"


def test_meter_6_4_midpoint_rules_and_conservation() -> None:
    """6/4 (144 divs) splits midpoint at Beat 4 (div 72), preserves dotted-half notes and half rests, zero leak."""
    # Note crossing Beat 4 [24..96] splits at 72 into [48, 24]
    assert [c[0] for c in _decomposeWithMidpoint(24, 72, 144, 6, 4, isRest=False)] == [48, 24]
    # Legal dotted-half notes [0..72] and [72..144] stay unsplit
    assert [c[0] for c in _decomposeWithMidpoint(0, 72, 144, 6, 4, isRest=False)] == [72]
    assert [c[0] for c in _decomposeWithMidpoint(72, 72, 144, 6, 4, isRest=False)] == [72]
    # Legal half rests [0..48] and [72..120] stay unsplit; rest crossing Beat 4 splits at 72
    assert [c[0] for c in _decomposeWithMidpoint(0, 48, 144, 6, 4, isRest=True)] == [48]
    assert [c[0] for c in _decomposeWithMidpoint(72, 48, 144, 6, 4, isRest=True)] == [48]
    assert [c[0] for c in _decomposeWithMidpoint(24, 72, 144, 6, 4, isRest=True)] == [24, 24, 24]
    # Conservation across all 3-div steps in 6/4
    for s in range(0, 144, 6):
        for d in range(6, 145 - s, 6):
            for isRest in (False, True):
                chunks = _decomposeWithMidpoint(s, d, 144, 6, 4, isRest=isRest)
                assert sum(c[0] for c in chunks) == d


