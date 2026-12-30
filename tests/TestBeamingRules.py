from __future__ import annotations

import pytest

from engine.conductor.BeamingRules import (
    _BEAM_LEVELS,
    BeamableToken,
    computeMeasureBeams,
    meterBeatGroupsDivs,
)


def test_fx126_1_meter_groups_odd_eighths_sixteenths_halves_and_invalid_guards() -> None:
    """
    Audit #57 [F-01, F-02, H-04]:
      (a) meterBeatGroupsDivs returns musically valid beat groups for 2/8..12/8, 3/16..12/16, 2/2, 3/2
          so eighth/16th notes actually beam (NOT 0% beamed!).
      (b) timeSigNum<=0, timeSigDen<=0, or divisions<=0 raises ValueError (no ZeroDivisionError or infinite loop).
    """
    assert meterBeatGroupsDivs(2, 8, 24) == [(0, 24)]
    assert meterBeatGroupsDivs(3, 8, 24) == [(0, 36)]
    assert meterBeatGroupsDivs(4, 8, 24) == [(0, 24), (24, 48)]
    assert meterBeatGroupsDivs(5, 8, 24) == [(0, 36), (36, 60)]  # 3+2
    assert meterBeatGroupsDivs(7, 8, 24) == [(0, 24), (24, 48), (48, 84)]  # 2+2+3
    assert meterBeatGroupsDivs(6, 8, 24) == [(0, 36), (36, 72)]
    assert meterBeatGroupsDivs(9, 8, 24) == [(0, 36), (36, 72), (72, 108)]
    assert meterBeatGroupsDivs(12, 8, 24) == [(0, 36), (36, 72), (72, 108), (108, 144)]

    assert meterBeatGroupsDivs(3, 16, 24) == [(0, 18)]
    assert meterBeatGroupsDivs(6, 16, 24) == [(0, 18), (18, 36)]
    assert meterBeatGroupsDivs(9, 16, 24) == [(0, 18), (18, 36), (36, 54)]
    assert meterBeatGroupsDivs(12, 16, 24) == [(0, 18), (18, 36), (36, 54), (54, 72)]

    assert meterBeatGroupsDivs(2, 2, 24) == [(0, 48), (48, 96)]
    assert meterBeatGroupsDivs(3, 2, 24) == [(0, 48), (48, 96), (96, 144)]

    # 3/8 eighth notes MUST beam as one 3-note group (NOT [[], [], []])
    toks38 = [BeamableToken(i * 12, 12, "eighth") for i in range(3)]
    assert computeMeasureBeams(toks38, 3, 8, 24) == [
        [(1, "begin")], [(1, "continue")], [(1, "end")],
    ]

    # 5/8 eighth notes MUST beam as 3 + 2
    toks58 = [BeamableToken(i * 12, 12, "eighth") for i in range(5)]
    assert computeMeasureBeams(toks58, 5, 8, 24) == [
        [(1, "begin")], [(1, "continue")], [(1, "end")],
        [(1, "begin")], [(1, "end")],
    ]

    # 6/16 16th notes MUST beam as 3 + 3
    toks616 = [BeamableToken(i * 6, 6, "16th") for i in range(6)]
    beams616 = computeMeasureBeams(toks616, 6, 16, 24)
    assert beams616[0] == [(1, "begin"), (2, "begin")]
    assert beams616[2] == [(1, "end"), (2, "end")]
    assert beams616[3] == [(1, "begin"), (2, "begin")]
    assert beams616[5] == [(1, "end"), (2, "end")]

    # Invalid arguments must fail loud with ValueError (NEVER ZeroDivisionError or hang!)
    for badArgs in ((4, 0, 24), (0, 4, 24), (-4, 4, 24), (4, -4, 24), (4, 4, 0), (-4, 4, -24)):
        with pytest.raises(ValueError):
            meterBeatGroupsDivs(*badArgs)

    # Small divisions=1 on 3/16 must terminate cleanly (no infinite loop!)
    assert meterBeatGroupsDivs(3, 16, 1) == [(0, 1)]


def test_fx126_2_hook_direction_secondary_beam_breaks_and_64th_128th() -> None:
    """
    Audit #57 [F-03, H-02, H-03]:
      (a) Off-beat 32nd/16th hooks point forward at sub-beat starts and backward at sub-beat ends.
      (b) Secondary beam breaks split long 32nd (4/4) & 16th (6/8, 2/2) runs at sub-beat boundaries.
      (c) _BEAM_LEVELS supports '64th': 4 and '128th': 5.
    """
    assert _BEAM_LEVELS.get("64th") == 4
    assert _BEAM_LEVELS.get("128th") == 5

    # (a1) [eighth(0..12), 32nd(12..15), 16th(15..21), 32nd(21..24)]
    pat1 = [
        BeamableToken(0, 12, "eighth"),
        BeamableToken(12, 3, "32nd"),
        BeamableToken(15, 6, "16th"),
        BeamableToken(21, 3, "32nd"),
    ]
    b1 = computeMeasureBeams(pat1, 4, 4, 24)
    assert (3, "forward hook") in b1[1], f"Off-beat 32nd at div 12 got wrong hook: {b1[1]}"
    assert (3, "backward hook") in b1[3], f"Final 32nd at div 21 got wrong hook: {b1[3]}"

    # (a2) Scotch snap off-beat: [eighth(0..12), 32nd(12..15), dotted-16th(15..24)]
    pat2 = [
        BeamableToken(0, 12, "eighth"),
        BeamableToken(12, 3, "32nd"),
        BeamableToken(15, 9, "16th"),
    ]
    b2 = computeMeasureBeams(pat2, 4, 4, 24)
    assert (3, "forward hook") in b2[1], f"Scotch-snap 32nd at div 12 got wrong hook: {b2[1]}"

    # (a3) [dotted-16th(0..9), 32nd(9..12), eighth(12..24)] -> 32nd at div 9..12 pairs backward!
    pat3 = [
        BeamableToken(0, 9, "16th"),
        BeamableToken(9, 3, "32nd"),
        BeamableToken(12, 12, "eighth"),
    ]
    b3 = computeMeasureBeams(pat3, 4, 4, 24)
    assert (3, "backward hook") in b3[1], f"32nd at div 9..12 got wrong hook: {b3[1]}"

    # (b1) 4/4: 8x 32nd notes [0..24] -> Level 1 continuous, Level 2 & 3 break at div 12!
    toks32 = [BeamableToken(i * 3, 3, "32nd") for i in range(8)]
    b32 = computeMeasureBeams(toks32, 4, 4, 24)
    assert b32[3] == [(1, "continue"), (2, "end"), (3, "end")], f"Missing 32nd secondary break at pos 3: {b32[3]}"
    assert b32[4] == [(1, "continue"), (2, "begin"), (3, "begin")], f"Missing 32nd secondary break at pos 4: {b32[4]}"

    # (b2) 6/8: 6x 16th notes [0..36] -> Level 1 continuous, Level 2 breaks at div 12 & 24!
    toks68_16 = [BeamableToken(i * 6, 6, "16th") for i in range(6)]
    b68_16 = computeMeasureBeams(toks68_16, 6, 8, 24)
    assert b68_16[1] == [(1, "continue"), (2, "end")]
    assert b68_16[2] == [(1, "continue"), (2, "begin")]

    # (b3) 2/2: 8x 16th notes [0..48] -> Level 1 continuous, Level 2 breaks at div 24!
    toks22_16 = [BeamableToken(i * 6, 6, "16th") for i in range(8)]
    b22_16 = computeMeasureBeams(toks22_16, 2, 2, 24)
    assert b22_16[3] == [(1, "continue"), (2, "end")]
    assert b22_16[4] == [(1, "continue"), (2, "begin")]

    # (c) 64th & 128th beam emission (divisions=32 -> 64th=2, 128th=1)
    toks64 = [BeamableToken(0, 2, "64th"), BeamableToken(2, 2, "64th")]
    b64 = computeMeasureBeams(toks64, 4, 4, 32)
    assert [lvl for lvl, _ in b64[0]] == [1, 2, 3, 4]
    toks128 = [BeamableToken(0, 1, "128th"), BeamableToken(1, 1, "128th")]
    b128 = computeMeasureBeams(toks128, 4, 4, 32)
    assert [lvl for lvl, _ in b128[0]] == [1, 2, 3, 4, 5]


def test_fx126_3_token_validation_gap_break_tuplet_break_and_unsorted_input() -> None:
    """
    Audit #57 [F-04, H-01, M-03]:
      (a) BeamableToken rejects durationDiv <= 0 and startDiv < 0 with ValueError.
      (b) Non-contiguous silent gap between tokens breaks the beam.
      (c) Unsorted input tokens are sorted chronologically with beams mapped back to original indices.
      (d) Tuplet/non-tuplet transitions break the beam instead of merging orphan triplets with binary notes.
    """
    # (a) Token validation
    with pytest.raises(ValueError):
        BeamableToken(0, 0, "16th")
    with pytest.raises(ValueError):
        BeamableToken(0, -6, "16th")
    with pytest.raises(ValueError):
        BeamableToken(-3, 6, "16th")

    # (b) Silent gap [0..6] then [12..18] -> MUST NOT beam across missing [6..12]!
    gapToks = [BeamableToken(0, 6, "16th"), BeamableToken(12, 6, "16th")]
    assert computeMeasureBeams(gapToks, 4, 4, 24) == [[], []], "Beamed across silent gap!"

    # (c) Unsorted tokens -> sorted chronologically, mapped back to caller indices
    unsortedToks = [BeamableToken(12, 12, "eighth"), BeamableToken(0, 12, "eighth")]
    assert computeMeasureBeams(unsortedToks, 4, 4, 24) == [[(1, "end")], [(1, "begin")]]

    # (d) Tuplet vs binary transition inside [0..24] breaks beam cleanly
    mixedTuplet = [
        BeamableToken(0, 4, "16th", tupletGroup="trip1"),
        BeamableToken(4, 4, "16th", tupletGroup="trip1"),
        BeamableToken(8, 4, "16th", tupletGroup="trip1"),
        BeamableToken(12, 6, "16th", tupletGroup=None),
        BeamableToken(18, 6, "16th", tupletGroup=None),
    ]
    bMix = computeMeasureBeams(mixedTuplet, 4, 4, 24)
    assert bMix[2] == [(1, "end"), (2, "end")], f"Tuplet beamed into binary note: {bMix}"
    assert bMix[3] == [(1, "begin"), (2, "begin")], f"Binary note failed to start fresh beam: {bMix}"
