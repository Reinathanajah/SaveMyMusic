from __future__ import annotations

import pytest

from engine.conductor.GridViterbiDP import (
    _beatGridEmissionCost,
    _bucketRawBeatOnsets,
    _computeBeatDurationsAndMedian,
    _computePopulisGridBonus,
    _detectClearTripletBeats,
    _gateSextupletPenalty,
    _isGenuine32ndBeat,
    _runViterbiGridDp,
    _shouldSplitAttackGroup,
    _snapBeatPosToGrid,
    _snapDivToOwnBeatGrid,
    _viterbiTransitionCost,
    selectOptimalBeatGridsDp,
)
from engine.Config import ConductorConfig
from engine.Schema import NoteEvent


def test_fx111_1_local_tempo_32nd_and_exact_0125_scale() -> None:
    """
    Audit #29 [F-01]:
      (a) Multi-tempo piece (Presto 0.40s/beat + Adagio 0.90s/beat): global medianSpb is 0.40s,
          yet 1/32nd scale in the Adagio section MUST be recognized via local beatDurs[bi].
      (b) Exact metronomic 1/32nd scale (cnt=8, mdt=0.125 beat) inside sextuplet context
          MUST be accepted (not mathematically rejected by mdt <= 0.115 or nbr7).
      (c) Isolated 1-beat rubato stretch (1.36x local neighbors) inside sextuplet context
          STILL rejects 1/32nd (preserving FIX-09).
    """
    # (a) 20 Presto beats (0.40s) + 4 Adagio beats (0.90s)
    bts = [0.0]
    for _ in range(20):
        bts.append(bts[-1] + 0.40)
    for _ in range(4):
        bts.append(bts[-1] + 0.90)
    beatDurs = [bts[i + 1] - bts[i] for i in range(24)]
    globalMedian = 0.40
    nAttacks = [4] * 20 + [4, 8, 8, 4]

    assert _isGenuine32ndBeat(
        bIdx=21, cnt=8, mdt=0.125, nAttacks=nAttacks,
        beatDurs=beatDurs, medianSpb=globalMedian, inSextupletCtx=False,
    ) is True

    notes: list[NoteEvent] = []
    for bi in range(24):
        t0, t1 = bts[bi], bts[bi + 1]
        kCount = 8 if bi in (21, 22) else 4
        for k in range(kCount):
            on = t0 + (t1 - t0) * (k / float(kCount))
            notes.append(
                NoteEvent(
                    instrumentId="piano_rh",
                    midiPitch=60 + (k % 8),
                    onsetSec=on,
                    offsetSec=on + (t1 - t0) * (0.9 / float(kCount)),
                    velocity=80,
                )
            )
    grids = selectOptimalBeatGridsDp(notes, tempoBpm=150.0, totalBeats=24, beatTimesSec=bts)
    assert grids[21] == "1/32" and grids[22] == "1/32"

    # (b) Exact 1/32nd (dt=0.125) on Beat 1 surrounded by steady 1/24 sextuplets (inSextupletCtx=True)
    steadyDurs = [0.50, 0.50, 0.50, 0.50]
    assert _isGenuine32ndBeat(
        bIdx=1, cnt=8, mdt=0.125, nAttacks=[6, 8, 6, 6],
        beatDurs=steadyDurs, medianSpb=0.50, inSextupletCtx=True,
    ) is True

    btsSext = [0.0, 0.5, 1.0, 1.5, 2.0]
    notesSext: list[NoteEvent] = []
    for bi, nAtt in [(0, 6), (1, 8), (2, 6), (3, 6)]:
        t0, t1 = btsSext[bi], btsSext[bi + 1]
        for k in range(nAtt):
            on = t0 + (t1 - t0) * (k / float(nAtt))
            notesSext.append(
                NoteEvent(
                    instrumentId="piano_rh",
                    midiPitch=72 + k,
                    onsetSec=on,
                    offsetSec=on + (t1 - t0) * (0.9 / float(nAtt)),
                    velocity=80,
                )
            )
    gridsSext = selectOptimalBeatGridsDp(
        notesSext, tempoBpm=120.0, totalBeats=4, beatTimesSec=btsSext, populisPreferredGrids={1: "1/24"}
    )
    assert gridsSext[1] == "1/32"

    # (c) Isolated 1.36x rubato-stretched beat inside sextuplet context still rejects 1/32nd
    stretchedDurs = [0.50, 0.68, 0.50, 0.50]
    assert _isGenuine32ndBeat(
        bIdx=1, cnt=8, mdt=0.125, nAttacks=[6, 8, 6, 6],
        beatDurs=stretchedDurs, medianSpb=0.50, inSextupletCtx=True,
    ) is False


def test_fx111_2_wraparound_grid_label_anacrusis_tail_and_per_voice_bucketing() -> None:
    """
    Audit #29 [F-02, F-03]:
      (a) Wraparound snap from Beat 0 ('1/16') to absDiv=24 (Beat 1, '1/24') MUST return '1/24'.
          Same for _snapDivToOwnBeatGrid(22, ['1/16', '1/24']).
      (b) Anacrusis beatPos < 0 preserves distinct negative divisions (no collapse to 0),
          un-clamped tail preserves distinct divisions, and _bucketRawBeatOnsets does NOT
          collapse out-of-range anacrusis/tail notes onto Beat 0 / last beat.
      (c) Two-voice polyphonic binary 16th texture (Voice 1 + Voice 2 = 6 raw attacks/beat)
          MUST stay '1/16' (no false '1/24' or '1/32' from cross-voice merging!).
    """
    # (a) Wraparound grid label alignment
    absDiv, gName = _snapBeatPosToGrid(0.94, ["1/16", "1/24"])
    assert absDiv == 24
    assert gName == "1/24"

    absDiv2, gName2 = _snapDivToOwnBeatGrid(22, ["1/16", "1/24"])
    assert absDiv2 == 24
    assert gName2 == "1/24"

    # Empty beatGrids fails loud
    with pytest.raises(ValueError, match="beatGrids"):
        _snapBeatPosToGrid(0.5, [])
    with pytest.raises(ValueError, match="beatGrids"):
        _snapDivToOwnBeatGrid(12, [])

    # (b) Anacrusis preservation & out-of-range tail non-collapse
    dAna1, _ = _snapBeatPosToGrid(-1.0, ["1/16"] * 4)
    dAna2, _ = _snapBeatPosToGrid(-0.5, ["1/16"] * 4)
    assert dAna1 == -24 and dAna2 == -12 and dAna1 < dAna2 < 0

    dTail1, _ = _snapBeatPosToGrid(4.5, ["1/16"] * 4, clampEof=False)
    dTail2, _ = _snapBeatPosToGrid(5.0, ["1/16"] * 4, clampEof=False)
    assert dTail1 == 108 and dTail2 == 120

    # Out-of-range tail & anacrusis notes must NOT pollute Beat 0 or Beat 3 in _bucketRawBeatOnsets
    bts4 = [1.0, 1.5, 2.0, 2.5, 3.0]
    oobNotes = [
        # 5 anacrusis notes before bts4[0]
        *[
            NoteEvent(instrumentId="piano_rh", midiPitch=60 + k, onsetSec=0.10 + k * 0.14, offsetSec=0.20 + k * 0.14)
            for k in range(5)
        ],
        # Clean 1/16 on beats 0..3
        *[
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=64 + k,
                onsetSec=1.0 + bi * 0.5 + k * 0.125,
                offsetSec=1.0 + bi * 0.5 + k * 0.125 + 0.10,
            )
            for bi in range(4)
            for k in range(4)
        ],
        # 6 tail notes after bts4[-1]
        *[
            NoteEvent(instrumentId="piano_rh", midiPitch=70 + k, onsetSec=3.20 + k * 0.15, offsetSec=3.30 + k * 0.15)
            for k in range(6)
        ],
    ]
    buckets = _bucketRawBeatOnsets(oobNotes, tempoBpm=120.0, nBeats=4, bts=bts4)
    # Every beat bucket should have only its 4 in-range notes (no anacrusis/tail pollution)
    for bi in range(4):
        totalInBeat = sum(len(vItems) for vItems in buckets[bi].values()) if isinstance(buckets[bi], dict) else len(buckets[bi])
        assert totalInBeat == 4
    gridsOob = selectOptimalBeatGridsDp(oobNotes, tempoBpm=120.0, totalBeats=4, beatTimesSec=bts4)
    assert gridsOob == ["1/16", "1/16", "1/16", "1/16"]

    # (c) Two-voice polyphony: Voice 1 (2 rubato eighths at +0.045 beat) + Voice 2 (4 sixteenths) = 6 raw notes/beat
    polyNotes: list[NoteEvent] = []
    for bi in range(4):
        for k in range(4):
            on2 = (bi + k * 0.25) * 0.5
            polyNotes.append(
                NoteEvent(instrumentId="piano_rh", voice=2, midiPitch=60 + k, onsetSec=on2, offsetSec=on2 + 0.11)
            )
        for k in range(2):
            on1 = (bi + k * 0.5 + 0.045) * 0.5
            polyNotes.append(
                NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=61 + k, onsetSec=on1, offsetSec=on1 + 0.22)
            )
    polyGrids = selectOptimalBeatGridsDp(
        polyNotes, tempoBpm=120.0, totalBeats=4, beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0]
    )
    assert polyGrids == ["1/16", "1/16", "1/16", "1/16"]


def test_fx111_3_grace_note_anti_sextuplet_theft_and_beat_unit_attack_split() -> None:
    """
    Audit #29 [F-04, F-06]:
      (a) 1 short grace note on a 4-sixteenth beat ([0.00, 0.08/0.09, 0.25, 0.50, 0.75])
          MUST NOT hijack the beat from '1/16' into '1/24' sextuplet.
      (b) _shouldSplitAttackGroup uses beat-unit duration consistently (tempo-invariant across
          Adagio 45 BPM vs Presto 180 BPM).
      (c) bothNbrDense branch in _gateSextupletPenalty is reachable (not dead code).
    """
    # (a) Grace note at +0.09 beat on Beat 1 inside a 4-beat 1/16 phrase
    for graceOffset in (0.075, 0.09):
        notes: list[NoteEvent] = []
        for bi in range(4):
            fracs = [0.0, graceOffset, 0.25, 0.50, 0.75] if bi == 1 else [0.0, 0.25, 0.50, 0.75]
            for j, f in enumerate(fracs):
                on = (bi + f) * 0.5
                dur = 0.035 if (bi == 1 and j == 0) else 0.11
                notes.append(
                    NoteEvent(
                        instrumentId="piano_rh",
                        midiPitch=72 + (j % 4),
                        onsetSec=on,
                        offsetSec=on + dur,
                        velocity=78,
                    )
                )
        grids = selectOptimalBeatGridsDp(
            notes, tempoBpm=120.0, totalBeats=4, beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0], cfg=ConductorConfig()
        )
        assert grids == ["1/16", "1/16", "1/16", "1/16"], f"Grace offset {graceOffset} hijacked grids: {grids}"

    # (b) Beat-unit duration consistency: 1/32nd note (0.125 beats) splits at df=0.05, minDp=3;
    #     normal 1/16th note (0.25 beats) does NOT split at df=0.05, minDp=3 regardless of tempo!
    assert _shouldSplitAttackGroup([(0.0, 60, 0.125)], (0.05, 63, 0.125), tolBeats=0.065, stepwiseTolBeats=0.034) is True
    assert _shouldSplitAttackGroup([(0.0, 60, 0.25)], (0.05, 63, 0.25), tolBeats=0.065, stepwiseTolBeats=0.034) is False

    # End-to-end tempo invariance in _bucketRawBeatOnsets: same 0.125-beat notes at 45 BPM (0.167s) store ~0.125 beats
    spbAdagio = 60.0 / 45.0
    adagioNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.125 * spbAdagio),
        NoteEvent(instrumentId="piano_rh", midiPitch=63, onsetSec=0.05 * spbAdagio, offsetSec=0.175 * spbAdagio),
    ]
    bAdagio = _bucketRawBeatOnsets(adagioNotes, tempoBpm=45.0, nBeats=2, bts=[0.0, spbAdagio, 2.0 * spbAdagio])
    v0Items = bAdagio[0][1] if isinstance(bAdagio[0], dict) else bAdagio[0]
    assert v0Items[0][2] == pytest.approx(0.125, abs=0.01)

    # (c) CP4D-7A 4v6 isolation blocks cnt=3 without nbrDense, while bothNbrDense unlocks grace-16th override at cnt=5
    earlyIso, penIso = _gateSextupletPenalty(cnt=3, isGenuine32nd=False, nbrDense=False, bothNbrDense=True, basePen=0.055)
    assert earlyIso == pytest.approx(2.5) and penIso == pytest.approx(0.055)
    earlyGraceBoth, penGraceBoth = _gateSextupletPenalty(
        cnt=5, isGenuine32nd=False, nbrDense=True, bothNbrDense=True, basePen=0.055, isGrace16th=True
    )
    earlyGraceNoBoth, penGraceNoBoth = _gateSextupletPenalty(
        cnt=5, isGenuine32nd=False, nbrDense=True, bothNbrDense=False, basePen=0.055, isGrace16th=True
    )
    assert earlyGraceBoth is None and penGraceBoth == pytest.approx(0.004)
    assert earlyGraceNoBoth is None and penGraceNoBoth == pytest.approx(0.055)


def test_fx112_1_fractional_meter_populis_mnum_and_no_flat_zero_floor() -> None:
    """
    Audit #29 [F-05, H-02]:
      (a) Fractional /8 meters (3/8=1.5, 5/8=2.5, 7/8=3.5, 9/8=4.5) resolve mNum accurately
          using attack positions rather than integer-truncating bIdx // beatsPerMeasure;
          anacrusis downbeatBeatIndices=[1, 5] maps Beat 0 to pickup measure 0 (not Bar 1).
      (b) Removing flat-zero max(0.0, ...) floor preserves timing discrimination when
          populisPreferredGrids applies -0.022 bonus on '1/16'.
    """
    # (a) Fractional meters: straddling beat whose attacks fall in Bar 2 MUST match Bar 2's preferred grid!
    for bpm, straddleBeat in [(1.5, 1), (2.5, 2), (3.5, 3), (4.5, 4)]:
        bonusBar2 = _computePopulisGridBonus(
            bIdx=straddleBeat,
            gName="1/16",
            cnt=2,
            isGenuine32nd=False,
            isTriplet=False,
            populisPreferredGrids={2: "1/16"},
            beatsPerMeasure=bpm,
            attacks=[0.60, 0.85],
        )
        assert bonusBar2 == pytest.approx(-0.022), f"bpm={bpm} straddleBeat={straddleBeat} missed Bar 2 bonus"

    # Anacrusis beat 0 with downbeatBeatIndices=[1, 5] must NOT receive Bar 1's bonus
    bonusPickup = _computePopulisGridBonus(
        bIdx=0,
        gName="1/16",
        cnt=2,
        isGenuine32nd=False,
        isTriplet=False,
        populisPreferredGrids={1: "1/16"},
        beatsPerMeasure=4.0,
        attacks=[0.0, 0.5],
        downbeatBeatIndices=[1, 5],
    )
    assert bonusPickup == pytest.approx(0.0)

    # (b) No flat-zero floor: tighter timing error (0.002) MUST beat sloppier timing error (0.020) under -0.022 bonus!
    cTight = _beatGridEmissionCost(
        bIdx=0,
        gName="1/16",
        beatAttacks=[[0.002, 0.252, 0.502, 0.752]],
        nAttacks=[4],
        medDts=[0.25],
        isClearTriplet=[False],
        populisPreferredGrids={1: "1/16"},
        beatsPerMeasure=4.0,
        beatDurs=[0.5],
        medianSpb=0.5,
    )
    cLoose = _beatGridEmissionCost(
        bIdx=0,
        gName="1/16",
        beatAttacks=[[0.020, 0.270, 0.520, 0.770]],
        nAttacks=[4],
        medDts=[0.25],
        isClearTriplet=[False],
        populisPreferredGrids={1: "1/16"},
        beatsPerMeasure=4.0,
        beatDurs=[0.5],
        medianSpb=0.5,
    )
    assert cTight < cLoose and (cLoose - cTight) == pytest.approx(0.018, abs=1e-4)


def test_fx112_2_tail_consistency_triplet_bias_and_nan_guards() -> None:
    """
    Audit #29 [H-01, H-04, H-05]:
      (a) _snapDivToOwnBeatGrid tail clamping matches _snapBeatPosToGrid (clampEof=True -> 192; False -> 252).
      (b) Swung 2-note 16ths [0.0, 0.31] do NOT falsely flag isClearTriplet; transition discount
          applies ONLY to 1/16 <-> 1/12 (not 1/24 -> 1/12).
      (c) NaN / Inf / non-monotonic beatDurs or switchPen fail loud with ValueError.
    """
    # (a) Tail consistency between _snapDivToOwnBeatGrid and _snapBeatPosToGrid
    grids8 = ["1/16"] * 8
    dBeat, _ = _snapBeatPosToGrid(9.75, grids8)
    dDiv, _ = _snapDivToOwnBeatGrid(250, grids8)
    assert dBeat == 192 and dDiv == 192

    dDivOpen, _ = _snapDivToOwnBeatGrid(250, grids8, clampEof=False)
    assert dDivOpen == 252

    # (b) Triplet false-positive reduction & 1/16 <-> 1/12 scoped discount
    flags = _detectClearTripletBeats([[0.0, 0.31], [0.0, 1.0 / 3.0, 2.0 / 3.0], [0.0, 2.0 / 3.0]])
    assert flags == [False, True, True]

    # _GRIDS = ("1/16", "1/12", "1/24", "1/32") -> ps=2 is "1/24", s=1 is "1/12"
    cost24To12 = _viterbiTransitionCost(ps=2, s=1, g="1/12", b=1, isClearTriplet=[False, True], switchPen=0.025)
    cost16To12 = _viterbiTransitionCost(ps=0, s=1, g="1/12", b=1, isClearTriplet=[False, True], switchPen=0.025)
    assert cost24To12 == pytest.approx(0.025)
    assert cost16To12 == pytest.approx(0.006)

    # (c) Fail-loud NaN / Inf / non-monotonic guards
    with pytest.raises(ValueError, match="Non-finite|finite"):
        _runViterbiGridDp(
            nBeats=2,
            beatAttacks=[[0.0, 0.5], [0.0, 0.5]],
            nAttacks=[2, 2],
            medDts=[0.5, 0.5],
            isClearTriplet=[False, False],
            switchPen=float("nan"),
            populisPreferredGrids=None,
            beatsPerMeasure=4.0,
            beatDurs=[0.5, 0.5],
            medianSpb=0.5,
        )
    with pytest.raises(ValueError, match="Non-finite|finite|positive"):
        _runViterbiGridDp(
            nBeats=2,
            beatAttacks=[[0.0, 0.5], [0.0, 0.5]],
            nAttacks=[2, 2],
            medDts=[0.5, 0.5],
            isClearTriplet=[False, False],
            switchPen=0.025,
            populisPreferredGrids=None,
            beatsPerMeasure=4.0,
            beatDurs=[0.5, float("nan")],
            medianSpb=0.5,
        )
    with pytest.raises(ValueError, match="monotonic|Non-finite"):
        _computeBeatDurationsAndMedian(nBeats=3, tempoBpm=120.0, beatTimesSec=[0.0, 1.0, 0.5])


def test_fx112_3_divisions_per_quarter_support() -> None:
    """Audit #29 [M-04]: divisionsPerQuarter parameter is honored consistently and validated > 0."""
    assert _snapBeatPosToGrid(0.25, ["1/16"], divisionsPerQuarter=48) == (12, "1/16")
    assert _snapDivToOwnBeatGrid(13, ["1/16"], divisionsPerQuarter=48) == (12, "1/16")
    assert _snapDivToOwnBeatGrid(110, ["1/16", "1/16"], divisionsPerQuarter=48) == (96, "1/16")

    with pytest.raises(ValueError, match="divisionsPerQuarter"):
        _snapBeatPosToGrid(0.25, ["1/16"], divisionsPerQuarter=0)
    with pytest.raises(ValueError, match="divisionsPerQuarter"):
        _snapDivToOwnBeatGrid(12, ["1/16"], divisionsPerQuarter=0)

    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + k, onsetSec=k * 0.125, offsetSec=k * 0.125 + 0.10)
        for k in range(4)
    ]
    grids = selectOptimalBeatGridsDp(
        notes, tempoBpm=120.0, totalBeats=2, beatTimesSec=[0.0, 0.5, 1.0],
        divisionsPerQuarter=48, downbeatBeatIndices=[0],
    )
    assert grids == ["1/16", "1/16"]
    with pytest.raises(ValueError, match="divisionsPerQuarter"):
        selectOptimalBeatGridsDp(notes, tempoBpm=120.0, totalBeats=2, divisionsPerQuarter=0)


def test_rf2b3_27_binary_16th_with_single_7note_32nd_beat_not_hijacked_to_sextuplet() -> None:
    """[RF2B3-27] Binary 1/16 passage [4,4,7(dt=0.125),4,4] yields 1/32 on Beat 2; [6,6,7,6,6] stays 1/24."""
    bts = [0.5 * i for i in range(6)]
    binNotes: list[NoteEvent] = []
    for bi, nAtt in enumerate([4, 4, 7, 4, 4]):
        step = 0.125 if nAtt == 7 else 0.25
        for k in range(nAtt):
            on = bts[bi] + 0.5 * (k * step)
            binNotes.append(
                NoteEvent(instrumentId="piano_rh", midiPitch=60 + k, onsetSec=on, offsetSec=on + 0.05)
            )
    binGrids = selectOptimalBeatGridsDp(binNotes, tempoBpm=120.0, totalBeats=5, beatTimesSec=bts)
    assert binGrids == ["1/16", "1/16", "1/32", "1/16", "1/16"]

    sextNotes: list[NoteEvent] = []
    for bi, nAtt in enumerate([6, 6, 7, 6, 6]):
        step = 0.125 if nAtt == 7 else (1.0 / 6.0)
        for k in range(nAtt):
            on = bts[bi] + 0.5 * (k * step)
            sextNotes.append(
                NoteEvent(instrumentId="piano_rh", midiPitch=60 + k, onsetSec=on, offsetSec=on + 0.05)
            )
    sextGrids = selectOptimalBeatGridsDp(sextNotes, tempoBpm=120.0, totalBeats=5, beatTimesSec=bts)
    assert sextGrids == ["1/24", "1/24", "1/24", "1/24", "1/24"]


def test_rf3b2_09_sextuplet_context_blocks_7note_32nd_leak_and_inherits_prev_bar_pop124() -> None:
    """[RF3B2-09] In sextuplet context, 7-attack beat with only 1 nbr>=7 (or mdt=0.120) must NOT flip to 1/32, & mNum-1 pop124 protects bar boundary."""
    from engine.conductor.GridViterbiDP import _isGenuine32ndBeat

    # (a) One-sided neighbor >= 7 with cnt=7, mdt=0.120 inside sextuplet context must return False
    assert _isGenuine32ndBeat(
        bIdx=1, cnt=7, mdt=0.120, nAttacks=[6, 7, 7, 6], beatDurs=[0.46] * 4, medianSpb=0.46, inSextupletCtx=True
    ) is False
    # Genuine both-sided >=7 with crisp mdt=0.110 still returns True
    assert _isGenuine32ndBeat(
        bIdx=1, cnt=7, mdt=0.110, nAttacks=[7, 7, 7, 6], beatDurs=[0.46] * 4, medianSpb=0.46, inSextupletCtx=True
    ) is True

    # (b) Bar 2 Beat 0 inheriting pop124 from Bar 1 ({1: "1/24"}) rejects 7-attack 1/32 leak (mdt=0.125)
    cBar2 = _beatGridEmissionCost(
        bIdx=4,
        gName="1/32",
        beatAttacks=[[0.0, 0.16, 0.33, 0.50, 0.66, 0.83]] * 4 + [[k * 0.125 for k in range(7)]],
        nAttacks=[6, 6, 6, 6, 7],
        medDts=[0.166, 0.166, 0.166, 0.166, 0.125],
        isClearTriplet=[False] * 5,
        populisPreferredGrids={1: "1/24"},
        beatsPerMeasure=4.0,
        beatDurs=[0.46] * 5,
        medianSpb=0.46,
    )
    assert cBar2 >= 4.0, f"Bar 2 Beat 0 failed to inherit Bar 1 pop124 sextuplet protection: cost={cBar2}"


def test_ghp12_sextuplet_ctx_blocks_isolated_sloppy_8attack_32nd_leak() -> None:
    """[GHP-12] In sextuplet ctx, cnt=8 with mdt=0.127 (>0.1255) & no nbr>=7 must NOT flip to 1/32, while nbr7=True still passes."""
    assert _isGenuine32ndBeat(
        bIdx=1, cnt=8, mdt=0.127, nAttacks=[6, 8, 6, 6], beatDurs=[0.46] * 4, medianSpb=0.46, inSextupletCtx=True
    ) is False
    assert _isGenuine32ndBeat(
        bIdx=1, cnt=8, mdt=0.127, nAttacks=[6, 8, 7, 6], beatDurs=[0.46] * 4, medianSpb=0.46, inSextupletCtx=True
    ) is True


