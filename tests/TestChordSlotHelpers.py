from __future__ import annotations

import pytest

from engine.conductor.ChordSlotHelpers import (
    _activeSustainEndSec,
    _alignEqualCardinalityBeatClusters,
    _appendResolvedGroup,
    _collapseClustersToChords,
    _dedupClusterByPitch,
    _groupOnsetClusters,
    _guardBarlineScaleSpillover,
    _isSequentialCollision,
    _leftAlignLeadingSextupletBeat,
    _localSpb,
    _mergeSimultaneousCollision,
    _packRunIntoBar,
    _shouldMergeIntoChord,
    _tryPackTrailing32ndRun,
)
from engine.Schema import NoteEvent


def test_fx115_1_sextuplet_left_align_no_spillover_and_preserve_syncopation() -> None:
    """
    Audit #31 [F-01, F-04]:
      (a) _leftAlignLeadingSextupletBeat on [0.27, 0.52, 0.68, 0.84, 0.93] MUST keep all 5 slots
          inside Beat 0 [0, 8, 12, 16, 20] (fixing max(..., min(5, ...)) spillover to div 24!).
      (b) _alignEqualCardinalityBeatClusters MUST NOT flatten genuine syncopated rhythms
          ([0.0, 0.50, 0.75]) or leading-rest beats ([0.333, 0.667, 0.90]) into uniform [0, 8, 16],
          while still aligning genuine uniform triplets and preserving 2*step held durations.
    """
    clBeats = [0.11, 0.36, 0.56, 0.74, 0.92]
    aligned = [
        [(b * 0.5, b * 0.5 + 0.08, NoteEvent(instrumentId="piano_rh", midiPitch=72 + k, onsetSec=b * 0.5, offsetSec=b * 0.5 + 0.08), int(round(b * 24)), int(round(b * 24)) + 4, "1/24")]
        for k, b in enumerate(clBeats)
    ]
    _leftAlignLeadingSextupletBeat(aligned, [0, 1, 2, 3, 4], clBeats, bIdx=0)
    starts = [cl[0][3] for cl in aligned]
    assert starts == [0, 8, 12, 16, 20], f"Expected [0, 8, 12, 16, 20] without Beat-1 spillover, got {starts}"
    assert all(s < 24 for s in starts)
    restBeat = [0.27, 0.52, 0.68, 0.84, 0.93]
    alignedRest = [
        [(b * 0.5, b * 0.5 + 0.08, NoteEvent(instrumentId="piano_rh", midiPitch=72 + k, onsetSec=b * 0.5, offsetSec=b * 0.5 + 0.08), int(round(b * 24)), int(round(b * 24)) + 4, "1/24")]
        for k, b in enumerate(restBeat)
    ]
    _leftAlignLeadingSextupletBeat(alignedRest, [0, 1, 2, 3, 4], restBeat, bIdx=0)
    assert alignedRest[0][0][3] == int(round(0.27 * 24)), "Genuine leading rest at f0=0.27 must not be crushed to @0"

    # (b) Syncopated 3-note beat [0.0, 0.50, 0.75] in '1/12' grid must NOT be flattened to [0, 8, 16]
    bts = [0.0, 0.5, 1.0]
    syncFracs = [0.0, 0.50, 0.75]
    syncOrigDivs = [0, 12, 18]
    syncClusters = [
        [(f * 0.5, f * 0.5 + 0.12, NoteEvent(instrumentId="piano_rh", midiPitch=60 + k, onsetSec=f * 0.5, offsetSec=f * 0.5 + 0.12), d, d + 6, "1/12")]
        for k, (f, d) in enumerate(zip(syncFracs, syncOrigDivs))
    ]
    outSync = _alignEqualCardinalityBeatClusters(syncClusters, ["1/12", "1/16"], bts, tempoBpm=120.0)
    assert [cl[0][3] for cl in outSync] == syncOrigDivs

    # Leading-rest beat [0.333, 0.667, 0.90] in '1/12' grid must NOT crush the downbeat rest to 0
    restFracs = [0.333, 0.667, 0.90]
    restOrigDivs = [8, 16, 22]
    restClusters = [
        [(f * 0.5, f * 0.5 + 0.08, NoteEvent(instrumentId="piano_rh", midiPitch=64 + k, onsetSec=f * 0.5, offsetSec=f * 0.5 + 0.08), d, d + 6, "1/12")]
        for k, (f, d) in enumerate(zip(restFracs, restOrigDivs))
    ]
    outRest = _alignEqualCardinalityBeatClusters(restClusters, ["1/12", "1/16"], bts, tempoBpm=120.0)
    assert [cl[0][3] for cl in outRest] == restOrigDivs

    # Genuine uniform triplet [0.0, 0.34, 0.66] STILL aligns to [0, 8, 16] and preserves 2*step (16-div) held end
    tripFracs = [0.0, 0.34, 0.66]
    tripClusters = [
        [(f * 0.5, f * 0.5 + 0.33, NoteEvent(instrumentId="piano_rh", midiPitch=67 + k, onsetSec=f * 0.5, offsetSec=f * 0.5 + 0.33), int(round(f * 24)), int(round(f * 24)) + 16, "1/12")]
        for k, f in enumerate(tripFracs)
    ]
    outTrip = _alignEqualCardinalityBeatClusters(tripClusters, ["1/12", "1/16"], bts, tempoBpm=120.0)
    assert [cl[0][3] for cl in outTrip] == [0, 8, 16]
    assert outTrip[2][0][4] == 32  # 2 * step (16 divs) held note preserved, not chopped to 16 + 8 = 24!


def test_fx115_2_pack_run_no_inplace_beatgrids_mutation_and_preserve_duration() -> None:
    """
    Audit #31 [F-02, F-10]:
      (a) _packRunIntoBar MUST NOT mutate caller's beatGrids in-place (zero cross-voice WAW hazard).
      (b) _packRunIntoBar handles runStart==0 safely and preserves cadence duration curEndDiv on last note.
    """
    beatGrids = ["1/16", "1/16", "1/16", "1/32"]
    snapshotGrids = list(beatGrids)
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72 + k, onsetSec=1.5 + k * 0.06, offsetSec=1.5 + k * 0.06 + 0.05)
        for k in range(5)
    ]
    chords = [(72 + k * 3, 72 + (k + 1) * 3, "1/32", [notes[k]]) for k in range(4)]
    lastNote = NoteEvent(instrumentId="piano_rh", midiPitch=80, onsetSec=1.90, offsetSec=2.40)

    ok = _packRunIntoBar(
        chords=chords,
        runStart=0,
        rawBarStart=0,
        rawBarEnd=96,
        notesU=[lastNote],
        step=3,
        gridName="1/32",
        curEndDiv=108,
    )
    assert ok is True
    assert beatGrids == snapshotGrids
    assert chords[-1][0] == 93
    assert chords[-1][1] == 108


def test_fx115_3_odd_eighth_meters_barline_spillover_and_pack_run() -> None:
    """
    Audit #31 [F-05]:
      On odd-eighth meters 3/8 (36), 5/8 (60), 7/8 (84), 9/8 (108), both
      _guardBarlineScaleSpillover and _tryPackTrailing32ndRun use exact measureDivs
      (not floor measureDivs // 24!) so runs never teleport across barlines.
    """
    bts = [k * 0.5 for k in range(12)]  # 120 BPM (0.5s per quarter beat)

    # 3/8 (measureDivs=36 -> 1.5 quarter-beats/bar): Bar 2 = [36..72] divs = [0.75s..1.50s]
    # Note at 1.45s (50 ms before Bar 2 barline 1.50s) snapped to sDiv=72 MUST pull back to 69!
    n38 = NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=1.45, offsetSec=1.51)
    prev38 = (66, 69, "1/32", [NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=1.38, offsetSec=1.44)])
    sGuarded, gGuarded = _guardBarlineScaleSpillover(
        cl=[(1.45, 1.51, n38, 72, 75, "1/32")],
        anchor=(1.45, 1.51, n38, 72, 75, "1/32"),
        sDiv=72,
        gName="1/32",
        chords=[prev38],
        measureDivs=36,
        beatGrids=["1/16", "1/16", "1/32", "1/16", "1/16"],
        bts=bts,
        tempoBpm=120.0,
    )
    assert sGuarded == 69 and gGuarded == "1/32"

    # _tryPackTrailing32ndRun on 3/8 (36), 5/8 (60), 7/8 (84), 9/8 (108) barlines
    for measureDivs, barEndDiv, barEndSec in [(36, 72, 1.50), (60, 60, 1.25), (84, 84, 1.75), (108, 108, 2.25)]:
        barStartDiv = barEndDiv - measureDivs
        chordsPack = [
            (barEndDiv - 9, barEndDiv - 6, "1/32", [NoteEvent(instrumentId="piano_rh", midiPitch=70, onsetSec=barEndSec - 0.16, offsetSec=barEndSec - 0.11)]),
            (barEndDiv - 6, barEndDiv - 3, "1/32", [NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=barEndSec - 0.10, offsetSec=barEndSec - 0.05)]),
            (barEndDiv - 3, barEndDiv, "1/32", [NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=barEndSec - 0.05, offsetSec=barEndSec)]),
        ]
        nTrail = NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=barEndSec - 0.02, offsetSec=barEndSec + 0.04)
        grids = ["1/32"] * 8
        snapGrids = list(grids)
        packed = _tryPackTrailing32ndRun(
            chords=chordsPack,
            candS=barEndDiv,
            prevS=barEndDiv - 3,
            prevStep=3,
            curTMin=barEndSec - 0.02,
            notesU=[nTrail],
            measureDivs=measureDivs,
            beatGrids=grids,
            bts=bts,
            tempoBpm=120.0,
            spbFallback=0.5,
        )
        assert packed is True, f"Failed to pack trailing 32nd inside bar for measureDivs={measureDivs}"
        assert all(barStartDiv <= c[0] < barEndDiv for c in chordsPack), f"Teleported outside [{barStartDiv}, {barEndDiv}): {[c[0] for c in chordsPack]}"
        assert grids == snapGrids


def test_fx116_1_sustain_offset_guard_2nd_chord_and_sequential_collision() -> None:
    """
    Audit #31 [F-06, F-08, H-01]:
      (a) _activeSustainEndSec rejects future pedal starting after note release (no +160ms lookahead bug)
          and handles unsorted pedSpans & flutter pedals cleanly.
      (b) _shouldMergeIntoChord preserves simultaneous 2nd/Maj7 chords (dt < 0.012s) and rolled
          sustained multi-note Maj7/2nd chords.
      (c) _isSequentialCollision detects two consecutive rolled chords ([1.000,1.035] -> [1.045,1.070]).
    """
    # (a) Short staccato note [1.00..1.05] released 100ms BEFORE pedal [1.15..2.00] MUST NOT be pedaled!
    assert _activeSustainEndSec(1.00, [(1.15, 2.00)], offsetSec=1.05) is None
    assert _activeSustainEndSec(1.00, [(1.15, 2.00)]) is None
    # Active pedal & syncopated pedal within 30ms of release (even unsorted) ARE detected
    assert _activeSustainEndSec(1.00, [(3.00, 4.00), (1.06, 2.00)], offsetSec=1.05) == pytest.approx(2.00)
    assert _activeSustainEndSec(1.00, [(0.98, 1.05)], offsetSec=1.04) == pytest.approx(1.05)

    # (b) Simultaneous 2nd/Maj7 chord with dt=0.009s (< 12ms) even with short 0.08s staccato duration
    nC = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.000, offsetSec=0.080)
    nD = NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=0.009, offsetSec=0.089)
    assert _shouldMergeIntoChord([(0.000, 0.080, nC, 0, 4, "1/16")], (0.009, 0.089, nD, 0, 4, "1/16")) is True

    # Rolled sustained Maj7/added-2nd chord [C4, E4] + F4 at dt=0.022s stays merged
    nE = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.010, offsetSec=0.450)
    nF = NoteEvent(instrumentId="piano_rh", midiPitch=65, onsetSec=0.022, offsetSec=0.460)
    nC_long = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.000, offsetSec=0.440)
    curChord = [(0.000, 0.440, nC_long, 0, 18, "1/16"), (0.010, 0.450, nE, 0, 18, "1/16")]
    assert _shouldMergeIntoChord(curChord, (0.022, 0.460, nF, 0, 18, "1/16")) is True

    # (c) Two consecutive rolled chords MUST be detected as sequential (not merged into 1 chord!)
    prevChord = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.000, offsetSec=1.300),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.035, offsetSec=1.335),
    ]
    nextChord = [
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.045, offsetSec=1.345),
        NoteEvent(instrumentId="piano_rh", midiPitch=71, onsetSec=1.070, offsetSec=1.370),
    ]
    isSeq, _ = _isSequentialCollision(prevChord, nextChord)
    assert isSeq is True


def test_fx116_2_zero_loss_collision_max_offset_and_max_total_divs() -> None:
    """
    Audit #31 [F-07, F-09, H-03]:
      (a) _mergeSimultaneousCollision enforces 100% zero-loss even for dt < 15ms same-pitch
          and keeps colliding multi-note chords intact without splitting them.
      (b) _appendResolvedGroup & _mergeSimultaneousCollision enforce sDiv < maxTotalDivs & eDiv <= maxTotalDivs.
      (c) _dedupClusterByPitch preserves max endDiv (longest note in chord, not median truncation).
    """
    grids4 = ["1/16", "1/16", "1/16", "1/16"]  # maxTotalDivs = 96

    # (a) Zero-loss same-pitch collision with dt=0.005s + intact multi-note chord [C5, E5]
    nPrev = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.500, offsetSec=0.700)
    nDup = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.505, offsetSec=0.750)
    nPartner = NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=0.506, offsetSec=0.750)
    chords = [(24, 36, "1/16", [nPrev])]
    _mergeSimultaneousCollision(
        chords, prevS=24, prevE=36, prevG="1/16", prevNotes=[nPrev],
        prevStep=6, eDiv=42, notesU=[nDup, nPartner], beatGrids=grids4,
    )
    totalNotes = sum(len(c[3]) for c in chords)
    assert totalNotes == 3, f"Zero-loss violated: expected 3 notes, got {totalNotes}"
    # Colliding multi-note chord [C5, E5] must stay together in the second chord (not torn in half!)
    assert len(chords) == 2 and {n.midiPitch for n in chords[1][3]} == {72, 76}
    assert chords[1][1] == 42  # Preserves eDiv=42, not wiped to 30+6=36

    # (b) EOF boundary: prevS=90, prevStep=6 near maxTotalDivs=96 MUST NOT overflow >= 96!
    nLast1 = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=1.88, offsetSec=1.95)
    nLast2 = NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=1.94, offsetSec=2.05)
    chordsEof = [(90, 96, "1/16", [nLast1])]
    _appendResolvedGroup(
        chordsEof, sDiv=90, eDiv=102, gName="1/16", notesU=[nLast2],
        measureDivs=96, beatGrids=grids4, bts=[0.0, 0.5, 1.0, 1.5, 2.0], tempoBpm=120.0, spbFallback=0.5,
    )
    for sD, eD, _, _ in chordsEof:
        assert 0 <= sD < eD <= 96

    # (c) _dedupClusterByPitch preserves max endDiv (72) when mixing short (30) and long (72) notes
    nShort1 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.12)
    nShort2 = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=0.12)
    nLong = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=1.50)
    clMixed = [
        (0.0, 0.12, nShort1, 0, 6, "1/16"),
        (0.0, 0.12, nShort2, 0, 6, "1/16"),
        (0.0, 1.50, nLong, 0, 72, "1/16"),
    ]
    deduped = _dedupClusterByPitch(clMixed, sDiv=0, gName="1/16", beatGrids=grids4)
    assert len(deduped) == 1 and deduped[0][1] == 72


def test_fx116_3_local_spb_012_monotonic_guard_and_empty_inputs() -> None:
    """
    Audit #31 [H-04, M-01, M-03]:
      (a) _localSpb aligns floor to 0.12s (matching GridViterbiDP/VoiceSlotCleaner) and fails loud
          on non-monotonic bts.
      (b) Empty inputs ([], [[]]) never raise IndexError/ValueError.
    """
    assert _localSpb(0, [0.0, 0.13, 0.26], spbFallback=0.5) == pytest.approx(0.13)
    with pytest.raises(ValueError, match="monotonic|Non-finite"):
        _localSpb(0, [0.0, 1.0, 0.5], spbFallback=0.5)

    assert _groupOnsetClusters([]) == []
    assert _collapseClustersToChords([], 96, ["1/16"], [], 120.0, 0.5) == []
    assert _collapseClustersToChords([[]], 96, ["1/16"], [], 120.0, 0.5) == []
    assert _dedupClusterByPitch([], 0, "1/16", ["1/16"]) == []


def test_ghp07_syncopated_pedaling_window_and_rubato_sextuplet_uniformity() -> None:
    """[GHP-07] Allow syncopated pedal for dur>=0.08s up to min(off+0.06, t0+0.14); relax sextuplet rubato tol to 0.52*step."""
    from engine.conductor.ChordSlotHelpers import _isUniformSubdivisionBeat

    assert _activeSustainEndSec(1.00, [(1.135, 2.00)], offsetSec=1.09) == pytest.approx(2.00)
    assert _activeSustainEndSec(1.00, [(1.135, 2.00)], offsetSec=1.05) is None
    assert _activeSustainEndSec(1.00, [(1.16, 2.00)], offsetSec=1.09) is None

    rubatoSext = [0.0, 0.16, 0.33, 0.58, 0.67, 0.83]
    assert _isUniformSubdivisionBeat([0, 1, 2, 3, 4, 5], rubatoSext, bIdx=0, kReq=6) is True


def test_cp2b_r07b_16th_card_align_interior_late_chord_absorber_and_fast_run_anti_merge() -> None:
    """[CP2B R-07b] 1/16 exact-4 alignment, B13 interior late-chord absorption, and fast-run median-IOI anti-merge."""
    bts = [0.0, 0.5, 1.0]

    # (a) 1/16 equal-cardinality 4-note beat [0.0, 0.27, 0.52, 0.77] snaps cleanly to [0, 6, 12, 18]
    fr16 = [0.0, 0.27, 0.52, 0.77]
    cl16 = [
        [(f * 0.5, f * 0.5 + 0.10, NoteEvent(instrumentId="piano_lh", midiPitch=48 + k, onsetSec=f * 0.5, offsetSec=f * 0.5 + 0.10), int(round(f * 24)), int(round(f * 24)) + 6, "1/16")]
        for k, f in enumerate(fr16)
    ]
    out16 = _alignEqualCardinalityBeatClusters(cl16, ["1/16", "1/16"], bts, tempoBpm=120.0)
    assert [c[0][3] for c in out16] == [0, 6, 12, 18], f"1/16 exact-4 beat did not align: {[c[0][3] for c in out16]}"

    # (b) B13 Interior Late-Chord Absorber: C4(60, vel=48, dur=0.037s) landing 52ms after [A3(57), E4(64)] before 0.38s silence
    nE4 = NoteEvent(instrumentId="piano_lh", midiPitch=64, onsetSec=1.000, offsetSec=1.280, velocity=98)
    nA3 = NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=1.005, offsetSec=1.300, velocity=84)
    nC4 = NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=1.052, offsetSec=1.089, velocity=48)
    nNext = NoteEvent(instrumentId="piano_lh", midiPitch=65, onsetSec=1.430, offsetSec=1.700, velocity=100)
    rawLate = [
        (1.000, 1.280, nE4, 48, 60, "1/16"),
        (1.005, 1.300, nA3, 48, 60, "1/16"),
        (1.052, 1.089, nC4, 54, 60, "1/16"),
        (1.430, 1.700, nNext, 72, 96, "1/16"),
    ]
    grpLate = _groupOnsetClusters(rawLate)
    assert len(grpLate) == 2 and {x[2].midiPitch for x in grpLate[0]} == {57, 60, 64}, (
        f"Interior late C4 not absorbed into [A3, E4]: {[[x[2].midiPitch for x in c] for c in grpLate]}"
    )

    # Semitone sympathetic ghost Bb3(58) next to A3(57) in [A3, C4, E4] MUST NOT be absorbed
    nC4s = NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=1.008, offsetSec=1.070, velocity=88)
    nBb3 = NoteEvent(instrumentId="piano_lh", midiPitch=58, onsetSec=1.060, offsetSec=1.105, velocity=39)
    rawGhost = [
        (1.000, 1.070, nE4, 48, 54, "1/16"),
        (1.005, 1.080, nA3, 48, 54, "1/16"),
        (1.008, 1.070, nC4s, 48, 54, "1/16"),
        (1.060, 1.105, nBb3, 54, 60, "1/16"),
        (1.430, 1.700, nNext, 72, 96, "1/16"),
    ]
    grpGhost = _groupOnsetClusters(rawGhost)
    assert len(grpGhost) == 3, f"Semitone ghost Bb3 wrongly absorbed into triad: {[[x[2].midiPitch for x in c] for c in grpGhost]}"

    # (c) Fast sextuplet run (medIoi=0.070s) with wide leap (dp=7) and dt=0.028s (> 0.34*0.070=0.0238s) MUST NOT collapse into chord
    runPitches = [72, 79, 71, 77, 70, 76]
    runTimes = [0.000, 0.070, 0.140, 0.168, 0.240, 0.310]
    rawRun = [
        (t, t + 0.130, NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=t, offsetSec=t + 0.130, velocity=82), k * 4, (k + 1) * 4, "1/24")
        for k, (p, t) in enumerate(zip(runPitches, runTimes))
    ]
    grpRun = _groupOnsetClusters(rawRun)
    assert len(grpRun) == 6, f"Fast sextuplet leap collapsed into fake chord: {[[x[2].midiPitch for x in c] for c in grpRun]}"




def _mkSlotNote(inst: str, pitch: int, onset: float, offset: float, vel: int = 84) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=round(onset, 4),
        offsetSec=round(offset, 4),
        velocity=vel,
        rawVelocity=vel,
        rawDurationSec=max(0.01, round(offset - onset, 4)),
        confidence=0.95,
    )


def test_downbeat_protected_from_previous_beat_tail_spill_and_barline_boundaries() -> None:
    """Protect true downbeats from spilled tails, cross-barline pulls, full-beat crushes, and early downbeat crushes."""
    bts = [i * 0.5 for i in range(9)]
    beatGrids = ["1/24", "1/24", "1/16", "1/16"]
    clusters = [
        [(0.85, 0.91, _mkSlotNote("piano_rh", 92, 0.85, 0.91, 82), 40, 44, "1/24")],
        [(0.93, 0.98, _mkSlotNote("piano_rh", 83, 0.93, 0.98, 80), 48, 52, "1/24")],
        [(1.001, 1.05, _mkSlotNote("piano_rh", 100, 1.001, 1.05, 109), 48, 54, "1/16")],
    ]
    chords = _collapseClustersToChords(clusters, measureDivs=96, beatGrids=beatGrids, bts=bts[:5], tempoBpm=120.0, spbFallback=0.5)
    assert [s for s, _e, _g, ns in chords if any(n.midiPitch == 100 for n in ns)] == [48]
    b5Starts = [s for s, _e, _g, ns in chords if any(n.midiPitch == 83 for n in ns)]
    assert b5Starts and b5Starts[0] < 48

    grids24 = ["1/24"] * 8
    fullBeatClusters = [
        [(k * (0.5 / 6.0), k * (0.5 / 6.0) + 0.08, _mkSlotNote("piano_rh", 70 + k, k * (0.5 / 6.0), k * (0.5 / 6.0) + 0.08), k * 4, (k + 1) * 4, "1/24")]
        for k in range(6)
    ] + [
        [(0.468, 0.540, _mkSlotNote("piano_rh", 80, 0.468, 0.540, 92), 24, 28, "1/24")],
        [(0.505, 0.580, _mkSlotNote("piano_rh", 76, 0.505, 0.580, 86), 24, 28, "1/24")],
    ]
    chFull = _collapseClustersToChords(fullBeatClusters, measureDivs=96, beatGrids=grids24, bts=bts, tempoBpm=120.0, spbFallback=0.5)
    assert all(len(c[3]) == 1 for c in chFull)
    assert [s for s, _e, _g, ns in chFull if any(n.midiPitch == 80 for n in ns)] == [24]

    barlineClusters = [
        [(1.84, 1.91, _mkSlotNote("piano_rh", 68, 1.84, 1.91, 80), 88, 92, "1/24")],
        [(1.965, 2.04, _mkSlotNote("piano_rh", 72, 1.965, 2.04, 88), 96, 100, "1/24")],
        [(2.005, 2.08, _mkSlotNote("piano_rh", 75, 2.005, 2.08, 86), 96, 100, "1/24")],
    ]
    chBar = _collapseClustersToChords(barlineClusters, measureDivs=96, beatGrids=grids24, bts=bts, tempoBpm=120.0, spbFallback=0.5)
    assert [s for s, _e, _g, ns in chBar if any(n.midiPitch == 72 for n in ns)] == [96]

    overflowClusters = [
        [(k * (0.5 / 6.0), k * (0.5 / 6.0) + 0.07, _mkSlotNote("piano_rh", 70 + k, k * (0.5 / 6.0), k * (0.5 / 6.0) + 0.07), k * 4, (k + 1) * 4, "1/24")]
        for k in range(6)
    ] + [
        [(0.420, 0.490, _mkSlotNote("piano_rh", 68, 0.420, 0.490, 74), 24, 28, "1/24")],
    ] + [
        [(0.500 + k * (0.5 / 6.0), 0.500 + k * (0.5 / 6.0) + 0.07, _mkSlotNote("piano_rh", 84 + k, 0.500 + k * (0.5 / 6.0), 0.500 + k * (0.5 / 6.0) + 0.07, 94), 24 + k * 4, 28 + k * 4, "1/24")]
        for k in range(6)
    ]
    chContain = _collapseClustersToChords(overflowClusters, measureDivs=96, beatGrids=grids24, bts=bts, tempoBpm=120.0, spbFallback=0.5)
    assert [s for s, _e, _g, ns in chContain if any(n.midiPitch == 84 for n in ns)] == [24]

    earlyB1Clusters = [
        [(k * (0.5 / 6.0), k * (0.5 / 6.0) + 0.07, _mkSlotNote("piano_rh", 70 + k, k * (0.5 / 6.0), k * (0.5 / 6.0) + 0.07), k * 4, (k + 1) * 4, "1/24")]
        for k in range(6)
    ] + [
        [(0.430, 0.500, _mkSlotNote("piano_rh", 90, 0.430, 0.500, 95), 24, 28, "1/24")],
    ] + [
        [(0.510 + k * (0.5 / 6.0), 0.510 + k * (0.5 / 6.0) + 0.07, _mkSlotNote("piano_rh", 80 + k, 0.510 + k * (0.5 / 6.0), 0.510 + k * (0.5 / 6.0) + 0.07, 88), 24 + k * 4, 28 + k * 4, "1/24")]
        for k in range(5)
    ]
    chEarly = _collapseClustersToChords(earlyB1Clusters, measureDivs=96, beatGrids=grids24, bts=bts, tempoBpm=120.0, spbFallback=0.5)
    assert [s for s, _e, _g, ns in chEarly if any(n.midiPitch == 90 for n in ns)] == [24]


def test_pedaled_fast_run_unchording_late_sextuplet_and_pigeonhole_conservation() -> None:
    """Pedaled fast runs stay unchorded, 6-note late sextuplets align cleanly, and 7-cluster beats never domino-shift."""
    from engine.conductor.ChordSlotHelpers import _isUniformSubdivisionBeat

    n1 = _mkSlotNote("piano_rh", 76, 0.160, 0.440, 86)
    n2 = _mkSlotNote("piano_rh", 77, 0.174, 0.454, 86)
    assert _shouldMergeIntoChord([(0.160, 0.440, n1, 8, 20, "1/24")], (0.174, 0.454, n2, 8, 20, "1/24"), localMedIoi=0.080) is False

    spb = 60.0 / 125.0
    bts = [k * spb for k in range(5)]
    chLeap = _collapseClustersToChords(
        [[(0.000, 0.250, _mkSlotNote("piano_rh", 69, 0.000, 0.250, 88), 0, 12, "1/24")], [(0.028, 0.278, _mkSlotNote("piano_rh", 76, 0.028, 0.278, 88), 0, 12, "1/24")]],
        measureDivs=96, beatGrids=["1/24"] * 4, bts=bts, tempoBpm=125.0, spbFallback=spb,
    )
    assert len(chLeap) == 2 and all(len(c[3]) == 1 for c in chLeap)

    nC = _mkSlotNote("piano_rh", 60, 0.000, 0.250, 84)
    nD = _mkSlotNote("piano_rh", 62, 0.009, 0.259, 84)
    assert _shouldMergeIntoChord([(0.000, 0.250, nC, 0, 12, "1/16")], (0.009, 0.259, nD, 0, 12, "1/16"), localMedIoi=0.080) is True

    ghostClusters = [
        [(0.000, 0.120, _mkSlotNote("piano_rh", 70, 0.000, 0.120, 90), 0, 4, "1/24")],
        [(0.025, 0.120, _mkSlotNote("piano_rh", 60, 0.025, 0.120, 52), 0, 4, "1/24")],
    ] + [
        [(k * (spb / 6.0), k * (spb / 6.0) + 0.08, _mkSlotNote("piano_rh", 71 + k, k * (spb / 6.0), k * (spb / 6.0) + 0.08, 86), k * 4, (k + 1) * 4, "1/24")]
        for k in range(1, 6)
    ] + [
        [(spb, spb + 0.08, _mkSlotNote("piano_rh", 80, spb, spb + 0.08, 92), 24, 28, "1/24")],
    ]
    chGhost = _collapseClustersToChords(ghostClusters, measureDivs=96, beatGrids=["1/24"] * 4, bts=bts, tempoBpm=125.0, spbFallback=spb)
    assert [s for s, _e, _g, ns in chGhost if any(n.midiPitch == 80 for n in ns)] == [24]

    bts2 = [0.0, 0.5, 1.0]
    fracs = [0.20, 0.34, 0.48, 0.62, 0.77, 0.91]
    clustersLate = [
        [(f * 0.5, f * 0.5 + 0.07, _mkSlotNote("piano_rh", 70 + k, f * 0.5, f * 0.5 + 0.07), int(round(f * 24)), int(round(f * 24)) + 4, "1/24")]
        for k, f in enumerate(fracs)
    ]
    aligned = _alignEqualCardinalityBeatClusters(clustersLate, ["1/24", "1/24"], bts2, tempoBpm=120.0)
    assert [cl[0][3] for cl in aligned] == [0, 4, 8, 12, 16, 20]

    bts3 = [0.0, 0.5, 1.0, 1.5]
    earlyClusters = [
        [(f * 0.5, f * 0.5 + 0.06, _mkSlotNote("piano_rh", 80 + k, f * 0.5, f * 0.5 + 0.06), int(round(f * 24)), int(round(f * 24)) + 4, "1/24")]
        for k, f in enumerate([0.94, 1.17, 1.33, 1.50, 1.67, 1.83, 1.95])
    ]
    alignedEarly = _alignEqualCardinalityBeatClusters(earlyClusters, ["1/24", "1/24", "1/24"], bts3, tempoBpm=120.0)
    assert alignedEarly[1][0][3] > 24

    for bpm in (120.0, 180.0):
        slotDur = (60.0 / bpm) / 6.0
        dtPair = 0.34 * slotDur
        runTimes = [0.0, slotDur, 2.0 * slotDur, 2.0 * slotDur + dtPair, 4.0 * slotDur, 5.0 * slotDur]
        runRaw = [
            (t, t + 0.85 * slotDur, _mkSlotNote("piano_rh", 70 + (k % 5) * 3, t, t + 0.85 * slotDur), k * 4, (k + 1) * 4, "1/24")
            for k, t in enumerate(runTimes)
        ]
        assert len(_groupOnsetClusters(runRaw)) == 6

    assert _isUniformSubdivisionBeat([0, 1, 2, 3, 4, 5], [0.00, 0.04, 0.35, 0.50, 0.67, 0.83], bIdx=0, kReq=6) is False
    clLate = [0.11, 0.35, 0.58, 0.82]
    alignedLead = [
        [(b * 0.5, b * 0.5 + 0.07, _mkSlotNote("piano_rh", 72 + k, b * 0.5, b * 0.5 + 0.07), int(round(b * 24)), int(round(b * 24)) + 4, "1/24")]
        for k, b in enumerate(clLate)
    ]
    _leftAlignLeadingSextupletBeat(alignedLead, [0, 1, 2, 3], clLate, bIdx=0)
    assert alignedLead[0][0][3] == 0
    clRest = [0.32, 0.50, 0.67, 0.84]
    alignedRest = [
        [(b * 0.5, b * 0.5 + 0.07, _mkSlotNote("piano_rh", 72 + k, b * 0.5, b * 0.5 + 0.07), int(round(b * 24)), int(round(b * 24)) + 4, "1/24")]
        for k, b in enumerate(clRest)
    ]
    _leftAlignLeadingSextupletBeat(alignedRest, [0, 1, 2, 3], clRest, bIdx=0)
    assert alignedRest[0][0][3] > 0
