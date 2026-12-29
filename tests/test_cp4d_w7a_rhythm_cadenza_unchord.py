"""Wave CP4D-7A RED->GREEN multi-regime unit tests: RC-01, RC-02, RC-04, RC-05, RC-06, RC-08, RC-11b."""
from __future__ import annotations

import numpy as np

from engine.conductor.ChordClusterMerger import _alignEqualCardinalityBeatClusters, _shouldMergeIntoChord
from engine.conductor.ChordSlotHelpers import _collapseClustersToChords, _groupOnsetClusters
from engine.conductor.GridViterbiDP import selectOptimalBeatGridsDp
from engine.conductor.OrnamentPromoter import promoteHigherOrderOrnaments
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.structure.BeatDPTracker import _solve4stateBarPhaseDp


def _n(inst: str, pitch: int, onset: float, offset: float, vel: int = 84) -> NoteEvent:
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


def test_rc01_tail_pull_never_crosses_barline_or_crushes_full_previous_beat() -> None:
    bts = [k * 0.5 for k in range(9)]
    grids = ["1/24"] * 8

    # (a) Full Beat 0 (6 notes on slots 0..20) followed by slightly early Beat 1 downbeat (bp=0.935)
    # MUST NOT merge Beat 1 downbeat into Beat 0 slot 20!
    fullBeatClusters = [
        [(k * (0.5 / 6.0), k * (0.5 / 6.0) + 0.08, _n("piano_rh", 70 + k, k * (0.5 / 6.0), k * (0.5 / 6.0) + 0.08), k * 4, (k + 1) * 4, "1/24")]
        for k in range(6)
    ]
    nEarlyB1 = _n("piano_rh", 80, 0.468, 0.540, 92)
    nNextB1 = _n("piano_rh", 76, 0.505, 0.580, 86)
    fullBeatClusters.append([(0.468, 0.540, nEarlyB1, 24, 28, "1/24")])
    fullBeatClusters.append([(0.505, 0.580, nNextB1, 24, 28, "1/24")])

    chords = _collapseClustersToChords(fullBeatClusters, measureDivs=96, beatGrids=grids, bts=bts, tempoBpm=120.0, spbFallback=0.5)
    assert all(len(c[3]) == 1 for c in chords), f"Full-beat tail-pull crushed sequential note into fake chord: {chords}"
    p80Starts = [s for s, _e, _g, ns in chords if any(n.midiPitch == 80 for n in ns)]
    assert p80Starts == [24], f"Beat 1 downbeat was stolen into Beat 0: {chords}"

    # (b) Cross-barline boundary (div 96): even if Beat 3 slot 20 is empty, Bar 2 Beat 0 MUST NOT pull into Bar 1!
    nBar1Late = _n("piano_rh", 68, 1.84, 1.91, 80)
    nBar2Early = _n("piano_rh", 72, 1.965, 2.04, 88)
    nBar2Second = _n("piano_rh", 75, 2.005, 2.08, 86)
    barlineClusters = [
        [(1.84, 1.91, nBar1Late, 88, 92, "1/24")],
        [(1.965, 2.04, nBar2Early, 96, 100, "1/24")],
        [(2.005, 2.08, nBar2Second, 96, 100, "1/24")],
    ]
    chBarline = _collapseClustersToChords(barlineClusters, measureDivs=96, beatGrids=grids, bts=bts, tempoBpm=120.0, spbFallback=0.5)
    p72Starts = [s for s, _e, _g, ns in chBarline if any(n.midiPitch == 72 for n in ns)]
    assert p72Starts == [96], f"Bar 2 downbeat illegally pulled across barline into Bar 1: {chBarline}"

    # (c) Fault containment: an overflowed 7th note genuinely played >= 0.115 beats BEFORE the downbeat (bp=0.84)
    # colliding with a FULL 6-cluster Beat 1 MUST contain in Beat 0 rather than domino-shifting Beat 1!
    overflowClusters = [
        [(k * (0.5 / 6.0), k * (0.5 / 6.0) + 0.07, _n("piano_rh", 70 + k, k * (0.5 / 6.0), k * (0.5 / 6.0) + 0.07), k * 4, (k + 1) * 4, "1/24")]
        for k in range(6)
    ] + [
        [(0.420, 0.490, _n("piano_rh", 68, 0.420, 0.490, 74), 24, 28, "1/24")],
    ] + [
        [(0.500 + k * (0.5 / 6.0), 0.500 + k * (0.5 / 6.0) + 0.07, _n("piano_rh", 84 + k, 0.500 + k * (0.5 / 6.0), 0.500 + k * (0.5 / 6.0) + 0.07, 94), 24 + k * 4, 28 + k * 4, "1/24")]
        for k in range(6)
    ]
    chContain = _collapseClustersToChords(overflowClusters, measureDivs=96, beatGrids=grids, bts=bts, tempoBpm=120.0, spbFallback=0.5)
    p84Starts = [s for s, _e, _g, ns in chContain if any(n.midiPitch == 84 for n in ns)]
    assert p84Starts == [24], f"Dead-center Beat 1 downbeat was domino-shifted by overflowed bp=0.84 tail: {chContain}"

    # (d) Early-downbeat protection: when Beat 1 has ONLY 5 remaining notes (1+5=6), an early Beat 1 downbeat (bp=0.86)
    # MUST NOT be pulled back into Beat 0 slot 5 (prevents B85/B87 backward shift)!
    earlyB1Clusters = [
        [(k * (0.5 / 6.0), k * (0.5 / 6.0) + 0.07, _n("piano_rh", 70 + k, k * (0.5 / 6.0), k * (0.5 / 6.0) + 0.07), k * 4, (k + 1) * 4, "1/24")]
        for k in range(6)
    ] + [
        [(0.430, 0.500, _n("piano_rh", 90, 0.430, 0.500, 95), 24, 28, "1/24")],
    ] + [
        [(0.510 + k * (0.5 / 6.0), 0.510 + k * (0.5 / 6.0) + 0.07, _n("piano_rh", 80 + k, 0.510 + k * (0.5 / 6.0), 0.510 + k * (0.5 / 6.0) + 0.07, 88), 24 + (k * 4), 28 + (k * 4), "1/24")]
        for k in range(5)
    ]
    chEarly = _collapseClustersToChords(earlyB1Clusters, measureDivs=96, beatGrids=grids, bts=bts, tempoBpm=120.0, spbFallback=0.5)
    p90Starts = [s for s, _e, _g, ns in chEarly if any(n.midiPitch == 90 for n in ns)]
    assert p90Starts == [24], f"Early Beat 1 downbeat (1+5=6) was wrongly crushed backward into Beat 0: {chEarly}"


def test_rc02_cadenza_26cluster_wide_sweep_promotes_while_25cluster_spill_stays_immune() -> None:
    bts = [k * 0.5 for k in range(13)]

    # Bar 1: 25-cluster normal chromatic bar (1-note barline spill, span=24) -> MUST NOT promote!
    notes25 = [
        _n("piano_lh", 36 + k, k * (1.94 / 25.0), k * (1.94 / 25.0) + 0.06, 84)
        for k in range(25)
    ]
    # Bar 2: 26-cluster sweeping 3-octave cadenza (span=36, turnRatio=0.0) + companion LH 24 clusters -> MUST promote!
    notes26: list[NoteEvent] = []
    for k in range(26):
        on = 2.0 + k * (1.94 / 26.0)
        pRh = 52 + int(round(k * 36 / 25.0))
        notes26.append(_n("piano_rh", pRh, on, on + 0.06, 94))
    for k in range(24):
        on = 2.0 + k * (1.94 / 24.0)
        pLh = 36 + int(round(k * 36 / 23.0))
        notes26.append(_n("piano_lh", pLh, on, on + 0.06, 90))
    # Bar 3: final chord
    notesEnd = [_n("piano_rh", 93, 4.0, 4.4, 106), _n("piano_lh", 81, 4.0, 4.4, 104)]

    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=6.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=bts,
        downbeatBeatIndices=[0, 4, 8, 12],
        notes=notes25 + notes26 + notesEnd,
    )
    _, orns = promoteHigherOrderOrnaments(g)
    cadBars = {o.barNumber for o in orns if o.ornamentType == "cadenza_fioritura"}
    assert cadBars == {2}, f"Expected cadenza ONLY on 26-cluster Bar 2 (25-cluster Bar 1 immune), got {cadBars}"


def test_rc04_pedaled_fast_run_unchording_wide_leap_and_semitone() -> None:
    # (a) Pedaled semitone (dur=0.28s, dt=0.014s) inside fast running stream (localMedIoi=0.080s) -> MUST NOT merge!
    n1 = _n("piano_rh", 76, 0.160, 0.440, 86)
    n2 = _n("piano_rh", 77, 0.174, 0.454, 86)
    assert _shouldMergeIntoChord([(0.160, 0.440, n1, 8, 20, "1/24")], (0.174, 0.454, n2, 8, 20, "1/24"), localMedIoi=0.080) is False

    # (b) Pedaled wide-leap sextuplet collision in _collapseClustersToChords (dt=0.028s, minDp=7, dur=0.25s, 125 BPM)
    spb = 60.0 / 125.0
    bts = [k * spb for k in range(5)]
    nA = _n("piano_rh", 69, 0.000, 0.250, 88)
    nB = _n("piano_rh", 76, 0.028, 0.278, 88)
    clusters = [
        [(0.000, 0.250, nA, 0, 12, "1/24")],
        [(0.028, 0.278, nB, 0, 12, "1/24")],
    ]
    chords = _collapseClustersToChords(clusters, measureDivs=96, beatGrids=["1/24"] * 4, bts=bts, tempoBpm=125.0, spbFallback=spb)
    assert len(chords) == 2 and all(len(c[3]) == 1 for c in chords), f"Pedaled fast-run leap crushed into chord: {chords}"

    # (c) Genuine simultaneous 2nd chord (dt=0.009s) STILL merges cleanly
    nC = _n("piano_rh", 60, 0.000, 0.250, 84)
    nD = _n("piano_rh", 62, 0.009, 0.259, 84)
    assert _shouldMergeIntoChord([(0.000, 0.250, nC, 0, 12, "1/16")], (0.009, 0.259, nD, 0, 12, "1/16"), localMedIoi=0.080) is True

    # (d) Pigeonhole conservation: 7-cluster over-subscribed 1/24 beat (6 real + 1 25ms ghost at slot 0)
    # MUST NOT overflow into Beat 1 and domino-shift Beat 1 notes!
    ghostClusters = [
        [(0.000, 0.120, _n("piano_rh", 70, 0.000, 0.120, 90), 0, 4, "1/24")],
        [(0.025, 0.120, _n("piano_rh", 60, 0.025, 0.120, 52), 0, 4, "1/24")],
    ] + [
        [(k * (spb / 6.0), k * (spb / 6.0) + 0.08, _n("piano_rh", 71 + k, k * (spb / 6.0), k * (spb / 6.0) + 0.08, 86), k * 4, (k + 1) * 4, "1/24")]
        for k in range(1, 6)
    ] + [
        [(spb, spb + 0.08, _n("piano_rh", 80, spb, spb + 0.08, 92), 24, 28, "1/24")],
    ]
    chGhost = _collapseClustersToChords(ghostClusters, measureDivs=96, beatGrids=["1/24"] * 4, bts=bts, tempoBpm=125.0, spbFallback=spb)
    p80Starts = [s for s, _e, _g, ns in chGhost if any(n.midiPitch == 80 for n in ns)]
    assert p80Starts == [24], f"7-cluster over-subscribed beat domino-shifted Beat 1 downbeat: {chGhost}"


def test_rc05_six_note_late_onset_sextuplet_aligns_without_leading_rest_or_slot5_crush() -> None:
    bts = [0.0, 0.5, 1.0]
    fracs = [0.20, 0.34, 0.48, 0.62, 0.77, 0.91]
    clusters = [
        [(f * 0.5, f * 0.5 + 0.07, _n("piano_rh", 70 + k, f * 0.5, f * 0.5 + 0.07), int(round(f * 24)), int(round(f * 24)) + 4, "1/24")]
        for k, f in enumerate(fracs)
    ]
    aligned = _alignEqualCardinalityBeatClusters(clusters, ["1/24", "1/24"], bts, tempoBpm=120.0)
    starts = [cl[0][3] for cl in aligned]
    assert starts == [0, 4, 8, 12, 16, 20], f"6-note late-onset sextuplet dead-zone left starts={starts}"

    # Running stream played slightly ahead of beat (downbeat at bp=0.94, followed by slots 1..5 at 1.17..1.94):
    # MUST NOT left-align 1.17 onto div 24 and overwrite the existing downbeat!
    bts3 = [0.0, 0.5, 1.0, 1.5]
    earlyStreamFracs = [0.94, 1.17, 1.33, 1.50, 1.67, 1.83, 1.95]
    earlyClusters = [
        [(f * 0.5, f * 0.5 + 0.06, _n("piano_rh", 80 + k, f * 0.5, f * 0.5 + 0.06), int(round(f * 24)), int(round(f * 24)) + 4, "1/24")]
        for k, f in enumerate(earlyStreamFracs)
    ]
    alignedEarly = _alignEqualCardinalityBeatClusters(earlyClusters, ["1/24", "1/24", "1/24"], bts3, tempoBpm=120.0)
    assert alignedEarly[1][0][3] > 24, f"Early running stream slot 1 wrongly left-aligned onto occupied beat downbeat 24: {[c[0][3] for c in alignedEarly]}"


def test_rc06_rubato_4vs6_polyrhythm_resists_cross_hand_sextuplet_hijack() -> None:
    bts = [k * 0.5 for k in range(5)]
    notes: list[NoteEvent] = []
    for bi in range(4):
        for k in range(6):
            on = (bi + k / 6.0) * 0.5
            notes.append(_n("piano_rh", 72 + k, on, on + 0.07, 86))
        lhFracs = (0.00, 0.375, 0.525, 0.707) if bi == 1 else ((0.00, 0.31, 0.51, 0.70) if bi == 0 else (0.00, 0.28, 0.52, 0.76))
        for k, f in enumerate(lhFracs):
            on = (bi + f) * 0.5
            notes.append(_n("piano_lh", 45 + k, on, on + 0.11, 84))
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, beatTimesSec=bts, notes=notes)
    q, _ = quantizeGraphDp(g)
    lhGrids = {s.gridName for s in q.quantizedSlots if s.instrumentId == "piano_lh"}
    assert lhGrids == {"1/16"}, f"Rubato 4-vs-6 polyrhythm LH was hijacked by RH 1/24 sync: {lhGrids}"


def test_rc08_motor_lock_releases_on_sparse_cadence_ritardando() -> None:
    # Motor-locked 6-attacks/beat for beats 0..7 (tau=25 frames at 50Hz => 0.50s/beat),
    # decelerating into a sparser 3-attack cadence beat at f=231 (1.24*tau, recentCnt>=3 so motorLocked=True!)
    # followed by cadence anchor at f=258. Without density-drop release, subPen penalizes f=231 onto f=224.
    nDp = 290
    obs = np.full(nDp, -0.4, dtype=np.float64)
    segDb = np.zeros(nDp * 2, dtype=np.float64)
    cum = np.zeros(nDp + 1, dtype=np.int32)
    tau50 = np.full(nDp, 25.0, dtype=np.float64)

    motorBeats = [k * 25 for k in range(8)]
    cadenceBeats = [200, 231, 258]
    for idx, f in enumerate(motorBeats + cadenceBeats):
        obs[f] = 2.0
        if idx % 4 == 0:
            segDb[2 * f] = 2.6
    for f in motorBeats:
        for s in range(6):
            pos = min(nDp - 1, f + int(round(s * 25.0 / 6.0)))
            cum[pos + 1 :] += 1
    for pos in (200, 208):
        cum[pos + 1 :] += 1
    for f in (231, 258):
        cum[f + 1 :] += 1
    obs[224] = 1.75

    frames = _solve4stateBarPhaseDp(
        obs, tau50, segDb, tightness=28.0, downbeatWeight=0.85, beatsPerBar=4, clusterCumCounts=cum,
    )
    assert 231 in frames, f"Motor-lock refused to release on sparse cadence ritardando (missed f=231): {frames}"


def test_rc11b_rapid_running_stream_arpeggiation_not_promoted_to_rolled_chord() -> None:
    spb = 0.48
    bts = [k * spb for k in range(9)]
    notes: list[NoteEvent] = []
    # Bar 1-2: continuous 6:4 running RH accompaniment where Beat 3 rises G3->C4->B4 (span=16 > 12)
    # at slightly quickened running IOI (0.068s vs bar median 0.080s) under sustain pedal!
    for bi in range(8):
        tB = bi * spb
        if bi == 2:
            pitches = [55, 60, 71, 64, 67, 72]
            offsets = [0.000, 0.058, 0.116, 0.260, 0.340, 0.420]
        else:
            pitches = [57, 64, 60, 69, 64, 72]
            offsets = [k * (spb / 6.0) for k in range(6)]
        for p, off in zip(pitches, offsets):
            notes.append(_n("piano_rh", p, tB + off, tB + off + 0.09, 82))
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=8 * spb,
        tempoBpm=60.0 / spb,
        beatTimesSec=bts,
        downbeatBeatIndices=[0, 4, 8],
        notes=notes,
        pedals=[PedalEvent(ccNumber=64, startSec=0.0, endSec=4.0)],
    )
    _, orns = promoteHigherOrderOrnaments(g)
    arps = [o for o in orns if o.ornamentType == "arpeggiate"]
    assert arps == [], f"Continuous running sextuplet arpeggiation falsely promoted to <arpeggiate/>: {arps}"

    # Counter-test: 4 consecutive wide 3-stage rolled chords across 1 bar (12 stages, bimodal 0.04s / 0.40s IOIs)
    # MUST ALL still promote to <arpeggiate/> (p75=0.40s distinguishes bimodal rolls from uniform running streams!).
    rollNotes: list[NoteEvent] = []
    for bi in range(4):
        tB = bi * spb
        rollNotes.append(_n("piano_lh", 36 + bi * 2, tB, tB + 0.06, 86))
        rollNotes.append(_n("piano_lh", 43 + bi * 2, tB + 0.035, tB + 0.095, 86))
        rollNotes.append(_n("piano_lh", 52 + bi * 2, tB + 0.075, tB + 0.140, 90))
    gRolls = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4 * spb + 0.5,
        tempoBpm=60.0 / spb,
        beatTimesSec=bts[:5],
        downbeatBeatIndices=[0, 4],
        notes=rollNotes,
        pedals=[PedalEvent(ccNumber=64, startSec=0.0, endSec=2.5)],
    )
    _, rollOrns = promoteHigherOrderOrnaments(gRolls)
    rollArps = [o for o in rollOrns if o.ornamentType == "arpeggiate"]
    assert len(rollArps) == 4, f"Bimodal 4-chord rolled bar lost arpeggiates (expected 4, got {len(rollArps)}): {rollArps}"
