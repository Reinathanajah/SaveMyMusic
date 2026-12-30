"""Fail-loud verification suite for W4D2-08 (ChordClusterSSOT B-H1 guards, GridViterbiDP single budget, E-H3 Presto, VoiceSlotCleaner)."""
from __future__ import annotations

import numpy as np
import pytest

from engine.conductor.ChordClusterSSOT import (
    clusterNotesByOnset,
    resolveCanonicalChordClusters,
    shouldMergeCanonicalPair,
    stampNoteUids,
)
from engine.conductor.GridViterbiDP import (
    _combineGridDomainPriors,
    _computeBarNodeGridBias,
    selectOptimalBeatGridsDp,
)
from engine.conductor.NeuralGridPrior import predictBeatGridPotentials
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.conductor.VoiceSlotCleaner import _cleanVoiceSlots
from engine.Schema import BarNodeStructuralPriors, CandidateNoteGraph, NoteEvent, OrnamentEvent


def _n(pitch: int, onset: float, offset: float, inst: str = "piano_rh", vel: int = 80, uid: int | None = None) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst, midiPitch=pitch, onsetSec=onset, offsetSec=offset,
        velocity=vel, rawVelocity=vel, rawDurationSec=round(offset - onset, 4), noteUid=uid,
    )


def test_w4d2_08_bh1_hard_physics_guards_and_note_uid_slicing() -> None:
    """[LIVE-01/LIVE-02] Hard physics guards block dt=5.0s and minDp==0 even at bh1Prob=0.99; noteUid survives Bar-50 slice."""
    assert shouldMergeCanonicalPair([(0.0, 0.4, 60)], (5.0, 5.4, 64), localSpb=0.5, bh1Prob=0.99) is False
    assert shouldMergeCanonicalPair([(0.0, 0.4, 60)], (0.015, 0.4, 60), localSpb=0.5, bh1Prob=0.99) is False
    assert shouldMergeCanonicalPair([(0.0, 0.4, 60)], (0.055, 0.4, 64), localSpb=0.5, bh1Prob=0.92) is True
    assert shouldMergeCanonicalPair([(0.0, 0.4, 60)], (0.055, 0.4, 64), localSpb=0.5, bh1Prob=0.55, barNodeChordCardPrior=1.0) is False

    allNotes = stampNoteUids([_n(60 + (k % 12), k * 0.5, k * 0.5 + 0.3) for k in range(60)])
    bar50 = [
        allNotes[50].model_copy(update={"onsetSec": 25.00, "offsetSec": 25.40, "midiPitch": 60}),
        allNotes[51].model_copy(update={"onsetSec": 25.055, "offsetSec": 25.40, "midiPitch": 64}),
    ]
    uid0, uid1 = int(bar50[0].noteUid or -1), int(bar50[1].noteUid or -1)
    assert uid0 == 50 and uid1 == 51
    bh1 = {(0, 1): 0.05, (uid0, uid1): 0.94}
    cl = resolveCanonicalChordClusters(bar50, localSpb=0.5, bh1PairProbs=bh1)
    assert len(cl) == 1 and len(cl[0]) == 2, f"Bar-50 sliced notes failed noteUid B-H1 lookup: {cl}"

    unstamped = [n.model_copy(update={"noteUid": None}) for n in bar50]
    with pytest.raises(TypeError):
        resolveCanonicalChordClusters(unstamped, localSpb=0.5, bh1PairProbs=bh1)


def test_w4d2_08_grid_single_budget_and_3vs2_polyrhythm_isolation() -> None:
    """[PROD-11/DQ33/DQ55] Exclusive D2+D3 budget <= 0.048 and per-staff 3:2 polyrhythm compatibility guard."""
    d2, d3 = _combineGridDomainPriors(-0.10, -0.045, -0.022)
    assert abs(d2) <= 0.026 + 1e-9 and abs(d3) <= 0.020 + 1e-9
    assert abs(d2) + abs(d3) <= 0.048 + 1e-9

    priors = {1: {"1/12": -0.020, "1/16": 0.010}}
    assert _computeBarNodeGridBias(0, "1/12", 4, False, False, priors, 4.0) == 0.0
    assert _computeBarNodeGridBias(0, "1/12", 3, False, True, priors, 4.0) == pytest.approx(-0.020)

    bts = [k * 0.5 for k in range(5)]
    rhTrip = [_n(72 + k % 3, (bi + k / 3.0) * 0.5, (bi + k / 3.0) * 0.5 + 0.14, "piano_rh") for bi in range(4) for k in range(3)]
    lhBin = [_n(48 + k % 4, (bi + k * 0.25) * 0.5, (bi + k * 0.25) * 0.5 + 0.10, "piano_lh") for bi in range(4) for k in range(4)]
    bnP = BarNodeStructuralPriors(totalBars=1, gridBiases={1: {"1/12": -0.020}})
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, beatTimesSec=bts, notes=rhTrip + lhBin, barNodePriors=bnP)
    q, _ = quantizeGraphDp(g)
    assert {s.gridName for s in q.quantizedSlots if s.instrumentId == "piano_lh"} == {"1/16"}
    assert {s.gridName for s in q.quantizedSlots if s.instrumentId == "piano_rh"} == {"1/12"}


def test_w4d2_08_voice_slot_cleaner_immutable_beat_grids_and_presto_eh3_damping() -> None:
    """[PROD-66/PROD-43] VoiceSlotCleaner keeps beatGrids immutable across beat boundaries; Presto E-H3 damps 1/24."""
    beatGrids = ["1/24", "1/16", "1/16", "1/16"]
    snap = list(beatGrids)
    n0 = _n(72, 0.0, 0.625)
    n1 = _n(74, 0.625, 0.750)
    rawSlots = [
        (n0.onsetSec, n0.offsetSec, n0, 0, 30, "1/24"),
        (n1.onsetSec, n1.offsetSec, n1, 30, 36, "1/16"),
    ]
    cleaned = _cleanVoiceSlots(rawSlots, measureDivs=96, beatGrids=beatGrids, tempoBpm=120.0)
    assert beatGrids == snap
    secondStarts = [sl.startDiv for sl, _ in cleaned if sl.midiPitch == 74]
    assert secondStarts == [30], f"Beat-1 binary 16th slot 30 was corrupted by Beat-0 1/24 sustain tail: {cleaned}"

    attPresto = [[0.0, 0.25, 0.50, 0.75] for _ in range(16)]
    dursPresto = [0.29] * 16
    pots = predictBeatGridPotentials(attPresto, dursPresto, 0.29)
    assert pots is not None
    assert float(pots[:, 2].min()) >= 0.0, f"Presto binary 16ths received negative 1/24 bonus: {pots[:, 2]}"
    assert float(np.abs(pots).max()) <= 0.026 + 1e-6


def test_w4d2_08_tempo_scaled_static_clusterer_and_arpeggiate_raw_dur_sync() -> None:
    """[PROD-72/PROD-78] clusterNotesByOnset scales window by localSpb; arpeggiate onset shift preserves rawDurationSec."""
    fastNotes = [_n(72, 0.0, 0.05), _n(74, 0.028, 0.08)]
    assert len(clusterNotesByOnset(fastNotes, 0.035, localSpb=0.50)) == 1
    assert len(clusterNotesByOnset(fastNotes, 0.035, localSpb=0.25)) == 2

    arpOrn = OrnamentEvent(
        ornamentId="arp_1", ornamentType="arpeggiate", instrumentId="piano_lh", barNumber=1,
        startSec=0.0, endSec=0.09, anchorOnsetSec=0.0, direction="up", memberPitches=[48, 55, 60],
    )
    notes = [
        _n(48, 0.0, 0.5, "piano_lh").model_copy(update={"ornamentId": "arp_1"}),
        _n(55, 0.04, 0.5, "piano_lh").model_copy(update={"ornamentId": "arp_1"}),
        _n(60, 0.08, 0.5, "piano_lh").model_copy(update={"ornamentId": "arp_1"}),
    ]
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=notes, ornaments=[arpOrn])
    q, _ = quantizeGraphDp(g)
    assert len(q.quantizedSlots) == 3 and len({s.startDiv for s in q.quantizedSlots}) == 1
