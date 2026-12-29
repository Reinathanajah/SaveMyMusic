"""Wave 2 (W2) RED->GREEN multi-regime unit tests: ChordClusterSSOT (BUG-4/RC-A), RC-B cascade, & RC-G microrests."""
from __future__ import annotations

import pytest

from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.conductor.ChordClusterMerger import (
    _findInBeatFreeLeftPackStart,
    _leftPackBeatSuffix,
    _localMedianIoiSec,
    _shouldMergeIntoChord,
)
from engine.conductor.ChordClusterSSOT import (
    assignChordClusterIds,
    clusterNotesByOnset,
    computePreClusteredLocalIoi,
    preClusterOnsetAnchors,
    resolveCanonicalChordClusters,
)
from engine.conductor.ChordSlotHelpers import _groupOnsetClusters
from engine.conductor.ConductorPass import _aggregateOnsetChords
from engine.conductor.GridViterbiDP import extractBeatAttackGrid, selectOptimalBeatGridsDp
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.conductor.VoiceSlotCleaner import _cleanVoiceSlots
from engine.conductor.VoiceSlotFillHelpers import _applyGouldBeatUnitStaccatoPass
from engine.conductor.VoicingVelocityShaper import _flagTopVoiceNotes
from engine.Schema import CandidateNoteGraph, NoteEvent, QuantizedSlot
from engine.spectral.DualBandInterpolator import _clusterChordNotes
from engine.spectral.NeuralPiano import RawPianoNote
from engine.spectral.PianoHandSplitter import _clusterPianoOnsets
from engine.synthesis.ArticulationFSM import _clusterStream


def _note(
    pitch: int,
    onset: float,
    offset: float,
    inst: str = "piano_rh",
    vel: int = 84,
    art: str = "none",
    voice: int = 1,
) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=offset,
        velocity=vel,
        rawVelocity=vel,
        rawDurationSec=max(0.01, offset - onset),
        articulation=art,  # type: ignore[arg-type]
        voice=voice,
        confidence=0.95,
    )


def test_w2_01_rolled_4note_chord_stays_atomic_across_60_120_180_bpm() -> None:
    """[W2-01/RC-A] Rolled 4-note chord (0, 12, 24, 36 ms) at 60/120/180 BPM stays 1 atomic chord (0 shatter)."""
    pitches = (48, 52, 55, 60)
    rollOffsets = (0.000, 0.012, 0.024, 0.036)
    for bpm in (60.0, 120.0, 180.0):
        spb = 60.0 / bpm
        chordStep = 0.5 * spb
        dur = min(0.11, 0.42 * spb)
        notes: list[NoteEvent] = []
        rawSlots = []
        for cIdx in range(4):
            tBase = cIdx * chordStep
            sDiv = cIdx * 12
            for p, dRoll in zip(pitches, rollOffsets):
                t0 = tBase + dRoll
                t1 = t0 + dur
                ne = _note(p, t0, t1, inst="piano_lh", art="staccato")
                notes.append(ne)
                rawSlots.append((t0, t1, ne, sDiv, sDiv + 6, "1/16"))

        anchors = preClusterOnsetAnchors(
            [n.onsetSec for n in notes], [n.midiPitch for n in notes], localSpb=spb
        )
        assert len(anchors) == 4, f"Expected 4 pre-clustered chord anchors at {bpm} BPM, got {len(anchors)}"

        iois = computePreClusteredLocalIoi(
            [n.onsetSec for n in notes], [n.midiPitch for n in notes], localSpb=spb
        )
        assert all(v is not None and v >= 0.85 * chordStep for v in iois), (
            f"Intra-chord 12 ms roll poisoned local IOI at {bpm} BPM: {iois[:6]}"
        )

        canon = resolveCanonicalChordClusters(notes, localSpb=spb)
        assert len(canon) == 4 and all(len(c) == 4 for c in canon), (
            f"Rolled 4-note chord shattered at {bpm} BPM: {[len(c) for c in canon]}"
        )

        grouped = _groupOnsetClusters(rawSlots, beatTimesSec=[k * spb for k in range(4)], spbFallback=spb)
        assert len(grouped) == 4 and all(len(c) == 4 for c in grouped), (
            f"_groupOnsetClusters shattered rolled 4-note chord at {bpm} BPM: {[len(c) for c in grouped]}"
        )

        stamped = assignChordClusterIds(notes, localSpb=spb)
        assert all(n.chordClusterId is None for n in notes), "assignChordClusterIds mutated input notes in-place"
        ids = [n.chordClusterId for n in stamped]
        assert ids == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], f"Unexpected chordClusterIds: {ids}"
        dumped = stamped[0].model_dump()
        assert dumped["chord_cluster_id"] == 0


def test_w2_01_staccato_harmonic_thirds_and_dom7_2nd_merge_while_64_run_stays_separate() -> None:
    """[W2-01/RC-A] Staccato harmonic 3rds & dom7 2nd chords merge; rapid monophonic 6:4 run at 140 BPM stays 6 attacks."""
    spbVol = 60.0 / 132.0
    nA3 = _note(57, 0.227, 0.227 + 0.085, inst="piano_lh", art="staccato")
    nC4 = _note(60, 0.227 + 0.022, 0.227 + 0.107, inst="piano_lh", art="staccato")
    assert _shouldMergeIntoChord(
        [(nA3.onsetSec, nA3.offsetSec, nA3, 12, 18, "1/16")],
        (nC4.onsetSec, nC4.offsetSec, nC4, 12, 18, "1/16"),
        localMedIoi=None,
        localSpb=spbVol,
    ) is True

    stacOct = [_note(63, 0.000, 0.032, inst="piano_lh", art="staccato"), _note(51, 0.034, 0.080, inst="piano_lh", art="staccato")]
    assert len(resolveCanonicalChordClusters(stacOct, localSpb=0.5)) == 1
    simRel = [
        _note(81, 0.000, 0.067, inst="piano_rh"),
        _note(75, 0.032, 0.065, inst="piano_rh"),
        _note(79, 0.104, 0.170, inst="piano_rh"),
        _note(77, 0.208, 0.270, inst="piano_rh"),
    ]
    simCl = resolveCanonicalChordClusters(simRel, localSpb=spbVol)
    assert len(simCl) == 3 and len(simCl[0]) == 2, f"Simultaneously released rolled dyad split under fast IOI: {simCl}"

    dom7 = [
        _note(64, 0.000, 0.100, inst="piano_lh"),
        _note(61, 0.006, 0.106, inst="piano_lh"),
        _note(57, 0.012, 0.112, inst="piano_lh"),
        _note(55, 0.026, 0.126, inst="piano_lh"),
    ]
    dom7Cl = resolveCanonicalChordClusters(dom7, localSpb=spbVol)
    assert len(dom7Cl) == 1 and len(dom7Cl[0]) == 4, (
        f"Dominant-7th chord containing major 2nd (A3-G3) shattered: {[[n.midiPitch for n in c] for c in dom7Cl]}"
    )

    spb140 = 60.0 / 140.0
    slot6 = spb140 / 6.0
    bts140 = [k * spb140 for k in range(5)]
    runNotes: list[NoteEvent] = []
    for bi in range(4):
        for k in range(6):
            t0 = bi * spb140 + k * slot6
            dur = 0.72 * slot6
            runNotes.append(_note(72 + ((bi * 6 + k) % 7), t0, t0 + dur, inst="piano_rh"))
    runCl = resolveCanonicalChordClusters(runNotes, localSpb=spb140)
    assert len(runCl) == 24 and all(len(c) == 1 for c in runCl), (
        f"Anti-Overmerge Guard FAILED: rapid monophonic 6:4 run at 140 BPM merged into {len(runCl)} clusters"
    )
    runGrids = selectOptimalBeatGridsDp(runNotes, tempoBpm=140.0, totalBeats=4, beatTimesSec=bts140)
    assert runGrids == ["1/24", "1/24", "1/24", "1/24"], f"True 6:4 run lost 1/24 grid: {runGrids}"


def test_w2_02_parallel_thirds_octaves_stay_16th_and_triplet_octaves_stay_32() -> None:
    """[W2-02/RC-B] 4x16th thirds (22 ms roll) & octaves (18 ms roll) stay 1/16; 3:2 triplet octaves (18 ms) stay 1/12."""
    for bpm in (120.0, 132.0, 160.0):
        spb = 60.0 / bpm
        bts = [k * spb for k in range(5)]

        thirdNotes: list[NoteEvent] = []
        for bi in range(4):
            for k in range(4):
                t0 = (bi + 0.25 * k) * spb
                pLo = 72 + ((bi + k) % 4)
                thirdNotes.append(_note(pLo, t0, t0 + 0.085, inst="piano_rh", art="staccato"))
                thirdNotes.append(_note(pLo + 4, t0 + 0.022, t0 + 0.107, inst="piano_rh", art="staccato"))
        thirdAtt = extractBeatAttackGrid(thirdNotes, tempoBpm=bpm, totalBeats=4, beatTimesSec=bts)
        assert [len(a) for a in thirdAtt] == [4, 4, 4, 4], f"4x16th thirds at {bpm} BPM split attacks: {thirdAtt}"
        thirdGrids = selectOptimalBeatGridsDp(thirdNotes, tempoBpm=bpm, totalBeats=4, beatTimesSec=bts)
        assert thirdGrids == ["1/16", "1/16", "1/16", "1/16"], (
            f"4x16th parallel thirds (22 ms roll) cascaded to tuplets at {bpm} BPM: {thirdGrids}"
        )

        octNotes: list[NoteEvent] = []
        for bi in range(4):
            for k in range(4):
                t0 = (bi + 0.25 * k) * spb
                pLo = 36 + k
                octNotes.append(_note(pLo, t0, t0 + 0.090, inst="piano_lh"))
                octNotes.append(_note(pLo + 12, t0 + 0.018, t0 + 0.108, inst="piano_lh"))
        octGrids = selectOptimalBeatGridsDp(octNotes, tempoBpm=bpm, totalBeats=4, beatTimesSec=bts)
        assert octGrids == ["1/16", "1/16", "1/16", "1/16"], (
            f"4x16th octaves (18 ms roll) cascaded to tuplets at {bpm} BPM: {octGrids}"
        )

        tripOctNotes: list[NoteEvent] = []
        for bi in range(4):
            for k in range(3):
                t0 = (bi + k / 3.0) * spb
                pLo = 38 + k
                tripOctNotes.append(_note(pLo, t0, t0 + 0.120, inst="piano_lh"))
                tripOctNotes.append(_note(pLo + 12, t0 + 0.018, t0 + 0.138, inst="piano_lh"))
        tripAtt = extractBeatAttackGrid(tripOctNotes, tempoBpm=bpm, totalBeats=4, beatTimesSec=bts)
        assert [len(a) for a in tripAtt] == [3, 3, 3, 3], f"3:2 triplet octaves at {bpm} BPM split attacks: {tripAtt}"
        tripGrids = selectOptimalBeatGridsDp(tripOctNotes, tempoBpm=bpm, totalBeats=4, beatTimesSec=bts)
        assert tripGrids == ["1/12", "1/12", "1/12", "1/12"], (
            f"3:2 triplet octaves (18 ms roll) wrongly flipped away from 1/12 at {bpm} BPM: {tripGrids}"
        )


def test_w2_02_true_4vs3_polyrhythm_zero_cross_hand_leak() -> None:
    """[W2-02/RC-B] True 4-vs-3 polyrhythm (incl. rubato/sparse binary RH over 3:2 LH) has 0 cross-hand 3:2 leak."""
    spb = 60.0 / 132.0
    bts = [k * spb for k in range(5)]
    notes: list[NoteEvent] = []
    rhPatterns = [
        (0.00, 0.25, 0.50, 0.75),
        (0.00, 0.27, 0.73),
        (0.00, 0.50, 0.74),
        (0.00, 0.25, 0.50, 0.75),
    ]
    for bi in range(4):
        for k, f in enumerate(rhPatterns[bi]):
            t0 = (bi + f) * spb
            notes.append(_note(72 + k, t0, t0 + 0.09, inst="piano_rh"))
            notes.append(_note(76 + k, t0 + 0.015, t0 + 0.105, inst="piano_rh"))
        for k in range(3):
            t0 = (bi + k / 3.0) * spb
            notes.append(_note(40 + k, t0, t0 + 0.12, inst="piano_lh"))
            notes.append(_note(52 + k, t0 + 0.016, t0 + 0.136, inst="piano_lh"))
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=4.0 * spb, tempoBpm=132.0, beatTimesSec=bts, notes=notes)
    q, _ = quantizeGraphDp(g)
    rhGrids = {s.gridName for s in q.quantizedSlots if s.instrumentId == "piano_rh"}
    lhGrids = {s.gridName for s in q.quantizedSlots if s.instrumentId == "piano_lh"}
    assert rhGrids == {"1/16"}, f"4-vs-3 polyrhythm leaked LH 3:2 onto RH: {rhGrids}"
    assert lhGrids == {"1/12"}, f"LH 3:2 triplet octaves lost 1/12 in 4-vs-3 polyrhythm: {lhGrids}"


def test_w2_03_left_pack_protects_subbeat_chords_and_gould_staccato_8th_vs_4x16th() -> None:
    """[W2-03/RC-G] _leftPackBeatSuffix preserves sub-beat chords; Gould staccato-8th conserves singletons & keeps 4x16th."""
    ch0 = [_note(57, 0.0, 0.15, inst="piano_lh"), _note(61, 0.0, 0.15, inst="piano_lh")]
    ch12 = [_note(59, 0.25, 0.40, inst="piano_lh"), _note(62, 0.25, 0.40, inst="piano_lh")]
    chords = [(12, 18, "1/24", ch12), (16, 20, "1/24", [_note(64, 0.33, 0.42, inst="piano_lh")]), (20, 24, "1/24", [_note(66, 0.41, 0.48, inst="piano_lh")])]
    assert _findInBeatFreeLeftPackStart(chords, beatStart=0, step=4, endIdx=2) == -1
    snap = list(chords)
    _leftPackBeatSuffix(chords, runStart=0, endIdx=2, step=4, gridName="1/24")
    assert chords[0][0] == snap[0][0] == 12, f"Sub-beat chord @12 was domino-shifted to {chords[0][0]}"

    stac8Slots = [
        (QuantizedSlot(instrumentId="piano_rh", midiPitch=72, startDiv=0, endDiv=3, voice=1, gridName="1/32", articulation="staccato"), 0.00),
        (QuantizedSlot(instrumentId="piano_rh", midiPitch=74, startDiv=12, endDiv=18, voice=1, gridName="1/16", articulation="staccato"), 0.25),
        (QuantizedSlot(instrumentId="piano_rh", midiPitch=76, startDiv=24, endDiv=30, voice=1, gridName="1/16", articulation="staccato"), 0.50),
    ]
    cleaned8 = _applyGouldBeatUnitStaccatoPass(stac8Slots, measureDivs=36, maxTotalDivs=36)
    assert [(sl.startDiv, sl.endDiv, sl.articulation) for sl, _ in cleaned8] == [
        (0, 12, "staccato"),
        (12, 24, "staccato"),
        (24, 36, "staccato"),
    ], f"Gould staccato-8th conservation failed on dur<=6 non-tuplet slots: {cleaned8}"

    four16Slots = [
        (QuantizedSlot(instrumentId="piano_rh", midiPitch=72 + k, startDiv=k * 6, endDiv=(k + 1) * 6, voice=1, gridName="1/16", articulation="staccato"), k * 0.125)
        for k in range(4)
    ]
    cleaned16 = _applyGouldBeatUnitStaccatoPass(four16Slots, measureDivs=48, maxTotalDivs=48)
    assert [(sl.startDiv, sl.endDiv, sl.articulation) for sl, _ in cleaned16] == [
        (0, 6, "staccato"),
        (6, 12, "staccato"),
        (12, 18, "staccato"),
        (18, 24, "staccato"),
    ], f"4x16th consecutive staccato notes were wrongly stretched: {cleaned16}"


def test_w2_01_bh1_pair_probs_hook_deterministic_and_fail_loud_plus_bug4_delegation() -> None:
    """[W2-01/W5B Hook] bh1PairProbs deterministically overrides merge/split, fails loud on invalid prob, & BUG-4 modules delegate."""
    n0 = _note(60, 0.000, 0.150)
    n1 = _note(64, 0.055, 0.205)
    n2 = _note(67, 0.060, 0.210)
    assert len(resolveCanonicalChordClusters([n0, n1, n2], localSpb=0.5)) == 2
    forcedMerge = resolveCanonicalChordClusters([n0, n1, n2], localSpb=0.5, bh1PairProbs={(0, 1): 0.92, (0, 2): 0.88})
    assert len(forcedMerge) == 1 and len(forcedMerge[0]) == 3

    forcedSplit = resolveCanonicalChordClusters(
        [_note(60, 0.000, 0.300), _note(64, 0.008, 0.308)], localSpb=0.5, bh1PairProbs={(0, 1): 0.10}
    )
    assert len(forcedSplit) == 2

    with pytest.raises(ValueError, match="bh1PairProbs"):
        resolveCanonicalChordClusters([n0, n1], localSpb=0.5, bh1PairProbs={(0, 1): float("nan")})
    with pytest.raises(ValueError, match="bh1PairProbs"):
        resolveCanonicalChordClusters([n0, n1], localSpb=0.5, bh1PairProbs={(0, 1): 1.25})
    with pytest.raises(ValueError, match="localSpb"):
        resolveCanonicalChordClusters([n0, n1], localSpb=0.0)

    chordNotes = [_note(60, 0.0, 0.4), _note(64, 0.015, 0.415), _note(67, 0.50, 0.90)]
    assert len(clusterNotesByOnset(chordNotes, windowSec=0.035)) == 2
    assert len(_clusterStream(chordNotes)) == 2
    assert len(_clusterChordNotes(chordNotes)) == 2
    assert len(_aggregateOnsetChords(chordNotes)) == 2
    assert _flagTopVoiceNotes(chordNotes) == [False, True, True]
    assert len(assignDuplicateTailVoices(chordNotes, tempoBpm=120.0)) == 3
    rawP = [
        RawPianoNote(midiPitch=60, onsetSec=0.0, offsetSec=0.4, velocity=84),
        RawPianoNote(midiPitch=64, onsetSec=0.015, offsetSec=0.415, velocity=84),
    ]
    assert len(_clusterPianoOnsets(rawP, 0.035)) == 1
