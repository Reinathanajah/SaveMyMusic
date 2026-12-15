"""
S09.5A Deterministic Unit Verification (FIX-02, FIX-03a, FIX-06, FIX-07, FIX-08, FIX-09).
Zero mocks; verifies exact mathematical & architectural invariants of Half-1 forensic repairs.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from engine.conductor.GridViterbiDP import _snapBeatPosToGrid, selectOptimalBeatGridsDp
from engine.conductor.PopulisConsensus import _computeBarThematicFeatures
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import ConductorConfig, loadPreset
from engine.coupled.TranskunCacheBridge import _mergeSegmentNotes
from engine.dna.DNABridge import DNAHarmonicJudgment, _canApplyTripleDelete
from engine.neural.transkun.Data import Note
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.ropetree.SliceCandidateProposer import _proposeHybridSliceCandidates
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent, RopeSlice
from engine.spectral.NeuralPiano import RawPianoNote
from engine.spectral.PianoHandSplitter import splitPianoHandsDp
from engine.structure.BeatDPTracker import _isBassSnapNote
from engine.structure.BeatTracker import _trimTailApplauseGlitches
from engine.structure.OnsetEnvelopes import _tagBassClusters


def test_fix02_applause_trim_and_eof_clamp() -> None:
    """FIX-02: Tail applause glitch +4.6s after cadence is stripped and EOF snap never leaks a ghost bar."""
    notes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=60 + (k % 12),
            onsetSec=float(k) * 1.0,
            offsetSec=float(k) * 1.0 + 0.5,
            velocity=80,
            source="neural_piano",
        )
        for k in range(30)
    ]
    # Add post-cadence applause glitch +4.62s after final note end (29.5 + 4.62 = 34.12s)
    notes.append(
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=76,
            onsetSec=34.12,
            offsetSec=34.20,
            velocity=42,
            source="neural_piano",
        )
    )
    cleaned = _trimTailApplauseGlitches(notes, strictGap=True)
    assert len(cleaned) == 30
    assert all(n.onsetSec < 30.0 for n in cleaned)

    # EOF _snapBeatPosToGrid clamp: beatPos past end of last beat clamps to exact barline (<= len*24)
    beatGrids = ["1/16"] * 8  # 2 bars of 4/4 -> max div = 192
    absDiv, _ = _snapBeatPosToGrid(9.75, beatGrids)
    assert absDiv == 192


def test_fix03a_pedal_8s_stitching_no_shatter_no_stub_force_close() -> None:
    """FIX-03a: CC67/CC64 (ev.pitch < 0) coalesce smoothly across 8s seams and drop unclosed stubs."""
    eventsByType: dict[int, list[Note]] = defaultdict(list)

    # Seg 0: unclosed CC67 stub (0.22..8.00, hasOffset=False)
    seg0 = [Note(start=0.22, end=8.00, pitch=-67, velocity=100, hasOnset=True, hasOffset=False)]
    _mergeSegmentNotes(eventsByType, seg0, beginTime=0.0)

    # Seg 1: fresh CC67 starts at 9.16..9.35 (gap > 0.08s after 8.00) -> MUST NOT force-close stub!
    seg1 = [Note(start=1.16, end=1.35, pitch=-67, velocity=100, hasOnset=True, hasOffset=True)]
    _mergeSegmentNotes(eventsByType, seg1, beginTime=8.0)

    # Seg 2: overlapping/adjacent CC67 at 9.35..22.00 -> MUST coalesce into 1 single span (9.16..22.00)!
    seg2 = [Note(start=1.35, end=14.00, pitch=-67, velocity=100, hasOnset=True, hasOffset=True)]
    _mergeSegmentNotes(eventsByType, seg2, beginTime=8.0)

    # Post-filter (exact ModelTransformer:847 logic: keep only hasOffset=True)
    kept = [e for e in eventsByType[-67] if e.hasOffset]
    assert len(kept) == 1
    assert abs(kept[0].start - 9.16) < 1e-6
    assert abs(kept[0].end - 22.00) < 1e-6


def test_fix06_p_onset_pruning_thresholds_safe() -> None:
    """FIX-06: Calibrated neural notes with P_onset=0.55 are no longer pruned by SliceCandidateProposer or DNABridge."""
    preset = loadPreset("solo_piano")
    nMid = NoteEvent(
        instrumentId="piano_rh",
        midiPitch=76,
        onsetSec=1.0,
        offsetSec=1.045,
        velocity=38,
        rawVelocity=38,
        confidence=0.55,
        source="neural_piano",
    )
    sl = RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=1, startSec=0.0, endSec=2.0, notes=[nMid])
    cands = _proposeHybridSliceCandidates(
        sliceObj=sl,
        preset=preset,
        adaptedPrior=OrchestrationPrior(presetName=preset.name),
        vObsSlice=np.zeros((264, 10), dtype=np.float32),
        wSustain=np.zeros((264, 1), dtype=np.float32),
        keys=[("piano_rh", 76)],
        cqtCfg=None,  # type: ignore[arg-type]
        hotDb=None,
    )
    assert all(name != "low_conf_prune" for name, _ in cands)

    j = DNAHarmonicJudgment(
        anomalyType="spurious",
        measureNumber=5,
        noteIndex=0,
        midiPitch=76,
        verdict="delete",
        anchorSupportsAction=True,
    )
    assert _canApplyTripleDelete(j, nMid, {"h1_support": 0.01, "deficit_db": -12.0}) is False


def test_fix07_bass_anchor_decoupling_and_bar4_rolled_chord() -> None:
    """FIX-07: High-treble piano_lh (>72) is decoupled from bass anchor; slow rolled [C2,G3,C4,E4] keeps G3 in RH."""
    trebleLh = NoteEvent(
        instrumentId="piano_lh", midiPitch=76, onsetSec=1.0, offsetSec=1.2, velocity=80, source="neural_piano"
    )
    trueBassLh = NoteEvent(
        instrumentId="piano_lh", midiPitch=48, onsetSec=2.0, offsetSec=2.2, velocity=80, source="neural_piano"
    )
    flags, _ = _tagBassClusters([(1.0, [trebleLh]), (2.0, [trueBassLh])])
    assert flags == [False, True]
    assert _isBassSnapNote(trebleLh) is False
    assert _isBassSnapNote(trueBassLh) is True

    # Slow rolled Bar 4 chord [C2(36), G3(55), C4(60), E4(64)] spread across 39.1 ms after >0.25s gap
    raw = [
        RawPianoNote(midiPitch=33, onsetSec=0.000, offsetSec=0.800, velocity=65, confidence=0.95),
        RawPianoNote(midiPitch=64, onsetSec=0.002, offsetSec=0.800, velocity=68, confidence=0.95),
        RawPianoNote(midiPitch=36, onsetSec=1.000, offsetSec=1.900, velocity=64, confidence=0.95),
        RawPianoNote(midiPitch=55, onsetSec=1.015, offsetSec=1.900, velocity=62, confidence=0.95),
        RawPianoNote(midiPitch=60, onsetSec=1.028, offsetSec=1.900, velocity=66, confidence=0.95),
        RawPianoNote(midiPitch=64, onsetSec=1.039, offsetSec=1.900, velocity=68, confidence=0.95),
    ]
    split = splitPianoHandsDp(raw)
    bar4G3 = [n for n in split if n.midiPitch == 55][0]
    bar4C2 = [n for n in split if n.midiPitch == 36][0]
    assert bar4C2.instrumentId == "piano_lh"
    assert bar4G3.instrumentId == "piano_rh"


def test_fix08_pedaled_lh_metric_fill_preserves_a7_and_unpedaled_cap() -> None:
    """FIX-08: Pedaled LH chord fills metric slot with 0 fake staccato & 0 NoteEvent mutation; unpedaled stays capped."""
    bts = [k * 0.5 for k in range(8)]
    notes = [
        # Bar 1 Beat 1: pedaled short finger-tap LH chord (60ms raw) under sustain [0.0..1.95s]
        NoteEvent(
            instrumentId="piano_lh", midiPitch=33, onsetSec=0.00, offsetSec=0.06,
            rawDurationSec=0.06, velocity=80, source="neural_piano",
        ),
        # Bar 1 Beat 3: pedaled half-note chord at 1.00s (80ms raw)
        NoteEvent(
            instrumentId="piano_lh", midiPitch=45, onsetSec=1.00, offsetSec=1.08,
            rawDurationSec=0.08, velocity=82, source="neural_piano",
        ),
        # Bar 2 Beat 1: unpedaled crisp 70ms strike -> MUST remain capped <= 12 divs!
        NoteEvent(
            instrumentId="piano_lh", midiPitch=40, onsetSec=2.00, offsetSec=2.07,
            rawDurationSec=0.07, velocity=80, source="neural_piano",
        ),
        NoteEvent(
            instrumentId="piano_lh", midiPitch=45, onsetSec=2.50, offsetSec=2.95,
            rawDurationSec=0.45, velocity=80, source="neural_piano",
        ),
    ]
    pedals = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=1.95)]
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, beatTimesSec=bts, notes=notes, pedals=pedals
    )
    gq, _ = quantizeGraphDp(g, cfg=ConductorConfig())

    # Strict A7 invariant: NoteEvent.offsetSec and rawDurationSec are NEVER mutated
    assert abs(gq.notes[0].offsetSec - 0.06) < 1e-6
    assert abs((gq.notes[0].rawDurationSec or 0.0) - 0.06) < 1e-6

    byStart = {s.startDiv: s for s in gq.quantizedSlots}
    # Pedaled Bar 1 Beats 1-2 & 3-4 fill exact 48-div half notes with ZERO fake staccato!
    assert (byStart[0].endDiv - byStart[0].startDiv) == 48
    assert byStart[0].articulation == "none"
    assert (byStart[48].endDiv - byStart[48].startDiv) == 48
    assert byStart[48].articulation == "none"
    # Unpedaled Bar 2 Beat 1 remains strictly capped <= 12 divs
    assert (byStart[96].endDiv - byStart[96].startDiv) <= 12


def test_fix09_cluster_density_anti32nd_and_beat1_wraparound() -> None:
    """FIX-09: Chord notes don't vote 1/32, stretched sextuplet beat resists 1/32, and Beat-1 @0 stays filled."""
    # 1. Populis cluster density: 4 heavy 8-note chords in 4/4 (32 raw notes, 4 clusters) MUST NOT vote 1/32!
    chordBar = [
        NoteEvent(
            instrumentId="piano_lh",
            midiPitch=36 + j * 4,
            onsetSec=float(b) * 0.5,
            offsetSec=float(b) * 0.5 + 0.4,
            velocity=80,
            source="neural_piano",
        )
        for b in range(4)
        for j in range(8)
    ]
    _, _, _, gridInf, _ = _computeBarThematicFeatures(chordBar, beatsPerBar=4)
    assert gridInf == "1/16"

    # 2. GridViterbiDP: 4-beat bar in 1/24 consensus where Beat 2 is rubato-stretched 1.35x with 8 attacks -> stays 1/24!
    bts = [0.0, 0.50, 1.18, 1.68, 2.18]  # Beat 1 (idx 1) duration = 0.68s = 1.36x medianSpb (0.50s)
    notes: list[NoteEvent] = []
    for bIdx, nAtt in [(0, 6), (1, 8), (2, 6), (3, 6)]:
        t0, t1 = bts[bIdx], bts[bIdx + 1]
        for k in range(nAtt):
            on = t0 + (t1 - t0) * (k / float(nAtt))
            notes.append(
                NoteEvent(
                    instrumentId="piano_rh",
                    midiPitch=72 + ((k + bIdx) % 6),
                    onsetSec=on,
                    offsetSec=on + 0.06,
                    rawDurationSec=0.06,
                    velocity=80,
                    source="neural_piano",
                )
            )
    grids = selectOptimalBeatGridsDp(
        notes, tempoBpm=120.0, totalBeats=4, beatTimesSec=bts, populisPreferredGrids={1: "1/24"}
    )
    assert grids[1] == "1/24"

    # 3. Beat-1 early barline wraparound (+0.045) & 5-attack left-alignment eliminates empty @0 rest
    absDivBar1, _ = _snapBeatPosToGrid(3.96, ["1/24"] * 8, beatsPerMeasure=4.0, isRunNote=True)
    assert absDivBar1 == 96  # Exact Bar 2 Beat 1 @0!

    lateBeatNotes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=72 + k,
            onsetSec=0.50 * (0.14 + k * 0.165),
            offsetSec=0.50 * (0.14 + k * 0.165) + 0.06,
            rawDurationSec=0.06,
            velocity=80,
            source="neural_piano",
        )
        for k in range(5)
    ]
    gLate = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0],
        notes=lateBeatNotes,
        populisPreferredGrids={1: "1/24"},
    )
    gqLate, _ = quantizeGraphDp(gLate, cfg=ConductorConfig())
    assert min(s.startDiv for s in gqLate.quantizedSlots) == 0
