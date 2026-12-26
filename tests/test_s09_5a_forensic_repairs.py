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
from engine.Config import ConductorConfig, CQTConfig, loadPreset
from engine.coupled.TranskunCacheBridge import _mergeSegmentNotes
from engine.dna.DNABridge import DNAHarmonicJudgment, _canApplyTripleDelete
from engine.neural.transkun.Data import Note
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.ropetree.SliceCandidateProposer import _proposeHybridSliceCandidates
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent, QuantizedSlot, RopeSlice
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.spectral.NeuralPiano import RawPianoNote
from engine.spectral.PianoHandSplitter import splitPianoHandsDp
from engine.structure.BeatDPTracker import _isBassSnapNote
from engine.structure.BeatTracker import _trimTailApplauseGlitches
from engine.structure.OnsetEnvelopes import _tagBassClusters
from tests._audio_helpers import SR, synthesizeHarmonicTone


def test_fix02_applause_trim_and_eof_clamp() -> None:
    """FIX-02: Tail applause glitch +4.6s after cadence is stripped, valid long coda survives, EOF snaps cleanly."""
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
    # Post-cadence applause glitch +4.62s after final note end (29.5 + 4.62 = 34.12s)
    notesWithGlitch = notes + [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=76,
            onsetSec=34.12,
            offsetSec=34.20,
            velocity=42,
            source="neural_piano",
        )
    ]
    cleaned = _trimTailApplauseGlitches(notesWithGlitch, strictGap=True)
    assert len(cleaned) == 30, f"Expected 30 notes after stripping applause glitch, got {len(cleaned)}"
    assert all(n.onsetSec < 30.0 for n in cleaned), "Applause glitch past 30s survived trim"

    # Negative check: genuine sustained coda note (1.5s) after a Grand Pause MUST survive
    notesWithCoda = notes + [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=72,
            onsetSec=32.5,
            offsetSec=34.0,
            velocity=78,
            source="neural_piano",
        )
    ]
    keptCoda = _trimTailApplauseGlitches(notesWithCoda, strictGap=True)
    assert len(keptCoda) == 31, f"Genuine 1.5s coda note was falsely trimmed: len={len(keptCoda)}"

    # EOF _snapBeatPosToGrid clamp: beatPos past end of last beat clamps to exact barline (<= len*24)
    beatGrids = ["1/16"] * 8  # 2 bars of 4/4 -> max div = 192
    absDiv, _ = _snapBeatPosToGrid(9.75, beatGrids)
    assert absDiv == 192, f"Expected EOF clamp to 192, got {absDiv}"


def test_fix03a_pedal_8s_stitching_no_shatter_no_stub_force_close() -> None:
    """FIX-03a: CC67/CC64 coalesce smoothly across normal 3-segment 8s seams (0.0 -> 8.0 -> 16.0)."""
    eventsByType: dict[int, list[Note]] = defaultdict(list)

    # Seg 0 (beginTime=0.0): unclosed CC67 stub (0.22..8.00, hasOffset=False) + open CC64 (6.00..8.00)
    seg0 = [
        Note(start=0.22, end=8.00, pitch=-67, velocity=100, hasOnset=True, hasOffset=False),
        Note(start=6.00, end=8.00, pitch=-64, velocity=100, hasOnset=True, hasOffset=False),
    ]
    _mergeSegmentNotes(eventsByType, seg0, beginTime=0.0)

    # Seg 1 (beginTime=8.0): fresh CC67 9.16..16.00 (gap > 0.08s leaves Seg 0 stub unclosed!); CC64 continues 8.00..16.00
    seg1 = [
        Note(start=1.16, end=8.00, pitch=-67, velocity=100, hasOnset=True, hasOffset=False),
        Note(start=0.00, end=8.00, pitch=-64, velocity=100, hasOnset=False, hasOffset=False),
    ]
    _mergeSegmentNotes(eventsByType, seg1, beginTime=8.0)

    # Seg 2 (beginTime=16.0): CC67 closes at 22.00; CC64 closes at 18.50 -> exact 3-segment seam stitching!
    seg2 = [
        Note(start=0.00, end=6.00, pitch=-67, velocity=100, hasOnset=False, hasOffset=True),
        Note(start=0.00, end=2.50, pitch=-64, velocity=100, hasOnset=False, hasOffset=True),
    ]
    _mergeSegmentNotes(eventsByType, seg2, beginTime=16.0)

    kept67 = [e for e in eventsByType[-67] if e.hasOffset]
    assert len(kept67) == 1, f"Expected 1 stitched CC67 span across 8s/16s seams, got {kept67}"
    assert abs(kept67[0].start - 9.16) < 1e-6 and abs(kept67[0].end - 22.00) < 1e-6, (
        f"Unexpected CC67 span: [{kept67[0].start}, {kept67[0].end}]"
    )
    assert kept67[0].end > kept67[0].start, "CC67 span has non-positive duration"

    kept64 = [e for e in eventsByType[-64] if e.hasOffset]
    assert len(kept64) == 1, f"Expected 1 stitched CC64 span across 0->8->16s, got {kept64}"
    assert abs(kept64[0].start - 6.00) < 1e-6 and abs(kept64[0].end - 18.50) < 1e-6, (
        f"Unexpected CC64 span: [{kept64[0].start}, {kept64[0].end}]"
    )
    assert kept64[0].end > kept64[0].start, "CC64 span has non-positive duration"


def test_fix06_p_onset_pruning_thresholds_safe() -> None:
    """FIX-06: With real CQTConfig & non-zero CQT, P_onset=0.55 survives while true ghost P_onset=0.15 IS pruned."""
    preset = loadPreset("solo_piano")
    cqtCfg = CQTConfig()

    # Build genuine non-zero CQT with real energy at valid pitch E5 (76) and vacuum at ghost pitch C7 (96)
    sigValid = synthesizeHarmonicTone(76, durationSec=2.0, sr=SR, amplitude=0.25)
    vObsReal = computePhaseInvariantCqt(sigValid, cqtCfg).astype(np.float32)
    assert float(np.max(vObsReal)) > 1.0, "Synthetic CQT slice must contain real non-zero spectral energy"

    # Retain case: calibrated neural note with P_onset=0.55 MUST NOT trigger low_conf_prune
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
    slRetain = RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=1, startSec=0.0, endSec=2.0, notes=[nMid])
    candsRetain = _proposeHybridSliceCandidates(
        sliceObj=slRetain,
        preset=preset,
        adaptedPrior=OrchestrationPrior(presetName=preset.name),
        vObsSlice=vObsReal,
        cqtCfg=cqtCfg,
        hotDb=None,
    )
    assert all(name != "low_conf_prune" for name, _ in candsRetain), (
        f"Valid P_onset=0.55 note falsely triggered low_conf_prune: {[n for n, _ in candsRetain]}"
    )

    # Negative prune control: 7 valid notes + 1 low-conf ghost (conf=0.15, vel=30, dur=0.04s) MUST emit low_conf_prune
    validNotes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=76,
            onsetSec=0.10 + k * 0.22,
            offsetSec=0.28 + k * 0.22,
            velocity=82,
            rawVelocity=82,
            confidence=0.92,
            source="neural_piano",
        )
        for k in range(7)
    ]
    nGhost = NoteEvent(
        instrumentId="piano_rh",
        midiPitch=96,
        onsetSec=0.80,
        offsetSec=0.84,
        velocity=30,
        rawVelocity=30,
        confidence=0.15,
        source="neural_piano",
    )
    slGhost = RopeSlice(
        sliceIndex=0, startMeasure=1, endMeasure=1, startSec=0.0, endSec=2.0, notes=validNotes + [nGhost]
    )
    candsGhost = dict(
        _proposeHybridSliceCandidates(
            sliceObj=slGhost,
            preset=preset,
            adaptedPrior=OrchestrationPrior(presetName=preset.name),
            vObsSlice=vObsReal,
            cqtCfg=cqtCfg,
            hotDb=None,
        )
    )
    assert "low_conf_prune" in candsGhost, f"True ghost (conf=0.15) failed to trigger low_conf_prune: {list(candsGhost)}"
    prunedNotes = candsGhost["low_conf_prune"]
    assert len(prunedNotes) == 7 and all(n.midiPitch == 76 for n in prunedNotes), (
        f"Expected ghost 96 pruned and 7 valid notes retained, got {[n.midiPitch for n in prunedNotes]}"
    )

    j = DNAHarmonicJudgment(
        anomalyType="spurious",
        measureNumber=5,
        noteIndex=0,
        midiPitch=76,
        verdict="delete",
        anchorSupportsAction=True,
    )
    assert _canApplyTripleDelete(j, nMid, {"h1_support": 0.01, "deficit_db": -12.0}) is False
    jGhost = j.model_copy(update={"midiPitch": nGhost.midiPitch})
    assert _canApplyTripleDelete(jGhost, nGhost, {"h1_support": 0.01, "deficit_db": -12.0}) is True


def test_fix07_bass_anchor_decoupling_and_bar4_rolled_chord() -> None:
    """FIX-07: High-treble piano_lh (>72) is decoupled from bass anchor; slow rolled [C2,G3,C4,E4] keeps G3 in RH."""
    trebleLh = NoteEvent(
        instrumentId="piano_lh", midiPitch=76, onsetSec=1.0, offsetSec=1.2, velocity=80, source="neural_piano"
    )
    trueBassLh = NoteEvent(
        instrumentId="piano_lh", midiPitch=48, onsetSec=2.0, offsetSec=2.2, velocity=80, source="neural_piano"
    )
    flags, _ = _tagBassClusters([(1.0, [trebleLh]), (2.0, [trueBassLh])])
    assert flags == [False, True], f"Unexpected bass cluster flags: {flags}"
    assert _isBassSnapNote(trebleLh) is False and _isBassSnapNote(trueBassLh) is True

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
    bar4Hands = {n.midiPitch: n.instrumentId for n in split if n.onsetSec >= 0.99}
    assert bar4Hands == {36: "piano_lh", 55: "piano_rh", 60: "piano_rh", 64: "piano_rh"}, (
        f"Unexpected Bar 4 rolled-chord hand split: {bar4Hands}"
    )


def test_fix08_pedaled_lh_metric_fill_preserves_a7_and_unpedaled_cap() -> None:
    """FIX-08: Pedaled 2-note LH chords fill metric slots with 0 fake staccato & 0 NoteEvent mutation; unpedaled stays capped."""
    bts = [k * 0.5 for k in range(8)]
    notes = [
        # Bar 1 Beat 1: pedaled 2-note LH chord (A1+E2, 60ms raw) under sustain [0.0..1.95s]
        NoteEvent(
            instrumentId="piano_lh", midiPitch=33, onsetSec=0.00, offsetSec=0.06,
            rawDurationSec=0.06, velocity=80, source="neural_piano",
        ),
        NoteEvent(
            instrumentId="piano_lh", midiPitch=40, onsetSec=0.00, offsetSec=0.06,
            rawDurationSec=0.06, velocity=80, source="neural_piano",
        ),
        # Bar 1 Beat 3: pedaled 2-note LH half-note chord (A2+E3, 80ms raw)
        NoteEvent(
            instrumentId="piano_lh", midiPitch=45, onsetSec=1.00, offsetSec=1.08,
            rawDurationSec=0.08, velocity=82, source="neural_piano",
        ),
        NoteEvent(
            instrumentId="piano_lh", midiPitch=52, onsetSec=1.00, offsetSec=1.08,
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
    origOffsets = [(n.offsetSec, n.rawDurationSec) for n in notes]
    pedals = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=1.95)]
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, beatTimesSec=bts, notes=notes, pedals=pedals
    )
    gq, _ = quantizeGraphDp(g, cfg=ConductorConfig())

    # Strict A7 invariant: NoteEvent.offsetSec and rawDurationSec are NEVER mutated for any note
    assert [(n.offsetSec, n.rawDurationSec) for n in gq.notes] == origOffsets, "A7 NoteEvent timing mutated!"

    byStart: dict[int, list[QuantizedSlot]] = defaultdict(list)
    for sl in gq.quantizedSlots:
        byStart[sl.startDiv].append(sl)

    assert len(byStart[0]) == 2 and len(byStart[48]) == 2, (
        f"Expected 2-note LH chords at startDiv 0 & 48, got { {k: len(v) for k, v in byStart.items()} }"
    )
    for divStart in (0, 48):
        for sl in byStart[divStart]:
            assert (sl.endDiv - sl.startDiv) == 48 and sl.articulation == "none", (
                f"Pedaled LH chord tone @{divStart} failed metric fill: {sl}"
            )
    assert len(byStart[96]) == 1 and (byStart[96][0].endDiv - byStart[96][0].startDiv) == 24 and byStart[96][0].articulation == "staccato", (
        f"Unpedaled Bar 2 Beat 1 should use Gould staccato quarter conservation (not sustained non-staccato): {byStart[96]}"
    )


def _assertLateBeatLeftAlignZeroLoss() -> None:
    absDivBar1, _ = _snapBeatPosToGrid(3.96, ["1/24"] * 8, beatsPerMeasure=4.0, isRunNote=True)
    assert absDivBar1 == 96, f"Expected Bar 2 Beat 1 @96, got {absDivBar1}"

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
    lateSlots = sorted(gqLate.quantizedSlots, key=lambda s: s.startDiv)
    assert len(lateSlots) == len(lateBeatNotes), (
        f"Note drop in lateBeatNotes: expected {len(lateBeatNotes)}, got {len(lateSlots)}"
    )
    assert lateSlots[0].startDiv == 0, f"Expected left-aligned startDiv == 0, got {[s.startDiv for s in lateSlots]}"
    assert len({s.startDiv for s in lateSlots}) == len(lateBeatNotes), (
        f"Slot onset collision detected in left-aligned run: {[s.startDiv for s in lateSlots]}"
    )
    assert all(s.endDiv > s.startDiv for s in lateSlots), f"Non-positive slot duration: {lateSlots}"
    assert all(lateSlots[k].endDiv <= lateSlots[k + 1].startDiv for k in range(len(lateSlots) - 1)), (
        f"Slot overlap detected in left-aligned run: {[(s.startDiv, s.endDiv) for s in lateSlots]}"
    )


def test_fix09_cluster_density_anti32nd_and_beat1_wraparound() -> None:
    """FIX-09: Chord notes don't vote 1/32, stretched sextuplet beat resists 1/32, and Beat-1 @0 stays zero-loss."""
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
    _, _, _, gridInf, (nCnt, _, polyRatio) = _computeBarThematicFeatures(chordBar, beatsPerBar=4)
    assert gridInf == "1/16" and nCnt == 32 and abs(polyRatio - 8.0) < 1e-6, (
        f"Unexpected chord-bar thematic features: grid={gridInf}, nCnt={nCnt}, polyRatio={polyRatio}"
    )

    # 2. GridViterbiDP: 4-beat bar in 1/24 consensus where Beat 2 is rubato-stretched 1.36x with 8 attacks -> stays 1/24!
    bts = [0.0, 0.50, 1.18, 1.68, 2.18]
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
    assert grids == ["1/24", "1/24", "1/24", "1/24"], f"Expected all-1/24 bar grids, got {grids}"

    # 3. Beat-1 early barline wraparound (+0.045) & 5-attack left-alignment: zero note drop & zero overlap!
    _assertLateBeatLeftAlignZeroLoss()
