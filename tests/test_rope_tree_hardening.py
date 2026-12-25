from __future__ import annotations

import pytest

from engine.Config import loadPreset
from engine.ropetree.RopeTree import RopeTree
from engine.Schema import NoteEvent, RopeSlice


def test_fx172_1_flatten_notes_preserves_black_notes_unisons_offsets_and_metadata() -> None:
    """FX172.1: flattenNotes protects real black notes from red notes, preserves voice 1+2 unisons, blocks offset cascade & updates metadata."""
    preset = loadPreset("solo_piano")

    # (a) Real black note MUST NOT be deleted by a nearby advisory red note on same pitch
    redNote = NoteEvent(
        instrumentId="piano_rh", midiPitch=72, onsetSec=1.000, offsetSec=1.500,
        velocity=60, confidence=0.70, voice=1, source="advisory_red_imputation", isAdvisoryRedNote=True,
    )
    blackNote = NoteEvent(
        instrumentId="piano_rh", midiPitch=72, onsetSec=1.015, offsetSec=1.510,
        velocity=100, confidence=0.95, voice=1, source="neural_piano", isAdvisoryRedNote=False,
    )
    # (b) Cross-voice unison (voice=1 + voice=2) MUST NOT be merged into 1 note
    uV1 = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=2.000, offsetSec=2.500, velocity=82, voice=1, source="neural_piano")
    uV2 = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=2.015, offsetSec=2.530, velocity=78, voice=2, source="neural_piano")
    # (c) Cross-slice chain of staggered notes MUST NOT cascade-expand c1.offsetSec beyond origOffset+0.06s (3.26s)!
    c1 = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=3.000, offsetSec=3.200, velocity=80, voice=1, source="nmf")
    c2 = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=3.010, offsetSec=3.255, velocity=80, voice=1, source="nmf")
    c3 = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=3.020, offsetSec=3.310, velocity=80, voice=1, source="nmf")
    c4 = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=3.024, offsetSec=3.365, velocity=80, voice=1, source="nmf")

    s0 = RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=2, startSec=0.0, endSec=4.0, notes=[redNote, blackNote, uV1, uV2, c1])
    s0b = RopeSlice(sliceIndex=1, startMeasure=1, endMeasure=2, startSec=0.0, endSec=4.0, notes=[c2])
    s0c = RopeSlice(sliceIndex=2, startMeasure=1, endMeasure=2, startSec=0.0, endSec=4.0, notes=[c3])
    s0d = RopeSlice(sliceIndex=3, startMeasure=1, endMeasure=2, startSec=0.0, endSec=4.0, notes=[c4])
    # (d) Genuine NMF cross-boundary stitch MUST update rawDurationSec cleanly
    s1Left = RopeSlice(
        sliceIndex=4, startMeasure=3, endMeasure=4, startSec=4.0, endSec=8.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=7.50, offsetSec=8.00, velocity=75, voice=1, source="nmf")],
    )
    s2Right = RopeSlice(
        sliceIndex=5, startMeasure=5, endMeasure=6, startSec=8.0, endSec=12.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=8.00, offsetSec=9.50, velocity=85, voice=1, source="nmf")],
    )

    flat = RopeTree.fromSlices([s0, s0b, s0c, s0d, s1Left, s2Right], preset).flattenNotes()

    # Both red AND real black note on pitch 72 MUST survive
    p72 = [n for n in flat if n.midiPitch == 72]
    assert len(p72) == 2 and {n.isAdvisoryRedNote for n in p72} == {False, True}, f"Black/red note merged: {p72}"

    # Both voice 1 and voice 2 unison notes on pitch 64 MUST survive
    p64 = [n for n in flat if n.midiPitch == 64]
    assert len(p64) == 2 and {n.voice for n in p64} == {1, 2}, f"Unison voice 1+2 merged: {p64}"

    # Frozen anchor prevents c1 (onset=3.000, origOffset=3.200) from cascading all the way to 3.365!
    p67 = [n for n in flat if n.midiPitch == 67]
    assert len(p67) >= 2 and p67[0].offsetSec <= 3.26, f"Offset cascade swallowed chain into single note: {p67}"

    # Genuine NMF cross-boundary stitch [7.50..9.50] MUST reconcile rawDurationSec to 2.0s (not stale 0.5s!)
    p60 = [n for n in flat if n.midiPitch == 60]
    assert len(p60) == 1 and abs(p60[0].offsetSec - 9.50) < 1e-6
    assert abs((p60[0].rawDurationSec or 0.0) - 2.0) < 1e-3, f"Stale rawDurationSec after stitch: {p60[0].rawDurationSec}"


def test_fx172_2_slice_index_lookup_nan_rejection_and_find_slice_bounds() -> None:
    """FX172.2: Exact sliceIndex lookup (not positional rank), fail-loud NaN guards, & findSliceAtTime returns None on OOB/gap/NaN."""
    preset = loadPreset("solo_piano")
    # Non-contiguous sliceIndex [10, 20] with a time gap [4.0, 6.0]
    slices = [
        RopeSlice(sliceIndex=10, startMeasure=1, endMeasure=2, startSec=2.0, endSec=4.0, cqtResidual=0.20, dirty=False),
        RopeSlice(sliceIndex=20, startMeasure=3, endMeasure=4, startSec=6.0, endSec=8.0, cqtResidual=0.30, dirty=True),
    ]
    tree = RopeTree.fromSlices(slices, preset)

    # (a) Lookup & update MUST use exact s.sliceIndex (10, 20), NOT positional rank (0, 1)!
    s10, _ = tree.getSlice(10)
    s20, _ = tree.getSlice(20)
    assert s10.sliceIndex == 10 and s20.sliceIndex == 20
    with pytest.raises(IndexError):
        tree.getSlice(0)
    tree.updateSlice(20, cqtResidual=0.15, dirty=False)
    assert tree.dirtyCount == 0

    # (b) NaN/Inf in updateSlice MUST raise ValueError (close NaN->0.0 residual & NaN->1.0 tuttiDensity traps!)
    with pytest.raises(ValueError):
        tree.updateSlice(10, cqtResidual=float("nan"))
    with pytest.raises(ValueError):
        tree.updateSlice(10, tuttiDensity=float("nan"))
    with pytest.raises(ValueError):
        tree.updateSlice(10, depthLevel=4)  # type: ignore[arg-type]

    # (c) findSliceAtTime MUST return None for OOB, gap, and NaN!
    assert tree.findSliceAtTime(-5.0)[0] is None, "OOB negative time returned a slice!"
    assert tree.findSliceAtTime(1.0)[0] is None, "Pre-start time returned a slice!"
    assert tree.findSliceAtTime(5.0)[0] is None, "Gap time [4.0, 6.0] returned a slice!"
    assert tree.findSliceAtTime(999.0)[0] is None, "Post-EOF time returned a slice!"
    assert tree.findSliceAtTime(float("nan"))[0] is None, "NaN time returned a slice!"
    hit, _ = tree.findSliceAtTime(3.0)
    assert hit is not None and hit.sliceIndex == 10


def test_fx172_3_overlapping_bbox_max_depth_limit_guard_and_immutability() -> None:
    """FX172.3: Parent bbox min/max on overlap, expandDepth honors maxDepth, limit<0 raises ValueError, & getters prevent ref leaks."""
    preset = loadPreset("solo_piano")

    # (a) Overlapping slices [0.0, 6.0] and [2.0, 4.0]: parent endSec MUST be max=6.0 (not 4.0!)
    ovSlices = [
        RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=3, startSec=0.0, endSec=6.0, cqtResidual=0.5, dirty=True),
        RopeSlice(sliceIndex=1, startMeasure=2, endMeasure=2, startSec=2.0, endSec=4.0, cqtResidual=0.4, dirty=True),
    ]
    tree = RopeTree.fromSlices(ovSlices, preset, maxDepth=2)
    assert tree.root is not None
    assert tree.root.startSec == 0.0 and tree.root.endSec == 6.0, f"Parent bbox shrunk to {tree.root.endSec}!"
    assert tree.root.startMeasure == 1 and tree.root.endMeasure == 3

    # (b) expandDepth MUST honor maxDepth=2 (never climb to 3!)
    assert tree.expandDepth(0) == 2
    assert tree.expandDepth(0) == 2, "expandDepth exceeded maxDepth=2 ceiling!"
    assert tree.expandDepth(0, maxDepth=1) == 1

    # (c) getDirtySlicesPrioritized(limit=-1) MUST raise ValueError (not slice [:-1]!)
    with pytest.raises(ValueError):
        tree.getDirtySlicesPrioritized(limit=-1)

    # (d) Mutating a returned RopeSlice from getSlice/allSlices/getDirtySlicesPrioritized MUST NOT corrupt tree internals!
    copySlice, _ = tree.getSlice(0)
    copySlice.dirty = False
    copySlice.cqtResidual = 0.0
    assert tree.dirtyCount == 2
    freshSlice, _ = tree.getSlice(0)
    assert freshSlice.dirty is True and freshSlice.cqtResidual == 0.5
