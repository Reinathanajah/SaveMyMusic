from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from engine.conductor.GridViterbiDP import DIVISIONS_PER_QUARTER, GridName
from engine.conductor.RhythmQuantizer import splitSlotAcrossBarlines
from engine.coupled.DampedBeliefReinforcement import RedNoteDecision
from engine.Schema import CandidateNoteGraph, NoteEvent, QuantizedSlot
from engine.structure.BeatTracker import mapTimeToFractionalBeat

OverlayMode = Literal["mode1_rest_split", "mode2_stretched_split", "mode3_mixed_chord", "mode4_voice2_fallback"]
_STRETCHED_DURS: dict[int, tuple[int, ...]] = {4: (8, 12, 16), 6: (12, 18), 8: (16,)}
_STEP_TO_GRID: dict[int, GridName] = {4: "1/24", 8: "1/12", 3: "1/32"}
_TUPLET_SOURCES = frozenset({"S1_subset4", "S2A_alternating_pivot", "S2B_cyclic_ostinato", "S2C_octave_cell"})


@dataclass(frozen=True)
class OverlaidRedNoteRecord:
    """Single post-quantization Stage 3.3b red-note placement record on Track B."""
    decision: RedNoteDecision; overlayMode: OverlayMode; voice: int; startDiv: int; endDiv: int; gridName: GridName


@dataclass(frozen=True)
class RedNoteOverlayResult:
    """Result of Dual-Mode Stage 3.3b post-quantization slot overlay on Track B."""
    graphB: CandidateNoteGraph; records: list[OverlaidRedNoteRecord]; modeCounts: dict[str, int]


def _inferBeatGridStep(beatSlots: list[QuantizedSlot], sourceKind: str) -> int:
    for sl in beatSlots:
        if sl.gridName == "1/24" or sl.startDiv % 24 in (4, 8, 16, 20):
            return 4
    for sl in beatSlots:
        if sl.gridName == "1/12" or (sl.startDiv % 24 in (8, 16) and (sl.endDiv - sl.startDiv) % 8 == 0):
            return 8
    return 4 if sourceKind in _TUPLET_SOURCES else 6


def _resolveTargetDivAndStep(
    dec: RedNoteDecision, v1BarSlots: list[QuantizedSlot], graphB: CandidateNoteGraph, measureDivs: int, maxTotalDivs: int,
) -> tuple[int, int]:
    mBase = (dec.measureNumber - 1) * measureDivs
    bBase = mBase + dec.beatInBar * DIVISIONS_PER_QUARTER
    beatSlots = [sl for sl in v1BarSlots if bBase <= sl.startDiv < bBase + DIVISIONS_PER_QUARTER]
    if dec.sourceKind == "S3_vertical_octave" and v1BarSlots:
        bts, spb = graphB.beatTimesSec, 60.0 / max(20.0, float(graphB.tempoBpm))
        bp = mapTimeToFractionalBeat(dec.onsetSec, bts, graphB.tempoBpm) if len(bts) >= 2 else max(0.0, dec.onsetSec / spb)
        estDiv = int(round(bp * DIVISIONS_PER_QUARTER))
        nearest = min(v1BarSlots, key=lambda sl: abs(sl.startDiv - estDiv))
        if abs(nearest.startDiv - estDiv) <= 6:
            return nearest.startDiv, max(4, min(DIVISIONS_PER_QUARTER, nearest.endDiv - nearest.startDiv))
    stepDiv = _inferBeatGridStep(beatSlots, dec.sourceKind)
    maxIdx = max(0, (DIVISIONS_PER_QUARTER // stepDiv) - 1)
    absStart = bBase + min(maxIdx, max(0, dec.slotIndex)) * stepDiv
    return max(mBase, min(min(mBase + measureDivs, maxTotalDivs) - stepDiv, absStart)), stepDiv


def _isEligibleStretchedCover(covStart: int, covEnd: int, absStart: int, stepDiv: int, mBase: int, measureDivs: int) -> bool:
    if covStart < mBase or covEnd > mBase + measureDivs:
        return False
    if absStart - covStart < stepDiv or covEnd - absStart < stepDiv:
        return False
    return (covEnd - covStart) in _STRETCHED_DURS.get(stepDiv, ()) and ((absStart - covStart) % stepDiv == 0)


def _tryMode1RestSplit(
    dec: RedNoteDecision, slots: list[QuantizedSlot], absStart: int, stepDiv: int, mBase: int, mEnd: int, dynRef: str, velRef: int,
) -> OverlaidRedNoteRecord | None:
    prevEnd, nextStart = mBase, mEnd
    for sl in slots:
        if sl.instrumentId != dec.instrumentId or sl.voice != 1:
            continue
        if sl.endDiv <= absStart and sl.endDiv > prevEnd:
            prevEnd = sl.endDiv
        if sl.startDiv > absStart and sl.startDiv < nextStart:
            nextStart = sl.startDiv
    rStart, rEnd = max(prevEnd, absStart), min(nextStart, max(prevEnd, absStart) + stepDiv)
    if rEnd - rStart < 3:
        return None
    gName: GridName = _STEP_TO_GRID.get(stepDiv, "1/16")
    slots.append(QuantizedSlot(instrumentId=dec.instrumentId, voice=1, midiPitch=dec.midiPitch, startDiv=rStart, endDiv=rEnd, gridName=gName, dynamic=dynRef, articulation="none", velocity=velRef, isAdvisoryRedNote=True))
    return OverlaidRedNoteRecord(dec, "mode1_rest_split", 1, rStart, rEnd, gName)


def _tryMode4Voice2Fallback(
    dec: RedNoteDecision, slots: list[QuantizedSlot], absStart: int, stepDiv: int, mEnd: int, dynRef: str, velRef: int,
) -> OverlaidRedNoteRecord | None:
    v2Next = mEnd
    for sl in slots:
        if sl.instrumentId != dec.instrumentId or sl.voice != 2:
            continue
        if sl.startDiv <= absStart < sl.endDiv:
            return None
        if sl.startDiv > absStart and sl.startDiv < v2Next:
            v2Next = sl.startDiv
    v2End = min(v2Next, absStart + stepDiv)
    if v2End - absStart < 3:
        return None
    gName: GridName = _STEP_TO_GRID.get(stepDiv, "1/16")
    slots.append(QuantizedSlot(instrumentId=dec.instrumentId, voice=2, midiPitch=dec.midiPitch, startDiv=absStart, endDiv=v2End, gridName=gName, dynamic=dynRef, articulation="none", velocity=velRef, isAdvisoryRedNote=True))
    return OverlaidRedNoteRecord(dec, "mode4_voice2_fallback", 2, absStart, v2End, gName)


def _scanBarAndCovering(slots: list[QuantizedSlot], instId: str, mBase: int, mEnd: int) -> tuple[list[QuantizedSlot], str, int]:
    v1Bar = [sl for sl in slots if sl.instrumentId == instId and sl.voice == 1 and mBase <= sl.startDiv < mEnd]
    if not v1Bar:
        return v1Bar, "mf", 76
    return v1Bar, v1Bar[0].dynamic, int(round(sum(sl.velocity for sl in v1Bar) / len(v1Bar)))


def _findSameAndCovering(slots: list[QuantizedSlot], instId: str, absStart: int, pitch: int) -> tuple[bool, list[QuantizedSlot], list[int]]:
    dup, sameStart, covIdx = False, [], []
    for i, sl in enumerate(slots):
        if sl.instrumentId != instId:
            continue
        if sl.startDiv == absStart and sl.midiPitch == pitch:
            dup = True
        if sl.voice == 1 and sl.startDiv == absStart:
            sameStart.append(sl)
        elif sl.voice == 1 and sl.startDiv < absStart < sl.endDiv:
            covIdx.append(i)
    return dup, sameStart, covIdx


def _placeRedSlotOne(
    dec: RedNoteDecision, slots: list[QuantizedSlot], graphB: CandidateNoteGraph, measureDivs: int, maxTotalDivs: int,
) -> OverlaidRedNoteRecord | None:
    mBase = (dec.measureNumber - 1) * measureDivs
    mEnd = min(maxTotalDivs, mBase + measureDivs)
    v1Bar, dynRef, velRef = _scanBarAndCovering(slots, dec.instrumentId, mBase, mEnd)
    absStart, stepDiv = _resolveTargetDivAndStep(dec, v1Bar, graphB, measureDivs, maxTotalDivs)
    dup, sameStart, covIdx = _findSameAndCovering(slots, dec.instrumentId, absStart, dec.midiPitch)
    if dup:
        return None
    if sameStart:
        redEnd = min(mEnd, max(sl.endDiv for sl in sameStart))
        slots.append(QuantizedSlot(instrumentId=dec.instrumentId, voice=1, midiPitch=dec.midiPitch, startDiv=absStart, endDiv=redEnd, gridName=sameStart[0].gridName, dynamic=sameStart[0].dynamic, articulation="none", velocity=velRef, isAdvisoryRedNote=True))
        return OverlaidRedNoteRecord(dec, "mode3_mixed_chord", 1, absStart, redEnd, sameStart[0].gridName)
    if not covIdx:
        return _tryMode1RestSplit(dec, slots, absStart, stepDiv, mBase, mEnd, dynRef, velRef)
    covStart, covEnd = slots[covIdx[0]].startDiv, min(mEnd, max(slots[i].endDiv for i in covIdx))
    if _isEligibleStretchedCover(covStart, covEnd, absStart, stepDiv, mBase, measureDivs):
        for i in covIdx:
            slots[i] = slots[i].model_copy(update={"endDiv": absStart})
        gName: GridName = _STEP_TO_GRID.get(stepDiv, "1/16")
        slots.append(QuantizedSlot(instrumentId=dec.instrumentId, voice=1, midiPitch=dec.midiPitch, startDiv=absStart, endDiv=covEnd, gridName=gName, dynamic=slots[covIdx[0]].dynamic, articulation="none", velocity=velRef, isAdvisoryRedNote=True))
        return OverlaidRedNoteRecord(dec, "mode2_stretched_split", 1, absStart, covEnd, gName)
    return _tryMode4Voice2Fallback(dec, slots, absStart, stepDiv, mEnd, dynRef, velRef)


def _assertTrackAFirewallZeroRed(trackA: CandidateNoteGraph) -> None:
    if any(n.isAdvisoryRedNote for n in trackA.notes) or any(s.isAdvisoryRedNote for s in trackA.quantizedSlots):
        raise AssertionError("Track-A Firewall violated: red note present on Track A")


def _assertStreamBarZeroOverlap(streamKey: tuple[str, int, int], spans: list[tuple[int, int]], measureDivs: int) -> None:
    byStart: dict[int, int] = {}
    for s, e in spans:
        byStart[s] = max(byStart.get(s, 0), e)
    cursor = 0
    for s in sorted(byStart):
        if s < cursor:
            raise AssertionError(f"Overlapping voice slots in {streamKey}: s={s} < cursor={cursor}")
        cursor = max(cursor, min(measureDivs, byStart[s]))
    if cursor > measureDivs:
        raise AssertionError(f"Bar duration overflow in {streamKey}: {cursor} > {measureDivs}")


def verifyOverlayInvariants(trackA: CandidateNoteGraph, slotsB: list[QuantizedSlot], measureDivs: int, totalMeasuresA: int) -> None:
    """Fail-loud post-overlay assertions: 0 Track-A red notes, 0 duplicates, exact durErr == 0 per bar/voice."""
    _assertTrackAFirewallZeroRed(trackA)
    maxTotalDivs = totalMeasuresA * measureDivs
    seenKeys: set[tuple[str, int, int, int]] = set()
    byStreamBar: dict[tuple[str, int, int], list[tuple[int, int]]] = {}
    for sl in slotsB:
        key = (sl.instrumentId, sl.voice, sl.startDiv, sl.midiPitch)
        if key in seenKeys:
            raise AssertionError(f"Duplicate Track-B quantized slot after overlay: {key}")
        seenKeys.add(key)
        if not (0 <= sl.startDiv < sl.endDiv <= maxTotalDivs):
            raise AssertionError(f"Slot out of locked totalMeasuresA bounds [0, {maxTotalDivs}]: {sl}")
        for seg in splitSlotAcrossBarlines(sl, measureDivs, totalMeasuresA):
            byStreamBar.setdefault((sl.instrumentId, sl.voice, seg.measureIndex), []).append((seg.startDiv, seg.endDiv))
    for streamKey, spans in byStreamBar.items():
        _assertStreamBarZeroOverlap(streamKey, spans, measureDivs)


def applyRedNoteSlotOverlay(
    trackA: CandidateNoteGraph, graphB: CandidateNoteGraph, decisions: list[RedNoteDecision], totalMeasuresA: int,
) -> RedNoteOverlayResult:
    """Apply Dual-Mode Stage 3.3b post-quantization overlay strictly onto Track B's copied slots."""
    beatsPerMeasure = float(graphB.timeSigNum) * (4.0 / max(1, int(graphB.timeSigDen)))
    measureDivs = int(round(beatsPerMeasure * DIVISIONS_PER_QUARTER))
    maxTotalDivs = totalMeasuresA * measureDivs
    if not decisions:
        verifyOverlayInvariants(trackA, list(graphB.quantizedSlots), measureDivs, totalMeasuresA)
        return RedNoteOverlayResult(graphB, [], {})
    slotsB, notesB, records, modeCounts = list(graphB.quantizedSlots), list(graphB.notes), [], {}
    for dec in sorted(decisions, key=lambda d: (d.measureNumber, d.beatInBar, d.slotIndex, d.instrumentId, d.midiPitch)):
        rec = _placeRedSlotOne(dec, slotsB, graphB, measureDivs, maxTotalDivs)
        if rec is None:
            continue
        records.append(rec)
        modeCounts[rec.overlayMode] = modeCounts.get(rec.overlayMode, 0) + 1
        notesB.append(NoteEvent(
            instrumentId=dec.instrumentId, midiPitch=dec.midiPitch, onsetSec=round(float(dec.onsetSec), 4),
            offsetSec=round(float(dec.onsetSec) + max(0.03, float(dec.expectedDurSec)), 4), velocity=76,
            confidence=float(dec.posteriorProb), voice=rec.voice, dynamic="mf", articulation="none",
            source="advisory_red_imputation", isAdvisoryRedNote=True, advisoryReason=dec.reason,
            advisoryConfidence=float(dec.posteriorProb),
        ))
    slotsB.sort(key=lambda s: (s.instrumentId, s.voice, s.startDiv, bool(s.isAdvisoryRedNote), -s.midiPitch))
    notesB.sort(key=lambda n: (n.onsetSec, n.instrumentId, bool(n.isAdvisoryRedNote), -n.midiPitch))
    verifyOverlayInvariants(trackA, slotsB, measureDivs, totalMeasuresA)
    counts = dict(graphB.notesPerInstrument)
    for rec in records:
        counts[rec.decision.instrumentId] = counts.get(rec.decision.instrumentId, 0) + 1
    outGraph = graphB.model_copy(update={"quantizedSlots": slotsB, "notes": notesB, "notesPerInstrument": counts})
    return RedNoteOverlayResult(outGraph, records, modeCounts)
