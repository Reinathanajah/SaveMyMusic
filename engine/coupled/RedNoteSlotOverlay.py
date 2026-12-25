from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal

from engine.conductor.GridViterbiDP import DIVISIONS_PER_QUARTER, GridName
from engine.conductor.RhythmQuantizer import splitSlotAcrossBarlines
from engine.coupled.DampedBeliefReinforcement import _TUPLET_KINDS, RedNoteDecision
from engine.Schema import CandidateNoteGraph, NoteEvent, QuantizedSlot
from engine.structure.BarGridSSOT import beatsPerBarForMeter, interpBeatTime, resolveBeatStepForMeter
from engine.structure.BeatTracker import mapTimeToFractionalBeat

OverlayMode = Literal["mode1_rest_split", "mode2_stretched_split", "mode3_mixed_chord", "mode4_voice2_fallback"]
MAX_OVERLAY_VOICES = 4
_STRETCHED_DURS: dict[int, tuple[int, ...]] = {
    3: (6, 9, 12),
    4: (8, 12, 16),
    6: (12, 18),
    8: (16,),
    12: (24,),
}
_STEP_TO_GRID: dict[int, GridName] = {3: "1/32", 4: "1/24", 6: "1/16", 8: "1/12", 12: "1/16", 24: "1/16"}
_ENGRAVABLE_DURS_BY_STEP: dict[int, tuple[int, ...]] = {
    3: (3, 6, 9, 12, 18, 24),
    4: (4, 8, 12, 16, 24),
    6: (3, 6, 9, 12, 18, 24, 36, 48),
    8: (4, 8, 16, 24),
    12: (3, 6, 9, 12, 18, 24, 36, 48),
}
_ALL_ENGRAVABLE_DIVS = frozenset({3, 4, 6, 8, 9, 12, 16, 18, 24, 36, 48, 72, 96})


@dataclass(frozen=True)
class OverlaidRedNoteRecord:
    """Single post-quantization Stage 3.3b red-note placement record on Track B."""

    decision: RedNoteDecision
    overlayMode: OverlayMode
    voice: int
    startDiv: int
    endDiv: int
    gridName: GridName
    dynamic: str = "mf"
    velocity: int = 76


@dataclass(frozen=True)
class RedNoteOverlayResult:
    """Result of Dual-Mode Stage 3.3b post-quantization slot overlay on Track B."""

    graphB: CandidateNoteGraph
    records: list[OverlaidRedNoteRecord]
    modeCounts: dict[str, int]
    trimmedBlackSlots: tuple[tuple[str, int, int, int, int, int], ...] = ()
    droppedReasons: dict[str, int] = field(default_factory=dict)


@dataclass
class _OverlayState:
    """Mutable working state for one `applyRedNoteSlotOverlay` execution."""

    slots: list[QuantizedSlot]
    measureDivs: int
    maxTotalDivs: int
    baseBeatDivs: int
    trimmedBlacks: list[tuple[str, int, int, int, int, int]] = field(default_factory=list)
    splitCovers: dict[tuple[str, int], list[tuple[int, int, GridName, str, int]]] = field(default_factory=dict)
    droppedReasons: dict[str, int] = field(default_factory=dict)


def _recordDrop(state: _OverlayState, reason: str) -> None:
    state.droppedReasons[reason] = state.droppedReasons.get(reason, 0) + 1


def _is32ndSlot(sl: QuantizedSlot) -> bool:
    return sl.gridName == "1/32" or sl.startDiv % DIVISIONS_PER_QUARTER in (3, 9, 15, 21) or (sl.endDiv - sl.startDiv) == 3


def _isSextupletSlot(sl: QuantizedSlot) -> bool:
    rem, dur = sl.startDiv % DIVISIONS_PER_QUARTER, sl.endDiv - sl.startDiv
    return sl.gridName == "1/24" or rem in (4, 20) or (rem in (8, 16) and dur % 4 == 0 and dur % 8 != 0)


def _isTripletSlot(sl: QuantizedSlot) -> bool:
    rem, dur = sl.startDiv % DIVISIONS_PER_QUARTER, sl.endDiv - sl.startDiv
    return sl.gridName == "1/12" or (rem in (8, 16) and dur % 8 == 0)


def _inferBeatGridStep(beatSlots: list[QuantizedSlot], sourceKind: str) -> int:
    """Classify local beat subdivision step cleanly across 1/32 (3), 1/24 (4), 1/12 (8), and 1/16 (6)."""
    if any(_is32ndSlot(sl) for sl in beatSlots):
        return 3
    if any(_isSextupletSlot(sl) for sl in beatSlots):
        return 4
    if any(_isTripletSlot(sl) for sl in beatSlots):
        return 8
    if beatSlots and any(sl.gridName == "1/16" for sl in beatSlots):
        return 6
    return 4 if sourceKind in _TUPLET_KINDS else 6


def _snapEngravableDur(maxAvail: int, targetDur: int, stepDiv: int) -> int:
    """Return the largest cleanly engravable division duration <= min(maxAvail, targetDur), or 0 if none fits."""
    limit = min(int(maxAvail), int(targetDur))
    if limit < 3:
        return 0
    allowed = _ENGRAVABLE_DURS_BY_STEP.get(stepDiv, (3, 6, 9, 12, 18, 24))
    best = 0
    for d in allowed:
        if d <= limit:
            best = d
    return best


def _gridNameForDur(dur: int, stepDiv: int, explicitGrid: GridName | None = None) -> GridName:
    if explicitGrid is not None and (dur in _ENGRAVABLE_DURS_BY_STEP.get(stepDiv, ())):
        return explicitGrid
    if dur == 3:
        return "1/32"
    if dur == 4:
        return "1/24"
    if dur == 8:
        return "1/12"
    return _STEP_TO_GRID.get(stepDiv, "1/16")


def _computeMeterContext(graphB: CandidateNoteGraph) -> tuple[int, int, float]:
    bpm = graphB.tempoBpm
    if isinstance(bpm, bool) or not math.isfinite(float(bpm)) or float(bpm) <= 0.0:
        raise ValueError(f"tempoBpm must be finite and > 0, got {bpm!r}")
    beatsPerMeasure = beatsPerBarForMeter(int(graphB.timeSigNum), int(graphB.timeSigDen))
    measureDivs = max(1, int(round(beatsPerMeasure * DIVISIONS_PER_QUARTER)))
    spb = 60.0 / max(20.0, float(bpm))
    if len(graphB.beatTimesSec) >= 2:
        stepBeats = resolveBeatStepForMeter(int(graphB.timeSigNum), int(graphB.timeSigDen), graphB.beatTimesSec, spb, None)
        baseBeatDivs = max(1, int(round(measureDivs / max(0.25, stepBeats))))
    else:
        baseBeatDivs = DIVISIONS_PER_QUARTER
    return measureDivs, baseBeatDivs, spb


def _resolveBeatWindow(
    dec: RedNoteDecision, graphB: CandidateNoteGraph, measureDivs: int, baseBeatDivs: int,
) -> tuple[int, int, int, int]:
    mBase = (dec.measureNumber - 1) * measureDivs
    beatDivs = baseBeatDivs
    if int(graphB.timeSigDen) == 8 and dec.beatInBar * beatDivs >= measureDivs and dec.beatInBar < int(graphB.timeSigNum):
        beatDivs = DIVISIONS_PER_QUARTER // 2
    bBase = mBase + max(0, int(dec.beatInBar)) * beatDivs
    beatEnd = min(mBase + measureDivs, bBase + beatDivs)
    return mBase, bBase, beatEnd, beatDivs


def _estDivFromOnsetSec(onsetSec: float, graphB: CandidateNoteGraph, baseBeatDivs: int) -> int:
    if len(graphB.beatTimesSec) >= 2:
        bp = mapTimeToFractionalBeat(float(onsetSec), graphB.beatTimesSec, graphB.tempoBpm)
        return int(round(max(0.0, bp) * float(baseBeatDivs)))
    spb = 60.0 / max(20.0, float(graphB.tempoBpm))
    return int(round(max(0.0, float(onsetSec) / spb) * float(DIVISIONS_PER_QUARTER)))


def _divToSec(divVal: int, graphB: CandidateNoteGraph, baseBeatDivs: int) -> float:
    spb = 60.0 / max(20.0, float(graphB.tempoBpm))
    if len(graphB.beatTimesSec) >= 2:
        stepSec = spb * (float(baseBeatDivs) / float(DIVISIONS_PER_QUARTER))
        return float(interpBeatTime(graphB.beatTimesSec, float(divVal) / float(baseBeatDivs), stepSec))
    return (float(divVal) / float(DIVISIONS_PER_QUARTER)) * spb


def _isQuintupletDecision(dec: RedNoteDecision, beatSec: float, beatSlots: list[QuantizedSlot]) -> bool:
    if dec.sourceKind != "S1_subset4" or beatSec <= 0.05:
        return False
    if any(sl.gridName in ("1/24", "1/12", "1/32") for sl in beatSlots):
        return False
    ratio = float(dec.expectedDurSec) / beatSec
    return 0.185 <= ratio <= 0.220


def _selectPrimaryVoice(barSlots: list[QuantizedSlot], bBase: int, beatEnd: int) -> int:
    beatSlots = [sl for sl in barSlots if bBase <= sl.startDiv < beatEnd]
    if any(sl.voice == 1 for sl in beatSlots) or not beatSlots:
        return 1
    voices = sorted({sl.voice for sl in beatSlots if 1 <= sl.voice <= MAX_OVERLAY_VOICES})
    return voices[0] if voices else 1


def _resolveS3Target(
    dec: RedNoteDecision, barSlots: list[QuantizedSlot], beatSlotsAll: list[QuantizedSlot],
    graphB: CandidateNoteGraph, mBase: int, mEnd: int, beatDivs: int, baseBeatDivs: int,
) -> tuple[int, int, int, GridName | None]:
    estDiv = _estDivFromOnsetSec(dec.onsetSec, graphB, baseBeatDivs)
    localStep = _inferBeatGridStep(beatSlotsAll, dec.sourceKind)
    snapTol = 2 if localStep == 3 else (3 if localStep == 4 else 4)
    if barSlots:
        nearest = min(barSlots, key=lambda sl: (abs(sl.startDiv - estDiv), sl.voice))
        if abs(nearest.startDiv - estDiv) <= snapTol:
            nearDur = max(3, min(beatDivs, nearest.endDiv - nearest.startDiv))
            return nearest.startDiv, nearDur, nearest.voice, nearest.gridName
    rel = max(0, min(max(0, mEnd - mBase - localStep), estDiv - mBase))
    snapped = mBase + int(round(rel / float(localStep))) * localStep
    return max(mBase, min(mEnd - localStep, snapped)), localStep, _selectPrimaryVoice(barSlots, mBase, mEnd), None


def _resolveTargetDivAndStep(
    dec: RedNoteDecision, barSlots: list[QuantizedSlot], graphB: CandidateNoteGraph,
    measureDivs: int, maxTotalDivs: int, baseBeatDivs: int,
) -> tuple[int, int, int, GridName | None]:
    mBase, bBase, beatEnd, beatDivs = _resolveBeatWindow(dec, graphB, measureDivs, baseBeatDivs)
    mEnd = min(maxTotalDivs, mBase + measureDivs)
    beatSlotsAll = [sl for sl in barSlots if bBase <= sl.startDiv < beatEnd]
    if dec.sourceKind == "S3_vertical_octave":
        return _resolveS3Target(dec, barSlots, beatSlotsAll, graphB, mBase, mEnd, beatDivs, baseBeatDivs)
    targetVoice = _selectPrimaryVoice(barSlots, bBase, beatEnd)
    vBeatSlots = [sl for sl in beatSlotsAll if sl.voice == targetVoice] or beatSlotsAll
    spb = 60.0 / max(20.0, float(graphB.tempoBpm))
    beatSec = spb * (float(beatDivs) / float(DIVISIONS_PER_QUARTER))
    if _isQuintupletDecision(dec, beatSec, vBeatSlots):
        stepDiv = 3
        qOff = int(round((max(0, min(4, int(dec.slotIndex))) * float(beatDivs)) / 5.0))
        snappedOff = int(round(qOff / float(stepDiv))) * stepDiv
        return max(mBase, min(mEnd - stepDiv, bBase + snappedOff)), stepDiv, targetVoice, "1/32"
    stepDiv = _inferBeatGridStep(vBeatSlots, dec.sourceKind)
    if stepDiv == 6 and dec.sourceKind in _TUPLET_KINDS and beatDivs == DIVISIONS_PER_QUARTER and dec.expectedDurSec > 0.0:
        if abs((float(dec.expectedDurSec) / spb) * float(DIVISIONS_PER_QUARTER) - 4.0) <= 0.65:
            stepDiv = 4
    maxIdx = max(0, (beatDivs // stepDiv) - 1)
    absStart = bBase + min(maxIdx, max(0, int(dec.slotIndex))) * stepDiv
    return max(mBase, min(mEnd - stepDiv, absStart)), stepDiv, targetVoice, None


def _isEligibleStretchedCover(
    covSlots: list[QuantizedSlot], absStart: int, stepDiv: int, mBase: int, mEnd: int, gName: GridName,
) -> bool:
    if not covSlots or any(sl.isAdvisoryRedNote for sl in covSlots):
        return False
    if any(sl.startDiv < mBase or sl.endDiv > mEnd for sl in covSlots):
        return False
    spans = {(sl.startDiv, sl.endDiv) for sl in covSlots}
    if len(spans) != 1 or any(sl.gridName != gName for sl in covSlots):
        return False
    covStart, covEnd = next(iter(spans))
    if absStart - covStart < stepDiv or covEnd - absStart < stepDiv:
        return False
    return (
        (covEnd - covStart) in _STRETCHED_DURS.get(stepDiv, ())
        and ((absStart - covStart) % stepDiv == 0)
        and (absStart - covStart) in _ALL_ENGRAVABLE_DIVS
    )


def _tryMode1RestSplit(
    dec: RedNoteDecision, state: _OverlayState, voice: int, absStart: int, stepDiv: int,
    mBase: int, mEnd: int, dynRef: str, velRef: int, explicitGrid: GridName | None,
) -> OverlaidRedNoteRecord | None:
    prevEnd, nextStart = mBase, mEnd
    for sl in state.slots:
        if sl.instrumentId != dec.instrumentId or sl.voice != voice:
            continue
        if sl.endDiv <= absStart and sl.endDiv > prevEnd:
            prevEnd = sl.endDiv
        if sl.startDiv > absStart and sl.startDiv < nextStart:
            nextStart = sl.startDiv
    rStart = max(prevEnd, absStart)
    dur = _snapEngravableDur(nextStart - rStart, stepDiv, stepDiv)
    if dur <= 0:
        return None
    rEnd = rStart + dur
    gName = _gridNameForDur(dur, stepDiv, explicitGrid)
    state.slots.append(QuantizedSlot(
        instrumentId=dec.instrumentId, voice=voice, midiPitch=dec.midiPitch, startDiv=rStart, endDiv=rEnd,
        gridName=gName, dynamic=dynRef, articulation="none", velocity=velRef, isAdvisoryRedNote=True,
    ))
    return OverlaidRedNoteRecord(dec, "mode1_rest_split", voice, rStart, rEnd, gName, dynRef, velRef)


def _tryMode4VoiceFallback(
    dec: RedNoteDecision, state: _OverlayState, primaryVoice: int, absStart: int, stepDiv: int,
    mEnd: int, dynRef: str, velRef: int, explicitGrid: GridName | None,
) -> OverlaidRedNoteRecord | None:
    candVoices = [v for v in range(2, MAX_OVERLAY_VOICES + 1) if v != primaryVoice]
    if primaryVoice != 1:
        candVoices.append(1)
    for voice in candVoices:
        vNext, blocked = mEnd, False
        for sl in state.slots:
            if sl.instrumentId != dec.instrumentId or sl.voice != voice:
                continue
            if sl.startDiv <= absStart < sl.endDiv:
                blocked = True
                break
            if sl.startDiv > absStart and sl.startDiv < vNext:
                vNext = sl.startDiv
        if blocked:
            continue
        dur = _snapEngravableDur(vNext - absStart, stepDiv, stepDiv)
        if dur <= 0:
            continue
        vEnd = absStart + dur
        gName = _gridNameForDur(dur, stepDiv, explicitGrid)
        state.slots.append(QuantizedSlot(
            instrumentId=dec.instrumentId, voice=voice, midiPitch=dec.midiPitch, startDiv=absStart, endDiv=vEnd,
            gridName=gName, dynamic=dynRef, articulation="none", velocity=velRef, isAdvisoryRedNote=True,
        ))
        return OverlaidRedNoteRecord(dec, "mode4_voice2_fallback", voice, absStart, vEnd, gName, dynRef, velRef)
    return None


def _localDynVelRef(barSlots: list[QuantizedSlot], absStart: int, bBase: int, beatEnd: int) -> tuple[str, int]:
    blackBar = [sl for sl in barSlots if not sl.isAdvisoryRedNote]
    if not blackBar:
        return "mf", 76
    blackBeat = [sl for sl in blackBar if bBase <= sl.startDiv < beatEnd]
    pool = blackBeat or blackBar
    nearest = min(pool, key=lambda sl: (abs(sl.startDiv - absStart), sl.voice))
    velRef = int(round(sum(sl.velocity for sl in pool) / len(pool)))
    return nearest.dynamic, max(1, min(127, velRef))


def _findSameAndCovering(
    slots: list[QuantizedSlot], instId: str, voice: int, absStart: int, pitch: int,
) -> tuple[bool, list[QuantizedSlot], list[int]]:
    dup, sameStart, covIdx = False, [], []
    for i, sl in enumerate(slots):
        if sl.instrumentId != instId:
            continue
        if sl.midiPitch == pitch and sl.startDiv <= absStart < sl.endDiv:
            dup = True
        if sl.voice == voice and sl.startDiv == absStart:
            sameStart.append(sl)
        elif sl.voice == voice and sl.startDiv < absStart < sl.endDiv:
            covIdx.append(i)
    return dup, sameStart, covIdx


def _tryPriorSplitCover(
    dec: RedNoteDecision, state: _OverlayState, voice: int, absStart: int, stepDiv: int, gName: GridName,
) -> OverlaidRedNoteRecord | None:
    covers = state.splitCovers.get((dec.instrumentId, voice), ())
    for covStart, covEnd, covGrid, covDyn, covVel in covers:
        if covGrid == gName and covStart < absStart < covEnd and absStart + stepDiv <= covEnd:
            nextStart = min(
                (sl.startDiv for sl in state.slots if sl.instrumentId == dec.instrumentId and sl.voice == voice and sl.startDiv >= absStart),
                default=covEnd,
            )
            dur = _snapEngravableDur(min(covEnd, nextStart) - absStart, stepDiv, stepDiv)
            if dur <= 0:
                continue
            state.slots.append(QuantizedSlot(
                instrumentId=dec.instrumentId, voice=voice, midiPitch=dec.midiPitch, startDiv=absStart, endDiv=absStart + dur,
                gridName=gName, dynamic=covDyn, articulation="none", velocity=covVel, isAdvisoryRedNote=True,
            ))
            return OverlaidRedNoteRecord(dec, "mode2_stretched_split", voice, absStart, absStart + dur, gName, covDyn, covVel)
    return None


def _tryMode2StretchedSplit(
    dec: RedNoteDecision, state: _OverlayState, voice: int, covIdx: list[int],
    absStart: int, stepDiv: int, mBase: int, mEnd: int, velRef: int, explicitGrid: GridName | None,
) -> OverlaidRedNoteRecord | None:
    gName = _gridNameForDur(stepDiv, stepDiv, explicitGrid)
    covSlots = [state.slots[i] for i in covIdx]
    if not _isEligibleStretchedCover(covSlots, absStart, stepDiv, mBase, mEnd, gName):
        return None
    covStart, covEnd, covDyn = covSlots[0].startDiv, covSlots[0].endDiv, covSlots[0].dynamic
    dur = _snapEngravableDur(covEnd - absStart, stepDiv, stepDiv)
    if dur <= 0:
        return None
    for i in covIdx:
        sl = state.slots[i]
        state.trimmedBlacks.append((sl.instrumentId, sl.voice, sl.midiPitch, sl.startDiv, sl.endDiv, absStart))
        state.slots[i] = sl.model_copy(update={"endDiv": absStart})
    state.splitCovers.setdefault((dec.instrumentId, voice), []).append((covStart, covEnd, gName, covDyn, velRef))
    state.slots.append(QuantizedSlot(
        instrumentId=dec.instrumentId, voice=voice, midiPitch=dec.midiPitch, startDiv=absStart, endDiv=absStart + dur,
        gridName=gName, dynamic=covDyn, articulation="none", velocity=velRef, isAdvisoryRedNote=True,
    ))
    return OverlaidRedNoteRecord(dec, "mode2_stretched_split", voice, absStart, absStart + dur, gName, covDyn, velRef)


def _placeRedSlotOne(
    dec: RedNoteDecision, state: _OverlayState, graphB: CandidateNoteGraph,
) -> OverlaidRedNoteRecord | None:
    if dec.measureNumber < 1 or (dec.measureNumber - 1) * state.measureDivs >= state.maxTotalDivs:
        _recordDrop(state, "out_of_measure_bounds")
        return None
    mBase, bBase, beatEnd, _ = _resolveBeatWindow(dec, graphB, state.measureDivs, state.baseBeatDivs)
    mEnd = min(state.maxTotalDivs, mBase + state.measureDivs)
    barSlots = [sl for sl in state.slots if sl.instrumentId == dec.instrumentId and mBase <= sl.startDiv < mEnd]
    absStart, stepDiv, voice, explicitGrid = _resolveTargetDivAndStep(
        dec, barSlots, graphB, state.measureDivs, state.maxTotalDivs, state.baseBeatDivs,
    )
    dynRef, velRef = _localDynVelRef(barSlots, absStart, bBase, beatEnd)
    dup, sameStart, covIdx = _findSameAndCovering(state.slots, dec.instrumentId, voice, absStart, dec.midiPitch)
    if dup:
        _recordDrop(state, "duplicate_unison")
        return None
    if sameStart:
        redEnd = min(mEnd, min(sl.endDiv for sl in sameStart))
        if redEnd - absStart < 3:
            _recordDrop(state, "short_chord_span")
            return None
        cGrid, cDyn = sameStart[0].gridName, sameStart[0].dynamic
        state.slots.append(QuantizedSlot(
            instrumentId=dec.instrumentId, voice=voice, midiPitch=dec.midiPitch, startDiv=absStart, endDiv=redEnd,
            gridName=cGrid, dynamic=cDyn, articulation="none", velocity=velRef, isAdvisoryRedNote=True,
        ))
        return OverlaidRedNoteRecord(dec, "mode3_mixed_chord", voice, absStart, redEnd, cGrid, cDyn, velRef)
    if not covIdx:
        gName = _gridNameForDur(stepDiv, stepDiv, explicitGrid)
        rec = _tryPriorSplitCover(dec, state, voice, absStart, stepDiv, gName) or _tryMode1RestSplit(
            dec, state, voice, absStart, stepDiv, mBase, mEnd, dynRef, velRef, explicitGrid,
        )
        if rec is None:
            _recordDrop(state, "unfit_rest_gap")
        return rec
    rec = _tryMode2StretchedSplit(dec, state, voice, covIdx, absStart, stepDiv, mBase, mEnd, velRef, explicitGrid)
    if rec is not None:
        return rec
    rec = _tryMode4VoiceFallback(dec, state, voice, absStart, stepDiv, mEnd, dynRef, velRef, explicitGrid)
    if rec is None:
        _recordDrop(state, "all_voices_occupied")
    return rec


def _syncTrimmedBlackNotes(
    notesB: list[NoteEvent], trimmedBlacks: list[tuple[str, int, int, int, int, int]],
    graphB: CandidateNoteGraph, baseBeatDivs: int,
) -> None:
    for instId, _voice, pitch, startDiv, origEndDiv, newEndDiv in trimmedBlacks:
        expOn = _divToSec(startDiv, graphB, baseBeatDivs)
        expOrigOff = _divToSec(origEndDiv, graphB, baseBeatDivs)
        newOff = round(_divToSec(newEndDiv, graphB, baseBeatDivs), 4)
        bestIdx, bestErr = -1, 1e9
        for idx, n in enumerate(notesB):
            if n.isAdvisoryRedNote or n.instrumentId != instId or n.midiPitch != pitch:
                continue
            err = abs(float(n.onsetSec) - expOn) + 0.25 * abs(float(n.offsetSec) - expOrigOff)
            if err < bestErr and abs(float(n.onsetSec) - expOn) <= 0.15:
                bestIdx, bestErr = idx, err
        if bestIdx >= 0:
            orig = notesB[bestIdx]
            if newOff < float(orig.offsetSec):
                clampedOff = round(max(float(orig.onsetSec) + 0.03, newOff), 4)
                notesB[bestIdx] = orig.model_copy(update={"offsetSec": min(float(orig.offsetSec), clampedOff)})


def _assertTrackAFirewallZeroRed(trackA: CandidateNoteGraph) -> None:
    if any(n.isAdvisoryRedNote for n in trackA.notes) or any(s.isAdvisoryRedNote for s in trackA.quantizedSlots):
        raise AssertionError("Track-A Firewall violated: red note present on Track A")


def _assertStreamBarZeroOverlap(streamKey: tuple[str, int, int], spans: list[tuple[int, int]], measureDivs: int) -> None:
    byStart: dict[int, int] = {}
    for s, e in spans:
        if s < 0 or e <= s:
            raise AssertionError(f"Invalid slot span in {streamKey}: ({s}, {e})")
        if e > measureDivs:
            raise AssertionError(f"Bar duration overflow in {streamKey}: {e} > {measureDivs}")
        byStart[s] = max(byStart.get(s, 0), e)
    cursor = 0
    for s in sorted(byStart):
        if s < cursor:
            raise AssertionError(f"Overlapping voice slots in {streamKey}: s={s} < cursor={cursor}")
        cursor = max(cursor, byStart[s])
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
    _assertTrackAFirewallZeroRed(trackA)
    measureDivs, baseBeatDivs, _ = _computeMeterContext(graphB)
    if totalMeasuresA <= 0:
        raise ValueError(f"totalMeasuresA must be > 0, got {totalMeasuresA!r}")
    if not decisions:
        return RedNoteOverlayResult(graphB, [], {})
    if not graphB.quantizedSlots and graphB.notes:
        return RedNoteOverlayResult(graphB, [], {}, droppedReasons={"unquantized_graph_b": len(decisions)})
    state = _OverlayState(list(graphB.quantizedSlots), measureDivs, totalMeasuresA * measureDivs, baseBeatDivs)
    notesB, records, modeCounts = list(graphB.notes), [], {}
    for dec in sorted(decisions, key=lambda d: (d.measureNumber, d.beatInBar, d.slotIndex, d.instrumentId, d.midiPitch)):
        rec = _placeRedSlotOne(dec, state, graphB)
        if rec is None:
            continue
        records.append(rec)
        modeCounts[rec.overlayMode] = modeCounts.get(rec.overlayMode, 0) + 1
        onSec = round(_divToSec(rec.startDiv, graphB, baseBeatDivs), 4)
        offSec = round(max(onSec + 0.03, _divToSec(rec.endDiv, graphB, baseBeatDivs)), 4)
        notesB.append(NoteEvent(
            instrumentId=dec.instrumentId, midiPitch=dec.midiPitch, onsetSec=onSec, offsetSec=offSec,
            velocity=rec.velocity, confidence=float(dec.posteriorProb), voice=rec.voice, dynamic=rec.dynamic,
            articulation="none", source="advisory_red_imputation", isAdvisoryRedNote=True,
            advisoryReason=dec.reason, advisoryConfidence=float(dec.posteriorProb),
        ))
    _syncTrimmedBlackNotes(notesB, state.trimmedBlacks, graphB, baseBeatDivs)
    state.slots.sort(key=lambda s: (s.instrumentId, s.voice, s.startDiv, bool(s.isAdvisoryRedNote), -s.midiPitch))
    notesB.sort(key=lambda n: (n.onsetSec, n.instrumentId, bool(n.isAdvisoryRedNote), -n.midiPitch))
    verifyOverlayInvariants(trackA, state.slots, measureDivs, totalMeasuresA)
    counts: dict[str, int] = {}
    for n in notesB:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    outGraph = graphB.model_copy(update={"quantizedSlots": state.slots, "notes": notesB, "notesPerInstrument": counts})
    return RedNoteOverlayResult(outGraph, records, modeCounts, tuple(state.trimmedBlacks), dict(state.droppedReasons))
