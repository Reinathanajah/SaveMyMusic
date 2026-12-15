from __future__ import annotations

import math

from engine.conductor.ChordSlotHelpers import (  # noqa: F401
    _ChordSlot,
    _RawSlot,
    _activeSustainEndSec,
    _alignEqualCardinalityBeatClusters,
    _collapseClustersToChords,
    _groupOnsetClusters,
    _localSpb,
    _shouldMergeIntoChord,
)
from engine.conductor.GridViterbiDP import (
    DIVISIONS_PER_QUARTER,
    GridName,
    _GRID_STEPS,
    _snapDivToOwnBeatGrid,
)
from engine.Schema import NoteEvent, QuantizedSlot
from engine.structure.BeatTracker import mapTimeToFractionalBeat

# Standard readable duration targets (in 24-per-quarter divisions) for phrase-end note rounding
_CLEAN_DUR_DIVS: tuple[int, ...] = (4, 6, 8, 12, 16, 18, 24, 36, 48, 72, 96)
_BEAT_METRIC_FILL_DIVS: tuple[int, ...] = (96, 72, 48, 36, 24, 18, 12)
_HALFBEAT_METRIC_FILL_DIVS: tuple[int, ...] = (24, 18, 12)


def _roundIsolatedDuration(durDivs: int, gridStep: int) -> int:
    """Round an isolated/phrase-end note duration to a clean readable standard value."""
    if durDivs <= gridStep:
        return gridStep
    if gridStep in (4, 8) and durDivs <= 16:
        return max(gridStep, int(round(durDivs / float(gridStep))) * gridStep)
    best = min(_CLEAN_DUR_DIVS, key=lambda d: abs(d - durDivs))
    if abs(best - durDivs) <= 6:
        return best
    step = 12 if durDivs >= 24 else 6
    return max(step, int(round(durDivs / float(step))) * step)



def _computeChordRawDurDivs(
    notesU: list[NoteEvent],
    sDiv: int,
    bts: list[float],
    spbFallback: float,
) -> tuple[float, float, float]:
    rawDursSorted = sorted(
        float(ne.rawDurationSec) if ne.rawDurationSec is not None else float(ne.durationSec)
        for ne in notesU
    )
    p75Idx = min(len(rawDursSorted) - 1, int(round(0.75 * (len(rawDursSorted) - 1))))
    rDurSec = max(0.025, rawDursSorted[p75Idx])
    rawDivs = (rDurSec / _localSpb(sDiv, bts, spbFallback)) * float(DIVISIONS_PER_QUARTER)
    t0Rep = min(ne.onsetSec for ne in notesU)
    return rDurSec, rawDivs, t0Rep


def _isSextupletMicroBridge(
    step: int,
    gap: int,
    spanToNext: int,
    isPedaled: bool,
    rawDivs: float,
    bridgeCrossesBarline: bool,
) -> bool:
    return (
        step == 4
        and gap <= 8
        and spanToNext <= 12
        and (not bridgeCrossesBarline)
        and (isPedaled or rawDivs >= 3.5)
    )


def _canBridgeMicroGap(
    eDiv: int,
    nxtS: int,
    gap: int,
    spanToNext: int,
    step: int,
    rawDivs: float,
    isPedaled: bool,
    bridgeCrossesBarline: bool,
    rawCrossesBarline: bool,
) -> bool:
    if eDiv >= nxtS or gap <= 4:
        return True
    if gap <= 6 and (spanToNext <= max(step, rawDivs * 1.65) or (isPedaled and not bridgeCrossesBarline)):
        return True
    if _isSextupletMicroBridge(step, gap, spanToNext, isPedaled, rawDivs, bridgeCrossesBarline):
        return True
    return gap <= 12 and (spanToNext <= rawDivs * 1.65) and (not bridgeCrossesBarline or rawCrossesBarline)


def _canBridgeAlignedBeatGap(
    sDiv: int,
    eDiv: int,
    nxtS: int,
    gap: int,
    spanToNext: int,
    rawDivs: float,
    isPedaled: bool,
) -> bool:
    quarterBridge = (
        gap <= 18
        and spanToNext <= 24
        and (sDiv % 24 == 0)
        and (nxtS % 24 == 0)
        and (rawDivs >= 10.5 or (isPedaled and rawDivs >= 5.0))
    )
    if quarterBridge:
        return True
    return (
        gap <= 20
        and spanToNext == 48
        and (sDiv % 48 == 0)
        and (nxtS % 96 == 0)
        and (eDiv - sDiv) >= 28
        and rawDivs >= 24.0
    )


def _bridgeDurationToNext(
    sDiv: int,
    eDiv: int,
    nxtS: int | None,
    step: int,
    rawDivs: float,
    isPedaled: bool,
    mEndStart: int,
    rawCrossesBarline: bool,
    beatGrids: list[GridName],
) -> tuple[int, int | None]:
    if nxtS is None:
        dur = _roundIsolatedDuration(eDiv - sDiv, step)
        snappedE, _ = _snapDivToOwnBeatGrid(sDiv + dur, beatGrids)
        return snappedE, None
    if nxtS <= sDiv:
        nxtS = sDiv + step
    gap = nxtS - eDiv
    spanToNext = nxtS - sDiv
    bridgeCrossesBarline = nxtS > mEndStart
    if _canBridgeMicroGap(
        eDiv, nxtS, gap, spanToNext, step, rawDivs, isPedaled, bridgeCrossesBarline, rawCrossesBarline
    ) or _canBridgeAlignedBeatGap(sDiv, eDiv, nxtS, gap, spanToNext, rawDivs, isPedaled):
        return nxtS, nxtS
    dur = _roundIsolatedDuration(eDiv - sDiv, step)
    snappedE, _ = _snapDivToOwnBeatGrid(min(nxtS, sDiv + dur), beatGrids)
    if 0 < (nxtS - snappedE) <= 4 and (not bridgeCrossesBarline or rawCrossesBarline):
        snappedE = nxtS
    return snappedE, nxtS


def _mapSecToAbsDiv(tSec: float, bts: list[float], spbFallback: float) -> int:
    bp = (
        mapTimeToFractionalBeat(tSec, bts, 60.0 / max(0.12, spbFallback))
        if len(bts) >= 2
        else max(0.0, tSec / max(0.12, spbFallback))
    )
    return max(0, int(round(bp * float(DIVISIONS_PER_QUARTER))))


def _pedCoversSlot(sDiv: int, slotCap: int, avail: int, pedEndDiv: int | None) -> bool:
    if pedEndDiv is None:
        return False
    pedDur = pedEndDiv - sDiv
    return (
        pedEndDiv >= slotCap - 10
        or (avail <= 24 and pedDur >= 8)
        or (avail == 48 and pedDur >= 10)
    )


def _pedaledFillAvailDivs(
    sDiv: int,
    nxtS: int | None,
    mEndStart: int,
    pedEndDiv: int | None,
    localSpb: float,
    rDurSec: float,
) -> int:
    slotCap = min(nxtS, mEndStart) if nxtS is not None else mEndStart
    avail = slotCap - sDiv
    if avail < 12:
        return 0
    if _pedCoversSlot(sDiv, slotCap, avail, pedEndDiv) or (localSpb >= 0.85 and rDurSec >= 0.22):
        return avail
    return min(avail, max(0, pedEndDiv - sDiv + 6)) if pedEndDiv is not None else 0


def _isStaccatoFillBlocked(
    sDiv: int,
    nxtS: int | None,
    mEndStart: int,
    pedEndDiv: int | None,
    notesU: list[NoteEvent],
) -> bool:
    if not any(ne.articulation == "staccato" for ne in notesU):
        return False
    slotCap = min(nxtS, mEndStart) if nxtS is not None else mEndStart
    isLh = bool(notesU) and notesU[0].instrumentId == "piano_lh"
    return not (isLh and _pedCoversSlot(sDiv, slotCap, slotCap - sDiv, pedEndDiv))


def _fillPedaledMetricDuration(
    sDiv: int,
    nxtS: int | None,
    mEndStart: int,
    pedEndDiv: int | None,
    localSpb: float,
    rDurSec: float,
    notesU: list[NoteEvent],
) -> int | None:
    """Fill pedaled or slow-Lento sustained slots strictly on QuantizedSlot.endDiv without crossing barlines."""
    isBeat = (sDiv % 24) == 0
    isHalfBeat = (not isBeat) and ((sDiv % 12) == 0)
    if (not (isBeat or isHalfBeat)) or _isStaccatoFillBlocked(sDiv, nxtS, mEndStart, pedEndDiv, notesU):
        return None
    avail = _pedaledFillAvailDivs(sDiv, nxtS, mEndStart, pedEndDiv, localSpb, rDurSec)
    if avail < 12:
        return None
    targets = _BEAT_METRIC_FILL_DIVS if isBeat else _HALFBEAT_METRIC_FILL_DIVS
    return next((sDiv + d for d in targets if d <= avail), None)


def _computeRawDurationCapDivs(
    sDiv: int,
    curDur: int,
    step: int,
    rawDivs: float,
    isPedaled: bool,
) -> int:
    capF = max(float(step), rawDivs * 1.55)
    if isPedaled and curDur >= 18 and (sDiv % 12 == 0) and rawDivs > 5.0:
        return max(12, int(math.ceil(capF / 6.0)) * 6)
    capD = max(step, int(math.ceil(capF / float(step))) * step)
    if step in (3, 6) and capD > 12:
        capD = ((capD + 5) // 6) * 6
    return capD


def _applyPedaledDurationCap(
    sDiv: int,
    eDiv: int,
    step: int,
    rawDivs: float,
    rDurSec: float,
    isPedaled: bool,
) -> int:
    """Sprint 6 Raw-Duration Cap preventing unpedaled short strikes from stretching into drones."""
    curDur = eDiv - sDiv
    if curDur >= 12 and curDur > rawDivs * 1.65 and rDurSec < 0.26:
        capD = _computeRawDurationCapDivs(sDiv, curDur, step, rawDivs, isPedaled)
        return sDiv + max(step, capD) if capD < curDur else eDiv
    if curDur >= 36 and curDur > rawDivs * 2.0 and rDurSec < 0.48:
        capD = max(24, int(math.ceil((rawDivs * 1.45) / 6.0)) * 6)
        if capD < curDur:
            return sDiv + capD
    return eDiv


def _cleanSingleChordSlot(
    sDiv: int,
    eDiv: int,
    gName: GridName,
    notesU: list[NoteEvent],
    nxtS: int | None,
    measureDivs: int,
    beatGrids: list[GridName],
    bts: list[float],
    pedSpans: list[tuple[float, float]],
    spbFallback: float,
) -> list[tuple[QuantizedSlot, float]]:
    step = _GRID_STEPS[gName]
    rDurSec, rawDivs, t0Rep = _computeChordRawDurDivs(notesU, sDiv, bts, spbFallback)
    localSpb = _localSpb(sDiv, bts, spbFallback)
    pedEndSec = _activeSustainEndSec(t0Rep, pedSpans)
    isPedaled = pedEndSec is not None
    pedEndDiv = _mapSecToAbsDiv(pedEndSec, bts, spbFallback) if pedEndSec is not None else None
    mEndStart = ((sDiv // measureDivs) + 1) * measureDivs
    rawCrossesBarline = (sDiv + rawDivs * 1.25) > (mEndStart + 2.0)

    eDiv, nxtS = _bridgeDurationToNext(
        sDiv, eDiv, nxtS, step, rawDivs, isPedaled, mEndStart, rawCrossesBarline, beatGrids
    )
    if eDiv > mEndStart and not rawCrossesBarline:
        eDiv = max(sDiv + step, mEndStart)

    mEnd = ((max(sDiv + 1, eDiv) - 1) // measureDivs + 1) * measureDivs
    if 0 < (mEnd - eDiv) <= 4 and (nxtS is None or nxtS >= mEnd) and (mEnd - sDiv) <= max(12.0, rawDivs * 1.85):
        eDiv = mEnd

    filledEnd = _fillPedaledMetricDuration(sDiv, nxtS, mEndStart, pedEndDiv, localSpb, rDurSec, notesU)
    if filledEnd is not None:
        eDiv = filledEnd
    else:
        eDiv = _applyPedaledDurationCap(sDiv, eDiv, step, rawDivs, rDurSec, isPedaled)
    eDiv, _ = _snapDivToOwnBeatGrid(eDiv, beatGrids)
    if eDiv <= sDiv:
        eDiv = sDiv + step
    if nxtS is not None and eDiv > nxtS:
        eDiv = nxtS

    return [
        (
            QuantizedSlot(
                instrumentId=ne.instrumentId,
                voice=ne.voice,
                midiPitch=ne.midiPitch,
                startDiv=sDiv,
                endDiv=eDiv,
                gridName=gName,
                dynamic=ne.dynamic,
                articulation=ne.articulation,
                velocity=ne.velocity,
            ),
            float(ne.onsetSec),
        )
        for ne in notesU
    ]


def _cleanVoiceSlots(
    rawSlots: list[_RawSlot],
    measureDivs: int,
    beatGrids: list[GridName],
    beatTimesSec: list[float] | None = None,
    tempoBpm: float = 100.0,
    sustainSpansSec: list[tuple[float, float]] | None = None,
) -> list[tuple[QuantizedSlot, float]]:
    """Sprint 6 Zero-Loss Engraving & Strict Raw-Duration Cap Pass for one `(instrument_id, voice)`."""
    if not rawSlots:
        return []
    rawSlots.sort(key=lambda x: (x[0], -x[2].midiPitch))
    bts = beatTimesSec or []
    pedSpans = sustainSpansSec or []
    spbFallback = 60.0 / max(20.0, float(tempoBpm))
    beatsPerMeasure = max(1, measureDivs // DIVISIONS_PER_QUARTER)

    clusters = _groupOnsetClusters(rawSlots)
    clusters = _alignEqualCardinalityBeatClusters(clusters, beatGrids, bts, tempoBpm, beatsPerMeasure)
    chords = _collapseClustersToChords(clusters, measureDivs, beatGrids, bts, tempoBpm, spbFallback)

    cleanedSlots: list[tuple[QuantizedSlot, float]] = []
    nCh = len(chords)
    for i, (sDiv, eDiv, gName, notesU) in enumerate(chords):
        nxtS = chords[i + 1][0] if i + 1 < nCh else None
        cleanedSlots.extend(
            _cleanSingleChordSlot(
                sDiv, eDiv, gName, notesU, nxtS, measureDivs, beatGrids, bts, pedSpans, spbFallback
            )
        )
    return cleanedSlots
