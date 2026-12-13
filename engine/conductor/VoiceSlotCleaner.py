from __future__ import annotations

import math

from engine.conductor.ChordSlotHelpers import (  # noqa: F401
    _ChordSlot,
    _RawSlot,
    _alignEqualCardinalityBeatClusters,
    _collapseClustersToChords,
    _groupOnsetClusters,
    _hasSustainPedal,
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

# Standard readable duration targets (in 24-per-quarter divisions) for phrase-end note rounding
_CLEAN_DUR_DIVS: tuple[int, ...] = (4, 6, 8, 12, 16, 18, 24, 36, 48, 72, 96)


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


def _isPedaledMarchUpgrade(
    sDiv: int,
    nxtS: int | None,
    curDur: int,
    rawDivs: float,
    rDurSec: float,
    isPedaled: bool,
) -> bool:
    return (
        isPedaled
        and nxtS is not None
        and (sDiv % 24 == 0)
        and (nxtS % 24 == 0)
        and (nxtS - sDiv) == 24
        and curDur < 12
        and rawDivs < 5.0
        and rDurSec < 0.26
    )


def _capPedaledOverstretchedNote(
    sDiv: int,
    eDiv: int,
    curDur: int,
    rawDivs: float,
    isPedaled: bool,
    notesU: list[NoteEvent],
) -> tuple[int, str | None] | None:
    if not isPedaled:
        return None
    if curDur == 24 and (sDiv % 24 == 0):
        noLegato = all(ne.articulation != "legato" for ne in notesU)
        if rawDivs <= 7.2 and noLegato:
            return sDiv + 12, "staccato"
        if rawDivs <= 10.5 and noLegato:
            return eDiv, "staccato"
        return eDiv, None
    if curDur == 12 and rawDivs <= 5.8 and all(ne.articulation == "none" for ne in notesU):
        return eDiv, "staccato"
    return None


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
    nxtS: int | None,
    step: int,
    rawDivs: float,
    rDurSec: float,
    isPedaled: bool,
    notesU: list[NoteEvent],
) -> tuple[int, str | None]:
    """Sprint 6 Pedal-Aware Raw-Duration Cap preventing short strikes from stretching into drones."""
    curDur = eDiv - sDiv
    if _isPedaledMarchUpgrade(sDiv, nxtS, curDur, rawDivs, rDurSec, isPedaled):
        return sDiv + 12, "staccato"
    if curDur >= 12 and curDur > rawDivs * 1.65 and rDurSec < 0.26:
        pedRes = _capPedaledOverstretchedNote(sDiv, eDiv, curDur, rawDivs, isPedaled, notesU)
        if pedRes is not None:
            return pedRes
        capD = _computeRawDurationCapDivs(sDiv, curDur, step, rawDivs, isPedaled)
        if capD < curDur:
            return sDiv + max(step, capD), None
        return eDiv, None
    if curDur >= 36 and curDur > rawDivs * 2.0 and rDurSec < 0.48:
        capD = max(24, int(math.ceil((rawDivs * 1.45) / 6.0)) * 6)
        if capD < curDur:
            return sDiv + capD, None
    return eDiv, None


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
    isPedaled = _hasSustainPedal(t0Rep, pedSpans)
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

    eDiv, artOverride = _applyPedaledDurationCap(
        sDiv, eDiv, nxtS, step, rawDivs, rDurSec, isPedaled, notesU
    )
    eDiv, _ = _snapDivToOwnBeatGrid(eDiv, beatGrids)
    if eDiv <= sDiv:
        eDiv = sDiv + step
    if nxtS is not None and eDiv > nxtS:
        eDiv = nxtS

    out: list[tuple[QuantizedSlot, float]] = []
    for idxN, ne in enumerate(notesU):
        effArt = (
            artOverride
            if (artOverride is not None and idxN == 0 and ne.articulation == "none")
            else ne.articulation
        )
        out.append(
            (
                QuantizedSlot(
                    instrumentId=ne.instrumentId,
                    voice=ne.voice,
                    midiPitch=ne.midiPitch,
                    startDiv=sDiv,
                    endDiv=eDiv,
                    gridName=gName,
                    dynamic=ne.dynamic,
                    articulation=effArt,
                    velocity=ne.velocity,
                ),
                float(ne.onsetSec),
            )
        )
    return out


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

    clusters = _groupOnsetClusters(rawSlots)
    clusters = _alignEqualCardinalityBeatClusters(clusters, beatGrids, bts, tempoBpm)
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
