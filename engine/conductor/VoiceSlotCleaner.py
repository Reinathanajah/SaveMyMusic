"""Zero-loss voice slot cleaning, pedaled metric fill, raw-duration cap, and Gould beat-unit staccato conservation."""
from __future__ import annotations

import math

from engine.conductor.ChordSlotHelpers import (
    _ChordSlot,
    _RawSlot,
    _activeSustainEndSec,
    _alignEqualCardinalityBeatClusters,
    _collapseClustersToChords,
    _groupOnsetClusters,
    _localSpb,
    _mergeNotesByPitchKeepLoudest,
    _validateBeatTimesSec,
)
from engine.conductor.GridViterbiDP import (
    DIVISIONS_PER_QUARTER,
    GridName,
    _GRID_STEPS,
    _snapDivToOwnBeatGrid,
)
from engine.Schema import NoteEvent, QuantizedSlot
from engine.structure.BarGridSSOT import MeasureDivGrid, divToMeasureAndRel
from engine.structure.BeatTracker import mapTimeToFractionalBeat


def _barEndDivFor(absDiv: int, measureDivs: int, divGrid: MeasureDivGrid | None) -> int:
    if divGrid is not None:
        mIdx, _ = divToMeasureAndRel(absDiv, divGrid)
        return divGrid.measureStartDivs[mIdx] + divGrid.measureDivsList[mIdx]
    return ((absDiv // measureDivs) + 1) * measureDivs


def _isBarlineDiv(absDiv: int, measureDivs: int, divGrid: MeasureDivGrid | None) -> bool:
    if divGrid is not None:
        return absDiv >= 0 and (absDiv == divGrid.totalDivs or divToMeasureAndRel(absDiv, divGrid)[1] == 0)
    return measureDivs > 0 and (absDiv % measureDivs) == 0

_BINARY_CLEAN_DUR_DIVS: tuple[int, ...] = (3, 6, 12, 18, 24, 36, 48, 72, 96, 120, 144)
_TUPLET_CLEAN_DUR_DIVS: tuple[int, ...] = (4, 8, 12, 16, 20, 24, 36, 48, 72, 96, 120, 144)

_BEAT_METRIC_FILL_DIVS: tuple[int, ...] = (96, 72, 48, 36, 24, 18, 12)
_TUPLET_BEAT_METRIC_FILL_DIVS: tuple[int, ...] = (96, 72, 48, 36, 24, 16, 12)
_HALFBEAT_METRIC_FILL_DIVS: tuple[int, ...] = (24, 18, 12)
_TUPLET_HALFBEAT_METRIC_FILL_DIVS: tuple[int, ...] = (24, 16, 12)


def _pedCoversSlot(sDiv: int, slotCap: int, avail: int, pedEndDiv: int | None) -> bool:
    if pedEndDiv is None or avail <= 0:
        return False
    pedDur = pedEndDiv - sDiv
    return pedEndDiv >= (slotCap - 10) or (avail <= 24 and pedDur >= 8) or (avail == 48 and pedDur >= 18)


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
    if pedEndDiv is None:
        return avail if (localSpb >= 0.85 and rDurSec >= 0.40) else 0
    if _pedCoversSlot(sDiv, slotCap, avail, pedEndDiv):
        return avail
    pedDur = pedEndDiv - sDiv
    grace = 12 if (pedDur >= 12 and avail >= 24) else 6
    return min(avail, max(0, pedDur + grace))


def _selectMetricFillTarget(
    sDiv: int,
    avail: int,
    isBeat: bool,
    curEndDiv: int | None,
    step: int = 6,
) -> int | None:
    if avail < 12:
        return None
    isTuplet = step in (4, 8)
    beatPool = _TUPLET_BEAT_METRIC_FILL_DIVS if isTuplet else _BEAT_METRIC_FILL_DIVS
    halfPool = _TUPLET_HALFBEAT_METRIC_FILL_DIVS if isTuplet else _HALFBEAT_METRIC_FILL_DIVS
    targets = ((168, 144, 120) + beatPool) if isBeat else halfPool
    cand = next((sDiv + d for d in targets if d <= avail), None)
    if cand is None or (curEndDiv is not None and cand < curEndDiv):
        return None
    return cand


def _fillPedaledMetricDuration(
    sDiv: int,
    nxtS: int | None,
    mEndStart: int,
    pedEndDiv: int | None,
    localSpb: float,
    rDurSec: float,
    notesU: list[NoteEvent],
    curEndDiv: int | None = None,
    measureDivs: int = 96,
    step: int = 6,
    relStart: int | None = None,
) -> int | None:
    """Extend short pedaled slots to readable metric durations while conserving tuplet family purity."""
    if measureDivs <= 0 or (curEndDiv is not None and curEndDiv > mEndStart):
        return None
    relS = (sDiv % measureDivs) if relStart is None else int(relStart)
    isBeat = (relS % DIVISIONS_PER_QUARTER) == 0
    isHalfBeat = (not isBeat) and ((relS % (DIVISIONS_PER_QUARTER // 2)) == 0)
    if (not (isBeat or isHalfBeat)) or any(ne.articulation == "staccato" for ne in notesU):
        return None
    avail = _pedaledFillAvailDivs(sDiv, nxtS, mEndStart, pedEndDiv, localSpb, rDurSec)
    return _selectMetricFillTarget(sDiv, avail, isBeat, curEndDiv, step=step)


def _computeRawDurationCapDivs(
    sDiv: int,
    curDur: int,
    step: int,
    rawDivs: float,
    isPedaled: bool,
    measureDivs: int = 96,
    relStart: int | None = None,
) -> int:
    capF = max(float(step), rawDivs * 1.55)
    roundUnit = step if step in (4, 8) else 6
    relS = (sDiv % measureDivs if measureDivs > 0 else sDiv) if relStart is None else int(relStart)
    if isPedaled and curDur >= 18 and (relS % (DIVISIONS_PER_QUARTER // 2) == 0) and rawDivs > 5.0:
        minCap = 12 if roundUnit == 6 else max(roundUnit, ((12 + roundUnit - 1) // roundUnit) * roundUnit)
        return max(minCap, int(math.ceil(capF / float(roundUnit))) * roundUnit)
    capD = max(step, int(math.ceil(capF / float(step))) * step)
    if step in (3, 6) and capD > 12:
        capD = ((capD + 5) // 6) * 6
    return capD


def _shouldKeepBridgedAntiChoppy(
    sDiv: int,
    eDiv: int,
    capEnd: int,
    origNxtS: int | None,
    mEndStart: int,
    isStaccato: bool,
    step: int = 6,
) -> bool:
    if capEnd >= eDiv or isStaccato or origNxtS is None or eDiv != origNxtS:
        return False
    if mEndStart > 0 and origNxtS > mEndStart:
        return False
    gapOpened = origNxtS - capEnd
    if step in (4, 8) and 0 < gapOpened <= 8 and (origNxtS - sDiv) <= 24:
        return True
    return 0 < gapOpened <= 6 and (sDiv % 12 == 0) and (origNxtS - sDiv) <= 24


def _applyPedaledDurationCap(
    sDiv: int,
    eDiv: int,
    step: int,
    rawDivs: float,
    rDurSec: float,
    isPedaled: bool,
    measureDivs: int = 96,
    origNxtS: int | None = None,
    mEndStart: int = 0,
    isStaccato: bool = False,
    relStart: int | None = None,
) -> int:
    """Raw-duration cap preventing unpedaled short strikes from stretching into drones while preserving tuplet bridges."""
    curDur = eDiv - sDiv
    if curDur >= 12 and curDur > rawDivs * 1.65 and rDurSec < 0.26:
        capD = _computeRawDurationCapDivs(
            sDiv, curDur, step, rawDivs, isPedaled, measureDivs=measureDivs, relStart=relStart
        )
        capEnd = sDiv + max(step, capD) if capD < curDur else eDiv
        keepBridged = _shouldKeepBridgedAntiChoppy(sDiv, eDiv, capEnd, origNxtS, mEndStart, isStaccato, step=step)
        return eDiv if keepBridged else capEnd
    if (not isPedaled) and curDur >= 36 and curDur > rawDivs * 2.0 and rDurSec < 0.48:
        roundUnit = step if step in (4, 8) else 6
        capD = max(DIVISIONS_PER_QUARTER, int(math.ceil((rawDivs * 1.45) / float(roundUnit))) * roundUnit)
        if capD < curDur:
            return sDiv + capD
    return eDiv


def _gouldBinaryOriginTarget(sDiv: int, curDur: int, nxtS: int | None, beatCap: int) -> tuple[int, bool] | None:
    if curDur <= 12 and nxtS == sDiv + 18 and (sDiv + 18) <= beatCap:
        return sDiv + 18, False
    if curDur <= 6 and (sDiv + 12) <= beatCap and (nxtS is None or nxtS >= sDiv + 12):
        return sDiv + 12, True
    quarterEnd = sDiv + DIVISIONS_PER_QUARTER
    if curDur == 18 and quarterEnd <= beatCap and (nxtS is None or nxtS >= sDiv + 48):
        return quarterEnd, False
    return None


def _gouldTargetAtBeatOrigin(
    sDiv: int,
    curDur: int,
    nxtS: int | None,
    beatCap: int,
    isBinaryGroup: bool,
) -> tuple[int, bool] | None:
    quarterEnd = sDiv + DIVISIONS_PER_QUARTER
    if curDur <= 12 and quarterEnd <= beatCap and (nxtS is None or nxtS >= quarterEnd):
        return quarterEnd, True
    return _gouldBinaryOriginTarget(sDiv, curDur, nxtS, beatCap) if isBinaryGroup else None


def _gouldTargetAtHalfBeat(
    sDiv: int,
    curDur: int,
    nxtS: int | None,
    beatCap: int,
    isBinaryGroup: bool,
) -> tuple[int, bool] | None:
    if (sDiv + 12) > beatCap:
        return None
    if isBinaryGroup and curDur <= 6 and (nxtS is None or nxtS >= sDiv + 12):
        return sDiv + 12, True
    if (not isBinaryGroup) and curDur in (4, 8) and (nxtS is None or nxtS >= sDiv + 24):
        return sDiv + 12, True
    return None


def _gouldTargetForBeatStartGroup(
    sDiv: int,
    curEnd: int,
    nxtS: int | None,
    measureDivs: int,
    maxTotalDivs: int,
    isBinaryGroup: bool,
    divGrid: MeasureDivGrid | None = None,
) -> tuple[int, bool] | None:
    if measureDivs <= 0:
        return None
    relBar = divToMeasureAndRel(sDiv, divGrid)[1] if divGrid is not None else (sDiv % measureDivs)
    relBeat = relBar % DIVISIONS_PER_QUARTER
    curDur = curEnd - sDiv
    beatCap = min(_barEndDivFor(sDiv, measureDivs, divGrid), maxTotalDivs)
    if relBeat == 0:
        return _gouldTargetAtBeatOrigin(sDiv, curDur, nxtS, beatCap, isBinaryGroup)
    if relBeat == 6 and isBinaryGroup and curDur == 6 and nxtS == sDiv + 12 and (sDiv + 12) <= beatCap:
        return sDiv + 12, True
    if relBeat == 12:
        return _gouldTargetAtHalfBeat(sDiv, curDur, nxtS, beatCap, isBinaryGroup)
    return None


def _isGouldBinaryGroup(
    pairs: list[tuple[QuantizedSlot, float]],
    sDiv: int,
    curEnd: int,
    nxtS: int | None,
) -> bool:
    if all(sl.gridName in ("1/16", "1/32") for sl, _ in pairs):
        return True
    return (curEnd - sDiv) == 6 and (sDiv % 6) == 0 and (nxtS is None or (nxtS % 6) == 0)


def _groupSlotsByStart(
    cleanedSlots: list[tuple[QuantizedSlot, float]],
) -> list[tuple[int, list[tuple[QuantizedSlot, float]]]]:
    groups: list[tuple[int, list[tuple[QuantizedSlot, float]]]] = []
    for pair in cleanedSlots:
        sDiv = pair[0].startDiv
        if groups and groups[-1][0] == sDiv:
            groups[-1][1].append(pair)
        else:
            groups.append((sDiv, [pair]))
    return groups


def _applyGouldBeatUnitStaccatoPass(
    cleanedSlots: list[tuple[QuantizedSlot, float]],
    measureDivs: int,
    maxTotalDivs: int,
    divGrid: MeasureDivGrid | None = None,
) -> list[tuple[QuantizedSlot, float]]:
    """Gould (Behind Bars p.117) beat-unit staccato conservation eliminating choppy `16th + 16th-rest + 8th-rest`."""
    if not cleanedSlots or measureDivs <= 0:
        return cleanedSlots
    groups = _groupSlotsByStart(cleanedSlots)
    out: list[tuple[QuantizedSlot, float]] = []
    nGrp = len(groups)
    for gi, (sDiv, pairs) in enumerate(groups):
        nxtS = groups[gi + 1][0] if gi + 1 < nGrp else None
        curEnd = max(sl.endDiv for sl, _ in pairs)
        isBinary = _isGouldBinaryGroup(pairs, sDiv, curEnd, nxtS)
        target = _gouldTargetForBeatStartGroup(sDiv, curEnd, nxtS, measureDivs, maxTotalDivs, isBinary, divGrid=divGrid)
        if target is None:
            out.extend(pairs)
            continue
        newEnd, markStaccato = target
        for sl, rawOn in pairs:
            upd: dict[str, object] = {"endDiv": newEnd}
            if markStaccato and sl.articulation in ("none", "staccato"):
                upd["articulation"] = "staccato"
            out.append((sl.model_copy(update=upd), rawOn))
    return out


def _roundIsolatedDuration(durDivs: int, gridStep: int) -> int:
    """Round an isolated/phrase-end note duration to a clean standard value matching `gridStep`'s family."""
    if durDivs <= gridStep:
        return gridStep
    isTuplet = gridStep in (4, 8)
    if isTuplet and durDivs <= 16:
        return max(gridStep, int(round(durDivs / float(gridStep))) * gridStep)
    pool = _TUPLET_CLEAN_DUR_DIVS if isTuplet else _BINARY_CLEAN_DUR_DIVS
    compat = [d for d in pool if d >= gridStep and d % gridStep == 0]
    best = min(compat, key=lambda d: abs(d - durDivs))
    if abs(best - durDivs) <= 6:
        return best
    if isTuplet:
        step = (12 if gridStep == 4 else 24) if durDivs >= 24 else gridStep
    else:
        step = 12 if durDivs >= 24 else 6
    return max(step, int(round(durDivs / float(step))) * step)


def _computeChordRawDurDivs(
    notesU: list[NoteEvent],
    sDiv: int,
    bts: list[float],
    spbFallback: float,
    *,
    validated: bool = False,
) -> tuple[float, float, float]:
    if not notesU:
        raise ValueError("notesU must be non-empty")
    durs: list[float] = []
    onsets: list[float] = []
    for ne in notesU:
        dVal = float(ne.durationSec)
        oVal = float(ne.onsetSec)
        if not (math.isfinite(dVal) and math.isfinite(oVal)):
            raise ValueError(f"Non-finite note timing in chord: onset={oVal!r}, dur={dVal!r}")
        durs.append(dVal)
        onsets.append(oVal)
    durs.sort()
    p75Idx = min(len(durs) - 1, int(round(0.75 * (len(durs) - 1))))
    rDurSec = max(0.025, durs[p75Idx])
    rawDivs = (rDurSec / _localSpb(sDiv, bts, spbFallback, validated=validated)) * float(DIVISIONS_PER_QUARTER)
    return rDurSec, rawDivs, min(onsets)


def _isSextupletMicroBridge(
    step: int,
    gap: int,
    spanToNext: int,
    isPedaled: bool,
    rawDivs: float,
    bridgeCrossesBarline: bool,
) -> bool:
    if bridgeCrossesBarline:
        return False
    if step == 4 and gap <= 8 and spanToNext <= 12 and (isPedaled or rawDivs >= 3.5):
        return True
    return step == 8 and gap == 8 and spanToNext == 16 and (isPedaled or rawDivs >= 5.0)


def _isOffbeat16thCrossBlocked(
    sDiv: int,
    nxtS: int,
    gap: int,
    spanToNext: int,
    step: int,
    rawDivs: float,
    isPedaled: bool,
    bridgeCrossesBarline: bool,
) -> bool:
    if step != 6 or (sDiv % 12 != 6) or ((sDiv // 12) == ((nxtS - 1) // 12)):
        return False
    sameBeat = (sDiv // DIVISIONS_PER_QUARTER) == ((nxtS - 1) // DIVISIONS_PER_QUARTER)
    if sameBeat and gap <= 6 and (spanToNext <= max(step, rawDivs * 1.65) or (isPedaled and not bridgeCrossesBarline)):
        return False
    return not (gap <= 6 and spanToNext <= max(step, rawDivs * 1.35))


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
    sDiv: int = 0,
) -> bool:
    if eDiv >= nxtS or gap <= 4:
        return True
    if _isOffbeat16thCrossBlocked(sDiv, nxtS, gap, spanToNext, step, rawDivs, isPedaled, bridgeCrossesBarline):
        return False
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
    measureDivs: int = 96,
    bridgeCrossesBarline: bool = False,
    divGrid: MeasureDivGrid | None = None,
) -> bool:
    if bridgeCrossesBarline or measureDivs <= 0:
        return False
    relS = divToMeasureAndRel(sDiv, divGrid)[1] if divGrid is not None else (sDiv % measureDivs)
    relNxt = divToMeasureAndRel(nxtS, divGrid)[1] if divGrid is not None else (nxtS % measureDivs)
    quarterBridge = (
        gap <= 18
        and spanToNext <= DIVISIONS_PER_QUARTER
        and (relS % DIVISIONS_PER_QUARTER == 0)
        and (relNxt % DIVISIONS_PER_QUARTER == 0)
        and (rawDivs >= 10.5 or (isPedaled and rawDivs >= 5.0))
    )
    if quarterBridge:
        return True
    return (
        gap <= 20
        and spanToNext == 2 * DIVISIONS_PER_QUARTER
        and (relS % DIVISIONS_PER_QUARTER == 0)
        and _isBarlineDiv(nxtS, measureDivs, divGrid)
        and (eDiv - sDiv) >= 28
        and rawDivs >= float(DIVISIONS_PER_QUARTER)
    )


def _snapNonBarlineEndDiv(
    eDiv: int,
    mEndStart: int,
    measureDivs: int,
    beatGrids: list[GridName],
    divGrid: MeasureDivGrid | None = None,
) -> int:
    if eDiv == mEndStart or _isBarlineDiv(eDiv, measureDivs, divGrid):
        return eDiv
    snappedE, _ = _snapDivToOwnBeatGrid(eDiv, beatGrids)
    return snappedE


def _snapEndDivToFamily(
    sDiv: int,
    eDiv: int,
    step: int,
    mEndStart: int,
    measureDivs: int,
    beatGrids: list[GridName],
    divGrid: MeasureDivGrid | None = None,
) -> int:
    """Snap non-barline endDiv using the chord's own subdivision step within its beat so 1/32 and 1/24 never shatter into 1-2 div micro-rests."""
    if eDiv == mEndStart or _isBarlineDiv(eDiv, measureDivs, divGrid):
        return eDiv
    if eDiv > sDiv and ((eDiv - 1) // DIVISIONS_PER_QUARTER) == (sDiv // DIVISIONS_PER_QUARTER):
        beatBase = (sDiv // DIVISIONS_PER_QUARTER) * DIVISIONS_PER_QUARTER
        snappedRel = max(step, int(round((eDiv - beatBase) / float(step))) * step)
        return beatBase + min(DIVISIONS_PER_QUARTER, snappedRel)
    return _snapNonBarlineEndDiv(eDiv, mEndStart, measureDivs, beatGrids, divGrid=divGrid)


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
    measureDivs: int = 96,
    divGrid: MeasureDivGrid | None = None,
) -> int:
    if nxtS is None:
        dur = _roundIsolatedDuration(eDiv - sDiv, step)
        return _snapEndDivToFamily(sDiv, sDiv + dur, step, mEndStart, measureDivs, beatGrids, divGrid=divGrid)
    gap = nxtS - eDiv
    spanToNext = nxtS - sDiv
    bridgeCrossesBarline = nxtS > mEndStart
    canMicro = _canBridgeMicroGap(
        eDiv, nxtS, gap, spanToNext, step, rawDivs, isPedaled, bridgeCrossesBarline, rawCrossesBarline, sDiv=sDiv,
    )
    canAligned = _canBridgeAlignedBeatGap(
        sDiv,
        eDiv,
        nxtS,
        gap,
        spanToNext,
        rawDivs,
        isPedaled,
        measureDivs=measureDivs,
        bridgeCrossesBarline=bridgeCrossesBarline,
        divGrid=divGrid,
    )
    if canMicro or canAligned:
        return nxtS
    dur = _roundIsolatedDuration(eDiv - sDiv, step)
    snappedE = _snapEndDivToFamily(sDiv, min(nxtS, sDiv + dur), step, mEndStart, measureDivs, beatGrids, divGrid=divGrid)
    if 0 < (nxtS - snappedE) <= 4 and (not bridgeCrossesBarline or rawCrossesBarline):
        snappedE = nxtS
    return snappedE


def _mapSecToAbsDiv(tSec: float, bts: list[float], spbFallback: float) -> int:
    if not (math.isfinite(tSec) and math.isfinite(spbFallback)) or spbFallback <= 0.0:
        raise ValueError(f"Non-finite or invalid timing in _mapSecToAbsDiv: tSec={tSec!r}, spb={spbFallback!r}")
    bp = (
        mapTimeToFractionalBeat(tSec, bts, 60.0 / max(0.12, spbFallback))
        if len(bts) >= 2
        else max(0.0, tSec / max(0.12, spbFallback))
    )
    return max(0, int(round(bp * float(DIVISIONS_PER_QUARTER))))


def _normalizeMonotonicChords(chords: list[_ChordSlot]) -> list[_ChordSlot]:
    """Guarantee strictly increasing chord start divisions with deduplicated pitches per chord."""
    if len(chords) <= 1:
        return chords
    ordered = sorted(chords, key=lambda c: c[0])
    merged: list[_ChordSlot] = [ordered[0]]
    for sDiv, eDiv, gName, notesU in ordered[1:]:
        pS, pE, pG, pNotes = merged[-1]
        if sDiv <= pS:
            merged[-1] = (pS, max(pE, eDiv), pG, _mergeNotesByPitchKeepLoudest(pNotes, notesU))
        else:
            merged.append((sDiv, eDiv, gName, notesU))
    return merged


def _clampSlotEndBound(
    sDiv: int,
    eDiv: int,
    step: int,
    origNxtS: int | None,
    maxTotalDivs: int,
) -> int:
    upperBound = min(origNxtS, maxTotalDivs) if origNxtS is not None else maxTotalDivs
    if upperBound <= sDiv:
        upperBound = origNxtS if (origNxtS is not None and origNxtS > sDiv) else (sDiv + step)
    if eDiv <= sDiv:
        eDiv = min(upperBound, sDiv + step)
    return min(eDiv, upperBound)


def _snapBarlineEndDiv(
    sDiv: int,
    eDiv: int,
    measureDivs: int,
    origNxtS: int | None,
    maxTotalDivs: int,
    rawDivs: float,
    divGrid: MeasureDivGrid | None = None,
) -> int:
    mEnd = _barEndDivFor(max(sDiv + 1, eDiv) - 1, measureDivs, divGrid)
    if (
        0 < (mEnd - eDiv) <= 4
        and mEnd <= maxTotalDivs
        and (origNxtS is None or origNxtS >= mEnd)
        and (mEnd - sDiv) <= max(12.0, rawDivs * 1.85)
    ):
        return mEnd
    return eDiv


def _snapTrailingTupletEnd(
    sDiv: int,
    eDiv: int,
    origNxtS: int | None,
    mEndStart: int,
    maxTotalDivs: int,
) -> int:
    rem12 = eDiv % 12
    if rem12 == 8:
        hb = eDiv + 4
        if hb <= min(mEndStart, maxTotalDivs) and (origNxtS is None or origNxtS >= hb):
            return hb
    if rem12 == 4 and (eDiv % 24 == 4) and (eDiv - sDiv) >= 8:
        if origNxtS is None or origNxtS >= eDiv + 8:
            return eDiv - 4
    return eDiv


def _snapAndBoundEndDiv(
    sDiv: int,
    eDiv: int,
    step: int,
    origNxtS: int | None,
    mEndStart: int,
    maxTotalDivs: int,
    rawCrossesBarline: bool,
    beatGrids: list[GridName],
    measureDivs: int = 96,
    divGrid: MeasureDivGrid | None = None,
) -> int:
    if origNxtS is None or eDiv != origNxtS:
        eDiv = _snapEndDivToFamily(sDiv, eDiv, step, mEndStart, measureDivs, beatGrids, divGrid=divGrid)
        if step in (4, 8):
            eDiv = _snapTrailingTupletEnd(sDiv, eDiv, origNxtS, mEndStart, maxTotalDivs)
    if not rawCrossesBarline and eDiv > mEndStart:
        eDiv = mEndStart
    return _clampSlotEndBound(sDiv, eDiv, step, origNxtS, maxTotalDivs)


def _effectivePedaledRawDur(
    notesU: list[NoteEvent],
    rDurSec: float,
    rawDivs: float,
    localSpb: float,
    isPedaled: bool,
) -> tuple[float, float]:
    if not isPedaled or any(ne.articulation == "staccato" for ne in notesU):
        return rDurSec, rawDivs
    durs = sorted(
        float(ne.rawDurationSec)
        if (ne.rawDurationSec is not None and math.isfinite(float(ne.rawDurationSec)))
        else float(ne.durationSec)
        for ne in notesU
    )
    p75Idx = min(len(durs) - 1, int(round(0.75 * (len(durs) - 1))))
    effDurSec = max(rDurSec, max(0.025, durs[p75Idx]))
    effRawDivs = max(rawDivs, (effDurSec / max(0.12, localSpb)) * float(DIVISIONS_PER_QUARTER))
    return effDurSec, effRawDivs


def _applySlotFillOrCap(
    sDiv: int,
    eDiv: int,
    origNxtS: int | None,
    mEndStart: int,
    pedEndDiv: int | None,
    localSpb: float,
    effDurSec: float,
    effRawDivs: float,
    notesU: list[NoteEvent],
    step: int,
    isPedaled: bool,
    measureDivs: int,
    relStart: int | None = None,
) -> int:
    filledEnd = _fillPedaledMetricDuration(
        sDiv,
        origNxtS,
        mEndStart,
        pedEndDiv,
        localSpb,
        effDurSec,
        notesU,
        curEndDiv=eDiv,
        measureDivs=measureDivs,
        step=step,
        relStart=relStart,
    )
    if filledEnd is not None:
        return filledEnd
    return _applyPedaledDurationCap(
        sDiv,
        eDiv,
        step,
        effRawDivs,
        effDurSec,
        isPedaled,
        measureDivs=measureDivs,
        origNxtS=origNxtS,
        mEndStart=mEndStart,
        isStaccato=any(ne.articulation == "staccato" for ne in notesU),
        relStart=relStart,
    )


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
    divGrid: MeasureDivGrid | None = None,
) -> list[tuple[QuantizedSlot, float]]:
    if measureDivs <= 0:
        raise ValueError(f"measureDivs must be > 0, got {measureDivs!r}")
    if not notesU:
        return []
    if nxtS is not None and nxtS <= sDiv:
        raise ValueError(f"Non-increasing chord boundary: nxtS ({nxtS}) <= sDiv ({sDiv})")
    origNxtS = nxtS
    step = _GRID_STEPS[gName]
    rDurSec, rawDivs, t0Rep = _computeChordRawDurDivs(notesU, sDiv, bts, spbFallback, validated=True)
    localSpb = _localSpb(sDiv, bts, spbFallback, validated=True)
    pedEndSec = _activeSustainEndSec(t0Rep, pedSpans, offsetSec=max(float(ne.offsetSec) for ne in notesU))
    isPedaled = pedEndSec is not None
    pedEndDiv = _mapSecToAbsDiv(pedEndSec, bts, spbFallback) if isPedaled else None
    mEndStart = _barEndDivFor(sDiv, measureDivs, divGrid)
    if divGrid is not None:
        mIdxS, relStartS = divToMeasureAndRel(sDiv, divGrid)
        localBarDivs = divGrid.measureDivsList[mIdxS]
    else:
        relStartS = sDiv % measureDivs
        localBarDivs = measureDivs
    maxTotalDivs = len(beatGrids) * DIVISIONS_PER_QUARTER if beatGrids else mEndStart
    effDurSec, effRawDivs = _effectivePedaledRawDur(notesU, rDurSec, rawDivs, localSpb, isPedaled)
    rawCrossesBarline = (sDiv + effRawDivs * 1.25) > (mEndStart + 2.0)

    eDiv = _bridgeDurationToNext(
        sDiv,
        eDiv,
        origNxtS,
        step,
        effRawDivs,
        isPedaled,
        mEndStart,
        rawCrossesBarline,
        beatGrids,
        measureDivs=localBarDivs,
        divGrid=divGrid,
    )
    if eDiv > mEndStart and not rawCrossesBarline:
        eDiv = max(sDiv + step, mEndStart)
    eDiv = _snapBarlineEndDiv(sDiv, eDiv, localBarDivs, origNxtS, maxTotalDivs, effRawDivs, divGrid=divGrid)
    eDiv = _applySlotFillOrCap(
        sDiv,
        eDiv,
        origNxtS,
        mEndStart,
        pedEndDiv,
        localSpb,
        effDurSec,
        effRawDivs,
        notesU,
        step,
        isPedaled,
        localBarDivs,
        relStart=relStartS,
    )
    eDiv = _snapAndBoundEndDiv(
        sDiv,
        eDiv,
        step,
        origNxtS,
        mEndStart,
        maxTotalDivs,
        rawCrossesBarline,
        beatGrids,
        measureDivs=localBarDivs,
        divGrid=divGrid,
    )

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
                transientDynamic=ne.transientDynamic,
                articulation=ne.articulation,
                slurAction=ne.slurAction,
                velocity=ne.velocity,
                microtoneAlter=ne.microtoneAlter,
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
    divGrid: MeasureDivGrid | None = None,
) -> list[tuple[QuantizedSlot, float]]:
    """Zero-loss engraving, tuplet-family conservation, and Gould beat-unit staccato pass for one voice."""
    if measureDivs <= 0:
        raise ValueError(f"measureDivs must be > 0, got {measureDivs!r}")
    if isinstance(tempoBpm, bool) or not math.isfinite(float(tempoBpm)) or float(tempoBpm) <= 0.0:
        raise ValueError(f"tempoBpm must be finite and > 0 (not bool), got {tempoBpm!r}")
    if not rawSlots:
        return []
    orderedSlots = sorted(rawSlots, key=lambda x: (x[0], -x[2].midiPitch))
    bts = beatTimesSec or []
    _validateBeatTimesSec(bts)
    pedSpans = sustainSpansSec or []
    spbFallback = 60.0 / max(20.0, float(tempoBpm))

    clusters = _groupOnsetClusters(orderedSlots, beatTimesSec=bts, spbFallback=spbFallback)
    clusters = _alignEqualCardinalityBeatClusters(clusters, beatGrids, bts, tempoBpm)
    chords = _normalizeMonotonicChords(
        _collapseClustersToChords(clusters, measureDivs, beatGrids, bts, tempoBpm, spbFallback, divGrid=divGrid)
    )

    cleanedSlots: list[tuple[QuantizedSlot, float]] = []
    nCh = len(chords)
    for i, (sDiv, eDiv, gName, notesU) in enumerate(chords):
        nxtS = chords[i + 1][0] if i + 1 < nCh else None
        cleanedSlots.extend(
            _cleanSingleChordSlot(
                sDiv, eDiv, gName, notesU, nxtS, measureDivs, beatGrids, bts, pedSpans, spbFallback, divGrid=divGrid,
            )
        )
    maxTotalDivs = len(beatGrids) * DIVISIONS_PER_QUARTER if beatGrids else measureDivs
    return _applyGouldBeatUnitStaccatoPass(cleanedSlots, measureDivs, maxTotalDivs, divGrid=divGrid)
