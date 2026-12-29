"""Pedaled metric-fill, raw-duration cap, and Gould beat-unit staccato conservation helpers for `VoiceSlotCleaner`."""
from __future__ import annotations

import math

from engine.conductor.GridViterbiDP import DIVISIONS_PER_QUARTER
from engine.Schema import NoteEvent, QuantizedSlot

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


def _isStaccatoFillBlocked(
    sDiv: int,
    nxtS: int | None,
    mEndStart: int,
    pedEndDiv: int | None,
    notesU: list[NoteEvent],
) -> bool:
    _ = sDiv, nxtS, mEndStart, pedEndDiv
    return any(ne.articulation == "staccato" for ne in notesU)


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
    rawCrossesBarline: bool = False,
    measureDivs: int = 96,
    step: int = 6,
) -> int | None:
    """Extend short pedaled slots to readable metric durations while conserving tuplet family purity."""
    _ = rawCrossesBarline
    if measureDivs <= 0 or (curEndDiv is not None and curEndDiv > mEndStart):
        return None
    relS = sDiv % measureDivs
    isBeat = (relS % DIVISIONS_PER_QUARTER) == 0
    isHalfBeat = (not isBeat) and ((relS % (DIVISIONS_PER_QUARTER // 2)) == 0)
    if (not (isBeat or isHalfBeat)) or _isStaccatoFillBlocked(sDiv, nxtS, mEndStart, pedEndDiv, notesU):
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
) -> int:
    capF = max(float(step), rawDivs * 1.55)
    roundUnit = step if step in (4, 8) else 6
    relS = sDiv % measureDivs if measureDivs > 0 else sDiv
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
) -> int:
    """Raw-duration cap preventing unpedaled short strikes from stretching into drones while preserving tuplet bridges."""
    curDur = eDiv - sDiv
    if curDur >= 12 and curDur > rawDivs * 1.65 and rDurSec < 0.26:
        capD = _computeRawDurationCapDivs(sDiv, curDur, step, rawDivs, isPedaled, measureDivs=measureDivs)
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
    sDiv: int, curDur: int, nxtS: int | None, beatCap: int, isBinaryGroup: bool,
) -> tuple[int, bool] | None:
    quarterEnd = sDiv + DIVISIONS_PER_QUARTER
    if curDur <= 12 and quarterEnd <= beatCap and (nxtS is None or nxtS >= quarterEnd):
        return quarterEnd, True
    return _gouldBinaryOriginTarget(sDiv, curDur, nxtS, beatCap) if isBinaryGroup else None


def _gouldTargetAtHalfBeat(
    sDiv: int, curDur: int, nxtS: int | None, beatCap: int, isBinaryGroup: bool,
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
) -> tuple[int, bool] | None:
    if measureDivs <= 0:
        return None
    relBeat = (sDiv % measureDivs) % DIVISIONS_PER_QUARTER
    curDur = curEnd - sDiv
    beatCap = min(((sDiv // measureDivs) + 1) * measureDivs, maxTotalDivs)
    if relBeat == 0:
        return _gouldTargetAtBeatOrigin(sDiv, curDur, nxtS, beatCap, isBinaryGroup)
    if relBeat == 6 and isBinaryGroup and curDur == 6 and nxtS == sDiv + 12 and (sDiv + 12) <= beatCap:
        return sDiv + 12, True
    if relBeat == 12:
        return _gouldTargetAtHalfBeat(sDiv, curDur, nxtS, beatCap, isBinaryGroup)
    return None


def _isGouldBinaryGroup(
    pairs: list[tuple[QuantizedSlot, float]], sDiv: int, curEnd: int, nxtS: int | None,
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
        target = _gouldTargetForBeatStartGroup(sDiv, curEnd, nxtS, measureDivs, maxTotalDivs, isBinary)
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
