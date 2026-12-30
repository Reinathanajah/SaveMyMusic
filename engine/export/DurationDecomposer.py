from __future__ import annotations

import math

# Exact binary duration table in units of `divisionsPerQuarter = 24`
# (durationDivs, noteType, dots)
_DURATION_TABLE: list[tuple[int, str, int]] = [
    (96, "whole", 0),
    (72, "half", 1),
    (48, "half", 0),
    (36, "quarter", 1),
    (24, "quarter", 0),
    (18, "eighth", 1),
    (12, "eighth", 0),
    (9, "16th", 1),
    (6, "16th", 0),
    (3, "32nd", 0),
]

# Sub-32nd exact remainder chunks (`rem in {1, 2}`) emitted as 3:2 32nd/64th tuplets (`sum(cDivs) == dur`)
_SUB_32ND_TABLE: list[tuple[int, str, int, str]] = [
    (2, "32nd", 0, "32nd"),
    (1, "64th", 0, "64th"),
]

_VALID_DYNAMICS = {"ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"}

# Empirically measured MuseScore 4.7.8 `<fermata/>` playback timeStretch factor
MUSESCORE_FERMATA_STRETCH: float = 2.0

# (durationDivs, noteType, dots, isTriplet, tripletNormalType)
_DurationChunk = tuple[int, str, int, bool, str | None]

# Event tuple: (startDiv, endDiv, midiPitch, tiedFromPrev, tiedToNext, dynamic, articulation, velocity, isAdvisoryRed)
_MeasureEvent = tuple[int, int, int, bool, bool, str, str, int, bool]


def _validatePositiveFinite(name: str, val: float) -> float:
    fVal = float(val)
    if not math.isfinite(fVal) or fVal <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return fVal


def _resolveMeasureTempoStep(measureBeatTempos: dict[int, float], divs: int) -> int:
    keys = sorted(int(k) for k in measureBeatTempos)
    if len(keys) >= 2:
        diffs = [b - a for a, b in zip(keys, keys[1:]) if b > a]
        return max(1, math.gcd(*diffs)) if diffs else divs
    if len(keys) == 1 and keys[0] > 0 and (keys[0] % divs) != 0:
        return max(1, math.gcd(keys[0], divs))
    return divs


def computeTokenEffectiveTempo(
    posDiv: int,
    durDivs: int,
    measureBeatTempos: dict[int, float],
    divisions: int = 24,
    fallbackBpm: float = 100.0,
    isFermata: bool = False,
    fermataStretch: float = MUSESCORE_FERMATA_STRETCH,
    fermataSegDivs: int | None = None,
) -> float:
    """F14 Exact Duration-Aware Token Tempo & Multi-Voice Segment Fermata Compensator."""
    if isinstance(divisions, bool) or int(divisions) <= 0:
        raise ValueError(f"divisions must be a positive int, got {divisions!r}")
    divs = int(divisions)
    fb = max(12.0, min(480.0, _validatePositiveFinite("fallbackBpm", fallbackBpm)))
    stretch = _validatePositiveFinite("fermataStretch", fermataStretch)
    if durDivs <= 0:
        return round(fb, 2)

    step = _resolveMeasureTempoStep(measureBeatTempos, divs)
    endDiv = posDiv + durDivs
    bStart = posDiv // step
    bEnd = (endDiv - 1) // step
    targetSec = 0.0
    for bIdx in range(bStart, bEnd + 1):
        ov = max(0, min(endDiv, (bIdx + 1) * step) - max(posDiv, bIdx * step))
        if ov <= 0:
            continue
        rawBpm = measureBeatTempos.get(bIdx * step, fb)
        bpmB = max(12.0, min(480.0, _validatePositiveFinite(f"beatTempo[{bIdx * step}]", rawBpm)))
        targetSec += (ov / float(divs)) * (60.0 / bpmB)

    if targetSec <= 1e-6:
        return round(fb, 2)
    if isFermata and fermataSegDivs is not None and 0 < int(fermataSegDivs) < durDivs:
        segDivs = int(fermataSegDivs)
        msBeats = (segDivs * stretch + (durDivs - segDivs)) / float(divs)
    else:
        msBeats = (durDivs / float(divs)) * (stretch if isFermata else 1.0)
    return round(max(12.0, min(480.0, 60.0 * msBeats / targetSec)), 2)


def _appendBinaryChunks(parts: list[_DurationChunk], rem: int) -> int:
    for dVal, nType, dots in _DURATION_TABLE:
        while rem >= dVal:
            parts.append((dVal, nType, dots, False, None))
            rem -= dVal
    for dVal, nType, dots, tNorm in _SUB_32ND_TABLE:
        while rem >= dVal:
            parts.append((dVal, nType, dots, True, tNorm))
            rem -= dVal
    return rem


def _absorbRest32ndTail(parts: list[_DurationChunk], rem: int) -> int:
    """Preserve exact metrical boundaries (never rewrite clean 12+3 into off-grid 9+6)."""
    return rem


def _decomposeDuration(
    divs: int,
    isRest: bool = False,
    tripletBase: str | None = None,
) -> list[_DurationChunk]:
    """Decompose any positive integer duration (24/quarter divs) with exact `sum(cDivs) == divs`."""
    _ = isRest
    rem = int(divs)
    if rem <= 0:
        return []
    if rem == 1:
        return [(1, "64th", 0, True, "64th")]
    if rem == 2:
        return [(2, "32nd", 0, True, "32nd")]
    if rem == 4:
        return [(4, "16th", 0, True, "16th")]
    if rem == 8:
        base = tripletBase if tripletBase in ("16th", "eighth") else "eighth"
        return [(8, "eighth", 0, True, base)]
    if rem == 16 and tripletBase != "16th":
        return [(16, "quarter", 0, True, "eighth")]

    parts: list[_DurationChunk] = []
    _appendBinaryChunks(parts, rem)
    return parts


def _tupletOrigin(pos: int, timeSigNum: int, timeSigDen: int) -> int:
    if timeSigDen == 8 and timeSigNum >= 6 and timeSigNum % 3 == 0:
        return (pos // 36) * 36
    if timeSigDen == 8:
        return (pos // 12) * 12
    return (pos // 24) * 24


def _isHalfBeatTripletSpan(
    startDiv: int, endDiv: int, dur: int, timeSigNum: int = 4, timeSigDen: int = 4,
) -> bool:
    if dur == 4:
        return True
    if timeSigDen == 8 and not (timeSigNum >= 6 and timeSigNum % 3 == 0):
        return True
    origS = _tupletOrigin(startDiv, timeSigNum, timeSigDen)
    origE = _tupletOrigin(endDiv, timeSigNum, timeSigDen)
    relS, relE = startDiv - origS, endDiv - origE
    if relS in (4, 20) or relE in (4, 20):
        return True
    if relS in (8, 16) and relE in (8, 16) and origS == origE:
        return False
    return (relS == 8 and endDiv <= origS + 12) or (relE == 16 and startDiv >= origE + 12)


def _cellEndAfter(pos: int, timeSigNum: int, timeSigDen: int, halfBeat: bool) -> tuple[int, str]:
    orig = _tupletOrigin(pos, timeSigNum, timeSigDen)
    if halfBeat:
        step = 12
        return orig + (((pos - orig) // step) + 1) * step, "16th"
    rel = pos - orig
    if rel < 24:
        return orig + 24, "eighth"
    return orig + (((rel // 12) + 1) * 12), "16th"


def _cellStartBefore(pos: int, timeSigNum: int, timeSigDen: int, halfBeat: bool) -> tuple[int, str]:
    orig = _tupletOrigin(pos, timeSigNum, timeSigDen)
    rel = pos - orig
    if halfBeat or rel >= 24:
        return orig + (rel // 12) * 12, "16th"
    return orig, "eighth"


def _decomposeTupletContained(
    startDiv: int,
    endDiv: int,
    dur: int,
    measureDivs: int,
    timeSigNum: int,
    timeSigDen: int,
    isRest: bool,
) -> list[_DurationChunk]:
    """Isolate only off-grid head/tail tuplet cells; keep binary interior unshattered."""
    halfBeat = _isHalfBeatTripletSpan(startDiv, endDiv, dur, timeSigNum, timeSigDen)
    out: list[_DurationChunk] = []
    midStart, midEnd = startDiv, endDiv

    if startDiv % 3 != 0:
        headEnd, headBase = _cellEndAfter(startDiv, timeSigNum, timeSigDen, halfBeat)
        if headEnd >= endDiv:
            return _decomposeDuration(dur, isRest=isRest, tripletBase=headBase)
        out.extend(_decomposeDuration(headEnd - startDiv, isRest=isRest, tripletBase=headBase))
        midStart = headEnd

    tailChunks: list[_DurationChunk] = []
    if endDiv % 3 != 0 and endDiv > midStart:
        tailStart, tailBase = _cellStartBefore(endDiv, timeSigNum, timeSigDen, halfBeat)
        if tailStart <= midStart:
            out.extend(_decomposeDuration(endDiv - midStart, isRest=isRest, tripletBase=tailBase))
            return out
        tailChunks = _decomposeDuration(endDiv - tailStart, isRest=isRest, tripletBase=tailBase)
        midEnd = tailStart

    if midEnd > midStart:
        out.extend(_decomposeWithMidpoint(midStart, midEnd - midStart, measureDivs, timeSigNum, timeSigDen, isRest=isRest))
    out.extend(tailChunks)
    return out


# (timeSigNum, timeSigDen, measureDivs) -> (splitDivs, allowedNoteCrossingSpans)
_METER_SPLIT_RULES: dict[tuple[int, int, int], tuple[tuple[int, ...], frozenset[tuple[int, int]]]] = {
    (4, 4, 96): ((48,), frozenset({(0, 96), (0, 72), (24, 72)})),
    (2, 2, 96): ((48,), frozenset({(0, 96), (0, 72), (24, 72)})),
    (3, 4, 72): ((24, 48), frozenset({(0, 72), (0, 48), (24, 72), (12, 36), (36, 60)})),
    (2, 4, 48): ((24,), frozenset({(0, 48)})),
    (6, 8, 72): ((36,), frozenset({(0, 72)})),
    (12, 8, 144): ((72,), frozenset({(0, 144), (0, 108), (36, 108)})),
    (9, 8, 108): ((36, 72), frozenset({(0, 108), (0, 72), (36, 108)})),
    (5, 4, 120): ((72,), frozenset({(0, 120)})),
    (7, 8, 84): ((48,), frozenset({(0, 84)})),
}


def _isLegalSimpleMetricRest(
    startDiv: int, endDiv: int, measureDivs: int, timeSigNum: int, timeSigDen: int,
) -> bool:
    dur = endDiv - startDiv
    if (startDiv, endDiv) == (0, measureDivs) or (dur in (24, 12, 6, 3) and startDiv % dur == 0):
        return True
    if timeSigNum in (4, 2) and timeSigDen in (4, 2) and (startDiv, endDiv) in ((0, 48), (48, 96)):
        return True
    return timeSigNum == 3 and timeSigDen == 4 and (startDiv, endDiv) == (0, 48)


def _simpleMeterRestSplit(
    startDiv: int, endDiv: int, measureDivs: int, timeSigNum: int, timeSigDen: int,
) -> int | None:
    if timeSigDen not in (2, 4) or _isLegalSimpleMetricRest(startDiv, endDiv, measureDivs, timeSigNum, timeSigDen):
        return None
    rule = _METER_SPLIT_RULES.get((timeSigNum, timeSigDen, measureDivs))
    if rule is not None:
        for b in rule[0]:
            if startDiv < b < endDiv:
                return b
    for unit in (24, 12, 6):
        nxt = ((startDiv // unit) + 1) * unit
        if startDiv < nxt < endDiv:
            return nxt
    return None


def _meterSplitPoints(
    startDiv: int, endDiv: int, measureDivs: int, timeSigNum: int, timeSigDen: int, isRest: bool,
) -> int | None:
    """Return a single metrical midpoint/beat split inside `(startDiv, endDiv)`, or None if valid unsplit."""
    if isRest and timeSigDen in (2, 4):
        return _simpleMeterRestSplit(startDiv, endDiv, measureDivs, timeSigNum, timeSigDen)
    rule = _METER_SPLIT_RULES.get((timeSigNum, timeSigDen, measureDivs))
    if rule is None:
        return None
    splits, allowedNotes = rule
    if not isRest and (startDiv, endDiv) in allowedNotes:
        return None
    for b in splits:
        if startDiv < b < endDiv:
            return b
    return None


def _scaleBase24Chunks(
    startDiv: int, dur: int, measureDivs: int, timeSigNum: int, timeSigDen: int, isRest: bool, scale: int,
) -> list[_DurationChunk]:
    base = _decomposeWithMidpoint(
        startDiv // scale, dur // scale, measureDivs // scale, timeSigNum, timeSigDen, isRest=isRest, divisions=24,
    )
    return [(cDivs * scale, cType, cDots, isTrip, tNorm) for cDivs, cType, cDots, isTrip, tNorm in base]


def _decomposeWithMidpoint(
    startDiv: int,
    dur: int,
    measureDivs: int,
    timeSigNum: int,
    timeSigDen: int,
    isRest: bool = False,
    divisions: int = 24,
) -> list[_DurationChunk]:
    """Decompose `(startDiv, dur)` respecting tuplet containment, non-4/4 midpoints, `divisions`, and exact conservation."""
    if dur <= 0:
        return []
    if divisions > 24 and divisions % 24 == 0:
        scale = divisions // 24
        if startDiv % scale == 0 and dur % scale == 0 and measureDivs % scale == 0:
            return _scaleBase24Chunks(startDiv, dur, measureDivs, timeSigNum, timeSigDen, isRest, scale)
    endDiv = startDiv + dur
    if (startDiv % 3 != 0) or (endDiv % 3 != 0) or (dur % 3 != 0):
        return _decomposeTupletContained(startDiv, endDiv, dur, measureDivs, timeSigNum, timeSigDen, isRest)

    splitAt = _meterSplitPoints(startDiv, endDiv, measureDivs, timeSigNum, timeSigDen, isRest)
    if splitAt is not None:
        return (
            _decomposeWithMidpoint(startDiv, splitAt - startDiv, measureDivs, timeSigNum, timeSigDen, isRest=isRest)
            + _decomposeWithMidpoint(splitAt, endDiv - splitAt, measureDivs, timeSigNum, timeSigDen, isRest=isRest)
        )
    return _decomposeDuration(dur, isRest=isRest)


def _matchTupletSpan(plan: list[tuple], i: int, groupSpan: int) -> tuple[int, int]:
    j, acc, expectedPos = i, 0, plan[i][1]
    while j < len(plan) and plan[j][5] and plan[j][1] == expectedPos and acc < groupSpan:
        acc += plan[j][2]
        expectedPos += plan[j][2]
        j += 1
    return j, acc


def _applyTupletRange(
    marks: list[str | None],
    normTypes: list[str | None],
    ratios: list[tuple[int, int]],
    covered: list[bool],
    i: int,
    j: int,
    ntype: str,
    ratio: tuple[int, int],
) -> None:
    marks[i], marks[j - 1] = "start", "stop"
    for k in range(i, j):
        normTypes[k] = ntype
        ratios[k] = ratio
        covered[k] = True


def _isValidBeat24Origin(startPos: int, timeSigNum: int | None, timeSigDen: int | None) -> bool:
    if timeSigDen == 8 and timeSigNum is not None and timeSigNum >= 6 and timeSigNum % 3 == 0:
        return startPos % 36 == 0
    return startPos % 24 == 0


def _matchBeat24Tuplet(
    plan: list[tuple],
    i: int,
    marks: list[str | None],
    normTypes: list[str | None],
    ratios: list[tuple[int, int]],
    covered: list[bool],
    timeSigNum: int | None = None,
    timeSigDen: int | None = None,
) -> int | None:
    if not _isValidBeat24Origin(plan[i][1], timeSigNum, timeSigDen):
        return None
    j24, acc24 = _matchTupletSpan(plan, i, 24)
    if acc24 != 24:
        return None
    durs24 = [plan[k][2] for k in range(i, j24)]
    cnt = j24 - i
    if 2 <= cnt <= 3 and all(d in (8, 16) for d in durs24):
        _applyTupletRange(marks, normTypes, ratios, covered, i, j24, "eighth", (3, 2))
        return j24
    if 4 <= cnt <= 6 and max(durs24) <= 8 and any(d == 4 for d in durs24):
        _applyTupletRange(marks, normTypes, ratios, covered, i, j24, "16th", (6, 4))
        return j24
    return None


def _matchSpanTuplet(
    plan: list[tuple],
    i: int,
    groupSpan: int,
    ntype: str,
    maxAllowed: int,
    marks: list[str | None],
    normTypes: list[str | None],
    ratios: list[tuple[int, int]],
    covered: list[bool],
    strictEighthOnly: bool = False,
) -> int | None:
    j, acc = _matchTupletSpan(plan, i, groupSpan)
    cnt = j - i
    if acc != groupSpan or cnt < 2 or max(plan[k][2] for k in range(i, j)) > maxAllowed:
        return None
    if strictEighthOnly and not (cnt <= 3 and all(plan[k][2] in (8, 16) for k in range(i, j))):
        return None
    _applyTupletRange(marks, normTypes, ratios, covered, i, j, ntype, (3, 2))
    return j


def _matchSubBeatTupletAt(
    plan: list[tuple],
    i: int,
    startPos: int,
    marks: list[str | None],
    normTypes: list[str | None],
    ratios: list[tuple[int, int]],
    covered: list[bool],
) -> int | None:
    if startPos % 6 == 0:
        nxt6 = _matchSpanTuplet(plan, i, 6, "32nd", 4, marks, normTypes, ratios, covered)
        if nxt6 is not None:
            return nxt6
    if startPos % 3 == 0:
        return _matchSpanTuplet(plan, i, 3, "64th", 2, marks, normTypes, ratios, covered)
    return None


def _tryMatchTupletAt(
    plan: list[tuple],
    i: int,
    marks: list[str | None],
    normTypes: list[str | None],
    ratios: list[tuple[int, int]],
    covered: list[bool],
    timeSigNum: int | None = None,
    timeSigDen: int | None = None,
) -> int:
    startPos = plan[i][1]
    if startPos % 12 == 0:
        allow24 = _isValidBeat24Origin(startPos, timeSigNum, timeSigDen)
        if allow24:
            nxt24 = _matchBeat24Tuplet(plan, i, marks, normTypes, ratios, covered, timeSigNum, timeSigDen)
            if nxt24 is not None:
                return nxt24
        nxt12 = _matchSpanTuplet(plan, i, 12, "16th", 8, marks, normTypes, ratios, covered)
        if nxt12 is not None:
            return nxt12
        legacyCompound = timeSigNum is None and timeSigDen is None and startPos % 36 == 0
        if allow24 or legacyCompound:
            nxtFallback = _matchSpanTuplet(
                plan, i, 24, "eighth", 16, marks, normTypes, ratios, covered, strictEighthOnly=(not allow24)
            )
            if nxtFallback is not None:
                return nxtFallback
    nxtSub = _matchSubBeatTupletAt(plan, i, startPos, marks, normTypes, ratios, covered)
    return nxtSub if nxtSub is not None else (i + 1)


def _computeTupletMarks(
    plan: list[tuple],
    timeSigNum: int | None = None,
    timeSigDen: int | None = None,
    divisions: int = 24,
) -> tuple[list[str | None], list[str | None], list[tuple[int, int]]]:
    """Assign valid `<tuplet type="start|stop"/>`, `normal_type`, and ratios; strip any orphan tuplet flags."""
    n = len(plan)
    marks: list[str | None] = [None] * n
    normTypes: list[str | None] = [entry[6] for entry in plan]
    ratios: list[tuple[int, int]] = [(1, 1)] * n
    covered: list[bool] = [False] * n
    scale = (divisions // 24) if (divisions > 24 and divisions % 24 == 0) else 1
    workPlan = (
        [(e[0], e[1] // scale, e[2] // scale, *e[3:]) for e in plan]
        if (scale > 1 and all((e[1] % scale == 0 and e[2] % scale == 0) for e in plan))
        else plan
    )
    i = 0
    while i < n:
        i = _tryMatchTupletAt(workPlan, i, marks, normTypes, ratios, covered, timeSigNum, timeSigDen) if workPlan[i][5] else i + 1
    for k in range(n):
        if plan[k][5] and not covered[k]:
            plan[k] = (*plan[k][:5], False, None, *plan[k][7:])
            normTypes[k] = None
            ratios[k] = (1, 1)
    return marks, normTypes, ratios
