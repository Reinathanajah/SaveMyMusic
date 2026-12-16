from __future__ import annotations

# Exact binary duration table in units of `divisions_per_quarter = 24`
# (duration_divs, note_type, dots)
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

_VALID_DYNAMICS = {"ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"}

# Empirically measured MuseScore 4.7.8 `<fermata/>` playback timeStretch factor
MUSESCORE_FERMATA_STRETCH: float = 2.0

# (duration_divs, note_type, dots, is_triplet, triplet_normal_type)
_DurationChunk = tuple[int, str, int, bool, str | None]

# Event tuple: (start_div, end_div, midi_pitch, tied_from_prev, tied_to_next, dynamic, articulation, velocity, is_advisory_red)
_MeasureEvent = tuple[int, int, int, bool, bool, str, str, int, bool]


def computeTokenEffectiveTempo(
    posDiv: int,
    durDivs: int,
    measureBeatTempos: dict[int, float],
    divisions: int = 24,
    fallbackBpm: float = 100.0,
    isFermata: bool = False,
    fermataStretch: float = MUSESCORE_FERMATA_STRETCH,
) -> float:
    """F14 Exact Duration-Aware Token Tempo & Fermata Compensator."""
    if durDivs <= 0:
        return round(float(max(12.0, min(480.0, fallbackBpm))), 2)

    endDiv = posDiv + durDivs
    bStart = posDiv // divisions
    bEnd = (endDiv - 1) // divisions
    targetSec = 0.0
    for bIdx in range(bStart, bEnd + 1):
        ov = max(0, min(endDiv, (bIdx + 1) * divisions) - max(posDiv, bIdx * divisions))
        if ov <= 0:
            continue
        bpmB = max(12.0, min(480.0, float(measureBeatTempos.get(bIdx * divisions, fallbackBpm))))
        targetSec += (ov / float(divisions)) * (60.0 / bpmB)

    if targetSec <= 1e-6:
        return round(float(max(12.0, min(480.0, fallbackBpm))), 2)

    msBeats = (durDivs / float(divisions)) * (float(fermataStretch) if isFermata else 1.0)
    return round(float(max(12.0, min(480.0, 60.0 * msBeats / targetSec))), 2)


def _peelTripletRemainder(rem: int, tripletBase: str | None) -> tuple[int, list[_DurationChunk], bool]:
    """Peel a leading tuplet chunk when `rem % 3 != 0`; returns `(new_rem, prefix, early_return)`."""
    if rem % 3 == 2:
        if rem >= 8:
            base = tripletBase if tripletBase in ("16th", "eighth") else "eighth"
            return rem - 8, [(8, "eighth", 0, True, base)], False
        return 0, [(3, "32nd", 0, False, None)], True
    if rem % 3 == 1:
        if rem >= 16 and (rem - 16) % 6 == 0 and tripletBase != "16th":
            return rem - 16, [(16, "quarter", 0, True, "eighth")], False
        if rem >= 4:
            return rem - 4, [(4, "16th", 0, True, "16th")], False
        return 0, [(3, "32nd", 0, False, None)], True
    return rem, [], False


def _absorbRest32ndTail(parts: list[_DurationChunk], rem: int) -> int:
    if rem != 3 or not parts:
        return rem
    lastD, _, _, lastTr, _ = parts[-1]
    if lastD == 6 and not lastTr:
        parts[-1] = (9, "16th", 1, False, None)
        return 0
    if lastD == 12 and not lastTr:
        parts[-1] = (9, "16th", 1, False, None)
        parts.append((6, "16th", 0, False, None))
        return 0
    return rem


def _appendBinaryChunks(parts: list[_DurationChunk], rem: int, skip32nd: bool) -> int:
    for dVal, nType, dots in _DURATION_TABLE:
        if skip32nd and dVal == 3:
            continue
        while rem >= dVal:
            parts.append((dVal, nType, dots, False, None))
            rem -= dVal
    return rem


def _decomposeDuration(
    divs: int,
    isRest: bool = False,
    tripletBase: str | None = None,
) -> list[_DurationChunk]:
    """Decompose any positive integer duration (24/quarter divs) into valid MusicXML note types."""
    rem = int(divs)
    if rem <= 0:
        return []
    if rem == 4:
        return [(4, "16th", 0, True, "16th")]
    if rem == 8:
        base = tripletBase if tripletBase in ("16th", "eighth") else "eighth"
        return [(8, "eighth", 0, True, base)]
    if rem == 16:
        return [(16, "quarter", 0, True, "eighth")]

    rem, parts, early = _peelTripletRemainder(rem, tripletBase)
    if early:
        return parts
    rem = _appendBinaryChunks(parts, rem, skip32nd=isRest)
    if isRest:
        rem = _absorbRest32ndTail(parts, rem)
    if rem > 0:
        _appendBinaryChunks(parts, rem, skip32nd=False)
    return parts or [(6, "16th", 0, False, None)]


def _isHalfBeatTripletSpan(startDiv: int, endDiv: int, dur: int) -> bool:
    if dur == 4:
        return True
    if startDiv % 12 in (4, 8) and (startDiv % 24 in (4, 12, 20) or endDiv % 24 in (4, 12, 20)):
        return True
    return endDiv % 12 in (4, 8) and (endDiv % 24 in (4, 12, 20))


def _decomposeTupletContained(
    startDiv: int,
    endDiv: int,
    dur: int,
    measureDivs: int,
    timeSigNum: int,
    timeSigDen: int,
    isRest: bool,
) -> list[_DurationChunk]:
    boundStep = 12 if _isHalfBeatTripletSpan(startDiv, endDiv, dur) else 24
    tBase = "16th" if boundStep == 12 else "eighth"
    cuts: list[int] = [startDiv]
    nxtB = ((startDiv // boundStep) + 1) * boundStep
    while nxtB < endDiv:
        cuts.append(nxtB)
        nxtB += boundStep
    cuts.append(endDiv)
    if len(cuts) <= 2:
        return _decomposeDuration(dur, isRest=isRest, tripletBase=tBase)

    out: list[_DurationChunk] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if (a % 3 != 0) or (b % 3 != 0) or ((b - a) % 3 != 0):
            out.extend(_decomposeDuration(b - a, isRest=isRest, tripletBase=tBase))
        else:
            out.extend(_decomposeWithMidpoint(a, b - a, measureDivs, timeSigNum, timeSigDen, isRest=isRest))
    return out


def _decomposeWithMidpoint(
    startDiv: int,
    dur: int,
    measureDivs: int,
    timeSigNum: int,
    timeSigDen: int,
    isRest: bool = False,
) -> list[_DurationChunk]:
    """Decompose `(start_div, dur)` respecting strict tuplet-boundary containment and 4/4 midpoint."""
    endDiv = startDiv + dur
    if (startDiv % 3 != 0) or (endDiv % 3 != 0) or (dur % 3 != 0):
        return _decomposeTupletContained(startDiv, endDiv, dur, measureDivs, timeSigNum, timeSigDen, isRest)

    if timeSigNum == 4 and timeSigDen == 4 and measureDivs == 96 and startDiv < 48 < endDiv:
        allowedCross = (not isRest) and (startDiv, endDiv) in {(0, 96), (0, 72), (24, 72)}
        if not allowedCross:
            return _decomposeDuration(48 - startDiv, isRest=isRest) + _decomposeDuration(endDiv - 48, isRest=isRest)
    return _decomposeDuration(dur, isRest=isRest)


def _matchTupletSpan(plan: list[tuple], i: int, groupSpan: int) -> tuple[int, int]:
    j, acc = i, 0
    while j < len(plan) and plan[j][5] and acc < groupSpan:
        acc += plan[j][2]
        j += 1
    return j, acc


def _applyTupletRange(
    marks: list[str | None],
    normTypes: list[str | None],
    ratios: list[tuple[int, int]],
    i: int,
    j: int,
    ntype: str,
    ratio: tuple[int, int],
) -> None:
    marks[i], marks[j - 1] = "start", "stop"
    for k in range(i, j):
        normTypes[k] = ntype
        ratios[k] = ratio


def _tryMatchTupletAt(
    plan: list[tuple],
    i: int,
    marks: list[str | None],
    normTypes: list[str | None],
    ratios: list[tuple[int, int]],
) -> int:
    startPos = plan[i][1]
    if startPos % 24 == 0:
        j, acc = _matchTupletSpan(plan, i, 24)
        if acc == 24 and 4 <= (j - i) <= 6:
            durs = [plan[k][2] for k in range(i, j)]
            if max(durs) <= 8 and any(d == 4 for d in durs):
                _applyTupletRange(marks, normTypes, ratios, i, j, "16th", (6, 4))
                return j

    for groupSpan, ntype, maxAllowed in ((12, "16th", 8), (24, "eighth", 16)):
        if startPos % groupSpan != 0:
            continue
        j, acc = _matchTupletSpan(plan, i, groupSpan)
        if acc == groupSpan and (j - i) >= 2 and max(plan[k][2] for k in range(i, j)) <= maxAllowed:
            _applyTupletRange(marks, normTypes, ratios, i, j, ntype, (3, 2))
            return j
    return i + 1


def _computeTupletMarks(
    plan: list[tuple],
) -> tuple[list[str | None], list[str | None], list[tuple[int, int]]]:
    """Assign strictly valid `<tuplet type="start|stop"/>`, `normal_type`, and `(actual, normal)` ratios."""
    n = len(plan)
    marks: list[str | None] = [None] * n
    normTypes: list[str | None] = [entry[6] for entry in plan]
    ratios: list[tuple[int, int]] = [(3, 2)] * n
    i = 0
    while i < n:
        i = _tryMatchTupletAt(plan, i, marks, normTypes, ratios) if plan[i][5] else i + 1
    return marks, normTypes, ratios
