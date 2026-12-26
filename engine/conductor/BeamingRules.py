from __future__ import annotations

from dataclasses import dataclass

_BEAM_LEVELS: dict[str, int] = {
    "eighth": 1,
    "16th": 2,
    "32nd": 3,
    "64th": 4,
    "128th": 5,
}

_ADDITIVE_GROUP_TABLE: dict[int, tuple[int, ...]] = {
    1: (1,),
    2: (2,),
    4: (2, 2),
    5: (3, 2),
    7: (2, 2, 3),
    8: (3, 3, 2),
    10: (3, 3, 2, 2),
    11: (3, 3, 3, 2),
}


@dataclass(frozen=True)
class BeamableToken:
    """Single emitted non-chord rhythmic slot inside one voice of one measure."""

    startDiv: int
    durationDiv: int
    noteType: str
    isRest: bool = False
    tupletGroup: str | int | None = None
    breakBefore: bool = False

    def __post_init__(self) -> None:
        if self.startDiv < 0:
            raise ValueError(f"BeamableToken.startDiv must be >= 0, got {self.startDiv}")
        if self.durationDiv <= 0:
            raise ValueError(f"BeamableToken.durationDiv must be > 0, got {self.durationDiv}")


def _beamLevel(noteType: str) -> int:
    return _BEAM_LEVELS.get(noteType.lower(), 0)


def _tupletKey(tok: BeamableToken) -> object:
    tg = getattr(tok, "tupletGroup", None)
    if tg is not None:
        return ("tg", tg)
    isTrip = getattr(tok, "isTriplet", None)
    if isTrip is not None:
        return ("trip", bool(isTrip))
    return None


def _additiveUnitCounts(timeSigNum: int) -> list[int]:
    if timeSigNum % 3 == 0:
        return [3] * (timeSigNum // 3)
    if timeSigNum in _ADDITIVE_GROUP_TABLE:
        return list(_ADDITIVE_GROUP_TABLE[timeSigNum])
    out: list[int] = []
    rem = timeSigNum
    while rem > 4:
        out.append(3)
        rem -= 3
    if rem == 4:
        out.extend([2, 2])
    elif rem > 0:
        out.append(rem)
    return out


def meterBeatGroupsDivs(
    timeSigNum: int,
    timeSigDen: int,
    divisions: int = 24,
) -> list[tuple[int, int]]:
    """
    Return standard musical engraving beaming groups `(startDiv, endDiv)` for one measure.
      - Simple /4 meters (4/4, 3/4, 2/4, 5/4): quarter-beat groups (`divisions` each)
      - Compound & additive /8 meters (3/8, 6/8, 9/8, 12/8, 2/8, 4/8, 5/8=3+2, 7/8=2+2+3, 8/8=3+3+2, ...)
      - Compound & additive /16 meters (3/16, 6/16, 9/16, 12/16, ...)
      - Alla breve /2 meters (2/2, 3/2): half-note beat groups (`2 * divisions` each)
    """
    if timeSigNum <= 0 or timeSigDen <= 0 or divisions <= 0:
        raise ValueError(
            f"timeSigNum, timeSigDen, and divisions must all be > 0, got {timeSigNum}/{timeSigDen} div={divisions}"
        )
    unitDiv = (4.0 / float(timeSigDen)) * float(divisions)
    measureDivs = max(1, int(round(float(timeSigNum) * unitDiv)))

    if timeSigDen in (8, 16):
        unitCounts = _additiveUnitCounts(timeSigNum)
    else:
        unitCounts = [1] * timeSigNum

    groups: list[tuple[int, int]] = []
    cumUnits = 0
    cur = 0
    for cnt in unitCounts:
        cumUnits += cnt
        nxt = min(measureDivs, int(round(float(cumUnits) * unitDiv)))
        if nxt > cur:
            groups.append((cur, nxt))
            cur = nxt
    if cur < measureDivs:
        groups.append((cur, measureDivs))
    return groups


def _groupIndexForToken(
    token: BeamableToken,
    groups: list[tuple[int, int]],
) -> int:
    endDiv = token.startDiv + token.durationDiv
    for idx, (g0, g1) in enumerate(groups):
        if token.startDiv >= g0 and endDiv <= g1:
            return idx
    # Token spans across a group boundary -> cannot be beamed across boundary
    return -1


def _collectBeamableRuns(
    tokens: list[BeamableToken],
    groups: list[tuple[int, int]],
) -> list[tuple[list[int], int]]:
    """Identify contiguous, same-group, same-tuplet runs of beamable non-rest tokens (chronologically sorted)."""
    ordered = sorted(range(len(tokens)), key=lambda i: (tokens[i].startDiv, i))
    runs: list[tuple[list[int], int]] = []
    curRun: list[int] = []
    curGroup = -1
    curTuplet: object = None
    prevEnd = -1

    for idx in ordered:
        tok = tokens[idx]
        lvl = 0 if tok.isRest else _beamLevel(tok.noteType)
        grp = _groupIndexForToken(tok, groups) if lvl > 0 else -1
        tKey = _tupletKey(tok)
        if lvl > 0 and grp >= 0:
            contiguous = (
                bool(curRun)
                and not tok.breakBefore
                and grp == curGroup
                and tok.startDiv == prevEnd
                and tKey == curTuplet
            )
            if contiguous:
                curRun.append(idx)
            else:
                if len(curRun) >= 2:
                    runs.append((curRun, curGroup))
                curRun = [idx]
                curGroup = grp
                curTuplet = tKey
            prevEnd = tok.startDiv + tok.durationDiv
        else:
            if len(curRun) >= 2:
                runs.append((curRun, curGroup))
            curRun = []
            curGroup = -1
            curTuplet = None
            prevEnd = -1
    if len(curRun) >= 2:
        runs.append((curRun, curGroup))
    return runs


def _beamValueForPosition(
    pos: int,
    prevHas: bool,
    nextHas: bool,
    *,
    preferForward: bool = False,
) -> str:
    if prevHas and nextHas:
        return "continue"
    if not prevHas and nextHas:
        return "begin"
    if prevHas and not nextHas:
        return "end"
    # Single shorter subdivision inside a longer beamed group -> hook
    return "forward hook" if (pos == 0 or preferForward) else "backward hook"


def _secondaryBreakUnit(groupLen: int, divisions: int, maxLvl: int) -> int:
    if groupLen >= 2 * divisions:
        return max(1, divisions)
    if groupLen > divisions or maxLvl >= 3:
        return max(1, divisions // 2)
    return 0


def _shouldBreakSecondary(
    level: int,
    prevTok: BeamableToken,
    curTok: BeamableToken,
    g0: int,
    secUnit: int,
) -> bool:
    if level < 2 or secUnit <= 0:
        return False
    return (
        curTok.startDiv > g0
        and (curTok.startDiv - g0) % secUnit == 0
        and (prevTok.startDiv + prevTok.durationDiv) == curTok.startDiv
    )


def _preferForwardHook(
    pos: int,
    runLen: int,
    tok: BeamableToken,
    prevTok: BeamableToken | None,
    nextTok: BeamableToken | None,
    g0: int,
    hookUnit: int,
) -> bool:
    if pos == 0:
        return True
    if pos == runLen - 1:
        return False
    if hookUnit > 0:
        if (tok.startDiv - g0) % hookUnit == 0:
            return True
        if (tok.startDiv + tok.durationDiv - g0) % hookUnit == 0:
            return False
    prevLvl = _beamLevel(prevTok.noteType) if prevTok is not None else 0
    nextLvl = _beamLevel(nextTok.noteType) if nextTok is not None else 0
    return nextLvl > prevLvl


def _annotateRunBeams(
    run: list[int],
    tokens: list[BeamableToken],
    out: list[list[tuple[int, str]]],
    groupSpan: tuple[int, int] = (0, 24),
    divisions: int = 24,
) -> None:
    """Assign beam values for every beam level (1=eighth .. 5=128th) inside one contiguous run."""
    maxLvl = max(_beamLevel(tokens[i].noteType) for i in run)
    runLen = len(run)
    g0, g1 = groupSpan
    groupLen = g1 - g0
    secUnit = _secondaryBreakUnit(groupLen, divisions, maxLvl)
    hookUnit = max(1, divisions) if groupLen >= 2 * divisions else max(1, divisions // 2)

    for level in range(1, maxLvl + 1):
        for pos, tokIdx in enumerate(run):
            tok = tokens[tokIdx]
            if _beamLevel(tok.noteType) < level:
                continue
            prevTok = tokens[run[pos - 1]] if pos > 0 else None
            nextTok = tokens[run[pos + 1]] if pos < runLen - 1 else None
            prevHas = (
                prevTok is not None
                and _beamLevel(prevTok.noteType) >= level
                and not _shouldBreakSecondary(level, prevTok, tok, g0, secUnit)
            )
            nextHas = (
                nextTok is not None
                and _beamLevel(nextTok.noteType) >= level
                and not _shouldBreakSecondary(level, tok, nextTok, g0, secUnit)
            )
            prefFwd = _preferForwardHook(pos, runLen, tok, prevTok, nextTok, g0, hookUnit)
            out[tokIdx].append((level, _beamValueForPosition(pos, prevHas, nextHas, preferForward=prefFwd)))


def computeMeasureBeams(
    tokens: list[BeamableToken],
    timeSigNum: int,
    timeSigDen: int,
    divisions: int = 24,
) -> list[list[tuple[int, str]]]:
    """
    Compute MusicXML `<beam number="level">begin|continue|end|forward hook|backward hook</beam>`
    annotations for each token in `tokens`.
    Returns a parallel list of `[(beamLevel, beamValue), ...]` aligned with the caller's input order.
    """
    n = len(tokens)
    out: list[list[tuple[int, str]]] = [[] for _ in range(n)]
    if n < 2:
        return out

    groups = meterBeatGroupsDivs(timeSigNum, timeSigDen, divisions=divisions)
    runs = _collectBeamableRuns(tokens, groups)
    for run, grpIdx in runs:
        _annotateRunBeams(run, tokens, out, groupSpan=groups[grpIdx], divisions=divisions)

    return out
