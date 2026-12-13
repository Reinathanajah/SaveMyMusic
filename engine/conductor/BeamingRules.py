from __future__ import annotations

from dataclasses import dataclass

_BEAM_LEVELS: dict[str, int] = {
    "eighth": 1,
    "16th": 2,
    "32nd": 3,
}


@dataclass(frozen=True)
class BeamableToken:
    """Single emitted non-chord rhythmic slot inside one voice of one measure."""

    startDiv: int
    durationDiv: int
    noteType: str
    isRest: bool = False


def meterBeatGroupsDivs(
    timeSigNum: int,
    timeSigDen: int,
    divisions: int = 24,
) -> list[tuple[int, int]]:
    """
    Return standard musical engraving beaming groups (start_div, end_div) for one measure.
      - 4/4 (96 divs): 4 quarter-beat groups [0..24, 24..48, 48..72, 72..96]
        (strictly prevents beaming across the central beat 2 -> beat 3 boundary)
      - 3/4 (72 divs): [0..24, 24..48, 48..72]
      - 2/4 (48 divs): [0..24, 24..48]
      - 6/8 (72 divs): compound duple [0..36, 36..72] (two dotted-quarter groups of 3 eighths)
      - 9/8 (108 divs): compound triple [0..36, 36..72, 72..108]
      - 12/8 (144 divs): compound quadruple [0..36, 36..72, 72..108, 108..144]
      - 5/4 (120 divs): standard quarter beat groups [0..24, 24..48, 48..72, 72..96, 96..120]
    """
    measureDivs = int(round(timeSigNum * (4.0 / timeSigDen) * divisions))
    # Compound meters (6/8, 9/8, 12/8, etc.): group by dotted quarter = 3 eighth notes
    if timeSigDen == 8 and timeSigNum >= 6 and timeSigNum % 3 == 0:
        groupSize = int(round(1.5 * divisions))  # 36 divs
    elif timeSigDen == 4:
        groupSize = divisions  # 24 divs (quarter beat)
    elif timeSigDen == 2:
        groupSize = 2 * divisions  # 48 divs (half beat in 2/2)
    else:
        groupSize = max(divisions // 2, int(round((4.0 / max(1, timeSigDen)) * divisions)))

    groups: list[tuple[int, int]] = []
    cur = 0
    while cur < measureDivs:
        nxt = min(measureDivs, cur + groupSize)
        groups.append((cur, nxt))
        cur = nxt
    return groups


def _groupIndexForToken(
    token: BeamableToken,
    groups: list[tuple[int, int]],
) -> int:
    for idx, (g0, g1) in enumerate(groups):
        if token.startDiv >= g0 and (token.startDiv + token.durationDiv) <= g1:
            return idx
    # Token spans across a group boundary -> cannot be beamed across boundary
    return -1


def _collectBeamableRuns(
    tokens: list[BeamableToken],
    groups: list[tuple[int, int]],
) -> list[list[int]]:
    """Identify contiguous runs of beamable non-rest tokens strictly inside the same beat group."""
    runs: list[list[int]] = []
    curRun: list[int] = []
    curGroup = -1

    for idx, tok in enumerate(tokens):
        lvl = 0 if tok.isRest else _BEAM_LEVELS.get(tok.noteType, 0)
        grp = _groupIndexForToken(tok, groups) if lvl > 0 else -1
        if lvl > 0 and grp >= 0:
            if curRun and grp == curGroup:
                curRun.append(idx)
            else:
                if len(curRun) >= 2:
                    runs.append(curRun)
                curRun = [idx]
                curGroup = grp
        else:
            if len(curRun) >= 2:
                runs.append(curRun)
            curRun = []
            curGroup = -1
    if len(curRun) >= 2:
        runs.append(curRun)
    return runs


def _beamValueForPosition(pos: int, prevHas: bool, nextHas: bool) -> str:
    if prevHas and nextHas:
        return "continue"
    if not prevHas and nextHas:
        return "begin"
    if prevHas and not nextHas:
        return "end"
    # Single shorter subdivision inside a longer beamed group -> hook
    return "forward hook" if pos == 0 else "backward hook"


def _annotateRunBeams(
    run: list[int],
    tokens: list[BeamableToken],
    out: list[list[tuple[int, str]]],
) -> None:
    """Assign beam values for every beam level (1 = eighth, 2 = 16th, 3 = 32nd) inside one run."""
    maxLvl = max(_BEAM_LEVELS.get(tokens[i].noteType, 0) for i in run)
    runLen = len(run)
    for level in range(1, maxLvl + 1):
        for pos, tokIdx in enumerate(run):
            tokLvl = _BEAM_LEVELS.get(tokens[tokIdx].noteType, 0)
            if tokLvl < level:
                continue
            prevHas = pos > 0 and _BEAM_LEVELS.get(tokens[run[pos - 1]].noteType, 0) >= level
            nextHas = (
                pos < runLen - 1
                and _BEAM_LEVELS.get(tokens[run[pos + 1]].noteType, 0) >= level
            )
            out[tokIdx].append((level, _beamValueForPosition(pos, prevHas, nextHas)))


def computeMeasureBeams(
    tokens: list[BeamableToken],
    timeSigNum: int,
    timeSigDen: int,
    divisions: int = 24,
) -> list[list[tuple[int, str]]]:
    """
    Compute MusicXML `<beam number="level">begin|continue|end|forward hook|backward hook</beam>`
    annotations for each token in `tokens`.
    Returns a parallel list of `[(beam_level, beam_value), ...]` per token.
    """
    n = len(tokens)
    out: list[list[tuple[int, str]]] = [[] for _ in range(n)]
    if n < 2:
        return out

    groups = meterBeatGroupsDivs(timeSigNum, timeSigDen, divisions=divisions)
    runs = _collectBeamableRuns(tokens, groups)
    for run in runs:
        _annotateRunBeams(run, tokens, out)

    return out
