"""Pure Music-Theory Harmonic Pitch-Spelling Viterbi DP and key-aware MIDI spelling."""
from __future__ import annotations

import numpy as np

_STEP_NAT_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_LETTER_IDX: dict[str, int] = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
_LETTER_BASE_TPC: dict[str, int] = {"F": -1, "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5}
_SHARP_LETTERS: tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_LETTERS: tuple[str, ...] = ("B", "E", "A", "D", "G", "C", "F")
_MINOR_SUBTONIC_BY_FIFTHS: tuple[str, ...] = ("G", "D", "A", "E", "B", "F", "C")
_WHITE_ENHARMONICS: frozenset[tuple[str, int]] = frozenset({("E", 1), ("B", 1), ("C", -1), ("F", -1)})
_STEP_ALTER_SHARP: list[tuple[str, int]] = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
]
_STEP_ALTER_FLAT: list[tuple[str, int]] = [
    ("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
    ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
]
_STEP_ALTER_AMINOR: list[tuple[str, int]] = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("B", -1), ("B", 0),
]
_VERTICAL_INTERVAL_COSTS: dict[int, tuple[int, float, float]] = {
    3: (2, -1.35, 1.50),
    4: (2, -1.35, 1.50),
    5: (3, -0.50, 0.50),
    7: (4, -0.80, 1.20),
    8: (5, -0.95, 1.15),
    9: (5, -0.95, 1.15),
}

SpellingCand = tuple[str, int, int]


def _keyDiatonicAndLeadingMaps(
    keyFifths: int,
    keyMode: str,
) -> tuple[dict[int, tuple[str, int]], tuple[int, tuple[str, int]] | None]:
    letterAlters: dict[str, int] = {letter: 0 for letter in _STEP_NAT_PC}
    if keyFifths > 0:
        for letter in _SHARP_LETTERS[:keyFifths]:
            letterAlters[letter] = 1
    elif keyFifths < 0:
        for letter in _FLAT_LETTERS[:-keyFifths]:
            letterAlters[letter] = -1

    diatonicMap = {
        (_STEP_NAT_PC[letter] + alt) % 12: (letter, alt)
        for letter, alt in letterAlters.items()
    }
    if keyMode != "minor":
        return diatonicMap, None
    subLetter = _MINOR_SUBTONIC_BY_FIFTHS[keyFifths % 7]
    leadAlter = letterAlters[subLetter] + 1
    leadPc = (_STEP_NAT_PC[subLetter] + leadAlter) % 12
    return diatonicMap, (leadPc, (subLetter, leadAlter))


def _validateSpellingInputs(
    midi: int,
    keyFifths: int,
    keyMode: str,
    melodicDir: int,
) -> tuple[int, int, int]:
    if isinstance(midi, bool) or not isinstance(midi, (int, np.integer)) or not (0 <= int(midi) <= 127):
        raise ValueError(f"midi must be an integer in [0, 127], got {midi!r}")
    if isinstance(keyFifths, bool) or not isinstance(keyFifths, (int, np.integer)) or not (-7 <= int(keyFifths) <= 7):
        raise ValueError(f"keyFifths must be an integer in [-7, 7], got {keyFifths!r}")
    if keyMode not in ("major", "minor"):
        raise ValueError(f"keyMode must be 'major' or 'minor', got {keyMode!r}")
    if isinstance(melodicDir, bool) or not isinstance(melodicDir, (int, np.integer)):
        raise ValueError(f"melodicDir must be an integer, got {melodicDir!r}")
    return int(midi), int(keyFifths), int(melodicDir)


def midiToStepAlterOctave(
    midi: int,
    keyFifths: int = 0,
    keyMode: str = "major",
    melodicDir: int = 0,
) -> tuple[str, int, int]:
    """Convert MIDI pitch to MusicXML (step, alter, octave) with key-aware voice-leading spelling."""
    midiInt, fifthsInt, dirInt = _validateSpellingInputs(midi, keyFifths, keyMode, melodicDir)
    pc = midiInt % 12
    diatonicMap, hmLeading = _keyDiatonicAndLeadingMaps(fifthsInt, keyMode)

    if pc in diatonicMap:
        step, alter = diatonicMap[pc]
    elif hmLeading is not None and pc == hmLeading[0]:
        step, alter = hmLeading[1]
    elif dirInt != 0:
        step, alter = _STEP_ALTER_SHARP[pc] if dirInt > 0 else _STEP_ALTER_FLAT[pc]
    elif fifthsInt < 0:
        step, alter = _STEP_ALTER_FLAT[pc]
    elif fifthsInt > 1:
        step, alter = _STEP_ALTER_SHARP[pc]
    else:
        step, alter = _STEP_ALTER_AMINOR[pc]

    octave = ((midiInt - _STEP_NAT_PC[step] - alter) // 12) - 1
    return step, alter, octave


def _buildCandidatesByPc() -> tuple[dict[int, tuple[SpellingCand, ...]], dict[int, tuple[SpellingCand, ...]]]:
    full: dict[int, list[SpellingCand]] = {pc: [] for pc in range(12)}
    simple: dict[int, list[SpellingCand]] = {pc: [] for pc in range(12)}
    for step, natPc in _STEP_NAT_PC.items():
        baseTpc = _LETTER_BASE_TPC[step]
        for alter in (-2, -1, 0, 1, 2):
            pc = (natPc + alter) % 12
            cand = (step, alter, baseTpc + 7 * alter)
            full[pc].append(cand)
            if -1 <= alter <= 1:
                simple[pc].append(cand)
    return (
        {pc: tuple(v) for pc, v in full.items()},
        {pc: tuple(v) for pc, v in simple.items()},
    )


_CANDS_FULL, _CANDS_SIMPLE = _buildCandidatesByPc()


def _keyScaleInfo(keyFifths: int, keyMode: str) -> tuple[float, set[tuple[str, int]], tuple[str, int] | None]:
    f = max(-7, min(7, int(keyFifths)))
    alters = {lt: 0 for lt in _STEP_NAT_PC}
    if f > 0:
        for lt in _SHARP_LETTERS[:f]:
            alters[lt] = 1
    elif f < 0:
        for lt in _FLAT_LETTERS[:-f]:
            alters[lt] = -1
    diatonic = set(alters.items())
    if keyMode != "minor":
        return float(f) + 1.5, diatonic, None
    sub = _MINOR_SUBTONIC_BY_FIFTHS[f % 7]
    return float(f) + 2.0, diatonic, (sub, alters[sub] + 1)


def _unaryPitchCost(
    cand: SpellingCand,
    keyCenter: float,
    diatonic: set[tuple[str, int]],
    leadTone: tuple[str, int] | None,
) -> float:
    step, alter, tpc = cand
    cost = 0.24 * abs(float(tpc) - keyCenter)
    if (step, alter) in diatonic:
        cost -= 0.55
    elif leadTone is not None and (step, alter) == leadTone:
        cost -= 1.45
    if abs(alter) == 1:
        cost += 0.10
        if (step, alter) in _WHITE_ENHARMONICS:
            cost += 0.25
    elif abs(alter) == 2:
        cost += 0.85
    return cost


def _pairVerticalCost(pLo: int, cLo: SpellingCand, pHi: int, cHi: SpellingCand) -> float:
    semi = (pHi - pLo) % 12
    diat = (_LETTER_IDX[cHi[0]] - _LETTER_IDX[cLo[0]]) % 7
    if semi == 0:
        return 0.0 if cLo[0] == cHi[0] and cLo[1] == cHi[1] else 2.50
    if semi == 6:
        return -0.75 if (diat == 4 and cLo[1] >= 0 and cHi[1] <= 0) else 0.0
    spec = _VERTICAL_INTERVAL_COSTS.get(semi)
    if spec is None:
        return 0.0
    return spec[1] if diat == spec[0] else spec[2]


def _buildSliceStates(
    pitches: list[int],
    candTable: dict[int, tuple[SpellingCand, ...]],
    keyCenter: float,
    diatonic: set[tuple[str, int]],
    leadTone: tuple[str, int] | None,
    beamWidth: int = 10,
) -> list[tuple[float, tuple[SpellingCand, ...]]]:
    beam: list[tuple[float, tuple[SpellingCand, ...]]] = [(0.0, ())]
    for idx, p in enumerate(pitches):
        nxt: list[tuple[float, tuple[SpellingCand, ...]]] = []
        for accCost, chosen in beam:
            for c in candTable[int(p) % 12]:
                stepCost = _unaryPitchCost(c, keyCenter, diatonic, leadTone)
                for j in range(idx):
                    pPrev = pitches[j]
                    cPrev = chosen[j]
                    if pPrev <= p:
                        stepCost += _pairVerticalCost(pPrev, cPrev, p, c)
                    else:
                        stepCost += _pairVerticalCost(p, c, pPrev, cPrev)
                nxt.append((accCost + stepCost, (*chosen, c)))
        nxt.sort(key=lambda item: (item[0], item[1]))
        beam = nxt[:beamWidth]
    return beam


def _stepDirectionMatches(dp: int, dLet: int) -> bool:
    return (dp > 0 and dLet == 1) or (dp < 0 and dLet == 6)


def _pairTransitionCost(pPrev: int, cPrev: SpellingCand, pCur: int, cCur: SpellingCand) -> float:
    dp = pCur - pPrev
    if dp == 0:
        return 0.0 if cPrev[:2] == cCur[:2] else 2.40
    dLet = (_LETTER_IDX[cCur[0]] - _LETTER_IDX[cPrev[0]]) % 7
    if abs(dp) == 1:
        dirBias = 0.0
        if cPrev[1] == 0 and cCur[1] != 0:
            sameDir = (dp > 0 and cCur[1] > 0) or (dp < 0 and cCur[1] < 0)
            dirBias = -0.35 if sameDir else 0.75
        if _stepDirectionMatches(dp, dLet):
            return -1.55 + dirBias
        if dLet != 0:
            return 3.00
        introduces = (
            (dp > 0 and cPrev[1] >= 0 and cCur[1] > cPrev[1])
            or (dp < 0 and cPrev[1] <= 0 and cCur[1] < cPrev[1])
        )
        if introduces:
            return 0.05 + dirBias
        cancels = (
            (dp < 0 and cPrev[1] > 0 and cCur[1] == cPrev[1] - 1)
            or (dp > 0 and cPrev[1] < 0 and cCur[1] == cPrev[1] + 1)
        )
        return (0.65 if cancels else 1.65) + dirBias
    if abs(dp) == 2:
        return -0.45 if _stepDirectionMatches(dp, dLet) else 0.80
    return 0.06 * abs(float(cCur[2] - cPrev[2]))


def _sliceTransitionCost(
    prevPitches: list[int],
    prevState: tuple[SpellingCand, ...],
    curPitches: list[int],
    curState: tuple[SpellingCand, ...],
) -> float:
    if not prevPitches or not curPitches:
        return 0.0
    total = 0.0
    for pCur, cCur in zip(curPitches, curState):
        bestJ = min(range(len(prevPitches)), key=lambda j: abs(pCur - prevPitches[j]))
        total += _pairTransitionCost(prevPitches[bestJ], prevState[bestJ], pCur, cCur)
    return total


def _toStepAlterOctave(midi: int, cand: SpellingCand) -> tuple[str, int, int]:
    step, alter, _ = cand
    octave = ((int(midi) - _STEP_NAT_PC[step] - alter) // 12) - 1
    return step, alter, octave


def spellPitchSequenceViterbi(
    chordSlices: list[list[int]],
    keyFifths: int = 0,
    keyMode: str = "major",
    allowDoubleAccidentals: bool = True,
) -> list[list[tuple[str, int, int]]]:
    """Spell a chronological sequence of chord pitch slices via Viterbi DP over `alter in {-2..+2}`."""
    if not chordSlices:
        return []
    candTable = _CANDS_FULL if allowDoubleAccidentals else _CANDS_SIMPLE
    keyCenter, diatonic, leadTone = _keyScaleInfo(keyFifths, keyMode)
    allStates = [_buildSliceStates(sl, candTable, keyCenter, diatonic, leadTone) for sl in chordSlices]
    nSteps = len(chordSlices)
    dpCosts: list[list[float]] = [[u for u, _ in allStates[0]]]
    backPtrs: list[list[int]] = [[-1] * len(allStates[0])]
    for t in range(1, nSteps):
        prevP = chordSlices[t - 1]
        curP = chordSlices[t]
        prevStates = allStates[t - 1]
        curStates = allStates[t]
        prevDp = dpCosts[t - 1]
        curDp: list[float] = []
        curBp: list[int] = []
        for uCost, cState in curStates:
            bestVal = 1e18
            bestIdx = 0
            for pi, (_, pState) in enumerate(prevStates):
                candVal = prevDp[pi] + uCost + _sliceTransitionCost(prevP, pState, curP, cState)
                if candVal < bestVal:
                    bestVal = candVal
                    bestIdx = pi
            curDp.append(bestVal)
            curBp.append(bestIdx)
        dpCosts.append(curDp)
        backPtrs.append(curBp)
    chosenIdx = [0] * nSteps
    chosenIdx[-1] = min(range(len(dpCosts[-1])), key=lambda i: dpCosts[-1][i])
    for t in range(nSteps - 2, -1, -1):
        chosenIdx[t] = backPtrs[t + 1][chosenIdx[t + 1]]
    return [
        [_toStepAlterOctave(p, c) for p, c in zip(chordSlices[t], allStates[t][chosenIdx[t]][1])]
        for t in range(nSteps)
    ]


def reconcileSpellingFifths(localFifths: int, printedFifths: int) -> int:
    """Reconcile suppressed local fifths against printed key signature across enharmonic seam."""
    loc = int(localFifths)
    pr = int(printedFifths)
    if abs(loc - pr) < 6:
        return loc
    shifted = loc + 12 if loc < pr else loc - 12
    if -7 <= shifted <= 7 and abs(shifted - pr) <= 3:
        return shifted
    return pr


def spellMeasurePlan(
    plan: list[tuple],
    keyFifths: int = 0,
    keyMode: str = "major",
) -> dict[int, list[tuple[str, int, int]]]:
    """Spell all pitched tokens in a MeasureXMLEmitter voice plan with tied-note invariance."""
    tokIndices: list[int] = []
    slices: list[list[int]] = []
    for tokIdx, tok in enumerate(plan):
        if not tok[0] and tok[10]:
            tokIndices.append(tokIdx)
            slices.append([int(cs[0]) for cs in tok[10]])
    if not slices:
        return {}
    spelled = spellPitchSequenceViterbi(slices, keyFifths=keyFifths, keyMode=keyMode)
    out: dict[int, list[tuple[str, int, int]]] = {}
    tiedSpelling: dict[int, tuple[str, int, int]] = {}
    for tokIdx, spList in zip(tokIndices, spelled):
        resolved: list[tuple[str, int, int]] = []
        for cs, sp in zip(plan[tokIdx][10], spList):
            pitch = int(cs[0])
            tsStart = bool(cs[1])
            tsStop = bool(cs[2])
            effSp = tiedSpelling[pitch] if (tsStop and pitch in tiedSpelling) else sp
            if tsStart:
                tiedSpelling[pitch] = effSp
            resolved.append(effSp)
        out[tokIdx] = resolved
    return out
