from __future__ import annotations

import math
from typing import Literal

from engine.Config import ConductorConfig
from engine.Schema import NoteEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat

DIVISIONS_PER_QUARTER = 24  # Exact LCM(4, 3, 6, 8) -> 1/16 (6), 1/12 (8), 1/24 sextuplet (4), 1/32 (3)

GridName = Literal["1/16", "1/12", "1/24", "1/32"]
_GRID_STEPS: dict[GridName, int] = {
    "1/16": 6,
    "1/12": 8,
    "1/24": 4,
    "1/32": 3,
}
# Strong engraving simplicity preference: default to crisp 1/16; only use 1/12 (triplet),
# 1/24 (sextuplet 16ths), or 1/32 when local onset density and timing truly require them!
_GRID_BASE_PENALTY: dict[GridName, float] = {
    "1/16": 0.000,
    "1/12": 0.022,
    "1/24": 0.055,
    "1/32": 0.140,
}
_GRIDS: tuple[GridName, ...] = ("1/16", "1/12", "1/24", "1/32")


def _snapBeatFractionError(fracBeats: float, stepDivs: int) -> float:
    """Mean quantization error (in quarter-note beat units) for a fractional beat position."""
    posDivs = fracBeats * DIVISIONS_PER_QUARTER
    snapped = round(posDivs / float(stepDivs)) * stepDivs
    return abs(posDivs - snapped) / float(DIVISIONS_PER_QUARTER)


def _clusterBeatOnsets(fracs: list[float], tolBeats: float = 0.065) -> list[float]:
    """Collapse simultaneous chord notes into unique rhythmic attack positions inside one beat."""
    if not fracs:
        return []
    ordered = sorted(fracs)
    centers: list[float] = []
    grp = [ordered[0]]
    for f in ordered[1:]:
        if f - grp[0] <= tolBeats:
            grp.append(f)
        else:
            centers.append(sum(grp) / float(len(grp)))
            grp = [f]
    centers.append(sum(grp) / float(len(grp)))
    return centers


def _shouldSplitAttackGroup(
    grp: list[tuple[float, int, float]],
    it: tuple[float, int, float],
    tolBeats: float,
    stepwiseTolBeats: float,
) -> bool:
    df = it[0] - grp[0][0]
    minDp = min(abs(it[1] - g[1]) for g in grp)
    # Never split ultra-tight rolled dyads (<= 0.034 beats) into separate rhythmic attacks
    if df <= stepwiseTolBeats:
        return False
    if minDp in (1, 2) and df > stepwiseTolBeats:
        return True
    if df <= tolBeats:
        bothShort = len(grp) == 1 and grp[0][2] < 0.115 and it[2] < 0.115
        return bool(bothShort and minDp <= 4 and df >= 0.042)
    return True


def _clusterBeatNoteAttacks(
    items: list[tuple[float, int, float]],  # (frac_in_beat, midi_pitch, duration_sec)
    tolBeats: float = 0.065,
    stepwiseTolBeats: float = 0.034,
) -> list[float]:
    """
    Pitch-motion-aware attack clustering inside one beat:
      - Simultaneous harmonic chords (`|dp| >= 3` or rolled dyads within `stepwise_tol_beats`
        ~15 ms at 120 BPM) collapse to 1 rhythmic attack so rolled intervals inside sextuplets
        NEVER inflate attack count from 6 -> 7..8 and trigger spurious `1/32` theft!
      - Rapid stepwise scales/chromatic runs (`|dp| in {1, 2}` separated by > `stepwise_tol_beats`)
        stay SEPARATE attacks so genuine 32nd-note scales (`dt ~ 0.10-0.125` beats) accurately
        count 7-8 attacks and unlock crisp `1/32` grids!
    """
    if not items:
        return []
    ordered = sorted(items, key=lambda x: (x[0], -x[1]))
    centers: list[float] = []
    grp: list[tuple[float, int, float]] = [ordered[0]]
    for it in ordered[1:]:
        if _shouldSplitAttackGroup(grp, it, tolBeats, stepwiseTolBeats):
            centers.append(sum(g[0] for g in grp) / float(len(grp)))
            grp = [it]
        else:
            grp.append(it)
    centers.append(sum(g[0] for g in grp) / float(len(grp)))
    return centers


def _bucketRawBeatOnsets(
    notes: list[NoteEvent],
    tempoBpm: float,
    nBeats: int,
    bts: list[float],
) -> list[list[tuple[float, int, float]]]:
    useDynamic = len(bts) >= 2
    secPerBeat = 60.0 / max(20.0, float(tempoBpm))
    rawBeatOnsets: list[list[tuple[float, int, float]]] = [[] for _ in range(nBeats)]
    for n in notes:
        beatPos = (
            mapTimeToFractionalBeat(n.onsetSec, bts, tempoBpm)
            if useDynamic
            else max(0.0, n.onsetSec / secPerBeat)
        )
        # Early-downbeat wraparound guard: prevents a slightly early downbeat (0.96..0.999)
        # from stealing Beat b+1's attack and falsely inflating Beat b's attack count!
        bIdx = min(nBeats - 1, max(0, int(math.floor(beatPos + 0.045))))
        frac = max(0.0, min(0.955, beatPos - bIdx))
        rawDur = float(n.rawDurationSec) if n.rawDurationSec is not None else float(n.durationSec)
        rawBeatOnsets[bIdx].append((frac, n.midiPitch, rawDur))
    return rawBeatOnsets


def _computeBeatMedianDts(beatAttacks: list[list[float]]) -> list[float]:
    medDts: list[float] = []
    for a in beatAttacks:
        if len(a) >= 2:
            dts = sorted(a[k + 1] - a[k] for k in range(len(a) - 1))
            mid = len(dts) // 2
            medDts.append(float(dts[mid]) if len(dts) % 2 == 1 else 0.5 * (dts[mid - 1] + dts[mid]))
        else:
            medDts.append(1.0)
    return medDts


def _detectClearTripletBeats(beatAttacks: list[list[float]]) -> list[bool]:
    """Identify unmistakable triple-subdivision (`1/12`) beats (e.g., isolated 3:2 march/melodic triplets)."""
    nBeats = len(beatAttacks)
    isClearTriplet: list[bool] = [False] * nBeats
    for bi in range(nBeats):
        att = beatAttacks[bi]
        cnt = len(att)
        if 2 <= cnt <= 3:
            e16 = sum(_snapBeatFractionError(f, 6) for f in att) / float(cnt)
            e12 = sum(_snapBeatFractionError(f, 8) for f in att) / float(cnt)
            span = att[-1] - att[0]
            hasTripInterior = any((0.26 <= f <= 0.41) or (0.59 <= f <= 0.74) for f in att)
            if hasTripInterior and e12 <= 0.042 and (e16 - e12) >= 0.018 and span >= 0.25:
                isClearTriplet[bi] = True
    return isClearTriplet


def _neighborDensityFlags(bIdx: int, nAttacks: list[int]) -> tuple[bool, bool]:
    nBeats = len(nAttacks)
    nbrDense = (bIdx > 0 and nAttacks[bIdx - 1] >= 5) or (
        bIdx + 1 < nBeats and nAttacks[bIdx + 1] >= 5
    )
    bothNbrDense = (bIdx > 0 and nAttacks[bIdx - 1] >= 4) and (
        bIdx + 1 < nBeats and nAttacks[bIdx + 1] >= 4
    )
    return nbrDense, bothNbrDense


def _computeBeatDurationsAndMedian(
    nBeats: int,
    tempoBpm: float,
    beatTimesSec: list[float] | None,
) -> tuple[list[float], float]:
    spbFallback = 60.0 / max(20.0, float(tempoBpm))
    if not beatTimesSec or len(beatTimesSec) < 2:
        return [spbFallback] * nBeats, spbFallback
    durs: list[float] = []
    nBts = len(beatTimesSec)
    for b in range(nBeats):
        if b + 1 < nBts:
            durs.append(max(0.12, float(beatTimesSec[b + 1] - beatTimesSec[b])))
        elif durs:
            durs.append(durs[-1])
        else:
            durs.append(spbFallback)
    sDurs = sorted(durs)
    mid = len(sDurs) // 2
    med = sDurs[mid] if len(sDurs) % 2 == 1 else 0.5 * (sDurs[mid - 1] + sDurs[mid])
    return durs, max(0.12, float(med))


def _isGenuine32ndBeat(
    bIdx: int,
    cnt: int,
    mdt: float,
    nAttacks: list[int],
    beatDurs: list[float],
    medianSpb: float,
    inSextupletCtx: bool,
) -> bool:
    if inSextupletCtx:
        nBeats = len(nAttacks)
        nbr7 = (bIdx > 0 and nAttacks[bIdx - 1] >= 7) or (bIdx + 1 < nBeats and nAttacks[bIdx + 1] >= 7)
        return cnt >= 8 and mdt <= 0.115 and beatDurs[bIdx] <= 1.12 * medianSpb and nbr7
    return beatDurs[bIdx] <= 1.12 * medianSpb and ((cnt >= 8 and mdt <= 0.142) or (cnt >= 7 and mdt <= 0.122))


def _gateSextupletPenalty(
    cnt: int,
    isGenuine32nd: bool,
    nbrDense: bool,
    bothNbrDense: bool,
    basePen: float,
) -> tuple[float | None, float]:
    if cnt < 5 and not (cnt >= 3 and nbrDense):
        return 2.5, basePen
    if cnt >= 5:
        basePen = 0.004
    elif cnt >= 3 and (nbrDense or bothNbrDense):
        basePen = 0.014
    if isGenuine32nd and cnt >= 8:
        return 0.25, basePen
    return None, basePen


def _gateGridBasePenalty(
    gName: GridName,
    cnt: int,
    isGenuine32nd: bool,
    nbrDense: bool,
    bothNbrDense: bool,
    isTriplet: bool,
) -> tuple[float | None, float]:
    """Strict density + cadence gating separating 1/32, 1/24 sextuplets, 1/12 triplets, and 1/16."""
    basePen = _GRID_BASE_PENALTY[gName]
    if gName == "1/32":
        if not isGenuine32nd:
            return 5.0, basePen
        return None, 0.025
    if gName == "1/24":
        return _gateSextupletPenalty(cnt, isGenuine32nd, nbrDense, bothNbrDense, basePen)
    if gName == "1/12":
        if cnt < 2 or cnt > 4:
            return 1.2, basePen
        return None, (0.000 if isTriplet else basePen)
    if gName == "1/16" and cnt >= 5:
        return 0.35 + 0.08 * (cnt - 4), basePen
    return None, basePen


def _computePopulisGridBonus(
    bIdx: int,
    gName: GridName,
    cnt: int,
    isGenuine32nd: bool,
    isTriplet: bool,
    populisPreferredGrids: dict[int, str] | None,
    beatsPerMeasure: float,
    attacks: list[float] | None = None,
) -> float:
    """Per-staff compatibility guard: never let RH sextuplets force 1/24 onto a sparse LH or 4-note 1/16 beat!"""
    _ = attacks
    if not populisPreferredGrids:
        return 0.0
    mNum = int(bIdx // max(1.0, float(beatsPerMeasure))) + 1
    if populisPreferredGrids.get(mNum) != gName:
        return 0.0
    if gName == "1/24":
        return -0.022 if cnt >= 5 else 0.0
    if gName == "1/12":
        return -0.022 if (2 <= cnt <= 3) else 0.0
    if gName == "1/32":
        return -0.022 if isGenuine32nd else 0.0
    if gName == "1/16":
        return -0.022 if (cnt <= 4 and not isTriplet) else 0.0
    return 0.0


def _beatGridEmissionCost(
    bIdx: int,
    gName: GridName,
    beatAttacks: list[list[float]],
    nAttacks: list[int],
    medDts: list[float],
    isClearTriplet: list[bool],
    populisPreferredGrids: dict[int, str] | None,
    beatsPerMeasure: float,
    beatDurs: list[float],
    medianSpb: float,
) -> float:
    attacks = beatAttacks[bIdx]
    cnt = len(attacks)
    step = _GRID_STEPS[gName]
    nbrDense, bothNbrDense = _neighborDensityFlags(bIdx, nAttacks)
    mNum = int(bIdx // max(1.0, float(beatsPerMeasure))) + 1
    pop124 = bool(
        populisPreferredGrids
        and (populisPreferredGrids.get(mNum) == "1/24" or populisPreferredGrids.get(mNum - 1) == "1/24")
    )
    inSextupletCtx = pop124 or bothNbrDense
    isGenuine32nd = _isGenuine32ndBeat(
        bIdx, cnt, medDts[bIdx], nAttacks, beatDurs, medianSpb, inSextupletCtx
    )

    earlyCost, basePen = _gateGridBasePenalty(
        gName, cnt, isGenuine32nd, nbrDense, bothNbrDense, isClearTriplet[bIdx]
    )
    if earlyCost is not None:
        return earlyCost
    if not attacks:
        return basePen

    err = sum(_snapBeatFractionError(f, step) for f in attacks) / float(cnt)
    snappedSlots = [int(round(f * DIVISIONS_PER_QUARTER / float(step))) * step for f in attacks]
    collisions = len(snappedSlots) - len(set(snappedSlots))
    collPen = 0.14 * float(collisions)
    # If a sextuplet beat has 7 attacks solely due to 1 minor grace/bleed note (not genuine 1/32),
    # bound collision penalty so 1/24 cleanly absorbs it without collapsing to 1/16 or 1/32!
    if gName == "1/24" and cnt == 7 and not isGenuine32nd:
        collPen = min(collPen, 0.05)

    popBonus = _computePopulisGridBonus(
        bIdx, gName, cnt, isGenuine32nd, isClearTriplet[bIdx], populisPreferredGrids, beatsPerMeasure, attacks=attacks
    )
    return max(0.0, err + basePen + collPen + popBonus)


def _viterbiTransitionCost(
    ps: int,
    s: int,
    g: GridName,
    b: int,
    isClearTriplet: list[bool],
    switchPen: float,
) -> float:
    if ps == s:
        return 0.0
    if (g == "1/12" and isClearTriplet[b]) or (_GRIDS[ps] == "1/12" and isClearTriplet[b - 1]):
        # Isolated 1-beat 3:2 triplets inside binary measures are standard classical idiom
        return 0.006
    return switchPen


def _runViterbiGridDp(
    nBeats: int,
    beatAttacks: list[list[float]],
    nAttacks: list[int],
    medDts: list[float],
    isClearTriplet: list[bool],
    switchPen: float,
    populisPreferredGrids: dict[int, str] | None,
    beatsPerMeasure: float,
    beatDurs: list[float],
    medianSpb: float,
) -> list[GridName]:
    nStates = len(_GRIDS)
    dp = [[0.0] * nStates for _ in range(nBeats)]
    backptr = [[0] * nStates for _ in range(nBeats)]

    for s, g in enumerate(_GRIDS):
        dp[0][s] = _beatGridEmissionCost(
            0, g, beatAttacks, nAttacks, medDts, isClearTriplet, populisPreferredGrids, beatsPerMeasure, beatDurs, medianSpb
        )

    for b in range(1, nBeats):
        for s, g in enumerate(_GRIDS):
            em = _beatGridEmissionCost(
                b, g, beatAttacks, nAttacks, medDts, isClearTriplet, populisPreferredGrids, beatsPerMeasure, beatDurs, medianSpb
            )
            bestCost = float("inf")
            bestPrev = 0
            for ps in range(nStates):
                trans = _viterbiTransitionCost(ps, s, g, b, isClearTriplet, switchPen)
                cand = dp[b - 1][ps] + trans + em
                if cand < bestCost:
                    bestCost = cand
                    bestPrev = ps
            dp[b][s] = bestCost
            backptr[b][s] = bestPrev

    bestLast = min(range(nStates), key=lambda s: dp[nBeats - 1][s])
    seqIdx = [0] * nBeats
    seqIdx[nBeats - 1] = bestLast
    for b in range(nBeats - 2, -1, -1):
        seqIdx[b] = backptr[b + 1][seqIdx[b + 1]]
    return [_GRIDS[s] for s in seqIdx]


def selectOptimalBeatGridsDp(
    notes: list[NoteEvent],
    tempoBpm: float,
    totalBeats: int,
    cfg: ConductorConfig | None = None,
    beatTimesSec: list[float] | None = None,
    populisPreferredGrids: dict[int, str] | None = None,
    beatsPerMeasure: float = 4.0,
) -> list[GridName]:
    """
    Sprint 6 Per-Staff Deterministic Viterbi DP Beat-Grid Selector over {'1/16', '1/12', '1/24', '1/32'}.
    Uses dynamic beat-relative coordinates (`beat_times_sec`) with:
      1. Universal early-downbeat wraparound guard (`+0.045` beats): a downbeat played <= 20 ms
         early belongs to beat `b+1` (`frac = 0.0`), NOT beat `b` (`frac = 0.99`)!
      2. True `1/32` cadence gating (`cnt >= 7` AND `median_dt <= 0.122`, or `cnt >= 8` AND
         `median_dt <= 0.132`): cleanly separates genuine 32nd-note scales from rushed sextuplets.
      3. Universal single-beat `1/12` triplet detection: recognizes clean isolated 3:2 triplet
         beats inside 4/4 binary measures without over-penalizing entry/exit switches.
      4. Continuous `1/24` sextuplet cascade stability + per-staff compatibility guard on
         `populis_preferred_grids`.
    """
    ccfg = cfg or ConductorConfig()
    nBeats = max(1, int(totalBeats))
    rawBeatOnsets = _bucketRawBeatOnsets(notes, tempoBpm, nBeats, beatTimesSec or [])
    beatAttacks: list[list[float]] = [_clusterBeatNoteAttacks(fr) for fr in rawBeatOnsets]
    nAttacks = [len(a) for a in beatAttacks]
    medDts = _computeBeatMedianDts(beatAttacks)
    isClearTriplet = _detectClearTripletBeats(beatAttacks)
    beatDurs, medianSpb = _computeBeatDurationsAndMedian(nBeats, tempoBpm, beatTimesSec)
    switchPen = max(0.025, float(ccfg.dpGridSwitchPenalty))
    return _runViterbiGridDp(
        nBeats=nBeats,
        beatAttacks=beatAttacks,
        nAttacks=nAttacks,
        medDts=medDts,
        isClearTriplet=isClearTriplet,
        switchPen=switchPen,
        populisPreferredGrids=populisPreferredGrids,
        beatsPerMeasure=beatsPerMeasure,
        beatDurs=beatDurs,
        medianSpb=medianSpb,
    )


def _snapBeatPosToGrid(
    beatPos: float,
    beatGrids: list[GridName],
    beatsPerMeasure: float = 4.0,
    isRunNote: bool = False,
) -> tuple[int, GridName]:
    _ = beatsPerMeasure, isRunNote
    bp = max(0.0, float(beatPos))
    bIdx = min(len(beatGrids) - 1, int(math.floor(bp + 0.045)))
    gridName = beatGrids[bIdx]
    step = _GRID_STEPS[gridName]
    localDivs = max(0.0, (bp - bIdx) * DIVISIONS_PER_QUARTER)
    if bIdx == len(beatGrids) - 1:
        localDivs = min(localDivs, float(DIVISIONS_PER_QUARTER))
    snappedLocal = int(round(localDivs / float(step))) * step
    absDiv = bIdx * DIVISIONS_PER_QUARTER + snappedLocal
    return max(0, absDiv), gridName


def _snapDivToOwnBeatGrid(absDiv: int, beatGrids: list[GridName]) -> tuple[int, GridName]:
    """Guarantee `abs_div` lies strictly on the grid step of the beat it inhabits (divides 24)."""
    d = max(0, int(absDiv))
    bIdx = min(len(beatGrids) - 1, d // DIVISIONS_PER_QUARTER)
    gName = beatGrids[bIdx]
    step = _GRID_STEPS[gName]
    local = d - bIdx * DIVISIONS_PER_QUARTER
    snappedLocal = int(round(local / float(step))) * step
    return bIdx * DIVISIONS_PER_QUARTER + snappedLocal, gName
