from __future__ import annotations

import bisect
import math
from typing import Literal

from engine.Config import ConductorConfig
from engine.Schema import NoteEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat

DIVISIONS_PER_QUARTER = 24  # Exact LCM(4, 3, 6, 8) -> 1/16 (6), 1/12 (8), 1/24 sextuplet (4), 1/32 (3)

GridName = Literal["1/16", "1/12", "1/24", "1/32"]
_GRID_STEPS: dict[GridName, int] = {"1/16": 6, "1/12": 8, "1/24": 4, "1/32": 3}
_GRID_SUBDIVS: dict[GridName, int] = {"1/16": 4, "1/12": 3, "1/24": 6, "1/32": 8}
_GRID_BASE_PENALTY: dict[GridName, float] = {"1/16": 0.000, "1/12": 0.022, "1/24": 0.055, "1/32": 0.140}
_GRIDS: tuple[GridName, ...] = ("1/16", "1/12", "1/24", "1/32")


def _gridStepForDivisions(gName: GridName, divisionsPerQuarter: int) -> float:
    if int(divisionsPerQuarter) <= 0:
        raise ValueError(f"divisionsPerQuarter must be > 0, got {divisionsPerQuarter!r}")
    return float(divisionsPerQuarter) / float(_GRID_SUBDIVS[gName])


def _snapBeatFractionError(fracBeats: float, stepDivs: int) -> float:
    """Mean quantization error (in quarter-note beat units) for a fractional beat position."""
    posDivs = fracBeats * DIVISIONS_PER_QUARTER
    snapped = round(posDivs / float(stepDivs)) * stepDivs
    return abs(posDivs - snapped) / float(DIVISIONS_PER_QUARTER)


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
        # Both durations are in quarter-note beat units (0.23 beats == 0.115 s @ 120 BPM, tempo-invariant)
        bothShort = len(grp) == 1 and grp[0][2] < 0.23 and it[2] < 0.23
        return bool(bothShort and minDp <= 4 and df >= 0.042)
    return True


def _clusterBeatNoteAttacks(
    items: list[tuple[float, int, float]], tolBeats: float = 0.065, stepwiseTolBeats: float = 0.034
) -> list[float]:
    """Pitch-motion-aware single-voice attack clustering inside one beat (`(fracInBeat, midiPitch, durBeats)`)."""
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
    notes: list[NoteEvent], tempoBpm: float, nBeats: int, bts: list[float]
) -> list[dict[int, list[tuple[float, int, float]]]]:
    """Bucket note onsets into `[0, nBeats)` per `voice` in beat units, skipping out-of-range anacrusis/tail."""
    useDynamic = len(bts) >= 2
    secPerBeat = 60.0 / max(20.0, float(tempoBpm))
    beatDurs, _ = _computeBeatDurationsAndMedian(nBeats, tempoBpm, bts if useDynamic else None)
    rawBeatOnsets: list[dict[int, list[tuple[float, int, float]]]] = [{} for _ in range(nBeats)]
    for n in notes:
        beatPos = mapTimeToFractionalBeat(n.onsetSec, bts, tempoBpm) if useDynamic else (n.onsetSec / secPerBeat)
        rawIdx = int(math.floor(beatPos + 0.045))
        if rawIdx < 0 or rawIdx >= nBeats:
            continue
        frac = max(0.0, min(0.955, beatPos - rawIdx))
        durBeats = max(0.0, float(n.durationSec)) / max(1e-4, beatDurs[rawIdx])
        rawBeatOnsets[rawIdx].setdefault(int(n.voice), []).append((frac, n.midiPitch, durBeats))
    return rawBeatOnsets


def _selectDominantBeatAttacks(voiceBuckets: dict[int, list[tuple[float, int, float]]]) -> list[float]:
    """Cluster each voice independently and return the densest voice's attacks for this beat."""
    if not voiceBuckets:
        return []
    clustered = [(v, _clusterBeatNoteAttacks(items)) for v, items in voiceBuckets.items()]
    return max(clustered, key=lambda pair: (len(pair[1]), -pair[0]))[1]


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
    """Identify unmistakable triple-subdivision (`1/12`) beats without false-triggering swung 16ths."""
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
            maxE12 = 0.025 if cnt == 2 else 0.042
            minGain = 0.028 if cnt == 2 else 0.018
            if hasTripInterior and e12 <= maxE12 and (e16 - e12) >= minGain and span >= 0.25:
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
    if not math.isfinite(tempoBpm) or float(tempoBpm) <= 0.0:
        raise ValueError(f"tempoBpm must be finite and > 0, got {tempoBpm!r}")
    spbFallback = 60.0 / max(20.0, float(tempoBpm))
    if not beatTimesSec or len(beatTimesSec) < 2:
        return [spbFallback] * nBeats, spbFallback
    nBts = len(beatTimesSec)
    for idx, tVal in enumerate(beatTimesSec):
        if not math.isfinite(tVal):
            raise ValueError(f"Non-finite beatTimesSec[{idx}] = {tVal!r}")
        if idx > 0 and float(tVal) <= float(beatTimesSec[idx - 1]):
            raise ValueError(f"Non-monotonic beatTimesSec at idx {idx}: {tVal} <= {beatTimesSec[idx - 1]}")
    durs: list[float] = []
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


def _localMedianBeatDur(beatDurs: list[float], bIdx: int, fallback: float) -> float:
    """Compute local 5-beat window median duration so multi-tempo Adagio sections stay tempo-relative."""
    if not beatDurs:
        return max(0.12, float(fallback))
    lo = max(0, bIdx - 2)
    hi = min(len(beatDurs), bIdx + 3)
    win = sorted(beatDurs[lo:hi])
    mid = len(win) // 2
    med = win[mid] if len(win) % 2 == 1 else 0.5 * (win[mid - 1] + win[mid])
    return max(0.12, float(med))


def _hasBothDenseNeighbors(bIdx: int, nAttacks: list[int], minCnt: int = 7) -> bool:
    return bIdx > 0 and nAttacks[bIdx - 1] >= minCnt and bIdx + 1 < len(nAttacks) and nAttacks[bIdx + 1] >= minCnt


def _hasAnyDenseNeighbor(bIdx: int, nAttacks: list[int], minCnt: int = 7) -> bool:
    return (bIdx > 0 and nAttacks[bIdx - 1] >= minCnt) or (bIdx + 1 < len(nAttacks) and nAttacks[bIdx + 1] >= minCnt)


def _isMetronomic32ndAttacks(attacks: list[float] | None) -> bool:
    if not attacks:
        return True
    e32 = sum(_snapBeatFractionError(f, 3) for f in attacks) / float(len(attacks))
    return e32 <= 0.015


def _isGenuine32ndBeat(
    bIdx: int,
    cnt: int,
    mdt: float,
    nAttacks: list[int],
    beatDurs: list[float],
    medianSpb: float,
    inSextupletCtx: bool,
    pop124: bool = False,
    attacks: list[float] | None = None,
) -> bool:
    localSpb = _localMedianBeatDur(beatDurs, bIdx, medianSpb)
    limitSpb = min(localSpb, medianSpb) if pop124 else localSpb
    if beatDurs and beatDurs[bIdx] > 1.12 * limitSpb:
        return False
    if inSextupletCtx:
        bothNbr7 = _hasBothDenseNeighbors(bIdx, nAttacks, 7)
        nbr7 = _hasAnyDenseNeighbor(bIdx, nAttacks, 7)
        cand = (cnt >= 8 and (mdt <= 0.1255 or (mdt <= 0.128 and nbr7))) or (cnt == 7 and mdt <= 0.115 and bothNbr7)
        return cand and _isMetronomic32ndAttacks(attacks)
    return (cnt >= 8 and mdt <= 0.142) or (cnt >= 7 and mdt <= 0.128)


def _isBinary16thWithGrace(attacks: list[float]) -> bool:
    """Detect a crisp 4-sixteenth beat carrying 1 extra short grace/ornament attack (cnt == 5)."""
    if len(attacks) != 5:
        return False
    e16 = sum(_snapBeatFractionError(f, 6) for f in attacks) / 5.0
    e24 = sum(_snapBeatFractionError(f, 4) for f in attacks) / 5.0
    minDt = min(attacks[k + 1] - attacks[k] for k in range(4))
    on16 = sum(1 for f in attacks if _snapBeatFractionError(f, 6) <= 0.045)
    return on16 >= 4 and minDt <= 0.11 and e16 < e24


def _gateSextupletPenalty(
    cnt: int,
    isGenuine32nd: bool,
    nbrDense: bool,
    bothNbrDense: bool,
    basePen: float,
    isGrace16th: bool = False,
) -> tuple[float | None, float]:
    if cnt < 5 and not (cnt >= 3 and (nbrDense or bothNbrDense)):
        return 2.5, basePen
    if cnt >= 5:
        if not (isGrace16th and not bothNbrDense):
            basePen = 0.004
    elif cnt >= 3 and (nbrDense or bothNbrDense):
        basePen = 0.014
    if isGenuine32nd and cnt >= 8:
        return 0.55, basePen
    return None, basePen


def _gateGridBasePenalty(
    gName: GridName,
    cnt: int,
    isGenuine32nd: bool,
    nbrDense: bool,
    bothNbrDense: bool,
    isTriplet: bool,
    isGrace16th: bool = False,
) -> tuple[float | None, float]:
    """Strict density + cadence gating separating 1/32, 1/24 sextuplets, 1/12 triplets, and 1/16."""
    basePen = _GRID_BASE_PENALTY[gName]
    if gName == "1/32":
        if not isGenuine32nd:
            return 5.0, basePen
        return None, 0.025
    if gName == "1/24":
        return _gateSextupletPenalty(cnt, isGenuine32nd, nbrDense, bothNbrDense, basePen, isGrace16th=isGrace16th)
    if gName == "1/12":
        if cnt < 2 or cnt > 4:
            return 1.2, basePen
        return None, (0.000 if isTriplet else basePen)
    if gName == "1/16" and cnt >= 5:
        if isGrace16th:
            return None, basePen
        return 0.35 + 0.08 * (cnt - 4), basePen
    return None, basePen


def _resolveMeasureNumber(
    bIdx: int,
    beatsPerMeasure: float,
    attacks: list[float] | None = None,
    downbeatBeatIndices: list[int] | None = None,
) -> int:
    """Map beat index to 1-based measure number supporting fractional /8 meters and anacrusis."""
    if downbeatBeatIndices:
        return bisect.bisect_right(downbeatBeatIndices, bIdx)
    bpm = float(beatsPerMeasure)
    if not math.isfinite(bpm) or bpm <= 0.0:
        raise ValueError(f"beatsPerMeasure must be finite and > 0, got {beatsPerMeasure!r}")
    pos = float(bIdx) + (sum(attacks) / float(len(attacks)) if attacks else 0.0)
    return int(math.floor((pos + 1e-9) / bpm)) + 1


def _computePopulisGridBonus(
    bIdx: int,
    gName: GridName,
    cnt: int,
    isGenuine32nd: bool,
    isTriplet: bool,
    populisPreferredGrids: dict[int, str] | None,
    beatsPerMeasure: float,
    attacks: list[float] | None = None,
    downbeatBeatIndices: list[int] | None = None,
) -> float:
    """Per-staff compatibility guard: never let RH sextuplets force 1/24 onto a sparse LH or 4-note 1/16 beat!"""
    if not populisPreferredGrids:
        return 0.0
    mNum = _resolveMeasureNumber(bIdx, beatsPerMeasure, attacks=attacks, downbeatBeatIndices=downbeatBeatIndices)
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


def _isPopulisSextupletBar(populisPreferredGrids: dict[int, str] | None, mNum: int) -> bool:
    if not populisPreferredGrids:
        return False
    if populisPreferredGrids.get(mNum) == "1/24" or populisPreferredGrids.get(mNum - 1) == "1/24":
        return True
    sextCnt = sum(1 for g in populisPreferredGrids.values() if g == "1/24")
    return sextCnt >= max(4, len(populisPreferredGrids) // 3)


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
    downbeatBeatIndices: list[int] | None = None,
) -> float:
    attacks = beatAttacks[bIdx]
    cnt = len(attacks)
    step = _GRID_STEPS[gName]
    nbrDense, bothNbrDense = _neighborDensityFlags(bIdx, nAttacks)
    mNum = _resolveMeasureNumber(bIdx, beatsPerMeasure, attacks=attacks, downbeatBeatIndices=downbeatBeatIndices)
    pop124 = _isPopulisSextupletBar(populisPreferredGrids, mNum)
    inSextupletCtx = pop124 or (nbrDense and bothNbrDense)
    isGenuine32nd = _isGenuine32ndBeat(
        bIdx, cnt, medDts[bIdx], nAttacks, beatDurs, medianSpb, inSextupletCtx, pop124=pop124, attacks=attacks
    )
    isGrace16th = _isBinary16thWithGrace(attacks)

    earlyCost, basePen = _gateGridBasePenalty(
        gName, cnt, isGenuine32nd, nbrDense, bothNbrDense, isClearTriplet[bIdx], isGrace16th=isGrace16th
    )
    if earlyCost is not None:
        return earlyCost
    if not attacks:
        return basePen

    err = sum(_snapBeatFractionError(f, step) for f in attacks) / float(cnt)
    snappedSlots = [int(round(f * DIVISIONS_PER_QUARTER / float(step))) * step for f in attacks]
    collisions = len(snappedSlots) - len(set(snappedSlots))
    collPen = 0.14 * float(collisions)
    # Bound collision penalty when a crisp binary 1/16 or sextuplet 1/24 beat absorbs 1 grace note
    if gName == "1/16" and isGrace16th:
        collPen = min(collPen, 0.03)
    elif gName == "1/24" and cnt == 7 and not isGenuine32nd:
        collPen = min(collPen, 0.05)

    popBonus = _computePopulisGridBonus(
        bIdx, gName, cnt, isGenuine32nd, isClearTriplet[bIdx],
        populisPreferredGrids, beatsPerMeasure, attacks=attacks, downbeatBeatIndices=downbeatBeatIndices,
    )
    return err + basePen + collPen + popBonus


def _viterbiTransitionCost(
    ps: int, s: int, g: GridName, b: int, isClearTriplet: list[bool], switchPen: float
) -> float:
    if ps == s:
        return 0.0
    prevG = _GRIDS[ps]
    if (prevG == "1/16" and g == "1/12" and isClearTriplet[b]) or (
        prevG == "1/12" and g == "1/16" and isClearTriplet[b - 1]
    ):
        return 0.006
    return switchPen


def _validateViterbiInputs(
    nBeats: int, switchPen: float, medianSpb: float, beatsPerMeasure: float,
    beatDurs: list[float], beatAttacks: list[list[float]],
) -> None:
    if nBeats < 1:
        raise ValueError(f"nBeats must be >= 1, got {nBeats!r}")
    if not math.isfinite(switchPen) or switchPen < 0.0:
        raise ValueError(f"Non-finite or negative switchPen: {switchPen!r}")
    if not math.isfinite(medianSpb) or medianSpb <= 0.0:
        raise ValueError(f"Non-finite or non-positive medianSpb: {medianSpb!r}")
    if not math.isfinite(beatsPerMeasure) or beatsPerMeasure <= 0.0:
        raise ValueError(f"Non-finite or non-positive beatsPerMeasure: {beatsPerMeasure!r}")
    if any(not math.isfinite(d) or d <= 0.0 for d in beatDurs):
        raise ValueError("Non-finite or non-positive value in beatDurs")
    if any(not math.isfinite(f) for att in beatAttacks for f in att):
        raise ValueError("Non-finite attack fraction in beatAttacks")


def _runViterbiGridDp(
    nBeats: int, beatAttacks: list[list[float]], nAttacks: list[int], medDts: list[float],
    isClearTriplet: list[bool], switchPen: float, populisPreferredGrids: dict[int, str] | None,
    beatsPerMeasure: float, beatDurs: list[float], medianSpb: float,
    downbeatBeatIndices: list[int] | None = None,
) -> list[GridName]:
    _validateViterbiInputs(nBeats, switchPen, medianSpb, beatsPerMeasure, beatDurs, beatAttacks)
    nStates = len(_GRIDS)
    dp = [[0.0] * nStates for _ in range(nBeats)]
    backptr = [[0] * nStates for _ in range(nBeats)]
    for s, g in enumerate(_GRIDS):
        em0 = _beatGridEmissionCost(
            0, g, beatAttacks, nAttacks, medDts, isClearTriplet,
            populisPreferredGrids, beatsPerMeasure, beatDurs, medianSpb, downbeatBeatIndices,
        )
        if not math.isfinite(em0):
            raise ValueError(f"Non-finite Viterbi emission cost at beat 0 ({g}): {em0!r}")
        dp[0][s] = em0
    for b in range(1, nBeats):
        for s, g in enumerate(_GRIDS):
            em = _beatGridEmissionCost(
                b, g, beatAttacks, nAttacks, medDts, isClearTriplet,
                populisPreferredGrids, beatsPerMeasure, beatDurs, medianSpb, downbeatBeatIndices,
            )
            if not math.isfinite(em):
                raise ValueError(f"Non-finite Viterbi emission cost at beat {b} ({g}): {em!r}")
            bestCost, bestPrev = float("inf"), 0
            for ps in range(nStates):
                cand = dp[b - 1][ps] + _viterbiTransitionCost(ps, s, g, b, isClearTriplet, switchPen) + em
                if cand < bestCost:
                    bestCost, bestPrev = cand, ps
            dp[b][s], backptr[b][s] = bestCost, bestPrev
    seqIdx = [0] * nBeats
    seqIdx[nBeats - 1] = min(range(nStates), key=lambda s: dp[nBeats - 1][s])
    for b in range(nBeats - 2, -1, -1):
        seqIdx[b] = backptr[b + 1][seqIdx[b + 1]]
    return [_GRIDS[s] for s in seqIdx]


def selectOptimalBeatGridsDp(
    notes: list[NoteEvent], tempoBpm: float, totalBeats: int,
    cfg: ConductorConfig | None = None, beatTimesSec: list[float] | None = None,
    populisPreferredGrids: dict[int, str] | None = None, beatsPerMeasure: float = 4.0,
    divisionsPerQuarter: int = DIVISIONS_PER_QUARTER, downbeatBeatIndices: list[int] | None = None,
) -> list[GridName]:
    """Per-staff deterministic Viterbi DP beat-grid selector over {'1/16', '1/12', '1/24', '1/32'}."""
    if int(divisionsPerQuarter) <= 0:
        raise ValueError(f"divisionsPerQuarter must be > 0, got {divisionsPerQuarter!r}")
    ccfg = cfg or ConductorConfig()
    nBeats = max(1, int(totalBeats))
    beatDurs, medianSpb = _computeBeatDurationsAndMedian(nBeats, tempoBpm, beatTimesSec)
    rawBeatOnsets = _bucketRawBeatOnsets(notes, tempoBpm, nBeats, beatTimesSec or [])
    beatAttacks: list[list[float]] = [_selectDominantBeatAttacks(vb) for vb in rawBeatOnsets]
    return _runViterbiGridDp(
        nBeats=nBeats, beatAttacks=beatAttacks, nAttacks=[len(a) for a in beatAttacks],
        medDts=_computeBeatMedianDts(beatAttacks), isClearTriplet=_detectClearTripletBeats(beatAttacks),
        switchPen=float(ccfg.dpGridSwitchPenalty), populisPreferredGrids=populisPreferredGrids,
        beatsPerMeasure=beatsPerMeasure, beatDurs=beatDurs, medianSpb=medianSpb,
        downbeatBeatIndices=downbeatBeatIndices,
    )


def _snapBeatPosToGrid(
    beatPos: float,
    beatGrids: list[GridName],
    beatsPerMeasure: float = 4.0,
    isRunNote: bool = False,
    clampEof: bool = True,
    divisionsPerQuarter: int = DIVISIONS_PER_QUARTER,
) -> tuple[int, GridName]:
    _ = beatsPerMeasure, isRunNote
    if not beatGrids:
        raise ValueError("beatGrids must be non-empty")
    divsPerQ = int(divisionsPerQuarter)
    if divsPerQ <= 0:
        raise ValueError(f"divisionsPerQuarter must be > 0, got {divisionsPerQuarter!r}")
    bp = float(beatPos)
    if not math.isfinite(bp):
        raise ValueError(f"Non-finite beatPos: {beatPos!r}")
    if bp < -0.045:
        g0 = beatGrids[0]
        step = _gridStepForDivisions(g0, divsPerQ)
        absDiv = int(round(round((bp * divsPerQ) / step) * step))
        return absDiv, g0
    bpPos = max(0.0, bp)
    bIdx = min(len(beatGrids) - 1, int(math.floor(bpPos + 0.045)))
    step = _gridStepForDivisions(beatGrids[bIdx], divsPerQ)
    localDivs = max(0.0, (bpPos - bIdx) * divsPerQ)
    if clampEof and bIdx == len(beatGrids) - 1:
        localDivs = min(localDivs, float(divsPerQ))
    snappedLocal = int(round(round(localDivs / step) * step))
    absDiv = max(0, bIdx * divsPerQ + snappedLocal)
    destBeat = min(len(beatGrids) - 1, absDiv // divsPerQ)
    return absDiv, beatGrids[destBeat]


def _snapDivToOwnBeatGrid(
    absDiv: int,
    beatGrids: list[GridName],
    clampEof: bool = True,
    divisionsPerQuarter: int = DIVISIONS_PER_QUARTER,
) -> tuple[int, GridName]:
    """Guarantee `absDiv` lies strictly on the grid step of the beat it inhabits."""
    if not beatGrids:
        raise ValueError("beatGrids must be non-empty")
    divsPerQ = int(divisionsPerQuarter)
    if divsPerQ <= 0:
        raise ValueError(f"divisionsPerQuarter must be > 0, got {divisionsPerQuarter!r}")
    d = max(0, int(absDiv))
    bIdx = min(len(beatGrids) - 1, d // divsPerQ)
    step = _gridStepForDivisions(beatGrids[bIdx], divsPerQ)
    local = d - bIdx * divsPerQ
    if clampEof and bIdx == len(beatGrids) - 1:
        local = min(local, divsPerQ)
    snappedLocal = int(round(round(local / step) * step))
    snappedAbs = bIdx * divsPerQ + snappedLocal
    destBeat = min(len(beatGrids) - 1, snappedAbs // divsPerQ)
    return snappedAbs, beatGrids[destBeat]
