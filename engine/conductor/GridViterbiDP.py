from __future__ import annotations

import bisect
import math

from engine.conductor.GridGateRules import (  # noqa: F401
    DIVISIONS_PER_QUARTER,
    GridName,
    _GRIDS,
    _GRID_BASE_PENALTY,
    _GRID_STEPS,
    _GRID_SUBDIVS,
    _bucketRawBeatOnsets,
    _clusterBeatNoteAttacks,
    _computeBeatDurationsAndMedian,
    _computeBeatMedianDts,
    _detectClearTripletBeats,
    _extractChordAtomicBeatAttacks,
    _gridStepForDivisions,
    _hasAnyDenseNeighbor,
    _hasBinaryNeighborContext,
    _hasBothDenseNeighbors,
    _isBinary16thWithGrace,
    _isCompactSextupletCell,
    _isGenuine32ndBeat,
    _isMetronomic32ndAttacks,
    _localMedianBeatDur,
    _neighborDensityFlags,
    _selectDominantBeatAttacks,
    _shouldSplitAttackGroup,
    _snapBeatFractionError,
)
from engine.conductor.NeuralGridPrior import predictBeatGridPotentials
from engine.Config import ConductorConfig
from engine.coupled.DomainFusionContract import DOMAIN_BUDGETS
from engine.Schema import NoteEvent

_CROSS_HAND_SYNC_BONUS: float = -0.028
_CROSS_HAND_SYNC_MIN_RHO: float = 0.65
_CROSS_HAND_SYNC_TOL_FRAC: float = 0.22


def _matchesTupletSyncMargins(attacks: list[float], pGrid: GridName, meanErrP: float, meanErr16: float) -> bool:
    if pGrid == "1/12":
        return meanErrP <= 0.028 and meanErrP < (meanErr16 - 0.024)
    if 2 <= len(attacks) <= 4:
        minDt = min(attacks[k + 1] - attacks[k] for k in range(len(attacks) - 1))
        if minDt > 0.205 or meanErrP > 0.024:
            return False
        return meanErrP < (meanErr16 - 0.026)
    return meanErrP < (meanErr16 - 0.012)


def _hasExclusiveTupletSync(attacks: list[float], pGrid: GridName, tol: float) -> bool:
    if pGrid not in ("1/24", "1/12"):
        return True
    if pGrid == "1/12" and len(attacks) >= 4:
        return False
    subdiv = _GRID_SUBDIVS[pGrid]
    slotDur = 1.0 / float(subdiv)
    effTol = min(tol, 0.055) if pGrid == "1/12" else tol
    nExcl = sum(1 for f in attacks if abs(f - round(f * subdiv) * slotDur) <= effTol and (int(round(f * subdiv)) % 3) != 0)
    if nExcl < 1:
        return False
    meanErrP = sum(_snapBeatFractionError(f, _GRID_STEPS[pGrid]) for f in attacks) / float(len(attacks))
    meanErr16 = sum(_snapBeatFractionError(f, 6) for f in attacks) / float(len(attacks))
    return _matchesTupletSyncMargins(attacks, pGrid, meanErrP, meanErr16)


def _crossHandPartnerThreshold(pGrid: GridName, nAttacks: int) -> tuple[int, float, float]:
    minPartner = max(3, nAttacks) if pGrid == "1/12" else (max(4, nAttacks) if pGrid == "1/24" else max(4, nAttacks + 1))
    slotDur = 1.0 / float(_GRID_SUBDIVS[pGrid])
    tol = min(0.055, _CROSS_HAND_SYNC_TOL_FRAC * slotDur) if pGrid == "1/12" else (_CROSS_HAND_SYNC_TOL_FRAC * slotDur)
    return minPartner, slotDur, tol


def _computeCrossHandSyncBonus(
    bIdx: int,
    gName: GridName,
    attacks: list[float],
    partnerBeatGrids: list[GridName] | None,
    partnerBeatAttacks: list[list[float]] | None,
) -> tuple[float, bool]:
    """Bilateral cross-hand subdivision synchrony prior (0.0 on true 3:4 / 2:3 / 6:4 polyrhythms)."""
    if not attacks or partnerBeatGrids is None or partnerBeatAttacks is None:
        return 0.0, False
    if bIdx >= len(partnerBeatGrids) or bIdx >= len(partnerBeatAttacks):
        return 0.0, False
    pGrid, pAtt = partnerBeatGrids[bIdx], partnerBeatAttacks[bIdx]
    if pGrid != gName or pGrid not in ("1/24", "1/12", "1/16"):
        return 0.0, False
    minPartner, slotDur, tol = _crossHandPartnerThreshold(pGrid, len(attacks))
    if len(pAtt) < minPartner:
        return 0.0, False
    nSync = sum(1 for f in attacks if abs(f - round(f / slotDur) * slotDur) <= tol)
    if (nSync / float(len(attacks))) >= _CROSS_HAND_SYNC_MIN_RHO and _hasExclusiveTupletSync(attacks, pGrid, tol):
        return _CROSS_HAND_SYNC_BONUS, True
    return 0.0, False


def _gateSextupletPenalty(
    cnt: int,
    isGenuine32nd: bool,
    nbrDense: bool,
    bothNbrDense: bool,
    basePen: float,
    isGrace16th: bool = False,
    partnerSyncActive: bool = False,
    isCompactSextuplet: bool = False,
) -> tuple[float | None, float]:
    hasSupport = nbrDense or partnerSyncActive or isCompactSextuplet
    if cnt < 5 and not (cnt >= 3 and hasSupport):
        return 2.5, basePen
    if cnt >= 5:
        if not (isGrace16th and not bothNbrDense):
            basePen = 0.004
    elif hasSupport:
        basePen = 0.012 if partnerSyncActive else 0.014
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
    partnerSyncActive: bool = False,
    isCompactSextuplet: bool = False,
) -> tuple[float | None, float]:
    """Strict density + cadence gating separating 1/32, 1/24 sextuplets, 1/12 triplets, and 1/16."""
    basePen = _GRID_BASE_PENALTY[gName]
    if gName == "1/32":
        return (5.0, basePen) if not isGenuine32nd else (None, 0.025)
    if gName == "1/24":
        return _gateSextupletPenalty(
            cnt, isGenuine32nd, nbrDense, bothNbrDense, basePen,
            isGrace16th=isGrace16th, partnerSyncActive=partnerSyncActive, isCompactSextuplet=isCompactSextuplet,
        )
    if gName == "1/12":
        if cnt < 2 or cnt > 4:
            return 1.2, basePen
        if isTriplet and cnt == 3:
            return None, -0.045
        return None, (0.000 if (isTriplet or partnerSyncActive) else basePen)
    if gName == "1/16" and cnt >= 5:
        return (None, basePen) if isGrace16th else (0.35 + 0.08 * (cnt - 4), basePen)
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


def _isStaffCompatibleGrid(gName: GridName, cnt: int, isGenuine32nd: bool, isTriplet: bool) -> bool:
    if gName == "1/24":
        return cnt >= 5
    if gName == "1/12":
        return 2 <= cnt <= 3
    if gName == "1/32":
        return isGenuine32nd
    return cnt <= 4 and not isTriplet if gName == "1/16" else False


def _computePopulisGridBonus(
    bIdx: int, gName: GridName, cnt: int, isGenuine32nd: bool, isTriplet: bool,
    populisPreferredGrids: dict[int, str] | None, beatsPerMeasure: float,
    attacks: list[float] | None = None, downbeatBeatIndices: list[int] | None = None,
) -> float:
    """Per-staff compatibility guard preventing RH sextuplets from forcing 1/24 onto sparse LH beats."""
    if not populisPreferredGrids:
        return 0.0
    mNum = _resolveMeasureNumber(bIdx, beatsPerMeasure, attacks=attacks, downbeatBeatIndices=downbeatBeatIndices)
    if populisPreferredGrids.get(mNum) != gName:
        return 0.0
    return -0.022 if _isStaffCompatibleGrid(gName, cnt, isGenuine32nd, isTriplet) else 0.0


def _isPopulisSextupletBar(populisPreferredGrids: dict[int, str] | None, mNum: int) -> bool:
    if not populisPreferredGrids:
        return False
    if populisPreferredGrids.get(mNum) == "1/24" or populisPreferredGrids.get(mNum - 1) == "1/24":
        return True
    sextCnt = sum(1 for g in populisPreferredGrids.values() if g == "1/24")
    return sextCnt >= max(4, len(populisPreferredGrids) // 3)


def _resolveCrossHandSyncForBeat(
    bIdx: int,
    gName: GridName,
    beatAttacks: list[list[float]],
    nAttacks: list[int],
    isClearTriplet: list[bool],
    partnerBeatGrids: list[GridName] | None,
    partnerBeatAttacks: list[list[float]] | None,
) -> tuple[float, bool]:
    attacks = beatAttacks[bIdx]
    if gName == "1/24" and len(attacks) <= 4:
        lo, hi = max(0, bIdx - 2), min(len(nAttacks), bIdx + 3)
        if not any(nAttacks[k] >= 5 for k in range(lo, hi)):
            return 0.0, False
    if gName == "1/12" and not isClearTriplet[bIdx]:
        anyBinNbr, _ = _hasBinaryNeighborContext(bIdx, beatAttacks)
        if anyBinNbr or len(attacks) >= 4:
            return 0.0, False
    return _computeCrossHandSyncBonus(bIdx, gName, attacks, partnerBeatGrids, partnerBeatAttacks)


def _computeBarNodeGridBias(
    bIdx: int, gName: GridName, cnt: int, isGenuine32nd: bool, isTriplet: bool,
    barNodeGridPriors: dict[int, dict[str, float]] | None, beatsPerMeasure: float,
    attacks: list[float] | None = None, downbeatBeatIndices: list[int] | None = None,
) -> float:
    if not barNodeGridPriors:
        return 0.0
    mNum = _resolveMeasureNumber(bIdx, beatsPerMeasure, attacks=attacks, downbeatBeatIndices=downbeatBeatIndices)
    barMap = barNodeGridPriors.get(mNum)
    if not barMap or gName not in barMap:
        return 0.0
    val = float(barMap[gName])
    if not math.isfinite(val):
        raise ValueError(f"Non-finite barNodeGridPriors[{mNum}][{gName!r}]: {val!r}")
    if val < 0.0 and not (gName == "1/16" and cnt <= 4) and not _isStaffCompatibleGrid(gName, cnt, isGenuine32nd, isTriplet):
        return 0.0
    b3Cap = float(DOMAIN_BUDGETS["grid"]["B3"])
    return max(-b3Cap, min(b3Cap, val))


def _combineGridDomainPriors(neuralAdj: float, barNodeAdj: float, popBonus: float) -> tuple[float, float]:
    grBud = DOMAIN_BUDGETS["grid"]
    b2Cap, b3Cap, maxTot = float(grBud["B2"]), float(grBud["B3"]), float(grBud["maxTotal"])
    rawD3 = (0.65 * barNodeAdj + 0.35 * popBonus) if (barNodeAdj != 0.0 and popBonus != 0.0) else (barNodeAdj + popBonus)
    d3Adj = max(-b3Cap, min(b3Cap, rawD3))
    d2Adj = max(-b2Cap, min(b2Cap, float(neuralAdj)))
    if abs(d2Adj) + abs(d3Adj) > maxTot + 1e-9:
        raise RuntimeError(f"Grid budget invariant violated: |d2|={abs(d2Adj):.4f} + |d3|={abs(d3Adj):.4f} > {maxTot}")
    return d2Adj, d3Adj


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
    partnerBeatGrids: list[GridName] | None = None,
    partnerBeatAttacks: list[list[float]] | None = None,
    neuralAdj: float = 0.0,
    barNodeGridPriors: dict[int, dict[str, float]] | None = None,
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
    isCompactSext = _isCompactSextupletCell(attacks)
    syncBonus, syncActive = _resolveCrossHandSyncForBeat(
        bIdx, gName, beatAttacks, nAttacks, isClearTriplet, partnerBeatGrids, partnerBeatAttacks,
    )

    earlyCost, basePen = _gateGridBasePenalty(
        gName, cnt, isGenuine32nd, nbrDense, bothNbrDense, isClearTriplet[bIdx],
        isGrace16th=isGrace16th, partnerSyncActive=syncActive, isCompactSextuplet=isCompactSext,
    )
    if earlyCost is not None:
        return earlyCost
    if not attacks:
        return basePen

    err = sum(_snapBeatFractionError(f, step) for f in attacks) / float(cnt)
    snappedSlots = [int(round(f * DIVISIONS_PER_QUARTER / float(step))) * step for f in attacks]
    collPen = 0.14 * float(len(snappedSlots) - len(set(snappedSlots)))
    if gName == "1/16" and isGrace16th:
        collPen = min(collPen, 0.03)
    elif gName == "1/24" and cnt == 7 and not isGenuine32nd:
        collPen = min(collPen, 0.05)

    popBonus = _computePopulisGridBonus(
        bIdx, gName, cnt, isGenuine32nd, isClearTriplet[bIdx],
        populisPreferredGrids, beatsPerMeasure, attacks=attacks, downbeatBeatIndices=downbeatBeatIndices,
    )
    barNodeAdj = _computeBarNodeGridBias(
        bIdx, gName, cnt, isGenuine32nd, isClearTriplet[bIdx],
        barNodeGridPriors, beatsPerMeasure, attacks=attacks, downbeatBeatIndices=downbeatBeatIndices,
    )
    d2Adj, d3Adj = _combineGridDomainPriors(float(neuralAdj), barNodeAdj, popBonus)
    return err + basePen + collPen + syncBonus + d2Adj + d3Adj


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
    partnerBeatGrids: list[GridName] | None = None,
    partnerBeatAttacks: list[list[float]] | None = None,
    barNodeGridPriors: dict[int, dict[str, float]] | None = None,
) -> list[GridName]:
    _validateViterbiInputs(nBeats, switchPen, medianSpb, beatsPerMeasure, beatDurs, beatAttacks)
    neuralPots = predictBeatGridPotentials(beatAttacks, beatDurs, medianSpb) if nBeats >= 12 else None
    nStates = len(_GRIDS)
    dp = [[0.0] * nStates for _ in range(nBeats)]
    backptr = [[0] * nStates for _ in range(nBeats)]
    for s, g in enumerate(_GRIDS):
        nAdj0 = float(neuralPots[0, s]) if neuralPots is not None else 0.0
        em0 = _beatGridEmissionCost(
            0, g, beatAttacks, nAttacks, medDts, isClearTriplet,
            populisPreferredGrids, beatsPerMeasure, beatDurs, medianSpb, downbeatBeatIndices,
            partnerBeatGrids=partnerBeatGrids, partnerBeatAttacks=partnerBeatAttacks,
            neuralAdj=nAdj0, barNodeGridPriors=barNodeGridPriors,
        )
        if not math.isfinite(em0):
            raise ValueError(f"Non-finite Viterbi emission cost at beat 0 ({g}): {em0!r}")
        dp[0][s] = em0
    for b in range(1, nBeats):
        for s, g in enumerate(_GRIDS):
            nAdj = float(neuralPots[b, s]) if neuralPots is not None else 0.0
            em = _beatGridEmissionCost(
                b, g, beatAttacks, nAttacks, medDts, isClearTriplet,
                populisPreferredGrids, beatsPerMeasure, beatDurs, medianSpb, downbeatBeatIndices,
                partnerBeatGrids=partnerBeatGrids, partnerBeatAttacks=partnerBeatAttacks,
                neuralAdj=nAdj, barNodeGridPriors=barNodeGridPriors,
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


def extractBeatAttackGrid(
    notes: list[NoteEvent], tempoBpm: float, totalBeats: int, beatTimesSec: list[float] | None = None,
    barNodeChordCardPriors: dict[int, float] | None = None, beatsPerMeasure: float = 4.0,
    downbeatBeatIndices: list[int] | None = None, bh1PairProbs: dict[tuple[int, int], float] | None = None,
) -> list[list[float]]:
    """Extract per-beat dominant-voice chord-atomic fractional onset attacks for DP and cross-hand sync."""
    return _extractChordAtomicBeatAttacks(
        notes, tempoBpm, max(1, int(totalBeats)), beatTimesSec or [],
        barNodeChordCardPriors=barNodeChordCardPriors, beatsPerMeasure=beatsPerMeasure,
        downbeatBeatIndices=downbeatBeatIndices, bh1PairProbs=bh1PairProbs,
    )


def selectOptimalBeatGridsDp(
    notes: list[NoteEvent], tempoBpm: float, totalBeats: int, cfg: ConductorConfig | None = None,
    beatTimesSec: list[float] | None = None, populisPreferredGrids: dict[int, str] | None = None,
    beatsPerMeasure: float = 4.0, divisionsPerQuarter: int = DIVISIONS_PER_QUARTER,
    downbeatBeatIndices: list[int] | None = None, partnerBeatGrids: list[GridName] | None = None,
    partnerBeatAttacks: list[list[float]] | None = None, barNodeGridPriors: dict[int, dict[str, float]] | None = None,
    barNodeChordCardPriors: dict[int, float] | None = None, bh1PairProbs: dict[tuple[int, int], float] | None = None,
) -> list[GridName]:
    """Per-staff deterministic Viterbi DP beat-grid selector with optional bilateral cross-hand sync."""
    if int(divisionsPerQuarter) <= 0:
        raise ValueError(f"divisionsPerQuarter must be > 0, got {divisionsPerQuarter!r}")
    ccfg, nBeats = cfg or ConductorConfig(), max(1, int(totalBeats))
    beatDurs, medianSpb = _computeBeatDurationsAndMedian(nBeats, tempoBpm, beatTimesSec)
    beatAttacks = extractBeatAttackGrid(
        notes, tempoBpm, nBeats, beatTimesSec=beatTimesSec, barNodeChordCardPriors=barNodeChordCardPriors,
        beatsPerMeasure=beatsPerMeasure, downbeatBeatIndices=downbeatBeatIndices, bh1PairProbs=bh1PairProbs,
    )
    return _runViterbiGridDp(
        nBeats=nBeats, beatAttacks=beatAttacks, nAttacks=[len(a) for a in beatAttacks],
        medDts=_computeBeatMedianDts(beatAttacks), isClearTriplet=_detectClearTripletBeats(beatAttacks),
        switchPen=float(ccfg.dpGridSwitchPenalty), populisPreferredGrids=populisPreferredGrids,
        beatsPerMeasure=beatsPerMeasure, beatDurs=beatDurs, medianSpb=medianSpb,
        downbeatBeatIndices=downbeatBeatIndices, partnerBeatGrids=partnerBeatGrids,
        partnerBeatAttacks=partnerBeatAttacks, barNodeGridPriors=barNodeGridPriors,
    )


def resolvePairedHandMap(instIds: list[str]) -> dict[str, str]:
    idSet = set(instIds)
    pairs: dict[str, str] = {}
    for iid in instIds:
        if iid.endswith("_rh") and f"{iid[:-3]}_lh" in idSet:
            lhId = f"{iid[:-3]}_lh"
            pairs[iid] = lhId
            pairs[lhId] = iid
    return pairs


def precomputeBilateralPartnerGrids(
    normalNotesByInst: dict[str, list[NoteEvent]], pairMap: dict[str, str], tempoBpm: float,
    totalBeats: int, cfg: ConductorConfig, beatTimesSec: list[float] | None,
    populisPreferredGrids: dict[int, str] | None, beatsPerMeasure: float, downbeatBeatIndices: list[int] | None,
    barNodeGridPriors: dict[int, dict[str, float]] | None = None,
    barNodeChordCardPriors: dict[int, float] | None = None,
    bh1PairProbs: dict[tuple[int, int], float] | None = None,
) -> dict[str, tuple[list[GridName], list[list[float]]]]:
    pre: dict[str, tuple[list[GridName], list[list[float]]]] = {}
    for iid in sorted(pairMap):
        staffNotes = normalNotesByInst.get(iid, [])
        grids = selectOptimalBeatGridsDp(
            staffNotes, tempoBpm, totalBeats, cfg=cfg, beatTimesSec=beatTimesSec,
            populisPreferredGrids=populisPreferredGrids, beatsPerMeasure=beatsPerMeasure,
            downbeatBeatIndices=downbeatBeatIndices, barNodeGridPriors=barNodeGridPriors,
            barNodeChordCardPriors=barNodeChordCardPriors, bh1PairProbs=bh1PairProbs,
        )
        attacks = extractBeatAttackGrid(
            staffNotes, tempoBpm, totalBeats, beatTimesSec=beatTimesSec,
            barNodeChordCardPriors=barNodeChordCardPriors, beatsPerMeasure=beatsPerMeasure,
            downbeatBeatIndices=downbeatBeatIndices, bh1PairProbs=bh1PairProbs,
        )
        pre[iid] = (grids, attacks)
    return pre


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
