"""Per-staff deterministic Viterbi DP beat-grid selector with bilateral cross-hand sync and `E-H3` prior."""
from __future__ import annotations

import math
from typing import Literal

from engine.conductor.ChordClusterSSOT import resolveCanonicalChordClusters
from engine.conductor.NeuralGridPrior import predictBeatGridPotentials
from engine.Config import ConductorConfig
from engine.Schema import NoteEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat

DIVISIONS_PER_QUARTER = 24

GridName = Literal["1/16", "1/12", "1/24", "1/32"]
_GRID_STEPS: dict[GridName, int] = {"1/16": 6, "1/12": 8, "1/24": 4, "1/32": 3}
_GRID_SUBDIVS: dict[GridName, int] = {"1/16": 4, "1/12": 3, "1/24": 6, "1/32": 8}
_GRID_BASE_PENALTY: dict[GridName, float] = {"1/16": 0.000, "1/12": 0.022, "1/24": 0.055, "1/32": 0.140}
_GRIDS: tuple[GridName, ...] = ("1/16", "1/12", "1/24", "1/32")
_BINARY_3SUBSETS: tuple[tuple[float, float], ...] = ((0.25, 0.50), (0.25, 0.75), (0.50, 0.75))

_CROSS_HAND_SYNC_BONUS: float = -0.028
_CROSS_HAND_SYNC_MIN_RHO: float = 0.65
_CROSS_HAND_SYNC_TOL_FRAC: float = 0.22
_GRID_B2_CAP: float = 0.045


def _gridStepForDivisions(gName: GridName, divisionsPerQuarter: int) -> float:
    if int(divisionsPerQuarter) <= 0:
        raise ValueError(f"divisionsPerQuarter must be > 0, got {divisionsPerQuarter!r}")
    return float(divisionsPerQuarter) / float(_GRID_SUBDIVS[gName])


def _snapBeatFractionError(fracBeats: float, stepDivs: int) -> float:
    posDivs = fracBeats * DIVISIONS_PER_QUARTER
    return abs(posDivs - round(posDivs / float(stepDivs)) * stepDivs) / float(DIVISIONS_PER_QUARTER)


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
    for idx, tVal in enumerate(beatTimesSec):
        if not math.isfinite(tVal):
            raise ValueError(f"Non-finite beatTimesSec[{idx}] = {tVal!r}")
        if idx > 0 and float(tVal) <= float(beatTimesSec[idx - 1]):
            raise ValueError(f"Non-monotonic beatTimesSec at idx {idx}: {tVal} <= {beatTimesSec[idx - 1]}")
    nBts = len(beatTimesSec)
    durs: list[float] = []
    for b in range(nBeats):
        if b + 1 < nBts:
            durs.append(max(0.12, float(beatTimesSec[b + 1] - beatTimesSec[b])))
        else:
            durs.append(durs[-1] if durs else spbFallback)
    sDurs = sorted(durs)
    mid = len(sDurs) // 2
    medSpb = float(sDurs[mid] if len(sDurs) % 2 == 1 else 0.5 * (sDurs[mid - 1] + sDurs[mid]))
    return durs, max(0.12, medSpb)


def _extractChordAtomicBeatAttacks(
    notes: list[NoteEvent],
    tempoBpm: float,
    nBeats: int,
    bts: list[float],
    bh1PairProbs: dict[tuple[int, int], float] | None = None,
) -> list[list[float]]:
    """Extract per-beat dominant-voice attack positions on canonical chord-atomic clusters."""
    useDynamic = len(bts) >= 2
    secPerBeat = 60.0 / max(20.0, float(tempoBpm))
    beatDurs, medianSpb = _computeBeatDurationsAndMedian(nBeats, tempoBpm, bts if useDynamic else None)
    byVoice: dict[int, list[NoteEvent]] = {}
    for n in notes:
        byVoice.setdefault(int(n.voice), []).append(n)
    perBeatVoices: list[dict[int, list[float]]] = [{} for _ in range(nBeats)]
    for v, vNotes in byVoice.items():
        vNotes.sort(key=lambda n: (n.onsetSec, -n.midiPitch))
        noteSpbs: list[float] = []
        for n in vNotes:
            bp = mapTimeToFractionalBeat(n.onsetSec, bts, tempoBpm) if useDynamic else (n.onsetSec / secPerBeat)
            bIdx = max(0, min(nBeats - 1, int(math.floor(bp + 0.045))))
            noteSpbs.append(beatDurs[bIdx])
        clusters = resolveCanonicalChordClusters(
            vNotes,
            localSpb=medianSpb,
            bh1PairProbs=bh1PairProbs,
            localSpbs=noteSpbs,
        )
        for cl in clusters:
            tRep = float(cl[0].onsetSec)
            bp = mapTimeToFractionalBeat(tRep, bts, tempoBpm) if useDynamic else (tRep / secPerBeat)
            rawIdx = int(math.floor(bp + 0.045))
            if 0 <= rawIdx < nBeats:
                perBeatVoices[rawIdx].setdefault(v, []).append(max(0.0, min(0.955, bp - rawIdx)))
    return [
        max(vb.items(), key=lambda pair: (len(pair[1]), -pair[0]))[1] if vb else []
        for vb in perBeatVoices
    ]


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


def _isCleanBinary16thBeat(att: list[float]) -> bool:
    return len(att) == 4 and (sum(_snapBeatFractionError(f, 6) for f in att) / 4.0) <= 0.045


def _hasBinaryNeighborContext(bi: int, beatAttacks: list[list[float]]) -> tuple[bool, bool]:
    leftBin = bi > 0 and _isCleanBinary16thBeat(beatAttacks[bi - 1])
    rightBin = bi + 1 < len(beatAttacks) and _isCleanBinary16thBeat(beatAttacks[bi + 1])
    return (leftBin or rightBin), (leftBin and rightBin)


def _trimLateAnticipationForTriplet(att: list[float]) -> list[float]:
    if len(att) != 4 or att[-1] <= 0.88 or (att[-1] - att[-2]) < 0.18:
        return att
    head = att[:3]
    d1 = head[1] - head[0]
    d2 = head[2] - head[1]
    return head if (0.22 <= min(d1, d2) and max(d1, d2) <= 0.44) else att


def _isBinaryAlignedTriple(att: list[float]) -> bool:
    errs = [_snapBeatFractionError(f, 6) for f in att]
    return (sum(errs) / 3.0) <= 0.048 and max(errs) <= 0.065


def _isShiftInvariantTriplet3(att: list[float], anyBinNbr: bool) -> bool:
    f0 = att[0]
    if f0 > 0.20 or (anyBinNbr and _isBinaryAlignedTriple(att)):
        return False
    d1 = att[1] - f0
    d2 = att[2] - att[1]
    span = att[2] - f0
    loD = min(d1, d2)
    hiD = max(d1, d2)
    if not (0.50 <= span <= 0.82 and 0.22 <= loD and hiD <= 0.44) or (hiD / max(1e-4, loD)) > 1.55:
        return False
    if (
        (not anyBinNbr)
        and (not _isBinaryAlignedTriple(att))
        and f0 <= 0.18
        and loD >= 0.235
        and span >= 0.52
        and (hiD / max(1e-4, loD)) <= 1.38
    ):
        return True
    relErr12 = (abs(d1 - (1.0 / 3.0)) + abs(span - (2.0 / 3.0))) / 3.0
    relErr16 = min((abs(d1 - p1) + abs(span - p2)) / 3.0 for p1, p2 in _BINARY_3SUBSETS)
    return relErr12 <= 0.048 and (relErr16 - relErr12) >= 0.014


def _isContextualTriplet2(att: list[float], bothBinNbr: bool, hasTripletNbr: bool = False) -> bool:
    e16 = sum(_snapBeatFractionError(f, 6) for f in att) / 2.0
    e12 = sum(_snapBeatFractionError(f, 8) for f in att) / 2.0
    if (bothBinNbr and e16 <= 0.045) or max(_snapBeatFractionError(f, 8) for f in att) > 0.035 or (att[1] - att[0]) < 0.25:
        return False
    if not any((0.30 <= f <= 0.40) or (0.60 <= f <= 0.70) for f in att):
        return False
    if hasTripletNbr:
        return e12 <= 0.025 and (e16 - e12) >= 0.028
    return e12 <= 0.016 and e16 >= 0.038


def _isCompactSextupletCell(att: list[float]) -> bool:
    if len(att) != 4 or att[0] > 0.12:
        return False
    dts = sorted(att[k + 1] - att[k] for k in range(3))
    if not (0.115 <= dts[1] <= 0.195 and dts[-1] <= 0.220 and (att[-1] - att[0]) <= 0.56):
        return False
    e24 = sum(_snapBeatFractionError(f, 4) for f in att) / 4.0
    e16 = sum(_snapBeatFractionError(f, 6) for f in att) / 4.0
    return e24 <= 0.025 and e24 < 0.55 * e16


def _detectClearTripletBeats(beatAttacks: list[list[float]]) -> list[bool]:
    nBeats = len(beatAttacks)
    trimmed = [_trimLateAnticipationForTriplet(beatAttacks[bi]) for bi in range(nBeats)]
    binCtx = [_hasBinaryNeighborContext(bi, beatAttacks) for bi in range(nBeats)]
    isClearTriplet = [
        _isShiftInvariantTriplet3(trimmed[bi], binCtx[bi][0]) if len(trimmed[bi]) == 3 else False
        for bi in range(nBeats)
    ]
    for bi in range(nBeats):
        if len(trimmed[bi]) == 2:
            hasTripNbr = (bi > 0 and isClearTriplet[bi - 1]) or (bi + 1 < nBeats and isClearTriplet[bi + 1])
            isClearTriplet[bi] = _isContextualTriplet2(trimmed[bi], binCtx[bi][1], hasTripletNbr=hasTripNbr)
    return isClearTriplet


def _neighborDensityFlags(bIdx: int, nAttacks: list[int]) -> tuple[bool, bool]:
    nBeats = len(nAttacks)
    nbrDense = (bIdx > 0 and nAttacks[bIdx - 1] >= 5) or (bIdx + 1 < nBeats and nAttacks[bIdx + 1] >= 5)
    bothNbrDense = (bIdx > 0 and nAttacks[bIdx - 1] >= 4) and (bIdx + 1 < nBeats and nAttacks[bIdx + 1] >= 4)
    return nbrDense, bothNbrDense


def _localMedianBeatDur(beatDurs: list[float], bIdx: int, fallback: float) -> float:
    if not beatDurs:
        return max(0.12, float(fallback))
    win = sorted(beatDurs[max(0, bIdx - 2) : min(len(beatDurs), bIdx + 3)])
    mid = len(win) // 2
    med = float(win[mid] if len(win) % 2 == 1 else 0.5 * (win[mid - 1] + win[mid]))
    return max(0.12, med)


def _hasBothDenseNeighbors(bIdx: int, nAttacks: list[int], minCnt: int = 7) -> bool:
    return bIdx > 0 and nAttacks[bIdx - 1] >= minCnt and bIdx + 1 < len(nAttacks) and nAttacks[bIdx + 1] >= minCnt


def _hasAnyDenseNeighbor(bIdx: int, nAttacks: list[int], minCnt: int = 7) -> bool:
    return (bIdx > 0 and nAttacks[bIdx - 1] >= minCnt) or (bIdx + 1 < len(nAttacks) and nAttacks[bIdx + 1] >= minCnt)


def _isMetronomic32ndAttacks(attacks: list[float] | None) -> bool:
    return (not attacks) or (sum(_snapBeatFractionError(f, 3) for f in attacks) / float(len(attacks))) <= 0.015


def _isGenuine32ndBeat(
    bIdx: int,
    cnt: int,
    mdt: float,
    nAttacks: list[int],
    beatDurs: list[float],
    medianSpb: float,
    inSextupletCtx: bool,
    attacks: list[float] | None = None,
) -> bool:
    localSpb = _localMedianBeatDur(beatDurs, bIdx, medianSpb)
    if beatDurs and beatDurs[bIdx] > 1.12 * localSpb:
        return False
    if inSextupletCtx:
        if cnt == 8 and attacks is not None and len(attacks) == 8 and mdt <= 0.140:
            e32 = sum(_snapBeatFractionError(f, 3) for f in attacks) / 8.0
            e24 = sum(_snapBeatFractionError(f, 4) for f in attacks) / 8.0
            if e32 <= 0.022 and e32 < 0.55 * e24:
                return True
        cand = (
            cnt >= 8 and (mdt <= 0.1255 or (mdt <= 0.128 and _hasAnyDenseNeighbor(bIdx, nAttacks, 7)))
        ) or (
            cnt == 7 and mdt <= 0.115 and _hasBothDenseNeighbors(bIdx, nAttacks, 7)
        )
        return cand and _isMetronomic32ndAttacks(attacks)
    return (cnt >= 8 and mdt <= 0.142) or (cnt >= 7 and mdt <= 0.128)


def _isBinary16thWithGrace(attacks: list[float]) -> bool:
    if len(attacks) != 5:
        return False
    e16 = sum(_snapBeatFractionError(f, 6) for f in attacks) / 5.0
    e24 = sum(_snapBeatFractionError(f, 4) for f in attacks) / 5.0
    minDt = min(attacks[k + 1] - attacks[k] for k in range(4))
    nAligned = sum(1 for f in attacks if _snapBeatFractionError(f, 6) <= 0.045)
    return nAligned >= 4 and minDt <= 0.14 and e16 < e24


def _matchesTupletSyncMargins(attacks: list[float], pGrid: GridName, meanErrP: float, meanErr16: float) -> bool:
    if pGrid == "1/12":
        return meanErrP <= 0.028 and meanErrP < (meanErr16 - 0.024)
    if 2 <= len(attacks) <= 4:
        minDt = min(attacks[k + 1] - attacks[k] for k in range(len(attacks) - 1))
        return minDt <= 0.205 and meanErrP <= 0.024 and meanErrP < (meanErr16 - 0.026)
    return meanErrP < (meanErr16 - 0.012)


def _hasExclusiveTupletSync(attacks: list[float], pGrid: GridName, tol: float) -> bool:
    if pGrid not in ("1/24", "1/12"):
        return True
    if pGrid == "1/12" and len(attacks) >= 4:
        return False
    subdiv = _GRID_SUBDIVS[pGrid]
    slotDur = 1.0 / float(subdiv)
    effTol = min(tol, 0.055) if pGrid == "1/12" else tol
    nOffBinary = sum(
        1
        for f in attacks
        if abs(f - round(f * subdiv) * slotDur) <= effTol and (int(round(f * subdiv)) % 3) != 0
    )
    if nOffBinary < 1:
        return False
    meanErrP = sum(_snapBeatFractionError(f, _GRID_STEPS[pGrid]) for f in attacks) / float(len(attacks))
    meanErr16 = sum(_snapBeatFractionError(f, 6) for f in attacks) / float(len(attacks))
    return _matchesTupletSyncMargins(attacks, pGrid, meanErrP, meanErr16)


def _computeCrossHandSyncBonus(
    bIdx: int,
    gName: GridName,
    attacks: list[float],
    partnerBeatGrids: list[GridName] | None,
    partnerBeatAttacks: list[list[float]] | None,
) -> tuple[float, bool]:
    if (
        not attacks
        or partnerBeatGrids is None
        or partnerBeatAttacks is None
        or bIdx >= len(partnerBeatGrids)
        or bIdx >= len(partnerBeatAttacks)
    ):
        return 0.0, False
    pGrid = partnerBeatGrids[bIdx]
    pAtt = partnerBeatAttacks[bIdx]
    if pGrid != gName or pGrid not in ("1/24", "1/12", "1/16"):
        return 0.0, False
    if pGrid == "1/12":
        minPartner = max(3, len(attacks))
    elif pGrid == "1/24":
        minPartner = max(4, len(attacks))
    else:
        minPartner = max(4, len(attacks) + 1)
    if len(pAtt) < minPartner:
        return 0.0, False
    slotDur = 1.0 / float(_GRID_SUBDIVS[pGrid])
    rawTol = _CROSS_HAND_SYNC_TOL_FRAC * slotDur
    tol = min(0.055, rawTol) if pGrid == "1/12" else rawTol
    nSync = sum(1 for f in attacks if abs(f - round(f / slotDur) * slotDur) <= tol)
    if (nSync / float(len(attacks))) >= _CROSS_HAND_SYNC_MIN_RHO and _hasExclusiveTupletSync(attacks, pGrid, tol):
        return _CROSS_HAND_SYNC_BONUS, True
    return 0.0, False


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
    basePen = _GRID_BASE_PENALTY[gName]
    if gName == "1/32":
        return (5.0, basePen) if not isGenuine32nd else (None, 0.025)
    if gName == "1/24":
        hasSupport = nbrDense or partnerSyncActive or isCompactSextuplet
        if cnt < 5 and not (cnt >= 3 and hasSupport):
            return 2.5, basePen
        if cnt >= 5 and not (isGrace16th and not bothNbrDense):
            basePen = 0.004
        elif hasSupport:
            basePen = 0.012 if partnerSyncActive else 0.014
        return (0.55, basePen) if (isGenuine32nd and cnt >= 8) else (None, basePen)
    if gName == "1/12":
        if cnt < 2 or cnt > 4:
            return 1.2, basePen
        if isTriplet and cnt == 3:
            return None, -0.045
        return None, (0.000 if (isTriplet or partnerSyncActive) else basePen)
    if gName == "1/16" and cnt >= 5:
        return (None, basePen) if isGrace16th else (0.35 + 0.08 * (cnt - 4), basePen)
    return None, basePen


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
        lo = max(0, bIdx - 2)
        hi = min(len(nAttacks), bIdx + 3)
        if not any(nAttacks[k] >= 5 for k in range(lo, hi)):
            return 0.0, False
    if gName == "1/12" and not isClearTriplet[bIdx]:
        anyBinNbr, _ = _hasBinaryNeighborContext(bIdx, beatAttacks)
        if anyBinNbr or len(attacks) >= 4:
            return 0.0, False
    return _computeCrossHandSyncBonus(bIdx, gName, attacks, partnerBeatGrids, partnerBeatAttacks)


def _beatGridEmissionCost(
    bIdx: int,
    gName: GridName,
    beatAttacks: list[list[float]],
    nAttacks: list[int],
    medDts: list[float],
    isClearTriplet: list[bool],
    beatDurs: list[float],
    medianSpb: float,
    partnerBeatGrids: list[GridName] | None = None,
    partnerBeatAttacks: list[list[float]] | None = None,
    neuralAdj: float = 0.0,
) -> float:
    attacks = beatAttacks[bIdx]
    cnt = len(attacks)
    step = _GRID_STEPS[gName]
    nbrDense, bothNbrDense = _neighborDensityFlags(bIdx, nAttacks)
    isGenuine32nd = _isGenuine32ndBeat(
        bIdx, cnt, medDts[bIdx], nAttacks, beatDurs, medianSpb, nbrDense and bothNbrDense, attacks=attacks,
    )
    isGrace16th = _isBinary16thWithGrace(attacks)
    isCompactSext = _isCompactSextupletCell(attacks)
    syncBonus, syncActive = _resolveCrossHandSyncForBeat(
        bIdx, gName, beatAttacks, nAttacks, isClearTriplet, partnerBeatGrids, partnerBeatAttacks,
    )
    earlyCost, basePen = _gateGridBasePenalty(
        gName,
        cnt,
        isGenuine32nd,
        nbrDense,
        bothNbrDense,
        isClearTriplet[bIdx],
        isGrace16th=isGrace16th,
        partnerSyncActive=syncActive,
        isCompactSextuplet=isCompactSext,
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
    d2Adj = max(-_GRID_B2_CAP, min(_GRID_B2_CAP, float(neuralAdj)))
    return err + basePen + collPen + syncBonus + d2Adj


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
    prevG = _GRIDS[ps]
    if (prevG == "1/16" and g == "1/12" and isClearTriplet[b]) or (
        prevG == "1/12" and g == "1/16" and isClearTriplet[b - 1]
    ):
        return 0.006
    return switchPen


def _runViterbiGridDp(
    nBeats: int,
    beatAttacks: list[list[float]],
    nAttacks: list[int],
    medDts: list[float],
    isClearTriplet: list[bool],
    switchPen: float,
    beatDurs: list[float],
    medianSpb: float,
    partnerBeatGrids: list[GridName] | None = None,
    partnerBeatAttacks: list[list[float]] | None = None,
) -> list[GridName]:
    if nBeats < 1 or not math.isfinite(switchPen) or switchPen < 0.0 or not math.isfinite(medianSpb) or medianSpb <= 0.0:
        raise ValueError(f"Invalid Viterbi DP parameters: nBeats={nBeats}, switchPen={switchPen}, medianSpb={medianSpb}")
    if any(not math.isfinite(d) or d <= 0.0 for d in beatDurs) or any(not math.isfinite(f) for att in beatAttacks for f in att):
        raise ValueError("Non-finite beatDurs or beatAttacks")
    neuralPots = predictBeatGridPotentials(beatAttacks, beatDurs, medianSpb) if nBeats >= 12 else None
    nStates = len(_GRIDS)
    dp = [[0.0] * nStates for _ in range(nBeats)]
    backptr = [[0] * nStates for _ in range(nBeats)]
    for s, g in enumerate(_GRIDS):
        dp[0][s] = _beatGridEmissionCost(
            0,
            g,
            beatAttacks,
            nAttacks,
            medDts,
            isClearTriplet,
            beatDurs,
            medianSpb,
            partnerBeatGrids=partnerBeatGrids,
            partnerBeatAttacks=partnerBeatAttacks,
            neuralAdj=float(neuralPots[0, s]) if neuralPots is not None else 0.0,
        )
    for b in range(1, nBeats):
        for s, g in enumerate(_GRIDS):
            em = _beatGridEmissionCost(
                b,
                g,
                beatAttacks,
                nAttacks,
                medDts,
                isClearTriplet,
                beatDurs,
                medianSpb,
                partnerBeatGrids=partnerBeatGrids,
                partnerBeatAttacks=partnerBeatAttacks,
                neuralAdj=float(neuralPots[b, s]) if neuralPots is not None else 0.0,
            )
            bestCost = float("inf")
            bestPrev = 0
            for ps in range(nStates):
                cand = dp[b - 1][ps] + _viterbiTransitionCost(ps, s, g, b, isClearTriplet, switchPen) + em
                if cand < bestCost:
                    bestCost = cand
                    bestPrev = ps
            dp[b][s] = bestCost
            backptr[b][s] = bestPrev
    seqIdx = [0] * nBeats
    seqIdx[nBeats - 1] = min(range(nStates), key=lambda s: dp[nBeats - 1][s])
    for b in range(nBeats - 2, -1, -1):
        seqIdx[b] = backptr[b + 1][seqIdx[b + 1]]
    return [_GRIDS[s] for s in seqIdx]


def extractBeatAttackGrid(
    notes: list[NoteEvent],
    tempoBpm: float,
    totalBeats: int,
    beatTimesSec: list[float] | None = None,
    bh1PairProbs: dict[tuple[int, int], float] | None = None,
) -> list[list[float]]:
    return _extractChordAtomicBeatAttacks(
        notes,
        tempoBpm,
        max(1, int(totalBeats)),
        beatTimesSec or [],
        bh1PairProbs=bh1PairProbs,
    )


def selectOptimalBeatGridsDp(
    notes: list[NoteEvent],
    tempoBpm: float,
    totalBeats: int,
    cfg: ConductorConfig | None = None,
    beatTimesSec: list[float] | None = None,
    divisionsPerQuarter: int = DIVISIONS_PER_QUARTER,
    partnerBeatGrids: list[GridName] | None = None,
    partnerBeatAttacks: list[list[float]] | None = None,
    bh1PairProbs: dict[tuple[int, int], float] | None = None,
    precomputedBeatAttacks: list[list[float]] | None = None,
) -> list[GridName]:
    """Per-staff deterministic Viterbi DP beat-grid selector with optional bilateral cross-hand sync."""
    if int(divisionsPerQuarter) <= 0:
        raise ValueError(f"divisionsPerQuarter must be > 0, got {divisionsPerQuarter!r}")
    ccfg = cfg or ConductorConfig()
    nBeats = max(1, int(totalBeats))
    beatDurs, medianSpb = _computeBeatDurationsAndMedian(nBeats, tempoBpm, beatTimesSec)
    beatAttacks = (
        precomputedBeatAttacks
        if precomputedBeatAttacks is not None
        else extractBeatAttackGrid(
            notes,
            tempoBpm,
            nBeats,
            beatTimesSec=beatTimesSec,
            bh1PairProbs=bh1PairProbs,
        )
    )
    return _runViterbiGridDp(
        nBeats=nBeats,
        beatAttacks=beatAttacks,
        nAttacks=[len(a) for a in beatAttacks],
        medDts=_computeBeatMedianDts(beatAttacks),
        isClearTriplet=_detectClearTripletBeats(beatAttacks),
        switchPen=float(ccfg.dpGridSwitchPenalty),
        beatDurs=beatDurs,
        medianSpb=medianSpb,
        partnerBeatGrids=partnerBeatGrids,
        partnerBeatAttacks=partnerBeatAttacks,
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
    normalNotesByInst: dict[str, list[NoteEvent]],
    pairMap: dict[str, str],
    tempoBpm: float,
    totalBeats: int,
    cfg: ConductorConfig,
    beatTimesSec: list[float] | None,
    bh1PairProbs: dict[tuple[int, int], float] | None = None,
) -> dict[str, tuple[list[GridName], list[list[float]]]]:
    pre: dict[str, tuple[list[GridName], list[list[float]]]] = {}
    for iid in sorted(pairMap):
        staffNotes = normalNotesByInst.get(iid, [])
        attacks = extractBeatAttackGrid(
            staffNotes,
            tempoBpm,
            totalBeats,
            beatTimesSec=beatTimesSec,
            bh1PairProbs=bh1PairProbs,
        )
        grids = selectOptimalBeatGridsDp(
            staffNotes,
            tempoBpm,
            totalBeats,
            cfg=cfg,
            beatTimesSec=beatTimesSec,
            bh1PairProbs=bh1PairProbs,
            precomputedBeatAttacks=attacks,
        )
        pre[iid] = (grids, attacks)
    return pre


def _snapBeatPosToGrid(
    beatPos: float,
    beatGrids: list[GridName],
    clampEof: bool = True,
    divisionsPerQuarter: int = DIVISIONS_PER_QUARTER,
) -> tuple[int, GridName]:
    if not beatGrids or int(divisionsPerQuarter) <= 0 or not math.isfinite(float(beatPos)):
        raise ValueError(f"Invalid snap arguments: beatPos={beatPos!r}, divs={divisionsPerQuarter!r}")
    divsPerQ = int(divisionsPerQuarter)
    bp = float(beatPos)
    if bp < -0.045:
        g0 = beatGrids[0]
        step = _gridStepForDivisions(g0, divsPerQ)
        return int(round(round((bp * divsPerQ) / step) * step)), g0
    bpPos = max(0.0, bp)
    bIdx = min(len(beatGrids) - 1, int(math.floor(bpPos + 0.045)))
    step = _gridStepForDivisions(beatGrids[bIdx], divsPerQ)
    localDivs = max(0.0, (bpPos - bIdx) * divsPerQ)
    if clampEof and bIdx == len(beatGrids) - 1:
        localDivs = min(localDivs, float(divsPerQ))
    absDiv = max(0, bIdx * divsPerQ + int(round(round(localDivs / step) * step)))
    return absDiv, beatGrids[min(len(beatGrids) - 1, absDiv // divsPerQ)]


def _snapDivToOwnBeatGrid(
    absDiv: int,
    beatGrids: list[GridName],
    clampEof: bool = True,
    divisionsPerQuarter: int = DIVISIONS_PER_QUARTER,
) -> tuple[int, GridName]:
    if not beatGrids or int(divisionsPerQuarter) <= 0:
        raise ValueError(f"Invalid beatGrids or divisionsPerQuarter={divisionsPerQuarter!r}")
    divsPerQ = int(divisionsPerQuarter)
    d = max(0, int(absDiv))
    bIdx = min(len(beatGrids) - 1, d // divsPerQ)
    step = _gridStepForDivisions(beatGrids[bIdx], divsPerQ)
    local = d - bIdx * divsPerQ
    if clampEof and bIdx == len(beatGrids) - 1:
        local = min(local, divsPerQ)
    snappedAbs = bIdx * divsPerQ + int(round(round(local / step) * step))
    return snappedAbs, beatGrids[min(len(beatGrids) - 1, snappedAbs // divsPerQ)]
