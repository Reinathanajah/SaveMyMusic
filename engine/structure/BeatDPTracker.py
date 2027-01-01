from __future__ import annotations

import math

import numpy as np

from engine.Schema import NoteEvent

_MIN_BEAT_SPACING_SEC: float = 0.15
_DP_NEG_INF: float = -1e9
_DP_VALID_FLOOR: float = -1e8


def _hasStrongPickupPeak(
    segDb100: np.ndarray,
    tau100: float,
    zeroSpan: int,
    nPhases: int,
    thresh: float,
) -> bool:
    nDb = len(segDb100)
    rad = max(3, int(round(0.18 * tau100)))
    for p in range(1, nPhases):
        center = int(round(p * tau100))
        lo = max(zeroSpan, center - rad)
        hi = min(nDb, center + rad + 1)
        if hi > lo and float(np.max(segDb100[lo:hi])) >= thresh:
            return True
    return False


def isOpeningAnacrusisPulse(
    segDb100: np.ndarray,
    tauClean: np.ndarray,
    nPhases: int,
    decim: int = 2,
) -> bool:
    """Return True when frame 0 lacks a downbeat accent while a strong downbeat lands at beat offset 1..nPhases-1."""
    if nPhases < 2 or len(segDb100) < 4 or len(tauClean) == 0:
        return False
    zeroSpan = min(len(segDb100), max(3, int(decim) * 2))
    db0 = float(np.max(segDb100[:zeroSpan]))
    if db0 >= 0.15:
        return False
    tau100 = max(4.0, float(tauClean[0]) * max(1, int(decim)))
    return _hasStrongPickupPeak(segDb100, tau100, zeroSpan, nPhases, max(1.5, 4.0 * db0))


def _cleanSortedClusters(
    clusters: list[tuple[float, list[NoteEvent]]],
) -> list[tuple[float, list[NoteEvent]]]:
    """Filter non-finite timestamps and sort clusters chronologically."""
    cleaned: list[tuple[float, list[NoteEvent]]] = []
    for tC, grp in clusters:
        if not math.isfinite(float(tC)):
            continue
        realGrp = list(grp)
        if realGrp:
            cleaned.append((float(tC), realGrp))
    cleaned.sort(key=lambda c: c[0])
    return cleaned


def _downsamplePair(
    arr: np.ndarray,
    nDp: int,
    decim: int = 2,
    mode: str = "max",
    fillValue: float = 0.0,
) -> np.ndarray:
    """Safely sanitize, length-pad, and decimate a 1D envelope/curve to length nDp without broadcast errors."""
    if nDp <= 0:
        return np.empty(0, dtype=np.float64)
    clean = np.nan_to_num(np.asarray(arr, dtype=np.float64).ravel(), nan=fillValue, posinf=fillValue, neginf=fillValue)
    need = nDp * decim
    if clean.size == 0:
        padded = np.full(need, fillValue, dtype=np.float64)
    elif clean.size < need:
        padded = np.pad(clean, (0, need - clean.size), mode="edge")
    else:
        padded = clean[:need]
    if decim <= 1:
        return padded[:nDp]
    blocks = padded.reshape(nDp, decim)
    return np.mean(blocks, axis=1) if mode == "mean" else np.max(blocks, axis=1)


def _applyCaesuraGuard(
    obs: np.ndarray,
    segClusters: list[tuple[float, list[NoteEvent]]],
    tOrigin: float,
    dpFps: float,
) -> np.ndarray:
    """F12 Silent-Caesura Phantom-Beat Guard: discourage phantom beats in silent dramatic pauses."""
    cleanCl = _cleanSortedClusters(segClusters)
    if not cleanCl or len(obs) == 0:
        return obs
    cTArr = np.array([c[0] for c in cleanCl], dtype=np.float64)
    dpTimes = tOrigin + np.arange(len(obs), dtype=np.float64) / float(dpFps)
    insPos = np.searchsorted(cTArr, dpTimes)
    dRight = np.where(insPos < len(cTArr), np.abs(cTArr[np.minimum(insPos, len(cTArr) - 1)] - dpTimes), 9.9)
    dLeft = np.where(insPos > 0, np.abs(dpTimes - cTArr[np.maximum(insPos - 1, 0)]), 9.9)
    emptyAir = (np.minimum(dLeft, dRight) > 0.25) & (obs < -0.05)
    return np.where(emptyAir, obs - 0.55, obs)


def _buildPhaseBonuses(
    segDb: np.ndarray,
    nDp: int,
    nPhases: int,
    downbeatWeight: float,
    decim: int,
) -> np.ndarray:
    dbDp = _downsamplePair(segDb, nDp, decim=decim, mode="max", fillValue=0.0)
    dbStd = float(np.std(dbDp))
    dbNorm = np.clip((dbDp - float(np.mean(dbDp))) / dbStd, -0.6, 2.6) if dbStd > 1e-6 else np.zeros(nDp, dtype=np.float64)
    pBonus = np.full((nDp, nPhases), -0.24 * downbeatWeight, dtype=np.float64) * dbNorm[:, None]
    pBonus[:, 0] = downbeatWeight * dbNorm
    if nPhases >= 4 and (nPhases % 2 == 0):
        pBonus[:, nPhases // 2] = 0.14 * downbeatWeight * dbNorm
    return pBonus


def _buildClusterCumCounts(
    segClusters: list[tuple[float, list[NoteEvent]]],
    tOrigin: float,
    nDp: int,
    dpFps: float,
) -> np.ndarray | None:
    if not segClusters or nDp <= 0:
        return None
    counts = np.zeros(nDp, dtype=np.int32)
    for tC, _ in segClusters:
        idx = int(round((tC - tOrigin) * dpFps))
        if 0 <= idx < nDp:
            counts[idx] += 1
    cum = np.zeros(nDp + 1, dtype=np.int32)
    np.cumsum(counts, out=cum[1:])
    return cum


def _computeMotorLockProfile(
    cumCounts: np.ndarray | None,
    tauClean: np.ndarray,
    nDp: int,
) -> np.ndarray:
    if cumCounts is None or len(cumCounts) < nDp + 1 or nDp == 0:
        return np.zeros(nDp, dtype=bool)
    tIdx = np.arange(nDp, dtype=np.int32)
    winHalf = np.maximum(2, np.rint(2.0 * tauClean).astype(np.int32))
    wLo = np.maximum(0, tIdx - winHalf)
    wHi = np.minimum(nDp, tIdx + winHalf)
    winBeats = np.maximum(1.0, (wHi - wLo).astype(np.float64) / tauClean)
    localM = (cumCounts[wHi] - cumCounts[wLo]).astype(np.float64) / winBeats
    prevLo = np.maximum(0, tIdx - np.maximum(2, np.rint(1.25 * tauClean).astype(np.int32)))
    recentCnt = cumCounts[tIdx] - cumCounts[prevLo]
    isSparseCadence = (recentCnt < 3) | (localM < 3.50)
    return ~isSparseCadence


def _estimateRegimeMotorCnt(
    cumCounts: np.ndarray | None,
    tauClean: np.ndarray,
    motorLocked: np.ndarray,
) -> float:
    """Estimate regime-typical clusters/beat on dense motoric passages so sparse cadences do not cause re-entry amnesia."""
    nDp = len(tauClean)
    if cumCounts is None or len(cumCounts) < nDp + 1 or nDp == 0:
        return 0.0
    lockedIdx = np.flatnonzero(motorLocked)
    if lockedIdx.size < 8:
        return 0.0
    taus = np.maximum(2, np.rint(tauClean[lockedIdx]).astype(np.int32))
    lo = np.maximum(0, lockedIdx - taus)
    valid = (lockedIdx - lo) >= np.maximum(2, taus // 2)
    if int(np.sum(valid)) < 8:
        return 0.0
    spanBeats = (lockedIdx[valid] - lo[valid]).astype(np.float64) / np.maximum(2.0, tauClean[lockedIdx[valid]])
    rates = (cumCounts[lockedIdx[valid]] - cumCounts[lo[valid]]).astype(np.float64) / np.maximum(0.5, spanBeats)
    dense = rates[rates >= 3.5]
    return float(np.median(dense)) if dense.size >= 8 else 0.0


def _buildTransitionPenalties(
    t: int,
    sLo: int,
    sHi: int,
    tau: float,
    nPhases: int,
    tightFast: float,
    slowMid: float,
    slowBar: float,
    prevPhaseOrder: np.ndarray,
    prevCnt4: np.ndarray,
    emaCnt4: np.ndarray,
    cumCounts: np.ndarray | None,
    isMotorLocked: bool,
    regimeMotorCnt: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    deltas = (t - np.arange(sLo, sHi, dtype=np.float64)) / tau
    logD2 = np.log(deltas) ** 2
    penMid = np.where(deltas < 1.0, tightFast * logD2, slowMid * logD2)
    penBar = np.where(deltas < 1.0, tightFast * logD2, slowBar * logD2)
    penCols = np.column_stack([penBar] + [penMid] * (nPhases - 1))
    if cumCounts is None:
        return penCols, None
    curCnt = (cumCounts[t] - cumCounts[sLo:sHi]).astype(np.float64)
    if not isMotorLocked:
        return penCols, curCnt
    prevCnt = prevCnt4[sLo:sHi, :][:, prevPhaseOrder]
    rawEma = emaCnt4[sLo:sHi, :][:, prevPhaseOrder]
    # On immediate re-entry from a sparse cadence into a dense motoric passage, anchor against regimeMotorCnt
    # so stretched tempo windows cannot pack >1.2x a normal motoric beat into a single beat step.
    emaCnt = np.where((rawEma < 3.5) & (regimeMotorCnt >= 4.0), regimeMotorCnt, rawEma)
    refDen = np.maximum(4.0, emaCnt)
    diffPrev = np.where(prevCnt >= 3.5, np.abs(curCnt[:, None] - prevCnt) / refDen, 0.0)
    diffEma = np.where(emaCnt >= 3.5, np.abs(curCnt[:, None] - emaCnt) / refDen, 0.0)
    motorSlow = max(slowMid, 0.90 * tightFast)
    isCompress = (deltas[:, None] > 1.12) & (emaCnt >= 3.5) & (curCnt[:, None] > 1.15 * emaCnt)
    penComp = np.where(deltas < 1.0, tightFast * logD2, motorSlow * logD2)
    penCols = np.where(isCompress, penComp[:, None], penCols)
    isDensityDrop = (deltas[:, None] >= 0.88) & (emaCnt >= 3.5) & (curCnt[:, None] < 0.45 * emaCnt)
    rawSubPen = 2.4 * (diffEma ** 2) + 1.2 * (diffPrev ** 2) + np.where(isCompress, 16.0 * (diffEma ** 2), 0.0)
    subPen = np.where(isDensityDrop, 0.0, rawSubPen)
    return penCols + subPen, curCnt


def _interpolateRelaxedGapBeats(frames: list[int], tauClean: np.ndarray) -> list[int]:
    """Restore intermediate silent beats across relaxed caesura jumps (`>= 1.92*tau`) without splitting normal ritardandos."""
    if len(frames) < 2:
        return frames
    out: list[int] = [frames[0]]
    for nxtF in frames[1:]:
        prevF = out[-1]
        gap = nxtF - prevF
        locTau = float(tauClean[min(len(tauClean) - 1, max(0, (prevF + nxtF) // 2))])
        if locTau > 1.0 and gap >= 1.92 * locTau:
            nSteps = max(2, int(round(float(gap) / locTau)))
            for j in range(1, nSteps):
                midF = prevF + int(round((j * gap) / float(nSteps)))
                if midF > out[-1] and midF < nxtF:
                    out.append(midF)
        out.append(nxtF)
    return out


def _fallbackRelaxedPredecessor4(
    D4: np.ndarray,
    back4: np.ndarray,
    obsVal: float,
    pBonusRow: np.ndarray,
    prevPhaseOrder: np.ndarray,
    t: int,
    tau: float,
) -> None:
    """Link across extreme fermata/rubato gaps so backtracking never severs the first half of the piece."""
    rLo = max(0, int(round(t - 6.0 * tau)))
    if rLo < t:
        prevBlock = D4[rLo:t, :][:, prevPhaseOrder]
        deltas = np.maximum(1.0, (t - np.arange(rLo, t, dtype=np.float64)) / max(1.0, tau))
        pen = np.minimum(25.0, 2.0 + 3.0 * (np.log(deltas) ** 2))[:, None]
        relaxed = prevBlock - pen
        relIdx = np.argmax(relaxed, axis=0)
        relVals = relaxed[relIdx, np.arange(D4.shape[1])]
        ok = relVals > _DP_VALID_FLOOR
        if np.any(ok):
            D4[t, ok] = obsVal + pBonusRow[ok] + relVals[ok]
            back4[t, ok] = rLo + relIdx[ok]
            if not np.all(ok):
                D4[t, ~ok] = obsVal + pBonusRow[~ok] - 2.0
            return
    D4[t, :] = obsVal + pBonusRow - 2.0


def _fallbackRelaxedPredecessor1(
    D: np.ndarray,
    back: np.ndarray,
    obsVal: float,
    t: int,
    tau: float,
) -> None:
    rLo = max(0, int(round(t - 6.0 * tau)))
    if rLo < t:
        deltas = np.maximum(1.0, (t - np.arange(rLo, t, dtype=np.float64)) / max(1.0, tau))
        relaxed = D[rLo:t] - np.minimum(25.0, 2.0 + 3.0 * (np.log(deltas) ** 2))
        bestRel = int(np.argmax(relaxed))
        if float(relaxed[bestRel]) > _DP_VALID_FLOOR:
            D[t] = obsVal + float(relaxed[bestRel])
            back[t] = rLo + bestRel
            return
    D[t] = obsVal - 2.0
    back[t] = -1


def _solve4stateBarPhaseDp(
    obs: np.ndarray,
    tau50: np.ndarray,
    segDb100: np.ndarray,
    tightness: float,
    downbeatWeight: float,
    beatsPerBar: int = 4,
    decim: int = 2,
    clusterCumCounts: np.ndarray | None = None,
) -> list[int]:
    """Multi-phase (3/4, 4/4, etc.) bar-phase Viterbi DP supporting anacrusis initial phases."""
    nDp = len(obs)
    if nDp == 0:
        return []
    nPhases = max(2, int(beatsPerBar))
    obsClean = np.nan_to_num(np.asarray(obs, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tauClean = np.maximum(2.0, _downsamplePair(tau50, nDp, decim=1, mode="mean", fillValue=25.0))
    pBonus = _buildPhaseBonuses(segDb100, nDp, nPhases, downbeatWeight, decim)
    hasCum = clusterCumCounts is not None and len(clusterCumCounts) >= nDp + 1
    cumArr = np.asarray(clusterCumCounts, dtype=np.int32) if hasCum else None
    motorLocked = _computeMotorLockProfile(cumArr, tauClean, nDp)
    regimeMotorCnt = _estimateRegimeMotorCnt(cumArr, tauClean, motorLocked)

    D4 = np.full((nDp, nPhases), _DP_NEG_INF, dtype=np.float64)
    back4 = np.full((nDp, nPhases), -1, dtype=np.int32)
    prevCnt4 = np.zeros((nDp, nPhases), dtype=np.float64)
    emaCnt4 = np.zeros((nDp, nPhases), dtype=np.float64)
    D4[0, :] = obsClean[0] + pBonus[0, :]
    if not isOpeningAnacrusisPulse(segDb100, tauClean, nPhases, decim):
        D4[0, 0] += 0.25 * downbeatWeight
    prevPhaseOrder = np.roll(np.arange(nPhases, dtype=np.int32), 1)
    tightFast = float(tightness)
    tightSlowMid = max(6.0, 0.45 * tightFast)
    tightSlowBar = max(4.5, 0.30 * tightFast)

    for t in range(1, nDp):
        tau = float(tauClean[t])
        sLo = max(0, int(round(t - 2.15 * tau)))
        sHi = min(t, int(round(t - 0.68 * tau)) + 1)
        if sHi <= sLo:
            if t <= int(round(0.60 * tau)):
                D4[t, :] = obsClean[t] + pBonus[t, :]
            continue
        locked = bool(motorLocked[t])
        penCols, curCnt = _buildTransitionPenalties(
            t, sLo, sHi, tau, nPhases, tightFast,
            tightSlowMid, tightSlowBar,
            prevPhaseOrder, prevCnt4, emaCnt4, cumArr, locked,
            regimeMotorCnt=regimeMotorCnt,
        )
        cands = D4[sLo:sHi, :][:, prevPhaseOrder] - penCols
        bestRel = np.argmax(cands, axis=0)
        bestVals = cands[bestRel, np.arange(nPhases)]
        valid = bestVals > _DP_VALID_FLOOR
        if np.any(valid):
            D4[t, valid] = obsClean[t] + pBonus[t, valid] + bestVals[valid]
            bestS = sLo + bestRel[valid]
            back4[t, valid] = bestS
            if curCnt is not None:
                chosenCnt = curCnt[bestRel[valid]]
                prevCnt4[t, valid] = chosenCnt
                oldEma = emaCnt4[bestS, prevPhaseOrder[valid]]
                emaCnt4[t, valid] = np.where(
                    chosenCnt < 3.5,
                    0.0,
                    np.where(oldEma >= 3.5, 0.82 * oldEma + 0.18 * chosenCnt, chosenCnt),
                )
        else:
            _fallbackRelaxedPredecessor4(D4, back4, float(obsClean[t]), pBonus[t, :], prevPhaseOrder, t, tau)

    tailTau = float(np.median(tauClean[-min(nDp, 10) :]))
    tailStart = max(0, nDp - max(10, int(round(1.6 * tailTau))))
    flatBest = int(np.argmax(D4[tailStart:, :]))
    curT = tailStart + (flatBest // nPhases)
    curP = flatBest % nPhases
    frames: list[int] = []
    while curT >= 0:
        frames.append(curT)
        nxtT = int(back4[curT, curP])
        curP = (curP - 1) % nPhases
        curT = nxtT
    frames.reverse()
    return _interpolateRelaxedGapBeats(frames, tauClean)


def _solve1stateEllisDp(
    obs: np.ndarray,
    tau50: np.ndarray,
    tightness: float,
    clusterCumCounts: np.ndarray | None = None,
) -> list[int]:
    nDp = len(obs)
    if nDp == 0:
        return []
    obsClean = np.nan_to_num(np.asarray(obs, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tauClean = np.maximum(2.0, _downsamplePair(tau50, nDp, decim=1, mode="mean", fillValue=25.0))
    hasCum = clusterCumCounts is not None and len(clusterCumCounts) >= nDp + 1
    cumArr = np.asarray(clusterCumCounts, dtype=np.int32) if hasCum else None
    motorLocked = _computeMotorLockProfile(cumArr, tauClean, nDp)
    regimeMotorCnt = _estimateRegimeMotorCnt(cumArr, tauClean, motorLocked)
    prevCnt = np.zeros(nDp, dtype=np.float64)
    emaCnt = np.zeros(nDp, dtype=np.float64)
    D = np.full(nDp, _DP_NEG_INF, dtype=np.float64)
    back = np.full(nDp, -1, dtype=np.int32)
    D[0] = obsClean[0]
    for t in range(1, nDp):
        tau = float(tauClean[t])
        sLo = max(0, int(round(t - 1.75 * tau)))
        sHi = min(t, int(round(t - 0.60 * tau)) + 1)
        if sHi <= sLo:
            if t <= int(round(0.60 * tau)):
                D[t] = obsClean[t]
                back[t] = -1
            continue
        deltas = (t - np.arange(sLo, sHi, dtype=np.float64)) / tau
        pen = tightness * (np.log(deltas) ** 2)
        curCnt = (cumArr[t] - cumArr[sLo:sHi]).astype(np.float64) if cumArr is not None else None
        if curCnt is not None and bool(motorLocked[t]):
            pSlice = prevCnt[sLo:sHi]
            rawEma = emaCnt[sLo:sHi]
            eSlice = np.where((rawEma < 3.5) & (regimeMotorCnt >= 4.0), regimeMotorCnt, rawEma)
            refDen = np.maximum(4.0, eSlice)
            diffPrev = np.where(pSlice >= 3.5, np.abs(curCnt - pSlice) / refDen, 0.0)
            diffEma = np.where(eSlice >= 3.5, np.abs(curCnt - eSlice) / refDen, 0.0)
            isCompress = (deltas > 1.12) & (eSlice >= 3.5) & (curCnt > 1.15 * eSlice)
            isTruncate = (deltas < 0.88) & (eSlice >= 3.5) & (curCnt < 0.85 * eSlice)
            isDensityDrop = (deltas >= 0.88) & (eSlice >= 3.5) & (curCnt < 0.45 * eSlice)
            rawSubPen = (
                2.4 * (diffEma ** 2)
                + 1.2 * (diffPrev ** 2)
                + np.where(isCompress | isTruncate, 16.0 * (diffEma ** 2), 0.0)
            )
            pen = pen + np.where(isDensityDrop, 0.0, rawSubPen)
        cands = D[sLo:sHi] - pen
        relBest = int(np.argmax(cands))
        if float(cands[relBest]) > _DP_VALID_FLOOR:
            bestS = sLo + relBest
            D[t] = obsClean[t] + float(cands[relBest])
            back[t] = bestS
            if curCnt is not None:
                chosenCnt = float(curCnt[relBest])
                prevCnt[t] = chosenCnt
                oldEma = float(emaCnt[bestS])
                if chosenCnt < 3.5:
                    emaCnt[t] = 0.0
                else:
                    emaCnt[t] = (0.82 * oldEma + 0.18 * chosenCnt) if oldEma >= 3.5 else chosenCnt
        else:
            _fallbackRelaxedPredecessor1(D, back, float(obsClean[t]), t, tau)

    tailTau = float(np.median(tauClean[-min(nDp, 10) :]))
    tailStart = max(0, nDp - max(10, int(round(1.6 * tailTau))))
    cur = tailStart + int(np.argmax(D[tailStart:]))
    frames: list[int] = []
    while cur >= 0:
        frames.append(cur)
        cur = int(back[cur])
    frames.reverse()
    return _interpolateRelaxedGapBeats(frames, tauClean)


def _isBassSnapNote(n: NoteEvent) -> bool:
    return n.midiPitch <= 52 or (n.instrumentId == "piano_lh" and n.midiPitch <= 72)


def _microSnapBeatsToClusters(
    beatsSec: list[float],
    segClusters: list[tuple[float, list[NoteEvent]]],
) -> list[float]:
    cleanCl = _cleanSortedClusters(segClusters)
    if not cleanCl:
        return beatsSec
    cTimes = np.array([c[0] for c in cleanCl], dtype=np.float64)
    cWeights = np.array(
        [
            float(np.mean([n.velocity for n in c[1]]))
            * (1.0 + 0.4 * min(4, len(c[1]) - 1))
            * (2.2 if any(_isBassSnapNote(n) for n in c[1]) else 1.0)
            for c in cleanCl
        ],
        dtype=np.float64,
    )
    snapped: list[float] = []
    for bt in beatsSec:
        near = np.where(np.abs(cTimes - bt) <= 0.028)[0]
        if len(near) > 0:
            btNew = float(cTimes[near[int(np.argmax(cWeights[near]))]])
            if not snapped or btNew > snapped[-1] + _MIN_BEAT_SPACING_SEC:
                snapped.append(btNew)
            elif bt > snapped[-1] + _MIN_BEAT_SPACING_SEC:
                snapped.append(bt)
        elif not snapped or bt > snapped[-1] + _MIN_BEAT_SPACING_SEC:
            snapped.append(bt)
    return snapped


def _resolveRegimeAttackBounds(
    segEnv: np.ndarray,
    segClusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    fps: int,
) -> tuple[float, float] | None:
    if segClusters:
        return segClusters[0][0], segClusters[-1][0]
    nz = np.where(segEnv > 0.15)[0]
    if len(nz) == 0:
        return None
    return regimeStartSec + float(nz[0]) / float(fps), regimeStartSec + float(nz[-1]) / float(fps)


def _prepareDpObs(
    subEnv: np.ndarray,
    segClusters: list[tuple[float, list[NoteEvent]]],
    tOrigin: float,
    nDp: int,
    dpFps: float,
    useGentleBase: bool,
    decim: int = 2,
) -> np.ndarray:
    if nDp <= 0:
        return np.empty(0, dtype=np.float64)
    obs = _downsamplePair(subEnv, nDp, decim=decim, mode="max", fillValue=0.0)
    obsBase = float(np.percentile(obs, 58))
    if obsBase < 1e-4 and np.any(obs > 0):
        obsBase = 0.22 * float(np.percentile(obs[obs > 0], 40))
    obs = _applyCaesuraGuard(obs - (0.90 if useGentleBase else 1.05) * obsBase, segClusters, tOrigin, dpFps)
    obs[0] += 0.65
    return obs


def _buildDpTauCurve(
    bpmCurve: np.ndarray,
    startRel: int,
    endRel: int,
    nDp: int,
    decim: int,
    dpFps: float,
    bpmMin: float,
    bpmMax: float,
) -> np.ndarray:
    loBpm = max(15.0, float(bpmMin))
    hiBpm = max(loBpm, float(bpmMax))
    bpmClean = np.nan_to_num(np.asarray(bpmCurve, dtype=np.float64), nan=100.0, posinf=hiBpm, neginf=loBpm)
    subBpm = bpmClean[startRel:endRel] if len(bpmClean) > startRel else bpmClean
    bpmDp = np.clip(_downsamplePair(subBpm, nDp, decim=decim, mode="mean", fillValue=100.0), loBpm, hiBpm)
    tauLo = max(2.0, dpFps * 60.0 / hiBpm)
    tauHi = dpFps * 60.0 / loBpm
    return np.clip(dpFps * 60.0 / bpmDp, tauLo, tauHi)


def _dispatchBeatDp(
    obs: np.ndarray,
    tauDp: np.ndarray,
    downbeatEnv: np.ndarray | None,
    i0: int,
    i1: int,
    startRel: int,
    endRel: int,
    enablePhaseLock: bool,
    tightness: float,
    downbeatWeight: float,
    beatsPerBar: int,
    decim: int,
    clusterCumCounts: np.ndarray | None = None,
) -> list[int]:
    if not enablePhaseLock or downbeatEnv is None or len(downbeatEnv) <= i0:
        return _solve1stateEllisDp(obs, tauDp, tightness, clusterCumCounts=clusterCumCounts)
    dbSeg = np.asarray(downbeatEnv, dtype=np.float64)[i0:i1]
    subDb = dbSeg[startRel:endRel] if len(dbSeg) > startRel else np.zeros(0, dtype=np.float64)
    return _solve4stateBarPhaseDp(
        obs, tauDp, subDb, tightness, downbeatWeight,
        beatsPerBar=beatsPerBar, decim=decim, clusterCumCounts=clusterCumCounts,
    )


def _trackBeatsTimeVaryingDp(
    env: np.ndarray,
    bpmCurve: np.ndarray,
    regimeStartSec: float,
    regimeEndSec: float,
    clusters: list[tuple[float, list[NoteEvent]]],
    fps: int = 100,
    tightness: float = 18.0,
    downbeatEnv: np.ndarray | None = None,
    enablePhaseLock: bool = False,
    downbeatWeight: float = 0.42,
    bpmMin: float = 36.0,
    bpmMax: float = 220.0,
    beatsPerBar: int = 4,
) -> list[float]:
    """Time-varying Ellis / Multi-Phase Viterbi DP beat tracker along local `bpmCurve`."""
    if isinstance(fps, bool) or not isinstance(fps, (int, np.integer)) or int(fps) <= 0:
        raise ValueError(f"fps must be a positive int, got {fps!r}")
    fpsInt = int(fps)
    if not (math.isfinite(regimeStartSec) and math.isfinite(regimeEndSec)) or regimeEndSec <= regimeStartSec:
        return []
    envClean = np.nan_to_num(np.asarray(env, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    i0 = max(0, int(round(regimeStartSec * fpsInt)))
    i1 = min(len(envClean), int(round(regimeEndSec * fpsInt)))
    segEnv = envClean[i0:i1]
    if len(segEnv) < max(4, int(round(0.20 * fpsInt))):
        return []

    segClusters = _cleanSortedClusters([c for c in clusters if regimeStartSec - 0.02 <= c[0] <= regimeEndSec + 1e-6])
    bounds = _resolveRegimeAttackBounds(segEnv, segClusters, regimeStartSec, fpsInt)
    if bounds is None:
        return []
    firstAttackSec, lastAttackSec = bounds

    decim = 2 if fpsInt >= 40 else 1
    dpFps = float(fpsInt) / float(decim)
    startRel = max(0, int(round((firstAttackSec - regimeStartSec) * fpsInt)))
    endRel = min(len(segEnv), int(round((lastAttackSec - regimeStartSec) * fpsInt)) + int(round(0.50 * fpsInt)))
    subEnv = segEnv[startRel:endRel]
    nDp = len(subEnv) // decim
    if nDp < max(4, int(round(0.20 * dpFps))):
        return [max(regimeStartSec, min(regimeEndSec, firstAttackSec))]

    tOrigin = regimeStartSec + startRel / float(fpsInt)
    useGentleBase = bool(enablePhaseLock and downbeatEnv is not None)
    obs = _prepareDpObs(subEnv, segClusters, tOrigin, nDp, dpFps, useGentleBase, decim=decim)
    tauDp = _buildDpTauCurve(bpmCurve, startRel, endRel, nDp, decim, dpFps, bpmMin, bpmMax)
    cumCounts = _buildClusterCumCounts(segClusters, tOrigin, nDp, dpFps)
    beatFrames = _dispatchBeatDp(
        obs, tauDp, downbeatEnv, i0, i1, startRel, endRel, enablePhaseLock,
        tightness, downbeatWeight, beatsPerBar, decim, clusterCumCounts=cumCounts,
    )
    rawBeats = [tOrigin + (f / dpFps) for f in beatFrames]
    cleanBeats: list[float] = []
    for bt in _microSnapBeatsToClusters(rawBeats, segClusters):
        if not cleanBeats or bt > cleanBeats[-1] + _MIN_BEAT_SPACING_SEC:
            cleanBeats.append(bt)
    return cleanBeats
