from __future__ import annotations

import numpy as np


def _samplePeak(env: np.ndarray, tSec: float, fps: int, rad: int = 3) -> float:
    n = len(env)
    if n == 0:
        return 0.0
    c = int(round(tSec * fps))
    lo, hi = max(0, c - rad), min(n, c + rad + 1)
    return float(np.max(env[lo:hi])) if hi > lo else 0.0


def _zNormalize(arr: np.ndarray) -> np.ndarray:
    return (arr - float(np.mean(arr))) / (float(np.std(arr)) + 1e-9)


def _hasStrongPickupPeak(
    segDb100: np.ndarray, tau100: float, zeroSpan: int, nPhases: int, thresh: float,
) -> bool:
    nDb = len(segDb100)
    rad = max(3, int(round(0.18 * tau100)))
    for p in range(1, nPhases):
        center = int(round(p * tau100))
        lo, hi = max(zeroSpan, center - rad), min(nDb, center + rad + 1)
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


def _openingRegimeEnd(nBeats: int, phaseResetBeats: list[int], stepPeriod: int) -> int:
    validResets = [rb for rb in phaseResetBeats if stepPeriod <= rb < nBeats]
    return min(validResets) if validResets else nBeats


def _sampleOpeningEnvelopes(
    beatTimes: list[float], envDeepBass: np.ndarray, envBass: np.ndarray, envHarm: np.ndarray, nSample: int, fps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    deep = np.asarray([_samplePeak(envDeepBass, beatTimes[k], fps) for k in range(nSample)], dtype=np.float64)
    bass = np.asarray([_samplePeak(envBass, beatTimes[k], fps) for k in range(nSample)], dtype=np.float64)
    harm = np.asarray([_samplePeak(envHarm, beatTimes[k], fps) for k in range(nSample)], dtype=np.float64)
    return deep, bass, harm


def _anacrusisPhaseWins(
    deep: np.ndarray, bass: np.ndarray, harm: np.ndarray, stepPeriod: int, nBars: int, bestP: int,
) -> tuple[float, int]:
    score = 0.50 * _zNormalize(deep) + 0.35 * _zNormalize(bass) + 0.15 * _zNormalize(harm)
    barWins = 0
    for b in range(nBars):
        if score[b * stepPeriod + bestP] > score[b * stepPeriod] + 0.15:
            barWins += 1
    firstWins = 0
    for b in range(min(4, nBars)):
        if deep[b * stepPeriod + bestP] > deep[b * stepPeriod] + 0.15:
            firstWins += 1
    return barWins / float(max(1, nBars)), firstWins


def _passesPickupPhaseDominance(
    deep: np.ndarray, bass: np.ndarray, harm: np.ndarray,
    phaseDeep: list[float], stepPeriod: int, nBars: int, bestP: int, medDeep: float,
) -> bool:
    if float(deep[bestP]) < max(0.35, 0.65 * medDeep) or float(bass[bestP]) <= float(bass[0]) + 0.20:
        return False
    if phaseDeep[bestP] < 1.50 * max(0.05, phaseDeep[0]):
        return False
    comb = 0.55 * _zNormalize(bass) + 0.45 * _zNormalize(harm)
    nSample = nBars * stepPeriod
    if float(np.mean(comb[bestP:nSample:stepPeriod])) <= float(np.mean(comb[0:nSample:stepPeriod])) + 0.18:
        return False
    winFrac, first4Wins = _anacrusisPhaseWins(deep, bass, harm, stepPeriod, nBars, bestP)
    return winFrac >= 0.65 and first4Wins >= 3


def _applyPickupPhaseToDownbeats(downbeats: list[int], bestP: int, regEnd: int, stepPeriod: int) -> list[int]:
    preDbs = list(range(bestP, regEnd, stepPeriod))
    postDbs = [db for db in downbeats if db >= regEnd]
    if preDbs and postDbs and (postDbs[0] - preDbs[-1]) < stepPeriod:
        preDbs.pop()
    return sorted(set(preDbs + postDbs))


def detectAnacrusisPickupDownbeats(
    beatTimes: list[float],
    downbeats: list[int],
    phaseResetBeats: list[int],
    envDeepBass: np.ndarray,
    envBass: np.ndarray,
    envHarm: np.ndarray,
    stepPeriod: int,
    fps: int = 100,
) -> list[int]:
    """Correct opening-regime downbeat phase when a bassless anacrusis precedes consistent strong downbeats."""
    if stepPeriod < 2 or not downbeats or downbeats[0] != 0 or len(beatTimes) < 4 * stepPeriod:
        return list(downbeats)
    regEnd = _openingRegimeEnd(len(beatTimes), phaseResetBeats, stepPeriod)
    nBars = min(regEnd, 12 * stepPeriod) // stepPeriod
    if nBars < 4:
        return list(downbeats)
    nSample = nBars * stepPeriod
    deep, bass, harm = _sampleOpeningEnvelopes(beatTimes, envDeepBass, envBass, envHarm, nSample, fps)
    posDeep = deep[deep > 0.05]
    if posDeep.size == 0:
        return list(downbeats)
    medDeep = float(np.median(posDeep))
    if medDeep < 0.15 or float(deep[0]) >= 0.25 * medDeep:
        return list(downbeats)
    phaseDeep = [float(np.mean(deep[p:nSample:stepPeriod])) for p in range(stepPeriod)]
    bestP = int(np.argmax(phaseDeep))
    if bestP == 0 or not _passesPickupPhaseDominance(deep, bass, harm, phaseDeep, stepPeriod, nBars, bestP, medDeep):
        return list(downbeats)
    return _applyPickupPhaseToDownbeats(downbeats, bestP, regEnd, stepPeriod)


def shiftBeatsForPickupWithMedianDt(
    allBeats: list[float],
    downbeats: list[int],
    regimeBoundaryBeats: list[int],
    tsNum: int,
) -> tuple[list[float], list[int], list[int]]:
    """Prepend virtual lead-in beats for an anacrusis using median opening tempo when pre-roll space exists."""
    if tsNum <= 0 or not downbeats or len(allBeats) < 4:
        return allBeats, downbeats, regimeBoundaryBeats
    firstDb = downbeats[0]
    if not (0 < firstDb < tsNum):
        return allBeats, downbeats, regimeBoundaryBeats
    headDiffs = np.diff(allBeats[: min(8, len(allBeats))])
    posDiffs = headDiffs[np.isfinite(headDiffs) & (headDiffs > 0.05)]
    medDt = float(np.median(posDiffs)) if posDiffs.size > 0 else float(allBeats[1] - allBeats[0])
    dtLead = max(0.25, min(1.5, min(float(allBeats[1] - allBeats[0]), medDt)))
    leadNeeded = tsNum - firstDb
    if allBeats[0] <= leadNeeded * dtLead + 0.05:
        return allBeats, list(downbeats), regimeBoundaryBeats
    leadBeats = [max(0.0, allBeats[0] - (leadNeeded - k) * dtLead) for k in range(leadNeeded)]
    shiftedBeats = leadBeats + allBeats
    shiftedDbs = [0] + [db + leadNeeded for db in downbeats if 0 <= db + leadNeeded < len(shiftedBeats)]
    shiftedRbs = [rb + leadNeeded for rb in regimeBoundaryBeats]
    return shiftedBeats, shiftedDbs, shiftedRbs


def _nearestClusterTime(cTimes: np.ndarray, tMid: float, t0: float, t1: float) -> float:
    j = int(np.searchsorted(cTimes, tMid))
    best = tMid
    bestDist = 1e9
    for idx in (j - 1, j):
        if 0 <= idx < len(cTimes):
            c = float(cTimes[idx])
            if t0 + 0.08 < c < t1 - 0.08 and abs(c - tMid) < bestDist:
                best, bestDist = c, abs(c - tMid)
    return best if bestDist <= 0.055 else tMid


def _isHalfTimeBeatLock(allBeats: list[float], cTimes: np.ndarray, bpmMax: float) -> bool:
    dts = np.diff(np.asarray(allBeats, dtype=np.float64))
    posDts = dts[np.isfinite(dts) & (dts > 0.05)]
    if posDts.size < 4:
        return False
    medDt = float(np.median(posDts))
    medBpm = 60.0 / max(1e-4, medDt)
    if medBpm >= 105.0 or (2.0 * medBpm) > float(bpmMax):
        return False
    cIois = np.diff(cTimes)
    posIois = cIois[(cIois >= 0.035) & (cIois <= 0.35)]
    if posIois.size < 16:
        return False
    medIoi = float(np.median(posIois))
    if not (0.065 <= medIoi <= 0.130) or abs(medDt / medIoi - 8.0) > 1.8:
        return False
    denseCount = 0
    midErrs: list[float] = []
    for k in range(len(allBeats) - 1):
        t0, t1 = float(allBeats[k]), float(allBeats[k + 1])
        i0 = int(np.searchsorted(cTimes, t0 - 0.02, side="left"))
        i1 = int(np.searchsorted(cTimes, t1 - 0.02, side="left"))
        if (i1 - i0) >= 6:
            denseCount += 1
            tMid = 0.5 * (t0 + t1)
            j = int(np.searchsorted(cTimes, tMid))
            dLo = abs(float(cTimes[j - 1]) - tMid) if j > 0 else 1e9
            dHi = abs(float(cTimes[j]) - tMid) if j < len(cTimes) else 1e9
            midErrs.append(min(dLo, dHi))
    return (denseCount / float(len(allBeats) - 1)) >= 0.65 and bool(midErrs) and float(np.median(midErrs)) <= 0.045


def disambiguateHalfTimeBeats(
    allBeats: list[float],
    clusters: list[tuple[float, list]],
    regimeBoundaryBeats: list[int],
    bpmMax: float = 252.0,
) -> tuple[list[float], list[int]]:
    """Subdivide half-time beat locks (e.g. 8x16th/beat @ <105 BPM) using onset-cluster IOI physics."""
    if len(allBeats) < 8 or len(clusters) < 32:
        return allBeats, regimeBoundaryBeats
    cTimes = np.asarray(sorted(float(c[0]) for c in clusters), dtype=np.float64)
    if not _isHalfTimeBeatLock(allBeats, cTimes, bpmMax):
        return allBeats, regimeBoundaryBeats
    rbSet = set(regimeBoundaryBeats)
    doubled: list[float] = []
    newRbs: list[int] = []
    for k in range(len(allBeats) - 1):
        if k in rbSet:
            newRbs.append(len(doubled))
        t0, t1 = float(allBeats[k]), float(allBeats[k + 1])
        doubled.append(t0)
        doubled.append(_nearestClusterTime(cTimes, 0.5 * (t0 + t1), t0, t1))
    doubled.append(float(allBeats[-1]))
    return doubled, newRbs
