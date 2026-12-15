from __future__ import annotations

import numpy as np

from engine.Schema import NoteEvent


def _applyCaesuraGuard(
    obs: np.ndarray,
    segClusters: list[tuple[float, list[NoteEvent]]],
    tOrigin: float,
    dpFps: int,
) -> np.ndarray:
    """F12 Silent-Caesura Phantom-Beat Guard: discourage phantom beats in silent dramatic pauses."""
    if not segClusters:
        return obs
    cTArr = np.array([c[0] for c in segClusters], dtype=np.float64)
    dpTimes = tOrigin + np.arange(len(obs), dtype=np.float64) / float(dpFps)
    insPos = np.searchsorted(cTArr, dpTimes)
    dRight = np.where(insPos < len(cTArr), np.abs(cTArr[np.minimum(insPos, len(cTArr) - 1)] - dpTimes), 9.9)
    dLeft = np.where(insPos > 0, np.abs(dpTimes - cTArr[np.maximum(insPos - 1, 0)]), 9.9)
    emptyAir = (np.minimum(dLeft, dRight) > 0.25) & (obs < -0.05)
    return np.where(emptyAir, obs - 0.55, obs)


def _solve4stateBarPhaseDp(
    obs: np.ndarray,
    tau50: np.ndarray,
    segDb100: np.ndarray,
    tightness: float,
    downbeatWeight: float,
) -> list[int]:
    nDp = len(obs)
    db50 = np.maximum(segDb100[: 2 * nDp : 2], segDb100[1 : 2 * nDp : 2]).astype(np.float64)
    dbStd = float(np.std(db50))
    db50 = np.clip((db50 - float(np.mean(db50))) / dbStd, -0.6, 2.6) if dbStd > 1e-6 else np.zeros(nDp, dtype=np.float64)

    pBonus = np.zeros((nDp, 4), dtype=np.float64)
    pBonus[:, 0] = downbeatWeight * db50
    pBonus[:, 2] = 0.14 * downbeatWeight * db50
    pBonus[:, 1] = -0.24 * downbeatWeight * db50
    pBonus[:, 3] = -0.24 * downbeatWeight * db50

    D4 = np.full((nDp, 4), -1e9, dtype=np.float64)
    back4 = np.full((nDp, 4), -1, dtype=np.int32)
    D4[0, 0] = obs[0] + pBonus[0, 0]
    prevPhaseOrder = np.array([3, 0, 1, 2], dtype=np.int32)
    tightFast = float(tightness)
    tightSlowMid = max(6.0, 0.45 * tightFast)
    tightSlowBar = max(4.5, 0.30 * tightFast)

    for t in range(1, nDp):
        tau = float(tau50[t])
        sLo, sHi = max(0, int(round(t - 2.15 * tau))), min(t, int(round(t - 0.68 * tau)) + 1)
        if sHi <= sLo:
            continue
        deltas = (t - np.arange(sLo, sHi, dtype=np.float64)) / tau
        logD2 = np.log(deltas) ** 2
        penMid = np.where(deltas < 1.0, tightFast * logD2, tightSlowMid * logD2)
        penBar = np.where(deltas < 1.0, tightFast * logD2, tightSlowBar * logD2)
        cands = D4[sLo:sHi, :][:, prevPhaseOrder] - np.column_stack([penBar, penMid, penMid, penMid])
        bestRel = np.argmax(cands, axis=0)
        bestVals = cands[bestRel, np.arange(4)]
        valid = bestVals > -1e8
        if np.any(valid):
            D4[t, valid] = obs[t] + pBonus[t, valid] + bestVals[valid]
            back4[t, valid] = sLo + bestRel[valid]

    tailStart = max(0, nDp - max(10, int(round(1.6 * int(round(float(tau50[-1])))))))
    flatBest = int(np.argmax(D4[tailStart:, :]))
    curT, curP = tailStart + (flatBest // 4), flatBest % 4
    frames: list[int] = []
    while curT >= 0:
        frames.append(curT)
        nxtT = int(back4[curT, curP])
        curP = (curP - 1) % 4
        curT = nxtT
    frames.reverse()
    return frames


def _solve1stateEllisDp(obs: np.ndarray, tau50: np.ndarray, tightness: float) -> list[int]:
    nDp = len(obs)
    D = np.full(nDp, -1e9, dtype=np.float64)
    back = np.full(nDp, -1, dtype=np.int32)
    D[0] = obs[0]
    for t in range(1, nDp):
        tau = float(tau50[t])
        sLo, sHi = max(0, int(round(t - 1.75 * tau))), min(t, int(round(t - 0.60 * tau)) + 1)
        if sHi <= sLo:
            if t <= int(round(0.6 * tau)):
                D[t], back[t] = obs[t], -1
            continue
        deltas = (t - np.arange(sLo, sHi, dtype=np.float64)) / tau
        cands = D[sLo:sHi] - tightness * (np.log(deltas) ** 2)
        relBest = int(np.argmax(cands))
        if float(cands[relBest]) > -1e8:
            D[t], back[t] = obs[t] + float(cands[relBest]), sLo + relBest

    tailStart = max(0, nDp - max(10, int(round(1.6 * int(round(float(tau50[-1])))))))
    cur = tailStart + int(np.argmax(D[tailStart:]))
    frames: list[int] = []
    while cur >= 0:
        frames.append(cur)
        cur = int(back[cur])
    frames.reverse()
    return frames


def _isBassSnapNote(n: NoteEvent) -> bool:
    return n.midiPitch <= 52 or (n.instrumentId == "piano_lh" and n.midiPitch <= 72)


def _microSnapBeatsToClusters(
    beatsSec: list[float],
    segClusters: list[tuple[float, list[NoteEvent]]],
) -> list[float]:
    if not segClusters:
        return beatsSec
    cTimes = np.array([c[0] for c in segClusters], dtype=np.float64)
    cWeights = np.array(
        [
            float(np.mean([n.velocity for n in c[1]]))
            * (1.0 + 0.4 * min(4, len(c[1]) - 1))
            * (2.2 if any(_isBassSnapNote(n) for n in c[1]) else 1.0)
            for c in segClusters
        ],
        dtype=np.float64,
    )
    snapped: list[float] = []
    for bt in beatsSec:
        near = np.where(np.abs(cTimes - bt) <= 0.028)[0]
        if len(near) > 0:
            btNew = float(cTimes[near[int(np.argmax(cWeights[near]))]])
            snapped.append(btNew if (not snapped or btNew > snapped[-1] + 0.16) else bt)
        elif not snapped or bt > snapped[-1] + 0.16:
            snapped.append(bt)
    return snapped


def _resolveRegimeAttackBounds(
    segEnv100: np.ndarray,
    segClusters: list[tuple[float, list[NoteEvent]]],
    regimeStartSec: float,
    fps: int,
) -> tuple[float, float] | None:
    if segClusters:
        return segClusters[0][0], segClusters[-1][0]
    nz = np.where(segEnv100 > 0.15)[0]
    if len(nz) == 0:
        return None
    return regimeStartSec + float(nz[0]) / float(fps), regimeStartSec + float(nz[-1]) / float(fps)


def _prepareDpObs(
    subEnv: np.ndarray,
    segClusters: list[tuple[float, list[NoteEvent]]],
    tOrigin: float,
    nDp: int,
    dpFps: int,
    useGentleBase: bool,
) -> np.ndarray:
    obs = np.maximum(subEnv[: 2 * nDp : 2], subEnv[1 : 2 * nDp : 2]).astype(np.float64)
    obsBase = float(np.percentile(obs, 58))
    if obsBase < 1e-4 and np.any(obs > 0):
        obsBase = 0.22 * float(np.percentile(obs[obs > 0], 40))
    obs = _applyCaesuraGuard(obs - (0.90 if useGentleBase else 1.05) * obsBase, segClusters, tOrigin, dpFps)
    obs[0] += 2.5
    return obs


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
) -> list[float]:
    """Time-varying Ellis / 4-State Bar-Phase Viterbi DP beat tracker along local `bpm_curve`."""
    i0, i1 = max(0, int(round(regimeStartSec * fps))), min(len(env), int(round(regimeEndSec * fps)))
    segEnv100 = env[i0:i1]
    if len(segEnv100) < 20:
        return []

    segClusters = [c for c in clusters if regimeStartSec - 0.02 <= c[0] < regimeEndSec - 0.02]
    bounds = _resolveRegimeAttackBounds(segEnv100, segClusters, regimeStartSec, fps)
    if bounds is None:
        return []
    firstAttackSec, lastAttackSec = bounds

    dpFps = 50
    startRel100 = max(0, int(round((firstAttackSec - regimeStartSec) * fps)))
    endRel100 = min(len(segEnv100), int(round((lastAttackSec - regimeStartSec) * fps)) + 50)
    subEnv, subBpm = segEnv100[startRel100:endRel100], bpmCurve[startRel100:endRel100]
    nDp = len(subEnv) // 2
    if nDp < 10:
        return [firstAttackSec]

    tOrigin = regimeStartSec + startRel100 / float(fps)
    obs = _prepareDpObs(subEnv, segClusters, tOrigin, nDp, dpFps, enablePhaseLock and downbeatEnv is not None)
    bpm50 = 0.5 * (subBpm[: 2 * nDp : 2] + subBpm[1 : 2 * nDp : 2])
    tau50 = np.clip(dpFps * 60.0 / np.maximum(30.0, bpm50), 12.0, 110.0)
    use4state = enablePhaseLock and (downbeatEnv is not None) and (len(downbeatEnv) >= i1)
    beatFrames50 = (
        _solve4stateBarPhaseDp(obs, tau50, downbeatEnv[i0:i1][startRel100:endRel100], tightness, downbeatWeight)
        if (use4state and downbeatEnv is not None)
        else _solve1stateEllisDp(obs, tau50, tightness)
    )
    beatsSec = _microSnapBeatsToClusters([tOrigin + (f / float(dpFps)) for f in beatFrames50], segClusters)
    cleanBeats: list[float] = []
    for bt in beatsSec:
        if not cleanBeats or bt > cleanBeats[-1] + 0.15:
            cleanBeats.append(bt)
    return cleanBeats
