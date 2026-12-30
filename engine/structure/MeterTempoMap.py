from __future__ import annotations

import math

import librosa
import numpy as np
from scipy.ndimage import median_filter

from engine.SymbolicCatalog import classifyTempoHeading
from engine.Schema import NoteEvent, TempoChangeEvent, TempoCurveEvent
from engine.structure.MeterTempo import _prepareMonoFloatAudio, _unbiasedAutocorr

_BPM_MIN: float = 36.0
_BPM_MAX: float = 252.0


def _validatePositiveInt(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) <= 0:
        raise ValueError(f"{name} must be a positive int, got {val!r}")
    return int(val)


def _extractActiveBeatChroma(
    beatTimes: list[float], mono: np.ndarray, chroma: np.ndarray, srInt: int, hopLen: int, rmsFloor: float,
) -> tuple[np.ndarray, np.ndarray]:
    nBeats, nFrames, nSamples = len(beatTimes), chroma.shape[1], len(mono)
    safeTimes = [float(t) if math.isfinite(float(t)) else 0.0 for t in beatTimes]
    beatCFrames = np.clip(librosa.time_to_frames(safeTimes, sr=srInt, hop_length=hopLen), 0, max(0, nFrames - 1))
    bChroma, isActive = np.zeros((12, nBeats), dtype=np.float64), np.zeros(nBeats, dtype=bool)
    tailFrames = max(4, int(round(0.20 * srInt / float(hopLen))))
    for k in range(nBeats):
        if not math.isfinite(float(beatTimes[k])):
            continue
        f0 = int(beatCFrames[k])
        f1 = max(f0 + 1, min(nFrames, int(beatCFrames[k + 1]) if k + 1 < nBeats else min(nFrames, f0 + tailFrames)))
        s0 = max(0, min(nSamples, int(round(safeTimes[k] * srInt))))
        nextSec = safeTimes[k + 1] if (k + 1 < nBeats and math.isfinite(float(beatTimes[k + 1]))) else (safeTimes[k] + 0.25)
        s1 = min(nSamples, max(s0 + 1, int(round(nextSec * srInt))))
        if s0 >= nSamples or s1 <= s0:
            continue
        beatRms = float(np.sqrt(np.mean(mono[s0:s1] * mono[s0:s1])))
        vec = np.mean(chroma[:, f0:f1], axis=1)
        norm = float(np.linalg.norm(vec))
        if beatRms > rmsFloor and norm > 1e-6:
            bChroma[:, k], isActive[k] = vec / norm, True
    return bChroma, isActive


def _beatSyncHarmonicChange(beatTimes: list[float], audio: np.ndarray, sampleRate: int) -> np.ndarray:
    srInt = _validatePositiveInt(sampleRate, "sampleRate")
    nBeats = len(beatTimes)
    beatHarm = np.zeros(nBeats, dtype=np.float64)
    if nBeats == 0:
        return beatHarm
    mono = _prepareMonoFloatAudio(audio)
    if len(mono) < 4096 or float(np.max(np.abs(mono))) <= 1e-6:
        return beatHarm
    hopLen = max(64, int(round(srInt * (512.0 / 44100.0) / 64.0)) * 64)
    chroma = librosa.feature.chroma_cqt(y=mono, sr=srInt, hop_length=hopLen)
    if chroma.shape[1] == 0:
        return beatHarm
    globalRms = float(np.sqrt(np.mean(mono * mono)))
    rmsFloor = max(1e-5, 0.015 * globalRms)
    bChroma, isActive = _extractActiveBeatChroma(beatTimes, mono, chroma, srInt, hopLen, rmsFloor)
    for k in range(1, nBeats):
        if isActive[k - 1] and isActive[k]:
            beatHarm[k] = max(0.0, 1.0 - float(np.dot(bChroma[:, k - 1], bChroma[:, k])))
        else:
            beatHarm[k] = 0.0
    beatHarm[0] = float(np.percentile(beatHarm[1:], 85)) if (nBeats > 2 and isActive[0]) else 0.0
    std = float(np.std(beatHarm))
    return (beatHarm - float(np.mean(beatHarm))) / std if std > 1e-6 else np.zeros(nBeats, dtype=np.float64)


def _bestPhaseForMeter(combined: np.ndarray, m: int, regimeBoundaryBeats: list[int]) -> tuple[float, int]:
    """Select strongest downbeat phase for meter `m` across regimes with a meter-neutral p==0 tie-breaker."""
    nBeats = len(combined)
    validRbs = sorted({int(rb) for rb in regimeBoundaryBeats if m <= int(rb) < nBeats - m + 1})
    segments = list(zip([0] + validRbs, validRbs + [nBeats]))
    totalWeight = 0.0
    weightedScore = 0.0
    firstPhase = 0
    for segIdx, (a, b) in enumerate(segments):
        seg = combined[a:b]
        bestS, bestP = -1e9, 0
        for p in range(m):
            idxs = np.arange(p, len(seg), m)
            if len(idxs) == 0:
                continue
            s = float(np.mean(seg[idxs])) + (0.08 if p == 0 else 0.0)
            if s > bestS:
                bestS, bestP = s, p
        if segIdx == 0:
            firstPhase = bestP
        segLen = float(b - a)
        weightedScore += bestS * segLen
        totalWeight += segLen
    return (weightedScore / totalWeight if totalWeight > 0.0 else -1e9), firstPhase


def _buildPerRegimeDownbeats(
    combined: np.ndarray, bestMeter: int, bestPhase: int, regimeBoundaryBeats: list[int],
) -> list[int]:
    nBeats = len(combined)
    validRbs = sorted({int(rb) for rb in regimeBoundaryBeats if 0 < int(rb) < nBeats})
    if not validRbs:
        return list(range(bestPhase, nBeats, bestMeter))
    out: list[int] = []
    for a, b in zip([0] + validRbs, validRbs + [nBeats]):
        if a == 0:
            pLoc = 0 if (validRbs[0] % bestMeter == 0) else bestPhase
        else:
            _, pLoc = _bestPhaseForMeter(combined[a:b], bestMeter, [])
        out.extend(range(a + pLoc, b, bestMeter))
    return sorted(set(out))


def _metronomeBeatUnitQuarters(timeSigNum: int, timeSigDen: int) -> float:
    if timeSigDen == 8 and timeSigNum >= 6 and timeSigNum % 3 == 0:
        return 1.5
    if timeSigDen == 2:
        return 2.0
    if timeSigDen == 8:
        return 0.5
    return 1.0


def _sampleEnvWindowMax(sig: np.ndarray, centerSec: float, fpsInt: int, rad: int = 2) -> float:
    idx = int(round(centerSec * fpsInt))
    lo, hi = max(0, idx - rad), min(len(sig), idx + rad + 1)
    return float(np.max(sig[lo:hi])) if hi > lo else 0.0


def _subBeatTripleRatio(beatTimes: list[float], bassClean: np.ndarray, fpsInt: int) -> float:
    dupleSum = 0.0
    tripleSum = 0.0
    for k in range(len(beatTimes) - 1):
        t0, t1 = float(beatTimes[k]), float(beatTimes[k + 1])
        if not (math.isfinite(t0) and math.isfinite(t1)):
            continue
        dt = t1 - t0
        if not (0.15 <= dt <= 2.20):
            continue
        dupleSum += _sampleEnvWindowMax(bassClean, t0 + 0.50 * dt, fpsInt)
        tA = _sampleEnvWindowMax(bassClean, t0 + dt / 3.0, fpsInt)
        tB = _sampleEnvWindowMax(bassClean, t0 + 2.0 * dt / 3.0, fpsInt)
        tripleSum += 0.5 * (tA + tB)
    denom = dupleSum + tripleSum
    return (tripleSum / denom) if denom > 1e-6 else 0.5


def _meterPeriodBic(combined: np.ndarray, m: int, regimeBoundaryBeats: list[int]) -> float:
    """Shared-profile phase-aligned Rissanen MDL / Schwarz BIC."""
    nBeats = len(combined)
    validRbs = sorted({int(rb) for rb in regimeBoundaryBeats if m <= int(rb) < nBeats - m + 1})
    segs = [combined[a:b] for a, b in zip([0] + validRbs, validRbs + [nBeats]) if (b - a) > 0]
    buckets: list[list[np.ndarray]] = [[] for _ in range(m)]
    for seg in segs:
        segC = seg - float(np.mean(seg))
        bestP = max(range(m), key=lambda p: float(np.mean(segC[p::m])) if len(segC[p::m]) > 0 else -1e9)
        for offset in range(m):
            vals = segC[((bestP + offset) % m)::m]
            if len(vals) > 0:
                buckets[offset].append(vals)
    rss = sum(float(np.dot(d, d)) for parts in buckets if parts for p in (np.concatenate(parts),) for d in (p - float(np.mean(p)),))
    phasePen = float(max(0, len(segs) - 1)) * math.log(float(max(2, m)))
    return float(nBeats) * math.log(max(rss / float(max(1, nBeats)), 1e-4)) + float(m) * math.log(float(max(2, nBeats))) + phasePen


def _mapPeriodToMeter(bestM: int, tripleRatio: float) -> tuple[int, int, int]:
    if bestM == 2:
        return (6, 8, 2) if tripleRatio > 0.58 else (2, 4, 2)
    if bestM in (6, 7):
        return bestM, 8, bestM
    return bestM, 4, bestM


def _isMeter2Eligible(corrs: dict[int, float], phaseScores: dict[int, float]) -> bool:
    c2, c4 = corrs.get(2, 0.0), corrs.get(4, 0.0)
    if c2 > max(0.18, c4 + 0.06):
        return True
    return c2 > 0.18 and phaseScores.get(2, -1e9) >= phaseScores.get(4, -1e9) - 0.05


def _selectMeterWithBic(
    combined: np.ndarray, corrs: dict[int, float], phaseScores: dict[int, float],
    tripleRatio: float, regimeBoundaryBeats: list[int],
) -> tuple[int, int, int]:
    nBeats = len(combined)
    if max(corrs.values(), default=0.0) < 0.12:
        return 4, 4, 4
    eligible = [4]
    if corrs.get(3, 0.0) > 0.15:
        eligible.append(3)
    if _isMeter2Eligible(corrs, phaseScores):
        eligible.append(2)
    if nBeats >= 12 and corrs.get(6, 0.0) > 0.18 and corrs.get(6, 0.0) >= corrs.get(3, 0.0) - 0.05:
        eligible.append(6)
    maxStd = max(corrs.get(4, 0.0), corrs.get(3, 0.0))
    for oddM in (5, 7):
        if nBeats >= 2 * oddM and corrs.get(oddM, 0.0) > max(0.18, maxStd + 0.08):
            eligible.append(oddM)
    bics = {m: _meterPeriodBic(combined, m, regimeBoundaryBeats) for m in eligible}
    bestM = min(eligible, key=lambda m: (bics[m], 0 if m == 4 else m))
    return _mapPeriodToMeter(bestM, tripleRatio)


def _alignMeterAndDownbeats(
    beatTimes: list[float], envBass: np.ndarray, audio: np.ndarray,
    sampleRate: int, regimeBoundaryBeats: list[int], fps: int = 100,
) -> tuple[int, int, list[int]]:
    """Estimate meter ({2/4, 3/4, 4/4, 6/8, 5/4, 7/8}) and per-regime downbeats via autocorr + sub-beat grouping + BIC."""
    srInt, fpsInt, nBeats = _validatePositiveInt(sampleRate, "sampleRate"), _validatePositiveInt(fps, "fps"), len(beatTimes)
    if nBeats < 8:
        return 4, 4, list(range(0, nBeats, 4))
    bassClean = np.nan_to_num(np.asarray(envBass, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    beatBass = np.zeros(nBeats, dtype=np.float64)
    for k, bt in enumerate(beatTimes):
        if math.isfinite(float(bt)):
            beatBass[k] = _sampleEnvWindowMax(bassClean, float(bt), fpsInt, rad=3)
    if float(np.std(beatBass)) > 1e-6:
        beatBass = (beatBass - float(np.mean(beatBass))) / float(np.std(beatBass))
    combined = 0.55 * beatBass + 0.45 * _beatSyncHarmonicChange(beatTimes, audio, srInt)
    if float(np.std(combined)) <= 1e-6:
        return 4, 4, list(range(0, nBeats, 4))
    acNum = combined - float(np.mean(combined))
    corrs = {m: _unbiasedAutocorr(acNum, m) for m in (2, 3, 4, 5, 6, 7) if nBeats > m}
    phaseInfo = {m: _bestPhaseForMeter(combined, m, regimeBoundaryBeats) for m in (2, 3, 4, 5, 6, 7)}
    tsNum, tsDen, stepPeriod = _selectMeterWithBic(
        combined, corrs, {m: info[0] for m, info in phaseInfo.items()},
        _subBeatTripleRatio(beatTimes, bassClean, fpsInt), regimeBoundaryBeats,
    )
    return tsNum, tsDen, _buildPerRegimeDownbeats(combined, stepPeriod, phaseInfo[stepPeriod][1], regimeBoundaryBeats)


def _resolveDownbeatStepPeriod(timeSigNum: int, downbeats: list[int] | None) -> int:
    diffs = [int(b) - int(a) for a, b in zip(downbeats or (), (downbeats or ())[1:]) if int(b) > int(a)]
    return max(1, int(round(float(np.median(diffs))))) if diffs else max(1, int(timeSigNum))


def _measureBeatUnitScale(timeSigNum: int, timeSigDen: int, downbeats: list[int] | None) -> float:
    return (float(timeSigNum) * (4.0 / float(timeSigDen))) / float(_resolveDownbeatStepPeriod(timeSigNum, downbeats))


def _resolveMeasureBeatStarts(nBeats: int, timeSigNum: int, downbeats: list[int] | None) -> list[int]:
    if downbeats:
        valid = sorted({int(d) for d in downbeats if 0 <= int(d) < nBeats})
        if valid:
            return [0] + valid if valid[0] > 0 else valid
    return list(range(0, nBeats, timeSigNum))


def _mapRegimeBarBounds(regimeBoundaryBeats: list[int], barBeatStarts: list[int], nMeasures: int) -> list[int]:
    if nMeasures < 2:
        return []
    startsArr = np.asarray(barBeatStarts, dtype=np.int64)
    bounds: set[int] = set()
    for rb in regimeBoundaryBeats:
        if rb <= 0:
            continue
        pos = int(np.searchsorted(startsArr, int(rb)))
        if pos >= nMeasures:
            mIdx = nMeasures - 1
        elif pos > 0 and abs(int(startsArr[pos - 1]) - int(rb)) <= abs(int(startsArr[pos]) - int(rb)):
            mIdx = pos - 1
        else:
            mIdx = pos
        bounds.add(max(1, min(nMeasures - 1, mIdx)))
    return sorted(bounds)


def _smoothRegimeBarBpms(barBpms: list[float], regimeBarBounds: list[int]) -> np.ndarray:
    nMeasures = len(barBpms)
    smoothBpms = np.array(barBpms, dtype=np.float64)
    for a, b in zip([0] + regimeBarBounds, regimeBarBounds + [nMeasures]):
        if b - a >= 3:
            smoothBpms[a:b] = median_filter(smoothBpms[a:b], size=min(3, b - a), mode="nearest")
        if a == 0 and b >= 8:
            refMed = float(np.median(smoothBpms[2:6]))
            refDen = max(20.0, refMed)
            bar1Stable = abs(float(smoothBpms[1]) - refMed) / refDen < 0.12
            if float(np.std(smoothBpms[2:6])) / refDen < 0.08 and bar1Stable:
                if abs(float(smoothBpms[0]) - refMed) / refDen >= 0.16:
                    smoothBpms[0] = refMed
    return smoothBpms


def _computeRawBarBpms(
    bts: np.ndarray, barBeatStarts: list[int], unitScale: float, fallbackBpm: float,
) -> tuple[list[float], list[float]]:
    nBeats, nMeasures = len(bts), len(barBeatStarts)
    barBpms, barStarts = [], []
    for mIdx, b0 in enumerate(barBeatStarts):
        b1 = barBeatStarts[mIdx + 1] if (mIdx + 1 < nMeasures) else (nBeats - 1)
        t0Raw, t1Raw = float(bts[min(b0, nBeats - 1)]), float(bts[min(b1, nBeats - 1)])
        barStarts.append(t0Raw if math.isfinite(t0Raw) else (barStarts[-1] if barStarts else 0.0))
        dt = (t1Raw - t0Raw) if (b1 > b0 and math.isfinite(t0Raw) and math.isfinite(t1Raw)) else 0.0
        if b1 > b0 and math.isfinite(dt) and dt > 1e-4:
            barBpms.append(float(np.clip(60.0 * (b1 - b0) * unitScale / dt, _BPM_MIN, _BPM_MAX)))
        else:
            barBpms.append(barBpms[-1] if barBpms else fallbackBpm)
    return barBpms, barStarts


def _computeSmoothBarBpms(
    bts: np.ndarray, timeSigNum: int, globalBpm: float, regimeBoundaryBeats: list[int],
    downbeats: list[int] | None = None, timeSigDen: int = 4,
) -> tuple[np.ndarray, list[float], list[int]]:
    tsNum, tsDen, nBeats = _validatePositiveInt(timeSigNum, "timeSigNum"), _validatePositiveInt(timeSigDen, "timeSigDen"), len(bts)
    if nBeats == 0:
        return np.array([float(np.clip(globalBpm, _BPM_MIN, _BPM_MAX))], dtype=np.float64), [0.0], []
    unitScale = _measureBeatUnitScale(tsNum, tsDen, downbeats)
    barBeatStarts = _resolveMeasureBeatStarts(nBeats, tsNum, downbeats)
    fallbackBpm = float(np.clip(globalBpm, _BPM_MIN, _BPM_MAX))
    barBpms, barStarts = _computeRawBarBpms(bts, barBeatStarts, unitScale, fallbackBpm)
    regimeBarBounds = _mapRegimeBarBounds(regimeBoundaryBeats, barBeatStarts, len(barBeatStarts))
    return _smoothRegimeBarBpms(barBpms, regimeBarBounds), barStarts, regimeBarBounds


def _tempoJumpLabel(isJump: bool, curBpm: float, activeBpm: float, unitQuarters: float = 1.0) -> str:
    if not isJump:
        return ""
    if curBpm >= activeBpm * 1.45 or curBpm <= activeBpm * 0.70:
        return classifyTempoHeading(curBpm / max(0.25, float(unitQuarters)))
    return ""


def _isSustainedInteriorTempoShift(
    smoothBpms: np.ndarray, mIdx: int, activeBpm: float, regimeBarSet: set[int], minBars: int = 4,
) -> bool:
    nMeasures = len(smoothBpms)
    if mIdx + minBars > nMeasures:
        return False
    denom = max(20.0, activeBpm)
    sign = 1.0 if float(smoothBpms[mIdx]) > activeBpm else -1.0
    for j in range(mIdx, mIdx + minBars):
        if j > mIdx and j in regimeBarSet:
            return False
        dj = float(smoothBpms[j]) - activeBpm
        if sign * dj <= 0.0 or abs(dj) / denom < 0.14:
            return False
    return True


def _filterConflictingChangesInCurves(
    changes: list[TempoChangeEvent],
    curves: list[TempoCurveEvent] | None,
) -> list[TempoChangeEvent]:
    if not curves:
        return changes
    kept: list[TempoChangeEvent] = []
    for idx, tc in enumerate(changes):
        inCurve = tc.measureNumber > 1 and any((c.startSec - 1e-3) <= tc.timeSec < (c.endSec - 1e-3) for c in curves)
        prevBpm = float(changes[idx - 1].tempoBpm) if idx > 0 else float(tc.tempoBpm)
        relStep = abs(float(tc.tempoBpm) - prevBpm) / max(20.0, prevBpm, float(tc.tempoBpm))
        if (not inCurve) or relStep >= 0.20:
            kept.append(tc)
    return kept


def _emitTempoChangeEvents(
    smoothBpms: np.ndarray, barStarts: list[float], regimeBarBounds: list[int],
    curves: list[TempoCurveEvent] | None = None, timeSigNum: int = 4, timeSigDen: int = 4,
) -> list[TempoChangeEvent]:
    nMeasures, initBpm = len(smoothBpms), round(float(smoothBpms[0]), 1)
    unitQuarters = _metronomeBeatUnitQuarters(timeSigNum, timeSigDen)
    initLabel = classifyTempoHeading(initBpm / unitQuarters)
    changes = [TempoChangeEvent(measureNumber=1, timeSec=round(barStarts[0], 4), tempoBpm=initBpm, label=initLabel)]
    activeBpm, lastEmitBar, regimeBarSet = initBpm, 0, set(regimeBarBounds)
    for mIdx in range(1, nMeasures):
        curBpm = round(float(smoothBpms[mIdx]), 1)
        relDiff = abs(curBpm - activeBpm) / max(20.0, activeBpm)
        isJump = (mIdx in regimeBarSet) and (relDiff >= 0.08)
        isInteriorShift = (
            (not isJump) and relDiff >= 0.18 and (mIdx - lastEmitBar) >= 4
            and _isSustainedInteriorTempoShift(smoothBpms, mIdx, activeBpm, regimeBarSet, minBars=4)
        )
        if isJump or isInteriorShift:
            lbl = _tempoJumpLabel(isJump, curBpm, activeBpm, unitQuarters=unitQuarters)
            changes.append(TempoChangeEvent(measureNumber=mIdx + 1, timeSec=round(barStarts[mIdx], 4), tempoBpm=curBpm, label=lbl))
            activeBpm, lastEmitBar = curBpm, mIdx
    return _filterConflictingChangesInCurves(changes, curves)


def _tempoChangeDirectionByBar(changes: list[TempoChangeEvent] | None) -> dict[int, int]:
    """Map 0-based measure index -> +1 (faster BPM) / -1 (slower BPM) for metronome changes."""
    if not changes or len(changes) < 2:
        return {}
    ordered = sorted(changes, key=lambda t: t.measureNumber)
    out: dict[int, int] = {}
    for k in range(1, len(ordered)):
        prevBpm = float(ordered[k - 1].tempoBpm)
        curBpm = float(ordered[k].tempoBpm)
        if curBpm < prevBpm - 1.0:
            out[max(0, ordered[k].measureNumber - 1)] = -1
        elif curBpm > prevBpm + 1.0:
            out[max(0, ordered[k].measureNumber - 1)] = 1
    return out


def _isLinearMonotonicCurve(vals: np.ndarray, direction: int) -> bool:
    """Require OLS R^2 >= 0.72 and sustained directional progression (rejects flat jumps & oscillations)."""
    if len(vals) < 3:
        return False
    t = np.arange(len(vals), dtype=np.float64)
    tC = t - float(np.mean(t))
    yC = vals - float(np.mean(vals))
    ssTot = float(np.dot(yC, yC))
    if ssTot <= 1e-12:
        return False
    slope = float(np.dot(tC, yC)) / float(np.dot(tC, tC))
    if direction * slope <= 0.0:
        return False
    resid = yC - slope * tC
    r2 = 1.0 - float(np.dot(resid, resid)) / ssTot
    diffs = np.diff(vals)
    progSteps = int(np.sum(direction * diffs > 0.01 * vals[:-1]))
    maxRev = float(np.min(direction * diffs / np.maximum(20.0, vals[:-1])))
    return (r2 >= 0.72) and (progSteps >= max(2, int(math.ceil(0.55 * len(diffs))))) and (maxRev >= -0.05)


def _extendTempoCurveEnd(smoothBpms: np.ndarray, m: int, direction: int, regimeBarSet: set[int]) -> int:
    endM = m + 4
    nMeasures = len(smoothBpms)
    flatRun = 0
    while endM < nMeasures and endM not in regimeBarSet:
        delta = direction * (smoothBpms[endM] - smoothBpms[endM - 1])
        if delta < -0.05 * smoothBpms[endM - 1]:
            break
        if delta <= 0.005 * smoothBpms[endM - 1]:
            flatRun += 1
            if flatRun >= 2:
                break
        else:
            flatRun = 0
        endM += 1
    while endM > m + 3 and direction * (smoothBpms[endM - 1] - smoothBpms[endM - 2]) <= 0.005 * smoothBpms[endM - 2]:
        endM -= 1
    return endM


def _buildCurveEvent(
    smoothBpms: np.ndarray, barStarts: list[float], startM: int, endM: int,
    direction: int, quartersPerBar: float, rawBarBpms: np.ndarray | None = None,
) -> TempoCurveEvent | None:
    if startM + 3 > endM or not _isLinearMonotonicCurve(smoothBpms[startM:endM], direction):
        return None
    if rawBarBpms is not None and startM + 1 < len(rawBarBpms):
        r0, r1 = float(rawBarBpms[startM]), float(rawBarBpms[startM + 1])
        if direction * (r1 - r0) < -0.15 * max(20.0, r0):
            return None
    sBpm, eBpm = round(float(smoothBpms[startM]), 1), round(float(smoothBpms[endM - 1]), 1)
    if direction * (eBpm - sBpm) <= 0.0 or direction * (eBpm - sBpm) / max(20.0, sBpm) < 0.10:
        return None
    nMeasures, t0 = len(smoothBpms), barStarts[startM]
    t1 = barStarts[endM] if endM < nMeasures else (barStarts[nMeasures - 1] + (60.0 * quartersPerBar / max(30.0, eBpm)))
    return TempoCurveEvent(
        label="accel." if direction > 0 else "rit.",
        startSec=round(t0, 4), endSec=round(max(t0 + 0.5, t1), 4), startBpm=sBpm, endBpm=eBpm,
    )


def _skipRawOppositeCurveStart(rawBarBpms: np.ndarray | None, startM: int, endM: int, direction: int) -> int:
    """Never open an `accel.`/`rit.` on a bar whose raw unsmoothed tempo moves strongly opposite."""
    if rawBarBpms is None or startM <= 0 or startM + 3 >= endM or startM >= len(rawBarBpms):
        return startM
    prevRaw, curRaw = float(rawBarBpms[startM - 1]), float(rawBarBpms[startM])
    return startM + 1 if direction * (curRaw - prevRaw) < -0.07 * max(20.0, prevRaw) else startM


def _detectTempoCurves(
    smoothBpms: np.ndarray, barStarts: list[float], timeSigNum: int,
    regimeBarSet: set[int], tempoChanges: list[TempoChangeEvent] | None = None, timeSigDen: int = 4,
    rawBarBpms: np.ndarray | None = None,
) -> list[TempoCurveEvent]:
    nMeasures, curves = len(smoothBpms), []
    changeDir = _tempoChangeDirectionByBar(tempoChanges)
    hasBar1Opening = any(tc.measureNumber == 1 for tc in (tempoChanges or ()))
    quartersPerBar = float(timeSigNum) * (4.0 / float(max(1, int(timeSigDen))))
    m = 0
    while m + 4 <= nMeasures:
        if any(rb in range(m + 1, m + 4) for rb in regimeBarSet):
            m += 1
            continue
        rel = (smoothBpms[m + 3] - smoothBpms[m]) / max(20.0, smoothBpms[m])
        if abs(rel) < 0.14:
            m += 1
            continue
        direction = 1 if rel > 0 else -1
        endM = _extendTempoCurveEnd(smoothBpms, m, direction, regimeBarSet)
        startM = m + int(direction * changeDir.get(m, 0) < 0 or (m == 0 and direction < 0 and hasBar1Opening))
        startM = _skipRawOppositeCurveStart(rawBarBpms, startM, endM, direction)
        evt = _buildCurveEvent(smoothBpms, barStarts, startM, endM, direction, quartersPerBar, rawBarBpms=rawBarBpms)
        if evt is not None:
            curves.append(evt)
            m = endM
            continue
        m += 1
    return curves


def _buildPiecewiseTempoMap(
    beatTimes: list[float], timeSigNum: int, regimeBoundaryBeats: list[int],
    downbeats: list[int] | None = None, timeSigDen: int = 4,
) -> tuple[float, list[TempoChangeEvent], list[TempoCurveEvent]]:
    """Build clean human-readable MusicXML measure-level `TempoChangeEvent`s and `TempoCurveEvent`s."""
    tsNum = _validatePositiveInt(timeSigNum, "timeSigNum")
    tsDen = _validatePositiveInt(timeSigDen, "timeSigDen")
    if len(beatTimes) < 2:
        return 100.0, [TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=100.0)], []
    bts = np.asarray(beatTimes, dtype=np.float64)
    dts = np.diff(bts)
    unitScale = _measureBeatUnitScale(tsNum, tsDen, downbeats)
    validDts = dts[np.isfinite(dts) & (dts >= 0.10) & (dts <= 2.50)]
    globalBpm = float(np.clip(60.0 * unitScale / float(np.median(validDts)), _BPM_MIN, _BPM_MAX)) if len(validDts) else 100.0
    barBeatStarts = _resolveMeasureBeatStarts(len(bts), tsNum, downbeats)
    rawBpmsList, _ = _computeRawBarBpms(bts, barBeatStarts, unitScale, globalBpm)
    smoothBpms, barStarts, regimeBarBounds = _computeSmoothBarBpms(
        bts, tsNum, globalBpm, regimeBoundaryBeats, downbeats=downbeats, timeSigDen=tsDen
    )
    changes = _emitTempoChangeEvents(
        smoothBpms, barStarts, regimeBarBounds, timeSigNum=tsNum, timeSigDen=tsDen
    )
    curves = _detectTempoCurves(
        smoothBpms, barStarts, tsNum, set(regimeBarBounds),
        tempoChanges=changes, timeSigDen=tsDen, rawBarBpms=np.asarray(rawBpmsList, dtype=np.float64),
    )
    return round(globalBpm, 2), _filterConflictingChangesInCurves(changes, curves), curves


from engine.structure.ClosingCadenceAligner import (  # noqa: E402, F401  (re-exported)
    _alignFinalCadenceAllargando,
    _clusterPrecedingRun,
    _detectClosingCadenceRun,
    _extractClosingCadenceCluster,
    _isRapidRunToCadence,
    _rescalePenultimateBar,
)
