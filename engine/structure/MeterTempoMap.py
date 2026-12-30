"""Downbeat meter alignment, piecewise bar tempo maps, and monotonic tempo-curve detection."""
from __future__ import annotations

import math

import librosa
import numpy as np
from scipy.ndimage import median_filter

from engine.ingress.FFmpegLoader import toMonoFiniteFloat32
from engine.Schema import TempoChangeEvent, TempoCurveEvent

_BPM_MIN: float = 36.0
_BPM_MAX: float = 252.0


def _unbiasedAutocorr(x: np.ndarray, lag: int) -> float:
    """Overlap-normalized Pearson autocorrelation at `lag`, free of (N-3)/(N-4) term-count bias."""
    if lag <= 0 or lag >= len(x):
        return 0.0
    a = x[:-lag]
    b = x[lag:]
    denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    return float(np.dot(a, b)) / denom if denom > 1e-12 else 0.0


def classifyTempoHeading(bpm: float) -> str:
    b = float(bpm)
    if not math.isfinite(b) or b <= 0.0:
        return "Moderato"
    for hi, name in (
        (40.0, "Larghissimo"),
        (46.0, "Grave"),
        (52.0, "Largo"),
        (62.0, "Lento"),
        (72.0, "Adagio"),
        (86.0, "Andante"),
        (102.0, "Moderato"),
        (114.0, "Allegretto"),
        (144.0, "Allegro"),
        (166.0, "Vivace"),
        (192.0, "Presto"),
    ):
        if b < hi:
            return name
    return "Prestissimo"


def _validatePositiveInt(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) <= 0:
        raise ValueError(f"{name} must be a positive int, got {val!r}")
    return int(val)


def _extractActiveBeatChroma(
    beatTimes: list[float],
    mono: np.ndarray,
    chroma: np.ndarray,
    srInt: int,
    hopLen: int,
    rmsFloor: float,
) -> tuple[np.ndarray, np.ndarray]:
    nBeats = len(beatTimes)
    nFrames = chroma.shape[1]
    nSamples = len(mono)
    safeTimes = [float(t) if math.isfinite(float(t)) else 0.0 for t in beatTimes]
    beatCFrames = np.clip(librosa.time_to_frames(safeTimes, sr=srInt, hop_length=hopLen), 0, max(0, nFrames - 1))
    bChroma = np.zeros((12, nBeats), dtype=np.float64)
    isActive = np.zeros(nBeats, dtype=bool)
    tailFrames = max(4, int(round(0.20 * srInt / float(hopLen))))
    for k in range(nBeats):
        if not math.isfinite(float(beatTimes[k])):
            continue
        f0 = int(beatCFrames[k])
        if k + 1 < nBeats:
            f1Raw = int(beatCFrames[k + 1])
        else:
            f1Raw = min(nFrames, f0 + tailFrames)
        f1 = max(f0 + 1, min(nFrames, f1Raw))
        s0 = max(0, min(nSamples, int(round(safeTimes[k] * srInt))))
        if k + 1 < nBeats and math.isfinite(float(beatTimes[k + 1])):
            nextSec = safeTimes[k + 1]
        else:
            nextSec = safeTimes[k] + 0.25
        s1 = min(nSamples, max(s0 + 1, int(round(nextSec * srInt))))
        if s0 >= nSamples or s1 <= s0:
            continue
        beatRms = float(np.sqrt(np.mean(mono[s0:s1] * mono[s0:s1])))
        vec = np.mean(chroma[:, f0:f1], axis=1)
        norm = float(np.linalg.norm(vec))
        if beatRms > rmsFloor and norm > 1e-6:
            bChroma[:, k] = vec / norm
            isActive[k] = True
    return bChroma, isActive


def _beatSyncHarmonicChange(beatTimes: list[float], audio: np.ndarray, sampleRate: int) -> np.ndarray:
    srInt = _validatePositiveInt(sampleRate, "sampleRate")
    nBeats = len(beatTimes)
    beatHarm = np.zeros(nBeats, dtype=np.float64)
    if nBeats == 0:
        return beatHarm
    mono = toMonoFiniteFloat32(audio)
    if len(mono) < 4096 or float(np.max(np.abs(mono))) <= 1e-6:
        return beatHarm
    hopLen = max(64, int(round(srInt * (512.0 / 44100.0) / 64.0)) * 64)
    chroma = librosa.feature.chroma_cqt(y=mono, sr=srInt, hop_length=hopLen)
    if chroma.shape[1] == 0:
        return beatHarm
    rmsFloor = max(1e-5, 0.015 * float(np.sqrt(np.mean(mono * mono))))
    bChroma, isActive = _extractActiveBeatChroma(beatTimes, mono, chroma, srInt, hopLen, rmsFloor)
    for k in range(1, nBeats):
        if isActive[k - 1] and isActive[k]:
            beatHarm[k] = max(0.0, 1.0 - float(np.dot(bChroma[:, k - 1], bChroma[:, k])))
        else:
            beatHarm[k] = 0.0
    beatHarm[0] = float(np.percentile(beatHarm[1:], 85)) if (nBeats > 2 and isActive[0]) else 0.0
    std = float(np.std(beatHarm))
    if std > 1e-6:
        return (beatHarm - float(np.mean(beatHarm))) / std
    return np.zeros(nBeats, dtype=np.float64)


def _bestPhaseForMeter(combined: np.ndarray, m: int, regimeBoundaryBeats: list[int]) -> tuple[float, int]:
    nBeats = len(combined)
    validRbs = sorted({int(rb) for rb in regimeBoundaryBeats if m <= int(rb) < nBeats - m + 1})
    totalWeight = 0.0
    weightedScore = 0.0
    firstPhase = 0
    for segIdx, (a, b) in enumerate(zip([0] + validRbs, validRbs + [nBeats])):
        seg = combined[a:b]
        bestS = -1e9
        bestP = 0
        for p in range(m):
            idxs = np.arange(p, len(seg), m)
            if len(idxs) == 0:
                continue
            s = float(np.mean(seg[idxs])) + (0.08 if p == 0 else 0.0)
            if s > bestS:
                bestS = s
                bestP = p
        if segIdx == 0:
            firstPhase = bestP
        segLen = float(b - a)
        weightedScore += bestS * segLen
        totalWeight += segLen
    meanScore = (weightedScore / totalWeight) if totalWeight > 0.0 else -1e9
    return meanScore, firstPhase


def _buildPerRegimeDownbeats(
    combined: np.ndarray,
    bestMeter: int,
    bestPhase: int,
    regimeBoundaryBeats: list[int],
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
            pLoc = _bestPhaseForMeter(combined[a:b], bestMeter, [])[1]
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
    lo = max(0, idx - rad)
    hi = min(len(sig), idx + rad + 1)
    return float(np.max(sig[lo:hi])) if hi > lo else 0.0


def _subBeatTripleRatio(beatTimes: list[float], bassClean: np.ndarray, fpsInt: int) -> float:
    dupleSum = 0.0
    tripleSum = 0.0
    for k in range(len(beatTimes) - 1):
        t0 = float(beatTimes[k])
        t1 = float(beatTimes[k + 1])
        if not (math.isfinite(t0) and math.isfinite(t1)):
            continue
        dt = t1 - t0
        if not (0.15 <= dt <= 2.20):
            continue
        dupleSum += _sampleEnvWindowMax(bassClean, t0 + 0.50 * dt, fpsInt)
        tFirst = _sampleEnvWindowMax(bassClean, t0 + dt / 3.0, fpsInt)
        tSecond = _sampleEnvWindowMax(bassClean, t0 + 2.0 * dt / 3.0, fpsInt)
        tripleSum += 0.5 * (tFirst + tSecond)
    denom = dupleSum + tripleSum
    return (tripleSum / denom) if denom > 1e-6 else 0.5


def _meterPeriodBic(combined: np.ndarray, m: int, regimeBoundaryBeats: list[int]) -> float:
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
    rss = 0.0
    for parts in buckets:
        if not parts:
            continue
        joined = np.concatenate(parts)
        diff = joined - float(np.mean(joined))
        rss += float(np.dot(diff, diff))
    phasePen = float(max(0, len(segs) - 1)) * math.log(float(max(2, m)))
    dataTerm = float(nBeats) * math.log(max(rss / float(max(1, nBeats)), 1e-4))
    complexityTerm = float(m) * math.log(float(max(2, nBeats)))
    return dataTerm + complexityTerm + phasePen


def _alignMeterAndDownbeats(
    beatTimes: list[float],
    envBass: np.ndarray,
    audio: np.ndarray,
    sampleRate: int,
    regimeBoundaryBeats: list[int],
    fps: int = 100,
) -> tuple[int, int, list[int]]:
    srInt = _validatePositiveInt(sampleRate, "sampleRate")
    fpsInt = _validatePositiveInt(fps, "fps")
    nBeats = len(beatTimes)
    if nBeats < 8:
        return 4, 4, list(range(0, nBeats, 4))
    bassClean = np.nan_to_num(np.asarray(envBass, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    beatBass = np.array(
        [
            _sampleEnvWindowMax(bassClean, float(bt), fpsInt, rad=3) if math.isfinite(float(bt)) else 0.0
            for bt in beatTimes
        ],
        dtype=np.float64,
    )
    if float(np.std(beatBass)) > 1e-6:
        beatBass = (beatBass - float(np.mean(beatBass))) / float(np.std(beatBass))
    combined = 0.55 * beatBass + 0.45 * _beatSyncHarmonicChange(beatTimes, audio, srInt)
    if float(np.std(combined)) <= 1e-6:
        return 4, 4, list(range(0, nBeats, 4))
    acNum = combined - float(np.mean(combined))
    corrs = {m: _unbiasedAutocorr(acNum, m) for m in (2, 3, 4, 5, 6) if nBeats > m}
    phaseInfo = {m: _bestPhaseForMeter(combined, m, regimeBoundaryBeats) for m in (2, 3, 4, 5, 6)}
    if max(corrs.values(), default=0.0) < 0.12:
        tsNum = 4
        tsDen = 4
        stepPeriod = 4
    else:
        eligible = [4]
        if corrs.get(3, 0.0) > 0.15:
            eligible.append(3)
        c2 = corrs.get(2, 0.0)
        c4 = corrs.get(4, 0.0)
        if c2 > max(0.18, c4 + 0.06) or (c2 > 0.18 and phaseInfo[2][0] >= phaseInfo[4][0] - 0.05):
            eligible.append(2)
        if nBeats >= 12 and corrs.get(6, 0.0) > 0.18 and corrs.get(6, 0.0) >= corrs.get(3, 0.0) - 0.05:
            eligible.append(6)
        if nBeats >= 10 and corrs.get(5, 0.0) > max(0.18, max(c4, corrs.get(3, 0.0)) + 0.08):
            eligible.append(5)
        bics = {m: _meterPeriodBic(combined, m, regimeBoundaryBeats) for m in eligible}
        bestM = min(eligible, key=lambda m: (bics[m], 0 if m == 4 else m))
        tripleRatio = _subBeatTripleRatio(beatTimes, bassClean, fpsInt)
        if bestM == 2:
            if tripleRatio > 0.58:
                tsNum, tsDen, stepPeriod = 6, 8, 2
            else:
                tsNum, tsDen, stepPeriod = 2, 4, 2
        elif bestM == 6:
            tsNum, tsDen, stepPeriod = 6, 8, 6
        else:
            tsNum, tsDen, stepPeriod = bestM, 4, bestM
    downbeats = _buildPerRegimeDownbeats(combined, stepPeriod, phaseInfo[stepPeriod][1], regimeBoundaryBeats)
    return tsNum, tsDen, downbeats


def _resolveDownbeatStepPeriod(timeSigNum: int, downbeats: list[int] | None) -> int:
    if not downbeats:
        return max(1, int(timeSigNum))
    diffs = [int(b) - int(a) for a, b in zip(downbeats, downbeats[1:]) if int(b) > int(a)]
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


def _computeRawBarBpms(
    bts: np.ndarray,
    barBeatStarts: list[int],
    unitScale: float,
    fallbackBpm: float,
) -> tuple[list[float], list[float]]:
    nBeats = len(bts)
    nMeasures = len(barBeatStarts)
    barBpms: list[float] = []
    barStarts: list[float] = []
    for mIdx, b0 in enumerate(barBeatStarts):
        b1 = barBeatStarts[mIdx + 1] if (mIdx + 1 < nMeasures) else (nBeats - 1)
        t0Raw = float(bts[min(b0, nBeats - 1)])
        t1Raw = float(bts[min(b1, nBeats - 1)])
        if math.isfinite(t0Raw):
            barStarts.append(t0Raw)
        else:
            barStarts.append(barStarts[-1] if barStarts else 0.0)
        if b1 > b0 and math.isfinite(t0Raw) and math.isfinite(t1Raw):
            dt = t1Raw - t0Raw
        else:
            dt = 0.0
        if b1 > b0 and math.isfinite(dt) and dt > 1e-4:
            bpm = float(np.clip(60.0 * (b1 - b0) * unitScale / dt, _BPM_MIN, _BPM_MAX))
            barBpms.append(bpm)
        else:
            barBpms.append(barBpms[-1] if barBpms else fallbackBpm)
    return barBpms, barStarts


def _computeSmoothBarBpms(
    bts: np.ndarray,
    timeSigNum: int,
    globalBpm: float,
    regimeBoundaryBeats: list[int],
    downbeats: list[int] | None = None,
    timeSigDen: int = 4,
    precomputedRaw: tuple[list[float], list[float], list[int]] | None = None,
) -> tuple[np.ndarray, list[float], list[int]]:
    tsNum = _validatePositiveInt(timeSigNum, "timeSigNum")
    tsDen = _validatePositiveInt(timeSigDen, "timeSigDen")
    nBeats = len(bts)
    if nBeats == 0:
        return np.array([float(np.clip(globalBpm, _BPM_MIN, _BPM_MAX))], dtype=np.float64), [0.0], []
    if precomputedRaw is not None:
        barBpms, barStarts, barBeatStarts = precomputedRaw
    else:
        unitScale = _measureBeatUnitScale(tsNum, tsDen, downbeats)
        barBeatStarts = _resolveMeasureBeatStarts(nBeats, tsNum, downbeats)
        fallbackBpm = float(np.clip(globalBpm, _BPM_MIN, _BPM_MAX))
        barBpms, barStarts = _computeRawBarBpms(bts, barBeatStarts, unitScale, fallbackBpm)
    regimeBarBounds = _mapRegimeBarBounds(regimeBoundaryBeats, barBeatStarts, len(barBeatStarts))
    smoothBpms = np.array(barBpms, dtype=np.float64)
    for a, b in zip([0] + regimeBarBounds, regimeBarBounds + [len(smoothBpms)]):
        if b - a >= 3:
            smoothBpms[a:b] = median_filter(smoothBpms[a:b], size=min(3, b - a), mode="nearest")
    return smoothBpms, barStarts, regimeBarBounds


def _isLinearMonotonicCurve(vals: np.ndarray, direction: int) -> bool:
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
    minStepRel = float(np.min(direction * diffs / np.maximum(20.0, vals[:-1])))
    return r2 >= 0.72 and progSteps >= max(2, int(math.ceil(0.55 * len(diffs)))) and minStepRel >= -0.05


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
        else:
            flatRun = 0
        if flatRun >= 2:
            break
        endM += 1
    while endM > m + 3 and direction * (smoothBpms[endM - 1] - smoothBpms[endM - 2]) <= 0.005 * smoothBpms[endM - 2]:
        endM -= 1
    return endM


def _tempoChangeDirectionByBar(changes: list[TempoChangeEvent] | None) -> dict[int, int]:
    if not changes or len(changes) < 2:
        return {}
    ordered = sorted(changes, key=lambda t: t.measureNumber)
    result: dict[int, int] = {}
    for prev, cur in zip(ordered, ordered[1:]):
        if abs(float(cur.tempoBpm) - float(prev.tempoBpm)) > 1e-3:
            barIdx = max(0, int(cur.measureNumber) - 1)
            result[barIdx] = 1 if float(cur.tempoBpm) > float(prev.tempoBpm) else -1
    return result


def _detectTempoCurves(
    smoothBpms: np.ndarray,
    barStarts: list[float],
    timeSigNum: int,
    regimeBarSet: set[int],
    tempoChanges: list[TempoChangeEvent] | None = None,
    timeSigDen: int = 4,
    rawBarBpms: np.ndarray | None = None,
) -> list[TempoCurveEvent]:
    nMeasures = len(smoothBpms)
    curves: list[TempoCurveEvent] = []
    changeDir = _tempoChangeDirectionByBar(tempoChanges)
    hasBar1 = any(tc.measureNumber == 1 for tc in (tempoChanges or ()))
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
        conflictAtStart = (direction * changeDir.get(m, 0) < 0) or (m == 0 and direction < 0 and hasBar1)
        startM = m + (1 if conflictAtStart else 0)
        if rawBarBpms is not None and 0 < startM < len(rawBarBpms) and startM + 3 < endM:
            rawPrevDelta = direction * (float(rawBarBpms[startM]) - float(rawBarBpms[startM - 1]))
            if rawPrevDelta < -0.07 * max(20.0, float(rawBarBpms[startM - 1])):
                startM += 1
        if startM + 3 <= endM and _isLinearMonotonicCurve(smoothBpms[startM:endM], direction):
            rawBad = False
            if rawBarBpms is not None and startM + 1 < len(rawBarBpms):
                rawNextDelta = direction * (float(rawBarBpms[startM + 1]) - float(rawBarBpms[startM]))
                rawBad = rawNextDelta < -0.15 * max(20.0, float(rawBarBpms[startM]))
            sBpm = round(float(smoothBpms[startM]), 1)
            eBpm = round(float(smoothBpms[endM - 1]), 1)
            if (not rawBad) and direction * (eBpm - sBpm) / max(20.0, sBpm) >= 0.10:
                t0 = barStarts[startM]
                if endM < nMeasures:
                    t1 = barStarts[endM]
                else:
                    t1 = barStarts[-1] + 60.0 * quartersPerBar / max(30.0, eBpm)
                curves.append(
                    TempoCurveEvent(
                        label="accel." if direction > 0 else "rit.",
                        startSec=round(t0, 4),
                        endSec=round(max(t0 + 0.5, t1), 4),
                        startBpm=sBpm,
                        endBpm=eBpm,
                    )
                )
                m = endM
                continue
        m += 1
    return curves


def _buildPiecewiseTempoMap(
    beatTimes: list[float],
    timeSigNum: int,
    regimeBoundaryBeats: list[int],
    downbeats: list[int] | None = None,
    timeSigDen: int = 4,
) -> tuple[float, list[TempoChangeEvent], list[TempoCurveEvent]]:
    tsNum = _validatePositiveInt(timeSigNum, "timeSigNum")
    tsDen = _validatePositiveInt(timeSigDen, "timeSigDen")
    if len(beatTimes) < 2:
        return 100.0, [TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=100.0)], []
    bts = np.asarray(beatTimes, dtype=np.float64)
    dts = np.diff(bts)
    unitScale = _measureBeatUnitScale(tsNum, tsDen, downbeats)
    validDts = dts[np.isfinite(dts) & (dts >= 0.10) & (dts <= 2.50)]
    if len(validDts) > 0:
        globalBpm = float(np.clip(60.0 * unitScale / float(np.median(validDts)), _BPM_MIN, _BPM_MAX))
    else:
        globalBpm = 100.0
    barBeatStarts = _resolveMeasureBeatStarts(len(bts), tsNum, downbeats)
    fallbackBpm = float(np.clip(globalBpm, _BPM_MIN, _BPM_MAX))
    rawBpmsList, barStartsRaw = _computeRawBarBpms(bts, barBeatStarts, unitScale, fallbackBpm)
    smoothBpms, barStarts, regimeBarBounds = _computeSmoothBarBpms(
        bts,
        tsNum,
        globalBpm,
        regimeBoundaryBeats,
        downbeats=downbeats,
        timeSigDen=tsDen,
        precomputedRaw=(rawBpmsList, barStartsRaw, barBeatStarts),
    )
    unitQ = _metronomeBeatUnitQuarters(tsNum, tsDen)
    initBpm = round(float(smoothBpms[0]), 1)
    changes = [
        TempoChangeEvent(
            measureNumber=1,
            timeSec=round(barStarts[0], 4),
            tempoBpm=initBpm,
            label=classifyTempoHeading(initBpm / unitQ),
        )
    ]
    activeBpm = initBpm
    lastEmitBar = 0
    regimeBarSet = set(regimeBarBounds)
    for mIdx in range(1, len(smoothBpms)):
        curBpm = round(float(smoothBpms[mIdx]), 1)
        relDiff = abs(curBpm - activeBpm) / max(20.0, activeBpm)
        isJump = (mIdx in regimeBarSet) and (relDiff >= 0.08)
        isInterior = (not isJump) and relDiff >= 0.18 and (mIdx - lastEmitBar) >= 4
        if isJump or isInterior:
            isBigJump = isJump and (curBpm >= activeBpm * 1.45 or curBpm <= activeBpm * 0.70)
            lbl = classifyTempoHeading(curBpm / unitQ) if isBigJump else ""
            changes.append(
                TempoChangeEvent(
                    measureNumber=mIdx + 1,
                    timeSec=round(barStarts[mIdx], 4),
                    tempoBpm=curBpm,
                    label=lbl,
                )
            )
            activeBpm = curBpm
            lastEmitBar = mIdx
    curves = _detectTempoCurves(
        smoothBpms,
        barStarts,
        tsNum,
        regimeBarSet,
        tempoChanges=changes,
        timeSigDen=tsDen,
        rawBarBpms=np.asarray(rawBpmsList, dtype=np.float64),
    )
    if curves:
        kept: list[TempoChangeEvent] = []
        for idx, tc in enumerate(changes):
            inCurve = tc.measureNumber > 1 and any(
                (c.startSec - 1e-3) <= tc.timeSec < (c.endSec - 1e-3) for c in curves
            )
            prevBpm = float(changes[idx - 1].tempoBpm) if idx > 0 else float(tc.tempoBpm)
            stepRel = abs(float(tc.tempoBpm) - prevBpm) / max(20.0, prevBpm, float(tc.tempoBpm))
            if (not inCurve) or stepRel >= 0.20:
                kept.append(tc)
        changes = kept
    return round(globalBpm, 2), changes, curves
