from __future__ import annotations

import math

import librosa
import numpy as np
from scipy.ndimage import median_filter

from engine.Schema import NoteEvent, TempoChangeEvent, TempoCurveEvent
from engine.structure.MeterTempo import _prepareMonoFloatAudio, _unbiasedAutocorr

_BPM_MIN: float = 36.0
_BPM_MAX: float = 220.0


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
    safeTimes = [float(t) if math.isfinite(float(t)) else 0.0 for t in beatTimes]
    beatCFrames = np.clip(librosa.time_to_frames(safeTimes, sr=srInt, hop_length=hopLen), 0, max(0, nFrames - 1))
    bChroma = np.zeros((12, nBeats), dtype=np.float64)
    isActive = np.zeros(nBeats, dtype=bool)
    nSamples = len(mono)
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
            bChroma[:, k] = vec / norm
            isActive[k] = True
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
            _, pLoc = _bestPhaseForMeter(combined[a:b], bestMeter, [])
        out.extend(range(a + pLoc, b, bestMeter))
    return sorted(set(out))


def _alignMeterAndDownbeats(
    beatTimes: list[float],
    envBass: np.ndarray,
    audio: np.ndarray,
    sampleRate: int,
    regimeBoundaryBeats: list[int],
    fps: int = 100,
) -> tuple[int, int, list[int]]:
    """Estimate meter (4/4 vs 3/4) and per-regime downbeat indices via bass accent + harmonic chroma change."""
    srInt = _validatePositiveInt(sampleRate, "sampleRate")
    fpsInt = _validatePositiveInt(fps, "fps")
    nBeats = len(beatTimes)
    if nBeats < 8:
        return 4, 4, list(range(0, nBeats, 4))

    bassClean = np.nan_to_num(np.asarray(envBass, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    beatBass = np.zeros(nBeats, dtype=np.float64)
    for k, bt in enumerate(beatTimes):
        if not math.isfinite(float(bt)):
            continue
        idx = int(round(bt * fpsInt))
        lo, hi = max(0, idx - 3), min(len(bassClean), idx + 4)
        if hi > lo:
            beatBass[k] = float(np.max(bassClean[lo:hi]))
    if float(np.std(beatBass)) > 1e-6:
        beatBass = (beatBass - float(np.mean(beatBass))) / float(np.std(beatBass))

    combined = 0.55 * beatBass + 0.45 * _beatSyncHarmonicChange(beatTimes, audio, srInt)
    acNum = combined - float(np.mean(combined))
    corr4 = _unbiasedAutocorr(acNum, 4)
    corr3 = _unbiasedAutocorr(acNum, 3)

    s4, p4 = _bestPhaseForMeter(combined, 4, regimeBoundaryBeats)
    s3, p3 = _bestPhaseForMeter(combined, 3, regimeBoundaryBeats)
    bestMeter, bestPhase = (3, p3) if (s3 > s4 + 0.15 and corr3 > corr4 + 0.12 and corr3 > 0.20) else (4, p4)
    return bestMeter, 4, _buildPerRegimeDownbeats(combined, bestMeter, bestPhase, regimeBoundaryBeats)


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
            # Only snap an isolated 1-bar Bar-0 transient when Bar 1 already agrees with refMed (preserves 2-bar Adagio intros)
            bar1Stable = abs(float(smoothBpms[1]) - refMed) / refDen < 0.12
            if float(np.std(smoothBpms[2:6])) / refDen < 0.08 and bar1Stable:
                if abs(float(smoothBpms[0]) - refMed) / refDen >= 0.16:
                    smoothBpms[0] = refMed
    return smoothBpms


def _computeSmoothBarBpms(
    bts: np.ndarray,
    timeSigNum: int,
    globalBpm: float,
    regimeBoundaryBeats: list[int],
    downbeats: list[int] | None = None,
    timeSigDen: int = 4,
) -> tuple[np.ndarray, list[float], list[int]]:
    tsNum = _validatePositiveInt(timeSigNum, "timeSigNum")
    tsDen = _validatePositiveInt(timeSigDen, "timeSigDen")
    nBeats = len(bts)
    if nBeats == 0:
        return np.array([float(np.clip(globalBpm, _BPM_MIN, _BPM_MAX))], dtype=np.float64), [0.0], []

    unitScale = 4.0 / float(tsDen)
    barBeatStarts = _resolveMeasureBeatStarts(nBeats, tsNum, downbeats)
    nMeasures = len(barBeatStarts)
    fallbackBpm = float(np.clip(globalBpm, _BPM_MIN, _BPM_MAX))
    barBpms: list[float] = []
    barStarts: list[float] = []
    for mIdx, b0 in enumerate(barBeatStarts):
        b1 = barBeatStarts[mIdx + 1] if (mIdx + 1 < nMeasures) else (nBeats - 1)
        t0Raw = float(bts[min(b0, nBeats - 1)])
        barStarts.append(t0Raw if math.isfinite(t0Raw) else (barStarts[-1] if barStarts else 0.0))
        t1Raw = float(bts[min(b1, nBeats - 1)])
        dt = (t1Raw - t0Raw) if (b1 > b0 and math.isfinite(t0Raw) and math.isfinite(t1Raw)) else 0.0
        if b1 > b0 and math.isfinite(dt) and dt > 1e-4:
            barBpms.append(float(np.clip(60.0 * (b1 - b0) * unitScale / dt, _BPM_MIN, _BPM_MAX)))
        else:
            barBpms.append(barBpms[-1] if barBpms else fallbackBpm)

    regimeBarBounds = _mapRegimeBarBounds(regimeBoundaryBeats, barBeatStarts, nMeasures)
    return _smoothRegimeBarBpms(barBpms, regimeBarBounds), barStarts, regimeBarBounds


def _tempoJumpLabel(isJump: bool, curBpm: float, activeBpm: float) -> str:
    if not isJump:
        return ""
    if curBpm >= activeBpm * 1.45:
        if curBpm >= 168.0:
            return "Presto"
        if curBpm >= 112.0:
            return "Allegro"
        return "Moderato" if curBpm >= 84.0 else ""
    if curBpm <= activeBpm * 0.70:
        if curBpm <= 68.0:
            return "Lento"
        return "Adagio" if curBpm <= 84.0 else ""
    return ""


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
    smoothBpms: np.ndarray,
    barStarts: list[float],
    regimeBarBounds: list[int],
    curves: list[TempoCurveEvent] | None = None,
) -> list[TempoChangeEvent]:
    nMeasures = len(smoothBpms)
    initBpm = round(float(smoothBpms[0]), 1)
    initLabel = (
        "Lento"
        if (regimeBarBounds and initBpm <= 78.0 and regimeBarBounds[0] < nMeasures and float(smoothBpms[regimeBarBounds[0]]) >= initBpm * 1.45)
        else ""
    )
    changes = [TempoChangeEvent(measureNumber=1, timeSec=round(barStarts[0], 4), tempoBpm=initBpm, label=initLabel)]
    activeBpm, lastEmitBar = initBpm, 0
    regimeBarSet = set(regimeBarBounds)

    for mIdx in range(1, nMeasures):
        curBpm = round(float(smoothBpms[mIdx]), 1)
        deltaCur = curBpm - activeBpm
        denom = max(20.0, activeBpm)
        relDiff = abs(deltaCur) / denom
        isJump = (mIdx in regimeBarSet) and (relDiff >= 0.08)
        nextDelta = (float(smoothBpms[mIdx + 1]) - activeBpm) if (mIdx + 1 < nMeasures) else 0.0
        sustained = (mIdx + 1 < nMeasures) and (deltaCur * nextDelta > 0.0) and (abs(nextDelta) / denom >= 0.12)
        if isJump or (relDiff >= 0.15 and (mIdx - lastEmitBar) >= 2 and (sustained or relDiff >= 0.28)):
            lbl = _tempoJumpLabel(isJump, curBpm, activeBpm)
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
    direction: int, timeSigNum: int, unitScale: float,
) -> TempoCurveEvent | None:
    if startM + 3 > endM or not _isLinearMonotonicCurve(smoothBpms[startM:endM], direction):
        return None
    sBpm, eBpm = round(float(smoothBpms[startM]), 1), round(float(smoothBpms[endM - 1]), 1)
    if direction * (eBpm - sBpm) <= 0.0 or direction * (eBpm - sBpm) / max(20.0, sBpm) < 0.10:
        return None
    nMeasures, t0 = len(smoothBpms), barStarts[startM]
    t1 = barStarts[endM] if endM < nMeasures else (barStarts[nMeasures - 1] + (60.0 * timeSigNum * unitScale / max(30.0, eBpm)))
    return TempoCurveEvent(
        label="accel." if direction > 0 else "rit.",
        startSec=round(t0, 4), endSec=round(max(t0 + 0.5, t1), 4), startBpm=sBpm, endBpm=eBpm,
    )


def _detectTempoCurves(
    smoothBpms: np.ndarray, barStarts: list[float], timeSigNum: int,
    regimeBarSet: set[int], tempoChanges: list[TempoChangeEvent] | None = None, timeSigDen: int = 4,
) -> list[TempoCurveEvent]:
    nMeasures, curves = len(smoothBpms), []
    changeDir = _tempoChangeDirectionByBar(tempoChanges)
    hasBar1Opening = any(tc.measureNumber == 1 for tc in (tempoChanges or ()))
    unitScale = 4.0 / float(max(1, int(timeSigDen)))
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
        evt = _buildCurveEvent(smoothBpms, barStarts, startM, endM, direction, timeSigNum, unitScale)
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
    unitScale = 4.0 / float(tsDen)
    validDts = dts[np.isfinite(dts) & (dts >= 0.10) & (dts <= 2.50)]
    globalBpm = float(np.clip(60.0 * unitScale / float(np.median(validDts)), _BPM_MIN, _BPM_MAX)) if len(validDts) else 100.0
    smoothBpms, barStarts, regimeBarBounds = _computeSmoothBarBpms(
        bts, tsNum, globalBpm, regimeBoundaryBeats, downbeats=downbeats, timeSigDen=tsDen
    )
    changes = _emitTempoChangeEvents(smoothBpms, barStarts, regimeBarBounds)
    curves = _detectTempoCurves(smoothBpms, barStarts, tsNum, set(regimeBarBounds), tempoChanges=changes, timeSigDen=tsDen)
    return round(globalBpm, 2), _filterConflictingChangesInCurves(changes, curves), curves


def _extractClosingCadenceCluster(ordered: list[NoteEvent]) -> list[NoteEvent]:
    if not ordered:
        return []
    lastOnset = ordered[-1].onsetSec
    cadCluster: list[NoteEvent] = [ordered[-1]]
    for n in reversed(ordered[:-1]):
        dtLast = lastOnset - n.onsetSec
        if dtLast > 0.040:
            break
        if dtLast >= 0.018 and min(abs(n.midiPitch - c.midiPitch) for c in cadCluster) in (1, 2):
            break
        cadCluster.append(n)
    return cadCluster


def _clusterPrecedingRun(preNotes: list[NoteEvent]) -> list[list[NoteEvent]]:
    runClusters: list[list[NoteEvent]] = [[preNotes[0]]]
    for n in preNotes[1:]:
        if n.onsetSec - runClusters[-1][0].onsetSec <= 0.032:
            runClusters[-1].append(n)
        else:
            runClusters.append([n])
    return runClusters


def _isRapidRunToCadence(runClusters: list[list[NoteEvent]], cadCluster: list[NoteEvent]) -> bool:
    recentCl = runClusters[-min(12, len(runClusters)) :]
    clTimes = [float(np.mean([n.onsetSec for n in cl])) for cl in recentCl]
    iois = [clTimes[k] - clTimes[k - 1] for k in range(1, len(clTimes))]
    if not iois or float(np.median(iois)) > 0.14:
        return False
    medRunVel = float(np.median([max(n.velocity for n in cl) for cl in recentCl]))
    return len(cadCluster) >= 2 or max(n.velocity for n in cadCluster) >= medRunVel + 4.0


def _detectClosingCadenceRun(ordered: list[NoteEvent]) -> tuple[float, float] | None:
    """Return `(tCad, gapToCad)` if the piece ends with a rapid run into a closing cadence, else None."""
    cadCluster = _extractClosingCadenceCluster(ordered)
    if not cadCluster:
        return None
    tCad = min(n.onsetSec for n in cadCluster)
    cadIds = {id(n) for n in cadCluster}
    preNotes = [n for n in ordered if id(n) not in cadIds and (tCad - 1.80) <= n.onsetSec < tCad]
    if len(preNotes) < 6:
        return None
    runClusters = _clusterPrecedingRun(preNotes)
    if len(runClusters) < 6:
        return None
    gapToCad = tCad - max(n.onsetSec for n in runClusters[-1])
    if gapToCad < 0.004 or gapToCad > 0.26:
        return None
    return (tCad, gapToCad) if _isRapidRunToCadence(runClusters, cadCluster) else None


def _rescalePenultimateBar(
    allBeats: list[float],
    downbeats: list[int],
    dbIdx: int,
    tsNum: int,
    tAnchor: float,
    shift: float,
    medDt: float,
) -> tuple[list[float], list[int]]:
    if tsNum < 2 or dbIdx < tsNum or dbIdx >= len(allBeats) or medDt <= 0.0:
        return allBeats, downbeats
    prevDb = dbIdx - tsNum
    oldBarDur, newBarDur = allBeats[dbIdx] - allBeats[prevDb], tAnchor - allBeats[prevDb]
    if oldBarDur < 0.40 or not (0.65 <= (newBarDur / oldBarDur) <= 1.28):
        return allBeats, downbeats
    scale = newBarDur / oldBarDur
    beatsOut = list(allBeats)
    tPrevDb = allBeats[prevDb]
    for k in range(prevDb + 1, dbIdx + 1):
        beatsOut[k] = tPrevDb + (allBeats[k] - tPrevDb) * scale
    beatsOut[dbIdx] = tAnchor
    for k in range(dbIdx + 1, len(beatsOut)):
        beatsOut[k] = allBeats[k] + shift
    return beatsOut, list(downbeats)


def _alignFinalCadenceAllargando(
    allBeats: list[float],
    downbeats: list[int],
    tsNum: int,
    cleanNotes: list[NoteEvent],
) -> tuple[list[float], list[int]]:
    """WP1 Generalized Final Cadence *Allargando* Barline Alignment."""
    realNotes = [n for n in cleanNotes if not getattr(n, "isAdvisoryRedNote", False)]
    if len(allBeats) < max(8, 2 * tsNum) or len(downbeats) < 4 or len(realNotes) < 24 or tsNum < 2:
        return allBeats, downbeats
    detected = _detectClosingCadenceRun(sorted(realNotes, key=lambda n: (n.onsetSec, -n.midiPitch)))
    if detected is None:
        return allBeats, downbeats
    tCad, gapToCad = detected
    candDbs = [db for db in downbeats[-2:] if tsNum <= db < len(allBeats)]
    if not candDbs:
        return allBeats, downbeats
    dbIdx = min(candDbs, key=lambda db: abs(allBeats[db] - tCad))
    histDts = np.diff(allBeats[max(0, dbIdx - 2 * tsNum) : dbIdx + 1])
    medDt = float(np.median(histDts)) if len(histDts) else 0.50
    tAnchor = tCad - min(0.006, 0.25 * max(0.008, gapToCad))
    shift = tAnchor - allBeats[dbIdx]
    maxStretchShift = min(0.55, 1.15 * medDt)
    if abs(shift) < 0.015 or abs(shift) > min(0.85, 0.70 * tsNum * medDt) or shift > maxStretchShift:
        return allBeats, downbeats
    return _rescalePenultimateBar(allBeats, downbeats, dbIdx, tsNum, tAnchor, shift, medDt)
