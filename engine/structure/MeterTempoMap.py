from __future__ import annotations

import math

import librosa
import numpy as np
from scipy.ndimage import median_filter

from engine.Schema import NoteEvent, TempoChangeEvent, TempoCurveEvent


def _beatSyncHarmonicChange(beatTimes: list[float], audio: np.ndarray, sampleRate: int) -> np.ndarray:
    nBeats = len(beatTimes)
    beatHarm = np.zeros(nBeats, dtype=np.float64)
    if len(audio) < 4096 or float(np.max(np.abs(audio))) <= 1e-6:
        return beatHarm
    chroma = librosa.feature.chroma_cqt(y=audio.astype(np.float32, copy=False), sr=sampleRate, hop_length=512)
    beatCFrames = np.clip(librosa.time_to_frames(beatTimes, sr=sampleRate, hop_length=512), 0, max(0, chroma.shape[1] - 1))
    bChroma = np.zeros((12, nBeats), dtype=np.float64)
    for k in range(nBeats):
        f0 = int(beatCFrames[k])
        f1 = max(f0 + 1, min(chroma.shape[1], int(beatCFrames[k + 1]) if k + 1 < nBeats else min(chroma.shape[1], f0 + 16)))
        vec = np.mean(chroma[:, f0:f1], axis=1)
        norm = float(np.linalg.norm(vec))
        bChroma[:, k] = vec / norm if norm > 1e-9 else vec
    for k in range(1, nBeats):
        beatHarm[k] = 1.0 - float(np.dot(bChroma[:, k - 1], bChroma[:, k]))
    beatHarm[0] = float(np.percentile(beatHarm[1:], 85)) if nBeats > 2 else 0.5
    std = float(np.std(beatHarm))
    return (beatHarm - float(np.mean(beatHarm))) / std if std > 1e-6 else beatHarm


def _bestPhaseForMeter(combined: np.ndarray, m: int, regimeBoundaryBeats: list[int]) -> tuple[float, int]:
    bestS, bestP = -1e9, 0
    for p in range(m):
        idxs = np.arange(p, len(combined), m)
        if len(idxs) == 0:
            continue
        s = float(np.mean(combined[idxs]))
        if p == 0:
            s += 0.25 + (0.35 if (regimeBoundaryBeats and regimeBoundaryBeats[0] % m == 0) else 0.0)
        if s > bestS:
            bestS, bestP = s, p
    return bestS, bestP


def _alignMeterAndDownbeats(
    beatTimes: list[float],
    envBass: np.ndarray,
    audio: np.ndarray,
    sampleRate: int,
    regimeBoundaryBeats: list[int],
    fps: int = 100,
) -> tuple[int, int, list[int]]:
    """Estimate meter (4/4 vs 3/4) and downbeat indices via bass accent + harmonic chroma change."""
    nBeats = len(beatTimes)
    if nBeats < 8:
        return 4, 4, list(range(0, nBeats, 4))

    beatBass = np.zeros(nBeats, dtype=np.float64)
    for k, bt in enumerate(beatTimes):
        idx = int(round(bt * fps))
        lo, hi = max(0, idx - 3), min(len(envBass), idx + 4)
        if hi > lo:
            beatBass[k] = float(np.max(envBass[lo:hi]))
    if float(np.std(beatBass)) > 1e-6:
        beatBass = (beatBass - float(np.mean(beatBass))) / float(np.std(beatBass))

    combined = 0.55 * beatBass + 0.45 * _beatSyncHarmonicChange(beatTimes, audio, sampleRate)
    acNum = combined - float(np.mean(combined))
    acDen = float(np.dot(acNum, acNum)) + 1e-12
    corr4 = float(np.dot(acNum[:-4], acNum[4:])) / acDen if nBeats > 8 else 0.0
    corr3 = float(np.dot(acNum[:-3], acNum[3:])) / acDen if nBeats > 8 else 0.0

    s4, p4 = _bestPhaseForMeter(combined, 4, regimeBoundaryBeats)
    s3, p3 = _bestPhaseForMeter(combined, 3, regimeBoundaryBeats)
    bestMeter, bestPhase = (3, p3) if (s3 > s4 + 0.25 and corr3 > corr4 + 0.12) else (4, p4)
    return bestMeter, 4, list(range(bestPhase, nBeats, bestMeter))


def _computeSmoothBarBpms(
    bts: np.ndarray,
    timeSigNum: int,
    globalBpm: float,
    regimeBoundaryBeats: list[int],
) -> tuple[np.ndarray, list[float], list[int]]:
    nBeats = len(bts)
    nMeasures = max(1, int(math.ceil(nBeats / float(timeSigNum))))
    barBpms: list[float] = []
    barStarts: list[float] = []
    for mIdx in range(nMeasures):
        b0, b1 = mIdx * timeSigNum, min(nBeats - 1, (mIdx + 1) * timeSigNum)
        barStarts.append(float(bts[min(b0, nBeats - 1)]))
        if b1 > b0:
            barBpms.append(float(np.clip(60.0 * (b1 - b0) / max(0.2, float(bts[b1] - bts[b0])), 34.0, 225.0)))
        else:
            barBpms.append(barBpms[-1] if barBpms else globalBpm)

    regimeBarBounds = sorted(
        {max(0, min(nMeasures - 1, int(round(rb / float(timeSigNum))))) for rb in regimeBoundaryBeats if rb > 0}
    )
    smoothBpms = np.array(barBpms, dtype=np.float64)
    for a, b in zip([0] + regimeBarBounds, regimeBarBounds + [nMeasures]):
        if b - a >= 3:
            smoothBpms[a:b] = median_filter(smoothBpms[a:b], size=min(3, b - a), mode="nearest")
        if a == 0 and b >= 8:
            refMed = float(np.median(smoothBpms[2:6]))
            if float(np.std(smoothBpms[2:6])) / max(20.0, refMed) < 0.08:
                if abs(float(smoothBpms[0]) - refMed) / max(20.0, refMed) >= 0.16:
                    smoothBpms[0] = refMed
                    if abs(float(smoothBpms[1]) - refMed) / max(20.0, refMed) >= 0.16:
                        smoothBpms[1] = refMed
    return smoothBpms, barStarts, regimeBarBounds


def _tempoJumpLabel(isJump: bool, curBpm: float, activeBpm: float) -> str:
    if not isJump:
        return ""
    if curBpm >= activeBpm * 1.45:
        return "Allegro"
    return "Lento" if curBpm <= activeBpm * 0.70 else ""


def _emitTempoChangeEvents(
    smoothBpms: np.ndarray,
    barStarts: list[float],
    regimeBarBounds: list[int],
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
        relDiff = abs(curBpm - activeBpm) / max(20.0, activeBpm)
        isJump = mIdx in regimeBarSet
        sustained = mIdx + 1 < nMeasures and abs(float(smoothBpms[mIdx + 1]) - activeBpm) / max(20.0, activeBpm) >= 0.12
        if isJump or (relDiff >= 0.15 and (mIdx - lastEmitBar) >= 2 and (sustained or relDiff >= 0.28)):
            lbl = _tempoJumpLabel(isJump, curBpm, activeBpm)
            changes.append(TempoChangeEvent(measureNumber=mIdx + 1, timeSec=round(barStarts[mIdx], 4), tempoBpm=curBpm, label=lbl))
            activeBpm, lastEmitBar = curBpm, mIdx
    return changes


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


def _detectTempoCurves(
    smoothBpms: np.ndarray,
    barStarts: list[float],
    timeSigNum: int,
    regimeBarSet: set[int],
    tempoChanges: list[TempoChangeEvent] | None = None,
) -> list[TempoCurveEvent]:
    nMeasures = len(smoothBpms)
    curves: list[TempoCurveEvent] = []
    changeDir = _tempoChangeDirectionByBar(tempoChanges)
    m = 1 if nMeasures > 5 else 0
    while m + 4 <= nMeasures:
        if any(rb in range(m + 1, m + 4) for rb in regimeBarSet):
            m += 1
            continue
        rel = (smoothBpms[m + 3] - smoothBpms[m]) / max(20.0, smoothBpms[m])
        if abs(rel) < 0.14:
            m += 1
            continue
        direction = 1 if rel > 0 else -1
        endM = m + 4
        while endM < nMeasures and endM not in regimeBarSet:
            if direction * (smoothBpms[endM] - smoothBpms[endM - 1]) < -0.05 * smoothBpms[endM - 1]:
                break
            endM += 1
        startM = m
        if direction * changeDir.get(startM, 0) < 0:
            startM += 1
        if startM + 2 <= endM:
            sBpm, eBpm = round(float(smoothBpms[startM]), 1), round(float(smoothBpms[endM - 1]), 1)
            if direction * (eBpm - sBpm) / max(20.0, sBpm) >= 0.10:
                t0 = barStarts[startM]
                t1 = barStarts[min(nMeasures - 1, endM - 1)] + (60.0 * timeSigNum / max(30.0, eBpm))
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
    return curves


def _buildPiecewiseTempoMap(
    beatTimes: list[float],
    timeSigNum: int,
    regimeBoundaryBeats: list[int],
) -> tuple[float, list[TempoChangeEvent], list[TempoCurveEvent]]:
    """Build clean human-readable MusicXML measure-level `TempoChangeEvent`s and `TempoCurveEvent`s."""
    if len(beatTimes) < 2:
        return 100.0, [TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=100.0)], []
    bts = np.asarray(beatTimes, dtype=np.float64)
    dts = np.diff(bts)
    validDts = dts[(dts >= 0.20) & (dts <= 2.20)]
    globalBpm = float(np.clip(60.0 / float(np.median(validDts)), 36.0, 220.0)) if len(validDts) else 100.0

    smoothBpms, barStarts, regimeBarBounds = _computeSmoothBarBpms(bts, timeSigNum, globalBpm, regimeBoundaryBeats)
    changes = _emitTempoChangeEvents(smoothBpms, barStarts, regimeBarBounds)
    curves = _detectTempoCurves(smoothBpms, barStarts, timeSigNum, set(regimeBarBounds), tempoChanges=changes)
    return round(globalBpm, 2), changes, curves


def _extractClosingCadenceCluster(ordered: list[NoteEvent]) -> list[NoteEvent]:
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
    """Return `(t_cad, gap_to_cad)` if the piece ends with a rapid run into a closing cadence, else None."""
    cadCluster = _extractClosingCadenceCluster(ordered)
    tCad = min(n.onsetSec for n in cadCluster)
    preNotes = [n for n in ordered if (tCad - 1.80) <= n.onsetSec < (tCad - 0.012)]
    if len(preNotes) < 6:
        return None
    runClusters = _clusterPrecedingRun(preNotes)
    if len(runClusters) < 6:
        return None
    gapToCad = tCad - max(n.onsetSec for n in runClusters[-1])
    if gapToCad < 0.012 or gapToCad > 0.18:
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
    prevDb = dbIdx - tsNum
    oldBarDur, newBarDur = allBeats[dbIdx] - allBeats[prevDb], tAnchor - allBeats[prevDb]
    if oldBarDur < 0.40 or not (0.65 <= (newBarDur / oldBarDur) <= 1.55):
        return allBeats, downbeats
    scale = newBarDur / oldBarDur
    beatsOut = list(allBeats)
    tPrevDb = allBeats[prevDb]
    for k in range(prevDb + 1, dbIdx + 1):
        beatsOut[k] = tPrevDb + (allBeats[k] - tPrevDb) * scale
    beatsOut[dbIdx] = tAnchor
    for k in range(dbIdx + 1, len(beatsOut)):
        beatsOut[k] = allBeats[k] + shift
    beatsOut = beatsOut[: min(len(beatsOut), dbIdx + tsNum)]
    if len(beatsOut) <= dbIdx + 1:
        beatsOut.append(beatsOut[dbIdx] + max(0.25, medDt))
    return beatsOut, [d for d in downbeats if d < len(beatsOut)]


def _alignFinalCadenceAllargando(
    allBeats: list[float],
    downbeats: list[int],
    tsNum: int,
    cleanNotes: list[NoteEvent],
) -> tuple[list[float], list[int]]:
    """WP1 Generalized Final Cadence *Allargando* Barline Alignment."""
    if len(allBeats) < max(8, 2 * tsNum) or len(downbeats) < 4 or len(cleanNotes) < 24 or tsNum < 2:
        return allBeats, downbeats
    detected = _detectClosingCadenceRun(sorted(cleanNotes, key=lambda n: (n.onsetSec, -n.midiPitch)))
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
    if abs(shift) < 0.015 or abs(shift) > min(0.85, 0.70 * tsNum * medDt):
        return allBeats, downbeats
    return _rescalePenultimateBar(allBeats, downbeats, dbIdx, tsNum, tAnchor, shift, medDt)
