"""Hybrid symbolic + acoustic dynamic beat, downbeat, pickup, and multi-tempo tracker."""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field

import numpy as np

from engine.Schema import NoteEvent, TempoChangeEvent, TempoCurveEvent, TimeSigChangeEvent
from engine.structure.BarGridSSOT import canonicalMeasureStartBeats
from engine.structure.BeatDPTracker import _trackBeatsTimeVaryingDp
from engine.structure.MeterTempoMap import (
    _buildPiecewiseTempoMap,
    _resolveDownbeatStepPeriod,
    _unbiasedAutocorr,
    alignMeterPerRegimeAndDownbeats,
)
from engine.structure.OnsetEnvelopes import (
    _buildHarmonicChangeEnvelope,
    _buildHybridEnvelopes,
    _coalesceSparseBeatAnchors,
    _detectMacroRegimes,
    _sanitizeAudioMono,
)
from engine.structure.TempogramViterbi import _estimateRegimeTempoCurve


@dataclass
class DynamicBeatResult:
    beatTimesSec: list[float]
    downbeatBeatIndices: list[int]
    timeSigNum: int
    timeSigDen: int
    globalTempoBpm: float
    tempoChanges: list[TempoChangeEvent]
    tempoCurves: list[TempoCurveEvent]
    regimeBoundariesSec: list[float]
    timeSigChanges: list[TimeSigChangeEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.timeSigNum <= 0 or self.timeSigDen <= 0:
            raise ValueError(f"Invalid time signature: {self.timeSigNum}/{self.timeSigDen}")
        if not math.isfinite(float(self.globalTempoBpm)) or float(self.globalTempoBpm) <= 0.0:
            raise ValueError(f"globalTempoBpm must be finite and > 0, got {self.globalTempoBpm!r}")


def _samplePeak(env: np.ndarray, tSec: float, fps: int, rad: int = 3) -> float:
    n = len(env)
    if n == 0:
        return 0.0
    c = int(round(tSec * fps))
    lo = max(0, c - rad)
    hi = min(n, c + rad + 1)
    return float(np.max(env[lo:hi])) if hi > lo else 0.0


def _zNormalize(arr: np.ndarray) -> np.ndarray:
    return (arr - float(np.mean(arr))) / (float(np.std(arr)) + 1e-9)


def _sampleOpeningEnvelopes(
    beatTimes: list[float],
    envDeepBass: np.ndarray,
    envBass: np.ndarray,
    envHarm: np.ndarray,
    nSample: int,
    fps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    deep = np.asarray([_samplePeak(envDeepBass, beatTimes[k], fps) for k in range(nSample)], dtype=np.float64)
    bass = np.asarray([_samplePeak(envBass, beatTimes[k], fps) for k in range(nSample)], dtype=np.float64)
    harm = np.asarray([_samplePeak(envHarm, beatTimes[k], fps) for k in range(nSample)], dtype=np.float64)
    return deep, bass, harm


def _anacrusisPhaseWins(
    deep: np.ndarray,
    bass: np.ndarray,
    harm: np.ndarray,
    stepPeriod: int,
    nBars: int,
    bestP: int,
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
    deep: np.ndarray,
    bass: np.ndarray,
    harm: np.ndarray,
    phaseDeep: list[float],
    stepPeriod: int,
    nBars: int,
    bestP: int,
    medDeep: float,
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
    validResets = [rb for rb in phaseResetBeats if stepPeriod <= rb < len(beatTimes)]
    regEnd = min(validResets) if validResets else len(beatTimes)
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
    preDbs = list(range(bestP, regEnd, stepPeriod))
    postDbs = [db for db in downbeats if db >= regEnd]
    if preDbs and postDbs and (postDbs[0] - preDbs[-1]) < stepPeriod:
        preDbs.pop()
    return sorted(set(preDbs + postDbs))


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
                best = c
                bestDist = abs(c - tMid)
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
        t0 = float(allBeats[k])
        t1 = float(allBeats[k + 1])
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
        t0 = float(allBeats[k])
        t1 = float(allBeats[k + 1])
        doubled.append(t0)
        doubled.append(_nearestClusterTime(cTimes, 0.5 * (t0 + t1), t0, t1))
    doubled.append(float(allBeats[-1]))
    return doubled, newRbs


def _segmentOverSubdivisionFactor(
    segBeats: list[float],
    cTimes: np.ndarray,
    envDeepBass: np.ndarray,
    envBass: np.ndarray,
    envHarm: np.ndarray,
    fps: int,
    bpmMin: float,
) -> tuple[int, int]:
    if len(segBeats) < 12:
        return 1, 0
    dts = np.diff(np.asarray(segBeats, dtype=np.float64))
    posDts = dts[np.isfinite(dts) & (dts > 0.05)]
    if posDts.size < 8:
        return 1, 0
    medBpm = 60.0 / float(np.median(posDts))
    if medBpm < 175.0:
        return 1, 0
    counts: list[int] = []
    for k in range(len(segBeats) - 1):
        i0 = int(np.searchsorted(cTimes, float(segBeats[k]) - 0.02, side="left"))
        i1 = int(np.searchsorted(cTimes, float(segBeats[k + 1]) - 0.02, side="left"))
        counts.append(i1 - i0)
    meanPerBeat = float(np.mean(counts))
    sparseFrac = sum(1 for c in counts if c <= 1) / float(len(counts))
    if meanPerBeat > 1.35 or sparseFrac < 0.78:
        return 1, 0
    nSeg = len(segBeats)
    sig = np.zeros(nSeg, dtype=np.float64)
    wSum = 0.0
    for env, weight in ((envDeepBass, 0.40), (envBass, 0.20), (envHarm, 0.40)):
        sampled = np.asarray([_samplePeak(env, float(t), fps, rad=3) for t in segBeats], dtype=np.float64)
        if float(np.std(sampled)) > 1e-6:
            sig += weight * _zNormalize(sampled)
            wSum += weight
    if wSum <= 0.0:
        return 1, 0
    sig /= wSum
    centered = sig - float(np.mean(sig))
    ac1 = _unbiasedAutocorr(centered, 1)
    ac2 = _unbiasedAutocorr(centered, 2)
    ac3 = _unbiasedAutocorr(centered, 3) if nSeg > 3 else 0.0
    floorBpm = max(float(bpmMin), 58.0)
    if medBpm >= 220.0 and (medBpm / 3.0) >= floorBpm and ac3 > max(0.20, ac2 + 0.12) and (ac3 - ac1) >= 0.25:
        phaseMeans3 = [float(np.mean(sig[p::3])) for p in range(3)]
        if (max(phaseMeans3) - min(phaseMeans3)) >= 0.55:
            return 3, int(np.argmax(phaseMeans3))
    if (medBpm / 2.0) >= floorBpm and ac2 > 0.15 and (ac2 - ac1) >= 0.20:
        phaseMeans2 = [float(np.mean(sig[p::2])) for p in range(2)]
        if (max(phaseMeans2) - min(phaseMeans2)) >= 0.45:
            return 2, int(np.argmax(phaseMeans2))
    return 1, 0


def disambiguateOverSubdividedBeats(
    allBeats: list[float],
    clusters: list[tuple[float, list]],
    regimeBoundaryBeats: list[int],
    envDeepBass: np.ndarray,
    envBass: np.ndarray,
    envHarm: np.ndarray,
    fps: int = 100,
    bpmMin: float = 36.0,
) -> tuple[list[float], list[int]]:
    """Fold 2x/3x over-subdivided beat locks per regime when beats sit on sparse subdivisions with periodic metric accents."""
    nBeats = len(allBeats)
    if nBeats < 12 or len(clusters) < 12:
        return allBeats, regimeBoundaryBeats
    cTimes = np.asarray(sorted(float(c[0]) for c in clusters), dtype=np.float64)
    validRbs = sorted({int(rb) for rb in regimeBoundaryBeats if 0 < int(rb) < nBeats})
    outBeats: list[float] = []
    newRbs: list[int] = []
    for a, b in zip([0] + validRbs, validRbs + [nBeats]):
        if a > 0 and outBeats:
            newRbs.append(len(outBeats))
        segBeats = allBeats[a:b]
        factor, phase = _segmentOverSubdivisionFactor(segBeats, cTimes, envDeepBass, envBass, envHarm, fps, bpmMin)
        if factor > 1:
            folded = segBeats[phase::factor]
            if a == 0 and phase > 0 and len(folded) >= 2:
                leadT = folded[0] - float(np.median(np.diff(folded)))
                if leadT >= 0.0:
                    folded = [leadT] + folded
            outBeats.extend(folded)
        else:
            outBeats.extend(segBeats)
    return outBeats, newRbs


def _tailRecentMedIoi(orderedN: list[NoteEvent], idxG: int) -> float:
    lo = max(0, idxG - 48)
    iois = [
        orderedN[i].onsetSec - orderedN[i - 1].onsetSec
        for i in range(lo + 1, idxG)
        if (orderedN[i].onsetSec - orderedN[i - 1].onsetSec) > 0.025
    ]
    return float(np.clip(float(np.median(iois)), 0.04, 0.80)) if iois else 0.25


def _trimTailApplauseGlitches(notes: list[NoteEvent] | None, strictGap: bool = False) -> list[NoteEvent]:
    """O(N) tail applause / chair-noise trimmer."""
    if not notes:
        return []
    orderedN = sorted(
        (n for n in notes if math.isfinite(n.onsetSec) and math.isfinite(n.offsetSec) and n.onsetSec >= 0.0),
        key=lambda n: (n.onsetSec, n.midiPitch, n.offsetSec),
    )
    if len(orderedN) < 20:
        return orderedN
    prefixMaxEnd: list[float] = []
    runMax = 0.0
    for n in orderedN:
        runMax = max(runMax, n.offsetSec)
        prefixMaxEnd.append(runMax)

    tailCut = len(orderedN)
    maxLookback = 32 if strictGap else 8
    while tailCut > 10:
        found: int | None = None
        for idxG in range(tailCut - 1, max(10, tailCut - maxLookback) - 1, -1):
            prevEnd = prefixMaxEnd[idxG - 1]
            gap = orderedN[idxG].onsetSec - prevEnd
            tailSeg = orderedN[idxG:tailCut]
            maxDur = max((t.offsetSec - t.onsetSec) for t in tailSeg)
            shortTail = len(tailSeg) <= 3 and maxDur <= 0.14
            relGapOk = (
                len(tailSeg) <= 2
                and maxDur <= 0.10
                and prevEnd >= 15.0
                and not (len(tailSeg) == 2 and (tailSeg[1].onsetSec - tailSeg[0].offsetSec) < 0.45)
                and gap >= max(1.05, 8.0 * _tailRecentMedIoi(orderedN, idxG))
            )
            strictCut = strictGap and gap >= 3.5 and prevEnd >= 25.0 and maxDur <= 0.22
            if (gap >= 2.2 and shortTail) or relGapOk or strictCut:
                found = idxG
                break
        if found is None:
            break
        tailCut = found
    return orderedN[:tailCut]


def _unbiasedEnvAutocorr(sig: np.ndarray) -> np.ndarray | None:
    n = len(sig)
    if n < 32 or float(np.std(sig)) <= 1e-6:
        return None
    kernel = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    sm = np.convolve(np.asarray(sig, dtype=np.float64), kernel, mode="same")
    x = sm - float(np.mean(sm))
    nFft = 1 << int(math.ceil(math.log2(2 * n)))
    spec = np.fft.rfft(x, n=nFft)
    acRaw = np.fft.irfft(spec * np.conj(spec), n=nFft)[:n]
    if acRaw[0] <= 1e-9:
        return None
    overlap = np.maximum(0.25 * n, n - np.arange(n, dtype=np.float64))
    return (acRaw / overlap) / (acRaw[0] / float(n))


def _estimateFastRegimeBarPhase(
    envDownbeat: np.ndarray,
    bpmCurve: np.ndarray,
    rStart: float,
    rEnd: float,
    fps: int,
) -> int:
    i0 = max(0, int(round(rStart * fps)))
    i1 = min(len(envDownbeat), int(round(rEnd * fps)))
    ac = _unbiasedEnvAutocorr(envDownbeat[i0:i1]) if (i1 - i0) >= 64 else None
    if ac is None or len(bpmCurve) == 0:
        return 4
    tauF = 60.0 * float(fps) / max(30.0, float(np.median(bpmCurve)))
    n = len(ac)
    scores: dict[int, float] = {}
    for m in (2, 3, 4):
        c1 = int(round(m * tauF))
        c2 = int(round(2 * m * tauF))
        rad = max(2, int(round(0.18 * tauF)))
        p1 = float(np.max(ac[max(1, c1 - rad) : min(n, c1 + rad + 1)])) if (c1 + 1 < n) else 0.0
        p2 = float(np.max(ac[max(1, c2 - rad) : min(n, c2 + rad + 1)])) if (c2 + 1 < n) else p1
        scores[m] = 0.70 * p1 + 0.30 * p2
    if scores[3] > max(0.22, scores[4] + 0.12):
        return 3
    if scores[2] > max(0.25, scores[4] + 0.14) and scores[2] > scores[3] + 0.08:
        return 2
    return 4


def _trackSingleRegimeBeats(
    rStart: float,
    rEnd: float,
    rRate: float,
    envBeat: np.ndarray,
    envBass: np.ndarray,
    envHarm: np.ndarray,
    envDownbeat: np.ndarray,
    clusters: list[tuple[float, list[NoteEvent]]],
    fps: int,
    bpmMin: float,
    bpmMax: float,
    isFinalRegime: bool = False,
) -> list[float]:
    if rRate < 2.2 and clusters:
        hiBound = (rEnd + 1e-6) if isFinalRegime else (rEnd - 0.05)
        segCl = [c for c in clusters if rStart - 0.05 <= c[0] < hiBound]
        if len(segCl) >= 4:
            anchorsArr, _ = _coalesceSparseBeatAnchors(np.array([c[0] for c in segCl], dtype=np.float64))
            if len(anchorsArr) >= 4:
                return [float(t) for t in anchorsArr]
    bpmCurve = _estimateRegimeTempoCurve(
        envMain=envBeat,
        envBass=envBass,
        regimeStartSec=rStart,
        regimeEndSec=rEnd,
        clusterRateHz=rRate,
        clusters=clusters,
        fps=fps,
        bpmMin=bpmMin,
        bpmMax=bpmMax,
        envHarm=envHarm,
    )
    if rRate < 2.2:
        return _trackBeatsTimeVaryingDp(
            envBeat, bpmCurve, rStart, rEnd, clusters, fps=fps, bpmMin=bpmMin, bpmMax=bpmMax
        )
    useFastLock = (rRate >= 4.5) and bool(clusters)
    phaseM = _estimateFastRegimeBarPhase(envDownbeat, bpmCurve, rStart, rEnd, fps) if useFastLock else 4
    trackEnv = (0.68 * envBass + 0.32 * envBeat) if rRate >= 4.5 else envBeat
    return _trackBeatsTimeVaryingDp(
        env=trackEnv,
        bpmCurve=bpmCurve,
        regimeStartSec=rStart,
        regimeEndSec=rEnd,
        clusters=clusters,
        fps=fps,
        tightness=28.0 if useFastLock else 18.0,
        downbeatEnv=envDownbeat if useFastLock else None,
        enablePhaseLock=useFastLock,
        downbeatWeight=0.85,
        bpmMin=bpmMin,
        bpmMax=bpmMax,
        beatsPerBar=phaseM,
    )


def _repairBoundaryPhaseSlip(
    allBeats: list[float],
    newT0: float,
    floorIdx: int,
    clusters: list[tuple[float, list]] | None = None,
) -> None:
    """Repair an isolated early beat contraction that leaves a compensating final stretch at a regime cliff."""
    segLen = len(allBeats) - floorIdx
    if segLen < 6:
        return
    refSlice = allBeats[max(floorIdx, len(allBeats) - 14) :]
    refDiffs = np.diff(np.asarray(refSlice, dtype=np.float64))
    posRef = refDiffs[refDiffs > 0.05]
    if posRef.size < 4:
        return
    medDt = float(np.median(posRef))
    if (newT0 - allBeats[-1]) <= 1.22 * medDt:
        return
    cTimes = np.asarray(sorted(float(c[0]) for c in clusters), dtype=np.float64) if clusters else None
    maxBack = min(5, segLen - 1)
    for k in range(1, maxBack + 1):
        s = len(allBeats) - k
        if (allBeats[s] - allBeats[s - 1]) >= 0.82 * medDt:
            continue
        nSteps = k + 1
        avgStep = (newT0 - allBeats[s - 1]) / float(nSteps)
        if not (0.92 * medDt <= avgStep <= 1.08 * medDt):
            continue
        anchorT = allBeats[s - 1]
        for j in range(k):
            tEst = anchorT + (j + 1) * avgStep
            if cTimes is not None and cTimes.size > 0:
                idx = int(np.searchsorted(cTimes, tEst))
                bestT = tEst
                bestD = 0.040
                for ci in (idx - 1, idx):
                    if 0 <= ci < cTimes.size and abs(float(cTimes[ci]) - tEst) < bestD:
                        bestD = abs(float(cTimes[ci]) - tEst)
                        bestT = float(cTimes[ci])
                tEst = bestT
            allBeats[s + j] = round(tEst, 4)
        return


def _alignRegimeBoundaryBeats(
    allBeats: list[float],
    newT0: float,
    envBeat: np.ndarray,
    fps: int,
    beatsPerBar: int = 4,
    prevBoundaryIdx: int = 0,
    clusters: list[tuple[float, list]] | None = None,
) -> None:
    floorIdx = max(0, min(prevBoundaryIdx, len(allBeats)))
    if (len(allBeats) - floorIdx) >= 2:
        segDiffs = np.diff(allBeats[max(floorIdx, len(allBeats) - 6) :])
    else:
        segDiffs = np.empty(0)
    posDiffs = segDiffs[segDiffs > 0.05] if segDiffs.size > 0 else np.empty(0)
    minGap = min(0.25, 0.55 * float(np.median(posDiffs))) if posDiffs.size > 0 else 0.25
    while len(allBeats) > floorIdx and (newT0 - allBeats[-1]) < minGap:
        allBeats.pop()
    segLen = len(allBeats) - floorIdx
    if beatsPerBar < 2 or segLen < beatsPerBar + 1:
        _repairBoundaryPhaseSlip(allBeats, newT0, floorIdx, clusters=clusters)
        return
    rem = segLen % beatsPerBar
    if rem == beatsPerBar - 1:
        tailDiffs = np.diff(allBeats[-min(segLen, beatsPerBar) :])
        if tailDiffs.size > 0 and (newT0 - allBeats[-1]) >= 1.35 * float(np.median(tailDiffs)):
            allBeats.append(0.5 * (allBeats[-1] + newT0))
    elif rem == 1 or (beatsPerBar == 4 and rem == 2):
        searchStart = max(floorIdx + 1, len(allBeats) - beatsPerBar - 2)
        if len(allBeats) - searchStart >= rem:
            def _bE(bi: int) -> float:
                idx = int(round(allBeats[bi] * fps))
                lo = max(0, idx - 4)
                hi = min(len(envBeat), idx + 5)
                return float(np.max(envBeat[lo:hi])) if (0 <= idx < len(envBeat) and hi > lo) else 0.0

            ranked = sorted(range(searchStart, len(allBeats)), key=lambda bi: (_bE(bi), -bi))
            medE = float(np.median([_bE(bi) for bi in range(searchStart, len(allBeats))]))
            if rem == 1:
                toPop = ranked[:1]
            else:
                toPop = [bi for bi in ranked[:rem] if medE <= 1e-6 or _bE(bi) < 0.45 * medE]
            for bi in sorted(toPop, reverse=True):
                allBeats.pop(bi)
    _repairBoundaryPhaseSlip(allBeats, newT0, floorIdx, clusters=clusters)


def _extendTailBeatsToMusicalEnd(
    allBeats: list[float],
    musicalNotes: list[NoteEvent],
    durationSec: float,
) -> None:
    diffs = np.diff(allBeats[-min(6, len(allBeats)) :])
    posDiffs = diffs[np.isfinite(diffs) & (diffs > 0.05)]
    lastDt = max(0.25, min(1.5, float(np.median(posDiffs)))) if posDiffs.size > 0 else 0.6
    musicalEndSec = min(durationSec, max(n.offsetSec for n in musicalNotes)) if musicalNotes else durationSec
    if not math.isfinite(musicalEndSec):
        musicalEndSec = durationSec
    extraEst = int(math.ceil(max(0.0, musicalEndSec - allBeats[-1]) / lastDt)) + 2
    maxBeats = len(allBeats) + max(16, extraEst)
    while allBeats[-1] < musicalEndSec - 1e-6 and len(allBeats) < maxBeats:
        allBeats.append(allBeats[-1] + lastDt)


def trackDynamicBeatsAndTempo(
    audio: np.ndarray,
    sampleRate: int = 44100,
    notes: list[NoteEvent] | None = None,
    bpmMin: float = 36.0,
    bpmMax: float = 252.0,
    trimTailGlitches: bool = True,
    styleMeterLogPriors: dict[tuple[int, int], float] | None = None,
) -> DynamicBeatResult:
    """Hybrid Symbolic + Acoustic Dynamic Beat, Downbeat & Multi-Tempo Tracker."""
    if isinstance(sampleRate, bool) or not isinstance(sampleRate, (int, np.integer)) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be a positive int, got {sampleRate!r}")
    mono = _sanitizeAudioMono(audio)
    sr = int(sampleRate)
    if bpmMin <= 0.0 or bpmMin >= bpmMax or not (math.isfinite(bpmMin) and math.isfinite(bpmMax)):
        raise ValueError(f"Expected finite 0 < bpmMin < bpmMax, got ({bpmMin}, {bpmMax})")

    if notes:
        cleanNotes = _trimTailApplauseGlitches(notes, strictGap=True) if trimTailGlitches else list(notes)
    else:
        cleanNotes = None
    audioDur = len(mono) / float(sr) if len(mono) else 0.0
    notesDur = max((n.offsetSec for n in cleanNotes), default=0.0) if cleanNotes else 0.0
    durationSec = max(audioDur, notesDur)
    if not math.isfinite(durationSec) or durationSec < 1.0:
        return DynamicBeatResult(
            beatTimesSec=[0.0],
            downbeatBeatIndices=[0],
            timeSigNum=4,
            timeSigDen=4,
            globalTempoBpm=100.0,
            tempoChanges=[TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=100.0)],
            tempoCurves=[],
            regimeBoundariesSec=[],
        )

    fps = 100
    envBeat, envBass, envDeepBass, audioEnv, clusters = _buildHybridEnvelopes(
        audio=mono, sampleRate=sr, notes=cleanNotes, fps=fps
    )
    envHarm = _buildHarmonicChangeEnvelope(audio=mono, sampleRate=sr, nFrames=len(envBeat), fps=fps)
    envDownbeat = 0.55 * envDeepBass + 0.45 * envHarm
    regimes = _detectMacroRegimes(durationSec, clusters, audioEnv, fps=fps)

    allBeats: list[float] = []
    regimeBoundaryBeats: list[int] = []
    regimeBoundariesSec: list[float] = []
    for rIdx, (rStart, rEnd, rRate) in enumerate(regimes):
        rBeats = _trackSingleRegimeBeats(
            rStart, rEnd, rRate, envBeat, envBass, envHarm, envDownbeat, clusters, fps, bpmMin, bpmMax,
            isFinalRegime=(rIdx == len(regimes) - 1),
        )
        if not rBeats:
            continue
        if rIdx > 0 and allBeats:
            prevBIdx = regimeBoundaryBeats[-1] if regimeBoundaryBeats else 0
            preStep = 4
            prevLen = len(allBeats) - prevBIdx
            meterKw = {"styleMeterLogPriors": styleMeterLogPriors} if styleMeterLogPriors else {}
            if prevLen >= 24:
                preTsNum, _, preDbs, _ = alignMeterPerRegimeAndDownbeats(
                    allBeats[prevBIdx:], envBass, mono, sr, [], fps=fps, **meterKw,
                )
                preStep = _resolveDownbeatStepPeriod(preTsNum, preDbs)
            elif len(rBeats) >= 16:
                # Short opening/transition regime (<24 beats): infer meter from main regime so e.g. 15 beats != false 3/4.
                nxtTsNum, _, nxtDbs, _ = alignMeterPerRegimeAndDownbeats(
                    rBeats, envBass, mono, sr, [], fps=fps, **meterKw,
                )
                preStep = _resolveDownbeatStepPeriod(nxtTsNum, nxtDbs)
            elif prevLen >= 8:
                preTsNum, _, preDbs, _ = alignMeterPerRegimeAndDownbeats(
                    allBeats[prevBIdx:], envBass, mono, sr, [], fps=fps, **meterKw,
                )
                preStep = _resolveDownbeatStepPeriod(preTsNum, preDbs)
            _alignRegimeBoundaryBeats(
                allBeats, rBeats[0], envBeat, fps, beatsPerBar=preStep, prevBoundaryIdx=prevBIdx, clusters=clusters
            )
            if len(allBeats) > prevBIdx:
                regimeBoundaryBeats.append(len(allBeats))
                regimeBoundariesSec.append(round(rBeats[0], 4))
        allBeats.extend(rBeats)

    if len(allBeats) < 2:
        allBeats = list(np.arange(0.0, durationSec, 0.6))
        regimeBoundaryBeats = []
        regimeBoundariesSec = []
    else:
        allBeats, regimeBoundaryBeats = disambiguateHalfTimeBeats(
            allBeats, clusters, regimeBoundaryBeats, bpmMax=bpmMax
        )
        allBeats, regimeBoundaryBeats = disambiguateOverSubdividedBeats(
            allBeats, clusters, regimeBoundaryBeats, envDeepBass, envBass, envHarm, fps=fps, bpmMin=bpmMin
        )
        regimeBoundariesSec = [round(float(allBeats[rb]), 4) for rb in regimeBoundaryBeats if 0 < rb < len(allBeats)]

    _extendTailBeatsToMusicalEnd(allBeats, list(cleanNotes or []), durationSec)
    meterKwFinal = {"styleMeterLogPriors": styleMeterLogPriors} if styleMeterLogPriors else {}
    tsNum, tsDen, downbeats, timeSigChanges = alignMeterPerRegimeAndDownbeats(
        allBeats, envBass, mono, sr, regimeBoundaryBeats, fps=fps, **meterKwFinal,
    )
    stepPeriod = _resolveDownbeatStepPeriod(tsNum, downbeats)
    downbeats = detectAnacrusisPickupDownbeats(
        allBeats, downbeats, regimeBoundaryBeats, envDeepBass, envBass, envHarm, stepPeriod, fps=fps
    )
    allBeats, downbeats, regimeBoundaryBeats = shiftBeatsForPickupWithMedianDt(
        allBeats, downbeats, regimeBoundaryBeats, stepPeriod
    )
    if timeSigChanges and allBeats:
        mStarts = canonicalMeasureStartBeats(len(allBeats), downbeats, stepPeriod)
        mStartTimes = [float(allBeats[min(len(allBeats) - 1, b)]) for b in mStarts]
        alignedChanges: list[TimeSigChangeEvent] = []
        for tc in timeSigChanges:
            bestM = min(range(len(mStartTimes)), key=lambda i: abs(mStartTimes[i] - float(tc.timeSec)))
            if bestM >= 1:
                alignedChanges.append(tc.model_copy(update={"measureNumber": bestM + 1}))
        timeSigChanges = alignedChanges
    regimeBoundaryBeats = [rb for rb in regimeBoundaryBeats if 0 < rb < len(allBeats)]
    globalBpm, tempoChanges, tempoCurves = _buildPiecewiseTempoMap(
        allBeats, tsNum, regimeBoundaryBeats, downbeats=downbeats, timeSigDen=tsDen, timeSigChanges=timeSigChanges
    )
    return DynamicBeatResult(
        beatTimesSec=[round(float(t), 4) for t in allBeats],
        downbeatBeatIndices=downbeats,
        timeSigNum=tsNum,
        timeSigDen=tsDen,
        globalTempoBpm=globalBpm,
        tempoChanges=tempoChanges,
        tempoCurves=tempoCurves,
        regimeBoundariesSec=regimeBoundariesSec,
        timeSigChanges=timeSigChanges,
    )


_BEAT_GRID_CACHE: dict[int, tuple[object, list[float] | None, list[float]]] = {}
_MAX_BEAT_GRID_CACHE = 32


def _sanitizeBeatGridCached(beatTimesSec: list[float] | None) -> list[float]:
    if beatTimesSec is None or len(beatTimesSec) < 2:
        return []
    entry = _BEAT_GRID_CACHE.get(id(beatTimesSec))
    if entry is not None and entry[0] is beatTimesSec and (entry[1] is None or beatTimesSec == entry[1]):
        return entry[2]
    bts = [float(b) for b in beatTimesSec if math.isfinite(float(b))]
    if len(bts) >= 2 and any(bts[i] > bts[i + 1] for i in range(len(bts) - 1)):
        bts.sort()
    if len(bts) >= 2 and isinstance(beatTimesSec, (list, tuple)):
        if len(_BEAT_GRID_CACHE) >= _MAX_BEAT_GRID_CACHE:
            _BEAT_GRID_CACHE.pop(next(iter(_BEAT_GRID_CACHE)), None)
        snapshot = list(beatTimesSec) if isinstance(beatTimesSec, list) else None
        _BEAT_GRID_CACHE[id(beatTimesSec)] = (beatTimesSec, snapshot, bts)
    return bts


def _medianPositiveInterval(bts: list[float], startIdx: int, endIdx: int, fallbackDt: float) -> float:
    pos = [bts[k + 1] - bts[k] for k in range(startIdx, endIdx) if (bts[k + 1] - bts[k]) > 1e-5]
    return max(0.15, float(np.median(pos))) if pos else max(0.15, fallbackDt)


def mapTimeToFractionalBeat(timeSec: float, beatTimesSec: list[float], fallbackTempoBpm: float = 100.0) -> float:
    tF = float(timeSec)
    if not math.isfinite(tF):
        return 0.0
    fb = float(fallbackTempoBpm)
    secPerBeat = 60.0 / max(20.0, fb if (math.isfinite(fb) and fb > 0.0) else 100.0)
    bts = _sanitizeBeatGridCached(beatTimesSec)
    if len(bts) < 2:
        return max(0.0, tF / secPerBeat)
    if tF < bts[0]:
        return (tF - bts[0]) / _medianPositiveInterval(bts, 0, min(4, len(bts) - 1), secPerBeat)
    if tF == bts[0]:
        return 0.0
    if tF >= bts[-1]:
        tailDt = _medianPositiveInterval(bts, max(0, len(bts) - 5), len(bts) - 1, secPerBeat)
        return float(len(bts) - 1) + (tF - bts[-1]) / tailDt
    lo = bisect_right(bts, tF) - 1
    span = bts[lo + 1] - bts[lo]
    if span <= 1e-9:
        return float(lo)
    return float(lo) + float(np.clip((tF - bts[lo]) / span, 0.0, 1.0))
