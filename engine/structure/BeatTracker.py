from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math

import numpy as np

from engine.Schema import NoteEvent, TempoChangeEvent, TempoCurveEvent
from engine.structure.BeatDPTracker import _trackBeatsTimeVaryingDp  # noqa: F401
from engine.structure.ClosingCadenceAligner import detectBassReentryPhaseResets
from engine.structure.MeterTempoMap import (  # noqa: F401
    _alignFinalCadenceAllargando,
    _alignMeterAndDownbeats,
    _buildPiecewiseTempoMap,
    _resolveDownbeatStepPeriod,
)
from engine.structure.OnsetEnvelopes import (  # noqa: F401
    _buildHarmonicChangeEnvelope,
    _buildHybridEnvelopes,
    _coalesceSparseBeatAnchors,
    _detectMacroRegimes,
    _sanitizeAudioMono,
)
from engine.structure.PickupAndCadenzaHelpers import (
    detectAnacrusisPickupDownbeats,
    disambiguateHalfTimeBeats,
    shiftBeatsForPickupWithMedianDt,
)
from engine.structure.TempogramViterbi import _estimateRegimeTempoCurve  # noqa: F401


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

    def __post_init__(self) -> None:
        if self.timeSigNum <= 0 or self.timeSigDen <= 0:
            raise ValueError(f"Invalid time signature: {self.timeSigNum}/{self.timeSigDen}")
        if not math.isfinite(float(self.globalTempoBpm)) or float(self.globalTempoBpm) <= 0.0:
            raise ValueError(f"globalTempoBpm must be finite and > 0, got {self.globalTempoBpm!r}")


def _sanitizeBeatAudio(audio: np.ndarray, sampleRate: int) -> tuple[np.ndarray, int]:
    if isinstance(sampleRate, bool) or not isinstance(sampleRate, (int, np.integer)) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be a positive int, got {sampleRate!r}")
    return _sanitizeAudioMono(audio), int(sampleRate)


def _tailRecentMedIoi(orderedN: list[NoteEvent], idxG: int) -> float:
    lo = max(0, idxG - 48)
    iois = [
        orderedN[i].onsetSec - orderedN[i - 1].onsetSec
        for i in range(lo + 1, idxG)
        if (orderedN[i].onsetSec - orderedN[i - 1].onsetSec) > 0.025
    ]
    return float(np.clip(float(np.median(iois)), 0.04, 0.80)) if iois else 0.25


def _isRelativeApplauseGap(
    tailSeg: list[NoteEvent], maxDur: float, prevEnd: float, gap: float, orderedN: list[NoteEvent], idxG: int,
) -> bool:
    if len(tailSeg) > 2 or maxDur > 0.10 or prevEnd < 15.0:
        return False
    if len(tailSeg) == 2 and (tailSeg[1].onsetSec - tailSeg[0].offsetSec) < 0.45:
        return False
    return gap >= max(1.05, 8.0 * _tailRecentMedIoi(orderedN, idxG))


def _findTailCutPoint(
    orderedN: list[NoteEvent],
    prefixMaxEnd: list[float],
    tailCut: int,
    strictGap: bool,
) -> int | None:
    maxLookback = 32 if strictGap else 8
    kBack = max(10, tailCut - maxLookback)
    for idxG in range(tailCut - 1, kBack - 1, -1):
        prevEnd = prefixMaxEnd[idxG - 1]
        gap = orderedN[idxG].onsetSec - prevEnd
        tailSeg = orderedN[idxG:tailCut]
        maxDur = max((t.offsetSec - t.onsetSec) for t in tailSeg)
        shortTail = len(tailSeg) <= 3 and maxDur <= 0.14
        relGapOk = _isRelativeApplauseGap(tailSeg, maxDur, prevEnd, gap, orderedN, idxG)
        if (gap >= 2.2 and shortTail) or relGapOk or (strictGap and gap >= 3.5 and prevEnd >= 25.0 and maxDur <= 0.22):
            return idxG
    return None


def _trimTailApplauseGlitches(notes: list[NoteEvent] | None, strictGap: bool = False) -> list[NoteEvent]:
    """Deterministic O(N) tail applause / chair-noise trimmer that preserves sustained pedals and fermata codas."""
    if not notes:
        return []
    finiteN = [
        n for n in notes
        if (not getattr(n, "isAdvisoryRedNote", False))
        and math.isfinite(n.onsetSec)
        and math.isfinite(n.offsetSec)
        and n.onsetSec >= 0.0
    ]
    orderedN = sorted(finiteN, key=lambda n: (n.onsetSec, n.midiPitch, n.offsetSec))
    if len(orderedN) < 20:
        return orderedN
    prefixMaxEnd: list[float] = []
    runMax = 0.0
    for n in orderedN:
        if n.offsetSec > runMax:
            runMax = n.offsetSec
        prefixMaxEnd.append(runMax)

    tailCut = len(orderedN)
    while tailCut > 10:
        nxt = _findTailCutPoint(orderedN, prefixMaxEnd, tailCut, strictGap)
        if nxt is None:
            break
        tailCut = nxt
    return orderedN[:tailCut]


def _estimateFastRegimeBarPhase(
    envDownbeat: np.ndarray,
    bpmCurve: np.ndarray,
    rStart: float,
    rEnd: float,
    fps: int,
) -> int:
    i0, i1 = max(0, int(round(rStart * fps))), min(len(envDownbeat), int(round(rEnd * fps)))
    ac = _unbiasedEnvAutocorr(envDownbeat[i0:i1]) if (i1 - i0) >= 64 else None
    if ac is None or len(bpmCurve) == 0:
        return 4
    tauF = 60.0 * float(fps) / max(30.0, float(np.median(bpmCurve)))
    n = len(ac)
    scores: dict[int, float] = {}
    for m in (2, 3, 4):
        c1, c2 = int(round(m * tauF)), int(round(2 * m * tauF))
        rad = max(2, int(round(0.18 * tauF)))
        p1 = float(np.max(ac[max(1, c1 - rad) : min(n, c1 + rad + 1)])) if (c1 + 1 < n) else 0.0
        p2 = float(np.max(ac[max(1, c2 - rad) : min(n, c2 + rad + 1)])) if (c2 + 1 < n) else p1
        scores[m] = 0.70 * p1 + 0.30 * p2
    if scores[3] > max(0.22, scores[4] + 0.12):
        return 3
    if scores[2] > max(0.25, scores[4] + 0.14) and scores[2] > scores[3] + 0.08:
        return 2
    return 4


def _tryTrackSparseClusterBeats(
    rStart: float, rEnd: float, clusters: list[tuple[float, list[NoteEvent]]], isFinalRegime: bool,
) -> list[float] | None:
    hiBound = rEnd + 1e-6 if isFinalRegime else (rEnd - 0.05)
    segCl = [c for c in clusters if rStart - 0.05 <= c[0] < hiBound]
    if len(segCl) < 4:
        return None
    anchorsArr, _ = _coalesceSparseBeatAnchors(np.array([c[0] for c in segCl], dtype=np.float64))
    return [float(t) for t in anchorsArr] if len(anchorsArr) >= 4 else None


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
        sparseBeats = _tryTrackSparseClusterBeats(rStart, rEnd, clusters, isFinalRegime)
        if sparseBeats is not None:
            return sparseBeats

    bpmCurve = _estimateRegimeTempoCurve(
        envMain=envBeat, envBass=envBass, regimeStartSec=rStart, regimeEndSec=rEnd,
        clusterRateHz=rRate, clusters=clusters, fps=fps, bpmMin=bpmMin, bpmMax=bpmMax, envHarm=envHarm,
    )
    if rRate < 2.2:
        return _trackBeatsTimeVaryingDp(envBeat, bpmCurve, rStart, rEnd, clusters, fps=fps, bpmMin=bpmMin, bpmMax=bpmMax)

    useFastLock = (rRate >= 4.5) and bool(clusters)
    phaseM = _estimateFastRegimeBarPhase(envDownbeat, bpmCurve, rStart, rEnd, fps) if useFastLock else 4
    trackEnv = (0.68 * envBass + 0.32 * envBeat) if rRate >= 4.5 else envBeat
    return _trackBeatsTimeVaryingDp(
        env=trackEnv, bpmCurve=bpmCurve, regimeStartSec=rStart, regimeEndSec=rEnd,
        clusters=clusters, fps=fps, tightness=28.0 if useFastLock else 18.0,
        downbeatEnv=envDownbeat if useFastLock else None, enablePhaseLock=useFastLock, downbeatWeight=0.85,
        bpmMin=bpmMin, bpmMax=bpmMax, beatsPerBar=phaseM,
    )


def _popWeakTailBeats(
    allBeats: list[float], floorIdx: int, beatsPerBar: int, nPop: int, envBeat: np.ndarray, fps: int,
) -> None:
    searchStart = max(floorIdx + 1, len(allBeats) - beatsPerBar - 2)
    if len(allBeats) - searchStart < nPop:
        return

    def _beatEnergy(bi: int) -> float:
        idx = int(round(allBeats[bi] * fps))
        if idx < 0 or idx >= len(envBeat):
            return 0.0
        lo, hi = max(0, idx - 4), min(len(envBeat), idx + 5)
        return float(np.max(envBeat[lo:hi])) if hi > lo else 0.0

    ranked = sorted(range(searchStart, len(allBeats)), key=lambda bi: (_beatEnergy(bi), -bi))
    medEnergy = float(np.median([_beatEnergy(bi) for bi in range(searchStart, len(allBeats))]))
    toPop = ranked[:1] if nPop == 1 else [bi for bi in ranked[:nPop] if medEnergy <= 1e-6 or _beatEnergy(bi) < 0.45 * medEnergy]
    for bi in sorted(toPop, reverse=True):
        allBeats.pop(bi)


def _alignRegimeBoundaryBeats(
    allBeats: list[float], newT0: float, envBeat: np.ndarray, fps: int,
    beatsPerBar: int = 4, prevBoundaryIdx: int = 0,
) -> None:
    floorIdx = max(0, min(prevBoundaryIdx, len(allBeats)))
    segDiffs = np.diff(allBeats[max(floorIdx, len(allBeats) - 6) :]) if (len(allBeats) - floorIdx) >= 2 else np.empty(0)
    posDiffs = segDiffs[segDiffs > 0.05] if segDiffs.size > 0 else np.empty(0)
    minGap = min(0.25, 0.55 * float(np.median(posDiffs))) if posDiffs.size > 0 else 0.25
    while len(allBeats) > floorIdx and (newT0 - allBeats[-1]) < minGap:
        allBeats.pop()
    segLen = len(allBeats) - floorIdx
    if beatsPerBar < 2 or segLen < beatsPerBar + 1:
        return
    rem = segLen % beatsPerBar
    if rem == beatsPerBar - 1:
        tailDiffs = np.diff(allBeats[-min(segLen, beatsPerBar) :])
        if tailDiffs.size > 0 and (newT0 - allBeats[-1]) >= 1.35 * float(np.median(tailDiffs)):
            allBeats.append(0.5 * (allBeats[-1] + newT0))
    elif rem == 1 or (beatsPerBar == 4 and rem == 2):
        _popWeakTailBeats(allBeats, floorIdx, beatsPerBar, rem, envBeat, fps)


def _shiftBeatsForPickupDownbeat(
    allBeats: list[float], downbeats: list[int], regimeBoundaryBeats: list[int], tsNum: int,
) -> tuple[list[float], list[int], list[int]]:
    return shiftBeatsForPickupWithMedianDt(allBeats, downbeats, regimeBoundaryBeats, tsNum)


def _extendTailBeatsToMusicalEnd(
    allBeats: list[float], musicalNotes: list[NoteEvent], durationSec: float,
) -> None:
    diffs = np.diff(allBeats[-min(6, len(allBeats)) :])
    posDiffs = diffs[np.isfinite(diffs) & (diffs > 0.05)]
    lastDt = max(0.25, min(1.5, float(np.median(posDiffs)))) if posDiffs.size > 0 else 0.6
    musicalEndSec = min(durationSec, max(n.offsetSec for n in musicalNotes)) if musicalNotes else durationSec
    if not math.isfinite(musicalEndSec):
        musicalEndSec = durationSec
    maxBeats = len(allBeats) + max(16, int(math.ceil(max(0.0, musicalEndSec - allBeats[-1]) / lastDt)) + 2)
    while allBeats[-1] < musicalEndSec - 1e-6 and len(allBeats) < maxBeats:
        allBeats.append(allBeats[-1] + lastDt)


def _stitchRegimeBeats(
    regimes: list[tuple[float, float, float]],
    envBeat: np.ndarray,
    envBass: np.ndarray,
    envHarm: np.ndarray,
    envDownbeat: np.ndarray,
    clusters: list[tuple[float, list[NoteEvent]]],
    mono: np.ndarray,
    sr: int,
    fps: int,
    bpmMin: float,
    bpmMax: float,
) -> tuple[list[float], list[int], list[float]]:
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
            if len(allBeats) - prevBIdx >= 8:
                preTsNum, _, preDbs = _alignMeterAndDownbeats(
                    beatTimes=allBeats[prevBIdx:], envBass=envBass, audio=mono,
                    sampleRate=sr, regimeBoundaryBeats=[], fps=fps,
                )
                preStep = _resolveDownbeatStepPeriod(preTsNum, preDbs)
            _alignRegimeBoundaryBeats(allBeats, rBeats[0], envBeat, fps, beatsPerBar=preStep, prevBoundaryIdx=prevBIdx)
            if len(allBeats) > prevBIdx:
                regimeBoundaryBeats.append(len(allBeats))
                regimeBoundariesSec.append(round(rBeats[0], 4))
        allBeats.extend(rBeats)
    return allBeats, regimeBoundaryBeats, regimeBoundariesSec


def _unbiasedEnvAutocorr(sig: np.ndarray) -> np.ndarray | None:
    n = len(sig)
    if n < 32 or float(np.std(sig)) <= 1e-6:
        return None
    sm = np.convolve(np.asarray(sig, dtype=np.float64), np.array([0.25, 0.50, 0.25], dtype=np.float64), mode="same")
    x = sm - float(np.mean(sm))
    nFft = 1 << int(math.ceil(math.log2(2 * n)))
    spec = np.fft.rfft(x, n=nFft)
    acRaw = np.fft.irfft(spec * np.conj(spec), n=nFft)[:n]
    if acRaw[0] <= 1e-9:
        return None
    overlap = np.maximum(0.25 * n, n - np.arange(n, dtype=np.float64))
    return (acRaw / overlap) / (acRaw[0] / float(n))


def _findStrongestTatumLag(acBeat: np.ndarray, loLag: int, maxScan: int) -> float | None:
    bestL, bestPeak = -1, 0.25
    for lag in range(loLag + 1, maxScan):
        v = float(acBeat[lag])
        if v >= bestPeak and v >= float(acBeat[lag - 1]) and v >= float(acBeat[lag + 1]):
            bestPeak, bestL = v, lag
    if bestL < 0:
        return None
    denom = float(acBeat[bestL - 1] - 2.0 * acBeat[bestL] + acBeat[bestL + 1])
    frac = 0.5 * float(acBeat[bestL - 1] - acBeat[bestL + 1]) / denom if abs(denom) > 1e-9 else 0.0
    return float(bestL) + float(np.clip(frac, -0.5, 0.5))


def _detectAsymmetricSevenEightTatum(
    envBeat: np.ndarray,
    envBass: np.ndarray,
    fps: int,
) -> float | None:
    beatArr = np.asarray(envBeat, dtype=np.float64)
    sig = 0.55 * np.asarray(envBass, dtype=np.float64) + 0.45 * beatArr
    n = len(sig)
    loLag, hiLag = max(12, int(round(0.15 * fps))), int(round(0.38 * fps))
    maxScan = min(hiLag, n // 9)
    acBeat = _unbiasedEnvAutocorr(beatArr) if maxScan > loLag + 2 else None
    ac = _unbiasedEnvAutocorr(sig) if acBeat is not None else None
    exactL = _findStrongestTatumLag(acBeat, loLag, maxScan) if (acBeat is not None and ac is not None) else None
    if exactL is None or ac is None:
        return None

    def _peakNear(mult: int) -> float:
        c = int(round(mult * exactL))
        rad = max(2, mult // 3)
        return float(np.max(ac[max(1, c - rad) : min(n, c + rad + 1)])) if (c + 1 < n) else 0.0

    ac4, ac6, ac7, ac8 = _peakNear(4), _peakNear(6), _peakNear(7), _peakNear(8)
    if ac7 < 0.45 or ac7 < max(ac6, ac8) + 0.22 or ac4 > ac7 - 0.15:
        return None
    return exactL if ((int(round(14 * exactL)) + 1) >= n or _peakNear(14) >= 0.35) else None


def _trackSevenEightTatumBeats(
    tatumLag7: float, regime: tuple[float, float, float], envBeat: np.ndarray, envBass: np.ndarray,
    envDownbeat: np.ndarray, clusters: list[tuple[float, list[NoteEvent]]], fps: int,
    bpmMin: float, bpmMax: float,
) -> list[float]:
    tatumBpm = 60.0 * float(fps) / float(tatumLag7)
    rStart, rEnd, _ = regime
    bpmCurve7 = np.full(max(1, len(envBeat)), tatumBpm, dtype=np.float64)
    return _trackBeatsTimeVaryingDp(
        env=0.60 * envBeat + 0.40 * envBass, bpmCurve=bpmCurve7, regimeStartSec=rStart, regimeEndSec=rEnd,
        clusters=clusters, fps=fps, tightness=32.0, bpmMin=min(bpmMin, tatumBpm * 0.85),
        bpmMax=max(bpmMax, tatumBpm * 1.15), downbeatEnv=envDownbeat, enablePhaseLock=True,
        downbeatWeight=0.95, beatsPerBar=7,
    )


def _computeTrackDurationSec(mono: np.ndarray, sr: int, cleanNotes: list[NoteEvent] | None) -> float:
    durationSec = len(mono) / float(sr) if len(mono) else 0.0
    if cleanNotes:
        durationSec = max(durationSec, max(n.offsetSec for n in cleanNotes))
    return durationSec


def _emptyDynamicBeatResult() -> DynamicBeatResult:
    return DynamicBeatResult(
        beatTimesSec=[0.0], downbeatBeatIndices=[0], timeSigNum=4, timeSigDen=4,
        globalTempoBpm=100.0, tempoChanges=[TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=100.0)],
        tempoCurves=[], regimeBoundariesSec=[],
    )


def _trackInitialBeatsAndBoundaries(
    regimes: list[tuple[float, float, float]], envBeat: np.ndarray, envBass: np.ndarray,
    envHarm: np.ndarray, envDownbeat: np.ndarray, clusters: list[tuple[float, list[NoteEvent]]],
    mono: np.ndarray, sr: int, fps: int, bpmMin: float, bpmMax: float, durationSec: float,
) -> tuple[list[float], list[int], list[float]]:
    tatumLag7 = _detectAsymmetricSevenEightTatum(envBeat, envBass, fps) if len(regimes) == 1 else None
    if tatumLag7 is not None:
        allBeats = _trackSevenEightTatumBeats(tatumLag7, regimes[0], envBeat, envBass, envDownbeat, clusters, fps, bpmMin, bpmMax)
        rbb, rbs = [], []
    else:
        allBeats, rbb, rbs = _stitchRegimeBeats(
            regimes, envBeat, envBass, envHarm, envDownbeat, clusters, mono, sr, fps, bpmMin, bpmMax
        )
    if len(allBeats) < 2:
        return list(np.arange(0.0, durationSec, 0.6)), [], []
    if tatumLag7 is None:
        allBeats, rbb = disambiguateHalfTimeBeats(allBeats, clusters, rbb, bpmMax=bpmMax)
    return allBeats, rbb, rbs


def trackDynamicBeatsAndTempo(
    audio: np.ndarray,
    sampleRate: int = 44100,
    notes: list[NoteEvent] | None = None,
    bpmMin: float = 36.0,
    bpmMax: float = 252.0,
) -> DynamicBeatResult:
    """Gate 2 Hybrid Symbolic + Acoustic Dynamic Beat, Downbeat & Multi-Tempo Tracker."""
    mono, sr = _sanitizeBeatAudio(audio, sampleRate)
    if bpmMin <= 0.0 or bpmMin >= bpmMax or not (math.isfinite(bpmMin) and math.isfinite(bpmMax)):
        raise ValueError(f"Expected finite 0 < bpmMin < bpmMax, got ({bpmMin}, {bpmMax})")

    cleanNotes = _trimTailApplauseGlitches(notes, strictGap=True) if notes else None
    durationSec = _computeTrackDurationSec(mono, sr, cleanNotes)
    if not math.isfinite(durationSec) or durationSec < 1.0:
        return _emptyDynamicBeatResult()

    fps = 100
    envBeat, envBass, envDeepBass, audioEnv, clusters = _buildHybridEnvelopes(
        audio=mono, sampleRate=sr, notes=cleanNotes, fps=fps
    )
    envHarm = _buildHarmonicChangeEnvelope(audio=mono, sampleRate=sr, nFrames=len(envBeat), fps=fps)
    envDownbeat = 0.55 * envDeepBass + 0.45 * envHarm
    regimes = _detectMacroRegimes(durationSec, clusters, audioEnv, fps=fps)
    allBeats, regimeBoundaryBeats, regimeBoundariesSec = _trackInitialBeatsAndBoundaries(
        regimes, envBeat, envBass, envHarm, envDownbeat, clusters, mono, sr, fps, bpmMin, bpmMax, durationSec
    )

    musicalNotes = list(cleanNotes or [])
    _extendTailBeatsToMusicalEnd(allBeats, musicalNotes, durationSec)

    cadenzaResets = detectBassReentryPhaseResets(allBeats, envDeepBass, fps=fps)
    phaseResetBeats = sorted(set(regimeBoundaryBeats) | set(cadenzaResets))
    tsNum, tsDen, downbeats = _alignMeterAndDownbeats(
        beatTimes=allBeats, envBass=envBass, audio=mono,
        sampleRate=sr, regimeBoundaryBeats=phaseResetBeats, fps=fps,
    )
    stepPeriod = _resolveDownbeatStepPeriod(tsNum, downbeats)
    downbeats = detectAnacrusisPickupDownbeats(
        allBeats, downbeats, phaseResetBeats, envDeepBass, envBass, envHarm, stepPeriod, fps=fps,
    )
    allBeats, downbeats, regimeBoundaryBeats = _shiftBeatsForPickupDownbeat(
        allBeats, downbeats, regimeBoundaryBeats, stepPeriod
    )
    allBeats, downbeats = _alignFinalCadenceAllargando(allBeats, downbeats, stepPeriod, musicalNotes)
    regimeBoundaryBeats = [rb for rb in regimeBoundaryBeats if 0 < rb < len(allBeats)]
    globalBpm, tempoChanges, tempoCurves = _buildPiecewiseTempoMap(
        allBeats, tsNum, regimeBoundaryBeats, downbeats=downbeats, timeSigDen=tsDen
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
    )


_BEAT_GRID_CACHE: dict[int, tuple[object, list[float] | None, list[float]]] = {}
_MAX_BEAT_GRID_CACHE = 32


def _lookupCachedBeatGrid(beatTimesSec: list[float]) -> list[float] | None:
    entry = _BEAT_GRID_CACHE.get(id(beatTimesSec))
    if entry is None or entry[0] is not beatTimesSec:
        return None
    if entry[1] is None or beatTimesSec == entry[1]:
        return entry[2]
    return None


def _sanitizeBeatGridCached(beatTimesSec: list[float] | None) -> list[float]:
    if beatTimesSec is None or len(beatTimesSec) < 2:
        return []
    cached = _lookupCachedBeatGrid(beatTimesSec)
    if cached is not None:
        return cached
    bts = [float(b) for b in beatTimesSec if math.isfinite(float(b))]
    if len(bts) >= 2 and any(bts[i] > bts[i + 1] for i in range(len(bts) - 1)):
        bts.sort()
    if len(bts) >= 2 and isinstance(beatTimesSec, (list, tuple)):
        if len(_BEAT_GRID_CACHE) >= _MAX_BEAT_GRID_CACHE:
            _BEAT_GRID_CACHE.pop(next(iter(_BEAT_GRID_CACHE)), None)
        snap = list(beatTimesSec) if isinstance(beatTimesSec, list) else None
        _BEAT_GRID_CACHE[id(beatTimesSec)] = (beatTimesSec, snap, bts)
    return bts


def _medianPositiveInterval(bts: list[float], startIdx: int, endIdx: int, fallbackDt: float) -> float:
    pos = [bts[k + 1] - bts[k] for k in range(startIdx, endIdx) if (bts[k + 1] - bts[k]) > 1e-5]
    return max(0.15, float(np.median(pos))) if pos else max(0.15, fallbackDt)


def mapTimeToFractionalBeat(
    timeSec: float,
    beatTimesSec: list[float],
    fallbackTempoBpm: float = 100.0,
) -> float:
    """Map any continuous audio timestamp `timeSec` into musical beat coordinates via piecewise linear interp."""
    tF = float(timeSec)
    if not math.isfinite(tF):
        return 0.0
    fb = float(fallbackTempoBpm)
    secPerBeat = 60.0 / max(20.0, fb if (math.isfinite(fb) and fb > 0.0) else 100.0)

    bts = _sanitizeBeatGridCached(beatTimesSec)
    if len(bts) < 2:
        return max(0.0, tF / secPerBeat)

    if tF < bts[0]:
        dtStart = _medianPositiveInterval(bts, 0, min(4, len(bts) - 1), secPerBeat)
        return (tF - bts[0]) / dtStart
    if tF == bts[0]:
        return 0.0
    if tF >= bts[-1]:
        dtEnd = _medianPositiveInterval(bts, max(0, len(bts) - 5), len(bts) - 1, secPerBeat)
        return float(len(bts) - 1) + (tF - bts[-1]) / dtEnd

    lo = bisect_right(bts, tF) - 1
    span = bts[lo + 1] - bts[lo]
    if span <= 1e-9:
        return float(lo)
    return float(lo) + float(np.clip((tF - bts[lo]) / span, 0.0, 1.0))
