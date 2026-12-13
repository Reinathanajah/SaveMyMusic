from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.Schema import NoteEvent, TempoChangeEvent, TempoCurveEvent
from engine.structure.BeatDPTracker import _trackBeatsTimeVaryingDp  # noqa: F401
from engine.structure.MeterTempoMap import (  # noqa: F401
    _alignFinalCadenceAllargando,
    _alignMeterAndDownbeats,
    _buildPiecewiseTempoMap,
)
from engine.structure.OnsetEnvelopes import (  # noqa: F401
    _buildHarmonicChangeEnvelope,
    _buildHybridEnvelopes,
    _clusterNoteOnsets,
    _coalesceSparseBeatAnchors,
    _detectMacroRegimes,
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


def _findTailCutPoint(orderedN: list[NoteEvent], tailCut: int, strictGap: bool) -> int | None:
    kBack = max(1, tailCut - (8 if strictGap else 3))
    for idxG in range(tailCut - 1, kBack - 1, -1):
        prevEnd = max(n.offsetSec for n in orderedN[:idxG]) if strictGap else orderedN[idxG - 1].offsetSec
        gap = orderedN[idxG].onsetSec - prevEnd
        tailSeg = orderedN[idxG:tailCut]
        shortTail = len(tailSeg) <= 3 and all((t.offsetSec - t.onsetSec) <= 0.14 for t in tailSeg)
        if (strictGap and gap >= 3.5 and prevEnd >= 25.0) or (gap >= 2.2 and shortTail):
            return idxG
    return None


def _trimTailApplauseGlitches(notes: list[NoteEvent] | None, strictGap: bool = False) -> list[NoteEvent]:
    """Trim isolated post-piece concert applause / chair-noise glitches at the tail."""
    if not notes:
        return []
    orderedN = sorted(notes, key=lambda n: n.onsetSec)
    if len(orderedN) < 20:
        return orderedN
    tailCut = len(orderedN)
    while tailCut > 10:
        nxt = _findTailCutPoint(orderedN, tailCut, strictGap)
        if nxt is None:
            break
        tailCut = nxt
    return orderedN[:tailCut]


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
) -> list[float]:
    bpmCurve = _estimateRegimeTempoCurve(
        envMain=envBeat, envBass=envBass, regimeStartSec=rStart, regimeEndSec=rEnd,
        clusterRateHz=rRate, clusters=clusters, fps=fps, bpmMin=bpmMin, bpmMax=bpmMax, envHarm=envHarm,
    )
    if rRate < 2.2 and clusters:
        segCl = [c for c in clusters if rStart - 0.05 <= c[0] < rEnd - 0.05]
        if len(segCl) >= 4:
            anchorsArr, _ = _coalesceSparseBeatAnchors(np.array([c[0] for c in segCl], dtype=np.float64))
            if len(anchorsArr) >= 4:
                return [float(t) for t in anchorsArr]
        return _trackBeatsTimeVaryingDp(envBeat, bpmCurve, rStart, rEnd, clusters, fps=fps)

    useFastLock = (rRate >= 4.5) and bool(clusters)
    trackEnv = (0.68 * envBass + 0.32 * envBeat) if rRate >= 4.5 else envBeat
    return _trackBeatsTimeVaryingDp(
        env=trackEnv, bpmCurve=bpmCurve, regimeStartSec=rStart, regimeEndSec=rEnd,
        clusters=clusters, fps=fps, tightness=28.0 if useFastLock else 18.0,
        downbeatEnv=envDownbeat if useFastLock else None, enablePhaseLock=useFastLock, downbeatWeight=0.85,
    )


def _alignRegimeBoundaryBeats(
    allBeats: list[float],
    newT0: float,
    envBeat: np.ndarray,
    fps: int,
) -> None:
    while allBeats and (newT0 - allBeats[-1]) < 0.25:
        allBeats.pop()
    if len(allBeats) < 7:
        return
    rem = len(allBeats) % 4
    if rem == 3 and (newT0 - allBeats[-1]) >= 1.35 * float(np.median(np.diff(allBeats[-4:]))):
        allBeats.append(0.5 * (allBeats[-1] + newT0))
    elif rem == 1 and len(allBeats) >= 5:
        def _beatEnergy(bi: int) -> float:
            idx = int(round(allBeats[bi] * fps))
            if idx >= len(envBeat):
                return 0.0
            return float(np.max(envBeat[max(0, idx - 4) : min(len(envBeat), idx + 5)]))

        allBeats.pop(min(range(1, len(allBeats)), key=_beatEnergy))


def _shiftBeatsForPickupDownbeat(
    allBeats: list[float],
    downbeats: list[int],
    regimeBoundaryBeats: list[int],
    tsNum: int,
) -> tuple[list[float], list[int], list[int]]:
    firstDb = downbeats[0] if downbeats else 0
    if not (0 < firstDb < tsNum and firstDb in (1, tsNum - 1) and len(allBeats) >= 4):
        return allBeats, downbeats, regimeBoundaryBeats
    dt0 = max(0.3, min(1.5, allBeats[1] - allBeats[0]))
    leadNeeded = tsNum - firstDb
    if allBeats[0] > leadNeeded * dt0 + 0.05:
        leadBeats = [max(0.0, allBeats[0] - (leadNeeded - k) * dt0) for k in range(leadNeeded)]
        allBeats = leadBeats + allBeats
        regimeBoundaryBeats = [rb + leadNeeded for rb in regimeBoundaryBeats]
    return allBeats, list(range(0, len(allBeats), tsNum)), regimeBoundaryBeats


def trackDynamicBeatsAndTempo(
    audio: np.ndarray,
    sampleRate: int = 44100,
    notes: list[NoteEvent] | None = None,
    bpmMin: float = 36.0,
    bpmMax: float = 220.0,
) -> DynamicBeatResult:
    """Gate 2 Hybrid Symbolic + Acoustic Dynamic Beat, Downbeat & Multi-Tempo Tracker."""
    durationSec = len(audio) / float(sampleRate) if len(audio) else 0.0
    if notes:
        durationSec = max(durationSec, max(n.offsetSec for n in notes))
    if durationSec < 1.0:
        return DynamicBeatResult(
            beatTimesSec=[0.0], downbeatBeatIndices=[0], timeSigNum=4, timeSigDen=4,
            globalTempoBpm=100.0, tempoChanges=[TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=100.0)],
            tempoCurves=[], regimeBoundariesSec=[],
        )

    cleanNotes = _trimTailApplauseGlitches(notes, strictGap=False) if notes else None
    fps = 100
    envBeat, envBass, envDeepBass, audioEnv, clusters = _buildHybridEnvelopes(
        audio=audio, sampleRate=sampleRate, notes=cleanNotes, fps=fps
    )
    envHarm = _buildHarmonicChangeEnvelope(audio=audio, sampleRate=sampleRate, nFrames=len(envBeat), fps=fps)
    envDownbeat = 0.55 * envDeepBass + 0.45 * envHarm
    regimes = _detectMacroRegimes(durationSec, clusters, audioEnv, fps=fps)

    allBeats: list[float] = []
    regimeBoundaryBeats: list[int] = []
    regimeBoundariesSec: list[float] = []
    for rIdx, (rStart, rEnd, rRate) in enumerate(regimes):
        rBeats = _trackSingleRegimeBeats(
            rStart, rEnd, rRate, envBeat, envBass, envHarm, envDownbeat, clusters, fps, bpmMin, bpmMax
        )
        if not rBeats:
            continue
        if rIdx > 0 and allBeats:
            _alignRegimeBoundaryBeats(allBeats, rBeats[0], envBeat, fps)
            regimeBoundaryBeats.append(len(allBeats))
            regimeBoundariesSec.append(round(rBeats[0], 4))
        allBeats.extend(rBeats)

    if len(allBeats) < 2:
        allBeats = list(np.arange(0.0, durationSec, 0.6))

    lastDt = max(0.25, min(1.5, float(np.median(np.diff(allBeats[-min(6, len(allBeats)) :])))))
    musicalNotes = _trimTailApplauseGlitches(cleanNotes, strictGap=True)
    musicalEndSec = min(durationSec, max(n.onsetSec for n in musicalNotes) + 0.45 * lastDt) if musicalNotes else durationSec
    while allBeats[-1] < musicalEndSec:
        allBeats.append(allBeats[-1] + lastDt)

    tsNum, tsDen, downbeats = _alignMeterAndDownbeats(
        beatTimes=allBeats, envBass=envBass, audio=audio,
        sampleRate=sampleRate, regimeBoundaryBeats=regimeBoundaryBeats, fps=fps,
    )
    allBeats, downbeats, regimeBoundaryBeats = _shiftBeatsForPickupDownbeat(
        allBeats, downbeats, regimeBoundaryBeats, tsNum
    )
    allBeats, downbeats = _alignFinalCadenceAllargando(allBeats, downbeats, tsNum, musicalNotes)
    globalBpm, tempoChanges, tempoCurves = _buildPiecewiseTempoMap(allBeats, tsNum, regimeBoundaryBeats)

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


def mapTimeToFractionalBeat(
    timeSec: float,
    beatTimesSec: list[float],
    fallbackTempoBpm: float = 100.0,
) -> float:
    """Map any continuous audio timestamp `time_sec` into musical beat coordinates via piecewise linear interp."""
    if len(beatTimesSec) < 2:
        return max(0.0, float(timeSec) / (60.0 / max(20.0, float(fallbackTempoBpm))))
    bts = beatTimesSec
    if timeSec <= bts[0]:
        return 0.0
    if timeSec >= bts[-1]:
        return float(len(bts) - 1) + (timeSec - bts[-1]) / max(0.15, bts[-1] - bts[-2])
    lo, hi = 0, len(bts) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if bts[mid] <= timeSec:
            lo = mid
        else:
            hi = mid
    return float(lo) + float(np.clip((timeSec - bts[lo]) / max(1e-5, bts[lo + 1] - bts[lo]), 0.0, 1.0))
