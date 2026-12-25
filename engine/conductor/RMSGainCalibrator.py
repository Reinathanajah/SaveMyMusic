from __future__ import annotations

import math

import numpy as np

from engine.conductor.RoutingPolicy import (
    MUSESOUNDS_1NOTE_DBFS,
    InstrumentArchetype,
    _MUSESOUNDS_DYN_ORDER,
    classifyInstrumentArchetype,
)
from engine.conductor.TempoWaveSmoother import (
    _estimateBeatEffectivePolyphony,
    _noteBarIndex,
    _printedRankBoundsForBeat,
    _smoothSegmentArray,
)
from engine.ingress.FFmpegLoader import alignAudioToLeadIn
from engine.Schema import CamelModel, CandidateNoteGraph, InstrumentationPreset
from engine.structure.BarGridSSOT import resolveBeatStepForMeter


class ClosedLoopRMSCalibrationReport(CamelModel):
    """Telemetry from Sprint 10 (`F25`) 1-Pass Closed-Loop MuseSounds Core Bar RMS Calibration."""

    beatsCalibrated: int = 0
    barsMeasured: int = 0
    headroomShiftDb: float = 0.0
    dynamicLevelsChanged: int = 0
    barRmsMaeDb: float = 0.0
    barRmsRmseDb: float = 0.0
    barRmsCorr: float = 0.0
    raw20msEnvCorr: float = 0.0
    introDiffDb: float = 0.0


def _toMonoFloat64(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            return np.zeros(0, dtype=np.float64)
        arr = np.mean(arr, axis=0) if arr.shape[0] <= arr.shape[1] else np.mean(arr, axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite audio sample (NaN/Inf)")
    return arr


def _rmsDb(seg: np.ndarray) -> float:
    arr = _toMonoFloat64(seg)
    if arr.size == 0:
        return -140.0
    return 20.0 * math.log10(max(1e-7, math.sqrt(float(np.mean(arr * arr)))))


def _segDb(arr: np.ndarray, t0: float, t1: float, sampleRate: int) -> float:
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    mono = _toMonoFloat64(arr)
    nS = len(mono)
    if nS == 0 or t1 <= t0 or t1 <= 0.0 or t0 >= float(nS) / float(sampleRate):
        return -140.0
    s0 = max(0, int(round(t0 * sampleRate)))
    s1 = min(nS, int(round(t1 * sampleRate)))
    if s1 <= s0:
        return -140.0
    return _rmsDb(mono[s0:s1])


def _safeCorr(x: np.ndarray, y: np.ndarray, minStd: float = 1e-8) -> float:
    xArr, yArr = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if not (np.all(np.isfinite(xArr)) and np.all(np.isfinite(yArr))):
        raise ValueError("Non-finite value in _safeCorr input")
    if len(xArr) < 2 or len(xArr) != len(yArr) or np.std(xArr) <= minStd or np.std(yArr) <= minStd:
        return 0.0
    c = float(np.corrcoef(xArr, yArr)[0, 1])
    return c if math.isfinite(c) else 0.0


def _compute20msFrameCorrs(a: np.ndarray, b: np.ndarray, sampleRate: int) -> tuple[float, float]:
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    aM, bM = _toMonoFloat64(a), _toMonoFloat64(b)
    n = min(len(aM), len(bM))
    hop = max(1, int(round(0.020 * sampleRate)))
    win = hop * 2
    if n < win:
        return 0.0, 0.0
    nFr = (n - win) // hop + 1
    if nFr < 4:
        return 0.0, 0.0
    nBlk = nFr + 1
    aBlk = aM[: nBlk * hop].reshape(nBlk, hop)
    bBlk = bM[: nBlk * hop].reshape(nBlk, hop)
    mA = np.mean(aBlk * aBlk, axis=1)
    mB = np.mean(bBlk * bBlk, axis=1)
    ra = np.sqrt(0.5 * (mA[:nFr] + mA[1 : nFr + 1]))
    rb = np.sqrt(0.5 * (mB[:nFr] + mB[1 : nFr + 1]))
    return _safeCorr(ra, rb), _safeCorr(20.0 * np.log10(np.maximum(ra, 1e-6)), 20.0 * np.log10(np.maximum(rb, 1e-6)))


def _unmeasurableMetrics() -> dict[str, float]:
    return {
        "bar_rms_mae_db": 99.0, "bar_rms_rmse_db": 99.0, "bar_rms_corr": 0.0, "bar_db_corr": 0.0,
        "raw_20ms_env_corr": 0.0, "raw_20ms_db_corr": 0.0, "intro_diff_db": 0.0, "bars_measured": 0.0,
    }


def _validateBeatTempos(beatTemposBpm: list[float]) -> None:
    for k, bpm in enumerate(beatTemposBpm):
        if isinstance(bpm, bool) or not math.isfinite(float(bpm)) or float(bpm) <= 0.0:
            raise ValueError(f"beatTemposBpm[{k}] must be finite and > 0, got {bpm!r}")


def _resolveCalibratorBeatsPerBar(graph: CandidateNoteGraph) -> int:
    spb = 60.0 / max(15.0, float(graph.tempoBpm))
    return max(
        1,
        int(round(resolveBeatStepForMeter(int(graph.timeSigNum), int(graph.timeSigDen), graph.beatTimesSec, spb, None))),
    )


def _measureBarRmsPairs(
    liveAudio: np.ndarray,
    aAligned: np.ndarray,
    bMatched: np.ndarray,
    beatTemposBpm: list[float],
    beatsPerBar: int,
    sampleRate: int,
    liveBeatTimesSec: list[float] | None,
) -> tuple[list[float], list[float]]:
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if beatsPerBar <= 0:
        raise ValueError(f"beatsPerBar must be > 0, got {beatsPerBar}")
    _validateBeatTempos(beatTemposBpm)
    n = len(bMatched)
    bpb = int(beatsPerBar)
    synStarts = [0.0]
    for bpm in beatTemposBpm:
        synStarts.append(synStarts[-1] + 60.0 / max(15.0, float(bpm)))
    nBars = max(1, len(beatTemposBpm) // bpb)
    useTrueLive = bool(liveBeatTimesSec and len(liveBeatTimesSec) >= len(beatTemposBpm))
    aOrig = _toMonoFloat64(liveAudio) if useTrueLive else aAligned

    barLa: list[float] = []
    barLb: list[float] = []
    for mI in range(nBars):
        bi0, bi1 = mI * bpb, min(len(synStarts) - 1, (mI + 1) * bpb)
        if bi0 >= len(synStarts) - 1 or bi1 <= bi0:
            break
        sb0 = max(0, min(n - 1, int(round(synStarts[bi0] * sampleRate))))
        sb1 = max(sb0 + 1, min(n, int(round(synStarts[bi1] * sampleRate))))
        if sb1 - sb0 < int(0.08 * sampleRate):
            continue
        if useTrueLive and liveBeatTimesSec is not None:
            lt0 = float(liveBeatTimesSec[bi0])
            lt1 = float(liveBeatTimesSec[bi1]) if bi1 < len(liveBeatTimesSec) else (lt0 + synStarts[bi1] - synStarts[bi0])
            laDb = _segDb(aOrig, lt0, lt1, sampleRate)
        else:
            laDb = _rmsDb(aOrig[sb0:sb1])
        lbDb = _rmsDb(bMatched[sb0:sb1])
        if laDb > -58.0 and lbDb > -58.0:
            barLa.append(laDb)
            barLb.append(lbDb)
    return barLa, barLb


def evaluateDryWavEnvelopeMetrics(
    liveAudio: np.ndarray,
    synAudio: np.ndarray,
    beatTemposBpm: list[float],
    beatsPerBar: int = 4,
    leadInSec: float = 0.0,
    sampleRate: int = 44100,
    liveBeatTimesSec: list[float] | None = None,
) -> dict[str, float]:
    """Measure exact time-locked acoustic envelope metrics on a real MuseScore 4.7.8 dry WAV."""
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if beatsPerBar <= 0:
        raise ValueError(f"beatsPerBar must be > 0, got {beatsPerBar}")
    _validateBeatTempos(beatTemposBpm)
    liveMono = _toMonoFloat64(liveAudio)
    synMono = _toMonoFloat64(synAudio)
    liveA = alignAudioToLeadIn(liveMono, sampleRate, leadInSec)
    n = min(len(liveA), len(synMono))
    if n < max(1024, int(0.5 * sampleRate)):
        return _unmeasurableMetrics()

    a = liveA[:n].astype(np.float64, copy=False)
    b = synMono[:n].astype(np.float64, copy=False)
    liveDb, synDb = _rmsDb(a), _rmsDb(b)
    if liveDb <= -58.0 or synDb <= -58.0:
        return _unmeasurableMetrics()
    rawEnv, rawDb = _compute20msFrameCorrs(a, b, sampleRate)

    bM = b * (10.0 ** ((liveDb - synDb) / 20.0))
    introN = min(n, int(round(20.0 * sampleRate)))
    introDiff = _rmsDb(bM[:introN]) - _rmsDb(a[:introN])

    barLa, barLb = _measureBarRmsPairs(
        liveMono, a, bM, beatTemposBpm, beatsPerBar, sampleRate, liveBeatTimesSec
    )
    if len(barLa) >= 2:
        laArr, lbArr = np.asarray(barLa, dtype=np.float64), np.asarray(barLb, dtype=np.float64)
        errs = (lbArr + float(np.median(laArr) - np.median(lbArr))) - laArr
        mae, rmse = float(np.mean(np.abs(errs))), float(np.sqrt(np.mean(errs * errs)))
        barDbCorr = _safeCorr(laArr, lbArr, minStd=1e-6)
        barLinCorr = _safeCorr(10.0 ** (laArr / 20.0), 10.0 ** (lbArr / 20.0))
    else:
        mae = rmse = 99.0
        barDbCorr = barLinCorr = 0.0

    return {
        "bar_rms_mae_db": round(mae, 3),
        "bar_rms_rmse_db": round(rmse, 3),
        "bar_rms_corr": round(barLinCorr, 4),
        "bar_db_corr": round(barDbCorr, 4),
        "raw_20ms_env_corr": round(rawEnv, 4),
        "raw_20ms_db_corr": round(rawDb, 4),
        "intro_diff_db": round(introDiff, 2),
        "bars_measured": float(len(barLa)),
    }


def _buildAlignedBeatSpans(
    graph: CandidateNoteGraph,
    nBeats: int,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    _validateBeatTempos(graph.beatTemposBpm[:nBeats])
    tCur = 0.0
    synSpans: list[tuple[float, float]] = []
    for k in range(nBeats):
        dt = 60.0 / max(15.0, float(graph.beatTemposBpm[k]))
        synSpans.append((tCur, tCur + dt))
        tCur += dt

    bts = graph.beatTimesSec
    if len(bts) >= nBeats:
        tailDt = max(0.20, float(bts[-1] - bts[-2])) if len(bts) >= 2 else (60.0 / max(20.0, float(graph.tempoBpm)))
        liveSpans = [
            (float(bts[k]), max(float(bts[k]) + 0.06, float(bts[k + 1]) if (k + 1) < len(bts) else float(bts[k]) + tailDt))
            for k in range(nBeats)
        ]
    else:
        leadOff = float(graph.leadInSec)
        liveSpans = [(t0 + leadOff, t1 + leadOff) for t0, t1 in synSpans]
    return liveSpans, synSpans


def _computeBlendedBeatRms(
    aLive: np.ndarray,
    bSyn: np.ndarray,
    liveSpans: list[tuple[float, float]],
    synSpans: list[tuple[float, float]],
    beatsPerBar: int,
    sampleRate: int,
) -> tuple[np.ndarray, np.ndarray]:
    nBeats = len(liveSpans)
    liveBeatDb = np.array([_segDb(aLive, t0, t1, sampleRate) for t0, t1 in liveSpans], dtype=np.float64)
    synBeatDb = np.array([_segDb(bSyn, t0, t1, sampleRate) for t0, t1 in synSpans], dtype=np.float64)
    nBars = max(1, int(math.ceil(nBeats / float(beatsPerBar))))
    liveBarDb = np.array(
        [_segDb(aLive, liveSpans[m * beatsPerBar][0], liveSpans[min(nBeats, (m + 1) * beatsPerBar) - 1][1], sampleRate) for m in range(nBars)],
        dtype=np.float64,
    )
    synBarDb = np.array(
        [_segDb(bSyn, synSpans[m * beatsPerBar][0], synSpans[min(nBeats, (m + 1) * beatsPerBar) - 1][1], sampleRate) for m in range(nBars)],
        dtype=np.float64,
    )
    barIdx = np.minimum(nBars - 1, np.arange(nBeats) // beatsPerBar)
    return 0.35 * liveBeatDb + 0.65 * liveBarDb[barIdx], 0.35 * synBeatDb + 0.65 * synBarDb[barIdx]


def _printedBarDynsFromNotes(graph: CandidateNoteGraph, beatsPerBar: int, nBars: int) -> list[str]:
    counts: list[dict[str, int]] = [{} for _ in range(nBars)]
    for n in graph.notes:
        mI = min(nBars - 1, max(0, _noteBarIndex(n.onsetSec, graph.beatTimesSec, graph.tempoBpm, beatsPerBar) - 1))
        counts[mI][n.dynamic] = counts[mI].get(n.dynamic, 0) + 1
    out: list[str] = []
    last = "mf"
    for c in counts:
        if c:
            last = max(c.items(), key=lambda kv: kv[1])[0]
        out.append(last)
    return out


def _stepCalibratedBeatRank(
    k: int,
    p1Idx: int,
    prevIdx: int,
    tgtDb: float,
    errVal: float,
    cShift: float,
    loB: int,
    hiB: int,
    isBreak: bool,
    isSlowOrSparse: bool,
    lastChgBeat: int,
    levelDbs: np.ndarray,
    hysteresisDb: float,
) -> int:
    bestIdx = max(loB, min(hiB, int(np.argmin(np.abs(levelDbs - tgtDb)))))
    if isBreak:
        return bestIdx
    effHyst = max(0.0, float(hysteresisDb))
    if abs(errVal) < 1e-6 and abs(cShift) >= 1e-6:
        if bestIdx != p1Idx and abs(tgtDb - float(levelDbs[p1Idx])) >= effHyst:
            return max(loB, min(hiB, p1Idx + int(np.clip(bestIdx - p1Idx, -1, 1))))
        return p1Idx
    anchorIdx = max(loB, min(hiB, prevIdx))
    if k > 0 and bestIdx == anchorIdx:
        return anchorIdx
    dwellOk = (k - lastChgBeat) >= 8
    if dwellOk and not isSlowOrSparse and abs(errVal) >= 4.0:
        return bestIdx
    refIdx = p1Idx if (bestIdx - p1Idx) * (anchorIdx - p1Idx) <= 0 else anchorIdx
    if dwellOk and bestIdx != refIdx and abs(tgtDb - float(levelDbs[refIdx])) >= effHyst:
        return max(loB, min(hiB, refIdx + int(np.clip(bestIdx - refIdx, -1, 1))))
    return anchorIdx


def _resolveNeutralPass1Idx(
    k: int, p1Lv: str, p1Dyns: list[str], p1Idx: int, prevIdx: int,
    loB: int, hiB: int, isBreak: bool, lastChgBeat: int,
) -> int:
    p1Changed = k > 0 and p1Lv != p1Dyns[k - 1]
    if isBreak or p1Changed or (k - lastChgBeat) >= 8:
        return p1Idx
    return max(loB, min(hiB, prevIdx))


def _quantizeCalibratedLadder(
    graph: CandidateNoteGraph,
    targets: np.ndarray,
    effErr: np.ndarray,
    active: np.ndarray,
    breakBeats: set[int],
    levelDbs: np.ndarray,
    cShift: float,
    hysteresisDb: float,
    beatsPerBar: int,
    printedBarDyns: list[str],
    nEff: np.ndarray,
) -> tuple[list[str], int]:
    levels = _MUSESOUNDS_DYN_ORDER
    mfIdx = levels.index("mf") if "mf" in levels else len(levels) // 2
    beatBpms = graph.beatTemposBpm
    newDyns: list[str] = []
    changed, lastChgBeat, prevIdx = 0, -99, mfIdx
    for k, p1Lv in enumerate(graph.beatPlaybackDynamics):
        loB, hiB = _printedRankBoundsForBeat(k, beatsPerBar, printedBarDyns, levels)
        p1Idx = max(loB, min(hiB, levels.index(p1Lv) if p1Lv in levels else mfIdx))
        isBreak = (k == 0) or (k in breakBeats)
        if not active[k] or (abs(float(effErr[k])) < 1e-6 and abs(cShift) < 1e-6):
            curIdx = _resolveNeutralPass1Idx(
                k, p1Lv, graph.beatPlaybackDynamics, p1Idx, prevIdx, loB, hiB, isBreak, lastChgBeat
            )
        else:
            curIdx = _stepCalibratedBeatRank(
                k, p1Idx, prevIdx, float(targets[k]), float(effErr[k]), float(cShift), loB, hiB,
                isBreak, (float(beatBpms[k]) < 75.0) or (float(nEff[k]) < 2.0),
                lastChgBeat, levelDbs, hysteresisDb,
            )
        if (k == 0 and curIdx != p1Idx) or (k > 0 and curIdx != prevIdx):
            lastChgBeat = k
        lv = levels[curIdx]
        changed += int(lv != p1Lv)
        prevIdx = curIdx
        newDyns.append(lv)
    return newDyns, changed


def _extractBreakBeatsFromReport(gcRep: dict, beatsPerBar: int, nBeats: int) -> tuple[set[int], list[int]]:
    tempoBps = list(gcRep.get("suddenTempoBreakpoints") or []) + list(gcRep.get("sudden_tempo_breakpoints") or [])
    dynBps = list(gcRep.get("suddenDynamicBreakpoints") or []) + list(gcRep.get("sudden_dynamic_breakpoints") or [])
    breakBeats = {int(x) for x in tempoBps if 0 <= int(x) < nBeats} | {
        (int(x) - 1) * beatsPerBar
        for x in dynBps
        if 0 < (int(x) - 1) * beatsPerBar < nBeats
    }
    return breakBeats, sorted({0, nBeats} | {x for x in breakBeats if 0 < x < nBeats})


def _smoothActiveError(
    errDb: np.ndarray,
    active: np.ndarray,
    cuts: list[int],
    sigmaSmooth: float,
) -> np.ndarray:
    """Smooth active-beat error segments without bleeding 0.0 from adjacent silent beats."""
    nBeats = len(errDb)
    actCuts = {k for k in range(1, nBeats) if bool(active[k]) != bool(active[k - 1])}
    smoothCuts = sorted(set(cuts) | actCuts)
    errSm = _smoothSegmentArray(errDb, smoothCuts, float(sigmaSmooth)) if sigmaSmooth > 0.15 else errDb.copy()
    return np.where(active, errSm, 0.0)


def calibrateBeatDynamicsClosedLoopRms(
    graph: CandidateNoteGraph,
    liveAudio: np.ndarray,
    synAudio: np.ndarray,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
    damping: float = 0.78,
    deadbandDb: float = 1.8,
    hysteresisDb: float = 1.8,
    sigmaSmooth: float = 1.15,
    preMetrics: dict[str, float] | None = None,
) -> tuple[CandidateNoteGraph, ClosedLoopRMSCalibrationReport]:
    """Sprint 10 (`F25`) 1-Pass Deadband Closed-Loop Bar/Beat RMS Calibration against real MS4 WAV."""
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if graph.timeSigDen <= 0 or graph.timeSigNum <= 0:
        raise ValueError(f"Invalid time signature {graph.timeSigNum}/{graph.timeSigDen}")
    nBeats = len(graph.beatPlaybackDynamics)
    if nBeats == 0 or len(graph.beatTemposBpm) < nBeats:
        return graph, ClosedLoopRMSCalibrationReport()

    liveMono = _toMonoFloat64(liveAudio)
    synMono = _toMonoFloat64(synAudio)
    minLen = max(1024, int(0.5 * sampleRate))
    if len(liveMono) < minLen or len(synMono) < minLen:
        return graph, ClosedLoopRMSCalibrationReport()

    beatsPerBar = _resolveCalibratorBeatsPerBar(graph)
    primaryArch: InstrumentArchetype = (
        classifyInstrumentArchetype(preset.instruments[0]) if preset.instruments else "hammered_plucked_poly"
    )
    table = MUSESOUNDS_1NOTE_DBFS.get(primaryArch, MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"])
    levelDbs = np.array([table[lv] for lv in _MUSESOUNDS_DYN_ORDER], dtype=np.float64)

    preM = (
        preMetrics
        if preMetrics is not None
        else evaluateDryWavEnvelopeMetrics(
            liveAudio=liveMono, synAudio=synMono, beatTemposBpm=graph.beatTemposBpm[:nBeats],
            beatsPerBar=beatsPerBar, leadInSec=float(graph.leadInSec),
            sampleRate=sampleRate, liveBeatTimesSec=graph.beatTimesSec,
        )
    )

    liveSpans, synSpans = _buildAlignedBeatSpans(graph, nBeats)
    liveBlend, synBlend = _computeBlendedBeatRms(
        liveMono, synMono, liveSpans, synSpans, beatsPerBar, sampleRate,
    )
    active = (liveBlend > -58.0) & (synBlend > -58.0)
    if int(np.sum(active)) < 2:
        return graph, ClosedLoopRMSCalibrationReport()

    medOff = float(np.median(liveBlend[active]) - np.median(synBlend[active]))
    errDb = np.where(active, liveBlend - (synBlend + medOff), 0.0)
    breakBeats, cuts = _extractBreakBeatsFromReport(graph.globalControllerReport or {}, beatsPerBar, nBeats)
    errSm = _smoothActiveError(errDb, active, cuts, sigmaSmooth)

    pass1Dbs = np.array([table.get(d, table["mf"]) for d in graph.beatPlaybackDynamics], dtype=np.float64)
    effDeadband = max(0.0, float(deadbandDb))
    effErr = np.where(np.abs(errSm) >= effDeadband, errSm, 0.0)
    rawTargets = pass1Dbs + float(damping) * np.clip(effErr, -8.0, 12.0)

    actT = rawTargets[active]
    cShift = (
        float(np.clip(float(table["ff"]) - float(np.percentile(actT, 95)), -4.5, 0.0))
        if float(np.mean(actT > float(table["fff"]) + 1.5)) > 0.15
        else 0.0
    )
    nBars = max(1, int(math.ceil(nBeats / float(beatsPerBar))))
    printedBarDyns = _printedBarDynsFromNotes(graph, beatsPerBar, nBars)
    nEff, _ = _estimateBeatEffectivePolyphony(graph.notes, graph.pedals, liveSpans)
    newDyns, changed = _quantizeCalibratedLadder(
        graph, rawTargets + cShift, effErr, active, breakBeats, levelDbs, cShift, hysteresisDb,
        beatsPerBar=beatsPerBar, printedBarDyns=printedBarDyns, nEff=nEff,
    )

    rep = ClosedLoopRMSCalibrationReport(
        beatsCalibrated=nBeats,
        barsMeasured=int(preM["bars_measured"]),
        headroomShiftDb=round(cShift, 2),
        dynamicLevelsChanged=changed,
        barRmsMaeDb=preM["bar_rms_mae_db"],
        barRmsRmseDb=preM["bar_rms_rmse_db"],
        barRmsCorr=preM["bar_rms_corr"],
        raw20msEnvCorr=preM["raw_20ms_env_corr"],
        introDiffDb=preM["intro_diff_db"],
    )
    return graph.model_copy(update={"beatPlaybackDynamics": newDyns}), rep
