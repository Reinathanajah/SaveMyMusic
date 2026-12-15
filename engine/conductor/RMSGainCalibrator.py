from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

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
from engine.Schema import CamelModel, CandidateNoteGraph, InstrumentationPreset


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


def _rmsDb(seg: np.ndarray) -> float:
    return 20.0 * math.log10(max(1e-7, math.sqrt(float(np.mean(seg * seg)))))


def _segDb(arr: np.ndarray, t0: float, t1: float, sampleRate: int) -> float:
    nS = len(arr)
    s0 = max(0, min(nS - 1, int(round(t0 * sampleRate))))
    s1 = max(s0 + 1, min(nS, int(round(t1 * sampleRate))))
    return _rmsDb(arr[s0:s1])


def _safeCorr(x: np.ndarray, y: np.ndarray, minStd: float = 1e-8) -> float:
    if len(x) < 2 or np.std(x) <= minStd or np.std(y) <= minStd:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _compute20msFrameCorrs(a: np.ndarray, b: np.ndarray, sampleRate: int) -> tuple[float, float]:
    n = len(a)
    hop = max(1, int(round(0.020 * sampleRate)))
    win = hop * 2
    nFr = max(1, (n - win) // hop + 1)
    ra = np.empty(nFr, dtype=np.float64)
    rb = np.empty(nFr, dtype=np.float64)
    for fi in range(nFr):
        p0 = fi * hop
        sa, sb = a[p0 : p0 + win], b[p0 : p0 + win]
        ra[fi] = math.sqrt(float(np.mean(sa * sa)))
        rb[fi] = math.sqrt(float(np.mean(sb * sb)))
    if nFr < 4:
        return 0.0, 0.0
    return _safeCorr(ra, rb), _safeCorr(20.0 * np.log10(np.maximum(ra, 1e-6)), 20.0 * np.log10(np.maximum(rb, 1e-6)))


def _measureBarRmsPairs(
    liveAudio: np.ndarray,
    aAligned: np.ndarray,
    bMatched: np.ndarray,
    beatTemposBpm: list[float],
    beatsPerBar: int,
    sampleRate: int,
    liveBeatTimesSec: list[float] | None,
) -> tuple[list[float], list[float]]:
    n = len(bMatched)
    bpb = max(1, int(beatsPerBar))
    synStarts = [0.0]
    for bpm in beatTemposBpm:
        synStarts.append(synStarts[-1] + 60.0 / max(15.0, float(bpm)))
    nBars = max(1, len(beatTemposBpm) // bpb)
    useTrueLive = bool(liveBeatTimesSec and len(liveBeatTimesSec) >= len(beatTemposBpm))
    aOrig = liveAudio.astype(np.float64, copy=False) if useTrueLive else aAligned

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
        if laDb > -60.0 or lbDb > -60.0:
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
    from engine.ingress.FFmpegLoader import alignAudioToLeadIn

    liveA = alignAudioToLeadIn(liveAudio, sampleRate, leadInSec)
    n = min(len(liveA), len(synAudio))
    if n < max(1024, int(0.5 * sampleRate)):
        return {
            "bar_rms_mae_db": 99.0, "bar_rms_rmse_db": 99.0, "bar_rms_corr": 0.0, "bar_db_corr": 0.0,
            "raw_20ms_env_corr": 0.0, "raw_20ms_db_corr": 0.0, "intro_diff_db": 0.0, "bars_measured": 0.0,
        }

    a = liveA[:n].astype(np.float64, copy=False)
    b = synAudio[:n].astype(np.float64, copy=False)
    rawEnv, rawDb = _compute20msFrameCorrs(a, b, sampleRate)

    bM = b * (10.0 ** ((_rmsDb(a) - _rmsDb(b)) / 20.0))
    introN = min(n, int(round(20.0 * sampleRate)))
    introDiff = _rmsDb(bM[:introN]) - _rmsDb(a[:introN])

    barLa, barLb = _measureBarRmsPairs(
        liveAudio, a, bM, beatTemposBpm, beatsPerBar, sampleRate, liveBeatTimesSec
    )
    if len(barLa) >= 2:
        laArr, lbArr = np.asarray(barLa, dtype=np.float64), np.asarray(barLb, dtype=np.float64)
        errs = (lbArr + float(np.median(laArr) - np.median(lbArr))) - laArr
        mae, rmse = float(np.mean(np.abs(errs))), float(np.sqrt(np.mean(errs * errs)))
        barDbCorr = _safeCorr(laArr, lbArr, minStd=1e-6)
        barLinCorr = _safeCorr(10.0 ** (laArr / 20.0), 10.0 ** (lbArr / 20.0))
    else:
        mae = rmse = barDbCorr = barLinCorr = 0.0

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
    tgtDb: float,
    errVal: float,
    loB: int,
    hiB: int,
    isBreak: bool,
    isSlowOrSparse: bool,
    lastChgBeat: int,
    levelDbs: np.ndarray,
    hysteresisDb: float,
) -> int:
    bestIdx = max(loB, min(hiB, int(np.argmin(np.abs(levelDbs - tgtDb)))))
    dwellOk = (k - lastChgBeat) >= 8
    effHyst = max(float(hysteresisDb), 3.4)
    if isBreak or (not isSlowOrSparse and abs(errVal) >= 4.0 and dwellOk):
        return bestIdx
    if dwellOk and abs(tgtDb - float(levelDbs[p1Idx])) >= effHyst and bestIdx != p1Idx:
        return max(loB, min(hiB, p1Idx + int(np.clip(bestIdx - p1Idx, -1, 1))))
    return p1Idx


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
    beatBpms = graph.beatTemposBpm
    newDyns: list[str] = []
    changed, lastChgBeat, prevIdx = 0, -99, 4
    for k, p1Lv in enumerate(graph.beatPlaybackDynamics):
        loB, hiB = _printedRankBoundsForBeat(k, beatsPerBar, printedBarDyns, levels)
        p1Idx = max(loB, min(hiB, levels.index(p1Lv) if p1Lv in levels else 4))
        isBreak = (k == 0) or (k in breakBeats)
        if not active[k] or (abs(float(effErr[k])) < 1e-6 and abs(cShift) < 1e-6):
            curIdx = p1Idx if (isBreak or (k - lastChgBeat) >= 8) else max(loB, min(hiB, prevIdx))
        else:
            anchorIdx = p1Idx if isBreak else max(loB, min(hiB, prevIdx))
            curIdx = _stepCalibratedBeatRank(
                k, anchorIdx, float(targets[k]), float(effErr[k]), loB, hiB,
                isBreak, (float(beatBpms[k]) < 75.0) or (float(nEff[k]) < 2.0),
                lastChgBeat, levelDbs, hysteresisDb,
            )
        if k > 0 and curIdx != prevIdx:
            lastChgBeat = k
        lv = levels[curIdx]
        changed += int(lv != p1Lv)
        prevIdx = curIdx
        newDyns.append(lv)
    return newDyns, changed


def _extractBreakBeatsFromReport(gcRep: dict, beatsPerBar: int, nBeats: int) -> tuple[set[int], list[int]]:
    breakBeats = {int(x) for x in gcRep.get("sudden_tempo_breakpoints", [])} | {
        (int(x) - 1) * beatsPerBar
        for x in gcRep.get("sudden_dynamic_breakpoints", [])
        if 0 < (int(x) - 1) * beatsPerBar < nBeats
    }
    return breakBeats, sorted({0, nBeats} | {x for x in breakBeats if 0 < x < nBeats})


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
) -> tuple[CandidateNoteGraph, ClosedLoopRMSCalibrationReport]:
    """Sprint 10 (`F25`) 1-Pass Deadband Closed-Loop Bar/Beat RMS Calibration against real MS4 WAV."""
    nBeats = len(graph.beatPlaybackDynamics)
    if nBeats == 0 or len(graph.beatTemposBpm) < nBeats:
        return graph, ClosedLoopRMSCalibrationReport()

    beatsPerBar = max(1, int(round(graph.timeSigNum * (4.0 / graph.timeSigDen))))
    primaryArch: InstrumentArchetype = (
        classifyInstrumentArchetype(preset.instruments[0]) if preset.instruments else "hammered_plucked_poly"
    )
    table = MUSESOUNDS_1NOTE_DBFS.get(primaryArch, MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"])
    levelDbs = np.array([table[lv] for lv in _MUSESOUNDS_DYN_ORDER], dtype=np.float64)

    preM = evaluateDryWavEnvelopeMetrics(
        liveAudio=liveAudio, synAudio=synAudio, beatTemposBpm=graph.beatTemposBpm[:nBeats],
        beatsPerBar=beatsPerBar, leadInSec=float(graph.leadInSec),
        sampleRate=sampleRate, liveBeatTimesSec=graph.beatTimesSec,
    )
    minLen = max(1024, int(0.5 * sampleRate))
    if len(liveAudio) < minLen or len(synAudio) < minLen:
        return graph, ClosedLoopRMSCalibrationReport()

    liveSpans, synSpans = _buildAlignedBeatSpans(graph, nBeats)
    liveBlend, synBlend = _computeBlendedBeatRms(
        liveAudio.astype(np.float64, copy=False),
        synAudio.astype(np.float64, copy=False),
        liveSpans, synSpans, beatsPerBar, sampleRate,
    )
    active = (liveBlend > -58.0) & (synBlend > -58.0)
    if int(np.sum(active)) < 2:
        return graph, ClosedLoopRMSCalibrationReport()

    medOff = float(np.median(liveBlend[active]) - np.median(synBlend[active]))
    errDb = np.where(active, liveBlend - (synBlend + medOff), 0.0)
    breakBeats, cuts = _extractBreakBeatsFromReport(graph.globalControllerReport or {}, beatsPerBar, nBeats)
    errSm = _smoothSegmentArray(errDb, cuts, float(sigmaSmooth)) if sigmaSmooth > 0.15 else errDb.copy()

    pass1Dbs = np.array([table.get(d, table["mf"]) for d in graph.beatPlaybackDynamics], dtype=np.float64)
    effDeadband = max(float(deadbandDb), 2.8)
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
