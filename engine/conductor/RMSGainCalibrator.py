from __future__ import annotations

import math

import numpy as np

from engine.conductor.ExcitationCurve import computeDeconfoundedExcitationCurve
from engine.conductor.RmsEnvelopeMetrics import (  # noqa: F401  (re-exported)
    ClosedLoopRMSCalibrationReport,
    _compute20msFrameCorrs,
    _measureBarRmsPairs,
    _resolveCalibratorBeatsPerBar,
    _rmsDb,
    _safeCorr,
    _segDb,
    _toMonoFloat64,
    _unmeasurableMetrics,
    _validateBeatTempos,
    evaluateDryWavEnvelopeMetrics,
)
from engine.conductor.RoutingPolicy import (
    MUSESOUNDS_1NOTE_DBFS,
    InstrumentArchetype,
    _MUSESOUNDS_DYN_ORDER,
    classifyInstrumentArchetype,
)
from engine.conductor.TempoWaveSmoother import (
    _isPrintedBarTransition,
    _noteBarIndex,
    _printedBarAnchorIdx,
    _printedRankBoundsForBeat,
    _smoothSegmentArray,
)
from engine.ingress.FFmpegLoader import alignAudioToLeadIn  # noqa: F401  (re-exported)
from engine.Schema import CandidateNoteGraph, InstrumentationPreset
from engine.structure.BarGridSSOT import (
    beatIndexToMeasureBeat,
    canonicalBarBoundsFromGraph,
    canonicalMeasureStartBeats,
    measureBeatToBeatIndex,
)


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
    downbeatBeatIndices: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    nBeats = len(liveSpans)
    liveBeatDb = np.array([_segDb(aLive, t0, t1, sampleRate) for t0, t1 in liveSpans], dtype=np.float64)
    synBeatDb = np.array([_segDb(bSyn, t0, t1, sampleRate) for t0, t1 in synSpans], dtype=np.float64)
    starts = canonicalMeasureStartBeats(nBeats, downbeatBeatIndices, beatsPerBar)
    nBars = max(1, len(starts))
    liveBarDb = np.array(
        [_segDb(aLive, liveSpans[b0][0], liveSpans[(starts[m + 1] if m + 1 < nBars else nBeats) - 1][1], sampleRate) for m, b0 in enumerate(starts)],
        dtype=np.float64,
    )
    synBarDb = np.array(
        [_segDb(bSyn, synSpans[b0][0], synSpans[(starts[m + 1] if m + 1 < nBars else nBeats) - 1][1], sampleRate) for m, b0 in enumerate(starts)],
        dtype=np.float64,
    )
    barIdx = np.array([min(nBars - 1, beatIndexToMeasureBeat(k, downbeatBeatIndices, beatsPerBar, nBeats)[0] - 1) for k in range(nBeats)], dtype=np.int64)
    return 0.35 * liveBeatDb + 0.65 * liveBarDb[barIdx], 0.35 * synBeatDb + 0.65 * synBarDb[barIdx]


def _printedBarDynsFromNotes(graph: CandidateNoteGraph, beatsPerBar: int, nBars: int) -> list[str]:
    barBounds = canonicalBarBoundsFromGraph(graph)
    starts = np.fromiter((b[1] for b in barBounds), dtype=np.float64, count=len(barBounds)) if barBounds else np.zeros(0, dtype=np.float64)
    earliest: list[tuple[float, str] | None] = [None] * nBars
    for n in graph.notes:
        if n.isAdvisoryRedNote:
            continue
        if starts.size > 0:
            mI = min(nBars - 1, max(0, int(np.searchsorted(starts, float(n.onsetSec) + 0.02, side="right")) - 1))
        else:
            mI = min(nBars - 1, max(0, _noteBarIndex(n.onsetSec, graph.beatTimesSec, graph.tempoBpm, beatsPerBar) - 1))
        prev = earliest[mI]
        if prev is None or float(n.onsetSec) < prev[0]:
            earliest[mI] = (float(n.onsetSec), n.dynamic)
    out: list[str] = []
    last = "mf"
    for item in earliest:
        if item is not None:
            last = item[1]
        out.append(last)
    return out


def _minCalibDwellBeats(errVal: float) -> int:
    return 4 if abs(errVal) >= 4.0 else 8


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
        step = int(np.clip(bestIdx - p1Idx, -1, 1)) if (bestIdx != p1Idx and abs(tgtDb - float(levelDbs[p1Idx])) >= effHyst) else 0
        return max(loB, min(hiB, p1Idx + step))
    anchorIdx = max(loB, min(hiB, prevIdx))
    if k > 0 and bestIdx == anchorIdx:
        return anchorIdx
    dwellOk = (k - lastChgBeat) >= _minCalibDwellBeats(errVal)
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


def _allowTightBreakOverride(isBreak: bool, isActive: bool, errDb: float, hysteresisDb: float) -> bool:
    hyst = float(hysteresisDb)
    return isBreak and isActive and hyst <= 1.0 and abs(errDb) >= max(1.0, hyst)


def _resolveCalibratedBeatIdx(
    k: int, p1Lv: str, p1Dyns: list[str], p1Idx: int, prevIdx: int,
    targetDb: float, errDb: float, cShift: float, isActive: bool,
    loB: int, hiB: int, isBreak: bool, isSparse: bool, lastChgBeat: int,
    levelDbs: np.ndarray, hysteresisDb: float, anchorIdx: int | None, nextPrintedChg: bool,
) -> tuple[int, int]:
    if anchorIdx is not None and not _allowTightBreakOverride(isBreak, isActive, errDb, hysteresisDb):
        return anchorIdx, (k if (k == 0 or anchorIdx != prevIdx) else lastChgBeat)
    if nextPrintedChg and not isBreak:
        return max(loB, min(hiB, prevIdx)), lastChgBeat
    if not isActive or (abs(errDb) < 1e-6 and abs(cShift) < 1e-6):
        curIdx = _resolveNeutralPass1Idx(k, p1Lv, p1Dyns, p1Idx, prevIdx, loB, hiB, isBreak, lastChgBeat)
    else:
        curIdx = _stepCalibratedBeatRank(
            k, p1Idx, prevIdx, targetDb, errDb, cShift, loB, hiB,
            isBreak, isSparse, lastChgBeat, levelDbs, hysteresisDb,
        )
    updBeat = k if ((k == 0 and curIdx != p1Idx) or (k > 0 and curIdx != prevIdx)) else lastChgBeat
    return curIdx, updBeat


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
    nPhys: np.ndarray,
) -> tuple[list[str], int]:
    levels = _MUSESOUNDS_DYN_ORDER
    mfIdx = levels.index("mf") if "mf" in levels else len(levels) // 2
    bpb = max(1, int(beatsPerBar))
    beatBpms = graph.beatTemposBpm
    newDyns: list[str] = []
    changed, lastChgBeat, prevIdx = 0, -99, mfIdx
    nBeats = len(graph.beatPlaybackDynamics)
    dbs = graph.downbeatBeatIndices or None
    for k, p1Lv in enumerate(graph.beatPlaybackDynamics):
        loB, hiB = _printedRankBoundsForBeat(k, bpb, printedBarDyns, levels, maxDelta=1, downbeatBeatIndices=dbs)
        p1Idx = max(loB, min(hiB, levels.index(p1Lv) if p1Lv in levels else mfIdx))
        anchorIdx = _printedBarAnchorIdx(k, bpb, printedBarDyns, levels, dbs)
        isBreak = (k == 0) or (k in breakBeats)
        nextPrintedChg = (k + 1) < nBeats and _isPrintedBarTransition(k + 1, bpb, printedBarDyns, dbs)
        isSparse = (float(beatBpms[k]) < 75.0) or (float(nPhys[k]) < 2.0)
        curIdx, lastChgBeat = _resolveCalibratedBeatIdx(
            k, p1Lv, graph.beatPlaybackDynamics, p1Idx, prevIdx,
            float(targets[k]), float(effErr[k]), float(cShift), bool(active[k]),
            loB, hiB, isBreak, isSparse, lastChgBeat, levelDbs, hysteresisDb, anchorIdx, nextPrintedChg,
        )
        lv = levels[curIdx]
        changed += int(lv != p1Lv)
        prevIdx = curIdx
        newDyns.append(lv)
    return newDyns, changed


def _extractBreakBeatsFromReport(
    gcRep: dict, beatsPerBar: int, nBeats: int, downbeatBeatIndices: list[int] | None = None,
) -> tuple[set[int], list[int]]:
    tempoBps = list(gcRep.get("suddenTempoBreakpoints") or []) + list(gcRep.get("sudden_tempo_breakpoints") or [])
    dynBps = list(gcRep.get("suddenDynamicBreakpoints") or []) + list(gcRep.get("sudden_dynamic_breakpoints") or [])
    dynBeatIdxs = {measureBeatToBeatIndex(int(x), 0, downbeatBeatIndices, beatsPerBar, nBeats) for x in dynBps}
    breakBeats = {int(x) for x in tempoBps if 0 <= int(x) < nBeats} | {b for b in dynBeatIdxs if 0 < b < nBeats}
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


def _syncInstrumentDynamics(byInst: dict[str, list[str]], newDyns: list[str]) -> dict[str, list[str]]:
    if len(byInst) == 1:
        return {iid: list(newDyns) for iid in byInst}
    return dict(byInst)


def _computeHeadroomShiftDb(actT: np.ndarray, table: dict[str, float]) -> float:
    if float(np.mean(actT > float(table["fff"]) + 1.5)) <= 0.15:
        return 0.0
    return float(np.clip(float(table["ff"]) - float(np.percentile(actT, 95)), -4.5, 0.0))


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

    dbs = graph.downbeatBeatIndices or None
    liveSpans, synSpans = _buildAlignedBeatSpans(graph, nBeats)
    liveBlend, synBlend = _computeBlendedBeatRms(
        liveMono, synMono, liveSpans, synSpans, beatsPerBar, sampleRate, downbeatBeatIndices=dbs,
    )
    active = (liveBlend > -58.0) & (synBlend > -58.0)
    if int(np.sum(active)) < 2:
        return graph, ClosedLoopRMSCalibrationReport()

    medOff = float(np.median(liveBlend[active]) - np.median(synBlend[active]))
    errDb = np.where(active, liveBlend - (synBlend + medOff), 0.0)
    breakBeats, cuts = _extractBreakBeatsFromReport(graph.globalControllerReport or {}, beatsPerBar, nBeats, dbs)
    errSm = _smoothActiveError(errDb, active, cuts, sigmaSmooth)

    pass1Dbs = np.array([table.get(d, table["mf"]) for d in graph.beatPlaybackDynamics], dtype=np.float64)
    effDeadband = max(0.0, float(deadbandDb))
    effErr = np.where(np.abs(errSm) >= effDeadband, errSm, 0.0)
    rawTargets = pass1Dbs + float(damping) * np.clip(effErr, -8.0, 12.0)

    actT = rawTargets[active]
    cShift = _computeHeadroomShiftDb(actT, table)
    nBars = max(1, len(canonicalMeasureStartBeats(nBeats, dbs, beatsPerBar)))
    printedBarDyns = _printedBarDynsFromNotes(graph, beatsPerBar, nBars)
    _, nPhys, _ = computeDeconfoundedExcitationCurve(graph.notes, graph.pedals, liveSpans, liveBlend, breakBeats)
    newDyns, changed = _quantizeCalibratedLadder(
        graph, rawTargets + cShift, effErr, active, breakBeats, levelDbs, cShift, hysteresisDb,
        beatsPerBar=beatsPerBar, printedBarDyns=printedBarDyns, nPhys=nPhys,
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
    updatedByInst = _syncInstrumentDynamics(graph.beatPlaybackDynamicsByInstrument, newDyns)
    return graph.model_copy(update={"beatPlaybackDynamics": newDyns, "beatPlaybackDynamicsByInstrument": updatedByInst}), rep
