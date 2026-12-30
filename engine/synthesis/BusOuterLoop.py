from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CQTConfig, ExportConfig
from engine.coupled.DomainFusionContract import evaluate3TierCircuitBreaker
from engine.coupled.StateTensor import FrozenBarNuisance
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import CodecProfile, applyForwardCodecArray, computeCodecCqtWeights
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.synthesis.BusInnerSolver import (
    buildNextBarContextFromBaseline, captureFrozenBarNuisance, extractBusRuntimeGuards, runInnerFastBusBar,
)
from engine.synthesis.BusModels import (
    BusBarTrace, DualClockBusConfig, DualClockBusReport, _InnerSolveResult, resolveRobCodecBandwidthHz,
)
from engine.synthesis.BusPhysics import _buildCarryoverMatrix, _causalExpFilterMatrix, _hallDecayFromProfile, _hallDecayPerBin, _solveSmallNnls


def _sliceTimeWindow(events: list[Any], bStart: float, sliceDur: float) -> list[Any]:
    return [ev.model_copy(update={"startSec": round(s, 4), "endSec": round(e, 4)}) for ev in events for s, e in ((max(0.0, float(ev.startSec) - bStart), min(sliceDur, float(ev.endSec) - bStart)),) if e > s + 1e-4]


def _buildSliceGraph(
    measNum: int, bStart: float, bEnd: float, bDur: float,
    localNotes: list[NoteEvent], baseGraph: CandidateNoteGraph, preset: InstrumentationPreset,
) -> CandidateNoteGraph:
    if int(baseGraph.timeSigDen) <= 0:
        raise ValueError(f"timeSigDen must be > 0, got {baseGraph.timeSigDen!r}")
    beatsInBar = float(baseGraph.timeSigNum) * (4.0 / float(baseGraph.timeSigDen))
    sliceDur = max(bDur, max((n.offsetSec for n in localNotes), default=bDur))
    if baseGraph.beatTimesSec:
        bIdxs = [i for i, t in enumerate(baseGraph.beatTimesSec) if bStart - 1e-4 <= t < bEnd - 1e-4]
        locBeats = [round(max(0.0, baseGraph.beatTimesSec[i] - bStart), 4) for i in bIdxs]
        locTempos = [baseGraph.beatTemposBpm[i] for i in bIdxs if i < len(baseGraph.beatTemposBpm)]
        locDyn = [baseGraph.beatPlaybackDynamics[i] for i in bIdxs if i < len(baseGraph.beatPlaybackDynamics)]
    else:
        bpb = max(1, int(round(beatsInBar)))
        i0 = max(0, (measNum - 1) * bpb)
        locBeats, locTempos, locDyn = [], list(baseGraph.beatTemposBpm[i0 : i0 + bpb]), list(baseGraph.beatPlaybackDynamics[i0 : i0 + bpb])
    rawTempo = float(np.mean(locTempos)) if locTempos else (beatsInBar * 60.0) / bDur
    return CandidateNoteGraph(
        presetName=preset.name, durationSec=round(sliceDur, 4), tempoBpm=round(float(np.clip(rawTempo, 32.0, 260.0)), 2),
        timeSigNum=baseGraph.timeSigNum, timeSigDen=baseGraph.timeSigDen, keyFifths=baseGraph.keyFifths, keyMode=baseGraph.keyMode,
        notes=localNotes, instrumentGains=dict(baseGraph.instrumentGains), mixerBypassed=baseGraph.mixerBypassed,
        pedals=_sliceTimeWindow(baseGraph.pedals, bStart, sliceDur), hairpins=_sliceTimeWindow(baseGraph.hairpins, bStart, sliceDur),
        octaveShifts=_sliceTimeWindow(baseGraph.octaveShifts, bStart, sliceDur),
        expressions=[e.model_copy(update={"measureNumber": 1}) for e in baseGraph.expressions if e.measureNumber == measNum],
        beatTimesSec=locBeats, beatTemposBpm=locTempos, beatPlaybackDynamics=locDyn,
    )


def _renderBarsMusescoreCqt(
    barSpecs: list[tuple[int, float, float, list[NoteEvent]]], baseGraph: CandidateNoteGraph, preset: InstrumentationPreset,
    cqtCfg: CQTConfig, codecProfile: CodecProfile, synTuningBins: float, exportCfg: ExportConfig | None = None,
    musescorePath: Path | None = None, ffmpegPath: Path | None = None,
) -> dict[int, np.ndarray]:
    """Render selected dirty bars in ONE batched `MuseScore4.exe -j` call -> `{measure: V_ms4_cqt}`."""
    if not barSpecs:
        return {}
    outCqts, fsec = {}, cqtCfg.frameDurationSec
    with tempfile.TemporaryDirectory(prefix="smm_wp3_outer_") as tmpdir:
        tmp, jobs, meta = Path(tmpdir), [], []
        for idx, (measNum, bStart, bEnd, bNotes) in enumerate(barSpecs):
            bDur = max(0.05, float(bEnd) - float(bStart))
            nFramesTarget, localNotes = max(1, int(round(bDur / fsec))), _localizeBarNotes(bNotes, bStart, bDur)
            if not localNotes:
                outCqts[measNum] = np.zeros((cqtCfg.nBins, nFramesTarget), dtype=np.float64)
                continue
            xmlP, wavP = tmp / f"bar_{idx:04d}_{measNum:04d}.musicxml", tmp / f"bar_{idx:04d}_{measNum:04d}.wav"
            writeMusicxmlScore(graph=_buildSliceGraph(measNum, bStart, bEnd, bDur, localNotes, baseGraph, preset), preset=preset, outMusicxml=xmlP, title=f"WP3 Outer Bar {measNum}", exportCfg=exportCfg)
            jobs.append((xmlP, wavP))
            meta.append((measNum, nFramesTarget, wavP))
        if jobs:
            runMusescoreBatch(jobs, musescorePath=musescorePath)
        for measNum, nFramesTarget, wavP in meta:
            outCqts[measNum] = _decodeRenderedBarCqt(wavP, nFramesTarget, cqtCfg, codecProfile, synTuningBins, ffmpegPath)
    return outCqts


def _localizeBarNotes(bNotes: list[NoteEvent], bStart: float, bDur: float) -> list[NoteEvent]:
    localNotes: list[NoteEvent] = []
    for n in bNotes:
        rawOn, rawOff = float(n.onsetSec) - bStart, float(n.offsetSec) - bStart
        if rawOff <= 1e-4 or rawOn > bDur + 0.25 + 1e-6:
            continue
        on = max(0.0, rawOn)
        off = min((bDur + 0.50) if rawOn >= bDur - 0.02 else bDur, max(on + 0.01, rawOff))
        if off > on + 0.005:
            localNotes.append(n.model_copy(update={"onsetSec": round(on, 4), "offsetSec": round(off, 4), "rawDurationSec": round(off - on, 4)}))
    return localNotes


def _decodeRenderedBarCqt(
    wavP: Path, nFramesTarget: int, cqtCfg: CQTConfig, codecProfile: CodecProfile, synTuningBins: float, ffmpegPath: Path | None,
) -> np.ndarray:
    if not wavP.exists() or wavP.stat().st_size == 0:
        raise FileNotFoundError(f"MuseScore 4 failed to render bar WAV: {wavP}")
    pcm, _ = decodeAudio(wavP, sampleRate=cqtCfg.sampleRate, ffmpegPath=ffmpegPath)
    if codecProfile != "none":
        pcm = applyForwardCodecArray(pcm, codecProfile, sampleRate=cqtCfg.sampleRate, ffmpegPath=ffmpegPath)
    vSyn = computePhaseInvariantCqt(pcm, cqtCfg, tuning=synTuningBins)
    return vSyn[:, :nFramesTarget] if vSyn.shape[1] >= nFramesTarget else np.pad(vSyn, ((0, 0), (0, nFramesTarget - vSyn.shape[1])), mode="constant")


def _evaluateMs4CqtWithHallOperator(
    vObsBar: np.ndarray, vMs4Dry: np.ndarray, carryVecIn: np.ndarray,
    weights: np.ndarray, cqtCfg: CQTConfig, hallProfile: HallAcousticProfile,
) -> float:
    """Evaluate real MuseSounds Core CQT through the exact H_{hall,EQ,codec} transfer operator."""
    F, tBar = vObsBar.shape
    if vMs4Dry.shape[0] != F or len(weights) != F or len(carryVecIn) != F:
        raise ValueError(f"CQT bin mismatch: vObs={vObsBar.shape}, vMs4={vMs4Dry.shape}, w={len(weights)}")
    T = min(tBar, vMs4Dry.shape[1])
    if T == 0:
        return float("nan")
    vObs, vDry = vObsBar[:, :T], vMs4Dry[:, :T]
    if not (np.all(np.isfinite(vObs)) and np.all(np.isfinite(vDry)) and np.all(np.isfinite(weights)) and np.all(np.isfinite(carryVecIn))):
        return float("nan")
    gammaF, hfCurve = _hallDecayFromProfile(F, cqtCfg.frameDurationSec, hallProfile)
    vHall, vCarry, wCol = _causalExpFilterMatrix(vDry * hfCurve[:, None], gammaF), _buildCarryoverMatrix(carryVecIn, gammaF, T), weights[:, None]
    _, _, _, res = _solveSmallNnls(wCol * vObs, wCol * vDry, wCol * vHall, wCol * vCarry)
    return float(res) if math.isfinite(float(res)) else float("nan")


def _collectValidCalPairs(ms4Cqts: dict[int, np.ndarray], surrCqts: dict[int, np.ndarray], nBins: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    ms4List, surrList = [], []
    for mNum, vM in ms4Cqts.items():
        vS = surrCqts.get(mNum)
        if vS is None or vM.shape[0] != nBins or vS.shape[0] != nBins:
            continue
        T = min(vM.shape[1], vS.shape[1])
        if T <= 0:
            continue
        mSlice, sSlice = vM[:, :T], vS[:, :T]
        if np.all(np.isfinite(mSlice)) and np.all(np.isfinite(sSlice)) and float(np.linalg.norm(mSlice)) > 1e-6 and float(np.linalg.norm(sSlice)) > 1e-6:
            ms4List.append(mSlice)
            surrList.append(sSlice)
    return ms4List, surrList


def _fitSurrogateCalibrationCurve(
    ms4Cqts: dict[int, np.ndarray], surrCqts: dict[int, np.ndarray], weights: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Fit energy- & codec-weighted frequency transfer curve `g_cal(f)` aligning DeTailStore to MS4 WAVs."""
    w = np.asarray(weights, dtype=np.float64)
    F = len(w)
    if not ms4Cqts or w.ndim != 1 or not np.all(np.isfinite(w)) or np.any(w < 0.0):
        return np.ones(F, dtype=np.float64), 0.0, 0.0
    ms4List, surrList = _collectValidCalPairs(ms4Cqts, surrCqts, F)
    if not ms4List:
        return np.ones(F, dtype=np.float64), 0.0, 0.0

    mAll, sAll = np.concatenate(ms4List, axis=1), np.concatenate(surrList, axis=1)
    mAll, sAll = mAll / (float(np.linalg.norm(mAll)) + 1e-9), sAll / (float(np.linalg.norm(sAll)) + 1e-9)
    wCol = w[:, None]
    mW, sW = wCol * mAll, wCol * sAll
    alphaB = float(np.sum(mW * sW) / (np.sum(sW * sW) + 1e-12))
    gapBefore = float(np.linalg.norm(mW - max(0.0, alphaB) * sW) / (np.linalg.norm(mW) + 1e-9))

    wMax = max(1e-9, float(np.max(w)))
    active = w >= 0.25 * wMax
    hasAct = bool(np.any(active))
    mBin, sBin = np.sqrt(np.mean(mAll * mAll, axis=1)), np.sqrt(np.mean(sAll * sAll, axis=1))
    reg = 0.08 * float(np.mean(mBin[active]) if hasAct else np.mean(mBin)) + 1e-6
    kernel = np.hanning(11)[1:-1]
    kernel /= float(np.sum(kernel))
    smoothRatio = np.convolve(np.pad((mBin + reg) / (sBin + reg), 4, mode="edge"), kernel, mode="valid")
    smoothRatio /= (float(np.median(smoothRatio[active]) if hasAct else np.median(smoothRatio)) + 1e-9)
    gCal = np.clip(1.0 + (w / wMax) * (smoothRatio - 1.0), 0.55, 1.80)

    sCalW = wCol * (gCal[:, None] * sAll)
    alphaA = float(np.sum(mW * sCalW) / (np.sum(sCalW * sCalW) + 1e-12))
    gapAfter = float(np.linalg.norm(mW - max(0.0, alphaA) * sCalW) / (np.linalg.norm(mW) + 1e-9))
    if not (math.isfinite(gapBefore) and math.isfinite(gapAfter)) or gapAfter >= gapBefore:
        gSafe = round(gapBefore, 5) if math.isfinite(gapBefore) else 0.0
        return np.ones(F, dtype=np.float64), gSafe, gSafe
    return gCal, round(gapBefore, 5), round(gapAfter, 5)


def _partitionNotesByBar(notes: list[NoteEvent], barBounds: list[tuple[int, float, float]]) -> tuple[dict[int, list[NoteEvent]], list[NoteEvent]]:
    barNotesInit, outsideNotes = {m: [] for m, _, _ in barBounds}, []
    for n in notes:
        placed = False
        for idxB, (mNum, bS, bE) in enumerate(barBounds):
            isLast = idxB == len(barBounds) - 1
            if (bS - 1e-6 <= n.onsetSec < bE) or (isLast and bS - 1e-6 <= n.onsetSec <= bE + 0.25) or ((n.onsetSec < bS - 1e-6) and (n.offsetSec > bS + 0.02)):
                barNotesInit[mNum].append(n)
                placed = True
        if not placed:
            outsideNotes.append(n)
    return barNotesInit, outsideNotes


def _normalizeBarBounds(barBounds: list[tuple[int, float, float]]) -> list[tuple[int, float, float]]:
    """Sort `barBounds` chronologically by `(startSec, measureNumber)` and deduplicate `measureNumber`."""
    ordered = sorted(barBounds, key=lambda b: (float(b[1]), int(b[0])))
    seen: set[int] = set()
    clean: list[tuple[int, float, float]] = []
    for mNum, bS, bE in ordered:
        m = int(mNum)
        if m in seen or float(bE) <= float(bS):
            continue
        seen.add(m)
        clean.append((m, float(bS), float(bE)))
    return clean


def _runClock1InnerChain(
    barBounds: list[tuple[int, float, float]], barNotesInit: dict[int, list[NoteEvent]],
    hotDb: HotSpectralDB, multiBasis: MultiDynamicBasis, cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile, weights: np.ndarray, cfg: DualClockBusConfig,
    preset: InstrumentationPreset | None = None,
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] | None = None,
    stateTensor: Any | None = None,
):
    F, normB = hotDb.vCqt.shape[0], _normalizeBarBounds(barBounds)
    s0Map, s0Temp, s0Bias, arch, probesByBar = extractBusRuntimeGuards(stateTensor)
    carryInByBar, prevNotesInByBar, barNotesRefined, barTraces, barSolves = {}, {}, {}, {}, {}
    carryVec, prevBarNotesCur = np.zeros(F, dtype=np.float64), []
    for idxB, (mNum, bS, bE) in enumerate(normB):
        carryInByBar[mNum], prevNotesInByBar[mNum] = carryVec.copy(), list(prevBarNotesCur)
        nxtB = normB[idxB + 1] if (idxB + 1) < len(normB) else None
        nxtCtx = buildNextBarContextFromBaseline(nxtB[0], nxtB, barNotesInit, hotDb, cqtCfg, stateTensor) if (nxtB and cfg.enableDiscreteRefinement) else None
        notesOut, trace, solve = runInnerFastBusBar(
            barNotes=barNotesInit[mNum], measureNumber=mNum, barStartSec=bS, barEndSec=bE,
            hotDb=hotDb, multiBasis=multiBasis, cqtCfg=cqtCfg, hallProfile=hallProfile,
            weights=weights, carryVecIn=carryVec, calGainCurve=None, prevBarNotes=prevBarNotesCur,
            config=cfg, preset=preset, s0ByNoteKey=s0Map, nextBarContext=nxtCtx, tplCache=tplCache,
            s0Temperature=s0Temp, s0Bias=s0Bias, archetype=arch, stateTensor=stateTensor,
            dnaSiblingProbes=probesByBar.get(mNum),
        )
        barNotesRefined[mNum], barTraces[mNum], barSolves[mNum] = notesOut, trace, solve
        carryVec = solve.carryOut
        if notesOut:
            prevBarNotesCur = list(notesOut)
    return carryInByBar, prevNotesInByBar, barNotesRefined, barTraces, barSolves


def _runOuterRound2Repass(
    selected: list[tuple[float, int, float, float]], barNotesInit: dict[int, list[NoteEvent]],
    barNotesRefined: dict[int, list[NoteEvent]], barTraces: dict[int, BusBarTrace],
    barSolves: dict[int, _InnerSolveResult], carryInByBar: dict[int, np.ndarray],
    prevNotesInByBar: dict[int, list[NoteEvent]], gCal: np.ndarray, hotDb: HotSpectralDB,
    multiBasis: MultiDynamicBasis, cqtCfg: CQTConfig, hallProfile: HallAcousticProfile,
    weights: np.ndarray, cfg: DualClockBusConfig, preset: InstrumentationPreset | None = None,
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] | None = None,
    stateTensor: Any | None = None,
) -> dict[int, np.ndarray]:
    s0Map, s0Temp, s0Bias, arch, probesByBar = extractBusRuntimeGuards(stateTensor)
    r2CarryIn, r2Prev = {k: v.copy() for k, v in carryInByBar.items()}, {k: list(v) for k, v in prevNotesInByBar.items()}
    for _, m, bS, bE in sorted(selected, key=lambda x: (float(x[2]), int(x[1]))):
        notesR2, traceR2, solveR2 = runInnerFastBusBar(
            barNotes=barNotesInit[m], measureNumber=m, barStartSec=bS, barEndSec=bE,
            hotDb=hotDb, multiBasis=multiBasis, cqtCfg=cqtCfg, hallProfile=hallProfile,
            weights=weights, carryVecIn=r2CarryIn[m], calGainCurve=gCal, prevBarNotes=r2Prev.get(m),
            config=cfg, preset=preset, s0ByNoteKey=s0Map, tplCache=tplCache,
            s0Temperature=s0Temp, s0Bias=s0Bias, archetype=arch, stateTensor=stateTensor,
            dnaSiblingProbes=probesByBar.get(m),
        )
        if traceR2.nominalResidualAfter < barTraces[m].nominalResidualAfter:
            barNotesRefined[m], barTraces[m], barSolves[m] = notesR2, traceR2, solveR2
        if (m + 1) in r2CarryIn and m in barSolves:
            r2CarryIn[m + 1] = barSolves[m].carryOut.copy()
            if barNotesRefined[m]:
                r2Prev[m + 1] = list(barNotesRefined[m])
    return r2CarryIn


def _rollbackBarTrace(m: int, barNotesInit: dict[int, list[NoteEvent]], barNotesRefined: dict[int, list[NoteEvent]], barTraces: dict[int, BusBarTrace], rBef: float) -> None:
    tr = barTraces[m]
    barNotesRefined[m] = [n.model_copy() for n in barNotesInit[m]]
    barTraces[m] = tr.model_copy(update={
        "outerChecked": True, "outerRolledBack": True, "finalResidual": tr.initialResidual,
        "nominalResidualAfter": tr.nominalResidualBefore, "residualHistory": [tr.initialResidual],
        "stateSignFlips": 0, "notesPruned": 0, "notesSwapped": 0, "notesAdded": 0,
        "outerMs4ResidualBefore": round(rBef, 5) if math.isfinite(rBef) else None,
        "outerMs4ResidualAfter": round(rBef, 5) if math.isfinite(rBef) else None,
        "noteCountAfter": len(barNotesRefined[m]),
    })


def _evalAfterMs4Res(
    m: int, bS: float, bE: float, rBef: float, tr: BusBarTrace, ms4AfterCqts: dict[int, np.ndarray],
    barNotesInit: dict[int, list[NoteEvent]], barNotesRefined: dict[int, list[NoteEvent]],
    carryInByBar: dict[int, np.ndarray], hotDb: HotSpectralDB, weights: np.ndarray, cqtCfg: CQTConfig, hallProfile: HallAcousticProfile,
) -> float:
    tTot, fsec = hotDb.vCqt.shape[1], cqtCfg.frameDurationSec
    f0G = max(0, min(tTot - 1, int(round(bS / fsec)))) if tTot > 0 else 0
    vObsBar = hotDb.vCqt[:, f0G : (max(f0G + 1, min(tTot, int(round(bE / fsec)))) if tTot > 0 else 0)]
    barMod = (tr.notesPruned + tr.notesSwapped + tr.notesAdded) > 0 or len(barNotesRefined[m]) != len(barNotesInit[m])
    if m not in ms4AfterCqts:
        return float("nan") if barMod else rBef
    vAft = ms4AfterCqts[m]
    if bool(barNotesRefined[m]) and float(np.linalg.norm(vAft)) <= 1e-12 < float(np.linalg.norm(vObsBar)):
        return float("nan")
    return _evaluateMs4CqtWithHallOperator(vObsBar, vAft, carryInByBar[m], weights, cqtCfg, hallProfile)


def _verifyAndCommitOuterBars(
    selected: list[tuple[float, int, float, float]], ms4ResBefore: dict[int, float],
    ms4AfterCqts: dict[int, np.ndarray], barNotesInit: dict[int, list[NoteEvent]],
    barNotesRefined: dict[int, list[NoteEvent]], barTraces: dict[int, BusBarTrace],
    carryInByBar: dict[int, np.ndarray], hotDb: HotSpectralDB, weights: np.ndarray,
    cqtCfg: CQTConfig, hallProfile: HallAcousticProfile, cfg: DualClockBusConfig,
) -> tuple[int, int]:
    checked, rolledBack = 0, 0
    for _, m, bS, bE in selected:
        checked += 1
        tr, rBef = barTraces[m], float(ms4ResBefore.get(m, float("nan")))
        rAft = _evalAfterMs4Res(m, bS, bE, rBef, tr, ms4AfterCqts, barNotesInit, barNotesRefined, carryInByBar, hotDb, weights, cqtCfg, hallProfile)
        if (not math.isfinite(rBef)) or (not math.isfinite(rAft)) or (rAft > rBef + float(cfg.outerRollbackTol)):
            _rollbackBarTrace(m, barNotesInit, barNotesRefined, barTraces, rBef)
            rolledBack += 1
        else:
            barTraces[m] = tr.model_copy(update={
                "outerChecked": True, "outerRolledBack": False,
                "outerMs4ResidualBefore": round(rBef, 5), "outerMs4ResidualAfter": round(rAft, 5),
                "noteCountAfter": len(barNotesRefined[m]),
            })
    if checked >= 2 and evaluate3TierCircuitBreaker(outerRollbackFrac=float(rolledBack) / float(checked))[0]:
        for _, m, _, _ in selected:
            if not barTraces[m].outerRolledBack:
                _rollbackBarTrace(m, barNotesInit, barNotesRefined, barTraces, float(ms4ResBefore.get(m, float("nan"))))
                rolledBack += 1
    return checked, rolledBack


def _runClock2OuterCheckpoint(
    graph: CandidateNoteGraph, barBounds: list[tuple[int, float, float]],
    barNotesInit: dict[int, list[NoteEvent]], barNotesRefined: dict[int, list[NoteEvent]],
    barTraces: dict[int, BusBarTrace], barSolves: dict[int, _InnerSolveResult],
    carryInByBar: dict[int, np.ndarray], prevNotesInByBar: dict[int, list[NoteEvent]],
    hotDb: HotSpectralDB, multiBasis: MultiDynamicBasis, hallProfile: HallAcousticProfile,
    cqtCfg: CQTConfig, codecProfile: CodecProfile, weights: np.ndarray,
    preset: InstrumentationPreset, exportCfg: ExportConfig | None,
    musescorePath: Path | None, ffmpegPath: Path | None, cfg: DualClockBusConfig,
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] | None = None,
    stateTensor: Any | None = None,
) -> tuple[int, int, int, float | None, float | None]:
    if not cfg.enableDiscreteRefinement and int(cfg.maxOuterRounds) <= 1:
        return 0, 0, 0, None, None
    dirtyCandidates = [(barTraces[m].nominalResidualBefore, m, bS, bE) for m, bS, bE in barBounds if barTraces[m].dirty]
    dirtyCandidates.sort(reverse=True)
    selected = dirtyCandidates[: int(cfg.topKDirtyBars)]
    if not selected:
        return 0, 0, 0, None, None

    from engine.synthesis.BusPhysics import _buildBarFactors

    F, tTot = hotDb.vCqt.shape
    fsec, outerRounds = cqtCfg.frameDurationSec, 1
    ms4Orig = _renderBarsMusescoreCqt(
        barSpecs=[(m, bS, bE, barNotesInit[m]) for _, m, bS, bE in selected],
        baseGraph=graph, preset=preset, cqtCfg=cqtCfg, codecProfile=codecProfile,
        synTuningBins=multiBasis.synTuningBins, exportCfg=exportCfg, musescorePath=musescorePath, ffmpegPath=ffmpegPath,
    )
    ms4ResBefore, surrOrig = {}, {}
    gammaF, hfCurve = _hallDecayFromProfile(F, fsec, hallProfile)
    onesF = np.ones(F, dtype=np.float64)
    for _, m, bS, bE in selected:
        f0G = max(0, min(tTot - 1, int(round(bS / fsec))))
        f1G = max(f0G + 1, min(tTot, int(round(bE / fsec))))
        vObsBar = hotDb.vCqt[:, f0G:f1G]
        ms4ResBefore[m] = _evaluateMs4CqtWithHallOperator(vObsBar, ms4Orig[m], carryInByBar[m], weights, cqtCfg, hallProfile)
        facNom = _buildBarFactors(
            barNotesInit[m], bS, vObsBar.shape[1], weights[:, None] * vObsBar, weights, onesF,
            multiBasis, cqtCfg, hallProfile=hallProfile, gammaF=gammaF, hfCurve=hfCurve,
        )
        surrOrig[m] = facNom.uDryRaw @ facNom.eDry + facNom.uTailRaw @ facNom.eTail

    gCal, surrGapBefore, surrGapAfter = _fitSurrogateCalibrationCurve(ms4Orig, surrOrig, weights)
    if int(cfg.maxOuterRounds) >= 2 and surrGapAfter < surrGapBefore - 1e-4:
        outerRounds = 2
        _runOuterRound2Repass(
            selected, barNotesInit, barNotesRefined, barTraces, barSolves, carryInByBar, prevNotesInByBar,
            gCal, hotDb, multiBasis, cqtCfg, hallProfile, weights, cfg, preset=preset, tplCache=tplCache, stateTensor=stateTensor,
        )
    modifiedSpecs = [
        (m, bS, bE, barNotesRefined[m]) for _, m, bS, bE in selected
        if (barTraces[m].notesPruned + barTraces[m].notesSwapped + barTraces[m].notesAdded) > 0
    ]
    ms4AfterCqts = (
        _renderBarsMusescoreCqt(
            barSpecs=modifiedSpecs, baseGraph=graph, preset=preset, cqtCfg=cqtCfg, codecProfile=codecProfile,
            synTuningBins=multiBasis.synTuningBins, exportCfg=exportCfg, musescorePath=musescorePath, ffmpegPath=ffmpegPath,
        )
        if modifiedSpecs else {}
    )
    checked, rolledBack = _verifyAndCommitOuterBars(
        selected, ms4ResBefore, ms4AfterCqts, barNotesInit, barNotesRefined,
        barTraces, carryInByBar, hotDb, weights, cqtCfg, hallProfile, cfg,
    )
    return outerRounds, checked, rolledBack, surrGapBefore, surrGapAfter


def _meanOrZero(vals: list[float], ndigits: int) -> float:
    return round(float(np.mean(vals)), ndigits) if vals else 0.0


def _isMonotonicHistory(hist: list[float]) -> bool:
    return len(hist) >= 2 and all(hist[k + 1] <= hist[k] + 1e-5 for k in range(len(hist) - 1))


def _buildBusReport(
    orderedTraces: list[BusBarTrace], outerRounds: int = 0, outerChecked: int = 0,
    outerRolledBack: int = 0, surrGapBefore: float | None = None, surrGapAfter: float | None = None,
) -> DualClockBusReport:
    elapsed, initR, finR, nomB, nomA = [], [], [], [], []
    dirty = frozen = flips = pruned = swapped = added = iterCnt = mono = 0
    for t in orderedTraces:
        elapsed.append(t.elapsedMs); initR.append(t.initialResidual); finR.append(t.finalResidual); nomB.append(t.nominalResidualBefore); nomA.append(t.nominalResidualAfter)
        dirty += int(t.dirty); frozen += int(t.frozen); flips += t.stateSignFlips; pruned += t.notesPruned; swapped += t.notesSwapped; added += t.notesAdded
        if len(t.residualHistory) >= 2:
            iterCnt += 1
            mono += int(_isMonotonicHistory(t.residualHistory))
    return DualClockBusReport(
        totalBars=len(orderedTraces), dirtyBarsProcessed=dirty, cleanBarsFrozen=frozen,
        meanInnerMsPerBar=_meanOrZero(elapsed, 3), maxInnerMsPerBar=round(float(np.max(elapsed)), 3) if elapsed else 0.0,
        meanResidualBefore=_meanOrZero(initR, 5), meanResidualAfter=_meanOrZero(finR, 5),
        meanNominalBefore=_meanOrZero(nomB, 5), meanNominalAfter=_meanOrZero(nomA, 5),
        monotonicBarsRatio=round(mono / iterCnt, 4) if iterCnt else 0.0, totalStateSignFlips=flips,
        outerRoundsExecuted=outerRounds, outerBarsChecked=outerChecked, outerBarsRolledBack=outerRolledBack,
        surrogateGapBefore=surrGapBefore, surrogateGapAfter=surrGapAfter,
        totalPruned=pruned, totalSwapped=swapped, totalAdded=added, barTraces=orderedTraces,
    )


def _recordFrozenBaselineToStateTensor(
    stateTensor: Any, barBounds: list[tuple[int, float, float]],
    barSolves: dict[int, _InnerSolveResult], carryInByBar: dict[int, np.ndarray], nBins: int,
    hotDb: HotSpectralDB | None = None, cqtCfg: CQTConfig | None = None,
) -> None:
    """Commit Pass-1 frozen nuisance map to `StateTensor.busBaseline` with strict Single-Writer SSA."""
    calOnes = np.ones(nBins, dtype=np.float64)
    baselineMap: dict[int, FrozenBarNuisance] = {}
    tTot = hotDb.vCqt.shape[1] if hotDb is not None else 0
    fsec = float(cqtCfg.frameDurationSec) if cqtCfg is not None else 0.0
    for mNum, bS, bE in barBounds:
        vObs = None
        if hotDb is not None and fsec > 0.0 and tTot > 0:
            f0 = max(0, min(tTot - 1, int(round(bS / fsec))))
            vObs = hotDb.vCqt[:, f0 : max(f0 + 1, min(tTot, int(round(bE / fsec))))]
        baselineMap[mNum] = captureFrozenBarNuisance(mNum, bS, bE, barSolves[mNum], carryInByBar[mNum], calOnes, vObsBar=vObs).toStateTensorNuisance()
    stateTensor.commitSlot("busBaseline", "DualClockBus", baselineMap)
    stateTensor.busBaseline = baselineMap


def _mergeBarNotesDedup(
    outsideNotes: list[NoteEvent], barBounds: list[tuple[int, float, float]],
    barNotesRefined: dict[int, list[NoteEvent]], barTraces: dict[int, BusBarTrace],
) -> tuple[list[NoteEvent], list[BusBarTrace]]:
    allOut: list[NoteEvent] = list(outsideNotes)
    orderedTraces: list[BusBarTrace] = []
    for idxB, (mNum, bS, _) in enumerate(barBounds):
        orderedTraces.append(barTraces[mNum])
        for n in barNotesRefined[mNum]:
            if idxB > 0 and n.onsetSec < bS - 1e-6:
                continue
            allOut.append(n)
    allOut.sort(key=lambda n: (float(n.onsetSec), n.instrumentId, int(n.voice), -int(n.midiPitch), float(n.offsetSec)))
    return allOut, orderedTraces


def _validateBusInputs(
    graph: CandidateNoteGraph, hotDb: HotSpectralDB, weights: np.ndarray,
    cfg: DualClockBusConfig, preset: InstrumentationPreset | None, normBounds: list[tuple[int, float, float]],
) -> None:
    if int(graph.timeSigDen) <= 0:
        raise ValueError(f"graph.timeSigDen must be > 0, got {graph.timeSigDen!r}")
    if hotDb.vCqt.ndim != 2 or hotDb.vCqt.shape[1] == 0:
        raise ValueError(f"hotDb.vCqt must be 2D with >0 frames, got shape={hotDb.vCqt.shape}")
    if hotDb.vCqt.shape[0] != len(weights):
        raise ValueError(f"hotDb.vCqt bin count ({hotDb.vCqt.shape[0]}) != weights length ({len(weights)})")
    if cfg.enableOuterMs4 and preset is None and normBounds:
        raise ValueError("enableOuterMs4=True requires a non-None preset (InstrumentationPreset)")


def _countNotesByInstrument(
    allOutNotes: list[NoteEvent], graph: CandidateNoteGraph, preset: InstrumentationPreset | None,
) -> dict[str, int]:
    counts: dict[str, int] = {k: 0 for k in graph.notesPerInstrument}
    if preset is not None:
        for inst in preset.instruments:
            counts.setdefault(inst.id, 0)
    for n in allOutNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return counts


def runDualClockBus(
    graph: CandidateNoteGraph, hotDb: HotSpectralDB, multiBasis: MultiDynamicBasis,
    barBounds: list[tuple[int, float, float]], hallProfile: HallAcousticProfile, cqtCfg: CQTConfig,
    codecProfile: CodecProfile = "none", empiricalWeights: np.ndarray | None = None,
    preset: InstrumentationPreset | None = None, exportCfg: ExportConfig | None = None,
    musescorePath: Path | None = None, ffmpegPath: Path | None = None,
    config: DualClockBusConfig | None = None, stateTensor: Any | None = None, recordBaseline: bool = True,
) -> tuple[CandidateNoteGraph, DualClockBusReport]:
    """Full stateless Dual-Clock Von Neumann Single-Bus (`I/2` Inner Fast Bus + Optional Outer MS4 Checkpoint Bus)."""
    cfg = config or DualClockBusConfig()
    if "codecBandwidthHz" not in cfg.robConfig.model_fields_set:
        stBw = getattr(stateTensor, "codecBandwidthHz", None) if stateTensor is not None else None
        bwHz = float(np.clip(float(stBw), 1500.0, 24000.0)) if (stBw is not None and codecProfile == "none") else resolveRobCodecBandwidthHz(codecProfile, cqtCfg.sampleRate)
        cfg = cfg.model_copy(update={"robConfig": cfg.robConfig.model_copy(update={"codecBandwidthHz": bwHz})})
    weights = computeCodecCqtWeights(cqtCfg, codecProfile, empiricalWeights=empiricalWeights)
    normBounds = _normalizeBarBounds(barBounds)
    _validateBusInputs(graph, hotDb, weights, cfg, preset, normBounds)
    barNotesInit, outsideNotes = _partitionNotesByBar(graph.notes, normBounds)
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] = {}

    carryInByBar, prevNotesInByBar, barNotesRefined, barTraces, barSolves = _runClock1InnerChain(
        normBounds, barNotesInit, hotDb, multiBasis, cqtCfg, hallProfile, weights, cfg,
        preset=preset, tplCache=tplCache, stateTensor=stateTensor,
    )
    if stateTensor is not None and recordBaseline and normBounds:
        _recordFrozenBaselineToStateTensor(stateTensor, normBounds, barSolves, carryInByBar, hotDb.vCqt.shape[0], hotDb=hotDb, cqtCfg=cqtCfg)
    outerRounds = outerChecked = outerRolledBack = 0
    surrGapBefore = surrGapAfter = None
    if cfg.enableOuterMs4 and preset is not None and normBounds:
        outerRounds, outerChecked, outerRolledBack, surrGapBefore, surrGapAfter = _runClock2OuterCheckpoint(
            graph, normBounds, barNotesInit, barNotesRefined, barTraces, barSolves,
            carryInByBar, prevNotesInByBar, hotDb, multiBasis, hallProfile,
            cqtCfg, codecProfile, weights, preset, exportCfg, musescorePath, ffmpegPath, cfg,
            tplCache=tplCache, stateTensor=stateTensor,
        )

    allOutNotes, orderedTraces = _mergeBarNotesDedup(outsideNotes, normBounds, barNotesRefined, barTraces)
    countsPerInst = _countNotesByInstrument(allOutNotes, graph, preset)
    outGraph = graph.model_copy(update={"notes": allOutNotes, "notesPerInstrument": countsPerInst})
    return outGraph, _buildBusReport(orderedTraces, outerRounds, outerChecked, outerRolledBack, surrGapBefore, surrGapAfter)
