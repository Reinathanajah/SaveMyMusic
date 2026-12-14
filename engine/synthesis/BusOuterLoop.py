from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CQTConfig, ExportConfig
from engine.coupled.StateTensor import FrozenBarNuisance
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import (
    CodecProfile,
    applyForwardCodecFile,
    computeCodecCqtWeights,
)
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.spectral.EigenNewton import HotSpectralDB
from engine.synthesis.BusInnerSolver import (
    _solveInnerKrasnoselskiiMann,
    captureFrozenBarNuisance,
    runInnerFastBusBar,
)
from engine.synthesis.BusModels import BusBarTrace, DualClockBusConfig, DualClockBusReport, _InnerSolveResult
from engine.synthesis.BusPhysics import (
    _buildCarryoverMatrix,
    _causalExpFilterMatrix,
    _hallDecayPerBin,
    _solveSmallNnls,
)


def _renderBarsMusescoreCqt(
    barSpecs: list[tuple[int, float, float, list[NoteEvent]]],
    baseGraph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile,
    synTuningBins: float,
    exportCfg: ExportConfig | None = None,
    musescorePath: Path | None = None,
    ffmpegPath: Path | None = None,
) -> dict[int, np.ndarray]:
    """Render selected dirty bars in ONE batched `MuseScore4.exe -j` call -> `{measure: V_ms4_cqt}`."""
    if not barSpecs:
        return {}
    outCqts: dict[int, np.ndarray] = {}
    fsec = cqtCfg.frameDurationSec

    with tempfile.TemporaryDirectory(prefix="smm_wp3_outer_") as tmpdir:
        tmp = Path(tmpdir)
        jobs: list[tuple[Path, Path]] = []
        meta: list[tuple[int, int, Path]] = []
        beatsInBar = float(baseGraph.timeSigNum) * (4.0 / float(baseGraph.timeSigDen))
        for measNum, bStart, bEnd, bNotes in barSpecs:
            bDur = max(0.5, bEnd - bStart)
            nFramesTarget = max(1, int(round(bDur / fsec)))
            localNotes = _localizeBarNotes(bNotes, bStart, bDur)
            if not localNotes:
                outCqts[measNum] = np.zeros((cqtCfg.nBins, nFramesTarget), dtype=np.float64)
                continue
            sliceGraph = CandidateNoteGraph(
                presetName=preset.name,
                durationSec=bDur,
                tempoBpm=round(float(np.clip((beatsInBar * 60.0) / bDur, 32.0, 260.0)), 2),
                timeSigNum=baseGraph.timeSigNum,
                timeSigDen=baseGraph.timeSigDen,
                keyFifths=baseGraph.keyFifths,
                keyMode=baseGraph.keyMode,
                notes=localNotes,
                instrumentGains=baseGraph.instrumentGains,
                mixerBypassed=True,
            )
            xmlP, wavP = tmp / f"bar_{measNum:04d}.musicxml", tmp / f"bar_{measNum:04d}.wav"
            writeMusicxmlScore(
                graph=sliceGraph, preset=preset, outMusicxml=xmlP,
                title=f"WP3 Outer Bar {measNum}", exportCfg=exportCfg,
            )
            jobs.append((xmlP, wavP))
            meta.append((measNum, nFramesTarget, wavP))

        if jobs:
            runMusescoreBatch(jobs, musescorePath=musescorePath)
        for measNum, nFramesTarget, wavP in meta:
            outCqts[measNum] = _decodeRenderedBarCqt(
                wavP, nFramesTarget, cqtCfg, codecProfile, synTuningBins, ffmpegPath
            )
    return outCqts


def _localizeBarNotes(bNotes: list[NoteEvent], bStart: float, bDur: float) -> list[NoteEvent]:
    localNotes: list[NoteEvent] = []
    for n in bNotes:
        on = max(0.0, n.onsetSec - bStart)
        off = min(bDur, max(on + 0.05, n.offsetSec - bStart))
        if off > on + 0.02:
            localNotes.append(n.model_copy(update={"onsetSec": round(on, 4), "offsetSec": round(off, 4)}))
    return localNotes


def _decodeRenderedBarCqt(
    wavP: Path,
    nFramesTarget: int,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile,
    synTuningBins: float,
    ffmpegPath: Path | None,
) -> np.ndarray:
    if not wavP.exists():
        return np.zeros((cqtCfg.nBins, nFramesTarget), dtype=np.float64)
    if codecProfile != "none":
        pcm, _ = applyForwardCodecFile(wavP, codecProfile, sampleRate=cqtCfg.sampleRate, ffmpegPath=ffmpegPath)
    else:
        pcm, _ = decodeAudio(wavP, sampleRate=cqtCfg.sampleRate, ffmpegPath=ffmpegPath)
    vSyn = computePhaseInvariantCqt(pcm, cqtCfg, tuning=synTuningBins)
    if vSyn.shape[1] >= nFramesTarget:
        return vSyn[:, :nFramesTarget]
    return np.pad(vSyn, ((0, 0), (0, nFramesTarget - vSyn.shape[1])), mode="constant")


def _evaluateMs4CqtWithHallOperator(
    vObsBar: np.ndarray,
    vMs4Dry: np.ndarray,
    carryVecIn: np.ndarray,
    weights: np.ndarray,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
) -> float:
    """Evaluate real MuseSounds Core CQT through the exact H_{hall,EQ,codec} transfer operator."""
    F, tBar = vObsBar.shape
    T = min(tBar, vMs4Dry.shape[1])
    if T == 0:
        return 0.0
    vObs, vDry = vObsBar[:, :T], vMs4Dry[:, :T]
    gammaF, hfCurve = _hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProfile.rt60Sec, hallProfile.hfDampingRatio)
    vHall = _causalExpFilterMatrix(vDry * hfCurve[:, None], gammaF)
    vCarry = _buildCarryoverMatrix(carryVecIn, gammaF, T)
    wCol = weights[:, None]
    _, _, _, res = _solveSmallNnls(wCol * vObs, wCol * vDry, wCol * vHall, wCol * vCarry)
    return res


def _fitSurrogateCalibrationCurve(
    ms4Cqts: dict[int, np.ndarray],
    surrCqts: dict[int, np.ndarray],
    weights: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Fit smooth frequency transfer calibration curve `g_cal(f)` aligning DeTailStore to real MS4 WAVs."""
    F = len(weights)
    if not ms4Cqts:
        return np.ones(F, dtype=np.float64), 0.0, 0.0

    ms4List: list[np.ndarray] = []
    surrList: list[np.ndarray] = []
    for mNum, vM in ms4Cqts.items():
        vS = surrCqts.get(mNum)
        if vS is None:
            continue
        T = min(vM.shape[1], vS.shape[1])
        if T > 0 and float(np.linalg.norm(vM[:, :T])) > 1e-6 and float(np.linalg.norm(vS[:, :T])) > 1e-6:
            ms4List.append(vM[:, :T] / (float(np.linalg.norm(vM[:, :T])) + 1e-9))
            surrList.append(vS[:, :T] / (float(np.linalg.norm(vS[:, :T])) + 1e-9))
    if not ms4List:
        return np.ones(F, dtype=np.float64), 0.0, 0.0

    mAll, sAll = np.concatenate(ms4List, axis=1), np.concatenate(surrList, axis=1)
    wCol = weights[:, None]
    mW, sW = wCol * mAll, wCol * sAll
    alphaB = float(np.sum(mW * sW) / (np.sum(sW * sW) + 1e-12))
    gapBefore = float(np.linalg.norm(mW - max(0.0, alphaB) * sW) / (np.linalg.norm(mW) + 1e-9))

    mBin, sBin = np.sqrt(np.mean(mAll * mAll, axis=1)), np.sqrt(np.mean(sAll * sAll, axis=1))
    reg = 0.08 * float(np.mean(mBin)) + 1e-6
    rawRatio = (mBin + reg) / (sBin + reg)
    kernel = np.hanning(11)[1:-1]
    kernel /= float(np.sum(kernel))
    smoothRatio = np.convolve(np.pad(rawRatio, 4, mode="edge"), kernel, mode="valid")
    smoothRatio /= float(np.median(smoothRatio)) + 1e-9
    gCal = np.clip(smoothRatio, 0.55, 1.80)

    sCalW = wCol * (gCal[:, None] * sAll)
    alphaA = float(np.sum(mW * sCalW) / (np.sum(sCalW * sCalW) + 1e-12))
    gapAfter = float(np.linalg.norm(mW - max(0.0, alphaA) * sCalW) / (np.linalg.norm(mW) + 1e-9))
    if gapAfter >= gapBefore:
        return np.ones(F, dtype=np.float64), round(gapBefore, 5), round(gapBefore, 5)
    return gCal, round(gapBefore, 5), round(gapAfter, 5)


def _partitionNotesByBar(
    notes: list[NoteEvent],
    barBounds: list[tuple[int, float, float]],
) -> tuple[dict[int, list[NoteEvent]], list[NoteEvent]]:
    barNotesInit: dict[int, list[NoteEvent]] = {m: [] for m, _, _ in barBounds}
    outsideNotes: list[NoteEvent] = []
    for n in notes:
        placed = False
        for idxB, (mNum, bS, bE) in enumerate(barBounds):
            isLast = idxB == len(barBounds) - 1
            if (bS - 1e-6 <= n.onsetSec < bE) or (isLast and bS - 1e-6 <= n.onsetSec <= bE + 0.25):
                barNotesInit[mNum].append(n)
                placed = True
                break
        if not placed:
            outsideNotes.append(n)
    return barNotesInit, outsideNotes


def _runClock1InnerChain(
    barBounds: list[tuple[int, float, float]],
    barNotesInit: dict[int, list[NoteEvent]],
    hotDb: HotSpectralDB,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
    weights: np.ndarray,
    cfg: DualClockBusConfig,
):
    F = hotDb.vCqt.shape[0]
    carryInByBar: dict[int, np.ndarray] = {}
    barNotesRefined: dict[int, list[NoteEvent]] = {}
    barTraces: dict[int, BusBarTrace] = {}
    barSolves: dict[int, _InnerSolveResult] = {}
    prevNotesInByBar: dict[int, list[NoteEvent]] = {}

    carryVec = np.zeros(F, dtype=np.float64)
    prevBarNotesCur: list[NoteEvent] = []
    for mNum, bS, bE in barBounds:
        carryInByBar[mNum] = carryVec.copy()
        prevNotesInByBar[mNum] = list(prevBarNotesCur)
        notesOut, trace, solve = runInnerFastBusBar(
            barNotes=barNotesInit[mNum], measureNumber=mNum, barStartSec=bS, barEndSec=bE,
            hotDb=hotDb, multiBasis=multiBasis, cqtCfg=cqtCfg, hallProfile=hallProfile,
            weights=weights, carryVecIn=carryVec, calGainCurve=None,
            prevBarNotes=prevBarNotesCur, config=cfg,
        )
        barNotesRefined[mNum] = notesOut
        barTraces[mNum] = trace
        barSolves[mNum] = solve
        carryVec = solve.carryOut
        if notesOut:
            prevBarNotesCur = list(notesOut)
    return carryInByBar, prevNotesInByBar, barNotesRefined, barTraces, barSolves


def _runOuterRound2Repass(
    selected: list[tuple[float, int, float, float]],
    barNotesInit: dict[int, list[NoteEvent]],
    barNotesRefined: dict[int, list[NoteEvent]],
    barTraces: dict[int, BusBarTrace],
    barSolves: dict[int, _InnerSolveResult],
    carryInByBar: dict[int, np.ndarray],
    prevNotesInByBar: dict[int, list[NoteEvent]],
    gCal: np.ndarray,
    hotDb: HotSpectralDB,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
    weights: np.ndarray,
    cfg: DualClockBusConfig,
) -> None:
    for _, m, bS, bE in selected:
        notesR2, traceR2, solveR2 = runInnerFastBusBar(
            barNotes=barNotesInit[m], measureNumber=m, barStartSec=bS, barEndSec=bE,
            hotDb=hotDb, multiBasis=multiBasis, cqtCfg=cqtCfg, hallProfile=hallProfile,
            weights=weights, carryVecIn=carryInByBar[m], calGainCurve=gCal,
            prevBarNotes=prevNotesInByBar.get(m), config=cfg,
        )
        if traceR2.nominalResidualAfter <= barTraces[m].nominalResidualAfter + 0.005:
            barNotesRefined[m] = notesR2
            barTraces[m] = traceR2
            barSolves[m] = solveR2


def _verifyAndCommitOuterBars(
    selected: list[tuple[float, int, float, float]],
    ms4ResBefore: dict[int, float],
    ms4AfterCqts: dict[int, np.ndarray],
    barNotesInit: dict[int, list[NoteEvent]],
    barNotesRefined: dict[int, list[NoteEvent]],
    barTraces: dict[int, BusBarTrace],
    carryInByBar: dict[int, np.ndarray],
    hotDb: HotSpectralDB,
    weights: np.ndarray,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
    cfg: DualClockBusConfig,
) -> tuple[int, int]:
    tTot = hotDb.vCqt.shape[1]
    fsec = cqtCfg.frameDurationSec
    checked = 0
    rolledBack = 0
    for _, m, bS, bE in selected:
        checked += 1
        f0G = max(0, min(tTot - 1, int(round(bS / fsec))))
        f1G = max(f0G + 1, min(tTot, int(round(bE / fsec))))
        vObsBar = hotDb.vCqt[:, f0G:f1G]
        rBef = ms4ResBefore[m]
        rAft = (
            _evaluateMs4CqtWithHallOperator(vObsBar, ms4AfterCqts[m], carryInByBar[m], weights, cqtCfg, hallProfile)
            if m in ms4AfterCqts
            else rBef
        )
        rolled = rAft > rBef + float(cfg.outerRollbackTol)
        if rolled:
            barNotesRefined[m] = [n.model_copy() for n in barNotesInit[m]]
            rolledBack += 1
            rAft = rBef
        tr = barTraces[m]
        barTraces[m] = tr.model_copy(
            update={
                "outerChecked": True,
                "outerMs4ResidualBefore": round(rBef, 5),
                "outerMs4ResidualAfter": round(rAft, 5),
                "outerRolledBack": rolled,
                "noteCountAfter": len(barNotesRefined[m]),
                "notesPruned": 0 if rolled else tr.notesPruned,
                "notesSwapped": 0 if rolled else tr.notesSwapped,
                "notesAdded": 0 if rolled else tr.notesAdded,
            }
        )
    return checked, rolledBack


def _runClock2OuterCheckpoint(
    graph: CandidateNoteGraph,
    barBounds: list[tuple[int, float, float]],
    barNotesInit: dict[int, list[NoteEvent]],
    barNotesRefined: dict[int, list[NoteEvent]],
    barTraces: dict[int, BusBarTrace],
    barSolves: dict[int, _InnerSolveResult],
    carryInByBar: dict[int, np.ndarray],
    prevNotesInByBar: dict[int, list[NoteEvent]],
    hotDb: HotSpectralDB,
    multiBasis: MultiDynamicBasis,
    hallProfile: HallAcousticProfile,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile,
    weights: np.ndarray,
    preset: InstrumentationPreset,
    exportCfg: ExportConfig | None,
    musescorePath: Path | None,
    ffmpegPath: Path | None,
    cfg: DualClockBusConfig,
) -> tuple[int, int, int, float | None, float | None]:
    dirtyCandidates = [
        (barTraces[m].nominalResidualBefore, m, bS, bE) for m, bS, bE in barBounds if barTraces[m].dirty
    ]
    dirtyCandidates.sort(reverse=True)
    selected = dirtyCandidates[: int(cfg.topKDirtyBars)]
    if not selected:
        return 0, 0, 0, None, None

    F, tTot = hotDb.vCqt.shape
    fsec = cqtCfg.frameDurationSec
    outerRounds = 1
    ms4Orig = _renderBarsMusescoreCqt(
        barSpecs=[(m, bS, bE, barNotesInit[m]) for _, m, bS, bE in selected],
        baseGraph=graph, preset=preset, cqtCfg=cqtCfg, codecProfile=codecProfile,
        synTuningBins=multiBasis.synTuningBins, exportCfg=exportCfg,
        musescorePath=musescorePath, ffmpegPath=ffmpegPath,
    )
    ms4ResBefore: dict[int, float] = {}
    surrOrig: dict[int, np.ndarray] = {}
    for _, m, bS, bE in selected:
        f0G = max(0, min(tTot - 1, int(round(bS / fsec))))
        f1G = max(f0G + 1, min(tTot, int(round(bE / fsec))))
        vObsBar = hotDb.vCqt[:, f0G:f1G]
        ms4ResBefore[m] = _evaluateMs4CqtWithHallOperator(
            vObsBar, ms4Orig[m], carryInByBar[m], weights, cqtCfg, hallProfile
        )
        sOrig = _solveInnerKrasnoselskiiMann(
            barNotes=barNotesInit[m], barStartSec=bS, vObsBar=vObsBar,
            carryVecIn=carryInByBar[m], weights=weights, calGainCurve=np.ones(F, dtype=np.float64),
            multiBasis=multiBasis, cqtCfg=cqtCfg, hallProfile=hallProfile, config=cfg,
        )
        surrOrig[m] = sOrig.vSurrDryTail

    gCal, surrGapBefore, surrGapAfter = _fitSurrogateCalibrationCurve(ms4Orig, surrOrig, weights)
    if int(cfg.maxOuterRounds) >= 2 and surrGapAfter < surrGapBefore - 1e-4:
        outerRounds = 2
        _runOuterRound2Repass(
            selected, barNotesInit, barNotesRefined, barTraces, barSolves,
            carryInByBar, prevNotesInByBar, gCal, hotDb, multiBasis, cqtCfg, hallProfile, weights, cfg,
        )

    modifiedSpecs = [
        (m, bS, bE, barNotesRefined[m])
        for _, m, bS, bE in selected
        if (barTraces[m].notesPruned + barTraces[m].notesSwapped + barTraces[m].notesAdded) > 0
    ]
    ms4AfterCqts = (
        _renderBarsMusescoreCqt(
            barSpecs=modifiedSpecs, baseGraph=graph, preset=preset, cqtCfg=cqtCfg, codecProfile=codecProfile,
            synTuningBins=multiBasis.synTuningBins, exportCfg=exportCfg,
            musescorePath=musescorePath, ffmpegPath=ffmpegPath,
        )
        if modifiedSpecs
        else {}
    )
    checked, rolledBack = _verifyAndCommitOuterBars(
        selected, ms4ResBefore, ms4AfterCqts, barNotesInit, barNotesRefined,
        barTraces, carryInByBar, hotDb, weights, cqtCfg, hallProfile, cfg,
    )
    return outerRounds, checked, rolledBack, surrGapBefore, surrGapAfter


def _meanOrZero(vals: list[float], ndigits: int) -> float:
    return round(float(np.mean(vals)), ndigits) if vals else 0.0


def _isMonotonicHistory(hist: list[float]) -> bool:
    return all(hist[k + 1] <= hist[k] + 1e-5 for k in range(len(hist) - 1))


def _buildBusReport(
    orderedTraces: list[BusBarTrace],
    outerRounds: int = 0,
    outerChecked: int = 0,
    outerRolledBack: int = 0,
    surrGapBefore: float | None = None,
    surrGapAfter: float | None = None,
) -> DualClockBusReport:
    nBars = len(orderedTraces)
    elapsed = [t.elapsedMs for t in orderedTraces]
    dirty = sum(int(t.dirty) for t in orderedTraces)
    frozen = sum(int(t.frozen) for t in orderedTraces)
    mono = sum(int(_isMonotonicHistory(t.residualHistory)) for t in orderedTraces)
    return DualClockBusReport(
        totalBars=nBars,
        dirtyBarsProcessed=dirty,
        cleanBarsFrozen=frozen,
        meanInnerMsPerBar=_meanOrZero(elapsed, 3),
        maxInnerMsPerBar=round(float(np.max(elapsed)), 3) if elapsed else 0.0,
        meanResidualBefore=_meanOrZero([t.initialResidual for t in orderedTraces], 5),
        meanResidualAfter=_meanOrZero([t.finalResidual for t in orderedTraces], 5),
        meanNominalBefore=_meanOrZero([t.nominalResidualBefore for t in orderedTraces], 5),
        meanNominalAfter=_meanOrZero([t.nominalResidualAfter for t in orderedTraces], 5),
        monotonicBarsRatio=round(mono / max(1, nBars), 4),
        totalStateSignFlips=sum(t.stateSignFlips for t in orderedTraces),
        outerRoundsExecuted=outerRounds,
        outerBarsChecked=outerChecked,
        outerBarsRolledBack=outerRolledBack,
        surrogateGapBefore=surrGapBefore,
        surrogateGapAfter=surrGapAfter,
        totalPruned=sum(t.notesPruned for t in orderedTraces),
        totalSwapped=sum(t.notesSwapped for t in orderedTraces),
        totalAdded=sum(t.notesAdded for t in orderedTraces),
        barTraces=orderedTraces,
    )


def _recordFrozenBaselineToStateTensor(
    stateTensor: Any,
    barBounds: list[tuple[int, float, float]],
    barSolves: dict[int, _InnerSolveResult],
    carryInByBar: dict[int, np.ndarray],
    nBins: int,
) -> None:
    """Populate `StateTensor.busBaseline` with Pass-1 frozen `(alpha0, beta0, gamma0, eq0, diag_0)`."""
    calOnes = np.ones(nBins, dtype=np.float64)
    baselineMap: dict[int, FrozenBarNuisance] = {}
    for mNum, bS, bE in barBounds:
        solve = barSolves[mNum]
        snap = captureFrozenBarNuisance(mNum, bS, bE, solve, carryInByBar[mNum], calOnes)
        baselineMap[mNum] = FrozenBarNuisance(
            measureNumber=snap.measureNumber,
            startSec=snap.startSec,
            endSec=snap.endSec,
            alphaDry=snap.alphaDry,
            betaHall=snap.betaHall,
            betaCarry=snap.betaCarry,
            eqTiltDb=snap.eqTiltDb,
            baselineResidual=snap.baselineResidual,
            carryIn=snap.carryIn,
            carryOut=snap.carryOut,
            diag0=snap.diag0,
        )
    stateTensor.busBaseline = baselineMap
    if "busBaseline" not in getattr(stateTensor, "_writtenSlots", {}):
        stateTensor.commitSlot("busBaseline", "DualClockBus", baselineMap)


def runDualClockBus(
    graph: CandidateNoteGraph,
    hotDb: HotSpectralDB,
    multiBasis: MultiDynamicBasis,
    barBounds: list[tuple[int, float, float]],
    hallProfile: HallAcousticProfile,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile = "none",
    empiricalWeights: np.ndarray | None = None,
    preset: InstrumentationPreset | None = None,
    exportCfg: ExportConfig | None = None,
    musescorePath: Path | None = None,
    ffmpegPath: Path | None = None,
    config: DualClockBusConfig | None = None,
    stateTensor: Any | None = None,
) -> tuple[CandidateNoteGraph, DualClockBusReport]:
    """Full stateless Dual-Clock Von Neumann Single-Bus (`I/2` Inner Fast Bus + Optional Outer MS4 Checkpoint Bus)."""
    cfg = config or DualClockBusConfig()
    weights = computeCodecCqtWeights(cqtCfg, codecProfile, empiricalWeights=empiricalWeights)
    barNotesInit, outsideNotes = _partitionNotesByBar(graph.notes, barBounds)

    carryInByBar, prevNotesInByBar, barNotesRefined, barTraces, barSolves = _runClock1InnerChain(
        barBounds, barNotesInit, hotDb, multiBasis, cqtCfg, hallProfile, weights, cfg
    )
    if stateTensor is not None and barBounds:
        _recordFrozenBaselineToStateTensor(
            stateTensor, barBounds, barSolves, carryInByBar, hotDb.vCqt.shape[0]
        )
    outerRounds = outerChecked = outerRolledBack = 0
    surrGapBefore: float | None = None
    surrGapAfter: float | None = None
    if cfg.enableOuterMs4 and preset is not None and barBounds:
        outerRounds, outerChecked, outerRolledBack, surrGapBefore, surrGapAfter = _runClock2OuterCheckpoint(
            graph, barBounds, barNotesInit, barNotesRefined, barTraces, barSolves,
            carryInByBar, prevNotesInByBar, hotDb, multiBasis, hallProfile,
            cqtCfg, codecProfile, weights, preset, exportCfg, musescorePath, ffmpegPath, cfg,
        )

    allOutNotes = list(outsideNotes)
    orderedTraces: list[BusBarTrace] = []
    for mNum, _, _ in barBounds:
        allOutNotes.extend(barNotesRefined[mNum])
        orderedTraces.append(barTraces[mNum])
    allOutNotes.sort(key=lambda n: (n.onsetSec, n.midiPitch))
    countsPerInst: dict[str, int] = {}
    for n in allOutNotes:
        countsPerInst[n.instrumentId] = countsPerInst.get(n.instrumentId, 0) + 1

    outGraph = graph.model_copy(update={"notes": allOutNotes, "notesPerInstrument": countsPerInst})
    report = _buildBusReport(
        orderedTraces, outerRounds, outerChecked, outerRolledBack, surrGapBefore, surrGapAfter
    )
    return outGraph, report
