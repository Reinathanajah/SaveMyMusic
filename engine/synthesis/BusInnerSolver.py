from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import InstrumentationPreset, NoteEvent
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.synthesis.BusModels import (
    BusBarTrace,
    BusStopReason,
    DualClockBusConfig,
    FrozenBarNuisanceState,
    _BarAcousticFactors,
    _InnerSolveResult,
)
from engine.synthesis.BusPhysics import (
    _buildBarFactors,
    _buildCarryoverMatrix,
    _evaluateBarState,
    _fitBarEqTiltDb,
    _hallDecayPerBin,
    _makeEqGainCurve,
    _materializeSpecOutputs,
    _solveGramNnls3x3,
)
from engine.synthesis.BusRobGate import evaluateRob4Gate


def _validateSpectralInputs(
    vObsBar: np.ndarray,
    weights: np.ndarray,
    carryIn: np.ndarray,
    calCurve: np.ndarray,
) -> tuple[int, int]:
    """Validate `[F, T]` observation and `[F]` vectors for shape parity and finiteness."""
    if vObsBar.ndim != 2:
        raise ValueError(f"vObsBar must be 2D [F, T], got shape {vObsBar.shape}")
    F, tBar = vObsBar.shape
    for name, vec in (("weights", weights), ("carryVecIn", carryIn), ("calGainCurve", calCurve)):
        arr = np.asarray(vec, dtype=np.float64)
        if arr.ndim != 1 or len(arr) != F:
            raise ValueError(f"{name} must be 1D of length {F}, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    if not np.all(np.isfinite(vObsBar)):
        raise ValueError("vObsBar contains non-finite values (NaN or Inf)")
    return F, tBar


def _emptyBarResult(
    fac: _BarAcousticFactors,
    yW: np.ndarray,
    vCarryW: np.ndarray,
    vCarryRaw: np.ndarray,
    gainCurve: np.ndarray,
    gammaF: np.ndarray,
    eqTiltDb: float,
) -> _InnerSolveResult:
    sNom = fac.sNominal.copy()
    alpha, beta, gamma, res0, _, _ = _evaluateBarState(sNom, fac, yW, vCarryW)
    vHatUnw, vSurrDt, carryOut = _materializeSpecOutputs(
        fac, sNom, alpha, beta, gamma, gainCurve, vCarryRaw, gammaF
    )
    return _InnerSolveResult(
        sFinal=sNom.copy(), sNominal=sNom, residualHistory=[round(res0, 6)],
        nominalResidual=res0, finalResidual=res0, alphaDry=alpha, betaHall=beta, betaCarry=gamma,
        eqTiltDb=eqTiltDb, itersExecuted=0, stopReason="empty_bar_carryover", stateSignFlips=0,
        vHatUnweighted=vHatUnw, vSurrDryTail=vSurrDt, carryOut=carryOut, fac=fac,
    )


def _kmGramStep(
    sK: np.ndarray,
    qMat: np.ndarray,
    cVec: np.ndarray,
    lam: float,
    opGamma: float,
    sMax: float,
    sMin: float = 0.0,
) -> np.ndarray | None:
    """One Jacobi-preconditioned Krasnoselskii-Mann `I/2` step, or None on zero curvature."""
    if not (0.0 < lam <= 1.0) or not (0.0 < opGamma <= 2.0):
        raise ValueError(f"Invalid KM step params: lam={lam}, opGamma={opGamma}")
    nB = len(sK)
    diagQ = np.diag(qMat)
    maxDiag = float(np.max(diagQ)) if nB > 0 else 0.0
    if maxDiag < 1e-12:
        return None
    safeDiag = np.maximum(diagQ, 1e-10 * maxDiag)
    invSqrtD = 1.0 / np.sqrt(safeDiag)
    qNorm = (qMat * invSqrtD[:, None]) * invSqrtD[None, :]
    lNorm = max(1.0, float(np.linalg.eigvalsh(qNorm)[-1]) if nB > 1 else 1.0)
    grad = qMat @ sK - cVec
    tResp = np.clip(sK - (opGamma / lNorm) * (grad / safeDiag), sMin, sMax)
    return (1.0 - lam) * sK + lam * tResp


def _buildGramBlocks(fac: _BarAcousticFactors, vCarryW: np.ndarray, carryNorm2: float):
    nB = len(fac.sNominal)
    g11Mat = fac.gDd
    g12Mat = 0.5 * ((fac.gDt + fac.gDh) + (fac.gDt + fac.gDh).T)
    g22Mat = fac.gTt + fac.gHh + fac.gTh + fac.gTh.T
    c1 = fac.cD
    c2 = fac.cT + fac.cH
    if carryNorm2 > 1e-12:
        cCarry1 = np.sum((fac.uDry.T @ vCarryW) * fac.eDry, axis=1)
        cCarry2 = (
            np.sum((fac.uTail.T @ vCarryW) * fac.eTail, axis=1)
            + np.sum((fac.uHall.T @ vCarryW) * fac.eHall, axis=1)
        )
    else:
        cCarry1 = np.zeros(nB, dtype=np.float64)
        cCarry2 = np.zeros(nB, dtype=np.float64)
    return g11Mat, g12Mat, g22Mat, c1, c2, cCarry1, cCarry2


def _countSignFlips(delta: np.ndarray, prevDelta: np.ndarray | None) -> int:
    if prevDelta is None:
        return 0
    sigMask = (np.abs(delta) > 1e-3) & (np.abs(prevDelta) > 1e-3)
    return int(np.sum(sigMask & ((delta * prevDelta) < 0.0)))


def _acceptKmTrial(
    sK: np.ndarray,
    sNext: np.ndarray,
    resCur: float,
    lam: float,
    evalFn: Any,
) -> tuple[bool, np.ndarray, float, float, float, float]:
    """Evaluate trial `sNext` with midpoint backtracking when `lam <= 0.55`."""
    aNext, bNext, gNext, resNext = evalFn(sNext)
    if lam <= 0.55 and resNext > resCur + 1e-7:
        sMid = 0.5 * (sK + sNext)
        aM, bM, gM, resM = evalFn(sMid)
        if resM > resCur:
            return False, sK, aM, bM, gM, resM
        return True, sMid, aM, bM, gM, resM
    return True, sNext, aNext, bNext, gNext, resNext


def _solveFromFactors(
    fac: _BarAcousticFactors,
    yW: np.ndarray,
    vCarryW: np.ndarray,
    vCarryRaw: np.ndarray,
    gainCurve: np.ndarray,
    gammaF: np.ndarray,
    config: DualClockBusConfig,
    eqTiltDb: float = 0.0,
    materializeSpec: bool = True,
) -> _InnerSolveResult:
    """Pure Gram-domain Krasnoselskii-Mann `I/2` solver over prebuilt `_BarAcousticFactors`."""
    if len(fac.sNominal) == 0:
        return _emptyBarResult(fac, yW, vCarryW, vCarryRaw, gainCurve, gammaF, eqTiltDb)

    yNorm2 = float(np.sum(yW * yW))
    carryNorm2 = float(np.sum(vCarryW * vCarryW))
    carryDotY = float(np.sum(vCarryW * yW))
    g11Mat, g12Mat, g22Mat, c1, c2, cCarry1, cCarry2 = _buildGramBlocks(fac, vCarryW, carryNorm2)

    def _evalFastS(sVec: np.ndarray) -> tuple[float, float, float, float]:
        g11, g12, g22 = float(sVec @ (g11Mat @ sVec)), float(sVec @ (g12Mat @ sVec)), float(sVec @ (g22Mat @ sVec))
        g13, g23 = float(sVec @ cCarry1), float(sVec @ cCarry2)
        g3Mat = np.array([[g11, g12, g13], [g12, g22, g23], [g13, g23, carryNorm2]], dtype=np.float64)
        b3 = np.array([float(sVec @ c1), float(sVec @ c2), carryDotY], dtype=np.float64)
        return _solveGramNnls3x3(g3Mat, b3, yNorm2)

    sNom = fac.sNominal.copy()
    sK = sNom.copy()
    alpha, beta, gamma, res0 = _evalFastS(sK)
    resHistory: list[float] = [round(res0, 6)]

    lam = float(config.dampingLambda)
    opGamma = float(config.operatorStepGamma)
    sMin = float(getattr(config, "minStateScale", 0.0))
    sMax = float(config.maxStateScale)
    prevDelta: np.ndarray | None = None
    signFlips, itersDone, resCur = 0, 0, res0
    stopReason: BusStopReason = "max_iters"

    for it in range(1, int(config.maxInnerIters) + 1):
        qMat = (alpha * alpha) * g11Mat + (beta * beta) * g22Mat + (2.0 * alpha * beta) * g12Mat
        cVec = alpha * (c1 - gamma * cCarry1) + beta * (c2 - gamma * cCarry2)
        sTrial = _kmGramStep(sK, qMat, cVec, lam, opGamma, sMax, sMin)
        if sTrial is None:
            stopReason = "zero_curvature"
            break
        accepted, sNext, aNext, bNext, gNext, resNext = _acceptKmTrial(sK, sTrial, resCur, lam, _evalFastS)
        if not accepted:
            stopReason = "monotonic_floor"
            break
        delta = sNext - sK
        signFlips += _countSignFlips(delta, prevDelta)
        prevDelta = delta
        sK, alpha, beta, gamma, itersDone = sNext, aNext, bNext, gNext, it
        resHistory.append(round(resNext, 6))
        improvement, resCur = resCur - resNext, resNext
        if lam <= 0.55 and 0.0 <= improvement < float(config.hysteresisEps):
            stopReason = "hysteresis_converged"
            break
        if lam > 0.55 and it >= 3 and float(np.max(np.abs(delta))) < 1e-4:
            stopReason = "fixed_point_reached"
            break

    if materializeSpec:
        vHatUnw, vSurrDt, carryOut = _materializeSpecOutputs(
            fac, sK, alpha, beta, gamma, gainCurve, vCarryRaw, gammaF
        )
    else:
        vHatUnw = np.empty((0, 0), dtype=np.float64)
        vSurrDt = np.empty((0, 0), dtype=np.float64)
        carryOut = np.empty(0, dtype=np.float64)

    return _InnerSolveResult(
        sFinal=sK, sNominal=sNom, residualHistory=resHistory, nominalResidual=res0, finalResidual=resCur,
        alphaDry=alpha, betaHall=beta, betaCarry=gamma, eqTiltDb=eqTiltDb, itersExecuted=itersDone,
        stopReason=stopReason, stateSignFlips=signFlips, vHatUnweighted=vHatUnw, vSurrDryTail=vSurrDt,
        carryOut=carryOut, fac=fac,
    )


def _solveInnerKrasnoselskiiMann(
    barNotes: list[NoteEvent],
    barStartSec: float,
    vObsBar: np.ndarray,
    carryVecIn: np.ndarray,
    weights: np.ndarray,
    calGainCurve: np.ndarray,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
    config: DualClockBusConfig,
    eqTiltDb: float = 0.0,
    materializeSpec: bool = True,
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] | None = None,
    gammaF: np.ndarray | None = None,
    hfCurve: np.ndarray | None = None,
    vCarryRaw: np.ndarray | None = None,
) -> _InnerSolveResult:
    """Core Inner Fast Bus solver implementing Krasnoselskii-Mann `I/2` fixed-point exchange."""
    F, tBar = _validateSpectralInputs(vObsBar, weights, carryVecIn, calGainCurve)
    if gammaF is None or hfCurve is None:
        gammaF, hfCurve = _hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProfile.rt60Sec, hallProfile.hfDampingRatio)
    gainCurve = calGainCurve * _makeEqGainCurve(F, eqTiltDb)
    yW = weights[:, None] * vObsBar
    if vCarryRaw is None:
        vCarryRaw = _buildCarryoverMatrix(carryVecIn, gammaF, tBar)
    vCarryW = weights[:, None] * vCarryRaw

    fac = _buildBarFactors(
        barNotes=barNotes, barStartSec=barStartSec, tBar=tBar, yW=yW, weights=weights,
        gainCurve=gainCurve, multiBasis=multiBasis, cqtCfg=cqtCfg, hallProfile=hallProfile,
        gammaF=gammaF, hfCurve=hfCurve, tplCache=tplCache,
    )
    return _solveFromFactors(
        fac=fac, yW=yW, vCarryW=vCarryW, vCarryRaw=vCarryRaw, gainCurve=gainCurve,
        gammaF=gammaF, config=config, eqTiltDb=eqTiltDb, materializeSpec=materializeSpec,
    )


def _maybeApplyEqTilt(
    solve: _InnerSolveResult,
    barNotes: list[NoteEvent],
    barStartSec: float,
    vObsBar: np.ndarray,
    carryIn: np.ndarray,
    weights: np.ndarray,
    calCurve: np.ndarray,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
    cfg: DualClockBusConfig,
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]],
) -> _InnerSolveResult:
    """Optional 1-DOF smooth acoustic EQ tilt fit (computes hall decay & carryover once)."""
    if not (cfg.enableEqTilt and cfg.maxEqTiltDb > 0.0 and barNotes and solve.fac is not None):
        return solve
    tiltDb = _fitBarEqTiltDb(vObsBar, solve.vHatUnweighted, weights, cfg.maxEqTiltDb)
    if abs(tiltDb) < 0.35:
        return solve
    F, tBar = vObsBar.shape
    gammaFEq, hfCurveEq = _hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProfile.rt60Sec, hallProfile.hfDampingRatio)
    vCarryEq = _buildCarryoverMatrix(carryIn, gammaFEq, tBar)
    solveEq = _solveInnerKrasnoselskiiMann(
        barNotes=barNotes, barStartSec=barStartSec, vObsBar=vObsBar, carryVecIn=carryIn,
        weights=weights, calGainCurve=calCurve, multiBasis=multiBasis, cqtCfg=cqtCfg,
        hallProfile=hallProfile, config=cfg, eqTiltDb=tiltDb, materializeSpec=False,
        tplCache=tplCache, gammaF=gammaFEq, hfCurve=hfCurveEq, vCarryRaw=vCarryEq,
    )
    if not (solveEq.finalResidual < solve.finalResidual - 0.002 and solveEq.fac is not None):
        return solve
    gCurveEq = calCurve * _makeEqGainCurve(F, tiltDb)
    vh, vdt, cout = _materializeSpecOutputs(
        solveEq.fac, solveEq.sFinal, solveEq.alphaDry, solveEq.betaHall, solveEq.betaCarry,
        gCurveEq, vCarryEq, gammaFEq,
    )
    return _InnerSolveResult(
        sFinal=solveEq.sFinal, sNominal=solveEq.sNominal, residualHistory=solveEq.residualHistory,
        nominalResidual=solveEq.nominalResidual, finalResidual=solveEq.finalResidual,
        alphaDry=solveEq.alphaDry, betaHall=solveEq.betaHall, betaCarry=solveEq.betaCarry,
        eqTiltDb=solveEq.eqTiltDb, itersExecuted=solveEq.itersExecuted, stopReason=solveEq.stopReason,
        stateSignFlips=solveEq.stateSignFlips, vHatUnweighted=vh, vSurrDryTail=vdt,
        carryOut=cout, fac=solveEq.fac,
    )


def _computeGaugeScale(solve: _InnerSolveResult) -> float:
    """Normalize bilinear `(k*s, alpha/k, beta/k)` gauge drift back to nominal `s == 1.0`."""
    if solve.sFinal.size == 0 or solve.sFinal.shape != solve.sNominal.shape:
        return 1.0
    activeMask = (solve.sNominal > 1e-8) & (solve.sFinal > 1e-3)
    if not np.any(activeMask):
        return 1.0
    scale = float(np.median(solve.sFinal[activeMask] / solve.sNominal[activeMask]))
    return scale if (math.isfinite(scale) and scale > 1e-4) else 1.0


def captureFrozenBarNuisance(
    measureNumber: int,
    barStartSec: float,
    barEndSec: float,
    solve: _InnerSolveResult,
    carryIn: np.ndarray,
    calGainCurve: np.ndarray,
    baselineJRob: float | None = None,
) -> FrozenBarNuisanceState:
    """Snapshot gauge-normalized Pass-1 frozen nuisance scalars `(alpha0, beta0, gamma0, eq0, diag_0)`."""
    F = len(calGainCurve)
    gainCurve = calGainCurve * _makeEqGainCurve(F, solve.eqTiltDb)
    if solve.vHatUnweighted.ndim == 2 and solve.vHatUnweighted.shape[0] == F and solve.vHatUnweighted.shape[1] > 0:
        binRms = np.sqrt(np.mean(solve.vHatUnweighted * solve.vHatUnweighted, axis=1) + 1e-8)
        diag0 = np.clip(binRms / (float(np.median(binRms)) + 1e-8), 0.5, 2.0).astype(np.float64)
        if not np.all(np.isfinite(diag0)):
            diag0 = np.ones(F, dtype=np.float64)
    else:
        diag0 = np.ones(F, dtype=np.float64)
    gaugeScale = _computeGaugeScale(solve)
    baseJ = float(solve.nominalResidual) if baselineJRob is None else float(baselineJRob)
    return FrozenBarNuisanceState(
        measureNumber=int(measureNumber),
        startSec=float(barStartSec),
        endSec=float(barEndSec),
        alphaDry=float(solve.alphaDry) * gaugeScale,
        betaHall=float(solve.betaHall) * gaugeScale,
        betaCarry=float(solve.betaCarry),
        eqTiltDb=float(solve.eqTiltDb),
        gainCurve=gainCurve.astype(np.float64, copy=True),
        carryIn=np.asarray(carryIn, dtype=np.float64).copy(),
        carryOut=np.asarray(solve.carryOut, dtype=np.float64).copy(),
        diag0=diag0,
        baselineResidual=float(solve.nominalResidual),
        baselineJRob=baseJ,
    )


def _notesDiffer(baseNotes: list[NoteEvent], candNotes: list[NoteEvent]) -> bool:
    return len(baseNotes) != len(candNotes) or any(a != b for a, b in zip(baseNotes, candNotes))


def _runDirtyRefinementWithRob(
    barNotes: list[NoteEvent],
    solve: _InnerSolveResult,
    measureNumber: int,
    barStartSec: float,
    barEndSec: float,
    f0G: int,
    vObsBar: np.ndarray,
    hotDb: HotSpectralDB,
    carryIn: np.ndarray,
    weights: np.ndarray,
    calCurve: np.ndarray,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
    cfg: DualClockBusConfig,
    prevBarNotes: list[NoteEvent] | None,
    preset: InstrumentationPreset | None,
    s0ByNoteKey: dict[tuple[int, int], float] | None,
    nextBarContext: tuple[list[NoteEvent], np.ndarray, FrozenBarNuisanceState] | None,
    cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]],
) -> tuple[list[NoteEvent], _InnerSolveResult, int, int, int]:
    """Run dirty-bar discrete refinement gated by 4-Gate Frozen-Nuisance ROB with atomic rollback."""
    from engine.synthesis.BusDiscreteRefiner import _refineDirtyBarDiscrete

    outNotes = [n.model_copy() for n in barNotes]
    candNotes, solveRef, nPruned, nSwapped, nAdded = _refineDirtyBarDiscrete(
        barNotes=outNotes, solveCur=solve, barStartSec=barStartSec, barEndSec=barEndSec,
        barF0Global=f0G, vObsBar=vObsBar, hotDb=hotDb, carryVecIn=carryIn, weights=weights,
        calGainCurve=calCurve, multiBasis=multiBasis, cqtCfg=cqtCfg, hallProfile=hallProfile,
        config=cfg, prevBarNotes=prevBarNotes, tplCache=cache, preset=preset,
    )
    changed = (nPruned + nSwapped + nAdded) > 0 or _notesDiffer(barNotes, candNotes)
    robCommitted = True
    if cfg.enableFrozenRob and changed:
        frozenPass1 = captureFrozenBarNuisance(
            measureNumber, barStartSec, barEndSec, solve, carryIn, calCurve
        )
        verdict, _ = evaluateRob4Gate(
            baseNotes=barNotes, specNotes=candNotes, barStartSec=barStartSec, barEndSec=barEndSec,
            vObsBar=vObsBar, weights=weights, hotDb=hotDb, multiBasis=multiBasis, cqtCfg=cqtCfg,
            hallProfile=hallProfile, frozenState=frozenPass1, s0ByNoteKey=s0ByNoteKey,
            preset=preset, nextBarContext=nextBarContext, robCfg=cfg.robConfig, tplCache=cache,
        )
        robCommitted = verdict.committed
    if robCommitted and changed:
        return candNotes, solveRef, nPruned, nSwapped, nAdded
    return outNotes, solve, 0, 0, 0


def _sliceValidatedBarObs(
    hotDb: HotSpectralDB, barStartSec: float, barEndSec: float, fsec: float
) -> tuple[int, np.ndarray]:
    """Validate bar time bounds and slice `[F, T_bar]` from `hotDb.vCqt`."""
    if not (math.isfinite(barStartSec) and math.isfinite(barEndSec)):
        raise ValueError(f"Non-finite bar slice bounds: [{barStartSec!r}, {barEndSec!r}]")
    _, tTot = hotDb.vCqt.shape
    if tTot <= 0 or barStartSec < 0.0 or barEndSec <= barStartSec or barStartSec >= tTot * fsec:
        raise ValueError(
            f"Invalid bar slice [{barStartSec}, {barEndSec}] for hotDb frames={tTot} (fsec={fsec})"
        )
    f0G = max(0, min(tTot - 1, int(round(barStartSec / fsec))))
    f1G = max(f0G + 1, min(tTot, int(round(barEndSec / fsec))))
    return f0G, hotDb.vCqt[:, f0G:f1G]


def runInnerFastBusBar(
    barNotes: list[NoteEvent],
    measureNumber: int,
    barStartSec: float,
    barEndSec: float,
    hotDb: HotSpectralDB,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
    weights: np.ndarray,
    carryVecIn: np.ndarray | None = None,
    calGainCurve: np.ndarray | None = None,
    prevBarNotes: list[NoteEvent] | None = None,
    config: DualClockBusConfig | None = None,
    preset: InstrumentationPreset | None = None,
    s0ByNoteKey: dict[tuple[int, int], float] | None = None,
    nextBarContext: tuple[list[NoteEvent], np.ndarray, FrozenBarNuisanceState] | None = None,
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] | None = None,
) -> tuple[list[NoteEvent], BusBarTrace, _InnerSolveResult]:
    """
    Execute the complete Inner Fast Bus (`I/2` Krasnoselskii-Mann continuous exchange +
    clean-bar freeze + dirty-bar polar/transient-gated refinement + 4-Gate ROB).
    """
    t0 = time.perf_counter()
    cfg = config or DualClockBusConfig()
    f0G, vObsBar = _sliceValidatedBarObs(hotDb, barStartSec, barEndSec, cqtCfg.frameDurationSec)
    F = vObsBar.shape[0]
    carryIn = carryVecIn if carryVecIn is not None else np.zeros(F, dtype=np.float64)
    calCurve = calGainCurve if calGainCurve is not None else np.ones(F, dtype=np.float64)
    _validateSpectralInputs(vObsBar, weights, carryIn, calCurve)
    cache = tplCache if tplCache is not None else {}

    solve = _solveInnerKrasnoselskiiMann(
        barNotes=barNotes, barStartSec=barStartSec, vObsBar=vObsBar, carryVecIn=carryIn,
        weights=weights, calGainCurve=calCurve, multiBasis=multiBasis, cqtCfg=cqtCfg,
        hallProfile=hallProfile, config=cfg, eqTiltDb=0.0, materializeSpec=True, tplCache=cache,
    )
    solve = _maybeApplyEqTilt(
        solve, barNotes, barStartSec, vObsBar, carryIn, weights, calCurve,
        multiBasis, cqtCfg, hallProfile, cfg, cache,
    )

    initialRes = float(solve.residualHistory[0]) if solve.residualHistory else solve.finalResidual
    nominalBefore = solve.nominalResidual
    isDirty = (solve.finalResidual >= float(cfg.dirtyBarThreshold)) or (
        solve.nominalResidual >= float(cfg.dirtyBarThreshold) + 0.06
    )
    outNotes = [n.model_copy() for n in barNotes]
    nPruned = nSwapped = nAdded = 0
    frozen = not isDirty

    if isDirty and cfg.enableDiscreteRefinement:
        outNotes, solve, nPruned, nSwapped, nAdded = _runDirtyRefinementWithRob(
            barNotes, solve, measureNumber, barStartSec, barEndSec, f0G, vObsBar, hotDb,
            carryIn, weights, calCurve, multiBasis, cqtCfg, hallProfile, cfg, prevBarNotes,
            preset, s0ByNoteKey, nextBarContext, cache,
        )

    trace = BusBarTrace(
        measureNumber=measureNumber, startSec=round(barStartSec, 4), endSec=round(barEndSec, 4),
        noteCountBefore=len(barNotes), noteCountAfter=len(outNotes), dirty=isDirty, frozen=frozen,
        nominalResidualBefore=round(nominalBefore, 5), nominalResidualAfter=round(solve.nominalResidual, 5),
        initialResidual=round(initialRes, 5), finalResidual=round(solve.finalResidual, 5),
        residualHistory=solve.residualHistory, stateSignFlips=solve.stateSignFlips,
        itersExecuted=solve.itersExecuted, stopReason="clean_freeze" if (frozen and not isDirty) else solve.stopReason,
        alphaDry=round(solve.alphaDry, 5), betaHall=round(solve.betaHall, 5), betaCarry=round(solve.betaCarry, 5),
        eqTiltDb=round(solve.eqTiltDb, 3), elapsedMs=round((time.perf_counter() - t0) * 1000.0, 3),
        notesPruned=nPruned, notesSwapped=nSwapped, notesAdded=nAdded,
    )
    return outNotes, trace, solve
