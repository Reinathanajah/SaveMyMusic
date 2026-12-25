"""Gram-domain Krasnoselskii-Mann `I/2` solver helpers shared by `BusInnerSolver` & `BusDiscreteRefiner`."""
from __future__ import annotations

from typing import Any

import numpy as np

from engine.synthesis.BusModels import (
    BusStopReason,
    DualClockBusConfig,
    _BarAcousticFactors,
    _InnerSolveResult,
)
from engine.synthesis.BusPhysics import (
    _evaluateBarState,
    _materializeSpecOutputs,
    _solveGramNnls3x3,
)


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


def _solveFactorsLocal(
    fac: _BarAcousticFactors, yW: np.ndarray, vCarryW: np.ndarray, vCarryRaw: np.ndarray,
    gainCurve: np.ndarray, gammaF: np.ndarray, config: DualClockBusConfig, eqTiltDb: float = 0.0,
) -> _InnerSolveResult:
    """Self-contained pure-BusPhysics Gram-domain KM solver (breaks BusInnerSolver cycle)."""
    nB = len(fac.sNominal)
    if nB == 0:
        _, _, gamma0, res0, _, _ = _evaluateBarState(np.zeros(0, dtype=np.float64), fac, yW, vCarryW)
        return _InnerSolveResult(
            sFinal=np.zeros(0, dtype=np.float64), sNominal=np.zeros(0, dtype=np.float64),
            residualHistory=[round(res0, 6)], nominalResidual=res0, finalResidual=res0,
            alphaDry=0.0, betaHall=0.0, betaCarry=gamma0, eqTiltDb=eqTiltDb,
            itersExecuted=0, stopReason="empty_bar_carryover", stateSignFlips=0,
            vHatUnweighted=np.empty((0, 0)), vSurrDryTail=np.empty((0, 0)), carryOut=np.empty(0), fac=fac,
        )
    yNorm2, carryNorm2 = float(np.sum(yW * yW)), float(np.sum(vCarryW * vCarryW))
    carryDotY = float(np.sum(vCarryW * yW))
    g11M, g12M, g22M, c1, c2, cC1, cC2 = _buildGramBlocks(fac, vCarryW, carryNorm2)

    def _evalS(sVec: np.ndarray) -> tuple[float, float, float, float]:
        g3 = np.array([
            [float(sVec @ (g11M @ sVec)), float(sVec @ (g12M @ sVec)), float(sVec @ cC1)],
            [float(sVec @ (g12M @ sVec)), float(sVec @ (g22M @ sVec)), float(sVec @ cC2)],
            [float(sVec @ cC1), float(sVec @ cC2), carryNorm2],
        ], dtype=np.float64)
        return _solveGramNnls3x3(g3, np.array([float(sVec @ c1), float(sVec @ c2), carryDotY]), yNorm2)

    sNom = fac.sNominal.copy()
    sK = sNom.copy()
    alpha, beta, gamma, res0 = _evalS(sK)
    hist, resCur, iters, stopReason = [round(res0, 6)], res0, 0, "max_iters"
    lam, opG = float(config.dampingLambda), float(config.operatorStepGamma)
    sMin, sMax = float(config.minStateScale), float(config.maxStateScale)
    for it in range(1, int(config.maxInnerIters) + 1):
        qM = (alpha * alpha) * g11M + (beta * beta) * g22M + (2.0 * alpha * beta) * g12M
        diag = np.diag(qM)
        if float(np.max(diag)) < 1e-12:
            stopReason = "zero_curvature"
            break
        sProp = np.clip(sK - (opG / np.maximum(diag, 1e-10)) * (qM @ sK - (alpha * (c1 - gamma * cC1) + beta * (c2 - gamma * cC2))), sMin, sMax)
        sNext = (1.0 - lam) * sK + lam * sProp
        aN, bN, gN, resN = _evalS(sNext)
        if lam <= 0.55 and resN > resCur + 1e-7:
            sNext = 0.5 * (sK + sNext)
            aN, bN, gN, resN = _evalS(sNext)
            if resN > resCur:
                stopReason = "monotonic_floor"
                break
        sK, alpha, beta, gamma, iters = sNext, aN, bN, gN, it
        hist.append(round(resN, 6))
        imp, resCur = resCur - resN, resN
        if lam <= 0.55 and 0.0 <= imp < float(config.hysteresisEps):
            stopReason = "hysteresis_converged"
            break
    return _InnerSolveResult(
        sFinal=sK, sNominal=sNom, residualHistory=hist, nominalResidual=res0, finalResidual=resCur,
        alphaDry=alpha, betaHall=beta, betaCarry=gamma, eqTiltDb=eqTiltDb, itersExecuted=iters,
        stopReason=stopReason, stateSignFlips=0, vHatUnweighted=np.empty((0, 0)),
        vSurrDryTail=np.empty((0, 0)), carryOut=np.empty(0), fac=fac,
    )
