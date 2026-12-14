from __future__ import annotations

import time

import numpy as np

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import NoteEvent
from engine.spectral.EigenNewton import HotSpectralDB
from engine.synthesis.BusDiscreteRefiner import _refineDirtyBarDiscrete
from engine.synthesis.BusModels import (
    BusBarTrace,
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
        sFinal=sNom,
        sNominal=sNom,
        residualHistory=[round(res0, 6)],
        nominalResidual=res0,
        finalResidual=res0,
        alphaDry=alpha,
        betaHall=beta,
        betaCarry=gamma,
        eqTiltDb=eqTiltDb,
        itersExecuted=0,
        stopReason="empty_bar_carryover",
        stateSignFlips=0,
        vHatUnweighted=vHatUnw,
        vSurrDryTail=vSurrDt,
        carryOut=carryOut,
        fac=fac,
    )


def _kmGramStep(
    sK: np.ndarray,
    Q: np.ndarray,
    cVec: np.ndarray,
    lam: float,
    opGamma: float,
    sMax: float,
) -> np.ndarray | None:
    """One Jacobi-preconditioned Krasnoselskii-Mann `I/2` step, or None on zero curvature."""
    nB = len(sK)
    diagQ = np.diag(Q)
    maxDiag = float(np.max(diagQ)) if nB > 0 else 0.0
    if maxDiag < 1e-12:
        return None
    # Exact Jacobi diagonal preconditioning (`Q_norm = D^{-1/2} Q D^{-1/2}`):
    # ensures bass (sustain_cqt_norm ~ 2.8) and high treble (~ 0.08) converge equally fast!
    safeDiag = np.maximum(diagQ, 1e-10 * maxDiag)
    invSqrtD = 1.0 / np.sqrt(safeDiag)
    qNorm = (Q * invSqrtD[:, None]) * invSqrtD[None, :]
    lNorm = max(1.0, float(np.linalg.eigvalsh(qNorm)[-1]) if nB > 1 else 1.0)
    grad = Q @ sK - cVec
    tResp = np.clip(sK - (opGamma / lNorm) * (grad / safeDiag), 0.0, sMax)
    return (1.0 - lam) * sK + lam * tResp


def _buildGramBlocks(fac: _BarAcousticFactors, vCarryW: np.ndarray, carryNorm2: float):
    nB = len(fac.sNominal)
    G_11 = fac.gDd
    G_12 = 0.5 * ((fac.gDt + fac.gDh) + (fac.gDt + fac.gDh).T)
    G_22 = fac.gTt + fac.gHh + fac.gTh + fac.gTh.T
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
    return G_11, G_12, G_22, c1, c2, cCarry1, cCarry2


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
    G_11, G_12, G_22, c1, c2, cCarry1, cCarry2 = _buildGramBlocks(fac, vCarryW, carryNorm2)

    def _evalFastS(sVec: np.ndarray) -> tuple[float, float, float, float]:
        g11, g12, g22 = float(sVec @ (G_11 @ sVec)), float(sVec @ (G_12 @ sVec)), float(sVec @ (G_22 @ sVec))
        g13, g23 = float(sVec @ cCarry1), float(sVec @ cCarry2)
        G_3 = np.array([[g11, g12, g13], [g12, g22, g23], [g13, g23, carryNorm2]], dtype=np.float64)
        b3 = np.array([float(sVec @ c1), float(sVec @ c2), carryDotY], dtype=np.float64)
        return _solveGramNnls3x3(G_3, b3, yNorm2)

    sNom = fac.sNominal.copy()
    sK = sNom.copy()
    alpha, beta, gamma, res0 = _evalFastS(sK)
    resHistory: list[float] = [round(res0, 6)]

    lam, opGamma, sMax = float(config.dampingLambda), float(config.operatorStepGamma), float(config.maxStateScale)
    prevDelta: np.ndarray | None = None
    signFlips, itersDone, stopReason, resCur = 0, 0, "max_iters", res0

    for it in range(1, int(config.maxInnerIters) + 1):
        Q = (alpha * alpha) * G_11 + (beta * beta) * G_22 + (2.0 * alpha * beta) * G_12
        cVec = alpha * (c1 - gamma * cCarry1) + beta * (c2 - gamma * cCarry2)
        sNext = _kmGramStep(sK, Q, cVec, lam, opGamma, sMax)
        if sNext is None:
            stopReason = "zero_curvature"
            break
        delta = sNext - sK
        if prevDelta is not None:
            sigMask = (np.abs(delta) > 1e-3) & (np.abs(prevDelta) > 1e-3)
            signFlips += int(np.sum(sigMask & ((delta * prevDelta) < 0.0)))
        prevDelta = delta

        aNext, bNext, gNext, resNext = _evalFastS(sNext)
        if lam <= 0.55 and resNext > resCur + 1e-7:
            sMid = 0.5 * (sK + sNext)
            aM, bM, gM, resM = _evalFastS(sMid)
            if resM > resCur:
                stopReason = "monotonic_floor"
                break
            sNext, aNext, bNext, gNext, resNext = sMid, aM, bM, gM, resM

        sK, alpha, beta, gamma, itersDone = sNext, aNext, bNext, gNext, it
        resHistory.append(round(resNext, 6))
        improvement, resCur = resCur - resNext, resNext
        if lam <= 0.55 and abs(improvement) < float(config.hysteresisEps):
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
        sFinal=sK,
        sNominal=sNom,
        residualHistory=resHistory,
        nominalResidual=res0,
        finalResidual=resCur,
        alphaDry=alpha,
        betaHall=beta,
        betaCarry=gamma,
        eqTiltDb=eqTiltDb,
        itersExecuted=itersDone,
        stopReason=stopReason,
        stateSignFlips=signFlips,
        vHatUnweighted=vHatUnw,
        vSurrDryTail=vSurrDt,
        carryOut=carryOut,
        fac=fac,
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
    tplCache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float]] | None = None,
) -> _InnerSolveResult:
    """Core Inner Fast Bus solver implementing Krasnoselskii-Mann `I/2` fixed-point exchange."""
    F, tBar = vObsBar.shape
    gammaF, hfCurve = _hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProfile.rt60Sec, hallProfile.hfDampingRatio)
    gainCurve = calGainCurve * _makeEqGainCurve(F, eqTiltDb)
    yW = weights[:, None] * vObsBar
    vCarryRaw = _buildCarryoverMatrix(carryVecIn, gammaF, tBar)
    vCarryW = (weights * gainCurve)[:, None] * vCarryRaw

    fac = _buildBarFactors(
        barNotes=barNotes,
        barStartSec=barStartSec,
        tBar=tBar,
        yW=yW,
        weights=weights,
        gainCurve=gainCurve,
        multiBasis=multiBasis,
        cqtCfg=cqtCfg,
        hallProfile=hallProfile,
        gammaF=gammaF,
        hfCurve=hfCurve,
        tplCache=tplCache,
    )
    return _solveFromFactors(
        fac=fac,
        yW=yW,
        vCarryW=vCarryW,
        vCarryRaw=vCarryRaw,
        gainCurve=gainCurve,
        gammaF=gammaF,
        config=config,
        eqTiltDb=eqTiltDb,
        materializeSpec=materializeSpec,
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
    tplCache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float]],
) -> _InnerSolveResult:
    """Optional 1-DOF smooth acoustic EQ tilt fit (reuses bar factors -> < 1 ms!)."""
    if not (cfg.enableEqTilt and cfg.maxEqTiltDb > 0.0 and barNotes and solve.fac is not None):
        return solve
    tiltDb = _fitBarEqTiltDb(vObsBar, solve.vHatUnweighted, weights, cfg.maxEqTiltDb)
    if abs(tiltDb) < 0.35:
        return solve
    solveEq = _solveInnerKrasnoselskiiMann(
        barNotes=barNotes,
        barStartSec=barStartSec,
        vObsBar=vObsBar,
        carryVecIn=carryIn,
        weights=weights,
        calGainCurve=calCurve,
        multiBasis=multiBasis,
        cqtCfg=cqtCfg,
        hallProfile=hallProfile,
        config=cfg,
        eqTiltDb=tiltDb,
        materializeSpec=False,
        tplCache=tplCache,
    )
    if not (solveEq.finalResidual < solve.finalResidual - 0.002 and solveEq.fac is not None):
        return solve
    F = vObsBar.shape[0]
    gammaFEq, _ = _hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProfile.rt60Sec, hallProfile.hfDampingRatio)
    gCurveEq = calCurve * _makeEqGainCurve(F, tiltDb)
    vCarryEq = _buildCarryoverMatrix(carryIn, gammaFEq, vObsBar.shape[1])
    vh, vdt, cout = _materializeSpecOutputs(
        solveEq.fac, solveEq.sFinal, solveEq.alphaDry, solveEq.betaHall, solveEq.betaCarry,
        gCurveEq, vCarryEq, gammaFEq,
    )
    solveEq.vHatUnweighted, solveEq.vSurrDryTail, solveEq.carryOut = vh, vdt, cout
    return solveEq


def captureFrozenBarNuisance(
    measureNumber: int,
    barStartSec: float,
    barEndSec: float,
    solve: _InnerSolveResult,
    carryIn: np.ndarray,
    calGainCurve: np.ndarray,
) -> FrozenBarNuisanceState:
    """Snapshot Pass-1 frozen nuisance scalars `(alpha0, beta0, gamma0, eq0, diag_0)` for ROB."""
    F = len(calGainCurve)
    gainCurve = calGainCurve * _makeEqGainCurve(F, solve.eqTiltDb)
    # Frozen per-bin diagonal energy scale `diag_0` (unit-normalized RMS across bins from Pass-1)
    if solve.vHatUnweighted.size > 0 and solve.vHatUnweighted.shape[0] == F:
        binRms = np.sqrt(np.mean(solve.vHatUnweighted * solve.vHatUnweighted, axis=1) + 1e-8)
        diag0 = np.clip(binRms / (float(np.median(binRms)) + 1e-8), 0.5, 2.0).astype(np.float64)
    else:
        diag0 = np.ones(F, dtype=np.float64)
    return FrozenBarNuisanceState(
        measureNumber=int(measureNumber),
        startSec=float(barStartSec),
        endSec=float(barEndSec),
        alphaDry=float(solve.alphaDry),
        betaHall=float(solve.betaHall),
        betaCarry=float(solve.betaCarry),
        eqTiltDb=float(solve.eqTiltDb),
        gainCurve=gainCurve.astype(np.float64, copy=True),
        carryIn=np.asarray(carryIn, dtype=np.float64).copy(),
        carryOut=np.asarray(solve.carryOut, dtype=np.float64).copy(),
        diag0=diag0,
        baselineResidual=float(solve.nominalResidual),
    )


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
) -> tuple[list[NoteEvent], BusBarTrace, _InnerSolveResult]:
    """
    Execute the complete Inner Fast Bus (`I/2` Krasnoselskii-Mann continuous exchange +
    clean-bar freeze + dirty-bar polar/transient-gated refinement) on a single bar.
    """
    t0 = time.perf_counter()
    cfg = config or DualClockBusConfig()
    F, tTot = hotDb.vCqt.shape
    fsec = cqtCfg.frameDurationSec

    f0G = max(0, min(tTot - 1, int(round(barStartSec / fsec))))
    f1G = max(f0G + 1, min(tTot, int(round(barEndSec / fsec))))
    vObsBar = hotDb.vCqt[:, f0G:f1G]
    carryIn = carryVecIn if carryVecIn is not None else np.zeros(F, dtype=np.float64)
    calCurve = calGainCurve if calGainCurve is not None else np.ones(F, dtype=np.float64)
    tplCache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float]] = {}

    solve = _solveInnerKrasnoselskiiMann(
        barNotes=barNotes, barStartSec=barStartSec, vObsBar=vObsBar, carryVecIn=carryIn,
        weights=weights, calGainCurve=calCurve, multiBasis=multiBasis, cqtCfg=cqtCfg,
        hallProfile=hallProfile, config=cfg, eqTiltDb=0.0, materializeSpec=True, tplCache=tplCache,
    )
    solve = _maybeApplyEqTilt(
        solve, barNotes, barStartSec, vObsBar, carryIn, weights, calCurve,
        multiBasis, cqtCfg, hallProfile, cfg, tplCache,
    )

    initialRes = float(solve.residualHistory[0]) if solve.residualHistory else solve.finalResidual
    nominalBefore = solve.nominalResidual
    isDirty = (solve.finalResidual >= float(cfg.dirtyBarThreshold)) or (
        solve.nominalResidual >= float(cfg.dirtyBarThreshold) + 0.06
    )

    outNotes = [n.model_copy() for n in barNotes]
    nPruned = nSwapped = nAdded = 0
    frozen = True

    if isDirty and cfg.enableDiscreteRefinement:
        frozen = False
        candNotes, solveRef, nPruned, nSwapped, nAdded = _refineDirtyBarDiscrete(
            barNotes=outNotes, solveCur=solve, barStartSec=barStartSec, barEndSec=barEndSec,
            barF0Global=f0G, vObsBar=vObsBar, hotDb=hotDb, carryVecIn=carryIn, weights=weights,
            calGainCurve=calCurve, multiBasis=multiBasis, cqtCfg=cqtCfg, hallProfile=hallProfile,
            config=cfg, prevBarNotes=prevBarNotes, tplCache=tplCache,
        )
        robCommitted = True
        if cfg.enableFrozenRob and (nPruned + nSwapped + nAdded) > 0:
            frozenPass1 = captureFrozenBarNuisance(
                measureNumber, barStartSec, barEndSec, solve, carryIn, calCurve
            )
            verdict, _ = evaluateRob4Gate(
                baseNotes=barNotes, specNotes=candNotes, barStartSec=barStartSec, barEndSec=barEndSec,
                vObsBar=vObsBar, weights=weights, hotDb=hotDb, multiBasis=multiBasis, cqtCfg=cqtCfg,
                hallProfile=hallProfile, frozenState=frozenPass1, robCfg=cfg.robConfig, tplCache=tplCache,
            )
            robCommitted = verdict.committed
        if robCommitted:
            outNotes = candNotes
            solve = _InnerSolveResult(
                sFinal=solveRef.sFinal, sNominal=solveRef.sNominal, residualHistory=solve.residualHistory,
                nominalResidual=solveRef.nominalResidual, finalResidual=solveRef.finalResidual,
                alphaDry=solveRef.alphaDry, betaHall=solveRef.betaHall, betaCarry=solveRef.betaCarry,
                eqTiltDb=solveRef.eqTiltDb, itersExecuted=solve.itersExecuted, stopReason=solve.stopReason,
                stateSignFlips=solve.stateSignFlips, vHatUnweighted=solveRef.vHatUnweighted,
                vSurrDryTail=solveRef.vSurrDryTail, carryOut=solveRef.carryOut,
            )
        else:
            nPruned = nSwapped = nAdded = 0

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
