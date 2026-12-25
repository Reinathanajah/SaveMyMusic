from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import InstrumentationPreset, NoteEvent
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.synthesis.BusMissingNoteRecovery import (  # noqa: F401  (re-exported)
    _computePitchHarmonicComb,
    _stage3MissingNoteRecovery,
)
from engine.synthesis.BusModels import (
    _BarAcousticFactors,
    DualClockBusConfig,
    _InnerSolveResult,
    resolveInstrumentPitchBounds,
)
from engine.synthesis.BusPhysics import (
    _buildBarFactors,
    _buildCarryoverMatrix,
    _evaluateBarState,
    _hallDecayPerBin,
    _makeEqGainCurve,
    _materializeSpecOutputs,
    _midiToCqtBin,
    _sliceBarFactors,
    _solveGramNnls3x3,
)


def _instrumentPitchBounds(instrumentId: str, preset: InstrumentationPreset | None) -> tuple[int, int]:
    return resolveInstrumentPitchBounds(instrumentId, preset, rejectUnknownWithPreset=True)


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
    g11M, g12M = fac.gDd, 0.5 * ((fac.gDt + fac.gDh) + (fac.gDt + fac.gDh).T)
    g22M = fac.gTt + fac.gHh + fac.gTh + fac.gTh.T
    c1, c2 = fac.cD, fac.cT + fac.cH
    cC1 = np.sum((fac.uDry.T @ vCarryW) * fac.eDry, axis=1) if carryNorm2 > 1e-12 else np.zeros(nB)
    cC2 = (np.sum((fac.uTail.T @ vCarryW) * fac.eTail, axis=1) + np.sum((fac.uHall.T @ vCarryW) * fac.eHall, axis=1)) if carryNorm2 > 1e-12 else np.zeros(nB)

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


@dataclass
class _RefineContext:
    barStartSec: float
    barEndSec: float
    barF0Global: int
    vObsBar: np.ndarray
    hotDb: HotSpectralDB
    carryVecIn: np.ndarray
    weights: np.ndarray
    calGainCurve: np.ndarray
    multiBasis: MultiDynamicBasis
    cqtCfg: CQTConfig
    hallProfile: HallAcousticProfile
    config: DualClockBusConfig
    eqTilt: float
    gammaF: np.ndarray
    gainCurve: np.ndarray
    yW: np.ndarray
    vCarryRaw: np.ndarray
    vCarryW: np.ndarray
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] | None
    preset: InstrumentationPreset | None = None
    solveCandidateFn: Callable[[list[NoteEvent]], _InnerSolveResult] | None = None
    solveFactorsFn: Callable[[_BarAcousticFactors], _InnerSolveResult] | None = None

    @property
    def F(self) -> int:
        return self.vObsBar.shape[0]

    @property
    def tBar(self) -> int:
        return self.vObsBar.shape[1]

    @property
    def fsec(self) -> float:
        return self.cqtCfg.frameDurationSec

    def ensureMaterialized(self, resObj: _InnerSolveResult) -> _InnerSolveResult:
        if resObj.vHatUnweighted.size > 0 or resObj.fac is None:
            return resObj
        vHat, vDt, cOut = _materializeSpecOutputs(
            resObj.fac, resObj.sFinal, resObj.alphaDry, resObj.betaHall,
            resObj.betaCarry, self.gainCurve, self.vCarryRaw, self.gammaF,
        )
        return replace(resObj, vHatUnweighted=vHat, vSurrDryTail=vDt, carryOut=cOut)

    def localWindowResidual(
        self, vHatMat: np.ndarray, f0L: int, f1L: int, bLo: int = 0, bHi: int | None = None,
    ) -> float:
        bh = self.F if bHi is None else min(self.F, bHi)
        bl = max(0, bLo)
        wSl = self.weights[bl:bh, None]
        ySl = wSl * self.vObsBar[bl:bh, f0L:f1L]
        hSl = wSl * vHatMat[bl:bh, f0L:f1L]
        yn = float(np.linalg.norm(ySl))
        if yn < 1e-8:
            hn = float(np.linalg.norm(hSl))
            return 0.0 if hn < 1e-8 else float(hn / (hn + 1.0))
        return float(np.linalg.norm(ySl - hSl) / (yn + 1e-9))

    def nominalVHat(self, resObj: _InnerSolveResult) -> np.ndarray:
        """Gauge-invariant nominal reconstruction fitted directly at `resObj.sNominal`."""
        if resObj.fac is None:
            return self.ensureMaterialized(resObj).vHatUnweighted
        alphaNom, betaNom, gammaNom, _, _, _ = _evaluateBarState(
            resObj.sNominal, resObj.fac, self.yW, self.vCarryW
        )
        vh, _, _ = _materializeSpecOutputs(
            resObj.fac, resObj.sNominal, alphaNom, betaNom, gammaNom,
            self.gainCurve, self.vCarryRaw, self.gammaF,
        )
        return vh

    def evalFactors(self, fac: _BarAcousticFactors) -> _InnerSolveResult:
        if self.solveFactorsFn is not None:
            return self.solveFactorsFn(fac)
        return _solveFactorsLocal(
            fac, self.yW, self.vCarryW, self.vCarryRaw, self.gainCurve, self.gammaF, self.config, self.eqTilt
        )

    def evalCandidate(self, candNotes: list[NoteEvent]) -> _InnerSolveResult:
        if self.solveCandidateFn is not None:
            return self.solveCandidateFn(candNotes)
        gammaF, hfCurve = _hallDecayPerBin(
            self.F, self.fsec, self.hallProfile.rt60Sec, self.hallProfile.hfDampingRatio
        )
        fac = _buildBarFactors(
            candNotes, self.barStartSec, self.tBar, self.yW, self.weights, self.gainCurve,
            self.multiBasis, self.cqtCfg, hallProfile=self.hallProfile,
            gammaF=gammaF, hfCurve=hfCurve, tplCache=self.tplCache,
        )
        return self.evalFactors(fac)


def _hasSameInstrumentCollision(notes: list[NoteEvent], idx: int, n: NoteEvent, pCand: int) -> bool:
    return any(
        j != idx and m.instrumentId == n.instrumentId and m.midiPitch == pCand and abs(m.onsetSec - n.onsetSec) <= 0.040
        for j, m in enumerate(notes)
    )


def _rankSwapCandidates(
    ctx: _RefineContext,
    notes: list[NoteEvent],
    idx: int,
    n: NoteEvent,
    rPosBar: np.ndarray,
    nf0L: int,
    nf1L: int,
) -> list[tuple[float, float, float, int]]:
    F = ctx.F
    if ctx.tBar == 0 or nf1L <= nf0L:
        return []
    nf0G, nf1G = ctx.barF0Global + nf0L, ctx.barF0Global + nf1L
    bCur = int(np.clip(_midiToCqtBin(n.midiPitch, ctx.cqtCfg), 0, F - 1))
    obsWinN = ctx.vObsBar[:, nf0L:nf1L]
    if not np.all(np.isfinite(obsWinN)):
        return []
    obsPeak = float(np.max(obsWinN)) + 1e-9
    curObsRatio = float(np.mean(obsWinN[max(0, bCur - 1) : min(F, bCur + 2), :])) / (
        float(np.mean(np.max(obsWinN, axis=0))) + 1e-9
    )
    curCoh = float(ctx.hotDb.pitchPhaseCoherence(n.midiPitch, nf0G, nf1G))
    if math.isfinite(curCoh) and curObsRatio >= 0.08 and curCoh >= 0.72:
        return []

    rWin = np.mean(rPosBar[:, nf0L:nf1L], axis=1)
    obsWinMean = np.mean(obsWinN, axis=1)
    curObsBinE = float(np.max(obsWinMean[max(0, bCur - 1) : min(F, bCur + 2)])) + 1e-9
    loMidi, hiMidi = _instrumentPitchBounds(n.instrumentId, ctx.preset)
    ranked: list[tuple[float, float, float, int]] = []
    for dp in (-1, 1, -12, 12):
        pCand = n.midiPitch + dp
        if not (loMidi <= pCand <= hiMidi) or _hasSameInstrumentCollision(notes, idx, n, pCand):
            continue
        bC = int(np.clip(_midiToCqtBin(pCand, ctx.cqtCfg), 0, F - 1))
        surpC = float(np.max(rWin[max(0, bC - 1) : min(F, bC + 2)]))
        candObsBinE = float(np.max(obsWinMean[max(0, bC - 1) : min(F, bC + 2)]))
        if surpC < 0.03 * obsPeak and candObsBinE < 2.2 * curObsBinE:
            continue
        cohCand = float(ctx.hotDb.pitchPhaseCoherence(pCand, nf0G, nf1G))
        if not math.isfinite(cohCand) or cohCand < float(ctx.config.swapPolarCohMin):
            continue
        ranked.append((max(surpC, 0.5 * candObsBinE) * (cohCand * cohCand), cohCand, candObsBinE / curObsBinE, pCand))
    ranked.sort(reverse=True)
    return ranked


def _pitchHarmonicBins(pitches: tuple[int, ...], cqtCfg: CQTConfig, nBins: int) -> list[int]:
    bpo = float(cqtCfg.binsPerOctave)
    bins: set[int] = set()
    for p in pitches:
        b0 = _midiToCqtBin(p, cqtCfg)
        for mult in (1, 2, 3):
            hb = int(round(b0 + bpo * math.log2(mult)))
            for off in (-2, -1, 0, 1, 2):
                if 0 <= hb + off < nBins:
                    bins.add(hb + off)
    return sorted(bins)


def _localBinsResidual(ctx: _RefineContext, vHatMat: np.ndarray, f0L: int, f1L: int, bins: list[int]) -> float:
    if not bins or f1L <= f0L:
        return 0.0
    wSl = ctx.weights[bins, None]
    ySl = wSl * ctx.vObsBar[bins, f0L:f1L]
    hSl = wSl * vHatMat[bins, f0L:f1L]
    yn = float(np.linalg.norm(ySl))
    if yn < 1e-8:
        hn = float(np.linalg.norm(hSl))
        return 0.0 if hn < 1e-8 else float(hn / (hn + 1.0))
    return float(np.linalg.norm(ySl - hSl) / (yn + 1e-9))


def _localSwapBandDrop(
    ctx: _RefineContext,
    cur: _InnerSolveResult,
    trial: _InnerSolveResult,
    pFrom: int,
    pTo: int,
    nf0L: int,
    nf1L: int,
) -> float:
    """Measure local drop strictly across `(f0, 2f0, 3f0)` narrow harmonic bands of `pFrom` and `pTo`."""
    bins = _pitchHarmonicBins((pFrom, pTo), ctx.cqtCfg, ctx.F)
    return _localBinsResidual(ctx, ctx.nominalVHat(cur), nf0L, nf1L, bins) - _localBinsResidual(
        ctx, ctx.nominalVHat(trial), nf0L, nf1L, bins
    )


def _evaluateSwapTrial(
    ctx: _RefineContext,
    notes: list[NoteEvent],
    idx: int,
    cur: _InnerSolveResult,
    curRatioI: float,
    pCand: int,
    cohC: float,
    obsBoost: float,
    nf0L: int,
    nf1L: int,
) -> tuple[float, _InnerSolveResult] | None:
    n = notes[idx]
    candList = list(notes)
    candList[idx] = n.model_copy(update={"midiPitch": pCand, "source": "hybrid_verified"})
    trial = ctx.evalCandidate(candList)
    busDrop = cur.finalResidual - trial.finalResidual
    nomDrop = cur.nominalResidual - trial.nominalResidual
    if not math.isfinite(busDrop + nomDrop):
        return None
    if busDrop >= float(ctx.config.swapBusDropMin) and nomDrop >= float(ctx.config.swapNominalDropMin):
        return (busDrop + nomDrop, trial)
    if nomDrop < 0.002 or trial.finalResidual > cur.finalResidual + 0.004 or cohC < 0.70:
        return None
    trialRatioI = float(trial.sFinal[idx] / max(1e-6, float(trial.sNominal[idx])))
    localBandDrop = _localSwapBandDrop(ctx, cur, trial, n.midiPitch, pCand, nf0L, nf1L) if obsBoost >= 1.8 else 0.0
    if (localBandDrop >= 0.08 and obsBoost >= 1.8) or (nomDrop >= 0.018 and trialRatioI >= curRatioI + 0.15):
        gain = busDrop + nomDrop + 0.25 * localBandDrop
        return (gain, trial) if gain > 0.0 else None
    return None


def _noteFrameBounds(ctx: _RefineContext, n: NoteEvent) -> tuple[int, int] | None:
    if ctx.tBar <= 0:
        return None
    rawF0 = int(round((n.onsetSec - ctx.barStartSec) / ctx.fsec))
    rawF1 = int(round((n.offsetSec - ctx.barStartSec) / ctx.fsec))
    if rawF1 <= 0 or rawF0 >= ctx.tBar:
        return None
    nf0L = max(0, rawF0)
    return nf0L, max(nf0L + 1, min(ctx.tBar, rawF1))


def _stage1PairedSwaps(
    ctx: _RefineContext,
    notes: list[NoteEvent],
    cur: _InnerSolveResult,
) -> tuple[list[NoteEvent], _InnerSolveResult, int]:
    """Stage 1: Strictly monotonic Paired Pitch Swap (`±1, ±12`) checking top-2 candidates."""
    if not notes or ctx.tBar == 0 or len(cur.sFinal) != len(notes):
        return notes, cur, 0
    cur = ctx.ensureMaterialized(cur)
    rPosBar = np.maximum(0.0, ctx.vObsBar - cur.vHatUnweighted)
    swapTrials, nSwapped = 0, 0
    triedIdxs: set[int] = set()
    while swapTrials < 3:
        curRatios = cur.sFinal / np.maximum(cur.sNominal, 1e-6)
        candIdxs = [
            int(i) for i in np.argsort(curRatios)
            if int(i) not in triedIdxs and float(curRatios[int(i)]) < float(ctx.config.swapStateRatioMax)
        ]
        if not candIdxs:
            break
        idx = candIdxs[0]
        triedIdxs.add(idx)
        n = notes[idx]
        bounds = _noteFrameBounds(ctx, n)
        if bounds is None:
            continue
        nf0L, nf1L = bounds
        ranked = _rankSwapCandidates(ctx, notes, idx, n, rPosBar, nf0L, nf1L)
        for _, cohC, obsBoost, pCand in ranked[:2]:
            if swapTrials >= 3:
                break
            swapTrials += 1
            res = _evaluateSwapTrial(ctx, notes, idx, cur, float(curRatios[idx]), pCand, cohC, obsBoost, nf0L, nf1L)
            if res is not None:
                notes[idx] = n.model_copy(update={"midiPitch": pCand, "source": "hybrid_verified"})
                cur = ctx.ensureMaterialized(res[1])
                rPosBar = np.maximum(0.0, ctx.vObsBar - cur.vHatUnweighted)
                nSwapped += 1
                break
    return notes, cur, nSwapped


def _isProtectedFromPrune(obsRatio: float, polarCoh: float, ratioVal: float, isOvertone: bool) -> bool:
    if not (math.isfinite(obsRatio) and math.isfinite(polarCoh)):
        return True
    if isOvertone:
        return obsRatio >= 0.45 and polarCoh >= 0.88 and ratioVal >= 0.12
    return (obsRatio >= 0.25 and polarCoh >= 0.62 and ratioVal > 0.04) or (obsRatio >= 0.12 and polarCoh >= 0.78)


def _isOvertoneOfActiveLower(notes: list[NoteEvent], ratios: np.ndarray, ci: int, nChk: NoteEvent) -> bool:
    return any(
        j != ci and (nChk.midiPitch - m.midiPitch) in (12, 19, 24)
        and abs(m.onsetSec - nChk.onsetSec) <= 0.08 and float(ratios[j]) >= 0.25
        for j, m in enumerate(notes)
    )


def _findWeakestGhostCandidate(
    ctx: _RefineContext,
    notes: list[NoteEvent],
    cur: _InnerSolveResult,
    triedIndices: set[int],
    protectedIndices: set[int] | None = None,
) -> tuple[int, float, float] | None:
    if not notes or ctx.tBar == 0 or len(cur.sFinal) != len(notes):
        return None
    prot = protectedIndices or set()
    ratios = cur.sFinal / np.maximum(cur.sNominal, 1e-6)
    for candI in np.argsort(ratios):
        ci = int(candI)
        if float(ratios[ci]) >= float(ctx.config.pruneStateRatioMax):
            break
        nChk = notes[ci]
        if ci in triedIndices or ci in prot or nChk.source == "hybrid_verified":
            continue
        bounds = _noteFrameBounds(ctx, nChk)
        if bounds is None:
            triedIndices.add(ci)
            continue
        nf0L, nf1L = bounds
        obsWin = ctx.vObsBar[:, nf0L:nf1L]
        if not np.all(np.isfinite(obsWin)):
            triedIndices.add(ci)
            continue
        bP = int(np.clip(_midiToCqtBin(nChk.midiPitch, ctx.cqtCfg), 0, ctx.F - 1))
        obsRatio = float(np.mean(obsWin[max(0, bP - 1) : min(ctx.F, bP + 2), :])) / (
            float(np.mean(np.max(obsWin, axis=0))) + 1e-9
        )
        polarCoh = float(ctx.hotDb.pitchPhaseCoherence(nChk.midiPitch, ctx.barF0Global + nf0L, ctx.barF0Global + nf1L))
        if _isProtectedFromPrune(obsRatio, polarCoh, float(ratios[ci]), _isOvertoneOfActiveLower(notes, ratios, ci, nChk)):
            triedIndices.add(ci)
            continue
        return ci, obsRatio, float(ratios[ci])
    return None


def _shouldAcceptPrune(
    note: NoteEvent, cur: _InnerSolveResult, trial: _InnerSolveResult,
    worstObsRatio: float, worstRatioVal: float, cfg: DualClockBusConfig,
) -> bool:
    if not (math.isfinite(trial.finalResidual) and trial.finalResidual < cur.finalResidual):
        return False
    nomDrop = cur.nominalResidual - trial.nominalResidual
    isClearTrebleGhost = (note.midiPitch >= 72) and worstRatioVal < 0.12 and worstObsRatio < 0.06 and nomDrop >= 0.0012
    return nomDrop >= float(cfg.pruneNominalDropMin) or isClearTrebleGhost


def _remapProtectedAfterPrune(protected: set[int], prunedIdx: int) -> set[int]:
    remapped: set[int] = set()
    for j in protected:
        if j != prunedIdx:
            remapped.add(j - 1 if j > prunedIdx else j)
    return remapped


def _ensureFactorizedForPrune(
    ctx: _RefineContext,
    notes: list[NoteEvent],
    cur: _InnerSolveResult,
) -> _InnerSolveResult:
    return ctx.evalCandidate(notes) if cur.fac is None else cur


def _stage2GhostPruning(
    ctx: _RefineContext,
    notes: list[NoteEvent],
    cur: _InnerSolveResult,
    protectedIndices: set[int] | None = None,
) -> tuple[list[NoteEvent], _InnerSolveResult, int]:
    """Stage 2: Strictly monotonic symmetric ghost note pruning via factor slicing."""
    if not notes or ctx.tBar == 0:
        return notes, cur, 0
    cur = _ensureFactorizedForPrune(ctx, notes, cur)
    pruneTrials, nPruned = 0, 0
    triedIndices: set[int] = set()
    prot = set(protectedIndices or set())
    while pruneTrials < 3 and notes and cur.fac is not None:
        cand = _findWeakestGhostCandidate(ctx, notes, cur, triedIndices, prot)
        if cand is None:
            break
        worstIdx, worstObsRatio, worstRatioVal = cand
        triedIndices.add(worstIdx)
        pruneTrials += 1
        keepIdx = [j for j in range(len(notes)) if j != worstIdx]
        trial = ctx.evalFactors(_sliceBarFactors(cur.fac, keepIdx))
        if _shouldAcceptPrune(notes[worstIdx], cur, trial, worstObsRatio, worstRatioVal, ctx.config):
            notes = [notes[j] for j in keepIdx]
            cur = trial
            nPruned += 1
            triedIndices.clear()
            prot = _remapProtectedAfterPrune(prot, worstIdx)
    return notes, cur, nPruned


def _refineDirtyBarDiscrete(
    barNotes: list[NoteEvent], solveCur: _InnerSolveResult, barStartSec: float, barEndSec: float,
    barF0Global: int, vObsBar: np.ndarray, hotDb: HotSpectralDB, carryVecIn: np.ndarray,
    weights: np.ndarray, calGainCurve: np.ndarray, multiBasis: MultiDynamicBasis, cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile, config: DualClockBusConfig,
    prevBarNotes: list[NoteEvent] | None = None,
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] | None = None,
    preset: InstrumentationPreset | None = None,
    solveCandidateFn: Callable[[list[NoteEvent]], _InnerSolveResult] | None = None,
    solveFactorsFn: Callable[[_BarAcousticFactors], _InnerSolveResult] | None = None,
) -> tuple[list[NoteEvent], _InnerSolveResult, int, int, int]:
    """Strictly monotonic, polar+transient-gated discrete refinement on DIRTY bars ONLY."""
    F, tBar = vObsBar.shape
    notes = [n.model_copy() for n in barNotes]
    if tBar == 0 or not np.all(np.isfinite(vObsBar)):
        return notes, solveCur, 0, 0, 0
    gammaF, _ = _hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProfile.rt60Sec, hallProfile.hfDampingRatio)
    gainCurve = calGainCurve * _makeEqGainCurve(F, solveCur.eqTiltDb)
    vCarryRaw = _buildCarryoverMatrix(carryVecIn, gammaF, tBar)
    ctx = _RefineContext(
        barStartSec=barStartSec, barEndSec=barEndSec, barF0Global=barF0Global,
        vObsBar=vObsBar, hotDb=hotDb, carryVecIn=carryVecIn, weights=weights,
        calGainCurve=calGainCurve, multiBasis=multiBasis, cqtCfg=cqtCfg,
        hallProfile=hallProfile, config=config, eqTilt=solveCur.eqTiltDb,
        gammaF=gammaF, gainCurve=gainCurve, yW=weights[:, None] * vObsBar,
        vCarryRaw=vCarryRaw, vCarryW=weights[:, None] * vCarryRaw,
        tplCache=tplCache, preset=preset,
        solveCandidateFn=solveCandidateFn, solveFactorsFn=solveFactorsFn,
    )
    origPitches = [n.midiPitch for n in notes]
    notes, cur, nSwapped = _stage1PairedSwaps(ctx, notes, solveCur)
    swappedIdxs = {i for i, n in enumerate(notes) if i < len(origPitches) and n.midiPitch != origPitches[i]}
    notes, cur, nPruned = _stage2GhostPruning(ctx, notes, cur, protectedIndices=swappedIdxs)
    notes, cur, nAdded = _stage3MissingNoteRecovery(ctx, notes, cur, prevBarNotes)
    return notes, ctx.ensureMaterialized(cur), nPruned, nSwapped, nAdded
