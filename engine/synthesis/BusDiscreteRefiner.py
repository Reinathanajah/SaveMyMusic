from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import NoteEvent
from engine.spectral.EigenNewton import HotSpectralDB
from engine.synthesis.BusMissingNoteRecovery import (  # noqa: F401  (re-exported)
    _computePitchHarmonicComb,
    _stage3MissingNoteRecovery,
)
from engine.synthesis.BusModels import DualClockBusConfig, _InnerSolveResult
from engine.synthesis.BusPhysics import (
    _buildCarryoverMatrix,
    _hallDecayPerBin,
    _makeEqGainCurve,
    _materializeSpecOutputs,
    _midiToCqtBin,
    _sliceBarFactors,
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
    tplCache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float]] | None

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
            resObj.fac,
            resObj.sFinal,
            resObj.alphaDry,
            resObj.betaHall,
            resObj.betaCarry,
            self.gainCurve,
            self.vCarryRaw,
            self.gammaF,
        )
        resObj.vHatUnweighted = vHat
        resObj.vSurrDryTail = vDt
        resObj.carryOut = cOut
        return resObj

    def localWindowResidual(
        self,
        vHatMat: np.ndarray,
        f0L: int,
        f1L: int,
        bLo: int = 0,
        bHi: int | None = None,
    ) -> float:
        bh = self.F if bHi is None else min(self.F, bHi)
        bl = max(0, bLo)
        wSl = self.weights[bl:bh, None]
        ySl = wSl * self.vObsBar[bl:bh, f0L:f1L]
        yn = float(np.linalg.norm(ySl))
        if yn < 1e-8:
            return 0.0
        hSl = wSl * vHatMat[bl:bh, f0L:f1L]
        return float(np.linalg.norm(ySl - hSl) / (yn + 1e-9))

    def nominalVHat(self, resObj: _InnerSolveResult) -> np.ndarray:
        if resObj.fac is None:
            return self.ensureMaterialized(resObj).vHatUnweighted
        vh, _, _ = _materializeSpecOutputs(
            resObj.fac,
            resObj.sNominal,
            resObj.alphaDry,
            resObj.betaHall,
            resObj.betaCarry,
            self.gainCurve,
            self.vCarryRaw,
            self.gammaF,
        )
        return vh

    def evalCandidate(self, candNotes: list[NoteEvent]) -> _InnerSolveResult:
        from engine.synthesis.BusInnerSolver import _solveInnerKrasnoselskiiMann

        return _solveInnerKrasnoselskiiMann(
            barNotes=candNotes,
            barStartSec=self.barStartSec,
            vObsBar=self.vObsBar,
            carryVecIn=self.carryVecIn,
            weights=self.weights,
            calGainCurve=self.calGainCurve,
            multiBasis=self.multiBasis,
            cqtCfg=self.cqtCfg,
            hallProfile=self.hallProfile,
            config=self.config,
            eqTiltDb=self.eqTilt,
            materializeSpec=False,
            tplCache=self.tplCache,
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
    nf0G, nf1G = ctx.barF0Global + nf0L, ctx.barF0Global + nf1L
    bCur = int(np.clip(_midiToCqtBin(n.midiPitch, ctx.cqtCfg), 0, F - 1))
    obsWinN = ctx.vObsBar[:, nf0L:nf1L]
    obsPeak = float(np.max(obsWinN)) + 1e-9
    curObsRatio = float(np.mean(obsWinN[max(0, bCur - 1) : min(F, bCur + 2), :])) / (
        float(np.mean(np.max(obsWinN, axis=0))) + 1e-9
    )
    if curObsRatio >= 0.08 and ctx.hotDb.pitchPhaseCoherence(n.midiPitch, nf0G, nf1G) >= 0.72:
        return []

    rWin = np.mean(rPosBar[:, nf0L:nf1L], axis=1)
    obsWinMean = np.mean(obsWinN, axis=1)
    curObsBinE = float(np.max(obsWinMean[max(0, bCur - 1) : min(F, bCur + 2)])) + 1e-9
    ranked: list[tuple[float, float, float, int]] = []
    for dp in (-1, 1, -12, 12):
        pCand = n.midiPitch + dp
        if not (21 <= pCand <= 108):
            continue
        if any(j != idx and m.midiPitch == pCand and abs(m.onsetSec - n.onsetSec) <= 0.040 for j, m in enumerate(notes)):
            continue
        bC = int(np.clip(_midiToCqtBin(pCand, ctx.cqtCfg), 0, F - 1))
        surpC = float(np.max(rWin[max(0, bC - 1) : min(F, bC + 2)]))
        candObsBinE = float(np.max(obsWinMean[max(0, bC - 1) : min(F, bC + 2)]))
        if surpC < 0.03 * obsPeak and candObsBinE < 2.2 * curObsBinE:
            continue
        cohCand = ctx.hotDb.pitchPhaseCoherence(pCand, nf0G, nf1G)
        if cohCand < float(ctx.config.swapPolarCohMin):
            continue
        ranked.append((max(surpC, 0.5 * candObsBinE) * (cohCand * cohCand), cohCand, candObsBinE / curObsBinE, pCand))
    ranked.sort(reverse=True)
    return ranked


def _localSwapBandDrop(
    ctx: _RefineContext,
    cur: _InnerSolveResult,
    trial: _InnerSolveResult,
    pFrom: int,
    pTo: int,
    nf0L: int,
    nf1L: int,
) -> float:
    bCur = int(np.clip(_midiToCqtBin(pFrom, ctx.cqtCfg), 0, ctx.F - 1))
    bC = int(np.clip(_midiToCqtBin(pTo, ctx.cqtCfg), 0, ctx.F - 1))
    bLo, bHi = max(0, min(bCur, bC) - 6), min(ctx.F, max(bCur, bC) + 7)
    return ctx.localWindowResidual(ctx.nominalVHat(cur), nf0L, nf1L, bLo, bHi) - ctx.localWindowResidual(
        ctx.nominalVHat(trial), nf0L, nf1L, bLo, bHi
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
    trialRatioI = float(trial.sFinal[idx] / max(1e-6, float(trial.sNominal[idx])))
    strongDirect = busDrop >= float(ctx.config.swapBusDropMin) and nomDrop >= float(ctx.config.swapNominalDropMin)

    maskedOk = nomDrop >= 0.002 and trial.finalResidual <= cur.finalResidual + 0.004 and cohC >= 0.70
    localBandDrop = 0.0
    if not strongDirect and maskedOk and obsBoost >= 1.8:
        localBandDrop = _localSwapBandDrop(ctx, cur, trial, n.midiPitch, pCand, nf0L, nf1L)
    strongMasked = maskedOk and (
        (localBandDrop >= 0.08 and obsBoost >= 1.8) or (nomDrop >= 0.018 and trialRatioI >= curRatioI + 0.15)
    )
    gain = busDrop + nomDrop + 0.25 * localBandDrop
    return (gain, trial) if (strongDirect or strongMasked) and gain > 0.0 else None


def _stage1PairedSwaps(
    ctx: _RefineContext,
    notes: list[NoteEvent],
    cur: _InnerSolveResult,
) -> tuple[list[NoteEvent], _InnerSolveResult, int]:
    """Stage 1: Paired Pitch Swap (`±1, ±12`) on weak/collapsed notes (max 3 trials/bar)."""
    if not notes:
        return notes, cur, 0
    cur = ctx.ensureMaterialized(cur)
    weakOrder = np.argsort(cur.sFinal / np.maximum(cur.sNominal, 1e-6))
    rPosBar = np.maximum(0.0, ctx.vObsBar - cur.vHatUnweighted)
    swapTrials = 0
    nSwapped = 0
    for idxI in weakOrder[:3]:
        idx = int(idxI)
        if swapTrials >= 3 or idx >= len(notes):
            break
        curRatios = cur.sFinal / np.maximum(cur.sNominal, 1e-6)
        if float(curRatios[idx]) >= float(ctx.config.swapStateRatioMax):
            break
        n = notes[idx]
        nf0L = max(0, min(ctx.tBar - 1, int(round((n.onsetSec - ctx.barStartSec) / ctx.fsec))))
        nf1L = max(nf0L + 1, min(ctx.tBar, int(round((n.offsetSec - ctx.barStartSec) / ctx.fsec))))
        ranked = _rankSwapCandidates(ctx, notes, idx, n, rPosBar, nf0L, nf1L)
        if not ranked:
            continue
        _, cohC, obsBoost, pCand = ranked[0]
        swapTrials += 1
        res = _evaluateSwapTrial(ctx, notes, idx, cur, float(curRatios[idx]), pCand, cohC, obsBoost, nf0L, nf1L)
        if res is not None:
            _, bestSolve = res
            notes[idx] = n.model_copy(update={"midiPitch": pCand, "source": "hybrid_verified"})
            cur = ctx.ensureMaterialized(bestSolve)
            rPosBar = np.maximum(0.0, ctx.vObsBar - cur.vHatUnweighted)
            nSwapped += 1
    return notes, cur, nSwapped


def _findWeakestGhostCandidate(
    ctx: _RefineContext,
    notes: list[NoteEvent],
    cur: _InnerSolveResult,
    triedIds: set[int],
) -> tuple[int, float, float] | None:
    ratios = cur.sFinal / np.maximum(cur.sNominal, 1e-6)
    for candI in np.argsort(ratios):
        ci = int(candI)
        if float(ratios[ci]) >= float(ctx.config.pruneStateRatioMax):
            break
        nChk = notes[ci]
        if id(nChk) in triedIds:
            continue
        nf0L = max(0, min(ctx.tBar - 1, int(round((nChk.onsetSec - ctx.barStartSec) / ctx.fsec))))
        nf1L = max(nf0L + 1, min(ctx.tBar, int(round((nChk.offsetSec - ctx.barStartSec) / ctx.fsec))))
        bP = int(np.clip(_midiToCqtBin(nChk.midiPitch, ctx.cqtCfg), 0, ctx.F - 1))
        obsWin = ctx.vObsBar[:, nf0L:nf1L]
        obsRatio = float(np.mean(obsWin[max(0, bP - 1) : min(ctx.F, bP + 2), :])) / (
            float(np.mean(np.max(obsWin, axis=0))) + 1e-9
        )
        polarCoh = ctx.hotDb.pitchPhaseCoherence(nChk.midiPitch, ctx.barF0Global + nf0L, ctx.barF0Global + nf1L)
        maskedByChord = any(
            j != ci and (nChk.midiPitch - m.midiPitch) in (12, 19, 24) and abs(m.onsetSec - nChk.onsetSec) <= 0.08
            for j, m in enumerate(notes)
        )
        if (maskedByChord and obsRatio >= 0.08 and polarCoh >= 0.50) or (
            (obsRatio >= 0.25 and polarCoh >= 0.62 and float(ratios[ci]) > 0.04)
            or (obsRatio >= 0.12 and polarCoh >= 0.78)
        ):
            triedIds.add(id(nChk))
            continue
        return ci, obsRatio, float(ratios[ci])
    return None


def _stage2GhostPruning(
    ctx: _RefineContext,
    notes: list[NoteEvent],
    cur: _InnerSolveResult,
) -> tuple[list[NoteEvent], _InnerSolveResult, int]:
    """Stage 2: Ghost note pruning via zero-rebuild factor slicing."""
    from engine.synthesis.BusInnerSolver import _solveFromFactors

    if len(notes) < 2 or cur.fac is None:
        return notes, cur, 0
    pruneTrials = 0
    nPruned = 0
    triedIds: set[int] = set()
    while pruneTrials < 3 and len(notes) >= 1 and cur.fac is not None:
        cand = _findWeakestGhostCandidate(ctx, notes, cur, triedIds)
        if cand is None:
            break
        worstIdx, worstObsRatio, worstRatioVal = cand
        triedIds.add(id(notes[worstIdx]))
        pruneTrials += 1
        keepIdx = [j for j in range(len(notes)) if j != worstIdx]
        trial = _solveFromFactors(
            fac=_sliceBarFactors(cur.fac, keepIdx),
            yW=ctx.yW,
            vCarryW=ctx.vCarryW,
            vCarryRaw=ctx.vCarryRaw,
            gainCurve=ctx.gainCurve,
            gammaF=ctx.gammaF,
            config=ctx.config,
            eqTiltDb=ctx.eqTilt,
            materializeSpec=False,
        )
        nomDrop = cur.nominalResidual - trial.nominalResidual
        isClearTrebleGhost = worstRatioVal < 0.12 and worstObsRatio < 0.06 and nomDrop >= 0.0012
        if (nomDrop >= float(ctx.config.pruneNominalDropMin) or isClearTrebleGhost) and (
            trial.finalResidual <= cur.finalResidual + 0.0025
        ):
            notes = [notes[j] for j in keepIdx]
            cur = trial
            nPruned += 1
    return notes, cur, nPruned


def _refineDirtyBarDiscrete(
    barNotes: list[NoteEvent],
    solveCur: _InnerSolveResult,
    barStartSec: float,
    barEndSec: float,
    barF0Global: int,
    vObsBar: np.ndarray,
    hotDb: HotSpectralDB,
    carryVecIn: np.ndarray,
    weights: np.ndarray,
    calGainCurve: np.ndarray,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
    config: DualClockBusConfig,
    prevBarNotes: list[NoteEvent] | None = None,
    tplCache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float]] | None = None,
) -> tuple[list[NoteEvent], _InnerSolveResult, int, int, int]:
    """Strictly monotonic, polar+transient-gated discrete refinement on DIRTY bars ONLY."""
    F, tBar = vObsBar.shape
    gammaF, _ = _hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProfile.rt60Sec, hallProfile.hfDampingRatio)
    gainCurve = calGainCurve * _makeEqGainCurve(F, solveCur.eqTiltDb)
    vCarryRaw = _buildCarryoverMatrix(carryVecIn, gammaF, tBar)
    ctx = _RefineContext(
        barStartSec=barStartSec, barEndSec=barEndSec, barF0Global=barF0Global,
        vObsBar=vObsBar, hotDb=hotDb, carryVecIn=carryVecIn, weights=weights,
        calGainCurve=calGainCurve, multiBasis=multiBasis, cqtCfg=cqtCfg,
        hallProfile=hallProfile, config=config, eqTilt=solveCur.eqTiltDb,
        gammaF=gammaF, gainCurve=gainCurve, yW=weights[:, None] * vObsBar,
        vCarryRaw=vCarryRaw, vCarryW=(weights * gainCurve)[:, None] * vCarryRaw,
        tplCache=tplCache,
    )
    notes = [n.model_copy() for n in barNotes]
    notes, cur, nSwapped = _stage1PairedSwaps(ctx, notes, solveCur)
    notes, cur, nPruned = _stage2GhostPruning(ctx, notes, cur)
    notes, cur, nAdded = _stage3MissingNoteRecovery(ctx, notes, cur, prevBarNotes)
    return notes, ctx.ensureMaterialized(cur), nPruned, nSwapped, nAdded
