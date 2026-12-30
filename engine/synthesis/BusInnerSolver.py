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
from engine.synthesis.BusGramSolver import (  # noqa: F401  (re-exported)
    _acceptKmTrial,
    _buildGramBlocks,
    _countSignFlips,
    _emptyBarResult,
    _kmGramStep,
    _solveFromFactors,
)
from engine.synthesis.BusModels import (
    BusBarTrace,
    BusStopReason,
    DualClockBusConfig,
    FrozenBarNuisanceState,
    _BarAcousticFactors,
    _InnerSolveResult,
)
from engine.synthesis.BusPhysics import (
    _buildBarFactors, _buildCarryoverMatrix, _evaluateBarState, _fitBarEqTiltDb,
    _hallDecayFromProfile, _hallDecayPerBin, _makeEqGainCurve, _materializeSpecOutputs, _solveGramNnls3x3,
)
from engine.synthesis.BusRobGate import evaluateRob4Gate


def extractBusRuntimeGuards(stateTensor: Any | None) -> tuple[dict[tuple[int, int], float] | None, float, float, str, dict[int, list[dict[str, Any]]]]:
    """Extract calibrated S0 map, calibration params, archetype, and DNA sibling probes from StateTensor."""
    if stateTensor is None:
        return None, 1.0, 0.0, "hammered_plucked_poly", {}
    s0Map: dict[tuple[int, int], float] = {}
    for rec in getattr(stateTensor, "posteriors", None) or ():
        sRaw = rec.s0Cal if getattr(rec, "s0Cal", None) is not None else rec.s0Nat
        if sRaw is not None and math.isfinite(float(sRaw)):
            s0Map[(int(rec.midiPitch), int(round(float(rec.onsetSec) / 0.025)))] = float(sRaw)
    probesByBar: dict[int, list[dict[str, Any]]] = {}
    for p in getattr(stateTensor, "dnaSiblingConflictProbes", None) or ():
        if isinstance(p, dict) and "measureNumber" in p:
            probesByBar.setdefault(int(p["measureNumber"]), []).append(p)
    return (
        s0Map or None,
        float(getattr(stateTensor, "s0Temperature", 1.0) or 1.0),
        float(getattr(stateTensor, "s0Bias", 0.0) or 0.0),
        str(getattr(stateTensor, "primaryArchetype", "hammered_plucked_poly") or "hammered_plucked_poly"),
        probesByBar,
    )


def buildNextBarContextFromBaseline(
    nextM: int, nextBounds: tuple[int, float, float] | None, barNotesInit: dict[int, list[NoteEvent]],
    hotDb: HotSpectralDB, cqtCfg: CQTConfig, stateTensor: Any | None,
) -> tuple[list[NoteEvent], np.ndarray, FrozenBarNuisanceState] | None:
    """Build Gate-G4 next-bar context from Wave-3 Pass-1 `StateTensor.busBaseline`."""
    if nextBounds is None or stateTensor is None:
        return None
    bn = (getattr(stateTensor, "busBaseline", None) or {}).get(nextM)
    if bn is None:
        return None
    F, tTot = hotDb.vCqt.shape
    f0 = max(0, min(tTot - 1, int(round(nextBounds[1] / cqtCfg.frameDurationSec))))
    f1 = max(f0 + 1, min(tTot, int(round(nextBounds[2] / cqtCfg.frameDurationSec))))
    st = FrozenBarNuisanceState(
        measureNumber=nextM, startSec=nextBounds[1], endSec=nextBounds[2], alphaDry=bn.alphaDry,
        betaHall=bn.betaHall, betaCarry=bn.betaCarry, eqTiltDb=bn.eqTiltDb,
        gainCurve=_makeEqGainCurve(F, bn.eqTiltDb), carryIn=np.asarray(bn.carryIn, dtype=np.float64),
        carryOut=np.asarray(bn.carryOut, dtype=np.float64),
        diag0=np.asarray(bn.diag0, dtype=np.float64) if bn.diag0 is not None else np.ones(F, dtype=np.float64),
        baselineResidual=bn.baselineResidual, baselineJRob=bn.baselineResidual,
    )
    return list(barNotesInit.get(nextM, ())), hotDb.vCqt[:, f0:f1], st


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
        gammaF, hfCurve = _hallDecayFromProfile(F, cqtCfg.frameDurationSec, hallProfile)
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
    gammaFEq, hfCurveEq = _hallDecayFromProfile(F, cqtCfg.frameDurationSec, hallProfile)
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
    vObsBar: np.ndarray | None = None,
) -> FrozenBarNuisanceState:
    """Snapshot gauge-normalized Pass-1 frozen nuisance scalars with observation-floored `diag_0 >= 1` on surplus bins."""
    F = len(calGainCurve)
    gainCurve = calGainCurve * _makeEqGainCurve(F, solve.eqTiltDb)
    hasHat = solve.vHatUnweighted.ndim == 2 and solve.vHatUnweighted.shape[0] == F and solve.vHatUnweighted.shape[1] > 0
    hasObs = vObsBar is not None and vObsBar.ndim == 2 and vObsBar.shape[0] == F and vObsBar.shape[1] > 0
    if hasHat or hasObs:
        hatRms = np.sqrt(np.mean(solve.vHatUnweighted * solve.vHatUnweighted, axis=1) + 1e-8) if hasHat else np.zeros(F, dtype=np.float64)
        obsRms = np.sqrt(np.mean(vObsBar * vObsBar, axis=1) + 1e-8) if hasObs else hatRms
        binRms = np.maximum(obsRms, hatRms) if hasObs else hatRms
        diag0 = np.clip(binRms / (float(np.median(binRms)) + 1e-8), 0.5, 2.0).astype(np.float64)
        if hasObs:
            diag0 = np.where(obsRms > hatRms, np.maximum(1.0, diag0), diag0)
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
    barNotes: list[NoteEvent], solve: _InnerSolveResult, measureNumber: int, barStartSec: float, barEndSec: float,
    f0G: int, vObsBar: np.ndarray, hotDb: HotSpectralDB, carryIn: np.ndarray, weights: np.ndarray,
    calCurve: np.ndarray, multiBasis: MultiDynamicBasis, cqtCfg: CQTConfig, hallProfile: HallAcousticProfile,
    cfg: DualClockBusConfig, prevBarNotes: list[NoteEvent] | None, preset: InstrumentationPreset | None,
    s0ByNoteKey: dict[tuple[int, int], float] | None,
    nextBarContext: tuple[list[NoteEvent], np.ndarray, FrozenBarNuisanceState] | None,
    cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]],
    s0Temperature: float = 1.0, s0Bias: float = 0.0, archetype: str = "hammered_plucked_poly",
    stateTensor: Any | None = None, dnaSiblingProbes: list[dict[str, Any]] | None = None,
) -> tuple[list[NoteEvent], _InnerSolveResult, int, int, int]:
    """Run dirty-bar discrete refinement gated by 4-Gate Frozen-Nuisance ROB with atomic rollback."""
    from engine.synthesis.BusDiscreteRefiner import _refineDirtyBarDiscrete

    outNotes = [n.model_copy() for n in barNotes]
    candNotes, solveRef, nPruned, nSwapped, nAdded = _refineDirtyBarDiscrete(
        barNotes=outNotes, solveCur=solve, barStartSec=barStartSec, barEndSec=barEndSec,
        barF0Global=f0G, vObsBar=vObsBar, hotDb=hotDb, carryVecIn=carryIn, weights=weights,
        calGainCurve=calCurve, multiBasis=multiBasis, cqtCfg=cqtCfg, hallProfile=hallProfile,
        config=cfg, prevBarNotes=prevBarNotes, tplCache=cache, preset=preset,
        stateTensor=stateTensor, dnaSiblingProbes=dnaSiblingProbes,
    )
    changed = (nPruned + nSwapped + nAdded) > 0 or _notesDiffer(barNotes, candNotes)
    robCommitted = True
    if cfg.enableFrozenRob and changed:
        frozenPass1 = captureFrozenBarNuisance(
            measureNumber, barStartSec, barEndSec, solve, carryIn, calCurve, vObsBar=vObsBar,
        )
        verdict, _ = evaluateRob4Gate(
            baseNotes=barNotes, specNotes=candNotes, barStartSec=barStartSec, barEndSec=barEndSec,
            vObsBar=vObsBar, weights=weights, hotDb=hotDb, multiBasis=multiBasis, cqtCfg=cqtCfg,
            hallProfile=hallProfile, frozenState=frozenPass1, s0ByNoteKey=s0ByNoteKey,
            preset=preset, nextBarContext=nextBarContext, robCfg=cfg.robConfig, tplCache=cache,
            s0Temperature=s0Temperature, s0Bias=s0Bias, archetype=archetype,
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
    barNotes: list[NoteEvent], measureNumber: int, barStartSec: float, barEndSec: float,
    hotDb: HotSpectralDB, multiBasis: MultiDynamicBasis, cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile, weights: np.ndarray,
    carryVecIn: np.ndarray | None = None, calGainCurve: np.ndarray | None = None,
    prevBarNotes: list[NoteEvent] | None = None, config: DualClockBusConfig | None = None,
    preset: InstrumentationPreset | None = None, s0ByNoteKey: dict[tuple[int, int], float] | None = None,
    nextBarContext: tuple[list[NoteEvent], np.ndarray, FrozenBarNuisanceState] | None = None,
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] | None = None,
    s0Temperature: float = 1.0, s0Bias: float = 0.0, archetype: str = "hammered_plucked_poly",
    stateTensor: Any | None = None, dnaSiblingProbes: list[dict[str, Any]] | None = None,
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
            s0Temperature=s0Temperature, s0Bias=s0Bias, archetype=archetype,
            stateTensor=stateTensor, dnaSiblingProbes=dnaSiblingProbes,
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
