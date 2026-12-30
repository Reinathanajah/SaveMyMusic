from __future__ import annotations

import math
from typing import Literal, overload

import numpy as np

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.CodecProfile import CodecProfile, computeCodecCqtWeights
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import NoteEvent
from engine.SchemaBase import isAdvisoryNote
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.synthesis.BusInnerSolver import runInnerFastBusBar
from engine.synthesis.BusMissingNoteRecovery import _computePitchHarmonicComb
from engine.synthesis.BusModels import (
    BUS_NOTE_FEAT_DIM,
    BusBarTrace,
    DualClockBusConfig,
    DualClockBusReport,
    _InnerSolveResult,
)
from engine.synthesis.BusOuterLoop import _buildBusReport, _normalizeBarBounds
from engine.synthesis.BusPhysics import (
    _buildCarryoverMatrix,
    _evaluateBarState,
    _hallDecayFromProfile,
    _midiToCqtBin,
)


def _mapNoteIndicesToBars(
    notes: list[NoteEvent],
    barBounds: list[tuple[int, float, float]],
) -> tuple[dict[int, list[int]], dict[int, list[int]], np.ndarray]:
    """Map non-advisory note indices to onset bars and cross-bar active bars."""
    onsetBarMap: dict[int, list[int]] = {m: [] for m, _, _ in barBounds}
    activeBarMap: dict[int, list[int]] = {m: [] for m, _, _ in barBounds}
    validMask = np.zeros(len(notes), dtype=bool)
    for origIdx, n in enumerate(notes):
        if isAdvisoryNote(n):
            continue
        placedOnset = False
        for idxB, (mNum, bS, bE) in enumerate(barBounds):
            isLast = idxB == len(barBounds) - 1
            inOnset = (bS - 1e-6 <= n.onsetSec < bE) or (isLast and bS - 1e-6 <= n.onsetSec <= bE + 0.25)
            if inOnset and not placedOnset:
                onsetBarMap[mNum].append(origIdx)
                activeBarMap[mNum].append(origIdx)
                validMask[origIdx] = True
                placedOnset = True
            elif n.onsetSec < bE - 1e-6 and n.offsetSec > bS + 1e-6:
                activeBarMap[mNum].append(origIdx)
    return onsetBarMap, activeBarMap, validMask


def _computeGaugeScale(solve: _InnerSolveResult, yW: np.ndarray, vCarryW: np.ndarray) -> float:
    """Compute dimensionless bilinear gauge normalization factor `||a,b|| / ||a_nom,b_nom||`."""
    curNorm = math.hypot(float(solve.alphaDry), float(solve.betaHall))
    if solve.fac is not None and len(solve.sNominal) > 0:
        aNom, bNom, _, _, _, _ = _evaluateBarState(solve.sNominal, solve.fac, yW, vCarryW)
        nomNorm = math.hypot(float(aNom), float(bNom))
        return (curNorm / nomNorm) if nomNorm > 1e-8 else 1.0
    return curNorm if curNorm > 1e-8 else 1.0


def _bassSteadyCombLift(hotDb: HotSpectralDB, midiPitch: int, onsetSec: float, offsetSec: float) -> float:
    steady = hotDb.pitchSteadyMagH1
    if midiPitch > 53 or steady is None or steady.shape[1] < 2:
        return 0.0
    pIdx = int(midiPitch) - 21
    if not (0 <= pIdx < steady.shape[0]):
        return 0.0
    mSec = float(hotDb.microFrameDurationSec)
    if mSec <= 0.0 or onsetSec >= steady.shape[1] * mSec:
        return 0.0
    m0 = max(0, min(steady.shape[1] - 1, int(round(onsetSec / mSec))))
    m1 = max(m0 + 1, min(steady.shape[1], int(round(offsetSec / mSec))))
    sliceSteady = steady[:, m0:m1]
    if not np.all(np.isfinite(sliceSteady)):
        raise ValueError("Non-finite pitchSteadyMagH1 in _bassSteadyCombLift")
    eWin = np.maximum(0.0, np.mean(sliceSteady, axis=1).astype(np.float64))
    eTgt = float(eWin[pIdx])
    if eTgt <= max(1e-5, 0.005 * float(getattr(hotDb, "_globalH1P95", 0.0))):
        return 0.0
    lo, hi = max(0, pIdx - 6), min(steady.shape[0], pIdx + 7)
    neigh = [float(eWin[q]) for q in range(lo, hi) if q != pIdx]
    bg = float(np.median(neigh)) if neigh else 0.0
    return float(np.clip(0.85 * (eTgt / (eTgt + bg + 1e-8)), 0.0, 1.0))


def _fillBarNoteFeatures(
    feats: np.ndarray,
    notes: list[NoteEvent],
    idxs: list[int],
    bS: float,
    f0G: int,
    vObsBar: np.ndarray,
    solve: _InnerSolveResult,
    dResBar: float,
    hotDb: HotSpectralDB,
    cqtCfg: CQTConfig,
    weights: np.ndarray | None = None,
    tuningCents: float = 0.0,
    maxStateScale: float = 2.8,
    vCarryW: np.ndarray | None = None,
    activeIdxs: list[int] | None = None,
    archetype: str = "hammered_plucked_poly",
) -> None:
    """Populate `[N, 6]` codec-weighted, tuning-aligned, gauge-invariant Bus note features for one bar."""
    F, tBar = vObsBar.shape
    if tBar <= 0 or not idxs:
        return
    if not (np.all(np.isfinite(vObsBar)) and np.all(np.isfinite(solve.vHatUnweighted))):
        raise ValueError("Non-finite CQT arrays in _fillBarNoteFeatures")
    wVec = np.ones(F, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    wCol = wVec[:, None]
    wObsBar = wCol * vObsBar
    wHatBar = wCol * solve.vHatUnweighted
    rSigned = wObsBar - wHatBar
    carryW = np.zeros_like(wObsBar) if vCarryW is None else vCarryW
    gGauge = _computeGaugeScale(solve, wObsBar, carryW)
    fsec = float(cqtCfg.frameDurationSec)
    residualCents = float(tuningCents) - float(getattr(hotDb, "tuningCents", 0.0))
    binShift = (residualCents / 100.0) * (float(cqtCfg.binsPerOctave) / 12.0)
    posMap = {origIdx: locI for locI, origIdx in enumerate(idxs if activeIdxs is None else activeIdxs)}

    for origIdx in idxs:
        locI = posMap[origIdx]
        n = notes[origIdx]
        nf0L = max(0, min(tBar - 1, int(round((n.onsetSec - bS) / fsec))))
        nf1L = max(nf0L + 1, min(tBar, int(round((n.offsetSec - bS) / fsec))))
        bP = int(np.clip(round(_midiToCqtBin(n.midiPitch, cqtCfg) + binShift), 0, F - 1))
        loB, hiB = max(0, bP - 1), min(F, bP + 2)

        obsRaw = float(np.mean(wObsBar[loB:hiB, nf0L:nf1L]))
        hatRaw = float(np.mean(wHatBar[loB:hiB, nf0L:nf1L]))
        refE = max(obsRaw, hatRaw)
        if refE <= 1e-8:
            surpDb, defiDb = -30.0, -30.0
        else:
            surp = float(np.mean(np.maximum(0.0, rSigned[loB:hiB, nf0L:nf1L])))
            defi = float(np.mean(np.maximum(0.0, -rSigned[loB:hiB, nf0L:nf1L])))
            surpDb = float(np.clip(20.0 * math.log10(max(1e-6, surp / refE)), -30.0, 12.0))
            defiDb = float(np.clip(20.0 * math.log10(max(1e-6, defi / refE)), -30.0, 12.0))

        coh = float(hotDb.pitchPhaseCoherence(n.midiPitch, f0G + nf0L, f0G + nf1L, archetype=archetype))
        if not math.isfinite(coh):
            raise ValueError(f"Non-finite pitchPhaseCoherence ({coh!r}) for midi={n.midiPitch}")
        sRatioRaw = gGauge * (float(solve.sFinal[locI]) / max(1e-6, float(solve.sNominal[locI])))
        if not math.isfinite(sRatioRaw):
            raise ValueError(f"Non-finite bus state ratio ({sRatioRaw!r}) for midi={n.midiPitch}")

        hComb = _computePitchHarmonicComb(wObsBar[:, nf0L:nf1L], n.midiPitch, cqtCfg)
        if n.midiPitch <= 53:
            hComb = max(hComb, _bassSteadyCombLift(hotDb, n.midiPitch, n.onsetSec, n.offsetSec))
        feats[origIdx, 0] = surpDb
        feats[origIdx, 1] = defiDb
        feats[origIdx, 2] = coh
        feats[origIdx, 3] = hComb
        feats[origIdx, 4] = float(dResBar)
        feats[origIdx, 5] = float(np.clip(sRatioRaw, 0.0, float(maxStateScale)))


@overload
def extractBusNoteFeatures(
    notes: list[NoteEvent],
    hotDb: HotSpectralDB,
    multiBasis: MultiDynamicBasis,
    barBounds: list[tuple[int, float, float]],
    hallProfile: HallAcousticProfile,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile = "none",
    empiricalWeights: np.ndarray | None = None,
    config: DualClockBusConfig | None = None,
    returnValidMask: Literal[False] = False,
    archetype: str = "hammered_plucked_poly",
) -> tuple[np.ndarray, DualClockBusReport]: ...


@overload
def extractBusNoteFeatures(
    notes: list[NoteEvent],
    hotDb: HotSpectralDB,
    multiBasis: MultiDynamicBasis,
    barBounds: list[tuple[int, float, float]],
    hallProfile: HallAcousticProfile,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile = "none",
    empiricalWeights: np.ndarray | None = None,
    config: DualClockBusConfig | None = None,
    *,
    returnValidMask: Literal[True],
    archetype: str = "hammered_plucked_poly",
) -> tuple[np.ndarray, DualClockBusReport, np.ndarray]: ...


def extractBusNoteFeatures(
    notes: list[NoteEvent],
    hotDb: HotSpectralDB,
    multiBasis: MultiDynamicBasis,
    barBounds: list[tuple[int, float, float]],
    hallProfile: HallAcousticProfile,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile = "none",
    empiricalWeights: np.ndarray | None = None,
    config: DualClockBusConfig | None = None,
    returnValidMask: bool = False,
    archetype: str = "hammered_plucked_poly",
) -> tuple[np.ndarray, DualClockBusReport] | tuple[np.ndarray, DualClockBusReport, np.ndarray]:
    """
    Stateless Bus feature extractor returning `(busFeats [N, 6] float32, report[, noteValidMask])`:
      col 0..5: cqtSurplusDb, cqtDeficitDb, polarCoherence, harmonicComb, dResI2, busStateRatio.
    Fail-loud on non-finite CQT/coherence or 0-frame inputs (no silent NaN masking).
    """
    if hotDb.vCqt.ndim != 2 or hotDb.vCqt.shape[1] == 0:
        raise ValueError(f"hotDb.vCqt must be 2D with >0 frames, got shape={hotDb.vCqt.shape}")
    if not np.all(np.isfinite(hotDb.vCqt)):
        raise ValueError("hotDb.vCqt contains non-finite values (NaN or Inf)")

    F, tTot = hotDb.vCqt.shape
    weights = computeCodecCqtWeights(cqtCfg, codecProfile, empiricalWeights=empiricalWeights)
    if len(weights) != F or not np.all(np.isfinite(weights)):
        raise ValueError(f"Codec weights invalid or bin mismatch: len={len(weights)}, F={F}")

    feats = np.zeros((len(notes), BUS_NOTE_FEAT_DIM), dtype=np.float32)
    feats[:, 0:2] = -30.0
    baseCfg = (config or DualClockBusConfig()).model_copy(
        update={"enableDiscreteRefinement": False, "enableOuterMs4": False}
    )
    fsec = float(cqtCfg.frameDurationSec)
    normBounds = _normalizeBarBounds(barBounds)
    onsetBarMap, activeBarMap, noteValidMask = _mapNoteIndicesToBars(notes, normBounds)
    gammaF, _ = _hallDecayFromProfile(F, fsec, hallProfile)

    carryVec = np.zeros(F, dtype=np.float64)
    traces: list[BusBarTrace] = []
    for mNum, bS, bE in normBounds:
        onsetIdxs = onsetBarMap[mNum]
        activeIdxs = activeBarMap[mNum]
        _, trace, solve = runInnerFastBusBar(
            barNotes=[notes[i] for i in activeIdxs], measureNumber=mNum, barStartSec=bS, barEndSec=bE,
            hotDb=hotDb, multiBasis=multiBasis, cqtCfg=cqtCfg, hallProfile=hallProfile,
            weights=weights, carryVecIn=carryVec, calGainCurve=None, config=baseCfg,
        )
        traces.append(trace)
        f0G = max(0, min(tTot - 1, int(round(bS / fsec))))
        f1G = max(f0G + 1, min(tTot, int(round(bE / fsec))))
        vObsBar = hotDb.vCqt[:, f0G:f1G]
        vCarryW = weights[:, None] * _buildCarryoverMatrix(carryVec, gammaF, vObsBar.shape[1])
        _fillBarNoteFeatures(
            feats, notes, onsetIdxs, bS, f0G, vObsBar, solve,
            max(0.0, trace.initialResidual - trace.finalResidual), hotDb, cqtCfg,
            weights=weights, tuningCents=hallProfile.tuningCents,
            maxStateScale=float(baseCfg.maxStateScale), vCarryW=vCarryW,
            activeIdxs=activeIdxs, archetype=archetype,
        )
        carryVec = solve.carryOut

    if not np.all(np.isfinite(feats)):
        raise ValueError("Extracted Bus note features contain non-finite values (NaN or Inf)")
    report = _buildBusReport(traces)
    if returnValidMask:
        return feats, report, noteValidMask
    return feats, report


def computeBusSelfSupervisedTargets(
    notes: list[NoteEvent],
    hotDb: HotSpectralDB,
    multiBasis: MultiDynamicBasis,
    barBounds: list[tuple[int, float, float]],
    hallProfile: HallAcousticProfile,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile = "none",
    empiricalWeights: np.ndarray | None = None,
    config: DualClockBusConfig | None = None,
    archetype: str = "hammered_plucked_poly",
) -> dict[str, np.ndarray]:
    """Physics-derived self-supervised acoustic consistency targets with explicit `note_valid_mask`."""
    feats, report, noteValidMask = extractBusNoteFeatures(
        notes=notes, hotDb=hotDb, multiBasis=multiBasis, barBounds=barBounds,
        hallProfile=hallProfile, cqtCfg=cqtCfg, codecProfile=codecProfile,
        empiricalWeights=empiricalWeights, config=config, returnValidMask=True,
        archetype=archetype,
    )
    sRatio, polar, hComb = feats[:, 5], feats[:, 2], feats[:, 3]
    logitKeep = 3.2 * (sRatio - 0.30) + 1.8 * (polar - 0.35) + 1.2 * (hComb - 0.25)
    softKeep = (1.0 / (1.0 + np.exp(-np.clip(logitKeep, -12.0, 12.0)))).astype(np.float32)
    softPrune = (1.0 - softKeep).astype(np.float32)
    noteWeight = np.clip(np.abs(2.0 * softKeep - 1.0) ** 0.75, 0.15, 1.0).astype(np.float32)

    invalid = ~noteValidMask
    if np.any(invalid):
        softKeep[invalid] = 0.5
        softPrune[invalid] = 0.5
        noteWeight[invalid] = 0.0

    barResiduals = np.array([t.finalResidual for t in report.barTraces], dtype=np.float32)
    return {
        "bus_features": feats,
        "note_valid_mask": noteValidMask,
        "soft_keep_prob": softKeep,
        "soft_prune_prob": softPrune,
        "note_weight": noteWeight,
        "bar_residuals": barResiduals,
    }


def _findBaselineBarForTime(onsetSec: float, orderedBars: list[tuple[int, Any]]) -> Any | None:
    if not orderedBars:
        return None
    for _, bn in orderedBars:
        if float(bn.startSec) - 1e-4 <= onsetSec < float(bn.endSec) + 1e-4:
            return bn
    return min(orderedBars, key=lambda kv: min(abs(onsetSec - float(kv[1].startSec)), abs(onsetSec - float(kv[1].endSec))))[1]


def _scoreOneCandidateRow(
    n: NoteEvent, bn: Any, hotDb: HotSpectralDB, cqtCfg: CQTConfig, wVec: np.ndarray,
    binShift: float, archetype: str, isExist: bool,
) -> tuple[float, float, float, float, float, float]:
    F, tTot = hotDb.vCqt.shape
    fsec = float(cqtCfg.frameDurationSec)
    tEnd = min(float(n.offsetSec), float(n.onsetSec) + 0.140)
    f0 = max(0, min(tTot - 1, int(round(float(n.onsetSec) / fsec))))
    f1 = max(f0 + 1, min(tTot, int(round(max(float(n.onsetSec) + fsec, tEnd) / fsec))))
    bP = int(np.clip(round(_midiToCqtBin(n.midiPitch, cqtCfg) + binShift), 0, F - 1))
    loB, hiB = max(0, bP - 1), min(F, bP + 2)
    wObs = wVec[:, None] * hotDb.vCqt[:, f0:f1].astype(np.float64, copy=False)
    obsBand = float(np.mean(wObs[loB:hiB, :]))
    carryBand = float(np.mean((wVec * np.asarray(bn.carryIn, dtype=np.float64))[loB:hiB])) * max(0.0, float(bn.betaCarry))
    refE = max(obsBand, carryBand)
    surpDb = float(np.clip(20.0 * math.log10(max(1e-6, max(0.0, obsBand - carryBand) / refE)), -30.0, 12.0)) if refE > 1e-8 else -30.0
    defiDb = float(np.clip(20.0 * math.log10(max(1e-6, max(0.0, carryBand - obsBand) / refE)), -30.0, 12.0)) if refE > 1e-8 else -30.0
    coh = float(hotDb.pitchPhaseCoherence(n.midiPitch, f0, f1, archetype=archetype))
    if not math.isfinite(coh):
        raise ValueError(f"Non-finite pitchPhaseCoherence ({coh!r}) for candidate midi={n.midiPitch}")
    hComb = _computePitchHarmonicComb(wObs, n.midiPitch, cqtCfg)
    if n.midiPitch <= 53:
        hComb = max(hComb, _bassSteadyCombLift(hotDb, n.midiPitch, float(n.onsetSec), tEnd))
    return (surpDb, defiDb, coh, hComb, float(bn.baselineResidual), 1.0 if isExist else 0.0)


def extractBusCandidateGridFeatures(
    candidates: list[NoteEvent],
    busBaseline: dict[int, Any],
    hotDb: HotSpectralDB,
    cqtCfg: CQTConfig,
    weights: np.ndarray | None = None,
    tuningCents: float = 0.0,
    archetype: str = "hammered_plucked_poly",
    existingNoteKeys: set[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Zero-re-solve `[M, 6]` float32 candidate features from Wave-3 `busBaseline` over `<= 140 ms` attack windows."""
    if hotDb.vCqt.ndim != 2 or hotDb.vCqt.shape[1] == 0:
        raise ValueError(f"hotDb.vCqt must be 2D with >0 frames, got shape={hotDb.vCqt.shape}")
    if not np.all(np.isfinite(hotDb.vCqt)):
        raise ValueError("hotDb.vCqt contains non-finite values (NaN or Inf)")
    F = hotDb.vCqt.shape[0]
    wVec = np.ones(F, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if len(wVec) != F or not np.all(np.isfinite(wVec)):
        raise ValueError(f"Invalid weights for extractBusCandidateGridFeatures: len={len(wVec)}, F={F}")
    feats = np.zeros((len(candidates), BUS_NOTE_FEAT_DIM), dtype=np.float32)
    feats[:, 0:2] = -30.0
    if not candidates or not busBaseline:
        return feats
    orderedBars = sorted(busBaseline.items(), key=lambda kv: float(kv[1].startSec))
    binShift = ((float(tuningCents) - float(getattr(hotDb, "tuningCents", 0.0))) / 100.0) * (float(cqtCfg.binsPerOctave) / 12.0)
    existSet = existingNoteKeys or set()
    for i, n in enumerate(candidates):
        bn = _findBaselineBarForTime(float(n.onsetSec), orderedBars)
        if bn is not None:
            isExist = (int(n.midiPitch), int(round(float(n.onsetSec) / 0.025))) in existSet
            feats[i] = _scoreOneCandidateRow(n, bn, hotDb, cqtCfg, wVec, binShift, archetype, isExist)
    return feats
