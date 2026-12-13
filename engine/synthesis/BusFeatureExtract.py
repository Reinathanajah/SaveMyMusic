from __future__ import annotations

import math

import numpy as np

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.CodecProfile import CodecProfile, computeCodecCqtWeights
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import NoteEvent
from engine.spectral.EigenNewton import HotSpectralDB
from engine.synthesis.BusDiscreteRefiner import _computePitchHarmonicComb
from engine.synthesis.BusInnerSolver import runInnerFastBusBar
from engine.synthesis.BusModels import (
    BUS_NOTE_FEAT_DIM,
    BusBarTrace,
    DualClockBusConfig,
    DualClockBusReport,
    _InnerSolveResult,
)
from engine.synthesis.BusOuterLoop import _buildBusReport
from engine.synthesis.BusPhysics import _midiToCqtBin


def _mapNoteIndicesToBars(
    notes: list[NoteEvent],
    barBounds: list[tuple[int, float, float]],
) -> dict[int, list[int]]:
    barNoteIndices: dict[int, list[int]] = {m: [] for m, _, _ in barBounds}
    for origIdx, n in enumerate(notes):
        for idxB, (mNum, bS, bE) in enumerate(barBounds):
            isLast = idxB == len(barBounds) - 1
            if (bS - 1e-6 <= n.onsetSec < bE) or (isLast and bS - 1e-6 <= n.onsetSec <= bE + 0.25):
                barNoteIndices[mNum].append(origIdx)
                break
    return barNoteIndices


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
) -> None:
    F, tBar = vObsBar.shape
    fsec = cqtCfg.frameDurationSec
    rSigned = vObsBar - solve.vHatUnweighted
    for locI, origIdx in enumerate(idxs):
        n = notes[origIdx]
        nf0L = max(0, min(tBar - 1, int(round((n.onsetSec - bS) / fsec))))
        nf1L = max(nf0L + 1, min(tBar, int(round((n.offsetSec - bS) / fsec))))
        bP = int(np.clip(_midiToCqtBin(n.midiPitch, cqtCfg), 0, F - 1))
        loB, hiB = max(0, bP - 1), min(F, bP + 2)

        obsE = float(np.mean(vObsBar[loB:hiB, nf0L:nf1L])) + 1e-6
        surp = float(np.mean(np.maximum(0.0, rSigned[loB:hiB, nf0L:nf1L])))
        defi = float(np.mean(np.maximum(0.0, -rSigned[loB:hiB, nf0L:nf1L])))
        feats[origIdx, 0] = float(np.clip(20.0 * math.log10((surp + 1e-6) / obsE + 1e-6), -30.0, 12.0))
        feats[origIdx, 1] = float(np.clip(20.0 * math.log10((defi + 1e-6) / obsE + 1e-6), -30.0, 12.0))
        feats[origIdx, 2] = hotDb.pitchPhaseCoherence(n.midiPitch, f0G + nf0L, f0G + nf1L)
        feats[origIdx, 3] = _computePitchHarmonicComb(vObsBar[:, nf0L:nf1L], n.midiPitch, cqtCfg)
        feats[origIdx, 4] = dResBar
        feats[origIdx, 5] = float(np.clip(solve.sFinal[locI] / max(1e-6, float(solve.sNominal[locI])), 0.0, 3.0))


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
) -> tuple[np.ndarray, DualClockBusReport]:
    """
    Stateless Bus feature extractor returning `(bus_feats [N, 6] float32, report)`:
      col 0..5: cqt_surplus_db, cqt_deficit_db, polar_coherence, harmonic_comb, d_res_i2, bus_state_ratio.
    Guaranteed finite (0 NaN, 0 Inf) and aligned 1:1 with `notes`.
    """
    feats = np.zeros((len(notes), BUS_NOTE_FEAT_DIM), dtype=np.float32)
    baseCfg = (config or DualClockBusConfig()).model_copy(
        update={"enableDiscreteRefinement": False, "enableOuterMs4": False}
    )
    F, tTot = hotDb.vCqt.shape
    fsec = cqtCfg.frameDurationSec
    weights = computeCodecCqtWeights(cqtCfg, codecProfile, empiricalWeights=empiricalWeights)
    barNoteIndices = _mapNoteIndicesToBars(notes, barBounds)

    carryVec = np.zeros(F, dtype=np.float64)
    traces: list[BusBarTrace] = []
    for mNum, bS, bE in barBounds:
        idxs = barNoteIndices[mNum]
        _, trace, solve = runInnerFastBusBar(
            barNotes=[notes[i] for i in idxs], measureNumber=mNum, barStartSec=bS, barEndSec=bE,
            hotDb=hotDb, multiBasis=multiBasis, cqtCfg=cqtCfg, hallProfile=hallProfile,
            weights=weights, carryVecIn=carryVec, calGainCurve=None, config=baseCfg,
        )
        traces.append(trace)
        carryVec = solve.carryOut
        f0G = max(0, min(tTot - 1, int(round(bS / fsec))))
        f1G = max(f0G + 1, min(tTot, int(round(bE / fsec))))
        _fillBarNoteFeatures(
            feats, notes, idxs, bS, f0G, hotDb.vCqt[:, f0G:f1G],
            solve, max(0.0, trace.initialResidual - trace.finalResidual), hotDb, cqtCfg,
        )

    feats = np.nan_to_num(feats, nan=0.0, posinf=3.0, neginf=-30.0).astype(np.float32)
    return feats, _buildBusReport(traces)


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
) -> dict[str, np.ndarray]:
    """Pure physics-derived self-supervised acoustic consistency targets with zero fake labels."""
    feats, report = extractBusNoteFeatures(
        notes=notes, hotDb=hotDb, multiBasis=multiBasis, barBounds=barBounds,
        hallProfile=hallProfile, cqtCfg=cqtCfg, codecProfile=codecProfile,
        empiricalWeights=empiricalWeights, config=config,
    )
    sRatio, polar, hComb = feats[:, 5], feats[:, 2], feats[:, 3]
    logitKeep = 3.2 * (sRatio - 0.30) + 1.8 * (polar - 0.35) + 1.2 * (hComb - 0.25)
    softKeep = (1.0 / (1.0 + np.exp(-np.clip(logitKeep, -12.0, 12.0)))).astype(np.float32)
    softPrune = (1.0 - softKeep).astype(np.float32)
    noteWeight = np.clip(np.abs(2.0 * softKeep - 1.0) ** 0.75, 0.15, 1.0).astype(np.float32)
    barResiduals = np.array([t.finalResidual for t in report.barTraces], dtype=np.float32)
    return {
        "bus_features": feats,
        "soft_keep_prob": softKeep,
        "soft_prune_prob": softPrune,
        "note_weight": noteWeight,
        "bar_residuals": barResiduals,
    }
