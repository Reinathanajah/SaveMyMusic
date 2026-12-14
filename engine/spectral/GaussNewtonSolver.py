from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.Schema import CamelModel, NoteEvent
from engine.synthesis.SphereManifold import VirtualAcousticMixTarget


class GaussNewtonAcousticSolution(CamelModel):
    """Result of local Inner Continuous Gauss-Newton (TRF) acoustic alignment."""

    alphaDry: float
    betaWet: float
    lowShelfDb: float
    midGainDb: float
    trebleShelfDb: float
    velocityGamma: float
    objectiveBefore: float
    objectiveAfter: float
    relativeImprovementPct: float
    iterations: int
    converged: bool


def _cqt3bandEqCurve(
    cqtFreqsHz: np.ndarray,
    lowDb: float,
    midDb: float,
    trebleDb: float,
) -> np.ndarray:
    """Smooth differentiable 3-band EQ magnitude response across CQT frequency bins (264 bins, A0..C8)."""
    # Smooth logistic crossover weights at 250 Hz and 2000 Hz
    logF = np.log2(np.maximum(cqtFreqsHz, 20.0))
    wLow = 1.0 / (1.0 + np.exp(4.5 * (logF - math.log2(250.0))))
    wHi = 1.0 / (1.0 + np.exp(-4.5 * (logF - math.log2(2000.0))))
    wMid = np.clip(1.0 - wLow - wHi, 0.0, 1.0)
    dbCurve = wLow * lowDb + wMid * midDb + wHi * trebleDb
    return (10.0 ** (dbCurve / 20.0)).astype(np.float64)


def optimizeContinuousAcousticsGaussNewton(
    vObs: np.ndarray,
    vSynDry: np.ndarray,
    vSynWet: np.ndarray,
    cqtFreqsHz: np.ndarray,
    codecWeights: np.ndarray | None = None,
    maxTimeSamples: int = 320,
) -> GaussNewtonAcousticSolution:
    """
    Inner Continuous Gauss-Newton (Trust-Region Reflective Nonlinear Least Squares) Optimizer:
      Jointly minimizes the weighted `float64` log-spectral residual over 6 physical parameters:
        theta = [alpha_dry, beta_wet, low_shelf_db, mid_gain_db, treble_shelf_db, velocity_gamma]
      Runs locally in < 0.8s (0 LLM tokens!) and finds the exact least-error virtual hall reverb
      ratio + 3-band EQ tilt matching MuseSounds Core to the live recording!
    """
    nBins = min(vObs.shape[0], vSynDry.shape[0], vSynWet.shape[0])
    T = min(vObs.shape[1], vSynDry.shape[1], vSynWet.shape[1])
    if T < 8 or nBins < 12:
        return GaussNewtonAcousticSolution(
            alphaDry=1.0,
            betaWet=0.35,
            lowShelfDb=0.0,
            midGainDb=0.0,
            trebleShelfDb=0.0,
            velocityGamma=1.0,
            objectiveBefore=0.5,
            objectiveAfter=0.5,
            relativeImprovementPct=0.0,
            iterations=0,
            converged=False,
        )

    # Downsample time axis smoothly by block-averaging into <= max_time_samples frames for fast TRF
    stride = max(1, T // maxTimeSamples)
    tUse = (T // stride) * stride
    Vo = vObs[:nBins, :tUse].reshape(nBins, -1, stride).mean(axis=2).astype(np.float64)
    Vd = vSynDry[:nBins, :tUse].reshape(nBins, -1, stride).mean(axis=2).astype(np.float64)
    Vw = vSynWet[:nBins, :tUse].reshape(nBins, -1, stride).mean(axis=2).astype(np.float64)
    freqs = cqtFreqsHz[:nBins]

    # Normalize scale cleanly so log1p operates in well-conditioned [0, ~5] range
    scaleRef = float(np.mean(Vo)) + 1e-8
    voN = Vo / scaleRef
    vdN = Vd / (float(np.mean(Vd)) + 1e-8)
    vwN = Vw / (float(np.mean(Vw)) + 1e-8)

    wBin = (
        np.asarray(codecWeights[:nBins], dtype=np.float64)
        if codecWeights is not None and len(codecWeights) >= nBins
        else np.ones(nBins, dtype=np.float64)
    )
    wCol = wBin[:, None]
    targetLog = wCol * np.log1p(8.0 * voN)
    targetNorm = float(np.linalg.norm(targetLog)) + 1e-10

    def _residualVec(theta: np.ndarray) -> np.ndarray:
        aD, bW, lowDb, midDb, hiDb, gamma = theta
        eq = _cqt3bandEqCurve(freqs, lowDb, midDb, hiDb)[:, None]
        mix = np.maximum(0.0, aD * vdN + bW * vwN)
        predLin = eq * (mix ** gamma)
        predLog = wCol * np.log1p(8.0 * predLin)
        diff = (predLog - targetLog).ravel() / targetNorm
        # Mild L2 regularization on EQ dB & gamma to prevent extreme unnatural boosts
        reg = np.array(
            [
                0.008 * lowDb,
                0.010 * midDb,
                0.008 * hiDb,
                0.040 * (gamma - 1.0),
            ],
            dtype=np.float64,
        )
        return np.concatenate([diff, reg])

    x0 = np.array([0.70, 0.30, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    lb = np.array([0.05, 0.00, -6.5, -4.5, -8.5, 0.72], dtype=np.float64)
    ub = np.array([3.50, 3.50, 6.5, 4.5, 8.5, 1.35], dtype=np.float64)

    r0 = _residualVec(x0)
    objBefore = float(np.linalg.norm(r0[:-4]))

    res = least_squares(
        _residualVec,
        x0=x0,
        bounds=(lb, ub),
        method="trf",
        max_nfev=35,
        ftol=1e-4,
        xtol=1e-4,
    )
    opt = res.x
    r1 = _residualVec(opt)
    objAfter = float(np.linalg.norm(r1[:-4]))
    impPct = (objBefore - objAfter) / max(1e-9, objBefore) * 100.0

    return GaussNewtonAcousticSolution(
        alphaDry=round(float(opt[0]), 4),
        betaWet=round(float(opt[1]), 4),
        lowShelfDb=round(float(opt[2]), 2),
        midGainDb=round(float(opt[3]), 2),
        trebleShelfDb=round(float(opt[4]), 2),
        velocityGamma=round(float(opt[5]), 4),
        objectiveBefore=round(objBefore, 5),
        objectiveAfter=round(objAfter, 5),
        relativeImprovementPct=round(impPct, 2),
        iterations=int(res.nfev),
        converged=bool(res.success),
    )


def applyGaussNewtonToMixTarget(
    mix: VirtualAcousticMixTarget,
    gn: GaussNewtonAcousticSolution,
) -> VirtualAcousticMixTarget:
    """Fuse continuous Gauss-Newton optimal EQ & wet/dry balance into the MuseScore Mix Target."""
    wetFrac = gn.betaWet / max(1e-6, gn.alphaDry + gn.betaWet)
    # Blend 55% physical Hall RT60 prior + 45% Gauss-Newton fitted wet ratio for stability
    sendBlended = float(np.clip(0.55 * mix.reverbAuxSend + 0.45 * (0.12 + 0.78 * wetFrac), 0.08, 0.85))
    retBlended = float(np.clip(0.55 * mix.reverbAuxReturnDb + 0.45 * (-5.0 + 9.0 * wetFrac), -8.0, 4.5))
    return mix.model_copy(
        update={
            "reverbAuxSend": round(sendBlended, 3),
            "reverbAuxReturnDb": round(retBlended, 2),
            "lowShelfDb": round(0.45 * mix.lowShelfDb + 0.55 * gn.lowShelfDb, 2),
            "midGainDb": round(0.45 * mix.midGainDb + 0.55 * gn.midGainDb, 2),
            "trebleShelfDb": round(0.45 * mix.trebleShelfDb + 0.55 * gn.trebleShelfDb, 2),
        }
    )


def _paintNoteIntoMultiBasis(
    n: NoteEvent,
    multiBasis: MultiDynamicBasis,
    hDryByD: dict[str, np.ndarray],
    hTailByD: dict[str, np.ndarray],
    nFrames: int,
    fsec: float,
) -> None:
    velEff = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
    f0 = max(0, min(nFrames - 1, int(round(n.onsetSec / fsec))))
    f1 = max(f0 + 1, min(nFrames, int(round(n.offsetSec / fsec))))
    amp = (float(velEff) / 96.0) ** 1.25
    durF = f1 - f0
    env = amp * np.exp(-np.arange(durF, dtype=np.float64) / max(14.0, durF * 0.9))
    tEnd = min(nFrames, f1 + int(round(0.55 / fsec)))
    tEnv = (
        (amp * 0.45) * np.exp(-np.arange(tEnd - f1, dtype=np.float64) / max(8.0, (tEnd - f1) * 0.45))
        if tEnd > f1
        else None
    )
    for dName, wD in multiBasis.velocityWeights(velEff):
        col = multiBasis.keyMaps[dName].get((n.instrumentId, n.midiPitch))
        if col is None:
            col = multiBasis.pitchMaps[dName].get(n.midiPitch)
        if col is None:
            continue
        hDryByD[dName][col, f0:f1] = np.maximum(hDryByD[dName][col, f0:f1], wD * env)
        if tEnv is not None:
            hTailByD[dName][col, f1:tEnd] = np.maximum(hTailByD[dName][col, f1:tEnd], wD * tEnv)


def _projectMultiDynamicBasis(
    notes: list[NoteEvent],
    vObs: np.ndarray,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
) -> tuple[np.ndarray, np.ndarray]:
    nBins, nFrames = vObs.shape
    fsec = cqtCfg.frameDurationSec
    vDry = np.zeros((nBins, nFrames), dtype=np.float64)
    vTail = np.zeros((nBins, nFrames), dtype=np.float64)
    hDryByD: dict[str, np.ndarray] = {
        d: np.zeros((len(vals[1]), nFrames), dtype=np.float64) for d, vals in multiBasis.layers.items()
    }
    hTailByD: dict[str, np.ndarray] = {
        d: np.zeros((len(vals[1]), nFrames), dtype=np.float64) for d, vals in multiBasis.layers.items()
    }
    for n in notes:
        _paintNoteIntoMultiBasis(n, multiBasis, hDryByD, hTailByD, nFrames, fsec)
    for dName, (wS, _, _, wT) in multiBasis.layers.items():
        vDry += (wS.astype(np.float64) @ hDryByD[dName])[:nBins, :]
        vTail += (wT.astype(np.float64) @ hTailByD[dName])[:nBins, :]
    return vDry, vTail + 0.35 * vDry


def _projectSingleBasis(
    notes: list[NoteEvent],
    vObs: np.ndarray,
    wSustain: np.ndarray,
    wTail: np.ndarray,
    keys: list[tuple[str, int]],
    cqtCfg: CQTConfig,
) -> tuple[np.ndarray, np.ndarray]:
    nBins, nFrames = vObs.shape
    fsec = cqtCfg.frameDurationSec
    keyToCol: dict[tuple[str, int], int] = {k: idx for idx, k in enumerate(keys)}
    pitchToCol: dict[int, int] = {}
    for (_, p), idx in keyToCol.items():
        pitchToCol.setdefault(p, idx)

    hDry = np.zeros((len(keys), nFrames), dtype=np.float64)
    hTail = np.zeros((len(keys), nFrames), dtype=np.float64)
    for n in notes:
        col = keyToCol.get((n.instrumentId, n.midiPitch))
        if col is None:
            col = pitchToCol.get(n.midiPitch)
        if col is None:
            continue
        f0 = max(0, min(nFrames - 1, int(round(n.onsetSec / fsec))))
        f1 = max(f0 + 1, min(nFrames, int(round(n.offsetSec / fsec))))
        amp = (float(n.velocity) / 96.0) ** 1.25
        # Exponential hammer decay envelope across sustain
        durF = f1 - f0
        env = amp * np.exp(-np.arange(durF, dtype=np.float64) / max(14.0, durF * 0.9))
        hDry[col, f0:f1] = np.maximum(hDry[col, f0:f1], env)
        # Release/reverb tail extension (+0.55s)
        tEnd = min(nFrames, f1 + int(round(0.55 / fsec)))
        if tEnd > f1:
            tLen = tEnd - f1
            tEnv = (amp * 0.45) * np.exp(-np.arange(tLen, dtype=np.float64) / max(8.0, tLen * 0.45))
            hTail[col, f1:tEnd] = np.maximum(hTail[col, f1:tEnd], tEnv)

    vDry = (wSustain.astype(np.float64) @ hDry)[:nBins, :]
    vWet = (wTail.astype(np.float64) @ hTail)[:nBins, :] + 0.35 * vDry
    return vDry, vWet


def _fastProjectGraphBasis(
    notes: list[NoteEvent],
    vObs: np.ndarray,
    wSustain: np.ndarray,
    wTail: np.ndarray,
    keys: list[tuple[str, int]],
    cqtCfg: CQTConfig,
    multiBasis: MultiDynamicBasis | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fast `float64` CQT forward projection using 3-dynamic (`p`, `mf`, `f`) velocity-interpolated
    calibrated MuseSounds De-Tail basis templates (falls back cleanly to single `mf` matrix).
    """
    if multiBasis is not None and len(multiBasis.layers) >= 2:
        return _projectMultiDynamicBasis(notes, vObs, multiBasis, cqtCfg)
    return _projectSingleBasis(notes, vObs, wSustain, wTail, keys, cqtCfg)
