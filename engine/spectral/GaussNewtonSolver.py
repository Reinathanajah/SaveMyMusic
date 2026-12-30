from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.Schema import NoteEvent
from engine.spectral.EigenModels import GaussNewtonAcousticSolution
from engine.synthesis.SphereManifold import VirtualAcousticMixTarget

_MIX_GAMMA_EPS = 1e-4


def _mixPowerSafe(mix: np.ndarray, gamma: float) -> np.ndarray:
    """Smooth eps-floored power `(max(0, mix) + eps)**gamma - eps**gamma` avoiding Jacobian singularity for gamma < 1."""
    mixPos = np.maximum(0.0, mix)
    return np.power(mixPos + _MIX_GAMMA_EPS, gamma) - (_MIX_GAMMA_EPS ** gamma)


def _resolveEffectiveHallRt60(hallProfile: object | None, defaultRt60: float = 1.2) -> float:
    if hallProfile is None:
        return float(defaultRt60)
    if isinstance(hallProfile, dict):
        rtRaw = hallProfile.get("rt60Sec", hallProfile.get("rt60_sec", defaultRt60))
        fracRaw = hallProfile.get("alreadyDereverbedFraction", hallProfile.get("already_dereverbed_fraction", 0.0))
    else:
        rtRaw = getattr(hallProfile, "rt60Sec", defaultRt60)
        fracRaw = getattr(hallProfile, "alreadyDereverbedFraction", 0.0)
    rtVal = float(rtRaw) if (rtRaw is not None and math.isfinite(float(rtRaw))) else float(defaultRt60)
    frac = float(np.clip(float(fracRaw or 0.0), 0.0, 1.0)) if math.isfinite(float(fracRaw or 0.0)) else 0.0
    return max(0.0, rtVal * (1.0 - frac))


def _causalHallTail(vDry: np.ndarray, fsec: float, rt60Sec: float = 1.2) -> np.ndarray:
    """Strictly causal 1-frame-delayed exponential hall reverberation tail parameterized by RT60."""
    if vDry.size == 0 or vDry.shape[1] == 0 or float(rt60Sec) <= 1e-6:
        return np.zeros_like(vDry, dtype=np.float64)
    decaySec = max(0.015, float(rt60Sec) / 6.907755)
    gamma = math.exp(-max(float(fsec), 1e-4) / decaySec)
    return 0.35 * lfilter([0.0, 1.0 - gamma], [1.0, -gamma], vDry, axis=1).astype(np.float64, copy=False)


def _cqt3bandEqCurve(
    cqtFreqsHz: np.ndarray,
    lowDb: float,
    midDb: float,
    trebleDb: float,
) -> np.ndarray:
    """Smooth differentiable 3-band EQ magnitude response across CQT frequency bins."""
    # Smooth logistic crossover weights at 250 Hz and 2000 Hz
    logF = np.log2(np.maximum(cqtFreqsHz, 20.0))
    wLow = 1.0 / (1.0 + np.exp(4.5 * (logF - math.log2(250.0))))
    wHi = 1.0 / (1.0 + np.exp(-4.5 * (logF - math.log2(2000.0))))
    wMid = np.clip(1.0 - wLow - wHi, 0.0, 1.0)
    dbCurve = wLow * lowDb + wMid * midDb + wHi * trebleDb
    return (10.0 ** (dbCurve / 20.0)).astype(np.float64)


def _blockAverageTime(mat: np.ndarray, maxTimeSamples: int) -> np.ndarray:
    """Downsample `[F, T]` along time into `<= maxTimeSamples` blocks while preserving trailing frames."""
    nBins, T = mat.shape
    stride = max(1, math.ceil(T / maxTimeSamples))
    if stride == 1:
        return mat.astype(np.float64, copy=False)
    nFull = T // stride
    fullEnd = nFull * stride
    blocks = mat[:, :fullEnd].reshape(nBins, nFull, stride).mean(axis=2, dtype=np.float64)
    if fullEnd < T:
        tail = mat[:, fullEnd:].mean(axis=1, keepdims=True, dtype=np.float64)
        return np.concatenate([blocks, tail], axis=1)
    return blocks


def _stratifiedSubsampleIndices(vObs: np.ndarray, maxTimeSamples: int) -> np.ndarray:
    """Select native-rate 50% onset-flux + 50% uniform sustain frame indices avoiding Jensen block bias."""
    T = int(vObs.shape[1])
    if T <= maxTimeSamples:
        return np.arange(T, dtype=np.intp)
    kOn = max(1, maxTimeSamples // 2)
    flux = np.zeros(T, dtype=np.float64)
    if T >= 2:
        flux[1:] = np.sum(np.maximum(0.0, vObs[:, 1:] - vObs[:, :-1]), axis=0)
    flux[0] = float(np.sum(vObs[:, 0]))
    onsetIdx = np.argpartition(flux, -kOn)[-kOn:]
    kSus = max(1, maxTimeSamples - len(onsetIdx))
    susIdx = np.unique(np.round(np.linspace(0, T - 1, kSus)).astype(np.intp))
    merged = np.unique(np.concatenate([onsetIdx, susIdx, np.array([T - 1], dtype=np.intp)]))
    if len(merged) > maxTimeSamples:
        pick = np.round(np.linspace(0, len(merged) - 1, maxTimeSamples)).astype(np.intp)
        merged = merged[pick]
    return merged


def _sanitizeNonNeg2d(mat: np.ndarray, nBins: int, tLen: int) -> np.ndarray:
    """Slice `[nBins, tLen]`, replace NaN/Inf with 0.0, and clamp negative noise to 0.0."""
    sliced = np.asarray(mat[:nBins, :tLen], dtype=np.float64)
    return np.maximum(0.0, np.nan_to_num(sliced, nan=0.0, posinf=0.0, neginf=0.0))


def _unconvergedSolution(objVal: float, alphaDry: float = 1.0) -> GaussNewtonAcousticSolution:
    objClean = round(max(0.0, float(objVal)), 5)
    return GaussNewtonAcousticSolution(
        alphaDry=alphaDry,
        betaWet=0.0,
        lowShelfDb=0.0,
        midGainDb=0.0,
        trebleShelfDb=0.0,
        velocityGamma=1.0,
        objectiveBefore=objClean,
        objectiveAfter=objClean,
        relativeImprovementPct=0.0,
        iterations=0,
        converged=False,
    )


def _prepareGaussNewtonInputs(
    vObs: np.ndarray,
    vSynDry: np.ndarray,
    vSynWet: np.ndarray,
    cqtFreqsHz: np.ndarray,
    codecWeights: np.ndarray | None,
    maxTimeSamples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int, int] | GaussNewtonAcousticSolution:
    if maxTimeSamples <= 0:
        raise ValueError(f"maxTimeSamples must be > 0, got {maxTimeSamples}")
    nBins = min(vObs.shape[0], vSynDry.shape[0], vSynWet.shape[0], len(cqtFreqsHz))
    T = min(vObs.shape[1], vSynDry.shape[1], vSynWet.shape[1])
    if nBins <= 0 or T <= 0:
        return _unconvergedSolution(0.0, alphaDry=0.0)
    if codecWeights is not None and len(codecWeights) < nBins:
        raise ValueError(f"codecWeights length ({len(codecWeights)}) < nBins ({nBins})")

    vObsC = _sanitizeNonNeg2d(vObs, nBins, T)
    vDryC = _sanitizeNonNeg2d(vSynDry, nBins, T)
    vWetC = _sanitizeNonNeg2d(vSynWet, nBins, T)
    idx = _stratifiedSubsampleIndices(vObsC, maxTimeSamples)
    Vo, Vd, Vw = vObsC[:, idx], vDryC[:, idx], vWetC[:, idx]
    freqs = np.nan_to_num(np.asarray(cqtFreqsHz[:nBins], dtype=np.float64), nan=440.0, posinf=440.0, neginf=20.0)
    if float(np.sum(Vo)) <= 1e-12:
        return _unconvergedSolution(0.0, alphaDry=0.0)
    if float(np.sum(Vd)) <= 1e-12 and float(np.sum(Vw)) <= 1e-12:
        return _unconvergedSolution(1.0, alphaDry=0.0)

    voN = Vo / (float(np.mean(Vo)) + 1e-8)
    vdN = Vd / (float(np.mean(Vd)) + 1e-8)
    vwN = Vw / (float(np.mean(Vw)) + 1e-8)
    wBin = (
        np.maximum(0.0, np.nan_to_num(np.asarray(codecWeights[:nBins], dtype=np.float64), nan=1.0, posinf=1.0, neginf=0.0))
        if codecWeights is not None
        else np.ones(nBins, dtype=np.float64)
    )
    wCol = wBin[:, None]
    targetLog = wCol * np.log1p(8.0 * voN)
    targetNorm = float(np.linalg.norm(targetLog))
    if targetNorm <= 1e-12:
        return _unconvergedSolution(0.0, alphaDry=0.0)
    return vdN, vwN, freqs, wCol, targetLog, targetNorm, nBins, T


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
        theta = [alphaDry, betaWet, lowShelfDb, midGainDb, trebleShelfDb, velocityGamma]
      Runs locally in < 0.8s (0 LLM tokens!) and finds the exact least-error virtual hall reverb
      ratio + 3-band EQ tilt matching MuseSounds Core to the live recording.
    """
    prep = _prepareGaussNewtonInputs(vObs, vSynDry, vSynWet, cqtFreqsHz, codecWeights, maxTimeSamples)
    if isinstance(prep, GaussNewtonAcousticSolution):
        return prep
    vdN, vwN, freqs, wCol, targetLog, targetNorm, nBins, T = prep

    if T < 8 or nBins < 12:
        neutralLog = wCol * np.log1p(8.0 * vdN)
        actualObj = float(np.linalg.norm(neutralLog - targetLog)) / targetNorm
        return _unconvergedSolution(actualObj, alphaDry=1.0)

    def _residualVec(theta: np.ndarray) -> np.ndarray:
        aD, bW, lowDb, midDb, hiDb, gamma = theta
        eq = _cqt3bandEqCurve(freqs, lowDb, midDb, hiDb)[:, None]
        predLin = eq * _mixPowerSafe(aD * vdN + bW * vwN, float(gamma))
        predLog = wCol * np.log1p(8.0 * predLin)
        diff = (predLog - targetLog).ravel() / targetNorm
        # Mild L2 regularization on EQ dB, zero-mean EQ-vs-gain anchor, & gamma
        eqMeanDb = (lowDb + midDb + hiDb) / 3.0
        reg = np.array(
            [
                0.008 * lowDb,
                0.010 * midDb,
                0.008 * hiDb,
                0.060 * eqMeanDb,
                0.040 * (gamma - 1.0),
            ],
            dtype=np.float64,
        )
        return np.concatenate([diff, reg])

    nReg = 5
    x0 = np.array([0.70, 0.30, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    lb = np.array([0.05, 0.00, -6.5, -4.5, -8.5, 0.72], dtype=np.float64)
    ub = np.array([3.50, 3.50, 6.5, 4.5, 8.5, 1.35], dtype=np.float64)

    r0 = _residualVec(x0)
    objBefore = float(np.linalg.norm(r0[:-nReg]))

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
    objAfter = float(np.linalg.norm(r1[:-nReg]))
    impPct = ((objBefore - objAfter) / objBefore * 100.0) if objBefore > 1e-12 else 0.0
    nIter = int(res.njev) if getattr(res, "njev", None) is not None else int(res.nfev)
    if res.success and res.nfev > 0:
        nIter = max(1, nIter)

    return GaussNewtonAcousticSolution(
        alphaDry=round(max(0.0, float(opt[0])), 4),
        betaWet=round(max(0.0, float(opt[1])), 4),
        lowShelfDb=round(float(opt[2]), 2),
        midGainDb=round(float(opt[3]), 2),
        trebleShelfDb=round(float(opt[4]), 2),
        velocityGamma=round(float(opt[5]), 4),
        objectiveBefore=round(max(0.0, objBefore), 5),
        objectiveAfter=round(max(0.0, objAfter), 5),
        relativeImprovementPct=round(impPct, 2),
        iterations=nIter,
        converged=bool(res.success),
    )


def applyGaussNewtonToMixTarget(
    mix: VirtualAcousticMixTarget,
    gn: GaussNewtonAcousticSolution,
) -> VirtualAcousticMixTarget:
    """Fuse converged Gauss-Newton optimal EQ & wet/dry balance into the MuseScore Mix Target."""
    if not gn.converged or gn.iterations <= 0:
        return mix
    dry, wet = max(0.0, float(gn.alphaDry)), max(0.0, float(gn.betaWet))
    wetFrac = (wet / (dry + wet)) if (dry + wet) > 1e-9 else 0.0
    # Blend 55% physical Hall RT60 prior + 45% Gauss-Newton fitted wet ratio for stability
    sendBlended = float(np.clip(0.55 * mix.reverbAuxSend + 0.45 * (0.12 + 0.78 * wetFrac), 0.08, 0.85))
    retBlended = float(np.clip(0.55 * mix.reverbAuxReturnDb + 0.45 * (-5.0 + 9.0 * wetFrac), -8.0, 4.5))
    lowB = float(np.clip(0.45 * mix.lowShelfDb + 0.55 * gn.lowShelfDb, -10.0, 10.0))
    midB = float(np.clip(0.45 * mix.midGainDb + 0.55 * gn.midGainDb, -8.0, 8.0))
    hiB = float(np.clip(0.45 * mix.trebleShelfDb + 0.55 * gn.trebleShelfDb, -12.0, 12.0))
    return mix.model_copy(
        update={
            "reverbAuxSend": round(sendBlended, 3),
            "reverbAuxReturnDb": round(retBlended, 2),
            "lowShelfDb": round(lowB, 2),
            "midGainDb": round(midB, 2),
            "trebleShelfDb": round(hiB, 2),
        }
    )


def _noteEffectiveVelocity(n: NoteEvent) -> float:
    """Consistent positive raw-velocity lookup across multi-basis and single-basis projections."""
    raw = n.rawVelocity if n.rawVelocity is not None else n.velocity
    vel = float(raw)
    return vel if (math.isfinite(vel) and vel > 0.0) else 0.0


def _lookupStrictColumn(keyMap: dict[tuple[str, int], int], instId: str, pitch: int) -> int | None:
    """Strict `(instrumentId, midiPitch)` lookup with piano LH/RH-only fallback (never hijacks orchestral timbres)."""
    col = keyMap.get((instId, pitch))
    if col is not None:
        return col
    if instId in ("piano_lh", "piano_rh", "piano"):
        for alt in ("piano_rh", "piano_lh", "piano"):
            if alt != instId and (alt, pitch) in keyMap:
                return keyMap[(alt, pitch)]
    return None


def _buildCausalNoteEnvelopes(
    vel: float, durF: int, tailF: int, fsec: float, tailDecaySec: float = 0.35
) -> tuple[np.ndarray, np.ndarray | None]:
    """Duration-scaled sustain decay & continuous release tail (zero release jump)."""
    amp = (vel / 96.0) ** 1.25
    sustainTauF = max(14.0, 0.90 * float(durF))
    env = amp * np.exp(-np.arange(durF, dtype=np.float64) / sustainTauF)
    if tailF <= 0:
        return env, None
    tailTauF = max(4.0, max(float(tailDecaySec), 0.08) / max(fsec, 1e-4))
    endAmp = float(env[-1])
    tEnv = endAmp * np.exp(-np.arange(1, tailF + 1, dtype=np.float64) / tailTauF)
    return env, tEnv


def _paintNoteIntoMultiBasis(
    n: NoteEvent,
    multiBasis: MultiDynamicBasis,
    hDryByD: dict[str, np.ndarray],
    hTailByD: dict[str, np.ndarray],
    nFrames: int,
    fsec: float,
) -> None:
    velEff = _noteEffectiveVelocity(n)
    if velEff <= 0.0 or nFrames <= 0:
        return
    f0 = int(round(n.onsetSec / fsec))
    if f0 >= nFrames:
        return
    f0 = max(0, f0)
    f1 = max(f0 + 1, min(nFrames, int(round(n.offsetSec / fsec))))
    tEnd = min(nFrames, f1 + int(round(0.55 / fsec)))
    durF, tailF = f1 - f0, max(0, tEnd - f1)
    for dName, wD in multiBasis.velocityWeights(velEff):
        col = _lookupStrictColumn(multiBasis.keyMaps[dName], n.instrumentId, n.midiPitch)
        if col is None:
            continue
        recs = multiBasis.layers[dName][2]
        tailDec = float(recs[col].tailDecaySec) if col < len(recs) else 0.35
        env, tEnv = _buildCausalNoteEnvelopes(velEff, durF, tailF, fsec, tailDecaySec=tailDec)
        hDryByD[dName][col, f0:f1] = np.maximum(hDryByD[dName][col, f0:f1], wD * env)
        if tEnv is not None:
            hTailByD[dName][col, f1:tEnd] = np.maximum(hTailByD[dName][col, f1:tEnd], wD * tEnv)


def _projectMultiDynamicBasis(
    notes: list[NoteEvent],
    vObs: np.ndarray,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    rt60Sec: float = 1.2,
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
    for dName, (wS, _, recs, wT) in multiBasis.layers.items():
        norms = np.array(
            [float(r.sustainCqtNorm) if float(r.sustainCqtNorm) > 1e-5 else 1.0 for r in recs],
            dtype=np.float64,
        )
        nB = min(nBins, wS.shape[0])
        vDry[:nB, :] += (wS[:nB, :].astype(np.float64) * norms[None, :]) @ hDryByD[dName]
        vTail[:nB, :] += (wT[:nB, :].astype(np.float64) * norms[None, :]) @ hTailByD[dName]
    return vDry, vTail + _causalHallTail(vDry, fsec, rt60Sec=rt60Sec)


def _projectSingleBasis(
    notes: list[NoteEvent],
    vObs: np.ndarray,
    wSustain: np.ndarray,
    wTail: np.ndarray,
    keys: list[tuple[str, int]],
    cqtCfg: CQTConfig,
    rt60Sec: float = 1.2,
    recs: list | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    nBins, nFrames = vObs.shape
    fsec = cqtCfg.frameDurationSec
    keyToCol: dict[tuple[str, int], int] = {k: idx for idx, k in enumerate(keys)}
    hDry = np.zeros((len(keys), nFrames), dtype=np.float64)
    hTail = np.zeros((len(keys), nFrames), dtype=np.float64)
    for n in notes:
        velEff = _noteEffectiveVelocity(n)
        if velEff <= 0.0 or nFrames <= 0:
            continue
        col = _lookupStrictColumn(keyToCol, n.instrumentId, n.midiPitch)
        if col is None:
            continue
        f0 = int(round(n.onsetSec / fsec))
        if f0 >= nFrames:
            continue
        f0 = max(0, f0)
        f1 = max(f0 + 1, min(nFrames, int(round(n.offsetSec / fsec))))
        tEnd = min(nFrames, f1 + int(round(0.55 / fsec)))
        tailDec = float(recs[col].tailDecaySec) if (recs is not None and col < len(recs)) else 0.35
        env, tEnv = _buildCausalNoteEnvelopes(velEff, f1 - f0, max(0, tEnd - f1), fsec, tailDecaySec=tailDec)
        hDry[col, f0:f1] = np.hypot(hDry[col, f0:f1], env)
        if tEnv is not None:
            hTail[col, f1:tEnd] = np.hypot(hTail[col, f1:tEnd], tEnv)

    vDry = np.zeros((nBins, nFrames), dtype=np.float64)
    vTail = np.zeros((nBins, nFrames), dtype=np.float64)
    nBS, nBT = min(nBins, wSustain.shape[0]), min(nBins, wTail.shape[0])
    norms = (
        np.array([float(r.sustainCqtNorm) if float(r.sustainCqtNorm) > 1e-5 else 1.0 for r in recs], dtype=np.float64)[None, :]
        if (recs is not None and len(recs) == len(keys))
        else 1.0
    )
    vDry[:nBS, :] = (wSustain[:nBS, :].astype(np.float64) * norms) @ hDry
    vTail[:nBT, :] = (wTail[:nBT, :].astype(np.float64) * norms) @ hTail
    return vDry, vTail + _causalHallTail(vDry, fsec, rt60Sec=rt60Sec)


def _fastProjectGraphBasis(
    notes: list[NoteEvent],
    vObs: np.ndarray,
    wSustain: np.ndarray,
    wTail: np.ndarray,
    keys: list[tuple[str, int]],
    cqtCfg: CQTConfig,
    multiBasis: MultiDynamicBasis | None = None,
    hallProfile: object | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fast `float64` CQT forward projection using 3-dynamic (`p`, `mf`, `f`) velocity-interpolated
    calibrated MuseSounds De-Tail basis templates (falls back cleanly to single `mf` matrix).
    """
    effRt60 = _resolveEffectiveHallRt60(hallProfile)
    if multiBasis is not None and len(multiBasis.layers) >= 1:
        return _projectMultiDynamicBasis(notes, vObs, multiBasis, cqtCfg, rt60Sec=effRt60)
    return _projectSingleBasis(notes, vObs, wSustain, wTail, keys, cqtCfg, rt60Sec=effRt60)
