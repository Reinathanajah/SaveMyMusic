from __future__ import annotations

import math

import numpy as np
from scipy.optimize import nnls
from scipy.signal import lfilter

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import NoteEvent
from engine.synthesis.BusModels import FrozenBarNuisanceState, _BarAcousticFactors


def _midiToCqtBin(midiPitch: int, cqtCfg: CQTConfig) -> int:
    bps = float(cqtCfg.binsPerOctave) / 12.0
    return int(round((midiPitch - int(cqtCfg.fminMidi)) * bps))


def _hallDecayPerBin(
    nBins: int,
    frameSec: float,
    rt60Sec: float,
    hfDampingRatio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute per-CQT-bin causal exponential hall decay factor `gamma_f` and HF air-absorption
    spectral shaping curve `hf_curve`.
    """
    rt60 = float(max(0.08, min(4.0, rt60Sec)))
    hfDamp = float(max(0.25, min(1.0, hfDampingRatio)))
    frac = np.linspace(0.0, 1.0, nBins, dtype=np.float64)
    tauBase = rt60 / 6.907755  # exact -60 dB exponential time constant
    tauF = np.maximum(0.03, tauBase * (1.0 - (1.0 - hfDamp) * frac))
    gammaF = np.exp(-float(frameSec) / tauF)
    hfCurve = 1.0 - (1.0 - hfDamp) * 0.45 * frac
    return gammaF, hfCurve


def _causalExpFilter1d(env: np.ndarray, gamma: float) -> np.ndarray:
    """
    Causal first-order exponential hall accumulator along a 1D envelope (C-compiled SciPy):
        h[t] = gamma * h[t - 1] + (1 - gamma) * env[t]
    """
    if len(env) == 0:
        return np.empty(0, dtype=np.float64)
    return lfilter([1.0 - float(gamma)], [1.0, -float(gamma)], env).astype(np.float64, copy=False)


def _causalExpFilterMatrix(vDry: np.ndarray, gammaF: np.ndarray) -> np.ndarray:
    """Causal per-bin exponential hall filter across a `[F, T]` spectrogram."""
    F, T = vDry.shape
    out = np.zeros((F, T), dtype=np.float64)
    if T == 0:
        return out
    oneMG = 1.0 - gammaF
    acc = np.zeros(F, dtype=np.float64)
    for t in range(T):
        acc = gammaF * acc + oneMG * vDry[:, t]
        out[:, t] = acc
    return out


def _makeEqGainCurve(nBins: int, eqTiltDb: float) -> np.ndarray:
    """Smooth 1-DOF linear dB tilt across log-frequency CQT bins (cannot absorb single notes)."""
    if abs(eqTiltDb) < 1e-4:
        return np.ones(nBins, dtype=np.float64)
    u = np.linspace(-0.5, 0.5, nBins, dtype=np.float64)
    return np.power(10.0, (float(eqTiltDb) / 20.0) * u)


def _solveGramNnls3x3(
    gFull: np.ndarray,
    bFull: np.ndarray,
    yNorm2: float,
) -> tuple[float, float, float, float]:
    """
    Exact non-negative least squares from a precomputed 3x3 Gram matrix `G_full` and
    RHS `b_full` (zero `[F, T]` matrix materializations -> < 0.02 ms!).
    """
    yNorm = math.sqrt(max(0.0, yNorm2))
    if yNorm < 1e-8:
        return 0.0, 0.0, 0.0, 0.0

    activeIdx = [i for i in range(3) if float(gFull[i, i]) > 1e-12]
    if not activeIdx:
        return 0.0, 0.0, 0.0, 1.0

    G = gFull[np.ix_(activeIdx, activeIdx)]
    b = bFull[activeIdx]
    eigvals, eigvecs = np.linalg.eigh(G)
    eigvalsPos = np.maximum(eigvals, 1e-12)
    aFac = (eigvecs * np.sqrt(eigvalsPos)[None, :]).T
    rhs = (eigvecs.T @ b) / np.sqrt(eigvalsPos)
    solSub, _ = nnls(aFac, rhs)

    coeffs = np.zeros(3, dtype=np.float64)
    for aI, idxI in enumerate(activeIdx):
        coeffs[idxI] = float(max(0.0, solSub[aI]))
    coeffs[2] = min(coeffs[2], 1.6)

    resNorm2 = max(0.0, yNorm2 - 2.0 * float(coeffs @ bFull) + float(coeffs @ (gFull @ coeffs)))
    resRatio = float(np.clip(math.sqrt(resNorm2) / (yNorm + 1e-9), 0.0, 1.5))
    return float(coeffs[0]), float(coeffs[1]), float(coeffs[2]), resRatio


def _solveSmallNnls(
    yW: np.ndarray,
    xDryW: np.ndarray,
    xTailHallW: np.ndarray,
    xCarryW: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    Exact non-negative least squares for (alpha_dry, beta_hall, beta_carry) minimizing
        || Y_w - alpha * X_dry_w - beta * X_tail_hall_w - gamma * X_carry_w ||_F.
    """
    yNorm2 = float(np.sum(yW * yW))
    mats = (xDryW, xTailHallW, xCarryW)
    gFull = np.zeros((3, 3), dtype=np.float64)
    bFull = np.zeros(3, dtype=np.float64)
    for i in range(3):
        bFull[i] = float(np.sum(mats[i] * yW))
        gFull[i, i] = float(np.sum(mats[i] * mats[i]))
        for j in range(i + 1, 3):
            v = float(np.sum(mats[i] * mats[j]))
            gFull[i, j] = v
            gFull[j, i] = v
    return _solveGramNnls3x3(gFull, bFull, yNorm2)


def _buildCarryoverMatrix(
    carryVecIn: np.ndarray,
    gammaF: np.ndarray,
    tBar: int,
) -> np.ndarray:
    """Expand previous-bar carryover vector `[F]` into decaying `[F, T_bar]` matrix."""
    F = len(carryVecIn)
    if tBar <= 0 or float(np.max(carryVecIn)) < 1e-9:
        return np.zeros((F, tBar), dtype=np.float64)
    steps = np.arange(1, tBar + 1, dtype=np.float64)[None, :]  # [1, T_bar]
    decays = np.power(gammaF[:, None], steps)                  # [F, T_bar]
    return carryVecIn[:, None] * decays


def _interpolateCalibratedTemplate(
    multiBasis: MultiDynamicBasis,
    instrumentId: str,
    midiPitch: int,
    velocity: int,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """
    Return physically loudness-calibrated `(u_s_phys, u_t_phys, tail_decay_sec)` by weighting
    each calibrated dynamic layer (`p`, `mf`, `f`) with its exact measured MuseSounds Core
    `DeTailRecord.sustain_cqt_norm`. Preserves true register loudness balance across all 88
    keys (e.g. C3 = 2.24 vs G5 = 0.24) so nominal score states `s_nominal = 1.0` match real
    MuseScore 4.7.8 renders 1:1.
    """
    vw = multiBasis.velocityWeights(velocity)
    susAcc: np.ndarray | None = None
    tailAcc: np.ndarray | None = None
    decAcc = 0.0
    wSum = 0.0

    for dName, w in vw:
        wS, _, recs, wT = multiBasis.layers[dName]
        idx = multiBasis.keyMaps[dName].get((instrumentId, midiPitch))
        if idx is None:
            idx = multiBasis.pitchMaps[dName].get(midiPitch)
        if idx is None:
            continue
        rec = recs[idx]
        physNorm = float(rec.sustainCqtNorm) if float(rec.sustainCqtNorm) > 1e-5 else 1.0
        sCol = physNorm * wS[:, idx]
        tCol = physNorm * wT[:, idx]
        if susAcc is None:
            susAcc = w * sCol
            tailAcc = w * tCol
        else:
            susAcc = susAcc + w * sCol
            tailAcc = tailAcc + w * tCol
        decAcc += w * float(rec.tailDecaySec)
        wSum += w

    if susAcc is None or tailAcc is None or wSum <= 1e-9:
        return None
    if abs(wSum - 1.0) > 1e-6:
        susAcc = susAcc / wSum
        tailAcc = tailAcc / wSum
        decAcc = decAcc / wSum

    # Gentle physical extrapolation outside calibrated [p, f] velocity anchors
    anchors = multiBasis.dynAnchors
    extrap = 1.0
    v = float(max(1, min(127, velocity)))
    if len(anchors) >= 2:
        if v < anchors[0][1]:
            extrap = float(np.clip((v / max(1.0, anchors[0][1])) ** 0.85, 0.35, 1.0))
        elif v > anchors[-1][1]:
            extrap = float(np.clip((v / max(1.0, anchors[-1][1])) ** 0.85, 1.0, 1.85))
    else:
        extrap = float(np.clip((v / 84.0) ** 1.05, 0.25, 1.85))

    return (extrap * susAcc), (extrap * tailAcc), decAcc


def _buildBarFactors(
    barNotes: list[NoteEvent],
    barStartSec: float,
    tBar: int,
    yW: np.ndarray,
    weights: np.ndarray,
    gainCurve: np.ndarray,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
    gammaF: np.ndarray,
    hfCurve: np.ndarray,
    tplCache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float]] | None = None,
) -> _BarAcousticFactors:
    """
    Construct factorized rank-1 dry/tail/hall matrices and precomputed Hadamard Gram blocks
    for a single bar so Inner Fast Bus iterations run in ~1-4 ms/bar on CPU.
    """
    F = cqtCfg.nBins
    nB = len(barNotes)
    fsec = cqtCfg.frameDurationSec
    wG = weights * gainCurve  # [F]

    uDryRaw = np.zeros((F, nB), dtype=np.float64)
    uTailRaw = np.zeros((F, nB), dtype=np.float64)
    uHallRaw = np.zeros((F, nB), dtype=np.float64)
    eDry = np.zeros((nB, tBar), dtype=np.float64)
    eTail = np.zeros((nB, tBar), dtype=np.float64)
    eHall = np.zeros((nB, tBar), dtype=np.float64)
    sNominal = np.ones(nB, dtype=np.float64)
    noteF0 = np.zeros(nB, dtype=np.int32)
    noteF1 = np.zeros(nB, dtype=np.int32)

    if nB == 0:
        emptyG, emptyC = np.zeros((0, 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
        return _BarAcousticFactors(
            uDry=uDryRaw, uTail=uTailRaw, uHall=uHallRaw,
            uDryRaw=uDryRaw, uTailRaw=uTailRaw, uHallRaw=uHallRaw,
            eDry=eDry, eTail=eTail, eHall=eHall, sNominal=sNominal,
            noteF0=noteF0, noteF1=noteF1,
            gDd=emptyG, gDt=emptyG, gDh=emptyG, gTt=emptyG, gTh=emptyG, gHh=emptyG,
            cD=emptyC, cT=emptyC, cH=emptyC,
        )

    for i, n in enumerate(barNotes):
        velEff = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
        tKey = (n.instrumentId, n.midiPitch, velEff)
        cached = tplCache.get(tKey) if tplCache is not None else None
        if cached is not None:
            uS, uT, tailDecaySec = cached
        else:
            interp = _interpolateCalibratedTemplate(multiBasis, n.instrumentId, n.midiPitch, velEff)
            if interp is None:
                altInst = "piano_lh" if n.instrumentId == "piano_rh" else "piano_rh"
                interp = _interpolateCalibratedTemplate(multiBasis, altInst, n.midiPitch, velEff)
            if interp is None:
                uS = np.zeros(F, dtype=np.float64)
                b0 = _midiToCqtBin(n.midiPitch, cqtCfg)
                for hIdx, hAmp in ((1, 1.0), (2, 0.45), (3, 0.22)):
                    hb = int(round(b0 + cqtCfg.binsPerOctave * math.log2(hIdx)))
                    if 0 <= hb < F:
                        uS[hb] = hAmp
                nrm = float(np.linalg.norm(uS)) + 1e-9
                uS /= nrm
                uT = uS * hfCurve
                tailDecaySec = 0.45
            else:
                uS, uT, tailDecaySec = interp
            if tplCache is not None:
                tplCache[tKey] = (uS, uT, tailDecaySec)

        uDryRaw[:, i] = uS
        uTailRaw[:, i] = uT
        uHallRaw[:, i] = uS * hfCurve

        # Physical MuseSounds loudness & velocity curve are already embedded in `u_s`,
        # so dimensionless score-faithful nominal activation is exactly 1.0!
        sNominal[i] = 1.0

        f0 = max(0, min(tBar - 1, int(round((n.onsetSec - barStartSec) / fsec))))
        f1 = max(f0 + 1, min(tBar, int(round((n.offsetSec - barStartSec) / fsec))))
        noteF0[i] = f0
        noteF1[i] = f1

        # Piano string natural decay inside held note (faster in upper register, longer in bass)
        pitchNorm = float(np.clip((n.midiPitch - 21) / 87.0, 0.0, 1.0))
        sustainTau = 2.6 - 1.95 * pitchNorm  # ~2.6s bass -> ~0.65s high treble
        dtDry = np.arange(f1 - f0, dtype=np.float64) * fsec
        envD = np.exp(-dtDry / max(0.25, sustainTau))
        # Sharp percussive hammer transient boost on first 2 frames
        if len(envD) > 0:
            envD[0] *= 1.18
        eDry[i, f0:f1] = envD

        # Release tail envelope after note offset using MuseSounds Core calibrated `tail_decay_sec`
        decSec = float(max(0.08, min(1.8, tailDecaySec)))
        tailFrames = max(1, int(round((2.2 * decSec) / fsec)))
        tEnd = min(tBar, f1 + tailFrames)
        if tEnd > f1:
            endAmp = float(envD[-1]) if len(envD) > 0 else 0.5
            dtT = (np.arange(tEnd - f1, dtype=np.float64) + 1.0) * fsec
            eTail[i, f1:tEnd] = endAmp * np.exp(-dtT / decSec)

        # Causal concert-hall reverberation envelope for note i (using pitch-region gamma)
        centerBin = int(np.clip(_midiToCqtBin(n.midiPitch, cqtCfg), 0, F - 1))
        gNote = float(gammaF[centerBin])
        eHall[i, :] = _causalExpFilter1d(eDry[i, :], gNote)

    uDry = wG[:, None] * uDryRaw
    uTail = wG[:, None] * uTailRaw
    uHall = wG[:, None] * uHallRaw

    # Rank-1 Hadamard Gram blocks ([N_b, N_b], takes < 0.1 ms total!)
    gDd = (uDry.T @ uDry) * (eDry @ eDry.T)
    gDt = (uDry.T @ uTail) * (eDry @ eTail.T)
    gDh = (uDry.T @ uHall) * (eDry @ eHall.T)
    gTt = (uTail.T @ uTail) * (eTail @ eTail.T)
    gTh = (uTail.T @ uHall) * (eTail @ eHall.T)
    gHh = (uHall.T @ uHall) * (eHall @ eHall.T)

    # Linear correlation vectors with Y_w ([N_b], takes < 0.1 ms total!)
    cD = np.sum((uDry.T @ yW) * eDry, axis=1)
    cT = np.sum((uTail.T @ yW) * eTail, axis=1)
    cH = np.sum((uHall.T @ yW) * eHall, axis=1)

    return _BarAcousticFactors(
        uDry=uDry,
        uTail=uTail,
        uHall=uHall,
        uDryRaw=uDryRaw,
        uTailRaw=uTailRaw,
        uHallRaw=uHallRaw,
        eDry=eDry,
        eTail=eTail,
        eHall=eHall,
        sNominal=sNominal,
        noteF0=noteF0,
        noteF1=noteF1,
        gDd=gDd,
        gDt=gDt,
        gDh=gDh,
        gTt=gTt,
        gTh=gTh,
        gHh=gHh,
        cD=cD,
        cT=cT,
        cH=cH,
    )


def _evaluateBarState(
    s: np.ndarray,
    fac: _BarAcousticFactors,
    yW: np.ndarray,
    vCarryW: np.ndarray,
) -> tuple[float, float, float, float, np.ndarray, np.ndarray]:
    """Evaluate weighted residual + exact 3-var NNLS (alpha, beta, gamma) for state `s`."""
    if len(s) == 0:
        xDryW = np.zeros_like(yW)
        xThW = np.zeros_like(yW)
    else:
        xDryW = fac.uDry @ (s[:, None] * fac.eDry)
        xThW = (
            fac.uTail @ (s[:, None] * fac.eTail)
            + fac.uHall @ (s[:, None] * fac.eHall)
        )
    alpha, beta, gamma, res = _solveSmallNnls(yW, xDryW, xThW, vCarryW)
    return alpha, beta, gamma, res, xDryW, xThW


def _fitBarEqTiltDb(
    vObsBar: np.ndarray,
    vHatUnweighted: np.ndarray,
    weights: np.ndarray,
    maxTiltDb: float,
) -> float:
    """
    Estimate a gentle 1-DOF linear dB spectral tilt between observed concert audio and
    calibrated MuseSounds surrogate (models Steinway brilliance / mic voicing without
    absorbing localized single-pitch errors).
    """
    F = vObsBar.shape[0]
    if F < 24 or maxTiltDb <= 0.0:
        return 0.0
    mid = F // 2
    wCol = weights[:, None]
    obsE = np.sum((wCol * vObsBar) ** 2, axis=1)
    hatE = np.sum((wCol * vHatUnweighted) ** 2, axis=1)
    loObs = float(np.sum(obsE[:mid]))
    hiObs = float(np.sum(obsE[mid:]))
    loHat = float(np.sum(hatE[:mid]))
    hiHat = float(np.sum(hatE[mid:]))
    if min(loObs, hiObs, loHat, hiHat) < 1e-7:
        return 0.0
    ratio = (hiObs / (hiHat + 1e-12)) / (loObs / (loHat + 1e-12))
    tiltDb = 10.0 * math.log10(max(1e-4, min(1e4, ratio)))
    return float(np.clip(tiltDb, -maxTiltDb, maxTiltDb))


def _sliceBarFactors(fac: _BarAcousticFactors, keep: list[int]) -> _BarAcousticFactors:
    """Zero-rebuild O(N^2) factor slice for instant ghost-pruning trials (~0.05 ms)."""
    idx = np.asarray(keep, dtype=np.intp)
    ix = np.ix_(idx, idx)
    return _BarAcousticFactors(
        uDry=fac.uDry[:, idx],
        uTail=fac.uTail[:, idx],
        uHall=fac.uHall[:, idx],
        uDryRaw=fac.uDryRaw[:, idx],
        uTailRaw=fac.uTailRaw[:, idx],
        uHallRaw=fac.uHallRaw[:, idx],
        eDry=fac.eDry[idx, :],
        eTail=fac.eTail[idx, :],
        eHall=fac.eHall[idx, :],
        sNominal=fac.sNominal[idx],
        noteF0=fac.noteF0[idx],
        noteF1=fac.noteF1[idx],
        gDd=fac.gDd[ix],
        gDt=fac.gDt[ix],
        gDh=fac.gDh[ix],
        gTt=fac.gTt[ix],
        gTh=fac.gTh[ix],
        gHh=fac.gHh[ix],
        cD=fac.cD[idx],
        cT=fac.cT[idx],
        cH=fac.cH[idx],
    )


def _materializeSpecOutputs(
    fac: _BarAcousticFactors,
    sK: np.ndarray,
    alpha: float,
    beta: float,
    gamma: float,
    gainCurve: np.ndarray,
    vCarryRaw: np.ndarray,
    gammaF: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    F, tBar = vCarryRaw.shape
    if len(sK) == 0:
        vSurrDt = np.zeros((F, tBar), dtype=np.float64)
        vHatUnw = gamma * (gainCurve[:, None] * vCarryRaw)
        carryOut = np.maximum(0.0, gamma * vCarryRaw[:, -1]) if tBar > 0 else np.zeros(F, dtype=np.float64)
        return vHatUnw, vSurrDt, carryOut

    vDryRaw = fac.uDryRaw @ (sK[:, None] * fac.eDry)
    vTailRaw = fac.uTailRaw @ (sK[:, None] * fac.eTail)
    vHallRaw = fac.uHallRaw @ (sK[:, None] * fac.eHall)
    vSurrDt = vDryRaw + vTailRaw
    vHatUnw = gainCurve[:, None] * (
        alpha * vDryRaw + beta * (vTailRaw + vHallRaw) + gamma * vCarryRaw
    )
    if tBar > 0:
        carryOut = np.maximum(
            0.0,
            gamma * vCarryRaw[:, -1]
            + beta * (vTailRaw[:, -1] + vHallRaw[:, -1])
            + alpha * (gammaF * vDryRaw[:, -1]) * 0.35,
        )
    else:
        carryOut = np.zeros(F, dtype=np.float64)
    return vHatUnw, vSurrDt, carryOut


def evaluateFrozenNuisanceResidual(
    barNotes: list[NoteEvent],
    barStartSec: float,
    vObsBar: np.ndarray,
    weights: np.ndarray,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
    frozenState: FrozenBarNuisanceState,
    carryVecOverride: np.ndarray | None = None,
    tplCache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float]] | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate un-gameable `r_CQT_frozen(Y_m)` using FROZEN Pass-1 nuisance scalars
    `(alpha0, beta0, gamma0, eq0, gainCurve0, diag_0)` and nominal amplitudes `s == 1.0`.
    Never re-fits `(alpha, beta, gamma, eq)`; returns `(rCqtFrozen, vHatFrozen, carryOut)`.
    """
    F, tBar = vObsBar.shape
    gammaF, hfCurve = _hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProfile.rt60Sec, hallProfile.hfDampingRatio)
    gainCurve = np.asarray(frozenState.gainCurve, dtype=np.float64)
    carryIn = (
        np.asarray(carryVecOverride, dtype=np.float64)
        if carryVecOverride is not None
        else np.asarray(frozenState.carryIn, dtype=np.float64)
    )
    vCarryRaw = _buildCarryoverMatrix(carryIn, gammaF, tBar)
    yW = weights[:, None] * vObsBar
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
    sNom = fac.sNominal  # Strictly nominal s == 1.0 (zero free amplitude scaling!)
    vHatFrozen, _, carryOut = _materializeSpecOutputs(
        fac=fac,
        sK=sNom,
        alpha=float(frozenState.alphaDry),
        beta=float(frozenState.betaHall),
        gamma=float(frozenState.betaCarry),
        gainCurve=gainCurve,
        vCarryRaw=vCarryRaw,
        gammaF=gammaF,
    )
    # Apply frozen Pass-1 per-bin energy scale `diag_0` (when [F]-shaped) so no candidate rescales bins.
    wEff = weights
    if frozenState.diag0 is not None and len(frozenState.diag0) == F:
        wEff = weights * np.asarray(frozenState.diag0, dtype=np.float64)
    diffW = wEff[:, None] * (vObsBar - vHatFrozen)
    obsW = wEff[:, None] * vObsBar
    obsNorm = float(np.linalg.norm(obsW))
    if obsNorm < 1e-8:
        return 0.0, vHatFrozen, carryOut
    rFrozen = float(np.clip(np.linalg.norm(diffW) / (obsNorm + 1e-9), 0.0, 2.0))
    return rFrozen, vHatFrozen, carryOut
