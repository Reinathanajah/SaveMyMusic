from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import nnls
from scipy.signal import lfilter

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import NoteEvent
from engine.synthesis.BusModels import FrozenBarNuisanceState, _BarAcousticFactors

_PERCUSSIVE_HINTS: tuple[str, ...] = (
    "piano", "harpsichord", "celesta", "harp", "guitar", "pizz",
    "marimba", "vibraphone", "xylophone", "timpani", "perc", "glock",
)


def _isPercussiveInstrument(instrumentId: str) -> bool:
    low = instrumentId.lower()
    return any(tok in low for tok in _PERCUSSIVE_HINTS)


def _midiToCqtBin(midiPitch: int, cqtCfg: CQTConfig, hotDb: Any | None = None) -> int:
    """Map MIDI pitch to clamped non-negative CQT bin index, following `hotDb` when supplied."""
    fminMidi = int(getattr(hotDb, "fminMidi", cqtCfg.fminMidi)) if hotDb is not None else int(cqtCfg.fminMidi)
    bpo = float(getattr(hotDb, "binsPerOctave", cqtCfg.binsPerOctave)) if hotDb is not None else float(cqtCfg.binsPerOctave)
    nBins = (
        int(hotDb.vCqt.shape[0])
        if (hotDb is not None and hasattr(hotDb, "vCqt") and getattr(hotDb.vCqt, "ndim", 0) == 2 and hotDb.vCqt.shape[0] > 0)
        else int(cqtCfg.nBins)
    )
    raw = int(round((int(midiPitch) - fminMidi) * (bpo / 12.0)))
    return max(0, min(max(0, nBins - 1), raw))


def _hallDecayPerBin(
    nBins: int,
    frameSec: float,
    rt60Sec: float,
    hfDampingRatio: float,
    alreadyDereverbedFraction: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-CQT-bin causal exponential hall decay `gammaF` and HF air-absorption `hfCurve`."""
    if nBins < 0 or not math.isfinite(float(frameSec)) or float(frameSec) <= 0.0:
        raise ValueError(f"Invalid _hallDecayPerBin params: nBins={nBins}, frameSec={frameSec!r}")
    if not math.isfinite(float(rt60Sec)) or float(rt60Sec) < 0.0 or not math.isfinite(float(hfDampingRatio)):
        raise ValueError(f"Non-finite or negative hall params: rt60Sec={rt60Sec!r}, hfDampingRatio={hfDampingRatio!r}")
    if not math.isfinite(float(alreadyDereverbedFraction)):
        raise ValueError(f"Non-finite alreadyDereverbedFraction: {alreadyDereverbedFraction!r}")
    hfDamp = float(max(0.25, min(1.0, float(hfDampingRatio))))
    frac = np.linspace(0.0, 1.0, nBins, dtype=np.float64) if nBins > 0 else np.empty(0, dtype=np.float64)
    hfCurve = 1.0 - (1.0 - hfDamp) * 0.45 * frac
    effRt60 = float(rt60Sec) * (1.0 - float(np.clip(alreadyDereverbedFraction, 0.0, 1.0)))
    if effRt60 <= 1e-6:
        return np.zeros(nBins, dtype=np.float64), hfCurve
    tauBase = float(min(4.0, effRt60)) / 6.907755
    tauF = np.maximum(1e-5, tauBase * (1.0 - (1.0 - hfDamp) * frac))
    return np.exp(-float(frameSec) / tauF), hfCurve


def _hallDecayFromProfile(
    nBins: int,
    frameSec: float,
    hallProfile: HallAcousticProfile,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive per-bin causal hall decay `(gammaF, hfCurve)` from `hallProfile` with dereverb parity."""
    derevFrac = float(getattr(hallProfile, "alreadyDereverbedFraction", 0.0))
    return _hallDecayPerBin(nBins, frameSec, hallProfile.rt60Sec, hallProfile.hfDampingRatio, derevFrac)


def _causalExpFilter1d(env: np.ndarray, gamma: float) -> np.ndarray:
    """Causal first-order exponential hall accumulator along a 1D envelope (C-compiled SciPy)."""
    if len(env) == 0:
        return np.empty(0, dtype=np.float64)
    g = float(np.clip(float(gamma), 0.0, 1.0 - 1e-9))
    if g <= 1e-12:
        return np.asarray(env, dtype=np.float64).copy()
    return lfilter([1.0 - g], [1.0, -g], env).astype(np.float64, copy=False)


def _causalExpFilterMatrix(vDry: np.ndarray, gammaF: np.ndarray) -> np.ndarray:
    """Causal per-bin exponential hall filter across `[F, T]` using C-compiled `scipy.signal.lfilter`."""
    F, T = vDry.shape
    if F == 0 or T == 0:
        return np.zeros((F, T), dtype=np.float64)
    gVec = np.clip(np.asarray(gammaF, dtype=np.float64), 0.0, 1.0 - 1e-9)
    if float(np.max(np.abs(gVec - gVec[0]))) <= 1e-12:
        g0 = float(gVec[0])
        return np.asarray(vDry, dtype=np.float64).copy() if g0 <= 1e-12 else lfilter([1.0 - g0], [1.0, -g0], vDry, axis=1)
    out = np.empty((F, T), dtype=np.float64)
    for f in range(F):
        g = float(gVec[f])
        out[f] = vDry[f] if g <= 1e-12 else lfilter([1.0 - g], [1.0, -g], vDry[f])
    return out


def _makeEqGainCurve(nBins: int, eqTiltDb: float) -> np.ndarray:
    """Smooth 1-DOF linear dB tilt across log-frequency CQT bins (cannot absorb single notes)."""
    if abs(eqTiltDb) < 1e-4:
        return np.ones(nBins, dtype=np.float64)
    u = np.linspace(-0.5, 0.5, nBins, dtype=np.float64)
    return np.power(10.0, (float(eqTiltDb) / 20.0) * u)


def _solveSubGramNnls(gSub: np.ndarray, bSub: np.ndarray) -> np.ndarray:
    """Solve PSD Gram NNLS via truncated ridge-stabilized eigenfactorization."""
    eigvals, eigvecs = np.linalg.eigh(0.5 * (gSub + gSub.T))
    lamMax = float(np.max(eigvals))
    if lamMax <= 1e-12:
        return np.zeros(len(bSub), dtype=np.float64)
    ridge = 1e-10 * lamMax
    keep = eigvals > ridge
    sEv = np.sqrt(eigvals[keep] + ridge)
    vKeep = eigvecs[:, keep]
    solSub, _ = nnls((vKeep * sEv[None, :]).T, (vKeep.T @ bSub) / sEv)
    return np.maximum(0.0, solSub)


def _solveGramNnls3x3(gFull: np.ndarray, bFull: np.ndarray, yNorm2: float) -> tuple[float, float, float, float]:
    """Exact 3x3 Gram NNLS with NaN guard, null-space ridge, and 2x2 re-solve on `coeffs[2] > 1.6`."""
    if not math.isfinite(float(yNorm2)) or not np.all(np.isfinite(gFull)) or not np.all(np.isfinite(bFull)):
        raise ValueError("Non-finite input (NaN or Inf) passed to _solveGramNnls3x3")
    yNorm = math.sqrt(max(0.0, float(yNorm2)))
    if yNorm < 1e-8:
        return 0.0, 0.0, 0.0, 0.0
    activeIdx = [i for i in range(3) if float(gFull[i, i]) > 1e-12]
    if not activeIdx:
        return 0.0, 0.0, 0.0, 1.0
    coeffs = np.zeros(3, dtype=np.float64)
    coeffs[activeIdx] = _solveSubGramNnls(gFull[np.ix_(activeIdx, activeIdx)], bFull[activeIdx])
    if coeffs[2] > 1.6:
        bAdj = bFull[:2] - 1.6 * gFull[:2, 2]
        act2 = [i for i in (0, 1) if float(gFull[i, i]) > 1e-12]
        coeffs = np.array([0.0, 0.0, 1.6], dtype=np.float64)
        if act2:
            coeffs[act2] = _solveSubGramNnls(gFull[np.ix_(act2, act2)], bAdj[act2])
    resNorm2 = max(0.0, float(yNorm2) - 2.0 * float(coeffs @ bFull) + float(coeffs @ (gFull @ coeffs)))
    resRatio = float(np.clip(math.sqrt(resNorm2) / (yNorm + 1e-9), 0.0, 1.5))
    return float(coeffs[0]), float(coeffs[1]), float(coeffs[2]), resRatio


def _solveSmallNnls(
    yW: np.ndarray, xDryW: np.ndarray, xTailHallW: np.ndarray, xCarryW: np.ndarray
) -> tuple[float, float, float, float]:
    """Exact 3-var NNLS for `(alphaDry, betaHall, betaCarry)` minimizing Frobenius norm."""
    mats = (xDryW, xTailHallW, xCarryW)
    gFull, bFull = np.zeros((3, 3), dtype=np.float64), np.zeros(3, dtype=np.float64)
    for i in range(3):
        bFull[i], gFull[i, i] = float(np.sum(mats[i] * yW)), float(np.sum(mats[i] * mats[i]))
        for j in range(i + 1, 3):
            gFull[i, j] = gFull[j, i] = float(np.sum(mats[i] * mats[j]))
    return _solveGramNnls3x3(gFull, bFull, float(np.sum(yW * yW)))


def _buildCarryoverMatrix(carryVecIn: np.ndarray, gammaF: np.ndarray, tBar: int) -> np.ndarray:
    """Expand non-negative previous-bar carryover vector `[F]` into decaying `[F, T_bar]` matrix."""
    F = len(carryVecIn)
    if F == 0 or tBar <= 0:
        return np.zeros((F, max(0, tBar)), dtype=np.float64)
    carryPos = np.maximum(0.0, np.asarray(carryVecIn, dtype=np.float64))
    if float(np.max(carryPos)) < 1e-9:
        return np.zeros((F, tBar), dtype=np.float64)
    steps = np.arange(1, tBar + 1, dtype=np.float64)[None, :]
    return carryPos[:, None] * np.power(gammaF[:, None], steps)


def _velocityExtrapolationFactor(dynAnchors: list[tuple[str, float]], velocity: int) -> float:
    """Gentle physical velocity scaling relative to sorted calibrated dynamic anchors."""
    anchors = sorted(dynAnchors, key=lambda x: float(x[1]))
    v = float(max(1, min(127, velocity)))
    if len(anchors) >= 2:
        if v < anchors[0][1]:
            return float(np.clip((v / max(1.0, float(anchors[0][1]))) ** 0.85, 0.35, 1.0))
        if v > anchors[-1][1]:
            return float(np.clip((v / max(1.0, float(anchors[-1][1]))) ** 0.85, 1.0, 1.85))
        return 1.0
    if len(anchors) == 1:
        return float(np.clip((v / max(1.0, float(anchors[0][1]))) ** 1.05, 0.25, 1.85))
    return 1.0


def _fallbackSameInstrumentLayer(
    multiBasis: MultiDynamicBasis, instrumentId: str, midiPitch: int
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Fallback to any other calibrated layer of the exact same `instrumentId` (preferring `mf`)."""
    order = (["mf"] if "mf" in multiBasis.layers else []) + [k for k in multiBasis.layers if k != "mf"]
    for dName in order:
        idx = multiBasis.keyMaps[dName].get((instrumentId, midiPitch))
        if idx is None:
            continue
        wS, _, recs, wT = multiBasis.layers[dName]
        rec = recs[idx]
        physNorm = float(rec.sustainCqtNorm) if float(rec.sustainCqtNorm) > 1e-5 else 1.0
        return physNorm * wS[:, idx], physNorm * wT[:, idx], float(rec.tailDecaySec)
    return None


def _interpolateCalibratedTemplate(
    multiBasis: MultiDynamicBasis,
    instrumentId: str,
    midiPitch: int,
    velocity: int,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Return instrument-isolated loudness-calibrated `(uSPhys, uTPhys, tailDecaySec)`."""
    susAcc: np.ndarray | None = None
    tailAcc: np.ndarray | None = None
    decAcc, wSum = 0.0, 0.0
    for dName, w in multiBasis.velocityWeights(velocity):
        idx = multiBasis.keyMaps[dName].get((instrumentId, midiPitch))
        if idx is None:
            continue
        wS, _, recs, wT = multiBasis.layers[dName]
        rec = recs[idx]
        physNorm = float(rec.sustainCqtNorm) if float(rec.sustainCqtNorm) > 1e-5 else 1.0
        sCol, tCol = physNorm * wS[:, idx], physNorm * wT[:, idx]
        susAcc = (w * sCol) if susAcc is None else (susAcc + w * sCol)
        tailAcc = (w * tCol) if tailAcc is None else (tailAcc + w * tCol)
        decAcc += w * float(rec.tailDecaySec)
        wSum += w
    if susAcc is None or tailAcc is None or wSum <= 1e-9:
        fb = _fallbackSameInstrumentLayer(multiBasis, instrumentId, midiPitch)
        if fb is None:
            return None
        susAcc, tailAcc, decAcc, wSum = fb[0], fb[1], fb[2], 1.0
    if abs(wSum - 1.0) > 1e-6:
        susAcc, tailAcc, decAcc = susAcc / wSum, tailAcc / wSum, decAcc / wSum
    extrap = _velocityExtrapolationFactor(multiBasis.dynAnchors, velocity)
    return (extrap * susAcc), (extrap * tailAcc), decAcc


def _resolveNoteTemplateForSpec(
    note: NoteEvent, multiBasis: MultiDynamicBasis, cqtCfg: CQTConfig, hfCurve: np.ndarray,
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] | None,
    hallProfile: HallAcousticProfile | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Resolve instrument-isolated template (piano hand fallback only) with hall-aware `tplCache` key."""
    velEff = int(note.rawVelocity) if note.rawVelocity is not None else int(note.velocity)
    hfKey = (
        round(float(hallProfile.hfDampingRatio), 4)
        if hallProfile is not None
        else round(float(hfCurve[-1]) if len(hfCurve) > 0 else 1.0, 4)
    )
    tKey = (note.instrumentId, note.midiPitch, velEff, hfKey)
    if tplCache is not None and tKey in tplCache:
        return tplCache[tKey]
    interp = _interpolateCalibratedTemplate(multiBasis, note.instrumentId, note.midiPitch, velEff)
    if interp is None and note.instrumentId in ("piano_rh", "piano_lh"):
        altInst = "piano_lh" if note.instrumentId == "piano_rh" else "piano_rh"
        interp = _interpolateCalibratedTemplate(multiBasis, altInst, note.midiPitch, velEff)
    if interp is None:
        F, b0 = len(hfCurve), _midiToCqtBin(note.midiPitch, cqtCfg)
        uS = np.zeros(F, dtype=np.float64)
        for hIdx, hAmp in ((1, 1.0), (2, 0.45), (3, 0.22)):
            hb = int(round(b0 + cqtCfg.binsPerOctave * math.log2(hIdx)))
            if 0 <= hb < F:
                uS[hb] = hAmp
        velScale = float(np.clip((max(1, min(127, velEff)) / 84.0) ** 0.85, 0.25, 1.5))
        uS = (velScale / (float(np.linalg.norm(uS)) + 1e-9)) * uS
        interp = (uS, uS * hfCurve, 0.45)
    if tplCache is not None:
        tplCache[tKey] = interp
    return interp


def _computeNoteEnvelopes(
    note: NoteEvent, barStartSec: float, tBar: int, fsec: float, tailDecaySec: float,
    gammaF: np.ndarray, cqtCfg: CQTConfig,
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(f0, f1, eDry, eTail, eHall)` guarding out-of-bar notes, orchestra sustain, and release reverb."""
    eDry = np.zeros(tBar, dtype=np.float64)
    eTail = np.zeros(tBar, dtype=np.float64)
    if tBar <= 0:
        return 0, 0, eDry, eTail, np.zeros(0, dtype=np.float64)
    rawF0 = int(round((note.onsetSec - barStartSec) / fsec))
    rawF1 = int(round((note.offsetSec - barStartSec) / fsec))
    if rawF1 <= 0 or rawF0 >= tBar:
        return 0, 0, eDry, eTail, np.zeros(tBar, dtype=np.float64)
    f0 = max(0, rawF0)
    f1 = max(f0 + 1, min(tBar, rawF1))
    nDry = f1 - f0
    if _isPercussiveInstrument(note.instrumentId):
        sustainTau = 2.6 - 1.95 * float(np.clip((note.midiPitch - 21) / 87.0, 0.0, 1.0))
        dtOffset = max(0.0, barStartSec - note.onsetSec) if rawF0 < 0 else 0.0
        envD = np.exp(-(dtOffset + np.arange(nDry, dtype=np.float64) * fsec) / max(0.25, sustainTau))
        if rawF0 >= 0 and nDry > 0:
            envD[0] *= 1.18
    else:
        envD = np.ones(nDry, dtype=np.float64)
    eDry[f0:f1] = envD
    decSec = float(max(0.08, min(1.8, tailDecaySec)))
    tEnd = min(tBar, f1 + max(1, int(round((2.2 * decSec) / fsec))))
    if tEnd > f1:
        endAmp = float(envD[-1]) if nDry > 0 else 0.5
        eTail[f1:tEnd] = endAmp * np.exp(-((np.arange(tEnd - f1, dtype=np.float64) + 1.0) * fsec) / decSec)
    gNote = float(gammaF[min(len(gammaF) - 1, _midiToCqtBin(note.midiPitch, cqtCfg))]) if len(gammaF) else 0.0
    eHall = np.zeros(tBar, dtype=np.float64) if gNote <= 1e-12 else _causalExpFilter1d(eDry + eTail, gNote)
    return f0, f1, eDry, eTail, eHall


def _buildBarFactors(
    barNotes: list[NoteEvent],
    barStartSec: float,
    tBar: int,
    yW: np.ndarray,
    weights: np.ndarray,
    gainCurve: np.ndarray,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile | None = None,
    gammaF: np.ndarray | None = None,
    hfCurve: np.ndarray | None = None,
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] | None = None,
) -> _BarAcousticFactors:
    """Construct factorized rank-1 dry/tail/hall matrices and Hadamard Gram blocks for a bar."""
    F, nB, fsec = int(cqtCfg.nBins), len(barNotes), cqtCfg.frameDurationSec
    if yW.shape[0] != F or len(weights) != F or len(gainCurve) != F:
        raise ValueError(f"_buildBarFactors bin mismatch: F={F}, yW={yW.shape}, weights={len(weights)}, gain={len(gainCurve)}")
    wG = weights * gainCurve
    tSafe = max(0, int(tBar))
    uDryRaw, uTailRaw, uHallRaw = np.zeros((F, nB)), np.zeros((F, nB)), np.zeros((F, nB))
    eDry, eTail, eHall = np.zeros((nB, tSafe)), np.zeros((nB, tSafe)), np.zeros((nB, tSafe))
    sNominal = np.ones(nB, dtype=np.float64)
    noteF0, noteF1 = np.zeros(nB, dtype=np.int32), np.zeros(nB, dtype=np.int32)
    if nB == 0 or tSafe == 0:
        emptyG, emptyC = np.zeros((nB, nB), dtype=np.float64), np.zeros(nB, dtype=np.float64)
        return _BarAcousticFactors(
            uDry=uDryRaw, uTail=uTailRaw, uHall=uHallRaw,
            uDryRaw=uDryRaw, uTailRaw=uTailRaw, uHallRaw=uHallRaw,
            eDry=eDry, eTail=eTail, eHall=eHall, sNominal=sNominal, noteF0=noteF0, noteF1=noteF1,
            gDd=emptyG, gDt=emptyG, gDh=emptyG, gTt=emptyG, gTh=emptyG, gHh=emptyG, cD=emptyC, cT=emptyC, cH=emptyC,
        )
    gF = gammaF if gammaF is not None else np.zeros(F, dtype=np.float64)
    hfC = hfCurve if hfCurve is not None else np.ones(F, dtype=np.float64)
    for i, n in enumerate(barNotes):
        uS, uT, tailDecaySec = _resolveNoteTemplateForSpec(n, multiBasis, cqtCfg, hfC, tplCache, hallProfile)
        uDryRaw[:, i], uTailRaw[:, i], uHallRaw[:, i] = uS, uT, uS * hfC
        f0, f1, eDry[i], eTail[i], eHall[i] = _computeNoteEnvelopes(n, barStartSec, tSafe, fsec, tailDecaySec, gF, cqtCfg)
        noteF0[i], noteF1[i] = f0, f1
    uDry, uTail, uHall = wG[:, None] * uDryRaw, wG[:, None] * uTailRaw, wG[:, None] * uHallRaw
    gDd, gDt, gDh = (uDry.T @ uDry) * (eDry @ eDry.T), (uDry.T @ uTail) * (eDry @ eTail.T), (uDry.T @ uHall) * (eDry @ eHall.T)
    gTt, gTh, gHh = (uTail.T @ uTail) * (eTail @ eTail.T), (uTail.T @ uHall) * (eTail @ eHall.T), (uHall.T @ uHall) * (eHall @ eHall.T)
    cD, cT, cH = np.sum((uDry.T @ yW) * eDry, axis=1), np.sum((uTail.T @ yW) * eTail, axis=1), np.sum((uHall.T @ yW) * eHall, axis=1)
    return _BarAcousticFactors(
        uDry=uDry, uTail=uTail, uHall=uHall, uDryRaw=uDryRaw, uTailRaw=uTailRaw, uHallRaw=uHallRaw,
        eDry=eDry, eTail=eTail, eHall=eHall, sNominal=sNominal, noteF0=noteF0, noteF1=noteF1,
        gDd=gDd, gDt=gDt, gDh=gDh, gTt=gTt, gTh=gTh, gHh=gHh, cD=cD, cT=cT, cH=cH,
    )


def _evaluateBarState(
    s: np.ndarray, fac: _BarAcousticFactors, yW: np.ndarray, vCarryW: np.ndarray
) -> tuple[float, float, float, float, np.ndarray, np.ndarray]:
    """Evaluate weighted residual + exact 3-var NNLS `(alpha, beta, gamma)` for state `s`."""
    if len(s) == 0:
        xDryW, xThW = np.zeros_like(yW), np.zeros_like(yW)
    else:
        xDryW = fac.uDry @ (s[:, None] * fac.eDry)
        xThW = fac.uTail @ (s[:, None] * fac.eTail) + fac.uHall @ (s[:, None] * fac.eHall)
    alpha, beta, gamma, res = _solveSmallNnls(yW, xDryW, xThW, vCarryW)
    return alpha, beta, gamma, res, xDryW, xThW


def _fitBarEqTiltDb(vObsBar: np.ndarray, vHatUnweighted: np.ndarray, weights: np.ndarray, maxTiltDb: float) -> float:
    """Estimate exact 1-DOF linear dB spectral tilt (`y_f = tiltDb * u_f + c`) over shared active bins."""
    F = vObsBar.shape[0]
    if F < 24 or maxTiltDb <= 0.0:
        return 0.0
    wCol = weights[:, None]
    obsE = np.sum((wCol * vObsBar) ** 2, axis=1)
    hatE = np.sum((wCol * vHatUnweighted) ** 2, axis=1)
    maxObs, maxHat = float(np.max(obsE)), float(np.max(hatE))
    if maxObs < 1e-7 or maxHat < 1e-7:
        return 0.0
    active = (obsE > max(1e-7, 1e-2 * maxObs)) & (hatE > max(1e-7, 1e-2 * maxHat))
    if int(np.sum(active)) < 6:
        return 0.0
    uAct = np.linspace(-0.5, 0.5, F, dtype=np.float64)[active]
    if float(np.max(uAct) - np.min(uAct)) < 0.15:
        return 0.0
    yAct = 10.0 * np.log10(np.clip(obsE[active] / (hatE[active] + 1e-12), 1e-4, 1e4))
    medY = float(np.median(yAct))
    yAct = np.clip(yAct, medY - 12.0, medY + 12.0)
    uC = uAct - float(np.mean(uAct))
    denom = float(np.sum(uC * uC))
    tiltDb = float(np.sum(uC * (yAct - float(np.mean(yAct)))) / denom) if denom > 1e-9 else 0.0
    return float(np.clip(tiltDb, -maxTiltDb, maxTiltDb))


def _sliceBarFactors(fac: _BarAcousticFactors, keep: list[int]) -> _BarAcousticFactors:
    """Zero-rebuild O(N^2) factor slice for instant ghost-pruning trials (~0.05 ms)."""
    idx = np.asarray(keep, dtype=np.intp)
    ix = np.ix_(idx, idx)
    return _BarAcousticFactors(
        uDry=fac.uDry[:, idx], uTail=fac.uTail[:, idx], uHall=fac.uHall[:, idx],
        uDryRaw=fac.uDryRaw[:, idx], uTailRaw=fac.uTailRaw[:, idx], uHallRaw=fac.uHallRaw[:, idx],
        eDry=fac.eDry[idx, :], eTail=fac.eTail[idx, :], eHall=fac.eHall[idx, :],
        sNominal=fac.sNominal[idx], noteF0=fac.noteF0[idx], noteF1=fac.noteF1[idx],
        gDd=fac.gDd[ix], gDt=fac.gDt[ix], gDh=fac.gDh[ix], gTt=fac.gTt[ix], gTh=fac.gTh[ix], gHh=fac.gHh[ix],
        cD=fac.cD[idx], cT=fac.cT[idx], cH=fac.cH[idx],
    )


def _materializeSpecOutputs(
    fac: _BarAcousticFactors, sK: np.ndarray, alpha: float, beta: float, gamma: float,
    gainCurve: np.ndarray, vCarryRaw: np.ndarray, gammaF: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    F, tBar = vCarryRaw.shape
    if len(sK) == 0:
        vHatUnw = gamma * vCarryRaw
        carryOut = np.maximum(0.0, gamma * vCarryRaw[:, -1]) if tBar > 0 else np.zeros(F, dtype=np.float64)
        return vHatUnw, np.zeros((F, tBar), dtype=np.float64), carryOut
    vDryRaw = fac.uDryRaw @ (sK[:, None] * fac.eDry)
    vTailRaw = fac.uTailRaw @ (sK[:, None] * fac.eTail)
    vHallRaw = fac.uHallRaw @ (sK[:, None] * fac.eHall)
    vHatUnw = gainCurve[:, None] * (alpha * vDryRaw + beta * (vTailRaw + vHallRaw)) + gamma * vCarryRaw
    carryOut = (
        np.maximum(
            0.0,
            gamma * vCarryRaw[:, -1]
            + gainCurve * (beta * (vTailRaw[:, -1] + vHallRaw[:, -1]) + alpha * (gammaF * vDryRaw[:, -1]) * 0.35),
        )
        if tBar > 0 else np.zeros(F, dtype=np.float64)
    )
    return vHatUnw, vDryRaw + vTailRaw, carryOut


def _synthesizeFrozenRawSpec(
    barNotes: list[NoteEvent], barStartSec: float, tBar: int, multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig, gammaF: np.ndarray, hfCurve: np.ndarray,
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] | None,
    hallProfile: HallAcousticProfile | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build raw `(vDryRaw, vTailRaw, vHallRaw)` at nominal `s == 1.0` without computing Gram blocks."""
    F, fsec = len(gammaF), cqtCfg.frameDurationSec
    vDryRaw, vTailRaw, vHallRaw = np.zeros((F, tBar)), np.zeros((F, tBar)), np.zeros((F, tBar))
    if not barNotes or tBar <= 0:
        return vDryRaw, vTailRaw, vHallRaw
    for n in barNotes:
        uS, uT, tailDecaySec = _resolveNoteTemplateForSpec(n, multiBasis, cqtCfg, hfCurve, tplCache, hallProfile)
        _, _, eDry, eTail, eHall = _computeNoteEnvelopes(n, barStartSec, tBar, fsec, tailDecaySec, gammaF, cqtCfg)
        vDryRaw += np.outer(uS, eDry)
        vTailRaw += np.outer(uT, eTail)
        vHallRaw += np.outer(uS * hfCurve, eHall)
    return vDryRaw, vTailRaw, vHallRaw


def _resolveFrozenWhitenedWeights(
    weights: np.ndarray,
    diag0: np.ndarray | None,
    nBins: int,
) -> np.ndarray:
    if diag0 is None:
        return weights
    diag0Arr = np.asarray(diag0, dtype=np.float64)
    if diag0Arr.ndim != 1 or len(diag0Arr) != nBins:
        raise ValueError(f"FrozenBarNuisanceState.diag0 shape {diag0Arr.shape} must match F={nBins}")
    if not np.all(np.isfinite(diag0Arr)) or np.any(diag0Arr <= 0.0):
        raise ValueError("FrozenBarNuisanceState.diag0 must be finite and strictly positive")
    return weights / np.maximum(diag0Arr, 1e-3)


def evaluateFrozenNuisanceResidual(
    barNotes: list[NoteEvent], barStartSec: float, vObsBar: np.ndarray, weights: np.ndarray,
    multiBasis: MultiDynamicBasis, cqtCfg: CQTConfig, hallProfile: HallAcousticProfile,
    frozenState: FrozenBarNuisanceState, carryVecOverride: np.ndarray | None = None,
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate un-gameable `r_CQT_frozen` using Pass-1 frozen nuisances and `1/diag0` whitening."""
    F, tBar = vObsBar.shape
    gainCurve = np.asarray(frozenState.gainCurve, dtype=np.float64)
    carryIn = np.asarray(carryVecOverride if carryVecOverride is not None else frozenState.carryIn, dtype=np.float64)
    if len(weights) != F or len(gainCurve) != F or len(carryIn) != F:
        raise ValueError(f"Dimension mismatch in evaluateFrozenNuisanceResidual: F={F}, weights={len(weights)}, gain={len(gainCurve)}, carry={len(carryIn)}")
    if not (np.all(np.isfinite(vObsBar)) and np.all(np.isfinite(weights))):
        raise ValueError("vObsBar and weights must contain only finite values in evaluateFrozenNuisanceResidual")
    gammaF, hfCurve = _hallDecayFromProfile(F, cqtCfg.frameDurationSec, hallProfile)
    vCarryRaw = _buildCarryoverMatrix(carryIn, gammaF, tBar)
    vDryRaw, vTailRaw, vHallRaw = _synthesizeFrozenRawSpec(
        barNotes, barStartSec, tBar, multiBasis, cqtCfg, gammaF, hfCurve, tplCache, hallProfile
    )
    alpha, beta, gamma = float(frozenState.alphaDry), float(frozenState.betaHall), float(frozenState.betaCarry)
    vHatFrozen = gainCurve[:, None] * (alpha * vDryRaw + beta * (vTailRaw + vHallRaw)) + gamma * vCarryRaw
    carryOut = (
        np.maximum(
            0.0,
            gamma * vCarryRaw[:, -1]
            + gainCurve * (beta * (vTailRaw[:, -1] + vHallRaw[:, -1]) + alpha * (gammaF * vDryRaw[:, -1]) * 0.35),
        )
        if tBar > 0 else np.zeros(F, dtype=np.float64)
    )
    wEff = _resolveFrozenWhitenedWeights(weights, frozenState.diag0, F)
    diffNorm = float(np.linalg.norm(wEff[:, None] * (vObsBar - vHatFrozen)))
    obsNorm = float(np.linalg.norm(wEff[:, None] * vObsBar))
    if obsNorm < 1e-8:
        return (0.0 if diffNorm < 1e-8 else diffNorm), vHatFrozen, carryOut
    return float(diffNorm / (obsNorm + 1e-9)), vHatFrozen, carryOut
