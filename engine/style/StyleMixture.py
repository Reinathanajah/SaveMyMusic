"""Composite soft-simplex style mixture, dual OOD detector, and linear Bayes-factor fusion."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from engine.Schema import NoteEvent

_JEFFREYS_DEADZONE_NATS: float = math.log(3.0)


@dataclass(frozen=True, slots=True)
class StyleMixtureResult:
    windowWeights: np.ndarray       # [W, K]
    windowOodWeights: np.ndarray    # [W]
    globalWeights: np.ndarray       # [K]
    globalOodWeight: float
    effectiveWindowWeights: np.ndarray     # [W, K]
    effectiveWindowOodWeights: np.ndarray  # [W]
    windowMahalanobisMin: np.ndarray       # [W]
    windowPcaResiduals: np.ndarray         # [W]


@dataclass(frozen=True, slots=True)
class GenreOodDescriptor:
    backbeatRatio: float
    loopAutocorr4Bar: float
    extendedPopChordRatio: float
    parallelFifthOctaveRatio: float
    ioiRubatoDispersion: float
    oodRiskScore: float


def computeMahalanobisSq(
    zWindows: np.ndarray,
    protoMeans: np.ndarray,
    protoPrecs: np.ndarray,
) -> np.ndarray:
    """Compute regularized Mahalanobis squared distances `[W, K]` between windows and composer-facet prototypes."""
    z = np.asarray(zWindows, dtype=np.float64)
    mu = np.asarray(protoMeans, dtype=np.float64)
    prec = np.asarray(protoPrecs, dtype=np.float64)
    if z.ndim != 2 or mu.ndim != 2 or prec.ndim != 3:
        raise ValueError(f"Expected z[W,D], mu[K,D], prec[K,D,D], got {z.shape}, {mu.shape}, {prec.shape}")
    wCnt, dim = z.shape
    kCnt = mu.shape[0]
    if mu.shape[1] != dim or prec.shape != (kCnt, dim, dim):
        raise ValueError("Prototype dimension mismatch in computeMahalanobisSq")
    d2 = np.empty((wCnt, kCnt), dtype=np.float64)
    for k in range(kCnt):
        diff = z - mu[k][None, :]
        d2[:, k] = np.maximum(0.0, np.einsum("wi,ij,wj->w", diff, prec[k], diff))
    return d2


def computePcaResidualScore(
    zWindows: np.ndarray,
    pcaMean: np.ndarray,
    pcaBasis: np.ndarray,
    residualVar: float,
) -> np.ndarray:
    """Compute normalized PCA reconstruction residual `||x - x_hat||^2 / sigma^2` per window `[W]`."""
    if not math.isfinite(float(residualVar)) or float(residualVar) <= 0.0:
        raise ValueError(f"residualVar must be finite and > 0, got {residualVar!r}")
    z = np.asarray(zWindows, dtype=np.float64)
    centered = z - np.asarray(pcaMean, dtype=np.float64)[None, :]
    basis = np.asarray(pcaBasis, dtype=np.float64)  # [R, D] orthonormal rows
    proj = (centered @ basis.T) @ basis
    resid = centered - proj
    return np.sum(resid * resid, axis=1) / float(residualVar)


def _extractChordSlices(notes: Sequence[NoteEvent], tolSec: float = 0.035) -> list[tuple[float, list[int]]]:
    ordered = sorted(notes, key=lambda n: (float(n.onsetSec), int(n.midiPitch)))
    if not ordered:
        return []
    slices: list[tuple[float, list[int]]] = []
    curT = float(ordered[0].onsetSec)
    curPs = [int(ordered[0].midiPitch)]
    for n in ordered[1:]:
        t = float(n.onsetSec)
        if t - curT <= tolSec:
            curPs.append(int(n.midiPitch))
        else:
            slices.append((curT, sorted(set(curPs))))
            curT = t
            curPs = [int(n.midiPitch)]
    slices.append((curT, sorted(set(curPs))))
    return slices


def extractGenreOodFeatures(
    notes: Sequence[NoteEvent],
    beatTimesSec: Sequence[float] | None = None,
    timeSigNum: int = 4,
    tempoBpm: float = 100.0,
) -> GenreOodDescriptor:
    """Extract explicit non-classical OOD discriminants (backbeat, 4-bar loop, jazz/pop voicings, parallelisms, rubato)."""
    if len(notes) < 8:
        return GenreOodDescriptor(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    slices = _extractChordSlices(notes)
    spb = 60.0 / max(20.0, float(tempoBpm))
    bts = np.asarray(list(beatTimesSec or ()), dtype=np.float64)
    bpb = max(2, int(timeSigNum))

    # 1. Backbeat syncopation ratio (beats 2 & 4 accent dominance in 4/4)
    beatEnergy = np.zeros(bpb, dtype=np.float64)
    for n in notes:
        t = float(n.onsetSec)
        if bts.size >= 2:
            bIdx = int(np.clip(np.searchsorted(bts, t, side="right") - 1, 0, bts.size - 1))
        else:
            bIdx = max(0, int(round(t / spb)))
        beatEnergy[bIdx % bpb] += float(n.velocity)
    if bpb == 4 and float(np.sum(beatEnergy)) > 0.0:
        backbeatRatio = float((beatEnergy[1] + beatEnergy[3]) / max(1e-6, float(np.sum(beatEnergy))))
    else:
        backbeatRatio = 0.0

    # 2. 4-bar chroma loop autocorrelation
    barChroma: dict[int, np.ndarray] = {}
    for n in notes:
        t = float(n.onsetSec)
        bPos = float(np.searchsorted(bts, t, side="right") - 1) if bts.size >= 2 else (t / spb)
        mIdx = max(0, int(bPos // bpb))
        vec = barChroma.setdefault(mIdx, np.zeros(12, dtype=np.float64))
        vec[int(n.midiPitch) % 12] += 1.0
    maxBar = max(barChroma.keys(), default=0)
    loopSims: list[float] = []
    if maxBar >= 7:
        for m in range(maxBar - 3):
            v1 = barChroma.get(m)
            v2 = barChroma.get(m + 4)
            if v1 is not None and v2 is not None:
                n1 = float(np.linalg.norm(v1))
                n2 = float(np.linalg.norm(v2))
                if n1 > 1e-6 and n2 > 1e-6:
                    loopSims.append(float(np.dot(v1, v2) / (n1 * n2)))
    loopAutocorr = float(np.mean(loopSims)) if loopSims else 0.0

    # 3. Extended pop/jazz chord ratio (add9 / sus4 / maj7 voicings) & 4. parallel 5th/octave ratio
    extChords = 0
    chordCnt = 0
    parallelHits = 0
    transCnt = 0
    prevSlice: list[int] | None = None
    for _, ps in slices:
        if len(ps) >= 3:
            chordCnt += 1
            root = ps[0] % 12
            pcs = {(p - root) % 12 for p in ps}
            isSus4 = (5 in pcs) and (7 in pcs) and (3 not in pcs) and (4 not in pcs)
            isAdd9 = (2 in pcs) and (7 in pcs) and ((4 in pcs) or (3 in pcs))
            isMaj7 = (4 in pcs) and (7 in pcs) and (11 in pcs)
            if isSus4 or isAdd9 or isMaj7:
                extChords += 1
        if prevSlice is not None and len(prevSlice) >= 2 and len(ps) >= 2:
            transCnt += 1
            dLo = ps[0] - prevSlice[0]
            dHi = ps[-1] - prevSlice[-1]
            intPrev = (prevSlice[-1] - prevSlice[0]) % 12
            intCur = (ps[-1] - ps[0]) % 12
            if dLo != 0 and dLo == dHi and intPrev == intCur and intCur in (0, 7):
                parallelHits += 1
        prevSlice = ps
    extRatio = float(extChords) / float(max(1, chordCnt))
    parallelRatio = float(parallelHits) / float(max(1, transCnt))

    # 5. IOI rubato dispersion (coefficient of variation of beat-scale IOIs)
    if bts.size >= 5:
        bDts = np.diff(bts)
        validDts = bDts[(bDts >= 0.15) & (bDts <= 2.5)]
        rubatoDisp = float(np.std(validDts) / max(1e-6, float(np.mean(validDts)))) if validDts.size >= 4 else 0.0
    else:
        sTs = np.asarray([s[0] for s in slices], dtype=np.float64)
        iois = np.diff(sTs)
        validIois = iois[(iois >= 0.05) & (iois <= 2.0)]
        rubatoDisp = float(np.std(validIois) / max(1e-6, float(np.mean(validIois)))) if validIois.size >= 4 else 0.0

    # Non-classical genre composite risk in [0, 1] (metronomic 4-bar loop + backbeat + pop voicings)
    metronomicFlag = max(0.0, 1.0 - rubatoDisp / 0.06)
    oodRisk = float(
        np.clip(
            0.35 * max(0.0, (backbeatRatio - 0.56) / 0.24)
            + 0.30 * max(0.0, (loopAutocorr - 0.86) / 0.14) * metronomicFlag
            + 0.25 * max(0.0, (extRatio - 0.30) / 0.40)
            + 0.10 * max(0.0, (parallelRatio - 0.35) / 0.40),
            0.0,
            1.0,
        )
    )
    return GenreOodDescriptor(
        backbeatRatio=round(backbeatRatio, 4),
        loopAutocorr4Bar=round(loopAutocorr, 4),
        extendedPopChordRatio=round(extRatio, 4),
        parallelFifthOctaveRatio=round(parallelRatio, 4),
        ioiRubatoDispersion=round(rubatoDisp, 4),
        oodRiskScore=round(oodRisk, 4),
    )


def computeWindowMixtureWeights(
    zWindows: np.ndarray,
    protoMeans: np.ndarray,
    protoPrecs: np.ndarray,
    protoPriors: np.ndarray,
    oodPrior: float = 0.15,
    tauStyle: float = 1.0,
    etaOod: float = 12.0,
    pcaResiduals: np.ndarray | None = None,
    pcaThreshold: float = 0.0,
    betaLocal: float = 0.35,
    maxGlobalWeightEff: float = 4.0,
    genreOodRisk: float = 0.0,
) -> StyleMixtureResult:
    """
    Compute composite soft-simplex weights with OOD neutral component and anti-collapse piece aggregation:
      - Uses mean log-likelihood capped at `W_eff <= maxGlobalWeightEff` (so 264-bar pieces never collapse to 1-hot).
      - Blends piece-global & window-local posteriors: `w_eff = (1 - beta) * w_bar + beta * w_w`.
    """
    if tauStyle <= 0.0 or not math.isfinite(tauStyle):
        raise ValueError(f"tauStyle must be finite and > 0, got {tauStyle!r}")
    if not (0.0 < oodPrior < 1.0):
        raise ValueError(f"oodPrior must lie in (0, 1), got {oodPrior!r}")
    d2 = computeMahalanobisSq(zWindows, protoMeans, protoPrecs)  # [W, K]
    wCnt, kCnt = d2.shape
    priors = np.asarray(protoPriors, dtype=np.float64)
    if priors.shape != (kCnt,) or np.any(priors <= 0.0):
        raise ValueError(f"protoPriors must have positive shape ({kCnt},), got {priors.shape}")
    priors = (priors / float(np.sum(priors))) * (1.0 - float(oodPrior))

    resid = np.zeros(wCnt, dtype=np.float64) if pcaResiduals is None else np.asarray(pcaResiduals, dtype=np.float64)
    if resid.shape != (wCnt,):
        raise ValueError(f"pcaResiduals shape {resid.shape} != ({wCnt},)")
    pcaExcess = np.maximum(0.0, resid - float(pcaThreshold))
    genreBoost = 10.0 * float(np.clip(genreOodRisk, 0.0, 1.0))

    # Per-window log unnormalized scores: columns 0..K-1 = prototypes, column K = OOD neutral
    logProto = np.log(priors)[None, :] - 0.5 * (d2 / float(tauStyle))
    logOod = np.full((wCnt, 1), math.log(float(oodPrior)) - float(etaOod), dtype=np.float64)
    logOod[:, 0] += 0.5 * pcaExcess + genreBoost
    logits = np.concatenate([logProto, logOod], axis=1)  # [W, K+1]
    logitsShift = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(logitsShift)
    probs /= np.sum(probs, axis=1, keepdims=True)
    winW = probs[:, :kCnt]
    winOod = probs[:, kCnt]

    # Global anti-collapse aggregation: mean log-likelihood scaled by W_eff = min(W, maxGlobalWeightEff)
    wEff = min(float(wCnt), max(1.0, float(maxGlobalWeightEff)))
    meanLogLikProto = -0.5 * np.mean(d2 / float(tauStyle), axis=0)
    meanLogLikOod = -float(etaOod) + 0.5 * float(np.mean(pcaExcess)) + genreBoost
    globLogits = np.empty(kCnt + 1, dtype=np.float64)
    globLogits[:kCnt] = np.log(priors) + wEff * meanLogLikProto
    globLogits[kCnt] = math.log(float(oodPrior)) + wEff * meanLogLikOod
    globLogits -= float(np.max(globLogits))
    globProbs = np.exp(globLogits)
    globProbs /= float(np.sum(globProbs))
    globW = globProbs[:kCnt]
    globOod = float(globProbs[kCnt])

    beta = float(np.clip(betaLocal, 0.0, 1.0))
    effW = (1.0 - beta) * globW[None, :] + beta * winW
    effOod = (1.0 - beta) * globOod + beta * winOod
    # Normalize numerical rounding to exact simplex
    rowSum = np.sum(effW, axis=1) + effOod
    effW = effW / rowSum[:, None]
    effOod = effOod / rowSum

    return StyleMixtureResult(
        windowWeights=winW,
        windowOodWeights=winOod,
        globalWeights=globW,
        globalOodWeight=globOod,
        effectiveWindowWeights=effW,
        effectiveWindowOodWeights=effOod,
        windowMahalanobisMin=np.min(d2, axis=1),
        windowPcaResiduals=resid,
    )


def linearBayesFactorDelta(
    weights: np.ndarray,
    oodWeight: float,
    protoLogProbs: np.ndarray,
    neutralLogProbs: np.ndarray,
    clipBound: float = 3.0,
) -> np.ndarray:
    """
    Linear mixture Bayes-factor log-ratio against neutral prior `P_0`:
      `Delta_style(y) = log(w_0 + sum_k w_k * exp(log P_k(y) - log P_0(y)))`
    Guaranteed exact `0.0` when `w_0 == 1.0` and immune to PoE chromatic vetoes.
    """
    w = np.asarray(weights, dtype=np.float64)
    pLog = np.asarray(protoLogProbs, dtype=np.float64)   # [K, C]
    nLog = np.asarray(neutralLogProbs, dtype=np.float64) # [C]
    w0 = float(np.clip(oodWeight, 0.0, 1.0))
    if w0 >= 1.0 - 1e-12 or w.size == 0:
        return np.zeros_like(nLog, dtype=np.float64)
    logRatio = np.clip(pLog - nLog[None, :], -20.0, 20.0)
    mixRatio = w0 + np.sum(w[:, None] * np.exp(logRatio), axis=0)
    delta = np.log(np.maximum(1e-12, mixRatio))
    bound = abs(float(clipBound))
    return np.clip(delta, -bound, bound)


def applyStyleFusionLlr(
    acousticLlr: float,
    styleDelta: float,
    oodWeight: float,
    lambdaTask: float,
    uncertaintyEff: float = 1.0,
    clipBound: float = 3.0,
    useJeffreysDeadzone: bool = False,
) -> float:
    """Regime-A `DomainFusionContract` fusion: bounded, OOD-attenuated, uncertainty-gated symbolic LLR update."""
    w0 = float(np.clip(oodWeight, 0.0, 1.0))
    lam = max(0.0, float(lambdaTask))
    uEff = float(np.clip(uncertaintyEff, 0.0, 1.0))
    clipped = float(np.clip(styleDelta, -abs(float(clipBound)), abs(float(clipBound))))
    if useJeffreysDeadzone and abs(clipped) < _JEFFREYS_DEADZONE_NATS:
        return float(acousticLlr)
    return float(acousticLlr) + lam * (1.0 - w0) * uEff * clipped
