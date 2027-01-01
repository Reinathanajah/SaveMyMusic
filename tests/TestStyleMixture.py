"""Unit tests for soft-simplex StyleMixture, anti-collapse, dual OOD detection, and linear Bayes-factor fusion."""
from __future__ import annotations

import numpy as np

from engine.Schema import NoteEvent
from engine.style.StyleMixture import (
    applyStyleFusionLlr,
    computePcaResidualScore,
    computeWindowMixtureWeights,
    extractGenreOodFeatures,
    linearBayesFactorDelta,
)


def test_anticollapse_264_bars_preserves_composite_mixture() -> None:
    dim = 8
    mu0 = np.zeros(dim, dtype=np.float64)
    mu1 = np.zeros(dim, dtype=np.float64)
    mu1[0] = 1.0
    means = np.stack([mu0, mu1], axis=0)
    precs = np.repeat(np.eye(dim, dtype=np.float64)[None, :, :], 2, axis=0)
    # 264 windows placed slightly closer to proto 0 (0.45 vs 0.55) to verify W_eff cap prevents 1-hot collapse
    z = np.zeros((264, dim), dtype=np.float64)
    z[:, 0] = 0.45

    res = computeWindowMixtureWeights(
        zWindows=z,
        protoMeans=means,
        protoPrecs=precs,
        protoPriors=np.array([0.5, 0.5]),
        oodPrior=0.15,
        tauStyle=1.0,
        etaOod=12.0,
        betaLocal=0.35,
        maxGlobalWeightEff=4.0,
    )
    assert np.isclose(float(np.sum(res.globalWeights)) + res.globalOodWeight, 1.0, atol=1e-9)
    assert res.globalWeights[0] > res.globalWeights[1]
    assert res.globalWeights[0] < 0.80, f"Global weight collapsed on 264 bars: {res.globalWeights}"
    assert res.globalWeights[1] > 0.20, f"Secondary prototype starved on 264 bars: {res.globalWeights}"


def test_ood_far_embedding_and_pop_risk_drive_neutral_weight_high() -> None:
    dim = 8
    means = np.zeros((2, dim), dtype=np.float64)
    means[1, 0] = 1.0
    precs = np.repeat(np.eye(dim, dtype=np.float64)[None, :, :], 2, axis=0)
    pcaMean = np.zeros(dim, dtype=np.float64)
    pcaBasis = np.eye(2, dim, dtype=np.float64)
    zFar = np.full((10, dim), 4.5, dtype=np.float64)
    pcaRes = computePcaResidualScore(zFar, pcaMean, pcaBasis, residualVar=0.5)

    res = computeWindowMixtureWeights(
        zWindows=zFar,
        protoMeans=means,
        protoPrecs=precs,
        protoPriors=np.array([0.5, 0.5]),
        oodPrior=0.15,
        tauStyle=1.0,
        etaOod=12.0,
        pcaResiduals=pcaRes,
        pcaThreshold=4.0,
        genreOodRisk=0.85,
    )
    assert res.globalOodWeight >= 0.95
    assert float(np.min(res.effectiveWindowOodWeights)) >= 0.95


def test_ood_weight_one_yields_exact_zero_delta_and_linear_mixture_avoids_poe_veto() -> None:
    neutral = np.log(np.array([0.5, 0.5], dtype=np.float64))
    proto = np.array(
        [
            [np.log(0.9999), np.log(0.0001)],  # near-zero prob on class 1
            [np.log(0.50), np.log(0.50)],      # supports class 1
        ],
        dtype=np.float64,
    )
    zeroDelta = linearBayesFactorDelta(np.array([0.0, 0.0]), 1.0, proto, neutral)
    assert np.allclose(zeroDelta, 0.0, atol=1e-12)
    assert applyStyleFusionLlr(1.25, 2.5, oodWeight=1.0, lambdaTask=1.0) == 1.25
    assert applyStyleFusionLlr(1.25, 0.5, oodWeight=0.0, lambdaTask=1.0, useJeffreysDeadzone=True) == 1.25

    # Composite 50/50 mixture must not suffer catastrophic -9.2 PoE chromatic veto on class 1
    mixDelta = linearBayesFactorDelta(np.array([0.5, 0.5]), 0.0, proto, neutral, clipBound=3.0)
    assert mixDelta[1] > -1.0, f"Linear mixture suffered PoE veto: {mixDelta[1]}"


def test_genre_ood_features_separate_pop_4bar_loop_from_rubato_classical() -> None:
    # Metronomic 8-bar pop loop with backbeat accents (beats 2 & 4) and sus4/add9 voicings
    popNotes: list[NoteEvent] = []
    beats = [0.5 * k for k in range(33)]
    popChords = ([48, 55, 62, 64], [53, 58, 60, 65], [55, 60, 62, 67], [48, 55, 62, 64])  # add9/sus4
    for bar in range(8):
        chord = popChords[bar % 4]
        for beatInBar in range(4):
            t0 = (bar * 4 + beatInBar) * 0.5
            vel = 115 if beatInBar in (1, 3) else 45
            for p in chord:
                popNotes.append(
                    NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.4, velocity=vel)
                )

    # Expressive rubato classical progression without backbeat dominance or identical 4-bar loops
    classicalNotes: list[NoteEvent] = []
    clBeats = [0.0]
    for k in range(32):
        clBeats.append(clBeats[-1] + (0.42 if k % 3 == 0 else (0.64 if k % 3 == 1 else 0.53)))
    clProg = (
        [45, 52, 57, 60], [47, 53, 59, 62], [48, 55, 60, 64], [43, 50, 55, 59],
        [41, 48, 53, 57], [40, 47, 52, 56], [45, 52, 57, 61], [50, 57, 62, 65],
    )
    for bar in range(8):
        chord = clProg[bar]
        for beatInBar in range(4):
            t0 = clBeats[bar * 4 + beatInBar]
            vel = 100 if beatInBar == 0 else 65
            for p in chord:
                classicalNotes.append(
                    NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.38, velocity=vel)
                )

    popFeat = extractGenreOodFeatures(popNotes, beatTimesSec=beats, timeSigNum=4, tempoBpm=120.0)
    clFeat = extractGenreOodFeatures(classicalNotes, beatTimesSec=clBeats, timeSigNum=4, tempoBpm=112.0)
    assert popFeat.backbeatRatio > 0.65
    assert popFeat.loopAutocorr4Bar > 0.95
    assert popFeat.oodRiskScore > clFeat.oodRiskScore + 0.35
