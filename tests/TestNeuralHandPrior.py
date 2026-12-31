from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import pytest
from safetensors.numpy import save_file as saveNumpySafetensors

from engine.spectral.NeuralHandPrior import (
    DEFAULT_HAND_PRIOR_MODEL_PATH,
    HAND_PRIOR_DILATIONS,
    HAND_PRIOR_FEATURE_DIM,
    HAND_PRIOR_PROB_MAX,
    HAND_PRIOR_PROB_MIN,
    DilatedTcnHandWeights,
    TcnBlockWeights,
    clusterNeuralPriorCosts,
    extractNoteHandFeatures,
    loadNeuralHandPrior,
    predictRightHandProbs,
)
from engine.spectral.NeuralPiano import RawPianoNote
from engine.spectral.PianoHandSplitter import splitPianoHandsDp


def _makeConstantBiasWeights(headBiasVal: float, defaultLambda: float = 2.0) -> DilatedTcnHandWeights:
    hid = 8
    blocks = tuple(
        TcnBlockWeights(
            dilation=d,
            dwW0=np.zeros(hid, dtype=np.float32),
            dwW1=np.zeros(hid, dtype=np.float32),
            dwW2=np.zeros(hid, dtype=np.float32),
            dwBias=np.zeros(hid, dtype=np.float32),
            pwWeightT=np.zeros((hid, hid), dtype=np.float32),
            pwBias=np.zeros(hid, dtype=np.float32),
        )
        for d in (1, 2)
    )
    return DilatedTcnHandWeights(
        stemWeightT=np.zeros((HAND_PRIOR_FEATURE_DIM, hid), dtype=np.float32),
        stemBias=np.zeros(hid, dtype=np.float32),
        blocks=blocks,
        headWeightT=np.zeros((hid, 1), dtype=np.float32),
        headBias=np.array([headBiasVal], dtype=np.float32),
        temperature=1.0,
        defaultLambda=defaultLambda,
    )


def test_t3_01_feature_extraction_invariants_and_fail_loud() -> None:
    empty = extractNoteHandFeatures(np.zeros(0), np.zeros(0), np.zeros(0))
    assert empty.shape == (0, HAND_PRIOR_FEATURE_DIM)

    p = np.array([48, 60, 64, 67, 72], dtype=np.int32)
    on = np.array([0.0, 0.0, 0.25, 0.25, 0.50], dtype=np.float64)
    off = on + 0.20
    feats = extractNoteHandFeatures(p, on, off)
    assert feats.shape == (5, HAND_PRIOR_FEATURE_DIM)
    assert feats.dtype == np.float32
    assert bool(np.all(np.isfinite(feats)))
    assert feats[0, 1] == 1.0 and feats[0, 2] == 0.0
    assert feats[1, 1] == 0.0 and feats[1, 2] == 1.0
    assert feats[0, 9] == pytest.approx(0.0, abs=1e-5)
    assert feats[1, 9] == pytest.approx(1.0, abs=1e-5)

    with pytest.raises(ValueError):
        extractNoteHandFeatures(np.array([60.0, float("nan")]), np.array([0.0, 0.5]), np.array([0.4, 0.9]))
    with pytest.raises(ValueError):
        extractNoteHandFeatures(np.array([60, 64]), np.array([0.0]), np.array([0.4, 0.9]))


def test_t3_02_cluster_nll_exact_math_and_corruption_fail_loud(tmp_path: Path) -> None:
    probs = np.array([0.05, 0.40, 0.92], dtype=np.float64)
    lam = 2.2
    costs = clusterNeuralPriorCosts(probs, lam)
    assert costs.shape == (4,)
    tau = math.log(3.0)
    llrs = [math.log(p / (1.0 - p)) for p in probs]
    shrunk = [math.copysign(max(0.0, abs(v) - tau), v) for v in llrs]
    assert shrunk[1] == 0.0
    for k in range(4):
        expected = lam * (
            sum(max(0.0, shrunk[j]) for j in range(k))
            + sum(max(0.0, -shrunk[j]) for j in range(k, 3))
        )
        assert costs[k] == pytest.approx(expected, rel=1e-6)

    missing = tmp_path / "does_not_exist.safetensors"
    with pytest.raises(FileNotFoundError):
        loadNeuralHandPrior(missing)

    corrupt = tmp_path / "corrupt.safetensors"
    saveNumpySafetensors(
        {"stem.weight": np.full((8, HAND_PRIOR_FEATURE_DIM), np.nan, dtype=np.float32), "stem.bias": np.zeros(8, dtype=np.float32)},
        str(corrupt),
        metadata={"temperature": "1.0", "default_lambda": "1.8", "dilations": "1"},
    )
    with pytest.raises(ValueError):
        loadNeuralHandPrior(corrupt)

    badTemp = tmp_path / "bad_temp.safetensors"
    saveNumpySafetensors(
        {"stem.weight": np.zeros((8, HAND_PRIOR_FEATURE_DIM), dtype=np.float32), "stem.bias": np.zeros(8, dtype=np.float32)},
        str(badTemp),
        metadata={"temperature": "-1.0", "default_lambda": "1.8", "dilations": "1"},
    )
    with pytest.raises(ValueError):
        loadNeuralHandPrior(badTemp)


def test_t3_03_physics_vetoes_adversarial_neural_prior_and_rolled_chord_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import engine.spectral.PianoHandSplitter as phs

    advRhWeights = _makeConstantBiasWeights(headBiasVal=8.0, defaultLambda=2.5)
    monkeypatch.setattr(
        phs,
        "predictRightHandProbs",
        lambda p, on, off, clusterWindowSec=0.035: predictRightHandProbs(
            p, on, off, weights=advRhWeights, clusterWindowSec=clusterWindowSec,
        ),
    )

    unplayableChord = [
        RawPianoNote(midiPitch=36, onsetSec=0.0, offsetSec=0.5, velocity=84),
        RawPianoNote(midiPitch=79, onsetSec=0.0, offsetSec=0.5, velocity=84),
    ]
    events = splitPianoHandsDp(unplayableChord)
    byPitch = {e.midiPitch: e.instrumentId for e in events}
    assert byPitch[36] == "piano_lh" and byPitch[79] == "piano_rh"

    rolledNotes = [
        RawPianoNote(midiPitch=72, onsetSec=0.000, offsetSec=0.40, velocity=80),
        RawPianoNote(midiPitch=58, onsetSec=0.015, offsetSec=0.40, velocity=80),
    ]
    monkeypatch.setattr(
        phs,
        "predictRightHandProbs",
        lambda p, on, off, clusterWindowSec=0.035: (np.array([0.97, 0.03], dtype=np.float64), 3.0),
    )
    evRolled = splitPianoHandsDp(rolledNotes)
    byRolled = {e.midiPitch: e.instrumentId for e in evRolled}
    assert byRolled[72] == "piano_rh" and byRolled[58] == "piano_lh"

    evDisabled = splitPianoHandsDp(rolledNotes, neuralPriorWeight=0.0)
    assert len(evDisabled) == 2


@pytest.mark.live_weights
def test_t3_04_trained_model_latency_calibration_and_reassign_parity() -> None:
    assert DEFAULT_HAND_PRIOR_MODEL_PATH.is_file(), f"Missing trained T3 weights at {DEFAULT_HAND_PRIOR_MODEL_PATH}"
    w = loadNeuralHandPrior(DEFAULT_HAND_PRIOR_MODEL_PATH)
    assert w is not None
    assert len(w.blocks) == len(HAND_PRIOR_DILATIONS)
    assert 0.25 <= w.temperature <= 4.0 and w.defaultLambda > 0.0

    pBench = np.tile(np.array([43, 55, 64, 67, 72, 76, 79, 84, 48, 60], dtype=np.int32), 353)
    onBench = np.cumsum(np.full(len(pBench), 0.045, dtype=np.float64))
    offBench = onBench + 0.08
    pred = predictRightHandProbs(pBench, onBench, offBench, weights=w)
    assert pred is not None
    probs, _ = pred
    assert probs.shape == (3530,)
    assert float(probs.min()) >= HAND_PRIOR_PROB_MIN and float(probs.max()) <= HAND_PRIOR_PROB_MAX

    t0 = time.perf_counter()
    for _ in range(5):
        predictRightHandProbs(pBench, onBench, offBench, weights=w)
    avgMs = (time.perf_counter() - t0) * 1000.0 / 5.0
    assert avgMs <= 20.0, f"Pure-NumPy TCN inference too slow for 3,530 notes: {avgMs:.2f}ms"


def test_hand_prior_v2_smooth_register_and_stream_continuity_costs() -> None:
    """v2 features are C4-cliff-free, fast, and protect parallel 3rds and LH reentry."""
    from engine.spectral.PianoHandSplitter import (
        _dominantStreamCost,
        _isCompactSingleHandDyad,
        _streamContinuityCost,
        _streamFlags,
    )

    pHi = np.array([72, 76, 79, 84, 74, 77, 81, 86], dtype=np.int32)
    on = np.array([0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75], dtype=np.float64)
    off = on + 0.20
    f2 = extractNoteHandFeatures(pHi, on, off, featureVersion=2)
    assert f2.shape == (8, HAND_PRIOR_FEATURE_DIM) and bool(np.all(np.isfinite(f2)))
    assert float(f2[0, 1]) < 0.0 < float(f2[3, 1])
    assert float(f2[0, 2]) < 0.5 < float(f2[3, 2])

    assert _isCompactSingleHandDyad([76, 79], prevLh=55.0, prevRh=77.0, isFastParallelOctave=False) is True
    assert _streamContinuityCost([], [76, 79], 55.0, 77.0, (True, True, False, False)) == 0.0
    assert _streamContinuityCost([52], [58], 51.0, 59.0, (True, True, False, False)) < 0.0
    assert _streamContinuityCost([], [52, 58], 51.0, 59.0, (True, True, False, False)) > 0.0

    _, _, lhDomBoth, rhDomBoth = _streamFlags(rLh=4, rRh=4, dtLh=0.22, dtRh=0.22, ioiLh=0.22, ioiRh=0.22)
    assert rhDomBoth is False and lhDomBoth is False
    assert _isCompactSingleHandDyad([48, 52, 55], prevLh=48.0, prevRh=68.0, isFastParallelOctave=False) is True
    assert _isCompactSingleHandDyad([52, 58], prevLh=51.0, prevRh=59.0, isFastParallelOctave=False) is False
    assert _dominantStreamCost([], [57], prev=72.0, m=1, edge=-1) == 0.0
    assert _dominantStreamCost([], [60], prev=72.0, m=1, edge=-1) > 0.0

    assert DEFAULT_HAND_PRIOR_MODEL_PATH.is_file(), f"Missing trained HandPrior weights at {DEFAULT_HAND_PRIOR_MODEL_PATH}"
    w = loadNeuralHandPrior(DEFAULT_HAND_PRIOR_MODEL_PATH)
    assert w is not None and w.featureVersion >= 2
    pred = predictRightHandProbs(pHi, on, off, weights=w)
    assert pred is not None and pred[0].shape == (8,)
    assert bool(np.all(np.isfinite(pred[0]))) and float(pred[0].min()) >= 0.0 and float(pred[0].max()) <= 1.0
