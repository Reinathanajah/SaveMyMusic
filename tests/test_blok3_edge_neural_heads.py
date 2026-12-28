from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file as saveNumpySafetensors

from engine.conductor.GridViterbiDP import selectOptimalBeatGridsDp
from engine.conductor.NeuralGridPrior import (
    DEFAULT_GRID_PRIOR_MODEL_PATH,
    GRID_PRIOR_DILATIONS,
    GRID_PRIOR_FEATURE_DIM,
    extractBeatGridFeatures,
    loadNeuralGridPrior,
    predictBeatGridPotentials,
)
from engine.Schema import NoteEvent
from engine.spectral.HandAnatomyCosts import _dominantStreamCost, _isCompactSingleHandDyad, _streamContinuityCost
from engine.spectral.NeuralHandPrior import (
    DEFAULT_HAND_PRIOR_MODEL_PATH,
    HAND_PRIOR_FEATURE_DIM,
    extractNoteHandFeatures,
    loadNeuralHandPrior,
    predictRightHandProbs,
)
from engine.spectral.PianoHandSplitter import _streamFlags
from engine.structure.KeyDetector import detectKeyFromNotes, detectLocalBarKeysViterbi
from engine.structure.NeuralKeyPrior import (
    DEFAULT_KEY_PRIOR_MODEL_PATH,
    KEY_PRIOR_DILATIONS,
    KEY_PRIOR_FEATURE_DIM,
    KEY_PRIOR_NUM_STATES,
    extractBarKeyFeatures,
    loadNeuralKeyPrior,
    predictBarKeyPosteriors,
)


def test_blok3_hand_prior_v2_smooth_register_and_rc09_fixes() -> None:
    """[Blok 3 | Edge Head #1 + RC-09A/B] v2 features are C4-cliff-free, fast, & protect parallel 3rds + LH reentry."""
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

    if DEFAULT_HAND_PRIOR_MODEL_PATH.is_file():
        w = loadNeuralHandPrior(DEFAULT_HAND_PRIOR_MODEL_PATH)
        assert w is not None and w.featureVersion >= 2
        pred = predictRightHandProbs(pHi, on, off, weights=w)
        assert pred is not None and pred[0].shape == (8,)
        assert bool(np.all(np.isfinite(pred[0]))) and float(pred[0].min()) >= 0.0 and float(pred[0].max()) <= 1.0


def _writeSyntheticKeyTcn(path: Path) -> None:
    hid = 8
    tensors = {
        "stem.weight": np.zeros((hid, KEY_PRIOR_FEATURE_DIM), dtype=np.float32),
        "stem.bias": np.zeros(hid, dtype=np.float32),
        "blocks.0.dw.weight": np.zeros((hid, 1, 3), dtype=np.float32),
        "blocks.0.dw.bias": np.zeros(hid, dtype=np.float32),
        "blocks.0.pw.weight": np.zeros((hid, hid, 1), dtype=np.float32),
        "blocks.0.pw.bias": np.zeros(hid, dtype=np.float32),
        "key_head.weight": np.zeros((KEY_PRIOR_NUM_STATES, hid), dtype=np.float32),
        "key_head.bias": np.zeros(KEY_PRIOR_NUM_STATES, dtype=np.float32),
        "mod_head.weight": np.zeros((1, hid), dtype=np.float32),
        "mod_head.bias": np.zeros(1, dtype=np.float32),
    }
    saveNumpySafetensors(
        tensors, str(path),
        metadata={"dilations": "1", "key_temperature": "1.0", "mod_temperature": "1.0", "default_local_lambda": "0.35", "default_global_lambda": "0.28"},
    )


def _writeSyntheticGridTcn(path: Path) -> None:
    hid = 8
    tensors = {
        "stem.weight": np.zeros((hid, GRID_PRIOR_FEATURE_DIM), dtype=np.float32),
        "stem.bias": np.zeros(hid, dtype=np.float32),
        "blocks.0.dw.weight": np.zeros((hid, 1, 3), dtype=np.float32),
        "blocks.0.dw.bias": np.zeros(hid, dtype=np.float32),
        "blocks.0.pw.weight": np.zeros((hid, hid, 1), dtype=np.float32),
        "blocks.0.pw.bias": np.zeros(hid, dtype=np.float32),
        "head.weight": np.zeros((4, hid), dtype=np.float32),
        "head.bias": np.zeros(4, dtype=np.float32),
    }
    saveNumpySafetensors(tensors, str(path), metadata={"dilations": "1", "temperature": "1.0", "default_lambda": "0.024"})


def test_blok3_key_modulation_tcn_invariants_fail_loud_and_wiring(tmp_path: Path) -> None:
    """[Blok 3 | Edge Head #2] Key/Mod TCN feature shapes, fail-loud corruption, speed, and KeyDetector wiring."""
    cMat = np.zeros((16, 12), dtype=np.float64)
    bMat = np.zeros((16, 12), dtype=np.float64)
    for m in range(8):
        for pc in (9, 0, 4, 7):
            cMat[m, pc] = 1.0
        bMat[m, 9] = 2.0
    for m in range(8, 16):
        for pc in (9, 1, 4, 6):
            cMat[m, pc] = 1.0
        bMat[m, 9] = 2.0
    feats = extractBarKeyFeatures(cMat, bMat)
    assert feats.shape == (16, KEY_PRIOR_FEATURE_DIM) and feats.dtype == np.float32
    assert bool(np.all(np.isfinite(feats)))
    assert float(feats[8, 26]) > 0.1

    with pytest.raises(ValueError):
        extractBarKeyFeatures(np.zeros((4, 10)), np.zeros((4, 10)))
    assert loadNeuralKeyPrior(tmp_path / "missing.safetensors") is None

    synKeyPath = tmp_path / "syn_key.safetensors"
    _writeSyntheticKeyTcn(synKeyPath)
    synPred = predictBarKeyPosteriors(cMat, bMat, modelPath=synKeyPath)
    assert synPred is not None and synPred[0].shape == (16, KEY_PRIOR_NUM_STATES) and synPred[1].shape == (16,)
    assert np.allclose(np.sum(synPred[0], axis=1), 1.0, atol=1e-4)

    corrupt = tmp_path / "corrupt_key.safetensors"
    saveNumpySafetensors(
        {"stem.weight": np.full((8, KEY_PRIOR_FEATURE_DIM), np.nan, dtype=np.float32), "stem.bias": np.zeros(8, dtype=np.float32)},
        str(corrupt),
        metadata={"key_temperature": "1.0", "mod_temperature": "1.0"},
    )
    with pytest.raises(ValueError):
        loadNeuralKeyPrior(corrupt)

    assert DEFAULT_KEY_PRIOR_MODEL_PATH.is_file(), f"Trained KeyMod TCN missing at {DEFAULT_KEY_PRIOR_MODEL_PATH}"
    w = loadNeuralKeyPrior(DEFAULT_KEY_PRIOR_MODEL_PATH)
    assert w is not None and len(w.blocks) == len(KEY_PRIOR_DILATIONS)
    t0 = time.perf_counter()
    pred = predictBarKeyPosteriors(cMat, bMat, weights=w)
    dtMs = (time.perf_counter() - t0) * 1000.0
    assert pred is not None and dtMs < 20.0
    kProbs, mProbs, _, _ = pred
    assert kProbs.shape == (16, KEY_PRIOR_NUM_STATES) and mProbs.shape == (16,)
    assert np.allclose(np.sum(kProbs, axis=1), 1.0, atol=1e-4)

    amNotes = [
        NoteEvent(instrumentId="piano_lh" if p < 55 else "piano_rh", midiPitch=p, onsetSec=b * 0.5, offsetSec=b * 0.5 + 0.45, velocity=80)
        for b in range(24)
        for p in (45, 52, 60, 64, 69)
    ]
    tonic, mode, fifths, _ = detectKeyFromNotes(amNotes)
    assert (tonic, mode, fifths) == ("A", "minor", 0)
    localKeys = detectLocalBarKeysViterbi(amNotes, [b * 0.5 for b in range(25)], tempoBpm=120.0, beatsPerMeasure=4.0, globalFifths=0, globalMode="minor")
    assert len(localKeys) >= 6 and all(v == (0, "minor") for v in localKeys.values())


def test_blok3_grid_subdiv_tcn_invariants_fail_loud_and_wiring(tmp_path: Path) -> None:
    """[Blok 3 | Edge Head #3] GridSubdiv TCN feature shapes, fail-loud corruption, bounded potentials, & DP wiring."""
    att = [[0.0, 0.25, 0.50, 0.75] for _ in range(16)]
    durs = [0.5] * 16
    feats = extractBeatGridFeatures(att, durs, 0.5)
    assert feats.shape == (16, GRID_PRIOR_FEATURE_DIM) and feats.dtype == np.float32
    assert bool(np.all(np.isfinite(feats)))
    assert float(feats[0, 0]) == pytest.approx(0.0, abs=1e-5)
    assert loadNeuralGridPrior(tmp_path / "missing.safetensors") is None

    synGridPath = tmp_path / "syn_grid.safetensors"
    _writeSyntheticGridTcn(synGridPath)
    synPots = predictBeatGridPotentials(att, durs, 0.5, modelPath=synGridPath)
    assert synPots is not None and synPots.shape == (16, 4) and bool(np.all(np.isfinite(synPots)))

    corrupt = tmp_path / "corrupt_grid.safetensors"
    saveNumpySafetensors(
        {"stem.weight": np.full((8, GRID_PRIOR_FEATURE_DIM), np.nan, dtype=np.float32), "stem.bias": np.zeros(8, dtype=np.float32)},
        str(corrupt),
        metadata={"temperature": "1.0", "default_lambda": "0.024"},
    )
    with pytest.raises(ValueError):
        loadNeuralGridPrior(corrupt)

    assert DEFAULT_GRID_PRIOR_MODEL_PATH.is_file(), f"Trained GridSubdiv TCN missing at {DEFAULT_GRID_PRIOR_MODEL_PATH}"
    w = loadNeuralGridPrior(DEFAULT_GRID_PRIOR_MODEL_PATH)
    assert w is not None and len(w.blocks) == len(GRID_PRIOR_DILATIONS)
    pots = predictBeatGridPotentials(att, durs, 0.5, weights=w)
    assert pots is not None and pots.shape == (16, 4)
    assert float(pots.min()) >= -0.0361 and float(pots.max()) <= 0.0521

    notes16 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64 + (k % 4), onsetSec=(b + k * 0.25) * 0.265, offsetSec=(b + k * 0.25) * 0.265 + 0.055, velocity=82)
        for b in range(16)
        for k in range(4)
    ]
    grids = selectOptimalBeatGridsDp(notes16, tempoBpm=226.0, totalBeats=16, beatTimesSec=[b * 0.265 for b in range(17)])
    assert grids == ["1/16"] * 16, f"Prestissimo 226 BPM straight 16ths corrupted: {grids}"
