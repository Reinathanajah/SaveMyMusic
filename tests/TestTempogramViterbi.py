"""Unit tests for lean `TempogramViterbi` (bilateral smoothing, bass prior, unique lags, Viterbi, guards)."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from engine.Schema import NoteEvent
from engine.structure.OnsetEnvelopes import _buildHybridEnvelopes, _clusterNoteOnsets
from engine.structure.TempogramViterbi import (
    _buildTempoGrid,
    _computeUnbiasedTempogram,
    _estimateBassPrior,
    _estimateRegimeTempoCurve,
    _estimateSparseRegimeCurve,
    _viterbiTempoPath,
    bilateralSmoothTempo1d,
)

SR = 44100


def _makePulseEnvelope(beatTimes: list[float], durSec: float, fps: int = 100) -> np.ndarray:
    nFrames = int(round(durSec * fps)) + 1
    env = np.zeros(nFrames, dtype=np.float64)
    for t in beatTimes:
        idx = int(round(t * fps))
        if 0 <= idx < nFrames:
            env[idx] = 1.0
    return env


def test_presto_largo_and_sparse_regime_escape_octave_prison() -> None:
    fps = 100
    durP = 20.0
    beatP = 60.0 / 168.0
    notesP: list[NoteEvent] = []
    t = 0.0
    k = 0
    while t < durP - 0.1:
        notesP.append(NoteEvent(instrumentId="piano_rh", midiPitch=72 + (k % 5), onsetSec=round(t, 4), offsetSec=round(t + 0.12, 4), velocity=82))
        if k % 2 == 0:
            notesP.append(NoteEvent(instrumentId="piano_lh", midiPitch=40 + (2 if (k // 2) % 2 else 0), onsetSec=round(t, 4), offsetSec=round(t + 0.25, 4), velocity=92))
        t += beatP * 0.5
        k += 1
    envMainP, envBassP, _, _, clP = _buildHybridEnvelopes(np.zeros(int(durP * SR), dtype=np.float32), SR, notes=notesP, fps=fps)
    curveP = _estimateRegimeTempoCurve(envMainP, envBassP, 0.0, durP, len(clP) / durP, clP, fps=fps, bpmMin=36.0, bpmMax=220.0)
    assert 155.0 <= float(np.median(curveP)) <= 180.0

    durS = 16.0
    beatS = 60.0 / 112.0
    notesS = [
        NoteEvent(instrumentId="piano_lh" if p < 55 else "piano_rh", midiPitch=p, onsetSec=round(i * beatS, 4), offsetSec=round(i * beatS + 0.45, 4), velocity=82)
        for i in range(int(durS / beatS))
        for p in (48, 52, 55, 60)
    ]
    clS = _clusterNoteOnsets(notesS)
    nSeg = int(round(durS * fps))
    cSparse = _estimateSparseRegimeCurve(clS, 0.0, durS, len(clS) / durS, 0, nSeg, fps, bpmMin=36.0)
    assert 104.0 <= float(np.median(cSparse)) <= 120.0
    assert _estimateBassPrior(clS, 0.0, durS)[0] > 0.0


def test_unique_lags_bilateral_smoother_and_edge_guards() -> None:
    bpms, lags = _buildTempoGrid(36.0, 220.0, fps=100, nBins=92)
    assert len(lags) == len(np.unique(lags)) and np.all(np.diff(bpms) > 0)

    stepCurve = np.array([128.0] * 10 + [92.0] * 10, dtype=np.float64)
    bilat = bilateralSmoothTempo1d(stepCurve, sigmaTime=2.2, sigmaLogBpm=0.08, radius=7)
    gauss = gaussian_filter1d(stepCurve, sigma=2.5, mode="nearest")
    assert float(np.min(bilat)) >= 92.0 - 1e-9 and float(np.max(bilat)) <= 128.0 + 1e-9
    assert abs(float(bilat[10]) - 92.0) < 0.25 * abs(float(gauss[10]) - 92.0)

    env10s = _makePulseEnvelope([k * 0.5 for k in range(20)], 10.0, fps=100)
    assert np.all(np.isfinite(_estimateRegimeTempoCurve(np.zeros(0), np.zeros(0), 0.0, 4.0, 3.0, [], fps=100)))
    nanEnv = env10s.copy()
    nanEnv[250] = np.nan
    outNan = _estimateRegimeTempoCurve(nanEnv, nanEnv, 0.0, 10.0, 3.0, [], fps=100)
    assert np.all(np.isfinite(outNan)) and float(np.median(outNan)) > 50.0

    raw = _computeUnbiasedTempogram(env10s, nSeg=len(env10s), nSteps=20, hopTg=25, winTg=600, bpms=bpms, lags=lags, priorCenterBpm=120.0)
    assert raw.shape == (20, len(bpms)) and np.all(np.isfinite(raw))

    vOut = _viterbiTempoPath(np.full((12, len(bpms)), np.nan), bpms, np.log2(bpms))
    assert vOut.shape == (12,) and np.all(np.isfinite(vOut))

    with pytest.raises(ValueError):
        _estimateRegimeTempoCurve(env10s, env10s, 5.0, 5.0, 3.0, [], fps=100)
    with pytest.raises(ValueError):
        _estimateRegimeTempoCurve(env10s, env10s, 0.0, 10.0, 3.0, [], fps=0)

    tree = ast.parse((Path(__file__).resolve().parents[1] / "engine" / "structure" / "TempogramViterbi.py").read_text(encoding="utf-8"))
    target = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_scoreAcRow")
    cc = 1 + sum(1 for node in ast.walk(target) if isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.IfExp, ast.comprehension)))
    assert cc <= 12
