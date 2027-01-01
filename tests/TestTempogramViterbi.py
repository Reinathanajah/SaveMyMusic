"""Unit tests for lean `TempogramViterbi` (bilateral smoothing, bass prior, unique lags, Viterbi, guards)."""
from __future__ import annotations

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


def test_surface_rate_bass_prior_halves_double_time_without_affecting_presto() -> None:
    celloNotes = [
        NoteEvent(
            instrumentId="cello",
            midiPitch=38 + (k % 8),
            onsetSec=round(k * 0.315, 4),
            offsetSec=round(k * 0.315 + 0.28, 4),
            velocity=84,
        )
        for k in range(32)
    ]
    celloBpm, celloSigma = _estimateBassPrior(_clusterNoteOnsets(celloNotes), 0.0, 11.0)
    assert 85.0 <= celloBpm <= 105.0 and celloSigma == pytest.approx(0.70)

    # Running 8th-note counterpoint bass (240 BPM bass IOI, ~1.7 clusters/bass beat) halves to ~120 BPM
    counterpointNotes: list[NoteEvent] = []
    for k in range(48):
        t = round(k * 0.25, 4)
        counterpointNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=46 + (k % 6), onsetSec=t, offsetSec=t + 0.20, velocity=82))
        if k % 3 != 0:
            counterpointNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=70 + (k % 5), onsetSec=round(t + 0.125, 4), offsetSec=round(t + 0.22, 4), velocity=80))
    cpBpm, cpSigma = _estimateBassPrior(_clusterNoteOnsets(counterpointNotes), 0.0, 12.0)
    assert 110.0 <= cpBpm <= 130.0 and cpSigma == pytest.approx(0.70)

    prestoNotes: list[NoteEvent] = []
    step = (60.0 / 168.0) * 0.5
    for k in range(48):
        t = round(k * step, 4)
        prestoNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=72 + (k % 4), onsetSec=t, offsetSec=t + 0.12, velocity=82))
        if k % 2 == 0:
            prestoNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=40, onsetSec=t, offsetSec=t + 0.25, velocity=92))
    prestoBpm, prestoSigma = _estimateBassPrior(_clusterNoteOnsets(prestoNotes), 0.0, 10.0)
    assert 155.0 <= prestoBpm <= 180.0 and prestoSigma < 0.60


def test_subharmonic_half_high_bpm_and_three_quarter_damping() -> None:
    """_scoreAcRow damps both high-BPM 0.5x half-time (90 vs 180) and 0.75x (96 vs 128) subharmonics."""
    from engine.structure.TempogramViterbi import _scoreAcRow

    bpms, lags = _buildTempoGrid(36.0, 220.0, fps=100, nBins=92)
    W = 600
    # 1) 128 BPM periodic signal (lag=47): 96 BPM (lag=62, 0.75*62=47) must score well below 128 BPM
    ac128 = np.zeros(W, dtype=np.float64)
    for mult in range(1, 12):
        idx = int(round(mult * (6000.0 / 128.0)))
        if idx < W:
            ac128[idx] = 0.90
    ac128[int(round(6000.0 / 96.0))] = 0.85
    s128 = _scoreAcRow(ac128, W, bpms, lags, priorCenterBpm=128.0)
    idx128 = int(np.argmin(np.abs(bpms - 128.0)))
    idx96 = int(np.argmin(np.abs(bpms - 96.0)))
    assert s128[idx96] < 0.65 * s128[idx128]

    # 2) 180 BPM periodic signal (lag=33): 90 BPM half-time (lag=67, >= 68 BPM!) must still be damped!
    ac180 = np.zeros(W, dtype=np.float64)
    for mult in range(1, 16):
        idx = int(round(mult * (6000.0 / 180.0)))
        if idx < W:
            ac180[idx] = 0.90
    s180 = _scoreAcRow(ac180, W, bpms, lags, priorCenterBpm=180.0)
    idx180 = int(np.argmin(np.abs(bpms - 180.0)))
    idx90 = int(np.argmin(np.abs(bpms - 90.0)))
    assert s180[idx90] < 0.60 * s180[idx180]


def test_motoric_ioi_anchor_blocks_three_quarter_subharmonic_collapse_while_tracking_true_rit() -> None:
    """Active 126 BPM sextuplet motor must resist a 94.5 BPM (3:4) bass loop, yet track genuine ritardando IOIs."""
    fps = 100
    dur = 28.0
    beat126 = 60.0 / 126.0
    sub126 = beat126 / 6.0
    notes: list[NoteEvent] = []
    t = 0.0
    k = 0
    while t < dur - 0.05:
        notes.append(
            NoteEvent(instrumentId="piano_rh", midiPitch=69 + (k % 7), onsetSec=round(t, 4), offsetSec=round(t + 0.06, 4), velocity=86)
        )
        # Normal 126 BPM bass in [0..10s] and [20..28s], but deceptive 3:4 (94.5 BPM) bass pulse in [10..20s]
        if (t < 10.0 or t >= 20.0) and (k % 6 == 0):
            notes.append(
                NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=round(t, 4), offsetSec=round(t + 0.30, 4), velocity=96)
            )
        elif (10.0 <= t < 20.0) and (k % 8 == 0):
            notes.append(
                NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=round(t, 4), offsetSec=round(t + 0.35, 4), velocity=105)
            )
        t += sub126
        k += 1
    envMain, envBass, _, _, clusters = _buildHybridEnvelopes(
        np.zeros(int(dur * SR), dtype=np.float32), SR, notes=notes, fps=fps
    )
    curve = _estimateRegimeTempoCurve(envMain, envBass, 0.0, dur, len(clusters) / dur, clusters, fps=fps)
    midCurve = curve[int(12.0 * fps) : int(18.0 * fps)]
    assert float(np.min(midCurve)) >= 112.0, f"Motoric 126 BPM stream collapsed to 3:4 bass subharmonic: min={float(np.min(midCurve)):.1f}"

    # Genuine ritardando: both bass AND sextuplet IOIs slow from 126 BPM to 105 BPM
    ritNotes: list[NoteEvent] = []
    tR = 0.0
    kR = 0
    while tR < 24.0:
        bpmNow = 126.0 if tR < 12.0 else 105.0
        subNow = (60.0 / bpmNow) / 6.0
        ritNotes.append(
            NoteEvent(instrumentId="piano_rh", midiPitch=69 + (kR % 6), onsetSec=round(tR, 4), offsetSec=round(tR + 0.06, 4), velocity=85)
        )
        if kR % 6 == 0:
            ritNotes.append(
                NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=round(tR, 4), offsetSec=round(tR + 0.30, 4), velocity=95)
            )
        tR += subNow
        kR += 1
    envMainR, envBassR, _, _, clR = _buildHybridEnvelopes(
        np.zeros(int(24.5 * SR), dtype=np.float32), SR, notes=ritNotes, fps=fps
    )
    curveR = _estimateRegimeTempoCurve(envMainR, envBassR, 0.0, 24.0, len(clR) / 24.0, clR, fps=fps)
    assert float(np.median(curveR[int(16.0 * fps) : int(22.0 * fps)])) <= 112.0
