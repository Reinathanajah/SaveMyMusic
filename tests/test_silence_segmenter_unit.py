from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from engine.structure.SilenceSegmenter import segmentBySilence

SR = 44100


def _sine(freqHz: float, durSec: float, dbfs: float, sr: int = SR) -> np.ndarray:
    """Generate a float32 sine wave with exact RMS level in dBFS."""
    n = int(round(durSec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    amp = (10.0 ** (dbfs / 20.0)) * np.sqrt(2.0)
    return (amp * np.sin(2.0 * np.pi * freqHz * t)).astype(np.float32)


def test_fx41_long_audio_zero_hop_drift_and_no_inverted_interval() -> None:
    """[FX41.1] 22-minute 44.1 kHz audio must not drift (+545 ms) or cut Movement 2 onset."""
    # Tile a 1-second 261.63 Hz tone so constructing 22 minutes stays fast and low-RAM.
    oneSecTone = _sine(261.63, 1.0, dbfs=-15.0, sr=SR)
    nTotal = 1320 * SR
    audio = np.zeros(nTotal, dtype=np.float32)
    mvt1End = 1200 * SR
    mvt2Start = 1202 * SR  # 2.0 s pause at [1200.0, 1202.0]
    audio[:mvt1End] = np.tile(oneSecTone, 1200)
    audio[mvt2Start:] = np.tile(oneSecTone, 118)

    segs = segmentBySilence(audio, SR, minSilenceSec=1.5, thresholdDbfs=-50.0)
    assert len(segs) == 2
    assert segs[0][0] < 0.05
    assert abs(segs[0][1] - 1200.0) < 0.06
    assert abs(segs[1][0] - 1202.0) < 0.06, f"Cumulative hopSec drift detected: {segs[1][0]:.4f}s vs 1202.0s"
    assert segs[1][0] <= 1202.03, f"Movement 2 onset truncated by drift: {segs[1][0]:.4f}s"
    assert abs(segs[1][1] - 1320.0) < 0.06
    for t0, t1 in segs:
        assert 0.0 <= t0 < t1 <= 1320.0


def test_fx41_tail_only_activity_never_inverts_t0_gt_t1() -> None:
    """[FX41.1] Audit #77 TEST 1b: music only at [299.92, 300.00] must never yield t0 > t1."""
    durSec = 300.0
    nTotal = int(round(durSec * SR))
    audio = np.zeros(nTotal, dtype=np.float32)
    tailStart = int(round(299.92 * SR))
    audio[tailStart:] = _sine(440.0, (nTotal - tailStart) / float(SR), dbfs=-15.0, sr=SR)

    for minSil in (1.5, 400.0):
        segs = segmentBySilence(audio, SR, minSilenceSec=minSil, thresholdDbfs=-50.0)
        assert len(segs) == 1
        t0, t1 = segs[0]
        assert 0.0 <= t0 < t1 <= durSec, f"Inverted or out-of-bounds interval (minSil={minSil}): ({t0}, {t1})"
        assert 299.85 <= t0 <= 299.95 and t1 >= 299.98


def test_fx41_clamped_hop_len_uses_exact_sample_timebase() -> None:
    """[FX41.1] Audit #77 TEST 7: tiny hopSec clamped to hopLen=32 must not shrink timeline."""
    audio = _sine(440.0, 4.0, dbfs=-15.0, sr=SR)
    segs = segmentBySilence(audio, SR, minSilenceSec=1.5, frameSec=0.002, hopSec=0.0001)
    assert len(segs) == 1
    assert segs[0][0] < 0.05 and segs[0][1] > 3.95


def test_fx41_preserves_ppp_before_climax_and_segments_40hz_hall_rumble() -> None:
    """[FX41.2] Preserve ppp (-46/-52 dBFS) before ff climax & split pauses with 40/45 Hz hall rumble."""
    # Case A: ppp (-46 dBFS) followed by ff climax (-6 dBFS) -> must NOT erase ppp
    ppp46 = _sine(329.63, 3.0, dbfs=-46.0)
    climax = _sine(440.0, 4.0, dbfs=-6.0)
    audioA = np.concatenate([ppp46, climax])
    segsA = segmentBySilence(audioA, SR, minSilenceSec=1.5, thresholdDbfs=-50.0)
    assert len(segsA) == 1
    assert segsA[0][0] < 0.10 and segsA[0][1] > 6.90

    # Case B: GHP-24 concert dynamic range (42 dB) preserves ppp (-52 dBFS) against f (-12 dBFS) climax
    mf = _sine(261.63, 3.0, dbfs=-18.0)
    ppp52 = _sine(329.63, 3.0, dbfs=-52.0)
    climaxConcert = _sine(440.0, 4.0, dbfs=-12.0)
    audioB = np.concatenate([mf, ppp52, climaxConcert])
    segsB = segmentBySilence(audioB, SR, minSilenceSec=1.5, thresholdDbfs=-50.0)
    assert len(segsB) == 1, f"ppp (-52 dBFS) passage erroneously split/erased: {segsB}"
    assert segsB[0][0] < 0.10 and segsB[0][1] > 9.90

    # Case C: Concert hall with continuous 40 Hz HVAC rumble (-40 dBFS) during 2.5s pause
    n1 = int(round(3.0 * SR))
    nGap = int(round(2.5 * SR))
    n2 = int(round(3.0 * SR))
    rumble40 = _sine(40.0, (n1 + nGap + n2) / float(SR), dbfs=-40.0)
    audioC = rumble40.copy()
    audioC[:n1] += _sine(261.63, 3.0, dbfs=-15.0)
    audioC[n1 + nGap :] += _sine(329.63, 3.0, dbfs=-15.0)
    segsC = segmentBySilence(audioC, SR, minSilenceSec=1.5, thresholdDbfs=-50.0)
    assert len(segsC) == 2, f"40 Hz concert-hall rumble blocked silence split: {segsC}"
    assert 2.85 <= segsC[0][1] <= 3.15
    assert 5.35 <= segsC[1][0] <= 5.65

    # Case D: Leading 45 Hz hall rumble (-44 dBFS, 2.5s) before piano entry -> trimmed cleanly
    audioD = _sine(45.0, 6.0, dbfs=-44.0)
    leadN = int(round(2.5 * SR))
    audioD[leadN:] += _sine(261.63, 3.5, dbfs=-15.0)
    segsD = segmentBySilence(audioD, SR, minSilenceSec=1.5, thresholdDbfs=-50.0)
    assert len(segsD) == 1
    assert 2.35 <= segsD[0][0] <= 2.60 and segsD[0][1] > 5.90


def test_fx41_exact_1500ms_silence_splits_across_phases() -> None:
    """[FX41.2] Exact 1.500 s pause at minSilenceSec=1.500 must split regardless of hop phase."""
    gap = np.zeros(int(round(1.500 * SR)), dtype=np.float32)
    mvt2 = _sine(329.63, 2.5, dbfs=-15.0)
    for mvt1Dur in (2.500, 2.505, 2.512, 2.520):
        mvt1 = _sine(261.63, mvt1Dur, dbfs=-15.0)
        segs = segmentBySilence(np.concatenate([mvt1, gap, mvt2]), SR, minSilenceSec=1.5)
        assert len(segs) == 2, f"Exact 1.500s silence failed to split at mvt1Dur={mvt1Dur}: {segs}"

    # Pause strictly shorter than 1.500 s (1.35 s) must NOT split
    shortGap = np.zeros(int(round(1.35 * SR)), dtype=np.float32)
    mvt1 = _sine(261.63, 2.5, dbfs=-15.0)
    segsShort = segmentBySilence(np.concatenate([mvt1, shortGap, mvt2]), SR, minSilenceSec=1.5)
    assert len(segsShort) == 1


def test_fx41_preserves_short_opening_motif_coda_and_trims_leading_silence() -> None:
    """[FX41.2] Short motifs/codas (< minSegmentSec) are not dropped & leading silence is trimmed."""
    pause = np.zeros(int(round(2.0 * SR)), dtype=np.float32)

    # Opening motif 0.8 s + 2.0 s grand pause + 7.2 s main theme (Beethoven 5 / Chopin Ballade pattern)
    motif = _sine(261.63, 0.8, dbfs=-12.0)
    theme = _sine(329.63, 7.2, dbfs=-15.0)
    segsOpen = segmentBySilence(np.concatenate([motif, pause, theme]), SR, minSilenceSec=1.5, minSegmentSec=1.0)
    assert len(segsOpen) >= 1
    assert segsOpen[0][0] < 0.08, f"Opening motif [0.0, 0.8] was dropped: {segsOpen}"
    assert segsOpen[-1][1] > 9.90

    # Short coda 0.7 s after 2.0 s pause
    main = _sine(261.63, 7.0, dbfs=-15.0)
    coda = _sine(392.00, 0.7, dbfs=-12.0)
    segsCoda = segmentBySilence(np.concatenate([main, pause, coda]), SR, minSilenceSec=1.5, minSegmentSec=1.0)
    assert len(segsCoda) >= 1
    assert segsCoda[0][0] < 0.08
    assert segsCoda[-1][1] > 9.60, f"Short coda [9.0, 9.7] was dropped: {segsCoda}"

    # Audit #77 TEST 2: 1.05s leading silence + 0.15s active + 1.80s trailing silence -> no corrupt fallback
    leadSil = np.zeros(int(round(1.05 * SR)), dtype=np.float32)
    blip = _sine(440.0, 0.15, dbfs=-15.0)
    trailSil = np.zeros(int(round(1.80 * SR)), dtype=np.float32)
    segsTrim = segmentBySilence(np.concatenate([leadSil, blip, trailSil]), SR, minSilenceSec=1.5, minSegmentSec=1.0)
    assert len(segsTrim) == 1
    assert segsTrim[0][0] >= 0.98, f"Corrupt fallback retained leading silence: {segsTrim}"
    assert 1.15 <= segsTrim[0][1] <= 1.30


def test_fx41_stereo_int16_nan_and_invalid_param_guards() -> None:
    """[FX41.3] Safe handling of 2D stereo (N,2)/(2,N), int16, list, NaN, and invalid params."""
    mvt1 = _sine(261.63, 2.0, dbfs=-15.0)
    gap = np.zeros(int(round(2.0 * SR)), dtype=np.float32)
    mvt2 = _sine(329.63, 2.0, dbfs=-15.0)
    monoTwo = np.concatenate([mvt1, gap, mvt2])

    # Stereo (N, 2) with silence on Left and music ONLY on Right channel
    stereoNC = np.stack([np.zeros_like(monoTwo), monoTwo], axis=1)
    segsNC = segmentBySilence(stereoNC, SR, minSilenceSec=1.5)
    assert len(segsNC) == 2

    # Stereo (2, N) channel-first layout
    stereoCN = stereoNC.T.copy()
    segsCN = segmentBySilence(stereoCN, SR, minSilenceSec=1.5)
    assert len(segsCN) == 2

    # Unnormalized int16 PCM with 1-LSB dither during silence
    pcm16 = np.clip(np.round(monoTwo * 32767.0), -32768, 32767).astype(np.int16)
    gapStart, gapEnd = len(mvt1), len(mvt1) + len(gap)
    pcm16[gapStart:gapEnd] = 1  # 1 LSB dither (~ -90 dBFS)
    segs16 = segmentBySilence(pcm16, SR, minSilenceSec=1.5)
    assert len(segs16) == 2

    # Python list input (non-ndarray)
    segsList = segmentBySilence([0.0] * 100, SR)
    assert segsList == [(0.0, 100 / float(SR))]

    # All-NaN buffer must NOT masquerade as active music
    allNan = np.full(4 * SR, np.nan, dtype=np.float32)
    assert segmentBySilence(allNan, SR) == []

    # Stray NaN inside silence gap must be sanitized safely
    withNan = monoTwo.copy()
    withNan[gapStart + SR] = np.nan
    assert len(segmentBySilence(withNan, SR, minSilenceSec=1.5)) == 2

    # Long all-zero buffer has no active music; short 100-sample zero buffer preserves S01 contract
    assert segmentBySilence(np.zeros(4 * SR, dtype=np.float32), SR) == []
    assert segmentBySilence(np.zeros(100, dtype=np.float32), SR) == [(0.0, 100 / float(SR))]

    # Invalid parameters & 3D tensor must fail loud with ValueError
    validShort = _sine(440.0, 0.2, dbfs=-15.0)
    with pytest.raises(ValueError):
        segmentBySilence(np.zeros((2, 2, 100), dtype=np.float32), SR)
    for badKw in (
        {"sampleRate": 0},
        {"sampleRate": -44100},
        {"sampleRate": True},
        {"frameSec": 0.0},
        {"frameSec": -0.05},
        {"hopSec": 0.0},
        {"hopSec": -0.025},
        {"frameSec": 0.02, "hopSec": 0.05},
        {"minSilenceSec": 0.0},
        {"minSilenceSec": -1.0},
        {"minSegmentSec": -0.5},
        {"thresholdDbfs": float("nan")},
    ):
        kwargs = {"sampleRate": SR}
        kwargs.update(badKw)
        with pytest.raises(ValueError, match="."):
            segmentBySilence(validShort, **kwargs)


def test_fx41_uses_sliding_window_view_not_as_strided() -> None:
    """[FX41.3] AST invariant: SilenceSegmenter must use sliding_window_view and never as_strided."""
    srcPath = Path(__file__).resolve().parents[1] / "engine" / "structure" / "SilenceSegmenter.py"
    tree = ast.parse(srcPath.read_text(encoding="utf-8"))
    calledNames: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calledNames.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                calledNames.add(node.func.attr)
    assert "as_strided" not in calledNames
    assert "sliding_window_view" in calledNames


def test_ghp24_concert_hall_floor_splits_minus54dbfs_pause() -> None:
    """[GHP-24] Adaptive floor -58 dBFS / DR 42 dB splits a -54 dBFS concert-hall pause between movements."""
    import engine.structure.SilenceSegmenter as ss

    assert ss._ADAPTIVE_FLOOR_DB == pytest.approx(-58.0)
    assert ss._ADAPTIVE_DYNAMIC_RANGE_DB == pytest.approx(42.0)
    mvt1 = _sine(261.63, 2.5, dbfs=-10.0)
    hallPause = _sine(330.0, 2.0, dbfs=-54.0)
    mvt2 = _sine(329.63, 2.5, dbfs=-10.0)
    segs = segmentBySilence(np.concatenate([mvt1, hallPause, mvt2]), SR, minSilenceSec=1.5, thresholdDbfs=-50.0)
    assert len(segs) == 2, f"Concert-hall -54 dBFS pause failed to split: {segs}"
