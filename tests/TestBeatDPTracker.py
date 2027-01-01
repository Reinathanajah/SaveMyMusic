from __future__ import annotations

import math

import numpy as np
import pytest

from engine.Schema import NoteEvent
from engine.structure.BeatDPTracker import (
    _applyCaesuraGuard,
    _microSnapBeatsToClusters,
    _solve1stateEllisDp,
    _solve4stateBarPhaseDp,
    _trackBeatsTimeVaryingDp,
)


def _pulseEnv(times: list[float], durSec: float, fps: int) -> np.ndarray:
    n = int(round(durSec * fps))
    env = np.zeros(n, dtype=np.float64)
    for t in times:
        idx = int(round(t * fps))
        if 0 <= idx < n:
            env[idx] = 2.0
    return env


def test_fx47_bar_phase_dp_anacrusis_and_3_4_meter() -> None:
    """[FX47.1] _solve4stateBarPhaseDp must support anacrusis (initial phase != 0) and 3/4 meter without skipping beats."""
    dpFps = 50
    nDp = 400  # 8.0 s at 50 Hz
    tau50 = np.full(nDp, 25.0, dtype=np.float64)  # 120 BPM (0.50 s = 25 frames)

    # Case A: 4/4 with 1-beat anacrusis at f=0, strong downbeats at f=25, 125, 225, 325 (Audit #81 TEST 4)
    obs = np.full(nDp, -0.3, dtype=np.float64)
    db100 = np.zeros(2 * nDp, dtype=np.float64)
    for f in range(0, nDp, 25):
        obs[f] = 1.5
    for fDb in (25, 125, 225, 325):
        db100[2 * fDb] = 3.0

    frames4 = _solve4stateBarPhaseDp(obs, tau50, db100, tightness=24.0, downbeatWeight=0.85, beatsPerBar=4)
    diffs4 = np.diff(frames4)
    assert len(frames4) >= 14, f"Anacrusis caused beat loss: len={len(frames4)}, frames={frames4}"
    assert int(np.max(diffs4)) <= 30, f"Anacrusis skipped a beat to force phase 0: maxDiff={np.max(diffs4)}, frames={frames4}"

    # Case B: 3/4 Waltz with 1-beat anacrusis at f=0, strong downbeats every 3 beats (f=25, 100, 175, 250, 325)
    dbWaltz = np.zeros(2 * nDp, dtype=np.float64)
    for fDb in (25, 100, 175, 250, 325):
        dbWaltz[2 * fDb] = 3.0
    frames3 = _solve4stateBarPhaseDp(obs, tau50, dbWaltz, tightness=24.0, downbeatWeight=0.85, beatsPerBar=3)
    diffs3 = np.diff(frames3)
    assert len(frames3) >= 14 and int(np.max(diffs3)) <= 30, f"3/4 meter failed in bar-phase DP: {frames3}"


def test_fx47_short_or_empty_bpm_curve_and_seg_db_never_crash() -> None:
    """[FX47.2] Empty/odd-short bpmCurve and short segDb100 must never crash IndexError or broadcast ValueError."""
    fps = 100
    beats = [k * 0.5 for k in range(20)]
    env = _pulseEnv(beats, 10.0, fps=fps)
    db = _pulseEnv([k * 2.0 for k in range(5)], 10.0, fps=fps)

    # Empty bpmCurve (0,)
    outEmptyBpm = _trackBeatsTimeVaryingDp(env, np.zeros(0), 0.0, 10.0, [], fps=fps)
    assert len(outEmptyBpm) >= 10 and all(math.isfinite(t) for t in outEmptyBpm)

    # Odd short bpmCurve (len=51 < len(env)=1000)
    outShortBpm = _trackBeatsTimeVaryingDp(env, np.full(51, 120.0), 0.0, 10.0, [], fps=fps)
    assert len(outShortBpm) >= 10 and all(math.isfinite(t) for t in outShortBpm)

    # Odd short segDb100 (len=99 < 2*nDp=100) directly in _solve4stateBarPhaseDp
    obs50 = np.zeros(50, dtype=np.float64)
    obs50[::25] = 1.5
    tau50 = np.full(50, 25.0, dtype=np.float64)
    frames = _solve4stateBarPhaseDp(obs50, tau50, np.ones(99, dtype=np.float64), tightness=18.0, downbeatWeight=0.5)
    assert len(frames) >= 1

    # Short downbeatEnv passed to _trackBeatsTimeVaryingDp with enablePhaseLock=True
    outShortDb = _trackBeatsTimeVaryingDp(
        env, np.full(1000, 120.0), 0.0, 10.0, [], fps=fps, downbeatEnv=db[:99], enablePhaseLock=True
    )
    assert len(outShortDb) >= 10


def test_fx47_dp_fps_scales_proportionally_with_fps_50_and_200() -> None:
    """[FX47.2] dpFps must scale with fps (not hardcoded 50 which breaks timestamps 2x at fps=50 and fps=200)."""
    dur = 10.0
    trueBeats = [k * 0.5 for k in range(20)]  # 120 BPM
    for fps in (50, 200):
        env = _pulseEnv(trueBeats, dur, fps=fps)
        bpmCurve = np.full(len(env), 120.0, dtype=np.float64)
        out = _trackBeatsTimeVaryingDp(env, bpmCurve, 0.0, dur, [], fps=fps)
        assert 17 <= len(out) <= 22, f"fps={fps} beat count warped by hardcoded dpFps=50: len={len(out)}"
        assert 8.5 <= out[-1] <= 10.1, f"fps={fps} timeline warped: lastBeat={out[-1]:.2f}s (expected ~9.5s)"
        assert 0.45 <= float(np.median(np.diff(out))) <= 0.55


def test_fx47_nan_empty_invalid_fps_and_tau_bounds() -> None:
    """[FX47.2/FX47.3] Handle NaN in bpmCurve/env, nDp==0, reject fps<=0, and align tau bounds with bpmMin/bpmMax."""
    fps = 100
    trueBeats = [k * 0.5 for k in range(20)]
    env = _pulseEnv(trueBeats, 10.0, fps=fps)
    bpm = np.full(len(env), 120.0, dtype=np.float64)

    # NaN in bpmCurve must not crash ValueError
    bpmNan = bpm.copy()
    bpmNan[100] = np.nan
    outBpmNan = _trackBeatsTimeVaryingDp(env, bpmNan, 0.0, 10.0, [], fps=fps)
    assert len(outBpmNan) >= 15 and all(math.isfinite(t) for t in outBpmNan)

    # NaN in env must not collapse 10s regime to 1 beat
    envNan = env.copy()
    envNan[250] = np.nan
    outEnvNan = _trackBeatsTimeVaryingDp(envNan, bpm, 0.0, 10.0, [], fps=fps)
    assert len(outEnvNan) >= 15 and all(math.isfinite(t) for t in outEnvNan)

    # nDp == 0 returns [] without IndexError
    assert _solve4stateBarPhaseDp(np.zeros(0), np.zeros(0), np.zeros(0), 18.0, 0.5) == []
    assert _solve1stateEllisDp(np.zeros(0), np.zeros(0), 18.0) == []

    # Invalid fps <= 0 / bool raises ValueError
    for badFps in (0, -100, True):
        with pytest.raises(ValueError):
            _trackBeatsTimeVaryingDp(env, bpm, 0.0, 10.0, [], fps=badFps)

    # Custom bpmMax=280 allows fast 260 BPM pulse tracking (not clamped at old tau>=12 => 250 BPM)
    fastBeats = [k * (60.0 / 260.0) for k in range(35)]
    envFast = _pulseEnv(fastBeats, 9.0, fps=fps)
    bpmFast = np.full(len(envFast), 260.0, dtype=np.float64)
    outFast = _trackBeatsTimeVaryingDp(envFast, bpmFast, 0.0, 9.0, [], fps=fps, bpmMin=36.0, bpmMax=280.0)
    assert 0.20 <= float(np.median(np.diff(outFast))) <= 0.26


def test_fx47_micro_snap_sorts_clusters_and_015s_guard() -> None:
    """Handle unsorted segClusters and enforce consistent 0.15s beat spacing."""
    realN = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.000, offsetSec=1.20, velocity=80, source="neural_piano")
    laterN = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=2.000, offsetSec=2.20, velocity=80, source="neural_piano")
    unsortedClusters = [(2.000, [laterN]), (1.000, [realN])]
    snapped = _microSnapBeatsToClusters([1.002, 1.050, 1.998], unsortedClusters)
    assert abs(snapped[0] - 1.000) < 1e-6
    assert len(snapped) == 2 and abs(snapped[1] - 2.000) < 1e-6

    obs = np.full(150, -0.2, dtype=np.float64)
    sortedCl = sorted(unsortedClusters, key=lambda c: c[0])
    assert np.allclose(_applyCaesuraGuard(obs, unsortedClusters, tOrigin=0.0, dpFps=50), _applyCaesuraGuard(obs, sortedCl, tOrigin=0.0, dpFps=50))


def test_ghp04_bar_phase_dp_soft_opening_phase_zero_tiebreaker() -> None:
    """[GHP-04] Mild +0.25*downbeatWeight tie-breaker at D4[0, 0] stabilizes soft non-anacrusis openings."""
    nDp = 120
    tau50 = np.full(nDp, 25.0, dtype=np.float64)
    obs = np.full(nDp, -0.3, dtype=np.float64)
    for f in (0, 25, 50, 75):
        obs[f] = 1.5
    obs[100] = 1.0
    obs[115] = 2.62
    db100 = np.zeros(2 * nDp, dtype=np.float64)
    db100[20] = 5.0
    for f in (0, 50, 75, 100, 115):
        db100[2 * f] = 0.045
    db100[50] = 0.09
    frames = _solve4stateBarPhaseDp(obs, tau50, db100, tightness=24.0, downbeatWeight=0.85, beatsPerBar=4)
    assert 115 in frames, f"Soft non-anacrusis intro drifted off phase 0 (missed rubato downbeat f=115): {frames}"



def test_motor_lock_releases_on_sparse_cadence_ritardando() -> None:
    """Motor-locked 6-attacks/beat must release on sparse cadence ritardando instead of snapping early."""
    nDp = 290
    obs = np.full(nDp, -0.4, dtype=np.float64)
    segDb = np.zeros(nDp * 2, dtype=np.float64)
    cum = np.zeros(nDp + 1, dtype=np.int32)
    tau50 = np.full(nDp, 25.0, dtype=np.float64)

    motorBeats = [k * 25 for k in range(8)]
    cadenceBeats = [200, 231, 258]
    for idx, f in enumerate(motorBeats + cadenceBeats):
        obs[f] = 2.0
        if idx % 4 == 0:
            segDb[2 * f] = 2.6
    for f in motorBeats:
        for s in range(6):
            pos = min(nDp - 1, f + int(round(s * 25.0 / 6.0)))
            cum[pos + 1 :] += 1
    for pos in (200, 208):
        cum[pos + 1 :] += 1
    for f in (231, 258):
        cum[f + 1 :] += 1
    obs[224] = 1.75

    frames = _solve4stateBarPhaseDp(
        obs, tau50, segDb, tightness=28.0, downbeatWeight=0.85, beatsPerBar=4, clusterCumCounts=cum,
    )
    assert 231 in frames


def test_motor_reentry_after_sparse_cadence_and_relaxed_gap_interpolation() -> None:
    """Regime motor anchor prevents over-packing right after a sparse cadence; relaxed >=2-beat gaps restore silent beats."""
    from engine.structure.BeatDPTracker import _interpolateRelaxedGapBeats

    # 1) 2-beat silent caesura jump (50 frames @ tau=25 -> 2.0*tau) restores 1 intermediate beat; 1.4*tau ritardando stays intact.
    tau = np.full(160, 25.0, dtype=np.float64)
    restored = _interpolateRelaxedGapBeats([0, 25, 75, 100, 135], tau)
    assert restored == [0, 25, 50, 75, 100, 135]

    # 2) Dense 6-note/beat motoric regime -> 2-beat sparse pause -> immediate 6-note/beat re-entry under slow tau=32 (94 BPM):
    #    must NOT swallow 8+ notes into a single stretched re-entry beat.
    nDp = 420
    obs = np.full(nDp, -0.3, dtype=np.float64)
    segDb = np.zeros(nDp * 2, dtype=np.float64)
    cum = np.zeros(nDp + 1, dtype=np.int32)
    tau50 = np.full(nDp, 25.0, dtype=np.float64)
    tau50[220:] = 31.0  # simulated pause-smeared slow tempogram on re-entry
    trueBeats = [k * 25 for k in range(8)] + [200, 225] + [250 + k * 25 for k in range(6)]
    for idx, f in enumerate(trueBeats):
        obs[f] = 1.8
        if idx % 4 == 0:
            segDb[2 * f] = 2.4
    for f in [k * 25 for k in range(8)] + [250 + k * 25 for k in range(6)]:
        for s in range(6):
            pos = min(nDp - 1, f + int(round(s * 25.0 / 6.0)))
            cum[pos + 1 :] += 1
    for f in (200, 225):
        cum[f + 1 :] += 1
    frames = _solve4stateBarPhaseDp(
        obs, tau50, segDb, tightness=28.0, downbeatWeight=0.85, beatsPerBar=4, clusterCumCounts=cum,
    )
    reentryBeats = [f for f in frames if f >= 245]
    assert len(reentryBeats) >= 6, f"Motor re-entry collapsed beats under slow tau: {reentryBeats}"
