"""W4D2-06 contract tests: Non-tautological Sliding-Window Tempogram AudioFlowPolarEvaluator (PROD-34)."""
from __future__ import annotations

import librosa
import numpy as np
import pytest

from engine.evaluation.AudioFlowPolarEvaluator import evaluateAudioFlowPolar


def _synthTwoRegimeClicks(sr: int = 22050) -> tuple[np.ndarray, list[float], list[float]]:
    """Synthesize a 120-second 2-regime piano track: 60s @ 60 BPM -> 60s @ 126 BPM."""
    durs = [1.0] * 60 + [60.0 / 126.0] * 126
    starts = [0.0]
    for dt in durs:
        starts.append(starts[-1] + dt)
    totalN = int(round(starts[-1] * sr)) + 2048
    out = np.zeros(totalN, dtype=np.float64)
    scale = [60, 62, 64, 65, 67, 69, 71, 72]
    for k, dt in enumerate(durs):
        s0 = int(round(starts[k] * sr))
        nS = max(64, int(round(dt * 0.80 * sr)))
        t = np.arange(nS, dtype=np.float64) / float(sr)
        f0 = float(librosa.midi_to_hz(scale[k % len(scale)]))
        env = np.exp(-6.0 * t) * np.minimum(1.0, t / 0.005)
        sig = (np.sin(2.0 * np.pi * f0 * t) + 0.5 * np.sin(4.0 * np.pi * f0 * t)) * env
        end = min(totalN, s0 + nS)
        out[s0:end] += 0.25 * sig[: end - s0]
    bpms = [round(60.0 / dt, 3) for dt in durs]
    return out.astype(np.float32), starts, bpms


def test_w4d2_06_two_regime_sliding_window_tempogram_scores_high() -> None:
    """[PROD-34] 60 BPM (60s) -> 126 BPM (60s) 2-regime signal achieves tempoAxisScore >= 0.85 and catches missed jump."""
    sr = 22050
    sig, _, bpms = _synthTwoRegimeClicks(sr=sr)
    rep = evaluateAudioFlowPolar(
        liveAudio=sig,
        synAudio=sig,
        beatTemposBpm=bpms,
        beatsPerBar=4,
        sampleRate=sr,
        applyHallMatch=False,
    )
    assert rep.tempoAxisScore >= 0.85, f"2-regime acoustic tempo oracle collapsed: {rep}"
    assert rep.tempoFlowCorr >= 0.85 and rep.tempoFlowLogMae <= 0.05

    # Missed regime change (synth stays at 60 BPM throughout) MUST collapse below 0.25!
    dursFlat = [1.0] * len(bpms)
    starts = [0.0]
    for dt in dursFlat:
        starts.append(starts[-1] + dt)
    outBad = np.zeros(int(round(starts[-1] * sr)) + 2048, dtype=np.float64)
    scale = [60, 62, 64, 65, 67, 69, 71, 72]
    for k, dt in enumerate(dursFlat):
        s0 = int(round(starts[k] * sr))
        nS = max(64, int(round(dt * 0.80 * sr)))
        t = np.arange(nS, dtype=np.float64) / float(sr)
        f0 = float(librosa.midi_to_hz(scale[k % len(scale)]))
        outBad[s0 : s0 + nS] += 0.25 * (np.sin(2.0 * np.pi * f0 * t) + 0.5 * np.sin(4.0 * np.pi * f0 * t)) * np.exp(-6.0 * t)
    repBad = evaluateAudioFlowPolar(
        liveAudio=sig,
        synAudio=outBad.astype(np.float32),
        beatTemposBpm=[60.0] * len(bpms),
        beatsPerBar=4,
        sampleRate=sr,
        applyHallMatch=False,
    )
    assert repBad.tempoAxisScore <= 0.25, f"Missed 60->126 regime jump not caught: {repBad}"


def test_w4d2_06_rejects_identical_live_and_syn_beat_lists_fail_loud() -> None:
    """[PROD-34] Passing identical liveBeatTimesSec == synBeatTimesSec MUST raise ValueError (zero tautology)."""
    sr = 22050
    t = np.arange(sr * 4, dtype=np.float32) / float(sr)
    sig = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    bts = [0.5 * k for k in range(9)]
    with pytest.raises(ValueError, match="identical"):
        evaluateAudioFlowPolar(
            liveAudio=sig,
            synAudio=sig,
            beatTemposBpm=[120.0] * 8,
            beatsPerBar=4,
            sampleRate=sr,
            liveBeatTimesSec=bts,
            synBeatTimesSec=list(bts),
            applyHallMatch=False,
        )
