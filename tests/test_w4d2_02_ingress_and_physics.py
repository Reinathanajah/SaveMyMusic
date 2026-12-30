"""W4D2-02 tests: A0/C1 bass-safe lead-in & silence, continuous soft-knee gain, HallReverb energy DRR & tuningBins, CLI."""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from engine.CLI import buildParser
from engine.Config import CQTConfig
from engine.ingress.FFmpegLoader import applySoftKneeQuietGain, detectAudioLeadInSec
from engine.ingress.HallReverb import HallAcousticProfile, _effectiveWetRatio, estimateHallAcoustics
from engine.structure.SilenceSegmenter import segmentBySilence

SR = 44100


def _tone(freqHz: float, durSec: float, dbfs: float, sr: int = SR, decaySec: float | None = None) -> np.ndarray:
    n = int(round(durSec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    amp = (10.0 ** (dbfs / 20.0)) * np.sqrt(2.0)
    env = np.exp(-t / decaySec) if decaySec is not None else 1.0
    return (amp * env * np.sin(2.0 * np.pi * freqHz * t)).astype(np.float32)


def test_w4d2_02_low_bass_a0_c1_preserved_in_lead_in_and_silence_segmenter() -> None:
    """A0 (27.5 Hz) and C1 (32.7 Hz) at -35 dBFS are preserved by both detectAudioLeadInSec and segmentBySilence."""
    for freqHz in (27.5, 32.703):
        lead = np.zeros(int(0.80 * SR), dtype=np.float32)
        note = _tone(freqHz, 1.5, dbfs=-35.0, decaySec=0.9)
        climax = _tone(440.0, 2.0, dbfs=-12.0)
        sig = np.concatenate([lead, note, climax])

        li = detectAudioLeadInSec(sig, SR)
        assert abs(li - 0.80) <= 0.035, f"Low bass {freqHz} Hz chopped in lead-in: got {li:.4f}s"

        segs = segmentBySilence(sig, SR, minSilenceSec=1.5, thresholdDbfs=-50.0)
        assert len(segs) == 1 and segs[0][0] <= 0.90, f"Low bass {freqHz} Hz erased by SilenceSegmenter: {segs}"


def test_w4d2_02_continuous_soft_knee_quiet_gain_no_cliff() -> None:
    """Zero -8.94 dB cliff across peak=0.025 and smooth roll-off toward 1.0 at peak->0."""
    yHi = np.array([0.0251, -0.0251], dtype=np.float32)
    yLo = np.array([0.0249, -0.0249], dtype=np.float32)
    gHi = float(np.max(np.abs(applySoftKneeQuietGain(yHi)))) / 0.0251
    gLo = float(np.max(np.abs(applySoftKneeQuietGain(yLo)))) / 0.0249
    assert abs(gHi - gLo) < 0.02, f"Quiet gain cliff detected across 0.025: {gHi:.4f} vs {gLo:.4f}"
    assert gLo > 2.3

    yTiny = np.array([1e-5, -1e-5], dtype=np.float32)
    gTiny = float(np.max(np.abs(applySoftKneeQuietGain(yTiny)))) / 1e-5
    assert 1.0 <= gTiny <= 1.05


def test_w4d2_02_hall_reverb_power_ratio_drr_and_clipped_tuning_bins() -> None:
    """_effectiveWetRatio uses /10.0 energy ratio and estimateHallAcoustics clips tuningBins to +-50c."""
    prof = HallAcousticProfile(rt60Sec=1.6, wetDryRatio=0.35, drrDb=-6.0)
    expectedDrrWet = 1.0 / (1.0 + 10.0 ** (-6.0 / 10.0))
    expected = 0.55 * 0.35 + 0.45 * expectedDrrWet
    assert _effectiveWetRatio(prof) == pytest.approx(expected, abs=1e-4)

    y = _tone(440.0, 2.0, dbfs=-15.0, decaySec=0.6)
    with patch("engine.spectral.CQTNMF.estimateAudioTuningBins", return_value=60.0):
        out = estimateHallAcoustics(y, sampleRate=SR, cqtCfg=CQTConfig(sampleRate=SR, binsPerOctave=36))
    assert out.tuningCents == pytest.approx(50.0)
    assert out.tuningBins == pytest.approx(1.5, abs=1e-4)


def test_w4d2_02_cli_help_lists_actual_smmdna_style_labels() -> None:
    """CLI --dna-styles help text lists actual .smmdna style labels including mozart."""
    parser = buildParser()
    recParser = parser._subparsers._group_actions[0].choices["recover"]
    act = next(a for a in recParser._actions if "--dna-styles" in a.option_strings)
    helpTxt = str(act.help or "").lower()
    for lbl in ("bach", "chopin", "extended_modern", "liszt", "mahler", "mozart"):
        assert lbl in helpTxt
