"""FX23 contract tests for engine/ingress/HallReverb.py L1-L237 (Audit #75)."""
from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import engine.ingress.HallReverb as hr
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile, _bandpassRmsDb, estimateHallAcoustics


def _makeDetunedDecayAudio(sr: int = 44100, durationSec: float = 2.5, freqHz: float = 448.5) -> np.ndarray:
    t = np.arange(int(round(durationSec * sr)), dtype=np.float64) / float(sr)
    env = np.exp(-t / 0.6)
    y = 0.4 * env * (np.sin(2.0 * np.pi * freqHz * t) + 0.35 * np.sin(2.0 * np.pi * 2.0 * freqHz * t))
    return y.astype(np.float32)


def test_fx23_1_bandpass_rms_db_unit_consistency_and_short_guards() -> None:
    """FX23.1: _bandpassRmsDb compares normalized units consistently (no Hz vs normalized Wn[0]>=Wn[1] crash)."""
    sr = 8000
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    audio = (0.3 * np.sin(2.0 * np.pi * 600.0 * t)).astype(np.float32)

    env = _bandpassRmsDb(audio, sr, 250.0, 3500.0)
    assert env.size > 0 and np.all(np.isfinite(env))

    # Near-Nyquist valid band (0 < fLo < fHi, both above 0.90*nyq at sr=8000) clamps cleanly without Wn[0]>=Wn[1] crash
    envNearNyq = _bandpassRmsDb(audio, sr, 3700.0, 6000.0)
    assert envNearNyq.size > 0 and np.all(np.isfinite(envNearNyq))

    # R5-06: fLo >= fHi MUST fail-loud ValueError (never silently invert)
    with pytest.raises(ValueError):
        _bandpassRmsDb(audio, sr, 1500.0, 1500.0)
    with pytest.raises(ValueError):
        _bandpassRmsDb(audio, sr, 3800.0, 3500.0)

    # Short audio (< hop samples) must not crash reshape(1, 512)
    shortAudio = audio[:200]
    envShort = _bandpassRmsDb(shortAudio, 44100, 150.0, 1400.0, hop=512)
    assert envShort.size >= 1 and np.all(np.isfinite(envShort))

    # Invalid low sampleRate (Nyquist <= 25 Hz) fails loud
    with pytest.raises(ValueError):
        _bandpassRmsDb(audio, 40, 150.0, 1400.0)


def test_fx23_2_hall_profile_accepts_bpo_gt_36_tuning_bins() -> None:
    """FX23.2: HallAcousticProfile and estimateHallAcoustics support binsPerOctave=72 without ValidationError."""
    prof = HallAcousticProfile(tuningBins=2.5, tuningCents=41.67, referenceA4Hz=450.72)
    assert prof.tuningBins == pytest.approx(2.5)

    sr = 44100
    y = _makeDetunedDecayAudio(sr=sr, durationSec=2.0, freqHz=448.5)
    ccfg72 = CQTConfig(sampleRate=sr, binsPerOctave=72)
    with patch("engine.spectral.CQTNMF.estimateAudioTuningBins", return_value=2.0):
        out = estimateHallAcoustics(y, sampleRate=sr, cqtCfg=ccfg72)
    assert out.tuningBins == pytest.approx(2.0)
    assert abs(out.tuningCents - 33.33) < 0.1
    assert out.referenceA4Hz > 448.0


def test_fx23_3a_stereo_2n_sr_mismatch_and_nan_guards() -> None:
    """FX23.3a (R5-13 split): Stereo (2,N)&(N,2) parity, SR vs cqtCfg guard, and NaN/Inf fail-loud."""
    sr = 44100
    mono = _makeDetunedDecayAudio(sr=sr, durationSec=2.0, freqHz=448.5)
    stereoCN = np.stack([mono, mono], axis=0)  # (2, N)
    stereoNC = np.stack([mono, mono], axis=1)  # (N, 2)

    with patch("engine.spectral.CQTNMF.estimateAudioTuningBins", return_value=0.6):
        profMono = estimateHallAcoustics(mono, sampleRate=sr)
        profCN = estimateHallAcoustics(stereoCN, sampleRate=sr)
        profNC = estimateHallAcoustics(stereoNC, sampleRate=sr)

    assert profCN.tuningBins == pytest.approx(0.6), f"(2, N) stereo collapsed instead of downmixing: {profCN}"
    assert profCN == profMono and profNC == profMono

    with pytest.raises(ValueError, match="sampleRate"):
        estimateHallAcoustics(mono, sampleRate=48000, cqtCfg=CQTConfig(sampleRate=44100))

    badNan = mono.copy()
    badNan[123] = np.nan
    with pytest.raises(ValueError, match="finite|NaN"):
        estimateHallAcoustics(badNan, sampleRate=sr)

    badInf = mono.copy()
    badInf[456] = np.inf
    with pytest.raises(ValueError, match="finite|Inf"):
        estimateHallAcoustics(badInf, sampleRate=sr)


def test_fx23_3b_adaptive_hop_and_import_order() -> None:
    """FX23.3b (R5-13 split): Adaptive hop scales with sampleRate and third-party imports precede engine.Schema."""
    recordedHops: list[int] = []
    origBp = hr._bandpassRmsDb

    def _spyBp(y, srArg, fLo, fHi, hop=None):
        effHop = hr._adaptiveHopForSr(srArg) if hop is None else hop
        recordedHops.append(effHop)
        return origBp(y, srArg, fLo, fHi, hop=hop)

    audio96 = _makeDetunedDecayAudio(sr=96000, durationSec=1.5, freqHz=440.0)
    with (
        patch("engine.spectral.CQTNMF.estimateAudioTuningBins", return_value=0.0),
        patch("engine.ingress.HallReverb._bandpassRmsDb", side_effect=_spyBp),
    ):
        estimateHallAcoustics(audio96, sampleRate=96000, cqtCfg=CQTConfig(sampleRate=96000))
    assert recordedHops and recordedHops[0] > 900, f"Hop was not scaled for 96 kHz: {recordedHops}"

    srcLines = Path(hr.__file__).read_text(encoding="utf-8").splitlines()[:20]
    scipyIdx = next(i for i, l in enumerate(srcLines) if l.startswith("from scipy"))
    schemaIdx = next(i for i, l in enumerate(srcLines) if l.startswith("from engine.Schema"))
    assert scipyIdx < schemaIdx, "engine.Schema import should be grouped after third-party scipy imports"


def test_fx24_1_rt60_accuracy_no_hf_inversion_and_no_dry_dead_zone() -> None:
    """FX24.1: No dead zone on [0.15, 0.24)s, no EOF mode='same' spike, and accurate RT60 without HF inversion."""
    # 1. Dry studio dead-zone check: true RT60=0.20s (slope=-300 dB/s) must NOT return None / fallback 0.95s
    frameSec = 512.0 / 44100.0
    tTail = np.arange(20, dtype=np.float64) * frameSec
    drySeg = -10.0 - 300.0 * tTail  # exact RT60 = 60 / 300 = 0.20 s
    rtDry = hr._fitDecayRt60(drySeg, frameSec)
    assert rtDry is not None and 0.16 <= rtDry <= 0.24, f"Dry studio RT60=0.20s hit dead zone: {rtDry}"

    # 2. EOF boundary spike check: 0.64s tail dropping 15 dB must NOT be destroyed by +12.95 dB mode='same' spike
    nTail = 55  # ~0.64s
    envTail = np.concatenate([
        np.full(30, -65.0, dtype=np.float64),
        np.linspace(-20.0, -35.0, nTail, dtype=np.float64),
    ])
    rtTail, nSegs = hr._estimateBandRt60FromDecays(envTail, frameSec, noiseFloorDb=-65.0)
    assert nSegs >= 1 and 1.5 <= rtTail <= 3.5, f"EOF mode='same' spike broke ending tail RT60: rt={rtTail}, n={nSegs}"

    # 3. Synthetic concert hall RIR (RT60=1.8s, hfDamp=0.70) convolved with staccato bursts
    sr = 44100
    rng = np.random.default_rng(12345)
    nSig = sr * 10
    dry = np.zeros(nSig, dtype=np.float64)
    # Place 3 broadband harmonic staccato notes with clear decay gaps
    for onsetSec in (0.5, 3.2, 6.0):
        i0 = int(onsetSec * sr)
        dur = int(0.08 * sr)
        tt = np.arange(dur, dtype=np.float64) / float(sr)
        burst = np.exp(-tt / 0.03) * (
            0.5 * np.sin(2.0 * np.pi * 440.0 * tt)
            + 0.35 * np.sin(2.0 * np.pi * 880.0 * tt)
            + 0.35 * np.sin(2.0 * np.pi * 2200.0 * tt)
            + 0.25 * np.sin(2.0 * np.pi * 3600.0 * tt)
        )
        dry[i0 : i0 + dur] += burst

    # True dual-band RIR with RT60_lo=1.8s, RT60_hi=1.26s (hfDamp=0.70)
    nRir = int(2.6 * sr)
    tR = np.arange(nRir, dtype=np.float64) / float(sr)
    noise = rng.standard_normal(nRir)
    from scipy.signal import butter, fftconvolve, sosfiltfilt
    cut = 1500.0 / (0.5 * sr)
    tailLo = sosfiltfilt(butter(2, cut, btype="lowpass", output="sos"), noise) * np.exp(-6.907755 * tR / 1.80)
    tailHi = sosfiltfilt(butter(2, cut, btype="highpass", output="sos"), noise) * np.exp(-6.907755 * tR / 1.26)
    diff = tailLo + tailHi
    diff /= float(np.sqrt(np.sum(diff**2)) + 1e-12)
    rirTrue = np.zeros(nRir, dtype=np.float64)
    rirTrue[0] = 0.55
    rirTrue += 0.85 * diff
    wet = fftconvolve(dry, rirTrue, mode="full")[:nSig].astype(np.float32)

    with patch("engine.spectral.CQTNMF.estimateAudioTuningBins", return_value=0.0):
        prof = estimateHallAcoustics(wet, sampleRate=sr)
    assert 1.35 <= prof.rt60Sec <= 2.25, f"RT60=1.80s severely underestimated/misestimated: {prof.rt60Sec}s"
    assert prof.hfDampingRatio < 0.95, f"HF inversion (estHi >= estLo): hfDampingRatio={prof.hfDampingRatio}"


def test_fx24_2_hall_convolution_no_mode_same_stereo_2d_and_max_rir_guard() -> None:
    """FX24.2: Zero mode='same' in HallReverb, synthesizeHallRir validates maxRirSec/sr, applyHallConvolution handles 2D stereo."""
    srcText = Path(hr.__file__).read_text(encoding="utf-8")
    assert 'mode="same"' not in srcText and "mode='same'" not in srcText, "mode='same' still present in HallReverb.py"

    prof = HallAcousticProfile(rt60Sec=1.6, wetDryRatio=0.35, hfDampingRatio=0.70, preDelayMs=20.0)
    with pytest.raises(ValueError):
        hr.synthesizeHallRir(prof, sampleRate=44100, maxRirSec=0.0)
    with pytest.raises(ValueError):
        hr.synthesizeHallRir(prof, sampleRate=44100, maxRirSec=-1.0)
    with pytest.raises(ValueError):
        hr.synthesizeHallRir(prof, sampleRate=0, maxRirSec=2.0)

    sr = 44100
    mono = _makeDetunedDecayAudio(sr=sr, durationSec=1.0, freqHz=440.0)
    stereoCN = np.stack([mono, mono], axis=0)
    stereoNC = np.stack([mono, mono], axis=1)

    wetMono = hr.applyHallConvolution(mono, prof, sampleRate=sr)
    wetCN = hr.applyHallConvolution(stereoCN, prof, sampleRate=sr)
    wetNC = hr.applyHallConvolution(stereoNC, prof, sampleRate=sr)
    assert wetMono.shape == mono.shape and np.all(np.isfinite(wetMono))
    assert wetCN.shape == mono.shape and np.allclose(wetCN, wetMono, atol=1e-5)
    assert wetNC.shape == mono.shape and np.allclose(wetNC, wetMono, atol=1e-5)

    badNan = mono.copy()
    badNan[10] = np.nan
    with pytest.raises(ValueError):
        hr.applyHallConvolution(badNan, prof, sampleRate=sr)


def test_fx24_3_causal_dereverb_stability_and_cqt_residual_weights_nan() -> None:
    """FX24.3: applyCausalHallDereverb handles 2D/short/silent cleanly; computeHallMatchedCqtResidual uses linear weights & guards silent/NaN."""
    sr = 44100
    prof = HallAcousticProfile(rt60Sec=2.0, wetDryRatio=0.40, hfDampingRatio=0.70, hallClass="concert_hall")

    # 1. applyCausalHallDereverb on short, silent, mono, and 2D stereo
    shortSig = np.zeros(512, dtype=np.float32)
    assert hr.applyCausalHallDereverb(shortSig, prof, sampleRate=sr).shape == (512,)

    silentSig = np.zeros(sr, dtype=np.float32)
    outSil = hr.applyCausalHallDereverb(silentSig, prof, sampleRate=sr)
    assert outSil.shape == (sr,) and np.all(np.isfinite(outSil))

    mono = _makeDetunedDecayAudio(sr=sr, durationSec=1.5, freqHz=440.0)
    stereoCN = np.stack([mono, mono], axis=0)
    outMono = hr.applyCausalHallDereverb(mono, prof, sampleRate=sr)
    outStereo = hr.applyCausalHallDereverb(stereoCN, prof, sampleRate=sr)
    assert outMono.shape == mono.shape and np.all(np.isfinite(outMono))
    assert outStereo.shape == mono.shape and np.allclose(outStereo, outMono, atol=1e-5)

    # 2. computeHallMatchedCqtResidual: silent liveAudio + loud dryRenderAudio must NOT return 0.0
    ccfg = CQTConfig(sampleRate=sr)
    resSilent, _, _ = hr.computeHallMatchedCqtResidual(silentSig, mono, prof, ccfg)
    assert resSilent >= 0.5, f"Silent bar with loud hallucinated render got residual={resSilent}"

    # NaN in liveAudio fails loud ValueError
    nanAudio = mono.copy()
    nanAudio[5] = np.nan
    with pytest.raises(ValueError):
        hr.computeHallMatchedCqtResidual(nanAudio, mono, prof, ccfg)

    # GHP-22: sqrt(codecWeights) applies w_f as L2 squared-energy weight in ||sqrt(w)*V||_2^2:
    # vLive = [[1.0], [1.0]], vDry = [[1.0], [0.0]], vWet = [[1.0], [0.0]], w = [1.0, 0.25]
    # sqrt(w) -> vLive_w = [1.0, 0.50], err = 0.50 / sqrt(1 + 0.25) = 0.44721
    vLiveMock = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    vSynMock = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    with (
        patch("engine.ingress.HallReverb.applyHallConvolution", return_value=mono),
        patch(
            "engine.spectral.CQTNMF.computePhaseInvariantCqt",
            side_effect=[vLiveMock, vSynMock, vSynMock],
        ),
    ):
        resW, _, _ = hr.computeHallMatchedCqtResidual(
            mono, mono, prof, ccfg, codecWeights=np.array([1.0, 0.25], dtype=np.float64),
        )
    expectedSqrt = float(np.sqrt(0.25) / np.sqrt(1.0 + 0.25))
    assert abs(resW - expectedSqrt) < 0.01, f"Expected sqrt(w) codecWeights residual ~{expectedSqrt:.4f}, got {resW:.4f}"


def test_rf5_r5_06_bandpass_rejects_inverted_nan_nonpositive_and_2d() -> None:
    """[RF5/R5-06] _bandpassRmsDb fails loud on fLo>=fHi, fLo<=0, NaN/Inf bounds, and direct 2D stereo."""
    mono = np.zeros(4096, dtype=np.float32)
    for badLo, badHi in ((2000.0, 500.0), (0.0, 1400.0), (-50.0, 1400.0), (float("nan"), 1400.0), (150.0, float("inf"))):
        with pytest.raises(ValueError):
            _bandpassRmsDb(mono, 44100, badLo, badHi)

    stereo2d = np.zeros((2, 4096), dtype=np.float32)
    with pytest.raises(ValueError, match="1D"):
        _bandpassRmsDb(stereo2d, 44100, 150.0, 1400.0)


def test_rf5_r5_07_tuning_bins_high_bpo_and_estimate_cc_under_12() -> None:
    """[RF5/R5-07] HallAcousticProfile accepts bpo=360 tuningBins=+15.0 and estimateHallAcoustics has CC <= 12."""
    prof = HallAcousticProfile(tuningBins=15.0, tuningCents=50.0, referenceA4Hz=452.89)
    assert prof.tuningBins == pytest.approx(15.0)

    src = Path(hr.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "estimateHallAcoustics")
    cc = 1
    for node in ast.walk(fn):
        if isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.IfExp, ast.Assert)):
            cc += 1
        elif isinstance(node, ast.BoolOp):
            cc += len(node.values) - 1
    assert cc <= 12, f"estimateHallAcoustics McCabe CC too high: {cc} > 12"


def test_rf5_r5_08_dry_studio_020s_and_large_hall_280s_rt60() -> None:
    """[RF5/R5-08] Accurate RT60 on dry studio 0.20s (no 0.95s fallback) and large hall 2.80s (no -39.8% HF drop)."""
    sr = 44100
    from scipy.signal import butter, fftconvolve, sosfiltfilt

    def _synthRoom(trueRt: float, hfDamp: float, wetRatio: float, durSec: float) -> np.ndarray:
        rng = np.random.default_rng(2026)
        nSig = int(sr * durSec)
        dry = np.zeros(nSig, dtype=np.float64)
        for onsetSec in (0.5, 4.5, 8.5):
            i0 = int(onsetSec * sr)
            dur = int(0.05 * sr)
            tt = np.arange(dur, dtype=np.float64) / float(sr)
            dry[i0 : i0 + dur] = np.exp(-tt / 0.015) * (
                0.5 * np.sin(2.0 * np.pi * 440.0 * tt)
                + 0.35 * np.sin(2.0 * np.pi * 2200.0 * tt)
                + 0.25 * np.sin(2.0 * np.pi * 3600.0 * tt)
            )
        nRir = int(max(1.2, trueRt * 1.5) * sr)
        tR = np.arange(nRir, dtype=np.float64) / float(sr)
        noise = rng.standard_normal(nRir)
        cut = 1500.0 / (0.5 * sr)
        tLo = sosfiltfilt(butter(2, cut, btype="lowpass", output="sos"), noise) * np.exp(-6.907755 * tR / trueRt)
        tHi = sosfiltfilt(butter(2, cut, btype="highpass", output="sos"), noise) * np.exp(-6.907755 * tR / (trueRt * hfDamp))
        diff = tLo + tHi
        diff /= float(np.sqrt(np.sum(diff * diff)) + 1e-12)
        rir = np.zeros(nRir, dtype=np.float64)
        rir[0] = 1.0 - 0.5 * wetRatio
        rir += wetRatio * diff
        return fftconvolve(dry, rir, mode="full")[:nSig].astype(np.float32)

    # 1. Dry studio 0.20s (hi=0.14s) must NOT fall back to 0.95s on low OR high band (no hfDamp=1.000 fallback)
    wetDry = _synthRoom(0.20, hfDamp=0.70, wetRatio=0.25, durSec=12.0)
    with patch("engine.spectral.CQTNMF.estimateAudioTuningBins", return_value=0.0):
        profDry = estimateHallAcoustics(wetDry, sampleRate=sr)
    assert profDry.decaySegmentsUsed >= 4 and 0.13 <= profDry.rt60Sec <= 0.30, f"Dry 0.20s misestimated: {profDry}"
    assert profDry.hallClass == "dry_studio"
    assert profDry.hfDampingRatio < 0.95, f"Dry 0.20s HF fell back to 0.95s: {profDry}"

    # 2. Fast dry T20 envelope (RT60=0.14s, 26 dB drop over ~6 frames) must NOT fall back to 0.95s
    frameSec = 512.0 / 44100.0
    fastEnv = np.concatenate([
        np.full(10, -55.0, dtype=np.float64),
        -10.0 - 420.0 * np.arange(8, dtype=np.float64) * frameSec,
        np.full(20, -55.0, dtype=np.float64),
    ])
    rtFast, nFast = hr._estimateBandRt60FromDecays(fastEnv, frameSec, noiseFloorDb=-55.0)
    assert nFast >= 1 and 0.10 <= rtFast <= 0.22, f"Fast dry decay hit 0.95s fallback: rt={rtFast}, n={nFast}"

    # 3. Large hall 2.80s (hfDamp=0.70 -> hi=1.96s) + 3.5s cathedral envelope (> old 2.6s maxFrames cap)
    wetBig = _synthRoom(2.80, hfDamp=0.70, wetRatio=0.80, durSec=15.0)
    with patch("engine.spectral.CQTNMF.estimateAudioTuningBins", return_value=0.0):
        profBig = estimateHallAcoustics(wetBig, sampleRate=sr)
    assert 2.20 <= profBig.rt60Sec <= 3.40, f"Large hall 2.80s misestimated: {profBig}"
    assert 0.55 <= profBig.hfDampingRatio <= 0.92, f"Large hall HF misestimated: {profBig}"

    nCat = int(round(3.6 / frameSec))
    catEnv = np.concatenate([
        np.full(15, -70.0, dtype=np.float64),
        -5.0 - (60.0 / 3.5) * np.arange(nCat, dtype=np.float64) * frameSec,
        np.full(15, -70.0, dtype=np.float64),
    ])
    rtCat, nCatSegs = hr._estimateBandRt60FromDecays(catEnv, frameSec, noiseFloorDb=-70.0)
    assert nCatSegs >= 1 and 3.0 <= rtCat <= 4.0, f"Large hall tail truncated by 2.6s cap: rt={rtCat}, n={nCatSegs}"


def test_rf5_r5_09_dereverb_nan_minrt60_and_cqt_residual_bad_codec_weights() -> None:
    """[RF5/R5-09] applyCausalHallDereverb rejects non-finite minRt60Sec; computeHallMatchedCqtResidual validates codecWeights."""
    sr = 44100
    mono = _makeDetunedDecayAudio(sr=sr, durationSec=1.5, freqHz=440.0)
    prof = HallAcousticProfile(rt60Sec=2.0, wetDryRatio=0.40, hfDampingRatio=0.70, hallClass="concert_hall")

    for badMin in (float("nan"), float("inf"), float("-inf"), -0.5):
        with pytest.raises(ValueError, match="minRt60Sec"):
            hr.applyCausalHallDereverb(mono, prof, sampleRate=sr, minRt60Sec=badMin)

    ccfg = CQTConfig(sampleRate=sr)
    vMock = np.ones((8, 4), dtype=np.float64)
    with (
        patch("engine.ingress.HallReverb.applyHallConvolution", return_value=mono),
        patch("engine.spectral.CQTNMF.computePhaseInvariantCqt", return_value=vMock),
    ):
        with pytest.raises(ValueError, match="codecWeights"):
            hr.computeHallMatchedCqtResidual(mono, mono, prof, ccfg, codecWeights=np.ones(3, dtype=np.float64))
        badW = np.ones(8, dtype=np.float64)
        badW[2] = float("nan")
        with pytest.raises(ValueError, match="finite|codecWeights"):
            hr.computeHallMatchedCqtResidual(mono, mono, prof, ccfg, codecWeights=badW)


def test_ghp21_ghp22_concert_hall_reattack_p38_piano_blend_tau016_and_sqrt_weights() -> None:
    """[GHP-21 & GHP-22] +3.0 dB re-attack, 0.14s primary + p38, rtLo>1.8 piano blend, tau=0.16*RT60, sqrt(w)."""
    frameSec = 512.0 / 44100.0
    envReattack = np.array([-10.0, -14.0, -18.0, -22.0, -18.5, -24.0, -28.0], dtype=np.float64)
    stopIdx, _ = hr._traceReleaseTail(envReattack, 0, maxFrames=50, noiseFloorDb=-65.0)
    assert stopIdx == 4, f"Expected stop on +3.5 dB re-attack at idx 4, got {stopIdx}"

    seg12 = -10.0 - (60.0 / 1.2) * np.arange(35, dtype=np.float64) * frameSec
    seg28 = -10.0 - (60.0 / 2.8) * np.arange(65, dtype=np.float64) * frameSec
    gap = np.full(12, -65.0, dtype=np.float64)
    mixEnv = np.concatenate([gap, seg12, gap, seg12, gap, seg28, gap, seg28, gap])
    rtMix, nMix = hr._estimateBandRt60FromDecays(mixEnv, frameSec, noiseFloorDb=-65.0)
    assert nMix >= 4 and rtMix < 1.65, f"Expected p38 (<1.65s) instead of median (~2.0s), got {rtMix}s"

    sr = 44100
    sig = _makeDetunedDecayAudio(sr=sr, durationSec=2.0, freqHz=440.0)
    with (
        patch("engine.spectral.CQTNMF.estimateAudioTuningBins", return_value=0.0),
        patch(
            "engine.ingress.HallReverb._estimateBandRt60FromDecays",
            side_effect=[(2.0, 4), (1.4, 4), (2.1, 3), (2.0, 4), (1.5, 4), (1.2, 3)],
        ),
    ):
        profBlend = estimateHallAcoustics(sig, sampleRate=sr)
    assert profBlend.rt60Sec == pytest.approx(1.70, abs=0.01), f"Piano blend inactive at rtLo=2.0/rtHi=1.4: {profBlend.rt60Sec}"

    srD = 44100
    tD = np.arange(int(1.2 * srD), dtype=np.float64) / float(srD)
    yRev = (0.4 * np.exp(-tD / 0.35) * np.sin(2.0 * np.pi * 440.0 * tD)).astype(np.float32)
    prof20 = HallAcousticProfile(rt60Sec=2.0, wetDryRatio=0.40, hfDampingRatio=0.70, hallClass="concert_hall")
    outDerev = hr.applyCausalHallDereverb(yRev, prof20, sampleRate=srD)
    assert "13.8155" in Path(hr.__file__).read_text(encoding="utf-8") and np.all(np.isfinite(outDerev))

    ccfg = CQTConfig(sampleRate=sr)
    vLiveMock = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    vSynMock = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    with (
        patch("engine.ingress.HallReverb.applyHallConvolution", return_value=sig),
        patch("engine.spectral.CQTNMF.computePhaseInvariantCqt", side_effect=[vLiveMock, vSynMock, vSynMock]),
    ):
        resSqrt, _, _ = hr.computeHallMatchedCqtResidual(
            sig, sig, prof20, ccfg, codecWeights=np.array([1.0, 0.25], dtype=np.float64),
        )
    expectedSqrt = float(np.sqrt(0.25) / np.sqrt(1.0 + 0.25))
    assert abs(resSqrt - expectedSqrt) < 0.01, f"Expected sqrt(w) residual ~{expectedSqrt:.4f}, got {resSqrt:.4f}"

