from __future__ import annotations

import ast
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.signal import butter, fftconvolve, sosfiltfilt

from engine.Config import CQTConfig
from engine.dna.DNASolver import SongDNAProfile, _computeBarSoftAlpha, summarizeSoftDna
from engine.ingress import HallReverb as hr
from engine.ingress.HallReverb import HallAcousticProfile, applyCausalHallDereverb, estimateHallAcoustics
from engine.Schema import NoteEvent
from engine.SchemaBase import SoftDnaSummary
from engine.spectral.GaussNewtonSolver import _causalHallTail, _fastProjectGraphBasis
from engine.spectral.HotSpectralDB import MIDI_MIN_88, buildHotSpectralDb
from engine.synthesis.BusPhysics import _hallDecayPerBin


def _synthRoomAudio(sr: int, trueRt: float, hfDamp: float, wetRatio: float, durSec: float = 10.0) -> np.ndarray:
    rng = np.random.default_rng(4242)
    nSig = int(sr * durSec)
    dry = np.zeros(nSig, dtype=np.float64)
    for onsetSec in (0.5, 4.0, 7.5):
        i0 = int(onsetSec * sr)
        dur = int(0.045 * sr)
        tt = np.arange(dur, dtype=np.float64) / float(sr)
        dry[i0 : i0 + dur] = np.exp(-tt / 0.012) * (
            0.45 * np.sin(2.0 * np.pi * 180.0 * tt)
            + 0.45 * np.sin(2.0 * np.pi * 620.0 * tt)
            + 0.40 * np.sin(2.0 * np.pi * 2200.0 * tt)
            + 0.35 * np.sin(2.0 * np.pi * 5600.0 * tt)
        )
    nRir = int(max(1.0, trueRt * 1.4) * sr)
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


def test_cp4b_hall_reverb_exact_tau_power_4band_rt60_and_drr() -> None:
    src = Path(hr.__file__).read_text(encoding="utf-8")
    assert "0.16" not in src, "Legacy 2.21x tauPowerSec=rt60*0.16 bug must be replaced by rt60/ln(10^6)"
    assert "13.8155" in src, "Expected exact ln(10^6)=13.81551056 power decay constant in HallReverb.py"

    sr = 44100
    yDry = _synthRoomAudio(sr, trueRt=0.22, hfDamp=0.72, wetRatio=0.22, durSec=10.0)
    yHall = _synthRoomAudio(sr, trueRt=2.40, hfDamp=0.62, wetRatio=0.78, durSec=11.0)
    with patch("engine.spectral.CQTNMF.estimateAudioTuningBins", return_value=0.0):
        profDry = estimateHallAcoustics(yDry, sampleRate=sr)
        profHall = estimateHallAcoustics(yHall, sampleRate=sr)

    for prof in (profDry, profHall):
        assert set(prof.rt60BandsSec.keys()) == {"low", "low_mid", "high_mid", "high"}
        assert all(0.08 <= v <= 4.5 for v in prof.rt60BandsSec.values())
        assert prof.drrDb is not None and math.isfinite(prof.drrDb)
        assert prof.alreadyDereverbedFraction == pytest.approx(0.0)

    assert profHall.rt60BandsSec["high"] < profHall.rt60BandsSec["low_mid"]
    assert profDry.drrDb > profHall.drrDb + 2.5, f"Dry DRR ({profDry.drrDb}) must exceed hall DRR ({profHall.drrDb})"

    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "estimateHallAcoustics")
    cc = 1
    for node in ast.walk(fn):
        if isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.IfExp, ast.Assert)):
            cc += 1
        elif isinstance(node, ast.BoolOp):
            cc += len(node.values) - 1
    assert cc <= 12, f"estimateHallAcoustics CC={cc} exceeds strict 12 limit"

    yOut = applyCausalHallDereverb(yHall, profHall, sampleRate=sr)
    assert yOut.shape == yHall.shape and np.all(np.isfinite(yOut))


def test_cp4b_gauss_newton_015s_floor_hall_propagation_and_bus_anti_double_damping() -> None:
    fsec = 512.0 / 44100.0
    vDry = np.zeros((12, 60), dtype=np.float64)
    vDry[:, 2] = 1.0

    tailZero = _causalHallTail(vDry, fsec, rt60Sec=0.0)
    assert float(np.max(np.abs(tailZero))) == 0.0

    tailDry = _causalHallTail(vDry, fsec, rt60Sec=0.20)
    peakDry = float(np.max(tailDry[0, 3:8]))
    lateDry = float(tailDry[0, 2 + int(round(0.20 / fsec))])
    dropDb = 20.0 * math.log10((peakDry + 1e-12) / (lateDry + 1e-12))
    assert dropDb >= 40.0, f"Dry 0.20s tail decayed only {dropDb:.1f} dB at t=0.20s (old 0.15s clamp still active!)"

    ccfg = CQTConfig(sampleRate=44100, hopLength=512, binsPerOctave=12, fminMidi=60)
    wS = np.eye(12, dtype=np.float64)
    wT = np.zeros((12, 12), dtype=np.float64)
    keys = [("piano_rh", 60 + i) for i in range(12)]
    notes = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.20, velocity=88)]
    vObs = np.zeros((12, 120), dtype=np.float64)

    _, vWetDry = _fastProjectGraphBasis(notes, vObs, wS, wT, keys, ccfg, hallProfile={"rt60_sec": 0.20})
    _, vWetHall = _fastProjectGraphBasis(notes, vObs, wS, wT, keys, ccfg, hallProfile={"rt60_sec": 2.40})
    lateIdx = int(round(0.75 / fsec))
    assert float(vWetHall[0, lateIdx]) > 3.0 * float(vWetDry[0, lateIdx]) + 1e-6

    gFull, _ = _hallDecayPerBin(12, fsec, rt60Sec=2.0, hfDampingRatio=0.70, alreadyDereverbedFraction=0.0)
    gHalf, _ = _hallDecayPerBin(12, fsec, rt60Sec=2.0, hfDampingRatio=0.70, alreadyDereverbedFraction=0.5)
    gZero, _ = _hallDecayPerBin(12, fsec, rt60Sec=2.0, hfDampingRatio=0.70, alreadyDereverbedFraction=1.0)
    assert float(np.mean(gHalf)) < float(np.mean(gFull))
    assert float(np.max(gZero)) == 0.0


def test_cp4b_hot_spectral_db_pitch_steady_mag_h1_gabor_bass_isolation() -> None:
    sr = 44100
    t = np.arange(int(2.0 * sr), dtype=np.float64) / float(sr)
    env = np.where(t >= 0.40, 1.0 - np.exp(-np.maximum(0.0, t - 0.40) / 0.008), 0.0)
    sig = (0.5 * env * np.sin(2.0 * np.pi * 55.0 * t)).astype(np.float32)
    ccfg = CQTConfig(sampleRate=sr)
    hotDb = buildHotSpectralDb(audio=sig, cqtCfg=ccfg)

    assert hotDb.pitchSteadyMagH1 is not None
    assert hotDb.pitchSteadyMagH1.shape == hotDb.pitchMagH1.shape
    assert hotDb.pitchSteadyMagH1.dtype == np.float32

    a1Idx = 33 - MIDI_MIN_88
    bb1Idx = 34 - MIDI_MIN_88
    mMid = int(round(1.20 / hotDb.microFrameDurationSec))
    isoDb = 20.0 * math.log10((float(hotDb.pitchSteadyMagH1[a1Idx, mMid]) + 1e-8) / (float(hotDb.pitchSteadyMagH1[bb1Idx, mMid]) + 1e-8))
    assert isoDb >= 20.0, f"Expected >=20 dB CQT bass isolation on A1 vs Bb1, got {isoDb:.1f} dB"

    mPre = int(round(0.20 / hotDb.microFrameDurationSec))
    mPost = int(round(0.45 / hotDb.microFrameDurationSec))
    atkJumpDb = 20.0 * math.log10((float(hotDb.pitchMagH1[a1Idx, mPost]) + 1e-8) / (float(hotDb.pitchMagH1[a1Idx, mPre]) + 1e-8))
    assert atkJumpDb >= 14.0, f"GHP-25 violated: STFT bass attack jump degraded to {atkJumpDb:.1f} dB"

    c4Idx = 60 - MIDI_MIN_88
    assert np.allclose(hotDb.pitchSteadyMagH1[c4Idx], hotDb.pitchMagH1[c4Idx])


def test_cp4b_damper_offset_refiner_trichord_beating_immune() -> None:
    from engine.spectral.DamperOffsetRefiner import detectDamperDropKinkSec

    sr = 44100
    durSec = 1.60
    t = np.arange(int(durSec * sr), dtype=np.float64) / float(sr)
    f0 = 261.6256
    tOn = 0.10
    tDamper = 0.90
    active = t >= tOn
    dt = np.maximum(0.0, t - tOn)

    baseEnv = np.where(active, (1.0 - np.exp(-dt / 0.008)) * np.exp(-dt / 2.2), 0.0)
    damperEnv = np.where(t <= tDamper, 1.0, np.exp(-(t - tDamper) / 0.014))
    hallEnv = np.where(t <= tDamper, 0.0, 0.04 * np.exp(-(t - tDamper) / 0.35))
    env = baseEnv * np.maximum(damperEnv, hallEnv)

    # H1 has a severe destructive trichord beat null near t=0.45s (beat period ~0.70s),
    # while H2 and H3 have phase-incoherent beating -> H1+H2+H3 sum stays smooth until tDamper!
    h1Beat = 0.55 + 0.45 * np.cos(2.0 * np.pi * (t - 0.10) / 0.70)
    h1Sig = (0.50 * env * np.maximum(0.08, h1Beat)) * np.sin(2.0 * np.pi * f0 * t)
    h2Sig = (0.35 * env) * np.sin(2.0 * np.pi * (2.0 * f0) * t + 1.1)
    h3Sig = (0.25 * env) * np.sin(2.0 * np.pi * (3.0 * f0) * t + 2.3)
    audio = (h1Sig + h2Sig + h3Sig).astype(np.float32)

    hotDb = buildHotSpectralDb(audio=audio, cqtCfg=CQTConfig(sampleRate=sr))
    kinkSec = detectDamperDropKinkSec(
        midiPitch=60,
        onsetSec=tOn,
        offsetSec=1.45,
        hotDb=hotDb,
        hallRt60Sec=1.5,
        underSustain=False,
    )
    assert kinkSec is not None, "Expected real felt damper drop at t=0.90s to be detected"
    assert abs(kinkSec - tDamper) <= 0.07, f"Damper kink {kinkSec:.3f}s drifted from true {tDamper:.3f}s (or chopped trichord dip!)"

    # Pedaled note & undamped high treble (> F#6 / MIDI 89) must NOT be chopped
    assert detectDamperDropKinkSec(60, tOn, 1.45, hotDb, hallRt60Sec=1.5, underSustain=True) is None
    assert detectDamperDropKinkSec(96, tOn, 1.45, hotDb, hallRt60Sec=1.5, underSustain=False) is None


def test_cp4b_dna_nscale_large_corpus_and_soft_dna_style_affinities() -> None:
    rawKde = {"chopin": 0.90, "bach": 0.10}
    styles = ["bach", "chopin"]

    beta2k, _, _ = _computeBarSoftAlpha(0.145, rawKde, styles, timeSigNum=4, totalNodes=2000, timeSigDen=4)
    beta28k, _, _ = _computeBarSoftAlpha(0.145, rawKde, styles, timeSigNum=4, totalNodes=28174, timeSigDen=4)
    assert beta28k < beta2k - 0.05, f"nScale failed to tighten on 28k corpus: beta2k={beta2k}, beta28k={beta28k}"

    betaHuge, _, _ = _computeBarSoftAlpha(0.145, rawKde, styles, timeSigNum=4, totalNodes=500000, timeSigDen=4)
    assert betaHuge == pytest.approx(beta28k, abs=1e-4), "Expected nScale lower clamp at 0.75 to stabilize huge corpora"

    prof = SongDNAProfile(
        pieceId="test_aff",
        dominantStyle="chopin",
        composerAffinity={"chopin": 0.72, "liszt": 0.18, "bach": 0.10},
        alphaBar=0.64,
        chromaticTolerance=0.54,
        barAlphas={1: 0.64},
    )
    summary = summarizeSoftDna(prof)
    assert isinstance(summary, SoftDnaSummary)
    assert summary.styleAffinities == {"chopin": 0.72, "liszt": 0.18, "bach": 0.10}
    assert sum(summary.styleAffinities.values()) == pytest.approx(1.0, abs=1e-4)
