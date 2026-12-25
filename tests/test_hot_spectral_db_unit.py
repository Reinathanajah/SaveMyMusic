from __future__ import annotations

import math

import librosa
import numpy as np
import pytest

from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.spectral.HotSpectralDB import (
    MICRO_HOP_LENGTH,
    MIDI_MIN_88,
    buildHotSpectralDb,
)


def _stepSine(midi: int, durSec: float = 2.0, onsetSec: float = 0.5, amp: float = 0.3, sr: int = 44100) -> np.ndarray:
    t = np.arange(int(sr * durSec), dtype=np.float64) / float(sr)
    env = np.where(t >= onsetSec, 1.0, 0.0)
    return (amp * env * np.sin(2.0 * np.pi * float(librosa.midi_to_hz(midi)) * t)).astype(np.float32)


def test_fx55_midi77_vs_midi78_coherent_gain_h1_and_flux_parity() -> None:
    """[FX55.1] Equal-amplitude MIDI 77 (F5) vs MIDI 78 (F#5) must agree within +-0.5 dB in H1 and attack flux."""
    ccfg = CQTConfig()
    db77 = buildHotSpectralDb(_stepSine(77), ccfg)
    db78 = buildHotSpectralDb(_stepSine(78), ccfg)

    p77, p78 = 77 - MIDI_MIN_88, 78 - MIDI_MIN_88
    h1_77 = float(np.median(db77.pitchMagH1[p77, 130:300]))
    h1_78 = float(np.median(db78.pitchMagH1[p78, 130:300]))
    h1DiffDb = 20.0 * math.log10((h1_77 + 1e-12) / (h1_78 + 1e-12))
    assert abs(h1DiffDb) <= 0.5, f"MIDI 77/78 H1 amplitude step = {h1DiffDb:+.2f} dB (h1_77={h1_77:.4f}, h1_78={h1_78:.4f})"

    flMax77, flMax78 = float(np.max(db77.pitchAttackFlux[p77])), float(np.max(db78.pitchAttackFlux[p78]))
    flSum77, flSum78 = float(np.sum(db77.pitchAttackFlux[p77])), float(np.sum(db78.pitchAttackFlux[p78]))
    flL2_77, flL2_78 = float(np.linalg.norm(db77.pitchAttackFlux[p77])), float(np.linalg.norm(db78.pitchAttackFlux[p78]))
    assert abs(20.0 * math.log10((flMax77 + 1e-12) / (flMax78 + 1e-12))) <= 0.5
    assert abs(20.0 * math.log10((flSum77 + 1e-12) / (flSum78 + 1e-12))) <= 0.5
    assert abs(20.0 * math.log10((flL2_77 + 1e-12) / (flL2_78 + 1e-12))) <= 0.5


def test_fx55_bass_register_a0_vs_asharp0_semitone_separation() -> None:
    """[FX55.2 + GHP-25] Adjacent bass semitones A0 vs A#0 separate in CQT pitchSnrDb while STFT preserves crisp bass attack."""
    ccfg = CQTConfig()
    yA0 = _stepSine(21, durSec=3.0, onsetSec=0.2)
    yAs0 = _stepSine(22, durSec=3.0, onsetSec=0.2)

    dbA0 = buildHotSpectralDb(yA0, ccfg)
    dbAs0 = buildHotSpectralDb(yAs0, ccfg)

    sl = slice(180, 420)
    assert float(np.median(dbA0.pitchSnrDb[0, sl])) >= 15.0
    assert float(np.median(dbA0.pitchSnrDb[0, sl])) > float(np.median(dbA0.pitchSnrDb[1, sl])) + 10.0
    assert float(np.median(dbAs0.pitchSnrDb[1, sl])) >= 15.0
    assert float(np.median(dbAs0.pitchSnrDb[1, sl])) > float(np.median(dbAs0.pitchSnrDb[0, sl])) + 10.0

    dbA2 = buildHotSpectralDb(_stepSine(45, durSec=2.5, onsetSec=1.0, amp=0.35), ccfg)
    assert dbA2.pitchAttackJumpDb(45, 1.0) >= 12.0


def test_fx55_h2_railsback_per_frame_no_30s_chunk_seam_and_nyquist_guard() -> None:
    """[FX55.3] >35s audio must not suffer 30s-chunk min/max H2 smear or seam jump, and H2>Nyquist must be 0."""
    sr = 44100
    durSec = 36.0
    t = np.arange(int(sr * durSec), dtype=np.float64) / float(sr)
    f440 = 440.0
    # Steady A4 (440 Hz) + weak H2 (880 Hz, amp=0.05), plus a 1s sharp transient at t=5..6s (chunk 0 only)
    # and a steady distractor at 945 Hz (~2.07 * 450 Hz) that chunk-wide max(h2Hi) erroneously sucks into all of chunk 0.
    y = 0.25 * np.sin(2.0 * np.pi * f440 * t) + 0.05 * np.sin(2.0 * np.pi * 880.0 * t)
    y += 0.30 * np.sin(2.0 * np.pi * 945.0 * t)
    transientMask = (t >= 5.0) & (t <= 6.0)
    y[transientMask] += 0.50 * np.sin(2.0 * np.pi * 450.0 * t[transientMask])

    ccfg = CQTConfig()
    db = buildHotSpectralDb(y.astype(np.float32), ccfg)
    pA4 = 69 - MIDI_MIN_88
    fps = float(sr) / float(MICRO_HOP_LENGTH)
    h2BeforeSeam = float(np.median(db.pitchMagH2[pA4, int(27.0 * fps) : int(29.5 * fps)]))
    h2AfterSeam = float(np.median(db.pitchMagH2[pA4, int(30.5 * fps) : int(33.0 * fps)]))
    seamDiffDb = 20.0 * math.log10((h2BeforeSeam + 1e-9) / (h2AfterSeam + 1e-9))
    assert abs(seamDiffDb) <= 0.5, f"30s chunk seam artifact in pitchMagH2: before={h2BeforeSeam:.4f}, after={h2AfterSeam:.4f}"
    # Must track actual 880 Hz (amp ~0.05), NOT the 945 Hz distractor (amp 0.30)!
    assert h2BeforeSeam < 0.12, f"pitchMagH2 was polluted by 945 Hz distractor via 30s chunk min/max: {h2BeforeSeam:.4f}"

    # Nyquist guard: at sr=16000, MIDI 108 (4186 Hz) has 2*f1 = 8372 Hz > 8000 Hz Nyquist -> H2 must be 0.0
    srLow = 16000
    tLow = np.arange(srLow, dtype=np.float64) / float(srLow)
    yLow = (0.3 * np.sin(2.0 * np.pi * 4186.01 * tLow) + 0.4 * np.cos(np.pi * np.arange(srLow))).astype(np.float32)
    cfgLow = CQTConfig(sampleRate=srLow, fminMidi=21, fmaxMidi=108, binsPerOctave=36)
    dbLow = buildHotSpectralDb(yLow, cfgLow)
    assert float(np.max(dbLow.pitchMagH2[108 - MIDI_MIN_88])) == 0.0


def test_fx55_vobs_precomputed_validation_and_short_audio_guards() -> None:
    """[FX55.3] Validate vObsPrecomputed shape/finiteness/tuning against cqtCfg and handle short/bad audio safely."""
    ccfg = CQTConfig()
    y = _stepSine(69, durSec=1.0, onsetSec=0.1)
    hall = HallAcousticProfile(tuningBins=0.75)
    vGood = computePhaseInvariantCqt(y, ccfg, tuning=0.75).astype(np.float32)

    dbValid = buildHotSpectralDb(y, ccfg, hallProfile=hall, vObsPrecomputed=vGood, vObsTuningBins=0.75)
    assert dbValid.vCqt.shape == vGood.shape and dbValid.vCqt.dtype == np.float32
    assert dbValid.microHopLength == MICRO_HOP_LENGTH == 256

    # Wrong frequency bins
    with pytest.raises(ValueError, match="nBins|shape"):
        buildHotSpectralDb(y, ccfg, vObsPrecomputed=np.zeros((252, vGood.shape[1]), dtype=np.float32))

    # Wrong frame count
    with pytest.raises(ValueError, match="frame|shape"):
        buildHotSpectralDb(y, ccfg, vObsPrecomputed=np.zeros((ccfg.nBins, 3), dtype=np.float32))

    # Non-finite vObsPrecomputed
    vBadNan = vGood.copy()
    vBadNan[10, 10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        buildHotSpectralDb(y, ccfg, vObsPrecomputed=vBadNan)

    # Tuning mismatch on vObsPrecomputed
    with pytest.raises(ValueError, match="tuning"):
        buildHotSpectralDb(y, ccfg, hallProfile=hall, vObsPrecomputed=vGood, vObsTuningBins=0.0)

    # Non-finite audio rejected loudly
    yNan = y.copy()
    yNan[100] = np.nan
    with pytest.raises(ValueError, match="finite"):
        buildHotSpectralDb(yNan, ccfg)

    # Short audio (< 4096 samples) succeeds cleanly in float32 with hop=256
    yShort = y[:1024]
    dbShort = buildHotSpectralDb(yShort, ccfg)
    assert dbShort.microHopLength == 256 and dbShort.pitchMagH1.dtype == np.float32
    assert np.all(np.isfinite(dbShort.pitchMagH1)) and np.all(np.isfinite(dbShort.pitchMagH2))


def test_fx56_attack_jump_t0_downbeat_and_cached_p95(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX56.1] Downbeat attack at t=0.0 must be detected (>15 dB) and pitchAttackJumpDb must not call np.percentile."""
    ccfg = CQTConfig()
    yDownbeat = _stepSine(60, durSec=1.5, onsetSec=0.0, amp=0.3)
    db = buildHotSpectralDb(yDownbeat, ccfg)

    def _forbidPercentile(*args, **kwargs):
        raise AssertionError("np.percentile must not be called per-note inside pitchAttackJumpDb")

    monkeypatch.setattr(np, "percentile", _forbidPercentile)
    jumpT0 = db.pitchAttackJumpDb(60, 0.0)
    assert jumpT0 >= 15.0, f"Downbeat attack at t=0.0 was missed: {jumpT0:.2f} dB"


def test_fx56_band_masking_no_octave_double_count_and_silence_floor() -> None:
    """[FX56.3] bandMaskingRatioDb must not double-count pIdx-12 and must return -20 dB on digital silence."""
    ccfg = CQTConfig()
    db = buildHotSpectralDb(_stepSine(60, durSec=0.5, onsetSec=0.1, amp=0.1), ccfg)
    db.pitchMagH1[:, :] = 0.0
    p60, p48 = 60 - MIDI_MIN_88, 48 - MIDI_MIN_88
    db.pitchMagH1[p60, 10:40] = 1.0
    db.pitchMagH1[p48, 10:40] = 1.0
    bmr = db.bandMaskingRatioDb(60, 15 * db.microFrameDurationSec, 35 * db.microFrameDurationSec)
    assert abs(bmr - 0.0) <= 0.1, f"pIdx-12 was double-counted: expected 0.0 dB, got {bmr:+.2f} dB"

    # Digital silence window -> -20 dB (unmasked), not 0.0 dB
    db.pitchMagH1[:, :] = 0.0
    bmrSilent = db.bandMaskingRatioDb(60, 15 * db.microFrameDurationSec, 35 * db.microFrameDurationSec)
    assert bmrSilent <= -19.5, f"Silent window should be unmasked (-20 dB), got {bmrSilent:+.2f} dB"


def test_fx56_transkun_frame_to_wall_sec_continuous_at_25c_and_guards() -> None:
    """[FX56.2] transkunFrameToWallSec must be continuous across |tuningCents|=25c, non-negative, and drift-free."""
    from engine.spectral.HotSpectralDB import transkunFrameToWallSec

    t25 = transkunFrameToWallSec(75, 0, tuningCents=25.00)
    t2501 = transkunFrameToWallSec(75, 0, tuningCents=25.01)
    assert abs(t2501 - t25) < 0.05, f"Discontinuous jump at 25c boundary: {abs(t2501 - t25):.4f} s"
    assert transkunFrameToWallSec(0, 0) >= 0.0

    # Uniform multi-segment stride matching ModelTransformer.py stepSize = 345 * 1024
    expectedStep = (345 * 1024) / 44100.0
    for seg in (1, 10, 50):
        step = transkunFrameToWallSec(seg + 1, 0) - transkunFrameToWallSec(seg, 0)
        assert abs(step - expectedStep) < 1e-9

    with pytest.raises(ValueError):
        transkunFrameToWallSec(1, 0, tuningCents=float("nan"))


def test_fx56_stereo_nan_oob_midi_guards_and_chirp_rejection() -> None:
    """[FX56.3] Handle stereo (2,N), reject Inf/NaN audio & OOB midiPitch outside [21,108], and reject pi-chirp."""
    ccfg = CQTConfig()
    mono = _stepSine(69, durSec=0.6, onsetSec=0.1, amp=0.25)
    stereo = np.stack([mono, mono], axis=0)
    db = buildHotSpectralDb(stereo, ccfg)
    assert db.pitchMagH1.shape[0] == 88 and np.all(np.isfinite(db.pitchMagH1))

    yInf = mono.copy()
    yInf[50] = np.inf
    with pytest.raises(ValueError, match="finite"):
        buildHotSpectralDb(yInf, ccfg)

    for badMidi in (20, 109, -5):
        with pytest.raises(ValueError):
            db.pitchTonalMetrics(badMidi, 0.1, 0.4)
        with pytest.raises(ValueError):
            db.pitchPhaseCoherence(badMidi, 1, 10)
        with pytest.raises(ValueError):
            db.pitchAttackJumpDb(badMidi, 0.1)
        with pytest.raises(ValueError):
            db.bandMaskingRatioDb(badMidi, 0.1, 0.4)

    # Constant-rate chirp (d2 == pi) must NOT score cohS4 == 1.0
    db.pitchD2PhiS4[69 - MIDI_MIN_88, :] = np.float32(np.pi)
    cohChirp, _, _ = db.pitchTonalMetrics(69, 0.1, 0.5)
    assert cohChirp < 0.2, f"Constant-rate chirp (d2=pi) falsely scored cohS4={cohChirp:.3f}"


def test_rf2b2_12_midi65_vs_midi66_attack_flux_l2_parity() -> None:
    """[RF2B2-12] Equal-amplitude MIDI 65 vs MIDI 66 must achieve < 0.5 dB parity in H1 and attack flux L2."""
    ccfg = CQTConfig()
    db65 = buildHotSpectralDb(_stepSine(65), ccfg)
    db66 = buildHotSpectralDb(_stepSine(66), ccfg)
    p65, p66 = 65 - MIDI_MIN_88, 66 - MIDI_MIN_88

    h1_65 = float(np.median(db65.pitchMagH1[p65, 130:300]))
    h1_66 = float(np.median(db66.pitchMagH1[p66, 130:300]))
    h1DiffDb = 20.0 * math.log10((h1_65 + 1e-12) / (h1_66 + 1e-12))
    assert abs(h1DiffDb) <= 0.5, f"MIDI 65/66 H1 step = {h1DiffDb:+.2f} dB"

    flL2_65 = float(np.linalg.norm(db65.pitchAttackFlux[p65]))
    flL2_66 = float(np.linalg.norm(db66.pitchAttackFlux[p66]))
    l2DiffDb = 20.0 * math.log10((flL2_65 + 1e-12) / (flL2_66 + 1e-12))
    assert abs(l2DiffDb) <= 0.5, f"MIDI 65/66 attack flux L2 step = {l2DiffDb:+.2f} dB (65={flL2_65:.4f}, 66={flL2_66:.4f})"


def test_ghp25_bass_a1_55hz_attack_jump_sharp_stft_and_cqt_snr() -> None:
    """[GHP-25] Bass A1 (55 Hz) & E1 (41.2 Hz) keep sharp STFT-4096 attack jump (>=+14/+12 dB) while CQT gives SNR."""
    ccfg = CQTConfig()
    dbA1 = buildHotSpectralDb(_stepSine(33, durSec=2.5, onsetSec=1.0, amp=0.35), ccfg)
    jumpA1 = dbA1.pitchAttackJumpDb(33, 1.0)
    assert jumpA1 >= 14.0, f"CQT smeared bass A1 (55 Hz) attack jump to {jumpA1:+.2f} dB (expected >= +14 dB)"

    dbE1 = buildHotSpectralDb(_stepSine(28, durSec=2.5, onsetSec=1.0, amp=0.35), ccfg)
    jumpE1 = dbE1.pitchAttackJumpDb(28, 1.0)
    assert jumpE1 >= 12.0, f"CQT smeared bass E1 (41.2 Hz) attack jump to {jumpE1:+.2f} dB (expected >= +12 dB)"


def test_rf2b4_06_rf3b2_01_post_eof_and_pre_zero_return_silent_without_tail_clamping() -> None:
    """[RF2B4-06|RF3B2-01] Post-EOF and pre-zero windows must return silent/zero values, never clamp to last/first frame."""
    ccfg = CQTConfig()
    y = _stepSine(69, durSec=1.0, onsetSec=0.0, amp=0.35) + _stepSine(68, durSec=1.0, onsetSec=0.0, amp=0.35)
    db = buildHotSpectralDb(y.astype(np.float32), ccfg)
    eofSec = db.pitchMagH1.shape[1] * db.microFrameDurationSec

    for t0, t1 in ((eofSec, eofSec + 0.1), (eofSec + 3.0, eofSec + 3.2), (-0.3, 0.0), (-0.5, -0.1)):
        assert db.pitchTonalMetrics(69, t0, t1) == (0.0, 0.0, 0.0), f"Clamped pitchTonalMetrics on ({t0}, {t1})"
        assert db.frameRmsRelDb(t0, t1) == (-80.0, -40.0), f"Clamped frameRmsRelDb on ({t0}, {t1})"
        assert db.bandMaskingRatioDb(70, t0, t1) == 0.0, f"Clamped bandMaskingRatioDb on ({t0}, {t1})"



