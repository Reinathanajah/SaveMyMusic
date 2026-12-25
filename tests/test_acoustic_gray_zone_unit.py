from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from engine.coupled.AcousticGrayZoneOracle import (
    _classifyOracleChannel,
    _isVacuumVeto,
    _passesA1,
    _queryEigenDeltaDb,
    _queryTargetMagnitude,
    _queryTranskunMarginS0,
    _resolveRmsWithConservativeFallback,
    queryAcousticGrayZone,
)
from engine.coupled.StateTensor import StateTensor
from engine.spectral.HotSpectralDB import HotSpectralDB, MIDI_MIN_88


def _makeSyntheticHotDb(
    nFrames: int = 400,
    activePitches: dict[int, tuple[float, float, float]] | None = None,
    frameRmsValDb: float = -18.0,
    globalMedRmsDb: float = -20.0,
    tuningCents: float = 0.0,
) -> HotSpectralDB:
    """Build a lightweight synthetic HotSpectralDB (`pitch -> (magH1, snrDb, d2PhiRad)`)."""
    magH1 = np.zeros((88, nFrames), dtype=np.float32)
    magH2 = np.zeros((88, nFrames), dtype=np.float32)
    snrDb = np.full((88, nFrames), -10.0, dtype=np.float32)
    d2Phi = np.full((88, nFrames), math.pi, dtype=np.float32)  # cos(pi) = -1 -> clipped to cohS4 = 0.0
    for p, (mag, snr, d2) in (activePitches or {}).items():
        idx = p - MIDI_MIN_88
        magH1[idx, :] = mag
        snrDb[idx, :] = snr
        d2Phi[idx, :] = d2
    return HotSpectralDB(
        sampleRate=44100,
        hopLength=512,
        microHopLength=256,
        frameDurationSec=512.0 / 44100.0,
        microFrameDurationSec=256.0 / 44100.0,
        vCqt=np.zeros((264, nFrames // 2), dtype=np.float32),
        cqtFreqsHz=np.linspace(27.5, 4186.0, 264, dtype=np.float64),
        pitchMagH1=magH1,
        pitchMagH2=magH2,
        pitchSnrDb=snrDb,
        pitchD2PhiS4=d2Phi,
        pitchAttackFlux=np.zeros((88, nFrames), dtype=np.float32),
        transientFlux=np.zeros(nFrames, dtype=np.float32),
        tuningBins=tuningCents / 100.0,
        tuningCents=tuningCents,
        frameRmsDb=np.full(nFrames, frameRmsValDb, dtype=np.float32),
        globalMedianRmsDb=globalMedRmsDb,
    )


def test_fx143_1a_channel_a2_rejects_pure_zero_signal_hallucination(tmp_path: Path) -> None:
    """[FX143.1|FATAL] Absent pitch (obsE == 0) inside a loud chord must NEVER pass Channel A2 with positive zScore."""
    # Loud C4(60)+G4(67) chord playing, while F#5(78) has ZERO energy (magH1=0, snr=-10dB, cohS4=0) -> bmrDb == +45 dB!
    hotDb = _makeSyntheticHotDb(activePitches={60: (1.0, 25.0, 0.0), 67: (1.0, 25.0, 0.0)})
    assert hotDb.bandMaskingRatioDb(78, 1.0, 1.1) >= 40.0

    # 1. Non-piano mode (stateTensor=None): old code returned A2_masked, passesAcoustic=True, zScore=+1.75!
    resNoSt = queryAcousticGrayZone(78, 1.0, 0.10, hotDb, stateTensor=None)
    assert not resNoSt.passesAcoustic and resNoSt.zScore <= 0.0, (
        f"A2 hallucination paradox (non-piano): {resNoSt}"
    )

    # 2. Piano mode with negative S0=-9.0 and zero-energy eigenPitchEnergy: old code returned A2_masked, zScore=+1.125!
    with StateTensor.openRun("fx143_1a", scratchRoot=tmp_path) as z:
        z.transkunFrameS0 = np.full((88, 200), -9.0, dtype=np.float16)
        z.eigenPitchEnergy = np.zeros((2, 88, 200), dtype=np.float16)
        resPiano = queryAcousticGrayZone(78, 1.0, 0.10, hotDb, stateTensor=z)
    assert not resPiano.passesAcoustic and resPiano.zScore <= 0.0, (
        f"A2 hallucination paradox (piano S0=-9.0, zero obsE): {resPiano}"
    )


def test_fx143_1b_hard_transkun_rejection_s0_neg25_cannot_be_bypassed_by_a1(tmp_path: Path) -> None:
    """[FX143.1|FATAL] Hard Transkun rejection (S0 = -25.0) on an overtone must NEVER be bypassed by _passesA1 branches 2/3."""
    # Direct _passesA1 check on strong overtone features with S0 = -25.0
    assert _passesA1(-25.0, 4.0, 0.90, 18.0, 14.0) is False, "_passesA1 bypassed hard Transkun rejection S0=-25.0!"

    # End-to-end queryAcousticGrayZone check with strong H2/H3 overtone in hotDb + S0 = -25.0 in StateTensor
    hotDb = _makeSyntheticHotDb(activePitches={72: (0.8, 18.0, 0.05)})
    hotDb.pitchMagH1[72 - MIDI_MIN_88, :172] = 0.0  # Sharp attack jump right at t=1.0s (frame 172)
    with StateTensor.openRun("fx143_1b", scratchRoot=tmp_path) as z:
        z.transkunFrameS0 = np.full((88, 200), -25.0, dtype=np.float16)
        z.eigenPitchEnergy = np.ones((2, 88, 200), dtype=np.float16)
        z.eigenPitchEnergy[0, 72 - MIDI_MIN_88, :] = np.float16(4.0)
        res = queryAcousticGrayZone(72, 1.0, 0.10, hotDb, stateTensor=z)
    assert not res.passesAcoustic and res.zScore <= 0.0, f"S0=-25.0 overtone bypassed A1: {res}"

    # Branch 1 must also reject when eigenDeltaDb strongly refutes (-15 dB) even if marginS0=-3.0
    assert _passesA1(-3.0, -15.0, 0.0, -5.0, 0.0) is False


def test_fx143_2a_eigen_delta_db_guards_negative_nan_inf_and_fp16_underflow(tmp_path: Path) -> None:
    """[FX143.2|FATAL] _queryEigenDeltaDb must use 20*log10 on |CQT| mag, never crash on <=0/NaN/Inf, & guard fp16 underflow."""
    with StateTensor.openRun("fx143_2a", scratchRoot=tmp_path) as z:
        # 1. Valid |CQT| magnitude ratio 2.0 -> 20*log10(2.0) ~= +6.02 dB
        z.eigenPitchEnergy = np.ones((2, 88, 200), dtype=np.float16)
        z.eigenPitchEnergy[0, 69 - MIDI_MIN_88, :] = np.float16(2.0)
        dValid = _queryEigenDeltaDb(z, 69, 0.5, 0.08)
        assert dValid is not None and abs(dValid - 6.02) < 0.05

        # 2. Negative values must NOT crash math.log10 with ValueError
        z.eigenPitchEnergy = np.full((2, 88, 200), -2.0, dtype=np.float16)
        assert _queryEigenDeltaDb(z, 69, 0.5, 0.08) is None

        # 3. NaN / Inf values must return None (never leak NaN)
        z.eigenPitchEnergy = np.full((2, 88, 200), np.nan, dtype=np.float16)
        assert _queryEigenDeltaDb(z, 69, 0.5, 0.08) is None
        z.eigenPitchEnergy = np.full((2, 88, 200), np.inf, dtype=np.float16)
        assert _queryEigenDeltaDb(z, 69, 0.5, 0.08) is None

        # 4. float16 underflow / zero-signal (obs=0, pred=0) must return None (NOT fake 0.0 dB!)
        z.eigenPitchEnergy = np.zeros((2, 88, 200), dtype=np.float16)
        assert _queryEigenDeltaDb(z, 69, 0.5, 0.08) is None, "float16 zero-signal returned fake 0.0 dB instead of None!"


def test_fx143_2b_conservative_v1_silence_veto_when_hotdb_is_none(tmp_path: Path) -> None:
    """[FX143.2|FATAL] When hotDb is None, V1 silence veto must stay conservative (never bypass to True on missing/weak signal)."""
    # 1. hotDb=None & stateTensor=None -> conservative V1 silence veto!
    resNone = queryAcousticGrayZone(69, 1.0, 0.10, hotDb=None, stateTensor=None)
    assert resNone.channel == "veto_silence" and not resNone.passesAcoustic and resNone.zScore <= -5.0, (
        f"V1 bypassed when hotDb=None & stateTensor=None: {resNone}"
    )

    # 2. hotDb=None & weak gray-zone S0=-3.0 (no audio RMS verification!) -> conservative V1 silence veto!
    with StateTensor.openRun("fx143_2b", scratchRoot=tmp_path) as z:
        z.transkunFrameS0 = np.full((88, 200), -3.0, dtype=np.float16)
        resWeak = queryAcousticGrayZone(69, 1.0, 0.10, hotDb=None, stateTensor=z)
    assert resWeak.channel == "veto_silence" and not resWeak.passesAcoustic, (
        f"V1 bypassed on weak S0=-3.0 without hotDb RMS verification: {resWeak}"
    )


def test_fx143_3a_narrow_s0_window_anti_trill_steal_and_smooth_bmr_cliff(tmp_path: Path) -> None:
    """[FX143.3|HIGH] Narrow S0 window prevents stealing neighbor trill 120ms away, & no 6-unit cliff at bmrDb=10 dB."""
    # 1. Anti-trill steal: target t=1.000s (dur=0.08s) has S0=-15.0; neighbor trill at t=1.120s has S0=+4.0!
    with StateTensor.openRun("fx143_3a", scratchRoot=tmp_path) as z:
        hop = float(z.transkunHopSec)  # 1024 / 44100 ~= 0.02322 s
        s0 = np.full((88, 200), -15.0, dtype=np.float16)
        trillFrame = int(round(1.120 / hop))
        s0[69 - MIDI_MIN_88, trillFrame : trillFrame + 3] = np.float16(4.0)
        z.transkunFrameS0 = s0
        s0Val = _queryTranskunMarginS0(z, 69, 1.000, 0.080)
    assert s0Val is not None and s0Val < -10.0, f"Wide S0 window stole +4.0 from 120ms neighbor trill: got {s0Val}"

    # 2. Smooth bmrDb=10.0 dB boundary: marginS0=-13.8, medSnrDb=1.0, cohS4=0.30 must NOT jump +6.15 units across 9.99->10.01!
    _, okLo, zLo, _ = _classifyOracleChannel(69, 22050.0, -20.0, -2.0, -13.8, None, 0.0, 0.30, 1.0, 0.0, 9.99)
    _, okHi, zHi, _ = _classifyOracleChannel(69, 22050.0, -20.0, -2.0, -13.8, None, 0.0, 0.30, 1.0, 0.0, 10.01)
    assert abs(zHi - zLo) < 1.0 and (not okLo) and (not okHi), (
        f"Cliff discontinuity at bmrDb=10 dB: bmr=9.99 -> ({okLo}, {zLo}) vs bmr=10.01 -> ({okHi}, {zHi})"
    )


def test_fx143_3b_oob_nan_guards_tuning_cents_and_bowed_strings_vibrato(tmp_path: Path) -> None:
    """[FX143.3|HIGH] Fail-loud on OOB midiPitch & NaN inputs, compensate tuningCents, & support bowed_strings vibrato."""
    hotDb = _makeSyntheticHotDb(activePitches={69: (0.5, 14.0, 1.42)})  # cos(1.42) ~= 0.15 (heavy vibrato cohS4!)
    hotDb.pitchMagH1[69 - MIDI_MIN_88, :172] = 0.0  # Sharp attack jump right at t=1.0s (frame 172)

    # 1. Fail-loud on OOB midiPitch & NaN/invalid timing
    for badPitch in (20, 109, True):
        with pytest.raises(ValueError, match="midiPitch"):
            queryAcousticGrayZone(badPitch, 1.0, 0.1, hotDb)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        queryAcousticGrayZone(69, float("nan"), 0.1, hotDb)
    with pytest.raises(ValueError):
        queryAcousticGrayZone(69, -0.5, 0.1, hotDb)
    with pytest.raises(ValueError):
        queryAcousticGrayZone(69, 1.0, 0.0, hotDb)

    # 2. NaN in frameRmsDb must trigger conservative V1 silence veto (never bypass V1 or leak NaN!)
    hotNan = _makeSyntheticHotDb(activePitches={69: (0.5, 14.0, 0.0)})
    assert hotNan.frameRmsDb is not None
    hotNan.frameRmsDb[:] = np.nan
    resNan = queryAcousticGrayZone(69, 1.0, 0.1, hotNan)
    assert resNan.channel == "veto_silence" and not resNan.passesAcoustic and math.isfinite(resNan.zScore)

    # 3. bowed_strings vibrato support: strong SNR (14 dB) + attack jump passes A1 even when vibrato drops cohS4=0.15 < 0.45!
    with StateTensor.openRun("fx143_3b_bow", primaryArchetype="bowed_strings", scratchRoot=tmp_path) as zBow:
        resBow = queryAcousticGrayZone(69, 1.0, 0.1, hotDb, stateTensor=zBow)
    assert resBow.passesAcoustic and resBow.channel == "A1_signal" and resBow.zScore > 0.0, (
        f"bowed_strings vibrato note wrongly penalized by cohS4: {resBow}"
    )

    # 4. tuningCents time-stretch compensation (+50c -> rho = 2^(50/1200) ~= 1.029302)
    with StateTensor.openRun("fx143_3b_tune", tuningCents=50.0, scratchRoot=tmp_path) as zTune:
        hop = float(zTune.transkunHopSec)
        rho = 2.0 ** (50.0 / 1200.0)
        s0 = np.full((88, 600), -12.0, dtype=np.float16)
        targetFrame = int(round((10.0 * rho) / hop))
        s0[69 - MIDI_MIN_88, targetFrame : targetFrame + 2] = np.float16(2.5)
        zTune.transkunFrameS0 = s0
        s0Tuned = _queryTranskunMarginS0(zTune, 69, 10.0, 0.05)
    assert s0Tuned is not None and s0Tuned > 2.0, f"tuningCents (+50c) time-stretch not compensated: got {s0Tuned}"


def test_rf2b4_06_rf3b2_01_post_eof_queries_rejected_without_last_frame_clamping(tmp_path: Path) -> None:
    """[RF2B4-06|RF3B2-01] Post-EOF queries must return None / (0.0, zeroFloor) / (-60.0, -20.0) and veto_silence."""
    hotDb = _makeSyntheticHotDb(nFrames=400, activePitches={69: (1.0, 22.0, 0.0)}, frameRmsValDb=-12.0, globalMedRmsDb=-15.0)
    eofSec = 400 * hotDb.microFrameDurationSec
    with StateTensor.openRun("rf2b4_06_eof", scratchRoot=tmp_path) as z:
        z.transkunFrameS0 = np.full((88, 100), 5.0, dtype=np.float16)
        z.eigenPitchEnergy = np.ones((2, 88, 200), dtype=np.float16)
        z.eigenPitchEnergy[0, 69 - MIDI_MIN_88, :] = np.float16(4.0)

        assert _queryTranskunMarginS0(z, 69, 5.0, 0.1) is None
        assert _queryEigenDeltaDb(z, 69, 5.0, 0.1) is None
        tMag, zFloor = _queryTargetMagnitude(hotDb, 69, eofSec, eofSec + 0.1)
        assert tMag == 0.0 and zFloor >= 1e-5
        assert _resolveRmsWithConservativeFallback(hotDb, eofSec, eofSec + 0.1, 5.0, 6.0) == (-60.0, -20.0)

        res = queryAcousticGrayZone(69, 5.0, 0.1, hotDb, stateTensor=z)
    assert res.channel == "veto_silence" and not res.passesAcoustic and res.marginS0 is None


def test_ghp31_is_vacuum_veto_skips_s0_vac_when_bmr_masked_above_hard_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """[GHP-31] _isVacuumVeto must accept bmrDb and skip s0Vac when bmrDb>=A2_BMR_MIN_DB and marginS0>A2_MARGIN_S0_HARD_FLOOR."""
    import engine.coupled.AcousticGrayZoneOracle as agzo

    monkeypatch.setattr(agzo, "VACUUM_S0_FLOOR", -13.5)
    assert _isVacuumVeto(-13.7, None, 0.30, 1.0, bmrDb=15.0) is False
    assert _isVacuumVeto(-13.7, None, 0.30, 1.0, bmrDb=5.0) is True
    assert _isVacuumVeto(-14.5, None, 0.30, 1.0, bmrDb=15.0) is True
    ch, ok, z, _ = _classifyOracleChannel(69, 22050.0, -20.0, -2.0, -10.0, None, 0.0, 0.45, 3.0, 0.0, 15.0, targetMag=0.1)
    assert ch == "A2_masked" and ok is True and z > 0.0


def test_b5_03_transkun_time_scale_ssot_in_oracle_and_arbitrator(tmp_path: Path) -> None:
    """[B5-03] StateTensor.transkunTimeScale is SSOT: raw audio uses 1.0 (not stretched) even at +45c."""
    from engine.coupled.UrtextArbitrator import _queryFrameS0AtPitch

    rho = 2.0 ** (45.0 / 1200.0)
    hop = 1024.0 / 44100.0
    rawFrame = int(round(100.0 / hop))
    stretchedFrame = int(round((100.0 * rho) / hop))
    assert abs(stretchedFrame - rawFrame) > 100

    with StateTensor.openRun("b5_03_raw", tuningCents=45.0, transkunTimeScale=1.0, scratchRoot=tmp_path) as zRaw:
        assert zRaw.transkunTimeScale == pytest.approx(1.0)
        s0 = np.full((88, stretchedFrame + 30), -12.0, dtype=np.float16)
        s0[69 - MIDI_MIN_88, rawFrame : rawFrame + 2] = np.float16(4.5)
        zRaw.transkunFrameS0 = s0
        s0Oracle = _queryTranskunMarginS0(zRaw, 69, 100.0, 0.05)
        s0Arb = _queryFrameS0AtPitch(zRaw, 69, 100.0)
    assert s0Oracle is not None and s0Oracle > 4.0, f"Oracle wrongly stretched raw audio clock at +45c: {s0Oracle}"
    assert s0Arb is not None and s0Arb > 4.0, f"UrtextArbitrator wrongly stretched raw audio clock at +45c: {s0Arb}"

    with StateTensor.openRun("b5_03_resamp", tuningCents=45.0, transkunTimeScale=rho, scratchRoot=tmp_path) as zRes:
        assert zRes.transkunTimeScale == pytest.approx(rho)
        s0 = np.full((88, stretchedFrame + 30), -12.0, dtype=np.float16)
        s0[69 - MIDI_MIN_88, stretchedFrame : stretchedFrame + 2] = np.float16(4.2)
        zRes.transkunFrameS0 = s0
        s0OracleR = _queryTranskunMarginS0(zRes, 69, 100.0, 0.05)
        s0ArbR = _queryFrameS0AtPitch(zRes, 69, 100.0)
    assert s0OracleR is not None and s0OracleR > 4.0
    assert s0ArbR is not None and s0ArbR > 4.0


def test_b5b_01_s0_calibration_parity_across_oracle_and_arbitrator(tmp_path: Path) -> None:
    """[B5B-01] (rawS0 - s0Bias)/max(1e-3, s0Temperature) gives identical verdicts on scaled logits in Oracle & Arbitrator."""
    from engine.coupled.UrtextArbitrator import _queryFrameS0AtPitch

    hop = 1024.0 / 44100.0
    fIdx = int(round(1.0 / hop))
    baseS0 = 3.0
    temp, bias = 1.5, -0.25
    scaledS0 = baseS0 * temp + bias

    with StateTensor.openRun("b5b_01_base", scratchRoot=tmp_path) as zBase:
        s0Arr = np.full((88, fIdx + 20), -12.0, dtype=np.float16)
        s0Arr[69 - MIDI_MIN_88, fIdx] = np.float16(baseS0)
        zBase.transkunFrameS0 = s0Arr
        resBase = queryAcousticGrayZone(69, 1.0, 0.05, hotDb=None, stateTensor=zBase)
        arbBase = _queryFrameS0AtPitch(zBase, 69, 1.0)

    with StateTensor.openRun("b5b_01_cal", scratchRoot=tmp_path) as zCal:
        zCal.s0Temperature = temp
        zCal.s0Bias = bias
        s0Scaled = np.full((88, fIdx + 20), -12.0 * temp + bias, dtype=np.float16)
        s0Scaled[69 - MIDI_MIN_88, fIdx] = np.float16(scaledS0)
        zCal.transkunFrameS0 = s0Scaled
        resCal = queryAcousticGrayZone(69, 1.0, 0.05, hotDb=None, stateTensor=zCal)
        arbCal = _queryFrameS0AtPitch(zCal, 69, 1.0)

    assert resCal.marginS0 == pytest.approx(resBase.marginS0, abs=0.05)
    assert resCal.channel == resBase.channel and resCal.zScore == pytest.approx(resBase.zScore, abs=0.02)
    assert arbCal == pytest.approx(arbBase, abs=0.05)



