from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import librosa
import numpy as np

from engine.coupled.StateTensor import StateTensor, normalizeCalibratedS0
from engine.spectral.HotSpectralDB import HotSpectralDB, MIDI_MAX_88, MIDI_MIN_88

AcousticChannel = Literal["A1_signal", "A2_masked", "veto_silence", "veto_vacuum", "abstain"]

V1_SILENCE_REL_DB = -18.0
V1_SILENCE_ABS_DB = -55.0
A1_MARGIN_S0_FLOOR = -3.5
A1_NO_HOTDB_STRONG_S0 = -1.5
A2_BMR_MIN_DB = 10.0
A2_EIGEN_DEFICIT_FLOOR_DB = -2.5
A2_MARGIN_S0_HARD_FLOOR = -14.0
VACUUM_S0_FLOOR = -14.0
VACUUM_EIGEN_DB = -12.0
_EIGEN_FP16_FLOOR = 1e-4
_S0_PRE_WIN_SEC = 0.020
_S0_POST_MIN_SEC = 0.025
_S0_POST_MAX_SEC = 0.045


@dataclass(frozen=True)
class AcousticGrayZoneResult:
    """Calibrated Channel A1 OR A2 acoustic verdict + V1 hard silence veto for WP-E2 red-note imputation."""

    midiPitch: int
    tSec: float
    durSec: float
    channel: AcousticChannel
    passesAcoustic: bool
    zScore: float  # Calibrated composite acoustic log-evidence clamped to [-6.0, +6.0]
    marginS0: float | None
    bmrDb: float
    cohS4: float
    medSnrDb: float
    atkJumpDb: float
    eigenDeltaDb: float
    frameRmsRelDb: float
    reason: str


def _tuningTimeScale(tuningCents: float) -> float:
    """C1 smooth time-stretch scale matching `HotSpectralDB.transkunFrameToWallSec` over 25..35 cents."""
    if not math.isfinite(float(tuningCents)):
        return 1.0
    absC = abs(float(tuningCents))
    if absC <= 25.0:
        return 1.0
    if absC >= 35.0:
        effCents = float(tuningCents)
    else:
        u = (absC - 25.0) / 10.0
        effCents = (u * u * (3.0 - 2.0 * u)) * float(tuningCents)
    return 2.0 ** (effCents / 1200.0)


def _resolveTranskunTimeScale(stateTensor: StateTensor | None) -> float:
    """Resolve authoritative Transkun frame-clock timeScale from `StateTensor` (with legacy tuning fallback)."""
    if stateTensor is None:
        return 1.0
    explicit = bool(getattr(stateTensor, "_transkunTimeScaleExplicit", False))
    ts = getattr(stateTensor, "transkunTimeScale", None)
    if ts is not None and math.isfinite(float(ts)) and float(ts) > 0.0:
        if explicit or abs(float(ts) - 1.0) > 1e-9:
            return float(ts)
    tc = getattr(stateTensor, "tuningCents", 0.0)
    return _tuningTimeScale(0.0 if tc is None else float(tc))


def _finiteOrZero(val: float) -> float:
    f = float(val)
    return f if math.isfinite(f) else 0.0


def _validateQueryInputs(
    midiPitch: int, tSec: float, durSec: float, codecBandwidthHz: float | None,
) -> tuple[int, float, float]:
    if isinstance(midiPitch, bool) or not isinstance(midiPitch, (int, np.integer)):
        raise ValueError(f"midiPitch must be an int in [{MIDI_MIN_88}, {MIDI_MAX_88}], got {midiPitch!r}")
    p = int(midiPitch)
    if not (MIDI_MIN_88 <= p <= MIDI_MAX_88):
        raise ValueError(f"midiPitch {p} out of 88-key range [{MIDI_MIN_88}, {MIDI_MAX_88}]")
    if isinstance(tSec, bool) or not math.isfinite(float(tSec)) or float(tSec) < 0.0:
        raise ValueError(f"tSec must be finite and >= 0.0, got {tSec!r}")
    if isinstance(durSec, bool) or not math.isfinite(float(durSec)) or float(durSec) <= 0.0:
        raise ValueError(f"durSec must be finite and > 0.0, got {durSec!r}")
    if codecBandwidthHz is not None and (isinstance(codecBandwidthHz, bool) or not math.isfinite(float(codecBandwidthHz)) or float(codecBandwidthHz) <= 0.0):
        raise ValueError(f"codecBandwidthHz must be finite and > 0.0, got {codecBandwidthHz!r}")
    return p, float(tSec), max(0.04, float(durSec))


def _queryTranskunMarginS0(stateTensor: StateTensor | None, midiPitch: int, tSec: float, durSec: float) -> float | None:
    """Query narrow onset-focused Transkun S0 margin with tuningCents time-stretch compensation (anti-trill steal)."""
    if stateTensor is None or stateTensor.transkunFrameS0 is None:
        return None
    s0Arr = stateTensor.transkunFrameS0
    pIdx = int(midiPitch) - MIDI_MIN_88
    if not (0 <= pIdx < s0Arr.shape[0]) or s0Arr.shape[1] == 0:
        return None
    hop = max(1e-4, float(stateTensor.transkunHopSec))
    rho = _resolveTranskunTimeScale(stateTensor)
    tTk = float(tSec) * rho
    postSec = min(max(float(durSec), _S0_POST_MIN_SEC), _S0_POST_MAX_SEC) * rho
    rawF0 = int(math.floor((tTk - _S0_PRE_WIN_SEC * rho) / hop))
    if rawF0 >= s0Arr.shape[1] or tTk >= s0Arr.shape[1] * hop:
        return None
    f0 = max(0, rawF0)
    f1 = max(f0 + 1, min(s0Arr.shape[1], int(math.ceil((tTk + postSec) / hop))))
    vals = s0Arr[pIdx, f0:f1].astype(np.float32)
    finite = vals[np.isfinite(vals)]
    return normalizeCalibratedS0(float(np.max(finite)), stateTensor) if finite.size > 0 else None


def _queryEigenDeltaDb(stateTensor: StateTensor | None, midiPitch: int, tSec: float, durSec: float) -> float | None:
    """
    Compute observed-vs-predicted CQT magnitude residual in dB (`20*log10` for `|CQT|` amplitude).

    Returns `None` on non-finite, negative, or `float16`-underflowed (`<= 1e-4`) zero-signal frames.
    """
    if stateTensor is None or stateTensor.eigenPitchEnergy is None:
        return None
    eArr = stateTensor.eigenPitchEnergy
    pIdx = int(midiPitch) - MIDI_MIN_88
    if eArr.ndim != 3 or eArr.shape[0] < 2 or not (0 <= pIdx < eArr.shape[1]) or eArr.shape[2] == 0:
        return None
    fsec = float(stateTensor.eigenFrameSec) if stateTensor.eigenFrameSec > 0.0 else (float(stateTensor.cqtHopLength) / float(stateTensor.sampleRate))
    fsec = max(1e-4, fsec)
    rawF0 = int(round(float(tSec) / fsec))
    if rawF0 >= eArr.shape[2]:
        return None
    f0 = max(0, rawF0)
    f1 = max(f0 + 1, min(eArr.shape[2], int(math.ceil((float(tSec) + min(max(float(durSec), 0.04), 0.14)) / fsec))))
    pair = eArr[:2, pIdx, f0:f1].astype(np.float64)
    if not np.all(np.isfinite(pair)) or bool(np.any(pair < 0.0)):
        return None
    obs, pred = float(np.mean(pair[0])), float(np.mean(pair[1]))
    if obs <= _EIGEN_FP16_FLOOR and pred <= _EIGEN_FP16_FLOOR:
        return None
    return float(np.clip(20.0 * math.log10((obs + _EIGEN_FP16_FLOOR) / (pred + _EIGEN_FP16_FLOOR)), -30.0, 30.0))


def _bassSteadyBank(hotDb: HotSpectralDB, midiPitch: int) -> np.ndarray | None:
    steady = hotDb.pitchSteadyMagH1
    if midiPitch > 53 or steady is None or steady.shape != hotDb.pitchMagH1.shape:
        return None
    return steady


def _queryTargetMagnitude(hotDb: HotSpectralDB | None, midiPitch: int, t0: float, t1: float) -> tuple[float | None, float]:
    if hotDb is None or hotDb.pitchMagH1.size == 0 or hotDb.pitchMagH1.shape[1] < 1:
        return None, 1e-5
    pIdx = int(midiPitch) - MIDI_MIN_88
    nMicro = hotDb.pitchMagH1.shape[1]
    zeroFloor = max(1e-5, 0.002 * float(hotDb._globalH1P95))
    rawM0 = int(round(t0 / hotDb.microFrameDurationSec))
    if rawM0 >= nMicro or t0 >= nMicro * hotDb.microFrameDurationSec:
        return 0.0, zeroFloor
    m0 = max(0, rawM0)
    m1 = max(m0 + 1, min(nMicro, int(round(t1 / hotDb.microFrameDurationSec))))
    seg = hotDb.pitchMagH1[pIdx, m0:m1].astype(np.float64)
    finite = seg[np.isfinite(seg) & (seg >= 0.0)]
    targetMag = float(np.mean(finite)) if finite.size > 0 else 0.0
    steady = _bassSteadyBank(hotDb, int(midiPitch))
    if steady is not None:
        sSeg = steady[pIdx, m0:m1].astype(np.float64)
        sFin = sSeg[np.isfinite(sSeg) & (sSeg >= 0.0)]
        if sFin.size > 0:
            targetMag = max(targetMag, float(np.mean(sFin)))
    return targetMag, zeroFloor


def _bassSteadySnrAndBmr(hotDb: HotSpectralDB, midiPitch: int, t0: float, t1: float) -> tuple[float | None, float | None]:
    steady = _bassSteadyBank(hotDb, int(midiPitch))
    if steady is None or steady.shape[1] < 2 or t0 >= steady.shape[1] * hotDb.microFrameDurationSec:
        return None, None
    pIdx = int(midiPitch) - MIDI_MIN_88
    m0 = max(0, min(steady.shape[1] - 1, int(round(t0 / hotDb.microFrameDurationSec))))
    m1 = max(m0 + 1, min(steady.shape[1], int(round(t1 / hotDb.microFrameDurationSec))))
    eWin = np.maximum(0.0, np.nan_to_num(np.mean(steady[:, m0:m1], axis=1).astype(np.float64), nan=0.0))
    eTgt = float(eWin[pIdx])
    lo, hi = max(0, pIdx - 6), min(steady.shape[0], pIdx + 7)
    neigh = [float(eWin[q]) for q in range(lo, hi) if q != pIdx]
    bg = max(1e-4, float(np.median(neigh))) if neigh else 1e-4
    steadySnr = float(np.clip(20.0 * math.log10((eTgt + 1e-7) / (bg + 1e-7)), -10.0, 50.0))
    mLo, mHi = max(0, pIdx - 12), min(steady.shape[0], pIdx + 13)
    maskSq = sum((1.0 if q < pIdx else 0.5) * (float(eWin[q]) ** 2) for q in range(mLo, mHi) if q != pIdx)
    maskRms = math.sqrt(maskSq)
    steadyBmr = -20.0 if (maskRms <= 1e-6 and eTgt <= 1e-6) else float(np.clip(20.0 * math.log10((maskRms + 1e-6) / (eTgt + 1e-6)), -20.0, 45.0))
    return steadySnr, steadyBmr


def _scoreChannelA1(
    marginS0: float | None, eigenDeltaDb: float, cohS4: float, medSnrDb: float, atkJumpDb: float, isBowed: bool = False,
) -> float:
    s0Term = float(np.clip((marginS0 + 3.5) / 2.2, -3.5, 2.5)) if marginS0 is not None else 0.0
    eigTerm = float(np.clip(eigenDeltaDb / 4.0, -1.5, 1.5))
    if isBowed:
        tonalTerm = 1.4 * float(np.clip((medSnrDb - 6.0) / 10.0, 0.0, 1.0))
    else:
        tonalTerm = 0.8 * float(np.clip((cohS4 - 0.40) / 0.50, 0.0, 1.0)) + 0.6 * float(np.clip((medSnrDb - 5.0) / 10.0, 0.0, 1.0))
    atkTerm = 0.4 * float(np.clip(atkJumpDb / 10.0, 0.0, 1.0))
    baseOffset = -0.4 if marginS0 is not None else -0.1
    return float(np.clip(baseOffset + s0Term + eigTerm + tonalTerm + atkTerm, -3.5, 5.5))


def _scoreChannelA2(
    marginS0: float | None, bmrDb: float, cohS4: float, medSnrDb: float, eigenDeltaDb: float, isBowed: bool = False,
) -> float:
    bmrTerm = float(np.clip((bmrDb - 6.0) / 14.0, 0.0, 0.9))
    tonalTerm = 0.7 * float(np.clip((medSnrDb - 4.0) / 10.0, 0.0, 1.0)) if isBowed else (
        0.7 * float(np.clip((cohS4 - 0.30) / 0.60, 0.0, 1.0)) + 0.3 * float(np.clip((medSnrDb - 2.0) / 10.0, 0.0, 1.0))
    )
    s0Pen = 0.0 if marginS0 is None else float(np.clip((-marginS0 - 4.0) / 7.5, 0.0, 1.4))
    eigTerm = float(np.clip(eigenDeltaDb / 4.0, -0.9, 0.6))
    return float(np.clip(0.15 + bmrTerm + tonalTerm + eigTerm - s0Pen, -2.5, 2.2))


def _isVacuumVeto(
    marginS0: float | None, eigOpt: float | None, cohS4: float, medSnrDb: float,
    isBowed: bool = False, bmrDb: float = 0.0,
) -> bool:
    maskedA2 = bmrDb >= A2_BMR_MIN_DB and (marginS0 is None or marginS0 > A2_MARGIN_S0_HARD_FLOOR)
    s0Vac = (not maskedA2) and marginS0 is not None and marginS0 <= VACUUM_S0_FLOOR
    if s0Vac:
        return True
    tonalPresent = (medSnrDb >= 10.0) if isBowed else (cohS4 >= 0.48)
    return eigOpt is not None and eigOpt <= VACUUM_EIGEN_DB and not tonalPresent


def _passesA1(
    marginS0: float | None, eigOpt: float | None, cohS4: float, medSnrDb: float, atkJumpDb: float, isBowed: bool = False,
) -> bool:
    if marginS0 is not None and marginS0 <= A2_MARGIN_S0_HARD_FLOOR:
        return False
    if marginS0 is not None and marginS0 >= A1_MARGIN_S0_FLOOR:
        return eigOpt is None or eigOpt > VACUUM_EIGEN_DB
    tonalOk = (medSnrDb >= 10.0) if isBowed else (cohS4 >= 0.45 and medSnrDb >= 5.0)
    strongTonalOk = (medSnrDb >= 10.0) if isBowed else (cohS4 >= 0.45 and medSnrDb >= 6.0)
    if eigOpt is not None and eigOpt >= 2.0 and tonalOk:
        return True
    return atkJumpDb >= 4.0 and strongTonalOk


def _passesA2(
    midiPitch: int, effBw: float, bmrDb: float, eigOpt: float | None, marginS0: float | None,
    *, targetMag: float | None = None, zeroMagFloor: float = 1e-5, cohS4: float = 0.0,
    medSnrDb: float = 0.0, tuningCents: float = 0.0, isBowed: bool = False,
) -> bool:
    f0Hz = float(librosa.midi_to_hz(midiPitch)) * (2.0 ** (tuningCents / 1200.0))
    masked = bmrDb >= A2_BMR_MIN_DB or (3.0 * f0Hz) > 0.85 * effBw
    if not masked:
        return False
    if (eigOpt is not None and eigOpt < A2_EIGEN_DEFICIT_FLOOR_DB) or (marginS0 is not None and marginS0 <= A2_MARGIN_S0_HARD_FLOOR):
        return False
    if targetMag is not None and targetMag <= zeroMagFloor:
        return False
    hasNeural = marginS0 is not None and marginS0 >= -10.5
    hasEigen = eigOpt is not None and eigOpt > 0.0
    hasTonal = (medSnrDb >= 4.0) if isBowed else (cohS4 >= 0.30 or medSnrDb >= 2.0)
    return hasNeural or hasEigen or hasTonal


def _fmtS0(marginS0: float | None) -> str:
    return "None" if marginS0 is None else f"{marginS0:.2f}"


def _classifyOracleChannel(
    p: int, effBw: float, locRmsDb: float, relRmsDb: float, marginS0: float | None,
    eigOpt: float | None, eigenDeltaDb: float, cohS4: float, medSnrDb: float, atkJumpDb: float, bmrDb: float,
    *, targetMag: float | None = None, zeroMagFloor: float = 1e-5, tuningCents: float = 0.0, isBowed: bool = False,
) -> tuple[AcousticChannel, bool, float, str]:
    s0Str = _fmtS0(marginS0)
    if (not math.isfinite(relRmsDb)) or (not math.isfinite(locRmsDb)) or relRmsDb <= V1_SILENCE_REL_DB or locRmsDb <= V1_SILENCE_ABS_DB:
        return "veto_silence", False, -6.0, f"V1 silence veto (relRms={relRmsDb:.1f}dB, abs={locRmsDb:.1f}dB)"
    if _isVacuumVeto(marginS0, eigOpt, cohS4, medSnrDb, isBowed=isBowed, bmrDb=bmrDb):
        return "veto_vacuum", False, -5.5, f"Acoustic vacuum veto (S0={s0Str}, eig={eigenDeltaDb:.1f}dB)"
    if _passesA1(marginS0, eigOpt, cohS4, medSnrDb, atkJumpDb, isBowed=isBowed):
        z = _scoreChannelA1(marginS0, eigenDeltaDb, cohS4, medSnrDb, atkJumpDb, isBowed=isBowed)
        if math.isfinite(z) and z > 0.0:
            return "A1_signal", True, round(z, 3), f"A1 positive signal (S0={s0Str}, snr={medSnrDb:.1f}dB)"
    if _passesA2(p, effBw, bmrDb, eigOpt, marginS0, targetMag=targetMag, zeroMagFloor=zeroMagFloor, cohS4=cohS4, medSnrDb=medSnrDb, tuningCents=tuningCents, isBowed=isBowed):
        z = _scoreChannelA2(marginS0, bmrDb, cohS4, medSnrDb, eigenDeltaDb, isBowed=isBowed)
        if math.isfinite(z) and z > 0.0:
            return "A2_masked", True, round(z, 3), f"A2 masked Gray-Zone (BMR={bmrDb:.1f}dB, S0={s0Str}, coh={cohS4:.2f})"
    zAbs = float(np.clip(-3.2 + 0.05 * min(20.0, bmrDb - 10.0) + 0.5 * (cohS4 - 0.5), -5.0, -2.0))
    return "abstain", False, round(zAbs, 3), f"Abstain (BMR={bmrDb:.1f}dB, S0={s0Str}, snr={medSnrDb:.1f}dB)"


def _resolveRmsWithConservativeFallback(
    hotDb: HotSpectralDB | None, t0: float, t1: float, marginS0: float | None, eigOpt: float | None,
) -> tuple[float, float]:
    if hotDb is not None:
        nMicro = int(hotDb.frameRmsDb.shape[0]) if (hotDb.frameRmsDb is not None and hotDb.frameRmsDb.size > 0) else int(hotDb.pitchMagH1.shape[1])
        if nMicro > 0 and t0 >= nMicro * hotDb.microFrameDurationSec:
            return -60.0, -20.0
        locRmsDb, relRmsDb = hotDb.frameRmsRelDb(t0, t1)
        if math.isfinite(float(locRmsDb)) and math.isfinite(float(relRmsDb)):
            return float(locRmsDb), float(relRmsDb)
        return -60.0, -20.0
    hasStrongDirect = (marginS0 is not None and marginS0 >= A1_NO_HOTDB_STRONG_S0) or (eigOpt is not None and eigOpt >= 2.0)
    return (-25.0, 0.0) if hasStrongDirect else (-60.0, -20.0)


def queryAcousticGrayZone(
    midiPitch: int,
    tSec: float,
    durSec: float,
    hotDb: HotSpectralDB | None,
    stateTensor: StateTensor | None = None,
    codecBandwidthHz: float | None = None,
) -> AcousticGrayZoneResult:
    """H-08 Calibrated Acoustic Gray-Zone Oracle: Channel A1 OR A2 gated by V1 hard silence veto."""
    p, t0, effDur = _validateQueryInputs(midiPitch, tSec, durSec, codecBandwidthHz)
    t1 = t0 + min(effDur, 0.14)
    nyquistHz = 0.5 * float(hotDb.sampleRate if hotDb is not None else (stateTensor.sampleRate if stateTensor is not None else 44100))
    effBw = float(codecBandwidthHz) if codecBandwidthHz is not None else (
        float(stateTensor.codecBandwidthHz) if (stateTensor is not None and stateTensor.codecBandwidthHz is not None) else nyquistHz
    )
    archetype = stateTensor.primaryArchetype if stateTensor is not None else "hammered_plucked_poly"
    isBowed = archetype == "bowed_strings"
    tuningCents = float(hotDb.tuningCents) if hotDb is not None else (float(stateTensor.tuningCents) if stateTensor is not None else 0.0)
    marginS0 = _queryTranskunMarginS0(stateTensor, p, t0, effDur)
    eigOpt = _queryEigenDeltaDb(stateTensor, p, t0, effDur)
    eigenDeltaDb = 0.0 if eigOpt is None else eigOpt
    locRmsDb, relRmsDb = _resolveRmsWithConservativeFallback(hotDb, t0, t1, marginS0, eigOpt)
    targetMag, zeroMagFloor = _queryTargetMagnitude(hotDb, p, t0, t1)
    if hotDb is not None:
        rawCoh, rawSnr, _ = hotDb.pitchTonalMetrics(p, t0, t1, archetype=archetype)
        cohS4, medSnrDb = _finiteOrZero(rawCoh), _finiteOrZero(rawSnr)
        atkJumpDb = _finiteOrZero(hotDb.pitchAttackJumpDb(p, t0))
        bmrDb = _finiteOrZero(hotDb.bandMaskingRatioDb(p, t0, t1))
        stSnr, stBmr = _bassSteadySnrAndBmr(hotDb, p, t0, t1)
        if stSnr is not None:
            medSnrDb = max(medSnrDb, stSnr)
        if stBmr is not None:
            bmrDb = min(bmrDb, stBmr)
    else:
        cohS4, medSnrDb, atkJumpDb, bmrDb = 0.0, 0.0, 0.0, 0.0
    ch, ok, z, reason = _classifyOracleChannel(
        p, effBw, locRmsDb, relRmsDb, marginS0, eigOpt, eigenDeltaDb, cohS4, medSnrDb, atkJumpDb, bmrDb,
        targetMag=targetMag, zeroMagFloor=zeroMagFloor, tuningCents=tuningCents, isBowed=isBowed,
    )
    return AcousticGrayZoneResult(
        p, round(t0, 4), round(effDur, 4), ch, ok, z, marginS0, round(bmrDb, 2),
        round(cohS4, 3), round(medSnrDb, 2), round(atkJumpDb, 2), round(eigenDeltaDb, 2), round(relRmsDb, 2), reason,
    )
