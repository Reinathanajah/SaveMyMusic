from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import librosa
import numpy as np

from engine.coupled.StateTensor import StateTensor
from engine.spectral.HotSpectralDB import HotSpectralDB, MIDI_MAX_88, MIDI_MIN_88

AcousticChannel = Literal["A1_signal", "A2_masked", "veto_silence", "veto_vacuum", "abstain"]

V1_SILENCE_REL_DB = -18.0
V1_SILENCE_ABS_DB = -55.0
A1_MARGIN_S0_FLOOR = -3.5
A2_BMR_MIN_DB = 10.0
A2_EIGEN_DEFICIT_FLOOR_DB = -2.5
A2_MARGIN_S0_HARD_FLOOR = -14.0
VACUUM_S0_FLOOR = -13.5
VACUUM_EIGEN_DB = -12.0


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


def _queryTranskunMarginS0(stateTensor: StateTensor | None, midiPitch: int, tSec: float, durSec: float) -> float | None:
    if stateTensor is None or stateTensor.transkunFrameS0 is None:
        return None
    s0Arr = stateTensor.transkunFrameS0
    pIdx = int(midiPitch) - MIDI_MIN_88
    if not (0 <= pIdx < s0Arr.shape[0]) or s0Arr.shape[1] == 0:
        return None
    hop = max(1e-4, float(stateTensor.transkunHopSec))
    f0 = max(0, min(s0Arr.shape[1] - 1, int(math.floor((tSec - 0.035) / hop))))
    f1 = max(f0 + 1, min(s0Arr.shape[1], int(math.ceil((tSec + min(max(durSec, 0.05), 0.12)) / hop)) + 1))
    val = float(np.max(s0Arr[pIdx, f0:f1].astype(np.float32)))
    return val if math.isfinite(val) else None


def _queryEigenDeltaDb(stateTensor: StateTensor | None, midiPitch: int, tSec: float, durSec: float) -> float | None:
    if stateTensor is None or stateTensor.eigenPitchEnergy is None:
        return None
    eArr = stateTensor.eigenPitchEnergy
    pIdx = int(midiPitch) - MIDI_MIN_88
    if eArr.ndim != 3 or eArr.shape[0] < 2 or not (0 <= pIdx < eArr.shape[1]) or eArr.shape[2] == 0:
        return None
    fsec = max(1e-4, float(stateTensor.eigenFrameSec))
    f0 = max(0, min(eArr.shape[2] - 1, int(round(tSec / fsec))))
    f1 = max(f0 + 1, min(eArr.shape[2], int(round((tSec + min(max(durSec, 0.04), 0.16)) / fsec)) + 1))
    obs = float(np.mean(eArr[0, pIdx, f0:f1].astype(np.float32)))
    pred = float(np.mean(eArr[1, pIdx, f0:f1].astype(np.float32)))
    return float(np.clip(20.0 * math.log10((obs + 1e-6) / (pred + 1e-6)), -30.0, 30.0))


def _scoreChannelA1(marginS0: float | None, eigenDeltaDb: float, cohS4: float, medSnrDb: float, atkJumpDb: float) -> float:
    s0Term = float(np.clip((marginS0 + 3.5) / 2.2, -0.5, 2.5)) if marginS0 is not None else 0.0
    eigTerm = float(np.clip(eigenDeltaDb / 4.0, -0.5, 1.5))
    tonalTerm = 0.8 * float(np.clip((cohS4 - 0.40) / 0.50, 0.0, 1.0)) + 0.6 * float(np.clip((medSnrDb - 5.0) / 10.0, 0.0, 1.0))
    atkTerm = 0.4 * float(np.clip(atkJumpDb / 10.0, 0.0, 1.0))
    return float(np.clip(-0.4 + s0Term + eigTerm + tonalTerm + atkTerm, -1.5, 5.5))


def _scoreChannelA2(marginS0: float | None, bmrDb: float, cohS4: float, eigenDeltaDb: float) -> float:
    bmrTerm = float(np.clip((bmrDb - 8.0) / 10.0, 0.0, 1.4))
    cohTerm = 0.7 * float(np.clip((cohS4 - 0.35) / 0.55, 0.0, 1.0))
    s0Pen = 0.0 if marginS0 is None else float(np.clip((-marginS0 - 4.0) / 8.0, 0.0, 1.1))
    eigPen = float(np.clip(-eigenDeltaDb / 3.0, 0.0, 0.8))
    return float(np.clip(0.35 + bmrTerm + cohTerm - s0Pen - eigPen, -2.0, 2.2))


def _isVacuumVeto(marginS0: float | None, eigOpt: float | None, bmrDb: float, cohS4: float, medSnrDb: float) -> bool:
    if bmrDb >= A2_BMR_MIN_DB:
        return False
    s0Vac = marginS0 is not None and marginS0 < VACUUM_S0_FLOOR and medSnrDb < 3.0
    eigVac = eigOpt is not None and eigOpt <= VACUUM_EIGEN_DB and cohS4 < 0.48
    return s0Vac or eigVac


def _passesA1(marginS0: float | None, eigOpt: float | None, cohS4: float, medSnrDb: float, atkJumpDb: float) -> bool:
    if marginS0 is not None and marginS0 >= A1_MARGIN_S0_FLOOR:
        return True
    if eigOpt is not None and eigOpt >= 2.0 and cohS4 >= 0.45 and medSnrDb >= 5.0:
        return True
    return atkJumpDb >= 4.0 and medSnrDb >= 6.0 and cohS4 >= 0.45


def _passesA2(midiPitch: int, effBw: float, bmrDb: float, eigOpt: float | None, marginS0: float | None) -> bool:
    masked = bmrDb >= A2_BMR_MIN_DB or float(librosa.midi_to_hz(midiPitch)) > 0.85 * effBw
    if not masked:
        return False
    eigOk = eigOpt is None or eigOpt >= A2_EIGEN_DEFICIT_FLOOR_DB
    s0Ok = marginS0 is None or marginS0 > A2_MARGIN_S0_HARD_FLOOR
    return eigOk and s0Ok


def _classifyOracleChannel(
    p: int, effBw: float, locRmsDb: float, relRmsDb: float, marginS0: float | None,
    eigOpt: float | None, eigenDeltaDb: float, cohS4: float, medSnrDb: float, atkJumpDb: float, bmrDb: float,
) -> tuple[AcousticChannel, bool, float, str]:
    if relRmsDb <= V1_SILENCE_REL_DB or locRmsDb <= V1_SILENCE_ABS_DB:
        return "veto_silence", False, -6.0, f"V1 silence veto (relRms={relRmsDb:.1f}dB, abs={locRmsDb:.1f}dB)"
    if _isVacuumVeto(marginS0, eigOpt, bmrDb, cohS4, medSnrDb):
        return "veto_vacuum", False, -5.5, f"Acoustic vacuum veto (S0={marginS0}, eig={eigenDeltaDb:.1f}dB)"
    if _passesA1(marginS0, eigOpt, cohS4, medSnrDb, atkJumpDb):
        z = _scoreChannelA1(marginS0, eigenDeltaDb, cohS4, medSnrDb, atkJumpDb)
        return "A1_signal", True, round(z, 3), f"A1 positive signal (S0={marginS0}, snr={medSnrDb:.1f}dB)"
    if _passesA2(p, effBw, bmrDb, eigOpt, marginS0):
        z = _scoreChannelA2(marginS0, bmrDb, cohS4, eigenDeltaDb)
        return "A2_masked", True, round(z, 3), f"A2 masked Gray-Zone (BMR={bmrDb:.1f}dB, S0={marginS0}, coh={cohS4:.2f})"
    zAbs = float(np.clip(-3.2 + 0.1 * (bmrDb - 10.0) + 0.5 * (cohS4 - 0.5), -5.0, -2.6))
    return "abstain", False, round(zAbs, 3), f"Abstain (BMR={bmrDb:.1f}dB, S0={marginS0}, snr={medSnrDb:.1f}dB)"


def queryAcousticGrayZone(
    midiPitch: int,
    tSec: float,
    durSec: float,
    hotDb: HotSpectralDB | None,
    stateTensor: StateTensor | None = None,
    codecBandwidthHz: float | None = None,
) -> AcousticGrayZoneResult:
    """H-08 Calibrated Acoustic Gray-Zone Oracle: Channel A1 OR A2 gated by V1 hard silence veto."""
    p = max(MIDI_MIN_88, min(MIDI_MAX_88, int(midiPitch)))
    t0 = max(0.0, float(tSec))
    effDur = max(0.04, float(durSec))
    t1 = t0 + min(effDur, 0.14)
    effBw = float(codecBandwidthHz) if codecBandwidthHz is not None else (
        float(stateTensor.codecBandwidthHz) if stateTensor is not None else 22050.0
    )
    locRmsDb, relRmsDb = hotDb.frameRmsRelDb(t0, t1) if hotDb is not None else (-25.0, 0.0)
    marginS0 = _queryTranskunMarginS0(stateTensor, p, t0, effDur)
    eigOpt = _queryEigenDeltaDb(stateTensor, p, t0, effDur)
    eigenDeltaDb = 0.0 if eigOpt is None else eigOpt
    if hotDb is not None:
        cohS4, medSnrDb, _ = hotDb.pitchTonalMetrics(p, t0, t1)
        atkJumpDb = hotDb.pitchAttackJumpDb(p, t0)
        bmrDb = hotDb.bandMaskingRatioDb(p, t0, t1)
    else:
        cohS4, medSnrDb, atkJumpDb, bmrDb = 0.0, 0.0, 0.0, 0.0
    ch, ok, z, reason = _classifyOracleChannel(
        p, effBw, locRmsDb, relRmsDb, marginS0, eigOpt, eigenDeltaDb, cohS4, medSnrDb, atkJumpDb, bmrDb
    )
    return AcousticGrayZoneResult(
        p, round(t0, 4), round(effDur, 4), ch, ok, z, marginS0, round(bmrDb, 2),
        round(cohS4, 3), round(medSnrDb, 2), round(atkJumpDb, 2), round(eigenDeltaDb, 2), round(relRmsDb, 2), reason,
    )
