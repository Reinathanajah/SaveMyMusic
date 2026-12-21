"""Deterministic synthetic audio helpers for tests (validated & post-envelope normalized)."""
from __future__ import annotations

import math

import numpy as np

SR = 44100
SR_OPUS = 48000


def _isFiniteReal(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _validateSynthInputs(
    midiPitch: int | float,
    sr: int,
    durationSec: float,
    amplitude: float,
) -> None:
    if not _isFiniteReal(midiPitch):
        raise ValueError(f"midiPitch must be a finite non-bool number, got {midiPitch!r}")
    if not isinstance(sr, int) or isinstance(sr, bool) or sr <= 0:
        raise ValueError(f"sr must be a positive integer, got {sr!r}")
    if not _isFiniteReal(durationSec) or float(durationSec) <= 0.0:
        raise ValueError(f"durationSec must be finite and > 0, got {durationSec!r}")
    if not _isFiniteReal(amplitude) or float(amplitude) < 0.0:
        raise ValueError(f"amplitude must be finite and >= 0, got {amplitude!r}")


def _validateHarmonicsAndEnvelope(
    harmonics: tuple[float, ...],
    phases: tuple[float, ...] | None,
    attackSec: float,
    releaseSec: float,
) -> None:
    if not harmonics:
        raise ValueError("harmonics must be non-empty")
    if not all(_isFiniteReal(amp) for amp in harmonics):
        raise ValueError(f"harmonics must contain only finite non-bool numbers, got {harmonics!r}")
    if phases is not None:
        if len(phases) != len(harmonics):
            raise ValueError(f"len(phases)={len(phases)} must match len(harmonics)={len(harmonics)}")
        if not all(_isFiniteReal(phi) for phi in phases):
            raise ValueError(f"phases must contain only finite non-bool numbers, got {phases!r}")
    if not _isFiniteReal(attackSec) or float(attackSec) < 0.0:
        raise ValueError(f"attackSec must be finite and >= 0, got {attackSec!r}")
    if not _isFiniteReal(releaseSec) or float(releaseSec) < 0.0:
        raise ValueError(f"releaseSec must be finite and >= 0, got {releaseSec!r}")


def _buildAttackReleaseEnvelope(n: int, sr: int, attackSec: float, releaseSec: float) -> np.ndarray:
    env = np.ones(n, dtype=np.float64)
    atkN = max(0, int(round(max(0.0, attackSec) * sr)))
    relN = max(0, int(round(max(0.0, releaseSec) * sr)))
    if atkN + relN > n and (atkN + relN) > 0:
        scale = n / float(atkN + relN)
        atkN = max(1, int(math.floor(atkN * scale))) if atkN > 0 else 0
        relN = max(1, n - atkN) if relN > 0 else 0
    if atkN >= 1:
        env[:atkN] = np.linspace(0.0, 1.0, atkN)
    if relN >= 1:
        env[-relN:] = np.linspace(1.0, 0.0, relN)
    return env


def synthesizeHarmonicTone(
    midiPitch: int,
    durationSec: float,
    sr: int = SR,
    amplitude: float = 0.25,
    harmonics: tuple[float, ...] = (1.0, 0.55, 0.30, 0.18, 0.10),
    phases: tuple[float, ...] | None = None,
    attackSec: float = 0.02,
    releaseSec: float = 0.04,
) -> np.ndarray:
    """Synthesize a clean multi-harmonic pitched tone with deterministic phase control."""
    _validateSynthInputs(midiPitch, sr, durationSec, amplitude)
    _validateHarmonicsAndEnvelope(harmonics, phases, attackSec, releaseSec)
    n = max(1, int(round(durationSec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((float(midiPitch) - 69.0) / 12.0))
    if not math.isfinite(f0) or f0 <= 0.0:
        raise ValueError(f"midiPitch={midiPitch!r} produced non-finite frequency f0={f0!r}")
    sig = np.zeros(n, dtype=np.float64)
    activeHarmonics = 0
    for idx, amp in enumerate(harmonics, start=1):
        if f0 * idx >= 0.45 * sr:
            break
        phi = float(phases[idx - 1]) if phases is not None else 0.0
        sig += float(amp) * np.sin(2.0 * math.pi * f0 * idx * t + phi)
        activeHarmonics += 1
    if activeHarmonics == 0:
        raise ValueError(
            f"No harmonic below Nyquist (0.45*sr={0.45 * sr:.1f} Hz) for midiPitch={midiPitch} (f0={f0:.1f} Hz)"
        )

    shaped = sig * _buildAttackReleaseEnvelope(n, sr, attackSec, releaseSec)
    assert np.all(np.isfinite(shaped)), f"Synthesized waveform contains non-finite values for midiPitch={midiPitch}"
    peak = float(np.max(np.abs(shaped)))
    if peak <= 1e-12:
        raise ValueError(f"Synthesized waveform collapsed to silence for midiPitch={midiPitch}")
    return ((shaped / peak) * float(amplitude)).astype(np.float32)
