"""Hardening tests for lean `StateTensor` (clock derivation, Nyquist/NaN guards, s0 calibration)."""
from __future__ import annotations

import pytest

from engine.coupled.StateTensor import StateTensor, normalizeCalibratedS0


def test_clock_domains_and_nyquist_guards() -> None:
    z44 = StateTensor(runId="sr44k", sampleRate=44100)
    assert z44.transkunHopSec == pytest.approx(1024.0 / 44100.0)
    assert z44.cqtHopLength == 512
    assert z44.codecBandwidthHz == pytest.approx(22050.0)

    z16 = StateTensor(runId="sr16k", sampleRate=16000)
    assert z16.codecBandwidthHz == pytest.approx(8000.0)

    with pytest.raises(ValueError):
        StateTensor(runId="bad_sr", sampleRate=0)
    for badKw in (
        {"durationSec": float("nan")},
        {"leadInSec": float("inf")},
        {"tuningCents": float("nan")},
        {"codecBandwidthHz": 25000.0},
    ):
        with pytest.raises(ValueError):
            StateTensor(runId="bad_f", **badKw)  # type: ignore[arg-type]


def test_open_run_close_and_s0_normalization() -> None:
    with StateTensor.openRun("st_run", sampleRate=48000) as z:
        assert z.transkunHopSec == pytest.approx(1024.0 / 48000.0)
        assert z._closed is False
    assert z._closed is True

    assert normalizeCalibratedS0(3.0 * 1.5 - 0.25, s0Temperature=1.5, s0Bias=-0.25) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        normalizeCalibratedS0(2.0, s0Temperature=float("nan"), s0Bias=0.0)
