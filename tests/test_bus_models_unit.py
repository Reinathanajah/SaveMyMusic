from __future__ import annotations

import pytest
from pydantic import ValidationError

from engine.synthesis.BusModels import (
    BusBarTrace,
    DualClockBusConfig,
    DualClockBusReport,
    RobConfig,
    RobGateVerdict,
)


def test_rob_config_extrapolated_pitches_rejects_out_of_range_and_bool() -> None:
    """`RobConfig.extrapolatedPitches` must enforce MIDI range `[0..127]` and reject booleans."""
    with pytest.raises(ValidationError):
        RobConfig(extrapolatedPitches=(-5, 200))
    with pytest.raises(ValidationError):
        RobConfig(extrapolatedPitches=(-1,))
    with pytest.raises(ValidationError):
        RobConfig(extrapolatedPitches=(128,))
    with pytest.raises(ValidationError):
        RobConfig(extrapolatedPitches=(True,))  # type: ignore[arg-type]

    valid = RobConfig(extrapolatedPitches=(0, 21, 78, 108, 127))
    assert valid.extrapolatedPitches == (0, 21, 78, 108, 127)


def test_rob_config_codec_bandwidth_default_and_profile_helper() -> None:
    """Default `codecBandwidthHz` must be active for 88-key piano (`<= 4186.01 Hz`) and aligned to `CodecProfile`."""
    from engine.synthesis.BusModels import resolveRobCodecBandwidthHz

    cfg = RobConfig()
    assert cfg.codecBandwidthHz < 4186.01, (
        f"Default codecBandwidthHz={cfg.codecBandwidthHz} disables G2 guard across all 88 piano keys"
    )
    assert cfg.codecBandwidthHz == pytest.approx(resolveRobCodecBandwidthHz("youtube_opus128", 44100))

    assert resolveRobCodecBandwidthHz("none", 44100) == pytest.approx(22050.0)
    assert resolveRobCodecBandwidthHz("none", 16000) == pytest.approx(8000.0)
    assert resolveRobCodecBandwidthHz("tiktok_aac96", 44100) == pytest.approx(1900.0)

    tikCfg = RobConfig.forCodecProfile("tiktok_aac96", sampleRate=44100)
    assert tikCfg.codecBandwidthHz == pytest.approx(1900.0)

    with pytest.raises(ValueError):
        resolveRobCodecBandwidthHz("unknown_codec", 44100)
    with pytest.raises(ValueError):
        resolveRobCodecBandwidthHz("none", 0)


def test_rob_gate_verdict_alias_finiteness_and_invariants() -> None:
    """`RobGateVerdict` pins `delta_j_rob` wire alias, rejects NaN/Inf, and enforces gate consistency."""
    assert RobGateVerdict.model_fields["deltaJRob"].alias == "delta_j_rob"

    ok = RobGateVerdict(
        committed=True,
        g1GlobalPass=True,
        g2NarrowbandPass=True,
        g3PlayabilityPass=True,
        g4CarryInPass=True,
        jRobBase=1.0,
        jRobSpec=0.75,
        deltaJRob=0.25,
        rCqtFrozenBase=0.30,
        rCqtFrozenSpec=0.22,
    )
    dumped = ok.model_dump()
    assert "delta_j_rob" in dumped and "delta_jrob" not in dumped
    assert dumped["delta_j_rob"] == pytest.approx(0.25)

    # Roundtrip via snake_case wire alias
    reloaded = RobGateVerdict.model_validate(dumped)
    assert reloaded.deltaJRob == pytest.approx(0.25)

    baseKw = dict(
        committed=True,
        g1GlobalPass=True,
        g2NarrowbandPass=True,
        g3PlayabilityPass=True,
        g4CarryInPass=True,
        jRobBase=1.0,
        jRobSpec=0.75,
        deltaJRob=0.25,
        rCqtFrozenBase=0.30,
        rCqtFrozenSpec=0.22,
    )
    for badKey, badVal in (
        ("deltaJRob", float("nan")),
        ("jRobBase", float("inf")),
        ("nextBarRegression", float("nan")),
        ("rCqtFrozenBase", -0.01),
        ("rCqtFrozenSpec", -0.01),
    ):
        with pytest.raises(ValidationError):
            RobGateVerdict(**{**baseKw, badKey: badVal})

    # Inconsistent committed vs gates
    with pytest.raises(ValidationError):
        RobGateVerdict(**{**baseKw, "g1GlobalPass": False, "committed": True})

    # Inconsistent deltaJRob vs jRobBase - jRobSpec
    with pytest.raises(ValidationError):
        RobGateVerdict(**{**baseKw, "deltaJRob": 0.99})


def test_dual_clock_bus_config_safe_defaults_and_cross_field_validators() -> None:
    """`DualClockBusConfig` locks safe defaults and rejects unstable KM or inverted bounds."""
    cfg = DualClockBusConfig()
    assert cfg.enableDiscreteRefinement is False
    assert cfg.enableOuterMs4 is False
    assert cfg.enableFrozenRob is False
    assert cfg.dampingLambda * cfg.operatorStepGamma < 1.0
    assert cfg.minStateScale <= cfg.maxStateScale
    assert cfg.pruneStateRatioMax < cfg.swapStateRatioMax

    # Unstable Krasnoselskii-Mann parameters (lambda * gamma >= 1.0)
    with pytest.raises(ValidationError):
        DualClockBusConfig(operatorStepGamma=1.95, dampingLambda=0.8)
    with pytest.raises(ValidationError):
        DualClockBusConfig(operatorStepGamma=1.0, dampingLambda=1.0)

    # Inverted state scale bounds
    with pytest.raises(ValidationError):
        DualClockBusConfig(minStateScale=3.5, maxStateScale=2.8)

    # Inverted prune/swap state ratio bounds
    with pytest.raises(ValidationError):
        DualClockBusConfig(pruneStateRatioMax=0.55, swapStateRatioMax=0.45)

    # Explicit opt-in remains valid for CoupledGraphRunner / test_wp3
    optIn = DualClockBusConfig(
        dampingLambda=0.5,
        operatorStepGamma=1.90,
        enableDiscreteRefinement=True,
        enableOuterMs4=True,
        enableFrozenRob=True,
    )
    assert optIn.enableFrozenRob is True


def test_bus_bar_trace_literal_stop_reason_and_invariants() -> None:
    """`BusBarTrace.stopReason` enforces `BusStopReason` Literal and rejects invalid spans/history."""
    from engine.synthesis.BusModels import BusStopReason

    assert BusStopReason is not None

    with pytest.raises(ValidationError):
        BusBarTrace(measureNumber=1, startSec=0.0, endSec=2.0, stopReason="typo_invalid")  # type: ignore[arg-type]

    for reason in (
        "clean_freeze",
        "empty_bar_carryover",
        "zero_curvature",
        "monotonic_floor",
        "hysteresis_converged",
        "fixed_point_reached",
        "max_iters",
    ):
        tr = BusBarTrace(measureNumber=1, startSec=0.0, endSec=2.0, stopReason=reason)
        assert tr.stopReason == reason

    with pytest.raises(ValidationError):
        BusBarTrace(measureNumber=1, startSec=2.5, endSec=2.0)
    with pytest.raises(ValidationError):
        BusBarTrace(measureNumber=1, startSec=0.0, endSec=2.0, outerChecked=False, outerRolledBack=True)
    with pytest.raises(ValidationError):
        BusBarTrace(measureNumber=1, startSec=0.0, endSec=2.0, residualHistory=[0.3, float("nan")])
    with pytest.raises(ValidationError):
        BusBarTrace(measureNumber=1, startSec=0.0, endSec=2.0, residualHistory=[0.3, -0.05])


def test_dual_clock_bus_report_cross_field_invariants() -> None:
    """`DualClockBusReport` rejects impossible aggregate counts and mismatched `barTraces`."""
    tr1 = BusBarTrace(measureNumber=1, startSec=0.0, endSec=2.0)

    with pytest.raises(ValidationError):
        DualClockBusReport(totalBars=2, outerBarsChecked=1, outerBarsRolledBack=2)
    with pytest.raises(ValidationError):
        DualClockBusReport(totalBars=1, outerBarsChecked=2)
    with pytest.raises(ValidationError):
        DualClockBusReport(totalBars=1, dirtyBarsProcessed=2)
    with pytest.raises(ValidationError):
        DualClockBusReport(totalBars=2, barTraces=[tr1])

    valid = DualClockBusReport(
        totalBars=1,
        dirtyBarsProcessed=1,
        cleanBarsFrozen=0,
        outerBarsChecked=1,
        outerBarsRolledBack=0,
        barTraces=[tr1],
    )
    assert valid.totalBars == 1

    with pytest.raises(ValidationError):
        BusBarTrace(measureNumber=1, startSec=0.0, endSec=2.0, dirty=True, frozen=True)
    with pytest.raises(ValidationError):
        BusBarTrace(measureNumber=1, startSec=0.0, endSec=2.0, outerMs4ResidualBefore=-0.5)
    with pytest.raises(ValidationError):
        BusBarTrace(measureNumber=1, startSec=0.0, endSec=2.0, outerMs4ResidualAfter=-0.1)
    with pytest.raises(ValidationError):
        DualClockBusReport(totalBars=1, dirtyBarsProcessed=1, cleanBarsFrozen=1)


def test_rf2b3_04_numpy_integer_accepted_and_bool_rejected() -> None:
    """[RF2B3-04] Accept `np.integer` in `RobConfig.extrapolatedPitches` & `resolveRobCodecBandwidthHz`, reject `bool`."""
    import numpy as np
    from engine.synthesis.BusModels import resolveRobCodecBandwidthHz

    cfg = RobConfig(extrapolatedPitches=np.array([21, 108], dtype=np.int64))
    assert cfg.extrapolatedPitches == (21, 108)
    assert all(type(p) is int for p in cfg.extrapolatedPitches)

    bw = resolveRobCodecBandwidthHz("youtube_opus128", np.int64(44100))
    assert bw == pytest.approx(resolveRobCodecBandwidthHz("youtube_opus128", 44100))

    with pytest.raises(ValueError):
        resolveRobCodecBandwidthHz("youtube_opus128", True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RobConfig(extrapolatedPitches=(np.bool_(True),))  # type: ignore[arg-type]
