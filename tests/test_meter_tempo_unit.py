from __future__ import annotations

import math

import numpy as np
import pytest

from engine.structure import analyzeStructure
from engine.structure.MeterTempo import (
    _foldBpmToSweetspot,
    _unbiasedAutocorr,
    buildOverlappingWindows,
    estimateTempoAndMeter,
)
from tests.conftest import SR, synthesizeHarmonicTone


def _makeAccentedPulse(
    pulseBpm: float,
    accents: list[float],
    nCycles: int,
    sr: int = SR,
) -> np.ndarray:
    """Synthesize a clean percussive/harmonic pulse train with explicit per-pulse accent amplitudes."""
    secPerPulse = 60.0 / pulseBpm
    nPulses = len(accents) * nCycles
    totalSec = nPulses * secPerPulse + 0.30
    audio = np.zeros(int(round(totalSec * sr)), dtype=np.float32)
    for i in range(nPulses):
        amp = accents[i % len(accents)]
        midi = 55 if (i % len(accents)) == 0 else 67
        tone = synthesizeHarmonicTone(
            midiPitch=midi,
            durationSec=min(0.14, secPerPulse * 0.45),
            sr=sr,
            amplitude=amp,
            attackSec=0.004,
            releaseSec=0.035,
        )
        i0 = int(round(i * secPerPulse * sr))
        i1 = min(len(audio), i0 + len(tone))
        audio[i0:i1] += tone[: i1 - i0]
    return audio


def test_fx48_fold_bpm_guards_invalid_bounds_and_enforces_range() -> None:
    """FX48.1a: bpmMax<=bpmMin / bpmMax<0 raises ValueError (never infinite-loops) and output stays in [bpmMin, bpmMax]."""
    with pytest.raises(ValueError):
        _foldBpmToSweetspot(120.0, 48.0, -10.0)
    with pytest.raises(ValueError):
        _foldBpmToSweetspot(120.0, 150.0, 80.0)
    with pytest.raises(ValueError):
        _foldBpmToSweetspot(120.0, 100.0, 100.0)
    with pytest.raises(ValueError):
        _foldBpmToSweetspot(120.0, -10.0, 180.0)

    # Narrow range [100, 150] with bpm=90 must still return a value inside [bpmMin, bpmMax]
    resNarrow = _foldBpmToSweetspot(90.0, 100.0, 150.0)
    assert 100.0 <= resNarrow <= 150.0

    # Non-finite bpm must respect defaultBpm (not hardcode 100.0)
    resNan = _foldBpmToSweetspot(float("nan"), 48.0, 180.0, defaultBpm=64.0)
    assert math.isclose(resNan, 64.0, abs_tol=1e-6)


def test_fx48_estimate_tempo_syncs_beat_times_when_folded() -> None:
    """FX48.1b: Folding bpm by 0.5x or 2x must synchronize beatTimesSec so median IBI matches 60/bpm."""
    # Fast pulse at 200 BPM folded into [48, 150] -> ~100 BPM; beats must be decimated to ~0.60 s spacing!
    fastAudio = _makeAccentedPulse(pulseBpm=200.0, accents=[0.50, 0.18, 0.30, 0.18], nCycles=8)
    bpmFast, _, _, beatsFast = estimateTempoAndMeter(
        fastAudio, SR, defaultBpm=100.0, bpmMin=48.0, bpmMax=150.0
    )
    assert 48.0 <= bpmFast <= 150.0
    assert len(beatsFast) >= 8
    medIbiFast = float(np.median(np.diff(beatsFast)))
    expectedIbiFast = 60.0 / bpmFast
    assert abs(medIbiFast - expectedIbiFast) / expectedIbiFast < 0.20, (
        f"Octave desync on halved BPM: bpm={bpmFast:.2f} (expected IBI={expectedIbiFast:.3f}s) "
        f"vs median beat diff={medIbiFast:.3f}s"
    )

    # Slow pulse at 50 BPM folded into [75, 160] -> ~100 BPM; beats must be subdivided to ~0.60 s spacing!
    slowAudio = _makeAccentedPulse(pulseBpm=50.0, accents=[0.50, 0.20, 0.30, 0.20], nCycles=4)
    bpmSlow, _, _, beatsSlow = estimateTempoAndMeter(
        slowAudio, SR, defaultBpm=100.0, bpmMin=75.0, bpmMax=160.0
    )
    assert 75.0 <= bpmSlow <= 160.0
    assert len(beatsSlow) >= 12
    medIbiSlow = float(np.median(np.diff(beatsSlow)))
    expectedIbiSlow = 60.0 / bpmSlow
    assert abs(medIbiSlow - expectedIbiSlow) / expectedIbiSlow < 0.20, (
        f"Octave desync on doubled BPM: bpm={bpmSlow:.2f} (expected IBI={expectedIbiSlow:.3f}s) "
        f"vs median beat diff={medIbiSlow:.3f}s"
    )


def test_fx48_meter_unbiased_autocorr_and_6_8_vs_3_4() -> None:
    """FX48.2a: Normalize lag autocorrelation (remove +20% lag-3 bias) and classify 6/8 without mislabeling as 3/4."""
    # Direct term-count bias check at N=9: pure period-4 vs period-3 both reach exact 1.000 (0% lag-3 inflation!)
    p4 = np.array([1.0, -0.33, -0.33, -0.33, 1.0, -0.33, -0.33, -0.33, 1.0], dtype=np.float64)
    p3 = np.array([1.0, -0.5, -0.5, 1.0, -0.5, -0.5, 1.0, -0.5, -0.5], dtype=np.float64)
    assert math.isclose(_unbiasedAutocorr(p4, 4), 1.0, abs_tol=1e-6)
    assert math.isclose(_unbiasedAutocorr(p3, 3), 1.0, abs_tol=1e-6)

    # Compound 6/8 eighth-note pulse at 156 BPM: strong beat 1 (0.55), medium beat 4 (0.30), weak 2/3/5/6 (0.10)
    audio68 = _makeAccentedPulse(
        pulseBpm=156.0,
        accents=[0.55, 0.10, 0.10, 0.30, 0.10, 0.10],
        nCycles=6,
    )
    _, num68, den68, beats68 = estimateTempoAndMeter(
        audio68, SR, defaultBpm=156.0, bpmMin=48.0, bpmMax=180.0
    )
    assert (num68, den68) == (6, 8), f"Expected 6/8, got {num68}/{den68} (nBeats={len(beats68)})"

    # True 3/4 waltz at 108 BPM with uniform bar downbeats must still be 3/4
    audio34 = _makeAccentedPulse(pulseBpm=108.0, accents=[0.48, 0.14, 0.14], nCycles=8)
    _, num34, den34, _ = estimateTempoAndMeter(audio34, SR, defaultBpm=108.0)
    assert (num34, den34) == (3, 4), f"Expected 3/4, got {num34}/{den34}"


def test_fx48_silence_no_fake_beats_and_input_guards(tmp_path) -> None:
    """FX48.2b: Long silence returns empty beats (not 100 synthetic beats); stereo/int16/NaN/sr<=0/hop<=0 guarded."""
    silent60s = np.zeros(SR * 60, dtype=np.float32)
    bpmSil, numSil, denSil, beatsSil = estimateTempoAndMeter(silent60s, SR, defaultBpm=96.0)
    assert beatsSil == [], f"Silence must not fabricate {len(beatsSil)} synthetic beats"
    assert math.isclose(bpmSil, 96.0, abs_tol=1e-6)
    assert (numSil, denSil) == (4, 4)

    with pytest.raises(ValueError):
        estimateTempoAndMeter(np.zeros(1000, dtype=np.float32), 0)
    with pytest.raises(ValueError):
        estimateTempoAndMeter(np.zeros(1000, dtype=np.float32), SR, hopLength=0)
    with pytest.raises(ValueError):
        estimateTempoAndMeter(np.zeros(1000, dtype=np.float32), SR, defaultBpm=-5.0)

    # Stereo 2D (N, 2) + int16 + NaN contamination must all succeed cleanly without crashing or NaN outputs
    monoPulse = _makeAccentedPulse(pulseBpm=112.0, accents=[0.45, 0.16, 0.25, 0.16], nCycles=4)
    stereoPulse = np.column_stack([monoPulse, monoPulse * 0.8])
    bpmSt, _, _, beatsSt = estimateTempoAndMeter(stereoPulse, SR)
    assert math.isfinite(bpmSt) and len(beatsSt) >= 8

    int16Pulse = np.clip(monoPulse * 32767.0, -32768, 32767).astype(np.int16)
    bpmI16, _, _, beatsI16 = estimateTempoAndMeter(int16Pulse, SR)
    assert math.isfinite(bpmI16) and len(beatsI16) >= 8

    nanPulse = monoPulse.copy()
    nanPulse[123] = np.nan
    nanPulse[456] = np.inf
    bpmNan, _, _, beatsNan = estimateTempoAndMeter(nanPulse, SR)
    assert math.isfinite(bpmNan) and all(math.isfinite(b) for b in beatsNan) and len(beatsNan) >= 8

    # analyzeStructure must also accept stereo 2D audio cleanly
    smap = analyzeStructure(stereoPulse, SR, sourcePath=tmp_path / "stereo.wav")
    assert smap.durationSec > 5.0 and len(smap.segments) >= 1
    assert smap.beatTimesSec == sorted(bt for s in smap.segments for bt in s.beatTimesSec) and len(smap.beatTimesSec) >= 8


def test_fx48_build_overlapping_windows_den_endbeat_and_guards() -> None:
    """FX48.3: Honor timeSigDen (6/8 != 6/4), clip endBeat accurately, guard NaN/0, and keep label consistent."""
    # 6/8 @ 120 BPM: eighth-note unit is 0.25s -> 6/8 bar window = 1.50s (NOT 3.00s like 6/4!)
    win68 = buildOverlappingWindows(0.0, 6.0, tempoBpm=120.0, timeSigNum=6, timeSigDen=8, hopBeats=1)
    win64 = buildOverlappingWindows(0.0, 6.0, tempoBpm=120.0, timeSigNum=6, timeSigDen=4, hopBeats=1)
    assert abs((win68[0].endSec - win68[0].startSec) - 1.5) < 1e-3
    assert abs((win64[0].endSec - win64[0].startSec) - 3.0) < 1e-3
    assert win68[0].label == "1/8-7/8"
    assert abs(win68[1].startSec - 0.25) < 1e-3

    # 2/2 @ 100 BPM: half-note unit is 1.20s -> 2/2 bar window = 2.40s
    win22 = buildOverlappingWindows(0.0, 6.0, tempoBpm=100.0, timeSigNum=2, timeSigDen=2, hopBeats=1)
    assert abs((win22[0].endSec - win22[0].startSec) - 2.4) < 1e-3
    assert win22[0].label == "1/2-3/2"

    # Clipped segment: 1.2 s @ 120 BPM in 4/4 is 2.4 beats, NOT 4.0 beats!
    winClip = buildOverlappingWindows(0.0, 1.2, tempoBpm=120.0, timeSigNum=4, timeSigDen=4, hopBeats=1)
    assert len(winClip) == 1
    assert math.isclose(winClip[0].endSec, 1.2, abs_tol=1e-4)
    assert math.isclose(winClip[0].endBeat, 2.4, abs_tol=1e-3), f"Expected clipped endBeat=2.4, got {winClip[0].endBeat}"
    assert winClip[0].label == "1/4-3.4/4"

    # NaN tempo must return [] (never BeatWindow(startSec=nan))
    assert buildOverlappingWindows(0.0, 4.0, tempoBpm=float("nan")) == []
    assert buildOverlappingWindows(0.0, float("nan"), tempoBpm=120.0) == []

    # Invalid timeSigDen=0 / timeSigNum=0 / hopBeats=0 must fail loud with ValueError
    with pytest.raises(ValueError):
        buildOverlappingWindows(0.0, 4.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=0)
    with pytest.raises(ValueError):
        buildOverlappingWindows(0.0, 4.0, tempoBpm=120.0, timeSigNum=0, timeSigDen=4)
    with pytest.raises(ValueError):
        buildOverlappingWindows(0.0, 4.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=4, hopBeats=0)


def test_rfb2_6_8_quarter_note_bpm_ssot_and_uint8_silent_pcm() -> None:
    """RFB2-02 (B2-03, B2-04): 6/8 returns quarter-note BPM matching BarGridSSOT/windows, & uint8 128 silence is empty."""
    from engine.structure.BarGridSSOT import beatsPerBarForMeter

    # 1. Compound 6/8 eighth-note pulse at 156 BPM -> 1 bar = 6 * (60/156) = 2.3077s, quarter-note BPM ~ 78.0
    audio68 = _makeAccentedPulse(
        pulseBpm=156.0,
        accents=[0.55, 0.10, 0.10, 0.30, 0.10, 0.10],
        nCycles=6,
    )
    bpm68, num68, den68, beats68 = estimateTempoAndMeter(
        audio68, SR, defaultBpm=156.0, bpmMin=48.0, bpmMax=180.0
    )
    assert (num68, den68) == (6, 8)
    expectedBarDur = 6.0 * (60.0 / 156.0)
    win68 = buildOverlappingWindows(0.0, 10.0, tempoBpm=bpm68, timeSigNum=num68, timeSigDen=den68)
    ssotBarDur = beatsPerBarForMeter(num68, den68) * (60.0 / bpm68)
    assert abs((win68[0].endSec - win68[0].startSec) - expectedBarDur) / expectedBarDur < 0.08, (
        f"6/8 window bar duration {win68[0].endSec - win68[0].startSec:.3f}s != {expectedBarDur:.3f}s (bpm={bpm68})"
    )
    assert abs(ssotBarDur - (win68[0].endSec - win68[0].startSec)) < 1e-3
    assert len(beats68) >= 12

    # 2. Unsigned 8-bit silent PCM (midpoint 128) must normalize to 0.0 and produce empty beats
    silentUint8 = np.full(SR * 2, 128, dtype=np.uint8)
    _, numU8, denU8, beatsU8 = estimateTempoAndMeter(silentUint8, SR, defaultBpm=100.0)
    assert beatsU8 == [] and (numU8, denU8) == (4, 4)
