from __future__ import annotations

import math
import time

import numpy as np
import pytest
from pydantic import ValidationError

from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.synthesis.SphereManifold import (
    SphereBarNode,
    VirtualAcousticMixTarget,
    _buildBarNodes,
    _buildVirtualAcousticMix,
    _compute3bandSpectralProfile,
    _extractBarRmsAndSpans,
    _indexNotesByBar,
    buildSphereEmotionalManifold,
)


def _mkGraph(
    *,
    presetName: str = "solo_piano",
    durationSec: float = 16.0,
    tempoBpm: float = 120.0,
    beatTimesSec: list[float] | None = None,
    leadInSec: float = 0.0,
    notes: list[NoteEvent] | None = None,
) -> CandidateNoteGraph:
    return CandidateNoteGraph(
        presetName=presetName,
        durationSec=durationSec,
        tempoBpm=tempoBpm,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=beatTimesSec or [],
        leadInSec=leadInSec,
        notes=notes or [],
    )


def test_no_1bar_collapse_when_beat_times_missing() -> None:
    sr = 44100
    # 16s at 120 BPM (4/4) -> 32 beats, 8 bars (not collapsed to 1 beat / 1 bar!)
    t = np.arange(sr * 16, dtype=np.float64) / sr
    audio = (0.15 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    g = _mkGraph(durationSec=16.0, tempoBpm=120.0, beatTimesSec=[])

    updated, prof = buildSphereEmotionalManifold(g, audio, sampleRate=sr)
    assert prof.totalBeats == 32
    assert prof.totalBars == 8
    assert len(prof.bars) == 8
    assert len(updated.beatTemposBpm) == 32


def test_anacrusis_stays_in_bar1_static_chord_slope_zero_and_fast_index() -> None:
    # (a) Anacrusis note before bar 1 start must land in Bar 1, NEVER wrap to last bar (Bar 4)!
    barSpans = [(0.5, 2.5), (2.5, 4.5), (4.5, 6.5), (6.5, 8.5)]
    pickup = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.15, offsetSec=0.45, velocity=80)
    midNote = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=3.0, offsetSec=3.5, velocity=80)
    byBar = _indexNotesByBar([pickup, midNote], barSpans, nBars=4)
    assert pickup in byBar.get(1, [])
    assert pickup not in byBar.get(4, [])
    assert midNote in byBar.get(2, [])

    # (b) Static simultaneous chords must have pitchSlope == 0.0 regardless of note ordering!
    chordA = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.5, offsetSec=1.0, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=84, onsetSec=0.5, offsetSec=1.0, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=1.5, offsetSec=2.0, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=84, onsetSec=1.5, offsetSec=2.0, velocity=80),
    ]
    chordB = list(reversed(chordA))
    rmsArr = np.array([-20.0, -20.0], dtype=np.float64)
    nodesA, _, _ = _buildBarNodes(2, 4, [120.0] * 8, 120.0, rmsArr, -20.0, 1.0, -20.0, {1: chordA})
    nodesB, _, _ = _buildBarNodes(2, 4, [120.0] * 8, 120.0, rmsArr, -20.0, 1.0, -20.0, {1: chordB})
    assert nodesA[0].phiRad == pytest.approx(0.0, abs=1e-4)
    assert nodesB[0].phiRad == pytest.approx(0.0, abs=1e-4)

    # (c) O(N log M) indexing: 5000 notes x 500 bars must finish well under 0.15s
    manySpans = [(i * 2.0, (i + 1) * 2.0) for i in range(500)]
    manyNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=(i % 1000) * 0.99, offsetSec=(i % 1000) * 0.99 + 0.2)
        for i in range(5000)
    ]
    t0 = time.perf_counter()
    indexed = _indexNotesByBar(manyNotes, manySpans, nBars=500)
    elapsed = time.perf_counter() - t0
    assert sum(len(v) for v in indexed.values()) == 5000
    assert elapsed < 0.15


def test_harmonic_mean_tempo_no_arithmetic_bias() -> None:
    # Audit #55: bar with fermata [120, 120, 120, 20] -> actual duration 4.5s -> true harmonic mean = 53.33 BPM!
    # Arithmetic mean gives 95.00 BPM (+78% overestimate!).
    beatBpms = [120.0, 120.0, 120.0, 20.0]
    rmsArr = np.array([-20.0], dtype=np.float64)
    nodes, _, _ = _buildBarNodes(1, 4, beatBpms, 120.0, rmsArr, -20.0, 1.0, -20.0, {})
    assert nodes[0].meanBpm == pytest.approx(53.33, abs=0.05)


def test_stereo_audio_silence_no_treble_boost_and_orchestra_no_piano_eq() -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    mono = (0.2 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)

    # (a) Stereo (N, 2) and (2, N) must not crash and must match mono profile
    ref = _compute3bandSpectralProfile(mono, sr)
    stereoNL = np.column_stack([mono, mono])
    stereoLN = np.vstack([mono, mono])
    profNL = _compute3bandSpectralProfile(stereoNL, sr)
    profLN = _compute3bandSpectralProfile(stereoLN, sr)
    assert profNL == pytest.approx(ref, rel=1e-4)
    assert profLN == pytest.approx(ref, rel=1e-4)

    # (b) Silence must NOT inject +1.51 dB treble boost!
    gPiano = _mkGraph(presetName="solo_piano", durationSec=2.0)
    mixSil = _buildVirtualAcousticMix(np.zeros(sr * 2, dtype=np.float32), sr, None, gPiano, None)
    assert mixSil.lowShelfDb == pytest.approx(0.0, abs=1e-4)
    assert mixSil.midGainDb == pytest.approx(0.0, abs=1e-4)
    assert mixSil.trebleShelfDb == pytest.approx(0.0, abs=1e-4)

    # (c) Orchestra/non-piano without referenceDryAudio must NOT apply grand-piano EQ coloration!
    hiTone = (0.2 * np.sin(2.0 * math.pi * 3500.0 * t)).astype(np.float32)
    gOrch = _mkGraph(presetName="full_orchestra", durationSec=2.0)
    mixOrch = _buildVirtualAcousticMix(hiTone, sr, None, gOrch, None)
    assert mixOrch.lowShelfDb == pytest.approx(0.0, abs=1e-4)
    assert mixOrch.midGainDb == pytest.approx(0.0, abs=1e-4)
    assert mixOrch.trebleShelfDb == pytest.approx(0.0, abs=1e-4)


def test_tacet_excluded_leadin_respected_nan_and_frozen_models() -> None:
    sr = 44100

    # (a) FrozenCamelModel immutability + NaN rejection
    node = SphereBarNode(
        measureNumber=1, thetaRad=1.57, phiRad=0.0, radius=0.8, meanBpm=120.0, beatBpms=[120.0]
    )
    mix = VirtualAcousticMixTarget()
    with pytest.raises(ValidationError):
        node.meanBpm = 90.0  # type: ignore[misc]
    with pytest.raises(ValidationError):
        mix.reverbAuxSend = 0.9  # type: ignore[misc]
    with pytest.raises(ValidationError):
        VirtualAcousticMixTarget(hallRt60Sec=float("nan"))

    # (b) Guard sampleRate <= 0 and NaN audio (fail-loud ValueError, no ZeroDivisionError or silent NaN!)
    with pytest.raises(ValueError):
        _compute3bandSpectralProfile(np.ones(8192, dtype=np.float32), sampleRate=0)
    badAudio = np.ones(8192, dtype=np.float32)
    badAudio[100] = float("nan")
    with pytest.raises(ValueError):
        buildSphereEmotionalManifold(_mkGraph(durationSec=2.0), badAudio, sampleRate=sr)

    # (c) Respect leadInSec in fallback bar spans & don't repeat last audio sample past EOF
    gLead = _mkGraph(durationSec=10.0, tempoBpm=120.0, beatTimesSec=[], leadInSec=1.5)
    shortAudio = np.full(sr * 3, 0.25, dtype=np.float32)  # ends at 3.0s
    rmsArr, spans = _extractBarRmsAndSpans(gLead, shortAudio, sr, nBars=4, beatsPerBar=4, tailDt=0.5)
    assert spans[0][0] == pytest.approx(1.5, abs=1e-4)
    # Bar 3 starts at 5.5s (past 3.0s EOF) -> must be true silence (-100 dB), not 0.25 (-12 dB)!
    assert rmsArr[2] <= -95.0

    # (d) Tacet bars excluded from rmsP10/dynamicRangeDb & masterVolumeDb!
    # 10 bars (20s): 3 bars pure silence (tacet), 7 bars steady -19 dBFS tone (~0.1122 RMS)
    nSec = 20
    audioTacet = np.zeros(sr * nSec, dtype=np.float32)
    tAct = np.arange(sr * 14, dtype=np.float64) / sr
    # RMS of A*sin is A/sqrt(2); for -19 dBFS (RMS=0.1122), A = 0.1122 * sqrt(2)
    amp = (10.0 ** (-19.0 / 20.0)) * math.sqrt(2.0)
    audioTacet[sr * 6 :] = (amp * np.sin(2.0 * math.pi * 440.0 * tAct)).astype(np.float32)
    gTacet = _mkGraph(durationSec=float(nSec), tempoBpm=120.0, beatTimesSec=[k * 0.5 for k in range(40)])
    _, profTacet = buildSphereEmotionalManifold(gTacet, audioTacet, sampleRate=sr)
    # Dynamic range of steady active bars must be small (<= 5 dB), NOT exploded to ~80 dB by 30% tacet bars!
    assert profTacet.dynamicRangeDb < 5.0
    # Active audio is -19 dBFS, so masterVolumeDb must stay near 0.0 dB (NOT dragged down by silence!)
    assert abs(profTacet.acousticMix.masterVolumeDb) < 0.5


def test_time_conserving_outlier_fermata_tail_and_zero_den_hall_guards() -> None:
    from engine.synthesis.SphereManifold import _computeBeatTemposFromGrid, _resolveHallScalars

    # (a) Single-beat jitter outlier smoothing conserves cumulative time across beats!
    # Beats at 120 BPM (0.5s), with one jitter spike at beat 2 (0.28s -> 214 BPM)
    dts = [0.5, 0.5, 0.28, 0.5, 0.5]
    bts = [0.0]
    for dt in dts:
        bts.append(bts[-1] + dt)
    bpms = _computeBeatTemposFromGrid(bts, fallbackBpm=120.0, fermataMeasures=set(), beatsPerBar=4)
    # Sum of first 5 beat durations from smoothed BPMs must stay within 15ms of sum(dts)
    origDur = sum(dts)
    smoothDur = sum(60.0 / b for b in bpms[:5])
    assert abs(smoothDur - origDur) < 0.02

    # (b) Fermata at beat n-2 must NOT leak 15 BPM onto the final beat!
    fermBts = [0.0, 0.5, 1.0, 1.5, 5.5]  # 4 intervals; beat index 3 (measure 1 beat 4) is 4.0s fermata
    fermBpms = _computeBeatTemposFromGrid(fermBts, fallbackBpm=120.0, fermataMeasures={1}, beatsPerBar=4)
    assert fermBpms[3] == pytest.approx(15.0, abs=0.1)
    assert fermBpms[4] > 100.0

    # (c) Safe hallProfile parsing (None/str fallback, NaN raises ValueError) & timeSigDen==0 guard
    gBadHall = CandidateNoteGraph.model_construct(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=0,
        beatTimesSec=[],
        leadInSec=0.0,
        notes=[],
        formMarkers=[],
        hallProfile={"rt60_sec": None, "wet_dry_ratio": "bad", "hf_damping_ratio": 0.7},
    )
    assert _resolveHallScalars(None, gBadHall) == pytest.approx((1.2, 0.30, 0.7))
    gNanHall = gBadHall.model_copy(update={"hallProfile": {"rt60_sec": float("nan")}})
    with pytest.raises(ValueError):
        _resolveHallScalars(None, gNanHall)

    # timeSigDen==0 via model_construct must not raise ZeroDivisionError
    _, profDen0 = buildSphereEmotionalManifold(gBadHall, np.zeros(44100 * 4, dtype=np.float32), sampleRate=44100)
    assert profDen0.totalBars >= 1


def test_rf2b3_20_compound_and_odd_eighth_meters_and_bool_sr_nan_beats() -> None:
    """[RF2B3-20] Compound & odd /8 bar counts match BarGridSSOT; bool sampleRate & NaN beats raise ValueError."""
    from engine.synthesis.SphereManifold import _computeBeatTemposFromGrid

    sr = 44100
    cases = [
        (6, 8, [round(0.75 * k, 4) for k in range(8)], 6.0, 4),
        (6, 8, [round(0.25 * k, 4) for k in range(24)], 6.0, 4),
        (9, 8, [round(0.75 * k, 4) for k in range(12)], 9.0, 4),
        (12, 8, [round(0.75 * k, 4) for k in range(16)], 12.0, 4),
        (7, 8, [round(0.25 * k, 4) for k in range(14)], 3.5, 2),
    ]
    for num, den, bts, dur, expBars in cases:
        g = CandidateNoteGraph(
            presetName="solo_piano", durationSec=dur, tempoBpm=120.0,
            timeSigNum=num, timeSigDen=den, beatTimesSec=bts,
        )
        audio = np.zeros(int(sr * dur), dtype=np.float32)
        _, prof = buildSphereEmotionalManifold(g, audio, sampleRate=sr)
        assert prof.totalBars == expBars, f"{num}/{den} (len={len(bts)}): got {prof.totalBars} bars, expected {expBars}"

    # [RF2B3-20b] bool sampleRate and NaN beatTimesSec must raise ValueError
    gSimple = _mkGraph(durationSec=2.0, tempoBpm=120.0, beatTimesSec=[0.0, 0.5, 1.0, 1.5])
    with pytest.raises(ValueError):
        buildSphereEmotionalManifold(gSimple, np.zeros(sr * 2, dtype=np.float32), sampleRate=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _computeBeatTemposFromGrid([0.0, float("nan"), 1.0, 1.5], fallbackBpm=120.0, fermataMeasures=set(), beatsPerBar=4)

