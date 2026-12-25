from __future__ import annotations

import math

import pytest

from engine.dna.BarPackerFeatures import (
    _DYN_TO_NORM,
    _buildBasis1,
    _buildBasis2,
    _buildBasis3,
    _computeContourAndIntervals,
    _computeHarmonicTension,
    _computeSyncopationRatio,
    computeLogNoteDensity,
    computeOnsetClusterPolyphony,
    computeRelRegisterNorm,
)
from engine.Schema import DeTailRecord, HairpinEvent, InstrumentSpec, NoteEvent, TempoCurveEvent


def _note(
    pitch: int,
    onset: float,
    offset: float,
    *,
    inst: str = "piano_rh",
    voice: int = 1,
    dynamic: str = "mf",
) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=offset,
        velocity=80,
        voice=voice,
        dynamic=dynamic,
    )


def test_fx153_1_chord_sawtooth_voice2_fallback_and_true_syncopation() -> None:
    """FX153.1: Repeated chords yield repeat=1.0 (no sawtooth), voice-2 fallback works, Bach 16th syncopation < 0.15."""
    # (a) 4 identical C-major chords [C4, E4, G4, C5] in voice=1 -> repeat=1.0, up=0, down=0, leap=0
    chords = [
        _note(p, t, t + 0.45, voice=1)
        for t in (0.0, 0.5, 1.0, 1.5)
        for p in (60, 64, 67, 72)
    ]
    chordsSorted = sorted(chords, key=lambda n: (n.onsetSec, -n.midiPitch))
    up, down, rep, step, leap, hist = _computeContourAndIntervals(chordsSorted)
    assert rep == pytest.approx(1.0, abs=1e-6), f"Repeated C-major chords corrupted by sawtooth: rep={rep}, down={down}"
    assert up == 0.0 and down == 0.0 and leap == 0.0, f"Expected zero up/down/leap, got {(up, down, leap)}"
    assert hist[0] == pytest.approx(1.0, abs=1e-6) and sum(hist) <= 1.0001

    # (b) 1 held note in voice=1 + 15 moving ascending notes in voice=2 MUST NOT zero out contour
    heldV1 = [_note(48, 0.0, 2.0, voice=1)]
    movingV2 = [_note(60 + i, round(0.125 * i, 4), round(0.125 * i + 0.10, 4), voice=2) for i in range(15)]
    up2, down2, rep2, step2, leap2, hist2 = _computeContourAndIntervals(
        sorted(heldV1 + movingV2, key=lambda n: (n.onsetSec, -n.midiPitch))
    )
    assert up2 == pytest.approx(1.0, abs=1e-6), f"1 held voice-1 note wiped out 15 moving voice-2 notes: up={up2}"
    assert step2 == pytest.approx(1.0, abs=1e-6) and sum(hist2) == pytest.approx(1.0, abs=1e-5)

    # (c) Straight Bach 16th-note & 8th-note runs are NOT syncopated (< 0.15, previously 0.75 & 0.50!)
    bach16 = [_note(60 + (i % 8), i * 0.125, (i + 1) * 0.125) for i in range(16)]
    bach8 = [_note(60 + (i % 8), i * 0.25, (i + 1) * 0.25) for i in range(8)]
    assert _computeSyncopationRatio(bach16, barStart=0.0, secPerBeat=0.5) < 0.15
    assert _computeSyncopationRatio(bach8, barStart=0.0, secPerBeat=0.5) < 0.15

    # True syncopation (off-beat attacks tied across unattacked strong beats) MUST score high
    syncNotes = [
        _note(64, 0.25, 0.75),  # 0.5..1.5 beats (crosses unattacked beat 1)
        _note(65, 0.75, 1.25),  # 1.5..2.5 beats (crosses unattacked beat 2)
        _note(67, 1.25, 1.75),  # 2.5..3.5 beats (crosses unattacked beat 3)
    ]
    assert _computeSyncopationRatio(syncNotes, barStart=0.0, secPerBeat=0.5) >= 0.85
    # Empty seq guard (no ZeroDivisionError)
    assert _computeSyncopationRatio([], barStart=0.0, secPerBeat=0.5) == 0.0


def test_fx153_2_polyphony_sort_sustained_harmonic_unique_and_duty_union() -> None:
    """FX153.2: Unsorted monophonic polyphony==0, sustained counterpoint >0, unique i<j tension, interval-union duty."""
    # (a) Unsorted 100% monophonic melody MUST return 0.0 (previously returned 1.0!)
    unsortedMono = [
        _note(67, 1.5, 1.9),
        _note(60, 0.0, 0.4),
        _note(64, 1.0, 1.4),
        _note(62, 0.5, 0.9),
    ]
    assert computeOnsetClusterPolyphony(unsortedMono) == 0.0, "Unsorted monophonic melody produced fake polyphony!"

    # Sustained 2-voice counterpoint inside voice=1 (overlapping [onset, offset]) MUST be > 0.0
    counterpoint = [
        _note(48, 0.0, 2.0, voice=1),
        _note(64, 0.5, 1.0, voice=1),
        _note(65, 1.0, 1.5, voice=1),
        _note(67, 1.5, 2.0, voice=1),
    ]
    assert computeOnsetClusterPolyphony(counterpoint) > 0.25, "Sustained voice=1 counterpoint missed!"

    # (b) _computeHarmonicTension counts unique pairs (i < j), no 2x intra-instrument double-counting!
    # RH=[C4(60), G4(67)] (1 consonant P5 pair) + LH=[Db3(49)] (2 hard dissonances: m2 & tritone) -> exact 2/3 = 0.6667
    rh = [_note(60, 0.0, 1.0, inst="piano_rh"), _note(67, 0.0, 1.0, inst="piano_rh")]
    lh = [_note(49, 0.0, 1.0, inst="piano_lh")]
    tension = _computeHarmonicTension(rh, rh + lh)
    assert tension == pytest.approx(2.0 / 3.0, abs=1e-4), f"Intra-inst 2x double-count distorted tension: {tension}"

    # (c) durationDutyCycle uses interval union: 4-note staccato chord (0.0..0.5s in 2.0s bar) -> 0.25, NOT 1.0!
    staccChord = [_note(p, 0.0, 0.5) for p in (60, 64, 67, 72)]
    b2 = _buildBasis2(staccChord, 0.0, 2.0, "piano_rh", hairpins=[], tempoCurves=[], mixerGain=1.0)
    assert b2.durationDutyCycle == pytest.approx(0.25, abs=1e-4), f"Overlap sum inflated dutyCycle: {b2.durationDutyCycle}"

    # Hidden sphere_perform hairpin ignored + longest overlapping tempoCurve wins
    hiddenHp = [HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=0.0, endSec=2.0, hidden=True)]
    curves = [
        TempoCurveEvent(label="rit.", startSec=0.0, endSec=0.01, startBpm=120.0, endBpm=115.0),
        TempoCurveEvent(label="accel.", startSec=0.02, endSec=2.0, startBpm=115.0, endBpm=130.0),
    ]
    b2H = _buildBasis2(staccChord, 0.0, 2.0, "piano_rh", hairpins=hiddenHp, tempoCurves=curves, mixerGain=float("nan"))
    assert b2H.hasCrescendo == 0.0, "Hidden hairpin leaked into Basis2!"
    assert b2H.tempoCurveNorm == 1.0, f"10ms rit. tail clobbered 1.98s accel.: {b2H.tempoCurveNorm}"
    assert b2H.mixerGainNorm == pytest.approx(0.5, abs=1e-4), f"NaN mixerGain leaked: {b2H.mixerGainNorm}"


def test_fx153_3_eight_level_dynamics_and_basis3_rh_vs_lh_register() -> None:
    """FX153.3: Full 8-level ppp..fff dynamics, Basis3 differentiates actual RH vs LH register, clamps harmonics, guards NaN."""
    # (a) Full 8-level _DYN_TO_NORM strictly monotonic from ppp (0.0) to fff (1.0)
    levels = ("ppp", "pp", "p", "mp", "mf", "f", "ff", "fff")
    for lvl in levels:
        assert lvl in _DYN_TO_NORM, f"Missing dynamic level {lvl!r} in _DYN_TO_NORM"
    vals = [_DYN_TO_NORM[lvl] for lvl in levels]
    assert vals[0] == pytest.approx(0.0, abs=1e-6) and vals[-1] == pytest.approx(1.0, abs=1e-6)
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)), f"Non-monotonic _DYN_TO_NORM: {vals}"

    b2PppPp = _buildBasis2(
        [_note(60, 0.0, 0.5, dynamic="ppp"), _note(62, 0.5, 1.0, dynamic="pp")],
        0.0, 2.0, "piano_rh", hairpins=[], tempoCurves=[], mixerGain=1.0,
    )
    assert b2PppPp.dynamicLevelNorm < 0.2, f"ppp/pp inflated dynamicLevelNorm={b2PppPp.dynamicLevelNorm}"
    assert b2PppPp.dynamicVariance < 0.3, f"ppp/pp produced fake extreme variance={b2PppPp.dynamicVariance}"

    # (b) _buildBasis3 differentiates actual piano_rh (C6=84) vs piano_lh (C2=36) when uncalibrated (recMap={})
    rhSpec = InstrumentSpec(
        id="piano_rh", name="Piano RH", abbreviation="Pno.", musicxmlSound="keyboard.piano",
        midiProgram=1, family="keyboard", midiMin=21, midiMax=108,
    )
    lhSpec = InstrumentSpec(
        id="piano_lh", name="Piano LH", abbreviation="Pno.", musicxmlSound="keyboard.piano",
        midiProgram=1, family="keyboard", midiMin=21, midiMax=108,
    )
    b3Rh = _buildBasis3(rhSpec, [_note(84, 0.0, 1.0, inst="piano_rh")], recMap={})
    b3Lh = _buildBasis3(lhSpec, [_note(36, 0.0, 1.0, inst="piano_lh")], recMap={})
    assert b3Rh.registerNorm > b3Lh.registerNorm + 0.4, f"Uncalibrated RH vs LH identical: {b3Rh.registerNorm} vs {b3Lh.registerNorm}"
    assert b3Rh.spectralCentroidLogNorm > b3Lh.spectralCentroidLogNorm + 0.3
    assert b3Rh.toArray().shape == (16,)

    # Unclamped/NaN harmonicRatios in DeTailRecord must be sanitized to finite [0, 1]
    badRec = DeTailRecord.model_construct(
        instrumentId="piano_rh", midiPitch=84, dynamic="mf", spectralCentroidHz=2000.0,
        tailDecaySec=0.8, harmonicRatios=[1.0, 2.5, float("nan"), -0.5, 0.2, 0.1, 0.05, 0.02],
        sampleRate=44100, cqtBins=84, binsPerOctave=12,
    )
    b3Clamped = _buildBasis3(rhSpec, [_note(84, 0.0, 1.0, inst="piano_rh")], recMap={("piano_rh", 84): badRec})
    assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in b3Clamped.harmonicProfile8)

    # (c) Basis1/Basis2/Basis3 dimension invariants (20D / 12D / 16D -> 48D total) & NaN guards
    b1 = _buildBasis1([_note(60, 0.0, 0.5)], [_note(60, 0.0, 0.5)], 0.0, 0.5, 4.0, {0, 2, 4, 5, 7, 9, 11}, 0.0)
    assert b1.toArray().shape == (20,)
    assert b2PppPp.toArray().shape == (12,)
    assert b3Rh.toArray().shape == (16,)
    with pytest.raises(ValueError):
        computeRelRegisterNorm([float("nan")], rhSpec)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        computeLogNoteDensity(10, float("nan"))


def test_rf2b4_31_legato_monophonic_overlap_returns_zero_while_counterpoint_positive() -> None:
    """[RF2B4-31|HIGH] 50ms legato overlap on 500ms 1-voice melody must return 0.0; sustained counterpoint stays >0.25."""
    legatoMono = [
        _note(60, 0.00, 0.55, voice=1),
        _note(62, 0.50, 1.05, voice=1),
        _note(64, 1.00, 1.55, voice=1),
        _note(65, 1.50, 2.05, voice=1),
    ]
    assert computeOnsetClusterPolyphony(legatoMono) == 0.0, (
        f"Legato 50ms overlap faked polyphony: {computeOnsetClusterPolyphony(legatoMono)}"
    )
    counterpoint = [
        _note(48, 0.0, 2.0, voice=1),
        _note(64, 0.5, 1.0, voice=1),
        _note(65, 1.0, 1.5, voice=1),
        _note(67, 1.5, 2.0, voice=1),
    ]
    assert computeOnsetClusterPolyphony(counterpoint) > 0.25

