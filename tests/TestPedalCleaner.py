"""Unit tests for FX70 (Audit #96): PedalCleaner EOF safety, arpeggio/trill/pp cuts, RT60 ramp, stereo/NaN, & CC66/red-notes."""
from __future__ import annotations

import numpy as np
import pytest

from engine.Schema import NoteEvent, PedalEvent
from engine.spectral.PedalCleaner import (
    _debounceUnaCorda,
    _demudPedalsHarmonicHalfpedal,
    _harmonicBassCuts,
    _isRapidStepwiseRun,
    _mergeTinySustainFragments,
    _splitSustainSpan,
    _trimHallOverhangSpan,
)


def test_fx70_eof_validation_error_guard_and_unsorted_merge() -> None:
    """[FX70.1] Post-EOF / near-EOF pedals never crash ValidationError & unsorted merge never drops earlier spans."""
    # 1. Post-EOF [20.05..20.50], edge-round [19.99996..20.30], and clipped-tail [19.95..20.50] on durationSec=20.0
    emptyArr = np.array([], dtype=np.float64)
    emptyP = np.array([], dtype=np.int32)
    for s0, e0 in ((20.05, 20.50), (19.99996, 20.30), (19.95, 20.50)):
        out = _splitSustainSpan(s0, e0, 0.9, [], emptyArr, emptyP, durationSec=20.0)
        assert out == [], f"Expected post/near-EOF span ({s0}, {e0}) to drop cleanly, got {out}"
    validOut = _splitSustainSpan(18.0, 20.50, 0.9, [], emptyArr, emptyP, durationSec=20.0)
    assert len(validOut) == 1 and validOut[0].endSec <= 20.0 + 1e-6 and (validOut[0].endSec - validOut[0].startSec) >= 1.5

    # 2. Unsorted input to _mergeTinySustainFragments must NOT drop [1.0..2.0]
    pLate = PedalEvent(ccNumber=64, pedalType="sustain", startSec=5.0, endSec=6.0, confidence=0.9)
    pEarly = PedalEvent(ccNumber=64, pedalType="sustain", startSec=1.0, endSec=2.0, confidence=0.8)
    merged = _mergeTinySustainFragments([pLate, pEarly])
    assert len(merged) == 2 and merged[0][0] == pytest.approx(1.0) and merged[1][0] == pytest.approx(5.0)


def test_fx70_half_pedal_unique_clusters_and_same_harmony_arpeggio_not_amputated() -> None:
    """[FX70.2] Same-harmony arpeggios & slow 6-note chorales must NOT have 66% of sustain pedal amputated."""
    # 1. Slow 4-beat chorale: 6-note C-major chords every 0.5s (12 notes/s total, only 2 clusters/s!)
    choraleNotes: list[NoteEvent] = []
    for k in range(4):
        t = 0.5 * k
        for p in (36, 48, 60, 64, 67, 72):
            choraleNotes.append(NoteEvent(instrumentId="piano_rh" if p >= 60 else "piano_lh", midiPitch=p, onsetSec=t, offsetSec=t + 0.45, velocity=80))

    ped = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=2.0, confidence=0.9)]
    cleanedChorale = _demudPedalsHarmonicHalfpedal(ped, choraleNotes, np.zeros(44100, dtype=np.float32), 44100, durationSec=2.5)
    totalDur = sum(p.endSec - p.startSec for p in cleanedChorale)
    assert totalDur >= 1.6, f"Chorale sustain amputated to {totalDur:.2f}s (expected >=1.6s): {cleanedChorale}"

    # 2. Same-harmony C-major arpeggio over 2.0s (25 notes = 12.5/s, only 3 pitch classes C/E/G)
    arpPitches = [36, 43, 48, 52, 55, 60, 64, 67, 72]
    arpNotes = [
        NoteEvent(instrumentId="piano_rh" if arpPitches[i % len(arpPitches)] >= 60 else "piano_lh",
                  midiPitch=arpPitches[i % len(arpPitches)], onsetSec=0.08 * i, offsetSec=0.08 * i + 0.07, velocity=75)
        for i in range(25)
    ]
    cleanedArp = _demudPedalsHarmonicHalfpedal(ped, arpNotes, np.zeros(44100, dtype=np.float32), 44100, durationSec=2.5)
    arpDur = sum(p.endSec - p.startSec for p in cleanedArp)
    assert arpDur >= 1.5, f"Same-harmony arpeggio sustain amputated to {arpDur:.2f}s: {cleanedArp}"


def test_fx70_harmonic_bass_cuts_pp_nocturne_deterministic_and_arpeggio_safe() -> None:
    """[FX70.2] _harmonicBassCuts supports pp (<48), has deterministic pitch tie-break, & doesn't shred C-major arpeggio."""
    # 1. Same-harmony C-major broken bass [C2, G2, E3, C3, G2] must NOT trigger 5 false cuts
    arpBass = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.0, offsetSec=0.3, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=0.4, offsetSec=0.7, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=0.8, offsetSec=1.1, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=1.2, offsetSec=1.5, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=1.6, offsetSec=1.9, velocity=80),
    ]
    assert len(_harmonicBassCuts(arpBass)) <= 1, f"Shredded same-harmony C-major bass: {_harmonicBassCuts(arpBass)}"

    # 2. Deterministic tie-breaker on simultaneous bass chord [C2, G2] at t=0.0
    c2 = NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.0, offsetSec=0.4, velocity=80)
    g2 = NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=0.0, offsetSec=0.4, velocity=80)
    g2Next = NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=0.5, offsetSec=0.9, velocity=80)
    assert _harmonicBassCuts([c2, g2, g2Next]) == _harmonicBassCuts([g2, c2, g2Next])

    # 3. Nocturne pp (vel=40 < 48) C -> F -> G -> C progression must still produce harmonic cuts!
    ppProg = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.0, offsetSec=0.9, velocity=40, rawVelocity=40),
        NoteEvent(instrumentId="piano_lh", midiPitch=41, onsetSec=1.0, offsetSec=1.9, velocity=40, rawVelocity=40),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=2.0, offsetSec=2.9, velocity=40, rawVelocity=40),
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=3.0, offsetSec=3.9, velocity=40, rawVelocity=40),
    ]
    cutsPp = _harmonicBassCuts(ppProg)
    assert len(cutsPp) >= 3, f"Blind to pp Nocturne progression (vel=40): cuts={cutsPp}"


def test_fx70_rapid_stepwise_run_per_staff_and_trill_safe() -> None:
    """[FX70.2] Per-staff scale run with LH bass is lifted, while 2-note trill C6-D6-C6-D6 keeps sustain pedal."""
    # 1. 2-note trill C6(84)-D6(86) at 20 notes/s must NOT trigger stepwise-run pedal deletion!
    trillPitches = np.array([84 if i % 2 == 0 else 86 for i in range(16)], dtype=np.int32)
    assert _isRapidStepwiseRun(trillPitches, 0, len(trillPitches), localRate=20.0) is False

    # 2. RH rapid C-major scale (20 notes/s) interleaved with 4 LH C2 bass notes MUST be lifted per-staff!
    scaleNotes: list[NoteEvent] = []
    scaleP = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79, 81, 83, 84, 86]
    for i, p in enumerate(scaleP):
        t = 0.05 * i
        scaleNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=t, offsetSec=t + 0.04, velocity=80))
        if i % 4 == 0:
            scaleNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=t + 0.001, offsetSec=t + 0.15, velocity=80))
    ped = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=0.80, confidence=0.9)]
    cleaned = _demudPedalsHarmonicHalfpedal(ped, scaleNotes, np.zeros(44100, dtype=np.float32), 44100, durationSec=1.0)
    assert cleaned == [], f"LH bass interleaved notes broke RH rapid scale lift: {cleaned}"


def test_fx70_rt60_smooth_no_cliff_stereo_nan_and_una_corda_cc66_red_notes() -> None:
    """[FX70.3] Smooth RT60 ramp (no cliff at 1.0), stereo/NaN safe, piano-only una_corda, 3x fff reject, CC66 & red-notes."""
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float32) / sr
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    stereo2N = np.stack([sig, sig], axis=0)

    # 1. Continuity across RT60=0.99 vs 1.01 (no -0.18s cliff!) & RT60=NaN fails loud
    e99 = _trimHallOverhangSpan(0.0, 2.0, stereo2N, sr, hallRt60Sec=0.99)
    e101 = _trimHallOverhangSpan(0.0, 2.0, stereo2N, sr, hallRt60Sec=1.01)
    assert abs(e99 - e101) < 0.02, f"RT60 cliff at 1.0: e(0.99)={e99:.4f} vs e(1.01)={e101:.4f}"
    with pytest.raises(ValueError, match="hallRt60Sec"):
        _trimHallOverhangSpan(0.0, 2.0, stereo2N, sr, hallRt60Sec=float("nan"))

    nanAudio = sig.copy()
    nanAudio[10] = float("nan")
    assert np.isfinite(_trimHallOverhangSpan(0.0, 2.0, nanAudio, sr, hallRt60Sec=1.5))

    # 2. _debounceUnaCorda: reject 3 loud fff chords (<4 notes loophole!)
    threeFff = [NoteEvent(instrumentId="piano_rh", midiPitch=60 + i, onsetSec=1.0 + i, offsetSec=1.5 + i, velocity=120, rawVelocity=120) for i in range(3)]
    una = [PedalEvent(ccNumber=67, pedalType="una_corda", startSec=0.5, endSec=5.0, confidence=0.9)]
    assert _debounceUnaCorda(una, durationSec=10.0, notes=threeFff) == [], "3 fff chords slipped through <4 loophole!"

    # 3. Piano Concerto: loud orchestral horn notes must NOT kill soft piano una_corda
    concertoNotes = [
        *[NoteEvent(instrumentId="piano_rh", midiPitch=60 + i, onsetSec=1.0 + 0.5 * i, offsetSec=1.3 + 0.5 * i, velocity=45, rawVelocity=45) for i in range(4)],
        *[NoteEvent(instrumentId="horn", midiPitch=55, onsetSec=1.0 + 0.4 * i, offsetSec=1.3 + 0.4 * i, velocity=118, rawVelocity=118) for i in range(8)],
    ]
    assert len(_debounceUnaCorda(una, durationSec=10.0, notes=concertoNotes)) == 1

    # 4. Soft full-piece mp Prelude (vel=65, 80% of piece) must NOT be deleted
    mpPrelude = [NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.5 * i, offsetSec=0.5 * i + 0.4, velocity=65, rawVelocity=65) for i in range(16)]
    unaFull = [PedalEvent(ccNumber=67, pedalType="una_corda", startSec=0.2, endSec=8.5, confidence=0.9)]
    assert len(_debounceUnaCorda(unaFull, durationSec=10.0, notes=mpPrelude)) == 1

    # 5. Preserve CC66 sostenuto separately from CC67 una_corda
    sost = PedalEvent(ccNumber=66, pedalType="sostenuto", startSec=0.5, endSec=3.5, confidence=0.9)
    una2 = PedalEvent(ccNumber=67, pedalType="una_corda", startSec=3.6, endSec=6.5, confidence=0.9)
    res = _demudPedalsHarmonicHalfpedal([una2, sost], mpPrelude, sig, sr, durationSec=10.0)
    ccSet = {p.ccNumber for p in res}
    assert 66 in ccSet and 67 in ccSet


def test_rf2b2_23_harmonic_bass_cuts_progressions_major_and_minor() -> None:
    """[RF2B2-23] Real progressions I->V->iii->vi and i->III->v->i must trigger harmonic cuts even with ascending roots."""
    # (a) I -> V -> iii -> vi at 0.5s chord rhythm with upper voices leaving prior chordPcs
    progMaj = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.0, offsetSec=0.45, velocity=80),  # C2 (I)
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=0.45, velocity=80),  # E4
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.0, offsetSec=0.45, velocity=80),  # G4
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=0.5, offsetSec=0.95, velocity=80),  # G2 (V)
        NoteEvent(instrumentId="piano_rh", midiPitch=71, onsetSec=0.5, offsetSec=0.95, velocity=80),  # B4 (outside C)
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.5, offsetSec=0.95, velocity=80),  # D5 (outside C)
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=1.0, offsetSec=1.45, velocity=80),  # E3 (iii)
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.0, offsetSec=1.45, velocity=80),  # G4
        NoteEvent(instrumentId="piano_rh", midiPitch=71, onsetSec=1.0, offsetSec=1.45, velocity=80),  # B4
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=1.5, offsetSec=1.95, velocity=80),  # A2 (vi)
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=1.5, offsetSec=1.95, velocity=80),  # C5
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=1.5, offsetSec=1.95, velocity=80),  # E5
    ]
    cutsMaj = _harmonicBassCuts(progMaj)
    assert cutsMaj == pytest.approx([0.0, 0.5, 1.0, 1.5], abs=1e-4), f"Missed cuts on I->V->iii->vi: {cutsMaj}"

    # (b) i -> III -> v -> i at 1.0s per bar (dt > 0.75 AND upper voices outside prior chordPcs)
    progMin = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.0, offsetSec=0.90, velocity=80),  # C2 (i)
        NoteEvent(instrumentId="piano_rh", midiPitch=63, onsetSec=0.0, offsetSec=0.90, velocity=80),  # Eb4
        NoteEvent(instrumentId="piano_lh", midiPitch=39, onsetSec=1.0, offsetSec=1.90, velocity=80),  # Eb2 (III)
        NoteEvent(instrumentId="piano_rh", midiPitch=70, onsetSec=1.0, offsetSec=1.90, velocity=80),  # Bb4
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=2.0, offsetSec=2.90, velocity=80),  # G2 (v)
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=2.0, offsetSec=2.90, velocity=80),  # D5
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=3.0, offsetSec=3.90, velocity=80),  # C2 (i)
        NoteEvent(instrumentId="piano_rh", midiPitch=63, onsetSec=3.0, offsetSec=3.90, velocity=80),  # Eb4
    ]
    cutsMin = _harmonicBassCuts(progMin)
    assert cutsMin == pytest.approx([0.0, 1.0, 2.0, 3.0], abs=1e-4), f"Missed cuts on i->III->v->i: {cutsMin}"


def test_ghp23_rt60_full_144ms_overhang_at_18s_and_bass_cut_vel32_floor() -> None:
    """[GHP-23] Full 144ms overhang trim at RT60=1.8s (zero cliff at 1.0s) & ghost bass vel<32 ignored."""
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float32) / sr
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    e18 = _trimHallOverhangSpan(0.0, 2.0, sig, sr, hallRt60Sec=1.8)
    assert e18 == pytest.approx(2.0 - 0.144, abs=0.005), f"Expected 144ms trim at RT60=1.8s, got {2.0 - e18:.4f}s"

    ghostBass = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.0, offsetSec=0.5, velocity=25, rawVelocity=25),
        NoteEvent(instrumentId="piano_lh", midiPitch=41, onsetSec=0.8, offsetSec=1.3, velocity=25, rawVelocity=25),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=1.6, offsetSec=2.1, velocity=25, rawVelocity=25),
    ]
    assert _harmonicBassCuts(ghostBass) == [], f"Ghost bass vel=25 triggered harmonic cuts: {_harmonicBassCuts(ghostBass)}"


def test_static_bass_with_chromatic_rh_passages_not_amputated_in_reverberant_hall() -> None:
    """Chromatic RH passing tones over static A-minor bass in RT60=1.6s hall must NOT amputate sustain to 0.68s."""
    notes: list[NoteEvent] = [
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.0, offsetSec=0.25, velocity=92),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=1.2, offsetSec=1.40, velocity=88),
    ]
    chromRh = [77, 72, 76, 69, 75, 72, 74, 69, 73, 69, 72, 64, 71, 64, 70, 60, 69, 64, 68, 60, 67, 60, 66, 69]
    for idx, p in enumerate(chromRh):
        t = round(idx * 0.08, 4)
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=t, offsetSec=round(t + 0.07, 4), velocity=86))
    ped = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=2.2, confidence=0.95)]
    cleaned = _demudPedalsHarmonicHalfpedal(
        ped, notes, np.zeros(44100 * 3, dtype=np.float32), 44100, durationSec=2.5, hallRt60Sec=1.6,
    )
    totalDur = sum(p.endSec - p.startSec for p in cleaned)
    assert totalDur >= 1.85, f"Static A-minor sustain amputated by RH chromatic tones: totalDur={totalDur:.2f}s ({cleaned})"

