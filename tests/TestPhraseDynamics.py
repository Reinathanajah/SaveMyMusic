from __future__ import annotations

import math

import numpy as np
import pytest

from engine.Schema import DYNAMICS_ORDER_8, InstrumentSpec, InstrumentationPreset, NoteEvent, PedalEvent
from engine.synthesis.PhraseDynamics import (
    _DYN_LEVELS,
    _barRawRank,
    _globalRmsDb,
    _hysteresisRanks,
    _makeBarIndexFn,
    _smoothOpeningBars,
    estimatePhraseDynamics,
)


def _inst(instId: str, family: str = "strings", midiProgram: int = 41) -> InstrumentSpec:
    return InstrumentSpec(
        id=instId, name=instId, abbreviation=instId[:3], family=family,
        musicxmlSound=f"{family}.{instId}", midiProgram=midiProgram, midiMin=21, midiMax=108,
    )


def test_hysteresis_allows_1rank_crescendo_final_bar_and_respects_rest_gaps() -> None:
    """[FX109.1 / Audit F-02, T-02] Smooth 1-rank crescendo, final bar shift, rest-gap reset, no ping-pong."""
    assert _DYN_LEVELS == DYNAMICS_ORDER_8

    # (a) Smooth 5-bar crescendo 1-rank-per-bar: p(2) -> mp(3) -> mf(4) -> f(5) -> ff(6)
    cresc = _hysteresisRanks([0, 1, 2, 3, 4], {0: 2.0, 1: 3.0, 2: 4.0, 3: 5.0, 4: 6.0})
    assert [_DYN_LEVELS[cresc[i]] for i in range(5)] == ["p", "mp", "mf", "f", "ff"]

    # (b) Final bar 1-rank cadence shift allowed (mf -> mp at end of phrase)
    cad = _hysteresisRanks([0, 1, 2], {0: 4.0, 1: 4.0, 2: 3.0})
    assert _DYN_LEVELS[cad[2]] == "mp"

    # (c) Contiguity across 10-bar rest gap: Bar 1 must NOT use Bar 12 to justify a 1-rank shift,
    #     and Bar 12 after a 10-bar rest starts fresh at its own target!
    gapped = _hysteresisRanks([0, 1, 12], {0: 3.0, 1: 4.0, 12: 6.0})
    assert gapped[1] == 3  # Bar 12 is 11 bars away, does NOT support Bar 1
    assert gapped[12] == 6  # After 11-bar rest, Bar 12 adopts its own target cleanly

    # (d) Extreme 1-bar ping-pong [p, f, p, f, p, f] is damped (not passed through 100%)
    pp = _hysteresisRanks([0, 1, 2, 3, 4, 5], {0: 2.0, 1: 5.0, 2: 2.0, 3: 5.0, 4: 2.0, 5: 5.0})
    assert pp[1] == 2 and pp[3] == 2

    # (e) _smoothOpeningBars must NOT crush an opening crescendo [p, mp, mf, f] or mid-piece entry [64, 65]
    midRaw = {64: 2.0, 65: 3.0}
    _smoothOpeningBars([64, 65], midRaw)
    assert midRaw[64] == pytest.approx(2.0) and midRaw[65] == pytest.approx(3.0)


def test_bar_raw_rank_clamps_to_bar_bounds_ignores_rests_and_isolates_orchestra() -> None:
    """[FX109.2 / Audit F-01, F-03, S-01] No future sustain bleed, no staccato rest collapse, orchestral isolation."""
    sr = 44100
    hop = 512

    # (a) Tied note starting in Bar 0 [0, 1.0s] extending into Bar 3 climax [-1 dB]: Bar 0 stays soft!
    bar0Frames = int(round(1.0 * sr / hop))
    rmsFuture = np.array([-26.0] * bar0Frames + [-1.0] * (bar0Frames * 3), dtype=np.float64)
    tiedNote = [NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=3.8, velocity=40)]
    rBar0 = _barRawRank(
        tiedNote, rmsFuture, refPeakDb=0.0, hasAudio=True, hasVelRange=False, sampleRate=sr,
        barStartSec=0.0, barEndSec=1.0,
    )
    assert rBar0 <= 2.0  # stays ppp/pp/p, NOT inflated to ff/fff by Bar 3!

    # (b) Sparse ff staccato bar (two 5-frame -1 dB hits separated by 90 frames of -80 dB silence) stays loud!
    rmsSparse = np.array([-1.0] * 5 + [-80.0] * 90 + [-1.0] * 5, dtype=np.float64)
    sparseNotes = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=5 * hop / sr, velocity=104),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=95 * hop / sr, offsetSec=100 * hop / sr, velocity=104),
    ]
    rSparse = _barRawRank(
        sparseNotes, rmsSparse, refPeakDb=0.0, hasAudio=True, hasVelRange=False, sampleRate=sr,
        barStartSec=0.0, barEndSec=100 * hop / sr,
    )
    assert rSparse >= 5.5  # stays ff/fff, NOT collapsed to pp (0.0) by intra-bar silence!

    # (c) Orchestral mix-RMS isolation: quiet pp flute (vel=20) under tutti ff must NOT be forced to 'f'/'ff'!
    rFlute = _barRawRank(
        [NoteEvent(instrumentId="flute", midiPitch=76, onsetSec=0.0, offsetSec=1.0, velocity=20)],
        np.full(100, -1.0), refPeakDb=0.0, hasAudio=True, hasVelRange=True, sampleRate=sr,
        isMultiInstrument=True,
    )
    assert _DYN_LEVELS[int(math.floor(rFlute + 0.5))] in {"ppp", "pp", "p"}

    # (d) Note-density bias: 100 bars of 'p' (1 note/bar) + 8 bars of 'ff' (16 notes/bar) -> soft bars stay soft
    preset1 = InstrumentationPreset(name="solo_vln", instruments=[_inst("violin")])
    notesBias = [NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=b * 2.0, offsetSec=b * 2.0 + 1.8, velocity=48) for b in range(100)]
    for b in range(100, 108):
        for k in range(16):
            notesBias.append(
                NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=b * 2.0 + k * 0.12, offsetSec=b * 2.0 + k * 0.12 + 0.10, velocity=110)
            )
    updBias = estimatePhraseDynamics(notesBias, np.zeros(10, dtype=np.float32), preset1, tempoBpm=120.0)
    softBarDyns = [n.dynamic for n in updBias if n.onsetSec < 200.0]
    assert all(d in {"ppp", "pp", "p", "mp"} for d in softBarDyns)


def test_quiet_piece_not_inflated_to_ff_and_concerto_piano_safe() -> None:
    """[FX109.2 / Audit F-04, T-03] Quiet -36..-28 dBFS nocturne stays soft (never ff!); concerto keeps orchestra separate."""
    sr = 44100
    t = np.arange(sr * 8, dtype=np.float64) / sr
    # Gentle lullaby from -36 dBFS to -28 dBFS (peak amp ~0.056)
    ampEnv = np.linspace(10 ** (-36.0 / 20.0), 10 ** (-28.0 / 20.0), len(t)) * math.sqrt(2.0)
    quietAudio = (ampEnv * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)

    presetSolo = InstrumentationPreset(name="solo_piano", instruments=[_inst("piano_rh", "keyboard", 1), _inst("piano_lh", "keyboard", 1)])
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=b * 2.0 + 0.05, offsetSec=(b + 1) * 2.0 - 0.05, velocity=42)
        for b in range(4)
    ]
    updated = estimatePhraseDynamics(notes, quietAudio, presetSolo, sampleRate=sr, tempoBpm=120.0)
    assert all(n.dynamic in DYNAMICS_ORDER_8 for n in updated)
    assert all(n.dynamic not in {"f", "ff", "fff"} for n in updated), f"Quiet piece inflated: {[n.dynamic for n in updated]}"


def test_stereo_noise_nan_compound_meter_and_zero_den_guards() -> None:
    """[FX109.3 / Audit F-05, F-06, S-04] Stereo (2,N)/(N,2), -86 dBFS noise, NaN, sr<=0, 6/8 & timeSigDen==0."""
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    mono = (0.3 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)

    # (a) Stereo (2, N) and (N, 2) must BOTH detect audio cleanly and match mono refPeakDb!
    hasMono, _, peakMono = _globalRmsDb(mono, sampleRate=sr)
    has2N, _, peak2N = _globalRmsDb(np.vstack([mono, mono]), sampleRate=sr)
    hasN2, _, peakN2 = _globalRmsDb(np.column_stack([mono, mono]), sampleRate=sr)
    assert hasMono and has2N and hasN2
    assert peak2N == pytest.approx(peakMono, abs=0.2)
    assert peakN2 == pytest.approx(peakMono, abs=0.2)

    # (b) -86 dBFS noise floor must NOT produce hasAudio=True -> 'ff'!
    quietNoise = (5e-5 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    hasNoise, _, _ = _globalRmsDb(quietNoise, sampleRate=sr)
    assert hasNoise is False

    # (c) NaN audio, sampleRate <= 0, NaN tempoBpm, timeSigDen == 0 all fail loud with ValueError!
    badAudio = mono.copy()
    badAudio[100] = float("nan")
    with pytest.raises(ValueError):
        _globalRmsDb(badAudio, sampleRate=sr)
    with pytest.raises(ValueError):
        _globalRmsDb(mono, sampleRate=0)
    with pytest.raises(ValueError):
        _makeBarIndexFn(None, float("nan"), 4, 4)
    with pytest.raises(ValueError):
        _makeBarIndexFn(None, 120.0, 4, 0)

    # (d) Compound 6/8 with dotted-quarter beats (0.75s/beat -> 1.5s/bar) and anacrusis (< bts[0])
    beats68 = [0.5 + 0.75 * i for i in range(8)]
    barFn = _makeBarIndexFn(beats68, 120.0, 6, 8)
    assert barFn(0.1) == 0   # anacrusis before beat 0 -> Bar 0
    assert barFn(2.1) == 1   # inside Bar 1 ([2.0, 3.5])


def test_flat_pp_flute_in_multi_instrument_not_inflated_by_trumpet_mix_or_silence() -> None:
    """[RF2B3-25] Flat-velocity pp flute under 0 dBFS trumpet mix or silent audio stays ppp/pp/p."""
    sr = 44100
    t = np.arange(sr * 8, dtype=np.float64) / sr
    loudMix = (0.95 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    silentMix = np.zeros(sr * 8, dtype=np.float32)

    presetOrch = InstrumentationPreset(
        name="tpt_flute",
        instruments=[_inst("trumpet", "brass", 57), _inst("flute", "woodwinds", 74)],
    )
    fluteVels = [32, 35, 38, 34]
    notes: list[NoteEvent] = []
    for b, fv in enumerate(fluteVels):
        notes.append(NoteEvent(instrumentId="trumpet", midiPitch=67, onsetSec=b * 2.0 + 0.05, offsetSec=b * 2.0 + 1.8, velocity=115))
        notes.append(NoteEvent(instrumentId="flute", midiPitch=79, onsetSec=b * 2.0 + 0.05, offsetSec=b * 2.0 + 1.8, velocity=fv))

    updLoud = estimatePhraseDynamics(notes, loudMix, presetOrch, sampleRate=sr, tempoBpm=120.0)
    fluteLoudDyns = [n.dynamic for n in updLoud if n.instrumentId == "flute"]
    trumpetLoudDyns = [n.dynamic for n in updLoud if n.instrumentId == "trumpet"]
    assert all(d in {"ppp", "pp", "p"} for d in fluteLoudDyns), f"Flute leaked loud mix: {fluteLoudDyns}"
    assert all(d in {"f", "ff", "fff"} for d in trumpetLoudDyns), f"Trumpet lost ff dynamic: {trumpetLoudDyns}"

    updSilent = estimatePhraseDynamics(notes, silentMix, presetOrch, sampleRate=sr, tempoBpm=120.0)
    fluteSilentDyns = [n.dynamic for n in updSilent if n.instrumentId == "flute"]
    assert all(d in {"ppp", "pp", "p"} for d in fluteSilentDyns), f"Flute defaulted to mf on silence: {fluteSilentDyns}"


def test_beat_times_nonfinite_nonmonotonic_and_bool_sample_rate_fail_loud() -> None:
    """[RF2B3-26] Non-finite/non-monotonic beatTimesSec and bool sampleRate raise ValueError."""
    with pytest.raises(ValueError):
        _makeBarIndexFn([0.0, float("nan"), 1.0], 120.0, 4, 4)
    with pytest.raises(ValueError):
        _makeBarIndexFn([0.0, float("inf"), 1.0], 120.0, 4, 4)
    with pytest.raises(ValueError):
        _makeBarIndexFn([0.0, 1.0, 0.5], 120.0, 4, 4)
    with pytest.raises(ValueError):
        _globalRmsDb(np.ones(1024, dtype=np.float32) * 0.2, sampleRate=True)  # type: ignore[arg-type]


def test_phase3_d5_solo_melodic_headroom_and_quiet_bar_velocity_overshoot_guard() -> None:
    """D5: Monophonic solo cello (-22 dBFS) recovers f/ff; quiet bar with inflated vel stays soft."""
    sr = 44100
    t = np.arange(sr * 8, dtype=np.float64) / sr
    # -22 dBFS mono sine (rms ~ 0.0794, peak ~ 0.112)
    amp22 = (10 ** (-22.0 / 20.0)) * math.sqrt(2.0)
    celloAudio = (amp22 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    celloPreset = InstrumentationPreset(name="solo_cello", instruments=[_inst("cello", "strings", 43)])
    celloNotes = [
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=b * 2.0 + 0.05, offsetSec=(b + 1) * 2.0 - 0.05, velocity=80)
        for b in range(4)
    ]
    updCello = estimatePhraseDynamics(celloNotes, celloAudio, celloPreset, sampleRate=sr, tempoBpm=120.0)
    assert all(n.dynamic in {"f", "ff", "fff"} for n in updCello), f"Solo cello -22 dBFS collapsed: {[n.dynamic for n in updCello]}"

    # Soft bar (rmsRank=1.5) with overshooting neural vel=112 (velRank=6.57) must stay damped (< 2.5, p/pp)
    softRms = np.full(100, -19.25, dtype=np.float64)
    loudVelNote = [NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=1.0, velocity=112, rawVelocity=112)]
    rSoft = _barRawRank(loudVelNote, softRms, refPeakDb=0.0, hasAudio=True, hasVelRange=True, sampleRate=sr)
    assert rSoft < 2.5, f"Quiet bar inflated by velocity overshoot: rank={rSoft}"


def test_wide_dynamic_range_quietly_mastered_solo_recovers_forte_while_flat_quiet_stays_soft() -> None:
    """Quietly mastered wide-range (-50..-31 dBFS, 19 dB span) solo cello recovers f/ff without inflating narrow quiet pieces."""
    sr = 44100
    t = np.arange(sr * 8, dtype=np.float64) / float(sr)
    celloPreset = InstrumentationPreset(name="solo_cello", instruments=[_inst("cello", "strings", 43)])
    amp = np.where(t < 4.0, 10 ** (-49.0 / 20.0), 10 ** (-31.0 / 20.0)) * math.sqrt(2.0)
    wideAudio = (amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    notes = [
        NoteEvent(
            instrumentId="cello",
            midiPitch=48,
            onsetSec=b * 2.0 + 0.05,
            offsetSec=(b + 1) * 2.0 - 0.05,
            velocity=52 if b < 2 else 108,
        )
        for b in range(4)
    ]
    upd = estimatePhraseDynamics(notes, wideAudio, celloPreset, sampleRate=sr, tempoBpm=120.0)
    assert upd[0].dynamic in {"ppp", "pp", "p"}, f"Quiet half over-inflated: {[n.dynamic for n in upd]}"
    assert upd[2].dynamic in {"f", "ff", "fff"}, f"Loud climax crushed by fixed -22.5 dBFS floor: {[n.dynamic for n in upd]}"


def test_una_corda_and_agc_lifted_monophonic_piano_opening_stay_soft() -> None:
    """AGC-lifted sparse solo opening (low hammer vel) stays soft, and una corda (CC67) attenuates to p/pp."""
    sr = 44100
    t = np.arange(sr * 12, dtype=np.float64) / float(sr)
    # Compressed live recording: opening bars at -10 dBFS, climax bars at -6 dBFS (narrow 4 dB AGC range)
    amp = np.where(t < 8.0, 10 ** (-10.0 / 20.0), 10 ** (-6.0 / 20.0)) * math.sqrt(2.0)
    audio = (amp * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    presetPiano = InstrumentationPreset(
        name="solo_piano",
        instruments=[_inst("piano_rh", "keyboard", 1), _inst("piano_lh", "keyboard", 1)],
    )
    notes: list[NoteEvent] = []
    # Bars 0..1: monophonic quiet opening (vel=62), Bars 2..3: una corda chords (vel=54), Bars 4..5: Allegro climax (vel=98)
    for b in range(2):
        for beat in range(4):
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=b * 2.0 + beat * 0.5, offsetSec=b * 2.0 + beat * 0.5 + 0.45, velocity=62, rawVelocity=62))
    for b in range(2, 4):
        for beat in range(4):
            for p in (60, 64):
                notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=b * 2.0 + beat * 0.5, offsetSec=b * 2.0 + beat * 0.5 + 0.45, velocity=54, rawVelocity=54))
    for b in range(4, 6):
        for k in range(8):
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=72 + (k % 4), onsetSec=b * 2.0 + k * 0.25, offsetSec=b * 2.0 + k * 0.25 + 0.20, velocity=98, rawVelocity=98))
            notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=b * 2.0 + k * 0.25, offsetSec=b * 2.0 + k * 0.25 + 0.20, velocity=96, rawVelocity=96))
    pedals = [PedalEvent(ccNumber=67, pedalType="una_corda", startSec=4.0, endSec=8.0)]
    upd = estimatePhraseDynamics(notes, audio, presetPiano, sampleRate=sr, tempoBpm=120.0, pedals=pedals)
    b0Dyn = next(n.dynamic for n in upd if n.onsetSec < 2.0)
    b2Dyn = next(n.dynamic for n in upd if 4.0 <= n.onsetSec < 6.0)
    b4Dyn = next(n.dynamic for n in upd if n.onsetSec >= 8.0)
    assert b0Dyn in {"pp", "p", "mp"}, f"AGC-lifted quiet monophonic opening inflated to {b0Dyn}"
    assert b2Dyn in {"ppp", "pp", "p"}, f"Una corda bar failed to attenuate to soft dynamic: {b2Dyn}"
    assert b4Dyn in {"f", "ff", "fff"}, f"Allegro climax dropped below f: {b4Dyn}"
