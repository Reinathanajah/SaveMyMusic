from __future__ import annotations

import math

import numpy as np
import pytest

from engine.Schema import NoteEvent, TempoChangeEvent, TempoCurveEvent
from engine.structure.MeterTempoMap import (
    _alignFinalCadenceAllargando,
    _alignMeterAndDownbeats,
    _beatSyncHarmonicChange,
    _bestPhaseForMeter,
    _buildPiecewiseTempoMap,
    _computeSmoothBarBpms,
    _detectClosingCadenceRun,
    _detectTempoCurves,
    _emitTempoChangeEvents,
    _filterConflictingChangesInCurves,
    _rescalePenultimateBar,
    _tempoJumpLabel,
)
from tests.conftest import SR, synthesizeHarmonicTone


def _makeChordAudio(chords: list[tuple[int, ...]], beatDurSec: float, sr: int = SR) -> np.ndarray:
    """Synthesize sequential chord audio where each chord lasts one beat."""
    parts: list[np.ndarray] = []
    for chord in chords:
        if not chord:
            parts.append(np.zeros(int(round(beatDurSec * sr)), dtype=np.float32))
        else:
            sig = sum(synthesizeHarmonicTone(p, beatDurSec, sr=sr, amplitude=0.14) for p in chord)
            parts.append(np.asarray(sig, dtype=np.float32))
    return np.concatenate(parts)


def test_fx49_harmonic_change_silence_is_zero_and_input_guards() -> None:
    """FX49.1: Silent beats inside audio must score 0.0 (not 1.000 > C->G chord change), plus 2D/sr<=0/empty guards."""
    # Real C major -> G major chord change followed by a long 4-second digital silence tail (beats 2..9)
    chords = [(48, 52, 55, 60), (43, 47, 50, 55)] + [()] * 8
    audio = _makeChordAudio(chords, beatDurSec=0.5, sr=SR)
    beatTimes = [k * 0.5 for k in range(len(chords))]

    harm = _beatSyncHarmonicChange(beatTimes, audio, SR)
    assert len(harm) == len(beatTimes)
    assert np.all(np.isfinite(harm))
    # Beat 1 is a true C->G change; Beats 2..9 are digital silence -> beat 1 must strictly exceed every silent beat!
    assert all(harm[1] > harm[k] for k in range(2, len(chords))), (
        f"Silent beats must not outscore real C->G chord change: harm={harm.tolist()}"
    )

    # Pure digital silence audio must return exact 0.0 across all beats
    harmZero = _beatSyncHarmonicChange(beatTimes, np.zeros(SR * 5, dtype=np.float32), SR)
    assert np.allclose(harmZero, 0.0)

    # All-same chord (zero variance) must return centered finite zeros, not raw 0.5/1.0
    sameAudio = _makeChordAudio([(60, 64, 67)] * 4, beatDurSec=0.5, sr=SR)
    harmSame = _beatSyncHarmonicChange([0.0, 0.5, 1.0, 1.5], sameAudio, SR)
    assert np.all(np.isfinite(harmSame))

    # Guard invalid sampleRate <= 0
    with pytest.raises(ValueError):
        _beatSyncHarmonicChange(beatTimes, audio, 0)

    # Guard 2D stereo audio and empty beatTimes cleanly
    stereo = np.column_stack([audio, audio * 0.7])
    harmStereo = _beatSyncHarmonicChange(beatTimes, stereo, SR)
    assert len(harmStereo) == len(beatTimes) and np.all(np.isfinite(harmStereo))
    assert len(_beatSyncHarmonicChange([], audio, SR)) == 0


def test_rfb2_harmonic_change_48khz_cqt_hop_quantized() -> None:
    """RFB2-02 (B2-02): 48 kHz audio uses multiple-of-64 hopLen (576) so librosa CQT never crashes."""
    sr48 = 48000
    chords48 = [(48, 52, 55, 60), (43, 47, 50, 55), (41, 45, 48, 53), (48, 52, 55, 60)]
    audio48 = _makeChordAudio(chords48, beatDurSec=0.5, sr=sr48)
    beatTimes48 = [k * 0.5 for k in range(len(chords48))]
    harm48 = _beatSyncHarmonicChange(beatTimes48, audio48, sr48)
    assert len(harm48) == len(beatTimes48) and np.all(np.isfinite(harm48))
    assert float(np.std(harm48)) > 0.0


def test_fx49_waltz_3_4_beats_circular_4_4_bias_n8_and_regime_reset() -> None:
    """FX49.2: Pure 3/4 waltz must beat 4/4 despite rb=[16], work at nBeats==8, and reset downbeat phase per regime."""
    # 1) Pure noiseless 3/4 waltz pattern with regimeBoundaryBeats=[16] (multiple of 4!)
    pattern3 = np.tile([0.55, -0.275, -0.275], 8)  # 24 beats
    s4, _ = _bestPhaseForMeter(pattern3, 4, [16])
    s3, p3 = _bestPhaseForMeter(pattern3, 3, [16])
    assert p3 == 0 and s3 > s4 + 0.25, f"Circular 4/4 bias defeated 3/4 waltz: s3={s3:.3f}, s4={s4:.3f}"

    # Full _alignMeterAndDownbeats on pure 3/4 waltz audio/bass with rb=[16]
    nBeats = 24
    beatTimes = [k * 0.5 for k in range(nBeats)]
    fps = 100
    envBass = np.zeros(int(nBeats * 0.5 * fps) + 20, dtype=np.float64)
    for k in range(nBeats):
        envBass[int(round(beatTimes[k] * fps))] = 1.0 if (k % 3 == 0) else 0.15
    silentAudio = np.zeros(int(nBeats * 0.5 * SR), dtype=np.float32)
    num, den, dbs = _alignMeterAndDownbeats(beatTimes, envBass, silentAudio, SR, [16], fps=fps)
    assert (num, den) == (3, 4), f"Pure 3/4 waltz with rb=[16] misclassified as {num}/{den}"
    assert dbs[0] == 0

    # 2) nBeats == 8 must NOT bypass correlation check and force 4/4 on a 3/4 waltz
    bt8 = [k * 0.5 for k in range(8)]
    env8 = np.zeros(500, dtype=np.float64)
    for k in range(8):
        env8[int(round(bt8[k] * fps))] = 1.0 if (k % 3 == 0) else 0.1
    num8, den8, _ = _alignMeterAndDownbeats(bt8, env8, np.zeros(SR * 5, dtype=np.float32), SR, [], fps=fps)
    assert (num8, den8) == (3, 4), f"nBeats==8 3/4 waltz forced to {num8}/{den8}"

    # 3) 4/4 piece (Winter Wind / Mountain King style) must still cleanly classify as 4/4
    env44 = np.zeros(int(nBeats * 0.5 * fps) + 20, dtype=np.float64)
    for k in range(nBeats):
        env44[int(round(beatTimes[k] * fps))] = 1.0 if (k % 4 == 0) else (0.45 if k % 4 == 2 else 0.15)
    num44, den44, _ = _alignMeterAndDownbeats(beatTimes, env44, silentAudio, SR, [16], fps=fps)
    assert (num44, den44) == (4, 4), f"4/4 regression: got {num44}/{den44}"

    # 4) Multi-regime phase reset: 4/4 regime 1 downbeats at 0,4,8,12; regime 2 starts at beat 14 with downbeats 14,18,22
    envReset = np.zeros(int(26 * 0.5 * fps) + 20, dtype=np.float64)
    btReset = [k * 0.5 for k in range(26)]
    for k in range(14):
        envReset[int(round(btReset[k] * fps))] = 1.0 if (k % 4 == 0) else 0.1
    for k in range(14, 26):
        envReset[int(round(btReset[k] * fps))] = 1.0 if ((k - 14) % 4 == 0) else 0.1
    numR, _, dbsR = _alignMeterAndDownbeats(btReset, envReset, np.zeros(SR * 14, dtype=np.float32), SR, [14], fps=fps)
    assert numR == 4
    assert 14 in dbsR and 18 in dbsR and 22 in dbsR, f"Phase failed to reset at regime boundary 14: {dbsR}"


def test_fx49_smooth_bar_bpms_downbeats_den_adagio_intro_and_rb_guard() -> None:
    """FX49.3: Honor downbeats & timeSigDen, preserve 2-bar Adagio intro, never drop rb to Bar 0, and guard NaN."""
    # 1) 2-bar Adagio intro (60 BPM, dt=1.0s) + 8-bar Allegro (120 BPM, dt=0.5s) in 4/4
    dts = [1.0] * 8 + [0.5] * 32
    btsIntro = np.concatenate([[0.0], np.cumsum(dts)])
    smoothIntro, _, _ = _computeSmoothBarBpms(btsIntro, timeSigNum=4, globalBpm=120.0, regimeBoundaryBeats=[])
    assert smoothIntro[0] < 75.0 and smoothIntro[1] < 75.0, (
        f"2-bar Adagio intro was erased to Allegro: {smoothIntro[:4].tolist()}"
    )

    # 2) rb=2 in 4/4 must NEVER round down to Bar 0 (empty (0, 0) segment)
    btsUni = np.arange(0.0, 16.0, 0.5, dtype=np.float64)
    _, _, rbBounds = _computeSmoothBarBpms(btsUni, timeSigNum=4, globalBpm=120.0, regimeBoundaryBeats=[2])
    assert 0 not in rbBounds, f"rb=2 dropped to Bar 0: regimeBarBounds={rbBounds}"

    # 3) Anacrusis downbeats [2, 6, 10, 14] in 4/4: pickup at 60 BPM (dt=1.0s), full bars at 120 BPM (dt=0.5s)
    btsAnac = np.concatenate([[0.0], np.cumsum([1.0, 1.0] + [0.5] * 14)])
    smoothAnac, barStartsAnac, _ = _computeSmoothBarBpms(
        btsAnac,
        timeSigNum=4,
        globalBpm=120.0,
        regimeBoundaryBeats=[],
        downbeats=[2, 6, 10, 14],
    )
    assert math.isclose(barStartsAnac[1], btsAnac[2], abs_tol=1e-6), (
        f"Bar 1 must start at downbeat index 2 ({btsAnac[2]}s), got {barStartsAnac[1]}s"
    )
    assert abs(smoothAnac[1] - 120.0) < 3.0 and abs(smoothAnac[2] - 120.0) < 3.0

    # 4) timeSigDen=8 (6/8 with eighth-note spacing 0.25s = quarter-note 120 BPM, NOT 225 BPM!)
    bts68 = np.arange(0.0, 6.25, 0.25, dtype=np.float64)
    gBpm68, changes68, _ = _buildPiecewiseTempoMap(
        bts68.tolist(), timeSigNum=6, regimeBoundaryBeats=[], timeSigDen=8
    )
    assert abs(gBpm68 - 120.0) < 2.0, f"6/8 globalBpm ignored timeSigDen=8: got {gBpm68}"
    assert abs(changes68[0].tempoBpm - 120.0) < 2.0, f"6/8 bar BPM ignored timeSigDen=8: got {changes68[0].tempoBpm}"

    # 5) NaN in bts must NOT explode to 225.0 BPM; timeSigNum<=0 must fail loud with ValueError
    btsNan = np.arange(0.0, 10.0, 0.5, dtype=np.float64)
    btsNan[4] = np.nan
    smoothNan, startsNan, _ = _computeSmoothBarBpms(btsNan, timeSigNum=4, globalBpm=120.0, regimeBoundaryBeats=[])
    assert np.all(np.isfinite(smoothNan)) and np.max(smoothNan) <= 220.0
    assert all(math.isfinite(s) for s in startsNan)
    assert abs(float(smoothNan[0]) - 120.0) < 5.0, f"NaN exploded bar 0 BPM to {smoothNan[0]}"

    with pytest.raises(ValueError):
        _computeSmoothBarBpms(btsUni, timeSigNum=0, globalBpm=120.0, regimeBoundaryBeats=[])


def test_fx50_detect_tempo_curves_r2_monotonicity_bar1_and_exact_endsec() -> None:
    """FX50.1: Reject flat/oscillating false accel., detect opening Bar 1 curve, use barStarts[endM], enforce FX2."""
    # 1) Flat bars + 1 jump [100, 100, 100, 100, 120] must NOT emit fake accel.
    bpmsFlat = np.array([100.0, 100.0, 100.0, 100.0, 120.0], dtype=np.float64)
    starts5 = [0.0, 2.4, 4.8, 7.2, 9.6]
    assert _detectTempoCurves(bpmsFlat, starts5, timeSigNum=4, regimeBarSet=set()) == []

    # 2) Wild oscillation [100, 100, 75, 130, 118] must NOT emit fake accel.
    bpmsOsc = np.array([100.0, 100.0, 75.0, 130.0, 118.0], dtype=np.float64)
    assert _detectTempoCurves(bpmsOsc, starts5, timeSigNum=4, regimeBarSet=set()) == []

    # 3) Opening Bar 1 accelerando across 7 bars must start at Bar 1 (t=0.0s), NOT skip to Bar 2,
    #    and endSec must equal barStarts[endM] (no +3.0s synthetic overshoot into next section!)
    bpmsOpen = np.array([100.0, 108.0, 116.0, 124.0, 132.0, 110.0, 110.0], dtype=np.float64)
    startsOpen = [0.0, 2.4, 4.6, 6.6, 8.4, 10.2, 12.4]
    curvesOpen = _detectTempoCurves(bpmsOpen, startsOpen, timeSigNum=4, regimeBarSet=set())
    assert len(curvesOpen) == 1
    assert curvesOpen[0].label == "accel."
    assert math.isclose(curvesOpen[0].startSec, 0.0, abs_tol=1e-4), f"Skipped Bar 1: {curvesOpen[0]}"
    assert math.isclose(curvesOpen[0].endSec, startsOpen[5], abs_tol=1e-4), (
        f"endSec must match barStarts[endM]={startsOpen[5]}, got {curvesOpen[0].endSec}"
    )
    assert curvesOpen[0].endBpm > curvesOpen[0].startBpm

    # 4) FX2 invariant: rit. always has endBpm < startBpm
    bpmsRit = np.array([130.0, 120.0, 110.0, 100.0, 92.0, 92.0], dtype=np.float64)
    startsRit = [0.0, 1.85, 3.85, 6.05, 8.45, 11.05]
    curvesRit = _detectTempoCurves(bpmsRit, startsRit, timeSigNum=4, regimeBarSet=set())
    assert len(curvesRit) == 1 and curvesRit[0].label == "rit."
    assert curvesRit[0].endBpm < curvesRit[0].startBpm


def test_fx50_tempo_jump_labels_signed_sustained_and_no_curve_conflict() -> None:
    """FX50.2: Fix absurd Allegro/Lento labels, signed sustained check, redundant jump suppression, & curve conflict."""
    # 40 -> 60 BPM (1.50x) must NOT be labeled 'Allegro'; 200 -> 135 BPM (0.675x) must NOT be labeled 'Lento'
    assert _tempoJumpLabel(True, 60.0, 40.0) != "Allegro"
    assert _tempoJumpLabel(True, 135.0, 200.0) != "Lento"
    assert _tempoJumpLabel(True, 120.0, 60.0) == "Allegro"
    assert _tempoJumpLabel(True, 60.0, 120.0) == "Lento"

    # Opposite-sign oscillation 100 -> 100 -> 116 (+16%) -> 85 (-15%) -> 100 must NOT emit permanent 116 BPM change
    bpmsZig = np.array([100.0, 100.0, 116.0, 85.0, 100.0, 100.0], dtype=np.float64)
    starts6 = [k * 2.4 for k in range(6)]
    chZig = _emitTempoChangeEvents(bpmsZig, starts6, regimeBarBounds=[])
    assert all(abs(c.tempoBpm - 116.0) > 1.0 for c in chZig), f"Opposite-sign oscillation emitted fake 116 BPM: {chZig}"

    # Redundant regime jump at unchanged BPM (120 -> 120) must NOT emit a duplicate metronome mark
    bpmsSame = np.array([120.0, 120.0, 120.0, 120.0, 120.0, 120.0], dtype=np.float64)
    chSame = _emitTempoChangeEvents(bpmsSame, starts6, regimeBarBounds=[3])
    assert len(chSame) == 1, f"Redundant unchanged-BPM regime jump emitted: {chSame}"

    # TempoChangeEvent must NOT conflict on the same bar inside an active TempoCurveEvent
    barBpmsAccel = [100.0, 100.0, 106.0, 114.0, 122.0, 130.0, 138.0, 146.0]
    beatTimes: list[float] = [0.0]
    for bpm in barBpmsAccel:
        dt = 60.0 / bpm
        for _ in range(4):
            beatTimes.append(beatTimes[-1] + dt)
    _, changes, curves = _buildPiecewiseTempoMap(beatTimes, timeSigNum=4, regimeBoundaryBeats=[])
    assert len(curves) >= 1
    for c in curves:
        conflicting = [
            tc for tc in changes if tc.measureNumber > 1 and (c.startSec - 1e-3) <= tc.timeSec < (c.endSec - 1e-3)
        ]
        assert not conflicting, f"Conflicting TempoChangeEvents inside curve {c}: {conflicting}"


def test_fx50_final_cadence_allargando_no_truncation_no_37pct_no_wraparound() -> None:
    """FX50.3: Preserve beats (no 1-bar truncation), reject +37% mid-bar cadence, guard prevDb<0 & [tCad-0.012,tCad)."""
    # 1) _rescalePenultimateBar must NOT truncate a full trailing bar (len 28 -> 24) when dbIdx=20, tsNum=4
    beats28 = [k * 0.5 for k in range(28)]
    dbs28 = list(range(0, 28, 4))
    outBeats, outDbs = _rescalePenultimateBar(beats28, dbs28, dbIdx=20, tsNum=4, tAnchor=10.20, shift=0.20, medDt=0.50)
    assert len(outBeats) == len(beats28), f"Truncated trailing bar: {len(beats28)} -> {len(outBeats)}"
    assert 24 in outDbs, f"Dropped trailing downbeat 24: {outDbs}"

    # 2) _rescalePenultimateBar must guard prevDb < 0 (dbIdx < tsNum) without negative-index wraparound
    outNeg, outNegDbs = _rescalePenultimateBar(beats28, dbs28, dbIdx=2, tsNum=4, tAnchor=1.20, shift=0.20, medDt=0.50)
    assert outNeg == beats28 and outNegDbs == dbs28

    # 3) Non-downbeat cadence at Beat 2.5 (t=10.75s vs downbeat 10.00s) must NOT stretch Bar 5 by +37%
    notesMid: list[NoteEvent] = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=round(k * 0.50, 4), offsetSec=round(k * 0.50 + 0.4, 4), velocity=80)
        for k in range(18)
    ]
    tS = 9.80
    for j in range(12):
        notesMid.append(
            NoteEvent(instrumentId="piano_rh", midiPitch=60 + j, onsetSec=round(tS, 4), offsetSec=round(tS + 0.05, 4), velocity=80)
        )
        tS += 0.075
    tCadMid = 10.75  # Beat 2.5 (0.75s = 1.5 beats past downbeat 10.00s!)
    notesMid.append(NoteEvent(instrumentId="piano_rh", midiPitch=84, onsetSec=tCadMid, offsetSec=tCadMid + 0.5, velocity=105))
    notesMid.append(NoteEvent(instrumentId="piano_lh", midiPitch=72, onsetSec=tCadMid + 0.01, offsetSec=tCadMid + 0.5, velocity=100))
    beatsMid = [k * 0.50 for k in range(24)]
    dbsMid = list(range(0, 24, 4))
    alignedMid, _ = _alignFinalCadenceAllargando(beatsMid, dbsMid, tsNum=4, cleanNotes=notesMid)
    assert alignedMid == beatsMid, (
        f"Mid-bar cadence at Beat 2.5 stretched Bar 5: beat[20] {beatsMid[20]} -> {alignedMid[20]}"
    )

    # 4) _detectClosingCadenceRun must NOT drop a note sitting in [tCad - 0.012, tCad)
    runNotes: list[NoteEvent] = []
    for j in range(5):
        runNotes.append(
            NoteEvent(instrumentId="piano_rh", midiPitch=60 + j * 2, onsetSec=round(1.0 + j * 0.05, 4), offsetSec=round(1.04 + j * 0.05, 4), velocity=80)
        )
    # 6th run note sits at tCad - 0.008 (inside the old blind gap [tCad - 0.012, tCad)!)
    # and is 1 semitone away from tCad=1.258 + 0.025s roll so it's excluded from cadCluster
    tCadGap = 1.258
    runNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=71, onsetSec=round(tCadGap - 0.008, 4), offsetSec=tCadGap, velocity=80))
    runNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=tCadGap, offsetSec=tCadGap + 0.4, velocity=100))
    runNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=round(tCadGap + 0.022, 4), offsetSec=tCadGap + 0.4, velocity=98))
    # Ensure gap note is NOT dropped (preNotes reaches count 6 instead of dropping to 5!)
    det = _detectClosingCadenceRun(sorted(runNotes, key=lambda n: (n.onsetSec, -n.midiPitch)))
    assert det is not None, "Note in [tCad - 0.012, tCad) was silently dropped, breaking cadence run detection"


def test_rf2b2_09_10_nan_eof_beat_chroma_and_plateau_trimmed_tempo_curves() -> None:
    """[RF2B2-09/10] Handle NaN/past-EOF beats in chroma extraction & trim trailing steady bars in accel./rit."""
    # RF2B2-09: NaN and past-EOF beat timestamps must not crash time_to_frames or produce NaN RMS
    chords = [(48, 52, 55, 60), (43, 47, 50, 55), (41, 45, 48, 53), (48, 52, 55, 60)]
    audio = _makeChordAudio(chords, beatDurSec=0.5, sr=SR)
    dirtyBeats = [0.0, float("nan"), 0.5, 1.0, 1.5, 99.0]
    harm = _beatSyncHarmonicChange(dirtyBeats, audio, SR)
    assert len(harm) == len(dirtyBeats) and np.all(np.isfinite(harm))

    # RF2B2-10: accel + 6 steady bars must emit accel. trimmed to the ramp end (not dropped or stretched over 6 steady bars)
    bpmsAccelSteady = np.array([100.0, 108.0, 116.0, 124.0, 124.0, 124.0, 124.0, 124.0, 124.0, 124.0], dtype=np.float64)
    starts10 = [k * 2.0 for k in range(10)]
    cAcc = _detectTempoCurves(bpmsAccelSteady, starts10, timeSigNum=4, regimeBarSet=set())
    assert len(cAcc) == 1 and cAcc[0].label == "accel.", f"accel + 6 steady failed: {cAcc}"
    assert math.isclose(cAcc[0].endSec, starts10[4], abs_tol=1e-4), f"accel swallowed steady tail: {cAcc[0]}"

    # RF2B2-10: rit + 8 steady bars must emit rit. trimmed cleanly to the ramp end
    bpmsRitSteady = np.array([130.0, 120.0, 110.0, 100.0, 92.0] + [92.0] * 8, dtype=np.float64)
    starts13 = [k * 2.0 for k in range(13)]
    cRit = _detectTempoCurves(bpmsRitSteady, starts13, timeSigNum=4, regimeBarSet=set())
    assert len(cRit) == 1 and cRit[0].label == "rit.", f"rit + 8 steady failed: {cRit}"
    assert math.isclose(cRit[0].endSec, starts13[5], abs_tol=1e-4), f"rit swallowed steady tail: {cRit[0]}"


def test_rf3b2_03_preserve_substantial_tempo_change_in_curve_and_no_bar1_rit() -> None:
    """[RF3B2-03] Keep >=20% tempo changes inside curves (e.g. 55->42 BPM pre-fermata) & do not start rit. at Bar 1."""
    # 1. _filterConflictingChangesInCurves must preserve substantial >=20% tempo drop (55 -> 42 BPM) inside rit.
    changes = [
        TempoChangeEvent(measureNumber=1, timeSec=0.8, tempoBpm=55.0, label="Lento"),
        TempoChangeEvent(measureNumber=3, timeSec=9.0, tempoBpm=42.0, label=""),
        TempoChangeEvent(measureNumber=5, timeSec=18.8, tempoBpm=128.0, label="Allegro"),
    ]
    curves = [TempoCurveEvent(label="rit.", startSec=4.1, endSec=18.8, startBpm=55.0, endBpm=39.0)]
    kept = _filterConflictingChangesInCurves(changes, curves)
    assert any(tc.measureNumber == 3 and abs(tc.tempoBpm - 42.0) < 0.1 for tc in kept), (
        f"Substantial >=20% pre-fermata tempo change (55->42) dropped inside rit.: {kept}"
    )

    # Minor <20% intermediate step (100 -> 115) inside accel. must still be filtered
    minorChanges = [
        TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=100.0, label=""),
        TempoChangeEvent(measureNumber=3, timeSec=4.8, tempoBpm=115.0, label=""),
    ]
    minorCurves = [TempoCurveEvent(label="accel.", startSec=2.4, endSec=12.0, startBpm=100.0, endBpm=130.0)]
    keptMinor = _filterConflictingChangesInCurves(minorChanges, minorCurves)
    assert all(tc.measureNumber != 3 for tc in keptMinor), f"Minor <20% change not filtered: {keptMinor}"

    # 2. _detectTempoCurves must NOT start rit. right at Bar 1 (m==0) when Bar 1 already has opening tempo/expression
    kissinBpms = np.array([72.33, 63.83, 50.25, 39.31, 123.71, 123.71], dtype=np.float64)
    kissinStarts = [0.817, 4.135, 8.911, 12.671, 18.776, 20.716]
    openChanges = [TempoChangeEvent(measureNumber=1, timeSec=0.817, tempoBpm=72.3, label="Lento")]
    kissinCurves = _detectTempoCurves(
        kissinBpms, kissinStarts, timeSigNum=4, regimeBarSet={4}, tempoChanges=openChanges
    )
    assert all(c.startSec >= kissinStarts[1] - 1e-4 for c in kissinCurves if c.label == "rit."), (
        f"rit. started on Bar 1 with opening Lento+mesto: {kissinCurves}"
    )

    # 3. End-to-end _buildPiecewiseTempoMap on Kissin Lento Bar 1-4 + Allegro Bar 5-8
    kissinBeats = [
        0.817, 1.638, 2.431, 3.279, 4.135, 5.102, 6.295, 7.603,
        8.911, 9.852, 10.779, 11.643, 12.671, 13.655, 15.081, 16.762,
    ] + [18.776 + k * 0.485 for k in range(20)]
    _, e2eChanges, e2eCurves = _buildPiecewiseTempoMap(
        kissinBeats, timeSigNum=4, regimeBoundaryBeats=[16], downbeats=[0, 4, 8, 12, 16, 20, 24, 28, 32]
    )
    assert all(c.startSec > kissinBeats[0] + 1.0 for c in e2eCurves if c.label == "rit."), (
        f"E2E rit. collided with Bar 1 opening tempo: {e2eCurves}"
    )
    assert all(tc.measureNumber not in (3, 4) for tc in e2eChanges), (
        f"[CP3B N3] Spurious mid-regime rubato metronome leaked in Bar 3-4 before Bar 5 Allegro: {e2eChanges}"
    )
    assert any(tc.measureNumber == 1 and tc.label in ("Lento", "Adagio", "Andante") for tc in e2eChanges)
    assert any(tc.measureNumber == 5 and tc.label == "Allegro" for tc in e2eChanges)


def test_rf3b2_05_lock_opening_regime_phase_zero_when_exact_meter_multiple() -> None:
    """[RF3B2-05] When validRbs[0] % bestMeter == 0 (e.g. 16 % 4 == 0), lock opening phase pLoc=0 (no stub bar)."""
    from engine.structure.MeterTempoMap import _buildPerRegimeDownbeats

    combined = np.zeros(32, dtype=np.float64)
    for k in (3, 7, 11, 15, 16, 20, 24, 28):
        combined[k] = 1.0
    dbs = _buildPerRegimeDownbeats(combined, bestMeter=4, bestPhase=3, regimeBoundaryBeats=[16])
    assert dbs[:5] == [0, 4, 8, 12, 16], f"Opening regime emitted stub bar instead of locking pLoc=0: {dbs}"

    # Non-multiple boundary (16 % 3 != 0) must still honor bestPhase=2
    dbs3 = _buildPerRegimeDownbeats(combined, bestMeter=3, bestPhase=2, regimeBoundaryBeats=[16])
    assert dbs3[0] == 2, f"Non-multiple opening regime should keep bestPhase=2, got {dbs3}"


def test_ghp03_beat_sync_harmonic_change_uses_p85_on_opening_beat() -> None:
    """[GHP-03] Active Beat 0 in nBeats>2 must use 85th percentile of beatHarm[1:] for intro phase stability."""
    cMaj = (48, 52, 55, 60)
    gMaj = (43, 47, 50, 55)
    fMaj = (41, 45, 48, 53)
    chords = [cMaj, cMaj, cMaj, cMaj, gMaj, gMaj, gMaj, fMaj]
    audio = _makeChordAudio(chords, beatDurSec=0.5, sr=SR)
    beatTimes = [k * 0.5 for k in range(len(chords))]
    harm = _beatSyncHarmonicChange(beatTimes, audio, SR)
    assert harm[0] > 0.5, f"Opening beatHarm[0] collapsed to median instead of p85: harm={harm.tolist()}"


def test_cp1b_r02_no_accel_on_slowing_bar_applause_cadence_and_interior_fermata() -> None:
    """[CP1B R-02] No accel. on raw-slowing bar, applause spike ignored in ClosingCadenceAligner, & sparse Bar 2 fermata detected."""
    from engine.Config import loadPreset
    from engine.Schema import CandidateNoteGraph, NoteEvent, TempoChangeEvent
    from engine.structure.ClosingCadenceAligner import _extractClosingCadenceCluster
    from engine.structure.FormAnalyzer import analyzeMusicalForm
    from engine.structure.MeterTempoMap import _detectTempoCurves

    # 1. Median-smoothed bars show 113->113->123->134 accel., but Bar 2 (idx=1) raw BPM dipped 122->101 (-17%!) -> accel. must start at Bar 3 (idx=2)!
    smoothBpms = np.array([115.0, 113.0, 116.0, 124.0, 134.0, 136.0], dtype=np.float64)
    rawBpms = np.array([122.0, 101.0, 114.0, 124.0, 135.0, 136.0], dtype=np.float64)
    barStarts = [0.0, 2.0, 4.3, 6.4, 8.3, 10.1]
    curves = _detectTempoCurves(smoothBpms, barStarts, timeSigNum=4, regimeBarSet=set(), rawBarBpms=rawBpms)
    assert len(curves) == 1 and curves[0].label == "accel."
    assert curves[0].startSec == pytest.approx(4.3, abs=1e-3), f"accel. started on raw-slowing bar: {curves[0]}"

    # 1b. Fermata bar (41.5 BPM) followed by +28.7% a-tempo recovery (53.4 BPM) must NOT emit median-smeared rit. on Bar 2
    fermSmooth = np.array([57.2, 53.4, 41.5, 31.6], dtype=np.float64)
    fermRaw = np.array([57.2, 41.5, 53.4, 31.6], dtype=np.float64)
    fermStarts = [0.7, 4.9, 10.7, 15.2]
    fermChanges = [TempoChangeEvent(measureNumber=1, timeSec=0.7, tempoBpm=57.2, label="Lento")]
    fermCurves = _detectTempoCurves(fermSmooth, fermStarts, timeSigNum=4, regimeBarSet=set(), tempoChanges=fermChanges, rawBarBpms=fermRaw)
    assert fermCurves == [], f"False rit. emitted on fermata-then-a-tempo opening: {fermCurves}"

    # 2. Isolated short applause/cough spike #84 (+4.6s after final chord) must be ignored by _extractClosingCadenceCluster
    ordered = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=10.0, offsetSec=10.5, velocity=90),
        NoteEvent(instrumentId="piano_rh", midiPitch=81, onsetSec=203.97, offsetSec=204.05, velocity=100),
        NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=203.97, offsetSec=204.05, velocity=105),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=208.60, offsetSec=208.64, velocity=95),
    ]
    cad = _extractClosingCadenceCluster(ordered)
    assert len(cad) == 2 and all(n.onsetSec < 204.1 for n in cad), f"Applause spike hijacked cadence cluster: {cad}"

    # 3. Sparse Bar 2 phrase-end fermata (1.60s final beat snapping back to 1.08s on Bar 3) detected cleanly
    bts = [
        0.7, 1.73, 2.77, 3.80,
        4.90, 6.02, 7.47, 9.08,
        10.69, 11.79, 12.87, 13.99,
        15.19, 16.54, 18.24, 20.52, 22.78,
    ]
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=t, offsetSec=t + 0.8, velocity=70)
        for t in (0.7, 4.9, 7.47, 10.69, 15.19, 18.24)
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=57.0, timeSigNum=4, timeSigDen=4, durationSec=23.0,
        beatTimesSec=bts, notes=notes,
        tempoChanges=[
            TempoChangeEvent(measureNumber=1, timeSec=0.7, tempoBpm=57.0, label="Lento"),
            TempoChangeEvent(measureNumber=5, timeSec=22.78, tempoBpm=128.0, label="Allegro"),
        ],
    )
    markers, _ = analyzeMusicalForm(g, loadPreset("solo_piano"))
    fermataBars = sorted(fm.measureNumber for fm in markers if fm.markerType == "fermata")
    assert 2 in fermataBars and 4 in fermataBars, f"Expected Bar 2 & Bar 4 fermatas, got {fermataBars}"



