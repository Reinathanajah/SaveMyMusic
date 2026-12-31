from __future__ import annotations

import math

import numpy as np
import pytest

from engine.Schema import NoteEvent, TempoChangeEvent, TempoCurveEvent, TimeSigChangeEvent
from engine.structure.MeterTempoMap import (
    _alignMeterAndDownbeats,
    _beatSyncHarmonicChange,
    _bestPhaseForMeter,
    _buildPiecewiseTempoMap,
    _computeSmoothBarBpms,
    _detectTempoCurves,
    alignMeterPerRegimeAndDownbeats,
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


def test_fx50_no_tempo_change_curve_conflict() -> None:
    """TempoChangeEvent must not conflict on the same bar inside an active TempoCurveEvent."""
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
        assert not conflicting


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


def test_rf3b2_03_no_bar1_rit_and_regime_tempo_changes() -> None:
    """Do not start rit. at Bar 1 when Bar 1 already has opening tempo; preserve regime Allegro jump."""
    kissinBpms = np.array([72.33, 63.83, 50.25, 39.31, 123.71, 123.71], dtype=np.float64)
    kissinStarts = [0.817, 4.135, 8.911, 12.671, 18.776, 20.716]
    openChanges = [TempoChangeEvent(measureNumber=1, timeSec=0.817, tempoBpm=72.3, label="Lento")]
    kissinCurves = _detectTempoCurves(
        kissinBpms, kissinStarts, timeSigNum=4, regimeBarSet={4}, tempoChanges=openChanges
    )
    assert all(c.startSec >= kissinStarts[1] - 1e-4 for c in kissinCurves if c.label == "rit.")

    kissinBeats = [
        0.817, 1.638, 2.431, 3.279, 4.135, 5.102, 6.295, 7.603,
        8.911, 9.852, 10.779, 11.643, 12.671, 13.655, 15.081, 16.762,
    ] + [18.776 + k * 0.485 for k in range(20)]
    _, e2eChanges, e2eCurves = _buildPiecewiseTempoMap(
        kissinBeats, timeSigNum=4, regimeBoundaryBeats=[16], downbeats=[0, 4, 8, 12, 16, 20, 24, 28, 32]
    )
    assert all(c.startSec > kissinBeats[0] + 1.0 for c in e2eCurves if c.label == "rit.")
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


def test_cp1b_r02_no_accel_on_slowing_bar() -> None:
    """No accel. on raw-slowing bar and no false rit. on fermata-then-a-tempo opening."""
    smoothBpms = np.array([115.0, 113.0, 116.0, 124.0, 134.0, 136.0], dtype=np.float64)
    rawBpms = np.array([122.0, 101.0, 114.0, 124.0, 135.0, 136.0], dtype=np.float64)
    barStarts = [0.0, 2.0, 4.3, 6.4, 8.3, 10.1]
    curves = _detectTempoCurves(smoothBpms, barStarts, timeSigNum=4, regimeBarSet=set(), rawBarBpms=rawBpms)
    assert len(curves) == 1 and curves[0].label == "accel."
    assert curves[0].startSec == pytest.approx(4.3, abs=1e-3)

    fermSmooth = np.array([57.2, 53.4, 41.5, 31.6], dtype=np.float64)
    fermRaw = np.array([57.2, 41.5, 53.4, 31.6], dtype=np.float64)
    fermStarts = [0.7, 4.9, 10.7, 15.2]
    fermChanges = [TempoChangeEvent(measureNumber=1, timeSec=0.7, tempoBpm=57.2, label="Lento")]
    fermCurves = _detectTempoCurves(fermSmooth, fermStarts, timeSigNum=4, regimeBarSet=set(), tempoChanges=fermChanges, rawBarBpms=fermRaw)
    assert fermCurves == []


def test_meter_6_4_alla_breve_and_dynamic_per_regime_time_sig_changes() -> None:
    """Verify 6/4 vs 6/8, 2/2 vs 4/4, and multi-regime 4/4 -> 6/4 -> 2/2 TimeSigChangeEvent emission."""
    fps = 100
    # 1) 6/4 (110 BPM quarter beats, binary subdivision, 6-beat cycle) vs 6/8 (200 BPM eighth beats)
    bts64 = [k * (60.0 / 110.0) for k in range(36)]
    env64 = np.zeros(int(bts64[-1] * fps) + 40, dtype=np.float64)
    for k, t in enumerate(bts64):
        env64[int(round(t * fps))] = 1.0 if (k % 6 == 0) else (0.45 if k % 6 == 3 else 0.12)
        if k + 1 < len(bts64):
            env64[int(round((t + 0.5 * (bts64[k + 1] - t)) * fps))] = 0.25
    num64, den64, _ = _alignMeterAndDownbeats(bts64, env64, np.zeros(int((bts64[-1] + 1) * SR), dtype=np.float32), SR, [], fps=fps)
    assert (num64, den64) == (6, 4), f"Expected 6/4 at 110 BPM binary feel, got {num64}/{den64}"

    bts68Fast = [k * 0.30 for k in range(36)]  # 200 BPM eighths
    env68 = np.zeros(int(bts68Fast[-1] * fps) + 40, dtype=np.float64)
    for k, t in enumerate(bts68Fast):
        env68[int(round(t * fps))] = 1.0 if (k % 6 == 0) else (0.45 if k % 6 == 3 else 0.12)
    num68, den68, _ = _alignMeterAndDownbeats(bts68Fast, env68, np.zeros(int((bts68Fast[-1] + 1) * SR), dtype=np.float32), SR, [], fps=fps)
    assert (num68, den68) == (6, 8), f"Expected 6/8 at 200 BPM eighths, got {num68}/{den68}"

    # 2) Multi-regime 4/4 (16 beats @ 60 BPM) -> 6/4 (24 beats @ 110 BPM) -> 2/2 (20 beats @ 160 BPM half-pulse)
    btsMulti: list[float] = [0.0]
    for _ in range(16):
        btsMulti.append(btsMulti[-1] + 1.0)
    for _ in range(24):
        btsMulti.append(btsMulti[-1] + (60.0 / 110.0))
    for _ in range(19):
        btsMulti.append(btsMulti[-1] + (60.0 / 160.0))
    envMulti = np.zeros(int(btsMulti[-1] * fps) + 40, dtype=np.float64)
    for k, t in enumerate(btsMulti):
        if k < 16:
            envMulti[int(round(t * fps))] = 1.0 if (k % 4 == 0) else (0.35 if k % 4 == 2 else 0.10)
        elif k < 40:
            r = k - 16
            envMulti[int(round(t * fps))] = 1.0 if (r % 6 == 0) else (0.40 if r % 6 == 3 else 0.10)
        else:
            r = k - 40
            envMulti[int(round(t * fps))] = 1.0 if (r % 4 == 0) else (0.95 if r % 4 == 2 else 0.10)
    silentM = np.zeros(int((btsMulti[-1] + 1.0) * SR), dtype=np.float32)
    bNum, bDen, dbsM, tsChanges = alignMeterPerRegimeAndDownbeats(btsMulti, envMulti, silentM, SR, [16, 40], fps=fps)
    assert (bNum, bDen) == (4, 4), f"Opening regime should be 4/4, got {bNum}/{bDen}"
    assert [(c.measureNumber, c.timeSigNum, c.timeSigDen) for c in tsChanges] == [
        (5, 6, 4),
        (9, 2, 2),
    ], f"Expected 4/4->6/4(m5)->2/2(m9), got {tsChanges}, dbs={dbsM}"
    assert dbsM[:9] == [0, 4, 8, 12, 16, 22, 28, 34, 40]

    # Piecewise tempo map with mixed meters keeps 6/4 bar tempo ~110 BPM (not distorted by 4/4 unitScale)
    _, tempoCh, _ = _buildPiecewiseTempoMap(btsMulti, bNum, [16, 40], downbeats=dbsM, timeSigDen=bDen, timeSigChanges=tsChanges)
    m5Tempos = [tc.tempoBpm for tc in tempoCh if tc.measureNumber == 5]
    assert m5Tempos and 100.0 <= m5Tempos[0] <= 120.0, f"6/4 bar tempo distorted: {tempoCh}"

    # 3) Long 240-beat 6/4 signal with mid-piece 1-beat rubato slip must NOT collapse to 3/4 or 2/4
    btsLong = [k * 0.50 for k in range(241)]
    envLong64 = np.zeros(int(btsLong[-1] * fps) + 40, dtype=np.float64)
    for k, t in enumerate(btsLong):
        shifted = k if k < 120 else (k - 1)  # 1-beat phase slip at beat 120
        pos = shifted % 6
        envLong64[int(round(t * fps))] = 1.0 if pos == 0 else (0.38 if pos == 3 else 0.08)
    silentL = np.zeros(int((btsLong[-1] + 1.0) * SR), dtype=np.float32)
    nLong, dLong, _ = _alignMeterAndDownbeats(btsLong, envLong64, silentL, SR, [], fps=fps)
    assert (nLong, dLong) == (6, 4), f"Phase-slipped 240-beat 6/4 collapsed to {nLong}/{dLong}"

    # Pure 240-beat 3/4 waltz with 1-beat phase slip must stay 3/4 (never falsely promote to 6/4)
    envLong34 = np.zeros(int(btsLong[-1] * fps) + 40, dtype=np.float64)
    for k, t in enumerate(btsLong):
        shifted = k if k < 120 else (k - 1)
        envLong34[int(round(t * fps))] = 1.0 if (shifted % 3 == 0) else 0.08
    nW, dW, _ = _alignMeterAndDownbeats(btsLong, envLong34, silentL, SR, [], fps=fps)
    assert (nW, dW) == (3, 4), f"Phase-slipped 240-beat 3/4 misclassified as {nW}/{dW}"


def test_fast_alla_breve_bestm2_and_no_early_downbeat_pop_on_meter_change() -> None:
    """Fast 2/2 half-pulse promotes to 2/2 even when bestM==2; 120 BPM 2/4 stays 2/4; meter change never pops lastDb."""
    from engine.structure.MeterTempoMap import _stitchRegimeDownbeatsAndChanges

    fps = 100
    # 1) Fast 180 BPM strong-weak-strong-weak alla breve (c2 >= c4 -> bestM == 2) promotes to 2/2!
    btsFast22 = [k * (60.0 / 180.0) for k in range(32)]
    envFast22 = np.zeros(int(btsFast22[-1] * fps) + 40, dtype=np.float64)
    for k, t in enumerate(btsFast22):
        envFast22[int(round(t * fps))] = 1.0 if (k % 2 == 0) else 0.08
    silentF = np.zeros(int((btsFast22[-1] + 1.0) * SR), dtype=np.float32)
    nF, dF, _ = _alignMeterAndDownbeats(btsFast22, envFast22, silentF, SR, [], fps=fps)
    assert (nF, dF) == (2, 2), f"Fast 180 BPM alla breve split into {nF}/{dF}"

    # 2) Moderate 120 BPM 2/4 march stays 2/4 (must not promote to 2/2)
    bts24 = [k * 0.50 for k in range(32)]
    env24 = np.zeros(int(bts24[-1] * fps) + 40, dtype=np.float64)
    for k, t in enumerate(bts24):
        env24[int(round(t * fps))] = 1.0 if (k % 2 == 0) else 0.08
    silent24 = np.zeros(int((bts24[-1] + 1.0) * SR), dtype=np.float32)
    n24, d24, _ = _alignMeterAndDownbeats(bts24, env24, silent24, SR, [], fps=fps)
    assert (n24, d24) == (2, 4), f"120 BPM 2/4 march misclassified as {n24}/{d24}"

    # 3) _stitchRegimeDownbeatsAndChanges with rem=2 in 6/4 -> 4/4 keeps lastDb (never pops 1 bar early!)
    btsSt = [k * 0.5 for k in range(40)]
    combSt = np.zeros(40, dtype=np.float64)
    _, _, dbsSt, chSt = _stitchRegimeDownbeatsAndChanges(
        btsSt, combSt, segs=[(0, 20), (20, 40)], segMeters=[(6, 4, 6), (4, 4, 4)], validRbs=[20]
    )
    assert 18 in dbsSt and 20 in dbsSt, f"lastDb=18 was popped backward on 6/4->4/4 change: {dbsSt}"
    assert chSt and chSt[0].timeSec == pytest.approx(btsSt[20], abs=1e-4)


def test_hypermetric_3_4_and_aligned_regime_boundary_no_overlength_bar() -> None:
    """2-bar alternating 3/4 (strong lag-6, weak lag-4, BIC(3)<BIC(6)) selects 3/4; aligned rb keeps continuous bars."""
    from engine.structure.MeterTempoMap import _buildPerRegimeDownbeats

    fps = 100
    # Multi-section hypermetric 3/4: alternating 2-bar phrases make c3 < 0 & c4 < 0 while lag-6 dominates and BIC(3) < BIC(6)
    rng = np.random.default_rng(42)
    seqH = (
        [0.2, 0.85, 0.25, 0.2, 0.2, 0.85] * 4
        + [0.85, 0.2, 0.2, 0.25, 0.2, 0.2] * 4
        + [0.7, 0.25, 0.2, 0.25, 0.7, 0.2] * 4
    )
    btsH = [k * 0.60 for k in range(len(seqH))]
    envH = np.zeros(int(btsH[-1] * fps) + 40, dtype=np.float64)
    for k, t in enumerate(btsH):
        envH[int(round(t * fps))] = max(0.05, seqH[k] + float(rng.normal(0.0, 0.24)))
    silentH = np.zeros(int((btsH[-1] + 1.0) * SR), dtype=np.float32)
    nH, dH, dbsH = _alignMeterAndDownbeats(btsH, envH, silentH, SR, [], fps=fps)
    assert (nH, dH) == (3, 4), f"Hypermetric 3/4 misclassified as {nH}/{dH}"
    assert all(b - a == 3 for a, b in zip(dbsH, dbsH[1:]))

    # Aligned regime boundary at beat 24 (24 % 3 == 0) with quiet negative tail must NOT insert a 5-beat bar (21 -> 26)
    combTail = np.concatenate([np.tile([0.8, 0.1, -0.3], 8), np.tile([-0.4, -0.5, -0.1], 6)])
    dbsTail = _buildPerRegimeDownbeats(combTail, bestMeter=3, bestPhase=0, regimeBoundaryBeats=[24])
    assert 24 in dbsTail and max(b - a for a, b in zip(dbsTail, dbsTail[1:])) == 3, f"Over-length bar at rb=24: {dbsTail}"





