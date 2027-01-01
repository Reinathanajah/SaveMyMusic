from __future__ import annotations

import math

import numpy as np
import pytest

from engine.Schema import NoteEvent, TempoChangeEvent
from engine.structure.BeatTracker import (
    DynamicBeatResult,
    _alignRegimeBoundaryBeats,
    _trimTailApplauseGlitches,
    disambiguateOverSubdividedBeats,
    mapTimeToFractionalBeat,
    shiftBeatsForPickupWithMedianDt,
    trackDynamicBeatsAndTempo,
)

SR = 44100


def test_fx46_pickup_shift_preserves_barlines_and_cross_regime_phase() -> None:
    """shiftBeatsForPickupWithMedianDt must not shift barlines when no lead beats fit, nor erase regime phase."""
    beatsNoRoom = [0.05 + k * 0.5 for k in range(16)]
    dbsIn = [1, 5, 9, 13]
    outBeats, outDbs, outRb = shiftBeatsForPickupWithMedianDt(beatsNoRoom, dbsIn, [], tsNum=4)
    assert outBeats == beatsNoRoom
    assert outDbs == dbsIn
    assert outRb == []

    beatsWithRoom = [2.0 + k * 0.5 for k in range(16)]
    dbsRegime = [1, 5, 10, 14]
    outBeats2, outDbs2, outRb2 = shiftBeatsForPickupWithMedianDt(beatsWithRoom, dbsRegime, [10], tsNum=4)
    assert len(outBeats2) == 19
    assert outRb2 == [13]
    assert outDbs2 == [0, 4, 8, 13, 17]


def test_fx46_align_regime_boundary_respects_3_4_6_8_no_history_pop_no_neg_slice() -> None:
    """[FX46.1] _alignRegimeBoundaryBeats must respect 3/4 & 6/8, never pop earlier regimes, and guard idx < 0."""
    env = np.ones(2000, dtype=np.float64)

    # 3/4 Waltz: 9 beats (3 complete bars of 3/4) must NOT be popped to 8 by hardcoded % 4
    waltzBeats = [k * 0.5 for k in range(9)]
    _alignRegimeBoundaryBeats(waltzBeats, newT0=4.5, envBeat=env, fps=100, beatsPerBar=3)
    assert len(waltzBeats) == 9, f"3/4 waltz bar corrupted by hardcoded %4: len={len(waltzBeats)}"

    # 6/8 meter: 12 beats (2 complete bars of 6/8) stays 12
    meter68 = [k * 0.35 for k in range(12)]
    _alignRegimeBoundaryBeats(meter68, newT0=4.2, envBeat=env, fps=100, beatsPerBar=6)
    assert len(meter68) == 12

    # Multi-regime history protection: Regime 1 is [0..8) (weak beat at idx 2), Regime 2 has 5 beats (rem=1 in 4/4)
    envWeakBar1 = np.ones(2000, dtype=np.float64)
    envWeakBar1[95:105] = 0.0  # idx 2 (t=1.0s) has 0 energy in Regime 1
    multiBeats = [k * 0.5 for k in range(13)]
    _alignRegimeBoundaryBeats(multiBeats, newT0=6.5, envBeat=envWeakBar1, fps=100, beatsPerBar=4, prevBoundaryIdx=8)
    assert 1.0 in multiBeats, "Popped historical beat from Regime 1 instead of current regime tail!"
    assert len(multiBeats) == 12

    # Negative beat timestamp must not crash ValueError or negative-slice envBeat
    negBeats = [-0.05, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    _alignRegimeBoundaryBeats(negBeats, newT0=4.5, envBeat=env, fps=100, beatsPerBar=4)
    assert len(negBeats) in (8, 9)


def test_fx46_trim_tail_applause_preserves_fermata_coda_pedal_and_empty() -> None:
    """[FX46.2] Deterministic O(N) applause trim protects sustained pedal notes & fermata coda chords, trims 10-note applause."""
    assert _trimTailApplauseGlitches([]) == []
    assert _trimTailApplauseGlitches(None) == []

    # Case A: Sustained bass pedal [20.0, 26.0] under short notes [20.5, 20.7] and final bell notes [23.5, 23.6]
    pedalPiece = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + (k % 8), onsetSec=float(k), offsetSec=float(k) + 0.5, velocity=80)
        for k in range(20)
    ]
    pedalPiece.extend([
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=20.0, offsetSec=26.0, velocity=90),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=20.5, offsetSec=20.7, velocity=75),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=23.5, offsetSec=23.6, velocity=70),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=23.55, offsetSec=23.65, velocity=70),
    ])
    keptPedal = _trimTailApplauseGlitches(pedalPiece, strictGap=False)
    assert len(keptPedal) == len(pedalPiece), "Deleted final bell notes sounding over sustained bass pedal!"

    # Case B: Legitimate sustained fermata final coda chord (dur=2.0s) after 4.0s Grand Pause past t=25s
    codaPiece = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + (k % 12), onsetSec=float(k), offsetSec=float(k) + 0.5, velocity=80)
        for k in range(30)
    ]
    for p in (48, 52, 55, 60):
        codaPiece.append(
            NoteEvent(instrumentId="piano_lh" if p < 55 else "piano_rh", midiPitch=p, onsetSec=33.5, offsetSec=35.5, velocity=88)
        )
    keptCoda = _trimTailApplauseGlitches(codaPiece, strictGap=True)
    assert len(keptCoda) == 34, f"Deleted legitimate final fermata coda chord: kept {len(keptCoda)}/34"

    # Case C: Genuine 10-note applause burst (short 0.08s clicks) after 6.0s silence past t=25s MUST be trimmed
    applausePiece = list(codaPiece[:30])
    for k in range(10):
        applausePiece.append(
            NoteEvent(instrumentId="piano_rh", midiPitch=70 + (k % 5), onsetSec=36.0 + k * 0.09, offsetSec=36.08 + k * 0.09, velocity=40)
        )
    trimmedApp = _trimTailApplauseGlitches(applausePiece, strictGap=True)
    assert len(trimmedApp) == 30, f"Failed to trim 10-note applause burst: len={len(trimmedApp)}"


def test_fx46_map_time_to_fractional_beat_hardening() -> None:
    """[FX46.3] mapTimeToFractionalBeat handles empty beats, t<bts[0], duplicates, non-monotonic, allargando tail, & NaN."""
    # Empty beatTimesSec -> finite >= 0
    assert abs(mapTimeToFractionalBeat(1.2, [], fallbackTempoBpm=120.0) - 2.4) < 1e-6

    # t < bts[0] must preserve strictly increasing pre-beat-0 order (NOT collapse all pickup notes to 0.0!)
    bts = [2.0, 2.5, 3.0, 3.5]
    b05 = mapTimeToFractionalBeat(0.5, bts)
    b10 = mapTimeToFractionalBeat(1.0, bts)
    b15 = mapTimeToFractionalBeat(1.5, bts)
    assert b05 < b10 < b15 < 0.0, f"Pre-beat-0 notes collapsed to 0.0: {(b05, b10, b15)}"
    assert mapTimeToFractionalBeat(2.0, bts) == 0.0

    # Duplicate timestamps & all-equal timestamps -> finite, no ZeroDivisionError
    assert math.isfinite(mapTimeToFractionalBeat(1.0, [0.0, 1.0, 1.0, 2.0]))
    assert math.isfinite(mapTimeToFractionalBeat(1.0, [1.0, 1.0, 1.0]))

    # Non-monotonic timestamps -> handled cleanly & monotonically
    assert 1.0 <= mapTimeToFractionalBeat(1.5, [0.0, 1.0, 0.8, 2.0]) <= 3.0

    # Stretched final allargando beat (last interval 2.0s after 0.5s beats) extrapolates with median ~0.5s
    btsAllarg = [0.0, 0.5, 1.0, 1.5, 3.5]
    bAfter = mapTimeToFractionalBeat(4.5, btsAllarg)  # +1.0s past 3.5s -> +2.0 beats -> ~6.0 (not 4.5!)
    assert bAfter >= 5.5, f"Allargando tail distorted post-end extrapolation: {bAfter:.3f}"

    # NaN timeSec returns consistent 0.0 regardless of beat list length
    assert mapTimeToFractionalBeat(float("nan"), bts) == 0.0
    assert mapTimeToFractionalBeat(float("nan"), []) == 0.0


def test_fx46_musical_end_offset_sec_guards_inf_nan_and_no_dead_import() -> None:
    """[FX46.3] musicalEndSec uses max(offsetSec), +Inf/NaN never infinite-loops, DynamicBeatResult validates, no dead import."""
    # Sustained final chord [4.0, 8.0] on 9.0s audio: beatTimesSec must cover up to >= 7.5s (not stop at 4.4s!)
    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=float(k) * 0.5, offsetSec=float(k) * 0.5 + 0.4, velocity=85)
        for k in range(8)
    ]
    notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=4.0, offsetSec=8.0, velocity=90))
    audio9s = np.zeros(9 * SR, dtype=np.float32)
    res = trackDynamicBeatsAndTempo(audio9s, sampleRate=SR, notes=notes)
    assert res.beatTimesSec[-1] >= 7.5, f"musicalEndSec truncated sustained final chord: lastBeat={res.beatTimesSec[-1]}"

    # +Inf / NaN audio & empty audio never crash or infinite-loop
    dirtyAudio = np.zeros(2 * SR, dtype=np.float32)
    dirtyAudio[10] = np.nan
    dirtyAudio[20] = np.inf
    resDirty = trackDynamicBeatsAndTempo(dirtyAudio, sampleRate=SR, notes=None)
    assert len(resDirty.beatTimesSec) >= 1 and all(math.isfinite(t) for t in resDirty.beatTimesSec)
    assert resDirty.globalTempoBpm > 0 and resDirty.timeSigDen > 0

    resEmpty = trackDynamicBeatsAndTempo(np.zeros(0, dtype=np.float32), sampleRate=SR, notes=None)
    assert len(resEmpty.beatTimesSec) >= 1 and resEmpty.globalTempoBpm > 0

    # Bypassed Pydantic NoteEvent with +Inf offsetSec must NOT trigger infinite loop or OOM
    infNotes = [
        NoteEvent.model_construct(
            instrumentId="piano_rh", midiPitch=60, onsetSec=0.5, offsetSec=float("inf"), velocity=80
        )
    ]
    resInfNote = trackDynamicBeatsAndTempo(np.zeros(2 * SR, dtype=np.float32), sampleRate=SR, notes=infNotes)
    assert len(resInfNote.beatTimesSec) >= 1 and all(math.isfinite(t) for t in resInfNote.beatTimesSec)

    # DynamicBeatResult schema validation
    with pytest.raises(ValueError):
        DynamicBeatResult(
            beatTimesSec=[0.0], downbeatBeatIndices=[0], timeSigNum=4, timeSigDen=0,
            globalTempoBpm=100.0, tempoChanges=[TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=100.0)],
            tempoCurves=[], regimeBoundariesSec=[],
        )
    with pytest.raises(ValueError):
        DynamicBeatResult(
            beatTimesSec=[0.0], downbeatBeatIndices=[0], timeSigNum=4, timeSigDen=4,
            globalTempoBpm=-10.0, tempoChanges=[], tempoCurves=[], regimeBoundariesSec=[],
        )


def test_rf2b2_05_06_07_cache_mutation_anacrusis_non4_and_int_pcm(monkeypatch: pytest.MonkeyPatch) -> None:
    """[RF2B2-05/06/07] Interior mutation invalidates beat cache, downbeats/timeSigDen forwarded, int/uint8 PCM normalized."""
    import engine.structure.BeatTracker as btMod

    # RF2B2-05: Mutating interior beat bts[1] (leaving first, mid, last unchanged!) must NOT hit stale cache
    bts = [0.0, 0.5, 1.0, 1.5, 2.0]
    assert mapTimeToFractionalBeat(0.5, bts) == pytest.approx(1.0)
    bts[1] = 0.25
    assert mapTimeToFractionalBeat(0.5, bts) == pytest.approx(1.0 + (0.25 / 0.75), abs=1e-4), (
        f"Interior list mutation served stale cache: got {mapTimeToFractionalBeat(0.5, bts)}"
    )
    assert mapTimeToFractionalBeat(1.0, None, fallbackTempoBpm=120.0) == pytest.approx(2.0)  # type: ignore[arg-type]

    # RF2B2-06: trackDynamicBeatsAndTempo must forward downbeats & timeSigDen into _buildPiecewiseTempoMap
    captured: dict[str, object] = {}
    origBuild = btMod._buildPiecewiseTempoMap

    def _spyBuild(beatTimes, timeSigNum, regimeBoundaryBeats, downbeats=None, timeSigDen=4, timeSigChanges=None):
        captured["downbeats"] = downbeats
        captured["timeSigDen"] = timeSigDen
        captured["timeSigChanges"] = timeSigChanges
        return origBuild(
            beatTimes,
            timeSigNum,
            regimeBoundaryBeats,
            downbeats=downbeats,
            timeSigDen=timeSigDen,
            timeSigChanges=timeSigChanges,
        )

    def _fakeAlign(beatTimes, envBass, audio, sampleRate, regimeBoundaryBeats, fps=100, styleMeterLogPriors=None):
        return 6, 8, list(range(2, len(beatTimes), 6)), []

    monkeypatch.setattr(btMod, "_buildPiecewiseTempoMap", _spyBuild)
    monkeypatch.setattr(btMod, "alignMeterPerRegimeAndDownbeats", _fakeAlign)
    notes68 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=round(k * 0.25, 4), offsetSec=round(k * 0.25 + 0.20, 4), velocity=80)
        for k in range(32)
    ]
    res68 = trackDynamicBeatsAndTempo(np.zeros(8 * SR, dtype=np.float32), sampleRate=SR, notes=notes68)
    assert captured.get("timeSigDen") == 8, f"timeSigDen not forwarded to _buildPiecewiseTempoMap: {captured}"
    assert captured.get("downbeats") is not None and len(captured["downbeats"]) > 0  # type: ignore[arg-type]
    assert res68.timeSigNum == 6 and res68.timeSigDen == 8

    from engine.ingress.FFmpegLoader import toMonoFiniteFloat32

    monoI16 = toMonoFiniteFloat32(np.array([-32768, 0, 16384], dtype=np.int16))
    assert np.allclose(monoI16, [-1.0, 0.0, 0.5], atol=1e-4)
    monoU8 = toMonoFiniteFloat32(np.full(256, 128, dtype=np.uint8))
    assert np.allclose(monoU8, 0.0, atol=1e-6), f"uint8 silence (128) not normalized to 0.0: max={np.max(np.abs(monoU8))}"


def test_rf3b2_02_align_regime_boundary_trims_rem2_weak_tail_beats() -> None:
    """[RF3B2-02] When beatsPerBar==4 and segLen % 4 == 2, trim 2 weak/virtual tail beats so regime aligns to barline."""
    fps = 100
    beats18 = [0.5 + k * 0.9 for k in range(18)]
    env = np.zeros(2500, dtype=np.float64)
    weakIdxs = {14, 16}
    for idx, t in enumerate(beats18):
        env[int(round(t * fps))] = 0.05 if idx in weakIdxs else 1.0
    weakTimes = {beats18[14], beats18[16]}

    _alignRegimeBoundaryBeats(beats18, newT0=18.5, envBeat=env, fps=fps, beatsPerBar=4, prevBoundaryIdx=0)
    assert len(beats18) == 16, f"rem==2 in 4/4 not aligned to multiple of 4: len={len(beats18)}"
    assert all(wt not in beats18 for wt in weakTimes), f"Weak virtual tail beats survived: {beats18}"

    multiBeats = [k * 0.5 for k in range(18)]
    envMulti = np.ones(1500, dtype=np.float64)
    envMulti[int(round(multiBeats[2] * fps)) - 4 : int(round(multiBeats[2] * fps)) + 5] = 0.0
    envMulti[int(round(multiBeats[15] * fps)) - 4 : int(round(multiBeats[15] * fps)) + 5] = 0.0
    envMulti[int(round(multiBeats[17] * fps)) - 4 : int(round(multiBeats[17] * fps)) + 5] = 0.0
    _alignRegimeBoundaryBeats(multiBeats, newT0=9.5, envBeat=envMulti, fps=fps, beatsPerBar=4, prevBoundaryIdx=8)
    assert (len(multiBeats) - 8) == 8, f"Multi-regime rem==2 did not trim to 8 beats: len={len(multiBeats)}"
    assert 1.0 in multiBeats, "rem==2 trimming touched earlier regime history!"


def test_over_subdivided_beats_fold_per_regime_and_preserve_fast_or_flat() -> None:
    fps = 100
    reg0 = [round(k * 0.60, 4) for k in range(16)]
    reg1 = [round(9.60 + k * 0.30, 4) for k in range(24)]
    allBeats = reg0 + reg1
    clusters = [(t, [NoteEvent(instrumentId="cello", midiPitch=45, onsetSec=t, offsetSec=t + 0.25, velocity=82)]) for t in allBeats]
    nFrames = int(round((allBeats[-1] + 1.0) * fps))
    envDeep = np.zeros(nFrames, dtype=np.float64)
    envBass = np.zeros(nFrames, dtype=np.float64)
    envHarm = np.zeros(nFrames, dtype=np.float64)
    for idx, t in enumerate(reg0):
        envDeep[int(round(t * fps))] = 1.0
        envBass[int(round(t * fps))] = 1.0
    for idx, t in enumerate(reg1):
        val = 1.0 if (idx % 2 == 0) else 0.1
        envDeep[int(round(t * fps))] = val
        envBass[int(round(t * fps))] = val
        envHarm[int(round(t * fps))] = val

    folded, newRbs = disambiguateOverSubdividedBeats(allBeats, clusters, [16], envDeep, envBass, envHarm, fps=fps)
    assert newRbs == [16] and len(folded) == 28
    assert np.median(np.diff(folded[16:])) == pytest.approx(0.60, abs=0.01)

    # Anti-FP 1: True fast Presto with 4 clusters/beat stays unfolded
    fastBeats = [round(k * (60.0 / 180.0), 4) for k in range(24)]
    fastClusters = [
        (round(t + sub * (60.0 / 720.0), 4), [NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=t, offsetSec=t + 0.06, velocity=80)])
        for t in fastBeats
        for sub in range(4)
    ]
    keptFast, _ = disambiguateOverSubdividedBeats(fastBeats, fastClusters, [], envDeep, envBass, envHarm, fps=fps)
    assert keptFast == fastBeats

    # Anti-FP 2: Flat uniform synthetic pulse with zero accent contrast stays unfolded
    flatBeats = [round(k * 0.25, 4) for k in range(24)]
    flatClusters = [(t, [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=t, offsetSec=t + 0.2, velocity=80)]) for t in flatBeats]
    flatEnv = np.zeros(800, dtype=np.float64)
    keptFlat, _ = disambiguateOverSubdividedBeats(flatBeats, flatClusters, [], flatEnv, flatEnv, flatEnv, fps=fps)
    assert keptFlat == flatBeats


def test_ellis_1state_motor_lock_prevents_premature_sixteenth_slip() -> None:
    """In local 4x16th motoric runs, 1-state Ellis DP must not slip 1 sixteenth early onto a bass spike."""
    from engine.structure.BeatDPTracker import _buildClusterCumCounts, _solve1stateEllisDp

    dpFps = 50.0
    nBeats = 10
    beatSec = 0.60
    nDp = int(round(nBeats * beatSec * dpFps)) + 10
    clusters = [
        (round(b * beatSec + sub * (beatSec / 4.0), 4), [NoteEvent(instrumentId="cello", midiPitch=44, onsetSec=0.0, offsetSec=0.1, velocity=90)])
        for b in range(nBeats)
        for sub in range(4)
    ]
    obs = np.full(nDp, -0.2, dtype=np.float64)
    for b in range(nBeats):
        obs[int(round(b * beatSec * dpFps))] = 1.0
    # Inject a spurious louder low-note spike 1 sixteenth early before beat 6 (3.45s vs 3.60s)
    obs[int(round((6 * beatSec - 0.15) * dpFps))] = 2.0
    tau50 = np.full(nDp, beatSec * dpFps, dtype=np.float64)
    cum = _buildClusterCumCounts(clusters, 0.0, nDp, dpFps)
    frames = _solve1stateEllisDp(obs, tau50, tightness=18.0, clusterCumCounts=cum)
    times = [f / dpFps for f in frames]
    assert any(abs(t - 3.60) <= 0.04 for t in times), f"Motor-locked 1-state DP slipped off 3.60s: {times}"
    assert all(abs(t - 3.45) > 0.04 for t in times), f"Motor-locked 1-state DP fell for premature 16th spike 3.45s: {times}"


def test_boundary_phase_slip_repair_fixes_compensating_stretch_without_touching_ritardando() -> None:
    """An early beat slip (0.46s) compensating a regime-cliff stretch (0.79s) re-aligns cleanly; true ritardando stays untouched."""
    fps = 100
    slipped = [0.0, 0.60, 1.20, 1.80, 2.40, 3.00, 3.60, 4.20, 4.80, 5.26, 5.86, 6.46]
    env = np.ones(800, dtype=np.float64)
    clusters = [(t, []) for t in (5.99, 6.60, 7.24)]
    _alignRegimeBoundaryBeats(slipped, newT0=7.24, envBeat=env, fps=fps, beatsPerBar=3, prevBoundaryIdx=0, clusters=clusters)
    assert len(slipped) == 12
    assert slipped[9] == pytest.approx(5.41, abs=0.02)
    assert slipped[10] == pytest.approx(5.99, abs=0.02)
    assert slipped[11] == pytest.approx(6.60, abs=0.02)

    # Anti-FP: genuine ritardando (no preceding <0.82*medDt contraction) must NOT be altered
    rit = [0.0, 0.60, 1.20, 1.80, 2.40, 3.00, 3.60, 4.25, 4.95, 5.70, 6.50, 7.35]
    snap = list(rit)
    _alignRegimeBoundaryBeats(rit, newT0=8.35, envBeat=env, fps=fps, beatsPerBar=3, prevBoundaryIdx=0)
    assert rit == snap


def test_short_opening_regime_infers_meter_from_main_regime_not_15_beat_3_4_trap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 15-beat Lento intro + fermata before a 4/4 Allegro must align to 16 beats (4/4), not false 3/4 (15%3==0)."""
    import engine.structure.BeatTracker as btMod

    lento15 = [round(1.0 + k * 1.0, 4) for k in range(15)]  # 1.0..15.0 (15 beats, 3.7s fermata before 18.7)
    allegro32 = [round(18.7 + k * 0.48, 4) for k in range(32)]

    monkeypatch.setattr(btMod, "_detectMacroRegimes", lambda dur, cl, aEnv, fps=100: [(0.0, 18.7, 1.2), (18.7, 35.0, 8.0)])
    seq = iter([list(lento15), list(allegro32)])
    monkeypatch.setattr(btMod, "_trackSingleRegimeBeats", lambda *a, **kw: next(seq))

    def _meterStub(bts, envBass, audio, sr, rbs, fps=100, styleMeterLogPriors=None):
        # Simulate the real trap: isolated 15-beat prefix guesses 3/4, whereas 32-beat Allegro & full piece are 4/4
        if len(bts) == 15:
            return 3, 4, [0, 3, 6, 9, 12], []
        return 4, 4, list(range(0, len(bts), 4)), []

    monkeypatch.setattr(btMod, "alignMeterPerRegimeAndDownbeats", _meterStub)
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=t, offsetSec=t + 0.35, velocity=80)
        for t in (lento15 + allegro32)
    ]
    res = trackDynamicBeatsAndTempo(np.zeros(36 * SR, dtype=np.float32), sampleRate=SR, notes=notes)
    allegroIdx = next(i for i, t in enumerate(res.beatTimesSec) if abs(t - 18.7) <= 0.05)
    assert allegroIdx % 4 == 0, f"Allegro shifted off barline (idx={allegroIdx}, mod4={allegroIdx % 4}): {res.beatTimesSec[:20]}"
