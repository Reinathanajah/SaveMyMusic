from __future__ import annotations

import numpy as np
import pytest

import engine.conductor.RMSGainCalibrator as rmsMod
from engine.conductor.RMSGainCalibrator import (
    _extractBreakBeatsFromReport,
    _quantizeCalibratedLadder,
    calibrateBeatDynamicsClosedLoopRms,
    evaluateDryWavEnvelopeMetrics,
)
from engine.conductor.RoutingPolicy import MUSESOUNDS_1NOTE_DBFS, _MUSESOUNDS_DYN_ORDER
from engine.Config import loadPreset
from engine.Schema import CandidateNoteGraph, NoteEvent


def _makeTone(amp: float, nSamples: int, sr: int = 22050) -> np.ndarray:
    t = np.arange(nSamples, dtype=np.float64) / float(sr)
    return (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def test_fx119_1_honors_caller_deadband_and_hysteresis_polish_params() -> None:
    """
    Audit #41 [F-01]:
      calibrateBeatDynamicsClosedLoopRms MUST honor caller deadbandDb & hysteresisDb
      (e.g. Polish Pass 4: deadbandDb=0.55, hysteresisDb=0.60) instead of silently overriding
      them with hardcoded floors max(..., 2.8) / max(..., 3.4).
    """
    sr = 22050
    preset = loadPreset("solo_piano")
    # 4 bars @ 120 BPM = 16 beats (8.0 s).
    # Live is uniform 0.18; syn is -2.2 dB quieter on Bars 1-2 ("f") and +2.2 dB louder on Bars 3-4 ("ff").
    # Error magnitude is ~2.2 dB: BELOW old hardcoded 2.8/3.4 floors, ABOVE Polish Pass 4 (0.55/0.60).
    nHalf = int(4.0 * sr)
    live = _makeTone(0.18, 2 * nHalf, sr)
    syn = np.concatenate([
        _makeTone(0.18 * (10.0 ** (-2.2 / 20.0)), nHalf, sr),
        _makeTone(0.18 * (10.0 ** (+2.2 / 20.0)), nHalf, sr),
    ])
    notes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=64,
            onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.45,
            velocity=84, dynamic="f" if k < 8 else "ff",
        )
        for k in range(16)
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=8.0,
        tempoBpm=120.0,
        beatTimesSec=[k * 0.5 for k in range(16)],
        beatTemposBpm=[120.0] * 16,
        beatPlaybackDynamics=["f"] * 8 + ["ff"] * 8,
        notes=notes,
        globalControllerReport={"suddenTempoBreakpoints": [8], "suddenDynamicBreakpoints": [3]},
    )

    calPolish, repPolish = calibrateBeatDynamicsClosedLoopRms(
        g, live, syn, preset, sampleRate=sr,
        damping=0.80, deadbandDb=0.55, hysteresisDb=0.60, sigmaSmooth=0.0,
    )
    assert repPolish.dynamicLevelsChanged >= 8, (
        f"Polish Pass 4 params (deadbandDb=0.55, hysteresisDb=0.60) were hijacked; changed={repPolish.dynamicLevelsChanged}"
    )
    assert calPolish.beatPlaybackDynamics[:4] == ["ff"] * 4
    assert calPolish.beatPlaybackDynamics[8:12] == ["f"] * 4

    # Conversely, wide caller deadbandDb=3.0, hysteresisDb=3.5 must suppress the 2.2 dB error
    calWide, repWide = calibrateBeatDynamicsClosedLoopRms(
        g, live, syn, preset, sampleRate=sr,
        damping=0.80, deadbandDb=3.0, hysteresisDb=3.5, sigmaSmooth=0.0,
    )
    assert repWide.dynamicLevelsChanged == 0
    assert calWide.beatPlaybackDynamics == g.beatPlaybackDynamics


def test_fx119_1_extract_break_beats_reads_camel_and_snake_case() -> None:
    """
    Audit #41 [F-02]:
      _extractBreakBeatsFromReport MUST read both camelCase (GlobalControllerReport.model_dump())
      and snake_case breakpoint keys so subito dynamic/tempo breakpoints are never silenced.
    """
    camelRep = {"suddenTempoBreakpoints": [6], "suddenDynamicBreakpoints": [3]}
    bbCamel, cutsCamel = _extractBreakBeatsFromReport(camelRep, beatsPerBar=4, nBeats=16)
    assert bbCamel == {6, 8}, f"camelCase breakpoints silently dropped: {bbCamel}"
    assert cutsCamel == [0, 6, 8, 16]

    snakeRep = {"sudden_tempo_breakpoints": [6], "sudden_dynamic_breakpoints": [3]}
    bbSnake, cutsSnake = _extractBreakBeatsFromReport(snakeRep, beatsPerBar=4, nBeats=16)
    assert bbSnake == {6, 8}
    assert cutsSnake == [0, 6, 8, 16]

    mixedRep = {
        "suddenTempoBreakpoints": [4],
        "sudden_tempo_breakpoints": [12, 999],
        "suddenDynamicBreakpoints": [2],
        "sudden_dynamic_breakpoints": [4],
    }
    bbMix, cutsMix = _extractBreakBeatsFromReport(mixedRep, beatsPerBar=4, nBeats=16)
    assert bbMix == {4, 12}
    assert cutsMix == [0, 4, 12, 16]


def test_fx119_2_single_bar_or_silent_never_returns_false_zero_mae() -> None:
    """
    Audit #41 [F-03]:
      When len(barLa) < 2, evaluateDryWavEnvelopeMetrics MUST NOT return bar_rms_mae_db=0.0
      (which tricks _isRmsPassImproved into treating a broken/silent render as 0 dB perfection).
    """
    sr = 22050
    # 1 bar (2.0 s >= 0.5 s) -> passes audio length guard, but only 1 bar measurable (< 2)
    live1Bar = _makeTone(0.20, int(2.0 * sr), sr)
    syn1Bar = _makeTone(0.05, int(2.0 * sr), sr)
    m = evaluateDryWavEnvelopeMetrics(
        liveAudio=live1Bar,
        synAudio=syn1Bar,
        beatTemposBpm=[120.0] * 4,
        beatsPerBar=4,
        sampleRate=sr,
    )
    assert m["bars_measured"] < 2.0
    assert m["bar_rms_mae_db"] >= 99.0, f"False 0.0 perfection returned on <2 bars: {m}"
    assert m["bar_rms_rmse_db"] >= 99.0
    assert m["bar_rms_corr"] == 0.0 and m["bar_db_corr"] == 0.0

    # 4 bars where both live & syn are completely silent (-140 dB) -> 0 bars measured
    zeros = np.zeros(int(8.0 * sr), dtype=np.float32)
    mSilent = evaluateDryWavEnvelopeMetrics(
        liveAudio=zeros, synAudio=zeros, beatTemposBpm=[120.0] * 16, beatsPerBar=4, sampleRate=sr,
    )
    assert mSilent["bars_measured"] == 0.0
    assert mSilent["bar_rms_mae_db"] >= 99.0
    assert mSilent["bar_rms_rmse_db"] >= 99.0


def test_fx119_3_quantize_ladder_preserves_pass1_zero_err_headroom_k0_and_dynamic_mf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Audit #41 [F-04, M-02]:
      (a) Accurate Pass-1 beats (effErr == 0, cShift == 0) MUST keep p1Idx instead of being
          overwritten by prevIdx during the 8-beat dwell window.
      (b) headroomShiftDb (cShift = -2.5 dB) on neutral beats (effErr == 0) shifts levels down
          consistently instead of being blocked by stale 3.4 dB hysteresis or prevIdx.
      (c) Changing beat k == 0 updates lastChgBeat = 0 so beat 1 respects dwell lock.
      (d) Default/fallback 'mf' index is looked up dynamically from _MUSESOUNDS_DYN_ORDER (not hardcoded 4).
    """
    table = MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"]
    levelDbs = np.array([table[lv] for lv in _MUSESOUNDS_DYN_ORDER], dtype=np.float64)

    # (a) Beat 2 jumps mf -> ff (+6 dB err via breakBeats={2}, setting lastChgBeat=2),
    #     then Beats 3..7 have accurate Pass-1 'mp' (effErr == 0.0) -> MUST NOT be overwritten by prevIdx 'ff'!
    p1Dyns = ["mf", "mf", "mf"] + ["mp"] * 5
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0,
        beatTemposBpm=[120.0] * 8, beatPlaybackDynamics=p1Dyns,
    )
    targets = np.array([table[lv] for lv in p1Dyns], dtype=np.float64)
    targets[2] = table["ff"]
    effErr = np.array([0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    active = np.ones(8, dtype=bool)
    nEff = np.full(8, 4.0, dtype=np.float64)
    newDyns, changed = _quantizeCalibratedLadder(
        g, targets, effErr, active, {2}, levelDbs, cShift=0.0, hysteresisDb=1.8,
        beatsPerBar=4, printedBarDyns=["mf", "mf"], nEff=nEff,
    )
    assert newDyns[2] == "ff"
    assert newDyns[3:] == ["mp"] * 5, f"Accurate Pass-1 'mp' contour overwritten by prevIdx: {newDyns}"
    assert changed == 1

    # (b) Headroom shift cShift = -2.5 dB on neutral beats ('mf' on bar 1, 'ff' on bar 2):
    #     Bar 2 'ff' (-31.99 - 2.5 = -34.49 -> nearest 'f') MUST shift down cleanly even when prevIdx != 'ff'!
    gHead = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0,
        beatTemposBpm=[120.0] * 8, beatPlaybackDynamics=["mf"] * 4 + ["ff"] * 4,
    )
    cShift = -2.5
    headTargets = np.array([table[lv] + cShift for lv in gHead.beatPlaybackDynamics], dtype=np.float64)
    headDyns, headChg = _quantizeCalibratedLadder(
        gHead, headTargets, np.zeros(8, dtype=np.float64), active, set(), levelDbs,
        cShift=cShift, hysteresisDb=1.8, beatsPerBar=4, printedBarDyns=["mf", "f"], nEff=nEff,
    )
    assert headDyns[:4] == ["mf"] * 4 and headDyns[4:] == ["f"] * 4 and headChg == 4, (
        f"headroomShiftDb failed on neutral beats: {headDyns}"
    )

    # (c) k == 0 change updates lastChgBeat = 0 -> beat 1 small non-break error (hysteresisDb=1.0) obeys 8-beat dwell
    gK0 = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0,
        beatTemposBpm=[120.0] * 8, beatPlaybackDynamics=["mf"] * 8,
    )
    k0Targets = np.array([table["ff"], table["f"], table["f"], table["f"], table["f"], table["f"], table["f"], table["f"]])
    k0Err = np.array([6.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    k0Dyns, _ = _quantizeCalibratedLadder(
        gK0, k0Targets, k0Err, active, set(), levelDbs,
        cShift=0.0, hysteresisDb=1.0, beatsPerBar=4, printedBarDyns=["f", "f"], nEff=nEff,
    )
    assert k0Dyns[0] == "ff"
    assert k0Dyns[1] == "ff", f"Beat 1 oscillated right after k==0 change (lastChgBeat not set at k==0): {k0Dyns}"

    # (d) Dynamic 'mf' lookup when _MUSESOUNDS_DYN_ORDER has 'mf' at index 3 (6-level ladder)
    shortLevels = ("pp", "p", "mp", "mf", "f", "ff")
    shortDbs = np.array([table[lv] for lv in shortLevels], dtype=np.float64)
    monkeypatch.setattr(rmsMod, "_MUSESOUNDS_DYN_ORDER", shortLevels)
    gUnknown = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0,
        beatTemposBpm=[120.0] * 4, beatPlaybackDynamics=["unknown_lv"] * 4,
    )
    dynOut, _ = _quantizeCalibratedLadder(
        gUnknown, np.full(4, table["mf"]), np.zeros(4), np.zeros(4, dtype=bool),
        set(), shortDbs, cShift=0.0, hysteresisDb=1.8, beatsPerBar=4,
        printedBarDyns=["mf"], nEff=np.full(4, 2.0),
    )
    assert dynOut == ["mf"] * 4, f"Hardcoded index 4 picked '{dynOut[0]}' instead of dynamic 'mf' (index 3)!"


def test_fx120_1_silence_gate_no_cross_silence_smooth_time_sig_and_no_double_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Audit #41 [F-05, F-07, H-01, H-03]:
      (a) Consistent '&' silence gate in evaluateDryWavEnvelopeMetrics: a bar with -50 dB live noise
          and silent (-140 dB) syn MUST be excluded (no 85 dB MAE explosion).
      (b) Smoothing errDb MUST NOT smear 0.0 from silent/inactive beats into adjacent active beats.
      (c) timeSigDen == 0 & beatsPerBar <= 0 fail-loud with ValueError.
      (d) calibrateBeatDynamicsClosedLoopRms accepts preMetrics to avoid redundant 2x evaluation
          and checks minLen before calling evaluateDryWavEnvelopeMetrics.
    """
    sr = 22050
    preset = loadPreset("solo_piano")
    barN = int(2.0 * sr)

    # (a) 3 bars: Bars 1 & 2 match identically (0 dB error), Bar 3 has -50 dB hall noise in live vs 0.0 in syn
    live3 = np.concatenate([_makeTone(0.20, barN, sr), _makeTone(0.10, barN, sr), _makeTone(0.0045, barN, sr)])
    syn3 = np.concatenate([_makeTone(0.20, barN, sr), _makeTone(0.10, barN, sr), np.zeros(barN, dtype=np.float32)])
    m3 = evaluateDryWavEnvelopeMetrics(
        liveAudio=live3, synAudio=syn3, beatTemposBpm=[120.0] * 12, beatsPerBar=4, sampleRate=sr,
    )
    assert m3["bars_measured"] == 2.0, f"Asymmetric 'or' silence gate admitted silent syn bar: {m3}"
    assert m3["bar_rms_mae_db"] < 0.5, f"Silent bar injected huge MAE spike: {m3}"

    # (b) Active bar next to silent gap must NOT have its error diluted by smoothing across silent beats
    # 4 bars (16 beats): Bar 1 = active (+5 dB err), Bar 2 = silent, Bar 3 = active (-5 dB err), Bar 4 = active (-5 dB err)
    liveGap = np.concatenate([
        _makeTone(0.25, barN, sr), np.zeros(barN, dtype=np.float32),
        _makeTone(0.25, barN, sr), _makeTone(0.25, barN, sr),
    ])
    synGap = np.concatenate([
        _makeTone(0.11, barN, sr), np.zeros(barN, dtype=np.float32),
        _makeTone(0.30, barN, sr), _makeTone(0.30, barN, sr),
    ])
    capturedSmooth: list[np.ndarray] = []
    origSmooth = rmsMod._smoothSegmentArray

    def _spySmooth(arr: np.ndarray, cuts: list[int], sigma: float) -> np.ndarray:
        out = origSmooth(arr, cuts, sigma)
        capturedSmooth.append(out.copy())
        return out

    monkeypatch.setattr(rmsMod, "_smoothSegmentArray", _spySmooth)
    gGap = CandidateNoteGraph(
        presetName="solo_piano", durationSec=8.0, tempoBpm=120.0,
        beatTimesSec=[k * 0.5 for k in range(16)],
        beatTemposBpm=[120.0] * 16,
        beatPlaybackDynamics=["mf"] * 16,
    )
    calibrateBeatDynamicsClosedLoopRms(gGap, liveGap, synGap, preset, sampleRate=sr, sigmaSmooth=1.5)
    assert capturedSmooth
    sm = capturedSmooth[0]
    # All 4 active beats of Bar 1 (0..3) had identical error; beat 3 adjacent to silent Bar 2 MUST NOT drop toward 0!
    assert abs(float(sm[3]) - float(sm[0])) < 0.25, (
        f"Smoothing bled 0.0 from silent Bar 2 into active beat 3: bar1={sm[:4]}"
    )
    assert np.allclose(sm[4:8], 0.0)

    # (c) timeSigDen == 0 & beatsPerBar <= 0 fail loud
    gZeroDen = gGap.model_construct(
        presetName="solo_piano", durationSec=8.0, tempoBpm=120.0,
        timeSigNum=4, timeSigDen=0,
        beatTimesSec=[k * 0.5 for k in range(16)],
        beatTemposBpm=[120.0] * 16,
        beatPlaybackDynamics=["mf"] * 16,
    )
    with pytest.raises(ValueError):
        calibrateBeatDynamicsClosedLoopRms(gZeroDen, liveGap, synGap, preset, sampleRate=sr)
    with pytest.raises(ValueError):
        evaluateDryWavEnvelopeMetrics(live3, syn3, [120.0] * 12, beatsPerBar=0, sampleRate=sr)

    # (d) preMetrics skips redundant evaluateDryWavEnvelopeMetrics call; short audio skips it too
    evalCalls = 0
    origEval = rmsMod.evaluateDryWavEnvelopeMetrics

    def _countEval(*args, **kwargs):
        nonlocal evalCalls
        evalCalls += 1
        return origEval(*args, **kwargs)

    monkeypatch.setattr(rmsMod, "evaluateDryWavEnvelopeMetrics", _countEval)
    preM = origEval(liveGap, synGap, gGap.beatTemposBpm, beatsPerBar=4, sampleRate=sr, liveBeatTimesSec=gGap.beatTimesSec)
    calibrateBeatDynamicsClosedLoopRms(gGap, liveGap, synGap, preset, sampleRate=sr, preMetrics=preM)
    assert evalCalls == 0, f"Redundant evaluateDryWavEnvelopeMetrics called {evalCalls} times despite preMetrics!"

    shortY = _makeTone(0.2, 100, sr)
    calibrateBeatDynamicsClosedLoopRms(gGap, shortY, shortY, preset, sampleRate=sr)
    assert evalCalls == 0, "evaluateDryWavEnvelopeMetrics ran before minLen guard on short audio!"


def test_fx120_2_vectorized_20ms_corrs_stereo_nan_sr_guards_and_clean_imports() -> None:
    """
    Audit #41 [H-02, M-01, M-04, M-05, R-01]:
      (a) _compute20msFrameCorrs is pure vectorized NumPy (no ast.For loop), numerically exact (<1e-12),
          and fast on 60s @ 44.1kHz.
      (b) _rmsDb/_segDb/_safeCorr/evaluateDryWavEnvelopeMetrics handle stereo (2,N)/(N,2), reject NaN/Inf
          & sampleRate<=0 fail-loud, and _segDb does not clamp out-of-bounds beats to 1 tail sample.
      (c) Dead import gaussian_filter1d is removed & alignAudioToLeadIn is imported at top-level.
    """
    import ast
    import inspect
    import pathlib
    import time

    # (a) Verify ZERO ast.For loops inside _compute20msFrameCorrs + exact numerical equivalence + speed
    fnSrc = inspect.getsource(rmsMod._compute20msFrameCorrs)
    fnTree = ast.parse(fnSrc)
    assert not any(isinstance(n, ast.For) for n in ast.walk(fnTree)), (
        "_compute20msFrameCorrs still contains a Python for-loop!"
    )

    sr = 44100
    t = np.arange(sr * 10, dtype=np.float64) / float(sr)
    a = (0.1 + 0.15 * np.sin(2.0 * np.pi * 0.4 * t)) * np.sin(2.0 * np.pi * 440.0 * t)
    b = (0.12 + 0.12 * np.sin(2.0 * np.pi * 0.4 * t + 0.2)) * np.sin(2.0 * np.pi * 440.0 * t)
    hop = int(round(0.020 * sr))
    win = hop * 2
    nFr = (len(a) - win) // hop + 1
    refRa = np.array([np.sqrt(np.mean(a[i * hop : i * hop + win] ** 2)) for i in range(nFr)])
    refRb = np.array([np.sqrt(np.mean(b[i * hop : i * hop + win] ** 2)) for i in range(nFr)])
    refEnv = float(np.corrcoef(refRa, refRb)[0, 1])
    refDb = float(np.corrcoef(20.0 * np.log10(np.maximum(refRa, 1e-6)), 20.0 * np.log10(np.maximum(refRb, 1e-6)))[0, 1])

    gotEnv, gotDb = rmsMod._compute20msFrameCorrs(a, b, sr)
    assert gotEnv == pytest.approx(refEnv, abs=1e-12)
    assert gotDb == pytest.approx(refDb, abs=1e-12)

    longA = np.tile(a, 6)  # 60s @ 44.1kHz (~3000 frames)
    longB = np.tile(b, 6)
    t0 = time.perf_counter()
    rmsMod._compute20msFrameCorrs(longA, longB, sr)
    assert (time.perf_counter() - t0) < 0.25

    # (b) Stereo (2,N) & (N,2), NaN/Inf fail-loud, 1-sample tail clamp guard, sampleRate <= 0 guard
    mono = _makeTone(0.20, 22050 * 4, 22050)
    stereoChFirst = np.stack([mono, mono], axis=0)  # (2, N)
    stereoChLast = np.stack([mono, mono], axis=1)   # (N, 2)
    mMono = evaluateDryWavEnvelopeMetrics(mono, mono, [120.0] * 8, beatsPerBar=4, sampleRate=22050)
    mChF = evaluateDryWavEnvelopeMetrics(stereoChFirst, stereoChFirst, [120.0] * 8, beatsPerBar=4, sampleRate=22050)
    mChL = evaluateDryWavEnvelopeMetrics(stereoChLast, stereoChLast, [120.0] * 8, beatsPerBar=4, sampleRate=22050)
    assert mChF["bars_measured"] == mMono["bars_measured"] == 2.0
    assert mChL["bars_measured"] == mMono["bars_measured"] == 2.0

    # Out-of-bounds _segDb MUST return -140.0 (not measure last 1 sample!)
    assert rmsMod._segDb(mono, 10.0, 10.5, 22050) == -140.0
    assert rmsMod._segDb(np.zeros(0, dtype=np.float64), 0.0, 0.5, 22050) == -140.0

    with pytest.raises(ValueError):
        rmsMod._rmsDb(np.array([0.1, float("nan")]))
    with pytest.raises(ValueError):
        rmsMod._safeCorr(np.array([1.0, float("nan"), 3.0]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        rmsMod._segDb(mono, 0.0, 0.5, 0)
    with pytest.raises(ValueError):
        rmsMod._compute20msFrameCorrs(a, b, -44100)

    # (c) Dead import gaussian_filter1d removed & alignAudioToLeadIn imported at top-level
    modSrc = pathlib.Path("engine/conductor/RMSGainCalibrator.py").read_text(encoding="utf-8")
    assert "gaussian_filter1d" not in modSrc, "Dead import gaussian_filter1d still present!"
    modTree = ast.parse(modSrc)
    topImports = [
        alias.name
        for node in modTree.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    ]
    assert "alignAudioToLeadIn" in topImports, "alignAudioToLeadIn must be imported at top-level!"


def test_rf2b3_37_evaluate_dry_wav_rejects_near_silent_syn_dither_noise() -> None:
    """[RF2B3-37] -100 dBFS dither noise synAudio must return unmeasurable sentinel, not +83 dB amplified match."""
    sr = 22050
    n = sr * 4
    live = _makeTone(0.20, n, sr)
    synDither = np.random.default_rng(7).normal(0.0, 1e-5, size=n).astype(np.float32)
    m = evaluateDryWavEnvelopeMetrics(live, synDither, [120.0] * 8, beatsPerBar=4, sampleRate=sr)
    assert m["bar_rms_mae_db"] == pytest.approx(99.0)
    assert m["bar_rms_rmse_db"] == pytest.approx(99.0)
    assert m["bars_measured"] == pytest.approx(0.0)


def test_rf2b3_38_compound_68_calibrator_bars_and_beat_tempo_validation() -> None:
    """[RF2B3-38] 4-bar 6/8 eighth-note yields barsMeasured==4; NaN/non-positive beatTemposBpm fail loud."""
    sr = 22050
    preset = loadPreset("solo_piano")
    n = int(6.0 * sr)
    live = _makeTone(0.22, n, sr)
    syn = _makeTone(0.18, n, sr)
    bts = [0.25 * i for i in range(24)]
    g68 = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=6.0,
        tempoBpm=120.0,
        timeSigNum=6,
        timeSigDen=8,
        beatTimesSec=bts,
        beatTemposBpm=[240.0] * 24,
        beatPlaybackDynamics=["mf"] * 24,
    )
    _, rep = calibrateBeatDynamicsClosedLoopRms(g68, live, syn, preset, sampleRate=sr)
    assert rep.barsMeasured == 4

    with pytest.raises(ValueError, match="beatTemposBpm"):
        evaluateDryWavEnvelopeMetrics(live, syn, [120.0, float("nan"), 120.0, 120.0], beatsPerBar=4, sampleRate=sr)
    with pytest.raises(ValueError, match="beatTemposBpm"):
        evaluateDryWavEnvelopeMetrics(live, syn, [120.0, 0.0, 120.0, 120.0], beatsPerBar=4, sampleRate=sr)

    gBadTempo = g68.model_construct(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5], beatTemposBpm=[120.0, -5.0, 120.0, 120.0],
        beatPlaybackDynamics=["mf"] * 4, leadInSec=0.0,
    )
    with pytest.raises(ValueError, match="beatTemposBpm"):
        rmsMod._buildAlignedBeatSpans(gBadTempo, 4)

