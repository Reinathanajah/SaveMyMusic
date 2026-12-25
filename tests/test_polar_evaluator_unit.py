"""FX177 Red-to-Green unit tests for engine/evaluation/PolarEvaluator.py (Audit #116 F-01..F-06)."""
from __future__ import annotations

import math

import librosa
import numpy as np
import pytest

from engine.Config import CQTConfig
from engine.evaluation.PolarEvaluator import (
    _warpNotesByDtwPath,
    computeDtw88KeyMetrics,
    computeMirEvalMetrics,
    computePolarAcousticResidual,
    evaluatePolarTranscription,
)
from engine.Schema import NoteEvent, ResidualBar
from engine.spectral.HotSpectralDB import buildHotSpectralDb


def test_fx177_1_dtw_global_constraints_unique_frames_and_monotonic_warp(monkeypatch: pytest.MonkeyPatch) -> None:
    """FX177.1: Enable global_constraints=True, eliminate wp frame duplication illusion, fix _warpNotesByDtwPath."""
    # 1. Verify librosa.sequence.dtw is called with global_constraints=True and band_rad
    seenKwargs: list[dict] = []
    realDtw = librosa.sequence.dtw

    def spyDtw(*args, **kwargs):
        seenKwargs.append(dict(kwargs))
        return realDtw(*args, **kwargs)

    monkeypatch.setattr(librosa.sequence, "dtw", spyDtw)

    gt = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.0),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.0, offsetSec=2.0),
    ]
    computeDtw88KeyMetrics(gt, gt, frameSec=0.05, bandRad=0.25)
    assert seenKwargs and seenKwargs[0].get("global_constraints") is True and seenKwargs[0].get("band_rad") == 0.25, (
        f"computeDtw88KeyMetrics did not pass global_constraints=True, band_rad=0.25: {seenKwargs}"
    )

    # 2. Frame duplication illusion [F-01]: 0.10s pred (2 frames) vs 10.0s GT (200 frames) MUST NOT get F1=1.0!
    predTiny = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.05),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.05, offsetSec=0.10),
    ]
    gtLong = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=5.0),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=5.0, offsetSec=10.0),
    ]
    _, recTiny, f1Tiny, _ = computeDtw88KeyMetrics(predTiny, gtLong, frameSec=0.05, bandRad=0.25)
    assert recTiny < 0.05 and f1Tiny < 0.05, (
        f"DTW wp frame duplication inflated 99% missing duration to rec={recTiny}, F1={f1Tiny}!"
    )

    # 3. _warpNotesByDtwPath [F-02]: duplicate pTimes MUST NOT teleport onsetSec=0.0 to +0.20s, nor truncate last 50ms
    wpVert = np.array([[0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [1, 5]], dtype=np.int64)
    n0 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.05)
    nTail = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.05, offsetSec=0.10)
    warped = _warpNotesByDtwPath([n0, nTail], wpVert, frameSec=0.05)
    assert abs(warped[0].onsetSec - 0.0) < 1e-6, (
        f"_warpNotesByDtwPath teleported onset 0.00s -> {warped[0].onsetSec:.4f}s!"
    )
    assert warped[1].offsetSec > 0.26, (
        f"_warpNotesByDtwPath truncated final 50ms tail: offsetSec={warped[1].offsetSec:.4f}s"
    )


def test_fx177_2_tonal_recall_per_note_snr_and_bowed_strings_norm() -> None:
    """FX177.2: Close 1-note gaming via hotDb tonal recall, per-note SNR clip (anti-Jensen), bowed_strings norm=1.0."""
    # 1. 1-note gaming on 5-note audio (only 1 of 5 notes predicted -> 80% tonal energy missing!)
    sr = 44100
    dur = 3.0
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    audio = np.zeros_like(t, dtype=np.float32)
    pitches = [60, 62, 64, 67, 69]
    for k, p in enumerate(pitches):
        s0, s1 = int((0.1 + k * 0.55) * sr), int((0.55 + k * 0.55) * sr)
        freq = float(librosa.midi_to_hz(p))
        audio[s0:s1] = (0.3 * np.sin(2.0 * np.pi * freq * t[s0:s1])).astype(np.float32)
    hotDb = buildHotSpectralDb(audio, CQTConfig())

    oneNote = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.10, offsetSec=0.55, velocity=80)]
    acOne = computePolarAcousticResidual(oneNote, hotDb, archetype="hammered_plucked_poly")
    assert acOne["polarRes"] >= 0.25, (
        f"1-note gaming (80% audio missing) yielded near-zero polarRes={acOne['polarRes']}"
    )

    # 2. Per-note SNR clip (anti-Jensen cancellation) & bowed_strings weight normalization (max 1.0, NOT 0.80!)
    class _StubHotDb:
        def __init__(self, snrMap: dict[int, float], coh: float = 1.0) -> None:
            self.snrMap, self.coh = snrMap, coh

        def pitchTonalMetrics(self, pitch: int, on: float, off: float, archetype: str = "hammered_plucked_poly"):
            return self.coh, self.snrMap[pitch], 1.0

        def pitchAttackJumpDb(self, pitch: int, on: float) -> float:
            return 0.0

    # 50% 40dB real + 50% 0dB hallucination: true per-note snrDef = 0.50 (NOT 0.00 from meanSnr=20dB!)
    jensenNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.0),
        NoteEvent(instrumentId="piano_rh", midiPitch=61, onsetSec=1.0, offsetSec=2.0),
    ]
    acJensen = computePolarAcousticResidual(jensenNotes, _StubHotDb({60: 40.0, 61: 0.0}, coh=1.0))  # type: ignore[arg-type]
    # lowFrac = 0.5 -> 0.45*0.5 = 0.225; true snrDef = 0.5 -> 0.35*0.5 = 0.175 -> polarRes = 0.40 (vs broken 0.225!)
    assert acJensen["polarRes"] >= 0.38, (
        f"Jensen cancellation erased 0dB hallucination SNR penalty: polarRes={acJensen['polarRes']}"
    )

    # bowed_strings worst-case hallucination (-40dB) MUST reach 1.0000 (NOT capped at 0.8000!)
    acBowedWorst = computePolarAcousticResidual(
        [NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.0, offsetSec=1.0)],
        _StubHotDb({60: -40.0}, coh=0.0),  # type: ignore[arg-type]
        archetype="bowed_strings",
    )
    assert abs(acBowedWorst["polarRes"] - 1.0) < 1e-4, (
        f"bowed_strings weight sum not normalized to 1.0: worst-case polarRes={acBowedWorst['polarRes']}"
    )

    # NaN SNR from hotDb MUST count as SNR gate violation (lowSnrFrac == 1.0, finite polarRes)
    acNan = computePolarAcousticResidual(
        [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.0)],
        _StubHotDb({60: float("nan")}, coh=0.5),  # type: ignore[arg-type]
    )
    assert acNan["lowSnrFrac"] == 1.0 and math.isfinite(acNan["polarRes"])


def test_fx177_3_mir_eval_degenerate_guard_honest_mae_and_no_gt_flag() -> None:
    """FX177.3: Guard degenerate intervals in mir_eval, honest None MAE on 0 matches, and hasGroundTruth flag."""
    # 1. Degenerate zero-duration note MUST NOT crash mir_eval with ValueError
    gt = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.0, offsetSec=2.0)]
    badNote = NoteEvent.model_construct(
        instrumentId="piano_rh", midiPitch=60, onsetSec=1.0, offsetSec=1.0,
        velocity=80, confidence=0.9, voice=1, dynamic="mf", articulation="none",
        source="neural_piano", isAdvisoryRedNote=False,
    )
    mirDeg = computeMirEvalMetrics([badNote], gt)
    assert mirDeg["onsetF1"] == 0.0 and mirDeg["onsetMaeMs"] is None, (
        f"Degenerate note failed guard or returned fake 0.0 MAE: {mirDeg}"
    )

    # 2. 0% match MUST return onsetMaeMs = None (NEVER fake perfect 0.0 ms!)
    wrongPred = [NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=1.0)]
    mirZero = computeMirEvalMetrics(wrongPred, gt)
    assert mirZero["onsetF1"] == 0.0 and mirZero["onsetMaeMs"] is None, (
        f"0% match returned fake 0.0 ms MAE: {mirZero}"
    )

    # 3. gtNotes=None MUST explicitly set hasGroundTruth=False & matchedOnsetMaeMs=None (distinct from 0% F1!)
    repNoGt = evaluatePolarTranscription(wrongPred, gtNotes=None)
    assert repNoGt.hasGroundTruth is False, "PolarEvaluationReport missing hasGroundTruth=False when gtNotes=None!"
    assert repNoGt.matchedOnsetMaeMs is None, f"gtNotes=None reported fake MAE={repNoGt.matchedOnsetMaeMs}"
    assert repNoGt.dtw88KeyF1 is None and repNoGt.mirEvalOnsetF1 is None, (
        f"gtNotes=None indistinguishable from 0% F1: dtw={repNoGt.dtw88KeyF1}, mir={repNoGt.mirEvalOnsetF1}"
    )

    repWithGt = evaluatePolarTranscription(wrongPred, gtNotes=gt)
    assert repWithGt.hasGroundTruth is True and repWithGt.mirEvalOnsetF1 == 0.0 and repWithGt.matchedOnsetMaeMs is None

    # 4. NaN residualBar must NOT poison meanBarOuterResidual
    barsWithNan = [
        ResidualBar.model_construct(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.25, confidence=0.75, flagged=False),
        ResidualBar.model_construct(measureNumber=2, startSec=2.0, endSec=4.0, cqtResidual=float("nan"), confidence=0.0, flagged=True),
    ]
    repBars = evaluatePolarTranscription(wrongPred, gtNotes=None, residualBars=barsWithNan)
    assert repBars.meanBarOuterResidual == 0.25


def test_rf2b4_58_dtw_active_duration_25pct_slower_tempo_perfect_offset_f1() -> None:
    """[RF2B4-58] Active-duration DTW rolls (no asymmetric zero tail padding) preserve mirEvalOffsetF1 == 1.0 at 25% slower tempo."""
    gt = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=2.0),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=2.0, offsetSec=4.0),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=4.0, offsetSec=6.0),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=6.0, offsetSec=8.0),
    ]
    predSlow = [n.model_copy(update={"onsetSec": n.onsetSec * 1.25, "offsetSec": n.offsetSec * 1.25}) for n in gt]
    rep = evaluatePolarTranscription(predSlow, gtNotes=gt, dtwAlignForMirEval=True, frameSec=0.05, bandRad=0.25)
    assert rep.mirEvalOnsetF1 == pytest.approx(1.0, abs=1e-4), f"Slow tempo onsetF1 degraded: {rep.mirEvalOnsetF1}"
    assert rep.mirEvalOffsetF1 == pytest.approx(1.0, abs=1e-4), f"Asymmetric zero-padding broke slow tempo offsetF1: {rep.mirEvalOffsetF1}"


def test_ghp39_dtw_parameter_error_falls_back_unconstrained(monkeypatch: pytest.MonkeyPatch) -> None:
    """[GHP-39] computeDtw88KeyMetrics falls back to unconstrained DTW on librosa.ParameterError instead of returning 0.0."""
    realDtw = librosa.sequence.dtw
    calls = {"n": 0}

    def _failConstrained(*args, **kwargs):
        calls["n"] += 1
        if kwargs.get("global_constraints"):
            raise librosa.ParameterError("band too small for extreme rubato")
        return realDtw(*args, **kwargs)

    monkeypatch.setattr(librosa.sequence, "dtw", _failConstrained)
    gt = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.0),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.0, offsetSec=2.0),
    ]
    prec, rec, f1, wp = computeDtw88KeyMetrics(gt, gt, frameSec=0.05, bandRad=0.25)
    assert calls["n"] == 2 and wp is not None and f1 == pytest.approx(1.0, abs=1e-4)
    assert prec == pytest.approx(1.0, abs=1e-4) and rec == pytest.approx(1.0, abs=1e-4)


