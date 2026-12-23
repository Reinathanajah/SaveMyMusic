from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig
from engine.Schema import (
    CandidateNoteGraph,
    ExpressionEvent,
    FormMarkerEvent,
    HairpinEvent,
    InstrumentSpec,
    InstrumentationPreset,
    NoteEvent,
    PedalEvent,
    QuantizedSlot,
    RopeSlice,
    TempoChangeEvent,
    TempoCurveEvent,
)
from engine.synthesis import ResidualEvaluator as reMod
from engine.synthesis.ResidualEvaluator import (
    _buildSliceGraph,
    _resolveSliceBarSpans,
    _sliceLocalNotes,
    computeGainInvariantCqtResidual,
    evaluateDirtySlicesMusescore,
)


def _mkPreset() -> InstrumentationPreset:
    return InstrumentationPreset(
        name="solo_piano",
        instruments=[
            InstrumentSpec(
                id="piano_rh", name="Piano RH", abbreviation="Pno.", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=108,
            )
        ],
    )


def test_silence_floor_nan_fail_loud_and_zero_frame_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX107.2 / Audit F-04, T-03, T-07] Silent rest bar -> 0.0 (not 1.0!), NaN & T==0 fail-loud."""
    cfg = CQTConfig()
    sr = cfg.sampleRate
    rng = np.random.default_rng(0)

    # (a) -80 dBFS noise floor rest bar vs digital silence -> 0.0 (NOT 1.0000!)
    obsQuiet = rng.normal(0.0, 1e-4, size=int(1.5 * sr)).astype(np.float64)
    synZero = np.zeros_like(obsQuiet)
    rRest = computeGainInvariantCqtResidual(obsQuiet, synZero, cfg)
    assert rRest == pytest.approx(0.0, abs=1e-4)

    # (b) Energetic real signal vs silence still flags 1.0
    t = np.arange(int(1.0 * sr), dtype=np.float64) / sr
    tone = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
    assert computeGainInvariantCqtResidual(tone, np.zeros_like(tone), cfg) == pytest.approx(1.0)

    # (c) NaN / Inf in obsAudio, synAudio, or empiricalWeights MUST raise ValueError (no flagged=False bypass!)
    toneNan = tone.copy()
    toneNan[50] = float("nan")
    with pytest.raises(ValueError):
        computeGainInvariantCqtResidual(toneNan, tone, cfg)
    with pytest.raises(ValueError):
        computeGainInvariantCqtResidual(tone, toneNan, cfg)
    badW = np.ones(cfg.nBins, dtype=np.float64)
    badW[0] = float("inf")
    with pytest.raises(ValueError):
        computeGainInvariantCqtResidual(tone, tone, cfg, codecProfile="youtube_opus128", empiricalWeights=badW)

    # (d) T == 0 from CQT must fail-loud (NEVER return 0.0 perfect match!)
    monkeypatch.setattr(reMod, "computePhaseInvariantCqt", lambda *a, **kw: np.zeros((cfg.nBins, 0), dtype=np.float64))
    with pytest.raises(ValueError):
        computeGainInvariantCqtResidual(tone, tone, cfg)


def test_short_duration_fallback_gain_invariant_rejects_noise_and_ntarget_zero() -> None:
    """[FX107.2 / Audit F-05] <0.40s fallback is gain-invariant, rejects white noise, and handles nTarget==0 cleanly."""
    cfg = CQTConfig()
    sr = cfg.sampleRate
    rng = np.random.default_rng(7)
    nShort = int(0.30 * sr)
    t = np.arange(nShort, dtype=np.float64) / sr
    obsShort = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)

    # (a) Gain-invariance: 0.2x scaled identical tone must yield near-zero residual (NOT 0.80!)
    rScaled = computeGainInvariantCqtResidual(obsShort, 0.2 * obsShort, cfg)
    assert rScaled < 0.05

    # (b) Same-RMS white noise must be rejected (NOT 0.0000!)
    noiseSameRms = rng.normal(0.0, float(np.sqrt(np.mean(obsShort**2))), size=nShort)
    rNoise = computeGainInvariantCqtResidual(obsShort, noiseSameRms, cfg)
    assert rNoise > 0.40

    # (c) nTarget == 0 with silent synAudio -> 0.0 with ZERO RuntimeWarning (not 1.0 + NaN!)
    with warnings.catch_warnings(record=True) as wRec:
        warnings.simplefilter("always")
        rEmptySilent = computeGainInvariantCqtResidual(np.zeros(0), np.zeros(1000), cfg)
    assert rEmptySilent == pytest.approx(0.0)
    assert len(wRec) == 0
    assert computeGainInvariantCqtResidual(np.zeros(0), np.full(1000, 0.3), cfg) == pytest.approx(1.0)


def test_slice_graph_preserves_expressive_context_and_no_phantom_notes() -> None:
    """[FX107.1 / Audit F-02, F-03] _buildSliceGraph keeps hairpins/pedals/tempoCurves/local tempo; no phantom notes."""
    preset = _mkPreset()
    baseGraph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=20.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        hairpins=[
            HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=8.5, endSec=11.0, startDynamic="p", endDynamic="f"),
            HairpinEvent(instrumentId="piano_rh", wedgeType="diminuendo", startSec=1.0, endSec=3.0, startDynamic="f", endDynamic="p"),
        ],
        pedals=[
            PedalEvent(pedalType="sustain", startSec=7.5, endSec=9.5),
            PedalEvent(pedalType="sustain", startSec=15.0, endSec=17.0),
        ],
        tempoCurves=[
            TempoCurveEvent(label="rit.", startSec=9.0, endSec=11.5, startBpm=72.0, endBpm=58.0),
        ],
        tempoChanges=[
            TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=120.0),
            TempoChangeEvent(measureNumber=5, timeSec=8.0, tempoBpm=64.0, label="Adagio"),
        ],
        beatTimesSec=[8.0, 8.9, 9.8, 10.8, 11.8],
        notes=[],
    )

    # Slice [8.0, 12.0] containing 1 out-of-slice note [7.5, 7.9], 1 tiny 5ms tail [7.0, 8.005], and 1 valid note [8.5, 9.5]
    nPhantom = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=7.5, offsetSec=7.9)
    nTinyTail = NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=7.0, offsetSec=8.005)
    nAfter = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=12.5, offsetSec=13.0)
    nValid = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=8.5, offsetSec=9.5)
    sl = RopeSlice(sliceIndex=1, startMeasure=5, endMeasure=6, startSec=8.0, endSec=12.0, notes=[nPhantom, nTinyTail, nAfter, nValid])

    localNotes = _sliceLocalNotes(sl)
    assert len(localNotes) == 1
    assert localNotes[0].midiPitch == 67
    assert localNotes[0].onsetSec == pytest.approx(0.5)
    assert localNotes[0].offsetSec == pytest.approx(1.5)

    sg = _buildSliceGraph(sl, baseGraph, preset, localNotes)
    assert sg.tempoBpm == pytest.approx(64.0)
    assert len(sg.hairpins) == 1 and sg.hairpins[0].startSec == pytest.approx(0.5)
    assert len(sg.pedals) == 1 and sg.pedals[0].startSec == pytest.approx(0.0) and sg.pedals[0].endSec == pytest.approx(1.5)
    assert len(sg.tempoCurves) == 1 and sg.tempoCurves[0].startSec == pytest.approx(1.0)
    assert len(sg.beatTimesSec) == 5 and sg.beatTimesSec[0] == pytest.approx(0.0)


def test_empty_slice_emits_residual_bars_and_persists_missed_passage(tmp_path: Path) -> None:
    """[FX107.1 / Audit F-06] Empty slice over energetic audio must emit ResidualBars & persist to SQLite."""
    cfg = CQTConfig()
    sr = cfg.sampleRate
    t = np.arange(sr * 4, dtype=np.float64) / sr
    loudAudio = (0.30 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)

    preset = _mkPreset()
    baseGraph = CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, notes=[])
    emptySlice = RopeSlice(sliceIndex=2, startMeasure=5, endMeasure=6, startSec=0.0, endSec=4.0, notes=[])
    store = DeTailStore(tmp_path / "res_empty.sqlite")

    sliceRes, bars = evaluateDirtySlicesMusescore(
        dirtySlices=[emptySlice], fullAudio=loudAudio, sampleRate=sr,
        baseGraph=baseGraph, preset=preset, cqtCfg=cfg, store=store, runId="run_empty_1",
    )
    assert sliceRes[2] == pytest.approx(1.0)
    assert [b.measureNumber for b in bars] == [5, 6]
    assert all(b.flagged for b in bars)
    persisted = store.loadResidualBars("run_empty_1")
    assert [b.measureNumber for b in persisted] == [5, 6]


def test_stereo_sr_mismatch_unique_files_missing_wav_atomic_sqlite_and_rubato(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[FX107.3 / Audit F-07, T-02, T-04, T-05, T-06, S-06] Stereo, SR guard, unique paths, missing WAV rollback, rubato."""
    cfg = CQTConfig()
    sr = cfg.sampleRate
    t = np.arange(sr * 3, dtype=np.float64) / sr
    mono = (0.25 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    preset = _mkPreset()

    # (a) Stereo (2, N) & (N, 2) match mono (no misrouting to short fallback or pad crash!)
    stereo2N = np.vstack([mono, mono])
    stereoN2 = np.column_stack([mono, mono])
    assert computeGainInvariantCqtResidual(stereo2N, 0.2 * stereo2N, cfg) < 0.02
    assert computeGainInvariantCqtResidual(stereoN2, 0.2 * stereoN2[: sr * 2], cfg) < 0.65

    # (b) sampleRate != cqtCfg.sampleRate fails loud with ValueError
    baseGraph = CandidateNoteGraph(
        presetName="solo_piano", durationSec=3.0, tempoBpm=120.0,
        beatTimesSec=[0.0, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50, 3.00],  # Bar 1 = 1.0s, Bar 2 = 2.0s (rubato!)
        notes=[],
    )
    sl1 = RopeSlice(
        sliceIndex=1, startMeasure=1, endMeasure=2, startSec=0.0, endSec=3.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=0.1, offsetSec=2.8)],
    )
    with pytest.raises(ValueError, match="sampleRate"):
        evaluateDirtySlicesMusescore([sl1], mono, 22050, baseGraph, preset, cfg)

    # (c) Corrupted RopeSlice (endMeasure < startMeasure via model_construct) fails loud
    badSlice = RopeSlice.model_construct(
        sliceIndex=0, startMeasure=4, endMeasure=2, startSec=0.0, endSec=2.0, notes=[]
    )
    with pytest.raises(ValueError, match="endMeasure"):
        evaluateDirtySlicesMusescore([badSlice], mono, sr, baseGraph, preset, cfg)

    # (d) Duplicate sliceIndex gets unique temp filenames & missing WAV fails loud without partial SQLite commit!
    seenPaths: list[tuple[Path, Path]] = []

    def _mockBatchMissingSecond(jobs: list[tuple[Path, Path]], **kwargs) -> None:
        seenPaths.extend(jobs)
        # Only create WAV for first job, omit second to simulate partial MS4 failure!
        jobs[0][1].write_bytes(b"RIFFmock")

    monkeypatch.setattr(reMod, "runMusescoreBatch", _mockBatchMissingSecond)
    monkeypatch.setattr(reMod, "applyForwardCodecFile", lambda wavP, **kw: (mono.copy(), sr))
    store = DeTailStore(tmp_path / "atomic.sqlite")
    slDup = RopeSlice(
        sliceIndex=1, startMeasure=3, endMeasure=3, startSec=0.0, endSec=2.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=0.1, offsetSec=1.5)],
    )
    with pytest.raises(RuntimeError, match="WAV"):
        evaluateDirtySlicesMusescore([sl1, slDup], mono, sr, baseGraph, preset, cfg, store=store, runId="run_atomic")
    assert len({p[0].name for p in seenPaths}) == 2
    assert len({p[1].name for p in seenPaths}) == 2
    # Atomic guarantee: zero partial rows committed to SQLite on batch failure!
    assert store.loadResidualBars("run_atomic") == []

    # (e) Rubato-aware per-measure timestamps match beatTimesSec (Bar 1: 0.0..1.0s, Bar 2: 1.0..3.0s)
    def _mockBatchOk(jobs: list[tuple[Path, Path]], **kwargs) -> None:
        for _, wavP in jobs:
            wavP.write_bytes(b"RIFFmock")

    monkeypatch.setattr(reMod, "runMusescoreBatch", _mockBatchOk)
    _, rubatoBars = evaluateDirtySlicesMusescore([sl1], mono, sr, baseGraph, preset, cfg, store=store, runId="run_rubato")
    assert len(rubatoBars) == 2
    assert rubatoBars[0].startSec == pytest.approx(0.0, abs=1e-3)
    assert rubatoBars[0].endSec == pytest.approx(1.0, abs=1e-3)
    assert rubatoBars[1].startSec == pytest.approx(1.0, abs=1e-3)
    assert rubatoBars[1].endSec == pytest.approx(3.0, abs=1e-3)
    assert len(store.loadResidualBars("run_rubato")) == 2


def test_build_slice_graph_clears_stale_slots_and_slices_beats_expressions_form_markers() -> None:
    """[RF2B3-22] Bar 11-12 slice clears quantizedSlots and aligns beatTempos/Dynamics, expressions & formMarkers."""
    preset = _mkPreset()
    bar1To10Beats = [float(i) for i in range(40)]
    bar11To12Beats = [40.0 + k * (60.0 / 132.0) for k in range(8)]
    bar13To20Beats = [bar11To12Beats[-1] + (k + 1) * (60.0 / 132.0) for k in range(32)]
    allBeats = bar1To10Beats + bar11To12Beats + bar13To20Beats
    allTempos = [60.0] * 40 + [132.0] * 40
    allDyns = ["pp"] * 40 + ["ff"] * 40
    sStart = bar11To12Beats[0]
    sEnd = bar13To20Beats[0]

    baseGraph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=allBeats[-1] + 0.5,
        tempoBpm=60.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=allBeats,
        beatTemposBpm=allTempos,
        beatPlaybackDynamics=allDyns,
        quantizedSlots=[
            QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=0, endDiv=24, dynamic="pp"),
            QuantizedSlot(instrumentId="piano_rh", midiPitch=64, startDiv=24, endDiv=48, dynamic="pp"),
        ],
        tempoChanges=[
            TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=60.0, label="Lento"),
            TempoChangeEvent(measureNumber=11, timeSec=sStart, tempoBpm=132.0, label="Allegro"),
        ],
        expressions=[
            ExpressionEvent(instrumentId="all", measureNumber=1, text="dolce"),
            ExpressionEvent(instrumentId="all", measureNumber=11, text="espressivo"),
            ExpressionEvent(instrumentId="all", measureNumber=15, text="cantabile"),
        ],
        formMarkers=[
            FormMarkerEvent(measureNumber=1, markerType="repeat_start"),
            FormMarkerEvent(measureNumber=12, markerType="coda"),
            FormMarkerEvent(measureNumber=20, markerType="final_barline"),
        ],
        notes=[],
    )
    sl = RopeSlice(
        sliceIndex=5,
        startMeasure=11,
        endMeasure=12,
        startSec=sStart,
        endSec=sEnd,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=sStart + 0.1, offsetSec=sStart + 0.8)],
    )

    sg = _buildSliceGraph(sl, baseGraph, preset, _sliceLocalNotes(sl))
    assert sg.quantizedSlots == []
    assert sg.tempoBpm == pytest.approx(132.0)
    assert len(sg.beatTemposBpm) == len(sg.beatTimesSec) and len(sg.beatTemposBpm) >= 8
    assert all(t == pytest.approx(132.0) for t in sg.beatTemposBpm)
    assert len(sg.beatPlaybackDynamics) == len(sg.beatTimesSec)
    assert all(d == "ff" for d in sg.beatPlaybackDynamics)
    assert [(e.measureNumber, e.text) for e in sg.expressions] == [(1, "espressivo")]
    assert [(m.measureNumber, m.markerType) for m in sg.formMarkers] == [(2, "coda")]


def test_resolve_slice_bar_spans_compound_6_8_eighth_and_dotted_quarter() -> None:
    """[RF2B3-23] _resolveSliceBarSpans uses BarGridSSOT resolveBeatStepForMeter for 6/8 eighth & dotted-quarter."""
    beatsEighth = [0.25 * i for i in range(13)]
    graphEighth = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=3.0,
        tempoBpm=120.0,
        timeSigNum=6,
        timeSigDen=8,
        beatTimesSec=beatsEighth,
        notes=[],
    )
    sl = RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=2, startSec=0.0, endSec=3.0, notes=[])
    spansEighth = _resolveSliceBarSpans(sl, graphEighth)
    assert spansEighth == [(1, 0.0, 1.5), (2, 1.5, 3.0)]

    beatsDottedQ = [0.75 * i for i in range(5)]
    graphDottedQ = graphEighth.model_copy(update={"beatTimesSec": beatsDottedQ})
    spansDottedQ = _resolveSliceBarSpans(sl, graphDottedQ)
    assert spansDottedQ == [(1, 0.0, 1.5), (2, 1.5, 3.0)]
