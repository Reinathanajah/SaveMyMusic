from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from engine.Config import CQTConfig, loadPreset
from engine.coupled.CoupledGraphRunner import _buildBarBoundsForBus
from engine.dna.BarPacker import (
    _buildDynamicBarWindows,
    _buildTripletCounts,
    _extractBarAudioAndCqt,
    _sliceBarNotes,
    packGraphToBarFootprints,
)
from engine.Schema import CandidateNoteGraph, NoteEvent, QuantizedSlot, StructureMap
from engine.structure.BarGridSSOT import beatsPerBarForMeter, buildCanonicalBarWindows, resolveBeatStepForMeter


def test_fx8_1_lead_in_does_not_corrupt_bar1_and_no_mega_bar_tail() -> None:
    """[FX8.1] leadInSec=1.5s must not pull Bar 1 start to 0.0; trailing silence 22s must not create a mega-bar."""
    # (a) Lead-in 1.5s at 120 BPM (0.5s/beat), 4/4 -> Bar 1 is [1.5..3.5s], 4 on-beat quarter notes.
    btsLead = [1.5 + 0.5 * i for i in range(12)]
    notesLead = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + i, onsetSec=1.5 + 0.5 * i, offsetSec=1.98 + 0.5 * i, velocity=80)
        for i in range(4)
    ]
    gLead = CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=7.5,
        leadInSec=1.5,
        beatTimesSec=btsLead,
        notes=notesLead,
    )
    wLead = _buildDynamicBarWindows(gLead, beatsPerBar=4.0, secPerBeat=0.5, totalSec=7.5)
    assert wLead[0][1] == pytest.approx(1.5, abs=1e-4)
    assert wLead[0][2] == pytest.approx(3.5, abs=1e-4)
    assert wLead[0][3] == pytest.approx(0.5, abs=1e-4)

    # Verify packed Bar 1 features are not corrupted (syncopation stays low, duty cycle stays high).
    piano = loadPreset("solo_piano")
    fps = packGraphToBarFootprints(gLead, piano)
    assert len(fps) == 1
    assert fps[0].startSec == pytest.approx(1.5, abs=1e-3)
    assert fps[0].basis1.syncopationRatio < 0.25
    assert fps[0].basis2.durationDutyCycle > 0.80

    # (b) Beats stop at 6.0s while totalSec=26.0s (20s trailing silence) -> last bar must be ~2.0s, NOT 22.0s!
    btsTail = [0.5 * i for i in range(13)]  # 0.0 .. 6.0s
    gTail = CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=26.0,
        beatTimesSec=btsTail,
    )
    wTail = _buildDynamicBarWindows(gTail, beatsPerBar=4.0, secPerBeat=0.5, totalSec=26.0)
    lastDur = wTail[-1][2] - wTail[-1][1]
    assert lastDur <= 3.0, f"Final bar swallowed trailing silence into mega-bar: {lastDur:.2f}s"
    assert wTail[-1][3] == pytest.approx(0.5, abs=0.1)


def test_fx8_2_downbeat_indices_sanitization_and_pickup_bar_density() -> None:
    """[FX8.2] OOB/unsorted/dup/negative downbeatBeatIndices must not return [] or drop bars; pickup bar must use actual beats."""
    bts = [0.5 * i for i in range(13)]  # 13 beats: 0.0 .. 6.0s

    # (c1) Out-of-bounds downbeatBeatIndices must fall back cleanly (never 0 windows).
    gOob = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=6.0, beatTimesSec=bts, downbeatBeatIndices=[20, 24],
    )
    wOob = _buildDynamicBarWindows(gOob, beatsPerBar=4.0, secPerBeat=0.5, totalSec=6.0)
    assert len(wOob) >= 3

    # (c2) Unsorted, duplicate, negative downbeatBeatIndices must sort/dedup/filter cleanly.
    gMessy = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=6.0, beatTimesSec=bts, downbeatBeatIndices=[8, -2, 4, 4, 0, 99],
    )
    wMessy = _buildDynamicBarWindows(gMessy, beatsPerBar=4.0, secPerBeat=0.5, totalSec=6.0)
    assert len(wMessy) == 3
    assert [(round(w[1], 3), round(w[2], 3)) for w in wMessy] == [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]

    # (d) Pickup bar (1 beat before downbeat at beat index 1) with 2 notes must NOT underestimate density by 4x!
    piano = loadPreset("solo_piano")
    pickupNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.24, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=0.25, offsetSec=0.49, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.5, offsetSec=1.0, velocity=80),
    ]
    gPickup = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=4.5, beatTimesSec=bts[:10], downbeatBeatIndices=[1, 5], notes=pickupNotes,
    )
    fpsPickup = packGraphToBarFootprints(gPickup, piano)
    # 2 notes in 1.0 beat -> log2(1 + 2.0) / log2(13) ~= 0.4283 (NOT 2/4.0 -> 0.1581!).
    assert fpsPickup[0].basis1.noteDensity > 0.35


def test_fx8_3_coupled_bus_bounds_no_2s_lento_truncation_respects_downbeats_and_guards_meter() -> None:
    """[FX8.3] _buildBarBoundsForBus must not truncate Lento 40 BPM last bar to +2.0s, must respect downbeatBeatIndices & compound meter, and guard timeSigDen==0."""
    # Lento 40 BPM (1.5s/beat -> 6.0s/bar), 3 bars = 18.0s.
    lentoBeats = [1.5 * i for i in range(12)]  # beats 0..11 (0.0 .. 16.5s)
    sLento = StructureMap(
        sourcePath=Path("lento.wav"),
        durationSec=18.0,
        sampleRate=44100,
        globalTempoBpm=40.0,
        globalTimeSigNum=4,
        globalTimeSigDen=4,
        beatTimesSec=lentoBeats,
        downbeatBeatIndices=[0, 4, 8],
        segments=[],
    )
    bLento = _buildBarBoundsForBus(sLento, durationSec=18.0)
    assert len(bLento) == 3
    # Final bar [12.0 .. 18.0s] must span ~6.0s, NOT truncated to 14.0s (+2.0s hardcode)!
    assert bLento[-1][1] == pytest.approx(12.0, abs=1e-3)
    assert bLento[-1][2] == pytest.approx(18.0, abs=1e-3)

    # Pickup bar via downbeatBeatIndices=[1, 5, 9] at 120 BPM must align downbeats at 0.5s, 2.5s, 4.5s.
    sPickup = StructureMap(
        sourcePath=Path("pickup.wav"),
        durationSec=6.5,
        sampleRate=44100,
        globalTempoBpm=120.0,
        globalTimeSigNum=4,
        globalTimeSigDen=4,
        beatTimesSec=[0.5 * i for i in range(13)],
        downbeatBeatIndices=[1, 5, 9],
        segments=[],
    )
    bPickup = _buildBarBoundsForBus(sPickup, durationSec=6.5)
    assert bPickup[0][1] == pytest.approx(0.0, abs=1e-3)
    assert bPickup[0][2] == pytest.approx(0.5, abs=1e-3)
    assert bPickup[1][1] == pytest.approx(0.5, abs=1e-3)
    assert bPickup[1][2] == pytest.approx(2.5, abs=1e-3)

    # Compound meter 6/8 with dotted-quarter beats (0.75s each -> 2 beats/bar = 1.5s/bar).
    s68 = StructureMap(
        sourcePath=Path("barcarolle.wav"),
        durationSec=6.0,
        sampleRate=44100,
        globalTempoBpm=120.0,
        globalTimeSigNum=6,
        globalTimeSigDen=8,
        beatTimesSec=[0.75 * i for i in range(8)],
        segments=[],
    )
    b68 = _buildBarBoundsForBus(s68, durationSec=6.0)
    assert len(b68) == 4
    assert b68[0][2] == pytest.approx(1.5, abs=1e-3)
    assert b68[1][2] == pytest.approx(3.0, abs=1e-3)

    # Guard timeSigDen == 0 (bypassing Pydantic via SimpleNamespace as defensive runtime check) -> ValueError, NOT ZeroDivisionError!
    badStruct = SimpleNamespace(
        globalTimeSigNum=4,
        globalTimeSigDen=0,
        globalTempoBpm=120.0,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0],
        downbeatBeatIndices=[],
        leadInSec=0.0,
    )
    with pytest.raises(ValueError, match="timeSigDen"):
        _buildBarBoundsForBus(badStruct, durationSec=2.0)  # type: ignore[arg-type]

    # SSOT module itself must exist and expose buildCanonicalBarWindows.
    ssot = importlib.import_module("engine.structure.BarGridSSOT")
    assert hasattr(ssot, "buildCanonicalBarWindows")


def test_fx9_1_sustain_over_8s_kept_in_bar5_and_onset_counted_once() -> None:
    """[FX9.1] A 12.0s sustained note (0..12s) must stay sounding past 8.0s (Bar 6) and count as onset only once (Bar 1)."""
    longNote = NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.0, offsetSec=12.0, velocity=80)
    sortedNotes = [longNote]
    starts = np.array([0.0], dtype=np.float64)

    # Bar 6 is [10.0..12.0s] (> 8.0s after onset 0.0s): must NOT be dropped by an 8.0s lookback cutoff!
    bar6Sounding = _sliceBarNotes(sortedNotes, starts, 10.0, 12.0)
    assert len(bar6Sounding) == 1 and bar6Sounding[0].midiPitch == 36

    # Full packing: Bars 5 & 6 footprints exist (note still sounding), but onset noteCount is 1 in Bar 1 and 0 in Bars 2..6.
    piano = loadPreset("solo_piano")
    gLong = CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=12.0,
        notes=sortedNotes,
    )
    fps = packGraphToBarFootprints(gLong, piano)
    lhByBar = {fp.measureNumber: fp for fp in fps if fp.instrumentId == "piano_lh"}
    assert 5 in lhByBar and 6 in lhByBar, "12.0s sustained note disappeared past 8.0s"
    assert lhByBar[1].noteCount == 1
    assert all(lhByBar[m].noteCount == 0 for m in (2, 3, 4, 5, 6))
    assert sum(fp.noteCount for fp in lhByBar.values()) == 1


def test_fx9_2_triplet_counts_exact_measure_indexing_with_pickup_and_regular_bars() -> None:
    """[FX9.2] _buildTripletCounts must map 0-based startDiv to exact 1-based measure numbers without pickup off-by-1."""
    # 1-beat pickup (Bar 1: divs [0, 24)), then Bar 2 starts at div 24 ([24, 120)) with a 1/12 triplet!
    slots = [
        QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=0, endDiv=24, gridName="1/16"),
        QuantizedSlot(instrumentId="piano_rh", midiPitch=64, startDiv=24, endDiv=32, gridName="1/12"),
        QuantizedSlot(instrumentId="piano_rh", midiPitch=67, startDiv=32, endDiv=40, gridName="1/12"),
        QuantizedSlot(instrumentId="piano_rh", midiPitch=72, startDiv=40, endDiv=48, gridName="1/12"),
    ]
    gPickup = CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=4.5,
        beatTimesSec=[0.5 * i for i in range(10)],
        downbeatBeatIndices=[1, 5],
        quantizedSlots=slots,
    )
    windows = _buildDynamicBarWindows(gPickup, beatsPerBar=4.0, secPerBeat=0.5, totalSec=4.5)
    counts = _buildTripletCounts(gPickup, beatsPerBar=4.0, barWindows=windows)
    # Bar 1 (pickup) has 0 triplets / 1 total; Bar 2 has 3 triplets / 3 total (ZERO off-by-1 leak to Bar 1!).
    assert counts[(1, "piano_rh")] == [0, 1]
    assert counts[(2, "piano_rh")] == [3, 3]


def test_fx9_3_extract_bar_cqt_honors_vobs_when_audio_none_and_validates_inputs() -> None:
    """[FX9.3] _extractBarAudioAndCqt must use vObsPrecomputed when audio=None, validate sampleRate > 0 & CQT dims, and avoid past-EOF fake frames."""
    ccfg = CQTConfig()  # nBins=264, sampleRate=44100, hopLength=512
    vObs = np.ones((ccfg.nBins, 200), dtype=np.float32) * 0.5

    # audio=None with valid vObsPrecomputed must return the sliced precomputed CQT (NOT None!).
    seg, barCqt = _extractBarAudioAndCqt(
        mNum=1, t0=0.0, t1=1.0, audio=None, sampleRate=44100,
        ccfg=ccfg, barAudioSlices=None, vObsPrecomputed=vObs,
    )
    assert seg is None
    assert barCqt is not None and barCqt.shape[0] == ccfg.nBins and barCqt.shape[1] > 10

    # Past-EOF window must NOT clamp and fabricate a 1-frame tail slice.
    _, eofCqt = _extractBarAudioAndCqt(
        mNum=9, t0=10.0, t1=12.0, audio=None, sampleRate=44100,
        ccfg=ccfg, barAudioSlices=None, vObsPrecomputed=vObs,
    )
    assert eofCqt is None

    # sampleRate <= 0 must fail loud with ValueError.
    with pytest.raises(ValueError, match="sampleRate"):
        _extractBarAudioAndCqt(
            mNum=1, t0=0.0, t1=1.0, audio=None, sampleRate=0,
            ccfg=ccfg, barAudioSlices=None, vObsPrecomputed=vObs,
        )

    # Wrong CQT bin count in vObsPrecomputed must fail loud with ValueError.
    badBins = np.ones((128, 100), dtype=np.float32)
    with pytest.raises(ValueError, match="vObsPrecomputed"):
        _extractBarAudioAndCqt(
            mNum=1, t0=0.0, t1=1.0, audio=None, sampleRate=44100,
            ccfg=ccfg, barAudioSlices=None, vObsPrecomputed=badBins,
        )


def test_rf11_r2_10_compound_meter_6_8_9_8_12_8_ssot_parity() -> None:
    """[RF11 / R2-10 FATAL] BarPacker._buildDynamicBarWindows must match CoupledGraphRunner SSOT on 6/8, 9/8, 12/8."""
    cases = [
        (6, 8, [0.75 * i for i in range(8)], 6.0, 4, 1.5),      # 6/8 dotted-quarter beats -> 2 beats/bar = 1.5s
        (6, 8, [0.25 * i for i in range(24)], 6.0, 4, 1.5),     # 6/8 eighth beats -> 6 beats/bar = 1.5s
        (9, 8, [0.75 * i for i in range(12)], 9.0, 4, 2.25),    # 9/8 dotted-quarter beats -> 3 beats/bar = 2.25s
        (12, 8, [0.75 * i for i in range(16)], 12.0, 4, 3.0),   # 12/8 dotted-quarter beats -> 4 beats/bar = 3.0s
    ]
    for num, den, beats, dur, expectedBars, expectedBarSec in cases:
        sMap = StructureMap(
            sourcePath=Path(f"compound_{num}_{den}.wav"),
            durationSec=dur,
            sampleRate=44100,
            globalTempoBpm=120.0,
            globalTimeSigNum=num,
            globalTimeSigDen=den,
            beatTimesSec=beats,
            segments=[],
        )
        gComp = CandidateNoteGraph(
            presetName="solo_piano",
            tempoBpm=120.0,
            timeSigNum=num,
            timeSigDen=den,
            durationSec=dur,
            beatTimesSec=beats,
        )
        busBounds = _buildBarBoundsForBus(sMap, durationSec=dur)
        packerWin = _buildDynamicBarWindows(gComp, beatsPerBar=num * (4.0 / den), secPerBeat=0.5, totalSec=dur)
        assert len(packerWin) == len(busBounds) == expectedBars, (
            f"{num}/{den} split-brain: packer={len(packerWin)} vs bus={len(busBounds)} (expected {expectedBars})"
        )
        for pw, bw in zip(packerWin, busBounds):
            assert pw.startSec == pytest.approx(bw[1], abs=1e-6)
            assert pw.endSec == pytest.approx(bw[2], abs=1e-6)
        assert (packerWin[0].endSec - packerWin[0].startSec) == pytest.approx(expectedBarSec, abs=1e-4)


def test_rf11_r2_11_multibar_lead_in_guards_all_initial_windows() -> None:
    """[RF11 / R2-11 HIGH] leadInSec spanning multiple initial bars must guard ALL windows before originSec."""
    from engine.structure.BarGridSSOT import buildCanonicalBarWindows

    # Spurious beats during 5.0s applause/lead-in at 120 BPM (0.5s/beat, 2.0s/bar):
    # Bars [0..2] and [2..4] are fully inside lead-in; [4..6] straddles originSec=5.0 -> clamped to [5.0..6.0].
    beats = [0.5 * i for i in range(21)]  # 0.0 .. 10.0s
    wins = buildCanonicalBarWindows(
        beatTimesSec=beats,
        downbeatBeatIndices=None,
        timeSigNum=4,
        timeSigDen=4,
        tempoBpm=120.0,
        durationSec=10.0,
        leadInSec=5.0,
    )
    assert len(wins) >= 3
    assert all(w.startSec >= 5.0 - 1e-6 for w in wins), f"Window leaked before leadInSec=5.0: {wins}"
    assert wins[0].startSec == pytest.approx(5.0, abs=1e-4)
    assert wins[0].endSec == pytest.approx(6.0, abs=1e-4)
    assert wins[0].actualBeatsInBar == pytest.approx(2.0, abs=1e-3)
    assert wins[1].startSec == pytest.approx(6.0, abs=1e-4)
    assert wins[1].endSec == pytest.approx(8.0, abs=1e-4)

    # All beats strictly inside leadInSec -> must still return a valid fallback grid starting at leadInSec.
    winsFallback = buildCanonicalBarWindows(
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0],
        downbeatBeatIndices=None,
        timeSigNum=4,
        timeSigDen=4,
        tempoBpm=120.0,
        durationSec=9.0,
        leadInSec=5.0,
    )
    assert len(winsFallback) >= 2
    assert winsFallback[0].startSec == pytest.approx(5.0, abs=1e-4)


def test_rf11_r2_12_non_finite_scalars_and_filtered_beats_downbeat_remap() -> None:
    """[RF11 / R2-12 HIGH] Reject non-finite scalar params & remap downbeatBeatIndices when beatTimesSec is filtered/sorted."""
    from engine.structure.BarGridSSOT import buildCanonicalBarWindows

    validBeats = [0.5 * i for i in range(9)]
    badKwargsList = [
        {"tempoBpm": float("nan")},
        {"tempoBpm": float("inf")},
        {"tempoBpm": 0.0},
        {"durationSec": float("nan")},
        {"durationSec": float("inf")},
        {"durationSec": -1.0},
        {"leadInSec": float("nan")},
        {"leadInSec": float("inf")},
        {"leadInSec": -0.5},
        {"secPerBeatOverride": float("nan")},
        {"secPerBeatOverride": float("inf")},
        {"secPerBeatOverride": 0.0},
        {"beatsPerBarOverride": float("nan")},
        {"beatsPerBarOverride": 0.0},
    ]
    for badKw in badKwargsList:
        params = dict(
            beatTimesSec=validBeats,
            downbeatBeatIndices=None,
            timeSigNum=4,
            timeSigDen=4,
            tempoBpm=120.0,
            durationSec=4.0,
            leadInSec=0.0,
        )
        params.update(badKw)
        with pytest.raises(ValueError):
            buildCanonicalBarWindows(**params)  # type: ignore[arg-type]

    # Filtered pre-roll negative beats at raw indices 0, 1 -> downbeats at raw indices [2, 6] (0.0s, 2.0s) must NOT shift!
    dirtyBeats = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    wins = buildCanonicalBarWindows(
        beatTimesSec=dirtyBeats,
        downbeatBeatIndices=[2, 6],
        timeSigNum=4,
        timeSigDen=4,
        tempoBpm=120.0,
        durationSec=4.0,
    )
    assert [(round(w.startSec, 3), round(w.endSec, 3)) for w in wins] == [(0.0, 2.0), (2.0, 4.0)]


def test_rf11_r2_13_detail_record_map_warning_and_bar_packer_cc(caplog: pytest.LogCaptureFixture) -> None:
    """[RF11 / R2-13 HIGH] _loadDetailRecordMap logs warning only for uncalibrated store, re-raises unexpected errors; packGraphToBarFootprints CC<=12."""
    import ast
    import logging
    from engine.dna.BarPacker import _loadDetailRecordMap

    class _UncalibratedStore:
        def loadBasisMatrix(self, presetName: str, dynamic: str = "mf", cqtCfg=None):
            raise RuntimeError(f"No calibration templates found for preset='{presetName}', dynamic='{dynamic}'.")

    class _CorruptStore:
        def loadBasisMatrix(self, presetName: str, dynamic: str = "mf", cqtCfg=None):
            raise RuntimeError("Corrupt SQLite blob checksum")

    with caplog.at_level(logging.WARNING, logger="engine.dna.BarPacker"):
        recMap = _loadDetailRecordMap(_UncalibratedStore(), "solo_piano", "mf")  # type: ignore[arg-type]
    assert recMap == {}
    assert any("uncalibrated" in rec.message.lower() for rec in caplog.records), "Expected explicit warning on uncalibrated fallback"

    with pytest.raises(RuntimeError, match="Corrupt SQLite blob"):
        _loadDetailRecordMap(_CorruptStore(), "solo_piano", "mf")  # type: ignore[arg-type]

    # AST McCabe CC check on packGraphToBarFootprints (must be <= 12)
    tree = ast.parse(Path("engine/dna/BarPacker.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "packGraphToBarFootprints")
    cc = 1
    for ch in ast.walk(fn):
        if isinstance(ch, (ast.If, ast.While, ast.For, ast.ExceptHandler, ast.With, ast.IfExp, ast.comprehension)):
            cc += 1
        elif isinstance(ch, ast.BoolOp):
            cc += len(ch.values) - 1
    assert cc <= 12, f"packGraphToBarFootprints McCabe CC={cc} > 12"


def test_rf11_r2_14_partial_bar_audio_slices_and_sample_rate_match() -> None:
    """[RF11 / R2-14 HIGH] Partial barAudioSlices must still allow vObsPrecomputed on uncovered bars; mismatched sampleRate must raise ValueError."""
    ccfg = CQTConfig(sampleRate=44100)
    vObs = np.ones((ccfg.nBins, 200), dtype=np.float32) * 0.5
    bar1Audio = np.sin(2.0 * np.pi * 440.0 * np.arange(44100, dtype=np.float32) / 44100.0)

    # Partial barAudioSlices covers Bar 1 only; Bar 2 (audio=None) must still slice vObsPrecomputed!
    seg2, cqt2 = _extractBarAudioAndCqt(
        mNum=2, t0=1.0, t1=2.0, audio=None, sampleRate=44100,
        ccfg=ccfg, barAudioSlices={1: bar1Audio}, vObsPrecomputed=vObs,
    )
    assert seg2 is None
    assert cqt2 is not None and cqt2.shape[0] == ccfg.nBins and cqt2.shape[1] > 10

    # Sample rate mismatch with cqtCfg.sampleRate must fail loud.
    with pytest.raises(ValueError, match="sampleRate"):
        _extractBarAudioAndCqt(
            mNum=1, t0=0.0, t1=1.0, audio=None, sampleRate=22050,
            ccfg=ccfg, barAudioSlices=None, vObsPrecomputed=vObs,
        )


def test_rf11_r2_15_r2_16_to_mono_4ch_ndim_guard_and_triplet_overflow() -> None:
    """[RF11 / R2-15 & R2-16] _toMono1d handles 4ch safely and rejects ndim not in (1,2); _buildTripletCounts does not clamp overflow into last bar."""
    from engine.dna.BarPacker import _toMono1d
    from engine.structure.BarGridSSOT import CanonicalBarWindow

    # 4-channel (channels-first and samples-first) must preserve time length 2048, NOT collapse to 4!
    assert _toMono1d(np.ones((4, 2048), dtype=np.float32)).shape == (2048,)
    assert _toMono1d(np.ones((2048, 4), dtype=np.float32)).shape == (2048,)
    assert _toMono1d(np.ones((2, 2048), dtype=np.float32)).shape == (2048,)
    assert _toMono1d(np.ones((2048, 2), dtype=np.float32)).shape == (2048,)
    with pytest.raises(ValueError, match="1D or 2D"):
        _toMono1d(np.ones((2, 2, 1024), dtype=np.float32))
    with pytest.raises(ValueError, match="1D or 2D"):
        _toMono1d(np.array(1.0, dtype=np.float32))

    # 2 bars of 4 beats each (96 divs/bar -> Bar 1 [0..96), Bar 2 [96..192)); overflow slot at div=250 must map to Bar 3, NOT pollute Bar 2!
    barWins = [
        CanonicalBarWindow(1, 0.0, 2.0, 0.5, 4.0),
        CanonicalBarWindow(2, 2.0, 4.0, 0.5, 4.0),
    ]
    slots = [
        QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=0, endDiv=24, gridName="1/16"),
        QuantizedSlot(instrumentId="piano_rh", midiPitch=64, startDiv=96, endDiv=120, gridName="1/16"),
        QuantizedSlot(instrumentId="piano_rh", midiPitch=67, startDiv=250, endDiv=258, gridName="1/12"),
    ]
    gOver = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=4.0, quantizedSlots=slots,
    )
    counts = _buildTripletCounts(gOver, beatsPerBar=4.0, barWindows=barWins)
    assert counts[(1, "piano_rh")] == [0, 1]
    assert counts[(2, "piano_rh")] == [0, 1], f"Overflow slot corrupted Bar 2 triplet counts: {counts}"
    assert counts[(3, "piano_rh")] == [1, 1]


def test_rf2_06_compound_meter_triplet_counts_match_bar_windows_none() -> None:
    """[RF2-06] Compound meters 6/8, 9/8, 12/8 with dotted-quarter barWindows must match barWindows=None (no 1.5x drift)."""
    for num, slotDiv in ((6, 60), (9, 96), (12, 132)):
        bpb = beatsPerBarForMeter(num, 8)
        beats = [i * 0.75 for i in range(16)]
        slots = [
            QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=0, endDiv=12, gridName="1/16"),
            QuantizedSlot(instrumentId="piano_rh", midiPitch=64, startDiv=slotDiv, endDiv=slotDiv + 8, gridName="1/12"),
        ]
        graph = CandidateNoteGraph(
            presetName="solo_piano", tempoBpm=120.0, timeSigNum=num, timeSigDen=8,
            durationSec=12.0, beatTimesSec=beats, quantizedSlots=slots,
        )
        barWins = buildCanonicalBarWindows(
            beatTimesSec=beats, downbeatBeatIndices=None, timeSigNum=num, timeSigDen=8,
            tempoBpm=120.0, durationSec=12.0,
        )
        withWin = _buildTripletCounts(graph, bpb, barWindows=barWins, divisionsPerQuarter=24)
        noWin = _buildTripletCounts(graph, bpb, barWindows=None, divisionsPerQuarter=24)
        assert withWin == noWin == {(1, "piano_rh"): [1, 2]}, f"{num}/8 drifted: withWin={withWin} vs noWin={noWin}"


def test_rf2_07_reject_bool_scalars_and_non_finite_beat_times() -> None:
    """[RF2-07] buildCanonicalBarWindows rejects bool scalars and non-finite/bool elements in beatTimesSec."""
    base = dict(beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0], downbeatBeatIndices=None, timeSigNum=4, timeSigDen=4, tempoBpm=120.0, durationSec=4.0, leadInSec=0.0)
    for badKw in (
        {"tempoBpm": True},
        {"durationSec": True},
        {"leadInSec": False},
        {"timeSigNum": True},
        {"timeSigDen": True},
        {"beatTimesSec": [0.0, float("nan"), 1.0]},
        {"beatTimesSec": [0.0, float("inf"), 1.0]},
        {"beatTimesSec": [0.0, True, 1.0]},
    ):
        with pytest.raises(ValueError):
            buildCanonicalBarWindows(**{**base, **badKw})  # type: ignore[arg-type]


def test_rf3_01_barline_spillover_duty_cycle_no_underflow_crash() -> None:
    """[RF3-01] 0.10-0.30 ms barline spillover at slow tempos must not underflow durationDutyCycle to 0.0 and crash."""
    piano = loadPreset("solo_piano")

    # Case 1: 4/4 at 60 BPM (barDur=4.0s), 1 legato note spilling 0.12 ms past t=4.0s
    gLegato = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=60.0, timeSigNum=4, timeSigDen=4, durationSec=8.0,
        notes=[NoteEvent(
            instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=4.00012,
            velocity=80, dynamic="mf", articulation="legato",
        )],
    )
    fps1 = packGraphToBarFootprints(gLegato, piano)
    bar2_1 = [fp for fp in fps1 if fp.measureNumber == 2 and fp.instrumentId == "piano_rh"]
    assert len(bar2_1) == 1 and bar2_1[0].basis2.durationDutyCycle >= 1e-4

    # Case 2: 4/4 at 40 BPM (barDur=6.0s), 2 articulation='none' notes (p & f) spilling 0.11 ms past t=6.0s
    gDynVar = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=40.0, timeSigNum=4, timeSigDen=4, durationSec=12.0,
        notes=[
            NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=6.00011, velocity=50, dynamic="p", articulation="none"),
            NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=6.00011, velocity=100, dynamic="f", articulation="none"),
        ],
    )
    fps2 = packGraphToBarFootprints(gDynVar, piano)
    bar2_2 = [fp for fp in fps2 if fp.measureNumber == 2 and fp.instrumentId == "piano_rh"]
    assert len(bar2_2) == 1 and bar2_2[0].basis2.durationDutyCycle >= 1e-4


def test_rf3_04_all_seven_bar_grid_callers_match_ssot_compound_odd_and_lead_in() -> None:
    """[RF3-04] All 7 non-SSOT bar-boundary/index modules match BarGridSSOT on 6/8, 7/8, 3/8, and 4/4 + leadInSec."""
    from engine.coupled.UrtextArbitrator import computeBarBounds
    from engine.dna.DNABridge import _barPitchClasses, isProtectedNoteOvercorrection
    from engine.ropetree.HybridRefiner import _barTimeBoundsFromGraph
    from engine.ropetree.RopeCoordinator import _computeBarBounds
    from engine.spectral.EigenNewton import _selectAuditBars
    from engine.structure.FormAnalyzer import _measureIndexForSec
    from engine.synthesis.PhraseDynamics import _makeBarIndexFn

    # 1. Compound 6/8 at 120 BPM with dotted-quarter beats (0.75s each -> 4 bars @ 1.5s; t=1.6s is Bar 2)
    beats68 = [0.75 * i for i in range(8)]
    g68 = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=6, timeSigDen=8, durationSec=6.0,
        beatTimesSec=beats68,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.6, offsetSec=2.0, velocity=80)],
    )
    expected68 = [(1, 0.0, 1.5), (2, 1.5, 3.0), (3, 3.0, 4.5), (4, 4.5, 6.0)]
    for fn in (_computeBarBounds, _barTimeBoundsFromGraph, computeBarBounds):
        got = fn(g68)
        assert len(got) == 4 and got[-1][2] == pytest.approx(6.0, abs=1e-3), f"{fn.__module__} drifted on 6/8: {got}"
        for (em, es, ee), (gm, gs, ge) in zip(expected68, got):
            assert (gm, pytest.approx(gs, abs=1e-3), pytest.approx(ge, abs=1e-3)) == (em, es, ee)

    # EigenNewton._selectAuditBars fallback (no residualBars) must use 1.5s bars for 6/8 (NOT 3.0s = 6 * 0.5!)
    audit68 = _selectAuditBars(g68, flaggedBars=None, maxBarsToAudit=12)
    assert len(audit68) == 4 and audit68[0].endSec == pytest.approx(1.5, abs=1e-3)

    # Bar-indexers on 6/8 dotted-quarter beats: t=1.6s must land in Bar 2 (1-based) / index 1 (0-based)
    barMidis, _ = _barPitchClasses(g68)
    assert 2 in barMidis and 64 in barMidis[2], f"DNABridge._barPitchClasses drifted on 6/8: {barMidis}"
    fakeDna = SimpleNamespace(dissonanceProtectionBars=[2], chromaticTolerance=0.30)
    assert isProtectedNoteOvercorrection(1.6, 64, 21, 108, 120.0, 6, 8, fakeDna, beatTimesSec=beats68) is True  # type: ignore[arg-type]
    assert _makeBarIndexFn(beats68, 120.0, 6, 8)(1.6) == 1
    assert _measureIndexForSec(1.6, g68, 4) == 1

    # 2. Odd meters 7/8 (1.75s/bar) & 3/8 (0.75s/bar) at 120 BPM (no 0.5-beat int(round) drift)
    for num, barDur in ((7, 1.75), (3, 0.75)):
        gOdd = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, timeSigNum=num, timeSigDen=8, durationSec=barDur * 4.0)
        for fn in (_computeBarBounds, _barTimeBoundsFromGraph, computeBarBounds):
            gotOdd = fn(gOdd)
            assert len(gotOdd) == 4 and gotOdd[0][2] == pytest.approx(barDur, abs=1e-3), f"{fn.__module__} drifted on {num}/8: {gotOdd}"

    # 3. 4/4 + leadInSec=1.5s -> Bar 1 starts at 1.5s (NOT 0.0s!)
    gLead = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=7.5, leadInSec=1.5,
        beatTimesSec=[1.5 + 0.5 * i for i in range(12)],
    )
    for fn in (_computeBarBounds, _barTimeBoundsFromGraph, computeBarBounds):
        gotLead = fn(gLead)
        assert gotLead[0][1] == pytest.approx(1.5, abs=1e-3), f"{fn.__module__} ignored leadInSec=1.5: {gotLead[0]}"


def test_rf5_01_odd_eighth_meter_beat_step_and_compound_parity() -> None:
    """[RF5-01] Odd /8 meters (5/8, 7/8, 11/8, 2/8, 3/8) with eighth-note beats must resolve to num steps."""
    # Eighth-note beat grids (dt=0.25s at quarter tempoBpm=120 -> secPerBeat=0.50s)
    for num, nBeats in ((5, 10), (7, 14), (11, 22), (2, 8), (3, 9)):
        btsEighth = [round(0.25 * i, 4) for i in range(nBeats)]
        assert resolveBeatStepForMeter(num, 8, btsEighth, 0.50, None) == pytest.approx(float(num), abs=1e-6), (
            f"Odd {num}/8 with eighth-note beats failed to resolve step={float(num)}"
        )

    # Quarter-note beat grids (dt=0.50s) on odd /8 meters must preserve fractional quarter step (2.5, 3.5)
    for num, expectedQ in ((5, 2.5), (7, 3.5)):
        btsQuarter = [round(0.50 * i, 4) for i in range(12)]
        assert resolveBeatStepForMeter(num, 8, btsQuarter, 0.50, None) == pytest.approx(expectedQ, abs=1e-6)

    # Compound /8 meters (6/8, 9/8, 12/8) with dotted-quarter beats (dt=0.75s) must stay 2.0, 3.0, 4.0
    for num, expectedCompound in ((6, 2.0), (9, 3.0), (12, 4.0)):
        btsDotted = [round(0.75 * i, 4) for i in range(12)]
        assert resolveBeatStepForMeter(num, 8, btsDotted, 0.50, None) == pytest.approx(expectedCompound, abs=1e-6)


def test_cp1b_r11_odd_asymmetric_meter_ssot_and_6_8_divs36() -> None:
    """[CP1B R-11] BarGridSSOT.isOddAsymmetricMeter SSOT covers 5/4, 7/8, 10/8, 14/8, 15/8; DNASolver uses it; 6/8 uses 36-div groups."""
    from engine.conductor.BeamingRules import meterBeatGroupsDivs
    from engine.coupled.UrtextIdiomPriors import _isOddMeter
    from engine.dna.DNASolver import _computeBarSoftAlpha
    from engine.structure.BarGridSSOT import isOddAsymmetricMeter

    for num, den in ((5, 4), (7, 8), (10, 8), (14, 8), (15, 8), (5, 8), (11, 8), (5, 16), (7, 4)):
        assert isOddAsymmetricMeter(num, den) is True, f"Expected odd/asymmetric=True for {num}/{den}"
        assert _isOddMeter(num, den) is True
    for num, den in ((2, 4), (3, 4), (4, 4), (2, 2), (3, 8), (6, 8), (9, 8), (12, 8), (8, 8), (6, 4)):
        assert isOddAsymmetricMeter(num, den) is False, f"Expected odd/asymmetric=False for {num}/{den}"
        assert _isOddMeter(num, den) is False

    # DNASolver soft alpha must apply the 0.15x OOD gate for 10/8, 14/8, 15/8 (previously missed when den was ignored!)
    kde = {"chopin": 0.9, "bach": 0.05}
    b44, _, _ = _computeBarSoftAlpha(0.10, kde, ["chopin", "bach"], timeSigNum=4, totalNodes=2000, timeSigDen=4)
    for num, den in ((5, 4), (7, 8), (10, 8), (14, 8), (15, 8)):
        bOdd, _, _ = _computeBarSoftAlpha(0.10, kde, ["chopin", "bach"], timeSigNum=num, totalNodes=2000, timeSigDen=den)
        assert bOdd == pytest.approx(0.15 * b44, abs=1e-3), f"DNASolver missed odd-meter OOD penalty on {num}/{den}: {bOdd}"

    # 6/8 compound duple beaming groups at DIVISIONS_PER_QUARTER=24 -> 2 dotted-quarter beats of 36 divs (total 72)
    assert meterBeatGroupsDivs(6, 8, divisions=24) == [(0, 36), (36, 72)]

