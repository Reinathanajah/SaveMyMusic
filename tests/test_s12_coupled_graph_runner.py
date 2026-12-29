from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.Config import loadPreset
from engine.conductor.GlobalController import _resolveNoteDynamicWithMixer
from engine.conductor.TempoWaveSmoother import _detectIntentionalBreakpoints
from engine.coupled.CoupledGraphRunner import (
    HYBRID_FEATURES,
    PURE_GLOBAL_FEATURES,
    PURE_PER_LINE_FEATURES,
    TWELVE_WAVE_SPECS,
    WaveSpec,
    validateTwelveWaveDag,
)
from engine.coupled.StateTensor import SINGLE_WRITER_OWNERS, StateTensor
from engine.dna.DNASolver import _barAcousticCharacterSymbol
from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
    LaplaceComplexShard,
)
from engine.export.ExportDirectionMaps import _buildOctaveShiftMap, _buildPedalMaps
from engine.export.ScoreXMLAssembler import _filterContradictoryTempoWords
from engine.Schema import (
    CandidateNoteGraph,
    NoteEvent,
    OctaveShiftEvent,
    PedalEvent,
    TempoChangeEvent,
)
from engine.structure.FormAnalyzer import detectOctaveShifts
from engine.structure.MeterTempoMap import _detectTempoCurves


def _makeBarFootprintNode(noteCount: int, startSec: float = 0.0, endSec: float = 2.0) -> BarFootprintNode:
    return BarFootprintNode(
        pieceId="s12_unit",
        styleLabel="bach",
        measureNumber=1,
        instrumentId="piano_rh",
        startSec=startSec,
        endSec=endSec,
        noteCount=noteCount,
        basis1=Basis1MelodicVector(),
        basis2=Basis2OrnamentVector(),
        basis3=Basis3SoundVector(),
        laplaceShard=LaplaceComplexShard(),
        bitstringU64=0,
        mortonU24=0,
    )


def test_12wave_dag_single_writer_zero_hazards_and_32_partition() -> None:
    """Static SSA proof: 11 active waves (ghost Wave 9 purged), 15/9/8=32 partition, 0 RAW/WAR/WAW hazards."""
    summary = validateTwelveWaveDag(TWELVE_WAVE_SPECS)
    assert summary.waves == 11
    assert summary.globalCount == 15
    assert summary.perLineCount == 9
    assert summary.hybridCount == 8
    assert summary.globalCount + summary.perLineCount + summary.hybridCount == 32
    assert summary.slotsVerified == len(SINGLE_WRITER_OWNERS)
    assert summary.rawHazards == 0
    assert summary.warHazards == 0
    assert summary.wawHazards == 0
    assert len(PURE_GLOBAL_FEATURES) == 15
    assert len(PURE_PER_LINE_FEATURES) == 9
    assert len(HYBRID_FEATURES) == 8


def test_12wave_dag_validator_catches_raw_and_waw_hazards() -> None:
    """Negative test: introducing RAW, WAR, and WAW hazards into wave specs must all be detected."""
    badSpecs = list(TWELVE_WAVE_SPECS)
    # Wave 1 reads 'posteriors' before Wave 2 writes it (RAW + WAR); Wave 2 re-writes 'audioMeta' (WAW)
    badSpecs[0] = WaveSpec(1, "bad1", badSpecs[0].features, ("posteriors",), badSpecs[0].writesSlots)
    badSpecs[1] = WaveSpec(2, "bad2", badSpecs[1].features, badSpecs[1].readsSlots, badSpecs[1].writesSlots + ("audioMeta",))
    summary = validateTwelveWaveDag(tuple(badSpecs))
    assert summary.rawHazards >= 1, f"Expected RAW hazard, got {summary}"
    assert summary.warHazards >= 1, f"Expected WAR hazard, got {summary}"
    assert summary.wawHazards >= 1, f"Expected WAW hazard, got {summary}"

    # Pure WAR (waw == 0, war >= 1): move 'audioMeta' single write from Wave 1 to Wave 3 after Wave 2 reads it
    warOnlySpecs = list(TWELVE_WAVE_SPECS)
    w1WritesNoMeta = tuple(s for s in warOnlySpecs[0].writesSlots if s != "audioMeta")
    warOnlySpecs[0] = WaveSpec(1, "bad_war_w1", warOnlySpecs[0].features, warOnlySpecs[0].readsSlots, w1WritesNoMeta)
    warOnlySpecs[2] = WaveSpec(
        3, "bad_war_w3", warOnlySpecs[2].features, warOnlySpecs[2].readsSlots, warOnlySpecs[2].writesSlots + ("audioMeta",)
    )
    warSummary = validateTwelveWaveDag(tuple(warOnlySpecs))
    assert warSummary.wawHazards == 0, f"Expected pure WAR with wawHazards==0, got {warSummary}"
    assert warSummary.warHazards >= 1, f"Expected pure WAR hazard >= 1, got {warSummary}"


def test_state_tensor_commit_slot_enforces_ssa_single_writer(tmp_path: Path) -> None:
    """Runtime SSA proof: StateTensor.commitSlot fails loud on wrong owner/double write and cleans tempDir."""
    tempDir: Path | None = None
    with StateTensor.openRun("test_s12_ssa", scratchRoot=tmp_path) as z:
        tempDir = z.tempDir
        assert tempDir is not None and tempDir.exists()
        z.commitSlot("audioMeta", "Pipeline.ingress", {"sr": 44100})
        with pytest.raises(RuntimeError):
            z.commitSlot("audioMeta", "Pipeline.ingress", {"sr": 44100})
        with pytest.raises(PermissionError):
            z.commitSlot("mixerSolution", "WrongWriter", {})
        with pytest.raises(KeyError):
            z.commitSlot("unknownSlot", "Pipeline.ingress", {})
    assert tempDir is not None and not tempDir.exists(), f"StateTensor tempDir leaked: {tempDir}"


def test_0a_8va_safe_pitch_floor_and_defragmentation() -> None:
    """0a: Bar 55 low G3/C4/F4 must never sit under 8va, nearby spans merge (<=1 beat), 1-beat stubs drop."""
    preset = loadPreset("solo_piano")
    # Simulate Bar 55 Beat 2 dropping to F4(65)/G3(55) followed by high RH C6(84)..A6(93)
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=55, onsetSec=0.5, offsetSec=1.0, velocity=90),
        NoteEvent(instrumentId="piano_rh", midiPitch=65, onsetSec=0.75, offsetSec=1.0, velocity=90),
    ]
    for i in range(12):
        notes.append(
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=88 + (i % 6),
                onsetSec=1.0 + 0.125 * i,
                offsetSec=1.12 + 0.125 * i,
                velocity=96,
            )
        )
    # Brief 0.25s dip to 74 (>= 67 safe!) then high again -> should merge cleanly into 1 span
    notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=2.6, offsetSec=2.75, velocity=88))
    for i in range(8):
        notes.append(
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=89 + (i % 5),
                onsetSec=2.8 + 0.125 * i,
                offsetSec=2.92 + 0.125 * i,
                velocity=96,
            )
        )
    graph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=6.0, notes=notes,
    )
    shifts = detectOctaveShifts(graph, preset)
    assert len(shifts) == 1, f"Expected 1 merged safe 8va span, got {shifts}"
    assert shifts[0].shiftType == "8va"
    assert shifts[0].startSec >= 0.99, f"8va must not start over low G3/F4 at t=0.5..0.75: {shifts[0]}"
    assert shifts[0].endSec >= 3.7

    # Export-level safety: reject unsafe minPitch < 67 & 1-beat stubs while KEEPING valid 2-bar high span
    div = 24
    mDivs = 96
    buckets = {
        ("piano_rh", 1, 0): [
            (24, 12, 65),  # unsafe F4 at beat 2
            (48, 24, 88),  # high E6 at beat 3
        ],
        ("piano_rh", 1, 2): [
            (0, 48, 88),
            (48, 48, 91),
        ],
        ("piano_rh", 1, 3): [
            (0, 48, 93),
            (48, 48, 90),
        ],
    }
    rawSpans = [
        OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=0.5, endSec=2.0),  # unsafe pitch 65
        OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=1.0, endSec=1.4),  # 1-beat stub
        OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=4.0, endSec=8.0),  # valid Bar 3..4
    ]
    expGraph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=16.0, notes=[], octaveShifts=rawSpans,
    )
    octMap = _buildOctaveShiftMap(
        expGraph, validInstIds={"piano_rh"}, measureDivs=mDivs, totalMeasures=8, divisions=div, buckets=buckets,
    )
    assert octMap, "Valid 2-bar high 8va span must be preserved in octMap"
    assert ("piano_rh", 0) not in octMap, f"Unsafe/stub Bar 1 spans must be rejected: {octMap}"
    assert ("piano_rh", 2) in octMap and ("piano_rh", 3) in octMap, f"Valid Bar 3..4 span missing: {octMap}"


def test_0b_no_semplice_in_dense_allegro_and_no_accel_on_decreasing_bpm() -> None:
    """0b: Dense Allegro (nps > 8) never emits 'semplice'; decreasing BPM bar never stacks 'accel.'."""
    denseBar = [_makeBarFootprintNode(noteCount=25, startSec=0.0, endSec=2.0)]  # 12.5 nps
    slowBar = [_makeBarFootprintNode(noteCount=8, startSec=0.0, endSec=2.0)]  # 4.0 nps
    assert _barAcousticCharacterSymbol("bach", denseBar, 128.0, "minor") != "semplice"
    assert _barAcousticCharacterSymbol("bach", slowBar, 72.0, "major") == "semplice"

    # Simulate Bar 2 dropping 129 -> 109 then accelerating strongly 109 -> 134 across bars 2..6 (non-vacuous curves)
    smoothBpms = np.array([129.0, 109.0, 115.0, 122.0, 128.0, 134.0], dtype=np.float64)
    barStarts = [float(i) * 2.0 for i in range(6)]
    tChanges = [
        TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=129.0),
        TempoChangeEvent(measureNumber=2, timeSec=2.0, tempoBpm=109.0),
    ]
    curves = _detectTempoCurves(
        smoothBpms, barStarts, timeSigNum=4, regimeBarSet=set(), tempoChanges=tChanges,
    )
    assert len(curves) >= 1, f"Expected at least 1 valid accel. curve after Bar 2 drop, got {curves}"
    assert all(not (c.label == "accel." and abs(c.startSec - 2.0) < 1e-3) for c in curves), (
        f"Decreasing Bar 2 (t=2.0s) must never start 'accel.': {curves}"
    )
    assert any(c.label == "accel." and c.startSec >= 3.99 for c in curves), (
        f"Expected valid 'accel.' starting at Bar 3+ (t>=4.0s), got {curves}"
    )

    # Assembler defensive filter
    filtered = _filterContradictoryTempoWords(
        {57: ["accel."], 58: ["accel."]},
        {
            56: TempoChangeEvent(measureNumber=56, timeSec=0.0, tempoBpm=129.0),
            57: TempoChangeEvent(measureNumber=57, timeSec=2.0, tempoBpm=109.0),
        },
    )
    assert 57 not in filtered and filtered.get(58) == ["accel."]


def test_0c_bar53_near_barline_pedal_stop_snaps_off_triplet() -> None:
    """0c: Sustain pedal stop quantized 6 divs past barline (mid-triplet) snaps cleanly back to barline."""
    # 120 bpm => secPerBeat=0.5, measureDivs=96, 2.0s = Bar 2 start; 2.125s = +6 divs into Bar 2
    peds = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=2.125)]
    graph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=8.0, notes=[], pedals=peds,
    )
    pedalMap, _ = _buildPedalMaps(graph, measureDivs=96, totalMeasures=4, divisions=24)
    assert 0 in pedalMap and "start" in pedalMap[0].get(0, [])
    # Stop must snap to end of Bar 1 (mIdx=0, div=96), NOT Bar 2 (mIdx=1, div=6 over Beat-1 triplet)
    assert 1 not in pedalMap
    assert "stop" in pedalMap[0].get(96, [])


def test_r11_mixer_gain_and_r14_regime_breakpoints() -> None:
    """R11 + R14: Mixer dynamics scale multi-instrument parts; regimeBoundariesSec injects exact tempo breakpoints."""
    mixerDyns = {"violin": "ff", "cello": "pp"}
    assert _resolveNoteDynamicWithMixer("mf", "violin", isMultiInst=True, mixerDynamics=mixerDyns) == "f"
    assert _resolveNoteDynamicWithMixer("mf", "cello", isMultiInst=True, mixerDynamics=mixerDyns) == "mp"
    # Solo piano stays untouched
    assert _resolveNoteDynamicWithMixer("mf", "piano_rh", isMultiInst=False, mixerDynamics=mixerDyns) == "mf"

    beatBpms = [120.0] * 40
    barRms = np.zeros(10, dtype=np.float64)
    barVel = np.full(10, 70.0, dtype=np.float64)
    suddenBeats, suddenBars = _detectIntentionalBreakpoints(
        beatBpms, barRms, barVel, beatsPerBar=4, formMarkers=[],
        regimeBoundariesSec=[6.05], beatTimesSec=[], tempoBpm=120.0,
    )
    assert suddenBeats == {12} and suddenBars == {3}, f"Unexpected breakpoints: {suddenBeats}, {suddenBars}"

    # Genuine non-uniform rubato timeline: slow 0.75s beats for Bars 1-2 (beat 8 = 6.00s), then 0.50s beats
    # Proves beatTimesSec drives mapping (beat 8 / bar 2) instead of falling back to uniform tempoBpm=120 (beat 12 / bar 3)
    rubatoBeats = [i * 0.75 for i in range(9)] + [6.0 + (i - 8) * 0.5 for i in range(9, 40)]
    rBeats, rBars = _detectIntentionalBreakpoints(
        beatBpms, barRms, barVel, beatsPerBar=4, formMarkers=[],
        regimeBoundariesSec=[6.05], beatTimesSec=rubatoBeats, tempoBpm=120.0,
    )
    assert rBeats == {8} and rBars == {2}, f"Expected non-uniform rubato breakpoints {{8}}/{{2}}, got {rBeats}, {rBars}"


def test_b5_04_t5_fusion_single_writer_wave2_and_frozen_summary(tmp_path: Path) -> None:
    """[B5-04] t5Fusion is written in Wave 2 as frozen T5FusionSummary with 0 dict fallback and 0 DAG hazards."""
    from engine.coupled.StateTensor import T5FusionSummary

    w2 = TWELVE_WAVE_SPECS[1]
    w6 = TWELVE_WAVE_SPECS[5]
    assert "t5Fusion" in w2.writesSlots, f"Wave 2 must own t5Fusion write: {w2}"
    assert "t5Fusion" not in w6.writesSlots and "t5Fusion" in w6.readsSlots, f"Wave 6 must read (not write) t5Fusion: {w6}"
    dag = validateTwelveWaveDag(TWELVE_WAVE_SPECS)
    assert dag.rawHazards == 0 and dag.warHazards == 0 and dag.wawHazards == 0

    with StateTensor.openRun("b5_04_ssa", scratchRoot=tmp_path) as z:
        with pytest.raises(TypeError):
            z.commitSlot("t5Fusion", "PosteriorAttributeFuser", {"soloPianoMode": False})
        summary = T5FusionSummary(applied=False, soloPianoMode=False, notesProcessed=12)
        z.commitSlot("t5Fusion", "PosteriorAttributeFuser", summary)
        assert isinstance(z.readSlot("t5Fusion", "GlobalController"), T5FusionSummary)
        assert z.slots["t5Fusion"] == summary
