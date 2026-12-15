from __future__ import annotations

import numpy as np
import pytest

from engine.Config import CQTConfig, loadPreset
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
from engine.dna.DNASolver import _resolveBarExpression
from engine.export.ExportDirectionMaps import _buildOctaveShiftMap, _buildPedalMaps
from engine.export.ScoreXMLAssembler import _filterContradictoryTempoWords
from engine.Schema import (
    CandidateNoteGraph,
    InstrumentSpec,
    InstrumentationPreset,
    NoteEvent,
    OctaveShiftEvent,
    PedalEvent,
    TempoChangeEvent,
)
from engine.structure.FormAnalyzer import _mergeOctaveShifts, detectOctaveShifts
from engine.structure.MeterTempoMap import _detectTempoCurves
from engine.synthesis.DynamicMixerSolver import MixerSolution


def test_12wave_dag_single_writer_zero_hazards_and_32_partition() -> None:
    """Static SSA proof: 12 waves, 15/9/8=32 partition, 0 RAW/WAR/WAW hazards across all slots."""
    summary = validateTwelveWaveDag(TWELVE_WAVE_SPECS)
    assert summary.waves == 12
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
    """Negative test: introducing a RAW or WAW hazard into the wave specs must be detected."""
    badSpecs = list(TWELVE_WAVE_SPECS)
    # Force Wave 1 to read a slot not written until Wave 2 (RAW) and Wave 2 to re-write audioMeta (WAW)
    badSpecs[0] = WaveSpec(1, "bad1", badSpecs[0].features, ("posteriors",), badSpecs[0].writesSlots)
    badSpecs[1] = WaveSpec(2, "bad2", badSpecs[1].features, badSpecs[1].readsSlots, badSpecs[1].writesSlots + ("audioMeta",))
    summary = validateTwelveWaveDag(tuple(badSpecs))
    assert summary.rawHazards >= 1
    assert summary.wawHazards >= 1


def test_state_tensor_commit_slot_enforces_ssa_single_writer() -> None:
    """Runtime SSA proof: StateTensor.commitSlot fails loud on wrong owner or double write."""
    with StateTensor.openRun("test_s12_ssa") as z:
        z.commitSlot("audioMeta", "Pipeline.ingress", {"sr": 44100})
        with pytest.raises(RuntimeError):
            z.commitSlot("audioMeta", "Pipeline.ingress", {"sr": 44100})
        with pytest.raises(PermissionError):
            z.commitSlot("mixerSolution", "WrongWriter", {})
        with pytest.raises(KeyError):
            z.commitSlot("unknownSlot", "Pipeline.ingress", {})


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
    assert shifts[0].startSec >= 0.99, f"8va must not start over low G3/F4 at t=0.5..0.75: {shifts[0]}"

    # Export-level safety: verify _buildOctaveShiftMap rejects 1-beat stubs and unsafe minPitch < 67
    div = 24
    mDivs = 96
    buckets = {
        ("piano_rh", 1, 0): [
            (24, 12, 65),  # unsafe F4 at beat 2
            (48, 24, 88),  # high E6 at beat 3
        ],
    }
    rawSpans = [
        OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=0.5, endSec=2.0),  # unsafe pitch 65
        OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=1.0, endSec=1.4),  # 1-beat stub
    ]
    expGraph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=16.0, notes=[], octaveShifts=rawSpans,
    )
    octMap = _buildOctaveShiftMap(
        expGraph, validInstIds={"piano_rh"}, measureDivs=mDivs, totalMeasures=8, divisions=div, buckets=buckets,
    )
    assert not octMap


def test_0b_no_semplice_in_dense_allegro_and_no_accel_on_decreasing_bpm() -> None:
    """0b: Dense Allegro (nps > 8) never emits 'semplice'; decreasing BPM bar never stacks 'accel.'."""
    from types import SimpleNamespace

    denseBar = [SimpleNamespace(noteCount=25, startSec=0.0, endSec=2.0)]  # 12.5 nps
    slowBar = [SimpleNamespace(noteCount=8, startSec=0.0, endSec=2.0)]  # 4.0 nps
    assert _resolveBarExpression("bach", denseBar, 116.0, "minor") == "con fuoco"
    assert _resolveBarExpression("bach", slowBar, 72.0, "minor") == "semplice"

    # Simulate Bar 57 dropping 129 -> 109 then accelerating 109 -> 126 across bars 57..62 (0-indexed array)
    smoothBpms = np.array([129.0, 109.0, 112.0, 118.0, 123.0, 127.0], dtype=np.float64)
    barStarts = [float(i) * 2.0 for i in range(6)]
    tChanges = [
        TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=129.0),
        TempoChangeEvent(measureNumber=2, timeSec=2.0, tempoBpm=109.0),
    ]
    curves = _detectTempoCurves(
        smoothBpms, barStarts, timeSigNum=4, regimeBarSet=set(), tempoChanges=tChanges,
    )
    assert all(not (c.curveType == "accel" and c.startMeasure == 2) for c in curves)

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
    """R11 + R14: MixerSolution scales multi-instrument dynamics; regimeBoundariesSec injects tempo breakpoints."""
    mixerDyns = {"violin_1": "ff", "cello": "pp"}
    assert _resolveNoteDynamicWithMixer("mf", "violin_1", isMultiInst=True, mixerDynamics=mixerDyns) == "f"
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
    assert 12 in suddenBeats and 3 in suddenBars
