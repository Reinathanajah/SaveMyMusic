"""Contract tests for lean `engine.PipelineFrontend` (Solo Piano, Orchestra/Cello, Concerto unisons, Beat/Key sync)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import engine.PipelineFrontend as fe_mod
from engine.conductor.RoutingPolicy import FeatureRoutingPlan
from engine.Config import EngineConfig, loadPreset
from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.ingress.HallReverb import HallAcousticProfile
from engine.PipelineFrontend import (
    _mergeConcertoGraphs,
    _runNeuralFrontend,
    _syncNeuralBeatsAndKeys,
    computeRoutingPlan,
    runFrontendStage,
)
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent, SegmentStructure, StructureMap


def _makeHall(tuningBins: float = 0.0, rt60Sec: float = 0.25) -> HallAcousticProfile:
    return HallAcousticProfile(
        rt60Sec=rt60Sec, referenceA4Hz=444.0 if abs(tuningBins) > 0.05 else 440.0,
        tuningBins=tuningBins, tuningCents=tuningBins * (100.0 / 3.0),
    )


def _makeStructureWithSegment(durationSec: float = 12.0, leadInSec: float = 0.0) -> StructureMap:
    return StructureMap(
        sourcePath=Path("concert.wav"), durationSec=durationSec, sampleRate=44100,
        globalTempoBpm=100.0, globalTimeSigNum=4, globalTimeSigDen=4,
        globalKeyTonic="C", globalKeyMode="major", globalKeyFifths=0, globalKeyConfidence=0.5,
        leadInSec=leadInSec, beatTimesSec=[0.6 * i for i in range(10)],
        segments=[SegmentStructure(segmentIndex=0, startSec=0.0, endSec=durationSec, tempoBpm=100.0, beatTimesSec=[0.6 * i for i in range(10)])],
    )


def test_run_frontend_stage_forwards_transkun_and_yourmt3_adapter_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pAdapter = tmp_path / "transkun_lora.pt"
    pAdapter.write_bytes(b"stub")
    seenPiano: dict[str, Any] = {}

    def _spyNeural(**k: Any) -> tuple[CandidateNoteGraph, StructureMap, str]:
        seenPiano["adapterPath"] = k.get("adapterPath")
        g = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, durationSec=4.0, notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5)])
        return g, k["structure"], "neural_piano_transkun"

    monkeypatch.setattr(fe_mod, "_runNeuralFrontend", _spyNeural)
    out = runFrontendStage(
        audio=np.zeros(44100 * 4, dtype=np.float32), sr=44100, structure=_makeStructureWithSegment(4.0),
        preset=loadPreset("solo_piano"), prior=SimpleNamespace(),  # type: ignore[arg-type]
        hallProf=_makeHall(),
        routingPlan=FeatureRoutingPlan(presetName="solo_piano", ensembleTier="tier_1b_solo_polyphonic", presetInstrumentCount=2, logicalPlayerCount=1, primaryArchetype="hammered_plucked_poly", pitchFrontend="transkun_piano"),
        cfg=EngineConfig(preset="solo_piano", transkunAdapterPath=pAdapter),
    )
    assert out.soloPianoMode is True and seenPiano["adapterPath"] == pAdapter

    monkeypatch.undo()
    oAdapter = tmp_path / "yourmt3_lora.pt"
    oAdapter.write_bytes(b"stub")
    seenOrch: dict[str, Any] = {}

    def _spyOrch(**k: Any) -> CandidateNoteGraph:
        seenOrch["adapterPath"] = k.get("adapterPath")
        return CandidateNoteGraph(presetName="solo_cello", tempoBpm=100.0, durationSec=20.0, notes=[NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.2, offsetSec=0.8)])

    monkeypatch.setattr(fe_mod, "hasAvailableYourmt3Ckpt", lambda explicit=None: True)
    monkeypatch.setattr(fe_mod, "transcribeOrchestraNeural", _spyOrch)
    monkeypatch.setattr(fe_mod, "_syncNeuralBeatsAndKeys", lambda **k: (k["graph"], k["structure"]))
    celloPreset = loadPreset("solo_cello")
    outCello = runFrontendStage(
        audio=np.zeros(44100 * 2, dtype=np.float32), sr=44100, structure=_makeStructureWithSegment(20.0),
        preset=celloPreset, prior=SimpleNamespace(),  # type: ignore[arg-type]
        hallProf=_makeHall(),
        routingPlan=FeatureRoutingPlan(presetName="solo_cello", ensembleTier="tier_1a_solo_melodic", presetInstrumentCount=1, logicalPlayerCount=1, primaryArchetype="bowed_strings", pitchFrontend="yourmt3_orchestra"),
        cfg=EngineConfig(preset="solo_cello", yourmt3AdapterPath=oAdapter),
    )
    assert outCello.neuralOrchMode is True and seenOrch["adapterPath"] == oAdapter

    monkeypatch.setattr(fe_mod, "hasAvailableYourmt3Ckpt", lambda explicit=None: False)
    with pytest.raises(FileNotFoundError, match="YourMT3"):
        runFrontendStage(
            audio=np.zeros(44100 * 2, dtype=np.float32), sr=44100, structure=_makeStructureWithSegment(20.0),
            preset=celloPreset, prior=SimpleNamespace(),  # type: ignore[arg-type]
            hallProf=_makeHall(),
            routingPlan=FeatureRoutingPlan(presetName="solo_cello", ensembleTier="tier_1a_solo_melodic", presetInstrumentCount=1, logicalPlayerCount=1, primaryArchetype="bowed_strings", pitchFrontend="yourmt3_orchestra"),
            cfg=EngineConfig(preset="solo_cello"),
        )


def test_sync_neural_beats_trims_and_guards_zero_den(monkeypatch: pytest.MonkeyPatch) -> None:
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.20, offsetSec=0.68, velocity=82),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.70, offsetSec=1.50, velocity=84),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=2.00, offsetSec=3.50, velocity=86),
        NoteEvent(instrumentId="piano_rh", midiPitch=95, onsetSec=10.50, offsetSec=10.65, velocity=40),
    ]
    pedals = [
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.70, endSec=3.40),
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=9.80, endSec=11.00),
    ]
    graph = CandidateNoteGraph(presetName="solo_piano", tempoBpm=100.0, durationSec=12.0, notes=notes, notesPerInstrument={"piano_rh": 4, "piano_lh": 0}, pedals=pedals)
    fakeBeatRes = SimpleNamespace(
        globalTempoBpm=120.0, timeSigNum=3, timeSigDen=4, beatTimesSec=[0.70, 1.20, 1.70, 2.20, 2.70, 3.20],
        downbeatBeatIndices=[0, 3], tempoChanges=[], tempoCurves=[], regimeBoundariesSec=[],
    )
    monkeypatch.setattr(fe_mod, "_trimTailApplauseGlitches", lambda ns, strictGap=True: ns[:3])
    monkeypatch.setattr(fe_mod, "trackDynamicBeatsAndTempo", lambda **k: fakeBeatRes)
    monkeypatch.setattr(fe_mod, "detectKeyFromNotes", lambda ns: ("G", "major", 1, 0.85))
    monkeypatch.setattr(fe_mod, "detectLocalBarKeysViterbi", lambda **k: {1: (1, "major")})

    with StateTensor.openRun("fe_trim") as z:
        z.posteriors = [
            NotePosteriorRecord(64, 0.20, 0.68, 0.68, 0.68, 0.9, 0.9, 0.1, 1.0, 80.0),
            NotePosteriorRecord(67, 0.70, 1.50, 1.50, 1.50, 0.9, 0.9, 0.1, 1.0, 80.0),
            NotePosteriorRecord(95, 10.50, 10.65, 10.65, 10.65, 0.4, 0.4, 0.5, -0.5, 40.0),
        ]
        newGraph, newStruct = _syncNeuralBeatsAndKeys(graph, _makeStructureWithSegment(12.0), np.zeros(44100 * 12, dtype=np.float32), 44100, _makeHall(), stateTensor=z)
        assert newGraph.notesPerInstrument["piano_rh"] == 3
        assert len(newGraph.pedals) == 1 and newGraph.pedals[0].endSec <= 4.0
        assert len(z.posteriors) == 2
        assert newStruct.segments[0].keyTonic == "G" and newStruct.segments[0].timeSigNum == 3

    badBeatRes = SimpleNamespace(**{**fakeBeatRes.__dict__, "timeSigDen": 0})
    monkeypatch.setattr(fe_mod, "trackDynamicBeatsAndTempo", lambda **k: badBeatRes)
    with pytest.raises(ValueError, match="timeSigDen"):
        _syncNeuralBeatsAndKeys(graph, _makeStructureWithSegment(4.0), np.zeros(44100 * 4, dtype=np.float32), 44100, _makeHall())


def test_concerto_merge_preserves_orchestral_piano_unisons_and_cc_pedals(monkeypatch: pytest.MonkeyPatch) -> None:
    preset = loadPreset("chamber_strings")
    pGraph = CandidateNoteGraph(
        presetName="concerto", tempoBpm=120.0, durationSec=4.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.5, offsetSec=1.0)],
    )
    oGraph = CandidateNoteGraph(
        presetName="concerto", tempoBpm=120.0, durationSec=4.0,
        notes=[NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.5, offsetSec=1.0)],
    )
    pianoSpec = loadPreset("solo_piano").instruments[0]
    concPreset = preset.model_copy(update={"name": "concerto", "instruments": [pianoSpec, *preset.instruments]})
    merged = _mergeConcertoGraphs(pGraph, oGraph, concPreset)
    assert {(n.instrumentId, n.midiPitch) for n in merged.notes} == {("piano_rh", 72), ("violin", 72)}

    rawPedals = [
        SimpleNamespace(ccNumber=64, startSec=0.2, endSec=1.2, confidence=0.91, source="neural_piano"),
        SimpleNamespace(ccNumber=66, startSec=1.5, endSec=2.5, confidence=0.77, source="neural_piano"),
        SimpleNamespace(ccNumber=67, startSec=2.6, endSec=3.4, confidence=0.83, source="neural_piano"),
    ]
    baseG = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, durationSec=4.0, notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.2, offsetSec=3.6)])
    monkeypatch.setattr(fe_mod, "transcribeSoloPianoNeural", lambda **k: (baseG, rawPedals))
    monkeypatch.setattr(fe_mod, "sanitizeAcousticBleedAndEchoes", lambda **k: (k["graph"], None))
    monkeypatch.setattr(fe_mod, "_demudPedalsHarmonicHalfpedal", lambda peds, *a, **k: peds)
    monkeypatch.setattr(fe_mod, "_syncNeuralBeatsAndKeys", lambda **k: (k["graph"], k["structure"]))
    gOut, _, _ = _runNeuralFrontend(np.zeros(44100 * 4, dtype=np.float32), 44100, _makeStructureWithSegment(4.0), loadPreset("solo_piano"), _makeHall(), soloPianoMode=True)
    assert {p.ccNumber for p in gOut.pedals} == {64, 66, 67}


def test_rebuild_segment_windows_and_compute_routing_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    beats6 = [i * 0.75 for i in range(6)]
    assert [w.label for w in fe_mod._rebuildSegmentWindows(beats6, 6, 8)] == ["1/2", "2/2", "1/2", "2/2", "1/2"]
    assert [w.label for w in fe_mod._rebuildSegmentWindows(beats6, 4, 4)] == ["1/4", "2/4", "3/4", "4/4", "1/4"]

    seenRouting: dict[str, Any] = {}
    monkeypatch.setattr(fe_mod, "planFeatureRouting", lambda **k: (seenRouting.update(k) or SimpleNamespace(ok=True)))
    computeRoutingPlan(loadPreset("solo_piano"), np.zeros(44100, dtype=np.float32), 44100, EngineConfig(preset="solo_piano"), HallAcousticProfile(rt60Sec=0.3, referenceA4Hz=440.0, tuningBins=0.5, tuningCents=18.5), 4.0)
    assert seenRouting["tuningCents"] == pytest.approx(18.5)


def test_preset_scoped_yourmt3_adapter_prevents_cello_leak_into_orchestra(tmp_path: Path) -> None:
    celloLora = tmp_path / "cello_lora.safetensors"
    celloLora.write_bytes(b"stub")
    cfg = EngineConfig(preset="solo_cello", yourmt3AdaptersByPreset={"solo_cello": celloLora})
    assert cfg.resolveYourmt3Adapter("solo_cello") == celloLora
    assert cfg.resolveYourmt3Adapter("full_orchestra") is None
    assert cfg.resolveYourmt3Adapter("chamber_strings") is None
