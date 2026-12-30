"""Coherence and lifecycle tests for lean `CoupledGraphRunner`."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import engine.coupled.CoupledGraphRunner as runner_mod
from engine.Config import EngineConfig
from engine.coupled.CoupledGraphRunner import _buildBarBounds, runCoupled12WaveGraph
from engine.ingress.CodecProfile import codecBandwidthCeilingHz
from engine.Schema import CandidateNoteGraph, NoteEvent, StructureMap


def _makeStructure(src: Path, sr: int = 44100) -> StructureMap:
    return StructureMap(
        sourcePath=src, durationSec=6.0, sampleRate=sr, globalTempoBpm=120.0,
        globalTimeSigNum=4, globalTimeSigDen=4, globalKeyTonic="C", globalKeyMode="major",
        beatTimesSec=[0.5 * i for i in range(12)], segments=[],
    )


def _makeGraph(notes: list[NoteEvent]) -> CandidateNoteGraph:
    return CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=6.0, beatTimesSec=[0.5 * i for i in range(12)], notes=notes,
    )


def test_bar_bounds_and_codec_bandwidth_helpers() -> None:
    lentoBeats = [1.5 * i for i in range(12)]
    sLento = StructureMap(
        sourcePath=Path("lento.wav"), durationSec=18.0, sampleRate=44100, globalTempoBpm=40.0,
        globalTimeSigNum=4, globalTimeSigDen=4, beatTimesSec=lentoBeats, downbeatBeatIndices=[0, 4, 8], segments=[],
    )
    bLento = _buildBarBounds(sLento, durationSec=18.0)
    assert len(bLento) == 3
    assert bLento[-1][1] == pytest.approx(12.0, abs=1e-3)
    assert bLento[-1][2] == pytest.approx(18.0, abs=1e-3)

    s68 = StructureMap(
        sourcePath=Path("68.wav"), durationSec=6.0, sampleRate=44100, globalTempoBpm=120.0,
        globalTimeSigNum=6, globalTimeSigDen=8, beatTimesSec=[0.75 * i for i in range(8)], segments=[],
    )
    b68 = _buildBarBounds(s68, durationSec=6.0)
    assert len(b68) == 4 and b68[0][2] == pytest.approx(1.5, abs=1e-3)

    assert codecBandwidthCeilingHz("tiktok_aac96", 44100) == pytest.approx(11500.0)
    assert codecBandwidthCeilingHz("youtube_opus128", 44100) == pytest.approx(15000.0)
    assert codecBandwidthCeilingHz("none", 44100) == pytest.approx(22050.0)
    assert codecBandwidthCeilingHz("youtube_opus128", 16000) == pytest.approx(8000.0)


def test_runner_guards_input_before_mkdir_and_executes_cleanly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    outMissing = tmp_path / "never_created_out"
    with pytest.raises(FileNotFoundError):
        runCoupled12WaveGraph(
            inputAudio=tmp_path / "missing_audio.wav", outDir=outMissing,
            cfg=EngineConfig(preset="solo_piano"), exportMscz=False,
        )
    assert not outMissing.exists()

    srcAudio = tmp_path / "live_test.wav"
    srcAudio.write_bytes(b"stub-wav")
    outDir = tmp_path / "coupled_out"

    notes = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80)]
    monkeypatch.setattr(runner_mod, "resolveEffectiveCodecProfile", lambda src, req: "social_lossy_mix")
    monkeypatch.setattr(runner_mod, "decodeAudio", lambda *a, **k: (np.zeros(8000, dtype=np.float32), 16000))
    monkeypatch.setattr(runner_mod, "estimateHallAcoustics", lambda *a, **k: SimpleNamespace(rt60Sec=0.2, tuningCents=0.0, referenceA4Hz=440.0))
    monkeypatch.setattr(runner_mod, "buildHotSpectralDb", lambda *a, **k: None)
    monkeypatch.setattr(runner_mod, "analyzeStructure", lambda *a, **k: _makeStructure(srcAudio, sr=16000))
    monkeypatch.setattr(
        runner_mod, "computeRoutingPlan",
        lambda *a, **k: SimpleNamespace(
            primaryArchetype="hammered_plucked_poly", pitchFrontend="transkun_piano",
            enableRtreeCircle2FamilyPromotion=False,
            model_dump=lambda: {"primary_archetype": "hammered_plucked_poly"},
        ),
    )
    monkeypatch.setattr(runner_mod.OrchestrationPrior, "loadFromSqlite", classmethod(lambda cls, *a, **k: SimpleNamespace()))
    monkeypatch.setattr(
        runner_mod, "runFrontendStage",
        lambda **k: SimpleNamespace(
            graph=_makeGraph(notes), structure=k["structure"], soloPianoMode=True,
            neuralOrchMode=False, frontendMode="neural_piano_transkun",
        ),
    )
    monkeypatch.setattr(runner_mod, "applyArticulationFsm", lambda **k: list(k["notes"]))
    monkeypatch.setattr(runner_mod, "promoteHigherOrderOrnaments", lambda **k: (k["graph"], []))
    monkeypatch.setattr(runner_mod, "runGlobalController", lambda **k: (k["graph"], SimpleNamespace(model_dump=lambda: {})))
    monkeypatch.setattr(runner_mod, "runConductorPass", lambda **k: (k["graph"], None))
    monkeypatch.setattr(runner_mod, "quantizeGraphDp", lambda **k: (k["graph"], {}))

    def _fakeExport(**kwargs):
        outXml = kwargs["outMusicxml"]
        outXml.write_text("<score-partwise/>", encoding="utf-8")
        return outXml, None

    monkeypatch.setattr(runner_mod, "exportCandidateGraph", _fakeExport)
    res = runCoupled12WaveGraph(
        inputAudio=srcAudio, outDir=outDir, cfg=EngineConfig(preset="solo_piano"), exportMscz=False,
    )
    assert res.musicxmlPath.exists()
    assert res.noteCount == 1
