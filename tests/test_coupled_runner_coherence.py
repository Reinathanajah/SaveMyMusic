from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import engine.coupled.CoupledGraphRunner as runner_mod
from engine.Config import CalibrationConfig, ConductorConfig, DNAUniverseConfig, EngineConfig, SynthesisConfig, loadPreset
from engine.coupled.CoupledGraphRunner import (
    TWELVE_WAVE_SPECS,
    WaveSpec,
    _runWave7HybridRopetree,
    runCoupled12WaveGraph,
    validateTwelveWaveDag,
)
from engine.coupled.StateTensor import StateTensor
from engine.Schema import CandidateNoteGraph, FormMarkerEvent, MixerSolution, NoteEvent, OctaveShiftEvent, StructureMap


def _makeStructure(src: Path, sr: int = 44100) -> StructureMap:
    return StructureMap(
        sourcePath=src,
        durationSec=6.0,
        sampleRate=sr,
        globalTempoBpm=120.0,
        globalTimeSigNum=4,
        globalTimeSigDen=4,
        globalKeyTonic="C",
        globalKeyMode="major",
        beatTimesSec=[0.5 * i for i in range(12)],
        segments=[],
    )


def _makeGraph(notes: list[NoteEvent]) -> CandidateNoteGraph:
    return CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=6.0,
        beatTimesSec=[0.5 * i for i in range(12)],
        notes=notes,
    )


def test_fx10_3_validate_twelve_wave_dag_war_and_unregistered_read() -> None:
    """[FX10.3] validateTwelveWaveDag must detect WAR hazards and reject unregistered read slots while keeping 11-wave 15/9/8 intact."""
    clean = validateTwelveWaveDag(TWELVE_WAVE_SPECS)
    assert clean.waves == 11
    assert (clean.globalCount, clean.perLineCount, clean.hybridCount) == (15, 9, 8)
    assert (clean.rawHazards, clean.warHazards, clean.wawHazards) == (0, 0, 0)

    # WAR hazard: Wave 2 reads 'audioMeta', then Wave 3 writes 'audioMeta' after Wave 2's read.
    warSpecs = list(TWELVE_WAVE_SPECS)
    warSpecs[2] = WaveSpec(
        3, warSpecs[2].name, warSpecs[2].features, warSpecs[2].readsSlots,
        warSpecs[2].writesSlots + ("audioMeta",), warSpecs[2].channels,
    )
    warSummary = validateTwelveWaveDag(tuple(warSpecs))
    assert warSummary.warHazards >= 1

    # Unregistered slot in readsSlots must fail loud with KeyError (not silently count as RAW).
    badReadSpecs = list(TWELVE_WAVE_SPECS)
    badReadSpecs[1] = WaveSpec(
        2, badReadSpecs[1].name, badReadSpecs[1].features,
        badReadSpecs[1].readsSlots + ("typoUnregisteredSlot",),
        badReadSpecs[1].writesSlots, badReadSpecs[1].channels,
    )
    with pytest.raises(KeyError, match="unregistered"):
        validateTwelveWaveDag(tuple(badReadSpecs))


def test_fx10_2_wave7_respects_enable_dp_quantizer_and_isolates_ms4_specs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[FX10.2] _runWave7HybridRopetree must honor cfg.conductor.enableDpQuantizer and isolate StateTensor ropeResidualOverrides from caller dict mutation."""
    quantizerCalled = {"count": 0}

    def _spyQuantize(graph: CandidateNoteGraph, cfg: Any = None) -> tuple[CandidateNoteGraph, dict[int, str]]:
        quantizerCalled["count"] += 1
        return graph, {}

    def _fakeHybridLoop(**kwargs: Any) -> tuple[CandidateNoteGraph, list[Any], SimpleNamespace]:
        outSpecs = kwargs["outMs4Spectrograms"]
        outSpecs["vSynDry"] = np.ones((8, 4), dtype=np.float32)
        outSpecs["vSynWet"] = np.ones((8, 4), dtype=np.float32)
        return kwargs["graph"], [], SimpleNamespace(meanSliceResidualAfter=0.1, musesoundsRendersExecuted=1)

    monkeypatch.setattr(runner_mod, "quantizeGraphDp", _spyQuantize)
    monkeypatch.setattr(runner_mod, "runHybridRopetreeDnaLoop", _fakeHybridLoop)

    preset = loadPreset("solo_piano")
    cfg = EngineConfig(
        preset="solo_piano",
        synthesis=SynthesisConfig(renderDirtySlices=True),
        conductor=ConductorConfig(enableDpQuantizer=False),
    )
    graph = _makeGraph([NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80)])

    with StateTensor.openRun("fx10_w7", scratchRoot=tmp_path) as z:
        _, _, _, _, ms4Specs = _runWave7HybridRopetree(
            stateTensor=z,
            graph=graph,
            isNeuralMode=True,
            audio=np.zeros(44100, dtype=np.float32),
            sr=44100,
            preset=preset,
            store=SimpleNamespace(),  # type: ignore[arg-type]
            prior=SimpleNamespace(),  # type: ignore[arg-type]
            hallProf=SimpleNamespace(rt60Sec=0.2),
            cfg=cfg,
            effectiveRunId="fx10_w7",
            codecProfile="none",
            hotDb=None,
            residualBars=[],
            meanSliceRes=None,
            itersDone=0,
        )
        # Must NOT have called quantizeGraphDp when enableDpQuantizer=False!
        assert quantizerCalled["count"] == 0
        # Mutating returned ms4Specs must NOT mutate StateTensor.slots["ropeResidualOverrides"]!
        ms4Specs["injected"] = np.zeros((1,), dtype=np.float32)
        assert "injected" not in z.slots["ropeResidualOverrides"]


def test_fx10_1_2_3_runner_refreshes_post_wave8_artifacts_syncs_dna_codec_guards_mkdir_and_closes_stores(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[FX10.1/2/3] Runner must: guard inputAudio before mkdir, sync codecProfile into runDnaBridgeStage, refresh form/octaveShifts/notesPerInstrument/motifGraph after Wave 8, and close SQLite stores."""
    # (e1) Missing inputAudio must raise FileNotFoundError WITHOUT creating outDir.
    outMissing = tmp_path / "never_created_out"
    with pytest.raises(FileNotFoundError):
        runCoupled12WaveGraph(
            inputAudio=tmp_path / "missing_audio.wav",
            outDir=outMissing,
            cfg=EngineConfig(preset="solo_piano"),
            exportMscz=False,
            autoCalibrate=False,
        )
    assert not outMissing.exists()

    # Now wire lightweight stubs to inspect Wave 4 -> Wave 6 (DNA codec) -> Wave 8 (note mutation) -> Wave 11 (refresh) -> cleanup.
    srcAudio = tmp_path / "live_test.wav"
    srcAudio.write_bytes(b"stub-wav")
    outDir = tmp_path / "coupled_out"

    seen: dict[str, Any] = {
        "detailClosed": False,
        "dnaStoreClosed": False,
        "formCalls": 0,
        "dnaCodec": None,
        "finalTrackA": None,
        "finalMotifGraph": None,
        "codecBwHz": None,
    }

    class _StubDetailStore:
        def __init__(self, dbPath: Path) -> None:
            self.dbPath = dbPath

        def loadMultiDynamicBasis(self, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(layers={})

        def close(self) -> None:
            seen["detailClosed"] = True

    class _StubDnaStore:
        def close(self) -> None:
            seen["dnaStoreClosed"] = True

    wave4Notes = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80)]
    wave8Notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=88 + (i % 5), onsetSec=0.5 + 0.25 * i, offsetSec=0.72 + 0.25 * i, velocity=92)
        for i in range(10)
    ]

    def _fakeFormAnalyzer(graph: CandidateNoteGraph, preset: Any, stateTensor: Any = None) -> tuple[list[FormMarkerEvent], list[OctaveShiftEvent]]:
        seen["formCalls"] += 1
        hasHighNotes = any(n.midiPitch >= 88 for n in graph.notes)
        shifts = [OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=0.5, endSec=3.0)] if hasHighNotes else []
        markers = [FormMarkerEvent(markerType="final_barline", measureNumber=2 if hasHighNotes else 1)]
        return markers, shifts

    def _fakeDnaStage(**kwargs: Any) -> SimpleNamespace:
        cfgPassed = kwargs["cfg"]
        seen["dnaCodec"] = cfgPassed.dna.codecProfile
        return SimpleNamespace(
            graph=kwargs["graph"],
            prior=kwargs["prior"],
            songDna=None,
            universeStore=_StubDnaStore(),
            dnaNormBefore=None,
        )

    def _fakeEigenStage(**kwargs: Any) -> SimpleNamespace:
        mutated = kwargs["graph"].model_copy(update={"notes": wave8Notes})
        return SimpleNamespace(
            graph=mutated,
            hotDb=kwargs["hotDb"],
            sphereProf=kwargs["sphereProf"],
            eigenReport=None,
        )

    def _fakeFinalize(**kwargs: Any) -> SimpleNamespace:
        seen["finalTrackA"] = kwargs["trackAPreQuant"]
        seen["finalMotifGraph"] = kwargs["motifGraph"]
        seen["codecBwHz"] = kwargs["stateTensor"].codecBandwidthHz
        xmlPath = outDir / "LiveTestRecovered.musicxml"
        xmlPath.write_text("<score-partwise/>", encoding="utf-8")
        return SimpleNamespace(
            graphA=kwargs["trackAPreQuant"],
            xmlPathA=xmlPath,
            msczPathA=None,
            rmsIters=0,
            urtextXmlPath=None,
            urtextMsczPath=None,
            urtextDiffPath=None,
            urtextEditsApplied=0,
            urtextNoteCount=0,
        )

    monkeypatch.setattr(runner_mod, "DeTailStore", _StubDetailStore)
    monkeypatch.setattr(runner_mod, "resolveEffectiveCodecProfile", lambda src, req: "social_lossy_mix")
    monkeypatch.setattr(runner_mod, "ensureCalibrationTemplates", lambda *a, **k: "mf@social_lossy_mix")
    monkeypatch.setattr(runner_mod, "decodeAudio", lambda *a, **k: (np.zeros(8000, dtype=np.float32), 16000))
    monkeypatch.setattr(runner_mod, "estimateHallAcoustics", lambda *a, **k: SimpleNamespace(rt60Sec=0.2, tuningCents=0.0))
    monkeypatch.setattr(runner_mod, "buildHotSpectralDb", lambda *a, **k: None)
    monkeypatch.setattr(runner_mod, "analyzeStructure", lambda *a, **k: _makeStructure(srcAudio, sr=16000))
    monkeypatch.setattr(
        runner_mod,
        "computeRoutingPlan",
        lambda *a, **k: SimpleNamespace(
            primaryArchetype="hammered_plucked_poly",
            enableLsqMultitrackMixer=False,
            enablePedalDemudder=False,
            enableRtreeCircle2FamilyPromotion=False,
            model_dump=lambda: {"primary_archetype": "hammered_plucked_poly"},
        ),
    )
    monkeypatch.setattr(runner_mod.OrchestrationPrior, "loadFromSqlite", classmethod(lambda cls, *a, **k: SimpleNamespace()))
    monkeypatch.setattr(
        runner_mod,
        "runFrontendStage",
        lambda **k: SimpleNamespace(
            graph=_makeGraph(wave4Notes),
            refinedNotes=wave4Notes,
            structure=k["structure"],
            latestBarsByMeasure={},
            soloPianoMode=False,
            neuralOrchMode=False,
            frontendMode="calibrated_cqt_nmf",
            itersDone=1,
            meanSliceRes=0.1,
        ),
    )
    monkeypatch.setattr(runner_mod, "applyArticulationFsm", lambda **k: list(k["notes"]))
    monkeypatch.setattr(
        runner_mod,
        "solveDynamicsAndMixer",
        lambda **k: (k["graph"], MixerSolution()),
    )
    monkeypatch.setattr(runner_mod, "analyzeMusicalForm", _fakeFormAnalyzer)
    monkeypatch.setattr(runner_mod, "runGlobalController", lambda **k: (k["graph"], SimpleNamespace(), None))
    monkeypatch.setattr(runner_mod, "runConductorPass", lambda **k: (k["graph"], None))
    monkeypatch.setattr(runner_mod, "runDnaBridgeStage", _fakeDnaStage)
    monkeypatch.setattr(runner_mod, "runEigenAndDnaJudgeStage", _fakeEigenStage)
    monkeypatch.setattr(runner_mod, "finalizeAndExportDualTracks", _fakeFinalize)
    monkeypatch.setattr(runner_mod, "exportOptionalHeatmap", lambda **k: (None, None))
    monkeypatch.setattr(runner_mod, "assembleRecoveryResult", lambda **k: SimpleNamespace(ok=True))

    cfg = EngineConfig(
        preset="solo_piano",
        calibration=CalibrationConfig(youtubeCodec="none"),
        dna=DNAUniverseConfig(codecProfile="none"),
    )
    res = runCoupled12WaveGraph(
        inputAudio=srcAudio,
        outDir=outDir,
        cfg=cfg,
        exportMscz=False,
        autoCalibrate=False,
    )
    assert res.ok is True
    # (b) Resolved codecProfile ('social_lossy_mix') must sync into runDnaBridgeStage AND codecBandwidthHz <= Nyquist (8000 Hz at 16 kHz!).
    assert seen["dnaCodec"] == "social_lossy_mix"
    assert seen["codecBwHz"] <= 8000.0
    # (c) Wave 11 must receive refreshed artifacts reflecting Wave 8's 10 high notes (NOT stale Wave 4's 1 note!).
    finalTrackA = seen["finalTrackA"]
    assert finalTrackA.notesPerInstrument["piano_rh"] == 10
    assert len(finalTrackA.octaveShifts) == 1 and finalTrackA.octaveShifts[0].shiftType == "8va"
    assert finalTrackA.formMarkers[0].measureNumber == 2
    assert seen["finalMotifGraph"] is not None
    # (e2) Both DeTailStore and DNAUniverseStore must be closed cleanly.
    assert seen["detailClosed"] is True
    assert seen["dnaStoreClosed"] is True


def test_rf16_r2_17_r2_18_r2_19_motif_ledger_refresh_ssot_bars_codec_bw_cqtcfg_and_readslot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[RF16 / R2-17..R2-19] Refresh barFeats16/ssm + SSOT barBounds in MotifGraph, per-codec bandwidth, Wave 4 graph.notes, cqtCfg, and readSlot()."""
    from engine.coupled.CoupledGraphRunner import (
        _capturePipelineBusBaseline,
        _refreshPostRefinementArtifacts,
        _resolveCodecBandwidthHz,
        _runWave4ArticulationMixerForm,
    )
    from engine.coupled.StateTensor import BeatClockLedger, MotifLedger

    # R2-18a: Per-profile codec bandwidth cutoffs derived from CodecProfile._CODEC_CURVE_PARAMS (not hardcoded 16000)
    assert _resolveCodecBandwidthHz(44100, "tiktok_aac96") == pytest.approx(11500.0)
    assert _resolveCodecBandwidthHz(44100, "repost_mp3_128") == pytest.approx(12800.0)
    assert _resolveCodecBandwidthHz(44100, "social_lossy_mix") == pytest.approx(13500.0)
    assert _resolveCodecBandwidthHz(44100, "youtube_aac128") == pytest.approx(14000.0)
    assert _resolveCodecBandwidthHz(44100, "youtube_opus128") == pytest.approx(15000.0)
    assert _resolveCodecBandwidthHz(44100, "none") == pytest.approx(22050.0)

    # R2-17: _refreshPostRefinementArtifacts updates barFeats16 & ssm AND uses SSOT barBounds for MotifGraph
    preset = loadPreset("solo_piano")
    staleFeats = np.zeros((1, 16), dtype=np.float32)
    staleSsm = np.zeros((1, 1), dtype=np.float32)
    notesW8 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.10, offsetSec=0.45, velocity=80),  # Bar 1 pickup [0..0.5]
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.60, offsetSec=1.20, velocity=85),  # Bar 2 [0.5..2.5]
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=2.60, offsetSec=3.20, velocity=90),  # Bar 3 [2.5..4.5]
    ]
    gW8 = _makeGraph(notesW8)
    with StateTensor.openRun("rf16_motif", scratchRoot=tmp_path) as z:
        z.beatClock = BeatClockLedger(barBounds=[(1, 0.0, 0.5), (2, 0.5, 2.5), (3, 2.5, 4.5)])
        z.motifLedger = MotifLedger(barFeats16=staleFeats, ssm=staleSsm, motifGraph=None)
        _, motifGraph = _refreshPostRefinementArtifacts(gW8, preset, z)
        assert z.motifLedger.barFeats16 is not staleFeats and z.motifLedger.barFeats16.shape == (3, 16)
        assert z.motifLedger.ssm is not staleSsm and z.motifLedger.ssm.shape == (3, 3)
        assert float(np.sum(np.abs(z.motifLedger.barFeats16))) > 0.0
        # Under SSOT barBounds [(1, 0..0.5), (2, 0.5..2.5), (3, 2.5..4.5)], Bar 1..3 each have 1 note!
        assert motifGraph.nMeasures == 3
        assert [int(c) for c in motifGraph.nodeNoteCount] == [1, 1, 1], f"SSOT barBounds ignored: {motifGraph.nodeNoteCount}"

    # R2-18b: Wave 4 passes graph.notes (not stale fe.refinedNotes) to applyArticulationFsm
    seenArtNotes: list[int] = []
    monkeypatch.setattr(runner_mod, "applyArticulationFsm", lambda **k: (seenArtNotes.extend(n.midiPitch for n in k["notes"]) or list(k["notes"])))
    monkeypatch.setattr(runner_mod, "solveDynamicsAndMixer", lambda **k: (k["graph"], MixerSolution()))
    monkeypatch.setattr(runner_mod, "analyzeMusicalForm", lambda **k: ([], []))
    monkeypatch.setattr(runner_mod, "runGlobalController", lambda **k: (k["graph"], SimpleNamespace(), None))
    gWave4 = _makeGraph([NoteEvent(instrumentId="piano_rh", midiPitch=77, onsetSec=0.0, offsetSec=0.5, velocity=80)])
    staleFe = SimpleNamespace(
        refinedNotes=[NoteEvent(instrumentId="piano_rh", midiPitch=48, onsetSec=0.0, offsetSec=0.5, velocity=80)],
        latestBarsByMeasure={}, soloPianoMode=False,
    )
    with StateTensor.openRun("rf16_w4", scratchRoot=tmp_path) as z4:
        z4.commitSlot("audioMeta", "Pipeline.ingress", {"sr": 44100})
        z4.commitSlot("hotSpectralDb", "HotSpectralDB", None)
        z4.commitSlot("routingPlan", "RoutingPolicy", SimpleNamespace(enableLsqMultitrackMixer=False, enablePedalDemudder=False, model_dump=lambda: {}))
        z4.commitSlot("beatClockLedger", "BeatTracker", BeatClockLedger())
        z4.commitSlot("busBaseline", "DualClockBus", {})
        _runWave4ArticulationMixerForm(
            z4, gWave4, staleFe, _makeStructure(tmp_path / "a.wav"), None,
            np.zeros(44100, dtype=np.float32), preset, SimpleNamespace(),  # type: ignore[arg-type]
            SimpleNamespace(rt60Sec=0.2), z4.slots["routingPlan"], EngineConfig(preset="solo_piano"), "mf",
        )
        assert seenArtNotes == [77], f"Wave 4 used stale fe.refinedNotes instead of graph.notes: {seenArtNotes}"
        assert "routingPlan" in z4._readSlots, "Wave 4 did not exercise stateTensor.readSlot()"

    # R2-19 + R6-03: _capturePipelineBusBaseline forwards cqtCfg to loadMultiDynamicBasis and loadCodecWeights
    seenCqt: dict[str, Any] = {}

    class _SpyStore:
        def loadMultiDynamicBasis(self, **kwargs: Any) -> SimpleNamespace:
            seenCqt["basisCqt"] = kwargs.get("cqtCfg")
            return SimpleNamespace(layers={"mf": True})

        def loadCodecWeights(self, presetName: str, codecProfile: str, cqtCfg: Any = None) -> None:
            seenCqt["codecCqt"] = cqtCfg
            return None

    monkeypatch.setattr(runner_mod, "runDualClockBus", lambda **k: None)
    cfg = EngineConfig(preset="solo_piano")
    with StateTensor.openRun("rf16_cqtcfg", scratchRoot=tmp_path) as z3:
        z3.commitSlot("hotSpectralDb", "HotSpectralDB", SimpleNamespace(vCqt=np.ones((264, 10))))
        _capturePipelineBusBaseline(
            z3, gWave4, _makeStructure(tmp_path / "a.wav"), z3.slots["hotSpectralDb"],
            preset, _SpyStore(), SimpleNamespace(rt60Sec=0.2), cfg, "none",  # type: ignore[arg-type]
        )
        assert seenCqt.get("basisCqt") is cfg.cqt
        assert seenCqt.get("codecCqt") is cfg.cqt
        assert "hotSpectralDb" in z3._readSlots


def test_rf3_07_capture_bus_baseline_guards_uncalibrated_detail_store(tmp_path: Path) -> None:
    """[RF3-07] _capturePipelineBusBaseline gracefully commits empty busBaseline when DeTailStore has no calibration templates."""
    from engine.calibration.DeTailStore import DeTailStore
    from engine.coupled.CoupledGraphRunner import _capturePipelineBusBaseline

    preset = loadPreset("solo_piano")
    cfg = EngineConfig(preset="solo_piano")
    graph = _makeGraph([NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80)])
    struct = _makeStructure(tmp_path / "uncal.wav")

    store = DeTailStore(":memory:")
    try:
        with StateTensor.openRun("rf3_07_uncal", scratchRoot=tmp_path) as z:
            fakeHotDb = SimpleNamespace(vCqt=np.ones((264, 16), dtype=np.float64))
            z.commitSlot("hotSpectralDb", "HotSpectralDB", fakeHotDb)
            _capturePipelineBusBaseline(
                z, graph, struct, fakeHotDb, preset, store,  # type: ignore[arg-type]
                SimpleNamespace(rt60Sec=0.2), cfg, "none",
            )
            assert z.slots["busBaseline"] == {}
    finally:
        store.close()
