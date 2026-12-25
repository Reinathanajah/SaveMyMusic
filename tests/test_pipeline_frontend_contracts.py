from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import engine.PipelineFrontend as fe_mod
from engine.conductor.RoutingPolicy import FeatureRoutingPlan
from engine.Config import CalibrationConfig, DNAUniverseConfig, EngineConfig, loadPreset
from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.ingress.HallReverb import HallAcousticProfile
from engine.PipelineFrontend import (
    _runNeuralFrontend,
    _runNmfRopetreeFrontend,
    _syncNeuralBeatsAndKeys,
    computeRoutingPlan,
    ensureCalibrationTemplates,
    runDnaBridgeStage,
    runFrontendStage,
)
from engine.Schema import (
    CandidateNoteGraph,
    NoteEvent,
    PedalEvent,
    SegmentStructure,
    StructureMap,
)


def _makeHall(tuningBins: float = 0.0, rt60Sec: float = 0.25) -> HallAcousticProfile:
    return HallAcousticProfile(
        rt60Sec=rt60Sec,
        referenceA4Hz=444.0 if abs(tuningBins) > 0.05 else 440.0,
        tuningBins=tuningBins,
        tuningCents=tuningBins * (100.0 / 3.0),
    )


def _makeStructureWithSegment(durationSec: float = 12.0, leadInSec: float = 0.0) -> StructureMap:
    return StructureMap(
        sourcePath=Path("concert.wav"),
        durationSec=durationSec,
        sampleRate=44100,
        globalTempoBpm=100.0,
        globalTimeSigNum=4,
        globalTimeSigDen=4,
        globalKeyTonic="C",
        globalKeyMode="major",
        globalKeyFifths=0,
        globalKeyConfidence=0.5,
        leadInSec=leadInSec,
        beatTimesSec=[0.6 * i for i in range(10)],
        segments=[
            SegmentStructure(
                segmentIndex=0,
                startSec=0.0,
                endSec=durationSec,
                tempoBpm=100.0,
                timeSigNum=4,
                timeSigDen=4,
                keyTonic="C",
                keyMode="major",
                keyFifths=0,
                keyConfidence=0.5,
                beatTimesSec=[0.6 * i for i in range(10)],
            )
        ],
    )


def test_fx11_1_run_frontend_stage_forwards_transkun_adapter_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[FX11.1] runFrontendStage must forward adapterPath=cfg.transkunAdapterPath to _runNeuralFrontend."""
    adapterFile = tmp_path / "custom_transkun_lora.pt"
    adapterFile.write_bytes(b"stub-adapter")
    captured: dict[str, Any] = {}

    def _spyNeuralFrontend(**kwargs: Any) -> tuple[CandidateNoteGraph, StructureMap, str]:
        captured["adapterPath"] = kwargs.get("adapterPath")
        g = CandidateNoteGraph(
            presetName="solo_piano",
            tempoBpm=120.0,
            timeSigNum=4,
            timeSigDen=4,
            durationSec=4.0,
            notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80)],
        )
        return g, kwargs["structure"], "neural_piano_transkun"

    monkeypatch.setattr(fe_mod, "_runNeuralFrontend", _spyNeuralFrontend)

    preset = loadPreset("solo_piano")
    cfg = EngineConfig(preset="solo_piano", transkunAdapterPath=adapterFile)
    routing = FeatureRoutingPlan(
        presetName="solo_piano",
        ensembleTier="tier_1b_solo_polyphonic",
        presetInstrumentCount=2,
        logicalPlayerCount=1,
        primaryArchetype="hammered_plucked_poly",
        pitchFrontend="transkun_piano",
    )
    out = runFrontendStage(
        audio=np.zeros(44100 * 4, dtype=np.float32),
        sr=44100,
        structure=_makeStructureWithSegment(4.0),
        preset=preset,
        store=SimpleNamespace(),  # type: ignore[arg-type]
        prior=SimpleNamespace(),  # type: ignore[arg-type]
        hallProf=_makeHall(),
        routingPlan=routing,
        cfg=cfg,
        codecProfile="none",
        effectiveDynKey="mf",
        effectiveRunId="fx11_adapter_test",
        seedNotes=None,
    )
    assert out.soloPianoMode is True
    assert captured["adapterPath"] == adapterFile


def test_fx11_2a_sync_neural_beats_trims_and_updates_segments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[FX11.2a] _syncNeuralBeatsAndKeys updates notesPerInstrument, trims tail pedals/posteriors, and syncs segments."""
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
    graph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=100.0, timeSigNum=4, timeSigDen=4,
        durationSec=12.0, notes=notes, notesPerInstrument={"piano_rh": 4, "piano_lh": 0}, pedals=pedals,
    )
    structure = _makeStructureWithSegment(durationSec=12.0, leadInSec=0.0)
    fakeBeatRes = SimpleNamespace(
        globalTempoBpm=120.0, timeSigNum=3, timeSigDen=4,
        beatTimesSec=[0.70, 1.20, 1.70, 2.20, 2.70, 3.20], downbeatBeatIndices=[0, 3],
        tempoChanges=[], tempoCurves=[], regimeBoundariesSec=[],
    )
    monkeypatch.setattr(fe_mod, "_trimTailApplauseGlitches", lambda ns, strictGap=True: ns[:3])
    monkeypatch.setattr(fe_mod, "trackDynamicBeatsAndTempo", lambda **k: fakeBeatRes)
    monkeypatch.setattr(fe_mod, "detectKeyFromNotes", lambda ns: ("G", "major", 1, 0.85))
    monkeypatch.setattr(fe_mod, "detectLocalBarKeysViterbi", lambda **k: {1: (1, "major")})

    with StateTensor.openRun("fx11_trim", scratchRoot=tmp_path) as z:
        z.posteriors = [
            NotePosteriorRecord(64, 0.20, 0.68, 0.68, 0.68, 0.9, 0.9, 0.1, 1.0, 80.0),
            NotePosteriorRecord(67, 0.70, 1.50, 1.50, 1.50, 0.9, 0.9, 0.1, 1.0, 80.0),
            NotePosteriorRecord(95, 10.50, 10.65, 10.65, 10.65, 0.4, 0.4, 0.5, -0.5, 40.0),
        ]
        newGraph, newStruct = _syncNeuralBeatsAndKeys(
            graph=graph, structure=structure, audio=np.zeros(44100 * 12, dtype=np.float32),
            sr=44100, soloPianoMode=True, hallProf=_makeHall(), stateTensor=z,
        )
        assert newGraph.notesPerInstrument["piano_rh"] == 3
        assert len(newGraph.pedals) == 1 and newGraph.pedals[0].endSec <= 4.0
        assert len(z.posteriors) == 2 and all(p.onsetSec <= 4.0 for p in z.posteriors)
        assert newStruct.segments[0].tempoBpm == 120.0
        assert newStruct.segments[0].timeSigNum == 3 and newStruct.segments[0].timeSigDen == 4
        assert newStruct.segments[0].keyTonic == "G" and newStruct.segments[0].keyFifths == 1
        assert newGraph.leadInSec <= 0.20 and newStruct.leadInSec <= 0.20


def test_fx11_2b_sync_neural_beats_guards_zero_time_sig_den(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX11.2b] Zero timeSigDen must fail loud with ValueError (NEVER ZeroDivisionError)."""
    graph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=100.0, timeSigNum=4, timeSigDen=4, durationSec=4.0, notes=[],
    )
    badBeatRes = SimpleNamespace(
        globalTempoBpm=120.0, timeSigNum=4, timeSigDen=0,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5], downbeatBeatIndices=[0],
        tempoChanges=[], tempoCurves=[], regimeBoundariesSec=[],
    )
    monkeypatch.setattr(fe_mod, "trackDynamicBeatsAndTempo", lambda **k: badBeatRes)
    with pytest.raises(ValueError, match="timeSigDen"):
        _syncNeuralBeatsAndKeys(
            graph=graph, structure=_makeStructureWithSegment(4.0),
            audio=np.zeros(44100 * 4, dtype=np.float32), sr=44100, soloPianoMode=True, hallProf=_makeHall(),
        )


def test_fx11_3_nmf_ropetree_preserves_hall_tuning_compensation_and_warns_routing_fallback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """[FX11.3] _runNmfRopetreeFrontend must NOT invert/drop hallTuningBins when effSyn==0.0; silent routingPlan fallback must warn on stderr."""
    seen: dict[str, Any] = {}
    fakeHotCqt = np.ones((264, 50), dtype=np.float64)
    fakeHotDb = SimpleNamespace(vCqt=fakeHotCqt)

    class _StubStore:
        def loadSynTuningBins(self, presetName: str) -> float:
            return 0.0  # Standard A4=440 Hz MS4 calibration!

    baseGraph = CandidateNoteGraph(
        presetName="chamber_strings",
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=4.0,
        notes=[NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0, offsetSec=1.0, velocity=80)],
    )

    def _spyNmf(**kwargs: Any) -> CandidateNoteGraph:
        seen["nmfVObs"] = kwargs["vObsPrecomputed"]
        return baseGraph

    def _spyDirtyEval(**kwargs: Any) -> tuple[dict[int, float], list[Any]]:
        seen["obsTuningBins"] = kwargs["obsTuningBins"]
        seen["synTuningBins"] = kwargs["synTuningBins"]
        return {0: 0.1}, []

    class _StubTree:
        def allSlices(self) -> list[Any]:
            return [SimpleNamespace(sliceIndex=0, cqtResidual=0.1)]

        def flattenNotes(self) -> list[NoteEvent]:
            return list(baseGraph.notes)

    def _spyLoop(**kwargs: Any) -> tuple[_StubTree, int, list[Any]]:
        seen["loopVObs"] = kwargs["vObsPrecomputed"]
        kwargs["residualEvalFn"]([SimpleNamespace(sliceIndex=0)])
        return _StubTree(), 1, []

    monkeypatch.setattr(fe_mod, "transcribeAudioNmf", _spyNmf)
    monkeypatch.setattr(fe_mod, "partitionGraphIntoRopeTree", lambda **k: _StubTree())
    monkeypatch.setattr(fe_mod, "evaluateDirtySlicesMusescore", _spyDirtyEval)
    monkeypatch.setattr(fe_mod, "runAdaptiveRefinementLoop", _spyLoop)

    preset = loadPreset("chamber_strings")
    cfg = EngineConfig(preset="chamber_strings")
    hallBins = 0.47  # Concert pitch A4 = 444 Hz (~+16 cents = +0.47 CQT bins at 36 BPO)

    _runNmfRopetreeFrontend(
        audio=np.zeros(44100 * 4, dtype=np.float32),
        sr=44100,
        structure=_makeStructureWithSegment(4.0),
        preset=preset,
        store=_StubStore(),  # type: ignore[arg-type]
        prior=SimpleNamespace(),  # type: ignore[arg-type]
        cfg=cfg,
        codecProfile="none",
        effectiveDynKey="mf",
        effectiveRunId="fx11_tuning",
        seedNotes=None,
        hotDb=fakeHotDb,  # type: ignore[arg-type]
        hallTuningBins=hallBins,
    )

    # Must KEEP hotDb.vCqt (already tuning-compensated!) and forward obsTuningBins=hallBins even when effSyn==0.0!
    assert seen["nmfVObs"] is fakeHotCqt
    assert seen["loopVObs"] is fakeHotCqt
    assert seen["obsTuningBins"] == pytest.approx(hallBins)
    assert seen["synTuningBins"] == 0.0

    # Silent routingPlan override check: requesting yourmt3_orchestra on short 4s excerpt falls back to NMF WITH stderr warning.
    routingOrch = FeatureRoutingPlan(
        presetName="chamber_strings",
        ensembleTier="tier_2_chamber",
        presetInstrumentCount=4,
        logicalPlayerCount=4,
        primaryArchetype="bowed_strings",
        pitchFrontend="yourmt3_orchestra",
    )
    out = runFrontendStage(
        audio=np.zeros(44100 * 4, dtype=np.float32),
        sr=44100,
        structure=_makeStructureWithSegment(4.0),  # < 15s -> triggers fallback
        preset=preset,
        store=_StubStore(),  # type: ignore[arg-type]
        prior=SimpleNamespace(),  # type: ignore[arg-type]
        hallProf=_makeHall(tuningBins=hallBins),
        routingPlan=routingOrch,
        cfg=cfg,
        codecProfile="none",
        effectiveDynKey="mf",
        effectiveRunId="fx11_fallback",
        seedNotes=None,
        hotDb=fakeHotDb,  # type: ignore[arg-type]
    )
    assert out.frontendMode == "calibrated_cqt_nmf"
    assert "yourmt3_orchestra" in capsys.readouterr().err


def test_fx12_1_neural_frontend_preserves_cc66_sostenuto_provenance_and_s01_b1_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[FX12.1] _runNeuralFrontend must map CC64/66/67 faithfully, preserve confidence/source, and keep test_s01_b1 source contract."""
    src = inspect.getsource(_runNeuralFrontend)
    assert 'pedalType="una_corda"' in src
    assert 'instrumentId="piano_lh"' not in src

    rawPedals = [
        SimpleNamespace(ccNumber=64, startSec=0.2, endSec=1.2, confidence=0.91, source="hybrid_acoustic"),
        SimpleNamespace(ccNumber=66, startSec=1.5, endSec=2.5, confidence=0.77, source="neural_piano"),
        SimpleNamespace(ccNumber=67, startSec=2.6, endSec=3.4, confidence=0.83, source="hybrid_acoustic"),
    ]
    baseGraph = CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=4.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.2, offsetSec=3.6, velocity=80)],
    )
    monkeypatch.setattr(fe_mod, "transcribeSoloPianoNeural", lambda **k: (baseGraph, rawPedals))
    monkeypatch.setattr(fe_mod, "_syncNeuralBeatsAndKeys", lambda **k: (k["graph"], k["structure"]))

    graph, _, _ = _runNeuralFrontend(
        audio=np.zeros(44100 * 4, dtype=np.float32),
        sr=44100,
        structure=_makeStructureWithSegment(4.0),
        preset=loadPreset("solo_piano"),
        hallProf=_makeHall(),
        soloPianoMode=True,
        seedNotes=None,
    )
    byCc = {p.ccNumber: p for p in graph.pedals}
    assert set(byCc.keys()) == {64, 66, 67}
    assert byCc[64].pedalType == "sustain" and byCc[64].confidence == pytest.approx(0.91) and byCc[64].source == "hybrid_acoustic"
    assert byCc[66].pedalType == "sostenuto" and byCc[66].confidence == pytest.approx(0.77) and byCc[66].source == "neural_piano"
    assert byCc[67].pedalType == "una_corda" and byCc[67].confidence == pytest.approx(0.83) and byCc[67].source == "hybrid_acoustic"


def test_fx12_2_calibration_completeness_fallback_warning_and_dna_fail_loud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """[FX12.2] ensureCalibrationTemplates must check all preset instruments & warn on codec fallback; runDnaBridgeStage must fail loud on missing explicit DB and close DNAUniverseStore."""
    preset = loadPreset("chamber_strings")  # 4 instruments: violin, viola, cello, contrabass
    calCalled = {"count": 0}

    class _PartialStore:
        def countTemplates(self, presetName: str, dynamic: str) -> int:
            if dynamic in ("mf@youtube_aac128", "mf@youtube_opus128"):
                return 10
            return 0

        def listInstruments(self, presetName: str, dynamic: str) -> list[str]:
            if dynamic == "mf@youtube_aac128":
                return ["violin"]  # INCOMPLETE: missing viola, cello, contrabass!
            if dynamic == "mf@youtube_opus128":
                return [inst.id for inst in preset.instruments]  # COMPLETE fallback!
            return []

    def _spyCalibrate(**kwargs: Any) -> int:
        calCalled["count"] += 1
        return 40

    monkeypatch.setattr(fe_mod, "calibratePreset", _spyCalibrate)
    cfg = EngineConfig(
        preset="chamber_strings",
        calibration=CalibrationConfig(youtubeCodec="youtube_aac128"),
    )
    # 1. With autoCalibrate=True, partial DB (only violin) MUST trigger calibratePreset!
    chosen = ensureCalibrationTemplates(preset, _PartialStore(), cfg, "youtube_aac128", autoCalibrate=True)  # type: ignore[arg-type]
    assert calCalled["count"] == 1
    # 2. Fallback to complete youtube_opus128 must emit an explicit stderr warning.
    assert chosen == "mf@youtube_opus128"
    assert "falling back" in capsys.readouterr().err.lower()

    # 3. runDnaBridgeStage with explicit missing universeDbPath must raise FileNotFoundError (NOT silent disable!).
    missingExplicit = tmp_path / "explicit_missing.smmdna"
    cfgMissing = EngineConfig(
        preset="solo_piano",
        dna=DNAUniverseConfig(universeDbPath=missingExplicit, enableDnaBridge=True, codecProfile="social_lossy_mix"),
    )
    gDummy = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=4.0, notes=[],
    )
    with pytest.raises(FileNotFoundError):
        runDnaBridgeStage(
            graph=gDummy, preset=loadPreset("solo_piano"), prior=SimpleNamespace(), cfg=cfgMissing,  # type: ignore[arg-type]
            audio=np.zeros(44100, dtype=np.float32), sr=44100, store=SimpleNamespace(),  # type: ignore[arg-type]
            effectiveDynKey="mf@none", pieceStem="test", soloPianoMode=True,
        )

    # 4. runDnaBridgeStage with existing explicit DB must use cfg.dna.codecProfile consistently and close DNAUniverseStore.
    existingDb = tmp_path / "valid_dna.smmdna"
    existingDb.write_bytes(b"stub-smmdna")
    dnaSeen: dict[str, Any] = {"closed": False, "dynamicKey": None}

    class _StubDnaStore:
        def __init__(self, path: Path) -> None:
            self.dbPath = path

        def close(self) -> None:
            dnaSeen["closed"] = True

    monkeypatch.setattr(fe_mod, "DNAUniverseStore", _StubDnaStore)
    monkeypatch.setattr(
        fe_mod,
        "solveSongDna",
        lambda **k: (dnaSeen.__setitem__("dynamicKey", k["dynamicKey"]) or SimpleNamespace(meanInternalNorm=0.5)),
    )
    monkeypatch.setattr(fe_mod, "adaptPriorToDna", lambda p, d: p)
    monkeypatch.setattr(fe_mod, "applyDnaConductorReinforcement", lambda g, pr, d: (g, {}))

    cfgValid = EngineConfig(
        preset="solo_piano",
        dna=DNAUniverseConfig(universeDbPath=existingDb, enableDnaBridge=True, codecProfile="social_lossy_mix"),
    )
    runDnaBridgeStage(
        graph=gDummy, preset=loadPreset("solo_piano"), prior=SimpleNamespace(), cfg=cfgValid,  # type: ignore[arg-type]
        audio=np.zeros(44100, dtype=np.float32), sr=44100, store=SimpleNamespace(),  # type: ignore[arg-type]
        effectiveDynKey="", pieceStem="test", soloPianoMode=True,
    )
    assert dnaSeen["dynamicKey"] == "mf@social_lossy_mix"
    assert dnaSeen["closed"] is True


def test_fx12_3_compute_routing_plan_forwards_tuning_cents_and_nmf_avoids_seed_double_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[FX12.3] computeRoutingPlan must forward hallProf.tuningCents directly; _runNmfRopetreeFrontend must not double-fuse seedNotes."""
    seenRouting: dict[str, Any] = {}

    def _spyPlan(**kwargs: Any) -> SimpleNamespace:
        seenRouting["tuningCents"] = kwargs["tuningCents"]
        return SimpleNamespace(ok=True)

    monkeypatch.setattr(fe_mod, "planFeatureRouting", _spyPlan)
    hall = HallAcousticProfile(rt60Sec=0.3, referenceA4Hz=440.0, tuningBins=0.5, tuningCents=18.5)
    computeRoutingPlan(
        preset=loadPreset("solo_piano"),
        audio=np.zeros(44100, dtype=np.float32),
        sr=44100,
        cfg=EngineConfig(preset="solo_piano"),
        hallProf=hall,
        durationSec=4.0,
    )
    # Must forward hallProf.tuningCents (18.5), NOT recompute 0.0 from referenceA4Hz=440.0!
    assert seenRouting["tuningCents"] == pytest.approx(18.5)

    # _runNmfRopetreeFrontend passes seedNotes to transcribeAudioNmf -> must NOT also call fuseSeedMidi (double-count!).
    fuseCalls = {"count": 0}

    def _spyFuse(graph: CandidateNoteGraph, seeds: list[NoteEvent]) -> CandidateNoteGraph:
        fuseCalls["count"] += 1
        return graph

    baseGraph = CandidateNoteGraph(
        presetName="chamber_strings", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=4.0,
        notes=[NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0, offsetSec=1.0, velocity=80)],
    )

    class _StubTree:
        def allSlices(self) -> list[Any]:
            return []

        def flattenNotes(self) -> list[NoteEvent]:
            return list(baseGraph.notes)

    monkeypatch.setattr(fe_mod, "fuseSeedMidi", _spyFuse)
    monkeypatch.setattr(fe_mod, "transcribeAudioNmf", lambda **k: baseGraph)
    monkeypatch.setattr(fe_mod, "partitionGraphIntoRopeTree", lambda **k: _StubTree())
    monkeypatch.setattr(fe_mod, "runAdaptiveRefinementLoop", lambda **k: (_StubTree(), 1, []))

    seed = [NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0, offsetSec=1.0, velocity=80)]
    _runNmfRopetreeFrontend(
        audio=np.zeros(44100 * 4, dtype=np.float32),
        sr=44100,
        structure=_makeStructureWithSegment(4.0),
        preset=loadPreset("chamber_strings"),
        store=SimpleNamespace(loadSynTuningBins=lambda p: 0.0),  # type: ignore[arg-type]
        prior=SimpleNamespace(),  # type: ignore[arg-type]
        cfg=EngineConfig(preset="chamber_strings"),
        codecProfile="none",
        effectiveDynKey="mf",
        effectiveRunId="fx12_seed",
        seedNotes=seed,
    )
    assert fuseCalls["count"] == 0


def test_rf16_r3_01_r3_02_r3_03_seg_windows_empty_notes_and_ssot_bar_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[RF16 / R3-01..R3-03] Rebuild seg.windows & validate tempoBpm>0; clear orphan pedals/posteriors & empty refinedNotes; SSOT 6/8 bar keys."""
    from engine.Schema import BeatWindow

    # R3-01 & R3-03: stale seg.windows rebuilt & 6/8 dotted-quarter beats -> beatsPerMeasure==2.0 (SSOT)
    staleWin = [BeatWindow(windowIndex=0, startBeat=0.0, endBeat=4.0, startSec=0.0, endSec=9.9, label="stale")]
    st = _makeStructureWithSegment(6.0)
    st = st.model_copy(update={"segments": [st.segments[0].model_copy(update={"windows": staleWin})]})
    g68 = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=6, timeSigDen=8, durationSec=6.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80)],
        pedals=[PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=2.0)],
    )
    seenKeyBpm: list[float] = []
    beat68 = SimpleNamespace(
        globalTempoBpm=120.0, timeSigNum=6, timeSigDen=8,
        beatTimesSec=[0.75 * i for i in range(8)], downbeatBeatIndices=[],
        tempoChanges=[], tempoCurves=[], regimeBoundariesSec=[],
    )
    monkeypatch.setattr(fe_mod, "trackDynamicBeatsAndTempo", lambda **k: beat68)
    monkeypatch.setattr(fe_mod, "detectKeyFromNotes", lambda ns: ("C", "major", 0, 0.8))
    monkeypatch.setattr(fe_mod, "detectLocalBarKeysViterbi", lambda **k: (seenKeyBpm.append(k["beatsPerMeasure"]) or {}))
    _, newSt = _syncNeuralBeatsAndKeys(g68, st, np.zeros(44100 * 6, dtype=np.float32), 44100, True, _makeHall())
    assert all(w.label != "stale" for w in newSt.segments[0].windows)
    assert seenKeyBpm == [pytest.approx(2.0)], f"detectLocalBarKeysViterbi missed 6/8 SSOT step 2.0: {seenKeyBpm}"

    # R3-01: tempoBpm <= 0 must fail loud with ValueError
    badTempo = SimpleNamespace(**{**beat68.__dict__, "globalTempoBpm": 0.0})
    monkeypatch.setattr(fe_mod, "trackDynamicBeatsAndTempo", lambda **k: badTempo)
    with pytest.raises(ValueError, match="tempoBpm"):
        _syncNeuralBeatsAndKeys(g68, st, np.zeros(44100 * 6, dtype=np.float32), 44100, True, _makeHall())

    # R3-02a: cleanNotes==[] clears pedals & stateTensor.posteriors
    monkeypatch.setattr(fe_mod, "trackDynamicBeatsAndTempo", lambda **k: beat68)
    monkeypatch.setattr(fe_mod, "_trimTailApplauseGlitches", lambda ns, strictGap=True: [])
    with StateTensor.openRun("rf16_empty", scratchRoot=tmp_path) as z:
        z.posteriors = [NotePosteriorRecord(60, 0.0, 0.5, 0.5, 0.5, 0.9, 0.9, 0.1, 1.0, 80.0)]
        gEmpty, _ = _syncNeuralBeatsAndKeys(g68, st, np.zeros(44100 * 6, dtype=np.float32), 44100, True, _makeHall(), stateTensor=z)
        assert gEmpty.pedals == []
        assert z.posteriors == []

    # R3-02b: _runNmfRopetreeFrontend syncs graph.notes=[] when tree pruned all notes (allSlices non-empty)
    baseG = CandidateNoteGraph(
        presetName="chamber_strings", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=4.0,
        notes=[NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0, offsetSec=1.0, velocity=80)],
        notesPerInstrument={"violin": 1},
    )

    class _EmptyRefinedTree:
        def allSlices(self) -> list[Any]:
            return [SimpleNamespace(sliceIndex=0, cqtResidual=0.2)]

        def flattenNotes(self) -> list[NoteEvent]:
            return []

    monkeypatch.setattr(fe_mod, "transcribeAudioNmf", lambda **k: baseG)
    monkeypatch.setattr(fe_mod, "partitionGraphIntoRopeTree", lambda **k: _EmptyRefinedTree())
    monkeypatch.setattr(fe_mod, "runAdaptiveRefinementLoop", lambda **k: (_EmptyRefinedTree(), 1, []))
    gOut, refOut, _, _, _ = _runNmfRopetreeFrontend(
        np.zeros(44100 * 4, dtype=np.float32), 44100, _makeStructureWithSegment(4.0),
        loadPreset("chamber_strings"), SimpleNamespace(loadSynTuningBins=lambda p: 0.0),  # type: ignore[arg-type]
        SimpleNamespace(), EngineConfig(preset="chamber_strings"), "none", "mf", "rf16_prune", None,  # type: ignore[arg-type]
    )
    assert refOut == [] and gOut.notes == [] and gOut.notesPerInstrument["violin"] == 0


def test_rf16_r3_04_r3_05_r3_06_r3_07_dynkey_warn_resolve_cc65_and_pitch_completeness(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """[RF16 / R3-04..R3-07] Empty fallback warns stderr; runDnaBridgeStage honors effectiveDynKey/codecProfile/.resolve(); CC65 warned/rejected; pitch completeness checked."""
    # R3-04a: ensureCalibrationTemplates warns stderr when ALL codec fallbacks are empty
    class _EmptyStore:
        def countTemplates(self, presetName: str, dynamic: str) -> int:
            return 0

    ret = ensureCalibrationTemplates(loadPreset("solo_piano"), _EmptyStore(), EngineConfig(preset="solo_piano"), "none", autoCalibrate=False)  # type: ignore[arg-type]
    assert ret == "mf"
    assert "no calibration templates" in capsys.readouterr().err.lower()

    # R3-04b: runDnaBridgeStage honors non-empty effectiveDynKey AND supports optional codecProfile
    dbFile = tmp_path / "dna.smmdna"
    dbFile.write_bytes(b"stub")
    seenDyn: list[str] = []

    class _StubDna:
        def __init__(self, p: Path) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(fe_mod, "DNAUniverseStore", _StubDna)
    monkeypatch.setattr(fe_mod, "solveSongDna", lambda **k: (seenDyn.append(k["dynamicKey"]) or SimpleNamespace(meanInternalNorm=0.4)))
    monkeypatch.setattr(fe_mod, "adaptPriorToDna", lambda p, d: p)
    monkeypatch.setattr(fe_mod, "applyDnaConductorReinforcement", lambda g, pr, d: (g, {}))
    gDummy = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=4.0, notes=[])
    cfgDna = EngineConfig(preset="solo_piano", dna=DNAUniverseConfig(universeDbPath=dbFile, enableDnaBridge=True, codecProfile="youtube_aac128"))
    runDnaBridgeStage(gDummy, loadPreset("solo_piano"), SimpleNamespace(), cfgDna, np.zeros(44100, dtype=np.float32), 44100, SimpleNamespace(), "mf@youtube_opus128", "p", True)  # type: ignore[arg-type]
    runDnaBridgeStage(gDummy, loadPreset("solo_piano"), SimpleNamespace(), cfgDna, np.zeros(44100, dtype=np.float32), 44100, SimpleNamespace(), "", "p", True, codecProfile="tiktok_aac96")  # type: ignore[arg-type]
    assert seenDyn == ["mf@youtube_opus128", "mf@tiktok_aac96"]

    # R3-05: PipelineFrontend.py uses .resolve() on universeDbPath and zero file .exists()
    feSrc = Path("engine/PipelineFrontend.py").read_text(encoding="utf-8")
    assert ".exists()" not in feSrc, "PipelineFrontend.py still uses .exists() instead of .is_file()"
    assert "DEFAULT_DNA_UNIVERSE_DB.resolve()" in feSrc

    # R3-06: CC 65 (Portamento) must NOT be silently coerced into Sustain CC 64
    rawPedals = [
        SimpleNamespace(ccNumber=64, startSec=0.2, endSec=1.2, confidence=0.9, source="neural_piano"),
        SimpleNamespace(ccNumber=65, startSec=1.5, endSec=2.5, confidence=0.9, source="neural_piano"),
    ]
    baseG = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=4.0, notes=[])
    monkeypatch.setattr(fe_mod, "transcribeSoloPianoNeural", lambda **k: (baseG, rawPedals))
    monkeypatch.setattr(fe_mod, "_syncNeuralBeatsAndKeys", lambda **k: (k["graph"], k["structure"]))
    gPed, _, _ = _runNeuralFrontend(np.zeros(44100 * 4, dtype=np.float32), 44100, _makeStructureWithSegment(4.0), loadPreset("solo_piano"), _makeHall(), True, None)
    assert [p.ccNumber for p in gPed.pedals] == [64]
    assert "65" in capsys.readouterr().err

    # R3-07: _hasCompleteInstrumentTemplates checks per-instrument pitch completeness
    class _SparsePitchStore:
        def countTemplates(self, presetName: str, dynamic: str, instrumentIds: list[str] | None = None) -> int:
            return 2 if instrumentIds is None else 1

        def listInstruments(self, presetName: str, dynamic: str) -> list[str]:
            return ["piano_rh", "piano_lh"]

    assert fe_mod._hasCompleteInstrumentTemplates(_SparsePitchStore(), loadPreset("solo_piano"), "mf") is False  # type: ignore[arg-type]


def test_rf2_11_rebuild_segment_windows_compound_meters() -> None:
    """[RF2-11] _rebuildSegmentWindows cycles compound 6/8, 9/8, 12/8 by num//3 and simple 4/4 by num."""
    beats6 = [i * 0.75 for i in range(6)]
    assert [w.label for w in fe_mod._rebuildSegmentWindows(beats6, 6, 8)] == ["1/2", "2/2", "1/2", "2/2", "1/2"]
    assert [w.label for w in fe_mod._rebuildSegmentWindows(beats6, 9, 8)] == ["1/3", "2/3", "3/3", "1/3", "2/3"]
    assert [w.label for w in fe_mod._rebuildSegmentWindows(beats6, 12, 8)] == ["1/4", "2/4", "3/4", "4/4", "1/4"]
    assert [w.label for w in fe_mod._rebuildSegmentWindows(beats6, 4, 4)] == ["1/4", "2/4", "3/4", "4/4", "1/4"]
    # Backward-compatible 2-arg call defaults timeSigDen=4
    assert [w.label for w in fe_mod._rebuildSegmentWindows(beats6, 4)] == ["1/4", "2/4", "3/4", "4/4", "1/4"]


def test_ghp05_neural_frontend_fuses_seed_midi_before_sync_beats_and_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[GHP-05] _runNeuralFrontend must fuse seedNotes BEFORE _syncNeuralBeatsAndKeys so seeds guide beat/key sync."""
    callOrder: list[str] = []
    baseGraph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=4.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.2, offsetSec=0.8, velocity=80)],
    )
    seedNotes = [NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.2, offsetSec=1.0, velocity=88)]

    def _spyFuse(graph: CandidateNoteGraph, seeds: list[NoteEvent]) -> CandidateNoteGraph:
        callOrder.append("fuseSeedMidi")
        return graph.model_copy(update={"notes": list(graph.notes) + list(seeds)})

    def _spySync(**kwargs: Any) -> tuple[CandidateNoteGraph, StructureMap]:
        callOrder.append("_syncNeuralBeatsAndKeys")
        assert len(kwargs["graph"].notes) == 2
        return kwargs["graph"], kwargs["structure"]

    monkeypatch.setattr(fe_mod, "transcribeSoloPianoNeural", lambda **k: (baseGraph, []))
    monkeypatch.setattr(fe_mod, "fuseSeedMidi", _spyFuse)
    monkeypatch.setattr(fe_mod, "_syncNeuralBeatsAndKeys", _spySync)

    _runNeuralFrontend(
        audio=np.zeros(44100 * 4, dtype=np.float32),
        sr=44100,
        structure=_makeStructureWithSegment(4.0),
        preset=loadPreset("solo_piano"),
        hallProf=_makeHall(),
        soloPianoMode=True,
        seedNotes=seedNotes,
    )
    assert callOrder == ["fuseSeedMidi", "_syncNeuralBeatsAndKeys"]


def test_b5_02_run_frontend_stage_forwards_yourmt3_adapter_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[B5-02] runFrontendStage forwards cfg.yourmt3AdapterPath through _runNeuralFrontend to transcribeOrchestraNeural."""
    adapterFile = tmp_path / "custom_yourmt3_lora.pt"
    adapterFile.write_bytes(b"stub-yourmt3-adapter")
    captured: dict[str, Any] = {}

    def _spyOrch(**kwargs: Any) -> CandidateNoteGraph:
        captured["adapterPath"] = kwargs.get("adapterPath")
        return CandidateNoteGraph(
            presetName="chamber_strings",
            tempoBpm=100.0,
            timeSigNum=4,
            timeSigDen=4,
            durationSec=20.0,
            notes=[NoteEvent(instrumentId="violin_1", midiPitch=69, onsetSec=0.2, offsetSec=0.8, velocity=80)],
        )

    fakeCkpt = tmp_path / "model.ckpt"
    fakeCkpt.write_bytes(b"stub-ckpt")
    monkeypatch.setattr(fe_mod, "DEFAULT_YOURMT3_CKPT", fakeCkpt)
    monkeypatch.setattr(fe_mod, "transcribeOrchestraNeural", _spyOrch)
    monkeypatch.setattr(fe_mod, "_syncNeuralBeatsAndKeys", lambda **k: (k["graph"], k["structure"]))

    preset = loadPreset("chamber_strings")
    cfg = EngineConfig(preset="chamber_strings", yourmt3AdapterPath=adapterFile)
    routing = FeatureRoutingPlan(
        presetName="chamber_strings",
        ensembleTier="tier_2_chamber",
        presetInstrumentCount=len(preset.instruments),
        logicalPlayerCount=len(preset.instruments),
        primaryArchetype="bowed_strings",
        pitchFrontend="yourmt3_orchestra",
    )
    out = runFrontendStage(
        audio=np.zeros(44100 * 2, dtype=np.float32),
        sr=44100,
        structure=_makeStructureWithSegment(20.0),
        preset=preset,
        store=SimpleNamespace(),  # type: ignore[arg-type]
        prior=SimpleNamespace(),  # type: ignore[arg-type]
        hallProf=_makeHall(),
        routingPlan=routing,
        cfg=cfg,
        codecProfile="none",
        effectiveDynKey="mf",
        effectiveRunId="b5_02_yourmt3_test",
        seedNotes=None,
    )
    assert out.neuralOrchMode is True
    assert captured["adapterPath"] == adapterFile

