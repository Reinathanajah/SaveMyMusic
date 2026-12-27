"""FX14 contract tests for engine/PipelineRMSExport.py (Audit #19)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

import engine.PipelineRMSExport as rms_mod
from engine.conductor.ConductorPass import ConductorReport
from engine.conductor.RoutingPolicy import FeatureRoutingPlan
from engine.Config import EngineConfig, loadPreset
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import (
    CandidateNoteGraph,
    MixerSolution,
    NoteEvent,
    StructureMap,
    TempoCurveEvent,
)


def _soloPianoFixtures() -> tuple[CandidateNoteGraph, FeatureRoutingPlan, EngineConfig]:
    cfg = EngineConfig()
    cfg.synthesis.renderDirtySlices = True
    n0 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.5, velocity=80)
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=10.0,
        tempoBpm=120.0,
        notes=[n0],
        beatPlaybackDynamics=["mf", "mf", "mf", "mf"],
        beatTemposBpm=[120.0, 120.0, 120.0, 120.0],
        beatTimesSec=[0.0, 0.5, 1.0, 1.5],
    )
    rp = FeatureRoutingPlan(
        presetName="solo_piano",
        presetInstrumentCount=2,
        logicalPlayerCount=1,
        ensembleTier="tier_1b_solo_polyphonic",
        primaryArchetype="hammered_plucked_poly",
        pitchFrontend="transkun_piano",
    )
    return graph, rp, cfg


def _makeRealValidationError() -> ValidationError:
    try:
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=2.0, offsetSec=1.0, velocity=999)
    except ValidationError as exc:
        return exc
    raise AssertionError("Expected NoteEvent to raise ValidationError")


def test_fx14_1_validation_error_not_swallowed_by_rms_calibration(tmp_path: Path) -> None:
    """FX14.1: pydantic.ValidationError (subclass of ValueError) must propagate fail-loud."""
    preset = loadPreset("solo_piano")
    graph, rp, cfg = _soloPianoFixtures()
    valErr = _makeRealValidationError()
    audio = np.zeros(44100 * 10, dtype=np.float32)

    with (
        patch("engine.PipelineRMSExport.exportCandidateGraph", return_value=(tmp_path / "p1.musicxml", None)),
        patch(
            "engine.PipelineRMSExport._renderAndMeasureDryWav",
            return_value=(audio, {"bar_rms_mae_db": 2.0, "bar_db_corr": 0.5, "raw_20ms_env_corr": 0.5, "bar_rms_corr": 0.5}),
        ),
        patch("engine.PipelineRMSExport.calibrateBeatDynamicsClosedLoopRms", side_effect=valErr),
    ):
        with pytest.raises(ValidationError):
            rms_mod.runClosedLoopRmsCalibration(
                graph=graph,
                audio=audio,
                sr=44100,
                preset=preset,
                routingPlan=rp,
                xmlOut=tmp_path / "p1.musicxml",
                title="Test",
                cfg=cfg,
            )

    # Also verify MuseScore4 RuntimeError continues to propagate fail-loud (test_s13 contract)
    with (
        patch("engine.PipelineRMSExport.exportCandidateGraph", return_value=(tmp_path / "p1.musicxml", None)),
        patch("engine.PipelineRMSExport._renderAndMeasureDryWav", side_effect=RuntimeError("MS4 crashed!")),
    ):
        with pytest.raises(RuntimeError, match="MS4 crashed"):
            rms_mod.runClosedLoopRmsCalibration(
                graph=graph,
                audio=audio,
                sr=44100,
                preset=preset,
                routingPlan=rp,
                xmlOut=tmp_path / "p1.musicxml",
                title="Test",
                cfg=cfg,
            )


def test_fx14_2_pass2_reconciles_hairpins_and_polish_schedule_monotonic(tmp_path: Path) -> None:
    """FX14.2: Pass 2 must call reconcileHairpinsToCalibratedDynamics and Pass 4 maeTrigger < Pass 3."""
    preset = loadPreset("solo_piano")
    graph, rp, cfg = _soloPianoFixtures()
    audio = np.zeros(44100 * 10, dtype=np.float32)
    mP1 = {"bar_rms_mae_db": 1.60, "bar_db_corr": 0.60, "raw_20ms_env_corr": 0.60, "bar_rms_corr": 0.60}
    mP2 = {"bar_rms_mae_db": 1.05, "bar_db_corr": 0.72, "raw_20ms_env_corr": 0.70, "bar_rms_corr": 0.70}
    mP3 = {"bar_rms_mae_db": 0.88, "bar_db_corr": 0.80, "raw_20ms_env_corr": 0.75, "bar_rms_corr": 0.75}
    mP4 = {"bar_rms_mae_db": 0.72, "bar_db_corr": 0.86, "raw_20ms_env_corr": 0.80, "bar_rms_corr": 0.80}

    reconcileCalls: list[str] = []

    def _fakeReconcile(g: CandidateNoteGraph) -> CandidateNoteGraph:
        reconcileCalls.append("called")
        return g

    with (
        patch("engine.PipelineRMSExport.exportCandidateGraph", return_value=(tmp_path / "p1.musicxml", None)),
        patch(
            "engine.PipelineRMSExport._renderAndMeasureDryWav",
            side_effect=[(audio, mP1), (audio, mP2)],
        ),
        patch(
            "engine.PipelineRMSExport.calibrateBeatDynamicsClosedLoopRms",
            return_value=(graph, SimpleNamespace(dynamicLevelsChanged=2)),
        ),
        patch("engine.PipelineRMSExport.syncDualEntitySphereHairpins", side_effect=lambda **kw: kw["graph"]),
        patch("engine.PipelineRMSExport.reconcileHairpinsToCalibratedDynamics", side_effect=_fakeReconcile),
        patch("engine.PipelineRMSExport._runPolishPasses", return_value=(graph, 0)),
    ):
        _, iters = rms_mod.runClosedLoopRmsCalibration(
            graph=graph,
            audio=audio,
            sr=44100,
            preset=preset,
            routingPlan=rp,
            xmlOut=tmp_path / "p1.musicxml",
            title="Test",
            cfg=cfg,
        )
    assert iters == 1
    assert len(reconcileCalls) == 1, "Pass 2 MUST call reconcileHairpinsToCalibratedDynamics"

    # Now verify polish passes: when Pass 3 reduces MAE from 1.05 -> 0.88, Pass 4 must STILL execute
    # (would break prematurely under the inverted 0.90 -> 0.98 schedule because 0.88 <= 0.98).
    with (
        patch(
            "engine.PipelineRMSExport.calibrateBeatDynamicsClosedLoopRms",
            return_value=(graph, SimpleNamespace(dynamicLevelsChanged=1)),
        ),
        patch("engine.PipelineRMSExport.syncDualEntitySphereHairpins", side_effect=lambda **kw: kw["graph"]),
        patch("engine.PipelineRMSExport.reconcileHairpinsToCalibratedDynamics", side_effect=lambda g: g),
        patch(
            "engine.PipelineRMSExport._renderAndMeasureDryWav",
            side_effect=[(audio, mP3), (audio, mP4)],
        ),
    ):
        _, extraIters = rms_mod._runPolishPasses(
            graph=graph,
            curY=audio,
            curM=mP2,
            tmpDir=tmp_path,
            liveAudio=audio,
            preset=preset,
            sr=44100,
            beatsPerBar=4,
            title="Test",
            cfg=cfg,
        )
    assert extraIters == 2, f"Pass 4 must run when MAE=0.88 after Pass 3 (got extraIters={extraIters})"


def test_fx14_3a_wav_check_and_beats_per_bar(tmp_path: Path) -> None:
    """FX14.3a: WAV existence/size check and beatsPerBar timeSigDen==0 & compound meters."""
    preset = loadPreset("solo_piano")
    graph, _, cfg = _soloPianoFixtures()
    audio = np.zeros(44100 * 10, dtype=np.float32)

    missingWav = tmp_path / "missing_dry.wav"
    with (
        patch("engine.PipelineRMSExport.runMusescoreBatch", return_value=None),
        patch("engine.PipelineRMSExport.decodeAudio") as mockDecode,
    ):
        with pytest.raises(RuntimeError, match="WAV"):
            rms_mod._renderAndMeasureDryWav(
                graph=graph, preset=preset, xmlPath=tmp_path / "x.musicxml", wavPath=missingWav,
                title="Test", liveAudio=audio, sr=44100, beatsPerBar=4, cfg=cfg, writeXml=False,
            )
        mockDecode.assert_not_called()

    tinyWav = tmp_path / "header_only.wav"
    tinyWav.write_bytes(b"RIFF" + b"\x00" * 40)
    with (
        patch("engine.PipelineRMSExport.runMusescoreBatch", return_value=None),
        patch("engine.PipelineRMSExport.decodeAudio") as mockDecode,
    ):
        with pytest.raises(RuntimeError, match="WAV"):
            rms_mod._renderAndMeasureDryWav(
                graph=graph, preset=preset, xmlPath=tmp_path / "x.musicxml", wavPath=tinyWav,
                title="Test", liveAudio=audio, sr=44100, beatsPerBar=4, cfg=cfg, writeXml=False,
            )
        mockDecode.assert_not_called()

    assert rms_mod._computeRmsBeatsPerBar(6, 8) == 2
    assert rms_mod._computeRmsBeatsPerBar(9, 8) == 3
    assert rms_mod._computeRmsBeatsPerBar(12, 8) == 4
    assert rms_mod._computeRmsBeatsPerBar(4, 4) == 4
    with pytest.raises(ValueError):
        rms_mod._computeRmsBeatsPerBar(4, 0)


def test_fx14_3b_dp_flag_and_telemetry(tmp_path: Path) -> None:
    """FX14.3b: enableDpQuantizer=False skips quantizeGraphDp; assembleRecoveryResult syncs telemetry."""
    preset = loadPreset("solo_piano")
    graph, rp, _ = _soloPianoFixtures()
    audio = np.zeros(44100 * 10, dtype=np.float32)

    cfgNoDp = EngineConfig()
    cfgNoDp.conductor.enableDpQuantizer = False
    cfgNoDp.synthesis.renderDirtySlices = False
    cfgNoDp.export.enableDualUrtextOutput = False
    with (
        patch("engine.PipelineRMSExport.quantizeGraphDp") as mockQuant,
        patch(
            "engine.PipelineRMSExport.exportCandidateGraphBatch",
            return_value=[(tmp_path / "TestRecovered.musicxml", None)],
        ),
    ):
        dualOut = rms_mod.finalizeAndExportDualTracks(
            trackAPreQuant=graph, outRoot=tmp_path, stem="test", scoreTitle="Test",
            preset=preset, routingPlan=rp, cfg=cfgNoDp, audio=audio, sr=44100, exportMscz=False,
        )
    mockQuant.assert_not_called()
    assert dualOut.graphA is graph

    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.5, offsetSec=1.0, velocity=82)
    n2 = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.5, offsetSec=1.0, velocity=78)
    tc1 = TempoCurveEvent(label="accel.", startSec=0.0, endSec=2.0, startBpm=100.0, endBpm=120.0)
    tc2 = TempoCurveEvent(label="rit.", startSec=2.0, endSec=4.0, startBpm=120.0, endBpm=96.0)
    staleGraph = graph.model_copy(
        update={"notes": [graph.notes[0], n1, n2], "notesPerInstrument": {"piano_rh": 999}, "tempoCurves": [tc1, tc2]}
    )
    res = rms_mod.assembleRecoveryResult(
        src=tmp_path / "in.wav", xmlPath=tmp_path / "out.musicxml", msczPath=None,
        heatmapJsonPath=None, heatmapHtmlPath=None,
        structure=StructureMap(sourcePath=tmp_path / "in.wav", durationSec=10.0, sampleRate=44100, globalTempoBpm=120.0, segments=[]),
        graph=staleGraph, meanSliceRes=0.1, itersDone=1, codecProfile="none", frontendMode="neural_piano_transkun",
        conductorReport=ConductorReport(familyPromotions=1, hairpins=[], tempoCurves=[]),
        songDna=None, dnaNormBefore=None, dnaNormAfter=None, mixerSol=MixerSolution(),
        residualBars=[], hallProf=HallAcousticProfile(rt60Sec=1.2, referenceA4Hz=440.0),
        eigenReport=None, sphereProf=None, elapsedSec=1.23,
    )
    assert res.tempoCurveCount == 2
    assert res.notesPerInstrument == {"piano_rh": 2, "piano_lh": 1}
    assert sum(res.notesPerInstrument.values()) == res.noteCount == 3


def test_rf17_r3_11_r3_12_r3_13_pass4_continue_sr_2d_3_8_zero_note_and_cc(tmp_path: Path) -> None:
    """[RF17 / R3-11..R3-13] Pass 4 reachable on MAE in (0.75, 0.90]; sr>0 & 2D audio guard; 3/8==3; 0-note keys preserved; CC<=12."""
    import ast

    preset = loadPreset("solo_piano")
    graph, rp, cfg = _soloPianoFixtures()
    audio = np.zeros(44100 * 10, dtype=np.float32)

    # R3-11: MAE=0.82 (<= 0.90 Pass 3 trigger, > 0.75 Pass 4 trigger) must skip Pass 3 via `continue` and run Pass 4!
    mStart = {"bar_rms_mae_db": 0.82, "bar_db_corr": 0.80, "raw_20ms_env_corr": 0.75, "bar_rms_corr": 0.75}
    mPass4 = {"bar_rms_mae_db": 0.70, "bar_db_corr": 0.88, "raw_20ms_env_corr": 0.80, "bar_rms_corr": 0.82}
    with (
        patch("engine.PipelineRMSExport.calibrateBeatDynamicsClosedLoopRms", return_value=(graph, SimpleNamespace(dynamicLevelsChanged=1))),
        patch("engine.PipelineRMSExport.syncDualEntitySphereHairpins", side_effect=lambda **kw: kw["graph"]),
        patch("engine.PipelineRMSExport.reconcileHairpinsToCalibratedDynamics", side_effect=lambda g: g),
        patch("engine.PipelineRMSExport._renderAndMeasureDryWav", side_effect=[(audio, mPass4)]),
    ):
        _, extra = rms_mod._runPolishPasses(graph, audio, mStart, tmp_path, audio, preset, 44100, 4, "Test", cfg)
    assert extra == 1, f"Pass 4 was unreachable when MAE=0.82 in (0.75, 0.90]: extra={extra}"

    # R3-12: shouldRunClosedLoopRms guards sr<=0/bool and handles 2D stereo (2, 44100*10); 3/8 -> 3
    assert rms_mod.shouldRunClosedLoopRms(graph, audio, 0, rp, cfg) is False
    assert rms_mod.shouldRunClosedLoopRms(graph, audio, -44100, rp, cfg) is False
    assert rms_mod.shouldRunClosedLoopRms(graph, np.zeros((2, 44100 * 10), dtype=np.float32), 44100, rp, cfg) is True
    assert rms_mod._computeRmsBeatsPerBar(3, 8) == 3

    # R3-13: assembleRecoveryResult preserves 0-note instrument keys from graph.notesPerInstrument & CC<=12
    gZero = graph.model_copy(update={"notesPerInstrument": {"piano_rh": 5, "piano_lh": 0}})
    resZero = rms_mod.assembleRecoveryResult(
        src=tmp_path / "in.wav", xmlPath=tmp_path / "out.musicxml", msczPath=None,
        heatmapJsonPath=None, heatmapHtmlPath=None,
        structure=StructureMap(sourcePath=tmp_path / "in.wav", durationSec=10.0, sampleRate=44100, globalTempoBpm=120.0, segments=[]),
        graph=gZero, meanSliceRes=None, itersDone=0, codecProfile="none", frontendMode="neural_piano_transkun",
        conductorReport=ConductorReport(familyPromotions=0, hairpins=[], tempoCurves=[]), songDna=None, dnaNormBefore=None, dnaNormAfter=None,
        mixerSol=MixerSolution(), residualBars=[], hallProf=HallAcousticProfile(rt60Sec=0.5, referenceA4Hz=440.0),
        eigenReport=None, sphereProf=None, elapsedSec=0.5,
    )
    assert resZero.notesPerInstrument == {"piano_rh": 1, "piano_lh": 0}

    tree = ast.parse(Path("engine/PipelineRMSExport.py").read_text(encoding="utf-8"))
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            cc = 1
            for ch in ast.walk(fn):
                if isinstance(ch, (ast.If, ast.While, ast.For, ast.ExceptHandler, ast.With, ast.IfExp, ast.comprehension)):
                    cc += 1
                elif isinstance(ch, ast.BoolOp):
                    cc += len(ch.values) - 1
            assert cc <= 12, f"PipelineRMSExport.{fn.name} McCabe CC={cc} > 12"


def test_ghp15_closed_loop_rms_uses_28_34_db_anti_chatter_thresholds(tmp_path: Path) -> None:
    """[GHP-15] Pass 1 & polish schedule pass explicit deadbandDb=2.8, hysteresisDb=3.4 to prevent hiddenDyn bloat."""
    preset = loadPreset("solo_piano")
    graph, rp, cfg = _soloPianoFixtures()
    audio = np.zeros(44100 * 10, dtype=np.float32)
    mP1 = {"bar_rms_mae_db": 1.60, "bar_db_corr": 0.60, "raw_20ms_env_corr": 0.60, "bar_rms_corr": 0.60}
    seenKw: list[dict[str, float]] = []

    def _spyCal(**kwargs):
        seenKw.append({"deadbandDb": kwargs.get("deadbandDb"), "hysteresisDb": kwargs.get("hysteresisDb")})
        return graph, SimpleNamespace(dynamicLevelsChanged=0)

    with (
        patch("engine.PipelineRMSExport.exportCandidateGraph", return_value=(tmp_path / "p1.musicxml", None)),
        patch("engine.PipelineRMSExport._renderAndMeasureDryWav", return_value=(audio, mP1)),
        patch("engine.PipelineRMSExport.calibrateBeatDynamicsClosedLoopRms", side_effect=_spyCal),
    ):
        rms_mod.runClosedLoopRmsCalibration(
            graph=graph, audio=audio, sr=44100, preset=preset, routingPlan=rp,
            xmlOut=tmp_path / "p1.musicxml", title="Test", cfg=cfg,
        )
    assert seenKw == [{"deadbandDb": 2.8, "hysteresisDb": 3.4}], f"Pass 1 missed explicit 2.8/3.4 dB thresholds: {seenKw}"
    for row in rms_mod._POLISH_PASS_SCHEDULE:
        assert row[1] >= 2.8 and row[2] >= 3.4, f"Polish pass deadband/hysteresis too low: {row}"


def test_urtext_deactivated_recovered_only_export_and_zero_dormant_imports(tmp_path: Path) -> None:
    """Recovered-only default emits 1 spec & loads 0 dormant Urtext modules; explicit opt-in emits Track B cleanly."""
    import json
    import subprocess
    import sys

    preset = loadPreset("solo_piano")
    graph, rp, cfg = _soloPianoFixtures()
    cfg.synthesis.renderDirtySlices = False
    cfg.export.enableDualUrtextOutput = False
    rpActive = rp.model_copy(update={"urtextArbitratorMode": "single_instrument"})
    audio = np.zeros(44100 * 2, dtype=np.float32)

    with patch(
        "engine.PipelineRMSExport.exportCandidateGraphBatch",
        side_effect=lambda specs, **kw: [(Path(specs[0].outMusicxml), None)],
    ) as mockBatch:
        dualOut = rms_mod.finalizeAndExportDualTracks(
            trackAPreQuant=graph, outRoot=tmp_path, stem="rec_only", scoreTitle="RecOnly",
            preset=preset, routingPlan=rpActive, cfg=cfg, audio=audio, sr=44100, exportMscz=False,
        )
    assert len(mockBatch.call_args.args[0]) == 1
    assert dualOut.urtextXmlPath is None and dualOut.urtextMsczPath is None and dualOut.urtextDiffPath is None
    assert dualOut.urtextEditsApplied == 0 and dualOut.urtextNoteCount is None

    probe = (
        "import json, sys, engine.Pipeline, engine.PipelineRMSExport, engine.coupled.CoupledGraphRunner; "
        "dormant = ['engine.coupled.UrtextTrackBuilder', 'engine.coupled.UrtextDiffIO', 'engine.coupled.UrtextArbitrator', "
        "'engine.coupled.UrtextIdiomPriors', 'engine.coupled.DampedBeliefReinforcement', 'engine.coupled.RedNoteSlotOverlay', "
        "'engine.coupled.GapMotifWitness', 'engine.coupled.AcousticGrayZoneOracle']; "
        "print(json.dumps([m for m in dormant if m in sys.modules]))"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    loadedDormant = json.loads(proc.stdout.strip())
    assert loadedDormant == [], f"Dormant Urtext/Red-Note modules loaded on live import: {loadedDormant}"

    cfg.export.enableDualUrtextOutput = True
    with patch(
        "engine.PipelineRMSExport.exportCandidateGraphBatch",
        side_effect=lambda specs, **kw: [(Path(s.outMusicxml), None) for s in specs],
    ) as mockDual:
        dualOptIn = rms_mod.finalizeAndExportDualTracks(
            trackAPreQuant=graph, outRoot=tmp_path, stem="opt_in", scoreTitle="OptIn",
            preset=preset, routingPlan=rpActive, cfg=cfg, audio=audio, sr=44100, exportMscz=False,
        )
    assert len(mockDual.call_args.args[0]) == 2
    assert dualOptIn.urtextXmlPath is not None and dualOptIn.urtextXmlPath.name == "OptInUrtext.musicxml"
    assert dualOptIn.urtextDiffPath is not None and dualOptIn.urtextDiffPath.exists()

