from __future__ import annotations

import typing
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import engine.PipelineRefinement as ref_mod
from engine.conductor.RoutingPolicy import FeatureRoutingPlan
from engine.Config import EngineConfig, loadPreset
from engine.coupled.StateTensor import StateTensor
from engine.ingress.HallReverb import HallAcousticProfile
from engine.PipelineRefinement import (
    EigenJudgeStageOutput,
    _evalBasisObjective,
    _runEigenProjection,
    _tryCommitDnaPruning,
    runEigenAndDnaJudgeStage,
)
from engine.Schema import CandidateNoteGraph, NoteEvent


def _makeGraph(nNotes: int = 3) -> CandidateNoteGraph:
    return CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=4.0,
        notes=[
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=60 + i,
                onsetSec=0.5 * i,
                offsetSec=0.5 * i + 0.4,
                velocity=80,
            )
            for i in range(nNotes)
        ],
    )


def _makeFakeEigen(objAfter: float, converged: bool = True, trebleDb: float = 0.0) -> SimpleNamespace:
    gn = SimpleNamespace(objectiveAfter=objAfter, converged=converged, trebleShelfDb=trebleDb)
    return SimpleNamespace(
        gaussNewton=gn,
        toAnomalyContext=lambda: {"missing_note_candidates": [], "spurious_note_candidates": []},
    )


def test_fx13_1_try_commit_dna_pruning_rejects_nan_inf_and_unconverged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[FX13.1] _tryCommitDnaPruning must reject NaN, Inf, and converged=False (closing IEEE-754 NaN > x == False bypass)."""
    baseGraph = _makeGraph(4)
    prunedGraph = _makeGraph(3)
    preset = loadPreset("solo_piano")
    cfg = EngineConfig(preset="solo_piano")
    baseEigen = _makeFakeEigen(objAfter=0.25, converged=True)
    ctx = baseEigen.toAnomalyContext()

    for badObj, badConv in [
        (float("nan"), True),
        (float("inf"), True),
        (0.10, False),  # Better objective number, but TRF solver did NOT converge!
    ]:
        monkeypatch.setattr(
            ref_mod,
            "_evalBasisObjective",
            lambda *a, **k: _makeFakeEigen(objAfter=badObj, converged=badConv),
        )
        res = _tryCommitDnaPruning(
            graph=baseGraph,
            prunedGraph=prunedGraph,
            dnaSwaps=0,
            dnaGhosts=1,
            hotDb=SimpleNamespace(),  # type: ignore[arg-type]
            eigenReport=baseEigen,  # type: ignore[arg-type]
            preset=preset,
            store=SimpleNamespace(),  # type: ignore[arg-type]
            prior=SimpleNamespace(),  # type: ignore[arg-type]
            songDna=SimpleNamespace(),  # type: ignore[arg-type]
            residualBars=[],
            flaggedNums=[],
            cfg=cfg,
            codecProfile="none",
            eigenByokCtx=ctx,
            dnaJudgmentsDicts=[],
            motifAnchorComps=[],
            usedMs4Override=False,
        )
        outGraph = res[0]
        outEigen = res[1]
        assert len(outGraph.notes) == 4, f"Must rollback when postObj={badObj}, converged={badConv}"
        assert outEigen is baseEigen


def test_fx13_2_no_dna_stops_wave8_note_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX13.2] When songDna=None (--no-dna), runEigenAndDnaJudgeStage must NOT mutate graph.notes via applyDnaHarmonicPruning."""
    baseGraph = _makeGraph(5)
    pruneCalls = {"count": 0}
    seenMaxBars: list[int] = []

    def _spyAnalyze(**kwargs: Any) -> SimpleNamespace:
        seenMaxBars.append(int(kwargs.get("maxBarsToAudit", -1)))
        return _makeFakeEigen(objAfter=0.20, converged=True)

    def _spyPrune(**kwargs: Any) -> tuple[CandidateNoteGraph, int, int]:
        pruneCalls["count"] += 1
        return _makeGraph(4), 0, 1

    monkeypatch.setattr(ref_mod, "analyzeEigenAnomaliesAndGaussNewton", _spyAnalyze)
    monkeypatch.setattr(ref_mod, "judgeAnomaliesWithDnaAndPopulis", lambda **k: ([], []))
    monkeypatch.setattr(ref_mod, "applyDnaHarmonicPruning", _spyPrune)

    routingFull = FeatureRoutingPlan(
        presetName="solo_piano",
        ensembleTier="tier_1b_solo_polyphonic",
        presetInstrumentCount=2,
        logicalPlayerCount=1,
        primaryArchetype="hammered_plucked_poly",
        pitchFrontend="transkun_piano",
        eigenNewtonMode="full",
    )
    out = runEigenAndDnaJudgeStage(
        graph=baseGraph,
        hotDb=SimpleNamespace(),  # type: ignore[arg-type]
        sphereProf=None,
        audio=np.zeros(44100, dtype=np.float32),
        hallProf=HallAcousticProfile(rt60Sec=0.2, referenceA4Hz=440.0, tuningBins=0.0, tuningCents=0.0),
        preset=loadPreset("solo_piano"),
        store=SimpleNamespace(countTemplates=lambda p, d: 88),  # type: ignore[arg-type]
        prior=SimpleNamespace(),  # type: ignore[arg-type]
        songDna=None,  # --no-dna!
        residualBars=[],
        routingPlan=routingFull,
        cfg=EngineConfig(preset="solo_piano"),
        codecProfile="none",
        effectiveDynKey="mf",
    )
    assert pruneCalls["count"] == 0
    assert len(out.graph.notes) == 5
    # Verify routingPlan.eigenNewtonMode="full" actually controlled maxBarsToAudit (not hardcoded 12!).
    assert seenMaxBars and seenMaxBars[0] > 12


def test_fx13_3a_typing_frozen_and_short_audio_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX13.3a] Check typing.get_type_hints (Any import), frozen output, and len(audio)<4096 guard."""
    hintsProj = typing.get_type_hints(_runEigenProjection)
    hintsStage = typing.get_type_hints(runEigenAndDnaJudgeStage)
    assert "stateTensor" in hintsProj and "stateTensor" in hintsStage

    dummyOut = EigenJudgeStageOutput(
        graph=_makeGraph(1), hotDb=None, sphereProf=None, eigenReport=None,
        eigenByokCtx=None, dnaJudgmentsDicts=[], motifAnchorComps=[],
    )
    with pytest.raises(FrozenInstanceError):
        dummyOut.eigenReport = None  # type: ignore[misc]

    buildCalls = {"count": 0}
    monkeypatch.setattr(
        ref_mod,
        "buildHotSpectralDb",
        lambda **k: buildCalls.__setitem__("count", buildCalls["count"] + 1),
    )
    _, hShort, _, eShort, _ = _runEigenProjection(
        graph=_makeGraph(2), hotDb=None, sphereProf=None, audio=np.zeros(512, dtype=np.float32),
        hallProf=HallAcousticProfile(rt60Sec=0.2, referenceA4Hz=440.0, tuningBins=0.0, tuningCents=0.0),
        preset=loadPreset("solo_piano"), store=SimpleNamespace(countTemplates=lambda p, d: 88),  # type: ignore[arg-type]
        prior=SimpleNamespace(), residualBars=[], cfg=EngineConfig(preset="solo_piano"),  # type: ignore[arg-type]
        codecProfile="none", effectiveDynKey="mf",
    )
    assert buildCalls["count"] == 0 and hShort is None and eShort is None


def test_fx13_3b_state_tensor_forwarding_and_sphere_sync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[FX13.3b] _evalBasisObjective forwards stateTensor AND sphereProf.acousticMix syncs with committed postDnaEigen."""
    capturedStateTensors: list[Any] = []

    def _spyAnalyzeForSync(**kwargs: Any) -> SimpleNamespace:
        capturedStateTensors.append(kwargs.get("stateTensor"))
        isPruned = len(kwargs["graph"].notes) == 3
        return _makeFakeEigen(objAfter=0.18 if isPruned else 0.25, converged=True, trebleDb=-2.0 if isPruned else 4.0)

    class _FakeSphere:
        def __init__(self, mix: dict[str, float]) -> None:
            self.acousticMix = mix

        def model_copy(self, *, update: dict[str, Any]) -> _FakeSphere:
            return _FakeSphere(update["acousticMix"])

        def model_dump(self) -> dict[str, Any]:
            return {"acoustic_mix": dict(self.acousticMix)}

    monkeypatch.setattr(ref_mod, "analyzeEigenAnomaliesAndGaussNewton", _spyAnalyzeForSync)
    monkeypatch.setattr(ref_mod, "applyGaussNewtonToMixTarget", lambda mix, gn: {"trebleShelfDb": gn.trebleShelfDb})
    monkeypatch.setattr(ref_mod, "judgeAnomaliesWithDnaAndPopulis", lambda **k: ([], []))
    monkeypatch.setattr(ref_mod, "applyDnaHarmonicPruning", lambda **k: (_makeGraph(3), 0, 1))

    routingMed = FeatureRoutingPlan(
        presetName="solo_piano", ensembleTier="tier_1b_solo_polyphonic", presetInstrumentCount=2,
        logicalPlayerCount=1, primaryArchetype="hammered_plucked_poly", pitchFrontend="transkun_piano",
        eigenNewtonMode="medium",
    )
    with StateTensor.openRun("fx13_sync", scratchRoot=tmp_path) as z:
        outSync = runEigenAndDnaJudgeStage(
            graph=_makeGraph(4), hotDb=SimpleNamespace(), sphereProf=_FakeSphere({"trebleShelfDb": 0.0}),  # type: ignore[arg-type]
            audio=np.zeros(44100, dtype=np.float32),
            hallProf=HallAcousticProfile(rt60Sec=0.2, referenceA4Hz=440.0, tuningBins=0.0, tuningCents=0.0),
            preset=loadPreset("solo_piano"), store=SimpleNamespace(countTemplates=lambda p, d: 88),  # type: ignore[arg-type]
            prior=SimpleNamespace(), songDna=SimpleNamespace(), residualBars=[], routingPlan=routingMed,  # type: ignore[arg-type]
            cfg=EngineConfig(preset="solo_piano"), codecProfile="none", effectiveDynKey="mf", stateTensor=z,
        )
        assert len(capturedStateTensors) >= 2 and all(st is z for st in capturedStateTensors)
        assert outSync.sphereProf is not None and outSync.sphereProf.acousticMix["trebleShelfDb"] == -2.0
        assert outSync.graph.sphereProfile is not None and outSync.graph.sphereProfile["acoustic_mix"]["trebleShelfDb"] == -2.0
        _ = _evalBasisObjective(
            _makeGraph(3), SimpleNamespace(), loadPreset("solo_piano"),  # type: ignore[arg-type]
            SimpleNamespace(), SimpleNamespace(), [], EngineConfig(preset="solo_piano"),  # type: ignore[arg-type]
            "none", stateTensor=z,
        )
        assert capturedStateTensors[-1] is z


def test_rf17_r3_08_r3_09_pre_eigen_converged_and_pitch_energy_refresh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[RF17 / R3-08 & R3-09] Reject unconverged preEigen, refresh/restore eigenPitchEnergy, and align codecProfile with effectiveDynKey."""
    preset = loadPreset("solo_piano")
    cfg = EngineConfig(preset="solo_piano")

    # R3-08a: preEigen.gaussNewton.converged=False must reject commit even when postObj < preObj and restore eigenPitchEnergy
    unconvPre = _makeFakeEigen(objAfter=5.0, converged=False)
    origEnergy = np.full((2, 88, 4), 1.0, dtype=np.float16)

    def _mutatingPostEval(*a: Any, **k: Any) -> SimpleNamespace:
        if k.get("stateTensor") is not None:
            k["stateTensor"].eigenPitchEnergy = np.full((2, 88, 4), 9.0, dtype=np.float16)
        return _makeFakeEigen(objAfter=0.10, converged=True)

    with monkeypatch.context() as mp:
        mp.setattr(ref_mod, "_evalBasisObjective", _mutatingPostEval)
        with StateTensor.openRun("rf17_rollback", scratchRoot=tmp_path) as zRb:
            zRb.eigenPitchEnergy = origEnergy
            outPre = _tryCommitDnaPruning(
                graph=_makeGraph(4), prunedGraph=_makeGraph(3), dnaSwaps=0, dnaGhosts=1,
                hotDb=SimpleNamespace(), eigenReport=unconvPre, preset=preset,  # type: ignore[arg-type]
                store=SimpleNamespace(), prior=SimpleNamespace(), songDna=SimpleNamespace(),  # type: ignore[arg-type]
                residualBars=[], flaggedNums=[], cfg=cfg, codecProfile="none",
                eigenByokCtx=unconvPre.toAnomalyContext(), dnaJudgmentsDicts=[], motifAnchorComps=[],
                stateTensor=zRb,
            )
            assert len(outPre[0].notes) == 4 and outPre[1] is unconvPre
            assert zRb.eigenPitchEnergy is origEnergy

    # R3-08b & R3-09: eigenPitchEnergy refreshed on Wave 8 commit AND codecProfile aligned with effectiveDynKey
    seenCodecs: list[str] = []

    def _spyAnalyzeEnergy(**kwargs: Any) -> SimpleNamespace:
        seenCodecs.append(str(kwargs["codecProfile"]))
        st = kwargs.get("stateTensor")
        isPruned = len(kwargs["graph"].notes) == 3
        if st is not None:
            st.eigenPitchEnergy = np.full((2, 88, 4), 2.0 if isPruned else 1.0, dtype=np.float16)
        return _makeFakeEigen(objAfter=0.15 if isPruned else 0.25, converged=True)

    monkeypatch.setattr(ref_mod, "analyzeEigenAnomaliesAndGaussNewton", _spyAnalyzeEnergy)
    monkeypatch.setattr(ref_mod, "judgeAnomaliesWithDnaAndPopulis", lambda **k: ([], []))
    monkeypatch.setattr(ref_mod, "applyDnaHarmonicPruning", lambda **k: (_makeGraph(3), 0, 1))
    rp = FeatureRoutingPlan(
        presetName="solo_piano", ensembleTier="tier_1b_solo_polyphonic", presetInstrumentCount=2,
        logicalPlayerCount=1, primaryArchetype="hammered_plucked_poly", pitchFrontend="transkun_piano",
    )
    with StateTensor.openRun("rf17_energy", scratchRoot=tmp_path) as z:
        runEigenAndDnaJudgeStage(
            graph=_makeGraph(4), hotDb=SimpleNamespace(), sphereProf=None,  # type: ignore[arg-type]
            audio=np.zeros(44100, dtype=np.float32),
            hallProf=HallAcousticProfile(rt60Sec=0.2, referenceA4Hz=440.0),
            preset=preset, store=SimpleNamespace(countTemplates=lambda p, d: 88),  # type: ignore[arg-type]
            prior=SimpleNamespace(), songDna=SimpleNamespace(), residualBars=[], routingPlan=rp,  # type: ignore[arg-type]
            cfg=cfg, codecProfile="youtube_aac128", effectiveDynKey="mf@youtube_opus128", stateTensor=z,
        )
        assert z.eigenPitchEnergy is not None and float(z.eigenPitchEnergy[0, 0, 0]) == 2.0
        assert seenCodecs and all(c == "youtube_opus128" for c in seenCodecs), f"Did not align codecProfile to effectiveDynKey: {seenCodecs}"


def test_rf17_r3_10_r6_03_2d_audio_guard_and_cqtcfg_forwarding(monkeypatch: pytest.MonkeyPatch) -> None:
    """[RF17 / R3-10 & R6-03] 2D stereo (2, 44100) passes >=4096 guard; EigenNewton/HybridRefiner/ResidualEvaluator pass cqtCfg=."""
    import ast

    preset = loadPreset("solo_piano")
    cfg = EngineConfig(preset="solo_piano")

    built = {"count": 0}
    monkeypatch.setattr(ref_mod, "buildHotSpectralDb", lambda **k: (built.__setitem__("count", built["count"] + 1) or SimpleNamespace()))
    monkeypatch.setattr(ref_mod, "analyzeEigenAnomaliesAndGaussNewton", lambda **k: _makeFakeEigen(objAfter=0.25, converged=True))
    _runEigenProjection(
        graph=_makeGraph(2), hotDb=None, sphereProf=None, audio=np.zeros((2, 44100), dtype=np.float32),
        hallProf=HallAcousticProfile(rt60Sec=0.2, referenceA4Hz=440.0),
        preset=preset, store=SimpleNamespace(countTemplates=lambda p, d: 88),  # type: ignore[arg-type]
        prior=SimpleNamespace(), residualBars=[], cfg=cfg, codecProfile="none", effectiveDynKey="mf",  # type: ignore[arg-type]
    )
    assert built["count"] == 1, "2D stereo (2, 44100) falsely rejected by len(audio) < 4096"

    for relPath, targetFns in (
        ("engine/spectral/EigenNewton.py", {"loadMultiDynamicBasis", "loadCodecWeights"}),
        ("engine/ropetree/HybridRefiner.py", {"loadCodecWeights"}),
        ("engine/synthesis/ResidualEvaluator.py", {"loadCodecWeights"}),
    ):
        tree = ast.parse(Path(relPath).read_text(encoding="utf-8"))
        matched = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in targetFns
        ]
        assert matched, f"No {targetFns} calls found in {relPath}"
        for call in matched:
            kwNames = {kw.arg for kw in call.keywords}
            assert "cqtCfg" in kwNames, f"{relPath}:{call.lineno} {call.func.attr} missing cqtCfg="


def test_rf3_05_eigen_anomaly_context_serializes_phase_coherence_for_loud_ghost_pruning() -> None:
    """[RF3-05] EigenAnomalyReport.toAnomalyContext() must emit phase_coherence so loud acoustic-vacuum ghosts get pruned."""
    from engine.dna.DNABridge import applyDnaHarmonicPruning, judgeAnomaliesWithDnaAndPopulis
    from engine.spectral.EigenModels import EigenAnomalyReport, SpuriousNoteEigenCandidate
    from engine.spectral.GaussNewtonSolver import GaussNewtonAcousticSolution

    preset = loadPreset("solo_piano")
    ghostNote = NoteEvent(
        instrumentId="piano_rh", midiPitch=66, onsetSec=0.5, offsetSec=1.0,
        velocity=90, rawVelocity=90, confidence=0.85,
    )
    realNote = NoteEvent(
        instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.45,
        velocity=84, rawVelocity=84, confidence=0.92,
    )
    graph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=2.0, notes=[realNote, ghostNote], notesPerInstrument={"piano_rh": 2, "piano_lh": 0},
    )
    report = EigenAnomalyReport(
        gaussNewton=GaussNewtonAcousticSolution(
            alphaDry=1.0, betaWet=0.1, lowShelfDb=0.0, midGainDb=0.0,
            trebleShelfDb=0.0, velocityGamma=1.0, objectiveBefore=0.5,
            objectiveAfter=0.4, relativeImprovementPct=20.0, iterations=3, converged=True,
        ),
        spuriousNoteCandidates=[
            SpuriousNoteEigenCandidate(
                noteIndex=1, measureNumber=1, instrumentId="piano_rh", midiPitch=66,
                onsetSec=0.5, offsetSec=1.0, velocity=90, deficitDb=-15.0,
                h1SupportRatio=0.005, phaseCoherence=0.15, confidence=0.92,
            )
        ],
        barsAudited=1,
    )
    ctx = report.toAnomalyContext()
    assert ctx["spurious_note_candidates"][0].get("phase_coherence") == pytest.approx(0.15, abs=1e-3)

    judgments, _ = judgeAnomaliesWithDnaAndPopulis(graph=graph, eigenByokCtx=ctx, songDna=None)
    assert len(judgments) == 1 and judgments[0].verdict == "confirm_delete"

    pruned, swaps, dels = applyDnaHarmonicPruning(
        graph=graph, preset=preset, judgments=judgments, eigenByokCtx=ctx,
    )
    assert swaps == 0 and dels == 1
    assert len(pruned.notes) == 1 and pruned.notes[0].midiPitch == 60


def test_ghp38_eigen_max_bars_and_populis_judging_without_song_dna(monkeypatch: pytest.MonkeyPatch) -> None:
    """[GHP-38] _EIGEN_MODE_MAX_BARS light=8/targeted_swap=12 and Populis judging runs even when songDna is None."""
    assert ref_mod._EIGEN_MODE_MAX_BARS["light"] == 8
    assert ref_mod._EIGEN_MODE_MAX_BARS["targeted_swap"] == 12

    judgeCalls = {"count": 0}
    monkeypatch.setattr(ref_mod, "analyzeEigenAnomaliesAndGaussNewton", lambda **k: _makeFakeEigen(objAfter=0.20, converged=True))

    def _spyJudge(**kwargs: Any):
        judgeCalls["count"] += 1
        return [], [{"reprise_bar": 2, "anchor_bar": 1}]

    monkeypatch.setattr(ref_mod, "judgeAnomaliesWithDnaAndPopulis", _spyJudge)
    monkeypatch.setattr(ref_mod, "applyDnaHarmonicPruning", lambda **k: (_makeGraph(4), 0, 0))

    rp = FeatureRoutingPlan(
        presetName="solo_piano", ensembleTier="tier_1b_solo_polyphonic", presetInstrumentCount=2,
        logicalPlayerCount=1, primaryArchetype="hammered_plucked_poly", pitchFrontend="transkun_piano",
        eigenNewtonMode="targeted_swap",
    )
    out = runEigenAndDnaJudgeStage(
        graph=_makeGraph(5), hotDb=SimpleNamespace(), sphereProf=None,  # type: ignore[arg-type]
        audio=np.zeros(44100, dtype=np.float32),
        hallProf=HallAcousticProfile(rt60Sec=0.2, referenceA4Hz=440.0),
        preset=loadPreset("solo_piano"), store=SimpleNamespace(countTemplates=lambda p, d: 88),  # type: ignore[arg-type]
        prior=SimpleNamespace(), songDna=None, residualBars=[], routingPlan=rp,  # type: ignore[arg-type]
        cfg=EngineConfig(preset="solo_piano"), codecProfile="none", effectiveDynKey="mf",
    )
    assert judgeCalls["count"] == 1 and len(out.motifAnchorComps) == 1

