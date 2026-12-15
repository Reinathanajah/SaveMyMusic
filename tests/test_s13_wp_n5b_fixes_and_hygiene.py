"""S13 (`WP-N5b`) unit tests: B7, B12, B13, silent except removal, AST headroom & visual anti-regression."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from engine.Config import CQTConfig, EngineConfig, loadPreset
from engine.conductor.RoutingPolicy import FeatureRoutingPlan
from engine.dna.DNASolver import _resolveBarExpression
from engine.dna.Schema import BarFootprintNode
from engine.export.ExportDirectionMaps import _buildPedalMaps
from engine.PipelineRefinement import runByokRefinerStage
from engine.PipelineRMSExport import runClosedLoopRmsCalibration
from engine.refiner.PatchApplier import _applyInpaintedNotes
from engine.refiner.Prompts import InpaintNotePatch, RefinerApplyReport, SymbolicPatchSet
from engine.ropetree.HybridRefiner import _writeSliceXmlPair
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent, ResidualBar, RopeSlice
from engine.spectral.EigenModels import EigenAnomalyReport, GaussNewtonAcousticSolution
from engine.spectral.EigenNewton import _EigenContext, _buildPitchEigenmodes, _evaluateSpuriousNote

ROOT = Path(__file__).resolve().parents[1]


def _mccabe(node: ast.AST) -> int:
    c = 1
    for n in ast.walk(node):
        if isinstance(
            n,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.ExceptHandler,
                ast.With,
                ast.AsyncWith,
                ast.IfExp,
                ast.comprehension,
            ),
        ):
            c += 1
        elif isinstance(n, ast.BoolOp):
            c += len(n.values) - 1
    return c


def test_b7_eigenmodes_no_bassoon_collapse_and_loud_vacuum_ghost() -> None:
    """B7: _buildPitchEigenmodes composites across preset instruments and _evaluateSpuriousNote catches loud vacuum ghosts."""
    nBins = 264
    vBassoon = np.zeros(nBins, dtype=np.float64)
    vBassoon[50] = 1.0
    vViolin = np.zeros(nBins, dtype=np.float64)
    vViolin[150] = 1.0
    wSustain = np.column_stack([vBassoon, vViolin])
    weights = np.ones(nBins, dtype=np.float64)
    keys = [("bassoon", 60), ("violin_1", 60)]
    wPitch, pitchHasCol = _buildPitchEigenmodes(keys, wSustain, weights, nBins)
    assert pitchHasCol[60 - 21]
    # Must contain energy from BOTH bassoon (bin 50) and violin_1 (bin 150), NOT collapsed to bassoon only
    assert wPitch[50, 60 - 21] > 0.5
    assert wPitch[150, 60 - 21] > 0.5
    assert abs(float(np.linalg.norm(wPitch[:, 60 - 21])) - 1.0) < 1e-6

    # Loud vacuum ghost (rawV=90) with zero H1 energy and incoherent phase must NOT be skipped
    class _FakeHotDb:
        def pitchPhaseCoherence(self, midiPitch: int, f0: int, f1: int) -> float:
            return 0.15

    T = 40
    Vo = np.full((nBins, T), 1e-5, dtype=np.float64)
    Vo[10, :] = 1.0  # barPeakObs = 1.0 elsewhere, pitch 72 bin is vacuum
    vPred = np.full((nBins, T), 0.5, dtype=np.float64)
    ctx = _EigenContext(
        hotDb=_FakeHotDb(),  # type: ignore[arg-type]
        Vo=Vo,
        vPred=vPred,
        rSigned=Vo - vPred,
        nBins=nBins,
        T=T,
        wPitch=wPitch,
        pitchHasCol=pitchHasCol,
        fsec=0.02,
        fluxMed=1.0,
        noiseFloor=1e-4,
        bpo=36.0,
        fminHz=27.5,
    )
    rb = ResidualBar(measureNumber=1, startSec=0.0, endSec=1.0, cqtResidual=0.8, confidence=0.2, flagged=True)
    loudGhost = NoteEvent(
        instrumentId="piano_rh",
        midiPitch=72,
        onsetSec=0.2,
        offsetSec=0.5,
        velocity=90,
        rawVelocity=90,
        confidence=0.4,
    )
    cand = _evaluateSpuriousNote(ctx, rb, 0, loudGhost, barPeakObs=1.0, codecProfile="none")
    assert cand is not None, "B7: Loud acoustic-vacuum ghost (rawV=90) must be flagged!"
    assert cand.velocity == 90

    # Genuine loud note with strong H1 energy must NOT be falsely flagged
    b72 = ctx.midiBin(72)
    Vo[max(0, b72 - 1) : min(nBins, b72 + 2), :] = 0.8
    assert _evaluateSpuriousNote(ctx, rb, 0, loudGhost, barPeakObs=1.0, codecProfile="none") is None


def test_b12_byok_rollback_restores_pre_eigen_report() -> None:
    """B12: When BYOK commit rolls back (e.g., unauthorized note drop), runByokRefinerStage restores pre-BYOK eigenReport."""
    preset = loadPreset("solo_piano")
    cfg = EngineConfig()
    cfg.refiner.enabled = True
    n0 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.5, velocity=80, confidence=0.9)
    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.5, offsetSec=0.9, velocity=80, confidence=0.9)
    preGraph = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=[n0, n1])
    # Refined graph drops BOTH notes while claiming spuriousNotesDeleted=0 -> triggers unauthorizedDrop rollback!
    badRefined = preGraph.model_copy(update={"notes": []})
    rep = RefinerApplyReport(rangeFixesApplied=1, spuriousNotesDeleted=0)
    gnBase = dict(
        alphaDry=1.0,
        betaWet=0.2,
        lowShelfDb=0.0,
        midGainDb=0.0,
        trebleShelfDb=0.0,
        velocityGamma=1.0,
        relativeImprovementPct=10.0,
        iterations=3,
        converged=True,
    )
    preEigen = EigenAnomalyReport(
        gaussNewton=GaussNewtonAcousticSolution(objectiveBefore=0.5, objectiveAfter=0.4, **gnBase), barsAudited=1
    )
    postEigen = EigenAnomalyReport(
        gaussNewton=GaussNewtonAcousticSolution(objectiveBefore=0.5, objectiveAfter=0.39, **gnBase), barsAudited=1
    )

    with (
        patch("engine.PipelineRefinement.refineGraphByok", return_value=(badRefined, rep, "mock")),
        patch("engine.PipelineRefinement._evaluateByokGaussNewton", return_value=(False, "", postEigen)),
    ):
        out = runByokRefinerStage(
            graph=preGraph,
            preset=preset,
            cfg=cfg,
            songDna=None,
            universeStore=None,
            hotDb=None,
            eigenReport=preEigen,
            eigenByokCtx=None,
            dnaJudgmentsDicts=[],
            motifAnchorComps=[],
            residualBars=[],
            audio=np.zeros(44100, dtype=np.float32),
            sr=44100,
            store=None,  # type: ignore[arg-type]
            prior=None,  # type: ignore[arg-type]
            codecProfile="none",
            effectiveDynKey="mf",
            pieceStem="test",
        )
    assert len(out.graph.notes) == 2
    assert out.eigenReport is preEigen, "B12: Rolled-back BYOK stage must return preByokEigen, NOT rejected postEigen!"


def test_b13_zero_negative_duration_guards(tmp_path: Path) -> None:
    """B13: Boundary notes in HybridRefiner._writeSliceXmlPair & PatchApplier._applyInpaintedNotes never crash."""
    preset = loadPreset("solo_piano")
    # 1. HybridRefiner slice boundary note where n.onsetSec == s.endSec
    nBoundary = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=2.0, offsetSec=2.4, velocity=80)
    nNormal = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.2, offsetSec=0.6, velocity=80)
    sl = RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=1, startSec=0.0, endSec=2.0, notes=[nNormal, nBoundary])
    graph = CandidateNoteGraph(presetName="solo_piano", durationSec=2.5, tempoBpm=120.0, notes=[nNormal, nBoundary])
    bx, _, cx, _ = _writeSliceXmlPair(sl, [nNormal, nBoundary], graph, preset, None, tmp_path)
    assert bx.exists() and cx.exists()

    # 2. PatchApplier inpaint note whose onsetSec sits past bar.endSec (clampedOff <= clampedOn)
    bar = ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.8, confidence=0.2, flagged=True)
    g2 = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=[nNormal])
    inp = InpaintNotePatch(
        measureNumber=1,
        instrumentId="piano_rh",
        midiPitch=67,
        onsetSec=2.02,
        offsetSec=2.20,
        dynamic="mf",
        reason="boundary",
    )
    notes: list[NoteEvent] = [nNormal]
    rep = RefinerApplyReport()
    _applyInpaintedNotes(g2, notes, {i.id: i for i in preset.instruments}, {1: bar}, [inp], None, rep)
    assert rep.inpaintedNotesAdded == 0
    assert rep.rejectedPatches == 1


def test_pipeline_rms_export_does_not_swallow_ms4_crash(tmp_path: Path) -> None:
    """PipelineRMSExport must propagate MuseScore4 RuntimeError instead of silently returning (graph, 0)."""
    preset = loadPreset("solo_piano")
    cfg = EngineConfig()
    cfg.synthesis.renderDirtySlices = True
    n0 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.5, velocity=80)
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=10.0,
        tempoBpm=120.0,
        notes=[n0],
        beatPlaybackDynamics=["mf", "mf"],
        beatTemposBpm=[120.0, 120.0],
    )
    rp = FeatureRoutingPlan(
        presetName="solo_piano",
        presetInstrumentCount=2,
        logicalPlayerCount=1,
        ensembleTier="tier_1b_solo_polyphonic",
        primaryArchetype="hammered_plucked_poly",
        dominantFrontend="neural_piano_transkun",
    )
    with (
        patch("engine.PipelineRMSExport.exportCandidateGraph", return_value=(tmp_path / "a.musicxml", None)),
        patch("engine.PipelineRMSExport._renderAndMeasureDryWav", side_effect=RuntimeError("MS4 crashed!")),
    ):
        with pytest.raises(RuntimeError, match="MS4 crashed"):
            runClosedLoopRmsCalibration(
                graph=graph,
                audio=np.zeros(44100 * 10, dtype=np.float32),
                sr=44100,
                preset=preset,
                routingPlan=rp,
                xmlOut=tmp_path / "a.musicxml",
                title="Test",
                cfg=cfg,
            )


def test_zero_broad_silent_except_and_ast_headroom() -> None:
    """Verify 0 broad silent `except Exception` in non-vendored engine/, DNABridge CC<=14, UrtextTrackBuilder CC<=12."""
    silentBroad: list[str] = []
    for p in sorted((ROOT / "engine").rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith("engine/neural/transkun/") or rel.startswith("engine/neural/yourmt3/"):
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                isBroad = node.type is None or (isinstance(node.type, ast.Name) and node.type.id == "Exception")
                if not isBroad:
                    continue
                hasReraise = any(isinstance(sub, ast.Raise) for sub in ast.walk(node))
                if not hasReraise:
                    silentBroad.append(f"{rel}:{node.lineno}")
    assert not silentBroad, f"Broad silent `except Exception` blocks remain: {silentBroad}"

    # AST ceilings required for S14 headroom
    ceilings = {
        "engine/dna/DNABridge.py": (550, 14),
        "engine/coupled/UrtextTrackBuilder.py": (550, 12),
        "engine/export/MeasureXMLEmitter.py": (550, 14),
        "engine/dna/DNASolver.py": (550, 15),
    }
    for rel, (maxLoc, maxCc) in ceilings.items():
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert len(src.splitlines()) <= maxLoc, f"{rel} LOC exceeded {maxLoc}"
        tree = ast.parse(src)
        topCc = max(
            (_mccabe(n) for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
            default=0,
        )
        assert topCc <= maxCc, f"{rel} maxCC={topCc} > {maxCc}"


def test_allegro_semplice_guard_and_trackb_bar53_pedal_snap() -> None:
    """Lock S13 fixes: Bar 65 Allegro 'semplice' -> 'con fuoco' (slow Bach stays 'semplice') & Track B Bar 53 pedal snap."""
    fastNode = SimpleNamespace(noteCount=12, startSec=100.0, endSec=101.9)
    assert _resolveBarExpression("bach", [fastNode], tempoBpm=128.0, keyMode="minor") == "con fuoco"  # type: ignore[list-item]
    slowNode = SimpleNamespace(noteCount=8, startSec=0.0, endSec=3.2)
    assert _resolveBarExpression("bach", [slowNode], tempoBpm=75.0, keyMode="major") == "semplice"  # type: ignore[list-item]

    # Track B editorialUrtext=True Bar 52 Beat 4 -> Bar 53 div 6 must snap cleanly to Bar 52 @96 (no Bar 53 collision!)
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=12.0,
        tempoBpm=120.0,
        pedals=[PedalEvent(pedalType="sustain", ccNumber=64, startSec=1.5, endSec=2.12)],
    )
    pedMap, _ = _buildPedalMaps(g, measureDivs=96, totalMeasures=4, divisions=24, editorialUrtext=True)
    assert 1 not in pedMap, f"Late Bar-1 Beat-4 pedal leaked into Bar 2 on Track B: {pedMap}"


def test_zero_static_batch2_banners_present() -> None:
    """All 7 Zero-Static Batch 2 test harnesses explicitly declare STATIC_SNAPSHOT_ONLY = True."""
    batch2 = (
        "tests/test_transition_step2_forensic_fixes.py",
        "tests/test_transition_step3_sphere_and_musescore_adapter.py",
        "tests/test_transition_step4_eigen_newton_byok.py",
        "tests/test_unit1d_gate2_exact_96bars.py",
        "tests/test_unit1e_hybrid_ropetree_dna_loop.py",
        "tests/test_unit1f_form_and_concert_engraving.py",
        "tests/test_gate6_dna_scale.py",
    )
    for rel in batch2:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert "STATIC_SNAPSHOT_ONLY = True" in txt, f"Missing STATIC_SNAPSHOT_ONLY banner in {rel}"
