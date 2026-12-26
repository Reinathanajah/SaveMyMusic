"""S13 (`WP-N5b`) unit tests: B7, B13, silent except removal, AST headroom & visual anti-regression."""
from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from engine.Config import EngineConfig, loadPreset
from engine.conductor.RoutingPolicy import FeatureRoutingPlan
from engine.dna.DNASolver import _barAcousticCharacterSymbol
from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
    LaplaceComplexShard,
)
from engine.export.ExportDirectionMaps import _buildPedalMaps
from engine.PipelineRMSExport import runClosedLoopRmsCalibration
from engine.ropetree.HybridRefiner import _writeSliceXmlPair
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent, ResidualBar, RopeSlice
from engine.spectral.EigenNewton import _EigenContext, _buildPitchEigenmodes, _evaluateSpuriousNote
from tests._xml_helpers import (
    auditMusicxmlDurationConservation,
    extractMusicxmlPitchesByPart,
    parseXmlRootNoNs,
)

ROOT = Path(__file__).resolve().parents[1]

_BRANCH_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ExceptHandler,
    ast.With,
    ast.AsyncWith,
    ast.IfExp,
)

# Explicit narrow parser/optional-import boundary allowlist for single-statement `except ...: pass/continue`
_ALLOWED_NARROW_SILENT_EXCEPTS: frozenset[tuple[str, str, str]] = frozenset({
    ("engine/dna/ScoreParsers.py", "_inferStyleFromPath", "ValueError"),
    ("engine/spectral/NeuralPiano.py", "_resolveTranskunWeightPath", "ImportError"),
})


class _McCabeVisitor(ast.NodeVisitor):
    """Standard McCabe complexity visitor counting comprehension `ifs` without double-counting nested scopes."""

    def __init__(self) -> None:
        self.complexity = 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return  # Nested functions are measured independently, never inflated into outer scope

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self.complexity += len(node.values) - 1
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        self.complexity += 1 + len(node.ifs)
        self.generic_visit(node)

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, _BRANCH_NODES):
            self.complexity += 1
        super().generic_visit(node)


def _mccabe(node: ast.AST) -> int:
    visitor = _McCabeVisitor()
    for stmt in getattr(node, "body", ()):
        visitor.visit(stmt)
    return visitor.complexity


def _isBroadExceptType(excType: ast.expr | None) -> bool:
    if excType is None:
        return True
    if isinstance(excType, ast.Name):
        return excType.id in ("Exception", "BaseException")
    if isinstance(excType, ast.Attribute):
        return excType.attr in ("Exception", "BaseException")
    if isinstance(excType, ast.Tuple):
        return any(_isBroadExceptType(elt) for elt in excType.elts)
    return False


def _hasUnconditionalRaise(body: list[ast.stmt]) -> bool:
    """Return True iff the handler body executes an unconditional top-level `raise` before any early exit."""
    for stmt in body:
        if isinstance(stmt, (ast.Return, ast.Break, ast.Continue)):
            return False
        if isinstance(stmt, ast.Raise):
            return True
    return False


def _isSilentBroadHandler(handler: ast.ExceptHandler) -> bool:
    """Catch bare `except:`, `Exception`, `BaseException`, `builtins.Exception`, and early-exit-before-raise bypasses."""
    return _isBroadExceptType(handler.type) and not _hasUnconditionalRaise(handler.body)


def _isSingleStmtSilentHandler(handler: ast.ExceptHandler) -> bool:
    return len(handler.body) == 1 and isinstance(handler.body[0], (ast.Pass, ast.Continue))


def _makeBarFootprint(noteCount: int, startSec: float, endSec: float) -> BarFootprintNode:
    return BarFootprintNode(
        pieceId="s13_unit",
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


def test_b7_eigenmodes_no_bassoon_collapse_and_loud_vacuum_ghost() -> None:
    """B7: _buildPitchEigenmodes composites across preset instruments and _evaluateSpuriousNote catches loud vacuum ghosts."""
    nBins = 264
    vBassoon = np.zeros(nBins, dtype=np.float64)
    vBassoon[50] = 1.0
    vViolin = np.zeros(nBins, dtype=np.float64)
    vViolin[150] = 1.0
    wSustain = np.column_stack([vBassoon, vViolin])
    weights = np.ones(nBins, dtype=np.float64)
    keys = [("bassoon", 60), ("violin", 60)]
    wPitch, pitchHasCol = _buildPitchEigenmodes(keys, wSustain, weights, nBins)
    assert pitchHasCol[60 - 21]
    # Must contain energy from BOTH bassoon (bin 50) and violin (bin 150), NOT collapsed to bassoon only
    assert wPitch[50, 60 - 21] > 0.5
    assert wPitch[150, 60 - 21] > 0.5
    assert abs(float(np.linalg.norm(wPitch[:, 60 - 21])) - 1.0) < 1e-6

    # Loud vacuum ghost (rawV=90) with zero H1 energy and incoherent phase (0.15) must NOT be skipped
    class _FakeHotDb:
        def __init__(self, coherence: float) -> None:
            self.coherence = coherence

        def pitchPhaseCoherence(self, midiPitch: int, f0: int, f1: int) -> float:
            return self.coherence

    T = 40
    Vo = np.full((nBins, T), 1e-5, dtype=np.float64)
    Vo[10, :] = 1.0  # barPeakObs = 1.0 elsewhere, pitch 72 bin is vacuum
    vPred = np.full((nBins, T), 0.5, dtype=np.float64)
    hotDb = _FakeHotDb(coherence=0.15)
    ctx = _EigenContext(
        hotDb=hotDb,  # type: ignore[arg-type]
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

    # Genuine loud note with strong H1 energy AND coherent phase (0.95) must NOT be falsely flagged
    hotDb.coherence = 0.95
    b72 = ctx.midiBin(72)
    Vo[max(0, b72 - 1) : min(nBins, b72 + 2), :] = 0.8
    assert _evaluateSpuriousNote(ctx, rb, 0, loudGhost, barPeakObs=1.0, codecProfile="none") is None


def test_b13_zero_negative_duration_guards(tmp_path: Path) -> None:
    """B13: Boundary notes in HybridRefiner._writeSliceXmlPair emit valid, conserved MusicXML without 0-duration notes."""
    preset = loadPreset("solo_piano")
    # HybridRefiner slice boundary note where n.onsetSec == s.endSec
    nBoundary = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=2.0, offsetSec=2.4, velocity=80)
    nNormal = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.2, offsetSec=0.6, velocity=80)
    sl = RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=1, startSec=0.0, endSec=2.0, notes=[nNormal, nBoundary])
    graph = CandidateNoteGraph(presetName="solo_piano", durationSec=2.5, tempoBpm=120.0, notes=[nNormal, nBoundary])
    bx, _, cx, _ = _writeSliceXmlPair(sl, [nNormal, nBoundary], graph, preset, None, tmp_path)
    assert bx.exists() and cx.exists()

    for label, xmlPath in (("base", bx), ("cand", cx)):
        audit = auditMusicxmlDurationConservation(xmlPath)
        assert audit["durErr"] == 0, f"{label} slice XML duration errors: {audit['errors']}"
        root = parseXmlRootNoNs(xmlPath)
        nonGraceDurs = [
            int(n.findtext("duration") or "0")
            for n in root.findall(".//note")
            if n.find("grace") is None
        ]
        assert nonGraceDurs and all(d > 0 for d in nonGraceDurs), f"{label} XML contains <=0 duration: {nonGraceDurs}"
        byPart = extractMusicxmlPitchesByPart(xmlPath)
        allPitches = [p for evs in byPart.values() for p, _ in evs]
        assert 64 in allPitches, f"{label} slice XML dropped valid in-slice note E4 (64): {allPitches}"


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
        beatPlaybackDynamics=["mf"] * 20,
        beatTemposBpm=[120.0] * 20,
    )
    rp = FeatureRoutingPlan(
        presetName="solo_piano",
        presetInstrumentCount=2,
        logicalPlayerCount=1,
        ensembleTier="tier_1b_solo_polyphonic",
        primaryArchetype="hammered_plucked_poly",
        pitchFrontend="transkun_piano",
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


def _verifyAstDetectorsSelfCheck() -> None:
    nestedTree = ast.parse("def outer():\n    def inner(x):\n        if x > 0 and x < 10:\n            return 1\n        return 0\n    return inner\n")
    outerFn = nestedTree.body[0]
    innerFn = outerFn.body[0]  # type: ignore[attr-defined]
    assert _mccabe(outerFn) == 1 and _mccabe(innerFn) == 3

    # R8-11: comprehension `ifs` must be counted in _McCabeVisitor (1 base + 1 gen + 2 ifs = 4)
    compFn = ast.parse("def f(xs):\n    return [x for x in xs if x > 0 if x < 10]\n").body[0]
    assert _mccabe(compFn) == 4, f"Comprehension ifs undercounted: {_mccabe(compFn)}"

    badSnippets = (
        "try:\n    x()\nexcept BaseException:\n    pass\n",
        "try:\n    x()\nexcept builtins.Exception:\n    pass\n",
        "try:\n    x()\nexcept (Exception, ValueError):\n    pass\n",
        "try:\n    x()\nexcept Exception:\n    if False:\n        raise\n",
        "try:\n    x()\nexcept Exception:\n    return None\n    raise\n",
        "try:\n    x()\nexcept:\n    pass\n",
    )
    for snip in badSnippets:
        handler = next(n for n in ast.walk(ast.parse(snip)) if isinstance(n, ast.ExceptHandler))
        assert _isSilentBroadHandler(handler), f"Missed silent broad handler in:\n{snip}"

    okHandler = next(
        n
        for n in ast.walk(ast.parse("try:\n    x()\nexcept Exception:\n    log()\n    raise\n"))
        if isinstance(n, ast.ExceptHandler)
    )
    assert not _isSilentBroadHandler(okHandler)


def _auditEngineFileHygiene(
    rel: str, src: str, strictCcCeilings: dict[str, int]
) -> tuple[list[str], list[str], list[str], list[str]]:
    locViolations: list[str] = []
    ccViolations: list[str] = []
    silentBroad: list[str] = []
    silentSingle: list[str] = []
    nLines = len(src.splitlines())
    if nLines > 550:
        locViolations.append(f"{rel}: LOC={nLines} > 550")
    tree = ast.parse(src)
    maxAllowedCc = strictCcCeilings.get(rel, 15)
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ccVal = _mccabe(fn)
            if ccVal > maxAllowedCc:
                ccViolations.append(f"{rel}:{fn.lineno} {fn.name} CC={ccVal} > {maxAllowedCc}")
            for sub in ast.walk(fn):
                if isinstance(sub, ast.ExceptHandler) and _isSingleStmtSilentHandler(sub):
                    excLabel = ast.unparse(sub.type) if sub.type is not None else "bare"
                    if (rel, fn.name, excLabel) not in _ALLOWED_NARROW_SILENT_EXCEPTS:
                        silentSingle.append(f"{rel}:{sub.lineno} {fn.name} except {excLabel}")
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and _isSilentBroadHandler(node):
            silentBroad.append(f"{rel}:{node.lineno}")
    return locViolations, ccViolations, silentBroad, silentSingle


def test_zero_broad_silent_except_and_ast_headroom() -> None:
    """[RF20 / R8-11 & R8-12] Global non-vendored engine/ audit: 0 silent excepts, LOC<=550, and CC<=15 everywhere."""
    _verifyAstDetectorsSelfCheck()
    strictCcCeilings = {
        "engine/dna/DNABridge.py": 14,
        "engine/coupled/UrtextTrackBuilder.py": 12,
        "engine/export/MeasureXMLEmitter.py": 14,
    }
    locBad: list[str] = []
    ccBad: list[str] = []
    broadBad: list[str] = []
    singleBad: list[str] = []
    for p in sorted((ROOT / "engine").rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith("engine/neural/transkun/") or rel.startswith("engine/neural/yourmt3/"):
            continue
        lb, cb, bb, sb = _auditEngineFileHygiene(rel, p.read_text(encoding="utf-8"), strictCcCeilings)
        locBad.extend(lb)
        ccBad.extend(cb)
        broadBad.extend(bb)
        singleBad.extend(sb)
    assert not broadBad, f"Broad silent `except` blocks remain: {broadBad}"
    assert not singleBad, f"Unallowlisted single-stmt silent `except pass/continue` remain: {singleBad}"
    assert not locBad, f"Non-vendored engine/ LOC > 550 violations: {locBad}"
    assert not ccBad, f"Non-vendored engine/ McCabe CC violations: {ccBad}"


def test_allegro_semplice_guard_and_trackb_bar53_pedal_snap() -> None:
    """Lock S13 fixes: Bar 65 Allegro 'semplice' -> 'con fuoco' (slow Bach stays 'semplice') & Track B Bar 53 pedal snap."""
    fastNode = _makeBarFootprint(noteCount=18, startSec=100.0, endSec=101.9)
    assert _barAcousticCharacterSymbol("bach", [fastNode], tempoBpm=128.0, keyMode="minor") != "semplice"
    slowNode = _makeBarFootprint(noteCount=8, startSec=0.0, endSec=3.2)
    assert _barAcousticCharacterSymbol("bach", [slowNode], tempoBpm=75.0, keyMode="major") == "semplice"

    # Track B editorialUrtext=True Bar 52 Beat 4 -> Bar 53 div 6 must snap cleanly to Bar 52 @96 (no Bar 53 collision!)
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=12.0,
        tempoBpm=120.0,
        pedals=[PedalEvent(pedalType="sustain", ccNumber=64, startSec=1.5, endSec=2.12)],
    )
    pedMap, _ = _buildPedalMaps(g, measureDivs=96, totalMeasures=4, divisions=24, editorialUrtext=True)
    assert 1 not in pedMap, f"Late Bar-1 Beat-4 pedal leaked into Bar 2 on Track B: {pedMap}"
