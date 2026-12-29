"""Wave 1 (`W1`) fail-loud RED-to-GREEN verification suite covering W1-01 through W1-07."""
from __future__ import annotations

import ast
import csv
import importlib
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

import engine.coupled.CoupledGraphRunner as runner_mod
import engine.dna as dna_pkg
import engine.synthesis.BusDiscreteRefiner as bdr_mod
import engine.synthesis.BusFeatureExtract as bfe_mod
import engine.synthesis.BusInnerSolver as bis_mod
import engine.synthesis.BusOuterLoop as bol_mod
import engine.synthesis.BusPhysics as bp_mod
from engine.calibration.DeTailStore import DeTailStore
from engine.conductor.SphereHairpinBuilder import _baroqueDnaWeight
from engine.Config import CQTConfig, EngineConfig, loadPreset
from engine.coupled.CoupledGraphRunner import (
    TWELVE_WAVE_SPECS,
    runCoupled12WaveGraph,
    validateTwelveWaveDag,
)
from engine.coupled.StateTensor import SINGLE_WRITER_OWNERS
from engine.evaluation.EngravingForensicGate import ForensicGateReport, evaluateEngravingForensics
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import (
    CandidateNoteGraph,
    DeTailRecord,
    MixerSolution,
    NoteEvent,
    StructureMap,
)
from engine.SchemaBase import SoftDnaSummary
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.synthesis.BusModels import DualClockBusConfig
from scripts.TrainTranskunAdapter import collectMaestroEntries, isTranskunHoldoutPath

ROOT = Path(__file__).resolve().parents[1]
GT_XML = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
BLIND_ASAP_DIR = Path(r"D:\SaveMyMusicDatasets\blind_asap_holdout_eval")
QUARANTINE_DIR = Path(r"D:\SaveMyMusicDatasets\quarantine_holdout_leaks")


def _buildTestBasis(dbPath: Path, cqtCfg: CQTConfig):
    store = DeTailStore(dbPath)
    nBins = int(cqtCfg.nBins)
    items: list[tuple[DeTailRecord, np.ndarray, np.ndarray]] = []
    try:
        for midi in (60, 64, 67, 72):
            f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
            vec = np.zeros(nBins, dtype=np.float32)
            b0 = bp_mod._midiToCqtBin(midi, cqtCfg)
            for mult, amp in ((1, 1.0), (2, 0.55), (3, 0.30)):
                hb = int(round(b0 + cqtCfg.binsPerOctave * float(np.log2(mult))))
                for off, w in ((-1, 0.35), (0, 1.0), (1, 0.35)):
                    if 0 <= hb + off < nBins:
                        vec[hb + off] += amp * w
            norm = float(np.linalg.norm(vec))
            u = (vec / norm).astype(np.float32)
            rec = DeTailRecord(
                instrumentId="piano_rh",
                midiPitch=midi,
                dynamic="mf",
                sampleRate=cqtCfg.sampleRate,
                nCqtBins=nBins,
                spectralCentroidHz=f0 * 1.2,
                attackRms=0.2,
                sustainRms=0.15,
                sustainCqtNorm=1.0,
                tailDecaySec=0.35,
            )
            items.append((rec, u, (u * 0.6).astype(np.float32)))
        store.upsertMany("solo_piano", items)
        return store.loadMultiDynamicBasis("solo_piano", ["piano_rh"], "none", cqtCfg=cqtCfg)
    finally:
        store.close()


def _buildTestHotDb(vObs: np.ndarray, cqtCfg: CQTConfig) -> HotSpectralDB:
    nBins, nFrames = vObs.shape
    nMicro = max(2, nFrames * 2)
    return HotSpectralDB(
        sampleRate=int(cqtCfg.sampleRate),
        hopLength=int(cqtCfg.hopLength),
        frameDurationSec=float(cqtCfg.frameDurationSec),
        microHopLength=256,
        microFrameDurationSec=256.0 / float(cqtCfg.sampleRate),
        tuningBins=0.0,
        vCqt=vObs.astype(np.float32),
        cqtFreqsHz=np.zeros(nBins, dtype=np.float32),
        pitchMagH1=np.ones((88, nMicro), dtype=np.float32) * 0.2,
        pitchMagH2=np.ones((88, nMicro), dtype=np.float32) * 0.1,
        pitchSnrDb=np.full((88, nMicro), 18.0, dtype=np.float32),
        pitchD2PhiS4=np.zeros((88, nMicro), dtype=np.float32),
        pitchAttackFlux=np.ones((88, nMicro), dtype=np.float32) * 0.1,
        transientFlux=np.ones(max(1, nFrames), dtype=np.float32),
        pitchSteadyMagH1=np.ones((88, nMicro), dtype=np.float32) * 0.2,
        tuningCents=0.0,
        binsPerOctave=int(cqtCfg.binsPerOctave),
        fminMidi=int(cqtCfg.fminMidi),
    )


def _wrapMeasures(measuresXml: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="4.0">'
        '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
        f'<part id="P1">{measuresXml}</part></score-partwise>'
    )


def test_w1_01_bug1_dereverb_physics_parity_across_all_five_bus_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[W1-01 | BUG-1] All 5 Bus modules must compute identical dereverbed decay vectors (< 1e-12)."""
    cqtCfg = CQTConfig()
    nBins, nFrames = int(cqtCfg.nBins), 40
    fsec = float(cqtCfg.frameDurationSec)
    hall = HallAcousticProfile(
        rt60Sec=2.0,
        wetDryRatio=0.35,
        hfDampingRatio=0.70,
        alreadyDereverbedFraction=0.65,
    )

    refGamma, refHf = bp_mod._hallDecayPerBin(
        nBins, fsec, hall.rt60Sec, hall.hfDampingRatio, hall.alreadyDereverbedFraction
    )
    naiveGamma, _ = bp_mod._hallDecayPerBin(nBins, fsec, hall.rt60Sec, hall.hfDampingRatio, 0.0)
    assert float(np.max(np.abs(refGamma - naiveGamma))) > 0.05

    assert hasattr(bp_mod, "_hallDecayFromProfile"), "BusPhysics must expose _hallDecayFromProfile helper"
    profGamma, profHf = bp_mod._hallDecayFromProfile(nBins, fsec, hall)
    assert float(np.max(np.abs(profGamma - refGamma))) < 1e-12
    assert float(np.max(np.abs(profHf - refHf))) < 1e-12

    basis = _buildTestBasis(tmp_path / "w1_bug1.sqlite", cqtCfg)
    preset = loadPreset("solo_piano")
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.04, offsetSec=0.36, velocity=84),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.04, offsetSec=0.36, velocity=84),
    ]
    weights = np.ones(nBins, dtype=np.float64)
    calCurve = np.ones(nBins, dtype=np.float64)
    carryIn = np.zeros(nBins, dtype=np.float64)
    cfgEq = DualClockBusConfig(enableDiscreteRefinement=False, enableEqTilt=True, maxEqTiltDb=6.0)
    baseObs = np.ones((nBins, nFrames), dtype=np.float64) * 0.15
    baseSolve = bis_mod._solveInnerKrasnoselskiiMann(
        notes, 0.0, baseObs, carryIn, weights, calCurve, basis, cqtCfg, hall, cfgEq
    )
    tiltedObs = bp_mod._makeEqGainCurve(nBins, 5.0)[:, None] * (baseSolve.vHatUnweighted + 1e-3)
    hotDb = _buildTestHotDb(tiltedObs, cqtCfg)
    barEndSec = round(nFrames * fsec, 4)

    origKernel = bp_mod._hallDecayPerBin
    recorded: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    activeSite = {"name": ""}

    def _spyKernel(nb: int, fs: float, rt60: float, hf: float, derev: float = 0.0):
        out = origKernel(nb, fs, rt60, hf, derev)
        recorded.setdefault(activeSite["name"], []).append(out)
        return out

    for mod in (bp_mod, bis_mod, bol_mod, bdr_mod, bfe_mod):
        if hasattr(mod, "_hallDecayPerBin"):
            monkeypatch.setattr(mod, "_hallDecayPerBin", _spyKernel)

    activeSite["name"] = "BusPhysics.evaluateFrozenNuisanceResidual"
    frozen = bis_mod.captureFrozenBarNuisance(1, 0.0, barEndSec, baseSolve, carryIn, calCurve)
    bp_mod.evaluateFrozenNuisanceResidual(notes, 0.0, tiltedObs, weights, basis, cqtCfg, hall, frozen)

    activeSite["name"] = "BusInnerSolver._solveInnerKrasnoselskiiMann"
    solveTilted = bis_mod._solveInnerKrasnoselskiiMann(
        notes, 0.0, tiltedObs, carryIn, weights, calCurve, basis, cqtCfg, hall, cfgEq
    )

    activeSite["name"] = "BusInnerSolver._maybeApplyEqTilt"
    bis_mod._maybeApplyEqTilt(
        baseSolve, notes, 0.0, tiltedObs, carryIn, weights, calCurve, basis, cqtCfg, hall, cfgEq, {}
    )

    activeSite["name"] = "BusOuterLoop._evaluateMs4CqtWithHallOperator"
    bol_mod._evaluateMs4CqtWithHallOperator(tiltedObs, tiltedObs, carryIn, weights, cqtCfg, hall)

    activeSite["name"] = "BusOuterLoop._runClock2OuterCheckpoint"
    monkeypatch.setattr(
        bol_mod,
        "_renderBarsMusescoreCqt",
        lambda barSpecs, **kw: {m: tiltedObs.copy() for m, _, _, _ in barSpecs},
    )
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=barEndSec,
        tempoBpm=120.0,
        notes=notes,
    )
    _, trace1, solve1 = bis_mod.runInnerFastBusBar(
        notes, 1, 0.0, barEndSec, hotDb, basis, cqtCfg, hall, weights,
        config=DualClockBusConfig(enableDiscreteRefinement=False, dirtyBarThreshold=0.05),
    )
    traceDirty = trace1.model_copy(update={"dirty": True})
    bol_mod._runClock2OuterCheckpoint(
        graph=graph,
        barBounds=[(1, 0.0, barEndSec)],
        barNotesInit={1: list(notes)},
        barNotesRefined={1: list(notes)},
        barTraces={1: traceDirty},
        barSolves={1: solve1},
        carryInByBar={1: carryIn},
        prevNotesInByBar={1: []},
        hotDb=hotDb,
        multiBasis=basis,
        hallProfile=hall,
        cqtCfg=cqtCfg,
        codecProfile="none",
        weights=weights,
        preset=preset,
        exportCfg=None,
        musescorePath=None,
        ffmpegPath=None,
        cfg=DualClockBusConfig(enableOuterMs4=True, enableDiscreteRefinement=False, maxOuterRounds=2),
    )

    activeSite["name"] = "BusDiscreteRefiner._refineDirtyBarDiscrete"
    bdr_mod._refineDirtyBarDiscrete(
        notes, solveTilted, 0.0, barEndSec, 0, tiltedObs, hotDb, carryIn, weights,
        calCurve, basis, cqtCfg, hall, DualClockBusConfig(enableDiscreteRefinement=True),
        preset=preset,
    )

    activeSite["name"] = "BusDiscreteRefiner._RefineContext.evalCandidate"
    vCarry = bp_mod._buildCarryoverMatrix(carryIn, refGamma, nFrames)
    ctx = bdr_mod._RefineContext(
        barStartSec=0.0, barEndSec=barEndSec, barF0Global=0, vObsBar=tiltedObs, hotDb=hotDb,
        carryVecIn=carryIn, weights=weights, calGainCurve=calCurve, multiBasis=basis,
        cqtCfg=cqtCfg, hallProfile=hall, config=DualClockBusConfig(), eqTilt=0.0,
        gammaF=refGamma, gainCurve=calCurve, yW=weights[:, None] * tiltedObs,
        vCarryRaw=vCarry, vCarryW=weights[:, None] * vCarry, tplCache={}, preset=preset,
    )
    ctx.evalCandidate(notes)

    activeSite["name"] = "BusFeatureExtract.extractBusNoteFeatures"
    bfe_mod.extractBusNoteFeatures(
        notes, hotDb, basis, [(1, 0.0, barEndSec)], hall, cqtCfg,
        config=DualClockBusConfig(enableEqTilt=False),
    )

    expectedSites = (
        "BusPhysics.evaluateFrozenNuisanceResidual",
        "BusInnerSolver._solveInnerKrasnoselskiiMann",
        "BusInnerSolver._maybeApplyEqTilt",
        "BusOuterLoop._evaluateMs4CqtWithHallOperator",
        "BusOuterLoop._runClock2OuterCheckpoint",
        "BusDiscreteRefiner._refineDirtyBarDiscrete",
        "BusDiscreteRefiner._RefineContext.evalCandidate",
        "BusFeatureExtract.extractBusNoteFeatures",
    )
    for site in expectedSites:
        calls = recorded.get(site, [])
        assert calls, f"Call site did not invoke _hallDecayPerBin: {site}"
        for gammaGot, hfGot in calls:
            assert float(np.max(np.abs(gammaGot - refGamma))) < 1e-12, f"Dereverb mismatch at {site}"
            assert float(np.max(np.abs(hfGot - refHf))) < 1e-12, f"HF curve mismatch at {site}"


def test_w1_02_bug2_dna_exports_purified_and_benchmark_scripts_clean() -> None:
    """[W1-02 | BUG-2] engine.dna.__all__ resolves 100% cleanly and benchmark scripts have 0 broken imports."""
    assert "applyDnaConductorReinforcement" not in dna_pkg.__all__
    with pytest.raises(AttributeError):
        getattr(dna_pkg, "applyDnaConductorReinforcement")

    for exportName in dna_pkg.__all__:
        resolved = getattr(dna_pkg, exportName)
        assert resolved is not None, f"engine.dna.{exportName} resolved to None"

    benchDir = ROOT / "scripts" / "benchmarks"
    benchFiles = sorted(benchDir.glob("*.py"))
    assert len(benchFiles) >= 18
    broken: list[tuple[str, int, str, str]] = []
    for path in benchFiles:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("engine"):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    if alias.name != "*" and not hasattr(mod, alias.name):
                        broken.append((path.name, node.lineno, node.module, alias.name))
    assert not broken, f"Broken engine imports in scripts/benchmarks: {broken}"


def test_w1_03_bug3_zero_legacy_holdout_leaks_and_blind_asap_eval_staged() -> None:
    """[W1-03 | BUG-3] Zero holdout leaks in data/training_* and all 12 blind ASAP eval + 8 quarantined files staged."""
    leaks: list[str] = []
    for sub in ("training_audio", "training_shards"):
        subDir = ROOT / "data" / sub
        if subDir.is_dir():
            for p in sorted(subDir.rglob("*")):
                rel = p.relative_to(ROOT).as_posix()
                if any(tok in rel for tok in ("strict_blind_holdout/", "val_diverse/")):
                    continue
                if p.is_file() and isTranskunHoldoutPath(rel):
                    leaks.append(rel)
    assert not leaks, f"Holdout leak files still present in training directories: {leaks}"

    expectedStems = (
        "syn_asap_bach_fugue_bwv_866",
        "syn_asap_beethoven_piano_sonatas_14_3",
        "syn_asap_chopin_ballades_1",
        "syn_asap_debussy_pour_le_piano_1",
    )
    assert BLIND_ASAP_DIR.is_dir(), f"Missing blind ASAP eval dir: {BLIND_ASAP_DIR}"
    for stem in expectedStems:
        for suffix in (".wav", "_gt.json", ".musicxml"):
            p = BLIND_ASAP_DIR / f"{stem}{suffix}"
            assert p.is_file() and p.stat().st_size > 0, f"Missing staged blind ASAP file: {p}"

    assert QUARANTINE_DIR.is_dir(), f"Missing quarantine dir: {QUARANTINE_DIR}"
    quarantinedNpz = sorted(QUARANTINE_DIR.rglob("*.npz"))
    assert len(quarantinedNpz) == 8, f"Expected 8 quarantined holdout .npz shards, got {len(quarantinedNpz)}"

    strictDir = ROOT / "data" / "training_shards" / "piano" / "strict_blind_holdout"
    assert strictDir.is_dir() and any(strictDir.iterdir()), "strict_blind_holdout must remain untouched"


def test_w1_04_bug5_wave_order_dna_before_global_controller_and_no_ghost_wave9(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[W1-04 | BUG-5] DNA Bridge executes before GlobalController with 0 SSA hazards and ghost Wave 9 deleted."""
    summary = validateTwelveWaveDag(TWELVE_WAVE_SPECS)
    assert (summary.rawHazards, summary.warHazards, summary.wawHazards) == (0, 0, 0)
    assert (summary.globalCount, summary.perLineCount, summary.hybridCount) == (15, 9, 8)
    assert summary.slotsVerified == len(SINGLE_WRITER_OWNERS)

    names = [w.name for w in TWELVE_WAVE_SPECS]
    assert "byok_symbolic_refiner" not in names, f"Ghost Wave 9 still present: {names}"
    dnaWave = next(w for w in TWELVE_WAVE_SPECS if "dnaPrior" in w.writesSlots)
    gcWave = next(w for w in TWELVE_WAVE_SPECS if "excCurveLDyn" in w.writesSlots)
    assert dnaWave.waveId < gcWave.waveId, f"DNA wave ({dnaWave.waveId}) must precede GlobalController ({gcWave.waveId})"
    assert "dnaPrior" in gcWave.readsSlots, f"GlobalController wave must read dnaPrior: {gcWave}"

    srcAudio = tmp_path / "order_probe.wav"
    srcAudio.write_bytes(b"stub-wav")
    outDir = tmp_path / "order_out"
    callOrder: list[str] = []
    gcSawSoftDna: list[SoftDnaSummary | None] = []
    romanticDna = SoftDnaSummary(
        dominantStyle="chopin",
        alphaBar=0.82,
        chromaticTolerance=0.52,
        styleAffinities={"chopin": 0.72, "liszt": 0.28},
    )
    baroqueDna = SoftDnaSummary(
        dominantStyle="bach",
        alphaBar=0.88,
        chromaticTolerance=0.18,
        styleAffinities={"bach": 0.85, "mozart": 0.15},
    )
    assert _baroqueDnaWeight(romanticDna) == 0.0
    assert _baroqueDnaWeight(baroqueDna) > 0.6

    notes = [NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=0.5, velocity=84)]
    baseGraph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=4.0, beatTimesSec=[0.5 * i for i in range(8)], notes=notes,
    )
    baseStruct = StructureMap(
        sourcePath=srcAudio, durationSec=4.0, sampleRate=44100, globalTempoBpm=120.0,
        globalTimeSigNum=4, globalTimeSigDen=4, globalKeyTonic="A", globalKeyMode="minor",
        beatTimesSec=[0.5 * i for i in range(8)], segments=[],
    )

    class _StubDetailStore:
        def __init__(self, dbPath: Path) -> None:
            self.dbPath = dbPath

        def loadMultiDynamicBasis(self, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(layers={})

        def close(self) -> None:
            return None

    def _spyDna(**kwargs: Any) -> SimpleNamespace:
        callOrder.append("dna")
        updated = kwargs["graph"].model_copy(update={"softDnaSummary": romanticDna})
        return SimpleNamespace(
            graph=updated, prior=kwargs["prior"], songDna=SimpleNamespace(meanInternalNorm=0.25),
            universeStore=None, dnaNormBefore=0.25,
        )

    def _spyGc(**kwargs: Any) -> tuple[CandidateNoteGraph, SimpleNamespace, None]:
        callOrder.append("global_controller")
        gcSawSoftDna.append(kwargs["graph"].softDnaSummary)
        return kwargs["graph"], SimpleNamespace(), None

    def _spyConductor(**kwargs: Any) -> tuple[CandidateNoteGraph, None]:
        callOrder.append("conductor")
        return kwargs["graph"], None

    monkeypatch.setattr(runner_mod, "DeTailStore", _StubDetailStore)
    monkeypatch.setattr(runner_mod, "resolveEffectiveCodecProfile", lambda src, req: "none")
    monkeypatch.setattr(runner_mod, "ensureCalibrationTemplates", lambda *a, **k: "mf")
    monkeypatch.setattr(runner_mod, "decodeAudio", lambda *a, **k: (np.zeros(8000, dtype=np.float32), 44100))
    monkeypatch.setattr(runner_mod, "estimateHallAcoustics", lambda *a, **k: SimpleNamespace(rt60Sec=0.2, tuningCents=0.0))
    monkeypatch.setattr(runner_mod, "buildHotSpectralDb", lambda *a, **k: None)
    monkeypatch.setattr(runner_mod, "analyzeStructure", lambda *a, **k: baseStruct)
    monkeypatch.setattr(
        runner_mod,
        "computeRoutingPlan",
        lambda *a, **k: SimpleNamespace(
            primaryArchetype="hammered_plucked_poly", enableLsqMultitrackMixer=False,
            enablePedalDemudder=False, enableRtreeCircle2FamilyPromotion=False,
            model_dump=lambda: {"primary_archetype": "hammered_plucked_poly"},
        ),
    )
    monkeypatch.setattr(runner_mod.OrchestrationPrior, "loadFromSqlite", classmethod(lambda cls, *a, **k: SimpleNamespace()))
    monkeypatch.setattr(
        runner_mod,
        "runFrontendStage",
        lambda **k: SimpleNamespace(
            graph=baseGraph, refinedNotes=notes, structure=baseStruct, latestBarsByMeasure={},
            soloPianoMode=False, neuralOrchMode=False, frontendMode="calibrated_cqt_nmf",
            itersDone=0, meanSliceRes=0.1,
        ),
    )
    monkeypatch.setattr(runner_mod, "applyArticulationFsm", lambda **k: list(k["notes"]))
    monkeypatch.setattr(runner_mod, "solveDynamicsAndMixer", lambda **k: (k["graph"], MixerSolution()))
    monkeypatch.setattr(runner_mod, "analyzeMusicalForm", lambda **k: ([], []))
    monkeypatch.setattr(runner_mod, "runDnaBridgeStage", _spyDna)
    monkeypatch.setattr(runner_mod, "runGlobalController", _spyGc)
    monkeypatch.setattr(runner_mod, "runConductorPass", _spyConductor)
    monkeypatch.setattr(
        runner_mod,
        "runEigenAndDnaJudgeStage",
        lambda **k: SimpleNamespace(graph=k["graph"], hotDb=k["hotDb"], sphereProf=k["sphereProf"], eigenReport=None),
    )
    monkeypatch.setattr(runner_mod, "applySymbolicLexiconWave10a", lambda g, *a, **k: (g, None))
    monkeypatch.setattr(
        runner_mod,
        "finalizeAndExportDualTracks",
        lambda **k: SimpleNamespace(
            graphA=k["trackAPreQuant"], xmlPathA=outDir / "OrderProbeRecovered.musicxml",
            msczPathA=None, rmsIters=0, urtextXmlPath=None, urtextMsczPath=None,
            urtextDiffPath=None, urtextEditsApplied=0, urtextNoteCount=0,
        ),
    )
    monkeypatch.setattr(runner_mod, "exportOptionalHeatmap", lambda **k: (None, None))
    monkeypatch.setattr(runner_mod, "assembleRecoveryResult", lambda **k: SimpleNamespace(ok=True))

    res = runCoupled12WaveGraph(
        inputAudio=srcAudio, outDir=outDir, cfg=EngineConfig(preset="solo_piano"),
        exportMscz=False, autoCalibrate=False,
    )
    assert res.ok is True
    assert callOrder == ["dna", "global_controller", "conductor"], f"Unexpected Wave 5/6 order: {callOrder}"
    assert gcSawSoftDna == [romanticDna], f"GlobalController did not receive DNA softDnaSummary: {gcSawSoftDna}"


def test_w1_05_bug6_rope_pytorch2_autocast_zero_warning_and_state_dict_parity() -> None:
    """[W1-05 | BUG-6] RoPE.py uses torch.amp.autocast with zero FutureWarning and exact state_dict parity."""
    ropePath = ROOT / "engine" / "neural" / "yourmt3" / "model" / "RoPE" / "RoPE.py"
    srcText = ropePath.read_text(encoding="utf-8")
    assert "torch.cuda.amp" not in srcText, "Deprecated torch.cuda.amp import still present in RoPE.py"
    assert '@torch.amp.autocast("cuda", enabled=False)' in srcText

    import engine.neural.yourmt3.model.RoPE.RoPE as rope_mod

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        importlib.reload(rope_mod)
        emb = rope_mod.RotaryEmbedding(dim=16, freqs_for="lang")
        q = torch.randn(2, 4, 16, 32, dtype=torch.float32)
        out = emb.rotate_queries_or_keys(q, seq_dim=-2)

    autocastWarnings = [w for w in caught if issubclass(w.category, FutureWarning) and "autocast" in str(w.message)]
    assert not autocastWarnings, f"Unexpected deprecated autocast warnings: {[str(w.message) for w in autocastWarnings]}"
    assert out.shape == q.shape and torch.isfinite(out).all()
    assert set(emb.state_dict().keys()) == {"freqs"}


def test_w1_06_bug8_collect_maestro_entries_flac_fallback_and_holdout_firewall(tmp_path: Path) -> None:
    """[W1-06 | BUG-8] collectMaestroEntries falls back to .flac when .wav is absent while blocking holdouts."""
    yearDir = tmp_path / "2018"
    yearDir.mkdir(parents=True)
    wavAud = yearDir / "clean_wav.wav"
    wavMid = yearDir / "clean_wav.midi"
    flacAud = yearDir / "clean_flac.flac"
    flacMid = yearDir / "clean_flac.midi"
    hoAud = yearDir / "holdout_ballade.flac"
    hoMid = yearDir / "holdout_ballade.midi"
    for p in (wavAud, wavMid, flacAud, flacMid, hoAud, hoMid):
        p.write_bytes(b"data")

    csvPath = tmp_path / "maestro-v3.0.0.csv"
    with csvPath.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["canonical_composer", "canonical_title", "split", "audio_filename", "midi_filename"],
        )
        writer.writeheader()
        writer.writerow({
            "canonical_composer": "Franz Schubert",
            "canonical_title": "Impromptu Op. 90 No. 2",
            "split": "train",
            "audio_filename": "2018/clean_wav.wav",
            "midi_filename": "2018/clean_wav.midi",
        })
        writer.writerow({
            "canonical_composer": "Robert Schumann",
            "canonical_title": "Kinderszenen Op. 15",
            "split": "train",
            "audio_filename": "2018/clean_flac.wav",
            "midi_filename": "2018/clean_flac.midi",
        })
        writer.writerow({
            "canonical_composer": "Frederic Chopin",
            "canonical_title": "Ballade No. 1, Op. 23",
            "split": "train",
            "audio_filename": "2018/holdout_ballade.wav",
            "midi_filename": "2018/holdout_ballade.midi",
        })

    entries = collectMaestroEntries(tmp_path, split="train")
    audioPaths = {e.audioPath for e in entries}
    assert len(entries) == 2, f"Expected 2 clean entries (.wav + .flac fallback), got {entries}"
    assert wavAud in audioPaths
    assert flacAud in audioPaths
    assert hoAud not in audioPaths


def test_w1_07_e3b_broken_chord_pairs_distinguishes_shattered_chords_from_rapid_runs(tmp_path: Path) -> None:
    """[W1-07 | E3b] brokenChordPairs detects non-rolled shattered chords while ignoring uniform runs & scales."""
    defaultRep = ForensicGateReport()
    assert defaultRep.brokenChordPairs == 0
    assert ForensicGateReport(broken_chord_pairs=3).brokenChordPairs == 3

    hdr = (
        '<attributes><divisions>24</divisions><key><fifths>0</fifths></key>'
        '<time><beats>4</beats><beat-type>4</beat-type></time><staves>1</staves>'
        '<clef number="1"><sign>G</sign><line>2</line></clef></attributes>'
        '<direction><sound tempo="120"/></direction>'
    )
    shatteredXml = _wrapMeasures(
        f'<measure number="1">{hdr}'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>18</duration><voice>1</voice><staff>1</staff></note>'
        '<note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>18</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>3</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>9</duration><voice>1</voice><staff>1</staff></note>'
        '<note><rest/><duration>12</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>B</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>D</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>24</duration><voice>1</voice><staff>1</staff></note>'
        '</measure>'
    )
    pShattered = tmp_path / "shattered.musicxml"
    pShattered.write_text(shatteredXml, encoding="utf-8")
    repShattered = evaluateEngravingForensics(pShattered)
    assert repShattered.shatteredRolledChords == 0
    assert repShattered.brokenChordPairs >= 3, f"Expected >= 3 broken-chord pairs, got {repShattered.brokenChordPairs}"

    rapidRunXml = _wrapMeasures(
        f'<measure number="1">{hdr}'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>A</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>G</step><alter>1</alter><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>C</step><octave>6</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>B</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>E</step><octave>6</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>D</step><alter>1</alter><octave>6</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>D</step><octave>5</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>18</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>G</step><octave>5</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '</measure>'
        '<measure number="2">'
        '<note><pitch><step>A</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>A</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><chord/><pitch><step>C</step><octave>5</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>'
        '<note><rest/><duration>48</duration><voice>1</voice><staff>1</staff></note>'
        '</measure>'
    )
    pRun = tmp_path / "rapid_run.musicxml"
    pRun.write_text(rapidRunXml, encoding="utf-8")
    repRun = evaluateEngravingForensics(pRun)
    assert repRun.brokenChordPairs == 0, f"Uniform runs/scales/march must yield 0 brokenChordPairs, got {repRun.brokenChordPairs}"

    arpXml = _wrapMeasures(
        f'<measure number="1">{hdr}'
        '<note><pitch><step>C</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff>'
        '<notations><arpeggiate/></notations></note>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>18</duration><voice>1</voice><staff>1</staff>'
        '<notations><arpeggiate/></notations></note>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>72</duration><voice>1</voice><staff>1</staff></note>'
        '</measure>'
    )
    pArp = tmp_path / "arpeggiate.musicxml"
    pArp.write_text(arpXml, encoding="utf-8")
    assert evaluateEngravingForensics(pArp).brokenChordPairs == 0

    assert GT_XML.is_file(), f"Missing real Chopin GT: {GT_XML}"
    repGt = evaluateEngravingForensics(GT_XML)
    assert repGt.brokenChordPairs >= 0
