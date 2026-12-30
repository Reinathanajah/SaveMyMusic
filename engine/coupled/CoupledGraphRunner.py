from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import contextmanager
import inspect
import logging
import math
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.conductor.ConductorPass import runConductorPass
from engine.conductor.GlobalController import runGlobalController
from engine.conductor.OrnamentPromoter import promoteHigherOrderOrnaments
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.conductor.SymbolicLexicon import applySymbolicLexiconWave10a
from engine.Config import EngineConfig, loadPreset
from engine.coupled.ScoreMotifGraph import _noteWeight, buildScoreMotifGraph, buildScoreMotifGraphFromArrays
from engine.coupled.StateTensor import SINGLE_WRITER_OWNERS, BeatClockLedger, StateTensor, T5FusionSummary
from engine.dna.BarNodeMatrix import buildBarNodeMatrix, runTrackABarNodeBeliefPropagation
from engine.ingress.CodecProfile import _CODEC_CURVE_PARAMS, resolveEffectiveCodecProfile
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.PipelineFrontend import computeRoutingPlan, ensureCalibrationTemplates, runDnaBridgeStage, runFrontendStage
from engine.PipelineRefinement import runEigenAndDnaJudgeStage
from engine.PipelineRMSExport import assembleRecoveryResult, exportOptionalHeatmap, finalizeAndExportDualTracks
from engine.ropetree.HybridRefiner import runHybridRopetreeDnaLoop
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, RecoveryResult, StructureMap
from engine.spectral.DualBandInterpolator import applyDualBandPerNoteInterpolation
from engine.spectral.EigenNewton import HotSpectralDB, buildHotSpectralDb
from engine.spectral.MIDISeed import loadSeedMidi
from engine.spectral.NeuralPiano import isSoloPianoPreset
from engine.spectral.PianoHandSplitter import reassignPianoHandsOnNotes
from engine.structure import analyzeMusicalForm, analyzeStructure
from engine.structure.BarGridSSOT import beatsPerBarForMeter, buildCanonicalBarWindows
from engine.structure.FormAnalyzer import _buildBarChromaRhythmFeatures
from engine.synthesis.ArticulationFSM import applyArticulationFsm
from engine.synthesis.DualClockBus import DualClockBusConfig, runDualClockBus
from engine.synthesis.DynamicMixerSolver import solveDynamicsAndMixer

_TStore = TypeVar("_TStore")
_LOGGER = logging.getLogger(__name__)


@contextmanager
def _managedStore(store: _TStore) -> Iterator[_TStore]:
    """Close SQLite-backed stores deterministically on exit (prevents Windows file locks)."""
    try:
        yield store
    finally:
        closeFn = getattr(store, "close", None)
        if callable(closeFn):
            closeFn()

# Exact 32-feature partition (15 Pure Global / 9 Pure Per-Line / 8 Hybrid) from Master DAG v3.
PURE_GLOBAL_FEATURES: tuple[str, ...] = (
    "A1", "A2", "A5", "A6", "A11", "A12", "A13", "A15",
    "A17", "A21", "A22", "A23", "A24", "A25", "A31",
)
PURE_PER_LINE_FEATURES: tuple[str, ...] = (
    "A3", "A7", "A8", "A10", "A14", "A18", "A19", "A27", "A29",
)
HYBRID_FEATURES: tuple[str, ...] = (
    "A4", "A9", "A16", "A20", "A26", "A28", "A30", "A32",
)


@dataclass(frozen=True)
class WaveSpec:
    """Static SSA contract for one wave of the 12-Wave Hazard-Free Coupled DAG."""

    waveId: int
    name: str
    features: tuple[str, ...]
    readsSlots: tuple[str, ...]
    writesSlots: tuple[str, ...]
    channels: tuple[str, ...] = ()


@dataclass(frozen=True)
class DagAuditSummary:
    waves: int
    globalCount: int
    perLineCount: int
    hybridCount: int
    slotsVerified: int
    rawHazards: int
    warHazards: int
    wawHazards: int


TWELVE_WAVE_SPECS: tuple[WaveSpec, ...] = (
    WaveSpec(1, "ingress_acoustics", ("A1", "A2", "A21", "A22", "A23"), (), ("audioMeta", "hotSpectralDb", "structurePre", "routingPlan"), ("R15",)),
    WaveSpec(2, "frontend_decode_and_cache", ("A3", "A4", "A8", "A14", "A17"), ("audioMeta", "hotSpectralDb", "structurePre", "routingPlan"), ("transkunCache", "yourmt3Cache", "posteriors", "t5Fusion"), ("R2", "R3", "R12", "R14", "R15")),
    WaveSpec(3, "beat_clock_and_bus_baseline", ("A5", "A6", "A24", "A25"), ("audioMeta", "hotSpectralDb", "structurePre", "posteriors"), ("beatClockLedger", "busBaseline"), ("R1", "R15", "R16")),
    WaveSpec(4, "articulation_mixer_form", ("A7", "A10", "A11", "A15", "A16", "A20"), ("audioMeta", "hotSpectralDb", "routingPlan", "beatClockLedger", "busBaseline"), ("ornamentLedger", "mixerSolution", "motifLedger"), ("R6", "R15")),
    WaveSpec(5, "dna_bridge_prior", ("A27",), ("routingPlan", "beatClockLedger", "ornamentLedger", "motifLedger", "mixerSolution"), ("dnaPrior",), ("R7", "R15")),
    WaveSpec(6, "dual_band_global_controller_and_conductor", ("A9", "A12", "A13", "A18", "A19", "A26"), ("hotSpectralDb", "routingPlan", "beatClockLedger", "ornamentLedger", "mixerSolution", "motifLedger", "t5Fusion", "dnaPrior"), ("excCurveLDyn",), ("R8", "R11", "R14", "R15")),
    WaveSpec(7, "hybrid_ropetree_ms4_residuals", ("A28", "A29"), ("hotSpectralDb", "beatClockLedger", "dnaPrior", "busBaseline"), ("ropeResidualOverrides",), ("R4", "R5", "R15", "R16")),
    WaveSpec(8, "eigen_newton_and_dna_judge", ("A30",), ("hotSpectralDb", "routingPlan", "ornamentLedger", "dnaPrior", "ropeResidualOverrides"), ("eigenReport",), ("R4", "R5", "R15")),
    WaveSpec(9, "track_a_commit_and_urtext", ("A31", "A32"), ("routingPlan", "beatClockLedger", "ornamentLedger", "motifLedger", "excCurveLDyn", "dnaPrior", "eigenReport"), ("symbolicRegimeLedger", "trackAPreQuant"), ("R10",)),
    WaveSpec(10, "engraving_and_dual_export", (), ("trackAPreQuant", "beatClockLedger", "ornamentLedger", "motifLedger", "excCurveLDyn", "symbolicRegimeLedger"), (), ("R10",)),
    WaveSpec(11, "heatmap_audit_and_result", (), ("mixerSolution", "eigenReport", "trackAPreQuant"), (), ()),
)


def _validateFeaturePartition(specs: tuple[WaveSpec, ...]) -> tuple[int, int, int]:
    gSet, pSet, hSet = set(PURE_GLOBAL_FEATURES), set(PURE_PER_LINE_FEATURES), set(HYBRID_FEATURES)
    expected32 = {f"A{i}" for i in range(1, 33)}
    if (gSet & pSet) or (gSet & hSet) or (pSet & hSet) or (gSet | pSet | hSet) != expected32:
        raise ValueError("Feature partition (15 Global / 9 Per-Line / 8 Hybrid) must partition A1..A32")
    assigned = [f for w in specs for f in w.features]
    if len(assigned) != 32 or set(assigned) != expected32:
        raise ValueError("Each feature A1..A32 must be assigned to exactly one wave")
    return len(gSet), len(pSet), len(hSet)


def validateTwelveWaveDag(specs: tuple[WaveSpec, ...] = TWELVE_WAVE_SPECS) -> DagAuditSummary:
    """Statically verify the coupled wave DAG for exact 15/9/8 partition and 0 RAW/WAR/WAW hazards."""
    if not specs or [w.waveId for w in specs] != list(range(1, len(specs) + 1)):
        raise ValueError("Wave specs must contain sequential waveIds 1..N")
    gCnt, pCnt, hCnt = _validateFeaturePartition(specs)
    writeWave: dict[str, int] = {}
    readWaves: dict[str, list[int]] = {}
    rawHazards = warHazards = wawHazards = 0
    for w in specs:
        for slot in w.readsSlots:
            if slot not in SINGLE_WRITER_OWNERS:
                raise KeyError(f"Wave {w.waveId} reads unregistered slot {slot!r}")
            readWaves.setdefault(slot, []).append(w.waveId)
            rawHazards += int(slot not in writeWave)
        for slot in w.writesSlots:
            if slot not in SINGLE_WRITER_OWNERS:
                raise KeyError(f"Wave {w.waveId} writes unregistered slot {slot!r}")
            wawHazards += int(slot in writeWave)
            warHazards += sum(1 for rw in readWaves.get(slot, ()) if rw <= w.waveId)
            writeWave[slot] = w.waveId
    missing = sorted(set(SINGLE_WRITER_OWNERS.keys()) - set(writeWave.keys()))
    if missing:
        raise ValueError(f"Unwritten StateTensor slots in 12-Wave DAG: {missing}")
    return DagAuditSummary(len(specs), gCnt, pCnt, hCnt, len(writeWave), rawHazards, warHazards, wawHazards)


def _buildBarBoundsForBus(structure: StructureMap, durationSec: float) -> list[tuple[int, float, float]]:
    """Derive measure `(measureNumber, startSec, endSec)` spans via `BarGridSSOT.buildCanonicalBarWindows`."""
    windows = buildCanonicalBarWindows(
        beatTimesSec=structure.beatTimesSec,
        downbeatBeatIndices=structure.downbeatBeatIndices,
        timeSigNum=structure.globalTimeSigNum,
        timeSigDen=structure.globalTimeSigDen,
        tempoBpm=structure.globalTempoBpm,
        durationSec=durationSec,
        leadInSec=getattr(structure, "leadInSec", 0.0),
    )
    return [(w.measureNumber, round(w.startSec, 4), round(w.endSec, 4)) for w in windows]


def _commitSlotIfUnwritten(stateTensor: StateTensor, slot: str, writer: str, value: Any) -> None:
    if slot not in stateTensor.slots:
        stateTensor.commitSlot(slot, writer, value)


def _capturePipelineBusBaseline(
    stateTensor: StateTensor, graph: CandidateNoteGraph, structure: StructureMap,
    hotDb: HotSpectralDB | None, preset: Any, store: DeTailStore, hallProf: Any,
    cfg: EngineConfig, codecProfile: Any,
) -> None:
    """Wave 3 `R1` Pass-1 DualClockBus baseline: snapshots frozen `(alpha0, beta0, gamma0, eq0, diag_0)`."""
    barBounds = _buildBarBoundsForBus(structure, graph.durationSec)
    ledger = BeatClockLedger(
        barBounds=barBounds,
        beatTimesSec=list(structure.beatTimesSec or []),
        downbeatBeatIndices=list(structure.downbeatBeatIndices or []),
    )
    stateTensor.beatClock = ledger
    stateTensor.commitSlot("beatClockLedger", "BeatTracker", ledger)
    hotDbEff = stateTensor.readSlot("hotSpectralDb", "BeatTracker") if "hotSpectralDb" in stateTensor.slots else hotDb
    if hotDbEff is None or not graph.notes or not barBounds:
        stateTensor.commitSlot("busBaseline", "DualClockBus", {})
        return
    instIds = [i.id for i in preset.instruments]
    try:
        multiBasis = store.loadMultiDynamicBasis(
            presetName=preset.name, instrumentIds=instIds, codecProfile=codecProfile, cqtCfg=cfg.cqt,
        )
    except RuntimeError as exc:
        if "No calibration templates found" not in str(exc):
            raise
        _LOGGER.warning("Wave 3 DualClockBus baseline skipped (uncalibrated store): %s", exc)
        stateTensor.commitSlot("busBaseline", "DualClockBus", {})
        return
    if not multiBasis.layers:
        stateTensor.commitSlot("busBaseline", "DualClockBus", {})
        return
    empLoaded = store.loadCodecWeights(preset.name, codecProfile, cqtCfg=cfg.cqt)
    empW = empLoaded[0] if empLoaded is not None else None
    runDualClockBus(
        graph=graph, hotDb=hotDbEff, multiBasis=multiBasis, barBounds=barBounds,
        hallProfile=hallProf, cqtCfg=cfg.cqt, codecProfile=codecProfile, empiricalWeights=empW,
        config=DualClockBusConfig(enableDiscreteRefinement=False, enableOuterMs4=False, enableEqTilt=False),
        stateTensor=stateTensor,
    )
    _commitSlotIfUnwritten(stateTensor, "busBaseline", "DualClockBus", stateTensor.busBaseline)


def _runWave4ArticulationMixerForm(
    stateTensor: StateTensor, graph: CandidateNoteGraph, fe: Any, structure: StructureMap,
    hotDb: HotSpectralDB | None, audio: np.ndarray, preset: Any,
    store: DeTailStore, hallProf: Any, routingPlan: Any, cfg: EngineConfig, effectiveDynKey: str,
) -> tuple[CandidateNoteGraph, Any, list[Any]]:
    planEff = stateTensor.readSlot("routingPlan", "DynamicMixerSolver") if "routingPlan" in stateTensor.slots else routingPlan
    barBoundsW4 = None
    if "beatClockLedger" in stateTensor.slots:
        bcLedger = stateTensor.readSlot("beatClockLedger", "OrnamentPromoter")
        barBoundsW4 = list(getattr(bcLedger, "barBounds", ()) or ()) or None
    graph, _ = promoteHigherOrderOrnaments(graph=graph, barBounds=barBoundsW4, stateTensor=stateTensor)
    articulated = applyArticulationFsm(
        notes=graph.notes, tempoBpm=graph.tempoBpm, synthCfg=cfg.synthesis,
        store=store, presetName=preset.name, hallRt60Sec=float(hallProf.rt60Sec),
        pedals=graph.pedals, beatTimesSec=list(graph.beatTimesSec or []) or None,
        beatsPerBar=max(1, int(round(beatsPerBarForMeter(graph.timeSigNum, graph.timeSigDen)))),
    )
    counts: dict[str, int] = {inst.id: 0 for inst in preset.instruments}
    for n in articulated:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    residualBars = [fe.latestBarsByMeasure[m] for m in sorted(fe.latestBarsByMeasure)]
    graph = graph.model_copy(
        update={
            "notes": articulated, "notesPerInstrument": counts,
            "residualBars": residualBars, "leadInSec": structure.leadInSec,
            "featureRoutingPlan": planEff.model_dump(),
        }
    )
    vObsFull = hotDb.vCqt if hotDb is not None else None
    graph, mixerSol = solveDynamicsAndMixer(
        graph=graph, audio=audio, preset=preset, store=store, cqtCfg=cfg.cqt,
        synthCfg=cfg.synthesis, dynamicRef=effectiveDynKey,
        enableLsqMixer=planEff.enableLsqMultitrackMixer, vObsPrecomputed=vObsFull,
    )
    stateTensor.commitSlot("mixerSolution", "DynamicMixerSolver", mixerSol)
    formMarkers, octaveShifts = analyzeMusicalForm(graph=graph, preset=preset, stateTensor=stateTensor)
    _commitSlotIfUnwritten(stateTensor, "motifLedger", "FormAnalyzer", stateTensor.motifLedger)
    graph = graph.model_copy(update={"formMarkers": formMarkers, "octaveShifts": octaveShifts})
    return graph, mixerSol, residualBars


def _runWave6DualBandAndController(
    stateTensor: StateTensor, graph: CandidateNoteGraph, fe: Any, structure: StructureMap,
    hotDb: HotSpectralDB | None, audio: np.ndarray, sr: int, preset: Any,
    hallProf: Any, routingPlan: Any, cfg: EngineConfig, mixerSol: Any,
) -> tuple[CandidateNoteGraph, Any, Any]:
    planEff = stateTensor.readSlot("routingPlan", "GlobalController") if "routingPlan" in stateTensor.slots else routingPlan
    if hotDb is not None:
        graph, _ = applyDualBandPerNoteInterpolation(
            graph=graph, hotDb=hotDb, audio=audio, sampleRate=sr, cqtCfg=cfg.cqt,
            hallRt60Sec=float(hallProf.rt60Sec),
            enablePedalDemudder=planEff.enablePedalDemudder,
            skipOnsetShift=fe.soloPianoMode,
        )
    graph, sphereProf, _ = runGlobalController(
        graph=graph, audio=audio, preset=preset, sampleRate=sr, hallProfile=hallProf,
        stateTensor=stateTensor, mixerSolution=mixerSol,
    )
    graph, conductorReport = runConductorPass(
        graph=graph, preset=preset, structure=structure, cfg=cfg.conductor,
        enableCircle2FamilyPromotion=planEff.enableRtreeCircle2FamilyPromotion,
    )
    return graph, sphereProf, conductorReport


def _runWave7HybridRopetree(
    stateTensor: StateTensor, graph: CandidateNoteGraph, isNeuralMode: bool, audio: np.ndarray,
    sr: int, preset: Any, store: DeTailStore, prior: OrchestrationPrior, hallProf: Any,
    cfg: EngineConfig, effectiveRunId: str, codecProfile: Any, hotDb: HotSpectralDB | None,
    residualBars: list[Any], meanSliceRes: float | None, itersDone: int,
) -> tuple[CandidateNoteGraph, list[Any], float | None, int, dict[str, np.ndarray]]:
    ms4Specs: dict[str, np.ndarray] = {}
    if isNeuralMode:
        if cfg.synthesis.renderDirtySlices and cfg.conductor.enableDpQuantizer:
            graph, _ = quantizeGraphDp(graph, cfg=cfg.conductor)
        graph, hybridResBars, ropeRep = runHybridRopetreeDnaLoop(
            graph=graph, fullAudio=audio, sampleRate=sr, preset=preset, store=store,
            adaptedPrior=prior, hall=hallProf, cqtCfg=cfg.cqt, ropeCfg=cfg.ropetree,
            exportCfg=cfg.export, runId=effectiveRunId, musescorePath=cfg.musescorePath,
            ffmpegPath=cfg.ffmpegPath, codecProfile=codecProfile,
            renderMusesounds=cfg.synthesis.renderDirtySlices, hotDb=hotDb,
            outMs4Spectrograms=ms4Specs,
        )
        if hybridResBars:
            residualBars = hybridResBars
            meanSliceRes = ropeRep.meanSliceResidualAfter
        itersDone = max(itersDone, ropeRep.musesoundsRendersExecuted)
    stateTensor.commitSlot("ropeResidualOverrides", "HybridRefiner", dict(ms4Specs))
    return graph, residualBars, meanSliceRes, itersDone, dict(ms4Specs)


def _resolveCodecBandwidthHz(sr: int, codecProfile: str) -> float:
    nyquistHz = 0.5 * float(sr)
    if codecProfile == "none":
        return nyquistHz
    ceilingHz = _CODEC_CURVE_PARAMS.get(codecProfile, (2350.0, 13500.0, 0.16, 0.68))[1]
    return min(nyquistHz, float(ceilingHz))


def _syncCodecConfig(cfg: EngineConfig, codecProfile: Any) -> EngineConfig:
    return cfg.model_copy(update={
        "calibration": cfg.calibration.model_copy(update={"youtubeCodec": codecProfile}),
        "dna": cfg.dna.model_copy(update={"codecProfile": codecProfile}),
    })


def _buildMotifGraphWithBarBounds(
    graph: CandidateNoteGraph, barBounds: list[tuple[int, float, float]], nBars: int, beatsPerBar: float,
) -> Any:
    if not barBounds or not graph.notes:
        return buildScoreMotifGraph(
            notes=graph.notes, nBars=nBars, beatTimesSec=list(graph.beatTimesSec or []),
            tempoBpm=graph.tempoBpm, beatsPerBar=int(round(beatsPerBar)),
        )
    names = tuple(sorted({n.instrumentId for n in graph.notes}))
    iMap = {name: i for i, name in enumerate(names)}
    n = len(graph.notes)
    instIdx = np.fromiter((iMap[nt.instrumentId] for nt in graph.notes), dtype=np.int32, count=n)
    onsetSec = np.fromiter((nt.onsetSec for nt in graph.notes), dtype=np.float64, count=n)
    pitches = np.fromiter((nt.midiPitch for nt in graph.notes), dtype=np.int32, count=n)
    weights = np.fromiter((_noteWeight(nt) for nt in graph.notes), dtype=np.float32, count=n)
    barStarts = np.fromiter((b[1] for b in barBounds), dtype=np.float64, count=len(barBounds))
    measIdx = np.clip(np.searchsorted(barStarts, onsetSec, side="right") - 1, 0, nBars - 1).astype(np.int32)
    return buildScoreMotifGraphFromArrays(instIdx, measIdx, onsetSec, pitches, weights, nBars, names)


def _refreshPostRefinementArtifacts(
    graph: CandidateNoteGraph,
    preset: Any,
    stateTensor: StateTensor,
    residualBars: list[Any] | None = None,
) -> tuple[CandidateNoteGraph, Any]:
    """Recompute formMarkers, octaveShifts, notesPerInstrument, barFeats16/ssm, and SSOT motifGraph after Wave 7/8."""
    counts: dict[str, int] = {inst.id: 0 for inst in preset.instruments}
    for n in graph.notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    formMarkers, octaveShifts = analyzeMusicalForm(graph=graph, preset=preset, stateTensor=None)
    beatsPerBar = beatsPerBarForMeter(graph.timeSigNum, graph.timeSigDen)
    secPerBeat = 60.0 / max(20.0, float(graph.tempoBpm))
    barBounds = stateTensor.beatClock.barBounds if (stateTensor.beatClock is not None) else []
    nBars = len(barBounds) if barBounds else max(1, int(math.ceil(graph.durationSec / max(0.25, beatsPerBar * secPerBeat))))
    motifGraph = _buildMotifGraphWithBarBounds(graph, barBounds, nBars, beatsPerBar)
    if stateTensor.motifLedger is not None:
        feats = _buildBarChromaRhythmFeatures(graph, nBars).astype(np.float32)
        stateTensor.motifLedger.barFeats16 = feats
        stateTensor.motifLedger.ssm = (feats @ feats.T).astype(np.float32)
        stateTensor.motifLedger.motifGraph = motifGraph
    upd: dict[str, Any] = {"notesPerInstrument": counts, "formMarkers": formMarkers, "octaveShifts": octaveShifts}
    if residualBars is not None:
        upd["residualBars"] = residualBars
    if graph.barNodePriors is not None:
        mergedGrids = {**graph.barNodePriors.preferredGrids, **graph.populisPreferredGrids}
        mergedAnchors = {**graph.barNodePriors.exemplarBarByBar, **graph.populisMotifAnchors}
        upd.update({"populisPreferredGrids": mergedGrids, "populisMotifAnchors": mergedAnchors})
    return graph.model_copy(update=upd), motifGraph


def _patchScopedBarHands(
    notes: list[Any], reSplit: list[Any], barBounds: tuple[tuple[int, float, float], ...], activeBars: set[int],
) -> list[Any]:
    handQueues: dict[tuple[float, int, int], deque[str]] = defaultdict(deque)
    for n in reSplit:
        handQueues[(round(n.onsetSec, 4), n.midiPitch, n.velocity)].append(n.instrumentId)
    starts = np.fromiter((b[1] for b in barBounds), dtype=np.float64, count=len(barBounds))
    out = []
    for n in notes:
        q = handQueues.get((round(n.onsetSec, 4), n.midiPitch, n.velocity))
        tgt = q.popleft() if q else None
        mNum = barBounds[max(0, min(len(barBounds) - 1, int(np.searchsorted(starts, n.onsetSec + 1e-4, side="right")) - 1))][0]
        if tgt is not None and mNum in activeBars and n.ornamentId is None and not n.isAdvisoryRedNote and tgt != n.instrumentId:
            out.append(n.model_copy(update={"instrumentId": tgt, "voice": 1}))
        else:
            out.append(n)
    return out


def _applyWave5BarNodeDnaPriors(
    graph: CandidateNoteGraph, preset: Any, prior: OrchestrationPrior,
    songDna: Any, stateTensor: StateTensor, soloPianoMode: bool,
) -> CandidateNoteGraph:
    if not graph.notes:
        return graph
    barMat = buildBarNodeMatrix(graph, preset, songDna=songDna, stateTensor=stateTensor)
    priors, _ = runTrackABarNodeBeliefPropagation(graph, barMat, songDna=songDna, stateTensor=stateTensor)
    upd: dict[str, Any] = {"barNodePriors": priors}
    activeBars = {m for m, b in priors.handSymmetryBiases.items() if abs(b) >= 1.5} if soloPianoMode else set()
    if activeBars:
        handPriors = {m: (priors.handSymmetryBiases[m], priors.handSplitPitchPriors.get(m, 60.0)) for m in activeBars}
        pedSpans = [(float(p.startSec), float(p.endSec)) for p in graph.pedals if int(p.ccNumber) == 64]
        reSplit = reassignPianoHandsOnNotes(graph.notes, prior=prior, pedalIntervals=pedSpans or None, barBounds=list(barMat.barBounds), barNodeHandPriors=handPriors)
        upd["notes"] = _patchScopedBarHands(graph.notes, reSplit, barMat.barBounds, activeBars)
    outGraph = graph.model_copy(update=upd)
    if any(abs(v) > 1e-4 for bMap in priors.ornamentBiases.values() for v in bMap.values()):
        cleanNotes = [n.model_copy(update={"ornamentId": None}) if n.ornamentId is not None else n for n in outGraph.notes]
        outGraph, _ = promoteHigherOrderOrnaments(outGraph.model_copy(update={"notes": cleanNotes, "ornaments": []}), barBounds=list(barMat.barBounds), stateTensor=None)
    return outGraph


def _validateRunInputs(inputAudio: str | Path, seedMidi: str | Path | None) -> Path:
    src = Path(inputAudio).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input audio file not found: {src}")
    if seedMidi is not None and not Path(seedMidi).is_file():
        raise FileNotFoundError(f"Seed MIDI file not found: {seedMidi}")
    return src


def _analyzeWave1Structure(
    audio: np.ndarray, sr: int, src: Path, syncedCfg: EngineConfig, preset: Any,
) -> StructureMap:
    if isSoloPianoPreset(preset) and ("skipBeatAndKey" in inspect.signature(analyzeStructure).parameters):
        return analyzeStructure(audio, sr, sourcePath=src, cfg=syncedCfg.structure, skipBeatAndKey=True)
    return analyzeStructure(audio, sr, sourcePath=src, cfg=syncedCfg.structure)


def runCoupled12WaveGraph(
    inputAudio: str | Path, outDir: str | Path, cfg: EngineConfig,
    seedMidi: str | Path | None = None, exportMscz: bool = True,
    autoCalibrate: bool = True, title: str | None = None, runId: str | None = None,
) -> RecoveryResult:
    """Execute the 12-Wave Hazard-Free Coupled DAG over a run-local `StateTensor Z`."""
    t0 = time.perf_counter()
    src = _validateRunInputs(inputAudio, seedMidi)
    preset, outRoot = loadPreset(cfg.preset), Path(outDir).resolve()
    outRoot.mkdir(parents=True, exist_ok=True)
    effectiveRunId = runId or f"{src.stem}_{uuid.uuid4().hex[:8]}"
    with _managedStore(DeTailStore(cfg.calibration.calibrationDbPath)) as store:
        codecProfile = resolveEffectiveCodecProfile(src, cfg.calibration.youtubeCodec)
        syncedCfg = _syncCodecConfig(cfg, codecProfile)
        effectiveDynKey = ensureCalibrationTemplates(preset, store, syncedCfg, codecProfile, autoCalibrate)
        audio, sr = decodeAudio(src, sampleRate=syncedCfg.cqt.sampleRate, ffmpegPath=syncedCfg.ffmpegPath)
        hallProf = estimateHallAcoustics(audio, sampleRate=sr, cqtCfg=syncedCfg.cqt)
        hotDb: HotSpectralDB | None = buildHotSpectralDb(audio=audio, cqtCfg=syncedCfg.cqt, hallProfile=hallProf) if len(audio) >= 4096 else None
        structure = _analyzeWave1Structure(audio, sr, src, syncedCfg, preset)
        routingPlan = computeRoutingPlan(preset, audio, sr, syncedCfg, hallProf, structure.durationSec)
        prior = OrchestrationPrior.loadFromSqlite(syncedCfg.calibration.calibrationDbPath, preset.name)
        seedNotes = loadSeedMidi(seedMidi, preset) if seedMidi else None

        with StateTensor.openRun(
            runId=effectiveRunId, sampleRate=sr, durationSec=structure.durationSec,
            leadInSec=structure.leadInSec, tuningCents=float(hallProf.tuningCents),
            codecBandwidthHz=_resolveCodecBandwidthHz(sr, codecProfile),
            primaryArchetype=routingPlan.primaryArchetype, cqtHopLength=syncedCfg.cqt.hopLength,
            enablePreUpCache=bool(syncedCfg.fusionFlags.enablePass2PreUpCache),
        ) as stateTensor:
            stateTensor.commitSlot("audioMeta", "Pipeline.ingress", {"sr": sr, "samples": len(audio)})
            stateTensor.commitSlot("hotSpectralDb", "HotSpectralDB", hotDb)
            stateTensor.commitSlot("structurePre", "StructureAnalyzer", structure)
            stateTensor.commitSlot("routingPlan", "RoutingPolicy", routingPlan)

            fe = runFrontendStage(
                audio=audio, sr=sr, structure=structure, preset=preset, store=store, prior=prior,
                hallProf=hallProf, routingPlan=routingPlan, cfg=syncedCfg, codecProfile=codecProfile,
                effectiveDynKey=effectiveDynKey, effectiveRunId=effectiveRunId,
                seedNotes=seedNotes, stateTensor=stateTensor, hotDb=hotDb,
            )
            _commitSlotIfUnwritten(stateTensor, "transkunCache", "TranskunCacheBridge", len(stateTensor.transkunSegments))
            _commitSlotIfUnwritten(stateTensor, "yourmt3Cache", "YourMT3CacheBridge", len(stateTensor.yourmt3Segments))
            _commitSlotIfUnwritten(stateTensor, "posteriors", "NeuralFrontend", len(stateTensor.posteriors))
            _commitSlotIfUnwritten(stateTensor, "t5Fusion", "PosteriorAttributeFuser", T5FusionSummary(applied=False, soloPianoMode=fe.soloPianoMode, notesProcessed=len(fe.graph.notes)))
            graph, structure = fe.graph, fe.structure
            itersDone, meanSliceRes = fe.itersDone, fe.meanSliceRes

            _capturePipelineBusBaseline(
                stateTensor, graph, structure, hotDb, preset, store, hallProf, syncedCfg, codecProfile
            )
            graph, mixerSol, residualBars = _runWave4ArticulationMixerForm(
                stateTensor, graph, fe, structure, hotDb, audio, preset, store,
                hallProf, routingPlan, syncedCfg, effectiveDynKey,
            )
            dnaOut = runDnaBridgeStage(
                graph=graph, preset=preset, prior=prior, cfg=syncedCfg, audio=audio, sr=sr,
                store=store, effectiveDynKey=effectiveDynKey, pieceStem=src.stem,
                soloPianoMode=fe.soloPianoMode, codecProfile=codecProfile,
            )
            with _managedStore(dnaOut.universeStore):
                stateTensor.commitSlot("dnaPrior", "DNASolver", dnaOut.songDna)
                graph, prior = dnaOut.graph, dnaOut.prior
                graph = _applyWave5BarNodeDnaPriors(graph, preset, prior, dnaOut.songDna, stateTensor, fe.soloPianoMode)
                graph, sphereProf, conductorReport = _runWave6DualBandAndController(
                    stateTensor, graph, fe, structure, hotDb, audio, sr, preset,
                    hallProf, routingPlan, syncedCfg, mixerSol,
                )

                isNeuralMode = fe.soloPianoMode or fe.neuralOrchMode
                graph, residualBars, meanSliceRes, itersDone, ms4Specs = _runWave7HybridRopetree(
                    stateTensor, graph, isNeuralMode, audio, sr, preset, store, prior, hallProf,
                    syncedCfg, effectiveRunId, codecProfile, hotDb, residualBars, meanSliceRes, itersDone,
                )
                ej = runEigenAndDnaJudgeStage(
                    graph=graph, hotDb=hotDb, sphereProf=sphereProf, audio=audio, hallProf=hallProf,
                    preset=preset, store=store, prior=prior, songDna=dnaOut.songDna,
                    residualBars=residualBars, routingPlan=routingPlan, cfg=syncedCfg,
                    codecProfile=codecProfile, effectiveDynKey=effectiveDynKey,
                    vSynDryOverride=ms4Specs.get("vSynDry"), vSynWetOverride=ms4Specs.get("vSynWet"),
                    stateTensor=stateTensor,
                )
                stateTensor.commitSlot("eigenReport", "EigenNewton", ej.eigenReport)
                finalResidualBars = list(ej.graph.residualBars or residualBars)
                refreshedTrackA, motifGraph = _refreshPostRefinementArtifacts(ej.graph, preset, stateTensor, residualBars=finalResidualBars)
                refreshedTrackA, _ = applySymbolicLexiconWave10a(refreshedTrackA, preset, songDna=dnaOut.songDna, stateTensor=stateTensor)
                stateTensor.commitSlot("trackAPreQuant", "Pipeline.dualOutput", len(refreshedTrackA.notes))

                stem, scoreTitle = src.stem, (title or f"Recovered - {src.stem}")
                dualOut = finalizeAndExportDualTracks(
                    trackAPreQuant=refreshedTrackA, outRoot=outRoot, stem=stem, scoreTitle=scoreTitle,
                    preset=preset, routingPlan=routingPlan, cfg=syncedCfg, audio=audio, sr=sr,
                    exportMscz=exportMscz, store=store, prior=prior, hallProf=hallProf,
                    songDna=dnaOut.songDna, motifGraph=motifGraph, stateTensor=stateTensor,
                )
                graph, xmlPath, msczPath = dualOut.graphA, dualOut.xmlPathA, dualOut.msczPathA
                itersDone += dualOut.rmsIters
                residualBars = finalResidualBars
                hmJson, hmHtml = exportOptionalHeatmap(
                    residualBars=residualBars, outRoot=outRoot, stem=stem, title=scoreTitle,
                    preset=preset, codecProfile=codecProfile, graph=graph, structure=structure,
                    frontendMode=fe.frontendMode, mixerSol=mixerSol, hallProf=hallProf,
                    sphereProf=ej.sphereProf, eigenReport=ej.eigenReport, songDna=dnaOut.songDna,
                    isNeuralMode=isNeuralMode,
                )

    dnaNormAfter = dnaOut.songDna.meanInternalNorm if dnaOut.songDna is not None else None
    dnaDbPath = str(getattr(dnaOut, "universePath", None) or "") or None
    return assembleRecoveryResult(
        src=src, xmlPath=xmlPath, msczPath=msczPath, heatmapJsonPath=hmJson, heatmapHtmlPath=hmHtml,
        structure=structure, graph=graph, meanSliceRes=meanSliceRes, itersDone=itersDone,
        codecProfile=codecProfile, frontendMode=fe.frontendMode, conductorReport=conductorReport,
        songDna=dnaOut.songDna, dnaNormBefore=dnaOut.dnaNormBefore, dnaNormAfter=dnaNormAfter,
        mixerSol=mixerSol, residualBars=residualBars, hallProf=hallProf, eigenReport=ej.eigenReport,
        sphereProf=ej.sphereProf, elapsedSec=time.perf_counter() - t0,
        urtextMusicxmlPath=dualOut.urtextXmlPath, urtextMsczPath=dualOut.urtextMsczPath,
        urtextDiffPath=dualOut.urtextDiffPath, urtextEditsApplied=dualOut.urtextEditsApplied,
        urtextNoteCount=dualOut.urtextNoteCount, dnaUniversePath=dnaDbPath,
    )
