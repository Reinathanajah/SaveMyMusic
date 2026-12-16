from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.conductor.ConductorPass import runConductorPass
from engine.conductor.GlobalController import runGlobalController
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import EngineConfig, loadPreset
from engine.coupled.StateTensor import SINGLE_WRITER_OWNERS, BeatClockLedger, StateTensor
from engine.ingress.CodecProfile import resolveEffectiveCodecProfile
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.PipelineFrontend import (
    computeRoutingPlan,
    ensureCalibrationTemplates,
    runDnaBridgeStage,
    runFrontendStage,
)
from engine.PipelineRefinement import runByokRefinerStage, runEigenAndDnaJudgeStage
from engine.PipelineRMSExport import (
    assembleRecoveryResult,
    exportOptionalHeatmap,
    finalizeAndExportDualTracks,
    writeByokAuditTrace,
)
from engine.ropetree.HybridRefiner import runHybridRopetreeDnaLoop
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, RecoveryResult, StructureMap
from engine.spectral.DualBandInterpolator import applyDualBandPerNoteInterpolation
from engine.spectral.EigenNewton import HotSpectralDB, buildHotSpectralDb
from engine.spectral.MIDISeed import loadSeedMidi
from engine.structure import analyzeMusicalForm, analyzeStructure
from engine.synthesis.ArticulationFSM import applyArticulationFsm
from engine.synthesis.DualClockBus import DualClockBusConfig, runDualClockBus
from engine.synthesis.DynamicMixerSolver import solveDynamicsAndMixer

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
    WaveSpec(2, "frontend_decode_and_cache", ("A3", "A4", "A8", "A14", "A17"), ("audioMeta", "hotSpectralDb", "structurePre", "routingPlan"), ("transkunCache", "yourmt3Cache", "posteriors"), ("R2", "R3", "R12", "R14", "R15")),
    WaveSpec(3, "beat_clock_and_bus_baseline", ("A5", "A6", "A24", "A25"), ("audioMeta", "hotSpectralDb", "structurePre", "posteriors"), ("beatClockLedger", "busBaseline"), ("R1", "R15", "R16")),
    WaveSpec(4, "articulation_mixer_form", ("A7", "A10", "A11", "A15", "A16", "A20"), ("audioMeta", "hotSpectralDb", "routingPlan", "beatClockLedger", "busBaseline"), ("mixerSolution", "motifLedger"), ("R6", "R15")),
    WaveSpec(5, "dual_band_and_global_controller", ("A9", "A12", "A13", "A26"), ("hotSpectralDb", "routingPlan", "beatClockLedger", "mixerSolution", "motifLedger"), ("t5Fusion",), ("R8", "R11", "R14", "R15")),
    WaveSpec(6, "conductor_rtree_and_dna_bridge", ("A18", "A19", "A27"), ("routingPlan", "beatClockLedger", "motifLedger", "mixerSolution"), ("dnaPrior",), ("R7", "R15")),
    WaveSpec(7, "hybrid_ropetree_ms4_residuals", ("A28", "A29"), ("hotSpectralDb", "beatClockLedger", "dnaPrior", "busBaseline"), ("ropeResidualOverrides",), ("R4", "R5", "R15", "R16")),
    WaveSpec(8, "eigen_newton_and_dna_judge", ("A30",), ("hotSpectralDb", "routingPlan", "dnaPrior", "ropeResidualOverrides"), ("eigenReport",), ("R4", "R5", "R15")),
    WaveSpec(9, "byok_symbolic_refiner", ("A31",), ("dnaPrior", "eigenReport"), (), ("R4",)),
    WaveSpec(10, "track_a_commit_and_urtext", ("A32",), ("routingPlan", "beatClockLedger", "motifLedger", "dnaPrior", "eigenReport"), ("trackAPreQuant",), ("R10",)),
    WaveSpec(11, "engraving_and_dual_export", (), ("trackAPreQuant", "beatClockLedger", "motifLedger"), (), ("R10",)),
    WaveSpec(12, "heatmap_audit_and_result", (), ("mixerSolution", "eigenReport", "trackAPreQuant"), (), ()),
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
    """Statically verify the 12-Wave DAG for exact 15/9/8 partition and 0 RAW/WAR/WAW hazards."""
    if len(specs) != 12 or [w.waveId for w in specs] != list(range(1, 13)):
        raise ValueError("TWELVE_WAVE_SPECS must contain sequential waveIds 1..12")
    gCnt, pCnt, hCnt = _validateFeaturePartition(specs)
    writeWave: dict[str, int] = {}
    readWaves: dict[str, list[int]] = {}
    rawHazards = warHazards = wawHazards = 0
    for w in specs:
        for slot in w.readsSlots:
            readWaves.setdefault(slot, []).append(w.waveId)
            rawHazards += int(slot not in writeWave)
        for slot in w.writesSlots:
            if slot not in SINGLE_WRITER_OWNERS:
                raise KeyError(f"Wave {w.waveId} writes unregistered slot {slot!r}")
            wawHazards += int(slot in writeWave)
            warHazards += int(any(rw <= w.waveId for rw in readWaves.get(slot, ())))
            writeWave[slot] = w.waveId
    missing = sorted(set(SINGLE_WRITER_OWNERS.keys()) - set(writeWave.keys()))
    if missing:
        raise ValueError(f"Unwritten StateTensor slots in 12-Wave DAG: {missing}")
    return DagAuditSummary(len(specs), gCnt, pCnt, hCnt, len(writeWave), rawHazards, warHazards, wawHazards)


def _buildBarBoundsForBus(structure: StructureMap, durationSec: float) -> list[tuple[int, float, float]]:
    """Derive measure `(measureNumber, startSec, endSec)` spans from StructureMap beats."""
    bpb = max(1, int(round(float(structure.globalTimeSigNum) * (4.0 / float(structure.globalTimeSigDen)))))
    beats = list(structure.beatTimesSec or [])
    if len(beats) < bpb + 1:
        barSec = max(0.5, bpb * (60.0 / max(30.0, float(structure.globalTempoBpm))))
        nBars = max(1, int(round(durationSec / barSec)))
        return [(m + 1, round(m * barSec, 4), round(min(durationSec, (m + 1) * barSec), 4)) for m in range(nBars)]
    bounds: list[tuple[int, float, float]] = []
    idx, m = 0, 1
    while idx < len(beats):
        t0 = float(beats[idx])
        nxt = idx + bpb
        t1 = float(beats[nxt]) if nxt < len(beats) else min(durationSec, t0 + 2.0)
        if t1 > t0 + 0.20 and t0 < durationSec - 0.10:
            bounds.append((m, round(t0, 4), round(min(durationSec, t1), 4)))
            m += 1
        idx = nxt
    return bounds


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
    if hotDb is None or not graph.notes or not barBounds:
        stateTensor.commitSlot("busBaseline", "DualClockBus", {})
        return
    instIds = [i.id for i in preset.instruments]
    multiBasis = store.loadMultiDynamicBasis(
        presetName=preset.name, instrumentIds=instIds, codecProfile=codecProfile
    )
    if not multiBasis.layers:
        stateTensor.commitSlot("busBaseline", "DualClockBus", {})
        return
    empLoaded = store.loadCodecWeights(preset.name, codecProfile)
    empW = empLoaded[0] if empLoaded is not None else None
    runDualClockBus(
        graph=graph,
        hotDb=hotDb,
        multiBasis=multiBasis,
        barBounds=barBounds,
        hallProfile=hallProf,
        cqtCfg=cfg.cqt,
        codecProfile=codecProfile,
        empiricalWeights=empW,
        config=DualClockBusConfig(
            enableDiscreteRefinement=False, enableOuterMs4=False, enableEqTilt=False
        ),
        stateTensor=stateTensor,
    )
    _commitSlotIfUnwritten(stateTensor, "busBaseline", "DualClockBus", stateTensor.busBaseline)


def _runWave4And5(
    stateTensor: StateTensor, graph: CandidateNoteGraph, fe: Any, structure: StructureMap,
    hotDb: HotSpectralDB | None, audio: np.ndarray, sr: int, preset: Any,
    store: DeTailStore, hallProf: Any, routingPlan: Any, cfg: EngineConfig, effectiveDynKey: str,
) -> tuple[CandidateNoteGraph, Any, Any, list[Any]]:
    articulated = applyArticulationFsm(
        notes=fe.refinedNotes, tempoBpm=graph.tempoBpm, synthCfg=cfg.synthesis,
        store=store, presetName=preset.name, hallRt60Sec=float(hallProf.rt60Sec), pedals=graph.pedals,
    )
    counts: dict[str, int] = {inst.id: 0 for inst in preset.instruments}
    for n in articulated:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    residualBars = [fe.latestBarsByMeasure[m] for m in sorted(fe.latestBarsByMeasure)]
    graph = graph.model_copy(
        update={
            "notes": articulated, "notesPerInstrument": counts,
            "residualBars": residualBars, "leadInSec": structure.leadInSec,
            "featureRoutingPlan": routingPlan.model_dump(),
        }
    )
    vObsFull = hotDb.vCqt if hotDb is not None else None
    graph, mixerSol = solveDynamicsAndMixer(
        graph=graph, audio=audio, preset=preset, store=store, cqtCfg=cfg.cqt,
        synthCfg=cfg.synthesis, dynamicRef=effectiveDynKey,
        enableLsqMixer=routingPlan.enableLsqMultitrackMixer, vObsPrecomputed=vObsFull,
    )
    stateTensor.commitSlot("mixerSolution", "DynamicMixerSolver", mixerSol)
    formMarkers, octaveShifts = analyzeMusicalForm(graph=graph, preset=preset, stateTensor=stateTensor)
    _commitSlotIfUnwritten(stateTensor, "motifLedger", "FormAnalyzer", stateTensor.motifLedger)
    graph = graph.model_copy(update={"formMarkers": formMarkers, "octaveShifts": octaveShifts})

    if hotDb is not None:
        graph, _ = applyDualBandPerNoteInterpolation(
            graph=graph, hotDb=hotDb, audio=audio, sampleRate=sr, cqtCfg=cfg.cqt,
            hallRt60Sec=float(hallProf.rt60Sec),
            enablePedalDemudder=routingPlan.enablePedalDemudder,
            skipOnsetShift=fe.soloPianoMode,
        )
    graph, sphereProf, _ = runGlobalController(
        graph=graph, audio=audio, preset=preset, sampleRate=sr, hallProfile=hallProf,
        stateTensor=stateTensor, mixerSolution=mixerSol,
    )
    _commitSlotIfUnwritten(stateTensor, "t5Fusion", "PosteriorAttributeFuser", {"soloPianoMode": fe.soloPianoMode})
    return graph, mixerSol, sphereProf, residualBars


def _runWave7HybridRopetree(
    stateTensor: StateTensor, graph: CandidateNoteGraph, isNeuralMode: bool, audio: np.ndarray,
    sr: int, preset: Any, store: DeTailStore, prior: OrchestrationPrior, hallProf: Any,
    cfg: EngineConfig, effectiveRunId: str, codecProfile: Any, hotDb: HotSpectralDB | None,
    residualBars: list[Any], meanSliceRes: float | None, itersDone: int,
) -> tuple[CandidateNoteGraph, list[Any], float | None, int, dict[str, np.ndarray]]:
    ms4Specs: dict[str, np.ndarray] = {}
    if isNeuralMode:
        if cfg.synthesis.renderDirtySlices:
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
    stateTensor.commitSlot("ropeResidualOverrides", "HybridRefiner", ms4Specs)
    return graph, residualBars, meanSliceRes, itersDone, ms4Specs


def runCoupled12WaveGraph(
    inputAudio: str | Path,
    outDir: str | Path,
    cfg: EngineConfig,
    seedMidi: str | Path | None = None,
    exportMscz: bool = True,
    autoCalibrate: bool = True,
    title: str | None = None,
    runId: str | None = None,
) -> RecoveryResult:
    """Execute the 12-Wave Hazard-Free Coupled DAG over a run-local `StateTensor Z`."""
    t0 = time.perf_counter()
    src = Path(inputAudio).resolve()
    outRoot = Path(outDir).resolve()
    outRoot.mkdir(parents=True, exist_ok=True)
    effectiveRunId = runId or f"{src.stem}_{uuid.uuid4().hex[:8]}"

    preset = loadPreset(cfg.preset)
    store = DeTailStore(cfg.calibration.calibrationDbPath)
    codecProfile = resolveEffectiveCodecProfile(src, cfg.calibration.youtubeCodec)
    effectiveDynKey = ensureCalibrationTemplates(preset, store, cfg, codecProfile, autoCalibrate)

    audio, sr = decodeAudio(src, sampleRate=cfg.cqt.sampleRate, ffmpegPath=cfg.ffmpegPath)
    hallProf = estimateHallAcoustics(audio, sampleRate=sr, cqtCfg=cfg.cqt)
    hotDb: HotSpectralDB | None = (
        buildHotSpectralDb(audio=audio, cqtCfg=cfg.cqt, hallProfile=hallProf)
        if len(audio) >= 4096
        else None
    )
    structure = analyzeStructure(audio, sr, sourcePath=src, cfg=cfg.structure)
    routingPlan = computeRoutingPlan(preset, audio, sr, cfg, hallProf, structure.durationSec)
    prior = OrchestrationPrior.loadFromSqlite(cfg.calibration.calibrationDbPath, preset.name)
    seedNotes = loadSeedMidi(seedMidi, preset) if seedMidi else None

    with StateTensor.openRun(
        runId=effectiveRunId, sampleRate=sr, durationSec=structure.durationSec,
        leadInSec=structure.leadInSec, tuningCents=float(hallProf.tuningCents),
        codecBandwidthHz=16000.0 if codecProfile != "none" else 22050.0,
        primaryArchetype=routingPlan.primaryArchetype,
    ) as stateTensor:
        stateTensor.commitSlot("audioMeta", "Pipeline.ingress", {"sr": sr, "samples": len(audio)})
        stateTensor.commitSlot("hotSpectralDb", "HotSpectralDB", hotDb)
        stateTensor.commitSlot("structurePre", "StructureAnalyzer", structure)
        stateTensor.commitSlot("routingPlan", "RoutingPolicy", routingPlan)

        fe = runFrontendStage(
            audio=audio, sr=sr, structure=structure, preset=preset, store=store, prior=prior,
            hallProf=hallProf, routingPlan=routingPlan, cfg=cfg, codecProfile=codecProfile,
            effectiveDynKey=effectiveDynKey, effectiveRunId=effectiveRunId,
            seedNotes=seedNotes, stateTensor=stateTensor, hotDb=hotDb,
        )
        _commitSlotIfUnwritten(stateTensor, "transkunCache", "TranskunCacheBridge", len(stateTensor.transkunSegments))
        _commitSlotIfUnwritten(stateTensor, "yourmt3Cache", "YourMT3CacheBridge", len(stateTensor.yourmt3Segments))
        _commitSlotIfUnwritten(stateTensor, "posteriors", "NeuralFrontend", len(stateTensor.posteriors))
        graph, structure = fe.graph, fe.structure
        itersDone, meanSliceRes = fe.itersDone, fe.meanSliceRes

        _capturePipelineBusBaseline(
            stateTensor, graph, structure, hotDb, preset, store, hallProf, cfg, codecProfile
        )
        graph, mixerSol, sphereProf, residualBars = _runWave4And5(
            stateTensor, graph, fe, structure, hotDb, audio, sr, preset, store,
            hallProf, routingPlan, cfg, effectiveDynKey,
        )
        motifGraph = stateTensor.motifLedger.motifGraph if stateTensor.motifLedger is not None else None

        graph, conductorReport = runConductorPass(
            graph=graph, preset=preset, structure=structure, cfg=cfg.conductor,
            enableCircle2FamilyPromotion=routingPlan.enableRtreeCircle2FamilyPromotion,
        )
        dnaOut = runDnaBridgeStage(
            graph=graph, preset=preset, prior=prior, cfg=cfg, audio=audio, sr=sr,
            store=store, effectiveDynKey=effectiveDynKey, pieceStem=src.stem,
            soloPianoMode=fe.soloPianoMode,
        )
        stateTensor.commitSlot("dnaPrior", "DNASolver", dnaOut.songDna)
        graph, prior = dnaOut.graph, dnaOut.prior

        isNeuralMode = fe.soloPianoMode or fe.neuralOrchMode
        graph, residualBars, meanSliceRes, itersDone, ms4Specs = _runWave7HybridRopetree(
            stateTensor, graph, isNeuralMode, audio, sr, preset, store, prior, hallProf,
            cfg, effectiveRunId, codecProfile, hotDb, residualBars, meanSliceRes, itersDone,
        )
        usedMs4 = ms4Specs.get("vSynDry") is not None and ms4Specs.get("vSynWet") is not None
        ej = runEigenAndDnaJudgeStage(
            graph=graph, hotDb=hotDb, sphereProf=sphereProf, audio=audio, hallProf=hallProf,
            preset=preset, store=store, prior=prior, songDna=dnaOut.songDna,
            residualBars=residualBars, routingPlan=routingPlan, cfg=cfg,
            codecProfile=codecProfile, effectiveDynKey=effectiveDynKey,
            vSynDryOverride=ms4Specs.get("vSynDry"), vSynWetOverride=ms4Specs.get("vSynWet"),
            stateTensor=stateTensor,
        )
        stateTensor.commitSlot("eigenReport", "EigenNewton", ej.eigenReport)
        byok = runByokRefinerStage(
            graph=ej.graph, preset=preset, cfg=cfg, songDna=dnaOut.songDna,
            universeStore=dnaOut.universeStore, hotDb=ej.hotDb, eigenReport=ej.eigenReport,
            eigenByokCtx=ej.eigenByokCtx, dnaJudgmentsDicts=ej.dnaJudgmentsDicts,
            motifAnchorComps=ej.motifAnchorComps, residualBars=residualBars, audio=audio,
            sr=sr, store=store, prior=prior, codecProfile=codecProfile,
            effectiveDynKey=effectiveDynKey, pieceStem=src.stem, usedMs4Override=usedMs4,
        )
        stateTensor.commitSlot("trackAPreQuant", "Pipeline.dualOutput", len(byok.graph.notes))

        stem = src.stem
        scoreTitle = title or f"Recovered - {stem}"
        dualOut = finalizeAndExportDualTracks(
            trackAPreQuant=byok.graph, outRoot=outRoot, stem=stem, scoreTitle=scoreTitle,
            preset=preset, routingPlan=routingPlan, cfg=cfg, audio=audio, sr=sr,
            exportMscz=exportMscz, store=store, prior=prior, hallProf=hallProf,
            songDna=byok.songDna, motifGraph=motifGraph, stateTensor=stateTensor,
        )
        graph, xmlPath, msczPath = dualOut.graphA, dualOut.xmlPathA, dualOut.msczPathA
        itersDone += dualOut.rmsIters
        writeByokAuditTrace(outRoot, stem, src, preset, byok.byokProviderUsed, byok.byokReceipts)
        hmJson, hmHtml = exportOptionalHeatmap(
            residualBars=residualBars, outRoot=outRoot, stem=stem, title=scoreTitle,
            preset=preset, codecProfile=codecProfile, graph=graph, structure=structure,
            frontendMode=fe.frontendMode, mixerSol=mixerSol, hallProf=hallProf,
            sphereProf=ej.sphereProf, eigenReport=byok.eigenReport, songDna=byok.songDna,
            isNeuralMode=isNeuralMode,
        )

    return assembleRecoveryResult(
        src=src, xmlPath=xmlPath, msczPath=msczPath, heatmapJsonPath=hmJson,
        heatmapHtmlPath=hmHtml, structure=structure, graph=graph, meanSliceRes=meanSliceRes,
        itersDone=itersDone, codecProfile=codecProfile, frontendMode=fe.frontendMode,
        conductorReport=conductorReport, byokProviderUsed=byok.byokProviderUsed,
        refinerPatches=byok.refinerPatches, songDna=byok.songDna,
        dnaOvercorrectionsBlocked=byok.dnaOvercorrectionsBlocked,
        dnaNormBefore=dnaOut.dnaNormBefore, dnaNormAfter=byok.dnaNormAfter,
        mixerSol=mixerSol, residualBars=residualBars, hallProf=hallProf,
        eigenReport=byok.eigenReport, sphereProf=ej.sphereProf,
        elapsedSec=time.perf_counter() - t0, urtextMusicxmlPath=dualOut.urtextXmlPath,
        urtextMsczPath=dualOut.urtextMsczPath, urtextDiffPath=dualOut.urtextDiffPath,
        urtextEditsApplied=dualOut.urtextEditsApplied, urtextNoteCount=dualOut.urtextNoteCount,
    )
