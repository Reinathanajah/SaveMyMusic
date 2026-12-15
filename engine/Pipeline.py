from __future__ import annotations

import time
import uuid
from pathlib import Path

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import calibratePreset
from engine.conductor.ConductorPass import runConductorPass
from engine.conductor.GlobalController import runGlobalController
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import REFERENCE_SCORES_DIR, EngineConfig, loadPreset
from engine.coupled.StateTensor import BeatClockLedger, StateTensor
from engine.coupled.UrtextTrackBuilder import toPascalStem
from engine.dna.CorpusBuilder import compileDnaUniverse
from engine.dna.DNASolver import SongDNAProfile, solveSongDna
from engine.dna.ExternalFetcher import DEFAULT_EXTERNAL_CORPUS_DIR
from engine.dna.VEBUniverse import DNAUniverseStore, UniverseManifest
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.ingress.CodecProfile import dynamicStorageKey, resolveEffectiveCodecProfile
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.PipelineRMSExport import (
    assembleRecoveryResult,
    exportOptionalHeatmap,
    finalizeAndExportDualTracks,
    writeByokAuditTrace,
)
from engine.PipelineFrontend import (
    computeRoutingPlan,
    ensureCalibrationTemplates,
    runDnaBridgeStage,
    runFrontendStage,
)
from engine.PipelineRefinement import (
    runByokRefinerStage,
    runEigenAndDnaJudgeStage,
)
from engine.ropetree.HybridRefiner import runHybridRopetreeDnaLoop
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import RecoveryResult
from engine.spectral.CQTNMF import transcribeAudioNmf
from engine.spectral.DualBandInterpolator import applyDualBandPerNoteInterpolation
from engine.spectral.EigenNewton import HotSpectralDB, buildHotSpectralDb
from engine.spectral.MIDISeed import fuseSeedMidi, loadSeedMidi
from engine.structure import analyzeMusicalForm, analyzeStructure
from engine.synthesis.ArticulationFSM import applyArticulationFsm
from engine.synthesis.DualClockBus import DualClockBusConfig, runDualClockBus
from engine.synthesis.DynamicMixerSolver import solveDynamicsAndMixer


def _buildBarBoundsForBus(structure, durationSec: float) -> list[tuple[int, float, float]]:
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


def _capturePipelineBusBaseline(
    stateTensor: StateTensor,
    graph,
    structure,
    hotDb: HotSpectralDB | None,
    preset,
    store: DeTailStore,
    hallProf,
    cfg: EngineConfig,
    codecProfile,
) -> None:
    """Resurrected `R1` Pass-1 DualClockBus baseline: snapshots frozen `(alpha0, beta0, gamma0, eq0, diag_0)`."""
    if hotDb is None or not graph.notes:
        return
    barBounds = _buildBarBoundsForBus(structure, graph.durationSec)
    stateTensor.beatClock = BeatClockLedger(
        barBounds=barBounds,
        beatTimesSec=list(structure.beatTimesSec or []),
        downbeatBeatIndices=list(structure.downbeatBeatIndices or []),
    )
    if not barBounds:
        return
    instIds = [i.id for i in preset.instruments]
    multiBasis = store.loadMultiDynamicBasis(
        presetName=preset.name, instrumentIds=instIds, codecProfile=codecProfile
    )
    if not multiBasis.layers:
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


def runCalibration(
    cfg: EngineConfig,
    pitchesByInstrument: dict[str, list[int]] | None = None,
) -> int:
    """Calibrate all instrument patches in `cfg.preset` via batched MuseScore 4 CLI."""
    preset = loadPreset(cfg.preset)
    store = DeTailStore(cfg.calibration.calibrationDbPath)
    return calibratePreset(
        preset=preset,
        store=store,
        cqtCfg=cfg.cqt,
        calCfg=cfg.calibration,
        musescorePath=cfg.musescorePath,
        ffmpegPath=cfg.ffmpegPath,
        pitchesByInstrument=pitchesByInstrument,
    )


def runTrainPrior(
    cfg: EngineConfig,
    scoresDir: str | Path | None = None,
) -> tuple[int, Path]:
    """Fit empirical Bayesian orchestration prior from .mid/.musicxml files into SQLite."""
    preset = loadPreset(cfg.preset)
    targetDir = Path(scoresDir) if scoresDir is not None else REFERENCE_SCORES_DIR
    prior = OrchestrationPrior(presetName=preset.name)
    parsed = prior.fitFromDirectory(targetDir, preset)
    dbPath = Path(cfg.calibration.calibrationDbPath)
    prior.saveToSqlite(dbPath)
    return parsed, dbPath


def runBuildDnaUniverse(
    cfg: EngineConfig,
    scoresDir: str | Path | None = None,
) -> tuple[UniverseManifest, dict[str, int]]:
    """Compile real open-source scores + live recordings into the invariant .smmdna blackbox."""
    preset = loadPreset(cfg.preset)
    calDb = Path(cfg.calibration.calibrationDbPath)
    calStore = DeTailStore(calDb) if calDb.exists() else None
    targetDir = Path(scoresDir) if scoresDir is not None else DEFAULT_EXTERNAL_CORPUS_DIR
    return compileDnaUniverse(
        preset=preset,
        outDbPath=cfg.dna.universeDbPath,
        piecesPerStyle=cfg.dna.piecesPerStyle,
        barsPerPiece=cfg.dna.barsPerPiece,
        codecProfile=cfg.dna.codecProfile,
        scoresDir=targetDir,
        calibrationStore=calStore,
        musescorePath=cfg.musescorePath,
        ffmpegPath=cfg.ffmpegPath,
        cqtCfg=cfg.cqt,
        autoFetchExternal=cfg.dna.autoFetchExternal,
        downloadLiveAudio=cfg.dna.downloadLiveAudio,
    )


def runAnalyzeSongDna(
    graph,
    cfg: EngineConfig,
    audio: np.ndarray | None = None,
    sampleRate: int = 44100,
    pieceId: str = "target",
) -> SongDNAProfile:
    """Dynamically pack bar footprints against the vEB blackbox and solve SongDNAProfile."""
    preset = loadPreset(cfg.preset)
    universeStore = DNAUniverseStore(cfg.dna.universeDbPath)
    calDb = Path(cfg.calibration.calibrationDbPath)
    calStore = DeTailStore(calDb) if calDb.exists() else None
    dynKey = dynamicStorageKey("mf", cfg.calibration.youtubeCodec)
    return solveSongDna(
        graph=graph,
        preset=preset,
        universeStore=universeStore,
        audio=audio,
        sampleRate=sampleRate,
        calibrationStore=calStore,
        dynamicKey=dynKey,
        cqtCfg=cfg.cqt,
        pieceId=pieceId,
        topK=cfg.dna.topKMatches,
        vebKeyRadius=cfg.dna.vebCandidateRadius,
    )


def runRecoveryStage1(
    inputAudio: str | Path,
    outDir: str | Path,
    cfg: EngineConfig,
    seedMidi: str | Path | None = None,
    exportMscz: bool = True,
    autoCalibrate: bool = True,
    title: str | None = None,
) -> RecoveryResult:
    """Execute Stage 1 End-to-End Core Pipeline (FFmpeg -> Structure -> CQT-NMF -> MusicXML/.mscz)."""
    t0 = time.perf_counter()
    src = Path(inputAudio).resolve()
    outRoot = Path(outDir).resolve()
    outRoot.mkdir(parents=True, exist_ok=True)

    preset = loadPreset(cfg.preset)
    store = DeTailStore(cfg.calibration.calibrationDbPath)
    if autoCalibrate and store.countTemplates(preset.name, cfg.calibration.probeDynamic) == 0:
        calibratePreset(
            preset=preset,
            store=store,
            cqtCfg=cfg.cqt,
            calCfg=cfg.calibration,
            musescorePath=cfg.musescorePath,
            ffmpegPath=cfg.ffmpegPath,
        )

    audio, sr = decodeAudio(src, sampleRate=cfg.cqt.sampleRate, ffmpegPath=cfg.ffmpegPath)
    structure = analyzeStructure(audio, sr, sourcePath=src, cfg=cfg.structure)
    seedNotes = loadSeedMidi(seedMidi, preset) if seedMidi else None
    graph = transcribeAudioNmf(
        audio=audio,
        structure=structure,
        preset=preset,
        store=store,
        cqtCfg=cfg.cqt,
        nmfCfg=cfg.nmf,
        dynamic=cfg.calibration.probeDynamic,
        seedNotes=seedNotes,
    )
    if seedNotes:
        graph = fuseSeedMidi(graph, seedNotes)

    stem = src.stem
    pStem = toPascalStem(stem)
    xmlOut = outRoot / f"{pStem}Recovered.musicxml"
    msczOut = (outRoot / f"{pStem}Recovered.mscz") if exportMscz else None
    xmlPath, msczPath = exportCandidateGraph(
        graph=graph,
        preset=preset,
        outMusicxml=xmlOut,
        outMscz=msczOut,
        title=title or f"Recovered - {stem}",
        exportCfg=cfg.export,
        musescorePath=cfg.musescorePath,
    )
    return RecoveryResult(
        inputAudio=src,
        musicxmlPath=xmlPath,
        msczPath=msczPath,
        structure=structure,
        noteCount=len(graph.notes),
        notesPerInstrument=graph.notesPerInstrument,
        nmfReconstructionError=graph.nmfReconstructionError,
        frontendMode="calibrated_cqt_nmf",
        elapsedSec=round(time.perf_counter() - t0, 3),
    )


def runRecoveryStage2(
    inputAudio: str | Path,
    outDir: str | Path,
    cfg: EngineConfig,
    seedMidi: str | Path | None = None,
    exportMscz: bool = True,
    autoCalibrate: bool = True,
    title: str | None = None,
    runId: str | None = None,
    precomputedViews: dict | None = None,
    stateless: bool = True,
) -> RecoveryResult:
    """Execute Pure-Stateless Full Recovery Pipeline (Ingress -> Frontend -> Sphere/DNA -> Export)."""
    _ = precomputedViews, stateless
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
        runId=effectiveRunId,
        sampleRate=sr,
        durationSec=structure.durationSec,
        leadInSec=structure.leadInSec,
        tuningCents=float(hallProf.tuningCents),
        primaryArchetype=routingPlan.primaryArchetype,
    ) as stateTensor:
        fe = runFrontendStage(
            audio=audio,
            sr=sr,
            structure=structure,
            preset=preset,
            store=store,
            prior=prior,
            hallProf=hallProf,
            routingPlan=routingPlan,
            cfg=cfg,
            codecProfile=codecProfile,
            effectiveDynKey=effectiveDynKey,
            effectiveRunId=effectiveRunId,
            seedNotes=seedNotes,
            stateTensor=stateTensor,
            hotDb=hotDb,
        )
        graph, structure = fe.graph, fe.structure
        itersDone, meanSliceRes = fe.itersDone, fe.meanSliceRes
        _capturePipelineBusBaseline(
            stateTensor, graph, structure, hotDb, preset, store, hallProf, cfg, codecProfile
        )

        articulated = applyArticulationFsm(
            notes=fe.refinedNotes,
            tempoBpm=graph.tempoBpm,
            synthCfg=cfg.synthesis,
            store=store,
            presetName=preset.name,
            hallRt60Sec=float(hallProf.rt60Sec),
            pedals=graph.pedals,
        )
        counts: dict[str, int] = {inst.id: 0 for inst in preset.instruments}
        for n in articulated:
            counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
        residualBars = [fe.latestBarsByMeasure[m] for m in sorted(fe.latestBarsByMeasure)]
        graph = graph.model_copy(
            update={
                "notes": articulated,
                "notesPerInstrument": counts,
                "residualBars": residualBars,
                "leadInSec": structure.leadInSec,
                "featureRoutingPlan": routingPlan.model_dump(),
            }
        )

        graph, mixerSol = solveDynamicsAndMixer(
            graph=graph,
            audio=audio,
            preset=preset,
            store=store,
            cqtCfg=cfg.cqt,
            synthCfg=cfg.synthesis,
            dynamicRef=effectiveDynKey,
            enableLsqMixer=routingPlan.enableLsqMultitrackMixer,
        )
        formMarkers, octaveShifts = analyzeMusicalForm(graph=graph, preset=preset, stateTensor=stateTensor)
        graph = graph.model_copy(update={"formMarkers": formMarkers, "octaveShifts": octaveShifts})

        if hotDb is not None:
            graph, _ = applyDualBandPerNoteInterpolation(
                graph=graph,
                hotDb=hotDb,
                audio=audio,
                sampleRate=sr,
                cqtCfg=cfg.cqt,
                hallRt60Sec=float(hallProf.rt60Sec),
                enablePedalDemudder=routingPlan.enablePedalDemudder,
                skipOnsetShift=fe.soloPianoMode,
            )

        graph, sphereProf, _ = runGlobalController(
            graph=graph, audio=audio, preset=preset, sampleRate=sr, hallProfile=hallProf, stateTensor=stateTensor
        )
        motifGraph = stateTensor.motifLedger.motifGraph if stateTensor.motifLedger is not None else None
    graph, conductorReport = runConductorPass(
        graph=graph,
        preset=preset,
        structure=structure,
        cfg=cfg.conductor,
        enableCircle2FamilyPromotion=routingPlan.enableRtreeCircle2FamilyPromotion,
    )

    dnaOut = runDnaBridgeStage(
        graph=graph,
        preset=preset,
        prior=prior,
        cfg=cfg,
        audio=audio,
        sr=sr,
        store=store,
        effectiveDynKey=effectiveDynKey,
        pieceStem=src.stem,
        soloPianoMode=fe.soloPianoMode,
    )
    graph, prior = dnaOut.graph, dnaOut.prior

    isNeuralMode = fe.soloPianoMode or fe.neuralOrchMode
    if isNeuralMode:
        graph, _ = quantizeGraphDp(graph, cfg=cfg.conductor)
        graph, hybridResBars, ropeRep = runHybridRopetreeDnaLoop(
            graph=graph,
            fullAudio=audio,
            sampleRate=sr,
            preset=preset,
            store=store,
            adaptedPrior=prior,
            hall=hallProf,
            cqtCfg=cfg.cqt,
            ropeCfg=cfg.ropetree,
            exportCfg=cfg.export,
            runId=effectiveRunId,
            musescorePath=cfg.musescorePath,
            ffmpegPath=cfg.ffmpegPath,
            codecProfile=codecProfile,
            renderMusesounds=cfg.synthesis.renderDirtySlices,
            hotDb=hotDb,
        )
        if hybridResBars:
            residualBars = hybridResBars
            meanSliceRes = ropeRep.meanSliceResidualAfter
        itersDone = max(itersDone, ropeRep.musesoundsRendersExecuted)

    ej = runEigenAndDnaJudgeStage(
        graph=graph,
        hotDb=hotDb,
        sphereProf=sphereProf,
        audio=audio,
        hallProf=hallProf,
        preset=preset,
        store=store,
        prior=prior,
        songDna=dnaOut.songDna,
        residualBars=residualBars,
        routingPlan=routingPlan,
        cfg=cfg,
        codecProfile=codecProfile,
        effectiveDynKey=effectiveDynKey,
    )
    byok = runByokRefinerStage(
        graph=ej.graph,
        preset=preset,
        cfg=cfg,
        songDna=dnaOut.songDna,
        universeStore=dnaOut.universeStore,
        hotDb=ej.hotDb,
        eigenReport=ej.eigenReport,
        eigenByokCtx=ej.eigenByokCtx,
        dnaJudgmentsDicts=ej.dnaJudgmentsDicts,
        motifAnchorComps=ej.motifAnchorComps,
        residualBars=residualBars,
        audio=audio,
        sr=sr,
        store=store,
        prior=prior,
        codecProfile=codecProfile,
        effectiveDynKey=effectiveDynKey,
        pieceStem=src.stem,
    )
    stem = src.stem
    scoreTitle = title or f"Recovered - {stem}"
    dualOut = finalizeAndExportDualTracks(
        trackAPreQuant=byok.graph,
        outRoot=outRoot,
        stem=stem,
        scoreTitle=scoreTitle,
        preset=preset,
        routingPlan=routingPlan,
        cfg=cfg,
        audio=audio,
        sr=sr,
        exportMscz=exportMscz,
        store=store,
        prior=prior,
        hallProf=hallProf,
        songDna=byok.songDna,
        motifGraph=motifGraph,
    )
    graph, xmlPath, msczPath = dualOut.graphA, dualOut.xmlPathA, dualOut.msczPathA
    itersDone += dualOut.rmsIters
    writeByokAuditTrace(outRoot, stem, src, preset, byok.byokProviderUsed, byok.byokReceipts)
    hmJson, hmHtml = exportOptionalHeatmap(
        residualBars=residualBars,
        outRoot=outRoot,
        stem=stem,
        title=scoreTitle,
        preset=preset,
        codecProfile=codecProfile,
        graph=graph,
        structure=structure,
        frontendMode=fe.frontendMode,
        mixerSol=mixerSol,
        hallProf=hallProf,
        sphereProf=ej.sphereProf,
        eigenReport=byok.eigenReport,
        songDna=byok.songDna,
        isNeuralMode=isNeuralMode,
    )
    return assembleRecoveryResult(
        src=src,
        xmlPath=xmlPath,
        msczPath=msczPath,
        heatmapJsonPath=hmJson,
        heatmapHtmlPath=hmHtml,
        structure=structure,
        graph=graph,
        meanSliceRes=meanSliceRes,
        itersDone=itersDone,
        codecProfile=codecProfile,
        frontendMode=fe.frontendMode,
        conductorReport=conductorReport,
        byokProviderUsed=byok.byokProviderUsed,
        refinerPatches=byok.refinerPatches,
        songDna=byok.songDna,
        dnaOvercorrectionsBlocked=byok.dnaOvercorrectionsBlocked,
        dnaNormBefore=dnaOut.dnaNormBefore,
        dnaNormAfter=byok.dnaNormAfter,
        mixerSol=mixerSol,
        residualBars=residualBars,
        hallProf=hallProf,
        eigenReport=byok.eigenReport,
        sphereProf=ej.sphereProf,
        elapsedSec=time.perf_counter() - t0,
        urtextMusicxmlPath=dualOut.urtextXmlPath,
        urtextMsczPath=dualOut.urtextMsczPath,
        urtextDiffPath=dualOut.urtextDiffPath,
        urtextEditsApplied=dualOut.urtextEditsApplied,
        urtextNoteCount=dualOut.urtextNoteCount,
    )
