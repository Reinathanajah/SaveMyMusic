from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import calibratePreset
from engine.Config import REFERENCE_SCORES_DIR, EngineConfig, loadPreset
from engine.coupled.CoupledGraphRunner import runCoupled12WaveGraph
from engine.coupled.UrtextTrackBuilder import toPascalStem
from engine.dna.CorpusBuilder import compileDnaUniverse
from engine.dna.DNASolver import SongDNAProfile, solveSongDna
from engine.dna.ExternalFetcher import DEFAULT_EXTERNAL_CORPUS_DIR
from engine.dna.VEBUniverse import DNAUniverseStore, UniverseManifest
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.ingress.CodecProfile import dynamicStorageKey
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import RecoveryResult
from engine.spectral.CQTNMF import transcribeAudioNmf
from engine.spectral.MIDISeed import fuseSeedMidi, loadSeedMidi
from engine.structure import analyzeStructure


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
    """Execute Pure-Stateless 12-Wave Coupled DAG Recovery Pipeline (`CoupledGraphRunner`)."""
    _ = precomputedViews, stateless
    return runCoupled12WaveGraph(
        inputAudio=inputAudio,
        outDir=outDir,
        cfg=cfg,
        seedMidi=seedMidi,
        exportMscz=exportMscz,
        autoCalibrate=autoCalibrate,
        title=title,
        runId=runId,
    )
