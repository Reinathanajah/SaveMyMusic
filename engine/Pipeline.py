from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import time
from pathlib import Path
from typing import Any, TypeVar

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
from engine.ingress.CodecProfile import dynamicStorageKey, resolveEffectiveCodecProfile
from engine.ingress.FFmpegLoader import decodeAudio
from engine.PipelineFrontend import _hasCompleteInstrumentTemplates
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, RecoveryResult
from engine.spectral.CQTNMF import transcribeAudioNmf
from engine.spectral.MIDISeed import fuseSeedMidi, loadSeedMidi
from engine.structure import analyzeStructure

_TStore = TypeVar("_TStore")


@contextmanager
def _managedStore(store: _TStore) -> Iterator[_TStore]:
    """Ensure SQLite-backed stores close cleanly on exit (prevents Windows file locks)."""
    try:
        yield store
    finally:
        closeFn = getattr(store, "close", None)
        if callable(closeFn):
            closeFn()


def runCalibration(
    cfg: EngineConfig,
    pitchesByInstrument: dict[str, list[int]] | None = None,
) -> int:
    """Calibrate all instrument patches in `cfg.preset` via batched MuseScore 4 CLI."""
    preset = loadPreset(cfg.preset)
    with _managedStore(DeTailStore(cfg.calibration.calibrationDbPath)) as store:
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
    if not targetDir.is_dir():
        raise FileNotFoundError(f"Scores directory not found: {targetDir}")
    prior = OrchestrationPrior(presetName=preset.name)
    parsed = prior.fitFromDirectory(targetDir, preset)
    dbPath = Path(cfg.calibration.calibrationDbPath)
    if parsed == 0:
        raise ValueError(
            f"No valid .mid/.musicxml scores parsed from '{targetDir}'; "
            f"refusing to overwrite existing prior at '{dbPath}'."
        )
    prior.saveToSqlite(dbPath)
    return parsed, dbPath


def runBuildDnaUniverse(
    cfg: EngineConfig,
    scoresDir: str | Path | None = None,
) -> tuple[UniverseManifest, dict[str, int]]:
    """Compile real open-source scores + live recordings into the invariant .smmdna blackbox."""
    preset = loadPreset(cfg.preset)
    calDb = Path(cfg.calibration.calibrationDbPath)
    targetDir = Path(scoresDir) if scoresDir is not None else DEFAULT_EXTERNAL_CORPUS_DIR
    if scoresDir is not None and not cfg.dna.autoFetchExternal and not targetDir.is_dir():
        raise FileNotFoundError(f"Scores directory not found: {targetDir}")
    with _managedStore(DeTailStore(calDb) if calDb.is_file() else None) as calStore:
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
    graph: CandidateNoteGraph,
    cfg: EngineConfig,
    audio: np.ndarray | None = None,
    sampleRate: int = 44100,
    pieceId: str = "target",
) -> SongDNAProfile:
    """Dynamically pack bar footprints against the vEB blackbox and solve SongDNAProfile."""
    universeDb = Path(cfg.dna.universeDbPath)
    if not universeDb.is_file() or universeDb.stat().st_size == 0:
        raise FileNotFoundError(
            f"Compiled DNA universe store not found or empty: {universeDb}. "
            "Run build-dna-universe first."
        )
    if isinstance(sampleRate, bool) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if audio is not None and int(sampleRate) != int(cfg.cqt.sampleRate):
        raise ValueError(
            f"Audio sampleRate ({sampleRate} Hz) does not match cfg.cqt.sampleRate "
            f"({cfg.cqt.sampleRate} Hz); resample audio before runAnalyzeSongDna."
        )
    preset = loadPreset(cfg.preset)
    calDb = Path(cfg.calibration.calibrationDbPath)
    dynKey = dynamicStorageKey(cfg.calibration.probeDynamic, cfg.dna.codecProfile)
    with _managedStore(DNAUniverseStore(universeDb)) as universeStore, _managedStore(
        DeTailStore(calDb) if calDb.is_file() else None
    ) as calStore:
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
    if not src.is_file():
        raise FileNotFoundError(f"Input audio file not found: {src}")
    if seedMidi is not None and not Path(seedMidi).is_file():
        raise FileNotFoundError(f"Seed MIDI file not found: {seedMidi}")

    preset = loadPreset(cfg.preset)
    outRoot = Path(outDir).resolve()
    outRoot.mkdir(parents=True, exist_ok=True)
    codecProfile = resolveEffectiveCodecProfile(src, cfg.calibration.youtubeCodec)
    dynKey = dynamicStorageKey(cfg.calibration.probeDynamic, codecProfile)

    with _managedStore(DeTailStore(cfg.calibration.calibrationDbPath)) as store:
        if autoCalibrate and not _hasCompleteInstrumentTemplates(store, preset, dynKey):
            calCfgEff = cfg.calibration.model_copy(update={"youtubeCodec": codecProfile})
            calibratePreset(
                preset=preset,
                store=store,
                cqtCfg=cfg.cqt,
                calCfg=calCfgEff,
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
            dynamic=dynKey,
            seedNotes=seedNotes,
        )

    if seedNotes:
        graph = fuseSeedMidi(graph, seedNotes)

    stem = src.stem
    pStem = toPascalStem(stem).strip() or "Score"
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
        youtubeCodec=codecProfile,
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
    precomputedViews: dict[int, Any] | None = None,
    stateless: bool = True,
) -> RecoveryResult:
    """
    Execute Pure-Stateless 12-Wave Coupled DAG Recovery Pipeline (`CoupledGraphRunner`).

    When `stateless=True` (the only supported mode), any injected `precomputedViews` cache is
    intentionally ignored to guarantee byte-deterministic stateless execution. Passing
    `stateless=False` fails loud with `ValueError`.
    """
    if not stateless:
        raise ValueError(
            "runRecoveryStage2 only supports stateless=True (pure-stateless 12-Wave Coupled DAG); "
            "stateful execution is unsupported."
        )
    _ = precomputedViews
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
