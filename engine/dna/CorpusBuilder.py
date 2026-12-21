from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CQTConfig
from engine.dna.BarPacker import packGraphToBarFootprints
from engine.dna.ExternalFetcher import (
    DEFAULT_EXTERNAL_CORPUS_DIR,
    DEFAULT_SCALED_CORPUS_DIR,
    alignLiveAudioToScoreBarSpans,
    alignLiveAudioToScoreBars,
    fetchRealExternalCorpus,
    fetchScaledExternalCorpus,
    isHeldOutPath,
)
from engine.dna.Schema import BarFootprintNode
from engine.dna.ScoreParsers import (
    STYLE_CATALOG,
    _STYLE_EXPRESSION_WORD,
    _inferStyleFromPath,
    _mapInstrumentForExternal,
    parseExternalMidiToGraph,
    parseExternalMusicxmlToGraph,
)
from engine.dna.VEBUniverse import DNAUniverseStore, UniverseManifest
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import CodecProfile, applyForwardCodecFile, dynamicStorageKey
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import CandidateNoteGraph, InstrumentationPreset

_LOGGER = logging.getLogger(__name__)


def _findPairedLiveAudio(scorePath: Path) -> Path | None:
    """Locate a paired live concert recording beside `score_path` (`<stem>_live.*`)."""
    for ext in (".ogg", ".mp3", ".flac", ".mp4", ".webm", ".wav"):
        for cand in (scorePath.with_name(f"{scorePath.stem}_live{ext}"), scorePath.with_suffix(ext)):
            if cand.exists() and cand.stat().st_size > 4096:
                return cand
    return None


def _makeExemplarHint(node: BarFootprintNode, audioSource: str = "ms4") -> str:
    """Create a compact, non-leaky stylistic hint string for Bagian C/D symbolic guidance."""
    expr = _STYLE_EXPRESSION_WORD.get(node.styleLabel, "espressivo")
    b1, b2 = node.basis1, node.basis2
    artScores = [
        ("staccato", b2.staccatoRatio), ("legato", b2.legatoRatio),
        ("tenuto", b2.tenutoRatio), ("accent", b2.accentRatio), ("appoggiatura", b2.appoggiaturaRatio),
    ]
    domArt, domVal = max(artScores, key=lambda kv: kv[1])
    if domVal < 0.18:
        domArt = "neutral"
    chromTag = "high" if (b1.chromaticRatio >= 0.25 or b1.harmonicTension >= 0.30) else ("mid" if b1.chromaticRatio >= 0.10 else "diatonic")
    return f"style={node.styleLabel}|expr={expr}|art={domArt}|chrom={chromTag}|tens={b1.harmonicTension:.2f}|sig={node.laplaceShard.meanDampingSigma:.1f}|src={audioSource}"


def _scanRealScores(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return [
        fp for fp in sorted(directory.rglob("*"))
        if fp.is_file()
        and fp.suffix.lower() in (".musicxml", ".mxl", ".xml", ".mid", ".midi")
        and not isHeldOutPath(str(fp))
    ]


def _parseScoreForCorpus(
    fp: Path,
    preset: InstrumentationPreset,
    maxBars: int,
    *,
    allowStringsTranscription: bool = False,
) -> CandidateNoteGraph | None:
    suf = fp.suffix.lower()
    if suf in (".musicxml", ".mxl", ".xml"):
        return parseExternalMusicxmlToGraph(fp, preset, maxBars=maxBars, allowStringsTranscription=allowStringsTranscription)
    if suf in (".mid", ".midi"):
        return parseExternalMidiToGraph(fp, preset, maxBars=maxBars, allowStringsTranscription=allowStringsTranscription)
    return None


def _finalizeCompiledUniverse(
    compiledPairs: list[tuple[BarFootprintNode, str]],
    outDbPath: str | Path,
    preset: InstrumentationPreset,
    codecProfile: CodecProfile,
) -> UniverseManifest:
    catalog = dict(STYLE_CATALOG)
    for node, _ in compiledPairs:
        if node.styleLabel not in catalog:
            catalog[node.styleLabel] = ("external", f"Real external corpus style: {node.styleLabel}")
    universe = DNAUniverseStore(outDbPath)
    return universe.writeCompiledUniverse(compiledPairs, catalog, preset.name, codecProfile)


def compileDnaUniverse(
    preset: InstrumentationPreset,
    outDbPath: str | Path,
    piecesPerStyle: int = 4,
    barsPerPiece: int = 16,
    codecProfile: CodecProfile = "youtube_opus128",
    scoresDir: str | Path | None = None,
    calibrationStore: DeTailStore | None = None,
    musescorePath: Path | None = None,
    ffmpegPath: Path | None = None,
    cqtCfg: CQTConfig | None = None,
    autoFetchExternal: bool = True,
    downloadLiveAudio: bool = True,
) -> tuple[UniverseManifest, dict[str, int]]:
    """100% Real External-Corpus Blackbox Universe Compiler."""
    ccfg = cqtCfg or CQTConfig()
    targetDir = Path(scoresDir).resolve() if scoresDir is not None else DEFAULT_EXTERNAL_CORPUS_DIR.resolve()
    scoreFiles = _scanRealScores(targetDir)
    if not scoreFiles and autoFetchExternal:
        fetchRealExternalCorpus(targetDir, max(1, int(piecesPerStyle)), downloadLiveAudio=downloadLiveAudio)
        scoreFiles = _scanRealScores(targetDir)
    if not scoreFiles:
        raise RuntimeError(f"No real external score files (.musicxml/.mxl/.mid) found in '{targetDir}'.")

    pieceSpecs = _collectPieceSpecs(scoreFiles, targetDir, preset, piecesPerStyle, barsPerPiece)
    if not pieceSpecs:
        raise RuntimeError(f"Failed to parse any valid real scores from '{targetDir}'.")

    dynKey = dynamicStorageKey("mf", codecProfile)
    compiledPairs, liveAligned = _renderAndPackPieces(
        pieceSpecs, preset, codecProfile, calibrationStore, dynKey, ccfg, musescorePath, ffmpegPath,
    )
    manifest = _finalizeCompiledUniverse(compiledPairs, outDbPath, preset, codecProfile)
    return manifest, {"external_pieces": len(pieceSpecs), "live_human_dtw_pieces": liveAligned, "total_pieces": len(pieceSpecs), "compiled_bar_nodes": manifest.totalNodes}


def _allowStringsCorpusTranscription(preset: InstrumentationPreset) -> bool:
    """Enable keyboard-to-strings transcription only for pure string presets (vocal/brass/percussion blocked)."""
    return bool(preset.instruments) and all(i.family == "strings" for i in preset.instruments)


def _collectPieceSpecs(
    scoreFiles: list[Path],
    targetDir: Path,
    preset: InstrumentationPreset,
    piecesPerStyle: int,
    barsPerPiece: int,
) -> list[tuple[str, str, CandidateNoteGraph, Path | None]]:
    # shortcut: v1 chamber_strings test compat on piano external_corpus, remove when chamber_strings tests use native StringQuartets
    allowStringsTx = _allowStringsCorpusTranscription(preset)
    perStyleSeen: dict[str, int] = {}
    pieceSpecs: list[tuple[str, str, CandidateNoteGraph, Path | None]] = []
    for fp in scoreFiles:
        lbl = _inferStyleFromPath(fp, targetDir)
        if piecesPerStyle > 0 and perStyleSeen.get(lbl, 0) >= piecesPerStyle:
            continue
        graph = _parseScoreForCorpus(fp, preset, max(4, int(barsPerPiece)), allowStringsTranscription=allowStringsTx)
        if graph is None or not graph.notes:
            continue
        pieceId = f"{lbl}_{perStyleSeen.get(lbl, 0):03d}_{fp.stem}"
        pieceSpecs.append((pieceId, lbl, graph, _findPairedLiveAudio(fp)))
        perStyleSeen[lbl] = perStyleSeen.get(lbl, 0) + 1
    return pieceSpecs


def _safeIndexedStem(idx: int, pieceId: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in pieceId)
    return f"{idx:04d}_{safe[:56]}"


def _loadRenderedReferencePcm(
    wavPath: Path,
    codecProfile: CodecProfile,
    ccfg: CQTConfig,
    ffmpegPath: Path | None,
) -> tuple[np.ndarray, int]:
    if codecProfile != "none":
        return applyForwardCodecFile(
            wavPath, codecProfile=codecProfile, sampleRate=ccfg.sampleRate, ffmpegPath=ffmpegPath
        )
    return decodeAudio(wavPath, sampleRate=ccfg.sampleRate, ffmpegPath=ffmpegPath)


def _renderAndPackPieces(
    pieceSpecs: list[tuple[str, str, CandidateNoteGraph, Path | None]],
    preset: InstrumentationPreset,
    codecProfile: CodecProfile,
    calibrationStore: DeTailStore | None,
    dynKey: str,
    ccfg: CQTConfig,
    musescorePath: Path | None,
    ffmpegPath: Path | None,
) -> tuple[list[tuple[BarFootprintNode, str]], int]:
    compiledPairs: list[tuple[BarFootprintNode, str]] = []
    liveAligned = 0
    with tempfile.TemporaryDirectory(prefix="smm_real_dna_universe_") as tmpdir:
        tmp = Path(tmpdir)
        ms4Jobs, jobMeta = [], []
        for idx, (pieceId, styleLabel, graph, liveAudio) in enumerate(pieceSpecs):
            stem = _safeIndexedStem(idx, pieceId)
            xp, wp = tmp / f"{stem}.musicxml", tmp / f"{stem}.wav"
            writeMusicxmlScore(graph=graph, preset=preset, outMusicxml=xp, title=stem)
            ms4Jobs.append((xp, wp))
            jobMeta.append((pieceId, styleLabel, graph, wp, liveAudio))
        runMusescoreBatch(ms4Jobs, musescorePath=musescorePath, timeoutSec=900)
        for pieceId, styleLabel, graph, wp, liveAudio in jobMeta:
            refPcm, sr = _loadRenderedReferencePcm(wp, codecProfile, ccfg, ffmpegPath)
            aligned = alignLiveAudioToScoreBars(graph, refPcm, liveAudio, sr, ffmpegPath, ccfg) if (liveAudio and liveAudio.exists()) else None
            liveAligned += 1 if aligned else 0
            srcTag = "live_human_dtw" if aligned else "ms4_real_score"
            for node in packGraphToBarFootprints(graph, preset, refPcm, sr, calibrationStore, dynKey, ccfg, pieceId, styleLabel, False, aligned or None):
                compiledPairs.append((node, _makeExemplarHint(node, audioSource=srcTag)))
    return compiledPairs, liveAligned


def _collectScaledSpecs(
    scoreFiles: list[Path],
    targetDir: Path,
    preset: InstrumentationPreset,
    maxPerStyle: int,
    maxBars: int,
) -> tuple[list[tuple[str, str, CandidateNoteGraph, Path]], list[tuple[str, str, CandidateNoteGraph]]]:
    allowStringsTx = _allowStringsCorpusTranscription(preset)
    pairedFiles = [(fp, _findPairedLiveAudio(fp)) for fp in scoreFiles]
    pairedFiles.sort(key=lambda item: (0 if item[1] is not None else 1, str(item[0])))
    perStyleSeen: dict[str, int] = {}
    liveSpecs: list[tuple[str, str, CandidateNoteGraph, Path]] = []
    scoreOnlySpecs: list[tuple[str, str, CandidateNoteGraph]] = []
    for fp, liveAudio in pairedFiles:
        lbl = _inferStyleFromPath(fp, targetDir)
        if maxPerStyle > 0 and perStyleSeen.get(lbl, 0) >= maxPerStyle:
            continue
        graph = _parseScoreForCorpus(fp, preset, maxBars, allowStringsTranscription=allowStringsTx)
        if graph is None or len(graph.notes) < 8:
            continue
        pieceId = f"{lbl}_{perStyleSeen.get(lbl, 0):03d}_{fp.stem}"
        perStyleSeen[lbl] = perStyleSeen.get(lbl, 0) + 1
        if liveAudio is not None and liveAudio.exists():
            liveSpecs.append((pieceId, lbl, graph, liveAudio))
        else:
            scoreOnlySpecs.append((pieceId, lbl, graph))
    return liveSpecs, scoreOnlySpecs


def _packSingleLiveDtwItem(
    pid: str,
    lbl: str,
    subGraph: CandidateNoteGraph,
    wp: Path,
    liveAudio: Path,
    cacheJson: Path,
    preset: InstrumentationPreset,
    calibrationStore: DeTailStore | None,
    dynKey: str,
    ccfg: CQTConfig,
    ffmpegPath: Path | None,
    codecProfile: CodecProfile,
) -> list[tuple[BarFootprintNode, str]] | None:
    if not (wp.exists() and wp.stat().st_size > 2048):
        return None
    try:
        refPcm, sr = _loadRenderedReferencePcm(wp, codecProfile, ccfg, ffmpegPath)
        aligned, trueSpansSec, srL = alignLiveAudioToScoreBarSpans(subGraph, refPcm, liveAudio, sr, ffmpegPath, ccfg)
        if not aligned:
            return None
        spansJson = {str(mK): [t0S, t1S] for mK, (t0S, t1S) in sorted(trueSpansSec.items())}
        cacheJson.write_text(json.dumps({"sr": srL, "spans": spansJson}), encoding="utf-8")
        nodes = packGraphToBarFootprints(subGraph, preset, refPcm, sr, calibrationStore, dynKey, ccfg, pid, lbl, False, aligned)
        return [(node, _makeExemplarHint(node, audioSource="live_human_dtw")) for node in nodes]
    except (OSError, RuntimeError, ValueError) as exc:
        _LOGGER.warning("Skipping live DTW render pack for piece '%s': %s", pid, exc)
        return None


def _packLiveDtwRenders(
    needRender: list[tuple[int, str, str, CandidateNoteGraph, Path, Path]],
    preset: InstrumentationPreset,
    calibrationStore: DeTailStore | None,
    dynKey: str,
    ccfg: CQTConfig,
    musescorePath: Path | None,
    ffmpegPath: Path | None,
    codecProfile: CodecProfile = "none",
) -> tuple[list[tuple[BarFootprintNode, str]], set[int]]:
    pairs: list[tuple[BarFootprintNode, str]] = []
    packedIdxs: set[int] = set()
    if not needRender:
        return pairs, packedIdxs
    with tempfile.TemporaryDirectory(prefix="smm_scaled_live_dna_") as tmpdir:
        tmp = Path(tmpdir)
        ms4Jobs, meta = [], []
        for idxJob, (idxL, pid, lbl, subGraph, liveAudio, cacheJson) in enumerate(needRender):
            stem = _safeIndexedStem(idxJob, pid)
            xp, wp = tmp / f"{stem}.musicxml", tmp / f"{stem}.wav"
            writeMusicxmlScore(graph=subGraph, preset=preset, outMusicxml=xp, title=stem)
            ms4Jobs.append((xp, wp))
            meta.append((idxL, pid, lbl, subGraph, wp, liveAudio, cacheJson))
        try:
            runMusescoreBatch(ms4Jobs, musescorePath=musescorePath, timeoutSec=600)
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            _LOGGER.warning("MuseScore batch render for live DTW DNA corpus failed: %s", exc)
        for idxL, pid, lbl, subGraph, wp, liveAudio, cacheJson in meta:
            itemPairs = _packSingleLiveDtwItem(
                pid, lbl, subGraph, wp, liveAudio, cacheJson, preset,
                calibrationStore, dynKey, ccfg, ffmpegPath, codecProfile,
            )
            if itemPairs:
                pairs.extend(itemPairs)
                packedIdxs.add(idxL)
    return pairs, packedIdxs


def _loadCachedLiveBarSlices(liveAudio: Path, cacheJson: Path, ccfg: CQTConfig, ffmpegPath: Path | None) -> dict[int, np.ndarray] | None:
    if not (cacheJson.exists() and cacheJson.stat().st_size > 16):
        return None
    try:
        spans = json.loads(cacheJson.read_text(encoding="utf-8")).get("spans", {})
        if not spans:
            return None
        livePcm, srL = decodeAudio(liveAudio, sampleRate=ccfg.sampleRate, ffmpegPath=ffmpegPath)
        barSlices: dict[int, np.ndarray] = {}
        for mStr, (t0S, t1S) in spans.items():
            s0 = max(0, min(len(livePcm) - 1, int(round(float(t0S) * srL))))
            s1 = max(s0 + 1024, min(len(livePcm), int(round(float(t1S) * srL))))
            if s1 - s0 >= 1024:
                barSlices[int(mStr)] = livePcm[s0:s1]
        return barSlices or None
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        _LOGGER.warning("Failed loading cached live DTW bar slices %s: %s", cacheJson, exc)
        return None


def _prepareLiveSpecs(
    liveSpecs: list[tuple[str, str, CandidateNoteGraph, Path]],
    maxBars: int,
) -> tuple[list[tuple[str, str, CandidateNoteGraph, Path, Path]], list[tuple[int, str, str, CandidateNoteGraph, Path, Path]]]:
    preparedLive, needRender = [], []
    for idxL, (pid, lbl, graph, liveAudio) in enumerate(liveSpecs):
        capSec = min(18, maxBars) * graph.timeSigNum * (4.0 / graph.timeSigDen) * (60.0 / max(25.0, graph.tempoBpm))
        subNotes = [n for n in graph.notes if n.onsetSec < capSec - 0.02]
        chosenNotes = subNotes if subNotes else graph.notes[:64]
        if not chosenNotes:
            continue
        maxNoteEnd = max(n.offsetSec for n in chosenNotes)
        subDur = max(min(graph.durationSec, capSec), maxNoteEnd)
        subG = graph.model_copy(update={"durationSec": subDur, "notes": chosenNotes})
        cacheJson = liveAudio.with_name(f"{liveAudio.stem}_dtw_bars.json")
        preparedLive.append((pid, lbl, subG, liveAudio, cacheJson))
        if not (cacheJson.exists() and cacheJson.stat().st_size > 16):
            needRender.append((idxL, pid, lbl, subG, liveAudio, cacheJson))
    return preparedLive, needRender


def _packRemainingScaledSpecs(
    preparedLive: list[tuple[str, str, CandidateNoteGraph, Path, Path]],
    packedIdxs: set[int],
    scoreOnlySpecs: list[tuple[str, str, CandidateNoteGraph]],
    preset: InstrumentationPreset,
    calibrationStore: DeTailStore | None,
    dynKey: str,
    ccfg: CQTConfig,
    ffmpegPath: Path | None,
) -> tuple[list[tuple[BarFootprintNode, str]], int]:
    extraPairs: list[tuple[BarFootprintNode, str]] = []
    cachedAligned = 0
    for idxL, (pid, lbl, subG, liveAudio, cacheJson) in enumerate(preparedLive):
        if idxL in packedIdxs:
            continue
        barSlices = _loadCachedLiveBarSlices(liveAudio, cacheJson, ccfg, ffmpegPath)
        cachedAligned += 1 if barSlices else 0
        tag = "live_human_dtw" if barSlices else "calibrated_real_score"
        for node in packGraphToBarFootprints(subG, preset, None, ccfg.sampleRate, calibrationStore, dynKey, ccfg, pid, lbl, False, barSlices):
            extraPairs.append((node, _makeExemplarHint(node, audioSource=tag)))
    for pid, lbl, graph in scoreOnlySpecs:
        for node in packGraphToBarFootprints(graph, preset, None, ccfg.sampleRate, calibrationStore, dynKey, ccfg, pid, lbl, False):
            extraPairs.append((node, _makeExemplarHint(node, audioSource="calibrated_real_score")))
    return extraPairs, cachedAligned


def compileScaledDnaUniverse(
    preset: InstrumentationPreset,
    outDbPath: str | Path,
    maxPerStyle: int = 75,
    barsPerPiece: int = 48,
    codecProfile: CodecProfile = "youtube_opus128",
    scoresDir: str | Path | None = None,
    calibrationStore: DeTailStore | None = None,
    musescorePath: Path | None = None,
    ffmpegPath: Path | None = None,
    cqtCfg: CQTConfig | None = None,
    autoFetchExternal: bool = True,
    downloadLiveAudio: bool = True,
) -> tuple[UniverseManifest, dict[str, int]]:
    """Gate 6 Large-Scale Real External-Corpus Blackbox Compiler (300-400+ real scores + live audio)."""
    ccfg = cqtCfg or CQTConfig()
    targetDir = Path(scoresDir).resolve() if scoresDir is not None else DEFAULT_SCALED_CORPUS_DIR.resolve()
    scoreFiles = _scanRealScores(targetDir)
    if len(scoreFiles) < 200 and autoFetchExternal:
        fetchScaledExternalCorpus(targetDir, max(10, int(maxPerStyle)), downloadLiveAudio=downloadLiveAudio)
        scoreFiles = _scanRealScores(targetDir)
    if not scoreFiles:
        raise RuntimeError(f"No real scaled external score files found in '{targetDir}'.")

    maxBars = max(8, int(barsPerPiece))
    liveSpecs, scoreOnlySpecs = _collectScaledSpecs(scoreFiles, targetDir, preset, maxPerStyle, maxBars)
    if not liveSpecs and not scoreOnlySpecs:
        raise RuntimeError(f"Failed parsing any valid real scores from '{targetDir}'.")

    dynKey = dynamicStorageKey("mf", codecProfile)
    preparedLive, needRender = _prepareLiveSpecs(liveSpecs, maxBars)
    compiledPairs, packedIdxs = _packLiveDtwRenders(
        needRender, preset, calibrationStore, dynKey, ccfg, musescorePath, ffmpegPath, codecProfile=codecProfile
    )
    extraPairs, cachedAligned = _packRemainingScaledSpecs(
        preparedLive, packedIdxs, scoreOnlySpecs, preset, calibrationStore, dynKey, ccfg, ffmpegPath
    )
    compiledPairs.extend(extraPairs)
    liveAligned = len(packedIdxs) + cachedAligned

    manifest = _finalizeCompiledUniverse(compiledPairs, outDbPath, preset, codecProfile)
    totalP = len(liveSpecs) + len(scoreOnlySpecs)
    return manifest, {
        "external_pieces": totalP, "live_human_dtw_pieces": liveAligned,
        "live_audio_paired_pieces": len(liveSpecs), "calibrated_score_pieces": len(scoreOnlySpecs),
        "total_pieces": totalP, "compiled_bar_nodes": manifest.totalNodes,
    }


__all__ = [
    "STYLE_CATALOG",
    "_mapInstrumentForExternal",
    "compileDnaUniverse",
    "compileScaledDnaUniverse",
    "parseExternalMidiToGraph",
    "parseExternalMusicxmlToGraph",
]
