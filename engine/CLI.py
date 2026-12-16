from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from engine.Config import (
    DEFAULT_CALIBRATION_DB,
    DEFAULT_DNA_UNIVERSE_DB,
    REFERENCE_SCORES_DIR,
    EngineConfig,
    loadPreset,
    resolveFfmpegPath,
    resolveMusescorePath,
)
from engine.dna import (
    DEFAULT_EXTERNAL_CORPUS_DIR,
    parseExternalMidiToGraph,
    parseExternalMusicxmlToGraph,
)
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Pipeline import (
    runAnalyzeSongDna,
    runBuildDnaUniverse,
    runCalibration,
    runRecoveryStage1,
    runRecoveryStage2,
    runTrainPrior,
)
from engine.refiner.LLMClient import listConfiguredByokProviders


def _buildParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="savemymusic",
        description="SaveMyMusic CPU-only orchestral audio-to-MuseScore 4 recovery CLI (Stages 1 & 2).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # calibrate
    pCal = sub.add_parser("calibrate", help="Run batched MuseScore 4 (-j) timbre & de-tail calibration.")
    pCal.add_argument("--preset", default="chamber_strings", help="Instrumentation preset name or JSON path.")
    pCal.add_argument("--db", type=Path, default=DEFAULT_CALIBRATION_DB, help="Output SQLite calibration DB.")
    pCal.add_argument("--step", type=int, default=2, help="Chromatic probe step in semitones (1=full, 2=fast).")
    pCal.add_argument(
        "--youtube-codec",
        choices=["none", "youtube_opus128", "youtube_aac128", "social_lossy_mix"],
        default="youtube_opus128",
        help="Forward lossy codec matching applied to calibration probes (default: youtube_opus128; use social_lossy_mix for 4-platform ensemble).",
    )
    pCal.add_argument("--musescore", type=Path, default=None, help="Explicit path to MuseScore4.exe.")
    pCal.add_argument("--ffmpeg", type=Path, default=None, help="Explicit path to ffmpeg.exe.")

    # train-prior
    pPrior = sub.add_parser(
        "train-prior",
        help="Fit empirical Bayesian co-occurrence & voice-leading prior from MIDI/MusicXML scores.",
    )
    pPrior.add_argument("--preset", default="chamber_strings", help="Instrumentation preset name or JSON path.")
    pPrior.add_argument(
        "--scores-dir",
        type=Path,
        default=REFERENCE_SCORES_DIR,
        help="Directory of open .mid/.musicxml reference scores.",
    )
    pPrior.add_argument("--db", type=Path, default=DEFAULT_CALIBRATION_DB, help="SQLite prior & calibration DB.")

    # build-dna-universe (Stage 3++ Part B — 100% REAL External Corpus)
    pDna = sub.add_parser(
        "build-dna-universe",
        help="One-shot pre-compile of the invariant real external Music DNA blackbox store (ASAP + OpenScore + live Wikimedia audio).",
    )
    pDna.add_argument("--preset", default="chamber_strings", help="Instrumentation preset name or JSON path.")
    pDna.add_argument(
        "--out-db",
        type=Path,
        default=DEFAULT_DNA_UNIVERSE_DB,
        help="Output binary hot local DNA blackbox store (.smmdna SQLite).",
    )
    pDna.add_argument(
        "--pieces-per-style",
        type=int,
        default=4,
        help="Real external scores compiled per style (bach, mozart, chopin, liszt, mahler, extended_modern).",
    )
    pDna.add_argument("--bars-per-piece", type=int, default=16, help="Max bars compiled per real external score.")
    pDna.add_argument(
        "--youtube-codec",
        choices=["none", "youtube_opus128", "youtube_aac128", "social_lossy_mix"],
        default="youtube_opus128",
        help="Forward lossy codec applied to compiled Laplace Complex Shards (default: youtube_opus128).",
    )
    pDna.add_argument(
        "--scores-dir",
        type=Path,
        default=DEFAULT_EXTERNAL_CORPUS_DIR,
        help="Directory of real open-source .musicxml/.mxl/.mid scores grouped by style subfolder (auto-fetched if empty).",
    )
    pDna.add_argument("--no-live-audio", action="store_true", help="Skip downloading Wikimedia live concert recordings.")
    pDna.add_argument("--cal-db", type=Path, default=DEFAULT_CALIBRATION_DB, help="Optional calibration DB for Basis 3.")
    pDna.add_argument("--musescore", type=Path, default=None, help="Explicit path to MuseScore4.exe.")
    pDna.add_argument("--ffmpeg", type=Path, default=None, help="Explicit path to ffmpeg.exe.")

    # analyze-dna (Stage 3++ Part A+B+C glue)
    pAdna = sub.add_parser(
        "analyze-dna",
        help="Solve Dynamic Song DNA for a MusicXML/MIDI score (+ optional live audio) against the compiled vEB blackbox.",
    )
    pAdna.add_argument("score_path", type=Path, help="Input .musicxml or .mid score to profile.")
    pAdna.add_argument("--audio", type=Path, default=None, help="Optional aligned audio (.wav/.webm/.mp3) for Laplace shards.")
    pAdna.add_argument("--preset", default="chamber_strings", help="Instrumentation preset name or JSON path.")
    pAdna.add_argument("--universe-db", type=Path, default=DEFAULT_DNA_UNIVERSE_DB, help="Compiled .smmdna blackbox store.")
    pAdna.add_argument("--cal-db", type=Path, default=DEFAULT_CALIBRATION_DB, help="Optional calibration SQLite DB.")
    pAdna.add_argument("--ffmpeg", type=Path, default=None, help="Explicit path to ffmpeg.exe.")

    # recover
    pRec = sub.add_parser("recover", help="Recover a MusicXML 4.0 and MuseScore 4 .mscz score from audio.")
    pRec.add_argument("input_audio", type=Path, help="Input .mp4, .wav, .mp3, or .flac audio file.")
    pRec.add_argument("-o", "--out-dir", type=Path, default=Path("out"), help="Output directory.")
    pRec.add_argument("--preset", default="chamber_strings", help="Instrumentation preset name or JSON path.")
    pRec.add_argument("--db", type=Path, default=DEFAULT_CALIBRATION_DB, help="SQLite calibration DB path.")
    pRec.add_argument("--seed-midi", type=Path, default=None, help="Optional external AMT MIDI seed.")
    pRec.add_argument("--step", type=int, default=2, help="Calibration pitch step if auto-calibrating.")
    pRec.add_argument("--stage1-only", action="store_true", help="Run Stage 1 core pipeline only (skip Rope-Tree loop).")
    pRec.add_argument(
        "--youtube-codec",
        choices=["none", "youtube_opus128", "youtube_aac128", "social_lossy_mix"],
        default="youtube_opus128",
        help="Forward lossy codec matching + CQT weighting (default: youtube_opus128; use social_lossy_mix for 4-platform generalization).",
    )
    pRec.add_argument("--max-loop-iters", type=int, default=3, help="Max Stage 2 adaptive residual iterations.")
    pRec.add_argument("--bars-per-slice", type=int, default=2, help="Bars per Rope-Tree slice (2-4 recommended).")
    pRec.add_argument("--byok", action="store_true", help="Enable optional Stage 3C BYOK symbolic refiner (zero audio uploaded).")
    pRec.add_argument(
        "--byok-provider",
        choices=["auto", "deepseek", "openai", "gemini", "anthropic", "generic"],
        default="auto",
        help="BYOK provider when --byok is enabled (default: auto; use 'generic' with BYOK_API_KEY + BYOK_BASE_URL).",
    )
    pRec.add_argument("--byok-model", default=None, help="Optional override model name (e.g. deepseek-chat, gpt-4o-mini).")
    pRec.add_argument("--byok-base-url", default=None, help="Optional OpenAI-compatible base URL for generic BYOK provider.")
    pRec.add_argument(
        "--dna-db",
        type=Path,
        default=DEFAULT_DNA_UNIVERSE_DB,
        help="Compiled .smmdna vEB blackbox store for Stage 3++ Bidirectional Song DNA Bridge.",
    )
    pRec.add_argument("--no-dna", action="store_true", help="Disable Stage 3++ Dynamic Song DNA reinforcement bridge.")
    pRec.add_argument("--no-urtext", action="store_true", help="Disable Track-B Urtext dual output (<PascalStem>Urtext.{musicxml,mscz} + UrtextDiff.json).")
    pRec.add_argument("--no-red-notes", action="store_true", help="Disable Track-B WP-E2 advisory red-note (#CC0000) imputation.")
    pRec.add_argument(
        "--red-note-playback",
        choices=["off", "on"],
        default="off",
        help="Playback policy for Track-B advisory red notes in .mscz (default: off -> muted via <play>0</play>).",
    )
    pRec.add_argument("--no-mscz", action="store_true", help="Write MusicXML 4.0 only (skip .mscz conversion).")
    pRec.add_argument("--title", default=None, help="Score title metadata.")
    pRec.add_argument("--musescore", type=Path, default=None, help="Explicit path to MuseScore4.exe.")
    pRec.add_argument("--ffmpeg", type=Path, default=None, help="Explicit path to ffmpeg.exe.")

    # verify
    pVer = sub.add_parser("verify", help="Verify local MuseScore 4 CLI and FFmpeg toolchain availability.")
    pVer.add_argument("--musescore", type=Path, default=None)
    pVer.add_argument("--ffmpeg", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _buildParser()
    args = parser.parse_args(argv)

    if args.command == "verify":
        ms = resolveMusescorePath(args.musescore)
        ff = resolveFfmpegPath(args.ffmpeg)
        print(
            json.dumps(
                {
                    "musescore4": str(ms),
                    "ffmpeg": str(ff),
                    "byok_providers_configured": listConfiguredByokProviders(),
                    "status": "ok",
                },
                indent=2,
            )
        )
        return 0

    if args.command == "calibrate":
        cfg = EngineConfig(preset=args.preset, musescorePath=args.musescore, ffmpegPath=args.ffmpeg)
        cfg.calibration.calibrationDbPath = args.db
        cfg.calibration.pitchStepSemitones = args.step
        cfg.calibration.youtubeCodec = args.youtube_codec
        count = runCalibration(cfg)
        print(
            json.dumps(
                {
                    "preset": args.preset,
                    "youtube_codec": args.youtube_codec,
                    "templates_saved": count,
                    "db": str(args.db),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "train-prior":
        cfg = EngineConfig(preset=args.preset)
        cfg.calibration.calibrationDbPath = args.db
        parsed, dbPath = runTrainPrior(cfg, scoresDir=args.scores_dir)
        print(
            json.dumps(
                {
                    "preset": args.preset,
                    "scores_parsed": parsed,
                    "scores_dir": str(args.scores_dir),
                    "db": str(dbPath),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "build-dna-universe":
        cfg = EngineConfig(preset=args.preset, musescorePath=args.musescore, ffmpegPath=args.ffmpeg)
        cfg.calibration.calibrationDbPath = args.cal_db
        cfg.dna.universeDbPath = args.out_db
        cfg.dna.piecesPerStyle = max(1, int(args.pieces_per_style))
        cfg.dna.barsPerPiece = max(4, int(args.bars_per_piece))
        cfg.dna.codecProfile = args.youtube_codec
        cfg.dna.downloadLiveAudio = not args.no_live_audio
        manifest, stats = runBuildDnaUniverse(cfg, scoresDir=args.scores_dir)
        print(
            json.dumps(
                {
                    "out_db": str(args.out_db),
                    "stats": stats,
                    "manifest": manifest.model_dump(),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "analyze-dna":
        cfg = EngineConfig(preset=args.preset, ffmpegPath=args.ffmpeg)
        cfg.calibration.calibrationDbPath = args.cal_db
        cfg.dna.universeDbPath = args.universe_db
        presetObj = loadPreset(cfg.preset)
        suf = args.score_path.suffix.lower()
        if suf in (".musicxml", ".xml"):
            graph = parseExternalMusicxmlToGraph(args.score_path, presetObj, maxBars=128)
        elif suf in (".mid", ".midi"):
            graph = parseExternalMidiToGraph(args.score_path, presetObj, maxBars=128)
        else:
            raise ValueError(f"Unsupported score extension for analyze-dna: {args.score_path.suffix}")
        if graph is None:
            raise RuntimeError(f"Failed to parse score '{args.score_path}'")
        pcm = None
        sr = cfg.cqt.sampleRate
        if args.audio is not None:
            pcm, sr = decodeAudio(args.audio, sampleRate=sr, ffmpegPath=cfg.ffmpegPath)
        profile = runAnalyzeSongDna(
            graph=graph,
            cfg=cfg,
            audio=pcm,
            sampleRate=sr,
            pieceId=args.score_path.stem,
        )
        print(profile.model_dump_json(indent=2))
        return 0

    if args.command == "recover":
        cfg = EngineConfig(preset=args.preset, musescorePath=args.musescore, ffmpegPath=args.ffmpeg)
        cfg.calibration.calibrationDbPath = args.db
        cfg.calibration.pitchStepSemitones = args.step
        cfg.calibration.youtubeCodec = args.youtube_codec
        cfg.ropetree.maxLoopIterations = args.max_loop_iters
        cfg.ropetree.barsPerSlice = args.bars_per_slice
        cfg.refiner.enabled = bool(args.byok)
        cfg.refiner.provider = args.byok_provider
        cfg.refiner.model = args.byok_model
        cfg.refiner.baseUrl = args.byok_base_url
        cfg.dna.universeDbPath = args.dna_db
        cfg.dna.enableDnaBridge = not args.no_dna
        cfg.export.enableDualUrtextOutput = not args.no_urtext
        cfg.export.enableRedNoteImputation = not args.no_red_notes
        cfg.export.redNotePlayback = args.red_note_playback
        runner = runRecoveryStage1 if args.stage1_only else runRecoveryStage2
        res = runner(
            inputAudio=args.input_audio,
            outDir=args.out_dir,
            cfg=cfg,
            seedMidi=args.seed_midi,
            exportMscz=not args.no_mscz,
            title=args.title,
        )
        print(res.model_dump_json(indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
