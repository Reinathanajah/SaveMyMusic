from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, get_args

from engine.Config import (
    DATA_DIR,
    DEFAULT_CALIBRATION_DB,
    DEFAULT_DNA_UNIVERSE_DB,
    REFERENCE_SCORES_DIR,
    CalibrationConfig,
    CodecProfileName,
    DNAUniverseConfig,
    EngineConfig,
    ExportConfig,
    RopeTreeConfig,
    loadPreset,
    resolveFfmpegPath,
    resolveMusescorePath,
)

DEFAULT_EXTERNAL_CORPUS_DIR = DATA_DIR / "external_corpus"

# Lazy-loaded handler dependencies (kept as module attributes for monkeypatch compatibility)
parseExternalMidiToGraph: Callable[..., Any] | None = None
parseExternalMusicxmlToGraph: Callable[..., Any] | None = None
decodeAudio: Callable[..., Any] | None = None
runAnalyzeSongDna: Callable[..., Any] | None = None
runBuildDnaUniverse: Callable[..., Any] | None = None
runCalibration: Callable[..., Any] | None = None
runRecoveryStage1: Callable[..., Any] | None = None
runRecoveryStage2: Callable[..., Any] | None = None
runTrainPrior: Callable[..., Any] | None = None

_CODEC_CHOICES = list(get_args(CodecProfileName))
_UNLIMITED_MAX_BARS = 1_000_000
_STAGE2_FLAGS = (
    "--max-loop-iters",
    "--bars-per-slice",
    "--dna-db",
    "--no-dna",
    "--urtext",
    "--no-urtext",
    "--red-notes",
    "--no-red-notes",
    "--red-note-playback",
)


def _lazyAttr(attrName: str, moduleName: str) -> Any:
    existing = globals().get(attrName)
    if existing is not None:
        return existing
    return getattr(importlib.import_module(moduleName), attrName)


def _nonNegativeInt(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0 (0 = unlimited), got {val}")
    return val


def buildParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="savemymusic",
        description="SaveMyMusic CPU-only orchestral audio-to-MuseScore 4 recovery CLI (Stages 1 & 2).",
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # calibrate
    pCal = sub.add_parser(
        "calibrate",
        help="Run batched MuseScore 4 (-j) timbre & de-tail calibration.",
        allow_abbrev=False,
    )
    pCal.add_argument("--preset", default="chamber_strings", help="Instrumentation preset name or JSON path.")
    pCal.add_argument("--db", type=Path, default=DEFAULT_CALIBRATION_DB, help="Output SQLite calibration DB.")
    pCal.add_argument("--step", type=int, default=2, help="Chromatic probe step in semitones (1=full, 2=fast).")
    pCal.add_argument(
        "--youtube-codec",
        choices=_CODEC_CHOICES,
        default="youtube_opus128",
        help="Forward lossy codec matching applied to calibration probes (default: youtube_opus128; use social_lossy_mix for 4-platform ensemble).",
    )
    pCal.add_argument("--musescore", type=Path, default=None, help="Explicit path to MuseScore4.exe.")
    pCal.add_argument("--ffmpeg", type=Path, default=None, help="Explicit path to ffmpeg.exe.")

    # train-prior
    pPrior = sub.add_parser(
        "train-prior",
        help="Fit empirical Bayesian co-occurrence & voice-leading prior from MIDI/MusicXML scores.",
        allow_abbrev=False,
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
        allow_abbrev=False,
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
        choices=_CODEC_CHOICES,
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
        help="Solve Dynamic Song DNA for a MusicXML/MXL/MIDI score (+ optional live audio) against the compiled vEB blackbox.",
        allow_abbrev=False,
    )
    pAdna.add_argument("score_path", type=Path, help="Input .musicxml, .xml, .mxl, or .mid score to profile.")
    pAdna.add_argument("--audio", type=Path, default=None, help="Optional aligned audio (.wav/.webm/.mp3) for Laplace shards.")
    pAdna.add_argument("--preset", default="chamber_strings", help="Instrumentation preset name or JSON path.")
    pAdna.add_argument("--universe-db", type=Path, default=DEFAULT_DNA_UNIVERSE_DB, help="Compiled .smmdna blackbox store.")
    pAdna.add_argument("--cal-db", type=Path, default=DEFAULT_CALIBRATION_DB, help="Optional calibration SQLite DB.")
    pAdna.add_argument(
        "--max-bars",
        type=_nonNegativeInt,
        default=0,
        help="Max bars to parse from the score (0 = unlimited, default: 0).",
    )
    pAdna.add_argument(
        "--youtube-codec",
        choices=_CODEC_CHOICES,
        default="youtube_opus128",
        help="Forward lossy codec profile matching the calibration DB and Laplace shards (default: youtube_opus128).",
    )
    pAdna.add_argument("--ffmpeg", type=Path, default=None, help="Explicit path to ffmpeg.exe.")

    # recover
    pRec = sub.add_parser(
        "recover",
        help="Recover a MusicXML 4.0 and MuseScore 4 .mscz score from audio.",
        allow_abbrev=False,
    )
    pRec.add_argument("input_audio", type=Path, help="Input .mp4, .wav, .mp3, or .flac audio file.")
    pRec.add_argument("-o", "--out-dir", type=Path, default=Path("out"), help="Output directory.")
    pRec.add_argument("--preset", default="chamber_strings", help="Instrumentation preset name or JSON path.")
    pRec.add_argument("--db", type=Path, default=DEFAULT_CALIBRATION_DB, help="SQLite calibration DB path.")
    pRec.add_argument("--seed-midi", type=Path, default=None, help="Optional external AMT MIDI seed.")
    pRec.add_argument("--step", type=int, default=2, help="Calibration pitch step if auto-calibrating.")
    pRec.add_argument("--stage1-only", action="store_true", help="Run Stage 1 core pipeline only (skip Rope-Tree loop).")
    pRec.add_argument(
        "--youtube-codec",
        choices=_CODEC_CHOICES,
        default="youtube_opus128",
        help="Forward lossy codec matching + CQT weighting (default: youtube_opus128; use social_lossy_mix for 4-platform generalization).",
    )
    pRec.add_argument("--max-loop-iters", type=int, default=3, help="Max Stage 2 adaptive residual iterations.")
    pRec.add_argument("--bars-per-slice", type=int, default=2, help="Bars per Rope-Tree slice (2-4 recommended).")
    pRec.add_argument(
        "--dna-db",
        type=Path,
        default=DEFAULT_DNA_UNIVERSE_DB,
        help="Compiled .smmdna vEB blackbox store for Stage 3++ Bidirectional Song DNA Bridge.",
    )
    pRec.add_argument("--no-dna", action="store_true", help="Disable Stage 3++ Dynamic Song DNA reinforcement bridge.")
    pRec.add_argument(
        "--dna-styles",
        default=None,
        help="Optional comma-separated DNA style shelf filter (labels: bach,chopin,extended_modern,liszt,mahler,mozart; era aliases: baroque,classical,romantic).",
    )
    pRec.add_argument("--urtext", action="store_true", help="Opt-in Track-B editorial Urtext output alongside Recovered score.")
    pRec.add_argument("--no-urtext", action="store_true", help="Keep default Recovered-only output (overrides --urtext).")
    pRec.add_argument("--red-notes", action="store_true", help="Opt-in advisory red-note imputation on Track-B Urtext (requires --urtext).")
    pRec.add_argument("--no-red-notes", action="store_true", help="Disable Track-B advisory red-note imputation (overrides --red-notes).")
    pRec.add_argument(
        "--red-note-playback",
        choices=["off", "on"],
        default="off",
        help="Playback policy for Track-B advisory red notes when --urtext --red-notes is enabled (default: off).",
    )
    pRec.add_argument("--no-mscz", action="store_true", help="Write MusicXML 4.0 only (skip .mscz conversion).")
    pRec.add_argument("--title", default=None, help="Score title metadata.")
    pRec.add_argument("--transkun-adapter", type=Path, default=None, help="Optional Transkun V2 LoRA/MoE adapter checkpoint path.")
    pRec.add_argument("--yourmt3-adapter", type=Path, default=None, help="Optional YourMT3+ LoRA/MoE adapter path.")
    pRec.add_argument("--musescore", type=Path, default=None, help="Explicit path to MuseScore4.exe.")
    pRec.add_argument("--ffmpeg", type=Path, default=None, help="Explicit path to ffmpeg.exe.")

    # verify
    pVer = sub.add_parser(
        "verify",
        help="Verify local MuseScore 4 CLI and FFmpeg toolchain availability.",
        allow_abbrev=False,
    )
    pVer.add_argument("--musescore", type=Path, default=None)
    pVer.add_argument("--ffmpeg", type=Path, default=None)

    return parser


_buildParser = buildParser


def _emitJson(payload: dict[str, object] | str) -> None:
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2)
    sys.stdout.write(text + "\n")


def _resolveValidBinary(
    resolver: Callable[[Path | None], Path | None],
    explicit: Path | None,
    label: str,
) -> tuple[Path | None, str | None]:
    try:
        resolved = resolver(explicit)
        if resolved is None:
            return None, f"{label}: resolver returned None"
        candidate = Path(resolved)
        if not candidate.is_file():
            return None, f"{label}: resolved path is not an existing file ({candidate})"
    except (FileNotFoundError, OSError) as exc:
        return None, f"{label}: {exc}"
    return candidate, None


def _cmdVerify(args: argparse.Namespace, _rawTokens: list[str]) -> int:
    ms, msErr = _resolveValidBinary(resolveMusescorePath, args.musescore, "musescore4")
    ff, ffErr = _resolveValidBinary(resolveFfmpegPath, args.ffmpeg, "ffmpeg")
    errors = [err for err in (msErr, ffErr) if err is not None]
    if errors:
        _emitJson(
            {
                "musescore4": str(ms) if ms is not None else None,
                "ffmpeg": str(ff) if ff is not None else None,
                "status": "error",
                "errors": errors,
            }
        )
        return 1
    _emitJson({"musescore4": str(ms), "ffmpeg": str(ff), "status": "ok"})
    return 0


def _cmdCalibrate(args: argparse.Namespace, _rawTokens: list[str]) -> int:
    cfg = EngineConfig(
        preset=args.preset,
        calibration=CalibrationConfig(
            calibrationDbPath=args.db,
            pitchStepSemitones=args.step,
            youtubeCodec=args.youtube_codec,
        ),
        dna=DNAUniverseConfig(codecProfile=args.youtube_codec),
        musescorePath=args.musescore,
        ffmpegPath=args.ffmpeg,
    )
    with contextlib.redirect_stdout(sys.stderr):
        count = _lazyAttr("runCalibration", "engine.Pipeline")(cfg)
    _emitJson(
        {
            "preset": args.preset,
            "youtube_codec": args.youtube_codec,
            "templates_saved": count,
            "db": str(args.db),
        }
    )
    return 0


def _cmdTrainPrior(args: argparse.Namespace, _rawTokens: list[str]) -> int:
    cfg = EngineConfig(
        preset=args.preset,
        calibration=CalibrationConfig(calibrationDbPath=args.db),
    )
    with contextlib.redirect_stdout(sys.stderr):
        parsed, dbPath = _lazyAttr("runTrainPrior", "engine.Pipeline")(cfg, scoresDir=args.scores_dir)
    _emitJson(
        {
            "preset": args.preset,
            "scores_parsed": parsed,
            "scores_dir": str(args.scores_dir),
            "db": str(dbPath),
        }
    )
    return 0


def _cmdBuildDnaUniverse(args: argparse.Namespace, _rawTokens: list[str]) -> int:
    cfg = EngineConfig(
        preset=args.preset,
        calibration=CalibrationConfig(
            calibrationDbPath=args.cal_db,
            youtubeCodec=args.youtube_codec,
        ),
        dna=DNAUniverseConfig(
            universeDbPath=args.out_db,
            piecesPerStyle=args.pieces_per_style,
            barsPerPiece=args.bars_per_piece,
            codecProfile=args.youtube_codec,
            downloadLiveAudio=not args.no_live_audio,
        ),
        musescorePath=args.musescore,
        ffmpegPath=args.ffmpeg,
    )
    with contextlib.redirect_stdout(sys.stderr):
        manifest, stats = _lazyAttr("runBuildDnaUniverse", "engine.Pipeline")(cfg, scoresDir=args.scores_dir)
    _emitJson(
        {
            "out_db": str(args.out_db),
            "stats": stats,
            "manifest": manifest.model_dump(),
        }
    )
    return 0


def _cmdAnalyzeDna(args: argparse.Namespace, _rawTokens: list[str]) -> int:
    if args.max_bars < 0:
        raise ValueError(f"--max-bars must be >= 0 (0 = unlimited), got {args.max_bars}")
    if not args.score_path.is_file():
        raise FileNotFoundError(f"Score file not found: {args.score_path}")
    if args.audio is not None and not args.audio.is_file():
        raise FileNotFoundError(f"Audio file not found: {args.audio}")
    cfg = EngineConfig(
        preset=args.preset,
        calibration=CalibrationConfig(
            calibrationDbPath=args.cal_db,
            youtubeCodec=args.youtube_codec,
        ),
        dna=DNAUniverseConfig(
            universeDbPath=args.universe_db,
            codecProfile=args.youtube_codec,
        ),
        ffmpegPath=args.ffmpeg,
    )
    effectiveMaxBars = _UNLIMITED_MAX_BARS if args.max_bars == 0 else args.max_bars
    suf = args.score_path.suffix.lower()
    with contextlib.redirect_stdout(sys.stderr):
        presetObj = loadPreset(cfg.preset)
        if suf in (".musicxml", ".xml", ".mxl"):
            graph = _lazyAttr("parseExternalMusicxmlToGraph", "engine.dna")(
                args.score_path, presetObj, maxBars=effectiveMaxBars
            )
        elif suf in (".mid", ".midi"):
            graph = _lazyAttr("parseExternalMidiToGraph", "engine.dna")(
                args.score_path, presetObj, maxBars=effectiveMaxBars
            )
        else:
            raise ValueError(f"Unsupported score extension for analyze-dna: {args.score_path.suffix}")
        if graph is None:
            raise RuntimeError(f"Failed to parse score '{args.score_path}'")
        pcm = None
        sr = cfg.cqt.sampleRate
        if args.audio is not None:
            pcm, sr = _lazyAttr("decodeAudio", "engine.ingress.FFmpegLoader")(
                args.audio, sampleRate=sr, ffmpegPath=cfg.ffmpegPath
            )
            if args.max_bars > 0 and graph.durationSec > 0.0:
                maxSamples = int(round(graph.durationSec * sr))
                if len(pcm) > maxSamples:
                    pcm = pcm[:maxSamples]
        profile = _lazyAttr("runAnalyzeSongDna", "engine.Pipeline")(
            graph=graph,
            cfg=cfg,
            audio=pcm,
            sampleRate=sr,
            pieceId=args.score_path.stem,
        )
    _emitJson(profile.model_dump_json(indent=2))
    return 0


def _warnStage1IgnoredFlags(args: argparse.Namespace, rawTokens: list[str]) -> None:
    if not args.stage1_only:
        return
    ignored = [
        flag
        for flag in _STAGE2_FLAGS
        if any(tok == flag or tok.startswith(f"{flag}=") for tok in rawTokens)
    ]
    if ignored:
        sys.stderr.write(
            f"WARNING: --stage1-only ignores Stage 2/3 option(s): {', '.join(ignored)}\n"
        )


def _cmdRecover(args: argparse.Namespace, rawTokens: list[str]) -> int:
    _warnStage1IgnoredFlags(args, rawTokens)
    enableUrtext = bool(args.urtext) and not bool(args.no_urtext)
    enableRedNotes = enableUrtext and bool(args.red_notes) and not bool(args.no_red_notes)
    parsedStyles = [s.strip() for s in str(args.dna_styles).split(",") if s.strip()] if args.dna_styles else None
    cfg = EngineConfig(
        preset=args.preset,
        calibration=CalibrationConfig(
            calibrationDbPath=args.db,
            pitchStepSemitones=args.step,
            youtubeCodec=args.youtube_codec,
        ),
        ropetree=RopeTreeConfig(
            maxLoopIterations=args.max_loop_iters,
            barsPerSlice=args.bars_per_slice,
        ),
        dna=DNAUniverseConfig(
            universeDbPath=args.dna_db,
            codecProfile=args.youtube_codec,
            enableDnaBridge=not args.no_dna,
            allowedStyles=parsedStyles,
        ),
        export=ExportConfig(
            enableDualUrtextOutput=enableUrtext,
            enableRedNoteImputation=enableRedNotes,
            redNotePlayback=args.red_note_playback if enableRedNotes else "off",
        ),
        musescorePath=args.musescore,
        ffmpegPath=args.ffmpeg,
        transkunAdapterPath=args.transkun_adapter,
        yourmt3AdapterPath=args.yourmt3_adapter,
    )
    runner = (
        _lazyAttr("runRecoveryStage1", "engine.Pipeline")
        if args.stage1_only
        else _lazyAttr("runRecoveryStage2", "engine.Pipeline")
    )
    with contextlib.redirect_stdout(sys.stderr):
        res = runner(
            inputAudio=args.input_audio,
            outDir=args.out_dir,
            cfg=cfg,
            seedMidi=args.seed_midi,
            exportMscz=not args.no_mscz,
            title=args.title,
        )
    _emitJson(res.model_dump_json(indent=2))
    return 0


_COMMAND_HANDLERS: dict[str, Callable[[argparse.Namespace, list[str]], int]] = {
    "verify": _cmdVerify,
    "calibrate": _cmdCalibrate,
    "train-prior": _cmdTrainPrior,
    "build-dna-universe": _cmdBuildDnaUniverse,
    "analyze-dna": _cmdAnalyzeDna,
    "recover": _cmdRecover,
}


def main(argv: list[str] | None = None) -> int:
    rawTokens = list(argv) if argv is not None else sys.argv[1:]
    parser = buildParser()
    args = parser.parse_args(argv)
    handler = _COMMAND_HANDLERS.get(args.command)
    if handler is None:
        parser.error(f"Unknown command: {args.command}")
        return 2
    return handler(args, rawTokens)


if __name__ == "__main__":
    sys.exit(main())
