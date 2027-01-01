"""Command-line interface for SaveMyMusic recovery, prior training, and toolchain verification."""
from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, get_args

from engine.Config import (
    DEFAULT_CALIBRATION_DB,
    REFERENCE_SCORES_DIR,
    CalibrationConfig,
    CodecProfileName,
    EngineConfig,
    resolveFfmpegPath,
    resolveMusescorePath,
)

runRecoveryStage2: Callable[..., Any] | None = None
runTrainPrior: Callable[..., Any] | None = None

_CODEC_CHOICES = list(get_args(CodecProfileName))


def _lazyAttr(attrName: str, moduleName: str) -> Any:
    existing = globals().get(attrName)
    if existing is not None:
        return existing
    return getattr(importlib.import_module(moduleName), attrName)


def buildParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="savemymusic",
        description="SaveMyMusic audio-to-MuseScore 4 recovery CLI.",
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    pPrior = sub.add_parser("train-prior", help="Fit empirical orchestration prior from MIDI/MusicXML.", allow_abbrev=False)
    pPrior.add_argument("--preset", default="chamber_strings")
    pPrior.add_argument("--scores-dir", type=Path, default=REFERENCE_SCORES_DIR)
    pPrior.add_argument("--db", type=Path, default=DEFAULT_CALIBRATION_DB)

    pRec = sub.add_parser("recover", help="Recover a MusicXML 4.0 and MuseScore 4 .mscz score from audio.", allow_abbrev=False)
    pRec.add_argument("input_audio", type=Path, help="Input .mp4, .wav, .mp3, or .flac audio file.")
    pRec.add_argument("-o", "--out-dir", type=Path, default=Path("out"), help="Output directory.")
    pRec.add_argument("--preset", default="chamber_strings", help="Instrumentation preset name or JSON path.")
    pRec.add_argument("--db", type=Path, default=DEFAULT_CALIBRATION_DB, help="SQLite orchestration prior DB path.")
    pRec.add_argument("--youtube-codec", choices=_CODEC_CHOICES, default="youtube_opus128")
    pRec.add_argument("--no-mscz", action="store_true", help="Write MusicXML 4.0 only (skip .mscz conversion).")
    pRec.add_argument("--title", default=None, help="Score title metadata.")
    pRec.add_argument("--transkun-adapter", type=Path, default=None, help="Optional Transkun V2 adapter checkpoint.")
    pRec.add_argument("--yourmt3-adapter", type=Path, default=None, help="Optional YourMT3+ adapter checkpoint.")
    pRec.add_argument("--style-prior", type=Path, default=None, help="Optional Symbolic Style Prior .safetensors bundle.")
    pRec.add_argument("--no-style-prior", action="store_true", help="Disable Symbolic Style Prior conditioning.")
    pRec.add_argument("--musescore", type=Path, default=None)
    pRec.add_argument("--ffmpeg", type=Path, default=None)

    pVer = sub.add_parser("verify", help="Verify local MuseScore 4 CLI and FFmpeg toolchain availability.", allow_abbrev=False)
    pVer.add_argument("--musescore", type=Path, default=None)
    pVer.add_argument("--ffmpeg", type=Path, default=None)
    return parser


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


def _cmdVerify(args: argparse.Namespace) -> int:
    ms, msErr = _resolveValidBinary(resolveMusescorePath, args.musescore, "musescore4")
    ff, ffErr = _resolveValidBinary(resolveFfmpegPath, args.ffmpeg, "ffmpeg")
    errors = [err for err in (msErr, ffErr) if err is not None]
    if errors:
        _emitJson(
            {
                "musescore4": str(ms) if ms else None,
                "ffmpeg": str(ff) if ff else None,
                "status": "error",
                "errors": errors,
            }
        )
        return 1
    _emitJson({"musescore4": str(ms), "ffmpeg": str(ff), "status": "ok"})
    return 0


def _cmdTrainPrior(args: argparse.Namespace) -> int:
    cfg = EngineConfig(preset=args.preset, calibration=CalibrationConfig(calibrationDbPath=args.db))
    with contextlib.redirect_stdout(sys.stderr):
        parsed, dbPath = _lazyAttr("runTrainPrior", "engine.Pipeline")(cfg, scoresDir=args.scores_dir)
    _emitJson({"preset": args.preset, "scores_parsed": parsed, "scores_dir": str(args.scores_dir), "db": str(dbPath)})
    return 0


def _cmdRecover(args: argparse.Namespace) -> int:
    cfg = EngineConfig(
        preset=args.preset,
        calibration=CalibrationConfig(calibrationDbPath=args.db, youtubeCodec=args.youtube_codec),
        musescorePath=args.musescore,
        ffmpegPath=args.ffmpeg,
        transkunAdapterPath=args.transkun_adapter,
        yourmt3AdapterPath=args.yourmt3_adapter,
        stylePriorPath=args.style_prior,
        useStylePrior=not args.no_style_prior,
    )
    with contextlib.redirect_stdout(sys.stderr):
        res = _lazyAttr("runRecoveryStage2", "engine.Pipeline")(
            inputAudio=args.input_audio,
            outDir=args.out_dir,
            cfg=cfg,
            exportMscz=not args.no_mscz,
            title=args.title,
        )
    _emitJson(res.model_dump_json(indent=2))
    return 0


_COMMAND_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "verify": _cmdVerify,
    "train-prior": _cmdTrainPrior,
    "recover": _cmdRecover,
}


def main(argv: list[str] | None = None) -> int:
    parser = buildParser()
    args = parser.parse_args(argv)
    handler = _COMMAND_HANDLERS.get(args.command)
    if handler is None:
        parser.error(f"Unknown command: {args.command}")
        return 2
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
