"""Holdout-firewalled live YouTube MP4 + 16 kHz mono FLAC extractor for Solo Strings training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.Config import DATA_DIR, resolveFfmpegPath
from engine.dna.CorpusCatalog import isHeldOutPath, verifyDatasetHoldoutFirewall

DEFAULT_OUT_ROOT: Path = DATA_DIR / "training_audio" / "youtube_strings"
DEFAULT_QUERIES: dict[str, tuple[str, ...]] = {
    "contrabass": (
        "solo double bass Bach suite live performance",
        "Bottesini double bass solo concert live",
        "solo contrabass recital live",
    ),
    "viola": (
        "solo viola Bach suite live concert",
        "Hindemith solo viola sonata live performance",
        "solo viola recital live",
    ),
    "violin": (
        "solo violin Bach partita live concert",
        "Paganini caprice solo violin live performance",
        "Ysaye solo violin sonata live",
    ),
    "cello": (
        "solo cello Bach suite live concert",
        "Cassado solo cello suite live performance",
    ),
}
_BOT_GATE_MARKERS: tuple[str, ...] = (
    "sign in to confirm",
    "not a bot",
    "captcha",
    "http error 429",
    "too many requests",
    "confirm your age",
)


def resolveYtDlpPath(explicit: str | Path | None = None) -> Path:
    if explicit is not None and str(explicit).strip():
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit yt-dlp path does not exist: {p}")
        return p.resolve()
    venvCand = ROOT / ".venv" / "Scripts" / "yt-dlp.exe"
    if venvCand.is_file():
        return venvCand.resolve()
    venvPosix = ROOT / ".venv" / "bin" / "yt-dlp"
    if venvPosix.is_file():
        return venvPosix.resolve()
    found = shutil.which("yt-dlp")
    if found and Path(found).is_file():
        return Path(found).resolve()
    raise FileNotFoundError("yt-dlp not found in .venv or PATH. Install with `pip install yt-dlp`.")


def _slugify(text: str, maxLen: int = 64) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (slug[:maxLen].rstrip("_")) or "track"


def _checkBotGate(stderrText: str) -> None:
    low = stderrText.lower()
    for marker in _BOT_GATE_MARKERS:
        if marker in low:
            raise RuntimeError(f"YouTube gated request ({marker!r}); stopping cleanly without bypass.")


def _runChecked(cmd: list[str], timeoutSec: int = 300) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeoutSec, check=False)
    if proc.returncode != 0:
        _checkBotGate(proc.stderr or "")
        errTail = (proc.stderr or proc.stdout or "").strip()[-600:]
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd[:4])} :: {errTail}")
    return proc


def discoverYoutubeEntries(
    ytDlp: Path,
    *,
    queries: list[str],
    urls: list[str],
    perQueryLimit: int = 8,
    minDurationSec: int = 30,
    maxDurationSec: int = 900,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Query YouTube metadata via yt-dlp and enforce the CorpusCatalog holdout firewall."""
    entries: list[dict[str, Any]] = []
    blocked: list[dict[str, str]] = []
    seenIds: set[str] = set()

    targets = list(urls) + [f"ytsearch{max(1, int(perQueryLimit))}:{q}" for q in queries]
    for target in targets:
        cmd = [str(ytDlp), "--dump-json", "--flat-playlist", "--no-warnings", target]
        proc = _runChecked(cmd, timeoutSec=90)
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            vid = str(item.get("id") or "").strip()
            if not vid or vid in seenIds:
                continue
            seenIds.add(vid)
            title = str(item.get("title") or "").strip()
            channel = str(item.get("channel") or item.get("uploader") or "").strip()
            webpageUrl = str(item.get("webpage_url") or item.get("url") or f"https://www.youtube.com/watch?v={vid}")
            if not webpageUrl.startswith("http"):
                webpageUrl = f"https://www.youtube.com/watch?v={vid}"
            dur = item.get("duration")
            if dur is not None:
                durVal = float(dur)
                if durVal < float(minDurationSec) or durVal > float(maxDurationSec):
                    continue
            firewallBlob = f"{title} {channel} {webpageUrl}"
            if isHeldOutPath(firewallBlob):
                blocked.append({"id": vid, "title": title, "url": webpageUrl})
                continue
            entries.append({
                "id": vid,
                "title": title,
                "channel": channel,
                "url": webpageUrl,
                "durationSec": float(dur) if dur is not None else None,
            })
    return entries, blocked


def buildDownloadMp4Command(ytDlp: Path, ffmpegPath: Path, url: str, outTemplate: Path) -> list[str]:
    return [
        str(ytDlp),
        "--no-playlist",
        "--no-warnings",
        "--ffmpeg-location",
        str(ffmpegPath.parent),
        "-f",
        "bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        str(outTemplate),
        url,
    ]


def buildExtractFlacCommand(ffmpegPath: Path, mp4Path: Path, flacPath: Path) -> list[str]:
    return [
        str(ffmpegPath),
        "-y",
        "-i",
        str(mp4Path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(flacPath),
    ]


def fetchYoutubeStrings(
    instrument: str,
    *,
    outRoot: Path = DEFAULT_OUT_ROOT,
    urls: list[str] | None = None,
    queries: list[str] | None = None,
    maxVideos: int = 5,
    minDurationSec: int = 30,
    maxDurationSec: int = 900,
    dryRun: bool = False,
    ytDlpPath: Path | None = None,
    ffmpegPath: Path | None = None,
) -> dict[str, Any]:
    instKey = instrument.strip().lower()
    if instKey not in DEFAULT_QUERIES and not urls and not queries:
        raise ValueError(f"Unknown instrument '{instrument}'. Choose from {sorted(DEFAULT_QUERIES)} or pass --url/--query.")
    ytDlp = resolveYtDlpPath(ytDlpPath)
    ff = resolveFfmpegPath(ffmpegPath)
    effQueries = list(queries) if queries else ([] if urls else list(DEFAULT_QUERIES[instKey]))
    effUrls = list(urls or [])

    entries, blocked = discoverYoutubeEntries(
        ytDlp,
        queries=effQueries,
        urls=effUrls,
        perQueryLimit=max(4, maxVideos * 2),
        minDurationSec=minDurationSec,
        maxDurationSec=maxDurationSec,
    )
    selected = entries[: max(1, int(maxVideos))]

    instDir = (Path(outRoot).resolve() / instKey)
    mp4Dir = instDir / "mp4"
    flacDir = instDir / "flac_16k"
    records: list[dict[str, Any]] = []

    if not dryRun:
        mp4Dir.mkdir(parents=True, exist_ok=True)
        flacDir.mkdir(parents=True, exist_ok=True)
        for item in selected:
            stem = f"{instKey}_{_slugify(item['title'])}_{item['id']}"
            mp4Path = mp4Dir / f"{stem}.mp4"
            flacPath = flacDir / f"{stem}.flac"
            if not mp4Path.is_file():
                _runChecked(buildDownloadMp4Command(ytDlp, ff, item["url"], mp4Dir / f"{stem}.%(ext)s"), timeoutSec=360)
            if not mp4Path.is_file():
                raise FileNotFoundError(f"Expected MP4 output missing after yt-dlp: {mp4Path}")
            if not flacPath.is_file():
                _runChecked(buildExtractFlacCommand(ff, mp4Path, flacPath), timeoutSec=180)
            records.append({
                "id": item["id"],
                "instrument": instKey,
                "title": item["title"],
                "channel": item["channel"],
                "url": item["url"],
                "durationSec": item["durationSec"],
                "path": str(mp4Path),
                "audio_path": str(flacPath),
                "mp4Bytes": int(mp4Path.stat().st_size),
                "flacBytes": int(flacPath.stat().st_size),
            })
        manifestPath = instDir / "manifest.json"
        manifestPayload = {
            "instrument": instKey,
            "count": len(records),
            "blockedHoldout": blocked,
            "entries": records,
        }
        manifestPath.write_text(json.dumps(manifestPayload, indent=2), encoding="utf-8")
        verifyDatasetHoldoutFirewall(manifestPath)
    else:
        records = selected

    return {
        "instrument": instKey,
        "dryRun": dryRun,
        "downloaded": len(records),
        "blockedHoldout": len(blocked),
        "outDir": str(instDir),
        "tracks": records,
    }


def importLocalStringsMedia(
    instrument: str,
    localDir: Path,
    *,
    outRoot: Path = DEFAULT_OUT_ROOT,
    ffmpegPath: Path | None = None,
) -> dict[str, Any]:
    """Convert locally downloaded MP4/audio files into holdout-verified 16 kHz mono FLAC + manifest."""
    srcRoot = Path(localDir).resolve()
    if not srcRoot.is_dir():
        raise FileNotFoundError(f"Local media directory not found: {srcRoot}")
    ff = resolveFfmpegPath(ffmpegPath)
    instKey = instrument.strip().lower()
    instDir = Path(outRoot).resolve() / instKey
    flacDir = instDir / "flac_16k"
    flacDir.mkdir(parents=True, exist_ok=True)
    exts = {".mp4", ".m4a", ".mkv", ".webm", ".wav", ".flac", ".mp3", ".ogg"}
    records: list[dict[str, Any]] = []
    blocked: list[dict[str, str]] = []
    for media in sorted(p for p in srcRoot.rglob("*") if p.is_file() and p.suffix.lower() in exts):
        if isHeldOutPath(str(media)):
            blocked.append({"id": media.stem, "title": media.stem, "path": str(media)})
            continue
        stem = f"{instKey}_{_slugify(media.stem)}"
        flacPath = flacDir / f"{stem}.flac"
        if not flacPath.is_file():
            _runChecked(buildExtractFlacCommand(ff, media, flacPath), timeoutSec=180)
        records.append({
            "id": media.stem,
            "instrument": instKey,
            "title": media.stem,
            "path": str(media),
            "audio_path": str(flacPath),
            "flacBytes": int(flacPath.stat().st_size),
        })
    manifestPath = instDir / "manifest.json"
    manifestPath.write_text(
        json.dumps({"instrument": instKey, "count": len(records), "blockedHoldout": blocked, "entries": records}, indent=2),
        encoding="utf-8",
    )
    verifyDatasetHoldoutFirewall(manifestPath)
    return {"instrument": instKey, "imported": len(records), "blockedHoldout": len(blocked), "manifest": str(manifestPath)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch holdout-clean YouTube live MP4 + 16 kHz mono FLAC for solo strings.")
    ap.add_argument("--instrument", default="contrabass", choices=sorted(DEFAULT_QUERIES))
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--local-dir", type=Path, default=None, help="Convert local MP4/audio folder instead of querying YouTube.")
    ap.add_argument("--url", action="append", default=[], help="Explicit YouTube video URL (repeatable).")
    ap.add_argument("--query", action="append", default=[], help="Custom YouTube search query (repeatable).")
    ap.add_argument("--max-videos", type=int, default=3)
    ap.add_argument("--min-duration-sec", type=int, default=30)
    ap.add_argument("--max-duration-sec", type=int, default=900)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.local_dir is not None:
        report = importLocalStringsMedia(instrument=args.instrument, localDir=args.local_dir, outRoot=args.out_root)
        print(json.dumps(report, indent=2))
        return
    report = fetchYoutubeStrings(
        instrument=args.instrument,
        outRoot=args.out_root,
        urls=args.url,
        queries=args.query,
        maxVideos=args.max_videos,
        minDurationSec=args.min_duration_sec,
        maxDurationSec=args.max_duration_sec,
        dryRun=args.dry_run,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
