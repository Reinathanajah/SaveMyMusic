"""Windows-safe MuseScore 4 CLI conversion and batched rendering bridge."""
from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import tempfile
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path

from engine.Config import resolveMusescorePath

DEFAULT_MS4_BATCH_TIMEOUT_SEC: int = 300
DEFAULT_MS4_CONVERT_TIMEOUT_SEC: int = 120
_MS4_BATCH_CHUNK_MAX: int = 12
_MS4_LOCK_POLL_SEC: float = 0.05


def _validateTimeoutSec(timeoutSec: float | int) -> float:
    val = float(timeoutSec)
    if isinstance(timeoutSec, bool) or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"timeoutSec must be finite and > 0, got {timeoutSec!r}")
    return val


def _validateRenderedOutput(dst: Path) -> str | None:
    if not dst.is_file() or dst.stat().st_size == 0:
        return f"missing or empty output '{dst.name}'"
    ext = dst.suffix.lower()
    if ext == ".wav":
        size = dst.stat().st_size
        with dst.open("rb") as fh:
            hdr = fh.read(4)
        if size <= 44 or hdr != b"RIFF":
            return f"truncated or invalid WAV '{dst.name}' ({size} bytes)"
    elif ext == ".mscz":
        try:
            with zipfile.ZipFile(dst, "r") as zf:
                if not any(name.lower().endswith(".mscx") for name in zf.namelist()):
                    return f"corrupt .mscz '{dst.name}' (missing .mscx entry)"
        except zipfile.BadZipFile:
            return f"corrupt .mscz '{dst.name}' (invalid ZIP archive)"
    return None


@contextlib.contextmanager
def _musescoreProcessLock(timeoutSec: float = 600.0) -> Iterator[None]:
    """Serialize `MuseScore4.exe` launches across OS processes to avoid Windows Qt IPC crashes."""
    lockPath = Path(tempfile.gettempdir()) / "smm_ms4.lock"
    lockPath.parent.mkdir(parents=True, exist_ok=True)
    fh = lockPath.open("a+b")
    acquired = False
    deadline = time.monotonic() + max(5.0, float(timeoutSec))
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            if fh.tell() == 0 and lockPath.stat().st_size == 0:
                fh.write(b"0")
                fh.flush()
            while True:
                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    acquired = True
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Timed out waiting for MuseScore4 lockfile {lockPath}") from exc
                    time.sleep(_MS4_LOCK_POLL_SEC)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            acquired = True
        yield
    finally:
        if acquired:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def _partitionMusescoreBatch(
    resolvedPairs: list[tuple[Path, Path, Path]],
    maxChunkSize: int = _MS4_BATCH_CHUNK_MAX,
) -> list[list[tuple[Path, Path, Path]]]:
    """Keep `.png` jobs separate from non-`.png` jobs and ensure unique inputs per chunk."""
    cap = max(1, int(maxChunkSize))
    groups = [
        [pair for pair in resolvedPairs if pair[1].suffix.lower() == ".png"],
        [pair for pair in resolvedPairs if pair[1].suffix.lower() != ".png"],
    ]
    chunks: list[list[tuple[Path, Path, Path]]] = []
    for grp in groups:
        cur: list[tuple[Path, Path, Path]] = []
        seenSrc: set[Path] = set()
        for item in grp:
            if item[0] in seenSrc or len(cur) >= cap:
                chunks.append(cur)
                cur = []
                seenSrc = set()
            cur.append(item)
            seenSrc.add(item[0])
        if cur:
            chunks.append(cur)
    return chunks


def _runSingleMusescoreChunk(
    mscore: Path,
    chunk: list[tuple[Path, Path, Path]],
    batchJson: Path,
    tSec: float,
) -> None:
    payload = [{"in": str(src), "out": str(dst)} for src, dst, _ in chunk]
    batchJson.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        res = subprocess.run(
            [str(mscore), "-f", "-j", str(batchJson)],
            capture_output=True,
            text=True,
            timeout=tSec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"MuseScore 4 batch timed out after {tSec:.0f}s") from exc
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip()
        raise RuntimeError(f"MuseScore 4 batch failed (rc={res.returncode}): {detail}")
    invalid: list[str] = []
    for _, _, origDst in chunk:
        err = _validateRenderedOutput(origDst)
        if err is not None:
            invalid.append(err)
    if invalid:
        raise RuntimeError(f"MuseScore 4 batch produced invalid outputs: {'; '.join(invalid)}")


def runMusescoreBatch(
    jobs: list[tuple[Path, Path]],
    musescorePath: Path | None = None,
    timeoutSec: int = DEFAULT_MS4_BATCH_TIMEOUT_SEC,
) -> list[Path]:
    """Execute multiple MuseScore 4 conversions/renders via `-f -j batch.json`."""
    if not jobs:
        return []
    tSec = _validateTimeoutSec(timeoutSec)
    mscore = resolveMusescorePath(musescorePath)

    resolvedPairs: list[tuple[Path, Path, Path]] = []
    for src, dst in jobs:
        srcRes = Path(src).resolve()
        if not srcRes.is_file():
            raise FileNotFoundError(f"MuseScore 4 batch input not found: {srcRes}")
        dstRes = Path(dst).resolve()
        if dstRes.is_dir():
            raise IsADirectoryError(f"MuseScore 4 batch output is a directory: {dstRes}")
        resolvedPairs.append((srcRes, dstRes, dst))

    outputs: list[Path] = []
    for _, dstRes, origDst in resolvedPairs:
        dstRes.parent.mkdir(parents=True, exist_ok=True)
        if dstRes.is_file():
            dstRes.unlink()
        outputs.append(origDst)

    chunks = _partitionMusescoreBatch(resolvedPairs, maxChunkSize=_MS4_BATCH_CHUNK_MAX)
    with _musescoreProcessLock(timeoutSec=tSec), tempfile.TemporaryDirectory(prefix="smm_ms4_batch_") as tmpdir:
        for cIdx, chunk in enumerate(chunks):
            _runSingleMusescoreChunk(mscore, chunk, Path(tmpdir) / f"batch_{cIdx:02d}.json", tSec)
    return outputs


def convertMusicxmlToMscz(
    musicxmlPath: str | Path,
    msczPath: str | Path,
    musescorePath: Path | None = None,
    timeoutSec: int = DEFAULT_MS4_CONVERT_TIMEOUT_SEC,
) -> Path:
    """Convert MusicXML 4.0 cleanly to native MuseScore 4 `.mscz`."""
    tSec = _validateTimeoutSec(timeoutSec)
    mscore = resolveMusescorePath(musescorePath)
    src = Path(musicxmlPath).resolve()
    dst = Path(msczPath).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"MusicXML input not found: {src}")
    if dst.is_dir():
        raise IsADirectoryError(f"MusicXML output path is a directory: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        dst.unlink()
    with _musescoreProcessLock(timeoutSec=tSec):
        try:
            res = subprocess.run(
                [str(mscore), "-f", "-o", str(dst), str(src)],
                capture_output=True,
                text=True,
                timeout=tSec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"MuseScore 4 conversion timed out after {tSec:.0f}s for '{src}'") from exc
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip()
        raise RuntimeError(f"MuseScore 4 failed converting '{src}' to '{dst}' (rc={res.returncode}): {detail}")
    err = _validateRenderedOutput(dst)
    if err is not None:
        raise RuntimeError(f"MuseScore 4 produced invalid output for '{src}': {err}")
    return dst


__all__ = [
    "DEFAULT_MS4_BATCH_TIMEOUT_SEC",
    "DEFAULT_MS4_CONVERT_TIMEOUT_SEC",
    "convertMusicxmlToMscz",
    "runMusescoreBatch",
]
