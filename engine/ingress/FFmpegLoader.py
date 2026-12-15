from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
import soundfile as sf

from engine.Config import resolveFfmpegPath, resolveFfprobePath
from engine.Schema import AudioMetadata

_LOGGER = logging.getLogger(__name__)


def _highpassLeadWindow(
    audio: np.ndarray,
    sampleRate: int,
    maxScanSec: float,
) -> np.ndarray:
    """High-pass filter (> 80 Hz) the leading window to reject concert hall rumble / pedal thumps."""
    scanN = min(len(audio), int(round(maxScanSec * sampleRate)))
    head = audio[:scanN].astype(np.float64, copy=False)
    nyq = 0.5 * float(sampleRate)
    if scanN >= 128 and nyq > 120.0:
        sos = butter(4, 80.0 / nyq, btype="high", output="sos")
        return sosfiltfilt(sos, head)
    return head


def _computeFrameRmsDb(samples: np.ndarray, win: int, hop: int) -> np.ndarray:
    """Compute sliding-window RMS envelope in dBFS over a 1D float64 signal."""
    nFr = 1 + (len(samples) - win) // hop
    rms = np.empty(nFr, dtype=np.float64)
    for i in range(nFr):
        seg = samples[i * hop : i * hop + win]
        rms[i] = float(np.sqrt(np.mean(seg * seg)))
    return 20.0 * np.log10(np.maximum(rms, 1e-8))


def _findSustainedOnsetFrame(rmsDb: np.ndarray, thrDb: float) -> int:
    """Find the first frame index with 3 consecutive frames at or above `thr_db`."""
    for i in range(len(rmsDb) - 2):
        if rmsDb[i] >= thrDb and rmsDb[i + 1] >= thrDb and rmsDb[i + 2] >= thrDb:
            return i
    return -1


def _refineLeadInAttack(
    headHp: np.ndarray,
    tCoarse: float,
    thrDb: float,
    sampleRate: int,
) -> float:
    """Sub-10 ms attack-edge refinement via 2 ms fine envelope around `t_coarse`."""
    fineHop = max(1, int(round(0.002 * sampleRate)))
    fineWin = max(fineHop, int(round(0.008 * sampleRate)))
    sLo = max(0, int(round((tCoarse - 0.035) * sampleRate)))
    sHi = min(len(headHp), int(round((tCoarse + 0.080) * sampleRate)))
    if sHi - sLo <= fineWin + 4 * fineHop:
        return round(max(0.0, float(tCoarse)), 4)

    fDb = _computeFrameRmsDb(headHp[sLo:sHi], fineWin, fineHop)
    peakI = int(np.argmax(fDb))
    edgeThr = max(thrDb - 4.0, float(fDb[peakI]) - 10.0)
    edgeI = peakI
    while edgeI > 0 and fDb[edgeI - 1] >= edgeThr:
        edgeI -= 1
    tExact = (sLo + edgeI * fineHop) / float(sampleRate)
    return round(max(0.0, float(tExact)), 4)


def detectAudioLeadInSec(
    audio: np.ndarray,
    sampleRate: int = 44100,
    maxScanSec: float = 15.0,
) -> float:
    """
    F01 Ingress Lead-In Detector:
      Detect exact wall-clock start time (seconds) of the first genuine musical note attack,
      rejecting BOTH digital leading silence AND low-frequency concert hall ambient/bench rumble
      (< 80 Hz, -40..-48 dBFS room-tone floor).
      Returns `0.0` immediately when audio already begins on Beat 1 (e.g. synthetic renders).
    """
    nSamples = len(audio)
    if nSamples < max(256, int(0.10 * sampleRate)):
        return 0.0
    if float(np.max(np.abs(audio))) < 1e-5:
        return 0.0

    # Global active loudness anchor (p95 over 50 ms RMS blocks)
    blockG = max(1, int(round(0.050 * sampleRate)))
    nG = max(1, nSamples // blockG)
    trimmed = audio[: nG * blockG].astype(np.float64, copy=False).reshape(nG, blockG)
    gRms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    gP95Db = float(20.0 * np.log10(max(1e-8, float(np.percentile(gRms, 95)))))

    headHp = _highpassLeadWindow(audio, sampleRate, maxScanSec)

    hop = max(1, int(round(0.010 * sampleRate)))  # 10 ms hop
    win = max(hop, int(round(0.030 * sampleRate)))  # 30 ms window
    if len(headHp) < win + 4 * hop:
        return 0.0
    rmsDb = _computeFrameRmsDb(headHp, win, hop)
    nFr = len(rmsDb)

    # Immediate-start fast path: no leading silence when first 30 ms already carries musical energy
    baseThrDb = max(gP95Db - 28.0, -45.0)
    if nFr >= 3 and float(np.median(rmsDb[:3])) >= baseThrDb:
        return 0.0

    # Estimate ambient room-tone floor strictly from quiet leading frames (< g_p95 - 22 dB)
    initCap = min(nFr, int(round(1.5 / 0.010)))
    initSlice = rmsDb[:initCap]
    ambient = initSlice[(initSlice > -70.0) & (initSlice < gP95Db - 22.0)]
    floorDb = float(np.percentile(ambient, 35)) if len(ambient) >= 8 else -60.0

    thrDb = min(gP95Db - 6.0, max(floorDb + 12.0, baseThrDb))

    hitIdx = _findSustainedOnsetFrame(rmsDb, thrDb)
    if hitIdx <= 0:
        return 0.0

    tCoarse = hitIdx * (hop / float(sampleRate))
    return _refineLeadInAttack(headHp, tCoarse, thrDb, sampleRate)


def alignAudioToLeadIn(
    audio: np.ndarray,
    sampleRate: int,
    leadInSec: float,
) -> np.ndarray:
    """Trim exact `lead_in_sec` leading silence so sample 0 aligns with Measure 1 Beat 1."""
    if leadInSec <= 0.0 or len(audio) == 0:
        return audio
    nTrim = int(round(float(leadInSec) * float(sampleRate)))
    if nTrim <= 0:
        return audio
    if nTrim >= len(audio):
        return audio[-1:]
    return audio[nTrim:]


def probeAudio(sourcePath: str | Path, ffmpegPath: Path | None = None) -> AudioMetadata:
    src = Path(sourcePath)
    if not src.exists():
        raise FileNotFoundError(f"Audio source does not exist: {src}")

    ffprobe = resolveFfprobePath(ffmpegPath)
    if ffprobe is not None:
        cmd = [
            str(ffprobe),
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(src),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            payload = json.loads(res.stdout)
            audioStreams = [
                s for s in payload.get("streams", []) if s.get("codec_type") == "audio"
            ]
            fmt = payload.get("format", {})
            if audioStreams:
                st = audioStreams[0]
                durRaw = st.get("duration") or fmt.get("duration") or 0.0
                brRaw = st.get("bit_rate") or fmt.get("bit_rate")
                return AudioMetadata(
                    sourcePath=src.resolve(),
                    durationSec=float(durRaw),
                    sampleRate=int(st.get("sample_rate", 44100)),
                    channels=int(st.get("channels", 1)),
                    codec=str(st.get("codec_name", "unknown")),
                    bitRate=int(brRaw) if brRaw else None,
                )

    # Fallback to soundfile for WAV/FLAC/OGG when ffprobe is unavailable
    info = sf.info(str(src))
    return AudioMetadata(
        sourcePath=src.resolve(),
        durationSec=float(info.duration),
        sampleRate=int(info.samplerate),
        channels=int(info.channels),
        codec=str(info.subtype),
        bitRate=None,
    )


def decodeAudio(
    sourcePath: str | Path,
    sampleRate: int = 44100,
    ffmpegPath: Path | None = None,
) -> tuple[np.ndarray, int]:
    """Decode MP4/WAV/MP3/FLAC into 44.1 kHz mono float32 PCM in [-1.0, 1.0]."""
    src = Path(sourcePath)
    if not src.exists():
        raise FileNotFoundError(f"Audio source does not exist: {src}")

    # Fast native path for uncompressed WAV/FLAC already at target sample rate
    if src.suffix.lower() in {".wav", ".flac"}:
        try:
            info = sf.info(str(src))
            if int(info.samplerate) == int(sampleRate):
                data, sr = sf.read(str(src), dtype="float32", always_2d=True)
                mono = data.mean(axis=1, dtype=np.float32)
                return np.ascontiguousarray(mono, dtype=np.float32), int(sr)
        except (sf.LibsndfileError, RuntimeError, OSError, ValueError) as exc:
            _LOGGER.debug("Native soundfile decode fallback to FFmpeg for %s: %s", src, exc)

    ffmpeg = resolveFfmpegPath(ffmpegPath)
    cmd = [
        str(ffmpeg),
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sampleRate),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg failed decoding '{src}': {err}")

    pcm = np.frombuffer(res.stdout, dtype="<f4").copy()
    return pcm, int(sampleRate)


def exportSlice(
    sourcePath: str | Path,
    outWav: str | Path,
    startSec: float,
    endSec: float,
    sampleRate: int = 44100,
    ffmpegPath: Path | None = None,
) -> Path:
    """Slice an audio/video file cleanly to a 44.1 kHz mono WAV segment."""
    if endSec <= startSec:
        raise ValueError(f"end_sec ({endSec}) must be greater than start_sec ({startSec})")

    src = Path(sourcePath)
    dst = Path(outWav)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = resolveFfmpegPath(ffmpegPath)
    cmd = [
        str(ffmpeg),
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        f"{startSec:.6f}",
        "-to",
        f"{endSec:.6f}",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sampleRate),
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg slice export failed: {err}")
    return dst
