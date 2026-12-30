from __future__ import annotations

import json
import logging
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfilt
import soundfile as sf

from engine.Config import resolveFfmpegPath, resolveFfprobePath
from engine.Schema import AudioMetadata

_LOGGER = logging.getLogger(__name__)
_FFPROBE_TIMEOUT_SEC: float = 30.0
_FFMPEG_TIMEOUT_SEC: float = 300.0
_SOUNDFILE_FAST_EXTS: frozenset[str] = frozenset({".wav", ".flac", ".ogg", ".aiff", ".aif"})

_LEAD_IN_HPF_HZ: float = 65.0
_IMMEDIATE_TONAL_MIN_HZ: float = 65.0
_TONAL_LOCAL_SNR_MIN_DB: float = 24.0
_IMPULSIVE_CREST_MIN_DB: float = 14.0
_DURATION_TAG_RE = re.compile(r"^(\d+):([0-5]?\d):([0-5]?\d(?:\.\d+)?)$")


def _toMonoSanitized(audio: np.ndarray) -> np.ndarray:
    """Convert 1D or 2D stereo (C, N)/(N, C) audio to finite 1D float64 mono."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=0) if (arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]) else np.mean(arr, axis=1)
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0, copy=True)


def _highpassLeadWindow(
    audio: np.ndarray, sampleRate: int, maxScanSec: float,
    cutoffHz: float = _LEAD_IN_HPF_HZ, order: int = 3,
) -> np.ndarray:
    """Causal HPF on leading window: rejects DC/rumble with zero pre-ringing."""
    scanN = max(0, min(len(audio), int(round(maxScanSec * sampleRate))))
    head = audio[:scanN].astype(np.float64, copy=False)
    nyq = 0.5 * float(sampleRate)
    if scanN >= 128 and nyq > (cutoffHz * 2.0):
        return sosfilt(butter(order, cutoffHz / nyq, btype="high", output="sos"), head)
    return head


def _isLowBassTonalWindow(headLow: np.ndarray, startSample: int, sampleRate: int) -> bool:
    """Confirm narrowband A0..E1 fundamental peak in 25..100 Hz (rejects broadband applause/rumble)."""
    rem = len(headLow) - startSample
    segLen = min(rem, max(512, int(round(0.18 * sampleRate))))
    if segLen < 256:
        return False
    seg = headLow[startSample : startSample + segLen]
    spec = np.abs(np.fft.rfft(seg * np.hanning(segLen))) + 1e-12
    freqs = np.fft.rfftfreq(segLen, d=1.0 / float(sampleRate))
    band = spec[(freqs >= 25.0) & (freqs <= 100.0)]
    if band.size < 4:
        return False
    return 20.0 * math.log10(float(np.max(band)) / float(np.median(band))) >= 18.0


def _findBassOnsetFrame(
    mono: np.ndarray, sr: int, scanSec: float, hop: int, win: int, gP95Db: float, rmsHp35: np.ndarray,
) -> tuple[int, np.ndarray, float]:
    """Detect genuine sub-35 Hz A0..E1 bass attacks with >=2.5 dB sub-HPF excess and tonal peak SNR >=18 dB."""
    headLow = _highpassLeadWindow(mono, sr, scanSec, cutoffHz=25.0, order=2)
    if len(headLow) < win + 6 * hop:
        return -1, headLow, -48.0
    rmsLow = _computeFrameRmsDb(headLow, win, hop)
    nCmp = min(len(rmsLow), len(rmsHp35))
    if nCmp < 8:
        return -1, headLow, -48.0
    openLowDb = float(np.median(rmsLow[:4]))
    thrLow = min(gP95Db - 6.0, max(openLowDb + 14.0, -48.0))
    for i in range(3, nCmp - 2):
        if rmsLow[i] >= thrLow and rmsLow[i + 1] >= thrLow and rmsLow[i + 2] >= thrLow:
            excess = max(rmsLow[i] - rmsHp35[i], rmsLow[i + 1] - rmsHp35[i + 1], rmsLow[i + 2] - rmsHp35[i + 2])
            if excess >= 2.5 and _isLowBassTonalWindow(headLow, i * hop, sr):
                return i, headLow, thrLow
    return -1, headLow, thrLow


def _computeFrameRmsDb(samples: np.ndarray, win: int, hop: int) -> np.ndarray:
    """Vectorized per-frame RMS envelope in dBFS via sliding_window_view (0 loops, spike-cancellation immune)."""
    if win <= 0 or hop <= 0:
        raise ValueError(f"win ({win}) and hop ({hop}) must be > 0")
    if len(samples) < win:
        return np.empty(0, dtype=np.float64)
    x = np.asarray(samples, dtype=np.float64)
    frames = sliding_window_view(x, win)[::hop]
    meanSq = np.einsum("ij,ij->i", frames, frames) / float(win)
    return 20.0 * np.log10(np.maximum(np.sqrt(np.maximum(meanSq, 0.0)), 1e-8))


def _maxLocalPeakSnrDb(band: np.ndarray) -> float:
    """Compute highest local peak-to-median narrowband SNR (dB) against +-12 bin neighborhood."""
    n = band.size
    if n < 8:
        return 0.0
    peaks = np.flatnonzero((band[1:-1] >= band[:-2]) & (band[1:-1] >= band[2:])) + 1
    if peaks.size == 0:
        return 0.0
    if peaks.size > 12:
        peaks = peaks[np.argpartition(band[peaks], -12)[-12:]]
    best = -1e9
    for k in peaks:
        idx = int(k)
        lo, hi = max(0, idx - 12), min(n, idx + 13)
        neigh = np.concatenate((band[lo : max(lo, idx - 2)], band[min(hi, idx + 3) : hi]))
        if neigh.size >= 4:
            snr = 20.0 * math.log10(float(band[idx]) / (float(np.median(neigh)) + 1e-12))
            if snr > best:
                best = snr
    return best


def _isTonalCandidateWindow(
    headHp: np.ndarray,
    startSample: int,
    sampleRate: int,
    minPeakHz: float = _LEAD_IN_HPF_HZ,
) -> bool:
    """Pass narrowband tonal ppp/bass/pizzicato attacks or high-crest impulsive percussion; reject room rumble."""
    rem = len(headHp) - startSample
    segLen = min(rem, max(256, int(round(0.060 * sampleRate))))
    if segLen < 128:
        return True
    if minPeakHz <= _LEAD_IN_HPF_HZ:
        seg45 = headHp[startSample : startSample + min(rem, max(256, int(round(0.045 * sampleRate))))]
        rms45 = float(np.sqrt(np.mean(seg45 * seg45)))
        if rms45 > 1e-8 and 20.0 * math.log10(float(np.max(np.abs(seg45))) / rms45) >= _IMPULSIVE_CREST_MIN_DB:
            return True
    seg = headHp[startSample : startSample + segLen]
    spec = np.abs(np.fft.rfft(seg * np.hanning(segLen))) + 1e-12
    freqs = np.fft.rfftfreq(segLen, d=1.0 / float(sampleRate))
    band = spec[(freqs >= minPeakHz) & (freqs <= min(4000.0, 0.45 * sampleRate))]
    if band.size < 8:
        return True
    if float(np.mean(band)) <= 1e-11:
        return False
    return _maxLocalPeakSnrDb(band) >= _TONAL_LOCAL_SNR_MIN_DB


def _findSustainedOnsetFrame(
    rmsDb: np.ndarray,
    thrDb: float,
    headHp: np.ndarray | None = None,
    hop: int = 1,
    sampleRate: int = 44100,
    quietZoneDb: float = -160.0,
) -> int:
    """Find first frame with 3 consecutive frames >= thrDb (applies tonality gate in quiet room-tone zone)."""
    nFr = len(rmsDb)
    for i in range(nFr - 2):
        if rmsDb[i] >= thrDb and rmsDb[i + 1] >= thrDb and rmsDb[i + 2] >= thrDb:
            if max(rmsDb[i], rmsDb[i + 1], rmsDb[i + 2]) >= quietZoneDb or headHp is None:
                return i
            if _isTonalCandidateWindow(headHp, i * hop, sampleRate):
                return i
    return -1


def _refineLeadInAttack(
    headHp: np.ndarray,
    tCoarse: float,
    thrDb: float,
    sampleRate: int,
) -> float:
    """Forward-scanning sub-5 ms attack-edge refinement (preserves soft pickups & eliminates early bias)."""
    fineHop = max(1, int(round(0.002 * sampleRate)))
    fineWin = max(fineHop, int(round(0.008 * sampleRate)))
    sLo = max(0, int(round((tCoarse - 0.025) * sampleRate)))
    sHi = min(len(headHp), int(round((tCoarse + 0.045) * sampleRate)))
    if sHi - sLo <= fineWin + 2 * fineHop:
        return round(max(0.0, float(tCoarse)), 4)

    preLo = max(0, int(round((tCoarse - 0.060) * sampleRate)))
    preHi = max(preLo, int(round((tCoarse - 0.015) * sampleRate)))
    refineThr = thrDb
    if preHi - preLo >= fineWin:
        preRms = float(np.sqrt(np.mean(headHp[preLo:preHi] ** 2)))
        preDb = 20.0 * math.log10(max(preRms, 1e-8))
        refineThr = max(thrDb, preDb + 8.0)

    fDb = _computeFrameRmsDb(headHp[sLo:sHi], fineWin, fineHop)
    edgeI = 0
    found = False
    for idx in range(len(fDb)):
        nxtOk = (idx + 1 >= len(fDb)) or (fDb[idx + 1] >= refineThr)
        if fDb[idx] >= refineThr and nxtOk:
            edgeI = idx
            found = True
            break
    if not found:
        return round(max(0.0, float(tCoarse)), 4)

    segStart = sLo + edgeI * fineHop
    segEnd = min(len(headHp), segStart + fineWin)
    ampThr = 10.0 ** (refineThr / 20.0)
    hits = np.flatnonzero(np.abs(headHp[segStart:segEnd]) >= ampThr)
    exactSample = (segStart + int(hits[0])) if hits.size > 0 else (segStart + fineWin // 2)
    return round(max(0.0, float(exactSample) / float(sampleRate)), 4)


def _estimateAmbientFloorDb(rmsDb: np.ndarray, gP95Db: float) -> float:
    """Estimate leading ambient floor (dBFS) using p10 so early 0.05s ppp above hall noise cannot inflate it."""
    nFr = len(rmsDb)
    if nFr >= 4 and float(np.median(rmsDb[:4])) <= -65.0:
        return -60.0
    headFrames = rmsDb[: min(nFr, max(6, int(round(0.15 / 0.005))))]
    quietHead = headFrames[(headFrames > -70.0) & (headFrames < gP95Db - 22.0)]
    return float(np.percentile(quietHead, 10)) if len(quietHead) >= 4 else -60.0


def _requirePositiveSampleRate(sampleRate: int) -> int:
    if isinstance(sampleRate, bool) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be a positive int (not bool), got {sampleRate!r}")
    return int(sampleRate)


def detectAudioLeadInSec(audio: np.ndarray, sampleRate: int = 44100, maxScanSec: float = 15.0) -> float:
    """F01 Ingress Lead-In Detector preserving ppp intros, A0..E1 bass, 25 ms pizzicato & soft pickups while rejecting hum."""
    sr = _requirePositiveSampleRate(sampleRate)
    if isinstance(maxScanSec, bool) or not math.isfinite(float(maxScanSec)) or float(maxScanSec) <= 0.0:
        raise ValueError(f"maxScanSec must be finite and > 0 (not bool), got {maxScanSec!r}")
    scanSec = float(maxScanSec)
    mono = _toMonoSanitized(audio)
    nSamples = len(mono)
    if nSamples < max(256, int(0.10 * sr)) or float(np.max(np.abs(mono))) < 1e-5:
        return 0.0
    blockG = max(1, int(round(0.050 * sr)))
    nG = max(1, nSamples // blockG)
    gRms = np.sqrt(np.mean(mono[: nG * blockG].reshape(nG, blockG) ** 2, axis=1))
    gP95Db = float(20.0 * np.log10(max(1e-8, float(np.percentile(gRms, 95)))))
    headHp = _highpassLeadWindow(mono, sr, scanSec)
    hop, win = max(1, int(round(0.005 * sr))), max(1, int(round(0.020 * sr)))
    if len(headHp) < win + 4 * hop:
        return 0.0
    rmsDb = _computeFrameRmsDb(headHp, win, hop)
    immThrDb = max(gP95Db - 28.0, -45.0)
    immMedDb = float(np.median(rmsDb[:3])) if len(rmsDb) >= 3 else -160.0
    if immMedDb >= immThrDb or (immMedDb >= -48.0 and _isTonalCandidateWindow(headHp, 0, sr, minPeakHz=_IMMEDIATE_TONAL_MIN_HZ)):
        return 0.0
    floorDb = _estimateAmbientFloorDb(rmsDb, gP95Db)
    thrDb = min(gP95Db - 6.0, max(floorDb + 12.0, -48.0))
    quietZoneDb = max(gP95Db - 18.0, -30.0)
    hitIdx = _findSustainedOnsetFrame(rmsDb, thrDb, headHp=headHp, hop=hop, sampleRate=sr, quietZoneDb=quietZoneDb)
    bassIdx, headLow, thrLow = _findBassOnsetFrame(mono, sr, scanSec, hop, win, gP95Db, rmsDb)
    if bassIdx > 0 and (hitIdx <= 0 or bassIdx < hitIdx - 2):
        return _refineLeadInAttack(headLow, bassIdx * (hop / float(sr)), thrLow, sr)
    if hitIdx <= 0:
        return 0.0
    return _refineLeadInAttack(headHp, hitIdx * (hop / float(sr)), thrDb, sr)


def _safeFfmpegPath(path: Path) -> str:
    """Resolve path to an absolute path so filenames starting with '-' cannot inject FFmpeg CLI flags."""
    resolved = str(path.resolve())
    return f"./{resolved}" if resolved.startswith("-") else resolved


def _parsePositiveFloat(raw: object) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if (math.isfinite(val) and val > 0.0) else None


def _parsePositiveInt(raw: object) -> int | None:
    val = _parsePositiveFloat(raw)
    if val is None:
        return None
    ival = int(round(val))
    return ival if ival > 0 else None


def _parseDurationTag(raw: object) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    m = _DURATION_TAG_RE.match(text)
    if m is not None:
        sec = int(m.group(1)) * 3600.0 + int(m.group(2)) * 60.0 + float(m.group(3))
        return sec if (math.isfinite(sec) and sec > 0.0) else None
    return _parsePositiveFloat(text)


def _extractTagDuration(container: dict) -> float | None:
    tags = container.get("tags")
    if not isinstance(tags, dict):
        return None
    for k, v in tags.items():
        if isinstance(k, str) and (k.lower() == "duration" or k.lower().startswith("duration")):
            parsed = _parseDurationTag(v)
            if parsed is not None:
                return parsed
    return None


def _extractFfprobeDuration(src: Path, st: dict, fmt: dict) -> float | None:
    durSec = (
        _parsePositiveFloat(st.get("duration"))
        or _parsePositiveFloat(fmt.get("duration"))
        or _extractTagDuration(st)
        or _extractTagDuration(fmt)
    )
    if durSec is None and src.suffix.lower() in _SOUNDFILE_FAST_EXTS:
        try:
            durSec = _parsePositiveFloat(sf.info(str(src.resolve())).duration)
        except (sf.LibsndfileError, OSError, RuntimeError) as exc:
            _LOGGER.debug("soundfile duration fallback failed for %s: %s", src, exc)
            durSec = None
    return durSec


def _runSubprocess(
    cmd: list[str], *, timeoutSec: float, text: bool, context: str
) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=text, check=False, timeout=timeoutSec)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{context} timed out after {timeoutSec:.0f}s") from exc


def _pickDefaultAudioStream(streams: list[dict]) -> dict | None:
    audioStreams = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"]
    if not audioStreams:
        return None
    for st in audioStreams:
        disp = st.get("disposition")
        if isinstance(disp, dict) and int(disp.get("default", 0) or 0) == 1:
            return st
    return audioStreams[0]


def _sanitizeDecodedPcm(pcm: np.ndarray, src: Path) -> np.ndarray:
    arr = np.ascontiguousarray(pcm, dtype=np.float32)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Decoded PCM contains non-finite values for '{src}'")
    return np.clip(arr, -1.0, 1.0, out=arr)


def applySoftKneeQuietGain(y: np.ndarray, *, peakCap: float = 0.95) -> np.ndarray:
    """Continuous C^1 soft-knee gain without the -8.94 dB cliff at peak=0.025 (rolls off smoothly below 0.005)."""
    arr = np.asarray(y, dtype=np.float32)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        return (arr / peak * float(peakCap)).astype(np.float32)
    if 0.005 <= peak < 0.25:
        gain = 1.0 + 1.8 * ((0.25 - peak) / 0.245) ** 2
        return (arr * np.float32(gain)).astype(np.float32)
    if 0.0 < peak < 0.005:
        t = peak / 0.005
        gain = 1.0 + 1.8 * (t * t * (3.0 - 2.0 * t))
        return (arr * np.float32(gain)).astype(np.float32)
    return arr


def prepareAudio16kForYourmt3(
    audio: np.ndarray, sampleRate: int, targetSr: int = 16000, applyQuietGain: bool = True,
) -> np.ndarray:
    """Shared deterministic mono finite float32 + soxr 16k resampling + continuous soft-knee quiet-peak scaling."""
    sr, tSr = _requirePositiveSampleRate(sampleRate), _requirePositiveSampleRate(targetSr)
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 2:
        axis = 0 if (y.shape[0] <= 8 and y.shape[1] > y.shape[0]) else 1
        y = np.mean(y, axis=axis, dtype=np.float32)
    elif y.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {y.shape}")
    if y.size == 0:
        return np.zeros(0, dtype=np.float32)
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if sr != tSr:
        import soxr
        y = soxr.resample(y, sr, tSr).astype(np.float32)
    if applyQuietGain:
        y = applySoftKneeQuietGain(y, peakCap=0.90)
    elif float(np.max(np.abs(y))) > 1.0:
        y = (y / float(np.max(np.abs(y))) * 0.90).astype(np.float32)
    return np.ascontiguousarray(y, dtype=np.float32)


def alignAudioToLeadIn(
    audio: np.ndarray,
    sampleRate: int,
    leadInSec: float,
) -> np.ndarray:
    """Trim exact `leadInSec` leading silence along the time axis (1D or 2D stereo; returns copy)."""
    sr = _requirePositiveSampleRate(sampleRate)
    if isinstance(leadInSec, bool) or not math.isfinite(float(leadInSec)) or float(leadInSec) < 0.0:
        raise ValueError(f"leadInSec must be finite and >= 0.0 (not bool), got {leadInSec!r}")
    leadF = float(leadInSec)
    arr = np.asarray(audio)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if arr.size == 0 or leadF == 0.0:
        return np.array(arr, copy=True)
    timeAxis = 1 if (arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]) else 0
    nSamples = arr.shape[timeAxis]
    nTrim = int(round(leadF * float(sr)))
    if nTrim <= 0:
        return np.array(arr, copy=True)
    slc = slice(-1, None) if nTrim >= nSamples else slice(nTrim, None)
    return np.array(arr[:, slc] if timeAxis == 1 else arr[slc], copy=True)


def _probeViaFfprobe(src: Path, ffprobe: Path) -> AudioMetadata | None:
    cmd = [
        str(ffprobe), "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", _safeFfmpegPath(src),
    ]
    res = _runSubprocess(cmd, timeoutSec=_FFPROBE_TIMEOUT_SEC, text=True, context=f"ffprobe '{src}'")
    if res.returncode != 0 or not res.stdout.strip():
        return None
    try:
        payload = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        _LOGGER.debug("ffprobe JSON parse failed for %s: %s", src, exc)
        return None
    st = _pickDefaultAudioStream(payload.get("streams", []))
    if st is None:
        raise ValueError(f"No audio stream found in '{src}'")
    fmt = payload.get("format") or {}
    durSec = _extractFfprobeDuration(src, st, fmt)
    sr, ch = _parsePositiveInt(st.get("sample_rate")), _parsePositiveInt(st.get("channels"))
    if durSec is None or sr is None or ch is None:
        raise ValueError(
            f"Invalid audio stream metadata for '{src}': duration={durSec}, sampleRate={sr}, channels={ch}"
        )
    br = _parsePositiveInt(st.get("bit_rate")) or _parsePositiveInt(fmt.get("bit_rate"))
    return AudioMetadata(
        sourcePath=src.resolve(), durationSec=durSec, sampleRate=sr,
        channels=ch, codec=str(st.get("codec_name") or "unknown"), bitRate=br,
    )


def probeAudio(sourcePath: str | Path, ffmpegPath: Path | None = None) -> AudioMetadata:
    src = Path(sourcePath)
    if not src.is_file():
        raise FileNotFoundError(f"Audio source does not exist: {src}")
    ffprobe = resolveFfprobePath(ffmpegPath)
    if ffprobe is not None:
        meta = _probeViaFfprobe(src, ffprobe)
        if meta is not None:
            return meta
    info = sf.info(str(src.resolve()))
    durSec, sr, ch = _parsePositiveFloat(info.duration), _parsePositiveInt(info.samplerate), _parsePositiveInt(info.channels)
    if durSec is None or sr is None or ch is None:
        raise ValueError(f"Invalid soundfile metadata for '{src}': duration={info.duration}, sampleRate={info.samplerate}, channels={info.channels}")
    return AudioMetadata(sourcePath=src.resolve(), durationSec=durSec, sampleRate=sr, channels=ch, codec=str(info.subtype), bitRate=None)


def decodeAudio(sourcePath: str | Path, sampleRate: int = 44100, ffmpegPath: Path | None = None) -> tuple[np.ndarray, int]:
    """Decode MP4/WAV/MP3/FLAC/OGG/AIFF into mono float32 PCM in [-1.0, 1.0]."""
    targetSr = _requirePositiveSampleRate(sampleRate)
    src = Path(sourcePath)
    if not src.is_file():
        raise FileNotFoundError(f"Audio source does not exist: {src}")

    if src.suffix.lower() in _SOUNDFILE_FAST_EXTS:
        try:
            srcStr = str(src.resolve())
            info = sf.info(srcStr)
            if int(info.samplerate) == targetSr and 1 <= int(info.channels) <= 2:
                data, sr = sf.read(srcStr, dtype="float32", always_2d=True)
                mono = data.mean(axis=1, dtype=np.float32)
                return _sanitizeDecodedPcm(mono, src), int(sr)
        except (sf.LibsndfileError, RuntimeError, OSError, ValueError) as exc:
            _LOGGER.debug("Native soundfile decode fallback to FFmpeg for %s: %s", src, exc)

    ffmpeg = resolveFfmpegPath(ffmpegPath)
    cmd = [
        str(ffmpeg), "-nostdin", "-v", "error", "-i", _safeFfmpegPath(src),
        "-vn", "-ac", "1", "-ar", str(targetSr), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    res = _runSubprocess(cmd, timeoutSec=_FFMPEG_TIMEOUT_SEC, text=False, context=f"FFmpeg decode '{src}'")
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg failed decoding '{src}': {err}")
    if len(res.stdout) % 4 != 0:
        raise RuntimeError(
            f"FFmpeg produced misaligned PCM byte stream ({len(res.stdout)} bytes) for '{src}'"
        )
    if len(res.stdout) == 0:
        _LOGGER.warning("FFmpeg decoded 0 bytes of PCM for '%s'", src)

    pcm = np.frombuffer(res.stdout, dtype="<f4").copy()
    return _sanitizeDecodedPcm(pcm, src), targetSr


def exportSlice(
    sourcePath: str | Path,
    outWav: str | Path,
    startSec: float,
    endSec: float,
    sampleRate: int = 44100,
    ffmpegPath: Path | None = None,
) -> Path:
    """Slice an audio/video file cleanly to a mono WAV segment (validates inputs & binary before mkdir)."""
    targetSr = _requirePositiveSampleRate(sampleRate)
    if isinstance(startSec, bool) or isinstance(endSec, bool):
        raise ValueError(f"startSec ({startSec!r}) and endSec ({endSec!r}) must not be bool")
    startF, endF = float(startSec), float(endSec)
    if not (math.isfinite(startF) and math.isfinite(endF)):
        raise ValueError(f"startSec ({startSec}) and endSec ({endSec}) must be finite")
    if startF < 0.0:
        raise ValueError(f"startSec ({startSec}) must be >= 0.0")
    if endF <= startF:
        raise ValueError(f"endSec ({endSec}) must be greater than startSec ({startSec})")

    src = Path(sourcePath)
    if not src.is_file():
        raise FileNotFoundError(f"Audio source does not exist: {src}")

    ffmpeg = resolveFfmpegPath(ffmpegPath)
    dst = Path(outWav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg), "-y", "-nostdin", "-v", "error",
        "-ss", f"{startF:.6f}", "-to", f"{endF:.6f}",
        "-i", _safeFfmpegPath(src), "-vn", "-ac", "1", "-ar", str(targetSr),
        "-c:a", "pcm_s16le", _safeFfmpegPath(dst),
    ]
    res = _runSubprocess(cmd, timeoutSec=_FFMPEG_TIMEOUT_SEC, text=False, context=f"FFmpeg slice export '{src}'")
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg slice export failed: {err}")
    if not dst.is_file() or dst.stat().st_size <= 44:
        raise RuntimeError(f"FFmpeg slice export produced missing or empty WAV: '{dst}'")
    return dst
