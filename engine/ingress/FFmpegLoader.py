"""Audio decoding, canonical mono PCM sanitization, lead-in detection, and 16 kHz resampling."""
from __future__ import annotations

import logging
import math
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfilt

from engine.Config import resolveFfmpegPath

_LOGGER = logging.getLogger(__name__)
_FFMPEG_TIMEOUT_SEC: float = 300.0
_SOUNDFILE_FAST_EXTS: frozenset[str] = frozenset({".wav", ".flac", ".ogg", ".aiff", ".aif"})
_LEAD_IN_HPF_HZ: float = 65.0
_TONAL_LOCAL_SNR_MIN_DB: float = 24.0
_IMPULSIVE_CREST_MIN_DB: float = 14.0


def _requirePositiveSampleRate(sampleRate: int) -> int:
    if isinstance(sampleRate, bool) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be a positive int (not bool), got {sampleRate!r}")
    return int(sampleRate)


def toMonoFiniteFloat32(audio: np.ndarray) -> np.ndarray:
    """Coerce 1D/2D float or integer PCM audio into contiguous finite 1D float32."""
    arr = np.asarray(audio)
    if arr.ndim == 0 or arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.ndim > 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.signedinteger):
        scale = float(-np.iinfo(arr.dtype).min)
        arrF = arr.astype(np.float32) / (scale if scale > 0.0 else 1.0)
    elif np.issubdtype(arr.dtype, np.unsignedinteger):
        mid = 0.5 * float(np.iinfo(arr.dtype).max + 1)
        arrF = (arr.astype(np.float32) - mid) / mid
    else:
        arrF = arr.astype(np.float32, copy=False)
    if arrF.ndim == 2:
        chAxis = 0 if (arrF.shape[0] <= 8 and arrF.shape[0] < arrF.shape[1]) else 1
        arrF = np.mean(arrF, axis=chAxis, dtype=np.float32)
    clean = np.nan_to_num(arrF, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(clean, dtype=np.float32)


def _toMonoSanitized(audio: np.ndarray) -> np.ndarray:
    return toMonoFiniteFloat32(audio).astype(np.float64)


def _highpassLeadWindow(
    audio: np.ndarray,
    sampleRate: int,
    maxScanSec: float,
    cutoffHz: float = _LEAD_IN_HPF_HZ,
    order: int = 3,
) -> np.ndarray:
    scanN = max(0, min(len(audio), int(round(maxScanSec * sampleRate))))
    head = audio[:scanN].astype(np.float64, copy=False)
    nyq = 0.5 * float(sampleRate)
    if scanN >= 128 and nyq > cutoffHz * 2.0:
        sos = butter(order, cutoffHz / nyq, btype="high", output="sos")
        return sosfilt(sos, head)
    return head


def _computeFrameRmsDb(samples: np.ndarray, win: int, hop: int) -> np.ndarray:
    if win <= 0 or hop <= 0:
        raise ValueError(f"win ({win}) and hop ({hop}) must be > 0")
    if len(samples) < win:
        return np.empty(0, dtype=np.float64)
    frames = sliding_window_view(np.asarray(samples, dtype=np.float64), win)[::hop]
    meanSq = np.einsum("ij,ij->i", frames, frames) / float(win)
    return 20.0 * np.log10(np.maximum(np.sqrt(np.maximum(meanSq, 0.0)), 1e-8))


def _isTonalCandidateWindow(
    headHp: np.ndarray,
    startSample: int,
    sampleRate: int,
    minPeakHz: float = _LEAD_IN_HPF_HZ,
) -> bool:
    rem = len(headHp) - startSample
    segLen = min(rem, max(256, int(round(0.060 * sampleRate))))
    if segLen < 128:
        return True
    if minPeakHz <= _LEAD_IN_HPF_HZ:
        seg45Len = min(rem, max(256, int(round(0.045 * sampleRate))))
        seg45 = headHp[startSample : startSample + seg45Len]
        rms45 = float(np.sqrt(np.mean(seg45 * seg45)))
        if rms45 > 1e-8:
            crestDb = 20.0 * math.log10(float(np.max(np.abs(seg45))) / rms45)
            if crestDb >= _IMPULSIVE_CREST_MIN_DB:
                return True
    seg = headHp[startSample : startSample + segLen]
    spec = np.abs(np.fft.rfft(seg * np.hanning(segLen))) + 1e-12
    freqs = np.fft.rfftfreq(segLen, d=1.0 / float(sampleRate))
    band = spec[(freqs >= minPeakHz) & (freqs <= min(4000.0, 0.45 * sampleRate))]
    if band.size < 8:
        return True
    if float(np.mean(band)) <= 1e-11:
        return False
    peaks = np.flatnonzero((band[1:-1] >= band[:-2]) & (band[1:-1] >= band[2:])) + 1
    if peaks.size == 0:
        return False
    if peaks.size > 12:
        peaks = peaks[np.argpartition(band[peaks], -12)[-12:]]
    best = -1e9
    for idx in peaks.tolist():
        lo = max(0, idx - 12)
        hi = min(band.size, idx + 13)
        leftNeigh = band[lo : max(lo, idx - 2)]
        rightNeigh = band[min(hi, idx + 3) : hi]
        neigh = np.concatenate((leftNeigh, rightNeigh))
        if neigh.size >= 4:
            snrDb = 20.0 * math.log10(float(band[idx]) / (float(np.median(neigh)) + 1e-12))
            best = max(best, snrDb)
    return best >= _TONAL_LOCAL_SNR_MIN_DB


def _findBassOnsetFrame(
    mono: np.ndarray,
    sr: int,
    scanSec: float,
    hop: int,
    win: int,
    gP95Db: float,
    rmsHp: np.ndarray,
) -> tuple[int, np.ndarray, float]:
    headLow = _highpassLeadWindow(mono, sr, scanSec, cutoffHz=25.0, order=2)
    if len(headLow) < win + 6 * hop:
        return -1, headLow, -48.0
    rmsLow = _computeFrameRmsDb(headLow, win, hop)
    nCmp = min(len(rmsLow), len(rmsHp))
    if nCmp < 8:
        return -1, headLow, -48.0
    thrLow = min(gP95Db - 6.0, max(float(np.median(rmsLow[:4])) + 14.0, -48.0))
    for i in range(3, nCmp - 2):
        if rmsLow[i] >= thrLow and rmsLow[i + 1] >= thrLow and rmsLow[i + 2] >= thrLow:
            deltaLow = max(
                rmsLow[i] - rmsHp[i],
                rmsLow[i + 1] - rmsHp[i + 1],
                rmsLow[i + 2] - rmsHp[i + 2],
            )
            if deltaLow >= 2.5:
                segLen = min(len(headLow) - i * hop, max(512, int(round(0.18 * sr))))
                if segLen >= 256:
                    seg = headLow[i * hop : i * hop + segLen]
                    spec = np.abs(np.fft.rfft(seg * np.hanning(segLen))) + 1e-12
                    freqs = np.fft.rfftfreq(segLen, d=1.0 / float(sr))
                    band = spec[(freqs >= 25.0) & (freqs <= 100.0)]
                    if band.size >= 4:
                        bassSnr = 20.0 * math.log10(float(np.max(band)) / float(np.median(band)))
                        if bassSnr >= 18.0:
                            return i, headLow, thrLow
    return -1, headLow, thrLow


def _refineLeadInAttack(headHp: np.ndarray, tCoarse: float, thrDb: float, sampleRate: int) -> float:
    fineHop = max(1, int(round(0.002 * sampleRate)))
    fineWin = max(1, int(round(0.008 * sampleRate)))
    sLo = max(0, int(round((tCoarse - 0.025) * sampleRate)))
    sHi = min(len(headHp), int(round((tCoarse + 0.045) * sampleRate)))
    if sHi - sLo <= fineWin + 2 * fineHop:
        return round(max(0.0, float(tCoarse)), 4)
    preLo = max(0, int(round((tCoarse - 0.060) * sampleRate)))
    preHi = max(0, int(round((tCoarse - 0.015) * sampleRate)))
    if preHi - preLo >= fineWin:
        preRms = float(np.sqrt(np.mean(headHp[preLo:preHi] ** 2)))
        refineThr = max(thrDb, 20.0 * math.log10(max(preRms, 1e-8)) + 8.0)
    else:
        refineThr = thrDb
    fDb = _computeFrameRmsDb(headHp[sLo:sHi], fineWin, fineHop)
    for idx in range(len(fDb)):
        if fDb[idx] >= refineThr and (idx + 1 >= len(fDb) or fDb[idx + 1] >= refineThr):
            samplePos = float(sLo + idx * fineHop + fineWin // 2)
            return round(max(0.0, samplePos / float(sampleRate)), 4)
    return round(max(0.0, float(tCoarse)), 4)


def detectAudioLeadInSec(audio: np.ndarray, sampleRate: int = 44100, maxScanSec: float = 15.0) -> float:
    """Detect leading silence while preserving ppp intros, 55 Hz bass & 25 ms pizzicato and rejecting hum."""
    sr = _requirePositiveSampleRate(sampleRate)
    if isinstance(maxScanSec, bool) or not math.isfinite(float(maxScanSec)) or float(maxScanSec) <= 0.0:
        raise ValueError(f"maxScanSec must be finite and > 0, got {maxScanSec!r}")
    scanSec = float(maxScanSec)
    mono = _toMonoSanitized(audio)
    if len(mono) < max(256, int(0.10 * sr)) or float(np.max(np.abs(mono))) < 1e-5:
        return 0.0
    blockG = max(1, int(round(0.050 * sr)))
    nG = max(1, len(mono) // blockG)
    gRms = np.sqrt(np.mean(mono[: nG * blockG].reshape(nG, blockG) ** 2, axis=1))
    gP95Db = float(20.0 * np.log10(max(1e-8, float(np.percentile(gRms, 95)))))
    headHp = _highpassLeadWindow(mono, sr, scanSec)
    hop = max(1, int(round(0.005 * sr)))
    win = max(1, int(round(0.020 * sr)))
    if len(headHp) < win + 4 * hop:
        return 0.0
    rmsDb = _computeFrameRmsDb(headHp, win, hop)
    immMedDb = float(np.median(rmsDb[:3])) if len(rmsDb) >= 3 else -160.0
    if immMedDb >= max(gP95Db - 28.0, -45.0):
        return 0.0
    if immMedDb >= -48.0 and _isTonalCandidateWindow(headHp, 0, sr):
        return 0.0
    headFrames = rmsDb[: min(len(rmsDb), max(6, int(round(0.15 / 0.005))))]
    quietHead = headFrames[(headFrames > -70.0) & (headFrames < gP95Db - 22.0)]
    if len(rmsDb) >= 4 and float(np.median(rmsDb[:4])) <= -65.0:
        floorDb = -60.0
    elif len(quietHead) >= 4:
        floorDb = float(np.percentile(quietHead, 10))
    else:
        floorDb = -60.0
    thrDb = min(gP95Db - 6.0, max(floorDb + 12.0, -48.0))
    quietZoneDb = max(gP95Db - 18.0, -30.0)
    hitIdx = -1
    for i in range(len(rmsDb) - 2):
        if rmsDb[i] >= thrDb and rmsDb[i + 1] >= thrDb and rmsDb[i + 2] >= thrDb:
            peakTriplet = max(rmsDb[i], rmsDb[i + 1], rmsDb[i + 2])
            if peakTriplet >= quietZoneDb or _isTonalCandidateWindow(headHp, i * hop, sr):
                hitIdx = i
                break
    bassIdx, headLow, thrLow = _findBassOnsetFrame(mono, sr, scanSec, hop, win, gP95Db, rmsDb)
    if bassIdx > 0 and (hitIdx <= 0 or bassIdx < hitIdx - 2):
        return _refineLeadInAttack(headLow, bassIdx * (hop / float(sr)), thrLow, sr)
    if hitIdx > 0:
        return _refineLeadInAttack(headHp, hitIdx * (hop / float(sr)), thrDb, sr)
    return 0.0


def _safeFfmpegPath(path: Path) -> str:
    resolved = str(path.resolve())
    return f"./{resolved}" if resolved.startswith("-") else resolved


def _sanitizeDecodedPcm(pcm: np.ndarray, src: Path) -> np.ndarray:
    arr = np.ascontiguousarray(pcm, dtype=np.float32)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Decoded PCM contains non-finite values for '{src}'")
    return np.clip(arr, -1.0, 1.0, out=arr)


def applySoftKneeQuietGain(y: np.ndarray, *, peakCap: float = 0.95) -> np.ndarray:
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
        smooth = t * t * (3.0 - 2.0 * t)
        return (arr * np.float32(1.0 + 1.8 * smooth)).astype(np.float32)
    return arr


def prepareAudio16kForYourmt3(
    audio: np.ndarray,
    sampleRate: int,
    targetSr: int = 16000,
    applyQuietGain: bool = True,
) -> np.ndarray:
    sr = _requirePositiveSampleRate(sampleRate)
    tSr = _requirePositiveSampleRate(targetSr)
    y = toMonoFiniteFloat32(audio)
    if y.size == 0:
        return np.zeros(0, dtype=np.float32)
    if sr != tSr:
        import soxr

        y = soxr.resample(y, sr, tSr).astype(np.float32)
    if applyQuietGain:
        y = applySoftKneeQuietGain(y, peakCap=0.90)
    elif float(np.max(np.abs(y))) > 1.0:
        y = (y / float(np.max(np.abs(y))) * 0.90).astype(np.float32)
    return np.ascontiguousarray(y, dtype=np.float32)


def alignAudioToLeadIn(audio: np.ndarray, sampleRate: int, leadInSec: float) -> np.ndarray:
    sr = _requirePositiveSampleRate(sampleRate)
    if isinstance(leadInSec, bool) or not math.isfinite(float(leadInSec)) or float(leadInSec) < 0.0:
        raise ValueError(f"leadInSec must be finite and >= 0.0, got {leadInSec!r}")
    arr = np.asarray(audio)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if arr.size == 0 or float(leadInSec) == 0.0:
        return np.array(arr, copy=True)
    timeAxis = 1 if (arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]) else 0
    nTrim = int(round(float(leadInSec) * float(sr)))
    if nTrim <= 0:
        return np.array(arr, copy=True)
    slc = slice(-1, None) if nTrim >= arr.shape[timeAxis] else slice(nTrim, None)
    return np.array(arr[:, slc] if timeAxis == 1 else arr[slc], copy=True)


def decodeAudio(
    sourcePath: str | Path,
    sampleRate: int = 44100,
    ffmpegPath: Path | None = None,
) -> tuple[np.ndarray, int]:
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
                return _sanitizeDecodedPcm(data.mean(axis=1, dtype=np.float32), src), int(sr)
        except (sf.LibsndfileError, RuntimeError, OSError, ValueError) as exc:
            _LOGGER.debug("soundfile fallback to FFmpeg for %s: %s", src, exc)

    ffmpeg = resolveFfmpegPath(ffmpegPath)
    cmd = [
        str(ffmpeg), "-nostdin", "-v", "error", "-i", _safeFfmpegPath(src),
        "-vn", "-ac", "1", "-ar", str(targetSr), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=False, check=False, timeout=_FFMPEG_TIMEOUT_SEC)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"FFmpeg decode '{src}' timed out after {_FFMPEG_TIMEOUT_SEC:.0f}s") from exc
    if res.returncode != 0:
        errMsg = res.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg failed decoding '{src}': {errMsg}")
    if len(res.stdout) % 4 != 0:
        raise RuntimeError(f"FFmpeg produced misaligned PCM ({len(res.stdout)} bytes) for '{src}'")
    if len(res.stdout) == 0:
        _LOGGER.warning("FFmpeg decoded 0 bytes of PCM for '%s'", src)
    return _sanitizeDecodedPcm(np.frombuffer(res.stdout, dtype="<f4").copy(), src), targetSr
