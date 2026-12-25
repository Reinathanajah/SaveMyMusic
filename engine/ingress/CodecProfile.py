from __future__ import annotations

import logging
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import soundfile as sf

from engine.Config import CQTConfig, resolveFfmpegPath
from engine.ingress.FFmpegLoader import decodeAudio

logger = logging.getLogger(__name__)

CodecProfile = Literal[
    "none",
    "youtube_opus128",
    "youtube_aac128",
    "tiktok_aac96",
    "repost_mp3_128",
    "social_lossy_mix",
]

_VALID_CODEC_PROFILES: frozenset[str] = frozenset(
    {
        "none",
        "youtube_opus128",
        "youtube_aac128",
        "tiktok_aac96",
        "repost_mp3_128",
        "social_lossy_mix",
    }
)
_EXPLICIT_SINGLE_CODECS: frozenset[str] = frozenset(
    {"youtube_aac128", "tiktok_aac96", "repost_mp3_128"}
)
_LOSSLESS_CODECS: frozenset[str] = frozenset({"flac", "alac", "wavpack"})
_LOSSY_CODEC_HINTS: tuple[str, ...] = (
    "aac",
    "opus",
    "mp3",
    "vorbis",
    "adpcm",
    "ac3",
    "eac3",
    "wma",
    "speex",
    "mp2",
)
DEFAULT_CODEC_TIMEOUT_SEC: float = 120.0
MIN_CODEC_WEIGHT: float = 0.12

# Per-codec analytical raised-cosine parameters: (cornerHz, ceilingHz, hfFloor, subBassFloor)
_CODEC_CURVE_PARAMS: dict[str, tuple[float, float, float, float]] = {
    "youtube_opus128": (5500.0, 15000.0, 0.24, 0.74),
    "youtube_aac128": (5200.0, 14000.0, 0.18, 0.70),
    "social_lossy_mix": (5000.0, 13500.0, 0.16, 0.68),
    "repost_mp3_128": (4600.0, 12800.0, 0.14, 0.66),
    "tiktok_aac96": (4200.0, 11500.0, 0.12, 0.62),
}


def codecBandwidthCeilingHz(codecProfile: str, sampleRate: int = 44100) -> float:
    """Return canonical upper acoustic bandwidth ceiling (Hz) for `codecProfile` bounded by Nyquist."""
    nyquistHz = 0.5 * float(sampleRate)
    if codecProfile == "none":
        return nyquistHz
    ceilingHz = _CODEC_CURVE_PARAMS.get(codecProfile, (2350.0, 13500.0, 0.16, 0.68))[1]
    return min(nyquistHz, float(ceilingHz))

# 4-platform social media lossy channel bank (noisy Kraus-like channel ensemble):
#   (channel_id, container_ext, ffmpeg_encoder_args)
SOCIAL_CODEC_CHANNELS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("youtube_opus128", ".webm", ("-c:a", "libopus", "-b:a", "128k", "-vbr", "on")),
    ("youtube_aac128", ".m4a", ("-c:a", "aac", "-b:a", "128k")),
    ("tiktok_aac96", ".m4a", ("-c:a", "aac", "-b:a", "96k")),
    ("repost_mp3_128", ".mp3", ("-c:a", "libmp3lame", "-b:a", "128k")),
)


LOSSLESS_EXTENSIONS = frozenset({".wav", ".flac", ".aif", ".aiff", ".alac", ".wv"})
LOSSY_EXTENSIONS = frozenset(
    {
        ".m4a",
        ".mp4",
        ".webm",
        ".opus",
        ".ogg",
        ".oga",
        ".mp3",
        ".mp2",
        ".aac",
        ".mkv",
        ".mov",
        ".wma",
        ".m4b",
        ".flv",
        ".ts",
        ".3gp",
        ".amr",
    }
)


def _extractCleanSuffix(sourcePath: str | Path | None) -> str:
    if sourcePath is None:
        return ""
    raw = str(sourcePath).strip()
    if not raw:
        return ""
    clean = raw.split("?", 1)[0].split("#", 1)[0]
    return Path(clean).suffix.lower()


def resolveEffectiveCodecProfile(
    sourcePath: str | Path | None,
    configuredProfile: CodecProfile = "youtube_opus128",
    audioCodec: str | None = None,
) -> CodecProfile:
    """
    F02 Container- & Codec-Aware Lossy Profile Resolver:
      - If caller explicitly disabled codec weighting ('none'), keep 'none'.
      - Lossless containers/codecs (.wav, .flac, .aif, .aiff, pcm_*, flac, alac, wavpack)
        resolve to 'none' unless a lossy audioCodec is explicitly present inside the container.
      - Lossy containers/codecs (.m4a, .mp4, .webm, .opus, .mp3, .ogg, ...) resolve to
        'social_lossy_mix' for default 'youtube_opus128'/'social_lossy_mix', while honoring
        explicit single-codec profiles ('youtube_aac128', 'tiktok_aac96', 'repost_mp3_128').
    """
    if configuredProfile not in _VALID_CODEC_PROFILES:
        raise ValueError(
            f"Unsupported configuredProfile={configuredProfile!r}; expected one of {sorted(_VALID_CODEC_PROFILES)}"
        )
    if configuredProfile == "none":
        return "none"

    cLow = (audioCodec or "").strip().lower()
    if cLow.startswith("pcm_") or cLow in _LOSSLESS_CODECS:
        return "none"

    ext = _extractCleanSuffix(sourcePath)
    hasLossyCodec = any(k in cLow for k in _LOSSY_CODEC_HINTS)
    if ext in LOSSLESS_EXTENSIONS and not hasLossyCodec:
        return "none"
    if ext in LOSSY_EXTENSIONS or hasLossyCodec:
        if configuredProfile in _EXPLICIT_SINGLE_CODECS:
            return configuredProfile
        return "social_lossy_mix"
    return configuredProfile


def dynamicStorageKey(dynamic: str, codecProfile: CodecProfile = "none") -> str:
    """
    Idempotently partition SQLite calibration templates by codec profile without breaking schema:
      - lossless: 'mf'
      - youtube Opus 128k: 'mf@youtube_opus128'
      - youtube AAC 128k: 'mf@youtube_aac128'
      - multi-platform ensemble: 'mf@social_lossy_mix'
    """
    base = dynamic.strip() if isinstance(dynamic, str) else ""
    if not base:
        raise ValueError("dynamic must be a non-empty string")
    if codecProfile not in _VALID_CODEC_PROFILES:
        raise ValueError(
            f"Unsupported codecProfile={codecProfile!r}; expected one of {sorted(_VALID_CODEC_PROFILES)}"
        )
    if "@" in base:
        parts = base.split("@")
        head = parts[0].strip()
        if not head:
            raise ValueError(f"dynamic base must be non-empty in {dynamic!r}")
        for suffix in (p.strip() for p in parts[1:]):
            if suffix not in _VALID_CODEC_PROFILES:
                raise ValueError(f"Unknown codec suffix {suffix!r} in dynamic key {dynamic!r}")
        base = head
    return base if codecProfile == "none" else f"{base}@{codecProfile}"


def _transcodeSingleChannel(
    src: Path,
    tmpDir: Path,
    channelId: str,
    ext: str,
    encArgs: tuple[str, ...],
    sampleRate: int,
    ffmpeg: Path,
    timeoutSec: float = DEFAULT_CODEC_TIMEOUT_SEC,
) -> tuple[np.ndarray, int]:
    if int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if not math.isfinite(timeoutSec) or timeoutSec <= 0.0:
        raise ValueError(f"timeoutSec must be finite and > 0, got {timeoutSec}")

    srcPath = Path(src).resolve()
    if not srcPath.is_file():
        raise FileNotFoundError(f"Source audio not found: {srcPath}")

    encoded = (Path(tmpDir).resolve() / f"{channelId}{ext}").resolve()
    cmd = [
        str(ffmpeg),
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(srcPath),
        "-vn",
        "-ac",
        "1",
        *encArgs,
        str(encoded),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, check=False, timeout=timeoutSec)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"FFmpeg forward codec '{channelId}' timed out after {timeoutSec:.1f}s"
        ) from exc
    if res.returncode != 0 or not encoded.is_file() or encoded.stat().st_size <= 0:
        err = res.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg forward codec '{channelId}' failed or produced empty output: {err}")
    return decodeAudio(encoded, sampleRate=sampleRate, ffmpegPath=ffmpeg)


def _validateTimeoutSec(timeoutSec: float) -> float:
    val = float(timeoutSec)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"timeoutSec must be finite and > 0, got {timeoutSec}")
    return val


def applyForwardCodecFile(
    srcWav: str | Path,
    codecProfile: CodecProfile,
    sampleRate: int = 44100,
    ffmpegPath: Path | None = None,
    timeoutSec: float = DEFAULT_CODEC_TIMEOUT_SEC,
) -> tuple[np.ndarray, int]:
    """
    Apply forward lossy codec operator T(x) via FFmpeg encode -> decode so MuseScore 4
    calibration probes and dirty-slice renders match lossy platform rolloff, MDCT
    quantization, and psychoacoustic masking.
    For 'social_lossy_mix' single-file evaluation (e.g. fast dirty-slice render), uses
    representative YouTube Opus 128k; full 4-channel ensemble is run via
    `applySocialLossyEnsembleFile`.
    """
    if codecProfile not in _VALID_CODEC_PROFILES:
        raise ValueError(f"Unsupported codecProfile: {codecProfile!r}")
    if int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    _validateTimeoutSec(timeoutSec)
    if codecProfile == "none":
        return decodeAudio(srcWav, sampleRate=sampleRate, ffmpegPath=ffmpegPath)

    ffmpeg = resolveFfmpegPath(ffmpegPath)
    src = Path(srcWav).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source audio not found: {src}")

    targetChannel = "youtube_opus128" if codecProfile == "social_lossy_mix" else codecProfile
    channelSpec = next((c for c in SOCIAL_CODEC_CHANNELS if c[0] == targetChannel), None)
    if channelSpec is None:
        raise ValueError(f"Unsupported codecProfile: {codecProfile!r}")

    chId, ext, encArgs = channelSpec
    with tempfile.TemporaryDirectory(prefix="smm_codec_") as tmpdir:
        return _transcodeSingleChannel(
            src, Path(tmpdir), chId, ext, encArgs, sampleRate, ffmpeg, timeoutSec=timeoutSec
        )


def applySocialLossyEnsembleFile(
    srcWav: str | Path,
    sampleRate: int = 44100,
    ffmpegPath: Path | None = None,
    timeoutSec: float = DEFAULT_CODEC_TIMEOUT_SEC,
) -> dict[str, np.ndarray]:
    """
    Pass a lossless MuseScore 4 calibration probe WAV through all 4 social-media lossy
    channels (YouTube Opus 128k, YouTube/IG AAC 128k, TikTok AAC 96k, Repost MP3 128k).
    Returns {channelId: monoFloat32Pcm} length-aligned to the reference WAV.
    Raises RuntimeError if fewer than 2 channels succeed.
    """
    if int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    _validateTimeoutSec(timeoutSec)
    ffmpeg = resolveFfmpegPath(ffmpegPath)
    src = Path(srcWav).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source audio not found: {src}")

    refPcm, _ = decodeAudio(src, sampleRate=sampleRate, ffmpegPath=ffmpeg)
    nRef = len(refPcm)

    outputs: dict[str, np.ndarray] = {}
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="smm_social_ens_") as tmpdir:
        tmp = Path(tmpdir)
        for chId, ext, encArgs in SOCIAL_CODEC_CHANNELS:
            try:
                pcm, _ = _transcodeSingleChannel(
                    src, tmp, chId, ext, encArgs, sampleRate, ffmpeg, timeoutSec=timeoutSec
                )
            except RuntimeError as exc:
                logger.warning("Skipping failed social codec channel '%s': %s", chId, exc)
                errors.append(f"{chId}: {exc}")
                continue
            if len(pcm) >= nRef:
                pcm = pcm[:nRef]
            else:
                pcm = np.pad(pcm, (0, nRef - len(pcm)), mode="constant").astype(np.float32)
            outputs[chId] = pcm

    if len(outputs) < 2:
        detail = "; ".join(errors) if errors else "insufficient successful encoders"
        raise RuntimeError(
            f"social_lossy_mix ensemble requires >= 2 successful channels, got "
            f"{len(outputs)}/{len(SOCIAL_CODEC_CHANNELS)}: {detail}"
        )
    return outputs


def applyForwardCodecArray(
    audio: np.ndarray,
    codecProfile: CodecProfile,
    sampleRate: int = 44100,
    ffmpegPath: Path | None = None,
    timeoutSec: float = DEFAULT_CODEC_TIMEOUT_SEC,
) -> np.ndarray:
    """Apply forward lossy codec operator directly to an in-memory float32 PCM waveform."""
    if codecProfile not in _VALID_CODEC_PROFILES:
        raise ValueError(f"Unsupported codecProfile: {codecProfile!r}")
    if int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    _validateTimeoutSec(timeoutSec)

    arr = np.asarray(audio, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("audio contains NaN or Inf values")
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)

    if arr.ndim == 1:
        mono = arr
    elif arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            mono = np.mean(arr, axis=0, dtype=np.float32)
        else:
            mono = np.mean(arr, axis=1, dtype=np.float32)
    else:
        raise ValueError(f"audio must be 1D mono or 2D stereo, got {arr.ndim}D")

    if codecProfile == "none":
        return mono.astype(np.float32, copy=True)

    with tempfile.TemporaryDirectory(prefix="smm_codec_arr_") as tmpdir:
        tmpWav = Path(tmpdir) / "in.wav"
        sf.write(str(tmpWav), mono, sampleRate, subtype="FLOAT")
        decoded, _ = applyForwardCodecFile(
            tmpWav,
            codecProfile=codecProfile,
            sampleRate=sampleRate,
            ffmpegPath=ffmpegPath,
            timeoutSec=timeoutSec,
        )
        n = len(mono)
        if len(decoded) >= n:
            return decoded[:n]
        return np.pad(decoded, (0, n - len(decoded)), mode="constant").astype(np.float32)


def _validateCqtCfgForCodec(cqtCfg: CQTConfig) -> int:
    if int(cqtCfg.sampleRate) <= 0:
        raise ValueError(f"cqtCfg.sampleRate must be > 0, got {cqtCfg.sampleRate}")
    nBins = int(cqtCfg.nBins)
    if nBins <= 0:
        raise ValueError(f"cqtCfg.nBins must be > 0, got {nBins}")
    return nBins


def _validateEmpiricalWeights(empiricalWeights: np.ndarray, nBins: int) -> np.ndarray:
    empArr = np.asarray(empiricalWeights, dtype=np.float64)
    if empArr.ndim != 1 or empArr.shape[0] != nBins:
        raise ValueError(f"empiricalWeights must have shape ({nBins},), got {empArr.shape}")
    if not np.all(np.isfinite(empArr)):
        raise ValueError("empiricalWeights contains NaN or Inf values")
    return np.clip(empArr, MIN_CODEC_WEIGHT, 1.0)


def computeCodecCqtWeights(
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile = "none",
    empiricalWeights: np.ndarray | None = None,
) -> np.ndarray:
    """
    Psychoacoustic frequency weighting vector w(f) [n_bins] in [MIN_CODEC_WEIGHT=0.12, 1.0]:
      - Lossless ('none'): uniform 1.0 across all CQT bins (still validates empiricalWeights if given).
      - Lossy profiles: parameterized per-codec sub-bass + C1 log-frequency raised-cosine rolloff.
      - When pure empiricalWeights from computeEmpiricalCodecWeights are provided, combines them
        linearly once with the analytical envelope (no analytical^2 double-application).
    """
    nBins = _validateCqtCfgForCodec(cqtCfg)
    if codecProfile not in _VALID_CODEC_PROFILES:
        raise ValueError(
            f"Unsupported codecProfile={codecProfile!r}; expected one of {sorted(_VALID_CODEC_PROFILES)}"
        )
    emp = _validateEmpiricalWeights(empiricalWeights, nBins) if empiricalWeights is not None else None
    if codecProfile == "none":
        return np.ones(nBins, dtype=np.float64)

    cornerHz, ceilHz, hfFloor, subFloor = _CODEC_CURVE_PARAMS[codecProfile]
    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    freqs = librosa.cqt_frequencies(n_bins=nBins, fmin=fmin, bins_per_octave=cqtCfg.binsPerOctave)
    weights = np.ones(nBins, dtype=np.float64)

    lowMask = freqs < 55.0
    if np.any(lowMask):
        t = np.clip((freqs[lowMask] - 32.0) / (55.0 - 32.0), 0.0, 1.0)
        weights[lowMask] = subFloor + (1.0 - subFloor) * t

    hiMask = freqs > cornerHz
    if np.any(hiMask):
        u = np.clip(np.log2(freqs[hiMask] / cornerHz) / math.log2(ceilHz / cornerHz), 0.0, 1.0)
        weights[hiMask] = hfFloor + (1.0 - hfFloor) * 0.5 * (1.0 + np.cos(np.pi * u))

    if emp is not None:
        return np.clip(emp * weights, MIN_CODEC_WEIGHT, 1.0)
    return np.clip(weights, MIN_CODEC_WEIGHT, 1.0)


def computeEmpiricalCodecWeights(
    channelTemplates: np.ndarray,
    cqtCfg: CQTConfig,
    gamma: float = 12.0,
) -> np.ndarray:
    """
    Compute pure data-driven per-bin reliability weights across M >= 1 social-media lossy channels:
      channelTemplates: non-negative finite shape [M, n_bins] or [M, n_bins, K]
      rel_var(f) = sum_k Var_m(W_{f,k}, ddof=1) / sum_k Mean_m(W_{f,k})^2
      w_emp(f) = clip(1 / (1 + gamma * rel_var(f)), MIN_CODEC_WEIGHT, 1.0)
    """
    nBins = _validateCqtCfgForCodec(cqtCfg)
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"gamma must be finite and > 0, got {gamma}")

    arr = np.asarray(channelTemplates, dtype=np.float64)
    if arr.ndim == 2:
        stack = arr[:, :, None]
    elif arr.ndim == 3:
        stack = arr
    else:
        raise ValueError(f"channelTemplates must be 2D [M, F] or 3D [M, F, K], got {arr.ndim}D")

    if stack.shape[0] < 1:
        raise ValueError(f"channelTemplates M dimension must be >= 1, got {stack.shape[0]}")
    if stack.shape[1] != nBins:
        raise ValueError(
            f"channelTemplates bin axis mismatch: expected {nBins}, got {stack.shape[1]}"
        )
    if stack.shape[2] == 0:
        raise ValueError("channelTemplates K dimension must be > 0")
    if not np.all(np.isfinite(stack)):
        raise ValueError("channelTemplates contains NaN or Inf values")
    if np.any(stack < 0.0):
        raise ValueError("channelTemplates must be non-negative CQT magnitudes")

    if stack.shape[0] < 2:
        return np.ones(nBins, dtype=np.float64)

    meanMk = np.mean(stack, axis=0)  # [n_bins, K]
    varMk = np.var(stack, axis=0, ddof=1)  # [n_bins, K] unbiased sample variance
    binEnergySum = np.sum(meanMk**2, axis=1)  # [n_bins]
    maxEnergy = float(np.max(binEnergySum)) if binEnergySum.size else 0.0
    activeMask = binEnergySum > max(1e-10, 1e-4 * maxEnergy)

    wRaw = np.full(nBins, 0.75, dtype=np.float64)
    if np.any(activeMask):
        relVarActive = np.sum(varMk[activeMask], axis=1) / (binEnergySum[activeMask] + 1e-12)
        wRaw[activeMask] = 1.0 / (1.0 + float(gamma) * relVarActive)

    return np.clip(wRaw, MIN_CODEC_WEIGHT, 1.0)
