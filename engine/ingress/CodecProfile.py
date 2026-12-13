from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import soundfile as sf

from engine.Config import CQTConfig, resolveFfmpegPath
from engine.ingress.FFmpegLoader import decodeAudio

CodecProfile = Literal["none", "youtube_opus128", "youtube_aac128", "social_lossy_mix"]

# 4-platform social media lossy channel bank (noisy Kraus-like channel ensemble):
#   (channel_id, container_ext, ffmpeg_encoder_args)
SOCIAL_CODEC_CHANNELS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("youtube_opus128", ".webm", ("-c:a", "libopus", "-b:a", "128k", "-vbr", "on")),
    ("youtube_aac128", ".m4a", ("-c:a", "aac", "-b:a", "128k")),
    ("tiktok_aac96", ".m4a", ("-c:a", "aac", "-b:a", "96k")),
    ("repost_mp3_128", ".mp3", ("-c:a", "libmp3lame", "-b:a", "128k")),
)


LOSSLESS_EXTENSIONS = frozenset({".wav", ".flac", ".aif", ".aiff", ".alac", ".wv"})
LOSSY_EXTENSIONS = frozenset({".m4a", ".mp4", ".webm", ".opus", ".ogg", ".mp3", ".aac", ".mkv", ".mov"})


def resolveEffectiveCodecProfile(
    sourcePath: str | Path | None,
    configuredProfile: CodecProfile = "youtube_opus128",
    audioCodec: str | None = None,
) -> CodecProfile:
    """
    F02 Container- & Codec-Aware Lossy Profile Resolver:
      - If caller explicitly disabled codec weighting ('none'), keep 'none'.
      - Lossless containers/codecs (.wav, .flac, pcm_*, flac) automatically resolve to 'none'
        so lossless recordings receive uniform 1.0 CQT weights without high-band attenuation.
      - Lossy containers/codecs (.m4a, .mp4, .webm, .opus, .mp3, .ogg, aac, opus, mp3) resolve
        to 'social_lossy_mix' so empirical cross-codec variance weights w_emp(f) are activated!
    """
    if configuredProfile == "none":
        return "none"

    cLow = (audioCodec or "").strip().lower()
    if cLow.startswith("pcm_") or cLow in {"flac", "alac", "wavpack"}:
        return "none"

    ext = Path(sourcePath).suffix.lower() if sourcePath is not None else ""
    if ext in LOSSLESS_EXTENSIONS and not any(k in cLow for k in ("aac", "opus", "mp3", "vorbis")):
        return "none"
    if ext in LOSSY_EXTENSIONS or any(k in cLow for k in ("aac", "opus", "mp3", "vorbis")):
        return "social_lossy_mix"
    return configuredProfile


def dynamicStorageKey(dynamic: str, codecProfile: CodecProfile = "none") -> str:
    """
    Partition SQLite calibration templates by codec profile without breaking schema:
      - lossless: 'mf'
      - youtube Opus 128k: 'mf@youtube_opus128'
      - youtube AAC 128k: 'mf@youtube_aac128'
      - multi-platform ensemble: 'mf@social_lossy_mix'
    """
    return dynamic if codecProfile == "none" else f"{dynamic}@{codecProfile}"


def _transcodeSingleChannel(
    src: Path,
    tmpDir: Path,
    channelId: str,
    ext: str,
    encArgs: tuple[str, ...],
    sampleRate: int,
    ffmpeg: Path,
) -> tuple[np.ndarray, int]:
    encoded = tmpDir / f"{channelId}{ext}"
    cmd = [
        str(ffmpeg),
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(src),
        "-vn",
        *encArgs,
        str(encoded),
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0 or not encoded.exists():
        err = res.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg forward codec '{channelId}' failed: {err}")
    return decodeAudio(encoded, sampleRate=sampleRate, ffmpegPath=ffmpeg)


def applyForwardCodecFile(
    srcWav: str | Path,
    codecProfile: CodecProfile,
    sampleRate: int = 44100,
    ffmpegPath: Path | None = None,
) -> tuple[np.ndarray, int]:
    """
    Apply forward lossy codec operator T(x) via FFmpeg encode -> decode so MuseScore 4
    calibration probes and dirty-slice renders match lossy platform rolloff, MDCT
    quantization, and psychoacoustic masking.
    For 'social_lossy_mix' single-file evaluation (e.g. fast dirty-slice render), uses
    representative YouTube Opus 128k; full 4-channel ensemble is run via
    `apply_social_lossy_ensemble_file`.
    """
    if codecProfile == "none":
        return decodeAudio(srcWav, sampleRate=sampleRate, ffmpegPath=ffmpegPath)

    ffmpeg = resolveFfmpegPath(ffmpegPath)
    src = Path(srcWav).resolve()

    targetChannel = "youtube_opus128" if codecProfile == "social_lossy_mix" else codecProfile
    channelSpec = next((c for c in SOCIAL_CODEC_CHANNELS if c[0] == targetChannel), None)
    if channelSpec is None:
        raise ValueError(f"Unsupported codec_profile: {codecProfile}")

    chId, ext, encArgs = channelSpec
    with tempfile.TemporaryDirectory(prefix="smm_codec_") as tmpdir:
        return _transcodeSingleChannel(
            src, Path(tmpdir), chId, ext, encArgs, sampleRate, ffmpeg
        )


def applySocialLossyEnsembleFile(
    srcWav: str | Path,
    sampleRate: int = 44100,
    ffmpegPath: Path | None = None,
) -> dict[str, np.ndarray]:
    """
    Pass a lossless MuseScore 4 calibration probe WAV through all 4 social-media lossy
    channels (YouTube Opus 128k, YouTube/IG AAC 128k, TikTok AAC 96k, Repost MP3 128k).
    Returns {channel_id: mono_float32_pcm} length-aligned to the reference WAV.
    """
    ffmpeg = resolveFfmpegPath(ffmpegPath)
    src = Path(srcWav).resolve()
    refPcm, _ = decodeAudio(src, sampleRate=sampleRate, ffmpegPath=ffmpeg)
    nRef = len(refPcm)

    outputs: dict[str, np.ndarray] = {}
    with tempfile.TemporaryDirectory(prefix="smm_social_ens_") as tmpdir:
        tmp = Path(tmpdir)
        for chId, ext, encArgs in SOCIAL_CODEC_CHANNELS:
            try:
                pcm, _ = _transcodeSingleChannel(
                    src, tmp, chId, ext, encArgs, sampleRate, ffmpeg
                )
            except RuntimeError:
                # Skip optional encoder cleanly only if missing from a minimal ffmpeg build
                continue
            if len(pcm) >= nRef:
                pcm = pcm[:nRef]
            else:
                pcm = np.pad(pcm, (0, nRef - len(pcm)), mode="constant").astype(np.float32)
            outputs[chId] = pcm

    if not outputs:
        raise RuntimeError("No FFmpeg lossy encoders succeeded for social_lossy_mix ensemble.")
    return outputs


def applyForwardCodecArray(
    audio: np.ndarray,
    codecProfile: CodecProfile,
    sampleRate: int = 44100,
    ffmpegPath: Path | None = None,
) -> np.ndarray:
    """Apply forward lossy codec operator directly to an in-memory float32 PCM waveform."""
    if codecProfile == "none" or len(audio) == 0:
        return audio.astype(np.float32, copy=False)

    with tempfile.TemporaryDirectory(prefix="smm_codec_arr_") as tmpdir:
        tmpWav = Path(tmpdir) / "in.wav"
        sf.write(str(tmpWav), audio.astype(np.float32), sampleRate)
        decoded, _ = applyForwardCodecFile(
            tmpWav,
            codecProfile=codecProfile,
            sampleRate=sampleRate,
            ffmpegPath=ffmpegPath,
        )
        n = len(audio)
        if len(decoded) >= n:
            return decoded[:n]
        return np.pad(decoded, (0, n - len(decoded)), mode="constant").astype(np.float32)


def computeCodecCqtWeights(
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile = "none",
    empiricalWeights: np.ndarray | None = None,
) -> np.ndarray:
    """
    Psychoacoustic frequency weighting vector w(f) [n_bins] for CQT residual & peeling:
      - Lossless ('none'): uniform 1.0 across all CQT bins.
      - Single lossy codec ('youtube_opus128' / 'youtube_aac128'): analytical psychoacoustic curve.
      - 'social_lossy_mix': returns empirically measured cross-codec reliability weights w_emp(f)
        when provided, blended safely with the lossy upper-band envelope.
    """
    nBins = cqtCfg.nBins
    if codecProfile == "none":
        return np.ones(nBins, dtype=np.float64)

    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    freqs = librosa.cqt_frequencies(
        n_bins=nBins, fmin=fmin, bins_per_octave=cqtCfg.binsPerOctave
    )
    weights = np.ones(nBins, dtype=np.float64)

    # Sub-bass rolloff (< 55 Hz)
    lowMask = freqs < 55.0
    if np.any(lowMask):
        t = np.clip((freqs[lowMask] - 32.0) / (55.0 - 32.0), 0.0, 1.0)
        weights[lowMask] = 0.70 + 0.30 * t

    # Upper-band smooth cosine taper (6 kHz .. 12 kHz)
    midHi = (freqs > 6000.0) & (freqs <= 12000.0)
    if np.any(midHi):
        u = (freqs[midHi] - 6000.0) / 6000.0
        weights[midHi] = 0.35 + 0.65 * 0.5 * (1.0 + np.cos(np.pi * u))

    # High-frequency codec artifact zone (> 12 kHz)
    weights[freqs > 12000.0] = 0.15

    if empiricalWeights is not None and len(empiricalWeights) == nBins:
        emp = np.clip(np.asarray(empiricalWeights, dtype=np.float64), 0.15, 1.0)
        return np.clip(emp * weights, 0.12, 1.0)

    return weights


def computeEmpiricalCodecWeights(
    channelTemplates: np.ndarray,
    cqtCfg: CQTConfig,
    gamma: float = 12.0,
) -> np.ndarray:
    """
    Compute data-driven per-bin reliability weights across M social-media lossy channels:
      channel_templates: shape [M, n_bins, K] (unit-normalized CQT templates per channel & pitch)
      w_emp(f) = 1 / (1 + gamma * rel_var(f))
    Bins stable across Opus 128k, AAC 128k, AAC 96k, and MP3 128k stay near 1.0;
    bins that fluctuate wildly across encoders (MDCT quantization / high-band smearing)
    are automatically attenuated.
    """
    if channelTemplates.ndim == 2:
        # [M, n_bins] -> [M, n_bins, 1]
        stack = channelTemplates[:, :, None].astype(np.float64)
    else:
        stack = channelTemplates.astype(np.float64)

    if stack.shape[0] < 2:
        return computeCodecCqtWeights(cqtCfg, "youtube_opus128")

    # Relative cross-codec variance per (bin, template): Var_m(W) / Mean_m(W)^2
    meanMk = np.mean(stack, axis=0)  # [n_bins, K]
    varMk = np.var(stack, axis=0)  # [n_bins, K]
    energyW = meanMk**2
    binEnergySum = np.sum(energyW, axis=1)  # [n_bins]
    maxEnergy = float(np.max(binEnergySum)) if len(binEnergySum) else 0.0
    activeMask = binEnergySum > max(1e-10, 1e-4 * maxEnergy)

    wRaw = np.full(stack.shape[1], 0.75, dtype=np.float64)
    if np.any(activeMask):
        relVarActive = np.sum(varMk[activeMask], axis=1) / (binEnergySum[activeMask] + 1e-12)
        wRaw[activeMask] = 1.0 / (1.0 + gamma * relVarActive)

    wClipped = np.clip(wRaw, 0.20, 1.0)
    # Combine safely with analytical upper-band envelope so dead high bins stay attenuated
    return computeCodecCqtWeights(cqtCfg, "youtube_opus128", empiricalWeights=wClipped)
