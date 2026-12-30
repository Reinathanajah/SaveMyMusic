"""Lossy/lossless audio codec profile resolution and bandwidth ceilings."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

CodecProfile = Literal[
    "none",
    "youtube_opus128",
    "youtube_aac128",
    "tiktok_aac96",
    "repost_mp3_128",
    "social_lossy_mix",
]

_VALID_CODEC_PROFILES: frozenset[str] = frozenset({
    "none",
    "youtube_opus128",
    "youtube_aac128",
    "tiktok_aac96",
    "repost_mp3_128",
    "social_lossy_mix",
})
_EXPLICIT_SINGLE_CODECS: frozenset[str] = frozenset({
    "youtube_aac128",
    "tiktok_aac96",
    "repost_mp3_128",
})
_LOSSLESS_CODECS: frozenset[str] = frozenset({"flac", "alac", "wavpack"})
_LOSSY_CODEC_HINTS: tuple[str, ...] = (
    "aac", "opus", "mp3", "vorbis", "adpcm", "ac3", "eac3", "wma", "speex", "mp2",
)

_CODEC_CEILING_HZ: dict[str, float] = {
    "youtube_opus128": 15000.0,
    "youtube_aac128": 14000.0,
    "social_lossy_mix": 13500.0,
    "repost_mp3_128": 12800.0,
    "tiktok_aac96": 11500.0,
}

LOSSLESS_EXTENSIONS: frozenset[str] = frozenset({
    ".wav", ".flac", ".aif", ".aiff", ".alac", ".wv",
})
LOSSY_EXTENSIONS: frozenset[str] = frozenset({
    ".m4a", ".mp4", ".webm", ".opus", ".ogg", ".oga", ".mp3", ".mp2",
    ".aac", ".mkv", ".mov", ".wma", ".m4b", ".flv", ".ts", ".3gp", ".amr",
})


def codecBandwidthCeilingHz(codecProfile: str, sampleRate: int = 44100) -> float:
    nyquistHz = 0.5 * float(sampleRate)
    if codecProfile == "none":
        return nyquistHz
    ceilingHz = _CODEC_CEILING_HZ.get(codecProfile, 13500.0)
    return min(nyquistHz, float(ceilingHz))


def resolveEffectiveCodecProfile(
    sourcePath: str | Path | None,
    configuredProfile: CodecProfile = "youtube_opus128",
    audioCodec: str | None = None,
) -> CodecProfile:
    if configuredProfile not in _VALID_CODEC_PROFILES:
        raise ValueError(f"Unsupported configuredProfile={configuredProfile!r}")
    if configuredProfile == "none":
        return "none"
    cLow = (audioCodec or "").strip().lower()
    if cLow.startswith("pcm_") or cLow in _LOSSLESS_CODECS:
        return "none"
    ext = ""
    if sourcePath:
        cleaned = str(sourcePath).split("?", 1)[0].split("#", 1)[0]
        ext = Path(cleaned).suffix.lower()
    hasLossy = any(hint in cLow for hint in _LOSSY_CODEC_HINTS)
    if ext in LOSSLESS_EXTENSIONS and not hasLossy:
        return "none"
    if ext in LOSSY_EXTENSIONS or hasLossy:
        return configuredProfile if configuredProfile in _EXPLICIT_SINGLE_CODECS else "social_lossy_mix"
    return configuredProfile


__all__ = [
    "CodecProfile",
    "LOSSLESS_EXTENSIONS",
    "LOSSY_EXTENSIONS",
    "codecBandwidthCeilingHz",
    "resolveEffectiveCodecProfile",
]
