"""Contract tests for lean `engine.ingress.CodecProfile`."""
from __future__ import annotations

import types
from pathlib import Path

import pytest

import engine.ingress as ingress
import engine.ingress.CodecProfile as CP
from engine.ingress.CodecProfile import (
    LOSSLESS_EXTENSIONS,
    LOSSY_EXTENSIONS,
    codecBandwidthCeilingHz,
    resolveEffectiveCodecProfile,
)


def test_resolve_effective_codec_profile_lossless_lossy_and_urls() -> None:
    """Verify lossless/lossy resolution, explicit single-codec overrides, audioCodec overrides, and URLs."""
    assert resolveEffectiveCodecProfile("piece.flac", "youtube_opus128") == "none"
    assert resolveEffectiveCodecProfile("piece.wav", "youtube_opus128") == "none"
    assert resolveEffectiveCodecProfile("live_recording.m4a", "youtube_opus128") == "social_lossy_mix"
    assert resolveEffectiveCodecProfile("live_recording.m4a", "none") == "none"

    for losslessExt in (".FLAC", ".WAV", ".AIFF"):
        assert resolveEffectiveCodecProfile(Path(f"MASTER{losslessExt}"), "youtube_opus128") == "none"
    for lossyExt in (".M4A", ".MP3", ".OGG", ".WEBM", ".OPUS"):
        assert resolveEffectiveCodecProfile(Path(f"CLIP{lossyExt}"), "youtube_opus128") == "social_lossy_mix"

    for path, prof in (("clip.m4a", "youtube_aac128"), ("clip.m4a", "tiktok_aac96"), ("clip.mp3", "repost_mp3_128")):
        assert resolveEffectiveCodecProfile(path, prof) == prof

    assert resolveEffectiveCodecProfile("master.m4a", "youtube_opus128", audioCodec="alac") == "none"
    assert resolveEffectiveCodecProfile("voice.wav", "youtube_opus128", audioCodec="adpcm_ima_wav") == "social_lossy_mix"
    assert resolveEffectiveCodecProfile("https://cdn.example/audio.MP3?v=1", "youtube_opus128") == "social_lossy_mix"

    with pytest.raises(ValueError):
        resolveEffectiveCodecProfile("clip.mp3", "invalid_codec")  # type: ignore[arg-type]


def test_codec_bandwidth_ceilings_and_extension_tables() -> None:
    """Verify ordered bandwidth ceilings, Nyquist clamp, and extension sets."""
    assert codecBandwidthCeilingHz("none", 44100) == pytest.approx(22050.0)
    assert codecBandwidthCeilingHz("youtube_opus128", 44100) == pytest.approx(15000.0)
    assert codecBandwidthCeilingHz("youtube_aac128", 44100) == pytest.approx(14000.0)
    assert codecBandwidthCeilingHz("social_lossy_mix", 44100) == pytest.approx(13500.0)
    assert codecBandwidthCeilingHz("repost_mp3_128", 44100) == pytest.approx(12800.0)
    assert codecBandwidthCeilingHz("tiktok_aac96", 44100) == pytest.approx(11500.0)
    assert codecBandwidthCeilingHz("youtube_opus128", 16000) == pytest.approx(8000.0)

    assert ".wav" in LOSSLESS_EXTENSIONS and ".flac" in LOSSLESS_EXTENSIONS
    assert ".m4a" in LOSSY_EXTENSIONS and ".mp3" in LOSSY_EXTENSIONS
    assert LOSSLESS_EXTENSIONS.isdisjoint(LOSSY_EXTENSIONS)


def test_ingress_exports_and_no_module_shadowing() -> None:
    """engine.ingress.CodecProfile must resolve to a module and engine.ingress exports lean symbols."""
    assert isinstance(CP, types.ModuleType)
    assert callable(CP.resolveEffectiveCodecProfile)
    assert "CodecProfile" not in ingress.__all__
    required = {
        "CodecProfileName",
        "LOSSLESS_EXTENSIONS",
        "LOSSY_EXTENSIONS",
        "codecBandwidthCeilingHz",
        "resolveEffectiveCodecProfile",
        "detectAudioLeadInSec",
        "alignAudioToLeadIn",
    }
    assert required <= set(ingress.__all__)
    for name in required:
        assert hasattr(ingress, name)
