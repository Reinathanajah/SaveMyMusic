"""FX21 contract tests for engine/ingress/FFmpegLoader.py (Audit #74)."""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

import engine.ingress.FFmpegLoader as fl


def _fakeCompleted(returncode: int = 0, stdout: str | bytes = "", stderr: str | bytes = "") -> SimpleNamespace:
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def test_fx21_1_probe_audio_handles_na_fields_and_validates_positive(tmp_path: Path) -> None:
    """FX21.1: ffprobe 'N/A' duration/bit_rate (WebM/Opus/MKV) does not crash; <=0 duration/sr fails loud."""
    webm = tmp_path / "concert.webm"
    webm.write_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 32)

    # Case 1: stream duration='N/A' & bit_rate='N/A', format has valid duration & bit_rate
    payloadFallback = {
        "streams": [
            {
                "codec_type": "audio",
                "codec_name": "opus",
                "sample_rate": "48000",
                "channels": 2,
                "duration": "N/A",
                "bit_rate": "N/A",
            }
        ],
        "format": {"duration": "12.500", "bit_rate": "128000"},
    }
    with (
        patch("engine.ingress.FFmpegLoader.resolveFfprobePath", return_value=Path("ffprobe")),
        patch(
            "engine.ingress.FFmpegLoader.subprocess.run",
            return_value=_fakeCompleted(0, json.dumps(payloadFallback), ""),
        ),
    ):
        meta = fl.probeAudio(webm)
    assert meta.durationSec == pytest.approx(12.5)
    assert meta.sampleRate == 48000
    assert meta.channels == 2
    assert meta.codec == "opus"
    assert meta.bitRate == 128000

    # Case 2: BOTH stream & format bit_rate='N/A' -> bitRate=None (must not crash)
    payloadNoBr = {
        "streams": [
            {
                "codec_type": "audio",
                "codec_name": "vorbis",
                "sample_rate": "44100",
                "channels": 2,
                "duration": "N/A",
                "bit_rate": "N/A",
            }
        ],
        "format": {"duration": "8.25", "bit_rate": "N/A"},
    }
    with (
        patch("engine.ingress.FFmpegLoader.resolveFfprobePath", return_value=Path("ffprobe")),
        patch(
            "engine.ingress.FFmpegLoader.subprocess.run",
            return_value=_fakeCompleted(0, json.dumps(payloadNoBr), ""),
        ),
    ):
        meta2 = fl.probeAudio(webm)
    assert meta2.durationSec == pytest.approx(8.25)
    assert meta2.bitRate is None

    # Case 3: duration <= 0 or sample_rate <= 0 or no audio streams -> fail-loud ValueError
    for badPayload in (
        {
            "streams": [{"codec_type": "audio", "codec_name": "opus", "sample_rate": "48000", "channels": 2, "duration": "0.0"}],
            "format": {"duration": "0.0"},
        },
        {
            "streams": [{"codec_type": "audio", "codec_name": "opus", "sample_rate": "0", "channels": 2, "duration": "5.0"}],
            "format": {"duration": "5.0"},
        },
        {
            "streams": [{"codec_type": "video", "codec_name": "h264"}],
            "format": {"duration": "5.0"},
        },
    ):
        with (
            patch("engine.ingress.FFmpegLoader.resolveFfprobePath", return_value=Path("ffprobe")),
            patch(
                "engine.ingress.FFmpegLoader.subprocess.run",
                return_value=_fakeCompleted(0, json.dumps(badPayload), ""),
            ),
        ):
            with pytest.raises(ValueError):
                fl.probeAudio(webm)


def test_fx21_2a_subprocess_timeouts_and_flag_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FX21.2a: timeout= on all 3 subprocess.run and resolved anti-'-' paths."""
    monkeypatch.chdir(tmp_path)
    dashFile = Path("-evil_audio.mp4")
    dashFile.write_bytes(b"\x00" * 64)

    recordedCalls: list[tuple[list[str], dict]] = []

    def _fakeRun(cmd, **kwargs):
        recordedCalls.append((list(cmd), dict(kwargs)))
        if "ffprobe" in str(cmd[0]).lower():
            payload = {
                "streams": [{"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "channels": 1, "duration": "3.0"}],
                "format": {"duration": "3.0"},
            }
            return _fakeCompleted(0, json.dumps(payload), "")
        if "pipe:1" in cmd:
            pcm = np.zeros(1024, dtype="<f4").tobytes()
            return _fakeCompleted(0, pcm, b"")
        Path(cmd[-1]).write_bytes(b"RIFF" + b"\x00" * 64)
        return _fakeCompleted(0, b"", b"")

    with (
        patch("engine.ingress.FFmpegLoader.resolveFfprobePath", return_value=Path("ffprobe")),
        patch("engine.ingress.FFmpegLoader.resolveFfmpegPath", return_value=Path("ffmpeg")),
        patch("engine.ingress.FFmpegLoader.subprocess.run", side_effect=_fakeRun),
    ):
        fl.probeAudio(dashFile)
        fl.decodeAudio(dashFile, sampleRate=44100)
        fl.exportSlice(dashFile, Path("-out_slice.wav"), startSec=0.2, endSec=1.0, sampleRate=44100)

    assert len(recordedCalls) == 3
    for cmd, kwargs in recordedCalls:
        assert "timeout" in kwargs and kwargs["timeout"] is not None and float(kwargs["timeout"]) > 0.0, (
            f"Missing positive timeout= in subprocess.run for {cmd[0]}: {kwargs}"
        )
        assert not any(str(arg).startswith("-evil") or str(arg).startswith("-out") for arg in cmd), (
            f"Unresolved '-' filename leaked as CLI flag: {cmd}"
        )


def test_fx21_2b_export_slice_validation_no_orphan_dir(tmp_path: Path) -> None:
    """FX21.2b: exportSlice missing src / start<0 / end<=start / NaN must fail BEFORE mkdir (no orphan dir!)."""
    dashFile = tmp_path / "src.mp4"
    dashFile.write_bytes(b"\x00" * 64)
    orphanDir = tmp_path / "never_created_orphan"
    with pytest.raises(FileNotFoundError):
        fl.exportSlice(tmp_path / "does_not_exist.wav", orphanDir / "x.wav", startSec=0.0, endSec=1.0)
    assert not orphanDir.exists(), "exportSlice created orphan directory for missing source!"

    for badStart, badEnd in (
        (-0.5, 1.0), (1.0, 1.0), (2.0, 1.0),
        (float("nan"), 1.0), (0.0, float("nan")), (0.0, float("inf")),
    ):
        with pytest.raises(ValueError):
            fl.exportSlice(dashFile, orphanDir / "x.wav", startSec=badStart, endSec=badEnd)
        assert not orphanDir.exists(), f"exportSlice created orphan dir for ({badStart}, {badEnd})!"


def test_fx21_3a_align_audio_copy_semantics() -> None:
    """FX21.3a (R5-13 split): alignAudioToLeadIn returns independent copy and rejects NaN."""
    srcArr = np.linspace(-0.5, 0.5, 2000, dtype=np.float32)

    outZero = fl.alignAudioToLeadIn(srcArr, sampleRate=1000, leadInSec=0.0)
    assert not np.shares_memory(outZero, srcArr), "alignAudioToLeadIn(leadIn=0) returned aliased view"
    outZero[0] = 99.0
    assert srcArr[0] != 99.0

    outTrim = fl.alignAudioToLeadIn(srcArr, sampleRate=1000, leadInSec=0.5)
    assert not np.shares_memory(outTrim, srcArr), "alignAudioToLeadIn(leadIn>0) returned aliased view"
    outTrim[0] = -88.0
    assert srcArr[500] != -88.0

    with pytest.raises(ValueError):
        fl.alignAudioToLeadIn(srcArr, sampleRate=1000, leadInSec=float("nan"))


def test_fx21_3b_soundfile_ffmpeg_consistency_and_misaligned_bytes(tmp_path: Path) -> None:
    """FX21.3b (R5-13 split): decodeAudio clips [-1,1], supports .ogg/.aiff fast-path, guards misaligned bytes."""
    sr = 44100
    t = np.arange(sr // 4, dtype=np.float32) / float(sr)
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    oggPath = tmp_path / "tone.ogg"
    aiffPath = tmp_path / "tone.aiff"
    sf.write(str(oggPath), tone, sr, format="OGG", subtype="VORBIS")
    sf.write(str(aiffPath), tone, sr, format="AIFF", subtype="PCM_16")

    with patch("engine.ingress.FFmpegLoader.resolveFfmpegPath", side_effect=AssertionError("Should use soundfile fast-path")):
        for path in (oggPath, aiffPath):
            yDec, srDec = fl.decodeAudio(path, sampleRate=sr)
            assert srDec == sr and yDec.dtype == np.float32 and yDec.size > 0

    hotWav = tmp_path / "hot_float.wav"
    hotTone = np.array([0.0, 1.8, -1.6, 0.5], dtype=np.float32)
    sf.write(str(hotWav), hotTone, sr, subtype="FLOAT")
    yHot, _ = fl.decodeAudio(hotWav, sampleRate=sr)
    assert -1.0 <= float(np.min(yHot)) and float(np.max(yHot)) <= 1.0

    fakeMp3 = tmp_path / "hot.mp3"
    fakeMp3.write_bytes(b"\x00" * 16)
    with (
        patch("engine.ingress.FFmpegLoader.resolveFfmpegPath", return_value=Path("ffmpeg")),
        patch("engine.ingress.FFmpegLoader.subprocess.run", return_value=_fakeCompleted(0, hotTone.astype("<f4").tobytes(), b"")),
    ):
        yFf, _ = fl.decodeAudio(fakeMp3, sampleRate=sr)
    assert np.allclose(yHot, yFf)

    with (
        patch("engine.ingress.FFmpegLoader.resolveFfmpegPath", return_value=Path("ffmpeg")),
        patch("engine.ingress.FFmpegLoader.subprocess.run", return_value=_fakeCompleted(0, b"\x00\x01\x02", b"")),
    ):
        with pytest.raises(RuntimeError, match="byte"):
            fl.decodeAudio(fakeMp3, sampleRate=sr)


def test_fx22_1_ppp_intro_bass_55hz_pizzicato_and_unpoisoned_init_slice() -> None:
    """FX22.1: Preserve ppp (-42 dBFS) before ff (-8 dBFS), bass A1 55 Hz, 25ms pizzicato, and t<1.5s soft intro."""
    sr = 44100

    # (a) ppp (-42 dBFS) intro at t=2.0s followed by ff (-8 dBFS) climax at t=6.0s
    nTotal = sr * 8
    t = np.arange(nTotal, dtype=np.float64) / float(sr)
    sigPpp = np.zeros(nTotal, dtype=np.float64)
    aPpp = (10.0 ** (-42.0 / 20.0)) * np.sqrt(2.0)
    aFf = (10.0 ** (-8.0 / 20.0)) * np.sqrt(2.0)
    i2, i6 = sr * 2, sr * 6
    sigPpp[i2:i6] = aPpp * np.sin(2.0 * np.pi * 440.0 * t[: i6 - i2])
    sigPpp[i6:] = aFf * np.sin(2.0 * np.pi * 440.0 * t[: nTotal - i6])
    liPpp = fl.detectAudioLeadInSec(sigPpp.astype(np.float32), sr)
    assert abs(liPpp - 2.0) <= 0.025, f"ppp intro chopped off: got {liPpp:.4f}s (expected ~2.000s)"

    # (b) Bass note A1 (55 Hz, -20 dBFS) at t=0.500s must NOT be killed by 80 Hz HPF
    nBass = sr * 3
    sigBass = np.zeros(nBass, dtype=np.float64)
    aBass = (10.0 ** (-20.0 / 20.0)) * np.sqrt(2.0)
    i05 = int(round(0.500 * sr))
    sigBass[i05:] = aBass * np.sin(2.0 * np.pi * 55.0 * np.arange(nBass - i05) / float(sr))
    liBass = fl.detectAudioLeadInSec(sigBass.astype(np.float32), sr)
    assert abs(liBass - 0.500) <= 0.025, f"Bass 55 Hz A1 missed: got {liBass:.4f}s (expected ~0.500s)"

    # (c) 25 ms pizzicato (-28 dBFS) at t=0.500s followed by second pluck at t=1.200s
    nPizz = sr * 3
    sigPizz = np.zeros(nPizz, dtype=np.float64)
    aPizz = (10.0 ** (-28.0 / 20.0)) * np.sqrt(2.0)
    dur25 = int(round(0.025 * sr))
    tp = np.arange(dur25, dtype=np.float64) / float(sr)
    pluck = aPizz * np.sin(2.0 * np.pi * 440.0 * tp) * np.exp(-tp / 0.018)
    sigPizz[i05 : i05 + dur25] = pluck
    i12 = int(round(1.200 * sr))
    sigPizz[i12 : i12 + int(0.4 * sr)] = 0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(int(0.4 * sr)) / float(sr))
    liPizz = fl.detectAudioLeadInSec(sigPizz.astype(np.float32), sr)
    assert abs(liPizz - 0.500) <= 0.020, f"25 ms pizzicato missed: got {liPizz:.4f}s (expected ~0.500s)"

    # (d) Soft intro (-34 dBFS) at t=0.200s (< 1.5s initSlice) before ff (-8 dBFS) at t=4.0s
    nSoft = sr * 6
    sigSoft = np.zeros(nSoft, dtype=np.float64)
    aSoft = (10.0 ** (-34.0 / 20.0)) * np.sqrt(2.0)
    i02, i4 = int(round(0.200 * sr)), sr * 4
    sigSoft[i02:i4] = aSoft * np.sin(2.0 * np.pi * 392.0 * np.arange(i4 - i02) / float(sr))
    sigSoft[i4:] = aFf * np.sin(2.0 * np.pi * 392.0 * np.arange(nSoft - i4) / float(sr))
    liSoft = fl.detectAudioLeadInSec(sigSoft.astype(np.float32), sr)
    assert abs(liSoft - 0.200) <= 0.025, f"initSlice poisoned soft intro at 0.20s: got {liSoft:.4f}s"


def test_fx22_2_refine_attack_no_early_bias_and_preserves_pickup() -> None:
    """FX22.2: No -7.1ms causal/window bias on sharp attack and no chopping of soft pickup before loud downbeat."""
    sr = 44100
    n = sr * 4
    i2 = sr * 2

    # Sharp attack at exact t=2.000s -> error must be within +-5 ms (old code biased to 1.9929s = -7.1ms)
    sigSharp = np.zeros(n, dtype=np.float64)
    sigSharp[i2:] = 0.30 * np.sin(2.0 * np.pi * 440.0 * np.arange(n - i2) / float(sr))
    liSharp = fl.detectAudioLeadInSec(sigSharp.astype(np.float32), sr)
    assert abs(liSharp - 2.000) <= 0.005, f"Sharp attack bias > 5ms: got {liSharp:.4f}s (err={(liSharp - 2.0)*1000:.2f}ms)"

    # Soft pickup (-24 dBFS) at t=2.000s followed 40 ms later by loud downbeat (-4 dBFS) at t=2.040s
    sigPickup = np.zeros(n, dtype=np.float64)
    aPick = (10.0 ** (-24.0 / 20.0)) * np.sqrt(2.0)
    aDown = (10.0 ** (-4.0 / 20.0)) * np.sqrt(2.0)
    iDown = int(round(2.040 * sr))
    sigPickup[i2:iDown] = aPick * np.sin(2.0 * np.pi * 440.0 * np.arange(iDown - i2) / float(sr))
    sigPickup[iDown:] = aDown * np.sin(2.0 * np.pi * 440.0 * np.arange(n - iDown) / float(sr))
    liPickup = fl.detectAudioLeadInSec(sigPickup.astype(np.float32), sr)
    assert abs(liPickup - 2.000) <= 0.010, f"Soft pickup chopped to downbeat: got {liPickup:.4f}s (expected ~2.000s)"


def test_fx22_3_stereo_nan_bounds_vectorized_rms_and_sprint4_compat() -> None:
    """FX22.3: 2D stereo (2,N)&(N,2), 1 NaN, sampleRate<=0, maxScanSec<=0, vectorized RMS, & Sprint 4 rumble compat."""
    import ast
    import inspect

    # Vectorized _computeFrameRmsDb: ZERO Python for/while loops
    srcRms = inspect.getsource(fl._computeFrameRmsDb)
    tree = ast.parse(srcRms)
    loops = [node for node in ast.walk(tree) if isinstance(node, (ast.For, ast.While))]
    assert not loops, "_computeFrameRmsDb must be vectorized with NumPy (0 Python loops)"

    sr = 44100
    tArr = np.arange(sr * 2, dtype=np.float64) / float(sr)
    n0 = int(round(0.500 * sr))
    mono = np.zeros(sr * 2, dtype=np.float32)
    mono[n0:] = (0.30 * np.sin(2.0 * np.pi * 329.63 * tArr[: len(tArr) - n0])).astype(np.float32)

    # 2D stereo (2, N) and (N, 2)
    stereoCN = np.stack([mono, mono], axis=0)
    stereoNC = np.stack([mono, mono], axis=1)
    assert abs(fl.detectAudioLeadInSec(stereoCN, sr) - 0.500) <= 0.012
    assert abs(fl.detectAudioLeadInSec(stereoNC, sr) - 0.500) <= 0.012

    # 1 NaN sample inside audio must not poison detection to 0.0 or NaN
    withNan = mono.copy()
    withNan[100] = np.nan
    liNan = fl.detectAudioLeadInSec(withNan, sr)
    assert np.isfinite(liNan) and abs(liNan - 0.500) <= 0.012, f"Single NaN broke lead-in: {liNan}"

    # Invalid sampleRate<=0 and maxScanSec<=0/NaN must fail-loud ValueError (no negative indexing!)
    with pytest.raises(ValueError):
        fl.detectAudioLeadInSec(mono, sampleRate=0)
    with pytest.raises(ValueError):
        fl.detectAudioLeadInSec(mono, sampleRate=sr, maxScanSec=-1.0)
    with pytest.raises(ValueError):
        fl.detectAudioLeadInSec(mono, sampleRate=sr, maxScanSec=float("nan"))

    # Sprint 4 compatibility: immediate start & 45 Hz rumble (-41 dBFS) + 330 Hz onset at 0.500s
    sigImm = (0.35 * np.sin(2.0 * np.pi * 440.0 * tArr)).astype(np.float32)
    assert fl.detectAudioLeadInSec(sigImm, sr) <= 0.010

    sig500 = (0.012 * np.sin(2.0 * np.pi * 45.0 * tArr)).astype(np.float64)
    sig500[n0:] += 0.30 * np.sin(2.0 * np.pi * 329.63 * tArr[: len(tArr) - n0])
    li500 = fl.detectAudioLeadInSec(sig500.astype(np.float32), sr)
    assert abs(li500 - 0.500) <= 0.012, f"45 Hz rumble + 330 Hz onset err > 12ms: got {li500:.4f}s"


def test_rf4_r5_01_export_slice_no_orphan_dir_size_guard_and_empty_pcm(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """[RF4/R5-01] exportSlice resolves ffmpeg before mkdir, checks >44B WAV output; decodeAudio warns on 0-byte PCM."""
    srcWav = tmp_path / "src.wav"
    srcWav.write_bytes(b"RIFF" + b"\x00" * 64)
    orphanDir = tmp_path / "orphan_missing_ffmpeg"

    with patch("engine.ingress.FFmpegLoader.resolveFfmpegPath", side_effect=FileNotFoundError("no ffmpeg")):
        with pytest.raises(FileNotFoundError):
            fl.exportSlice(srcWav, orphanDir / "out.wav", startSec=0.0, endSec=1.0)
    assert not orphanDir.exists(), "exportSlice created orphan directory before resolveFfmpegPath!"

    # rc=0 with missing output or <=44-byte header-only WAV must fail loud RuntimeError
    outMissing = tmp_path / "missing_out.wav"
    with (
        patch("engine.ingress.FFmpegLoader.resolveFfmpegPath", return_value=Path("ffmpeg")),
        patch("engine.ingress.FFmpegLoader.subprocess.run", return_value=_fakeCompleted(0, b"", b"")),
    ):
        with pytest.raises(RuntimeError, match="empty|missing"):
            fl.exportSlice(srcWav, outMissing, startSec=0.0, endSec=1.0)

    outHeaderOnly = tmp_path / "header_only.wav"
    outHeaderOnly.write_bytes(b"\x00" * 44)
    with (
        patch("engine.ingress.FFmpegLoader.resolveFfmpegPath", return_value=Path("ffmpeg")),
        patch("engine.ingress.FFmpegLoader.subprocess.run", return_value=_fakeCompleted(0, b"", b"")),
    ):
        with pytest.raises(RuntimeError, match="empty|missing"):
            fl.exportSlice(srcWav, outHeaderOnly, startSec=0.0, endSec=1.0)

    # decodeAudio receiving 0-byte PCM from FFmpeg logs a clear warning
    fakeMp3 = tmp_path / "empty.mp3"
    fakeMp3.write_bytes(b"\x00" * 16)
    with (
        caplog.at_level(logging.WARNING, logger="engine.ingress.FFmpegLoader"),
        patch("engine.ingress.FFmpegLoader.resolveFfmpegPath", return_value=Path("ffmpeg")),
        patch("engine.ingress.FFmpegLoader.subprocess.run", return_value=_fakeCompleted(0, b"", b"")),
    ):
        pcm, _ = fl.decodeAudio(fakeMp3, sampleRate=44100)
    assert pcm.size == 0
    assert any("0 bytes" in rec.message for rec in caplog.records)


def test_rf4_r5_02_align_audio_2d_time_axis_and_negative_lead_in() -> None:
    """[RF4/R5-02] alignAudioToLeadIn trims time axis on 2D stereo (C,N)/(N,C) and rejects negative leadInSec & 3D."""
    stereoCN = np.arange(2 * 10000, dtype=np.float32).reshape(2, 10000)
    outCN = fl.alignAudioToLeadIn(stereoCN, sampleRate=1000, leadInSec=0.5)
    assert outCN.shape == (2, 9500)
    assert outCN[0, 0] == stereoCN[0, 500] and outCN[1, 0] == stereoCN[1, 500]
    assert not np.shares_memory(outCN, stereoCN)

    stereoNC = stereoCN.T.copy()
    outNC = fl.alignAudioToLeadIn(stereoNC, sampleRate=1000, leadInSec=0.5)
    assert outNC.shape == (9500, 2)
    assert outNC[0, 1] == stereoNC[500, 1]

    with pytest.raises(ValueError, match="leadInSec"):
        fl.alignAudioToLeadIn(np.zeros(1000, dtype=np.float32), sampleRate=1000, leadInSec=-0.5)
    with pytest.raises(ValueError, match="1D or 2D"):
        fl.alignAudioToLeadIn(np.zeros((2, 2, 10), dtype=np.float32), sampleRate=1000, leadInSec=0.0)


def test_rf4_r5_03_webm_tags_duration_and_timeout_wrapped_runtime_error(tmp_path: Path) -> None:
    """[RF4/R5-03] _probeViaFfprobe parses HH:MM:SS.fff tags.DURATION and all 3 subprocess calls wrap TimeoutExpired."""
    webm = tmp_path / "tags_only.webm"
    webm.write_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 32)
    payload = {
        "streams": [
            {
                "codec_type": "audio",
                "codec_name": "opus",
                "sample_rate": "48000",
                "channels": 2,
                "duration": "N/A",
                "tags": {"DURATION": "00:01:23.450000000"},
            }
        ],
        "format": {"duration": "N/A"},
    }
    with (
        patch("engine.ingress.FFmpegLoader.resolveFfprobePath", return_value=Path("ffprobe")),
        patch("engine.ingress.FFmpegLoader.subprocess.run", return_value=_fakeCompleted(0, json.dumps(payload), "")),
    ):
        meta = fl.probeAudio(webm)
    assert meta.durationSec == pytest.approx(83.45)

    timeoutErr = subprocess.TimeoutExpired(cmd=["tool"], timeout=30.0)
    with (
        patch("engine.ingress.FFmpegLoader.resolveFfprobePath", return_value=Path("ffprobe")),
        patch("engine.ingress.FFmpegLoader.resolveFfmpegPath", return_value=Path("ffmpeg")),
        patch("engine.ingress.FFmpegLoader.subprocess.run", side_effect=timeoutErr),
    ):
        with pytest.raises(RuntimeError, match="timed out"):
            fl.probeAudio(webm)
        with pytest.raises(RuntimeError, match="timed out"):
            fl.decodeAudio(webm, sampleRate=44100)
        with pytest.raises(RuntimeError, match="timed out"):
            fl.exportSlice(webm, tmp_path / "slice.wav", startSec=0.0, endSec=1.0)


def test_rf4_r5_04_ppp_intro_immediate_early_and_room_noise() -> None:
    """[RF4/R5-04 CRITICAL] Preserve ppp intros in immediate (0.0s), early (0.05s), and room-noise (-58 dBFS) regimes."""
    sr = 44100
    aFf = (10.0 ** (-6.0 / 20.0)) * np.sqrt(2.0)

    # (a) Immediate ppp (-42 dBFS @ 0.0s) + ff (-6 dBFS @ 2.5s) -> 0.0s
    nA = sr * 4
    tA = np.arange(nA, dtype=np.float64) / float(sr)
    sigA = np.zeros(nA, dtype=np.float64)
    i25 = int(round(2.5 * sr))
    sigA[:i25] = (10.0 ** (-42.0 / 20.0)) * np.sqrt(2.0) * np.sin(2.0 * np.pi * 440.0 * tA[:i25])
    sigA[i25:] = aFf * np.sin(2.0 * np.pi * 440.0 * tA[: nA - i25])
    liA = fl.detectAudioLeadInSec(sigA.astype(np.float32), sr)
    assert liA <= 0.015, f"Immediate ppp chopped off: got {liA:.4f}s (expected 0.0s)"

    # (b) Early ppp (-40 dBFS @ 0.05s) + ff (-6 dBFS @ 2.0s) -> ~0.05s
    nB = sr * 4
    sigB = np.zeros(nB, dtype=np.float64)
    i005, i20 = int(round(0.05 * sr)), sr * 2
    sigB[i005:i20] = (10.0 ** (-40.0 / 20.0)) * np.sqrt(2.0) * np.sin(2.0 * np.pi * 440.0 * np.arange(i20 - i005) / float(sr))
    sigB[i20:] = aFf * np.sin(2.0 * np.pi * 440.0 * np.arange(nB - i20) / float(sr))
    liB = fl.detectAudioLeadInSec(sigB.astype(np.float32), sr)
    assert abs(liB - 0.05) <= 0.025, f"Early 0.05s ppp chopped off: got {liB:.4f}s (expected ~0.05s)"

    # (c) ppp (-44 dBFS @ 1.0s) + broadband room noise (-58 dBFS) + ff (-6 dBFS @ 3.0s) -> ~1.0s
    nC = sr * 5
    rng = np.random.default_rng(42)
    sigC = (10.0 ** (-58.0 / 20.0)) * rng.standard_normal(nC)
    i10, i30 = sr * 1, sr * 3
    sigC[i10:i30] += (10.0 ** (-44.0 / 20.0)) * np.sqrt(2.0) * np.sin(2.0 * np.pi * 440.0 * np.arange(i30 - i10) / float(sr))
    sigC[i30:] += aFf * np.sin(2.0 * np.pi * 440.0 * np.arange(nC - i30) / float(sr))
    liC = fl.detectAudioLeadInSec(sigC.astype(np.float32), sr)
    assert abs(liC - 1.0) <= 0.025, f"ppp+noise @1.0s chopped off: got {liC:.4f}s (expected ~1.0s)"


def test_rf4_r5_05_soft_percussion_intro_and_spike_cancellation_immune_rms() -> None:
    """[RF4/R5-05] Soft unpitched percussion passes tonality gate & _computeFrameRmsDb avoids 1e8 spike cancellation."""
    sr = 44100
    rng = np.random.default_rng(7)

    # (1) Soft percussion burst (-34 dBFS @ 0.8s) + ff (-6 dBFS @ 2.5s) -> ~0.8s
    nP = sr * 4
    sigP = np.zeros(nP, dtype=np.float64)
    impLen = int(round(0.040 * sr))
    tp = np.arange(impLen, dtype=np.float64) / float(sr)
    burst = rng.standard_normal(impLen) * np.exp(-tp / 0.006)
    burst *= (10.0 ** (-34.0 / 20.0)) / float(np.sqrt(np.mean(burst * burst)))
    i08, i25 = int(round(0.8 * sr)), int(round(2.5 * sr))
    sigP[i08 : i08 + impLen] = burst
    sigP[i25:] = (10.0 ** (-6.0 / 20.0)) * np.sqrt(2.0) * np.sin(2.0 * np.pi * 440.0 * np.arange(nP - i25) / float(sr))
    liP = fl.detectAudioLeadInSec(sigP.astype(np.float32), sr)
    assert abs(liP - 0.8) <= 0.025, f"Soft percussion @0.8s rejected: got {liP:.4f}s (expected ~0.8s)"

    # (2) 1e8 spike at sample 0 must NOT cancel a -60 dBFS sine tail in _computeFrameRmsDb
    tTail = np.arange(4000, dtype=np.float64) / float(sr)
    sigSpike = (10.0 ** (-60.0 / 20.0)) * np.sqrt(2.0) * np.sin(2.0 * np.pi * 440.0 * tTail)
    sigSpike[0] = 1e8
    rmsDb = fl._computeFrameRmsDb(sigSpike, win=512, hop=128)
    tailMedian = float(np.median(rmsDb[6:]))
    assert abs(tailMedian - (-60.0)) <= 1.0, f"Catastrophic cancellation in _computeFrameRmsDb: tail={tailMedian:.2f} dB"


def test_rf2_p1_float64_hum_no_edge_snr_and_early_ppp_over_room_noise() -> None:
    """[RF2-P1 / RF2-02 & RF2-03] 45/60 Hz float64 hum does not false-trigger 0.0s; early 0.05s ppp over -58 dBFS noise is preserved."""
    sr = 44100
    nHum = sr * 2
    tHum = np.arange(nHum, dtype=np.float64) / float(sr)
    n0 = int(round(0.500 * sr))
    aHum = (10.0 ** (-41.0 / 20.0)) * np.sqrt(2.0)

    # RF2-02: clean float64 45 Hz & 60 Hz hum (-41 dBFS) + 330 Hz onset at 0.500s -> must detect 0.500s +- 12ms
    for humHz in (45.0, 60.0):
        sigHum = aHum * np.sin(2.0 * np.pi * humHz * tHum)
        sigHum[n0:] += 0.30 * np.sin(2.0 * np.pi * 330.0 * tHum[: nHum - n0])
        liHum = fl.detectAudioLeadInSec(sigHum, sr)
        assert abs(liHum - 0.500) <= 0.012, f"{humHz} Hz float64 hum false-triggered lead-in: got {liHum:.4f}s (expected 0.500s)"

    # RF2-03: -58 dBFS room noise (0..0.05s) + ppp -40 dBFS (0.05..2.0s) + ff -8 dBFS (2.0..5.0s) -> ~0.05s (not 2.0s)
    nEarly = sr * 5
    rng = np.random.default_rng(123)
    sigEarly = (10.0 ** (-58.0 / 20.0)) * rng.standard_normal(nEarly)
    i005, i20 = int(round(0.05 * sr)), sr * 2
    aPpp = (10.0 ** (-40.0 / 20.0)) * np.sqrt(2.0)
    aFf = (10.0 ** (-8.0 / 20.0)) * np.sqrt(2.0)
    sigEarly[i005:i20] += aPpp * np.sin(2.0 * np.pi * 440.0 * np.arange(i20 - i005) / float(sr))
    sigEarly[i20:] += aFf * np.sin(2.0 * np.pi * 440.0 * np.arange(nEarly - i20) / float(sr))
    liEarly = fl.detectAudioLeadInSec(sigEarly.astype(np.float32), sr)
    assert abs(liEarly - 0.05) <= 0.025, f"Early 0.05s ppp over -58 dBFS room noise chopped off: got {liEarly:.4f}s"


def test_rf2_03_reject_bool_sample_rate_and_lead_in(tmp_path: Path) -> None:
    """[RF2-03] detectAudioLeadInSec, alignAudioToLeadIn, decodeAudio, and exportSlice reject bool sampleRate/leadInSec."""
    arr = np.zeros(44100, dtype=np.float32)
    dummy = tmp_path / "dummy.wav"
    dummy.write_bytes(b"RIFF" + b"\x00" * 64)

    with pytest.raises(ValueError, match="sampleRate"):
        fl.detectAudioLeadInSec(arr, sampleRate=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sampleRate"):
        fl.alignAudioToLeadIn(arr, True, 0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="leadInSec"):
        fl.alignAudioToLeadIn(arr, 44100, leadInSec=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sampleRate"):
        fl.decodeAudio(dummy, sampleRate=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sampleRate"):
        fl.exportSlice(dummy, tmp_path / "out.wav", 0.0, 1.0, sampleRate=True)  # type: ignore[arg-type]


def test_ghp24_lead_in_hpf_65hz_rejects_50hz_stage_hum() -> None:
    """[GHP-24] _LEAD_IN_HPF_HZ is 65.0 Hz so 50 Hz concert-stage hum does not trigger false 0.0s lead-in."""
    assert fl._LEAD_IN_HPF_HZ == pytest.approx(65.0)
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    n0 = int(round(0.500 * sr))
    aHum = (10.0 ** (-40.0 / 20.0)) * np.sqrt(2.0)
    sig = aHum * np.sin(2.0 * np.pi * 50.0 * t)
    sig[n0:] += 0.30 * np.sin(2.0 * np.pi * 330.0 * t[: len(t) - n0])
    li = fl.detectAudioLeadInSec(sig.astype(np.float32), sr)
    assert abs(li - 0.500) <= 0.015, f"50 Hz stage hum broke lead-in: got {li:.4f}s"

