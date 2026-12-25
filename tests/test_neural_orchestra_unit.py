"""Unit tests for FX67 (Audit #94): NeuralOrchestra portable path, ckpt safety, cache lock, stereo/NaN/cliff, & EOF clamp."""
from __future__ import annotations

import hashlib
import inspect
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from engine.spectral import NeuralOrchestra as no


def test_fx67_portable_default_ckpt_no_hardcoded_d_drive(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX67.1] DEFAULT_YOURMT3_CKPT must not hardcode D:/ and must honor SMM_YOURMT3_CKPT env var."""
    assert not str(no.DEFAULT_YOURMT3_CKPT).upper().startswith("D:"), (
        f"Hardcoded D:/ path still active: {no.DEFAULT_YOURMT3_CKPT}"
    )
    assert "b80_ps2" in str(no.DEFAULT_YOURMT3_CKPT)
    assert hasattr(no, "_resolveDefaultYourmt3Ckpt")
    monkeypatch.setenv("SMM_YOURMT3_CKPT", "/custom/env/model.ckpt")
    assert no._resolveDefaultYourmt3Ckpt() == Path("/custom/env/model.ckpt")


def test_fx67_ensure_checkpoint_protects_custom_ckpt_and_verifies_sha256(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[FX67.1] ensureYourmt3Checkpoint must NOT overwrite existing custom ckpt < 100MB, must verify SHA-256, & clean temp."""
    customCkpt = tmp_path / "custom_small.ckpt"
    payload = b"my_custom_finetuned_weights_12345"
    customCkpt.write_bytes(payload)
    goodSha = hashlib.sha256(payload).hexdigest()

    # Must NEVER call httpx when custom checkpoint already exists (even if < 100 MB!)
    def _forbidHttp(*args, **kwargs):
        raise AssertionError("httpx was called — attempted to overwrite custom checkpoint!")

    monkeypatch.setattr(no.httpx, "Client", _forbidHttp)
    assert no.ensureYourmt3Checkpoint(customCkpt) == customCkpt
    assert customCkpt.read_bytes() == payload

    # SHA-256 verification succeeds on match and fails loud on mismatch
    assert no.ensureYourmt3Checkpoint(customCkpt, expectedSha256=goodSha) == customCkpt
    with pytest.raises(ValueError, match="SHA-256"):
        no.ensureYourmt3Checkpoint(customCkpt, expectedSha256="0" * 64)

    # Missing custom checkpoint must raise FileNotFoundError (NOT download b80_ps2 over custom path!)
    missingCustom = tmp_path / "missing_custom.ckpt"
    with pytest.raises(FileNotFoundError):
        no.ensureYourmt3Checkpoint(missingCustom)


def test_fx67_cache_lock_resets_stale_key_on_error_and_forwards_adapter_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[FX67.2] _loadYourmt3Model uses threading.Lock, clears _CACHED_YOURMT3_KEY on failure, & forwards adapterPath."""
    assert hasattr(no, "_YOURMT3_CACHE_LOCK") and isinstance(no._YOURMT3_CACHE_LOCK, type(threading.Lock()))

    ckptA = tmp_path / "a.ckpt"
    ckptB = tmp_path / "b.ckpt"
    adapter = tmp_path / "lora.pt"
    ckptA.write_bytes(b"ckptA")
    ckptB.write_bytes(b"ckptB")
    adapter.write_bytes(b"adapter1")

    seenCalls: list[tuple[Path, str, Path | None]] = []
    shouldFail = {"flag": False}

    def fakeLoad(checkpointPath: Path, device: str = "cpu", taskName: str | None = None, batchSize: int = 8, adapterPath: Path | None = None):
        if shouldFail["flag"]:
            shouldFail["flag"] = False
            raise RuntimeError("boom")
        seenCalls.append((checkpointPath, device, adapterPath))
        return SimpleNamespace(tag=(checkpointPath, adapterPath))

    monkeypatch.setattr(no, "ensureYourmt3Checkpoint", lambda p=no.DEFAULT_YOURMT3_CKPT: p)
    monkeypatch.setattr("engine.neural.yourmt3.YourMT3Runner.loadYourmt3Native", fakeLoad)
    monkeypatch.setattr(no, "_CACHED_YOURMT3", None)
    monkeypatch.setattr(no, "_CACHED_YOURMT3_KEY", None)

    m1 = no._loadYourmt3Model(device="cpu", ckptPath=ckptA, adapterPath=adapter)
    assert seenCalls[-1][2] == adapter, f"adapterPath was dropped: {seenCalls[-1]}"
    assert no.getCachedYourmt3Key() is not None and m1 is not None

    # Failed load of ckptB MUST reset _CACHED_YOURMT3_KEY to None (never leave stale key!)
    shouldFail["flag"] = True
    with pytest.raises(RuntimeError, match="boom"):
        no._loadYourmt3Model(device="cpu", ckptPath=ckptB)
    assert no.getCachedYourmt3Key() is None, "Stale _CACHED_YOURMT3_KEY survived load failure!"


def test_fx67_stereo_2xn_no_cliff_nan_rms_empty_and_eof_clamp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """[FX67.3] Stereo (2,N) downmixes axis=0, no +11.2dB cliff/+45dB noise boost, NaN/empty rmsDb safe, EOF clamped."""
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    tone = 0.249 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    stereo2N = np.stack([tone, tone], axis=0)  # channels-first (2, 16000)

    y16, rmsDb, _ = no._prepareYourmt3AudioAndRms(stereo2N, sr)
    assert y16.shape == (sr,), f"Stereo (2, N) collapsed to shape {y16.shape}!"

    # No +11.2 dB cliff at peak=0.25 and no +45 dB boost on quiet -46 dBFS noise
    yLow, _, _ = no._prepareYourmt3AudioAndRms(tone, sr)
    yHi, _, _ = no._prepareYourmt3AudioAndRms((tone / 0.249) * 0.251, sr)
    ratio = float(np.max(np.abs(yLow))) / max(1e-9, float(np.max(np.abs(yHi))))
    assert 0.90 <= ratio <= 1.10, f"Discontinuous normalization cliff at 0.25: ratio={ratio:.2f}"

    quietNoise = 0.005 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    yQuiet, _, _ = no._prepareYourmt3AudioAndRms(quietNoise, sr)
    assert float(np.max(np.abs(yQuiet))) < 0.05, f"Quiet room noise boosted wildly to {np.max(np.abs(yQuiet)):.3f}"

    # NaN in audio does not crash _prepareYourmt3AudioAndRms or _calibratedVelocityFromRms
    nanAudio = tone.copy()
    nanAudio[100] = float("nan")
    yNan, rmsNan, refNan = no._prepareYourmt3AudioAndRms(nanAudio, sr)
    assert np.all(np.isfinite(yNan)) and np.all(np.isfinite(rmsNan)) and np.isfinite(refNan)

    # Empty rmsDb must not crash IndexError
    vEmpty = no._calibratedVelocityFromRms(0.1, 0.5, np.empty(0, dtype=np.float64), -10.0, sr)
    assert 1 <= vEmpty <= 127

    # RawMT3Note rejects offsetSec <= onsetSec
    with pytest.raises(ValidationError):
        no.RawMT3Note(gmProgram=0, isDrum=False, midiPitch=60, onsetSec=1.0, offsetSec=1.0, velocity=80)

    # transcribeOrchestraRawYourmt3 clamps t1 <= audioEndSec, drops post-EOF ghosts & NaN notes, works on stereo (2,N)
    fakeDecoded = SimpleNamespace(
        notes=[
            SimpleNamespace(gmProgram=0, isDrum=False, midiPitch=60, onsetSec=0.2, offsetSec=16.5, channelId=0, tokenLogProb=-0.1),
            SimpleNamespace(gmProgram=0, isDrum=False, midiPitch=64, onsetSec=5.0, offsetSec=8.0, channelId=0, tokenLogProb=-0.1),
            SimpleNamespace(gmProgram=0, isDrum=False, midiPitch=67, onsetSec=float("nan"), offsetSec=0.8, channelId=0, tokenLogProb=float("nan")),
        ]
    )
    monkeypatch.setattr(no, "_loadYourmt3Model", lambda **kw: SimpleNamespace())
    monkeypatch.setattr(no, "transcribeYourmt3WithCache", lambda **kw: fakeDecoded)
    out = no.transcribeOrchestraRawYourmt3(stereo2N, sampleRate=sr)
    assert len(out) == 1, f"Expected only 1 valid clamped in-bounds note, got {out}"
    assert out[0].midiPitch == 60 and out[0].offsetSec <= 1.0001


def test_ghp30_yourmt3_c1_soft_knee_quiet_boost_and_hiss_floor() -> None:
    """[GHP-30] YourMT3+ soft-knee lifts pp (0.08) into [0.10, 0.24], keeps 0 dB cliff at 0.25, and never boosts hiss <0.025."""
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    mono = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

    yPp, _, _ = no._prepareYourmt3AudioAndRms(0.08 * mono, sr)
    yHiss, _, _ = no._prepareYourmt3AudioAndRms(0.01 * mono, sr)
    yBelow, _, _ = no._prepareYourmt3AudioAndRms(0.249 * mono, sr)
    yAbove, _, _ = no._prepareYourmt3AudioAndRms(0.251 * mono, sr)

    pkPp = float(np.max(np.abs(yPp)))
    pkHiss = float(np.max(np.abs(yHiss)))
    assert 0.10 <= pkPp <= 0.24, f"YourMT3+ pp=0.08 soft-knee peak out of [0.10, 0.24]: {pkPp:.4f}"
    assert pkHiss == pytest.approx(0.01, abs=1e-4)
    jumpDb = abs(20.0 * float(np.log10((float(np.max(np.abs(yBelow))) + 1e-12) / (float(np.max(np.abs(yAbove))) + 1e-12))))
    assert jumpDb < 1.0
