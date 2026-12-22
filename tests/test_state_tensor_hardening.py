from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from engine.coupled.StateTensor import (
    DEFAULT_SCRATCH_DIR,
    SINGLE_WRITER_OWNERS,
    FrozenBarNuisance,
    StateTensor,
    _resolveScratchBase,
)


def test_fx7_1_clock_domains_derived_from_sample_rate_and_hop(tmp_path: Path) -> None:
    """[FX7.1] transkunHopSec & eigenFrameSec must derive from sampleRate and hop lengths, never hardcoded to 44100."""
    z44 = StateTensor(runId="sr44k", sampleRate=44100)
    assert z44.transkunHopSec == pytest.approx(1024.0 / 44100.0)
    assert z44.eigenFrameSec == pytest.approx(512.0 / 44100.0)

    z48 = StateTensor(runId="sr48k", sampleRate=48000)
    assert z48.transkunHopSec == pytest.approx(1024.0 / 48000.0)
    assert z48.eigenFrameSec == pytest.approx(512.0 / 48000.0)

    with StateTensor.openRun("sr48k_run", sampleRate=48000, scratchRoot=tmp_path) as zRun:
        assert zRun.transkunHopSec == pytest.approx(1024.0 / 48000.0)
        assert zRun.eigenFrameSec == pytest.approx(512.0 / 48000.0)

    with pytest.raises(ValueError):
        StateTensor(runId="bad_sr", sampleRate=0)


def test_fx7_2_zero_byte_mmap_guard_safe_realloc_and_closed_guard(tmp_path: Path) -> None:
    """[FX7.2] 0-byte mmap fails loud, re-alloc closes old handle safely on Windows, and post-close access fails consistently."""
    with StateTensor.openRun("fx7_memmap", scratchRoot=tmp_path) as z:
        tempDir = z.tempDir
        assert tempDir is not None and tempDir.is_dir()

        # (b) 0-byte dimension must fail loud with ValueError and leave no empty .mmap file.
        with pytest.raises(ValueError, match="> 0"):
            z.allocateMemmap("zero_seg", shape=(1, 90, 0, 12), dtype=np.float32)
        assert not (tempDir / "zero_seg.mmap").exists()

        with pytest.raises(ValueError):
            z.allocateMemmap("", shape=(2, 2), dtype=np.float32)

        # (c) Re-allocating the same safeName must close old handle first (no Windows PermissionError).
        mm1 = z.allocateMemmap("reuse_seg", shape=(2, 4), dtype=np.float32)
        mm1[...] = 1.0
        mm1.flush()
        mm2 = z.allocateMemmap("reuse_seg", shape=(3, 5), dtype=np.float32)
        mm2[...] = 2.0
        mm2.flush()
        assert mm2.shape == (3, 5)
        assert float(mm2[0, 0]) == 2.0

        # Also test re-storing same segIdx via storeTranskunPreUp with a new shape.
        arrA = np.ones((1, 90, 8, 4), dtype=np.float32)
        arrB = np.full((1, 90, 8, 6), 3.0, dtype=np.float32)
        z.storeTranskunPreUp(0, arrA, nFrames=32, beginTimeSec=0.0, forcedStartPos=[0] * 90)
        z.storeTranskunPreUp(0, arrB, nFrames=48, beginTimeSec=0.0, forcedStartPos=[0] * 90)
        loaded = z.loadTranskunPreUp(0)
        assert loaded.shape == (1, 90, 8, 6)
        assert float(loaded[0, 0, 0, 0]) == 3.0

    # (d) After close(): directory cleaned cleanly and ALL methods raise RuntimeError consistently.
    assert tempDir is not None and not tempDir.exists()
    with pytest.raises(RuntimeError, match="closed"):
        z.commitSlot("audioMeta", "Pipeline.ingress", {"sr": 44100})
    with pytest.raises(RuntimeError, match="closed"):
        z.readSlot("audioMeta", "StructureAnalyzer")
    with pytest.raises(RuntimeError, match="closed"):
        z.allocateMemmap("after_close", shape=(2, 2))
    with pytest.raises(RuntimeError, match="closed"):
        z.loadTranskunPreUp(0)
    with pytest.raises(RuntimeError, match="closed"):
        z.storeTranskunPreUp(1, arrA, nFrames=32, beginTimeSec=0.0, forcedStartPos=[0] * 90)
    with pytest.raises(RuntimeError, match="closed"):
        z.storeYourmt3EncRaw(0, np.zeros((1, 4, 8), dtype=np.float32))
    with pytest.raises(RuntimeError, match="closed"):
        z.loadYourmt3EncRaw(0)


def test_fx7_3_nan_inf_and_fp16_overflow_rejected(tmp_path: Path) -> None:
    """[FX7.3] storeTranskunPreUp and storeYourmt3EncRaw must reject NaN, Inf, and fp16 overflow."""
    with StateTensor.openRun("fx7_numeric", scratchRoot=tmp_path) as z:
        nanPre = np.zeros((1, 90, 4, 4), dtype=np.float32)
        nanPre[0, 0, 0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN|Inf|finite"):
            z.storeTranskunPreUp(0, nanPre, nFrames=16, beginTimeSec=0.0, forcedStartPos=[0] * 90)

        infPre = np.zeros((1, 90, 4, 4), dtype=np.float32)
        infPre[0, 1, 0, 0] = np.inf
        with pytest.raises(ValueError, match="NaN|Inf|finite"):
            z.storeTranskunPreUp(0, infPre, nFrames=16, beginTimeSec=0.0, forcedStartPos=[0] * 90)

        nanYmt = np.zeros((1, 4, 8), dtype=np.float32)
        nanYmt[0, 0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN|Inf|finite"):
            z.storeYourmt3EncRaw(0, nanYmt)

        overflowYmt = np.zeros((1, 4, 8), dtype=np.float32)
        overflowYmt[0, 0, 0] = 70000.0  # > float16 max (65504)
        with pytest.raises(ValueError, match="float16|overflow|range"):
            z.storeYourmt3EncRaw(0, overflowYmt)


def test_fx7_3_portable_scratch_read_slot_and_frozen_bar_nuisance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[FX7.3] _resolveScratchBase drops hardcoded D:/, readSlot enforces RAW, and FrozenBarNuisance is truly frozen."""
    # Portable scratch: no hardcoded D:/SaveMyMusicScratch; resolves cleanly via env or system temp.
    stMod = sys.modules["engine.coupled.StateTensor"]
    srcText = Path(stMod.__file__).read_text(encoding="utf-8")
    assert "D:/" not in srcText and "SaveMyMusicScratch" not in str(DEFAULT_SCRATCH_DIR)
    monkeypatch.setenv("SAVEMYMUSIC_SCRATCH_DIR", str(tmp_path / "env_scratch"))
    envBase = _resolveScratchBase(None)
    assert envBase == tmp_path / "env_scratch" and envBase.is_dir()

    monkeypatch.delenv("SAVEMYMUSIC_SCRATCH_DIR", raising=False)
    monkeypatch.setattr(stMod.tempfile, "gettempdir", lambda: str(tmp_path / "portable_tmp"))
    portableBase = _resolveScratchBase(None)
    assert portableBase == tmp_path / "portable_tmp" / "savemymusic_state_tensor" and portableBase.is_dir()

    explicitBase = _resolveScratchBase(tmp_path / "explicit_scratch")
    assert explicitBase == tmp_path / "explicit_scratch" and explicitBase.is_dir()

    # readSlot RAW enforcement & SINGLE_WRITER_OWNERS unchanged
    assert "busBaseline" in SINGLE_WRITER_OWNERS and "audioMeta" in SINGLE_WRITER_OWNERS
    with StateTensor.openRun("fx7_readslot", scratchRoot=tmp_path) as z:
        with pytest.raises(KeyError):
            z.readSlot("nonExistentSlot", "ReaderA")
        with pytest.raises(RuntimeError, match="RAW|unwritten"):
            z.readSlot("audioMeta", "StructureAnalyzer")
        z.commitSlot("audioMeta", "Pipeline.ingress", {"sr": 44100})
        assert z.readSlot("audioMeta", "StructureAnalyzer") == {"sr": 44100}

    # FrozenBarNuisance must be truly frozen (dataclass + read-only arrays)
    nuis = FrozenBarNuisance(
        measureNumber=1,
        startSec=0.0,
        endSec=2.0,
        alphaDry=1.0,
        betaHall=0.1,
        betaCarry=0.05,
        eqTiltDb=0.0,
        baselineResidual=0.02,
        carryIn=np.zeros(8, dtype=np.float32),
        carryOut=np.ones(8, dtype=np.float32),
        diag0=np.full(8, 0.5, dtype=np.float32),
    )
    with pytest.raises(FrozenInstanceError):
        nuis.alphaDry = 2.0  # type: ignore[misc]
    with pytest.raises(ValueError, match="read-only"):
        nuis.carryIn[0] = 9.0
    with pytest.raises(ValueError, match="read-only"):
        nuis.carryOut[0] = 9.0
    assert nuis.diag0 is not None
    with pytest.raises(ValueError, match="read-only"):
        nuis.diag0[0] = 9.0


def test_rf15_r2_05_open_run_cleans_tempdir_on_post_init_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """[RF15 / R2-05 HIGH] openRun must deterministically call tmpHandle.cleanup() when StateTensor.__post_init__ raises."""
    stMod = sys.modules["engine.coupled.StateTensor"]
    origTmpDir = stMod.tempfile.TemporaryDirectory
    cleanupCalls: list[str] = []

    class _TrackedTmpDir:
        def __init__(self, *args, **kwargs):
            self._inner = origTmpDir(*args, **kwargs)
            self.name = self._inner.name

        def cleanup(self) -> None:
            cleanupCalls.append(self.name)
            self._inner.cleanup()

    monkeypatch.setattr(stMod.tempfile, "TemporaryDirectory", _TrackedTmpDir)
    with pytest.raises(ValueError):
        with StateTensor.openRun("leak_guard", sampleRate=0, scratchRoot=tmp_path):
            pass
    assert len(cleanupCalls) == 1, f"openRun did not explicitly call tmpHandle.cleanup(): {cleanupCalls}"
    leaked = list(tmp_path.glob("smm_z_leak_guard_*"))
    assert not leaked, f"openRun leaked temp directory on __post_init__ error: {leaked}"


def test_rf15_r2_06_state_tensor_finiteness_and_nyquist_guards() -> None:
    """[RF15 / R2-06 HIGH] StateTensor.__post_init__ must reject NaN/Inf floats and codecBandwidthHz > Nyquist."""
    badKwargs = [
        {"durationSec": float("nan")},
        {"durationSec": float("inf")},
        {"leadInSec": float("nan")},
        {"tuningCents": float("nan")},
        {"tuningCents": float("-inf")},
        {"codecBandwidthHz": float("nan")},
        {"codecBandwidthHz": float("inf")},
        {"codecBandwidthHz": 25000.0},  # > Nyquist (22050.0 Hz at 44100 Hz)
        {"transkunHopSec": float("nan")},
        {"eigenFrameSec": float("inf")},
    ]
    for kw in badKwargs:
        with pytest.raises(ValueError):
            StateTensor(runId="bad_float", **kw)  # type: ignore[arg-type]


def test_rf15_r2_07_r2_08_r2_09_scratch_warning_nuisance_bounds_and_memmap_collision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[RF15 / R2-07, R2-08, R2-09] _resolveScratchBase logs warning on OSError; FrozenBarNuisance validates bounds/finiteness; allocateMemmap rejects sanitized collisions."""
    import logging

    # R2-07: Unwritable SAVEMYMUSIC_SCRATCH_DIR (occupied by a regular file) warns explicitly and falls back
    blockerFile = tmp_path / "not_a_dir"
    blockerFile.write_text("file", encoding="utf-8")
    monkeypatch.setenv("SAVEMYMUSIC_SCRATCH_DIR", str(blockerFile))
    stMod = sys.modules["engine.coupled.StateTensor"]
    monkeypatch.setattr(stMod.tempfile, "gettempdir", lambda: str(tmp_path / "fallback_tmp"))
    with caplog.at_level(logging.WARNING, logger="engine.coupled.StateTensor"):
        resolved = _resolveScratchBase(None)
    assert resolved == tmp_path / "fallback_tmp" / "savemymusic_state_tensor"
    assert any("SAVEMYMUSIC_SCRATCH_DIR" in rec.message for rec in caplog.records)

    # R2-08: FrozenBarNuisance validates measureNumber>=1, endSec>startSec, and finiteness of scalars & arrays
    baseNuis = dict(
        measureNumber=1, startSec=0.0, endSec=2.0, alphaDry=1.0, betaHall=0.1,
        betaCarry=0.05, eqTiltDb=0.0, baselineResidual=0.02,
        carryIn=np.zeros(4, dtype=np.float32), carryOut=np.ones(4, dtype=np.float32),
    )
    for badOverride in (
        {"measureNumber": 0},
        {"measureNumber": True},
        {"startSec": -0.5},
        {"startSec": 2.0, "endSec": 2.0},
        {"alphaDry": float("nan")},
        {"baselineResidual": float("inf")},
        {"carryIn": np.array([0.0, np.nan, 0.0, 0.0], dtype=np.float32)},
        {"diag0": np.array([0.0, np.inf, 0.0, 0.0], dtype=np.float32)},
    ):
        with pytest.raises(ValueError):
            FrozenBarNuisance(**{**baseNuis, **badOverride})  # type: ignore[arg-type]

    # R2-09: allocateMemmap blocks distinct original names that sanitize to the same safeName
    with StateTensor.openRun("rf15_collision", scratchRoot=tmp_path) as z:
        mmA = z.allocateMemmap("seg/1", shape=(2, 2), dtype=np.float32)
        mmA[...] = 7.0
        with pytest.raises(ValueError, match="collision"):
            z.allocateMemmap("seg:1", shape=(2, 2), dtype=np.float32)
        # Re-allocating the exact SAME original name remains allowed
        mmRe = z.allocateMemmap("seg/1", shape=(3, 3), dtype=np.float32)
        assert mmRe.shape == (3, 3)


def test_rf4_02_sample_rate_16k_default_nyquist_bandwidth_and_explicit_guard(tmp_path: Path) -> None:
    """[RF4-02] Default codecBandwidthHz resolves to 0.5*sampleRate (8000 Hz at 16 kHz) while explicit >Nyquist still raises."""
    z16 = StateTensor(runId="sr16k", sampleRate=16000)
    assert z16.codecBandwidthHz == pytest.approx(8000.0)

    with StateTensor.openRun("sr16k_run", sampleRate=16000, durationSec=6.0, scratchRoot=tmp_path) as zRun:
        assert zRun.codecBandwidthHz == pytest.approx(8000.0)

    with pytest.raises(ValueError, match="codecBandwidthHz"):
        StateTensor(runId="sr16k_bad", sampleRate=16000, codecBandwidthHz=8001.0)
    with pytest.raises(ValueError, match="codecBandwidthHz"):
        with StateTensor.openRun("sr16k_bad_run", sampleRate=16000, codecBandwidthHz=22050.0, scratchRoot=tmp_path):
            pass

