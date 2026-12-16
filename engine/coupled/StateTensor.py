from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Canonical Single-Writer SSA ownership contract (0 RAW/WAR/WAW hazards across the 12-wave graph).
SINGLE_WRITER_OWNERS: dict[str, str] = {
    "audioMeta": "Pipeline.ingress",
    "structurePre": "StructureAnalyzer",
    "hotSpectralDb": "HotSpectralDB",
    "routingPlan": "RoutingPolicy",
    "transkunCache": "TranskunCacheBridge",
    "yourmt3Cache": "YourMT3CacheBridge",
    "posteriors": "NeuralFrontend",
    "beatClockLedger": "BeatTracker",
    "motifLedger": "FormAnalyzer",
    "dnaPrior": "DNASolver",
    "busBaseline": "DualClockBus",
    "ropeResidualOverrides": "HybridRefiner",
    "t5Fusion": "PosteriorAttributeFuser",
    "mixerSolution": "DynamicMixerSolver",
    "eigenReport": "EigenNewton",
    "trackAPreQuant": "Pipeline.dualOutput",
}

DEFAULT_SCRATCH_DIR = Path("D:/SaveMyMusicScratch/state_tensor")


@dataclass(frozen=True)
class TranskunSegmentCacheEntry:
    segIdx: int
    memmapKey: str
    shape: tuple[int, int, int, int]
    nFrames: int
    beginTimeSec: float
    forcedStartPos: tuple[int, ...]


@dataclass(frozen=True)
class NotePosteriorRecord:
    midiPitch: int
    onsetSec: float
    offsetSec: float
    acousticOffsetSec: float
    notatedOffsetSec: float
    pOnset: float
    pActive: float
    hBound: float
    s0Nat: float
    velocityMean: float
    velocityEntropy: float = 0.0


@dataclass
class FrozenBarNuisance:
    measureNumber: int
    startSec: float
    endSec: float
    alphaDry: float
    betaHall: float
    betaCarry: float
    eqTiltDb: float
    baselineResidual: float
    carryIn: np.ndarray
    carryOut: np.ndarray
    diag0: np.ndarray | None = None


@dataclass
class BeatClockLedger:
    barBounds: list[tuple[int, float, float]] = field(default_factory=list)
    beatTimesSec: list[float] = field(default_factory=list)
    downbeatBeatIndices: list[int] = field(default_factory=list)
    totalMeasuresA: int | None = None


@dataclass
class MotifLedger:
    barFeats16: np.ndarray | None = None
    ssm: np.ndarray | None = None
    motifGraph: Any | None = None


def _resolveScratchBase(scratchRoot: Path | None) -> Path | None:
    target = scratchRoot if scratchRoot is not None else (DEFAULT_SCRATCH_DIR if Path("D:/").exists() else None)
    if target is not None:
        target.mkdir(parents=True, exist_ok=True)
    return target


def _closeMemmapHandle(mm: np.memmap) -> None:
    mm.flush()
    baseMmap = getattr(mm, "_mmap", None)
    if baseMmap is not None:
        baseMmap.close()


@dataclass
class StateTensor:
    """Lean run-local channel carrier (`StateTensor Z`) with auto-cleaned `np.memmap` scratch."""

    runId: str
    sampleRate: int = 44100
    durationSec: float = 0.0
    leadInSec: float = 0.0
    tuningCents: float = 0.0
    codecBandwidthHz: float = 22050.0
    primaryArchetype: str = "hammered_plucked_poly"
    tempDir: Path | None = None
    transkunSegments: dict[int, TranskunSegmentCacheEntry] = field(default_factory=dict)
    yourmt3Segments: dict[int, str] = field(default_factory=dict)
    posteriors: list[NotePosteriorRecord] = field(default_factory=list)
    beatClock: BeatClockLedger | None = None
    motifLedger: MotifLedger | None = None
    busBaseline: dict[int, FrozenBarNuisance] = field(default_factory=dict)
    transkunFrameS0: np.ndarray | None = None  # float16[88, T_tk] (MIDI 21..108, exact p2sym map)
    transkunHopSec: float = 1024.0 / 44100.0
    eigenPitchEnergy: np.ndarray | None = None  # float16[2, 88, T_cqt] ([0]=obs, [1]=pred)
    eigenFrameSec: float = 512.0 / 44100.0
    slots: dict[str, Any] = field(default_factory=dict)
    _writtenSlots: dict[str, str] = field(default_factory=dict, repr=False)
    _memmaps: dict[str, np.memmap] = field(default_factory=dict, repr=False)
    _tmpHandle: tempfile.TemporaryDirectory[str] | None = field(default=None, repr=False)
    _closed: bool = field(default=False, repr=False)

    @classmethod
    @contextmanager
    def openRun(
        cls,
        runId: str,
        sampleRate: int = 44100,
        durationSec: float = 0.0,
        leadInSec: float = 0.0,
        tuningCents: float = 0.0,
        codecBandwidthHz: float = 22050.0,
        primaryArchetype: str = "hammered_plucked_poly",
        scratchRoot: Path | None = None,
    ) -> Iterator[StateTensor]:
        """Open run-local StateTensor backed by an auto-cleaned memmap directory on `D:\\`."""
        safeId = re.sub(r"[^A-Za-z0-9_.-]+", "_", runId)[:40] or "run"
        baseDir = _resolveScratchBase(scratchRoot)
        tmpHandle = tempfile.TemporaryDirectory(
            prefix=f"smm_z_{safeId}_", dir=str(baseDir) if baseDir is not None else None
        )
        z = cls(
            runId=runId, sampleRate=int(sampleRate), durationSec=float(durationSec),
            leadInSec=float(leadInSec), tuningCents=float(tuningCents),
            codecBandwidthHz=float(codecBandwidthHz), primaryArchetype=primaryArchetype,
            tempDir=Path(tmpHandle.name), _tmpHandle=tmpHandle,
        )
        try:
            yield z
        finally:
            z.close()

    def commitSlot(self, slot: str, writer: str, value: Any) -> None:
        """Enforce single-writer SSA ownership on canonical StateTensor slots (fail-loud on WAW)."""
        expected = SINGLE_WRITER_OWNERS.get(slot)
        if expected is None:
            raise KeyError(f"Unknown StateTensor slot: {slot!r}")
        if writer != expected:
            raise PermissionError(f"Slot {slot!r} owned by {expected!r}, not {writer!r}")
        if slot in self._writtenSlots:
            raise RuntimeError(f"SSA single-writer violation: slot {slot!r} already committed by {writer!r}")
        self._writtenSlots[slot] = writer
        self.slots[slot] = value

    def allocateMemmap(self, name: str, shape: tuple[int, ...], dtype: Any = np.float32) -> np.memmap:
        if self._closed or self.tempDir is None:
            raise RuntimeError("StateTensor is closed or has no active run-local tempDir")
        safeName = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        mm = np.memmap(self.tempDir / f"{safeName}.mmap", dtype=dtype, mode="w+", shape=shape)
        self._memmaps[safeName] = mm
        return mm

    def storeTranskunPreUp(
        self, segIdx: int, hPreUp: np.ndarray, nFrames: int, beginTimeSec: float, forcedStartPos: Sequence[int]
    ) -> TranskunSegmentCacheEntry:
        """Store `hTarget_pre_up` strictly in `float32` (`[1, 90, 256, T_down]`, ~8.11 MB/seg)."""
        arr = np.asarray(hPreUp, dtype=np.float32)
        arr = arr[None, ...] if arr.ndim == 3 else arr
        if arr.ndim != 4 or arr.shape[0] != 1:
            raise ValueError(f"Expected hTarget_pre_up shape [1, nSym, D, T_down], got {arr.shape}")
        key = f"transkun_preup_seg{int(segIdx):04d}"
        shape4 = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]), int(arr.shape[3]))
        mm = self.allocateMemmap(key, shape4, dtype=np.float32)
        mm[...] = arr
        mm.flush()
        entry = TranskunSegmentCacheEntry(
            int(segIdx), key, shape4, int(nFrames), float(beginTimeSec), tuple(int(v) for v in forcedStartPos)
        )
        self.transkunSegments[int(segIdx)] = entry
        return entry

    def loadTranskunPreUp(self, segIdx: int) -> np.ndarray:
        return np.array(self._memmaps[self.transkunSegments[int(segIdx)].memmapKey], dtype=np.float32, copy=True)

    def storeYourmt3EncRaw(self, segIdx: int, encRaw: np.ndarray) -> str:
        """Store pre-`pre_decoder` YourMT3+ active latent pairs strictly in `float16`."""
        arr = np.asarray(encRaw, dtype=np.float16)
        if arr.ndim < 3:
            raise ValueError(f"Expected YourMT3+ enc_raw ndim >= 3, got {arr.shape}")
        key = f"yourmt3_encraw_seg{int(segIdx):04d}"
        mm = self.allocateMemmap(key, tuple(int(d) for d in arr.shape), dtype=np.float16)
        mm[...] = arr
        mm.flush()
        self.yourmt3Segments[int(segIdx)] = key
        return key

    def loadYourmt3EncRaw(self, segIdx: int) -> np.ndarray:
        return np.array(self._memmaps[self.yourmt3Segments[int(segIdx)]], dtype=np.float16, copy=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for mm in self._memmaps.values():
            _closeMemmapHandle(mm)
        self._memmaps.clear()
        if self._tmpHandle is not None:
            self._tmpHandle.cleanup()
            self._tmpHandle = None
        if self.tempDir is not None and self.tempDir.exists():
            os.rmdir(self.tempDir)
