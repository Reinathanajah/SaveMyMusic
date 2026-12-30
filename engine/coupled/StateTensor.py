from __future__ import annotations

import logging
import math
import os
import re
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from engine.SchemaBase import CodecMetadataVersion

logger = logging.getLogger(__name__)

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
    "ornamentLedger": "OrnamentPromoter",
    "motifLedger": "FormAnalyzer",
    "dnaPrior": "DNASolver",
    "busBaseline": "DualClockBus",
    "ropeResidualOverrides": "HybridRefiner",
    "t5Fusion": "PosteriorAttributeFuser",
    "mixerSolution": "DynamicMixerSolver",
    "excCurveLDyn": "GlobalController",
    "symbolicRegimeLedger": "SymbolicLexicon",
    "eigenReport": "EigenNewton",
    "trackAPreQuant": "Pipeline.dualOutput",
}

DEFAULT_SCRATCH_DIR = Path(tempfile.gettempdir()) / "savemymusic_state_tensor"
_FP16_MAX_FINITE = float(np.finfo(np.float16).max)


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
    s0Cal: float | None = None


@dataclass(frozen=True)
class T5FusionSummary:
    applied: bool = False
    soloPianoMode: bool = False
    notesProcessed: int = 0
    onsetsRefined: int = 0
    meanAbsOnsetShiftMs: float = 0.0
    dualOffsetsSplit: int = 0
    hallTailsTrimmed: int = 0
    velocitiesFused: int = 0
    fusedPosteriors: tuple[NotePosteriorRecord, ...] = ()
    acousticOffsetsSec: tuple[float, ...] = ()


def _coerceT5FusionSummary(value: Any) -> T5FusionSummary:
    if isinstance(value, T5FusionSummary):
        return value
    if isinstance(value, dict) or not (hasattr(value, "notesProcessed") and hasattr(value, "onsetsRefined")):
        raise TypeError(f"Slot 't5Fusion' requires T5FusionSummary, got {type(value).__name__}")
    return T5FusionSummary(
        applied=True,
        soloPianoMode=True,
        notesProcessed=int(value.notesProcessed),
        onsetsRefined=int(value.onsetsRefined),
        meanAbsOnsetShiftMs=float(getattr(value, "meanAbsOnsetShiftMs", 0.0)),
        dualOffsetsSplit=int(getattr(value, "dualOffsetsSplit", 0)),
        hallTailsTrimmed=int(getattr(value, "hallTailsTrimmed", 0)),
        velocitiesFused=int(getattr(value, "velocitiesFused", 0)),
        fusedPosteriors=tuple(getattr(value, "fusedPosteriors", ()) or ()),
        acousticOffsetsSec=tuple(float(v) for v in (getattr(value, "acousticOffsetsSec", ()) or ())),
    )


def normalizeCalibratedS0(
    rawS0: float,
    stateTensor: Any = None,
    *,
    s0Temperature: float | None = None,
    s0Bias: float | None = None,
) -> float:
    temp = float(s0Temperature) if s0Temperature is not None else float(getattr(stateTensor, "s0Temperature", 1.0))
    bias = float(s0Bias) if s0Bias is not None else float(getattr(stateTensor, "s0Bias", 0.0))
    if not (math.isfinite(float(rawS0)) and math.isfinite(temp) and math.isfinite(bias)):
        raise ValueError(f"Non-finite S0 calibration inputs: rawS0={rawS0}, temp={temp}, bias={bias}")
    return (float(rawS0) - bias) / max(1e-3, temp)


def _freezeFiniteArray(arr: np.ndarray, name: str) -> np.ndarray:
    copyArr = np.array(arr, copy=True)
    if not np.all(np.isfinite(copyArr)):
        raise ValueError(f"FrozenBarNuisance.{name} contains non-finite values (NaN or Inf)")
    copyArr.flags.writeable = False
    return copyArr


@dataclass(frozen=True)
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

    def __post_init__(self) -> None:
        if isinstance(self.measureNumber, bool) or int(self.measureNumber) < 1:
            raise ValueError(f"measureNumber must be >= 1, got {self.measureNumber!r}")
        scalars = (
            ("startSec", self.startSec), ("endSec", self.endSec), ("alphaDry", self.alphaDry),
            ("betaHall", self.betaHall), ("betaCarry", self.betaCarry),
            ("eqTiltDb", self.eqTiltDb), ("baselineResidual", self.baselineResidual),
        )
        for fname, val in scalars:
            if not math.isfinite(float(val)):
                raise ValueError(f"FrozenBarNuisance.{fname} must be finite, got {val}")
        if float(self.startSec) < 0.0 or float(self.endSec) <= float(self.startSec):
            raise ValueError(f"Invalid bar span: startSec={self.startSec}, endSec={self.endSec}")
        object.__setattr__(self, "carryIn", _freezeFiniteArray(self.carryIn, "carryIn"))
        object.__setattr__(self, "carryOut", _freezeFiniteArray(self.carryOut, "carryOut"))
        if self.diag0 is not None:
            object.__setattr__(self, "diag0", _freezeFiniteArray(self.diag0, "diag0"))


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


def _resolveScratchBase(scratchRoot: Path | None) -> Path:
    if scratchRoot is not None:
        target = Path(scratchRoot)
        target.mkdir(parents=True, exist_ok=True)
        return target
    envScratch = os.environ.get("SAVEMYMUSIC_SCRATCH_DIR", "").strip()
    if envScratch:
        envTarget = Path(envScratch)
        try:
            envTarget.mkdir(parents=True, exist_ok=True)
            return envTarget
        except OSError as exc:
            logger.warning(
                "SAVEMYMUSIC_SCRATCH_DIR '%s' is unwritable (%s); falling back to portable system temp.",
                envTarget,
                exc,
            )
    portable = Path(tempfile.gettempdir()) / "savemymusic_state_tensor"
    portable.mkdir(parents=True, exist_ok=True)
    return portable


def _closeMemmapHandle(mm: np.memmap, *, flush: bool = False) -> None:
    if flush:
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
    codecBandwidthHz: float | None = None
    primaryArchetype: str = "hammered_plucked_poly"
    tempDir: Path | None = None
    transkunSegments: dict[int, TranskunSegmentCacheEntry] = field(default_factory=dict)
    yourmt3Segments: dict[int, str] = field(default_factory=dict)
    posteriors: list[NotePosteriorRecord] = field(default_factory=list)
    beatClock: BeatClockLedger | None = None
    motifLedger: MotifLedger | None = None
    busBaseline: dict[int, FrozenBarNuisance] = field(default_factory=dict)
    transkunFrameS0: np.ndarray | None = None
    transkunHopSamples: int = 1024
    transkunHopSec: float = 0.0
    transkunTimeScale: float = 1.0
    s0Temperature: float = 1.0
    s0Bias: float = 0.0
    yourmt3CodecMeta: CodecMetadataVersion | None = None
    eigenPitchEnergy: np.ndarray | None = None
    cqtHopLength: int = 512
    eigenFrameSec: float = 0.0
    dnaSiblingConflictProbes: list[dict[str, Any]] = field(default_factory=list)
    dereverbedProfile: Any = None
    activeD1Backends: tuple[str, ...] = ()
    s0ConditionedParams: dict[str, float] = field(default_factory=dict)
    enablePreUpCache: bool = True
    slots: dict[str, Any] = field(default_factory=dict)
    _transkunTimeScaleExplicit: bool = field(default=False, repr=False)
    _writtenSlots: dict[str, str] = field(default_factory=dict, repr=False)
    _readSlots: dict[str, set[str]] = field(default_factory=dict, repr=False)
    _slotReadCounts: dict[str, int] = field(default_factory=dict, repr=False)
    _memmaps: dict[str, np.memmap] = field(default_factory=dict, repr=False)
    _memmapOriginals: dict[str, str] = field(default_factory=dict, repr=False)
    _tmpHandle: tempfile.TemporaryDirectory[str] | None = field(default=None, repr=False)
    _closed: bool = field(default=False, repr=False)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "transkunTimeScale":
            v = float(value)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"StateTensor.transkunTimeScale must be finite and > 0, got {value}")
            object.__setattr__(self, name, v)
            if "_closed" in self.__dict__:
                object.__setattr__(self, "_transkunTimeScaleExplicit", True)
            return
        if name == "s0Temperature":
            v = float(value)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"StateTensor.s0Temperature must be finite and > 0, got {value}")
            object.__setattr__(self, name, v)
            return
        if name == "s0Bias":
            v = float(value)
            if not math.isfinite(v):
                raise ValueError(f"StateTensor.s0Bias must be finite, got {value}")
            object.__setattr__(self, name, v)
            return
        object.__setattr__(self, name, value)

    def _validateFloatFields(self) -> None:
        for fname, val in (
            ("durationSec", self.durationSec), ("leadInSec", self.leadInSec),
            ("tuningCents", self.tuningCents), ("codecBandwidthHz", self.codecBandwidthHz),
            ("transkunHopSec", self.transkunHopSec), ("eigenFrameSec", self.eigenFrameSec),
            ("transkunTimeScale", self.transkunTimeScale),
            ("s0Temperature", self.s0Temperature), ("s0Bias", self.s0Bias),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"StateTensor.{fname} must be finite, got {val}")

    def __post_init__(self) -> None:
        if isinstance(self.sampleRate, bool) or self.sampleRate <= 0:
            raise ValueError(f"sampleRate must be > 0, got {self.sampleRate}")
        nyquistHz = 0.5 * float(self.sampleRate)
        if self.codecBandwidthHz is None:
            self.codecBandwidthHz = nyquistHz
        self._validateFloatFields()
        if self.durationSec < 0.0 or self.leadInSec < 0.0:
            raise ValueError("durationSec and leadInSec must be >= 0.0")
        if not (0.0 < float(self.codecBandwidthHz) <= nyquistHz):
            raise ValueError(
                f"codecBandwidthHz must satisfy 0 < bw <= {nyquistHz} Hz, got {self.codecBandwidthHz}"
            )
        if self.transkunHopSamples <= 0 or self.cqtHopLength <= 0:
            raise ValueError("transkunHopSamples and cqtHopLength must be > 0")
        if self.transkunHopSec <= 0.0:
            self.transkunHopSec = float(self.transkunHopSamples) / float(self.sampleRate)
        if self.eigenFrameSec <= 0.0:
            self.eigenFrameSec = float(self.cqtHopLength) / float(self.sampleRate)

    def _ensureOpen(self) -> None:
        if self._closed:
            raise RuntimeError("StateTensor is closed")

    @classmethod
    @contextmanager
    def openRun(
        cls,
        runId: str,
        sampleRate: int = 44100,
        durationSec: float = 0.0,
        leadInSec: float = 0.0,
        tuningCents: float = 0.0,
        codecBandwidthHz: float | None = None,
        primaryArchetype: str = "hammered_plucked_poly",
        scratchRoot: Path | None = None,
        transkunHopSamples: int = 1024,
        cqtHopLength: int = 512,
        transkunTimeScale: float | None = None,
        enablePreUpCache: bool = True,
    ) -> Iterator[StateTensor]:
        """Open run-local StateTensor backed by an auto-cleaned portable memmap directory."""
        safeId = re.sub(r"[^A-Za-z0-9_.-]+", "_", runId)[:40] or "run"
        baseDir = _resolveScratchBase(scratchRoot)
        tmpHandle = tempfile.TemporaryDirectory(prefix=f"smm_z_{safeId}_", dir=str(baseDir))
        try:
            z = cls(
                runId=runId, sampleRate=int(sampleRate), durationSec=float(durationSec),
                leadInSec=float(leadInSec), tuningCents=float(tuningCents),
                codecBandwidthHz=codecBandwidthHz, primaryArchetype=primaryArchetype,
                tempDir=Path(tmpHandle.name), transkunHopSamples=int(transkunHopSamples),
                cqtHopLength=int(cqtHopLength),
                transkunTimeScale=1.0 if transkunTimeScale is None else float(transkunTimeScale),
                enablePreUpCache=bool(enablePreUpCache),
                _transkunTimeScaleExplicit=transkunTimeScale is not None,
                _tmpHandle=tmpHandle,
            )
        except Exception:
            tmpHandle.cleanup()
            raise
        try:
            yield z
        finally:
            z.close()

    def commitSlot(self, slot: str, writer: str, value: Any) -> None:
        """Enforce single-writer SSA ownership on canonical StateTensor slots (fail-loud on WAW)."""
        self._ensureOpen()
        expected = SINGLE_WRITER_OWNERS.get(slot)
        if expected is None:
            raise KeyError(f"Unknown StateTensor slot: {slot!r}")
        if writer != expected:
            raise PermissionError(f"Slot {slot!r} owned by {expected!r}, not {writer!r}")
        if slot in self._writtenSlots:
            raise RuntimeError(f"SSA single-writer violation: slot {slot!r} already committed by {writer!r}")
        if slot == "t5Fusion":
            value = _coerceT5FusionSummary(value)
        self._writtenSlots[slot] = writer
        self.slots[slot] = value

    def readSlot(self, slot: str, reader: str) -> Any:
        """Enforce RAW ownership guard when reading a canonical StateTensor slot."""
        self._ensureOpen()
        if slot not in SINGLE_WRITER_OWNERS:
            raise KeyError(f"Unknown StateTensor slot: {slot!r}")
        if slot not in self._writtenSlots:
            raise RuntimeError(f"RAW hazard: reader {reader!r} attempted to read unwritten slot {slot!r}")
        self._readSlots.setdefault(slot, set()).add(reader)
        self._slotReadCounts[slot] = self._slotReadCounts.get(slot, 0) + 1
        return self.slots[slot]

    def slotAuditReport(self) -> dict[str, int]:
        """Return per-committed-slot read counts for SSA write-only slot auditing."""
        return {slot: self._slotReadCounts.get(slot, 0) for slot in self._writtenSlots}

    def allocateMemmap(self, name: str, shape: tuple[int, ...], dtype: Any = np.float32) -> np.memmap:
        self._ensureOpen()
        if self.tempDir is None:
            raise RuntimeError("StateTensor has no active run-local tempDir")
        normShape = tuple(int(d) for d in shape)
        if not normShape or any(d <= 0 for d in normShape):
            raise ValueError(f"Memmap shape dimensions must all be > 0, got {shape}")
        rawName = str(name)
        safeName = re.sub(r"[^A-Za-z0-9_.-]+", "_", rawName).strip("._")
        if not safeName:
            raise ValueError(f"Memmap name must be non-empty after sanitization, got {name!r}")
        prevOrigin = self._memmapOriginals.get(safeName)
        if prevOrigin is not None and prevOrigin != rawName:
            raise ValueError(
                f"Memmap name collision: {rawName!r} and {prevOrigin!r} both sanitize to {safeName!r}"
            )
        if safeName in self._memmaps:
            _closeMemmapHandle(self._memmaps.pop(safeName), flush=False)
        mm = np.memmap(self.tempDir / f"{safeName}.mmap", dtype=dtype, mode="w+", shape=normShape)
        self._memmaps[safeName] = mm
        self._memmapOriginals[safeName] = rawName
        return mm

    def storeTranskunPreUp(
        self, segIdx: int, hPreUp: np.ndarray, nFrames: int, beginTimeSec: float, forcedStartPos: Sequence[int]
    ) -> TranskunSegmentCacheEntry:
        """Store `hTarget_pre_up` strictly in `float32` (`[1, nSym, D, T_down]`, ~8.11 MB/seg)."""
        self._ensureOpen()
        if int(segIdx) < 0 or int(nFrames) <= 0 or not np.isfinite(float(beginTimeSec)):
            raise ValueError(f"Invalid Transkun segment metadata: segIdx={segIdx}, nFrames={nFrames}, begin={beginTimeSec}")
        arr = np.asarray(hPreUp, dtype=np.float32)
        arr = arr[None, ...] if arr.ndim == 3 else arr
        if arr.ndim != 4 or arr.shape[0] != 1 or any(d <= 0 for d in arr.shape):
            raise ValueError(f"Expected hTarget_pre_up shape [1, nSym, D, T_down] with dims > 0, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("hTarget_pre_up contains non-finite values (NaN or Inf)")
        shape4 = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]), int(arr.shape[3]))
        if not self.enablePreUpCache:
            entry = TranskunSegmentCacheEntry(
                int(segIdx), "", shape4, int(nFrames), float(beginTimeSec), tuple(int(v) for v in forcedStartPos)
            )
            self.transkunSegments[int(segIdx)] = entry
            return entry
        key = f"transkun_preup_seg{int(segIdx):04d}"
        mm = self.allocateMemmap(key, shape4, dtype=np.float32)
        mm[...] = arr
        mm.flush()
        entry = TranskunSegmentCacheEntry(
            int(segIdx), key, shape4, int(nFrames), float(beginTimeSec), tuple(int(v) for v in forcedStartPos)
        )
        self.transkunSegments[int(segIdx)] = entry
        return entry

    def loadTranskunPreUp(self, segIdx: int) -> np.ndarray:
        self._ensureOpen()
        return np.array(self._memmaps[self.transkunSegments[int(segIdx)].memmapKey], dtype=np.float32, copy=True)

    def storeYourmt3EncRaw(self, segIdx: int, encRaw: np.ndarray) -> str:
        """Store pre-`pre_decoder` YourMT3+ active latent pairs strictly in `float16` (finite & range-checked)."""
        self._ensureOpen()
        if int(segIdx) < 0:
            raise ValueError(f"segIdx must be >= 0, got {segIdx}")
        raw32 = np.asarray(encRaw, dtype=np.float32)
        if raw32.ndim < 3 or any(d <= 0 for d in raw32.shape):
            raise ValueError(f"Expected YourMT3+ enc_raw ndim >= 3 with dims > 0, got {raw32.shape}")
        if not np.all(np.isfinite(raw32)):
            raise ValueError("YourMT3+ enc_raw contains non-finite values (NaN or Inf)")
        maxAbs = float(np.max(np.abs(raw32)))
        if maxAbs > _FP16_MAX_FINITE:
            raise ValueError(
                f"YourMT3+ enc_raw exceeds float16 finite range ({_FP16_MAX_FINITE}): max_abs={maxAbs:.2f}"
            )
        arr = raw32.astype(np.float16)
        key = f"yourmt3_encraw_seg{int(segIdx):04d}"
        mm = self.allocateMemmap(key, tuple(int(d) for d in arr.shape), dtype=np.float16)
        mm[...] = arr
        mm.flush()
        self.yourmt3Segments[int(segIdx)] = key
        return key

    def loadYourmt3EncRaw(self, segIdx: int) -> np.ndarray:
        self._ensureOpen()
        return np.array(self._memmaps[self.yourmt3Segments[int(segIdx)]], dtype=np.float16, copy=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        closeErrors: list[Exception] = []
        try:
            for mm in list(self._memmaps.values()):
                try:
                    _closeMemmapHandle(mm, flush=False)
                except OSError as exc:
                    closeErrors.append(exc)
            self._memmaps.clear()
            self._memmapOriginals.clear()
        finally:
            if self._tmpHandle is not None:
                self._tmpHandle.cleanup()
                self._tmpHandle = None
        if closeErrors:
            raise closeErrors[0]
