"""Run-local carrier for neural posteriors, frame margins, and beat clock ledger."""
from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np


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
    acousticOffsetsSec: tuple[float, ...] = ()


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


@dataclass
class StateTensor:
    """Lean run-local carrier for neural posteriors, frame margins, and beat ledger."""

    runId: str
    sampleRate: int = 44100
    durationSec: float = 0.0
    leadInSec: float = 0.0
    tuningCents: float = 0.0
    codecBandwidthHz: float | None = None
    primaryArchetype: str = "hammered_plucked_poly"
    posteriors: list[NotePosteriorRecord] = field(default_factory=list)
    transkunFrameS0: np.ndarray | None = None
    transkunHopSamples: int = 1024
    transkunHopSec: float = 0.0
    transkunTimeScale: float = 1.0
    s0Temperature: float = 1.0
    s0Bias: float = 0.0
    cqtHopLength: int = 512
    t5Fusion: T5FusionSummary | None = None
    _closed: bool = field(default=False, repr=False)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "transkunTimeScale":
            v = float(value)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"StateTensor.transkunTimeScale must be finite and > 0, got {value}")
            object.__setattr__(self, name, v)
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

    def __post_init__(self) -> None:
        if isinstance(self.sampleRate, bool) or self.sampleRate <= 0:
            raise ValueError(f"sampleRate must be > 0, got {self.sampleRate}")
        nyquistHz = 0.5 * float(self.sampleRate)
        if self.codecBandwidthHz is None:
            self.codecBandwidthHz = nyquistHz
        numericChecks = (
            ("durationSec", self.durationSec),
            ("leadInSec", self.leadInSec),
            ("tuningCents", self.tuningCents),
            ("codecBandwidthHz", self.codecBandwidthHz),
            ("transkunHopSec", self.transkunHopSec),
            ("transkunTimeScale", self.transkunTimeScale),
            ("s0Temperature", self.s0Temperature),
            ("s0Bias", self.s0Bias),
        )
        for fname, val in numericChecks:
            if not math.isfinite(float(val)):
                raise ValueError(f"StateTensor.{fname} must be finite, got {val}")
        if self.durationSec < 0.0 or self.leadInSec < 0.0:
            raise ValueError("durationSec and leadInSec must be >= 0.0")
        if not (0.0 < float(self.codecBandwidthHz) <= nyquistHz):
            raise ValueError(f"codecBandwidthHz must satisfy 0 < bw <= {nyquistHz} Hz, got {self.codecBandwidthHz}")
        if self.transkunHopSamples <= 0 or self.cqtHopLength <= 0:
            raise ValueError("transkunHopSamples and cqtHopLength must be > 0")
        if self.transkunHopSec <= 0.0:
            self.transkunHopSec = float(self.transkunHopSamples) / float(self.sampleRate)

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
        transkunHopSamples: int = 1024,
        cqtHopLength: int = 512,
        transkunTimeScale: float | None = None,
    ) -> Iterator[StateTensor]:
        z = cls(
            runId=runId,
            sampleRate=int(sampleRate),
            durationSec=float(durationSec),
            leadInSec=float(leadInSec),
            tuningCents=float(tuningCents),
            codecBandwidthHz=codecBandwidthHz,
            primaryArchetype=primaryArchetype,
            transkunHopSamples=int(transkunHopSamples),
            cqtHopLength=int(cqtHopLength),
            transkunTimeScale=1.0 if transkunTimeScale is None else float(transkunTimeScale),
        )
        try:
            yield z
        finally:
            z.close()

    def close(self) -> None:
        self._closed = True
