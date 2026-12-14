"""Coupled 3-Way Bus shared state, neural cache bridges, and verification utilities."""
from __future__ import annotations

from engine.coupled.StateTensor import (  # noqa: F401
    SINGLE_WRITER_OWNERS,
    BeatClockLedger,
    FrozenBarNuisance,
    MotifLedger,
    NotePosteriorRecord,
    StateTensor,
    TranskunSegmentCacheEntry,
)
from engine.coupled.TranskunCacheBridge import (  # noqa: F401
    SegmentDecodeBundle,
    computeCalibratedIntervalPosteriors,
    extractSegmentWithPreUpCache,
    reconstructScoresFromPreUp,
    transcribeWithCacheAndPosteriors,
)
