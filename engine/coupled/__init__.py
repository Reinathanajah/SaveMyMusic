"""Coupled neural cache bridges, posterior fuser, and StateTensor."""
from __future__ import annotations

from engine.coupled.PosteriorAttributeFuser import (  # noqa: F401
    T5FusionReport,
    applyT5OnsetAndDualOffsetFusion,
    computeDualOffsetsA7,
    fuseVelocityA9A20,
    indexPosteriorsByPitch,
    matchPosteriorRecord,
    refineOnsetA9A3,
)
from engine.coupled.StateTensor import (  # noqa: F401
    NotePosteriorRecord,
    StateTensor,
    T5FusionSummary,
)
from engine.coupled.TranskunCacheBridge import (  # noqa: F401
    SegmentDecodeBundle,
    computeCalibratedIntervalPosteriors,
    extractSegmentWithPreUpCache,
    transcribeWithCacheAndPosteriors,
)
from engine.coupled.YourMT3CacheBridge import (  # noqa: F401
    YourMT3DecodeResult,
    buildYourmt3CacheKey,
    decodeFromCachedEncRaw,
    transcribeYourmt3WithCache,
)
from engine.coupled.YourMT3LogitController import (  # noqa: F401
    TRAINED_MT3_FULL_PLUS_PROGRAMS,
    CodecTokenLayout,
    SlotConstraint,
    YourMT3GrammarFsmController,
    buildPresetSlotConstraints,
    selectActiveChannelsForPreset,
)
