"""Coupled 3-Way Bus shared state, neural cache bridges, and verification utilities."""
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
from engine.coupled.ScoreMotifGraph import (  # noqa: F401
    FO_MIN_CHROMA_COS,
    FO_MIN_LRS,
    HUB_MAX_DF,
    HUB_MIN_DF,
    ScoreMotifGraph,
    buildScoreMotifGraph,
    buildScoreMotifGraphFromArrays,
    encodeContourQ5Key,
    encodeExactQ4Key,
)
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
# UrtextArbitrator deactivated non-destructively (preserved dormant; import directly from engine.coupled.UrtextArbitrator if reactivated):
# from engine.coupled.UrtextArbitrator import (  # noqa: F401
#     IDIOM_PRIOR_TABLE,
#     IdiomPriorTuple,
#     UrtextArbitrationResult,
#     UrtextEditRecord,
#     arbitrateUrtextGraph,
#     computeBarBounds,
#     resolveIdiomPriors,
# )
from engine.coupled.YourMT3CacheBridge import (  # noqa: F401
    YourMT3DecodeResult,
    buildYourmt3CacheKey,
    captureTemporalMoeEntropy,
    decodeFromCachedEncRaw,
    encodeBatchWithMoeEntropy,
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
