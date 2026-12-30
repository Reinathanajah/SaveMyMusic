"""Minimal ingress structure builder and symbolic beat/key analysis exports."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.Config import StructureConfig
from engine.ingress.FFmpegLoader import detectAudioLeadInSec, toMonoFiniteFloat32
from engine.Schema import SegmentStructure, StructureMap
from engine.structure.BeatTracker import (
    DynamicBeatResult,
    mapTimeToFractionalBeat,
    trackDynamicBeatsAndTempo,
)
from engine.structure.KeyDetector import detectKeyFromNotes, detectLocalBarKeysViterbi


def _validateStructureSampleRate(sampleRate: int) -> int:
    if isinstance(sampleRate, bool) or not isinstance(sampleRate, (int, np.integer)) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be a positive int, got {sampleRate!r}")
    return int(sampleRate)


def analyzeStructure(
    audio: np.ndarray,
    sampleRate: int,
    sourcePath: str | Path,
    cfg: StructureConfig | None = None,
) -> StructureMap:
    """Compute lightweight ingress duration and lead-in timing prior to neural beat/key sync."""
    srInt = _validateStructureSampleRate(sampleRate)
    scfg = cfg or StructureConfig()
    monoAudio = toMonoFiniteFloat32(audio)
    durationSec = float(len(monoAudio)) / float(srInt) if len(monoAudio) else 0.0
    leadInSec = detectAudioLeadInSec(audio=monoAudio, sampleRate=srInt)
    defaultBpm = round(float(scfg.defaultBpm), 2)
    segments: list[SegmentStructure] = []
    if durationSec > 0.0:
        segments.append(
            SegmentStructure(
                segmentIndex=0,
                startSec=0.0,
                endSec=round(durationSec, 4),
                tempoBpm=defaultBpm,
                timeSigNum=4,
                timeSigDen=4,
                keyTonic="C",
                keyMode="major",
                keyFifths=0,
                keyConfidence=0.0,
                beatTimesSec=[],
                windows=[],
            )
        )
    return StructureMap(
        sourcePath=Path(sourcePath),
        durationSec=max(1e-4, round(durationSec, 4)),
        sampleRate=srInt,
        globalTempoBpm=defaultBpm,
        globalTimeSigNum=4,
        globalTimeSigDen=4,
        globalKeyTonic="C",
        globalKeyMode="major",
        globalKeyFifths=0,
        globalKeyConfidence=0.0,
        beatTimesSec=[],
        leadInSec=round(float(leadInSec), 4),
        segments=segments,
    )


__all__ = [
    "DynamicBeatResult",
    "analyzeStructure",
    "detectKeyFromNotes",
    "detectLocalBarKeysViterbi",
    "mapTimeToFractionalBeat",
    "trackDynamicBeatsAndTempo",
]
