from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.Config import StructureConfig
from engine.ingress.FFmpegLoader import detectAudioLeadInSec
from engine.Schema import SegmentStructure, StructureMap
from engine.structure.BeatTracker import (
    DynamicBeatResult,
    mapTimeToFractionalBeat,
    trackDynamicBeatsAndTempo,
)
from engine.structure.FormAnalyzer import analyzeMusicalForm, detectOctaveShifts
from engine.structure.KeyDetector import detectKey, detectKeyFromNotes, detectLocalBarKeysViterbi
from engine.structure.MeterTempo import buildOverlappingWindows, estimateTempoAndMeter
from engine.structure.SilenceSegmenter import segmentBySilence


def analyzeStructure(
    audio: np.ndarray,
    sampleRate: int,
    sourcePath: str | Path,
    cfg: StructureConfig | None = None,
) -> StructureMap:
    """Run silence splitting, tempo/meter tracking, overlapping windows, and key detection."""
    scfg = cfg or StructureConfig()
    durationSec = float(len(audio)) / float(sampleRate) if len(audio) else 0.0

    rawIntervals = segmentBySilence(
        audio=audio,
        sampleRate=sampleRate,
        minSilenceSec=scfg.silenceMinDurationSec,
        thresholdDbfs=scfg.silenceThresholdDbfs,
        minSegmentSec=scfg.minSegmentDurationSec,
    )

    segments: list[SegmentStructure] = []
    for idx, (segStart, segEnd) in enumerate(rawIntervals):
        s0 = max(0, int(round(segStart * sampleRate)))
        s1 = min(len(audio), int(round(segEnd * sampleRate)))
        segAudio = audio[s0:s1]

        tempoBpm, timeSigNum, timeSigDen, beatTimesRel = estimateTempoAndMeter(
            audio=segAudio,
            sampleRate=sampleRate,
            defaultBpm=scfg.defaultBpm,
            bpmMin=scfg.bpmMin,
            bpmMax=scfg.bpmMax,
        )
        beatTimesAbs = [round(segStart + bt, 4) for bt in beatTimesRel]
        windows = buildOverlappingWindows(
            segmentStartSec=segStart,
            segmentEndSec=segEnd,
            tempoBpm=tempoBpm,
            timeSigNum=timeSigNum,
            timeSigDen=timeSigDen,
            hopBeats=scfg.windowOverlapHopBeats,
        )
        tonic, mode, fifths, conf = detectKey(segAudio, sampleRate)

        segments.append(
            SegmentStructure(
                segmentIndex=idx,
                startSec=round(segStart, 4),
                endSec=round(segEnd, 4),
                tempoBpm=round(tempoBpm, 2),
                timeSigNum=timeSigNum,
                timeSigDen=timeSigDen,
                keyTonic=tonic,
                keyMode=mode,
                keyFifths=fifths,
                keyConfidence=round(conf, 4),
                beatTimesSec=beatTimesAbs,
                windows=windows,
            )
        )

    # Global summary weighted by longest segment
    leadInSec = detectAudioLeadInSec(audio=audio, sampleRate=sampleRate)
    primary = max(segments, key=lambda s: s.durationSec) if segments else None
    return StructureMap(
        sourcePath=Path(sourcePath),
        durationSec=round(durationSec, 4),
        sampleRate=sampleRate,
        globalTempoBpm=primary.tempoBpm if primary else scfg.defaultBpm,
        globalTimeSigNum=primary.timeSigNum if primary else 4,
        globalTimeSigDen=primary.timeSigDen if primary else 4,
        globalKeyTonic=primary.keyTonic if primary else "C",
        globalKeyMode=primary.keyMode if primary else "major",
        globalKeyFifths=primary.keyFifths if primary else 0,
        leadInSec=round(float(leadInSec), 4),
        segments=segments,
    )


__all__ = [
    "analyzeMusicalForm",
    "analyzeStructure",
    "detectOctaveShifts",
    "segmentBySilence",
    "estimateTempoAndMeter",
    "buildOverlappingWindows",
    "detectKey",
    "detectKeyFromNotes",
    "detectLocalBarKeysViterbi",
    "DynamicBeatResult",
    "trackDynamicBeatsAndTempo",
    "mapTimeToFractionalBeat",
]
