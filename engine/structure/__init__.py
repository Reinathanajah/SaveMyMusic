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
from engine.structure.MeterTempo import (
    _prepareMonoFloatAudio,
    buildOverlappingWindows,
    estimateTempoAndMeter,
)
from engine.structure.SilenceSegmenter import segmentBySilence


def _validateStructureSampleRate(sampleRate: int) -> int:
    if isinstance(sampleRate, bool) or not isinstance(sampleRate, (int, np.integer)) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be a positive int, got {sampleRate!r}")
    return int(sampleRate)


def _assembleStructureMap(
    sourcePath: str | Path,
    durationSec: float,
    srInt: int,
    scfg: StructureConfig,
    segments: list[SegmentStructure],
    leadInSec: float,
) -> StructureMap:
    primary = max(segments, key=lambda s: s.durationSec) if segments else None
    allBeats = sorted(bt for s in segments for bt in s.beatTimesSec)
    return StructureMap(
        sourcePath=Path(sourcePath),
        durationSec=round(durationSec, 4),
        sampleRate=srInt,
        globalTempoBpm=primary.tempoBpm if primary else scfg.defaultBpm,
        globalTimeSigNum=primary.timeSigNum if primary else 4,
        globalTimeSigDen=primary.timeSigDen if primary else 4,
        globalKeyTonic=primary.keyTonic if primary else "C",
        globalKeyMode=primary.keyMode if primary else "major",
        globalKeyFifths=primary.keyFifths if primary else 0,
        globalKeyConfidence=primary.keyConfidence if primary else 0.0,
        beatTimesSec=allBeats,
        leadInSec=round(float(leadInSec), 4),
        segments=segments,
    )


def analyzeStructure(
    audio: np.ndarray,
    sampleRate: int,
    sourcePath: str | Path,
    cfg: StructureConfig | None = None,
    *,
    skipBeatAndKey: bool = False,
) -> StructureMap:
    """Run silence splitting, lead-in probing, and (unless `skipBeatAndKey=True`) tempo/meter/key analysis."""
    srInt = _validateStructureSampleRate(sampleRate)
    scfg = cfg or StructureConfig()
    monoAudio = _prepareMonoFloatAudio(audio)
    durationSec = float(len(monoAudio)) / float(srInt) if len(monoAudio) else 0.0

    rawIntervals = segmentBySilence(
        audio=monoAudio,
        sampleRate=srInt,
        minSilenceSec=scfg.silenceMinDurationSec,
        thresholdDbfs=scfg.silenceThresholdDbfs,
        minSegmentSec=scfg.minSegmentDurationSec,
    )

    segments: list[SegmentStructure] = []
    for idx, (segStart, segEnd) in enumerate(rawIntervals):
        if skipBeatAndKey:
            segments.append(
                SegmentStructure(
                    segmentIndex=idx, startSec=round(segStart, 4), endSec=round(segEnd, 4),
                    tempoBpm=round(float(scfg.defaultBpm), 2), timeSigNum=4, timeSigDen=4,
                    keyTonic="C", keyMode="major", keyFifths=0, keyConfidence=0.0,
                    beatTimesSec=[], windows=[],
                )
            )
            continue
        s0 = max(0, int(round(segStart * srInt)))
        s1 = min(len(monoAudio), int(round(segEnd * srInt)))
        segAudio = monoAudio[s0:s1]

        tempoBpm, timeSigNum, timeSigDen, beatTimesRel = estimateTempoAndMeter(
            audio=segAudio,
            sampleRate=srInt,
            defaultBpm=scfg.defaultBpm,
            bpmMin=scfg.bpmMin,
            bpmMax=scfg.bpmMax,
        )
        beatTimesAbs = [round(segStart + bt, 4) for bt in beatTimesRel]
        anchorSec = beatTimesAbs[0] if beatTimesAbs else None
        windows = buildOverlappingWindows(
            segmentStartSec=segStart,
            segmentEndSec=segEnd,
            tempoBpm=tempoBpm,
            timeSigNum=timeSigNum,
            timeSigDen=timeSigDen,
            hopBeats=scfg.windowOverlapHopBeats,
            anchorSec=anchorSec,
        )
        tonic, mode, fifths, conf = detectKey(segAudio, srInt)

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

    leadInSec = detectAudioLeadInSec(audio=monoAudio, sampleRate=srInt)
    return _assembleStructureMap(sourcePath, durationSec, srInt, scfg, segments, leadInSec)


def analyzeIngressStructure(
    audio: np.ndarray,
    sampleRate: int,
    sourcePath: str | Path,
    cfg: StructureConfig | None = None,
) -> StructureMap:
    """Lightweight Wave-1 structure ingress (silence + lead-in only) when Wave-2 neural frontend syncs beats/keys."""
    return analyzeStructure(audio, sampleRate, sourcePath, cfg=cfg, skipBeatAndKey=True)


__all__ = [
    "analyzeIngressStructure",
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
