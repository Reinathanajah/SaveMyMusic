from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, TypeVar

from engine.conductor.RhythmQuantizer import splitSlotAcrossBarlines
from engine.Config import ExportConfig
from engine.export.DurationDecomposer import _MeasureEvent
from engine.export.ExportDirectionMaps import (
    _buildExpressionMap, _buildOctaveShiftMap, _buildPedalMaps, _buildTransientDynMap, _buildWedgeMaps, _timeToAbsDiv,
)
from engine.export.OrnamentXMLBuilder import buildOrnamentEmitMaps
from engine.Schema import CandidateNoteGraph, FormMarkerEvent, GraceNoteSpec, InstrumentationPreset, OrnamentEvent, TempoChangeEvent
from engine.structure.BarGridSSOT import resolveBeatStepForMeter

_T = TypeVar("_T")
_MIN_TEMPO_BPM: float = 20.0


@dataclass(frozen=True)
class _ScoreMaps:
    totalMeasures: int
    measureDivs: int
    divisions: int
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]]
    wedgeStartsMap: dict[tuple[str, int], dict[int, tuple[str, bool]]]
    wedgeStopsMap: dict[tuple[str, int], dict[int, bool]]
    tempoChangeByMeasure: dict[int, TempoChangeEvent]
    tempoWordsByMeasure: dict[int, list[str]]
    exprWordsMap: dict[tuple[str, int], list[str]]
    pedalMapByMeasure: dict[int, dict[int, list[str]]]
    unaCordaMapByMeasure: dict[int, dict[int, list[str]]]
    octaveMap: dict[tuple[str, int], dict[int, list[str]]]
    hiddenTempoByMeasure: dict[int, dict[int, float]]
    hiddenDynByMeasure: dict[int, dict[int, str]]
    formByMeasure: dict[int, list[FormMarkerEvent]]
    useSphereVelocity: bool
    arpMaps: dict[tuple[str, int, int], dict[tuple[int, int], tuple[str, int]]]
    graceMaps: dict[tuple[str, int, int], dict[int, list[GraceNoteSpec]]]
    cadenzaByStaffBar: dict[tuple[str, int], OrnamentEvent]
    transientDynMap: dict[tuple[str, int], dict[int, str]]


def _computeTotalMeasures(
    graph: CandidateNoteGraph, measureDivs: int, beatsPerMeasure: float, stepBeats: float | None = None,
) -> int:
    if graph.quantizedSlots:
        return max(1, int(math.ceil(max(s.endDiv for s in graph.quantizedSlots) / float(measureDivs))))
    if len(graph.beatTimesSec) >= 2:
        spb = 60.0 / max(_MIN_TEMPO_BPM, float(graph.tempoBpm))
        effStep = stepBeats if stepBeats is not None else max(
            0.25, resolveBeatStepForMeter(graph.timeSigNum, graph.timeSigDen, graph.beatTimesSec, spb, None)
        )
        return max(1, int(math.ceil(max(1, len(graph.beatTimesSec) - 1) / float(effStep))))
    secPerBeat = 60.0 / max(_MIN_TEMPO_BPM, float(graph.tempoBpm))
    maxNoteEnd = max((n.offsetSec for n in graph.notes), default=graph.durationSec)
    totalSec = max(graph.durationSec, maxNoteEnd, beatsPerMeasure * secPerBeat)
    return max(1, int(math.ceil((totalSec / secPerBeat) / beatsPerMeasure)))


def _bucketGraphEvents(
    graph: CandidateNoteGraph, validInstIds: set[str], measureDivs: int,
    totalMeasures: int, divisions: int, cfg: ExportConfig,
) -> dict[tuple[str, int, int], list[_MeasureEvent]]:
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]] = {}
    if graph.quantizedSlots:
        for slot in graph.quantizedSlots:
            if slot.instrumentId not in validInstIds:
                continue
            v = max(1, min(4, int(slot.voice)))
            for seg in splitSlotAcrossBarlines(slot, measureDivs, totalMeasures):
                buckets.setdefault((slot.instrumentId, v, seg.measureIndex), []).append((
                    seg.startDiv, seg.endDiv, seg.midiPitch, seg.tiedFromPrev, seg.tiedToNext,
                    seg.dynamic, seg.articulation, seg.velocity, seg.isAdvisoryRedNote,
                ))
        return buckets

    gridDivs = max(1, divisions // max(1, cfg.gridSubdivision))
    minQ = max(gridDivs, int(round(cfg.minQuantizedBeats * divisions)))
    for n in graph.notes:
        if n.instrumentId not in validInstIds:
            continue
        v = max(1, min(4, int(n.voice)))
        startQ = max(0, int(round(_timeToAbsDiv(n.onsetSec, graph, divisions) / float(gridDivs))) * gridDivs)
        endQ = max(startQ + minQ, int(round(_timeToAbsDiv(n.offsetSec, graph, divisions) / float(gridDivs))) * gridDivs)
        cur = startQ
        while cur < endQ:
            mIdx = cur // measureDivs
            if mIdx >= totalMeasures:
                break
            segEnd = min(endQ, (mIdx + 1) * measureDivs)
            buckets.setdefault((n.instrumentId, v, mIdx), []).append((
                cur - mIdx * measureDivs, segEnd - mIdx * measureDivs, n.midiPitch,
                cur > startQ, segEnd < endQ and (mIdx + 1) < totalMeasures,
                n.dynamic, n.articulation, n.velocity, n.isAdvisoryRedNote,
            ))
            cur = segEnd
    return buckets


def _buildBeatIndexedMap(
    seq: list, measureDivs: int, totalMeasures: int, divPerBeat: int, cast: Callable[[object], _T],
) -> dict[int, dict[int, _T]]:
    """Map beat-indexed values onto exact `(measureIdx, divInMeasure)` with 0 drift on odd `/8` meters."""
    out: dict[int, dict[int, _T]] = {}
    for bIdx, val in enumerate(seq):
        absDiv = bIdx * divPerBeat
        mI = absDiv // measureDivs
        if mI >= totalMeasures:
            break
        out.setdefault(mI, {})[absDiv % measureDivs] = cast(val)
    return out


def _filterContradictoryTempoWords(
    tempoWords: dict[int, list[str]], tempoChangeByM: dict[int, TempoChangeEvent],
) -> dict[int, list[str]]:
    """Suppress `accel.` on a decreasing-BPM metronome bar and `rit.` on an increasing-BPM bar."""
    if not tempoWords or len(tempoChangeByM) < 2:
        return tempoWords
    orderedMs = sorted(tempoChangeByM)
    prevBpmByM: dict[int, float] = {
        orderedMs[k]: float(tempoChangeByM[orderedMs[k - 1]].tempoBpm) for k in range(1, len(orderedMs))
    }
    cleaned: dict[int, list[str]] = {}
    for mIdx, labels in tempoWords.items():
        tc, prevBpm = tempoChangeByM.get(mIdx), prevBpmByM.get(mIdx)
        if tc is None or prevBpm is None:
            cleaned[mIdx] = labels
            continue
        curBpm = float(tc.tempoBpm)
        kept = [
            lb for lb in labels
            if not ((lb.strip().lower().startswith("accel") and curBpm < prevBpm - 1.0)
                    or (lb.strip().lower().startswith("rit") and curBpm > prevBpm + 1.0))
        ]
        if kept:
            cleaned[mIdx] = kept
    return cleaned


def _collectMeasureMarkers(
    graph: CandidateNoteGraph, totalMeasures: int, measureDivs: int, divisions: int, dropOutOfRange: bool,
) -> tuple[dict[int, TempoChangeEvent], dict[int, list[str]], dict[int, list[FormMarkerEvent]]]:
    tempoChangeByM: dict[int, TempoChangeEvent] = {}
    for t in graph.tempoChanges:
        rawM = t.measureNumber - 1
        if dropOutOfRange and rawM >= totalMeasures:
            continue
        mIdx = max(0, min(totalMeasures - 1, rawM))
        tempoChangeByM.setdefault(mIdx, t)
    tempoChangeByM.setdefault(0, TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=round(graph.tempoBpm, 2), label=""))

    tempoWords: dict[int, list[str]] = {}
    for tc in graph.tempoCurves:
        rawM = max(0, _timeToAbsDiv(tc.startSec, graph, divisions) // measureDivs)
        if dropOutOfRange and rawM >= totalMeasures:
            continue
        mIdx = min(totalMeasures - 1, rawM)
        existing = tempoWords.setdefault(mIdx, [])
        if tc.label not in existing:
            existing.append(tc.label)
    tempoWords = _filterContradictoryTempoWords(tempoWords, tempoChangeByM)

    formByM: dict[int, list[FormMarkerEvent]] = {}
    for fm in graph.formMarkers:
        rawM = fm.measureNumber - 1
        if dropOutOfRange and rawM >= totalMeasures:
            continue
        formByM.setdefault(max(0, min(totalMeasures - 1, rawM)), []).append(fm)
    return tempoChangeByM, tempoWords, formByM


def _prepareScoreMaps(
    graph: CandidateNoteGraph, preset: InstrumentationPreset, divisions: int, cfg: ExportConfig,
    lockedTotalMeasures: int | None = None, editorialUrtext: bool = False,
) -> _ScoreMaps:
    if int(graph.timeSigNum) <= 0 or int(graph.timeSigDen) <= 0 or int(divisions) <= 0:
        raise ValueError(f"Invalid score grid: timeSig={graph.timeSigNum}/{graph.timeSigDen}, divisions={divisions}")
    beatsPerMeasure = graph.timeSigNum * (4.0 / float(graph.timeSigDen))
    measureDivs = max(1, int(round(beatsPerMeasure * divisions)))
    spb = 60.0 / max(_MIN_TEMPO_BPM, float(graph.tempoBpm))
    stepBeats = max(0.25, resolveBeatStepForMeter(graph.timeSigNum, graph.timeSigDen, graph.beatTimesSec, spb, None))
    divPerBeat = max(1, int(round(measureDivs / stepBeats)))
    totalMeasures = max(1, int(lockedTotalMeasures)) if lockedTotalMeasures is not None else _computeTotalMeasures(graph, measureDivs, beatsPerMeasure, stepBeats)
    validInstIds = {inst.id for inst in preset.instruments}
    buckets = _bucketGraphEvents(graph, validInstIds, measureDivs, totalMeasures, divisions, cfg)
    wedgeStarts, wedgeStops = _buildWedgeMaps(graph, validInstIds, measureDivs, totalMeasures, divisions, editorialUrtext=editorialUrtext)
    pedalMap, unaMap = _buildPedalMaps(graph, measureDivs, totalMeasures, divisions, editorialUrtext=editorialUrtext, buckets=buckets)
    exprMap = _buildExpressionMap(graph, totalMeasures, validInstIds=validInstIds)
    tempoChangeByM, tempoWords, formByM = _collectMeasureMarkers(graph, totalMeasures, measureDivs, divisions, dropOutOfRange=(lockedTotalMeasures is not None))
    octaveMap = _buildOctaveShiftMap(graph, validInstIds, measureDivs, totalMeasures, divisions, buckets=buckets)
    hiddenTempo = {} if editorialUrtext else _buildBeatIndexedMap(graph.beatTemposBpm, measureDivs, totalMeasures, divPerBeat, float)
    hiddenDyn = {} if editorialUrtext else _buildBeatIndexedMap(graph.beatPlaybackDynamics, measureDivs, totalMeasures, divPerBeat, str)
    arpMaps, graceMaps, cadenzaByStaffBar = buildOrnamentEmitMaps(graph, measureDivs, totalMeasures)
    transientDynMap = _buildTransientDynMap(graph, validInstIds, measureDivs, totalMeasures, divisions)
    return _ScoreMaps(
        totalMeasures=totalMeasures, measureDivs=measureDivs, divisions=divisions, buckets=buckets,
        wedgeStartsMap=wedgeStarts, wedgeStopsMap=wedgeStops, tempoChangeByMeasure=tempoChangeByM,
        tempoWordsByMeasure=tempoWords, exprWordsMap=exprMap, pedalMapByMeasure=pedalMap,
        unaCordaMapByMeasure=unaMap, octaveMap=octaveMap, hiddenTempoByMeasure=hiddenTempo,
        hiddenDynByMeasure=hiddenDyn, formByMeasure=formByM,
        useSphereVelocity=(False if editorialUrtext else ((graph.sphereProfile is not None) or bool(graph.beatTemposBpm))),
        arpMaps=arpMaps, graceMaps=graceMaps, cadenzaByStaffBar=cadenzaByStaffBar, transientDynMap=transientDynMap,
    )
