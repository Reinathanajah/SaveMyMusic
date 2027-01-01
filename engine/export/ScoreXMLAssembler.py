"""Score-wide map preparation and MusicXML 4.0 grand-staff / multipart ensemble assembly."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from engine.conductor.RhythmQuantizer import splitSlotAcrossBarlines
from engine.Config import ExportConfig
from engine.export.DurationDecomposer import _MeasureEvent
from engine.export.EngravingLayoutPass import (
    _rawBarClefTarget,
    computeMultiVoiceOverlapDivs,
    computePrintedKeyChanges,
    computeSecondaryActiveDivs,
    estimateChromaticTension,
    isCelloInstrument,
    planDynamicPartBarClefs,
    planGrandStaffBarClefs,
    planMidMeasureClefs,
    planSharedTupletBeats,
)
from engine.export.ExportDirectionMaps import (
    _buildExpressionMap,
    _buildOctaveShiftMap,
    _buildPedalMaps,
    _buildWedgeMaps,
    _timeToAbsDiv,
    closeOpenSpannersForCadenza,
)
from engine.export.HarmonicPitchSpeller import reconcileSpellingFifths
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure
from engine.export.NoteXMLBuilder import (
    _appendBarlineElements,
    _appendFormDirection,
    _appendTempoWordDirection,
    reconcilePartSlurs,
)
from engine.export.OrnamentXMLBuilder import (
    appendDivisionsChange,
    buildNoteOrnamentMaps,
    buildOrnamentEmitMaps,
    computeCadenzaMeasureDivScale,
    emitCadenzaMeasureVoice,
)
from engine.Schema import (
    CandidateNoteGraph,
    FormMarkerEvent,
    GraceNoteSpec,
    InstrumentSpec,
    InstrumentationPreset,
    OrnamentEvent,
    TempoChangeEvent,
)
from engine.structure.BarGridSSOT import (
    MeasureDivGrid,
    beatIndexToMeasureBeat,
    beatsPerBarForMeter,
    buildMeasureDivGrid,
    canonicalMeasureStartBeats,
    divToMeasureAndRel,
    resolveBeatStepForMeter,
)

_MIN_TEMPO_BPM: float = 20.0
_MELODIC_MIDI_CHANNELS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16)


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
    emitNoteVelocity: bool
    arpMaps: dict[tuple[str, int, int], dict[tuple[int, int], tuple[str, int]]]
    graceMaps: dict[tuple[str, int, int], dict[int, list[GraceNoteSpec]]]
    noteOrnMaps: dict[tuple[str, int, int], dict[tuple[int, int], str]]
    slurActionMaps: dict[tuple[str, int, int], dict[int, str]]
    transientDynMaps: dict[tuple[str, int, int], dict[int, str]]
    microtoneMaps: dict[tuple[str, int, int], dict[tuple[int, int], float]]
    cadenzaByStaffBar: dict[tuple[str, int], OrnamentEvent]
    divGrid: MeasureDivGrid
    timeSigByMeasure: dict[int, tuple[int, int]]


def _computeTotalMeasures(
    graph: CandidateNoteGraph,
    measureDivs: int,
    beatsPerMeasure: float,
    stepBeats: float | None = None,
    divisions: int = 24,
) -> int:
    if graph.timeSigChanges:
        changesByIdx = {
            int(ev.measureNumber) - 1: (int(ev.timeSigNum), int(ev.timeSigDen))
            for ev in sorted(graph.timeSigChanges, key=lambda item: int(item.measureNumber))
        }
        if graph.quantizedSlots:
            maxEnd = max(s.endDiv for s in graph.quantizedSlots)
            curNum, curDen = int(graph.timeSigNum), int(graph.timeSigDen)
            curDiv = 0
            mCount = 0
            while curDiv < maxEnd or mCount == 0:
                if mCount in changesByIdx:
                    curNum, curDen = changesByIdx[mCount]
                curDiv += max(1, int(round(beatsPerBarForMeter(curNum, curDen) * float(divisions))))
                mCount += 1
            return max(1, mCount)
        if len(graph.beatTimesSec) >= 2 and graph.downbeatBeatIndices:
            effBpb = max(1, int(round(stepBeats if stepBeats is not None else beatsPerMeasure)))
            return max(1, len(canonicalMeasureStartBeats(len(graph.beatTimesSec), graph.downbeatBeatIndices, effBpb)))
        secPerBeat = 60.0 / max(_MIN_TEMPO_BPM, float(graph.tempoBpm))
        maxNoteEnd = max((n.offsetSec for n in graph.notes), default=graph.durationSec)
        totalSec = max(graph.durationSec, maxNoteEnd, beatsPerMeasure * secPerBeat)
        curNum, curDen = int(graph.timeSigNum), int(graph.timeSigDen)
        curSec = 0.0
        mCount = 0
        while curSec < totalSec - 1e-6 or mCount == 0:
            if mCount in changesByIdx:
                curNum, curDen = changesByIdx[mCount]
            curSec += beatsPerBarForMeter(curNum, curDen) * secPerBeat
            mCount += 1
        return max(1, mCount)

    if graph.quantizedSlots:
        return max(1, int(math.ceil(max(s.endDiv for s in graph.quantizedSlots) / float(measureDivs))))
    if len(graph.beatTimesSec) >= 2:
        spb = 60.0 / max(_MIN_TEMPO_BPM, float(graph.tempoBpm))
        if stepBeats is not None:
            effStep = stepBeats
        else:
            effStep = max(
                0.25,
                resolveBeatStepForMeter(graph.timeSigNum, graph.timeSigDen, graph.beatTimesSec, spb, None),
            )
        return max(1, int(math.ceil(max(1, len(graph.beatTimesSec) - 1) / float(effStep))))
    secPerBeat = 60.0 / max(_MIN_TEMPO_BPM, float(graph.tempoBpm))
    maxNoteEnd = max((n.offsetSec for n in graph.notes), default=graph.durationSec)
    totalSec = max(graph.durationSec, maxNoteEnd, beatsPerMeasure * secPerBeat)
    return max(1, int(math.ceil((totalSec / secPerBeat) / beatsPerMeasure)))


def _bucketGraphEvents(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    cfg: ExportConfig,
    divGrid: MeasureDivGrid | None = None,
) -> dict[tuple[str, int, int], list[_MeasureEvent]]:
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]] = {}
    if graph.quantizedSlots:
        for slot in graph.quantizedSlots:
            if slot.instrumentId not in validInstIds:
                continue
            v = max(1, min(4, int(slot.voice)))
            for seg in splitSlotAcrossBarlines(slot, measureDivs, totalMeasures, divGrid=divGrid):
                buckets.setdefault((slot.instrumentId, v, seg.measureIndex), []).append(
                    (
                        seg.startDiv,
                        seg.endDiv,
                        seg.midiPitch,
                        seg.tiedFromPrev,
                        seg.tiedToNext,
                        seg.dynamic,
                        seg.articulation,
                        seg.velocity,
                    )
                )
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
            if divGrid is not None:
                if cur >= divGrid.totalDivs:
                    break
                mIdx, _ = divToMeasureAndRel(cur, divGrid)
                if mIdx >= totalMeasures:
                    break
                barStart = divGrid.measureStartDivs[mIdx]
                barEnd = barStart + divGrid.measureDivsList[mIdx]
            else:
                mIdx = cur // measureDivs
                if mIdx >= totalMeasures:
                    break
                barStart = mIdx * measureDivs
                barEnd = barStart + measureDivs
            segEnd = min(endQ, barEnd)
            buckets.setdefault((n.instrumentId, v, mIdx), []).append(
                (
                    cur - barStart,
                    segEnd - barStart,
                    n.midiPitch,
                    cur > startQ,
                    segEnd < endQ and (mIdx + 1) < totalMeasures,
                    n.dynamic,
                    n.articulation,
                    n.velocity,
                )
            )
            cur = segEnd
    return buckets


def _buildSlurAndTransientMaps(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    cfg: ExportConfig,
    divGrid: MeasureDivGrid | None = None,
) -> tuple[
    dict[tuple[str, int, int], dict[int, str]],
    dict[tuple[str, int, int], dict[int, str]],
]:
    slurMaps: dict[tuple[str, int, int], dict[int, str]] = {}
    tdMaps: dict[tuple[str, int, int], dict[int, str]] = {}
    prio = {"none": 0, "continue": 1, "stop": 2, "start": 3}

    def _put(instId: str, v: int, absDiv: int, slAct: str, td: str) -> None:
        if divGrid is not None:
            if absDiv < 0 or absDiv >= divGrid.totalDivs:
                return
            mIdx, relStart = divToMeasureAndRel(absDiv, divGrid)
        else:
            mIdx = absDiv // measureDivs
            relStart = absDiv % measureDivs
        if not (0 <= mIdx < totalMeasures):
            return
        key = (instId, max(1, min(4, int(v))), mIdx)
        if slAct != "none":
            cur = slurMaps.setdefault(key, {}).get(relStart, "none")
            if prio.get(slAct, 0) > prio.get(cur, 0):
                slurMaps[key][relStart] = slAct
        if td != "none":
            tdMaps.setdefault(key, {})[relStart] = td

    if graph.quantizedSlots:
        for sl in graph.quantizedSlots:
            if sl.instrumentId in validInstIds and (sl.slurAction != "none" or sl.transientDynamic != "none"):
                _put(sl.instrumentId, sl.voice, sl.startDiv, sl.slurAction, sl.transientDynamic)
    else:
        gridDivs = max(1, divisions // max(1, cfg.gridSubdivision))
        for n in graph.notes:
            if n.instrumentId in validInstIds and (n.slurAction != "none" or n.transientDynamic != "none"):
                sQ = max(0, int(round(_timeToAbsDiv(n.onsetSec, graph, divisions) / float(gridDivs))) * gridDivs)
                _put(n.instrumentId, n.voice, sQ, n.slurAction, n.transientDynamic)
    return slurMaps, tdMaps


def _buildMicrotoneMaps(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    cfg: ExportConfig,
    divGrid: MeasureDivGrid | None = None,
) -> dict[tuple[str, int, int], dict[tuple[int, int], float]]:
    out: dict[tuple[str, int, int], dict[tuple[int, int], float]] = {}
    if graph.quantizedSlots:
        for slot in graph.quantizedSlots:
            if slot.microtoneAlter == 0.0 or slot.instrumentId not in validInstIds:
                continue
            v = max(1, min(4, int(slot.voice)))
            for seg in splitSlotAcrossBarlines(slot, measureDivs, totalMeasures, divGrid=divGrid):
                out.setdefault((slot.instrumentId, v, seg.measureIndex), {})[(seg.startDiv, seg.midiPitch)] = float(
                    slot.microtoneAlter
                )
        return out
    gridDivs = max(1, divisions // max(1, cfg.gridSubdivision))
    minQ = max(gridDivs, int(round(cfg.minQuantizedBeats * divisions)))
    for n in graph.notes:
        if n.microtoneAlter == 0.0 or n.instrumentId not in validInstIds:
            continue
        v = max(1, min(4, int(n.voice)))
        startQ = max(0, int(round(_timeToAbsDiv(n.onsetSec, graph, divisions) / float(gridDivs))) * gridDivs)
        endQ = max(startQ + minQ, int(round(_timeToAbsDiv(n.offsetSec, graph, divisions) / float(gridDivs))) * gridDivs)
        cur = startQ
        while cur < endQ:
            if divGrid is not None:
                if cur >= divGrid.totalDivs:
                    break
                mIdx, _ = divToMeasureAndRel(cur, divGrid)
                if mIdx >= totalMeasures:
                    break
                barStart = divGrid.measureStartDivs[mIdx]
                barEnd = barStart + divGrid.measureDivsList[mIdx]
            else:
                mIdx = cur // measureDivs
                if mIdx >= totalMeasures:
                    break
                barStart = mIdx * measureDivs
                barEnd = barStart + measureDivs
            out.setdefault((n.instrumentId, v, mIdx), {})[(cur - barStart, n.midiPitch)] = float(n.microtoneAlter)
            cur = min(endQ, barEnd)
    return out


def _mapBeatSeqToMeasureDivs(
    seq: list,
    measureDivs: int,
    totalMeasures: int,
    divPerBeat: int,
    downbeatBeatIndices: list[int] | None = None,
    beatsPerBar: int | None = None,
    divGrid: MeasureDivGrid | None = None,
    hasTimeSigChanges: bool = False,
) -> dict[int, dict[int, object]]:
    out: dict[int, dict[int, object]] = {}
    hasPickup = bool(downbeatBeatIndices) and min(int(d) for d in downbeatBeatIndices) > 0
    if beatsPerBar is not None:
        bpbEff = max(1, int(beatsPerBar))
    else:
        bpbEff = max(1, int(round(measureDivs / float(max(1, divPerBeat)))))
    useDbMap = hasPickup or (hasTimeSigChanges and bool(downbeatBeatIndices))
    for bIdx, val in enumerate(seq):
        if useDbMap:
            mNum, bIn = beatIndexToMeasureBeat(bIdx, downbeatBeatIndices, bpbEff, len(seq))
            mI = mNum - 1
            if mI >= totalMeasures:
                break
            curBarDivs = divGrid.measureDivsList[mI] if (divGrid is not None and mI < len(divGrid.measureDivsList)) else measureDivs
            divOff = min(curBarDivs - 1, bIn * divPerBeat)
        elif divGrid is not None and hasTimeSigChanges:
            absDiv = bIdx * divPerBeat
            if absDiv >= divGrid.totalDivs:
                break
            mI, divOff = divToMeasureAndRel(absDiv, divGrid)
        else:
            absDiv = bIdx * divPerBeat
            mI = absDiv // measureDivs
            divOff = absDiv % measureDivs
        if mI >= totalMeasures:
            break
        out.setdefault(mI, {})[divOff] = val
    return out


def _buildHiddenBeatTempoMap(
    seq: list[float],
    measureDivs: int,
    totalMeasures: int,
    divPerBeat: int,
    downbeatBeatIndices: list[int] | None = None,
    beatsPerBar: int | None = None,
    divGrid: MeasureDivGrid | None = None,
    hasTimeSigChanges: bool = False,
) -> dict[int, dict[int, float]]:
    raw = _mapBeatSeqToMeasureDivs(
        seq, measureDivs, totalMeasures, divPerBeat, downbeatBeatIndices, beatsPerBar, divGrid, hasTimeSigChanges
    )
    return {mI: {dOff: float(val) for dOff, val in divs.items()} for mI, divs in raw.items()}


def _buildHiddenBeatDynamicMap(
    seq: list[str],
    measureDivs: int,
    totalMeasures: int,
    divPerBeat: int,
    downbeatBeatIndices: list[int] | None = None,
    beatsPerBar: int | None = None,
    divGrid: MeasureDivGrid | None = None,
    hasTimeSigChanges: bool = False,
) -> dict[int, dict[int, str]]:
    raw = _mapBeatSeqToMeasureDivs(
        seq, measureDivs, totalMeasures, divPerBeat, downbeatBeatIndices, beatsPerBar, divGrid, hasTimeSigChanges
    )
    return {mI: {dOff: str(val) for dOff, val in divs.items() if str(val)} for mI, divs in raw.items()}


def _filterContradictoryTempoWords(
    tempoWords: dict[int, list[str]],
    tempoChangeByM: dict[int, TempoChangeEvent],
    hiddenTempoByM: dict[int, dict[int, float]] | None = None,
) -> dict[int, list[str]]:
    if not tempoWords:
        return tempoWords
    orderedMs = sorted(tempoChangeByM)
    prevBpmByM = {orderedMs[k]: float(tempoChangeByM[orderedMs[k - 1]].tempoBpm) for k in range(1, len(orderedMs))}
    cleaned: dict[int, list[str]] = {}
    for mIdx, labels in tempoWords.items():
        tc = tempoChangeByM.get(mIdx)
        prevBpm = prevBpmByM.get(mIdx)
        kept: list[str] = []
        for lb in labels:
            low = lb.strip().lower()
            if low.startswith("accel") or low == "stringendo":
                tDir = 1
            elif low.startswith("rit") or low.startswith("rall") or low in ("allargando", "morendo"):
                tDir = -1
            else:
                tDir = 0
            if tc is not None and prevBpm is not None:
                curBpm = float(tc.tempoBpm)
                if (tDir == 1 and curBpm < prevBpm - 1.0) or (tDir == -1 and curBpm > prevBpm + 1.0):
                    continue
            curMap = hiddenTempoByM.get(mIdx) if (hiddenTempoByM and tDir != 0) else None
            if curMap:
                curVals = [curMap[k] for k in sorted(curMap)]
                nxtMap = hiddenTempoByM.get(mIdx + 1) if hiddenTempoByM else None
                nxtMean = (sum(nxtMap.values()) / float(len(nxtMap))) if nxtMap else curVals[-1]
                intra = float(tDir) * (curVals[-1] - curVals[0])
                cross = float(tDir) * (nxtMean - sum(curVals) / float(len(curVals)))
                if intra <= 2.0 and (intra < -2.0 or (intra <= 1.0 and cross < -2.0)):
                    continue
            kept.append(lb)
        if kept:
            cleaned[mIdx] = kept
    return cleaned


def _collectMeasureMarkers(
    graph: CandidateNoteGraph,
    totalMeasures: int,
    measureDivs: int,
    divisions: int,
    dropOutOfRange: bool,
    hiddenTempoByM: dict[int, dict[int, float]] | None = None,
    divGrid: MeasureDivGrid | None = None,
) -> tuple[dict[int, TempoChangeEvent], dict[int, list[str]], dict[int, list[FormMarkerEvent]]]:
    tempoChangeByM: dict[int, TempoChangeEvent] = {}
    for t in graph.tempoChanges:
        rawM = t.measureNumber - 1
        if not (dropOutOfRange and rawM >= totalMeasures):
            tempoChangeByM.setdefault(max(0, min(totalMeasures - 1, rawM)), t)
    tempoChangeByM.setdefault(
        0, TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=round(graph.tempoBpm, 2), label="")
    )
    tempoWords: dict[int, list[str]] = {}
    for tc in graph.tempoCurves:
        tDiv = _timeToAbsDiv(tc.startSec, graph, divisions)
        rawM = max(0, divToMeasureAndRel(tDiv, divGrid)[0] if divGrid is not None else (tDiv // measureDivs))
        if not (dropOutOfRange and rawM >= totalMeasures):
            existing = tempoWords.setdefault(min(totalMeasures - 1, rawM), [])
            if tc.label not in existing:
                existing.append(tc.label)
    tempoWords = _filterContradictoryTempoWords(tempoWords, tempoChangeByM, hiddenTempoByM=hiddenTempoByM)
    formByM: dict[int, list[FormMarkerEvent]] = {}
    for fm in graph.formMarkers:
        rawM = fm.measureNumber - 1
        if not (dropOutOfRange and rawM >= totalMeasures):
            formByM.setdefault(max(0, min(totalMeasures - 1, rawM)), []).append(fm)
    return tempoChangeByM, tempoWords, formByM


def _prepareScoreMaps(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    divisions: int,
    cfg: ExportConfig,
    lockedTotalMeasures: int | None = None,
) -> _ScoreMaps:
    if int(graph.timeSigNum) <= 0 or int(graph.timeSigDen) <= 0 or int(divisions) <= 0:
        raise ValueError(f"Invalid score grid: timeSig={graph.timeSigNum}/{graph.timeSigDen}, divisions={divisions}")
    beatsPerMeasure = graph.timeSigNum * (4.0 / float(graph.timeSigDen))
    measureDivs = max(1, int(round(beatsPerMeasure * divisions)))
    spb = 60.0 / max(_MIN_TEMPO_BPM, float(graph.tempoBpm))
    dbs = graph.downbeatBeatIndices or None
    stepBeats = max(
        0.25,
        resolveBeatStepForMeter(
            graph.timeSigNum, graph.timeSigDen, graph.beatTimesSec, spb, None, downbeatBeatIndices=dbs
        ),
    )
    bpbStep = max(1, int(round(stepBeats)))
    divPerBeat = max(1, int(round(measureDivs / stepBeats)))
    if lockedTotalMeasures is not None:
        totalMeasures = max(1, int(lockedTotalMeasures))
    else:
        totalMeasures = _computeTotalMeasures(graph, measureDivs, beatsPerMeasure, stepBeats, divisions=divisions)
    divGrid = buildMeasureDivGrid(totalMeasures, divisions, graph.timeSigNum, graph.timeSigDen, graph.timeSigChanges)
    timeSigByMeasure = {
        mIdx: divGrid.measureTimeSigs[mIdx]
        for mIdx in range(1, totalMeasures)
        if divGrid.measureTimeSigs[mIdx] != divGrid.measureTimeSigs[mIdx - 1]
    }
    validInstIds = {inst.id for inst in preset.instruments}
    buckets = _bucketGraphEvents(graph, validInstIds, measureDivs, totalMeasures, divisions, cfg, divGrid=divGrid)
    microtoneMaps = _buildMicrotoneMaps(graph, validInstIds, measureDivs, totalMeasures, divisions, cfg, divGrid=divGrid)
    pedalMap, unaMap = _buildPedalMaps(
        graph, measureDivs, totalMeasures, divisions, buckets=buckets, preset=preset, divGrid=divGrid
    )
    exprMap = _buildExpressionMap(graph, totalMeasures, validInstIds=validInstIds)
    hiddenTempo = _buildHiddenBeatTempoMap(
        graph.beatTemposBpm,
        measureDivs,
        totalMeasures,
        divPerBeat,
        dbs,
        bpbStep,
        divGrid=divGrid,
        hasTimeSigChanges=bool(timeSigByMeasure),
    )
    hiddenDyn = _buildHiddenBeatDynamicMap(
        graph.beatDynamics,
        measureDivs,
        totalMeasures,
        divPerBeat,
        dbs,
        bpbStep,
        divGrid=divGrid,
        hasTimeSigChanges=bool(timeSigByMeasure),
    )
    tempoChangeByM, tempoWords, formByM = _collectMeasureMarkers(
        graph,
        totalMeasures,
        measureDivs,
        divisions,
        dropOutOfRange=(lockedTotalMeasures is not None),
        hiddenTempoByM=hiddenTempo,
        divGrid=divGrid,
    )
    octaveMap = _buildOctaveShiftMap(
        graph, validInstIds, measureDivs, totalMeasures, divisions, buckets=buckets, divGrid=divGrid
    )
    arpMaps, graceMaps, cadenzaByStaffBar = buildOrnamentEmitMaps(graph, measureDivs, totalMeasures, divGrid=divGrid)
    noteOrnMaps = buildNoteOrnamentMaps(graph, measureDivs, totalMeasures, divGrid=divGrid)
    slurActionMaps, transientDynMaps = _buildSlurAndTransientMaps(
        graph, validInstIds, measureDivs, totalMeasures, divisions, cfg, divGrid=divGrid,
    )
    wedgeStarts, wedgeStops = _buildWedgeMaps(
        graph,
        validInstIds,
        measureDivs,
        totalMeasures,
        divisions,
        cadenzaBars={m for _, m in cadenzaByStaffBar},
        divGrid=divGrid,
    )
    return _ScoreMaps(
        totalMeasures=totalMeasures,
        measureDivs=measureDivs,
        divisions=divisions,
        buckets=buckets,
        wedgeStartsMap=wedgeStarts,
        wedgeStopsMap=wedgeStops,
        tempoChangeByMeasure=tempoChangeByM,
        tempoWordsByMeasure=tempoWords,
        exprWordsMap=exprMap,
        pedalMapByMeasure=pedalMap,
        unaCordaMapByMeasure=unaMap,
        octaveMap=octaveMap,
        hiddenTempoByMeasure=hiddenTempo,
        hiddenDynByMeasure=hiddenDyn,
        formByMeasure=formByM,
        emitNoteVelocity=bool(graph.beatTemposBpm) or bool(graph.beatDynamics),
        arpMaps=arpMaps,
        graceMaps=graceMaps,
        noteOrnMaps=noteOrnMaps,
        slurActionMaps=slurActionMaps,
        transientDynMaps=transientDynMaps,
        microtoneMaps=microtoneMaps,
        cadenzaByStaffBar=cadenzaByStaffBar,
        divGrid=divGrid,
        timeSigByMeasure=timeSigByMeasure,
    )


def _joinUniqueWords(groups: list[list[str]]) -> str:
    seen: set[str] = set()
    out: list[str] = []
    for grp in groups:
        for txt in grp:
            clean = txt.strip()
            key = clean.lower()
            if clean and key not in seen:
                seen.add(key)
                out.append(clean)
    return ", ".join(out)


def _isGrandStaffPiano(preset: InstrumentationPreset) -> bool:
    return len(preset.instruments) == 2 and {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}


def _shouldCloseSlurAtBarEnd(
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]],
    instId: str,
    voiceIdx: int,
    mIdx: int,
    totalMeasures: int,
) -> bool:
    """Close open slurs cleanly at EOF, polyphonic bar splits, or when next bar starts with a rest."""
    if mIdx >= totalMeasures - 1:
        return True
    otherVoice = 2 if voiceIdx == 1 else 1
    if buckets.get((instId, otherVoice, mIdx), ()):
        return True
    nxtEvts = list(buckets.get((instId, voiceIdx, mIdx + 1), ()))
    if (not nxtEvts) or (min(e[0] for e in nxtEvts) > 0):
        return True
    return any(e[6] in ("staccato", "staccatissimo") for e in nxtEvts if e[0] == 0)


def _writtenKeyFifths(concertFifths: int, transposeSemitones: int) -> int:
    chrom = int(transposeSemitones) - 12 * int(math.trunc(transposeSemitones / 12))
    if chrom == 0:
        return max(-7, min(7, int(concertFifths)))
    delta = (-chrom * 7) % 12
    if delta > 6:
        delta -= 12
    written = int(concertFifths) + delta
    if written > 7:
        return written - 12
    if written < -7:
        return written + 12
    return written


def _shiftStyleTpcBias(barBias: dict[int, float] | None, transposeSemitones: int) -> dict[int, float] | None:
    if not barBias or transposeSemitones == 0:
        return barBias
    deltaFifths = _writtenKeyFifths(0, transposeSemitones)
    if deltaFifths == 0:
        return barBias
    return {int(tpc) + deltaFifths: float(val) for tpc, val in barBias.items()}


def _appendScorePart(
    partList: ET.Element,
    pid: str,
    name: str,
    abbr: str,
    sound: str,
    channel: int,
    program: int,
    volume: int,
) -> None:
    sp = ET.SubElement(partList, "score-part", id=pid)
    ET.SubElement(sp, "part-name").text = name
    ET.SubElement(sp, "part-abbreviation").text = abbr
    si = ET.SubElement(sp, "score-instrument", id=f"{pid}-I1")
    ET.SubElement(si, "instrument-name").text = name
    ET.SubElement(si, "instrument-sound").text = sound
    mi = ET.SubElement(sp, "midi-instrument", id=f"{pid}-I1")
    ET.SubElement(mi, "midi-channel").text = str(channel)
    ET.SubElement(mi, "midi-program").text = str(program)
    ET.SubElement(mi, "volume").text = str(volume)


def _appendStaffClefChange(mEl: ET.Element, staffNum: int, clef: tuple[str, str]) -> None:
    clefEl = ET.SubElement(ET.SubElement(mEl, "attributes"), "clef", number=str(staffNum))
    ET.SubElement(clefEl, "sign").text = clef[0]
    ET.SubElement(clefEl, "line").text = clef[1]


def _appendKeyChangeAttributes(mEl: ET.Element, fifths: int, mode: str) -> None:
    keyEl = ET.SubElement(ET.SubElement(mEl, "attributes"), "key")
    ET.SubElement(keyEl, "fifths").text = str(fifths)
    ET.SubElement(keyEl, "mode").text = mode


def _appendTimeChangeAttributes(mEl: ET.Element, timeSigNum: int, timeSigDen: int) -> None:
    timeEl = ET.SubElement(ET.SubElement(mEl, "attributes"), "time")
    ET.SubElement(timeEl, "beats").text = str(int(timeSigNum))
    ET.SubElement(timeEl, "beat-type").text = str(int(timeSigDen))


def _appendMeasureAttributes(
    mEl: ET.Element,
    graph: CandidateNoteGraph,
    divisions: int,
    staves: int | None,
    clefs: list[tuple[str, str]],
    transposeSemitones: int = 0,
    keyFifths: int | None = None,
    keyMode: str | None = None,
    timeSig: tuple[int, int] | None = None,
) -> None:
    attr = ET.SubElement(mEl, "attributes")
    ET.SubElement(attr, "divisions").text = str(divisions)
    keyEl = ET.SubElement(attr, "key")
    effFifths = _writtenKeyFifths(graph.keyFifths, transposeSemitones) if keyFifths is None else keyFifths
    ET.SubElement(keyEl, "fifths").text = str(effFifths)
    ET.SubElement(keyEl, "mode").text = graph.keyMode if keyMode is None else keyMode
    timeEl = ET.SubElement(attr, "time")
    tsNum, tsDen = timeSig if timeSig is not None else (graph.timeSigNum, graph.timeSigDen)
    ET.SubElement(timeEl, "beats").text = str(int(tsNum))
    ET.SubElement(timeEl, "beat-type").text = str(int(tsDen))
    if staves is not None:
        ET.SubElement(attr, "staves").text = str(staves)
    for cIdx, (sign, line) in enumerate(clefs, start=1):
        clef = ET.SubElement(attr, "clef", number=str(cIdx)) if staves is not None else ET.SubElement(attr, "clef")
        ET.SubElement(clef, "sign").text = sign
        ET.SubElement(clef, "line").text = line
    if transposeSemitones != 0:
        octShift = int(math.trunc(transposeSemitones / 12))
        chromShift = int(transposeSemitones) - 12 * octShift
        diatShift = int(round(chromShift * 7.0 / 12.0))
        transEl = ET.SubElement(attr, "transpose")
        ET.SubElement(transEl, "diatonic").text = str(diatShift)
        ET.SubElement(transEl, "chromatic").text = str(chromShift)
        if octShift != 0:
            ET.SubElement(transEl, "octave-change").text = str(octShift)


def _appendBackup(mEl: ET.Element, measureDivs: int) -> None:
    ET.SubElement(ET.SubElement(mEl, "backup"), "duration").text = str(measureDivs)


def _allVoiceEvents(
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]],
    instId: str,
    mIdx: int,
) -> list[_MeasureEvent]:
    out: list[_MeasureEvent] = []
    for v in (1, 2, 3, 4):
        out.extend(buckets.get((instId, v, mIdx), ()))
    return out


def _collectMeasureOnsetDivs(
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]],
    instIds: tuple[str, ...],
    mIdx: int,
) -> set[int]:
    return {e[0] for iid in instIds for v in (1, 2, 3, 4) for e in buckets.get((iid, v, mIdx), ())}


def _emitSecondaryVoices(
    mEl: ET.Element,
    instId: str,
    mIdx: int,
    voiceOffset: int,
    staffNum: int | None,
    slurOffset: int,
    locFifths: int,
    locMode: str,
    smaps: _ScoreMaps,
    slurs: list[list[bool]],
    transposeSemitones: int = 0,
    scoreKeyFifths: int | None = None,
    sharedTupletBeats: set[int] | None = None,
    multiVoiceOverlaps: list[tuple[int, int]] | None = None,
    isUnpitched: bool = False,
    styleTpcBias: dict[int, float] | None = None,
) -> None:
    curBarDivs = smaps.divGrid.measureDivsList[mIdx]
    curTsNum, curTsDen = smaps.divGrid.measureTimeSigs[mIdx]
    for v in (2, 3, 4):
        evts = smaps.buckets.get((instId, v, mIdx), [])
        if not evts:
            continue
        if transposeSemitones != 0 and not isUnpitched:
            evts = _transposeMeasureEvents(evts, transposeSemitones)
        safeSlurNum = ((slurOffset + v - 1) % 6) + 1
        _appendBackup(mEl, curBarDivs)
        _emitVoiceMeasure(
            mEl,
            evts,
            curBarDivs,
            voice=voiceOffset + v,
            timeSigNum=curTsNum,
            timeSigDen=curTsDen,
            divisions=smaps.divisions,
            slurState=slurs[slurOffset + v - 1],
            staffNum=staffNum,
            keyFifths=locFifths,
            keyMode=locMode,
            emitDynamics=False,
            slurNumber=safeSlurNum,
            emitNoteVelocity=smaps.emitNoteVelocity,
            closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, instId, v, mIdx, smaps.totalMeasures),
            arpMap=smaps.arpMaps.get((instId, v, mIdx)),
            graceMap=smaps.graceMaps.get((instId, v, mIdx)),
            noteOrnMap=_transposeNoteOrnMap(smaps.noteOrnMaps.get((instId, v, mIdx)), 0 if isUnpitched else transposeSemitones),
            slurActionMap=smaps.slurActionMaps.get((instId, v, mIdx)),
            transientDynMap=smaps.transientDynMaps.get((instId, v, mIdx)),
            microtoneMap=_transposeMicrotoneMap(smaps.microtoneMaps.get((instId, v, mIdx)), 0 if isUnpitched else transposeSemitones),
            scoreKeyFifths=scoreKeyFifths,
            sharedTupletBeats=sharedTupletBeats,
            hideFillerRests=True,
            multiVoiceOverlaps=multiVoiceOverlaps,
            isUnpitched=isUnpitched,
            styleTpcBias=styleTpcBias,
        )


def _emitGrandStaffMeasureAttrs(
    mEl: ET.Element,
    mIdx: int,
    targetDivs: int,
    curDivs: int,
    printedKey: tuple[int, str] | None,
    timeSigChange: tuple[int, int] | None,
    targetRhClef: tuple[str, str],
    targetLhClef: tuple[str, str],
    rhClef: tuple[str, str],
    lhClef: tuple[str, str],
    graph: CandidateNoteGraph,
    initTimeSig: tuple[int, int] | None = None,
) -> tuple[tuple[str, str], tuple[str, str], int]:
    if mIdx == 0:
        initKey = printedKey if printedKey is not None else (graph.keyFifths, graph.keyMode)
        _appendMeasureAttributes(
            mEl,
            graph,
            targetDivs,
            staves=2,
            clefs=[targetRhClef, targetLhClef],
            keyFifths=initKey[0],
            keyMode=initKey[1],
            timeSig=initTimeSig,
        )
        return targetRhClef, targetLhClef, targetDivs
    if targetDivs != curDivs:
        appendDivisionsChange(mEl, targetDivs)
    if printedKey is not None:
        _appendKeyChangeAttributes(mEl, printedKey[0], printedKey[1])
    if timeSigChange is not None:
        _appendTimeChangeAttributes(mEl, timeSigChange[0], timeSigChange[1])
    if targetRhClef != rhClef:
        rhClef = targetRhClef
        _appendStaffClefChange(mEl, staffNum=1, clef=rhClef)
    if targetLhClef != lhClef:
        lhClef = targetLhClef
        _appendStaffClefChange(mEl, staffNum=2, clef=lhClef)
    return rhClef, lhClef, targetDivs


def _resolveGrandStaffTargetClefs(
    mIdx: int,
    rhClef: tuple[str, str],
    lhClef: tuple[str, str],
    rhBarClefs: dict[int, tuple[str, str]],
    lhBarClefs: dict[int, tuple[str, str]],
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]],
) -> tuple[tuple[str, str], tuple[str, str]]:
    if mIdx > 0 and rhClef != rhBarClefs.get(mIdx - 1, ("G", "2")):
        tRh = _rawBarClefTarget(rhClef, _allVoiceEvents(buckets, "piano_rh", mIdx), isRh=True)
    else:
        tRh = rhBarClefs.get(mIdx, rhClef)
    if mIdx > 0 and lhClef != lhBarClefs.get(mIdx - 1, ("F", "4")):
        tLh = _rawBarClefTarget(lhClef, _allVoiceEvents(buckets, "piano_lh", mIdx), isRh=False)
    else:
        tLh = lhBarClefs.get(mIdx, lhClef)
    return tRh, tLh


def _writeGrandStaffPiano(
    score: ET.Element,
    partList: ET.Element,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    smaps: _ScoreMaps,
) -> None:
    rhInst = preset.byId("piano_rh")
    _appendScorePart(partList, "P1", "Piano", "Pno.", rhInst.musicxmlSound, 1, rhInst.midiProgram, 80)
    partEl = ET.SubElement(score, "part", id="P1")
    dynState: list[str | None] = [None]
    lastPlaybackDyn: list[str | None] = [None]
    slurs: list[list[bool]] = [[False] for _ in range(8)]
    lastSoundTempo: list[float | None] = [None]
    activeWedgeRh = [False]
    activeWedgeLh = [False]
    openOctaveByStaff: dict[int | None, tuple[str, int]] = {}
    simileRh: list[object] = [(1, 1), 0]
    simileLh: list[object] = [(1, 1), 0]
    activeMeasures = {m + 1 for (_, _, m), evs in smaps.buckets.items() if evs}
    printedKeys = computePrintedKeyChanges(
        graph.barLocalKeys,
        smaps.totalMeasures,
        (graph.keyFifths, graph.keyMode),
        estimateChromaticTension(graph),
        activeMeasures=activeMeasures or None,
    )
    rhBarClefs, lhBarClefs = planGrandStaffBarClefs(smaps.buckets, smaps.totalMeasures)
    sharedTupByBar = planSharedTupletBeats(smaps.buckets, smaps.totalMeasures, smaps.divisions)
    rhClef: tuple[str, str] = ("G", "2")
    lhClef: tuple[str, str] = ("F", "4")
    curLocalKey = graph.barLocalKeys.get(1, (graph.keyFifths, graph.keyMode))
    curPrintedFifths = printedKeys.get(1, curLocalKey)[0]
    curDivs = smaps.divisions

    for mIdx in range(smaps.totalMeasures):
        mEl = ET.SubElement(partEl, "measure", number=str(mIdx + 1))
        curLocalKey = graph.barLocalKeys.get(mIdx + 1, curLocalKey)
        pKey = printedKeys.get(mIdx + 1)
        if pKey is not None:
            curPrintedFifths = pKey[0]
        effLocalKey = (reconcileSpellingFifths(curLocalKey[0], curPrintedFifths), curLocalKey[1])
        curBarDivs = smaps.divGrid.measureDivsList[mIdx]
        rhCad = smaps.cadenzaByStaffBar.get(("piano_rh", mIdx))
        lhCad = smaps.cadenzaByStaffBar.get(("piano_lh", mIdx))
        isCadM = (rhCad is not None) or (lhCad is not None)
        cadScale = computeCadenzaMeasureDivScale(rhCad, lhCad, graph, curBarDivs) if isCadM else 1
        tRh, tLh = _resolveGrandStaffTargetClefs(mIdx, rhClef, lhClef, rhBarClefs, lhBarClefs, smaps.buckets)
        rhClef, lhClef, curDivs = _emitGrandStaffMeasureAttrs(
            mEl,
            mIdx,
            smaps.divisions * cadScale,
            curDivs,
            pKey,
            smaps.timeSigByMeasure.get(mIdx),
            tRh,
            tLh,
            rhClef,
            lhClef,
            graph,
            initTimeSig=smaps.divGrid.measureTimeSigs[0],
        )

        mForms = smaps.formByMeasure.get(mIdx, [])
        _appendBarlineElements(mEl, mForms, location="left")
        for fm in mForms:
            if fm.markerType in {"segno", "coda", "rehearsal"}:
                _appendFormDirection(mEl, fm, staffNum=1)
        for label in smaps.tempoWordsByMeasure.get(mIdx, []):
            _appendTempoWordDirection(mEl, label, staffNum=1, placement="above")
        barExpr = _joinUniqueWords([smaps.exprWordsMap.get((iid, mIdx), []) for iid in ("all", "piano_rh", "piano_lh")])
        if barExpr:
            _appendTempoWordDirection(mEl, barExpr, staffNum=1, placement="below")
        if isCadM:
            rhClef, lhClef = _emitGrandStaffCadenzaVoices(
                mEl, mIdx, rhCad, lhCad, graph, smaps, dynState, lastSoundTempo, effLocalKey, curPrintedFifths,
                cadScale, rhClef, lhClef, activeWedgeRh, activeWedgeLh, openOctaveByStaff,
            )
        else:
            rhClef, lhClef = _emitGrandStaffMeasureVoices(
                mEl, mIdx, mForms, graph, smaps, dynState, slurs, lastSoundTempo,
                activeWedgeRh, activeWedgeLh, effLocalKey, curPrintedFifths,
                openOctaveByStaff, rhClef, lhClef, sharedTupByBar.get(mIdx, set()), simileRh, simileLh,
                nextRhClef=rhBarClefs.get(mIdx + 1), nextLhClef=lhBarClefs.get(mIdx + 1),
                lastPlaybackDyn=lastPlaybackDyn,
            )
        _appendBarlineElements(mEl, mForms, location="right")
    reconcilePartSlurs(partEl)


def _scaleDirMapForCadenza(dMap: dict[int, list[str]] | None, divScale: int) -> dict[int, list[str]] | None:
    if not dMap or divScale == 1:
        return dMap
    return {d * divScale: list(v) for d, v in dMap.items()}


def _emitGrandStaffCadenzaVoices(
    mEl: ET.Element,
    mIdx: int,
    rhCad: object | None,
    lhCad: object | None,
    graph: CandidateNoteGraph,
    smaps: _ScoreMaps,
    dynState: list[str | None],
    lastSoundTempo: list[float | None],
    locKey: tuple[int, str],
    scoreKeyFifths: int,
    divScale: int,
    rhClef: tuple[str, str],
    lhClef: tuple[str, str],
    activeWedgeRh: list[bool] | None = None,
    activeWedgeLh: list[bool] | None = None,
    openOctaveByStaff: dict[int | None, tuple[str, int]] | None = None,
) -> tuple[tuple[str, str], tuple[str, str]]:
    cadStaves = ({1} if rhCad is not None else set()) | ({2} if lhCad is not None else set())
    closeOpenSpannersForCadenza(mEl, openOctaveByStaff, activeWedgeRh, activeWedgeLh, cadenzaStaves=cadStaves)
    locFifths, locMode = locKey
    curBarDivs = smaps.divGrid.measureDivsList[mIdx]
    curTsNum, curTsDen = smaps.divGrid.measureTimeSigs[mIdx]
    cadDivs = smaps.divisions * divScale
    barStyleBias = graph.styleSpellingTpcBiasByBar.get(mIdx + 1)
    if rhCad is not None:
        nxtRh = emitCadenzaMeasureVoice(
            mEl,
            rhCad,
            graph,
            curBarDivs,
            voice=1,
            staffNum=1,
            keyFifths=locFifths,
            keyMode=locMode,
            scoreKeyFifths=scoreKeyFifths,
            dynState=dynState,
            emitDynamics=True,
            tempoChangeEvent=smaps.tempoChangeByMeasure.get(mIdx),
            lastSoundTempo=lastSoundTempo,
            divScale=divScale,
            timeSigNum=curTsNum,
            timeSigDen=curTsDen,
            curClef=rhClef,
        )
        if nxtRh is not None:
            rhClef = nxtRh
    else:
        rhEvts = [(e[0] * divScale, e[1] * divScale, *e[2:]) for e in smaps.buckets.get(("piano_rh", 1, mIdx), [])]
        _emitVoiceMeasure(
            mEl,
            rhEvts,
            curBarDivs * divScale,
            voice=1,
            timeSigNum=curTsNum,
            timeSigDen=curTsDen,
            divisions=cadDivs,
            staffNum=1,
            keyFifths=locFifths,
            keyMode=locMode,
            scoreKeyFifths=scoreKeyFifths,
            dynState=dynState,
            emitDynamics=True,
            tempoChangeEvent=smaps.tempoChangeByMeasure.get(mIdx),
            lastSoundTempo=lastSoundTempo,
            octaveEvents=_scaleDirMapForCadenza(smaps.octaveMap.get(("piano_rh", mIdx)), divScale),
            openOctaveByStaff=openOctaveByStaff,
            styleTpcBias=barStyleBias,
        )
    _appendBackup(mEl, curBarDivs * divScale)
    if lhCad is not None:
        nxtLh = emitCadenzaMeasureVoice(
            mEl,
            lhCad,
            graph,
            curBarDivs,
            voice=5,
            staffNum=2,
            keyFifths=locFifths,
            keyMode=locMode,
            scoreKeyFifths=scoreKeyFifths,
            dynState=None,
            emitDynamics=False,
            pedalEvents=smaps.pedalMapByMeasure.get(mIdx),
            divScale=divScale,
            timeSigNum=curTsNum,
            timeSigDen=curTsDen,
            curClef=lhClef,
        )
        if nxtLh is not None:
            lhClef = nxtLh
    else:
        lhEvts = [(e[0] * divScale, e[1] * divScale, *e[2:]) for e in smaps.buckets.get(("piano_lh", 1, mIdx), [])]
        _emitVoiceMeasure(
            mEl,
            lhEvts,
            curBarDivs * divScale,
            voice=5,
            timeSigNum=curTsNum,
            timeSigDen=curTsDen,
            divisions=cadDivs,
            staffNum=2,
            keyFifths=locFifths,
            keyMode=locMode,
            scoreKeyFifths=scoreKeyFifths,
            emitDynamics=False,
            pedalEvents=_scaleDirMapForCadenza(smaps.pedalMapByMeasure.get(mIdx), divScale),
            octaveEvents=_scaleDirMapForCadenza(smaps.octaveMap.get(("piano_lh", mIdx)), divScale),
            unaCordaEvents=_scaleDirMapForCadenza(smaps.unaCordaMapByMeasure.get(mIdx), divScale),
            openOctaveByStaff=openOctaveByStaff,
            styleTpcBias=barStyleBias,
        )
    return rhClef, lhClef


def _emitGrandStaffMeasureVoices(
    mEl: ET.Element,
    mIdx: int,
    mForms: list[FormMarkerEvent],
    graph: CandidateNoteGraph,
    smaps: _ScoreMaps,
    dynState: list[str | None],
    slurs: list[list[bool]],
    lastSoundTempo: list[float | None],
    activeWedgeRh: list[bool],
    activeWedgeLh: list[bool],
    locKey: tuple[int, str],
    scoreKeyFifths: int,
    openOctaveByStaff: dict[int | None, tuple[str, int]],
    rhClef: tuple[str, str],
    lhClef: tuple[str, str],
    sharedTupletBeats: set[int],
    simileRh: list[object],
    simileLh: list[object],
    nextRhClef: tuple[str, str] | None = None,
    nextLhClef: tuple[str, str] | None = None,
    lastPlaybackDyn: list[str | None] | None = None,
) -> tuple[tuple[str, str], tuple[str, str]]:
    rhV1 = smaps.buckets.get(("piano_rh", 1, mIdx), [])
    lhV1 = smaps.buckets.get(("piano_lh", 1, mIdx), [])
    rhHasAny = bool(_allVoiceEvents(smaps.buckets, "piano_rh", mIdx))
    hasFerm = any(fm.markerType == "fermata" for fm in mForms)
    rhFerm = hasFerm and bool(rhV1)
    lhFerm = hasFerm and bool(lhV1) and (
        (not rhV1) or abs(max(e[0] for e in lhV1) - max(e[0] for e in rhV1)) <= 3
    )
    locFifths, locMode = locKey
    curBarDivs = smaps.divGrid.measureDivsList[mIdx]
    curTsNum, curTsDen = smaps.divGrid.measureTimeSigs[mIdx]
    rhSec = [smaps.buckets.get(("piano_rh", v, mIdx), []) for v in (2, 3, 4)]
    lhSec = [smaps.buckets.get(("piano_lh", v, mIdx), []) for v in (2, 3, 4)]
    rhAllEvts = rhV1 + [e for seq in rhSec for e in seq]
    lhAllEvts = lhV1 + [e for seq in lhSec for e in seq]
    rhMidClefs = planMidMeasureClefs(rhAllEvts, rhClef, curBarDivs, smaps.divisions, nextBarClef=nextRhClef)
    lhMidClefs = planMidMeasureClefs(lhAllEvts, lhClef, curBarDivs, smaps.divisions, nextBarClef=nextLhClef)
    rhMvOverlaps = computeMultiVoiceOverlapDivs(rhV1, rhSec, curBarDivs)
    lhMvOverlaps = computeMultiVoiceOverlapDivs(lhV1, lhSec, curBarDivs)
    rhSecSpans = computeSecondaryActiveDivs(rhSec, curBarDivs)
    lhSecSpans = computeSecondaryActiveDivs(lhSec, curBarDivs)
    allOnsetDivs = _collectMeasureOnsetDivs(smaps.buckets, ("piano_rh", "piano_lh"), mIdx) if hasFerm else None
    lhDyn = None if rhHasAny else dynState
    mHidDyn = smaps.hiddenDynByMeasure.get(mIdx)
    rhHidDyn = mHidDyn if rhHasAny else None
    lhHidDyn = None if rhHasAny else mHidDyn
    rhLpd = lastPlaybackDyn if rhHasAny else None
    lhLpd = None if rhHasAny else lastPlaybackDyn
    barStyleBias = graph.styleSpellingTpcBiasByBar.get(mIdx + 1)
    _emitVoiceMeasure(
        mEl,
        rhV1,
        curBarDivs,
        voice=1,
        timeSigNum=curTsNum,
        timeSigDen=curTsDen,
        divisions=smaps.divisions,
        dynState=dynState,
        slurState=slurs[0],
        wedgeStarts=smaps.wedgeStartsMap.get(("piano_rh", mIdx)),
        wedgeStops=smaps.wedgeStopsMap.get(("piano_rh", mIdx)),
        activeWedgeState=activeWedgeRh,
        octaveEvents=smaps.octaveMap.get(("piano_rh", mIdx)),
        fermataEnd=rhFerm,
        staffNum=1,
        keyFifths=locFifths,
        keyMode=locMode,
        emitDynamics=True,
        slurNumber=1,
        hiddenBeatTempos=smaps.hiddenTempoByMeasure.get(mIdx),
        lastSoundTempo=lastSoundTempo,
        hiddenBeatDynamics=rhHidDyn,
        lastPlaybackDyn=rhLpd,
        emitNoteVelocity=smaps.emitNoteVelocity,
        tempoChangeEvent=smaps.tempoChangeByMeasure.get(mIdx),
        fallbackMeasureBpm=float(graph.tempoBpm),
        closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, "piano_rh", 1, mIdx, smaps.totalMeasures),
        arpMap=smaps.arpMaps.get(("piano_rh", 1, mIdx)),
        graceMap=smaps.graceMaps.get(("piano_rh", 1, mIdx)),
        noteOrnMap=smaps.noteOrnMaps.get(("piano_rh", 1, mIdx)),
        slurActionMap=smaps.slurActionMaps.get(("piano_rh", 1, mIdx)),
        transientDynMap=smaps.transientDynMaps.get(("piano_rh", 1, mIdx)),
        scoreKeyFifths=scoreKeyFifths,
        openOctaveByStaff=openOctaveByStaff,
        midBarClefs=rhMidClefs,
        sharedTupletBeats=sharedTupletBeats,
        tupletSimileState=simileRh,
        wedgeStaffNum=1,
        multiVoiceOverlaps=rhMvOverlaps,
        secActiveSpans=rhSecSpans,
        measureOnsetDivs=allOnsetDivs,
        styleTpcBias=barStyleBias,
    )
    _emitSecondaryVoices(
        mEl,
        "piano_rh",
        mIdx,
        voiceOffset=0,
        staffNum=1,
        slurOffset=0,
        locFifths=locFifths,
        locMode=locMode,
        smaps=smaps,
        slurs=slurs,
        scoreKeyFifths=scoreKeyFifths,
        sharedTupletBeats=sharedTupletBeats,
        multiVoiceOverlaps=rhMvOverlaps,
        styleTpcBias=barStyleBias,
    )
    _appendBackup(mEl, curBarDivs)
    _emitVoiceMeasure(
        mEl,
        lhV1,
        curBarDivs,
        voice=5,
        timeSigNum=curTsNum,
        timeSigDen=curTsDen,
        divisions=smaps.divisions,
        dynState=lhDyn,
        slurState=slurs[4],
        wedgeStarts=smaps.wedgeStartsMap.get(("piano_lh", mIdx)),
        wedgeStops=smaps.wedgeStopsMap.get(("piano_lh", mIdx)),
        activeWedgeState=activeWedgeLh,
        pedalEvents=smaps.pedalMapByMeasure.get(mIdx),
        octaveEvents=smaps.octaveMap.get(("piano_lh", mIdx)),
        unaCordaEvents=smaps.unaCordaMapByMeasure.get(mIdx),
        fermataEnd=lhFerm,
        staffNum=2,
        keyFifths=locFifths,
        keyMode=locMode,
        emitDynamics=(not rhHasAny),
        slurNumber=5,
        hiddenBeatDynamics=lhHidDyn,
        lastPlaybackDyn=lhLpd,
        emitNoteVelocity=smaps.emitNoteVelocity,
        closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, "piano_lh", 1, mIdx, smaps.totalMeasures),
        arpMap=smaps.arpMaps.get(("piano_lh", 1, mIdx)),
        graceMap=smaps.graceMaps.get(("piano_lh", 1, mIdx)),
        noteOrnMap=smaps.noteOrnMaps.get(("piano_lh", 1, mIdx)),
        slurActionMap=smaps.slurActionMaps.get(("piano_lh", 1, mIdx)),
        transientDynMap=smaps.transientDynMaps.get(("piano_lh", 1, mIdx)),
        scoreKeyFifths=scoreKeyFifths,
        openOctaveByStaff=openOctaveByStaff,
        midBarClefs=lhMidClefs,
        sharedTupletBeats=sharedTupletBeats,
        tupletSimileState=simileLh,
        wedgeStaffNum=2,
        multiVoiceOverlaps=lhMvOverlaps,
        secActiveSpans=lhSecSpans,
        styleTpcBias=barStyleBias,
    )
    _emitSecondaryVoices(
        mEl,
        "piano_lh",
        mIdx,
        voiceOffset=4,
        staffNum=2,
        slurOffset=4,
        locFifths=locFifths,
        locMode=locMode,
        smaps=smaps,
        slurs=slurs,
        scoreKeyFifths=scoreKeyFifths,
        sharedTupletBeats=sharedTupletBeats,
        multiVoiceOverlaps=lhMvOverlaps,
        styleTpcBias=barStyleBias,
    )
    endRh = rhMidClefs[max(rhMidClefs)] if rhMidClefs else rhClef
    endLh = lhMidClefs[max(lhMidClefs)] if lhMidClefs else lhClef
    return endRh, endLh


def _partAcceptsPedals(inst: InstrumentSpec, preset: InstrumentationPreset) -> bool:
    iid = inst.id.lower()
    if iid == "piano_rh" and any(i.id == "piano_lh" for i in preset.instruments):
        return False
    return inst.family == "keyboard" or "piano" in iid or "harp" in iid


def _transposeMicrotoneMap(
    mMap: dict[tuple[int, int], float] | None,
    transposeSemitones: int,
) -> dict[tuple[int, int], float] | None:
    if not mMap or transposeSemitones == 0:
        return mMap
    return {(d, int(p) - transposeSemitones): alt for (d, p), alt in mMap.items()}


def _transposeNoteOrnMap(
    oMap: dict[tuple[int, int], str] | None,
    transposeSemitones: int,
) -> dict[tuple[int, int], str] | None:
    if not oMap or transposeSemitones == 0:
        return oMap
    return {(d, int(p) - transposeSemitones): orn for (d, p), orn in oMap.items()}


def _transposeMeasureEvents(events: list[_MeasureEvent], transposeSemitones: int) -> list[_MeasureEvent]:
    if transposeSemitones == 0 or not events:
        return events
    out: list[_MeasureEvent] = []
    for e in events:
        writtenPitch = int(e[2]) - transposeSemitones
        if not (0 <= writtenPitch <= 127):
            raise ValueError(
                f"Transposed MIDI pitch {writtenPitch} out of [0, 127] (sounding={e[2]}, transpose={transposeSemitones})"
            )
        out.append((e[0], e[1], writtenPitch, *e[3:]))
    return out


def _writeMultipartEnsemble(
    score: ET.Element,
    partList: ET.Element,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    smaps: _ScoreMaps,
) -> None:
    if not preset.instruments:
        raise ValueError("InstrumentationPreset must contain at least one instrument")
    partIds: dict[str, str] = {}
    melodicIdx = 0
    for idx, inst in enumerate(preset.instruments, start=1):
        pid = f"P{idx}"
        partIds[inst.id] = pid
        if inst.clefSign == "percussion":
            ch = 10
        else:
            ch = _MELODIC_MIDI_CHANNELS[melodicIdx % len(_MELODIC_MIDI_CHANNELS)]
            melodicIdx += 1
        midiProg = 1 if inst.clefSign == "percussion" else inst.midiProgram
        _appendScorePart(partList, pid, inst.name, inst.abbreviation, inst.musicxmlSound, ch, midiProg, 80)

    activeMeasures = {m + 1 for (_, _, m), evs in smaps.buckets.items() if evs}
    printedKeys = computePrintedKeyChanges(
        graph.barLocalKeys,
        smaps.totalMeasures,
        (graph.keyFifths, graph.keyMode),
        estimateChromaticTension(graph),
        activeMeasures=activeMeasures or None,
    )
    for pIdx, inst in enumerate(preset.instruments):
        _writeSingleEnsemblePart(score, partIds[inst.id], pIdx, inst, graph, preset, smaps, printedKeys=printedKeys)


def _emitEnsembleMeasureHeaders(
    mEl: ET.Element,
    mIdx: int,
    pIdx: int,
    instId: str,
    mForms: list[FormMarkerEvent],
    smaps: _ScoreMaps,
) -> None:
    _appendBarlineElements(mEl, mForms, location="left")
    if pIdx == 0:
        for fm in mForms:
            if fm.markerType in {"segno", "coda", "rehearsal"}:
                _appendFormDirection(mEl, fm)
        for label in smaps.tempoWordsByMeasure.get(mIdx, []):
            _appendTempoWordDirection(mEl, label)
    exprGroups = ([smaps.exprWordsMap.get(("all", mIdx), [])] if pIdx == 0 else []) + [
        smaps.exprWordsMap.get((instId, mIdx), [])
    ]
    barExpr = _joinUniqueWords(exprGroups)
    if barExpr:
        _appendTempoWordDirection(mEl, barExpr)


def _emitEnsembleMeasureAttrs(
    mEl: ET.Element,
    mIdx: int,
    curLocalKey: tuple[int, str],
    pKey: tuple[int, str] | None,
    curPrintedFifths: int,
    tSemi: int,
    inst: InstrumentSpec,
    graph: CandidateNoteGraph,
    divisions: int,
    initClef: tuple[str, str] | None = None,
    timeSigChange: tuple[int, int] | None = None,
    initTimeSig: tuple[int, int] | None = None,
) -> int:
    isKeyless = inst.family == "percussion"
    if mIdx == 0:
        initKey = (0, "major") if isKeyless else (pKey if pKey is not None else curLocalKey)
        curPrintedFifths = 0 if isKeyless else _writtenKeyFifths(initKey[0], tSemi)
        startClef = initClef if initClef is not None else (inst.clefSign, str(inst.clefLine))
        _appendMeasureAttributes(
            mEl,
            graph,
            divisions,
            staves=None,
            clefs=[startClef],
            transposeSemitones=tSemi,
            keyFifths=curPrintedFifths,
            keyMode=initKey[1],
            timeSig=initTimeSig,
        )
    else:
        if pKey is not None and not isKeyless:
            curPrintedFifths = _writtenKeyFifths(pKey[0], tSemi)
            _appendKeyChangeAttributes(mEl, curPrintedFifths, pKey[1])
        if timeSigChange is not None:
            _appendTimeChangeAttributes(mEl, timeSigChange[0], timeSigChange[1])
    return curPrintedFifths


def _writeSingleEnsemblePart(
    score: ET.Element,
    pid: str,
    pIdx: int,
    inst: InstrumentSpec,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    smaps: _ScoreMaps,
    printedKeys: dict[int, tuple[int, str]],
) -> None:
    partEl = ET.SubElement(score, "part", id=pid)
    dynStateP: list[str | None] = [None]
    lastPlaybackDynP: list[str | None] = [None]
    slurs: list[list[bool]] = [[False] for _ in range(4)]
    lastSoundTempoP: list[float | None] = [None]
    activeWedgeP = [False]
    acceptsPedals = _partAcceptsPedals(inst, preset)
    isUnpitchedPart = inst.clefSign == "percussion"
    tSemi = 0 if isUnpitchedPart else int(inst.transposeSemitones)
    openOctaveByStaff: dict[int | None, tuple[str, int]] = {}
    curLocalKey = graph.barLocalKeys.get(1, (graph.keyFifths, graph.keyMode))
    curPrintedFifths = _writtenKeyFifths(printedKeys.get(1, curLocalKey)[0], tSemi)
    partClefs = planDynamicPartBarClefs(smaps.buckets, inst, smaps.totalMeasures)
    allowMidTenor = isCelloInstrument(inst)
    curPartClef: tuple[str, str] = partClefs.get(0, (inst.clefSign, str(inst.clefLine)))

    for mIdx in range(smaps.totalMeasures):
        mEl = ET.SubElement(partEl, "measure", number=str(mIdx + 1))
        curBarDivs = smaps.divGrid.measureDivsList[mIdx]
        curTsNum, curTsDen = smaps.divGrid.measureTimeSigs[mIdx]
        curLocalKey = graph.barLocalKeys.get(mIdx + 1, curLocalKey)
        curPrintedFifths = _emitEnsembleMeasureAttrs(
            mEl,
            mIdx,
            curLocalKey,
            printedKeys.get(mIdx + 1),
            curPrintedFifths,
            tSemi,
            inst,
            graph,
            smaps.divisions,
            initClef=curPartClef if mIdx == 0 else None,
            timeSigChange=smaps.timeSigByMeasure.get(mIdx),
            initTimeSig=smaps.divGrid.measureTimeSigs[0],
        )
        if mIdx > 0 and partClefs:
            tgtClef = partClefs.get(mIdx, curPartClef)
            if tgtClef != curPartClef:
                clefEl = ET.SubElement(ET.SubElement(mEl, "attributes"), "clef")
                ET.SubElement(clefEl, "sign").text = tgtClef[0]
                ET.SubElement(clefEl, "line").text = tgtClef[1]
                curPartClef = tgtClef
        wFifths = 0 if inst.family == "percussion" else reconcileSpellingFifths(_writtenKeyFifths(curLocalKey[0], tSemi), curPrintedFifths)
        mForms = smaps.formByMeasure.get(mIdx, [])
        _emitEnsembleMeasureHeaders(mEl, mIdx, pIdx, inst.id, mForms, smaps)
        v1Evts = _transposeMeasureEvents(smaps.buckets.get((inst.id, 1, mIdx), []), tSemi)
        partSec = [smaps.buckets.get((inst.id, v, mIdx), []) for v in (2, 3, 4)]
        partAllEvts = v1Evts + [
            ev for seq in partSec for ev in _transposeMeasureEvents(seq, tSemi)
        ]
        partMidClefs = (
            planMidMeasureClefs(
                partAllEvts,
                curPartClef,
                curBarDivs,
                smaps.divisions,
                nextBarClef=partClefs.get(mIdx + 1),
                allowTenor=True,
            )
            if (partClefs and allowMidTenor)
            else None
        )
        partMvOverlaps = computeMultiVoiceOverlapDivs(v1Evts, partSec, curBarDivs)
        partSecSpans = computeSecondaryActiveDivs(partSec, curBarDivs)
        hasFermP = any(fm.markerType == "fermata" for fm in mForms)
        partOnsetDivs = _collectMeasureOnsetDivs(smaps.buckets, (inst.id,), mIdx) if (hasFermP and pIdx == 0) else None
        partStyleBias = None if isUnpitchedPart else _shiftStyleTpcBias(graph.styleSpellingTpcBiasByBar.get(mIdx + 1), tSemi)
        _emitVoiceMeasure(
            mEl,
            v1Evts,
            curBarDivs,
            voice=1,
            timeSigNum=curTsNum,
            timeSigDen=curTsDen,
            divisions=smaps.divisions,
            dynState=dynStateP,
            slurState=slurs[0],
            wedgeStarts=smaps.wedgeStartsMap.get((inst.id, mIdx)),
            wedgeStops=smaps.wedgeStopsMap.get((inst.id, mIdx)),
            activeWedgeState=activeWedgeP,
            pedalEvents=(smaps.pedalMapByMeasure.get(mIdx) if acceptsPedals else None),
            octaveEvents=smaps.octaveMap.get((inst.id, mIdx)),
            unaCordaEvents=(smaps.unaCordaMapByMeasure.get(mIdx) if acceptsPedals else None),
            fermataEnd=hasFermP,
            keyFifths=wFifths,
            keyMode=curLocalKey[1],
            emitDynamics=True,
            slurNumber=1,
            hiddenBeatTempos=(smaps.hiddenTempoByMeasure.get(mIdx) if pIdx == 0 else None),
            lastSoundTempo=(lastSoundTempoP if pIdx == 0 else None),
            hiddenBeatDynamics=(smaps.hiddenDynByMeasure.get(mIdx) if len(preset.instruments) == 1 else None),
            lastPlaybackDyn=(lastPlaybackDynP if len(preset.instruments) == 1 else None),
            emitNoteVelocity=smaps.emitNoteVelocity,
            tempoChangeEvent=(smaps.tempoChangeByMeasure.get(mIdx) if pIdx == 0 else None),
            fallbackMeasureBpm=float(graph.tempoBpm),
            closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, inst.id, 1, mIdx, smaps.totalMeasures),
            arpMap=smaps.arpMaps.get((inst.id, 1, mIdx)),
            graceMap=smaps.graceMaps.get((inst.id, 1, mIdx)),
            noteOrnMap=_transposeNoteOrnMap(smaps.noteOrnMaps.get((inst.id, 1, mIdx)), 0 if isUnpitchedPart else tSemi),
            slurActionMap=smaps.slurActionMaps.get((inst.id, 1, mIdx)),
            transientDynMap=smaps.transientDynMaps.get((inst.id, 1, mIdx)),
            microtoneMap=_transposeMicrotoneMap(smaps.microtoneMaps.get((inst.id, 1, mIdx)), tSemi),
            scoreKeyFifths=curPrintedFifths,
            openOctaveByStaff=openOctaveByStaff,
            midBarClefs=partMidClefs,
            multiVoiceOverlaps=partMvOverlaps,
            secActiveSpans=partSecSpans,
            measureOnsetDivs=partOnsetDivs,
            isUnpitched=isUnpitchedPart,
            styleTpcBias=partStyleBias,
        )
        if partMidClefs:
            curPartClef = partMidClefs[max(partMidClefs)]
        _emitSecondaryVoices(
            mEl,
            inst.id,
            mIdx,
            voiceOffset=0,
            staffNum=None,
            slurOffset=0,
            locFifths=wFifths,
            locMode=curLocalKey[1],
            smaps=smaps,
            slurs=slurs,
            transposeSemitones=tSemi,
            scoreKeyFifths=curPrintedFifths,
            multiVoiceOverlaps=partMvOverlaps,
            isUnpitched=isUnpitchedPart,
            styleTpcBias=partStyleBias,
        )
        _appendBarlineElements(mEl, mForms, location="right")
    reconcilePartSlurs(partEl)
