from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from engine.conductor.RhythmQuantizer import splitSlotAcrossBarlines
from engine.Config import ExportConfig
from engine.export.DurationDecomposer import _MeasureEvent
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure
from engine.export.NoteXMLBuilder import (
    _appendBarlineElements,
    _appendFormDirection,
    _appendTempoWordDirection,
)
from engine.Schema import CandidateNoteGraph, FormMarkerEvent, InstrumentationPreset, TempoChangeEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat


def _isGrandStaffPiano(preset: InstrumentationPreset) -> bool:
    return len(preset.instruments) == 2 and {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}


def _timeToAbsDiv(timeSec: float, graph: CandidateNoteGraph, divisions: int) -> int:
    if len(graph.beatTimesSec) >= 2:
        b = mapTimeToFractionalBeat(timeSec, graph.beatTimesSec, graph.tempoBpm)
        return max(0, int(round(b * divisions)))
    return max(0, int(round((timeSec / (60.0 / max(1.0, graph.tempoBpm))) * divisions)))


@dataclass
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


def _computeTotalMeasures(graph: CandidateNoteGraph, measureDivs: int, beatsPerMeasure: float) -> int:
    if graph.quantizedSlots:
        return max(1, int(math.ceil(max(s.endDiv for s in graph.quantizedSlots) / float(measureDivs))))
    if len(graph.beatTimesSec) >= 2:
        return max(1, int(math.ceil(len(graph.beatTimesSec) / float(beatsPerMeasure))))
    secPerBeat = 60.0 / max(1.0, graph.tempoBpm)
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
) -> dict[tuple[str, int, int], list[_MeasureEvent]]:
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]] = {}
    if graph.quantizedSlots:
        for slot in graph.quantizedSlots:
            if slot.instrumentId not in validInstIds:
                continue
            v = 1 if slot.voice <= 1 else 2
            for seg in splitSlotAcrossBarlines(slot, measureDivs, totalMeasures):
                buckets.setdefault((slot.instrumentId, v, seg.measureIndex), []).append(
                    (seg.startDiv, seg.endDiv, seg.midiPitch, seg.tiedFromPrev, seg.tiedToNext, seg.dynamic, seg.articulation, seg.velocity)
                )
        return buckets

    gridDivs = max(3, divisions // max(1, cfg.gridSubdivision))
    minQ = max(gridDivs, int(round(cfg.minQuantizedBeats * divisions)))
    for n in graph.notes:
        if n.instrumentId not in validInstIds:
            continue
        v = 1 if n.voice <= 1 else 2
        startQ = int(round(_timeToAbsDiv(n.onsetSec, graph, divisions) / float(gridDivs))) * gridDivs
        endQ = max(startQ + minQ, int(round(_timeToAbsDiv(n.offsetSec, graph, divisions) / float(gridDivs))) * gridDivs)
        cur = max(0, startQ)
        while cur < endQ:
            mIdx = cur // measureDivs
            if mIdx >= totalMeasures:
                break
            segEnd = min(endQ, (mIdx + 1) * measureDivs)
            buckets.setdefault((n.instrumentId, v, mIdx), []).append(
                (cur - mIdx * measureDivs, segEnd - mIdx * measureDivs, n.midiPitch, cur > startQ, segEnd < endQ and (mIdx + 1) < totalMeasures, n.dynamic, n.articulation, n.velocity)
            )
            cur = segEnd
    return buckets


def _buildWedgeMaps(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
) -> tuple[dict[tuple[str, int], dict[int, tuple[str, bool]]], dict[tuple[str, int], dict[int, bool]]]:
    startsMap: dict[tuple[str, int], dict[int, tuple[str, bool]]] = {}
    stopsMap: dict[tuple[str, int], dict[int, bool]] = {}
    maxTotal = totalMeasures * measureDivs
    byInst: dict[str, list[tuple[int, int, str, bool]]] = {}
    for hp in graph.hairpins:
        if hp.instrumentId not in validInstIds:
            continue
        sAbs = max(0, min(maxTotal - 6, _timeToAbsDiv(hp.startSec, graph, divisions)))
        eAbs = max(sAbs + 6, min(maxTotal, _timeToAbsDiv(hp.endSec, graph, divisions)))
        byInst.setdefault(hp.instrumentId, []).append((sAbs, eAbs, hp.wedgeType, bool(hp.hidden)))

    for iid, spans in byInst.items():
        spans.sort(key=lambda x: (1 if x[3] else 0, x[0], -(x[1] - x[0])))
        accepted: list[tuple[int, int, str, bool]] = []
        for sAbs, eAbs, wType, isHid in spans:
            if not any(not (eAbs <= aS or sAbs >= aE) for aS, aE, _, _ in accepted):
                accepted.append((sAbs, eAbs, wType, isHid))
        for sAbs, eAbs, wType, isHid in sorted(accepted, key=lambda x: x[0]):
            sm = min(totalMeasures - 1, sAbs // measureDivs)
            em, ed = (eAbs // measureDivs, eAbs % measureDivs) if eAbs < maxTotal else (totalMeasures - 1, measureDivs)
            startsMap.setdefault((iid, sm), {})[sAbs - sm * measureDivs] = (wType, isHid)
            stopsMap.setdefault((iid, em), {})[ed] = isHid
    return startsMap, stopsMap


def _buildPedalMaps(
    graph: CandidateNoteGraph,
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
) -> tuple[dict[int, dict[int, list[str]]], dict[int, dict[int, list[str]]]]:
    pedalMap: dict[int, dict[int, list[str]]] = {}
    unaMap: dict[int, dict[int, list[str]]] = {}
    maxTotal = totalMeasures * measureDivs
    sustainSpans: list[tuple[int, int]] = []
    for ped in sorted(graph.pedals, key=lambda p: (p.startSec, p.endSec)):
        sAbs = max(0, min(maxTotal - 6, _timeToAbsDiv(ped.startSec, graph, divisions)))
        eAbs = max(sAbs + 6, min(maxTotal, _timeToAbsDiv(ped.endSec, graph, divisions)))
        sQ = (sAbs // 6) * 6
        eQ = max(sQ + 6, min(maxTotal, int(round(eAbs / 6.0)) * 6))
        if ped.pedalType == "sustain":
            sustainSpans.append((sQ, eQ))
        else:
            sm, em = min(totalMeasures - 1, sQ // measureDivs), min(totalMeasures - 1, (eQ - 1) // measureDivs)
            unaMap.setdefault(sm, {}).setdefault(sQ - sm * measureDivs, []).append("una corda")
            unaMap.setdefault(em, {}).setdefault(eQ - em * measureDivs, []).append("tre corde")

    dedup: list[tuple[int, int]] = []
    for sQ, eQ in sustainSpans:
        if eQ <= sQ + 3:
            continue
        if dedup and sQ <= dedup[-1][0] + 6:
            dedup[-1] = (dedup[-1][0], max(dedup[-1][1], eQ))
        else:
            dedup.append((sQ, eQ))
    _chainSustainPedalEvents(dedup, pedalMap, measureDivs, totalMeasures)
    return pedalMap, unaMap


def _chainSustainPedalEvents(
    dedup: list[tuple[int, int]],
    pedalMap: dict[int, dict[int, list[str]]],
    measureDivs: int,
    totalMeasures: int,
) -> None:
    if not dedup:
        return
    pedalOpen, prevEnd = False, -999
    for sQ, eQ in dedup:
        sQ = max(sQ, prevEnd)
        if eQ <= sQ + 3:
            continue
        sm = min(totalMeasures - 1, sQ // measureDivs)
        sd = sQ - sm * measureDivs
        if pedalOpen and (sQ - prevEnd) <= 8:
            pedalMap.setdefault(sm, {}).setdefault(sd, []).append("change")
        else:
            if pedalOpen:
                pm = min(totalMeasures - 1, max(0, prevEnd - 1) // measureDivs)
                pedalMap.setdefault(pm, {}).setdefault(prevEnd - pm * measureDivs, []).append("stop")
            pedalMap.setdefault(sm, {}).setdefault(sd, []).append("start")
            pedalOpen = True
        prevEnd = eQ
    if pedalOpen:
        pm = min(totalMeasures - 1, max(0, prevEnd - 1) // measureDivs)
        pedalMap.setdefault(pm, {}).setdefault(prevEnd - pm * measureDivs, []).append("stop")


def _buildExpressionMap(graph: CandidateNoteGraph, totalMeasures: int) -> dict[tuple[str, int], list[str]]:
    exprMap: dict[tuple[str, int], list[str]] = {}
    lastBar: dict[str, int] = {}
    usedM: set[int] = set()
    for expr in sorted(graph.expressions, key=lambda e: (e.measureNumber, e.instrumentId)):
        mIdx = max(0, min(totalMeasures - 1, expr.measureNumber - 1))
        txt = expr.text.strip()
        key = txt.lower()
        if not txt or mIdx in usedM or (key in lastBar and (mIdx - lastBar[key]) < 8):
            continue
        exprMap.setdefault((expr.instrumentId, mIdx), []).append(txt)
        lastBar[key] = mIdx
        usedM.add(mIdx)
    return exprMap


def _buildBeatIndexedMap(seq: list, bpbInt: int, totalMeasures: int, divisions: int, cast) -> dict[int, dict[int, object]]:
    out: dict[int, dict[int, object]] = {}
    for bIdx, val in enumerate(seq):
        mI = bIdx // bpbInt
        if mI >= totalMeasures:
            break
        out.setdefault(mI, {})[(bIdx % bpbInt) * divisions] = cast(val)
    return out


def _prepareScoreMaps(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    divisions: int,
    cfg: ExportConfig,
    lockedTotalMeasures: int | None = None,
) -> _ScoreMaps:
    beatsPerMeasure = graph.timeSigNum * (4.0 / graph.timeSigDen)
    measureDivs = int(round(beatsPerMeasure * divisions))
    totalMeasures = (
        max(1, int(lockedTotalMeasures))
        if lockedTotalMeasures is not None
        else _computeTotalMeasures(graph, measureDivs, beatsPerMeasure)
    )
    validInstIds = {inst.id for inst in preset.instruments}
    maxTotal = totalMeasures * measureDivs

    buckets = _bucketGraphEvents(graph, validInstIds, measureDivs, totalMeasures, divisions, cfg)
    wedgeStarts, wedgeStops = _buildWedgeMaps(graph, validInstIds, measureDivs, totalMeasures, divisions)
    pedalMap, unaMap = _buildPedalMaps(graph, measureDivs, totalMeasures, divisions)
    exprMap = _buildExpressionMap(graph, totalMeasures)

    tempoChangeByM = {max(0, min(totalMeasures - 1, t.measureNumber - 1)): t for t in graph.tempoChanges}
    tempoChangeByM.setdefault(0, TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=round(graph.tempoBpm, 2), label=""))
    tempoWords: dict[int, list[str]] = {}
    for tc in graph.tempoCurves:
        mIdx = min(totalMeasures - 1, _timeToAbsDiv(tc.startSec, graph, divisions) // measureDivs)
        tempoWords.setdefault(mIdx, []).append(tc.label)

    octaveMap: dict[tuple[str, int], dict[int, list[str]]] = {}
    for osh in graph.octaveShifts:
        if osh.instrumentId not in validInstIds:
            continue
        sAbs = max(0, min(maxTotal - 6, _timeToAbsDiv(osh.startSec, graph, divisions) - 3))
        eAbs = max(sAbs + 6, min(maxTotal, _timeToAbsDiv(osh.endSec, graph, divisions)))
        sm, em = min(totalMeasures - 1, sAbs // measureDivs), min(totalMeasures - 1, (eAbs - 1) // measureDivs)
        octaveMap.setdefault((osh.instrumentId, sm), {}).setdefault(sAbs - sm * measureDivs, []).append("down" if osh.shiftType == "8va" else "up")
        octaveMap.setdefault((osh.instrumentId, em), {}).setdefault(eAbs - em * measureDivs, []).append("stop")

    bpbInt = max(1, int(round(beatsPerMeasure)))
    hiddenTempo = _buildBeatIndexedMap(graph.beatTemposBpm, bpbInt, totalMeasures, divisions, float)
    hiddenDyn = _buildBeatIndexedMap(graph.beatPlaybackDynamics, bpbInt, totalMeasures, divisions, str)
    formByM: dict[int, list[FormMarkerEvent]] = {}
    for fm in graph.formMarkers:
        formByM.setdefault(max(0, min(totalMeasures - 1, fm.measureNumber - 1)), []).append(fm)

    return _ScoreMaps(
        totalMeasures=totalMeasures, measureDivs=measureDivs, divisions=divisions, buckets=buckets,
        wedgeStartsMap=wedgeStarts, wedgeStopsMap=wedgeStops, tempoChangeByMeasure=tempoChangeByM,
        tempoWordsByMeasure=tempoWords, exprWordsMap=exprMap, pedalMapByMeasure=pedalMap,
        unaCordaMapByMeasure=unaMap, octaveMap=octaveMap, hiddenTempoByMeasure=hiddenTempo,  # type: ignore[arg-type]
        hiddenDynByMeasure=hiddenDyn, formByMeasure=formByM,  # type: ignore[arg-type]
        useSphereVelocity=(graph.sphereProfile is not None) or bool(graph.beatTemposBpm),
    )


def _appendMeasureAttributes(
    mEl: ET.Element,
    graph: CandidateNoteGraph,
    divisions: int,
    staves: int | None,
    clefs: list[tuple[str, str]],
) -> None:
    attr = ET.SubElement(mEl, "attributes")
    ET.SubElement(attr, "divisions").text = str(divisions)
    keyEl = ET.SubElement(attr, "key")
    ET.SubElement(keyEl, "fifths").text = str(graph.keyFifths)
    ET.SubElement(keyEl, "mode").text = graph.keyMode
    timeEl = ET.SubElement(attr, "time")
    ET.SubElement(timeEl, "beats").text = str(graph.timeSigNum)
    ET.SubElement(timeEl, "beat-type").text = str(graph.timeSigDen)
    if staves is not None:
        ET.SubElement(attr, "staves").text = str(staves)
    for cIdx, (sign, line) in enumerate(clefs, start=1):
        clef = ET.SubElement(attr, "clef", number=str(cIdx)) if staves is not None else ET.SubElement(attr, "clef")
        ET.SubElement(clef, "sign").text = sign
        ET.SubElement(clef, "line").text = line


def _appendBackup(mEl: ET.Element, measureDivs: int) -> None:
    ET.SubElement(ET.SubElement(mEl, "backup"), "duration").text = str(measureDivs)


def _writeGrandStaffPiano(
    score: ET.Element,
    partList: ET.Element,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    smaps: _ScoreMaps,
) -> None:
    rhInst = preset.byId("piano_rh")
    sp = ET.SubElement(partList, "score-part", id="P1")
    ET.SubElement(sp, "part-name").text = "Piano"
    ET.SubElement(sp, "part-abbreviation").text = "Pno."
    si = ET.SubElement(sp, "score-instrument", id="P1-I1")
    ET.SubElement(si, "instrument-name").text = "Piano"
    ET.SubElement(si, "instrument-sound").text = rhInst.musicxmlSound
    mi = ET.SubElement(sp, "midi-instrument", id="P1-I1")
    ET.SubElement(mi, "midi-channel").text = "1"
    ET.SubElement(mi, "midi-program").text = str(rhInst.midiProgram)
    ET.SubElement(mi, "volume").text = "80"

    partEl = ET.SubElement(score, "part", id="P1")
    dynState: list[str | None] = [None]
    slurs: list[list[bool]] = [[False], [False], [False], [False]]
    lastSoundTempo: list[float | None] = [None]
    lastPlaybackDyn: list[str | None] = [None]
    activeWedgeRh: list[bool] = [False]

    for mIdx in range(smaps.totalMeasures):
        mEl = ET.SubElement(partEl, "measure", number=str(mIdx + 1))
        if mIdx == 0:
            _appendMeasureAttributes(mEl, graph, smaps.divisions, staves=2, clefs=[("G", "2"), ("F", "4")])
        mForms = smaps.formByMeasure.get(mIdx, [])
        _appendBarlineElements(mEl, mForms, location="left")
        for fm in mForms:
            if fm.markerType in {"segno", "coda", "rehearsal"}:
                _appendFormDirection(mEl, fm, staffNum=1)
        for label in smaps.tempoWordsByMeasure.get(mIdx, []):
            _appendTempoWordDirection(mEl, label, staffNum=1)
        for keyE in (("all", mIdx), ("piano_rh", mIdx)):
            for txt in smaps.exprWordsMap.get(keyE, []):
                _appendTempoWordDirection(mEl, txt, staffNum=1)

        _emitGrandStaffMeasureVoices(
            mEl, mIdx, mForms, graph, smaps, dynState, slurs, lastSoundTempo, lastPlaybackDyn, activeWedgeRh
        )
        _appendBarlineElements(mEl, mForms, location="right")


def _emitGrandStaffMeasureVoices(
    mEl: ET.Element,
    mIdx: int,
    mForms: list[FormMarkerEvent],
    graph: CandidateNoteGraph,
    smaps: _ScoreMaps,
    dynState: list[str | None],
    slurs: list[list[bool]],
    lastSoundTempo: list[float | None],
    lastPlaybackDyn: list[str | None],
    activeWedgeRh: list[bool],
) -> None:
    rhV1, rhV2 = smaps.buckets.get(("piano_rh", 1, mIdx), []), smaps.buckets.get(("piano_rh", 2, mIdx), [])
    lhV1, lhV2 = smaps.buckets.get(("piano_lh", 1, mIdx), []), smaps.buckets.get(("piano_lh", 2, mIdx), [])
    hasFerm = any(fm.markerType == "fermata" for fm in mForms)
    rhFerm = hasFerm and bool(rhV1)
    lhFerm = hasFerm and bool(lhV1) and ((not rhV1) or abs(max(e[0] for e in lhV1) - max(e[0] for e in rhV1)) <= 3)
    locFifths, locMode = graph.barLocalKeys.get(mIdx + 1, (graph.keyFifths, graph.keyMode))

    _emitVoiceMeasure(
        mEl, rhV1, smaps.measureDivs, voice=1, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
        divisions=smaps.divisions, dynState=dynState, slurState=slurs[0],
        wedgeStarts=smaps.wedgeStartsMap.get(("piano_rh", mIdx)), wedgeStops=smaps.wedgeStopsMap.get(("piano_rh", mIdx)),
        activeWedgeState=activeWedgeRh, octaveEvents=smaps.octaveMap.get(("piano_rh", mIdx)),
        fermataEnd=rhFerm, staffNum=1, keyFifths=locFifths, keyMode=locMode, emitDynamics=True,
        hiddenBeatTempos=smaps.hiddenTempoByMeasure.get(mIdx), lastSoundTempo=lastSoundTempo,
        hiddenBeatDynamics=smaps.hiddenDynByMeasure.get(mIdx), lastPlaybackDyn=lastPlaybackDyn,
        emitNoteVelocity=smaps.useSphereVelocity, tempoChangeEvent=smaps.tempoChangeByMeasure.get(mIdx),
        fallbackMeasureBpm=float(graph.tempoBpm),
    )
    if rhV2:
        _appendBackup(mEl, smaps.measureDivs)
        _emitVoiceMeasure(
            mEl, rhV2, smaps.measureDivs, voice=2, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
            divisions=smaps.divisions, slurState=slurs[1], staffNum=1, keyFifths=locFifths, keyMode=locMode,
            emitDynamics=False, emitNoteVelocity=smaps.useSphereVelocity,
        )
    _appendBackup(mEl, smaps.measureDivs)
    _emitVoiceMeasure(
        mEl, lhV1, smaps.measureDivs, voice=5, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
        divisions=smaps.divisions, slurState=slurs[2], pedalEvents=smaps.pedalMapByMeasure.get(mIdx),
        octaveEvents=smaps.octaveMap.get(("piano_lh", mIdx)), unaCordaEvents=smaps.unaCordaMapByMeasure.get(mIdx),
        fermataEnd=lhFerm, staffNum=2, keyFifths=locFifths, keyMode=locMode,
        emitDynamics=False, slurNumber=2, emitNoteVelocity=smaps.useSphereVelocity,
    )
    if lhV2:
        _appendBackup(mEl, smaps.measureDivs)
        _emitVoiceMeasure(
            mEl, lhV2, smaps.measureDivs, voice=6, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
            divisions=smaps.divisions, slurState=slurs[3], staffNum=2, keyFifths=locFifths, keyMode=locMode,
            emitDynamics=False, slurNumber=3, emitNoteVelocity=smaps.useSphereVelocity,
        )


def _writeMultipartEnsemble(
    score: ET.Element,
    partList: ET.Element,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    smaps: _ScoreMaps,
) -> None:
    partIds: dict[str, str] = {}
    for idx, inst in enumerate(preset.instruments, start=1):
        pid = f"P{idx}"
        partIds[inst.id] = pid
        sp = ET.SubElement(partList, "score-part", id=pid)
        ET.SubElement(sp, "part-name").text = inst.name
        ET.SubElement(sp, "part-abbreviation").text = inst.abbreviation
        si = ET.SubElement(sp, "score-instrument", id=f"{pid}-I1")
        ET.SubElement(si, "instrument-name").text = inst.name
        ET.SubElement(si, "instrument-sound").text = inst.musicxmlSound
        mi = ET.SubElement(sp, "midi-instrument", id=f"{pid}-I1")
        ch = 10 if inst.family == "percussion" else (idx if idx < 10 else idx + 1)
        ET.SubElement(mi, "midi-channel").text = str(((ch - 1) % 16) + 1)
        ET.SubElement(mi, "midi-program").text = str(inst.midiProgram)
        gain = 1.0 if graph.mixerBypassed else float(graph.instrumentGains.get(inst.id, 1.0))
        ET.SubElement(mi, "volume").text = str(int(round(max(15.0, min(100.0, 80.0 * gain)))))

    for pIdx, inst in enumerate(preset.instruments):
        _writeSingleEnsemblePart(score, partIds[inst.id], pIdx, inst, graph, preset, smaps)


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
        for txt in smaps.exprWordsMap.get(("all", mIdx), []):
            _appendTempoWordDirection(mEl, txt)
    for txt in smaps.exprWordsMap.get((instId, mIdx), []):
        _appendTempoWordDirection(mEl, txt)


def _writeSingleEnsemblePart(
    score: ET.Element,
    pid: str,
    pIdx: int,
    inst,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    smaps: _ScoreMaps,
) -> None:
    partEl = ET.SubElement(score, "part", id=pid)
    dynStateP: list[str | None] = [None]
    slurV1, slurV2 = [False], [False]
    lastSoundTempoP: list[float | None] = [None]
    lastPlaybackDynP: list[str | None] = [None]
    activeWedgeP: list[bool] = [False]
    isSolo = len(preset.instruments) == 1

    for mIdx in range(smaps.totalMeasures):
        mEl = ET.SubElement(partEl, "measure", number=str(mIdx + 1))
        if mIdx == 0:
            _appendMeasureAttributes(mEl, graph, smaps.divisions, staves=None, clefs=[(inst.clefSign, str(inst.clefLine))])
        mForms = smaps.formByMeasure.get(mIdx, [])
        _emitEnsembleMeasureHeaders(mEl, mIdx, pIdx, inst.id, mForms, smaps)

        locFifths, locMode = graph.barLocalKeys.get(mIdx + 1, (graph.keyFifths, graph.keyMode))
        v1Evts, v2Evts = smaps.buckets.get((inst.id, 1, mIdx), []), smaps.buckets.get((inst.id, 2, mIdx), [])
        _emitVoiceMeasure(
            mEl, v1Evts, smaps.measureDivs, voice=1, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
            divisions=smaps.divisions, dynState=dynStateP, slurState=slurV1,
            wedgeStarts=smaps.wedgeStartsMap.get((inst.id, mIdx)), wedgeStops=smaps.wedgeStopsMap.get((inst.id, mIdx)),
            activeWedgeState=activeWedgeP, octaveEvents=smaps.octaveMap.get((inst.id, mIdx)),
            fermataEnd=any(fm.markerType == "fermata" for fm in mForms), keyFifths=locFifths, keyMode=locMode,
            emitDynamics=True, hiddenBeatTempos=(smaps.hiddenTempoByMeasure.get(mIdx) if pIdx == 0 else None),
            lastSoundTempo=(lastSoundTempoP if pIdx == 0 else None),
            hiddenBeatDynamics=(smaps.hiddenDynByMeasure.get(mIdx) if isSolo else None),
            lastPlaybackDyn=(lastPlaybackDynP if isSolo else None),
            emitNoteVelocity=smaps.useSphereVelocity,
            tempoChangeEvent=(smaps.tempoChangeByMeasure.get(mIdx) if pIdx == 0 else None),
            fallbackMeasureBpm=float(graph.tempoBpm),
        )
        if v2Evts:
            _appendBackup(mEl, smaps.measureDivs)
            _emitVoiceMeasure(
                mEl, v2Evts, smaps.measureDivs, voice=2, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
                divisions=smaps.divisions, slurState=slurV2, keyFifths=locFifths, keyMode=locMode,
                emitDynamics=False, emitNoteVelocity=smaps.useSphereVelocity,
            )
        _appendBarlineElements(mEl, mForms, location="right")
