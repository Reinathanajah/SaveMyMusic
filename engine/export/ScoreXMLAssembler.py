from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from engine.conductor.RhythmQuantizer import splitSlotAcrossBarlines
from engine.Config import ExportConfig
from engine.export.DurationDecomposer import _MeasureEvent
from engine.export.ExportDirectionMaps import (  # noqa: F401
    _buildExpressionMap,
    _buildOctaveShiftMap,
    _buildPedalMaps,
    _buildWedgeMaps,
    _chainSustainPedalEvents,
    _timeToAbsDiv,
)
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure
from engine.export.NoteXMLBuilder import (
    _appendBarlineElements,
    _appendFormDirection,
    _appendTempoWordDirection,
)
from engine.Schema import CandidateNoteGraph, FormMarkerEvent, InstrumentationPreset, TempoChangeEvent


def _isGrandStaffPiano(preset: InstrumentationPreset) -> bool:
    return len(preset.instruments) == 2 and {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}


def _shouldCloseSlurAtBarEnd(
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]],
    instId: str,
    voiceIdx: int,
    mIdx: int,
    totalMeasures: int,
) -> bool:
    """R10: Close open slurs cleanly at EOF, voice-2 entry, or when next measure begins with a rest."""
    if mIdx >= totalMeasures - 1:
        return True
    otherVoice = 2 if voiceIdx == 1 else 1
    if buckets.get((instId, otherVoice, mIdx)):
        return True
    nxtEvts = buckets.get((instId, voiceIdx, mIdx + 1))
    if not nxtEvts:
        return True
    return min(e[0] for e in nxtEvts) > 0


def _resolveNextRhClef(
    curClef: tuple[str, str],
    rhEvts: list[_MeasureEvent],
) -> tuple[str, str]:
    """FIX-11: Dynamic RH treble/bass clef switching (avoids 4+ ledger lines below treble staff)."""
    if not rhEvts:
        return curClef
    pitches = sorted(e[2] for e in rhEvts)
    minP, maxP = pitches[0], pitches[-1]
    medP = pitches[len(pitches) // 2]
    if curClef == ("G", "2"):
        if len(pitches) >= 4 and maxP <= 66 and minP <= 52 and medP <= 58:
            return ("F", "4")
    elif maxP >= 67 or minP >= 55:
        return ("G", "2")
    return curClef


def _appendStaffClefChange(mEl: ET.Element, staffNum: int, clef: tuple[str, str]) -> None:
    attr = ET.SubElement(mEl, "attributes")
    clefEl = ET.SubElement(attr, "clef", number=str(staffNum))
    ET.SubElement(clefEl, "sign").text = clef[0]
    ET.SubElement(clefEl, "line").text = clef[1]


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
                    (
                        seg.startDiv, seg.endDiv, seg.midiPitch, seg.tiedFromPrev, seg.tiedToNext,
                        seg.dynamic, seg.articulation, seg.velocity, seg.isAdvisoryRedNote,
                    )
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
                (
                    cur - mIdx * measureDivs, segEnd - mIdx * measureDivs, n.midiPitch,
                    cur > startQ, segEnd < endQ and (mIdx + 1) < totalMeasures,
                    n.dynamic, n.articulation, n.velocity, n.isAdvisoryRedNote,
                )
            )
            cur = segEnd
    return buckets


def _buildBeatIndexedMap(seq: list, bpbInt: int, totalMeasures: int, divisions: int, cast) -> dict[int, dict[int, object]]:
    out: dict[int, dict[int, object]] = {}
    for bIdx, val in enumerate(seq):
        mI = bIdx // bpbInt
        if mI >= totalMeasures:
            break
        out.setdefault(mI, {})[(bIdx % bpbInt) * divisions] = cast(val)
    return out


def _filterContradictoryTempoWords(
    tempoWords: dict[int, list[str]],
    tempoChangeByM: dict[int, TempoChangeEvent],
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
        tc = tempoChangeByM.get(mIdx)
        prevBpm = prevBpmByM.get(mIdx)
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


def _prepareScoreMaps(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    divisions: int,
    cfg: ExportConfig,
    lockedTotalMeasures: int | None = None,
    editorialUrtext: bool = False,
) -> _ScoreMaps:
    beatsPerMeasure = graph.timeSigNum * (4.0 / graph.timeSigDen)
    measureDivs = int(round(beatsPerMeasure * divisions))
    totalMeasures = (
        max(1, int(lockedTotalMeasures))
        if lockedTotalMeasures is not None
        else _computeTotalMeasures(graph, measureDivs, beatsPerMeasure)
    )
    validInstIds = {inst.id for inst in preset.instruments}

    buckets = _bucketGraphEvents(graph, validInstIds, measureDivs, totalMeasures, divisions, cfg)
    wedgeStarts, wedgeStops = _buildWedgeMaps(
        graph, validInstIds, measureDivs, totalMeasures, divisions, editorialUrtext=editorialUrtext
    )
    pedalMap, unaMap = _buildPedalMaps(
        graph, measureDivs, totalMeasures, divisions, editorialUrtext=editorialUrtext, buckets=buckets
    )
    exprMap = _buildExpressionMap(graph, totalMeasures)

    tempoChangeByM = {max(0, min(totalMeasures - 1, t.measureNumber - 1)): t for t in graph.tempoChanges}
    tempoChangeByM.setdefault(0, TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=round(graph.tempoBpm, 2), label=""))
    tempoWords: dict[int, list[str]] = {}
    for tc in graph.tempoCurves:
        mIdx = min(totalMeasures - 1, _timeToAbsDiv(tc.startSec, graph, divisions) // measureDivs)
        tempoWords.setdefault(mIdx, []).append(tc.label)
    tempoWords = _filterContradictoryTempoWords(tempoWords, tempoChangeByM)

    octaveMap = _buildOctaveShiftMap(graph, validInstIds, measureDivs, totalMeasures, divisions, buckets=buckets)

    bpbInt = max(1, int(round(beatsPerMeasure)))
    hiddenTempo = {} if editorialUrtext else _buildBeatIndexedMap(graph.beatTemposBpm, bpbInt, totalMeasures, divisions, float)
    hiddenDyn = {} if editorialUrtext else _buildBeatIndexedMap(graph.beatPlaybackDynamics, bpbInt, totalMeasures, divisions, str)
    formByM: dict[int, list[FormMarkerEvent]] = {}
    for fm in graph.formMarkers:
        formByM.setdefault(max(0, min(totalMeasures - 1, fm.measureNumber - 1)), []).append(fm)

    return _ScoreMaps(
        totalMeasures=totalMeasures, measureDivs=measureDivs, divisions=divisions, buckets=buckets,
        wedgeStartsMap=wedgeStarts, wedgeStopsMap=wedgeStops, tempoChangeByMeasure=tempoChangeByM,
        tempoWordsByMeasure=tempoWords, exprWordsMap=exprMap, pedalMapByMeasure=pedalMap,
        unaCordaMapByMeasure=unaMap, octaveMap=octaveMap, hiddenTempoByMeasure=hiddenTempo,  # type: ignore[arg-type]
        hiddenDynByMeasure=hiddenDyn, formByMeasure=formByM,  # type: ignore[arg-type]
        useSphereVelocity=(False if editorialUrtext else ((graph.sphereProfile is not None) or bool(graph.beatTemposBpm))),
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
    rhClef: tuple[str, str] = ("G", "2")

    for mIdx in range(smaps.totalMeasures):
        mEl = ET.SubElement(partEl, "measure", number=str(mIdx + 1))
        if mIdx == 0:
            _appendMeasureAttributes(mEl, graph, smaps.divisions, staves=2, clefs=[rhClef, ("F", "4")])
        else:
            rhAll = smaps.buckets.get(("piano_rh", 1, mIdx), []) + smaps.buckets.get(("piano_rh", 2, mIdx), [])
            nxtClef = _resolveNextRhClef(rhClef, rhAll)
            if nxtClef != rhClef:
                rhClef = nxtClef
                _appendStaffClefChange(mEl, staffNum=1, clef=rhClef)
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
        closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, "piano_rh", 1, mIdx, smaps.totalMeasures),
    )
    if rhV2:
        _appendBackup(mEl, smaps.measureDivs)
        _emitVoiceMeasure(
            mEl, rhV2, smaps.measureDivs, voice=2, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
            divisions=smaps.divisions, slurState=slurs[1], staffNum=1, keyFifths=locFifths, keyMode=locMode,
            emitDynamics=False, emitNoteVelocity=smaps.useSphereVelocity,
            closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, "piano_rh", 2, mIdx, smaps.totalMeasures),
        )
    _appendBackup(mEl, smaps.measureDivs)
    _emitVoiceMeasure(
        mEl, lhV1, smaps.measureDivs, voice=5, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
        divisions=smaps.divisions, slurState=slurs[2], pedalEvents=smaps.pedalMapByMeasure.get(mIdx),
        octaveEvents=smaps.octaveMap.get(("piano_lh", mIdx)), unaCordaEvents=smaps.unaCordaMapByMeasure.get(mIdx),
        fermataEnd=lhFerm, staffNum=2, keyFifths=locFifths, keyMode=locMode,
        emitDynamics=False, slurNumber=2, emitNoteVelocity=smaps.useSphereVelocity,
        closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, "piano_lh", 1, mIdx, smaps.totalMeasures),
    )
    if lhV2:
        _appendBackup(mEl, smaps.measureDivs)
        _emitVoiceMeasure(
            mEl, lhV2, smaps.measureDivs, voice=6, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
            divisions=smaps.divisions, slurState=slurs[3], staffNum=2, keyFifths=locFifths, keyMode=locMode,
            emitDynamics=False, slurNumber=3, emitNoteVelocity=smaps.useSphereVelocity,
            closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, "piano_lh", 2, mIdx, smaps.totalMeasures),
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
            closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, inst.id, 1, mIdx, smaps.totalMeasures),
        )
        if v2Evts:
            _appendBackup(mEl, smaps.measureDivs)
            _emitVoiceMeasure(
                mEl, v2Evts, smaps.measureDivs, voice=2, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
                divisions=smaps.divisions, slurState=slurV2, keyFifths=locFifths, keyMode=locMode,
                emitDynamics=False, emitNoteVelocity=smaps.useSphereVelocity,
                closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, inst.id, 2, mIdx, smaps.totalMeasures),
            )
        _appendBarlineElements(mEl, mForms, location="right")
