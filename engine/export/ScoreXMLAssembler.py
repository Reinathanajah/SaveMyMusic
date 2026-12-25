from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Callable, TypeVar

from engine.conductor.RhythmQuantizer import splitSlotAcrossBarlines
from engine.Config import ExportConfig
from engine.export.DurationDecomposer import _MeasureEvent
from engine.export.ExportDirectionMaps import (
    _buildExpressionMap, _buildOctaveShiftMap, _buildPedalMaps, _buildWedgeMaps, _timeToAbsDiv,
)
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure
from engine.export.NoteXMLBuilder import _appendBarlineElements, _appendFormDirection, _appendTempoWordDirection
from engine.Schema import (
    CandidateNoteGraph, FormMarkerEvent, InstrumentationPreset, InstrumentSpec, TempoChangeEvent,
)
from engine.structure.BarGridSSOT import resolveBeatStepForMeter

_T = TypeVar("_T")
# GM MIDI melodic channel pool strictly excluding channel 10 (percussion drum kit)
_MELODIC_MIDI_CHANNELS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16)
_MIN_TEMPO_BPM: float = 20.0


def _isGrandStaffPiano(preset: InstrumentationPreset) -> bool:
    return len(preset.instruments) == 2 and {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}


def _shouldCloseSlurAtBarEnd(
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]],
    instId: str, voiceIdx: int, mIdx: int, totalMeasures: int,
) -> bool:
    """R10: Close open slurs cleanly at EOF, polyphonic bar splits, or when next bar starts with a rest."""
    if mIdx >= totalMeasures - 1:
        return True
    otherVoice = 2 if voiceIdx == 1 else 1
    if any(not e[8] for e in buckets.get((instId, otherVoice, mIdx), ())):
        return True
    nxtEvts = [e for e in buckets.get((instId, voiceIdx, mIdx + 1), ()) if not e[8]]
    return (not nxtEvts) or (min(e[0] for e in nxtEvts) > 0)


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
    return written + 12 if written < -7 else written


def _resolveNextRhClef(curClef: tuple[str, str], rhEvts: list[_MeasureEvent]) -> tuple[str, str]:
    """FIX-11: Dynamic RH treble/bass clef switching (avoids 4+ ledger lines below treble staff)."""
    if not rhEvts:
        return curClef
    p = sorted(e[2] for e in rhEvts)
    minP, maxP, medP = p[0], p[-1], p[len(p) // 2]
    if curClef == ("G", "2") and len(p) >= 4 and maxP <= 66 and minP <= 52 and medP <= 58:
        return ("F", "4")
    if curClef != ("G", "2") and (maxP >= 67 or minP >= 55):
        return ("G", "2")
    return curClef


def _resolveNextLhClef(curClef: tuple[str, str], lhEvts: list[_MeasureEvent]) -> tuple[str, str]:
    """Auto LH bass/treble clef switching when LH climbs 5+ ledger lines above bass staff (e.g. coda)."""
    if not lhEvts:
        return curClef
    p = sorted(e[2] for e in lhEvts)
    minP, maxP, medP = p[0], p[-1], p[len(p) // 2]
    if curClef == ("F", "4") and len(p) >= 3 and minP >= 60 and medP >= 67 and maxP >= 72:
        return ("G", "2")
    if curClef != ("F", "4") and (minP <= 52 or medP <= 57):
        return ("F", "4")
    return curClef


def _appendScorePart(
    partList: ET.Element, pid: str, name: str, abbr: str, sound: str, channel: int, program: int, volume: int,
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
    ET.SubElement(clefEl, "sign").text, ET.SubElement(clefEl, "line").text = clef


def _appendKeyChangeAttributes(mEl: ET.Element, fifths: int, mode: str) -> None:
    keyEl = ET.SubElement(ET.SubElement(mEl, "attributes"), "key")
    ET.SubElement(keyEl, "fifths").text, ET.SubElement(keyEl, "mode").text = str(fifths), mode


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
    return _ScoreMaps(
        totalMeasures=totalMeasures, measureDivs=measureDivs, divisions=divisions, buckets=buckets,
        wedgeStartsMap=wedgeStarts, wedgeStopsMap=wedgeStops, tempoChangeByMeasure=tempoChangeByM,
        tempoWordsByMeasure=tempoWords, exprWordsMap=exprMap, pedalMapByMeasure=pedalMap,
        unaCordaMapByMeasure=unaMap, octaveMap=octaveMap, hiddenTempoByMeasure=hiddenTempo,
        hiddenDynByMeasure=hiddenDyn, formByMeasure=formByM,
        useSphereVelocity=(False if editorialUrtext else ((graph.sphereProfile is not None) or bool(graph.beatTemposBpm))),
    )


def _appendMeasureAttributes(
    mEl: ET.Element, graph: CandidateNoteGraph, divisions: int, staves: int | None,
    clefs: list[tuple[str, str]], transposeSemitones: int = 0,
    keyFifths: int | None = None, keyMode: str | None = None,
) -> None:
    attr = ET.SubElement(mEl, "attributes")
    ET.SubElement(attr, "divisions").text = str(divisions)
    keyEl = ET.SubElement(attr, "key")
    effFifths = _writtenKeyFifths(graph.keyFifths, transposeSemitones) if keyFifths is None else keyFifths
    ET.SubElement(keyEl, "fifths").text = str(effFifths)
    ET.SubElement(keyEl, "mode").text = graph.keyMode if keyMode is None else keyMode
    timeEl = ET.SubElement(attr, "time")
    ET.SubElement(timeEl, "beats").text, ET.SubElement(timeEl, "beat-type").text = str(graph.timeSigNum), str(graph.timeSigDen)
    if staves is not None:
        ET.SubElement(attr, "staves").text = str(staves)
    for cIdx, (sign, line) in enumerate(clefs, start=1):
        clef = ET.SubElement(attr, "clef", number=str(cIdx)) if staves is not None else ET.SubElement(attr, "clef")
        ET.SubElement(clef, "sign").text, ET.SubElement(clef, "line").text = sign, line
    if transposeSemitones != 0:
        octShift = int(math.trunc(transposeSemitones / 12))
        chromShift = int(transposeSemitones) - 12 * octShift
        diatShift = int(round(chromShift * 7.0 / 12.0))
        transEl = ET.SubElement(attr, "transpose")
        ET.SubElement(transEl, "diatonic").text, ET.SubElement(transEl, "chromatic").text = str(diatShift), str(chromShift)
        if octShift != 0:
            ET.SubElement(transEl, "octave-change").text = str(octShift)


def _appendBackup(mEl: ET.Element, measureDivs: int) -> None:
    ET.SubElement(ET.SubElement(mEl, "backup"), "duration").text = str(measureDivs)


def _allVoiceEvents(buckets: dict[tuple[str, int, int], list[_MeasureEvent]], instId: str, mIdx: int) -> list[_MeasureEvent]:
    out: list[_MeasureEvent] = []
    for v in (1, 2, 3, 4):
        out.extend(buckets.get((instId, v, mIdx), ()))
    return out


def _emitSecondaryVoices(
    mEl: ET.Element, instId: str, mIdx: int, voiceOffset: int, staffNum: int | None,
    slurOffset: int, locFifths: int, locMode: str, graph: CandidateNoteGraph,
    smaps: _ScoreMaps, slurs: list[list[bool]], transposeSemitones: int = 0,
) -> None:
    for v in (2, 3, 4):
        evts = smaps.buckets.get((instId, v, mIdx), [])
        if not evts:
            continue
        if transposeSemitones != 0:
            evts = _transposeMeasureEvents(evts, transposeSemitones)
        _appendBackup(mEl, smaps.measureDivs)
        _emitVoiceMeasure(
            mEl, evts, smaps.measureDivs, voice=voiceOffset + v, timeSigNum=graph.timeSigNum,
            timeSigDen=graph.timeSigDen, divisions=smaps.divisions, slurState=slurs[slurOffset + v - 1],
            staffNum=staffNum, keyFifths=locFifths, keyMode=locMode, emitDynamics=False,
            slurNumber=slurOffset + v, emitNoteVelocity=smaps.useSphereVelocity,
            closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, instId, v, mIdx, smaps.totalMeasures),
        )


def _writeGrandStaffPiano(
    score: ET.Element, partList: ET.Element, graph: CandidateNoteGraph,
    preset: InstrumentationPreset, smaps: _ScoreMaps,
) -> None:
    rhInst = preset.byId("piano_rh")
    _appendScorePart(partList, "P1", "Piano", "Pno.", rhInst.musicxmlSound, 1, rhInst.midiProgram, 80)
    partEl = ET.SubElement(score, "part", id="P1")
    dynState: list[str | None] = [None]
    slurs: list[list[bool]] = [[False] for _ in range(8)]
    lastSoundTempo: list[float | None] = [None]
    lastPlaybackDyn: list[str | None] = [None]
    activeWedgeRh, activeWedgeLh = [False], [False]
    rhClef, lhClef = ("G", "2"), ("F", "4")
    curKey = graph.barLocalKeys.get(1, (graph.keyFifths, graph.keyMode))

    for mIdx in range(smaps.totalMeasures):
        mEl = ET.SubElement(partEl, "measure", number=str(mIdx + 1))
        locKey = graph.barLocalKeys.get(mIdx + 1, curKey)
        if mIdx == 0:
            _appendMeasureAttributes(mEl, graph, smaps.divisions, staves=2, clefs=[rhClef, lhClef], keyFifths=locKey[0], keyMode=locKey[1])
        else:
            if locKey != curKey:
                _appendKeyChangeAttributes(mEl, locKey[0], locKey[1])
                curKey = locKey
            nxtRh = _resolveNextRhClef(rhClef, _allVoiceEvents(smaps.buckets, "piano_rh", mIdx))
            if nxtRh != rhClef:
                rhClef = nxtRh
                _appendStaffClefChange(mEl, staffNum=1, clef=rhClef)
            nxtLh = _resolveNextLhClef(lhClef, _allVoiceEvents(smaps.buckets, "piano_lh", mIdx))
            if nxtLh != lhClef:
                lhClef = nxtLh
                _appendStaffClefChange(mEl, staffNum=2, clef=lhClef)

        mForms = smaps.formByMeasure.get(mIdx, [])
        _appendBarlineElements(mEl, mForms, location="left")
        for fm in mForms:
            if fm.markerType in {"segno", "coda", "rehearsal"}:
                _appendFormDirection(mEl, fm, staffNum=1)
        for label in smaps.tempoWordsByMeasure.get(mIdx, []):
            _appendTempoWordDirection(mEl, label, staffNum=1)
        for iid, stN in (("all", 1), ("piano_rh", 1), ("piano_lh", 2)):
            for txt in smaps.exprWordsMap.get((iid, mIdx), []):
                _appendTempoWordDirection(mEl, txt, staffNum=stN)
        _emitGrandStaffMeasureVoices(
            mEl, mIdx, mForms, graph, smaps, dynState, slurs, lastSoundTempo,
            lastPlaybackDyn, activeWedgeRh, activeWedgeLh, locKey,
        )
        _appendBarlineElements(mEl, mForms, location="right")


def _emitGrandStaffMeasureVoices(
    mEl: ET.Element, mIdx: int, mForms: list[FormMarkerEvent], graph: CandidateNoteGraph,
    smaps: _ScoreMaps, dynState: list[str | None], slurs: list[list[bool]],
    lastSoundTempo: list[float | None], lastPlaybackDyn: list[str | None],
    activeWedgeRh: list[bool], activeWedgeLh: list[bool], locKey: tuple[int, str],
) -> None:
    rhV1 = smaps.buckets.get(("piano_rh", 1, mIdx), [])
    lhV1 = smaps.buckets.get(("piano_lh", 1, mIdx), [])
    rhHasAny = bool(_allVoiceEvents(smaps.buckets, "piano_rh", mIdx))
    hasFerm = any(fm.markerType == "fermata" for fm in mForms)
    rhFerm = hasFerm and bool(rhV1)
    lhFerm = hasFerm and bool(lhV1) and ((not rhV1) or abs(max(e[0] for e in lhV1) - max(e[0] for e in rhV1)) <= 3)
    locFifths, locMode = locKey

    _emitVoiceMeasure(
        mEl, rhV1, smaps.measureDivs, voice=1, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
        divisions=smaps.divisions, dynState=dynState, slurState=slurs[0],
        wedgeStarts=smaps.wedgeStartsMap.get(("piano_rh", mIdx)), wedgeStops=smaps.wedgeStopsMap.get(("piano_rh", mIdx)),
        activeWedgeState=activeWedgeRh, octaveEvents=smaps.octaveMap.get(("piano_rh", mIdx)),
        fermataEnd=rhFerm, staffNum=1, keyFifths=locFifths, keyMode=locMode, emitDynamics=True, slurNumber=1,
        hiddenBeatTempos=smaps.hiddenTempoByMeasure.get(mIdx), lastSoundTempo=lastSoundTempo,
        hiddenBeatDynamics=smaps.hiddenDynByMeasure.get(mIdx), lastPlaybackDyn=lastPlaybackDyn,
        emitNoteVelocity=smaps.useSphereVelocity, tempoChangeEvent=smaps.tempoChangeByMeasure.get(mIdx),
        fallbackMeasureBpm=float(graph.tempoBpm),
        closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, "piano_rh", 1, mIdx, smaps.totalMeasures),
    )
    _emitSecondaryVoices(mEl, "piano_rh", mIdx, voiceOffset=0, staffNum=1, slurOffset=0, locFifths=locFifths, locMode=locMode, graph=graph, smaps=smaps, slurs=slurs)
    _appendBackup(mEl, smaps.measureDivs)
    _emitVoiceMeasure(
        mEl, lhV1, smaps.measureDivs, voice=5, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
        divisions=smaps.divisions, dynState=(dynState if not rhHasAny else None), slurState=slurs[4],
        wedgeStarts=smaps.wedgeStartsMap.get(("piano_lh", mIdx)), wedgeStops=smaps.wedgeStopsMap.get(("piano_lh", mIdx)),
        activeWedgeState=activeWedgeLh, pedalEvents=smaps.pedalMapByMeasure.get(mIdx),
        octaveEvents=smaps.octaveMap.get(("piano_lh", mIdx)), unaCordaEvents=smaps.unaCordaMapByMeasure.get(mIdx),
        fermataEnd=lhFerm, staffNum=2, keyFifths=locFifths, keyMode=locMode,
        emitDynamics=(not rhHasAny), slurNumber=5, emitNoteVelocity=smaps.useSphereVelocity,
        closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, "piano_lh", 1, mIdx, smaps.totalMeasures),
    )
    _emitSecondaryVoices(mEl, "piano_lh", mIdx, voiceOffset=4, staffNum=2, slurOffset=4, locFifths=locFifths, locMode=locMode, graph=graph, smaps=smaps, slurs=slurs)


def _partAcceptsPedals(inst: InstrumentSpec, preset: InstrumentationPreset) -> bool:
    iid = inst.id.lower()
    if iid == "piano_rh" and any(i.id == "piano_lh" for i in preset.instruments):
        return False
    return inst.family == "keyboard" or "piano" in iid or "harp" in iid


def _transposeMeasureEvents(events: list[_MeasureEvent], transposeSemitones: int) -> list[_MeasureEvent]:
    if transposeSemitones == 0 or not events:
        return events
    if not all(0 <= int(e[2]) - transposeSemitones <= 127 for e in events):
        return events
    return [(e[0], e[1], int(e[2]) - transposeSemitones, *e[3:]) for e in events]


def _writeMultipartEnsemble(
    score: ET.Element, partList: ET.Element, graph: CandidateNoteGraph,
    preset: InstrumentationPreset, smaps: _ScoreMaps,
) -> None:
    if not preset.instruments:
        raise ValueError("InstrumentationPreset must contain at least one instrument")
    partIds: dict[str, str] = {}
    melodicIdx = 0
    for idx, inst in enumerate(preset.instruments, start=1):
        pid = f"P{idx}"
        partIds[inst.id] = pid
        if inst.family == "percussion":
            ch = 10
        else:
            ch = _MELODIC_MIDI_CHANNELS[melodicIdx % len(_MELODIC_MIDI_CHANNELS)]
            melodicIdx += 1
        rawGain = 1.0 if graph.mixerBypassed else float(graph.instrumentGains.get(inst.id, 1.0))
        safeGain = rawGain if math.isfinite(rawGain) and rawGain > 0.0 else 1.0
        vol = int(round(max(15.0, min(100.0, 80.0 * safeGain))))
        _appendScorePart(partList, pid, inst.name, inst.abbreviation, inst.musicxmlSound, ch, inst.midiProgram, vol)

    for pIdx, inst in enumerate(preset.instruments):
        _writeSingleEnsemblePart(score, partIds[inst.id], pIdx, inst, graph, preset, smaps)


def _emitEnsembleMeasureHeaders(
    mEl: ET.Element, mIdx: int, pIdx: int, instId: str, mForms: list[FormMarkerEvent], smaps: _ScoreMaps,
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
    score: ET.Element, pid: str, pIdx: int, inst: InstrumentSpec,
    graph: CandidateNoteGraph, preset: InstrumentationPreset, smaps: _ScoreMaps,
) -> None:
    partEl = ET.SubElement(score, "part", id=pid)
    dynStateP: list[str | None] = [None]
    slurs: list[list[bool]] = [[False] for _ in range(4)]
    lastSoundTempoP: list[float | None] = [None]
    lastPlaybackDynP: list[str | None] = [None]
    activeWedgeP: list[bool] = [False]
    acceptsPedals = _partAcceptsPedals(inst, preset)
    tSemi = int(getattr(inst, "transposeSemitones", 0) or 0)
    curKey = graph.barLocalKeys.get(1, (graph.keyFifths, graph.keyMode))

    for mIdx in range(smaps.totalMeasures):
        mEl = ET.SubElement(partEl, "measure", number=str(mIdx + 1))
        locKey = graph.barLocalKeys.get(mIdx + 1, curKey)
        wFifths = _writtenKeyFifths(locKey[0], tSemi)
        if mIdx == 0:
            _appendMeasureAttributes(
                mEl, graph, smaps.divisions, staves=None, clefs=[(inst.clefSign, str(inst.clefLine))],
                transposeSemitones=tSemi, keyFifths=wFifths, keyMode=locKey[1],
            )
        elif locKey != curKey:
            _appendKeyChangeAttributes(mEl, wFifths, locKey[1])
            curKey = locKey
        mForms = smaps.formByMeasure.get(mIdx, [])
        _emitEnsembleMeasureHeaders(mEl, mIdx, pIdx, inst.id, mForms, smaps)

        v1Evts = _transposeMeasureEvents(smaps.buckets.get((inst.id, 1, mIdx), []), tSemi)
        _emitVoiceMeasure(
            mEl, v1Evts, smaps.measureDivs, voice=1, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
            divisions=smaps.divisions, dynState=dynStateP, slurState=slurs[0],
            wedgeStarts=smaps.wedgeStartsMap.get((inst.id, mIdx)), wedgeStops=smaps.wedgeStopsMap.get((inst.id, mIdx)),
            activeWedgeState=activeWedgeP,
            pedalEvents=(smaps.pedalMapByMeasure.get(mIdx) if acceptsPedals else None),
            octaveEvents=smaps.octaveMap.get((inst.id, mIdx)),
            unaCordaEvents=(smaps.unaCordaMapByMeasure.get(mIdx) if acceptsPedals else None),
            fermataEnd=any(fm.markerType == "fermata" for fm in mForms),
            keyFifths=wFifths, keyMode=locKey[1], emitDynamics=True, slurNumber=1,
            hiddenBeatTempos=(smaps.hiddenTempoByMeasure.get(mIdx) if pIdx == 0 else None),
            lastSoundTempo=(lastSoundTempoP if pIdx == 0 else None),
            hiddenBeatDynamics=smaps.hiddenDynByMeasure.get(mIdx), lastPlaybackDyn=lastPlaybackDynP,
            emitNoteVelocity=smaps.useSphereVelocity,
            tempoChangeEvent=(smaps.tempoChangeByMeasure.get(mIdx) if pIdx == 0 else None),
            fallbackMeasureBpm=float(graph.tempoBpm),
            closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, inst.id, 1, mIdx, smaps.totalMeasures),
        )
        _emitSecondaryVoices(mEl, inst.id, mIdx, voiceOffset=0, staffNum=None, slurOffset=0, locFifths=wFifths, locMode=locKey[1], graph=graph, smaps=smaps, slurs=slurs, transposeSemitones=tSemi)
        _appendBarlineElements(mEl, mForms, location="right")
