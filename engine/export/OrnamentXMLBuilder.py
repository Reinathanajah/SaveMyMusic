from __future__ import annotations

import math
import xml.etree.ElementTree as ET

from engine.conductor.ChordClusterSSOT import clusterNotesByOnset
from engine.export.EngravingLayoutPass import reducePedalActionsAtDiv
from engine.export.HarmonicPitchSpeller import reconcileSpellingFifths
from engine.export.NoteXMLBuilder import (
    _appendDynamicDirection,
    _appendPedalDirection,
    _appendPitchOrRest,
    _appendTempoChangeDirection,
    _appendTempoWordDirection,
    _resolveAccidentalText,
)
from engine.Schema import CandidateNoteGraph, GraceNoteSpec, NoteEvent, OrnamentEvent, TempoChangeEvent

CADENZA_DIV_SCALE: int = 20
CADENZA_DIVISIONS: int = 480
_MAX_CADENZA_DIV_SCALE: int = 4096
_CADENZA_CHORD_GAP_SEC: float = 0.022


def buildOrnamentEmitMaps(
    graph: CandidateNoteGraph,
    measureDivs: int,
    totalMeasures: int,
) -> tuple[
    dict[tuple[str, int, int], dict[tuple[int, int], tuple[str, int]]],
    dict[tuple[str, int, int], dict[int, list[GraceNoteSpec]]],
    dict[tuple[str, int], OrnamentEvent],
]:
    """Index per-(staff, voice, measure) arpeggiates, leading graces, and cadenza bars."""
    arpMaps: dict[tuple[str, int, int], dict[tuple[int, int], tuple[str, int]]] = {}
    graceMaps: dict[tuple[str, int, int], dict[int, list[GraceNoteSpec]]] = {}
    for sl in graph.quantizedSlots:
        mIdx = sl.startDiv // measureDivs
        if mIdx < 0 or mIdx >= totalMeasures:
            continue
        relStart = sl.startDiv % measureDivs
        key = (sl.instrumentId, max(1, min(4, int(sl.voice))), mIdx)
        if sl.arpeggiateDirection in ("up", "down"):
            arpMaps.setdefault(key, {})[(relStart, int(sl.midiPitch))] = (
                sl.arpeggiateDirection,
                int(sl.arpeggiateNumber or 1),
            )
        if sl.leadingGraces:
            bucket = graceMaps.setdefault(key, {}).setdefault(relStart, [])
            seen = {(g.midiPitch, g.onsetSec) for g in bucket}
            for g in sl.leadingGraces:
                gk = (g.midiPitch, g.onsetSec)
                if gk not in seen:
                    bucket.append(g)
                    seen.add(gk)
    cadenzaMap: dict[tuple[str, int], OrnamentEvent] = {}
    for orn in graph.ornaments:
        if orn.ornamentType != "cadenza_fioritura":
            continue
        mIdx = int(orn.barNumber) - 1
        if 0 <= mIdx < totalMeasures:
            cadenzaMap[(orn.instrumentId, mIdx)] = orn
    return arpMaps, graceMaps, cadenzaMap


def appendLeadingGraces(
    measureEl: ET.Element,
    graces: list[GraceNoteSpec],
    voice: int,
    staffNum: int | None,
    keyFifths: int,
    keyMode: str,
    scoreKeyFifths: int | None = None,
) -> None:
    """Emit zero-duration MusicXML 4.0 `<grace slash='yes|no'/>` notes right before their host."""
    refFifths = scoreKeyFifths if scoreKeyFifths is not None else keyFifths
    spellFifths = reconcileSpellingFifths(keyFifths, refFifths)
    for idx, g in enumerate(graces):
        noteEl = ET.SubElement(measureEl, "note")
        ET.SubElement(noteEl, "grace", slash="yes" if g.slash else "no")
        pitchInfo = _appendPitchOrRest(noteEl, int(g.midiPitch), False, spellFifths, keyMode, 0)
        ET.SubElement(noteEl, "voice").text = str(voice)
        useSixteenth = g.slash or len(graces) >= 4
        ET.SubElement(noteEl, "type").text = "16th" if useSixteenth else "eighth"
        accText = _resolveAccidentalText(measureEl, pitchInfo, refFifths, False, staffNum)
        if accText:
            ET.SubElement(noteEl, "accidental").text = accText
        if staffNum is not None:
            ET.SubElement(noteEl, "staff").text = str(staffNum)
        if len(graces) >= 2:
            bState = "begin" if idx == 0 else ("end" if idx == len(graces) - 1 else "continue")
            ET.SubElement(noteEl, "beam", number="1").text = bState
            if useSixteenth:
                ET.SubElement(noteEl, "beam", number="2").text = bState


def attachArpeggiateToLastNote(
    measureEl: ET.Element,
    direction: str,
    number: int = 1,
) -> None:
    """Attach `<arpeggiate direction='up|down' number='N'/>` to the just-emitted `<note>`."""
    if direction not in ("up", "down") or len(measureEl) == 0:
        return
    noteEl = measureEl[-1]
    if noteEl.tag != "note" or noteEl.find("pitch") is None:
        return
    notations = noteEl.find("notations")
    if notations is None:
        notations = ET.SubElement(noteEl, "notations")
    ET.SubElement(notations, "arpeggiate", direction=direction, number=str(max(1, int(number))))


def appendDivisionsChange(measureEl: ET.Element, divisions: int) -> None:
    """Switch `<attributes><divisions>` locally at a measure boundary."""
    attr = ET.SubElement(measureEl, "attributes")
    ET.SubElement(attr, "divisions").text = str(int(divisions))


def _groupCadenzaStrikes(notes: list[NoteEvent]) -> list[list[NoteEvent]]:
    ordered = sorted(notes, key=lambda n: (n.onsetSec, n.midiPitch))
    raw = clusterNotesByOnset(ordered, _CADENZA_CHORD_GAP_SEC, onsetKey=lambda n: float(n.onsetSec))
    out: list[list[NoteEvent]] = []
    for grp in raw:
        dedup: dict[int, NoteEvent] = {}
        for n in sorted(grp, key=lambda x: (x.onsetSec, x.midiPitch)):
            dedup.setdefault(n.midiPitch, n)
        out.append(list(dedup.values()))
    return out


def _emitCadenzaTempoDir(
    measureEl: ET.Element,
    staffNum: int | None,
    timeSigNum: int,
    timeSigDen: int,
    fallbackBpm: float,
    tempoChangeEvent: TempoChangeEvent | None,
    hiddenBeatTempos: dict[int, float] | None,
    lastSoundTempo: list[float | None] | None,
) -> None:
    if tempoChangeEvent is not None:
        eff = float(hiddenBeatTempos.get(0, tempoChangeEvent.tempoBpm)) if hiddenBeatTempos else float(tempoChangeEvent.tempoBpm)
        _appendTempoChangeDirection(
            measureEl, float(tempoChangeEvent.tempoBpm), label=tempoChangeEvent.label,
            staffNum=staffNum, playbackTempoBpm=eff, timeSigNum=timeSigNum, timeSigDen=timeSigDen,
        )
        if lastSoundTempo is not None:
            lastSoundTempo[0] = eff
        return
    if not hiddenBeatTempos:
        return
    bpm0 = float(next(iter(hiddenBeatTempos.values()), fallbackBpm))
    if lastSoundTempo is None or lastSoundTempo[0] is None or abs(bpm0 - lastSoundTempo[0]) >= 0.4:
        ET.SubElement(measureEl, "sound", tempo=f"{bpm0:.2f}")
        if lastSoundTempo is not None:
            lastSoundTempo[0] = bpm0


def _emitCadenzaMidTemposUpTo(
    measureEl: ET.Element,
    hiddenBeatTempos: dict[int, float] | None,
    usedTempos: set[int],
    curScaledDiv: int,
    divScale: int,
    lastSoundTempo: list[float | None] | None,
) -> None:
    if not hiddenBeatTempos:
        return
    for d in sorted(hiddenBeatTempos):
        if d > 0 and d not in usedTempos and d * divScale <= curScaledDiv:
            bpm = float(hiddenBeatTempos[d])
            usedTempos.add(d)
            if lastSoundTempo is None or lastSoundTempo[0] is None or abs(bpm - lastSoundTempo[0]) >= 0.4:
                ET.SubElement(measureEl, "sound", tempo=f"{bpm:.2f}")
                if lastSoundTempo is not None:
                    lastSoundTempo[0] = bpm


def _resolveCadenzaNotes(orn: OrnamentEvent, graph: CandidateNoteGraph) -> list[NoteEvent]:
    if orn.ornamentId:
        byId = [n for n in graph.notes if n.ornamentId == orn.ornamentId]
        if byId:
            return byId
    return [graph.notes[i] for i in orn.memberNoteIndices if 0 <= i < len(graph.notes)]


def computeCadenzaMeasureDivScale(
    rhCad: OrnamentEvent | None,
    lhCad: OrnamentEvent | None,
    graph: CandidateNoteGraph,
    measureDivs: int,
) -> int:
    """Compute minimal exact LCM division scale so all cadenza voices have uniform integer durations."""
    scale = 1
    for orn in (rhCad, lhCad):
        if orn is None:
            continue
        nGroups = len(_groupCadenzaStrikes(_resolveCadenzaNotes(orn, graph)))
        if nGroups > 0:
            req = nGroups // math.gcd(measureDivs, nGroups)
            cand = math.lcm(scale, req)
            if cand <= _MAX_CADENZA_DIV_SCALE:
                scale = cand
            elif scale < CADENZA_DIV_SCALE:
                fallback = math.lcm(scale, CADENZA_DIV_SCALE)
                scale = fallback if fallback <= _MAX_CADENZA_DIV_SCALE else CADENZA_DIV_SCALE
    return max(1, scale)


def _emitCadenzaPedalAndUna(
    measureEl: ET.Element,
    staffNum: int | None,
    pedalEvents: dict[int, list[str]] | None,
    unaCordaEvents: dict[int, list[str]] | None,
    usedPed: set[int],
    usedUna: set[int],
    curScaledDiv: int,
    divScale: int,
    flushAll: bool = False,
) -> None:
    if pedalEvents:
        for d in sorted(pedalEvents):
            if d not in usedPed and (flushAll or d * divScale <= curScaledDiv):
                for act in reducePedalActionsAtDiv(pedalEvents[d]):
                    _appendPedalDirection(measureEl, act, staffNum=staffNum)
                usedPed.add(d)
    if unaCordaEvents:
        for d in sorted(unaCordaEvents):
            if d not in usedUna and (flushAll or d * divScale <= curScaledDiv):
                for txt in unaCordaEvents[d]:
                    _appendTempoWordDirection(measureEl, txt, staffNum=staffNum, placement="below")
                usedUna.add(d)


def _groupsPitchBounds(groups: list[list[NoteEvent]]) -> tuple[int, int]:
    lo, hi = 128, -1
    for grp in groups:
        for n in grp:
            p = int(n.midiPitch)
            if p < lo:
                lo = p
            if p > hi:
                hi = p
    return lo, hi


def _shouldSwitchCadenzaToTreble(remCount: int, curLo: int, remLo: int, remHi: int) -> bool:
    if remCount >= 3 and curLo >= 60 and remLo >= 57 and remHi >= 72:
        return True
    return curLo >= 70 and remLo >= 64


def _shouldSwitchCadenzaToBass(remCount: int, curHi: int, remLo: int, remHi: int) -> bool:
    if remCount >= 3 and curHi <= 60 and remHi <= 64 and remLo <= 48:
        return True
    return curHi <= 50 and remHi <= 55


def _resolveCadenzaMidClef(
    curClef: tuple[str, str] | None,
    groups: list[list[NoteEvent]],
    grpIdx: int,
) -> tuple[str, str] | None:
    remCount = len(groups) - grpIdx
    if curClef is None or remCount < 2:
        return curClef
    curLo, curHi = _groupsPitchBounds([groups[grpIdx]])
    remLo, remHi = _groupsPitchBounds(groups[grpIdx:])
    if curClef == ("F", "4") and _shouldSwitchCadenzaToTreble(remCount, curLo, remLo, remHi):
        return ("G", "2")
    if curClef == ("G", "2") and _shouldSwitchCadenzaToBass(remCount, curHi, remLo, remHi):
        return ("F", "4")
    return curClef


def _appendCadenzaClefChange(measureEl: ET.Element, staffNum: int | None, clef: tuple[str, str]) -> None:
    attr = ET.SubElement(measureEl, "attributes")
    clefEl = ET.SubElement(attr, "clef", number=str(staffNum)) if staffNum is not None else ET.SubElement(attr, "clef")
    ET.SubElement(clefEl, "sign").text, ET.SubElement(clefEl, "line").text = clef


def _emitCadenzaHeaderDirections(
    measureEl: ET.Element,
    staffNum: int | None,
    timeSigNum: int,
    timeSigDen: int,
    fallbackBpm: float,
    tempoChangeEvent: TempoChangeEvent | None,
    hiddenBeatTempos: dict[int, float] | None,
    lastSoundTempo: list[float | None] | None,
    dynState: list[str | None] | None,
    emitDynamics: bool,
    firstDyn: str,
) -> None:
    _emitCadenzaTempoDir(
        measureEl, staffNum, timeSigNum, timeSigDen, fallbackBpm,
        tempoChangeEvent, hiddenBeatTempos, lastSoundTempo,
    )
    if emitDynamics and firstDyn and (dynState is None or dynState[0] != firstDyn):
        _appendDynamicDirection(measureEl, firstDyn, staffNum=staffNum)
        if dynState is not None:
            dynState[0] = firstDyn


_FULL_BAR_UNITS: tuple[tuple[float, str, bool], ...] = (
    (6.0, "whole", True),
    (4.0, "whole", False),
    (3.0, "half", True),
    (2.0, "half", False),
    (1.5, "quarter", True),
    (1.0, "quarter", False),
    (0.75, "eighth", True),
    (0.5, "eighth", False),
)


def _fullBarNoteSegments(beatsPerMeasure: float) -> list[tuple[str, bool, float]]:
    """Decompose any bar length (3/8, 2/4, 3/4, 6/8, 7/8, 4/4, 5/4, 12/8) into exact tied noteheads."""
    rem = max(0.5, round(float(beatsPerMeasure) * 4.0) / 4.0)
    if abs(rem - 3.5) < 1e-6:
        return [("half", False, 2.0), ("quarter", True, 1.5)]
    segs: list[tuple[str, bool, float]] = []
    for unit, nType, dotted in _FULL_BAR_UNITS:
        while rem + 1e-6 >= unit:
            segs.append((nType, dotted, unit))
            rem = round(rem - unit, 4)
    return segs or [("quarter", False, 1.0)]


def _fullBarNoteType(beatsPerMeasure: float) -> tuple[str, bool]:
    segs = _fullBarNoteSegments(beatsPerMeasure)
    return segs[0][0], segs[0][1]


def _appendFullBarCompanionNoteXml(
    measureEl: ET.Element,
    note: NoteEvent,
    dur: int,
    voice: int,
    staffNum: int | None,
    isChord: bool,
    beatsPerMeasure: float,
    keyFifths: int,
    keyMode: str,
    scoreKeyFifths: int | None,
) -> None:
    segs = _fullBarNoteSegments(beatsPerMeasure)
    totalUnits = sum(s[2] for s in segs)
    refFifths = scoreKeyFifths if scoreKeyFifths is not None else keyFifths
    spellFifths = reconcileSpellingFifths(keyFifths, refFifths)
    remDur = int(dur)
    for sIdx, (barType, isDotted, unit) in enumerate(segs):
        segDur = remDur if sIdx == len(segs) - 1 else max(1, int(round(int(dur) * (unit / totalUnits))))
        remDur = max(1, remDur - segDur)
        tieStop, tieStart = (sIdx > 0), (sIdx < len(segs) - 1)
        noteEl = ET.SubElement(measureEl, "note")
        if isChord:
            ET.SubElement(noteEl, "chord")
        pitchInfo = _appendPitchOrRest(noteEl, int(note.midiPitch), False, spellFifths, keyMode, 0)
        ET.SubElement(noteEl, "duration").text = str(segDur)
        if tieStop:
            ET.SubElement(noteEl, "tie", type="stop")
        if tieStart:
            ET.SubElement(noteEl, "tie", type="start")
        ET.SubElement(noteEl, "voice").text = str(voice)
        ET.SubElement(noteEl, "type").text = barType
        if isDotted:
            ET.SubElement(noteEl, "dot")
        accText = _resolveAccidentalText(measureEl, pitchInfo, refFifths, tieStop, staffNum)
        if accText:
            ET.SubElement(noteEl, "accidental").text = accText
        if staffNum is not None:
            ET.SubElement(noteEl, "staff").text = str(staffNum)
        if tieStop or tieStart:
            notEl = ET.SubElement(noteEl, "notations")
            if tieStop:
                ET.SubElement(notEl, "tied", type="stop")
            if tieStart:
                ET.SubElement(notEl, "tied", type="start")


def _appendCadenzaNoteXml(
    measureEl: ET.Element,
    note: NoteEvent,
    dur: int,
    voice: int,
    staffNum: int | None,
    isChord: bool,
    nGroups: int,
    normalSixteenths: int,
    grpIdx: int,
    keyFifths: int,
    keyMode: str,
    scoreKeyFifths: int | None,
) -> None:
    noteEl = ET.SubElement(measureEl, "note")
    if isChord:
        ET.SubElement(noteEl, "chord")
    refFifths = scoreKeyFifths if scoreKeyFifths is not None else keyFifths
    pitchInfo = _appendPitchOrRest(noteEl, int(note.midiPitch), False, reconcileSpellingFifths(keyFifths, refFifths), keyMode, 0)
    ET.SubElement(noteEl, "duration").text = str(int(dur))
    ET.SubElement(noteEl, "voice").text = str(voice)
    typeEl = ET.SubElement(noteEl, "type", size="cue")
    typeEl.text = "16th"
    accText = _resolveAccidentalText(measureEl, pitchInfo, refFifths, False, staffNum)
    if accText:
        ET.SubElement(noteEl, "accidental").text = accText
    tm = ET.SubElement(noteEl, "time-modification")
    ET.SubElement(tm, "actual-notes").text = str(nGroups)
    ET.SubElement(tm, "normal-notes").text = str(normalSixteenths)
    ET.SubElement(tm, "normal-type").text = "16th"
    if staffNum is not None:
        ET.SubElement(noteEl, "staff").text = str(staffNum)
    if not isChord and nGroups >= 2:
        bState = "begin" if grpIdx == 0 else ("end" if grpIdx == nGroups - 1 else "continue")
        ET.SubElement(noteEl, "beam", number="1").text = bState
        ET.SubElement(noteEl, "beam", number="2").text = bState
    if not isChord and grpIdx in (0, nGroups - 1) and nGroups >= 2:
        notations = ET.SubElement(noteEl, "notations")
        if grpIdx == 0:
            ET.SubElement(notations, "tuplet", type="start", bracket="no", **{"show-number": "none"})
        else:
            ET.SubElement(notations, "tuplet", type="stop")


def emitCadenzaMeasureVoice(
    measureEl: ET.Element,
    orn: OrnamentEvent,
    graph: CandidateNoteGraph,
    measureDivs: int,
    voice: int,
    staffNum: int | None,
    keyFifths: int,
    keyMode: str,
    scoreKeyFifths: int | None = None,
    dynState: list[str | None] | None = None,
    emitDynamics: bool = True,
    tempoChangeEvent: TempoChangeEvent | None = None,
    hiddenBeatTempos: dict[int, float] | None = None,
    lastSoundTempo: list[float | None] | None = None,
    pedalEvents: dict[int, list[str]] | None = None,
    unaCordaEvents: dict[int, list[str]] | None = None,
    divScale: int = CADENZA_DIV_SCALE,
    startClef: tuple[str, str] | None = None,
) -> tuple[str, str] | None:
    """Emit a `cadenza_fioritura` staff with LCM-scaled divisions, proportional pedals, and mid-bar clef carry-over."""
    effScale = max(1, int(divScale))
    totalDivs = int(measureDivs) * effScale
    groups = _groupCadenzaStrikes(_resolveCadenzaNotes(orn, graph))
    usedPed: set[int] = set()
    usedUna: set[int] = set()
    if not groups:
        _emitCadenzaPedalAndUna(measureEl, staffNum, pedalEvents, unaCordaEvents, usedPed, usedUna, 0, effScale)
        noteEl = ET.SubElement(measureEl, "note")
        ET.SubElement(noteEl, "rest", measure="yes")
        ET.SubElement(noteEl, "duration").text = str(totalDivs)
        ET.SubElement(noteEl, "voice").text = str(voice)
        if staffNum is not None:
            ET.SubElement(noteEl, "staff").text = str(staffNum)
        _emitCadenzaPedalAndUna(measureEl, staffNum, pedalEvents, unaCordaEvents, usedPed, usedUna, totalDivs, effScale, flushAll=True)
        return startClef

    beatsPerMeasure = float(graph.timeSigNum) * (4.0 / float(max(1, graph.timeSigDen)))
    normalSixteenths = max(1, int(round(beatsPerMeasure * 4.0)))
    _emitCadenzaHeaderDirections(
        measureEl, staffNum, graph.timeSigNum, graph.timeSigDen, float(graph.tempoBpm),
        tempoChangeEvent, hiddenBeatTempos, lastSoundTempo, dynState, emitDynamics, groups[0][0].dynamic,
    )
    nGroups = len(groups)
    prevEdge = 0
    curClef = startClef
    usedTempos: set[int] = {0}
    for grpIdx, grp in enumerate(groups):
        _emitCadenzaMidTemposUpTo(measureEl, hiddenBeatTempos, usedTempos, prevEdge, effScale, lastSoundTempo)
        _emitCadenzaPedalAndUna(measureEl, staffNum, pedalEvents, unaCordaEvents, usedPed, usedUna, prevEdge, effScale)
        nxtClef = _resolveCadenzaMidClef(curClef, groups, grpIdx)
        if nxtClef is not None and nxtClef != curClef:
            _appendCadenzaClefChange(measureEl, staffNum, nxtClef)
            curClef = nxtClef
        nxtEdge = int(round((grpIdx + 1) * totalDivs / float(nGroups)))
        dur = (totalDivs - prevEdge) if grpIdx == nGroups - 1 else max(1, nxtEdge - prevEdge)
        prevEdge += dur
        for nIdx, note in enumerate(grp):
            if nGroups == 1:
                _appendFullBarCompanionNoteXml(
                    measureEl, note, dur, voice, staffNum, isChord=(nIdx > 0),
                    beatsPerMeasure=beatsPerMeasure, keyFifths=keyFifths,
                    keyMode=keyMode, scoreKeyFifths=scoreKeyFifths,
                )
            else:
                _appendCadenzaNoteXml(
                    measureEl, note, dur, voice, staffNum, isChord=(nIdx > 0),
                    nGroups=nGroups, normalSixteenths=normalSixteenths, grpIdx=grpIdx,
                    keyFifths=keyFifths, keyMode=keyMode, scoreKeyFifths=scoreKeyFifths,
                )
    _emitCadenzaPedalAndUna(measureEl, staffNum, pedalEvents, unaCordaEvents, usedPed, usedUna, totalDivs, effScale, flushAll=True)
    return curClef
