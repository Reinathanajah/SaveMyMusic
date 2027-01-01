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
    _resolveAccidentalText,
)
from engine.Schema import CandidateNoteGraph, GraceNoteSpec, NoteEvent, OrnamentEvent, TempoChangeEvent
from engine.structure.BarGridSSOT import MeasureDivGrid, divToMeasureAndRel

CADENZA_DIV_SCALE: int = 20
_MAX_CADENZA_DIV_SCALE: int = 4096
_CADENZA_CHORD_GAP_SEC: float = 0.022
_NOTE_ORNAMENT_XML_TAGS: dict[str, str] = {
    "trill": "trill-mark",
    "mordent": "mordent",
    "inverted_mordent": "inverted-mordent",
    "turn": "turn",
    "inverted_turn": "inverted-turn",
}


def buildNoteOrnamentMaps(
    graph: CandidateNoteGraph,
    measureDivs: int,
    totalMeasures: int,
    divGrid: MeasureDivGrid | None = None,
) -> dict[tuple[str, int, int], dict[tuple[int, int], str]]:
    """Build per-`(instId, voice, mIdx)` map of `(relStart, midiPitch) -> noteOrnament`."""
    out: dict[tuple[str, int, int], dict[tuple[int, int], str]] = {}
    for sl in graph.quantizedSlots:
        if sl.noteOrnament == "none":
            continue
        if divGrid is not None:
            if sl.startDiv < 0 or sl.startDiv >= divGrid.totalDivs:
                continue
            mIdx, relStart = divToMeasureAndRel(sl.startDiv, divGrid)
        else:
            mIdx = sl.startDiv // measureDivs
            relStart = sl.startDiv % measureDivs
        if 0 <= mIdx < totalMeasures:
            key = (sl.instrumentId, max(1, min(4, int(sl.voice))), mIdx)
            out.setdefault(key, {})[(relStart, int(sl.midiPitch))] = sl.noteOrnament
    return out


def attachNoteOrnamentToLastNote(measureEl: ET.Element, ornType: str) -> None:
    """Attach MusicXML 4.0 `<ornaments>` (`trill-mark`, `mordent`, `inverted-mordent`, `turn`, `tremolo`) to last note."""
    if ornType == "none" or len(measureEl) == 0:
        return
    noteEl = measureEl[-1]
    if noteEl.tag != "note" or noteEl.find("pitch") is None:
        return
    notations = noteEl.find("notations")
    if notations is None:
        notations = ET.SubElement(noteEl, "notations")
    ornEl = notations.find("ornaments")
    if ornEl is None:
        ornEl = ET.SubElement(notations, "ornaments")
    if ornType in _NOTE_ORNAMENT_XML_TAGS:
        ET.SubElement(ornEl, _NOTE_ORNAMENT_XML_TAGS[ornType])
    elif ornType == "tremolo_single":
        ET.SubElement(ornEl, "tremolo", type="single").text = "3"


def buildOrnamentEmitMaps(
    graph: CandidateNoteGraph,
    measureDivs: int,
    totalMeasures: int,
    divGrid: MeasureDivGrid | None = None,
) -> tuple[
    dict[tuple[str, int, int], dict[tuple[int, int], tuple[str, int]]],
    dict[tuple[str, int, int], dict[int, list[GraceNoteSpec]]],
    dict[tuple[str, int], OrnamentEvent],
]:
    arpMaps: dict[tuple[str, int, int], dict[tuple[int, int], tuple[str, int]]] = {}
    graceMaps: dict[tuple[str, int, int], dict[int, list[GraceNoteSpec]]] = {}
    for sl in graph.quantizedSlots:
        if divGrid is not None:
            if sl.startDiv < 0 or sl.startDiv >= divGrid.totalDivs:
                continue
            mIdx, relStart = divToMeasureAndRel(sl.startDiv, divGrid)
        else:
            mIdx = sl.startDiv // measureDivs
            relStart = sl.startDiv % measureDivs
        if not (0 <= mIdx < totalMeasures):
            continue
        key = (sl.instrumentId, max(1, min(4, int(sl.voice))), mIdx)
        if sl.arpeggiateDirection in ("up", "down"):
            arpMaps.setdefault(key, {})[(relStart, int(sl.midiPitch))] = (sl.arpeggiateDirection, int(sl.arpeggiateNumber or 1))
        if sl.leadingGraces:
            bucket = graceMaps.setdefault(key, {}).setdefault(relStart, [])
            seen = {(g.midiPitch, g.onsetSec) for g in bucket}
            for g in sl.leadingGraces:
                if (g.midiPitch, g.onsetSec) not in seen:
                    bucket.append(g)
                    seen.add((g.midiPitch, g.onsetSec))
    cadenzaMap = {
        (orn.instrumentId, int(orn.barNumber) - 1): orn
        for orn in graph.ornaments
        if orn.ornamentType == "cadenza_fioritura" and 0 <= (int(orn.barNumber) - 1) < totalMeasures
    }
    return arpMaps, graceMaps, cadenzaMap


def appendLeadingGraces(
    measureEl: ET.Element, graces: list[GraceNoteSpec], voice: int, staffNum: int | None,
    keyFifths: int, keyMode: str, scoreKeyFifths: int | None = None,
) -> None:
    refFifths = scoreKeyFifths if scoreKeyFifths is not None else keyFifths
    spellFifths = reconcileSpellingFifths(keyFifths, refFifths)
    for idx, g in enumerate(graces):
        noteEl = ET.SubElement(measureEl, "note")
        ET.SubElement(noteEl, "grace", slash="yes" if g.slash else "no")
        pitchInfo = _appendPitchOrRest(noteEl, int(g.midiPitch), False, spellFifths, keyMode)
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


def attachArpeggiateToLastNote(measureEl: ET.Element, direction: str, number: int = 1) -> None:
    if direction not in ("up", "down"):
        raise ValueError(f"Invalid arpeggiate direction: {direction!r}")
    if len(measureEl) == 0:
        raise ValueError("Cannot attach arpeggiate to empty measure")
    noteEl = measureEl[-1]
    if noteEl.tag != "note" or noteEl.find("pitch") is None:
        raise ValueError("Cannot attach arpeggiate: last element is not a pitched <note>")
    notations = noteEl.find("notations")
    if notations is None:
        notations = ET.SubElement(noteEl, "notations")
    ET.SubElement(notations, "arpeggiate", direction=direction, number=str(max(1, int(number))))


def appendDivisionsChange(measureEl: ET.Element, divisions: int) -> None:
    ET.SubElement(ET.SubElement(measureEl, "attributes"), "divisions").text = str(int(divisions))


def _groupCadenzaStrikes(orn: OrnamentEvent, graph: CandidateNoteGraph) -> list[list[NoteEvent]]:
    if orn.ornamentId:
        notes = [n for n in graph.notes if n.ornamentId == orn.ornamentId]
    else:
        notes = [graph.notes[i] for i in orn.memberNoteIndices if 0 <= i < len(graph.notes)]
    rawGroups = clusterNotesByOnset(
        sorted(notes, key=lambda n: (n.onsetSec, n.midiPitch)),
        _CADENZA_CHORD_GAP_SEC,
        onsetKey=lambda n: float(n.onsetSec),
    )
    return [list({n.midiPitch: n for n in grp}.values()) for grp in rawGroups]


def computeCadenzaMeasureDivScale(
    rhCad: OrnamentEvent | None, lhCad: OrnamentEvent | None, graph: CandidateNoteGraph, measureDivs: int,
) -> int:
    """Compute minimal exact LCM division scale so all cadenza voices have uniform integer durations."""
    scale = 1
    for orn in (rhCad, lhCad):
        if orn is None:
            continue
        nGroups = len(_groupCadenzaStrikes(orn, graph))
        if nGroups > 0:
            req = nGroups // math.gcd(measureDivs, nGroups)
            cand = math.lcm(scale, req)
            if cand <= _MAX_CADENZA_DIV_SCALE:
                scale = cand
            elif scale < CADENZA_DIV_SCALE:
                fb = math.lcm(scale, CADENZA_DIV_SCALE)
                scale = fb if fb <= _MAX_CADENZA_DIV_SCALE else CADENZA_DIV_SCALE
    return max(1, scale)


def _planCadenzaClefSwitch(
    groups: list[list[NoteEvent]],
    curClef: tuple[str, str] | None,
) -> tuple[int | None, tuple[str, str] | None]:
    if curClef is None or len(groups) < 4:
        return None, curClef
    allPitches = [int(n.midiPitch) for grp in groups for n in grp]
    if curClef == ("F", "4") and max(allPitches) >= 72:
        for gi, grp in enumerate(groups):
            if min(int(n.midiPitch) for n in grp) >= 60 and all(
                min(int(n.midiPitch) for n in g) >= 57 for g in groups[gi:]
            ):
                return gi, ("G", "2")
    elif curClef == ("G", "2") and min(allPitches) <= 50:
        for gi, grp in enumerate(groups):
            if max(int(n.midiPitch) for n in grp) <= 57 and all(
                max(int(n.midiPitch) for n in g) <= 64 for g in groups[gi:]
            ):
                return gi, ("F", "4")
    return None, curClef


def _cadenzaBeamState(grpIdx: int, segStart: int, segEnd: int) -> str | None:
    if (segEnd - segStart) < 2:
        return None
    if grpIdx == segStart:
        return "begin"
    if grpIdx == segEnd - 1:
        return "end"
    return "continue"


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
    lastSoundTempo: list[float | None] | None = None,
    pedalEvents: dict[int, list[str]] | None = None,
    divScale: int = 1,
    timeSigNum: int | None = None,
    timeSigDen: int | None = None,
    curClef: tuple[str, str] | None = None,
) -> tuple[str, str] | None:
    effMeasureDivs = int(measureDivs) * max(1, int(divScale))
    effTsNum = graph.timeSigNum if timeSigNum is None else int(timeSigNum)
    effTsDen = graph.timeSigDen if timeSigDen is None else int(timeSigDen)
    groups = _groupCadenzaStrikes(orn, graph)
    if tempoChangeEvent is not None:
        _appendTempoChangeDirection(measureEl, float(tempoChangeEvent.tempoBpm), label=tempoChangeEvent.label, staffNum=staffNum, timeSigNum=effTsNum, timeSigDen=effTsDen)
        if lastSoundTempo is not None:
            lastSoundTempo[0] = float(tempoChangeEvent.tempoBpm)
    if not groups:
        noteEl = ET.SubElement(measureEl, "note")
        ET.SubElement(noteEl, "rest", measure="yes")
        ET.SubElement(noteEl, "duration").text = str(effMeasureDivs)
        ET.SubElement(noteEl, "voice").text = str(voice)
        if staffNum is not None:
            ET.SubElement(noteEl, "staff").text = str(staffNum)
        return curClef
    if emitDynamics and groups[0][0].dynamic and (dynState is None or dynState[0] != groups[0][0].dynamic):
        _appendDynamicDirection(measureEl, groups[0][0].dynamic, staffNum=staffNum)
        if dynState is not None:
            dynState[0] = groups[0][0].dynamic
    if pedalEvents:
        for d in sorted(pedalEvents):
            for act in reducePedalActionsAtDiv(pedalEvents[d]):
                _appendPedalDirection(measureEl, act, staffNum=staffNum)
    refFifths = scoreKeyFifths if scoreKeyFifths is not None else keyFifths
    spellFifths = reconcileSpellingFifths(keyFifths, refFifths)
    nGroups = len(groups)
    clefSwitchIdx, nextClef = _planCadenzaClefSwitch(groups, curClef)
    normalSixteenths = max(1, int(round(effTsNum * (4.0 / max(1, effTsDen)) * 4.0)))
    prevEdge = 0
    for grpIdx, grp in enumerate(groups):
        if clefSwitchIdx is not None and grpIdx == clefSwitchIdx and nextClef is not None:
            attrEl = ET.SubElement(measureEl, "attributes")
            clefEl = ET.SubElement(attrEl, "clef", number=str(staffNum)) if staffNum is not None else ET.SubElement(attrEl, "clef")
            ET.SubElement(clefEl, "sign").text = nextClef[0]
            ET.SubElement(clefEl, "line").text = nextClef[1]
        nxtEdge = int(round((grpIdx + 1) * effMeasureDivs / float(nGroups)))
        dur = (effMeasureDivs - prevEdge) if grpIdx == nGroups - 1 else max(1, nxtEdge - prevEdge)
        prevEdge += dur
        if clefSwitchIdx is not None and 0 < clefSwitchIdx < nGroups:
            segStart, segEnd = (0, clefSwitchIdx) if grpIdx < clefSwitchIdx else (clefSwitchIdx, nGroups)
        else:
            segStart, segEnd = 0, nGroups
        bState = _cadenzaBeamState(grpIdx, segStart, segEnd) if nGroups > 1 else None
        for nIdx, note in enumerate(grp):
            noteEl = ET.SubElement(measureEl, "note")
            if nIdx > 0:
                ET.SubElement(noteEl, "chord")
            pitchInfo = _appendPitchOrRest(noteEl, int(note.midiPitch), False, spellFifths, keyMode)
            ET.SubElement(noteEl, "duration").text = str(dur)
            ET.SubElement(noteEl, "voice").text = str(voice)
            ET.SubElement(noteEl, "type", size="cue").text = "16th" if nGroups > 1 else "whole"
            accText = _resolveAccidentalText(measureEl, pitchInfo, refFifths, False, staffNum)
            if accText:
                ET.SubElement(noteEl, "accidental").text = accText
            if nGroups > 1:
                tm = ET.SubElement(noteEl, "time-modification")
                ET.SubElement(tm, "actual-notes").text = str(nGroups)
                ET.SubElement(tm, "normal-notes").text = str(normalSixteenths)
                ET.SubElement(tm, "normal-type").text = "16th"
            if staffNum is not None:
                ET.SubElement(noteEl, "staff").text = str(staffNum)
            if nIdx == 0 and bState is not None:
                ET.SubElement(noteEl, "beam", number="1").text = bState
                ET.SubElement(noteEl, "beam", number="2").text = bState
    return nextClef
