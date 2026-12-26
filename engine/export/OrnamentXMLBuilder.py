from __future__ import annotations

import xml.etree.ElementTree as ET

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
    for idx, g in enumerate(graces):
        noteEl = ET.SubElement(measureEl, "note")
        ET.SubElement(noteEl, "grace", slash="yes" if g.slash else "no")
        pitchInfo = _appendPitchOrRest(noteEl, int(g.midiPitch), False, keyFifths, keyMode, 0)
        ET.SubElement(noteEl, "voice").text = str(voice)
        ET.SubElement(noteEl, "type").text = "16th" if g.slash else "eighth"
        accText = _resolveAccidentalText(measureEl, pitchInfo, refFifths, False, staffNum)
        if accText:
            ET.SubElement(noteEl, "accidental").text = accText
        if staffNum is not None:
            ET.SubElement(noteEl, "staff").text = str(staffNum)
        if len(graces) >= 2:
            bState = "begin" if idx == 0 else ("end" if idx == len(graces) - 1 else "continue")
            ET.SubElement(noteEl, "beam", number="1").text = bState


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
    if not ordered:
        return []
    groups: list[list[NoteEvent]] = [[ordered[0]]]
    for n in ordered[1:]:
        if float(n.onsetSec) - float(groups[-1][0].onsetSec) <= _CADENZA_CHORD_GAP_SEC:
            if all(existing.midiPitch != n.midiPitch for existing in groups[-1]):
                groups[-1].append(n)
        else:
            groups.append([n])
    return groups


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
    pedalEvents: dict[int, list[str]] | None,
    unaCordaEvents: dict[int, list[str]] | None,
) -> None:
    _emitCadenzaTempoDir(
        measureEl, staffNum, timeSigNum, timeSigDen, fallbackBpm,
        tempoChangeEvent, hiddenBeatTempos, lastSoundTempo,
    )
    if emitDynamics and firstDyn and (dynState is None or dynState[0] != firstDyn):
        _appendDynamicDirection(measureEl, firstDyn, staffNum=staffNum)
        if dynState is not None:
            dynState[0] = firstDyn
    for act in (pedalEvents or {}).get(0, ()):
        _appendPedalDirection(measureEl, act, staffNum=staffNum)
    for txt in (unaCordaEvents or {}).get(0, ()):
        _appendTempoWordDirection(measureEl, txt, staffNum=staffNum, placement="below")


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
    pitchInfo = _appendPitchOrRest(noteEl, int(note.midiPitch), False, keyFifths, keyMode, 0)
    ET.SubElement(noteEl, "duration").text = str(int(dur))
    ET.SubElement(noteEl, "voice").text = str(voice)
    typeEl = ET.SubElement(noteEl, "type", size="cue")
    typeEl.text = "16th"
    refFifths = scoreKeyFifths if scoreKeyFifths is not None else keyFifths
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
) -> None:
    """Emit a `cadenza_fioritura` staff at `divisions=480` using sounding `<type size='cue'>16th</type>`."""
    totalDivs = int(measureDivs) * CADENZA_DIV_SCALE
    memNotes = [graph.notes[i] for i in orn.memberNoteIndices if 0 <= i < len(graph.notes)]
    groups = _groupCadenzaStrikes(memNotes)
    if not groups:
        noteEl = ET.SubElement(measureEl, "note")
        ET.SubElement(noteEl, "rest", measure="yes")
        ET.SubElement(noteEl, "duration").text = str(totalDivs)
        ET.SubElement(noteEl, "voice").text = str(voice)
        if staffNum is not None:
            ET.SubElement(noteEl, "staff").text = str(staffNum)
        return

    beatsPerMeasure = float(graph.timeSigNum) * (4.0 / float(max(1, graph.timeSigDen)))
    normalSixteenths = max(1, int(round(beatsPerMeasure * 4.0)))
    _emitCadenzaHeaderDirections(
        measureEl, staffNum, graph.timeSigNum, graph.timeSigDen, float(graph.tempoBpm),
        tempoChangeEvent, hiddenBeatTempos, lastSoundTempo, dynState, emitDynamics,
        groups[0][0].dynamic, pedalEvents, unaCordaEvents,
    )
    nGroups = len(groups)
    prevEdge = 0
    for grpIdx, grp in enumerate(groups):
        nxtEdge = int(round((grpIdx + 1) * totalDivs / float(nGroups)))
        dur = max(1, nxtEdge - prevEdge)
        if grpIdx == nGroups - 1:
            dur = totalDivs - prevEdge
        prevEdge += dur
        for nIdx, note in enumerate(grp):
            _appendCadenzaNoteXml(
                measureEl, note, dur, voice, staffNum, isChord=(nIdx > 0),
                nGroups=nGroups, normalSixteenths=normalSixteenths, grpIdx=grpIdx,
                keyFifths=keyFifths, keyMode=keyMode, scoreKeyFifths=scoreKeyFifths,
            )
