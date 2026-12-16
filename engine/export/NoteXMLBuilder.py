from __future__ import annotations

import xml.etree.ElementTree as ET

from engine.calibration.MuseScoreOracle import midiToStepAlterOctave
from engine.export.DurationDecomposer import _VALID_DYNAMICS
from engine.Schema import FormMarkerEvent

_BARLINE_TYPES = {"double_barline", "final_barline", "repeat_start", "repeat_end", "ending_1", "ending_2"}
ADVISORY_RED_HEX = "#CC0000"
_BAR_STYLE_PRIORITY: tuple[tuple[str, str], ...] = (
    ("final_barline", "light-heavy"),
    ("repeat_start", "heavy-light"),
    ("repeat_end", "light-heavy"),
    ("double_barline", "light-light"),
)


def _appendDynamicDirection(
    measureEl: ET.Element,
    dynamic: str,
    staffNum: int | None = None,
    hidden: bool = False,
) -> None:
    dyn = dynamic if dynamic in _VALID_DYNAMICS else "mf"
    direction = ET.SubElement(measureEl, "direction", placement="below")
    dt = ET.SubElement(direction, "direction-type")
    dynEl = ET.SubElement(dt, "dynamics")
    if hidden:
        dynEl.set("print-object", "no")
    ET.SubElement(dynEl, dyn)
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendWedgeDirection(
    measureEl: ET.Element,
    wedgeType: str,
    staffNum: int | None = None,
    hidden: bool = False,
) -> None:
    direction = ET.SubElement(measureEl, "direction", placement="below")
    dt = ET.SubElement(direction, "direction-type")
    wEl = ET.SubElement(dt, "wedge", type=wedgeType)
    if hidden:
        wEl.set("print-object", "no")
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendTempoWordDirection(
    measureEl: ET.Element,
    word: str,
    staffNum: int | None = None,
    placement: str = "above",
) -> None:
    direction = ET.SubElement(measureEl, "direction", placement=placement)
    dt = ET.SubElement(direction, "direction-type")
    wEl = ET.SubElement(dt, "words")
    wEl.set("font-style", "italic")
    wEl.text = word
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendPedalDirection(
    measureEl: ET.Element,
    pedalType: str,
    staffNum: int | None = None,
) -> None:
    direction = ET.SubElement(measureEl, "direction", placement="below")
    dt = ET.SubElement(direction, "direction-type")
    attrs: dict[str, str] = {"type": pedalType, "line": "yes"}
    if pedalType == "start":
        attrs["sign"] = "yes"
    ET.SubElement(dt, "pedal", **attrs)
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendOctaveShiftDirection(
    measureEl: ET.Element,
    shiftAction: str,
    staffNum: int | None = None,
    number: int = 1,
) -> None:
    placement = "above" if shiftAction in ("down", "stop") else "below"
    direction = ET.SubElement(measureEl, "direction", placement=placement)
    dt = ET.SubElement(direction, "direction-type")
    ET.SubElement(dt, "octave-shift", type=shiftAction, size="8", number=str(number))
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendFormDirection(
    measureEl: ET.Element,
    marker: FormMarkerEvent,
    staffNum: int | None = None,
) -> None:
    direction = ET.SubElement(measureEl, "direction", placement="above")
    dt = ET.SubElement(direction, "direction-type")
    if marker.markerType == "segno":
        ET.SubElement(dt, "segno")
    elif marker.markerType == "coda":
        ET.SubElement(dt, "coda")
    elif marker.markerType == "rehearsal":
        reh = ET.SubElement(dt, "rehearsal", enclosure="square")
        reh.text = marker.label or "A"
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendBarlineElements(
    measureEl: ET.Element,
    markers: list[FormMarkerEvent],
    location: str,
) -> None:
    barlineTypes = {m.markerType for m in markers if m.placement == location} & _BARLINE_TYPES
    if not barlineTypes:
        return
    bl = ET.SubElement(measureEl, "barline", location=location)
    for key, style in _BAR_STYLE_PRIORITY:
        if key in barlineTypes:
            ET.SubElement(bl, "bar-style").text = style
            break
    if "ending_1" in barlineTypes:
        ET.SubElement(bl, "ending", number="1", type="start" if location == "left" else "stop")
    if "ending_2" in barlineTypes:
        ET.SubElement(bl, "ending", number="2", type="start" if location == "left" else "discontinue")
    if "repeat_start" in barlineTypes:
        ET.SubElement(bl, "repeat", direction="forward")
    if "repeat_end" in barlineTypes:
        ET.SubElement(bl, "repeat", direction="backward")


def _appendTempoChangeDirection(
    measureEl: ET.Element,
    tempoBpm: float,
    label: str = "",
    staffNum: int | None = None,
    playbackTempoBpm: float | None = None,
) -> None:
    direction = ET.SubElement(measureEl, "direction", placement="above")
    if label:
        dtW = ET.SubElement(direction, "direction-type")
        wEl = ET.SubElement(dtW, "words")
        wEl.set("font-weight", "bold")
        wEl.text = f"{label}  "
    dt = ET.SubElement(direction, "direction-type")
    met = ET.SubElement(dt, "metronome")
    ET.SubElement(met, "beat-unit").text = "quarter"
    ET.SubElement(met, "per-minute").text = str(int(round(tempoBpm)))
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)
    sndBpm = float(playbackTempoBpm) if playbackTempoBpm is not None else float(tempoBpm)
    ET.SubElement(direction, "sound", tempo=f"{sndBpm:.2f}")


def _appendPitchOrRest(
    noteEl: ET.Element,
    midiPitch: int | None,
    measureRest: bool,
    keyFifths: int,
    keyMode: str,
    melodicDir: int,
) -> None:
    if midiPitch is None:
        ET.SubElement(noteEl, "rest", measure="yes") if measureRest else ET.SubElement(noteEl, "rest")
        return
    step, alter, octave = midiToStepAlterOctave(
        midiPitch, keyFifths=keyFifths, keyMode=keyMode, melodicDir=melodicDir
    )
    pitchEl = ET.SubElement(noteEl, "pitch")
    ET.SubElement(pitchEl, "step").text = step
    if alter != 0:
        ET.SubElement(pitchEl, "alter").text = str(alter)
    ET.SubElement(pitchEl, "octave").text = str(octave)


def _appendPitchedNotations(
    notations: ET.Element,
    tieStart: bool,
    tieStop: bool,
    articulation: str,
    slurStart: bool,
    slurStop: bool,
    slurNumber: int,
    hasArt: bool,
    hasOrn: bool,
    hasFermata: bool,
    isAdvisoryRedNote: bool = False,
) -> None:
    tieColor = {"color": ADVISORY_RED_HEX} if isAdvisoryRedNote else {}
    if tieStop:
        ET.SubElement(notations, "tied", type="stop", **tieColor)
    if tieStart:
        ET.SubElement(notations, "tied", type="start", **tieColor)
    if slurStop:
        ET.SubElement(notations, "slur", type="stop", number=str(slurNumber))
    if slurStart:
        ET.SubElement(notations, "slur", type="start", number=str(slurNumber))
    if hasArt:
        ET.SubElement(ET.SubElement(notations, "articulations"), articulation)
    if hasOrn:
        ET.SubElement(ET.SubElement(notations, "ornaments"), "inverted-mordent")
    if hasFermata:
        ET.SubElement(notations, "fermata", type="upright")


def _resolveNotationFlags(
    isPitched: bool,
    chord: bool,
    tieStop: bool,
    articulation: str,
    slurStart: bool,
    slurStop: bool,
    tupletMark: str | None,
    fermata: bool,
    measureRest: bool,
) -> tuple[bool, bool, bool, bool, bool]:
    leadPitched = isPitched and not chord
    untiedLead = leadPitched and not tieStop
    hasArt = untiedLead and articulation in {"staccato", "accent", "tenuto"}
    hasOrn = untiedLead and articulation == "appoggiatura"
    hasSlur = leadPitched and (slurStart or slurStop)
    hasTuplet = (not chord) and (not measureRest) and (tupletMark in {"start", "stop"})
    return hasArt, hasOrn, hasSlur, hasTuplet, (leadPitched and fermata)


def _appendNoteNotations(
    noteEl: ET.Element,
    isPitched: bool,
    chord: bool,
    tieStart: bool,
    tieStop: bool,
    articulation: str,
    slurStart: bool,
    slurStop: bool,
    slurNumber: int,
    tupletMark: str | None,
    fermata: bool,
    measureRest: bool,
    isAdvisoryRedNote: bool = False,
) -> None:
    hasArt, hasOrn, hasSlur, hasTuplet, hasFermata = _resolveNotationFlags(
        isPitched, chord, tieStop, articulation, slurStart, slurStop, tupletMark, fermata, measureRest
    )
    if not any((tieStart, tieStop, hasArt, hasOrn, hasSlur, hasTuplet, hasFermata)):
        return
    notations = ET.SubElement(noteEl, "notations")
    if isPitched:
        _appendPitchedNotations(
            notations, tieStart, tieStop, articulation,
            hasSlur and slurStart, hasSlur and slurStop,
            slurNumber, hasArt, hasOrn, hasFermata,
            isAdvisoryRedNote=isAdvisoryRedNote,
        )
    if hasTuplet and tupletMark is not None:
        ET.SubElement(notations, "tuplet", type=tupletMark, bracket="no")


def _appendNoteTimingAndBeams(
    noteEl: ET.Element,
    isPitched: bool,
    chord: bool,
    nType: str,
    dots: int,
    isTriplet: bool,
    tripletNormalType: str | None,
    tupletActual: int,
    tupletNormal: int,
    staffNum: int | None,
    beams: list[tuple[int, str]] | None,
    measureRest: bool,
) -> None:
    if not measureRest:
        ET.SubElement(noteEl, "type").text = nType
        for _ in range(dots):
            ET.SubElement(noteEl, "dot")
    if isTriplet and not measureRest:
        tm = ET.SubElement(noteEl, "time-modification")
        ET.SubElement(tm, "actual-notes").text = str(tupletActual)
        ET.SubElement(tm, "normal-notes").text = str(tupletNormal)
        if tripletNormalType is not None:
            ET.SubElement(tm, "normal-type").text = tripletNormalType
    if staffNum is not None:
        ET.SubElement(noteEl, "staff").text = str(staffNum)
    if isPitched and not chord and beams:
        for bNum, bVal in beams:
            ET.SubElement(noteEl, "beam", number=str(bNum)).text = bVal


def _appendNoteElement(
    measureEl: ET.Element,
    midiPitch: int | None,
    divs: int,
    nType: str,
    dots: int,
    voice: int,
    tieStart: bool = False,
    tieStop: bool = False,
    chord: bool = False,
    articulation: str = "none",
    slurStart: bool = False,
    slurStop: bool = False,
    slurNumber: int = 1,
    isTriplet: bool = False,
    tripletNormalType: str | None = None,
    tupletMark: str | None = None,
    tupletActual: int = 3,
    tupletNormal: int = 2,
    fermata: bool = False,
    beams: list[tuple[int, str]] | None = None,
    staffNum: int | None = None,
    measureRest: bool = False,
    keyFifths: int = 0,
    keyMode: str = "major",
    playbackDynamicsPct: float | None = None,
    melodicDir: int = 0,
    isAdvisoryRedNote: bool = False,
) -> None:
    noteAttrs: dict[str, str] = {}
    if midiPitch is not None and isAdvisoryRedNote:
        noteAttrs["color"] = ADVISORY_RED_HEX
    elif midiPitch is not None and not tieStop and playbackDynamicsPct is not None:
        noteAttrs["dynamics"] = f"{playbackDynamicsPct:.1f}"
    noteEl = ET.SubElement(measureEl, "note", **noteAttrs)
    if chord:
        ET.SubElement(noteEl, "chord")
    _appendPitchOrRest(noteEl, midiPitch, measureRest, keyFifths, keyMode, melodicDir)

    ET.SubElement(noteEl, "duration").text = str(divs)
    if midiPitch is not None:
        if tieStop:
            ET.SubElement(noteEl, "tie", type="stop")
        if tieStart:
            ET.SubElement(noteEl, "tie", type="start")
    ET.SubElement(noteEl, "voice").text = str(voice)
    _appendNoteTimingAndBeams(
        noteEl, midiPitch is not None, chord, nType, dots, isTriplet,
        tripletNormalType, tupletActual, tupletNormal, staffNum, beams, measureRest,
    )
    _appendNoteNotations(
        noteEl, midiPitch is not None, chord, tieStart, tieStop, articulation,
        slurStart, slurStop, slurNumber, tupletMark, fermata, measureRest,
        isAdvisoryRedNote=isAdvisoryRedNote,
    )
