"""MusicXML note, direction, barline, and slur XML element builders."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

from engine.export.DurationDecomposer import _VALID_DYNAMICS
from engine.export.HarmonicPitchSpeller import midiToStepAlterOctave
from engine.Schema import FormMarkerEvent

_NON_BEAMABLE_TYPES = frozenset({"whole", "half", "quarter", "breve", "long"})
_SHARP_ORDER: tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER: tuple[str, ...] = ("B", "E", "A", "D", "G", "C", "F")
_ALTER_TO_ACCIDENTAL: dict[float, str] = {
    -2.0: "flat-flat",
    -1.5: "three-quarters-flat",
    -1.0: "flat",
    -0.5: "quarter-flat",
    0.0: "natural",
    0.5: "quarter-sharp",
    1.0: "sharp",
    1.5: "three-quarters-sharp",
    2.0: "double-sharp",
}
_GM_DRUM_DISPLAY_MAP: dict[int, tuple[str, int, str | None]] = {
    35: ("F", 4, None),
    36: ("F", 4, None),
    37: ("C", 5, "x"),
    38: ("C", 5, None),
    39: ("C", 5, "x"),
    40: ("C", 5, None),
    41: ("A", 4, None),
    42: ("G", 5, "x"),
    43: ("A", 4, None),
    44: ("D", 4, "x"),
    45: ("D", 5, None),
    46: ("G", 5, "x"),
    47: ("D", 5, None),
    48: ("E", 5, None),
    49: ("A", 5, "x"),
    50: ("E", 5, None),
    51: ("F", 5, "x"),
    52: ("A", 5, "x"),
    53: ("F", 5, "x"),
    54: ("G", 5, "x"),
    55: ("A", 5, "x"),
    56: ("G", 5, "x"),
    57: ("A", 5, "x"),
    59: ("F", 5, "x"),
    80: ("G", 5, "x"),
    81: ("G", 5, "x"),
}

_BARLINE_TYPES = {"double_barline", "final_barline", "repeat_start", "repeat_end", "ending_1", "ending_2"}
_BAR_STYLE_PRIORITY: tuple[tuple[str, str], ...] = (
    ("final_barline", "light-heavy"),
    ("repeat_start", "heavy-light"),
    ("repeat_end", "light-heavy"),
    ("double_barline", "light-light"),
)
_VALID_WEDGE_TYPES = frozenset({"crescendo", "diminuendo", "stop", "continue"})
_VALID_TRANSIENT_DYNAMICS = frozenset({"sf", "sfz", "sffz", "fz", "fp", "sfp", "rfz"})
_ARTICULATION_XML_TAGS: dict[str, str] = {
    "staccato": "staccato",
    "staccatissimo": "staccatissimo",
    "accent": "accent",
    "strong_accent": "strong-accent",
    "tenuto": "tenuto",
}
_VALID_PEDAL_TYPES = frozenset({"start", "stop", "change", "continue", "sostenuto", "resume"})
_VALID_OCTAVE_ACTIONS = frozenset({"up", "down", "stop", "continue"})
_ENDING_BARLINE_ATTRS: dict[tuple[str, str], tuple[str, str]] = {
    ("ending_1", "left"): ("1", "start"),
    ("ending_1", "right"): ("1", "stop"),
    ("ending_2", "left"): ("2", "start"),
    ("ending_2", "right"): ("2", "discontinue"),
}
_REPEAT_BARLINE_DIR: dict[tuple[str, str], str] = {
    ("repeat_start", "left"): "forward",
    ("repeat_end", "right"): "backward",
}


def _sanitizeXmlText(text: str) -> str:
    """Strip illegal XML 1.0 control characters while preserving tab/newline/CR."""
    return "".join(
        ch
        for ch in str(text)
        if (ord(ch) >= 0x20 or ch in ("\t", "\n", "\r")) and ord(ch) not in (0x7F, 0xFFFE, 0xFFFF)
    )


def _requirePositiveFinite(name: str, val: float) -> float:
    fVal = float(val)
    if not math.isfinite(fVal) or fVal <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return fVal


def _canonicalBarlineSide(marker: FormMarkerEvent) -> str:
    if marker.markerType in {"final_barline", "double_barline", "repeat_end"}:
        return "right"
    if marker.markerType == "repeat_start":
        return "left"
    return marker.placement


def _metronomeBeatUnit(timeSigNum: int, timeSigDen: int) -> tuple[str, bool, float]:
    if timeSigDen == 8 and timeSigNum >= 6 and timeSigNum % 3 == 0:
        return "quarter", True, 1.5
    if timeSigDen == 2:
        return "half", False, 2.0
    if timeSigDen == 8:
        return "eighth", False, 0.5
    return "quarter", False, 1.0


def _findOpenOctaveShift(measureEl: ET.Element, staffNum: int | None) -> tuple[str, int] | None:
    staffStr = str(staffNum) if staffNum is not None else None
    openStack: list[tuple[str, int]] = []
    for dEl in measureEl.findall("direction"):
        if staffStr is not None and dEl.findtext("staff") != staffStr:
            continue
        osEl = dEl.find("./direction-type/octave-shift")
        if osEl is None:
            continue
        act = osEl.attrib.get("type", "")
        num = int(osEl.attrib.get("number", "1"))
        if act in ("down", "up"):
            openStack.append(("above" if act == "down" else "below", num))
        elif act == "stop" and openStack:
            openStack.pop()
    return openStack[-1] if openStack else None


def _defaultStaffDirectionNumber(staffNum: int | None) -> int:
    if staffNum is not None and 1 <= int(staffNum) <= 6:
        return int(staffNum)
    return 1


def _resolveOctavePlacementAndNumber(
    measureEl: ET.Element,
    shiftAction: str,
    staffNum: int | None,
    openOctaveByStaff: dict[int | None, tuple[str, int]] | None = None,
) -> tuple[str, int]:
    resolvedNum = _defaultStaffDirectionNumber(staffNum)
    if shiftAction in ("down", "up"):
        resolvedPlace = "above" if shiftAction == "down" else "below"
        if openOctaveByStaff is not None:
            openOctaveByStaff[staffNum] = (resolvedPlace, resolvedNum)
        return resolvedPlace, resolvedNum
    openInfo = openOctaveByStaff.pop(staffNum, None) if openOctaveByStaff is not None else None
    if openInfo is None:
        openInfo = _findOpenOctaveShift(measureEl, staffNum)
    if openInfo is not None:
        return openInfo[0], openInfo[1]
    return "above", resolvedNum


def _appendDynamicDirection(
    measureEl: ET.Element,
    dynamic: str,
    staffNum: int | None = None,
    hidden: bool = False,
    offsetDivs: int = 0,
) -> None:
    if dynamic not in _VALID_DYNAMICS and dynamic not in _VALID_TRANSIENT_DYNAMICS:
        raise ValueError(f"Invalid dynamic marking {dynamic!r}")
    direction = ET.SubElement(measureEl, "direction", placement="below")
    dt = ET.SubElement(direction, "direction-type")
    dynEl = ET.SubElement(dt, "dynamics")
    if hidden:
        dynEl.set("print-object", "no")
    ET.SubElement(dynEl, dynamic)
    if offsetDivs != 0:
        ET.SubElement(direction, "offset").text = str(int(offsetDivs))
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendWedgeDirection(
    measureEl: ET.Element,
    wedgeType: str,
    staffNum: int | None = None,
    hidden: bool = False,
    offsetDivs: int = 0,
) -> None:
    if wedgeType not in _VALID_WEDGE_TYPES:
        raise ValueError(f"Invalid wedgeType {wedgeType!r}")
    resolvedNum = _defaultStaffDirectionNumber(staffNum)
    direction = ET.SubElement(measureEl, "direction", placement="below")
    dt = ET.SubElement(direction, "direction-type")
    wEl = ET.SubElement(dt, "wedge", type=wedgeType, number=str(resolvedNum))
    if hidden:
        wEl.set("print-object", "no")
    if offsetDivs != 0:
        ET.SubElement(direction, "offset").text = str(int(offsetDivs))
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendTempoWordDirection(
    measureEl: ET.Element,
    word: str,
    staffNum: int | None = None,
    placement: str = "above",
    offsetDivs: int = 0,
) -> None:
    cleanWord = _sanitizeXmlText(word).strip()
    if not cleanWord:
        return
    direction = ET.SubElement(measureEl, "direction", placement=placement)
    dt = ET.SubElement(direction, "direction-type")
    wEl = ET.SubElement(dt, "words")
    wEl.set("font-style", "italic")
    wEl.text = cleanWord
    if offsetDivs != 0:
        ET.SubElement(direction, "offset").text = str(int(offsetDivs))
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendPedalDirection(
    measureEl: ET.Element,
    pedalType: str,
    staffNum: int | None = None,
    offsetDivs: int = 0,
) -> None:
    if pedalType not in _VALID_PEDAL_TYPES:
        raise ValueError(f"Invalid pedalType {pedalType!r}")
    direction = ET.SubElement(measureEl, "direction", placement="below")
    dt = ET.SubElement(direction, "direction-type")
    attrs: dict[str, str] = {"type": pedalType, "line": "yes"}
    if pedalType == "start":
        attrs["sign"] = "yes"
    elif pedalType in ("change", "stop"):
        attrs["sign"] = "no"
    ET.SubElement(dt, "pedal", **attrs)
    if offsetDivs != 0:
        ET.SubElement(direction, "offset").text = str(int(offsetDivs))
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendOctaveShiftDirection(
    measureEl: ET.Element,
    shiftAction: str,
    staffNum: int | None = None,
    openOctaveByStaff: dict[int | None, tuple[str, int]] | None = None,
    offsetDivs: int = 0,
) -> None:
    if shiftAction not in _VALID_OCTAVE_ACTIONS:
        raise ValueError(f"Invalid octave-shift action {shiftAction!r}")
    resolvedPlace, resolvedNum = _resolveOctavePlacementAndNumber(
        measureEl, shiftAction, staffNum, openOctaveByStaff=openOctaveByStaff
    )
    direction = ET.SubElement(measureEl, "direction", placement=resolvedPlace)
    dt = ET.SubElement(direction, "direction-type")
    ET.SubElement(dt, "octave-shift", type=shiftAction, size="8", number=str(resolvedNum))
    if offsetDivs != 0:
        ET.SubElement(direction, "offset").text = str(int(offsetDivs))
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendFormDirection(measureEl: ET.Element, marker: FormMarkerEvent, staffNum: int | None = None) -> None:
    if marker.markerType not in {"segno", "coda", "rehearsal"}:
        return
    direction = ET.SubElement(measureEl, "direction", placement="above")
    dt = ET.SubElement(direction, "direction-type")
    if marker.markerType == "segno":
        ET.SubElement(dt, "segno")
    elif marker.markerType == "coda":
        ET.SubElement(dt, "coda")
    else:
        reh = ET.SubElement(dt, "rehearsal", enclosure="square")
        reh.text = _sanitizeXmlText(marker.label or "").strip() or "A"
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendBarlineElements(measureEl: ET.Element, markers: list[FormMarkerEvent], location: str) -> None:
    barlineTypes = {
        m.markerType
        for m in markers
        if m.markerType in _BARLINE_TYPES and _canonicalBarlineSide(m) == location
    }
    if not barlineTypes:
        return
    bl = ET.SubElement(measureEl, "barline", location=location)
    for key, style in _BAR_STYLE_PRIORITY:
        if key in barlineTypes:
            ET.SubElement(bl, "bar-style").text = style
            break
    if "ending_1" in barlineTypes:
        endKey = "ending_1"
    elif "ending_2" in barlineTypes:
        endKey = "ending_2"
    else:
        endKey = ""
    ending = _ENDING_BARLINE_ATTRS.get((endKey, location))
    if ending is not None:
        ET.SubElement(bl, "ending", number=ending[0], type=ending[1])
    repKey = "repeat_start" if location == "left" else "repeat_end"
    repDir = _REPEAT_BARLINE_DIR.get((repKey, location)) if repKey in barlineTypes else None
    if repDir is not None:
        ET.SubElement(bl, "repeat", direction=repDir)


def _appendTempoChangeDirection(
    measureEl: ET.Element,
    tempoBpm: float,
    label: str = "",
    staffNum: int | None = None,
    playbackTempoBpm: float | None = None,
    timeSigNum: int = 4,
    timeSigDen: int = 4,
) -> None:
    bpm = _requirePositiveFinite("tempoBpm", tempoBpm)
    sndBpm = _requirePositiveFinite("playbackTempoBpm", playbackTempoBpm) if playbackTempoBpm is not None else bpm
    direction = ET.SubElement(measureEl, "direction", placement="above")
    cleanLabel = _sanitizeXmlText(label).strip()
    if cleanLabel:
        wEl = ET.SubElement(ET.SubElement(direction, "direction-type"), "words")
        wEl.set("font-weight", "bold")
        wEl.text = f"{cleanLabel}  "
    met = ET.SubElement(ET.SubElement(direction, "direction-type"), "metronome")
    beatUnit, hasDot, unitQuarters = _metronomeBeatUnit(timeSigNum, timeSigDen)
    ET.SubElement(met, "beat-unit").text = beatUnit
    if hasDot:
        ET.SubElement(met, "beat-unit-dot")
    ET.SubElement(met, "per-minute").text = str(max(1, int(round(bpm / unitQuarters))))
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)
    ET.SubElement(direction, "sound", tempo=f"{sndBpm:.2f}")


def _keySignatureAlter(step: str, fifths: int) -> int:
    f = max(-7, min(7, int(fifths)))
    if f > 0 and step in _SHARP_ORDER[:f]:
        return 1
    if f < 0 and step in _FLAT_ORDER[:-f]:
        return -1
    return 0


def _activeMeasureAlter(
    measureEl: ET.Element,
    step: str,
    octave: int,
    refFifths: int,
    staffNum: int | None,
) -> float:
    active = float(_keySignatureAlter(step, refFifths))
    octStr = str(octave)
    staffStr = str(staffNum) if staffNum is not None else None
    for nEl in measureEl.findall("note")[:-1]:
        if staffStr is not None and nEl.findtext("staff") != staffStr:
            continue
        pEl = nEl.find("pitch")
        if pEl is not None and pEl.findtext("step") == step and pEl.findtext("octave") == octStr:
            active = float(pEl.findtext("alter") or "0")
    return active


def _resolveAccidentalText(
    measureEl: ET.Element,
    pitchInfo: tuple[str, float, int] | None,
    refFifths: int,
    tieStop: bool,
    staffNum: int | None,
    accidentalState: dict[tuple[int | None, str, int], float] | None = None,
) -> str | None:
    if tieStop or pitchInfo is None:
        return None
    step, alter, octave = pitchInfo
    if accidentalState is not None:
        key = (staffNum, step, octave)
        prevAlter = accidentalState.get(key, float(_keySignatureAlter(step, refFifths)))
        accidentalState[key] = alter
        return None if alter == prevAlter else _ALTER_TO_ACCIDENTAL.get(alter)
    if alter == _activeMeasureAlter(measureEl, step, octave, refFifths, staffNum):
        return None
    return _ALTER_TO_ACCIDENTAL.get(alter)


def _hasOpenTupletInMeasure(measureEl: ET.Element, voice: int) -> bool:
    vStr = str(voice)
    openCnt = 0
    for nEl in measureEl.findall("note"):
        if nEl.findtext("voice") != vStr:
            continue
        for tup in nEl.findall("./notations/tuplet"):
            tType = tup.attrib.get("type", "")
            if tType == "start":
                openCnt += 1
            elif tType == "stop":
                openCnt = max(0, openCnt - 1)
    return openCnt > 0


def reconcilePartSlurs(partEl: ET.Element) -> None:
    """Enforce exact `<slur>` start/stop stack balance per slur number across an entire part."""
    openStarts: dict[str, list[tuple[ET.Element, ET.Element]]] = {}
    for mEl in partEl.findall("measure"):
        for nEl in mEl.findall("note"):
            notEl = nEl.find("notations")
            if notEl is None:
                continue
            for slEl in list(notEl.findall("slur")):
                sNum = slEl.attrib.get("number", "1")
                sType = slEl.attrib.get("type", "")
                if sType == "start":
                    openStarts.setdefault(sNum, []).append((notEl, slEl))
                elif sType == "stop":
                    if openStarts.get(sNum):
                        openStarts[sNum].pop()
                    else:
                        notEl.remove(slEl)
    for stack in openStarts.values():
        for notEl, slEl in stack:
            notEl.remove(slEl)


def _prevNoteHasTimeMod(measureEl: ET.Element, voice: int) -> bool:
    vStr = str(voice)
    for nEl in reversed(measureEl.findall("note")):
        if nEl.findtext("voice") == vStr and nEl.find("chord") is None:
            return nEl.find("time-modification") is not None
    return False


def _appendPitchOrRest(
    noteEl: ET.Element,
    midiPitch: int | None,
    measureRest: bool,
    keyFifths: int,
    keyMode: str,
    spelledPitch: tuple[str, int, int] | None = None,
    isUnpitched: bool = False,
    microtoneAlter: float = 0.0,
) -> tuple[str, float, int] | None:
    if midiPitch is None:
        if measureRest:
            ET.SubElement(noteEl, "rest", measure="yes")
        else:
            ET.SubElement(noteEl, "rest")
        return None
    if isUnpitched:
        dispStep, dispOct, _ = _GM_DRUM_DISPLAY_MAP.get(int(midiPitch), ("C", 5, None))
        unpEl = ET.SubElement(noteEl, "unpitched")
        ET.SubElement(unpEl, "display-step").text = dispStep
        ET.SubElement(unpEl, "display-octave").text = str(dispOct)
        return None
    if spelledPitch is not None:
        step, alter, octave = spelledPitch
    else:
        step, alter, octave = midiToStepAlterOctave(midiPitch, keyFifths=keyFifths, keyMode=keyMode)
    effAlter = float(alter) + float(microtoneAlter)
    if microtoneAlter != 0.0 and abs(effAlter) > 1.5:
        step, alter, octave = midiToStepAlterOctave(midiPitch, keyFifths=0, keyMode="major")
        effAlter = float(alter) + float(microtoneAlter)
    pitchEl = ET.SubElement(noteEl, "pitch")
    ET.SubElement(pitchEl, "step").text = step
    if effAlter != 0.0:
        ET.SubElement(pitchEl, "alter").text = str(int(effAlter)) if effAlter.is_integer() else f"{effAlter:g}"
    ET.SubElement(pitchEl, "octave").text = str(octave)
    return step, effAlter, octave


def _appendPitchedNotations(
    notations: ET.Element,
    tieStart: bool,
    tieStop: bool,
    articulation: str,
    slurStart: bool,
    slurStop: bool,
    slurNumber: int,
    hasArt: bool,
    slurPlacement: str | None = None,
) -> None:
    safeSlurNum = str(max(1, min(6, int(slurNumber))))
    if tieStop:
        ET.SubElement(notations, "tied", type="stop")
    if tieStart:
        ET.SubElement(notations, "tied", type="start")
    if slurStop:
        ET.SubElement(notations, "slur", type="stop", number=safeSlurNum)
    if slurStart:
        slAttrs = {"type": "start", "number": safeSlurNum}
        if slurPlacement in ("above", "below"):
            slAttrs["placement"] = slurPlacement
        ET.SubElement(notations, "slur", **slAttrs)
    if hasArt:
        ET.SubElement(ET.SubElement(notations, "articulations"), _ARTICULATION_XML_TAGS[articulation])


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
    emitTimeMod: bool = False,
) -> tuple[bool, bool, bool, bool]:
    leadPitched = isPitched and not chord
    hasArt = isPitched and (not tieStop) and articulation in _ARTICULATION_XML_TAGS
    hasSlur = leadPitched and (slurStart or slurStop)
    hasTuplet = emitTimeMod and (not chord) and (not measureRest) and (tupletMark in {"start", "stop"})
    return hasArt, hasSlur, hasTuplet, ((not chord) and fermata)


def _buildTupletAttrs(
    tupletMark: str,
    bracketTuplet: bool,
    tupletPlacement: str | None,
    tupletShowNumber: str | None,
) -> dict[str, str]:
    if tupletShowNumber == "none":
        bracketVal = "no"
    else:
        bracketVal = "yes" if bracketTuplet else "no"
    tupAttrs: dict[str, str] = {"type": tupletMark, "bracket": bracketVal}
    if tupletMark == "start" and tupletPlacement in ("above", "below"):
        tupAttrs["placement"] = tupletPlacement
    if tupletMark == "start" and tupletShowNumber == "none":
        tupAttrs["show-number"] = "none"
    return tupAttrs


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
    emitTimeMod: bool = False,
    bracketTuplet: bool = False,
    tupletPlacement: str | None = None,
    tupletShowNumber: str | None = None,
    slurPlacement: str | None = None,
) -> None:
    hasArt, hasSlur, hasTuplet, hasFermata = _resolveNotationFlags(
        isPitched, chord, tieStop, articulation, slurStart, slurStop, tupletMark, fermata, measureRest, emitTimeMod
    )
    if not any((isPitched and (tieStart or tieStop), hasArt, hasSlur, hasTuplet, hasFermata)):
        return
    notations = ET.SubElement(noteEl, "notations")
    if isPitched:
        _appendPitchedNotations(
            notations,
            tieStart,
            tieStop,
            articulation,
            hasSlur and slurStart,
            hasSlur and slurStop,
            slurNumber,
            hasArt,
            slurPlacement=slurPlacement,
        )
    if hasTuplet and tupletMark is not None:
        ET.SubElement(
            notations,
            "tuplet",
            **_buildTupletAttrs(tupletMark, bracketTuplet, tupletPlacement, tupletShowNumber),
        )
    if hasFermata:
        ET.SubElement(notations, "fermata", type="upright")


def _appendNoteTimingAndBeams(
    noteEl: ET.Element,
    isPitched: bool,
    chord: bool,
    nType: str,
    dots: int,
    emitTimeMod: bool,
    tripletNormalType: str | None,
    tupletActual: int,
    tupletNormal: int,
    staffNum: int | None,
    beams: list[tuple[int, str]] | None,
    measureRest: bool,
    accidentalText: str | None = None,
    stemDir: str | None = None,
    noteheadShape: str | None = None,
) -> None:
    if not measureRest:
        ET.SubElement(noteEl, "type").text = nType
        for _ in range(max(0, int(dots))):
            ET.SubElement(noteEl, "dot")
    if accidentalText is not None:
        ET.SubElement(noteEl, "accidental").text = accidentalText
    if emitTimeMod and not measureRest:
        tm = ET.SubElement(noteEl, "time-modification")
        ET.SubElement(tm, "actual-notes").text = str(tupletActual)
        ET.SubElement(tm, "normal-notes").text = str(tupletNormal)
        if tripletNormalType is not None:
            ET.SubElement(tm, "normal-type").text = tripletNormalType
    if isPitched and stemDir in ("up", "down"):
        ET.SubElement(noteEl, "stem").text = stemDir
    if isPitched and noteheadShape is not None:
        ET.SubElement(noteEl, "notehead").text = noteheadShape
    if staffNum is not None:
        ET.SubElement(noteEl, "staff").text = str(staffNum)
    if isPitched and not chord and beams and nType not in _NON_BEAMABLE_TYPES:
        for bNum, bVal in beams:
            ET.SubElement(noteEl, "beam", number=str(bNum)).text = bVal


def _resolveTupletEmission(
    measureEl: ET.Element,
    voice: int,
    chord: bool,
    measureRest: bool,
    isTriplet: bool,
    tupletMark: str | None,
    tupletActual: int,
    tupletNormal: int,
) -> tuple[bool, str | None]:
    if measureRest or (not isTriplet) or tupletActual == tupletNormal:
        return False, None
    if chord:
        return _prevNoteHasTimeMod(measureEl, voice), None
    if tupletMark == "start":
        return True, "start"
    if tupletMark == "stop":
        return (True, "stop") if _hasOpenTupletInMeasure(measureEl, voice) else (False, None)
    return _hasOpenTupletInMeasure(measureEl, voice), None


def _buildNoteAttributes(
    isPitched: bool,
    tieStop: bool,
    playbackDynamicsPct: float | None,
    hideRest: bool = False,
) -> dict[str, str]:
    noteAttrs: dict[str, str] = {}
    if (not isPitched) and hideRest:
        noteAttrs["print-object"] = "no"
    if isPitched and not tieStop and playbackDynamicsPct is not None:
        pct = _requirePositiveFinite("playbackDynamicsPct", playbackDynamicsPct)
        noteAttrs["dynamics"] = f"{pct:.1f}"
    return noteAttrs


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
    scoreKeyFifths: int | None = None,
    accidentalState: dict[tuple[int | None, str, int], float] | None = None,
    tupletPlacement: str | None = None,
    tupletShowNumber: str | None = None,
    stemDir: str | None = None,
    hideRest: bool = False,
    slurPlacement: str | None = None,
    spelledPitch: tuple[str, int, int] | None = None,
    isUnpitched: bool = False,
    microtoneAlter: float = 0.0,
) -> None:
    isPitched = midiPitch is not None
    if int(voice) <= 0 or int(tupletActual) <= 0 or int(tupletNormal) <= 0 or int(divs) <= 0:
        raise ValueError(
            f"Invalid note timing params: divs={divs}, voice={voice}, tuplet={tupletActual}:{tupletNormal}"
        )

    noteAttrs = _buildNoteAttributes(isPitched, tieStop, playbackDynamicsPct, hideRest=hideRest)
    noteEl = ET.SubElement(measureEl, "note", **noteAttrs)
    if chord:
        ET.SubElement(noteEl, "chord")
    pitchInfo = _appendPitchOrRest(
        noteEl,
        midiPitch,
        measureRest,
        keyFifths,
        keyMode,
        spelledPitch=spelledPitch,
        isUnpitched=isUnpitched,
        microtoneAlter=microtoneAlter,
    )
    ET.SubElement(noteEl, "duration").text = str(divs)
    if isPitched:
        if tieStop:
            ET.SubElement(noteEl, "tie", type="stop")
        if tieStart:
            ET.SubElement(noteEl, "tie", type="start")
    ET.SubElement(noteEl, "voice").text = str(voice)

    emitTimeMod, effTupletMark = _resolveTupletEmission(
        measureEl, voice, chord, measureRest, isTriplet, tupletMark, tupletActual, tupletNormal
    )
    refFifths = scoreKeyFifths if scoreKeyFifths is not None else keyFifths
    accText = (
        None
        if isUnpitched
        else _resolveAccidentalText(
            measureEl, pitchInfo, refFifths, tieStop, staffNum, accidentalState=accidentalState
        )
    )
    noteheadShape = (
        _GM_DRUM_DISPLAY_MAP.get(int(midiPitch), ("C", 5, None))[2]
        if (isUnpitched and midiPitch is not None)
        else None
    )
    _appendNoteTimingAndBeams(
        noteEl,
        isPitched,
        chord,
        nType,
        dots,
        emitTimeMod,
        tripletNormalType,
        tupletActual,
        tupletNormal,
        staffNum,
        beams,
        measureRest,
        accidentalText=accText,
        stemDir=stemDir,
        noteheadShape=noteheadShape,
    )
    bracketTuplet = (nType in _NON_BEAMABLE_TYPES) or (not isPitched) or (not beams)
    _appendNoteNotations(
        noteEl,
        isPitched,
        chord,
        tieStart,
        tieStop,
        articulation,
        False if isUnpitched else slurStart,
        False if isUnpitched else slurStop,
        slurNumber,
        effTupletMark,
        fermata,
        measureRest,
        emitTimeMod=emitTimeMod,
        bracketTuplet=bracketTuplet,
        tupletPlacement=tupletPlacement,
        tupletShowNumber=tupletShowNumber,
        slurPlacement=slurPlacement,
    )
