from __future__ import annotations

import math
import xml.etree.ElementTree as ET

from engine.export.DurationDecomposer import _VALID_DYNAMICS
from engine.Schema import FormMarkerEvent

_BARLINE_TYPES = {"double_barline", "final_barline", "repeat_start", "repeat_end", "ending_1", "ending_2"}
_BAR_STYLE_PRIORITY: tuple[tuple[str, str], ...] = (
    ("final_barline", "light-heavy"),
    ("repeat_start", "heavy-light"),
    ("repeat_end", "light-heavy"),
    ("double_barline", "light-light"),
)
_VALID_WEDGE_TYPES = frozenset({"crescendo", "diminuendo", "stop", "continue"})
_VALID_TRANSIENT_DYNAMICS = frozenset({"sf", "sfz", "sffz", "fz", "fp", "sfp", "rfz"})
_VALID_PEDAL_TYPES = frozenset({"start", "stop", "change", "continue", "sostenuto", "resume"})
_VALID_OCTAVE_ACTIONS = frozenset({"up", "down", "stop", "continue"})
_ENDING_BARLINE_ATTRS: dict[tuple[str, str], tuple[str, str]] = {
    ("ending_1", "left"): ("1", "start"), ("ending_1", "right"): ("1", "stop"),
    ("ending_2", "left"): ("2", "start"), ("ending_2", "right"): ("2", "discontinue"),
}
_REPEAT_BARLINE_DIR: dict[tuple[str, str], str] = {
    ("repeat_start", "left"): "forward", ("repeat_end", "right"): "backward",
}


def _sanitizeXmlText(text: str) -> str:
    """Strip illegal XML 1.0 control characters while preserving tab/newline/CR."""
    return "".join(
        ch for ch in str(text)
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
    measureEl: ET.Element, shiftAction: str, staffNum: int | None, number: int | None,
    placement: str | None, shiftType: str | None,
    openOctaveByStaff: dict[int | None, tuple[str, int]] | None = None,
) -> tuple[str, int]:
    resolvedNum = _defaultStaffDirectionNumber(staffNum) if number is None else int(number)
    if shiftAction in ("down", "up"):
        resolvedPlace = placement or ("above" if shiftAction == "down" else "below")
        if openOctaveByStaff is not None:
            openOctaveByStaff[staffNum] = (resolvedPlace, resolvedNum)
        return resolvedPlace, resolvedNum
    openInfo = openOctaveByStaff.pop(staffNum, None) if openOctaveByStaff is not None else None
    if openInfo is None:
        openInfo = _findOpenOctaveShift(measureEl, staffNum)
    fallbackPlace = "below" if shiftType == "8vb" else (openInfo[0] if openInfo is not None else "above")
    if number is None and openInfo is not None:
        resolvedNum = openInfo[1]
    return placement or fallbackPlace, resolvedNum


def _appendDynamicDirection(
    measureEl: ET.Element, dynamic: str, staffNum: int | None = None, hidden: bool = False, offsetDivs: int = 0,
) -> None:
    dyn = dynamic if (dynamic in _VALID_DYNAMICS or dynamic in _VALID_TRANSIENT_DYNAMICS) else "mf"
    direction = ET.SubElement(measureEl, "direction", placement="below")
    dt = ET.SubElement(direction, "direction-type")
    dynEl = ET.SubElement(dt, "dynamics")
    if hidden:
        dynEl.set("print-object", "no")
    ET.SubElement(dynEl, dyn)
    if offsetDivs != 0:
        ET.SubElement(direction, "offset").text = str(int(offsetDivs))
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendWedgeDirection(
    measureEl: ET.Element, wedgeType: str, staffNum: int | None = None, hidden: bool = False,
    number: int | None = None, offsetDivs: int = 0,
) -> None:
    if wedgeType not in _VALID_WEDGE_TYPES:
        raise ValueError(f"Invalid wedgeType {wedgeType!r}")
    resolvedNum = _defaultStaffDirectionNumber(staffNum) if number is None else int(number)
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
    measureEl: ET.Element, word: str, staffNum: int | None = None, placement: str = "above", offsetDivs: int = 0,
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
    measureEl: ET.Element, pedalType: str, staffNum: int | None = None, offsetDivs: int = 0,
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
    measureEl: ET.Element, shiftAction: str, staffNum: int | None = None, number: int | None = None,
    placement: str | None = None, shiftType: str | None = None,
    openOctaveByStaff: dict[int | None, tuple[str, int]] | None = None, offsetDivs: int = 0,
) -> None:
    if shiftAction not in _VALID_OCTAVE_ACTIONS:
        raise ValueError(f"Invalid octave-shift action {shiftAction!r}")
    resolvedPlace, resolvedNum = _resolveOctavePlacementAndNumber(
        measureEl, shiftAction, staffNum, number, placement, shiftType, openOctaveByStaff=openOctaveByStaff
    )
    direction = ET.SubElement(measureEl, "direction", placement=resolvedPlace)
    dt = ET.SubElement(direction, "direction-type")
    ET.SubElement(dt, "octave-shift", type=shiftAction, size="8", number=str(resolvedNum))
    if offsetDivs != 0:
        ET.SubElement(direction, "offset").text = str(int(offsetDivs))
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)


def _appendHiddenTempoDirection(
    measureEl: ET.Element, tempoBpm: float, staffNum: int | None = None, offsetDivs: int = 0,
) -> None:
    bpm = _requirePositiveFinite("tempoBpm", tempoBpm)
    direction = ET.SubElement(measureEl, "direction", placement="above")
    wEl = ET.SubElement(ET.SubElement(direction, "direction-type"), "words")
    wEl.set("print-object", "no")
    if offsetDivs != 0:
        ET.SubElement(direction, "offset").text = str(int(offsetDivs))
    if staffNum is not None:
        ET.SubElement(direction, "staff").text = str(staffNum)
    ET.SubElement(direction, "sound", tempo=f"{bpm:.2f}")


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
        m.markerType for m in markers
        if m.markerType in _BARLINE_TYPES and _canonicalBarlineSide(m) == location
    }
    if not barlineTypes:
        return
    bl = ET.SubElement(measureEl, "barline", location=location)
    for key, style in _BAR_STYLE_PRIORITY:
        if key in barlineTypes:
            ET.SubElement(bl, "bar-style").text = style
            break
    endKey = "ending_1" if "ending_1" in barlineTypes else ("ending_2" if "ending_2" in barlineTypes else "")
    ending = _ENDING_BARLINE_ATTRS.get((endKey, location))
    if ending is not None:
        ET.SubElement(bl, "ending", number=ending[0], type=ending[1])
    repKey = "repeat_start" if location == "left" else "repeat_end"
    repDir = _REPEAT_BARLINE_DIR.get((repKey, location)) if repKey in barlineTypes else None
    if repDir is not None:
        ET.SubElement(bl, "repeat", direction=repDir)


def _appendTempoChangeDirection(
    measureEl: ET.Element, tempoBpm: float, label: str = "", staffNum: int | None = None,
    playbackTempoBpm: float | None = None, timeSigNum: int = 4, timeSigDen: int = 4,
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
