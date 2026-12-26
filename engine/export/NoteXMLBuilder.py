from __future__ import annotations

import xml.etree.ElementTree as ET

from engine.calibration.MuseScoreOracle import midiToStepAlterOctave
from engine.export.DirectionXMLBuilder import (  # noqa: F401
    _BAR_STYLE_PRIORITY,
    _BARLINE_TYPES,
    _ENDING_BARLINE_ATTRS,
    _REPEAT_BARLINE_DIR,
    _VALID_OCTAVE_ACTIONS,
    _VALID_PEDAL_TYPES,
    _VALID_WEDGE_TYPES,
    _appendBarlineElements,
    _appendDynamicDirection,
    _appendFormDirection,
    _appendOctaveShiftDirection,
    _appendPedalDirection,
    _appendTempoChangeDirection,
    _appendTempoWordDirection,
    _appendWedgeDirection,
    _canonicalBarlineSide,
    _findOpenOctaveShift,
    _metronomeBeatUnit,
    _requirePositiveFinite,
    _resolveOctavePlacementAndNumber,
    _sanitizeXmlText,
)

ADVISORY_RED_RGB: tuple[int, int, int] = (204, 0, 0)
ADVISORY_RED_HEX: str = f"#{ADVISORY_RED_RGB[0]:02X}{ADVISORY_RED_RGB[1]:02X}{ADVISORY_RED_RGB[2]:02X}"
_NON_BEAMABLE_TYPES = frozenset({"whole", "half", "quarter", "breve", "long"})
_SHARP_ORDER: tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER: tuple[str, ...] = ("B", "E", "A", "D", "G", "C", "F")
_ALTER_TO_ACCIDENTAL: dict[int, str] = {-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"}


def _keySignatureAlter(step: str, fifths: int) -> int:
    f = max(-7, min(7, int(fifths)))
    if f > 0 and step in _SHARP_ORDER[:f]:
        return 1
    if f < 0 and step in _FLAT_ORDER[:-f]:
        return -1
    return 0


def _activeMeasureAlter(
    measureEl: ET.Element, step: str, octave: int, refFifths: int, staffNum: int | None,
) -> int:
    active = _keySignatureAlter(step, refFifths)
    octStr = str(octave)
    staffStr = str(staffNum) if staffNum is not None else None
    for nEl in measureEl.findall("note")[:-1]:
        if staffStr is not None and nEl.findtext("staff") != staffStr:
            continue
        pEl = nEl.find("pitch")
        if pEl is not None and pEl.findtext("step") == step and pEl.findtext("octave") == octStr:
            active = int(pEl.findtext("alter") or "0")
    return active


def _resolveAccidentalText(
    measureEl: ET.Element, pitchInfo: tuple[str, int, int] | None, refFifths: int, tieStop: bool, staffNum: int | None,
    accidentalState: dict[tuple[int | None, str, int], int] | None = None,
) -> str | None:
    if tieStop or pitchInfo is None:
        return None
    step, alter, octave = pitchInfo
    if accidentalState is not None:
        key = (staffNum, step, octave)
        prevAlter = accidentalState.get(key, _keySignatureAlter(step, refFifths))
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


def _prevNoteHasTimeMod(measureEl: ET.Element, voice: int) -> bool:
    vStr = str(voice)
    for nEl in reversed(measureEl.findall("note")):
        if nEl.findtext("voice") == vStr and nEl.find("chord") is None:
            return nEl.find("time-modification") is not None
    return False


def _appendPitchOrRest(
    noteEl: ET.Element, midiPitch: int | None, measureRest: bool, keyFifths: int, keyMode: str, melodicDir: int,
) -> tuple[str, int, int] | None:
    if midiPitch is None:
        ET.SubElement(noteEl, "rest", measure="yes") if measureRest else ET.SubElement(noteEl, "rest")
        return None
    step, alter, octave = midiToStepAlterOctave(
        midiPitch, keyFifths=keyFifths, keyMode=keyMode, melodicDir=melodicDir
    )
    pitchEl = ET.SubElement(noteEl, "pitch")
    ET.SubElement(pitchEl, "step").text = step
    if alter != 0:
        ET.SubElement(pitchEl, "alter").text = str(alter)
    ET.SubElement(pitchEl, "octave").text = str(octave)
    return step, alter, octave


def _appendPitchedNotations(
    notations: ET.Element,
    tieStart: bool,
    tieStop: bool,
    articulation: str,
    slurStart: bool,
    slurStop: bool,
    slurNumber: int,
    hasArt: bool,
    isAdvisoryRedNote: bool = False,
    slurPlacement: str | None = None,
) -> None:
    tieColor = {"color": ADVISORY_RED_HEX} if isAdvisoryRedNote else {}
    safeSlurNum = str(max(1, min(6, int(slurNumber))))
    if tieStop:
        ET.SubElement(notations, "tied", type="stop", **tieColor)
    if tieStart:
        ET.SubElement(notations, "tied", type="start", **tieColor)
    if slurStop:
        ET.SubElement(notations, "slur", type="stop", number=safeSlurNum)
    if slurStart:
        slAttrs = {"type": "start", "number": safeSlurNum}
        if slurPlacement in ("above", "below"):
            slAttrs["placement"] = slurPlacement
        ET.SubElement(notations, "slur", **slAttrs)
    if hasArt:
        ET.SubElement(ET.SubElement(notations, "articulations"), articulation)


def _resolveNotationFlags(
    isPitched: bool, chord: bool, tieStop: bool, articulation: str,
    slurStart: bool, slurStop: bool, tupletMark: str | None, fermata: bool,
    measureRest: bool, emitTimeMod: bool = False,
) -> tuple[bool, bool, bool, bool]:
    leadPitched = isPitched and not chord
    hasArt = isPitched and (not tieStop) and articulation in {"staccato", "staccatissimo", "accent", "tenuto"}
    hasSlur = leadPitched and (slurStart or slurStop)
    hasTuplet = emitTimeMod and (not chord) and (not measureRest) and (tupletMark in {"start", "stop"})
    return hasArt, hasSlur, hasTuplet, ((not chord) and fermata)


def _buildTupletAttrs(
    tupletMark: str, bracketTuplet: bool, tupletPlacement: str | None, tupletShowNumber: str | None,
) -> dict[str, str]:
    tupAttrs: dict[str, str] = {
        "type": tupletMark,
        "bracket": "no" if tupletShowNumber == "none" else ("yes" if bracketTuplet else "no"),
    }
    if tupletMark == "start" and tupletPlacement in ("above", "below"):
        tupAttrs["placement"] = tupletPlacement
    if tupletMark == "start" and tupletShowNumber == "none":
        tupAttrs["show-number"] = "none"
    return tupAttrs


def _appendNoteNotations(
    noteEl: ET.Element, isPitched: bool, chord: bool, tieStart: bool, tieStop: bool,
    articulation: str, slurStart: bool, slurStop: bool, slurNumber: int, tupletMark: str | None,
    fermata: bool, measureRest: bool, isAdvisoryRedNote: bool = False,
    emitTimeMod: bool = False, bracketTuplet: bool = False,
    tupletPlacement: str | None = None, tupletShowNumber: str | None = None,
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
            notations, tieStart, tieStop, articulation,
            hasSlur and slurStart, hasSlur and slurStop,
            slurNumber, hasArt, isAdvisoryRedNote=isAdvisoryRedNote, slurPlacement=slurPlacement,
        )
    if hasTuplet and tupletMark is not None:
        ET.SubElement(notations, "tuplet", **_buildTupletAttrs(tupletMark, bracketTuplet, tupletPlacement, tupletShowNumber))
    if hasFermata:
        ET.SubElement(notations, "fermata", type="upright")


def _appendNoteTimingAndBeams(
    noteEl: ET.Element, isPitched: bool, chord: bool, nType: str, dots: int,
    emitTimeMod: bool, tripletNormalType: str | None, tupletActual: int, tupletNormal: int,
    staffNum: int | None, beams: list[tuple[int, str]] | None, measureRest: bool,
    accidentalText: str | None = None, stemDir: str | None = None,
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
    if staffNum is not None:
        ET.SubElement(noteEl, "staff").text = str(staffNum)
    if isPitched and not chord and beams and nType not in _NON_BEAMABLE_TYPES:
        for bNum, bVal in beams:
            ET.SubElement(noteEl, "beam", number=str(bNum)).text = bVal


def _resolveTupletEmission(
    measureEl: ET.Element, voice: int, chord: bool, measureRest: bool, isGrace: bool,
    isTriplet: bool, tupletMark: str | None, tupletActual: int, tupletNormal: int,
) -> tuple[bool, str | None]:
    if isGrace or measureRest or (not isTriplet) or tupletActual == tupletNormal:
        return False, None
    if chord:
        return _prevNoteHasTimeMod(measureEl, voice), None
    if tupletMark == "start":
        return True, "start"
    if tupletMark == "stop":
        return (True, "stop") if _hasOpenTupletInMeasure(measureEl, voice) else (False, None)
    return _hasOpenTupletInMeasure(measureEl, voice), None


def _buildNoteAttributes(
    isPitched: bool, tieStop: bool, playbackDynamicsPct: float | None, isAdvisoryRedNote: bool,
    hideRest: bool = False,
) -> dict[str, str]:
    noteAttrs: dict[str, str] = {}
    if (not isPitched) and hideRest:
        noteAttrs["print-object"] = "no"
    if isPitched and isAdvisoryRedNote:
        noteAttrs["color"] = ADVISORY_RED_HEX
    if isPitched and not tieStop and playbackDynamicsPct is not None:
        pct = _requirePositiveFinite("playbackDynamicsPct", playbackDynamicsPct)
        noteAttrs["dynamics"] = f"{pct:.1f}"
    return noteAttrs


def _validateNoteTiming(divs: int, voice: int, tupletActual: int, tupletNormal: int, isGrace: bool) -> None:
    if int(voice) <= 0 or int(tupletActual) <= 0 or int(tupletNormal) <= 0 or int(divs) < 0:
        raise ValueError(f"Invalid note timing params: divs={divs}, voice={voice}, tuplet={tupletActual}:{tupletNormal}")
    if not isGrace and int(divs) <= 0:
        raise ValueError(f"Non-grace note duration divs must be > 0, got {divs!r}")


def _appendDurationAndTies(noteEl: ET.Element, divs: int, isPitched: bool, tieStart: bool, tieStop: bool) -> None:
    ET.SubElement(noteEl, "duration").text = str(divs)
    if not isPitched:
        return
    if tieStop:
        ET.SubElement(noteEl, "tie", type="stop")
    if tieStart:
        ET.SubElement(noteEl, "tie", type="start")


def _promoteGraceLeadBeforeChord(measureEl: ET.Element, voice: int, divs: int) -> None:
    vStr = str(voice)
    if not len(measureEl):
        return
    leadEl = measureEl[-1]
    graceEl = leadEl.find("grace") if leadEl.tag == "note" else None
    if graceEl is None or leadEl.findtext("voice") != vStr:
        return
    leadEl.remove(graceEl)
    durEl = ET.Element("duration")
    durEl.text = str(int(divs))
    insertIdx = 1 if len(leadEl) > 0 and leadEl[0].tag == "pitch" else 0
    leadEl.insert(insertIdx, durEl)


def _appendGraceNoteElement(
    measureEl: ET.Element, midiPitch: int, divs: int, nType: str, dots: int, voice: int,
    slurStart: bool, slurStop: bool, slurNumber: int, fermata: bool, staffNum: int | None,
    keyFifths: int, keyMode: str, playbackDynamicsPct: float | None, melodicDir: int,
    isAdvisoryRedNote: bool, scoreKeyFifths: int | None,
) -> None:
    _ = divs
    noteEl = ET.SubElement(measureEl, "note", **_buildNoteAttributes(True, False, playbackDynamicsPct, isAdvisoryRedNote))
    ET.SubElement(noteEl, "grace", slash="no")
    pitchInfo = _appendPitchOrRest(noteEl, midiPitch, False, keyFifths, keyMode, melodicDir)
    ET.SubElement(noteEl, "voice").text = str(voice)
    refFifths = scoreKeyFifths if scoreKeyFifths is not None else keyFifths
    accText = _resolveAccidentalText(measureEl, pitchInfo, refFifths, False, staffNum)
    _appendNoteTimingAndBeams(
        noteEl, True, False, nType, dots, False, None, 1, 1, staffNum, None, False, accidentalText=accText
    )
    _appendNoteNotations(
        noteEl, True, False, False, False, "none", slurStart, slurStop, slurNumber, None, fermata, False,
        isAdvisoryRedNote=isAdvisoryRedNote, emitTimeMod=False, bracketTuplet=False,
    )


def _appendNoteElement(
    measureEl: ET.Element, midiPitch: int | None, divs: int, nType: str, dots: int, voice: int,
    tieStart: bool = False, tieStop: bool = False, chord: bool = False, articulation: str = "none",
    slurStart: bool = False, slurStop: bool = False, slurNumber: int = 1, isTriplet: bool = False,
    tripletNormalType: str | None = None, tupletMark: str | None = None, tupletActual: int = 3,
    tupletNormal: int = 2, fermata: bool = False, beams: list[tuple[int, str]] | None = None,
    staffNum: int | None = None, measureRest: bool = False, keyFifths: int = 0, keyMode: str = "major",
    playbackDynamicsPct: float | None = None, melodicDir: int = 0, isAdvisoryRedNote: bool = False,
    scoreKeyFifths: int | None = None, hasChordFollowers: bool = False,
    accidentalState: dict[tuple[int | None, str, int], int] | None = None,
    tupletPlacement: str | None = None, tupletShowNumber: str | None = None,
    stemDir: str | None = None, hideRest: bool = False, slurPlacement: str | None = None,
) -> None:
    isPitched = midiPitch is not None
    isGrace = isPitched and (not chord) and (not hasChordFollowers) and (not tieStart) and (not tieStop) and (articulation == "appoggiatura")
    _validateNoteTiming(divs, voice, tupletActual, tupletNormal, isGrace)
    if isGrace and midiPitch is not None:
        _appendGraceNoteElement(
            measureEl, midiPitch, divs, nType, dots, voice, slurStart, slurStop, slurNumber,
            fermata, staffNum, keyFifths, keyMode, playbackDynamicsPct, melodicDir,
            isAdvisoryRedNote, scoreKeyFifths,
        )
        return
    if chord:
        _promoteGraceLeadBeforeChord(measureEl, voice, divs)

    noteEl = ET.SubElement(measureEl, "note", **_buildNoteAttributes(isPitched, tieStop, playbackDynamicsPct, isAdvisoryRedNote, hideRest=hideRest))
    if chord:
        ET.SubElement(noteEl, "chord")
    pitchInfo = _appendPitchOrRest(noteEl, midiPitch, measureRest, keyFifths, keyMode, melodicDir)
    _appendDurationAndTies(noteEl, divs, isPitched, tieStart, tieStop)
    ET.SubElement(noteEl, "voice").text = str(voice)

    emitTimeMod, effTupletMark = _resolveTupletEmission(
        measureEl, voice, chord, measureRest, False, isTriplet, tupletMark, tupletActual, tupletNormal
    )
    refFifths = scoreKeyFifths if scoreKeyFifths is not None else keyFifths
    accText = _resolveAccidentalText(
        measureEl, pitchInfo, refFifths, tieStop, staffNum, accidentalState=accidentalState
    )
    _appendNoteTimingAndBeams(
        noteEl, isPitched, chord, nType, dots, emitTimeMod, tripletNormalType, tupletActual, tupletNormal,
        staffNum, beams, measureRest, accidentalText=accText, stemDir=stemDir,
    )
    bracketTuplet = (nType in _NON_BEAMABLE_TYPES) or (not isPitched) or (not beams)
    _appendNoteNotations(
        noteEl, isPitched, chord, tieStart, tieStop, articulation, slurStart, slurStop, slurNumber, effTupletMark,
        fermata, measureRest, isAdvisoryRedNote=isAdvisoryRedNote, emitTimeMod=emitTimeMod,
        bracketTuplet=bracketTuplet, tupletPlacement=tupletPlacement, tupletShowNumber=tupletShowNumber,
        slurPlacement=slurPlacement,
    )
