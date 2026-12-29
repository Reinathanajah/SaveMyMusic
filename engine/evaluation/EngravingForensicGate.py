"""Piece-agnostic anti-Goodhart MusicXML engraving forensic gate (`R-00`, `E1..E7`)."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from engine.evaluation.ForensicPostAudit import (
    AttackRec,
    ForensicGateReport as _BaseForensicGateReport,
    ParseState,
    auditKeysAndClefs,
    auditRawDependentGates,
    auditSpikesAndEchoes,
    auditTemposAndOverflows,
    flagBar,
    selectE8Targets,
)
from engine.Schema import NoteEvent

STEP_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
STEP_DIATONIC: dict[str, int] = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
_DYN_RANK: dict[str, int] = {"ppp": 1, "pp": 2, "p": 3, "mp": 4, "mf": 5, "f": 6, "ff": 7, "fff": 8}
_REGIME_WORDS = ("lento", "adagio", "andante", "moderato", "allegro", "vivace", "presto", "a tempo", "tempo i")
_STD_REST_24 = frozenset({3, 6, 12, 24, 48, 96})
_CONSONANT_INTERVAL_PCS = frozenset({0, 3, 4, 5, 7, 8, 9})


class ForensicGateReport(_BaseForensicGateReport):
    """Piece-agnostic `E1..E7` + `E3b` forensic audit report + `E8` target bars."""

    brokenChordPairs: int = 0


@dataclass
class _MeasureBuf:
    curDiv: int = 0
    lastOnsetDiv: int = 0
    maxDiv: int = 0
    barElapsedSec: float = 0.0
    vs: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    primaryByStaff: dict[int, str] = field(default_factory=dict)
    nonCueVoices: set[str] = field(default_factory=set)
    restsByVoice: dict[tuple[int, str], list[tuple[int, int]]] = field(default_factory=lambda: defaultdict(list))
    attacksByVoice: dict[tuple[int, str], list[tuple[int, int]]] = field(default_factory=lambda: defaultdict(list))
    pedAtDiv: dict[int, list[str]] = field(default_factory=lambda: defaultdict(list))
    visDynAt0: list[str] = field(default_factory=list)
    hidDynAt0: list[str] = field(default_factory=list)
    tupletOpen: dict[tuple[int, str], tuple[int, list[int], bool]] = field(default_factory=dict)
    tupletDone: list[tuple[int, list[int], bool]] = field(default_factory=list)
    visTupByBeat: dict[int, dict[int, str]] = field(default_factory=lambda: defaultdict(dict))


_CLEF_BASE_DIA: dict[str, int] = {"G": 32, "F": 24, "C": 28}


def _isFiveLedgerNote(step: str, octave: int, clefSpec: tuple[str, int, int], octShift: int) -> bool:
    sign, line, clefOct = clefSpec
    baseDia = _CLEF_BASE_DIA.get(sign)
    if baseDia is None:
        return False
    l1Dia = baseDia - 2 * (line - 1)
    visDia = octave * 7 + STEP_DIATONIC[step] - 7 * octShift - 7 * clefOct
    return visDia <= (l1Dia - 9) or visDia >= (l1Dia + 18)


def _crossesMetricUnit(posDiv: int, durDiv: int, unit: int) -> bool:
    return unit > 0 and posDiv % unit != 0 and (posDiv // unit) != ((posDiv + durDiv - 1) // unit)


def _isCompoundIllegalRest(posDiv: int, durDiv: int, divPerQ: int, beats: int, beatType: int) -> bool:
    subUnit = max(1, int(round((4.0 / float(beatType)) * divPerQ)))
    unit = 3 * subUnit
    if _crossesMetricUnit(posDiv, durDiv, unit):
        return True
    if durDiv < unit and (posDiv % unit) == subUnit and durDiv == 2 * subUnit:
        return True
    if beats == 12 and posDiv < 2 * unit < posDiv + durDiv:
        return True
    return posDiv % unit == 0 and durDiv > unit and durDiv % unit != 0


def _isSimpleIllegalRest(posDiv: int, durDiv: int, divPerQ: int, beats: int, beatType: int) -> bool:
    unit = max(1, int(round((4.0 / float(beatType)) * divPerQ)))
    if durDiv in (int(round(unit * 1.5)), int(round(unit * 0.75))):
        return True
    if beats == 4 and posDiv < 2 * unit < posDiv + durDiv:
        return True
    if _crossesMetricUnit(posDiv, durDiv, unit) or (durDiv < unit and _crossesMetricUnit(posDiv, durDiv, unit // 2)):
        return True
    return posDiv % unit == 0 and durDiv > unit and durDiv % unit != 0


def _isGouldIllegalRest(posDiv: int, durDiv: int, divPerQ: int, beats: int, beatType: int) -> bool:
    barDivs = max(1, int(round(beats * (4.0 / max(1, beatType)) * divPerQ)))
    if posDiv == 0 and durDiv == barDivs:
        return False
    if beatType in (8, 16) and beats >= 6 and beats % 3 == 0:
        return _isCompoundIllegalRest(posDiv, durDiv, divPerQ, beats, beatType)
    if beatType in (2, 4):
        return _isSimpleIllegalRest(posDiv, durDiv, divPerQ, beats, beatType)
    if beatType == 8:
        subUnit = max(1, int(round(0.5 * divPerQ)))
        return (durDiv > subUnit and _crossesMetricUnit(posDiv, durDiv, subUnit)) or durDiv > 3 * subUnit
    return False


def _canMergeRestPair(pos: int, dur: int, nPos: int, nDur: int, divPerQ: int, beats: int, beatType: int) -> bool:
    if pos + dur != nPos:
        return False
    comb = dur + nDur
    isCompound = beatType in (8, 16) and beats >= 6 and beats % 3 == 0
    unit = max(1, int(round(((12.0 if isCompound else 4.0) / max(1, beatType)) * divPerQ)))
    if ((beats == 3 and beatType in (2, 4)) or (beats == 9 and beatType == 8)) and comb == 2 * unit:
        return False
    if isCompound:
        subUnit = max(1, unit // 3)
        if comb not in (subUnit, 2 * subUnit, unit, 2 * unit):
            return False
    else:
        scaled24 = (comb * 24) / float(max(1, divPerQ))
        if abs(scaled24 - round(scaled24)) >= 1e-6 or int(round(scaled24)) not in _STD_REST_24:
            return False
    return not _isGouldIllegalRest(pos, comb, divPerQ, beats, beatType)


def _auditMeasureRests(buf: _MeasureBuf, mNum: int, st: ParseState, rep: ForensicGateReport) -> None:
    sixteenth = max(1, st.divPerQ // 4)
    for key, rList in buf.restsByVoice.items():
        rList.sort()
        aList = sorted(buf.attacksByVoice.get(key, []))
        for idx, (pos, dur) in enumerate(rList):
            if _isGouldIllegalRest(pos, dur, st.divPerQ, st.beats, st.beatType):
                rep.gouldIllegalRests += 1
                flagBar(st, mNum, f"E2:gould_rest@{pos}+{dur}", 2.0)
            adjShort = any(
                (aPos + aDur == pos or pos + dur == aPos) and aDur <= sixteenth for aPos, aDur in aList
            )
            inMultiRest = (
                (idx > 0 and rList[idx - 1][0] + rList[idx - 1][1] == pos)
                or (idx + 1 < len(rList) and pos + dur == rList[idx + 1][0])
            )
            if dur <= sixteenth and adjShort and not inMultiRest:
                rep.choppyMicroRests += 1
                flagBar(st, mNum, f"E2:choppy_rest@{pos}+{dur}", 1.5)
            if idx + 1 < len(rList) and _canMergeRestPair(pos, dur, rList[idx + 1][0], rList[idx + 1][1], st.divPerQ, st.beats, st.beatType):
                rep.adjacentUnconsolidatedRests += 1
                flagBar(st, mNum, f"E2:unconsolidated_rest@{pos}+{dur}+{rList[idx + 1][1]}", 1.5)


def _handleOctaveShift(
    osh: ET.Element, placement: str, dirStaff: int, mNum: int, curDiv: int, st: ParseState, rep: ForensicGateReport,
) -> None:
    oType = osh.attrib.get("type", "")
    if oType in ("down", "up"):
        shift = 1 if oType == "down" else -1
        st.octShiftByStaff[dirStaff] = shift
        st.octStartPos[dirStaff] = (mNum, curDiv)
        prev = st.octLastStop.get(dirStaff)
        if prev is not None and prev[2] == shift:
            barDivs = max(1, int(round(st.beats * (4.0 / max(1, st.beatType)) * st.divPerQ)))
            gapDivs = (mNum - prev[0]) * barDivs + (curDiv - prev[1])
            if 0 < gapDivs <= int(1.5 * st.divPerQ):
                rep.octaveFlickers += 1
                flagBar(st, mNum, f"E7:oct_flicker@{curDiv}", 2.0)
    elif oType == "stop":
        prevShift = st.octShiftByStaff.get(dirStaff, 0)
        if st.octStartPos.pop(dirStaff, None) == (mNum, curDiv):
            rep.phantomZeroDurOctShifts += 1
            flagBar(st, mNum, f"E7:phantom_0dur_oct@{curDiv}", 2.5)
        if prevShift == -1 and placement == "above":
            rep.octaveShiftPlacementErrors += 1
            flagBar(st, mNum, f"E7:8vb_stop_above@{curDiv}", 2.0)
        st.octShiftByStaff[dirStaff] = 0
        st.octLastStop[dirStaff] = (mNum, curDiv, prevShift)


def _auditWedgeAndDynOverlap(
    dt: ET.Element, dirStaff: int, mNum: int, effDiv: int, st: ParseState, rep: ForensicGateReport,
) -> None:
    wdg = dt.find("wedge")
    if wdg is not None:
        wType = wdg.attrib.get("type", "")
        num = wdg.attrib.get("number", "1")
        if wType in ("crescendo", "diminuendo"):
            st.activeWedges[(dirStaff, num)] = (mNum, effDiv, wdg.attrib.get("print-object") == "no")
        elif wType == "stop":
            st.activeWedges.pop((dirStaff, num), None)
    dyn = dt.find("dynamics")
    if dyn is not None and any(sStaff == dirStaff for sStaff, _ in st.activeWedges):
        rep.dynamicWedgeOverlaps += 1
        flagBar(st, mNum, f"E7:dyn_wedge_overlap@{effDiv}", 2.5)


def _auditDirectionType(
    dt: ET.Element, placement: str, dirStaff: int, offsetDiv: int, mNum: int, buf: _MeasureBuf, st: ParseState, rep: ForensicGateReport,
) -> None:
    words = dt.findtext("words")
    if words and words.strip():
        wl = words.strip().lower()
        st.barWords[mNum].append(wl)
        if any(k in wl for k in _REGIME_WORDS):
            st.barHasRegimeHeader[mNum] = True
    _auditWedgeAndDynOverlap(dt, dirStaff, mNum, buf.curDiv + offsetDiv, st, rep)
    dyn = dt.find("dynamics")
    if dyn is not None and buf.curDiv == 0:
        tags = [d.tag for d in dyn if d.tag in _DYN_RANK]
        (buf.hidDynAt0 if dyn.attrib.get("print-object") == "no" else buf.visDynAt0).extend(tags)
    ped = dt.find("pedal")
    if ped is not None:
        if offsetDiv < 0:
            rep.negativeOffsetPedals += 1
            flagBar(st, mNum, f"E7:neg_pedal@{buf.curDiv}({offsetDiv})", 1.5)
        buf.pedAtDiv[buf.curDiv + offsetDiv].append(ped.attrib.get("type", ""))
    osh = dt.find("octave-shift")
    if osh is not None:
        _handleOctaveShift(osh, placement, dirStaff, mNum, buf.curDiv, st, rep)


def _auditDirectionEl(ch: ET.Element, mNum: int, buf: _MeasureBuf, st: ParseState, rep: ForensicGateReport) -> None:
    dts = ch.findall("direction-type")
    snd = ch.find("sound")
    dirStaff = int(ch.findtext("staff") or "1")
    placement = (ch.attrib.get("placement") or "").lower()
    offsetDiv = int(round(float(ch.findtext("offset") or "0")))
    hasMetro = any(d.find("metronome") is not None for d in dts)
    if hasMetro:
        st.barHasRegimeHeader[mNum] = True
    if snd is not None and "tempo" in snd.attrib:
        bpm = float(snd.attrib["tempo"])
        st.curTempoBpm = bpm
        st.barBpmAll[mNum].append((buf.curDiv, bpm, hasMetro))
        st.barBpmStart.setdefault(mNum, bpm)
        st.barBpmEnd[mNum] = bpm
    for dt in dts:
        _auditDirectionType(dt, placement, dirStaff, offsetDiv, mNum, buf, st, rep)


def _processMeasureAttributes(ch: ET.Element, mNum: int, st: ParseState) -> None:
    if ch.findtext("divisions"):
        st.divPerQ = int(ch.findtext("divisions") or "24")
    tEl = ch.find("time")
    if tEl is not None:
        st.beats = int(tEl.findtext("beats") or str(st.beats))
        st.beatType = int(tEl.findtext("beat-type") or str(st.beatType))
    for kEl in ch.findall("key"):
        st.keyHistory.append((mNum, int(kEl.findtext("fifths") or "0")))
    for cl in ch.findall("clef"):
        sNum = int(cl.attrib.get("number", "1"))
        sign = cl.findtext("sign") or ("G" if sNum == 1 else "F")
        defaultLine = 2 if sign == "G" else (4 if sign == "F" else 3)
        line = int(cl.findtext("line") or str(defaultLine))
        octChg = int(cl.findtext("clef-octave-change") or "0")
        st.clefByStaff[sNum] = (sign, line, octChg)
        st.clefHistoryByStaff.setdefault(sNum, []).append((mNum, f"{sign}{line}:{octChg}"))


def _updateTupletState(nots: ET.Element | None, vKey: tuple[int, str], notePos: int, dur: int, isRest: bool, divPerQ: int, buf: _MeasureBuf) -> None:
    if nots is not None:
        for tp in nots.findall("tuplet"):
            if tp.attrib.get("type") == "start":
                buf.tupletOpen[vKey] = (notePos, [], False)
                if tp.attrib.get("show-number", "actual") != "none":
                    buf.visTupByBeat[notePos // max(1, divPerQ)][vKey[0]] = (tp.attrib.get("placement") or "").lower()
    if vKey in buf.tupletOpen:
        sPos, durs, hasRest = buf.tupletOpen[vKey]
        buf.tupletOpen[vKey] = (sPos, durs + ([] if isRest or dur <= 0 else [dur]), hasRest or isRest)
    if nots is not None:
        for tp in nots.findall("tuplet"):
            if tp.attrib.get("type") == "stop" and vKey in buf.tupletOpen:
                buf.tupletDone.append(buf.tupletOpen.pop(vKey))


def _updateSlurAndArp(nots: ET.Element | None, vKey: tuple[int, str], st: ParseState, rep: ForensicGateReport) -> tuple[bool, bool, bool]:
    if nots is None:
        return False, False, False
    hasArp = nots.find("arpeggiate") is not None
    if hasArp:
        rep.arpeggiateNoteheads += 1
    hasSlurStart = hasSlurStop = False
    for sl in nots.findall("slur"):
        sType = sl.attrib.get("type", "")
        if sType == "start":
            hasSlurStart = True
            st.slurOpenCount[vKey] += 1
        elif sType == "stop":
            hasSlurStop = True
            st.slurOpenCount[vKey] = max(0, st.slurOpenCount[vKey] - 1)
    return hasSlurStart, hasSlurStop, hasArp


def _tieFlags(ch: ET.Element) -> tuple[bool, bool]:
    types = {t.attrib.get("type", "") for t in ch.findall("tie")}
    return ("start" in types, "stop" in types)


def _recordPitchedAttack(
    pEl: ET.Element, mNum: int, stInt: int, voice: str, notePos: int, dur: int,
    isChord: bool, isGrace: bool, hasArp: bool, st: ParseState, rep: ForensicGateReport,
) -> None:
    step = pEl.findtext("step") or "C"
    alter = int(float(pEl.findtext("alter") or "0"))
    octv = int(pEl.findtext("octave") or "4")
    midi = (octv + 1) * 12 + STEP_PC[step] + alter
    rep.totalAttacks += 1
    defaultClef = ("G", 2, 0) if stInt == 1 else ("F", 4, 0)
    if _isFiveLedgerNote(step, octv, st.clefByStaff.get(stInt, defaultClef), st.octShiftByStaff.get(stInt, 0)):
        rep.ledger5PlusNotes += 1
        flagBar(st, mNum, f"E4a:ledger5({step}{octv})@{notePos}", 2.0)
    rec = AttackRec(mNum, stInt, voice, notePos, dur, st.divPerQ, midi, isChord, isGrace, hasArp)
    st.attacks.append(rec)
    st.barAttacks[mNum].append(rec)


def _auditPitchedNote(
    ch: ET.Element, nots: ET.Element | None, mNum: int, stInt: int, voice: str,
    notePos: int, dur: int, isChord: bool, isGrace: bool, buf: _MeasureBuf, st: ParseState, rep: ForensicGateReport,
) -> None:
    vKey = (stInt, voice)
    isTieStart, isTieStop = _tieFlags(ch)
    if nots is not None and nots.find("fermata") is not None:
        st.barHasFermata[mNum] = True
    hasSlurStart, hasSlurStop, hasArp = _updateSlurAndArp(nots, vKey, st, rep)
    if (isTieStart and hasSlurStart) or (isTieStop and hasSlurStop):
        rep.tieSlurCollisions += 1
        flagBar(st, mNum, f"E7:tie_slur_clash@{notePos}", 2.5)
    if not (isChord or isGrace) and dur > 0:
        buf.attacksByVoice[vKey].append((notePos, dur))
    st.barSoundingDivs[mNum].add(notePos)
    pEl = None if isTieStop else ch.find("pitch")
    if pEl is not None:
        _recordPitchedAttack(pEl, mNum, stInt, voice, notePos, dur, isChord, isGrace, hasArp, st, rep)


def _advanceCursor(buf: _MeasureBuf, voice: str, dur: int, st: ParseState) -> None:
    buf.vs[voice] += dur
    buf.lastOnsetDiv = buf.curDiv
    buf.curDiv += dur
    if buf.curDiv > buf.maxDiv:
        buf.barElapsedSec += ((buf.curDiv - buf.maxDiv) / float(st.divPerQ)) * (60.0 / max(1.0, st.curTempoBpm))
        buf.maxDiv = buf.curDiv


def _auditNoteEl(ch: ET.Element, mNum: int, buf: _MeasureBuf, st: ParseState, rep: ForensicGateReport) -> None:
    dur = int(ch.findtext("duration") or "0")
    isChord = ch.find("chord") is not None
    isGrace = ch.find("grace") is not None
    stInt = int(ch.findtext("staff") or "1")
    voice = ch.findtext("voice") or "1"
    if ch.find("cue") is None:
        buf.nonCueVoices.add(voice)
        buf.primaryByStaff.setdefault(stInt, voice)
    notePos = buf.lastOnsetDiv if isChord else buf.curDiv
    vKey = (stInt, voice)
    nots = ch.find("notations")
    isRest = ch.find("rest") is not None
    if not (isChord or isGrace):
        _advanceCursor(buf, voice, dur, st)
        _updateTupletState(nots, vKey, notePos, dur, isRest, st.divPerQ, buf)
    if isRest:
        if not isChord and dur > 0:
            buf.restsByVoice[vKey].append((notePos, dur))
        if st.slurOpenCount.get(vKey, 0) > 0:
            rep.floatingCrossRestSlurs += 1
            flagBar(st, mNum, f"E7:floating_slur@{notePos}", 2.0)
        return
    if isGrace:
        rep.graceNotes += 1
    _auditPitchedNote(ch, nots, mNum, stInt, voice, notePos, dur, isChord, isGrace, buf, st, rep)


def _finalizeMeasureChecks(
    mNum: int, buf: _MeasureBuf, st: ParseState, rep: ForensicGateReport, isImplicit: bool = False,
) -> list[tuple[int, int]]:
    expectedDivs = int(round(st.beats * (4.0 / st.beatType) * st.divPerQ))
    st.barExpectedDivs[mNum] = expectedDivs
    st.barDivPerQ[mNum] = st.divPerQ
    st.barBpmStart.setdefault(mNum, st.curTempoBpm)
    st.barBpmEnd.setdefault(mNum, st.curTempoBpm)
    primaryVoices = set(buf.primaryByStaff.values())
    for v, vTot in buf.vs.items():
        if v not in buf.nonCueVoices:
            continue
        shortErr = (not isImplicit) and (v in primaryVoices) and (vTot != expectedDivs)
        if shortErr or vTot > expectedDivs:
            rep.durErr += 1
            flagBar(st, mNum, f"E0:dur_err({v}:{vTot}!={expectedDivs})", 5.0)
    for acts in buf.pedAtDiv.values():
        if len(acts) >= 2:
            rep.stackedPedals += len(acts) - 1
            flagBar(st, mNum, "E7:stacked_pedal", 2.0)
    if buf.visDynAt0 and buf.hidDynAt0:
        rep.beat0HiddenVisInversions += 1
        flagBar(st, mNum, f"E5b:beat0_dyn_clash({buf.visDynAt0[0]}!={buf.hidDynAt0[0]})", 2.0)
    return _finalizeTupletsAndRests(mNum, buf, st, rep)


def _finalizeTupletsAndRests(mNum: int, buf: _MeasureBuf, st: ParseState, rep: ForensicGateReport) -> list[tuple[int, int]]:
    for bIdx, sp in buf.visTupByBeat.items():
        if 1 in sp and 2 in sp and not (sp[1] == "above" and sp[2] == "below"):
            rep.simultaneousTupletCollisions += 1
            flagBar(st, mNum, f"E7:tuplet_66_collision@b{bIdx}", 1.5)
    _auditMeasureRests(buf, mNum, st, rep)
    mixed: list[tuple[int, int]] = []
    for startPos, durs, hasRest in buf.tupletDone:
        if hasRest:
            rep.restInTuplets += 1
            flagBar(st, mNum, f"E1b:rest_in_tuplet@{startPos}", 3.0)
        isCadenzaJitter = len(durs) >= 8 and (max(durs) - min(durs)) <= 1
        if len(set(durs)) >= 2 and not isCadenzaJitter:
            rep.totalMixedTups += 1
            mixed.append((startPos, sum(durs)))
            flagBar(st, mNum, f"E1a:mixed_tuplet@{startPos}:{durs}", 1.5)
    return mixed


def _auditSingleMeasure(mEl: ET.Element, mNum: int, st: ParseState, rep: ForensicGateReport) -> list[tuple[int, int]]:
    buf = _MeasureBuf()
    st.barStartSec[mNum] = st.curTimeSec
    isImplicit = (mEl.attrib.get("implicit") or "").lower() == "yes"
    for ch in mEl:
        if ch.tag == "attributes":
            _processMeasureAttributes(ch, mNum, st)
        elif ch.tag == "backup":
            buf.curDiv -= int(ch.findtext("duration") or "0")
        elif ch.tag == "forward":
            fwdDur = int(ch.findtext("duration") or "0")
            buf.curDiv += fwdDur
            fVoice = ch.findtext("voice")
            if fVoice:
                buf.vs[fVoice] += fwdDur
        elif ch.tag == "sound" and "tempo" in ch.attrib:
            bpm = float(ch.attrib["tempo"])
            st.curTempoBpm = bpm
            st.barBpmAll[mNum].append((buf.curDiv, bpm, False))
            st.barBpmStart.setdefault(mNum, bpm)
            st.barBpmEnd[mNum] = bpm
        elif ch.tag == "direction":
            _auditDirectionEl(ch, mNum, buf, st, rep)
        elif ch.tag == "note":
            _auditNoteEl(ch, mNum, buf, st, rep)
    st.curTimeSec += buf.barElapsedSec
    st.barEndSec[mNum] = st.curTimeSec
    return _finalizeMeasureChecks(mNum, buf, st, rep, isImplicit=isImplicit)


def _isConsonantBrokenPair(p1: tuple[int, ...], p2: tuple[int, ...]) -> bool:
    if not p1 or not p2 or not set(p1).isdisjoint(p2):
        return False
    diffs = [abs(a - b) for a in p1 for b in p2]
    if min(diffs) < 3:
        return False
    return any(3 <= d <= 24 and (d % 12) in _CONSONANT_INTERVAL_PCS for d in diffs)


def _isUniformBeatRun(clusters: list[tuple[int, int, tuple[int, ...], bool]], sixteenth: int) -> bool:
    if len(clusters) < 4:
        return False
    if not all(clusters[i + 1][0] - clusters[i][0] == clusters[i][1] for i in range(len(clusters) - 1)):
        return False
    durs = [c[1] for c in clusters]
    if max(durs) - min(durs) <= 1:
        return True
    return all(len(c[2]) == 1 for c in clusters) and sum(d <= sixteenth for d in durs) >= 3


def _countBeatBrokenChordPairs(
    clusters: list[tuple[int, int, tuple[int, ...], bool]], sixteenth: int,
) -> int:
    if len(clusters) < 2 or _isUniformBeatRun(clusters, sixteenth):
        return 0
    hits = 0
    for i in range(len(clusters) - 1):
        posA, durA, pA, arpA = clusters[i]
        posB, durB, pB, arpB = clusters[i + 1]
        if not (arpA or arpB) and durA <= sixteenth and (posB - posA) == durA and durB >= durA:
            hits += int(_isConsonantBrokenPair(pA, pB))
    return hits


def _auditBrokenChordPairs(st: ParseState, rep: ForensicGateReport) -> None:
    byStream: dict[tuple[int, int, str], dict[int, list[AttackRec]]] = defaultdict(lambda: defaultdict(list))
    for att in st.attacks:
        if not att.isGrace and att.durDiv > 0:
            byStream[(att.bar, att.staff, att.voice)][att.posDiv].append(att)
    for (mNum, _, _), posMap in byStream.items():
        divQ = max(1, st.barDivPerQ.get(mNum, 24))
        sixteenth = max(1, divQ // 4)
        byBeat: dict[int, list[tuple[int, int, tuple[int, ...], bool]]] = defaultdict(list)
        for pos in sorted(posMap):
            grp = posMap[pos]
            byBeat[pos // divQ].append((
                pos,
                min(a.durDiv for a in grp),
                tuple(sorted({a.midi for a in grp})),
                any(a.hasArp for a in grp),
            ))
        for clusters in byBeat.values():
            rep.brokenChordPairs += _countBeatBrokenChordPairs(clusters, sixteenth)


def _mergePartState(agg: ParseState, partSt: ParseState) -> None:
    for mNum, flist in partSt.findings.items():
        agg.findings[mNum].extend(flist)
    for mNum, sc in partSt.scores.items():
        agg.scores[mNum] += sc
    for mNum, atts in partSt.barAttacks.items():
        agg.barAttacks[mNum].extend(atts)


def evaluateEngravingForensics(xmlPath: Path, rawNotes: list[NoteEvent] | None = None) -> ForensicGateReport:
    if not xmlPath.exists():
        raise FileNotFoundError(f"MusicXML not found: {xmlPath}")
    root = ET.parse(xmlPath).getroot()
    parts = root.findall("part")
    if not parts:
        raise ValueError(f"Missing <part> element in {xmlPath}")
    rep = ForensicGateReport(totalBars=max(len(p.findall("measure")) for p in parts))
    agg = ParseState()
    for pIdx, part in enumerate(parts):
        measures = part.findall("measure")
        st = ParseState()
        mixedByBar: dict[int, list[tuple[int, int]]] = {}
        for idx, mEl in enumerate(measures):
            mixed = _auditSingleMeasure(mEl, idx + 1, st, rep)
            if mixed:
                mixedByBar[idx + 1] = mixed
        rep.unclosedSlurs += sum(st.slurOpenCount.values())
        auditKeysAndClefs(st, rep)
        auditTemposAndOverflows(st, rep)
        auditSpikesAndEchoes(st, rep)
        _auditBrokenChordPairs(st, rep)
        if rawNotes and pIdx == 0:
            auditRawDependentGates(st, rep, mixedByBar, rawNotes)
        _mergePartState(agg, st)
    selectE8Targets(agg, rep)
    return rep
