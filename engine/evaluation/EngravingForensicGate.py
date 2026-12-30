"""Self-contained deterministic MusicXML structural integrity validator."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import Field

from engine.Schema import CamelModel

STEP_DIATONIC: dict[str, int] = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
_CLEF_BASE_DIA: dict[str, int] = {"G": 32, "F": 24, "C": 28}
_STD_REST_24 = frozenset({3, 6, 12, 24, 48, 96})


class ForensicGateReport(CamelModel):
    """Deterministic MusicXML engraving & structural integrity report."""

    totalBars: int = 0
    totalAttacks: int = 0
    durErr: int = 0
    unclosedSlurs: int = 0
    gouldIllegalRests: int = 0
    choppyMicroRests: int = 0
    adjacentUnconsolidatedRests: int = 0
    restInTuplets: int = 0
    totalMixedTups: int = 0
    ledger5PlusNotes: int = 0
    phantomZeroDurOctShifts: int = 0
    octaveShiftPlacementErrors: int = 0
    dynamicWedgeOverlaps: int = 0
    negativeOffsetPedals: int = 0
    stackedPedals: int = 0
    tieSlurCollisions: int = 0
    floatingCrossRestSlurs: int = 0
    spuriousKeyChanges: int = 0
    graceNotes: int = 0
    arpeggiateNoteheads: int = 0
    findingsByBar: dict[int, list[str]] = Field(default_factory=dict)


@dataclass
class _ParseState:
    divPerQ: int = 24
    beats: int = 4
    beatType: int = 4
    clefByStaff: dict[int, tuple[str, int, int]] = field(default_factory=lambda: {1: ("G", 2, 0), 2: ("F", 4, 0)})
    octShiftByStaff: dict[int, int] = field(default_factory=dict)
    octStartPos: dict[int, tuple[int, int]] = field(default_factory=dict)
    activeWedges: dict[tuple[int, str], tuple[int, int]] = field(default_factory=dict)
    slurOpenCount: dict[tuple[int, str], int] = field(default_factory=lambda: defaultdict(int))
    keyHistory: list[tuple[int, int]] = field(default_factory=list)
    findings: dict[int, list[str]] = field(default_factory=lambda: defaultdict(list))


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


def _isGouldIllegalRest(posDiv: int, durDiv: int, divPerQ: int, beats: int, beatType: int) -> bool:
    barDivs = max(1, int(round(beats * (4.0 / max(1, beatType)) * divPerQ)))
    if posDiv == 0 and durDiv == barDivs:
        return False
    if beatType in (8, 16) and beats >= 6 and beats % 3 == 0:
        subUnit = max(1, int(round((4.0 / float(beatType)) * divPerQ)))
        unit = 3 * subUnit
        if _crossesMetricUnit(posDiv, durDiv, unit):
            return True
        if durDiv < unit and (posDiv % unit) == subUnit and durDiv == 2 * subUnit:
            return True
        return posDiv % unit == 0 and durDiv > unit and durDiv % unit != 0
    if beatType in (2, 4):
        unit = max(1, int(round((4.0 / float(beatType)) * divPerQ)))
        if durDiv in (int(round(unit * 1.5)), int(round(unit * 0.75))):
            return True
        if beats == 4 and posDiv < 2 * unit < posDiv + durDiv:
            return True
        if _crossesMetricUnit(posDiv, durDiv, unit) or (durDiv < unit and _crossesMetricUnit(posDiv, durDiv, unit // 2)):
            return True
        return posDiv % unit == 0 and durDiv > unit and durDiv % unit != 0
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


def _auditDirection(ch: ET.Element, mNum: int, curDiv: int, pedAtDiv: dict[int, list[str]], st: _ParseState, rep: ForensicGateReport) -> None:
    dirStaff = int(ch.findtext("staff") or "1")
    placement = (ch.attrib.get("placement") or "").lower()
    offsetDiv = int(round(float(ch.findtext("offset") or "0")))
    for dt in ch.findall("direction-type"):
        wdg = dt.find("wedge")
        if wdg is not None:
            wType = wdg.attrib.get("type", "")
            num = wdg.attrib.get("number", "1")
            if wType in ("crescendo", "diminuendo"):
                st.activeWedges[(dirStaff, num)] = (mNum, curDiv + offsetDiv)
            elif wType == "stop":
                st.activeWedges.pop((dirStaff, num), None)
        if dt.find("dynamics") is not None and any(sStaff == dirStaff for sStaff, _ in st.activeWedges):
            rep.dynamicWedgeOverlaps += 1
            st.findings[mNum].append(f"dyn_wedge_overlap@{curDiv + offsetDiv}")
        ped = dt.find("pedal")
        if ped is not None:
            if offsetDiv < 0:
                rep.negativeOffsetPedals += 1
                st.findings[mNum].append(f"neg_pedal@{curDiv}({offsetDiv})")
            pedAtDiv[curDiv + offsetDiv].append(ped.attrib.get("type", ""))
        osh = dt.find("octave-shift")
        if osh is not None:
            oType = osh.attrib.get("type", "")
            if oType in ("down", "up"):
                st.octShiftByStaff[dirStaff] = 1 if oType == "down" else -1
                st.octStartPos[dirStaff] = (mNum, curDiv)
            elif oType == "stop":
                prevShift = st.octShiftByStaff.get(dirStaff, 0)
                if st.octStartPos.pop(dirStaff, None) == (mNum, curDiv):
                    rep.phantomZeroDurOctShifts += 1
                    st.findings[mNum].append(f"phantom_0dur_oct@{curDiv}")
                if prevShift == -1 and placement == "above":
                    rep.octaveShiftPlacementErrors += 1
                    st.findings[mNum].append(f"8vb_stop_above@{curDiv}")
                st.octShiftByStaff[dirStaff] = 0


def _auditMeasure(mEl: ET.Element, mNum: int, st: _ParseState, rep: ForensicGateReport) -> None:
    curDiv = 0
    lastOnsetDiv = 0
    vs: dict[str, int] = defaultdict(int)
    primaryByStaff: dict[int, str] = {}
    nonCueVoices: set[str] = set()
    restsByVoice: dict[tuple[int, str], list[tuple[int, int]]] = defaultdict(list)
    attacksByVoice: dict[tuple[int, str], list[tuple[int, int]]] = defaultdict(list)
    pedAtDiv: dict[int, list[str]] = defaultdict(list)
    tupletOpen: dict[tuple[int, str], tuple[int, list[int], bool]] = {}
    tupletDone: list[tuple[int, list[int], bool]] = []
    isImplicit = (mEl.attrib.get("implicit") or "").lower() == "yes"

    for ch in mEl:
        if ch.tag == "attributes":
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
                if sign == "G":
                    defaultLine = "2"
                elif sign == "F":
                    defaultLine = "4"
                else:
                    defaultLine = "3"
                line = int(cl.findtext("line") or defaultLine)
                st.clefByStaff[sNum] = (sign, line, int(cl.findtext("clef-octave-change") or "0"))
        elif ch.tag == "backup":
            curDiv -= int(ch.findtext("duration") or "0")
        elif ch.tag == "forward":
            fwdDur = int(ch.findtext("duration") or "0")
            curDiv += fwdDur
            if ch.findtext("voice"):
                vs[str(ch.findtext("voice"))] += fwdDur
        elif ch.tag == "direction":
            _auditDirection(ch, mNum, curDiv, pedAtDiv, st, rep)
        elif ch.tag == "note":
            dur = int(ch.findtext("duration") or "0")
            isChord = ch.find("chord") is not None
            isGrace = ch.find("grace") is not None
            isRest = ch.find("rest") is not None
            stInt = int(ch.findtext("staff") or "1")
            voice = ch.findtext("voice") or "1"
            if ch.find("cue") is None:
                nonCueVoices.add(voice)
                primaryByStaff.setdefault(stInt, voice)
            notePos = lastOnsetDiv if isChord else curDiv
            vKey = (stInt, voice)
            nots = ch.find("notations")
            if not (isChord or isGrace):
                vs[voice] += dur
                lastOnsetDiv = curDiv
                curDiv += dur
                if nots is not None:
                    for tp in nots.findall("tuplet"):
                        if tp.attrib.get("type") == "start":
                            tupletOpen[vKey] = (notePos, [], False)
                if vKey in tupletOpen:
                    sPos, durs, hasR = tupletOpen[vKey]
                    nextDurs = durs if (isRest or dur <= 0) else [*durs, dur]
                    tupletOpen[vKey] = (sPos, nextDurs, hasR or isRest)
                if nots is not None:
                    for tp in nots.findall("tuplet"):
                        if tp.attrib.get("type") == "stop" and vKey in tupletOpen:
                            tupletDone.append(tupletOpen.pop(vKey))
            if isRest:
                if not isChord and dur > 0:
                    restsByVoice[vKey].append((notePos, dur))
                if st.slurOpenCount.get(vKey, 0) > 0:
                    rep.floatingCrossRestSlurs += 1
                    st.findings[mNum].append(f"floating_slur@{notePos}")
                continue
            if isGrace:
                rep.graceNotes += 1
            ties = {t.attrib.get("type", "") for t in ch.findall("tie")}
            hasSlStart = False
            hasSlStop = False
            if nots is not None:
                if nots.find("arpeggiate") is not None:
                    rep.arpeggiateNoteheads += 1
                for sl in nots.findall("slur"):
                    if sl.attrib.get("type") == "start":
                        hasSlStart = True
                        st.slurOpenCount[vKey] += 1
                    elif sl.attrib.get("type") == "stop":
                        hasSlStop = True
                        st.slurOpenCount[vKey] = max(0, st.slurOpenCount[vKey] - 1)
            if ("start" in ties and hasSlStart) or ("stop" in ties and hasSlStop):
                rep.tieSlurCollisions += 1
                st.findings[mNum].append(f"tie_slur_clash@{notePos}")
            if not (isChord or isGrace) and dur > 0:
                attacksByVoice[vKey].append((notePos, dur))
            pEl = None if "stop" in ties else ch.find("pitch")
            if pEl is not None:
                rep.totalAttacks += 1
                step = pEl.findtext("step") or "C"
                octv = int(pEl.findtext("octave") or "4")
                defaultClef = ("G", 2, 0) if stInt == 1 else ("F", 4, 0)
                clefSpec = st.clefByStaff.get(stInt, defaultClef)
                octShift = st.octShiftByStaff.get(stInt, 0)
                if _isFiveLedgerNote(step, octv, clefSpec, octShift):
                    rep.ledger5PlusNotes += 1

    expectedDivs = int(round(st.beats * (4.0 / st.beatType) * st.divPerQ))
    primaryVoices = set(primaryByStaff.values())
    for v, vTot in vs.items():
        if v not in nonCueVoices:
            continue
        primaryMismatch = (not isImplicit) and (v in primaryVoices) and (vTot != expectedDivs)
        if primaryMismatch or vTot > expectedDivs:
            rep.durErr += 1
            st.findings[mNum].append(f"dur_err({v}:{vTot}!={expectedDivs})")
    for acts in pedAtDiv.values():
        if len(acts) >= 2:
            rep.stackedPedals += len(acts) - 1
            st.findings[mNum].append("stacked_pedal")
    sixteenth = max(1, st.divPerQ // 4)
    for key, rList in restsByVoice.items():
        rList.sort()
        aList = sorted(attacksByVoice.get(key, []))
        for idx, (pos, dur) in enumerate(rList):
            if _isGouldIllegalRest(pos, dur, st.divPerQ, st.beats, st.beatType):
                rep.gouldIllegalRests += 1
            adjShort = any((aP + aD == pos or pos + dur == aP) and aD <= sixteenth for aP, aD in aList)
            inMulti = (idx > 0 and rList[idx - 1][0] + rList[idx - 1][1] == pos) or (idx + 1 < len(rList) and pos + dur == rList[idx + 1][0])
            if dur <= sixteenth and adjShort and not inMulti:
                rep.choppyMicroRests += 1
            if idx + 1 < len(rList) and _canMergeRestPair(pos, dur, rList[idx + 1][0], rList[idx + 1][1], st.divPerQ, st.beats, st.beatType):
                rep.adjacentUnconsolidatedRests += 1
    for _, durs, hasR in tupletDone:
        if hasR:
            rep.restInTuplets += 1
        if len(set(durs)) >= 2 and not (len(durs) >= 8 and (max(durs) - min(durs)) <= 1):
            rep.totalMixedTups += 1


def evaluateEngravingForensics(xmlPath: Path) -> ForensicGateReport:
    """Validate structural MusicXML integrity (bar durations, slurs, rests, octaves, pedals, keys)."""
    if not xmlPath.exists():
        raise FileNotFoundError(f"MusicXML not found: {xmlPath}")
    root = ET.parse(xmlPath).getroot()
    parts = root.findall("part")
    if not parts:
        raise ValueError(f"Missing <part> element in {xmlPath}")
    rep = ForensicGateReport(totalBars=max(len(p.findall("measure")) for p in parts))
    allFindings: dict[int, list[str]] = defaultdict(list)
    for part in parts:
        st = _ParseState()
        for idx, mEl in enumerate(part.findall("measure")):
            _auditMeasure(mEl, idx + 1, st, rep)
        rep.unclosedSlurs += sum(st.slurOpenCount.values())
        for kIdx in range(1, len(st.keyHistory)):
            if st.keyHistory[kIdx][0] - st.keyHistory[kIdx - 1][0] < 4:
                rep.spuriousKeyChanges += 1
        for mNum, fl in st.findings.items():
            allFindings[mNum].extend(fl)
    rep.findingsByBar = dict(allFindings)
    return rep
