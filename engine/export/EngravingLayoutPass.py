from __future__ import annotations

import xml.etree.ElementTree as ET

from engine.export.DurationDecomposer import _MeasureEvent
from engine.Schema import CandidateNoteGraph, InstrumentSpec

_PEDAL_PAIR_REDUCE: dict[tuple[str, str], str | None] = {
    ("start", "stop"): None, ("change", "stop"): "stop", ("stop", "start"): "change",
    ("start", "change"): "start", ("change", "change"): "change", ("start", "start"): "start",
    ("stop", "stop"): "stop", ("stop", "change"): "change", ("change", "start"): "change",
}
_ARTICULATION_PRIORITY: dict[str, int] = {"strong_accent": 5, "accent": 4, "staccatissimo": 3, "staccato": 2, "tenuto": 1}
_MIN_PERSISTENT_KEY_BARS: int = 8
_SIMILE_ACTIVATE_RUN: int = 4


def estimateChromaticTension(graph: CandidateNoteGraph) -> float:
    if not graph.barLocalKeys or len(graph.barLocalKeys) < 4:
        return 0.0
    ordered = [graph.barLocalKeys[k][0] for k in sorted(graph.barLocalKeys)]
    switches = sum(1 for i in range(1, len(ordered)) if ordered[i] != ordered[i - 1])
    return min(1.0, switches / max(1.0, float(len(ordered) - 1)))


def _countActiveMatches(
    seq: list[tuple[int, str]],
    startIdx: int,
    endIdx: int,
    candFifths: int,
    activeMeasures: set[int] | None,
) -> int:
    if activeMeasures is None:
        return sum(1 for k in range(startIdx, endIdx) if seq[k][0] == candFifths)
    return sum(1 for k in range(startIdx, endIdx) if seq[k][0] == candFifths and (k + 1) in activeMeasures)


def _extendedKeyRunEnd(
    seq: list[tuple[int, str]], mIdx: int, totalMeasures: int, candFifths: int, curFifths: int, globalFifths: int,
    activeMeasures: set[int] | None = None,
) -> tuple[int, int]:
    runEnd = mIdx + 1
    while runEnd < totalMeasures and seq[runEnd][0] == candFifths:
        runEnd += 1
    candCnt = _countActiveMatches(seq, mIdx, runEnd, candFifths, activeMeasures)
    if abs(candFifths - curFifths) < 2 and candFifths != globalFifths:
        return runEnd, candCnt
    pos = runEnd
    maxGap = 3 if abs(candFifths - curFifths) >= 3 else 2
    while pos < totalMeasures:
        gapEnd = pos
        while gapEnd < totalMeasures and (gapEnd - pos) < maxGap and seq[gapEnd][0] != candFifths:
            if seq[gapEnd][0] == curFifths and (gapEnd - pos) >= 1:
                break
            gapEnd += 1
        if gapEnd >= totalMeasures or seq[gapEnd][0] != candFifths:
            break
        nxtEnd = gapEnd + 1
        while nxtEnd < totalMeasures and seq[nxtEnd][0] == candFifths:
            nxtEnd += 1
        addCnt = _countActiveMatches(seq, gapEnd, nxtEnd, candFifths, activeMeasures)
        totalActive = (
            (nxtEnd - mIdx)
            if activeMeasures is None
            else sum(1 for k in range(mIdx, nxtEnd) if (k + 1) in activeMeasures)
        )
        if (candCnt + addCnt) < int(0.70 * float(max(1, totalActive))):
            break
        candCnt += addCnt
        runEnd = nxtEnd
        pos = nxtEnd
    return runEnd, candCnt


def computePrintedKeyChanges(
    barLocalKeys: dict[int, tuple[int, str]], totalMeasures: int, globalKey: tuple[int, str],
    ctEff: float = 0.0,
    activeMeasures: set[int] | None = None,
) -> dict[int, tuple[int, str]]:
    if totalMeasures <= 0:
        return {}
    seq: list[tuple[int, str]] = []
    curLocal = barLocalKeys.get(1, globalKey)
    for m in range(1, totalMeasures + 1):
        if m in barLocalKeys:
            curLocal = barLocalKeys[m]
        seq.append(curLocal)
    if totalMeasures < _MIN_PERSISTENT_KEY_BARS:
        minRun = 1
        effActive: set[int] | None = None
    else:
        clampedCt = max(0.0, min(1.0, float(ctEff)))
        minRun = max(_MIN_PERSISTENT_KEY_BARS, int(round(8.0 + 4.0 * clampedCt)))
        effActive = activeMeasures
    startKey = globalKey
    if seq[0][0] != globalKey[0]:
        openEnd, openCnt = _extendedKeyRunEnd(
            seq, 0, totalMeasures, seq[0][0], globalKey[0], globalKey[0], activeMeasures=effActive,
        )
        if openCnt >= minRun or openEnd >= totalMeasures:
            startKey = seq[0]
    printed: dict[int, tuple[int, str]] = {1: startKey}
    curFifths = startKey[0]
    mIdx = 1
    while mIdx < totalMeasures:
        candFifths, candMode = seq[mIdx]
        if candFifths == curFifths:
            mIdx += 1
            continue
        runEnd, candCnt = _extendedKeyRunEnd(
            seq, mIdx, totalMeasures, candFifths, curFifths, globalKey[0], activeMeasures=effActive,
        )
        dFifths = abs(candFifths - curFifths)
        isTransient = totalMeasures >= _MIN_PERSISTENT_KEY_BARS and candFifths != globalKey[0] and runEnd < totalMeasures
        if isTransient and dFifths == 1:
            reqRun = max(minRun, 24)
        elif isTransient and dFifths >= 4:
            reqRun = max(minRun, minRun + 2 * (dFifths - 2))
        elif isTransient and dFifths >= 2:
            reqRun = max(minRun, 12)
        else:
            reqRun = minRun
        if candCnt >= reqRun:
            printed[mIdx + 1] = (candFifths, candMode)
            curFifths = candFifths
        mIdx = runEnd
    return printed


def _barTupletBeatFamily(evts: list[_MeasureEvent], divisions: int) -> dict[int, int]:
    """Map beat index -> tuplet subdivision unit (4 for sextuplet 6:4, 8 for triplet 3:2)."""
    fam: dict[int, int] = {}
    divSafe = max(1, divisions)
    for e in evts:
        s0 = int(e[0])
        e0 = int(e[1])
        d0 = e0 - s0
        if (s0 % 3 != 0) or (e0 % 3 != 0) or (d0 % 3 != 0):
            bIdx = s0 // divSafe
            unit = 4 if ((s0 % 8 == 4) or (d0 % 8 == 4)) else 8
            fam[bIdx] = 4 if (fam.get(bIdx) == 4 or unit == 4) else 8
    return fam


def planSharedTupletBeats(
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]], totalMeasures: int, divisions: int,
) -> dict[int, set[int]]:
    shared: dict[int, set[int]] = {}
    for mIdx in range(totalMeasures):
        rhEvts = [e for v in (1, 2, 3, 4) for e in buckets.get(("piano_rh", v, mIdx), ())]
        lhEvts = [e for v in (1, 2, 3, 4) for e in buckets.get(("piano_lh", v, mIdx), ())]
        if rhEvts and lhEvts:
            rhFam = _barTupletBeatFamily(rhEvts, divisions)
            lhFam = _barTupletBeatFamily(lhEvts, divisions)
            both = {b for b, u in rhFam.items() if lhFam.get(b) == u}
            if both:
                shared[mIdx] = both
    return shared


def resolveTokenTupletStyle(
    staffNum: int | None,
    divisions: int,
    sharedTupletBeats: set[int],
    simileState: list[object] | None,
    isRest: bool,
    isTrip: bool,
    tMark: str | None,
    tokPosDiv: int,
    tokBeams: list[tuple[int, str]],
    tAct: int,
    tNor: int,
) -> tuple[str | None, str | None]:
    if not isTrip or tMark != "start":
        if simileState is not None and not isRest and not isTrip:
            simileState[0] = (1, 1)
            simileState[1] = 0
        return None, None
    isShared = staffNum in (1, 2) and (tokPosDiv // max(1, divisions)) in sharedTupletBeats
    placement = ("above" if staffNum == 1 else "below") if isShared else None
    showNumber: str | None = "none" if (isShared and staffNum == 2 and bool(tokBeams)) else None
    if simileState is not None:
        isBeamed = bool(tokBeams)
        ratio = (int(tAct), int(tNor))
        prevRatio = simileState[0]
        runCount = int(simileState[1])  # type: ignore[arg-type]
        if isBeamed and ratio == prevRatio and ratio != (1, 1):
            runCount += 1
            simileState[1] = runCount
            if runCount >= _SIMILE_ACTIVATE_RUN:
                showNumber = "none"
        else:
            simileState[0] = ratio
            simileState[1] = 1 if isBeamed else 0
    return placement, showNumber


def _rawBarClefTarget(curClef: tuple[str, str], evts: list[_MeasureEvent], isRh: bool) -> tuple[str, str]:
    if not evts:
        return curClef
    p = sorted(int(e[2]) for e in evts)
    minP = p[0]
    maxP = p[-1]
    medP = p[len(p) // 2]
    if isRh:
        if curClef == ("G", "2") and len(p) >= 4 and maxP <= 62 and minP <= 50 and medP <= 55:
            return ("F", "4")
        if curClef != ("G", "2") and (maxP >= 65 or minP >= 54):
            return ("G", "2")
    else:
        if curClef == ("F", "4") and len(p) >= 3 and minP >= 56 and medP >= 64 and maxP >= 68:
            return ("G", "2")
        if curClef != ("F", "4") and (minP <= 52 or medP <= 57):
            return ("F", "4")
    return curClef


def _planSingleStaffBarClefs(evtsByBar: list[list[_MeasureEvent]], initClef: tuple[str, str], isRh: bool) -> dict[int, tuple[str, str]]:
    total = len(evtsByBar)
    out: dict[int, tuple[str, str]] = {}
    cur = initClef
    for mIdx in range(total):
        evts = evtsByBar[mIdx]
        nxt = _rawBarClefTarget(cur, evts, isRh)
        if nxt != cur and (mIdx + 1) < total:
            pitches = [int(e[2]) for e in evts]
            if nxt == ("F", "4"):
                deep = min(pitches) <= (50 if isRh else 45)
            else:
                deep = max(pitches) >= (72 if isRh else 74)
            if (not deep) and _rawBarClefTarget(nxt, evtsByBar[mIdx + 1], isRh) == cur:
                nxt = cur
        out[mIdx] = nxt
        cur = nxt
    return out


def planGrandStaffBarClefs(
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]], totalMeasures: int,
) -> tuple[dict[int, tuple[str, str]], dict[int, tuple[str, str]]]:
    rhByBar = [[e for v in (1, 2, 3, 4) for e in buckets.get(("piano_rh", v, m), ())] for m in range(totalMeasures)]
    lhByBar = [[e for v in (1, 2, 3, 4) for e in buckets.get(("piano_lh", v, m), ())] for m in range(totalMeasures)]
    return _planSingleStaffBarClefs(rhByBar, ("G", "2"), isRh=True), _planSingleStaffBarClefs(lhByBar, ("F", "4"), isRh=False)


def _midMeasureClefCandidate(
    cur: tuple[str, str],
    ps: list[int],
    nxtPs: list[int],
    allowTenor: bool,
) -> tuple[str, str] | None:
    lo = min(ps)
    hi = max(ps)
    hiLook = max(hi, max(nxtPs)) if nxtPs else hi
    if not allowTenor:
        if cur == ("G", "2") and hi <= 62 and lo <= 52:
            return ("F", "4")
        if cur == ("F", "4") and lo >= 56 and hi >= 68:
            return ("G", "2")
        return None
    if cur == ("F", "4"):
        if lo >= 62 and hiLook >= 72:
            return ("G", "2")
        if lo >= 55 and hi >= 65:
            return ("C", "4")
    elif cur == ("C", "4"):
        if lo >= 62 and hiLook >= 74:
            return ("G", "2")
        if hi <= 53 and lo <= 45:
            return ("F", "4")
    else:
        if hi <= 53 and lo <= 45:
            return ("F", "4")
        if hi <= 64 and lo <= 55:
            return ("C", "4")
    return None


def _midMeasureClefConfirms(
    cand: tuple[str, str],
    nxtPs: list[int],
    isLastBeat: bool,
    nextBarClef: tuple[str, str] | None,
    allowTenor: bool,
) -> bool:
    if isLastBeat:
        return nextBarClef == cand
    if not nxtPs:
        return False
    if cand == ("F", "4"):
        return max(nxtPs) <= (55 if allowTenor else 62)
    if cand == ("C", "4"):
        return min(nxtPs) >= 52 and max(nxtPs) <= 73
    return min(nxtPs) >= 60 or ((not allowTenor) and min(nxtPs) >= 55 and max(nxtPs) >= 67)


def planMidMeasureClefs(
    evts: list, startClef: tuple[str, str], measureDivs: int, divisions: int,
    nextBarClef: tuple[str, str] | None = None,
    allowTenor: bool = False,
) -> dict[int, tuple[str, str]]:
    if not evts or divisions <= 0 or measureDivs < 2 * divisions:
        return {}
    nBeats = measureDivs // divisions
    byBeat: dict[int, list[int]] = {}
    for e in evts:
        sDiv = int(e[0])
        eDiv = max(sDiv + 1, int(e[1]))
        bStart = max(0, min(nBeats - 1, sDiv // divisions))
        bEnd = max(bStart, min(nBeats - 1, (eDiv - 1) // divisions))
        pitchVal = int(e[2])
        for bIdx in range(bStart, bEnd + 1):
            byBeat.setdefault(bIdx, []).append(pitchVal)
    planned: dict[int, tuple[str, str]] = {}
    cur = startClef
    seenClefs: set[tuple[str, str]] = {startClef}
    for b in range(1, nBeats):
        ps = byBeat.get(b, [])
        if not ps:
            continue
        nxtPs = byBeat.get(b + 1, [])
        isLastBeat = (b + 1) == nBeats
        cand = _midMeasureClefCandidate(cur, ps, nxtPs, allowTenor=allowTenor)
        if cand is None:
            continue
        isPianoReturn = (
            (not allowTenor)
            and cand == startClef
            and len(planned) == 1
            and (
                (cand == ("F", "4") and min(ps) <= 50)
                or (cand == ("G", "2") and max(ps) >= 72)
            )
        )
        if cand in seenClefs and not isPianoReturn:
            continue
        hasLaterBassPlunge = cand == ("G", "2") and any(
            p <= 45 for rb in range(b + 1, nBeats) for p in byBeat.get(rb, ())
        )
        canRecoverLaterPlunge = (
            (not allowTenor)
            and startClef == ("F", "4")
            and nextBarClef == ("F", "4")
            and (b + 1) < nBeats
            and not any(p <= 45 for p in nxtPs)
        )
        if (not hasLaterBassPlunge or canRecoverLaterPlunge) and _midMeasureClefConfirms(
            cand, nxtPs, isLastBeat, nextBarClef, allowTenor=allowTenor
        ):
            planned[b * divisions] = cand
            cur = cand
            seenClefs.add(cand)
    return planned


def resolveChordArticulation(chordGroup: list[_MeasureEvent]) -> str:
    best = "none"
    bestPrio = 0
    for ev in chordGroup:
        art = str(ev[6])
        prio = _ARTICULATION_PRIORITY.get(art, 0)
        if prio > bestPrio:
            best = art
            bestPrio = prio
    return best


def reducePedalActionsAtDiv(actions: list[str]) -> list[str]:
    cur: str | None = None
    for act in actions:
        cur = act if cur is None else _PEDAL_PAIR_REDUCE.get((cur, act), act)
    return [cur] if cur is not None else []


def emitMidBarClefsUpTo(
    measureEl: ET.Element,
    staffNum: int | None,
    midBarClefs: dict[int, tuple[str, str]],
    usedMidClefs: set[int],
    posDiv: int,
) -> None:
    for d in sorted(midBarClefs):
        if d <= posDiv and d not in usedMidClefs:
            sign, line = midBarClefs[d]
            attr = ET.SubElement(measureEl, "attributes")
            clef = ET.SubElement(attr, "clef", number=str(staffNum)) if staffNum is not None else ET.SubElement(attr, "clef")
            ET.SubElement(clef, "sign").text = sign
            ET.SubElement(clef, "line").text = line
            usedMidClefs.add(d)


def appendScoreDefaults(scoreEl: ET.Element, isGrandStaff: bool = True) -> None:
    defaults = ET.SubElement(scoreEl, "defaults")
    scaling = ET.SubElement(defaults, "scaling")
    ET.SubElement(scaling, "millimeters").text = "7.0556"
    ET.SubElement(scaling, "tenths").text = "40"
    sysLayout = ET.SubElement(defaults, "system-layout")
    ET.SubElement(sysLayout, "system-distance").text = "115"
    ET.SubElement(sysLayout, "top-system-distance").text = "90"
    ET.SubElement(ET.SubElement(defaults, "staff-layout"), "staff-distance").text = "85" if isGrandStaff else "70"


def _mergeActiveDivSpans(evts: list[_MeasureEvent], measureDivs: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s, e in sorted((max(0, int(x[0])), min(measureDivs, int(x[1]))) for x in evts if int(x[1]) > int(x[0])):
        if s >= e:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def computeSecondaryActiveDivs(secondaryEvtsList: list[list[_MeasureEvent]], measureDivs: int) -> list[tuple[int, int]]:
    secAll = [e for seq in secondaryEvtsList for e in seq] if secondaryEvtsList else []
    return _mergeActiveDivSpans(secAll, measureDivs) if secAll else []


def isRestCoveredBySecondary(tokStartDiv: int, tokDurDivs: int, secActiveSpans: list[tuple[int, int]] | None) -> bool:
    if not secActiveSpans or tokDurDivs <= 0:
        return False
    tokEnd = tokStartDiv + tokDurDivs
    return any(lo <= tokStartDiv and tokEnd <= hi for lo, hi in secActiveSpans)


def computeMultiVoiceOverlapDivs(
    primaryEvts: list[_MeasureEvent], secondaryEvtsList: list[list[_MeasureEvent]], measureDivs: int,
) -> list[tuple[int, int]]:
    secAll = [e for seq in secondaryEvtsList for e in seq] if (primaryEvts and secondaryEvtsList) else []
    if not secAll:
        return []
    pSpans = _mergeActiveDivSpans(primaryEvts, measureDivs)
    sSpans = _mergeActiveDivSpans(secAll, measureDivs)
    overlaps: list[tuple[int, int]] = []
    i = 0
    j = 0
    while i < len(pSpans) and j < len(sSpans):
        lo = max(pSpans[i][0], sSpans[j][0])
        hi = min(pSpans[i][1], sSpans[j][1])
        if lo < hi:
            overlaps.append((lo, hi))
        if pSpans[i][1] < sSpans[j][1]:
            i += 1
        else:
            j += 1
    return overlaps


def resolveChunkSlurFlags(
    slurStartFlag: bool, slurStopFlag: bool, isLast: bool, isLead: bool,
    nChunks: int, tsStart: bool, tsStop: bool,
) -> tuple[bool, bool]:
    if not isLead:
        return False, False
    slStart = slurStartFlag and isLast and (not tsStart)
    slStop = slurStopFlag and isLast and (not (tsStop and nChunks == 1 and tsStart))
    return slStart, slStop


def syncChunkSlurState(slurState: list[bool] | None, slStart: bool, slStop: bool, plan: list[tuple], nEmitted: int) -> None:
    if slurState is None or nEmitted <= 0:
        return
    tail = plan[-nEmitted:]
    emStart = any(bool(tok[9] and tok[9][0][5]) for tok in tail)
    emStop = any(bool(tok[9] and tok[9][0][6]) for tok in tail)
    if slStart and not emStart:
        slurState[0] = False
    elif slStop and not emStop:
        slurState[0] = True


def resolveMultiVoiceStemAndSlur(
    tokStartDiv: int, tokDurDivs: int, isSecondaryVoice: bool, overlapIntervals: list[tuple[int, int]] | None,
) -> tuple[str | None, str | None]:
    if overlapIntervals and any(tokStartDiv < hi and (tokStartDiv + tokDurDivs) > lo for lo, hi in overlapIntervals):
        return ("down", "below") if isSecondaryVoice else ("up", "above")
    return None, None


def isCelloInstrument(inst: InstrumentSpec) -> bool:
    low = f"{inst.id} {inst.name}".lower()
    return "cello" in low or int(inst.midiProgram) == 43


def _isTenorBassInstrument(inst: InstrumentSpec) -> bool:
    if inst.clefSign != "F":
        return False
    low = f"{inst.id} {inst.name}".lower()
    return "bassoon" in low or "trombone" in low or int(inst.midiProgram) in (58, 71)


def _isViolaInstrument(inst: InstrumentSpec) -> bool:
    if inst.clefSign != "C":
        return False
    low = f"{inst.id} {inst.name}".lower()
    return "viola" in low or int(inst.midiProgram) == 42


def _rawCelloBarClefTarget(cur: tuple[str, str], pitches: list[int]) -> tuple[str, str]:
    if not pitches:
        return cur
    minP = pitches[0]
    maxP = pitches[-1]
    p25 = pitches[len(pitches) // 4]
    medP = pitches[len(pitches) // 2]
    p75 = pitches[(3 * len(pitches)) // 4]
    hasExtremeBass = minP <= 43
    hasHeavyBass = (p25 <= 45 or hasExtremeBass) and medP <= 66
    wantTreble = (not hasHeavyBass) and (not hasExtremeBass) and (
        (minP >= 62 and medP >= 70 and maxP >= 74) or (maxP >= 74 and p75 >= 69 and medP >= 65)
    )
    wantBass = hasHeavyBass or (minP <= 48 and medP <= 54) or (maxP <= 56 and medP <= 52)
    wantTenor = (not hasHeavyBass) and (
        (minP >= 53 and medP >= 60 and maxP >= 65)
        or (maxP >= 69 and p75 >= 64 and medP >= 58)
        or (hasExtremeBass and maxP >= 72)
    )
    if cur == ("F", "4"):
        if wantTreble:
            return ("G", "2")
        if wantTenor:
            return ("C", "4")
    elif cur == ("C", "4"):
        if wantTreble:
            return ("G", "2")
        if wantBass:
            return ("F", "4")
    else:
        if wantBass:
            return ("F", "4")
        if (hasExtremeBass and maxP < 81) or (maxP <= 68 and medP <= 62):
            return ("C", "4")
    return cur


def planCelloBarClefs(
    buckets: dict[tuple[str, int, int], list], instId: str, totalMeasures: int,
) -> dict[int, tuple[str, str]]:
    """Idiomatic cello clef switching: Bass (F4) -> Tenor (C4) -> Treble (G2) with 1-bar anti-flicker."""
    byBar = [
        sorted(int(e[2]) for v in (1, 2, 3, 4) for e in buckets.get((instId, v, mIdx), ()))
        for mIdx in range(totalMeasures)
    ]
    out: dict[int, tuple[str, str]] = {}
    cur: tuple[str, str] = ("F", "4")
    for mIdx in range(totalMeasures):
        pitches = byBar[mIdx]
        nxt = _rawCelloBarClefTarget(cur, pitches)
        if nxt != cur and (mIdx + 1) < totalMeasures and pitches:
            urgent = (
                (cur == ("G", "2") and pitches[0] <= 48 and pitches[-1] < 81)
                or (cur == ("F", "4") and pitches[-1] >= 72)
                or (cur == ("C", "4") and (pitches[-1] >= 77 or pitches[0] <= 43))
            )
            if (not urgent) and _rawCelloBarClefTarget(nxt, byBar[mIdx + 1]) == cur:
                nxt = cur
        out[mIdx] = nxt
        cur = nxt
    return out


def _planTwoClefBarSwitches(
    buckets: dict[tuple[str, int, int], list],
    instId: str,
    totalMeasures: int,
    lowClef: tuple[str, str],
    highClef: tuple[str, str],
    upMinP: int,
    upMedP: int,
    upMaxP: int,
    downMinP: int,
    downMedP: int,
    downMaxP: int,
) -> dict[int, tuple[str, str]]:
    out: dict[int, tuple[str, str]] = {}
    cur = lowClef
    for mIdx in range(totalMeasures):
        pitches = sorted(int(e[2]) for v in (1, 2, 3, 4) for e in buckets.get((instId, v, mIdx), ()))
        if not pitches:
            out[mIdx] = cur
            continue
        minP = pitches[0]
        maxP = pitches[-1]
        medP = pitches[len(pitches) // 2]
        if cur == lowClef:
            if minP >= upMinP and medP >= upMedP and maxP >= upMaxP:
                cur = highClef
        elif minP <= downMinP or (medP <= downMedP and maxP <= downMaxP):
            cur = lowClef
        out[mIdx] = cur
    return out


def planDynamicPartBarClefs(
    buckets: dict[tuple[str, int, int], list],
    inst: InstrumentSpec,
    totalMeasures: int,
) -> dict[int, tuple[str, str]]:
    """Plan idiomatic bar clefs for multi-clef orchestral parts (Cello, Bassoon/Trombone, Viola)."""
    if isCelloInstrument(inst):
        return planCelloBarClefs(buckets, inst.id, totalMeasures)
    if _isTenorBassInstrument(inst):
        return _planTwoClefBarSwitches(
            buckets, inst.id, totalMeasures, ("F", "4"), ("C", "4"),
            upMinP=55, upMedP=62, upMaxP=67, downMinP=48, downMedP=55, downMaxP=58,
        )
    if _isViolaInstrument(inst):
        return _planTwoClefBarSwitches(
            buckets, inst.id, totalMeasures, ("C", "3"), ("G", "2"),
            upMinP=64, upMedP=72, upMaxP=76, downMinP=57, downMedP=64, downMaxP=70,
        )
    return {}
