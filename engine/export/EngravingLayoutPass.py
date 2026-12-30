from __future__ import annotations

import xml.etree.ElementTree as ET

from engine.coupled.DomainFusionContract import computeDnaTrustWeight
from engine.export.DurationDecomposer import _MeasureEvent
from engine.export.MscxLayoutPatcher import (  # noqa: F401
    _applyMsczEntryPatches, _copyZipInfoDet, _extractXmlTupletMeta,
    _patchMscxHairpinDynamics, _patchMscxTuplets, _patchStyleTag, patchMsczLayoutStyle,
)
from engine.Schema import CandidateNoteGraph

_PEDAL_PAIR_REDUCE: dict[tuple[str, str], str | None] = {
    ("start", "stop"): None, ("change", "stop"): "stop", ("stop", "start"): "change",
    ("start", "change"): "start", ("change", "change"): "change", ("start", "start"): "start",
    ("stop", "stop"): "stop", ("stop", "change"): "change", ("change", "start"): "change",
}
_ARTICULATION_PRIORITY: dict[str, int] = {"accent": 4, "staccatissimo": 3, "staccato": 2, "tenuto": 1}
_SIMILE_ACTIVATE_RUN: int = 6
_MIN_PERSISTENT_KEY_BARS: int = 8
_OOD_ALPHA_FLOOR: float = 0.15


def _dnaEffectiveChromaticTolerance(softDnaSummary: object | None, totalMeasures: int = 16) -> float:
    if softDnaSummary is None:
        return 0.0
    alphaBar = float(getattr(softDnaSummary, "alphaBar", 0.0) or 0.0)
    w3 = computeDnaTrustWeight(alphaBar, nBars=max(1, int(totalMeasures)))
    if w3 <= 0.0:
        return 0.0
    rawCt = float(getattr(softDnaSummary, "chromaticTolerance", 0.35) or 0.35)
    return round(min(1.0, max(0.0, 0.35 + w3 * (rawCt - 0.35))), 4)


def _requiredKeyRunBars(
    candFifths: int, curFifths: int, globalFifths: int, runEnd: int, totalMeasures: int, minRun: int, dnaCt: float,
) -> int:
    dFifths = abs(candFifths - curFifths)
    if dnaCt >= 0.45 and dFifths == 1 and candFifths != globalFifths and runEnd < totalMeasures:
        return min(16, max(minRun, int(round(10.0 + 10.0 * dnaCt))))
    if dFifths >= 4 and candFifths != globalFifths and runEnd < totalMeasures:
        return max(minRun, minRun + 2 * (dFifths - 2))
    return minRun


def estimateChromaticTension(graph: CandidateNoteGraph) -> float:
    if not graph.barLocalKeys or len(graph.barLocalKeys) < 4:
        return 0.0
    ordered = [graph.barLocalKeys[k][0] for k in sorted(graph.barLocalKeys)]
    switches = sum(1 for i in range(1, len(ordered)) if ordered[i] != ordered[i - 1])
    return min(1.0, switches / max(1.0, float(len(ordered) - 1)))


def _scanKeyGapEnd(
    seq: list[tuple[int, str]], pos: int, totalMeasures: int, candFifths: int, curFifths: int, maxGap: int,
) -> int:
    gapEnd = pos
    while gapEnd < totalMeasures and (gapEnd - pos) < maxGap and seq[gapEnd][0] != candFifths:
        if seq[gapEnd][0] == curFifths and (gapEnd - pos) >= 1:
            break
        gapEnd += 1
    return gapEnd


def _extendedKeyRunEnd(
    seq: list[tuple[int, str]], mIdx: int, totalMeasures: int, candFifths: int, curFifths: int, globalFifths: int,
) -> tuple[int, int]:
    runEnd = mIdx + 1
    while runEnd < totalMeasures and seq[runEnd][0] == candFifths:
        runEnd += 1
    if abs(candFifths - curFifths) < 2 and candFifths != globalFifths:
        return runEnd, runEnd - mIdx
    candCnt, pos, maxGap = runEnd - mIdx, runEnd, (3 if abs(candFifths - curFifths) >= 3 else 2)
    while pos < totalMeasures:
        gapEnd = _scanKeyGapEnd(seq, pos, totalMeasures, candFifths, curFifths, maxGap)
        if gapEnd >= totalMeasures or seq[gapEnd][0] != candFifths:
            break
        nxtEnd = gapEnd + 1
        while nxtEnd < totalMeasures and seq[nxtEnd][0] == candFifths:
            nxtEnd += 1
        if (candCnt + (nxtEnd - gapEnd)) < int(0.70 * float(nxtEnd - mIdx)):
            break
        candCnt += nxtEnd - gapEnd
        runEnd, pos = nxtEnd, nxtEnd
    return runEnd, candCnt


def _resolveOpeningPrintedKey(
    seq: list[tuple[int, str]], totalMeasures: int, globalKey: tuple[int, str], minRun: int, dnaCt: float,
) -> tuple[int, str]:
    if seq[0][0] == globalKey[0]:
        return (globalKey[0], globalKey[1])
    openEnd, openCnt = _extendedKeyRunEnd(seq, 0, totalMeasures, seq[0][0], globalKey[0], globalKey[0])
    reqOpen = _requiredKeyRunBars(seq[0][0], globalKey[0], globalKey[0], openEnd, totalMeasures, minRun, dnaCt)
    preLimit = next((i for i, k in enumerate(seq) if k[0] == globalKey[0]), totalMeasures)
    preCnt = sum(1 for k in seq[:preLimit] if k[0] == seq[0][0])
    if openCnt >= reqOpen or preCnt >= reqOpen or openEnd >= totalMeasures:
        return seq[0]
    return (globalKey[0], globalKey[1])


def computePrintedKeyChanges(
    barLocalKeys: dict[int, tuple[int, str]], totalMeasures: int, globalKey: tuple[int, str],
    ctEff: float = 0.0, softDnaSummary: object | None = None,
) -> dict[int, tuple[int, str]]:
    if totalMeasures <= 0:
        return {}
    seq: list[tuple[int, str]] = []
    curLocal = barLocalKeys.get(1, globalKey)
    for m in range(1, totalMeasures + 1):
        if m in barLocalKeys:
            curLocal = barLocalKeys[m]
        seq.append(curLocal)
    dnaCt = _dnaEffectiveChromaticTolerance(softDnaSummary, totalMeasures=totalMeasures)
    effCt = max(float(ctEff), dnaCt)
    minRun = 1 if totalMeasures < _MIN_PERSISTENT_KEY_BARS else max(_MIN_PERSISTENT_KEY_BARS, int(round(8.0 + 4.0 * max(0.0, min(1.0, effCt)))))
    startKey = _resolveOpeningPrintedKey(seq, totalMeasures, globalKey, minRun, dnaCt)
    printed: dict[int, tuple[int, str]] = {1: startKey}
    curFifths, mIdx = startKey[0], 1
    while mIdx < totalMeasures:
        candFifths, candMode = seq[mIdx]
        if candFifths == curFifths:
            mIdx += 1
            continue
        runEnd, candCnt = _extendedKeyRunEnd(seq, mIdx, totalMeasures, candFifths, curFifths, globalKey[0])
        reqRun = _requiredKeyRunBars(candFifths, curFifths, globalKey[0], runEnd, totalMeasures, minRun, dnaCt)
        if candCnt >= reqRun:
            printed[mIdx + 1] = (candFifths, candMode)
            curFifths = candFifths
        mIdx = runEnd
    return printed


def _barTupletBeatSet(evts: list[_MeasureEvent], divisions: int) -> set[int]:
    beats: set[int] = set()
    for e in evts:
        sDiv, eDiv = int(e[0]), int(e[1])
        dur = eDiv - sDiv
        if (sDiv % 3 != 0) or (eDiv % 3 != 0) or (dur % 3 != 0):
            beats.add(sDiv // max(1, divisions))
    return beats


def planSharedTupletBeats(
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]],
    totalMeasures: int,
    divisions: int,
) -> dict[int, set[int]]:
    shared: dict[int, set[int]] = {}
    for mIdx in range(totalMeasures):
        rhEvts: list[_MeasureEvent] = []
        lhEvts: list[_MeasureEvent] = []
        for v in (1, 2, 3, 4):
            rhEvts.extend(buckets.get(("piano_rh", v, mIdx), ()))
            lhEvts.extend(buckets.get(("piano_lh", v, mIdx), ()))
        if not rhEvts or not lhEvts:
            continue
        both = _barTupletBeatSet(rhEvts, divisions) & _barTupletBeatSet(lhEvts, divisions)
        if both:
            shared[mIdx] = both
    return shared


def resolveTupletStyle(
    staffNum: int | None, posDiv: int, divisions: int, sharedTupletBeats: set[int],
    isBeamed: bool, ratio: tuple[int, int], simileState: list[object] | None,
) -> tuple[str | None, str | None]:
    placement: str | None = None
    if staffNum in (1, 2) and (posDiv // max(1, divisions)) in sharedTupletBeats:
        placement = "above" if staffNum == 1 else "below"
    showNumber: str | None = None
    if simileState is not None:
        prevRatio, runCount = simileState[0], int(simileState[1])  # type: ignore[arg-type]
        if isBeamed and ratio == prevRatio and ratio != (1, 1):
            runCount += 1
            simileState[1] = runCount
            if runCount >= _SIMILE_ACTIVATE_RUN:
                showNumber = "none"
        else:
            simileState[0] = ratio
            simileState[1] = 1 if isBeamed else 0
    return placement, showNumber


def _rawRhClefTarget(curClef: tuple[str, str], p: list[int]) -> tuple[str, str]:
    minP, maxP, medP = p[0], p[-1], p[len(p) // 2]
    if curClef == ("G", "2") and len(p) >= 4 and maxP <= 66 and minP <= 52 and medP <= 58:
        return ("F", "4")
    if curClef != ("G", "2") and (maxP >= 67 or minP >= 55):
        return ("G", "2")
    return curClef


def _rawLhClefTarget(curClef: tuple[str, str], p: list[int]) -> tuple[str, str]:
    minP, maxP, medP = p[0], p[-1], p[len(p) // 2]
    if curClef == ("F", "4") and len(p) >= 3 and minP >= 56 and medP >= 64 and maxP >= 68:
        return ("G", "2")
    if curClef != ("F", "4") and (minP <= 52 or medP <= 57):
        return ("F", "4")
    return curClef


def _barOpeningBeatsPitches(evts: list[_MeasureEvent], maxDiv: int) -> list[int]:
    return [int(e[2]) for e in evts if int(e[0]) < maxDiv]


def _shouldHoldDelayedClefReturn(cur: tuple[str, str], nxt: tuple[str, str], evts: list[_MeasureEvent], isRh: bool) -> bool:
    if cur == nxt or not evts:
        return False
    b0 = _barOpeningBeatsPitches(evts, 24)
    if not b0:
        return False
    if isRh and cur == ("F", "4") and nxt == ("G", "2"):
        return max(b0) <= 62 and min(b0) <= 50
    if (not isRh) and cur == ("G", "2") and nxt == ("F", "4"):
        return min(b0) >= 58 and max(b0) >= 68
    return False


def _shouldOpenLhTrebleEarly(cur: tuple[str, str], nxt: tuple[str, str], evts: list[_MeasureEvent], isRh: bool) -> bool:
    if isRh or cur != ("F", "4") or nxt != ("F", "4") or not evts:
        return False
    b0 = _barOpeningBeatsPitches(evts, 24)
    if (len(b0) >= 4 and min(b0) >= 60 and max(b0) >= 69) or (b0 and min(b0) >= 62 and max(b0) >= 74):
        return True
    b01 = _barOpeningBeatsPitches(evts, 48)
    return len(b01) >= 4 and min(b01) >= 58 and max(b01) >= 69


def _rawBarClefTarget(
    curClef: tuple[str, str], evts: list[_MeasureEvent], isRh: bool,
) -> tuple[str, str]:
    if not evts:
        return curClef
    p = sorted(int(e[2]) for e in evts)
    return _rawRhClefTarget(curClef, p) if isRh else _rawLhClefTarget(curClef, p)


def _isDeepClefSwitchBar(evts: list[_MeasureEvent], isRh: bool) -> bool:
    p = [int(e[2]) for e in evts]
    if not p:
        return False
    return (min(p) <= 50) if isRh else (max(p) >= 74)


def _planSingleStaffBarClefs(
    evtsByBar: list[list[_MeasureEvent]], initClef: tuple[str, str], isRh: bool,
) -> dict[int, tuple[str, str]]:
    total = len(evtsByBar)
    out: dict[int, tuple[str, str]] = {}
    cur = initClef
    for mIdx in range(total):
        evts = evtsByBar[mIdx]
        nxt = _rawBarClefTarget(cur, evts, isRh)
        openedEarly = False
        if _shouldHoldDelayedClefReturn(cur, nxt, evts, isRh):
            nxt = cur
        elif _shouldOpenLhTrebleEarly(cur, nxt, evts, isRh):
            nxt = ("G", "2")
            openedEarly = True
        if nxt != cur and (not openedEarly) and (mIdx + 1) < total and not _isDeepClefSwitchBar(evts, isRh):
            if _rawBarClefTarget(nxt, evtsByBar[mIdx + 1], isRh) == cur:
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


def _beatNeedsClefSwitch(pitches: list[int], curClef: tuple[str, str]) -> tuple[str, str] | None:
    if not pitches:
        return None
    minP, maxP = min(pitches), max(pitches)
    if curClef == ("G", "2") and maxP <= 62 and minP <= 50:
        return ("F", "4")
    if curClef == ("F", "4") and minP >= 56 and maxP >= 68:
        return ("G", "2")
    return None


def _beatExtremeLedgerClefSwitch(pitches: list[int], curClef: tuple[str, str]) -> tuple[str, str] | None:
    if not pitches:
        return None
    minP, maxP = min(pitches), max(pitches)
    if curClef == ("G", "2") and maxP <= 62 and minP <= 48:
        return ("F", "4")
    if curClef == ("F", "4") and minP >= 56 and maxP >= 70:
        return ("G", "2")
    return None


def _beatConfirmsMidClef(
    b: int, nBeats: int, byBeat: dict[int, list[int]], curClef: tuple[str, str],
    cand: tuple[str, str], nextBarClef: tuple[str, str] | None,
) -> bool:
    if (b + 1) < nBeats and _beatNeedsClefSwitch(byBeat.get(b + 1, []), curClef) == cand:
        return True
    if (b + 1) == nBeats and nextBarClef == cand:
        return True
    return _beatExtremeLedgerClefSwitch(byBeat.get(b, []), curClef) == cand


def _subBeatSplitMatchesClef(
    headP: list[int], tailP: list[int], cand: tuple[str, str],
) -> bool:
    if cand == ("F", "4"):
        return min(headP) >= 58 and max(tailP) <= 52
    return cand == ("G", "2") and max(headP) <= 55 and min(tailP) >= 62


def _findSubBeatExtremeClefSwitch(
    beatEvts: list[tuple[int, int]], curClef: tuple[str, str], nextBeatPitches: list[int],
    nextBarClef: tuple[str, str] | None, isLastBeat: bool,
) -> tuple[int, tuple[str, str]] | None:
    if len(beatEvts) < 2:
        return None
    byDiv: dict[int, list[int]] = {}
    for d, p in beatEvts:
        byDiv.setdefault(d, []).append(p)
    divs = sorted(byDiv)
    for idx in range(1, len(divs)):
        tailP = [p for d in divs[idx:] for p in byDiv[d]]
        headP = [p for d in divs[:idx] for p in byDiv[d]]
        cand = _beatExtremeLedgerClefSwitch(tailP, curClef)
        if cand is None:
            continue
        confirms = (nextBarClef == cand) if isLastBeat else (_beatNeedsClefSwitch(nextBeatPitches, curClef) == cand)
        if confirms and _subBeatSplitMatchesClef(headP, tailP, cand):
            return divs[idx], cand
    return None


def _findBeatClefSwitch(
    b: int, nBeats: int, divisions: int, byBeat: dict[int, list[int]], evtsByBeat: dict[int, list[tuple[int, int]]],
    curClef: tuple[str, str], nextBarClef: tuple[str, str] | None,
) -> tuple[int, tuple[str, str]] | None:
    if b >= 1:
        cand = _beatNeedsClefSwitch(byBeat.get(b, []), curClef)
        if cand is not None and _beatConfirmsMidClef(b, nBeats, byBeat, curClef, cand, nextBarClef):
            return b * divisions, cand
    return _findSubBeatExtremeClefSwitch(
        evtsByBeat.get(b, []), curClef, byBeat.get(b + 1, []), nextBarClef, isLastBeat=(b + 1 == nBeats)
    )


def planMidMeasureClefs(
    evts: list, startClef: tuple[str, str], measureDivs: int, divisions: int,
    nextBarClef: tuple[str, str] | None = None,
) -> dict[int, tuple[str, str]]:
    if not evts or divisions <= 0 or measureDivs < 2 * divisions:
        return {}
    nBeats = measureDivs // divisions
    byBeat: dict[int, list[int]] = {}
    evtsByBeat: dict[int, list[tuple[int, int]]] = {}
    for e in evts:
        bIdx = max(0, min(nBeats - 1, int(e[0]) // divisions))
        byBeat.setdefault(bIdx, []).append(int(e[2]))
        evtsByBeat.setdefault(bIdx, []).append((int(e[0]), int(e[2])))
    planned: dict[int, tuple[str, str]] = {}
    curClef = startClef
    b = 0
    while b < nBeats:
        hit = _findBeatClefSwitch(b, nBeats, divisions, byBeat, evtsByBeat, curClef, nextBarClef)
        if hit is not None:
            planned[hit[0]] = hit[1]
            curClef = hit[1]
            b += 2 if (b + 1) < nBeats and _beatNeedsClefSwitch(byBeat.get(b + 1, []), curClef) is None else 1
            continue
        b += 1
    return planned


def resolveChordArticulation(chordGroup: list[_MeasureEvent]) -> str:
    best = "none"
    bestPrio = 0
    for ev in chordGroup:
        art = str(ev[6])
        prio = _ARTICULATION_PRIORITY.get(art, 0)
        if prio > bestPrio:
            best, bestPrio = art, prio
    return best


def reducePedalActionsAtDiv(actions: list[str]) -> list[str]:
    cur: str | None = None
    for act in actions:
        cur = act if cur is None else _PEDAL_PAIR_REDUCE.get((cur, act), act)
    return [cur] if cur is not None else []


def emitMidBarClefsUpTo(
    measureEl: ET.Element, staffNum: int | None, midBarClefs: dict[int, tuple[str, str]],
    usedMidClefs: set[int], posDiv: int,
) -> None:
    if not midBarClefs:
        return
    for d in sorted(midBarClefs):
        if d <= posDiv and d not in usedMidClefs:
            sign, line = midBarClefs[d]
            attr = ET.SubElement(measureEl, "attributes")
            clef = ET.SubElement(attr, "clef", number=str(staffNum)) if staffNum is not None else ET.SubElement(attr, "clef")
            ET.SubElement(clef, "sign").text, ET.SubElement(clef, "line").text = sign, line
            usedMidClefs.add(d)


def _isUniformTupletGroup(
    plan: list[tuple] | None, tokIdx: int | None, tupletMarks: list[str | None] | None,
) -> bool:
    if plan is None or tokIdx is None or tupletMarks is None or tokIdx >= len(plan):
        return True
    d0 = int(plan[tokIdx][2])
    for k in range(tokIdx, len(plan)):
        if plan[k][0] or int(plan[k][2]) != d0:
            return False
        if tupletMarks[k] == "stop":
            return True
    return False


def resolveTokenTupletStyle(
    staffNum: int | None, divisions: int, sharedTupletBeats: set[int], simileState: list[object] | None,
    isRest: bool, isTrip: bool, tMark: str | None, tokPosDiv: int, tokBeams: list[tuple[int, str]], tAct: int, tNor: int,
    plan: list[tuple] | None = None, tokIdx: int | None = None, tupletMarks: list[str | None] | None = None,
) -> tuple[str | None, str | None]:
    if not isTrip:
        if simileState is not None and not isRest:
            simileState[0] = (1, 1)
            simileState[1] = 0
        return None, None
    if tMark != "start":
        return None, None
    isUniform = _isUniformTupletGroup(plan, tokIdx, tupletMarks)
    if not isUniform:
        if simileState is not None:
            simileState[0] = (1, 1)
            simileState[1] = 0
        place, _ = resolveTupletStyle(staffNum, tokPosDiv, divisions, sharedTupletBeats, False, (tAct, tNor), None)
        return place, None
    return resolveTupletStyle(
        staffNum, tokPosDiv, divisions, sharedTupletBeats,
        bool(tokBeams) and not isRest, (tAct, tNor), simileState,
    )


def appendScoreDefaults(scoreEl: ET.Element, isGrandStaff: bool = True) -> None:
    defaults = ET.SubElement(scoreEl, "defaults")
    scaling = ET.SubElement(defaults, "scaling")
    ET.SubElement(scaling, "millimeters").text, ET.SubElement(scaling, "tenths").text = "7.0556", "40"
    sysLayout = ET.SubElement(defaults, "system-layout")
    ET.SubElement(sysLayout, "system-distance").text, ET.SubElement(sysLayout, "top-system-distance").text = "115", "90"
    ET.SubElement(ET.SubElement(defaults, "staff-layout"), "staff-distance").text = "85" if isGrandStaff else "70"


def _mergeActiveDivSpans(evts: list[_MeasureEvent], measureDivs: int) -> list[tuple[int, int]]:
    raw = sorted(
        (max(0, int(e[0])), min(measureDivs, int(e[1])))
        for e in evts
        if not e[8] and int(e[1]) > int(e[0])
    )
    merged: list[tuple[int, int]] = []
    for s, e in raw:
        if s >= e:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def computeSecondaryActiveDivs(secondaryEvtsList: list[list[_MeasureEvent]], measureDivs: int) -> list[tuple[int, int]]:
    secAll: list[_MeasureEvent] = [e for seq in secondaryEvtsList for e in seq] if secondaryEvtsList else []
    return _mergeActiveDivSpans(secAll, measureDivs) if secAll else []


def isRestCoveredBySecondary(tokStartDiv: int, tokDurDivs: int, secActiveSpans: list[tuple[int, int]] | None) -> bool:
    if not secActiveSpans or tokDurDivs <= 0:
        return False
    tokEnd = tokStartDiv + tokDurDivs
    return any(lo <= tokStartDiv and tokEnd <= hi for lo, hi in secActiveSpans)


def computeMultiVoiceOverlapDivs(
    primaryEvts: list[_MeasureEvent], secondaryEvtsList: list[list[_MeasureEvent]], measureDivs: int,
) -> list[tuple[int, int]]:
    """Compute sorted non-empty `[s, e)` division spans where primary and secondary voices overlap."""
    secAll: list[_MeasureEvent] = [e for seq in secondaryEvtsList for e in seq] if (primaryEvts and secondaryEvtsList) else []
    if not secAll:
        return []
    pSpans, sSpans = _mergeActiveDivSpans(primaryEvts, measureDivs), _mergeActiveDivSpans(secAll, measureDivs)
    overlaps: list[tuple[int, int]] = []
    i = j = 0
    while i < len(pSpans) and j < len(sSpans):
        lo, hi = max(pSpans[i][0], sSpans[j][0]), min(pSpans[i][1], sSpans[j][1])
        if lo < hi:
            overlaps.append((lo, hi))
        if pSpans[i][1] < sSpans[j][1]:
            i += 1
        else:
            j += 1
    return overlaps


def resolveChunkSlurFlags(
    slurStartFlag: bool, slurStopFlag: bool, isFirst: bool, isLast: bool, isLead: bool,
    nChunks: int, tsStart: bool, tsStop: bool,
) -> tuple[bool, bool]:
    if not isLead:
        return False, False
    slStart = slurStartFlag and (isLast if nChunks > 1 else isFirst) and (not tsStart)
    slStop = slurStopFlag and isLast and (not (tsStop and nChunks == 1 and tsStart))
    return slStart, slStop


def syncChunkSlurState(
    slurState: list[bool] | None, slStart: bool, slStop: bool, plan: list[tuple], nEmitted: int,
) -> None:
    """Keep `slurState` strictly coherent when tied-chunk suppression skips `<slur start|stop>`."""
    if slurState is None or nEmitted <= 0:
        return
    tail = plan[-nEmitted:]
    emStart = any(bool(tok[10] and tok[10][0][5]) for tok in tail)
    emStop = any(bool(tok[10] and tok[10][0][6]) for tok in tail)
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
