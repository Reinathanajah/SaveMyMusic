"""Beat/barline-snapped `8va`/`8vb` octave-shift span planning and pitch-safety checks."""
from __future__ import annotations

from collections.abc import Callable
import xml.etree.ElementTree as ET

from engine.export.DirectionXMLBuilder import _appendOctaveShiftDirection, _appendWedgeDirection
from engine.Schema import CandidateNoteGraph

_EXTREME_8VA_TRIGGER_MIDI: int = 95
_SUPER_EXTREME_8VA_MIDI: int = 96
_EXTREME_8VB_TRIGGER_MIDI: int = 27


def _spanBucketPitchSummary(
    buckets: dict | None, instId: str, sAbs: int, eAbs: int, measureDivs: int,
) -> tuple[int, int, int]:
    if buckets is None:
        return 0, 127, 0
    sm, em = sAbs // measureDivs, max(sAbs // measureDivs, (eAbs - 1) // measureDivs)
    noteCount, minP, maxP = 0, 127, 0
    for mIdx in range(sm, em + 1):
        base = mIdx * measureDivs
        for v in (1, 2):
            for ev in buckets.get((instId, v, mIdx), ()):
                evStart = base + ev[0]
                evEnd = base + (ev[1] if ev[1] > ev[0] else (ev[0] + max(1, ev[1])))
                if evEnd > sAbs and evStart < eAbs:
                    p = int(ev[2])
                    noteCount += 1
                    minP = min(minP, p)
                    maxP = max(maxP, p)
    return noteCount, minP, maxP


def _spanHasSafeBucketPitches(
    buckets: dict | None, instId: str, sAbs: int, eAbs: int, measureDivs: int,
    is8va: bool, minSafeHigh: int = 67, maxSafeLow: int = 45, requireNotes: bool = True, minNotes: int = 1,
) -> bool:
    if buckets is None:
        return True
    noteCount, minP, maxP = _spanBucketPitchSummary(buckets, instId, sAbs, eAbs, measureDivs)
    if noteCount > 0 and ((is8va and minP < minSafeHigh) or ((not is8va) and maxP > maxSafeLow)):
        return False
    return (noteCount >= minNotes) if requireNotes else True


def _spanHasExtreme8vaPeak(
    buckets: dict | None, instId: str, sAbs: int, eAbs: int, measureDivs: int, is8va: bool,
) -> bool:
    if buckets is None:
        return False
    noteCount, minP, maxP = _spanBucketPitchSummary(buckets, instId, sAbs, eAbs, measureDivs)
    if noteCount <= 0:
        return False
    if is8va:
        return minP >= 67 and maxP >= _EXTREME_8VA_TRIGGER_MIDI and (noteCount >= 3 or maxP >= _SUPER_EXTREME_8VA_MIDI)
    return maxP <= 45 and minP <= _EXTREME_8VB_TRIGGER_MIDI


def _barHasOctavePeak(
    buckets: dict, instId: str, mIdx: int, is8va: bool, highPeak: int = 90, lowPeak: int = 31,
) -> bool:
    for v in (1, 2):
        for ev in buckets.get((instId, v, mIdx), ()):
            p = int(ev[2])
            if (is8va and p >= highPeak) or ((not is8va) and p <= lowPeak):
                return True
    return False


def _trimTrailingNonPeakBars(
    sAbs: int, eAbs: int, iid: str, sType: str, measureDivs: int, minSpanDivs: int, buckets: dict | None,
) -> tuple[int, int]:
    if buckets is None:
        return sAbs, eAbs
    is8va = sType == "8va"
    sm, em = sAbs // measureDivs, max(sAbs // measureDivs, (eAbs - 1) // measureDivs)
    if em <= sm or not any(_barHasOctavePeak(buckets, iid, m, is8va) for m in range(sm, em)):
        return sAbs, eAbs
    while em > sm and not _barHasOctavePeak(buckets, iid, em, is8va):
        candEnd = em * measureDivs
        if (candEnd - sAbs) < minSpanDivs:
            break
        eAbs = candEnd
        em -= 1
    return sAbs, eAbs


def _mergeSameTypeOctaveSpans(
    spans: list[tuple[int, int]], iid: str, sType: str, divisions: int, measureDivs: int,
    buckets: dict | None, cadBars: set[int] | None = None,
) -> list[tuple[int, int, str]]:
    merged: list[tuple[int, int]] = []
    cBars = cadBars or set()
    for sAbs, eAbs in sorted(spans):
        gapBars = set(range(merged[-1][1] // measureDivs, max(merged[-1][1] // measureDivs, (sAbs - 1) // measureDivs) + 1)) if (merged and sAbs > merged[-1][1]) else set()
        if (
            merged
            and not (gapBars & cBars)
            and (sAbs - merged[-1][1]) <= (2 * divisions)
            and _spanHasSafeBucketPitches(buckets, iid, merged[-1][1], sAbs, measureDivs, sType == "8va", requireNotes=False)
        ):
            merged[-1] = (merged[-1][0], max(merged[-1][1], eAbs))
        else:
            merged.append((sAbs, eAbs))
    return [(s, e, sType) for s, e in merged]


def _resolveMutuallyExclusiveOctaveSpans(
    spans: list[tuple[int, int, str]], minSpanDivs: int, divisions: int, measureDivs: int,
    iid: str, buckets: dict | None,
) -> list[tuple[int, int, str]]:
    resolved: list[tuple[int, int, str]] = []
    for sAbs, eAbs, sType in sorted(spans, key=lambda x: (x[0], -(x[1] - x[0]))):
        if resolved and sAbs < resolved[-1][1]:
            sAbs = resolved[-1][1]
        effMin = divisions if _spanHasExtreme8vaPeak(buckets, iid, sAbs, eAbs, measureDivs, sType == "8va") else minSpanDivs
        if (eAbs - sAbs) < effMin:
            continue
        resolved.append((sAbs, eAbs, sType))
    return resolved


def _cadenzaBarsByInst(graph: CandidateNoteGraph) -> dict[str, set[int]]:
    byInst: dict[str, set[int]] = {}
    for orn in graph.ornaments:
        if orn.ornamentType == "cadenza_fioritura":
            mIdx = int(orn.barNumber) - 1
            if mIdx >= 0:
                byInst.setdefault(orn.instrumentId, set()).add(mIdx)
    return byInst


def _splitSpanAroundCadenzaBars(
    sAbs: int, eAbs: int, cadBars: set[int], measureDivs: int,
) -> list[tuple[int, int]]:
    if not cadBars or eAbs <= sAbs:
        return [(sAbs, eAbs)] if eAbs > sAbs else []
    sm, em = sAbs // measureDivs, max(sAbs // measureDivs, (eAbs - 1) // measureDivs)
    segments: list[tuple[int, int]] = []
    curStart: int | None = None
    for mIdx in range(sm, em + 1):
        mLo = max(sAbs, mIdx * measureDivs)
        mHi = min(eAbs, (mIdx + 1) * measureDivs)
        if mIdx in cadBars:
            if curStart is not None and mLo > curStart:
                segments.append((curStart, mLo))
            curStart = None
        elif curStart is None:
            curStart = mLo
    if curStart is not None and eAbs > curStart:
        segments.append((curStart, eAbs))
    return segments


def closeOpenSpannersForCadenza(
    mEl: ET.Element,
    openOctaveByStaff: dict[int | None, tuple[str, int]] | None,
    activeWedgeRh: list[bool] | None = None,
    activeWedgeLh: list[bool] | None = None,
    activeWedgeRhHid: list[bool | None] | None = None,
    activeWedgeLhHid: list[bool | None] | None = None,
    cadenzaStaves: set[int] | None = None,
) -> None:
    """Close open wedges and cadenza-staff 8va/8vb spanners without severing a non-cadenza companion staff."""
    for stNum, actW, actH in ((1, activeWedgeRh, activeWedgeRhHid), (2, activeWedgeLh, activeWedgeLhHid)):
        if actW is not None and actW[0]:
            isHid = bool(actH[0]) if (actH and actH[0] is not None) else True
            _appendWedgeDirection(mEl, "stop", staffNum=stNum, hidden=isHid)
            actW[0] = False
            if actH is not None:
                actH[0] = None
    if openOctaveByStaff:
        targetStaves = (1, 2) if cadenzaStaves is None else tuple(sorted(cadenzaStaves))
        for stNum in targetStaves:
            if stNum in openOctaveByStaff:
                _appendOctaveShiftDirection(mEl, "stop", staffNum=stNum, openOctaveByStaff=openOctaveByStaff)


def _collectRawOctaveSpans(
    graph: CandidateNoteGraph, validInstIds: set[str], measureDivs: int, divisions: int,
    maxTotal: int, minSpanDivs: int, buckets: dict | None,
    finiteSpanFn: Callable[[float, float, CandidateNoteGraph, int, int], tuple[int, int] | None],
    snapFn: Callable[[int, int, int, int], int],
) -> dict[tuple[str, str], list[tuple[int, int]]]:
    tol = max(1, divisions // 6)
    cadByInst = _cadenzaBarsByInst(graph)
    rawByInst: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for osh in graph.octaveShifts:
        if osh.instrumentId not in validInstIds:
            continue
        span = finiteSpanFn(osh.startSec, osh.endSec, graph, divisions, maxTotal)
        if span is None:
            continue
        rawS = max(0, min(maxTotal, snapFn(span[0], divisions, measureDivs, tol)))
        rawE = max(0, min(maxTotal, snapFn(span[1], divisions, measureDivs, tol)))
        is8va = osh.shiftType == "8va"
        for sAbs, eAbs in _splitSpanAroundCadenzaBars(rawS, rawE, cadByInst.get(osh.instrumentId, set()), measureDivs):
            isExtreme = _spanHasExtreme8vaPeak(buckets, osh.instrumentId, sAbs, eAbs, measureDivs, is8va)
            effMin = divisions if isExtreme else minSpanDivs
            if (eAbs - sAbs) < effMin:
                continue
            sAbs, eAbs = _trimTrailingNonPeakBars(sAbs, eAbs, osh.instrumentId, osh.shiftType, measureDivs, effMin, buckets)
            if not _spanHasSafeBucketPitches(
                buckets, osh.instrumentId, sAbs, eAbs, measureDivs, is8va,
                minNotes=(1 if isExtreme else (3 if maxTotal >= 4 * measureDivs else 1)),
            ):
                continue
            rawByInst.setdefault((osh.instrumentId, osh.shiftType), []).append((sAbs, eAbs))
    return rawByInst


def planOctaveShiftMap(
    graph: CandidateNoteGraph, validInstIds: set[str], measureDivs: int, totalMeasures: int,
    divisions: int, buckets: dict | None,
    finiteSpanFn: Callable[[float, float, CandidateNoteGraph, int, int], tuple[int, int] | None],
    snapFn: Callable[[int, int, int, int], int],
) -> dict[tuple[str, int], dict[int, list[str]]]:
    """Map 8va/8vb spans cleanly to beat/barline boundaries with 1-beat extreme-ledger (>=95) support."""
    octaveMap: dict[tuple[str, int], dict[int, list[str]]] = {}
    maxTotal = totalMeasures * measureDivs
    minSpanDivs = (2 * divisions) if totalMeasures >= 4 else divisions
    rawByInst = _collectRawOctaveSpans(
        graph, validInstIds, measureDivs, divisions, maxTotal, minSpanDivs, buckets, finiteSpanFn, snapFn
    )
    cadByInst = _cadenzaBarsByInst(graph)
    combinedByInst: dict[str, list[tuple[int, int, str]]] = {}
    for (iid, sType), spans in rawByInst.items():
        combinedByInst.setdefault(iid, []).extend(
            _mergeSameTypeOctaveSpans(spans, iid, sType, divisions, measureDivs, buckets, cadBars=cadByInst.get(iid))
        )
    for iid, allSpans in combinedByInst.items():
        for sAbs, eAbs, sType in _resolveMutuallyExclusiveOctaveSpans(allSpans, minSpanDivs, divisions, measureDivs, iid, buckets):
            sm = min(totalMeasures - 1, sAbs // measureDivs)
            em = min(totalMeasures - 1, max(0, eAbs - 1) // measureDivs)
            octaveMap.setdefault((iid, sm), {}).setdefault(sAbs - sm * measureDivs, []).append("down" if sType == "8va" else "up")
            octaveMap.setdefault((iid, em), {}).setdefault(eAbs - em * measureDivs, []).append("stop")
    return octaveMap
