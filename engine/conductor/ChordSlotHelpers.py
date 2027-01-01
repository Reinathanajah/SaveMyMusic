"""Pitch-motion-aware chord clustering, fast-run un-chording, and equal-cardinality beat alignment."""
from __future__ import annotations

import math

from engine.conductor.ChordClusterSSOT import computePreClusteredLocalIoi, shouldMergeCanonicalPair
from engine.conductor.GridViterbiDP import (
    DIVISIONS_PER_QUARTER,
    GridName,
    _GRID_STEPS,
    _GRID_SUBDIVS,
    _snapDivToOwnBeatGrid,
)
from engine.Schema import NoteEvent
from engine.structure.BarGridSSOT import MeasureDivGrid, divToMeasureAndRel
from engine.structure.BeatTracker import mapTimeToFractionalBeat

_RawSlot = tuple[float, float, NoteEvent, int, int, GridName]
_ChordSlot = tuple[int, int, GridName, list[NoteEvent]]


def _canAbsorbInteriorLateTone(
    prevCl: list[_RawSlot],
    curItem: _RawSlot,
    nextCl: list[_RawSlot] | None,
    localSpb: float = 0.5,
) -> bool:
    if len(prevCl) < 2:
        return False
    dt = curItem[0] - prevCl[0][0]
    if not (0.0 < dt <= min(0.085, 0.22 * localSpb)):
        return False
    n = curItem[2]
    pitches = [x[2].midiPitch for x in prevCl]
    if not (min(pitches) < n.midiPitch < max(pitches)):
        return False
    if min(abs(n.midiPitch - p) for p in pitches) < 2:
        return False
    maxVel = max(x[2].velocity for x in prevCl)
    if not (n.velocity < maxVel - 12 or n.durationSec <= min(0.080, 0.20 * localSpb)):
        return False
    gapAfter = (nextCl[0][0] - curItem[0]) if nextCl is not None else 1.0
    return gapAfter >= min(0.25, 0.55 * localSpb)


def _absorbInteriorLateChordTones(
    clusters: list[list[_RawSlot]],
    localSpb: float = 0.5,
) -> list[list[_RawSlot]]:
    if len(clusters) < 2:
        return clusters
    out: list[list[_RawSlot]] = [list(clusters[0])]
    nCl = len(clusters)
    for i in range(1, nCl):
        cur = clusters[i]
        nxt = clusters[i + 1] if i + 1 < nCl else None
        if len(cur) == 1 and _canAbsorbInteriorLateTone(out[-1], cur[0], nxt, localSpb=localSpb):
            out[-1].append(cur[0])
        else:
            out.append(list(cur))
    return out


def _bucketClustersByBeat(
    clusters: list[list[_RawSlot]],
    nBeats: int,
    beatTimesSec: list[float],
    tempoBpm: float,
) -> tuple[list[float], dict[int, list[int]]]:
    useDynamic = len(beatTimesSec) >= 2
    spb = 60.0 / max(20.0, float(tempoBpm))
    clBeats: list[float] = []
    byBeat: dict[int, list[int]] = {}
    for ci, cl in enumerate(clusters):
        if not cl:
            clBeats.append(0.0)
            continue
        tRep = float(cl[0][0])
        bp = mapTimeToFractionalBeat(tRep, beatTimesSec, tempoBpm) if useDynamic else (tRep / spb)
        clBeats.append(bp)
        rawIdx = int(math.floor(bp + 0.045))
        if 0 <= rawIdx < nBeats:
            byBeat.setdefault(rawIdx, []).append(ci)
    return clBeats, byBeat


def _leftAlignLeadingSextupletBeat(
    aligned: list[list[_RawSlot]],
    cIndices: list[int],
    clBeats: list[float],
    bIdx: int,
) -> None:
    """Left-align 4-5 attack 1/24 beats when slot @0 is empty within 0.12-beat micro-rubato lag."""
    baseDiv = bIdx * DIVISIONS_PER_QUARTER
    firstCl = aligned[cIndices[0]]
    maxLateFrac = 0.12
    if firstCl[0][3] <= baseDiv or (clBeats[cIndices[0]] - bIdx) > maxLateFrac:
        return
    usedSlots: list[int] = [0]
    for ci in cIndices[1:]:
        targetK = int(round((clBeats[ci] - bIdx) * 6.0))
        rawK = min(5, max(usedSlots[-1] + 1, targetK))
        usedSlots.append(rawK)
    for kIdx in range(len(usedSlots) - 2, -1, -1):
        if usedSlots[kIdx] >= usedSlots[kIdx + 1]:
            usedSlots[kIdx] = max(0, usedSlots[kIdx + 1] - 1)
    for slotK, ci in zip(usedSlots, cIndices):
        sNew = baseDiv + slotK * 4
        eMin = sNew + 4
        aligned[ci] = [
            (t0, t1, ne, sNew, max(eMin, oldE) if (oldE - sNew) >= 8 else eMin, "1/24")
            for t0, t1, ne, _oldS, oldE, _oldG in aligned[ci]
        ]


def _isUniformSubdivisionBeat(
    cIndices: list[int],
    clBeats: list[float],
    bIdx: int,
    kReq: int,
) -> bool:
    """Offset-centered uniformity check with 1.65x gap-collapse veto protecting syncopation & echoes."""
    fracs = [clBeats[ci] - bIdx for ci in cIndices]
    idealStep = 1.0 / float(kReq)
    f0 = fracs[0]
    if f0 > min(0.18, 0.90 * idealStep):
        return False
    dts = [fracs[k + 1] - fracs[k] for k in range(kReq - 1)]
    maxRatio = 1.80 if kReq == 6 else 1.65
    if max(dts) > maxRatio * idealStep or min(dts) < 0.35 * idealStep:
        return False
    maxDev = max(abs((fracs[k] - f0) - k * idealStep) for k in range(kReq))
    return maxDev <= min(0.14, (0.58 if kReq == 6 else 0.52) * idealStep)


def _isShiftedUniformSextuplet(cIndices: list[int], clBeats: list[float], bIdx: int) -> bool:
    if len(cIndices) != 6:
        return False
    firstIdx = cIndices[0]
    if firstIdx > 0 and clBeats[firstIdx - 1] >= (bIdx - 0.12) and (clBeats[firstIdx] - clBeats[firstIdx - 1]) <= 0.28:
        return False
    fracs = [clBeats[ci] - bIdx for ci in cIndices]
    f0 = fracs[0]
    if not (0.14 < f0 <= 0.34):
        return False
    idealStep = 1.0 / 6.0
    dts = [fracs[k + 1] - fracs[k] for k in range(5)]
    if max(dts) > 1.65 * idealStep or min(dts) < 0.35 * idealStep:
        return False
    return (fracs[-1] - f0) >= 0.42


def _snapBeatClustersToSlots(
    aligned: list[list[_RawSlot]],
    cIndices: list[int],
    bIdx: int,
    step: int,
    gName: GridName,
) -> None:
    baseDiv = bIdx * DIVISIONS_PER_QUARTER
    for slotK, ci in enumerate(cIndices):
        sNew = baseDiv + slotK * step
        eMin = sNew + step
        aligned[ci] = [
            (t0, t1, ne, sNew, max(eMin, oldE) if (oldE - sNew) >= 2 * step else eMin, gName)
            for t0, t1, ne, _oldS, oldE, _oldG in aligned[ci]
        ]


def _alignEqualCardinalityBeatClusters(
    clusters: list[list[_RawSlot]],
    beatGrids: list[GridName],
    beatTimesSec: list[float],
    tempoBpm: float,
) -> list[list[_RawSlot]]:
    """Snap exact-cardinality sextuplet/triplet/32nd/16th beats onto exact equal slots."""
    if not clusters or not beatGrids:
        return clusters
    clBeats, byBeat = _bucketClustersByBeat(clusters, len(beatGrids), beatTimesSec, tempoBpm)
    expectedCard: dict[GridName, tuple[int, int]] = {"1/24": (6, 4), "1/12": (3, 8), "1/32": (8, 3), "1/16": (4, 6)}
    aligned = [list(cl) for cl in clusters]
    for bIdx, cIndices in byBeat.items():
        gName = beatGrids[bIdx]
        if gName not in expectedCard:
            continue
        kReq, step = expectedCard[gName]
        if gName == "1/24" and len(cIndices) in (3, 4, 5):
            _leftAlignLeadingSextupletBeat(aligned, cIndices, clBeats, bIdx)
            continue
        if len(cIndices) != kReq or (clBeats[cIndices[-1]] - clBeats[cIndices[0]]) < 0.42:
            continue
        isUniform = _isUniformSubdivisionBeat(cIndices, clBeats, bIdx, kReq) or (
            gName == "1/24" and _isShiftedUniformSextuplet(cIndices, clBeats, bIdx)
        )
        if not isUniform:
            continue
        _snapBeatClustersToSlots(aligned, cIndices, bIdx, step, gName)
    return aligned


def _findInBeatFreeLeftPackStart(
    chords: list[_ChordSlot],
    beatStart: int,
    step: int,
    endIdx: int,
) -> int:
    if endIdx < 0 or chords[endIdx][0] < beatStart:
        return -1
    runStart = endIdx
    while runStart > 0 and chords[runStart - 1][0] >= beatStart and (chords[runStart][0] - chords[runStart - 1][0]) == step:
        runStart -= 1
    for idx in range(runStart, endIdx + 1):
        oldS, _, _, oldNs = chords[idx]
        if (oldS % 6) == 0 and (len(oldNs) >= 2 or step == 6):
            return -1
    if runStart > 0 and chords[runStart - 1][0] >= beatStart:
        floorDiv = chords[runStart - 1][0] + step
    else:
        floorDiv = beatStart
    return runStart if (chords[runStart][0] - step) >= floorDiv else -1


def _leftPackBeatSuffix(
    chords: list[_ChordSlot],
    runStart: int,
    endIdx: int,
    step: int,
    gridName: GridName,
) -> None:
    for idx in range(runStart, endIdx + 1):
        oldS, oldE, _oldG, oldNs = chords[idx]
        ns = oldS - step
        ne = max(ns + step, oldE - step) if (oldE - oldS) > step else (ns + step)
        chords[idx] = (ns, ne, gridName, oldNs)


def _mergeNotesByPitchKeepLoudest(baseNotes: list[NoteEvent], extraNotes: list[NoteEvent]) -> list[NoteEvent]:
    byPitch = {n.midiPitch: n for n in baseNotes}
    for n in extraNotes:
        prev = byPitch.get(n.midiPitch)
        if prev is None or n.velocity > prev.velocity:
            byPitch[n.midiPitch] = n
    return [byPitch[p] for p in sorted(byPitch.keys(), reverse=True)]


def _applySpilledTailPlacement(
    chords: list[_ChordSlot],
    prevS: int,
    prevBp: float,
    targetBeat: int,
    prevBeatG: GridName,
    prevStep: int,
    prevNotes: list[NoteEvent],
    clampedE: int,
    gName: GridName,
    notesU: list[NoteEvent],
    targetBeatFull: bool,
    isBarline: bool = False,
) -> bool:
    pulledS = max(0, prevS - prevStep)
    if pulledS > chords[-2][0]:
        if isBarline or prevBp >= (targetBeat - 0.055):
            return False
        chords[-1] = (pulledS, prevS, prevBeatG, prevNotes)
        chords.append((prevS, clampedE, gName, notesU))
        return True
    prevBeatStart = (targetBeat - 1) * DIVISIONS_PER_QUARTER
    packStart = _findInBeatFreeLeftPackStart(chords, prevBeatStart, prevStep, len(chords) - 2)
    if (not isBarline) and prevBp < (targetBeat - 0.055) and packStart >= 0:
        _leftPackBeatSuffix(chords, packStart, len(chords) - 2, prevStep, prevBeatG)
        chords[-1] = (pulledS, prevS, prevBeatG, prevNotes)
        chords.append((prevS, clampedE, gName, notesU))
        return True
    if (not targetBeatFull) or prevBp > (targetBeat - 0.085) or len(chords[-2][3]) > 1:
        return False
    p2S, _, p2G, p2Notes = chords[-2]
    chords[-2] = (p2S, prevS, p2G, _mergeNotesByPitchKeepLoudest(p2Notes, prevNotes))
    chords[-1] = (prevS, clampedE, gName, notesU)
    return True


def _validateBeatTimesSec(bts: list[float]) -> None:
    if len(bts) < 2:
        return
    for idx, tVal in enumerate(bts):
        if not math.isfinite(tVal):
            raise ValueError(f"Non-finite beatTimesSec[{idx}] = {tVal!r}")
        if idx > 0 and float(tVal) <= float(bts[idx - 1]):
            raise ValueError(f"Non-monotonic beatTimesSec at idx {idx}: {tVal} <= {bts[idx - 1]}")


def _localSpb(absDiv: int, bts: list[float], spbFallback: float, *, validated: bool = False) -> float:
    if len(bts) >= 2:
        if not validated:
            _validateBeatTimesSec(bts)
        b = min(len(bts) - 2, max(0, absDiv // DIVISIONS_PER_QUARTER))
        return max(0.12, float(bts[b + 1] - bts[b]))
    return max(0.12, float(spbFallback))


def _activeSustainEndSec(
    t0: float,
    pedSpans: list[tuple[float, float]],
    offsetSec: float | None = None,
) -> float | None:
    """Return latest sustain pedal release active before/at note release (allows syncopated catch-pedaling <=90ms)."""
    if offsetSec is None:
        maxStart = t0 + 0.03
    elif offsetSec >= t0 + 0.08:
        maxStart = max(offsetSec, min(offsetSec + 0.06, t0 + 0.14))
    elif offsetSec >= t0 + 0.04:
        maxStart = min(max(offsetSec + 0.03, t0 + 0.09), t0 + 0.14)
    else:
        maxStart = min(offsetSec + 0.03, t0 + 0.14)
    bestEnd: float | None = None
    for ps, pe in pedSpans:
        if ps <= maxStart and pe >= t0 + 0.02:
            bestEnd = pe if bestEnd is None else max(bestEnd, pe)
    return bestEnd


def _groupOnsetClusters(
    rawSlots: list[_RawSlot],
    beatTimesSec: list[float] | None = None,
    spbFallback: float = 0.5,
) -> list[list[_RawSlot]]:
    if not rawSlots:
        return []
    bts = beatTimesSec or []
    _validateBeatTimesSec(bts)
    slotSpbs = [_localSpb(x[3], bts, spbFallback, validated=True) for x in rawSlots]
    medSpb = sorted(slotSpbs)[len(slotSpbs) // 2]
    iois = computePreClusteredLocalIoi([x[0] for x in rawSlots], [x[2].midiPitch for x in rawSlots], localSpb=medSpb)
    clusters: list[list[_RawSlot]] = []
    cur = [rawSlots[0]]
    for idx, item in enumerate(rawSlots[1:], start=1):
        curDesc = [(x[0], x[1], x[2].midiPitch) for x in cur]
        nxtDesc = (item[0], item[1], item[2].midiPitch)
        if shouldMergeCanonicalPair(curDesc, nxtDesc, localMedIoi=iois[idx], localSpb=slotSpbs[idx]):
            cur.append(item)
        else:
            clusters.append(cur)
            cur = [item]
    clusters.append(cur)
    return _absorbInteriorLateChordTones(clusters, localSpb=medSpb)


def _interpBarTimeSec(bts: list[float], beatPos: float) -> float | None:
    lo = int(math.floor(beatPos))
    frac = beatPos - lo
    if lo < 0 or lo >= len(bts):
        return None
    if frac <= 1e-9:
        return float(bts[lo])
    if lo + 1 >= len(bts):
        return None
    return float(bts[lo]) + frac * float(bts[lo + 1] - bts[lo])


def _barSpanDivsForBeat(
    rawBeatPos: float,
    measureDivs: int,
    divGrid: MeasureDivGrid | None,
) -> tuple[int, int, float]:
    if divGrid is not None:
        rawDiv = max(0, int(math.floor(max(0.0, rawBeatPos) * float(DIVISIONS_PER_QUARTER))))
        mIdx, _ = divToMeasureAndRel(rawDiv, divGrid)
        bStart = divGrid.measureStartDivs[mIdx]
        bEnd = bStart + divGrid.measureDivsList[mIdx]
        return bStart, bEnd, float(bEnd) / float(DIVISIONS_PER_QUARTER)
    beatsPerBar = float(measureDivs) / float(DIVISIONS_PER_QUARTER)
    rawBar = int(math.floor(max(0.0, rawBeatPos) / beatsPerBar))
    return rawBar * measureDivs, (rawBar + 1) * measureDivs, float(rawBar + 1) * beatsPerBar


def _guardBarlineScaleSpillover(
    cl: list[_RawSlot],
    anchor: _RawSlot,
    sDiv: int,
    gName: GridName,
    chords: list[_ChordSlot],
    measureDivs: int,
    beatGrids: list[GridName],
    bts: list[float],
    tempoBpm: float,
    divGrid: MeasureDivGrid | None = None,
) -> tuple[int, GridName]:
    """Keep rapid stepwise scale notes whose true raw onset precedes a barline inside their exact measure."""
    if len(cl) != 1 or anchor[2].durationSec >= 0.14 or len(bts) < 2 or measureDivs <= 0:
        return sDiv, gName
    rawBpA = mapTimeToFractionalBeat(anchor[0], bts, tempoBpm)
    barStartA, barEndA, barEndBeatsA = _barSpanDivsForBeat(rawBpA, measureDivs, divGrid)
    lastBIdx = max(0, (barEndA - 1) // DIVISIONS_PER_QUARTER)
    lastBeatIs32nd = (0 <= lastBIdx < len(beatGrids)) and (beatGrids[lastBIdx] == "1/32")
    barTNext = _interpBarTimeSec(bts, barEndBeatsA)
    if not (lastBeatIs32nd and sDiv == barEndA and barTNext is not None):
        return sDiv, gName
    hasRapidPrev = (
        bool(chords) and chords[-1][0] >= barStartA and _GRID_STEPS[chords[-1][2]] <= 4
    )
    if (barTNext - anchor[0]) >= 0.015 and hasRapidPrev:
        return max(barStartA, barEndA - 3), "1/32"
    return sDiv, gName


def _dedupClusterByPitch(
    cl: list[_RawSlot],
    sDiv: int,
    gName: GridName,
    beatGrids: list[GridName],
) -> _ChordSlot:
    step = _GRID_STEPS[gName]
    byPitch: dict[int, tuple[int, NoteEvent]] = {}
    for _, _, ne, _, eD, _ in cl:
        eClamped = max(sDiv + step, eD)
        if ne.midiPitch not in byPitch or eClamped > byPitch[ne.midiPitch][0]:
            byPitch[ne.midiPitch] = (eClamped, ne)

    maxEnd = max(v[0] for v in byPitch.values())
    eDiv, _ = _snapDivToOwnBeatGrid(max(sDiv + step, maxEnd), beatGrids)
    if eDiv <= sDiv:
        eDiv = sDiv + step
    notesU = [byPitch[p][1] for p in sorted(byPitch.keys(), reverse=True)]
    return (sDiv, eDiv, gName, notesU)


def _isFastStepwisePair(
    prevNotes: list[NoteEvent],
    notesU: list[NoteEvent],
    dtSep: float,
    localSpb: float = 0.5,
) -> bool:
    stepNeighborDts = [
        abs(a.onsetSec - b.onsetSec)
        for a in notesU
        for b in prevNotes
        if abs(a.midiPitch - b.midiPitch) in (1, 2)
    ]
    if stepNeighborDts and max(stepNeighborDts) >= min(0.012, 0.036 * localSpb):
        if not (len(prevNotes) >= 2 and max(stepNeighborDts) <= min(0.032, 0.14 * localSpb)):
            return True
    if dtSep < min(0.017, 0.048 * localSpb) or len(prevNotes) != 1 or len(notesU) != 1:
        return False
    minDpSep = abs(notesU[0].midiPitch - prevNotes[0].midiPitch)
    shortLim = min(0.115, 0.25 * localSpb)
    ov = min(prevNotes[0].offsetSec, notesU[0].offsetSec) - max(prevNotes[0].onsetSec, notesU[0].onsetSec)
    ovRatio = max(0.0, ov) / max(1e-4, min(prevNotes[0].durationSec, notesU[0].durationSec))
    return (
        prevNotes[0].durationSec < shortLim
        and notesU[0].durationSec < shortLim
        and minDpSep <= 2
        and ovRatio < 0.25
    )


def _isFastSlotCollision(
    prevNotes: list[NoteEvent],
    notesU: list[NoteEvent],
    dtSep: float,
    slotDurSec: float | None,
) -> bool:
    if slotDurSec is None:
        return False
    if len(prevNotes) == 1 and len(notesU) == 1:
        return dtSep >= max(0.012, 0.25 * slotDurSec)
    gapFromLast = min(n.onsetSec for n in notesU) - max(n.onsetSec for n in prevNotes)
    return gapFromLast >= max(0.018, 0.30 * slotDurSec)


def _isSequentialCollision(
    prevNotes: list[NoteEvent],
    notesU: list[NoteEvent],
    slotDurSec: float | None = None,
    localSpb: float = 0.5,
) -> tuple[bool, float]:
    prevTMin = min(n.onsetSec for n in prevNotes)
    prevTMean = sum(n.onsetSec for n in prevNotes) / float(len(prevNotes))
    curTMin = min(n.onsetSec for n in notesU)
    curTMean = sum(n.onsetSec for n in notesU) / float(len(notesU))
    dtSep = curTMin - prevTMin
    if dtSep >= min(0.045, 0.16 * localSpb) or (curTMean - prevTMean) >= min(0.038, 0.14 * localSpb):
        return True, curTMin
    if _isFastSlotCollision(prevNotes, notesU, dtSep, slotDurSec):
        return True, curTMin
    prevByP = {n.midiPitch: n for n in prevNotes}
    samePDts = [abs(n.onsetSec - prevByP[n.midiPitch].onsetSec) for n in notesU if n.midiPitch in prevByP]
    if samePDts and max(samePDts) >= min(0.020, 0.060 * localSpb):
        return True, curTMin
    isFastStep = _isFastStepwisePair(
        prevNotes,
        notesU,
        curTMin - max(n.onsetSec for n in prevNotes),
        localSpb=localSpb,
    )
    return isFastStep, curTMin


def _findRapidRunStart(chords: list[_ChordSlot], rawBarStart: int) -> int:
    runStart = len(chords) - 1
    while runStart > 0 and chords[runStart - 1][0] >= rawBarStart:
        gapD = chords[runStart][0] - chords[runStart - 1][0]
        prevIsSingle = len(chords[runStart - 1][3]) == 1
        if gapD <= 4 or (gapD <= 8 and prevIsSingle):
            runStart -= 1
        else:
            break
    return runStart


def _packRunIntoBar(
    chords: list[_ChordSlot],
    runStart: int,
    rawBarStart: int,
    rawBarEnd: int,
    notesU: list[NoteEvent],
    step: int,
    gridName: GridName,
    curEndDiv: int | None = None,
) -> bool:
    prevStepFloor = max(step, _GRID_STEPS[chords[runStart - 1][2]]) if runStart > 0 else step
    if runStart > 0 and chords[runStart - 1][0] >= rawBarStart:
        floorDiv = chords[runStart - 1][0] + prevStepFloor
    else:
        floorDiv = rawBarStart
    nRun = len(chords) - runStart
    neededSpan = (nRun + 1) * step
    if rawBarEnd - floorDiv < neededSpan:
        return False
    packStart = (max(floorDiv, rawBarEnd - neededSpan) // step) * step
    if packStart < floorDiv:
        packStart += step
    if packStart + neededSpan > rawBarEnd:
        return False
    for rk in range(nRun):
        oldS, oldE, _og, oldNs = chords[runStart + rk]
        nsP = packStart + rk * step
        nextSlotStart = packStart + (rk + 1) * step
        preservedE = min(nextSlotStart, nsP + max(step, oldE - oldS))
        chords[runStart + rk] = (nsP, max(nsP + step, preservedE), gridName, oldNs)
    sDiv = packStart + nRun * step
    lastEnd = max(sDiv + step, curEndDiv) if curEndDiv is not None else (sDiv + step)
    chords.append((sDiv, lastEnd, gridName, notesU))
    return True


def _tryPackTrailing32ndRun(
    chords: list[_ChordSlot],
    candS: int,
    prevS: int,
    prevStep: int,
    curTMin: float,
    notesU: list[NoteEvent],
    measureDivs: int,
    beatGrids: list[GridName],
    bts: list[float],
    tempoBpm: float,
    spbFallback: float,
    curEndDiv: int | None = None,
    divGrid: MeasureDivGrid | None = None,
) -> bool:
    """In-Bar Cadenza/Scale Anti-Spillover Guard: pack trailing rapid runs cleanly inside their exact bar."""
    if measureDivs <= 0:
        return False
    curBp = (
        mapTimeToFractionalBeat(curTMin, bts, tempoBpm)
        if len(bts) >= 2
        else max(0.0, curTMin / spbFallback)
    )
    rawBarStart, rawBarEnd, _ = _barSpanDivsForBeat(curBp, measureDivs, divGrid)
    barStartBi = rawBarStart // DIVISIONS_PER_QUARTER
    lastBiBar = max(0, (rawBarEnd - 1) // DIVISIONS_PER_QUARTER)
    if not (0 <= lastBiBar < len(beatGrids) and candS >= rawBarEnd and prevS >= rawBarStart and prevStep <= 4):
        return False
    lastGrid = beatGrids[lastBiBar]
    runStart = _findRapidRunStart(chords, rawBarStart)
    nRun = len(chords) - runStart
    if lastGrid == "1/24":
        return _packRunIntoBar(chords, runStart, rawBarStart, rawBarEnd, notesU, 4, "1/24", curEndDiv=curEndDiv)
    if lastGrid != "1/32":
        return False
    nSext = sum(1 for bi in range(max(0, barStartBi), min(lastBiBar, len(beatGrids))) if beatGrids[bi] == "1/24")
    if nSext >= 2 and (nRun + 1) < 8:
        return False
    return _packRunIntoBar(chords, runStart, rawBarStart, rawBarEnd, notesU, 3, "1/32", curEndDiv=curEndDiv)


def _clampAdvanceStart(
    prevS: int,
    prevStep: int,
    eDiv: int,
    beatGrids: list[GridName],
) -> tuple[int, int, GridName]:
    """Advance a colliding chord strictly past `prevS` while staying within `[0, maxTotalDivs)`."""
    maxTotalDivs = len(beatGrids) * DIVISIONS_PER_QUARTER if beatGrids else (prevS + prevStep + 1)
    candS = prevS + prevStep
    nsDiv, _ = _snapDivToOwnBeatGrid(candS, beatGrids)
    if nsDiv <= prevS:
        nsDiv = candS
    if nsDiv >= maxTotalDivs:
        nsDiv = min(maxTotalDivs - 1, prevS + 1) if prevS < maxTotalDivs - 1 else max(0, maxTotalDivs - 1)
    destBeat = min(len(beatGrids) - 1, nsDiv // DIVISIONS_PER_QUARTER)
    ngName = beatGrids[destBeat]
    nstep = _GRID_STEPS[ngName]
    neDiv, _ = _snapDivToOwnBeatGrid(max(nsDiv + nstep, eDiv), beatGrids)
    neDiv = min(maxTotalDivs, max(nsDiv + 1, neDiv))
    return nsDiv, neDiv, ngName


def _mergeSimultaneousCollision(
    chords: list[_ChordSlot],
    prevS: int,
    prevE: int,
    prevG: GridName,
    prevNotes: list[NoteEvent],
    prevStep: int,
    eDiv: int,
    notesU: list[NoteEvent],
    beatGrids: list[GridName],
) -> None:
    """Zero-loss collision resolver: keeps colliding multi-note chords intact and bounded <= maxTotalDivs."""
    maxTotalDivs = len(beatGrids) * DIVISIONS_PER_QUARTER if beatGrids else max(prevE, eDiv)
    mergedMap = {n.midiPitch: n for n in prevNotes}
    hasPitchConflict = any(n.midiPitch in mergedMap for n in notesU)
    if not hasPitchConflict:
        for n in notesU:
            mergedMap[n.midiPitch] = n
        chords[-1] = (
            prevS,
            min(maxTotalDivs, max(prevE, eDiv)),
            prevG,
            [mergedMap[p] for p in sorted(mergedMap.keys(), reverse=True)],
        )
        return
    nsDiv, neDiv, ngName = _clampAdvanceStart(prevS, prevStep, eDiv, beatGrids)
    orderedU = sorted(notesU, key=lambda n: -n.midiPitch)
    if nsDiv > prevS:
        chords.append((nsDiv, neDiv, ngName, orderedU))
    else:
        chords[-1] = (prevS, min(maxTotalDivs, max(prevE, neDiv)), prevG, _mergeNotesByPitchKeepLoudest(prevNotes, orderedU))


def _spilledTailBeatPos(
    chords: list[_ChordSlot],
    prevS: int,
    prevNotes: list[NoteEvent],
    notesU: list[NoteEvent],
    bts: list[float],
    tempoBpm: float,
    spbFallback: float,
) -> tuple[float, float, float] | None:
    if prevS <= 0 or (prevS % DIVISIONS_PER_QUARTER) != 0 or len(prevNotes) != 1 or len(chords) < 2:
        return None
    targetBeat = prevS // DIVISIONS_PER_QUARTER
    if chords[-2][0] < (targetBeat - 1) * DIVISIONS_PER_QUARTER:
        return None
    prevTMin = min(n.onsetSec for n in prevNotes)
    prevPrevTMax = max(n.onsetSec for n in chords[-2][3])
    curTMin = min(n.onsetSec for n in notesU)
    if len(bts) >= 2:
        return (
            mapTimeToFractionalBeat(prevTMin, bts, tempoBpm),
            mapTimeToFractionalBeat(prevPrevTMax, bts, tempoBpm),
            mapTimeToFractionalBeat(curTMin, bts, tempoBpm),
        )
    return prevTMin / spbFallback, prevPrevTMax / spbFallback, curTMin / spbFallback


def _tryPullSpilledTailBeforeDownbeat(
    chords: list[_ChordSlot],
    prevS: int,
    prevG: GridName,
    prevNotes: list[NoteEvent],
    eDiv: int,
    gName: GridName,
    notesU: list[NoteEvent],
    measureDivs: int,
    beatGrids: list[GridName],
    bts: list[float],
    tempoBpm: float,
    spbFallback: float,
    targetBeatFull: bool = False,
    divGrid: MeasureDivGrid | None = None,
) -> bool:
    bps = _spilledTailBeatPos(chords, prevS, prevNotes, notesU, bts, tempoBpm, spbFallback)
    if bps is None:
        return False
    prevBp, prevPrevBp, curBp = bps
    targetBeat = prevS // DIVISIONS_PER_QUARTER
    prevBeatG = beatGrids[min(len(beatGrids) - 1, max(0, targetBeat - 1))] if beatGrids else prevG
    if prevBeatG not in ("1/24", "1/32") or (prevBp - prevPrevBp) > 0.35:
        return False
    if not ((targetBeat - 0.038) <= curBp <= (targetBeat + 0.045)):
        return False
    maxTotalDivs = len(beatGrids) * DIVISIONS_PER_QUARTER if beatGrids else max(eDiv, prevS + _GRID_STEPS[gName])
    clampedE = min(maxTotalDivs, max(prevS + _GRID_STEPS[gName], eDiv))
    if divGrid is not None:
        isBarline = divToMeasureAndRel(prevS, divGrid)[1] == 0
    else:
        isBarline = measureDivs > 0 and (prevS % measureDivs) == 0
    return _applySpilledTailPlacement(
        chords,
        prevS,
        prevBp,
        targetBeat,
        prevBeatG,
        _GRID_STEPS[prevBeatG],
        prevNotes,
        clampedE,
        gName,
        notesU,
        targetBeatFull,
        isBarline=isBarline,
    )


def _resolveCollisionSlotTiming(
    chords: list[_ChordSlot],
    prevS: int,
    prevG: GridName,
    prevStep: int,
    allowFastUnchord: bool,
    bts: list[float],
    spbFallback: float,
) -> tuple[bool, int, float | None]:
    beatStart = (prevS // DIVISIONS_PER_QUARTER) * DIVISIONS_PER_QUARTER
    canStayInBeat = ((prevS + prevStep) // DIVISIONS_PER_QUARTER) == (prevS // DIVISIONS_PER_QUARTER)
    isFastGrid = prevG in ("1/24", "1/32")
    packStart = (
        _findInBeatFreeLeftPackStart(chords, beatStart, prevStep, len(chords) - 1)
        if ((not canStayInBeat) and isFastGrid)
        else -1
    )
    canUnchord = allowFastUnchord and isFastGrid and (canStayInBeat or packStart >= 0)
    slotDurSec = (_localSpb(prevS, bts, spbFallback, validated=True) / float(_GRID_SUBDIVS[prevG])) if canUnchord else None
    return canStayInBeat, packStart, slotDurSec


def _appendResolvedGroup(
    chords: list[_ChordSlot],
    sDiv: int,
    eDiv: int,
    gName: GridName,
    notesU: list[NoteEvent],
    measureDivs: int,
    beatGrids: list[GridName],
    bts: list[float],
    tempoBpm: float,
    spbFallback: float,
    allowFastUnchord: bool = True,
    targetBeatFull: bool = False,
    divGrid: MeasureDivGrid | None = None,
) -> None:
    maxTotalDivs = len(beatGrids) * DIVISIONS_PER_QUARTER if beatGrids else max(eDiv, sDiv + 1)
    if not chords or sDiv > chords[-1][0]:
        clampedS = min(sDiv, max(0, maxTotalDivs - 1))
        clampedE = min(maxTotalDivs, max(clampedS + 1, eDiv))
        chords.append((clampedS, clampedE, gName, notesU))
        return
    prevS, prevE, prevG, prevNotes = chords[-1]
    prevStep = _GRID_STEPS[prevG]
    canStayInBeat, packStart, slotDurSec = _resolveCollisionSlotTiming(
        chords, prevS, prevG, prevStep, allowFastUnchord, bts, spbFallback,
    )
    locSpb = _localSpb(prevS, bts, spbFallback, validated=True)
    isSeq, curTMin = _isSequentialCollision(prevNotes, notesU, slotDurSec=slotDurSec, localSpb=locSpb)
    if not isSeq:
        _mergeSimultaneousCollision(
            chords, prevS, prevE, prevG, prevNotes, prevStep, eDiv, notesU, beatGrids,
        )
        return
    if sDiv == prevS and _tryPullSpilledTailBeforeDownbeat(
        chords,
        prevS,
        prevG,
        prevNotes,
        eDiv,
        gName,
        notesU,
        measureDivs,
        beatGrids,
        bts,
        tempoBpm,
        spbFallback,
        targetBeatFull=targetBeatFull,
        divGrid=divGrid,
    ):
        return
    if (not canStayInBeat) and packStart >= 0:
        _leftPackBeatSuffix(chords, packStart, len(chords) - 1, prevStep, prevG)
        clampedE = min(maxTotalDivs, max(prevS + prevStep, eDiv))
        chords.append((prevS, clampedE, prevG, notesU))
        return
    if _tryPackTrailing32ndRun(
        chords,
        prevS + prevStep,
        prevS,
        prevStep,
        curTMin,
        notesU,
        measureDivs,
        beatGrids,
        bts,
        tempoBpm,
        spbFallback,
        curEndDiv=eDiv,
        divGrid=divGrid,
    ):
        return
    nsDiv, neDiv, ngName = _clampAdvanceStart(prevS, prevStep, eDiv, beatGrids)
    chords.append((nsDiv, neDiv, ngName, notesU))


def _computeBeatClusterCountsAndRem(
    clusters: list[list[_RawSlot]],
    beatGrids: list[GridName],
) -> tuple[dict[int, int], list[int]]:
    beats: list[int] = []
    counts: dict[int, int] = {}
    for cl in clusters:
        if not cl:
            beats.append(-1)
            continue
        anchor = max(cl, key=lambda x: x[2].velocity)
        sDiv, _ = _snapDivToOwnBeatGrid(anchor[3], beatGrids)
        bIdx = sDiv // DIVISIONS_PER_QUARTER
        beats.append(bIdx)
        counts[bIdx] = counts.get(bIdx, 0) + 1
    rem: list[int] = [0] * len(clusters)
    seen: dict[int, int] = {}
    for idx in range(len(clusters) - 1, -1, -1):
        bIdx = beats[idx]
        if bIdx >= 0:
            seen[bIdx] = seen.get(bIdx, 0) + 1
            rem[idx] = seen[bIdx]
    return counts, rem


def _collapseClustersToChords(
    clusters: list[list[_RawSlot]],
    measureDivs: int,
    beatGrids: list[GridName],
    bts: list[float],
    tempoBpm: float,
    spbFallback: float,
    divGrid: MeasureDivGrid | None = None,
) -> list[_ChordSlot]:
    if not clusters:
        return []
    _validateBeatTimesSec(bts)
    beatCounts, remInBeat = _computeBeatClusterCountsAndRem(clusters, beatGrids)
    chords: list[_ChordSlot] = []
    for clIdx, cl in enumerate(clusters):
        if not cl:
            continue
        anchor = max(cl, key=lambda x: x[2].velocity)
        sDiv, gName = _snapDivToOwnBeatGrid(anchor[3], beatGrids)
        sDiv, gName = _guardBarlineScaleSpillover(
            cl, anchor, sDiv, gName, chords, measureDivs, beatGrids, bts, tempoBpm, divGrid=divGrid,
        )
        gsDiv, geDiv, ggName, notesU = _dedupClusterByPitch(cl, sDiv, gName, beatGrids)
        bIdx = gsDiv // DIVISIONS_PER_QUARTER
        subdivs = _GRID_SUBDIVS[ggName]
        allowFast = beatCounts.get(bIdx, 0) <= subdivs
        targetFull = remInBeat[clIdx] >= subdivs
        _appendResolvedGroup(
            chords,
            gsDiv,
            geDiv,
            ggName,
            notesU,
            measureDivs,
            beatGrids,
            bts,
            tempoBpm,
            spbFallback,
            allowFastUnchord=allowFast,
            targetBeatFull=targetFull,
            divGrid=divGrid,
        )
    return chords
