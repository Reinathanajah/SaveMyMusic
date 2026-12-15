from __future__ import annotations

import math

from engine.conductor.GridViterbiDP import (
    DIVISIONS_PER_QUARTER,
    GridName,
    _GRID_STEPS,
    _snapDivToOwnBeatGrid,
)
from engine.Schema import NoteEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat

_RawSlot = tuple[float, float, NoteEvent, int, int, GridName]
_ChordSlot = tuple[int, int, GridName, list[NoteEvent]]


def _isTightStepwiseScalePair(
    curCluster: list[_RawSlot],
    nextItem: _RawSlot,
    pNext: int,
    dt: float,
    minDp: int,
) -> bool:
    if minDp not in (1, 2) or dt < 0.008:
        return False
    durNext = nextItem[1] - nextItem[0]
    durNear = min(x[1] - x[0] for x in curCluster if abs(pNext - x[2].midiPitch) in (1, 2))
    return durNext < 0.095 and durNear < 0.095


def _isFastShortMelodicPair(
    curCluster: list[_RawSlot],
    nextItem: _RawSlot,
    dt: float,
    minDp: int,
) -> bool:
    if len(curCluster) != 1 or dt < 0.020 or minDp > 4:
        return False
    durPrev = curCluster[0][1] - curCluster[0][0]
    durNext = nextItem[1] - nextItem[0]
    return durPrev < 0.115 and durNext < 0.115


def _shouldMergeIntoChord(curCluster: list[_RawSlot], nextItem: _RawSlot) -> bool:
    """Adaptive pitch-motion-aware chord window preserving rapid stepwise runs and repeated pitches."""
    dt = nextItem[0] - curCluster[0][0]
    if dt > 0.042:
        return False
    pNext = nextItem[2].midiPitch
    if any(x[2].midiPitch == pNext for x in curCluster):
        return False
    minDp = min(abs(pNext - x[2].midiPitch) for x in curCluster)
    if dt <= 0.016:
        return not _isTightStepwiseScalePair(curCluster, nextItem, pNext, dt, minDp)
    if minDp in (1, 2):
        return False
    return not _isFastShortMelodicPair(curCluster, nextItem, dt, minDp)


def _bucketClustersByBeat(
    clusters: list[list[_RawSlot]],
    nBeats: int,
    beatTimesSec: list[float],
    tempoBpm: float,
    beatsPerMeasure: int = 4,
) -> tuple[list[float], dict[int, list[int]]]:
    useDynamic = len(beatTimesSec) >= 2
    spb = 60.0 / max(20.0, float(tempoBpm))
    clBeats: list[float] = []
    byBeat: dict[int, list[int]] = {}
    bpbI = max(1, int(beatsPerMeasure))
    for ci, cl in enumerate(clusters):
        tRep = float(cl[0][0])
        bp = (
            mapTimeToFractionalBeat(tRep, beatTimesSec, tempoBpm)
            if useDynamic
            else max(0.0, tRep / spb)
        )
        clBeats.append(bp)
        bIdx = max(0, min(nBeats - 1, int(math.floor(bp + 0.045))))
        byBeat.setdefault(bIdx, []).append(ci)
    return clBeats, byBeat


def _leftAlignLeadingSextupletBeat(
    aligned: list[list[_RawSlot]],
    cIndices: list[int],
    clBeats: list[float],
    bIdx: int,
) -> None:
    """Left-align 5-attack 1/24 beats when slot @0 is empty and first attack is <= 0.22 beat late."""
    baseDiv = bIdx * DIVISIONS_PER_QUARTER
    firstCl = aligned[cIndices[0]]
    if firstCl[0][3] <= baseDiv or (clBeats[cIndices[0]] - bIdx) > 0.28:
        return
    usedSlots: list[int] = [0]
    for ci in cIndices[1:]:
        rawK = max(usedSlots[-1] + 1, min(5, int(round((clBeats[ci] - bIdx) * 6.0))))
        usedSlots.append(rawK)
    for kIdx in range(len(usedSlots) - 2, -1, -1):
        if usedSlots[kIdx] >= usedSlots[kIdx + 1]:
            usedSlots[kIdx] = max(0, usedSlots[kIdx + 1] - 1)
    for slotK, ci in zip(usedSlots, cIndices):
        sNew = baseDiv + slotK * 4
        eMin = sNew + 4
        aligned[ci] = [
            (t0, t1, ne, sNew, max(eMin, oldE) if (oldE - sNew) >= 12 else eMin, "1/24")
            for t0, t1, ne, _oldS, oldE, _oldG in aligned[ci]
        ]


def _alignEqualCardinalityBeatClusters(
    clusters: list[list[_RawSlot]],
    beatGrids: list[GridName],
    beatTimesSec: list[float],
    tempoBpm: float,
    beatsPerMeasure: int = 4,
) -> list[list[_RawSlot]]:
    """Snap exact-cardinality sextuplet/triplet/32nd beats onto exact equal slots."""
    if not clusters or not beatGrids:
        return clusters
    clBeats, byBeat = _bucketClustersByBeat(clusters, len(beatGrids), beatTimesSec, tempoBpm, beatsPerMeasure)
    expectedCard: dict[GridName, tuple[int, int]] = {"1/24": (6, 4), "1/12": (3, 8), "1/32": (8, 3)}
    aligned = [list(cl) for cl in clusters]
    for bIdx, cIndices in byBeat.items():
        gName = beatGrids[bIdx]
        if gName not in expectedCard:
            continue
        kReq, step = expectedCard[gName]
        if gName == "1/24" and len(cIndices) in (4, 5):
            _leftAlignLeadingSextupletBeat(aligned, cIndices, clBeats, bIdx)
            continue
        if len(cIndices) != kReq or (clBeats[cIndices[-1]] - clBeats[cIndices[0]]) < 0.42:
            continue
        baseDiv = bIdx * DIVISIONS_PER_QUARTER
        for slotK, ci in enumerate(cIndices):
            sNew = baseDiv + slotK * step
            eMin = sNew + step
            aligned[ci] = [
                (t0, t1, ne, sNew, max(eMin, oldE) if (oldE - sNew) >= 3 * step else eMin, gName)
                for t0, t1, ne, _oldS, oldE, _oldG in aligned[ci]
            ]
    return aligned


def _localSpb(absDiv: int, bts: list[float], spbFallback: float) -> float:
    if len(bts) >= 2:
        b = min(len(bts) - 2, max(0, absDiv // DIVISIONS_PER_QUARTER))
        return max(0.18, float(bts[b + 1] - bts[b]))
    return spbFallback


def _activeSustainEndSec(t0: float, pedSpans: list[tuple[float, float]]) -> float | None:
    bestEnd: float | None = None
    for ps, pe in pedSpans:
        if ps > t0 + 0.16:
            break
        if ps <= t0 + 0.16 and pe >= t0 + 0.08:
            bestEnd = pe if bestEnd is None else max(bestEnd, pe)
    return bestEnd


def _groupOnsetClusters(rawSlots: list[_RawSlot]) -> list[list[_RawSlot]]:
    clusters: list[list[_RawSlot]] = []
    cur = [rawSlots[0]]
    for item in rawSlots[1:]:
        if _shouldMergeIntoChord(cur, item):
            cur.append(item)
        else:
            clusters.append(cur)
            cur = [item]
    clusters.append(cur)
    return clusters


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
) -> tuple[int, GridName]:
    """Keep rapid stepwise scale notes whose true raw onset precedes a barline inside their measure."""
    if len(cl) != 1 or anchor[2].durationSec >= 0.14 or len(bts) < 2:
        return sDiv, gName
    bpbI = max(1, measureDivs // DIVISIONS_PER_QUARTER)
    rawBpA = mapTimeToFractionalBeat(anchor[0], bts, tempoBpm)
    rawBarA = int(math.floor(max(0.0, rawBpA) / float(bpbI)))
    barEndA = (rawBarA + 1) * measureDivs
    lastBIdx = (rawBarA + 1) * bpbI - 1
    lastBeatIs32nd = (0 <= lastBIdx < len(beatGrids)) and (beatGrids[lastBIdx] == "1/32")
    if not (lastBeatIs32nd and sDiv == barEndA and (rawBarA + 1) * bpbI < len(bts)):
        return sDiv, gName
    barTNext = bts[(rawBarA + 1) * bpbI]
    hasRapidPrev = (
        bool(chords) and chords[-1][0] >= rawBarA * measureDivs and _GRID_STEPS[chords[-1][2]] <= 4
    )
    if (barTNext - anchor[0]) >= 0.015 and hasRapidPrev:
        return max(rawBarA * measureDivs, barEndA - 3), "1/32"
    return sDiv, gName


def _dedupClusterByPitch(
    cl: list[_RawSlot],
    sDiv: int,
    gName: GridName,
    beatGrids: list[GridName],
) -> list[_ChordSlot]:
    step = _GRID_STEPS[gName]
    byPitch: dict[int, tuple[int, NoteEvent]] = {}
    overflowSamePitch: list[tuple[int, NoteEvent]] = []
    for _, _, ne, _, eD, _ in cl:
        eClamped = max(sDiv + step, eD)
        if ne.midiPitch not in byPitch:
            byPitch[ne.midiPitch] = (eClamped, ne)
        elif abs(ne.onsetSec - byPitch[ne.midiPitch][1].onsetSec) >= 0.020:
            overflowSamePitch.append((eClamped, ne))
        elif eClamped > byPitch[ne.midiPitch][0]:
            byPitch[ne.midiPitch] = (eClamped, ne)

    endDivs = sorted(v[0] for v in byPitch.values())
    eDiv, _ = _snapDivToOwnBeatGrid(max(sDiv + step, endDivs[len(endDivs) // 2]), beatGrids)
    if eDiv <= sDiv:
        eDiv = sDiv + step
    notesU = [byPitch[p][1] for p in sorted(byPitch.keys(), reverse=True)]
    pending: list[_ChordSlot] = [(sDiv, eDiv, gName, notesU)]
    for ovE, ovN in overflowSamePitch:
        pending.append((sDiv + step, max(sDiv + 2 * step, ovE), gName, [ovN]))
    return pending


def _isFastStepwisePair(prevNotes: list[NoteEvent], notesU: list[NoteEvent], dtSep: float) -> bool:
    stepNeighborDts = [
        abs(a.onsetSec - b.onsetSec)
        for a in notesU
        for b in prevNotes
        if abs(a.midiPitch - b.midiPitch) in (1, 2)
    ]
    if stepNeighborDts and max(stepNeighborDts) >= 0.012:
        return True
    if dtSep < 0.017 or len(prevNotes) != 1 or len(notesU) != 1:
        return False
    minDpSep = min(abs(a.midiPitch - b.midiPitch) for a in notesU for b in prevNotes)
    return prevNotes[0].durationSec < 0.115 and notesU[0].durationSec < 0.115 and minDpSep <= 4


def _isSequentialCollision(prevNotes: list[NoteEvent], notesU: list[NoteEvent]) -> tuple[bool, float]:
    prevTMax = max(n.onsetSec for n in prevNotes)
    curTMin = min(n.onsetSec for n in notesU)
    dtSep = curTMin - prevTMax
    if dtSep >= 0.045:
        return True, curTMin
    prevByP = {n.midiPitch: n for n in prevNotes}
    samePDts = [
        abs(n.onsetSec - prevByP[n.midiPitch].onsetSec)
        for n in notesU
        if n.midiPitch in prevByP
    ]
    if samePDts and max(samePDts) >= 0.020:
        return True, curTMin
    return _isFastStepwisePair(prevNotes, notesU, dtSep), curTMin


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


def _isBar124Consensus(beatGrids: list[GridName], rawBarIdx: int, bpbInt: int, lastBiBar: int) -> bool:
    barStartBi = rawBarIdx * bpbInt
    return sum(1 for bi in range(barStartBi, min(lastBiBar, len(beatGrids))) if beatGrids[bi] == "1/24") >= 2


def _packRunIntoBar(
    chords: list[_ChordSlot],
    runStart: int,
    rawBarStart: int,
    rawBarEnd: int,
    notesU: list[NoteEvent],
    step: int,
    gridName: GridName,
    beatGrids: list[GridName],
) -> bool:
    prevStepFloor = max(step, _GRID_STEPS[chords[runStart - 1][2]]) if step == 3 else step
    floorDiv = (
        chords[runStart - 1][0] + prevStepFloor
        if (runStart > 0 and chords[runStart - 1][0] >= rawBarStart)
        else rawBarStart
    )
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
        _oldS, _oldE, _og, oldNs = chords[runStart + rk]
        nsP = packStart + rk * step
        chords[runStart + rk] = (nsP, nsP + step, gridName, oldNs)
    sDiv = packStart + nRun * step
    chords.append((sDiv, sDiv + step, gridName, notesU))
    for bi in range(packStart // DIVISIONS_PER_QUARTER, min(len(beatGrids), rawBarEnd // DIVISIONS_PER_QUARTER)):
        beatGrids[bi] = gridName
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
) -> bool:
    """In-Bar Cadenza/Scale Anti-Spillover Guard: pack trailing rapid runs cleanly inside their bar."""
    curBp = (
        mapTimeToFractionalBeat(curTMin, bts, tempoBpm)
        if len(bts) >= 2
        else max(0.0, curTMin / spbFallback)
    )
    bpbInt = max(1, measureDivs // DIVISIONS_PER_QUARTER)
    rawBarIdx = int(math.floor(max(0.0, curBp) / float(bpbInt)))
    rawBarEnd = (rawBarIdx + 1) * measureDivs
    rawBarStart = rawBarIdx * measureDivs
    lastBiBar = (rawBarIdx + 1) * bpbInt - 1
    if not (0 <= lastBiBar < len(beatGrids) and candS >= rawBarEnd and prevS >= rawBarStart and prevStep <= 4):
        return False
    lastGrid = beatGrids[lastBiBar]
    runStart = _findRapidRunStart(chords, rawBarStart)
    nRun = len(chords) - runStart
    if lastGrid == "1/24":
        return _packRunIntoBar(chords, runStart, rawBarStart, rawBarEnd, notesU, 4, "1/24", beatGrids)
    if lastGrid != "1/32":
        return False
    if _isBar124Consensus(beatGrids, rawBarIdx, bpbInt, lastBiBar) and (nRun + 1) < 8:
        return False
    return _packRunIntoBar(chords, runStart, rawBarStart, rawBarEnd, notesU, 3, "1/32", beatGrids)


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
    mergedMap = {n.midiPitch: n for n in prevNotes}
    extraSameP: list[NoteEvent] = []
    for n in notesU:
        if n.midiPitch not in mergedMap:
            mergedMap[n.midiPitch] = n
        elif abs(n.onsetSec - mergedMap[n.midiPitch].onsetSec) >= 0.015:
            extraSameP.append(n)
    chords[-1] = (
        prevS,
        max(prevE, eDiv),
        prevG,
        [mergedMap[p] for p in sorted(mergedMap.keys(), reverse=True)],
    )
    if extraSameP:
        nsDiv, ngName = _snapDivToOwnBeatGrid(prevS + prevStep, beatGrids)
        if nsDiv <= prevS:
            nsDiv = prevS + prevStep
        nstep = _GRID_STEPS[ngName]
        chords.append((nsDiv, nsDiv + nstep, ngName, extraSameP))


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
) -> None:
    if not chords or sDiv > chords[-1][0]:
        chords.append((sDiv, eDiv, gName, notesU))
        return
    prevS, prevE, prevG, prevNotes = chords[-1]
    prevStep = _GRID_STEPS[prevG]
    isSeq, curTMin = _isSequentialCollision(prevNotes, notesU)
    if not isSeq:
        _mergeSimultaneousCollision(
            chords, prevS, prevE, prevG, prevNotes, prevStep, eDiv, notesU, beatGrids
        )
        return
    candS = prevS + prevStep
    if _tryPackTrailing32ndRun(
        chords, candS, prevS, prevStep, curTMin, notesU, measureDivs, beatGrids, bts, tempoBpm, spbFallback
    ):
        return
    sDiv, gName = _snapDivToOwnBeatGrid(candS, beatGrids)
    step = _GRID_STEPS[gName]
    if sDiv <= prevS:
        sDiv = prevS + prevStep
    eDiv, _ = _snapDivToOwnBeatGrid(max(sDiv + step, eDiv), beatGrids)
    if eDiv <= sDiv:
        eDiv = sDiv + step
    chords.append((sDiv, eDiv, gName, notesU))


def _collapseClustersToChords(
    clusters: list[list[_RawSlot]],
    measureDivs: int,
    beatGrids: list[GridName],
    bts: list[float],
    tempoBpm: float,
    spbFallback: float,
) -> list[_ChordSlot]:
    chords: list[_ChordSlot] = []
    for cl in clusters:
        anchor = max(cl, key=lambda x: x[2].velocity)
        sDiv, gName = _snapDivToOwnBeatGrid(anchor[3], beatGrids)
        sDiv, gName = _guardBarlineScaleSpillover(
            cl, anchor, sDiv, gName, chords, measureDivs, beatGrids, bts, tempoBpm
        )
        for gsDiv, geDiv, ggName, notesU in _dedupClusterByPitch(cl, sDiv, gName, beatGrids):
            _appendResolvedGroup(
                chords, gsDiv, geDiv, ggName, notesU, measureDivs, beatGrids, bts, tempoBpm, spbFallback
            )
    return chords
