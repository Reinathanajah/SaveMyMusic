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
    if minDp not in (1, 2) or dt < 0.012:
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
    """Adaptive pitch-motion-aware chord window preserving 2nd/Maj7 chords, rapid stepwise runs, and repeats."""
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
        # Preserve sustained rolled multi-note Maj7/added-2nd chords while keeping rapid scales separate
        isSustainedChord = (
            len(curCluster) >= 2
            and dt <= 0.032
            and (nextItem[1] - nextItem[0]) >= 0.14
            and all((x[1] - x[0]) >= 0.14 for x in curCluster)
        )
        return isSustainedChord
    return not _isFastShortMelodicPair(curCluster, nextItem, dt, minDp)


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
    """Left-align 4-5 attack 1/24 beats when slot @0 is empty and first attack is <= 0.28 beat late."""
    baseDiv = bIdx * DIVISIONS_PER_QUARTER
    firstCl = aligned[cIndices[0]]
    if firstCl[0][3] <= baseDiv or (clBeats[cIndices[0]] - bIdx) > 0.28:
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
    """Verify attacks genuinely approximate uniform `[0, 1/kReq, ..., (kReq-1)/kReq]` (protect syncopation/rests)."""
    fracs = [clBeats[ci] - bIdx for ci in cIndices]
    idealStep = 1.0 / float(kReq)
    if fracs[0] > min(0.18, 0.90 * idealStep):
        return False
    maxDev = max(abs(fracs[k] - k * idealStep) for k in range(kReq))
    return maxDev <= min(0.14, 0.52 * idealStep)


def _alignEqualCardinalityBeatClusters(
    clusters: list[list[_RawSlot]],
    beatGrids: list[GridName],
    beatTimesSec: list[float],
    tempoBpm: float,
    beatsPerMeasure: int = 4,
) -> list[list[_RawSlot]]:
    """Snap exact-cardinality sextuplet/triplet/32nd beats onto exact equal slots without flattening syncopation."""
    _ = beatsPerMeasure
    if not clusters or not beatGrids:
        return clusters
    clBeats, byBeat = _bucketClustersByBeat(clusters, len(beatGrids), beatTimesSec, tempoBpm)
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
        if not _isUniformSubdivisionBeat(cIndices, clBeats, bIdx, kReq):
            continue
        baseDiv = bIdx * DIVISIONS_PER_QUARTER
        for slotK, ci in enumerate(cIndices):
            sNew = baseDiv + slotK * step
            eMin = sNew + step
            aligned[ci] = [
                (t0, t1, ne, sNew, max(eMin, oldE) if (oldE - sNew) >= 2 * step else eMin, gName)
                for t0, t1, ne, _oldS, oldE, _oldG in aligned[ci]
            ]
    return aligned


def _localSpb(absDiv: int, bts: list[float], spbFallback: float) -> float:
    if len(bts) >= 2:
        for idx, tVal in enumerate(bts):
            if not math.isfinite(tVal):
                raise ValueError(f"Non-finite beatTimesSec[{idx}] = {tVal!r}")
            if idx > 0 and float(tVal) <= float(bts[idx - 1]):
                raise ValueError(f"Non-monotonic beatTimesSec at idx {idx}: {tVal} <= {bts[idx - 1]}")
        b = min(len(bts) - 2, max(0, absDiv // DIVISIONS_PER_QUARTER))
        return max(0.12, float(bts[b + 1] - bts[b]))
    return max(0.12, float(spbFallback))


def _activeSustainEndSec(
    t0: float,
    pedSpans: list[tuple[float, float]],
    offsetSec: float | None = None,
) -> float | None:
    """Return latest sustain pedal release active before/at note release (no +160ms future lookahead)."""
    if offsetSec is None:
        maxStart = t0 + 0.03
    elif offsetSec >= t0 + 0.08:
        maxStart = max(offsetSec, min(offsetSec + 0.06, t0 + 0.14))
    else:
        maxStart = min(offsetSec + 0.03, t0 + 0.14)
    bestEnd: float | None = None
    for ps, pe in pedSpans:
        if ps <= maxStart and pe >= t0 + 0.02:
            bestEnd = pe if bestEnd is None else max(bestEnd, pe)
    return bestEnd


def _groupOnsetClusters(rawSlots: list[_RawSlot]) -> list[list[_RawSlot]]:
    if not rawSlots:
        return []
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
    """Keep rapid stepwise scale notes whose true raw onset precedes a barline inside their exact measure."""
    if len(cl) != 1 or anchor[2].durationSec >= 0.14 or len(bts) < 2 or measureDivs <= 0:
        return sDiv, gName
    beatsPerBar = float(measureDivs) / float(DIVISIONS_PER_QUARTER)
    rawBpA = mapTimeToFractionalBeat(anchor[0], bts, tempoBpm)
    rawBarA = int(math.floor(max(0.0, rawBpA) / beatsPerBar))
    barEndA = (rawBarA + 1) * measureDivs
    lastBIdx = max(0, (barEndA - 1) // DIVISIONS_PER_QUARTER)
    lastBeatIs32nd = (0 <= lastBIdx < len(beatGrids)) and (beatGrids[lastBIdx] == "1/32")
    barTNext = _interpBarTimeSec(bts, float(rawBarA + 1) * beatsPerBar)
    if not (lastBeatIs32nd and sDiv == barEndA and barTNext is not None):
        return sDiv, gName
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
    if not cl:
        return []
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
    return [(sDiv, eDiv, gName, notesU)]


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
    prevTMin = min(n.onsetSec for n in prevNotes)
    prevTMean = sum(n.onsetSec for n in prevNotes) / float(len(prevNotes))
    curTMin = min(n.onsetSec for n in notesU)
    curTMean = sum(n.onsetSec for n in notesU) / float(len(notesU))
    dtSep = curTMin - prevTMin
    if dtSep >= 0.045 or (curTMean - prevTMean) >= 0.038:
        return True, curTMin
    prevByP = {n.midiPitch: n for n in prevNotes}
    samePDts = [
        abs(n.onsetSec - prevByP[n.midiPitch].onsetSec)
        for n in notesU
        if n.midiPitch in prevByP
    ]
    if samePDts and max(samePDts) >= 0.020:
        return True, curTMin
    return _isFastStepwisePair(prevNotes, notesU, curTMin - max(n.onsetSec for n in prevNotes)), curTMin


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


def _isBar124Consensus(beatGrids: list[GridName], barStartBi: int, lastBiBar: int) -> bool:
    return sum(1 for bi in range(max(0, barStartBi), min(lastBiBar, len(beatGrids))) if beatGrids[bi] == "1/24") >= 2


def _packRunIntoBar(
    chords: list[_ChordSlot],
    runStart: int,
    rawBarStart: int,
    rawBarEnd: int,
    notesU: list[NoteEvent],
    step: int,
    gridName: GridName,
    beatGrids: list[GridName],
    curEndDiv: int | None = None,
) -> bool:
    _ = beatGrids  # Never mutate shared beatGrids in-place (prevents cross-voice WAW/WAR hazard)
    prevStepFloor = max(step, _GRID_STEPS[chords[runStart - 1][2]]) if runStart > 0 else step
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
) -> bool:
    """In-Bar Cadenza/Scale Anti-Spillover Guard: pack trailing rapid runs cleanly inside their exact bar."""
    if measureDivs <= 0:
        return False
    curBp = (
        mapTimeToFractionalBeat(curTMin, bts, tempoBpm)
        if len(bts) >= 2
        else max(0.0, curTMin / spbFallback)
    )
    beatsPerBar = float(measureDivs) / float(DIVISIONS_PER_QUARTER)
    rawBarIdx = int(math.floor(max(0.0, curBp) / beatsPerBar))
    rawBarStart = rawBarIdx * measureDivs
    rawBarEnd = (rawBarIdx + 1) * measureDivs
    barStartBi = rawBarStart // DIVISIONS_PER_QUARTER
    lastBiBar = max(0, (rawBarEnd - 1) // DIVISIONS_PER_QUARTER)
    if not (0 <= lastBiBar < len(beatGrids) and candS >= rawBarEnd and prevS >= rawBarStart and prevStep <= 4):
        return False
    lastGrid = beatGrids[lastBiBar]
    runStart = _findRapidRunStart(chords, rawBarStart)
    nRun = len(chords) - runStart
    if lastGrid == "1/24":
        return _packRunIntoBar(chords, runStart, rawBarStart, rawBarEnd, notesU, 4, "1/24", beatGrids, curEndDiv=curEndDiv)
    if lastGrid != "1/32":
        return False
    if _isBar124Consensus(beatGrids, barStartBi, lastBiBar) and (nRun + 1) < 8:
        return False
    return _packRunIntoBar(chords, runStart, rawBarStart, rawBarEnd, notesU, 3, "1/32", beatGrids, curEndDiv=curEndDiv)


def _clampAdvanceStart(
    prevS: int, prevStep: int, eDiv: int, beatGrids: list[GridName]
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
        chords[-1] = (prevS, min(maxTotalDivs, max(prevE, neDiv)), prevG, prevNotes + orderedU)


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
    maxTotalDivs = len(beatGrids) * DIVISIONS_PER_QUARTER if beatGrids else max(eDiv, sDiv + 1)
    if not chords or sDiv > chords[-1][0]:
        clampedS = min(sDiv, max(0, maxTotalDivs - 1))
        clampedE = min(maxTotalDivs, max(clampedS + 1, eDiv))
        chords.append((clampedS, clampedE, gName, notesU))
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
        chords, candS, prevS, prevStep, curTMin, notesU, measureDivs, beatGrids, bts, tempoBpm, spbFallback, curEndDiv=eDiv
    ):
        return
    nsDiv, neDiv, ngName = _clampAdvanceStart(prevS, prevStep, eDiv, beatGrids)
    chords.append((nsDiv, neDiv, ngName, notesU))


def _collapseClustersToChords(
    clusters: list[list[_RawSlot]],
    measureDivs: int,
    beatGrids: list[GridName],
    bts: list[float],
    tempoBpm: float,
    spbFallback: float,
) -> list[_ChordSlot]:
    if not clusters:
        return []
    chords: list[_ChordSlot] = []
    for cl in clusters:
        if not cl:
            continue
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
