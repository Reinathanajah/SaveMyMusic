from __future__ import annotations

import math

from engine.conductor.ChordClusterMerger import (  # noqa: F401
    _ChordSlot,
    _RawSlot,
    _absorbInteriorLateChordTones,
    _alignEqualCardinalityBeatClusters,
    _applySpilledTailPlacement,
    _bucketClustersByBeat,
    _findInBeatFreeLeftPackStart,
    _isUniformSubdivisionBeat,
    _leftAlignLeadingSextupletBeat,
    _leftPackBeatSuffix,
    _localMedianIoiSec,
    _mergeNotesByPitchKeepLoudest,
    _shouldMergeIntoChord,
)
from engine.conductor.ChordClusterSSOT import computePreClusteredLocalIoi
from engine.conductor.GridViterbiDP import (
    DIVISIONS_PER_QUARTER,
    GridName,
    _GRID_STEPS,
    _GRID_SUBDIVS,
    _snapDivToOwnBeatGrid,
)
from engine.Schema import NoteEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat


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


def _groupOnsetClusters(
    rawSlots: list[_RawSlot], beatTimesSec: list[float] | None = None, spbFallback: float = 0.5,
) -> list[list[_RawSlot]]:
    if not rawSlots:
        return []
    bts = beatTimesSec or []
    slotSpbs = [_localSpb(x[3], bts, spbFallback) for x in rawSlots]
    medSpb = sorted(slotSpbs)[len(slotSpbs) // 2]
    iois = computePreClusteredLocalIoi([x[0] for x in rawSlots], [x[2].midiPitch for x in rawSlots], localSpb=medSpb)
    clusters: list[list[_RawSlot]] = []
    cur = [rawSlots[0]]
    for idx, item in enumerate(rawSlots[1:], start=1):
        if _shouldMergeIntoChord(cur, item, localMedIoi=iois[idx], localSpb=slotSpbs[idx]):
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


def _isFastStepwisePair(prevNotes: list[NoteEvent], notesU: list[NoteEvent], dtSep: float, localSpb: float = 0.5) -> bool:
    stepNeighborDts = [abs(a.onsetSec - b.onsetSec) for a in notesU for b in prevNotes if abs(a.midiPitch - b.midiPitch) in (1, 2)]
    if stepNeighborDts and max(stepNeighborDts) >= min(0.012, 0.036 * localSpb):
        if not (len(prevNotes) >= 2 and max(stepNeighborDts) <= min(0.032, 0.14 * localSpb)):
            return True
    if dtSep < min(0.017, 0.048 * localSpb) or len(prevNotes) != 1 or len(notesU) != 1:
        return False
    minDpSep, shortLim = abs(notesU[0].midiPitch - prevNotes[0].midiPitch), min(0.115, 0.25 * localSpb)
    ov = min(prevNotes[0].offsetSec, notesU[0].offsetSec) - max(prevNotes[0].onsetSec, notesU[0].onsetSec)
    ovRatio = max(0.0, ov) / max(1e-4, min(prevNotes[0].durationSec, notesU[0].durationSec))
    return prevNotes[0].durationSec < shortLim and notesU[0].durationSec < shortLim and minDpSep <= 2 and ovRatio < 0.25


def _isFastSlotCollision(prevNotes: list[NoteEvent], notesU: list[NoteEvent], dtSep: float, slotDurSec: float | None) -> bool:
    if slotDurSec is None:
        return False
    if len(prevNotes) == 1 and len(notesU) == 1:
        return dtSep >= max(0.012, 0.25 * slotDurSec)
    gapFromLast = min(n.onsetSec for n in notesU) - max(n.onsetSec for n in prevNotes)
    return gapFromLast >= max(0.018, 0.30 * slotDurSec)


def _isSequentialCollision(
    prevNotes: list[NoteEvent], notesU: list[NoteEvent], slotDurSec: float | None = None, localSpb: float = 0.5,
) -> tuple[bool, float]:
    prevTMin, prevTMean = min(n.onsetSec for n in prevNotes), sum(n.onsetSec for n in prevNotes) / float(len(prevNotes))
    curTMin, curTMean = min(n.onsetSec for n in notesU), sum(n.onsetSec for n in notesU) / float(len(notesU))
    dtSep = curTMin - prevTMin
    if dtSep >= min(0.045, 0.16 * localSpb) or (curTMean - prevTMean) >= min(0.038, 0.14 * localSpb):
        return True, curTMin
    if _isFastSlotCollision(prevNotes, notesU, dtSep, slotDurSec):
        return True, curTMin
    prevByP = {n.midiPitch: n for n in prevNotes}
    samePDts = [abs(n.onsetSec - prevByP[n.midiPitch].onsetSec) for n in notesU if n.midiPitch in prevByP]
    if samePDts and max(samePDts) >= min(0.020, 0.060 * localSpb):
        return True, curTMin
    return _isFastStepwisePair(prevNotes, notesU, curTMin - max(n.onsetSec for n in prevNotes), localSpb=localSpb), curTMin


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
    toBp = (lambda t: mapTimeToFractionalBeat(t, bts, tempoBpm)) if len(bts) >= 2 else (lambda t: t / spbFallback)
    return toBp(prevTMin), toBp(prevPrevTMax), toBp(curTMin)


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
    isBarline = measureDivs > 0 and (prevS % measureDivs) == 0
    return _applySpilledTailPlacement(
        chords, prevS, prevBp, targetBeat, prevBeatG, _GRID_STEPS[prevBeatG],
        prevNotes, clampedE, gName, notesU, targetBeatFull, isBarline=isBarline,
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
    slotDurSec = (_localSpb(prevS, bts, spbFallback) / float(_GRID_SUBDIVS[prevG])) if canUnchord else None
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
        chords, prevS, prevG, prevStep, allowFastUnchord, bts, spbFallback
    )
    locSpb = _localSpb(prevS, bts, spbFallback)
    isSeq, curTMin = _isSequentialCollision(prevNotes, notesU, slotDurSec=slotDurSec, localSpb=locSpb)
    if not isSeq:
        _mergeSimultaneousCollision(
            chords, prevS, prevE, prevG, prevNotes, prevStep, eDiv, notesU, beatGrids
        )
        return
    if sDiv == prevS and _tryPullSpilledTailBeforeDownbeat(
        chords, prevS, prevG, prevNotes, eDiv, gName, notesU, measureDivs, beatGrids, bts, tempoBpm, spbFallback,
        targetBeatFull=targetBeatFull,
    ):
        return
    if (not canStayInBeat) and packStart >= 0:
        _leftPackBeatSuffix(chords, packStart, len(chords) - 1, prevStep, prevG)
        clampedE = min(maxTotalDivs, max(prevS + prevStep, eDiv))
        chords.append((prevS, clampedE, prevG, notesU))
        return
    if _tryPackTrailing32ndRun(
        chords, prevS + prevStep, prevS, prevStep, curTMin, notesU, measureDivs, beatGrids, bts, tempoBpm, spbFallback, curEndDiv=eDiv
    ):
        return
    nsDiv, neDiv, ngName = _clampAdvanceStart(prevS, prevStep, eDiv, beatGrids)
    chords.append((nsDiv, neDiv, ngName, notesU))


def _computeBeatClusterCountsAndRem(
    clusters: list[list[_RawSlot]], beatGrids: list[GridName],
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
) -> list[_ChordSlot]:
    if not clusters:
        return []
    beatCounts, remInBeat = _computeBeatClusterCountsAndRem(clusters, beatGrids)
    chords: list[_ChordSlot] = []
    for clIdx, cl in enumerate(clusters):
        if not cl:
            continue
        anchor = max(cl, key=lambda x: x[2].velocity)
        sDiv, gName = _snapDivToOwnBeatGrid(anchor[3], beatGrids)
        sDiv, gName = _guardBarlineScaleSpillover(
            cl, anchor, sDiv, gName, chords, measureDivs, beatGrids, bts, tempoBpm
        )
        for gsDiv, geDiv, ggName, notesU in _dedupClusterByPitch(cl, sDiv, gName, beatGrids):
            bIdx = gsDiv // DIVISIONS_PER_QUARTER
            subdivs = _GRID_SUBDIVS[ggName]
            allowFast = beatCounts.get(bIdx, 0) <= subdivs
            targetFull = remInBeat[clIdx] >= subdivs
            _appendResolvedGroup(
                chords, gsDiv, geDiv, ggName, notesU, measureDivs, beatGrids, bts, tempoBpm, spbFallback,
                allowFastUnchord=allowFast, targetBeatFull=targetFull,
            )
    return chords
