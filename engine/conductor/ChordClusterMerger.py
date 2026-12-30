"""Pitch-motion-aware chord clustering, fast-run un-chording, and equal-cardinality beat alignment."""
from __future__ import annotations

import math

from engine.conductor.ChordClusterSSOT import computePreClusteredLocalIoi, shouldMergeCanonicalPair
from engine.conductor.GridGateRules import DIVISIONS_PER_QUARTER, GridName
from engine.Schema import NoteEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat

_RawSlot = tuple[float, float, NoteEvent, int, int, GridName]
_ChordSlot = tuple[int, int, GridName, list[NoteEvent]]


def _shouldMergeIntoChord(
    curCluster: list[_RawSlot],
    nextItem: _RawSlot,
    localMedIoi: float | None = None,
    localSpb: float = 0.5,
    barNodeChordCardPrior: float | None = None,
) -> bool:
    """Delegate pitch-motion-aware chord clustering to canonical `ChordClusterSSOT`."""
    curDesc = [(x[0], x[1], x[2].midiPitch) for x in curCluster]
    nxtDesc = (nextItem[0], nextItem[1], nextItem[2].midiPitch)
    return shouldMergeCanonicalPair(
        curDesc, nxtDesc, localMedIoi=localMedIoi, localSpb=localSpb, barNodeChordCardPrior=barNodeChordCardPrior,
    )


def _localMedianIoiSec(rawSlots: list[_RawSlot], idx: int, localSpb: float = 0.5) -> float | None:
    lo = max(0, idx - 12)
    hi = min(len(rawSlots), idx + 13)
    window = rawSlots[lo:hi]
    iois = computePreClusteredLocalIoi(
        [x[0] for x in window], [x[2].midiPitch for x in window], localSpb=localSpb
    )
    return iois[idx - lo]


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
    prevBeatDense: bool = False,
) -> None:
    """Left-align 4-5 attack 1/24 beats when slot @0 is empty (up to f0 <= 0.34 after dense beat)."""
    baseDiv = bIdx * DIVISIONS_PER_QUARTER
    firstCl = aligned[cIndices[0]]
    maxLateFrac = 0.34 if prevBeatDense else 0.28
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
    beatsPerMeasure: int = 4,
) -> list[list[_RawSlot]]:
    """Snap exact-cardinality sextuplet/triplet/32nd/16th beats onto exact equal slots."""
    _ = beatsPerMeasure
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
            prevDense = len(byBeat.get(bIdx - 1, ())) >= 4
            _leftAlignLeadingSextupletBeat(aligned, cIndices, clBeats, bIdx, prevBeatDense=prevDense)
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


def _isProtectedSubBeatChord(slot: _ChordSlot, step: int) -> bool:
    oldS, _oldE, _oldG, oldNs = slot
    return (oldS % 6) == 0 and (len(oldNs) >= 2 or step == 6)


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
    if any(_isProtectedSubBeatChord(chords[idx], step) for idx in range(runStart, endIdx + 1)):
        return -1
    floorDiv = (chords[runStart - 1][0] + step) if (runStart > 0 and chords[runStart - 1][0] >= beatStart) else beatStart
    return runStart if (chords[runStart][0] - step) >= floorDiv else -1


def _leftPackBeatSuffix(
    chords: list[_ChordSlot],
    runStart: int,
    endIdx: int,
    step: int,
    gridName: GridName,
) -> None:
    if any(_isProtectedSubBeatChord(chords[idx], step) for idx in range(runStart, endIdx + 1)):
        return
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
    p2S, p2E, p2G, p2Notes = chords[-2]
    chords[-2] = (p2S, min(prevS, max(p2E, prevS)), p2G, _mergeNotesByPitchKeepLoudest(p2Notes, prevNotes))
    chords[-1] = (prevS, clampedE, gName, notesU)
    return True
