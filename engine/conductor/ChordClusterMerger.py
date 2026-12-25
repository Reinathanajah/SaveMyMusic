"""Pitch-motion-aware chord clustering and equal-cardinality beat alignment for `ChordSlotHelpers`."""
from __future__ import annotations

import math

from engine.conductor.GridGateRules import DIVISIONS_PER_QUARTER, GridName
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
