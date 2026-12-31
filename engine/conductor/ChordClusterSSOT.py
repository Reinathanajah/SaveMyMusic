"""Canonical onset chord-clustering SSOT."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TypeVar

from engine.Schema import NoteEvent

_NoteDesc = tuple[float, float, int]
_T = TypeVar("_T")


def _validateSpb(localSpb: float) -> float:
    if isinstance(localSpb, bool) or not math.isfinite(float(localSpb)) or float(localSpb) <= 0.0:
        raise ValueError(f"localSpb must be finite and > 0 (not bool), got {localSpb!r}")
    return float(localSpb)


def _pitchGapAndOverlap(curNotes: Sequence[_NoteDesc], nxt: _NoteDesc) -> tuple[int, float]:
    minDp = 128
    maxOv = 0.0
    for t0, t1, p in curNotes:
        minDp = min(minDp, abs(nxt[2] - p))
        ov = min(t1, nxt[1]) - max(t0, nxt[0])
        if ov > 0.0:
            maxOv = max(maxOv, min(1.0, ov / max(1e-4, min(t1 - t0, nxt[1] - nxt[0]))))
    return minDp, maxOv


def _canJoinPreCluster(t0: float, tPrev: float, pitches: set[int], t: float, p: int, spb: float) -> bool:
    if p in pitches:
        return False
    if (t - t0) > min(0.046, 0.16 * spb):
        return False
    if (t - tPrev) > min(0.025, 0.095 * spb):
        return False
    if len(pitches) == 1:
        solePitch = next(iter(pitches))
        if abs(p - solePitch) in (1, 2):
            return (t - t0) <= min(0.012, 0.036 * spb)
    return True


def preClusterOnsetAnchors(
    onsetsSec: Sequence[float],
    midiPitches: Sequence[int],
    localSpb: float = 0.5,
) -> list[tuple[float, int, int]]:
    spb = _validateSpb(localSpb)
    if len(onsetsSec) != len(midiPitches):
        raise ValueError(f"onsetsSec ({len(onsetsSec)}) and midiPitches ({len(midiPitches)}) length mismatch")
    if not onsetsSec:
        return []
    anchors: list[tuple[float, int, int]] = []
    sIdx = 0
    t0 = float(onsetsSec[0])
    tPrev = float(onsetsSec[0])
    pitches = {int(midiPitches[0])}
    for i in range(1, len(onsetsSec)):
        ti = float(onsetsSec[i])
        pi = int(midiPitches[i])
        if _canJoinPreCluster(t0, tPrev, pitches, ti, pi, spb):
            tPrev = ti
            pitches.add(pi)
        else:
            anchors.append((t0, sIdx, i))
            sIdx = i
            t0 = ti
            tPrev = ti
            pitches = {pi}
    anchors.append((t0, sIdx, len(onsetsSec)))
    return anchors


def computePreClusteredLocalIoi(
    onsetsSec: Sequence[float],
    midiPitches: Sequence[int],
    localSpb: float = 0.5,
) -> list[float | None]:
    spb = _validateSpb(localSpb)
    anchors = preClusterOnsetAnchors(onsetsSec, midiPitches, localSpb=spb)
    out: list[float | None] = [None] * len(onsetsSec)
    minIoi = min(0.008, 0.020 * spb)
    nAnc = len(anchors)
    for ai, (_, sIdx, eIdx) in enumerate(anchors):
        dts = sorted(
            anchors[k + 1][0] - anchors[k][0]
            for k in range(max(0, ai - 2), min(nAnc - 1, ai + 2))
            if (anchors[k + 1][0] - anchors[k][0]) > minIoi
        )
        if len(dts) >= 3:
            medVal: float | None = dts[len(dts) // 2]
        elif len(dts) == 2:
            medVal = 0.5 * (dts[0] + dts[1])
        else:
            medVal = None
        out[sIdx:eIdx] = [medVal] * (eIdx - sIdx)
    return out


def _isBlockedByFastIoi(
    curNotes: Sequence[_NoteDesc],
    nxt: _NoteDesc,
    dt: float,
    dtPrev: float,
    minDp: int,
    localMedIoi: float | None,
    spb: float,
) -> bool:
    if localMedIoi is None or localMedIoi > min(0.15, 0.34 * spb):
        return False
    if len(curNotes) > 1:
        return dtPrev > max(min(0.014, 0.042 * spb), 0.24 * localMedIoi)
    if dt <= max(min(0.012, 0.036 * spb), 0.30 * localMedIoi):
        return False
    return not (minDp >= 3 and dt <= min(0.036, 0.14 * spb) and nxt[1] <= curNotes[0][1] + min(0.015, 0.035 * spb))


def _isTightStepwiseScalePair(
    curNotes: Sequence[_NoteDesc],
    nxt: _NoteDesc,
    dt: float,
    minDp: int,
    localMedIoi: float | None,
    spb: float,
) -> bool:
    if minDp not in (1, 2) or dt < min(0.012, 0.036 * spb) or len(curNotes) != 1:
        return False
    lim = min(0.095, 0.22 * spb)
    return (localMedIoi is not None and localMedIoi <= min(0.14, 0.32 * spb)) or (
        (nxt[1] - nxt[0]) < lim and (curNotes[0][1] - curNotes[0][0]) < lim
    )


def _isStepwiseChordMerge(
    curNotes: Sequence[_NoteDesc],
    nxt: _NoteDesc,
    dt: float,
    minDp: int,
    maxOv: float,
    localMedIoi: float | None,
    spb: float,
) -> bool:
    if len(curNotes) < 2:
        return False
    minDur = min(nxt[1] - nxt[0], min(x[1] - x[0] for x in curNotes))
    if minDp == 1 and (localMedIoi is not None or minDur < min(0.30, 0.65 * spb)):
        stepCap = min(0.018, 0.065 * spb)
    else:
        stepCap = min(0.032, 0.14 * spb)
    return dt <= stepCap and (minDur >= min(0.14, 0.30 * spb) or (minDp == 2 and maxOv >= 0.45))


def _chordSpanLimits(localMedIoi: float | None, nCur: int, spb: float) -> tuple[float, float]:
    isSlow = localMedIoi is None or localMedIoi >= min(0.18, 0.38 * spb)
    maxSpan = min(0.046 if isSlow else 0.042, 0.16 * spb)
    harmCap = maxSpan if (isSlow or nCur > 1) else min(0.038, 0.16 * spb)
    return maxSpan, harmCap


def shouldMergeCanonicalPair(
    curNotes: Sequence[_NoteDesc],
    nextNote: _NoteDesc,
    localMedIoi: float | None = None,
    localSpb: float = 0.5,
) -> bool:
    """Tempo-scaled canonical chord-merge predicate enforcing hard physics guards."""
    spb = _validateSpb(localSpb)
    dt = nextNote[0] - curNotes[0][0]
    dtPrev = nextNote[0] - curNotes[-1][0]
    maxSpan, harmCap = _chordSpanLimits(localMedIoi, len(curNotes), spb)
    minDp, maxOv = _pitchGapAndOverlap(curNotes, nextNote)
    if dt < 0.0 or minDp == 0:
        return False
    if dt > maxSpan or _isBlockedByFastIoi(curNotes, nextNote, dt, dtPrev, minDp, localMedIoi, spb):
        return False
    if dt <= min(0.016, 0.048 * spb):
        return not _isTightStepwiseScalePair(curNotes, nextNote, dt, minDp, localMedIoi, spb)
    if minDp in (1, 2):
        return _isStepwiseChordMerge(curNotes, nextNote, dt, minDp, maxOv, localMedIoi, spb)
    return dt <= harmCap


def resolveCanonicalChordClusters(
    notes: Sequence[NoteEvent],
    localSpb: float = 0.5,
    localSpbs: Sequence[float] | None = None,
) -> list[list[NoteEvent]]:
    """Partition notes into canonical atomic chord clusters using tempo-scaled physics."""
    spb = _validateSpb(localSpb)
    if not notes:
        return []
    indexed = sorted(enumerate(notes), key=lambda p: (p[1].onsetSec, -p[1].midiPitch))
    iois = computePreClusteredLocalIoi([n.onsetSec for _, n in indexed], [n.midiPitch for _, n in indexed], localSpb=spb)
    clusters: list[list[NoteEvent]] = []
    cur = [indexed[0][1]]
    curDesc: list[_NoteDesc] = [(indexed[0][1].onsetSec, indexed[0][1].offsetSec, indexed[0][1].midiPitch)]
    for pos in range(1, len(indexed)):
        oIdx, note = indexed[pos]
        desc: _NoteDesc = (note.onsetSec, note.offsetSec, note.midiPitch)
        nSpb = float(localSpbs[oIdx]) if localSpbs is not None else spb
        if shouldMergeCanonicalPair(curDesc, desc, localMedIoi=iois[pos], localSpb=nSpb):
            cur.append(note)
            curDesc.append(desc)
        else:
            clusters.append(cur)
            cur = [note]
            curDesc = [desc]
    clusters.append(cur)
    return clusters


def clusterNotesByOnset(
    items: Sequence[_T],
    windowSec: float,
    *,
    onsetKey: Callable[[_T], float] | None = None,
    joinPredicate: Callable[[list[_T], _T, float | None], bool] | None = None,
    localSpb: float | None = None,
) -> list[list[_T]]:
    """Shared onset-window chord clustering engine."""
    if isinstance(windowSec, bool) or not math.isfinite(float(windowSec)) or float(windowSec) < 0.0:
        raise ValueError(f"windowSec must be finite and >= 0, got {windowSec!r}")
    spbEff = _validateSpb(localSpb if localSpb is not None else 0.5)
    effWin = min(float(windowSec), 0.08 * spbEff) if localSpb is not None else float(windowSec)
    if not items:
        return []
    onsetFn: Callable[[_T], float] = onsetKey if onsetKey is not None else (lambda x: float(getattr(x, "onsetSec")))
    clusters: list[list[_T]] = []
    cur = [items[0]]
    prevT0: float | None = None
    for idx in range(1, len(items)):
        item = items[idx]
        if joinPredicate is not None:
            join = joinPredicate(cur, item, prevT0)
        else:
            join = (onsetFn(item) - onsetFn(cur[0])) <= effWin
        if join:
            cur.append(item)
        else:
            prevT0 = onsetFn(cur[0])
            clusters.append(cur)
            cur = [item]
    clusters.append(cur)
    return clusters
