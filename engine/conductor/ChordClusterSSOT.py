"""Canonical onset chord-clustering SSOT (`BUG-4`, `RC-A`) with `W5B` `B-H1` probability hook."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TypeVar

from engine.Schema import NoteEvent

_NoteDesc = tuple[float, float, int]
_T = TypeVar("_T")

def _validateSpbAndBh1(localSpb: float, bh1PairProbs: dict[tuple[int, int], float] | None = None) -> float:
    if isinstance(localSpb, bool) or not math.isfinite(float(localSpb)) or float(localSpb) <= 0.0:
        raise ValueError(f"localSpb must be finite and > 0 (not bool), got {localSpb!r}")
    for key, val in (bh1PairProbs or {}).items():
        if isinstance(val, bool) or not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
            raise ValueError(f"bh1PairProbs probability for {key!r} must be in [0, 1], got {val!r}")
    return float(localSpb)

def _lookupBh1Prob(bh1PairProbs: dict[tuple[int, int], float] | None, curKeys: Sequence[int], nextKey: int) -> float | None:
    if bh1PairProbs is None:
        return None
    found = [
        float(bh1PairProbs[p])
        for k in curKeys
        for p in ((k, nextKey), (nextKey, k))
        if p in bh1PairProbs
    ]
    return max(found) if found else None


def stampNoteUids(notes: Sequence[NoteEvent]) -> list[NoteEvent]:
    """Return non-mutating copies of `notes` guaranteed to carry unique immutable `noteUid` integers."""
    used: set[int] = set()
    nextUid = 0
    for n in notes:
        if n.noteUid is not None:
            uid = int(n.noteUid)
            if uid not in used:
                used.add(uid)
                nextUid = max(nextUid, uid + 1)
    seen: set[int] = set()
    out: list[NoteEvent] = []
    for n in notes:
        if n.noteUid is not None and int(n.noteUid) not in seen:
            seen.add(int(n.noteUid))
            out.append(n)
        else:
            while nextUid in used or nextUid in seen:
                nextUid += 1
            seen.add(nextUid)
            out.append(n.model_copy(update={"noteUid": nextUid}))
            nextUid += 1
    return out


def _resolvePairKeyList(
    items: Sequence[object],
    origIndices: Sequence[int],
    bh1PairProbs: dict[tuple[int, int], float] | None,
    requireNoteUids: bool = False,
) -> list[int]:
    if bh1PairProbs is None:
        return list(origIndices)
    uids = [getattr(it, "noteUid", None) for it in items]
    hasAnyUid = any(u is not None for u in uids)
    maxKey = max((max(int(a), int(b)) for a, b in bh1PairProbs), default=-1)
    needStrict = requireNoteUids or hasAnyUid or (bool(bh1PairProbs) and maxKey >= len(items))
    if needStrict:
        if any(u is None for u in uids):
            raise TypeError("bh1PairProbs requires immutable NoteEvent.noteUid on every note; call stampNoteUids() before slicing")
        return [int(u) for u in uids]
    return list(origIndices)

def _pitchGapAndOverlap(curNotes: Sequence[_NoteDesc], nxt: _NoteDesc) -> tuple[int, float]:
    minDp, maxOv = 128, 0.0
    for t0, t1, p in curNotes:
        minDp = min(minDp, abs(nxt[2] - p))
        ov = min(t1, nxt[1]) - max(t0, nxt[0])
        if ov > 0.0:
            maxOv = max(maxOv, min(1.0, ov / max(1e-4, min(t1 - t0, nxt[1] - nxt[0]))))
    return minDp, maxOv

def _canJoinPreCluster(t0: float, tPrev: float, pitches: set[int], t: float, p: int, spb: float) -> bool:
    if p in pitches or (t - t0) > min(0.046, 0.16 * spb) or (t - tPrev) > min(0.025, 0.095 * spb):
        return False
    return (t - t0) <= min(0.012, 0.036 * spb) if (len(pitches) == 1 and min(abs(p - cp) for cp in pitches) in (1, 2)) else True

def preClusterOnsetAnchors(onsetsSec: Sequence[float], midiPitches: Sequence[int], localSpb: float = 0.5) -> list[tuple[float, int, int]]:
    """Group simultaneous/rolled chord attacks into `(anchorSec, startIdx, endIdx)` spans."""
    spb = _validateSpbAndBh1(localSpb)
    if len(onsetsSec) != len(midiPitches):
        raise ValueError(f"onsetsSec ({len(onsetsSec)}) and midiPitches ({len(midiPitches)}) length mismatch")
    if not onsetsSec:
        return []
    anchors, sIdx, t0, tPrev, pitches = [], 0, float(onsetsSec[0]), float(onsetsSec[0]), {int(midiPitches[0])}
    for i in range(1, len(onsetsSec)):
        ti, pi = float(onsetsSec[i]), int(midiPitches[i])
        if _canJoinPreCluster(t0, tPrev, pitches, ti, pi, spb):
            tPrev = ti
            pitches.add(pi)
        else:
            anchors.append((t0, sIdx, i))
            sIdx, t0, tPrev, pitches = i, ti, ti, {pi}
    anchors.append((t0, sIdx, len(onsetsSec)))
    return anchors

def computePreClusteredLocalIoi(onsetsSec: Sequence[float], midiPitches: Sequence[int], localSpb: float = 0.5) -> list[float | None]:
    """Compute local median inter-chord IOI over pre-clustered chord anchors."""
    spb = _validateSpbAndBh1(localSpb)
    anchors = preClusterOnsetAnchors(onsetsSec, midiPitches, localSpb=spb)
    out: list[float | None] = [None] * len(onsetsSec)
    minIoi, nAnc = min(0.008, 0.020 * spb), len(anchors)
    for ai, (_, sIdx, eIdx) in enumerate(anchors):
        dts = sorted(anchors[k + 1][0] - anchors[k][0] for k in range(max(0, ai - 2), min(nAnc - 1, ai + 2)) if (anchors[k + 1][0] - anchors[k][0]) > minIoi)
        out[sIdx:eIdx] = [(dts[len(dts) // 2] if len(dts) >= 3 else 0.5 * (dts[0] + dts[1])) if len(dts) >= 2 else None] * (eIdx - sIdx)
    return out

def _isBlockedByFastIoi(curNotes: Sequence[_NoteDesc], nxt: _NoteDesc, dt: float, dtPrev: float, minDp: int, localMedIoi: float | None, spb: float) -> bool:
    if localMedIoi is None or localMedIoi > min(0.15, 0.34 * spb):
        return False
    if len(curNotes) > 1:
        return dtPrev > max(min(0.014, 0.042 * spb), 0.24 * localMedIoi)
    if dt <= max(min(0.012, 0.036 * spb), 0.30 * localMedIoi):
        return False
    return not (minDp >= 3 and dt <= min(0.036, 0.14 * spb) and nxt[1] <= curNotes[0][1] + min(0.015, 0.035 * spb))

def _isTightStepwiseScalePair(curNotes: Sequence[_NoteDesc], nxt: _NoteDesc, dt: float, minDp: int, localMedIoi: float | None, spb: float) -> bool:
    if minDp not in (1, 2) or dt < min(0.012, 0.036 * spb) or len(curNotes) != 1:
        return False
    lim = min(0.095, 0.22 * spb)
    return (localMedIoi is not None and localMedIoi <= min(0.14, 0.32 * spb)) or ((nxt[1] - nxt[0]) < lim and (curNotes[0][1] - curNotes[0][0]) < lim)

def _isStepwiseChordMerge(curNotes: Sequence[_NoteDesc], nxt: _NoteDesc, dt: float, minDp: int, maxOv: float, localMedIoi: float | None, spb: float) -> bool:
    if len(curNotes) < 2:
        return False
    minDur = min(nxt[1] - nxt[0], min(x[1] - x[0] for x in curNotes))
    stepCap = min(0.018, 0.065 * spb) if (minDp == 1 and (localMedIoi is not None or minDur < min(0.30, 0.65 * spb))) else min(0.032, 0.14 * spb)
    return dt <= stepCap and (minDur >= min(0.14, 0.30 * spb) or (minDp == 2 and maxOv >= 0.45))

def _chordSpanLimits(localMedIoi: float | None, nCur: int, spb: float) -> tuple[float, float]:
    isSlow = localMedIoi is None or localMedIoi >= min(0.18, 0.38 * spb)
    maxSpan = min(0.046 if isSlow else 0.042, 0.16 * spb)
    return maxSpan, maxSpan if (isSlow or nCur > 1) else min(0.038, 0.16 * spb)

def _applyChordCardPriorToHarmCap(harmCap: float, nCur: int, prior: float | None, spb: float) -> float:
    if prior is None:
        return harmCap
    val = float(prior)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"barNodeChordCardPrior must be finite and > 0, got {prior!r}")
    if val >= 2.2 and nCur < int(round(val)):
        return min(min(0.052, 0.18 * spb), harmCap * 1.18)
    if val <= 1.15:
        return harmCap * 0.85
    return harmCap

def _fuseBh1WithPhysics(
    curNotes: Sequence[_NoteDesc], nextNote: _NoteDesc, dt: float, dtPrev: float,
    minDp: int, harmCap: float, localMedIoi: float | None, spb: float,
    bh1Prob: float, barNodeChordCardPrior: float | None,
) -> bool:
    if dt > min(0.085, 0.24 * spb):
        return False
    if _isBlockedByFastIoi(curNotes, nextNote, dt, dtPrev, minDp, localMedIoi, spb) and float(bh1Prob) < 0.85:
        return False
    pClamped = max(1e-4, min(1.0 - 1e-4, float(bh1Prob)))
    bh1Logit = math.log(pClamped / (1.0 - pClamped))
    cardAdj = 0.0
    if barNodeChordCardPrior is not None:
        cv = float(barNodeChordCardPrior)
        cardAdj = 0.45 if (cv >= 2.2 and len(curNotes) < int(round(cv))) else (-0.45 if cv <= 1.15 else 0.0)
    physPrior = 0.35 if dt <= harmCap else -0.65
    return (bh1Logit + cardAdj + physPrior) >= 0.0


def shouldMergeCanonicalPair(
    curNotes: Sequence[_NoteDesc], nextNote: _NoteDesc, localMedIoi: float | None = None,
    localSpb: float = 0.5, bh1Prob: float | None = None, barNodeChordCardPrior: float | None = None,
) -> bool:
    """Tempo-scaled canonical chord-merge predicate enforcing hard physics guards before `B-H1` fusion."""
    spb = _validateSpbAndBh1(localSpb, {(0, 1): bh1Prob} if bh1Prob is not None else None)
    dt, dtPrev = nextNote[0] - curNotes[0][0], nextNote[0] - curNotes[-1][0]
    maxSpan, harmCap = _chordSpanLimits(localMedIoi, len(curNotes), spb)
    harmCap = _applyChordCardPriorToHarmCap(harmCap, len(curNotes), barNodeChordCardPrior, spb)
    maxSpan = max(maxSpan, harmCap)
    minDp, maxOv = _pitchGapAndOverlap(curNotes, nextNote)
    if dt < 0.0 or minDp == 0:
        return False
    if bh1Prob is not None:
        return _fuseBh1WithPhysics(curNotes, nextNote, dt, dtPrev, minDp, harmCap, localMedIoi, spb, float(bh1Prob), barNodeChordCardPrior)
    if dt > maxSpan or _isBlockedByFastIoi(curNotes, nextNote, dt, dtPrev, minDp, localMedIoi, spb):
        return False
    if dt <= min(0.016, 0.048 * spb):
        return not _isTightStepwiseScalePair(curNotes, nextNote, dt, minDp, localMedIoi, spb)
    return _isStepwiseChordMerge(curNotes, nextNote, dt, minDp, maxOv, localMedIoi, spb) if minDp in (1, 2) else dt <= harmCap


def _clusterIndexedNotes(
    indexed: list[tuple[int, NoteEvent]], spb: float,
    bh1PairProbs: dict[tuple[int, int], float] | None,
    localSpbs: Sequence[float] | None,
    barNodeChordCardPrior: float | None = None,
    barNodeChordCardPriors: Sequence[float | None] | None = None,
    requireNoteUids: bool = False,
) -> list[list[tuple[int, NoteEvent]]]:
    iois = computePreClusteredLocalIoi([n.onsetSec for _, n in indexed], [n.midiPitch for _, n in indexed], localSpb=spb)
    pairKeys = _resolvePairKeyList([n for _, n in indexed], [o for o, _ in indexed], bh1PairProbs, requireNoteUids=requireNoteUids)
    clusters, cur, curKeys = [], [indexed[0]], [pairKeys[0]]
    curDesc: list[_NoteDesc] = [(indexed[0][1].onsetSec, indexed[0][1].offsetSec, indexed[0][1].midiPitch)]
    for pos in range(1, len(indexed)):
        oIdx, note = indexed[pos]
        desc: _NoteDesc = (note.onsetSec, note.offsetSec, note.midiPitch)
        nSpb = float(localSpbs[oIdx]) if localSpbs is not None else spb
        cPrior = barNodeChordCardPriors[oIdx] if barNodeChordCardPriors is not None else barNodeChordCardPrior
        prob = _lookupBh1Prob(bh1PairProbs, curKeys, pairKeys[pos])
        if shouldMergeCanonicalPair(curDesc, desc, localMedIoi=iois[pos], localSpb=nSpb, bh1Prob=prob, barNodeChordCardPrior=cPrior):
            cur.append((oIdx, note))
            curKeys.append(pairKeys[pos])
            curDesc.append(desc)
        else:
            clusters.append(cur)
            cur, curKeys, curDesc = [(oIdx, note)], [pairKeys[pos]], [desc]
    clusters.append(cur)
    return clusters


def resolveCanonicalChordClusters(
    notes: Sequence[NoteEvent], localSpb: float = 0.5,
    bh1PairProbs: dict[tuple[int, int], float] | None = None,
    localSpbs: Sequence[float] | None = None,
    barNodeChordCardPrior: float | None = None,
    barNodeChordCardPriors: Sequence[float | None] | None = None,
    requireNoteUids: bool = False,
) -> list[list[NoteEvent]]:
    """Partition notes into canonical atomic chord clusters using tempo-scaled physics or `B-H1` probs."""
    spb = _validateSpbAndBh1(localSpb, bh1PairProbs)
    if not notes:
        return []
    indexed = sorted(enumerate(notes), key=lambda p: (p[1].onsetSec, -p[1].midiPitch))
    return [[n for _, n in cl] for cl in _clusterIndexedNotes(
        indexed, spb, bh1PairProbs, localSpbs, barNodeChordCardPrior, barNodeChordCardPriors, requireNoteUids=requireNoteUids,
    )]


def assignChordClusterIds(
    notes: Sequence[NoteEvent], localSpb: float = 0.5,
    bh1PairProbs: dict[tuple[int, int], float] | None = None,
    barNodeChordCardPrior: float | None = None,
) -> list[NoteEvent]:
    """Return non-mutating copies of `notes` stamped with canonical chronological `chordClusterId`s."""
    spb = _validateSpbAndBh1(localSpb, bh1PairProbs)
    if not notes:
        return []
    byStream: dict[tuple[str, int], list[tuple[int, NoteEvent]]] = {}
    for idx, n in enumerate(notes):
        byStream.setdefault((n.instrumentId, int(n.voice)), []).append((idx, n))
    rawCl = sorted(
        (
            (cl[0][1].onsetSec, instId, voice, cl)
            for (instId, voice), items in byStream.items()
            for cl in _clusterIndexedNotes(
                sorted(items, key=lambda p: (p[1].onsetSec, -p[1].midiPitch)), spb, bh1PairProbs, None, barNodeChordCardPrior,
            )
        ),
        key=lambda x: (x[0], x[1], x[2]),
    )
    stamped: list[NoteEvent | None] = [None] * len(notes)
    for cid, (_, _, _, cl) in enumerate(rawCl):
        for origIdx, n in cl:
            stamped[origIdx] = n.model_copy(update={"chordClusterId": cid})
    return [n for n in stamped if n is not None]


def _canJoinWindowed(
    cur: list[_T], item: _T, prevT0: float | None, windowSec: float, maxSpanSec: float | None,
    gapFromPrev: bool, onsetFn: Callable[[_T], float], joinPredicate: Callable[[list[_T], _T, float | None], bool] | None,
) -> bool:
    if joinPredicate is not None:
        return joinPredicate(cur, item, prevT0)
    tItem, tAnchor = onsetFn(item), onsetFn(cur[0])
    return (maxSpanSec is None or (tItem - tAnchor) <= maxSpanSec) and (tItem - (onsetFn(cur[-1]) if gapFromPrev else tAnchor)) <= windowSec


def _passesWindowedBh1Guard(cur: list[_T], item: _T, onsetFn: Callable[[_T], float], spb: float, prob: float) -> bool:
    dt = onsetFn(item) - onsetFn(cur[0])
    if dt < 0.0 or dt > min(0.085, 0.24 * spb):
        return False
    pItem = getattr(item, "midiPitch", None)
    if pItem is not None and any(getattr(c, "midiPitch", None) == pItem for c in cur):
        return False
    return prob >= 0.5


def clusterNotesByOnset(
    items: Sequence[_T], windowSec: float, *, maxSpanSec: float | None = None, gapFromPrev: bool = False,
    onsetKey: Callable[[_T], float] | None = None, joinPredicate: Callable[[list[_T], _T, float | None], bool] | None = None,
    bh1PairProbs: dict[tuple[int, int], float] | None = None, localSpb: float | None = None, requireNoteUids: bool = False,
) -> list[list[_T]]:
    """Shared onset-window chord clustering engine replacing duplicated `BUG-4` loops across modules."""
    if isinstance(windowSec, bool) or not math.isfinite(float(windowSec)) or float(windowSec) < 0.0:
        raise ValueError(f"windowSec must be finite and >= 0, got {windowSec!r}")
    spbEff = _validateSpbAndBh1(localSpb if localSpb is not None else 0.5, bh1PairProbs)
    effWin = min(float(windowSec), 0.08 * spbEff) if localSpb is not None else float(windowSec)
    if not items:
        return []
    onsetFn: Callable[[_T], float] = onsetKey if onsetKey is not None else (lambda x: float(getattr(x, "onsetSec")))
    pairKeys = _resolvePairKeyList(items, list(range(len(items))), bh1PairProbs, requireNoteUids=requireNoteUids)
    clusters, cur, curKeys, prevT0 = [], [items[0]], [pairKeys[0]], None
    for idx in range(1, len(items)):
        item, prob = items[idx], _lookupBh1Prob(bh1PairProbs, curKeys, pairKeys[idx])
        join = _passesWindowedBh1Guard(cur, item, onsetFn, spbEff, prob) if prob is not None else _canJoinWindowed(
            cur, item, prevT0, effWin, maxSpanSec, gapFromPrev, onsetFn, joinPredicate,
        )
        if join:
            cur.append(item)
            curKeys.append(pairKeys[idx])
        else:
            prevT0 = onsetFn(cur[0])
            clusters.append(cur)
            cur, curKeys = [item], [pairKeys[idx]]
    clusters.append(cur)
    return clusters
