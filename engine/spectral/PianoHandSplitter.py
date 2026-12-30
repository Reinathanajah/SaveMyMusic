from __future__ import annotations

import bisect
import math
from typing import TYPE_CHECKING

import numpy as np

from engine.coupled.DomainFusionContract import DOMAIN_BUDGETS
from engine.Schema import NoteEvent
from engine.spectral.HandAnatomyCosts import (
    _dominantStreamCost,
    _dualVoiceTiebreakCost,
    _fastStreamChordPenalty,
    _handAnatomyCost,
    _handCrossingCost,
    _handPartitionCost,
    _leftHandCost,
    _priorCost,
    _rightHandCost,
    _safeNegLogProb,
    _streamContinuityCost,
    _velocityToInitialDynamic,
)
from engine.spectral.NeuralHandPrior import clusterNeuralPriorCosts, predictRightHandProbs

if TYPE_CHECKING:
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior
    from engine.spectral.NeuralPiano import RawPianoNote

BeamState = tuple[float, float, float, float, float, int, int, float, float, int, int]
_HeldNotes = tuple[tuple[int, float], ...]


def _canJoinCluster(
    cur: list["RawPianoNote"], n: "RawPianoNote", curT0: float, prevT0: float | None, clusterWindowSec: float,
) -> bool:
    dt = n.onsetSec - curT0
    minDp = min(abs(n.midiPitch - x.midiPitch) for x in cur)
    dtPrev = (curT0 - prevT0) if prevT0 is not None else 1.0
    if dtPrev > 0.25 and minDp >= 3:
        maxWin = max(clusterWindowSec, 0.048)
    else:
        maxWin = max(clusterWindowSec, 0.042) if minDp >= 11 else clusterWindowSec
    if dt > maxWin or (minDp in (1, 2) and dt > 0.022 and dtPrev <= 0.15):
        return False
    return not (dt > 0.005 and any(x.midiPitch == n.midiPitch for x in cur))


def _clusterPianoOnsets(ordered: list["RawPianoNote"], clusterWindowSec: float) -> list[list["RawPianoNote"]]:
    """Pitch-motion-aware onset clustering delegated to `ChordClusterSSOT`."""
    from engine.conductor.ChordClusterSSOT import clusterNotesByOnset

    clusters = clusterNotesByOnset(
        ordered,
        windowSec=clusterWindowSec,
        joinPredicate=lambda cur, n, prevT0: _canJoinCluster(cur, n, cur[0].onsetSec, prevT0, clusterWindowSec),
    )
    for cl in clusters:
        cl.sort(key=lambda x: x.midiPitch)
    return clusters


def _hasConcurrentOppositeTreble(
    clusters: list[list["RawPianoNote"]], runIdx: list[int], clTimes: list[float], hiMax: int,
) -> bool:
    runSet = set(runIdx)
    tLo, tHi = clTimes[runIdx[0]] - 0.35, clTimes[runIdx[-1]] + 0.35
    minTreble = max(64, hiMax + 12)
    return any(
        idx not in runSet and tLo <= clTimes[idx] <= tHi and clusters[idx][-1].midiPitch >= minTreble
        for idx in range(len(clusters))
    )


def _summarizeTwoHandRunGeometry(
    clusters: list[list["RawPianoNote"]], spans: list[int], runIdx: list[int],
) -> tuple[int, int, int, int, int, int, bool]:
    wideCnt = octCnt = dyadCnt = 0
    loMin, loMax, hiMax, straddlesMidC = 128, -1, -1, False
    for r in runIdx:
        sp = spans[r]
        wideCnt += int(sp >= 14)
        octCnt += int(sp >= 12)
        dyadCnt += int(len(clusters[r]) == 2)
        loP, hiP = clusters[r][0].midiPitch, clusters[r][-1].midiPitch
        loMin, loMax, hiMax = min(loMin, loP), max(loMax, loP), max(hiMax, hiP)
        if loP < 60 < hiP:
            straddlesMidC = True
    return wideCnt, octCnt, dyadCnt, loMin, loMax, hiMax, straddlesMidC


def _isTrueTwoHandRun(
    clusters: list[list["RawPianoNote"]], spans: list[int], runIdx: list[int], clTimes: list[float],
) -> bool:
    """Distinguish genuine two-hand wide/parallel-octave runs from single-hand triads, 6ths, and bass octaves."""
    nRun = float(len(runIdx))
    wideCnt, octCnt, dyadCnt, loMin, loMax, hiMax, straddlesMidC = _summarizeTwoHandRunGeometry(clusters, spans, runIdx)
    octFrac = octCnt / nRun
    if (wideCnt / nRun) >= 0.50 and octFrac >= 0.70:
        return True
    loSpan = loMax - loMin
    if octFrac < 0.70 or (dyadCnt / nRun) < 0.75:
        return False
    if straddlesMidC and loSpan >= 1:
        return True
    if hiMax <= 55 and _hasConcurrentOppositeTreble(clusters, runIdx, clTimes, hiMax):
        return False
    if loSpan < 5:
        return False
    dts = sorted(clTimes[runIdx[k + 1]] - clTimes[runIdx[k]] for k in range(len(runIdx) - 1))
    medDt = dts[len(dts) // 2] if dts else 1.0
    return hiMax > 60 or medDt <= 0.12 or (runIdx[-1] - runIdx[0] + 1) > len(runIdx)


def _nextTwoHandRunIdx(
    clusters: list[list["RawPianoNote"]], cand: list[bool], clTimes: list[float], j: int,
) -> int | None:
    nCl = len(clusters)
    tJ = clTimes[j]
    loJ, hiJ = clusters[j][0].midiPitch, clusters[j][-1].midiPitch
    compactJ = (hiJ - loJ) <= 12
    steps = ((1, 0.28), (2, 0.52), (3, 0.56)) if len(clusters[j]) == 2 else ((1, 0.28), (2, 0.52))
    for step, hiDt in steps:
        nxt = j + step
        if nxt < nCl and cand[nxt] and 0.036 <= (clTimes[nxt] - tJ) <= hiDt:
            loN, hiN = clusters[nxt][0].midiPitch, clusters[nxt][-1].midiPitch
            if compactJ and (hiN - loN) <= 12 and (abs(loN - loJ) > 12 or abs(hiN - hiJ) > 12):
                continue
            return nxt
    return None


def _isIsolatedBassOctaveUnderTreble(
    clusters: list[list["RawPianoNote"]], spans: list[int], clTimes: list[float], r: int,
) -> bool:
    if len(clusters[r]) < 2 or spans[r] > 16:
        return False
    hi = clusters[r][-1].midiPitch
    if hi > 52:
        return False
    t0 = clTimes[r]
    minTreble = max(64, hi + 12)
    return any(
        idx != r and abs(clTimes[idx] - t0) <= 0.45 and clusters[idx][-1].midiPitch >= minTreble
        for idx in range(len(clusters))
    )


def _fastDualVoiceMask(clusters: list[list["RawPianoNote"]], clTimes: list[float]) -> list[bool]:
    """True fast two-hand dual-voice run mask (wide >1-octave spans OR moving parallel-octave runs)."""
    nCl = len(clusters)
    spans = [cl[-1].midiPitch - cl[0].midiPitch for cl in clusters]
    cand = [len(clusters[i]) >= 2 and 8 <= spans[i] <= 38 for i in range(nCl)]
    mask = [False] * nCl
    i = 0
    while i < nCl:
        if not cand[i]:
            i += 1
            continue
        runIdx = [i]
        j = i
        while (nxt := _nextTwoHandRunIdx(clusters, cand, clTimes, j)) is not None:
            j = nxt
            runIdx.append(j)
        if len(runIdx) >= 2 and _isTrueTwoHandRun(clusters, spans, runIdx, clTimes):
            for r in runIdx:
                if not _isIsolatedBassOctaveUnderTreble(clusters, spans, clTimes, r):
                    mask[r] = True
        i = j + 1
    return mask


def _advanceHandState(
    handPitches: list[int], pCenter: float, tLast: float, run: int, ioi: float, dt: float, tNow: float,
) -> tuple[float, float, int, float]:
    """Update one hand's `(center, lastT, run, ioi)` after a candidate partition."""
    resetTol = min(0.27, max(0.19, 2.2 * ioi))
    if not handPitches:
        return pCenter, tLast, (run if dt <= resetTol else 0), ioi
    rawC = 0.5 * (handPitches[0] + handPitches[-1])
    newC = (0.85 * rawC + 0.15 * pCenter) if (len(handPitches) == 1 and dt <= 0.17) else rawC
    newRun = min(6, run + 1) if dt <= resetTol else 1
    newIoi = (0.45 * min(0.50, dt) + 0.55 * ioi) if dt <= 0.60 else 0.40
    return newC, tNow, newRun, newIoi


def _streamFlags(
    rLh: int, rRh: int, dtLh: float, dtRh: float, ioiLh: float, ioiRh: float
) -> tuple[bool, bool, bool, bool]:
    """Returns `(lh_streaming, rh_streaming, lh_dominant_fast, rh_dominant_fast)`."""
    lhTol = min(0.28, max(0.20, 2.3 * ioiLh))
    rhTol = min(0.28, max(0.20, 2.3 * ioiRh))
    lhStreaming = rLh >= 2 and dtLh <= lhTol
    rhStreaming = rRh >= 2 and dtRh <= rhTol
    rhDomFast = rhStreaming and (not lhStreaming or (ioiRh < 0.78 * ioiLh and ioiRh <= 0.155))
    lhDomFast = lhStreaming and (not rhStreaming or (ioiLh < 0.78 * ioiRh and ioiLh <= 0.155))
    return lhStreaming, rhStreaming, lhDomFast, rhDomFast


def _activeHeldBounds(held: _HeldNotes | tuple[int, int, float] | None, tNow: float) -> tuple[int, int] | None:
    if not held:
        return None
    if len(held) == 3 and isinstance(held[0], int) and isinstance(held[1], int) and isinstance(held[2], (int, float)):
        return (int(held[0]), int(held[1])) if float(held[2]) > tNow + 0.03 else None
    active = [p for p, off in held if off > tNow + 0.03]  # type: ignore[misc]
    return (min(active), max(active)) if active else None


def _heldSpanConflict(handPitches: list[int], held: _HeldNotes | tuple[int, int, float] | None, tNow: float) -> float:
    """Biomechanical held-finger stretch cost (smooth tension 7..12st, hard veto > 12st)."""
    if not handPitches:
        return 0.0
    bounds = _activeHeldBounds(held, tNow)
    if bounds is None:
        return 0.0
    span = max(handPitches[-1], bounds[1]) - min(handPitches[0], bounds[0])
    if span > 12:
        return 28.0 + 2.5 * float(span - 12)
    return (2.0 * float(span - 6)) if span >= 7 else 0.0


def _intraChordReleaseDivCost(
    handPitches: list[int], handOffsets: list[float], tNow: float, minSpan: int = 5,
) -> float:
    """Penalize sustaining an upper melody note above an early-released lower note (not octaves or bass tails)."""
    if len(handPitches) < 2:
        return 0.0
    span = handPitches[-1] - handPitches[0]
    if span < minSpan or span == 12 or handPitches[-1] < 60:
        return 0.0
    dTop = max(0.025, float(handOffsets[-1]) - tNow)
    dLowerMin = min(max(0.025, float(o) - tNow) for o in handOffsets[:-1])
    if dTop >= 2.5 * dLowerMin and (dTop - dLowerMin) >= 0.15:
        return 4.8 + 0.45 * float(max(0, span - 5))
    return 0.0


def _updateHeldSpan(
    handPitches: list[int], handOffsets: list[float], prevHeld: _HeldNotes, tNow: float, isPedaled: bool = False,
) -> _HeldNotes:
    if isPedaled:
        return ()
    active: dict[int, float] = {p: off for p, off in prevHeld if off > tNow + 0.03}
    for p, off in zip(handPitches, handOffsets):
        if off > tNow + 0.03 and off > active.get(p, -1.0):
            active[p] = float(off)
    if not active:
        return ()
    return tuple(sorted(active.items()))


def _isFreeHandCrossing(own: list[int], other: list[int], oppHeld: _HeldNotes, ownPen: float, tNow: float) -> bool:
    return bool(own and not other and ownPen == 0.0 and _heldSpanConflict(own, oppHeld, tNow) >= 28.0)


def _heldAndReleaseCost(
    lhP: list[int], rhP: list[int], lhOffs: list[float], rhOffs: list[float],
    hLh: _HeldNotes, hRh: _HeldNotes, tNow: float, isPedaled: bool, lhStreaming: bool = False,
) -> tuple[float, bool, bool]:
    if isPedaled:
        return 0.0, False, False
    lhPen, rhPen = _heldSpanConflict(lhP, hLh, tNow), _heldSpanConflict(rhP, hRh, tNow)
    rhMinSpan = 3 if lhStreaming else 5
    relPen = _intraChordReleaseDivCost(lhP, lhOffs, tNow) + _intraChordReleaseDivCost(rhP, rhOffs, tNow, minSpan=rhMinSpan)
    lhCross = _isFreeHandCrossing(lhP, rhP, hRh, lhPen, tNow)
    rhCross = _isFreeHandCrossing(rhP, lhP, hLh, rhPen, tNow)
    return lhPen + rhPen + relPen, lhCross, rhCross


def _shouldWaiveRhDom(waiveRhDomLhEntry: bool, rhDomFast: bool, m: int, k: int, pRh: float, p0: int) -> bool:
    return waiveRhDomLhEntry and rhDomFast and m == 1 and k == 1 and (pRh - float(p0)) >= 8.0


def _barNodeHandPriorCosts(
    pitches: list[int], tNow: float, barBounds: list[tuple[int, float, float]] | None,
    barNodeHandPriors: dict[int, tuple[float, float]] | None,
) -> list[float] | None:
    if not barNodeHandPriors or not barBounds:
        return None
    starts = [b[1] for b in barBounds]
    idx = max(0, min(len(barBounds) - 1, bisect.bisect_right(starts, tNow + 1e-4) - 1))
    entry = barNodeHandPriors.get(barBounds[idx][0])
    if entry is None:
        return None
    hs = DOMAIN_BUDGETS["hand_split"]
    sqrtM = math.sqrt(float(min(max(1, len(pitches)), int(hs["maxSqrtChord"]))))
    b3Cap = float(hs["B3Base"]) * sqrtM
    strength, splitPitch = max(-b3Cap, min(b3Cap, float(entry[0]) * sqrtM * (float(hs["B3Base"]) / 2.5))), float(entry[1])
    if abs(strength) <= 1e-6:
        return None
    nP = float(max(1, len(pitches)))
    return [
        max(-b3Cap, min(b3Cap, -strength * ((sum(1.0 if p <= splitPitch else -1.0 for p in pitches[:k]) + sum(1.0 if p >= splitPitch else -1.0 for p in pitches[k:])) / nP)))
        for k in range(len(pitches) + 1)
    ]


def _expandBeam(
    prevBeam: list[BeamState], pitches: list[int], tNow: float, fDual: bool,
    prior: "OrchestrationPrior | None", offsets: list[float] | None = None,
    prevHeld: list[tuple[_HeldNotes, _HeldNotes]] | None = None,
    outHeld: dict[int, tuple[_HeldNotes, _HeldNotes]] | None = None,
    lhId: str = "piano_lh", rhId: str = "piano_rh", neuralCosts: np.ndarray | None = None,
    isPedaled: bool = False, waiveRhDomLhEntry: bool = False,
    barNodeCosts: list[float] | None = None,
) -> list[BeamState]:
    candidates: list[BeamState] = []
    m = len(pitches)
    offs = offsets if offsets is not None else [tNow + 0.05] * m
    for bIdx, (prevCost, pLh, pRh, tLh, tRh, rLh, rRh, ioiLh, ioiRh, _, _) in enumerate(prevBeam):
        dtLh, dtRh = max(0.02, tNow - tLh), max(0.02, tNow - tRh)
        hLh, hRh = prevHeld[bIdx] if prevHeld is not None else ((), ())
        lhStreaming, rhStreaming, lhDomFast, rhDomFast = _streamFlags(rLh, rRh, dtLh, dtRh, ioiLh, ioiRh)
        for k in range(m + 1):
            lhP, rhP = pitches[:k], pitches[k:]
            heldPen, lhCross, rhCross = _heldAndReleaseCost(
                lhP, rhP, offs[:k], offs[k:], hLh, hRh, tNow, isPedaled, lhStreaming=lhStreaming,
            )
            effRhDom = False if _shouldWaiveRhDom(waiveRhDomLhEntry, rhDomFast, m, k, pRh, pitches[0]) else rhDomFast
            bnCost = 0.0 if (lhCross or rhCross or barNodeCosts is None) else float(barNodeCosts[k])
            stepCost = _handPartitionCost(
                lhP, rhP, pLh, pRh, dtLh, dtRh, prior=prior, isFastParallelOctave=fDual,
                lhStreaming=lhStreaming or lhCross, rhStreaming=rhStreaming or rhCross,
                lhDominantFast=lhDomFast, rhDominantFast=effRhDom, lhId=lhId, rhId=rhId,
            ) + heldPen + (float(neuralCosts[k]) if neuralCosts is not None else 0.0) + bnCost
            if lhCross or rhCross:
                stepCost -= _handCrossingCost(lhP, rhP, pLh, pRh, dtLh, dtRh)
            newLh, newTl, newRl, newIl = _advanceHandState(lhP, pLh, tLh, rLh, ioiLh, dtLh, tNow)
            newRh, newTr, newRr, newIr = _advanceHandState(rhP, pRh, tRh, rRh, ioiRh, dtRh, tNow)
            cand: BeamState = (prevCost + stepCost, newLh, newRh, newTl, newTr, newRl, newRr, newIl, newIr, bIdx, k)
            candidates.append(cand)
            if outHeld is not None:
                outHeld[id(cand)] = (_updateHeldSpan(lhP, offs[:k], hLh, tNow, isPedaled=isPedaled), _updateHeldSpan(rhP, offs[k:], hRh, tNow, isPedaled=isPedaled))
    return candidates


def _ioiRegime(ioi: float) -> int:
    return 0 if ioi <= 0.155 else (1 if ioi <= 0.28 else 2)


def _heldSpanBucket(held: _HeldNotes) -> int:
    if not held:
        return 0
    span = max(p for p, _ in held) - min(p for p, _ in held)
    return 1 if span <= 6 else (2 if span <= 12 else 3)


def _pruneBeam(
    candidates: list[BeamState], beamWidth: int, heldMap: dict[int, tuple[_HeldNotes, _HeldNotes]] | None = None,
) -> list[BeamState]:
    """Deduplicate states by centers, runs, IOI regimes, and held-finger span buckets before pruning."""
    if beamWidth <= 0:
        raise ValueError(f"beamWidth must be positive, got {beamWidth}")
    valid = sorted(
        (c for c in candidates if math.isfinite(c[0]) and math.isfinite(c[1]) and math.isfinite(c[2])),
        key=lambda s: s[0],
    )
    nextBeam, seenBins = [], set()
    for cand in valid:
        hPair = heldMap.get(id(cand), ((), ())) if heldMap is not None else ((), ())
        key = (
            int(round(cand[1] / 2.0)), int(round(cand[2] / 2.0)), min(4, cand[5]), min(4, cand[6]),
            _ioiRegime(cand[7]), _ioiRegime(cand[8]), _heldSpanBucket(hPair[0]), _heldSpanBucket(hPair[1]),
        )
        if key in seenBins:
            continue
        seenBins.add(key)
        nextBeam.append(cand)
        if len(nextBeam) >= beamWidth:
            break
    return nextBeam


def _backtrackSplits(trellis: list[list[BeamState]], nCl: int) -> list[int]:
    splits = [0] * nCl
    bestIdx = 0
    for cIdx in range(nCl - 1, -1, -1):
        state = trellis[cIdx + 1][bestIdx]
        splits[cIdx] = state[10]
        bestIdx = state[9]
    return splits


def _emitSplitEvents(
    clusters: list[list["RawPianoNote"]], splits: list[int], lhId: str, rhId: str, durationSec: float | None = None,
) -> list[NoteEvent]:
    """Emit NoteEvents cleanly (1-to-1 bijection with valid raw_notes, clamped to `durationSec`)."""
    events: list[NoteEvent] = []
    for cluster, k in zip(clusters, splits):
        for idxInC, rn in enumerate(cluster):
            if durationSec is not None and rn.onsetSec >= durationSec:
                continue
            onsetR = round(rn.onsetSec, 4)
            rawOff = max(rn.onsetSec + 0.025, rn.offsetSec)
            offsetR = round(min(durationSec, rawOff) if durationSec is not None else rawOff, 4)
            if offsetR <= onsetR:
                continue
            conf = round(float(np.clip(rn.confidence, 0.0, 1.0)), 4) if rn.confidence is not None else 0.5
            events.append(NoteEvent(
                instrumentId=lhId if idxInC < k else rhId, midiPitch=rn.midiPitch, onsetSec=onsetR, offsetSec=offsetR,
                velocity=rn.velocity, rawVelocity=rn.velocity, rawDurationSec=round(offsetR - onsetR, 4),
                confidence=conf, voice=1, dynamic=_velocityToInitialDynamic(rn.velocity),
                articulation="none", source="neural_piano",
            ))
    events.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return events


def _sustainedNeuralLhEntryMask(
    clusters: list[list],
    clTimes: list[float],
    clProbs: list[np.ndarray],
) -> list[bool]:
    nCl = len(clusters)
    strongLh = [bool(np.min(cp) <= 0.30) for cp in clProbs]
    mask = [False] * nCl
    for i in range(nCl):
        if len(clusters[i]) == 1 and float(clProbs[i][0]) <= 0.48:
            cnt = sum(1 for j in range(i, min(nCl, i + 8)) if strongLh[j] and (clTimes[j] - clTimes[i]) <= 0.70)
            mask[i] = cnt >= 3
    return mask


def _boundNeuralClusterCosts(rawCosts: np.ndarray, chordSize: int) -> np.ndarray:
    hs = DOMAIN_BUDGETS["hand_split"]
    b2Cap = float(hs["B2Base"]) * math.sqrt(float(min(max(1, chordSize), int(hs["maxSqrtChord"]))))
    base = rawCosts - float(np.min(rawCosts)) if rawCosts.size else rawCosts
    return np.minimum(base, b2Cap)


def _predictOrderedRhProbs(ordered: list, clusterWindowSec: float) -> tuple[np.ndarray, float] | None:
    n = len(ordered)
    pitches = np.fromiter((int(x.midiPitch) for x in ordered), dtype=np.int32, count=n)
    onsets = np.fromiter((float(x.onsetSec) for x in ordered), dtype=np.float64, count=n)
    offsets = np.fromiter((float(x.offsetSec) for x in ordered), dtype=np.float64, count=n)
    rawCids = [getattr(x, "chordClusterId", None) for x in ordered]
    if all(c is not None for c in rawCids):
        return predictRightHandProbs(pitches, onsets, offsets, clusterWindowSec=clusterWindowSec, chordClusterIds=np.asarray(rawCids, dtype=np.int64))
    return predictRightHandProbs(pitches, onsets, offsets, clusterWindowSec=clusterWindowSec)


def _computeClusterNeuralPriors(
    ordered: list, clusters: list[list], clTimes: list[float], clusterWindowSec: float, neuralPriorWeight: float | None,
) -> tuple[list[np.ndarray] | None, list[bool]]:
    emptyMask = [False] * len(clusters)
    if (neuralPriorWeight is not None and float(neuralPriorWeight) <= 0.0) or not ordered:
        return None, emptyMask
    pred = _predictOrderedRhProbs(ordered, clusterWindowSec)
    if pred is None:
        return None, emptyMask
    probs, defaultLam = pred
    effLam = float(defaultLam) if neuralPriorWeight is None else float(neuralPriorWeight)
    if effLam <= 0.0:
        return None, emptyMask
    idxById = {id(x): i for i, x in enumerate(ordered)}
    clProbs = [probs[[idxById[id(x)] for x in cl]] for cl in clusters]
    return [_boundNeuralClusterCosts(clusterNeuralPriorCosts(cp, effLam), len(cp)) for cp in clProbs], _sustainedNeuralLhEntryMask(clusters, clTimes, clProbs)


def _isSustainPedalDown(tNow: float, pedalIntervals: list[tuple[float, float]] | None) -> bool:
    if not pedalIntervals:
        return False
    return any((s - 0.02) <= tNow <= (e + 0.02) for s, e in pedalIntervals)


def _solveHandSplits(
    ordered: list, clusterWindowSec: float, beamWidth: int, prior: "OrchestrationPrior | None",
    lhId: str = "piano_lh", rhId: str = "piano_rh", neuralPriorWeight: float | None = None,
    pedalIntervals: list[tuple[float, float]] | None = None,
    barBounds: list[tuple[int, float, float]] | None = None,
    barNodeHandPriors: dict[int, tuple[float, float]] | None = None,
) -> tuple[list[list], list[int]]:
    clusters = _clusterPianoOnsets(ordered, clusterWindowSec)
    clTimes = [float(np.mean([n.onsetSec for n in cl])) for cl in clusters]
    fastDualVoice = _fastDualVoiceMask(clusters, clTimes)
    neuralByCl, sustainedLh = _computeClusterNeuralPriors(ordered, clusters, clTimes, clusterWindowSec, neuralPriorWeight)
    firstT = clTimes[0]
    initState: BeamState = (0.0, 48.0, 68.0, firstT - 4.0, firstT - 4.0, 0, 0, 0.40, 0.40, -1, 0)
    trellis: list[list[BeamState]] = [[initState]]
    curHeld: list[tuple[_HeldNotes, _HeldNotes]] = [((), ())]
    for cIdx, cluster in enumerate(clusters):
        pitches, offsets = [n.midiPitch for n in cluster], [n.offsetSec for n in cluster]
        heldMap: dict[int, tuple[_HeldNotes, _HeldNotes]] = {}
        cNeural = neuralByCl[cIdx] if neuralByCl is not None else None
        bnCosts = _barNodeHandPriorCosts(pitches, clTimes[cIdx], barBounds, barNodeHandPriors)
        candidates = _expandBeam(
            trellis[-1], pitches, clTimes[cIdx], fastDualVoice[cIdx], prior, offsets, curHeld, heldMap,
            lhId=lhId, rhId=rhId, neuralCosts=cNeural, isPedaled=_isSustainPedalDown(clTimes[cIdx], pedalIntervals),
            waiveRhDomLhEntry=sustainedLh[cIdx], barNodeCosts=bnCosts,
        )
        pruned = _pruneBeam(candidates, beamWidth, heldMap=heldMap)
        trellis.append(pruned)
        curHeld = [heldMap.get(id(s), ((), ())) for s in pruned]
    return clusters, _backtrackSplits(trellis, len(clusters))


def reassignPianoHandsOnNotes(
    notes: list[NoteEvent], rhId: str = "piano_rh", lhId: str = "piano_lh",
    clusterWindowSec: float = 0.035, beamWidth: int = 24, prior: "OrchestrationPrior | None" = None,
    neuralPriorWeight: float | None = None, pedalIntervals: list[tuple[float, float]] | None = None,
    barBounds: list[tuple[int, float, float]] | None = None,
    barNodeHandPriors: dict[int, tuple[float, float]] | None = None,
) -> list[NoteEvent]:
    """Metadata-preserving Beam-Viterbi hand split on Track-A NoteEvents (isolates Track-B red notes & resets voice)."""
    if not notes:
        return []
    redNotes = [n for n in notes if getattr(n, "isAdvisoryRedNote", False)]
    trackA = sorted([n for n in notes if not getattr(n, "isAdvisoryRedNote", False)], key=lambda n: (n.onsetSec, n.midiPitch))
    reassigned: list[NoteEvent] = list(redNotes)
    if trackA:
        clusters, splits = _solveHandSplits(
            trackA, clusterWindowSec, beamWidth, prior, lhId=lhId, rhId=rhId,
            neuralPriorWeight=neuralPriorWeight, pedalIntervals=pedalIntervals,
            barBounds=barBounds, barNodeHandPriors=barNodeHandPriors,
        )
        for cluster, k in zip(clusters, splits):
            for idxInC, nt in enumerate(cluster):
                newInst = lhId if idxInC < k else rhId
                reassigned.append(nt if nt.instrumentId == newInst else nt.model_copy(update={"instrumentId": newInst, "voice": 1}))
    reassigned.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return reassigned


def splitPianoHandsDp(
    rawNotes: list["RawPianoNote"], rhId: str = "piano_rh", lhId: str = "piano_lh",
    clusterWindowSec: float = 0.035, beamWidth: int = 24, prior: "OrchestrationPrior | None" = None,
    durationSec: float | None = None, neuralPriorWeight: float | None = None,
    pedalIntervals: list[tuple[float, float]] | None = None,
    barBounds: list[tuple[int, float, float]] | None = None,
    barNodeHandPriors: dict[int, tuple[float, float]] | None = None,
) -> list[NoteEvent]:
    """Voice-Stream Continuity Beam-Viterbi Ergonomic Piano Hand Splitter."""
    if not rawNotes:
        return []
    ordered = sorted(rawNotes, key=lambda n: (n.onsetSec, n.midiPitch))
    clusters, splits = _solveHandSplits(
        ordered, clusterWindowSec, beamWidth, prior, lhId=lhId, rhId=rhId,
        neuralPriorWeight=neuralPriorWeight, pedalIntervals=pedalIntervals,
        barBounds=barBounds, barNodeHandPriors=barNodeHandPriors,
    )
    return _emitSplitEvents(clusters, splits, lhId, rhId, durationSec=durationSec)
