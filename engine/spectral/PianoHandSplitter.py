from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from engine.Schema import NoteEvent

if TYPE_CHECKING:
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior
    from engine.spectral.NeuralPiano import RawPianoNote

# Beam state: (total_cost, lh_center, rh_center, last_lh_t, last_rh_t, run_lh, run_rh, ioi_lh, ioi_rh, back_idx, split_k)
BeamState = tuple[float, float, float, float, float, int, int, float, float, int, int]
_HeldSpan = tuple[int, int, float] | None  # (minPitch, maxPitch, maxOffsetSec)


def _velocityToInitialDynamic(vel: int) -> str:
    for cutoff, mark in ((24, "ppp"), (40, "pp"), (56, "p"), (72, "mp"), (88, "mf"), (104, "f"), (118, "ff")):
        if vel < cutoff:
            return mark
    return "fff"


def _handAnatomyCost(pitches: list[int]) -> float:
    """Physical hand span limits (playable <=10th stretch, extreme >10th) and finger limits (<= 5)."""
    if len(pitches) <= 1:
        return 0.0
    span = max(pitches) - min(pitches)
    cost = 0.0
    if span > 12:
        stretch = 1.8 * float((span - 12) ** 2)
        cost += min(20.5, stretch) if span <= 16 else stretch
    if span > 16:
        cost += 40.0 * float(span - 16)
    if len(pitches) > 5:
        cost += 60.0 * float(len(pitches) - 5)
    if span >= 11:
        cost += 0.6 * float(span - 10)
    return cost


def _leftHandCost(
    lhPitches: list[int], hasRh: bool, prevLh: float, dtLh: float,
    lhStreaming: bool, isFastParallelOctave: bool, rhDominantFast: bool,
) -> float:
    """Left hand anatomy & stream-modulated register prior (resting center ~ 48 = C3)."""
    if not lhPitches:
        return 0.0
    cost = _handAnatomyCost(lhPitches)
    regScale = 0.08 if (lhStreaming or (isFastParallelOctave and hasRh)) else 1.0
    for p in lhPitches:
        if p >= 60:
            cost += regScale * 0.40 * float(p - 59)
        if p >= 67:
            cost += regScale * 0.90 * float(p - 66)
        if p <= 52 and not rhDominantFast and abs(float(p) - prevLh) < 10.0:
            cost -= 0.25
    cLh = 0.5 * (lhPitches[0] + lhPitches[-1])
    effPrev = prevLh if dtLh < 2.5 else (0.5 * prevLh + 0.5 * 48.0)
    motionW = 0.20 if lhStreaming else 0.30
    cost += motionW * abs(cLh - effPrev) / (0.25 + min(dtLh, 2.0))
    return cost


def _rightHandCost(
    rhPitches: list[int], hasLh: bool, prevRh: float, dtRh: float,
    rhStreaming: bool, isFastParallelOctave: bool, lhDominantFast: bool,
) -> float:
    """Right hand anatomy & stream-modulated register prior (resting center ~ 68 = G#4)."""
    if not rhPitches:
        return 0.0
    cost = _handAnatomyCost(rhPitches)
    regScale = 0.08 if (rhStreaming or (isFastParallelOctave and hasLh)) else 1.0
    for p in rhPitches:
        if p <= 55:
            cost += regScale * 0.45 * float(56 - p)
        if p <= 48:
            cost += regScale * 0.90 * float(49 - p)
        if p >= 60 and not lhDominantFast:
            cost -= 0.25
    cRh = 0.5 * (rhPitches[0] + rhPitches[-1])
    effPrev = prevRh if dtRh < 2.5 else (0.5 * prevRh + 0.5 * 68.0)
    motionW = 0.20 if rhStreaming else 0.30
    cost += motionW * abs(cRh - effPrev) / (0.25 + min(dtRh, 2.0))
    return cost


def _dominantStreamCost(own: list[int], allPitches: list[int], prev: float, m: int, edge: int) -> float:
    """Protects an active fast motor stream: `edge` is -1 for the right hand, 0 for the left hand."""
    if not own:
        if allPitches and abs(allPitches[edge] - prev) <= 14:
            return 6.2 if m == 1 else 8.8
        return 0.0
    return -5.0 if abs(own[edge] - prev) <= 14 else 0.0


def _fastStreamChordPenalty(
    lhPitches: list[int], rhPitches: list[int], lhStreaming: bool, lhDominantFast: bool,
) -> float:
    if len(lhPitches) < 2 or not rhPitches or (rhPitches[-1] - lhPitches[-1]) > 12:
        return 0.0
    if lhDominantFast and len(rhPitches) < 5 and lhPitches[-1] >= 68:
        return 4.8 + 0.5 * float(lhPitches[-1] - lhPitches[0])
    if (not lhDominantFast) and (not lhStreaming) and lhPitches[-1] >= 64:
        return 3.0
    return 0.0


def _streamContinuityCost(
    lhPitches: list[int], rhPitches: list[int], prevLh: float, prevRh: float,
    flags: tuple[bool, bool, bool, bool], isFastParallelOctave: bool = False,
) -> float:
    """Voice-Stream Continuity (protects active fast motor streams without tearing compact <=12-semitone chords)."""
    lhStreaming, rhStreaming, lhDominantFast, rhDominantFast = flags
    allP = lhPitches + rhPitches
    m = len(allP)
    if rhDominantFast:
        pen = _dominantStreamCost(rhPitches, allP, prevRh, m, -1)
        return pen + _fastStreamChordPenalty(lhPitches, rhPitches, lhStreaming, False)
    if lhDominantFast:
        pen = _dominantStreamCost(lhPitches, allP, prevLh, m, 0)
        return pen + _fastStreamChordPenalty(lhPitches, rhPitches, lhStreaming, True)
    if rhStreaming and lhStreaming and m >= 2 and (isFastParallelOctave or allP[-1] > 60 or (allP[-1] - allP[0]) > 12):
        return -4.5 if (lhPitches and rhPitches) else 5.5
    return 0.0


def _handCrossingCost(
    lhPitches: list[int], rhPitches: list[int], prevLh: float, prevRh: float, dtLh: float, dtRh: float,
) -> float:
    cost = 0.0
    if lhPitches and not rhPitches and lhPitches[-1] > prevRh + 5 and dtRh < 0.7:
        cost += 2.2 * float(lhPitches[-1] - prevRh - 5)
    if rhPitches and not lhPitches and rhPitches[0] < prevLh - 5 and dtLh < 0.7:
        cost += 2.2 * float(prevLh - 5 - rhPitches[0])
    return cost


def _dualVoiceTiebreakCost(
    lhPitches: list[int], rhPitches: list[int], isFastParallelOctave: bool, lhStreaming: bool, rhStreaming: bool,
) -> float:
    """Rapid two-hand dual-voice split vs compact single-hand chord/6th/octave tie-breaker."""
    both = bool(lhPitches and rhPitches)
    if isFastParallelOctave:
        return -14.0 if both else 16.0
    if not both:
        return 0.0
    fullSpan = rhPitches[-1] - lhPitches[0]
    if fullSpan <= 9 and lhPitches[0] >= 57 and not lhStreaming:
        return 2.2
    if fullSpan <= 9 and rhPitches[-1] <= 55 and not rhStreaming:
        return 2.2
    return 0.0


def _safeNegLogProb(val: float) -> float:
    f = float(val)
    return (-f) if math.isfinite(f) else 0.0


def _priorCost(
    prior: "OrchestrationPrior | None", priorWeight: float, lhPitches: list[int], rhPitches: list[int],
    prevLh: float, prevRh: float, dtLh: float, dtRh: float, lhId: str = "piano_lh", rhId: str = "piano_rh",
) -> float:
    """Empirical Bayesian OrchestrationPrior voice-leading & RH|LH harmonic co-occurrence."""
    if prior is None or priorWeight <= 0.0:
        return 0.0
    cost = 0.0
    if lhPitches and dtLh < 1.5:
        dl = abs(int(round(0.5 * (lhPitches[0] + lhPitches[-1]) - prevLh)))
        cost += priorWeight * _safeNegLogProb(prior.logProbVoiceLeading(lhId, dl))
    if rhPitches and dtRh < 1.5:
        dr = abs(int(round(0.5 * (rhPitches[0] + rhPitches[-1]) - prevRh)))
        cost += priorWeight * _safeNegLogProb(prior.logProbVoiceLeading(rhId, dr))
    if lhPitches and rhPitches:
        icOuter = abs(rhPitches[-1] - lhPitches[0])
        cost += (0.5 * priorWeight) * _safeNegLogProb(prior.logProbCooccurrence(lhId, rhId, icOuter))
    return cost


def _handPartitionCost(
    lhPitches: list[int], rhPitches: list[int], prevLh: float, prevRh: float, dtLh: float, dtRh: float,
    prior: "OrchestrationPrior | None" = None, priorWeight: float = 0.08, isFastParallelOctave: bool = False,
    lhStreaming: bool = False, rhStreaming: bool = False, lhDominantFast: bool = False, rhDominantFast: bool = False,
    lhId: str = "piano_lh", rhId: str = "piano_rh",
) -> float:
    """Voice-Stream Continuity & Ergonomic Piano Hand-Assignment Cost."""
    m = len(lhPitches) + len(rhPitches)
    cost = _leftHandCost(
        lhPitches, bool(rhPitches), prevLh, dtLh, lhStreaming, isFastParallelOctave, rhDominantFast
    )
    cost += _rightHandCost(
        rhPitches, bool(lhPitches), prevRh, dtRh, rhStreaming, isFastParallelOctave, lhDominantFast
    )
    cost += _streamContinuityCost(
        lhPitches, rhPitches, prevLh, prevRh, (lhStreaming, rhStreaming, lhDominantFast, rhDominantFast), isFastParallelOctave
    )
    if m >= 3 and lhPitches and rhPitches:
        cost -= 0.22 * float(min(14, max(0, rhPitches[0] - lhPitches[-1])))
    cost += _handCrossingCost(lhPitches, rhPitches, prevLh, prevRh, dtLh, dtRh)
    cost += _dualVoiceTiebreakCost(lhPitches, rhPitches, isFastParallelOctave, lhStreaming, rhStreaming)
    cost += _priorCost(prior, priorWeight, lhPitches, rhPitches, prevLh, prevRh, dtLh, dtRh, lhId=lhId, rhId=rhId)
    return cost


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
    """Pitch-motion-aware onset clustering."""
    if not math.isfinite(clusterWindowSec) or clusterWindowSec < 0.0:
        raise ValueError(f"clusterWindowSec must be finite and >= 0, got {clusterWindowSec!r}")
    if not ordered:
        return []
    clusters: list[list[RawPianoNote]] = []
    prevT0: float | None = None
    cur: list[RawPianoNote] = [ordered[0]]
    curT0 = ordered[0].onsetSec
    for n in ordered[1:]:
        if _canJoinCluster(cur, n, curT0, prevT0, clusterWindowSec):
            cur.append(n)
        else:
            cur.sort(key=lambda x: x.midiPitch)
            clusters.append(cur)
            prevT0 = curT0
            cur = [n]
            curT0 = n.onsetSec
    cur.sort(key=lambda x: x.midiPitch)
    clusters.append(cur)
    return clusters


def _isTrueTwoHandRun(
    clusters: list[list["RawPianoNote"]], spans: list[int], runIdx: list[int], clTimes: list[float],
) -> bool:
    """Distinguish genuine two-hand wide/parallel-octave runs from single-hand triads, 6ths, and bass octaves."""
    nRun = float(len(runIdx))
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
    octFrac = octCnt / nRun
    if (wideCnt / nRun) >= 0.50 and octFrac >= 0.70:
        return True
    loSpan = loMax - loMin
    if octFrac < 0.70 or (dyadCnt / nRun) < 0.75:
        return False
    if straddlesMidC and loSpan >= 1:
        return True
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
    steps = ((1, 0.28), (2, 0.52), (3, 0.56)) if len(clusters[j]) == 2 else ((1, 0.28), (2, 0.52))
    for step, hiDt in steps:
        nxt = j + step
        if nxt < nCl and cand[nxt] and 0.036 <= (clTimes[nxt] - tJ) <= hiDt:
            return nxt
    return None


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


def _heldSpanConflict(handPitches: list[int], held: _HeldSpan, tNow: float) -> float:
    """Biomechanical penalty when a hand is already holding a sustained note > 1 octave away from `handPitches`."""
    if not handPitches or held is None or held[2] <= tNow + 0.03:
        return 0.0
    span = max(handPitches[-1], held[1]) - min(handPitches[0], held[0])
    return (28.0 + 2.5 * float(span - 12)) if span > 12 else 0.0


def _updateHeldSpan(handPitches: list[int], handOffsets: list[float], prevHeld: _HeldSpan, tNow: float) -> _HeldSpan:
    activeLo, activeHi, activeEnd = (prevHeld if (prevHeld is not None and prevHeld[2] > tNow + 0.03) else (None, None, 0.0))
    if not handPitches:
        return prevHeld if (prevHeld is not None and prevHeld[2] > tNow + 0.03) else None
    newLo, newHi, newEnd = handPitches[0], handPitches[-1], max(handOffsets)
    if activeLo is None:
        return (newLo, newHi, newEnd)
    return (min(activeLo, newLo), max(activeHi, newHi), max(activeEnd, newEnd))


def _isFreeHandCrossing(own: list[int], other: list[int], oppHeld: _HeldSpan, ownPen: float, tNow: float) -> bool:
    return bool(own and not other and ownPen == 0.0 and _heldSpanConflict(own, oppHeld, tNow) > 0.0)


def _expandBeam(
    prevBeam: list[BeamState],
    pitches: list[int],
    tNow: float,
    fDual: bool,
    prior: "OrchestrationPrior | None",
    offsets: list[float] | None = None,
    prevHeld: list[tuple[_HeldSpan, _HeldSpan]] | None = None,
    outHeld: dict[int, tuple[_HeldSpan, _HeldSpan]] | None = None,
    lhId: str = "piano_lh",
    rhId: str = "piano_rh",
) -> list[BeamState]:
    candidates: list[BeamState] = []
    m = len(pitches)
    offs = offsets if offsets is not None else [tNow + 0.05] * m
    for bIdx, (prevCost, pLh, pRh, tLh, tRh, rLh, rRh, ioiLh, ioiRh, _, _) in enumerate(prevBeam):
        dtLh, dtRh = max(0.02, tNow - tLh), max(0.02, tNow - tRh)
        hLh, hRh = prevHeld[bIdx] if prevHeld is not None else (None, None)
        lhStreaming, rhStreaming, lhDomFast, rhDomFast = _streamFlags(rLh, rRh, dtLh, dtRh, ioiLh, ioiRh)
        for k in range(m + 1):
            lhP, rhP = pitches[:k], pitches[k:]
            lhPen, rhPen = _heldSpanConflict(lhP, hLh, tNow), _heldSpanConflict(rhP, hRh, tNow)
            lhCross = _isFreeHandCrossing(lhP, rhP, hRh, lhPen, tNow)
            rhCross = _isFreeHandCrossing(rhP, lhP, hLh, rhPen, tNow)
            stepCost = _handPartitionCost(
                lhP, rhP, pLh, pRh, dtLh, dtRh, prior=prior, isFastParallelOctave=fDual,
                lhStreaming=lhStreaming or lhCross, rhStreaming=rhStreaming or rhCross,
                lhDominantFast=lhDomFast, rhDominantFast=rhDomFast, lhId=lhId, rhId=rhId,
            ) + lhPen + rhPen
            if lhCross or rhCross:
                stepCost -= _handCrossingCost(lhP, rhP, pLh, pRh, dtLh, dtRh)
            newLh, newTl, newRl, newIl = _advanceHandState(lhP, pLh, tLh, rLh, ioiLh, dtLh, tNow)
            newRh, newTr, newRr, newIr = _advanceHandState(rhP, pRh, tRh, rRh, ioiRh, dtRh, tNow)
            cand: BeamState = (prevCost + stepCost, newLh, newRh, newTl, newTr, newRl, newRr, newIl, newIr, bIdx, k)
            candidates.append(cand)
            if outHeld is not None:
                outHeld[id(cand)] = (_updateHeldSpan(lhP, offs[:k], hLh, tNow), _updateHeldSpan(rhP, offs[k:], hRh, tNow))
    return candidates


def _ioiRegime(ioi: float) -> int:
    return 0 if ioi <= 0.155 else (1 if ioi <= 0.28 else 2)


def _pruneBeam(candidates: list[BeamState], beamWidth: int) -> list[BeamState]:
    """Deduplicate states by `(lhCenter, rhCenter, runLh, runRh, ioiRegimeLh, ioiRegimeRh)` before pruning."""
    if beamWidth <= 0:
        raise ValueError(f"beamWidth must be positive, got {beamWidth}")
    valid = [c for c in candidates if math.isfinite(c[0]) and math.isfinite(c[1]) and math.isfinite(c[2])]
    valid.sort(key=lambda s: s[0])
    nextBeam: list[BeamState] = []
    seenBins: set[tuple[int, int, int, int, int, int]] = set()
    for cand in valid:
        key = (
            int(round(cand[1] / 2.0)),
            int(round(cand[2] / 2.0)),
            min(4, cand[5]),
            min(4, cand[6]),
            _ioiRegime(cand[7]),
            _ioiRegime(cand[8]),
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
            events.append(
                NoteEvent(
                    instrumentId=lhId if idxInC < k else rhId,
                    midiPitch=rn.midiPitch,
                    onsetSec=onsetR,
                    offsetSec=offsetR,
                    velocity=rn.velocity,
                    rawVelocity=rn.velocity,
                    rawDurationSec=round(offsetR - onsetR, 4),
                    confidence=conf,
                    voice=1,
                    dynamic=_velocityToInitialDynamic(rn.velocity),
                    articulation="none",
                    source="neural_piano",
                )
            )
    events.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return events


def _solveHandSplits(
    ordered: list,
    clusterWindowSec: float,
    beamWidth: int,
    prior: "OrchestrationPrior | None",
    lhId: str = "piano_lh",
    rhId: str = "piano_rh",
) -> tuple[list[list], list[int]]:
    clusters = _clusterPianoOnsets(ordered, clusterWindowSec)
    clTimes = [float(np.mean([n.onsetSec for n in cl])) for cl in clusters]
    fastDualVoice = _fastDualVoiceMask(clusters, clTimes)

    firstT = clTimes[0]
    initState: BeamState = (0.0, 48.0, 68.0, firstT - 4.0, firstT - 4.0, 0, 0, 0.40, 0.40, -1, 0)
    trellis: list[list[BeamState]] = [[initState]]
    curHeld: list[tuple[_HeldSpan, _HeldSpan]] = [(None, None)]
    for cIdx, cluster in enumerate(clusters):
        pitches = [n.midiPitch for n in cluster]
        offsets = [n.offsetSec for n in cluster]
        heldMap: dict[int, tuple[_HeldSpan, _HeldSpan]] = {}
        candidates = _expandBeam(
            trellis[-1], pitches, clTimes[cIdx], fastDualVoice[cIdx], prior, offsets, curHeld, heldMap, lhId=lhId, rhId=rhId
        )
        pruned = _pruneBeam(candidates, beamWidth)
        trellis.append(pruned)
        curHeld = [heldMap.get(id(s), (None, None)) for s in pruned]

    return clusters, _backtrackSplits(trellis, len(clusters))


def reassignPianoHandsOnNotes(
    notes: list[NoteEvent],
    rhId: str = "piano_rh",
    lhId: str = "piano_lh",
    clusterWindowSec: float = 0.035,
    beamWidth: int = 24,
    prior: "OrchestrationPrior | None" = None,
) -> list[NoteEvent]:
    """Metadata-preserving Beam-Viterbi hand split on Track-A NoteEvents (isolates Track-B red notes & resets voice)."""
    if not notes:
        return []
    redNotes = [n for n in notes if getattr(n, "isAdvisoryRedNote", False)]
    trackA = sorted([n for n in notes if not getattr(n, "isAdvisoryRedNote", False)], key=lambda n: (n.onsetSec, n.midiPitch))
    reassigned: list[NoteEvent] = list(redNotes)
    if trackA:
        clusters, splits = _solveHandSplits(trackA, clusterWindowSec, beamWidth, prior, lhId=lhId, rhId=rhId)
        for cluster, k in zip(clusters, splits):
            for idxInC, nt in enumerate(cluster):
                newInst = lhId if idxInC < k else rhId
                reassigned.append(nt if nt.instrumentId == newInst else nt.model_copy(update={"instrumentId": newInst, "voice": 1}))
    reassigned.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return reassigned


def splitPianoHandsDp(
    rawNotes: list["RawPianoNote"],
    rhId: str = "piano_rh",
    lhId: str = "piano_lh",
    clusterWindowSec: float = 0.035,
    beamWidth: int = 24,
    prior: "OrchestrationPrior | None" = None,
    durationSec: float | None = None,
) -> list[NoteEvent]:
    """Voice-Stream Continuity Beam-Viterbi Ergonomic Piano Hand Splitter."""
    if not rawNotes:
        return []
    ordered = sorted(rawNotes, key=lambda n: (n.onsetSec, n.midiPitch))
    clusters, splits = _solveHandSplits(ordered, clusterWindowSec, beamWidth, prior, lhId=lhId, rhId=rhId)
    return _emitSplitEvents(clusters, splits, lhId, rhId, durationSec=durationSec)
