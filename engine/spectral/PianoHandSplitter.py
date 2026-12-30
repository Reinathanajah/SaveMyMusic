"""Biomechanical piano hand anatomy, stream-continuity costs, and Beam-Viterbi hand splitter."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from engine.Schema import NoteEvent
from engine.spectral.NeuralHandPrior import clusterNeuralPriorCosts, predictRightHandProbs

if TYPE_CHECKING:
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior
    from engine.spectral.NeuralPiano import RawPianoNote

BeamState = tuple[float, float, float, float, float, int, int, float, float, int, int]
_HeldNotes = tuple[tuple[int, float], ...]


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


def _leapMotionCost(center: float, effPrev: float, dt: float, streaming: bool) -> float:
    motionW = 0.20 if streaming else 0.30
    return motionW * abs(center - effPrev) / (0.25 + min(dt, 2.0))


def _leftHandCost(
    lhPitches: list[int],
    hasRh: bool,
    prevLh: float,
    dtLh: float,
    lhStreaming: bool,
    isFastParallelOctave: bool,
    rhDominantFast: bool,
) -> float:
    """Left hand anatomy & stream-modulated register prior (resting center ~ 48 = C3)."""
    if not lhPitches:
        return 0.0
    cost = _handAnatomyCost(lhPitches)
    if lhStreaming or (isFastParallelOctave and hasRh):
        regScale = 0.08
    else:
        regScale = 0.30 if hasRh else 0.55
    for p in lhPitches:
        if p >= 60:
            cost += regScale * min(5.0, 0.40 * float(p - 59))
        if p >= 67:
            cost += regScale * min(4.5, 0.90 * float(p - 66))
        if p <= 52 and not rhDominantFast and abs(float(p) - prevLh) < 10.0:
            cost -= 0.25
    cLh = 0.5 * (lhPitches[0] + lhPitches[-1])
    effPrev = prevLh if dtLh < 2.5 else (0.5 * prevLh + 0.5 * 48.0)
    cost += _leapMotionCost(cLh, effPrev, dtLh, lhStreaming)
    return cost


def _rightHandCost(
    rhPitches: list[int],
    hasLh: bool,
    prevRh: float,
    dtRh: float,
    rhStreaming: bool,
    isFastParallelOctave: bool,
    lhDominantFast: bool,
) -> float:
    """Right hand anatomy & stream-modulated register prior (resting center ~ 68 = G#4)."""
    if not rhPitches:
        return 0.0
    cost = _handAnatomyCost(rhPitches)
    regScale = 0.08 if (rhStreaming or (isFastParallelOctave and hasLh)) else 1.0
    bassScale = regScale if isFastParallelOctave else max(0.50, regScale)
    for p in rhPitches:
        if p <= 55:
            cost += regScale * 0.45 * float(56 - p)
        if p <= 48:
            cost += bassScale * 0.90 * float(49 - p)
        if p >= 60 and not lhDominantFast:
            cost -= 0.25
    cRh = 0.5 * (rhPitches[0] + rhPitches[-1])
    effPrev = prevRh if dtRh < 2.5 else (0.5 * prevRh + 0.5 * 68.0)
    cost += _leapMotionCost(cRh, effPrev, dtRh, rhStreaming)
    return cost


def _dominantStreamCost(own: list[int], allPitches: list[int], prev: float, m: int, edge: int) -> float:
    """Protects an active fast motor stream: `edge` is -1 for the right hand, 0 for the left hand."""
    if not own:
        if allPitches and abs(allPitches[edge] - prev) <= 14:
            return 6.2 if m == 1 else 8.8
        return 0.0
    return -5.0 if abs(own[edge] - prev) <= 14 else 0.0


def _fastStreamChordPenalty(
    lhPitches: list[int],
    rhPitches: list[int],
    lhStreaming: bool,
    lhDominantFast: bool,
) -> float:
    if len(lhPitches) < 2 or (rhPitches and (rhPitches[-1] - lhPitches[-1]) > 12):
        return 0.0
    if lhDominantFast and len(rhPitches) < 5 and lhPitches[-1] >= 68:
        return 4.8 + 0.5 * float(lhPitches[-1] - lhPitches[0])
    if (not lhDominantFast) and (not lhStreaming) and rhPitches and lhPitches[-1] >= 64:
        return 3.0
    return 0.0


def _fastRhStreamChordPenalty(
    lhPitches: list[int],
    rhPitches: list[int],
    prevRh: float,
    rhDominantFast: bool,
) -> float:
    if not rhDominantFast or lhPitches or len(rhPitches) < 2:
        return 0.0
    span = rhPitches[-1] - rhPitches[0]
    if span < 7 or span == 12 or rhPitches[0] > 61:
        return 0.0
    if abs(float(rhPitches[-1]) - prevRh) <= 10.0 and abs(float(rhPitches[0]) - prevRh) >= 5.0:
        return 5.5 + 0.45 * float(span - 6)
    return 0.0


def _isOppositeStreamCloser(p: int, ownPrev: float, otherPrev: float, otherStreaming: bool) -> bool:
    if not otherStreaming:
        return False
    dOther = abs(float(p) - otherPrev)
    return dOther <= 5.0 and abs(float(p) - ownPrev) >= dOther + 6.0


def _isSingleHandBassOctave(allP: list[int], isFastParallelOctave: bool) -> bool:
    return len(allP) == 2 and (not isFastParallelOctave) and max(allP) <= 60 and (max(allP) - min(allP)) == 12


def _fastLhStreamAbsorptionPenalty(
    lhPitches: list[int],
    rhPitches: list[int],
    prevRh: float,
    lhDominantFast: bool,
) -> float:
    if not lhDominantFast or lhPitches or len(rhPitches) < 2:
        return 0.0
    span = rhPitches[-1] - rhPitches[0]
    if span < 8 or span == 12 or (rhPitches[1] - rhPitches[0]) < 5:
        return 0.0
    if (rhPitches[-1] - rhPitches[1]) <= 6 or abs(float(rhPitches[0]) - prevRh) >= 5.0:
        return 9.5 + 0.5 * float(span - 7)
    return 0.0


def _isCompactSingleHandUnderDistantOpp(
    allP: list[int],
    prevLh: float,
    prevRh: float,
    isFastParallelOctave: bool,
) -> bool:
    if isFastParallelOctave or (allP[-1] - allP[0]) > 12:
        return False
    nearLh = min(abs(allP[0] - prevLh), abs(allP[-1] - prevLh))
    nearRh = min(abs(allP[0] - prevRh), abs(allP[-1] - prevRh))
    return (abs(allP[-1] - prevRh) > 14.0 and nearLh <= 18.0) or (
        abs(allP[0] - prevLh) > 14.0 and nearRh <= 18.0
    )


def _isCompactSingleHandDyad(
    allP: list[int],
    prevLh: float,
    prevRh: float,
    isFastParallelOctave: bool,
) -> bool:
    if isFastParallelOctave or len(allP) < 2:
        return False
    span = allP[-1] - allP[0]
    if len(allP) >= 3 and span <= 8 and (allP[-1] <= 56 or allP[0] >= 60):
        return True
    if len(allP) != 2 or span > 4:
        return False
    d0Lh = abs(allP[0] - prevLh)
    d0Rh = abs(allP[0] - prevRh)
    d1Lh = abs(allP[1] - prevLh)
    d1Rh = abs(allP[1] - prevRh)
    return (d0Rh + 4.0 <= d0Lh and d1Rh <= d1Lh) or (d1Lh + 4.0 <= d1Rh and d0Lh <= d0Rh)


def _streamContinuityCost(
    lhPitches: list[int],
    rhPitches: list[int],
    prevLh: float,
    prevRh: float,
    flags: tuple[bool, bool, bool, bool],
    isFastParallelOctave: bool = False,
) -> float:
    """Voice-Stream Continuity (protects active fast motor streams without tearing compact <=12-semitone chords)."""
    lhStreaming, rhStreaming, lhDominantFast, rhDominantFast = flags
    allP = lhPitches + rhPitches
    m = len(allP)
    if rhDominantFast:
        if m == 1 and _isOppositeStreamCloser(allP[0], prevRh, prevLh, lhStreaming):
            return 0.0
        pen = _dominantStreamCost(rhPitches, allP, prevRh, m, -1)
        pen += _fastStreamChordPenalty(lhPitches, rhPitches, lhStreaming, False)
        pen += _fastRhStreamChordPenalty(lhPitches, rhPitches, prevRh, True)
        return pen
    if lhDominantFast:
        if m == 1 and _isOppositeStreamCloser(allP[0], prevLh, prevRh, rhStreaming):
            return 0.0
        pen = _dominantStreamCost(lhPitches, allP, prevLh, m, 0)
        pen += _fastStreamChordPenalty(lhPitches, rhPitches, lhStreaming, True)
        pen += _fastLhStreamAbsorptionPenalty(lhPitches, rhPitches, prevRh, True)
        return pen
    if rhStreaming and lhStreaming and m >= 2:
        if (
            _isSingleHandBassOctave(allP, isFastParallelOctave)
            or _isCompactSingleHandUnderDistantOpp(allP, prevLh, prevRh, isFastParallelOctave)
            or _isCompactSingleHandDyad(allP, prevLh, prevRh, isFastParallelOctave)
        ):
            return 0.0
        return -4.5 if (lhPitches and rhPitches) else 5.5
    return 0.0


def _handCrossingCost(
    lhPitches: list[int],
    rhPitches: list[int],
    prevLh: float,
    prevRh: float,
    dtLh: float,
    dtRh: float,
) -> float:
    cost = 0.0
    if lhPitches and not rhPitches and lhPitches[-1] > prevRh + 5 and dtRh < 0.7:
        cost += 2.2 * float(lhPitches[-1] - prevRh - 5)
    if rhPitches and not lhPitches and rhPitches[0] < prevLh - 5 and dtLh < 0.7:
        cost += 2.2 * float(prevLh - 5 - rhPitches[0])
    return cost


def _dualVoiceTiebreakCost(
    lhPitches: list[int],
    rhPitches: list[int],
    isFastParallelOctave: bool,
    lhStreaming: bool,
    rhStreaming: bool,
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
    prior: OrchestrationPrior | None,
    priorWeight: float,
    lhPitches: list[int],
    rhPitches: list[int],
    prevLh: float,
    prevRh: float,
    dtLh: float,
    dtRh: float,
    lhId: str = "piano_lh",
    rhId: str = "piano_rh",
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
    lhPitches: list[int],
    rhPitches: list[int],
    prevLh: float,
    prevRh: float,
    dtLh: float,
    dtRh: float,
    prior: OrchestrationPrior | None = None,
    priorWeight: float = 0.08,
    isFastParallelOctave: bool = False,
    lhStreaming: bool = False,
    rhStreaming: bool = False,
    lhDominantFast: bool = False,
    rhDominantFast: bool = False,
    lhId: str = "piano_lh",
    rhId: str = "piano_rh",
    includeCrossing: bool = True,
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
        lhPitches,
        rhPitches,
        prevLh,
        prevRh,
        (lhStreaming, rhStreaming, lhDominantFast, rhDominantFast),
        isFastParallelOctave,
    )
    if m >= 3 and lhPitches and rhPitches:
        cost -= 0.22 * float(min(14, max(0, rhPitches[0] - lhPitches[-1])))
    if includeCrossing:
        cost += _handCrossingCost(lhPitches, rhPitches, prevLh, prevRh, dtLh, dtRh)
    cost += _dualVoiceTiebreakCost(lhPitches, rhPitches, isFastParallelOctave, lhStreaming, rhStreaming)
    cost += _priorCost(prior, priorWeight, lhPitches, rhPitches, prevLh, prevRh, dtLh, dtRh, lhId=lhId, rhId=rhId)
    return cost


def _canJoinCluster(
    cur: list[RawPianoNote],
    n: RawPianoNote,
    curT0: float,
    prevT0: float | None,
    clusterWindowSec: float,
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


def _clusterPianoOnsets(ordered: list[RawPianoNote], clusterWindowSec: float) -> list[list[RawPianoNote]]:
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
    clusters: list[list[RawPianoNote]],
    runIdx: list[int],
    clTimes: list[float],
    hiMax: int,
) -> bool:
    runSet = set(runIdx)
    tLo = clTimes[runIdx[0]] - 0.35
    tHi = clTimes[runIdx[-1]] + 0.35
    minTreble = max(64, hiMax + 12)
    return any(
        idx not in runSet and tLo <= clTimes[idx] <= tHi and clusters[idx][-1].midiPitch >= minTreble
        for idx in range(len(clusters))
    )


def _summarizeTwoHandRunGeometry(
    clusters: list[list[RawPianoNote]],
    spans: list[int],
    runIdx: list[int],
) -> tuple[int, int, int, int, int, int, bool]:
    wideCnt = 0
    octCnt = 0
    dyadCnt = 0
    loMin = 128
    loMax = -1
    hiMax = -1
    straddlesMidC = False
    for r in runIdx:
        sp = spans[r]
        wideCnt += int(sp >= 14)
        octCnt += int(sp >= 12)
        dyadCnt += int(len(clusters[r]) == 2)
        loP = clusters[r][0].midiPitch
        hiP = clusters[r][-1].midiPitch
        loMin = min(loMin, loP)
        loMax = max(loMax, loP)
        hiMax = max(hiMax, hiP)
        if loP < 60 < hiP:
            straddlesMidC = True
    return wideCnt, octCnt, dyadCnt, loMin, loMax, hiMax, straddlesMidC


def _isTrueTwoHandRun(
    clusters: list[list[RawPianoNote]],
    spans: list[int],
    runIdx: list[int],
    clTimes: list[float],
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
    clusters: list[list[RawPianoNote]],
    cand: list[bool],
    clTimes: list[float],
    j: int,
) -> int | None:
    nCl = len(clusters)
    tJ = clTimes[j]
    loJ = clusters[j][0].midiPitch
    hiJ = clusters[j][-1].midiPitch
    compactJ = (hiJ - loJ) <= 12
    steps = ((1, 0.28), (2, 0.52), (3, 0.56)) if len(clusters[j]) == 2 else ((1, 0.28), (2, 0.52))
    for step, hiDt in steps:
        nxt = j + step
        if nxt < nCl and cand[nxt] and 0.036 <= (clTimes[nxt] - tJ) <= hiDt:
            loN = clusters[nxt][0].midiPitch
            hiN = clusters[nxt][-1].midiPitch
            if compactJ and (hiN - loN) <= 12 and (abs(loN - loJ) > 12 or abs(hiN - hiJ) > 12):
                continue
            return nxt
    return None


def _isIsolatedBassOctaveUnderTreble(
    clusters: list[list[RawPianoNote]],
    spans: list[int],
    clTimes: list[float],
    r: int,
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


def _fastDualVoiceMask(clusters: list[list[RawPianoNote]], clTimes: list[float]) -> list[bool]:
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
        nxt = _nextTwoHandRunIdx(clusters, cand, clTimes, j)
        while nxt is not None:
            j = nxt
            runIdx.append(j)
            nxt = _nextTwoHandRunIdx(clusters, cand, clTimes, j)
        if len(runIdx) >= 2 and _isTrueTwoHandRun(clusters, spans, runIdx, clTimes):
            for r in runIdx:
                if not _isIsolatedBassOctaveUnderTreble(clusters, spans, clTimes, r):
                    mask[r] = True
        i = j + 1
    return mask


def _advanceHandState(
    handPitches: list[int],
    pCenter: float,
    tLast: float,
    run: int,
    ioi: float,
    dt: float,
    tNow: float,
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
    rLh: int,
    rRh: int,
    dtLh: float,
    dtRh: float,
    ioiLh: float,
    ioiRh: float,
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
    handPitches: list[int],
    handOffsets: list[float],
    tNow: float,
    minSpan: int = 5,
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
    handPitches: list[int],
    handOffsets: list[float],
    prevHeld: _HeldNotes,
    tNow: float,
    isPedaled: bool = False,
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
    lhP: list[int],
    rhP: list[int],
    lhOffs: list[float],
    rhOffs: list[float],
    hLh: _HeldNotes,
    hRh: _HeldNotes,
    tNow: float,
    isPedaled: bool,
    lhStreaming: bool = False,
) -> tuple[float, bool, bool]:
    if isPedaled:
        return 0.0, False, False
    lhPen = _heldSpanConflict(lhP, hLh, tNow)
    rhPen = _heldSpanConflict(rhP, hRh, tNow)
    rhMinSpan = 3 if lhStreaming else 5
    relPen = _intraChordReleaseDivCost(lhP, lhOffs, tNow) + _intraChordReleaseDivCost(
        rhP, rhOffs, tNow, minSpan=rhMinSpan
    )
    lhCross = _isFreeHandCrossing(lhP, rhP, hRh, lhPen, tNow)
    rhCross = _isFreeHandCrossing(rhP, lhP, hLh, rhPen, tNow)
    return lhPen + rhPen + relPen, lhCross, rhCross


def _shouldWaiveRhDom(waiveRhDomLhEntry: bool, rhDomFast: bool, m: int, k: int, pRh: float, p0: int) -> bool:
    return waiveRhDomLhEntry and rhDomFast and m == 1 and k == 1 and (pRh - float(p0)) >= 8.0


def _expandBeam(
    prevBeam: list[BeamState],
    pitches: list[int],
    tNow: float,
    fDual: bool,
    prior: OrchestrationPrior | None,
    offsets: list[float] | None = None,
    prevHeld: list[tuple[_HeldNotes, _HeldNotes]] | None = None,
    outHeld: dict[int, tuple[_HeldNotes, _HeldNotes]] | None = None,
    lhId: str = "piano_lh",
    rhId: str = "piano_rh",
    neuralCosts: np.ndarray | None = None,
    isPedaled: bool = False,
    waiveRhDomLhEntry: bool = False,
) -> list[BeamState]:
    candidates: list[BeamState] = []
    m = len(pitches)
    offs = offsets if offsets is not None else [tNow + 0.05] * m
    for bIdx, (prevCost, pLh, pRh, tLh, tRh, rLh, rRh, ioiLh, ioiRh, _, _) in enumerate(prevBeam):
        dtLh = max(0.02, tNow - tLh)
        dtRh = max(0.02, tNow - tRh)
        hLh, hRh = prevHeld[bIdx] if prevHeld is not None else ((), ())
        lhStreaming, rhStreaming, lhDomFast, rhDomFast = _streamFlags(rLh, rRh, dtLh, dtRh, ioiLh, ioiRh)
        for k in range(m + 1):
            lhP = pitches[:k]
            rhP = pitches[k:]
            heldPen, lhCross, rhCross = _heldAndReleaseCost(
                lhP, rhP, offs[:k], offs[k:], hLh, hRh, tNow, isPedaled, lhStreaming=lhStreaming
            )
            effRhDom = False if _shouldWaiveRhDom(waiveRhDomLhEntry, rhDomFast, m, k, pRh, pitches[0]) else rhDomFast
            neuralStep = float(neuralCosts[k]) if neuralCosts is not None else 0.0
            partCost = _handPartitionCost(
                lhP,
                rhP,
                pLh,
                pRh,
                dtLh,
                dtRh,
                prior=prior,
                isFastParallelOctave=fDual,
                lhStreaming=lhStreaming or lhCross,
                rhStreaming=rhStreaming or rhCross,
                lhDominantFast=lhDomFast,
                rhDominantFast=effRhDom,
                lhId=lhId,
                rhId=rhId,
                includeCrossing=not (lhCross or rhCross),
            )
            stepCost = partCost + heldPen + neuralStep
            newLh, newTl, newRl, newIl = _advanceHandState(lhP, pLh, tLh, rLh, ioiLh, dtLh, tNow)
            newRh, newTr, newRr, newIr = _advanceHandState(rhP, pRh, tRh, rRh, ioiRh, dtRh, tNow)
            cand: BeamState = (prevCost + stepCost, newLh, newRh, newTl, newTr, newRl, newRr, newIl, newIr, bIdx, k)
            candidates.append(cand)
            if outHeld is not None:
                outHeld[id(cand)] = (
                    _updateHeldSpan(lhP, offs[:k], hLh, tNow, isPedaled=isPedaled),
                    _updateHeldSpan(rhP, offs[k:], hRh, tNow, isPedaled=isPedaled),
                )
    return candidates


def _ioiRegime(ioi: float) -> int:
    if ioi <= 0.155:
        return 0
    return 1 if ioi <= 0.28 else 2


def _heldSpanBucket(held: _HeldNotes) -> int:
    if not held:
        return 0
    span = max(p for p, _ in held) - min(p for p, _ in held)
    if span <= 6:
        return 1
    return 2 if span <= 12 else 3


def _pruneBeam(
    candidates: list[BeamState],
    beamWidth: int,
    heldMap: dict[int, tuple[_HeldNotes, _HeldNotes]] | None = None,
) -> list[BeamState]:
    """Deduplicate states by centers, runs, IOI regimes, and held-finger span buckets before pruning."""
    if beamWidth <= 0:
        raise ValueError(f"beamWidth must be positive, got {beamWidth}")
    valid = sorted(
        (c for c in candidates if math.isfinite(c[0]) and math.isfinite(c[1]) and math.isfinite(c[2])),
        key=lambda s: s[0],
    )
    nextBeam: list[BeamState] = []
    seenBins: set[tuple[int, int, int, int, int, int, int, int]] = set()
    for cand in valid:
        hPair = heldMap.get(id(cand), ((), ())) if heldMap is not None else ((), ())
        key = (
            int(round(cand[1] / 2.0)),
            int(round(cand[2] / 2.0)),
            min(4, cand[5]),
            min(4, cand[6]),
            _ioiRegime(cand[7]),
            _ioiRegime(cand[8]),
            _heldSpanBucket(hPair[0]),
            _heldSpanBucket(hPair[1]),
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
    clusters: list[list[RawPianoNote]],
    splits: list[int],
    lhId: str,
    rhId: str,
    durationSec: float | None = None,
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
            cnt = sum(
                1 for j in range(i, min(nCl, i + 8)) if strongLh[j] and (clTimes[j] - clTimes[i]) <= 0.70
            )
            mask[i] = cnt >= 3
    return mask


def _boundNeuralClusterCosts(rawCosts: np.ndarray, chordSize: int) -> np.ndarray:
    b2Cap = 2.0 * math.sqrt(float(min(max(1, chordSize), 5)))
    base = rawCosts - float(np.min(rawCosts)) if rawCosts.size else rawCosts
    return np.minimum(base, b2Cap)


def _predictOrderedRhProbs(ordered: list, clusterWindowSec: float) -> tuple[np.ndarray, float] | None:
    n = len(ordered)
    pitches = np.fromiter((int(x.midiPitch) for x in ordered), dtype=np.int32, count=n)
    onsets = np.fromiter((float(x.onsetSec) for x in ordered), dtype=np.float64, count=n)
    offsets = np.fromiter((float(x.offsetSec) for x in ordered), dtype=np.float64, count=n)
    rawCids = [getattr(x, "chordClusterId", None) for x in ordered]
    if all(c is not None for c in rawCids):
        return predictRightHandProbs(
            pitches,
            onsets,
            offsets,
            clusterWindowSec=clusterWindowSec,
            chordClusterIds=np.asarray(rawCids, dtype=np.int64),
        )
    return predictRightHandProbs(pitches, onsets, offsets, clusterWindowSec=clusterWindowSec)


def _computeClusterNeuralPriors(
    ordered: list,
    clusters: list[list],
    clTimes: list[float],
    clusterWindowSec: float,
    neuralPriorWeight: float | None,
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
    bounded = [_boundNeuralClusterCosts(clusterNeuralPriorCosts(cp, effLam), len(cp)) for cp in clProbs]
    return bounded, _sustainedNeuralLhEntryMask(clusters, clTimes, clProbs)


def _isSustainPedalDown(tNow: float, pedalIntervals: list[tuple[float, float]] | None) -> bool:
    if not pedalIntervals:
        return False
    return any((s - 0.02) <= tNow <= (e + 0.02) for s, e in pedalIntervals)


def _solveHandSplits(
    ordered: list,
    clusterWindowSec: float,
    beamWidth: int,
    prior: OrchestrationPrior | None,
    lhId: str = "piano_lh",
    rhId: str = "piano_rh",
    neuralPriorWeight: float | None = None,
    pedalIntervals: list[tuple[float, float]] | None = None,
) -> tuple[list[list], list[int]]:
    clusters = _clusterPianoOnsets(ordered, clusterWindowSec)
    clTimes = [float(np.mean([n.onsetSec for n in cl])) for cl in clusters]
    fastDualVoice = _fastDualVoiceMask(clusters, clTimes)
    neuralByCl, sustainedLh = _computeClusterNeuralPriors(
        ordered, clusters, clTimes, clusterWindowSec, neuralPriorWeight
    )
    firstT = clTimes[0]
    initState: BeamState = (0.0, 48.0, 68.0, firstT - 4.0, firstT - 4.0, 0, 0, 0.40, 0.40, -1, 0)
    trellis: list[list[BeamState]] = [[initState]]
    curHeld: list[tuple[_HeldNotes, _HeldNotes]] = [((), ())]
    for cIdx, cluster in enumerate(clusters):
        pitches = [n.midiPitch for n in cluster]
        offsets = [n.offsetSec for n in cluster]
        heldMap: dict[int, tuple[_HeldNotes, _HeldNotes]] = {}
        cNeural = neuralByCl[cIdx] if neuralByCl is not None else None
        candidates = _expandBeam(
            trellis[-1],
            pitches,
            clTimes[cIdx],
            fastDualVoice[cIdx],
            prior,
            offsets,
            curHeld,
            heldMap,
            lhId=lhId,
            rhId=rhId,
            neuralCosts=cNeural,
            isPedaled=_isSustainPedalDown(clTimes[cIdx], pedalIntervals),
            waiveRhDomLhEntry=sustainedLh[cIdx],
        )
        pruned = _pruneBeam(candidates, beamWidth, heldMap=heldMap)
        trellis.append(pruned)
        curHeld = [heldMap.get(id(s), ((), ())) for s in pruned]
    return clusters, _backtrackSplits(trellis, len(clusters))


def splitPianoHandsDp(
    rawNotes: list[RawPianoNote],
    rhId: str = "piano_rh",
    lhId: str = "piano_lh",
    clusterWindowSec: float = 0.035,
    beamWidth: int = 24,
    prior: OrchestrationPrior | None = None,
    durationSec: float | None = None,
    neuralPriorWeight: float | None = None,
    pedalIntervals: list[tuple[float, float]] | None = None,
) -> list[NoteEvent]:
    """Voice-Stream Continuity Beam-Viterbi Ergonomic Piano Hand Splitter."""
    if not rawNotes:
        return []
    ordered = sorted(rawNotes, key=lambda n: (n.onsetSec, n.midiPitch))
    clusters, splits = _solveHandSplits(
        ordered,
        clusterWindowSec,
        beamWidth,
        prior,
        lhId=lhId,
        rhId=rhId,
        neuralPriorWeight=neuralPriorWeight,
        pedalIntervals=pedalIntervals,
    )
    return _emitSplitEvents(clusters, splits, lhId, rhId, durationSec=durationSec)
