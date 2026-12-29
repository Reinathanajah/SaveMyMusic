"""Biomechanical piano hand anatomy & stream-continuity cost helpers for `PianoHandSplitter`."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior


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
    lhPitches: list[int], hasRh: bool, prevLh: float, dtLh: float,
    lhStreaming: bool, isFastParallelOctave: bool, rhDominantFast: bool,
) -> float:
    """Left hand anatomy & stream-modulated register prior (resting center ~ 48 = C3)."""
    if not lhPitches:
        return 0.0
    cost = _handAnatomyCost(lhPitches)
    regScale = 0.08 if (lhStreaming or (isFastParallelOctave and hasRh)) else (0.30 if hasRh else 0.55)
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
    rhPitches: list[int], hasLh: bool, prevRh: float, dtRh: float,
    rhStreaming: bool, isFastParallelOctave: bool, lhDominantFast: bool,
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
    lhPitches: list[int], rhPitches: list[int], lhStreaming: bool, lhDominantFast: bool,
) -> float:
    if len(lhPitches) < 2 or (rhPitches and (rhPitches[-1] - lhPitches[-1]) > 12):
        return 0.0
    if lhDominantFast and len(rhPitches) < 5 and lhPitches[-1] >= 68:
        return 4.8 + 0.5 * float(lhPitches[-1] - lhPitches[0])
    if (not lhDominantFast) and (not lhStreaming) and rhPitches and lhPitches[-1] >= 64:
        return 3.0
    return 0.0


def _fastRhStreamChordPenalty(
    lhPitches: list[int], rhPitches: list[int], prevRh: float, rhDominantFast: bool,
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
    lhPitches: list[int], rhPitches: list[int], prevRh: float, lhDominantFast: bool,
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
    allP: list[int], prevLh: float, prevRh: float, isFastParallelOctave: bool,
) -> bool:
    if isFastParallelOctave or (allP[-1] - allP[0]) > 12:
        return False
    nearLh = min(abs(allP[0] - prevLh), abs(allP[-1] - prevLh))
    nearRh = min(abs(allP[0] - prevRh), abs(allP[-1] - prevRh))
    return (abs(allP[-1] - prevRh) > 14.0 and nearLh <= 18.0) or (
        abs(allP[0] - prevLh) > 14.0 and nearRh <= 18.0
    )


def _isCompactSingleHandDyad(
    allP: list[int], prevLh: float, prevRh: float, isFastParallelOctave: bool,
) -> bool:
    if isFastParallelOctave or len(allP) < 2:
        return False
    span = allP[-1] - allP[0]
    if len(allP) >= 3 and span <= 8 and (allP[-1] <= 56 or allP[0] >= 60):
        return True
    if len(allP) != 2 or span > 4:
        return False
    d0Lh, d0Rh = abs(allP[0] - prevLh), abs(allP[0] - prevRh)
    d1Lh, d1Rh = abs(allP[1] - prevLh), abs(allP[1] - prevRh)
    return (d0Rh + 4.0 <= d0Lh and d1Rh <= d1Lh) or (d1Lh + 4.0 <= d1Rh and d0Lh <= d0Rh)


def _streamContinuityCost(
    lhPitches: list[int], rhPitches: list[int], prevLh: float, prevRh: float,
    flags: tuple[bool, bool, bool, bool], isFastParallelOctave: bool = False,
) -> float:
    """Voice-Stream Continuity (protects active fast motor streams without tearing compact <=12-semitone chords)."""
    lhStreaming, rhStreaming, lhDominantFast, rhDominantFast = flags
    allP = lhPitches + rhPitches
    m = len(allP)
    if rhDominantFast:
        if m == 1 and _isOppositeStreamCloser(allP[0], prevRh, prevLh, lhStreaming):
            return 0.0
        pen = _dominantStreamCost(rhPitches, allP, prevRh, m, -1)
        return pen + _fastStreamChordPenalty(lhPitches, rhPitches, lhStreaming, False) + _fastRhStreamChordPenalty(lhPitches, rhPitches, prevRh, True)
    if lhDominantFast:
        if m == 1 and _isOppositeStreamCloser(allP[0], prevLh, prevRh, rhStreaming):
            return 0.0
        pen = _dominantStreamCost(lhPitches, allP, prevLh, m, 0)
        return pen + _fastStreamChordPenalty(lhPitches, rhPitches, lhStreaming, True) + _fastLhStreamAbsorptionPenalty(lhPitches, rhPitches, prevRh, True)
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
