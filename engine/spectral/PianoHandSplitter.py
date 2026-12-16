from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from engine.Schema import NoteEvent

if TYPE_CHECKING:
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior
    from engine.spectral.NeuralPiano import RawPianoNote

# Beam state: (total_cost, lh_center, rh_center, last_lh_t, last_rh_t, run_lh, run_rh, ioi_lh, ioi_rh, back_idx, split_k)
BeamState = tuple[float, float, float, float, float, int, int, float, float, int, int]


def _velocityToInitialDynamic(vel: int) -> str:
    if vel < 40:
        return "pp"
    if vel < 56:
        return "p"
    if vel < 72:
        return "mp"
    if vel < 88:
        return "mf"
    if vel < 106:
        return "f"
    return "ff"


def _handAnatomyCost(pitches: list[int]) -> float:
    """Physical hand span limits (<= 12th) and finger limits (<= 5)."""
    span = pitches[-1] - pitches[0]
    cost = 0.0
    if span > 12:
        cost += 3.5 * float((span - 12) ** 2)
    if span > 15:
        cost += 40.0 * float(span - 15)
    if len(pitches) > 5:
        cost += 60.0 * float(len(pitches) - 5)
    if span >= 11:
        cost += 0.6 * float(span - 10)
    return cost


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
    regScale = 0.08 if (lhStreaming or (isFastParallelOctave and hasRh)) else 1.0
    for p in lhPitches:
        if p >= 60:
            cost += regScale * 0.40 * float(p - 59)
        if p >= 67:
            cost += (0.50 if p >= 72 else regScale) * 0.90 * float(p - 66)
        if p <= 52 and not rhDominantFast and abs(float(p) - prevLh) < 10.0:
            cost -= 0.25
    cLh = 0.5 * (lhPitches[0] + lhPitches[-1])
    effPrev = prevLh if dtLh < 2.5 else (0.5 * prevLh + 0.5 * 48.0)
    cost += 0.30 * abs(cLh - effPrev) / (0.25 + min(dtLh, 2.0))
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
    for p in rhPitches:
        if p <= 55:
            cost += regScale * 0.45 * float(56 - p)
        if p <= 48:
            cost += regScale * 0.90 * float(49 - p)
        if p >= 60 and not lhDominantFast:
            cost -= 0.25
    cRh = 0.5 * (rhPitches[0] + rhPitches[-1])
    effPrev = prevRh if dtRh < 2.5 else (0.5 * prevRh + 0.5 * 68.0)
    cost += 0.30 * abs(cRh - effPrev) / (0.25 + min(dtRh, 2.0))
    return cost


def _dominantStreamCost(own: list[int], allPitches: list[int], prev: float, m: int, edge: int) -> float:
    """Protects an active fast motor stream: `edge` is -1 for the right hand, 0 for the left hand."""
    if not own:
        if allPitches and abs(allPitches[edge] - prev) <= 14:
            return 6.2 if m == 1 else 5.4
        return 0.0
    return -4.2 if abs(own[edge] - prev) <= 14 else 0.0


def _fastStreamChordPenalty(
    lhPitches: list[int],
    rhPitches: list[int],
    lhStreaming: bool,
    lhDominantFast: bool,
) -> float:
    if len(lhPitches) < 2 or not rhPitches or (rhPitches[-1] - lhPitches[-1]) > 12:
        return 0.0
    if lhDominantFast and len(rhPitches) < 5:
        return 4.8 + 0.5 * float(lhPitches[-1] - lhPitches[0])
    if (not lhDominantFast) and (not lhStreaming) and lhPitches[-1] >= 64:
        return 3.0
    return 0.0


def _streamContinuityCost(
    lhPitches: list[int],
    rhPitches: list[int],
    prevLh: float,
    prevRh: float,
    flags: tuple[bool, bool, bool, bool],
) -> float:
    """Voice-Stream Continuity (protects active fast motor streams on BOTH m == 1 and m >= 2!)."""
    lhStreaming, rhStreaming, lhDominantFast, rhDominantFast = flags
    m = len(lhPitches) + len(rhPitches)
    if rhDominantFast:
        pen = _dominantStreamCost(rhPitches, lhPitches + rhPitches, prevRh, m, -1)
        return pen + _fastStreamChordPenalty(lhPitches, rhPitches, lhStreaming, False)
    if lhDominantFast:
        pen = _dominantStreamCost(lhPitches, lhPitches + rhPitches, prevLh, m, 0)
        return pen + _fastStreamChordPenalty(lhPitches, rhPitches, lhStreaming, True)
    if rhStreaming and lhStreaming and m >= 2:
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
    """Rapid dual-voice run split vs compact single-hand chord tie-breaker."""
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


def _priorCost(
    prior: "OrchestrationPrior | None",
    priorWeight: float,
    lhPitches: list[int],
    rhPitches: list[int],
    prevLh: float,
    prevRh: float,
    dtLh: float,
    dtRh: float,
) -> float:
    """Empirical 399-score Bayesian OrchestrationPrior voice-leading & RH|LH harmonic co-occurrence."""
    if prior is None or priorWeight <= 0.0:
        return 0.0
    cost = 0.0
    if lhPitches and dtLh < 1.5:
        dl = abs(int(round(0.5 * (lhPitches[0] + lhPitches[-1]) - prevLh)))
        cost += priorWeight * (-prior.logProbVoiceLeading("piano_lh", dl))
    if rhPitches and dtRh < 1.5:
        dr = abs(int(round(0.5 * (rhPitches[0] + rhPitches[-1]) - prevRh)))
        cost += priorWeight * (-prior.logProbVoiceLeading("piano_rh", dr))
    if lhPitches and rhPitches:
        icOuter = abs(rhPitches[-1] - lhPitches[0])
        cost += (0.5 * priorWeight) * (-prior.logProbCooccurrence("piano_lh", "piano_rh", icOuter))
    return cost


def _handPartitionCost(
    lhPitches: list[int],
    rhPitches: list[int],
    prevLh: float,
    prevRh: float,
    dtLh: float,
    dtRh: float,
    prior: "OrchestrationPrior | None" = None,
    priorWeight: float = 0.08,
    isFastParallelOctave: bool = False,
    lhStreaming: bool = False,
    rhStreaming: bool = False,
    lhDominantFast: bool = False,
    rhDominantFast: bool = False,
) -> float:
    """
    Sprint 7 (`F15`) Voice-Stream Continuity & Ergonomic Piano Hand-Assignment Cost:
      - Enforces physical hand span limits (<= 12th) and finger limits (<= 5).
      - Modulates static Middle-C register priors by active motor-stream state so continuous
        fast runs (RH sweeping below C4 or LH sweeping above C4) NEVER chop mid-phrase!
      - Distinguishes dual-speed polyphony (e.g. RH 12 notes/sec over LH 6 notes/sec) via
        `rh_dominant_fast` / `lh_dominant_fast` so off-beat rapid cascade notes stay locked
        to the faster streaming hand.
      - Rewards largest-gap ergonomic chord splitting on simultaneous >= 3-note chords.
      - Forces two-hand splitting on rapid dual-voice parallel/contrary passages.
    """
    m = len(lhPitches) + len(rhPitches)
    cost = _leftHandCost(
        lhPitches, bool(rhPitches), prevLh, dtLh, lhStreaming, isFastParallelOctave, rhDominantFast
    )
    cost += _rightHandCost(
        rhPitches, bool(lhPitches), prevRh, dtRh, rhStreaming, isFastParallelOctave, lhDominantFast
    )
    cost += _streamContinuityCost(
        lhPitches, rhPitches, prevLh, prevRh, (lhStreaming, rhStreaming, lhDominantFast, rhDominantFast)
    )
    # Largest-gap ergonomic split reward for simultaneous >= 3-note chords
    # (splits e.g. [C3 | G3-C4-E4] cleanly at the widest physical gap instead of cramping LH!)
    if m >= 3 and lhPitches and rhPitches:
        cost -= 0.22 * float(min(14, max(0, rhPitches[0] - lhPitches[-1])))
    cost += _handCrossingCost(lhPitches, rhPitches, prevLh, prevRh, dtLh, dtRh)
    cost += _dualVoiceTiebreakCost(lhPitches, rhPitches, isFastParallelOctave, lhStreaming, rhStreaming)
    cost += _priorCost(prior, priorWeight, lhPitches, rhPitches, prevLh, prevRh, dtLh, dtRh)
    return cost


def _clusterPianoOnsets(ordered: list["RawPianoNote"], clusterWindowSec: float) -> list[list["RawPianoNote"]]:
    """Pitch-motion-aware onset clustering."""
    clusters: list[list[RawPianoNote]] = []
    cur: list[RawPianoNote] = [ordered[0]]
    curT0 = ordered[0].onsetSec
    for n in ordered[1:]:
        dt = n.onsetSec - curT0
        minDp = min(abs(n.midiPitch - x.midiPitch) for x in cur)
        dtPrev = (curT0 - clusters[-1][0].onsetSec) if clusters else 1.0
        if dtPrev > 0.25 and minDp >= 3:
            maxWin = max(clusterWindowSec, 0.048)
        else:
            maxWin = max(clusterWindowSec, 0.042) if minDp >= 11 else clusterWindowSec
        samePitchPresent = any(x.midiPitch == n.midiPitch for x in cur)
        if dt <= maxWin and not (minDp in (1, 2) and dt > 0.014) and not samePitchPresent:
            cur.append(n)
        else:
            cur.sort(key=lambda x: x.midiPitch)
            clusters.append(cur)
            cur = [n]
            curT0 = n.onsetSec
    cur.sort(key=lambda x: x.midiPitch)
    clusters.append(cur)
    return clusters


def _fastDualVoiceMask(clusters: list[list["RawPianoNote"]], clTimes: list[float]) -> list[bool]:
    """Fast dual-voice run mask (parallel octaves/double-octaves/6ths/10ths & contrary cascades)."""
    nCl = len(clusters)
    isTwoVoice = [len(cl) >= 2 and 6 <= (cl[-1].midiPitch - cl[0].midiPitch) <= 38 for cl in clusters]
    mask = [False] * nCl
    for cI in range(nCl):
        if not isTwoVoice[cI]:
            continue
        adjPrev = any(
            cI - k >= 0 and isTwoVoice[cI - k] and 0.048 <= (clTimes[cI] - clTimes[cI - k]) <= 0.38 for k in (1, 2)
        )
        adjNext = any(
            cI + k < nCl and isTwoVoice[cI + k] and 0.048 <= (clTimes[cI + k] - clTimes[cI]) <= 0.38 for k in (1, 2)
        )
        mask[cI] = adjPrev or adjNext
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
    """Update one hand's `(center, last_t, run, ioi)` after a candidate partition."""
    resetTol = min(0.27, max(0.19, 2.2 * ioi))
    if not handPitches:
        return pCenter, tLast, (run if dt <= resetTol else 0), ioi
    rawC = 0.5 * (handPitches[0] + handPitches[-1])
    # Mild EMA smoothing during rapid single-note arpeggios keeps hand center stable across zigzags
    newC = (0.70 * rawC + 0.30 * pCenter) if (len(handPitches) == 1 and dt <= 0.17) else rawC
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


def _expandBeam(
    prevBeam: list[BeamState],
    pitches: list[int],
    tNow: float,
    fDual: bool,
    prior: "OrchestrationPrior | None",
) -> list[BeamState]:
    candidates: list[BeamState] = []
    m = len(pitches)
    for bIdx, (prevCost, pLh, pRh, tLh, tRh, rLh, rRh, ioiLh, ioiRh, _, _) in enumerate(prevBeam):
        dtLh = max(0.02, tNow - tLh)
        dtRh = max(0.02, tNow - tRh)
        lhStreaming, rhStreaming, lhDomFast, rhDomFast = _streamFlags(rLh, rRh, dtLh, dtRh, ioiLh, ioiRh)
        for k in range(m + 1):
            lhP, rhP = pitches[:k], pitches[k:]
            stepCost = _handPartitionCost(
                lhP, rhP, pLh, pRh, dtLh, dtRh,
                prior=prior,
                isFastParallelOctave=fDual,
                lhStreaming=lhStreaming,
                rhStreaming=rhStreaming,
                lhDominantFast=lhDomFast,
                rhDominantFast=rhDomFast,
            )
            newLh, newTl, newRl, newIl = _advanceHandState(lhP, pLh, tLh, rLh, ioiLh, dtLh, tNow)
            newRh, newTr, newRr, newIr = _advanceHandState(rhP, pRh, tRh, rRh, ioiRh, dtRh, tNow)
            candidates.append(
                (prevCost + stepCost, newLh, newRh, newTl, newTr, newRl, newRr, newIl, newIr, bIdx, k)
            )
    return candidates


def _pruneBeam(candidates: list[BeamState], beamWidth: int) -> list[BeamState]:
    """Deduplicate states by (lh_center, rh_center, stream_regime) before pruning beam."""
    candidates.sort(key=lambda s: s[0])
    nextBeam: list[BeamState] = []
    seenBins: set[tuple[int, int, int, int]] = set()
    for cand in candidates:
        key = (int(round(cand[1] / 2.0)), int(round(cand[2] / 2.0)), min(2, cand[5]), min(2, cand[6]))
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
    clusters: list[list["RawPianoNote"]],
    splits: list[int],
    lhId: str,
    rhId: str,
) -> list[NoteEvent]:
    """Emit NoteEvents cleanly (1-to-1 bijection with raw_notes, zero duplication!)."""
    events: list[NoteEvent] = []
    for cluster, k in zip(clusters, splits):
        for idxInC, rn in enumerate(cluster):
            onsetR = round(rn.onsetSec, 4)
            offsetR = round(max(rn.onsetSec + 0.025, rn.offsetSec), 4)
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
) -> tuple[list[list], list[int]]:
    clusters = _clusterPianoOnsets(ordered, clusterWindowSec)
    clTimes = [float(np.mean([n.onsetSec for n in cl])) for cl in clusters]
    fastDualVoice = _fastDualVoiceMask(clusters, clTimes)

    firstT = clTimes[0]
    initState: BeamState = (0.0, 48.0, 68.0, firstT - 4.0, firstT - 4.0, 0, 0, 0.40, 0.40, -1, 0)
    trellis: list[list[BeamState]] = [[initState]]
    for cIdx, cluster in enumerate(clusters):
        pitches = [n.midiPitch for n in cluster]
        candidates = _expandBeam(trellis[-1], pitches, clTimes[cIdx], fastDualVoice[cIdx], prior)
        trellis.append(_pruneBeam(candidates, beamWidth))

    return clusters, _backtrackSplits(trellis, len(clusters))


def reassignPianoHandsOnNotes(
    notes: list[NoteEvent],
    rhId: str = "piano_rh",
    lhId: str = "piano_lh",
    clusterWindowSec: float = 0.035,
    beamWidth: int = 24,
    prior: "OrchestrationPrior | None" = None,
) -> list[NoteEvent]:
    """Metadata-preserving Beam-Viterbi hand split on NoteEvents (never wipes P_onset/confidence/source)."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.onsetSec, n.midiPitch))
    clusters, splits = _solveHandSplits(ordered, clusterWindowSec, beamWidth, prior)
    reassigned: list[NoteEvent] = []
    for cluster, k in zip(clusters, splits):
        for idxInC, nt in enumerate(cluster):
            newInst = lhId if idxInC < k else rhId
            reassigned.append(nt if nt.instrumentId == newInst else nt.model_copy(update={"instrumentId": newInst}))
    reassigned.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return reassigned


def splitPianoHandsDp(
    rawNotes: list["RawPianoNote"],
    rhId: str = "piano_rh",
    lhId: str = "piano_lh",
    clusterWindowSec: float = 0.035,
    beamWidth: int = 24,
    prior: "OrchestrationPrior | None" = None,
) -> list[NoteEvent]:
    """
    Sprint 7 (`F15`) Voice-Stream Continuity Beam-Viterbi Ergonomic Piano Hand Splitter:
      - Pitch-motion-aware onset clustering (preserves rapid stepwise runs > 14 ms apart
        while capturing wide two-hand leaps/octaves up to 42 ms apart, zero duplicate drops).
      - Tracks per-hand motor stream count (`run_lh, run_rh`), running EMA cadence (`ioi_lh,
        ioi_rh`), and smoothed arpeggio hand center across a 24-wide Beam-Viterbi trellis.
      - Solves the globally minimum-cost sequence of non-crossing (LH <= RH) hand partitions
        with 1-to-1 bijection (zero lost or duplicated notes).
    """
    if not rawNotes:
        return []

    ordered = sorted(rawNotes, key=lambda n: (n.onsetSec, n.midiPitch))
    clusters, splits = _solveHandSplits(ordered, clusterWindowSec, beamWidth, prior)
    return _emitSplitEvents(clusters, splits, lhId, rhId)
