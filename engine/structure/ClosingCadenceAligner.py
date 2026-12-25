"""Final cadence *allargando* barline alignment helpers for `MeterTempoMap`."""
from __future__ import annotations

import numpy as np

from engine.Schema import NoteEvent


def _extractClosingCadenceCluster(ordered: list[NoteEvent]) -> list[NoteEvent]:
    if not ordered:
        return []
    endIdx = len(ordered)
    while endIdx >= 2:
        tail = ordered[endIdx - 1]
        prevEnd = max(n.offsetSec for n in ordered[: endIdx - 1])
        if (tail.onsetSec - prevEnd) > 1.50 and (tail.offsetSec - tail.onsetSec) <= 0.14:
            endIdx -= 1
            continue
        break
    trimmed = ordered[:endIdx]
    lastOnset = trimmed[-1].onsetSec
    cadCluster: list[NoteEvent] = [trimmed[-1]]
    for n in reversed(trimmed[:-1]):
        dtLast = lastOnset - n.onsetSec
        if dtLast > 0.040:
            break
        if dtLast >= 0.018 and min(abs(n.midiPitch - c.midiPitch) for c in cadCluster) in (1, 2):
            break
        cadCluster.append(n)
    return cadCluster


def _clusterPrecedingRun(preNotes: list[NoteEvent]) -> list[list[NoteEvent]]:
    runClusters: list[list[NoteEvent]] = [[preNotes[0]]]
    for n in preNotes[1:]:
        if n.onsetSec - runClusters[-1][0].onsetSec <= 0.032:
            runClusters[-1].append(n)
        else:
            runClusters.append([n])
    return runClusters


def _isRapidRunToCadence(runClusters: list[list[NoteEvent]], cadCluster: list[NoteEvent]) -> bool:
    recentCl = runClusters[-min(12, len(runClusters)) :]
    clTimes = [float(np.mean([n.onsetSec for n in cl])) for cl in recentCl]
    iois = [clTimes[k] - clTimes[k - 1] for k in range(1, len(clTimes))]
    if not iois or float(np.median(iois)) > 0.14:
        return False
    medRunVel = float(np.median([max(n.velocity for n in cl) for cl in recentCl]))
    return len(cadCluster) >= 2 or max(n.velocity for n in cadCluster) >= medRunVel + 4.0


def _detectClosingCadenceRun(ordered: list[NoteEvent]) -> tuple[float, float] | None:
    """Return `(tCad, gapToCad)` if the piece ends with a rapid run into a closing cadence, else None."""
    cadCluster = _extractClosingCadenceCluster(ordered)
    if not cadCluster:
        return None
    tCad = min(n.onsetSec for n in cadCluster)
    cadIds = {id(n) for n in cadCluster}
    preNotes = [n for n in ordered if id(n) not in cadIds and (tCad - 1.80) <= n.onsetSec < tCad]
    if len(preNotes) < 6:
        return None
    runClusters = _clusterPrecedingRun(preNotes)
    if len(runClusters) < 6:
        return None
    gapToCad = tCad - max(n.onsetSec for n in runClusters[-1])
    if gapToCad < 0.004 or gapToCad > 0.26:
        return None
    return (tCad, gapToCad) if _isRapidRunToCadence(runClusters, cadCluster) else None


def _rescalePenultimateBar(
    allBeats: list[float],
    downbeats: list[int],
    dbIdx: int,
    tsNum: int,
    tAnchor: float,
    shift: float,
    medDt: float,
) -> tuple[list[float], list[int]]:
    if tsNum < 2 or dbIdx < tsNum or dbIdx >= len(allBeats) or medDt <= 0.0:
        return allBeats, downbeats
    prevDb = dbIdx - tsNum
    oldBarDur, newBarDur = allBeats[dbIdx] - allBeats[prevDb], tAnchor - allBeats[prevDb]
    if oldBarDur < 0.40 or not (0.65 <= (newBarDur / oldBarDur) <= 1.28):
        return allBeats, downbeats
    scale = newBarDur / oldBarDur
    beatsOut = list(allBeats)
    tPrevDb = allBeats[prevDb]
    for k in range(prevDb + 1, dbIdx + 1):
        beatsOut[k] = tPrevDb + (allBeats[k] - tPrevDb) * scale
    beatsOut[dbIdx] = tAnchor
    for k in range(dbIdx + 1, len(beatsOut)):
        beatsOut[k] = allBeats[k] + shift
    return beatsOut, list(downbeats)


def _alignFinalCadenceAllargando(
    allBeats: list[float],
    downbeats: list[int],
    tsNum: int,
    cleanNotes: list[NoteEvent],
) -> tuple[list[float], list[int]]:
    """WP1 Generalized Final Cadence *Allargando* Barline Alignment."""
    realNotes = [n for n in cleanNotes if not getattr(n, "isAdvisoryRedNote", False)]
    if len(allBeats) < max(8, 2 * tsNum) or len(downbeats) < 4 or len(realNotes) < 24 or tsNum < 2:
        return allBeats, downbeats
    detected = _detectClosingCadenceRun(sorted(realNotes, key=lambda n: (n.onsetSec, -n.midiPitch)))
    if detected is None:
        return allBeats, downbeats
    tCad, gapToCad = detected
    candDbs = [db for db in downbeats[-2:] if tsNum <= db < len(allBeats)]
    if not candDbs:
        return allBeats, downbeats
    dbIdx = min(candDbs, key=lambda db: abs(allBeats[db] - tCad))
    histDts = np.diff(allBeats[max(0, dbIdx - 2 * tsNum) : dbIdx + 1])
    medDt = float(np.median(histDts)) if len(histDts) else 0.50
    tAnchor = tCad - min(0.006, 0.25 * max(0.008, gapToCad))
    shift = tAnchor - allBeats[dbIdx]
    maxStretchShift = min(0.55, 1.15 * medDt)
    if abs(shift) < 0.015 or abs(shift) > min(0.85, 0.70 * tsNum * medDt) or shift > maxStretchShift:
        return allBeats, downbeats
    return _rescalePenultimateBar(allBeats, downbeats, dbIdx, tsNum, tAnchor, shift, medDt)
