from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from engine.conductor.RoutingPolicy import (
    MUSESOUNDS_1NOTE_DBFS,
    InstrumentArchetype,
    _DYN_LEVELS,
    _MUSESOUNDS_DYN_ORDER,
)
from engine.Schema import NoteEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat


def _noteBarIndex(
    onsetSec: float,
    beatTimesSec: list[float],
    tempoBpm: float,
    beatsPerBar: int,
) -> int:
    """Return 1-based measure number for `onset_sec`."""
    if len(beatTimesSec) >= 2:
        b = mapTimeToFractionalBeat(onsetSec, beatTimesSec, tempoBpm)
    else:
        b = max(0.0, onsetSec / (60.0 / max(20.0, float(tempoBpm))))
    return max(1, int(math.floor(max(0.0, b + 0.045) / float(max(1, beatsPerBar)))) + 1)


def _addFormMarkerBreakpoints(
    formMarkers: list[Any],
    beatsPerBar: int,
    nBeats: int,
    nBars: int,
    suddenBeats: set[int],
    suddenBars: set[int],
) -> None:
    for fm in formMarkers:
        mIdx = max(0, int(fm.measureNumber) - 1)
        if fm.markerType in ("double_barline", "rehearsal", "coda", "segno"):
            if 0 < mIdx < nBars:
                suddenBars.add(mIdx)
                if 0 < mIdx * beatsPerBar < nBeats:
                    suddenBeats.add(mIdx * beatsPerBar)
        elif fm.markerType == "fermata":
            for bK in ((mIdx + 1) * beatsPerBar - 1, (mIdx + 1) * beatsPerBar):
                if 0 < bK < nBeats:
                    suddenBeats.add(bK)
            if 0 < mIdx + 1 < nBars:
                suddenBars.add(mIdx + 1)


def _addTempoCliffBreakpoints(
    beatBpms: list[float],
    beatsPerBar: int,
    nBars: int,
    suddenBeats: set[int],
    suddenBars: set[int],
) -> None:
    nBeats = len(beatBpms)
    if nBeats < 6:
        return
    bpmArr = np.asarray(beatBpms, dtype=np.float64)
    for k in range(2, nBeats - 1):
        prevMed = float(np.median(bpmArr[max(0, k - 3) : k]))
        nextMed = float(np.median(bpmArr[k : min(nBeats, k + 3)]))
        stepRatio = abs(math.log2(max(20.0, nextMed) / max(20.0, prevMed)))
        localStep = abs(math.log2(max(20.0, bpmArr[k]) / max(20.0, bpmArr[k - 1])))
        if stepRatio >= 0.36 and localStep >= 0.28:
            suddenBeats.add(k)
            mIdx = k // beatsPerBar
            if 0 < mIdx < nBars:
                suddenBars.add(mIdx)


def _addRegimeBoundaryBreakpoints(
    regimeBoundariesSec: list[float] | None,
    beatTimesSec: list[float] | None,
    tempoBpm: float,
    beatsPerBar: int,
    nBeats: int,
    nBars: int,
    suddenBeats: set[int],
    suddenBars: set[int],
) -> None:
    """R14: Honor BeatTracker macro regime boundaries so tempo smoothing never blurs rubato transitions."""
    if not regimeBoundariesSec:
        return
    bts = beatTimesSec or []
    spb = 60.0 / max(20.0, float(tempoBpm))
    for tSec in regimeBoundariesSec:
        bPos = mapTimeToFractionalBeat(float(tSec), bts, tempoBpm) if len(bts) >= 2 else float(tSec) / spb
        bIdx = int(round(bPos))
        if 0 < bIdx < nBeats:
            suddenBeats.add(bIdx)
            mIdx = bIdx // max(1, beatsPerBar)
            if 0 < mIdx < nBars:
                suddenBars.add(mIdx)


def _detectIntentionalBreakpoints(
    beatBpms: list[float],
    barRmsDb: np.ndarray,
    barPeakVel: np.ndarray,
    beatsPerBar: int,
    formMarkers: list[Any],
    regimeBoundariesSec: list[float] | None = None,
    beatTimesSec: list[float] | None = None,
    tempoBpm: float = 100.0,
) -> tuple[set[int], set[int]]:
    """Identify genuine performer-intended sudden discontinuities (never blurred by Sphere wave)."""
    nBeats, nBars = len(beatBpms), len(barRmsDb)
    suddenBeats: set[int] = set()
    suddenBars: set[int] = set()

    _addFormMarkerBreakpoints(formMarkers, beatsPerBar, nBeats, nBars, suddenBeats, suddenBars)
    _addTempoCliffBreakpoints(beatBpms, beatsPerBar, nBars, suddenBeats, suddenBars)
    _addRegimeBoundaryBreakpoints(
        regimeBoundariesSec, beatTimesSec, tempoBpm, beatsPerBar, nBeats, nBars, suddenBeats, suddenBars
    )

    # Genuine subito dynamic cliffs (>= 6.5 dB RMS jump AND >= 14 MIDI velocity jump, or >= 9.0 dB)
    for mIdx in range(1, nBars):
        dRms = abs(float(barRmsDb[mIdx] - barRmsDb[mIdx - 1]))
        dVel = abs(float(barPeakVel[mIdx] - barPeakVel[mIdx - 1]))
        if (dRms >= 6.5 and dVel >= 14.0) or dRms >= 9.0:
            suddenBars.add(mIdx)
    return suddenBeats, suddenBars


def _meanNonBreakTempoJitter(
    arr: np.ndarray,
    suddenBeats: set[int],
    fermataBeatIndices: set[int],
) -> float:
    diffs = [
        abs(float(arr[k] - arr[k - 1]))
        for k in range(1, len(arr))
        if k not in suddenBeats and k not in fermataBeatIndices and (k - 1) not in fermataBeatIndices
    ]
    return float(np.mean(diffs)) if diffs else 0.0


def _smoothConnectedTempoWave(
    rawBpms: list[float],
    suddenBeats: set[int],
    fermataBeatIndices: set[int],
    sigmaBeats: float = 1.65,
) -> tuple[list[float], float, float, float]:
    """
    Smooth per-beat tempo trajectory into a piecewise-C^1 connected wave inside every
    continuous phrase segment bounded by `sudden_beats`, while STRICTLY conserving the
    exact cumulative wall-clock duration (`sum(60 / bpm)`) of every segment!
    """
    n = len(rawBpms)
    if n < 3:
        return list(rawBpms), 0.0, 0.0, 0.0

    rawArr = np.asarray(rawBpms, dtype=np.float64)
    jitterBefore = _meanNonBreakTempoJitter(rawArr, suddenBeats, fermataBeatIndices)

    cuts = sorted(
        {0, n}
        | {b for b in (suddenBeats | fermataBeatIndices) if 0 < b < n}
        | {b + 1 for b in fermataBeatIndices if 0 < b + 1 < n}
    )
    smoothArr = rawArr.copy()
    for idxC in range(len(cuts) - 1):
        a, b = cuts[idxC], cuts[idxC + 1]
        segLen = b - a
        if segLen <= 2 or (a in fermataBeatIndices and segLen == 1):
            continue
        segRaw = rawArr[a:b]
        logSeg = np.log(np.clip(segRaw, 15.0, 240.0))
        logSm = gaussian_filter1d(logSeg, sigma=min(sigmaBeats, max(0.85, 0.35 * segLen)), mode="nearest")
        segSm = np.exp(0.82 * logSm + 0.18 * logSeg)
        tRaw = float(np.sum(60.0 / np.maximum(12.0, segRaw)))
        tSm = float(np.sum(60.0 / np.maximum(12.0, segSm)))
        if tRaw > 1e-6 and tSm > 1e-6:
            segSm = np.clip(segSm * (tSm / tRaw), 15.0, 235.0)
        smoothArr[a:b] = segSm

    jitterAfter = _meanNonBreakTempoJitter(smoothArr, suddenBeats, fermataBeatIndices)
    driftMs = abs(
        float(np.sum(60.0 / np.maximum(12.0, smoothArr))) - float(np.sum(60.0 / np.maximum(12.0, rawArr)))
    ) * 1000.0
    return [round(float(x), 2) for x in smoothArr], round(jitterBefore, 2), round(jitterAfter, 2), round(driftMs, 2)


def _smoothConnectedEnergyWave(
    beatRmsDb: np.ndarray,
    suddenBeats: set[int],
    suddenBars: set[int],
    beatsPerBar: int,
    sigmaBeats: float = 1.35,
) -> np.ndarray:
    """Piecewise-C^1 connected loudness wave across beats, preserving sharp subito contrasts."""
    n = len(beatRmsDb)
    if n < 3:
        return beatRmsDb.copy()
    breakBeats = set(suddenBeats) | {m * beatsPerBar for m in suddenBars if 0 < m * beatsPerBar < n}
    cuts = sorted({0, n} | {b for b in breakBeats if 0 < b < n})
    out = beatRmsDb.copy()
    for idxC in range(len(cuts) - 1):
        a, b = cuts[idxC], cuts[idxC + 1]
        if b - a <= 2:
            continue
        seg = beatRmsDb[a:b]
        sm = gaussian_filter1d(seg, sigma=min(sigmaBeats, max(0.75, 0.30 * (b - a))), mode="nearest")
        out[a:b] = 0.75 * sm + 0.25 * seg
    return out


def _estimateBeatEffectivePolyphony(
    notes: list[NoteEvent],
    pedals: list[Any],
    beatSpans: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    nBeats = len(beatSpans)
    nEff = np.zeros(nBeats, dtype=np.float64)
    hasNotes = np.zeros(nBeats, dtype=bool)
    for n in notes:
        onT, offT = n.onsetSec, n.offsetSec
        for k, (bt0, bt1) in enumerate(beatSpans):
            if offT <= bt0:
                break
            if onT >= bt1:
                continue
            ov = min(bt1, offT) - max(bt0, onT)
            nEff[k] += max(0.18, min(1.0, ov / max(0.05, bt1 - bt0)))
            hasNotes[k] = True
    if pedals:
        for k, (bt0, bt1) in enumerate(beatSpans):
            if hasNotes[k] and nEff[k] > 1.0 and any(
                p.ccNumber == 64 and p.startSec < bt1 and p.endSec > bt0 for p in pedals
            ):
                nEff[k] *= 1.25
    return nEff, hasNotes


def _smoothSegmentArray(arr: np.ndarray, cuts: list[int], sigma: float) -> np.ndarray:
    out = arr.copy()
    for idxC in range(len(cuts) - 1):
        a, b = cuts[idxC], cuts[idxC + 1]
        if b - a >= 3:
            out[a:b] = gaussian_filter1d(arr[a:b], sigma=sigma, mode="nearest")
    return out


def _printedRankBoundsForBeat(
    beatIdx: int,
    beatsPerBar: int,
    printedBarDyns: list[str] | None,
    levels: tuple[str, ...],
) -> tuple[int, int]:
    """FIX-05 Hard Timbral Ceiling Guard: clamp hidden rank to `[printedBarRank - 1, printedBarRank + 2]`."""
    if not printedBarDyns:
        return 0, len(levels) - 1
    mIdx = min(len(printedBarDyns) - 1, max(0, beatIdx // max(1, beatsPerBar)))
    pLv = printedBarDyns[mIdx]
    pRank = levels.index(pLv) if pLv in levels else 4
    hiCap = max(4, pRank + 2) if pRank <= 2 else pRank + 2
    return max(0, pRank - 1), min(len(levels) - 1, hiCap)


def _stepInverseBeatDynamics(
    hasNotes: np.ndarray,
    smoothBeatRmsDb: np.ndarray,
    boostDb: np.ndarray,
    breakBeats: set[int],
    levelDbs: np.ndarray,
    climaxTotalSynDb: float,
    liveP95Db: float,
    hysteresisDb: float,
    beatsPerBar: int = 4,
    printedBarDyns: list[str] | None = None,
) -> tuple[list[str], int]:
    levels = _MUSESOUNDS_DYN_ORDER
    beatDyns: list[str] = []
    curIdx, transitions, lastChgBeat = 4, 0, -99
    effHyst = max(float(hysteresisDb), 3.4)
    for k in range(len(hasNotes)):
        loB, hiB = _printedRankBoundsForBeat(k, beatsPerBar, printedBarDyns, levels)
        if not hasNotes[k]:
            curIdx = max(loB, min(hiB, curIdx))
            beatDyns.append(levels[curIdx])
            continue
        req1noteDb = (climaxTotalSynDb + float(smoothBeatRmsDb[k]) - liveP95Db) - float(boostDb[k])
        bestIdx = max(loB, min(hiB, int(np.argmin(np.abs(levelDbs - req1noteDb)))))
        isBreak = (k == 0) or (k in breakBeats)
        if isBreak:
            if k > 0 and bestIdx != curIdx:
                transitions += 1
            curIdx, lastChgBeat = bestIdx, k
        elif (k - lastChgBeat) >= 8 and abs(req1noteDb - float(levelDbs[curIdx])) >= effHyst and bestIdx != curIdx:
            curIdx = max(loB, min(hiB, curIdx + int(np.clip(bestIdx - curIdx, -2, 2))))
            transitions += 1
            lastChgBeat = k
        else:
            curIdx = max(loB, min(hiB, curIdx))
        beatDyns.append(levels[curIdx])
    return beatDyns, transitions


def solveMusesoundsInverseBeatDynamics(
    notes: list[NoteEvent],
    pedals: list[Any],
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    suddenBeats: set[int],
    suddenBars: set[int],
    beatsPerBar: int,
    primaryArchetype: InstrumentArchetype = "hammered_plucked_poly",
    hysteresisDb: float = 2.0,
    printedBarDyns: list[str] | None = None,
) -> tuple[list[str], int]:
    """Sprint 2 + FIX-05 Empirical MuseSounds Inverse Transfer Solver (`<dynamics print-object="no">`)."""
    nBeats = len(beatSpans)
    if nBeats == 0 or len(smoothBeatRmsDb) == 0:
        return [], 0

    table = MUSESOUNDS_1NOTE_DBFS.get(primaryArchetype, MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"])
    levelDbs = np.array([table[lv] for lv in _MUSESOUNDS_DYN_ORDER], dtype=np.float64)

    nEff, hasNotes = _estimateBeatEffectivePolyphony(notes, pedals, beatSpans)
    activeMask = hasNotes & (nEff > 0.05)
    if not np.any(activeMask):
        return ["mf"] * nBeats, 0

    breakBeats = set(suddenBeats) | {m * beatsPerBar for m in suddenBars if 0 < m * beatsPerBar < nBeats}
    cuts = sorted({0, nBeats} | {b for b in breakBeats if 0 < b < nBeats})
    boostDb = 10.0 * np.log10(np.maximum(1.0, _smoothSegmentArray(nEff, cuts, sigma=1.1)))
    liveP95Db = float(np.percentile(smoothBeatRmsDb[activeMask], 95))
    boostP90 = float(np.percentile(boostDb[activeMask], 90))
    maxReqOffset = float(np.percentile((smoothBeatRmsDb[activeMask] - liveP95Db) - boostDb[activeMask], 96))
    defaultClimax1note = 0.45 * table["mf"] + 0.55 * table["f"]
    climaxTotalSynDb = float(
        np.clip(table["ff"] - maxReqOffset, table["mp"] + boostP90, defaultClimax1note + boostP90)
    )
    return _stepInverseBeatDynamics(
        hasNotes, smoothBeatRmsDb, boostDb, breakBeats, levelDbs, climaxTotalSynDb, liveP95Db,
        hysteresisDb, beatsPerBar=beatsPerBar, printedBarDyns=printedBarDyns,
    )


def _computeRawPrintedRanks(
    nBars: int,
    barRmsDb: np.ndarray,
    barPeakVel: np.ndarray,
    barNoteCounts: list[int],
    suddenBars: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    rmsP10, rmsP95 = float(np.percentile(barRmsDb, 10)), float(np.percentile(barRmsDb, 95))
    rmsSpan = max(3.0, rmsP95 - rmsP10)
    activeVels = barPeakVel[np.asarray(barNoteCounts) > 0]
    velP03, velP95 = (
        (float(np.percentile(activeVels, 3)), float(np.percentile(activeVels, 95)))
        if len(activeVels) >= 4
        else (42.0, 112.0)
    )
    velSpan = max(12.0, velP95 - velP03)

    rawRanks = np.zeros(nBars, dtype=np.float64)
    for mI in range(nBars):
        rmsN = float(np.clip((barRmsDb[mI] - rmsP10) / rmsSpan, 0.0, 1.0))
        velN = float(np.clip((barPeakVel[mI] - velP03) / velSpan, 0.0, 1.0))
        if barNoteCounts[mI] > 0 and (mI == nBars - 1 or (mI >= 1 and rmsN < velN - 0.25)):
            comb = 0.35 * rmsN + 0.65 * velN
        else:
            comb = 0.58 * rmsN + 0.42 * velN
        rawRanks[mI] = float(np.clip(comb * 5.5, 0.0, 5.0))

    cuts = sorted({0, nBars} | {b for b in suddenBars if 0 < b < nBars})
    smoothRanks = _smoothSegmentArray(rawRanks, cuts, sigma=1.1)
    if nBars >= 2 and 1 not in suddenBars and abs(smoothRanks[0] - smoothRanks[1]) <= 1.2:
        smoothRanks[0] = smoothRanks[1] = 0.5 * (smoothRanks[0] + smoothRanks[1])
    return rawRanks, smoothRanks


def _shouldStepPrintedDynamic(
    mI: int,
    curRank: int,
    tgt: int,
    barsSince: int,
    isSudden: bool,
    nxtConfirms: bool,
    minHoldBars: int,
) -> bool:
    delta = abs(tgt - curRank)
    if isSudden and delta >= 1:
        return True
    if delta >= 2 and (barsSince >= 2 or mI <= 6) and (nxtConfirms or delta >= 3):
        return True
    return delta == 1 and barsSince >= minHoldBars and nxtConfirms


def _solveGlobalPrintedDynamics(
    nBars: int,
    barRmsDb: np.ndarray,
    barPeakVel: np.ndarray,
    barNoteCounts: list[int],
    suddenBars: set[int],
    minHoldBars: int = 4,
) -> tuple[list[str], int]:
    """Generalized Urtext Global Printed Dynamics Solver (4-bar hysteresis + subito + sparse-climax protection)."""
    if nBars <= 0:
        return [], 0
    rawRanks, smoothRanks = _computeRawPrintedRanks(nBars, barRmsDb, barPeakVel, barNoteCounts, suddenBars)

    curRank = int(np.clip(round(float(smoothRanks[0])), 0, 5))
    labels: list[str] = [_DYN_LEVELS[curRank]]
    lastChange, changes = 0, 1

    for mI in range(1, nBars):
        if mI == nBars - 1 and rawRanks[mI] < curRank - 0.5 and barPeakVel[mI] >= 0.80 * barPeakVel[mI - 1]:
            labels.append(_DYN_LEVELS[curRank])
            continue
        tgt = int(np.clip(round(float(smoothRanks[mI])), 0, 5))
        nxtConfirms = (
            (int(np.clip(round(float(smoothRanks[mI + 1])), 0, 5)) - curRank) * (tgt - curRank) > 0
            if mI + 1 < nBars
            else False
        )
        if _shouldStepPrintedDynamic(mI, curRank, tgt, mI - lastChange, mI in suddenBars, nxtConfirms, minHoldBars):
            curRank, lastChange = tgt, mI
            changes += 1
        labels.append(_DYN_LEVELS[curRank])
    return labels, changes
