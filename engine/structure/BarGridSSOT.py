from __future__ import annotations

from bisect import bisect_left, bisect_right
import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np


class CanonicalBarWindow(NamedTuple):
    """Canonical single-source-of-truth measure window (`mNum`, `[t0, t1]`, local `secPerBeat`, `actualBeatsInBar`)."""

    measureNumber: int
    startSec: float
    endSec: float
    secPerBeat: float
    actualBeatsInBar: float


class MeasureDivGrid(NamedTuple):
    """Cumulative per-measure division SSOT supporting dynamic mid-piece meter changes."""

    measureStartDivs: tuple[int, ...]
    measureDivsList: tuple[int, ...]
    measureTimeSigs: tuple[tuple[int, int], ...]
    totalDivs: int


def _validatePositiveIntGridArg(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) <= 0:
        raise ValueError(f"{name} must be a positive int (not bool), got {val!r}")
    return int(val)


def buildMeasureDivGrid(
    totalMeasures: int,
    divisions: int,
    baseTimeSigNum: int,
    baseTimeSigDen: int,
    timeSigChanges: Sequence[Any] | None = None,
) -> MeasureDivGrid:
    """Build exact cumulative measure start/length division arrays across optional mid-piece meter changes."""
    nM = _validatePositiveIntGridArg(totalMeasures, "totalMeasures")
    divs = _validatePositiveIntGridArg(divisions, "divisions")
    curNum = _validatePositiveIntGridArg(baseTimeSigNum, "baseTimeSigNum")
    curDen = _validatePositiveIntGridArg(baseTimeSigDen, "baseTimeSigDen")
    _ = beatsPerBarForMeter(curNum, curDen)

    changesByIdx: dict[int, tuple[int, int]] = {}
    for ev in sorted(timeSigChanges or (), key=lambda item: int(item.measureNumber)):
        mIdx = int(ev.measureNumber) - 1
        evNum = _validatePositiveIntGridArg(int(ev.timeSigNum), "timeSigNum")
        evDen = _validatePositiveIntGridArg(int(ev.timeSigDen), "timeSigDen")
        _ = beatsPerBarForMeter(evNum, evDen)
        if 0 <= mIdx < nM:
            changesByIdx[mIdx] = (evNum, evDen)

    starts: list[int] = []
    lengths: list[int] = []
    meters: list[tuple[int, int]] = []
    curStart = 0
    for mIdx in range(nM):
        if mIdx in changesByIdx:
            curNum, curDen = changesByIdx[mIdx]
        mDivs = max(1, int(round(beatsPerBarForMeter(curNum, curDen) * float(divs))))
        starts.append(curStart)
        lengths.append(mDivs)
        meters.append((curNum, curDen))
        curStart += mDivs
    return MeasureDivGrid(tuple(starts), tuple(lengths), tuple(meters), curStart)


def divToMeasureAndRel(absDiv: int, grid: MeasureDivGrid) -> tuple[int, int]:
    """Map an absolute division offset to `(measureIndex [0-based], relDivInMeasure)` in O(log M)."""
    if not grid.measureStartDivs:
        raise ValueError("MeasureDivGrid must contain at least one measure")
    d = int(absDiv)
    if d <= 0:
        return 0, 0
    pos = bisect_right(grid.measureStartDivs, d) - 1
    pos = max(0, min(len(grid.measureStartDivs) - 1, pos))
    return pos, d - grid.measureStartDivs[pos]


def buildQuarterBeatTimes(
    bts: Sequence[float],
    timeSigNum: int,
    timeSigDen: int,
    secPerBeat: float,
    downbeatBeatIndices: Sequence[int] | None = None,
    timeSigChanges: Sequence[Any] | None = None,
) -> tuple[list[float], float]:
    """Return quarter-note beat timestamps aligned 1:1 with `MeasureDivGrid` across single or mixed meters."""
    quarterBpb = beatsPerBarForMeter(timeSigNum, timeSigDen)
    raw = [float(t) for t in bts]
    if len(raw) < 2:
        return raw, quarterBpb
    if not timeSigChanges:
        stepBeats = resolveBeatStepForMeter(
            timeSigNum, timeSigDen, raw, secPerBeat, None, downbeatBeatIndices=downbeatBeatIndices
        )
        scaleToQuarter = quarterBpb / max(0.25, stepBeats)
        if abs(scaleToQuarter - 1.0) <= 1e-4:
            return raw, quarterBpb
        nQuarterSteps = max(2, int(math.floor((len(raw) - 1) * scaleToQuarter)) + 1)
        return [interpBeatTime(raw, k / scaleToQuarter, secPerBeat) for k in range(nQuarterSteps)], quarterBpb

    if not downbeatBeatIndices:
        allQuarterNative = int(timeSigDen) in (1, 2, 4) and all(int(c.timeSigDen) in (1, 2, 4) for c in timeSigChanges)
        if allQuarterNative:
            return raw, quarterBpb
        return buildQuarterBeatTimes(raw, timeSigNum, timeSigDen, secPerBeat, None, None)

    starts = canonicalMeasureStartBeats(len(raw), downbeatBeatIndices, max(1, int(round(quarterBpb))))
    grid = buildMeasureDivGrid(len(starts), 24, timeSigNum, timeSigDen, timeSigChanges)
    medDt = _medianPositiveDiff(raw, secPerBeat)
    qBts: list[float] = []
    for mIdx, b0 in enumerate(starts):
        qCount = max(1, int(round(grid.measureDivsList[mIdx] / 24.0)))
        if mIdx + 1 < len(starts):
            b1 = starts[mIdx + 1]
            span = b1 - b0
            if span == qCount and b1 <= len(raw):
                qBts.extend(raw[b0:b1])
            elif span > 0:
                qBts.extend(interpBeatTime(raw, b0 + k * (span / float(qCount)), medDt) for k in range(qCount))
        else:
            rem = len(raw) - b0
            tailStep = (b0 - starts[mIdx - 1]) if mIdx > 0 else qCount
            if rem > 0 and tailStep == qCount:
                qBts.extend(raw[b0:])
            else:
                spanF = float(max(1, rem))
                qOut = max(1, int(round(spanF * (float(qCount) / float(max(1, tailStep))))))
                qBts.extend(interpBeatTime(raw, b0 + k * (spanF / float(qOut)), medDt) for k in range(qOut))
    if qBts and raw[-1] > qBts[-1] + 1e-6:
        qBts.append(raw[-1])
    return (qBts if len(qBts) >= 2 else raw), quarterBpb


def beatsPerBarForMeter(timeSigNum: int, timeSigDen: int) -> float:
    """Return quarter-note beats per measure with fail-loud validation on invalid meter components."""
    if isinstance(timeSigNum, bool) or isinstance(timeSigDen, bool):
        raise ValueError(f"timeSigNum/timeSigDen must be int (not bool), got {timeSigNum!r}/{timeSigDen!r}")
    num = int(timeSigNum)
    den = int(timeSigDen)
    if num <= 0:
        raise ValueError(f"timeSigNum must be > 0, got {timeSigNum}")
    if den <= 0:
        raise ValueError(f"timeSigDen must be > 0, got {timeSigDen}")
    return float(num) * (4.0 / float(den))


def _resolveDownbeatStep8(num: int, downbeatBeatIndices: Sequence[int] | None) -> float | None:
    if not downbeatBeatIndices or len(downbeatBeatIndices) < 2:
        return None
    dbDiffs = [int(b) - int(a) for a, b in zip(downbeatBeatIndices, downbeatBeatIndices[1:]) if int(b) > int(a)]
    if not dbDiffs:
        return None
    medStep = int(round(float(np.median(dbDiffs))))
    allowed = (num, num // 3) if (num >= 6 and num % 3 == 0) else (num,)
    return float(medStep) if medStep in allowed else None


def resolveBeatStepForMeter(
    timeSigNum: int,
    timeSigDen: int,
    beats: Sequence[float],
    secPerBeat: float,
    beatsPerBarOverride: float | None = None,
    *,
    downbeatBeatIndices: Sequence[int] | None = None,
) -> float:
    bpb = float(beatsPerBarOverride) if beatsPerBarOverride is not None else beatsPerBarForMeter(timeSigNum, timeSigDen)
    num = int(timeSigNum)
    if beatsPerBarOverride is None and int(timeSigDen) == 8 and num >= 2:
        dbStep = _resolveDownbeatStep8(num, downbeatBeatIndices)
        if dbStep is not None:
            return dbStep
        if len(beats) >= 2:
            diffs = np.diff(np.asarray(beats, dtype=np.float64))
            posDiffs = diffs[diffs > 1e-4]
            if len(posDiffs) > 0:
                medDt = float(np.median(posDiffs))
                quarterErr = abs(medDt - secPerBeat) * 0.7
                if num >= 6 and num % 3 == 0 and abs(medDt - 1.5 * secPerBeat) < quarterErr:
                    return float(num // 3)
                if abs(medDt - 0.5 * secPerBeat) < quarterErr:
                    return float(num)
    return max(0.25, bpb)


def interpBeatTime(bts: Sequence[float], beatPos: float, fallbackSpb: float) -> float:
    """Linearly interpolate wall-clock seconds at a fractional beat position (preserves 7/8 & 13/16 precision)."""
    if not bts:
        return max(0.0, beatPos * fallbackSpb)
    if beatPos <= 0.0:
        return float(bts[0])
    lastIdx = len(bts) - 1
    if beatPos >= float(lastIdx):
        if lastIdx > 0:
            tailSpan = min(4, lastIdx)
            tailDiffs = [float(bts[i + 1]) - float(bts[i]) for i in range(lastIdx - tailSpan, lastIdx)]
            posTail = [d for d in tailDiffs if d > 1e-4]
            tailSpb = float(np.median(posTail)) if posTail else fallbackSpb
        else:
            tailSpb = fallbackSpb
        return float(bts[lastIdx]) + (beatPos - float(lastIdx)) * float(np.clip(tailSpb, 0.15, 2.5))
    lo = int(math.floor(beatPos))
    frac = beatPos - float(lo)
    return float(bts[lo]) + frac * (float(bts[lo + 1]) - float(bts[lo]))


def resolveCanonicalDownbeats(
    downbeatBeatIndices: Sequence[int] | None,
    nBeats: int,
    stepBeats: float,
) -> list[float]:
    """Sanitize (filter OOB/negative, dedup, sort) downbeat indices; fall back to fractional stepping if none valid."""
    step = max(0.25, float(stepBeats))
    valid = sorted({int(i) for i in (downbeatBeatIndices or ()) if 0 <= int(i) < nBeats})
    if valid:
        dbPos = [float(i) for i in valid]
        if dbPos[0] > 1e-6:
            dbPos = [0.0] + dbPos
        return dbPos
    dbPos = []
    pos = 0.0
    while pos < float(nBeats) - 1e-6:
        dbPos.append(pos)
        pos += step
    return dbPos


def _regularGridFallback(
    originSec: float,
    totalSec: float,
    nominalBarSec: float,
    step: float,
) -> list[CanonicalBarWindow]:
    usableSec = max(nominalBarSec, totalSec - originSec)
    nBars = max(1, int(math.ceil(usableSec / max(1e-4, nominalBarSec))))
    windows: list[CanonicalBarWindow] = []
    for idx in range(nBars):
        t0 = originSec + idx * nominalBarSec
        t1Raw = originSec + (idx + 1) * nominalBarSec
        t1 = min(totalSec, t1Raw) if totalSec > originSec + 0.05 else t1Raw
        if t1 <= t0 + 0.05:
            continue
        frac = min(1.0, (t1 - t0) / max(1e-4, nominalBarSec))
        nB = max(0.25, step * frac)
        spbW = max(0.15, (t1 - t0) / nB)
        windows.append(CanonicalBarWindow(len(windows) + 1, t0, t1, spbW, nB))
    return windows


def _validateFiniteScalar(name: str, val: float, strictPositive: bool) -> None:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number (not bool), got {val!r}")
    fVal = float(val)
    if not math.isfinite(fVal) or (fVal <= 0.0 if strictPositive else fVal < 0.0):
        op = "> 0" if strictPositive else ">= 0"
        raise ValueError(f"{name} must be finite and {op}, got {val!r}")


def _validateGridScalars(
    tempoBpm: float,
    durationSec: float,
    leadInSec: float,
    beatsPerBarOverride: float | None,
    secPerBeatOverride: float | None,
) -> None:
    _validateFiniteScalar("tempoBpm", tempoBpm, strictPositive=True)
    _validateFiniteScalar("durationSec", durationSec, strictPositive=False)
    _validateFiniteScalar("leadInSec", leadInSec, strictPositive=False)
    if secPerBeatOverride is not None:
        _validateFiniteScalar("secPerBeatOverride", secPerBeatOverride, strictPositive=True)
    if beatsPerBarOverride is not None:
        _validateFiniteScalar("beatsPerBarOverride", beatsPerBarOverride, strictPositive=True)


def _sanitizeBeatsAndDownbeats(
    beatTimesSec: Sequence[float] | None,
    downbeatBeatIndices: Sequence[int] | None,
) -> tuple[list[float], list[int] | None]:
    """Fail-loud on bool/non-finite beats; filter negative pre-roll, sort ascending, and remap downbeatBeatIndices."""
    rawBeats = list(beatTimesSec or ())
    validPairs: list[tuple[int, float]] = []
    for origIdx, b in enumerate(rawBeats):
        if isinstance(b, bool) or not math.isfinite(float(b)):
            raise ValueError(f"beatTimesSec[{origIdx}] must be a finite non-bool float, got {b!r}")
        fb = float(b)
        if fb >= 0.0:
            validPairs.append((origIdx, fb))
    validPairs.sort(key=lambda item: (item[1], item[0]))
    beats = [b for _, b in validPairs]
    if downbeatBeatIndices is None:
        return beats, None
    origToNew = {origIdx: newIdx for newIdx, (origIdx, _) in enumerate(validPairs)}
    remapped = [origToNew[int(i)] for i in downbeatBeatIndices if int(i) in origToNew]
    return beats, remapped


def _resolveWindowEndAndBeats(
    idxI: int,
    bStartPos: float,
    t0W: float,
    t0Raw: float,
    dbPos: list[float],
    beats: list[float],
    medBeatDt: float,
    step: float,
    totalSec: float,
    fullBarDurs: list[float],
    allowFullBarDur: bool = True,
) -> tuple[float, float]:
    if idxI + 1 < len(dbPos):
        bEndPos = dbPos[idxI + 1]
        t1W = interpBeatTime(beats, bEndPos, medBeatDt)
        if totalSec > 0.0:
            t1W = min(totalSec, t1W)
        nB = max(0.25, bEndPos - bStartPos)
        minFullBeats = (0.75 * step) if idxI == 0 else min(1.5, 0.75 * step)
        if allowFullBarDur and nB >= minFullBeats and t1W > t0W + 0.05:
            fullBarDurs.append(t1W - t0W)
        return t1W, nB
    tailStep = (dbPos[idxI] - dbPos[idxI - 1]) if idxI > 0 else step
    tailDurs = fullBarDurs[-min(4, len(fullBarDurs)) :] if fullBarDurs else []
    medianBarDur = float(np.median(tailDurs)) if tailDurs else (tailStep * medBeatDt)
    expectedEnd = t0Raw + medianBarDur
    t1W = min(totalSec, expectedEnd) if totalSec > t0W + 0.05 else expectedEnd
    frac = min(1.0, max(0.0, t1W - t0Raw) / max(1e-4, medianBarDur))
    return t1W, max(0.25, tailStep * frac)


def _medianPositiveDiff(beats: list[float], fallback: float) -> float:
    diffs = np.diff(np.asarray(beats, dtype=np.float64))
    posDiffs = diffs[diffs > 1e-4]
    return float(np.median(posDiffs)) if len(posDiffs) > 0 else fallback


def buildCanonicalBarWindows(
    beatTimesSec: Sequence[float] | None,
    downbeatBeatIndices: Sequence[int] | None,
    timeSigNum: int,
    timeSigDen: int,
    tempoBpm: float,
    durationSec: float,
    leadInSec: float = 0.0,
    beatsPerBarOverride: float | None = None,
    secPerBeatOverride: float | None = None,
) -> list[CanonicalBarWindow]:
    """
    Single Source of Truth for measure windows shared by `BarPacker` and `CoupledGraphRunner`.

    Guarantees:
    - Guards `timeSigNum > 0` and `timeSigDen > 0` (no `ZeroDivisionError` or 40k empty bars).
    - Respects `leadInSec` (Bar 1 never pulled back to `0.0` over concert lead-in silence).
    - Sanitizes `downbeatBeatIndices` (filters OOB/negative, deduplicates, sorts; falls back cleanly).
    - Preserves pickup/anacrusis bar `actualBeatsInBar` (prevents 4x density underestimate).
    - Bounds the final bar with median bar duration (eliminates both 22s mega-bars and +2.0s Lento truncation).
    """
    _ = beatsPerBarForMeter(timeSigNum, timeSigDen)
    _validateGridScalars(tempoBpm, durationSec, leadInSec, beatsPerBarOverride, secPerBeatOverride)
    secPerBeat = float(secPerBeatOverride) if secPerBeatOverride is not None else (60.0 / max(20.0, float(tempoBpm)))
    beats, remappedDownbeats = _sanitizeBeatsAndDownbeats(beatTimesSec, downbeatBeatIndices)
    step = resolveBeatStepForMeter(timeSigNum, timeSigDen, beats, secPerBeat, beatsPerBarOverride)
    nominalBarSec = max(0.25, step * secPerBeat)
    originSec = max(0.0, float(leadInSec))
    totalSec = max(float(durationSec), originSec)

    if len(beats) < max(2, int(math.ceil(step))) or beats[-1] <= originSec + 0.05:
        return _regularGridFallback(originSec, totalSec, nominalBarSec, step)

    medBeatDt = _medianPositiveDiff(beats, secPerBeat)
    dbPos = resolveCanonicalDownbeats(remappedDownbeats, len(beats), step)
    windows: list[CanonicalBarWindow] = []
    fullBarDurs: list[float] = []
    for idxI, bStartPos in enumerate(dbPos):
        t0Raw = interpBeatTime(beats, bStartPos, medBeatDt)
        clippedLead = originSec > t0Raw
        t0W = originSec if clippedLead else t0Raw
        if totalSec > 0.0 and t0W >= totalSec - 0.05:
            break
        t1W, nB = _resolveWindowEndAndBeats(
            idxI, bStartPos, t0W, t0Raw, dbPos, beats, medBeatDt, step, totalSec, fullBarDurs,
            allowFullBarDur=not clippedLead,
        )
        if t1W <= t0W + 0.05:
            continue
        if clippedLead:
            nB = max(0.25, nB * (t1W - t0W) / max(1e-4, t1W - t0Raw))
        spbW = max(0.15, (t1W - t0W) / float(nB))
        windows.append(CanonicalBarWindow(len(windows) + 1, t0W, t1W, spbW, float(nB)))
    if not windows:
        return _regularGridFallback(originSec, totalSec, nominalBarSec, step)
    return windows


def canonicalBarBoundsFromGraph(
    graph: Any,
    *,
    minDurationSec: float | None = None,
) -> list[tuple[int, float, float]]:
    """Derive 1-based `(measureNumber, startSec, endSec)` spans for a graph via `buildCanonicalBarWindows`."""
    dur = float(graph.durationSec)
    if minDurationSec is not None:
        dur = max(dur, float(minDurationSec))
    windows = buildCanonicalBarWindows(
        beatTimesSec=getattr(graph, "beatTimesSec", None),
        downbeatBeatIndices=getattr(graph, "downbeatBeatIndices", None),
        timeSigNum=int(graph.timeSigNum),
        timeSigDen=int(graph.timeSigDen),
        tempoBpm=float(graph.tempoBpm),
        durationSec=dur,
        leadInSec=float(getattr(graph, "leadInSec", 0.0)),
    )
    return [(w.measureNumber, round(w.startSec, 4), round(w.endSec, 4)) for w in windows]


def canonicalBarBeatRanges(
    barBounds: Sequence[tuple[int, float, float]],
    beatTimesSec: Sequence[float] | None,
    nBeats: int,
) -> list[tuple[int, int]]:
    """Map canonical bar time bounds to half-open `[b0, b1)` beat index slices without meter-rounding drift."""
    nBars = len(barBounds)
    if nBars == 0:
        return []
    nB = max(0, int(nBeats))
    bts = [float(b) for b in (beatTimesSec or ())[:nB]]
    if not bts:
        return [(0, 0) for _ in range(nBars)]
    ranges: list[tuple[int, int]] = []
    for idx, (_, sT, eT) in enumerate(barBounds):
        b0 = bisect_left(bts, float(sT) - 0.025)
        b1 = nB if (idx == nBars - 1) else bisect_left(bts, float(eT) - 0.025)
        b0 = max(0, min(nB, b0))
        b1 = max(b0, min(nB, b1))
        ranges.append((b0, b1))
    return ranges


def canonicalMedianBeatsPerBar(
    barBeatRanges: Sequence[tuple[int, int]],
    timeSigNum: int,
    timeSigDen: int,
) -> int:
    """Return canonical integer beats-per-bar from actual SSOT bar beat spans with meter fallback."""
    spanLens = [b1 - b0 for b0, b1 in barBeatRanges if b1 > b0]
    if spanLens:
        return max(1, int(round(float(np.median(spanLens)))))
    return max(1, int(round(beatsPerBarForMeter(timeSigNum, timeSigDen))))


def canonicalMeasureStartBeats(
    nBeats: int,
    downbeatBeatIndices: Sequence[int] | None,
    beatsPerBar: int,
) -> list[int]:
    """Return 0-based beat index where each 1-based measure starts (prepends 0 when pickup downbeats[0] > 0)."""
    bpb = max(1, int(beatsPerBar))
    nB = max(1, int(nBeats))
    valid = sorted({int(d) for d in (downbeatBeatIndices or ()) if 0 <= int(d) < nB})
    if valid:
        return ([0] + valid) if valid[0] > 0 else valid
    return list(range(0, nB, bpb))


def beatIndexToMeasureBeat(
    beatIdx: int,
    downbeatBeatIndices: Sequence[int] | None,
    beatsPerBar: int,
    nBeats: int | None = None,
) -> tuple[int, int]:
    """Map 0-based `beatIdx` to `(measureNumber [1-based], beatInBar [0-based])` safely across pickups."""
    bpb = max(1, int(beatsPerBar))
    bi = max(0, int(beatIdx))
    if not downbeatBeatIndices:
        return (bi // bpb) + 1, bi % bpb
    lim = max(bi + 1, int(nBeats)) if nBeats is not None else max(bi + 1, max(int(d) for d in downbeatBeatIndices) + bpb)
    starts = canonicalMeasureStartBeats(lim, downbeatBeatIndices, bpb)
    pos = bisect_right(starts, bi) - 1
    if pos < 0:
        return 1, bi
    if pos == len(starts) - 1 and (bi - starts[pos]) >= bpb:
        extra = bi - starts[pos]
        return len(starts) + (extra // bpb), extra % bpb
    return pos + 1, bi - starts[pos]
