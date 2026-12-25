"""Beat/barline-snapped `8va`/`8vb` octave-shift span planning and pitch-safety checks."""
from __future__ import annotations

from collections.abc import Callable

from engine.Schema import CandidateNoteGraph


def _spanHasSafeBucketPitches(
    buckets: dict | None,
    instId: str,
    sAbs: int,
    eAbs: int,
    measureDivs: int,
    is8va: bool,
    minSafeHigh: int = 67,
    maxSafeLow: int = 45,
    requireNotes: bool = True,
) -> bool:
    if buckets is None:
        return True
    sm = sAbs // measureDivs
    em = max(sm, (eAbs - 1) // measureDivs)
    noteCount = 0
    for mIdx in range(sm, em + 1):
        base = mIdx * measureDivs
        for v in (1, 2):
            for ev in buckets.get((instId, v, mIdx), ()):
                evStart = base + ev[0]
                evEnd = base + (ev[1] if ev[1] > ev[0] else (ev[0] + max(1, ev[1])))
                if evEnd > sAbs and evStart < eAbs:
                    noteCount += 1
                    if is8va and ev[2] < minSafeHigh:
                        return False
                    if (not is8va) and ev[2] > maxSafeLow:
                        return False
    return (noteCount > 0) if requireNotes else True


def _mergeSameTypeOctaveSpans(
    spans: list[tuple[int, int]],
    iid: str,
    sType: str,
    divisions: int,
    measureDivs: int,
    buckets: dict | None,
) -> list[tuple[int, int, str]]:
    merged: list[tuple[int, int]] = []
    for sAbs, eAbs in sorted(spans):
        if (
            merged
            and (sAbs - merged[-1][1]) <= divisions
            and _spanHasSafeBucketPitches(
                buckets, iid, merged[-1][1], sAbs, measureDivs, sType == "8va", requireNotes=False
            )
        ):
            merged[-1] = (merged[-1][0], max(merged[-1][1], eAbs))
        else:
            merged.append((sAbs, eAbs))
    return [(s, e, sType) for s, e in merged]


def _resolveMutuallyExclusiveOctaveSpans(
    spans: list[tuple[int, int, str]],
    minSpanDivs: int,
) -> list[tuple[int, int, str]]:
    resolved: list[tuple[int, int, str]] = []
    for sAbs, eAbs, sType in sorted(spans, key=lambda x: (x[0], -(x[1] - x[0]))):
        if resolved and sAbs < resolved[-1][1]:
            sAbs = resolved[-1][1]
        if (eAbs - sAbs) < minSpanDivs:
            continue
        resolved.append((sAbs, eAbs, sType))
    return resolved


def _collectRawOctaveSpans(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    divisions: int,
    maxTotal: int,
    minSpanDivs: int,
    buckets: dict | None,
    finiteSpanFn: Callable[[float, float, CandidateNoteGraph, int, int], tuple[int, int] | None],
    snapFn: Callable[[int, int, int, int], int],
) -> dict[tuple[str, str], list[tuple[int, int]]]:
    tol = max(1, divisions // 6)
    rawByInst: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for osh in graph.octaveShifts:
        if osh.instrumentId not in validInstIds:
            continue
        span = finiteSpanFn(osh.startSec, osh.endSec, graph, divisions, maxTotal)
        if span is None:
            continue
        sAbs = max(0, min(maxTotal, snapFn(span[0], divisions, measureDivs, tol)))
        eAbs = max(0, min(maxTotal, snapFn(span[1], divisions, measureDivs, tol)))
        if (eAbs - sAbs) < minSpanDivs:
            continue
        if not _spanHasSafeBucketPitches(buckets, osh.instrumentId, sAbs, eAbs, measureDivs, osh.shiftType == "8va"):
            continue
        rawByInst.setdefault((osh.instrumentId, osh.shiftType), []).append((sAbs, eAbs))
    return rawByInst


def planOctaveShiftMap(
    graph: CandidateNoteGraph,
    validInstIds: set[str],
    measureDivs: int,
    totalMeasures: int,
    divisions: int,
    buckets: dict | None,
    finiteSpanFn: Callable[[float, float, CandidateNoteGraph, int, int], tuple[int, int] | None],
    snapFn: Callable[[int, int, int, int], int],
) -> dict[tuple[str, int], dict[int, list[str]]]:
    """Map 8va/8vb spans cleanly to beat/barline boundaries with mutual exclusion & safe pitch floor."""
    octaveMap: dict[tuple[str, int], dict[int, list[str]]] = {}
    maxTotal = totalMeasures * measureDivs
    minSpanDivs = (2 * divisions) if totalMeasures >= 4 else divisions
    rawByInst = _collectRawOctaveSpans(
        graph, validInstIds, measureDivs, divisions, maxTotal, minSpanDivs, buckets, finiteSpanFn, snapFn
    )
    combinedByInst: dict[str, list[tuple[int, int, str]]] = {}
    for (iid, sType), spans in rawByInst.items():
        combinedByInst.setdefault(iid, []).extend(
            _mergeSameTypeOctaveSpans(spans, iid, sType, divisions, measureDivs, buckets)
        )
    for iid, allSpans in combinedByInst.items():
        for sAbs, eAbs, sType in _resolveMutuallyExclusiveOctaveSpans(allSpans, minSpanDivs):
            sm = min(totalMeasures - 1, sAbs // measureDivs)
            em = min(totalMeasures - 1, max(0, eAbs - 1) // measureDivs)
            octaveMap.setdefault((iid, sm), {}).setdefault(sAbs - sm * measureDivs, []).append(
                "down" if sType == "8va" else "up"
            )
            octaveMap.setdefault((iid, em), {}).setdefault(eAbs - em * measureDivs, []).append("stop")
    return octaveMap
