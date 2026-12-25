"""Beat-attack clustering, 32nd/triplet gating, and duration helpers for `GridViterbiDP`."""
from __future__ import annotations

import math
from typing import Literal

from engine.Schema import NoteEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat

DIVISIONS_PER_QUARTER = 24  # Exact LCM(4, 3, 6, 8) -> 1/16 (6), 1/12 (8), 1/24 sextuplet (4), 1/32 (3)

GridName = Literal["1/16", "1/12", "1/24", "1/32"]
_GRID_STEPS: dict[GridName, int] = {"1/16": 6, "1/12": 8, "1/24": 4, "1/32": 3}
_GRID_SUBDIVS: dict[GridName, int] = {"1/16": 4, "1/12": 3, "1/24": 6, "1/32": 8}
_GRID_BASE_PENALTY: dict[GridName, float] = {"1/16": 0.000, "1/12": 0.022, "1/24": 0.055, "1/32": 0.140}
_GRIDS: tuple[GridName, ...] = ("1/16", "1/12", "1/24", "1/32")


def _gridStepForDivisions(gName: GridName, divisionsPerQuarter: int) -> float:
    if int(divisionsPerQuarter) <= 0:
        raise ValueError(f"divisionsPerQuarter must be > 0, got {divisionsPerQuarter!r}")
    return float(divisionsPerQuarter) / float(_GRID_SUBDIVS[gName])


def _snapBeatFractionError(fracBeats: float, stepDivs: int) -> float:
    """Mean quantization error (in quarter-note beat units) for a fractional beat position."""
    posDivs = fracBeats * DIVISIONS_PER_QUARTER
    snapped = round(posDivs / float(stepDivs)) * stepDivs
    return abs(posDivs - snapped) / float(DIVISIONS_PER_QUARTER)


def _shouldSplitAttackGroup(
    grp: list[tuple[float, int, float]],
    it: tuple[float, int, float],
    tolBeats: float,
    stepwiseTolBeats: float,
) -> bool:
    df = it[0] - grp[0][0]
    minDp = min(abs(it[1] - g[1]) for g in grp)
    if df <= stepwiseTolBeats:
        return False
    if minDp in (1, 2) and df > stepwiseTolBeats:
        return True
    if df <= tolBeats:
        bothShort = len(grp) == 1 and grp[0][2] < 0.23 and it[2] < 0.23
        return bool(bothShort and minDp <= 4 and df >= 0.042)
    return True


def _clusterBeatNoteAttacks(
    items: list[tuple[float, int, float]], tolBeats: float = 0.065, stepwiseTolBeats: float = 0.034
) -> list[float]:
    """Pitch-motion-aware single-voice attack clustering inside one beat (`(fracInBeat, midiPitch, durBeats)`)."""
    if not items:
        return []
    ordered = sorted(items, key=lambda x: (x[0], -x[1]))
    centers: list[float] = []
    grp: list[tuple[float, int, float]] = [ordered[0]]
    for it in ordered[1:]:
        if _shouldSplitAttackGroup(grp, it, tolBeats, stepwiseTolBeats):
            centers.append(sum(g[0] for g in grp) / float(len(grp)))
            grp = [it]
        else:
            grp.append(it)
    centers.append(sum(g[0] for g in grp) / float(len(grp)))
    return centers


def _bucketRawBeatOnsets(
    notes: list[NoteEvent], tempoBpm: float, nBeats: int, bts: list[float]
) -> list[dict[int, list[tuple[float, int, float]]]]:
    """Bucket note onsets into `[0, nBeats)` per `voice` in beat units, skipping out-of-range anacrusis/tail."""
    useDynamic = len(bts) >= 2
    secPerBeat = 60.0 / max(20.0, float(tempoBpm))
    beatDurs, _ = _computeBeatDurationsAndMedian(nBeats, tempoBpm, bts if useDynamic else None)
    rawBeatOnsets: list[dict[int, list[tuple[float, int, float]]]] = [{} for _ in range(nBeats)]
    for n in notes:
        beatPos = mapTimeToFractionalBeat(n.onsetSec, bts, tempoBpm) if useDynamic else (n.onsetSec / secPerBeat)
        rawIdx = int(math.floor(beatPos + 0.045))
        if rawIdx < 0 or rawIdx >= nBeats:
            continue
        frac = max(0.0, min(0.955, beatPos - rawIdx))
        durBeats = max(0.0, float(n.durationSec)) / max(1e-4, beatDurs[rawIdx])
        rawBeatOnsets[rawIdx].setdefault(int(n.voice), []).append((frac, n.midiPitch, durBeats))
    return rawBeatOnsets


def _selectDominantBeatAttacks(voiceBuckets: dict[int, list[tuple[float, int, float]]]) -> list[float]:
    """Cluster each voice independently and return the densest voice's attacks for this beat."""
    if not voiceBuckets:
        return []
    clustered = [(v, _clusterBeatNoteAttacks(items)) for v, items in voiceBuckets.items()]
    return max(clustered, key=lambda pair: (len(pair[1]), -pair[0]))[1]


def _computeBeatMedianDts(beatAttacks: list[list[float]]) -> list[float]:
    medDts: list[float] = []
    for a in beatAttacks:
        if len(a) >= 2:
            dts = sorted(a[k + 1] - a[k] for k in range(len(a) - 1))
            mid = len(dts) // 2
            medDts.append(float(dts[mid]) if len(dts) % 2 == 1 else 0.5 * (dts[mid - 1] + dts[mid]))
        else:
            medDts.append(1.0)
    return medDts


def _detectClearTripletBeats(beatAttacks: list[list[float]]) -> list[bool]:
    """Identify unmistakable triple-subdivision (`1/12`) beats without false-triggering swung 16ths."""
    nBeats = len(beatAttacks)
    isClearTriplet: list[bool] = [False] * nBeats
    for bi in range(nBeats):
        att = beatAttacks[bi]
        cnt = len(att)
        if 2 <= cnt <= 3:
            e16 = sum(_snapBeatFractionError(f, 6) for f in att) / float(cnt)
            e12 = sum(_snapBeatFractionError(f, 8) for f in att) / float(cnt)
            span = att[-1] - att[0]
            hasTripInterior = any((0.26 <= f <= 0.41) or (0.59 <= f <= 0.74) for f in att)
            maxE12 = 0.025 if cnt == 2 else 0.042
            minGain = 0.028 if cnt == 2 else 0.018
            if hasTripInterior and e12 <= maxE12 and (e16 - e12) >= minGain and span >= 0.25:
                isClearTriplet[bi] = True
    return isClearTriplet


def _neighborDensityFlags(bIdx: int, nAttacks: list[int]) -> tuple[bool, bool]:
    nBeats = len(nAttacks)
    nbrDense = (bIdx > 0 and nAttacks[bIdx - 1] >= 5) or (
        bIdx + 1 < nBeats and nAttacks[bIdx + 1] >= 5
    )
    bothNbrDense = (bIdx > 0 and nAttacks[bIdx - 1] >= 4) and (
        bIdx + 1 < nBeats and nAttacks[bIdx + 1] >= 4
    )
    return nbrDense, bothNbrDense


def _computeBeatDurationsAndMedian(
    nBeats: int,
    tempoBpm: float,
    beatTimesSec: list[float] | None,
) -> tuple[list[float], float]:
    if not math.isfinite(tempoBpm) or float(tempoBpm) <= 0.0:
        raise ValueError(f"tempoBpm must be finite and > 0, got {tempoBpm!r}")
    spbFallback = 60.0 / max(20.0, float(tempoBpm))
    if not beatTimesSec or len(beatTimesSec) < 2:
        return [spbFallback] * nBeats, spbFallback
    nBts = len(beatTimesSec)
    for idx, tVal in enumerate(beatTimesSec):
        if not math.isfinite(tVal):
            raise ValueError(f"Non-finite beatTimesSec[{idx}] = {tVal!r}")
        if idx > 0 and float(tVal) <= float(beatTimesSec[idx - 1]):
            raise ValueError(f"Non-monotonic beatTimesSec at idx {idx}: {tVal} <= {beatTimesSec[idx - 1]}")
    durs: list[float] = []
    for b in range(nBeats):
        if b + 1 < nBts:
            durs.append(max(0.12, float(beatTimesSec[b + 1] - beatTimesSec[b])))
        elif durs:
            durs.append(durs[-1])
        else:
            durs.append(spbFallback)
    sDurs = sorted(durs)
    mid = len(sDurs) // 2
    med = sDurs[mid] if len(sDurs) % 2 == 1 else 0.5 * (sDurs[mid - 1] + sDurs[mid])
    return durs, max(0.12, float(med))


def _localMedianBeatDur(beatDurs: list[float], bIdx: int, fallback: float) -> float:
    """Compute local 5-beat window median duration so multi-tempo Adagio sections stay tempo-relative."""
    if not beatDurs:
        return max(0.12, float(fallback))
    lo = max(0, bIdx - 2)
    hi = min(len(beatDurs), bIdx + 3)
    win = sorted(beatDurs[lo:hi])
    mid = len(win) // 2
    med = win[mid] if len(win) % 2 == 1 else 0.5 * (win[mid - 1] + win[mid])
    return max(0.12, float(med))


def _hasBothDenseNeighbors(bIdx: int, nAttacks: list[int], minCnt: int = 7) -> bool:
    return bIdx > 0 and nAttacks[bIdx - 1] >= minCnt and bIdx + 1 < len(nAttacks) and nAttacks[bIdx + 1] >= minCnt


def _hasAnyDenseNeighbor(bIdx: int, nAttacks: list[int], minCnt: int = 7) -> bool:
    return (bIdx > 0 and nAttacks[bIdx - 1] >= minCnt) or (bIdx + 1 < len(nAttacks) and nAttacks[bIdx + 1] >= minCnt)


def _isMetronomic32ndAttacks(attacks: list[float] | None) -> bool:
    if not attacks:
        return True
    e32 = sum(_snapBeatFractionError(f, 3) for f in attacks) / float(len(attacks))
    return e32 <= 0.015


def _isGenuine32ndBeat(
    bIdx: int,
    cnt: int,
    mdt: float,
    nAttacks: list[int],
    beatDurs: list[float],
    medianSpb: float,
    inSextupletCtx: bool,
    pop124: bool = False,
    attacks: list[float] | None = None,
) -> bool:
    localSpb = _localMedianBeatDur(beatDurs, bIdx, medianSpb)
    limitSpb = min(localSpb, medianSpb) if pop124 else localSpb
    if beatDurs and beatDurs[bIdx] > 1.12 * limitSpb:
        return False
    if inSextupletCtx:
        bothNbr7 = _hasBothDenseNeighbors(bIdx, nAttacks, 7)
        nbr7 = _hasAnyDenseNeighbor(bIdx, nAttacks, 7)
        cand = (cnt >= 8 and (mdt <= 0.1255 or (mdt <= 0.128 and nbr7))) or (cnt == 7 and mdt <= 0.115 and bothNbr7)
        return cand and _isMetronomic32ndAttacks(attacks)
    return (cnt >= 8 and mdt <= 0.142) or (cnt >= 7 and mdt <= 0.128)


def _isBinary16thWithGrace(attacks: list[float]) -> bool:
    """Detect a crisp 4-sixteenth beat carrying 1 extra short grace/ornament attack (cnt == 5)."""
    if len(attacks) != 5:
        return False
    e16 = sum(_snapBeatFractionError(f, 6) for f in attacks) / 5.0
    e24 = sum(_snapBeatFractionError(f, 4) for f in attacks) / 5.0
    minDt = min(attacks[k + 1] - attacks[k] for k in range(4))
    on16 = sum(1 for f in attacks if _snapBeatFractionError(f, 6) <= 0.045)
    return on16 >= 4 and minDt <= 0.11 and e16 < e24
