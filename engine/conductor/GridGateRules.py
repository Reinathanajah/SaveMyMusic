"""Beat-attack clustering, 32nd/triplet gating, and duration helpers for `GridViterbiDP`."""
from __future__ import annotations

import math
from typing import Literal

from engine.conductor.ChordClusterSSOT import resolveCanonicalChordClusters
from engine.Schema import NoteEvent
from engine.structure.BarGridSSOT import beatIndexToMeasureBeat
from engine.structure.BeatTracker import mapTimeToFractionalBeat

DIVISIONS_PER_QUARTER = 24

GridName = Literal["1/16", "1/12", "1/24", "1/32"]
_GRID_STEPS: dict[GridName, int] = {"1/16": 6, "1/12": 8, "1/24": 4, "1/32": 3}
_GRID_SUBDIVS: dict[GridName, int] = {"1/16": 4, "1/12": 3, "1/24": 6, "1/32": 8}
_GRID_BASE_PENALTY: dict[GridName, float] = {"1/16": 0.000, "1/12": 0.022, "1/24": 0.055, "1/32": 0.140}
_GRIDS: tuple[GridName, ...] = ("1/16", "1/12", "1/24", "1/32")
_BINARY_3SUBSETS: tuple[tuple[float, float], ...] = ((0.25, 0.50), (0.25, 0.75), (0.50, 0.75))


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


def alignNoteOnsetsWithCardPriors(
    normalNotes: list[NoteEvent], cardPriors: dict[int, float], quarterBts: list[float],
    tempoBpm: float, secPerBeat: float, useDynamic: bool, beatsPerMeasure: float, scaledDownbeats: list[int] | None,
    bh1PairProbs: dict[tuple[int, int], float] | None = None,
) -> dict[int, float]:
    byVoice: dict[int, list[tuple[int, NoteEvent]]] = {}
    for idx, n in enumerate(normalNotes):
        byVoice.setdefault(int(n.voice), []).append((idx, n))
    aligned: dict[int, float] = {}
    nBts = len(quarterBts)
    for items in byVoice.values():
        items.sort(key=lambda pair: (pair[1].onsetSec, -pair[1].midiPitch))
        vNotes = [n for _, n in items]
        vSpbs, vPriors = [], []
        for n in vNotes:
            bp = mapTimeToFractionalBeat(n.onsetSec, quarterBts, tempoBpm) if useDynamic else (n.onsetSec / secPerBeat)
            bIdx = max(0, int(math.floor(bp + 0.045)))
            spbLoc = (float(quarterBts[bIdx + 1]) - float(quarterBts[bIdx])) if (useDynamic and 0 <= bIdx < nBts - 1) else secPerBeat
            vSpbs.append(spbLoc if 0.12 <= spbLoc <= 3.0 else secPerBeat)
            vPriors.append(cardPriors.get(_barNumberForBeatIndex(bIdx, beatsPerMeasure, scaledDownbeats)))
        idxByObj = {id(n): origIdx for origIdx, n in items}
        for cl in resolveCanonicalChordClusters(
            vNotes, localSpb=secPerBeat, bh1PairProbs=bh1PairProbs, localSpbs=vSpbs, barNodeChordCardPriors=vPriors,
        ):
            tAnc = float(cl[0].onsetSec)
            for n in cl:
                aligned[idxByObj[id(n)]] = tAnc
    return aligned


def _barNumberForBeatIndex(
    bIdx: int, beatsPerMeasure: float, downbeatBeatIndices: list[int] | None,
) -> int:
    bpb = max(1, int(round(max(0.5, float(beatsPerMeasure)))))
    return beatIndexToMeasureBeat(bIdx, downbeatBeatIndices, bpb)[0]


def _extractChordAtomicBeatAttacks(
    notes: list[NoteEvent],
    tempoBpm: float,
    nBeats: int,
    bts: list[float],
    barNodeChordCardPriors: dict[int, float] | None = None,
    beatsPerMeasure: float = 4.0,
    downbeatBeatIndices: list[int] | None = None,
    bh1PairProbs: dict[tuple[int, int], float] | None = None,
) -> list[list[float]]:
    """Extract per-beat dominant-voice attack positions on canonical chord-atomic clusters."""
    useDynamic = len(bts) >= 2
    secPerBeat = 60.0 / max(20.0, float(tempoBpm))
    beatDurs, medianSpb = _computeBeatDurationsAndMedian(nBeats, tempoBpm, bts if useDynamic else None)
    byVoice: dict[int, list[NoteEvent]] = {}
    for n in notes:
        byVoice.setdefault(int(n.voice), []).append(n)
    perBeatVoices: list[dict[int, list[float]]] = [{} for _ in range(nBeats)]
    for v, vNotes in byVoice.items():
        vNotes.sort(key=lambda n: (n.onsetSec, -n.midiPitch))
        noteSpbs: list[float] = []
        noteCardPriors: list[float | None] | None = [] if barNodeChordCardPriors else None
        for n in vNotes:
            bp = mapTimeToFractionalBeat(n.onsetSec, bts, tempoBpm) if useDynamic else (n.onsetSec / secPerBeat)
            bClamped = max(0, min(nBeats - 1, int(math.floor(bp + 0.045))))
            noteSpbs.append(beatDurs[bClamped])
            if noteCardPriors is not None and barNodeChordCardPriors is not None:
                mNum = _barNumberForBeatIndex(bClamped, beatsPerMeasure, downbeatBeatIndices)
                noteCardPriors.append(barNodeChordCardPriors.get(mNum))
        for cl in resolveCanonicalChordClusters(
            vNotes, localSpb=medianSpb, bh1PairProbs=bh1PairProbs, localSpbs=noteSpbs, barNodeChordCardPriors=noteCardPriors,
        ):
            tRep = float(cl[0].onsetSec)
            bp = mapTimeToFractionalBeat(tRep, bts, tempoBpm) if useDynamic else (tRep / secPerBeat)
            rawIdx = int(math.floor(bp + 0.045))
            if 0 <= rawIdx < nBeats:
                perBeatVoices[rawIdx].setdefault(v, []).append(max(0.0, min(0.955, bp - rawIdx)))
    return [
        max(vb.items(), key=lambda pair: (len(pair[1]), -pair[0]))[1] if vb else []
        for vb in perBeatVoices
    ]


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


def _isCleanBinary16thBeat(att: list[float]) -> bool:
    if len(att) != 4:
        return False
    e16 = sum(_snapBeatFractionError(f, 6) for f in att) / 4.0
    return e16 <= 0.045


def _hasBinaryNeighborContext(bi: int, beatAttacks: list[list[float]]) -> tuple[bool, bool]:
    n = len(beatAttacks)
    leftBin = bi > 0 and _isCleanBinary16thBeat(beatAttacks[bi - 1])
    rightBin = bi + 1 < n and _isCleanBinary16thBeat(beatAttacks[bi + 1])
    return (leftBin or rightBin), (leftBin and rightBin)


def _trimLateAnticipationForTriplet(att: list[float]) -> list[float]:
    if len(att) != 4 or att[-1] <= 0.88 or (att[-1] - att[-2]) < 0.18:
        return att
    head = att[:3]
    d1, d2 = head[1] - head[0], head[2] - head[1]
    if 0.22 <= min(d1, d2) and max(d1, d2) <= 0.44:
        return head
    return att


def _isBinaryAlignedTriple(att: list[float]) -> bool:
    e16Abs = sum(_snapBeatFractionError(f, 6) for f in att) / 3.0
    maxE16 = max(_snapBeatFractionError(f, 6) for f in att)
    return e16Abs <= 0.048 and maxE16 <= 0.065


def _isBriskIsolatedTriplet3(f0: float, loD: float, span: float, ratio: float, anyBinNbr: bool, att: list[float]) -> bool:
    if anyBinNbr or _isBinaryAlignedTriple(att):
        return False
    return f0 <= 0.18 and loD >= 0.235 and span >= 0.52 and ratio <= 1.38


def _isShiftInvariantTriplet3(att: list[float], anyBinNbr: bool) -> bool:
    f0 = att[0]
    if f0 > 0.20 or (anyBinNbr and _isBinaryAlignedTriple(att)):
        return False
    d1, d2 = att[1] - f0, att[2] - att[1]
    span = att[2] - f0
    loD, hiD = min(d1, d2), max(d1, d2)
    if not (0.50 <= span <= 0.82 and 0.22 <= loD and hiD <= 0.44):
        return False
    ratio = hiD / max(1e-4, loD)
    if ratio > 1.55:
        return False
    if _isBriskIsolatedTriplet3(f0, loD, span, ratio, anyBinNbr, att):
        return True
    relErr12 = (abs(d1 - (1.0 / 3.0)) + abs(span - (2.0 / 3.0))) / 3.0
    relErr16 = min((abs(d1 - p1) + abs(span - p2)) / 3.0 for p1, p2 in _BINARY_3SUBSETS)
    return relErr12 <= 0.048 and (relErr16 - relErr12) >= 0.014


def _isContextualTriplet2(att: list[float], bothBinNbr: bool, hasTripletNbr: bool = False) -> bool:
    e16 = sum(_snapBeatFractionError(f, 6) for f in att) / 2.0
    e12 = sum(_snapBeatFractionError(f, 8) for f in att) / 2.0
    if bothBinNbr and e16 <= 0.045:
        return False
    maxE12 = max(_snapBeatFractionError(f, 8) for f in att)
    if maxE12 > 0.035 or (att[1] - att[0]) < 0.25:
        return False
    hasInterior = any((0.30 <= f <= 0.40) or (0.60 <= f <= 0.70) for f in att)
    if not hasInterior:
        return False
    if hasTripletNbr:
        return e12 <= 0.025 and (e16 - e12) >= 0.028
    return e12 <= 0.016 and e16 >= 0.038


def _isCompactSextupletCell(att: list[float]) -> bool:
    cnt = len(att)
    if cnt != 4 or att[0] > 0.12:
        return False
    dts = sorted(att[k + 1] - att[k] for k in range(cnt - 1))
    med = float(dts[1])
    span = att[-1] - att[0]
    if not (0.115 <= med <= 0.195 and dts[-1] <= 0.220 and span <= 0.56):
        return False
    e24 = sum(_snapBeatFractionError(f, 4) for f in att) / float(cnt)
    e16 = sum(_snapBeatFractionError(f, 6) for f in att) / float(cnt)
    return e24 <= 0.025 and e24 < 0.55 * e16


def _detectClearTripletBeats(beatAttacks: list[list[float]]) -> list[bool]:
    """Shift-invariant relative-IOI triple-subdivision (`1/12`) detector with neighbor-binary guard."""
    nBeats = len(beatAttacks)
    trimmed = [_trimLateAnticipationForTriplet(beatAttacks[bi]) for bi in range(nBeats)]
    binCtx = [_hasBinaryNeighborContext(bi, beatAttacks) for bi in range(nBeats)]
    isClearTriplet: list[bool] = [
        _isShiftInvariantTriplet3(trimmed[bi], binCtx[bi][0]) if len(trimmed[bi]) == 3 else False
        for bi in range(nBeats)
    ]
    for bi in range(nBeats):
        if len(trimmed[bi]) == 2:
            hasTripNbr = (bi > 0 and isClearTriplet[bi - 1]) or (bi + 1 < nBeats and isClearTriplet[bi + 1])
            isClearTriplet[bi] = _isContextualTriplet2(trimmed[bi], binCtx[bi][1], hasTripletNbr=hasTripNbr)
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


def _isCleanAlternating32nd(cnt: int, mdt: float, attacks: list[float] | None) -> bool:
    if cnt != 8 or attacks is None or len(attacks) != 8 or mdt > 0.140:
        return False
    e32 = sum(_snapBeatFractionError(f, 3) for f in attacks) / 8.0
    e24 = sum(_snapBeatFractionError(f, 4) for f in attacks) / 8.0
    return e32 <= 0.022 and e32 < 0.55 * e24


def _isSextupletCtx32ndCandidate(
    bIdx: int, cnt: int, mdt: float, nAttacks: list[int], attacks: list[float] | None,
) -> bool:
    if _isCleanAlternating32nd(cnt, mdt, attacks):
        return True
    bothNbr7 = _hasBothDenseNeighbors(bIdx, nAttacks, 7)
    nbr7 = _hasAnyDenseNeighbor(bIdx, nAttacks, 7)
    cand = (cnt >= 8 and (mdt <= 0.1255 or (mdt <= 0.128 and nbr7))) or (cnt == 7 and mdt <= 0.115 and bothNbr7)
    return cand and _isMetronomic32ndAttacks(attacks)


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
        return _isSextupletCtx32ndCandidate(bIdx, cnt, mdt, nAttacks, attacks)
    return (cnt >= 8 and mdt <= 0.142) or (cnt >= 7 and mdt <= 0.128)


def _isBinary16thWithGrace(attacks: list[float]) -> bool:
    """Detect a crisp 4-sixteenth beat carrying 1 extra short grace/ornament attack (cnt == 5)."""
    if len(attacks) != 5:
        return False
    e16 = sum(_snapBeatFractionError(f, 6) for f in attacks) / 5.0
    e24 = sum(_snapBeatFractionError(f, 4) for f in attacks) / 5.0
    minDt = min(attacks[k + 1] - attacks[k] for k in range(4))
    on16 = sum(1 for f in attacks if _snapBeatFractionError(f, 6) <= 0.045)
    return on16 >= 4 and minDt <= 0.14 and e16 < e24
