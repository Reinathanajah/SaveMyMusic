from __future__ import annotations

import math

from engine.conductor.ChordSlotHelpers import (  # noqa: F401
    _ChordSlot,
    _RawSlot,
    _activeSustainEndSec,
    _alignEqualCardinalityBeatClusters,
    _collapseClustersToChords,
    _groupOnsetClusters,
    _localSpb,
    _shouldMergeIntoChord,
)
from engine.conductor.GridViterbiDP import (
    DIVISIONS_PER_QUARTER,
    GridName,
    _GRID_STEPS,
    _snapDivToOwnBeatGrid,
)
from engine.conductor.VoiceSlotFillHelpers import (  # noqa: F401
    _BEAT_METRIC_FILL_DIVS,
    _HALFBEAT_METRIC_FILL_DIVS,
    _TUPLET_BEAT_METRIC_FILL_DIVS,
    _applyGouldBeatUnitStaccatoPass,
    _applyPedaledDurationCap,
    _computeRawDurationCapDivs,
    _fillPedaledMetricDuration,
    _isStaccatoFillBlocked,
    _pedCoversSlot,
    _pedaledFillAvailDivs,
    _selectMetricFillTarget,
    _shouldKeepBridgedAntiChoppy,
)
from engine.Schema import NoteEvent, QuantizedSlot
from engine.structure.BeatTracker import mapTimeToFractionalBeat

_BINARY_CLEAN_DUR_DIVS: tuple[int, ...] = (3, 6, 12, 18, 24, 36, 48, 72, 96, 120, 144)
_TUPLET_CLEAN_DUR_DIVS: tuple[int, ...] = (4, 8, 12, 16, 20, 24, 36, 48, 72, 96, 120, 144)
_CLEAN_DUR_DIVS: tuple[int, ...] = _BINARY_CLEAN_DUR_DIVS
_BAROQUE_DNA_KEYS: tuple[str, ...] = ("bach", "baroque", "handel", "scarlatti", "vivaldi")


def _baroquePedalFillSuppression(softDnaSummary: object | None) -> float:
    if softDnaSummary is None:
        return 0.0
    alphaBar = float(getattr(softDnaSummary, "alphaBar", 0.0) or 0.0)
    if alphaBar < 0.15:
        return 0.0
    aff = getattr(softDnaSummary, "styleAffinities", None) or {}
    return min(1.0, alphaBar) * min(1.0, sum(float(aff.get(k, 0.0)) for k in _BAROQUE_DNA_KEYS))


def _roundIsolatedDuration(durDivs: int, gridStep: int) -> int:
    """Round an isolated/phrase-end note duration to a clean standard value matching `gridStep`'s family."""
    if durDivs <= gridStep:
        return gridStep
    isTuplet = gridStep in (4, 8)
    if isTuplet and durDivs <= 16:
        return max(gridStep, int(round(durDivs / float(gridStep))) * gridStep)
    pool = _TUPLET_CLEAN_DUR_DIVS if isTuplet else _BINARY_CLEAN_DUR_DIVS
    compat = [d for d in pool if d >= gridStep and d % gridStep == 0]
    best = min(compat, key=lambda d: abs(d - durDivs))
    if abs(best - durDivs) <= 6:
        return best
    if isTuplet:
        step = (12 if gridStep == 4 else 24) if durDivs >= 24 else gridStep
    else:
        step = 12 if durDivs >= 24 else 6
    return max(step, int(round(durDivs / float(step))) * step)


def _computeChordRawDurDivs(
    notesU: list[NoteEvent],
    sDiv: int,
    bts: list[float],
    spbFallback: float,
) -> tuple[float, float, float]:
    if not notesU:
        raise ValueError("notesU must be non-empty")
    durs: list[float] = []
    onsets: list[float] = []
    for ne in notesU:
        dVal = float(ne.durationSec)
        oVal = float(ne.onsetSec)
        if not (math.isfinite(dVal) and math.isfinite(oVal)):
            raise ValueError(f"Non-finite note timing in chord: onset={oVal!r}, dur={dVal!r}")
        durs.append(dVal)
        onsets.append(oVal)
    durs.sort()
    p75Idx = min(len(durs) - 1, int(round(0.75 * (len(durs) - 1))))
    rDurSec = max(0.025, durs[p75Idx])
    rawDivs = (rDurSec / _localSpb(sDiv, bts, spbFallback)) * float(DIVISIONS_PER_QUARTER)
    return rDurSec, rawDivs, min(onsets)


def _isSextupletMicroBridge(
    step: int,
    gap: int,
    spanToNext: int,
    isPedaled: bool,
    rawDivs: float,
    bridgeCrossesBarline: bool,
) -> bool:
    if bridgeCrossesBarline:
        return False
    if step == 4 and gap <= 8 and spanToNext <= 12 and (isPedaled or rawDivs >= 3.5):
        return True
    return step == 8 and gap == 8 and spanToNext == 16 and (isPedaled or rawDivs >= 5.0)


def _isOffbeat16thCrossBlocked(
    sDiv: int, nxtS: int, gap: int, spanToNext: int, step: int, rawDivs: float,
    isPedaled: bool, bridgeCrossesBarline: bool,
) -> bool:
    if step != 6 or (sDiv % 12 != 6) or ((sDiv // 12) == ((nxtS - 1) // 12)):
        return False
    sameBeat = (sDiv // DIVISIONS_PER_QUARTER) == ((nxtS - 1) // DIVISIONS_PER_QUARTER)
    if sameBeat and gap <= 6 and (spanToNext <= max(step, rawDivs * 1.65) or (isPedaled and not bridgeCrossesBarline)):
        return False
    return not (gap <= 6 and spanToNext <= max(step, rawDivs * 1.35))


def _canBridgeMicroGap(
    eDiv: int,
    nxtS: int,
    gap: int,
    spanToNext: int,
    step: int,
    rawDivs: float,
    isPedaled: bool,
    bridgeCrossesBarline: bool,
    rawCrossesBarline: bool,
    sDiv: int = 0,
) -> bool:
    if eDiv >= nxtS or gap <= 4:
        return True
    if _isOffbeat16thCrossBlocked(sDiv, nxtS, gap, spanToNext, step, rawDivs, isPedaled, bridgeCrossesBarline):
        return False
    if gap <= 6 and (spanToNext <= max(step, rawDivs * 1.65) or (isPedaled and not bridgeCrossesBarline)):
        return True
    if _isSextupletMicroBridge(step, gap, spanToNext, isPedaled, rawDivs, bridgeCrossesBarline):
        return True
    return gap <= 12 and (spanToNext <= rawDivs * 1.65) and (not bridgeCrossesBarline or rawCrossesBarline)


def _canBridgeAlignedBeatGap(
    sDiv: int,
    eDiv: int,
    nxtS: int,
    gap: int,
    spanToNext: int,
    rawDivs: float,
    isPedaled: bool,
    measureDivs: int = 96,
    bridgeCrossesBarline: bool = False,
) -> bool:
    if bridgeCrossesBarline or measureDivs <= 0:
        return False
    relS = sDiv % measureDivs
    relNxt = nxtS % measureDivs
    quarterBridge = (
        gap <= 18
        and spanToNext <= DIVISIONS_PER_QUARTER
        and (relS % DIVISIONS_PER_QUARTER == 0)
        and (relNxt % DIVISIONS_PER_QUARTER == 0)
        and (rawDivs >= 10.5 or (isPedaled and rawDivs >= 5.0))
    )
    if quarterBridge:
        return True
    return (
        gap <= 20
        and spanToNext == 2 * DIVISIONS_PER_QUARTER
        and (relS % DIVISIONS_PER_QUARTER == 0)
        and (nxtS % measureDivs == 0)
        and (eDiv - sDiv) >= 28
        and rawDivs >= float(DIVISIONS_PER_QUARTER)
    )


def _snapNonBarlineEndDiv(
    eDiv: int,
    mEndStart: int,
    measureDivs: int,
    beatGrids: list[GridName],
) -> int:
    if eDiv == mEndStart or (measureDivs > 0 and eDiv % measureDivs == 0):
        return eDiv
    snappedE, _ = _snapDivToOwnBeatGrid(eDiv, beatGrids)
    return snappedE


def _bridgeDurationToNext(
    sDiv: int,
    eDiv: int,
    nxtS: int | None,
    step: int,
    rawDivs: float,
    isPedaled: bool,
    mEndStart: int,
    rawCrossesBarline: bool,
    beatGrids: list[GridName],
    measureDivs: int = 96,
) -> tuple[int, int | None]:
    if nxtS is None:
        dur = _roundIsolatedDuration(eDiv - sDiv, step)
        return _snapNonBarlineEndDiv(sDiv + dur, mEndStart, measureDivs, beatGrids), None
    if nxtS <= sDiv:
        nxtS = sDiv + step
    gap = nxtS - eDiv
    spanToNext = nxtS - sDiv
    bridgeCrossesBarline = nxtS > mEndStart
    if _canBridgeMicroGap(
        eDiv, nxtS, gap, spanToNext, step, rawDivs, isPedaled, bridgeCrossesBarline, rawCrossesBarline, sDiv=sDiv
    ) or _canBridgeAlignedBeatGap(
        sDiv, eDiv, nxtS, gap, spanToNext, rawDivs, isPedaled,
        measureDivs=measureDivs, bridgeCrossesBarline=bridgeCrossesBarline,
    ):
        return nxtS, nxtS
    dur = _roundIsolatedDuration(eDiv - sDiv, step)
    snappedE = _snapNonBarlineEndDiv(min(nxtS, sDiv + dur), mEndStart, measureDivs, beatGrids)
    if 0 < (nxtS - snappedE) <= 4 and (not bridgeCrossesBarline or rawCrossesBarline):
        snappedE = nxtS
    return snappedE, nxtS


def _mapSecToAbsDiv(tSec: float, bts: list[float], spbFallback: float) -> int:
    if not (math.isfinite(tSec) and math.isfinite(spbFallback)) or spbFallback <= 0.0:
        raise ValueError(f"Non-finite or invalid timing in _mapSecToAbsDiv: tSec={tSec!r}, spb={spbFallback!r}")
    bp = (
        mapTimeToFractionalBeat(tSec, bts, 60.0 / max(0.12, spbFallback))
        if len(bts) >= 2
        else max(0.0, tSec / max(0.12, spbFallback))
    )
    return max(0, int(round(bp * float(DIVISIONS_PER_QUARTER))))


def _normalizeMonotonicChords(chords: list[_ChordSlot]) -> list[_ChordSlot]:
    """Guarantee strictly increasing chord start divisions with deduplicated pitches per chord."""
    if len(chords) <= 1:
        return chords
    ordered = sorted(chords, key=lambda c: c[0])
    merged: list[_ChordSlot] = [ordered[0]]
    for sDiv, eDiv, gName, notesU in ordered[1:]:
        pS, pE, pG, pNotes = merged[-1]
        if sDiv <= pS:
            byPitch = {ne.midiPitch: ne for ne in pNotes}
            for ne in notesU:
                prev = byPitch.get(ne.midiPitch)
                if prev is None or ne.velocity > prev.velocity:
                    byPitch[ne.midiPitch] = ne
            merged[-1] = (pS, max(pE, eDiv), pG, list(byPitch.values()))
        else:
            merged.append((sDiv, eDiv, gName, notesU))
    return merged


def _clampSlotEndBound(
    sDiv: int, eDiv: int, step: int, origNxtS: int | None, maxTotalDivs: int
) -> int:
    upperBound = min(origNxtS, maxTotalDivs) if origNxtS is not None else maxTotalDivs
    if upperBound <= sDiv:
        upperBound = origNxtS if (origNxtS is not None and origNxtS > sDiv) else (sDiv + step)
    if eDiv <= sDiv:
        eDiv = min(upperBound, sDiv + step)
    return min(eDiv, upperBound)


def _snapBarlineEndDiv(
    sDiv: int, eDiv: int, measureDivs: int, origNxtS: int | None, maxTotalDivs: int, rawDivs: float
) -> int:
    mEnd = ((max(sDiv + 1, eDiv) - 1) // measureDivs + 1) * measureDivs
    if (
        0 < (mEnd - eDiv) <= 4
        and mEnd <= maxTotalDivs
        and (origNxtS is None or origNxtS >= mEnd)
        and (mEnd - sDiv) <= max(12.0, rawDivs * 1.85)
    ):
        return mEnd
    return eDiv


def _snapTrailingTupletEnd(
    sDiv: int, eDiv: int, origNxtS: int | None, mEndStart: int, maxTotalDivs: int,
) -> int:
    rem12 = eDiv % 12
    if rem12 == 8:
        hb = eDiv + 4
        if hb <= min(mEndStart, maxTotalDivs) and (origNxtS is None or origNxtS >= hb):
            return hb
    if rem12 == 4 and (eDiv % 24 == 4) and (eDiv - sDiv) >= 8:
        if origNxtS is None or origNxtS >= eDiv + 8:
            return eDiv - 4
    return eDiv


def _snapAndBoundEndDiv(
    sDiv: int, eDiv: int, step: int, origNxtS: int | None, mEndStart: int,
    maxTotalDivs: int, rawCrossesBarline: bool, beatGrids: list[GridName], measureDivs: int = 96,
) -> int:
    eDiv = _snapNonBarlineEndDiv(eDiv, mEndStart, measureDivs, beatGrids)
    eDiv = _snapTrailingTupletEnd(sDiv, eDiv, origNxtS, mEndStart, maxTotalDivs)
    if not rawCrossesBarline and eDiv > mEndStart:
        eDiv = mEndStart
    return _clampSlotEndBound(sDiv, eDiv, step, origNxtS, maxTotalDivs)


def _effectivePedaledRawDur(
    notesU: list[NoteEvent],
    rDurSec: float,
    rawDivs: float,
    localSpb: float,
    isPedaled: bool,
) -> tuple[float, float]:
    if not isPedaled or any(ne.articulation == "staccato" for ne in notesU):
        return rDurSec, rawDivs
    durs = sorted(
        float(ne.rawDurationSec) if (ne.rawDurationSec is not None and math.isfinite(float(ne.rawDurationSec))) else float(ne.durationSec)
        for ne in notesU
    )
    p75Idx = min(len(durs) - 1, int(round(0.75 * (len(durs) - 1))))
    effDurSec = max(rDurSec, max(0.025, durs[p75Idx]))
    effRawDivs = max(rawDivs, (effDurSec / max(0.12, localSpb)) * float(DIVISIONS_PER_QUARTER))
    return effDurSec, effRawDivs


def _applySlotFillOrCap(
    sDiv: int, eDiv: int, origNxtS: int | None, mEndStart: int, pedEndDiv: int | None,
    localSpb: float, effDurSec: float, effRawDivs: float, notesU: list[NoteEvent],
    step: int, isPedaled: bool, allowPedFill: bool, rawCrossesBarline: bool, measureDivs: int,
) -> int:
    filledEnd = (
        _fillPedaledMetricDuration(
            sDiv, origNxtS, mEndStart, pedEndDiv, localSpb, effDurSec, notesU,
            curEndDiv=eDiv, rawCrossesBarline=rawCrossesBarline, measureDivs=measureDivs, step=step,
        )
        if allowPedFill
        else None
    )
    if filledEnd is not None:
        return filledEnd
    return _applyPedaledDurationCap(
        sDiv, eDiv, step, effRawDivs, effDurSec, isPedaled, measureDivs=measureDivs,
        origNxtS=origNxtS, mEndStart=mEndStart, isStaccato=any(ne.articulation == "staccato" for ne in notesU),
    )


def _cleanSingleChordSlot(
    sDiv: int,
    eDiv: int,
    gName: GridName,
    notesU: list[NoteEvent],
    nxtS: int | None,
    measureDivs: int,
    beatGrids: list[GridName],
    bts: list[float],
    pedSpans: list[tuple[float, float]],
    spbFallback: float,
    baroqueW: float = 0.0,
) -> list[tuple[QuantizedSlot, float]]:
    if measureDivs <= 0:
        raise ValueError(f"measureDivs must be > 0, got {measureDivs!r}")
    if not notesU:
        return []
    if nxtS is not None and nxtS <= sDiv:
        raise ValueError(f"Non-increasing chord boundary: nxtS ({nxtS}) <= sDiv ({sDiv})")
    origNxtS = nxtS
    step = _GRID_STEPS[gName]
    rDurSec, rawDivs, t0Rep = _computeChordRawDurDivs(notesU, sDiv, bts, spbFallback)
    localSpb = _localSpb(sDiv, bts, spbFallback)
    pedEndSec = _activeSustainEndSec(t0Rep, pedSpans, offsetSec=max(float(ne.offsetSec) for ne in notesU))
    allowPedFill = baroqueW < 0.45
    isPedaled = (pedEndSec is not None) and allowPedFill
    pedEndDiv = _mapSecToAbsDiv(pedEndSec, bts, spbFallback) if isPedaled else None
    mEndStart = ((sDiv // measureDivs) + 1) * measureDivs
    maxTotalDivs = len(beatGrids) * DIVISIONS_PER_QUARTER if beatGrids else mEndStart
    effDurSec, effRawDivs = _effectivePedaledRawDur(notesU, rDurSec, rawDivs, localSpb, isPedaled)
    rawCrossesBarline = (sDiv + effRawDivs * 1.25) > (mEndStart + 2.0)

    eDiv, _ = _bridgeDurationToNext(
        sDiv, eDiv, origNxtS, step, effRawDivs, isPedaled, mEndStart, rawCrossesBarline, beatGrids, measureDivs=measureDivs
    )
    if eDiv > mEndStart and not rawCrossesBarline:
        eDiv = max(sDiv + step, mEndStart)
    eDiv = _snapBarlineEndDiv(sDiv, eDiv, measureDivs, origNxtS, maxTotalDivs, effRawDivs)
    eDiv = _applySlotFillOrCap(
        sDiv, eDiv, origNxtS, mEndStart, pedEndDiv, localSpb, effDurSec, effRawDivs,
        notesU, step, isPedaled, allowPedFill, rawCrossesBarline, measureDivs,
    )
    eDiv = _snapAndBoundEndDiv(
        sDiv, eDiv, step, origNxtS, mEndStart, maxTotalDivs, rawCrossesBarline, beatGrids, measureDivs=measureDivs
    )

    return [
        (
            QuantizedSlot(
                instrumentId=ne.instrumentId,
                voice=ne.voice,
                midiPitch=ne.midiPitch,
                startDiv=sDiv,
                endDiv=eDiv,
                gridName=gName,
                dynamic=ne.dynamic,
                articulation=ne.articulation,
                velocity=ne.velocity,
                isAdvisoryRedNote=ne.isAdvisoryRedNote,
            ),
            float(ne.onsetSec),
        )
        for ne in notesU
    ]


def _cleanVoiceSlots(
    rawSlots: list[_RawSlot],
    measureDivs: int,
    beatGrids: list[GridName],
    beatTimesSec: list[float] | None = None,
    tempoBpm: float = 100.0,
    sustainSpansSec: list[tuple[float, float]] | None = None,
    softDnaSummary: object | None = None,
) -> list[tuple[QuantizedSlot, float]]:
    """Zero-loss engraving, tuplet-family conservation, and Gould beat-unit staccato pass for one voice."""
    if measureDivs <= 0:
        raise ValueError(f"measureDivs must be > 0, got {measureDivs!r}")
    if isinstance(tempoBpm, bool) or not math.isfinite(float(tempoBpm)) or float(tempoBpm) <= 0.0:
        raise ValueError(f"tempoBpm must be finite and > 0 (not bool), got {tempoBpm!r}")
    if not rawSlots:
        return []
    orderedSlots = sorted(rawSlots, key=lambda x: (x[0], -x[2].midiPitch))
    bts = beatTimesSec or []
    pedSpans = sustainSpansSec or []
    spbFallback = 60.0 / max(20.0, float(tempoBpm))
    beatsPerMeasure = max(1, int(round(measureDivs / float(DIVISIONS_PER_QUARTER))))
    baroqueW = _baroquePedalFillSuppression(softDnaSummary)

    clusters = _groupOnsetClusters(orderedSlots, beatTimesSec=bts, spbFallback=spbFallback)
    clusters = _alignEqualCardinalityBeatClusters(clusters, beatGrids, bts, tempoBpm, beatsPerMeasure)
    chords = _normalizeMonotonicChords(
        _collapseClustersToChords(clusters, measureDivs, beatGrids, bts, tempoBpm, spbFallback)
    )

    localBeatGrids = list(beatGrids)
    for sDiv, eDiv, gName, _ in chords:
        if gName in ("1/24", "1/32"):
            for bIdx in range(sDiv // DIVISIONS_PER_QUARTER, min(len(localBeatGrids), ((max(sDiv + 1, eDiv) - 1) // DIVISIONS_PER_QUARTER) + 1)):
                localBeatGrids[bIdx] = gName

    cleanedSlots: list[tuple[QuantizedSlot, float]] = []
    nCh = len(chords)
    for i, (sDiv, eDiv, gName, notesU) in enumerate(chords):
        nxtS = chords[i + 1][0] if i + 1 < nCh else None
        cleanedSlots.extend(
            _cleanSingleChordSlot(
                sDiv, eDiv, gName, notesU, nxtS, measureDivs, localBeatGrids, bts, pedSpans, spbFallback, baroqueW=baroqueW
            )
        )
    maxTotalDivs = len(localBeatGrids) * DIVISIONS_PER_QUARTER if localBeatGrids else measureDivs
    return _applyGouldBeatUnitStaccatoPass(cleanedSlots, measureDivs, maxTotalDivs)
