from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from engine.conductor.ExcitationCurve import (  # noqa: F401  (re-exported)
    _estimateBeatEffectivePolyphony,
    _extendOffsetBySustain,
    _extractSustainSpans,
    _smoothSegmentArray,
    _validateBeatSpans,
    computeDeconfoundedExcitationCurve,
)
from engine.conductor.RoutingPolicy import (
    MUSESOUNDS_1NOTE_DBFS,
    InstrumentArchetype,
    _MUSESOUNDS_DYN_ORDER,
)
from engine.Schema import FormMarkerEvent, NoteEvent, PedalEvent
from engine.structure.BarGridSSOT import beatIndexToMeasureBeat, measureBeatSpan, measureBeatToBeatIndex
from engine.structure.BeatTracker import mapTimeToFractionalBeat


def _noteBarIndex(
    onsetSec: float, beatTimesSec: list[float], tempoBpm: float, beatsPerBar: int,
    downbeatBeatIndices: list[int] | None = None,
) -> int:
    """Return 1-based measure number for `onsetSec`, pickup-safe via `BarGridSSOT`."""
    if not (math.isfinite(onsetSec) and math.isfinite(tempoBpm)):
        raise ValueError(f"Non-finite onsetSec/tempoBpm in _noteBarIndex: {onsetSec}, {tempoBpm}")
    b = mapTimeToFractionalBeat(onsetSec, beatTimesSec, tempoBpm) if len(beatTimesSec) >= 2 else max(0.0, onsetSec / (60.0 / max(20.0, float(tempoBpm))))
    bIdx = max(0, int(math.floor(max(0.0, b + 0.045))))
    return beatIndexToMeasureBeat(bIdx, downbeatBeatIndices, max(1, int(beatsPerBar)))[0]


def _addBarCut(
    barIdx: int, bpb: int, nBeats: int, nBars: int, suddenBeats: set[int], suddenBars: set[int],
    downbeatBeatIndices: list[int] | None = None,
) -> None:
    if 0 < barIdx < nBars:
        suddenBars.add(barIdx)
        bCut = measureBeatToBeatIndex(barIdx + 1, 0, downbeatBeatIndices, bpb, nBeats)
        if 0 < bCut < nBeats:
            suddenBeats.add(bCut)


def _addFormMarkerBreakpoints(
    formMarkers: list[FormMarkerEvent], beatsPerBar: int, nBeats: int, nBars: int,
    suddenBeats: set[int], suddenBars: set[int], downbeatBeatIndices: list[int] | None = None,
) -> None:
    bpb = max(1, int(beatsPerBar))
    for fm in formMarkers:
        mIdx = max(0, int(fm.measureNumber) - 1)
        if fm.markerType in ("rehearsal", "coda", "segno"):
            _addBarCut(mIdx, bpb, nBeats, nBars, suddenBeats, suddenBars, downbeatBeatIndices)
        elif fm.markerType in ("double_barline", "final_barline"):
            cutIdx = mIdx if getattr(fm, "placement", "right") == "left" else (mIdx + 1)
            _addBarCut(cutIdx, bpb, nBeats, nBars, suddenBeats, suddenBars, downbeatBeatIndices)
        elif fm.markerType == "fermata":
            _, bEnd = measureBeatSpan(mIdx + 1, downbeatBeatIndices, bpb, nBeats)
            for bK in (bEnd - 1, bEnd):
                if 0 < bK < nBeats:
                    suddenBeats.add(bK)
            if 0 < mIdx + 1 < nBars:
                suddenBars.add(mIdx + 1)


def _addTempoCliffBreakpoints(
    beatBpms: list[float], beatsPerBar: int, nBars: int, suddenBeats: set[int], suddenBars: set[int],
    downbeatBeatIndices: list[int] | None = None,
) -> None:
    nBeats = len(beatBpms)
    if nBeats < 3:
        return
    bpmArr = np.asarray(beatBpms, dtype=np.float64)
    if not np.all(np.isfinite(bpmArr)):
        raise ValueError("Non-finite BPM in beatBpms")
    bpb = max(1, int(beatsPerBar))
    for k in range(1, nBeats):
        prevMed = float(np.median(bpmArr[max(0, k - 3) : k]))
        nextMed = float(np.median(bpmArr[k : min(nBeats, k + 3)]))
        stepRatio = abs(math.log2(max(20.0, nextMed) / max(20.0, prevMed)))
        localStep = abs(math.log2(max(20.0, bpmArr[k]) / max(20.0, bpmArr[k - 1])))
        twoStep = abs(math.log2(max(20.0, bpmArr[min(nBeats - 1, k + 1)]) / max(20.0, bpmArr[k - 1])))
        sameDir = k + 1 < nBeats and (bpmArr[k] - bpmArr[k - 1]) * (bpmArr[k + 1] - bpmArr[k]) > 0.0
        if stepRatio >= 0.36 and (localStep >= 0.28 or (sameDir and twoStep >= 0.44 and localStep >= 0.22)):
            suddenBeats.add(k)
            mIdx = beatIndexToMeasureBeat(k, downbeatBeatIndices, bpb, nBeats)[0] - 1
            if 0 < mIdx < nBars:
                suddenBars.add(mIdx)


def _addRegimeBoundaryBreakpoints(
    regimeBoundariesSec: list[float] | None, beatTimesSec: list[float] | None, tempoBpm: float,
    beatsPerBar: int, nBeats: int, nBars: int, suddenBeats: set[int], suddenBars: set[int],
    downbeatBeatIndices: list[int] | None = None,
) -> None:
    """R14: Honor BeatTracker macro regime boundaries so tempo smoothing never blurs rubato transitions."""
    if not regimeBoundariesSec:
        return
    bts = beatTimesSec or []
    spb = 60.0 / max(20.0, float(tempoBpm))
    for tSec in regimeBoundariesSec:
        if not math.isfinite(float(tSec)):
            raise ValueError(f"Non-finite regime boundary time: {tSec}")
        bPos = mapTimeToFractionalBeat(float(tSec), bts, tempoBpm) if len(bts) >= 2 else float(tSec) / spb
        bIdx = int(round(bPos))
        if 0 < bIdx < nBeats:
            suddenBeats.add(bIdx)
            mIdx = beatIndexToMeasureBeat(bIdx, downbeatBeatIndices, max(1, beatsPerBar), nBeats)[0] - 1
            if 0 < mIdx < nBars:
                suddenBars.add(mIdx)


def _detectIntentionalBreakpoints(
    beatBpms: list[float], barRmsDb: np.ndarray, barPeakVel: np.ndarray, beatsPerBar: int,
    formMarkers: list[FormMarkerEvent], regimeBoundariesSec: list[float] | None = None,
    beatTimesSec: list[float] | None = None, tempoBpm: float = 100.0,
    downbeatBeatIndices: list[int] | None = None,
) -> tuple[set[int], set[int]]:
    """Identify genuine performer-intended sudden discontinuities (never blurred by Sphere wave)."""
    nBeats, nBars = len(beatBpms), len(barRmsDb)
    if nBars > 0 and len(barPeakVel) < nBars:
        raise ValueError(f"barPeakVel length {len(barPeakVel)} < barRmsDb length {nBars}")
    if nBars > 0 and not (np.all(np.isfinite(barRmsDb)) and np.all(np.isfinite(barPeakVel[:nBars]))):
        raise ValueError("Non-finite barRmsDb/barPeakVel in _detectIntentionalBreakpoints")
    suddenBeats: set[int] = set()
    suddenBars: set[int] = set()

    _addFormMarkerBreakpoints(formMarkers, beatsPerBar, nBeats, nBars, suddenBeats, suddenBars, downbeatBeatIndices)
    _addTempoCliffBreakpoints(beatBpms, beatsPerBar, nBars, suddenBeats, suddenBars, downbeatBeatIndices)
    _addRegimeBoundaryBreakpoints(
        regimeBoundariesSec, beatTimesSec, tempoBpm, beatsPerBar, nBeats, nBars, suddenBeats, suddenBars, downbeatBeatIndices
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


def _conserveSegmentTempoDuration(segRaw: np.ndarray, segSm: np.ndarray) -> np.ndarray:
    tRaw = float(np.sum(60.0 / segRaw))
    out = np.clip(segSm, 15.0, 240.0)
    for _ in range(3):
        tSm = float(np.sum(60.0 / out))
        if tRaw <= 1e-6 or tSm <= 1e-6 or abs(tSm - tRaw) <= 1e-6:
            break
        out = np.clip(out * (tSm / tRaw), 15.0, 240.0)
    return out


def _smoothConnectedTempoWave(
    rawBpms: list[float],
    suddenBeats: set[int],
    fermataBeatIndices: set[int],
    sigmaBeats: float = 1.65,
) -> tuple[list[float], float, float, float]:
    """Smooth per-beat tempo trajectory per segment while conserving segment wall-clock duration in [15, 240] BPM."""
    if sigmaBeats <= 0.0 or not math.isfinite(sigmaBeats):
        raise ValueError(f"sigmaBeats must be finite and > 0, got {sigmaBeats}")
    rawArr = np.asarray(rawBpms, dtype=np.float64)
    if rawArr.size > 0 and not np.all(np.isfinite(rawArr)):
        raise ValueError("Non-finite BPM in _smoothConnectedTempoWave")
    rawClip = np.clip(rawArr, 15.0, 240.0)
    n = len(rawClip)
    if n < 3:
        return [round(float(x), 2) for x in rawClip], 0.0, 0.0, 0.0

    jitterBefore = _meanNonBreakTempoJitter(rawClip, suddenBeats, fermataBeatIndices)
    cuts = sorted(
        {0, n}
        | {b for b in (suddenBeats | fermataBeatIndices) if 0 < b < n}
        | {b + 1 for b in fermataBeatIndices if 0 < b + 1 < n}
    )
    smoothArr = rawClip.copy()
    for idxC in range(len(cuts) - 1):
        a, b = cuts[idxC], cuts[idxC + 1]
        segLen = b - a
        if segLen <= 2:
            continue
        segRaw = rawClip[a:b]
        logSeg = np.log(segRaw)
        logSm = gaussian_filter1d(logSeg, sigma=min(sigmaBeats, max(0.85, 0.35 * segLen)), mode="nearest")
        smoothArr[a:b] = _conserveSegmentTempoDuration(segRaw, np.exp(0.82 * logSm + 0.18 * logSeg))

    roundedArr = np.round(smoothArr, 2)
    jitterAfter = _meanNonBreakTempoJitter(roundedArr, suddenBeats, fermataBeatIndices)
    driftMs = sum(
        abs(float(np.sum(60.0 / roundedArr[cuts[i] : cuts[i + 1]])) - float(np.sum(60.0 / rawClip[cuts[i] : cuts[i + 1]])))
        for i in range(len(cuts) - 1)
    ) * 1000.0
    return [float(x) for x in roundedArr], round(jitterBefore, 2), round(jitterAfter, 2), round(driftMs, 2)


def _smoothConnectedEnergyWave(
    beatRmsDb: np.ndarray, suddenBeats: set[int], suddenBars: set[int], beatsPerBar: int,
    sigmaBeats: float = 1.35, downbeatBeatIndices: list[int] | None = None,
) -> np.ndarray:
    """Piecewise-C^1 connected loudness wave across beats, preserving sharp subito contrasts."""
    if sigmaBeats <= 0.0 or not math.isfinite(sigmaBeats):
        raise ValueError(f"sigmaBeats must be finite and > 0, got {sigmaBeats}")
    arr = np.asarray(beatRmsDb, dtype=np.float64)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite value in beatRmsDb")
    n = len(arr)
    if n < 3:
        return arr.copy()
    bpb = max(1, int(beatsPerBar))
    barBreaks = {measureBeatToBeatIndex(m + 1, 0, downbeatBeatIndices, bpb, n) for m in suddenBars}
    breakBeats = set(suddenBeats) | {b for b in barBreaks if 0 < b < n}
    cuts = sorted({0, n} | {b for b in breakBeats if 0 < b < n})
    out = arr.copy()
    for idxC in range(len(cuts) - 1):
        a, b = cuts[idxC], cuts[idxC + 1]
        if b - a <= 2:
            continue
        seg = arr[a:b]
        sm = gaussian_filter1d(seg, sigma=min(sigmaBeats, max(0.75, 0.30 * (b - a))), mode="nearest")
        out[a:b] = 0.75 * sm + 0.25 * seg
    return out


def _printedRankBoundsForBeat(
    beatIdx: int, beatsPerBar: int, printedBarDyns: list[str] | None, levels: tuple[str, ...],
    maxDelta: int = 2, downbeatBeatIndices: list[int] | None = None,
) -> tuple[int, int]:
    """Symmetric timbral ceiling guard clamping hidden rank to `[printedBarRank - maxDelta, printedBarRank + maxDelta]`."""
    if not printedBarDyns:
        return 0, len(levels) - 1
    mfIdx = levels.index("mf") if "mf" in levels else len(levels) // 2
    mNum, _ = beatIndexToMeasureBeat(max(0, beatIdx), downbeatBeatIndices, max(1, beatsPerBar))
    mIdx = min(len(printedBarDyns) - 1, max(0, mNum - 1))
    pLv = printedBarDyns[mIdx]
    pRank = levels.index(pLv) if pLv in levels else mfIdx
    delta = max(0, int(maxDelta))
    return max(0, pRank - delta), min(len(levels) - 1, pRank + delta)


def _isPrintedBarTransition(
    k: int, bpb: int, printedBarDyns: list[str] | None, downbeatBeatIndices: list[int] | None = None,
) -> bool:
    if not printedBarDyns or k <= 0:
        return False
    mNum, bIn = beatIndexToMeasureBeat(k, downbeatBeatIndices, max(1, bpb))
    if bIn != 0:
        return False
    mIdx = min(len(printedBarDyns) - 1, max(0, mNum - 1))
    return mIdx > 0 and printedBarDyns[mIdx] != printedBarDyns[mIdx - 1]


def _stepSingleInverseBeat(
    k: int,
    curIdx: int,
    bestIdx: int,
    req1noteDb: float,
    levelDbs: np.ndarray,
    loB: int,
    hiB: int,
    isBreak: bool,
    seenActive: bool,
    lastChgBeat: int,
    effHyst: float,
) -> tuple[int, int, int, bool]:
    if isBreak:
        return bestIdx, int(seenActive and bestIdx != curIdx), k, True
    gapDb = abs(req1noteDb - float(levelDbs[curIdx]))
    dwell = 2 if gapDb >= max(5.0, 1.5 * effHyst) else 4
    if (k - lastChgBeat) >= dwell and gapDb >= effHyst and bestIdx != curIdx:
        nxt = max(loB, min(hiB, curIdx + int(np.clip(bestIdx - curIdx, -2, 2))))
        return nxt, 1, k, seenActive
    clamped = max(loB, min(hiB, curIdx))
    return clamped, int(clamped != curIdx), lastChgBeat, seenActive


def _printedBarAnchorIdx(
    k: int, bpb: int, printedBarDyns: list[str] | None, levels: tuple[str, ...],
    downbeatBeatIndices: list[int] | None = None,
) -> int | None:
    if not printedBarDyns:
        return None
    if k != 0 and not _isPrintedBarTransition(k, bpb, printedBarDyns, downbeatBeatIndices):
        return None
    mIdx = beatIndexToMeasureBeat(k, downbeatBeatIndices, max(1, bpb))[0] - 1
    if mIdx >= len(printedBarDyns) or printedBarDyns[mIdx] not in levels:
        return None
    return levels.index(printedBarDyns[mIdx])


def _stepInverseBeatDynamics(
    hasNotes: np.ndarray, smoothBeatRmsDb: np.ndarray, boostDb: np.ndarray, breakBeats: set[int],
    levelDbs: np.ndarray, climaxTotalSynDb: float, liveP95Db: float, hysteresisDb: float,
    beatsPerBar: int = 4, printedBarDyns: list[str] | None = None,
    downbeatBeatIndices: list[int] | None = None,
) -> tuple[list[str], int]:
    levels = _MUSESOUNDS_DYN_ORDER
    mfIdx = levels.index("mf") if "mf" in levels else len(levels) // 2
    bpb = max(1, int(beatsPerBar))
    beatDyns: list[str] = []
    curIdx, transitions, lastChgBeat, seenActive = mfIdx, 0, -99, False
    effHyst = max(0.0, float(hysteresisDb))
    nBeats = len(hasNotes)
    for k in range(nBeats):
        loB, hiB = _printedRankBoundsForBeat(k, bpb, printedBarDyns, levels, maxDelta=1, downbeatBeatIndices=downbeatBeatIndices)
        anchorIdx = _printedBarAnchorIdx(k, bpb, printedBarDyns, levels, downbeatBeatIndices)
        if anchorIdx is not None:
            changed = (not seenActive) or (anchorIdx != curIdx)
            transitions += int(seenActive and anchorIdx != curIdx)
            if changed:
                lastChgBeat = k
            curIdx, seenActive = anchorIdx, True
            beatDyns.append(levels[curIdx])
            continue
        if not hasNotes[k]:
            curIdx = max(loB, min(hiB, curIdx))
            beatDyns.append(levels[curIdx])
            continue
        req1noteDb = (climaxTotalSynDb + float(smoothBeatRmsDb[k]) - liveP95Db) - float(boostDb[k])
        bestIdx = max(loB, min(hiB, int(np.argmin(np.abs(levelDbs - req1noteDb)))))
        isBreak = (not seenActive) or (k in breakBeats)
        nextPrintedChg = (k + 1) < nBeats and _isPrintedBarTransition(k + 1, bpb, printedBarDyns, downbeatBeatIndices)
        if nextPrintedChg and not isBreak:
            curIdx = max(loB, min(hiB, curIdx))
            beatDyns.append(levels[curIdx])
            continue
        curIdx, dTr, lastChgBeat, seenActive = _stepSingleInverseBeat(
            k, curIdx, bestIdx, req1noteDb, levelDbs, loB, hiB, isBreak, seenActive, lastChgBeat, effHyst
        )
        transitions += dTr
        beatDyns.append(levels[curIdx])
    return beatDyns, transitions


def _resolveUnifiedClimaxAnchorDb(
    liveP95Db: float, table: dict[str, float], printedBarDyns: list[str] | None,
) -> float:
    if printedBarDyns:
        pDbs = np.array([table.get(lv, table["mf"]) for lv in printedBarDyns], dtype=np.float64)
        return float(np.clip(float(np.percentile(pDbs, 95)), table["ppp"], table["fff"]))
    scaled = table["p"] + (liveP95Db + 42.0) * ((table["ff"] - table["p"]) / 30.0)
    return float(np.clip(scaled, table["pp"], table["ff"]))


def solveMusesoundsInverseBeatDynamics(
    notes: list[NoteEvent], pedals: list[PedalEvent], beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray, suddenBeats: set[int], suddenBars: set[int], beatsPerBar: int,
    primaryArchetype: InstrumentArchetype = "hammered_plucked_poly", hysteresisDb: float = 2.8,
    printedBarDyns: list[str] | None = None, downbeatBeatIndices: list[int] | None = None,
) -> tuple[list[str], int]:
    """Unified Plane-1 MuseSounds Inverse Transfer Solver (`<dynamics print-object="no">`)."""
    nBeats = min(len(beatSpans), len(smoothBeatRmsDb))
    if nBeats == 0:
        return [], 0
    rmsSlice = np.asarray(smoothBeatRmsDb[:nBeats], dtype=np.float64)
    if not np.all(np.isfinite(rmsSlice)):
        raise ValueError("Non-finite value in smoothBeatRmsDb")

    table = MUSESOUNDS_1NOTE_DBFS.get(primaryArchetype, MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"])
    levelDbs = np.array([table[lv] for lv in _MUSESOUNDS_DYN_ORDER], dtype=np.float64)
    bpb = max(1, int(beatsPerBar))
    barBreaks = {measureBeatToBeatIndex(m + 1, 0, downbeatBeatIndices, bpb, nBeats) for m in suddenBars}
    breakBeats = {b for b in suddenBeats if 0 < b < nBeats} | {b for b in barBreaks if 0 < b < nBeats}
    lDyn, nPhys, hasNotes = computeDeconfoundedExcitationCurve(notes, pedals, beatSpans[:nBeats], rmsSlice, breakBeats)
    activeMask = hasNotes & (nPhys > 0.05)
    if not np.any(activeMask):
        return ["mf"] * nBeats, 0

    liveP95Db = float(np.percentile(lDyn[activeMask], 95))
    climaxTotalSynDb = _resolveUnifiedClimaxAnchorDb(liveP95Db, table, printedBarDyns)
    return _stepInverseBeatDynamics(
        hasNotes, lDyn, np.zeros(nBeats, dtype=np.float64), breakBeats, levelDbs, climaxTotalSynDb, liveP95Db,
        hysteresisDb, beatsPerBar=bpb, printedBarDyns=printedBarDyns, downbeatBeatIndices=downbeatBeatIndices,
    )


def _barCombinedRank(rmsN: float, velN: float, noteCount: int, mI: int, nBars: int, maxRank: float) -> float:
    isPeak = noteCount > 0 and ((mI == nBars - 1 and rmsN < velN - 0.15) or (mI >= 1 and rmsN < velN - 0.25))
    comb = (0.35 * rmsN + 0.65 * velN) if isPeak else (0.58 * rmsN + 0.42 * velN)
    return float(np.clip(comb * maxRank, 0.0, maxRank))


def _smoothBarRankTrajectory(
    rawRanks: np.ndarray, activeMask: np.ndarray, suddenBars: set[int], nBars: int,
) -> np.ndarray:
    tacetCuts = {m for m in range(1, nBars) if bool(activeMask[m]) != bool(activeMask[m - 1])}
    cuts = sorted({0, nBars} | {b for b in suddenBars if 0 < b < nBars} | tacetCuts)
    smoothRanks = _smoothSegmentArray(rawRanks, cuts, sigma=1.1)
    if nBars >= 2 and 1 not in suddenBars and 1 not in tacetCuts and abs(smoothRanks[0] - smoothRanks[1]) <= 1.2:
        smoothRanks[0] = smoothRanks[1] = 0.5 * (smoothRanks[0] + smoothRanks[1])
    return smoothRanks


def _computeRawPrintedRanks(
    nBars: int, barRmsDb: np.ndarray, barPeakVel: np.ndarray,
    barNoteCounts: list[int], suddenBars: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    if len(barRmsDb) < nBars or len(barPeakVel) < nBars or len(barNoteCounts) < nBars:
        raise ValueError(f"Bar array length mismatch for nBars={nBars}")
    maxRank = float(len(_MUSESOUNDS_DYN_ORDER) - 1)
    activeMask = np.asarray(barNoteCounts[:nBars]) > 0
    activeRms = barRmsDb[:nBars][activeMask]
    rmsSrc = activeRms if len(activeRms) >= 2 else barRmsDb[:nBars]
    rmsP95 = float(np.percentile(rmsSrc, 95))

    activeVels = barPeakVel[:nBars][activeMask]
    velP95 = (
        float(np.percentile(activeVels, 95))
        if len(activeVels) >= 4
        else (float(np.max(activeVels)) if len(activeVels) else 96.0)
    )
    isQuietTrack = rmsP95 < -28.0
    velTopN = float(np.clip((velP95 - 34.0) / 72.0, 0.15, 0.98))
    absTopN = float(np.clip((rmsP95 + 48.0) / 36.0, 0.0, 1.0))
    topRmsN = min(velTopN, absTopN) if isQuietTrack else max(velTopN, 0.55 * velTopN + 0.45 * absTopN)
    fullDbRange = 2.1 * maxRank

    rawRanks = np.zeros(nBars, dtype=np.float64)
    for mI in range(nBars):
        rmsN = float(np.clip(topRmsN - max(0.0, rmsP95 - float(barRmsDb[mI])) / fullDbRange, 0.0, 1.0))
        velN = float(np.clip((float(barPeakVel[mI]) - 34.0) / 72.0, 0.0, 1.0))
        if isQuietTrack:
            velN = min(velN, rmsN + 0.12)
        rank = _barCombinedRank(rmsN, velN, barNoteCounts[mI], mI, nBars, maxRank)
        if isQuietTrack:
            absCeil = float(np.clip((float(barRmsDb[mI]) + 46.0) / 5.0 + 1.5, 1.0, maxRank))
            rank = min(rank, absCeil)
        rawRanks[mI] = rank

    smoothRanks = _smoothBarRankTrajectory(rawRanks, activeMask, suddenBars, nBars)
    return rawRanks, smoothRanks


def _shouldStepPrintedDynamic(
    mI: int, curRank: int, tgt: int, barsSince: int,
    isSudden: bool, nxtConfirms: bool, minHoldBars: int,
) -> bool:
    delta = abs(tgt - curRank)
    if isSudden and delta >= 1:
        return True
    if delta >= 2 and barsSince >= 2 and (nxtConfirms or delta >= 3):
        return True
    return delta == 1 and barsSince >= minHoldBars and nxtConfirms


def _roundRank(val: float, maxRank: int) -> int:
    return max(0, min(maxRank, int(math.floor(val + 0.5))))


def _solveGlobalPrintedDynamics(
    nBars: int, barRmsDb: np.ndarray, barPeakVel: np.ndarray,
    barNoteCounts: list[int], suddenBars: set[int], minHoldBars: int = 4,
) -> tuple[list[str], int]:
    """Generalized Urtext Global Printed Dynamics Solver (8-level ppp..fff + subito + last-bar support)."""
    if nBars <= 0:
        return [], 0
    levels = _MUSESOUNDS_DYN_ORDER
    maxRank = len(levels) - 1
    rawRanks, smoothRanks = _computeRawPrintedRanks(nBars, barRmsDb, barPeakVel, barNoteCounts, suddenBars)

    curRank = _roundRank(float(smoothRanks[0]), maxRank)
    labels: list[str] = [levels[curRank]]
    lastChange, changes = 0, 1

    for mI in range(1, nBars):
        if mI == nBars - 1 and rawRanks[mI] < curRank - 0.5 and barPeakVel[mI] >= 0.80 * barPeakVel[mI - 1]:
            labels.append(levels[curRank])
            continue
        tgt = _roundRank(float(smoothRanks[mI]), maxRank)
        nxtConfirms = (
            (_roundRank(float(smoothRanks[mI + 1]), maxRank) - curRank) * (tgt - curRank) > 0
            if mI + 1 < nBars
            else True
        )
        isBreak = (mI in suddenBars) or (barNoteCounts[mI] > 0 and barNoteCounts[mI - 1] == 0)
        if _shouldStepPrintedDynamic(mI, curRank, tgt, mI - lastChange, isBreak, nxtConfirms, minHoldBars):
            curRank, lastChange = tgt, mI
            changes += 1
        labels.append(levels[curRank])
    return labels, changes
