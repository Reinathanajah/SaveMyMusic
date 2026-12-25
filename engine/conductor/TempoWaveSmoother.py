from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from engine.conductor.RoutingPolicy import (
    MUSESOUNDS_1NOTE_DBFS,
    InstrumentArchetype,
    _MUSESOUNDS_DYN_ORDER,
)
from engine.Schema import FormMarkerEvent, NoteEvent, PedalEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat


def _noteBarIndex(
    onsetSec: float,
    beatTimesSec: list[float],
    tempoBpm: float,
    beatsPerBar: int,
) -> int:
    """Return 1-based measure number for `onsetSec`."""
    if not (math.isfinite(onsetSec) and math.isfinite(tempoBpm)):
        raise ValueError(f"Non-finite onsetSec/tempoBpm in _noteBarIndex: {onsetSec}, {tempoBpm}")
    if len(beatTimesSec) >= 2:
        b = mapTimeToFractionalBeat(onsetSec, beatTimesSec, tempoBpm)
    else:
        b = max(0.0, onsetSec / (60.0 / max(20.0, float(tempoBpm))))
    return max(1, int(math.floor(max(0.0, b + 0.045) / float(max(1, beatsPerBar)))) + 1)


def _addBarCut(barIdx: int, bpb: int, nBeats: int, nBars: int, suddenBeats: set[int], suddenBars: set[int]) -> None:
    if 0 < barIdx < nBars:
        suddenBars.add(barIdx)
        if 0 < barIdx * bpb < nBeats:
            suddenBeats.add(barIdx * bpb)


def _addFormMarkerBreakpoints(
    formMarkers: list[FormMarkerEvent],
    beatsPerBar: int,
    nBeats: int,
    nBars: int,
    suddenBeats: set[int],
    suddenBars: set[int],
) -> None:
    bpb = max(1, int(beatsPerBar))
    for fm in formMarkers:
        mIdx = max(0, int(fm.measureNumber) - 1)
        if fm.markerType in ("rehearsal", "coda", "segno"):
            _addBarCut(mIdx, bpb, nBeats, nBars, suddenBeats, suddenBars)
        elif fm.markerType in ("double_barline", "final_barline"):
            cutIdx = mIdx if getattr(fm, "placement", "right") == "left" else (mIdx + 1)
            _addBarCut(cutIdx, bpb, nBeats, nBars, suddenBeats, suddenBars)
        elif fm.markerType == "fermata":
            for bK in ((mIdx + 1) * bpb - 1, (mIdx + 1) * bpb):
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
        isCliff = stepRatio >= 0.36 and (localStep >= 0.28 or (sameDir and twoStep >= 0.44 and localStep >= 0.22))
        if isCliff:
            suddenBeats.add(k)
            mIdx = k // bpb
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
        if not math.isfinite(float(tSec)):
            raise ValueError(f"Non-finite regime boundary time: {tSec}")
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
    formMarkers: list[FormMarkerEvent],
    regimeBoundariesSec: list[float] | None = None,
    beatTimesSec: list[float] | None = None,
    tempoBpm: float = 100.0,
) -> tuple[set[int], set[int]]:
    """Identify genuine performer-intended sudden discontinuities (never blurred by Sphere wave)."""
    nBeats, nBars = len(beatBpms), len(barRmsDb)
    if nBars > 0 and len(barPeakVel) < nBars:
        raise ValueError(f"barPeakVel length {len(barPeakVel)} < barRmsDb length {nBars}")
    if nBars > 0 and not (np.all(np.isfinite(barRmsDb)) and np.all(np.isfinite(barPeakVel[:nBars]))):
        raise ValueError("Non-finite barRmsDb/barPeakVel in _detectIntentionalBreakpoints")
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
    beatRmsDb: np.ndarray,
    suddenBeats: set[int],
    suddenBars: set[int],
    beatsPerBar: int,
    sigmaBeats: float = 1.35,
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
    breakBeats = set(suddenBeats) | {m * bpb for m in suddenBars if 0 < m * bpb < n}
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


def _extractSustainSpans(pedals: list[PedalEvent]) -> tuple[np.ndarray, np.ndarray]:
    spans = sorted(
        (float(p.startSec), float(p.endSec))
        for p in (pedals or [])
        if (getattr(p, "pedalType", None) == "sustain" or getattr(p, "ccNumber", None) == 64)
        and float(p.endSec) > float(p.startSec)
    )
    if not spans:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    merged: list[tuple[float, float]] = [spans[0]]
    for ps, pe in spans[1:]:
        if ps <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], pe))
        else:
            merged.append((ps, pe))
    return np.array([s[0] for s in merged], dtype=np.float64), np.array([s[1] for s in merged], dtype=np.float64)


def _validateBeatSpans(beatSpans: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    beatStarts = np.array([float(s[0]) for s in beatSpans], dtype=np.float64)
    beatEnds = np.array([float(s[1]) for s in beatSpans], dtype=np.float64)
    if not (np.all(np.isfinite(beatStarts)) and np.all(np.isfinite(beatEnds))):
        raise ValueError("beatSpans must contain finite timestamps in _estimateBeatEffectivePolyphony")
    if len(beatStarts) >= 2 and bool(np.any(np.diff(beatStarts) < 0.0)):
        raise ValueError("beatSpans must be monotonically non-decreasing in _estimateBeatEffectivePolyphony")
    return beatStarts, beatEnds


def _extendOffsetBySustain(onT: float, offT: float, pedStarts: np.ndarray, pedEnds: np.ndarray) -> float:
    if pedStarts.size == 0:
        return offT
    pIdx = int(np.searchsorted(pedStarts, offT, side="right")) - 1
    if pIdx >= 0 and pedStarts[pIdx] <= offT < pedEnds[pIdx]:
        return max(offT, min(float(pedEnds[pIdx]), onT + 4.0))
    return offT


def _estimateBeatEffectivePolyphony(
    notes: list[NoteEvent], pedals: list[PedalEvent], beatSpans: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    nBeats = len(beatSpans)
    nEff = np.zeros(nBeats, dtype=np.float64)
    hasNotes = np.zeros(nBeats, dtype=bool)
    if nBeats == 0:
        return nEff, hasNotes
    beatStarts, beatEnds = _validateBeatSpans(beatSpans)

    pedStarts, pedEnds = _extractSustainSpans(pedals)
    for n in notes:
        onT = float(n.onsetSec)
        offT = _extendOffsetBySustain(onT, float(n.offsetSec), pedStarts, pedEnds)
        if offT <= beatStarts[0] or onT >= beatEnds[-1]:
            continue
        k0 = max(0, int(np.searchsorted(beatEnds, onT, side="right")))
        k1 = min(nBeats, int(np.searchsorted(beatStarts, offT, side="left")))
        for k in range(k0, k1):
            bt0, bt1 = beatStarts[k], beatEnds[k]
            ov = min(bt1, offT) - max(bt0, onT)
            if ov <= 0.0:
                continue
            ovFrac = min(1.0, ov / max(0.05, bt1 - bt0))
            nEff[k] += max(0.18, ovFrac) if onT >= bt0 - 1e-6 else ovFrac
            hasNotes[k] = True

    if pedStarts.size > 0:
        pedActive = np.zeros(nBeats, dtype=bool)
        for ps, pe in zip(pedStarts, pedEnds):
            k0 = max(0, int(np.searchsorted(beatEnds, ps, side="right")))
            k1 = min(nBeats, int(np.searchsorted(beatStarts, pe, side="left")))
            if k1 > k0:
                pedActive[k0:k1] = True
        nEff = np.where(hasNotes & pedActive & (nEff > 0.0), nEff * 1.25, nEff)
    return nEff, hasNotes


def _smoothSegmentArray(arr: np.ndarray, cuts: list[int], sigma: float) -> np.ndarray:
    if sigma <= 0.0 or not math.isfinite(sigma):
        raise ValueError(f"sigma must be finite and > 0, got {sigma}")
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.size > 0 and not np.all(np.isfinite(out)):
        raise ValueError("Non-finite value in _smoothSegmentArray")
    n = len(out)
    if any(c < 0 or c > n for c in cuts) or any(cuts[i] > cuts[i + 1] for i in range(len(cuts) - 1)):
        raise ValueError(f"Invalid or out-of-bounds cuts {cuts} for array length {n}")
    for idxC in range(len(cuts) - 1):
        a, b = cuts[idxC], cuts[idxC + 1]
        if b - a >= 3:
            out[a:b] = gaussian_filter1d(out[a:b], sigma=sigma, mode="nearest")
    return out


def _printedRankBoundsForBeat(
    beatIdx: int,
    beatsPerBar: int,
    printedBarDyns: list[str] | None,
    levels: tuple[str, ...],
) -> tuple[int, int]:
    """FIX-05 Symmetric Timbral Ceiling Guard: clamp hidden rank to `[printedBarRank - 2, printedBarRank + 2]`."""
    if not printedBarDyns:
        return 0, len(levels) - 1
    mfIdx = levels.index("mf") if "mf" in levels else len(levels) // 2
    mIdx = min(len(printedBarDyns) - 1, max(0, beatIdx // max(1, beatsPerBar)))
    pLv = printedBarDyns[mIdx]
    pRank = levels.index(pLv) if pLv in levels else mfIdx
    return max(0, pRank - 2), min(len(levels) - 1, pRank + 2)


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
    mfIdx = levels.index("mf") if "mf" in levels else len(levels) // 2
    beatDyns: list[str] = []
    curIdx, transitions, lastChgBeat, seenActive = mfIdx, 0, -99, False
    effHyst = max(0.0, float(hysteresisDb))
    for k in range(len(hasNotes)):
        loB, hiB = _printedRankBoundsForBeat(k, beatsPerBar, printedBarDyns, levels)
        if not hasNotes[k]:
            curIdx = max(loB, min(hiB, curIdx))
            beatDyns.append(levels[curIdx])
            continue
        req1noteDb = (climaxTotalSynDb + float(smoothBeatRmsDb[k]) - liveP95Db) - float(boostDb[k])
        bestIdx = max(loB, min(hiB, int(np.argmin(np.abs(levelDbs - req1noteDb)))))
        isBreak = (not seenActive) or (k == 0) or (k in breakBeats)
        if isBreak:
            if seenActive and bestIdx != curIdx:
                transitions += 1
            curIdx, lastChgBeat, seenActive = bestIdx, k, True
        elif (k - lastChgBeat) >= 8 and abs(req1noteDb - float(levelDbs[curIdx])) >= effHyst and bestIdx != curIdx:
            curIdx = max(loB, min(hiB, curIdx + int(np.clip(bestIdx - curIdx, -2, 2))))
            transitions += 1
            lastChgBeat = k
        else:
            clamped = max(loB, min(hiB, curIdx))
            if clamped != curIdx:
                transitions += 1
                curIdx = clamped
        beatDyns.append(levels[curIdx])
    return beatDyns, transitions


def solveMusesoundsInverseBeatDynamics(
    notes: list[NoteEvent],
    pedals: list[PedalEvent],
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    suddenBeats: set[int],
    suddenBars: set[int],
    beatsPerBar: int,
    primaryArchetype: InstrumentArchetype = "hammered_plucked_poly",
    hysteresisDb: float = 2.8,
    printedBarDyns: list[str] | None = None,
) -> tuple[list[str], int]:
    """Sprint 2 + FIX-05 Empirical MuseSounds Inverse Transfer Solver (`<dynamics print-object="no">`)."""
    nBeats = min(len(beatSpans), len(smoothBeatRmsDb))
    if nBeats == 0:
        return [], 0
    rmsSlice = np.asarray(smoothBeatRmsDb[:nBeats], dtype=np.float64)
    if not np.all(np.isfinite(rmsSlice)):
        raise ValueError("Non-finite value in smoothBeatRmsDb")

    table = MUSESOUNDS_1NOTE_DBFS.get(primaryArchetype, MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"])
    levelDbs = np.array([table[lv] for lv in _MUSESOUNDS_DYN_ORDER], dtype=np.float64)

    nEff, hasNotes = _estimateBeatEffectivePolyphony(notes, pedals, beatSpans[:nBeats])
    activeMask = hasNotes & (nEff > 0.05)
    if not np.any(activeMask):
        return ["mf"] * nBeats, 0

    bpb = max(1, int(beatsPerBar))
    breakBeats = {b for b in suddenBeats if 0 < b < nBeats} | {m * bpb for m in suddenBars if 0 < m * bpb < nBeats}
    cuts = sorted({0, nBeats} | breakBeats)
    boostDb = 10.0 * np.log10(np.maximum(1.0, _smoothSegmentArray(nEff, cuts, sigma=1.1)))
    liveP95Db = float(np.percentile(rmsSlice[activeMask], 95))
    boostP90 = float(np.percentile(boostDb[activeMask], 90))
    maxReqOffset = float(np.percentile((rmsSlice[activeMask] - liveP95Db) - boostDb[activeMask], 96))
    defaultClimax1note = 0.45 * table["mf"] + 0.55 * table["f"]
    climaxTotalSynDb = float(
        np.clip(table["ff"] - maxReqOffset, table["mp"] + boostP90, defaultClimax1note + boostP90)
    )
    return _stepInverseBeatDynamics(
        hasNotes, rmsSlice, boostDb, breakBeats, levelDbs, climaxTotalSynDb, liveP95Db,
        hysteresisDb, beatsPerBar=bpb, printedBarDyns=printedBarDyns,
    )


def _blendAnchoredNorm(val: float, pLo: float, span: float, trust: float, absLo: float, absSpan: float) -> float:
    rel = float(np.clip((val - pLo) / span, 0.0, 1.0))
    ab = float(np.clip((val - absLo) / absSpan, 0.0, 1.0))
    return (1.0 - trust) * ab + trust * rel


def _barCombinedRank(rmsN: float, velN: float, noteCount: int, mI: int, nBars: int, maxRank: float) -> float:
    isPeak = noteCount > 0 and (mI == nBars - 1 or (mI >= 1 and rmsN < velN - 0.25))
    comb = (0.35 * rmsN + 0.65 * velN) if isPeak else (0.58 * rmsN + 0.42 * velN)
    if maxRank >= 7.0:
        return float(np.interp(comb, (0.0, 0.06, 0.50, 0.90, 1.0), (0.0, 1.0, 3.45, 6.10, maxRank)))
    return float(np.clip(comb * maxRank, 0.0, maxRank))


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
    rmsP10, rmsP95 = float(np.percentile(rmsSrc, 10)), float(np.percentile(rmsSrc, 95))
    rmsTrust, rmsSpan = float(np.clip((rmsP95 - rmsP10 - 1.5) / 3.5, 0.0, 1.0)), max(3.0, rmsP95 - rmsP10)

    activeVels = barPeakVel[:nBars][activeMask]
    velP03, velP95 = (
        (float(np.percentile(activeVels, 3)), float(np.percentile(activeVels, 95)))
        if len(activeVels) >= 4
        else (42.0, 112.0)
    )
    velTrust, velSpan = float(np.clip((velP95 - velP03 - 10.0) / 20.0, 0.0, 1.0)), max(12.0, velP95 - velP03)

    rawRanks = np.zeros(nBars, dtype=np.float64)
    for mI in range(nBars):
        rmsN = _blendAnchoredNorm(float(barRmsDb[mI]), rmsP10, rmsSpan, rmsTrust, -48.0, 36.0)
        velN = _blendAnchoredNorm(float(barPeakVel[mI]), velP03, velSpan, velTrust, 24.0, 96.0)
        rawRanks[mI] = _barCombinedRank(rmsN, velN, barNoteCounts[mI], mI, nBars, maxRank)

    tacetCuts = {m for m in range(1, nBars) if bool(activeMask[m]) != bool(activeMask[m - 1])}
    cuts = sorted({0, nBars} | {b for b in suddenBars if 0 < b < nBars} | tacetCuts)
    smoothRanks = _smoothSegmentArray(rawRanks, cuts, sigma=1.1)
    if nBars >= 2 and 1 not in suddenBars and 1 not in tacetCuts and abs(smoothRanks[0] - smoothRanks[1]) <= 1.2:
        smoothRanks[0] = smoothRanks[1] = 0.5 * (smoothRanks[0] + smoothRanks[1])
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
