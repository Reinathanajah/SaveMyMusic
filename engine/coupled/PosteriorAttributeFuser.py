from __future__ import annotations

import bisect
import heapq
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor, T5FusionSummary, normalizeCalibratedS0
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.spectral.DamperOffsetRefiner import refineUnpedaledOffsetA7
from engine.spectral.HotSpectralDB import HotSpectralDB, MIDI_MAX_88, MIDI_MIN_88

_MIN_NOTE_DUR_SEC = 0.020
_MAX_ONSET_SHIFT_SEC = 0.011
_POSTERIOR_MATCH_TOL_SEC = 0.055


@dataclass(frozen=True)
class T5FusionReport:
    notesProcessed: int = 0
    onsetsRefined: int = 0
    meanAbsOnsetShiftMs: float = 0.0
    dualOffsetsSplit: int = 0
    hallTailsTrimmed: int = 0
    acousticOffsetsSec: tuple[float, ...] = ()


def indexPosteriorsByPitch(posteriors: list[NotePosteriorRecord]) -> dict[int, tuple[list[float], list[NotePosteriorRecord]]]:
    buckets: dict[int, list[NotePosteriorRecord]] = defaultdict(list)
    for rec in posteriors:
        if MIDI_MIN_88 <= rec.midiPitch <= MIDI_MAX_88:
            buckets[rec.midiPitch].append(rec)
    indexed: dict[int, tuple[list[float], list[NotePosteriorRecord]]] = {}
    for p, recs in buckets.items():
        recs.sort(key=lambda r: r.onsetSec)
        indexed[p] = ([r.onsetSec for r in recs], recs)
    return indexed


def matchPosteriorRecord(
    midiPitch: int, onsetSec: float, indexed: dict[int, tuple[list[float], list[NotePosteriorRecord]]],
) -> NotePosteriorRecord | None:
    entry = indexed.get(midiPitch) if math.isfinite(onsetSec) else None
    if entry is None:
        return None
    starts, recs = entry
    pos = bisect.bisect_left(starts, onsetSec)
    bestRec: NotePosteriorRecord | None = None
    bestDt = _POSTERIOR_MATCH_TOL_SEC
    for idx in (pos - 1, pos):
        if 0 <= idx < len(recs):
            dt = abs(recs[idx].onsetSec - onsetSec)
            if dt <= bestDt:
                bestDt = dt
                bestRec = recs[idx]
    return bestRec


def _estimateSubFrameRiseSec(fluxRow: np.ndarray, microSec: float, tOn: float) -> float | None:
    nMicro = int(fluxRow.shape[0])
    if nMicro < 6 or not (math.isfinite(microSec) and microSec > 0.0 and math.isfinite(tOn) and 0.0 <= tOn < nMicro * microSec):
        return None
    mOn = max(0, min(nMicro - 1, int(round(tOn / microSec))))
    lo = max(0, mOn - 3)
    hi = min(nMicro, mOn + 4)
    win = fluxRow[lo:hi]
    if win.size == 0 or not bool(np.all(np.isfinite(win))):
        return None
    pkRel = int(np.argmax(win))
    pkVal = float(win[pkRel])
    if pkVal <= 1e-6:
        return None
    mPk = lo + pkRel
    bg = np.concatenate((fluxRow[max(0, mOn - 24) : max(0, mPk - 6)], fluxRow[min(nMicro, mPk + 7) : min(nMicro, mOn + 24)]))
    posBg = bg[np.isfinite(bg) & (bg > 0.0)]
    if posBg.size >= 4 and pkVal < 1.6 * float(np.median(posBg)):
        return None
    delta = 0.0
    if lo < mPk < hi - 1:
        vL = float(fluxRow[mPk - 1])
        vR = float(fluxRow[mPk + 1])
        denom = vL - 2.0 * pkVal + vR
        if math.isfinite(denom) and denom < -1e-9:
            delta = float(np.clip(0.5 * (vL - vR) / denom, -0.5, 0.5))
    return max(0.0, (float(mPk) + delta) * microSec)


def refineOnsetA9A3(
    midiPitch: int, onsetSec: float, offsetSec: float, posterior: NotePosteriorRecord | None,
    hotDb: HotSpectralDB, archetype: str = "hammered_plucked_poly",
) -> float:
    if not (math.isfinite(float(onsetSec)) and math.isfinite(float(offsetSec))):
        raise ValueError(f"Non-finite onsetSec/offsetSec: ({onsetSec}, {offsetSec})")
    if posterior is None or not (MIDI_MIN_88 <= midiPitch <= MIDI_MAX_88):
        return onsetSec
    if not (math.isfinite(float(posterior.hBound)) and math.isfinite(float(posterior.pOnset))):
        return onsetSec
    uncertainty = max(float(np.clip((posterior.hBound - 0.35) / 1.15, 0.0, 1.0)), float(np.clip((0.90 - posterior.pOnset) / 0.40, 0.0, 1.0)))
    if uncertainty <= 0.05:
        return onsetSec
    tRise = _estimateSubFrameRiseSec(hotDb.pitchAttackFlux[midiPitch - MIDI_MIN_88], hotDb.microFrameDurationSec, onsetSec)
    if tRise is None:
        return onsetSec
    atkJumpDb = float(hotDb.pitchAttackJumpDb(midiPitch, onsetSec))
    _, _, gTonal = hotDb.pitchTonalMetrics(midiPitch, onsetSec, min(offsetSec, onsetSec + 0.08), archetype=archetype)
    if atkJumpDb < 8.0 or gTonal <= 0.0:
        return onsetSec
    shift = float(np.clip(uncertainty * 0.65 * (tRise - onsetSec), -_MAX_ONSET_SHIFT_SEC, _MAX_ONSET_SHIFT_SEC))
    if abs(shift) < 0.0015:
        return onsetSec
    newOn = max(0.0, onsetSec + shift)
    return round(newOn, 4) if (offsetSec - newOn >= _MIN_NOTE_DUR_SEC) else onsetSec


def _mergeSustainSpans(sustainSpans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for s0, e0 in sorted((float(a), float(b)) for a, b in sustainSpans if math.isfinite(a) and math.isfinite(b) and b > a):
        if merged and s0 <= merged[-1][1] + 1e-6:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e0))
        else:
            merged.append((s0, e0))
    return merged


def _trimUnpedaledHallTail(
    magRow: np.ndarray, snrRow: np.ndarray, microSec: float, onsetSec: float, notatedOff: float,
    hallRt60Sec: float, midiPitch: int, globalNoiseFloor: float = 0.0,
) -> tuple[float, bool]:
    nMicro = int(magRow.shape[0])
    if nMicro < 8 or hallRt60Sec < 0.80 or (notatedOff - onsetSec) < 0.28 or notatedOff > (nMicro - 1) * microSec:
        return notatedOff, False
    mOn = max(0, min(nMicro - 1, int(round(onsetSec / microSec))))
    mOff = max(mOn + 2, min(nMicro - 1, int(round(notatedOff / microSec))))
    atkWin = magRow[mOn : min(nMicro, mOn + max(3, int(round(0.08 / microSec))))]
    finAtk = atkWin[np.isfinite(atkWin)]
    atkPeak = float(np.max(finAtk)) if finAtk.size > 0 else 0.0
    minKeep = mOn + max(3, int(round(0.12 / microSec)))
    if atkPeak <= max(1e-5, globalNoiseFloor) or mOff <= minKeep:
        return notatedOff, False
    loBound = max(minKeep, mOff - int(round(min(0.20, 0.10 * hallRt60Sec) / microSec)))
    magFloor = max((0.03 if midiPitch >= 72 else 0.10) * atkPeak, globalNoiseFloor)
    snrThresh = 3.0 if midiPitch >= 72 else 5.0
    mSeg = magRow[loBound + 1 : mOff + 1]
    sSeg = snrRow[loBound + 1 : mOff + 1]
    revDead = ((~np.isfinite(mSeg)) | (~np.isfinite(sSeg)) | ((mSeg < magFloor) & (sSeg < snrThresh)))[::-1]
    trimFrames = int(revDead.size) if bool(np.all(revDead)) else int(np.argmin(revDead))
    if trimFrames >= 3:
        return max(onsetSec + _MIN_NOTE_DUR_SEC, float(mOff - trimFrames) * microSec), True
    return notatedOff, False


def computeDualOffsetsA7(
    midiPitch: int, onsetSec: float, offsetSec: float, sustainSpans: list[tuple[float, float]],
    nextSamePitchOnset: float | None, hotDb: HotSpectralDB, hallRt60Sec: float,
    activePitches: set[int] | None = None, alreadyMerged: bool = False,
) -> tuple[float, float, bool]:
    notatedOff = float(offsetSec)
    hallTrimmed = False
    spans = sustainSpans if alreadyMerged else _mergeSustainSpans(sustainSpans)
    tol = 0.025 if (notatedOff - onsetSec) >= 0.15 else 0.0
    pedEnd = next((e0 for s0, e0 in spans if s0 <= notatedOff + tol and notatedOff < e0), None)
    in88 = MIDI_MIN_88 <= int(midiPitch) <= MIDI_MAX_88
    microSec = float(hotDb.microFrameDurationSec)
    globalNoiseFloor = max(0.0, 0.005 * float(getattr(hotDb, "_globalH1P95", 0.0)))
    magRow = hotDb.pitchMagH1[int(midiPitch) - MIDI_MIN_88] if in88 else None

    if in88 and pedEnd is None and magRow is not None:
        notatedOff, hallTrimmed = _trimUnpedaledHallTail(
            magRow, hotDb.pitchSnrDb[int(midiPitch) - MIDI_MIN_88], microSec, onsetSec, notatedOff, hallRt60Sec, int(midiPitch), globalNoiseFloor,
        )
        notatedOff, hallTrimmed = refineUnpedaledOffsetA7(int(midiPitch), onsetSec, notatedOff, hallTrimmed, hotDb, hallRt60Sec, activePitches=activePitches)

    if nextSamePitchOnset is not None and math.isfinite(nextSamePitchOnset) and nextSamePitchOnset > onsetSec and notatedOff > nextSamePitchOnset - 0.005:
        notatedOff = max(onsetSec + 1e-4, min(nextSamePitchOnset, max(onsetSec + _MIN_NOTE_DUR_SEC, nextSamePitchOnset - 0.005)))

    acousticOff = notatedOff
    if pedEnd is not None and pedEnd > notatedOff + 0.015:
        capEnd = min(pedEnd, max(notatedOff, nextSamePitchOnset - 0.005)) if (nextSamePitchOnset is not None and math.isfinite(nextSamePitchOnset)) else pedEnd
        if in88 and magRow is not None:
            mOn = max(0, min(len(magRow) - 1, int(round(onsetSec / microSec))))
            atkPeak = float(np.max(magRow[mOn : min(len(magRow), mOn + max(3, int(round(0.08 / microSec))))]))
            floorVal = max(0.05 * atkPeak, globalNoiseFloor)
            mStart = max(mOn + 1, min(len(magRow) - 1, int(round(notatedOff / microSec))))
            seg = magRow[mStart : max(mStart, min(len(magRow), int(round(capEnd / microSec))))]
            if seg.size >= 4 and atkPeak > max(1e-6, globalNoiseFloor):
                hits = np.flatnonzero(np.convolve((seg < floorVal).astype(np.int8), np.ones(4, dtype=np.int8), mode="valid") == 4)
                acousticOff = max(notatedOff, min(capEnd, float(mStart + int(hits[0])) * microSec)) if hits.size > 0 else max(notatedOff, capEnd)
            else:
                acousticOff = max(notatedOff, capEnd)
        else:
            acousticOff = max(notatedOff, capEnd)
    return round(notatedOff, 4), round(acousticOff, 4), hallTrimmed


def fuseVelocityA9A20(
    rawVelocity: float,
    acousticTarget: float,
    voicingDelta: float,
    posterior: NotePosteriorRecord | None,
    velMin: int = 28,
    velMax: int = 122,
) -> int:
    if not all(math.isfinite(float(v)) for v in (rawVelocity, acousticTarget, voicingDelta)):
        raise ValueError("Non-finite velocity fusion input")
    if posterior is None or posterior.velocityMean <= 0.0:
        vRaw = float(rawVelocity)
        wA20 = 0.45
    else:
        vRaw = float(posterior.velocityMean)
        wA20 = float(np.clip(0.22 + 0.34 * float(np.clip(posterior.velocityEntropy, 0.0, 1.0)), 0.22, 0.56))
    blended = (1.0 - wA20) * vRaw + wA20 * float(acousticTarget) + float(voicingDelta)
    return max(velMin, min(velMax, int(round(blended))))


def applyT5OnsetAndDualOffsetFusion(
    graph: CandidateNoteGraph, hotDb: HotSpectralDB | None, stateTensor: StateTensor | None, hallRt60Sec: float = 0.0,
) -> tuple[CandidateNoteGraph, T5FusionReport]:
    if not graph.notes or hotDb is None or stateTensor is None or not stateTensor.posteriors:
        return graph, T5FusionReport(notesProcessed=len(graph.notes))

    origPosteriors = list(stateTensor.posteriors)
    buckets: dict[int, list[tuple[int, NotePosteriorRecord]]] = defaultdict(list)
    for idx, rec in enumerate(origPosteriors):
        if MIDI_MIN_88 <= rec.midiPitch <= MIDI_MAX_88 and math.isfinite(rec.onsetSec):
            buckets[rec.midiPitch].append((idx, rec))
    indexed: dict[int, tuple[list[float], list[tuple[int, NotePosteriorRecord]]]] = {}
    for p, pairs in buckets.items():
        sortedPairs = sorted(pairs, key=lambda x: (x[1].onsetSec, x[0]))
        indexed[p] = ([item[1].onsetSec for item in sortedPairs], sortedPairs)
    usedIds: set[int] = set()
    archetype = str(getattr(stateTensor, "primaryArchetype", "hammered_plucked_poly") or "hammered_plucked_poly")

    entries: list[tuple[NoteEvent, int | None, NotePosteriorRecord | None, float, float]] = []
    for n in graph.notes:
        recIdx: int | None = None
        rec: NotePosteriorRecord | None = None
        entry = indexed.get(n.midiPitch)
        if entry is not None:
            starts, pairs = entry
            pos = bisect.bisect_left(starts, float(n.onsetSec))
            bestDt = _POSTERIOR_MATCH_TOL_SEC
            for k in range(max(0, pos - 2), min(len(pairs), pos + 3)):
                oid, r = pairs[k]
                dt = abs(r.onsetSec - float(n.onsetSec))
                if oid not in usedIds and dt <= bestDt:
                    bestDt = dt
                    recIdx = oid
                    rec = r
            if recIdx is not None:
                usedIds.add(recIdx)
        newOn = refineOnsetA9A3(n.midiPitch, float(n.onsetSec), float(n.offsetSec), rec, hotDb, archetype=archetype)
        entries.append((n, recIdx, rec, newOn, abs(newOn - float(n.onsetSec)) * 1000.0))

    onsetsByKey: dict[tuple[str, int], list[float]] = defaultdict(list)
    for n, _, _, newOn, _ in entries:
        onsetsByKey[(n.instrumentId, n.midiPitch)].append(newOn)
    for lst in onsetsByKey.values():
        lst.sort()

    activeSets: list[set[int]] = [set() for _ in range(len(entries))]
    heap: list[tuple[float, int, int]] = []
    for idx in sorted(range(len(entries)), key=lambda i: (entries[i][3], float(entries[i][0].offsetSec))):
        n, _, _, newOn, _ = entries[idx]
        p = int(n.midiPitch)
        while heap and heap[0][0] <= newOn:
            heapq.heappop(heap)
        for _, oIdx, oPitch in heap:
            if oPitch != p:
                activeSets[idx].add(oPitch)
                activeSets[oIdx].add(p)
        heapq.heappush(heap, (max(newOn + _MIN_NOTE_DUR_SEC, float(n.offsetSec)), idx, p))

    sustainSpans = _mergeSustainSpans([(float(p.startSec), float(p.endSec)) for p in graph.pedals if p.pedalType == "sustain"])
    s0Temp = float(getattr(stateTensor, "s0Temperature", 1.0))
    s0Bias = float(getattr(stateTensor, "s0Bias", 0.0))
    pairsOut: list[tuple[NoteEvent, float]] = []
    fusedRawByIdx: dict[int, NotePosteriorRecord] = {}
    onsetsRefined = 0
    dualSplit = 0
    hallTrimmedCnt = 0
    totalShiftMs = 0.0

    for idxE, (n, recIdx, rec, newOn, shiftMs) in enumerate(entries):
        pList = onsetsByKey[(n.instrumentId, n.midiPitch)]
        nxtIdx = bisect.bisect_right(pList, newOn + 1e-4)
        nxtOn = pList[nxtIdx] if nxtIdx < len(pList) else None
        baseOff = float(n.offsetSec) if float(n.offsetSec) > newOn + 1e-4 else (newOn + _MIN_NOTE_DUR_SEC)
        notatedOff, acousticOff, trimmed = computeDualOffsetsA7(
            n.midiPitch, newOn, baseOff, sustainSpans, nxtOn, hotDb, float(hallRt60Sec), activePitches=activeSets[idxE], alreadyMerged=True,
        )
        rawDur = n.rawDurationSec if n.rawDurationSec is not None else max(1e-6, round(notatedOff - newOn, 6))
        updNote = n.model_copy(update={"onsetSec": newOn, "offsetSec": notatedOff, "rawDurationSec": rawDur})
        if shiftMs >= 0.05:
            onsetsRefined += 1
            totalShiftMs += shiftMs
        dualSplit += int(acousticOff > notatedOff + 0.015)
        hallTrimmedCnt += int(trimmed)
        pairsOut.append((updNote, acousticOff))
        if recIdx is not None and rec is not None:
            s0Cal = normalizeCalibratedS0(rec.s0Nat, s0Temperature=s0Temp, s0Bias=s0Bias)
            fusedRawByIdx[recIdx] = NotePosteriorRecord(
                midiPitch=rec.midiPitch, onsetSec=newOn, offsetSec=notatedOff, acousticOffsetSec=acousticOff,
                notatedOffsetSec=notatedOff, pOnset=rec.pOnset, pActive=rec.pActive, hBound=rec.hBound,
                s0Nat=rec.s0Nat, velocityMean=rec.velocityMean, velocityEntropy=rec.velocityEntropy, s0Cal=s0Cal,
            )

    pairsOut.sort(key=lambda pair: (pair[0].onsetSec, pair[0].instrumentId, pair[0].voice, -pair[0].midiPitch))
    updatedNotes = [pair[0] for pair in pairsOut]
    acousticOffsets = tuple(pair[1] for pair in pairsOut)
    stateTensor.posteriors = sorted((fusedRawByIdx.get(idx, r) for idx, r in enumerate(origPosteriors)), key=lambda r: (r.onsetSec, r.midiPitch, r.offsetSec))
    report = T5FusionReport(
        notesProcessed=len(updatedNotes), onsetsRefined=onsetsRefined,
        meanAbsOnsetShiftMs=round(totalShiftMs / max(1, onsetsRefined), 2) if onsetsRefined else 0.0,
        dualOffsetsSplit=dualSplit, hallTailsTrimmed=hallTrimmedCnt, acousticOffsetsSec=acousticOffsets,
    )
    stateTensor.t5Fusion = T5FusionSummary(
        applied=True, soloPianoMode=True, notesProcessed=report.notesProcessed, onsetsRefined=report.onsetsRefined,
        meanAbsOnsetShiftMs=report.meanAbsOnsetShiftMs, dualOffsetsSplit=report.dualOffsetsSplit,
        hallTailsTrimmed=report.hallTailsTrimmed, acousticOffsetsSec=acousticOffsets,
    )
    return graph.model_copy(update={"notes": updatedNotes}), report
