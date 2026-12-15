from __future__ import annotations

import bisect
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.spectral.HotSpectralDB import HotSpectralDB, MIDI_MAX_88, MIDI_MIN_88

_MIN_NOTE_DUR_SEC = 0.020
_MAX_ONSET_SHIFT_SEC = 0.014
_POSTERIOR_MATCH_TOL_SEC = 0.055


@dataclass(frozen=True)
class T5FusionReport:
    """Telemetry from single canonical `T5` posterior fusion (`A9+A3`, `A7`, `A9+A20`)."""

    notesProcessed: int = 0
    onsetsRefined: int = 0
    meanAbsOnsetShiftMs: float = 0.0
    dualOffsetsSplit: int = 0
    hallTailsTrimmed: int = 0
    velocitiesFused: int = 0


def indexPosteriorsByPitch(
    posteriors: list[NotePosteriorRecord],
) -> dict[int, tuple[list[float], list[NotePosteriorRecord]]]:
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
    midiPitch: int,
    onsetSec: float,
    indexed: dict[int, tuple[list[float], list[NotePosteriorRecord]]],
) -> NotePosteriorRecord | None:
    entry = indexed.get(midiPitch)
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


def _estimateSubFrameRiseSec(
    fluxRow: np.ndarray,
    microSec: float,
    tOn: float,
) -> tuple[float | None, float]:
    """Locate the early-rise inflection point (35% of local peak flux) to avoid STFT peak lag."""
    nMicro = int(fluxRow.shape[0])
    if nMicro < 6:
        return None, 0.0
    mOn = max(0, min(nMicro - 1, int(round(tOn / microSec))))
    lo = max(0, mOn - 3)
    hi = min(nMicro, mOn + 4)
    win = fluxRow[lo:hi]
    if win.size == 0:
        return None, 0.0
    pkRel = int(np.argmax(win))
    pkVal = float(win[pkRel])
    if pkVal <= 1e-6:
        return None, 0.0

    # Compare against local neighborhood median so broadband floor never shifts onsets
    ctxLo = max(0, mOn - 24)
    ctxHi = min(nMicro, mOn + 24)
    ctx = fluxRow[ctxLo:ctxHi]
    posCtx = ctx[ctx > 0.0]
    medVal = float(np.median(posCtx)) if posCtx.size >= 4 else 0.0
    if medVal > 0.0 and pkVal < 1.6 * medVal:
        return None, 0.0

    # Walk backward from local peak to the 35% rising edge and linearly interpolate sub-frame time
    thresh = 0.35 * pkVal
    mPk = lo + pkRel
    mRise = mPk
    while mRise > lo and float(fluxRow[mRise - 1]) >= thresh:
        mRise -= 1
    frac = 0.0
    if mRise > 0:
        v0 = float(fluxRow[mRise - 1])
        v1 = float(fluxRow[mRise])
        if v1 > v0 + 1e-9:
            frac = float(np.clip((thresh - v0) / (v1 - v0), 0.0, 1.0)) - 1.0
    return (float(mRise) + frac) * microSec, pkVal


def refineOnsetA9A3(
    midiPitch: int,
    onsetSec: float,
    offsetSec: float,
    posterior: NotePosteriorRecord | None,
    hotDb: HotSpectralDB,
) -> float:
    """
    Entropy-gated `A9 + A3` sub-frame onset refinement:
      - Trusts Transkun's calibrated `ofValue` when boundary uncertainty is low (`hBound <= 0.35`, `pOnset >= 0.90`).
      - Refines uncertain onsets (`hBound > 0.35` or `pOnset < 0.90`) toward the `hop=256` (`5.805 ms`)
        pitch-resolved early-rise inflection point, bounded to `+-14 ms` and gated by `SNR_local` + `atkJumpDb`.
    """
    if not (MIDI_MIN_88 <= midiPitch <= MIDI_MAX_88) or posterior is None:
        return onsetSec
    uBound = float(np.clip((posterior.hBound - 0.35) / 1.15, 0.0, 1.0))
    uConf = float(np.clip((0.90 - posterior.pOnset) / 0.40, 0.0, 1.0))
    uncertainty = max(uBound, uConf)
    if uncertainty <= 0.05:
        return onsetSec

    pIdx = midiPitch - MIDI_MIN_88
    tRise, _ = _estimateSubFrameRiseSec(hotDb.pitchAttackFlux[pIdx], hotDb.microFrameDurationSec, onsetSec)
    if tRise is None:
        return onsetSec

    atkJumpDb = hotDb.pitchAttackJumpDb(midiPitch, onsetSec)
    _, _, gTonal = hotDb.pitchTonalMetrics(midiPitch, onsetSec, min(offsetSec, onsetSec + 0.08))
    if atkJumpDb < 8.0 or gTonal <= 0.0:
        return onsetSec

    shift = float(np.clip(uncertainty * 0.65 * (tRise - onsetSec), -_MAX_ONSET_SHIFT_SEC, _MAX_ONSET_SHIFT_SEC))
    if abs(shift) < 0.0015:
        return onsetSec
    newOn = max(0.0, onsetSec + shift)
    if offsetSec - newOn < _MIN_NOTE_DUR_SEC:
        return onsetSec
    return round(newOn, 4)


def _findActiveSustainEnd(onsetSec: float, offsetSec: float, sustainSpans: list[tuple[float, float]]) -> float | None:
    """Return active `CC64` sustain release time covering `[onsetSec, offsetSec]`, or None if unpedaled."""
    for s0, e0 in sustainSpans:
        if s0 > offsetSec + 0.03:
            break
        if (s0 - 0.03 <= offsetSec <= e0) or (s0 <= onsetSec <= e0 and e0 > offsetSec):
            return e0
    return None


def _estimateAcousticDecayStopSec(
    magRow: np.ndarray,
    microSec: float,
    onsetSec: float,
    startCheckSec: float,
    maxEndSec: float,
    decayRatioFloor: float = 0.05,
) -> float:
    """Track when `pitchMagH1` decays below `decayRatioFloor * attackPeak` under active sustain."""
    nMicro = int(magRow.shape[0])
    if nMicro < 4 or maxEndSec <= startCheckSec:
        return max(startCheckSec, maxEndSec)
    mOn = max(0, min(nMicro - 1, int(round(onsetSec / microSec))))
    mAtkEnd = min(nMicro, mOn + max(3, int(round(0.08 / microSec))))
    atkPeak = float(np.max(magRow[mOn:mAtkEnd])) if mAtkEnd > mOn else 0.0
    if atkPeak <= 1e-6:
        return maxEndSec
    floorVal = decayRatioFloor * atkPeak
    mStart = max(mOn + 1, min(nMicro - 1, int(round(startCheckSec / microSec))))
    mMax = max(mStart, min(nMicro, int(round(maxEndSec / microSec))))
    belowRun = 0
    for m in range(mStart, mMax):
        if float(magRow[m]) < floorVal:
            belowRun += 1
            if belowRun >= 4:
                return max(startCheckSec, float(m - 3) * microSec)
        else:
            belowRun = 0
    return maxEndSec


def _trimUnpedaledHallTail(
    magRow: np.ndarray,
    snrRow: np.ndarray,
    microSec: float,
    onsetSec: float,
    notatedOff: float,
    hallRt60Sec: float,
) -> tuple[float, bool]:
    """Trim verified dead diffuse hall overhang on unpedaled notes (`hallRt60Sec >= 0.8s`)."""
    nMicro = int(magRow.shape[0])
    if hallRt60Sec < 0.80 or (notatedOff - onsetSec) < 0.28 or nMicro < 8:
        return notatedOff, False
    mOn = max(0, min(nMicro - 1, int(round(onsetSec / microSec))))
    mOff = max(mOn + 2, min(nMicro - 1, int(round(notatedOff / microSec))))
    mAtkHi = min(nMicro, mOn + max(3, int(round(0.08 / microSec))))
    atkPeak = float(np.max(magRow[mOn:mAtkHi])) if mAtkHi > mOn else 0.0
    maxTrimFrames = int(round(min(0.20, 0.10 * hallRt60Sec) / microSec))
    minKeepFrame = mOn + max(3, int(round(0.12 / microSec)))
    if atkPeak <= 1e-5 or mOff <= minKeepFrame:
        return notatedOff, False
    mCur = mOff
    loBound = max(minKeepFrame, mOff - maxTrimFrames)
    while mCur > loBound and float(magRow[mCur]) < 0.10 * atkPeak and float(snrRow[mCur]) < 5.0:
        mCur -= 1
    if mOff - mCur >= 3:
        return max(onsetSec + _MIN_NOTE_DUR_SEC, float(mCur) * microSec), True
    return notatedOff, False


def computeDualOffsetsA7(
    midiPitch: int,
    onsetSec: float,
    offsetSec: float,
    sustainSpans: list[tuple[float, float]],
    nextSamePitchOnset: float | None,
    hotDb: HotSpectralDB,
    hallRt60Sec: float,
) -> tuple[float, float, bool]:
    """
    Compute `A7` dual `(notatedOffsetSec, acousticOffsetSec, hallTrimmed)` without corrupting pedal notation:
      - `notatedOffsetSec`: clean key-release engraved offset (never extended by `CC64` sustain pedal;
        trims verified dead diffuse hall overhang on unpedaled notes when `hallRt60Sec >= 0.8s`).
      - `acousticOffsetSec`: physical string sounding duration (extends under active `CC64` sustain up to
        `min(pedalEnd, nextSamePitchOnset, acousticDecayStop)`).
    """
    notatedOff = float(offsetSec)
    hallTrimmed = False
    pedEnd = _findActiveSustainEnd(onsetSec, notatedOff, sustainSpans)
    pIdx = max(0, min(87, int(midiPitch) - MIDI_MIN_88))
    magRow = hotDb.pitchMagH1[pIdx]
    snrRow = hotDb.pitchSnrDb[pIdx]
    microSec = hotDb.microFrameDurationSec

    if pedEnd is None:
        notatedOff, hallTrimmed = _trimUnpedaledHallTail(
            magRow, snrRow, microSec, onsetSec, notatedOff, hallRt60Sec
        )

    if nextSamePitchOnset is not None and notatedOff > nextSamePitchOnset - 0.005:
        notatedOff = max(onsetSec + _MIN_NOTE_DUR_SEC, nextSamePitchOnset - 0.005)

    acousticOff = notatedOff
    if pedEnd is not None and pedEnd > notatedOff + 0.015:
        capEnd = pedEnd
        if nextSamePitchOnset is not None:
            capEnd = min(capEnd, max(notatedOff, nextSamePitchOnset - 0.005))
        acousticOff = _estimateAcousticDecayStopSec(magRow, microSec, onsetSec, notatedOff, capEnd)
        acousticOff = max(notatedOff, min(capEnd, acousticOff))

    return round(notatedOff, 4), round(acousticOff, 4), hallTrimmed


def fuseVelocityA9A20(
    rawVelocity: float,
    acousticTarget: float,
    phiDelta: float,
    voicingDelta: float,
    posterior: NotePosteriorRecord | None,
    velMin: int = 42,
    velMax: int = 116,
) -> int:
    """
    Single canonical `T5` entropy-gated Bayesian `A9 + A20` velocity fusion:
      - Uses Transkun `"mse"` posterior expectation `velocityMean` (skipping pedals) weighted against
        `GlobalController` `A20` RMS envelope target via normalized softmax entropy `velocityEntropy in [0, 1]`.
    """
    if posterior is None or posterior.velocityMean <= 0.0:
        vRaw = float(rawVelocity)
        wA20 = 0.45
    else:
        vRaw = float(posterior.velocityMean)
        uVel = float(np.clip(posterior.velocityEntropy, 0.0, 1.0))
        wA20 = float(np.clip(0.22 + 0.30 * uVel, 0.22, 0.52))
    fused = (1.0 - wA20) * vRaw + wA20 * float(acousticTarget) + float(phiDelta) + float(voicingDelta)
    return max(velMin, min(velMax, int(round(fused))))


def _buildNextOnsetLookup(notes: list[NoteEvent]) -> dict[int, list[float]]:
    onsetsByPitch: dict[int, list[float]] = defaultdict(list)
    for n in notes:
        onsetsByPitch[n.midiPitch].append(float(n.onsetSec))
    for lst in onsetsByPitch.values():
        lst.sort()
    return onsetsByPitch


def _fuseSingleNoteT5(
    note: NoteEvent,
    rec: NotePosteriorRecord | None,
    sustainSpans: list[tuple[float, float]],
    nextSamePitchOnset: float | None,
    hotDb: HotSpectralDB,
    hallRt60Sec: float,
) -> tuple[NoteEvent, NotePosteriorRecord | None, float, bool, bool]:
    newOn = refineOnsetA9A3(note.midiPitch, float(note.onsetSec), float(note.offsetSec), rec, hotDb)
    shiftMs = abs(newOn - float(note.onsetSec)) * 1000.0
    notatedOff, acousticOff, trimmed = computeDualOffsetsA7(
        midiPitch=note.midiPitch,
        onsetSec=newOn,
        offsetSec=max(newOn + _MIN_NOTE_DUR_SEC, float(note.offsetSec)),
        sustainSpans=sustainSpans,
        nextSamePitchOnset=nextSamePitchOnset,
        hotDb=hotDb,
        hallRt60Sec=hallRt60Sec,
    )
    updatedNote = note.model_copy(
        update={
            "onsetSec": newOn,
            "offsetSec": notatedOff,
            "rawDurationSec": round(max(_MIN_NOTE_DUR_SEC, notatedOff - newOn), 4),
        }
    )
    updatedRec = (
        NotePosteriorRecord(
            midiPitch=rec.midiPitch,
            onsetSec=newOn,
            offsetSec=notatedOff,
            acousticOffsetSec=acousticOff,
            notatedOffsetSec=notatedOff,
            pOnset=rec.pOnset,
            pActive=rec.pActive,
            hBound=rec.hBound,
            s0Nat=rec.s0Nat,
            velocityMean=rec.velocityMean,
            velocityEntropy=rec.velocityEntropy,
        )
        if rec is not None
        else None
    )
    return updatedNote, updatedRec, shiftMs, (acousticOff > notatedOff + 0.015), trimmed


def applyT5OnsetAndDualOffsetFusion(
    graph: CandidateNoteGraph,
    hotDb: HotSpectralDB | None,
    stateTensor: StateTensor | None,
    hallRt60Sec: float = 0.0,
) -> tuple[CandidateNoteGraph, T5FusionReport]:
    """
    Execute `T5` sub-frame onset refinement (`A9+A3`) and `A7` dual `acousticOffsetSec`/`notatedOffsetSec`
    in a single canonical pass, updating `StateTensor.posteriors` without corrupting pedal notation.
    """
    if not graph.notes or hotDb is None or stateTensor is None or not stateTensor.posteriors:
        return graph, T5FusionReport(notesProcessed=len(graph.notes))

    indexed = indexPosteriorsByPitch(stateTensor.posteriors)
    sustainSpans = sorted(
        [(float(p.startSec), float(p.endSec)) for p in graph.pedals if p.pedalType == "sustain"],
        key=lambda x: (x[0], x[1]),
    )
    onsetsByPitch = _buildNextOnsetLookup(graph.notes)

    updatedNotes: list[NoteEvent] = []
    updatedPosteriors: list[NotePosteriorRecord] = []
    onsetsRefined = dualSplit = hallTrimmedCnt = 0
    totalShiftMs = 0.0

    for n in graph.notes:
        rec = matchPosteriorRecord(n.midiPitch, float(n.onsetSec), indexed)
        pList = onsetsByPitch[n.midiPitch]
        nxtIdx = bisect.bisect_right(pList, float(n.onsetSec) + 1e-4)
        nxtOn = pList[nxtIdx] if nxtIdx < len(pList) else None
        updNote, updRec, shiftMs, isSplit, trimmed = _fuseSingleNoteT5(
            n, rec, sustainSpans, nxtOn, hotDb, float(hallRt60Sec)
        )
        if shiftMs >= 1.5:
            onsetsRefined += 1
            totalShiftMs += shiftMs
        dualSplit += int(isSplit)
        hallTrimmedCnt += int(trimmed)
        updatedNotes.append(updNote)
        if updRec is not None:
            updatedPosteriors.append(updRec)

    updatedNotes.sort(key=lambda x: (x.onsetSec, x.instrumentId, x.voice, -x.midiPitch))
    stateTensor.posteriors = updatedPosteriors
    report = T5FusionReport(
        notesProcessed=len(updatedNotes),
        onsetsRefined=onsetsRefined,
        meanAbsOnsetShiftMs=round(totalShiftMs / max(1, onsetsRefined), 2) if onsetsRefined else 0.0,
        dualOffsetsSplit=dualSplit,
        hallTailsTrimmed=hallTrimmedCnt,
    )
    if "t5Fusion" not in stateTensor.slots:
        stateTensor.commitSlot("t5Fusion", "PosteriorAttributeFuser", report)
    return graph.model_copy(update={"notes": updatedNotes}), report
