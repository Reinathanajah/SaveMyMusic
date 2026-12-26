from __future__ import annotations

import bisect
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor, normalizeCalibratedS0
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.spectral.DamperOffsetRefiner import refineUnpedaledOffsetA7
from engine.spectral.HotSpectralDB import HotSpectralDB, MIDI_MAX_88, MIDI_MIN_88

_MIN_NOTE_DUR_SEC = 0.020
_MAX_ONSET_SHIFT_SEC = 0.011  # < UrtextArbitrator.MAX_DT_ON_SEC (0.012 s) to prevent split-key immunization
_POSTERIOR_MATCH_TOL_SEC = 0.055
_VEL_MIN_DEFAULT = 28
_VEL_MAX_DEFAULT = 122


@dataclass(frozen=True)
class T5FusionReport:
    """Telemetry and SSA payload from single canonical `T5` posterior fusion (`A9+A3`, `A7`, `A9+A20`)."""

    notesProcessed: int = 0
    onsetsRefined: int = 0
    meanAbsOnsetShiftMs: float = 0.0
    dualOffsetsSplit: int = 0
    hallTailsTrimmed: int = 0
    velocitiesFused: int = 0
    fusedPosteriors: tuple[NotePosteriorRecord, ...] = ()
    acousticOffsetsSec: tuple[float, ...] = ()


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
                bestDt, bestRec = dt, recs[idx]
    return bestRec


def _indexPosteriorsWithIds(
    posteriors: list[NotePosteriorRecord],
) -> dict[int, tuple[list[float], list[tuple[int, NotePosteriorRecord]]]]:
    buckets: dict[int, list[tuple[int, NotePosteriorRecord]]] = defaultdict(list)
    for origIdx, rec in enumerate(posteriors):
        if MIDI_MIN_88 <= rec.midiPitch <= MIDI_MAX_88 and math.isfinite(rec.onsetSec):
            buckets[rec.midiPitch].append((origIdx, rec))
    indexed: dict[int, tuple[list[float], list[tuple[int, NotePosteriorRecord]]]] = {}
    for p, pairs in buckets.items():
        pairs.sort(key=lambda item: (item[1].onsetSec, item[0]))
        indexed[p] = ([item[1].onsetSec for item in pairs], pairs)
    return indexed


def _matchPosteriorUnique(
    midiPitch: int,
    onsetSec: float,
    indexed: dict[int, tuple[list[float], list[tuple[int, NotePosteriorRecord]]]],
    usedIds: set[int],
) -> tuple[int | None, NotePosteriorRecord | None]:
    """1-to-1 nearest posterior match within tolerance, preventing multi-note aliasing."""
    entry = indexed.get(midiPitch) if math.isfinite(onsetSec) else None
    if entry is None:
        return None, None
    starts, pairs = entry
    pos = bisect.bisect_left(starts, onsetSec)
    bestPair: tuple[int, NotePosteriorRecord] | None = None
    bestDt = _POSTERIOR_MATCH_TOL_SEC
    for idx in range(max(0, pos - 2), min(len(pairs), pos + 3)):
        origIdx, rec = pairs[idx]
        if origIdx not in usedIds:
            dt = abs(rec.onsetSec - onsetSec)
            if dt <= bestDt:
                bestDt, bestPair = dt, (origIdx, rec)
    if bestPair is None:
        return None, None
    usedIds.add(bestPair[0])
    return bestPair


def _parabolicPeakOffset(fluxRow: np.ndarray, mPk: int, lo: int, hi: int, pkVal: float) -> float:
    if not (lo < mPk < hi - 1):
        return 0.0
    vL, vR = float(fluxRow[mPk - 1]), float(fluxRow[mPk + 1])
    denom = vL - 2.0 * pkVal + vR
    if math.isfinite(denom) and denom < -1e-9:
        return float(np.clip(0.5 * (vL - vR) / denom, -0.5, 0.5))
    return 0.0


def _estimateSubFrameRiseSec(
    fluxRow: np.ndarray,
    microSec: float,
    tOn: float,
) -> tuple[float | None, float]:
    """Locate sub-frame attack peak for symmetric `center=True` STFT flux with attack-excluded context median."""
    nMicro = int(fluxRow.shape[0])
    validArgs = nMicro >= 6 and math.isfinite(microSec) and microSec > 0.0 and math.isfinite(tOn) and 0.0 <= tOn < nMicro * microSec
    if not validArgs:
        return None, 0.0
    mOn = max(0, min(nMicro - 1, int(round(tOn / microSec))))
    lo, hi = max(0, mOn - 3), min(nMicro, mOn + 4)
    win = fluxRow[lo:hi]
    if win.size == 0 or not bool(np.all(np.isfinite(win))):
        return None, 0.0
    pkRel = int(np.argmax(win))
    pkVal = float(win[pkRel])
    if pkVal <= 1e-6:
        return None, 0.0
    mPk = lo + pkRel

    ctxLo, ctxHi = max(0, mOn - 24), min(nMicro, mOn + 24)
    exclLo, exclHi = max(ctxLo, mPk - 6), min(ctxHi, mPk + 7)
    bg = np.concatenate((fluxRow[ctxLo:exclLo], fluxRow[exclHi:ctxHi]))
    posBg = bg[np.isfinite(bg) & (bg > 0.0)]
    medVal = float(np.median(posBg)) if posBg.size >= 4 else 0.0
    if medVal > 0.0 and pkVal < 1.6 * medVal:
        return None, 0.0

    delta = _parabolicPeakOffset(fluxRow, mPk, lo, hi, pkVal)
    return max(0.0, (float(mPk) + delta) * microSec), pkVal


def _posteriorUncertainty(posterior: NotePosteriorRecord | None) -> float:
    if posterior is None:
        return 0.0
    if not (math.isfinite(posterior.hBound) and math.isfinite(posterior.pOnset)):
        return 0.0
    uBound = float(np.clip((posterior.hBound - 0.35) / 1.15, 0.0, 1.0))
    uConf = float(np.clip((0.90 - posterior.pOnset) / 0.40, 0.0, 1.0))
    return max(uBound, uConf)


def refineOnsetA9A3(
    midiPitch: int,
    onsetSec: float,
    offsetSec: float,
    posterior: NotePosteriorRecord | None,
    hotDb: HotSpectralDB,
    archetype: str = "hammered_plucked_poly",
) -> float:
    """
    Entropy-gated `A9 + A3` sub-frame onset refinement:
      - Trusts Transkun's calibrated `ofValue` when boundary uncertainty is low (`hBound <= 0.35`, `pOnset >= 0.90`).
      - Refines uncertain onsets toward the `hop=256` (`5.805 ms`) pitch-resolved `center=True` flux peak,
        bounded to `+-11 ms` and gated by local SNR + `atkJumpDb`.
    """
    if not (math.isfinite(onsetSec) and math.isfinite(offsetSec)):
        raise ValueError(f"Non-finite note bounds in refineOnsetA9A3: onsetSec={onsetSec}, offsetSec={offsetSec}")
    uncertainty = _posteriorUncertainty(posterior) if (MIDI_MIN_88 <= midiPitch <= MIDI_MAX_88) else 0.0
    if uncertainty <= 0.05:
        return onsetSec

    tRise, _ = _estimateSubFrameRiseSec(hotDb.pitchAttackFlux[midiPitch - MIDI_MIN_88], hotDb.microFrameDurationSec, onsetSec)
    if tRise is None or not math.isfinite(tRise):
        return onsetSec

    atkJumpDb = float(hotDb.pitchAttackJumpDb(midiPitch, onsetSec))
    _, _, gTonal = hotDb.pitchTonalMetrics(midiPitch, onsetSec, min(offsetSec, onsetSec + 0.08), archetype=archetype)
    if not (math.isfinite(atkJumpDb) and math.isfinite(gTonal)) or atkJumpDb < 8.0 or gTonal <= 0.0:
        return onsetSec

    shift = float(np.clip(uncertainty * 0.65 * (tRise - onsetSec), -_MAX_ONSET_SHIFT_SEC, _MAX_ONSET_SHIFT_SEC))
    if not math.isfinite(shift) or abs(shift) < 0.0015:
        return onsetSec
    newOn = max(0.0, onsetSec + shift)
    return round(newOn, 4) if (offsetSec - newOn >= _MIN_NOTE_DUR_SEC) else onsetSec


def _mergeSustainSpans(sustainSpans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sort and coalesce overlapping/touching finite `CC64` sustain spans."""
    valid = [
        (float(s0), float(e0))
        for s0, e0 in sustainSpans
        if math.isfinite(s0) and math.isfinite(e0) and e0 > s0
    ]
    valid.sort()
    merged: list[tuple[float, float]] = []
    for s0, e0 in valid:
        if merged and s0 <= merged[-1][1] + 1e-6:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e0))
        else:
            merged.append((s0, e0))
    return merged


def _findActiveSustainEnd(onsetSec: float, offsetSec: float, sustainSpans: list[tuple[float, float]]) -> float | None:
    if not (math.isfinite(onsetSec) and math.isfinite(offsetSec)):
        return None
    tol = 0.025 if (offsetSec - onsetSec) >= 0.15 else 0.0
    for s0, e0 in _mergeSustainSpans(sustainSpans):
        if s0 > offsetSec + tol:
            break
        if s0 <= offsetSec + tol and offsetSec < e0:
            return e0
    return None


def _estimateAcousticDecayStopSec(
    magRow: np.ndarray,
    microSec: float,
    onsetSec: float,
    startCheckSec: float,
    maxEndSec: float,
    decayRatioFloor: float = 0.05,
    globalNoiseFloor: float = 0.0,
) -> float:
    """Track when `pitchMagH1` decays below `decayRatioFloor * attackPeak` under active sustain."""
    nMicro = int(magRow.shape[0])
    if (
        nMicro < 4 or not (math.isfinite(microSec) and microSec > 0.0)
        or not math.isfinite(onsetSec) or onsetSec < 0.0 or onsetSec >= nMicro * microSec
        or maxEndSec <= startCheckSec
    ):
        return startCheckSec
    mOn = max(0, min(nMicro - 1, int(round(onsetSec / microSec))))
    mAtkEnd = min(nMicro, mOn + max(3, int(round(0.08 / microSec))))
    atkSlice = magRow[mOn:mAtkEnd]
    finiteAtk = atkSlice[np.isfinite(atkSlice)]
    atkPeak = float(np.max(finiteAtk)) if finiteAtk.size > 0 else 0.0
    if atkPeak <= max(1e-6, globalNoiseFloor):
        return startCheckSec

    floorVal = max(decayRatioFloor * atkPeak, globalNoiseFloor)
    mStart = max(mOn + 1, min(nMicro - 1, int(round(startCheckSec / microSec))))
    mMax = max(mStart, min(nMicro, int(round(maxEndSec / microSec))))
    seg = magRow[mStart:mMax]
    if seg.size < 4:
        return maxEndSec
    below = (~np.isfinite(seg)) | (seg < floorVal)
    run4 = np.convolve(below.astype(np.int8), np.ones(4, dtype=np.int8), mode="valid")
    hits = np.flatnonzero(run4 == 4)
    return max(startCheckSec, float(mStart + int(hits[0])) * microSec) if hits.size > 0 else maxEndSec


def _isHallTrimEligible(
    nMicro: int,
    microSec: float,
    onsetSec: float,
    notatedOff: float,
    hallRt60Sec: float,
) -> bool:
    if nMicro < 8 or not (math.isfinite(microSec) and microSec > 0.0):
        return False
    if not (math.isfinite(onsetSec) and math.isfinite(notatedOff) and math.isfinite(hallRt60Sec)):
        return False
    if onsetSec < 0.0 or onsetSec >= nMicro * microSec or notatedOff > (nMicro - 1) * microSec:
        return False
    return hallRt60Sec >= 0.80 and (notatedOff - onsetSec) >= 0.28


def _trimUnpedaledHallTail(
    magRow: np.ndarray,
    snrRow: np.ndarray,
    microSec: float,
    onsetSec: float,
    notatedOff: float,
    hallRt60Sec: float,
    midiPitch: int = 60,
    globalNoiseFloor: float = 0.0,
) -> tuple[float, bool]:
    """Trim verified dead diffuse hall overhang on unpedaled notes (`hallRt60Sec >= 0.8s`), protecting sustained treble."""
    nMicro = int(magRow.shape[0])
    if not _isHallTrimEligible(nMicro, microSec, onsetSec, notatedOff, hallRt60Sec):
        return notatedOff, False
    mOn = max(0, min(nMicro - 1, int(round(onsetSec / microSec))))
    mOff = max(mOn + 2, min(nMicro - 1, int(round(notatedOff / microSec))))
    mAtkHi = min(nMicro, mOn + max(3, int(round(0.08 / microSec))))
    finiteAtk = magRow[mOn:mAtkHi][np.isfinite(magRow[mOn:mAtkHi])]
    atkPeak = float(np.max(finiteAtk)) if finiteAtk.size > 0 else 0.0
    maxTrimFrames = int(round(min(0.20, 0.10 * hallRt60Sec) / microSec))
    minKeepFrame = mOn + max(3, int(round(0.12 / microSec)))
    if atkPeak <= max(1e-5, globalNoiseFloor) or mOff <= minKeepFrame:
        return notatedOff, False

    loBound = max(minKeepFrame, mOff - maxTrimFrames)
    magFloor = max((0.03 if midiPitch >= 72 else 0.10) * atkPeak, globalNoiseFloor)
    snrThresh = 3.0 if midiPitch >= 72 else 5.0
    mSeg, sSeg = magRow[loBound + 1 : mOff + 1], snrRow[loBound + 1 : mOff + 1]
    dead = (~np.isfinite(mSeg)) | (~np.isfinite(sSeg)) | ((mSeg < magFloor) & (sSeg < snrThresh))
    revDead = dead[::-1]
    trimFrames = int(revDead.size) if bool(np.all(revDead)) else int(np.argmin(revDead))
    if trimFrames >= 3:
        return max(onsetSec + _MIN_NOTE_DUR_SEC, float(mOff - trimFrames) * microSec), True
    return notatedOff, False


def _capNotatedByNextOnset(onsetSec: float, notatedOff: float, nextSamePitchOnset: float | None) -> float:
    if nextSamePitchOnset is None or not math.isfinite(nextSamePitchOnset) or nextSamePitchOnset <= onsetSec:
        return notatedOff
    if notatedOff <= nextSamePitchOnset - 0.005:
        return notatedOff
    capped = max(onsetSec + _MIN_NOTE_DUR_SEC, nextSamePitchOnset - 0.005)
    return max(onsetSec + 1e-4, min(nextSamePitchOnset, capped))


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
      - `notatedOffsetSec`: clean key-release engraved offset (never extended by `CC64` sustain pedal).
      - `acousticOffsetSec`: physical string sounding duration under active `CC64` sustain.
    """
    if not (math.isfinite(onsetSec) and math.isfinite(offsetSec) and math.isfinite(hallRt60Sec)):
        raise ValueError(
            f"Non-finite inputs in computeDualOffsetsA7: onset={onsetSec}, offset={offsetSec}, rt60={hallRt60Sec}"
        )
    notatedOff = float(offsetSec)
    hallTrimmed = False
    pedEnd = _findActiveSustainEnd(onsetSec, notatedOff, sustainSpans)
    in88 = MIDI_MIN_88 <= int(midiPitch) <= MIDI_MAX_88
    microSec = float(hotDb.microFrameDurationSec)
    globalNoiseFloor = max(0.0, 0.005 * float(getattr(hotDb, "_globalH1P95", 0.0)))
    magRow = hotDb.pitchMagH1[int(midiPitch) - MIDI_MIN_88] if in88 else None

    if in88 and pedEnd is None and magRow is not None:
        snrRow = hotDb.pitchSnrDb[int(midiPitch) - MIDI_MIN_88]
        notatedOff, hallTrimmed = _trimUnpedaledHallTail(
            magRow, snrRow, microSec, onsetSec, notatedOff, hallRt60Sec,
            midiPitch=int(midiPitch), globalNoiseFloor=globalNoiseFloor,
        )
        notatedOff, hallTrimmed = refineUnpedaledOffsetA7(
            int(midiPitch), onsetSec, notatedOff, hallTrimmed, hotDb, hallRt60Sec,
        )

    notatedOff = _capNotatedByNextOnset(onsetSec, notatedOff, nextSamePitchOnset)
    acousticOff = notatedOff
    if pedEnd is not None and pedEnd > notatedOff + 0.015:
        capEnd = pedEnd
        if nextSamePitchOnset is not None and math.isfinite(nextSamePitchOnset):
            capEnd = min(capEnd, max(notatedOff, nextSamePitchOnset - 0.005))
        if in88 and magRow is not None:
            decayStop = _estimateAcousticDecayStopSec(
                magRow, microSec, onsetSec, notatedOff, capEnd, globalNoiseFloor=globalNoiseFloor
            )
            acousticOff = max(notatedOff, min(capEnd, decayStop))
        else:
            acousticOff = max(notatedOff, capEnd)

    return round(notatedOff, 4), round(acousticOff, 4), hallTrimmed


def fuseVelocityA9A20(
    rawVelocity: float,
    acousticTarget: float,
    phiDelta: float,
    voicingDelta: float,
    posterior: NotePosteriorRecord | None,
    velMin: int = _VEL_MIN_DEFAULT,
    velMax: int = _VEL_MAX_DEFAULT,
) -> int:
    """Single canonical `T5` entropy-gated Bayesian `A9 + A20` velocity fusion (`[28..122]` default)."""
    for name, val in (
        ("rawVelocity", rawVelocity), ("acousticTarget", acousticTarget),
        ("phiDelta", phiDelta), ("voicingDelta", voicingDelta),
    ):
        if not math.isfinite(float(val)):
            raise ValueError(f"Non-finite {name} in fuseVelocityA9A20: {val!r}")
    if posterior is None or posterior.velocityMean <= 0.0:
        vRaw, wA20 = float(rawVelocity), 0.45
    else:
        if not (math.isfinite(float(posterior.velocityMean)) and math.isfinite(float(posterior.velocityEntropy))):
            raise ValueError(
                f"Non-finite posterior velocity fields: mean={posterior.velocityMean!r}, ent={posterior.velocityEntropy!r}"
            )
        vRaw = float(posterior.velocityMean)
        uVel = float(np.clip(posterior.velocityEntropy, 0.0, 1.0))
        wA20 = float(np.clip(0.22 + 0.34 * uVel, 0.22, 0.56))
    fused = (1.0 - wA20) * vRaw + wA20 * float(acousticTarget) + float(phiDelta) + float(voicingDelta)
    return max(velMin, min(velMax, int(round(fused))))


def _buildNextOnsetLookup(notes: list[NoteEvent]) -> dict[tuple[str, int], list[float]]:
    """Build per-`(instrumentId, midiPitch)` sorted onset lookup so instruments never cross-truncate."""
    onsetsByKey: dict[tuple[str, int], list[float]] = defaultdict(list)
    for n in notes:
        onsetsByKey[(n.instrumentId, n.midiPitch)].append(float(n.onsetSec))
    for lst in onsetsByKey.values():
        lst.sort()
    return onsetsByKey


def _buildPostShiftOnsetLookup(
    entries: list[tuple[NoteEvent, int | None, NotePosteriorRecord | None, float, float]],
) -> dict[tuple[str, int], list[float]]:
    onsetsByKey: dict[tuple[str, int], list[float]] = defaultdict(list)
    for note, _, _, newOn, _ in entries:
        onsetsByKey[(note.instrumentId, note.midiPitch)].append(newOn)
    for lst in onsetsByKey.values():
        lst.sort()
    return onsetsByKey


def _fuseNoteOffsetsT5(
    note: NoteEvent, rec: NotePosteriorRecord | None, newOn: float, sustainSpans: list[tuple[float, float]],
    nextSamePitchOnset: float | None, hotDb: HotSpectralDB, hallRt60Sec: float,
    s0Temp: float = 1.0, s0Bias: float = 0.0,
) -> tuple[NoteEvent, NotePosteriorRecord | None, float, bool, bool]:
    baseOff = float(note.offsetSec) if float(note.offsetSec) > newOn + 1e-4 else (newOn + _MIN_NOTE_DUR_SEC)
    notatedOff, acousticOff, trimmed = computeDualOffsetsA7(
        midiPitch=note.midiPitch, onsetSec=newOn, offsetSec=baseOff, sustainSpans=sustainSpans,
        nextSamePitchOnset=nextSamePitchOnset, hotDb=hotDb, hallRt60Sec=hallRt60Sec,
    )
    payload = note.model_dump(by_alias=False)
    payload["onsetSec"], payload["offsetSec"] = newOn, notatedOff
    if note.rawDurationSec is None:
        payload["rawDurationSec"] = max(1e-6, round(notatedOff - newOn, 6))
    updatedNote = NoteEvent.model_validate(payload)
    updatedRec = (
        NotePosteriorRecord(
            midiPitch=rec.midiPitch, onsetSec=newOn, offsetSec=notatedOff,
            acousticOffsetSec=acousticOff, notatedOffsetSec=notatedOff,
            pOnset=rec.pOnset, pActive=rec.pActive, hBound=rec.hBound,
            s0Nat=normalizeCalibratedS0(rec.s0Nat, s0Temperature=s0Temp, s0Bias=s0Bias),
            velocityMean=rec.velocityMean, velocityEntropy=rec.velocityEntropy,
        )
        if rec is not None
        else None
    )
    return updatedNote, updatedRec, acousticOff, (acousticOff > notatedOff + 0.015), trimmed


def _runOnsetRefinementPass(
    notes: list[NoteEvent], origPosteriors: list[NotePosteriorRecord], hotDb: HotSpectralDB, archetype: str,
) -> list[tuple[NoteEvent, int | None, NotePosteriorRecord | None, float, float]]:
    indexed = _indexPosteriorsWithIds(origPosteriors)
    usedIds: set[int] = set()
    entries: list[tuple[NoteEvent, int | None, NotePosteriorRecord | None, float, float]] = []
    for n in notes:
        recIdx, rec = _matchPosteriorUnique(n.midiPitch, float(n.onsetSec), indexed, usedIds)
        newOn = refineOnsetA9A3(n.midiPitch, float(n.onsetSec), float(n.offsetSec), rec, hotDb, archetype=archetype)
        entries.append((n, recIdx, rec, newOn, abs(newOn - float(n.onsetSec)) * 1000.0))
    return entries


def _runDualOffsetPass(
    entries: list[tuple[NoteEvent, int | None, NotePosteriorRecord | None, float, float]],
    sustainSpans: list[tuple[float, float]], hotDb: HotSpectralDB, hallRt60Sec: float,
    s0Temp: float = 1.0, s0Bias: float = 0.0,
) -> tuple[list[tuple[NoteEvent, float]], dict[int, NotePosteriorRecord], int, float, int, int]:
    onsetsByKey = _buildPostShiftOnsetLookup(entries)
    noteAcousticPairs: list[tuple[NoteEvent, float]] = []
    fusedByOrigIdx: dict[int, NotePosteriorRecord] = {}
    onsetsRefined = dualSplit = hallTrimmedCnt = 0
    totalShiftMs = 0.0
    for n, recIdx, rec, newOn, shiftMs in entries:
        pList = onsetsByKey[(n.instrumentId, n.midiPitch)]
        nxtIdx = bisect.bisect_right(pList, newOn + 1e-4)
        nxtOn = pList[nxtIdx] if nxtIdx < len(pList) else None
        updNote, updRec, acousticOff, isSplit, trimmed = _fuseNoteOffsetsT5(
            n, rec, newOn, sustainSpans, nxtOn, hotDb, hallRt60Sec, s0Temp=s0Temp, s0Bias=s0Bias,
        )
        if shiftMs >= 0.05:
            onsetsRefined += 1
            totalShiftMs += shiftMs
        dualSplit += int(isSplit)
        hallTrimmedCnt += int(trimmed)
        noteAcousticPairs.append((updNote, acousticOff))
        if recIdx is not None and updRec is not None:
            fusedByOrigIdx[recIdx] = updRec
    return noteAcousticPairs, fusedByOrigIdx, onsetsRefined, totalShiftMs, dualSplit, hallTrimmedCnt


def applyT5OnsetAndDualOffsetFusion(
    graph: CandidateNoteGraph, hotDb: HotSpectralDB | None, stateTensor: StateTensor | None, hallRt60Sec: float = 0.0,
) -> tuple[CandidateNoteGraph, T5FusionReport]:
    """Execute `T5` sub-frame onset refinement (`A9+A3`) and `A7` dual offsets with calibrated `s0Nat`."""
    if not graph.notes or hotDb is None or stateTensor is None or not stateTensor.posteriors:
        return graph, T5FusionReport(notesProcessed=len(graph.notes))

    origPosteriors = list(stateTensor.posteriors)
    sustainSpans = _mergeSustainSpans(
        [(float(p.startSec), float(p.endSec)) for p in graph.pedals if p.pedalType == "sustain"]
    )
    archetype = str(getattr(stateTensor, "primaryArchetype", "hammered_plucked_poly") or "hammered_plucked_poly")
    s0Temp = float(getattr(stateTensor, "s0Temperature", 1.0))
    s0Bias = float(getattr(stateTensor, "s0Bias", 0.0))
    entries = _runOnsetRefinementPass(graph.notes, origPosteriors, hotDb, archetype)
    pairs, fusedByOrigIdx, onsetsRefined, totalShiftMs, dualSplit, hallTrimmedCnt = _runDualOffsetPass(
        entries, sustainSpans, hotDb, float(hallRt60Sec), s0Temp=s0Temp, s0Bias=s0Bias,
    )
    pairs.sort(key=lambda pair: (pair[0].onsetSec, pair[0].instrumentId, pair[0].voice, -pair[0].midiPitch))
    updatedNotes = [pair[0] for pair in pairs]
    acousticOffsets = tuple(pair[1] for pair in pairs)
    fusedPosteriors = sorted(
        (fusedByOrigIdx.get(idx, rec) for idx, rec in enumerate(origPosteriors)),
        key=lambda r: (r.onsetSec, r.midiPitch, r.offsetSec),
    )

    if "posteriors" not in stateTensor.slots:
        stateTensor.posteriors = list(fusedPosteriors)

    report = T5FusionReport(
        notesProcessed=len(updatedNotes),
        onsetsRefined=onsetsRefined,
        meanAbsOnsetShiftMs=round(totalShiftMs / max(1, onsetsRefined), 2) if onsetsRefined else 0.0,
        dualOffsetsSplit=dualSplit,
        hallTailsTrimmed=hallTrimmedCnt,
        fusedPosteriors=tuple(fusedPosteriors),
        acousticOffsetsSec=acousticOffsets,
    )
    if "t5Fusion" not in stateTensor.slots:
        stateTensor.commitSlot("t5Fusion", "PosteriorAttributeFuser", report)
    return graph.model_copy(update={"notes": updatedNotes}), report
