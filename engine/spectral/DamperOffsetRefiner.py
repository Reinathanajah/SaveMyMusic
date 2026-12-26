from __future__ import annotations

import math

import numpy as np

from engine.Schema import NoteEvent
from engine.spectral.HotSpectralDB import MIDI_MAX_88, MIDI_MIN_88, HotSpectralDB

_MAX_DAMPED_PIANO_MIDI = 89
_H3_SEMITONE_OFFSET = 19
_MIN_NOTE_DUR_FOR_KINK_SEC = 0.16
_MIN_KINK_WINDOW_SEC = 0.045
_REBOUND_GUARD_SEC = 0.085


def _extractMultiPartialEnvelopesDb(
    midiPitch: int,
    hotDb: HotSpectralDB,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]] | None:
    p = int(midiPitch)
    if not (MIDI_MIN_88 <= p <= MIDI_MAX_88):
        return None
    pIdx = p - MIDI_MIN_88
    steady = hotDb.pitchSteadyMagH1
    h1Bank = steady if (p <= 53 and steady is not None and steady.shape == hotDb.pitchMagH1.shape) else hotDb.pitchMagH1
    h1 = np.maximum(0.0, np.nan_to_num(h1Bank[pIdx].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    h2 = np.maximum(0.0, np.nan_to_num(hotDb.pitchMagH2[pIdx].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    partials: list[np.ndarray] = [h1, h2]
    if p + _H3_SEMITONE_OFFSET <= MIDI_MAX_88:
        h3 = np.maximum(
            0.0,
            np.nan_to_num(hotDb.pitchMagH1[pIdx + _H3_SEMITONE_OFFSET].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        )
        partials.append(h3)
    eSum = np.sqrt(sum(arr * arr for arr in partials))
    l123Db = 20.0 * np.log10(eSum + 1e-7)
    partialDbs = tuple(20.0 * np.log10(arr + 1e-7) for arr in partials)
    return l123Db, partialDbs


def _passesMultiPartialConsensus(
    partialDbs: tuple[np.ndarray, ...],
    mStart: int,
    mEnd: int,
    atkDb: float,
    minPartialDropDb: float = 7.5,
) -> bool:
    activeCount = 0
    droppedCount = 0
    for pDb in partialDbs:
        if float(pDb[mStart]) >= atkDb - 26.0:
            activeCount += 1
            if float(pDb[mStart] - pDb[mEnd]) >= minPartialDropDb:
                droppedCount += 1
    return activeCount > 0 and droppedCount >= min(2, activeCount)


def _isDamperKinkAtFrame(
    l123Db: np.ndarray,
    partialDbs: tuple[np.ndarray, ...],
    m: int,
    winFrames: int,
    mOff: int,
    reboundFrames: int,
    atkDb: float,
    minDropDb: float,
) -> bool:
    mW = m + winFrames
    if float(l123Db[m] - l123Db[mW]) < minDropDb or float(l123Db[mW]) > atkDb - 13.0:
        return False
    if float(np.mean(np.diff(l123Db[m : mW + 1]) <= 0.8)) < 0.75:
        return False
    postHi = min(mOff + 1, mW + reboundFrames)
    if postHi > mW and float(np.max(l123Db[mW:postHi])) > float(l123Db[mW]) + 4.0:
        return False
    return _passesMultiPartialConsensus(partialDbs, m, mW, atkDb)


def _damperScanParams(
    midiPitch: int, onsetSec: float, offsetSec: float, hotDb: HotSpectralDB, hallRt60Sec: float, underSustain: bool,
) -> tuple[float, np.ndarray, tuple[np.ndarray, ...]] | None:
    if underSustain or not (MIDI_MIN_88 <= int(midiPitch) <= _MAX_DAMPED_PIANO_MIDI):
        return None
    if not (math.isfinite(onsetSec) and math.isfinite(offsetSec) and math.isfinite(hallRt60Sec)):
        return None
    if (float(offsetSec) - float(onsetSec)) < _MIN_NOTE_DUR_FOR_KINK_SEC:
        return None
    microSec = float(hotDb.microFrameDurationSec)
    if not math.isfinite(microSec) or microSec <= 0.0:
        return None
    extracted = _extractMultiPartialEnvelopesDb(int(midiPitch), hotDb)
    return None if extracted is None else (microSec, extracted[0], extracted[1])


def detectDamperDropKinkSec(
    midiPitch: int,
    onsetSec: float,
    offsetSec: float,
    hotDb: HotSpectralDB,
    hallRt60Sec: float = 0.0,
    underSustain: bool = False,
    minDropDb: float = 11.0,
    windowSec: float = _MIN_KINK_WINDOW_SEC,
) -> float | None:
    """
    Detect true physical felt-damper release kink on the multi-partial energy sum `H1 + H2 + H3`.
    Immune to piano trichord beating dips via phase-incoherent partial summation, >=40 ms
    monotonic drop, and post-drop non-recovery verification.
    """
    params = _damperScanParams(midiPitch, onsetSec, offsetSec, hotDb, hallRt60Sec, underSustain)
    if params is None:
        return None
    microSec, l123Db, partialDbs = params
    nMicro = len(l123Db)
    mOn = max(0, min(nMicro - 1, int(round(float(onsetSec) / microSec))))
    mOff = max(mOn + 1, min(nMicro - 1, int(round(float(offsetSec) / microSec))))
    winFrames = max(7, int(round(max(0.040, float(windowSec)) / microSec)))
    if mOff - mOn <= winFrames + 6:
        return None

    mAtkLo = min(mOff, mOn + max(2, int(round(0.015 / microSec))))
    mAtkHi = min(mOff, mOn + max(4, int(round(0.095 / microSec))))
    atkDb = float(np.max(l123Db[mAtkLo : max(mAtkLo + 1, mAtkHi)]))
    floorDb = 20.0 * math.log10(max(1e-6, 0.005 * float(getattr(hotDb, "_globalH1P95", 0.0))) + 1e-7)
    if atkDb < floorDb + 14.0:
        return None

    reboundFrames = max(8, int(round(_REBOUND_GUARD_SEC / microSec)))
    scanStart = mOn + max(6, int(round(0.075 / microSec)))
    for m in range(scanStart, mOff - winFrames - 1):
        if _isDamperKinkAtFrame(l123Db, partialDbs, m, winFrames, mOff, reboundFrames, atkDb, float(minDropDb)):
            kinkSec = float(m) * microSec
            if kinkSec < float(offsetSec) - 0.035:
                return round(max(float(onsetSec) + 0.06, kinkSec), 4)
    return None


def refineUnpedaledOffsetA7(
    midiPitch: int,
    onsetSec: float,
    notatedOff: float,
    hallTrimmed: bool,
    hotDb: HotSpectralDB,
    hallRt60Sec: float,
) -> tuple[float, bool]:
    """Conservative A7 damper-kink fallback when standard unpedaled hall-tail trim did not trigger."""
    if hallTrimmed or (notatedOff - onsetSec) < 0.24:
        return notatedOff, hallTrimmed
    kinkSec = detectDamperDropKinkSec(midiPitch, onsetSec, notatedOff, hotDb, hallRt60Sec=hallRt60Sec, underSustain=False)
    if kinkSec is not None and kinkSec >= onsetSec + 0.10 and kinkSec <= notatedOff - 0.04:
        return kinkSec, True
    return notatedOff, hallTrimmed


def _isNoteUnderSustain(onsetSec: float, offsetSec: float, sustainSpans: list[tuple[float, float]]) -> bool:
    return any(s0 - 0.02 <= offsetSec and s1 >= onsetSec + 0.04 for s0, s1 in sustainSpans)


def refineUnpedaledDamperOffsets(
    notes: list[NoteEvent],
    sustainSpans: list[tuple[float, float]],
    hotDb: HotSpectralDB,
    hallRt60Sec: float = 0.0,
) -> tuple[list[NoteEvent], int]:
    """Refine unpedaled piano note offsets using trichord-immune `H1+H2+H3` damper-drop kinks."""
    refined: list[NoteEvent] = []
    nRefined = 0
    for note in notes:
        if "piano" not in note.instrumentId.lower():
            refined.append(note)
            continue
        underPed = _isNoteUnderSustain(float(note.onsetSec), float(note.offsetSec), sustainSpans)
        kinkSec = detectDamperDropKinkSec(
            midiPitch=note.midiPitch, onsetSec=float(note.onsetSec), offsetSec=float(note.offsetSec),
            hotDb=hotDb, hallRt60Sec=hallRt60Sec, underSustain=underPed,
        )
        if kinkSec is not None and kinkSec < float(note.offsetSec) - 0.035:
            refined.append(note.model_copy(update={"offsetSec": kinkSec, "rawDurationSec": round(kinkSec - float(note.onsetSec), 6)}))
            nRefined += 1
        else:
            refined.append(note)
    return refined, nRefined
