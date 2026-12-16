from __future__ import annotations

import numpy as np

from engine.Schema import NoteEvent, PedalEvent


def _mergeTinySustainFragments(rawSustain: list[PedalEvent]) -> list[list[float]]:
    """Keep real pianist foot lifts intact; only coalesce ultra-tiny (< 0.04s) duplicate fragments."""
    merged: list[list[float]] = []
    for p in rawSustain:
        s0, e0 = float(p.startSec), float(p.endSec)
        if merged and s0 <= merged[-1][1] + 0.04:
            merged[-1][1] = max(merged[-1][1], e0)
            merged[-1][2] = max(merged[-1][2], float(p.confidence))
        else:
            merged.append([s0, e0, float(p.confidence)])
    return merged


def _harmonicBassCuts(notes: list[NoteEvent]) -> list[float]:
    """Harmonic bass change flutter cuts (`midi <= 54`, >= 0.35s) flush old harmony every half-bar/beat."""
    bassRoots = sorted(
        [n for n in notes if n.midiPitch <= 54 and (n.rawVelocity or n.velocity) >= 48],
        key=lambda x: x.onsetSec,
    )
    harmCuts: list[float] = []
    lastPc = -1
    lastT = -10.0
    for bn in bassRoots:
        pc = bn.midiPitch % 12
        if pc != lastPc and (bn.onsetSec - lastT) >= 0.35:
            harmCuts.append(bn.onsetSec)
            lastPc = pc
            lastT = bn.onsetSec
    return harmCuts


def _isRapidStepwiseRun(allPitches: np.ndarray, idxLo: int, idxHi: int, localRate: float) -> bool:
    """Rapid stepwise scale detector (e.g. concert octave/monophonic scale run): lift pedal!"""
    nIn = idxHi - idxLo
    if nIn < 10 or localRate < 15.0:
        return False
    diffsP = np.abs(np.diff(allPitches[idxLo:idxHi]))
    stepwiseFrac = float(np.mean(((diffsP >= 1) & (diffsP <= 2)) | (diffsP == 12)))
    return stepwiseFrac >= 0.78


def _applyHalfPedalDuty(a: float, segEnd: float, localRate: float) -> float:
    """Concert half-pedal clarity duty-cycle on dense chromatic washes (62% duty, max 0.68s)."""
    if localRate >= 10.0 and (segEnd - a) > 0.55:
        return a + max(0.28, min(0.68, (segEnd - a) * 0.62))
    if localRate >= 6.0 and (segEnd - a) > 1.20:
        return a + max(0.45, (segEnd - a) * 0.76)
    return segEnd


def _splitSustainSpan(
    s0: float,
    e0: float,
    conf: float,
    harmCuts: list[float],
    allOnsets: np.ndarray,
    allPitches: np.ndarray,
    durationSec: float,
    flushGapSec: float = 0.055,
) -> list[PedalEvent]:
    out: list[PedalEvent] = []
    cuts = [t for t in harmCuts if s0 + 0.25 < t < e0 - 0.15]
    pts = [s0] + cuts + [e0]
    for a, b in zip(pts[:-1], pts[1:]):
        segEnd = (b - flushGapSec) if b < e0 else b
        if segEnd - a < 0.16:
            continue
        idxLo = int(np.searchsorted(allOnsets, a, side="left"))
        idxHi = int(np.searchsorted(allOnsets, segEnd, side="right"))
        localRate = (idxHi - idxLo) / max(0.25, segEnd - a)
        if _isRapidStepwiseRun(allPitches, idxLo, idxHi, localRate):
            continue
        segEnd = _applyHalfPedalDuty(a, segEnd, localRate)
        if segEnd - a >= 0.14:
            out.append(
                PedalEvent(
                    ccNumber=64,
                    pedalType="sustain",
                    startSec=round(a, 4),
                    endSec=round(min(durationSec, segEnd), 4),
                    confidence=min(1.0, max(0.0, conf)),
                    source="hybrid_acoustic",
                )
            )
    return out


def _trimHallOverhangSpan(
    s0: float,
    e0: float,
    audio: np.ndarray,
    sampleRate: int,
    hallRt60Sec: float,
) -> float:
    """R8: Remove concert-hall tail overhang (`min(0.18, 0.08 * RT60)`) & silent tail fade on CC64 spans."""
    if hallRt60Sec < 1.0 or (e0 - s0) <= 0.35:
        return e0
    overhang = min(0.18, 0.08 * hallRt60Sec)
    eEff = max(s0 + 0.16, e0 - overhang)
    nSamp = int(len(audio)) if audio is not None else 0
    if sampleRate > 0 and nSamp >= sampleRate // 4 and (eEff - s0) > 0.65:
        i0 = max(0, min(nSamp - 1, int(round(s0 * sampleRate))))
        i1 = max(i0 + 1, min(nSamp, int(round(eEff * sampleRate))))
        iTail = max(i0, i1 - int(round(0.15 * sampleRate)))
        midRms = float(np.sqrt(np.mean(np.square(audio[i0:i1], dtype=np.float64))))
        tailRms = float(np.sqrt(np.mean(np.square(audio[iTail:i1], dtype=np.float64)))) if i1 > iTail else midRms
        if midRms > 1e-4 and tailRms < 0.10 * midRms:
            eEff = max(s0 + 0.16, eEff - 0.10)
    return eEff


def _unaCordaSpanVelocityOk(
    sF: float,
    eF: float,
    notes: list[NoteEvent] | None,
    maxMedianVel: float,
    durationSec: float = 0.0,
) -> bool:
    """Reject bogus loud una_corda spans (median vel > 78, or full-piece >=65% span with median >= 64)."""
    if not notes:
        return True
    vels = [
        float(n.rawVelocity if n.rawVelocity is not None else n.velocity)
        for n in notes
        if (sF - 0.05) <= float(n.onsetSec) <= (eF + 0.05)
    ]
    if len(vels) < 4:
        return True
    medV = float(np.median(vels))
    if medV > maxMedianVel:
        return False
    if durationSec > 0.0 and (eF - sF) >= 0.65 * durationSec and medV >= 64.0:
        return False
    return True


def _debounceUnaCorda(
    rawUna: list[PedalEvent],
    durationSec: float,
    minGapSec: float = 1.5,
    minSpanSec: float = 1.5,
    notes: list[NoteEvent] | None = None,
    maxMedianVel: float = 78.0,
) -> list[PedalEvent]:
    """FIX-03b + H-06: Merge CC67 gaps < 1.5s, drop micro-chatter < 1.5s, and reject loud (vel > 78) spans."""
    if not rawUna:
        return []
    ordered = sorted(rawUna, key=lambda p: (float(p.startSec), float(p.endSec)))
    merged: list[list[object]] = []
    for p in ordered:
        s0, e0 = float(p.startSec), float(p.endSec)
        if merged and s0 <= float(merged[-1][1]) + minGapSec:
            merged[-1][1] = max(float(merged[-1][1]), e0)
            merged[-1][2] = max(float(merged[-1][2]), float(p.confidence))
        else:
            merged.append([s0, e0, float(p.confidence), p.ccNumber, p.pedalType, p.source])
    effMinSpan = minSpanSec if durationSec >= 10.0 else min(minSpanSec, 0.25 * max(1.0, durationSec))
    out: list[PedalEvent] = []
    for s0, e0, conf, ccNum, pType, src in merged:
        sF, eF = float(s0), min(float(durationSec), float(e0))
        if (eF - sF) >= effMinSpan and _unaCordaSpanVelocityOk(sF, eF, notes, maxMedianVel, durationSec=durationSec):
            out.append(
                PedalEvent(
                    ccNumber=int(ccNum),
                    pedalType=pType,  # type: ignore[arg-type]
                    startSec=round(sF, 4),
                    endSec=round(eF, 4),
                    confidence=min(1.0, max(0.0, float(conf))),
                    source=str(src),  # type: ignore[arg-type]
                )
            )
    return out


def _demudPedalsHarmonicHalfpedal(
    pedals: list[PedalEvent],
    notes: list[NoteEvent],
    audio: np.ndarray,
    sampleRate: int,
    durationSec: float,
    hallRt60Sec: float = 0.0,
) -> list[PedalEvent]:
    """
    Sprint 3 + R8 + FIX-03b RT60-Aware Sustain & Una Corda Pedal Cleaner:
      1. Coalesces neural CC64 sustain micro-flutter gaps (< 0.04s) BEFORE splitting.
      2. Removes concert-hall tail overhang (`min(0.18, 0.08 * RT60)` sec) when `hallRt60Sec >= 1.0s`.
      3. Splits overly long sustain spans at genuine bass root changes with RT60-aware damper flush gap.
      4. Lifts pedal on rapid stepwise scalar runs and applies half-pedal duty-cycle on dense washes.
      5. Debounces `una_corda` (CC67) spans (merges gaps < 1.5s, drops micro-chatter < 1.5s).
    """
    if not pedals:
        return []

    rawSustain = sorted([p for p in pedals if p.pedalType == "sustain"], key=lambda x: (x.startSec, x.endSec))
    rawUna = [p for p in pedals if p.pedalType != "sustain"]
    unaCorda = _debounceUnaCorda(rawUna, durationSec=durationSec, notes=notes)
    if not rawSustain:
        return unaCorda

    merged = _mergeTinySustainFragments(rawSustain)
    harmCuts = _harmonicBassCuts(notes)
    flushGap = min(0.085, 0.055 + 0.015 * max(0.0, float(hallRt60Sec) - 1.0))

    orderedNotes = sorted(notes, key=lambda n: n.onsetSec)
    allOnsets = np.array([n.onsetSec for n in orderedNotes], dtype=np.float64)
    allPitches = np.array([n.midiPitch for n in orderedNotes], dtype=np.int32)

    cleanedSustain: list[PedalEvent] = []
    for s0, e0, conf in merged:
        eEff = _trimHallOverhangSpan(s0, e0, audio, sampleRate, float(hallRt60Sec))
        cleanedSustain.extend(
            _splitSustainSpan(s0, eEff, conf, harmCuts, allOnsets, allPitches, durationSec, flushGapSec=flushGap)
        )

    out = cleanedSustain + unaCorda
    out.sort(key=lambda p: (p.startSec, p.ccNumber))
    return out
