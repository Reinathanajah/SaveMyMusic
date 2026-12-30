from __future__ import annotations

import math

import numpy as np

from engine.Schema import NoteEvent, PedalEvent


def _safeConf(conf: float) -> float:
    c = float(conf)
    return min(1.0, max(0.0, c)) if math.isfinite(c) else 0.5


def _mergeTinySustainFragments(rawSustain: list[PedalEvent]) -> list[list[object]]:
    """Coalesce ultra-tiny (< 0.04s) sustain fragments after sorting, preserving earliest start & provenance."""
    ordered = sorted(rawSustain, key=lambda p: (float(p.startSec), float(p.endSec)))
    merged: list[list[object]] = []
    for p in ordered:
        s0, e0, conf = float(p.startSec), float(p.endSec), _safeConf(p.confidence)
        if merged and s0 <= float(merged[-1][1]) + 0.04:
            merged[-1][1] = max(float(merged[-1][1]), e0)
            merged[-1][2] = max(float(merged[-1][2]), conf)
        else:
            merged.append([s0, e0, conf, str(p.source)])
    return merged


def _isSameHarmonyArpeggioNote(
    bn: NoteEvent, lastRootMidi: int, lastArpT: float, chordPcs: set[int], trackA: list[NoteEvent]
) -> bool:
    if bn.midiPitch <= lastRootMidi + 2 or (bn.midiPitch % 12) not in chordPcs:
        return False
    if (float(bn.onsetSec) - lastArpT) > 0.75:
        return False
    tLo, tHi = float(bn.onsetSec) - 0.04, float(bn.onsetSec) + 0.15
    return not any(
        n.midiPitch > bn.midiPitch and tLo <= float(n.onsetSec) <= tHi and (n.midiPitch % 12) not in chordPcs
        for n in trackA
    )


def _harmonicBassCuts(notes: list[NoteEvent]) -> list[float]:
    """Harmonic bass change cuts (`midi <= 54`, `vel >= 32` incl. pp Nocturnes, skips same-harmony arpeggios)."""
    trackA = [n for n in notes if not getattr(n, "isAdvisoryRedNote", False)]
    bassRoots = sorted(
        [n for n in trackA if n.midiPitch <= 54 and (n.rawVelocity if n.rawVelocity is not None else n.velocity) >= 32],
        key=lambda x: (float(x.onsetSec), int(x.midiPitch)),
    )
    harmCuts: list[float] = []
    lastRootPc, lastRootMidi, lastT, lastArpT = -1, 128, -10.0, -10.0
    for bn in bassRoots:
        pc = bn.midiPitch % 12
        chordPcs = {lastRootPc, (lastRootPc + 3) % 12, (lastRootPc + 4) % 12, (lastRootPc + 7) % 12} if lastRootPc >= 0 else set()
        if lastRootPc >= 0 and _isSameHarmonyArpeggioNote(bn, lastRootMidi, lastArpT, chordPcs, trackA):
            lastArpT = float(bn.onsetSec)
            continue
        if pc != lastRootPc and (bn.onsetSec - lastT) >= 0.35:
            harmCuts.append(float(bn.onsetSec))
            lastRootPc, lastRootMidi, lastT, lastArpT = pc, int(bn.midiPitch), float(bn.onsetSec), float(bn.onsetSec)
        elif pc == lastRootPc:
            lastArpT = float(bn.onsetSec)
    return harmCuts


def _streamIsStepwiseScale(pSlice: np.ndarray, rate: float) -> bool:
    """True only for genuine rapid multi-pitch scale runs (>=4 distinct pitches, >=4st range; excludes 2-note trills)."""
    if len(pSlice) < 10 or rate < 15.0:
        return False
    if len(set(int(p) for p in pSlice)) < 4 or (int(np.max(pSlice)) - int(np.min(pSlice))) < 4:
        return False
    diffsP = np.abs(np.diff(pSlice))
    return float(np.mean(((diffsP >= 1) & (diffsP <= 2)) | (diffsP == 12))) >= 0.78


def _isRapidStepwiseRun(
    allPitches: np.ndarray,
    idxLo: int,
    idxHi: int,
    localRate: float,
    instIds: list[str] | None = None,
    spanSec: float = 0.0,
) -> bool:
    """Rapid stepwise scale detector evaluated per-staff when `instIds` provided (immune to LH interleaving & trills)."""
    if idxHi - idxLo < 10:
        return False
    if instIds is not None and len(instIds) >= idxHi:
        byInst: dict[str, list[int]] = {}
        for k in range(idxLo, idxHi):
            byInst.setdefault(instIds[k], []).append(int(allPitches[k]))
        dur = max(0.25, spanSec) if spanSec > 0.0 else max(0.25, (idxHi - idxLo) / max(1e-6, localRate))
        return any(_streamIsStepwiseScale(np.asarray(ps, dtype=np.int32), len(ps) / dur) for ps in byInst.values())
    return _streamIsStepwiseScale(allPitches[idxLo:idxHi], localRate)


def _countUniqueOnsetClusters(onsets: np.ndarray, idxLo: int, idxHi: int, windowSec: float = 0.030) -> int:
    if idxHi <= idxLo:
        return 0
    cnt, lastT = 1, float(onsets[idxLo])
    for k in range(idxLo + 1, idxHi):
        t = float(onsets[k])
        if t - lastT > windowSec:
            cnt += 1
            lastT = t
    return cnt


def _applyHalfPedalDuty(
    a: float,
    segEnd: float,
    clusterRate: float,
    uniquePcs: int = 12,
    hallRt60Sec: float = 0.0,
    hasHarmonicChange: bool = True,
) -> float:
    """Half-pedal clarity duty-cycle gated on reverberant halls (`RT60 >= 1.0s`) and harmonic change."""
    if uniquePcs <= 4 or hallRt60Sec < 1.0 or not hasHarmonicChange:
        return segEnd
    if clusterRate >= 10.0 and (segEnd - a) > 0.55:
        return a + max(0.28, min(0.68, (segEnd - a) * 0.62))
    if clusterRate >= 6.0 and (segEnd - a) > 1.20:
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
    allInsts: list[str] | None = None,
    source: str = "hybrid_acoustic",
    hallRt60Sec: float = 0.0,
) -> list[PedalEvent]:
    """Split sustain span at harmonic cuts with strict post-clamp EOF guard (zero ValidationError)."""
    durMax = max(0.0, float(durationSec))
    sClamped, eClamped = max(0.0, float(s0)), min(durMax, float(e0))
    if eClamped - sClamped < 0.14:
        return []
    gap = max(0.0, float(flushGapSec))
    cuts = [t for t in harmCuts if sClamped + 0.25 < t < eClamped - 0.15]
    pts = [sClamped] + cuts + [eClamped]
    out: list[PedalEvent] = []
    for a, b in zip(pts[:-1], pts[1:]):
        segEnd = min(durMax, (b - gap) if b < eClamped else b)
        if segEnd - a < 0.16:
            continue
        idxLo = int(np.searchsorted(allOnsets, a, side="left"))
        idxHi = int(np.searchsorted(allOnsets, segEnd, side="right"))
        spanSec = max(0.25, segEnd - a)
        noteRate = (idxHi - idxLo) / spanSec
        if _isRapidStepwiseRun(allPitches, idxLo, idxHi, noteRate, instIds=allInsts, spanSec=spanSec):
            continue
        clusterRate = _countUniqueOnsetClusters(allOnsets, idxLo, idxHi) / spanSec
        uniquePcs = len({int(p) % 12 for p in allPitches[idxLo:idxHi]}) if idxHi > idxLo else 0
        hasHarm = bool(cuts) or uniquePcs > 4
        segEnd = min(durMax, _applyHalfPedalDuty(a, segEnd, clusterRate, uniquePcs=uniquePcs, hallRt60Sec=hallRt60Sec, hasHarmonicChange=hasHarm))
        startR, endR = round(a, 4), round(segEnd, 4)
        if endR - startR >= 0.14:
            out.append(
                PedalEvent(
                    ccNumber=64,
                    pedalType="sustain",
                    startSec=startR,
                    endSec=endR,
                    confidence=_safeConf(conf),
                    source=source,  # type: ignore[arg-type]
                )
            )
    return out


def _audioToFiniteMono(audio: np.ndarray | None) -> np.ndarray:
    if audio is None:
        return np.empty(0, dtype=np.float64)
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2:
        axis = 0 if (arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]) else 1
        arr = np.mean(arr, axis=axis)
    elif arr.ndim != 1:
        return np.empty(0, dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _trimHallOverhangSpan(
    s0: float,
    e0: float,
    audio: np.ndarray,
    sampleRate: int,
    hallRt60Sec: float,
    monoPrecomputed: np.ndarray | None = None,
) -> float:
    """Smooth continuous RT60 overhang trim (no cliff at 1.0s) & local-RMS tail check safe on stereo/NaN."""
    rt60 = float(hallRt60Sec)
    if not math.isfinite(rt60) or rt60 <= 0.50 or (e0 - s0) <= 0.35:
        return e0
    overhang = min(0.18, 0.08 * rt60) * min(1.0, (rt60 - 0.50) / 0.50)
    eEff = max(s0 + 0.16, e0 - overhang)
    mono = monoPrecomputed if monoPrecomputed is not None else _audioToFiniteMono(audio)
    nSamp = int(mono.size)
    if sampleRate > 0 and nSamp >= sampleRate // 4 and (eEff - s0) > 0.65:
        i0 = max(0, min(nSamp - 1, int(round(s0 * sampleRate))))
        i1 = max(i0 + 1, min(nSamp, int(round(eEff * sampleRate))))
        iTail = max(i0, i1 - int(round(0.15 * sampleRate)))
        iLocal = max(i0, iTail - int(round(0.40 * sampleRate)))
        localRms = float(np.sqrt(np.mean(np.square(mono[iLocal:iTail])))) if iTail > iLocal else 0.0
        tailRms = float(np.sqrt(np.mean(np.square(mono[iTail:i1])))) if i1 > iTail else localRms
        if localRms > 1e-4 and tailRms < 0.10 * localRms:
            eEff = max(s0 + 0.16, eEff - 0.10)
    return eEff


def _isPianoNote(n: NoteEvent) -> bool:
    low = n.instrumentId.lower()
    return "piano" in low or "keyboard" in low


def _unaCordaSpanVelocities(sF: float, eF: float, notes: list[NoteEvent]) -> list[float]:
    trackA = [n for n in notes if not getattr(n, "isAdvisoryRedNote", False)]
    pianoOnly = [n for n in trackA if _isPianoNote(n)]
    pool = pianoOnly if pianoOnly else trackA
    return [
        float(n.rawVelocity if n.rawVelocity is not None else n.velocity)
        for n in pool
        if (sF - 0.05) <= float(n.onsetSec) <= (eF + 0.05)
    ]


def _unaCordaSpanVelocityOk(
    sF: float,
    eF: float,
    notes: list[NoteEvent] | None,
    maxMedianVel: float,
    durationSec: float = 0.0,
) -> bool:
    """Reject loud una_corda spans using Track-A piano notes only (preserves soft full-piece Preludes)."""
    if not notes:
        return True
    vels = _unaCordaSpanVelocities(sF, eF, notes)
    if not vels:
        return True
    if len(vels) < 4:
        return max(vels) <= 84.0
    medV = float(np.median(vels))
    if medV > maxMedianVel:
        return False
    if durationSec > 0.0 and (eF - sF) >= 0.65 * durationSec and medV >= 72.0:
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
    """FIX-03b + H-06: Merge CC67 gaps < 1.5s, drop micro-chatter < 1.5s, and reject loud spans."""
    if not rawUna:
        return []
    ordered = sorted(rawUna, key=lambda p: (float(p.startSec), float(p.endSec)))
    merged: list[list[object]] = []
    for p in ordered:
        s0, e0 = max(0.0, float(p.startSec)), float(p.endSec)
        if merged and s0 <= float(merged[-1][1]) + minGapSec:
            merged[-1][1] = max(float(merged[-1][1]), e0)
            merged[-1][2] = max(float(merged[-1][2]), _safeConf(p.confidence))
        else:
            merged.append([s0, e0, _safeConf(p.confidence), p.ccNumber, p.pedalType, p.source])
    effMinSpan = minSpanSec if durationSec >= 10.0 else min(minSpanSec, 0.25 * max(1.0, durationSec))
    out: list[PedalEvent] = []
    for s0, e0, conf, ccNum, pType, src in merged:
        sF, eF = max(0.0, float(s0)), min(float(durationSec), float(e0))
        startR, endR = round(sF, 4), round(eF, 4)
        if (endR - startR) >= effMinSpan and _unaCordaSpanVelocityOk(startR, endR, notes, maxMedianVel, durationSec=durationSec):
            out.append(
                PedalEvent(
                    ccNumber=int(ccNum),
                    pedalType=pType,  # type: ignore[arg-type]
                    startSec=startR,
                    endSec=endR,
                    confidence=_safeConf(float(conf)),
                    source=str(src),  # type: ignore[arg-type]
                )
            )
    return out


def _cleanSostenutoSpans(rawSost: list[PedalEvent], durationSec: float) -> list[PedalEvent]:
    """Preserve CC66 sostenuto spans cleanly clamped to `[0, durationSec]` without merging into CC67."""
    durMax = max(0.0, float(durationSec))
    out: list[PedalEvent] = []
    for p in sorted(rawSost, key=lambda x: (float(x.startSec), float(x.endSec))):
        startR, endR = round(max(0.0, float(p.startSec)), 4), round(min(durMax, float(p.endSec)), 4)
        if endR > startR:
            out.append(
                PedalEvent(
                    ccNumber=p.ccNumber,
                    pedalType=p.pedalType,
                    startSec=startR,
                    endSec=endR,
                    confidence=_safeConf(p.confidence),
                    source=p.source,
                )
            )
    return out


def _partitionPedals(pedals: list[PedalEvent]) -> tuple[list[PedalEvent], list[PedalEvent], list[PedalEvent]]:
    rawSustain: list[PedalEvent] = []
    rawUna: list[PedalEvent] = []
    rawSost: list[PedalEvent] = []
    for p in pedals:
        if p.pedalType == "sustain":
            rawSustain.append(p)
        elif p.pedalType == "una_corda":
            rawUna.append(p)
        else:
            rawSost.append(p)
    return rawSustain, rawUna, rawSost


def _demudPedalsHarmonicHalfpedal(
    pedals: list[PedalEvent],
    notes: list[NoteEvent],
    audio: np.ndarray,
    sampleRate: int,
    durationSec: float,
    hallRt60Sec: float = 0.0,
) -> list[PedalEvent]:
    """RT60-aware Sustain (CC64), Una Corda (CC67), & Sostenuto (CC66) cleaner filtering Track-B red notes."""
    if not pedals:
        return []
    trackANotes = [n for n in notes if not getattr(n, "isAdvisoryRedNote", False)]
    rawSustain, rawUna, rawSost = _partitionPedals(pedals)

    unaCorda = _debounceUnaCorda(rawUna, durationSec=durationSec, notes=trackANotes)
    sostenuto = _cleanSostenutoSpans(rawSost, durationSec=durationSec)
    if not rawSustain:
        outOnly = unaCorda + sostenuto
        outOnly.sort(key=lambda p: (p.startSec, p.ccNumber, p.endSec))
        return outOnly

    merged = _mergeTinySustainFragments(rawSustain)
    harmCuts = _harmonicBassCuts(trackANotes)
    rt60Safe = float(hallRt60Sec) if math.isfinite(float(hallRt60Sec)) else 0.0
    flushGap = min(0.085, 0.055 + 0.015 * max(0.0, rt60Safe - 1.0))

    orderedNotes = sorted(trackANotes, key=lambda n: (float(n.onsetSec), int(n.midiPitch)))
    allOnsets = np.array([n.onsetSec for n in orderedNotes], dtype=np.float64)
    allPitches = np.array([n.midiPitch for n in orderedNotes], dtype=np.int32)
    allInsts = [n.instrumentId for n in orderedNotes]

    monoAudio = _audioToFiniteMono(audio) if rt60Safe > 0.50 else np.empty(0, dtype=np.float64)
    cleanedSustain: list[PedalEvent] = []
    for s0, e0, conf, src in merged:
        eEff = _trimHallOverhangSpan(float(s0), float(e0), audio, sampleRate, rt60Safe, monoPrecomputed=monoAudio)
        cleanedSustain.extend(
            _splitSustainSpan(
                float(s0), eEff, float(conf), harmCuts, allOnsets, allPitches, durationSec,
                flushGapSec=flushGap, allInsts=allInsts, source=str(src), hallRt60Sec=rt60Safe,
            )
        )

    out = cleanedSustain + unaCorda + sostenuto
    out.sort(key=lambda p: (p.startSec, p.ccNumber, p.endSec))
    return out
