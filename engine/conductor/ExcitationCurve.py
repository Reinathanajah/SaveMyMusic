"""Plane-1 beat acoustic RMS and sustain-extended effective polyphony curve helpers."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from engine.Schema import NoteEvent, PedalEvent, TransientDynamicEvent

_ART_ENERGY_WEIGHT: dict[str, float] = {
    "staccato": 0.55,
    "staccatissimo": 0.55,
    "accent": 1.25,
}
_PEDAL_DECAY_TAU_SEC: float = 2.0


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
            nEff[k] += max(0.20, ovFrac) if onT >= bt0 - 1e-6 else ovFrac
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


def _toMonoAudio(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            return np.zeros(0, dtype=np.float64)
        arr = np.mean(arr, axis=0) if arr.shape[0] <= arr.shape[1] else np.mean(arr, axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite audio sample (NaN/Inf) in _measureBeatSpansAndRms")
    return arr


def _measureBeatSpansAndRms(
    audio: np.ndarray,
    sampleRate: int,
    bts: list[float],
    durationSec: float,
    tempoBpm: float,
    nBeats: int,
) -> tuple[list[tuple[float, float]], np.ndarray]:
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if nBeats <= 0:
        return [], np.zeros(0, dtype=np.float64)
    mono = _toMonoAudio(audio)
    nS = len(mono)
    tailDt = max(0.20, float(bts[-1] - bts[-2])) if len(bts) >= 2 else (60.0 / max(20.0, float(tempoBpm)))
    beatSpans: list[tuple[float, float]] = []
    beatRmsVals: list[float] = []
    for k in range(nBeats):
        if k == 0 and (not bts or bts[0] < 0.05):
            t0 = 0.0
        elif k < len(bts):
            t0 = float(bts[k])
        else:
            t0 = beatSpans[-1][1] if beatSpans else 0.0
        t1 = max(t0 + 0.06, float(bts[k + 1]) if (k + 1) < len(bts) else min(durationSec, t0 + tailDt))
        beatSpans.append((t0, t1))
        if nS == 0 or t0 >= float(nS) / float(sampleRate):
            beatRmsVals.append(1e-5)
            continue
        s0 = max(0, int(round(t0 * sampleRate)))
        s1 = min(nS, int(round(t1 * sampleRate)))
        seg = mono[s0:s1]
        rmsB = float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 1e-5
        beatRmsVals.append(max(1e-5, rmsB))
    return beatSpans, 20.0 * np.log10(np.maximum(np.asarray(beatRmsVals, dtype=np.float64), 1e-5))


def _pitchRegisterWeight(midiPitch: int) -> float:
    tiltDb = max(-6.0, min(6.0, -0.18 * float(midiPitch - 60)))
    return float(10.0 ** (tiltDb / 10.0))


def _computePhysicalPolyphony(
    notes: list[NoteEvent],
    pedals: list[PedalEvent],
    beatSpans: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    nBeats = len(beatSpans)
    nPhys = np.zeros(nBeats, dtype=np.float64)
    hasNotes = np.zeros(nBeats, dtype=bool)
    if nBeats == 0:
        return nPhys, hasNotes
    beatStarts, beatEnds = _validateBeatSpans(beatSpans)
    pedStarts, pedEnds = _extractSustainSpans(pedals)

    for n in notes:
        onT, rawOff = float(n.onsetSec), float(n.offsetSec)
        offT = _extendOffsetBySustain(onT, rawOff, pedStarts, pedEnds)
        if offT <= beatStarts[0] or onT >= beatEnds[-1]:
            continue
        wReg = _pitchRegisterWeight(int(n.midiPitch))
        aArt = _ART_ENERGY_WEIGHT.get(str(n.articulation), 1.0)
        k0 = max(0, int(np.searchsorted(beatEnds, onT, side="right")))
        k1 = min(nBeats, int(np.searchsorted(beatStarts, offT, side="left")))
        for k in range(k0, k1):
            bt0, bt1 = beatStarts[k], beatEnds[k]
            ov = min(bt1, offT) - max(bt0, onT)
            if ov <= 0.0:
                continue
            ovFrac = min(1.0, ov / max(0.05, bt1 - bt0))
            effOv = max(0.20, ovFrac) if onT >= bt0 - 1e-6 else ovFrac
            midT = 0.5 * (max(bt0, onT) + min(bt1, offT))
            decay = math.exp(-max(0.0, midT - rawOff) / _PEDAL_DECAY_TAU_SEC) if midT > rawOff else 1.0
            nPhys[k] += effOv * wReg * aArt * decay
            hasNotes[k] = True

    if pedStarts.size > 0:
        pedActive = np.zeros(nBeats, dtype=bool)
        for ps, pe in zip(pedStarts, pedEnds):
            k0 = max(0, int(np.searchsorted(beatEnds, ps, side="right")))
            k1 = min(nBeats, int(np.searchsorted(beatStarts, pe, side="left")))
            if k1 > k0:
                pedActive[k0:k1] = True
        nPhys = np.where(hasNotes & pedActive & (nPhys > 0.0), nPhys * 1.25, nPhys)
    return nPhys, hasNotes


def computeDeconfoundedExcitationCurve(
    notes: list[NoteEvent],
    pedals: list[PedalEvent],
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    breakBeats: set[int],
    sigmaBeats: float = 1.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plane-1 continuous de-confounded excitation curve `L_dyn(b) = E_audio(b) - 10 log10(max(1, N_phys(b)))`."""
    nBeats = min(len(beatSpans), len(smoothBeatRmsDb))
    if nBeats == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, np.zeros(0, dtype=bool)
    rmsArr = np.asarray(smoothBeatRmsDb[:nBeats], dtype=np.float64)
    if not np.all(np.isfinite(rmsArr)):
        raise ValueError("Non-finite smoothBeatRmsDb in computeDeconfoundedExcitationCurve")
    nPhys, hasNotes = _computePhysicalPolyphony(notes, pedals, beatSpans[:nBeats])
    cuts = sorted({0, nBeats} | {b for b in breakBeats if 0 < b < nBeats})
    nSmooth = _smoothSegmentArray(nPhys, cuts, sigma=max(0.25, float(sigmaBeats)))
    lRaw = rmsArr - 10.0 * np.log10(np.maximum(1.0, nSmooth))
    lSmooth = _smoothSegmentArray(lRaw, cuts, sigma=max(0.25, float(sigmaBeats)))
    return lSmooth, nPhys, hasNotes


def _segmentRmsDb(mono: np.ndarray, sr: int, t0: float, t1: float) -> float:
    nS = len(mono)
    if nS == 0 or t1 <= t0:
        return -100.0
    s0 = max(0, int(round(t0 * sr)))
    s1 = min(nS, max(s0 + 1, int(round(t1 * sr))))
    seg = mono[s0:s1]
    val = float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 1e-5
    return 20.0 * math.log10(max(1e-5, val))


def _collectBeatOnsetStats(
    notes: list[NoteEvent], beatSpans: list[tuple[float, float]]
) -> tuple[list[list[int]], list[float | None]]:
    nBeats = len(beatSpans)
    beatVels: list[list[int]] = [[] for _ in range(nBeats)]
    beatFirstOn: list[float | None] = [None] * nBeats
    bStarts = np.array([s[0] for s in beatSpans], dtype=np.float64)
    for n in notes:
        if n.isAdvisoryRedNote or n.ornamentId is not None:
            continue
        k = max(0, min(nBeats - 1, int(np.searchsorted(bStarts, float(n.onsetSec), side="right")) - 1))
        beatVels[k].append(int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity))
        if beatFirstOn[k] is None or float(n.onsetSec) < float(beatFirstOn[k]):
            beatFirstOn[k] = float(n.onsetSec)
    return beatVels, beatFirstOn


def _evaluateTransientBeat(
    k: int,
    mono: np.ndarray,
    sampleRate: int,
    beatSpans: list[tuple[float, float]],
    beatRms: np.ndarray,
    beatVels: list[list[int]],
    tOn: float,
    velP85: float,
    globalMedVel: float,
    leadInstrumentId: str,
) -> TransientDynamicEvent | None:
    atkDb = _segmentRmsDb(mono, sampleRate, tOn, tOn + 0.08)
    preDb = max(float(beatRms[k - 1]), _segmentRmsDb(mono, sampleRate, max(0.0, tOn - 0.16), max(0.01, tOn - 0.01)))
    impDb = atkDb - preDb
    maxVelK = max(beatVels[k])
    preVels = [max(beatVels[j]) for j in range(max(0, k - 2), k) if beatVels[j]]
    medPreVel = float(np.median(preVels)) if preVels else globalMedVel
    hiImp = impDb >= 9.0 and maxVelK >= 96 and maxVelK >= medPreVel + 12.0
    midImp = impDb >= 7.5 and maxVelK >= max(100.0, velP85) and maxVelK >= medPreVel + 16.0
    if not (hiImp or midImp):
        return None
    tailDb = _segmentRmsDb(mono, sampleRate, tOn + 0.14, min(beatSpans[k][1], tOn + 0.45))
    nxtDb = float(beatRms[k + 1]) if (k + 1 < len(beatSpans)) else tailDb
    mark = "fp" if ((atkDb - tailDb) >= 10.0 and (atkDb - nxtDb) >= 10.0) else "fz"
    return TransientDynamicEvent(instrumentId=leadInstrumentId, onsetSec=round(tOn, 4), mark=mark, impulseDb=round(impDb, 2))


def detectTransientSpikes(
    notes: list[NoteEvent],
    audio: np.ndarray,
    sampleRate: int,
    beatSpans: list[tuple[float, float]],
    leadInstrumentId: str,
    cooldownBeats: int = 4,
) -> list[TransientDynamicEvent]:
    """N5 piece-agnostic causal single-onset `fz`/`fp` acoustic impulse detector (zero hardcoded bar rules)."""
    if sampleRate <= 0 or not notes or len(beatSpans) < 3 or not leadInstrumentId:
        return []
    mono = _toMonoAudio(audio)
    if mono.size == 0:
        return []
    beatRms = np.array([_segmentRmsDb(mono, sampleRate, t0, t1) for t0, t1 in beatSpans], dtype=np.float64)
    beatVels, beatFirstOn = _collectBeatOnsetStats(notes, beatSpans)
    allVels = [v for bv in beatVels for v in bv]
    if len(allVels) < 4:
        return []
    velP85, globalMedVel = float(np.percentile(allVels, 85)), float(np.median(allVels))
    out: list[TransientDynamicEvent] = []
    lastBeat = -cooldownBeats - 1
    for k in range(1, len(beatSpans)):
        if (k - lastBeat) < cooldownBeats or not beatVels[k] or beatFirstOn[k] is None:
            continue
        ev = _evaluateTransientBeat(
            k, mono, sampleRate, beatSpans, beatRms, beatVels, float(beatFirstOn[k]), velP85, globalMedVel, leadInstrumentId
        )
        if ev is not None:
            out.append(ev)
            lastBeat = k
    return out
