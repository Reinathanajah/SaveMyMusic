"""Plane-1 beat acoustic RMS and sustain-extended effective polyphony curve helpers."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from engine.Schema import NoteEvent, PedalEvent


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
