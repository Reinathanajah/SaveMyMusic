"""Plane-1 beat acoustic RMS, physical string-decay polyphony, and 7-symbol transient detector."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from engine.Schema import NoteEvent, PedalEvent, TransientDynamicEvent

_VELOCITY_POWER_EXP: float = 1.30
_CHORD_CLUSTER_TOL_SEC: float = 0.035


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


def _pitchDecayTauSec(midiPitch: int, hallRt60Sec: float | None = None) -> float:
    p = max(21.0, min(108.0, float(midiPitch)))
    tau = max(0.35, 2.6 - 1.95 * (p - 21.0) / 87.0)
    if hallRt60Sec is not None and math.isfinite(float(hallRt60Sec)) and float(hallRt60Sec) > 0.0:
        tau = max(tau, 0.35 * float(hallRt60Sec))
    return tau


def _meanDecayIntegral(tA: float, tB: float, onT: float, tau: float) -> float:
    dt = tB - tA
    if dt <= 1e-9:
        return math.exp(-max(0.0, tA - onT) / tau)
    return (tau / dt) * (math.exp(-max(0.0, tA - onT) / tau) - math.exp(-max(0.0, tB - onT) / tau))


def _computePhysicalPolyphony(
    notes: list[NoteEvent],
    pedals: list[PedalEvent],
    beatSpans: list[tuple[float, float]],
    hallRt60Sec: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    nBeats = len(beatSpans)
    nPhys = np.zeros(nBeats, dtype=np.float64)
    hasNotes = np.zeros(nBeats, dtype=bool)
    if nBeats == 0:
        return nPhys, hasNotes
    beatStarts, beatEnds = _validateBeatSpans(beatSpans)
    pedStarts, pedEnds = _extractSustainSpans(pedals)
    tauRef = _pitchDecayTauSec(60, hallRt60Sec)
    beatMaxVel = np.ones(nBeats, dtype=np.float64)
    activeItems: list[tuple[int, int, float, float, float, float, float, float]] = []

    for n in notes:
        onT, rawOff = float(n.onsetSec), float(n.offsetSec)
        offT = _extendOffsetBySustain(onT, rawOff, pedStarts, pedEnds)
        if offT <= beatStarts[0] or onT >= beatEnds[-1]:
            continue
        k0 = max(0, int(np.searchsorted(beatEnds, onT, side="right")))
        k1 = min(nBeats, int(np.searchsorted(beatStarts, offT, side="left")))
        if k1 <= k0:
            continue
        tau = _pitchDecayTauSec(int(n.midiPitch), hallRt60Sec)
        wReg = (tau / tauRef) ** 0.95
        vel = float(max(1, int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)))
        beatMaxVel[k0:k1] = np.maximum(beatMaxVel[k0:k1], vel)
        activeItems.append((k0, k1, onT, rawOff, offT, tau, wReg, vel))

    for k0, k1, onT, rawOff, offT, tau, wReg, vel in activeItems:
        tauPrompt = max(0.14, 0.25 * (tau / tauRef))
        for k in range(k0, k1):
            tA, tB = max(beatStarts[k], onT), min(beatEnds[k], offT)
            if tB <= tA:
                continue
            ovFrac = min(1.0, (tB - tA) / max(0.05, beatEnds[k] - beatStarts[k]))
            effOv = max(0.20, ovFrac) if onT >= beatStarts[k] - 1e-6 else ovFrac
            velW = (vel / float(beatMaxVel[k])) ** _VELOCITY_POWER_EXP
            decay = (
                0.80 * _meanDecayIntegral(tA, tB, onT, tauPrompt)
                + 0.20 * _meanDecayIntegral(tA, tB, onT, tau)
            )
            nPhys[k] += effOv * wReg * velW * decay
            hasNotes[k] = True
    return nPhys, hasNotes


def _beatOnsetMask(notes: list[NoteEvent], beatSpans: list[tuple[float, float]]) -> np.ndarray:
    nBeats = len(beatSpans)
    hasOnset = np.zeros(nBeats, dtype=bool)
    if nBeats == 0 or not notes:
        return hasOnset
    bStarts = np.array([float(s[0]) for s in beatSpans], dtype=np.float64)
    bEnds = np.array([float(s[1]) for s in beatSpans], dtype=np.float64)
    for n in notes:
        onT = float(n.onsetSec)
        if onT < bStarts[0] - 0.02 or onT >= bEnds[-1]:
            continue
        k = max(0, min(nBeats - 1, int(np.searchsorted(bEnds, onT + 1e-6, side="right"))))
        if onT >= bStarts[k] - 0.02 and onT < bEnds[k]:
            hasOnset[k] = True
    return hasOnset


def computeDeconfoundedExcitationCurve(
    notes: list[NoteEvent],
    pedals: list[PedalEvent],
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    breakBeats: set[int],
    sigmaBeats: float = 1.1,
    hallRt60Sec: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plane-1 continuous de-confounded excitation curve `L_dyn(b) = E_audio(b) - 10 log10(max(floor, N_phys(b)))`."""
    nBeats = min(len(beatSpans), len(smoothBeatRmsDb))
    if nBeats == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, np.zeros(0, dtype=bool)
    rmsArr = np.asarray(smoothBeatRmsDb[:nBeats], dtype=np.float64)
    if not np.all(np.isfinite(rmsArr)):
        raise ValueError("Non-finite smoothBeatRmsDb in computeDeconfoundedExcitationCurve")
    nPhys, hasNotes = _computePhysicalPolyphony(notes, pedals, beatSpans[:nBeats], hallRt60Sec=hallRt60Sec)
    cuts = sorted({0, nBeats} | {b for b in breakBeats if 0 < b < nBeats})
    nFloor = np.where(_beatOnsetMask(notes, beatSpans[:nBeats]), 0.42, 0.15)
    nDb = np.where(hasNotes, 10.0 * np.log10(np.maximum(nFloor, nPhys)), 0.0)
    nDbSmooth = _smoothSegmentArray(nDb, cuts, sigma=max(0.25, 0.5 * float(sigmaBeats)))
    return rmsArr - nDbSmooth, nPhys, hasNotes


def _segmentRmsDb(mono: np.ndarray, sr: int, t0: float, t1: float) -> float:
    nS = len(mono)
    if nS == 0 or t1 <= t0:
        return -100.0
    s0 = max(0, int(round(t0 * sr)))
    s1 = min(nS, max(s0 + 1, int(round(t1 * sr))))
    seg = mono[s0:s1]
    val = float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 1e-5
    return 20.0 * math.log10(max(1e-5, val))


def _collectBeatChordClusters(
    notes: list[NoteEvent], beatSpans: list[tuple[float, float]]
) -> tuple[list[tuple[float, int, int, float] | None], list[list[int]]]:
    nBeats = len(beatSpans)
    beatNotes: list[list[tuple[float, int, float]]] = [[] for _ in range(nBeats)]
    beatVels: list[list[int]] = [[] for _ in range(nBeats)]
    bStarts = np.array([s[0] for s in beatSpans], dtype=np.float64)
    for n in notes:
        if n.isAdvisoryRedNote or n.ornamentId is not None:
            continue
        k = max(0, min(nBeats - 1, int(np.searchsorted(bStarts, float(n.onsetSec), side="right")) - 1))
        vel = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
        dur = max(0.02, float(n.offsetSec) - float(n.onsetSec))
        beatNotes[k].append((float(n.onsetSec), vel, dur))
        beatVels[k].append(vel)
    clusters: list[tuple[float, int, int, float] | None] = [None] * nBeats
    for k, items in enumerate(beatNotes):
        if not items:
            continue
        items.sort(key=lambda x: x[0])
        grouped: list[tuple[float, int, int, float]] = []
        for onT, vel, dur in items:
            if grouped and (onT - grouped[-1][0]) <= _CHORD_CLUSTER_TOL_SEC:
                gOn, gVel, gCnt, gDur = grouped[-1]
                grouped[-1] = (gOn, max(gVel, vel), gCnt + 1, max(gDur, dur))
            else:
                grouped.append((onT, vel, 1, dur))
        clusters[k] = max(grouped, key=lambda c: (c[1], c[2], -c[0]))
    return clusters, beatVels


def _measureClusterImpulse(
    k: int,
    cluster: tuple[float, int, int, float],
    mono: np.ndarray,
    sampleRate: int,
    beatSpans: list[tuple[float, float]],
    beatRms: np.ndarray,
) -> tuple[float, float, float, float]:
    tOn = cluster[0]
    spb = max(0.08, float(beatSpans[k][1] - beatSpans[k][0]))
    wAtk = min(0.08, 0.25 * spb)
    wPre = 0.35 * spb
    atkDb = _segmentRmsDb(mono, sampleRate, tOn, tOn + wAtk)
    preT0, preT1 = max(0.0, tOn - wPre), max(0.0, tOn - 0.01)
    preDb = _segmentRmsDb(mono, sampleRate, preT0, preT1) if preT1 > preT0 + 0.015 else float(beatRms[k - 1])
    tailT0 = tOn + max(0.04, 0.28 * spb)
    tailT1 = min(float(beatSpans[k][1]), tOn + 0.85 * spb)
    nxtDb = float(beatRms[k + 1]) if (k + 1 < len(beatSpans)) else atkDb
    tailDb = _segmentRmsDb(mono, sampleRate, tailT0, tailT1) if tailT1 > tailT0 + 0.015 else nxtDb
    return atkDb - preDb, atkDb - tailDb, atkDb - nxtDb, spb


def _classifyDropTransient(impDb: float, zImp: float, isOffBeat: bool) -> str:
    if (impDb >= 20.5 and zImp >= 4.0) or (isOffBeat and impDb >= 14.0):
        return "sfp"
    return "fp"


def _classifyTransientMark(
    impDb: float,
    zImp: float,
    maxVelK: int,
    isDrop: bool,
    isOffBeat: bool,
    chordSize: int,
    maxDurSec: float,
    spb: float,
) -> str:
    if isDrop:
        return _classifyDropTransient(impDb, zImp, isOffBeat)
    if impDb >= 25.0 and maxVelK >= 122 and zImp >= 4.2:
        return "sffz"
    if chordSize >= 3 and maxDurSec >= 0.45 * spb and impDb < 14.0:
        return "rfz"
    if isOffBeat:
        return "sfz" if (impDb >= 13.0 or maxVelK >= 108) else "sf"
    if impDb >= 16.0 and maxVelK >= 112:
        return "sfz"
    return "sf" if (impDb >= 12.0 and maxVelK >= 104) else "fz"


def _measureAllBeatImpulses(
    clusters: list[tuple[float, int, int, float] | None],
    mono: np.ndarray,
    sampleRate: int,
    beatSpans: list[tuple[float, float]],
    beatRms: np.ndarray,
) -> tuple[dict[int, tuple[float, float, float, float]], float, float]:
    stats: dict[int, tuple[float, float, float, float]] = {}
    for k in range(1, len(beatSpans)):
        cl = clusters[k]
        if cl is not None:
            stats[k] = _measureClusterImpulse(k, cl, mono, sampleRate, beatSpans, beatRms)
    if not stats:
        return stats, 0.0, 1.0
    impVals = np.array([s[0] for s in stats.values()], dtype=np.float64)
    medImp = float(np.median(impVals))
    madImp = max(1.0, 1.4826 * float(np.median(np.abs(impVals - medImp))))
    return stats, medImp, madImp


def _evaluateTransientCandidate(
    k: int,
    cl: tuple[float, int, int, float],
    stat: tuple[float, float, float, float],
    beatStartSec: float,
    beatVels: list[list[int]],
    medImp: float,
    madImp: float,
    velP85: float,
    globalMedVel: float,
    leadInstrumentId: str,
) -> TransientDynamicEvent | None:
    tOn, maxVelK, chordSize, maxDurSec = cl
    impDb, tailDrop, nxtDrop, spb = stat
    zImp = (impDb - medImp) / madImp
    preVels = [max(beatVels[j]) for j in range(max(0, k - 2), k) if beatVels[j]]
    medPreVel = float(np.median(preVels)) if preVels else globalMedVel
    hiImp = impDb >= 9.0 and zImp >= 2.2 and maxVelK >= 96 and maxVelK >= medPreVel + 12.0
    midImp = impDb >= 7.5 and zImp >= 2.0 and maxVelK >= max(100.0, velP85) and maxVelK >= medPreVel + 16.0
    if not (hiImp or midImp):
        return None
    isDrop = tailDrop >= 10.0 and nxtDrop >= 10.0
    isOffBeat = (tOn - beatStartSec) >= 0.20 * spb
    mark = _classifyTransientMark(impDb, zImp, maxVelK, isDrop, isOffBeat, chordSize, maxDurSec, spb)
    return TransientDynamicEvent(instrumentId=leadInstrumentId, onsetSec=round(tOn, 4), mark=mark, impulseDb=round(impDb, 2))


def _validateTransientInputs(
    notes: list[NoteEvent], audio: np.ndarray, sampleRate: int, beatSpans: list[tuple[float, float]], leadInstrumentId: str,
) -> np.ndarray | None:
    if sampleRate <= 0 or not notes or len(beatSpans) < 3 or not leadInstrumentId:
        return None
    mono = _toMonoAudio(audio)
    return mono if mono.size > 0 else None


def detectTransientSpikes(
    notes: list[NoteEvent],
    audio: np.ndarray,
    sampleRate: int,
    beatSpans: list[tuple[float, float]],
    leadInstrumentId: str,
    cooldownBeats: int = 4,
) -> list[TransientDynamicEvent]:
    """Per-chord-cluster beat-relative local-MAD 7-symbol transient impulse detector."""
    mono = _validateTransientInputs(notes, audio, sampleRate, beatSpans, leadInstrumentId)
    if mono is None:
        return []
    beatRms = np.array([_segmentRmsDb(mono, sampleRate, t0, t1) for t0, t1 in beatSpans], dtype=np.float64)
    clusters, beatVels = _collectBeatChordClusters(notes, beatSpans)
    allVels = [v for bv in beatVels for v in bv]
    if len(allVels) < 4:
        return []
    velP85, globalMedVel = float(np.percentile(allVels, 85)), float(np.median(allVels))
    stats, medImp, madImp = _measureAllBeatImpulses(clusters, mono, sampleRate, beatSpans, beatRms)
    if not stats:
        return []
    out: list[TransientDynamicEvent] = []
    lastBeat = -cooldownBeats - 1
    for k in range(1, len(beatSpans)):
        cl = clusters[k]
        if (k - lastBeat) < cooldownBeats or cl is None or k not in stats:
            continue
        ev = _evaluateTransientCandidate(
            k, cl, stats[k], float(beatSpans[k][0]), beatVels, medImp, madImp, velP85, globalMedVel, leadInstrumentId
        )
        if ev is not None:
            out.append(ev)
            lastBeat = k
    return out
