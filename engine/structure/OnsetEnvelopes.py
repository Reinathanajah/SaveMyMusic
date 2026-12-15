from __future__ import annotations

import math

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d

from engine.Schema import NoteEvent


def _clusterNoteOnsets(
    notes: list[NoteEvent],
    windowSec: float = 0.035,
) -> list[tuple[float, list[NoteEvent]]]:
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.onsetSec, n.midiPitch))
    clusters: list[tuple[float, list[NoteEvent]]] = []
    cur: list[NoteEvent] = [ordered[0]]
    t0 = ordered[0].onsetSec
    for n in ordered[1:]:
        if n.onsetSec - t0 <= windowSec:
            cur.append(n)
        else:
            clusters.append((float(np.mean([x.onsetSec for x in cur])), cur))
            cur = [n]
            t0 = n.onsetSec
    clusters.append((float(np.mean([x.onsetSec for x in cur])), cur))
    return clusters


def _computeAcousticOnsetEnv(audio: np.ndarray, sampleRate: int, nFrames: int, fps: int) -> np.ndarray:
    hop = max(1, int(round(sampleRate / float(fps))))
    if len(audio) < 2048 or float(np.max(np.abs(audio))) <= 1e-6:
        return np.zeros(nFrames, dtype=np.float64)
    rawOnset = librosa.onset.onset_strength(
        y=audio.astype(np.float32, copy=False), sr=sampleRate, hop_length=hop, lag=2, max_size=3
    ).astype(np.float64)
    tSrc = np.arange(len(rawOnset), dtype=np.float64) * (hop / float(sampleRate))
    tDst = np.arange(nFrames, dtype=np.float64) / float(fps)
    audioEnv = np.interp(tDst, tSrc, rawOnset, left=0.0, right=0.0)
    p95 = float(np.percentile(audioEnv[audioEnv > 0], 95)) if np.any(audioEnv > 0) else 1.0
    return np.clip(audioEnv / max(1e-6, p95), 0.0, 3.0)


def _tagBassClusters(clusters: list[tuple[float, list[NoteEvent]]]) -> tuple[list[bool], list[int]]:
    bassFlags: list[bool] = []
    bassIndices: list[int] = []
    for ci, (_, grp) in enumerate(clusters):
        hasLhBass = any(n.instrumentId == "piano_lh" and n.midiPitch <= 72 for n in grp)
        minP, maxP = min(n.midiPitch for n in grp), max(n.midiPitch for n in grp)
        isB = hasLhBass or minP <= 52 or (minP <= 57 and maxP - minP >= 12)
        bassFlags.append(isB)
        if isB:
            bassIndices.append(ci)
    return bassFlags, bassIndices


def _bassNeighborIois(
    bi: int,
    bassIndices: list[int],
    clusters: list[tuple[float, list[NoteEvent]]],
) -> tuple[float, float, float]:
    tC = clusters[bassIndices[bi]][0]
    nBi = len(bassIndices)
    dtPrev = (tC - clusters[bassIndices[bi - 1]][0]) if bi > 0 else 10.0
    dtNext = (clusters[bassIndices[bi + 1]][0] - tC) if (bi + 1 < nBi) else 10.0
    dtNext2 = (clusters[bassIndices[bi + 2]][0] - clusters[bassIndices[bi + 1]][0]) if (bi + 2 < nBi) else 10.0
    return dtPrev, dtNext, dtNext2


def _classifySingleBassRole(
    bi: int,
    bassIndices: list[int],
    clusters: list[tuple[float, list[NoteEvent]]],
    bassRole: dict[int, str],
    inRapidRun: bool,
) -> tuple[str, bool]:
    dtPrev, dtNext, dtNext2 = _bassNeighborIois(bi, bassIndices, clusters)
    if (not inRapidRun) and dtPrev >= 0.24 and dtNext < 0.20 and dtNext < 0.55 * dtPrev and dtNext2 >= 0.22:
        return "pickup", False
    if bi > 0 and bassRole.get(bassIndices[bi - 1]) == "pickup":
        return "anchor", False
    if dtPrev < 0.22:
        prevMinP = min(n.midiPitch for n in clusters[bassIndices[bi - 1]][1])
        curMinP = min(n.midiPitch for n in clusters[bassIndices[bi]][1])
        return ("rapid_leap" if (curMinP <= 48 and (prevMinP - curMinP) >= 5 and dtPrev >= 0.14) else "rapid"), True
    return "anchor", False


def _classifyBassClusterRoles(
    clusters: list[tuple[float, list[NoteEvent]]],
) -> tuple[list[bool], dict[int, str]]:
    """Two-sided look-ahead bass role classifier (`pickup` / `anchor` / `rapid_leap` / `rapid`)."""
    bassFlags, bassIndices = _tagBassClusters(clusters)
    bassRole: dict[int, str] = {}
    inRapidRun = False
    for bi, ci in enumerate(bassIndices):
        role, inRapidRun = _classifySingleBassRole(bi, bassIndices, clusters, bassRole, inRapidRun)
        bassRole[ci] = role
    return bassFlags, bassRole


def _accumulateSymbolicEnvelopes(
    clusters: list[tuple[float, list[NoteEvent]]],
    bassFlags: list[bool],
    bassRole: dict[int, str],
    nFrames: int,
    fps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    symAll = np.zeros(nFrames, dtype=np.float64)
    symBass = np.zeros(nFrames, dtype=np.float64)
    symDeep = np.zeros(nFrames, dtype=np.float64)

    prevAnchorPitch = 60
    for ci, (tC, grp) in enumerate(clusters):
        idx = int(round(tC * fps))
        if not (0 <= idx < nFrames):
            continue
        meanVel = float(np.mean([n.velocity for n in grp])) / 80.0
        chordBoost = 1.0 + 0.35 * min(4, len(grp) - 1)
        minPitch = min(n.midiPitch for n in grp)
        symAll[idx] = max(symAll[idx], meanVel * chordBoost * (1.8 if bassFlags[ci] else 1.0))

        if not bassFlags[ci]:
            symBass[idx] = max(symBass[idx], meanVel * chordBoost * 1.2 if len(grp) >= 2 else 0.30 * meanVel)
            continue

        role = bassRole.get(ci, "anchor")
        if role == "anchor":
            deepRootBoost = 1.25 if minPitch <= 45 else 1.0
            symBass[idx] = max(symBass[idx], meanVel * chordBoost * 2.6 * deepRootBoost)
            leapBonus = 1.45 if (prevAnchorPitch - minPitch) >= 5 else 1.0
            if minPitch <= 48:
                regW = 1.0 + max(0.0, (48 - minPitch) / 14.0)
                symDeep[idx] = max(symDeep[idx], meanVel * chordBoost * regW * leapBonus)
            elif leapBonus > 1.0:
                symDeep[idx] = max(symDeep[idx], 0.85 * meanVel * chordBoost)
            prevAnchorPitch = minPitch
        elif role == "rapid_leap":
            symBass[idx] = max(symBass[idx], meanVel * 1.15)
            symDeep[idx] = max(symDeep[idx], 0.70 * meanVel)
            prevAnchorPitch = minPitch
        else:
            symBass[idx] = max(symBass[idx], (0.40 if role == "pickup" else 0.32) * meanVel)

    return _smoothAndNormEnv(symAll, 1.8), _smoothAndNormEnv(symBass, 2.2), _smoothAndNormEnv(symDeep, 2.5)


def _smoothAndNormEnv(arr: np.ndarray, sigma: float) -> np.ndarray:
    sm = gaussian_filter1d(arr, sigma=sigma)
    p95 = float(np.percentile(sm[sm > 0.01], 95)) if np.any(sm > 0.01) else 1.0
    return np.clip(sm / max(1e-6, p95), 0.0, 3.0)


def _buildHybridEnvelopes(
    audio: np.ndarray,
    sampleRate: int,
    notes: list[NoteEvent] | None = None,
    fps: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[float, list[NoteEvent]]]]:
    """Build 100 Hz (10 ms) synchronized acoustic + symbolic beat/bass/deep-bass accent envelopes."""
    durationSec = len(audio) / float(sampleRate) if len(audio) else 0.0
    if notes:
        durationSec = max(durationSec, max(n.offsetSec for n in notes))
    nFrames = max(10, int(math.ceil(durationSec * fps)) + 1)

    audioEnv = _computeAcousticOnsetEnv(audio, sampleRate, nFrames, fps)
    clusters = _clusterNoteOnsets(notes or [])
    if not clusters:
        return audioEnv, audioEnv.copy(), audioEnv.copy(), audioEnv, clusters

    bassFlags, bassRole = _classifyBassClusterRoles(clusters)
    symAll, symBass, symDeep = _accumulateSymbolicEnvelopes(clusters, bassFlags, bassRole, nFrames, fps)
    return 0.65 * symAll + 0.35 * audioEnv, 0.75 * symBass + 0.25 * audioEnv, symDeep, audioEnv, clusters


def _buildHarmonicChangeEnvelope(
    audio: np.ndarray,
    sampleRate: int,
    nFrames: int,
    fps: int = 100,
) -> np.ndarray:
    """Compute 100 Hz beat-scale harmonic chroma-change novelty curve."""
    if len(audio) < 4096 or float(np.max(np.abs(audio))) < 1e-6 or nFrames <= 4:
        return np.zeros(nFrames, dtype=np.float64)
    hop = 512
    chroma = librosa.feature.chroma_cqt(y=audio.astype(np.float32, copy=False), sr=sampleRate, hop_length=hop).astype(np.float64)
    if chroma.shape[1] < 4:
        return np.zeros(nFrames, dtype=np.float64)
    chromaSm = gaussian_filter1d(chroma, sigma=3.0, axis=1)
    chromaU = chromaSm / (np.linalg.norm(chromaSm, axis=0, keepdims=True) + 1e-9)
    diff = np.concatenate([[0.0], np.linalg.norm(np.diff(chromaU, axis=1), axis=0)])
    tSrc = np.arange(len(diff), dtype=np.float64) * (hop / float(sampleRate))
    tDst = np.arange(nFrames, dtype=np.float64) / float(fps)
    envH = np.interp(tDst, tSrc, diff, left=0.0, right=0.0)
    p95 = float(np.percentile(envH[envH > 0], 95)) if np.any(envH > 0) else 1.0
    return np.clip(envH / max(1e-6, p95), 0.0, 3.0)


def _extractOnsetTimes(clusters: list[tuple[float, list[NoteEvent]]], audioEnv: np.ndarray, fps: int) -> np.ndarray:
    if clusters:
        return np.array([c[0] for c in clusters], dtype=np.float64)
    thr = float(np.percentile(audioEnv[audioEnv > 0], 60)) if np.any(audioEnv > 0) else 0.2
    peaks: list[int] = []
    for k in range(2, len(audioEnv) - 2):
        v = audioEnv[k]
        if v >= thr and v >= audioEnv[k - 1] and v >= audioEnv[k + 1] and (not peaks or (k - peaks[-1]) >= 8):
            peaks.append(k)
    return np.array(peaks, dtype=np.float64) / float(fps)


def _refineRegimeCliffTime(cTimes: np.ndarray, tCand: float) -> float:
    nearIdx = np.where((cTimes >= tCand - 2.5) & (cTimes <= tCand + 2.5))[0]
    if len(nearIdx) < 3:
        return tCand
    bestCliff, bestCi = 0.0, -1
    for ci in nearIdx:
        if ci < 2 or ci + 3 >= len(cTimes):
            continue
        ioiB = float(np.median(np.diff(cTimes[max(0, ci - 3) : ci + 1])))
        ioiA = float(np.median(np.diff(cTimes[ci : min(len(cTimes), ci + 5)])))
        ratio = max(ioiB / max(0.03, ioiA), ioiA / max(0.03, ioiB))
        if ratio > bestCliff:
            bestCliff, bestCi = ratio, int(ci)
    if bestCi < 1:
        return tCand
    while bestCi >= 2 and (cTimes[bestCi] - cTimes[bestCi - 1]) <= 0.35 and (cTimes[bestCi - 1] - cTimes[bestCi - 2]) >= 0.65:
        bestCi -= 1
    return float(cTimes[bestCi])


def _computeDensityJumpScores(cTimes: np.ndarray, tGrid: np.ndarray, win: float = 4.0) -> np.ndarray:
    activeStart, activeEnd = float(cTimes[0]), float(cTimes[-1])
    jumpScores = np.zeros(len(tGrid), dtype=np.float64)
    for idx, t in enumerate(tGrid):
        if t < activeStart + 5.0 or t > activeEnd - 14.0:
            continue
        rPrev = float(np.sum((cTimes >= t - win) & (cTimes < t))) / win
        rNext = float(np.sum((cTimes >= t) & (cTimes < t + win))) / win
        if rPrev < 2.0 and rNext >= 4.5 and (rNext / max(0.35, rPrev)) >= 3.0:
            jumpScores[idx] = rNext / max(0.35, rPrev)
        elif rNext < 2.0 and rPrev >= 4.5 and (rPrev / max(0.35, rNext)) >= 3.0:
            jumpScores[idx] = rPrev / max(0.35, rNext)
    return jumpScores


def _detectMacroRegimes(
    durationSec: float,
    clusters: list[tuple[float, list[NoteEvent]]],
    audioEnv: np.ndarray,
    fps: int = 100,
) -> list[tuple[float, float, float]]:
    """Detect sharp structural tempo/texture regime transitions (e.g. Lento -> Allegro)."""
    step = 0.25
    tGrid = np.arange(0.0, durationSec, step, dtype=np.float64)
    if durationSec < 12.0 or len(tGrid) < 32:
        return [(0.0, durationSec, len(clusters) / max(1.0, durationSec))]

    cTimes = _extractOnsetTimes(clusters, audioEnv, fps)
    if len(cTimes) < 8:
        return [(0.0, durationSec, len(cTimes) / max(1.0, durationSec))]

    scoresWork = _computeDensityJumpScores(cTimes, tGrid, win=4.0)
    boundaries: list[float] = []
    minSepSec = 10.0
    while True:
        bestI = int(np.argmax(scoresWork))
        if scoresWork[bestI] < 3.0:
            break
        tExact = _refineRegimeCliffTime(cTimes, float(tGrid[bestI]))
        if all(abs(tExact - b) >= minSepSec for b in boundaries):
            boundaries.append(tExact)
        scoresWork[max(0, bestI - int(minSepSec / step)) : min(len(scoresWork), bestI + int(minSepSec / step) + 1)] = 0.0

    boundaries.sort()
    pts = [0.0] + boundaries + [durationSec]
    regimes: list[tuple[float, float, float]] = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a < 2.0:
            continue
        segC = cTimes[(cTimes >= a) & (cTimes < b)]
        span = max(1.0, float(segC[-1] - segC[0]) if len(segC) >= 2 else (b - a))
        regimes.append((a, b, len(segC) / span))
    return regimes or [(0.0, durationSec, len(cTimes) / max(1.0, durationSec))]


def _coalesceSparseBeatAnchors(cT: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop decorative dotted-16th pickups and subdivide sustained half-notes into virtual quarter beats."""
    if len(cT) < 2:
        return cT, np.array([], dtype=np.float64)

    prim: list[float] = [float(cT[0])]
    i, n = 1, len(cT)
    while i < n:
        dtPrev = float(cT[i]) - prim[-1]
        if i + 1 < n:
            dtNext = float(cT[i + 1]) - float(cT[i])
            totalSpan = float(cT[i + 1]) - prim[-1]
            if dtNext < 0.40 and dtNext < 0.48 * max(0.05, dtPrev) and 0.55 <= totalSpan <= 1.95:
                i += 1
                continue
        if dtPrev >= 0.38:
            prim.append(float(cT[i]))
        i += 1

    if len(prim) < 2:
        return np.array(prim, dtype=np.float64), np.array([], dtype=np.float64)

    rawIois = np.diff(np.array(prim, dtype=np.float64))
    typical = rawIois[(rawIois >= 0.55) & (rawIois <= 1.85)]
    medBeat = max(0.55, min(1.75, float(np.median(typical)) if len(typical) >= 2 else float(np.median(rawIois))))

    expanded: list[float] = [prim[0]]
    subIois: list[float] = []
    prevBeatDt = medBeat
    for k in range(len(prim) - 1):
        t0, t1 = prim[k], prim[k + 1]
        dt = t1 - t0
        localRef = max(medBeat, prevBeatDt)
        if 1.72 * localRef <= dt <= 3.75 * localRef:
            nSub = max(2, min(4, int(round(dt / localRef))))
            step = dt / float(nSub)
            for s in range(1, nSub):
                expanded.append(t0 + s * step)
                subIois.append(step)
            expanded.append(t1)
            subIois.append(step)
            prevBeatDt = step
        else:
            expanded.append(t1)
            if 0.45 <= dt <= 2.30:
                subIois.append(dt)
                prevBeatDt = dt
    return np.array(expanded, dtype=np.float64), np.array(subIois, dtype=np.float64)
