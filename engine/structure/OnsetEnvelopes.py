from __future__ import annotations

import math

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d

from engine.Schema import NoteEvent


_AUDIO_RMS_FLOOR: float = 5e-4
_CHROMA_REL_RMS_GATE: float = 0.008
_CHROMA_REL_NORM_GATE: float = 0.02
_RAPID_RUN_RESET_GAP_SEC: float = 0.50
_RAPID_LEAP_MIN_IOI_SEC: float = 0.065


def _validateRates(sampleRate: int, fps: int, nFrames: int | None = None) -> tuple[int, int]:
    if isinstance(sampleRate, bool) or not isinstance(sampleRate, (int, np.integer)) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be a positive int, got {sampleRate!r}")
    if isinstance(fps, bool) or not isinstance(fps, (int, np.integer)) or int(fps) <= 0:
        raise ValueError(f"fps must be a positive int, got {fps!r}")
    if nFrames is not None and (isinstance(nFrames, bool) or not isinstance(nFrames, (int, np.integer)) or int(nFrames) < 0):
        raise ValueError(f"nFrames must be a non-negative int, got {nFrames!r}")
    return int(sampleRate), int(fps)


def _sanitizeAudioMono(audio: np.ndarray) -> np.ndarray:
    """Convert 1D or 2D (N, C)/(C, N) audio to finite 1D float32 mono without 2x float64 copies."""
    arr = np.asarray(audio)
    if arr.ndim == 0 or arr.ndim > 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)

    if np.issubdtype(arr.dtype, np.signedinteger):
        arr = arr.astype(np.float32) / np.float32(-np.iinfo(arr.dtype).min)
    elif np.issubdtype(arr.dtype, np.unsignedinteger):
        mid = np.float32(0.5 * float(np.iinfo(arr.dtype).max + 1))
        arr = (arr.astype(np.float32) - mid) / mid
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 2:
        chAxis = 0 if (arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]) else 1
        mono = np.mean(arr, axis=chAxis, dtype=np.float32)
    else:
        mono = arr

    if not bool(np.all(np.isfinite(mono))):
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0, copy=True)
    return mono


def _filterMusicalNotes(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Exclude notes with non-finite or negative timestamps."""
    return [
        n for n in notes
        if math.isfinite(n.onsetSec) and math.isfinite(n.offsetSec) and n.onsetSec >= 0.0
    ]


def _clusterNoteOnsets(
    notes: list[NoteEvent],
    windowSec: float = 0.035,
) -> list[tuple[float, list[NoteEvent]]]:
    cleanNotes = _filterMusicalNotes(notes)
    if not cleanNotes:
        return []
    ordered = sorted(cleanNotes, key=lambda n: (n.onsetSec, n.midiPitch))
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
    sr, fpsInt = _validateRates(sampleRate, fps, nFrames)
    if nFrames == 0:
        return np.zeros(0, dtype=np.float64)
    mono = _sanitizeAudioMono(audio)
    hop = max(1, int(round(sr / float(fpsInt))))
    if len(mono) < 2048 or float(np.max(np.abs(mono))) <= 1e-6:
        return np.zeros(nFrames, dtype=np.float64)
    rawOnset = librosa.onset.onset_strength(
        y=mono, sr=sr, hop_length=hop, lag=1, max_size=3
    ).astype(np.float64)
    # Shift by -0.5*lag frames so first-difference onset peak aligns 0 ms with exact symbolic onsetSec
    tSrc = np.maximum(0.0, (np.arange(len(rawOnset), dtype=np.float64) - 0.5) * (hop / float(sr)))
    tDst = np.arange(nFrames, dtype=np.float64) / float(fpsInt)
    audioEnv = np.interp(tDst, tSrc, rawOnset, left=0.0, right=0.0)
    pos = audioEnv[audioEnv > 1e-6]
    p95 = float(np.percentile(pos, 95)) if pos.size > 0 else 1.0
    return np.clip(audioEnv / max(1e-6, p95), 0.0, 3.0)


def _tagBassClusters(clusters: list[tuple[float, list[NoteEvent]]]) -> tuple[list[bool], list[int]]:
    bassFlags: list[bool] = []
    bassIndices: list[int] = []
    minPitches: list[int] = []
    for ci, (_, grp) in enumerate(clusters):
        hasLhBass = any(n.instrumentId == "piano_lh" and n.midiPitch <= 72 for n in grp)
        minP = min(n.midiPitch for n in grp)
        maxP = max(n.midiPitch for n in grp)
        minPitches.append(minP)
        isB = hasLhBass or minP <= 52 or (minP <= 57 and maxP - minP >= 12)
        bassFlags.append(isB)
        if isB:
            bassIndices.append(ci)
    # Treble-only solo fallback (e.g., violin G3..E6, flute C4..C7): tag lower-register structural roots
    if not bassIndices and minPitches:
        lowCeil = float(np.percentile(minPitches, 35))
        for ci, minP in enumerate(minPitches):
            if float(minP) <= lowCeil:
                bassFlags[ci] = True
                bassIndices.append(ci)
    return bassFlags, bassIndices


def _computeDeepPitchCeil(clusters: list[tuple[float, list[NoteEvent]]], bassIndices: list[int]) -> int:
    if not bassIndices:
        return 48
    bassMins = [min(n.midiPitch for n in clusters[ci][1]) for ci in bassIndices]
    lowest = min(bassMins)
    return 48 if lowest <= 48 else max(lowest + 2, int(round(float(np.percentile(bassMins, 35)))))


def _bassNeighborIois(bi: int, bassIndices: list[int], clusters: list[tuple[float, list[NoteEvent]]]) -> tuple[float, float, float]:
    tC = clusters[bassIndices[bi]][0]
    nBi = len(bassIndices)
    dtPrev = (tC - clusters[bassIndices[bi - 1]][0]) if bi > 0 else 10.0
    dtNext = (clusters[bassIndices[bi + 1]][0] - tC) if (bi + 1 < nBi) else 10.0
    dtNext2 = (clusters[bassIndices[bi + 2]][0] - clusters[bassIndices[bi + 1]][0]) if (bi + 2 < nBi) else 10.0
    return dtPrev, dtNext, dtNext2


def _estimateLocalBassSpb(bi: int, bassIndices: list[int], clusters: list[tuple[float, list[NoteEvent]]]) -> float:
    nBi = len(bassIndices)
    lo = max(0, bi - 10)
    hi = min(nBi - 1, bi + 10)
    beatIois: list[float] = []
    for j in range(lo, hi):
        if j in (bi - 1, bi):
            continue
        dt = clusters[bassIndices[j + 1]][0] - clusters[bassIndices[j]][0]
        if 0.22 <= dt <= 2.20:
            beatIois.append(dt)
    if beatIois:
        return float(np.clip(float(np.median(beatIois)), 0.24, 1.60))
    if bi + 2 < nBi:
        dtNext2 = clusters[bassIndices[bi + 2]][0] - clusters[bassIndices[bi + 1]][0]
        if 0.22 <= dtNext2 <= 2.20:
            return float(np.clip(dtNext2, 0.24, 1.60))
    return 0.50


def _resolvesOctaveOrHarmony(curGrp: list[NoteEvent], nxtGrp: list[NoteEvent]) -> bool:
    curP = [n.midiPitch for n in curGrp]
    nxtP = [n.midiPitch for n in nxtGrp]
    return any(((pN - pC) % 12) in (0, 5, 7) for pC in curP for pN in nxtP)


def _isExpressiveBassPickup(
    bi: int, bassIndices: list[int], clusters: list[tuple[float, list[NoteEvent]]],
    dtPrev: float, dtNext: float, dtNext2: float, localSpb: float,
) -> bool:
    if bi + 1 >= len(bassIndices) or localSpb <= 1e-4:
        return False
    relPrev = dtPrev / localSpb
    relNext = dtNext / localSpb
    relNext2 = dtNext2 / localSpb
    if not (relPrev >= 1.20 and relNext < 0.36 and relNext < 0.35 * relPrev and relNext2 >= 0.22):
        return False
    return _resolvesOctaveOrHarmony(clusters[bassIndices[bi]][1], clusters[bassIndices[bi + 1]][1])


def _isRapidBassLeap(bi: int, bassIndices: list[int], clusters: list[tuple[float, list[NoteEvent]]], dtPrev: float, deepPitchCeil: int) -> bool:
    prevMinP = min(n.midiPitch for n in clusters[bassIndices[bi - 1]][1])
    curMinP = min(n.midiPitch for n in clusters[bassIndices[bi]][1])
    return curMinP <= deepPitchCeil and (prevMinP - curMinP) >= 5 and dtPrev >= _RAPID_LEAP_MIN_IOI_SEC


def _classifySingleBassRole(
    bi: int, bassIndices: list[int], clusters: list[tuple[float, list[NoteEvent]]],
    bassRole: dict[int, str], inRapidRun: bool, deepPitchCeil: int = 48, localSpb: float | None = None,
) -> tuple[str, bool]:
    dtPrev, dtNext, dtNext2 = _bassNeighborIois(bi, bassIndices, clusters)
    if dtPrev >= _RAPID_RUN_RESET_GAP_SEC:
        inRapidRun = False
    if not inRapidRun:
        spb = _estimateLocalBassSpb(bi, bassIndices, clusters) if localSpb is None else max(0.15, float(localSpb))
        stdPickup = dtPrev >= 0.24 and dtNext < 0.20 and dtNext < 0.55 * dtPrev and dtNext2 >= 0.22
        if stdPickup or _isExpressiveBassPickup(bi, bassIndices, clusters, dtPrev, dtNext, dtNext2, spb):
            return "pickup", False
    if bi > 0 and bassRole.get(bassIndices[bi - 1]) == "pickup":
        return "anchor", False
    if dtPrev < 0.22:
        return ("rapid_leap" if _isRapidBassLeap(bi, bassIndices, clusters, dtPrev, deepPitchCeil) else "rapid"), True
    return "anchor", False


def _classifyBassClusterRoles(clusters: list[tuple[float, list[NoteEvent]]]) -> tuple[list[bool], dict[int, str]]:
    """Two-sided look-ahead bass role classifier (`pickup` / `anchor` / `rapid_leap` / `rapid`)."""
    bassFlags, bassIndices = _tagBassClusters(clusters)
    deepPitchCeil = _computeDeepPitchCeil(clusters, bassIndices)
    bassRole: dict[int, str] = {}
    inRapidRun = False
    for bi, ci in enumerate(bassIndices):
        role, inRapidRun = _classifySingleBassRole(bi, bassIndices, clusters, bassRole, inRapidRun, deepPitchCeil=deepPitchCeil)
        bassRole[ci] = role
    return bassFlags, bassRole


def _accumulateBassRole(
    role: str, minPitch: int, prevAnchorPitch: int, deepPitchCeil: int, meanVel: float, chordBoost: float,
) -> tuple[float, float, int]:
    """Compute additive (symBass, symDeep) contribution and next prevAnchorPitch for one bass cluster."""
    if role == "anchor":
        deepRootBoost = 1.25 if minPitch <= (deepPitchCeil - 3) else 1.0
        bassVal = meanVel * chordBoost * 2.6 * deepRootBoost
        leapBonus = 1.45 if (prevAnchorPitch - minPitch) >= 5 else 1.0
        if minPitch <= deepPitchCeil:
            deepVal = meanVel * chordBoost * (1.0 + max(0.0, (deepPitchCeil - minPitch) / 14.0)) * leapBonus
        else:
            deepVal = 0.85 * meanVel * chordBoost if leapBonus > 1.0 else 0.0
        return bassVal, deepVal, minPitch
    if role == "rapid_leap":
        return meanVel * 1.15, 0.70 * meanVel, minPitch
    return (0.40 if role == "pickup" else 0.32) * meanVel, 0.0, prevAnchorPitch


def _accumulateSymbolicEnvelopes(
    clusters: list[tuple[float, list[NoteEvent]]], bassFlags: list[bool], bassRole: dict[int, str], nFrames: int, fps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    symAll = np.zeros(nFrames, dtype=np.float64)
    symBass = np.zeros(nFrames, dtype=np.float64)
    symDeep = np.zeros(nFrames, dtype=np.float64)
    bassIndices = [ci for ci, isB in enumerate(bassFlags) if isB]
    deepPitchCeil = _computeDeepPitchCeil(clusters, bassIndices)
    prevAnchorPitch = deepPitchCeil + 12
    for ci, (tC, grp) in enumerate(clusters):
        idx = int(round(tC * fps))
        if not (0 <= idx < nFrames):
            continue
        meanVel = float(np.mean([n.velocity for n in grp])) / 80.0
        chordBoost = 1.0 + 0.35 * min(4, len(grp) - 1)
        minPitch = min(n.midiPitch for n in grp)
        symAll[idx] += meanVel * chordBoost * (1.8 if bassFlags[ci] else 1.0)
        if not bassFlags[ci]:
            symBass[idx] += meanVel * chordBoost * 1.2 if len(grp) >= 2 else 0.30 * meanVel
            continue
        bassVal, deepVal, prevAnchorPitch = _accumulateBassRole(
            bassRole.get(ci, "anchor"), minPitch, prevAnchorPitch, deepPitchCeil, meanVel, chordBoost
        )
        symBass[idx] += bassVal
        symDeep[idx] += deepVal
    fpsScale = float(fps) / 100.0
    return _smoothAndNormEnv(symAll, 1.8 * fpsScale), _smoothAndNormEnv(symBass, 2.2 * fpsScale), _smoothAndNormEnv(symDeep, 2.5 * fpsScale)


def _smoothAndNormEnv(arr: np.ndarray, sigma: float) -> np.ndarray:
    sm = gaussian_filter1d(arr, sigma=sigma, mode="constant", cval=0.0)
    p95 = float(np.percentile(sm[sm > 1e-6], 95)) if np.any(sm > 1e-6) else 1.0
    return np.clip(sm / max(1e-6, p95), 0.0, 3.0)


def _buildHybridEnvelopes(
    audio: np.ndarray, sampleRate: int, notes: list[NoteEvent] | None = None, fps: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[float, list[NoteEvent]]]]:
    """Build synchronized acoustic + symbolic beat/bass/deep-bass accent envelopes (default 100 Hz)."""
    sr, fpsInt = _validateRates(sampleRate, fps)
    mono = _sanitizeAudioMono(audio)
    cleanNotes = _filterMusicalNotes(notes or [])
    durationSec = len(mono) / float(sr) if len(mono) else 0.0
    if cleanNotes:
        durationSec = max(durationSec, max(n.offsetSec for n in cleanNotes))
    nFrames = max(10, int(math.ceil(durationSec * fpsInt)) + 1)
    audioEnv = _computeAcousticOnsetEnv(mono, sr, nFrames, fpsInt)
    clusters = _clusterNoteOnsets(cleanNotes)
    if not clusters:
        return audioEnv, audioEnv.copy(), audioEnv.copy(), audioEnv, clusters
    bassFlags, bassRole = _classifyBassClusterRoles(clusters)
    symAll, symBass, symDeep = _accumulateSymbolicEnvelopes(clusters, bassFlags, bassRole, nFrames, fpsInt)
    return 0.65 * symAll + 0.35 * audioEnv, 0.75 * symBass + 0.25 * audioEnv, symDeep, audioEnv, clusters


def _buildHarmonicChangeEnvelope(
    audio: np.ndarray,
    sampleRate: int,
    nFrames: int,
    fps: int = 100,
    tuning: float | None = None,
) -> np.ndarray:
    """Compute energy-gated beat-scale harmonic chroma-change novelty curve (hiss-immune & tuning-aware)."""
    sr, fpsInt = _validateRates(sampleRate, fps, nFrames)
    if nFrames == 0:
        return np.zeros(0, dtype=np.float64)
    mono = _sanitizeAudioMono(audio)
    if len(mono) < 4096 or nFrames <= 4:
        return np.zeros(nFrames, dtype=np.float64)
    globalRms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    if globalRms < _AUDIO_RMS_FLOOR:
        return np.zeros(nFrames, dtype=np.float64)

    hop = max(64, int(round(sr * (512.0 / 44100.0) / 64.0)) * 64)
    chroma = librosa.feature.chroma_cqt(
        y=mono, sr=sr, hop_length=hop, norm=None, tuning=tuning
    ).astype(np.float64)
    nChroma = chroma.shape[1]
    if nChroma < 4:
        return np.zeros(nFrames, dtype=np.float64)

    frameLen = max(2 * hop, 1024)
    frameRms = librosa.feature.rms(y=mono, frame_length=frameLen, hop_length=hop, center=True)[0].astype(np.float64)
    if len(frameRms) < nChroma:
        frameRms = np.pad(frameRms, (0, nChroma - len(frameRms)))
    else:
        frameRms = frameRms[:nChroma]

    sigmaFrames = max(1.0, 0.035 * (float(sr) / float(hop)))
    chromaSm = gaussian_filter1d(chroma, sigma=sigmaFrames, axis=1, mode="nearest")
    chromaNorm = np.linalg.norm(chromaSm, axis=0)
    peakRms = float(np.percentile(frameRms, 95))
    p95Norm = float(np.percentile(chromaNorm, 95))
    active = (frameRms >= max(peakRms * _CHROMA_REL_RMS_GATE, _AUDIO_RMS_FLOOR)) & (
        chromaNorm >= max(p95Norm * _CHROMA_REL_NORM_GATE, 1e-4)
    )
    if int(np.sum(active)) < 2:
        return np.zeros(nFrames, dtype=np.float64)

    chromaU = np.where(active[None, :], chromaSm / np.maximum(chromaNorm[None, :], 1e-9), 0.0)
    pairActive = active[:-1] & active[1:]
    rawDiff = np.linalg.norm(np.diff(chromaU, axis=1), axis=0)
    diff = np.concatenate([[0.0], np.where(pairActive, rawDiff, 0.0)])

    tFrame = np.arange(nChroma, dtype=np.float64) * (hop / float(sr))
    tDiff = np.maximum(0.0, (np.arange(nChroma, dtype=np.float64) - 0.5) * (hop / float(sr)))
    tDst = np.arange(nFrames, dtype=np.float64) / float(fpsInt)
    envH = np.interp(tDst, tDiff, diff, left=0.0, right=0.0)
    activeDst = np.interp(tDst, tFrame, active.astype(np.float64), left=0.0, right=0.0) >= 0.5
    envH = np.where(activeDst, envH, 0.0)

    pos = envH[envH > 1e-6]
    p95 = float(np.percentile(pos, 95)) if pos.size > 0 else 1.0
    return np.clip(envH / max(1e-6, p95), 0.0, 3.0)


def _extractOnsetTimes(clusters: list[tuple[float, list[NoteEvent]]], audioEnv: np.ndarray, fps: int) -> np.ndarray:
    if clusters:
        return np.array([c[0] for c in clusters], dtype=np.float64)
    thr = float(np.percentile(audioEnv[audioEnv > 0], 60)) if np.any(audioEnv > 0) else 0.2
    minSepFrames = max(1, int(round(0.08 * float(fps))))
    peaks: list[int] = []
    for k in range(2, len(audioEnv) - 2):
        v = audioEnv[k]
        if v >= thr and v >= audioEnv[k - 1] and v >= audioEnv[k + 1] and (not peaks or (k - peaks[-1]) >= minSepFrames):
            peaks.append(k)
    return np.array(peaks, dtype=np.float64) / float(fps)


def _refineRegimeCliffTime(cTimes: np.ndarray, tCand: float) -> float:
    nearIdx = np.where((cTimes >= tCand - 2.5) & (cTimes <= tCand + 2.5))[0]
    if len(nearIdx) < 3:
        return tCand
    bestCliff = 0.0
    bestCi = -1
    bestSlowToFast = False
    bestIoiB = 0.25
    for ci in nearIdx:
        if ci < 2 or ci + 3 >= len(cTimes):
            continue
        ioiB = float(np.median(np.diff(cTimes[max(0, ci - 3) : ci + 1])))
        ioiA = float(np.median(np.diff(cTimes[ci : min(len(cTimes), ci + 5)])))
        ratio = max(ioiB / max(0.03, ioiA), ioiA / max(0.03, ioiB))
        if ratio > bestCliff:
            bestCliff = ratio
            bestCi = int(ci)
            bestSlowToFast = ioiB > ioiA
            bestIoiB = ioiB
    if bestCi < 1:
        return tCand
    if bestSlowToFast:
        while (
            bestCi >= 2
            and (cTimes[bestCi] - cTimes[bestCi - 1]) <= 0.35
            and (cTimes[bestCi - 1] - cTimes[bestCi - 2]) >= 0.65
        ):
            bestCi -= 1
    else:
        while (
            bestCi + 2 < len(cTimes)
            and (cTimes[bestCi + 1] - cTimes[bestCi]) <= max(0.35, 1.8 * bestIoiB)
            and (cTimes[bestCi + 2] - cTimes[bestCi + 1]) >= max(0.45, 2.2 * bestIoiB)
        ):
            bestCi += 1
    return float(cTimes[bestCi])


def _computeDensityJumpScores(cTimes: np.ndarray, tGrid: np.ndarray, win: float = 4.0) -> np.ndarray:
    """Vectorized O(G log N) density-jump scoring via np.searchsorted."""
    if len(cTimes) < 2 or len(tGrid) == 0:
        return np.zeros(len(tGrid), dtype=np.float64)
    activeStart = float(cTimes[0])
    activeEnd = float(cTimes[-1])
    span = activeEnd - activeStart
    headMargin = min(win, max(2.5, 0.15 * span))
    tailMargin = min(12.0, 0.15 * span) if span >= 30.0 else headMargin
    valid = (tGrid >= activeStart + headMargin) & (tGrid <= activeEnd - tailMargin)

    cLeft = np.searchsorted(cTimes, tGrid - win, side="left")
    cMid = np.searchsorted(cTimes, tGrid, side="left")
    cRight = np.searchsorted(cTimes, tGrid + win, side="left")
    rPrev = (cMid - cLeft).astype(np.float64) / win
    rNext = (cRight - cMid).astype(np.float64) / win

    ratio = np.maximum(rNext / np.maximum(0.35, rPrev), rPrev / np.maximum(0.35, rNext))
    hiRate = np.maximum(rPrev, rNext)
    strongJump = valid & (hiRate >= 3.0) & (ratio >= 3.0)

    winLong = max(win * 2.0, 8.0)
    cLeftL = np.searchsorted(cTimes, tGrid - winLong, side="left")
    cRightL = np.searchsorted(cTimes, tGrid + winLong, side="left")
    rPrevL = (cMid - cLeftL).astype(np.float64) / winLong
    rNextL = (cRightL - cMid).astype(np.float64) / winLong
    ratioL = np.maximum(rNextL / np.maximum(0.35, rPrevL), rPrevL / np.maximum(0.35, rNextL))
    hiRateL = np.maximum(rPrevL, rNextL)
    sustainedJump = valid & (hiRate >= 1.8) & (ratio >= 2.2) & (hiRateL >= 1.7) & (ratioL >= 1.9)
    return np.where(strongJump | sustainedJump, ratio, 0.0)


def _isRealRegimeTransition(cTimes: np.ndarray, tSplit: float) -> bool:
    """Confirm genuine tempo/texture change across tSplit by ignoring grand-pause gaps >= 2.0 s."""
    k = int(np.searchsorted(cTimes, tSplit, side="left"))
    leftIois = np.diff(cTimes[max(0, k - 8) : k])
    rightIois = np.diff(cTimes[k : min(len(cTimes), k + 8)])
    leftMus = leftIois[(leftIois > 0.0) & (leftIois < 2.0)]
    rightMus = rightIois[(rightIois > 0.0) & (rightIois < 2.0)]
    if leftMus.size < 2 or rightMus.size < 2:
        return False
    medL = float(np.median(leftMus))
    medR = float(np.median(rightMus))
    return max(medL / max(0.03, medR), medR / max(0.03, medL)) >= 2.2


def _detectMacroRegimes(
    durationSec: float, clusters: list[tuple[float, list[NoteEvent]]], audioEnv: np.ndarray, fps: int = 100,
) -> list[tuple[float, float, float]]:
    """Detect sharp structural tempo/texture regime transitions (e.g. Lento -> Allegro)."""
    if not math.isfinite(float(durationSec)) or float(durationSec) <= 0.0:
        return []
    step = 0.25
    tGrid = np.arange(0.0, durationSec, step, dtype=np.float64)
    if durationSec < 12.0 or len(tGrid) < 32:
        nOnsets = len(clusters) if clusters else len(_extractOnsetTimes(clusters, audioEnv, fps))
        return [(0.0, durationSec, nOnsets / max(1.0, durationSec))]
    cTimes = np.sort(_extractOnsetTimes(clusters, audioEnv, fps))
    if len(cTimes) < 8:
        return [(0.0, durationSec, len(cTimes) / max(1.0, durationSec))]
    scoresWork = _computeDensityJumpScores(cTimes, tGrid, win=4.0)
    boundaries: list[float] = []
    minSepSec = 10.0
    while True:
        bestI = int(np.argmax(scoresWork))
        if scoresWork[bestI] < 2.2:
            break
        tExact = _refineRegimeCliffTime(cTimes, float(tGrid[bestI]))
        accepted = (
            2.0 <= tExact <= durationSec - 2.0
            and _isRealRegimeTransition(cTimes, tExact)
            and all(abs(tExact - b) >= minSepSec for b in boundaries)
        )
        if accepted:
            boundaries.append(tExact)
            rad = int(minSepSec / step)
            cIdx = int(round(tExact / step))
            scoresWork[max(0, cIdx - rad) : min(len(scoresWork), cIdx + rad + 1)] = 0.0
        else:
            rad = int(2.0 / step)
            for cIdx in (bestI, int(round(tExact / step))):
                scoresWork[max(0, cIdx - rad) : min(len(scoresWork), cIdx + rad + 1)] = 0.0
        scoresWork[bestI] = 0.0
    boundaries.sort()
    pts = [0.0] + boundaries + [durationSec]
    regimes = [(a, b, len(cTimes[(cTimes >= a) & (cTimes < b)]) / max(1.0, b - a)) for a, b in zip(pts[:-1], pts[1:])]
    return regimes or [(0.0, durationSec, len(cTimes) / max(1.0, durationSec))]


def _extractPrimaryAnchors(arr: np.ndarray, minBeatDt: float) -> list[float]:
    prim: list[float] = [float(arr[0])]
    i = 1
    n = len(arr)
    while i < n:
        dtPrev = float(arr[i]) - prim[-1]
        if i + 1 < n:
            dtNext = float(arr[i + 1]) - float(arr[i])
            totalSpan = float(arr[i + 1]) - prim[-1]
            if dtNext < 0.40 and dtNext < 0.48 * max(0.05, dtPrev) and 0.55 <= totalSpan <= 1.95:
                i += 1
                continue
        if dtPrev >= minBeatDt:
            prim.append(float(arr[i]))
        i += 1
    return prim


def _coalesceSparseBeatAnchors(cT: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop decorative dotted-16th pickups and subdivide sustained half/whole notes into virtual quarter beats."""
    arr = np.asarray(cT, dtype=np.float64).ravel()
    arr = np.sort(arr[np.isfinite(arr)])
    if len(arr) < 2:
        return arr, np.array([], dtype=np.float64)

    posDiffs = np.diff(arr)
    posDiffs = posDiffs[posDiffs >= 0.08]
    if posDiffs.size == 0:
        return arr[:1], np.array([], dtype=np.float64)
    minBeatDt = max(0.25, min(0.38, 0.75 * float(np.median(posDiffs))))

    prim = _extractPrimaryAnchors(arr, minBeatDt)
    if len(prim) < 2:
        return np.array(prim, dtype=np.float64), np.array([], dtype=np.float64)

    rawIois = np.diff(np.array(prim, dtype=np.float64))
    typical = rawIois[(rawIois >= 0.28) & (rawIois <= 1.85)]
    medBeat = max(0.28, min(1.75, float(np.median(typical)) if len(typical) >= 2 else float(np.median(rawIois))))

    expanded: list[float] = [prim[0]]
    subIois: list[float] = []
    prevBeatDt = medBeat
    for k in range(len(prim) - 1):
        t0 = prim[k]
        t1 = prim[k + 1]
        dt = t1 - t0
        localRef = max(medBeat, min(prevBeatDt, 1.35 * medBeat)) if medBeat >= 0.70 else 0.5 * (medBeat + min(prevBeatDt, 1.25 * medBeat))
        if (k < len(prim) - 2) and (1.65 * localRef <= dt <= 24.0 * localRef):
            # Cap single unbroken hold at 4 beats (1 whole-note bar) so fermatas/adagio holds never explode into phantom bars.
            nSub = max(2, min(4, int(round(dt / localRef))))
            step = dt / float(nSub)
            inTempoBand = 0.65 * medBeat <= step <= 1.35 * medBeat
            for s in range(1, nSub):
                expanded.append(t0 + s * step)
                if inTempoBand:
                    subIois.append(step)
            expanded.append(t1)
            if inTempoBand:
                subIois.append(step)
                prevBeatDt = step
        else:
            expanded.append(t1)
            if 0.65 * medBeat <= dt <= 1.35 * medBeat:
                subIois.append(dt)
                prevBeatDt = dt
    return np.array(expanded, dtype=np.float64), np.array(subIois, dtype=np.float64)
