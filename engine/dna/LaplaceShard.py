from __future__ import annotations

import math

import librosa
import numpy as np

from engine.Config import CQTConfig
from engine.dna.Schema import LaplaceComplexShard
from engine.Schema import DeTailRecord, NoteEvent
from engine.spectral.CQTNMF import computePhaseInvariantCqt


def _findAttackPeakIdx(smooth: np.ndarray, peakVal: float, frameSec: float) -> int:
    minTailFrames = max(4, int(round(0.35 / frameSec)))
    searchEnd = max(1, len(smooth) - minTailFrames)
    thresh = 0.65 * peakVal

    peakIdx = int(np.argmax(smooth[:searchEnd]))
    # Prefer the first local maximum above `thresh` within the bar body
    for i in range(1, max(2, searchEnd - 1)):
        if smooth[i] >= thresh and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            return i
    return peakIdx


def _truncateDecaySegment(seg: np.ndarray, anchorVal: float, floor: float) -> np.ndarray:
    """
    Truncate at either:
      (a) decay completion (envelope drops below 6% of anchor = -24 dB) so silent rest
          frames after a short staccato note do not flatten the exponential slope, OR
      (b) a subsequent re-attack surge (valley -> rise > 1.8x).
    """
    minSoFar = seg[0]
    cut = len(seg)
    for i in range(2, len(seg)):
        if seg[i] <= floor:
            cut = i + 1  # include this floor-crossing sample as the endpoint of decay
            break
        if seg[i] < minSoFar:
            minSoFar = seg[i]
        elif seg[i] > max(minSoFar * 1.8, anchorVal * 0.35) and minSoFar < anchorVal * 0.50:
            cut = i
            break
    return seg[: max(3, cut)]


def _estimateBandDampingSigma(env: np.ndarray, frameSec: float) -> float:
    """
    Estimate exponential decay damping rate sigma <= 0 (in 1/s) from a harmonic band's
    non-negative magnitude envelope env(t) by fitting ln(env) over post-peak frames.
    Crisp staccato/plucked decay -> steep negative sigma (e.g. -6 to -18 1/s).
    Sustained legato hold -> near-zero sigma (e.g. -0.1 to -1.8 1/s).
    """
    if len(env) < 5:
        return 0.0
    # Light 3-frame smoothing removes vibrato ripple without blurring staccato decay
    kernel = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    smooth = np.convolve(env.astype(np.float64), kernel, mode="same")

    peakVal = float(np.max(smooth))
    if peakVal < 1e-6:
        return 0.0

    # Anchor on the first prominent attack peak that leaves >= 0.35 s inside the bar
    # so sustained legato notes do not accidentally anchor on an end-of-bar release fadeout.
    peakIdx = _findAttackPeakIdx(smooth, peakVal, frameSec)
    anchorVal = float(smooth[peakIdx])
    if anchorVal < 1e-6:
        return 0.0

    tail = smooth[peakIdx:]
    if len(tail) < 3:
        return 0.0

    maxFrames = min(len(tail), max(4, int(round(0.55 / frameSec))))
    floor = anchorVal * 0.06
    seg = _truncateDecaySegment(tail[:maxFrames], anchorVal, floor)

    y = np.log(np.maximum(seg, floor * 0.5))
    t = np.arange(len(seg), dtype=np.float64) * frameSec
    t0 = t - np.mean(t)
    denom = float(np.dot(t0, t0))
    if denom < 1e-9:
        return 0.0
    slope = float(np.dot(t0, y - np.mean(y)) / denom)
    return round(float(np.clip(slope, -18.0, 0.0)), 4)


def _estimateBandVibratoDomega(
    V: np.ndarray,
    centerBin: int,
    binsPerOctave: int,
) -> float:
    """
    Phase-invariant instantaneous frequency modulation estimate (in semitones RMS)
    computed from local sub-semitone CQT centroid motion across +-2 bins around `center_bin`.
    """
    lo = max(0, centerBin - 2)
    hi = min(V.shape[0], centerBin + 3)
    patch = V[lo:hi, :]
    if patch.shape[0] < 3 or patch.shape[1] < 4:
        return 0.0

    colSum = np.sum(patch, axis=0)
    peakSum = float(np.max(colSum))
    if peakSum < 1e-6:
        return 0.0
    active = colSum >= (0.35 * peakSum)
    if int(np.sum(active)) < 4:
        return 0.0

    offsets = np.arange(lo, hi, dtype=np.float64) - float(centerBin)
    centroids = (offsets @ patch[:, active]) / (colSum[active] + 1e-12)
    # Convert CQT bin RMS motion to semitones (3 bins = 1 semitone at bins_per_octave=36)
    binsPerSt = binsPerOctave / 12.0
    stStd = float(np.std(centroids) / max(1e-6, binsPerSt))
    return round(float(np.clip(stStd, 0.0, 1.0)), 4)


def _resolveCqtMatrix(
    barAudio: np.ndarray | None,
    ccfg: CQTConfig,
    precomputedCqt: np.ndarray | None,
) -> np.ndarray | None:
    if precomputedCqt is not None:
        return precomputedCqt if precomputedCqt.shape[1] >= 3 else None
    if barAudio is None or len(barAudio) < 512 or float(np.max(np.abs(barAudio))) < 1e-5:
        return None
    V = computePhaseInvariantCqt(barAudio, ccfg)
    return V if V.shape[1] >= 3 else None


def _estimateLeadF0(
    barNotes: list[NoteEvent],
    V: np.ndarray,
    ccfg: CQTConfig,
    fmin: float,
) -> float:
    if barNotes:
        lead = max(barNotes, key=lambda n: (n.durationSec * (n.velocity / 127.0), n.confidence))
        return float(librosa.midi_to_hz(lead.midiPitch))
    freqs = librosa.cqt_frequencies(ccfg.nBins, fmin=fmin, bins_per_octave=ccfg.binsPerOctave)
    return float(freqs[int(np.argmax(np.mean(V, axis=1)))])


def _extractHarmonicBands(
    V: np.ndarray,
    f0: float,
    ccfg: CQTConfig,
    fmin: float,
    frameSec: float,
) -> tuple[list[float], list[float], list[float]]:
    rawMags: list[float] = []
    sigmas: list[float] = []
    domegas: list[float] = []
    for k in range(1, 9):
        fk = f0 * k
        bIdx = int(round(ccfg.binsPerOctave * math.log2(max(1.0, fk) / fmin)))
        if 0 <= bIdx < V.shape[0]:
            lo = max(0, bIdx - 1)
            hi = min(V.shape[0], bIdx + 2)
            envK = np.max(V[lo:hi, :], axis=0)
            magK = float(np.percentile(envK, 80))
            sigK = _estimateBandDampingSigma(envK, frameSec)
            domK = _estimateBandVibratoDomega(V, bIdx, ccfg.binsPerOctave)
        else:
            magK = 0.0
            sigK = 0.0
            domK = 0.0
        rawMags.append(magK)
        sigmas.append(sigK)
        domegas.append(domK)
    return rawMags, sigmas, domegas


def _computeOnsetSharpness(V: np.ndarray) -> float:
    flux = np.sum(np.maximum(0.0, np.diff(V, axis=1)), axis=0)
    meanFlux = float(np.mean(flux)) if len(flux) else 0.0
    peakFlux = float(np.max(flux)) if len(flux) else 0.0
    ratio = (peakFlux / (meanFlux + 1e-9)) if peakFlux > 1e-6 else 0.0
    # Smoothly map peak/mean flux ratio [1..18] -> [0..1]
    return round(float(np.clip((ratio - 1.0) / 14.0, 0.0, 1.0)), 4)


def extractLaplaceShard(
    barAudio: np.ndarray | None,
    sampleRate: int,
    barNotes: list[NoteEvent],
    cqtCfg: CQTConfig | None = None,
    precomputedCqt: np.ndarray | None = None,
    recMap: dict[tuple[str, int], DeTailRecord] | None = None,
    instrumentId: str | None = None,
) -> LaplaceComplexShard:
    """
    Extract a phase-invariant 3D Laplace s-plane acoustic shard across K=8 harmonic bands
    for one (bar, instrument) window.
    Falls back cleanly to a calibrated `DeTailRecord`-grounded Laplace approximation when
    `bar_audio` is None (for fast bulk compilation of 300+ real external scores).
    """
    ccfg = cqtCfg or CQTConfig(sampleRate=sampleRate)
    V = _resolveCqtMatrix(barAudio, ccfg, precomputedCqt)
    if V is None:
        return _symbolicFallbackShard(barNotes, recMap=recMap, instrumentId=instrumentId)

    frameSec = ccfg.frameDurationSec
    fmin = float(librosa.midi_to_hz(ccfg.fminMidi))
    f0 = _estimateLeadF0(barNotes, V, ccfg, fmin)

    rawMags, sigmas, domegas = _extractHarmonicBands(V, f0, ccfg, fmin, frameSec)
    peakMag = max(rawMags) if rawMags else 0.0
    mags = [round(m / peakMag, 5) if peakMag > 1e-9 else 0.0 for m in rawMags]
    onsetSharp = _computeOnsetSharpness(V)

    # Energy-weighted mean damping sigma & vibrato in cents across active harmonics
    wSum = sum(mags) + 1e-9
    meanSig = round(sum(m * s for m, s in zip(mags, sigmas)) / wSum, 4)
    meanVibCents = round((sum(m * d for m, d in zip(mags, domegas)) / wSum) * 100.0, 2)

    return LaplaceComplexShard(
        magnitudes=mags,
        dampingSigmas=sigmas,
        freqModDomega=domegas,
        onsetSharpness=onsetSharp,
        meanDampingSigma=meanSig,
        meanVibratoCents=meanVibCents,
    )


def _collectCalibratedStats(
    barNotes: list[NoteEvent],
    recMap: dict[tuple[str, int], DeTailRecord] | None,
    instrumentId: str | None,
) -> tuple[list[list[float]], list[float]]:
    calH: list[list[float]] = []
    calDecays: list[float] = []
    if not recMap:
        return calH, calDecays
    for n in barNotes:
        iid = instrumentId or n.instrumentId
        rec = recMap.get((iid, n.midiPitch))
        if rec is None:
            continue
        if rec.harmonicRatios:
            calH.append((list(rec.harmonicRatios) + [0.0] * 8)[:8])
        calDecays.append(float(rec.tailDecaySec))
    return calH, calDecays


def _computeFallbackMagnitudes(calH: list[list[float]], meanVel: float) -> list[float]:
    if calH:
        avgH = [float(np.mean([hv[k] for hv in calH])) for k in range(8)]
        pk = max(avgH) if avgH else 1.0
        return [round(v / pk, 5) if pk > 1e-9 else 0.0 for v in avgH]
    # Brighter harmonic rolloff at high velocity (forte/fortissimo) vs soft piano
    rolloff = float(np.clip(1.05 - 0.45 * meanVel, 0.55, 1.15))
    return [round(1.0 / (k**rolloff), 5) for k in range(1, 9)]


def _computeNoteArticulationStats(barNotes: list[NoteEvent]) -> tuple[float, float, float, float, float]:
    nNotes = len(barNotes)
    counts: dict[str, int] = {}
    durSum = 0.0
    velSum = 0.0
    for n in barNotes:
        counts[n.articulation] = counts.get(n.articulation, 0) + 1
        durSum += n.durationSec
        velSum += n.velocity
    return (
        counts.get("staccato", 0) / nNotes,
        counts.get("legato", 0) / nNotes,
        counts.get("accent", 0) / nNotes,
        durSum / nNotes,
        (velSum / nNotes) / 127.0,
    )


def _symbolicFallbackShard(
    barNotes: list[NoteEvent],
    recMap: dict[tuple[str, int], DeTailRecord] | None = None,
    instrumentId: str | None = None,
) -> LaplaceComplexShard:
    """
    Calibrated Laplace pole approximation when packing symbolic-only reference bars.
    Uses real measured `DeTailRecord` harmonic profiles & tail decay when `rec_map` is provided,
    modulated by per-bar articulation, note density, and velocity contrast.
    """
    if not barNotes:
        return LaplaceComplexShard()

    staccFrac, legFrac, accFrac, meanDur, meanVel = _computeNoteArticulationStats(barNotes)
    calH, calDecays = _collectCalibratedStats(barNotes, recMap, instrumentId)
    mags = _computeFallbackMagnitudes(calH, meanVel)

    baseTau = float(np.mean(calDecays)) if calDecays else 0.45
    # Short fast runs & staccato produce steeper negative damping sigma; sustained legato stays near -0.8..-2.2
    durTerm = -1.6 / max(0.15, min(2.0, meanDur))
    tailTerm = -1.2 / max(0.20, min(2.0, baseTau))
    sigma = round(float(np.clip(0.45 * durTerm + 0.35 * tailTerm - 5.5 * staccFrac + 0.9 * legFrac, -16.0, -0.3)), 4)
    # Higher harmonics decay slightly faster than fundamental
    sigmas = [round(float(np.clip(sigma * (1.0 + 0.06 * k), -18.0, -0.2)), 4) for k in range(8)]
    domega = round(float(np.clip(0.06 + 0.14 * legFrac + 0.04 * meanVel, 0.02, 0.45)), 4)
    onsetSharp = round(
        float(np.clip(0.18 + 0.45 * staccFrac + 0.25 * accFrac + 0.15 * meanVel, 0.05, 0.98)),
        4,
    )
    wSum = sum(mags) + 1e-9
    meanSig = round(sum(m * s for m, s in zip(mags, sigmas)) / wSum, 4)
    return LaplaceComplexShard(
        magnitudes=mags,
        dampingSigmas=sigmas,
        freqModDomega=[domega] * 8,
        onsetSharpness=onsetSharp,
        meanDampingSigma=meanSig,
        meanVibratoCents=round(domega * 100.0, 2),
    )


def complexShardDistance(a: LaplaceComplexShard, b: LaplaceComplexShard) -> float:
    """
    Normalized phase-invariant distance in complex Laplace pole space C^8 + onset sharpness,
    strictly bounded in [0.0, 1.0].
    """
    za = a.toComplexArray()
    zb = b.toComplexArray()
    denom = float(np.linalg.norm(za) + np.linalg.norm(zb))
    poleDist = float(np.linalg.norm(za - zb) / denom) if denom > 1e-9 else 0.0
    # Include explicit damping-slope contrast and onset sharpness contrast
    sigmaDist = min(1.0, abs(a.meanDampingSigma - b.meanDampingSigma) / 10.0)
    onsetDist = abs(a.onsetSharpness - b.onsetSharpness)
    return round(float(np.clip(0.55 * poleDist + 0.30 * sigmaDist + 0.15 * onsetDist, 0.0, 1.0)), 5)
