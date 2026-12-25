from __future__ import annotations

import math

import numpy as np

from engine.Config import CQTConfig
from engine.dna.Schema import LaplaceComplexShard
from engine.Schema import DeTailRecord, NoteEvent

_NON_VIBRATO_TOKENS: tuple[str, ...] = (
    "piano",
    "harpsichord",
    "organ",
    "harp",
    "celesta",
    "percussion",
    "timpani",
    "marimba",
    "vibraphone",
    "xylophone",
    "glockenspiel",
    "drum",
    "clavinet",
    "cymbal",
    "snare",
    "kick",
)


def _midiToHz(midiPitch: float) -> float:
    return 440.0 * (2.0 ** ((float(midiPitch) - 69.0) / 12.0))


def _cqtFrequencies(nBins: int, fmin: float, binsPerOctave: int) -> np.ndarray:
    return fmin * (2.0 ** (np.arange(nBins, dtype=np.float64) / float(binsPerOctave)))


def _isNonVibratoInstrument(instrumentId: str | None, barNotes: list[NoteEvent]) -> bool:
    raw = instrumentId if instrumentId else (barNotes[0].instrumentId if barNotes else "")
    low = raw.strip().lower()
    return any(tok in low for tok in _NON_VIBRATO_TOKENS)


def _findFirstLocalPeak(smooth: np.ndarray, limit: int, thresh: float) -> int | None:
    if smooth[0] >= thresh and smooth[0] >= smooth[1]:
        return 0
    upper = min(limit, len(smooth) - 1)
    for i in range(1, upper):
        if smooth[i] >= thresh and smooth[i] >= smooth[i - 1] and smooth[i] > smooth[i + 1]:
            return i
    for i in range(1, upper):
        if smooth[i] >= thresh and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            return i
    return None


def _findAttackPeakIdx(smooth: np.ndarray, peakVal: float, frameSec: float) -> int:
    n = len(smooth)
    if n <= 1:
        return 0
    if n == 2:
        return int(np.argmax(smooth))

    minTailFrames = min(max(2, n // 3), max(3, int(round(0.35 / frameSec))))
    searchEnd = max(1, n - minTailFrames)
    thresh = 0.65 * peakVal

    if float(np.max(smooth[:searchEnd])) >= thresh:
        found = _findFirstLocalPeak(smooth, searchEnd, thresh)
        return found if found is not None else int(np.argmax(smooth[:searchEnd]))

    # Late-bar or pickup attack occurring inside the final 0.35 s window: keep >= 2 tail frames
    lateLimit = max(1, n - 2)
    foundLate = _findFirstLocalPeak(smooth, lateLimit, thresh)
    return foundLate if foundLate is not None else int(np.argmax(smooth[:lateLimit]))


def _truncateDecaySegment(seg: np.ndarray, anchorVal: float, floor: float) -> np.ndarray:
    """
    Truncate at either:
      (a) decay completion (envelope drops below 6% of anchor = -24 dB) so silent rest
          frames after a short staccato note do not flatten the exponential slope, OR
      (b) a subsequent re-attack surge (including repeated attacks over a reverb floor).
    """
    if len(seg) <= 2:
        return seg
    minSoFar = float(seg[0])
    minIdx = 0
    cut = len(seg)
    for i in range(1, len(seg)):
        val = float(seg[i])
        if val <= floor:
            cut = i + 1  # include floor-crossing endpoint of decay
            break
        if val < minSoFar:
            minSoFar = val
            minIdx = i
            continue
        isDrySurge = val > max(minSoFar * 1.8, anchorVal * 0.35) and minSoFar < anchorVal * 0.50 and (minIdx >= 2 or val >= anchorVal * 0.80)
        isReverbSurge = minIdx >= 4 and (i - minIdx) <= 2 and minSoFar < anchorVal * 0.68 and val > minSoFar * 1.35 and (val - float(seg[i - 1])) > anchorVal * 0.14
        if isDrySurge:
            cut = i
            break
        if isReverbSurge:
            cut = minIdx + 1
            break
    return seg[: max(2, cut)]


def _estimateBandDampingSigma(env: np.ndarray, frameSec: float) -> float:
    """
    Estimate exponential decay damping rate sigma <= 0 (in 1/s) from a harmonic band's
    non-negative magnitude envelope env(t) [T] by fitting ln(env) over post-peak frames.
    Crisp staccato/plucked decay -> steep negative sigma (e.g. -6 to -18 1/s).
    Sustained legato hold -> near-zero sigma (e.g. -0.1 to -1.8 1/s).
    """
    if not math.isfinite(frameSec) or frameSec <= 0.0:
        raise ValueError(f"frameSec must be positive finite, got {frameSec}")
    arr = np.asarray(env, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("env contains non-finite values")
    if len(arr) < 4:
        return 0.0

    # Edge-padded 3-frame smoothing preserves downbeat t=0 amplitude without 25% edge attenuation
    padded = np.pad(arr, 1, mode="edge")
    smooth = 0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]

    peakVal = float(np.max(smooth))
    if peakVal < 1e-6:
        return 0.0

    peakIdx = _findAttackPeakIdx(smooth, peakVal, frameSec)
    anchorVal = float(smooth[peakIdx])
    if anchorVal < 1e-6:
        return 0.0

    tail = smooth[peakIdx:]
    if len(tail) < 2:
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
    computed from symmetric +-1 bin local peak-centered CQT centroid oscillation.
    Rejects neighboring-semitone sidelobe bleed and static step transitions.
    """
    if binsPerOctave <= 0 or V.ndim != 2:
        return 0.0
    if centerBin <= 0 or centerBin >= V.shape[0] - 1 or V.shape[1] < 4:
        return 0.0

    patch = V[centerBin - 1 : centerBin + 2, :]
    colSum = np.sum(patch, axis=0)
    peakSum = float(np.max(colSum))
    if peakSum < 1e-6:
        return 0.0

    # Require active energy AND centerBin as local spectral maximum (excludes C#4 sidelobe bleed)
    valid = (colSum >= 0.35 * peakSum) & (patch[1, :] >= patch[0, :]) & (patch[1, :] >= patch[2, :])
    idx = np.flatnonzero(valid)
    if len(idx) < 4:
        return 0.0

    centroids = (patch[2, idx] - patch[0, idx]) / (colSum[idx] + 1e-12)
    # Require oscillatory direction reversals across contiguous frames (not a single static step)
    contig = np.diff(idx) == 1
    deltas = np.diff(centroids)[contig]
    nonzero = deltas[np.abs(deltas) > 1e-4]
    reversals = int(np.sum(np.diff(np.sign(nonzero)) != 0)) if len(nonzero) >= 2 else 0
    if reversals < 2:
        return 0.0

    binsPerSt = binsPerOctave / 12.0
    stStd = float(np.std(centroids) / binsPerSt)
    return round(float(np.clip(stStd, 0.0, 1.0)), 4)


def _resolveCqtMatrix(
    barAudio: np.ndarray | None,
    ccfg: CQTConfig,
    precomputedCqt: np.ndarray | None,
) -> np.ndarray | None:
    if precomputedCqt is not None:
        return precomputedCqt if precomputedCqt.ndim == 2 and precomputedCqt.shape[1] >= 3 else None
    if barAudio is None or len(barAudio) < 512 or float(np.max(np.abs(barAudio))) < 1e-5:
        return None
    from engine.spectral.CQTNMF import computePhaseInvariantCqt

    V = computePhaseInvariantCqt(barAudio, ccfg)
    return V if V.shape[1] >= 3 else None


def _inferBarWindow(
    barNotes: list[NoteEvent],
    V: np.ndarray | None,
    ccfg: CQTConfig,
    barStartSec: float | None,
    barEndSec: float | None,
) -> tuple[float, float]:
    if barStartSec is not None and barEndSec is not None and barEndSec > barStartSec:
        return float(barStartSec), float(barEndSec)
    onsets = sorted(n.onsetSec for n in barNotes)
    maxOnset, maxOffset = onsets[-1], max(n.offsetSec for n in barNotes)
    if V is not None and V.ndim == 2 and V.shape[1] > 0:
        barSpan = max(0.25, float(V.shape[1]) * ccfg.frameDurationSec)
    else:
        barSpan = min(4.0, max(0.25, 2.0 * (maxOffset - onsets[len(onsets) // 2])))
    inBarOnsets = [o for o in onsets if o >= maxOnset - barSpan]
    wStart = inBarOnsets[0] if inBarOnsets else max(0.0, maxOffset - barSpan)
    return wStart, max(wStart + barSpan, maxOffset)


def _estimateLeadF0(
    barNotes: list[NoteEvent],
    V: np.ndarray | None,
    ccfg: CQTConfig,
    fmin: float,
    barStartSec: float | None = None,
    barEndSec: float | None = None,
) -> float:
    if barNotes:
        wStart, wEnd = _inferBarWindow(barNotes, V, ccfg, barStartSec, barEndSec)

        def _inBarScore(n: NoteEvent) -> tuple[float, float]:
            overlap = max(0.0, min(n.offsetSec, wEnd) - max(n.onsetSec, wStart))
            return (overlap * (n.velocity / 127.0), n.confidence)

        lead = max(barNotes, key=_inBarScore)
        return _midiToHz(lead.midiPitch)
    if V is None or V.ndim != 2 or V.shape[0] == 0:
        return _midiToHz(60.0)
    freqs = _cqtFrequencies(V.shape[0], fmin=fmin, binsPerOctave=ccfg.binsPerOctave)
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
            peakEnv = float(np.max(envK))
            if peakEnv > 1e-9:
                active = envK >= (0.15 * peakEnv)
                magK = float(np.percentile(envK[active], 75))
            else:
                magK = 0.0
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
    """
    Energy-normalized attack transient sharpness in [0, 1].
    Combines bar-level positive flux density (sum(flux) / sum(V)) with p90 per-frame
    relative rise so crisp staccato runs score strictly higher than smooth legato holds.
    """
    arr = np.asarray(V, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("CQT matrix V contains non-finite values")
    if arr.ndim != 2 or arr.shape[1] < 2:
        return 0.0

    posV = np.maximum(0.0, arr)
    frameE = np.sum(posV, axis=0)
    totE = float(np.sum(frameE))
    peakE = float(np.max(frameE))
    if totE < 1e-9 or peakE < 1e-9:
        return 0.0

    flux = np.sum(np.maximum(0.0, np.diff(posV, axis=1)), axis=0)
    relDensity = min(1.0, float(np.sum(flux)) / (totE + 1e-9))

    active = frameE[1:] >= (0.10 * peakE)
    if bool(np.any(active)):
        normRise = flux[active] / (frameE[1:][active] + 1e-9)
        p95Rise = min(1.0, float(np.percentile(normRise, 95)))
        envFlux = np.maximum(0.0, np.diff(frameE))
        envP95 = min(1.0, float(np.percentile(envFlux[active] / (frameE[1:][active] + 1e-9), 95)))
    else:
        p95Rise = envP95 = 0.0

    return round(float(np.clip(0.25 * relDensity + 0.40 * p95Rise + 0.35 * envP95, 0.0, 1.0)), 4)


def extractLaplaceShard(
    barAudio: np.ndarray | None,
    sampleRate: int,
    barNotes: list[NoteEvent],
    cqtCfg: CQTConfig | None = None,
    precomputedCqt: np.ndarray | None = None,
    recMap: dict[tuple[str, int], DeTailRecord] | None = None,
    instrumentId: str | None = None,
    barStartSec: float | None = None,
    barEndSec: float | None = None,
) -> LaplaceComplexShard:
    """
    Extract a phase-invariant 3D Laplace s-plane acoustic shard across K=8 harmonic bands
    for one (bar, instrument) window.
    Falls back cleanly to a calibrated `DeTailRecord`-grounded Laplace approximation when
    `barAudio` is None (for fast bulk compilation of 300+ real external scores).
    """
    ccfg = cqtCfg or CQTConfig(sampleRate=sampleRate)
    V = _resolveCqtMatrix(barAudio, ccfg, precomputedCqt)
    if V is None:
        return _symbolicFallbackShard(
            barNotes, recMap=recMap, instrumentId=instrumentId, cqtCfg=ccfg,
            barStartSec=barStartSec, barEndSec=barEndSec,
        )

    frameSec = ccfg.frameDurationSec
    fmin = _midiToHz(ccfg.fminMidi)
    f0 = _estimateLeadF0(
        barNotes, V, ccfg, fmin, barStartSec=barStartSec, barEndSec=barEndSec
    )

    rawMags, sigmas, domegas = _extractHarmonicBands(V, f0, ccfg, fmin, frameSec)
    if _isNonVibratoInstrument(instrumentId, barNotes):
        domegas = [0.0] * 8

    peakMag = max(rawMags) if rawMags else 0.0
    mags = [round(m / peakMag, 5) if peakMag > 1e-9 else 0.0 for m in rawMags]
    onsetSharp = _computeOnsetSharpness(V)

    wSum = sum(mags)
    if wSum > 1e-9:
        meanSig = round(sum(m * s for m, s in zip(mags, sigmas)) / wSum, 4)
        meanVibCents = round((sum(m * d for m, d in zip(mags, domegas)) / wSum) * 100.0, 2)
    else:
        meanSig = 0.0
        meanVibCents = 0.0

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
            raw = (list(rec.harmonicRatios) + [0.0] * 8)[:8]
            cleaned = [float(v) if math.isfinite(float(v)) and float(v) > 0.0 else 0.0 for v in raw]
            if max(cleaned) > 1e-9:
                calH.append(cleaned)
        tau = float(rec.tailDecaySec)
        if math.isfinite(tau) and tau > 0.0:
            calDecays.append(tau)
    return calH, calDecays


def _computeFallbackMagnitudes(calH: list[list[float]], meanVel: float) -> list[float]:
    if calH:
        avgH = [float(np.mean([hv[k] for hv in calH])) for k in range(8)]
        pk = max(avgH) if avgH else 1.0
        return [round(v / pk, 5) if pk > 1e-9 else 0.0 for v in avgH]
    rolloff = float(np.clip(1.05 - 0.45 * meanVel, 0.55, 1.15))
    return [round(1.0 / (k**rolloff), 5) for k in range(1, 9)]


def _computeNoteArticulationStats(
    barNotes: list[NoteEvent],
    barStartSec: float | None = None,
    barEndSec: float | None = None,
) -> tuple[float, float, float, float, float]:
    nNotes = len(barNotes)
    counts: dict[str, int] = {}
    hasWin = barStartSec is not None and barEndSec is not None and barEndSec > barStartSec
    durSum, velSum = 0.0, 0.0
    for n in barNotes:
        counts[n.articulation] = counts.get(n.articulation, 0) + 1
        durSum += max(0.0, min(n.offsetSec, barEndSec) - max(n.onsetSec, barStartSec)) if hasWin else n.durationSec
        velSum += n.velocity
    return (
        counts.get("staccato", 0) / nNotes,
        counts.get("legato", 0) / nNotes,
        counts.get("accent", 0) / nNotes,
        durSum / nNotes,
        (velSum / nNotes) / 127.0,
    )


def _applyHarmonicCeiling(
    mags: list[float],
    sigmas: list[float],
    domegas: list[float],
    f0: float,
    ccfg: CQTConfig,
) -> tuple[list[float], list[float], list[float]]:
    fmin = _midiToHz(ccfg.fminMidi)
    fmaxCqt = fmin * (2.0 ** ((ccfg.nBins - 1) / float(ccfg.binsPerOctave)))
    fCap = min(fmaxCqt, 0.5 * float(ccfg.sampleRate))
    outMags = list(mags)
    outSigs = list(sigmas)
    outDoms = list(domegas)
    for idx in range(8):
        if f0 * (idx + 1) > fCap:
            outMags[idx] = 0.0
            outSigs[idx] = 0.0
            outDoms[idx] = 0.0
    pk = max(outMags) if outMags else 0.0
    if pk > 1e-9:
        outMags = [round(v / pk, 5) for v in outMags]
    return outMags, outSigs, outDoms


def _symbolicFallbackShard(
    barNotes: list[NoteEvent],
    recMap: dict[tuple[str, int], DeTailRecord] | None = None,
    instrumentId: str | None = None,
    cqtCfg: CQTConfig | None = None,
    barStartSec: float | None = None,
    barEndSec: float | None = None,
) -> LaplaceComplexShard:
    """
    Calibrated Laplace pole approximation when packing symbolic-only reference bars.
    Uses real measured `DeTailRecord` harmonic profiles & tail decay when `recMap` is provided,
    modulated by per-bar articulation, note density, velocity contrast, and CQT fmax cap.
    """
    if not barNotes:
        return LaplaceComplexShard()

    ccfg = cqtCfg or CQTConfig()
    staccFrac, legFrac, accFrac, meanDur, meanVel = _computeNoteArticulationStats(
        barNotes, barStartSec=barStartSec, barEndSec=barEndSec
    )
    calH, calDecays = _collectCalibratedStats(barNotes, recMap, instrumentId)
    mags = _computeFallbackMagnitudes(calH, meanVel)

    baseTau = float(np.mean(calDecays)) if calDecays else 0.45
    durTerm = -1.6 / max(0.15, min(2.0, meanDur))
    tailTerm = -1.2 / max(0.20, min(2.0, baseTau))
    sigma = round(
        float(np.clip(0.45 * durTerm + 0.35 * tailTerm - 5.5 * staccFrac + 0.9 * legFrac, -16.0, -0.3)),
        4,
    )
    sigmas = [round(float(np.clip(sigma * (1.0 + 0.06 * k), -18.0, -0.2)), 4) for k in range(8)]
    if _isNonVibratoInstrument(instrumentId, barNotes):
        domega = 0.0
    else:
        domega = round(float(np.clip(0.06 + 0.14 * legFrac + 0.04 * meanVel, 0.02, 0.45)), 4)
    domegas = [domega] * 8

    f0 = _estimateLeadF0(
        barNotes, None, ccfg, _midiToHz(ccfg.fminMidi), barStartSec=barStartSec, barEndSec=barEndSec
    )
    mags, sigmas, domegas = _applyHarmonicCeiling(mags, sigmas, domegas, f0, ccfg)

    onsetSharp = round(
        float(np.clip(0.18 + 0.45 * staccFrac + 0.25 * accFrac + 0.15 * meanVel, 0.05, 0.98)),
        4,
    )
    wSum = sum(mags)
    if wSum > 1e-9:
        meanSig = round(sum(m * s for m, s in zip(mags, sigmas)) / wSum, 4)
        meanVibCents = round((sum(m * d for m, d in zip(mags, domegas)) / wSum) * 100.0, 2)
    else:
        meanSig = 0.0
        meanVibCents = 0.0

    return LaplaceComplexShard(
        magnitudes=mags,
        dampingSigmas=sigmas,
        freqModDomega=domegas,
        onsetSharpness=onsetSharp,
        meanDampingSigma=meanSig,
        meanVibratoCents=meanVibCents,
    )


def complexShardDistance(a: LaplaceComplexShard, b: LaplaceComplexShard) -> float:
    """
    Normalized phase-invariant distance in complex Laplace pole space C^8 + onset sharpness,
    strictly bounded in [0.0, 1.0]. Rejects non-finite pole coordinates loudly.
    """
    za = np.asarray(a.toComplexArray(), dtype=np.complex128)
    zb = np.asarray(b.toComplexArray(), dtype=np.complex128)
    if not (bool(np.all(np.isfinite(za))) and bool(np.all(np.isfinite(zb)))):
        raise ValueError("complexShardDistance received non-finite complex poles")
    if not (
        math.isfinite(a.meanDampingSigma)
        and math.isfinite(b.meanDampingSigma)
        and math.isfinite(a.onsetSharpness)
        and math.isfinite(b.onsetSharpness)
    ):
        raise ValueError("complexShardDistance received non-finite scalar attributes")

    denom = float(np.linalg.norm(za) + np.linalg.norm(zb))
    poleDist = float(np.linalg.norm(za - zb) / denom) if denom > 1e-9 else 0.0
    sigmaDist = min(1.0, abs(a.meanDampingSigma - b.meanDampingSigma) / 10.0)
    onsetDist = abs(a.onsetSharpness - b.onsetSharpness)
    return round(float(np.clip(0.55 * poleDist + 0.30 * sigmaDist + 0.15 * onsetDist, 0.0, 1.0)), 5)
