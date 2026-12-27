"""Applause-robust 4-axis WAV-to-live-audio Polar Flow Evaluator (Priority #1B gate)."""
from __future__ import annotations

import math

import librosa
import numpy as np
from scipy.ndimage import median_filter

from engine.conductor.RmsEnvelopeMetrics import (
    _safeCorr,
    _segDb,
    _toMonoFloat64,
    _validateBeatTempos,
)
from engine.ingress.HallReverb import HallAcousticProfile, applyHallConvolution
from engine.Schema import CamelModel
from engine.spectral.HotSpectralDB import MIDI_MIN_88, N_KEYS_88

_STFT_N_FFT = 2048
_STFT_HOP = 512
_HPSS_KERNEL = 17
_BAND_MIN_HZ = 80.0
_BAND_MAX_HZ = 8000.0
_APPLAUSE_FLATNESS_MIN = 0.035
_APPLAUSE_HARMONIC_MAX = 0.58
_SILENCE_DBFS = -58.0
_OUT_OF_SUPPORT_SYN_DBFS = -55.0
_OUT_OF_SUPPORT_LIVE_DBFS = -46.0
_ACTIVE_PHRASE_SLOPE_DB = 1.5


class AudioFlowPolarReport(CamelModel):
    """Applause-robust 4-axis WAV-to-MP4/M4A musical flow parity report (Priority #1B)."""

    totalBeats: int = 0
    validMusicalBeats: int = 0
    contaminatedBeats: int = 0
    contaminatedBeatFrac: float = 0.0
    applauseMaskedSec: float = 0.0
    outsideMusicNoiseSec: float = 0.0
    hallMatched: bool = False
    flowBeatDbCorr: float = 0.0
    flowBeatDbMae: float = 99.0
    flowBarDbCorr: float = 0.0
    flowBarDbMae: float = 99.0
    flowDynamicRangeRatio: float = 0.0
    hairpinSlopeCorr: float = 0.0
    hairpinSignAgreement: float = 0.0
    hairpinActiveMoveCount: int = 0
    p95CliffDiscrepancyDb: float = 99.0
    maxCliffDiscrepancyDb: float = 99.0
    flowOctaveCqtCosine: float = 0.0
    flowChromaCosine: float = 0.0
    tempoFlowCorr: float = 0.0
    tempoFlowLogMae: float = 9.9
    loudnessAxisScore: float = 0.0
    hairpinAxisScore: float = 0.0
    pitchAxisScore: float = 0.0
    tempoAxisScore: float = 0.0
    polarAudioFlowScore: float = 0.0


def _buildSpansFromTimes(beatTimes: list[float], nBeats: int, fallbackDt: float) -> list[tuple[float, float]]:
    tailDt = max(0.15, float(beatTimes[nBeats - 1] - beatTimes[nBeats - 2])) if nBeats >= 2 else fallbackDt
    spans: list[tuple[float, float]] = []
    for k in range(nBeats):
        t0 = float(beatTimes[k])
        t1 = float(beatTimes[k + 1]) if (k + 1) < len(beatTimes) else (t0 + tailDt)
        spans.append((t0, max(t0 + 0.05, t1)))
    return spans


def _resolveFlowBeatSpans(
    beatTemposBpm: list[float],
    leadInSec: float,
    liveBeatTimesSec: list[float] | None,
    synBeatTimesSec: list[float] | None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    nBeats = len(beatTemposBpm)
    _validateBeatTempos(beatTemposBpm)
    fallbackDt = 60.0 / max(15.0, float(beatTemposBpm[0]))
    if synBeatTimesSec is not None and len(synBeatTimesSec) >= nBeats:
        synSpans = _buildSpansFromTimes(synBeatTimesSec, nBeats, fallbackDt)
    else:
        synSpans = []
        tCur = 0.0
        for bpm in beatTemposBpm:
            dt = 60.0 / max(15.0, float(bpm))
            synSpans.append((tCur, tCur + dt))
            tCur += dt
    if liveBeatTimesSec is not None and len(liveBeatTimesSec) >= nBeats:
        liveSpans = _buildSpansFromTimes(liveBeatTimesSec, nBeats, fallbackDt)
    else:
        liveSpans = [(t0 + leadInSec, t1 + leadInSec) for t0, t1 in synSpans]
    return liveSpans, synSpans


def _computeFrameFlatnessAndHarmonicRatio(mono: np.ndarray, sampleRate: int) -> tuple[np.ndarray, np.ndarray, float]:
    stftMag = np.abs(librosa.stft(mono.astype(np.float32), n_fft=_STFT_N_FFT, hop_length=_STFT_HOP))
    freqs = librosa.fft_frequencies(sr=sampleRate, n_fft=_STFT_N_FFT)
    band = (freqs >= _BAND_MIN_HZ) & (freqs <= min(_BAND_MAX_HZ, 0.45 * float(sampleRate)))
    mag = stftMag[band, :].astype(np.float64)
    if mag.size == 0 or mag.shape[1] == 0:
        return np.zeros(0, dtype=np.float64), np.ones(0, dtype=np.float64), _STFT_HOP / float(sampleRate)
    power = mag * mag
    eps = 1e-12
    geomMean = np.exp(np.mean(np.log(power + eps), axis=0))
    arithMean = np.mean(power, axis=0) + eps
    flatness = np.clip(geomMean / arithMean, 0.0, 1.0)
    kTime = min(_HPSS_KERNEL, mag.shape[1] if mag.shape[1] % 2 == 1 else max(1, mag.shape[1] - 1))
    kFreq = min(_HPSS_KERNEL, mag.shape[0] if mag.shape[0] % 2 == 1 else max(1, mag.shape[0] - 1))
    hMag = median_filter(mag, size=(1, kTime), mode="nearest")
    pMag = median_filter(mag, size=(kFreq, 1), mode="nearest")
    hPow = hMag * hMag
    pPow = pMag * pMag
    maskH = hPow / (hPow + pPow + eps)
    harmEnergy = np.sum(maskH * power, axis=0)
    totEnergy = np.sum(power, axis=0) + eps
    harmRatio = np.clip(harmEnergy / totEnergy, 0.0, 1.0)
    return flatness, harmRatio, _STFT_HOP / float(sampleRate)


def _measureOutsideNoiseSec(
    liveMono: np.ndarray, sampleRate: int, musicStartSec: float, musicEndSec: float,
) -> float:
    winSamp = max(1, int(round(0.25 * sampleRate)))
    totalDur = len(liveMono) / float(sampleRate)
    noisySec = 0.0
    for segStart, segEnd in ((0.0, max(0.0, musicStartSec)), (max(0.0, musicEndSec), totalDur)):
        s0 = max(0, int(round(segStart * sampleRate)))
        s1 = min(len(liveMono), int(round(segEnd * sampleRate)))
        for idx in range(s0, s1, winSamp):
            chunk = liveMono[idx : min(s1, idx + winSamp)]
            if chunk.size >= winSamp // 4:
                db = 20.0 * math.log10(max(1e-7, math.sqrt(float(np.mean(chunk * chunk)))))
                if db > -48.0:
                    noisySec += chunk.size / float(sampleRate)
    return round(noisySec, 3)


def _classifyMusicalBeats(
    liveMono: np.ndarray,
    synMono: np.ndarray,
    liveSpans: list[tuple[float, float]],
    synSpans: list[tuple[float, float]],
    sampleRate: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    nBeats = len(liveSpans)
    liveDb = np.array([_segDb(liveMono, t0, t1, sampleRate) for t0, t1 in liveSpans], dtype=np.float64)
    synDb = np.array([_segDb(synMono, t0, t1, sampleRate) for t0, t1 in synSpans], dtype=np.float64)
    flat, harm, hopSec = _computeFrameFlatnessAndHarmonicRatio(liveMono, sampleRate)
    nFr = len(flat)
    contaminated = np.zeros(nBeats, dtype=bool)
    maskedSec = 0.0
    for k, (t0, t1) in enumerate(liveSpans):
        outOfSupport = synDb[k] <= _OUT_OF_SUPPORT_SYN_DBFS and liveDb[k] > _OUT_OF_SUPPORT_LIVE_DBFS
        f0 = max(0, min(nFr - 1, int(round(t0 / hopSec)))) if nFr > 0 else 0
        f1 = max(f0 + 1, min(nFr, int(round(t1 / hopSec)))) if nFr > 0 else 0
        medFlat = float(np.median(flat[f0:f1])) if f1 > f0 else 0.0
        medHarm = float(np.median(harm[f0:f1])) if f1 > f0 else 1.0
        broadband = medFlat >= _APPLAUSE_FLATNESS_MIN and medHarm <= _APPLAUSE_HARMONIC_MAX and liveDb[k] > -52.0
        if outOfSupport or broadband:
            contaminated[k] = True
            maskedSec += max(0.0, t1 - t0)
    valid = (~contaminated) & (liveDb > _SILENCE_DBFS) & (synDb > _SILENCE_DBFS)
    return liveDb, synDb, valid, contaminated, round(maskedSec, 3)


def _computeLoudnessAxis(
    liveDb: np.ndarray, synDb: np.ndarray, valid: np.ndarray, beatsPerBar: int,
) -> tuple[float, float, float, float, float]:
    lVal, sVal = liveDb[valid], synDb[valid]
    medOff = float(np.median(lVal - sVal))
    beatMae = float(np.mean(np.abs((sVal + medOff) - lVal)))
    beatCorr = _safeCorr(lVal, sVal, minStd=1e-6)
    nBars = max(1, int(math.ceil(len(liveDb) / float(beatsPerBar))))
    barL: list[float] = []
    barS: list[float] = []
    for m in range(nBars):
        b0, b1 = m * beatsPerBar, min(len(liveDb), (m + 1) * beatsPerBar)
        vSlice = valid[b0:b1]
        if int(np.sum(vSlice)) >= max(1, int(math.ceil(0.5 * (b1 - b0)))):
            barL.append(float(np.mean(liveDb[b0:b1][vSlice])))
            barS.append(float(np.mean(synDb[b0:b1][vSlice])))
    if len(barL) >= 2:
        bLArr, bSArr = np.asarray(barL, dtype=np.float64), np.asarray(barS, dtype=np.float64)
        barCorr = _safeCorr(bLArr, bSArr, minStd=1e-6)
        barMae = float(np.mean(np.abs((bSArr + float(np.median(bLArr - bSArr))) - bLArr)))
    else:
        barCorr, barMae = beatCorr, beatMae
    liveRange = max(1.0, float(np.percentile(lVal, 95) - np.percentile(lVal, 10)))
    synRange = max(0.0, float(np.percentile(sVal, 95) - np.percentile(sVal, 10)))
    return round(beatCorr, 4), round(beatMae, 3), round(barCorr, 4), round(barMae, 3), round(synRange / liveRange, 4)


def _smoothContiguousValid(vals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = vals.copy()
    n = len(vals)
    for k in range(1, n - 1):
        if valid[k - 1] and valid[k] and valid[k + 1]:
            out[k] = 0.25 * vals[k - 1] + 0.50 * vals[k] + 0.25 * vals[k + 1]
    return out


def _computeHairpinSlopeAxis(
    liveDb: np.ndarray, synDb: np.ndarray, valid: np.ndarray,
) -> tuple[float, float, int, float, float]:
    n = len(liveDb)
    smL = _smoothContiguousValid(liveDb, valid)
    smS = _smoothContiguousValid(synDb, valid)
    dLive: list[float] = []
    dSyn: list[float] = []
    for k in range(0, n - 2):
        if valid[k] and valid[k + 1] and valid[k + 2]:
            dLive.append(float(smL[k + 2] - smL[k]))
            dSyn.append(float(smS[k + 2] - smS[k]))
    cliffErrs = [
        abs(float((synDb[k + 1] - synDb[k]) - (liveDb[k + 1] - liveDb[k])))
        for k in range(0, n - 1)
        if valid[k] and valid[k + 1]
    ]
    p95Cliff = float(np.percentile(cliffErrs, 95)) if cliffErrs else 0.0
    maxCliff = float(np.max(cliffErrs)) if cliffErrs else 0.0
    if len(dLive) < 2:
        return 0.0, 0.0, 0, round(p95Cliff, 3), round(maxCliff, 3)
    dLArr, dSArr = np.asarray(dLive, dtype=np.float64), np.asarray(dSyn, dtype=np.float64)
    slopeCorr = _safeCorr(dLArr, dSArr, minStd=1e-6)
    activeMask = np.abs(dLArr) >= _ACTIVE_PHRASE_SLOPE_DB
    nActive = int(np.sum(activeMask))
    if nActive > 0:
        signAgree = float(np.mean((dLArr[activeMask] * dSArr[activeMask]) > 0.0))
    else:
        signAgree = 1.0 if float(np.max(np.abs(dSArr))) < 2.5 else 0.0
    return round(slopeCorr, 4), round(signAgree, 4), nActive, round(p95Cliff, 3), round(maxCliff, 3)


def _computeBeatCqtVectors(
    mono: np.ndarray, spans: list[tuple[float, float]], valid: np.ndarray, sampleRate: int,
) -> np.ndarray:
    cqtMag = np.abs(
        librosa.cqt(
            y=mono.astype(np.float32),
            sr=sampleRate,
            hop_length=_STFT_HOP,
            fmin=float(librosa.midi_to_hz(MIDI_MIN_88)),
            n_bins=N_KEYS_88,
            bins_per_octave=12,
        )
    ).astype(np.float64)
    nFr = cqtMag.shape[1]
    hopSec = _STFT_HOP / float(sampleRate)
    vecs = np.zeros((len(spans), N_KEYS_88), dtype=np.float64)
    if nFr == 0:
        return vecs
    for k, (t0, t1) in enumerate(spans):
        if not valid[k]:
            continue
        f0 = max(0, min(nFr - 1, int(round(t0 / hopSec))))
        f1 = max(f0 + 1, min(nFr, int(round(t1 / hopSec))))
        vecs[k] = np.mean(cqtMag[:, f0:f1], axis=1)
    return vecs


def _fold88ToChroma12(vecs88: np.ndarray) -> np.ndarray:
    chroma = np.zeros((vecs88.shape[0], 12), dtype=np.float64)
    for b in range(N_KEYS_88):
        chroma[:, (MIDI_MIN_88 + b) % 12] += vecs88[:, b]
    return chroma


def _meanRowCosine(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    aV, bV = a[valid], b[valid]
    if len(aV) == 0:
        return 0.0
    normA = np.linalg.norm(aV, axis=1)
    normB = np.linalg.norm(bV, axis=1)
    denom = normA * normB
    ok = denom > 1e-12
    if not np.any(ok):
        return 0.0
    cos = np.sum(aV[ok] * bV[ok], axis=1) / denom[ok]
    return round(float(np.mean(np.clip(cos, 0.0, 1.0))), 4)


def _computePitchSpectralAxis(
    liveMono: np.ndarray,
    synMono: np.ndarray,
    liveSpans: list[tuple[float, float]],
    synSpans: list[tuple[float, float]],
    valid: np.ndarray,
    sampleRate: int,
) -> tuple[float, float]:
    live88 = _computeBeatCqtVectors(liveMono, liveSpans, valid, sampleRate)
    syn88 = _computeBeatCqtVectors(synMono, synSpans, valid, sampleRate)
    octCos = _meanRowCosine(live88, syn88, valid)
    chrCos = _meanRowCosine(_fold88ToChroma12(live88), _fold88ToChroma12(syn88), valid)
    return octCos, chrCos


def _computeTempoAxis(
    liveSpans: list[tuple[float, float]], synSpans: list[tuple[float, float]], valid: np.ndarray,
) -> tuple[float, float]:
    lBpms = np.array([60.0 / max(0.05, t1 - t0) for t0, t1 in liveSpans], dtype=np.float64)[valid]
    sBpms = np.array([60.0 / max(0.05, t1 - t0) for t0, t1 in synSpans], dtype=np.float64)[valid]
    if len(lBpms) < 2:
        return 0.0, 9.9
    logMae = float(np.mean(np.abs(np.log(np.maximum(1.0, sBpms) / np.maximum(1.0, lBpms)))))
    if float(np.std(lBpms)) < 1.5 and float(np.std(sBpms)) < 1.5:
        corr = 1.0 if logMae < 0.03 else max(0.0, 1.0 - logMae / 0.25)
    else:
        corr = _safeCorr(lBpms, sBpms, minStd=1e-6)
    return round(corr, 4), round(logMae, 4)


def evaluateAudioFlowPolar(
    liveAudio: np.ndarray,
    synAudio: np.ndarray,
    beatTemposBpm: list[float],
    beatsPerBar: int = 4,
    leadInSec: float = 0.0,
    sampleRate: int = 44100,
    liveBeatTimesSec: list[float] | None = None,
    hallProfile: HallAcousticProfile | None = None,
    synBeatTimesSec: list[float] | None = None,
    applyHallMatch: bool = True,
) -> AudioFlowPolarReport:
    """Measure applause-robust 4-axis musical flow parity (`Recovered.wav` vs live `.mp4`/`.m4a`)."""
    if isinstance(sampleRate, bool) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate!r}")
    if isinstance(beatsPerBar, bool) or int(beatsPerBar) <= 0:
        raise ValueError(f"beatsPerBar must be > 0, got {beatsPerBar!r}")
    if not math.isfinite(float(leadInSec)):
        raise ValueError(f"leadInSec must be finite, got {leadInSec!r}")
    liveMono = _toMonoFloat64(liveAudio)
    synMono = _toMonoFloat64(synAudio)
    nBeats = len(beatTemposBpm)
    if nBeats == 0 or len(liveMono) < _STFT_N_FFT or len(synMono) < _STFT_N_FFT:
        return AudioFlowPolarReport(totalBeats=nBeats)

    hallMatched = bool(applyHallMatch and hallProfile is not None and hallProfile.wetDryRatio > 1e-4)
    synEval = (
        applyHallConvolution(synMono.astype(np.float32), hallProfile, sampleRate=int(sampleRate)).astype(np.float64)
        if hallMatched and hallProfile is not None
        else synMono
    )
    liveSpans, synSpans = _resolveFlowBeatSpans(beatTemposBpm, float(leadInSec), liveBeatTimesSec, synBeatTimesSec)
    outsideSec = _measureOutsideNoiseSec(liveMono, int(sampleRate), liveSpans[0][0], liveSpans[-1][1])
    liveDb, synDb, valid, contaminated, maskedSec = _classifyMusicalBeats(
        liveMono, synEval, liveSpans, synSpans, int(sampleRate),
    )
    nValid, nContam = int(np.sum(valid)), int(np.sum(contaminated))
    if nValid < 4:
        return AudioFlowPolarReport(
            totalBeats=nBeats, validMusicalBeats=nValid, contaminatedBeats=nContam,
            contaminatedBeatFrac=round(nContam / float(nBeats), 4),
            applauseMaskedSec=maskedSec, outsideMusicNoiseSec=outsideSec, hallMatched=hallMatched,
        )

    bCorr, bMae, barCorr, barMae, dynRatio = _computeLoudnessAxis(liveDb, synDb, valid, int(beatsPerBar))
    hpCorr, hpSign, hpMoves, p95Cliff, maxCliff = _computeHairpinSlopeAxis(liveDb, synDb, valid)
    octCos, chrCos = _computePitchSpectralAxis(liveMono, synEval, liveSpans, synSpans, valid, int(sampleRate))
    tmpCorr, tmpLogMae = _computeTempoAxis(liveSpans, synSpans, valid)

    sLoud = round(0.50 * float(np.clip(barCorr, 0.0, 1.0)) + 0.50 * float(np.clip(1.0 - bMae / 8.0, 0.0, 1.0)), 4)
    sHp = round(
        0.45 * float(np.clip(hpCorr, 0.0, 1.0))
        + 0.35 * float(np.clip(hpSign, 0.0, 1.0))
        + 0.20 * float(np.clip(1.0 - p95Cliff / 10.0, 0.0, 1.0)),
        4,
    )
    sPitch = round(0.65 * float(np.clip(octCos, 0.0, 1.0)) + 0.35 * float(np.clip(chrCos, 0.0, 1.0)), 4)
    sTempo = round(0.50 * float(np.clip(tmpCorr, 0.0, 1.0)) + 0.50 * float(np.clip(1.0 - tmpLogMae / 0.25, 0.0, 1.0)), 4)
    total = round(0.30 * sLoud + 0.25 * sHp + 0.30 * sPitch + 0.15 * sTempo, 4)

    return AudioFlowPolarReport(
        totalBeats=nBeats, validMusicalBeats=nValid, contaminatedBeats=nContam,
        contaminatedBeatFrac=round(nContam / float(nBeats), 4),
        applauseMaskedSec=maskedSec, outsideMusicNoiseSec=outsideSec, hallMatched=hallMatched,
        flowBeatDbCorr=bCorr, flowBeatDbMae=bMae, flowBarDbCorr=barCorr, flowBarDbMae=barMae,
        flowDynamicRangeRatio=dynRatio, hairpinSlopeCorr=hpCorr, hairpinSignAgreement=hpSign,
        hairpinActiveMoveCount=hpMoves, p95CliffDiscrepancyDb=p95Cliff, maxCliffDiscrepancyDb=maxCliff,
        flowOctaveCqtCosine=octCos, flowChromaCosine=chrCos, tempoFlowCorr=tmpCorr, tempoFlowLogMae=tmpLogMae,
        loudnessAxisScore=sLoud, hairpinAxisScore=sHp, pitchAxisScore=sPitch, tempoAxisScore=sTempo,
        polarAudioFlowScore=total,
    )
