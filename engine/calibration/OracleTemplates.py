from __future__ import annotations

import logging
import math
from pathlib import Path

import librosa
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from engine.Config import CQTConfig, CalibrationConfig
from engine.ingress.CodecProfile import (
    applyForwardCodecFile,
    applySocialLossyEnsembleFile,
    dynamicStorageKey,
)
from engine.Schema import DeTailRecord, InstrumentSpec

_LOGGER = logging.getLogger(__name__)

_STEP_NAT_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_STEP_ALTER_SHARP = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
]
_STEP_ALTER_FLAT = [
    ("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
    ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
]
_STEP_ALTER_AMINOR = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("B", -1), ("B", 0),
]
_SHARP_LETTERS = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_LETTERS = ("B", "E", "A", "D", "G", "C", "F")
_MINOR_SUBTONIC_BY_FIFTHS_MOD7 = ("G", "D", "A", "E", "B", "F", "C")


def _keyDiatonicAndLeadingMaps(
    keyFifths: int, keyMode: str
) -> tuple[dict[int, tuple[str, int]], tuple[int, tuple[str, int]] | None]:
    letterAlters: dict[str, int] = {letter: 0 for letter in _STEP_NAT_PC}
    if keyFifths > 0:
        for letter in _SHARP_LETTERS[:keyFifths]:
            letterAlters[letter] = 1
    elif keyFifths < 0:
        for letter in _FLAT_LETTERS[:-keyFifths]:
            letterAlters[letter] = -1

    diatonicMap = {(_STEP_NAT_PC[letter] + alt) % 12: (letter, alt) for letter, alt in letterAlters.items()}
    if keyMode != "minor":
        return diatonicMap, None
    subLetter = _MINOR_SUBTONIC_BY_FIFTHS_MOD7[keyFifths % 7]
    leadAlter = letterAlters[subLetter] + 1
    leadPc = (_STEP_NAT_PC[subLetter] + leadAlter) % 12
    return diatonicMap, (leadPc, (subLetter, leadAlter))


def _validateSpellingInputs(
    midi: int, keyFifths: int, keyMode: str, melodicDir: int
) -> tuple[int, int, int]:
    if isinstance(midi, bool) or not isinstance(midi, (int, np.integer)) or not (0 <= int(midi) <= 127):
        raise ValueError(f"midi must be an integer in [0, 127], got {midi!r}")
    if isinstance(keyFifths, bool) or not isinstance(keyFifths, (int, np.integer)) or not (-7 <= int(keyFifths) <= 7):
        raise ValueError(f"keyFifths must be an integer in [-7, 7], got {keyFifths!r}")
    if keyMode not in ("major", "minor"):
        raise ValueError(f"keyMode must be 'major' or 'minor', got {keyMode!r}")
    if isinstance(melodicDir, bool) or not isinstance(melodicDir, (int, np.integer)):
        raise ValueError(f"melodicDir must be an integer, got {melodicDir!r}")
    return int(midi), int(keyFifths), int(melodicDir)


def midiToStepAlterOctave(
    midi: int,
    keyFifths: int = 0,
    keyMode: str = "major",
    melodicDir: int = 0,
) -> tuple[str, int, int]:
    """Convert MIDI pitch to MusicXML (step, alter, octave) with key-aware voice-leading spelling."""
    midiInt, fifthsInt, dirInt = _validateSpellingInputs(midi, keyFifths, keyMode, melodicDir)
    pc = midiInt % 12
    diatonicMap, hmLeading = _keyDiatonicAndLeadingMaps(fifthsInt, keyMode)

    if pc in diatonicMap:
        step, alter = diatonicMap[pc]
    elif hmLeading is not None and pc == hmLeading[0]:
        step, alter = hmLeading[1]
    elif dirInt != 0:
        step, alter = _STEP_ALTER_SHARP[pc] if dirInt > 0 else _STEP_ALTER_FLAT[pc]
    elif fifthsInt < 0:
        step, alter = _STEP_ALTER_FLAT[pc]
    elif fifthsInt > 1:
        step, alter = _STEP_ALTER_SHARP[pc]
    else:
        step, alter = _STEP_ALTER_AMINOR[pc]

    # Exact inverse of midi = 12*(octave + 1) + natPc(step) + alter (handles B#3 & Cb4 octave carry)
    octave = ((midiInt - _STEP_NAT_PC[step] - alter) // 12) - 1
    return step, alter, octave


def computeCqtMagnitude(
    audio: np.ndarray,
    cqtCfg: CQTConfig,
    tuning: float = 0.0,
) -> np.ndarray:
    """Phase-invariant CQT magnitude spectrogram [nBins, nFrames] with safe short-signal padding."""
    if int(cqtCfg.sampleRate) <= 0 or int(cqtCfg.hopLength) <= 0 or int(cqtCfg.nBins) <= 0:
        raise ValueError(
            f"Invalid CQTConfig: sr={cqtCfg.sampleRate}, hop={cqtCfg.hopLength}, nBins={cqtCfg.nBins}"
        )
    tuningF = float(tuning)
    if not math.isfinite(tuningF):
        raise ValueError(f"tuning must be finite, got {tuning!r}")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"computeCqtMagnitude expects 1D mono audio, got {arr.ndim}D shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("computeCqtMagnitude audio contains NaN or Inf values")

    nOrig = len(arr)
    expectedFrames = 1 + (nOrig // cqtCfg.hopLength) if nOrig > 0 else 0
    if expectedFrames == 0:
        return np.zeros((cqtCfg.nBins, 0), dtype=np.float64)
    minSamples = max(131072, int(math.ceil(3.0 * cqtCfg.sampleRate)))
    yIn = np.pad(arr, (0, minSamples - nOrig), mode="constant") if nOrig < minSamples else arr
    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    C = librosa.cqt(
        y=yIn,
        sr=cqtCfg.sampleRate,
        hop_length=cqtCfg.hopLength,
        fmin=fmin,
        n_bins=cqtCfg.nBins,
        bins_per_octave=cqtCfg.binsPerOctave,
        tuning=tuningF,
    )
    return np.abs(C[:, :expectedFrames]).astype(np.float64)


def _extractHarmonicRatios(
    cqtVec: np.ndarray,
    midiPitch: int,
    cqtCfg: CQTConfig,
    maxHarmonics: int = 10,
) -> list[float]:
    f0 = float(librosa.midi_to_hz(midiPitch))
    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    ratios: list[float] = []
    for k in range(1, maxHarmonics + 1):
        bIdx = int(round(cqtCfg.binsPerOctave * np.log2((f0 * k) / fmin)))
        radius = 1 if k < 5 else 2
        if 0 <= bIdx < len(cqtVec):
            ratios.append(float(np.max(cqtVec[max(0, bIdx - radius) : min(len(cqtVec), bIdx + radius + 1)])))
        else:
            ratios.append(0.0)
    peak = max(ratios) if ratios else 0.0
    return [r / peak for r in ratios] if peak > 1e-12 else ratios


def _shiftCqtVector(vec: np.ndarray, deltaSemitones: int, binsPerOctave: int) -> np.ndarray:
    shiftBins = int(round(deltaSemitones * (binsPerOctave / 12.0)))
    if shiftBins == 0:
        return vec.copy()
    out = np.zeros_like(vec)
    if shiftBins > 0 and shiftBins < len(vec):
        out[shiftBins:] = vec[:-shiftBins]
    elif shiftBins < 0 and (-shiftBins) < len(vec):
        s = -shiftBins
        out[:-s] = vec[s:]
    norm = float(np.linalg.norm(out))
    return out / norm if norm > 1e-12 else out


def _safeRms(seg: np.ndarray) -> float:
    if seg.size == 0:
        return 0.0
    val = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
    return val if math.isfinite(val) else 0.0


def _noiseFloorStopIndex(postRms: np.ndarray, peak: float) -> int:
    """Find first frame index where postRms reaches the flat noise floor plateau (prevents +317% bias)."""
    floorThr = 0.0
    if postRms.size >= 8:
        tailEnd = postRms[-max(4, postRms.size // 4) :]
        floorEst = float(np.median(tailEnd))
        if floorEst < peak * 0.50 and float(tailEnd[0]) / max(float(tailEnd[-1]), 1e-12) < 1.25:
            floorThr = floorEst * 1.8
    cutThr = max(1e-7, peak * 0.05, floorThr)
    cross = np.flatnonzero(postRms <= cutThr)
    return int(cross[0]) if cross.size > 0 else int(postRms.size)


def _estimateTailDecaySec(tailAudio: np.ndarray, sr: int) -> float:
    """Estimate exponential amplitude decay time constant tau (a(t) ~ exp(-t/tau)) via vectorized NumPy RMS."""
    if sr <= 0:
        raise ValueError(f"sr must be > 0, got {sr}")
    x = np.asarray(tailAudio, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"_estimateTailDecaySec expects 1D mono audio, got {x.ndim}D shape={x.shape}")
    if x.size > 0 and not np.all(np.isfinite(x)):
        raise ValueError("_estimateTailDecaySec tailAudio contains NaN or Inf values")
    if x.size < 512:
        return 0.05
    # 50 ms window spans > 1.37 cycles of A0 (27.5 Hz), preventing bass zero-crossing collapse
    win = max(256, min(x.size, int(round(0.050 * sr))))
    hop = max(128, win // 2)
    frames = sliding_window_view(x, win)[::hop]
    rms = np.sqrt(np.maximum(0.0, np.einsum("ij,ij->i", frames, frames) / float(win)))

    peakIdx = int(np.argmax(rms))
    peak = float(rms[peakIdx])
    if peak < 1e-7:
        return 0.05
    postRms = rms[peakIdx:]
    times = (np.arange(postRms.size, dtype=np.float64) * hop) / float(sr)
    stopIdx = _noiseFloorStopIndex(postRms, peak)
    tFit, yFit = times[:stopIdx], np.log(np.maximum(postRms[:stopIdx], 1e-12))
    maxTau = max(10.0, (x.size / float(sr)) * 3.0)
    if tFit.size >= 3:
        tMean, yMean = float(np.mean(tFit)), float(np.mean(yFit))
        tVar = float(np.sum((tFit - tMean) ** 2))
        if tVar > 1e-9:
            slope = float(np.sum((tFit - tMean) * (yFit - yMean)) / tVar)
            if slope < -1e-4:
                return float(np.clip(-1.0 / slope, 0.02, maxTau))
    below = np.where(postRms <= peak * math.exp(-1.0))[0]
    if below.size > 0:
        return float(np.clip(times[int(below[0])], 0.02, maxTau))
    return float(np.clip(x.size / float(sr), 0.02, maxTau))


def _sliceSinglePitchTemplate(
    instrument: InstrumentSpec,
    midiPitch: int,
    idx: int,
    audio: np.ndarray,
    V: np.ndarray,
    cqtFreqs: np.ndarray,
    sr: int,
    cqtCfg: CQTConfig,
    measureSec: float,
    noteSec: float,
    dynKey: str,
) -> tuple[DeTailRecord, np.ndarray, np.ndarray]:
    frameSec = cqtCfg.frameDurationSec
    tailRestSec = max(0.0, measureSec - noteSec)
    t0 = idx * measureSec
    tSus0 = t0 + min(0.20, noteSec * 0.2)
    tSus1 = min(t0 + noteSec, max(tSus0 + min(0.15, noteSec * 0.6), t0 + noteSec * 0.85))
    tTail0 = min(t0 + measureSec, t0 + noteSec + min(0.05, tailRestSec * 0.2))
    tTail1 = max(tTail0, t0 + measureSec - min(0.10, tailRestSec * 0.2))

    nFrames = V.shape[1]
    fSus0 = min(nFrames, max(0, int(round(tSus0 / frameSec))))
    fSus1 = min(nFrames, max(fSus0, int(round(tSus1 / frameSec))))
    fTail0 = min(nFrames, max(0, int(round(tTail0 / frameSec))))
    fTail1 = min(nFrames, max(fTail0, int(round(tTail1 / frameSec))))

    susVec = np.mean(V[:, fSus0:fSus1], axis=1) if fSus1 > fSus0 else np.zeros(cqtCfg.nBins, dtype=np.float64)
    tailVec = np.mean(V[:, fTail0:fTail1], axis=1) if fTail1 > fTail0 else np.zeros(cqtCfg.nBins, dtype=np.float64)
    sNorm, tNorm = float(np.linalg.norm(susVec)), float(np.linalg.norm(tailVec))

    nSamples = len(audio)
    a0 = max(0, min(nSamples, int(round(t0 * sr))))
    aAtk = max(a0, min(nSamples, int(round((t0 + min(0.15, noteSec)) * sr))))
    aS0, aS1 = max(0, min(nSamples, int(round(tSus0 * sr)))), max(0, min(nSamples, int(round(tSus1 * sr))))
    aT0, aT1 = max(0, min(nSamples, int(round(tTail0 * sr)))), max(0, min(nSamples, int(round(tTail1 * sr))))

    attackRms = _safeRms(audio[a0:aAtk])
    sustainRms = _safeRms(audio[aS0:aS1])
    tailRms = _safeRms(audio[aT0:aT1])

    susUnit = (susVec / sNorm) if sNorm > 1e-6 else np.zeros_like(susVec)
    # Gate silent/noise-floor tails so floor noise (e.g. 1e-7) is never amplified 10^5x to unit norm
    tailSilent = (tailRms < max(1e-5, 1e-3 * sustainRms)) or (tNorm <= max(1e-4, 1e-3 * sNorm))
    tailUnit = np.zeros_like(tailVec) if tailSilent else (tailVec / tNorm)
    storedTailNorm = 0.0 if tailSilent else tNorm

    denom = float(np.sum(susVec))
    centroidHz = float(np.dot(cqtFreqs, susVec) / denom) if denom > 1e-12 else float(librosa.midi_to_hz(midiPitch))
    rec = DeTailRecord(
        instrumentId=instrument.id,
        midiPitch=midiPitch,
        dynamic=dynKey,
        sampleRate=sr,
        nCqtBins=cqtCfg.nBins,
        spectralCentroidHz=round(centroidHz, 2),
        attackRms=round(attackRms, 6),
        sustainRms=round(sustainRms, 6),
        sustainCqtNorm=round(sNorm, 6),
        tailCqtNorm=round(storedTailNorm, 6),
        tailDecaySec=0.0 if tailSilent else round(_estimateTailDecaySec(audio[aT0:aT1], sr), 4),
        harmonicRatios=_extractHarmonicRatios(susVec, midiPitch, cqtCfg),
    )
    return rec, susUnit.astype(np.float32), tailUnit.astype(np.float32)


def _sliceProbeAudioIntoTemplates(
    instrument: InstrumentSpec,
    pitches: list[int],
    audio: np.ndarray,
    sr: int,
    cqtCfg: CQTConfig,
    calCfg: CalibrationConfig,
    dynKey: str,
    probeTuningBins: float = 0.0,
) -> dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]]:
    if int(sr) != int(cqtCfg.sampleRate):
        raise ValueError(f"Sample rate mismatch: audio sr={sr} != cqtCfg.sampleRate={cqtCfg.sampleRate}")
    if not math.isfinite(calCfg.probeBpm) or calCfg.probeBpm <= 0.0:
        raise ValueError(f"calCfg.probeBpm must be finite and > 0, got {calCfg.probeBpm}")
    tuningF = float(probeTuningBins)
    if not math.isfinite(tuningF):
        raise ValueError(f"probeTuningBins must be finite, got {probeTuningBins!r}")

    secPerBeat = 60.0 / float(calCfg.probeBpm)
    measureSec = (calCfg.noteDurationBeats + calCfg.tailRestBeats) * secPerBeat
    noteSec = calCfg.noteDurationBeats * secPerBeat
    expectedDurSec = len(pitches) * measureSec
    actualDurSec = len(audio) / float(sr)
    if expectedDurSec > 0.0 and actualDurSec + 0.05 < expectedDurSec:
        _LOGGER.warning(
            "Calibration probe audio for '%s' (%s) is truncated: %.2fs < expected %.2fs (%d pitches)",
            instrument.id, dynKey, actualDurSec, expectedDurSec, len(pitches),
        )
    # Align cqtFreqs with probeTuningBins so spectral centroids track librosa.cqt(..., tuning=probeTuningBins)
    tunedFmin = float(librosa.midi_to_hz(cqtCfg.fminMidi)) * (
        2.0 ** (tuningF / float(cqtCfg.binsPerOctave))
    )
    cqtFreqs = librosa.cqt_frequencies(
        n_bins=cqtCfg.nBins, fmin=tunedFmin, bins_per_octave=cqtCfg.binsPerOctave
    )
    V = computeCqtMagnitude(audio, cqtCfg, tuning=tuningF)

    results: dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]] = {}
    for idx, midiPitch in enumerate(pitches):
        results[midiPitch] = _sliceSinglePitchTemplate(
            instrument, midiPitch, idx, audio, V, cqtFreqs, sr, cqtCfg, measureSec, noteSec, dynKey
        )
    return results


def _averageChannelRecords(
    instrumentId: str, midiPitch: int, dynKey: str, cqtCfg: CQTConfig, recs: list[DeTailRecord]
) -> DeTailRecord:
    if not recs:
        raise ValueError(f"Cannot average channel records for ({instrumentId}, midi={midiPitch}): recs is empty.")
    nH = min(len(r.harmonicRatios) for r in recs)
    rawHarm = [float(np.mean([r.harmonicRatios[h] for r in recs])) for h in range(nH)]
    hPeak = max(rawHarm) if rawHarm else 0.0
    avgHarm = [round(v / hPeak, 6) for v in rawHarm] if hPeak > 1e-12 else [round(v, 6) for v in rawHarm]
    return DeTailRecord(
        instrumentId=instrumentId,
        midiPitch=midiPitch,
        dynamic=dynKey,
        sampleRate=cqtCfg.sampleRate,
        nCqtBins=cqtCfg.nBins,
        spectralCentroidHz=round(float(np.mean([r.spectralCentroidHz for r in recs])), 2),
        attackRms=round(float(np.sqrt(np.mean([r.attackRms**2 for r in recs]))), 6),
        sustainRms=round(float(np.sqrt(np.mean([r.sustainRms**2 for r in recs]))), 6),
        sustainCqtNorm=round(float(np.mean([r.sustainCqtNorm for r in recs])), 6),
        tailCqtNorm=round(float(np.mean([r.tailCqtNorm for r in recs])), 6),
        tailDecaySec=round(float(np.mean([r.tailDecaySec for r in recs])), 4),
        harmonicRatios=avgHarm,
    )


def _mergeMultiChannelTemplates(
    instrument: InstrumentSpec,
    pitches: list[int],
    chNames: list[str],
    perChResults: list[dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]]],
    cqtCfg: CQTConfig,
    dynKey: str,
) -> tuple[dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]], np.ndarray]:
    if not chNames or not perChResults:
        raise ValueError("Cannot merge multi-channel templates: no channels provided.")
    channelStack = np.zeros((len(chNames), cqtCfg.nBins, len(pitches)), dtype=np.float64)
    merged: dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]] = {}
    for pIdx, p in enumerate(pitches):
        susList, tailList, recs = [], [], []
        for mIdx, resMap in enumerate(perChResults):
            recM, susM, tailM = resMap[p]
            channelStack[mIdx, :, pIdx] = susM.astype(np.float64) * max(recM.sustainCqtNorm, 1e-12)
            susList.append(susM.astype(np.float64))
            tailList.append(tailM.astype(np.float64) * max(recM.tailCqtNorm, 0.0))
            recs.append(recM)
        meanSus, meanTail = np.mean(susList, axis=0), np.mean(tailList, axis=0)
        sn, tn = float(np.linalg.norm(meanSus)), float(np.linalg.norm(meanTail))
        susUnit = (meanSus / sn) if sn > 1e-6 else np.zeros_like(meanSus)
        tailUnit = (meanTail / tn) if tn > 1e-6 else np.zeros_like(meanTail)
        avgRec = _averageChannelRecords(instrument.id, p, dynKey, cqtCfg, recs)
        merged[p] = (avgRec, susUnit.astype(np.float32), tailUnit.astype(np.float32))
    return merged, channelStack


def _sliceProbeWavIntoTemplates(
    instrument: InstrumentSpec,
    pitches: list[int],
    wavPath: str | Path,
    cqtCfg: CQTConfig,
    calCfg: CalibrationConfig,
    ffmpegPath: Path | None = None,
    probeTuningBins: float = 0.0,
) -> tuple[dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]], np.ndarray | None, list[str]]:
    """Slice a rendered calibration probe WAV into templates across codecs."""
    dynKey = dynamicStorageKey(calCfg.probeDynamic, calCfg.youtubeCodec)
    if calCfg.youtubeCodec != "social_lossy_mix":
        audio, sr = applyForwardCodecFile(
            wavPath, codecProfile=calCfg.youtubeCodec, sampleRate=cqtCfg.sampleRate, ffmpegPath=ffmpegPath
        )
        res = _sliceProbeAudioIntoTemplates(
            instrument, pitches, audio, sr, cqtCfg, calCfg, dynKey, probeTuningBins=probeTuningBins
        )
        return res, None, [calCfg.youtubeCodec]

    channelAudios = applySocialLossyEnsembleFile(
        wavPath, sampleRate=cqtCfg.sampleRate, ffmpegPath=ffmpegPath
    )
    chNames = sorted(channelAudios.keys())
    perChResults = [
        _sliceProbeAudioIntoTemplates(
            instrument, pitches, channelAudios[ch], cqtCfg.sampleRate,
            cqtCfg, calCfg, dynKey, probeTuningBins=probeTuningBins,
        )
        for ch in chNames
    ]
    merged, channelStack = _mergeMultiChannelTemplates(
        instrument, pitches, chNames, perChResults, cqtCfg, dynKey
    )
    return merged, channelStack, chNames
