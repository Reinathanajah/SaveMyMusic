from __future__ import annotations

import librosa
import numpy as np

from engine.Config import CQTConfig, CalibrationConfig
from engine.ingress.CodecProfile import (
    applyForwardCodecFile,
    applySocialLossyEnsembleFile,
    dynamicStorageKey,
)
from engine.Schema import DeTailRecord, InstrumentSpec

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
_STEP_ALTER_1SHARP = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("B", -1), ("B", 0),
]
_SHARP_ORDER_PC = (6, 1, 8, 3, 10, 5, 0)
_FLAT_ORDER_PC = (10, 3, 8, 1, 6, 11, 4)


def _keySignaturePcs(keyFifths: int) -> set[int]:
    if keyFifths > 0:
        return set(_SHARP_ORDER_PC[: min(7, keyFifths)])
    if keyFifths < 0:
        return set(_FLAT_ORDER_PC[: min(7, -keyFifths)])
    return set()


def _flatKeySpelling(pc: int, keyFifths: int, keyMode: str) -> tuple[str, int]:
    if keyMode == "minor" and keyFifths == -1 and pc == 1:
        return ("C", 1)
    if keyMode == "minor" and keyFifths == -2 and pc == 6:
        return ("F", 1)
    return _STEP_ALTER_FLAT[pc]


def midiToStepAlterOctave(
    midi: int,
    keyFifths: int = 0,
    keyMode: str = "major",
    melodicDir: int = 0,
) -> tuple[str, int, int]:
    """Convert MIDI pitch to MusicXML (step, alter, octave) with key-aware voice-leading spelling."""
    pc = midi % 12
    ksPcs = _keySignaturePcs(keyFifths)
    hmLeadingPc = ((9 + 7 * keyFifths - 1) % 12) if keyMode == "minor" else None
    nonKeyChrom = pc in (1, 3, 6, 8, 10) and pc not in ksPcs and pc != hmLeadingPc

    if melodicDir != 0 and nonKeyChrom:
        step, alter = _STEP_ALTER_SHARP[pc] if melodicDir > 0 else _STEP_ALTER_FLAT[pc]
    elif keyFifths < 0:
        step, alter = _flatKeySpelling(pc, keyFifths, keyMode)
    elif keyFifths == 1:
        step, alter = _STEP_ALTER_1SHARP[pc]
    elif keyFifths > 1:
        step, alter = _STEP_ALTER_SHARP[pc]
    else:
        step, alter = _STEP_ALTER_AMINOR[pc]
    return step, alter, (midi // 12) - 1


def computeCqtMagnitude(
    audio: np.ndarray,
    cqtCfg: CQTConfig,
    tuning: float = 0.0,
) -> np.ndarray:
    """Phase-invariant CQT magnitude spectrogram [n_bins, n_frames] with safe short-signal padding."""
    y = audio.astype(np.float32, copy=False)
    nOrig = len(y)
    expectedFrames = 1 + (nOrig // cqtCfg.hopLength) if nOrig > 0 else 0
    if expectedFrames == 0:
        return np.zeros((cqtCfg.nBins, 0), dtype=np.float64)
    minSamples = 131072
    yIn = np.pad(y, (0, minSamples - nOrig), mode="constant") if nOrig < minSamples else y
    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    C = librosa.cqt(
        y=yIn,
        sr=cqtCfg.sampleRate,
        hop_length=cqtCfg.hopLength,
        fmin=fmin,
        n_bins=cqtCfg.nBins,
        bins_per_octave=cqtCfg.binsPerOctave,
        tuning=float(tuning),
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
        if 0 <= bIdx < len(cqtVec):
            ratios.append(float(np.max(cqtVec[max(0, bIdx - 1) : min(len(cqtVec), bIdx + 2)])))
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


def _estimateTailDecaySec(tailAudio: np.ndarray, sr: int) -> float:
    if len(tailAudio) < 512:
        return 0.1
    hop = 256
    nF = max(1, len(tailAudio) // hop)
    rms = np.array(
        [
            float(np.sqrt(np.mean(tailAudio[i * hop : (i + 1) * hop].astype(np.float64) ** 2)))
            for i in range(nF)
        ]
    )
    peak = float(np.max(rms))
    if peak < 1e-7:
        return 0.05
    below = np.where(rms <= peak * 0.1)[0]
    if len(below) > 0:
        return float(max(0.02, below[0] * hop / float(sr)))
    return float(len(tailAudio) / float(sr))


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
    secPerBeat = 60.0 / calCfg.probeBpm
    measureSec = (calCfg.noteDurationBeats + calCfg.tailRestBeats) * secPerBeat
    noteSec = calCfg.noteDurationBeats * secPerBeat
    cqtFreqs = librosa.cqt_frequencies(
        n_bins=cqtCfg.nBins,
        fmin=float(librosa.midi_to_hz(cqtCfg.fminMidi)),
        bins_per_octave=cqtCfg.binsPerOctave,
    )
    V = computeCqtMagnitude(audio, cqtCfg, tuning=probeTuningBins)
    frameSec = cqtCfg.frameDurationSec

    results: dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]] = {}
    for idx, midiPitch in enumerate(pitches):
        t0 = idx * measureSec
        tSus0 = t0 + min(0.20, noteSec * 0.2)
        tSus1 = max(tSus0 + 0.15, t0 + noteSec * 0.85)
        tTail0 = t0 + noteSec + 0.05
        tTail1 = t0 + measureSec - 0.10

        fSus0 = max(0, min(V.shape[1] - 1, int(round(tSus0 / frameSec))))
        fSus1 = max(fSus0 + 1, min(V.shape[1], int(round(tSus1 / frameSec))))
        fTail0 = max(0, min(V.shape[1] - 1, int(round(tTail0 / frameSec))))
        fTail1 = max(fTail0 + 1, min(V.shape[1], int(round(tTail1 / frameSec))))

        susVec = np.mean(V[:, fSus0:fSus1], axis=1)
        tailVec = np.mean(V[:, fTail0:fTail1], axis=1)
        sNorm = float(np.linalg.norm(susVec))
        tNorm = float(np.linalg.norm(tailVec))
        susUnit = (susVec / sNorm) if sNorm > 1e-12 else susVec
        tailUnit = (tailVec / tNorm) if tNorm > 1e-12 else tailVec

        a0 = max(0, min(len(audio), int(round(t0 * sr))))
        aAtk = max(a0 + 1, min(len(audio), int(round((t0 + 0.15) * sr))))
        aS0 = max(0, min(len(audio), int(round(tSus0 * sr))))
        aS1 = max(aS0 + 1, min(len(audio), int(round(tSus1 * sr))))
        aT0 = max(0, min(len(audio), int(round(tTail0 * sr))))
        aT1 = max(aT0 + 1, min(len(audio), int(round(tTail1 * sr))))

        denom = float(np.sum(susVec))
        centroidHz = (
            float(np.dot(cqtFreqs, susVec) / denom)
            if denom > 1e-12
            else float(librosa.midi_to_hz(midiPitch))
        )
        rec = DeTailRecord(
            instrumentId=instrument.id,
            midiPitch=midiPitch,
            dynamic=dynKey,
            sampleRate=sr,
            nCqtBins=cqtCfg.nBins,
            spectralCentroidHz=round(centroidHz, 2),
            attackRms=round(float(np.sqrt(np.mean(audio[a0:aAtk].astype(np.float64) ** 2))), 6),
            sustainRms=round(float(np.sqrt(np.mean(audio[aS0:aS1].astype(np.float64) ** 2))), 6),
            sustainCqtNorm=round(sNorm, 6),
            tailDecaySec=round(_estimateTailDecaySec(audio[aT0:aT1], sr), 4),
            harmonicRatios=_extractHarmonicRatios(susVec, midiPitch, cqtCfg),
        )
        results[midiPitch] = (rec, susUnit.astype(np.float32), tailUnit.astype(np.float32))
    return results


def _mergeMultiChannelTemplates(
    instrument: InstrumentSpec,
    pitches: list[int],
    chNames: list[str],
    perChResults: list[dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]]],
    cqtCfg: CQTConfig,
    dynKey: str,
) -> tuple[dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]], np.ndarray]:
    channelStack = np.zeros((len(chNames), cqtCfg.nBins, len(pitches)), dtype=np.float64)
    merged: dict[int, tuple[DeTailRecord, np.ndarray, np.ndarray]] = {}
    for pIdx, p in enumerate(pitches):
        susList, tailList, recs = [], [], []
        for mIdx, resMap in enumerate(perChResults):
            recM, susM, tailM = resMap[p]
            channelStack[mIdx, :, pIdx] = susM
            susList.append(susM.astype(np.float64))
            tailList.append(tailM.astype(np.float64))
            recs.append(recM)
        meanSus = np.mean(susList, axis=0)
        meanTail = np.mean(tailList, axis=0)
        sn, tn = float(np.linalg.norm(meanSus)), float(np.linalg.norm(meanTail))
        susUnit = (meanSus / sn) if sn > 1e-12 else meanSus
        tailUnit = (meanTail / tn) if tn > 1e-12 else meanTail
        nH = len(recs[0].harmonicRatios)
        avgRec = DeTailRecord(
            instrumentId=instrument.id,
            midiPitch=p,
            dynamic=dynKey,
            sampleRate=cqtCfg.sampleRate,
            nCqtBins=cqtCfg.nBins,
            spectralCentroidHz=round(float(np.mean([r.spectralCentroidHz for r in recs])), 2),
            attackRms=round(float(np.mean([r.attackRms for r in recs])), 6),
            sustainRms=round(float(np.mean([r.sustainRms for r in recs])), 6),
            sustainCqtNorm=round(float(np.mean([r.sustainCqtNorm for r in recs])), 6),
            tailDecaySec=round(float(np.mean([r.tailDecaySec for r in recs])), 4),
            harmonicRatios=[round(float(np.mean([r.harmonicRatios[h] for r in recs])), 6) for h in range(nH)],
        )
        merged[p] = (avgRec, susUnit.astype(np.float32), tailUnit.astype(np.float32))
    return merged, channelStack


def _sliceProbeWavIntoTemplates(
    instrument: InstrumentSpec,
    pitches: list[int],
    wavPath: object,
    cqtCfg: CQTConfig,
    calCfg: CalibrationConfig,
    ffmpegPath: object = None,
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
