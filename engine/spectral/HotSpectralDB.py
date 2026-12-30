from __future__ import annotations

import math
from dataclasses import dataclass, field

import librosa
import numpy as np

from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.spectral.CQTNMF import computePhaseInvariantCqt, tuningBinsToA4Hz, tuningBinsToCents

MIDI_MIN_88 = 21  # A0 (27.50 Hz)
MIDI_MAX_88 = 108  # C8 (4186.01 Hz)
N_KEYS_88 = 88
MICRO_HOP_LENGTH = 256  # 5.805 ms @ 44.1 kHz (exact 4:1 Transkun / 2:1 CQT sub-clock)
_RAILSBACK_CENTS = 40.0
_TRANSKUN_HOP = 1024
_TRANSKUN_STEP_FRAMES = 345
_TRANSKUN_PAD_SAMPLES = 352800  # ceil(8 * 44100)
TUNING_RESAMPLE_MIN_CENTS = 6.0


def transkunFrameToWallSec(
    segIdx: int,
    frameIdx: int,
    tuningCents: float = 0.0,
    sampleRate: float = 44100.0,
    timeScale: float | None = None,
) -> float:
    """Map Transkun V2 `(segIdx, frameIdx)` to non-negative wall-clock seconds aligned with `NeuralPiano`."""
    if not math.isfinite(tuningCents) or not math.isfinite(sampleRate) or sampleRate <= 0.0:
        raise ValueError(f"Invalid transkunFrameToWallSec params: tuningCents={tuningCents}, sampleRate={sampleRate}")
    if timeScale is not None:
        if not math.isfinite(float(timeScale)) or float(timeScale) <= 0.0:
            raise ValueError(f"Invalid timeScale={timeScale!r}")
        rho = float(timeScale)
    else:
        absC = abs(float(tuningCents))
        effCents = 0.0 if absC < TUNING_RESAMPLE_MIN_CENTS else float(tuningCents)
        rho = 2.0 ** (effCents / 1200.0)
    samples = (_TRANSKUN_STEP_FRAMES * int(segIdx) + int(frameIdx)) * _TRANSKUN_HOP - _TRANSKUN_PAD_SAMPLES
    return max(0.0, float(samples) / (float(sampleRate) * rho))


@dataclass
class HotSpectralDB:
    """Local pitch-compressed `float32` spectral database: decimated/CQT bass (`21..53`) + 2-band Hann STFT (`54..108`, `hop=256`)."""

    sampleRate: int
    hopLength: int
    frameDurationSec: float
    microHopLength: int
    microFrameDurationSec: float
    tuningBins: float
    vCqt: np.ndarray
    cqtFreqsHz: np.ndarray
    pitchMagH1: np.ndarray
    pitchMagH2: np.ndarray
    pitchSnrDb: np.ndarray
    pitchD2PhiS4: np.ndarray
    pitchAttackFlux: np.ndarray
    transientFlux: np.ndarray
    tuningCents: float = 0.0
    referenceA4Hz: float = 440.0
    binsPerOctave: int = 36
    fminMidi: int = MIDI_MIN_88
    frameRmsDb: np.ndarray | None = None
    globalMedianRmsDb: float = -30.0
    pitchSteadyMagH1: np.ndarray | None = None
    _globalH1P95: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._globalH1P95 = float(np.percentile(np.max(self.pitchMagH1, axis=0), 95)) if (self.pitchMagH1.size > 0 and self.pitchMagH1.ndim == 2) else 0.0

    def _validateMidi88(self, midiPitch: int) -> int:
        p = int(midiPitch)
        if not (MIDI_MIN_88 <= p <= MIDI_MAX_88):
            raise ValueError(f"midiPitch {p} out of 88-key range [{MIDI_MIN_88}, {MIDI_MAX_88}]")
        return p - MIDI_MIN_88

    def midiToCqtBin(self, midiPitch: int) -> int:
        """Map MIDI pitch onto the canonical `A4=440 Hz` CQT bin index."""
        fHz, fmin = float(librosa.midi_to_hz(midiPitch)), float(librosa.midi_to_hz(self.fminMidi))
        b = int(round(self.binsPerOctave * math.log2(max(fHz / fmin, 1e-6))))
        return max(0, min(self.vCqt.shape[0] - 1, b))

    def wallSecToMicroCoord(self, tWallSec: float) -> float:
        return float(tWallSec) * (float(self.sampleRate) / float(self.microHopLength))

    def _pitchStride(self, midiPitch: int) -> int:
        return max(1, (4096 if midiPitch <= 77 else 2048) // (2 * self.microHopLength))

    def pitchTonalMetrics(self, midiPitch: int, t0Sec: float, t1Sec: float, archetype: str = "hammered_plucked_poly") -> tuple[float, float, float]:
        """Fixed `A10` tonal gate returning `(cohS4, medFrameSnrDb, gTonal)` on `[t0Sec, t1Sec)`."""
        pIdx = self._validateMidi88(midiPitch)
        if not (math.isfinite(t0Sec) and math.isfinite(t1Sec)):
            raise ValueError(f"Non-finite window bounds: t0Sec={t0Sec}, t1Sec={t1Sec}")
        nMicro = self.pitchD2PhiS4.shape[1]
        if nMicro < 2 or t0Sec >= nMicro * self.microFrameDurationSec or t1Sec <= 0.0:
            return 0.0, 0.0, 0.0
        m0 = max(0, min(nMicro - 1, int(round(t0Sec / self.microFrameDurationSec))))
        m1 = max(m0 + 1, min(nMicro, int(round(t1Sec / self.microFrameDurationSec))))
        snrSlice, d2Slice = self.pitchSnrDb[pIdx, m0:m1], self.pitchD2PhiS4[pIdx, m0:m1]
        medSnrDb = float(np.median(snrSlice)) if len(snrSlice) > 0 else 0.0
        stride = self._pitchStride(midiPitch)
        sub = d2Slice[::stride] if len(d2Slice) >= 2 * stride else d2Slice
        cohS4 = float(np.clip(np.mean(np.cos(sub.astype(np.float64))), 0.0, 1.0)) if len(sub) > 0 else 0.0
        gTonal = (1.0 if medSnrDb >= 10.0 else 0.0) if archetype == "bowed_strings" else (1.0 if (medSnrDb >= 6.0 and cohS4 >= 0.45) else 0.0)
        return cohS4, medSnrDb, gTonal

    def pitchPhaseCoherence(self, midiPitch: int, f0Idx: int, f1Idx: int, archetype: str = "hammered_plucked_poly") -> float:
        """Backward-compatible `A10` tonal evidence on CQT frame indices `[f0Idx, f1Idx)`."""
        t0 = max(0.0, float(f0Idx) * self.frameDurationSec)
        t1 = max(t0 + self.frameDurationSec, float(f1Idx) * self.frameDurationSec)
        cohS4, medSnrDb, _ = self.pitchTonalMetrics(midiPitch, t0, t1, archetype=archetype)
        snrScore = float(np.clip((medSnrDb - 5.0) / 10.0, 0.0, 1.0))
        return snrScore if archetype == "bowed_strings" else float(np.clip(0.55 * snrScore + 0.45 * cohS4, 0.0, 1.0))

    def pitchAttackJumpDb(self, midiPitch: int, tSec: float, preWinSec: float = 0.040, atkWinSec: float = 0.030) -> float:
        """Measure `5.805 ms`-resolved attack energy jump `DeltaAtk` (dB) around `tSec` using cached `_globalH1P95`."""
        pIdx = self._validateMidi88(midiPitch)
        if not math.isfinite(tSec):
            raise ValueError(f"Non-finite tSec={tSec}")
        nMicro = self.pitchMagH1.shape[1]
        if nMicro < 2 or tSec >= nMicro * self.microFrameDurationSec or tSec < 0.0:
            return 0.0
        mMid = max(0, min(nMicro - 1, int(round(tSec / self.microFrameDurationSec))))
        nPre, nAtk = max(1, int(round(preWinSec / self.microFrameDurationSec))), max(1, int(round(atkWinSec / self.microFrameDurationSec)))
        preSlice = self.pitchMagH1[pIdx, max(0, mMid - nPre) : mMid] if mMid > 0 else np.empty(0, dtype=np.float32)
        atkSlice = self.pitchMagH1[pIdx, mMid : min(nMicro, mMid + nAtk + 1)]
        ePre, eAtk = (float(np.mean(preSlice)) if preSlice.size > 0 else 0.0), (float(np.max(atkSlice)) if atkSlice.size > 0 else 0.0)
        noiseFloor = max(1e-3, 0.005 * self._globalH1P95)
        if eAtk < noiseFloor:
            return 0.0
        return float(np.clip(20.0 * math.log10((eAtk + noiseFloor) / (ePre + noiseFloor)), -20.0, 50.0))

    def frameRmsRelDb(self, t0Sec: float, t1Sec: float) -> tuple[float, float]:
        """H-08: Return `(localRmsDb, localRmsDb - globalMedianRmsDb)` over `[t0Sec, t1Sec)`."""
        if self.frameRmsDb is None or self.frameRmsDb.size == 0:
            return -25.0, 0.0
        nMicro = int(self.frameRmsDb.shape[0])
        if t0Sec >= nMicro * self.microFrameDurationSec or t1Sec <= 0.0:
            return -80.0, -40.0
        m0 = max(0, min(nMicro - 1, int(round(t0Sec / self.microFrameDurationSec))))
        m1 = max(m0 + 1, min(nMicro, int(round(t1Sec / self.microFrameDurationSec))))
        locDb = float(np.percentile(self.frameRmsDb[m0:m1], 75))
        return locDb, locDb - float(self.globalMedianRmsDb)

    def bandMaskingRatioDb(self, midiPitch: int, t0Sec: float, t1Sec: float) -> float:
        """H-08: Simultaneous Band Masking Ratio (dB) of nearby & sub-octave maskers vs target `midiPitch`."""
        pIdx = self._validateMidi88(midiPitch)
        if not (math.isfinite(t0Sec) and math.isfinite(t1Sec)):
            raise ValueError(f"Non-finite window bounds: t0Sec={t0Sec}, t1Sec={t1Sec}")
        nMicro = self.pitchMagH1.shape[1]
        if nMicro < 2 or t0Sec >= nMicro * self.microFrameDurationSec or t1Sec <= 0.0:
            return 0.0
        m0 = max(0, min(nMicro - 1, int(round(t0Sec / self.microFrameDurationSec))))
        m1 = max(m0 + 1, min(nMicro, int(round(t1Sec / self.microFrameDurationSec))))
        eWin = np.mean(self.pitchMagH1[:, m0:m1], axis=1).astype(np.float64)
        eTgt = float(eWin[pIdx])
        lo, hi = max(0, pIdx - 12), min(N_KEYS_88, pIdx + 13)
        maskSq = sum((1.0 if q < pIdx else 0.5) * (float(eWin[q]) ** 2) for q in range(lo, hi) if q != pIdx)
        maskSq += sum(float(eWin[pIdx - subOff]) ** 2 for subOff in (19, 24) if pIdx - subOff >= 0)
        maskerRms = math.sqrt(maskSq)
        if maskerRms <= 1e-6 and eTgt <= 1e-6:
            return -20.0
        return float(np.clip(20.0 * math.log10((maskerRms + 1e-6) / (eTgt + 1e-6)), -20.0, 45.0))


def _bandSearchBounds(fHz: float, df: float, nFreqBins: int) -> tuple[int, int]:
    """Railsback `+-max(1 bin, 40 cents)` bin search window `[lo, hi]` inclusive."""
    center = int(round(fHz / df))
    halfCents = fHz * (2.0 ** (_RAILSBACK_CENTS / 1200.0) - 1.0)
    rad = max(1, int(math.ceil(halfCents / df)))
    lo = max(1, min(nFreqBins - 2, center - rad))
    hi = max(lo, min(nFreqBins - 2, center + rad))
    return lo, hi


def _padShortSegment(ySeg: np.ndarray, minLen: int) -> np.ndarray:
    """Pad ultra-short segments with reflect mode (matching STFT center=True) instead of abrupt zero-padding."""
    if len(ySeg) >= minLen:
        return ySeg
    padMode = "reflect" if len(ySeg) >= 2 else ("edge" if len(ySeg) == 1 else "constant")
    return np.pad(ySeg, (0, minLen - len(ySeg)), mode=padMode)


def _extractBandFeatures(
    stftComplex: np.ndarray, midiList: list[int], sr: int, nFft: int, winLength: int, microHop: int,
    tuneScale: float, outH1: np.ndarray, outH2: np.ndarray, outSnr: np.ndarray, outD2: np.ndarray,
) -> None:
    """Compress one STFT band `[nFreq, T]` (`complex64`) into coherent-gain normalized `[88, T]` `float32` features."""
    win = librosa.filters.get_window("hann", winLength, fftbins=True)
    cohGain = np.float32(2.0 / max(1e-12, float(np.sum(win))))
    mag, phase = (np.abs(stftComplex) * cohGain).astype(np.float32), np.angle(stftComplex).astype(np.float32)
    nFreq, nT = mag.shape
    df, nyquistHz = float(sr) / float(nFft), 0.5 * float(sr)
    stride, padFac, tIdx = max(1, winLength // (2 * microHop)), max(1, nFft // max(1, winLength)), np.arange(nT)
    for midi in midiList:
        pIdx = midi - MIDI_MIN_88
        lo, hi = _bandSearchBounds(float(librosa.midi_to_hz(midi)) * tuneScale, df, nFreq)
        subMag = mag[lo : hi + 1]
        bestRel = np.argmax(subMag, axis=0)
        bestBin = lo + bestRel
        peakMag = mag[bestBin, tIdx]
        outH1[pIdx, :nT] = peakMag
        sLeft = mag[max(1, lo - 6 * padFac) : max(1, lo - 1 * padFac)]
        sRight = mag[min(nFreq - 1, hi + 1 + 1 * padFac) : min(nFreq, hi + 1 + 6 * padFac)]
        side = np.concatenate([sLeft, sRight], axis=0) if (sLeft.size and sRight.size) else (sRight if sRight.size else sLeft)
        noiseFloor = np.maximum(np.median(side, axis=0) if side.size else np.zeros(nT, dtype=np.float32), 1e-4)
        outSnr[pIdx, :nT] = np.clip(20.0 * np.log10((peakMag + 1e-7) / (noiseFloor + 1e-7)), -10.0, 60.0).astype(np.float32)
        subPhase = phase[lo : hi + 1]
        d2 = np.zeros(nT, dtype=np.float32)
        if nT > 2 * stride:
            rawD2 = subPhase[:, 2 * stride :] - 2.0 * subPhase[:, stride:-stride] + subPhase[:, : -2 * stride]
            d2Bins = np.angle(np.exp(1j * rawD2)).astype(np.float32)
            d2[stride:-stride] = d2Bins[bestRel[stride:-stride], np.arange(nT - 2 * stride)]
            d2[:stride], d2[-stride:] = d2[stride], d2[-stride - 1]
        outD2[pIdx, :nT] = d2
        f1Actual = bestBin.astype(np.float32) * df
        validH2 = (2.0 * f1Actual) < nyquistHz
        if np.any(validH2):
            h2Lo = np.clip(np.floor((2.0 * f1Actual) / df).astype(np.int32) - 1, 1, nFreq - 1)
            h2Hi = np.clip(np.ceil((2.07 * f1Actual) / df).astype(np.int32) + 1, h2Lo, nFreq - 1)
            offs = np.arange(int(np.max(h2Hi - h2Lo)) + 1, dtype=np.int32)[:, None]
            h2Vals = np.max(mag[np.minimum(h2Lo[None, :] + offs, h2Hi[None, :]), tIdx[None, :]], axis=0)
            outH2[pIdx, :nT] = np.where(validH2, h2Vals, np.float32(0.0))
        else:
            outH2[pIdx, :nT] = np.float32(0.0)


def _computeMicroPitchBank(
    audioF32: np.ndarray,
    sr: int,
    microHop: int,
    tuneScale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute coherent-gain normalized multi-resolution Gabor STFT bank `[88, T_micro]` (`float32`)."""
    nSamples = len(audioF32)
    nMicro = 1 + (nSamples // microHop)
    outH1 = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    outH2 = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    outSnr = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    outD2 = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    outFlux = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)

    bands = (
        (4096, 4096, list(range(MIDI_MIN_88, 78))),  # Band L+M: MIDI 21..77 (92.9 ms Hann)
        (4096, 2048, list(range(78, MIDI_MAX_88 + 1))),  # Band H: MIDI 78..108 (46.4 ms Hann, 2x zero-pad)
    )
    fastWin = librosa.filters.get_window("hann", 1024, fftbins=True)
    fastGain = np.float32(2.0 / max(1e-12, float(np.sum(fastWin))))
    dfFast = float(sr) / 2048.0
    midWin = librosa.filters.get_window("hann", 2048, fftbins=True)
    midGain = np.float32(2.0 / max(1e-12, float(np.sum(midWin))))
    dfMid = float(sr) / 4096.0
    chunkFrames = max(128, int(round(30.0 * sr / microHop)))
    haloFrames = max(16, 4096 // max(1, microHop))

    for fStart in range(0, nMicro, chunkFrames):
        fEnd = min(nMicro, fStart + chunkFrames)
        hStart = max(0, fStart - haloFrames)
        hEnd = min(nMicro, fEnd + haloFrames)
        s0 = hStart * microHop
        s1 = min(nSamples, (hEnd - 1) * microHop + 4096)
        ySeg = _padShortSegment(audioF32[s0:s1], 4096)

        localLen = hEnd - hStart
        tmpH1 = np.zeros((N_KEYS_88, localLen), dtype=np.float32)
        tmpH2 = np.zeros((N_KEYS_88, localLen), dtype=np.float32)
        tmpSnr = np.zeros((N_KEYS_88, localLen), dtype=np.float32)
        tmpD2 = np.zeros((N_KEYS_88, localLen), dtype=np.float32)

        stftBandH: np.ndarray | None = None
        for nFft, winLen, midiList in bands:
            stftC = librosa.stft(
                ySeg, n_fft=nFft, win_length=winLen, hop_length=microHop, window="hann", center=True
            )[:, :localLen]
            if winLen == 2048:
                stftBandH = stftC
            _extractBandFeatures(stftC, midiList, sr, nFft, winLen, microHop, tuneScale, tmpH1, tmpH2, tmpSnr, tmpD2)

        # Fast coherent-gain attack flux (win=1024, 2x zero-pad n_fft=2048) shared smoothly across MIDI 66..108 (incl. 77/78!)
        stftFast = (
            np.abs(
                librosa.stft(ySeg, n_fft=2048, win_length=1024, hop_length=microHop, window="hann", center=True)[
                    :, :localLen
                ]
            )
            * fastGain
        ).astype(np.float32)
        fastMag = tmpH1.copy()
        if stftBandH is not None:
            magMid = (np.abs(stftBandH) * midGain).astype(np.float32)
            for midi in range(54, 70):
                pIdx = midi - MIDI_MIN_88
                f1 = float(librosa.midi_to_hz(midi)) * tuneScale
                loM, hiM = _bandSearchBounds(f1, dfMid, magMid.shape[0])
                vMid = np.max(magMid[loM : hiM + 1], axis=0)
                if midi < 61:
                    fastMag[pIdx] = vMid
                else:
                    loF, hiF = _bandSearchBounds(f1, dfFast, stftFast.shape[0])
                    vFast = np.max(stftFast[loF : hiF + 1], axis=0)
                    wFast = np.float32((midi - 60) / 10.0)
                    fastMag[pIdx] = (np.float32(1.0) - wFast) * vMid + wFast * vFast
        for midi in range(70, MIDI_MAX_88 + 1):
            pIdx = midi - MIDI_MIN_88
            f1 = float(librosa.midi_to_hz(midi)) * tuneScale
            lo, hi = _bandSearchBounds(f1, dfFast, stftFast.shape[0])
            fastMag[pIdx] = np.max(stftFast[lo : hi + 1], axis=0)
        tmpFlux = np.zeros_like(fastMag)
        if localLen >= 2:
            tmpFlux[:, 1:] = np.maximum(0.0, fastMag[:, 1:] - fastMag[:, :-1])

        cut0 = fStart - hStart
        cut1 = cut0 + (fEnd - fStart)
        outH1[:, fStart:fEnd] = tmpH1[:, cut0:cut1]
        outH2[:, fStart:fEnd] = tmpH2[:, cut0:cut1]
        outSnr[:, fStart:fEnd] = tmpSnr[:, cut0:cut1]
        outD2[:, fStart:fEnd] = tmpD2[:, cut0:cut1]
        outFlux[:, fStart:fEnd] = tmpFlux[:, cut0:cut1]

    return outH1, outH2, outSnr, outD2, outFlux


def _applyDecimatedBassH1(
    audioF32: np.ndarray, sr: int, microHop: int, tuneScale: float, outH1: np.ndarray,
) -> None:
    """Resolve `MIDI 21..53` semitone selectivity via 4x decimated STFT (`df=0.67/1.35 Hz`) preserving sharp attack."""
    nMicro = int(outH1.shape[1])
    if sr < 8000 or (microHop % 4) != 0 or len(audioF32) < 4096 or nMicro < 2:
        return
    from scipy.signal import resample_poly
    yDec = resample_poly(audioF32.astype(np.float64), 1, 4).astype(np.float32)
    srDec, hopDec = float(sr) / 4.0, microHop // 4
    nBass = 54 - MIDI_MIN_88
    decMag = np.zeros((nBass, nMicro), dtype=np.float32)
    for nFft, mLo, mHi in ((16384, MIDI_MIN_88, 36), (8192, 36, 54)):
        yIn = np.pad(yDec, (0, max(0, nFft - len(yDec))), mode="constant")
        win = librosa.filters.get_window("hann", nFft, fftbins=True)
        gain = np.float32(2.0 / max(1e-12, float(np.sum(win))))
        mag = (np.abs(librosa.stft(yIn, n_fft=nFft, win_length=nFft, hop_length=hopDec, window="hann", center=True)[:, :nMicro]) * gain).astype(np.float32)
        df = srDec / float(nFft)
        nFreq = mag.shape[0]
        for midi in range(mLo, mHi):
            f1 = float(librosa.midi_to_hz(midi)) * tuneScale
            bLo = max(1, min(nFreq - 2, int(math.ceil((f1 * (2.0 ** (-35.0 / 1200.0))) / df))))
            bHi = max(bLo, min(nFreq - 2, int(math.floor((f1 * (2.0 ** (35.0 / 1200.0))) / df))))
            decMag[midi - MIDI_MIN_88] = np.max(mag[bLo : bHi + 1], axis=0)
    dfCoarse = float(sr) / 4096.0
    coarseRanges = [_bandSearchBounds(float(librosa.midi_to_hz(m)) * tuneScale, dfCoarse, 2049) for m in range(MIDI_MIN_88, 54)]
    for i, (loI, hiI) in enumerate(coarseRanges):
        peers = [j for j, (loJ, hiJ) in enumerate(coarseRanges) if loJ <= hiI and loI <= hiJ]
        coarsePeak = np.max(decMag[peers], axis=0)
        sel = np.where(coarsePeak > 1e-7, decMag[i] / np.maximum(coarsePeak, 1e-7), np.float32(1.0))
        outH1[i] = outH1[i] * sel


def _applyCqtBassFeatures(
    vCqt: np.ndarray,
    cqtCfg: CQTConfig,
    cqtFreqs: np.ndarray,
    sr: int,
    microHop: int,
    outH2: np.ndarray,
    outSnr: np.ndarray,
    outSteadyH1: np.ndarray | None = None,
) -> None:
    """Populate semitone-resolved steady-state bass SNR & H2 (`MIDI 21..53`) from calibrated `vCqt`."""
    nCqtBins, nCqtT = vCqt.shape
    nMicro = outSnr.shape[1]
    if nCqtBins == 0 or nCqtT == 0 or nMicro == 0:
        return

    bpo = float(cqtCfg.binsPerOctave)
    lengths = librosa.filters.wavelet_lengths(
        freqs=cqtFreqs.astype(np.float64), sr=sr, window="hann", filter_scale=1.0, gamma=0.0
    )[0]
    vNorm = (vCqt * (2.0 / np.sqrt(np.maximum(lengths, 1.0))).astype(np.float32)[:, None]).astype(np.float32)

    u = np.arange(nMicro, dtype=np.float64) * (float(microHop) / float(max(1, int(cqtCfg.hopLength))))
    uClamped = np.clip(u, 0.0, float(nCqtT - 1))
    i0 = np.floor(uClamped).astype(np.int32)
    i1 = np.minimum(i0 + 1, nCqtT - 1)
    w1 = (uClamped - i0).astype(np.float32)
    w0 = np.float32(1.0) - w1

    rad = max(1, int(round(0.35 * bpo / 12.0)))
    octBins = int(round(bpo))
    h2Span = max(1, int(round(0.06 * bpo)))
    nyquistHz = 0.5 * float(sr)
    tCqt = np.arange(nCqtT)

    for midi in range(MIDI_MIN_88, 54):
        b = int(round((midi - int(cqtCfg.fminMidi)) * (bpo / 12.0)))
        if not (0 <= b < nCqtBins):
            continue
        pIdx = midi - MIDI_MIN_88
        lo, hi = max(0, b - rad), min(nCqtBins - 1, b + rad)
        sub = vNorm[lo : hi + 1]
        bestRel = np.argmax(sub, axis=0)
        bestBin = lo + bestRel
        h1Cqt = sub[bestRel, tCqt]

        sLeft = vNorm[max(0, lo - 6) : max(0, lo - 1)]
        sRight = vNorm[min(nCqtBins, hi + 2) : min(nCqtBins, hi + 7)]
        side = np.concatenate([sLeft, sRight], axis=0) if (sLeft.size and sRight.size) else (sRight if sRight.size else sLeft)
        nf = np.maximum(np.median(side, axis=0) if side.size else np.zeros(nCqtT, dtype=np.float32), 1e-4)
        snrCqt = np.clip(20.0 * np.log10((h1Cqt + 1e-7) / (nf + 1e-7)), -10.0, 60.0).astype(np.float32)

        h2LoRaw = bestBin + octBins
        validH2 = (h2LoRaw < nCqtBins) & ((2.0 * cqtFreqs[bestBin]) < nyquistHz)
        if np.any(validH2):
            h2Lo = np.clip(h2LoRaw, 0, nCqtBins - 1)
            h2Hi = np.clip(h2Lo + h2Span, h2Lo, nCqtBins - 1)
            offs = np.arange(h2Span + 1, dtype=np.int32)[:, None]
            bins2D = np.minimum(h2Lo[None, :] + offs, h2Hi[None, :])
            h2Cqt = np.where(validH2, np.max(vNorm[bins2D, tCqt[None, :]], axis=0), np.float32(0.0)).astype(np.float32)
        else:
            h2Cqt = np.zeros(nCqtT, dtype=np.float32)

        outH2[pIdx] = w0 * h2Cqt[i0] + w1 * h2Cqt[i1]
        outSnr[pIdx] = w0 * snrCqt[i0] + w1 * snrCqt[i1]
        if outSteadyH1 is not None:
            outSteadyH1[pIdx] = w0 * h1Cqt[i0] + w1 * h1Cqt[i1]


def _prepareMonoAudioF32(audio: np.ndarray, sr: int, hop: int) -> np.ndarray:
    """Validate audio & CQT sampling parameters and return contiguous finite mono `float32` waveform."""
    if sr <= 0 or hop <= 0:
        raise ValueError(f"cqtCfg sampleRate ({sr}) and hopLength ({hop}) must be positive")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] <= 2:
            arr = np.mean(arr, axis=0, dtype=np.float32)
        elif arr.shape[1] <= 2:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        else:
            raise ValueError(f"Unsupported 2D audio shape {arr.shape}; expected mono or stereo")
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D/stereo audio array, got ndim={arr.ndim}")
    if arr.size == 0:
        raise ValueError("audio must be non-empty")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("audio contains non-finite values (NaN or Inf)")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _validatePrecomputedCqt(
    vObsPrecomputed: np.ndarray,
    cqtCfg: CQTConfig,
    nSamples: int,
    tuning: float,
    vObsTuningBins: float | None,
) -> np.ndarray:
    """Validate shape, finiteness, non-negativity, and tuning alignment of `vObsPrecomputed` against `cqtCfg`."""
    vCqt = np.asarray(vObsPrecomputed, dtype=np.float32)
    if vCqt.ndim != 2 or vCqt.shape[0] != int(cqtCfg.nBins):
        raise ValueError(f"vObsPrecomputed shape mismatch: expected ({cqtCfg.nBins}, T), got {vCqt.shape}")
    expectedT = 1 + (nSamples // int(cqtCfg.hopLength))
    if vCqt.shape[1] <= 0 or abs(vCqt.shape[1] - expectedT) > 2:
        raise ValueError(f"vObsPrecomputed frame count mismatch: expected ~{expectedT}, got {vCqt.shape[1]}")
    if not bool(np.all(np.isfinite(vCqt))) or bool(np.any(vCqt < 0.0)):
        raise ValueError("vObsPrecomputed must contain finite non-negative magnitudes")
    if vObsTuningBins is not None:
        if not math.isfinite(float(vObsTuningBins)) or abs(float(vObsTuningBins) - tuning) > 1e-3:
            raise ValueError(
                f"vObsPrecomputed tuning mismatch: vObsTuningBins={vObsTuningBins} vs hallProfile.tuningBins={tuning}"
            )
    return vCqt


def buildHotSpectralDb(
    audio: np.ndarray, cqtCfg: CQTConfig, hallProfile: HallAcousticProfile | None = None,
    vObsPrecomputed: np.ndarray | None = None, vObsTuningBins: float | None = None,
) -> HotSpectralDB:
    """Build pitch-compressed `float32` Multi-Resolution Hot Spectral Database (`hop=256`)."""
    sr, hop, microHop = int(cqtCfg.sampleRate), int(cqtCfg.hopLength), MICRO_HOP_LENGTH
    tuning = float(hallProfile.tuningBins) if hallProfile is not None else 0.0
    if not math.isfinite(tuning):
        raise ValueError(f"hallProfile.tuningBins must be finite, got {tuning}")
    yF32 = _prepareMonoAudioF32(audio, sr, hop)
    vCqt = (
        _validatePrecomputedCqt(vObsPrecomputed, cqtCfg, len(yF32), tuning, vObsTuningBins)
        if vObsPrecomputed is not None
        else computePhaseInvariantCqt(yF32, cqtCfg, tuning=tuning).astype(np.float32)
    )
    fminHz, bpo = float(librosa.midi_to_hz(cqtCfg.fminMidi)), float(cqtCfg.binsPerOctave)
    cqtFreqs = (fminHz * (2.0 ** ((np.arange(vCqt.shape[0], dtype=np.float64) + tuning) / bpo))).astype(np.float32)
    tCents, refA4 = tuningBinsToCents(tuning, binsPerOctave=cqtCfg.binsPerOctave), tuningBinsToA4Hz(tuning, binsPerOctave=cqtCfg.binsPerOctave)
    tuneScale = 2.0 ** (tuning / max(1.0, bpo))
    pH1, pH2, pSnr, pD2, pFlux = _computeMicroPitchBank(yF32, sr, microHop, tuneScale)
    _applyDecimatedBassH1(yF32, sr, microHop, tuneScale, pH1)
    pSteadyH1 = pH1.copy()
    _applyCqtBassFeatures(vCqt, cqtCfg, cqtFreqs, sr, microHop, pH2, pSnr, pSteadyH1)
    rmsMicro = librosa.feature.rms(y=_padShortSegment(yF32, 512), frame_length=512, hop_length=microHop, center=True)[0].astype(np.float32)
    nMicro = pH1.shape[1]
    rmsMicro = np.pad(rmsMicro, (0, nMicro - len(rmsMicro))) if len(rmsMicro) < nMicro else rmsMicro[:nMicro]
    frameRmsDb = (20.0 * np.log10(np.maximum(rmsMicro, 1e-7))).astype(np.float32)
    activeDb = frameRmsDb[frameRmsDb > -58.0]
    globalMedDb = float(np.median(activeDb)) if activeDb.size > 0 else -40.0
    flux = librosa.onset.onset_strength(y=_padShortSegment(yF32, 1024), sr=sr, hop_length=hop, n_fft=1024, lag=1, max_size=3).astype(np.float32)
    nCqtT = vCqt.shape[1]
    flux = np.pad(flux, (0, nCqtT - len(flux))) if len(flux) < nCqtT else flux[:nCqtT]
    return HotSpectralDB(
        sampleRate=sr, hopLength=hop, frameDurationSec=cqtCfg.frameDurationSec,
        microHopLength=microHop, microFrameDurationSec=float(microHop) / float(sr),
        tuningBins=tuning, vCqt=vCqt, cqtFreqsHz=cqtFreqs, pitchMagH1=pH1, pitchMagH2=pH2,
        pitchSnrDb=pSnr, pitchD2PhiS4=pD2, pitchAttackFlux=pFlux, transientFlux=flux,
        tuningCents=round(tCents, 2), referenceA4Hz=round(refA4, 2), binsPerOctave=int(cqtCfg.binsPerOctave),
        fminMidi=int(cqtCfg.fminMidi), frameRmsDb=frameRmsDb, globalMedianRmsDb=round(globalMedDb, 2),
        pitchSteadyMagH1=pSteadyH1,
    )
