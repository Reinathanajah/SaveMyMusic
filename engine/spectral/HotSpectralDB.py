from __future__ import annotations

import math
from dataclasses import dataclass

import librosa
import numpy as np

from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.spectral.CQTNMF import (
    computePhaseInvariantCqt,
    tuningBinsToA4Hz,
    tuningBinsToCents,
)

MIDI_MIN_88 = 21  # A0 (27.50 Hz)
MIDI_MAX_88 = 108  # C8 (4186.01 Hz)
N_KEYS_88 = 88
MICRO_HOP_LENGTH = 256  # 5.805 ms @ 44.1 kHz (exact 4:1 Transkun / 2:1 CQT sub-clock)
_RAILSBACK_CENTS = 40.0
_TRANSKUN_HOP = 1024
_TRANSKUN_STEP_FRAMES = 345
_TRANSKUN_PAD_SAMPLES = 352800  # ceil(8 * 44100)


def transkunFrameToWallSec(segIdx: int, frameIdx: int, tuningCents: float = 0.0) -> float:
    """Map Transkun V2 `(segIdx, frameIdx)` to exact wall-clock seconds (`0` drift for |cents|<=25c)."""
    rho = 1.0 if abs(tuningCents) <= 25.0 else (2.0 ** (tuningCents / 1200.0))
    samples = (_TRANSKUN_STEP_FRAMES * int(segIdx) + int(frameIdx)) * _TRANSKUN_HOP - _TRANSKUN_PAD_SAMPLES
    return float(samples) / (44100.0 * rho)


@dataclass
class HotSpectralDB:
    """
    Local-only pitch-compressed `float32` 3-band Multi-Resolution Spectral Database (`hop_micro=256`):
      - `vCqt`: `[nBins, T_cqt]` tuning-compensated CQT magnitude (`float32`, `hop=512`)
      - `pitchMagH1`: `[88, T_micro]` 3-band Gabor fundamental magnitude (`float32`, `hop=256`, MIDI `21..108`)
      - `pitchMagH2`: `[88, T_micro]` Railsback-locked 2nd harmonic magnitude (`float32`, full STFT bandwidth)
      - `pitchSnrDb`: `[88, T_micro]` local spectral prominence `SNR_local` in dB (`float32`)
      - `pitchD2PhiS4`: `[88, T_micro]` critical-overlap (50%) stride-`s` 2nd phase diff in radians (`float32`)
      - `pitchAttackFlux`: `[88, T_micro]` fast `5.805 ms` pitch-resolved positive onset flux (`float32`)
      - `transientFlux`: `[T_cqt]` broadband onset strength aligned to `vCqt` (`float32`)
    """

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

    def midiToCqtBin(self, midiPitch: int) -> int:
        """Map MIDI pitch onto the canonical `A4=440 Hz` CQT bin index."""
        fHz = float(librosa.midi_to_hz(midiPitch))
        fmin = float(librosa.midi_to_hz(self.fminMidi))
        b = int(round(self.binsPerOctave * math.log2(max(fHz / fmin, 1e-6))))
        return max(0, min(self.vCqt.shape[0] - 1, b))

    def wallSecToMicroCoord(self, tWallSec: float) -> float:
        """Continuous micro-frame coordinate `u = t_wall * (sampleRate / microHopLength)`."""
        return float(tWallSec) * (float(self.sampleRate) / float(self.microHopLength))

    def _pitchStride(self, midiPitch: int) -> int:
        nFft = 4096 if midiPitch <= 77 else 2048
        return max(1, nFft // (2 * self.microHopLength))

    def pitchTonalMetrics(
        self,
        midiPitch: int,
        t0Sec: float,
        t1Sec: float,
        archetype: str = "hammered_plucked_poly",
    ) -> tuple[float, float, float]:
        """
        Fixed `A10` tonal gate returning `(cohS4, medFrameSnrDb, gTonal)` on `[t0Sec, t1Sec)`.
        - `bowed_strings`: bypasses vibrato-sensitive `cohS4`, gates on `medFrameSnrDb >= 10.0 dB`.
        - Piano/other: requires both `medFrameSnrDb >= 6.0 dB` and critical-overlap `cohS4 >= 0.45`.
        """
        pIdx = max(0, min(N_KEYS_88 - 1, int(midiPitch) - MIDI_MIN_88))
        nMicro = self.pitchD2PhiS4.shape[1]
        if nMicro < 2:
            return 0.0, 0.0, 0.0
        m0 = max(0, min(nMicro - 1, int(round(t0Sec / self.microFrameDurationSec))))
        m1 = max(m0 + 1, min(nMicro, int(round(t1Sec / self.microFrameDurationSec))))
        snrSlice = self.pitchSnrDb[pIdx, m0:m1]
        medSnrDb = float(np.median(snrSlice)) if len(snrSlice) > 0 else 0.0

        d2Slice = self.pitchD2PhiS4[pIdx, m0:m1]
        stride = self._pitchStride(midiPitch)
        sub = d2Slice[::stride] if len(d2Slice) >= 2 * stride else d2Slice
        cohS4 = float(np.abs(np.mean(np.exp(1j * sub.astype(np.float64))))) if len(sub) > 0 else 0.0
        cohS4 = float(np.clip(cohS4, 0.0, 1.0))

        if archetype == "bowed_strings":
            gTonal = 1.0 if medSnrDb >= 10.0 else 0.0
        else:
            gTonal = 1.0 if (medSnrDb >= 6.0 and cohS4 >= 0.45) else 0.0
        return cohS4, medSnrDb, gTonal

    def pitchPhaseCoherence(self, midiPitch: int, f0Idx: int, f1Idx: int) -> float:
        """
        Backward-compatible `A10` tonal evidence on CQT frame indices `[f0Idx, f1Idx)`.
        Blends `SNR_local (dB)` prominence with critical-overlap `cohS4` so pure white noise
        and room silence score `< 0.20` while genuine struck/reverb/chord tones score `0.55..1.00`.
        """
        t0 = max(0.0, float(f0Idx) * self.frameDurationSec)
        t1 = max(t0 + self.frameDurationSec, float(f1Idx) * self.frameDurationSec)
        cohS4, medSnrDb, _ = self.pitchTonalMetrics(midiPitch, t0, t1)
        snrScore = float(np.clip((medSnrDb - 5.0) / 10.0, 0.0, 1.0))
        return float(np.clip(0.55 * snrScore + 0.45 * cohS4, 0.0, 1.0))

    def pitchAttackJumpDb(
        self,
        midiPitch: int,
        tSec: float,
        preWinSec: float = 0.040,
        atkWinSec: float = 0.030,
    ) -> float:
        """Measure `5.805 ms`-resolved attack energy jump `Delta_atk` in dB around `tSec` (silence-floor guarded)."""
        pIdx = max(0, min(N_KEYS_88 - 1, int(midiPitch) - MIDI_MIN_88))
        nMicro = self.pitchMagH1.shape[1]
        if nMicro < 2:
            return 0.0
        mMid = max(0, min(nMicro - 1, int(round(tSec / self.microFrameDurationSec))))
        nPre = max(1, int(round(preWinSec / self.microFrameDurationSec)))
        nAtk = max(1, int(round(atkWinSec / self.microFrameDurationSec)))
        preSlice = self.pitchMagH1[pIdx, max(0, mMid - nPre) : max(1, mMid)]
        atkSlice = self.pitchMagH1[pIdx, mMid : min(nMicro, mMid + nAtk + 1)]
        ePre = float(np.mean(preSlice)) if len(preSlice) > 0 else 0.0
        eAtk = float(np.max(atkSlice)) if len(atkSlice) > 0 else 0.0
        # H-08: Guard against 0/1e-6 division in lead-in silence (+46.7 dB artifact)
        p95 = float(np.percentile(self.pitchMagH1, 95)) if self.pitchMagH1.size else 0.0
        noiseFloor = max(1e-3, 0.005 * p95)
        if eAtk < noiseFloor:
            return 0.0
        return float(np.clip(20.0 * math.log10((eAtk + noiseFloor) / (ePre + noiseFloor)), -20.0, 50.0))

    def frameRmsRelDb(self, t0Sec: float, t1Sec: float) -> tuple[float, float]:
        """H-08: Return `(localRmsDb, localRmsDb - globalMedianRmsDb)` over `[t0Sec, t1Sec)`."""
        if self.frameRmsDb is None or self.frameRmsDb.size == 0:
            return -25.0, 0.0
        nMicro = int(self.frameRmsDb.shape[0])
        m0 = max(0, min(nMicro - 1, int(round(t0Sec / self.microFrameDurationSec))))
        m1 = max(m0 + 1, min(nMicro, int(round(t1Sec / self.microFrameDurationSec))))
        locDb = float(np.percentile(self.frameRmsDb[m0:m1], 75))
        return locDb, locDb - float(self.globalMedianRmsDb)

    def bandMaskingRatioDb(self, midiPitch: int, t0Sec: float, t1Sec: float) -> float:
        """H-08: Simultaneous Band Masking Ratio (dB) of nearby & sub-octave maskers vs target `midiPitch`."""
        pIdx = max(0, min(N_KEYS_88 - 1, int(midiPitch) - MIDI_MIN_88))
        nMicro = self.pitchMagH1.shape[1]
        if nMicro < 2:
            return 0.0
        m0 = max(0, min(nMicro - 1, int(round(t0Sec / self.microFrameDurationSec))))
        m1 = max(m0 + 1, min(nMicro, int(round(t1Sec / self.microFrameDurationSec))))
        eWin = np.mean(self.pitchMagH1[:, m0:m1], axis=1).astype(np.float64)
        eTgt = float(eWin[pIdx])
        lo, hi = max(0, pIdx - 12), min(N_KEYS_88, pIdx + 13)
        maskSq = 0.0
        for q in range(lo, hi):
            if q == pIdx:
                continue
            w = 1.0 if q < pIdx else 0.5
            maskSq += w * (float(eWin[q]) ** 2)
        for subOff in (12, 19, 24):
            qSub = pIdx - subOff
            if qSub >= 0:
                maskSq += float(eWin[qSub]) ** 2
        maskerRms = math.sqrt(maskSq)
        return float(np.clip(20.0 * math.log10((maskerRms + 1e-6) / (eTgt + 1e-6)), -20.0, 45.0))


def _bandSearchBounds(fHz: float, df: float, nFreqBins: int) -> tuple[int, int]:
    """Railsback `+-max(1 bin, 40 cents)` bin search window `[lo, hi]` inclusive."""
    center = int(round(fHz / df))
    halfCents = fHz * (2.0 ** (_RAILSBACK_CENTS / 1200.0) - 1.0)
    rad = max(1, int(math.ceil(halfCents / df)))
    lo = max(1, min(nFreqBins - 2, center - rad))
    hi = max(lo, min(nFreqBins - 2, center + rad))
    return lo, hi


def _extractBandFeatures(
    stftComplex: np.ndarray,
    midiList: list[int],
    sr: int,
    nFft: int,
    microHop: int,
    tuneScale: float,
    outH1: np.ndarray,
    outH2: np.ndarray,
    outSnr: np.ndarray,
    outD2: np.ndarray,
) -> None:
    """Compress one STFT band `[nFreq, T]` (`complex64`) into `[88, T]` `float32` pitch features."""
    mag = np.abs(stftComplex).astype(np.float32)
    phase = np.angle(stftComplex).astype(np.float32)
    nFreq, nT = mag.shape
    df = float(sr) / float(nFft)
    stride = max(1, nFft // (2 * microHop))

    for midi in midiList:
        pIdx = midi - MIDI_MIN_88
        f1 = float(librosa.midi_to_hz(midi)) * tuneScale
        lo, hi = _bandSearchBounds(f1, df, nFreq)
        subMag = mag[lo : hi + 1]
        bestRel = np.argmax(subMag, axis=0)
        bestBin = lo + bestRel
        tIdx = np.arange(nT)
        peakMag = mag[bestBin, tIdx]
        outH1[pIdx, :nT] = peakMag

        # Local sideband median SNR_local (dB): [lo-6..lo-2] U [hi+2..hi+6] with tiny silence floor
        sLeft = mag[max(1, lo - 6) : max(1, lo - 1)]
        sRight = mag[min(nFreq - 1, hi + 2) : min(nFreq, hi + 7)]
        side = np.concatenate([sLeft, sRight], axis=0) if (sLeft.size and sRight.size) else (sRight if sRight.size else sLeft)
        noiseFloor = np.maximum(
            np.median(side, axis=0) if side.size else np.zeros(nT, dtype=np.float32),
            1e-4,
        )
        snrDb = 20.0 * np.log10((peakMag + 1e-7) / (noiseFloor + 1e-7))
        outSnr[pIdx, :nT] = np.clip(snrDb, -10.0, 60.0).astype(np.float32)

        # Critical-overlap stride-s second phase difference along FIXED frequency bins (zero bin-hop phase jumps!)
        subPhase = phase[lo : hi + 1]
        d2 = np.zeros(nT, dtype=np.float32)
        if nT > 2 * stride:
            rawD2 = subPhase[:, 2 * stride :] - 2.0 * subPhase[:, stride:-stride] + subPhase[:, : -2 * stride]
            d2Bins = np.angle(np.exp(1j * rawD2)).astype(np.float32)
            d2[stride:-stride] = d2Bins[bestRel[stride:-stride], np.arange(nT - 2 * stride)]
            d2[:stride] = d2[stride]
            d2[-stride:] = d2[-stride - 1]
        outD2[pIdx, :nT] = d2

        # Railsback-locked H2 in [2*f1_actual, 2*f1_actual*1.035] across full STFT bandwidth
        f1Actual = bestBin.astype(np.float32) * df
        h2Lo = np.clip(np.floor((2.0 * f1Actual) / df).astype(np.int32) - 1, 1, nFreq - 1)
        h2Hi = np.clip(np.ceil((2.07 * f1Actual) / df).astype(np.int32) + 1, h2Lo, nFreq - 1)
        medLo, medHi = int(np.min(h2Lo)), int(np.max(h2Hi))
        if medLo < nFreq:
            outH2[pIdx, :nT] = np.max(mag[medLo : min(nFreq, medHi + 1)], axis=0)


def _computeMicroPitchBank(
    audioF32: np.ndarray,
    sr: int,
    microHop: int,
    tuneScale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pitch-compressed 3-band Gabor STFT bank `[88, T_micro]` in `float32` via 30s chunks."""
    nSamples = len(audioF32)
    nMicro = 1 + (nSamples // microHop)
    outH1 = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    outH2 = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    outSnr = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    outD2 = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    outFlux = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)

    bands = (
        (4096, list(range(MIDI_MIN_88, 78))),  # Band L+M: MIDI 21..77 (semitone-resolved @ df=10.77 Hz)
        (2048, list(range(78, MIDI_MAX_88 + 1))),  # Band H: MIDI 78..108 (df=21.53 Hz, semitone >= 44 Hz)
    )
    chunkFrames = max(128, int(round(30.0 * sr / microHop)))
    haloFrames = 16  # 4096 samples = 16 * 256 -> exact zero boundary error

    for fStart in range(0, nMicro, chunkFrames):
        fEnd = min(nMicro, fStart + chunkFrames)
        hStart = max(0, fStart - haloFrames)
        hEnd = min(nMicro, fEnd + haloFrames)
        s0 = hStart * microHop
        s1 = min(nSamples, (hEnd - 1) * microHop + 4096)
        ySeg = audioF32[s0:s1]
        if len(ySeg) < 4096:
            ySeg = np.pad(ySeg, (0, 4096 - len(ySeg)), mode="constant")

        localLen = hEnd - hStart
        tmpH1 = np.zeros((N_KEYS_88, localLen), dtype=np.float32)
        tmpH2 = np.zeros((N_KEYS_88, localLen), dtype=np.float32)
        tmpSnr = np.zeros((N_KEYS_88, localLen), dtype=np.float32)
        tmpD2 = np.zeros((N_KEYS_88, localLen), dtype=np.float32)

        for nFft, midiList in bands:
            stftC = librosa.stft(ySeg, n_fft=nFft, hop_length=microHop, window="hann", center=True)[:, :localLen]
            _extractBandFeatures(stftC, midiList, sr, nFft, microHop, tuneScale, tmpH1, tmpH2, tmpSnr, tmpD2)

        # Band H fast attack flux via n_fft=1024 (23.2 ms window, 5.805 ms hop)
        stftFast = np.abs(
            librosa.stft(ySeg, n_fft=1024, hop_length=microHop, window="hann", center=True)[:, :localLen]
        ).astype(np.float32)
        dfFast = float(sr) / 1024.0
        fastMag = tmpH1.copy()
        for midi in range(78, MIDI_MAX_88 + 1):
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


def buildHotSpectralDb(
    audio: np.ndarray,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile | None = None,
    vObsPrecomputed: np.ndarray | None = None,
) -> HotSpectralDB:
    """
    Build the pitch-compressed `float32` 3-band Multi-Resolution Hot Spectral Database (`hop=256`).
    Replaces legacy dense `[2049, T]` `float64` STFT tensors (~67x RAM reduction on long symphonies).
    """
    sr = int(cqtCfg.sampleRate)
    hop = int(cqtCfg.hopLength)
    microHop = MICRO_HOP_LENGTH
    tuning = float(hallProfile.tuningBins) if hallProfile is not None else 0.0

    yF32 = np.asarray(audio, dtype=np.float32)
    if vObsPrecomputed is not None:
        vCqt = np.asarray(vObsPrecomputed, dtype=np.float32)
    else:
        vCqt = computePhaseInvariantCqt(yF32, cqtCfg, tuning=tuning).astype(np.float32)

    fminHz = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    bpo = float(cqtCfg.binsPerOctave)
    cqtFreqs = (fminHz * (2.0 ** ((np.arange(vCqt.shape[0], dtype=np.float64) + tuning) / bpo))).astype(np.float32)
    tCents = tuningBinsToCents(tuning, binsPerOctave=cqtCfg.binsPerOctave)
    refA4 = tuningBinsToA4Hz(tuning, binsPerOctave=cqtCfg.binsPerOctave)
    tuneScale = 2.0 ** (tuning / max(1.0, bpo))

    pH1, pH2, pSnr, pD2, pFlux = _computeMicroPitchBank(yF32, sr, microHop, tuneScale)
    rmsMicro = librosa.feature.rms(y=yF32, frame_length=512, hop_length=microHop, center=True)[0].astype(np.float32)
    nMicro = pH1.shape[1]
    rmsMicro = np.pad(rmsMicro, (0, nMicro - len(rmsMicro))) if len(rmsMicro) < nMicro else rmsMicro[:nMicro]
    frameRmsDb = (20.0 * np.log10(np.maximum(rmsMicro, 1e-7))).astype(np.float32)
    activeDb = frameRmsDb[frameRmsDb > -58.0]
    globalMedDb = float(np.median(activeDb)) if activeDb.size > 0 else -40.0

    flux = librosa.onset.onset_strength(
        y=yF32, sr=sr, hop_length=hop, n_fft=1024, lag=1, max_size=3
    ).astype(np.float32)
    nCqtT = vCqt.shape[1]
    flux = np.pad(flux, (0, nCqtT - len(flux))) if len(flux) < nCqtT else flux[:nCqtT]

    return HotSpectralDB(
        sampleRate=sr,
        hopLength=hop,
        frameDurationSec=cqtCfg.frameDurationSec,
        microHopLength=microHop,
        microFrameDurationSec=float(microHop) / float(sr),
        tuningBins=tuning,
        vCqt=vCqt,
        cqtFreqsHz=cqtFreqs,
        pitchMagH1=pH1,
        pitchMagH2=pH2,
        pitchSnrDb=pSnr,
        pitchD2PhiS4=pD2,
        pitchAttackFlux=pFlux,
        transientFlux=flux,
        tuningCents=round(tCents, 2),
        referenceA4Hz=round(refA4, 2),
        binsPerOctave=int(cqtCfg.binsPerOctave),
        fminMidi=int(cqtCfg.fminMidi),
        frameRmsDb=frameRmsDb,
        globalMedianRmsDb=round(globalMedDb, 2),
    )
