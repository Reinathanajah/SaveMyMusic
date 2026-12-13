from __future__ import annotations

import math
from dataclasses import dataclass, field

import librosa
import numpy as np

from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.spectral.CQTNMF import (
    computePhaseInvariantCqt,
    tuningBinsToA4Hz,
    tuningBinsToCents,
)


@dataclass
class HotSpectralDB:
    """
    Local-only highest-precision `float64` Multi-Resolution Spectral Database:
      - `V_cqt`: tuning-compensated 252-bin CQT magnitude (`float64`)
      - `stft_hi_mag`: `n_fft=4096` high-frequency-resolution magnitude (`10.77 Hz` bins, `float64`)
      - `stft_hi_phase_coh`: per-bin instantaneous-frequency phase coherence (`0..1`, `float64`)
      - `transient_flux`: `n_fft=1024` fast attack transient flux (`11.6 ms` hop, `float64`)
      - `cqt_freqs_hz`: exact center frequency in Hz of each CQT bin (`float64`)
    """

    sampleRate: int
    hopLength: int
    frameDurationSec: float
    tuningBins: float
    vCqt: np.ndarray
    cqtFreqsHz: np.ndarray
    stftHiMag: np.ndarray
    stftHiPhaseCoh: np.ndarray
    stftHiFreqsHz: np.ndarray
    transientFlux: np.ndarray
    tuningCents: float = 0.0
    referenceA4Hz: float = 440.0
    binsPerOctave: int = 36
    fminMidi: int = 24
    barCache: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)

    def midiToCqtBin(self, midiPitch: int) -> int:
        """Map MIDI pitch onto the tuning-compensated canonical `A4=440 Hz` CQT bin index."""
        fHz = float(librosa.midi_to_hz(midiPitch))
        fmin = float(librosa.midi_to_hz(self.fminMidi))
        b = int(round(self.binsPerOctave * math.log2(max(fHz / fmin, 1e-6))))
        return max(0, min(self.vCqt.shape[0] - 1, b))

    def pitchPhaseCoherence(self, midiPitch: int, f0Idx: int, f1Idx: int) -> float:
        """
        Measure narrowband sinusoidal phase coherence (instantaneous-frequency circular
        resultant length `|mean_t exp(j * d2phi_t)|`) around fundamental `f0` and `2*f0`
        in `float64` 4096-point STFT (compensated for exact live concert tuning `tuning_bins`).
        Real piano/orchestral tones have high coherence (`~0.55..0.98`), whereas broadband
        hall noise / silence / diffuse tails have low coherence (`< 0.35`).
        """
        nBins, nFrames = self.stftHiPhaseCoh.shape
        a = max(0, min(nFrames - 1, f0Idx))
        b = max(a + 2, min(nFrames, f1Idx))
        fHz = float(librosa.midi_to_hz(midiPitch)) * (
            2.0 ** (self.tuningBins / float(max(1, self.binsPerOctave)))
        )
        df = float(self.sampleRate) / 4096.0
        scores: list[float] = []
        for k in (1, 2):
            binK = int(round((fHz * k) / df))
            if 1 <= binK < nBins - 1:
                # Pick the single strongest bin in [bin_k-1..bin_k+1], then take temporal resultant length
                magP = np.mean(self.stftHiMag[binK - 1 : binK + 2, a:b], axis=1)
                bestOff = int(np.argmax(magP))
                d2Slice = self.stftHiPhaseCoh[binK - 1 + bestOff, a:b]
                resLen = float(np.abs(np.mean(np.exp(1j * d2Slice))))
                scores.append(resLen)
        if not scores:
            return 0.5
        return float(np.clip(0.65 * scores[0] + 0.35 * scores[-1], 0.0, 1.0))


def buildHotSpectralDb(
    audio: np.ndarray,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile | None = None,
    vObsPrecomputed: np.ndarray | None = None,
) -> HotSpectralDB:
    """
    Build the local-only `float64` Multi-Resolution Reassigned DFT + CQT Hot Database.
    Computed once per recovery run in ~1.5-2.5s on CPU for a 4-minute piece.
    """
    sr = int(cqtCfg.sampleRate)
    hop = int(cqtCfg.hopLength)
    tuning = float(hallProfile.tuningBins) if hallProfile is not None else 0.0

    if vObsPrecomputed is not None:
        vCqt = np.asarray(vObsPrecomputed, dtype=np.float64)
    else:
        vCqt = computePhaseInvariantCqt(audio, cqtCfg, tuning=tuning).astype(np.float64)

    fminHz = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    bpo = float(cqtCfg.binsPerOctave)
    # Exact physical center frequencies of the tuning-shifted CQT bins!
    cqtFreqs = fminHz * (2.0 ** ((np.arange(vCqt.shape[0], dtype=np.float64) + tuning) / bpo))
    tCents = tuningBinsToCents(tuning, binsPerOctave=cqtCfg.binsPerOctave)
    refA4 = tuningBinsToA4Hz(tuning, binsPerOctave=cqtCfg.binsPerOctave)

    # High-precision float64 4096-point STFT for instantaneous-frequency phase coherence
    y64 = np.asarray(audio, dtype=np.float64)
    nFftHi = 4096
    sHi = librosa.stft(y64, n_fft=nFftHi, hop_length=hop, window="hann", center=True)
    magHi = np.abs(sHi).astype(np.float64)

    # Store raw second-order phase difference `d2phi` (radians) for exact circular resultant
    # length `|mean_t exp(j * d2phi)|` (true sinusoidal partials -> ~0.7..0.99; noise -> ~0.2..0.35!)
    phase = np.angle(sHi)
    nBinsHi, nFramesHi = phase.shape
    coh = np.zeros((nBinsHi, nFramesHi), dtype=np.float64)
    if nFramesHi >= 3:
        d1 = np.diff(phase, axis=1)
        d2 = np.diff(d1, axis=1)
        coh[:, 1:-1] = d2
        coh[:, 0] = d2[:, 0]
        coh[:, -1] = d2[:, -1]
    stftFreqs = np.fft.rfftfreq(nFftHi, d=1.0 / float(sr))

    # Fast 1024-point transient onset flux aligned to exact CQT frames
    flux = librosa.onset.onset_strength(
        y=audio.astype(np.float32, copy=False),
        sr=sr,
        hop_length=hop,
        n_fft=1024,
        lag=1,
        max_size=3,
    ).astype(np.float64)
    nCqtT = vCqt.shape[1]
    if len(flux) < nCqtT:
        flux = np.pad(flux, (0, nCqtT - len(flux)))
    else:
        flux = flux[:nCqtT]

    # Align STFT frame count with CQT frame count
    if magHi.shape[1] < nCqtT:
        padW = nCqtT - magHi.shape[1]
        magHi = np.pad(magHi, ((0, 0), (0, padW)))
        coh = np.pad(coh, ((0, 0), (0, padW)), mode="edge")
    else:
        magHi = magHi[:, :nCqtT]
        coh = coh[:, :nCqtT]

    return HotSpectralDB(
        sampleRate=sr,
        hopLength=hop,
        frameDurationSec=cqtCfg.frameDurationSec,
        tuningBins=tuning,
        vCqt=vCqt,
        cqtFreqsHz=cqtFreqs,
        stftHiMag=magHi,
        stftHiPhaseCoh=coh,
        stftHiFreqsHz=stftFreqs,
        transientFlux=flux,
        tuningCents=round(tCents, 2),
        referenceA4Hz=round(refA4, 2),
        binsPerOctave=int(cqtCfg.binsPerOctave),
        fminMidi=int(cqtCfg.fminMidi),
    )
