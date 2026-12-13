# 07. Hall Reverb Acoustics & Unwrapped Concert Tuning

> Blind concert-hall RT60 estimation, wet/dry ratio, HF damping, and unwrapped concert A4 pitch calibration in `HallReverb.py`.

## Acoustic Environment Profiling

Live concert recordings (e.g., Berlin Philharmonie or Carnegie Hall) exhibit 1.2-2.6 s reverberation tails and concert pitch raised to `A4 = 442-445 Hz` (+8 to +20 cents). Comparing dry MuseScore 4 playback directly against a reverberant, raised-pitch hall recording without compensation produces severe false CQT residuals.

`estimateHallAcoustics` computes a `HallAcousticProfile` directly from the mono PCM waveform:

1. **RT60 Reverberation Time (`rt60Sec`)**: Identifies decay segments after strong energy drops and applies Schroeder backward-integration linear regression in dB space, extrapolating the $-60\text{ dB}$ decay time:
   $$T_{60} = \frac{-60}{\text{slope}_{\text{dB/s}}}$$
2. **Wet/Dry Ratio (`wetDryRatio`)**: Estimates sustained diffuse-tail energy relative to transient direct attacks.
3. **High-Frequency Damping (`hfDampingRatio`)**: Compares decay rate above `2.5 kHz` against mid-band `250-1500 Hz` decay to characterize air absorption and hall warmth.
4. **Unwrapped Concert Pitch (`tuningBins`, `referenceA4Hz`)**: Calls `estimateAudioTuningBins` (via lazy import to avoid circular dependency with `CQTNMF`), resolving historical wrapping artifacts at `binsPerOctave = 36` (where $\pm 16.7\text{ cents}$ previously wrapped backwards) so `+16.5c` (`A4 = 444.2 Hz`) and `+22.0c` (`A4 = 445.6 Hz`) are measured accurately.

## Downstream Consumers

- `HotSpectralDB`: Builds a tuning-shifted 36-bpo CQT frequency grid matched to `referenceA4Hz`.
- `BusPhysics`: Applies a causal exponential hall transfer operator parameterized by `rt60Sec`, `wetDryRatio`, and `hfDampingRatio` during Dual-Clock Bus synthesis comparisons.
- `MuseScoreAdapter` & `AcousticLayer`: Configures post-notation reverb aux send and treble-shelf damping.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/ingress/HallReverb.py` | `engine.ingress.HallReverb` | 404 | 11 | 1 | 10 |

### `engine/ingress/HallReverb.py`
#### Classes & Data Contracts

- **`HallAcousticProfile(CamelModel)`**: Measured concert hall acoustics & live pitch calibration extracted from target recording.
  - Fields: `rt60Sec`, `preDelayMs`, `wetDryRatio`, `hfDampingRatio`, `tuningBins`, `tuningCents`, `referenceA4Hz`, `decaySegmentsUsed`, `hallClass`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `estimateHallAcoustics` | `(audio, sampleRate, cqtCfg)` -> `HallAcousticProfile` | 11 | Unit 1A Concert Hall Acoustic Profiler: |
| `synthesizeHallRir` | `(profile, sampleRate, maxRirSec)` -> `np.ndarray` | 3 | Synthesize a deterministic dual-band frequency-damped Concert Hall Room Impulse Response (RIR) |
| `applyHallConvolution` | `(dryAudio, profile, sampleRate)` -> `np.ndarray` | 3 | Convolve dry audio with the estimated Concert Hall RIR, preserving length and RMS scale. |
| `applyCausalHallDereverb` | `(audio, profile, sampleRate, minRt60Sec)` -> `np.ndarray` | 5 | F03 Pure-DSP Causal Late-Reverb Wiener Dereverberation Operator: |
| `computeHallMatchedCqtResidual` | `(liveAudio, dryRenderAudio, hallProfile, cqtCfg, codecWeights, synTuningBins)` -> `tuple[float, float, float]` | 6 | Compute tuning-compensated, Hall-RT60-matched, codec-weighted CQT residual between |

---**Navigation:** [Wiki Home](Home.md) | Prev: [06. FFmpeg Audio Ingress & Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) | Next: [08. Social Lossy Codec Profiles](08-Social-Lossy-Codec-Profiles.md)
