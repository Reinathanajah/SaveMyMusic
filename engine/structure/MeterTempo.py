from __future__ import annotations

import librosa
import numpy as np

from engine.Schema import BeatWindow


def _foldBpmToSweetspot(bpm: float, bpmMin: float, bpmMax: float) -> float:
    if not np.isfinite(bpm) or bpm <= 1.0:
        return 100.0
    while bpm < bpmMin:
        bpm *= 2.0
    while bpm > bpmMax:
        bpm *= 0.5
    return float(bpm)


def estimateTempoAndMeter(
    audio: np.ndarray,
    sampleRate: int,
    defaultBpm: float = 100.0,
    bpmMin: float = 48.0,
    bpmMax: float = 180.0,
    hopLength: int = 512,
) -> tuple[float, int, int, list[float]]:
    """Estimate sweetspot BPM, time signature (3/4 vs 4/4), and beat times (sec)."""
    duration = len(audio) / float(sampleRate) if len(audio) else 0.0
    if duration < 0.8 or float(np.max(np.abs(audio))) < 1e-6:
        beatStep = 60.0 / defaultBpm
        beats = list(np.arange(0.0, duration, beatStep))
        return defaultBpm, 4, 4, [float(b) for b in beats]

    onsetEnv = librosa.onset.onset_strength(y=audio, sr=sampleRate, hop_length=hopLength)
    tempoRaw, beatFrames = librosa.beat.beat_track(
        onset_envelope=onsetEnv,
        sr=sampleRate,
        hop_length=hopLength,
        start_bpm=defaultBpm,
        tightness=100,
    )
    bpmVal = float(np.atleast_1d(tempoRaw)[0])
    bpm = _foldBpmToSweetspot(bpmVal if bpmVal > 1.0 else defaultBpm, bpmMin, bpmMax)

    beatTimes = librosa.frames_to_time(beatFrames, sr=sampleRate, hop_length=hopLength)
    if len(beatTimes) < 2:
        beatStep = 60.0 / bpm
        beatTimes = np.arange(0.0, duration, beatStep)

    # Estimate 3/4 vs 4/4 meter via beat-synchronous linear RMS accent autocorrelation
    # (linear RMS preserves strong/weak downbeat amplitude contrast better than log-dB spectral flux)
    timeSigNum = 4
    timeSigDen = 4
    if len(beatFrames) >= 9:
        rmsEnv = librosa.feature.rms(y=audio, frame_length=2048, hop_length=hopLength)[0]
        medianStep = max(2, int(round(float(np.median(np.diff(beatFrames))))))
        winAfter = max(2, int(round(0.45 * medianStep)))
        beatStrengths = np.array(
            [
                float(
                    np.max(
                        rmsEnv[
                            max(0, int(f) - 1) : min(len(rmsEnv), int(f) + winAfter)
                        ]
                    )
                )
                for f in beatFrames
                if int(f) < len(rmsEnv)
            ],
            dtype=np.float64,
        )
        if len(beatStrengths) >= 9:
            beatStrengths = beatStrengths - np.mean(beatStrengths)
            denom = float(np.dot(beatStrengths, beatStrengths))
            if denom > 1e-12:
                corr3 = float(np.dot(beatStrengths[:-3], beatStrengths[3:])) / denom
                corr4 = float(np.dot(beatStrengths[:-4], beatStrengths[4:])) / denom
                if corr3 > corr4 + 0.15 and corr3 > 0.25:
                    timeSigNum = 3

    return float(bpm), timeSigNum, timeSigDen, [float(t) for t in beatTimes]


def buildOverlappingWindows(
    segmentStartSec: float,
    segmentEndSec: float,
    tempoBpm: float,
    timeSigNum: int = 4,
    timeSigDen: int = 4,
    hopBeats: int = 1,
) -> list[BeatWindow]:
    """
    Generate 1-beat-hop overlapping bar-length windows (e.g. 1/4-4/4, 2/4-5/4, 3/4-6/4 in 3/4).
    """
    duration = max(0.0, segmentEndSec - segmentStartSec)
    if duration <= 0.0 or tempoBpm <= 0.0:
        return []

    secPerBeat = 60.0 / tempoBpm
    totalBeats = max(float(timeSigNum), duration / secPerBeat)
    windowBeats = max(1, int(timeSigNum))
    hop = max(1, int(hopBeats))

    windows: list[BeatWindow] = []
    b = 0
    idx = 0
    while b < totalBeats:
        bEnd = b + windowBeats
        t0 = segmentStartSec + b * secPerBeat
        t1 = min(segmentEndSec, segmentStartSec + bEnd * secPerBeat)
        if t1 <= t0 + 1e-4:
            break
        # 1-indexed musical beat span label (e.g. "1/4-4/4" for 3-beat span starting at beat 1)
        label = f"{b + 1}/{timeSigDen}-{bEnd + 1}/{timeSigDen}"
        windows.append(
            BeatWindow(
                windowIndex=idx,
                startBeat=float(b),
                endBeat=float(bEnd),
                startSec=round(t0, 4),
                endSec=round(t1, 4),
                label=label,
            )
        )
        idx += 1
        if t1 >= segmentEndSec - 1e-4:
            break
        b += hop

    return windows
