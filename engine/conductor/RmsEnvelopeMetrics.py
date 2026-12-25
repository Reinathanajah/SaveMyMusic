"""Time-locked bar/20ms RMS envelope metrics and telemetry model for `RMSGainCalibrator`."""
from __future__ import annotations

import math

import numpy as np

from engine.ingress.FFmpegLoader import alignAudioToLeadIn
from engine.Schema import CamelModel, CandidateNoteGraph
from engine.structure.BarGridSSOT import resolveBeatStepForMeter


class ClosedLoopRMSCalibrationReport(CamelModel):
    """Telemetry from Sprint 10 (`F25`) 1-Pass Closed-Loop MuseSounds Core Bar RMS Calibration."""

    beatsCalibrated: int = 0
    barsMeasured: int = 0
    headroomShiftDb: float = 0.0
    dynamicLevelsChanged: int = 0
    barRmsMaeDb: float = 0.0
    barRmsRmseDb: float = 0.0
    barRmsCorr: float = 0.0
    raw20msEnvCorr: float = 0.0
    introDiffDb: float = 0.0


def _toMonoFloat64(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            return np.zeros(0, dtype=np.float64)
        arr = np.mean(arr, axis=0) if arr.shape[0] <= arr.shape[1] else np.mean(arr, axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite audio sample (NaN/Inf)")
    return arr


def _rmsDb(seg: np.ndarray) -> float:
    arr = _toMonoFloat64(seg)
    if arr.size == 0:
        return -140.0
    return 20.0 * math.log10(max(1e-7, math.sqrt(float(np.mean(arr * arr)))))


def _segDb(arr: np.ndarray, t0: float, t1: float, sampleRate: int) -> float:
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    mono = _toMonoFloat64(arr)
    nS = len(mono)
    if nS == 0 or t1 <= t0 or t1 <= 0.0 or t0 >= float(nS) / float(sampleRate):
        return -140.0
    s0 = max(0, int(round(t0 * sampleRate)))
    s1 = min(nS, int(round(t1 * sampleRate)))
    if s1 <= s0:
        return -140.0
    return _rmsDb(mono[s0:s1])


def _safeCorr(x: np.ndarray, y: np.ndarray, minStd: float = 1e-8) -> float:
    xArr, yArr = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if not (np.all(np.isfinite(xArr)) and np.all(np.isfinite(yArr))):
        raise ValueError("Non-finite value in _safeCorr input")
    if len(xArr) < 2 or len(xArr) != len(yArr) or np.std(xArr) <= minStd or np.std(yArr) <= minStd:
        return 0.0
    c = float(np.corrcoef(xArr, yArr)[0, 1])
    return c if math.isfinite(c) else 0.0


def _compute20msFrameCorrs(a: np.ndarray, b: np.ndarray, sampleRate: int) -> tuple[float, float]:
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    aM, bM = _toMonoFloat64(a), _toMonoFloat64(b)
    n = min(len(aM), len(bM))
    hop = max(1, int(round(0.020 * sampleRate)))
    win = hop * 2
    if n < win:
        return 0.0, 0.0
    nFr = (n - win) // hop + 1
    if nFr < 4:
        return 0.0, 0.0
    nBlk = nFr + 1
    aBlk = aM[: nBlk * hop].reshape(nBlk, hop)
    bBlk = bM[: nBlk * hop].reshape(nBlk, hop)
    mA = np.mean(aBlk * aBlk, axis=1)
    mB = np.mean(bBlk * bBlk, axis=1)
    ra = np.sqrt(0.5 * (mA[:nFr] + mA[1 : nFr + 1]))
    rb = np.sqrt(0.5 * (mB[:nFr] + mB[1 : nFr + 1]))
    return _safeCorr(ra, rb), _safeCorr(20.0 * np.log10(np.maximum(ra, 1e-6)), 20.0 * np.log10(np.maximum(rb, 1e-6)))


def _unmeasurableMetrics() -> dict[str, float]:
    return {
        "bar_rms_mae_db": 99.0, "bar_rms_rmse_db": 99.0, "bar_rms_corr": 0.0, "bar_db_corr": 0.0,
        "raw_20ms_env_corr": 0.0, "raw_20ms_db_corr": 0.0, "intro_diff_db": 0.0, "bars_measured": 0.0,
    }


def _validateBeatTempos(beatTemposBpm: list[float]) -> None:
    for k, bpm in enumerate(beatTemposBpm):
        if isinstance(bpm, bool) or not math.isfinite(float(bpm)) or float(bpm) <= 0.0:
            raise ValueError(f"beatTemposBpm[{k}] must be finite and > 0, got {bpm!r}")


def _resolveCalibratorBeatsPerBar(graph: CandidateNoteGraph) -> int:
    spb = 60.0 / max(15.0, float(graph.tempoBpm))
    return max(
        1,
        int(round(resolveBeatStepForMeter(int(graph.timeSigNum), int(graph.timeSigDen), graph.beatTimesSec, spb, None))),
    )


def _measureBarRmsPairs(
    liveAudio: np.ndarray,
    aAligned: np.ndarray,
    bMatched: np.ndarray,
    beatTemposBpm: list[float],
    beatsPerBar: int,
    sampleRate: int,
    liveBeatTimesSec: list[float] | None,
) -> tuple[list[float], list[float]]:
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if beatsPerBar <= 0:
        raise ValueError(f"beatsPerBar must be > 0, got {beatsPerBar}")
    _validateBeatTempos(beatTemposBpm)
    n = len(bMatched)
    bpb = int(beatsPerBar)
    synStarts = [0.0]
    for bpm in beatTemposBpm:
        synStarts.append(synStarts[-1] + 60.0 / max(15.0, float(bpm)))
    nBars = max(1, len(beatTemposBpm) // bpb)
    useTrueLive = bool(liveBeatTimesSec and len(liveBeatTimesSec) >= len(beatTemposBpm))
    aOrig = _toMonoFloat64(liveAudio) if useTrueLive else aAligned

    barLa: list[float] = []
    barLb: list[float] = []
    for mI in range(nBars):
        bi0, bi1 = mI * bpb, min(len(synStarts) - 1, (mI + 1) * bpb)
        if bi0 >= len(synStarts) - 1 or bi1 <= bi0:
            break
        sb0 = max(0, min(n - 1, int(round(synStarts[bi0] * sampleRate))))
        sb1 = max(sb0 + 1, min(n, int(round(synStarts[bi1] * sampleRate))))
        if sb1 - sb0 < int(0.08 * sampleRate):
            continue
        if useTrueLive and liveBeatTimesSec is not None:
            lt0 = float(liveBeatTimesSec[bi0])
            lt1 = float(liveBeatTimesSec[bi1]) if bi1 < len(liveBeatTimesSec) else (lt0 + synStarts[bi1] - synStarts[bi0])
            laDb = _segDb(aOrig, lt0, lt1, sampleRate)
        else:
            laDb = _rmsDb(aOrig[sb0:sb1])
        lbDb = _rmsDb(bMatched[sb0:sb1])
        if laDb > -58.0 and lbDb > -58.0:
            barLa.append(laDb)
            barLb.append(lbDb)
    return barLa, barLb


def evaluateDryWavEnvelopeMetrics(
    liveAudio: np.ndarray,
    synAudio: np.ndarray,
    beatTemposBpm: list[float],
    beatsPerBar: int = 4,
    leadInSec: float = 0.0,
    sampleRate: int = 44100,
    liveBeatTimesSec: list[float] | None = None,
) -> dict[str, float]:
    """Measure exact time-locked acoustic envelope metrics on a real MuseScore 4.7.8 dry WAV."""
    if sampleRate <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if beatsPerBar <= 0:
        raise ValueError(f"beatsPerBar must be > 0, got {beatsPerBar}")
    _validateBeatTempos(beatTemposBpm)
    liveMono = _toMonoFloat64(liveAudio)
    synMono = _toMonoFloat64(synAudio)
    liveA = alignAudioToLeadIn(liveMono, sampleRate, leadInSec)
    n = min(len(liveA), len(synMono))
    if n < max(1024, int(0.5 * sampleRate)):
        return _unmeasurableMetrics()

    a = liveA[:n].astype(np.float64, copy=False)
    b = synMono[:n].astype(np.float64, copy=False)
    liveDb, synDb = _rmsDb(a), _rmsDb(b)
    if liveDb <= -58.0 or synDb <= -58.0:
        return _unmeasurableMetrics()
    rawEnv, rawDb = _compute20msFrameCorrs(a, b, sampleRate)

    bM = b * (10.0 ** ((liveDb - synDb) / 20.0))
    introN = min(n, int(round(20.0 * sampleRate)))
    introDiff = _rmsDb(bM[:introN]) - _rmsDb(a[:introN])

    barLa, barLb = _measureBarRmsPairs(
        liveMono, a, bM, beatTemposBpm, beatsPerBar, sampleRate, liveBeatTimesSec
    )
    if len(barLa) >= 2:
        laArr, lbArr = np.asarray(barLa, dtype=np.float64), np.asarray(barLb, dtype=np.float64)
        errs = (lbArr + float(np.median(laArr) - np.median(lbArr))) - laArr
        mae, rmse = float(np.mean(np.abs(errs))), float(np.sqrt(np.mean(errs * errs)))
        barDbCorr = _safeCorr(laArr, lbArr, minStd=1e-6)
        barLinCorr = _safeCorr(10.0 ** (laArr / 20.0), 10.0 ** (lbArr / 20.0))
    else:
        mae = rmse = 99.0
        barDbCorr = barLinCorr = 0.0

    return {
        "bar_rms_mae_db": round(mae, 3),
        "bar_rms_rmse_db": round(rmse, 3),
        "bar_rms_corr": round(barLinCorr, 4),
        "bar_db_corr": round(barDbCorr, 4),
        "raw_20ms_env_corr": round(rawEnv, 4),
        "raw_20ms_db_corr": round(rawDb, 4),
        "intro_diff_db": round(introDiff, 2),
        "bars_measured": float(len(barLa)),
    }
