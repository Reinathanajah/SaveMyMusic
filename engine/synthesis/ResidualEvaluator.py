from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CQTConfig, ExportConfig
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import (
    CodecProfile,
    applyForwardCodecArray,
    applyForwardCodecFile,
    computeCodecCqtWeights,
)
from engine.Schema import (
    CandidateNoteGraph,
    InstrumentationPreset,
    NoteEvent,
    ResidualBar,
    RopeSlice,
)
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.structure.BarGridSSOT import interpBeatTime, resolveBeatStepForMeter

# Acoustic silence floor (~-66 dBFS RMS) separating digital/room noise floor from active music
_SILENCE_RMS_FLOOR: float = 5e-4
_SILENCE_CQT_BIN_FLOOR: float = 5e-4
_SMOOTH_KERNEL_3: np.ndarray = np.array([0.25, 0.5, 0.25], dtype=np.float64)


def _toMonoFiniteAudio(audio: np.ndarray, label: str = "audio") -> np.ndarray:
    """Fold 1D or stereo `(2, N)` / `(N, 2)` audio to 1D `float64`; fail-loud on NaN/Inf."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values (NaN or Inf)")
    if arr.ndim == 2:
        return np.mean(arr, axis=1) if (arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]) else np.mean(arr, axis=0)
    return arr.reshape(-1)


def _alignAudioLength(synMono: np.ndarray, nTarget: int) -> np.ndarray:
    """Pad or truncate `synMono` to exact `nTarget` samples."""
    if len(synMono) >= nTarget:
        return synMono[:nTarget]
    return np.pad(synMono, (0, nTarget - len(synMono)), mode="constant")


def _shortGainInvariantResidual(obsMono: np.ndarray, synMono: np.ndarray) -> float:
    """Gain-invariant STFT magnitude residual for short clips (`< 0.40s`) and empty `nTarget == 0`."""
    nTarget = len(obsMono)
    if nTarget == 0:
        synRms = float(np.sqrt(np.mean(synMono * synMono))) if len(synMono) > 0 else 0.0
        return 0.0 if synRms < _SILENCE_RMS_FLOOR else 1.0

    synAligned = _alignAudioLength(synMono, nTarget)
    obsRms = float(np.sqrt(np.mean(obsMono * obsMono)))
    synRms = float(np.sqrt(np.mean(synAligned * synAligned)))
    if obsRms < _SILENCE_RMS_FLOOR:
        return 0.0 if synRms < _SILENCE_RMS_FLOOR else 1.0
    if synRms < _SILENCE_RMS_FLOOR:
        return 1.0

    nFft = min(1024, max(64, 1 << max(6, (nTarget - 1).bit_length() - 1)))
    if nTarget < nFft:
        win = np.hanning(nTarget).astype(np.float64)
        sObs = np.abs(np.fft.rfft(obsMono * win))[:, None]
        sSyn = np.abs(np.fft.rfft(synAligned * win))[:, None]
    else:
        hop = max(1, nFft // 2)
        starts = np.arange(0, nTarget - nFft + 1, hop, dtype=np.int64)
        idxMat = starts[:, None] + np.arange(nFft, dtype=np.int64)[None, :]
        win = np.hanning(nFft).astype(np.float64)[None, :]
        sObs = np.abs(np.fft.rfft(obsMono[idxMat] * win, axis=1))
        sSyn = np.abs(np.fft.rfft(synAligned[idxMat] * win, axis=1))

    obsNorm = float(np.linalg.norm(sObs))
    synNorm = float(np.linalg.norm(sSyn))
    if obsNorm < 1e-9:
        return 0.0 if synNorm < 1e-9 else 1.0
    if synNorm < 1e-9:
        return 1.0
    alpha = max(0.0, float(np.sum(sObs * sSyn) / (synNorm * synNorm + 1e-12)))
    return round(float(np.clip(np.linalg.norm(sObs - alpha * sSyn) / obsNorm, 0.0, 1.0)), 5)


def _validateEmpiricalWeights(empiricalWeights: np.ndarray | None) -> None:
    if empiricalWeights is None:
        return
    empArr = np.asarray(empiricalWeights, dtype=np.float64)
    if not np.all(np.isfinite(empArr)) or np.any(empArr < 0.0):
        raise ValueError("empiricalWeights contains non-finite or negative values")


def _weightedCqtMatrixResidual(
    vObs: np.ndarray,
    vSyn: np.ndarray,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile,
    empiricalWeights: np.ndarray | None,
) -> float:
    """Validate, reflect-smooth, codec-weight, and score gain-invariant CQT residual in `[0, 1]`."""
    if vObs.ndim != 2 or vSyn.ndim != 2 or vObs.shape[1] == 0 or vSyn.shape[1] == 0:
        raise ValueError(f"Empty CQT spectrogram: vObs={vObs.shape}, vSyn={vSyn.shape}")
    if not (np.all(np.isfinite(vObs)) and np.all(np.isfinite(vSyn))):
        raise ValueError("Non-finite values produced by computePhaseInvariantCqt")

    # Never truncate vObs to a short vSyn; zero-pad vSyn to match vObs frame length
    tObs = vObs.shape[1]
    vSynPad = np.pad(vSyn, ((0, 0), (0, tObs - vSyn.shape[1])), mode="constant") if vSyn.shape[1] < tObs else vSyn[:, :tObs]
    if tObs >= 3:
        vObs = convolve1d(vObs, _SMOOTH_KERNEL_3, axis=1, mode="reflect")
        vSynPad = convolve1d(vSynPad, _SMOOTH_KERNEL_3, axis=1, mode="reflect")

    wVec = np.asarray(computeCodecCqtWeights(cqtCfg, codecProfile, empiricalWeights=empiricalWeights), dtype=np.float64)
    if len(wVec) != vObs.shape[0] or not np.all(np.isfinite(wVec)) or float(np.max(wVec)) <= 0.0:
        raise ValueError(f"Invalid codec CQT weights: len={len(wVec)}, F={vObs.shape[0]}")

    vObsW, vSynW = wVec[:, None] * vObs, wVec[:, None] * vSynPad
    obsNorm, synNorm = float(np.linalg.norm(vObsW)), float(np.linalg.norm(vSynW))
    normFloor = _SILENCE_CQT_BIN_FLOOR * math.sqrt(float(vObsW.size))
    if obsNorm < normFloor:
        return 0.0 if synNorm < normFloor else 1.0
    if synNorm < normFloor:
        return 1.0
    alpha = max(0.0, float(np.sum(vObsW * vSynW) / (synNorm * synNorm + 1e-12)))
    return round(float(np.clip(np.linalg.norm(vObsW - alpha * vSynW) / obsNorm, 0.0, 1.0)), 5)


def computeGainInvariantCqtResidual(
    obsAudio: np.ndarray,
    synAudio: np.ndarray,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile = "none",
    empiricalWeights: np.ndarray | None = None,
    obsTuningBins: float = 0.0,
    synTuningBins: float = 0.0,
    applyForwardCodec: bool = False,
    ffmpegPath: Path | None = None,
) -> float:
    """
    Compute phase-invariant, master-gain-invariant, tuning-compensated CQT magnitude residual:
      `R = ||w * (V_obs - alpha* V_syn)||_F / ||w * V_obs||_F` in `[0.0, 1.0]`.
    Fail-loud on non-finite audio/weights or empty (`T == 0`) CQT spectrograms.
    """
    obsMono = _toMonoFiniteAudio(obsAudio, "obsAudio")
    synMono = _toMonoFiniteAudio(synAudio, "synAudio")
    _validateEmpiricalWeights(empiricalWeights)

    nTarget = len(obsMono)
    minSamples = int(0.40 * cqtCfg.sampleRate)
    if nTarget < minSamples:
        if nTarget > 0 and applyForwardCodec and codecProfile != "none":
            synMono = applyForwardCodecArray(
                _alignAudioLength(synMono, nTarget), codecProfile, sampleRate=cqtCfg.sampleRate, ffmpegPath=ffmpegPath
            )
        return _shortGainInvariantResidual(obsMono, synMono)

    synAligned = _alignAudioLength(synMono, nTarget)
    if applyForwardCodec and codecProfile != "none":
        synAligned = applyForwardCodecArray(
            synAligned, codecProfile, sampleRate=cqtCfg.sampleRate, ffmpegPath=ffmpegPath
        )

    obsRms = float(np.sqrt(np.mean(obsMono * obsMono)))
    synRms = float(np.sqrt(np.mean(synAligned * synAligned)))
    if obsRms < _SILENCE_RMS_FLOOR:
        return 0.0 if synRms < _SILENCE_RMS_FLOOR else 1.0
    if synRms < _SILENCE_RMS_FLOOR:
        return 1.0

    vObs = np.asarray(computePhaseInvariantCqt(obsMono, cqtCfg, tuning=obsTuningBins), dtype=np.float64)
    vSyn = np.asarray(computePhaseInvariantCqt(synAligned, cqtCfg, tuning=synTuningBins), dtype=np.float64)
    return _weightedCqtMatrixResidual(vObs, vSyn, cqtCfg, codecProfile, empiricalWeights)


def _validateSlice(s: RopeSlice) -> None:
    if s.endMeasure < s.startMeasure:
        raise ValueError(f"RopeSlice {s.sliceIndex} has endMeasure ({s.endMeasure}) < startMeasure ({s.startMeasure})")
    if s.startSec < 0.0 or s.endSec <= s.startSec:
        raise ValueError(f"RopeSlice {s.sliceIndex} has invalid time span [{s.startSec}, {s.endSec}]")


def _persistResidualBarsAtomic(store: DeTailStore | None, runId: str | None, bars: list[ResidualBar]) -> None:
    """Persist all per-measure `ResidualBar`s atomically inside one SQLite transaction."""
    if store is None or runId is None or not bars:
        return
    cleanRun = runId.strip() if isinstance(runId, str) else ""
    if not cleanRun:
        raise ValueError("runId must be a non-empty string.")
    if hasattr(store, "_connect"):
        with store._connect() as conn:
            conn.executemany(
                "INSERT INTO slice_residuals (run_id, measure_number, start_sec, end_sec, cqt_residual, confidence) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(run_id, measure_number) DO UPDATE SET "
                "start_sec=excluded.start_sec, end_sec=excluded.end_sec, "
                "cqt_residual=excluded.cqt_residual, confidence=excluded.confidence",
                [(cleanRun, b.measureNumber, b.startSec, b.endSec, b.cqtResidual, b.confidence) for b in bars],
            )
    else:
        for b in bars:
            store.saveResidualBar(cleanRun, b.measureNumber, b.startSec, b.endSec, b.cqtResidual, b.confidence)


def evaluateDirtySlicesMusescore(
    dirtySlices: list[RopeSlice],
    fullAudio: np.ndarray,
    sampleRate: int,
    baseGraph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    cqtCfg: CQTConfig,
    exportCfg: ExportConfig | None = None,
    store: DeTailStore | None = None,
    runId: str | None = None,
    musescorePath: Path | None = None,
    ffmpegPath: Path | None = None,
    dirtyThreshold: float = 0.30,
    codecProfile: CodecProfile = "none",
    obsTuningBins: float = 0.0,
    synTuningBins: float | None = None,
) -> tuple[dict[int, float], list[ResidualBar]]:
    """
    Render `dirtySlices` in one batched MuseScore 4 CLI call, evaluate phase-invariant CQT
    residuals against `fullAudio` (including missed-passage empty slices), and persist
    per-measure `ResidualBar` diagnostics atomically into SQLite `slice_residuals`.
    """
    if not dirtySlices:
        return {}, []
    if sampleRate <= 0 or sampleRate != cqtCfg.sampleRate:
        raise ValueError(f"sampleRate ({sampleRate}) must match cqtCfg.sampleRate ({cqtCfg.sampleRate})")
    monoAudio = _toMonoFiniteAudio(fullAudio, "fullAudio")
    for s in dirtySlices:
        _validateSlice(s)

    sliceResiduals: dict[int, float] = {}
    residualBars: list[ResidualBar] = []
    empW = _loadEmpiricalWeights(store, preset, codecProfile, cqtCfg)
    effSynTuning = _effectiveSynTuning(store, preset, synTuningBins)

    with tempfile.TemporaryDirectory(prefix="smm_res_batch_") as tmpdir:
        tmp = Path(tmpdir)
        jobs: list[tuple[Path, Path]] = []
        renderMeta: list[tuple[RopeSlice, Path | None]] = []

        for jobIdx, s in enumerate(dirtySlices):
            localNotes = _sliceLocalNotes(s)
            if not localNotes:
                renderMeta.append((s, None))
                continue
            sliceGraph = _buildSliceGraph(s, baseGraph, preset, localNotes)
            stem = f"job_{jobIdx:04d}_slice_{max(0, s.sliceIndex):04d}"
            xmlPath, wavPath = tmp / f"{stem}.musicxml", tmp / f"{stem}.wav"
            writeMusicxmlScore(
                graph=sliceGraph, preset=preset, outMusicxml=xmlPath,
                title=f"Slice {s.sliceIndex}", exportCfg=exportCfg,
            )
            jobs.append((xmlPath, wavPath))
            renderMeta.append((s, wavPath))

        if jobs:
            runMusescoreBatch(jobs, musescorePath=musescorePath)
            for _, wavPath in jobs:
                if not wavPath.exists() or wavPath.stat().st_size == 0:
                    raise RuntimeError(f"MuseScore batch failed to render non-empty WAV: {wavPath}")

        for s, wavPath in renderMeta:
            a0 = max(0, int(round(s.startSec * sampleRate)))
            a1 = min(len(monoAudio), int(round(s.endSec * sampleRate)))
            obsSlice = monoAudio[a0:a1]
            if wavPath is None:
                synSlice = np.zeros_like(obsSlice)
            else:
                synRaw, synSr = applyForwardCodecFile(
                    wavPath, codecProfile=codecProfile, sampleRate=sampleRate, ffmpegPath=ffmpegPath,
                )
                if synSr != sampleRate:
                    raise ValueError(f"Decoded WAV sampleRate ({synSr}) != expected ({sampleRate})")
                synSlice = _toMonoFiniteAudio(synRaw, f"synSlice[{s.sliceIndex}]")

            sliceResiduals[s.sliceIndex] = computeGainInvariantCqtResidual(
                obsSlice, synSlice, cqtCfg, codecProfile=codecProfile, empiricalWeights=empW,
                obsTuningBins=obsTuningBins, synTuningBins=effSynTuning,
            )
            residualBars.extend(
                _perMeasureResidualBars(
                    s, obsSlice, synSlice, baseGraph, sampleRate, cqtCfg, codecProfile, empW,
                    obsTuningBins, effSynTuning, dirtyThreshold,
                )
            )

    residualBars.sort(key=lambda b: b.measureNumber)
    _persistResidualBarsAtomic(store, runId, residualBars)
    return sliceResiduals, residualBars


def _loadEmpiricalWeights(
    store: DeTailStore | None,
    preset: InstrumentationPreset,
    codecProfile: CodecProfile,
    cqtCfg: CQTConfig | None = None,
) -> np.ndarray | None:
    if store is None or codecProfile == "none":
        return None
    loadedW = store.loadCodecWeights(preset.name, codecProfile, cqtCfg=cqtCfg)
    if loadedW is None:
        return None
    arr = np.asarray(loadedW[0] if isinstance(loadedW, tuple) else loadedW, dtype=np.float64)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        raise ValueError("Invalid empirical codec weights loaded from store")
    return arr


def _effectiveSynTuning(
    store: DeTailStore | None,
    preset: InstrumentationPreset,
    synTuningBins: float | None,
) -> float:
    raw = float(synTuningBins) if synTuningBins is not None else (
        float(store.loadSynTuningBins(preset.name)) if store is not None else 0.0
    )
    return raw if math.isfinite(raw) else 0.0


def _sliceLocalNotes(s: RopeSlice) -> list[NoteEvent]:
    """Shift overlapping notes into slice-local `[0, s.durationSec]` without phantom resurrection."""
    sStart, sDur = float(s.startSec), float(s.durationSec)
    sEnd = sStart + sDur
    localNotes: list[NoteEvent] = []
    for n in s.notes:
        if n.offsetSec <= sStart + 0.02 or n.onsetSec >= sEnd - 0.01:
            continue
        on = max(0.0, float(n.onsetSec) - sStart)
        off = min(sDur, float(n.offsetSec) - sStart)
        if off > on + 0.02:
            locDur = round(off - on, 4)
            rawD = min(float(n.rawDurationSec), locDur) if n.rawDurationSec is not None else locDur
            localNotes.append(n.model_copy(update={"onsetSec": round(on, 4), "offsetSec": round(off, 4), "rawDurationSec": max(1e-4, round(rawD, 4))}))
    return localNotes


def _emptySliceResidual(
    s: RopeSlice,
    fullAudio: np.ndarray,
    sampleRate: int,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile = "none",
    empiricalWeights: np.ndarray | None = None,
    obsTuningBins: float = 0.0,
) -> float:
    """Empty slice hypothesis: compute directly against observed slice without MS4 overhead."""
    mono = _toMonoFiniteAudio(fullAudio, "fullAudio")
    a0 = max(0, int(round(s.startSec * sampleRate)))
    a1 = min(len(mono), int(round(s.endSec * sampleRate)))
    obs = mono[a0:a1]
    return computeGainInvariantCqtResidual(
        obs, np.zeros_like(obs), cqtCfg,
        codecProfile=codecProfile, empiricalWeights=empiricalWeights, obsTuningBins=obsTuningBins,
    )


def _shiftIntervalEvents(events: list, sStart: float, sDur: float) -> list:
    """Clip and shift `[startSec, endSec]` expressive events into `[0, sDur]`."""
    sEnd = sStart + sDur
    out = []
    for ev in events:
        if ev.endSec <= sStart + 1e-4 or ev.startSec >= sEnd - 1e-4:
            continue
        st = round(max(0.0, float(ev.startSec) - sStart), 4)
        en = round(min(sDur, float(ev.endSec) - sStart), 4)
        if en > st + 1e-3:
            out.append(ev.model_copy(update={"startSec": st, "endSec": en}))
    return out


def _sliceMeasureEvents(events: list, startMeasure: int, endMeasure: int) -> list:
    return [
        ev.model_copy(update={"measureNumber": ev.measureNumber - startMeasure + 1})
        for ev in events
        if startMeasure <= ev.measureNumber <= endMeasure
    ]


def _buildSliceGraph(
    s: RopeSlice,
    baseGraph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    localNotes: list[NoteEvent],
) -> CandidateNoteGraph:
    """Build slice-local `CandidateNoteGraph` preserving hairpins, pedals, tempo curves, and local tempo."""
    sStart, sDur = float(s.startSec), float(s.durationSec)
    sEnd = sStart + sDur
    localTempo = float(baseGraph.tempoBpm)
    localChanges = []
    for tc in sorted(baseGraph.tempoChanges, key=lambda x: x.timeSec):
        if tc.timeSec <= sStart + 1e-6:
            localTempo = float(tc.tempoBpm)
        elif tc.timeSec < sEnd:
            localChanges.append(
                tc.model_copy(
                    update={
                        "measureNumber": max(1, tc.measureNumber - s.startMeasure + 1),
                        "timeSec": round(float(tc.timeSec) - sStart, 4),
                    }
                )
            )
    bIdxs = [
        i
        for i, bt in enumerate(baseGraph.beatTimesSec)
        if sStart - 1e-4 <= bt <= sEnd + 1e-4
    ]
    localBeats = [round(float(baseGraph.beatTimesSec[i]) - sStart, 4) for i in bIdxs]
    localBeatTempos = [float(baseGraph.beatTemposBpm[i]) for i in bIdxs if i < len(baseGraph.beatTemposBpm)]
    localBeatDynamics = [baseGraph.beatPlaybackDynamics[i] for i in bIdxs if i < len(baseGraph.beatPlaybackDynamics)]
    return baseGraph.model_copy(
        update={
            "presetName": preset.name,
            "durationSec": sDur,
            "tempoBpm": localTempo,
            "notes": localNotes,
            "quantizedSlots": [],
            "hairpins": _shiftIntervalEvents(baseGraph.hairpins, sStart, sDur),
            "pedals": _shiftIntervalEvents(baseGraph.pedals, sStart, sDur),
            "tempoCurves": _shiftIntervalEvents(baseGraph.tempoCurves, sStart, sDur),
            "octaveShifts": _shiftIntervalEvents(baseGraph.octaveShifts, sStart, sDur),
            "tempoChanges": localChanges,
            "beatTimesSec": localBeats,
            "beatTemposBpm": localBeatTempos,
            "beatPlaybackDynamics": localBeatDynamics,
            "expressions": _sliceMeasureEvents(baseGraph.expressions, s.startMeasure, s.endMeasure),
            "formMarkers": _sliceMeasureEvents(baseGraph.formMarkers, s.startMeasure, s.endMeasure),
            "residualBars": [],
        }
    )


def _resolveSliceBarSpans(s: RopeSlice, baseGraph: CandidateNoteGraph) -> list[tuple[int, float, float]]:
    """Compute rubato-aware `(measureNumber, barStartSec, barEndSec)` spans for `s`."""
    nBars = max(1, s.endMeasure - s.startMeasure + 1)
    bts = baseGraph.beatTimesSec
    spb = 60.0 / max(20.0, float(baseGraph.tempoBpm))
    stepBeats = resolveBeatStepForMeter(int(baseGraph.timeSigNum), int(baseGraph.timeSigDen), bts, spb, None)
    if len(bts) >= 2 and float(len(bts) - 1) >= float(s.endMeasure) * stepBeats - 1e-6:
        spans: list[tuple[int, float, float]] = []
        valid = True
        for bOff in range(nBars):
            mNum = s.startMeasure + bOff
            t0 = interpBeatTime(bts, (mNum - 1) * stepBeats, spb)
            t1 = interpBeatTime(bts, mNum * stepBeats, spb)
            if t1 <= t0 + 1e-4 or t0 < s.startSec - 0.1 or t1 > s.endSec + 0.1:
                valid = False
                break
            spans.append((mNum, round(max(s.startSec, t0), 4), round(min(s.endSec, t1), 4)))
        if valid and len(spans) == nBars:
            return spans

    barSec = s.durationSec / float(nBars)
    return [
        (s.startMeasure + bOff, round(s.startSec + bOff * barSec, 4), round(s.startSec + (bOff + 1) * barSec, 4))
        for bOff in range(nBars)
    ]


def _perMeasureResidualBars(
    s: RopeSlice,
    obsSlice: np.ndarray,
    synSlice: np.ndarray,
    baseGraph: CandidateNoteGraph,
    sampleRate: int,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile,
    empW: np.ndarray | None,
    obsTuningBins: float,
    effSynTuning: float,
    dirtyThreshold: float,
) -> list[ResidualBar]:
    """Break a rendered slice down into rubato-aware per-measure `ResidualBar` diagnostics."""
    bars: list[ResidualBar] = []
    for mNum, barStart, barEnd in _resolveSliceBarSpans(s, baseGraph):
        ba0 = max(0, int(round((barStart - s.startSec) * sampleRate)))
        ba1 = max(ba0, int(round((barEnd - s.startSec) * sampleRate)))
        obsBar = obsSlice[min(len(obsSlice), ba0) : min(len(obsSlice), ba1)]
        synBar = synSlice[min(len(synSlice), ba0) : min(len(synSlice), ba1)]
        barR = computeGainInvariantCqtResidual(
            obsBar, synBar, cqtCfg,
            codecProfile=codecProfile, empiricalWeights=empW,
            obsTuningBins=obsTuningBins, synTuningBins=effSynTuning,
        )
        conf = round(float(np.clip(1.0 - barR, 0.0, 1.0)), 4)
        bars.append(
            ResidualBar(
                measureNumber=mNum,
                startSec=barStart,
                endSec=barEnd,
                cqtResidual=barR,
                confidence=conf,
                flagged=(barR > dirtyThreshold),
            )
        )
    return bars
