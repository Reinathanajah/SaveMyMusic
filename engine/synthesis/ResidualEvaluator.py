from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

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
      R = ||w * (V_obs(t_obs) - alpha* V_syn(t_syn))||_F / ||w * V_obs(t_obs)||_F,
    applying psychoacoustic frequency weighting w(f) when matching lossy YouTube codecs.
    """
    nTarget = len(obsAudio)
    minSamples = int(0.40 * cqtCfg.sampleRate)
    if nTarget < minSamples:
        # Too short for 7-octave CQT (e.g. tiny trailing reverb tail): fall back to RMS envelope match
        obsRms = float(np.sqrt(np.mean(obsAudio.astype(np.float64) ** 2))) if nTarget else 0.0
        synRms = float(np.sqrt(np.mean(synAudio[:nTarget].astype(np.float64) ** 2))) if len(synAudio) else 0.0
        if obsRms < 1e-4:
            return 0.0 if synRms < 1e-4 else 1.0
        return round(min(1.0, abs(obsRms - synRms) / (obsRms + 1e-8)), 5)

    # Align synthesized audio length to exact observed slice length
    if len(synAudio) >= nTarget:
        synAligned = synAudio[:nTarget]
    else:
        synAligned = np.pad(synAudio, (0, nTarget - len(synAudio)), mode="constant")
    if applyForwardCodec and codecProfile != "none":
        synAligned = applyForwardCodecArray(
            synAligned, codecProfile, sampleRate=cqtCfg.sampleRate, ffmpegPath=ffmpegPath
        )

    vObs = computePhaseInvariantCqt(obsAudio, cqtCfg, tuning=obsTuningBins)
    vSyn = computePhaseInvariantCqt(synAligned, cqtCfg, tuning=synTuningBins)

    T = min(vObs.shape[1], vSyn.shape[1])
    if T == 0:
        return 0.0
    vObs = vObs[:, :T]
    vSyn = vSyn[:, :T]

    # Mild 3-frame (~35 ms) temporal smoothing absorbs tiny MuseScore bow-attack micro-jitter
    if T >= 5:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        vObs = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, vObs)
        vSyn = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, vSyn)

    w = computeCodecCqtWeights(cqtCfg, codecProfile, empiricalWeights=empiricalWeights)[:, None]
    vObsW = w * vObs
    vSynW = w * vSyn

    obsNorm = float(np.linalg.norm(vObsW))
    synNorm = float(np.linalg.norm(vSynW))
    if obsNorm < 1e-6:
        return 0.0 if synNorm < 1e-6 else 1.0
    if synNorm < 1e-6:
        return 1.0

    alpha = float(np.sum(vObsW * vSynW) / (synNorm * synNorm + 1e-12))
    alpha = max(0.0, alpha)
    residual = float(np.linalg.norm(vObsW - alpha * vSynW) / obsNorm)
    return round(float(np.clip(residual, 0.0, 1.5)), 5)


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
    Render ONLY `dirty_slices` in a single batched `MuseScore4.exe -j batch.json` invocation,
    compute phase-invariant, tuning-compensated CQT residuals against the corresponding slices
    of `full_audio`, and persist per-measure diagnostics into SQLite `slice_residuals`.
    """
    if not dirtySlices:
        return {}, []

    sliceResiduals: dict[int, float] = {}
    residualBars: list[ResidualBar] = []
    empW = _loadEmpiricalWeights(store, preset, codecProfile, cqtCfg)
    effSynTuning = _effectiveSynTuning(store, preset, synTuningBins)

    with tempfile.TemporaryDirectory(prefix="smm_res_batch_") as tmpdir:
        tmp = Path(tmpdir)
        jobs: list[tuple[Path, Path]] = []
        renderMeta: list[tuple[RopeSlice, Path]] = []

        for s in dirtySlices:
            localNotes = _sliceLocalNotes(s)
            if not localNotes:
                sliceResiduals[s.sliceIndex] = _emptySliceResidual(s, fullAudio, sampleRate, cqtCfg)
                continue
            sliceGraph = _buildSliceGraph(s, baseGraph, preset, localNotes)
            xmlPath = tmp / f"slice_{s.sliceIndex:04d}.musicxml"
            wavPath = tmp / f"slice_{s.sliceIndex:04d}.wav"
            writeMusicxmlScore(
                graph=sliceGraph,
                preset=preset,
                outMusicxml=xmlPath,
                title=f"Slice {s.sliceIndex}",
                exportCfg=exportCfg,
            )
            jobs.append((xmlPath, wavPath))
            renderMeta.append((s, wavPath))

        # Single batched MuseScore 4 CLI render across all dirty slices
        if jobs:
            runMusescoreBatch(jobs, musescorePath=musescorePath)

        for s, wavPath in renderMeta:
            a0 = max(0, int(round(s.startSec * sampleRate)))
            a1 = min(len(fullAudio), int(round(s.endSec * sampleRate)))
            obsSlice = fullAudio[a0:a1]
            synSlice, _ = applyForwardCodecFile(
                wavPath,
                codecProfile=codecProfile,
                sampleRate=sampleRate,
                ffmpegPath=ffmpegPath,
            )
            sliceResiduals[s.sliceIndex] = computeGainInvariantCqtResidual(
                obsSlice,
                synSlice,
                cqtCfg,
                codecProfile=codecProfile,
                empiricalWeights=empW,
                obsTuningBins=obsTuningBins,
                synTuningBins=effSynTuning,
            )
            residualBars.extend(
                _perMeasureResidualBars(
                    s, obsSlice, synSlice, cqtCfg, codecProfile, empW,
                    obsTuningBins, effSynTuning, dirtyThreshold, store, runId,
                )
            )

    residualBars.sort(key=lambda b: b.measureNumber)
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
    return loadedW[0] if loadedW is not None else None


def _effectiveSynTuning(
    store: DeTailStore | None,
    preset: InstrumentationPreset,
    synTuningBins: float | None,
) -> float:
    if synTuningBins is not None:
        return float(synTuningBins)
    return store.loadSynTuningBins(preset.name) if store is not None else 0.0


def _sliceLocalNotes(s: RopeSlice) -> list[NoteEvent]:
    """Shift notes into slice-local coordinates [0, s.duration_sec]."""
    localNotes: list[NoteEvent] = []
    for n in s.notes:
        on = max(0.0, n.onsetSec - s.startSec)
        off = min(s.durationSec, max(on + 0.04, n.offsetSec - s.startSec))
        if off > on + 0.02:
            localNotes.append(n.model_copy(update={"onsetSec": round(on, 4), "offsetSec": round(off, 4)}))
    return localNotes


def _emptySliceResidual(s: RopeSlice, fullAudio: np.ndarray, sampleRate: int, cqtCfg: CQTConfig) -> float:
    """Empty slice hypothesis: compute directly against observed slice without MS4 overhead."""
    a0 = max(0, int(round(s.startSec * sampleRate)))
    a1 = min(len(fullAudio), int(round(s.endSec * sampleRate)))
    obs = fullAudio[a0:a1]
    return computeGainInvariantCqtResidual(obs, np.zeros_like(obs), cqtCfg)


def _buildSliceGraph(
    s: RopeSlice,
    baseGraph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    localNotes: list[NoteEvent],
) -> CandidateNoteGraph:
    return CandidateNoteGraph(
        presetName=preset.name,
        durationSec=s.durationSec,
        tempoBpm=baseGraph.tempoBpm,
        timeSigNum=baseGraph.timeSigNum,
        timeSigDen=baseGraph.timeSigDen,
        keyFifths=baseGraph.keyFifths,
        keyMode=baseGraph.keyMode,
        notes=localNotes,
        instrumentGains=baseGraph.instrumentGains,
        mixerBypassed=baseGraph.mixerBypassed,
    )


def _perMeasureResidualBars(
    s: RopeSlice,
    obsSlice: np.ndarray,
    synSlice: np.ndarray,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile,
    empW: np.ndarray | None,
    obsTuningBins: float,
    effSynTuning: float,
    dirtyThreshold: float,
    store: DeTailStore | None,
    runId: str | None,
) -> list[ResidualBar]:
    """Break a rendered slice down into per-measure `ResidualBar` diagnostics."""
    bars: list[ResidualBar] = []
    nBars = max(1, s.endMeasure - s.startMeasure + 1)
    barLen = len(obsSlice) / float(nBars)
    barSec = s.durationSec / float(nBars)
    for bOff in range(nBars):
        mNum = s.startMeasure + bOff
        ba0 = int(round(bOff * barLen))
        ba1 = int(round((bOff + 1) * barLen))
        barR = computeGainInvariantCqtResidual(
            obsSlice[ba0:ba1],
            synSlice[ba0 : min(len(synSlice), ba1)],
            cqtCfg,
            codecProfile=codecProfile,
            empiricalWeights=empW,
            obsTuningBins=obsTuningBins,
            synTuningBins=effSynTuning,
        )
        conf = round(float(np.clip(1.0 - barR, 0.0, 1.0)), 4)
        barStart = round(s.startSec + bOff * barSec, 4)
        barEnd = round(s.startSec + (bOff + 1) * barSec, 4)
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
        if store is not None and runId is not None:
            store.saveResidualBar(
                runId=runId,
                measureNumber=mNum,
                startSec=barStart,
                endSec=barEnd,
                cqtResidual=barR,
                confidence=conf,
            )
    return bars
