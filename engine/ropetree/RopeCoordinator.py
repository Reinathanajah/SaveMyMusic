from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import librosa
import numpy as np

from engine.calibration.DeTailStore import DeTailStore, assignDuplicateTailVoices
from engine.Config import CQTConfig, NMFConfig, RopeTreeConfig
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.ropetree.RopeTree import RopeTree
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, RopeSlice
from engine.spectral.CQTNMF import (
    _applyLowAnchorAndHarmonicPeeling,
    computePhaseInvariantCqt,
    decodeActivationsToNotes,
    runSupervisedNmf,
)


def computeSliceTuttiDensity(
    sliceNotes: list[NoteEvent],
    audioSlice: np.ndarray,
    sampleRate: int,
    preset: InstrumentationPreset,
) -> tuple[float, list[str]]:
    """Score local tutti density in [0.0, 1.0] and active instrument families."""
    nInst = max(1, len(preset.instruments))
    famMap = {i.id: i.family for i in preset.instruments}
    activeInsts = {n.instrumentId for n in sliceNotes}
    activeFamilies = sorted({famMap[i] for i in activeInsts if i in famMap})
    instRatio = len(activeInsts) / float(nInst)

    events: list[tuple[float, int]] = []
    for n in sliceNotes:
        events.append((n.onsetSec, 1))
        events.append((n.offsetSec, -1))
    events.sort(key=lambda x: (x[0], x[1]))
    curPoly = maxPoly = 0
    for _, delta in events:
        curPoly += delta
        maxPoly = max(maxPoly, curPoly)
    polyRatio = min(1.0, maxPoly / float(max(2, nInst)))

    spectralScore = 0.0
    if len(audioSlice) >= 1024 and float(np.max(np.abs(audioSlice))) > 1e-5:
        flatness = librosa.feature.spectral_flatness(y=audioSlice.astype(np.float32))[0]
        bw = librosa.feature.spectral_bandwidth(y=audioSlice.astype(np.float32), sr=sampleRate)[0]
        spectralScore = 0.65 * min(1.0, float(np.mean(bw)) / 4000.0) + 0.35 * min(1.0, float(np.mean(flatness)) * 8.0)

    density = float(np.clip(0.45 * instRatio + 0.35 * polyRatio + 0.20 * spectralScore, 0.0, 1.0))
    return round(density, 4), activeFamilies


def chooseAdaptiveDepth(tuttiDensity: float, cfg: RopeTreeConfig) -> Literal[1, 2, 3]:
    """Contract depth on solo passages; expand depth on dense tutti passages."""
    if tuttiDensity <= cfg.soloDensityThreshold:
        return 1
    if tuttiDensity >= cfg.tuttiDensityThreshold:
        return 3
    return 2


def _computeBarBounds(graph: CandidateNoteGraph) -> list[tuple[int, float, float]]:
    secPerBeat = 60.0 / max(1.0, graph.tempoBpm)
    beatsPerBar = max(1, int(round(graph.timeSigNum * (4.0 / graph.timeSigDen))))
    barSec = beatsPerBar * secPerBeat
    barBounds: list[tuple[int, float, float]] = []
    if graph.beatTimesSec and len(graph.beatTimesSec) >= beatsPerBar:
        bts = graph.beatTimesSec
        nBarsDyn = max(1, int(math.ceil(len(bts) / float(beatsPerBar))))
        tailDt = max(0.20, bts[-1] - bts[-2]) if len(bts) >= 2 else secPerBeat
        for mIdx in range(nBarsDyn):
            b0, b1 = mIdx * beatsPerBar, (mIdx + 1) * beatsPerBar
            t0 = 0.0 if mIdx == 0 else (float(bts[b0]) if b0 < len(bts) else (barBounds[-1][2] if barBounds else 0.0))
            t1 = float(bts[b1]) if b1 < len(bts) else min(max(graph.durationSec, t0 + 0.5), float(bts[-1]) + (b1 - (len(bts) - 1)) * tailDt)
            t1 = max(t0 + 0.15, min(graph.durationSec, t1) if mIdx + 1 == nBarsDyn else t1)
            barBounds.append((mIdx + 1, t0, t1))
        return barBounds

    totalBars = max(1, int(math.ceil(graph.durationSec / max(1e-4, barSec))))
    for mIdx in range(totalBars):
        t0, t1 = mIdx * barSec, min(max(graph.durationSec, (mIdx + 1) * barSec), (mIdx + 1) * barSec)
        if t1 > t0 + 1e-4:
            barBounds.append((mIdx + 1, t0, t1))
    return barBounds


def partitionGraphIntoRopeTree(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    sampleRate: int,
    preset: InstrumentationPreset,
    ropeCfg: RopeTreeConfig | None = None,
) -> RopeTree:
    """Partition a CandidateNoteGraph into 2-4 bar RopeSlices aligned to dynamic beats."""
    cfg = ropeCfg or RopeTreeConfig()
    barsPerSlice = max(1, int(cfg.barsPerSlice))
    barBounds = _computeBarBounds(graph)
    totalBars = len(barBounds)
    slices: list[RopeSlice] = []
    idx, pos = 0, 0
    while pos < totalBars:
        endPos = min(totalBars, pos + barsPerSlice)
        t0, t1 = barBounds[pos][1], barBounds[endPos - 1][2]
        if t1 <= t0 + 1e-4:
            pos = endPos
            continue
        sNotes = [
            n.model_copy() for n in graph.notes
            if (t0 - 1e-4 <= n.onsetSec < t1 - 1e-4) or (endPos == totalBars and n.onsetSec >= t1 - 1e-4)
        ]
        a0, a1 = max(0, int(round(t0 * sampleRate))), min(len(audio), int(round(t1 * sampleRate)))
        density, activeFams = computeSliceTuttiDensity(sNotes, audio[a0:a1], sampleRate, preset)
        slices.append(
            RopeSlice(
                sliceIndex=idx, startMeasure=barBounds[pos][0], endMeasure=barBounds[endPos - 1][0],
                startSec=round(t0, 4), endSec=round(t1, 4), tuttiDensity=density,
                depthLevel=chooseAdaptiveDepth(density, cfg), activeFamilies=activeFams,
                cqtResidual=1.0, dirty=True, iterations=0, notes=sNotes,
            )
        )
        idx += 1
        pos = endPos
    return RopeTree.fromSlices(slices, preset)


def _beamSearchTuttiSlice(
    sliceObj: RopeSlice,
    V: np.ndarray,
    wSustain: np.ndarray,
    hClean: np.ndarray,
    keys: list[tuple[str, int]],
    preset: InstrumentationPreset,
    store: DeTailStore,
    prior: OrchestrationPrior,
    cqtCfg: CQTConfig,
    nmfCfg: NMFConfig,
    localNmfCfg: NMFConfig,
    ropeCfg: RopeTreeConfig,
) -> list[NoteEvent]:
    wL1 = wSustain / np.maximum(np.sum(wSustain, axis=0, keepdims=True), 1e-10)
    keyToRow = {k: r for r, k in enumerate(keys)}
    fsec = cqtCfg.frameDurationSec
    vNorm = float(np.linalg.norm(V)) + 1e-10

    def _score(candNotes: list[NoteEvent]) -> float:
        if not candNotes:
            return -10.0
        candMask = np.zeros_like(hClean)
        for n in candNotes:
            r = keyToRow.get((n.instrumentId, n.midiPitch))
            if r is not None:
                f0 = max(0, int(round((n.onsetSec - sliceObj.startSec) / fsec)))
                f1 = min(hClean.shape[1], max(f0 + 1, int(round((n.offsetSec - sliceObj.startSec) / fsec))))
                candMask[r, f0:f1] = hClean[r, f0:f1]
        candErr = float(np.linalg.norm(V - (wL1 @ candMask)) / vNorm)
        return -candErr + ropeCfg.priorWeight * prior.scoreNotes(candNotes)

    baseline = [n.model_copy() for n in sliceObj.notes]
    baseInsts = {n.instrumentId for n in baseline}
    beam: list[tuple[float, list[NoteEvent]]] = [(_score(baseline) + 0.01, baseline)] if baseline else []
    threshGrid = [max(0.10, nmfCfg.activationRelThreshold * f) for f in (0.78, 0.90, 1.0, 1.15)][: max(1, ropeCfg.beamWidth)]
    for th in threshGrid:
        candCfg = localNmfCfg.model_copy(update={"activationRelThreshold": th, "maxPolyphonyPerInstrument": min(3, nmfCfg.maxPolyphonyPerInstrument + 1)})
        decoded = decodeActivationsToNotes(hClean, keys, cqtCfg=cqtCfg, nmfCfg=candCfg, durationSec=sliceObj.durationSec)
        shifted = assignDuplicateTailVoices(_shiftNotesToSlice(decoded, sliceObj.startSec, sliceObj.endSec), store=store, presetName=preset.name)
        if shifted and (not baseInsts or baseInsts.issubset({n.instrumentId for n in shifted})):
            beam.append((_score(shifted), shifted))
    beam.sort(key=lambda item: item[0], reverse=True)
    return beam[0][1]


def _selectSliceInstIds(sliceObj: RopeSlice, preset: InstrumentationPreset) -> list[str]:
    if sliceObj.depthLevel == 2 and sliceObj.activeFamilies:
        fams = [i.id for i in preset.instruments if i.family in sliceObj.activeFamilies]
        if fams:
            return fams
    return [i.id for i in preset.instruments]


def _sliceObsCqt(
    segAudio: np.ndarray,
    sliceObj: RopeSlice,
    cqtCfg: CQTConfig,
    vObsPrecomputed: np.ndarray | None,
) -> np.ndarray:
    """R15: Slice precomputed tuning-aligned HotSpectralDB.vCqt when available."""
    if vObsPrecomputed is not None and vObsPrecomputed.shape[1] >= 4:
        fsec = cqtCfg.frameDurationSec
        f0 = max(0, min(vObsPrecomputed.shape[1] - 2, int(round(sliceObj.startSec / fsec))))
        f1 = max(f0 + 2, min(vObsPrecomputed.shape[1], int(round(sliceObj.endSec / fsec))))
        return np.asarray(vObsPrecomputed[:, f0:f1], dtype=np.float64)
    return computePhaseInvariantCqt(segAudio, cqtCfg)


def refineDirtySlice(
    sliceObj: RopeSlice,
    fullAudio: np.ndarray,
    sampleRate: int,
    preset: InstrumentationPreset,
    store: DeTailStore,
    prior: OrchestrationPrior,
    cqtCfg: CQTConfig,
    nmfCfg: NMFConfig,
    ropeCfg: RopeTreeConfig,
    dynamic: str = "mf",
    vObsPrecomputed: np.ndarray | None = None,
) -> list[NoteEvent]:
    """Adaptive slice refiner governed by `slice_obj.depth_level` (1=solo, 2=family, 3=tutti beam)."""
    if sliceObj.depthLevel == 1 and sliceObj.notes:
        return [n.model_copy() for n in sliceObj.notes]
    a0 = max(0, int(round(sliceObj.startSec * sampleRate)))
    a1 = min(len(fullAudio), int(round(sliceObj.endSec * sampleRate)))
    segAudio = fullAudio[a0:a1]
    if len(segAudio) < 1024 or float(np.max(np.abs(segAudio))) < 1e-5:
        return [n.model_copy() for n in sliceObj.notes]

    instIds = _selectSliceInstIds(sliceObj, preset)
    wSustain, keys, _, _ = store.loadBasisMatrix(preset.name, instIds, dynamic=dynamic)
    V = _sliceObsCqt(segAudio, sliceObj, cqtCfg, vObsPrecomputed)
    localNmfCfg = nmfCfg.model_copy(
        update={
            "nIter": nmfCfg.nIter + (30 if sliceObj.depthLevel == 2 else 60),
            "sparsityL1": max(0.015, nmfCfg.sparsityL1 * (0.85 if sliceObj.depthLevel == 2 else 0.70)),
        }
    )
    hRaw, _ = runSupervisedNmf(V, wSustain, nmfCfg=localNmfCfg)
    hClean = _applyLowAnchorAndHarmonicPeeling(hRaw, V, keys, cqtCfg, localNmfCfg)
    if sliceObj.depthLevel <= 2:
        decoded = decodeActivationsToNotes(hClean, keys, cqtCfg=cqtCfg, nmfCfg=localNmfCfg, durationSec=sliceObj.durationSec)
        shifted = assignDuplicateTailVoices(_shiftNotesToSlice(decoded, sliceObj.startSec, sliceObj.endSec), store=store, presetName=preset.name)
        return shifted if shifted else [n.model_copy() for n in sliceObj.notes]
    return _beamSearchTuttiSlice(sliceObj, V, wSustain, hClean, keys, preset, store, prior, cqtCfg, nmfCfg, localNmfCfg, ropeCfg)


def _shiftNotesToSlice(localNotes: list[NoteEvent], sliceStartSec: float, sliceEndSec: float) -> list[NoteEvent]:
    out: list[NoteEvent] = []
    for n in localNotes:
        on = round(sliceStartSec + n.onsetSec, 4)
        off = round(min(sliceEndSec, sliceStartSec + n.offsetSec), 4)
        if off > on + 0.02:
            out.append(n.model_copy(update={"onsetSec": on, "offsetSec": off}))
    return out


ResidualEvalFn = Callable[[list[RopeSlice]], dict[int, float]]


def _commitSliceResiduals(
    tree: RopeTree,
    dirtySlices: list[RopeSlice],
    residuals: dict[int, float],
    bestBySlice: dict[int, tuple[float, list[NoteEvent]]],
    dirtyThreshold: float,
) -> None:
    for s in dirtySlices:
        resVal = float(residuals.get(s.sliceIndex, s.cqtResidual))
        prevBest = bestBySlice.get(s.sliceIndex)
        if prevBest is not None and resVal > prevBest[0] + 1e-4:
            tree.updateSlice(s.sliceIndex, notes=[n.model_copy() for n in prevBest[1]], cqtResidual=prevBest[0], dirty=False, incrementIter=True)
        else:
            bestBySlice[s.sliceIndex] = (resVal, [n.model_copy() for n in s.notes])
            tree.updateSlice(s.sliceIndex, cqtResidual=resVal, dirty=(resVal > dirtyThreshold), incrementIter=True)


def runAdaptiveRefinementLoop(
    tree: RopeTree,
    fullAudio: np.ndarray,
    sampleRate: int,
    preset: InstrumentationPreset,
    store: DeTailStore,
    prior: OrchestrationPrior,
    cqtCfg: CQTConfig,
    nmfCfg: NMFConfig,
    ropeCfg: RopeTreeConfig,
    residualEvalFn: ResidualEvalFn,
    dynamic: str = "mf",
    vObsPrecomputed: np.ndarray | None = None,
) -> tuple[RopeTree, int, list[float]]:
    """Bounded closed-loop refinement over dirty slices in `RopeTree`."""
    maxIters = max(1, int(ropeCfg.maxLoopIterations))
    history: list[float] = []
    itersDone = 0
    bestBySlice: dict[int, tuple[float, list[NoteEvent]]] = {}

    for it in range(1, maxIters + 1):
        dirtySlices = tree.getDirtySlicesPrioritized()
        if not dirtySlices:
            break
        residuals = residualEvalFn(dirtySlices)
        _commitSliceResiduals(tree, dirtySlices, residuals, bestBySlice, ropeCfg.residualDirtyThreshold)

        allS = tree.allSlices()
        history.append(round(float(np.mean([s.cqtResidual for s in allS])) if allS else 0.0, 5))
        itersDone = it
        if tree.dirtyCount == 0 or it == maxIters:
            break
        if len(history) >= 2 and (history[-2] - history[-1]) < ropeCfg.minResidualImprovement:
            break

        for s in tree.getDirtySlicesPrioritized():
            if s.depthLevel < 3:
                tree.expandDepth(s.sliceIndex)
            refreshed, _ = tree.getSlice(s.sliceIndex)
            prevNotes = [n.model_copy() for n in refreshed.notes]
            newNotes = refineDirtySlice(
                refreshed, fullAudio, sampleRate, preset, store, prior, cqtCfg, nmfCfg, ropeCfg,
                dynamic=dynamic, vObsPrecomputed=vObsPrecomputed,
            )
            changed = len(newNotes) != len(prevNotes) or any(
                (a.instrumentId, a.midiPitch, round(a.onsetSec, 2)) != (b.instrumentId, b.midiPitch, round(b.onsetSec, 2))
                for a, b in zip(newNotes, prevNotes)
            )
            tree.updateSlice(s.sliceIndex, notes=newNotes, dirty=changed)

    return tree, itersDone, history
