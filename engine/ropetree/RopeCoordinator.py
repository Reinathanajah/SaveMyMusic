from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Literal

import librosa
import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.Config import CQTConfig, NMFConfig, RopeTreeConfig
from engine.ingress.CodecProfile import dynamicStorageKey
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.ropetree.RopeTree import RopeTree
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, RopeSlice
from engine.spectral.CQTNMF import (
    _applyLowAnchorAndHarmonicPeeling,
    computePhaseInvariantCqt,
    decodeActivationsToNotes,
    runSupervisedNmf,
)
from engine.structure.BarGridSSOT import canonicalBarBoundsFromGraph

_LOGGER = logging.getLogger(__name__)
_NOISE_FLOOR_RMS: float = 3.16e-3  # -50 dBFS: excludes -80 dBFS room hiss from spectral tutti inflation


def _toMonoAudioSlice(audio: np.ndarray, sampleRate: int) -> np.ndarray:
    if isinstance(sampleRate, bool) or not math.isfinite(float(sampleRate)) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be positive, got {sampleRate!r}")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32) if (arr.shape[1] <= 8 and arr.shape[0] >= arr.shape[1]) else np.mean(arr, axis=0, dtype=np.float32)
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D/2D audio array, got shape {arr.shape}")
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise ValueError("audio contains non-finite values (NaN or Inf)")
    return arr


def _computeMaxPolyphony(notes: list[NoteEvent]) -> int:
    events: list[tuple[float, int]] = []
    for n in notes:
        events.append((n.onsetSec, 1))
        events.append((n.offsetSec, -1))
    events.sort(key=lambda x: (x[0], x[1]))
    curPoly = maxPoly = 0
    for _, delta in events:
        curPoly += delta
        if curPoly > maxPoly:
            maxPoly = curPoly
    return maxPoly


def computeSliceTuttiDensity(
    sliceNotes: list[NoteEvent],
    audioSlice: np.ndarray,
    sampleRate: int,
    preset: InstrumentationPreset,
) -> tuple[float, list[str]]:
    """Score local tutti density in `[0.0, 1.0]` and active families (calibrated for solo piano & -50 dBFS floor)."""
    mono = _toMonoAudioSlice(audioSlice, sampleRate)
    if not preset.instruments:
        raise ValueError("InstrumentationPreset must contain at least one instrument")

    famMap = {i.id: i.family for i in preset.instruments}
    realNotes = [n for n in sliceNotes if not n.isAdvisoryRedNote]
    activeInsts = {n.instrumentId for n in realNotes if n.instrumentId in famMap}
    activeFamilies = sorted({famMap[i] for i in activeInsts})
    maxPoly = _computeMaxPolyphony(realNotes)

    isGrandPiano = {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}
    if isGrandPiano:
        instRatio = 0.45 * (len(activeInsts) / 2.0)
        polyRatio = min(1.0, maxPoly / 6.0)
    else:
        nInst = len(preset.instruments)
        instRatio = len(activeInsts) / float(nInst)
        polyRatio = min(1.0, maxPoly / float(max(2, nInst)))

    spectralScore = 0.0
    if len(mono) >= 1024:
        rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
        if rms > _NOISE_FLOOR_RMS:
            flatness = librosa.feature.spectral_flatness(y=mono)[0]
            bw = librosa.feature.spectral_bandwidth(y=mono, sr=int(sampleRate))[0]
            bwNorm = max(1000.0, 0.20 * float(sampleRate))
            spectralScore = 0.65 * min(1.0, float(np.mean(bw)) / bwNorm) + 0.35 * min(1.0, float(np.mean(flatness)) * 8.0)

    density = float(np.clip(0.45 * instRatio + 0.35 * polyRatio + 0.20 * spectralScore, 0.0, 1.0))
    return round(density, 4), activeFamilies


def chooseAdaptiveDepth(tuttiDensity: float, cfg: RopeTreeConfig) -> Literal[1, 2, 3]:
    """Contract depth on solo passages; expand depth on dense tutti passages."""
    d = float(tuttiDensity)
    if not math.isfinite(d):
        raise ValueError(f"tuttiDensity must be finite, got {tuttiDensity!r}")
    if cfg.soloDensityThreshold > cfg.tuttiDensityThreshold:
        raise ValueError(
            f"soloDensityThreshold ({cfg.soloDensityThreshold}) exceeds tuttiDensityThreshold ({cfg.tuttiDensityThreshold})"
        )
    if d <= cfg.soloDensityThreshold:
        return 1
    if d >= cfg.tuttiDensityThreshold:
        return 3
    return 2


def _computeBarBounds(graph: CandidateNoteGraph) -> list[tuple[int, float, float]]:
    return canonicalBarBoundsFromGraph(graph)


def _groupBarBoundsIntoSpans(
    barBounds: list[tuple[int, float, float]], barsPerSlice: int,
) -> list[tuple[int, int, float, float]]:
    spans: list[tuple[int, int, float, float]] = []
    totalBars = len(barBounds)
    pos = 0
    while pos < totalBars:
        endPos = min(totalBars, pos + barsPerSlice)
        t0, t1 = round(barBounds[pos][1], 4), round(barBounds[endPos - 1][2], 4)
        if t1 > t0 + 1e-4:
            spans.append((barBounds[pos][0], barBounds[endPos - 1][0], t0, t1))
        pos = endPos
    if not spans and barBounds:
        t0 = round(barBounds[0][1], 4)
        t1 = round(max(t0 + 0.25, barBounds[-1][2]), 4)
        spans.append((barBounds[0][0], barBounds[-1][0], t0, t1))
    return spans


def partitionGraphIntoRopeTree(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    sampleRate: int,
    preset: InstrumentationPreset,
    ropeCfg: RopeTreeConfig | None = None,
) -> RopeTree:
    """Partition a CandidateNoteGraph into 2-4 bar RopeSlices aligned to BarGridSSOT with zero dropped notes."""
    mono = _toMonoAudioSlice(audio, sampleRate)
    if not preset.instruments:
        raise ValueError("InstrumentationPreset must contain at least one instrument")
    cfg = ropeCfg or RopeTreeConfig()
    barsPerSlice = max(1, int(cfg.barsPerSlice))
    spans = _groupBarBoundsIntoSpans(_computeBarBounds(graph), barsPerSlice)

    notesBySlice: list[list[NoteEvent]] = [[] for _ in spans]
    for n in graph.notes:
        if not (math.isfinite(n.onsetSec) and math.isfinite(n.offsetSec)):
            raise ValueError(f"Non-finite note timing in partitionGraphIntoRopeTree: {n}")
        targetIdx = len(spans) - 1
        for sIdx, (_, _, t0, t1) in enumerate(spans):
            if n.onsetSec < t1 - 1e-4:
                targetIdx = sIdx
                break
        notesBySlice[targetIdx].append(n.model_copy())

    slices: list[RopeSlice] = []
    for idx, (mStart, mEnd, t0, t1) in enumerate(spans):
        sNotes = notesBySlice[idx]
        a0, a1 = max(0, int(round(t0 * sampleRate))), min(len(mono), int(round(t1 * sampleRate)))
        density, activeFams = computeSliceTuttiDensity(sNotes, mono[a0:a1], sampleRate, preset)
        slices.append(
            RopeSlice(
                sliceIndex=idx, startMeasure=mStart, endMeasure=mEnd,
                startSec=t0, endSec=t1, tuttiDensity=density,
                depthLevel=chooseAdaptiveDepth(density, cfg), activeFamilies=activeFams,
                cqtResidual=1.0, dirty=True, iterations=0, notes=sNotes,
            )
        )
    tree = RopeTree.fromSlices(slices, preset)
    tree.tempoBpm = float(graph.tempoBpm)
    return tree


def _resolveLoopTempo(tree: RopeTree, tempoBpm: float | None) -> float | None:
    if tempoBpm is not None:
        return tempoBpm
    treeTempo = getattr(tree, "tempoBpm", None)
    return float(treeTempo) if treeTempo is not None else None


def _buildBeamThreshGrid(baseThresh: float, beamWidth: int) -> list[float]:
    raw = [round(max(0.05, min(0.95, float(baseThresh) * f)), 5) for f in (1.0, 0.90, 0.78, 1.15)]
    dedup: list[float] = []
    for th in raw:
        if th not in dedup:
            dedup.append(th)
    return dedup[: max(1, int(beamWidth))]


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
    tempoBpm: float | None = None,
) -> list[NoteEvent]:
    wL1 = wSustain / np.maximum(np.sum(wSustain, axis=0, keepdims=True), 1e-10)
    keyToRow = {k: r for r, k in enumerate(keys)}
    fsec = max(1e-6, float(cqtCfg.frameDurationSec))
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
    beam: list[tuple[float, list[NoteEvent]]] = [(_score(baseline) + 0.01, baseline)] if baseline else []
    maxPoly = max(nmfCfg.maxPolyphonyPerInstrument, min(4, nmfCfg.maxPolyphonyPerInstrument + 1))
    for th in _buildBeamThreshGrid(nmfCfg.activationRelThreshold, ropeCfg.beamWidth):
        candCfg = localNmfCfg.model_copy(update={"activationRelThreshold": th, "maxPolyphonyPerInstrument": maxPoly})
        decoded = decodeActivationsToNotes(hClean, keys, cqtCfg=cqtCfg, nmfCfg=candCfg, durationSec=sliceObj.durationSec)
        shifted = assignDuplicateTailVoices(
            _shiftNotesToSlice(decoded, sliceObj.startSec, sliceObj.endSec),
            store=store,
            presetName=preset.name,
            tempoBpm=tempoBpm,
        )
        if shifted:
            beam.append((_score(shifted), shifted))
    if not beam:
        return []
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
    tuningBins: float = 0.0,
) -> np.ndarray:
    """R15: Slice precomputed tuning-aligned `HotSpectralDB.vCqt` when valid; else compute tuning-aligned CQT."""
    fsec = float(cqtCfg.frameDurationSec)
    if fsec <= 0.0:
        raise ValueError(f"cqtCfg.frameDurationSec must be > 0, got {fsec!r}")
    if (
        vObsPrecomputed is not None
        and vObsPrecomputed.ndim == 2
        and vObsPrecomputed.shape[0] == cqtCfg.nBins
        and vObsPrecomputed.shape[1] >= 4
    ):
        f0 = max(0, min(vObsPrecomputed.shape[1] - 2, int(round(sliceObj.startSec / fsec))))
        f1 = max(f0 + 2, min(vObsPrecomputed.shape[1], int(round(sliceObj.endSec / fsec))))
        sub = np.asarray(vObsPrecomputed[:, f0:f1], dtype=np.float64)
        if not bool(np.all(np.isfinite(sub))):
            raise ValueError("vObsPrecomputed slice contains non-finite values (NaN or Inf)")
        return sub
    return computePhaseInvariantCqt(segAudio, cqtCfg, tuning=tuningBins)


def _loadBasisWithCodecFallback(
    store: DeTailStore,
    presetName: str,
    instIds: list[str],
    dynamic: str,
    codecProfile: str | None,
    cqtCfg: CQTConfig,
) -> tuple[np.ndarray, list[tuple[str, int]]]:
    if codecProfile:
        dynKey = dynamicStorageKey(dynamic, codecProfile)
        try:
            wSustain, keys, _, _ = store.loadBasisMatrix(presetName, instIds, dynamic=dynKey, cqtCfg=cqtCfg)
            return wSustain, keys
        except (KeyError, ValueError, RuntimeError) as exc:
            _LOGGER.debug(
                "Codec-keyed basis %r unavailable for %s; falling back to %r (%s)",
                dynKey,
                presetName,
                dynamic,
                exc,
            )
    wSustain, keys, _, _ = store.loadBasisMatrix(presetName, instIds, dynamic=dynamic, cqtCfg=cqtCfg)
    return wSustain, keys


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
    tempoBpm: float | None = None,
    codecProfile: str | None = None,
    tuningBins: float = 0.0,
) -> list[NoteEvent]:
    """Adaptive slice refiner governed by `sliceObj.depthLevel` (1=solo, 2=family, 3=tutti beam)."""
    if sliceObj.depthLevel == 1 and sliceObj.notes:
        return [n.model_copy() for n in sliceObj.notes]
    mono = _toMonoAudioSlice(fullAudio, sampleRate)
    a0 = max(0, int(round(sliceObj.startSec * sampleRate)))
    a1 = min(len(mono), int(round(sliceObj.endSec * sampleRate)))
    segAudio = mono[a0:a1]
    if len(segAudio) < 1024 or float(np.max(np.abs(segAudio))) < 1e-5:
        return [n.model_copy() for n in sliceObj.notes]

    instIds = _selectSliceInstIds(sliceObj, preset)
    wSustain, keys = _loadBasisWithCodecFallback(store, preset.name, instIds, dynamic, codecProfile, cqtCfg)
    V = _sliceObsCqt(segAudio, sliceObj, cqtCfg, vObsPrecomputed, tuningBins=tuningBins)
    multiInst = len({n.instrumentId for n in sliceObj.notes}) >= 2
    localNmfCfg = nmfCfg.model_copy(
        update={
            "nIter": nmfCfg.nIter + (30 if sliceObj.depthLevel == 2 else 60),
            "sparsityL1": max(0.015, nmfCfg.sparsityL1 * (0.85 if sliceObj.depthLevel == 2 else 0.70)),
            "instrumentActivityRatio": (
                min(nmfCfg.instrumentActivityRatio, 0.045) if multiInst else nmfCfg.instrumentActivityRatio
            ),
        }
    )
    hRaw, _ = runSupervisedNmf(V, wSustain, nmfCfg=localNmfCfg)
    hClean = _applyLowAnchorAndHarmonicPeeling(hRaw, V, keys, cqtCfg, localNmfCfg)
    if sliceObj.depthLevel <= 2:
        decoded = decodeActivationsToNotes(hClean, keys, cqtCfg=cqtCfg, nmfCfg=localNmfCfg, durationSec=sliceObj.durationSec)
        shifted = assignDuplicateTailVoices(
            _shiftNotesToSlice(decoded, sliceObj.startSec, sliceObj.endSec),
            store=store,
            presetName=preset.name,
            tempoBpm=tempoBpm,
        )
        return shifted if shifted else [n.model_copy() for n in sliceObj.notes]
    return _beamSearchTuttiSlice(
        sliceObj, V, wSustain, hClean, keys, preset, store, prior, cqtCfg, nmfCfg, localNmfCfg, ropeCfg,
        tempoBpm=tempoBpm,
    )


def _shiftNotesToSlice(localNotes: list[NoteEvent], sliceStartSec: float, sliceEndSec: float) -> list[NoteEvent]:
    out: list[NoteEvent] = []
    minStart = max(0.0, float(sliceStartSec))
    for n in localNotes:
        on = max(minStart, round(sliceStartSec + n.onsetSec, 4))
        off = round(min(sliceEndSec, sliceStartSec + n.offsetSec), 4)
        if off > on + 0.005:
            out.append(
                n.model_copy(
                    update={
                        "onsetSec": on,
                        "offsetSec": off,
                        "rawDurationSec": max(1e-6, round(off - on, 6)),
                    }
                )
            )
    return out


def _notesCanonicalSignature(notes: list[NoteEvent]) -> list[tuple[str, int, int, float, float, int, str, bool]]:
    return sorted(
        (
            n.instrumentId,
            int(n.midiPitch),
            int(n.voice),
            round(float(n.onsetSec), 3),
            round(float(n.offsetSec), 3),
            int(n.velocity),
            str(n.articulation),
            bool(n.isAdvisoryRedNote),
        )
        for n in notes
    )


ResidualEvalFn = Callable[[list[RopeSlice]], dict[int, float]]


def _commitSliceResiduals(
    tree: RopeTree,
    dirtySlices: list[RopeSlice],
    residuals: dict[int, float],
    bestBySlice: dict[int, tuple[float, list[NoteEvent]]],
    dirtyThreshold: float,
) -> list[RopeSlice]:
    stillDirty: list[RopeSlice] = []
    for s in dirtySlices:
        resVal = float(residuals.get(s.sliceIndex, s.cqtResidual))
        if not math.isfinite(resVal) or resVal < 0.0:
            raise ValueError(f"Residual for slice {s.sliceIndex} must be finite and >= 0.0, got {resVal!r}")
        prevBest = bestBySlice.get(s.sliceIndex)
        if prevBest is not None and resVal > prevBest[0] + 1e-4:
            keepDirty = s.depthLevel < tree.maxDepth and prevBest[0] > dirtyThreshold
            updated = tree.updateSlice(
                s.sliceIndex, notes=[n.model_copy() for n in prevBest[1]],
                cqtResidual=prevBest[0], dirty=keepDirty, incrementIter=True,
            )
        else:
            if prevBest is None or resVal < prevBest[0]:
                bestBySlice[s.sliceIndex] = (resVal, [n.model_copy() for n in s.notes])
            updated = tree.updateSlice(
                s.sliceIndex, cqtResidual=resVal, dirty=(resVal > dirtyThreshold), incrementIter=True,
            )
        if updated.dirty:
            stillDirty.append(updated)
    stillDirty.sort(key=lambda s: (-s.cqtResidual, s.sliceIndex))
    return stillDirty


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
    tempoBpm: float | None = None,
    codecProfile: str | None = None,
    tuningBins: float = 0.0,
) -> tuple[RopeTree, int, list[float]]:
    """Bounded closed-loop refinement over dirty slices in `RopeTree`."""
    maxIters = max(1, int(ropeCfg.maxLoopIterations))
    effTempo = _resolveLoopTempo(tree, tempoBpm)
    history: list[float] = []
    itersDone = 0
    bestBySlice: dict[int, tuple[float, list[NoteEvent]]] = {}

    for it in range(1, maxIters + 1):
        dirtySlices = tree.getDirtySlicesPrioritized()
        if not dirtySlices:
            break
        residuals = residualEvalFn(dirtySlices)
        postDirty = _commitSliceResiduals(tree, dirtySlices, residuals, bestBySlice, ropeCfg.residualDirtyThreshold)

        allS = tree.allSlices()
        history.append(round(float(np.mean([s.cqtResidual for s in allS])) if allS else 0.0, 5))
        itersDone = it
        if not postDirty or it == maxIters:
            break
        hasExpandable = any(s.depthLevel < tree.maxDepth for s in postDirty)
        if not hasExpandable and len(history) >= 2 and (history[-2] - history[-1]) < ropeCfg.minResidualImprovement:
            break

        for s in postDirty:
            if s.depthLevel < tree.maxDepth:
                tree.expandDepth(s.sliceIndex)
            refreshed, _ = tree.getSlice(s.sliceIndex)
            prevSig = _notesCanonicalSignature(refreshed.notes)
            newNotes = refineDirtySlice(
                refreshed, fullAudio, sampleRate, preset, store, prior, cqtCfg, nmfCfg, ropeCfg,
                dynamic=dynamic, vObsPrecomputed=vObsPrecomputed, tempoBpm=effTempo,
                codecProfile=codecProfile, tuningBins=tuningBins,
            )
            changed = _notesCanonicalSignature(newNotes) != prevSig
            tree.updateSlice(s.sliceIndex, notes=newNotes, dirty=changed)

    return tree, itersDone, history
