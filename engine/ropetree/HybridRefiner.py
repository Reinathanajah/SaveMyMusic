from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile

import librosa
import numpy as np
from scipy.optimize import nnls
from scipy.signal import lfilter

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CQTConfig, ExportConfig, RopeTreeConfig
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import CodecProfile, applyForwardCodecFile, computeCodecCqtWeights
from engine.ingress.HallReverb import (
    HallAcousticProfile,
    applyHallConvolution,
    computeHallMatchedCqtResidual,
    estimateHallAcoustics,
)
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.ropetree.RopeCoordinator import _toMonoAudioSlice, partitionGraphIntoRopeTree
from engine.ropetree.RopeTree import RopeTree
from engine.ropetree.SliceCandidateProposer import _proposeHybridSliceCandidates
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, ResidualBar, RopeSlice
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.structure.BarGridSSOT import beatsPerBarForMeter, canonicalBarBoundsFromGraph

_SMOOTH_KERNEL = np.array([0.25, 0.50, 0.25], dtype=np.float64)
_MIN_CODEC_WEIGHT: float = 0.1


@dataclass(frozen=True)
class HybridRopeLoopReport:
    totalMeasures: int
    totalSlices: int
    dirtySlicesInitial: int
    dirtySlicesInspected: int
    slicesImproved: int
    slicesKeptMonotonic: int
    meanBarResidualBefore: float
    meanBarResidualAfter: float
    meanSliceResidualBefore: float
    meanSliceResidualAfter: float
    musesoundsRendersExecuted: int
    dnaAdaptedPriorChromaticTolerance: float


def _smoothCqtTemporal(mat: np.ndarray) -> np.ndarray:
    """Zero-phase edge-padded 3-tap temporal smoothing via vectorized `scipy.signal.lfilter`."""
    return lfilter(_SMOOTH_KERNEL, [1.0], np.pad(mat, ((0, 0), (1, 1)), mode="edge"), axis=1)[:, 2:]


def _shiftFramesZeroPad(mat: np.ndarray, lag: int) -> np.ndarray:
    if lag == 0:
        return mat
    out = np.zeros_like(mat)
    if lag > 0:
        out[:, lag:] = mat[:, :-lag]
    else:
        out[:, :lag] = mat[:, -lag:]
    return out


def _findBestEnergyLag(obsSm: np.ndarray, drySm: np.ndarray, maxLagFrames: int) -> int:
    T = obsSm.shape[1]
    obsE, dryE = np.sum(obsSm, axis=0), np.sum(drySm, axis=0)
    if float(np.linalg.norm(dryE)) < 1e-8 or float(np.linalg.norm(obsE)) < 1e-8:
        return 0
    bestLag, bestCorr, maxL = 0, -1.0, min(maxLagFrames, T // 4)
    for lag in range(-maxL, maxL + 1):
        a, b = (obsE[lag:], dryE[: T - lag]) if lag >= 0 else (obsE[: T + lag], dryE[-lag:])
        c = float(np.dot(a, b)) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10)
        if c > bestCorr:
            bestCorr, bestLag = c, lag
    return bestLag


def _validateResidualInputs(vObs: np.ndarray, vDry: np.ndarray, vWet: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, int]:
    if vObs.ndim != 2 or vDry.ndim != 2 or vWet.ndim != 2:
        raise ValueError("vObs, vDry, vWet must be 2D [nBins, nFrames] arrays")
    wArr, nB = np.asarray(weights, dtype=np.float64), vObs.shape[0]
    if vDry.shape[0] != nB or vWet.shape[0] != nB or wArr.ndim != 1 or len(wArr) != nB:
        raise ValueError(f"Weight/bin mismatch: vObs={vObs.shape}, vDry={vDry.shape}, vWet={vWet.shape}, weights={wArr.shape}")
    return wArr, min(vObs.shape[1], vDry.shape[1], vWet.shape[1])


def _lagAlignedHallResidual(
    vObs: np.ndarray, vDry: np.ndarray, vWet: np.ndarray, weights: np.ndarray, maxLagFrames: int = 8,
) -> float:
    """Compute vectorized, lag-tolerant, linear-weighted Hall-matched NNLS CQT residual per measure."""
    wArr, T = _validateResidualInputs(vObs, vDry, vWet, weights)
    if T == 0:
        return 1.0
    if T < 6:
        return 0.5
    vO, vD, vW = vObs[:, :T], vDry[:, :T], vWet[:, :T]
    if not all(bool(np.all(np.isfinite(arr))) for arr in (vO, vD, vW, wArr)):
        return 1.0
    w = np.clip(wArr, _MIN_CODEC_WEIGHT, 1.0)[:, None]
    obsBase = w * vO
    if float(np.linalg.norm(obsBase)) < 1e-6:
        return 0.0
    obsSm, drySm, wetSm = _smoothCqtTemporal(obsBase), _smoothCqtTemporal(w * vD), _smoothCqtTemporal(w * vW)
    bestLag = _findBestEnergyLag(obsSm, drySm, maxLagFrames)
    dSub, wSub = _shiftFramesZeroPad(drySm, bestLag), _shiftFramesZeroPad(wetSm, bestLag)
    oFlat = obsSm.reshape(-1)
    oN = float(np.linalg.norm(oFlat))
    if oN < 1e-6:
        return 0.0
    A = np.column_stack([dSub.reshape(-1), wSub.reshape(-1)])
    coeffs, _ = nnls(A, oFlat)
    res = float(np.linalg.norm(oFlat - (coeffs[0] * A[:, 0] + coeffs[1] * A[:, 1])) / oN)
    return round(float(np.clip(res, 0.0, 1.0)), 5)


def _barTimeBoundsFromGraph(graph: CandidateNoteGraph) -> list[tuple[int, float, float]]:
    return canonicalBarBoundsFromGraph(graph)


def _cqtToChromaDs(V: np.ndarray, binsPerOctave: int, stride: int = 4) -> np.ndarray:
    if V.ndim != 2 or V.shape[0] == 0 or V.shape[1] == 0:
        return np.full((12, 1), 1.0 / math.sqrt(12.0), dtype=np.float64)
    nB, nT = V.shape
    vClean = np.nan_to_num(np.asarray(V, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    effStride = min(max(1, int(stride)), nT)
    nDs = max(1, nT // effStride)
    vDs = vClean[:, : nDs * effStride].reshape(nB, nDs, effStride).mean(axis=2)
    ch = np.zeros((12, nDs), dtype=np.float64)
    bpo = float(max(1, int(binsPerOctave)))
    for b in range(nB):
        ch[int(round(float(b) * 12.0 / bpo)) % 12] += vDs[b]
    return (ch + 1e-4) / (np.linalg.norm(ch, axis=0, keepdims=True) + 1e-6)


def _computeDtwFrameMapping(vObsEval: np.ndarray, vDry: np.ndarray, binsPerOctave: int, stride: int = 4) -> tuple[np.ndarray, np.ndarray]:
    chObs, chSyn = _cqtToChromaDs(vObsEval, binsPerOctave, stride=stride), _cqtToChromaDs(vDry, binsPerOctave, stride=stride)
    nO, nS = chObs.shape[1], chSyn.shape[1]
    if nO < 2 or nS < 2:
        return np.array([0.0], dtype=np.float64), np.array([0.0], dtype=np.float64)
    bandRad = min(0.5, max(0.25, abs(nO - nS) / float(max(1, max(nO, nS))) + 0.15))
    try:
        _, wp = librosa.sequence.dtw(X=chObs, Y=chSyn, metric="cosine", global_constraints=True, band_rad=bandRad)
    except librosa.ParameterError:
        _, wp = librosa.sequence.dtw(X=chObs, Y=chSyn, metric="cosine")
    buckets: dict[int, list[int]] = {}
    for oiDs, siDs in wp[::-1]:
        buckets.setdefault(int(oiDs), []).append(int(siDs))
    keys = sorted(buckets.keys())
    return (
        np.array([k * stride for k in keys], dtype=np.float64),
        np.maximum.accumulate(np.array([float(np.median(buckets[k])) * stride for k in keys], dtype=np.float64)),
    )


def _warpMs4SpectrogramToObs(
    vSrc: np.ndarray, obsPts: np.ndarray, synPts: np.ndarray, totalObsFrames: int, leadInFrames: int,
) -> np.ndarray:
    """R4: DTW-warp real MS4 CQT spectrogram onto observed HotSpectralDB frame axis (empty/OOB safe)."""
    nBins, tot = (vSrc.shape[0] if vSrc.ndim == 2 else 0), max(0, int(totalObsFrames))
    if tot == 0 or nBins == 0 or vSrc.shape[1] == 0:
        return np.zeros((nBins, tot), dtype=np.float64)
    lead = max(0, min(tot - 1, int(leadInFrames)))
    evalLen = max(1, tot - lead)
    if obsPts.size == 0 or synPts.size == 0:
        synIdx = np.clip(np.round(np.linspace(0, vSrc.shape[1] - 1, evalLen)).astype(int), 0, vSrc.shape[1] - 1)
    else:
        synIdx = np.clip(np.round(np.interp(np.arange(evalLen, dtype=np.float64), obsPts, synPts)).astype(int), 0, vSrc.shape[1] - 1)
    out = np.zeros((nBins, tot), dtype=np.float64)
    out[:, lead : lead + evalLen] = vSrc[:, synIdx]
    return out


def _scoreAlignedBarResiduals(
    barBounds: list[tuple[int, float, float]], vObsEval: np.ndarray, vDry: np.ndarray, vWet: np.ndarray,
    obsPts: np.ndarray, synPts: np.ndarray, weights: np.ndarray, leadInSec: float, fsec: float,
    dirtyThreshold: float, store: DeTailStore | None, runId: str | None,
) -> tuple[list[ResidualBar], dict[int, float]]:
    residualBars: list[ResidualBar] = []
    barResMap: dict[int, float] = {}
    obsTot, synTot = vObsEval.shape[1], vDry.shape[1]
    if obsTot < 2 or synTot < 2:
        return residualBars, barResMap
    for mNum, oT0, oT1 in barBounds:
        of0 = max(0, min(obsTot - 1, int(round(max(0.0, oT0 - leadInSec) / fsec))))
        of1 = max(of0 + 2, min(obsTot, int(round(max(0.0, oT1 - leadInSec) / fsec))))
        sf0 = max(0, min(synTot - 1, int(round(float(np.interp(of0, obsPts, synPts))))))
        sf1 = max(sf0 + 2, min(synTot, int(round(float(np.interp(of1, obsPts, synPts))))))
        Vo, Vd, Vw = vObsEval[:, of0:of1], vDry[:, sf0:sf1], vWet[:, sf0:sf1]
        if Vd.shape[1] >= 2 and Vd.shape[1] != Vo.shape[1]:
            idxMap = np.clip(np.round(np.linspace(0, Vd.shape[1] - 1, Vo.shape[1])).astype(int), 0, Vd.shape[1] - 1)
            Vd, Vw = Vd[:, idxMap], Vw[:, idxMap]
        rBar = _lagAlignedHallResidual(Vo, Vd, Vw, weights, maxLagFrames=6)
        conf = round(float(np.clip(1.0 - rBar, 0.0, 1.0)), 4)
        rb = ResidualBar(measureNumber=mNum, startSec=round(oT0, 4), endSec=round(oT1, 4), cqtResidual=rBar, confidence=conf, flagged=(rBar >= dirtyThreshold))
        residualBars.append(rb)
        barResMap[mNum] = rBar
        if store is not None and runId is not None:
            store.saveResidualBar(runId, mNum, rb.startSec, rb.endSec, rBar, conf)
    return residualBars, barResMap


def evaluateFullGraphMusesoundsResiduals(
    graph: CandidateNoteGraph, fullAudio: np.ndarray, sampleRate: int, preset: InstrumentationPreset,
    hall: HallAcousticProfile, cqtCfg: CQTConfig, exportCfg: ExportConfig | None = None,
    store: DeTailStore | None = None, runId: str | None = None, musescorePath: Path | None = None,
    ffmpegPath: Path | None = None, codecProfile: CodecProfile = "social_lossy_mix",
    dirtyThreshold: float = 0.62, vObsPrecomputed: np.ndarray | None = None,
    outMs4Spectrograms: dict[str, np.ndarray] | None = None,
) -> tuple[list[ResidualBar], dict[int, float]]:
    """Render full graph via MuseScore 4 + Hall RIR once and score every measure via Sakoe-Chiba DTW NNLS."""
    empLoaded = store.loadCodecWeights(preset.name, codecProfile, cqtCfg=cqtCfg) if (store is not None and codecProfile != "none") else None
    weights = computeCodecCqtWeights(cqtCfg, codecProfile, empiricalWeights=(empLoaded[0] if empLoaded else None))
    synTuning = store.loadSynTuningBins(preset.name) if store is not None else 0.0
    vObs = vObsPrecomputed if vObsPrecomputed is not None else computePhaseInvariantCqt(fullAudio, cqtCfg, tuning=hall.tuningBins)
    with tempfile.TemporaryDirectory(prefix="smm_full_eval_") as tmpdir:
        tmp = Path(tmpdir)
        xmlPath, wavPath = tmp / "full_eval.musicxml", tmp / "full_eval.wav"
        writeMusicxmlScore(graph=graph, preset=preset, outMusicxml=xmlPath, title="Full Residual Evaluation", exportCfg=exportCfg)
        runMusescoreBatch([(xmlPath, wavPath)], musescorePath=musescorePath, timeoutSec=300)
        synDry, _ = applyForwardCodecFile(wavPath, codecProfile=codecProfile, sampleRate=sampleRate, ffmpegPath=ffmpegPath)
    synWet = applyHallConvolution(synDry, sampleRate=sampleRate, profile=hall)
    vDry, vWet = computePhaseInvariantCqt(synDry, cqtCfg, tuning=synTuning), computePhaseInvariantCqt(synWet, cqtCfg, tuning=synTuning)
    barBounds = _barTimeBoundsFromGraph(graph)
    if not barBounds:
        return [], {}
    fsec, leadInSec = cqtCfg.frameDurationSec, max(0.0, float(graph.leadInSec))
    leadInFrames = int(round(leadInSec / fsec)) if leadInSec > 0.005 else 0
    if leadInFrames >= vObs.shape[1] - 12:
        leadInFrames, leadInSec = 0, 0.0
    vObsEval = vObs[:, leadInFrames:]
    obsPts, synPts = _computeDtwFrameMapping(vObsEval, vDry, cqtCfg.binsPerOctave)
    if outMs4Spectrograms is not None and vDry.shape[1] > 0:
        outMs4Spectrograms["vSynDry"] = _warpMs4SpectrogramToObs(vDry, obsPts, synPts, vObs.shape[1], leadInFrames)
        outMs4Spectrograms["vSynWet"] = _warpMs4SpectrogramToObs(vWet, obsPts, synPts, vObs.shape[1], leadInFrames)
    return _scoreAlignedBarResiduals(barBounds, vObsEval, vDry, vWet, obsPts, synPts, weights, leadInSec, fsec, dirtyThreshold, store, runId)


def _selectDirtySliceProposals(
    tree: RopeTree, preset: InstrumentationPreset, adaptedPrior: OrchestrationPrior,
    vObsFull: np.ndarray, ccfg: CQTConfig, maxDirtySlicesToRefine: int, hotDb: HotSpectralDB | None,
) -> tuple[list[RopeSlice], list[tuple[RopeSlice, str, list[NoteEvent]]]]:
    """Select dirty-slice proposals prioritizing acoustic H1 swaps ahead of symbolic-only prior scores."""
    dirtyTargets = tree.getDirtySlicesPrioritized(limit=maxDirtySlicesToRefine)
    modifiedProposals: list[tuple[RopeSlice, str, list[NoteEvent]]] = []
    fsec = ccfg.frameDurationSec
    for s in dirtyTargets:
        tree.expandDepth(s.sliceIndex)
        sf0 = max(0, min(max(0, vObsFull.shape[1] - 1), int(round(s.startSec / fsec))))
        sf1 = max(sf0 + 2, min(vObsFull.shape[1], int(round(s.endSec / fsec))))
        cands = _proposeHybridSliceCandidates(s, preset, adaptedPrior, vObsFull[:, sf0:sf1], ccfg, hotDb=hotDb)
        if len(cands) <= 1:
            tree.updateSlice(s.sliceIndex, dirty=False)
            continue
        acousticSwap = next(((cn, cns) for cn, cns in cands[1:] if cn == "spectral_paired_swap_repair"), None)
        if acousticSwap is not None:
            modifiedProposals.append((s, acousticSwap[0], acousticSwap[1]))
            continue
        bestName, bestNotes, bestScore = cands[0][0], cands[0][1], adaptedPrior.scoreNotes(cands[0][1])
        for cname, cnotes in cands[1:]:
            sc = adaptedPrior.scoreNotes(cnotes)
            if sc > bestScore + 0.005:
                bestName, bestNotes, bestScore = cname, cnotes, sc
        if bestName != "baseline":
            modifiedProposals.append((s, bestName, bestNotes))
        else:
            tree.updateSlice(s.sliceIndex, dirty=False)
    return dirtyTargets, modifiedProposals


def _clipTimeSpans(items: list, startSec: float, localDur: float) -> list:
    endSec = startSec + localDur
    out = []
    for item in items:
        s0 = max(0.0, item.startSec - startSec)
        s1 = min(localDur, item.endSec - startSec)
        if item.endSec > startSec + 0.01 and item.startSec < endSec - 0.01 and s1 > s0 + 0.01:
            out.append(item.model_copy(update={"startSec": round(s0, 4), "endSec": round(s1, 4)}))
    return out


def _sliceContextEvents(graph: CandidateNoteGraph, startSec: float, localDur: float) -> tuple[list, list, list[float], list[float], list[str]]:
    endSec = startSec + localDur
    pedals = _clipTimeSpans(graph.pedals, startSec, localDur)
    hairpins = _clipTimeSpans(graph.hairpins, startSec, localDur)
    beatIdx = [i for i, bt in enumerate(graph.beatTimesSec) if startSec - 1e-3 <= bt <= endSec + 1e-3]
    locBeats = [round(max(0.0, graph.beatTimesSec[i] - startSec), 4) for i in beatIdx]
    locTempos = [graph.beatTemposBpm[i] for i in beatIdx if i < len(graph.beatTemposBpm)]
    locDyns = [graph.beatPlaybackDynamics[i] for i in beatIdx if i < len(graph.beatPlaybackDynamics)]
    return pedals, hairpins, locBeats, locTempos, locDyns


def _writeSliceXmlPair(
    s: RopeSlice, cnotes: list[NoteEvent], graph: CandidateNoteGraph,
    preset: InstrumentationPreset, exportCfg: ExportConfig | None, tmp: Path,
) -> tuple[Path, Path, Path, Path]:
    localDur = max(0.5, s.endSec - s.startSec)
    nBarsS = max(1, s.endMeasure - s.startMeasure + 1)
    localBpm = float(np.clip(60.0 * nBarsS * beatsPerBarForMeter(graph.timeSigNum, graph.timeSigDen) / localDur, 36.0, 210.0))
    locPedals, locHairpins, locBeats, locTempos, locDyns = _sliceContextEvents(graph, s.startSec, localDur)

    def _emit(notesIn: list[NoteEvent], tag: str) -> tuple[Path, Path]:
        loc: list[NoteEvent] = []
        for n in notesIn:
            if n.onsetSec < s.startSec - 0.05 or n.offsetSec <= s.startSec + 0.02:
                continue
            locOn = round(max(0.0, n.onsetSec - s.startSec), 4)
            if locOn >= localDur - 0.02:
                continue
            locOff = round(min(localDur, max(locOn + 0.04, n.offsetSec - s.startSec)), 4)
            if locOff > locOn + 0.01:
                locDur = round(locOff - locOn, 4)
                rawD = min(float(n.rawDurationSec), locDur) if n.rawDurationSec is not None else locDur
                loc.append(n.model_copy(update={"onsetSec": locOn, "offsetSec": locOff, "rawDurationSec": max(1e-4, round(rawD, 4))}))
        sg = CandidateNoteGraph(
            presetName=preset.name, durationSec=localDur, tempoBpm=localBpm,
            timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
            keyFifths=graph.keyFifths, keyMode=graph.keyMode, notes=loc,
            pedals=locPedals, hairpins=locHairpins, beatTimesSec=locBeats,
            beatTemposBpm=locTempos, beatPlaybackDynamics=locDyns,
            instrumentGains=graph.instrumentGains, mixerBypassed=graph.mixerBypassed,
        )
        xp, wp = tmp / f"s{s.sliceIndex:03d}_{tag}.musicxml", tmp / f"s{s.sliceIndex:03d}_{tag}.wav"
        writeMusicxmlScore(sg, preset, xp, title=f"Slice {s.sliceIndex} {tag}", exportCfg=exportCfg)
        return xp, wp

    return (*_emit(s.notes, "base"), *_emit(cnotes, "cand"))


def _patchMs4SpectrogramSlice(
    outMs4Spectrograms: dict[str, np.ndarray] | None, s: RopeSlice, candSyn: np.ndarray,
    sampleRate: int, hallProf: HallAcousticProfile, ccfg: CQTConfig, synTuning: float,
) -> None:
    if outMs4Spectrograms is None or "vSynDry" not in outMs4Spectrograms or len(candSyn) < 1024:
        return
    vDryRef = outMs4Spectrograms["vSynDry"]
    if vDryRef.ndim != 2 or vDryRef.shape[1] == 0:
        return
    fsec = max(1e-6, float(ccfg.frameDurationSec))
    sf0 = max(0, min(vDryRef.shape[1] - 1, int(round(s.startSec / fsec))))
    sf1 = max(sf0 + 1, min(vDryRef.shape[1], int(round(s.endSec / fsec))))
    vCandDry = computePhaseInvariantCqt(candSyn, ccfg, tuning=synTuning)
    if vCandDry.shape[0] != vDryRef.shape[0] or vCandDry.shape[1] == 0:
        return
    idxMap = np.clip(np.round(np.linspace(0, vCandDry.shape[1] - 1, sf1 - sf0)).astype(int), 0, vCandDry.shape[1] - 1)
    vDryRef[:, sf0:sf1] = vCandDry[:, idxMap]
    if "vSynWet" in outMs4Spectrograms and outMs4Spectrograms["vSynWet"].shape == vDryRef.shape:
        vCandWet = computePhaseInvariantCqt(applyHallConvolution(candSyn, sampleRate=sampleRate, profile=hallProf), ccfg, tuning=synTuning)
        if vCandWet.shape[0] == vDryRef.shape[0] and vCandWet.shape[1] > 0:
            wIdx = np.clip(np.round(np.linspace(0, vCandWet.shape[1] - 1, sf1 - sf0)).astype(int), 0, vCandWet.shape[1] - 1)
            outMs4Spectrograms["vSynWet"][:, sf0:sf1] = vCandWet[:, wIdx]


def _shouldAcceptProposal(cname: str, rBase: float, rCand: float) -> bool:
    if rBase >= 0.9999 and rCand >= 0.9999:
        return False
    return True if rCand < rBase - 0.001 else (cname == "dna_prior_hand_resplit" and rCand <= rBase + 0.002)


def _applyAcceptedSliceResiduals(
    s: RopeSlice, deltaR: float, residualBars: list[ResidualBar],
    dirtyThreshold: float, store: DeTailStore | None, runId: str | None,
) -> None:
    for idxRb, rb in enumerate(residualBars):
        if s.startMeasure <= rb.measureNumber <= s.endMeasure:
            updR = max(0.0, round(rb.cqtResidual - deltaR, 5))
            updConf = round(float(np.clip(1.0 - updR, 0.0, 1.0)), 4)
            residualBars[idxRb] = rb.model_copy(update={"cqtResidual": updR, "confidence": updConf, "flagged": (updR >= dirtyThreshold)})
            if store is not None and runId is not None:
                store.saveResidualBar(runId, rb.measureNumber, rb.startSec, rb.endSec, updR, updConf)


def _verifyProposalsMonotonic(
    tree: RopeTree, modifiedProposals: list[tuple[RopeSlice, str, list[NoteEvent]]], graph: CandidateNoteGraph,
    fullAudio: np.ndarray, sampleRate: int, preset: InstrumentationPreset, hallProf: HallAcousticProfile,
    ccfg: CQTConfig, exportCfg: ExportConfig | None, musescorePath: Path | None, ffmpegPath: Path | None,
    codecProfile: CodecProfile, weights: np.ndarray, synTuning: float, residualBars: list[ResidualBar],
    renderMusesounds: bool, dirtyThreshold: float = 0.62, store: DeTailStore | None = None,
    runId: str | None = None, outMs4Spectrograms: dict[str, np.ndarray] | None = None,
) -> tuple[int, int, int]:
    if not modifiedProposals:
        return 0, 0, 0
    if not renderMusesounds:
        improved = 0
        for s, cname, cnotes in modifiedProposals:
            if cname in {"dna_prior_hand_resplit", "spectral_paired_swap_repair"}:
                tree.updateSlice(s.sliceIndex, notes=cnotes, dirty=False, incrementIter=True)
                improved += 1
        return improved, 0, 0

    monoAudio = _toMonoAudioSlice(fullAudio, sampleRate)
    slicesImproved, slicesKept = 0, 0
    with tempfile.TemporaryDirectory(prefix="smm_dirty_verify_") as tmpdir:
        tmp = Path(tmpdir)
        jobs, metaJobs = [], []
        for s, cname, cnotes in modifiedProposals:
            bx, bw, cx, cw = _writeSliceXmlPair(s, cnotes, graph, preset, exportCfg, tmp)
            jobs.extend([(bx, bw), (cx, cw)])
            metaJobs.append((s, cname, cnotes, bw, cw))
        runMusescoreBatch(jobs, musescorePath=musescorePath, timeoutSec=240)
        for s, cname, cnotes, bw, cw in metaJobs:
            obsSeg = monoAudio[max(0, int(round(s.startSec * sampleRate))) : min(len(monoAudio), int(round(s.endSec * sampleRate)))]
            baseSyn, _ = applyForwardCodecFile(bw, codecProfile, sampleRate, ffmpegPath)
            candSyn, _ = applyForwardCodecFile(cw, codecProfile, sampleRate, ffmpegPath)
            rBase, _, _ = computeHallMatchedCqtResidual(obsSeg, baseSyn, hallProf, ccfg, codecWeights=weights, synTuningBins=synTuning)
            rCand, _, _ = computeHallMatchedCqtResidual(obsSeg, candSyn, hallProf, ccfg, codecWeights=weights, synTuningBins=synTuning)
            if _shouldAcceptProposal(cname, rBase, rCand):
                deltaR = max(0.0, rBase - rCand)
                tree.updateSlice(s.sliceIndex, notes=cnotes, cqtResidual=max(0.0, round(s.cqtResidual - deltaR, 5)), dirty=False, incrementIter=True)
                _patchMs4SpectrogramSlice(outMs4Spectrograms, s, candSyn, sampleRate, hallProf, ccfg, synTuning)
                _applyAcceptedSliceResiduals(s, deltaR, residualBars, dirtyThreshold, store, runId)
                slicesImproved += 1
            else:
                tree.updateSlice(s.sliceIndex, dirty=False, incrementIter=True)
                slicesKept += 1
    return slicesImproved, slicesKept, len(jobs)


def _propagateBarResidualsToTree(
    tree: RopeTree, allSlices: list[RopeSlice], barResMap: dict[int, float],
    dirtyThreshold: float = 0.62, allowFallbackDirty: bool = False,
) -> tuple[float, int]:
    dirtyThresh = max(dirtyThreshold, min(0.88, float(np.percentile(list(barResMap.values()), 75)))) if barResMap else dirtyThreshold
    for s in allSlices:
        vals = [barResMap[m] for m in range(s.startMeasure, s.endMeasure + 1) if m in barResMap]
        sRes = round(float(np.mean(vals)), 5) if vals else (1.0 if allowFallbackDirty else 0.70)
        isDirty = (sRes >= dirtyThresh) if vals else allowFallbackDirty
        tree.updateSlice(s.sliceIndex, cqtResidual=sRes, dirty=isDirty, incrementIter=True)
    return round(float(np.mean([s.cqtResidual for s in tree.allSlices()])), 5), tree.dirtyCount


def _buildHybridUpdatedGraph(
    graph: CandidateNoteGraph, preset: InstrumentationPreset, finalNotes: list[NoteEvent],
    residualBars: list[ResidualBar], hallProf: HallAcousticProfile, invalidateSlots: bool = False,
) -> CandidateNoteGraph:
    counts: dict[str, int] = {inst.id: 0 for inst in preset.instruments}
    for n in finalNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    updates: dict = {"notes": finalNotes, "notesPerInstrument": counts, "residualBars": residualBars, "hallProfile": hallProf.model_dump()}
    if invalidateSlots:
        updates["quantizedSlots"] = []
    return graph.model_copy(update=updates)


def _meanBarResidual(residualBars: list[ResidualBar]) -> float:
    return round(float(np.mean([rb.cqtResidual for rb in residualBars])), 5) if residualBars else 0.0


def _initHybridLoopResiduals(
    graph: CandidateNoteGraph, fullAudio: np.ndarray, sampleRate: int, preset: InstrumentationPreset,
    hallProf: HallAcousticProfile, ccfg: CQTConfig, exportCfg: ExportConfig | None, store: DeTailStore,
    runId: str | None, musescorePath: Path | None, ffmpegPath: Path | None, codecProfile: CodecProfile,
    dirtyThreshold: float, vObsFull: np.ndarray, renderMusesounds: bool,
    outMs4Spectrograms: dict[str, np.ndarray] | None,
) -> tuple[list[ResidualBar], dict[int, float], int]:
    if not renderMusesounds:
        existing = [rb.model_copy() for rb in graph.residualBars]
        return existing, {rb.measureNumber: rb.cqtResidual for rb in existing}, 0
    resBars, barResMap = evaluateFullGraphMusesoundsResiduals(
        graph, fullAudio, sampleRate, preset, hallProf, ccfg,
        exportCfg=exportCfg, store=store, runId=runId, musescorePath=musescorePath,
        ffmpegPath=ffmpegPath, codecProfile=codecProfile, dirtyThreshold=dirtyThreshold,
        vObsPrecomputed=vObsFull, outMs4Spectrograms=outMs4Spectrograms,
    )
    return resBars, barResMap, 1


def runHybridRopetreeDnaLoop(
    graph: CandidateNoteGraph, fullAudio: np.ndarray, sampleRate: int, preset: InstrumentationPreset,
    store: DeTailStore, adaptedPrior: OrchestrationPrior, hall: HallAcousticProfile | None = None,
    cqtCfg: CQTConfig | None = None, ropeCfg: RopeTreeConfig | None = None, exportCfg: ExportConfig | None = None,
    runId: str | None = None, musescorePath: Path | None = None, ffmpegPath: Path | None = None,
    codecProfile: CodecProfile = "social_lossy_mix", maxDirtySlicesToRefine: int = 4,
    renderMusesounds: bool = True, hotDb: HotSpectralDB | None = None,
    outMs4Spectrograms: dict[str, np.ndarray] | None = None,
) -> tuple[CandidateNoteGraph, list[ResidualBar], HybridRopeLoopReport]:
    """Closed-Loop Adaptive Rope-Tree + DNA-Adapted Prior + MuseSounds Core + Hall RT60."""
    ccfg, rcfg = cqtCfg or CQTConfig(), ropeCfg or RopeTreeConfig()
    monoAudio = _toMonoAudioSlice(fullAudio, sampleRate)
    hallProf = hall or estimateHallAcoustics(monoAudio, sampleRate=sampleRate, cqtCfg=ccfg)
    tree = partitionGraphIntoRopeTree(graph=graph, audio=monoAudio, sampleRate=sampleRate, preset=preset, ropeCfg=rcfg)
    allSlices = tree.allSlices()
    if not allSlices:
        return graph, list(graph.residualBars), HybridRopeLoopReport(0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, adaptedPrior.chromaticTolerance)

    vObsFull = hotDb.vCqt if hotDb is not None else computePhaseInvariantCqt(monoAudio, ccfg, tuning=hallProf.tuningBins)
    synTuning = store.loadSynTuningBins(preset.name)
    empLoaded = store.loadCodecWeights(preset.name, codecProfile, cqtCfg=ccfg) if codecProfile != "none" else None
    weights = computeCodecCqtWeights(ccfg, codecProfile, empiricalWeights=(empLoaded[0] if empLoaded else None))
    dirtyThreshold = 0.62

    residualBars, barResMap, rendersExecuted = _initHybridLoopResiduals(
        graph, monoAudio, sampleRate, preset, hallProf, ccfg, exportCfg, store,
        runId, musescorePath, ffmpegPath, codecProfile, dirtyThreshold, vObsFull, renderMusesounds, outMs4Spectrograms,
    )
    meanBarBefore = _meanBarResidual(residualBars)
    meanSliceBefore, dirtyInitial = _propagateBarResidualsToTree(
        tree, allSlices, barResMap, dirtyThreshold=dirtyThreshold, allowFallbackDirty=(not renderMusesounds)
    )
    dirtyTargets, modifiedProposals = _selectDirtySliceProposals(
        tree, preset, adaptedPrior, vObsFull, ccfg, maxDirtySlicesToRefine, hotDb
    )
    slicesImproved, slicesKept, verifyRenders = _verifyProposalsMonotonic(
        tree, modifiedProposals, graph, monoAudio, sampleRate, preset, hallProf,
        ccfg, exportCfg, musescorePath, ffmpegPath, codecProfile, weights, synTuning, residualBars,
        renderMusesounds, dirtyThreshold=dirtyThreshold, store=store, runId=runId, outMs4Spectrograms=outMs4Spectrograms,
    )
    if slicesImproved > 0 and not renderMusesounds and outMs4Spectrograms is not None:
        outMs4Spectrograms.clear()
    finalNotes = tree.flattenNotes() if slicesImproved > 0 else list(graph.notes)
    updatedGraph = _buildHybridUpdatedGraph(graph, preset, finalNotes, residualBars, hallProf, invalidateSlots=(slicesImproved > 0))
    rep = HybridRopeLoopReport(
        len(residualBars), len(allSlices), dirtyInitial, len(dirtyTargets), slicesImproved, slicesKept,
        meanBarBefore, _meanBarResidual(residualBars), meanSliceBefore,
        round(float(np.mean([s.cqtResidual for s in tree.allSlices()])), 5),
        rendersExecuted + verifyRenders, round(adaptedPrior.chromaticTolerance, 4),
    )
    return updatedGraph, residualBars, rep
