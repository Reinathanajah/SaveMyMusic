from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile

import librosa
import numpy as np
from scipy.optimize import nnls

from engine.calibration.DeTailStore import DeTailStore, _codecFallbackOrder
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CQTConfig, ExportConfig, RopeTreeConfig
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import (
    CodecProfile,
    applyForwardCodecFile,
    computeCodecCqtWeights,
    dynamicStorageKey,
)
from engine.ingress.HallReverb import (
    HallAcousticProfile,
    applyHallConvolution,
    computeHallMatchedCqtResidual,
    estimateHallAcoustics,
)
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.ropetree.RopeCoordinator import partitionGraphIntoRopeTree
from engine.ropetree.RopeTree import RopeTree
from engine.ropetree.SliceCandidateProposer import _proposeHybridSliceCandidates
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, ResidualBar, RopeSlice
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.spectral.EigenNewton import HotSpectralDB


@dataclass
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


def _lagAlignedHallResidual(
    vObs: np.ndarray,
    vDry: np.ndarray,
    vWet: np.ndarray,
    weights: np.ndarray,
    maxLagFrames: int = 8,
) -> float:
    """Compute lag-tolerant Hall-matched NNLS CQT residual per measure."""
    T = min(vObs.shape[1], vDry.shape[1], vWet.shape[1])
    if T < 6:
        return 0.5
    w = weights[:, None]
    obsBase = w * vObs[:, :T]
    if float(np.linalg.norm(obsBase)) < 1e-6:
        return 0.0

    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    obsSm = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, obsBase) if T >= 5 else obsBase
    drySm = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, w * vDry[:, :T]) if T >= 5 else w * vDry[:, :T]
    wetSm = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, w * vWet[:, :T]) if T >= 5 else w * vWet[:, :T]

    obsE, dryE = np.sum(obsSm, axis=0), np.sum(drySm, axis=0)
    bestLag, bestCorr = 0, -1.0
    maxL = min(maxLagFrames, T // 4)
    for lag in range(-maxL, maxL + 1):
        a, b = (obsE[lag:], dryE[: T - lag]) if lag >= 0 else (obsE[: T + lag], dryE[-lag:])
        c = float(np.dot(a, b)) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10)
        if c > bestCorr:
            bestCorr, bestLag = c, lag

    if bestLag > 0:
        oSub, dSub, wSub = obsSm[:, bestLag:], drySm[:, : T - bestLag], wetSm[:, : T - bestLag]
    elif bestLag < 0:
        oSub, dSub, wSub = obsSm[:, : T + bestLag], drySm[:, -bestLag:], wetSm[:, -bestLag:]
    else:
        oSub, dSub, wSub = obsSm, drySm, wetSm

    oFlat = oSub.reshape(-1)
    oN = float(np.linalg.norm(oFlat))
    if oN < 1e-6:
        return 0.0
    A = np.column_stack([dSub.reshape(-1), wSub.reshape(-1)])
    coeffs, _ = nnls(A, oFlat)
    res = float(np.linalg.norm(oFlat - (coeffs[0] * A[:, 0] + coeffs[1] * A[:, 1])) / oN)
    return round(float(np.clip(res, 0.0, 1.5)), 5)


def _barTimeBoundsFromGraph(graph: CandidateNoteGraph) -> list[tuple[int, float, float]]:
    beatsPerBar = max(1, int(round(graph.timeSigNum * (4.0 / graph.timeSigDen))))
    secPerBeat = 60.0 / max(1.0, graph.tempoBpm)
    bounds: list[tuple[int, float, float]] = []
    if graph.beatTimesSec and len(graph.beatTimesSec) >= beatsPerBar:
        bts = graph.beatTimesSec
        nBars = max(1, int(math.ceil(len(bts) / float(beatsPerBar))))
        tailDt = max(0.20, bts[-1] - bts[-2]) if len(bts) >= 2 else secPerBeat
        for mIdx in range(nBars):
            b0, b1 = mIdx * beatsPerBar, (mIdx + 1) * beatsPerBar
            t0 = float(bts[b0]) if b0 < len(bts) else (bounds[-1][2] if bounds else float(graph.leadInSec))
            t1 = float(bts[b1]) if b1 < len(bts) else min(max(graph.durationSec, t0 + 0.5), float(bts[-1]) + (b1 - (len(bts) - 1)) * tailDt)
            t1 = max(t0 + 0.15, min(graph.durationSec, t1) if mIdx + 1 == nBars else t1)
            bounds.append((mIdx + 1, t0, t1))
        return bounds

    barSec = beatsPerBar * secPerBeat
    nBars = max(1, int(math.ceil(graph.durationSec / max(0.2, barSec))))
    for mIdx in range(nBars):
        t0, t1 = mIdx * barSec, min(graph.durationSec, (mIdx + 1) * barSec)
        if t1 > t0 + 0.1:
            bounds.append((mIdx + 1, t0, t1))
    return bounds


def _cqtToChromaDs(V: np.ndarray, binsPerOctave: int, stride: int = 4) -> np.ndarray:
    nB, nT = V.shape
    nDs = max(1, nT // stride)
    vDs = V[:, : nDs * stride].reshape(nB, nDs, stride).mean(axis=2)
    ch = np.zeros((12, nDs), dtype=np.float64)
    bPerSt = max(1, binsPerOctave // 12)
    for b in range(nB):
        ch[(b // bPerSt) % 12] += vDs[b]
    return (ch + 1e-4) / (np.linalg.norm(ch, axis=0, keepdims=True) + 1e-6)


def _computeDtwFrameMapping(
    vObsEval: np.ndarray,
    vDry: np.ndarray,
    binsPerOctave: int,
    stride: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    chObs = _cqtToChromaDs(vObsEval, binsPerOctave, stride=stride)
    chSyn = _cqtToChromaDs(vDry, binsPerOctave, stride=stride)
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
    vSrc: np.ndarray,
    obsPts: np.ndarray,
    synPts: np.ndarray,
    totalObsFrames: int,
    leadInFrames: int,
) -> np.ndarray:
    """R4: DTW-warp real MS4 CQT spectrogram onto observed HotSpectralDB frame axis."""
    evalLen = max(1, totalObsFrames - leadInFrames)
    synIdx = np.clip(
        np.round(np.interp(np.arange(evalLen, dtype=np.float64), obsPts, synPts)).astype(int),
        0,
        max(0, vSrc.shape[1] - 1),
    )
    out = np.zeros((vSrc.shape[0], totalObsFrames), dtype=np.float64)
    out[:, leadInFrames : leadInFrames + evalLen] = vSrc[:, synIdx]
    return out


def _scoreAlignedBarResiduals(
    barBounds: list[tuple[int, float, float]],
    vObsEval: np.ndarray,
    vDry: np.ndarray,
    vWet: np.ndarray,
    obsPts: np.ndarray,
    synPts: np.ndarray,
    weights: np.ndarray,
    leadInSec: float,
    fsec: float,
    dirtyThreshold: float,
    store: DeTailStore | None,
    runId: str | None,
) -> tuple[list[ResidualBar], dict[int, float]]:
    residualBars: list[ResidualBar] = []
    barResMap: dict[int, float] = {}
    obsTot, synTot = vObsEval.shape[1], vDry.shape[1]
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
    graph: CandidateNoteGraph,
    fullAudio: np.ndarray,
    sampleRate: int,
    preset: InstrumentationPreset,
    hall: HallAcousticProfile,
    cqtCfg: CQTConfig,
    exportCfg: ExportConfig | None = None,
    store: DeTailStore | None = None,
    runId: str | None = None,
    musescorePath: Path | None = None,
    ffmpegPath: Path | None = None,
    codecProfile: CodecProfile = "social_lossy_mix",
    dirtyThreshold: float = 0.72,
    vObsPrecomputed: np.ndarray | None = None,
    outMs4Spectrograms: dict[str, np.ndarray] | None = None,
) -> tuple[list[ResidualBar], dict[int, float]]:
    """Render full graph via MuseScore 4.7.8 + Hall RIR once and score every measure via DTW NNLS."""
    empLoaded = store.loadCodecWeights(preset.name, codecProfile) if (store is not None and codecProfile != "none") else None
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
    vDry = computePhaseInvariantCqt(synDry, cqtCfg, tuning=synTuning)
    vWet = computePhaseInvariantCqt(synWet, cqtCfg, tuning=synTuning)
    barBounds = _barTimeBoundsFromGraph(graph)
    if not barBounds:
        return [], {}

    fsec = cqtCfg.frameDurationSec
    leadInSec = max(0.0, float(graph.leadInSec))
    leadInFrames = int(round(leadInSec / fsec)) if leadInSec > 0.005 else 0
    if leadInFrames >= vObs.shape[1] - 12:
        leadInFrames, leadInSec = 0, 0.0
    vObsEval = vObs[:, leadInFrames:]
    obsPts, synPts = _computeDtwFrameMapping(vObsEval, vDry, cqtCfg.binsPerOctave)
    if outMs4Spectrograms is not None and vDry.shape[1] > 0:
        outMs4Spectrograms["vSynDry"] = _warpMs4SpectrogramToObs(vDry, obsPts, synPts, vObs.shape[1], leadInFrames)
        outMs4Spectrograms["vSynWet"] = _warpMs4SpectrogramToObs(vWet, obsPts, synPts, vObs.shape[1], leadInFrames)

    return _scoreAlignedBarResiduals(
        barBounds, vObsEval, vDry, vWet, obsPts, synPts, weights,
        leadInSec, fsec, dirtyThreshold, store, runId,
    )


def _selectDirtySliceProposals(
    tree: RopeTree,
    preset: InstrumentationPreset,
    store: DeTailStore,
    adaptedPrior: OrchestrationPrior,
    vObsFull: np.ndarray,
    ccfg: CQTConfig,
    codecProfile: CodecProfile,
    maxDirtySlicesToRefine: int,
    hotDb: HotSpectralDB | None,
) -> tuple[list[RopeSlice], list[tuple[RopeSlice, str, list[NoteEvent]]]]:
    dynKey = "mf"
    for cProf in _codecFallbackOrder(codecProfile):
        candKey = dynamicStorageKey("mf", cProf)  # type: ignore[arg-type]
        if store.countTemplates(preset.name, candKey) > 0:
            dynKey = candKey
            break
    wSustain, keys, _, _ = store.loadBasisMatrix(preset.name, [i.id for i in preset.instruments], dynamic=dynKey)
    dirtyTargets = tree.getDirtySlicesPrioritized(limit=maxDirtySlicesToRefine)
    modifiedProposals: list[tuple[RopeSlice, str, list[NoteEvent]]] = []
    fsec = ccfg.frameDurationSec

    for s in dirtyTargets:
        tree.expandDepth(s.sliceIndex)
        sf0 = max(0, min(vObsFull.shape[1] - 1, int(round(s.startSec / fsec))))
        sf1 = max(sf0 + 2, min(vObsFull.shape[1], int(round(s.endSec / fsec))))
        cands = _proposeHybridSliceCandidates(
            s, preset, adaptedPrior, vObsFull[:, sf0:sf1], wSustain, keys, ccfg, hotDb=hotDb
        )
        if len(cands) <= 1:
            tree.updateSlice(s.sliceIndex, dirty=False)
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


def _writeSliceXmlPair(
    s: RopeSlice,
    cnotes: list[NoteEvent],
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    exportCfg: ExportConfig | None,
    tmp: Path,
) -> tuple[Path, Path, Path, Path]:
    localDur = max(0.5, s.endSec - s.startSec)
    nBarsS = max(1, s.endMeasure - s.startMeasure + 1)
    bpb = max(1, int(round(graph.timeSigNum * (4.0 / graph.timeSigDen))))
    localBpm = float(np.clip(60.0 * nBarsS * bpb / localDur, 36.0, 210.0))

    def _emit(notesIn: list[NoteEvent], tag: str) -> tuple[Path, Path]:
        loc = [
            n.model_copy(update={"onsetSec": round(max(0.0, n.onsetSec - s.startSec), 4), "offsetSec": round(min(localDur, max(0.04, n.offsetSec - s.startSec)), 4)})
            for n in notesIn if n.offsetSec > s.startSec + 0.02
        ]
        sg = CandidateNoteGraph(
            presetName=preset.name, durationSec=localDur, tempoBpm=localBpm,
            timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
            keyFifths=graph.keyFifths, keyMode=graph.keyMode, notes=loc,
            instrumentGains=graph.instrumentGains, mixerBypassed=graph.mixerBypassed,
        )
        xp, wp = tmp / f"s{s.sliceIndex:03d}_{tag}.musicxml", tmp / f"s{s.sliceIndex:03d}_{tag}.wav"
        writeMusicxmlScore(sg, preset, xp, title=f"Slice {s.sliceIndex} {tag}", exportCfg=exportCfg)
        return xp, wp

    bx, bw = _emit(s.notes, "base")
    cx, cw = _emit(cnotes, "cand")
    return bx, bw, cx, cw


def _verifyProposalsMonotonic(
    tree: RopeTree,
    modifiedProposals: list[tuple[RopeSlice, str, list[NoteEvent]]],
    graph: CandidateNoteGraph,
    fullAudio: np.ndarray,
    sampleRate: int,
    preset: InstrumentationPreset,
    hallProf: HallAcousticProfile,
    ccfg: CQTConfig,
    exportCfg: ExportConfig | None,
    musescorePath: Path | None,
    ffmpegPath: Path | None,
    codecProfile: CodecProfile,
    weights: np.ndarray,
    synTuning: float,
    residualBars: list[ResidualBar],
    renderMusesounds: bool,
) -> tuple[int, int, int]:
    if not modifiedProposals:
        return 0, 0, 0
    if not renderMusesounds:
        improved = 0
        for s, cname, cnotes in modifiedProposals:
            if cname == "dna_prior_hand_resplit":
                tree.updateSlice(s.sliceIndex, notes=cnotes, dirty=False, incrementIter=True)
                improved += 1
        return improved, 0, 0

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
            obsSeg = fullAudio[max(0, int(round(s.startSec * sampleRate))) : min(len(fullAudio), int(round(s.endSec * sampleRate)))]
            baseSyn, _ = applyForwardCodecFile(bw, codecProfile, sampleRate, ffmpegPath)
            candSyn, _ = applyForwardCodecFile(cw, codecProfile, sampleRate, ffmpegPath)
            rBase, _, _ = computeHallMatchedCqtResidual(obsSeg, baseSyn, hallProf, ccfg, codecWeights=weights, synTuningBins=synTuning)
            rCand, _, _ = computeHallMatchedCqtResidual(obsSeg, candSyn, hallProf, ccfg, codecWeights=weights, synTuningBins=synTuning)
            if rCand < rBase - 0.001 or (cname == "dna_prior_hand_resplit" and rCand <= rBase + 0.002):
                deltaR = max(0.0, rBase - rCand)
                tree.updateSlice(s.sliceIndex, notes=cnotes, cqtResidual=max(0.0, round(s.cqtResidual - deltaR, 5)), dirty=False, incrementIter=True)
                for idxRb, rb in enumerate(residualBars):
                    if s.startMeasure <= rb.measureNumber <= s.endMeasure:
                        updR = max(0.0, round(rb.cqtResidual - deltaR, 5))
                        residualBars[idxRb] = rb.model_copy(update={"cqtResidual": updR, "confidence": round(float(np.clip(1.0 - updR, 0.0, 1.0)), 4), "flagged": (updR >= 0.72)})
                slicesImproved += 1
            else:
                tree.updateSlice(s.sliceIndex, dirty=False, incrementIter=True)
                slicesKept += 1
    return slicesImproved, slicesKept, 1


def _propagateBarResidualsToTree(
    tree: RopeTree,
    allSlices: list[RopeSlice],
    barResMap: dict[int, float],
) -> tuple[float, int]:
    dirtyThresh = max(0.58, min(0.88, float(np.percentile(list(barResMap.values()), 75)))) if barResMap else 0.72
    for s in allSlices:
        vals = [barResMap[m] for m in range(s.startMeasure, s.endMeasure + 1) if m in barResMap]
        sRes = round(float(np.mean(vals)), 5) if vals else 0.70
        tree.updateSlice(s.sliceIndex, cqtResidual=sRes, dirty=(sRes >= dirtyThresh), incrementIter=True)
    meanSliceBefore = round(float(np.mean([s.cqtResidual for s in tree.allSlices()])), 5)
    return meanSliceBefore, tree.dirtyCount


def _buildHybridUpdatedGraph(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    finalNotes: list[NoteEvent],
    residualBars: list[ResidualBar],
    hallProf: HallAcousticProfile,
) -> CandidateNoteGraph:
    counts: dict[str, int] = {inst.id: 0 for inst in preset.instruments}
    for n in finalNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return graph.model_copy(
        update={
            "notes": finalNotes,
            "notesPerInstrument": counts,
            "residualBars": residualBars,
            "hallProfile": hallProf.model_dump(),
        }
    )


def _meanBarResidual(residualBars: list[ResidualBar]) -> float:
    return round(float(np.mean([rb.cqtResidual for rb in residualBars])), 5) if residualBars else 0.0


def runHybridRopetreeDnaLoop(
    graph: CandidateNoteGraph,
    fullAudio: np.ndarray,
    sampleRate: int,
    preset: InstrumentationPreset,
    store: DeTailStore,
    adaptedPrior: OrchestrationPrior,
    hall: HallAcousticProfile | None = None,
    cqtCfg: CQTConfig | None = None,
    ropeCfg: RopeTreeConfig | None = None,
    exportCfg: ExportConfig | None = None,
    runId: str | None = None,
    musescorePath: Path | None = None,
    ffmpegPath: Path | None = None,
    codecProfile: CodecProfile = "social_lossy_mix",
    maxDirtySlicesToRefine: int = 4,
    renderMusesounds: bool = True,
    hotDb: HotSpectralDB | None = None,
    outMs4Spectrograms: dict[str, np.ndarray] | None = None,
) -> tuple[CandidateNoteGraph, list[ResidualBar], HybridRopeLoopReport]:
    """Closed-Loop Adaptive Rope-Tree + DNA-Adapted Prior + MuseSounds Core + Hall RT60."""
    ccfg, rcfg = cqtCfg or CQTConfig(), ropeCfg or RopeTreeConfig()
    hallProf = hall or estimateHallAcoustics(fullAudio, sampleRate=sampleRate, cqtCfg=ccfg)
    tree = partitionGraphIntoRopeTree(graph=graph, audio=fullAudio, sampleRate=sampleRate, preset=preset, ropeCfg=rcfg)
    allSlices = tree.allSlices()
    if not allSlices:
        return graph, [], HybridRopeLoopReport(0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, adaptedPrior.chromaticTolerance)

    vObsFull = hotDb.vCqt if hotDb is not None else computePhaseInvariantCqt(fullAudio, ccfg, tuning=hallProf.tuningBins)
    synTuning = store.loadSynTuningBins(preset.name)
    empLoaded = store.loadCodecWeights(preset.name, codecProfile) if codecProfile != "none" else None
    weights = computeCodecCqtWeights(ccfg, codecProfile, empiricalWeights=(empLoaded[0] if empLoaded else None))

    residualBars: list[ResidualBar] = []
    barResMap: dict[int, float] = {}
    rendersExecuted = 0
    if renderMusesounds:
        residualBars, barResMap = evaluateFullGraphMusesoundsResiduals(
            graph, fullAudio, sampleRate, preset, hallProf, ccfg,
            exportCfg=exportCfg, store=store, runId=runId, musescorePath=musescorePath,
            ffmpegPath=ffmpegPath, codecProfile=codecProfile, dirtyThreshold=0.72,
            vObsPrecomputed=vObsFull, outMs4Spectrograms=outMs4Spectrograms,
        )
        rendersExecuted = 1

    meanBarBefore = _meanBarResidual(residualBars)
    meanSliceBefore, dirtyInitial = _propagateBarResidualsToTree(tree, allSlices, barResMap)
    dirtyTargets, modifiedProposals = _selectDirtySliceProposals(
        tree, preset, store, adaptedPrior, vObsFull, ccfg, codecProfile, maxDirtySlicesToRefine, hotDb
    )
    slicesImproved, slicesKept, verifyRenders = _verifyProposalsMonotonic(
        tree, modifiedProposals, graph, fullAudio, sampleRate, preset, hallProf,
        ccfg, exportCfg, musescorePath, ffmpegPath, codecProfile, weights, synTuning, residualBars, renderMusesounds
    )
    finalNotes = tree.flattenNotes() if slicesImproved > 0 else [n.model_copy() for n in graph.notes]
    updatedGraph = _buildHybridUpdatedGraph(graph, preset, finalNotes, residualBars, hallProf)
    meanBarAfter = _meanBarResidual(residualBars)
    meanSliceAfter = round(float(np.mean([s.cqtResidual for s in tree.allSlices()])), 5)
    rep = HybridRopeLoopReport(
        len(residualBars), len(allSlices), dirtyInitial, len(dirtyTargets),
        slicesImproved, slicesKept, meanBarBefore, meanBarAfter,
        meanSliceBefore, meanSliceAfter, rendersExecuted + verifyRenders, round(adaptedPrior.chromaticTolerance, 4),
    )
    return updatedGraph, residualBars, rep
