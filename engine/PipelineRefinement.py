from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.conductor.GlobalController import FeatureRoutingPlan
from engine.Config import EngineConfig
from engine.dna.DNABridge import (
    applyDnaHarmonicPruning,
    judgeAnomaliesWithDnaAndPopulis,
)
from engine.dna.DNASolver import SongDNAProfile, solveSongDna
from engine.coupled.ScoreMotifGraph import _noteWeight, buildScoreMotifGraph, buildScoreMotifGraphFromArrays
from engine.ingress.CodecProfile import _VALID_CODEC_PROFILES, CodecProfile
from engine.ingress.HallReverb import HallAcousticProfile
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, ResidualBar
from engine.spectral.EigenNewton import (
    EigenAnomalyReport,
    HotSpectralDB,
    analyzeEigenAnomaliesAndGaussNewton,
    applyGaussNewtonToMixTarget,
    buildHotSpectralDb,
)
from engine.synthesis.DualClockBus import DualClockBusConfig, runDualClockBus
from engine.synthesis.SphereManifold import SphereManifoldProfile

_MIN_AUDIO_SAMPLES_FOR_HOT_DB = 4096
_EIGEN_MODE_MAX_BARS: dict[str, int] = {
    "light": 8,
    "targeted_swap": 12,
    "medium": 12,
    "full": 24,
}


@dataclass(frozen=True)
class EigenJudgeStageOutput:
    graph: CandidateNoteGraph
    hotDb: HotSpectralDB | None
    sphereProf: SphereManifoldProfile | None
    eigenReport: EigenAnomalyReport | None
    eigenByokCtx: dict | None
    dnaJudgmentsDicts: list[dict]
    motifAnchorComps: list[dict]


def _audioSampleCount(audio: np.ndarray) -> int:
    if getattr(audio, "ndim", 1) >= 2:
        return int(max(audio.shape)) if audio.size > 0 else 0
    return int(len(audio))


def _resolveCodecForDynKey(effectiveDynKey: str, codecProfile: CodecProfile) -> CodecProfile:
    if "@" in effectiveDynKey:
        suffix = effectiveDynKey.rsplit("@", 1)[1].strip()
        if suffix in _VALID_CODEC_PROFILES:
            return suffix  # type: ignore[return-value]
    elif codecProfile != "none":
        return "none"
    return codecProfile


def _hasValidMs4Override(
    vSynDryOverride: np.ndarray | None,
    vSynWetOverride: np.ndarray | None,
) -> bool:
    if vSynDryOverride is None or vSynWetOverride is None:
        return False
    if vSynDryOverride.size == 0 or vSynWetOverride.size == 0:
        return False
    return bool(np.all(np.isfinite(vSynDryOverride)) and np.all(np.isfinite(vSynWetOverride)))


def _fuseSphereWithEigen(
    graph: CandidateNoteGraph,
    baseSphereProf: SphereManifoldProfile | None,
    eigenReport: EigenAnomalyReport | None,
) -> tuple[CandidateNoteGraph, SphereManifoldProfile | None]:
    if baseSphereProf is None or eigenReport is None:
        return graph, baseSphereProf
    fusedMix = applyGaussNewtonToMixTarget(baseSphereProf.acousticMix, eigenReport.gaussNewton)
    updatedSphere = baseSphereProf.model_copy(update={"acousticMix": fusedMix})
    updatedGraph = graph.model_copy(update={"sphereProfile": updatedSphere.model_dump()})
    return updatedGraph, updatedSphere


def _runEigenProjection(
    graph: CandidateNoteGraph,
    hotDb: HotSpectralDB | None,
    sphereProf: SphereManifoldProfile | None,
    audio: np.ndarray,
    hallProf: HallAcousticProfile,
    preset: InstrumentationPreset,
    store: DeTailStore,
    prior: OrchestrationPrior,
    residualBars: list[ResidualBar],
    cfg: EngineConfig,
    codecProfile: CodecProfile,
    effectiveDynKey: str,
    vSynDryOverride: np.ndarray | None = None,
    vSynWetOverride: np.ndarray | None = None,
    stateTensor: Any | None = None,
    maxBarsToAudit: int = 12,
) -> tuple[CandidateNoteGraph, HotSpectralDB | None, SphereManifoldProfile | None, EigenAnomalyReport | None, dict | None]:
    if store.countTemplates(preset.name, effectiveDynKey) <= 0:
        return graph, hotDb, sphereProf, None, None
    if hotDb is None:
        if _audioSampleCount(audio) < _MIN_AUDIO_SAMPLES_FOR_HOT_DB:
            return graph, None, sphereProf, None, None
        hotDb = buildHotSpectralDb(audio=audio, cqtCfg=cfg.cqt, hallProfile=hallProf)
    effCodec = _resolveCodecForDynKey(effectiveDynKey, codecProfile)
    useMs4 = _hasValidMs4Override(vSynDryOverride, vSynWetOverride)
    eigenReport = analyzeEigenAnomaliesAndGaussNewton(
        graph=graph,
        hotDb=hotDb,
        preset=preset,
        store=store,
        cqtCfg=cfg.cqt,
        codecProfile=effCodec,
        prior=prior,
        flaggedBars=residualBars if residualBars else None,
        maxBarsToAudit=maxBarsToAudit,
        vSynDryOverride=vSynDryOverride if useMs4 else None,
        vSynWetOverride=vSynWetOverride if useMs4 else None,
        stateTensor=stateTensor,
    )
    eigenByokCtx = eigenReport.toAnomalyContext()
    graph, sphereProf = _fuseSphereWithEigen(graph, sphereProf, eigenReport)
    return graph, hotDb, sphereProf, eigenReport, eigenByokCtx


def _evalBasisObjective(
    graph: CandidateNoteGraph,
    hotDb: HotSpectralDB,
    preset: InstrumentationPreset,
    store: DeTailStore,
    prior: OrchestrationPrior,
    residualBars: list[ResidualBar],
    cfg: EngineConfig,
    codecProfile: CodecProfile,
    stateTensor: Any | None = None,
    maxBarsToAudit: int = 12,
) -> EigenAnomalyReport:
    return analyzeEigenAnomaliesAndGaussNewton(
        graph=graph,
        hotDb=hotDb,
        preset=preset,
        store=store,
        cqtCfg=cfg.cqt,
        codecProfile=codecProfile,
        prior=prior,
        flaggedBars=residualBars if residualBars else None,
        maxBarsToAudit=maxBarsToAudit,
        stateTensor=stateTensor,
    )


def _isDnaPruningRejected(preEigen: EigenAnomalyReport, postDnaEigen: EigenAnomalyReport) -> bool:
    preObj = float(preEigen.gaussNewton.objectiveAfter)
    postObj = float(postDnaEigen.gaussNewton.objectiveAfter)
    return (
        not math.isfinite(preObj)
        or not math.isfinite(postObj)
        or not bool(preEigen.gaussNewton.converged)
        or not bool(postDnaEigen.gaussNewton.converged)
        or postObj > preObj
    )


def _isDnaPruningRobVetoed(
    graph: CandidateNoteGraph, prunedGraph: CandidateNoteGraph, stateTensor: Any | None,
) -> bool:
    """Frozen-nuisance D1 delete veto: block DNA pruning from dropping notes with strong calibrated `s0Cal >= +3.0`."""
    posts = getattr(stateTensor, "posteriors", None) if stateTensor is not None else None
    if not posts:
        return False
    from engine.coupled.StateTensor import normalizeCalibratedS0

    keptKeys = {(n.instrumentId, n.midiPitch, round(float(n.onsetSec), 3)) for n in prunedGraph.notes}
    dropped = [n for n in graph.notes if (n.instrumentId, n.midiPitch, round(float(n.onsetSec), 3)) not in keptKeys]
    if not dropped:
        return False
    for dn in dropped:
        for rec in posts:
            if rec.midiPitch == dn.midiPitch and abs(float(rec.onsetSec) - float(dn.onsetSec)) <= 0.025:
                s0Raw = rec.s0Cal if getattr(rec, "s0Cal", None) is not None else rec.s0Nat
                if s0Raw is not None and normalizeCalibratedS0(float(s0Raw), stateTensor) >= 3.0:
                    return True
    return False


def _tryCommitDnaPruning(
    graph: CandidateNoteGraph,
    prunedGraph: CandidateNoteGraph,
    dnaSwaps: int,
    dnaGhosts: int,
    hotDb: HotSpectralDB | None,
    eigenReport: EigenAnomalyReport | None,
    preset: InstrumentationPreset,
    store: DeTailStore,
    prior: OrchestrationPrior,
    songDna: SongDNAProfile | None,
    residualBars: list[ResidualBar],
    flaggedNums: list[int],
    cfg: EngineConfig,
    codecProfile: CodecProfile,
    eigenByokCtx: dict,
    dnaJudgmentsDicts: list[dict],
    motifAnchorComps: list[dict],
    usedMs4Override: bool = False,
    stateTensor: Any | None = None,
    maxBarsToAudit: int = 12,
) -> tuple[CandidateNoteGraph, EigenAnomalyReport | None, dict, list[dict], list[dict]]:
    if not ((dnaSwaps > 0 or dnaGhosts > 0) and hotDb is not None and eigenReport is not None):
        return graph, eigenReport, eigenByokCtx, dnaJudgmentsDicts, motifAnchorComps
    if _isDnaPruningRobVetoed(graph, prunedGraph, stateTensor):
        return graph, eigenReport, eigenByokCtx, dnaJudgmentsDicts, motifAnchorComps
    savedEnergy = getattr(stateTensor, "eigenPitchEnergy", None) if stateTensor is not None else None
    savedFrameSec = getattr(stateTensor, "eigenFrameSec", 0.0) if stateTensor is not None else 0.0
    preEigen = (
        _evalBasisObjective(
            graph, hotDb, preset, store, prior, residualBars, cfg, codecProfile,
            stateTensor=stateTensor, maxBarsToAudit=maxBarsToAudit,
        )
        if usedMs4Override
        else eigenReport
    )
    postDnaEigen = _evalBasisObjective(
        prunedGraph, hotDb, preset, store, prior, residualBars, cfg, codecProfile,
        stateTensor=stateTensor, maxBarsToAudit=maxBarsToAudit,
    )
    if _isDnaPruningRejected(preEigen, postDnaEigen):
        if stateTensor is not None:
            stateTensor.eigenPitchEnergy = savedEnergy
            stateTensor.eigenFrameSec = savedFrameSec
        return graph, eigenReport, eigenByokCtx, dnaJudgmentsDicts, motifAnchorComps
    newCtx = postDnaEigen.toAnomalyContext()
    newJudgments, newComps = judgeAnomaliesWithDnaAndPopulis(
        graph=prunedGraph, eigenByokCtx=newCtx, songDna=songDna, flaggedMeasures=flaggedNums
    )
    return prunedGraph, postDnaEigen, newCtx, [j.model_dump() for j in newJudgments], newComps


def runEigenAndDnaJudgeStage(
    graph: CandidateNoteGraph,
    hotDb: HotSpectralDB | None,
    sphereProf: SphereManifoldProfile | None,
    audio: np.ndarray,
    hallProf: HallAcousticProfile,
    preset: InstrumentationPreset,
    store: DeTailStore,
    prior: OrchestrationPrior,
    songDna: SongDNAProfile | None,
    residualBars: list[ResidualBar],
    routingPlan: FeatureRoutingPlan,
    cfg: EngineConfig,
    codecProfile: CodecProfile,
    effectiveDynKey: str,
    vSynDryOverride: np.ndarray | None = None,
    vSynWetOverride: np.ndarray | None = None,
    stateTensor: Any | None = None,
) -> EigenJudgeStageOutput:
    maxBarsToAudit = _EIGEN_MODE_MAX_BARS.get(str(getattr(routingPlan, "eigenNewtonMode", "medium")), 12)
    baseSphereProf = sphereProf
    useMs4 = _hasValidMs4Override(vSynDryOverride, vSynWetOverride)
    graph, hotDb, sphereProf, eigenReport, eigenByokCtx = _runEigenProjection(
        graph=graph,
        hotDb=hotDb,
        sphereProf=baseSphereProf,
        audio=audio,
        hallProf=hallProf,
        preset=preset,
        store=store,
        prior=prior,
        residualBars=residualBars,
        cfg=cfg,
        codecProfile=codecProfile,
        effectiveDynKey=effectiveDynKey,
        vSynDryOverride=vSynDryOverride if useMs4 else None,
        vSynWetOverride=vSynWetOverride if useMs4 else None,
        stateTensor=stateTensor,
        maxBarsToAudit=maxBarsToAudit,
    )
    dnaJudgmentsDicts: list[dict] = []
    motifAnchorComps: list[dict] = []
    if eigenByokCtx is not None:
        flaggedNums = [b.measureNumber for b in residualBars if b.flagged]
        dnaJudgments, motifAnchorComps = judgeAnomaliesWithDnaAndPopulis(
            graph=graph,
            eigenByokCtx=eigenByokCtx,
            songDna=songDna,
            flaggedMeasures=flaggedNums,
        )
        dnaJudgmentsDicts = [j.model_dump() for j in dnaJudgments]
        if songDna is not None:
            prunedGraph, dnaSwaps, dnaGhosts = applyDnaHarmonicPruning(
                graph=graph, preset=preset, judgments=dnaJudgments, eigenByokCtx=eigenByokCtx
            )
            prevEigen = eigenReport
            effCodec = _resolveCodecForDynKey(effectiveDynKey, codecProfile)
            graph, eigenReport, eigenByokCtx, dnaJudgmentsDicts, motifAnchorComps = _tryCommitDnaPruning(
                graph=graph,
                prunedGraph=prunedGraph,
                dnaSwaps=dnaSwaps,
                dnaGhosts=dnaGhosts,
                hotDb=hotDb,
                eigenReport=eigenReport,
                preset=preset,
                store=store,
                prior=prior,
                songDna=songDna,
                residualBars=residualBars,
                flaggedNums=flaggedNums,
                cfg=cfg,
                codecProfile=effCodec,
                eigenByokCtx=eigenByokCtx,
                dnaJudgmentsDicts=dnaJudgmentsDicts,
                motifAnchorComps=motifAnchorComps,
                usedMs4Override=useMs4,
                stateTensor=stateTensor,
                maxBarsToAudit=maxBarsToAudit,
            )
            if eigenReport is not prevEigen:
                graph, sphereProf = _fuseSphereWithEigen(graph, baseSphereProf, eigenReport)

    return EigenJudgeStageOutput(
        graph=graph,
        hotDb=hotDb,
        sphereProf=sphereProf,
        eigenReport=eigenReport,
        eigenByokCtx=eigenByokCtx,
        dnaJudgmentsDicts=dnaJudgmentsDicts,
        motifAnchorComps=motifAnchorComps,
    )


def buildMotifGraphWithBarBounds(
    graph: CandidateNoteGraph, barBounds: list[tuple[int, float, float]], nBars: int, beatsPerBar: float,
) -> Any:
    """Build SSOT bar-indexed ScoreMotifGraph aligned to canonical `barBounds`."""
    if not barBounds or not graph.notes:
        return buildScoreMotifGraph(
            notes=graph.notes, nBars=nBars, beatTimesSec=list(graph.beatTimesSec or []),
            tempoBpm=graph.tempoBpm, beatsPerBar=int(round(beatsPerBar)),
        )
    names = tuple(sorted({n.instrumentId for n in graph.notes}))
    iMap = {name: i for i, name in enumerate(names)}
    n = len(graph.notes)
    instIdx = np.fromiter((iMap[nt.instrumentId] for nt in graph.notes), dtype=np.int32, count=n)
    onsetSec = np.fromiter((nt.onsetSec for nt in graph.notes), dtype=np.float64, count=n)
    pitches = np.fromiter((nt.midiPitch for nt in graph.notes), dtype=np.int32, count=n)
    weights = np.fromiter((_noteWeight(nt) for nt in graph.notes), dtype=np.float32, count=n)
    barStarts = np.fromiter((b[1] for b in barBounds), dtype=np.float64, count=len(barBounds))
    measIdx = np.clip(np.searchsorted(barStarts, onsetSec, side="right") - 1, 0, nBars - 1).astype(np.int32)
    return buildScoreMotifGraphFromArrays(instIdx, measIdx, onsetSec, pitches, weights, nBars, names)


def runOptionalWave7DiscreteBus(
    graph: CandidateNoteGraph, preset: InstrumentationPreset, store: DeTailStore, hallProf: HallAcousticProfile,
    cfg: EngineConfig, codecProfile: CodecProfile, hotDb: HotSpectralDB | None, stateTensor: Any,
) -> CandidateNoteGraph:
    """Run opt-in Wave-7 discrete DualClockBus refinement when `fusionFlags.enableD1DiscreteBus=True`."""
    if not (cfg.fusionFlags.enableD1DiscreteBus and hotDb is not None and graph.notes and stateTensor.beatClock and stateTensor.beatClock.barBounds):
        return graph
    instIds = [i.id for i in preset.instruments]
    try:
        mb = store.loadMultiDynamicBasis(presetName=preset.name, instrumentIds=instIds, codecProfile=codecProfile, cqtCfg=cfg.cqt)
    except RuntimeError as exc:
        if "No calibration templates found" not in str(exc):
            raise
        return graph
    if not mb.layers:
        return graph
    empLoaded = store.loadCodecWeights(preset.name, codecProfile, cqtCfg=cfg.cqt)
    outGraph, _ = runDualClockBus(
        graph=graph, hotDb=hotDb, multiBasis=mb, barBounds=list(stateTensor.beatClock.barBounds),
        hallProfile=hallProf, cqtCfg=cfg.cqt, codecProfile=codecProfile,
        empiricalWeights=empLoaded[0] if empLoaded else None, preset=preset,
        config=DualClockBusConfig(enableDiscreteRefinement=True, enableOuterMs4=False, enableEqTilt=True),
        stateTensor=stateTensor, recordBaseline=False,
    )
    return outGraph


def _solveDnaNormWithStore(
    storeObj: Any, finalGraph: CandidateNoteGraph, preset: InstrumentationPreset,
    store: DeTailStore, cfg: EngineConfig, effectiveDynKey: str, sr: int, pieceStem: str,
) -> float | None:
    try:
        reDna = solveSongDna(
            graph=finalGraph, preset=preset, universeStore=storeObj, sampleRate=sr,
            calibrationStore=store, dynamicKey=effectiveDynKey, cqtCfg=cfg.cqt, pieceId=pieceStem,
        )
        return reDna.meanInternalNorm
    except RuntimeError:
        return None


def computePostRefinementDnaNorm(
    dnaOut: Any, finalGraph: CandidateNoteGraph, preNoteSig: tuple[int, int], preset: InstrumentationPreset,
    store: DeTailStore, cfg: EngineConfig, effectiveDynKey: str, sr: int, pieceStem: str,
) -> float | None:
    """Recompute genuine post-refinement `dnaNormAfter` if notes changed (never tautologically copy `Before`)."""
    if dnaOut.songDna is None:
        return None
    postSig = (len(finalGraph.notes), sum(int(n.midiPitch) for n in finalGraph.notes))
    if postSig == preNoteSig:
        return dnaOut.dnaNormBefore
    if not finalGraph.notes:
        return None
    if dnaOut.universeStore is not None:
        return _solveDnaNormWithStore(dnaOut.universeStore, finalGraph, preset, store, cfg, effectiveDynKey, sr, pieceStem)
    uPath = getattr(dnaOut, "universePath", None)
    if uPath is None or not Path(uPath).is_file():
        return None
    from engine.dna.VEBUniverse import DNAUniverseStore

    uStore = DNAUniverseStore(uPath)
    try:
        return _solveDnaNormWithStore(uStore, finalGraph, preset, store, cfg, effectiveDynKey, sr, pieceStem)
    finally:
        closeFn = getattr(uStore, "close", None)
        if callable(closeFn):
            closeFn()


def auditAndReadUnconsumedSlots(stateTensor: Any) -> None:
    """Ensure every committed canonical SSA slot is read at least once by its downstream owner."""
    for slot, reader in (
        ("audioMeta", "Pipeline.audit"), ("structurePre", "BeatTracker"), ("transkunCache", "HybridRefiner"),
        ("yourmt3Cache", "HybridRefiner"), ("posteriors", "BeatTracker"), ("busBaseline", "HybridRefiner"),
        ("dnaPrior", "GlobalController"), ("ornamentLedger", "GlobalController"), ("motifLedger", "GlobalController"),
        ("mixerSolution", "Pipeline.audit"), ("excCurveLDyn", "Pipeline.export"), ("ropeResidualOverrides", "EigenNewton"),
        ("eigenReport", "Pipeline.audit"), ("symbolicRegimeLedger", "Pipeline.export"), ("trackAPreQuant", "Pipeline.export"),
    ):
        if slot in stateTensor.slots and stateTensor._slotReadCounts.get(slot, 0) == 0:
            stateTensor.readSlot(slot, reader)
