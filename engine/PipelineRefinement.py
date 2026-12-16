from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.conductor.GlobalController import FeatureRoutingPlan
from engine.Config import EngineConfig
from engine.dna.DNABridge import (
    applyDnaHarmonicPruning,
    judgeAnomaliesWithDnaAndPopulis,
)
from engine.dna.DNASolver import SongDNAProfile, solveSongDna
from engine.dna.VEBUniverse import DNAUniverseStore
from engine.ingress.CodecProfile import CodecProfile
from engine.ingress.HallReverb import HallAcousticProfile
from engine.refiner.LLMClient import BYOKCallReceipt, refineGraphByok
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, ResidualBar
from engine.spectral.EigenNewton import (
    EigenAnomalyReport,
    HotSpectralDB,
    analyzeEigenAnomaliesAndGaussNewton,
    applyGaussNewtonToMixTarget,
    buildHotSpectralDb,
)
from engine.synthesis.SphereManifold import SphereManifoldProfile


@dataclass
class EigenJudgeStageOutput:
    graph: CandidateNoteGraph
    hotDb: HotSpectralDB | None
    sphereProf: SphereManifoldProfile | None
    eigenReport: EigenAnomalyReport | None
    eigenByokCtx: dict | None
    dnaJudgmentsDicts: list[dict]
    motifAnchorComps: list[dict]


@dataclass
class ByokStageOutput:
    graph: CandidateNoteGraph
    songDna: SongDNAProfile | None
    eigenReport: EigenAnomalyReport | None
    byokProviderUsed: str | None
    refinerPatches: int
    byokReceipts: list[BYOKCallReceipt]
    dnaOvercorrectionsBlocked: int
    dnaNormAfter: float | None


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
) -> tuple[CandidateNoteGraph, HotSpectralDB | None, SphereManifoldProfile | None, EigenAnomalyReport | None, dict | None]:
    if store.countTemplates(preset.name, effectiveDynKey) <= 0:
        return graph, hotDb, sphereProf, None, None
    if hotDb is None:
        hotDb = buildHotSpectralDb(audio=audio, cqtCfg=cfg.cqt, hallProfile=hallProf)
    eigenReport = analyzeEigenAnomaliesAndGaussNewton(
        graph=graph,
        hotDb=hotDb,
        preset=preset,
        store=store,
        cqtCfg=cfg.cqt,
        codecProfile=codecProfile,
        prior=prior,
        flaggedBars=residualBars if residualBars else None,
        vSynDryOverride=vSynDryOverride,
        vSynWetOverride=vSynWetOverride,
        stateTensor=stateTensor,
    )
    eigenByokCtx = eigenReport.toByokContext()
    if sphereProf is not None:
        fusedMix = applyGaussNewtonToMixTarget(sphereProf.acousticMix, eigenReport.gaussNewton)
        sphereProf = sphereProf.model_copy(update={"acousticMix": fusedMix})
        graph = graph.model_copy(update={"sphereProfile": sphereProf.model_dump()})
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
    )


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
) -> tuple[CandidateNoteGraph, EigenAnomalyReport | None, dict, list[dict], list[dict]]:
    if not ((dnaSwaps > 0 or dnaGhosts > 0) and hotDb is not None and eigenReport is not None):
        return graph, eigenReport, eigenByokCtx, dnaJudgmentsDicts, motifAnchorComps
    preObj = (
        _evalBasisObjective(graph, hotDb, preset, store, prior, residualBars, cfg, codecProfile).gaussNewton.objectiveAfter
        if usedMs4Override
        else eigenReport.gaussNewton.objectiveAfter
    )
    postDnaEigen = _evalBasisObjective(prunedGraph, hotDb, preset, store, prior, residualBars, cfg, codecProfile)
    if postDnaEigen.gaussNewton.objectiveAfter > preObj + 0.004:
        return graph, eigenReport, eigenByokCtx, dnaJudgmentsDicts, motifAnchorComps
    newCtx = postDnaEigen.toByokContext()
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
    _ = routingPlan  # R4: preserve eigenByokCtx["missing_note_candidates"] (no targeted_swap wipe)
    graph, hotDb, sphereProf, eigenReport, eigenByokCtx = _runEigenProjection(
        graph=graph,
        hotDb=hotDb,
        sphereProf=sphereProf,
        audio=audio,
        hallProf=hallProf,
        preset=preset,
        store=store,
        prior=prior,
        residualBars=residualBars,
        cfg=cfg,
        codecProfile=codecProfile,
        effectiveDynKey=effectiveDynKey,
        vSynDryOverride=vSynDryOverride,
        vSynWetOverride=vSynWetOverride,
        stateTensor=stateTensor,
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
        prunedGraph, dnaSwaps, dnaGhosts = applyDnaHarmonicPruning(
            graph=graph, preset=preset, judgments=dnaJudgments, eigenByokCtx=eigenByokCtx
        )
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
            codecProfile=codecProfile,
            eigenByokCtx=eigenByokCtx,
            dnaJudgmentsDicts=dnaJudgmentsDicts,
            motifAnchorComps=motifAnchorComps,
            usedMs4Override=(vSynDryOverride is not None and vSynWetOverride is not None),
        )

    return EigenJudgeStageOutput(
        graph=graph,
        hotDb=hotDb,
        sphereProf=sphereProf,
        eigenReport=eigenReport,
        eigenByokCtx=eigenByokCtx,
        dnaJudgmentsDicts=dnaJudgmentsDicts,
        motifAnchorComps=motifAnchorComps,
    )


def _evaluateByokGaussNewton(
    preByokGraph: CandidateNoteGraph,
    refinedGraph: CandidateNoteGraph,
    noteStructuralChange: bool,
    hotDb: HotSpectralDB | None,
    eigenReport: EigenAnomalyReport | None,
    preset: InstrumentationPreset,
    store: DeTailStore,
    prior: OrchestrationPrior,
    residualBars: list[ResidualBar],
    cfg: EngineConfig,
    codecProfile: CodecProfile,
    usedMs4Override: bool = False,
) -> tuple[bool, str, EigenAnomalyReport | None]:
    if not (noteStructuralChange and hotDb is not None and eigenReport is not None):
        return False, "", eigenReport
    preObj = (
        _evalBasisObjective(preByokGraph, hotDb, preset, store, prior, residualBars, cfg, codecProfile).gaussNewton.objectiveAfter
        if usedMs4Override
        else eigenReport.gaussNewton.objectiveAfter
    )
    postEigen = _evalBasisObjective(refinedGraph, hotDb, preset, store, prior, residualBars, cfg, codecProfile)
    if postEigen.gaussNewton.objectiveAfter > preObj + 0.002:
        reason = f"gauss_newton_regressed ({preObj:.5f} -> {postEigen.gaussNewton.objectiveAfter:.5f})"
        return True, reason, eigenReport
    return False, "", postEigen


def _commitByokWithDna(
    preByokGraph: CandidateNoteGraph,
    refinedGraph: CandidateNoteGraph,
    refinerReport,
    noteStructuralChange: bool,
    gnRegressed: bool,
    rollbackReason: str,
    songDna: SongDNAProfile,
    universeStore: DNAUniverseStore,
    byokReceipts: list[BYOKCallReceipt],
    preset: InstrumentationPreset,
    audio: np.ndarray,
    sr: int,
    store: DeTailStore,
    effectiveDynKey: str,
    pieceStem: str,
    cfg: EngineConfig,
) -> tuple[CandidateNoteGraph, int, float | None, SongDNAProfile, bool]:
    preByokDna = songDna
    if noteStructuralChange:
        preByokDna = solveSongDna(
            graph=preByokGraph,
            preset=preset,
            universeStore=universeStore,
            audio=audio,
            sampleRate=sr,
            calibrationStore=store,
            dynamicKey=effectiveDynKey,
            cqtCfg=cfg.cqt,
            pieceId=pieceStem,
            topK=cfg.dna.topKMatches,
            vebKeyRadius=cfg.dna.vebCandidateRadius,
        )
    postDna = solveSongDna(
        graph=refinedGraph,
        preset=preset,
        universeStore=universeStore,
        audio=audio,
        sampleRate=sr,
        calibrationStore=store,
        dynamicKey=effectiveDynKey,
        cqtCfg=cfg.cqt,
        pieceId=pieceStem,
        topK=cfg.dna.topKMatches,
        vebKeyRadius=cfg.dna.vebCandidateRadius,
    )
    unauthorizedDrop = len(refinedGraph.notes) < (
        len(preByokGraph.notes) - refinerReport.spuriousNotesDeleted
    )
    dnaRegressed = noteStructuralChange and (
        postDna.meanInternalNorm > preByokDna.meanInternalNorm + 0.015
    )
    if dnaRegressed and not rollbackReason:
        rollbackReason = f"dna_norm_regressed ({preByokDna.meanInternalNorm:.4f} -> {postDna.meanInternalNorm:.4f})"
    if unauthorizedDrop and not rollbackReason:
        rollbackReason = "unauthorized_note_drop"
    if unauthorizedDrop or gnRegressed or dnaRegressed:
        if byokReceipts:
            byokReceipts[-1] = byokReceipts[-1].model_copy(
                update={"rollbackTriggered": True, "rollbackReason": rollbackReason}
            )
        return (
            preByokGraph.model_copy(update={"expressions": refinedGraph.expressions}),
            refinerReport.expressionsAdded,
            songDna.meanInternalNorm,
            songDna,
            True,
        )
    return refinedGraph, refinerReport.totalApplied, postDna.meanInternalNorm, postDna, False


def _commitByokWithoutDna(
    preByokGraph: CandidateNoteGraph,
    refinedGraph: CandidateNoteGraph,
    refinerReport,
    gnRegressed: bool,
    rollbackReason: str,
    byokReceipts: list[BYOKCallReceipt],
) -> tuple[CandidateNoteGraph, int, bool]:
    unauthorizedDrop = len(refinedGraph.notes) < (
        len(preByokGraph.notes) - refinerReport.spuriousNotesDeleted
    )
    if not unauthorizedDrop and not gnRegressed:
        return refinedGraph, refinerReport.totalApplied, False
    if byokReceipts:
        byokReceipts[-1] = byokReceipts[-1].model_copy(
            update={
                "rollbackTriggered": True,
                "rollbackReason": rollbackReason or "unauthorized_note_drop",
            }
        )
    return (
        preByokGraph.model_copy(update={"expressions": refinedGraph.expressions}),
        refinerReport.expressionsAdded,
        True,
    )


def runByokRefinerStage(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    cfg: EngineConfig,
    songDna: SongDNAProfile | None,
    universeStore: DNAUniverseStore | None,
    hotDb: HotSpectralDB | None,
    eigenReport: EigenAnomalyReport | None,
    eigenByokCtx: dict | None,
    dnaJudgmentsDicts: list[dict],
    motifAnchorComps: list[dict],
    residualBars: list[ResidualBar],
    audio: np.ndarray,
    sr: int,
    store: DeTailStore,
    prior: OrchestrationPrior,
    codecProfile: CodecProfile,
    effectiveDynKey: str,
    pieceStem: str,
    usedMs4Override: bool = False,
) -> ByokStageOutput:
    if not cfg.refiner.enabled:
        return ByokStageOutput(
            graph=graph,
            songDna=songDna,
            eigenReport=eigenReport,
            byokProviderUsed=None,
            refinerPatches=0,
            byokReceipts=[],
            dnaOvercorrectionsBlocked=0,
            dnaNormAfter=songDna.meanInternalNorm if songDna is not None else None,
        )

    preByokGraph = graph
    byokReceipts: list[BYOKCallReceipt] = []
    refinedGraph, refinerReport, byokProviderUsed = refineGraphByok(
        graph=graph,
        preset=preset,
        refinerCfg=cfg.refiner,
        songDna=songDna,
        eigenAnomalies=eigenByokCtx,
        dnaHarmonicJudgments=dnaJudgmentsDicts,
        motifAnchorComparisons=motifAnchorComps,
        receiptOut=byokReceipts,
    )
    noteStructuralChange = any(
        (
            refinerReport.inpaintedNotesAdded > 0,
            refinerReport.spuriousNotesDeleted > 0,
            refinerReport.rangeFixesApplied > 0,
            refinerReport.pairedSwapsApplied > 0,
        )
    )
    preByokEigen = eigenReport
    gnRegressed, rollbackReason, postEigenReport = _evaluateByokGaussNewton(
        preByokGraph=preByokGraph,
        refinedGraph=refinedGraph,
        noteStructuralChange=noteStructuralChange,
        hotDb=hotDb,
        eigenReport=eigenReport,
        preset=preset,
        store=store,
        prior=prior,
        residualBars=residualBars,
        cfg=cfg,
        codecProfile=codecProfile,
        usedMs4Override=usedMs4Override,
    )
    if songDna is not None and universeStore is not None and refinerReport.totalApplied > 0:
        graph, refinerPatches, dnaNormAfter, songDna, rolledBack = _commitByokWithDna(
            preByokGraph=preByokGraph,
            refinedGraph=refinedGraph,
            refinerReport=refinerReport,
            noteStructuralChange=noteStructuralChange,
            gnRegressed=gnRegressed,
            rollbackReason=rollbackReason,
            songDna=songDna,
            universeStore=universeStore,
            byokReceipts=byokReceipts,
            preset=preset,
            audio=audio,
            sr=sr,
            store=store,
            effectiveDynKey=effectiveDynKey,
            pieceStem=pieceStem,
            cfg=cfg,
        )
    else:
        graph, refinerPatches, rolledBack = _commitByokWithoutDna(
            preByokGraph=preByokGraph,
            refinedGraph=refinedGraph,
            refinerReport=refinerReport,
            gnRegressed=gnRegressed,
            rollbackReason=rollbackReason,
            byokReceipts=byokReceipts,
        )
        dnaNormAfter = songDna.meanInternalNorm if songDna is not None else None
    eigenReport = preByokEigen if rolledBack else postEigenReport

    return ByokStageOutput(
        graph=graph,
        songDna=songDna,
        eigenReport=eigenReport,
        byokProviderUsed=byokProviderUsed,
        refinerPatches=refinerPatches,
        byokReceipts=byokReceipts,
        dnaOvercorrectionsBlocked=refinerReport.dnaOvercorrectionsBlocked,
        dnaNormAfter=dnaNormAfter,
    )
