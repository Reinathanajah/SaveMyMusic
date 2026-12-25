from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.conductor.GlobalController import FeatureRoutingPlan
from engine.Config import EngineConfig
from engine.dna.DNABridge import (
    applyDnaHarmonicPruning,
    judgeAnomaliesWithDnaAndPopulis,
)
from engine.dna.DNASolver import SongDNAProfile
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
        or postObj > preObj + 0.004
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
    stateTensor: Any | None = None,
    maxBarsToAudit: int = 12,
) -> tuple[CandidateNoteGraph, EigenAnomalyReport | None, dict, list[dict], list[dict]]:
    if not ((dnaSwaps > 0 or dnaGhosts > 0) and hotDb is not None and eigenReport is not None):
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
