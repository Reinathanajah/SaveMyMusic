from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.conductor.ConductorPass import ConductorReport
from engine.conductor.GlobalController import (
    FeatureRoutingPlan,
    calibrateBeatDynamicsClosedLoopRms,
    evaluateDryWavEnvelopeMetrics,
    reconcileHairpinsToCalibratedDynamics,
    syncDualEntitySphereHairpins,
)
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import EngineConfig
from engine.coupled.ScoreMotifGraph import ScoreMotifGraph
from engine.coupled.UrtextTrackBuilder import (
    buildUrtextTrackB,
    toPascalStem,
    writeUrtextDiffJson,
)
from engine.dna.DNASolver import SongDNAProfile
from engine.export.MusicXMLWriter import BatchExportSpec, exportCandidateGraph, exportCandidateGraphBatch
from engine.export.ResidualHeatmap import exportResidualHeatmap
from engine.ingress.CodecProfile import CodecProfile
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import HallAcousticProfile
from engine.refiner.LLMClient import BYOKCallReceipt
from engine.Schema import (
    CandidateNoteGraph,
    InstrumentationPreset,
    MixerSolution,
    RecoveryResult,
    ResidualBar,
    StructureMap,
)
from engine.spectral.EigenNewton import EigenAnomalyReport
from engine.synthesis.SphereManifold import SphereManifoldProfile

if TYPE_CHECKING:
    from engine.calibration.DeTailStore import DeTailStore
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DualExportOutput:
    """Outputs of single-run Track A (`Recovered`) + optional Track B (`Urtext`) batched export."""

    graphA: CandidateNoteGraph
    xmlPathA: Path
    msczPathA: Path | None
    urtextXmlPath: Path | None
    urtextMsczPath: Path | None
    urtextDiffPath: Path | None
    urtextEditsApplied: int
    urtextNoteCount: int | None
    rmsIters: int


def shouldRunClosedLoopRms(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    sr: int,
    routingPlan: FeatureRoutingPlan,
    cfg: EngineConfig,
) -> bool:
    return (
        cfg.synthesis.renderDirtySlices
        and routingPlan.ensembleTier in ("tier_1a_solo_melodic", "tier_1b_solo_polyphonic")
        and bool(graph.beatPlaybackDynamics)
        and len(graph.beatTemposBpm) >= len(graph.beatPlaybackDynamics)
        and len(audio) >= int(8.0 * sr)
    )


def _renderAndMeasureDryWav(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    xmlPath: Path,
    wavPath: Path,
    title: str,
    liveAudio: np.ndarray,
    sr: int,
    beatsPerBar: int,
    cfg: EngineConfig,
    writeXml: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    if writeXml:
        exportCandidateGraph(
            graph=graph,
            preset=preset,
            outMusicxml=xmlPath,
            outMscz=None,
            title=title,
            exportCfg=cfg.export,
            musescorePath=cfg.musescorePath,
        )
    runMusescoreBatch([(xmlPath, wavPath)], musescorePath=cfg.musescorePath)
    synY, _ = decodeAudio(wavPath, sampleRate=sr, ffmpegPath=cfg.ffmpegPath)
    metrics = evaluateDryWavEnvelopeMetrics(
        liveAudio=liveAudio,
        synAudio=synY,
        beatTemposBpm=graph.beatTemposBpm[: len(graph.beatPlaybackDynamics)],
        beatsPerBar=beatsPerBar,
        leadInSec=float(graph.leadInSec),
        sampleRate=sr,
        liveBeatTimesSec=graph.beatTimesSec,
    )
    return synY, metrics


def _isRmsPassImproved(
    candM: dict[str, float],
    prevM: dict[str, float],
    maeDrop: float,
    maeSlack: float,
    dbCorrGain: float,
    envTol: float,
    linTol: float,
) -> bool:
    maeImproved = (
        candM["bar_rms_mae_db"] < prevM["bar_rms_mae_db"] - maeDrop
        or (
            candM["bar_rms_mae_db"] <= prevM["bar_rms_mae_db"] + maeSlack
            and candM["bar_db_corr"] >= prevM["bar_db_corr"] + dbCorrGain
        )
    )
    envOk = candM["raw_20ms_env_corr"] >= prevM["raw_20ms_env_corr"] - envTol
    linOk = candM["bar_rms_corr"] >= prevM["bar_rms_corr"] - linTol
    return maeImproved and envOk and linOk


def _runPolishPasses(
    graph: CandidateNoteGraph,
    curY: np.ndarray,
    curM: dict[str, float],
    tmpDir: Path,
    liveAudio: np.ndarray,
    preset: InstrumentationPreset,
    sr: int,
    beatsPerBar: int,
    title: str,
    cfg: EngineConfig,
) -> tuple[CandidateNoteGraph, int]:
    extraIters = 0
    schedule = (
        (0.78, 0.85, 0.85, 0.65, 0.90),
        (0.65, 0.55, 0.60, 0.45, 0.98),
    )
    for pIdx, (pDamp, pDead, pHyst, pSig, maeTrigger) in enumerate(schedule, start=3):
        if curM["bar_rms_mae_db"] <= maeTrigger:
            break
        candPk, clPk = calibrateBeatDynamicsClosedLoopRms(
            graph=graph,
            liveAudio=liveAudio,
            synAudio=curY,
            preset=preset,
            sampleRate=sr,
            damping=pDamp,
            deadbandDb=pDead,
            hysteresisDb=pHyst,
            sigmaSmooth=pSig,
        )
        if clPk.dynamicLevelsChanged <= 0:
            break
        candPk = syncDualEntitySphereHairpins(
            graph=candPk, audio=liveAudio, preset=preset, sampleRate=sr
        )
        candPk = reconcileHairpinsToCalibratedDynamics(candPk)
        yPk, mPk = _renderAndMeasureDryWav(
            graph=candPk,
            preset=preset,
            xmlPath=tmpDir / f"pass{pIdx}.musicxml",
            wavPath=tmpDir / f"pass{pIdx}_dry.wav",
            title=title,
            liveAudio=liveAudio,
            sr=sr,
            beatsPerBar=beatsPerBar,
            cfg=cfg,
        )
        if _isRmsPassImproved(mPk, curM, 0.015, 0.01, 0.008, 0.003, 0.008):
            graph, curY, curM = candPk, yPk, mPk
            extraIters += 1
        else:
            break
    return graph, extraIters


def runClosedLoopRmsCalibration(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    sr: int,
    preset: InstrumentationPreset,
    routingPlan: FeatureRoutingPlan,
    xmlOut: Path,
    title: str,
    cfg: EngineConfig,
) -> tuple[CandidateNoteGraph, int]:
    if not shouldRunClosedLoopRms(graph, audio, sr, routingPlan, cfg):
        return graph, 0
    xmlPathP1, _ = exportCandidateGraph(
        graph=graph,
        preset=preset,
        outMusicxml=xmlOut,
        outMscz=None,
        title=title,
        exportCfg=cfg.export,
        musescorePath=cfg.musescorePath,
    )
    try:
        with tempfile.TemporaryDirectory(prefix="smm_clrms_") as tmpCl:
            tmpDir = Path(tmpCl)
            beatsPerBar = max(1, int(round(graph.timeSigNum * (4.0 / graph.timeSigDen))))
            yP1, mP1 = _renderAndMeasureDryWav(
                graph=graph,
                preset=preset,
                xmlPath=xmlPathP1,
                wavPath=tmpDir / "pass1_dry.wav",
                title=title,
                liveAudio=audio,
                sr=sr,
                beatsPerBar=beatsPerBar,
                cfg=cfg,
                writeXml=False,
            )
            candGraph, clRep = calibrateBeatDynamicsClosedLoopRms(
                graph=graph, liveAudio=audio, synAudio=yP1, preset=preset, sampleRate=sr
            )
            if clRep.dynamicLevelsChanged <= 0:
                return graph, 0
            candGraph = syncDualEntitySphereHairpins(
                graph=candGraph, audio=audio, preset=preset, sampleRate=sr
            )
            yP2, mP2 = _renderAndMeasureDryWav(
                graph=candGraph,
                preset=preset,
                xmlPath=tmpDir / "pass2.musicxml",
                wavPath=tmpDir / "pass2_dry.wav",
                title=title,
                liveAudio=audio,
                sr=sr,
                beatsPerBar=beatsPerBar,
                cfg=cfg,
            )
            if not _isRmsPassImproved(mP2, mP1, 0.05, 0.02, 0.015, 0.005, 0.015):
                return graph, 0
            graph, extraIters = _runPolishPasses(
                graph=candGraph,
                curY=yP2,
                curM=mP2,
                tmpDir=tmpDir,
                liveAudio=audio,
                preset=preset,
                sr=sr,
                beatsPerBar=beatsPerBar,
                title=title,
                cfg=cfg,
            )
            return graph, 1 + extraIters
    except (ValueError, ZeroDivisionError) as exc:
        _LOGGER.warning("Closed-loop RMS calibration skipped due to numeric edge case: %s", exc)
        return graph, 0


def writeByokAuditTrace(
    outRoot: Path,
    stem: str,
    src: Path,
    preset: InstrumentationPreset,
    byokProviderUsed: str | None,
    byokReceipts: list[BYOKCallReceipt],
) -> None:
    if not byokReceipts:
        return
    byokTracePath = outRoot / f"{stem}_byok_trace.json"
    byokTracePath.write_text(
        json.dumps(
            {
                "input_audio": str(src),
                "preset": preset.name,
                "byok_provider": byokProviderUsed,
                "calls": [r.model_dump() for r in byokReceipts],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def exportOptionalHeatmap(
    residualBars: list[ResidualBar],
    outRoot: Path,
    stem: str,
    title: str,
    preset: InstrumentationPreset,
    codecProfile: CodecProfile,
    graph: CandidateNoteGraph,
    structure: StructureMap,
    frontendMode: str,
    mixerSol: MixerSolution,
    hallProf: HallAcousticProfile,
    sphereProf: SphereManifoldProfile | None,
    eigenReport: EigenAnomalyReport | None,
    songDna: SongDNAProfile | None,
    isNeuralMode: bool,
) -> tuple[Path | None, Path | None]:
    if not residualBars:
        return None, None
    hmReview = 0.66 if isNeuralMode else 0.25
    hmFlag = 0.76 if isNeuralMode else 0.38
    return exportResidualHeatmap(
        residualBars=residualBars,
        outDir=outRoot,
        stem=stem,
        title=f"Residual Heatmap - {title}",
        metadata={
            "preset": preset.name,
            "youtube_codec": codecProfile,
            "tempo_bpm": f"{graph.tempoBpm:.1f} BPM",
            "key": f"{structure.globalKeyTonic} {structure.globalKeyMode}",
            "time_signature": f"{graph.timeSigNum}/{graph.timeSigDen}",
            "frontend_mode": frontendMode,
            "mixer_bypassed": mixerSol.mixerBypassed,
            "hall_rt60_sec": hallProf.rt60Sec,
            "tuning_a4_hz": hallProf.referenceA4Hz,
            "sphere_hidden_beats": len(graph.beatTemposBpm),
            "reverb_aux_send": sphereProf.acousticMix.reverbAuxSend if sphereProf else None,
            "treble_shelf_db": sphereProf.acousticMix.trebleShelfDb if sphereProf else None,
            "gauss_newton_obj": eigenReport.gaussNewton.objectiveAfter if eigenReport else None,
        },
        reviewThreshold=hmReview,
        flagThreshold=hmFlag,
        songDna=songDna,
    )


def finalizeAndExportDualTracks(
    trackAPreQuant: CandidateNoteGraph,
    outRoot: Path,
    stem: str,
    scoreTitle: str,
    preset: InstrumentationPreset,
    routingPlan: FeatureRoutingPlan,
    cfg: EngineConfig,
    audio: np.ndarray,
    sr: int,
    exportMscz: bool,
    store: "DeTailStore | None" = None,
    prior: "OrchestrationPrior | None" = None,
    hallProf: HallAcousticProfile | None = None,
    songDna: SongDNAProfile | None = None,
    motifGraph: ScoreMotifGraph | None = None,
    stateTensor: Any | None = None,
) -> DualExportOutput:
    """Quantize + Closed-Loop RMS Track A, fork Track B (<80 ms), and export both in 1x MS4 `-j` batch."""
    pStem = toPascalStem(stem)
    xmlAOut = outRoot / f"{pStem}Recovered.musicxml"
    msczAOut = (outRoot / f"{pStem}Recovered.mscz") if exportMscz else None

    graphA, _ = quantizeGraphDp(trackAPreQuant, cfg=cfg.conductor)
    graphA, rmsIters = runClosedLoopRmsCalibration(
        graph=graphA,
        audio=audio,
        sr=sr,
        preset=preset,
        routingPlan=routingPlan,
        xmlOut=xmlAOut,
        title=scoreTitle,
        cfg=cfg,
    )

    specs = [
        BatchExportSpec(
            graph=graphA,
            preset=preset,
            outMusicxml=xmlAOut,
            outMscz=msczAOut,
            title=scoreTitle,
        )
    ]
    urtextDiffPath: Path | None = None
    urtextEditsApplied = 0
    urtextNoteCount: int | None = None
    dualActive = (
        bool(cfg.export.enableDualUrtextOutput)
        and routingPlan.urtextArbitratorMode == "single_instrument"
        and routingPlan.primaryArchetype == "hammered_plucked_poly"
    )
    if dualActive:
        tb = buildUrtextTrackB(
            trackAPreQuant=trackAPreQuant,
            trackAPostRms=graphA,
            preset=preset,
            cfg=cfg,
            routingPlan=routingPlan,
            stem=stem,
            store=store,
            prior=prior,
            hallProf=hallProf,
            songDna=songDna,
            motifGraph=motifGraph,
            stateTensor=stateTensor,
        )
        urtextDiffPath = writeUrtextDiffJson(outRoot / f"{pStem}UrtextDiff.json", tb.diffPayload)
        urtextEditsApplied = len(tb.arbitration.edits)
        urtextNoteCount = len(tb.graphB.notes)
        specs.append(
            BatchExportSpec(
                graph=tb.graphB,
                preset=preset,
                outMusicxml=outRoot / f"{pStem}Urtext.musicxml",
                outMscz=(outRoot / f"{pStem}Urtext.mscz") if exportMscz else None,
                title=f"{scoreTitle} (Urtext)",
                lockedTotalMeasures=tb.totalMeasuresA,
                editorialUrtext=True,
            )
        )

    exported = exportCandidateGraphBatch(specs, exportCfg=cfg.export, musescorePath=cfg.musescorePath)
    xmlPathA, msczPathA = exported[0]
    urtextXmlPath, urtextMsczPath = exported[1] if len(exported) > 1 else (None, None)
    return DualExportOutput(
        graphA=graphA,
        xmlPathA=xmlPathA,
        msczPathA=msczPathA,
        urtextXmlPath=urtextXmlPath,
        urtextMsczPath=urtextMsczPath,
        urtextDiffPath=urtextDiffPath,
        urtextEditsApplied=urtextEditsApplied,
        urtextNoteCount=urtextNoteCount,
        rmsIters=rmsIters,
    )


def assembleRecoveryResult(
    src: Path,
    xmlPath: Path,
    msczPath: Path | None,
    heatmapJsonPath: Path | None,
    heatmapHtmlPath: Path | None,
    structure: StructureMap,
    graph: CandidateNoteGraph,
    meanSliceRes: float | None,
    itersDone: int,
    codecProfile: CodecProfile,
    frontendMode: str,
    conductorReport: ConductorReport,
    byokProviderUsed: str | None,
    refinerPatches: int,
    songDna: SongDNAProfile | None,
    dnaOvercorrectionsBlocked: int,
    dnaNormBefore: float | None,
    dnaNormAfter: float | None,
    mixerSol: MixerSolution,
    residualBars: list[ResidualBar],
    hallProf: HallAcousticProfile,
    eigenReport: EigenAnomalyReport | None,
    sphereProf: SphereManifoldProfile | None,
    elapsedSec: float,
    urtextMusicxmlPath: Path | None = None,
    urtextMsczPath: Path | None = None,
    urtextDiffPath: Path | None = None,
    urtextEditsApplied: int = 0,
    urtextNoteCount: int | None = None,
) -> RecoveryResult:
    return RecoveryResult(
        inputAudio=src,
        musicxmlPath=xmlPath,
        msczPath=msczPath,
        urtextMusicxmlPath=urtextMusicxmlPath,
        urtextMsczPath=urtextMsczPath,
        urtextDiffPath=urtextDiffPath,
        urtextEditsApplied=urtextEditsApplied,
        urtextNoteCount=urtextNoteCount,
        heatmapJsonPath=heatmapJsonPath,
        heatmapHtmlPath=heatmapHtmlPath,
        structure=structure,
        noteCount=len(graph.notes),
        notesPerInstrument=graph.notesPerInstrument,
        nmfReconstructionError=graph.nmfReconstructionError,
        meanSliceResidual=meanSliceRes,
        stage2Iterations=itersDone,
        youtubeCodec=codecProfile,
        frontendMode=frontendMode,
        hairpinCount=len(graph.hairpins),
        tempoCurveCount=len(conductorReport.tempoCurves),
        familyPromotions=conductorReport.familyPromotions,
        byokProvider=byokProviderUsed,
        refinerPatchesApplied=refinerPatches,
        dnaDominantStyle=songDna.dominantStyle if songDna is not None else None,
        dnaIsHybrid=songDna.isHybridStyle if songDna is not None else False,
        dnaHex=songDna.songDnaHex if songDna is not None else None,
        dnaComposerAffinity=songDna.composerAffinity if songDna is not None else {},
        dnaChromaticTolerance=songDna.chromaticTolerance if songDna is not None else None,
        dnaProtectedBars=songDna.dissonanceProtectionBars if songDna is not None else [],
        dnaOvercorrectionsBlocked=dnaOvercorrectionsBlocked,
        dnaNormBefore=dnaNormBefore,
        dnaNormAfter=dnaNormAfter,
        mixerBypassed=mixerSol.mixerBypassed,
        instrumentGains=mixerSol.instrumentGains,
        residualBars=residualBars,
        pedalCount=len(graph.pedals),
        formMarkerCount=len(graph.formMarkers),
        hallRt60Sec=hallProf.rt60Sec,
        hallTuningA4Hz=hallProf.referenceA4Hz,
        sphereHiddenBeats=len(graph.beatTemposBpm),
        gaussNewtonObjBefore=(eigenReport.gaussNewton.objectiveBefore if eigenReport else None),
        gaussNewtonObjAfter=(eigenReport.gaussNewton.objectiveAfter if eigenReport else None),
        eigenMissingCandidates=(len(eigenReport.missingNoteCandidates) if eigenReport else 0),
        eigenSpuriousCandidates=(len(eigenReport.spuriousNoteCandidates) if eigenReport else 0),
        reverbAuxSend=(sphereProf.acousticMix.reverbAuxSend if sphereProf else None),
        trebleShelfDb=(sphereProf.acousticMix.trebleShelfDb if sphereProf else None),
        elapsedSec=round(elapsedSec, 3),
    )
