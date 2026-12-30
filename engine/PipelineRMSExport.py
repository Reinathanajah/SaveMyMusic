from __future__ import annotations

import logging
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pydantic import ValidationError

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
from engine.SchemaBase import toPascalStem
from engine.dna.DNASolver import SongDNAProfile
from engine.export.MusicXMLWriter import BatchExportSpec, exportCandidateGraph, exportCandidateGraphBatch
from engine.export.ResidualHeatmap import exportResidualHeatmap
from engine.ingress.CodecProfile import CodecProfile
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import HallAcousticProfile, applyHallConvolution
from engine.Schema import (
    CandidateNoteGraph,
    InstrumentationPreset,
    MixerSolution,
    RecoveryResult,
    ResidualBar,
    StructureMap,
)
from engine.spectral.EigenNewton import EigenAnomalyReport
from engine.structure.BarGridSSOT import beatsPerBarForMeter
from engine.synthesis.SphereManifold import SphereManifoldProfile

if TYPE_CHECKING:
    from engine.calibration.DeTailStore import DeTailStore
    from engine.coupled.StateTensor import StateTensor
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior

_LOGGER = logging.getLogger(__name__)
_MIN_VALID_WAV_BYTES = 44
_POLISH_PASS_SCHEDULE: tuple[tuple[float, float, float, float, float], ...] = (
    (0.78, 2.8, 3.4, 0.65, 0.90),
    (0.65, 2.8, 3.4, 0.45, 0.75),
)


def _computeRmsBeatsPerBar(timeSigNum: int, timeSigDen: int) -> int:
    """Resolve measure beat count for RMS bar framing; guards timeSigDen<=0, 3/8, and compound meters."""
    bpb = beatsPerBarForMeter(timeSigNum, timeSigDen)
    num, den = int(timeSigNum), int(timeSigDen)
    if den == 8 and num == 3:
        return 3
    if den == 8 and num >= 6 and num % 3 == 0:
        return num // 3
    return max(1, int(round(bpb)))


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
    if isinstance(sr, bool) or int(sr) <= 0:
        return False
    nSamples = int(max(audio.shape)) if getattr(audio, "ndim", 1) >= 2 and audio.size > 0 else int(len(audio))
    return (
        cfg.synthesis.renderDirtySlices
        and routingPlan.ensembleTier in ("tier_1a_solo_melodic", "tier_1b_solo_polyphonic")
        and bool(graph.beatPlaybackDynamics)
        and len(graph.beatTemposBpm) >= len(graph.beatPlaybackDynamics)
        and nSamples >= int(8.0 * int(sr))
    )


def _applyOptionalHallMatch(
    synY: np.ndarray,
    hallProfile: HallAcousticProfile | None,
    sr: int,
) -> np.ndarray:
    if hallProfile is not None and hallProfile.rt60Sec >= 0.15 and hallProfile.wetDryRatio > 1e-4:
        return applyHallConvolution(synY, hallProfile, sampleRate=sr)
    return synY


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
    hallProfile: HallAcousticProfile | None = None,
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
    if not wavPath.is_file() or wavPath.stat().st_size <= _MIN_VALID_WAV_BYTES:
        raise RuntimeError(
            f"MuseScore4 batch did not produce a valid WAV (> {_MIN_VALID_WAV_BYTES} bytes) at {wavPath}"
        )
    synY, _ = decodeAudio(wavPath, sampleRate=sr, ffmpegPath=cfg.ffmpegPath)
    synY = _applyOptionalHallMatch(synY, hallProfile, sr)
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
    keys = ("bar_rms_mae_db", "bar_db_corr", "raw_20ms_env_corr", "bar_rms_corr")
    if not all(math.isfinite(float(candM[k])) and math.isfinite(float(prevM[k])) for k in keys):
        return False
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
    hallProfile: HallAcousticProfile | None = None,
) -> tuple[CandidateNoteGraph, int]:
    extraIters = 0
    for pIdx, (pDamp, pDead, pHyst, pSig, maeTrigger) in enumerate(_POLISH_PASS_SCHEDULE, start=3):
        if curM["bar_rms_mae_db"] <= maeTrigger:
            continue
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
            hallProfile=hallProfile,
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
    hallProfile: HallAcousticProfile | None = None,
    maxMs4Passes: int = 2,
) -> tuple[CandidateNoteGraph, int]:
    if not shouldRunClosedLoopRms(graph, audio, sr, routingPlan, cfg):
        return graph, 0
    beatsPerBar = _computeRmsBeatsPerBar(graph.timeSigNum, graph.timeSigDen)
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
            yP1, mP1 = _renderAndMeasureDryWav(
                graph=graph, preset=preset, xmlPath=xmlPathP1, wavPath=tmpDir / "pass1_dry.wav",
                title=title, liveAudio=audio, sr=sr, beatsPerBar=beatsPerBar, cfg=cfg,
                writeXml=False, hallProfile=hallProfile,
            )
            candGraph, clRep = calibrateBeatDynamicsClosedLoopRms(
                graph=graph, liveAudio=audio, synAudio=yP1, preset=preset, sampleRate=sr,
                deadbandDb=2.8, hysteresisDb=3.4,
            )
            if clRep.dynamicLevelsChanged <= 0:
                return graph, 0
            candGraph = syncDualEntitySphereHairpins(graph=candGraph, audio=audio, preset=preset, sampleRate=sr)
            candGraph = reconcileHairpinsToCalibratedDynamics(candGraph)
            yP2, mP2 = _renderAndMeasureDryWav(
                graph=candGraph, preset=preset, xmlPath=tmpDir / "pass2.musicxml",
                wavPath=tmpDir / "pass2_dry.wav", title=title, liveAudio=audio, sr=sr,
                beatsPerBar=beatsPerBar, cfg=cfg, hallProfile=hallProfile,
            )
            if not _isRmsPassImproved(mP2, mP1, 0.05, 0.02, 0.015, 0.005, 0.015):
                return graph, 0
            if maxMs4Passes <= 2:
                return candGraph, 1
            graph, extraIters = _runPolishPasses(
                graph=candGraph, curY=yP2, curM=mP2, tmpDir=tmpDir, liveAudio=audio,
                preset=preset, sr=sr, beatsPerBar=beatsPerBar, title=title, cfg=cfg,
                hallProfile=hallProfile,
            )
            return graph, 1 + extraIters
    except ValidationError:
        raise
    except (ValueError, ZeroDivisionError) as exc:
        _LOGGER.warning("Closed-loop RMS calibration skipped due to numeric edge case: %s", exc)
        return graph, 0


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


def _appendOptionalUrtextTrackB(
    specs: list[BatchExportSpec],
    trackAPreQuant: CandidateNoteGraph,
    graphA: CandidateNoteGraph,
    outRoot: Path,
    stem: str,
    pStem: str,
    scoreTitle: str,
    preset: InstrumentationPreset,
    routingPlan: FeatureRoutingPlan,
    cfg: EngineConfig,
    exportMscz: bool,
    store: "DeTailStore | None",
    prior: "OrchestrationPrior | None",
    hallProf: HallAcousticProfile | None,
    songDna: SongDNAProfile | None,
    motifGraph: ScoreMotifGraph | None,
    stateTensor: StateTensor | None,
) -> tuple[Path | None, int, int | None]:
    dualActive = (
        bool(cfg.export.enableDualUrtextOutput)
        and routingPlan.urtextArbitratorMode == "single_instrument"
        and routingPlan.primaryArchetype == "hammered_plucked_poly"
    )
    if not dualActive:
        return None, 0, None
    from engine.coupled.UrtextTrackBuilder import buildUrtextTrackB, writeUrtextDiffJson

    tb = buildUrtextTrackB(
        trackAPreQuant=trackAPreQuant, trackAPostRms=graphA, preset=preset, cfg=cfg,
        routingPlan=routingPlan, stem=stem, store=store, prior=prior, hallProf=hallProf,
        songDna=songDna, motifGraph=motifGraph, stateTensor=stateTensor,
    )
    diffPath = writeUrtextDiffJson(outRoot / f"{pStem}UrtextDiff.json", tb.diffPayload)
    specs.append(BatchExportSpec(
        graph=tb.graphB, preset=preset, outMusicxml=outRoot / f"{pStem}Urtext.musicxml",
        outMscz=(outRoot / f"{pStem}Urtext.mscz") if exportMscz else None,
        title=f"{scoreTitle} (Urtext)", lockedTotalMeasures=tb.totalMeasuresA, editorialUrtext=True,
    ))
    return diffPath, len(tb.arbitration.edits), len(tb.graphB.notes)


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
    stateTensor: StateTensor | None = None,
) -> DualExportOutput:
    """Quantize + Closed-Loop RMS Track A, optionally fork Track B (`--urtext`), and export in 1x MS4 `-j` batch."""
    pStem = toPascalStem(stem)
    xmlAOut = outRoot / f"{pStem}Recovered.musicxml"
    msczAOut = (outRoot / f"{pStem}Recovered.mscz") if exportMscz else None

    graphA = (
        quantizeGraphDp(trackAPreQuant, cfg=cfg.conductor)[0]
        if cfg.conductor.enableDpQuantizer
        else trackAPreQuant
    )
    graphA, rmsIters = runClosedLoopRmsCalibration(
        graph=graphA,
        audio=audio,
        sr=sr,
        preset=preset,
        routingPlan=routingPlan,
        xmlOut=xmlAOut,
        title=scoreTitle,
        cfg=cfg,
        hallProfile=hallProf,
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
    urtextDiffPath, urtextEditsApplied, urtextNoteCount = _appendOptionalUrtextTrackB(
        specs, trackAPreQuant, graphA, outRoot, stem, pStem, scoreTitle, preset, routingPlan,
        cfg, exportMscz, store, prior, hallProf, songDna, motifGraph, stateTensor,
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


def _optionalTelemetryFields(
    songDna: SongDNAProfile | None,
    eigenReport: EigenAnomalyReport | None,
    sphereProf: SphereManifoldProfile | None,
) -> dict[str, object]:
    out: dict[str, object] = {
        "dnaDominantStyle": None, "dnaIsHybrid": False, "dnaHex": None,
        "dnaComposerAffinity": {}, "dnaChromaticTolerance": None, "dnaProtectedBars": [],
        "gaussNewtonObjBefore": None, "gaussNewtonObjAfter": None,
        "eigenMissingCandidates": 0, "eigenSpuriousCandidates": 0,
        "reverbAuxSend": None, "trebleShelfDb": None,
    }
    if songDna is not None:
        out.update(
            dnaDominantStyle=songDna.dominantStyle, dnaIsHybrid=songDna.isHybridStyle,
            dnaHex=songDna.songDnaHex, dnaComposerAffinity=songDna.composerAffinity,
            dnaChromaticTolerance=songDna.chromaticTolerance,
            dnaProtectedBars=songDna.dissonanceProtectionBars,
        )
    if eigenReport is not None:
        out.update(
            gaussNewtonObjBefore=eigenReport.gaussNewton.objectiveBefore,
            gaussNewtonObjAfter=eigenReport.gaussNewton.objectiveAfter,
            eigenMissingCandidates=len(eigenReport.missingNoteCandidates),
            eigenSpuriousCandidates=len(eigenReport.spuriousNoteCandidates),
        )
    if sphereProf is not None:
        out.update(
            reverbAuxSend=sphereProf.acousticMix.reverbAuxSend,
            trebleShelfDb=sphereProf.acousticMix.trebleShelfDb,
        )
    return out


def assembleRecoveryResult(
    src: Path, xmlPath: Path, msczPath: Path | None,
    heatmapJsonPath: Path | None, heatmapHtmlPath: Path | None,
    structure: StructureMap, graph: CandidateNoteGraph, meanSliceRes: float | None,
    itersDone: int, codecProfile: CodecProfile, frontendMode: str,
    conductorReport: ConductorReport, songDna: SongDNAProfile | None,
    dnaNormBefore: float | None, dnaNormAfter: float | None, mixerSol: MixerSolution,
    residualBars: list[ResidualBar], hallProf: HallAcousticProfile,
    eigenReport: EigenAnomalyReport | None, sphereProf: SphereManifoldProfile | None,
    elapsedSec: float, urtextMusicxmlPath: Path | None = None,
    urtextMsczPath: Path | None = None, urtextDiffPath: Path | None = None,
    urtextEditsApplied: int = 0, urtextNoteCount: int | None = None,
    dnaUniversePath: str | None = None,
) -> RecoveryResult:
    notesPerInst: dict[str, int] = {k: 0 for k in graph.notesPerInstrument}
    for note in graph.notes:
        notesPerInst[note.instrumentId] = notesPerInst.get(note.instrumentId, 0) + 1
    optFields = _optionalTelemetryFields(songDna, eigenReport, sphereProf)
    return RecoveryResult(
        inputAudio=src, musicxmlPath=xmlPath, msczPath=msczPath,
        urtextMusicxmlPath=urtextMusicxmlPath, urtextMsczPath=urtextMsczPath,
        urtextDiffPath=urtextDiffPath, urtextEditsApplied=urtextEditsApplied,
        urtextNoteCount=urtextNoteCount, heatmapJsonPath=heatmapJsonPath,
        heatmapHtmlPath=heatmapHtmlPath, structure=structure, noteCount=len(graph.notes),
        notesPerInstrument=notesPerInst, nmfReconstructionError=graph.nmfReconstructionError,
        meanSliceResidual=meanSliceRes, stage2Iterations=itersDone,
        youtubeCodec=codecProfile, frontendMode=frontendMode,
        hairpinCount=len(graph.hairpins), tempoCurveCount=len(graph.tempoCurves),
        familyPromotions=conductorReport.familyPromotions,
        dnaNormBefore=dnaNormBefore, dnaNormAfter=dnaNormAfter,
        mixerBypassed=mixerSol.mixerBypassed, instrumentGains=mixerSol.instrumentGains,
        residualBars=residualBars, pedalCount=len(graph.pedals),
        formMarkerCount=len(graph.formMarkers), hallRt60Sec=hallProf.rt60Sec,
        hallTuningA4Hz=hallProf.referenceA4Hz, sphereHiddenBeats=len(graph.beatTemposBpm),
        elapsedSec=round(elapsedSec, 3), dnaUniversePath=dnaUniversePath,
        **optFields,  # type: ignore[arg-type]
    )
