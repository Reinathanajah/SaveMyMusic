from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from typing import TYPE_CHECKING

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import calibratePreset
from engine.conductor.GlobalController import FeatureRoutingPlan, planFeatureRouting
from engine.Config import EngineConfig
from engine.coupled.PosteriorAttributeFuser import applyT5OnsetAndDualOffsetFusion
from engine.dna.DNABridge import adaptPriorToDna, applyDnaConductorReinforcement
from engine.dna.DNASolver import SongDNAProfile, solveSongDna
from engine.dna.VEBUniverse import DNAUniverseStore
from engine.ingress.CodecProfile import CodecProfile, dynamicStorageKey
from engine.ingress.HallReverb import HallAcousticProfile
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.ropetree.RopeCoordinator import (
    partitionGraphIntoRopeTree,
    runAdaptiveRefinementLoop,
)
from engine.Schema import (
    CandidateNoteGraph,
    InstrumentationPreset,
    NoteEvent,
    PedalEvent,
    ResidualBar,
    RopeSlice,
    StructureMap,
)
from engine.spectral.CQTNMF import transcribeAudioNmf
from engine.spectral.MIDISeed import fuseSeedMidi
from engine.spectral.NeuralOrchestra import DEFAULT_YOURMT3_CKPT, transcribeOrchestraNeural
from engine.spectral.NeuralPiano import isSoloPianoPreset, transcribeSoloPianoNeural
from engine.structure import (
    detectKeyFromNotes,
    detectLocalBarKeysViterbi,
    trackDynamicBeatsAndTempo,
)
from engine.structure.BeatTracker import _trimTailApplauseGlitches
from engine.synthesis.ResidualEvaluator import evaluateDirtySlicesMusescore

if TYPE_CHECKING:
    from engine.coupled.StateTensor import StateTensor
    from engine.spectral.HotSpectralDB import HotSpectralDB


@dataclass
class FrontendStageOutput:
    graph: CandidateNoteGraph
    structure: StructureMap
    refinedNotes: list[NoteEvent]
    frontendMode: str
    soloPianoMode: bool
    neuralOrchMode: bool
    itersDone: int
    meanSliceRes: float | None
    latestBarsByMeasure: dict[int, ResidualBar]


@dataclass
class DnaStageOutput:
    graph: CandidateNoteGraph
    prior: OrchestrationPrior
    songDna: SongDNAProfile | None
    universeStore: DNAUniverseStore | None
    dnaNormBefore: float | None


def ensureCalibrationTemplates(
    preset: InstrumentationPreset,
    store: DeTailStore,
    cfg: EngineConfig,
    codecProfile: CodecProfile,
    autoCalibrate: bool,
) -> str:
    dynKey = dynamicStorageKey(cfg.calibration.probeDynamic, codecProfile)
    if autoCalibrate and store.countTemplates(preset.name, dynKey) == 0:
        calCfgEff = cfg.calibration.model_copy(update={"youtubeCodec": codecProfile})
        calibratePreset(
            preset=preset,
            store=store,
            cqtCfg=cfg.cqt,
            calCfg=calCfgEff,
            musescorePath=cfg.musescorePath,
            ffmpegPath=cfg.ffmpegPath,
        )
    fallbackCodecs = (
        ("none", "social_lossy_mix", "youtube_opus128")
        if codecProfile == "none"
        else (codecProfile, "social_lossy_mix", "youtube_opus128", "none")
    )
    for cProf in dict.fromkeys(fallbackCodecs):
        candKey = dynamicStorageKey(cfg.calibration.probeDynamic, cProf)  # type: ignore[arg-type]
        if store.countTemplates(preset.name, candKey) > 0:
            return candKey
    return cfg.calibration.probeDynamic


def computeRoutingPlan(
    preset: InstrumentationPreset,
    audio: np.ndarray,
    sr: int,
    cfg: EngineConfig,
    hallProf: HallAcousticProfile | None,
    durationSec: float,
) -> FeatureRoutingPlan:
    tuningCents = 0.0
    if hallProf is not None:
        tuningCents = 1200.0 * math.log2(max(400.0, float(hallProf.referenceA4Hz)) / 440.0)
    return planFeatureRouting(
        preset=preset,
        audio=audio,
        sampleRate=sr,
        cfg=cfg,
        hallRt60Sec=float(hallProf.rt60Sec) if hallProf is not None else 0.0,
        tuningCents=tuningCents,
        neuralOrchAvailable=DEFAULT_YOURMT3_CKPT.exists(),
        durationSec=float(durationSec),
    )


def _syncNeuralBeatsAndKeys(
    graph: CandidateNoteGraph,
    structure: StructureMap,
    audio: np.ndarray,
    sr: int,
    soloPianoMode: bool,
    hallProf: HallAcousticProfile,
) -> tuple[CandidateNoteGraph, StructureMap]:
    cleanNotes = _trimTailApplauseGlitches(graph.notes, strictGap=True)
    beatRes = trackDynamicBeatsAndTempo(
        audio=audio,
        sampleRate=sr,
        notes=cleanNotes if soloPianoMode else None,
    )
    kTonic, kMode, kFifths, kConf = detectKeyFromNotes(cleanNotes)
    segConfs = [float(s.keyConfidence) for s in structure.segments if s.keyConfidence > 0.0]
    effKeyConf = kConf if kConf > 0.0 else (float(np.mean(segConfs)) if segConfs else 0.5)
    keyPrior = float(np.clip(0.14 + 0.24 * effKeyConf, 0.18, 0.42))
    bpbVal = beatRes.timeSigNum * (4.0 / beatRes.timeSigDen)
    localBarKeys = detectLocalBarKeysViterbi(
        notes=cleanNotes,
        beatTimesSec=beatRes.beatTimesSec,
        tempoBpm=beatRes.globalTempoBpm,
        beatsPerMeasure=bpbVal,
        globalFifths=kFifths,
        globalMode=kMode,
        globalKeyPrior=keyPrior,
    )
    effLeadIn = float(structure.leadInSec)
    if beatRes.beatTimesSec and 0.0 <= float(beatRes.beatTimesSec[0]) <= 15.0:
        effLeadIn = round(float(beatRes.beatTimesSec[0]), 4)

    newStruct = structure.model_copy(
        update={
            "globalTempoBpm": beatRes.globalTempoBpm,
            "globalTimeSigNum": beatRes.timeSigNum,
            "globalTimeSigDen": beatRes.timeSigDen,
            "globalKeyTonic": kTonic,
            "globalKeyMode": kMode,
            "globalKeyFifths": kFifths,
            "globalKeyConfidence": round(float(effKeyConf), 4),
            "beatTimesSec": beatRes.beatTimesSec,
            "downbeatBeatIndices": beatRes.downbeatBeatIndices,
            "tempoChanges": beatRes.tempoChanges,
            "regimeBoundariesSec": list(beatRes.regimeBoundariesSec),
            "leadInSec": effLeadIn,
        }
    )
    newGraph = graph.model_copy(
        update={
            "notes": cleanNotes,
            "tempoBpm": beatRes.globalTempoBpm,
            "timeSigNum": beatRes.timeSigNum,
            "timeSigDen": beatRes.timeSigDen,
            "keyFifths": kFifths,
            "keyMode": kMode,
            "barLocalKeys": localBarKeys,
            "beatTimesSec": beatRes.beatTimesSec,
            "downbeatBeatIndices": beatRes.downbeatBeatIndices,
            "tempoChanges": beatRes.tempoChanges,
            "tempoCurves": beatRes.tempoCurves,
            "regimeBoundariesSec": list(beatRes.regimeBoundariesSec),
            "leadInSec": effLeadIn,
            "hallProfile": hallProf.model_dump(),
        }
    )
    return newGraph, newStruct


def _runNeuralFrontend(
    audio: np.ndarray,
    sr: int,
    structure: StructureMap,
    preset: InstrumentationPreset,
    hallProf: HallAcousticProfile,
    soloPianoMode: bool,
    seedNotes: list[NoteEvent] | None,
    prior: OrchestrationPrior | None = None,
    stateTensor: "StateTensor | None" = None,
    adapterPath: Path | None = None,
) -> tuple[CandidateNoteGraph, StructureMap, str]:
    if soloPianoMode:
        graph, rawPedals = transcribeSoloPianoNeural(
            audio=audio,
            structure=structure,
            preset=preset,
            sampleRate=sr,
            prior=prior,
            stateTensor=stateTensor,
            adapterPath=adapterPath,
        )
        pedalEvents = [
            PedalEvent(
                ccNumber=67 if int(p.ccNumber) == 67 else 64,
                pedalType="una_corda" if int(p.ccNumber) == 67 else "sustain",
                startSec=round(float(p.startSec), 4),
                endSec=round(max(float(p.startSec) + 0.04, float(p.endSec)), 4),
            )
            for p in rawPedals
            if (p.endSec - p.startSec) >= 0.04
        ]
        graph = graph.model_copy(
            update={"pedals": pedalEvents, "hallProfile": hallProf.model_dump()}
        )
        frontendMode = "neural_piano_transkun"
    else:
        graph = transcribeOrchestraNeural(
            audio=audio,
            structure=structure,
            preset=preset,
            sampleRate=sr,
            stateTensor=stateTensor,
        )
        graph = graph.model_copy(update={"hallProfile": hallProf.model_dump()})
        frontendMode = "neural_orchestra_yourmt3_moe"

    if seedNotes:
        graph = fuseSeedMidi(graph, seedNotes)
    graph, structure = _syncNeuralBeatsAndKeys(
        graph=graph,
        structure=structure,
        audio=audio,
        sr=sr,
        soloPianoMode=soloPianoMode,
        hallProf=hallProf,
    )
    return graph, structure, frontendMode


def _runNmfRopetreeFrontend(
    audio: np.ndarray,
    sr: int,
    structure: StructureMap,
    preset: InstrumentationPreset,
    store: DeTailStore,
    prior: OrchestrationPrior,
    cfg: EngineConfig,
    codecProfile: CodecProfile,
    effectiveDynKey: str,
    effectiveRunId: str,
    seedNotes: list[NoteEvent] | None,
    hotDb: "HotSpectralDB | None" = None,
    hallTuningBins: float = 0.0,
) -> tuple[CandidateNoteGraph, list[NoteEvent], int, float | None, dict[int, ResidualBar]]:
    effSyn = store.loadSynTuningBins(preset.name)
    # H-09: Symmetric R15 tuning lattice across Pass-1 NMF and Pass-2 RopeCoordinator
    useHotObs = hotDb is not None and (abs(hallTuningBins) <= 0.05 or abs(effSyn) > 1e-4)
    vObsPre = hotDb.vCqt if useHotObs else None
    graph = transcribeAudioNmf(
        audio=audio,
        structure=structure,
        preset=preset,
        store=store,
        cqtCfg=cfg.cqt,
        nmfCfg=cfg.nmf,
        dynamic=effectiveDynKey,
        seedNotes=seedNotes,
        vObsPrecomputed=vObsPre,
    )
    if seedNotes:
        graph = fuseSeedMidi(graph, seedNotes)

    tree = partitionGraphIntoRopeTree(
        graph=graph, audio=audio, sampleRate=sr, preset=preset, ropeCfg=cfg.ropetree
    )
    latestBars: dict[int, ResidualBar] = {}

    def _evalDirty(dirtySlices: list[RopeSlice]) -> dict[int, float]:
        if not cfg.synthesis.renderDirtySlices:
            return {s.sliceIndex: graph.nmfReconstructionError for s in dirtySlices}
        effObsTuning = hallTuningBins if abs(effSyn) > 1e-4 else 0.0
        resMap, bars = evaluateDirtySlicesMusescore(
            dirtySlices=dirtySlices,
            fullAudio=audio,
            sampleRate=sr,
            baseGraph=graph,
            preset=preset,
            cqtCfg=cfg.cqt,
            exportCfg=cfg.export,
            store=store,
            runId=effectiveRunId,
            musescorePath=cfg.musescorePath,
            ffmpegPath=cfg.ffmpegPath,
            dirtyThreshold=cfg.ropetree.residualDirtyThreshold,
            codecProfile=codecProfile,
            obsTuningBins=effObsTuning,
            synTuningBins=effSyn,
        )
        for rb in bars:
            latestBars[rb.measureNumber] = rb
        return resMap

    tree, itersDone, _ = runAdaptiveRefinementLoop(
        tree=tree,
        fullAudio=audio,
        sampleRate=sr,
        preset=preset,
        store=store,
        prior=prior,
        cqtCfg=cfg.cqt,
        nmfCfg=cfg.nmf,
        ropeCfg=cfg.ropetree,
        residualEvalFn=_evalDirty,
        dynamic=effectiveDynKey,
        vObsPrecomputed=vObsPre,
    )
    refinedNotes = tree.flattenNotes()
    allS = tree.allSlices()
    meanRes = round(float(np.mean([s.cqtResidual for s in allS])), 5) if allS else None
    return graph, refinedNotes, itersDone, meanRes, latestBars


def runFrontendStage(
    audio: np.ndarray,
    sr: int,
    structure: StructureMap,
    preset: InstrumentationPreset,
    store: DeTailStore,
    prior: OrchestrationPrior,
    hallProf: HallAcousticProfile,
    routingPlan: FeatureRoutingPlan,
    cfg: EngineConfig,
    codecProfile: CodecProfile,
    effectiveDynKey: str,
    effectiveRunId: str,
    seedNotes: list[NoteEvent] | None,
    stateTensor: "StateTensor | None" = None,
    hotDb: "HotSpectralDB | None" = None,
) -> FrontendStageOutput:
    soloPianoMode = isSoloPianoPreset(preset)
    neuralOrchMode = (
        (not soloPianoMode)
        and routingPlan.pitchFrontend in ("yourmt3_orchestra", "dual_head_concerto")
        and len(preset.instruments) >= 4
        and structure.durationSec >= 15.0
        and DEFAULT_YOURMT3_CKPT.exists()
    )
    if soloPianoMode or neuralOrchMode:
        graph, structure, frontendMode = _runNeuralFrontend(
            audio=audio,
            sr=sr,
            structure=structure,
            preset=preset,
            hallProf=hallProf,
            soloPianoMode=soloPianoMode,
            seedNotes=seedNotes,
            prior=prior,
            stateTensor=stateTensor,
        )
        if soloPianoMode and hotDb is not None and stateTensor is not None:
            graph, _ = applyT5OnsetAndDualOffsetFusion(
                graph=graph,
                hotDb=hotDb,
                stateTensor=stateTensor,
                hallRt60Sec=float(hallProf.rt60Sec),
            )
        return FrontendStageOutput(
            graph=graph,
            structure=structure,
            refinedNotes=graph.notes,
            frontendMode=frontendMode,
            soloPianoMode=soloPianoMode,
            neuralOrchMode=neuralOrchMode,
            itersDone=0,
            meanSliceRes=None,
            latestBarsByMeasure={},
        )
    graph, refinedNotes, itersDone, meanRes, latestBars = _runNmfRopetreeFrontend(
        audio=audio,
        sr=sr,
        structure=structure,
        preset=preset,
        store=store,
        prior=prior,
        cfg=cfg,
        codecProfile=codecProfile,
        effectiveDynKey=effectiveDynKey,
        effectiveRunId=effectiveRunId,
        seedNotes=seedNotes,
        hotDb=hotDb,
        hallTuningBins=float(hallProf.tuningBins),
    )
    return FrontendStageOutput(
        graph=graph,
        structure=structure,
        refinedNotes=refinedNotes,
        frontendMode="calibrated_cqt_nmf",
        soloPianoMode=False,
        neuralOrchMode=False,
        itersDone=itersDone,
        meanSliceRes=meanRes,
        latestBarsByMeasure=latestBars,
    )


def _resolveUniversePath(cfg: EngineConfig, preset: InstrumentationPreset, soloPianoMode: bool) -> Path:
    universePath = Path(cfg.dna.universeDbPath)
    if universePath.name != "dna_universe.smmdna":
        return universePath
    pianoDb = universePath.parent / "dna_universe_piano.smmdna"
    if soloPianoMode and pianoDb.exists():
        return pianoDb
    orchDb = universePath.parent / "dna_universe_orchestra.smmdna"
    if preset.name == "full_orchestra" and orchDb.exists():
        return orchDb
    return universePath


def runDnaBridgeStage(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    prior: OrchestrationPrior,
    cfg: EngineConfig,
    audio: np.ndarray,
    sr: int,
    store: DeTailStore,
    effectiveDynKey: str,
    pieceStem: str,
    soloPianoMode: bool,
) -> DnaStageOutput:
    universePath = _resolveUniversePath(cfg, preset, soloPianoMode)
    if not (cfg.dna.enableDnaBridge and universePath.exists()):
        return DnaStageOutput(graph=graph, prior=prior, songDna=None, universeStore=None, dnaNormBefore=None)
    universeStore = DNAUniverseStore(universePath)
    songDna = solveSongDna(
        graph=graph,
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
    prior = adaptPriorToDna(prior, songDna)
    graph, _ = applyDnaConductorReinforcement(graph, preset, songDna)
    return DnaStageOutput(
        graph=graph,
        prior=prior,
        songDna=songDna,
        universeStore=universeStore,
        dnaNormBefore=songDna.meanInternalNorm,
    )
