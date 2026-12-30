from __future__ import annotations

import inspect
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import calibratePreset
from engine.conductor.GlobalController import FeatureRoutingPlan, planFeatureRouting
from engine.conductor.RoutingPolicy import validateRoutingPlanExecutable
from engine.Config import DEFAULT_DNA_UNIVERSE_DB, EngineConfig
from engine.coupled.DomainFusionContract import resolveInferenceDevice
from engine.coupled.PosteriorAttributeFuser import applyT5OnsetAndDualOffsetFusion
from engine.dna.DNABridge import adaptPriorToDna
from engine.dna.DNASolver import SongDNAProfile, solveSongDna, summarizeSoftDna
from engine.dna.VEBUniverse import DNAUniverseStore
from engine.ingress.CodecProfile import CodecProfile, dynamicStorageKey
from engine.ingress.HallReverb import HallAcousticProfile
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.ropetree.RopeCoordinator import (
    partitionGraphIntoRopeTree,
    runAdaptiveRefinementLoop,
)
from engine.Schema import (
    BeatWindow, CandidateNoteGraph, InstrumentationPreset, NoteEvent,
    PedalEvent, ResidualBar, RopeSlice, StructureMap,
)
from engine.spectral.AcousticBleedAndEchoSanitizer import sanitizeAcousticBleedAndEchoes
from engine.spectral.CQTNMF import transcribeAudioNmf
from engine.spectral.MIDISeed import fuseSeedMidi
from engine.spectral.NeuralOrchestra import DEFAULT_YOURMT3_CKPT, transcribeOrchestraNeural
from engine.spectral.NeuralPiano import isSoloPianoPreset, transcribeSoloPianoNeural
from engine.structure import detectKeyFromNotes, detectLocalBarKeysViterbi, trackDynamicBeatsAndTempo
from engine.structure.BarGridSSOT import beatsPerBarForMeter, buildCanonicalBarWindows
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
    universePath: Path | None = None


_DNA_ERA_STYLE_ALIASES: dict[str, tuple[str, ...]] = {
    "baroque": ("bach", "baroque"),
    "classical": ("mozart", "classical"),
    "romantic": ("chopin", "liszt", "mahler", "romantic"),
    "modern": ("extended_modern", "modern"),
}


def _hasCompleteInstrumentTemplates(
    store: DeTailStore, preset: InstrumentationPreset, dynKey: str,
) -> bool:
    if store.countTemplates(preset.name, dynKey) == 0:
        return False
    listFn = getattr(store, "listInstruments", None)
    if callable(listFn) and not {i.id for i in preset.instruments}.issubset(set(listFn(preset.name, dynKey))):
        return False
    if "instrumentIds" in inspect.signature(store.countTemplates).parameters:
        for inst in preset.instruments:
            if store.countTemplates(preset.name, dynKey, instrumentIds=[inst.id]) < max(1, inst.midiMax - inst.midiMin + 1):
                return False
    return True


def ensureCalibrationTemplates(
    preset: InstrumentationPreset, store: DeTailStore, cfg: EngineConfig,
    codecProfile: CodecProfile, autoCalibrate: bool,
) -> str:
    dynKey = dynamicStorageKey(cfg.calibration.probeDynamic, codecProfile)
    if autoCalibrate and not _hasCompleteInstrumentTemplates(store, preset, dynKey):
        calCfgEff = cfg.calibration.model_copy(update={"youtubeCodec": codecProfile})
        calibratePreset(
            preset=preset, store=store, cqtCfg=cfg.cqt, calCfg=calCfgEff,
            musescorePath=cfg.musescorePath, ffmpegPath=cfg.ffmpegPath,
        )
    fallbackCodecs: tuple[CodecProfile, ...] = (
        ("none", "social_lossy_mix", "youtube_opus128", "youtube_aac128")
        if codecProfile == "none"
        else (codecProfile, "social_lossy_mix", "youtube_opus128", "youtube_aac128", "none")
    )
    ordered = tuple(dict.fromkeys(fallbackCodecs))
    for requireComplete in (True, False):
        for cProf in ordered:
            candKey = dynamicStorageKey(cfg.calibration.probeDynamic, cProf)
            ok = _hasCompleteInstrumentTemplates(store, preset, candKey) if requireComplete else store.countTemplates(preset.name, candKey) > 0
            if ok:
                if cProf != codecProfile or not requireComplete:
                    sys.stderr.write(f"WARNING: calibration templates for '{dynKey}' missing/incomplete; falling back to '{candKey}'.\n")
                return candKey
    sys.stderr.write(f"WARNING: no calibration templates found for preset '{preset.name}' across {ordered}; returning '{cfg.calibration.probeDynamic}'.\n")
    return cfg.calibration.probeDynamic


def computeRoutingPlan(
    preset: InstrumentationPreset, audio: np.ndarray, sr: int, cfg: EngineConfig,
    hallProf: HallAcousticProfile | None, durationSec: float,
) -> FeatureRoutingPlan:
    tuningCents = float(hallProf.tuningCents) if hallProf is not None else 0.0
    return planFeatureRouting(
        preset=preset, audio=audio, sampleRate=sr, cfg=cfg,
        hallRt60Sec=float(hallProf.rt60Sec) if hallProf is not None else 0.0,
        tuningCents=tuningCents, neuralOrchAvailable=DEFAULT_YOURMT3_CKPT.is_file(),
        durationSec=float(durationSec),
    )


def _trimTailPedalsAndPosteriors(
    pedals: list[PedalEvent], cleanNotes: list[NoteEvent], stateTensor: "StateTensor | None",
) -> list[PedalEvent]:
    if not cleanNotes:
        if stateTensor is not None:
            stateTensor.posteriors = []
        return []
    tailCutoff = max(n.offsetSec for n in cleanNotes) + 0.50
    trimmedPedals: list[PedalEvent] = []
    for p in pedals:
        if p.startSec > tailCutoff:
            continue
        clampedEnd = round(min(float(p.endSec), tailCutoff), 4)
        if (clampedEnd - float(p.startSec)) >= 0.04:
            trimmedPedals.append(p.model_copy(update={"endSec": clampedEnd}))
    if stateTensor is not None and stateTensor.posteriors:
        stateTensor.posteriors = [r for r in stateTensor.posteriors if r.onsetSec <= tailCutoff]
    return trimmedPedals


def _rebuildSegmentWindows(segBeats: list[float], timeSigNum: int, timeSigDen: int = 4) -> list[BeatWindow]:
    wins: list[BeatWindow] = []
    num, den = max(1, int(timeSigNum)), int(timeSigDen)
    cycle = (num // 3) if (den == 8 and num in (6, 9, 12)) else num
    for i in range(len(segBeats) - 1):
        b0, b1 = float(segBeats[i]), float(segBeats[i + 1])
        if b1 > b0 + 1e-4:
            wins.append(BeatWindow(windowIndex=len(wins), startBeat=float(i), endBeat=float(i + 1), startSec=round(b0, 4), endSec=round(b1, 4), label=f"{(i % cycle) + 1}/{cycle}"))
    return wins


def _buildSyncedSegments(
    segments: list[Any],
    beatRes: Any,
    kTonic: str,
    kMode: str,
    kFifths: int,
    effKeyConf: float,
) -> list[Any]:
    syncedSegments = []
    for seg in segments:
        segBeats = [b for b in beatRes.beatTimesSec if seg.startSec - 1e-4 <= b <= seg.endSec + 1e-4]
        syncedSegments.append(seg.model_copy(update={
            "tempoBpm": beatRes.globalTempoBpm, "timeSigNum": beatRes.timeSigNum, "timeSigDen": beatRes.timeSigDen,
            "keyTonic": kTonic, "keyMode": kMode, "keyFifths": kFifths, "keyConfidence": round(float(effKeyConf), 4),
            "beatTimesSec": segBeats, "windows": _rebuildSegmentWindows(segBeats, beatRes.timeSigNum, beatRes.timeSigDen),
        }))
    return syncedSegments


def _countNotesPerInstrument(cleanNotes: list[NoteEvent], baseKeys: dict[str, int]) -> dict[str, int]:
    counts: dict[str, int] = {k: 0 for k in baseKeys}
    for n in cleanNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return counts


def _resolveSafeLeadInSec(
    baseLeadIn: float,
    beatTimesSec: list[float],
    cleanNotes: list[NoteEvent],
) -> float:
    effLeadIn = float(baseLeadIn)
    if beatTimesSec and 0.0 <= float(beatTimesSec[0]) <= 60.0:
        candLeadIn = float(beatTimesSec[0])
        firstNoteSec = min((n.onsetSec for n in cleanNotes), default=None)
        if candLeadIn > 15.0 and (firstNoteSec is None or firstNoteSec < candLeadIn - 0.50):
            return round(max(0.0, firstNoteSec), 4) if firstNoteSec is not None else effLeadIn
        if firstNoteSec is not None and firstNoteSec < candLeadIn - 0.08:
            return round(max(0.0, min(effLeadIn, firstNoteSec)), 4)
        return round(candLeadIn, 4)
    return effLeadIn


def _syncNeuralBeatsAndKeys(
    graph: CandidateNoteGraph,
    structure: StructureMap,
    audio: np.ndarray,
    sr: int,
    soloPianoMode: bool,
    hallProf: HallAcousticProfile,
    stateTensor: "StateTensor | None" = None,
    bpmMax: float = 260.0,
) -> tuple[CandidateNoteGraph, StructureMap]:
    _ = soloPianoMode
    cleanNotes = _trimTailApplauseGlitches(graph.notes, strictGap=True)
    beatRes = trackDynamicBeatsAndTempo(
        audio=audio,
        sampleRate=sr,
        notes=cleanNotes if cleanNotes else None,
        bpmMax=float(bpmMax),
    )
    bpbVal = beatsPerBarForMeter(beatRes.timeSigNum, beatRes.timeSigDen)
    if not math.isfinite(float(beatRes.globalTempoBpm)) or float(beatRes.globalTempoBpm) <= 0.0:
        raise ValueError(f"Synced tempoBpm must be finite and > 0, got {beatRes.globalTempoBpm}")
    effLeadIn = _resolveSafeLeadInSec(structure.leadInSec, beatRes.beatTimesSec, cleanNotes)
    canonWins = buildCanonicalBarWindows(
        beatTimesSec=beatRes.beatTimesSec, downbeatBeatIndices=beatRes.downbeatBeatIndices,
        timeSigNum=beatRes.timeSigNum, timeSigDen=beatRes.timeSigDen,
        tempoBpm=beatRes.globalTempoBpm, durationSec=structure.durationSec, leadInSec=effLeadIn,
    )
    ssotBpm = float(np.median([w.actualBeatsInBar for w in canonWins])) if canonWins else bpbVal
    kTonic, kMode, kFifths, kConf = detectKeyFromNotes(cleanNotes)
    segConfs = [float(s.keyConfidence) for s in structure.segments if s.keyConfidence > 0.0]
    effKeyConf = kConf if kConf > 0.0 else (float(np.mean(segConfs)) if segConfs else 0.5)
    keyPrior = float(np.clip(0.14 + 0.24 * effKeyConf, 0.18, 0.42))
    localBarKeys = detectLocalBarKeysViterbi(
        notes=cleanNotes, beatTimesSec=beatRes.beatTimesSec, tempoBpm=beatRes.globalTempoBpm,
        beatsPerMeasure=ssotBpm, globalFifths=kFifths, globalMode=kMode, globalKeyPrior=keyPrior,
        downbeatBeatIndices=beatRes.downbeatBeatIndices,
    )
    if stateTensor is not None:
        stateTensor.leadInSec = effLeadIn

    trimmedPedals = _trimTailPedalsAndPosteriors(graph.pedals, cleanNotes, stateTensor)
    counts = _countNotesPerInstrument(cleanNotes, graph.notesPerInstrument)
    syncedSegments = _buildSyncedSegments(structure.segments, beatRes, kTonic, kMode, kFifths, effKeyConf)
    newStruct = structure.model_copy(
        update={
            "globalTempoBpm": beatRes.globalTempoBpm, "globalTimeSigNum": beatRes.timeSigNum,
            "globalTimeSigDen": beatRes.timeSigDen, "globalKeyTonic": kTonic,
            "globalKeyMode": kMode, "globalKeyFifths": kFifths,
            "globalKeyConfidence": round(float(effKeyConf), 4), "beatTimesSec": beatRes.beatTimesSec,
            "downbeatBeatIndices": beatRes.downbeatBeatIndices, "tempoChanges": beatRes.tempoChanges,
            "regimeBoundariesSec": list(beatRes.regimeBoundariesSec), "leadInSec": effLeadIn,
            "segments": syncedSegments,
        }
    )
    newGraph = graph.model_copy(
        update={
            "notes": cleanNotes, "notesPerInstrument": counts, "pedals": trimmedPedals,
            "tempoBpm": beatRes.globalTempoBpm, "timeSigNum": beatRes.timeSigNum,
            "timeSigDen": beatRes.timeSigDen, "keyFifths": kFifths, "keyMode": kMode,
            "barLocalKeys": localBarKeys, "beatTimesSec": beatRes.beatTimesSec,
            "downbeatBeatIndices": beatRes.downbeatBeatIndices, "tempoChanges": beatRes.tempoChanges,
            "tempoCurves": beatRes.tempoCurves, "regimeBoundariesSec": list(beatRes.regimeBoundariesSec),
            "leadInSec": effLeadIn, "hallProfile": hallProf.model_dump(),
        }
    )
    return newGraph, newStruct


def _mergeConcertoGraphs(
    pianoGraph: CandidateNoteGraph, orchGraph: CandidateNoteGraph, preset: InstrumentationPreset,
) -> CandidateNoteGraph:
    pianoIds = {i.id for i in preset.instruments if i.family == "keyboard" or "piano" in i.id.lower()}
    pNotes = [n for n in pianoGraph.notes if n.instrumentId in pianoIds]
    pIdx: dict[int, list[float]] = {}
    for n in pNotes:
        pIdx.setdefault(int(n.midiPitch), []).append(float(n.onsetSec))
    keptOrch = [
        n for n in orchGraph.notes
        if n.instrumentId not in pianoIds and not any(abs(float(n.onsetSec) - pt) <= 0.045 for pt in pIdx.get(int(n.midiPitch), ()))
    ]
    merged = sorted(pNotes + keptOrch, key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    counts = _countNotesPerInstrument(merged, {i.id: 0 for i in preset.instruments})
    return pianoGraph.model_copy(update={"presetName": preset.name, "notes": merged, "notesPerInstrument": counts})


def _runConcertoFrontends(
    audio: np.ndarray, sr: int, structure: StructureMap, preset: InstrumentationPreset,
    hallProf: HallAcousticProfile, effDevice: str, prior: OrchestrationPrior | None,
    stateTensor: "StateTensor | None", adapterPath: Path | None, yourmt3AdapterPath: Path | None,
    pedalFn: Any,
) -> CandidateNoteGraph:
    pianoInsts = [i for i in preset.instruments if i.family == "keyboard" or "piano" in i.id.lower()]
    orchInsts = [i for i in preset.instruments if i not in pianoInsts]
    pPreset = preset.model_copy(update={"instruments": pianoInsts}) if pianoInsts else preset
    oPreset = preset.model_copy(update={"instruments": orchInsts}) if orchInsts else preset
    pGraph, rawPedals = transcribeSoloPianoNeural(
        audio=audio, structure=structure, preset=pPreset, sampleRate=sr, device=effDevice,
        prior=prior, stateTensor=stateTensor, adapterPath=adapterPath, tuningCents=float(hallProf.tuningCents),
    )
    pGraph = pGraph.model_copy(update={"pedals": pedalFn(rawPedals), "hallProfile": hallProf.model_dump()})
    oGraph = transcribeOrchestraNeural(
        audio=audio, structure=structure, preset=oPreset, sampleRate=sr, device=effDevice,
        stateTensor=stateTensor, adapterPath=yourmt3AdapterPath,
    )
    return _mergeConcertoGraphs(pGraph, oGraph, preset)


def _runNeuralFrontend(
    audio: np.ndarray, sr: int, structure: StructureMap, preset: InstrumentationPreset,
    hallProf: HallAcousticProfile, soloPianoMode: bool, seedNotes: list[NoteEvent] | None,
    prior: OrchestrationPrior | None = None, stateTensor: "StateTensor | None" = None,
    adapterPath: Path | None = None, yourmt3AdapterPath: Path | None = None,
    device: str = "auto", hotDb: "HotSpectralDB | None" = None,
    runPostCleanup: bool = False, neuralBpmMax: float = 260.0, pitchFrontend: str = "",
) -> tuple[CandidateNoteGraph, StructureMap, str]:
    effDevice = resolveInferenceDevice(device)
    def _buildPedals(rawPedals: list[Any]) -> list[PedalEvent]:
        out: list[PedalEvent] = []
        for p in rawPedals:
            if (p.endSec - p.startSec) < 0.04:
                continue
            cc = int(p.ccNumber)
            pKw = {"startSec": round(float(p.startSec), 4), "endSec": round(max(float(p.startSec) + 0.04, float(p.endSec)), 4), "confidence": float(getattr(p, "confidence", 0.85)), "source": str(getattr(p, "source", "neural_piano"))}
            if cc == 67:
                out.append(PedalEvent(ccNumber=67, pedalType="una_corda", **pKw))
            elif cc == 66:
                out.append(PedalEvent(ccNumber=66, pedalType="sostenuto", **pKw))
            elif cc == 64:
                out.append(PedalEvent(ccNumber=64, pedalType="sustain", **pKw))
            else:
                sys.stderr.write(f"WARNING: ignoring unsupported pedal CC {cc} (expected 64/66/67).\n")
        return out

    if soloPianoMode:
        graph, rawPedals = transcribeSoloPianoNeural(
            audio=audio, structure=structure, preset=preset, sampleRate=sr, device=effDevice,
            prior=prior, stateTensor=stateTensor, adapterPath=adapterPath, tuningCents=float(hallProf.tuningCents),
        )
        graph = graph.model_copy(update={"pedals": _buildPedals(rawPedals), "hallProfile": hallProf.model_dump()})
        frontendMode = "neural_piano_transkun"
    elif pitchFrontend == "dual_head_concerto":
        graph = _runConcertoFrontends(audio, sr, structure, preset, hallProf, effDevice, prior, stateTensor, adapterPath, yourmt3AdapterPath, _buildPedals)
        frontendMode = "dual_head_concerto"
    else:
        graph = transcribeOrchestraNeural(
            audio=audio, structure=structure, preset=preset, sampleRate=sr, device=effDevice,
            stateTensor=stateTensor, adapterPath=yourmt3AdapterPath,
        )
        graph = graph.model_copy(update={"hallProfile": hallProf.model_dump()})
        frontendMode = "neural_orchestra_yourmt3_moe"

    if seedNotes:
        graph = fuseSeedMidi(graph, seedNotes)
    if soloPianoMode and runPostCleanup:
        graph, _ = sanitizeAcousticBleedAndEchoes(graph=graph, audio=audio, sampleRate=sr, tuningCents=float(hallProf.tuningCents), stateTensor=stateTensor)
    graph, structure = _syncNeuralBeatsAndKeys(
        graph=graph, structure=structure, audio=audio, sr=sr,
        soloPianoMode=soloPianoMode, hallProf=hallProf, stateTensor=stateTensor, bpmMax=neuralBpmMax,
    )
    if soloPianoMode and runPostCleanup and hotDb is not None and stateTensor is not None:
        graph, _ = applyT5OnsetAndDualOffsetFusion(graph=graph, hotDb=hotDb, stateTensor=stateTensor, hallRt60Sec=float(hallProf.rt60Sec))
    return graph, structure, frontendMode


def _runNmfRopetreeFrontend(
    audio: np.ndarray, sr: int, structure: StructureMap, preset: InstrumentationPreset,
    store: DeTailStore, prior: OrchestrationPrior, cfg: EngineConfig, codecProfile: CodecProfile,
    effectiveDynKey: str, effectiveRunId: str, seedNotes: list[NoteEvent] | None,
    hotDb: "HotSpectralDB | None" = None, hallTuningBins: float = 0.0,
) -> tuple[CandidateNoteGraph, list[NoteEvent], int, float | None, dict[int, ResidualBar]]:
    effSyn = store.loadSynTuningBins(preset.name)
    vObsPre = hotDb.vCqt if hotDb is not None else None
    graph = transcribeAudioNmf(
        audio=audio, structure=structure, preset=preset, store=store, cqtCfg=cfg.cqt,
        nmfCfg=cfg.nmf, dynamic=effectiveDynKey, seedNotes=seedNotes, vObsPrecomputed=vObsPre,
    )
    tree = partitionGraphIntoRopeTree(graph=graph, audio=audio, sampleRate=sr, preset=preset, ropeCfg=cfg.ropetree)
    latestBars: dict[int, ResidualBar] = {}

    def _evalDirty(dirtySlices: list[RopeSlice]) -> dict[int, float]:
        if not cfg.synthesis.renderDirtySlices:
            return {s.sliceIndex: graph.nmfReconstructionError for s in dirtySlices}
        resMap, bars = evaluateDirtySlicesMusescore(
            dirtySlices=dirtySlices, fullAudio=audio, sampleRate=sr, baseGraph=graph, preset=preset,
            cqtCfg=cfg.cqt, exportCfg=cfg.export, store=store, runId=effectiveRunId,
            musescorePath=cfg.musescorePath, ffmpegPath=cfg.ffmpegPath,
            dirtyThreshold=cfg.ropetree.residualDirtyThreshold, codecProfile=codecProfile,
            obsTuningBins=hallTuningBins, synTuningBins=effSyn,
        )
        for rb in bars:
            latestBars[rb.measureNumber] = rb
        return resMap

    tree, itersDone, _ = runAdaptiveRefinementLoop(
        tree=tree, fullAudio=audio, sampleRate=sr, preset=preset, store=store, prior=prior,
        cqtCfg=cfg.cqt, nmfCfg=cfg.nmf, ropeCfg=cfg.ropetree, residualEvalFn=_evalDirty,
        dynamic=effectiveDynKey, vObsPrecomputed=vObsPre,
    )
    refinedNotes = tree.flattenNotes()
    allS = tree.allSlices()
    if refinedNotes or allS:
        refCounts: dict[str, int] = {inst.id: 0 for inst in preset.instruments}
        for n in refinedNotes:
            refCounts[n.instrumentId] = refCounts.get(n.instrumentId, 0) + 1
        graph = graph.model_copy(update={"notes": refinedNotes, "notesPerInstrument": refCounts})
    meanRes = round(float(np.mean([s.cqtResidual for s in allS])), 5) if allS else None
    return graph, refinedNotes, itersDone, meanRes, latestBars


def runFrontendStage(
    audio: np.ndarray, sr: int, structure: StructureMap, preset: InstrumentationPreset,
    store: DeTailStore, prior: OrchestrationPrior, hallProf: HallAcousticProfile,
    routingPlan: FeatureRoutingPlan, cfg: EngineConfig, codecProfile: CodecProfile,
    effectiveDynKey: str, effectiveRunId: str, seedNotes: list[NoteEvent] | None,
    stateTensor: "StateTensor | None" = None, hotDb: "HotSpectralDB | None" = None,
) -> FrontendStageOutput:
    soloPianoMode = isSoloPianoPreset(preset)
    if routingPlan.pitchFrontend == "monophonic_f0":
        validateRoutingPlanExecutable(
            routingPlan, soloPianoMode=soloPianoMode, neuralOrchAvailable=DEFAULT_YOURMT3_CKPT.is_file(),
            durationSec=structure.durationSec, nInstruments=len(preset.instruments),
        )
    requestedNeuralOrch = routingPlan.pitchFrontend in ("yourmt3_orchestra", "dual_head_concerto")
    neuralOrchMode = (
        (not soloPianoMode) and requestedNeuralOrch and len(preset.instruments) >= 4
        and structure.durationSec >= 15.0 and DEFAULT_YOURMT3_CKPT.is_file()
    )
    if soloPianoMode or neuralOrchMode:
        graph, structure, frontendMode = _runNeuralFrontend(
            audio=audio, sr=sr, structure=structure, preset=preset, hallProf=hallProf,
            soloPianoMode=soloPianoMode, seedNotes=seedNotes, prior=prior,
            stateTensor=stateTensor, adapterPath=cfg.transkunAdapterPath,
            yourmt3AdapterPath=cfg.yourmt3AdapterPath, device=cfg.inferenceDevice,
            hotDb=hotDb, runPostCleanup=True, neuralBpmMax=cfg.structure.neuralBpmMax,
            pitchFrontend=routingPlan.pitchFrontend,
        )
        return FrontendStageOutput(
            graph=graph, structure=structure, refinedNotes=graph.notes, frontendMode=frontendMode,
            soloPianoMode=soloPianoMode, neuralOrchMode=neuralOrchMode, itersDone=0,
            meanSliceRes=None, latestBarsByMeasure={},
        )
    if requestedNeuralOrch and not soloPianoMode:
        sys.stderr.write(
            f"WARNING: routingPlan requested '{routingPlan.pitchFrontend}' but fell back to "
            f"'calibrated_cqt_nmf' (instruments={len(preset.instruments)}, "
            f"durationSec={structure.durationSec:.1f}, ckptExists={DEFAULT_YOURMT3_CKPT.is_file()}).\n"
        )
    graph, refinedNotes, itersDone, meanRes, latestBars = _runNmfRopetreeFrontend(
        audio=audio, sr=sr, structure=structure, preset=preset, store=store, prior=prior,
        cfg=cfg, codecProfile=codecProfile, effectiveDynKey=effectiveDynKey,
        effectiveRunId=effectiveRunId, seedNotes=seedNotes, hotDb=hotDb,
        hallTuningBins=float(hallProf.tuningBins),
    )
    return FrontendStageOutput(
        graph=graph, structure=structure, refinedNotes=refinedNotes, frontendMode="calibrated_cqt_nmf",
        soloPianoMode=False, neuralOrchMode=False, itersDone=itersDone,
        meanSliceRes=meanRes, latestBarsByMeasure=latestBars,
    )


def _resolveUniversePath(cfg: EngineConfig, preset: InstrumentationPreset, soloPianoMode: bool) -> Path:
    universePath = Path(cfg.dna.universeDbPath)
    if universePath.name != "dna_universe.smmdna":
        return universePath
    v2Db = universePath.parent / "dna_universe_v2.smmdna"
    pianoDb = universePath.parent / "dna_universe_piano.smmdna"
    if soloPianoMode:
        if v2Db.is_file():
            return v2Db
        if pianoDb.is_file():
            return pianoDb
    orchDb = universePath.parent / "dna_universe_orchestra.smmdna"
    if preset.name == "full_orchestra" and orchDb.is_file():
        return orchDb
    if v2Db.is_file():
        return v2Db
    return universePath


def _expandAllowedStyleAliases(rawStyles: list[str] | None) -> set[str] | None:
    if not rawStyles:
        return None
    expanded: set[str] = set()
    for tok in rawStyles:
        low = tok.strip().lower()
        if not low:
            continue
        expanded.add(low)
        expanded.update(_DNA_ERA_STYLE_ALIASES.get(low, ()))
    return expanded or None


def runDnaBridgeStage(
    graph: CandidateNoteGraph, preset: InstrumentationPreset, prior: OrchestrationPrior,
    cfg: EngineConfig, audio: np.ndarray, sr: int, store: DeTailStore,
    effectiveDynKey: str, pieceStem: str, soloPianoMode: bool,
    codecProfile: CodecProfile | None = None,
) -> DnaStageOutput:
    if not cfg.dna.enableDnaBridge:
        return DnaStageOutput(graph=graph, prior=prior, songDna=None, universeStore=None, dnaNormBefore=None, universePath=None)
    isExplicitCustomPath = Path(cfg.dna.universeDbPath).resolve() != DEFAULT_DNA_UNIVERSE_DB.resolve()
    universePath = _resolveUniversePath(cfg, preset, soloPianoMode)
    if not universePath.is_file():
        if isExplicitCustomPath:
            raise FileNotFoundError(f"Explicit DNA universe DB not found: {universePath}")
        sys.stderr.write(f"WARNING: default DNA universe DB not found ({universePath}); skipping DNA bridge.\n")
        return DnaStageOutput(graph=graph, prior=prior, songDna=None, universeStore=None, dnaNormBefore=None, universePath=None)
    effCodec = codecProfile if codecProfile is not None else cfg.dna.codecProfile
    dnaDynKey = (
        effectiveDynKey.strip()
        if (effectiveDynKey and effectiveDynKey.strip())
        else dynamicStorageKey(cfg.calibration.probeDynamic, effCodec)
    )
    universeStore = DNAUniverseStore(universePath)
    try:
        effAllowed = _expandAllowedStyleAliases(cfg.dna.allowedStyles)
        songDna = solveSongDna(
            graph=graph, preset=preset, universeStore=universeStore, audio=audio,
            sampleRate=sr, calibrationStore=store, dynamicKey=dnaDynKey, cqtCfg=cfg.cqt,
            pieceId=pieceStem, topK=cfg.dna.topKMatches, vebKeyRadius=cfg.dna.vebCandidateRadius,
            allowedStyles=effAllowed,
        )
    finally:
        closeFn = getattr(universeStore, "close", None)
        if callable(closeFn):
            closeFn()
    prior = adaptPriorToDna(prior, songDna)
    graph = graph.model_copy(update={"softDnaSummary": summarizeSoftDna(songDna)})
    return DnaStageOutput(
        graph=graph, prior=prior, songDna=songDna,
        universeStore=None, dnaNormBefore=songDna.meanInternalNorm, universePath=universePath,
    )
