"""Neural frontend orchestration (Transkun V2 Solo Piano, YourMT3+ Orchestra/Cello, Dual-Head Concerto)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from engine.conductor.RoutingPolicy import FeatureRoutingPlan, planFeatureRouting
from engine.Config import EngineConfig
from engine.coupled.DomainFusionContract import resolveInferenceDevice
from engine.coupled.PosteriorAttributeFuser import applyT5OnsetAndDualOffsetFusion
from engine.ingress.HallReverb import HallAcousticProfile
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import (
    BeatWindow,
    CandidateNoteGraph,
    InstrumentationPreset,
    NoteEvent,
    PedalEvent,
    StructureMap,
)
from engine.spectral.AcousticBleedAndEchoSanitizer import sanitizeAcousticBleedAndEchoes
from engine.spectral.DilatedTcn import styleFilmScope
from engine.spectral.NeuralOrchestra import (
    DEFAULT_YOURMT3_CKPT,
    hasAvailableYourmt3Ckpt,
    transcribeOrchestraNeural,
)
from engine.spectral.NeuralPiano import isSoloPianoPreset, transcribeSoloPianoNeural
from engine.spectral.PedalCleaner import _demudPedalsHarmonicHalfpedal
from engine.structure import detectKeyFromNotes, detectLocalBarKeysViterbi, trackDynamicBeatsAndTempo
from engine.structure.BarGridSSOT import beatsPerBarForMeter, buildCanonicalBarWindows
from engine.structure.BeatTracker import _trimTailApplauseGlitches
from engine.style.StylePrior import StylePriorBundle, inferStyleContext

if TYPE_CHECKING:
    from engine.coupled.StateTensor import StateTensor
    from engine.spectral.HotSpectralDB import HotSpectralDB


@dataclass
class FrontendStageOutput:
    graph: CandidateNoteGraph
    structure: StructureMap
    frontendMode: str
    soloPianoMode: bool
    neuralOrchMode: bool


def computeRoutingPlan(
    preset: InstrumentationPreset,
    hallProf: HallAcousticProfile | None,
) -> FeatureRoutingPlan:
    return planFeatureRouting(
        preset=preset,
        hallRt60Sec=float(hallProf.rt60Sec) if hallProf is not None else 0.0,
        tuningCents=float(hallProf.tuningCents) if hallProf is not None else 0.0,
    )


def _trimTailPedalsAndPosteriors(
    pedals: list[PedalEvent],
    cleanNotes: list[NoteEvent],
    stateTensor: StateTensor | None,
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
    num = max(1, int(timeSigNum))
    den = int(timeSigDen)
    cycle = (num // 3) if (den == 8 and num in (6, 9, 12)) else num
    for i in range(len(segBeats) - 1):
        b0 = float(segBeats[i])
        b1 = float(segBeats[i + 1])
        if b1 > b0 + 1e-4:
            wins.append(
                BeatWindow(
                    windowIndex=len(wins),
                    startBeat=float(i),
                    endBeat=float(i + 1),
                    startSec=round(b0, 4),
                    endSec=round(b1, 4),
                    label=f"{(i % cycle) + 1}/{cycle}",
                )
            )
    return wins


def _countNotesPerInstrument(cleanNotes: list[NoteEvent], baseKeys: dict[str, int]) -> dict[str, int]:
    counts: dict[str, int] = {k: 0 for k in baseKeys}
    for n in cleanNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return counts


def _resolveSafeLeadInSec(baseLeadIn: float, beatTimesSec: list[float], cleanNotes: list[NoteEvent]) -> float:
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
    hallProf: HallAcousticProfile,
    stateTensor: StateTensor | None = None,
    bpmMax: float = 260.0,
    styleBundle: StylePriorBundle | None = None,
) -> tuple[CandidateNoteGraph, StructureMap]:
    cleanNotes = _trimTailApplauseGlitches(graph.notes, strictGap=True)
    preStyle = (
        inferStyleContext(cleanNotes, styleBundle, tempoBpm=structure.globalTempoBpm)
        if (styleBundle is not None and cleanNotes)
        else None
    )
    beatRes = trackDynamicBeatsAndTempo(
        audio=audio,
        sampleRate=sr,
        notes=cleanNotes if cleanNotes else None,
        bpmMax=float(bpmMax),
        trimTailGlitches=False,
        styleMeterLogPriors=preStyle.meterLogPriors if preStyle is not None else None,
    )
    bpbVal = beatsPerBarForMeter(beatRes.timeSigNum, beatRes.timeSigDen)
    if not math.isfinite(float(beatRes.globalTempoBpm)) or float(beatRes.globalTempoBpm) <= 0.0:
        raise ValueError(f"Synced tempoBpm must be finite and > 0, got {beatRes.globalTempoBpm}")
    effLeadIn = _resolveSafeLeadInSec(structure.leadInSec, beatRes.beatTimesSec, cleanNotes)
    canonWins = buildCanonicalBarWindows(
        beatTimesSec=beatRes.beatTimesSec,
        downbeatBeatIndices=beatRes.downbeatBeatIndices,
        timeSigNum=beatRes.timeSigNum,
        timeSigDen=beatRes.timeSigDen,
        tempoBpm=beatRes.globalTempoBpm,
        durationSec=structure.durationSec,
        leadInSec=effLeadIn,
    )
    beatsPerBar = float(np.median([w.actualBeatsInBar for w in canonWins])) if canonWins else bpbVal
    kTonic, kMode, kFifths, kConf = detectKeyFromNotes(cleanNotes)
    segConfs = [float(s.keyConfidence) for s in structure.segments if s.keyConfidence > 0.0]
    effKeyConf = kConf if kConf > 0.0 else (float(np.mean(segConfs)) if segConfs else 0.5)
    keyPrior = float(np.clip(0.14 + 0.24 * effKeyConf, 0.18, 0.42))
    with styleFilmScope(preStyle.filmByHead if preStyle is not None else None):
        localBarKeys = detectLocalBarKeysViterbi(
            notes=cleanNotes,
            beatTimesSec=beatRes.beatTimesSec,
            tempoBpm=beatRes.globalTempoBpm,
            beatsPerMeasure=beatsPerBar,
            globalFifths=kFifths,
            globalMode=kMode,
            globalKeyPrior=keyPrior,
            downbeatBeatIndices=beatRes.downbeatBeatIndices,
        )
    if stateTensor is not None:
        stateTensor.leadInSec = effLeadIn

    trimmedPedals = _trimTailPedalsAndPosteriors(graph.pedals, cleanNotes, stateTensor)
    counts = _countNotesPerInstrument(cleanNotes, graph.notesPerInstrument)
    syncedSegments = []
    for seg in structure.segments:
        segBeats = [b for b in beatRes.beatTimesSec if seg.startSec - 1e-4 <= b <= seg.endSec + 1e-4]
        syncedSegments.append(
            seg.model_copy(
                update={
                    "tempoBpm": beatRes.globalTempoBpm,
                    "timeSigNum": beatRes.timeSigNum,
                    "timeSigDen": beatRes.timeSigDen,
                    "keyTonic": kTonic,
                    "keyMode": kMode,
                    "keyFifths": kFifths,
                    "keyConfidence": round(float(effKeyConf), 4),
                    "beatTimesSec": segBeats,
                    "windows": _rebuildSegmentWindows(segBeats, beatRes.timeSigNum, beatRes.timeSigDen),
                }
            )
        )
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
            "timeSigChanges": list(beatRes.timeSigChanges),
            "regimeBoundariesSec": list(beatRes.regimeBoundariesSec),
            "leadInSec": effLeadIn,
            "segments": syncedSegments,
        }
    )
    newGraph = graph.model_copy(
        update={
            "notes": cleanNotes,
            "notesPerInstrument": counts,
            "pedals": trimmedPedals,
            "tempoBpm": beatRes.globalTempoBpm,
            "timeSigNum": beatRes.timeSigNum,
            "timeSigDen": beatRes.timeSigDen,
            "keyFifths": kFifths,
            "keyMode": kMode,
            "barLocalKeys": localBarKeys,
            "beatTimesSec": beatRes.beatTimesSec,
            "downbeatBeatIndices": beatRes.downbeatBeatIndices,
            "tempoChanges": beatRes.tempoChanges,
            "timeSigChanges": list(beatRes.timeSigChanges),
            "tempoCurves": beatRes.tempoCurves,
            "regimeBoundariesSec": list(beatRes.regimeBoundariesSec),
            "leadInSec": effLeadIn,
            "hallProfile": hallProf.model_dump(),
        }
    )
    return newGraph, newStruct


def _buildPedals(rawPedals: list[Any]) -> list[PedalEvent]:
    out: list[PedalEvent] = []
    ccMap = {64: "sustain", 66: "sostenuto", 67: "una_corda"}
    for p in rawPedals:
        if (p.endSec - p.startSec) < 0.04:
            continue
        pType = ccMap.get(int(p.ccNumber))
        if pType is None:
            continue
        out.append(
            PedalEvent(
                ccNumber=int(p.ccNumber),
                pedalType=pType,  # type: ignore[arg-type]
                startSec=round(float(p.startSec), 4),
                endSec=round(max(float(p.startSec) + 0.04, float(p.endSec)), 4),
                confidence=float(getattr(p, "confidence", 0.85)),
                source=str(getattr(p, "source", "neural_piano")),  # type: ignore[arg-type]
            )
        )
    return out


def _cleanPianoGraph(
    pianoGraph: CandidateNoteGraph,
    rawPedals: list[Any],
    audio: np.ndarray,
    sr: int,
    durationSec: float,
    hallProf: HallAcousticProfile,
    stateTensor: StateTensor | None,
    preset: InstrumentationPreset | None = None,
) -> CandidateNoteGraph:
    """Apply consistent bleed sanitization and harmonic half-pedal demudding to piano streams."""
    graph = pianoGraph.model_copy(
        update={
            "pedals": _buildPedals(rawPedals),
            "hallProfile": hallProf.model_dump(),
        }
    )
    graph, _ = sanitizeAcousticBleedAndEchoes(
        graph=graph,
        audio=audio,
        sampleRate=sr,
        tuningCents=float(hallProf.tuningCents),
        stateTensor=stateTensor,
        preset=preset,
    )
    if graph.pedals:
        cleanedPedals = _demudPedalsHarmonicHalfpedal(
            graph.pedals,
            graph.notes,
            audio,
            sr,
            float(durationSec),
            hallRt60Sec=float(hallProf.rt60Sec),
        )
        graph = graph.model_copy(update={"pedals": cleanedPedals})
    return graph


def _mergeConcertoGraphs(
    pianoGraph: CandidateNoteGraph,
    orchGraph: CandidateNoteGraph,
    preset: InstrumentationPreset,
) -> CandidateNoteGraph:
    """Merge Transkun piano + YourMT3+ orchestra preserving genuine orchestral/piano unisons."""
    pianoIds = {i.id for i in preset.instruments if i.family == "keyboard" or "piano" in i.id.lower()}
    pNotes = [n for n in pianoGraph.notes if n.instrumentId in pianoIds]
    oNotes = [n for n in orchGraph.notes if n.instrumentId not in pianoIds]
    merged = sorted(pNotes + oNotes, key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    counts = _countNotesPerInstrument(merged, {i.id: 0 for i in preset.instruments})
    return pianoGraph.model_copy(update={"presetName": preset.name, "notes": merged, "notesPerInstrument": counts})


def _runNeuralFrontend(
    audio: np.ndarray,
    sr: int,
    structure: StructureMap,
    preset: InstrumentationPreset,
    hallProf: HallAcousticProfile,
    soloPianoMode: bool,
    prior: OrchestrationPrior | None = None,
    stateTensor: StateTensor | None = None,
    adapterPath: Path | None = None,
    yourmt3AdapterPath: Path | None = None,
    device: str = "auto",
    hotDb: HotSpectralDB | None = None,
    neuralBpmMax: float = 260.0,
    pitchFrontend: str = "",
    styleBundle: StylePriorBundle | None = None,
) -> tuple[CandidateNoteGraph, StructureMap, str]:
    effDevice = resolveInferenceDevice(device)
    hasTranskunPiano = soloPianoMode or (pitchFrontend == "dual_head_concerto")
    if soloPianoMode:
        pGraph, rawPedals = transcribeSoloPianoNeural(
            audio=audio,
            structure=structure,
            preset=preset,
            sampleRate=sr,
            device=effDevice,
            prior=prior,
            stateTensor=stateTensor,
            adapterPath=adapterPath,
            tuningCents=float(hallProf.tuningCents),
            styleBundle=styleBundle,
        )
        graph = _cleanPianoGraph(pGraph, rawPedals, audio, sr, structure.durationSec, hallProf, stateTensor, preset=preset)
        frontendMode = "neural_piano_transkun"
    elif pitchFrontend == "dual_head_concerto":
        pianoInsts = [i for i in preset.instruments if i.family == "keyboard" or "piano" in i.id.lower()]
        orchInsts = [i for i in preset.instruments if i not in pianoInsts]
        pPreset = preset.model_copy(update={"instruments": pianoInsts}) if pianoInsts else preset
        oPreset = preset.model_copy(update={"instruments": orchInsts}) if orchInsts else preset
        pGraph, rawPedals = transcribeSoloPianoNeural(
            audio=audio,
            structure=structure,
            preset=pPreset,
            sampleRate=sr,
            device=effDevice,
            prior=prior,
            stateTensor=stateTensor,
            adapterPath=adapterPath,
            tuningCents=float(hallProf.tuningCents),
            styleBundle=styleBundle,
        )
        pGraph = _cleanPianoGraph(pGraph, rawPedals, audio, sr, structure.durationSec, hallProf, stateTensor, preset=pPreset)
        oGraph = transcribeOrchestraNeural(
            audio=audio,
            structure=structure,
            preset=oPreset,
            sampleRate=sr,
            device=effDevice,
            stateTensor=stateTensor,
            adapterPath=yourmt3AdapterPath,
        )
        oGraph, _ = sanitizeAcousticBleedAndEchoes(
            graph=oGraph,
            audio=audio,
            sampleRate=sr,
            tuningCents=float(hallProf.tuningCents),
            preset=oPreset,
        )
        graph = _mergeConcertoGraphs(pGraph, oGraph, preset)
        frontendMode = "dual_head_concerto"
    else:
        graph = transcribeOrchestraNeural(
            audio=audio,
            structure=structure,
            preset=preset,
            sampleRate=sr,
            device=effDevice,
            stateTensor=stateTensor,
            adapterPath=yourmt3AdapterPath,
        )
        graph = graph.model_copy(update={"hallProfile": hallProf.model_dump()})
        graph, _ = sanitizeAcousticBleedAndEchoes(
            graph=graph,
            audio=audio,
            sampleRate=sr,
            tuningCents=float(hallProf.tuningCents),
            preset=preset,
        )
        frontendMode = "neural_orchestra_yourmt3_moe"

    graph, structure = _syncNeuralBeatsAndKeys(
        graph=graph,
        structure=structure,
        audio=audio,
        sr=sr,
        hallProf=hallProf,
        stateTensor=stateTensor,
        bpmMax=neuralBpmMax,
        styleBundle=styleBundle,
    )
    if hasTranskunPiano and hotDb is not None and stateTensor is not None:
        graph = applyT5OnsetAndDualOffsetFusion(
            graph=graph,
            hotDb=hotDb,
            stateTensor=stateTensor,
            hallRt60Sec=float(hallProf.rt60Sec),
        )
    return graph, structure, frontendMode


def runFrontendStage(
    audio: np.ndarray,
    sr: int,
    structure: StructureMap,
    preset: InstrumentationPreset,
    prior: OrchestrationPrior | None,
    hallProf: HallAcousticProfile,
    routingPlan: FeatureRoutingPlan,
    cfg: EngineConfig,
    stateTensor: StateTensor | None = None,
    hotDb: HotSpectralDB | None = None,
    styleBundle: StylePriorBundle | None = None,
) -> FrontendStageOutput:
    soloPianoMode = isSoloPianoPreset(preset)
    if not soloPianoMode and not hasAvailableYourmt3Ckpt():
        raise FileNotFoundError(
            f"YourMT3+ checkpoint not found for preset '{preset.name}' (expected {DEFAULT_YOURMT3_CKPT} or SMM_YOURMT3_CKPT)."
        )
    neuralOrchMode = not soloPianoMode
    graph, structure, frontendMode = _runNeuralFrontend(
        audio=audio,
        sr=sr,
        structure=structure,
        preset=preset,
        hallProf=hallProf,
        soloPianoMode=soloPianoMode,
        prior=prior,
        stateTensor=stateTensor,
        adapterPath=cfg.transkunAdapterPath,
        yourmt3AdapterPath=cfg.yourmt3AdapterPath,
        device=cfg.inferenceDevice,
        hotDb=hotDb,
        neuralBpmMax=cfg.structure.neuralBpmMax,
        pitchFrontend=routingPlan.pitchFrontend,
        styleBundle=styleBundle,
    )
    return FrontendStageOutput(
        graph=graph,
        structure=structure,
        frontendMode=frontendMode,
        soloPianoMode=soloPianoMode,
        neuralOrchMode=neuralOrchMode,
    )
