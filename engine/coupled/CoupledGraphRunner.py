"""Stateless audio-to-score neural recovery graph runner."""
from __future__ import annotations

import time
import uuid
from pathlib import Path

from engine.conductor.ConductorPass import runConductorPass
from engine.conductor.GlobalController import runGlobalController
from engine.conductor.OrnamentPromoter import promoteHigherOrderOrnaments
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import EngineConfig, loadPreset
from engine.coupled.StateTensor import StateTensor
from engine.export.ExportDirectionMaps import detectOctaveShifts, detectPizzArcoExpressions
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.ingress.CodecProfile import codecBandwidthCeilingHz, resolveEffectiveCodecProfile
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.PipelineFrontend import computeRoutingPlan, runFrontendStage
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, RecoveryResult, StructureMap, toPascalStem
from engine.spectral.CQTNMF import estimateStringMicrotones
from engine.spectral.HotSpectralDB import HotSpectralDB, buildHotSpectralDb
from engine.structure import analyzeStructure, detectLocalBarKeysViterbi
from engine.structure.BarGridSSOT import beatsPerBarForMeter, buildCanonicalBarWindows
from engine.structure.MeterTempoMap import _buildPiecewiseTempoMap, alignMeterPerRegimeAndDownbeats
from engine.structure.OnsetEnvelopes import _buildHybridEnvelopes, _sanitizeAudioMono
from engine.style.StylePriorStore import loadStylePriorBundle
from engine.style.SymbolicStylePrior import inferSymbolicStylePrior
from engine.synthesis.ArticulationFSM import applyArticulationFsm


def _applyStyleMeterPrior(
    graph: CandidateNoteGraph,
    structure: StructureMap,
    audio,
    sr: int,
    styleMeterLogPriors: dict[tuple[int, int], float],
) -> tuple[CandidateNoteGraph, StructureMap]:
    if len(graph.beatTimesSec) < 8 or not any(abs(v) > 1e-6 for v in styleMeterLogPriors.values()):
        return graph, structure
    mono = _sanitizeAudioMono(audio)
    _, envBass, _, _, _ = _buildHybridEnvelopes(audio=mono, sampleRate=sr, notes=graph.notes or None, fps=100)
    rbBeats = sorted(
        {
            min(range(len(graph.beatTimesSec)), key=lambda i: abs(float(graph.beatTimesSec[i]) - float(tRb)))
            for tRb in graph.regimeBoundariesSec
        }
    )
    tsNum, tsDen, downbeats, tsChanges = alignMeterPerRegimeAndDownbeats(
        graph.beatTimesSec,
        envBass,
        mono,
        sr,
        rbBeats,
        fps=100,
        styleMeterLogPriors=styleMeterLogPriors,
    )
    curSigKey = [(c.measureNumber, c.timeSigNum, c.timeSigDen) for c in graph.timeSigChanges]
    newSigKey = [(c.measureNumber, c.timeSigNum, c.timeSigDen) for c in tsChanges]
    if (tsNum, tsDen) == (graph.timeSigNum, graph.timeSigDen) and curSigKey == newSigKey:
        return graph, structure
    globalBpm, tempoChanges, tempoCurves = _buildPiecewiseTempoMap(
        graph.beatTimesSec, tsNum, rbBeats, downbeats=downbeats, timeSigDen=tsDen, timeSigChanges=tsChanges,
    )
    localBarKeys = detectLocalBarKeysViterbi(
        notes=graph.notes,
        beatTimesSec=graph.beatTimesSec,
        tempoBpm=globalBpm,
        beatsPerMeasure=beatsPerBarForMeter(tsNum, tsDen),
        globalFifths=graph.keyFifths,
        globalMode=graph.keyMode,
        downbeatBeatIndices=downbeats,
    )
    newStruct = structure.model_copy(
        update={
            "globalTempoBpm": globalBpm,
            "globalTimeSigNum": tsNum,
            "globalTimeSigDen": tsDen,
            "downbeatBeatIndices": downbeats,
            "tempoChanges": tempoChanges,
            "timeSigChanges": list(tsChanges),
        }
    )
    newGraph = graph.model_copy(
        update={
            "tempoBpm": globalBpm,
            "timeSigNum": tsNum,
            "timeSigDen": tsDen,
            "downbeatBeatIndices": downbeats,
            "tempoChanges": tempoChanges,
            "timeSigChanges": list(tsChanges),
            "tempoCurves": tempoCurves,
            "barLocalKeys": localBarKeys,
        }
    )
    return newGraph, newStruct


def _buildBarBounds(structure: StructureMap, durationSec: float) -> list[tuple[int, float, float]]:
    windows = buildCanonicalBarWindows(
        beatTimesSec=structure.beatTimesSec,
        downbeatBeatIndices=structure.downbeatBeatIndices,
        timeSigNum=structure.globalTimeSigNum,
        timeSigDen=structure.globalTimeSigDen,
        tempoBpm=structure.globalTempoBpm,
        durationSec=durationSec,
        leadInSec=structure.leadInSec,
    )
    return [(w.measureNumber, round(w.startSec, 4), round(w.endSec, 4)) for w in windows]


def runCoupled12WaveGraph(
    inputAudio: str | Path,
    outDir: str | Path,
    cfg: EngineConfig,
    exportMscz: bool = True,
    title: str | None = None,
    runId: str | None = None,
) -> RecoveryResult:
    """Execute the stateless neural audio-to-score recovery pipeline."""
    t0 = time.perf_counter()
    src = Path(inputAudio).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input audio file not found: {src}")
    preset = loadPreset(cfg.preset)
    outRoot = Path(outDir).resolve()
    outRoot.mkdir(parents=True, exist_ok=True)
    effectiveRunId = runId or f"{src.stem}_{uuid.uuid4().hex[:8]}"

    codecProfile = resolveEffectiveCodecProfile(src, cfg.calibration.youtubeCodec)
    syncedCfg = cfg.model_copy(
        update={"calibration": cfg.calibration.model_copy(update={"youtubeCodec": codecProfile})}
    )
    styleBundle = loadStylePriorBundle(syncedCfg.stylePriorPath) if syncedCfg.stylePriorPath is not None else None
    audio, sr = decodeAudio(src, sampleRate=syncedCfg.cqt.sampleRate, ffmpegPath=syncedCfg.ffmpegPath)
    hallProf = estimateHallAcoustics(audio, sampleRate=sr, cqtCfg=syncedCfg.cqt)
    structure = analyzeStructure(audio, sr, sourcePath=src, cfg=syncedCfg.structure)
    routingPlan = computeRoutingPlan(preset, hallProf)
    needsHotDb = routingPlan.pitchFrontend in ("transkun_piano", "dual_head_concerto") and len(audio) >= 4096
    hotDb: HotSpectralDB | None = (
        buildHotSpectralDb(audio=audio, cqtCfg=syncedCfg.cqt, hallProfile=hallProf) if needsHotDb else None
    )
    prior = OrchestrationPrior.loadFromSqlite(syncedCfg.calibration.calibrationDbPath, preset.name)

    with StateTensor.openRun(
        runId=effectiveRunId,
        sampleRate=sr,
        durationSec=structure.durationSec,
        leadInSec=structure.leadInSec,
        tuningCents=float(hallProf.tuningCents),
        codecBandwidthHz=codecBandwidthCeilingHz(codecProfile, sr),
        primaryArchetype=routingPlan.primaryArchetype,
        cqtHopLength=syncedCfg.cqt.hopLength,
    ) as stateTensor:
        fe = runFrontendStage(
            audio=audio,
            sr=sr,
            structure=structure,
            preset=preset,
            prior=prior,
            hallProf=hallProf,
            routingPlan=routingPlan,
            cfg=syncedCfg,
            stateTensor=stateTensor,
            hotDb=hotDb,
        )
        graph = fe.graph
        structure = fe.structure
        if any(inst.family == "strings" for inst in preset.instruments):
            microNotes = estimateStringMicrotones(
                graph.notes,
                audio,
                preset,
                sampleRate=sr,
                referenceA4Hz=float(hallProf.referenceA4Hz),
            )
            graph = graph.model_copy(update={"notes": microNotes})
        styleCadenzaBiases: dict[int, float] | None = None
        if styleBundle is not None and graph.notes:
            styleRes = inferSymbolicStylePrior(graph=graph, preset=preset, bundle=styleBundle)
            styleCadenzaBiases = styleRes.cadenzaBarBias or None
            graph, structure = _applyStyleMeterPrior(graph, structure, audio, sr, styleRes.meterLogPriors)
            graph = graph.model_copy(
                update={
                    "styleSpellingTpcBiasByBar": styleRes.spellingTpcBiasByBar,
                    "styleMeterLogPriors": {
                        f"{num}/{den}": round(float(val), 5) for (num, den), val in styleRes.meterLogPriors.items()
                    },
                }
            )
        barBounds = _buildBarBounds(structure, graph.durationSec)
        graph, _ = promoteHigherOrderOrnaments(
            graph=graph,
            barBounds=barBounds or None,
            preset=preset,
            styleCadenzaBarBiases=styleCadenzaBiases,
        )

        t5 = stateTensor.t5Fusion
        acOff = list(t5.acousticOffsetsSec) if t5 is not None else []
        artNotes = applyArticulationFsm(
            notes=graph.notes,
            tempoBpm=graph.tempoBpm,
            synthCfg=syncedCfg.synthesis,
            hallRt60Sec=float(hallProf.rt60Sec),
            pedals=graph.pedals,
            beatTimesSec=list(graph.beatTimesSec or []) or None,
            beatsPerBar=max(1, int(round(beatsPerBarForMeter(graph.timeSigNum, graph.timeSigDen)))),
            acousticOffsetsSec=acOff if len(acOff) == len(graph.notes) else None,
            preset=preset,
        )
        graph = graph.model_copy(update={"notes": artNotes, "featureRoutingPlan": routingPlan.model_dump()})

        graph = runGlobalController(
            graph=graph,
            audio=audio,
            preset=preset,
            sampleRate=sr,
            stateTensor=stateTensor,
        )

        graph, conductorReport = runConductorPass(
            graph=graph,
            preset=preset,
            cfg=syncedCfg.conductor,
            enableCircle2FamilyPromotion=routingPlan.enableRtreeCircle2FamilyPromotion,
        )
        octaveShifts = detectOctaveShifts(graph.notes, preset)
        pizzArco = detectPizzArcoExpressions(
            graph.notes,
            preset,
            tempoBpm=graph.tempoBpm,
            timeSigNum=graph.timeSigNum,
            timeSigDen=graph.timeSigDen,
            beatTimesSec=list(graph.beatTimesSec or []) or None,
            barBounds=barBounds or None,
            audio=audio,
            sampleRate=sr,
        )
        existingTechInsts = {
            e.instrumentId for e in graph.expressions if e.text.strip().lower() in ("pizz.", "pizz", "arco")
        }
        mergedExpressions = list(graph.expressions) + [e for e in pizzArco if e.instrumentId not in existingTechInsts]
        graph = graph.model_copy(update={"octaveShifts": octaveShifts, "expressions": mergedExpressions})
        graph, _ = quantizeGraphDp(
            graph=graph,
            cfg=syncedCfg.conductor,
            divisionsPerQuarter=syncedCfg.export.divisionsPerQuarter,
        )

        pStem = toPascalStem(src.stem).strip() or "Score"
        scoreTitle = title or f"Recovered - {src.stem}"
        xmlOut = outRoot / f"{pStem}Recovered.musicxml"
        msczOut = (outRoot / f"{pStem}Recovered.mscz") if exportMscz else None
        xmlPath, msczPath = exportCandidateGraph(
            graph=graph,
            preset=preset,
            outMusicxml=xmlOut,
            outMscz=msczOut,
            title=scoreTitle,
            exportCfg=syncedCfg.export,
            musescorePath=syncedCfg.musescorePath,
        )

    counts = {inst.id: 0 for inst in preset.instruments}
    for n in graph.notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return RecoveryResult(
        inputAudio=src,
        musicxmlPath=xmlPath,
        msczPath=msczPath,
        structure=structure,
        noteCount=len(graph.notes),
        notesPerInstrument=counts,
        youtubeCodec=codecProfile,
        frontendMode=fe.frontendMode,
        hairpinCount=len(graph.hairpins),
        tempoCurveCount=len(graph.tempoCurves),
        familyPromotions=int(conductorReport.familyPromotions),
        pedalCount=len(graph.pedals),
        formMarkerCount=len(graph.formMarkers),
        hallRt60Sec=round(float(hallProf.rt60Sec), 3),
        hallTuningA4Hz=round(float(hallProf.referenceA4Hz), 2),
        elapsedSec=round(time.perf_counter() - t0, 3),
    )
