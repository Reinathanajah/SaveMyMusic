"""UNIT-ONLY STATIC SNAPSHOT HARNESS (ANTI-GOODHART §3.5 NOTICE).

Reads pre-saved `out/gate1_verification/winter_wind_transkun_raw.json` strictly to
benchmark HybridRefiner + DNA helpers in isolation. NEVER cite this script as live
HEAD audio-to-score E2E proof — run fresh HEAD inference + `tests/test_live_kissin_truth_gate.py`.
"""
from __future__ import annotations

STATIC_SNAPSHOT_ONLY = True

import json
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.calibration.DeTailStore import DeTailStore
from engine.conductor.ConductorPass import runConductorPass
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import (
    ConductorConfig,
    CQTConfig,
    DATA_DIR,
    DEFAULT_CALIBRATION_DB,
    ExportConfig,
    RopeTreeConfig,
    SynthesisConfig,
    loadPreset,
)
from engine.dna.CorpusBuilder import parseExternalMusicxmlToGraph
from engine.dna.DNABridge import adaptPriorToDna, applyDnaConductorReinforcement
from engine.dna.DNASolver import solveSongDna
from engine.dna.VEBUniverse import DNAUniverseStore
from engine.export.ResidualHeatmap import exportResidualHeatmap
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.ropetree.HybridRefiner import runHybridRopetreeDnaLoop
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, PedalEvent, SegmentStructure, StructureMap
from engine.spectral.NeuralPiano import PedalSpan, RawPianoNote, splitPianoHandsDp
from engine.structure.BeatTracker import trackDynamicBeatsAndTempo
from engine.structure.KeyDetector import detectKeyFromNotes
from engine.synthesis.ArticulationFSM import applyArticulationFsm
from engine.synthesis.DynamicMixerSolver import solveDynamicsAndMixer
from scripts.benchmarks.test_gate1_neural_piano import evaluateGate1AgainstGt


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"UNIT 1E FAILURE: {msg}")


def runUnit1e() -> dict:
    t0 = time.perf_counter()
    audioPath = DATA_DIR / "blind_benchmarks" / "chopin_winter_wind" / "live_recording.flac"
    gtXml = DATA_DIR / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
    rawCache = ROOT / "out" / "gate1_verification" / "winter_wind_transkun_raw.json"
    dnaDb = DATA_DIR / "dna_universe_piano.smmdna"

    _require(audioPath.exists(), f"Missing Winter Wind audio: {audioPath}")
    _require(rawCache.exists(), f"Missing Winter Wind raw cache: {rawCache}")
    _require(dnaDb.exists(), f"Missing piano DNA blackbox: {dnaDb}")

    preset = loadPreset("solo_piano")
    cqtCfg = CQTConfig()
    store = DeTailStore(DEFAULT_CALIBRATION_DB)
    prior = OrchestrationPrior.loadFromSqlite(DEFAULT_CALIBRATION_DB, "solo_piano")
    y, sr = decodeAudio(audioPath, sampleRate=cqtCfg.sampleRate)
    durSec = len(y) / float(sr)
    hall = estimateHallAcoustics(y, sampleRate=sr, cqtCfg=cqtCfg)

    rawPayload = json.loads(rawCache.read_text(encoding="utf-8"))
    rawNotes = [RawPianoNote(**x) for x in rawPayload["notes"]]
    rawPedals = [PedalSpan(**x) for x in rawPayload["pedals"]]

    initStruct = StructureMap(
        sourcePath=audioPath,
        durationSec=durSec,
        sampleRate=sr,
        globalTempoBpm=112.0,
        segments=[SegmentStructure(segmentIndex=0, startSec=0.0, endSec=durSec, tempoBpm=112.0)],
    )

    # Pass 1: Direct Neural Notes -> Gate 2 Dynamic Beats -> Key -> Articulation -> Dynamics -> 2D R-Tree -> vEB DNA
    splitNotes = splitPianoHandsDp(rawNotes, rhId="piano_rh", lhId="piano_lh")
    counts = {"piano_rh": 0, "piano_lh": 0}
    for n in splitNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    graph = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=initStruct.durationSec,
        tempoBpm=initStruct.globalTempoBpm,
        notes=splitNotes,
        notesPerInstrument=counts,
        pedals=[
            PedalEvent(ccNumber=p.ccNumber, startSec=round(p.startSec, 4), endSec=round(max(p.startSec + 0.04, p.endSec), 4), instrumentId="piano_lh")
            for p in rawPedals
            if (p.endSec - p.startSec) >= 0.04
        ],
        hallProfile=hall.model_dump(),
    )
    beatRes = trackDynamicBeatsAndTempo(y, sr, notes=graph.notes)
    kTonic, kMode, kFifths, _ = detectKeyFromNotes(graph.notes)

    struct = initStruct.model_copy(
        update={
            "globalTempoBpm": beatRes.globalTempoBpm,
            "globalTimeSigNum": beatRes.timeSigNum,
            "globalTimeSigDen": beatRes.timeSigDen,
            "globalKeyTonic": kTonic,
            "globalKeyMode": kMode,
            "globalKeyFifths": kFifths,
            "beatTimesSec": beatRes.beatTimesSec,
            "downbeatBeatIndices": beatRes.downbeatBeatIndices,
            "tempoChanges": beatRes.tempoChanges,
        }
    )
    graph = graph.model_copy(
        update={
            "tempoBpm": beatRes.globalTempoBpm,
            "timeSigNum": beatRes.timeSigNum,
            "timeSigDen": beatRes.timeSigDen,
            "keyFifths": kFifths,
            "keyMode": kMode,
            "beatTimesSec": beatRes.beatTimesSec,
            "downbeatBeatIndices": beatRes.downbeatBeatIndices,
            "tempoChanges": beatRes.tempoChanges,
            "tempoCurves": beatRes.tempoCurves,
        }
    )

    artNotes = applyArticulationFsm(
        graph.notes, tempoBpm=graph.tempoBpm, synthCfg=SynthesisConfig(), store=store, presetName=preset.name
    )
    graph = graph.model_copy(update={"notes": artNotes})
    graph, _ = solveDynamicsAndMixer(
        graph, y, preset, store, cqtCfg=cqtCfg, synthCfg=SynthesisConfig(), dynamicRef="mf@social_lossy_mix"
    )
    graph, _ = runConductorPass(graph, preset, struct, cfg=ConductorConfig())

    universe = DNAUniverseStore(dnaDb)
    songDna = solveSongDna(
        graph=graph,
        preset=preset,
        universeStore=universe,
        audio=y,
        sampleRate=sr,
        calibrationStore=store,
        dynamicKey="mf@social_lossy_mix",
        cqtCfg=cqtCfg,
        pieceId="winter_wind_unit1e",
    )
    adaptedPrior = adaptPriorToDna(prior, songDna)
    graph, _ = applyDnaConductorReinforcement(graph, preset, songDna)
    graph, _ = quantizeGraphDp(graph, cfg=ConductorConfig())

    gtGraph = parseExternalMusicxmlToGraph(gtXml, preset, maxBars=200)
    _require(gtGraph is not None, "Failed to parse Winter Wind GT")
    beforeMir = evaluateGate1AgainstGt(graph.notes, gtGraph, durSec)

    # Pass 2: Closed-Loop Adaptive Rope-Tree + DNA-Adapted Prior + Live MuseSounds Core + Hall RT60
    runId = "unit1e_winter_wind_verify"
    outDir = ROOT / "out" / "fase1_ablation"
    outDir.mkdir(parents=True, exist_ok=True)

    refinedGraph, residualBars, ropeRep = runHybridRopetreeDnaLoop(
        graph=graph,
        fullAudio=y,
        sampleRate=sr,
        preset=preset,
        store=store,
        adaptedPrior=adaptedPrior,
        hall=hall,
        cqtCfg=cqtCfg,
        ropeCfg=RopeTreeConfig(barsPerSlice=4),
        exportCfg=ExportConfig(),
        runId=runId,
        codecProfile="social_lossy_mix",
        maxDirtySlicesToRefine=4,
        renderMusesounds=True,
    )
    afterMir = evaluateGate1AgainstGt(refinedGraph.notes, gtGraph, durSec)

    hmJson, hmHtml = exportResidualHeatmap(
        residualBars=residualBars,
        outDir=outDir,
        stem="unit1e_winter_wind",
        title="Unit 1E Winter Wind - MuseSounds Core + Hall RT60 Residual Heatmap",
        metadata={
            "preset": "solo_piano",
            "hall_rt60_sec": hall.rt60Sec,
            "tuning_a4_hz": hall.referenceA4Hz,
            "dna_dominant_style": songDna.dominantStyle,
            "dna_chromatic_tolerance": round(adaptedPrior.chromaticTolerance, 4),
        },
        songDna=songDna,
    )

    # Verify SQLite slice_residuals persistence
    with sqlite3.connect(str(DEFAULT_CALIBRATION_DB)) as conn:
        dbRows = int(
            conn.execute("SELECT COUNT(*) FROM slice_residuals WHERE run_id=?", (runId,)).fetchone()[0]
        )

    # Hard Unit 1E acceptance gates
    _require(songDna.dominantStyle == "chopin", f"Expected blind DNA chopin, got {songDna.dominantStyle}")
    _require(
        adaptedPrior.chromaticTolerance > 0.0,
        f"Expected DNA-adapted chromatic_tolerance > 0, got {adaptedPrior.chromaticTolerance}",
    )
    _require(
        95 <= len(residualBars) <= 97,
        f"Expected 95..97 ResidualBars (100% coverage), got {len(residualBars)}",
    )
    _require(dbRows == len(residualBars), f"SQLite slice_residuals rows mismatch: {dbRows} vs {len(residualBars)}")
    _require(ropeRep.musesoundsRendersExecuted >= 1, "Expected >= 1 live MuseSounds Core render")
    _require(
        ropeRep.meanBarResidualAfter <= ropeRep.meanBarResidualBefore + 1e-5,
        f"Bar residual regressed: {ropeRep.meanBarResidualBefore} -> {ropeRep.meanBarResidualAfter}",
    )
    _require(
        afterMir["mir_eval_onset_100ms_F1"] >= beforeMir["mir_eval_onset_100ms_F1"] - 0.002,
        f"Onset F1 regressed after Pass 2: {beforeMir['mir_eval_onset_100ms_F1']} -> {afterMir['mir_eval_onset_100ms_F1']}",
    )
    _require(hmHtml.exists() and hmHtml.stat().st_size > 2000, f"Heatmap HTML missing or tiny: {hmHtml}")
    _require(hmJson.exists() and hmJson.stat().st_size > 1000, f"Heatmap JSON missing or tiny: {hmJson}")

    # Summary stats of per-bar residual distribution
    barVals = [rb.cqtResidual for rb in residualBars]
    bestBars = sorted(residualBars, key=lambda b: b.cqtResidual)[:5]
    worstBars = sorted(residualBars, key=lambda b: -b.cqtResidual)[:5]

    report = {
        "unit": "1E_two_pass_dna_and_ropetree_musesounds_hall_loop",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "dna_pass1": {
            "dominant_style": songDna.dominantStyle,
            "composer_affinity": songDna.composerAffinity,
            "chromatic_tolerance": round(adaptedPrior.chromaticTolerance, 4),
            "mean_internal_norm": round(songDna.meanInternalNorm, 4),
            "dna_hex": songDna.songDnaHex,
        },
        "ropetree_pass2": {
            "total_measures": ropeRep.totalMeasures,
            "total_slices": ropeRep.totalSlices,
            "dirty_slices_initial": ropeRep.dirtySlicesInitial,
            "dirty_slices_inspected": ropeRep.dirtySlicesInspected,
            "slices_improved": ropeRep.slicesImproved,
            "slices_kept_monotonic": ropeRep.slicesKeptMonotonic,
            "musesounds_renders_executed": ropeRep.musesoundsRendersExecuted,
            "mean_bar_residual_before": ropeRep.meanBarResidualBefore,
            "mean_bar_residual_after": ropeRep.meanBarResidualAfter,
            "min_bar_residual": round(min(barVals), 4),
            "max_bar_residual": round(max(barVals), 4),
            "best_5_bars": [(b.measureNumber, b.cqtResidual) for b in bestBars],
            "worst_5_bars": [(b.measureNumber, b.cqtResidual) for b in worstBars],
            "sqlite_persisted_bars": dbRows,
            "heatmap_html": str(hmHtml),
            "heatmap_json": str(hmJson),
        },
        "mir_ablation": {
            "before_onset_100ms_F1": beforeMir["mir_eval_onset_100ms_F1"],
            "after_onset_100ms_F1": afterMir["mir_eval_onset_100ms_F1"],
            "before_hand_split": beforeMir["hand_split_accuracy"],
            "after_hand_split": afterMir["hand_split_accuracy"],
        },
        "status": "PASSED",
    }
    outPath = outDir / "unit1e_report.json"
    outPath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    runUnit1e()
