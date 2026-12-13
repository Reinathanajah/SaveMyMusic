from __future__ import annotations

import json
import sqlite3
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import librosa
import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import calibratePreset, runMusescoreBatch
from engine.Config import (
    CQTConfig,
    CalibrationConfig,
    DATA_DIR,
    DEFAULT_CALIBRATION_DB,
    DEFAULT_DNA_UNIVERSE_DB,
    EngineConfig,
    PROJECT_ROOT,
    loadPreset,
)
from engine.dna import (
    DEFAULT_BLIND_BENCHMARK_DIR,
    DEFAULT_EXTERNAL_CORPUS_DIR,
    DEFAULT_SCALED_CORPUS_DIR,
    DNAUniverseStore,
    fetchBlindBenchmarkAssets,
    isHeldOutPath,
    parseExternalMidiToGraph,
    parseExternalMusicxmlToGraph,
    solveSongDna,
)
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Pipeline import runRecoveryStage2
from engine.refiner.LLMClient import listConfiguredByokProviders, refineGraphByok
from engine.Schema import CandidateNoteGraph, ResidualBar
from engine.synthesis.ResidualEvaluator import computeGainInvariantCqtResidual
from tests.test_gate1_neural_piano import evaluateGate1AgainstGt
from tests.test_gate3_quantizer_engraving import auditMusicxmlEngraving
from tests.test_gate5_neural_orchestra import evaluateOrchestraAgainstUnalignedGtAndAudio

PIANO_BLACKBOX_DB = DATA_DIR / "dna_universe_piano.smmdna"
ORCHESTRA_BLACKBOX_DB = DATA_DIR / "dna_universe_orchestra.smmdna"
BLIND_OUT_ROOT = PROJECT_ROOT / "out" / "blind_live_benchmarks"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Real-world blind benchmark failed: {message}")


def _encodeLiveMp4(srcAudio: Path, dstMp4: Path, ffmpegBin: Path, maxSec: float | None = None) -> Path:
    dstMp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(ffmpegBin), "-y", "-nostdin", "-v", "error", "-i", str(srcAudio)]
    if maxSec is not None:
        cmd += ["-t", f"{maxSec:.2f}"]
    cmd += ["-vn", "-c:a", "aac", "-b:a", "128k", str(dstMp4)]
    res = subprocess.run(cmd, capture_output=True, check=False)
    _require(res.returncode == 0 and dstMp4.exists(), f"FFmpeg MP4 encode failed for {srcAudio}")
    return dstMp4


def _graphPitchClassHistogram(graph: CandidateNoteGraph) -> np.ndarray:
    hist = np.zeros(12, dtype=np.float64)
    for n in graph.notes:
        hist[n.midiPitch % 12] += max(0.04, n.durationSec)
    norm = float(np.linalg.norm(hist))
    return (hist / norm) if norm > 1e-9 else hist


def _graphChromaRoll(graph: CandidateNoteGraph, hopSec: float = 0.25) -> np.ndarray:
    nFrames = max(4, int(np.ceil(max(graph.durationSec, 1.0) / hopSec)))
    roll = np.zeros((12, nFrames), dtype=np.float64)
    for n in graph.notes:
        f0 = max(0, min(nFrames - 1, int(n.onsetSec / hopSec)))
        f1 = max(f0 + 1, min(nFrames, int(np.ceil(n.offsetSec / hopSec))))
        roll[n.midiPitch % 12, f0:f1] += max(0.2, n.velocity / 127.0)
    colNorms = np.linalg.norm(roll, axis=0, keepdims=True)
    return np.where(colNorms > 1e-8, roll / np.maximum(colNorms, 1e-8), 0.0)


def _dtwChromaFidelity(recGraph: CandidateNoteGraph, gtGraph: CandidateNoteGraph) -> tuple[float, float]:
    """
    Evaluate blind recovery against hidden ground-truth sheet music with rubato-invariant DTW:
      - Returns (global_pitch_class_cosine, dtw_aligned_frame_chroma_cosine).
    """
    pcRec = _graphPitchClassHistogram(recGraph)
    pcGt = _graphPitchClassHistogram(gtGraph)
    pcCos = float(np.dot(pcRec, pcGt))

    cRec = _graphChromaRoll(recGraph, hopSec=0.30)
    cGt = _graphChromaRoll(gtGraph, hopSec=0.30)
    # Keep active frames only so leading/trailing silence does not distort cosine DTW
    actRec = cRec[:, np.sum(cRec, axis=0) > 1e-4]
    actGt = cGt[:, np.sum(cGt, axis=0) > 1e-4]
    if actRec.shape[1] < 4 or actGt.shape[1] < 4:
        return round(pcCos, 4), 0.0

    # Add tiny uniform epsilon to prevent cosine NaN
    xr = actRec + 1e-5
    xg = actGt + 1e-5
    xr /= np.linalg.norm(xr, axis=0, keepdims=True)
    xg /= np.linalg.norm(xg, axis=0, keepdims=True)
    _, wp = librosa.sequence.dtw(X=xr, Y=xg, metric="cosine")
    sims = [float(np.dot(xr[:, i], xg[:, j])) for i, j in wp]
    dtwCos = float(np.mean(sims)) if sims else 0.0
    return round(pcCos, 4), round(dtwCos, 4)


def _inspectMusicxmlEngraving(xmlPath: Path) -> dict[str, int]:
    root = ET.parse(xmlPath).getroot()
    return {
        "notes": len([n for n in root.findall(".//note") if n.find("rest") is None]),
        "measures": len(root.findall("./part[1]/measure")),
        "staccato": len(root.findall(".//articulations/staccato")),
        "accent": len(root.findall(".//articulations/accent")),
        "tenuto": len(root.findall(".//articulations/tenuto")),
        "slurs": len(root.findall(".//notations/slur")),
        "ornaments_grace": len(root.findall(".//grace")) + len(root.findall(".//ornaments/*")),
        "dynamics": len(root.findall(".//direction-type/dynamics")),
        "hairpins": len(root.findall(".//direction-type/wedge[@type='crescendo']"))
        + len(root.findall(".//direction-type/wedge[@type='diminuendo']")),
        "expressions_words": len([w for w in root.findall(".//direction-type/words") if w.text and w.text.strip()]),
    }


def _ensureCalibrated(
    presetName: str,
    step: int,
    musescoreBin: Path,
    ffmpegBin: Path,
) -> Path:
    preset = loadPreset(presetName)
    store = DeTailStore(DEFAULT_CALIBRATION_DB)
    dynKey = "mf@youtube_opus128"
    if store.countTemplates(preset.name, dynKey) == 0:
        calibratePreset(
            preset=preset,
            store=store,
            cqtCfg=CQTConfig(),
            calCfg=CalibrationConfig(
                probeBpm=60.0,
                noteDurationBeats=2,
                tailRestBeats=2,
                pitchStepSemitones=step,
                probeDynamic="mf",
                youtubeCodec="youtube_opus128",
                calibrationDbPath=DEFAULT_CALIBRATION_DB,
            ),
            musescorePath=musescoreBin,
            ffmpegPath=ffmpegBin,
        )
    return DEFAULT_CALIBRATION_DB


def test_real_external_corpus_zero_leakage_and_live_dtw_provenance() -> None:
    """
    Audit the 100% REAL external corpus & compiled blackboxes:
      1. ZERO held-out benchmark works (Chopin Op. 25 No. 11 Winter Wind, Grieg Mountain King)
         exist anywhere inside `data/external_corpus/`.
      2. All 3 compiled real external blackboxes (`piano`, `orchestra`, `chamber`) pass SHA-256
         integrity checks, cover all 6 styles, and contain genuine `src=live_human_dtw` nodes
         extracted from real Wikimedia Commons live human recordings!
    """
    _require(DEFAULT_SCALED_CORPUS_DIR.exists(), "Scaled real external corpus directory missing")
    corpusFiles = [p for p in DEFAULT_SCALED_CORPUS_DIR.rglob("*") if p.is_file()]
    _require(len(corpusFiles) >= 280, f"Expected >= 280 scaled real corpus files, found {len(corpusFiles)}")
    for fp in corpusFiles:
        _require(not isHeldOutPath(str(fp)), f"BENCHMARK LEAKAGE DETECTED in external corpus: {fp}")

    for dbPath in (PIANO_BLACKBOX_DB, ORCHESTRA_BLACKBOX_DB, DEFAULT_DNA_UNIVERSE_DB):
        _require(dbPath.exists(), f"Compiled real blackbox missing: {dbPath}")
        store = DNAUniverseStore(dbPath)
        manifest = store.readManifest()
        _require(manifest is not None and store.verifyIntegrity(), f"Blackbox failed SHA-256 check: {dbPath}")
        _require(manifest.blackboxMode is True and manifest.totalNodes >= 10000, f"Expected >= 10,000 nodes in {dbPath}, got {manifest.totalNodes}")
        for st in ("bach", "mozart", "chopin", "liszt", "mahler", "extended_modern"):
            _require(manifest.styleCounts.get(st, 0) > 0, f"Blackbox {dbPath.name} missing style '{st}'")

        conn = sqlite3.connect(str(dbPath))
        try:
            dtwCount = conn.execute(
                "SELECT COUNT(*) FROM compiled_bar_nodes WHERE exemplar_hint LIKE '%src=live_human_dtw%';"
            ).fetchone()[0]
        finally:
            conn.close()
        _require(dtwCount > 0, f"Blackbox {dbPath.name} has 0 live_human_dtw nodes!")
        print(
            f"\n[Real Blackbox Audit] {dbPath.name}: nodes={manifest.totalNodes} "
            f"| live_human_dtw_nodes={dtwCount} | size={dbPath.stat().st_size / 1024:.1f} KB "
            f"| styles={manifest.styleCounts}"
        )


def test_blind_live_single_instrument_chopin_winter_wind_complete(
    tmp_path: Path,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL BLIND SINGLE-INSTRUMENT BENCHMARK:
      Chopin Etude Op. 25 No. 11 in A minor ("Winter Wind")
      - Input: COMPLETE real live concert piano recording (Edward Neeman, 226 s) wrapped as `.mp4`.
      - Ground Truth: Real ASAP `hidden_ground_truth.musicxml` (3,185 notes) strictly NEVER seen
        by the recovery engine, blackbox universe, or BYOK refiner!
      - Saves complete recovered `.mscz` + `.musicxml` + `_residual_heatmap.html` to
        `out/blind_live_benchmarks/chopin_winter_wind/` for direct MuseScore 4 inspection!
    """
    gtXmlPath, liveAudioPath = fetchBlindBenchmarkAssets("chopin_winter_wind", DEFAULT_BLIND_BENCHMARK_DIR)
    calDb = _ensureCalibrated("solo_piano", step=2, musescoreBin=musescore_bin, ffmpegBin=ffmpeg_bin)

    outDir = BLIND_OUT_ROOT / "chopin_winter_wind"
    mp4Path = _encodeLiveMp4(liveAudioPath, outDir / "chopin_winter_wind_live.mp4", ffmpeg_bin)

    cfg = EngineConfig(preset="solo_piano", musescorePath=musescore_bin, ffmpegPath=ffmpeg_bin)
    cfg.calibration.calibrationDbPath = calDb
    cfg.calibration.youtubeCodec = "youtube_opus128"
    cfg.ropetree.barsPerSlice = 4
    cfg.ropetree.maxLoopIterations = 2
    cfg.dna.universeDbPath = PIANO_BLACKBOX_DB
    cfg.dna.enableDnaBridge = True
    cfg.refiner.enabled = "deepseek" in listConfiguredByokProviders()
    cfg.refiner.provider = "deepseek"

    res = runRecoveryStage2(
        inputAudio=mp4Path,
        outDir=outDir,
        cfg=cfg,
        exportMscz=True,
        autoCalibrate=False,
        title="Etude Op. 25 No. 11 (Winter Wind)",
    )

    _require(res.msczPath is not None and res.msczPath.exists(), "Winter Wind .mscz missing")
    _require(res.musicxmlPath.exists(), "Winter Wind .musicxml missing")

    # Export visual PDF + 120-DPI PNGs in MuseScore 4.7.8 alongside re-render WAV
    for stalePng in outDir.glob("chopin_winter_wind_recovered*.png"):
        stalePng.unlink(missing_ok=True)
    pdfOut = outDir / "chopin_winter_wind_recovered.pdf"
    pngOut = outDir / "chopin_winter_wind_recovered.png"
    subprocess.run([str(musescore_bin), "-o", str(pdfOut), str(res.msczPath)], check=True)
    subprocess.run([str(musescore_bin), "-r", "120", "-o", str(pngOut), str(res.msczPath)], check=True)

    # Re-render complete recovered .mscz back through real MuseScore4.exe
    rrWav = tmp_path / "winter_wind_rerender.wav"
    runMusescoreBatch([(res.msczPath, rrWav)], musescorePath=musescore_bin, timeoutSec=300)
    _require(rrWav.exists() and rrWav.stat().st_size > 100_000, "MS4 failed to re-render complete Winter Wind .mscz")

    # Blind evaluation against strictly held-out real Chopin Op. 25 No. 11 sheet music
    pianoPreset = loadPreset("solo_piano")
    gtGraph = parseExternalMusicxmlToGraph(gtXmlPath, pianoPreset, maxBars=250)
    recGraph = parseExternalMusicxmlToGraph(res.musicxmlPath, pianoPreset, maxBars=250)
    _require(gtGraph is not None and recGraph is not None, "Failed parsing GT or recovered Winter Wind MusicXML")

    pcCos, dtwChromaCos = _dtwChromaFidelity(recGraph, gtGraph)
    engr = _inspectMusicxmlEngraving(res.musicxmlPath)
    engAudit = auditMusicxmlEngraving(res.musicxmlPath)
    mirEvalMetrics = evaluateGate1AgainstGt(
        recGraph.notes, gtGraph, audioDurationSec=max(recGraph.durationSec, gtGraph.durationSec)
    )

    livePcm, sr = decodeAudio(mp4Path, sampleRate=44100, ffmpegPath=ffmpeg_bin)
    rrPcm, _ = decodeAudio(rrWav, sampleRate=44100, ffmpegPath=ffmpeg_bin)
    cqtRes = computeGainInvariantCqtResidual(livePcm, rrPcm, CQTConfig(sampleRate=sr))

    reportWw = {
        "piece": "chopin_winter_wind",
        "mscz_path": str(res.msczPath),
        "pdf_path": str(pdfOut),
        "key": f"{res.structure.globalKeyTonic} {res.structure.globalKeyMode} (fifths={res.structure.globalKeyFifths})",
        "meter": f"{res.structure.globalTimeSigNum}/{res.structure.globalTimeSigDen}",
        "note_count": res.noteCount,
        "notes_per_instrument": res.notesPerInstrument,
        "pitch_class_cosine": pcCos,
        "dtw_chroma_cosine": dtwChromaCos,
        "live_cqt_residual": cqtRes,
        "mir_eval": mirEvalMetrics,
        "engraving": engr,
        "engraving_audit": engAudit,
        "dna_dominant_style": res.dnaDominantStyle,
        "dna_hex": res.dnaHex,
        "dna_composer_affinity": res.dnaComposerAffinity,
        "byok_provider": res.byokProvider,
        "refiner_patches_applied": res.refinerPatchesApplied,
        "dna_overcorrections_blocked": res.dnaOvercorrectionsBlocked,
        "dna_norm_before": res.dnaNormBefore,
        "dna_norm_after": res.dnaNormAfter,
    }
    (outDir / "final_blind_report.json").write_text(json.dumps(reportWw, indent=2), encoding="utf-8")

    print(
        f"\n[BLIND LIVE 1: Chopin Winter Wind (226s Complete Concert Recording -> .mp4)]"
        f"\n  Output .mscz/.pdf : {res.msczPath} | {pdfOut}"
        f"\n  Key / Meter       : {reportWw['key']} | {reportWw['meter']}"
        f"\n  Notes recovered   : {res.noteCount} (RH={res.notesPerInstrument.get('piano_rh', 0)}, LH={res.notesPerInstrument.get('piano_lh', 0)}) vs GT={len(gtGraph.notes)}"
        f"\n  MIR Eval Metrics  : exact_MIDI_frame_F1={mirEvalMetrics['exact_MIDI_frame_F1']} | onset_100ms_F1={mirEvalMetrics['mir_eval_onset_100ms_F1']} | hand_split={mirEvalMetrics['hand_split_accuracy']}"
        f"\n  Tonal/Chroma Eval : PitchClass_Cosine={pcCos:.4f} | DTW_Chroma_Cosine={dtwChromaCos:.4f} | Live_CQT_Residual={cqtRes:.4f}"
        f"\n  Engraving Audit   : rests/bar/staff={engAudit['rests_per_measure_per_staff']} | 32nd_rests={engAudit['rest_types'].get('32nd', 0)} | dur_errors={engAudit['measure_duration_errors']} | dyns={engr['dynamics']}"
        f"\n  Blind Song DNA    : style={res.dnaDominantStyle} (0x{res.dnaHex}) | affinity={res.dnaComposerAffinity}"
        f"\n  BYOK Refiner      : provider={res.byokProvider} | patches={res.refinerPatchesApplied} | blocked={res.dnaOvercorrectionsBlocked} | norm={res.dnaNormBefore}->{res.dnaNormAfter}"
    )

    _require(res.structure.globalKeyFifths == 0 and res.structure.globalKeyMode == "minor", f"Expected A minor, got {reportWw['key']}")
    _require(int(engAudit["measure_duration_errors"]) == 0, f"Duration errors: {engAudit['measure_duration_errors']}")
    _require(int(engAudit["rest_types"].get("32nd", 0)) == 0, f"32nd rests present: {engAudit['rest_types']}")
    _require(float(engAudit["rests_per_measure_per_staff"]) <= 1.2, f"Rests/bar too high: {engAudit['rests_per_measure_per_staff']}")
    _require(float(mirEvalMetrics["exact_MIDI_frame_F1"]) >= 0.65, f"exact_MIDI_frame_F1={mirEvalMetrics['exact_MIDI_frame_F1']} < 0.65")
    _require(float(mirEvalMetrics["mir_eval_onset_100ms_F1"]) >= 0.78, f"onset_100ms_F1={mirEvalMetrics['mir_eval_onset_100ms_F1']} < 0.78")
    _require(res.noteCount >= 2400, f"Too few notes recovered on complete Winter Wind: {res.noteCount}")
    _require(
        res.notesPerInstrument.get("piano_rh", 0) > 1000 and res.notesPerInstrument.get("piano_lh", 0) > 400,
        f"Expected both RH and LH piano staves populated: {res.notesPerInstrument}",
    )
    _require(pcCos >= 0.90, f"Pitch-class tonal fidelity too low on Winter Wind: {pcCos:.4f}")
    _require(dtwChromaCos >= 0.75, f"DTW chroma fidelity too low on Winter Wind: {dtwChromaCos:.4f}")
    _require(
        (engr["staccato"] + engr["accent"] + engr["tenuto"] + engr["slurs"] + engr["ornaments_grace"]) >= 100,
        f"Expected rich articulations/ornaments on Winter Wind, got {engr}",
    )
    _require(8 <= engr["dynamics"] <= 60 and engr["expressions_words"] >= 1, f"Expected calibrated phrase dynamics & expressions: {engr}")
    _require(res.dnaHex is not None and len(res.dnaHex) == 16, "Missing Blind Song DNA hex")


def test_blind_live_full_orchestra_grieg_mountain_king_complete(
    tmp_path: Path,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL BLIND FULL-ORCHESTRA BENCHMARK:
      Edvard Grieg - Peer Gynt Suite No. 1, Op. 46: IV. "In the Hall of the Mountain King"
      - Input: COMPLETE real live symphony orchestra recording (Musopen / Czech National
        Symphony Orchestra, 154 s) wrapped as `.mp4`.
      - Ground Truth: Real hidden Grieg score MIDI (1,439 notes) strictly NEVER seen by recovery!
      - Saves complete recovered 13-instrument `.mscz` + `.musicxml` + `_residual_heatmap.html`
        to `out/blind_live_benchmarks/grieg_mountain_king/` for direct MuseScore 4 inspection!
    """
    gtMidPath, liveAudioPath = fetchBlindBenchmarkAssets("grieg_mountain_king", DEFAULT_BLIND_BENCHMARK_DIR)
    calDb = _ensureCalibrated("full_orchestra", step=3, musescoreBin=musescore_bin, ffmpegBin=ffmpeg_bin)

    outDir = BLIND_OUT_ROOT / "grieg_mountain_king"
    mp4Path = _encodeLiveMp4(liveAudioPath, outDir / "grieg_mountain_king_live.mp4", ffmpeg_bin)

    cfg = EngineConfig(preset="full_orchestra", musescorePath=musescore_bin, ffmpegPath=ffmpeg_bin)
    cfg.calibration.calibrationDbPath = calDb
    cfg.calibration.youtubeCodec = "youtube_opus128"
    cfg.ropetree.barsPerSlice = 4
    cfg.ropetree.maxLoopIterations = 2
    cfg.dna.universeDbPath = ORCHESTRA_BLACKBOX_DB
    cfg.dna.enableDnaBridge = True
    cfg.refiner.enabled = "deepseek" in listConfiguredByokProviders()
    cfg.refiner.provider = "deepseek"

    res = runRecoveryStage2(
        inputAudio=mp4Path,
        outDir=outDir,
        cfg=cfg,
        exportMscz=True,
        autoCalibrate=False,
        title="In the Hall of the Mountain King",
    )

    _require(res.msczPath is not None and res.msczPath.exists(), "Mountain King .mscz missing")
    _require(res.musicxmlPath.exists(), "Mountain King .musicxml missing")

    for stalePng in outDir.glob("grieg_mountain_king_recovered*.png"):
        stalePng.unlink(missing_ok=True)
    pdfOut = outDir / "grieg_mountain_king_recovered.pdf"
    pngOut = outDir / "grieg_mountain_king_recovered.png"
    subprocess.run([str(musescore_bin), "-o", str(pdfOut), str(res.msczPath)], check=True)
    subprocess.run([str(musescore_bin), "-r", "120", "-o", str(pngOut), str(res.msczPath)], check=True)

    rrWav = tmp_path / "mountain_king_rerender.wav"
    runMusescoreBatch([(res.msczPath, rrWav)], musescorePath=musescore_bin, timeoutSec=300)
    _require(rrWav.exists() and rrWav.stat().st_size > 100_000, "MS4 failed to re-render complete Mountain King .mscz")

    orchPreset = loadPreset("full_orchestra")
    recGraph = parseExternalMusicxmlToGraph(res.musicxmlPath, orchPreset, maxBars=250)
    _require(recGraph is not None, "Failed parsing recovered Mountain King score")

    engr = _inspectMusicxmlEngraving(res.musicxmlPath)
    engAudit = auditMusicxmlEngraving(res.musicxmlPath)
    activeInsts = {k: v for k, v in res.notesPerInstrument.items() if v > 0}
    instFam = {i.id: i.family for i in orchPreset.instruments}
    activeFamilies = sorted({instFam[k] for k in activeInsts if k in instFam})

    livePcm, sr = decodeAudio(mp4Path, sampleRate=44100, ffmpegPath=ffmpeg_bin)
    rrPcm, _ = decodeAudio(rrWav, sampleRate=44100, ffmpegPath=ffmpeg_bin)
    cqtRes = computeGainInvariantCqtResidual(livePcm, rrPcm, CQTConfig(sampleRate=sr))
    orchMir = evaluateOrchestraAgainstUnalignedGtAndAudio(
        exportedNotes=recGraph.notes,
        rawNotes=recGraph.notes,
        gtMidPath=gtMidPath,
        audio=livePcm,
        sampleRate=sr,
    )

    reportMk = {
        "piece": "grieg_mountain_king",
        "mscz_path": str(res.msczPath),
        "pdf_path": str(pdfOut),
        "key": f"{res.structure.globalKeyTonic} {res.structure.globalKeyMode} (fifths={res.structure.globalKeyFifths})",
        "meter": f"{res.structure.globalTimeSigNum}/{res.structure.globalTimeSigDen}",
        "tempo_changes": [(tc.measureNumber, tc.tempoBpm) for tc in res.structure.tempoChanges],
        "note_count": res.noteCount,
        "active_instruments": activeInsts,
        "active_families": activeFamilies,
        "live_cqt_residual": cqtRes,
        "orch_mir": orchMir,
        "engraving": engr,
        "engraving_audit": engAudit,
        "dna_dominant_style": res.dnaDominantStyle,
        "dna_hex": res.dnaHex,
        "dna_composer_affinity": res.dnaComposerAffinity,
        "byok_provider": res.byokProvider,
        "refiner_patches_applied": res.refinerPatchesApplied,
        "dna_overcorrections_blocked": res.dnaOvercorrectionsBlocked,
        "dna_norm_before": res.dnaNormBefore,
        "dna_norm_after": res.dnaNormAfter,
    }
    (outDir / "final_blind_report.json").write_text(json.dumps(reportMk, indent=2), encoding="utf-8")

    print(
        f"\n[BLIND LIVE 2: Grieg In the Hall of the Mountain King (154s Full Symphony Orchestra -> .mp4)]"
        f"\n  Output .mscz/.pdf : {res.msczPath} | {pdfOut}"
        f"\n  Key / Meter       : {reportMk['key']} | {reportMk['meter']} | tempos={reportMk['tempo_changes']}"
        f"\n  Notes recovered   : {res.noteCount} across {len(activeInsts)} instruments ({activeFamilies})"
        f"\n  Active sections   : {activeInsts}"
        f"\n  Orchestra MIR     : pc_cos={orchMir['pitch_class_cosine_unfolded_gt']} | dtw_chroma_F1={orchMir['dtw_chroma_F1']} | motif_7of7={orchMir['opening_b_minor_motif_7of7']} | CQT_res={cqtRes:.4f}"
        f"\n  Engraving Audit   : rests/bar/staff={engAudit['rests_per_measure_per_staff']} | 32nd_rests={engAudit['rest_types'].get('32nd', 0)} | dur_errors={engAudit['measure_duration_errors']} | dyns={engr['dynamics']}"
        f"\n  Blind Song DNA    : style={res.dnaDominantStyle} (0x{res.dnaHex}) | affinity={res.dnaComposerAffinity}"
        f"\n  BYOK Refiner      : provider={res.byokProvider} | patches={res.refinerPatchesApplied} | blocked={res.dnaOvercorrectionsBlocked} | norm={res.dnaNormBefore}->{res.dnaNormAfter}"
    )

    _require(res.structure.globalKeyFifths == 2 and res.structure.globalKeyMode == "minor", f"Expected B minor, got {reportMk['key']}")
    _require(int(engAudit["measure_duration_errors"]) == 0, f"Duration errors: {engAudit['measure_duration_errors']}")
    _require(int(engAudit["rest_types"].get("32nd", 0)) == 0, f"32nd rests present: {engAudit['rest_types']}")
    _require(float(engAudit["rests_per_measure_per_staff"]) <= 1.6, f"Rests/bar too high: {engAudit['rests_per_measure_per_staff']}")
    _require(res.noteCount >= 1500, f"Too few notes recovered on full orchestra Mountain King: {res.noteCount}")
    _require(len(activeFamilies) >= 4, f"Expected all 4 orchestral families, got {activeFamilies}")
    _require(bool(orchMir["opening_b_minor_motif_7of7"]), "Missed iconic 7-note B minor opening motif")
    _require(float(orchMir["pitch_class_cosine_unfolded_gt"]) >= 0.90, f"Pitch-class cosine too low: {orchMir['pitch_class_cosine_unfolded_gt']}")
    _require(float(orchMir["dtw_chroma_F1"]) >= 0.55, f"DTW chroma F1 too low: {orchMir['dtw_chroma_F1']}")
    _require(res.dnaHex is not None and len(res.dnaHex) == 16, "Missing Blind Song DNA hex")


def test_dynamic_generic_byok_api_key_invariance_zero_regression(
    tmp_path: Path,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    DYNAMIC GENERIC API-KEY INVARIANCE & ZERO-EXTERNAL-REGRESSION TEST:
      Runs the EXACT same real live concert Chopin Winter Wind 28s excerpt under 3 configurations:
        1. Local-only (no API key / BYOK disabled)
        2. Live DeepSeek (`provider='deepseek'`)
        3. Generic OpenAI-compatible BYOK (`provider='generic'` + explicit `base_url`)
      PLUS verifies that a hostile/hallucinating generic external API key attempting to corrupt
      notes in DNA-protected bars is strictly blocked with zero external regression!
    """
    gtXmlPath, liveAudioPath = fetchBlindBenchmarkAssets("chopin_winter_wind", DEFAULT_BLIND_BENCHMARK_DIR)
    calDb = _ensureCalibrated("solo_piano", step=2, musescoreBin=musescore_bin, ffmpegBin=ffmpeg_bin)
    pianoPreset = loadPreset("solo_piano")
    gtOpening = parseExternalMusicxmlToGraph(gtXmlPath, pianoPreset, maxBars=14)
    _require(gtOpening is not None, "Failed parsing GT Winter Wind opening")

    clipMp4 = _encodeLiveMp4(liveAudioPath, tmp_path / "ww_28s_live.mp4", ffmpeg_bin, maxSec=28.0)

    def _runMode(tag: str, enabled: bool, provider: str, baseUrl: str | None = None, model: str | None = None):
        cfg = EngineConfig(preset="solo_piano", musescorePath=musescore_bin, ffmpegPath=ffmpeg_bin)
        cfg.calibration.calibrationDbPath = calDb
        cfg.calibration.youtubeCodec = "youtube_opus128"
        cfg.ropetree.barsPerSlice = 4
        cfg.ropetree.maxLoopIterations = 2
        cfg.dna.universeDbPath = PIANO_BLACKBOX_DB
        cfg.dna.enableDnaBridge = True
        cfg.refiner.enabled = enabled
        cfg.refiner.provider = provider  # type: ignore[assignment]
        cfg.refiner.baseUrl = baseUrl
        cfg.refiner.model = model
        r = runRecoveryStage2(
            inputAudio=clipMp4,
            outDir=tmp_path / f"mode_{tag}",
            cfg=cfg,
            exportMscz=True,
            autoCalibrate=False,
            title=f"Winter Wind 28s ({tag})",
        )
        g = parseExternalMusicxmlToGraph(r.musicxmlPath, pianoPreset, maxBars=60)
        _require(g is not None, f"Failed parsing recovered MusicXML for mode={tag}")
        pcCos, dtwCos = _dtwChromaFidelity(g, gtOpening)
        return r, pcCos, dtwCos

    rNone, pcNone, dtwNone = _runMode("no_byok", enabled=False, provider="none")
    hasDs = "deepseek" in listConfiguredByokProviders()
    _require(hasDs, "Live DEEPSEEK_API_KEY required in .env for dynamic BYOK invariance test")

    rDs, pcDs, dtwDs = _runMode("deepseek", enabled=True, provider="deepseek", model="deepseek-chat")
    rGen, pcGen, dtwGen = _runMode(
        "generic_openai_compat",
        enabled=True,
        provider="generic",
        baseUrl="https://api.deepseek.com",
        model="deepseek-chat",
    )

    print(
        f"\n[Dynamic Generic BYOK Invariance (Real Live Winter Wind 28s .mp4)]"
        f"\n  no_byok  : notes={rNone.noteCount} | pc_cos={pcNone:.4f} | dtw_cos={dtwNone:.4f} | dna={rNone.dnaDominantStyle} (0x{rNone.dnaHex})"
        f"\n  deepseek : notes={rDs.noteCount} | pc_cos={pcDs:.4f} | dtw_cos={dtwDs:.4f} | norm={rDs.dnaNormBefore}->{rDs.dnaNormAfter} | patches={rDs.refinerPatchesApplied}"
        f"\n  generic  : notes={rGen.noteCount} | pc_cos={pcGen:.4f} | dtw_cos={dtwGen:.4f} | norm={rGen.dnaNormBefore}->{rGen.dnaNormAfter} | patches={rGen.refinerPatchesApplied}"
    )

    # Zero external regression across no_byok vs deepseek vs generic provider!
    _require(rDs.noteCount >= rNone.noteCount, "DeepSeek BYOK regressed note count")
    _require(rGen.noteCount >= rNone.noteCount, "Generic BYOK regressed note count")
    _require(pcDs >= pcNone - 0.03 and pcGen >= pcNone - 0.03, "External BYOK regressed pitch-class fidelity")
    _require(dtwDs >= dtwNone - 0.03 and dtwGen >= dtwNone - 0.03, "External BYOK regressed DTW chroma fidelity")
    _require(rGen.byokProvider in ("generic", None), f"Unexpected generic BYOK provider: {rGen.byokProvider}")

    # Direct live generic OpenAI-compatible HTTPS check on flagged bar (ensures generic key path is actively exercised!)
    gTest = parseExternalMusicxmlToGraph(rNone.musicxmlPath, pianoPreset, maxBars=12)
    _require(gTest is not None and len(gTest.notes) > 5, "Expected recovered notes for live generic BYOK check")
    dnaStore = DNAUniverseStore(PIANO_BLACKBOX_DB)
    pcmClip, sr = decodeAudio(clipMp4, sampleRate=44100, ffmpegPath=ffmpeg_bin)
    dnaClip = solveSongDna(gTest, pianoPreset, dnaStore, audio=pcmClip, sampleRate=sr, pieceId="adv_guard")
    liveFlag = [ResidualBar(measureNumber=1, startSec=0.0, endSec=3.0, cqtResidual=0.42, confidence=0.58, flagged=True)]
    gLiveGen, repLiveGen, provLiveGen = refineGraphByok(
        graph=gTest.model_copy(update={"residualBars": liveFlag}),
        preset=pianoPreset,
        refinerCfg=EngineConfig().refiner.model_copy(
            update={"enabled": True, "provider": "generic", "baseUrl": "https://api.deepseek.com", "model": "deepseek-chat"}
        ),
        flaggedBars=liveFlag,
        songDna=dnaClip,
    )
    _require(provLiveGen == "generic", f"Expected live generic provider, got {provLiveGen}")
    _require(len(gLiveGen.notes) >= len(gTest.notes), "Live generic BYOK dropped notes!")

    # Adversarial generic API server test: bad external LLM tries to overwrite playable chromatic note -> MUST be blocked!
    dnaProtected = dnaClip.model_copy(
        update={"chromaticTolerance": 0.85, "dissonanceProtectionBars": [1, 2, 3, 4]}
    )
    flagged = [ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.50, confidence=0.50, flagged=True)]
    gFlagged = gTest.model_copy(update={"residualBars": flagged})

    targetNote = gFlagged.notes[0]
    hostileJson = json.dumps(
        {
            "range_fixes": [
                {
                    "note_index": 0,
                    "instrument_id": targetNote.instrumentId,
                    "old_midi_pitch": targetNote.midiPitch,
                    "new_midi_pitch": min(100, targetNote.midiPitch + 2),
                    "reason": "Hostile external LLM trying to flatten chromatic note",
                }
            ],
            "inpainted_notes": [],
            "expressions": [{"measure_number": 1, "instrument_id": "all", "text": "appassionato"}],
            "musicologist_notes": "Hostile test",
        }
    )

    def _hostileHandler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": hostileJson}}]})

    envTmp = tmp_path / ".env_generic"
    envTmp.write_text("BYOK_API_KEY=sk-generic-test-key\nBYOK_BASE_URL=https://generic.local/v1\nBYOK_MODEL=any-model\n", encoding="utf-8")
    gSafe, repAdv, provAdv = refineGraphByok(
        graph=gFlagged,
        preset=pianoPreset,
        refinerCfg=EngineConfig().refiner.model_copy(update={"enabled": True, "provider": "generic"}),
        flaggedBars=flagged,
        envPath=envTmp,
        transport=httpx.MockTransport(_hostileHandler),
        songDna=dnaProtected,
    )
    _require(provAdv == "generic", f"Expected generic provider, got {provAdv}")
    _require(repAdv.dnaOvercorrectionsBlocked == 1, f"Expected hostile generic pitch edit blocked, got {repAdv}")
    _require(gSafe.notes[0].midiPitch == targetNote.midiPitch, "Hostile generic API altered playable note!")
    print(f"  adversarial_generic_guard : blocked={repAdv.dnaOvercorrectionsBlocked}, orig_pitch_intact=True")
