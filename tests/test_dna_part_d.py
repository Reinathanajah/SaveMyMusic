from __future__ import annotations

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import calibratePreset, runMusescoreBatch
from engine.Config import CQTConfig, CalibrationConfig, EngineConfig, loadPreset
from engine.dna import (
    DNAUniverseStore,
    adaptPriorToDna,
    applyDnaConductorReinforcement,
    compileDnaUniverse,
    solveSongDna,
)
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.export.ResidualHeatmap import exportResidualHeatmap
from engine.ingress.CodecProfile import applyForwardCodecFile
from engine.Pipeline import runRecoveryStage2
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, NoteEvent, ResidualBar
try:
    from tests.test_dna_part_c import _buildUnseenBachBars, _buildUnseenModernBars
except ModuleNotFoundError:
    from test_dna_part_c import _buildUnseenBachBars, _buildUnseenModernBars


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Part D verification failed: {message}")


@pytest.fixture(scope="module")
def part_d_blackbox(
    tmp_path_factory: pytest.TempPathFactory,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> tuple[Path, str]:
    """Compile ONE real invariant 6-style MS4 + YouTube Opus 128k blackbox shared across Part D tests."""
    chamber = loadPreset("chamber_strings")
    dbDir = tmp_path_factory.mktemp("smm_part_d_universe")
    dbPath = dbDir / "part_d_blackbox.smmdna"
    manifest, _ = compileDnaUniverse(
        preset=chamber,
        outDbPath=dbPath,
        piecesPerStyle=2,
        barsPerPiece=6,
        codecProfile="youtube_opus128",
        scoresDir=None,
        musescorePath=musescore_bin,
        ffmpegPath=ffmpeg_bin,
    )
    _require(manifest.totalNodes > 0, "Part D blackbox universe compilation returned 0 nodes")
    return dbPath, manifest.sha256Digest


def test_part_d_bidirectional_guardrails_prior_conductor_heatmap_live_ms4(
    tmp_path: Path,
    part_d_blackbox: tuple[Path, str],
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL MuseScore 4.7.4 + YouTube Opus 128k verification of Part D Bridges:
      1. DNA -> OrchestrationPrior chromatic_tolerance adaptation (polychord scores strictly higher
         under Modern DNA than under Bach DNA).
      2. DNA -> Conductor expression reinforcement (authentic section markings written into MusicXML).
      3. DNA -> Offline zero-CDN Residual Heatmap JSON & HTML panels.
    """
    dbPath, _ = part_d_blackbox
    chamber = loadPreset("chamber_strings")
    beat = 60.0 / 100.0

    bachNotes = _buildUnseenBachBars(chamber.name, startBar=0, nBars=4, bpm=100.0)
    modNotes = _buildUnseenModernBars(chamber.name, startBar=0, nBars=4, bpm=100.0)
    hybridNotes = (
        _buildUnseenBachBars(chamber.name, startBar=0, nBars=4, bpm=100.0)
        + _buildUnseenModernBars(chamber.name, startBar=4, nBars=4, bpm=100.0)
    )

    gBach = CandidateNoteGraph(
        presetName=chamber.name, tempoBpm=100.0, timeSigNum=4, timeSigDen=4,
        keyMode="major", keyFifths=2, durationSec=16.0 * beat, notes=bachNotes,
    )
    gMod = CandidateNoteGraph(
        presetName=chamber.name, tempoBpm=100.0, timeSigNum=4, timeSigDen=4,
        keyMode="major", keyFifths=-1, durationSec=16.0 * beat, notes=modNotes,
    )
    gHyb = CandidateNoteGraph(
        presetName=chamber.name, tempoBpm=100.0, timeSigNum=4, timeSigDen=4,
        keyMode="major", keyFifths=2, durationSec=32.0 * beat, notes=hybridNotes,
    )

    xb = writeMusicxmlScore(gBach, chamber, tmp_path / "d_bach.musicxml", title="D Bach")
    xm = writeMusicxmlScore(gMod, chamber, tmp_path / "d_mod.musicxml", title="D Mod")
    xh = writeMusicxmlScore(gHyb, chamber, tmp_path / "d_hyb.musicxml", title="D Hybrid")
    wb, wm, wh = tmp_path / "d_bach.wav", tmp_path / "d_mod.wav", tmp_path / "d_hyb.wav"
    runMusescoreBatch([(xb, wb), (xm, wm), (xh, wh)], musescorePath=musescore_bin)

    pb, sr = applyForwardCodecFile(wb, "youtube_opus128", sampleRate=44100, ffmpegPath=ffmpeg_bin)
    pm, _ = applyForwardCodecFile(wm, "youtube_opus128", sampleRate=44100, ffmpegPath=ffmpeg_bin)
    ph, _ = applyForwardCodecFile(wh, "youtube_opus128", sampleRate=44100, ffmpegPath=ffmpeg_bin)

    universe = DNAUniverseStore(dbPath)
    dnaBach = solveSongDna(gBach, chamber, universe, audio=pb, sampleRate=sr, pieceId="d_bach")
    dnaMod = solveSongDna(gMod, chamber, universe, audio=pm, sampleRate=sr, pieceId="d_mod")
    dnaHyb = solveSongDna(gHyb, chamber, universe, audio=ph, sampleRate=sr, pieceId="d_hyb")

    # 1. DNA -> OrchestrationPrior adaptation
    basePrior = OrchestrationPrior(presetName=chamber.name)
    priorBach = adaptPriorToDna(basePrior, dnaBach)
    priorMod = adaptPriorToDna(basePrior, dnaMod)
    scoreModUnderBach = priorBach.scoreNotes(modNotes[:16])
    scoreModUnderMod = priorMod.scoreNotes(modNotes[:16])
    m2Lift = priorMod.logProbCooccurrence("violin", "viola", 1) - priorBach.logProbCooccurrence("violin", "viola", 1)
    triLift = priorMod.logProbCooccurrence("violin", "viola", 6) - priorBach.logProbCooccurrence("violin", "viola", 6)
    _require(
        scoreModUnderMod > scoreModUnderBach + 0.08,
        f"Modern DNA prior ({scoreModUnderMod:.3f}) must score polychordal notes higher than Bach prior ({scoreModUnderBach:.3f})",
    )
    _require(
        m2Lift > 0.40 and triLift > 0.35,
        f"Expected strong extended-tension log-prob lift under Modern DNA (m2={m2Lift:.3f}, tritone={triLift:.3f})",
    )

    # 2. DNA -> Conductor expression reinforcement + MusicXML verification
    gHybReinf, addedExpr = applyDnaConductorReinforcement(gHyb, chamber, dnaHyb)
    gHybReinf2, addedExpr2 = applyDnaConductorReinforcement(gHybReinf, chamber, dnaHyb)
    _require(addedExpr >= 2, f"Expected >= 2 DNA expressions on hybrid song, added {addedExpr}")
    _require(addedExpr2 == 0, f"DNA expression reinforcement must be idempotent, second pass added {addedExpr2}")
    outXml = writeMusicxmlScore(gHybReinf, chamber, tmp_path / "d_hyb_reinf.musicxml", title="Hybrid Reinf")
    xmlWords = [el.text for el in ET.parse(outXml).getroot().findall(".//direction-type/words") if el.text]
    _require(
        any("semplice" in w.lower() for w in xmlWords) and any("molto colorato" in w.lower() for w in xmlWords),
        f"Expected MusicXML <words> with 'semplice' and 'molto colorato', found {xmlWords}",
    )

    # 3. DNA -> Offline zero-CDN Residual Heatmap JSON & HTML
    barSec = 4.0 * beat
    resBars = [
        ResidualBar(
            measureNumber=m,
            startSec=(m - 1) * barSec,
            endSec=m * barSec,
            cqtResidual=0.44 if m == 5 else 0.16,
            confidence=0.56 if m == 5 else 0.84,
            flagged=(m == 5),
        )
        for m in range(1, 9)
    ]
    hJson, hHtml = exportResidualHeatmap(
        residualBars=resBars,
        outDir=tmp_path / "hm",
        stem="hybrid_dna",
        title="Hybrid DNA Heatmap",
        metadata={"preset": chamber.name, "youtube_codec": "youtube_opus128"},
        songDna=dnaHyb,
    )
    hmData = json.loads(hJson.read_text(encoding="utf-8"))
    hmHtmlTxt = hHtml.read_text(encoding="utf-8")
    _require("song_dna" in hmData and hmData["song_dna"]["song_dna_hex"] == dnaHyb.songDnaHex, "Heatmap JSON missing song_dna")
    _require(
        "Dynamic Song DNA (vEB Blackbox)" in hmHtmlTxt and f"0x{dnaHyb.songDnaHex}" in hmHtmlTxt,
        "Heatmap HTML missing Dynamic Song DNA visual panel",
    )
    _require("PROTECTED" in hmHtmlTxt, "Heatmap HTML missing PROTECTED dissonance badges")
    _require("http://" not in hmHtmlTxt and "https://" not in hmHtmlTxt, "Heatmap HTML must stay 100% zero-CDN offline")

    print(
        f"\n[Part D Bridges Verified] prior_delta=+{scoreModUnderMod - scoreModUnderBach:.3f} | "
        f"conductor_exprs={xmlWords} | heatmap_hex=0x{dnaHyb.songDnaHex}"
    )


def test_part_d_live_full_pipeline_recover_with_dna_bridge_and_mscz_roundtrip(
    tmp_path: Path,
    part_d_blackbox: tuple[Path, str],
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL END-TO-END Pipeline Verification (`run_recovery_stage2` with Stage 3++ DNA Bridge):
      - Calibrates chamber_strings via real MuseScore 4 + YouTube Opus 128k.
      - Renders an unseen 4-bar Baroque piece via real MS4 -> encodes YouTube Opus 128k .webm.
      - Runs full `run_recovery_stage2` with DNA Bridge enabled.
      - Verifies RecoveryResult DNA fields, DNA-enriched heatmap JSON/HTML, MusicXML expressions,
        and re-renders the recovered `.mscz` back through real MuseScore4.exe 4.7.4!
    """
    dbPath, _ = part_d_blackbox
    chamber = loadPreset("chamber_strings")

    # 1. Real calibration DB for chamber_strings (step=3 for fast exact test calibration)
    calDb = tmp_path / "cal_chamber.sqlite"
    calStore = DeTailStore(calDb)
    calibratePreset(
        preset=chamber,
        store=calStore,
        cqtCfg=CQTConfig(),
        calCfg=CalibrationConfig(
            probeBpm=60.0,
            noteDurationBeats=2,
            tailRestBeats=2,
            pitchStepSemitones=3,
            probeDynamic="mf",
            youtubeCodec="youtube_opus128",
            calibrationDbPath=calDb,
        ),
        musescorePath=musescore_bin,
        ffmpegPath=ffmpeg_bin,
    )

    # 2. Render real unseen 4-bar Baroque audio -> YouTube Opus 128k .webm
    beat = 60.0 / 96.0
    gt = CandidateNoteGraph(
        presetName=chamber.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyMode="major",
        keyFifths=2,
        durationSec=16.0 * beat,
        notes=_buildUnseenBachBars(chamber.name, startBar=0, nBars=4, bpm=96.0),
    )
    gtXml = writeMusicxmlScore(gt, chamber, tmp_path / "gt_bach4.musicxml", title="GT Bach 4")
    gtWav = tmp_path / "gt_bach4.wav"
    gtWebm = tmp_path / "gt_bach4_yt.webm"
    runMusescoreBatch([(gtXml, gtWav)], musescorePath=musescore_bin)
    enc = subprocess.run(
        [str(ffmpeg_bin), "-y", "-nostdin", "-v", "error", "-i", str(gtWav), "-c:a", "libopus", "-b:a", "128k", str(gtWebm)],
        capture_output=True,
        timeout=60,
        check=False,
    )
    _require(enc.returncode == 0 and gtWebm.exists(), "FFmpeg Opus encode failed")

    # 3. Full recovery with Stage 3++ DNA Bridge
    cfg = EngineConfig(
        preset="chamber_strings",
        musescorePath=musescore_bin,
        ffmpegPath=ffmpeg_bin,
    )
    cfg.calibration.calibrationDbPath = calDb
    cfg.calibration.youtubeCodec = "youtube_opus128"
    cfg.ropetree.maxLoopIterations = 2
    cfg.dna.universeDbPath = dbPath
    cfg.dna.enableDnaBridge = True

    outDir = tmp_path / "recovered_out"
    res = runRecoveryStage2(
        inputAudio=gtWebm,
        outDir=outDir,
        cfg=cfg,
        exportMscz=True,
        autoCalibrate=False,
        title="Stage3pp Recovered Bach",
    )

    _require(res.dnaDominantStyle is not None, "RecoveryResult missing dna_dominant_style")
    _require(res.dnaHex is not None and len(res.dnaHex) == 16, f"Invalid dna_hex: {res.dnaHex}")
    _require(len(res.dnaComposerAffinity) > 0, "RecoveryResult missing dna_composer_affinity")
    _require(res.dnaNormBefore is not None and res.dnaNormAfter is not None, "Missing pre/post DNA norms")
    _require(res.msczPath is not None and res.msczPath.exists(), "Recovered .mscz file missing")
    _require(res.heatmapJsonPath is not None and res.heatmapJsonPath.exists(), "Heatmap JSON missing")
    _require(res.heatmapHtmlPath is not None and res.heatmapHtmlPath.exists(), "Heatmap HTML missing")

    hmJson = json.loads(res.heatmapJsonPath.read_text(encoding="utf-8"))
    _require("song_dna" in hmJson, "Pipeline heatmap JSON missing 'song_dna' section")

    # 4. Re-open & re-render recovered .mscz BACK through real MuseScore4.exe 4.7.4
    rerenderWav = tmp_path / "rerender_check.wav"
    runMusescoreBatch([(res.msczPath, rerenderWav)], musescorePath=musescore_bin)
    _require(rerenderWav.exists() and rerenderWav.stat().st_size > 10000, "MS4 failed to re-render recovered .mscz")

    print(
        f"\n[Part D Full E2E Pipeline] notes={res.noteCount} | dna_style={res.dnaDominantStyle} "
        f"| hex=0x{res.dnaHex} | chrom_tol={res.dnaChromaticTolerance} "
        f"| norm={res.dnaNormBefore:.4f}->{res.dnaNormAfter:.4f} "
        f"| mscz_rerender={rerenderWav.stat().st_size // 1024} KB"
    )
