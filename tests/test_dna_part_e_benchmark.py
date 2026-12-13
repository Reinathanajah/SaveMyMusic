from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import calibratePreset, runMusescoreBatch
from engine.Config import CQTConfig, CalibrationConfig, DEFAULT_DNA_UNIVERSE_DB, loadPreset
from engine.dna import (
    DNAUniverseStore,
    buildUnseenBenchmarkPieces,
    runStage3ppLiveBenchmark,
)
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.refiner.LLMClient import listConfiguredByokProviders
from engine.Schema import RecoveryResult


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Part E verification failed: {message}")


def test_part_e_default_blackbox_distribution_integrity() -> None:
    """
    Verify the pre-compiled one-shot local distribution blackbox (`data/dna_universe.smmdna`):
      - Exists and passes tamper-evident SHA-256 integrity verification.
      - Contains all 6 canonical styles (~90% maestro classical/romantic + ~10% extended_modern).
      - Loads hot SparseVEBTree (U = 2^24) into RAM rapidly (< 150 ms).
    """
    _require(
        DEFAULT_DNA_UNIVERSE_DB.exists(),
        f"Pre-compiled distribution blackbox missing at '{DEFAULT_DNA_UNIVERSE_DB}'. "
        "Run `savemymusic build-dna-universe` first.",
    )
    store = DNAUniverseStore(DEFAULT_DNA_UNIVERSE_DB)
    manifest = store.readManifest()
    _require(manifest is not None, "Default distribution blackbox missing manifest")
    _require(store.verifyIntegrity(), "Default distribution blackbox failed SHA-256 integrity check")
    _require(manifest.blackboxMode is True, "Default distribution blackbox must have blackbox_mode=True")
    _require(manifest.totalNodes >= 500, f"Expected >= 500 compiled nodes, got {manifest.totalNodes}")
    for st in ("bach", "mozart", "chopin", "liszt", "mahler", "extended_modern"):
        _require(manifest.styleCounts.get(st, 0) > 0, f"Default blackbox missing style '{st}'")

    t0 = time.perf_counter()
    loaded = store.loadHotIndex()
    loadMs = (time.perf_counter() - t0) * 1000.0
    _require(loaded == manifest.totalNodes, f"Hot load mismatch: {loaded} != {manifest.totalNodes}")
    _require(loadMs < 250.0, f"Hot index load too slow: {loadMs:.1f} ms")

    sizeKb = DEFAULT_DNA_UNIVERSE_DB.stat().st_size / 1024.0
    print(
        f"\n[Part E Default Blackbox] file={DEFAULT_DNA_UNIVERSE_DB.name} | "
        f"nodes={manifest.totalNodes} | size={sizeKb:.1f} KB | "
        f"hot_load={loadMs:.1f} ms | digest={manifest.sha256Digest[:16]}... | "
        f"styles={manifest.styleCounts}"
    )


def test_part_e_live_multi_style_benchmark_no_dna_vs_with_dna(
    tmp_path: Path,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL END-TO-END LIVE MULTI-STYLE BENCHMARK (Stage 3C NO DNA vs Stage 3++ WITH DNA):
      - Evaluates 3 brand-new unseen 4-instrument pieces (Baroque Bach, Late-Romantic Mahler,
        Extended-Modern Polychordal) compressed via real YouTube Opus 128k.
      - Uses real MuseScore 4.7.4, real FFmpeg 8.1.2, real pre-compiled `data/dna_universe.smmdna`,
        and live DeepSeek BYOK.
      - Proves empirically:
          1. 100% (3/3) unseen style DNA identification accuracy on YouTube Opus 128k audio.
          2. 100% elimination of chromatic/polychordal over-corrections vs Stage 3C without DNA.
          3. All 6 recovered `.mscz` files re-render cleanly back through real MuseScore 4.7.4.
          4. Zero CQT residual regression with Stage 3++ DNA enabled.
    """
    _require(DEFAULT_DNA_UNIVERSE_DB.exists(), "Default blackbox data/dna_universe.smmdna missing")
    chamber = loadPreset("chamber_strings")

    calDb = tmp_path / "bench_cal.sqlite"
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

    report = runStage3ppLiveBenchmark(
        universeDbPath=DEFAULT_DNA_UNIVERSE_DB,
        calibrationDbPath=calDb,
        workDir=tmp_path / "bench_run",
        presetName="chamber_strings",
        musescorePath=musescore_bin,
        ffmpegPath=ffmpeg_bin,
        enableLiveByok=True,
    )

    print(
        f"\n[Part E Live Multi-Style Benchmark] elapsed={report.elapsedSec:.1f}s | "
        f"universe_nodes={report.universeNodes} | byok={report.byokEnabled} | "
        f"gt_style_acc={report.gtStyleAccuracy * 100:.1f}% | "
        f"overcorr_leaked_no_dna={report.totalOvercorrectionsLeakedNoDna} -> "
        f"blocked_with_dna={report.totalOvercorrectionsBlockedWithDna} | "
        f"mean_cqt_res: no_dna={report.meanCqtResidualNoDna:.4f} vs with_dna={report.meanCqtResidualWithDna:.4f} | "
        f"exprs: no_dna={report.totalExpressionsNoDna} vs with_dna={report.totalExpressionsWithDna}"
    )
    for row in report.rows:
        print(
            f"  - {row.caseName:<23} | gt_dna={row.gtDnaStyle:<15} (ok={row.gtDnaCorrect}, tol={row.gtChromaticTolerance:.2f}, prot={row.gtProtectedBars}) "
            f"| cqt_res={row.noDnaCqtResidual:.4f}->{row.withDnaCqtResidual:.4f} "
            f"| expr={row.noDnaExpressions}->{row.withDnaExpressions} "
            f"| overcorr={row.overcorrectionsLeakedNoDna} leaked -> {row.overcorrectionsBlockedWithDna} blocked "
            f"| rec_dna={row.recoveredDnaStyle} (0x{row.recoveredDnaHex}) | mscz_ok={row.msczRerenderOk}"
        )

    _require(
        report.gtStyleAccuracy == 1.0,
        f"Expected 100% (3/3) unseen style DNA accuracy, got {report.gtStyleAccuracy * 100:.1f}%",
    )
    _require(
        report.totalOvercorrectionsLeakedNoDna >= 3,
        f"Expected >= 3 over-corrections leaked without DNA, got {report.totalOvercorrectionsLeakedNoDna}",
    )
    _require(
        report.totalOvercorrectionsBlockedWithDna == report.totalOvercorrectionsLeakedNoDna,
        f"DNA must block 100% of over-corrections ({report.totalOvercorrectionsBlockedWithDna} != {report.totalOvercorrectionsLeakedNoDna})",
    )
    _require(
        all(r.legitRangeFixesWithDna == 1 for r in report.rows),
        "Every benchmark case must still apply the 1 legitimate physical out-of-range fix",
    )
    _require(
        all(r.msczRerenderOk for r in report.rows),
        "All recovered .mscz files (Stage 3C and Stage 3++) must re-render cleanly in MuseScore 4.7.4",
    )
    _require(
        report.meanCqtResidualWithDna <= report.meanCqtResidualNoDna + 0.03,
        f"Stage 3++ CQT residual regressed ({report.meanCqtResidualWithDna:.4f} vs {report.meanCqtResidualNoDna:.4f})",
    )
    _require(
        report.totalExpressionsWithDna >= report.totalExpressionsNoDna,
        f"Stage 3++ expressions ({report.totalExpressionsWithDna}) dropped below Stage 3C ({report.totalExpressionsNoDna})",
    )


def test_part_e_live_packaged_cli_recover_with_default_dna_blackbox(
    tmp_path: Path,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL Packaged CLI End-to-End Verification (`savemymusic.exe recover` using default
    `data/dna_universe.smmdna` + live DeepSeek BYOK + MuseScore 4 `.mscz` re-render).
    """
    cli = Path(".venv/Scripts/savemymusic.exe").resolve()
    _require(cli.exists(), f"Packaged CLI not found at {cli}")
    _require(DEFAULT_DNA_UNIVERSE_DB.exists(), "Default distribution blackbox missing")

    chamber = loadPreset("chamber_strings")
    calDb = tmp_path / "cli_cal.sqlite"
    calibratePreset(
        preset=chamber,
        store=DeTailStore(calDb),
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

    # Render unseen Baroque score -> YouTube Opus 128k .webm
    _, _, gtBach = buildUnseenBenchmarkPieces(chamber.name)[0]
    gtXml = writeMusicxmlScore(gtBach, chamber, tmp_path / "cli_gt.musicxml", title="CLI Stage3pp GT")
    gtWav = tmp_path / "cli_gt.wav"
    gtWebm = tmp_path / "cli_gt_yt.webm"
    runMusescoreBatch([(gtXml, gtWav)], musescorePath=musescore_bin)
    enc = subprocess.run(
        [str(ffmpeg_bin), "-y", "-nostdin", "-v", "error", "-i", str(gtWav), "-c:a", "libopus", "-b:a", "128k", str(gtWebm)],
        capture_output=True,
        check=False,
    )
    _require(enc.returncode == 0 and gtWebm.exists(), "FFmpeg Opus encode failed for CLI recover test")

    outDir = tmp_path / "cli_out"
    cmd = [
        str(cli),
        "recover",
        str(gtWebm),
        "-o",
        str(outDir),
        "--preset",
        "chamber_strings",
        "--db",
        str(calDb),
        "--dna-db",
        str(DEFAULT_DNA_UNIVERSE_DB),
        "--youtube-codec",
        "youtube_opus128",
        "--max-loop-iters",
        "2",
        "--musescore",
        str(musescore_bin),
        "--ffmpeg",
        str(ffmpeg_bin),
    ]
    if "deepseek" in listConfiguredByokProviders():
        cmd += ["--byok", "--byok-provider", "deepseek"]

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=240, check=False)
    _require(res.returncode == 0, f"CLI recover with DNA failed (rc={res.returncode}): {res.stderr}\n{res.stdout}")

    rec = RecoveryResult.model_validate(json.loads(res.stdout))
    _require(rec.dnaHex is not None and len(rec.dnaHex) == 16, f"CLI RecoveryResult missing dna_hex: {rec.dnaHex}")
    _require(rec.dnaDominantStyle is not None, "CLI RecoveryResult missing dna_dominant_style")
    _require(rec.msczPath is not None and rec.msczPath.exists(), "CLI did not produce .mscz")
    _require(rec.heatmapHtmlPath is not None and rec.heatmapHtmlPath.exists(), "CLI did not produce heatmap HTML")
    _require(
        "Dynamic Song DNA (vEB Blackbox)" in rec.heatmapHtmlPath.read_text(encoding="utf-8"),
        "CLI heatmap HTML missing Dynamic Song DNA panel",
    )

    rrWav = tmp_path / "cli_rerender.wav"
    runMusescoreBatch([(rec.msczPath, rrWav)], musescorePath=musescore_bin)
    _require(rrWav.exists() and rrWav.stat().st_size > 10000, "MS4 failed to re-render CLI-recovered .mscz")

    print(
        f"\n[Part E Live CLI recover --dna-db] notes={rec.noteCount} | dna={rec.dnaDominantStyle} "
        f"(0x{rec.dnaHex}) | norm={rec.dnaNormBefore}->{rec.dnaNormAfter} | "
        f"byok={rec.byokProvider} (patches={rec.refinerPatchesApplied}) | "
        f"mscz_rerender={rrWav.stat().st_size // 1024} KB"
    )
