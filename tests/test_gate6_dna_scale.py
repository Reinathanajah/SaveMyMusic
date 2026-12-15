"""UNIT-ONLY STATIC SNAPSHOT HARNESS (ANTI-GOODHART §3.5 NOTICE).

Reads pre-saved `out/gate4_verification/winter_wind_gate4.musicxml` and
`out/gate5_verification/mountain_king_gate5.musicxml` strictly for DNA corpus
scaling benchmarks. NEVER cite this script as live HEAD audio-to-score E2E proof —
run fresh HEAD inference + `tests/test_live_kissin_truth_gate.py`.
"""
from __future__ import annotations

STATIC_SNAPSHOT_ONLY = True

import json
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import (
    CQTConfig,
    DATA_DIR,
    DEFAULT_CALIBRATION_DB,
    loadPreset,
    resolveMusescorePath,
)
from engine.dna.CorpusBuilder import compileScaledDnaUniverse, parseExternalMusicxmlToGraph
from engine.dna.DNASolver import solveSongDna
from engine.dna.ExternalFetcher import (
    DEFAULT_SCALED_CORPUS_DIR,
    fetchScaledExternalCorpus,
    isHeldOutPath,
)
from engine.dna.VEBUniverse import DNAUniverseStore
from engine.ingress.FFmpegLoader import decodeAudio


def runGate6DnaScaling(skipCompile: bool = False) -> dict[str, object]:
    outDir = PROJECT_ROOT / "out" / "gate6_verification"
    outDir.mkdir(parents=True, exist_ok=True)
    corpusDir = DEFAULT_SCALED_CORPUS_DIR
    ms4 = resolveMusescorePath()
    calStore = DeTailStore(DEFAULT_CALIBRATION_DB)

    # Step 1: Concurrently fetch 300-400+ REAL open-source scores + 25-35+ REAL Wikimedia live recordings
    tFetch = time.perf_counter()
    items = fetchScaledExternalCorpus(
        corpusDir=corpusDir,
        maxPerStyle=75,
        downloadLiveAudio=True,
        maxWorkers=12,
    )
    fetchSec = time.perf_counter() - tFetch

    styleFetched = dict(Counter(it.styleLabel for it in items))
    liveFetched = sum(1 for it in items if it.liveAudioPath is not None and it.liveAudioPath.exists())
    liveByStyle = dict(Counter(it.styleLabel for it in items if it.liveAudioPath is not None))
    print(
        f"[Gate 6] Fetched/cached {len(items)} REAL scores ({liveFetched} with REAL live concert audio) "
        f"in {fetchSec:.1f}s | styles={styleFetched} | live={liveByStyle}"
    )

    # Zero held-out leak audit across every single file in `corpus_dir`
    leaked = [str(p) for p in corpusDir.rglob("*") if p.is_file() and isHeldOutPath(str(p))]
    if leaked:
        raise RuntimeError(f"GATE 6 SECURITY VIOLATION: Held-out benchmark leaked into corpus: {leaked}")

    # Step 2: Compile scaled tamper-evident binary blackboxes for Piano, Orchestra, and Chamber Strings
    targets = [
        ("solo_piano", DATA_DIR / "dna_universe_piano.smmdna", 48),
        ("full_orchestra", DATA_DIR / "dna_universe_orchestra.smmdna", 40),
        ("chamber_strings", DATA_DIR / "dna_universe.smmdna", 40),
    ]
    compileReports: dict[str, dict[str, object]] = {}
    for presetName, dbPath, bpp in targets:
        preset = loadPreset(presetName)
        t0 = time.perf_counter()
        if skipCompile and dbPath.exists():
            uStore = DNAUniverseStore(dbPath)
            manifest = uStore.readManifest()
            if manifest is None:
                raise RuntimeError(f"Missing manifest in {dbPath}")
            stats = {
                "total_pieces": 0,
                "live_human_dtw_pieces": 0,
                "compiled_bar_nodes": manifest.totalNodes,
            }
            compSec = 0.0
        else:
            manifest, stats = compileScaledDnaUniverse(
                preset=preset,
                outDbPath=dbPath,
                maxPerStyle=75,
                barsPerPiece=bpp,
                codecProfile="youtube_opus128",
                scoresDir=corpusDir,
                calibrationStore=calStore,
                musescorePath=ms4,
                autoFetchExternal=False,
                downloadLiveAudio=False,
            )
            compSec = time.perf_counter() - t0

        uStore = DNAUniverseStore(dbPath)
        tInt = time.perf_counter()
        integrityOk = uStore.verifyIntegrity()
        tLoad0 = time.perf_counter()
        loadedN = uStore.loadHotIndex()
        hotLoadMs = (time.perf_counter() - tLoad0) * 1000.0
        intMs = (tLoad0 - tInt) * 1000.0

        rep = {
            "db_path": str(dbPath),
            "db_size_mb": round(dbPath.stat().st_size / (1024 * 1024), 2),
            "compile_sec": round(compSec, 2),
            "verify_integrity": integrityOk,
            "verify_integrity_ms": round(intMs, 1),
            "hot_load_ms": round(hotLoadMs, 1),
            "loaded_nodes": loadedN,
            "total_nodes": manifest.totalNodes,
            "style_counts": manifest.styleCounts,
            "sha256_prefix": manifest.sha256Digest[:16],
            "stats": stats,
        }
        compileReports[presetName] = rep
        print(
            f"[Gate 6] Compiled {presetName}: {manifest.totalNodes} nodes, "
            f"{stats.get('total_pieces')} real pieces ({stats.get('live_human_dtw_pieces')} live DTW), "
            f"hot_load={hotLoadMs:.1f}ms, size={rep['db_size_mb']}MB, integrity={integrityOk}"
        )

    # Step 3: Blind Song DNA profiling on our Gate 4 Winter Wind & Gate 5 Mountain King outputs
    wwXml = PROJECT_ROOT / "out" / "gate4_verification" / "winter_wind_gate4.musicxml"
    wwAud = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "live_recording.flac"
    mkXml = PROJECT_ROOT / "out" / "gate5_verification" / "mountain_king_gate5.musicxml"
    mkAud = PROJECT_ROOT / "data" / "blind_benchmarks" / "grieg_mountain_king" / "live_recording.ogg"

    pianoPreset = loadPreset("solo_piano")
    orchPreset = loadPreset("full_orchestra")
    wwGraph = parseExternalMusicxmlToGraph(wwXml, pianoPreset, maxBars=120)
    mkGraph = parseExternalMusicxmlToGraph(mkXml, orchPreset, maxBars=100)
    if wwGraph is None or mkGraph is None:
        raise RuntimeError("Could not parse Gate 4 Winter Wind or Gate 5 Mountain King MusicXML for Gate 6 DNA test")

    yWw, srWw = decodeAudio(wwAud, sampleRate=44100)
    yMk, srMk = decodeAudio(mkAud, sampleRate=44100)

    tDna1 = time.perf_counter()
    wwDna = solveSongDna(
        graph=wwGraph,
        preset=pianoPreset,
        universeStore=DNAUniverseStore(DATA_DIR / "dna_universe_piano.smmdna"),
        audio=yWw,
        sampleRate=srWw,
        calibrationStore=calStore,
        cqtCfg=CQTConfig(),
        pieceId="blind_chopin_winter_wind",
    )
    wwDnaSec = time.perf_counter() - tDna1

    tDna2 = time.perf_counter()
    mkDna = solveSongDna(
        graph=mkGraph,
        preset=orchPreset,
        universeStore=DNAUniverseStore(DATA_DIR / "dna_universe_orchestra.smmdna"),
        audio=yMk,
        sampleRate=srMk,
        calibrationStore=calStore,
        cqtCfg=CQTConfig(),
        pieceId="blind_grieg_mountain_king",
    )
    mkDnaSec = time.perf_counter() - tDna2

    summary = {
        "fetched_total_real_scores": len(items),
        "fetched_live_concert_recordings": liveFetched,
        "fetched_by_style": styleFetched,
        "live_by_style": liveByStyle,
        "held_out_leaks": len(leaked),
        "compiled_blackboxes": compileReports,
        "blind_winter_wind_dna": {
            "solve_sec": round(wwDnaSec, 2),
            "dominant_style": wwDna.dominantStyle,
            "is_hybrid_style": wwDna.isHybridStyle,
            "composer_affinity": wwDna.composerAffinity,
            "song_dna_hex": wwDna.songDnaHex,
            "mean_internal_norm": wwDna.meanInternalNorm,
            "mean_recursive_confidence": wwDna.meanRecursiveConfidence,
            "chromatic_tolerance": wwDna.chromaticTolerance,
            "total_bars_analyzed": wwDna.totalBarsAnalyzed,
            "total_bar_instrument_pairs": wwDna.totalBarInstrumentPairs,
        },
        "blind_mountain_king_dna": {
            "solve_sec": round(mkDnaSec, 2),
            "dominant_style": mkDna.dominantStyle,
            "is_hybrid_style": mkDna.isHybridStyle,
            "composer_affinity": mkDna.composerAffinity,
            "song_dna_hex": mkDna.songDnaHex,
            "mean_internal_norm": mkDna.meanInternalNorm,
            "mean_recursive_confidence": mkDna.meanRecursiveConfidence,
            "chromatic_tolerance": mkDna.chromaticTolerance,
            "total_bars_analyzed": mkDna.totalBarsAnalyzed,
            "total_bar_instrument_pairs": mkDna.totalBarInstrumentPairs,
        },
    }
    (outDir / "gate6_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== GATE 6 SCALED DNA BLACKBOX VERIFICATION ===")
    print(json.dumps(summary, indent=2))

    # Hard objective Gate 6 criteria (ZERO assert!)
    failures: list[str] = []
    if len(items) < 280:
        failures.append(f"fetched_total_real_scores={len(items)} < 280")
    if liveFetched < 18:
        failures.append(f"fetched_live_concert_recordings={liveFetched} < 18")
    for pName, rep in compileReports.items():
        if not rep["verify_integrity"]:
            failures.append(f"{pName} SHA-256 verify_integrity failed")
        if int(rep["total_nodes"]) < 10000:
            failures.append(f"{pName} total_nodes={rep['total_nodes']} < 10,000")
        if float(rep["hot_load_ms"]) > 1200.0:
            failures.append(f"{pName} hot_load_ms={rep['hot_load_ms']} > 1200 ms")
    # Winter Wind must resolve cleanly into Romantic piano kinship (chopin or liszt in top-2!)
    wwTop2 = list(wwDna.composerAffinity.keys())[:2]
    if "chopin" not in wwTop2 and "liszt" not in wwTop2:
        failures.append(f"Winter Wind blind DNA missed Romantic piano kinship: {wwDna.composerAffinity}")
    if wwDna.songDnaHex == mkDna.songDnaHex:
        failures.append("Winter Wind and Mountain King produced identical 64-bit DNA hex!")

    if failures:
        raise RuntimeError("GATE 6 FAILED: " + "; ".join(failures))
    print("\nGATE 6 PASSED ALL HARD CRITERIA!")
    return summary


if __name__ == "__main__":
    runGate6DnaScaling(skipCompile="--skip-compile" in sys.argv)
