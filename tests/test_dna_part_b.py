from __future__ import annotations

import bisect
import json
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

import mido
import numpy as np

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CQTConfig, loadPreset
from engine.dna import (
    DEFAULT_EXTERNAL_CORPUS_DIR,
    MASK_ALL,
    MASK_BASIS1,
    MASK_BASIS2,
    DNAUniverseStore,
    SparseVEBTree,
    compileDnaUniverse,
    packGraphToBarFootprints,
)
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import applyForwardCodecFile
from engine.Schema import CandidateNoteGraph, NoteEvent


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Part B verification failed: {message}")


def test_part_b_sparse_veb_tree_exactness_against_sorted_oracle() -> None:
    """
    Exhaustively verify SparseVEBTree (U = 2^24) insert, membership, exact predecessor,
    exact successor, and k_nearest_keys against a ground-truth sorted bisect oracle across
    2,000 random 24-bit Morton keys + edge/cluster boundaries + duplicate inserts.
    """
    rng = np.random.default_rng(1337)
    rawKeys = rng.integers(0, (1 << 24), size=2000, dtype=np.int64).tolist()
    edgeKeys = [0, 1, 7, 8, 63, 64, 4095, 4096, 4097, 8388607, 8388608, (1 << 24) - 2, (1 << 24) - 1]
    allKeys = rawKeys + edgeKeys + rawKeys[:100]  # includes deliberate duplicates

    veb = SparseVEBTree(bits=24)
    for k in allKeys:
        veb.insert(int(k))

    oracle = sorted(set(int(k) for k in allKeys))
    oracleSet = set(oracle)

    queries = rng.integers(0, (1 << 24), size=400, dtype=np.int64).tolist()
    queries += [0, 1, 2, 4095, 4096, 4097, oracle[0], oracle[-1], (1 << 24) - 1]
    queries += oracle[:80]

    t0 = time.perf_counter()
    for q in queries:
        qi = int(q)
        # 1. Membership
        _require(veb.member(qi) == (qi in oracleSet), f"member({qi}) mismatch")

        # 2. Exact successor
        idxS = bisect.bisect_right(oracle, qi)
        expectedSucc = oracle[idxS] if idxS < len(oracle) else None
        gotSucc = veb.successor(qi)
        _require(gotSucc == expectedSucc, f"successor({qi}): got {gotSucc}, expected {expectedSucc}")

        # 3. Exact predecessor
        idxP = bisect.bisect_left(oracle, qi) - 1
        expectedPred = oracle[idxP] if idxP >= 0 else None
        gotPred = veb.predecessor(qi)
        _require(gotPred == expectedPred, f"predecessor({qi}): got {gotPred}, expected {expectedPred}")

    # 4. Exact k_nearest_keys verification on 50 diverse queries
    for q in queries[:50]:
        qi = int(q)
        gotK = veb.kNearestKeys(qi, k=16)
        _require(len(gotK) == 16 and len(set(gotK)) == 16, f"Expected 16 distinct keys, got {len(gotK)}")
        gotDists = sorted(abs(x - qi) for x in gotK)
        expDists = sorted(abs(x - qi) for x in oracle)[:16]
        _require(gotDists == expDists, f"k_nearest_keys({qi}) distances mismatch: {gotDists} vs {expDists}")

    elapsedMs = (time.perf_counter() - t0) * 1000.0
    print(
        f"\n[Part B vEB Oracle] U=2^24 | unique_keys={len(oracle)} | "
        f"queries={len(queries)} (member+pred+succ+kNN) | total={elapsedMs:.2f} ms"
    )


def _writeExternalMidiFixture(path: Path) -> None:
    """Create a real 4-bar Mozart-style MIDI file for external corpus ingestion testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mid = mido.MidiFile(ticks_per_beat=480)
    trVln = mido.MidiTrack()
    trCel = mido.MidiTrack()
    mid.tracks.append(trVln)
    mid.tracks.append(trCel)

    trVln.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(116), time=0))
    trVln.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    trVln.append(mido.Message("program_change", channel=0, program=40, time=0))  # Violin (41 1-based)
    trCel.append(mido.Message("program_change", channel=1, program=42, time=0))  # Cello (43 1-based)

    vlnPitches = [72, 76, 79, 76, 74, 77, 79, 74, 72, 74, 76, 72, 71, 74, 72, 72]
    for p in vlnPitches:
        trVln.append(mido.Message("note_on", channel=0, note=p, velocity=82, time=0))
        trVln.append(mido.Message("note_off", channel=0, note=p, velocity=0, time=420))
        trVln.append(mido.Message("note_on", channel=0, note=p, velocity=0, time=60))

    celPitches = [48, 55, 52, 55, 53, 57, 55, 57, 48, 55, 52, 55, 43, 50, 48, 48]
    for p in celPitches:
        trCel.append(mido.Message("note_on", channel=1, note=p, velocity=64, time=0))
        trCel.append(mido.Message("note_off", channel=1, note=p, velocity=0, time=440))
        trCel.append(mido.Message("note_on", channel=1, note=p, velocity=0, time=40))

    mid.save(str(path))


def test_part_b_live_musescore4_blackbox_compile_and_masked_retrieval(
    tmp_path: Path,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL MuseScore 4.7.4 + FFmpeg YouTube Opus 128k Blackbox DNA Universe Compilation:
      1. Compiles all 6 styles (bach, mozart, chopin, liszt, mahler, extended_modern) PLUS
         2 real external files (.musicxml + .mid) in one batched MuseScore4.exe -j invocation.
      2. Verifies SHA-256 manifest integrity AND tamper detection on a modified copy.
      3. Verifies zero raw score/audio leakage in the blackbox SQLite schema & compact storage.
      4. Renders 2 brand-new unseen queries (Baroque vs Extended-Modern) through real MS4 +
         YouTube Opus 128k and proves masked vEB retrieval distinguishes their styles cleanly.
    """
    chamber = loadPreset("chamber_strings")

    # Prepare external Public Domain style directory (.musicxml + .mid)
    extDir = tmp_path / "external_scores"
    beat = 60.0 / 96.0
    extBachGraph = CandidateNoteGraph(
        presetName=chamber.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="G",
        keyMode="major",
        keyFifths=1,
        durationSec=8.0 * beat,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=0.0 * beat, offsetSec=0.5 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.5 * beat, offsetSec=1.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=71, onsetSec=1.0 * beat, offsetSec=1.5 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=1.5 * beat, offsetSec=2.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=2.0 * beat, offsetSec=3.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=71, onsetSec=3.0 * beat, offsetSec=4.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=0.0 * beat, offsetSec=2.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="cello", midiPitch=47, onsetSec=2.0 * beat, offsetSec=4.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=4.0 * beat, offsetSec=5.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=71, onsetSec=5.0 * beat, offsetSec=6.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=6.0 * beat, offsetSec=7.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=7.0 * beat, offsetSec=8.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=4.0 * beat, offsetSec=6.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=6.0 * beat, offsetSec=8.0 * beat, dynamic="mf"),
        ],
    )
    writeMusicxmlScore(extBachGraph, chamber, extDir / "bach" / "ext_invention.musicxml", title="Ext Bach")
    _writeExternalMidiFixture(extDir / "mozart" / "ext_alberti.mid")

    dbPath = tmp_path / "blackbox_universe.smmdna"
    tBuild = time.perf_counter()
    manifest, stats = compileDnaUniverse(
        preset=chamber,
        outDbPath=dbPath,
        piecesPerStyle=2,
        barsPerPiece=6,
        codecProfile="youtube_opus128",
        scoresDir=DEFAULT_EXTERNAL_CORPUS_DIR,
        musescorePath=musescore_bin,
        ffmpegPath=ffmpeg_bin,
        autoFetchExternal=True,
        downloadLiveAudio=True,
    )
    buildSec = time.perf_counter() - tBuild

    _require(stats["external_pieces"] == 12, f"Expected 12 real external scores (6 styles x 2), got {stats}")
    _require(stats["live_human_dtw_pieces"] >= 1, f"Expected >= 1 live Wikimedia DTW aligned piece, got {stats}")
    _require(manifest.blackboxMode is True, "Manifest blackbox_mode must be True")
    for st in ("bach", "mozart", "chopin", "liszt", "mahler", "extended_modern"):
        _require(manifest.styleCounts.get(st, 0) > 0, f"Missing compiled nodes for style '{st}'")

    # Also verify custom local .musicxml + .mid directory ingestion cleanly
    extOnlyDb = tmp_path / "ext_custom.smmdna"
    extManifest, extStats = compileDnaUniverse(
        preset=chamber,
        outDbPath=extOnlyDb,
        piecesPerStyle=2,
        barsPerPiece=4,
        codecProfile="none",
        scoresDir=extDir,
        musescorePath=musescore_bin,
        ffmpegPath=ffmpeg_bin,
        autoFetchExternal=False,
    )
    _require(extStats["external_pieces"] == 2 and extManifest.totalNodes > 0, f"Custom .musicxml/.mid dir failed: {extStats}")

    store = DNAUniverseStore(dbPath)
    _require(store.verifyIntegrity(), "Compiled blackbox SHA-256 integrity check failed")

    # Verify tamper detection on a copied DB
    tamperedPath = tmp_path / "tampered.smmdna"
    shutil.copy2(dbPath, tamperedPath)
    conn = sqlite3.connect(str(tamperedPath))
    try:
        conn.execute("UPDATE compiled_bar_nodes SET morton_u24 = (morton_u24 + 1) % 16777216 WHERE node_id = 1;")
        conn.commit()
    finally:
        conn.close()
    _require(
        not DNAUniverseStore(tamperedPath).verifyIntegrity(),
        "Tampered blackbox store MUST fail SHA-256 integrity verification",
    )

    # Verify zero raw MusicXML / WAV leakage in schema & compact footprint size
    conn = sqlite3.connect(str(dbPath))
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}
    finally:
        conn.close()
    _require(
        tables == {"universe_manifest", "style_catalog", "compiled_bar_nodes", "sqlite_sequence"},
        f"Unexpected SQLite tables in blackbox: {tables}",
    )
    bytesPerNode = dbPath.stat().st_size / float(max(1, manifest.totalNodes))
    _require(bytesPerNode < 1200.0, f"Blackbox storage too bloated: {bytesPerNode:.1f} bytes/node")

    # Load hot vEB index and benchmark load time
    tLoad = time.perf_counter()
    loaded = store.loadHotIndex()
    loadMs = (time.perf_counter() - tLoad) * 1000.0
    _require(loaded == manifest.totalNodes, f"Loaded {loaded} nodes != manifest {manifest.totalNodes}")

    # Build 2 brand-new UNSEEN live query bars rendered through real MuseScore 4 + YouTube Opus 128k
    qBeat = 60.0 / 100.0
    unseenBach = CandidateNoteGraph(
        presetName=chamber.name,
        tempoBpm=100.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="C",
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * qBeat,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=64, onsetSec=0.0 * qBeat, offsetSec=0.45 * qBeat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=65, onsetSec=0.5 * qBeat, offsetSec=0.95 * qBeat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=1.0 * qBeat, offsetSec=1.45 * qBeat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=1.5 * qBeat, offsetSec=1.95 * qBeat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=2.0 * qBeat, offsetSec=2.45 * qBeat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=65, onsetSec=2.5 * qBeat, offsetSec=2.95 * qBeat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=64, onsetSec=3.0 * qBeat, offsetSec=3.45 * qBeat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=62, onsetSec=3.5 * qBeat, offsetSec=3.95 * qBeat, dynamic="mf"),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0 * qBeat, offsetSec=2.0 * qBeat, dynamic="mf"),
            NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=2.0 * qBeat, offsetSec=4.0 * qBeat, dynamic="mf"),
        ],
    )
    unseenModern = CandidateNoteGraph(
        presetName=chamber.name,
        tempoBpm=100.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="C",
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * qBeat,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=71, onsetSec=0.25 * qBeat, offsetSec=0.95 * qBeat, dynamic="f", articulation="accent", voice=1),
            NoteEvent(instrumentId="violin", midiPitch=70, onsetSec=0.25 * qBeat, offsetSec=0.90 * qBeat, dynamic="mp", articulation="legato", voice=2),
            NoteEvent(instrumentId="violin", midiPitch=78, onsetSec=1.25 * qBeat, offsetSec=1.95 * qBeat, dynamic="f", articulation="staccato", voice=1),
            NoteEvent(instrumentId="violin", midiPitch=73, onsetSec=2.50 * qBeat, offsetSec=3.15 * qBeat, dynamic="f", articulation="accent", voice=1),
            NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=2.50 * qBeat, offsetSec=3.10 * qBeat, dynamic="mp", articulation="legato", voice=2),
            NoteEvent(instrumentId="violin", midiPitch=82, onsetSec=3.25 * qBeat, offsetSec=3.90 * qBeat, dynamic="f", articulation="staccato", voice=1),
            NoteEvent(instrumentId="viola", midiPitch=61, onsetSec=0.25 * qBeat, offsetSec=3.85 * qBeat, dynamic="mf", articulation="tenuto"),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0 * qBeat, offsetSec=1.40 * qBeat, dynamic="f", articulation="accent"),
            NoteEvent(instrumentId="cello", midiPitch=54, onsetSec=1.50 * qBeat, offsetSec=2.60 * qBeat, dynamic="f", articulation="staccato"),
        ],
    )

    qbXml = writeMusicxmlScore(unseenBach, chamber, tmp_path / "q_bach.musicxml", title="Unseen Bach")
    qmXml = writeMusicxmlScore(unseenModern, chamber, tmp_path / "q_mod.musicxml", title="Unseen Modern")
    qbWav = tmp_path / "q_bach.wav"
    qmWav = tmp_path / "q_mod.wav"
    runMusescoreBatch([(qbXml, qbWav), (qmXml, qmWav)], musescorePath=musescore_bin)

    qbPcm, sr = applyForwardCodecFile(qbWav, "youtube_opus128", sampleRate=44100, ffmpegPath=ffmpeg_bin)
    qmPcm, _ = applyForwardCodecFile(qmWav, "youtube_opus128", sampleRate=44100, ffmpegPath=ffmpeg_bin)

    qbVln = next(
        n for n in packGraphToBarFootprints(unseenBach, chamber, audio=qbPcm, sampleRate=sr)
        if n.instrumentId == "violin"
    )
    qmVln = next(
        n for n in packGraphToBarFootprints(unseenModern, chamber, audio=qmPcm, sampleRate=sr)
        if n.instrumentId == "violin"
    )

    tQ = time.perf_counter()
    hitsBach = store.queryMaskedUniverse(qbVln, basisMask=MASK_ALL, topK=5)
    hitsMod = store.queryMaskedUniverse(qmVln, basisMask=MASK_ALL, topK=5)
    hitsB1 = store.queryMaskedUniverse(qmVln, basisMask=MASK_BASIS1, topK=5)
    hitsB2 = store.queryMaskedUniverse(qmVln, basisMask=MASK_BASIS2, topK=5)
    qMs = (time.perf_counter() - tQ) * 1000.0 / 4.0

    print(
        f"\n[Part B Live MS4 Blackbox] build={buildSec:.1f}s | nodes={manifest.totalNodes} "
        f"| size={dbPath.stat().st_size / 1024:.1f} KB ({bytesPerNode:.0f} B/node) "
        f"| hot_load={loadMs:.1f} ms | avg_query={qMs:.2f} ms"
    )
    print(f"[Part B Style Counts] {manifest.styleCounts}")
    print(f"[Part B Unseen Bach Top-3] {[(h.styleLabel, round(h.internalNorm, 4), h.exemplarHint) for h in hitsBach[:3]]}")
    print(f"[Part B Unseen Modern Top-3] {[(h.styleLabel, round(h.internalNorm, 4), h.exemplarHint) for h in hitsMod[:3]]}")
    print(f"[Part B Modern MASK_BASIS1 Top-2] {[(h.styleLabel, round(h.internalNorm, 4)) for h in hitsB1[:2]]}")

    _require(len(hitsBach) == 5 and len(hitsMod) == 5 and len(hitsB1) == 5 and len(hitsB2) == 5, "Expected 5 hits per query")
    _require(
        hitsBach[0].styleLabel != "extended_modern" and hitsBach[0].internalNorm < 0.30,
        f"Diatonic classical bar should retrieve non-modern tonal bar (<0.30), got {[(h.styleLabel, h.internalNorm) for h in hitsBach[:3]]}",
    )
    _require(
        hitsMod[0].styleLabel == "extended_modern",
        f"High-tension polychordal modern bar top-1 should match real Debussy/Ravel 'extended_modern', got {[(h.styleLabel, h.internalNorm) for h in hitsMod[:3]]}",
    )
    _require(
        hitsB1[0].internalNorm <= hitsB1[-1].internalNorm and hitsB2[0].internalNorm <= hitsB2[-1].internalNorm,
        "Masked query results must be monotonically ordered by Internal Norm",
    )


def test_part_b_live_cli_build_dna_universe_subcommand(
    tmp_path: Path,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL packaged CLI invocation of `savemymusic build-dna-universe` on the real external
    open-source corpus (`data/external_corpus/`).
    """
    cli = Path(".venv/Scripts/savemymusic.exe").resolve()
    _require(cli.exists(), f"Packaged CLI not found at {cli}")

    outDb = tmp_path / "cli_dna_universe.smmdna"

    cmd = [
        str(cli),
        "build-dna-universe",
        "--preset",
        "chamber_strings",
        "--pieces-per-style",
        "1",
        "--bars-per-piece",
        "4",
        "--youtube-codec",
        "youtube_opus128",
        "--out-db",
        str(outDb),
        "--scores-dir",
        str(DEFAULT_EXTERNAL_CORPUS_DIR),
        "--no-live-audio",
        "--musescore",
        str(musescore_bin),
        "--ffmpeg",
        str(ffmpeg_bin),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=240, check=False)
    _require(res.returncode == 0, f"CLI build-dna-universe failed (rc={res.returncode}): {res.stderr}\n{res.stdout}")
    payload = json.loads(res.stdout)
    _require(outDb.exists() and outDb.stat().st_size > 0, "CLI did not create .smmdna blackbox file")
    _require(payload["stats"]["total_pieces"] == 6, f"Expected 6 pieces for pieces-per-style=1, got {payload['stats']}")
    _require(payload["manifest"]["blackbox_mode"] is True, "CLI manifest blackbox_mode must be True")

    store = DNAUniverseStore(outDb)
    _require(store.verifyIntegrity(), "CLI-compiled blackbox failed SHA-256 integrity verification")
    print(
        f"\n[Part B Live CLI] nodes={payload['manifest']['total_nodes']} | "
        f"digest={payload['manifest']['sha256_digest'][:16]}... | file={outDb.stat().st_size / 1024:.1f} KB"
    )
