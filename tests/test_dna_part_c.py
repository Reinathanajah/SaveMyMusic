from __future__ import annotations

import itertools
import json
import math
import subprocess
import time
from pathlib import Path

import pytest

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import loadPreset
from engine.dna import (
    MASK_ALL,
    DNAUniverseStore,
    SongDNAProfile,
    compileDnaUniverse,
    maskedHammingDistance,
    solveSongDna,
)
from engine.dna.DNASolver import _dijkstraStyleTrajectory
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import applyForwardCodecFile
from engine.Schema import CandidateNoteGraph, NoteEvent


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Part C verification failed: {message}")


def _buildUnseenBachBars(
    presetName: str,
    startBar: int,
    nBars: int,
    bpm: float = 100.0,
) -> list[NoteEvent]:
    """Unseen D-major Baroque diatonic counterpoint bars (never in compiled corpus)."""
    beat = 60.0 / bpm
    barDur = 4.0 * beat
    # D major scale MIDI notes around D4..F#5
    vlnPhrases = [
        [62, 64, 66, 67, 69, 67, 66, 64],
        [66, 67, 69, 71, 73, 71, 69, 67],
        [69, 67, 66, 64, 66, 67, 69, 66],
        [64, 66, 67, 66, 64, 62, 61, 62],
    ]
    vlaPitches = [(57, 59), (59, 61), (57, 54), (55, 57)]
    celPitches = [(50, 54, 57, 54), (47, 50, 54, 50), (45, 50, 52, 50), (45, 43, 45, 50)]
    cbPitches = [(38, 42, 45, 42), (35, 38, 42, 38), (33, 38, 40, 38), (33, 31, 33, 38)]

    notes: list[NoteEvent] = []
    for k in range(nBars):
        tBar = (startBar + k) * barDur
        ph = vlnPhrases[k % len(vlnPhrases)]
        for s, p in enumerate(ph):
            t0 = tBar + s * 0.5 * beat
            notes.append(
                NoteEvent(
                    instrumentId="violin",
                    midiPitch=p,
                    onsetSec=t0,
                    offsetSec=t0 + 0.44 * beat,
                    velocity=84,
                    dynamic="mf",
                    articulation="none",
                )
            )
        vp1, vp2 = vlaPitches[k % len(vlaPitches)]
        notes.append(NoteEvent(instrumentId="viola", midiPitch=vp1, onsetSec=tBar, offsetSec=tBar + 1.90 * beat, velocity=80, dynamic="mf"))
        notes.append(NoteEvent(instrumentId="viola", midiPitch=vp2, onsetSec=tBar + 2.0 * beat, offsetSec=tBar + 3.90 * beat, velocity=80, dynamic="mf"))
        for q, cp in enumerate(celPitches[k % len(celPitches)]):
            t0 = tBar + q * beat
            notes.append(NoteEvent(instrumentId="cello", midiPitch=cp, onsetSec=t0, offsetSec=t0 + 0.88 * beat, velocity=82, dynamic="mf"))
        for q, bp in enumerate(cbPitches[k % len(cbPitches)]):
            t0 = tBar + q * beat
            notes.append(
                NoteEvent(
                    instrumentId="contrabass",
                    midiPitch=bp,
                    onsetSec=t0,
                    offsetSec=t0 + 0.88 * beat,
                    velocity=82,
                    dynamic="mf",
                    articulation="tenuto" if q == 0 else "none",
                )
            )
    return notes


def _buildUnseenModernBars(
    presetName: str,
    startBar: int,
    nBars: int,
    bpm: float = 100.0,
) -> list[NoteEvent]:
    """Unseen syncopated polychordal extended-harmony bars (maj9#11 / dom7b9#11 clusters)."""
    beat = 60.0 / bpm
    barDur = 4.0 * beat
    # F-based polychordal color voicings with deliberate m2, tritone, and M7 vertical tensions
    chords = [
        (65, 76, 71, 82),  # F + E(M7) + B(#11) + Bb
        (67, 74, 73, 80),  # G + D + Db(b5) + Ab(b9)
        (63, 74, 69, 75),  # Eb + D(M7) + A(#11) + Eb
        (66, 77, 72, 79),  # F# + F(M7) + C(#11) + G(b9)
    ]
    syncOnsets = [0.25, 1.25, 2.50, 3.25]

    notes: list[NoteEvent] = []
    for k in range(nBars):
        tBar = (startBar + k) * barDur
        c = chords[k % len(chords)]
        dyn = "f" if k % 2 == 0 else "mp"
        for idxS, relB in enumerate(syncOnsets):
            p = c[idxS]
            t0 = tBar + relB * beat
            art = "accent" if idxS in (0, 2) else "staccato"
            notes.append(
                NoteEvent(
                    instrumentId="violin",
                    midiPitch=p,
                    onsetSec=t0,
                    offsetSec=min(tBar + barDur - 0.02, t0 + 0.60 * beat),
                    velocity=100 if dyn == "f" else 70,
                    dynamic=dyn,
                    articulation=art,
                    voice=1,
                )
            )
            if idxS in (0, 2):
                # Deliberate chromatic cluster color voice 2
                notes.append(
                    NoteEvent(
                        instrumentId="violin",
                        midiPitch=p - 1,
                        onsetSec=t0,
                        offsetSec=min(tBar + barDur - 0.02, t0 + 0.56 * beat),
                        velocity=68,
                        dynamic="mp",
                        articulation="legato",
                        voice=2,
                    )
                )
        # Inner viola & cello polychordal tensions
        notes.append(
            NoteEvent(
                instrumentId="viola",
                midiPitch=c[1] - 12,
                onsetSec=tBar + 0.25 * beat,
                offsetSec=tBar + 3.85 * beat,
                velocity=84,
                dynamic="mf",
                articulation="tenuto",
            )
        )
        notes.append(
            NoteEvent(
                instrumentId="cello",
                midiPitch=c[2] - 24,
                onsetSec=tBar + 0.25 * beat,
                offsetSec=tBar + 3.85 * beat,
                velocity=84,
                dynamic="mf",
                articulation="tenuto",
            )
        )
        # Syncopated chromatic contrabass groove
        for idxB, (relB, shift) in enumerate([(0.0, 0), (1.50, 6), (2.75, 1)]):
            t0 = tBar + relB * beat
            notes.append(
                NoteEvent(
                    instrumentId="contrabass",
                    midiPitch=max(28, min(55, (c[0] - 24) + shift)),
                    onsetSec=t0,
                    offsetSec=min(tBar + barDur - 0.02, t0 + 0.85 * beat),
                    velocity=100,
                    dynamic="f",
                    articulation="accent" if idxB == 0 else "staccato",
                )
            )
    return notes


@pytest.fixture(scope="module")
def compiled_chamber_blackbox(
    tmp_path_factory: pytest.TempPathFactory,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> tuple[Path, str]:
    """Compile ONE real invariant 6-style MS4 + YouTube Opus 128k blackbox shared across Part C tests."""
    chamber = loadPreset("chamber_strings")
    dbDir = tmp_path_factory.mktemp("smm_part_c_universe")
    dbPath = dbDir / "invariant_blackbox.smmdna"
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
    _require(manifest.totalNodes > 0, "Failed to compile module-scoped blackbox universe")
    return dbPath, manifest.sha256Digest


def test_part_c_dijkstra_smoothing_and_hybrid_transition_math() -> None:
    """
    Verify exact non-negative Dijkstra trajectory properties:
      1. Suppresses isolated 1-bar noisy dip inside a coherent Bach passage and raises
         recursive_confidence strictly above local_confidence.
      2. Cleanly transitions right at Bar 5 on a genuine 4-bar Bach -> 4-bar Modern hybrid.
      3. Matches brute-force global minimum cost over all 2^8 = 256 possible paths exactly.
    """
    styles = ["bach", "extended_modern"]

    # Case 1: 8-bar Bach with a single noisy Bar 4 dip
    noisyPosts = [{"bach": 0.72, "extended_modern": 0.28} for _ in range(8)]
    noisyPosts[3] = {"bach": 0.38, "extended_modern": 0.62}  # isolated 1-bar glitch
    path1, conf1, cost1 = _dijkstraStyleTrajectory(noisyPosts, styles, switchPenalty=0.75)
    _require(path1 == ["bach"] * 8, f"Dijkstra failed to smooth 1-bar noise glitch: {path1}")
    _require(
        conf1[3] > 0.38,
        f"Recursive confidence on noisy Bar 4 ({conf1[3]}) must exceed raw local_confidence (0.38)",
    )

    # Case 2: Genuine hybrid (Bars 1-4 Bach -> Bars 5-8 Extended-Modern)
    hybridPosts = (
        [{"bach": 0.78, "extended_modern": 0.22} for _ in range(4)]
        + [{"bach": 0.18, "extended_modern": 0.82} for _ in range(4)]
    )
    path2, conf2, cost2 = _dijkstraStyleTrajectory(hybridPosts, styles, switchPenalty=0.75)
    _require(
        path2 == ["bach"] * 4 + ["extended_modern"] * 4,
        f"Dijkstra failed to detect exact Bar 5 hybrid transition: {path2}",
    )

    # Case 3: Exact Bellman optimality check against brute-force enumeration of all 2^8 paths
    switchCost = 0.75 * 1.35  # baroque != modern_extended (cross_era_bonus=0.35)
    bruteMin = float("inf")
    for seq in itertools.product(range(2), repeat=8):
        c = sum(-math.log(hybridPosts[b][styles[seq[b]]]) for b in range(8))
        for b in range(1, 8):
            if seq[b] != seq[b - 1]:
                c += switchCost
        if c < bruteMin:
            bruteMin = c

    _require(
        abs(cost2 - bruteMin) < 1e-3,
        f"Dijkstra cost ({cost2:.5f}) diverged from brute-force global optimum ({bruteMin:.5f})",
    )
    print(
        f"\n[Part C Dijkstra Math] glitch_smoothed={path1[3]} (local=0.38 -> rec={conf1[3]:.3f}) | "
        f"hybrid_split={path2[:4]} -> {path2[4:]} | opt_cost={cost2:.4f} (brute={bruteMin:.4f})"
    )


def test_part_c_full_abc_glue_live_musescore4_pure_and_hybrid_songs(
    tmp_path: Path,
    compiled_chamber_blackbox: tuple[Path, str],
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL Stage 3++ A + B + C End-to-End Glue Verification:
      - Renders 3 brand-new unseen 4-instrument pieces (Pure Bach, Pure Extended-Modern, and
        8-bar Hybrid Bach->Extended-Modern) through real MuseScore 4.7.4 + YouTube Opus 128k.
      - Solves dynamic SongDNAProfile for each against the EXACT SAME invariant blackbox.
      - Proves empirically:
          1. Pure Bach -> dominant_style='bach', low chromatic_tolerance, 0 protected dissonance bars.
          2. Pure Modern -> dominant_style='extended_modern', high chromatic_tolerance, protected bars.
          3. Hybrid -> is_hybrid_style=True, detects both Bach (bars 1-4) and Extended-Modern (bars 5-8)
             with real Dijkstra StyleTransition and selective dissonance protection on bars 5-8 only!
          4. Measurable 64-bit Song DNA bitstring separates Bach vs Modern cleanly & is 100% deterministic.
    """
    dbPath, expectedDigest = compiled_chamber_blackbox
    chamber = loadPreset("chamber_strings")
    beat = 60.0 / 100.0

    pureBach = CandidateNoteGraph(
        presetName=chamber.name,
        tempoBpm=100.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="D",
        keyMode="major",
        keyFifths=2,
        durationSec=16.0 * beat,
        notes=_buildUnseenBachBars(chamber.name, startBar=0, nBars=4, bpm=100.0),
    )
    pureModern = CandidateNoteGraph(
        presetName=chamber.name,
        tempoBpm=100.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="F",
        keyMode="major",
        keyFifths=-1,
        durationSec=16.0 * beat,
        notes=_buildUnseenModernBars(chamber.name, startBar=0, nBars=4, bpm=100.0),
    )
    hybridSong = CandidateNoteGraph(
        presetName=chamber.name,
        tempoBpm=100.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="D",
        keyMode="major",
        keyFifths=2,
        durationSec=32.0 * beat,
        notes=(
            _buildUnseenBachBars(chamber.name, startBar=0, nBars=4, bpm=100.0)
            + _buildUnseenModernBars(chamber.name, startBar=4, nBars=4, bpm=100.0)
        ),
    )

    xmlB = writeMusicxmlScore(pureBach, chamber, tmp_path / "unseen_bach.musicxml", title="Unseen Bach")
    xmlM = writeMusicxmlScore(pureModern, chamber, tmp_path / "unseen_modern.musicxml", title="Unseen Modern")
    xmlH = writeMusicxmlScore(hybridSong, chamber, tmp_path / "unseen_hybrid.musicxml", title="Unseen Hybrid")
    wavB = tmp_path / "unseen_bach.wav"
    wavM = tmp_path / "unseen_modern.wav"
    wavH = tmp_path / "unseen_hybrid.wav"

    runMusescoreBatch([(xmlB, wavB), (xmlM, wavM), (xmlH, wavH)], musescorePath=musescore_bin)

    pcmB, sr = applyForwardCodecFile(wavB, "youtube_opus128", sampleRate=44100, ffmpegPath=ffmpeg_bin)
    pcmM, _ = applyForwardCodecFile(wavM, "youtube_opus128", sampleRate=44100, ffmpegPath=ffmpeg_bin)
    pcmH, _ = applyForwardCodecFile(wavH, "youtube_opus128", sampleRate=44100, ffmpegPath=ffmpeg_bin)

    universe = DNAUniverseStore(dbPath)

    t0 = time.perf_counter()
    dnaBach = solveSongDna(pureBach, chamber, universe, audio=pcmB, sampleRate=sr, pieceId="unseen_bach")
    dnaBachRep = solveSongDna(pureBach, chamber, universe, audio=pcmB, sampleRate=sr, pieceId="unseen_bach")
    dnaModern = solveSongDna(pureModern, chamber, universe, audio=pcmM, sampleRate=sr, pieceId="unseen_modern")
    dnaHybrid = solveSongDna(hybridSong, chamber, universe, audio=pcmH, sampleRate=sr, pieceId="unseen_hybrid")
    solveMs = (time.perf_counter() - t0) * 1000.0 / 4.0

    dnaDistBm = maskedHammingDistance(dnaBach.songDnaU64, dnaModern.songDnaU64, MASK_ALL)
    hybridBarStyles = [b.dominantStyle for b in dnaHybrid.barDna]

    print(
        f"\n[Part C Live A+B+C Glue] avg_solve={solveMs:.1f} ms | "
        f"DNA_Hamming(bach, modern)={dnaDistBm:.4f}"
    )
    print(
        f"  Pure Bach   : dom={dnaBach.dominantStyle} | hex={dnaBach.songDnaHex} | "
        f"chrom_tol={dnaBach.chromaticTolerance:.2f} | prot={dnaBach.dissonanceProtectionBars} | "
        f"aff={dnaBach.composerAffinity}"
    )
    print(
        f"  Pure Modern : dom={dnaModern.dominantStyle} | hex={dnaModern.songDnaHex} | "
        f"chrom_tol={dnaModern.chromaticTolerance:.2f} | prot={dnaModern.dissonanceProtectionBars} | "
        f"aff={dnaModern.composerAffinity}"
    )
    print(
        f"  Hybrid 8-Bar: dom={dnaHybrid.dominantStyle} | hybrid={dnaHybrid.isHybridStyle} | "
        f"hex={dnaHybrid.songDnaHex} | bars={hybridBarStyles} | "
        f"transitions={[(t.measureNumber, t.fromStyle, t.toStyle) for t in dnaHybrid.styleTransitions]} | "
        f"prot={dnaHybrid.dissonanceProtectionBars} | aff={dnaHybrid.composerAffinity}"
    )

    # 1. Determinism & invariant blackbox binding
    _require(dnaBach.songDnaU64 == dnaBachRep.songDnaU64, "SongDNAProfile is non-deterministic")
    _require(dnaBach.universeDigest == expectedDigest, "Bach DNA universe_digest mismatch")
    _require(dnaModern.universeDigest == expectedDigest, "Modern DNA universe_digest mismatch")
    _require(dnaHybrid.universeDigest == expectedDigest, "Hybrid DNA universe_digest mismatch")
    _require(universe.verifyIntegrity(), "Invariant blackbox changed unexpectedly during dynamic solving")

    # 2. Pure Bach checks
    _require(dnaBach.totalBarsAnalyzed == 4 and dnaBach.totalBarInstrumentPairs == 16, f"Unexpected Bach pair counts: {dnaBach.totalBarsAnalyzed}/{dnaBach.totalBarInstrumentPairs}")
    _require(dnaBach.dominantStyle == "bach", f"Expected Pure Bach dominant_style='bach', got '{dnaBach.dominantStyle}'")
    _require(dnaBach.chromaticTolerance < 0.45, f"Bach chromatic_tolerance too high: {dnaBach.chromaticTolerance}")
    _require(len(dnaBach.dissonanceProtectionBars) == 0, f"Pure Bach should not trigger dissonance protection: {dnaBach.dissonanceProtectionBars}")

    # 3. Pure Extended-Modern checks
    _require(dnaModern.totalBarsAnalyzed == 4 and dnaModern.totalBarInstrumentPairs == 16, f"Unexpected Modern pair counts")
    _require(dnaModern.dominantStyle == "extended_modern", f"Expected Pure Modern dominant_style='extended_modern', got '{dnaModern.dominantStyle}'")
    _require(dnaModern.chromaticTolerance >= 0.65, f"Modern chromatic_tolerance too low: {dnaModern.chromaticTolerance}")
    _require(len(dnaModern.dissonanceProtectionBars) >= 3, f"Expected >= 3 protected dissonance bars on Modern piece, got {dnaModern.dissonanceProtectionBars}")

    # 4. Hybrid 8-bar (Bars 1-4 Bach -> Bars 5-8 Extended-Modern) checks
    _require(dnaHybrid.totalBarsAnalyzed == 8 and dnaHybrid.totalBarInstrumentPairs == 32, "Expected 8 bars / 32 pairs on Hybrid song")
    _require(dnaHybrid.isHybridStyle is True, f"Hybrid song must set is_hybrid_style=True, aff={dnaHybrid.composerAffinity}")
    _require(
        dnaHybrid.composerAffinity.get("bach", 0.0) >= 0.25 and dnaHybrid.composerAffinity.get("extended_modern", 0.0) >= 0.25,
        f"Hybrid song must capture strong affinity for both bach & extended_modern: {dnaHybrid.composerAffinity}",
    )
    _require(
        sum(1 for s in hybridBarStyles[:4] if s == "bach") >= 3,
        f"Bars 1-4 of hybrid should map predominantly to 'bach', got {hybridBarStyles[:4]}",
    )
    _require(
        sum(1 for s in hybridBarStyles[4:] if s == "extended_modern") >= 3,
        f"Bars 5-8 of hybrid should map predominantly to 'extended_modern', got {hybridBarStyles[4:]}",
    )
    _require(
        any(t.fromStyle == "bach" and t.toStyle == "extended_modern" and t.measureNumber in (4, 5, 6) for t in dnaHybrid.styleTransitions),
        f"Expected Dijkstra transition bach -> extended_modern near bar 5, got {dnaHybrid.styleTransitions}",
    )
    _require(
        all(b >= 4 for b in dnaHybrid.dissonanceProtectionBars) and len(dnaHybrid.dissonanceProtectionBars) >= 3,
        f"Dissonance protection should focus on modern half (bars 5-8), got {dnaHybrid.dissonanceProtectionBars}",
    )

    # 5. Distinct measurable 64-bit Song DNA bitstrings
    _require(
        dnaDistBm >= 0.20,
        f"Expected measurable 64-bit DNA separation >= 0.20 between Bach and Modern, got {dnaDistBm:.4f}",
    )


def test_part_c_live_cli_analyze_dna_glue(
    tmp_path: Path,
    compiled_chamber_blackbox: tuple[Path, str],
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL packaged CLI invocation of `savemymusic.exe analyze-dna` gluing Part A + B + C
    on a live MuseScore 4 rendered + YouTube Opus 128k transcoded hybrid score.
    """
    cli = Path(".venv/Scripts/savemymusic.exe").resolve()
    _require(cli.exists(), f"Packaged CLI not found at {cli}")

    dbPath, expectedDigest = compiled_chamber_blackbox
    chamber = loadPreset("chamber_strings")
    beat = 60.0 / 100.0
    hybrid = CandidateNoteGraph(
        presetName=chamber.name,
        tempoBpm=100.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="D",
        keyMode="major",
        keyFifths=2,
        durationSec=32.0 * beat,
        notes=(
            _buildUnseenBachBars(chamber.name, startBar=0, nBars=4, bpm=100.0)
            + _buildUnseenModernBars(chamber.name, startBar=4, nBars=4, bpm=100.0)
        ),
    )

    xmlPath = writeMusicxmlScore(hybrid, chamber, tmp_path / "cli_hybrid.musicxml", title="CLI Hybrid")
    wavPath = tmp_path / "cli_hybrid.wav"
    webmPath = tmp_path / "cli_hybrid_yt.webm"
    runMusescoreBatch([(xmlPath, wavPath)], musescorePath=musescore_bin)
    enc = subprocess.run(
        [str(ffmpeg_bin), "-y", "-nostdin", "-v", "error", "-i", str(wavPath), "-c:a", "libopus", "-b:a", "128k", str(webmPath)],
        capture_output=True,
        check=False,
    )
    _require(enc.returncode == 0 and webmPath.exists(), "FFmpeg Opus encode failed for CLI hybrid test")

    cmd = [
        str(cli),
        "analyze-dna",
        str(xmlPath),
        "--audio",
        str(webmPath),
        "--preset",
        "chamber_strings",
        "--universe-db",
        str(dbPath),
        "--ffmpeg",
        str(ffmpeg_bin),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    _require(res.returncode == 0, f"CLI analyze-dna failed (rc={res.returncode}): {res.stderr}\n{res.stdout}")

    profile = SongDNAProfile.model_validate(json.loads(res.stdout))
    _require(profile.universeDigest == expectedDigest, "CLI analyze-dna universe_digest mismatch")
    _require(profile.totalBarsAnalyzed == 8, f"Expected 8 bars analyzed, got {profile.totalBarsAnalyzed}")
    _require(profile.isHybridStyle is True, f"CLI hybrid piece must report is_hybrid_style=True: {profile.composerAffinity}")
    _require(len(profile.styleTransitions) >= 1, f"CLI hybrid piece must report >= 1 style transition: {profile.styleTransitions}")
    print(
        f"\n[Part C Live CLI analyze-dna] hex={profile.songDnaHex} | hybrid={profile.isHybridStyle} | "
        f"bars={[b.dominantStyle for b in profile.barDna]} | exprs={profile.recommendedExpressions}"
    )
