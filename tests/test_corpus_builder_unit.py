"""FX160 unit tests for engine/dna/CorpusBuilder.py (Audit #122 F-01..F-08, H-01..H-04)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import engine.dna.CorpusBuilder as cb
from engine.Config import CQTConfig, loadPreset
from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
    LaplaceComplexShard,
)
from engine.Schema import CandidateNoteGraph, NoteEvent


def _makeSyntheticGraph(tempoBpm: float = 120.0, nNotes: int = 12) -> CandidateNoteGraph:
    notes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=60 + (i % 7),
            onsetSec=i * 0.25,
            offsetSec=i * 0.25 + 0.2,
            velocity=80,
        )
        for i in range(nNotes)
    ]
    return CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=tempoBpm,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=max(2.0, nNotes * 0.25 + 0.5),
        notes=notes,
    )


def _makeDummyNode(pid: str, style: str, mNum: int = 1) -> BarFootprintNode:
    return BarFootprintNode(
        pieceId=pid,
        styleLabel=style,
        measureNumber=mNum,
        instrumentId="piano_rh",
        startSec=0.0,
        endSec=2.0,
        noteCount=4,
        basis1=Basis1MelodicVector(),
        basis2=Basis2OrnamentVector(),
        basis3=Basis3SoundVector(),
        laplaceShard=LaplaceComplexShard(),
        bitstringU64=0x1234,
        mortonU24=1,
    )


def test_fx160_1_determinism_honest_codec_and_no_zero_node_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[FX160.1] compileScaledDnaUniverse Run#1 == Run#2 bit-identical, honest codecProfile, refuse 0-node overwrite."""
    preset = loadPreset("solo_piano")
    scoresDir = tmp_path / "custom_scores"
    bachDir = scoresDir / "bach"
    bachDir.mkdir(parents=True)
    scoreA = bachDir / "prelude_a.mid"
    scoreA.write_bytes(b"MThd" + b"\x00" * 64)
    liveA = bachDir / "prelude_a_live.wav"
    liveA.write_bytes(b"RIFF" + b"\x00" * 8192)
    scoreB = bachDir / "fugue_b.mid"
    scoreB.write_bytes(b"MThd" + b"\x00" * 64)

    gA = _makeSyntheticGraph(120.0, nNotes=12)
    gB = _makeSyntheticGraph(100.0, nNotes=12)
    codecCalls: list[tuple[str, str]] = []
    packLog: list[tuple[str, bool, int]] = []
    fetchCalled: list[bool] = []

    monkeypatch.setattr(cb, "fetchScaledExternalCorpus", lambda *_a, **_kw: fetchCalled.append(True))
    monkeypatch.setattr(cb, "parseExternalMidiToGraph", lambda fp, *_a, **_kw: gA if "prelude" in fp.name else gB)
    monkeypatch.setattr(cb, "writeMusicxmlScore", lambda **_kw: None)

    def _fakeMs4(jobs, **_kw):
        for _xp, wp in jobs:
            Path(wp).write_bytes(b"RIFF" + b"\x00" * 4096)

    def _fakeCodec(path, codecProfile, sampleRate, ffmpegPath=None):
        codecCalls.append((Path(path).name, str(codecProfile)))
        return np.ones(sampleRate * 3, dtype=np.float32) * 0.25, sampleRate

    def _fakeAlign(_g, _ref, _live, sr, *_a):
        return {1: np.ones(4096, dtype=np.float32)}, {1: (0.0, 1.0)}, sr

    def _fakePack(graph, _preset, audio, _sr, _store, _dk, _ccfg, pid, lbl, _inc, barSlices=None):
        hasAudio = audio is not None
        sliceLen = len(next(iter(barSlices.values()))) if barSlices else 0
        packLog.append((pid, hasAudio, sliceLen))
        u64 = (0xAAAA if hasAudio else 0x5555) ^ (sliceLen & 0xFFFF)
        return [_makeDummyNode(pid, lbl, 1).model_copy(update={"bitstringU64": u64})]

    monkeypatch.setattr(cb, "runMusescoreBatch", _fakeMs4)
    monkeypatch.setattr(cb, "applyForwardCodecFile", _fakeCodec)
    monkeypatch.setattr(cb, "decodeAudio", lambda p, sampleRate=44100, **_kw: (np.ones(sampleRate * 3, dtype=np.float32), sampleRate))
    monkeypatch.setattr(cb, "alignLiveAudioToScoreBarSpans", _fakeAlign)
    monkeypatch.setattr(cb, "packGraphToBarFootprints", _fakePack)

    db1 = tmp_path / "run1.smmdna"
    db2 = tmp_path / "run2.smmdna"
    m1, _ = cb.compileScaledDnaUniverse(
        preset, db1, maxPerStyle=5, barsPerPiece=16, codecProfile="youtube_opus128",
        scoresDir=scoresDir, autoFetchExternal=True,
    )
    run1Calls = list(packLog)
    packLog.clear()
    codecCalls.clear()

    m2, _ = cb.compileScaledDnaUniverse(
        preset, db2, maxPerStyle=5, barsPerPiece=16, codecProfile="youtube_opus128",
        scoresDir=scoresDir, autoFetchExternal=True,
    )
    run2Calls = list(packLog)

    # Custom scoresDir with real scores must NOT trigger fetchScaledExternalCorpus
    assert fetchCalled == [], "Custom scoresDir was hijacked by fetchScaledExternalCorpus!"
    # Run #1 == Run #2 bit-identical (same digest, same pack inputs, same audio/sliceLen!)
    assert m1.sha256Digest == m2.sha256Digest, f"Non-deterministic Run#1 vs Run#2: {run1Calls} vs {run2Calls}"
    assert run1Calls == run2Calls, f"Pack inputs differed Run#1 vs Run#2: {run1Calls} vs {run2Calls}"
    # Run #2 must also honor codecProfile on cached live audio (not bypass applyForwardCodecFile!)
    assert any(prof == "youtube_opus128" for _, prof in codecCalls), f"codecProfile bypassed on cached run: {codecCalls}"
    # No _dtw_bars.json polluted inside source scoresDir
    assert not list(scoresDir.rglob("*_dtw_bars.json")), "DTW cache polluted source scoresDir!"

    # Score-only compilation (0 audio pieces) must NOT stamp fake codecProfile='youtube_opus128'
    scoreOnlyDir = tmp_path / "score_only" / "bach"
    scoreOnlyDir.mkdir(parents=True)
    (scoreOnlyDir / "solo.mid").write_bytes(b"MThd" + b"\x00" * 64)
    mScoreOnly, _ = cb.compileScaledDnaUniverse(
        preset, tmp_path / "score_only.smmdna", maxPerStyle=5, barsPerPiece=16,
        codecProfile="youtube_opus128", scoresDir=tmp_path / "score_only", autoFetchExternal=False,
    )
    assert mScoreOnly.codecProfile == "none", f"Score-only manifest stamped fake codecProfile={mScoreOnly.codecProfile!r}"

    # _finalizeCompiledUniverse([]) MUST refuse to overwrite an existing .smmdna with 0 nodes
    origBytes = db1.read_bytes()
    with pytest.raises(RuntimeError):
        cb._finalizeCompiledUniverse([], db1, preset, "none")
    assert db1.read_bytes() == origBytes, "Existing .smmdna was overwritten on empty compiledPairs!"


def test_fx160_2_slice_bounds_dtw_cache_key_stem_hash_and_wp_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[FX160.2] Reject 0/1-sample slices, isolated keyed DTW cache, unique hash stems, & wp.exists() resilience."""
    ccfg = CQTConfig()
    liveWav = tmp_path / "piece_live.wav"
    liveWav.write_bytes(b"RIFF" + b"\x00" * 8192)
    cacheJson = tmp_path / "spans.json"
    cacheJson.write_text(json.dumps({"sr": 44100, "spans": {"1": [50.0, 52.0]}}), encoding="utf-8")

    # (a) len(livePcm) == 0 and len(livePcm) == 5000 with OOB span [50..52s] MUST NOT return 0/1-sample slices!
    monkeypatch.setattr(cb, "decodeAudio", lambda *_a, **_kw: (np.zeros(0, dtype=np.float32), 44100))
    assert cb._loadCachedLiveBarSlices(liveWav, cacheJson, ccfg, None) is None

    monkeypatch.setattr(cb, "decodeAudio", lambda *_a, **_kw: (np.ones(5000, dtype=np.float32), 44100))
    assert cb._loadCachedLiveBarSlices(liveWav, cacheJson, ccfg, None) is None

    # Valid span >= 1024 samples returns real slice
    cacheOk = tmp_path / "spans_ok.json"
    cacheOk.write_text(json.dumps({"sr": 44100, "spans": {"1": [0.0, 0.1]}}), encoding="utf-8")
    resOk = cb._loadCachedLiveBarSlices(liveWav, cacheOk, ccfg, None)
    assert resOk is not None and len(resOk[1]) >= 1024

    # (b) Corrupt DTW cache (> 16 bytes truncated JSON) must trigger re-render (NOT permanent lockout!)
    g = _makeSyntheticGraph(120.0, nNotes=12)
    cacheRoot = tmp_path / "dtw_cache"
    prep1, need1 = cb._prepareLiveSpecs(
        [("p1", "bach", g, liveWav)], maxBars=16, cacheDir=cacheRoot, presetName="solo_piano", sampleRate=44100,
    )
    cPath1 = prep1[0][4]
    assert cPath1.parent == cacheRoot and len(need1) == 1
    # Different maxBars / presetName MUST produce a different cache key (no cache poisoning!)
    prep2, _ = cb._prepareLiveSpecs(
        [("p1", "bach", g, liveWav)], maxBars=8, cacheDir=cacheRoot, presetName="chamber_strings", sampleRate=44100,
    )
    assert prep2[0][4] != cPath1, "DTW cache path ignored presetName/maxBars parameters!"
    # Write truncated >16B corrupt JSON -> must still be queued in needRender!
    cPath1.parent.mkdir(parents=True, exist_ok=True)
    cPath1.write_text('{"sr": 44100, "spans": {TRUNCATED', encoding="utf-8")
    _, needCorrupt = cb._prepareLiveSpecs(
        [("p1", "bach", g, liveWav)], maxBars=16, cacheDir=cacheRoot, presetName="solo_piano", sampleRate=44100,
    )
    assert len(needCorrupt) == 1, "Corrupt >16B DTW cache permanently blocked re-render!"

    # (c) 64-char collision protection: even with identical idx=0, distinct long pieceIds produce distinct stems <= 64 chars
    prefix = "chopin_000_" + "x" * 70
    sA = cb._safeIndexedStem(0, prefix + "_movement_1")
    sB = cb._safeIndexedStem(0, prefix + "_movement_2")
    assert sA != sB and len(sA) <= 64 and len(sB) <= 64 and sA.startswith("0000_")

    # (d) 1 failed MS4 render (missing wp) must NOT crash _renderAndPackPieces; remaining valid piece still packs!
    preset = loadPreset("solo_piano")
    monkeypatch.setattr(cb, "writeMusicxmlScore", lambda **_kw: None)

    def _partialMs4(jobs, **_kw):
        # Only create WAV for job #1, skip job #0 to simulate failed MS4 render
        Path(jobs[1][1]).write_bytes(b"RIFF" + b"\x00" * 4096)

    monkeypatch.setattr(cb, "runMusescoreBatch", _partialMs4)
    monkeypatch.setattr(cb, "decodeAudio", lambda *_a, **_kw: (np.ones(44100, dtype=np.float32), 44100))
    monkeypatch.setattr(
        cb, "packGraphToBarFootprints",
        lambda _g, _p, _a, _sr, _st, _dk, _c, pid, lbl, *_r: [_makeDummyNode(pid, lbl, 1)],
    )
    pairs, _ = cb._renderAndPackPieces(
        [("bad_piece", "bach", g, None), ("good_piece", "bach", g, None)],
        preset, "none", None, "mf", ccfg, None, None,
    )
    assert len(pairs) == 1 and pairs[0][0].pieceId == "good_piece"


def test_fx160_3_lossless_audio_priority_and_score_dedup(tmp_path: Path) -> None:
    """[FX160.3] _findPairedLiveAudio prioritizes lossless (.flac/.wav) + is_file() + case-insensitive; _scanRealScores dedups .mid/.musicxml."""
    score = tmp_path / "nocturne.musicxml"
    score.write_text("<score-partwise/>", encoding="utf-8")
    # Put a directory with .flac name (must be ignored by is_file()!) + generic .ogg + explicit _live.WAV
    (tmp_path / "nocturne_live.flac").mkdir()
    (tmp_path / "nocturne.ogg").write_bytes(b"\x00" * 8192)
    liveWav = tmp_path / "nocturne_live.WAV"
    liveWav.write_bytes(b"RIFF" + b"\x00" * 8192)
    found = cb._findPairedLiveAudio(score)
    assert found is not None and found.name.lower() == "nocturne_live.wav", f"Expected lossless WAV over .ogg, got {found}"

    # Supports .m4a and .opus when lossless is absent
    score2 = tmp_path / "etude.mid"
    score2.write_bytes(b"MThd" + b"\x00" * 64)
    liveM4a = tmp_path / "etude_live.m4a"
    liveM4a.write_bytes(b"\x00" * 8192)
    found2 = cb._findPairedLiveAudio(score2)
    assert found2 is not None and found2.name == "etude_live.m4a"

    # _scanRealScores deduplicates same-work .mid + .musicxml (keeps .musicxml over .mid)
    dedupDir = tmp_path / "dedup_corpus" / "chopin"
    dedupDir.mkdir(parents=True)
    (dedupDir / "ballade.musicxml").write_text("<score-partwise/>", encoding="utf-8")
    (dedupDir / "ballade.mid").write_bytes(b"MThd" + b"\x00" * 64)
    (dedupDir / "scherzo.mid").write_bytes(b"MThd" + b"\x00" * 64)
    scanned = cb._scanRealScores(tmp_path / "dedup_corpus")
    names = [p.name for p in scanned]
    assert names == ["ballade.musicxml", "scherzo.mid"], f"Expected deduped scores, got {names}"
