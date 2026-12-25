"""FX161 unit tests for engine/dna/ExternalFetcher.py (Audit #69 F-01..F-06, H-01..H-02) — 100% offline."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

import engine.dna.ExternalFetcher as ef
from engine.dna.CorpusCatalog import ExternalScoreSpec
from engine.Schema import CandidateNoteGraph, NoteEvent


def _makeGraph(durationSec: float = 10.0, tempoBpm: float = 120.0) -> CandidateNoteGraph:
    return CandidateNoteGraph(
        presetName="solo_piano",
        tempoBpm=tempoBpm,
        timeSigNum=4,
        timeSigDen=4,
        durationSec=durationSec,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.0, velocity=80)],
    )


def test_fx161_1_legacy_live_match_and_four_holdout_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[FX161.1] Close vacuous all([]) & op1->op10 substring leak, atomic copy, and 4 holdout entry points."""
    styleDir = tmp_path / "chopin"
    styleDir.mkdir()
    srcA = tmp_path / "op_1_no_2_live.ogg"
    srcA.write_bytes(b"OggS" + b"\x00" * 5000)
    srcB = tmp_path / "chopin_op1_live.ogg"
    srcB.write_bytes(b"OggS" + b"\x01" * 5000)
    srcC = tmp_path / "chopin_op10_no12_live.ogg"
    srcC.write_bytes(b"OggS" + b"\x02" * 5000)
    srcHeld = tmp_path / "chopin_winter_wind_op_25_11_live.ogg"
    srcHeld.write_bytes(b"OggS" + b"\x03" * 5000)

    legacyCache = {
        "op_1_no_2": srcA,
        "a_b": srcA,
        "chopin_op1": srcB,
        "chopin_op10_no12": srcC,
        "chopin_winter_wind_op_25_11": srcHeld,
    }
    # (a) Vacuous truth: short-token cache keys must NEVER match unrelated Mahler piece
    mahlerSpec = ExternalScoreSpec(
        pieceId="lieder_mahler_kindertotenlieder_1", styleLabel="mahler",
        composer="Mahler", title="Kindertotenlieder", scoreUrl="https://example.org/m.mxl", scoreExt=".mxl",
    )
    assert ef._legacyLiveMatch(mahlerSpec, styleDir, {"op_1_no_2": srcA, "a_b": srcA}) is None

    # (b) Substring leak: 'chopin_op1' must NOT match 'asap_chopin_etudes_op10_no12'
    op10Spec = ExternalScoreSpec(
        pieceId="asap_chopin_etudes_op10_no12", styleLabel="chopin",
        composer="Chopin", title="Etude Op. 10 No. 12", scoreUrl="https://example.org/e.musicxml", scoreExt=".musicxml",
    )
    assert ef._legacyLiveMatch(op10Spec, styleDir, {"chopin_op1": srcB}) is None
    # Exact token match 'chopin_op10_no12' DOES match and copies cleanly
    matched = ef._legacyLiveMatch(op10Spec, styleDir, legacyCache)
    assert matched is not None and matched.read_bytes() == srcC.read_bytes()

    # (c) 4 Holdout entry points:
    # Point 1: _appendScaledSpec rejects URL-encoded %20 holdout & holdout liveAudioWikiTitle
    specs: list[ExternalScoreSpec] = []
    seen: set[str] = set()
    perStyle: dict[str, int] = {}
    assert ef._appendScaledSpec(
        specs, seen, perStyle, 10,
        pieceId="asap_chopin_piece", styleLabel="chopin", composer="Chopin", title="Work",
        scoreUrl="https://example.org/Chopin/Winter%20Wind%20Op%2025%20No%2011/xml_score.musicxml",
        scoreExt=".musicxml", matchKey="chopin/etudes_op_25/11",
    ) is False
    # Holdout via liveAudioWikiTitle (even if scoreUrl/pieceId look innocent)
    monkeypatch.setattr(ef, "_matchScaledLiveAudio", lambda _k: "File:Chopin_Winter_Wind_Op25_11.ogg")
    assert ef._appendScaledSpec(
        specs, seen, perStyle, 10,
        pieceId="innocent_id", styleLabel="chopin", composer="Chopin", title="Innocent",
        scoreUrl="https://example.org/innocent.musicxml", scoreExt=".musicxml", matchKey="innocent",
    ) is False

    # Point 2: fetchRealExternalCorpus blocks held-out spec.title / liveAudioWikiTitle
    heldSpec = ExternalScoreSpec(
        pieceId="innocent_real_1", styleLabel="chopin", composer="Chopin",
        title="Etude Op. 25 No. 11 Winter Wind", scoreUrl="https://example.org/innocent.mxl", scoreExt=".mxl",
        liveAudioWikiTitle="File:Winter_Wind_Live.ogg",
    )
    monkeypatch.setattr(ef, "REAL_EXTERNAL_CORPUS_SPECS", [heldSpec])
    monkeypatch.setattr(ef, "_downloadFileCached", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Should never download held-out item!")))
    assert ef.fetchRealExternalCorpus(tmp_path / "real_out", piecesPerStyle=2) == []

    # Point 3 & 4: _downloadScaledLiveAudios skips held-out scores AND filters held-out files from legacyCache
    legacyDir = tmp_path / "legacy_ext" / "chopin"
    legacyDir.mkdir(parents=True)
    heldLive = legacyDir / "winter_wind_live.ogg"
    heldLive.write_bytes(b"OggS" + b"\x04" * 5000)
    monkeypatch.setattr(ef, "DEFAULT_EXTERNAL_CORPUS_DIR", tmp_path / "legacy_ext")
    resDl = ef._downloadScaledLiveAudios(
        [(heldSpec, tmp_path / "chopin" / "innocent_real_1.mxl")], {}, downloadLiveAudio=True, timeoutSec=5.0,
    )
    assert resDl == [], f"Held-out score leaked into _downloadScaledLiveAudios: {resDl}"


def test_fx161_2_dtw_eof_oob_cosine_nan_and_subseq_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[FX161.2] alignLiveAudioToScoreBarSpans handles EOF 1-sample, OOB timestamps, silent cosine NaN, & short audio."""
    sr = 22050
    liveWav = tmp_path / "live.wav"
    liveWav.write_bytes(b"RIFF" + b"\x00" * 4096)

    # (a) Score (6s) > live audio (3s) + silent frames (all-zero chroma) must NOT crash subseq=True or produce NaN!
    refPcm = np.zeros(sr * 6, dtype=np.float32)
    tRef = np.arange(sr * 2, dtype=np.float32) / sr
    refPcm[: sr * 2] = 0.5 * np.sin(2.0 * np.pi * 440.0 * tRef)  # middle/end is pure silence!
    livePcm = np.zeros(sr * 3, dtype=np.float32)
    livePcm[: sr * 2] = 0.5 * np.sin(2.0 * np.pi * 440.0 * tRef)
    monkeypatch.setattr(ef, "decodeAudio", lambda *_a, **_kw: (livePcm, sr))

    g = _makeGraph(durationSec=6.0, tempoBpm=120.0)
    slices, spans, outSr = ef.alignLiveAudioToScoreBarSpans(g, refPcm, liveWav, sampleRate=sr)
    assert outSr == sr and len(slices) >= 1
    maxLiveSec = round(len(livePcm) / float(sr), 4)
    for mNum, seg in slices.items():
        assert len(seg) >= 1024, f"Bar {mNum} returned degenerate {len(seg)}-sample slice!"
        t0, t1 = spans[mNum]
        assert 0.0 <= t0 < t1 <= maxLiveSec + 1e-4, f"Bar {mNum} OOB span {(t0, t1)} vs audio {maxLiveSec}s!"

    # (b) Force DTW warping path past EOF -> MUST NEVER emit 1-sample slice or OOB span!
    monkeypatch.setattr(ef.librosa.feature, "chroma_cqt", lambda y, sr, hop_length: np.ones((12, max(4, len(y) // hop_length)), dtype=np.float32))
    monkeypatch.setattr(
        ef.librosa.sequence, "dtw",
        lambda X, Y, metric, subseq: (np.zeros((2, 2)), np.array([[50, 999], [0, 999]], dtype=int)),
    )
    slicesEof, spansEof, _ = ef.alignLiveAudioToScoreBarSpans(g, refPcm, liveWav, sampleRate=sr)
    assert slicesEof == {} and spansEof == {}, f"EOF bug leaked slice/span: { {k: len(v) for k, v in slicesEof.items()} }, {spansEof}"


def test_fx161_3_mahler_none_atomic_part_wikimedia_error_client_reuse_and_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[FX161.3] Fix Mahler 'None' string, atomic .part cleanup + HTML reject, Wikimedia error catch, shared Client & post-OK quota."""
    # (a) _discoverOpenscoreMahlerMxl must return None (NOT string 'None'!) when download_url is None
    fakeClientMahler = SimpleNamespace(
        get=lambda _url: SimpleNamespace(status_code=200, json=lambda: [{"name": "dir.mxl", "download_url": None}])
    )
    assert ef._discoverOpenscoreMahlerMxl("https://api.github.com/fake", fakeClientMahler) is None  # type: ignore[arg-type]

    # (b) resolveWikimediaAudioUrl must catch httpx.HTTPError cleanly instead of crashing
    def _boomGet(*_a, **_kw):
        raise httpx.ConnectError("offline simulated")

    fakeBoomClient = SimpleNamespace(get=_boomGet)
    url, ext = ef.resolveWikimediaAudioUrl("File:Test.ogg", client=fakeBoomClient)  # type: ignore[arg-type]
    assert url is None and ext == ".ogg"

    # (c) _downloadFileCached: cleans up .part on mid-stream error AND rejects HTML soft-block cache poisoning
    dstErr = tmp_path / "broken.mxl"

    class _StreamErrClient:
        @contextmanager
        def stream(self, _m, _u):
            def _iter(chunk_size=65536):
                yield b"PK\x03\x04" + b"\x00" * 512
                raise httpx.ReadError("connection dropped")
            yield SimpleNamespace(status_code=200, headers={"content-type": "application/octet-stream"}, iter_bytes=_iter)

    assert ef._downloadFileCached("https://example.org/broken.mxl", dstErr, _StreamErrClient()) is False  # type: ignore[arg-type]
    assert not dstErr.exists()
    assert not list(tmp_path.glob("*.part")), f"Leaked .part files after stream error: {list(tmp_path.glob('*.part'))}"

    dstHtml = tmp_path / "poison.mxl"

    class _HtmlBlockClient:
        @contextmanager
        def stream(self, _m, _u):
            yield SimpleNamespace(
                status_code=200,
                headers={"content-type": "text/html; charset=utf-8"},
                iter_bytes=lambda chunk_size=65536: iter([b"<!DOCTYPE html><html><body>Rate Limited</body></html>" * 10]),
            )

    assert ef._downloadFileCached("https://example.org/poison.mxl", dstHtml, _HtmlBlockClient()) is False  # type: ignore[arg-type]
    assert not dstHtml.exists(), "HTML error page poisoned local score cache!"

    # (d) fetchScaledExternalCorpus: reuses shared httpx.Client (no per-task churn) AND enforces maxPerStyle AFTER download OK
    clientsCreated = 0

    class _CountingClient:
        def __init__(self, **_kw):
            nonlocal clientsCreated
            clientsCreated += 1

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(ef.httpx, "Client", _CountingClient)

    def _fakeCollectAsap(_c, specs, seen, perStyle, cap):
        # Provide 4 bach candidates where #0 and #1 fail download, #2 and #3 succeed -> with maxPerStyle=2 we MUST get 2!
        for i in range(4):
            ef._appendScaledSpec(
                specs, seen, perStyle, cap,
                pieceId=f"asap_bach_piece_{i}", styleLabel="bach", composer="Bach", title=f"Piece {i}",
                scoreUrl=f"https://example.org/bach_{i}.musicxml", scoreExt=".musicxml", matchKey=f"bach_{i}",
            )

    monkeypatch.setattr(ef, "_collectAsapSpecs", _fakeCollectAsap)
    monkeypatch.setattr(ef, "_collectStringQuartetSpecs", lambda *_a: None)
    monkeypatch.setattr(ef, "_collectLiederSpecs", lambda *_a: None)
    monkeypatch.setattr(ef, "_resolveWikimediaBatch", lambda *_a, **_kw: {})

    def _fakeDl(url, dst, _client, **_kw):
        if "bach_0" in url or "bach_1" in url:
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"<score-partwise/>" * 30)
        return True

    monkeypatch.setattr(ef, "_downloadFileCached", _fakeDl)
    monkeypatch.setattr(ef, "_downloadScaledLiveAudios", lambda fetched, *_a: [
        ef.DownloadedExternalItem(pieceId=s.pieceId, styleLabel=s.styleLabel, scorePath=p, liveAudioPath=None)
        for s, p in fetched
    ])

    items = ef.fetchScaledExternalCorpus(tmp_path / "scaled_out", maxPerStyle=2, downloadLiveAudio=False, maxWorkers=4)
    assert len(items) == 2, f"Expected backfill to 2 successful bach scores after 2 failed downloads, got {len(items)}"
    assert clientsCreated <= 2, f"httpx.Client churned per task! Created {clientsCreated} clients for 4 downloads"


def test_rf2b4_32_33_dtw_skips_beyond_aligned_tail_and_wikimedia_redirects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[RF2B4-32|33] Skip bars past aligned DTW reference span (no tail cloning) & pass redirects=1 to Wikimedia API."""
    sr = 22050
    liveWav = tmp_path / "live_tail.wav"
    liveWav.write_bytes(b"RIFF" + b"\x00" * 4096)
    refPcm = np.ones(sr * 10, dtype=np.float32) * 0.2
    livePcm = np.ones(sr * 10, dtype=np.float32) * 0.2
    monkeypatch.setattr(ef, "decodeAudio", lambda *_a, **_kw: (livePcm, sr))
    monkeypatch.setattr(ef.librosa.feature, "chroma_cqt", lambda y, sr, hop_length: np.ones((12, max(4, len(y) // hop_length)), dtype=np.float32))
    # DTW only covers ref frames 10..40 (~0.93s..3.72s at hop=2048, sr=22050) while score has 5 bars (0..10s)
    wpPath = np.array([[40, 40], [40, 30], [10, 10]], dtype=int)
    monkeypatch.setattr(ef.librosa.sequence, "dtw", lambda X, Y, metric, subseq: (np.zeros((2, 2)), wpPath))

    g = _makeGraph(durationSec=10.0, tempoBpm=120.0)
    slices, spans, _ = ef.alignLiveAudioToScoreBarSpans(g, refPcm, liveWav, sampleRate=sr)
    assert 3 not in slices and 4 not in slices and 5 not in slices, f"Cloned fermata tail onto bars past uniqRef[-1]: {spans}"

    seenParams: list[dict] = []

    class _FakeWikiClient:
        def get(self, _url, params=None):
            seenParams.append(dict(params or {}))
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"query": {"pages": {"1": {"imageinfo": [{"url": "https://upload.wikimedia.org/a.ogg", "mime": "audio/ogg"}]}}}},
            )

    url, ext = ef.resolveWikimediaAudioUrl("File:Redirect.ogg", client=_FakeWikiClient())  # type: ignore[arg-type]
    assert url == "https://upload.wikimedia.org/a.ogg" and ext == ".ogg"
    assert seenParams and seenParams[0].get("redirects") == 1, f"Missing redirects=1 in Wikimedia params: {seenParams}"

