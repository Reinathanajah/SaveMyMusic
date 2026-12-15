from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import logging
import math
import time
from pathlib import Path
from urllib.parse import quote

import httpx
import librosa
import numpy as np

_LOGGER = logging.getLogger(__name__)

from engine.Config import CQTConfig
from engine.dna.CorpusCatalog import (
    BLIND_BENCHMARK_SPECS,
    DEFAULT_BLIND_BENCHMARK_DIR,
    DEFAULT_EXTERNAL_CORPUS_DIR,
    DEFAULT_SCALED_CORPUS_DIR,
    HOLD_OUT_PATTERNS,
    REAL_EXTERNAL_CORPUS_SPECS,
    SCALED_LIVE_AUDIO_MAP,
    DownloadedExternalItem,
    ExternalScoreSpec,
    _ASAP_RAW,
    _HTTP_HEADERS,
    _mapAsapComposerToStyle,
    _mapOpenscoreComposerToStyle,
    _matchScaledLiveAudio,
    _slugifyPieceId,
    isHeldOutPath,
)
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import CandidateNoteGraph


def _extFromMedia(url: str, mime: str) -> str:
    if "flac" in mime or ".flac" in url.lower():
        return ".flac"
    if "mpeg" in mime or ".mp3" in url.lower():
        return ".mp3"
    return ".ogg"


def resolveWikimediaAudioUrl(wikiTitle: str, client: httpx.Client | None = None) -> tuple[str | None, str]:
    """Query Wikimedia Commons API for direct original audio URL and extension."""
    ownClient = client is None
    c = client or httpx.Client(timeout=30.0, follow_redirects=True, headers=_HTTP_HEADERS)
    try:
        resp = c.get(
            "https://commons.wikimedia.org/w/api.php",
            params={"action": "query", "titles": wikiTitle, "prop": "imageinfo", "iiprop": "url|size|mime", "format": "json"},
        )
        if resp.status_code != 200:
            return None, ".ogg"
        for page in resp.json().get("query", {}).get("pages", {}).values():
            infos = page.get("imageinfo")
            if infos and infos[0].get("url"):
                url = str(infos[0]["url"])
                return url, _extFromMedia(url, str(infos[0].get("mime", "")).lower())
        return None, ".ogg"
    finally:
        if ownClient:
            c.close()


def _downloadFileCached(url: str, dst: Path, client: httpx.Client, maxBytes: int = 40_000_000) -> bool:
    if dst.exists() and dst.stat().st_size > 256:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with client.stream("GET", url) as resp:
            if resp.status_code != 200:
                return False
            total, tmp = 0, dst.with_suffix(dst.suffix + ".part")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > maxBytes:
                        fh.close()
                        tmp.unlink(missing_ok=True)
                        return False
                    fh.write(chunk)
            if total < 128:
                tmp.unlink(missing_ok=True)
                return False
            tmp.replace(dst)
            return True
    except (httpx.HTTPError, OSError, ValueError) as exc:
        _LOGGER.warning("External download failed for %s: %s", url, exc)
        return False


def _discoverOpenscoreMahlerMxl(folderApiUrl: str, client: httpx.Client) -> str | None:
    try:
        r = client.get(folderApiUrl)
        if r.status_code != 200:
            return None
        for entry in r.json():
            if isinstance(entry, dict) and str(entry.get("name", "")).lower().endswith(".mxl"):
                return str(entry.get("download_url"))
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        _LOGGER.warning("OpenScore Mahler MXL discovery failed for %s: %s", folderApiUrl, exc)
        return None
    return None


def _resolveLiveAudioForItem(
    spec: ExternalScoreSpec,
    styleDir: Path,
    downloadLiveAudio: bool,
    client: httpx.Client,
) -> Path | None:
    if not (downloadLiveAudio and spec.liveAudioWikiTitle):
        return None
    existing = [p for p in styleDir.glob(f"{spec.pieceId}_live.*") if not p.name.endswith(".part") and p.stat().st_size > 4096]
    if existing:
        return existing[0]
    aUrl, aExt = resolveWikimediaAudioUrl(spec.liveAudioWikiTitle, client=client)
    if aUrl:
        cand = styleDir / f"{spec.pieceId}_live{aExt}"
        if _downloadFileCached(aUrl, cand, client, maxBytes=35_000_000):
            return cand
    return None


def fetchRealExternalCorpus(
    corpusDir: str | Path = DEFAULT_EXTERNAL_CORPUS_DIR,
    piecesPerStyle: int = 4,
    downloadLiveAudio: bool = True,
    timeoutSec: float = 40.0,
) -> list[DownloadedExternalItem]:
    """Download and cache real open-source classical & modern scores + live recordings."""
    root = Path(corpusDir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    pickedCounts: dict[str, int] = {}
    downloaded: list[DownloadedExternalItem] = []

    with httpx.Client(timeout=timeoutSec, follow_redirects=True, headers=_HTTP_HEADERS) as client:
        for spec in REAL_EXTERNAL_CORPUS_SPECS:
            if isHeldOutPath(spec.scoreUrl) or isHeldOutPath(spec.pieceId):
                continue
            curN = pickedCounts.get(spec.styleLabel, 0)
            if curN >= max(1, int(piecesPerStyle)):
                continue
            styleDir = root / spec.styleLabel
            scoreDst = styleDir / f"{spec.pieceId}{spec.scoreExt}"
            ok = _downloadFileCached(spec.scoreUrl, scoreDst, client)
            if not ok and spec.styleLabel == "mahler":
                folderPart = spec.scoreUrl.split("/scores/", 1)[-1].rsplit("/", 1)[0]
                alt = _discoverOpenscoreMahlerMxl(f"https://api.github.com/repos/OpenScore/Lieder/contents/scores/{folderPart}", client)
                ok = _downloadFileCached(alt, scoreDst, client) if alt else False
            if not ok:
                continue
            livePath = _resolveLiveAudioForItem(spec, styleDir, downloadLiveAudio, client)
            pickedCounts[spec.styleLabel] = curN + 1
            downloaded.append(DownloadedExternalItem(pieceId=spec.pieceId, styleLabel=spec.styleLabel, scorePath=scoreDst, liveAudioPath=livePath))

    (root / "external_corpus_manifest.json").write_text(json.dumps([i.model_dump(mode="json") for i in downloaded], indent=2), encoding="utf-8")
    return downloaded


def _resolveWikimediaBatch(titles: list[str], client: httpx.Client) -> dict[str, tuple[str, str]]:
    """Resolve Wikimedia Commons file titles in batches of 25 API calls."""
    out: dict[str, tuple[str, str]] = {}
    unique = sorted({t for t in titles if t})
    for i in range(0, len(unique), 25):
        if i > 0:
            time.sleep(0.4)
        try:
            resp = client.get(
                "https://commons.wikimedia.org/w/api.php",
                params={"action": "query", "titles": "|".join(unique[i : i + 25]), "prop": "imageinfo", "iiprop": "url|size|mime", "format": "json"},
            )
            if resp.status_code != 200:
                continue
            data = resp.json().get("query", {})
            normMap = {n["to"]: n["from"] for n in data.get("normalized", [])}
            for page in data.get("pages", {}).values():
                infos = page.get("imageinfo")
                if not infos or not infos[0].get("url"):
                    continue
                tNorm, url = str(page.get("title", "")), str(infos[0]["url"])
                pair = (url, _extFromMedia(url, str(infos[0].get("mime", "")).lower()))
                out[tNorm] = pair
                if tNorm in normMap:
                    out[normMap[tNorm]] = pair
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            _LOGGER.warning("Wikimedia batch resolution failed: %s", exc)
            continue
    return out


def _appendScaledSpec(
    specs: list[ExternalScoreSpec], seenIds: set[str], perStyle: dict[str, int], maxPerStyle: int,
    pieceId: str, styleLabel: str, composer: str, title: str, scoreUrl: str, scoreExt: str, matchKey: str,
) -> bool:
    if isHeldOutPath(scoreUrl) or isHeldOutPath(pieceId) or isHeldOutPath(title):
        return False
    if pieceId in seenIds or perStyle.get(styleLabel, 0) >= maxPerStyle:
        return False
    seenIds.add(pieceId)
    perStyle[styleLabel] = perStyle.get(styleLabel, 0) + 1
    specs.append(ExternalScoreSpec(pieceId=pieceId, styleLabel=styleLabel, composer=composer, title=title, scoreUrl=scoreUrl, scoreExt=scoreExt, liveAudioWikiTitle=_matchScaledLiveAudio(matchKey)))
    return True


def _collectAsapSpecs(client: httpx.Client, specs: list[ExternalScoreSpec], seen: set[str], perStyle: dict[str, int], cap: int) -> None:
    try:
        r = client.get(f"{_ASAP_RAW}/metadata.csv")
        if r.status_code != 200:
            return
        unique = {}
        for row in csv.DictReader(io.StringIO(r.text)):
            rel = (row.get("xml_score") or "").strip()
            if rel and rel not in unique:
                unique[rel] = ((row.get("composer") or rel.split("/")[0]).strip(), (row.get("title") or rel).strip())
        for rel, (comp, title) in sorted(unique.items(), key=lambda kv: (0 if _matchScaledLiveAudio(kv[0]) else 1, kv[0])):
            st = _mapAsapComposerToStyle(comp, rel)
            pid = _slugifyPieceId("asap_" + rel.replace("/xml_score.musicxml", ""))
            _appendScaledSpec(specs, seen, perStyle, cap, pid, st, comp, title, f"{_ASAP_RAW}/{quote(rel, safe='/')}", ".musicxml", rel)
    except (httpx.HTTPError, csv.Error, ValueError, KeyError) as exc:
        _LOGGER.warning("ASAP metadata catalog fetch failed: %s", exc)


def _collectStringQuartetSpecs(client: httpx.Client, specs: list[ExternalScoreSpec], seen: set[str], perStyle: dict[str, int], cap: int) -> None:
    try:
        branch, resp = "main", client.get("https://api.github.com/repos/OpenScore/StringQuartets/git/trees/main?recursive=1")
        if resp.status_code != 200:
            branch, resp = "master", client.get("https://api.github.com/repos/OpenScore/StringQuartets/git/trees/master?recursive=1")
        if resp.status_code != 200:
            return
        paths = sorted((str(t["path"]) for t in resp.json().get("tree", []) if str(t.get("path", "")).lower().endswith(".mxl")), key=lambda p: (0 if _matchScaledLiveAudio(p) else 1, p))
        for rel in paths:
            parts = rel.split("/")
            st = _mapOpenscoreComposerToStyle(parts[1]) if len(parts) >= 3 else None
            if st is None:
                continue
            pid = _slugifyPieceId("sq_" + "_".join(parts[1:-1]) + "_" + Path(rel).stem)
            _appendScaledSpec(specs, seen, perStyle, cap, pid, st, parts[1], "/".join(parts[1:-1]), f"https://raw.githubusercontent.com/OpenScore/StringQuartets/{branch}/{quote(rel, safe='/')}", ".mxl", rel)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        _LOGGER.warning("OpenScore StringQuartets catalog fetch failed: %s", exc)


def _liederPriority(p: str) -> tuple[int, int, str]:
    low = p.lower()
    hasLive = 0 if _matchScaledLiveAudio(p) else 1
    if "mahler" in low:
        return (hasLive, 0, p)
    if any(k in low for k in ("debussy", "fauré", "faure")):
        return (hasLive, 1, p)
    if "wolf" in low:
        return (hasLive, 2, p)
    return (hasLive, 3 if "brahms" in low else 4, p)


def _collectLiederSpecs(client: httpx.Client, specs: list[ExternalScoreSpec], seen: set[str], perStyle: dict[str, int], cap: int) -> None:
    try:
        resp = client.get("https://api.github.com/repos/OpenScore/Lieder/git/trees/main?recursive=1")
        if resp.status_code != 200:
            return
        paths = sorted((str(t["path"]) for t in resp.json().get("tree", []) if str(t.get("path", "")).lower().endswith(".mxl")), key=_liederPriority)
        compCnt: dict[str, int] = {}
        for rel in paths:
            parts = rel.split("/")
            st = _mapOpenscoreComposerToStyle(parts[1]) if len(parts) >= 3 else None
            if st is None:
                continue
            capC = 25 if any(k in parts[1].lower() for k in ("mahler", "debussy", "faur", "wolf", "brahms")) else 15
            if compCnt.get(parts[1], 0) >= capC:
                continue
            pid = _slugifyPieceId("lieder_" + "_".join(parts[1:-1]) + "_" + Path(rel).stem)
            if _appendScaledSpec(specs, seen, perStyle, cap, pid, st, parts[1], "/".join(parts[1:-1]), f"https://raw.githubusercontent.com/OpenScore/Lieder/main/{quote(rel, safe='/')}", ".mxl", rel):
                compCnt[parts[1]] = compCnt.get(parts[1], 0) + 1
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        _LOGGER.warning("OpenScore Lieder catalog fetch failed: %s", exc)


def _legacyLiveMatch(spec: ExternalScoreSpec, styleDir: Path, legacyCache: dict[str, Path]) -> Path | None:
    pidLow = spec.pieceId.lower()
    for lst, lfp in legacyCache.items():
        if lst in pidLow or all(tok in pidLow for tok in lst.split("_") if len(tok) >= 3):
            target = styleDir / f"{spec.pieceId}_live{lfp.suffix}"
            target.write_bytes(lfp.read_bytes())
            return target
    return None


def _downloadWikiLive(spec: ExternalScoreSpec, styleDir: Path, wikiResolved: dict[str, tuple[str, str]], wClient: httpx.Client) -> Path | None:
    if spec.liveAudioWikiTitle not in wikiResolved:
        return None
    aUrl, aExt = wikiResolved[spec.liveAudioWikiTitle]
    candDst = styleDir / f"{spec.pieceId}_live{aExt}"
    for attempt in range(3):
        time.sleep(2.0 * attempt if attempt > 0 else 0.45)
        if _downloadFileCached(aUrl, candDst, wClient, maxBytes=45_000_000):
            return candDst
    return None


def _resolveScaledLivePath(
    spec: ExternalScoreSpec,
    styleDir: Path,
    legacyCache: dict[str, Path],
    wikiResolved: dict[str, tuple[str, str]],
    wClient: httpx.Client,
) -> Path | None:
    existing = [p for p in styleDir.glob(f"{spec.pieceId}_live.*") if not p.name.endswith(".part") and p.stat().st_size > 4096]
    livePath = existing[0] if existing else _legacyLiveMatch(spec, styleDir, legacyCache)
    if livePath is None:
        livePath = _downloadWikiLive(spec, styleDir, wikiResolved, wClient)
    return livePath


def _downloadScaledLiveAudios(
    fetchedScores: list[tuple[ExternalScoreSpec, Path]],
    wikiResolved: dict[str, tuple[str, str]],
    downloadLiveAudio: bool,
    timeoutSec: float,
) -> list[DownloadedExternalItem]:
    legacyCache = {
        lp.stem.replace("_live", "").lower(): lp
        for lp in (DEFAULT_EXTERNAL_CORPUS_DIR.rglob("*_live.*") if DEFAULT_EXTERNAL_CORPUS_DIR.exists() else [])
        if lp.is_file() and not lp.name.endswith(".part") and lp.stat().st_size > 4096
    }
    downloaded: list[DownloadedExternalItem] = []
    with httpx.Client(timeout=max(60.0, timeoutSec), follow_redirects=True, headers=_HTTP_HEADERS) as wClient:
        for spec, scoreDst in sorted(fetchedScores, key=lambda kv: (kv[0].styleLabel, kv[0].pieceId)):
            livePath = None
            if downloadLiveAudio and spec.liveAudioWikiTitle:
                livePath = _resolveScaledLivePath(spec, scoreDst.parent, legacyCache, wikiResolved, wClient)
            downloaded.append(DownloadedExternalItem(pieceId=spec.pieceId, styleLabel=spec.styleLabel, scorePath=scoreDst, liveAudioPath=livePath))
    downloaded.sort(key=lambda d: (d.styleLabel, d.pieceId))
    return downloaded


def fetchScaledExternalCorpus(
    corpusDir: str | Path = DEFAULT_SCALED_CORPUS_DIR,
    maxPerStyle: int = 75,
    downloadLiveAudio: bool = True,
    maxWorkers: int = 12,
    timeoutSec: float = 40.0,
) -> list[DownloadedExternalItem]:
    """Gate 6 Scaled Real Open-Source Corpus Fetcher (ASAP + OpenScore StringQuartets + Lieder)."""
    root = Path(corpusDir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    specs: list[ExternalScoreSpec] = []
    seenIds: set[str] = set()
    perStyle: dict[str, int] = {}

    with httpx.Client(timeout=timeoutSec, follow_redirects=True, headers=_HTTP_HEADERS) as client:
        _collectAsapSpecs(client, specs, seenIds, perStyle, maxPerStyle)
        _collectStringQuartetSpecs(client, specs, seenIds, perStyle, maxPerStyle)
        _collectLiederSpecs(client, specs, seenIds, perStyle, maxPerStyle)
        wikiTitles = [s.liveAudioWikiTitle for s in specs if s.liveAudioWikiTitle] if downloadLiveAudio else []
        wikiResolved = _resolveWikimediaBatch(wikiTitles, client=client) if wikiTitles else {}

    def _fetchOne(spec: ExternalScoreSpec) -> tuple[ExternalScoreSpec, Path] | None:
        dst = (root / spec.styleLabel) / f"{spec.pieceId}{spec.scoreExt}"
        with httpx.Client(timeout=timeoutSec, follow_redirects=True, headers=_HTTP_HEADERS) as c:
            return (spec, dst) if _downloadFileCached(spec.scoreUrl, dst, c) else None

    with ThreadPoolExecutor(max_workers=max(1, int(maxWorkers))) as pool:
        fetched = [res for res in (f.result() for f in as_completed([pool.submit(_fetchOne, s) for s in specs])) if res is not None]

    downloaded = _downloadScaledLiveAudios(fetched, wikiResolved, downloadLiveAudio, timeoutSec)
    (root / "scaled_corpus_manifest.json").write_text(json.dumps([i.model_dump(mode="json") for i in downloaded], indent=2), encoding="utf-8")
    return downloaded


def fetchBlindBenchmarkAssets(
    benchmarkKey: str,
    outDir: str | Path = DEFAULT_BLIND_BENCHMARK_DIR,
    timeoutSec: float = 60.0,
) -> tuple[Path, Path]:
    """Download a strictly held-out real benchmark pair into `data/blind_benchmarks/`."""
    if benchmarkKey not in BLIND_BENCHMARK_SPECS:
        raise ValueError(f"Unknown blind benchmark '{benchmarkKey}'. Valid: {sorted(BLIND_BENCHMARK_SPECS)}")
    spec = BLIND_BENCHMARK_SPECS[benchmarkKey]
    bdir = Path(outDir).resolve() / benchmarkKey
    bdir.mkdir(parents=True, exist_ok=True)
    scoreDst = bdir / f"hidden_ground_truth{spec['score_ext']}"
    existing = [p for p in bdir.glob("live_recording.*") if not p.name.endswith(".part") and p.stat().st_size > 8192]

    with httpx.Client(timeout=timeoutSec, follow_redirects=True, headers=_HTTP_HEADERS) as client:
        if not _downloadFileCached(spec["score_url"], scoreDst, client):
            raise RuntimeError(f"Failed to download hidden ground-truth score for {benchmarkKey}")
        if existing:
            return scoreDst, existing[0]
        for wKey in ("wiki_audio_title", "wiki_audio_fallback"):
            wt = spec.get(wKey)
            if not wt:
                continue
            url, ext = resolveWikimediaAudioUrl(wt, client=client)
            cand = bdir / f"live_recording{ext}"
            if url and _downloadFileCached(url, cand, client, maxBytes=45_000_000):
                return scoreDst, cand
        raise RuntimeError(f"Failed to download real live concert recording for {benchmarkKey}")


def alignLiveAudioToScoreBarSpans(
    graph: CandidateNoteGraph,
    scoreRefPcm: np.ndarray,
    liveAudioPath: str | Path,
    sampleRate: int = 44100,
    ffmpegPath: Path | None = None,
    cqtCfg: CQTConfig | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, tuple[float, float]], int]:
    """Align a real live recording to a maestro score's bar grid using Chroma-CQT DTW, returning true timestamps."""
    _ = cqtCfg
    livePcm, sr = decodeAudio(liveAudioPath, sampleRate=sampleRate, ffmpegPath=ffmpegPath)
    if len(livePcm) < sr or len(scoreRefPcm) < sr:
        return {}, {}, sr
    liveSub = livePcm[: int(round(min(len(livePcm) / float(sr), max(25.0, graph.durationSec * 1.85 + 10.0)) * sr))]
    hop = 2048
    chRef = librosa.feature.chroma_cqt(y=scoreRefPcm.astype(np.float32), sr=sr, hop_length=hop)
    chLive = librosa.feature.chroma_cqt(y=liveSub.astype(np.float32), sr=sr, hop_length=hop)
    chRef /= np.linalg.norm(chRef, axis=0, keepdims=True) + 1e-6
    chLive /= np.linalg.norm(chLive, axis=0, keepdims=True) + 1e-6
    _, wp = librosa.sequence.dtw(X=chRef, Y=chLive, metric="cosine", subseq=True)
    wpAsc = wp[::-1]
    refF, liveF = wpAsc[:, 0], wpAsc[:, 1]
    barSec = graph.timeSigNum * (4.0 / graph.timeSigDen) * (60.0 / max(20.0, float(graph.tempoBpm)))
    frameSec = hop / float(sr)
    barSlices: dict[int, np.ndarray] = {}
    barSpansSec: dict[int, tuple[float, float]] = {}
    for bIdx in range(max(1, int(math.ceil(graph.durationSec / max(1e-4, barSec))))):
        lf0 = int(round(float(np.interp(int(round((bIdx * barSec) / frameSec)), refF, liveF))))
        lf1 = int(round(float(np.interp(int(round(((bIdx + 1) * barSec) / frameSec)), refF, liveF))))
        s0 = max(0, min(len(liveSub) - 1, lf0 * hop))
        s1 = max(s0 + 1024, min(len(liveSub), lf1 * hop))
        if s1 - s0 >= 1024:
            barSlices[bIdx + 1] = liveSub[s0:s1]
            barSpansSec[bIdx + 1] = (round(s0 / float(sr), 4), round(s1 / float(sr), 4))
    return barSlices, barSpansSec, sr


def alignLiveAudioToScoreBars(
    graph: CandidateNoteGraph,
    scoreRefPcm: np.ndarray,
    liveAudioPath: str | Path,
    sampleRate: int = 44100,
    ffmpegPath: Path | None = None,
    cqtCfg: CQTConfig | None = None,
) -> dict[int, np.ndarray]:
    """Align a real live recording to a maestro score's bar grid using Chroma-CQT DTW."""
    barSlices, _, _ = alignLiveAudioToScoreBarSpans(
        graph=graph, scoreRefPcm=scoreRefPcm, liveAudioPath=liveAudioPath,
        sampleRate=sampleRate, ffmpegPath=ffmpegPath, cqtCfg=cqtCfg,
    )
    return barSlices


__all__ = [
    "BLIND_BENCHMARK_SPECS",
    "DEFAULT_BLIND_BENCHMARK_DIR",
    "DEFAULT_EXTERNAL_CORPUS_DIR",
    "DEFAULT_SCALED_CORPUS_DIR",
    "HOLD_OUT_PATTERNS",
    "REAL_EXTERNAL_CORPUS_SPECS",
    "SCALED_LIVE_AUDIO_MAP",
    "DownloadedExternalItem",
    "ExternalScoreSpec",
    "_resolveWikimediaBatch",
    "alignLiveAudioToScoreBarSpans",
    "alignLiveAudioToScoreBars",
    "fetchBlindBenchmarkAssets",
    "fetchRealExternalCorpus",
    "fetchScaledExternalCorpus",
    "isHeldOutPath",
    "resolveWikimediaAudioUrl",
]
