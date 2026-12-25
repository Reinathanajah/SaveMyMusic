from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import logging
import math
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

import httpx
import librosa
import numpy as np

from engine.Config import CQTConfig
from engine.dna.CorpusCatalog import (
    BLIND_BENCHMARK_SPECS, DEFAULT_BLIND_BENCHMARK_DIR, DEFAULT_EXTERNAL_CORPUS_DIR,
    DEFAULT_SCALED_CORPUS_DIR, HOLD_OUT_PATTERNS, REAL_EXTERNAL_CORPUS_SPECS,
    SCALED_LIVE_AUDIO_MAP, DownloadedExternalItem, ExternalScoreSpec, _ASAP_RAW,
    _HTTP_HEADERS, _mapAsapComposerToStyle, _mapOpenscoreComposerToStyle,
    _matchScaledLiveAudio, _slugifyPieceId, isHeldOutPath,
)
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import CandidateNoteGraph
from engine.structure.BarGridSSOT import canonicalBarBoundsFromGraph

_LOGGER = logging.getLogger(__name__)


def _isHeldOutAny(*fields: str | None) -> bool:
    """Check raw and URL-decoded values against the blind-benchmark holdout firewall."""
    return any(f and (isHeldOutPath(f) or isHeldOutPath(unquote(f))) for f in fields)


def _writeJsonAtomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _extFromMedia(url: str, mime: str) -> str:
    urlPath = urlparse(url).path.lower()
    for token, ext in (("flac", ".flac"), ("wav", ".wav"), ("opus", ".opus"), ("mp4", ".m4a"), ("aac", ".m4a"), ("mpeg", ".mp3")):
        if token in mime or urlPath.endswith(ext):
            return ext
    return ".ogg"


def resolveWikimediaAudioUrl(wikiTitle: str, client: httpx.Client | None = None) -> tuple[str | None, str]:
    """Query Wikimedia Commons API for direct original audio URL and extension."""
    ownClient = client is None
    c = client or httpx.Client(timeout=30.0, follow_redirects=True, headers=_HTTP_HEADERS)
    try:
        resp = c.get(
            "https://commons.wikimedia.org/w/api.php",
            params={"action": "query", "titles": wikiTitle, "prop": "imageinfo", "iiprop": "url|size|mime", "redirects": 1, "format": "json"},
        )
        if resp.status_code != 200:
            return None, ".ogg"
        for page in resp.json().get("query", {}).get("pages", {}).values():
            infos = page.get("imageinfo")
            if infos and infos[0].get("url"):
                url = str(infos[0]["url"])
                return url, _extFromMedia(url, str(infos[0].get("mime", "")).lower())
        return None, ".ogg"
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        _LOGGER.warning("Wikimedia audio resolution failed for %s: %s", wikiTitle, exc)
        return None, ".ogg"
    finally:
        if ownClient:
            c.close()


def _isHtmlPayload(dst: Path, contentType: str, firstChunk: bytes) -> bool:
    if dst.suffix.lower() in (".html", ".htm"):
        return False
    if "text/html" in contentType.lower():
        return True
    head = firstChunk.lstrip()[:20].lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html")


def _streamToTempFile(resp: httpx.Response, dst: Path, tmp: Path, ctype: str, maxBytes: int) -> int:
    total, first = 0, True
    with tmp.open("wb") as fh:
        for chunk in resp.iter_bytes(chunk_size=65536):
            if first and chunk:
                first = False
                if _isHtmlPayload(dst, ctype, chunk):
                    return -1
            total += len(chunk)
            if total > maxBytes:
                return -1
            fh.write(chunk)
    return total


def _downloadFileCached(url: str, dst: Path, client: httpx.Client, maxBytes: int = 40_000_000) -> bool:
    if dst.exists() and dst.stat().st_size > 256:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        with client.stream("GET", url) as resp:
            ctype = str((getattr(resp, "headers", None) or {}).get("content-type", ""))
            if resp.status_code != 200 or _isHtmlPayload(dst, ctype, b""):
                return False
            total = _streamToTempFile(resp, dst, tmp, ctype, maxBytes)
            if total < 128:
                tmp.unlink(missing_ok=True)
                return False
            os.replace(tmp, dst)
            return True
    except (httpx.HTTPError, OSError, ValueError) as exc:
        tmp.unlink(missing_ok=True)
        _LOGGER.warning("External download failed for %s: %s", url, exc)
        return False


def _discoverOpenscoreMahlerMxl(folderApiUrl: str, client: httpx.Client) -> str | None:
    try:
        r = client.get(folderApiUrl)
        if r.status_code != 200:
            return None
        for entry in r.json():
            if not isinstance(entry, dict) or not str(entry.get("name", "")).lower().endswith(".mxl"):
                continue
            dlUrl = entry.get("download_url")
            if isinstance(dlUrl, str) and dlUrl.startswith(("http://", "https://")):
                return dlUrl
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        _LOGGER.warning("OpenScore Mahler MXL discovery failed for %s: %s", folderApiUrl, exc)
    return None


def _resolveLiveAudioForItem(
    spec: ExternalScoreSpec, styleDir: Path, downloadLiveAudio: bool, client: httpx.Client,
) -> Path | None:
    if not (downloadLiveAudio and spec.liveAudioWikiTitle) or _isHeldOutAny(spec.liveAudioWikiTitle):
        return None
    existing = sorted(p for p in styleDir.glob(f"{spec.pieceId}_live.*") if p.is_file() and not p.name.endswith(".part") and p.stat().st_size > 4096)
    if existing:
        return existing[0]
    aUrl, aExt = resolveWikimediaAudioUrl(spec.liveAudioWikiTitle, client=client)
    if aUrl:
        cand = styleDir / f"{spec.pieceId}_live{aExt}"
        if _downloadFileCached(aUrl, cand, client, maxBytes=35_000_000):
            return cand
    return None


def fetchRealExternalCorpus(
    corpusDir: str | Path = DEFAULT_EXTERNAL_CORPUS_DIR, piecesPerStyle: int = 4,
    downloadLiveAudio: bool = True, timeoutSec: float = 40.0,
) -> list[DownloadedExternalItem]:
    """Download and cache real open-source classical & modern scores + live recordings."""
    root = Path(corpusDir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    pickedCounts: dict[str, int] = {}
    downloaded: list[DownloadedExternalItem] = []

    with httpx.Client(timeout=timeoutSec, follow_redirects=True, headers=_HTTP_HEADERS) as client:
        for spec in REAL_EXTERNAL_CORPUS_SPECS:
            if _isHeldOutAny(spec.scoreUrl, spec.pieceId, spec.title, spec.composer, spec.liveAudioWikiTitle):
                continue
            curN = pickedCounts.get(spec.styleLabel, 0)
            if curN >= max(1, int(piecesPerStyle)):
                continue
            styleDir = root / spec.styleLabel
            scoreDst = styleDir / f"{spec.pieceId}{spec.scoreExt}"
            ok = _downloadFileCached(spec.scoreUrl, scoreDst, client)
            if not ok and spec.styleLabel == "mahler" and "/scores/" in spec.scoreUrl:
                folderPart = spec.scoreUrl.split("/scores/", 1)[-1].rsplit("/", 1)[0]
                alt = _discoverOpenscoreMahlerMxl(f"https://api.github.com/repos/OpenScore/Lieder/contents/scores/{folderPart}", client)
                if alt:
                    scoreDst = scoreDst.with_suffix(".mxl") if alt.lower().endswith(".mxl") else scoreDst
                    ok = _downloadFileCached(alt, scoreDst, client)
            if not ok:
                continue
            livePath = _resolveLiveAudioForItem(spec, styleDir, downloadLiveAudio, client)
            pickedCounts[spec.styleLabel] = curN + 1
            downloaded.append(DownloadedExternalItem(pieceId=spec.pieceId, styleLabel=spec.styleLabel, scorePath=scoreDst, liveAudioPath=livePath))

    if downloaded:
        _writeJsonAtomic(root / "external_corpus_manifest.json", [i.model_dump(mode="json") for i in downloaded])
    return downloaded


def _registerWikiAliases(data: dict, out: dict[str, tuple[str, str]]) -> None:
    aliasMap: dict[str, list[str]] = {}
    for key in ("normalized", "redirects"):
        for m in data.get(key, []):
            aliasMap.setdefault(m["to"], []).append(m["from"])
    for page in data.get("pages", {}).values():
        infos = page.get("imageinfo")
        if not infos or not infos[0].get("url"):
            continue
        tNorm, url = str(page.get("title", "")), str(infos[0]["url"])
        pair = (url, _extFromMedia(url, str(infos[0].get("mime", "")).lower()))
        out[tNorm] = pair
        for alias in aliasMap.get(tNorm, []):
            out[alias] = pair
            for orig in aliasMap.get(alias, []):
                out[orig] = pair


def _resolveWikimediaBatch(titles: list[str], client: httpx.Client) -> dict[str, tuple[str, str]]:
    """Resolve Wikimedia Commons file titles in batches of 25 API calls (with normalization & redirects)."""
    out: dict[str, tuple[str, str]] = {}
    unique = sorted({t for t in titles if t and not _isHeldOutAny(t)})
    for i in range(0, len(unique), 25):
        if i > 0:
            time.sleep(0.4)
        try:
            resp = client.get(
                "https://commons.wikimedia.org/w/api.php",
                params={"action": "query", "titles": "|".join(unique[i : i + 25]), "redirects": 1, "prop": "imageinfo", "iiprop": "url|size|mime", "format": "json"},
            )
            if resp.status_code == 200:
                _registerWikiAliases(resp.json().get("query", {}), out)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            _LOGGER.warning("Wikimedia batch resolution failed: %s", exc)
    return out


def _appendScaledSpec(
    specs: list[ExternalScoreSpec], seenIds: set[str], perStyle: dict[str, int], maxPerStyle: int,
    pieceId: str, styleLabel: str, composer: str, title: str, scoreUrl: str, scoreExt: str, matchKey: str,
) -> bool:
    wikiTitle = _matchScaledLiveAudio(matchKey)
    if _isHeldOutAny(scoreUrl, pieceId, title, composer, matchKey, wikiTitle):
        return False
    if pieceId in seenIds or perStyle.get(styleLabel, 0) >= maxPerStyle:
        return False
    seenIds.add(pieceId)
    perStyle[styleLabel] = perStyle.get(styleLabel, 0) + 1
    specs.append(ExternalScoreSpec(pieceId=pieceId, styleLabel=styleLabel, composer=composer, title=title, scoreUrl=scoreUrl, scoreExt=scoreExt, liveAudioWikiTitle=wikiTitle))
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


def _legacyTokensMatch(lst: str, pidLow: str) -> bool:
    """Exact work-ID or exact significant-token matching (prevents vacuous all([]) & op1->op10 leaks)."""
    if lst == pidLow:
        return True
    pidToks = {t for t in pidLow.split("_") if t}
    sigToks = [t for t in lst.split("_") if t and (len(t) >= 3 or any(ch.isdigit() for ch in t))]
    return bool(sigToks and pidToks) and all(t in pidToks for t in sigToks)


def _legacyLiveMatch(spec: ExternalScoreSpec, styleDir: Path, legacyCache: dict[str, Path]) -> Path | None:
    pidLow = spec.pieceId.lower()
    for lst, lfp in sorted(legacyCache.items()):
        if _isHeldOutAny(str(lfp), lst) or not _legacyTokensMatch(lst, pidLow):
            continue
        target = styleDir / f"{spec.pieceId}_live{lfp.suffix}"
        tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            styleDir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(lfp, tmp)
            os.replace(tmp, target)
            return target
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            _LOGGER.warning("Legacy live audio copy failed %s -> %s: %s", lfp, target, exc)
            return None
    return None


def _downloadWikiLive(spec: ExternalScoreSpec, styleDir: Path, wikiResolved: dict[str, tuple[str, str]], wClient: httpx.Client) -> Path | None:
    if spec.liveAudioWikiTitle not in wikiResolved or _isHeldOutAny(spec.liveAudioWikiTitle):
        return None
    aUrl, aExt = wikiResolved[spec.liveAudioWikiTitle]
    candDst = styleDir / f"{spec.pieceId}_live{aExt}"
    for attempt in range(3):
        time.sleep(2.0 * attempt if attempt > 0 else 0.45)
        if _downloadFileCached(aUrl, candDst, wClient, maxBytes=45_000_000):
            return candDst
    return None


def _resolveScaledLivePath(
    spec: ExternalScoreSpec, styleDir: Path, legacyCache: dict[str, Path],
    wikiResolved: dict[str, tuple[str, str]], wClient: httpx.Client,
) -> Path | None:
    existing = sorted(p for p in styleDir.glob(f"{spec.pieceId}_live.*") if p.is_file() and not p.name.endswith(".part") and p.stat().st_size > 4096)
    livePath = existing[0] if existing else _legacyLiveMatch(spec, styleDir, legacyCache)
    return livePath if livePath is not None else _downloadWikiLive(spec, styleDir, wikiResolved, wClient)


def _scanLegacyLiveCache() -> dict[str, Path]:
    cache: dict[str, Path] = {}
    if not DEFAULT_EXTERNAL_CORPUS_DIR.exists():
        return cache
    for lp in sorted(DEFAULT_EXTERNAL_CORPUS_DIR.rglob("*_live.*")):
        if not lp.is_file() or lp.name.endswith(".part") or lp.stat().st_size <= 4096 or _isHeldOutAny(str(lp), lp.stem):
            continue
        stemLow = lp.stem.lower()
        cache.setdefault(stemLow[:-5] if stemLow.endswith("_live") else stemLow, lp)
    return cache


def _downloadScaledLiveAudios(
    fetchedScores: list[tuple[ExternalScoreSpec, Path]], wikiResolved: dict[str, tuple[str, str]],
    downloadLiveAudio: bool, timeoutSec: float,
) -> list[DownloadedExternalItem]:
    legacyCache = _scanLegacyLiveCache()
    downloaded: list[DownloadedExternalItem] = []
    with httpx.Client(timeout=max(60.0, timeoutSec), follow_redirects=True, headers=_HTTP_HEADERS) as wClient:
        for spec, scoreDst in sorted(fetchedScores, key=lambda kv: (kv[0].styleLabel, kv[0].pieceId)):
            if _isHeldOutAny(spec.scoreUrl, spec.pieceId, spec.title, spec.composer, spec.liveAudioWikiTitle, str(scoreDst)):
                continue
            livePath = _resolveScaledLivePath(spec, scoreDst.parent, legacyCache, wikiResolved, wClient) if (downloadLiveAudio and spec.liveAudioWikiTitle) else None
            downloaded.append(DownloadedExternalItem(pieceId=spec.pieceId, styleLabel=spec.styleLabel, scorePath=scoreDst, liveAudioPath=livePath))
    downloaded.sort(key=lambda d: (d.styleLabel, d.pieceId))
    return downloaded


def _downloadScaledSpecsPool(
    specs: list[ExternalScoreSpec], root: Path, client: httpx.Client, maxPerStyle: int, maxWorkers: int,
) -> list[tuple[ExternalScoreSpec, Path]]:
    okPerStyle: dict[str, int] = {}
    quotaLock = threading.Lock()

    def _fetchOne(spec: ExternalScoreSpec) -> tuple[ExternalScoreSpec, Path] | None:
        with quotaLock:
            if okPerStyle.get(spec.styleLabel, 0) >= maxPerStyle:
                return None
        dst = (root / spec.styleLabel) / f"{spec.pieceId}{spec.scoreExt}"
        if not _downloadFileCached(spec.scoreUrl, dst, client):
            return None
        with quotaLock:
            if okPerStyle.get(spec.styleLabel, 0) >= maxPerStyle:
                return None
            okPerStyle[spec.styleLabel] = okPerStyle.get(spec.styleLabel, 0) + 1
        return (spec, dst)

    with ThreadPoolExecutor(max_workers=max(1, int(maxWorkers))) as pool:
        return [res for res in (f.result() for f in as_completed([pool.submit(_fetchOne, s) for s in specs])) if res is not None]


def fetchScaledExternalCorpus(
    corpusDir: str | Path = DEFAULT_SCALED_CORPUS_DIR, maxPerStyle: int = 75,
    downloadLiveAudio: bool = True, maxWorkers: int = 12, timeoutSec: float = 40.0,
) -> list[DownloadedExternalItem]:
    """Gate 6 Scaled Real Open-Source Corpus Fetcher (shared httpx.Client + post-download quota backfill)."""
    root = Path(corpusDir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    specs, seenIds, perStyleCand = [], set(), {}
    candCap = max(maxPerStyle * 2, maxPerStyle + 10)

    with httpx.Client(timeout=timeoutSec, follow_redirects=True, headers=_HTTP_HEADERS) as client:
        _collectAsapSpecs(client, specs, seenIds, perStyleCand, candCap)
        _collectStringQuartetSpecs(client, specs, seenIds, perStyleCand, candCap)
        _collectLiederSpecs(client, specs, seenIds, perStyleCand, candCap)
        wikiTitles = [s.liveAudioWikiTitle for s in specs if s.liveAudioWikiTitle] if downloadLiveAudio else []
        wikiResolved = _resolveWikimediaBatch(wikiTitles, client=client) if wikiTitles else {}
        fetched = _downloadScaledSpecsPool(specs, root, client, maxPerStyle, maxWorkers)

    downloaded = _downloadScaledLiveAudios(fetched, wikiResolved, downloadLiveAudio, timeoutSec)
    if downloaded:
        _writeJsonAtomic(root / "scaled_corpus_manifest.json", [i.model_dump(mode="json") for i in downloaded])
    return downloaded


def fetchBlindBenchmarkAssets(
    benchmarkKey: str, outDir: str | Path = DEFAULT_BLIND_BENCHMARK_DIR, timeoutSec: float = 60.0,
) -> tuple[Path, Path]:
    """Download a strictly held-out real benchmark pair into `data/blind_benchmarks/`."""
    if benchmarkKey not in BLIND_BENCHMARK_SPECS:
        raise ValueError(f"Unknown blind benchmark '{benchmarkKey}'. Valid: {sorted(BLIND_BENCHMARK_SPECS)}")
    spec = BLIND_BENCHMARK_SPECS[benchmarkKey]
    bdir = Path(outDir).resolve() / benchmarkKey
    bdir.mkdir(parents=True, exist_ok=True)
    scoreDst = bdir / f"hidden_ground_truth{spec['score_ext']}"
    existing = sorted(p for p in bdir.glob("live_recording.*") if p.is_file() and not p.name.endswith(".part") and p.stat().st_size > 8192)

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


def _normalizeChromaSafe(chroma: np.ndarray) -> np.ndarray:
    """Unit-normalize chroma columns, replacing silent zero columns with uniform unit vectors (0 cosine NaN)."""
    clean = np.nan_to_num(chroma.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(clean, axis=0, keepdims=True)
    silent = norms < 1e-6
    if np.any(silent):
        uniform = np.full((clean.shape[0], 1), 1.0 / math.sqrt(max(1, clean.shape[0])), dtype=np.float64)
        clean = np.where(silent, uniform, clean)
        norms = np.linalg.norm(clean, axis=0, keepdims=True)
    return (clean / np.maximum(norms, 1e-12)).astype(np.float32)


def _buildMonotonicWarpMap(refF: np.ndarray, liveF: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse duplicate DTW `refF` indices into (uniqueRef, firstLive, lastLive) so rubato bars are not clipped."""
    uniqRef, firstIdx = np.unique(refF, return_index=True)
    revIdx = len(refF) - 1 - np.unique(refF[::-1], return_index=True)[1]
    return uniqRef.astype(np.float64), liveF[firstIdx].astype(np.float64), liveF[revIdx].astype(np.float64)


def alignLiveAudioToScoreBarSpans(
    graph: CandidateNoteGraph, scoreRefPcm: np.ndarray, liveAudioPath: str | Path,
    sampleRate: int = 44100, ffmpegPath: Path | None = None, cqtCfg: CQTConfig | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, tuple[float, float]], int]:
    """Align a real live recording to a score's BarGridSSOT bars using NaN-safe Chroma-CQT DTW."""
    livePcm, sr = decodeAudio(liveAudioPath, sampleRate=sampleRate, ffmpegPath=ffmpegPath)
    if len(livePcm) < sr or len(scoreRefPcm) < sr:
        return {}, {}, sr
    maxLiveSec = max(60.0, graph.durationSec * 2.5 + 30.0)
    liveSub = livePcm[: int(round(min(len(livePcm) / float(sr), maxLiveSec) * sr))]
    hop = int(cqtCfg.hopLength) * 4 if cqtCfg is not None else 2048
    chRef = _normalizeChromaSafe(librosa.feature.chroma_cqt(y=scoreRefPcm.astype(np.float32), sr=sr, hop_length=hop))
    chLive = _normalizeChromaSafe(librosa.feature.chroma_cqt(y=liveSub.astype(np.float32), sr=sr, hop_length=hop))
    _, wp = librosa.sequence.dtw(X=chRef, Y=chLive, metric="cosine", subseq=(chRef.shape[1] <= chLive.shape[1]))
    wpAsc = wp[::-1]
    uniqRef, firstLive, lastLive = _buildMonotonicWarpMap(wpAsc[:, 0], wpAsc[:, 1])
    frameSec, nLive = hop / float(sr), len(liveSub)
    barSlices, barSpansSec = {}, {}
    for mNum, t0Bar, t1Bar in canonicalBarBoundsFromGraph(graph):
        refF0, refF1 = t0Bar / frameSec, t1Bar / frameSec
        if refF0 >= float(uniqRef[-1]) - 1e-6 or refF1 <= float(uniqRef[0]) + 1e-6:
            continue
        lf0 = int(round(float(np.interp(refF0, uniqRef, firstLive))))
        lf1 = int(round(float(np.interp(refF1, uniqRef, lastLive))))
        s0, s1 = max(0, min(nLive, lf0 * hop)), max(0, min(nLive, lf1 * hop))
        seg = liveSub[s0:s1]
        if len(seg) >= 1024:
            barSlices[mNum] = seg
            barSpansSec[mNum] = (round(s0 / float(sr), 4), round(s1 / float(sr), 4))
    return barSlices, barSpansSec, sr


def alignLiveAudioToScoreBars(
    graph: CandidateNoteGraph, scoreRefPcm: np.ndarray, liveAudioPath: str | Path,
    sampleRate: int = 44100, ffmpegPath: Path | None = None, cqtCfg: CQTConfig | None = None,
) -> dict[int, np.ndarray]:
    """Align a real live recording to a maestro score's bar grid using Chroma-CQT DTW."""
    barSlices, _, _ = alignLiveAudioToScoreBarSpans(graph, scoreRefPcm, liveAudioPath, sampleRate, ffmpegPath, cqtCfg)
    return barSlices


__all__ = [
    "BLIND_BENCHMARK_SPECS", "DEFAULT_BLIND_BENCHMARK_DIR", "DEFAULT_EXTERNAL_CORPUS_DIR",
    "DEFAULT_SCALED_CORPUS_DIR", "HOLD_OUT_PATTERNS", "REAL_EXTERNAL_CORPUS_SPECS",
    "SCALED_LIVE_AUDIO_MAP", "DownloadedExternalItem", "ExternalScoreSpec",
    "_resolveWikimediaBatch", "alignLiveAudioToScoreBarSpans", "alignLiveAudioToScoreBars",
    "fetchBlindBenchmarkAssets", "fetchRealExternalCorpus", "fetchScaledExternalCorpus",
    "isHeldOutPath", "resolveWikimediaAudioUrl",
]
