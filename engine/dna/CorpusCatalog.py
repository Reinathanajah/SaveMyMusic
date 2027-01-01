"""Canonical benchmark holdout firewall SSOT (path normalization + SHA-256 verification)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import struct
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote

HOLD_OUT_PATTERNS: tuple[str, ...] = (
    "etudes_op_25/11", "etudes_op_25_11", "winter_wind", "winterwind",
    "op25_11", "op_25_11", "op_25_no_11", "mountain_king", "peer_gynt",
    "don_juan", "donjuan", "strauss_op_20", "strauss_op20",
    "bwv_1007", "bwv1007", "bwv_1011", "bwv1011", "bwv_1004", "bwv1004",
    "kodaly_op_8", "phenicx", "bach10", "urmp_test", "urmp-test",
    "musicnet_test", "musicnet-test", "maestro_v3_test", "maestro_test",
    "smd_holdout", "maps_holdout", "trios_holdout",
    "volodos", "yuja", "bumblebee", "bitmidi.com/uploads/75763",
    "bwv_866", "bwv866", "moonlight", "pour_le_piano",
    "turkish_march", "alla_turca", "k_331", "k331", "kissin",
)


def _normalizeHoldoutText(raw: str) -> str:
    decoded = str(raw)
    for _ in range(5):
        nxt = unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt
    folded = "".join(ch for ch in unicodedata.normalize("NFKD", decoded) if not unicodedata.combining(ch))
    split = re.sub(r"([a-z])([A-Z])", r"\1 \2", folded)
    split = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", split)
    split = re.sub(r"([a-zA-Z])([0-9])", r"\1 \2", split)
    split = re.sub(r"([0-9])([a-zA-Z])", r"\1 \2", split)
    return re.sub(r"[^a-z0-9]+", " ", split.lower()).strip()


def _compileHoldoutRegex(pattern: str) -> re.Pattern[str]:
    norm = _normalizeHoldoutText(pattern)
    tailBoundary = r"(?![0-9])" if norm and norm[-1].isdigit() else r"(?![a-z])"
    return re.compile(rf"(?<![a-z0-9]){re.escape(norm)}{tailBoundary}")


_EXTRA_HOLDOUT_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![a-z0-9])(?:etudes?|chopin)(?:\s+op(?:us)?)?\s+25(?:\s+no)?\s+11(?![0-9])"),
    re.compile(r"(?<![a-z0-9])op(?:us)?\s+25(?:\s+no)?\s+11(?![0-9])"),
    re.compile(r"(?<![a-z0-9])grieg(?:\s+[a-z0-9]+){0,4}\s+op(?:us)?\s+46(?:\s+no)?\s+(?:4|iv)(?![a-z0-9])"),
    re.compile(r"(?<![a-z0-9])bach\s+10(?![0-9])"),
    re.compile(r"(?<![a-z0-9])strauss(?:\s+[a-z0-9]+){0,4}\s+op(?:us)?\s+20(?![0-9])"),
    re.compile(r"(?<![a-z0-9])(?:urmp|music\s*net|maestro)(?:\s+[a-z0-9]+){0,6}\s+test(?![a-z])"),
    re.compile(
        r"(?<![a-z0-9])music\s*net(?:\s+[a-z0-9]+){0,4}\s+"
        r"(?:1759|1819|2106|2191|2298|2303|2382|2416|2556|2628)(?![0-9])"
    ),
    re.compile(
        r"(?<![a-z0-9])urmp(?:\s+[a-z0-9]+){0,4}\s+"
        r"(?:01\s+jupiter|02\s+sonata|12\s+spring|13\s+hark|24\s+pirates|25\s+pirates|31\s+elves|38\s+jerusalem|39\s+jerusalem)(?![a-z0-9])"
    ),
    re.compile(
        r"(?<![a-z0-9])bach(?:\s+[a-z0-9]+){0,4}\s+"
        r"(?:cello\s+suites?(?:\s+no)?\s+(?:1|5|i|v)|suites?(?:\s+no)?\s+(?:1|5|i|v)(?:\s+[a-z0-9]+){0,5}\s+cello)(?![a-z0-9])"
    ),
    re.compile(
        r"(?<![a-z0-9])bach(?:\s+[a-z0-9]+){0,5}\s+"
        r"(?:violin\s+partitas?(?:\s+no)?\s+(?:2|ii)|partitas?(?:\s+no)?\s+(?:2|ii)(?:\s+[a-z0-9]+){0,4}\s+(?:violin|chaconne))(?![a-z0-9])"
    ),
    re.compile(r"(?<![a-z0-9])beethoven(?:\s+[a-z0-9]+){0,6}\s+14\s+3(?![0-9])"),
    re.compile(r"(?<![a-z0-9])(?:beethoven(?:\s+[a-z0-9]+){0,4}\s+)?op(?:us)?\s+27(?:\s+no)?\s+2(?![0-9])"),
    re.compile(r"(?<![a-z0-9])(?:beethoven(?:\s+[a-z0-9]+){0,6}\s+)?mondschein(?![a-z])"),
    re.compile(r"(?<![a-z0-9])chopin(?:\s+[a-z0-9]+){0,4}\s+(?:ballades?\s+(?:no\s+)?1|op(?:us)?\s+23)(?![0-9])"),
    re.compile(r"(?<![a-z0-9])ballades?\s+(?:no\s*)?(?:1|i)(?:\s+in\s+g\s+minor)?\s+op(?:us)?\s*23(?![0-9])"),
    re.compile(r"(?<![a-z0-9])ballades?\s+(?:no\s*)?(?:1|i)\s+in\s+g\s+minor(?![a-z])"),
    re.compile(r"(?<![a-z0-9])mozart(?:\s+(?:piano|sonatas?|k|kv|no|op(?:us)?|alla|turca)){0,4}\s+(?:11\s+3|k\s*331)(?![0-9])"),
    re.compile(
        r"(?<![a-z0-9])kodaly(?:\s+[a-z0-9]+){0,6}\s+"
        r"(?:op(?:us)?\s*8|solo\s+cello|unaccompanied\s+cello|sonata\s+(?:for\s+)?solo\s+cello)(?![0-9])"
    ),
    re.compile(r"(?<![a-z0-9])(?:solo\s+cello\s+sonata|sonata\s+for\s+solo\s+cello)(?:\s+[a-z0-9]+){0,4}\s+kodaly(?![a-z])"),
    re.compile(r"(?<![a-z0-9])(?:hummelflug|vol\s+du\s+bourdon|flight\s+of\s+the\s+bumblebee)(?![a-z])"),
    re.compile(r"(?<![a-z0-9])rimsky(?:\s+korsakov)?(?:\s+[a-z0-9]+){0,5}\s+shmel(?![a-z])"),
    re.compile(
        r"(?<![a-z0-9])(?:bach(?:\s+[a-z0-9]+){0,4}\s+)?"
        r"(?:wtc|wohltemperierte|well\s+tempered)(?:\s+[a-z0-9]+){0,4}\s+"
        r"(?:1|i|book\s*1|book\s*i)\s+(?:no\s*)?21(?![0-9])"
    ),
    re.compile(r"(?<![a-z0-9])debussy(?:\s+[a-z0-9]+){0,5}\s+l\s*95(?![0-9])"),
    re.compile(r"(?<![a-z0-9])(?:strauss(?:\s+[a-z0-9]+){0,5}\s+)?tr\s*v\s*156(?![0-9])"),
)
_HOLD_OUT_NORM_REGEXES: tuple[re.Pattern[str], ...] = (
    *tuple(_compileHoldoutRegex(pat) for pat in HOLD_OUT_PATTERNS),
    *_EXTRA_HOLDOUT_REGEXES,
)


def isHeldOutPath(pathOrUrl: str) -> bool:
    norm = _normalizeHoldoutText(str(pathOrUrl))
    return any(rx.search(norm) for rx in _HOLD_OUT_NORM_REGEXES)


def _sha256File(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().lower()


def verifyDatasetHoldoutFirewall(
    datasetManifestPath: Path | str,
    holdoutHashes: Iterable[str] | dict[str, str] | None = None,
    holdoutAudioDirs: Sequence[Path] | None = None,
) -> dict[str, int]:
    mPath = Path(datasetManifestPath)
    if not mPath.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {mPath}")
    suf = mPath.suffix.lower()
    if suf == ".jsonl":
        records: list[dict[str, Any]] = []
        for ln in mPath.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                parsedRow = json.loads(ln)
                if isinstance(parsedRow, dict):
                    records.append(parsedRow)
    elif suf == ".csv":
        with mPath.open("r", encoding="utf-8", newline="") as fh:
            records = [dict(row) for row in csv.DictReader(fh)]
    else:
        raw = json.loads(mPath.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            rows = raw
        elif isinstance(raw, dict):
            rows = next((raw[k] for k in ("items", "entries", "records") if isinstance(raw.get(k), list)), [])
        else:
            rows = []
        records = [r for r in rows if isinstance(r, dict)]

    blocked: set[str] = set()
    if isinstance(holdoutHashes, dict):
        blocked.update(str(v).strip().lower() for v in holdoutHashes.values() if str(v).strip())
    elif holdoutHashes is not None:
        blocked.update(str(v).strip().lower() for v in holdoutHashes if str(v).strip())
    for d in holdoutAudioDirs or ():
        if Path(d).is_dir():
            for p in Path(d).rglob("*"):
                if p.is_file():
                    blocked.add(_sha256File(p))

    manifestKeys = (
        "work_key", "workKey", "piece_id", "pieceId", "id",
        "path", "audio_path", "midi_path", "midiPath", "label_path", "labelPath", "score_path",
        "title", "canonical_title", "composition", "composer", "canonical_composer", "work",
        "catalog_name", "dataset", "split", "url",
    )
    leaks: list[str] = []
    for idx, rec in enumerate(records):
        for kf in manifestKeys:
            val = rec.get(kf)
            if val and isHeldOutPath(str(val)):
                leaks.append(f"row[{idx}].{kf}={val!r}")
        compText = " ".join(
            str(rec.get(k) or "").strip()
            for k in ("composer", "canonical_composer", "composition", "title", "canonical_title", "work", "catalog_name")
            if str(rec.get(k) or "").strip()
        )
        if compText and isHeldOutPath(compText):
            leaks.append(f"row[{idx}].work_meta={compText!r}")
        splitText = " ".join(
            str(rec.get(k) or "").strip()
            for k in ("dataset", "split", "piece_id", "pieceId", "id")
            if str(rec.get(k) or "").strip()
        )
        if splitText and isHeldOutPath(splitText):
            leaks.append(f"row[{idx}].split_meta={splitText!r}")
        for hf in ("audio_sha256", "audioSha256", "sha256"):
            hv = str(rec.get(hf) or "").strip().lower()
            if hv and hv in blocked:
                leaks.append(f"row[{idx}].{hf}={hv[:12]}")
    if leaks:
        raise ValueError(f"Holdout firewall violation ({len(leaks)} leaks): " + "; ".join(leaks[:8]))
    return {"checked": len(records), "leaks": 0, "blockedHashesCount": len(blocked)}


def purgeHoldoutManifestEntries(
    datasetManifestPath: Path | str,
    removeReferencedFiles: bool = False,
) -> dict[str, Any]:
    """Remove any holdout-matching rows from a JSON list manifest (and optionally delete referenced local files)."""
    mPath = Path(datasetManifestPath)
    if not mPath.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {mPath}")
    raw = json.loads(mPath.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list manifest at {mPath}, got {type(raw).__name__}")
    kept: list[dict[str, Any]] = []
    removedIds: list[str] = []
    removedFiles: list[str] = []
    pathKeys = ("score_path", "scorePath", "audio_path", "audioPath", "live_audio_path", "midi_path", "perf_midi_path", "label_path")
    for row in raw:
        if not isinstance(row, dict):
            continue
        joined = " ".join(str(v) for v in row.values() if v)
        if isHeldOutPath(joined):
            removedIds.append(str(row.get("piece_id") or row.get("work_key") or row.get("id") or "unknown"))
            if removeReferencedFiles:
                for pk in pathKeys:
                    val = row.get(pk)
                    if val:
                        fp = Path(str(val))
                        if fp.is_file():
                            fp.unlink()
                            removedFiles.append(str(fp))
        else:
            kept.append(row)
    if removedIds:
        mPath.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    verifyRes = verifyDatasetHoldoutFirewall(mPath)
    return {
        "manifest": str(mPath),
        "kept": len(kept),
        "removed": len(removedIds),
        "removedIds": removedIds,
        "removedFilesCount": len(removedFiles),
        "verifiedLeaks": verifyRes["leaks"],
    }


_MERSENNE_P61: int = (1 << 61) - 1
_MINHASH_NUM_PERM: int = 64


def _buildMinHashParams(numPerm: int) -> tuple[tuple[int, int], ...]:
    params: list[tuple[int, int]] = []
    for k in range(numPerm):
        digest = hashlib.blake2b(f"smm-minhash-{k}".encode("ascii"), digest_size=16).digest()
        rawA, rawB = struct.unpack("<QQ", digest)
        a = (rawA % (_MERSENNE_P61 - 1)) + 1
        b = rawB % _MERSENNE_P61
        params.append((a, b))
    return tuple(params)


_DEFAULT_MINHASH_PARAMS: tuple[tuple[int, int], ...] = _buildMinHashParams(_MINHASH_NUM_PERM)


def _extractSkylineBassStreams(
    notePairs: Sequence[tuple[int, float]],
    chordTolQuarter: float = 0.02,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    ordered = sorted(
        ((int(p), float(t)) for p, t in notePairs if math.isfinite(float(t))),
        key=lambda x: (x[1], -x[0]),
    )
    if not ordered:
        return [], []
    skyline: list[tuple[int, float]] = []
    bassline: list[tuple[int, float]] = []
    idx = 0
    nLen = len(ordered)
    while idx < nLen:
        t0 = ordered[idx][1]
        hiP = ordered[idx][0]
        loP = hiP
        idx += 1
        while idx < nLen and (ordered[idx][1] - t0) <= chordTolQuarter:
            pCur = ordered[idx][0]
            if pCur > hiP:
                hiP = pCur
            if pCur < loP:
                loP = pCur
            idx += 1
        skyline.append((hiP, t0))
        bassline.append((loP, t0))
    return skyline, bassline


def _streamShingles(stream: list[tuple[int, float]], streamTag: int, ngramSize: int) -> set[int]:
    if len(stream) < ngramSize + 2:
        return set()
    steps: list[tuple[int, int]] = []
    for i in range(1, len(stream) - 1):
        ioiPrev = max(1e-4, stream[i][1] - stream[i - 1][1])
        ioiNext = max(1e-4, stream[i + 1][1] - stream[i][1])
        dp = max(-24, min(24, stream[i][0] - stream[i - 1][0]))
        rBin = max(-12, min(12, int(round(4.0 * math.log2(ioiNext / ioiPrev)))))
        steps.append((dp, rBin))
    if len(steps) < ngramSize:
        return set()
    out: set[int] = set()
    for i in range(len(steps) - ngramSize + 1):
        payload = bytearray([streamTag & 0xFF])
        for dp, rb in steps[i : i + ngramSize]:
            payload.append((dp + 32) & 0xFF)
            payload.append((rb + 32) & 0xFF)
        h = struct.unpack("<Q", hashlib.blake2b(payload, digest_size=8).digest())[0]
        out.add(h)
    return out


def computeSymbolicShingles(
    notePairs: Sequence[tuple[int, float]],
    ngramSize: int = 5,
    chordTolQuarter: float = 0.02,
) -> frozenset[int]:
    """Build transposition- and tempo-invariant `(dPitch, log2-IOI-ratio)` n-gram shingles for holdout & dedup matching."""
    if ngramSize < 3:
        raise ValueError(f"ngramSize must be >= 3, got {ngramSize!r}")
    skyline, bassline = _extractSkylineBassStreams(notePairs, chordTolQuarter=chordTolQuarter)
    shingles = _streamShingles(skyline, streamTag=1, ngramSize=ngramSize)
    if any(skyline[i][0] != bassline[i][0] for i in range(len(skyline))):
        shingles.update(_streamShingles(bassline, streamTag=2, ngramSize=ngramSize))
    return frozenset(shingles)


def computeSymbolicMinHash(shingles: Iterable[int], numPerm: int = _MINHASH_NUM_PERM) -> tuple[int, ...]:
    """Compute deterministic `numPerm`-hash MinHash signature over uint64 symbolic shingles."""
    if numPerm <= 0:
        raise ValueError(f"numPerm must be > 0, got {numPerm!r}")
    items = list(shingles)
    if not items:
        return tuple(_MERSENNE_P61 for _ in range(numPerm))
    params = _DEFAULT_MINHASH_PARAMS if numPerm == _MINHASH_NUM_PERM else _buildMinHashParams(numPerm)
    sig: list[int] = []
    for a, b in params:
        mVal = _MERSENNE_P61
        for x in items:
            hv = (a * (x % _MERSENNE_P61) + b) % _MERSENNE_P61
            if hv < mVal:
                mVal = hv
        sig.append(mVal)
    return tuple(sig)


def minHashJaccard(sigA: Sequence[int], sigB: Sequence[int]) -> float:
    if len(sigA) != len(sigB) or not sigA:
        raise ValueError(f"MinHash signatures must be non-empty and equal length, got {len(sigA)} vs {len(sigB)}")
    matches = sum(1 for a, b in zip(sigA, sigB) if a == b and a < _MERSENNE_P61)
    return float(matches) / float(len(sigA))


def symbolicShingleContainment(candShingles: frozenset[int], refShingles: frozenset[int]) -> tuple[float, int]:
    """Return `(containment, sharedCount)` using `|A ∩ B| / min(|A|, |B|)` so excerpts still match full holdouts."""
    if not candShingles or not refShingles:
        return 0.0, 0
    shared = len(candShingles & refShingles)
    denom = min(len(candShingles), len(refShingles))
    return float(shared) / float(denom), shared


def matchSymbolicHoldout(
    candShingles: frozenset[int],
    refShinglesByWork: dict[str, frozenset[int]],
    minContainment: float = 0.30,
    minShared: int = 12,
) -> tuple[str, float, int] | None:
    """Return strongest `(workKey, containment, sharedCount)` holdout collision, or `None` if clean."""
    best: tuple[str, float, int] | None = None
    for workKey, refSet in refShinglesByWork.items():
        cont, shared = symbolicShingleContainment(candShingles, refSet)
        if shared >= minShared and cont >= minContainment:
            if best is None or cont > best[1] or (cont == best[1] and shared > best[2]):
                best = (workKey, cont, shared)
    return best
