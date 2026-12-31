"""Canonical benchmark holdout firewall SSOT (path normalization + SHA-256 verification)."""
from __future__ import annotations

import csv
import hashlib
import json
import re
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
    "kodaly", "phenicx", "bach10", "urmp_test", "urmp-test",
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
    re.compile(r"(?<![a-z0-9])chopin(?:\s+[a-z0-9]+){0,4}\s+(?:ballades?\s+(?:no\s+)?1|op(?:us)?\s+23)(?![0-9])"),
    re.compile(r"(?<![a-z0-9])mozart(?:\s+(?:piano|sonatas?|k|kv|no|op(?:us)?|alla|turca)){0,4}\s+(?:11\s+3|k\s*331)(?![0-9])"),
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
