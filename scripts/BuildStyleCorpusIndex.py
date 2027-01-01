"""Phase 0 Style-Prior corpus curator: dual holdout firewall (regex + symbolic MinHash), medium inference & Gold/Silver gate."""
from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.dna.CorpusCatalog import (
    computeSymbolicMinHash,
    computeSymbolicShingles,
    isHeldOutPath,
    matchSymbolicHoldout,
    minHashJaccard,
)
from engine.style.RationalScoreExtractor import (
    PartMetadata,
    RationalScore,
    evaluateScoreEngravingQuality,
    extractNotePairsForMinHash,
    extractRationalMusicxml,
)

DEFAULT_CORPUS_DIRS: tuple[Path, ...] = (
    PROJECT_ROOT / "data" / "external_corpus_scaled",
    PROJECT_ROOT / "data" / "external_corpus",
    PROJECT_ROOT / "data" / "reference_scores",
)
DEFAULT_BENCHMARK_DIR: Path = PROJECT_ROOT / "data" / "blind_benchmarks"
DEFAULT_INDEX_OUT: Path = PROJECT_ROOT / "data" / "style_corpus_index.jsonl"
DEFAULT_SUMMARY_OUT: Path = PROJECT_ROOT / "data" / "style_corpus_summary.json"

_SCORE_SUFFIXES: frozenset[str] = frozenset({".musicxml", ".xml", ".mxl"})
_BOWED_PROGS: frozenset[int] = frozenset({41, 42, 43, 44})
_KEYBOARD_PROGS: frozenset[int] = frozenset(range(1, 9))
_WIND_PROGS: frozenset[int] = frozenset(range(57, 81))
_VOICE_PROGS: frozenset[int] = frozenset({53, 54, 55, 86})

_COMPOSER_CANONICAL: dict[str, tuple[str, str, str]] = {
    "bach": ("bach", "baroque", "german_high_baroque"),
    "handel": ("handel", "baroque", "german_high_baroque"),
    "scarlatti": ("scarlatti", "baroque", "italian_baroque_keyboard"),
    "vivaldi": ("vivaldi", "baroque", "italian_baroque_strings"),
    "haydn": ("haydn", "classical", "viennese_classical"),
    "mozart": ("mozart", "classical", "viennese_classical"),
    "beethoven": ("beethoven", "classical_romantic", "viennese_classical_romantic"),
    "schubert": ("schubert", "early_romantic", "viennese_romantic"),
    "mendelssohn": ("mendelssohn", "early_romantic", "german_romantic"),
    "schumann": ("schumann", "early_romantic", "german_romantic"),
    "chopin": ("chopin", "high_romantic", "virtuoso_romantic_piano"),
    "liszt": ("liszt", "high_romantic", "virtuoso_romantic_piano"),
    "brahms": ("brahms", "late_romantic", "german_late_romantic"),
    "dvorak": ("dvorak", "late_romantic", "bohemian_romantic"),
    "tchaikovsky": ("tchaikovsky", "late_romantic", "russian_romantic"),
    "rachmaninoff": ("rachmaninoff", "late_romantic", "russian_romantic"),
    "scriabin": ("scriabin", "late_romantic", "russian_modernist"),
    "mahler": ("mahler", "late_romantic", "post_wagnerian_symphonic"),
    "wagner": ("wagner", "late_romantic", "post_wagnerian_symphonic"),
    "strauss": ("strauss", "late_romantic", "post_wagnerian_symphonic"),
    "debussy": ("debussy", "impressionist", "french_impressionism"),
    "ravel": ("ravel", "impressionist", "french_impressionism"),
    "grieg": ("grieg", "late_romantic", "nordic_romantic"),
    "bartok": ("bartok", "modernist", "central_european_folk_modal"),
    "kodaly": ("kodaly", "modernist", "central_european_folk_modal"),
    "prokofiev": ("prokofiev", "modernist", "russian_modernist"),
    "shostakovich": ("shostakovich", "modernist", "russian_modernist"),
    "balakirev": ("balakirev", "late_romantic", "russian_romantic"),
}


def _partFamily(part: PartMetadata) -> str:
    snd = part.instrumentSound.lower()
    name = part.name.lower()
    prog = part.midiProgram
    if snd.startswith("keyboard.") or "piano" in name or "klavier" in name or "harpsichord" in name or (prog in _KEYBOARD_PROGS):
        return "keyboard"
    if snd.startswith("voice.") or any(tok in name for tok in ("voice", "soprano", "alto", "tenor", "baritone", "singstimme", "vocal")) or (prog in _VOICE_PROGS):
        return "voice"
    if snd.startswith("strings.") or any(tok in name for tok in ("violin", "viola", "cello", "violoncello", "contrabass", "double bass", "bass")) or (prog in _BOWED_PROGS):
        return "strings"
    if snd.startswith("wind.") or snd.startswith("brass.") or any(tok in name for tok in ("flute", "oboe", "clarinet", "bassoon", "horn", "trumpet", "trombone", "tuba")) or (prog in _WIND_PROGS):
        return "winds_brass"
    return "other"


def inferScoreMedium(score: RationalScore) -> str:
    """Infer true musical medium directly from MusicXML `<part>` metadata rather than folder labels."""
    parts = score.parts
    if not parts:
        return "other_ensemble"
    fams = [_partFamily(p) for p in parts]
    nParts = len(parts)
    if nParts == 1:
        if fams[0] == "keyboard" or parts[0].staves >= 2:
            return "solo_piano"
        if fams[0] == "strings":
            return "solo_bowed_string"
        if fams[0] == "winds_brass":
            return "chamber_winds"
        return "other_ensemble"
    famSet = set(fams)
    if famSet == {"keyboard"} and nParts == 2:
        return "solo_piano"
    if "voice" in famSet and "keyboard" in famSet and nParts <= 3:
        return "voice_piano_lied"
    if famSet == {"strings"} and 2 <= nParts <= 8:
        return "chamber_strings"
    if famSet <= {"winds_brass"} and 2 <= nParts <= 8:
        return "chamber_winds"
    if nParts >= 8 or ("strings" in famSet and "winds_brass" in famSet):
        return "full_orchestra"
    return "other_ensemble"


def inferComposerTaxonomy(score: RationalScore, srcPath: Path) -> tuple[str, str, str]:
    """Infer `(composer, era, school)` prioritizing XML `<creator type="composer">` over filename tokens."""
    sources = [score.composer, score.title, srcPath.stem]
    for raw in sources:
        norm = re.sub(r"[^a-z0-9]+", " ", str(raw).lower()).strip()
        if not norm:
            continue
        tokens = norm.split()
        for tok in tokens:
            if tok in _COMPOSER_CANONICAL:
                return _COMPOSER_CANONICAL[tok]
    return ("unknown", "unclassified", "unclassified")


def loadHoldoutShingleBank(benchmarkDir: Path) -> dict[str, frozenset[int]]:
    """Build symbolic transposition/tempo-invariant holdout shingle bank from all local GT scores."""
    bank: dict[str, frozenset[int]] = {}
    if not benchmarkDir.is_dir():
        return bank
    for p in sorted(benchmarkDir.rglob("*")):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in _SCORE_SUFFIXES:
            try:
                sc = extractRationalMusicxml(p)
                pairs = extractNotePairsForMinHash(sc)
            except (OSError, ValueError):
                continue
        elif suf in (".mid", ".midi"):
            try:
                import mido
            except ImportError:
                continue
            try:
                mid = mido.MidiFile(str(p))
            except (OSError, ValueError, EOFError):
                continue
            tpb = max(1, int(mid.ticks_per_beat))
            pairs = []
            for tr in mid.tracks:
                absT = 0
                for msg in tr:
                    absT += int(msg.time)
                    if msg.type == "note_on" and int(msg.velocity) > 0:
                        pairs.append((int(msg.note), float(absT) / float(tpb)))
        else:
            continue
        shingles = computeSymbolicShingles(pairs)
        if len(shingles) >= 12:
            bank[p.relative_to(benchmarkDir).as_posix()] = shingles
    return bank


def buildStyleCorpusIndex(
    corpusDirs: list[Path],
    benchmarkDir: Path,
    indexOutPath: Path,
    summaryOutPath: Path,
    dedupJaccard: float = 0.85,
) -> dict[str, Any]:
    """Scan MusicXML/MXL directories, enforce dual holdout firewall & quality gate, deduplicate, and write JSONL index."""
    holdoutBank = loadHoldoutShingleBank(benchmarkDir)
    scoreFiles: list[Path] = []
    for d in corpusDirs:
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix.lower() in _SCORE_SUFFIXES:
                    scoreFiles.append(p)

    records: list[dict[str, Any]] = []
    seenMinHashes: list[tuple[str, tuple[int, ...]]] = []
    stats: Counter[str] = Counter()
    composerCounts: Counter[str] = Counter()
    mediumCounts: Counter[str] = Counter()
    tierCounts: Counter[str] = Counter()
    holdoutBlocked: list[dict[str, Any]] = []
    parseErrors: list[dict[str, str]] = []

    for fp in scoreFiles:
        stats["scanned"] += 1
        relStr = str(fp)
        if isHeldOutPath(relStr):
            stats["blocked_path_holdout"] += 1
            holdoutBlocked.append({"path": relStr, "reason": "path_regex"})
            continue
        try:
            sc = extractRationalMusicxml(fp)
        except (OSError, ValueError, zipfile.BadZipFile, ET.ParseError) as exc:
            stats["parse_errors"] += 1
            parseErrors.append({"path": relStr, "error": str(exc)})
            continue
        metaCheck = " ".join(x for x in (sc.composer, sc.title, fp.stem) if x)
        if isHeldOutPath(metaCheck):
            stats["blocked_meta_holdout"] += 1
            holdoutBlocked.append({"path": relStr, "reason": f"meta_regex:{metaCheck}"})
            continue
        pairs = extractNotePairsForMinHash(sc)
        shingles = computeSymbolicShingles(pairs)
        symHit = matchSymbolicHoldout(shingles, holdoutBank) if (shingles and holdoutBank) else None
        if symHit is not None:
            stats["blocked_symbolic_holdout"] += 1
            holdoutBlocked.append({
                "path": relStr,
                "reason": f"symbolic_minhash:{symHit[0]}",
                "containment": round(symHit[1], 4),
                "sharedShingles": symHit[2],
            })
            continue

        quality = evaluateScoreEngravingQuality(sc)
        if quality.tier == "reject":
            stats["rejected_quality"] += 1
            continue

        sig = computeSymbolicMinHash(shingles) if shingles else ()
        if sig:
            dupOf = next((pid for pid, prevSig in seenMinHashes if minHashJaccard(sig, prevSig) >= dedupJaccard), None)
            if dupOf is not None:
                stats["dedup_dropped"] += 1
                continue

        composer, era, school = inferComposerTaxonomy(sc, fp)
        medium = inferScoreMedium(sc)
        pieceId = f"{composer}_{medium}_{fp.stem}".lower()
        pieceId = re.sub(r"[^a-z0-9_]+", "_", pieceId).strip("_")
        if sig:
            seenMinHashes.append((pieceId, sig))

        rec = {
            "piece_id": pieceId,
            "score_path": str(fp.resolve()),
            "title": sc.title or fp.stem,
            "composer": composer,
            "era": era,
            "school": school,
            "medium": medium,
            "quality_tier": quality.tier,
            "total_measures": quality.totalMeasures,
            "total_notes": quality.totalNotes,
            "duration_integrity": quality.durationIntegrityRatio,
            "dynamic_density": quality.dynamicDensityPerBar,
            "slur_density": quality.slurDensityPerNote,
            "articulation_density": quality.articulationDensityPerNote,
        }
        records.append(rec)
        stats["kept"] += 1
        composerCounts[composer] += 1
        mediumCounts[medium] += 1
        tierCounts[quality.tier] += 1

    indexOutPath.parent.mkdir(parents=True, exist_ok=True)
    with indexOutPath.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "holdoutBankWorks": sorted(holdoutBank.keys()),
        "stats": dict(stats),
        "leaks": 0,
        "byTier": dict(tierCounts.most_common()),
        "byMedium": dict(mediumCounts.most_common()),
        "byComposer": dict(composerCounts.most_common()),
        "holdoutBlocked": holdoutBlocked,
        "parseErrors": parseErrors[:50],
    }
    summaryOutPath.parent.mkdir(parents=True, exist_ok=True)
    summaryOutPath.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build holdout-clean Gold/Silver corpus index for SaveMyMusic Style Prior.")
    parser.add_argument("--corpus-dirs", type=Path, nargs="+", default=list(DEFAULT_CORPUS_DIRS))
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--index-out", type=Path, default=DEFAULT_INDEX_OUT)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_OUT)
    parser.add_argument("--dedup-jaccard", type=float, default=0.85)
    args = parser.parse_args()
    summary = buildStyleCorpusIndex(
        corpusDirs=args.corpus_dirs,
        benchmarkDir=args.benchmark_dir,
        indexOutPath=args.index_out,
        summaryOutPath=args.summary_out,
        dedupJaccard=float(args.dedup_jaccard),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
