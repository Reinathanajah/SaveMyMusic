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

from engine.Config import DATA_DIR
from engine.Schema import CamelModel

DEFAULT_EXTERNAL_CORPUS_DIR = DATA_DIR / "external_corpus"
DEFAULT_SCALED_CORPUS_DIR = DATA_DIR / "external_corpus_scaled"
DEFAULT_BLIND_BENCHMARK_DIR = DATA_DIR / "blind_benchmarks"

HOLD_OUT_PATTERNS: tuple[str, ...] = (
    "etudes_op_25/11",
    "etudes_op_25_11",
    "winter_wind",
    "winterwind",
    "op25_11",
    "op_25_11",
    "op_25_no_11",
    "mountain_king",
    "peer_gynt",
    "don_juan",
    "donjuan",
    "strauss_op_20",
    "strauss_op20",
    "bwv_1007",
    "bwv1007",
    "bwv_1011",
    "bwv1011",
    "bwv_1004",
    "bwv1004",
    "kodaly",
    "phenicx",
    "bach10",
    "urmp_test",
    "urmp-test",
    "musicnet_test",
    "musicnet-test",
    "maestro_v3_test",
    "maestro_test",
    "smd_holdout",
    "maps_holdout",
    "trios_holdout",
    "volodos",
    "yuja",
    "bumblebee",
    "bitmidi.com/uploads/75763",
    "bwv_866",
    "bwv866",
    "moonlight",
    "pour_le_piano",
    "turkish_march",
    "alla_turca",
    "k_331",
    "k331",
    "kissin",
)

_HTTP_HEADERS = {"User-Agent": "SaveMyMusic-RealCorpusFetcher/1.0 (https://github.com/SaveMyMusic; academic-research)"}
_ASAP_RAW = "https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master"
_OPENSCORE_LIEDER_RAW = "https://raw.githubusercontent.com/OpenScore/Lieder/main/scores"


class ExternalScoreSpec(CamelModel):
    pieceId: str
    styleLabel: str
    composer: str
    title: str
    scoreUrl: str
    scoreExt: str
    liveAudioWikiTitle: str | None = None
    asapPerfMidiUrl: str | None = None


class DownloadedExternalItem(CamelModel):
    pieceId: str
    styleLabel: str
    scorePath: Path
    liveAudioPath: Path | None = None
    perfMidiPath: Path | None = None


REAL_EXTERNAL_CORPUS_SPECS: list[ExternalScoreSpec] = [
    ExternalScoreSpec(pieceId="bach_bwv_846_prelude", styleLabel="bach", composer="Bach", title="WTC Book 1 Prelude No. 1 in C major BWV 846", scoreUrl=f"{_ASAP_RAW}/Bach/Prelude/bwv_846/xml_score.musicxml", scoreExt=".musicxml", liveAudioWikiTitle="File:JS Bach - Well Tempered Clavier - Prelude in Fugue No.1 in C major.ogg"),
    ExternalScoreSpec(pieceId="bach_bwv_846_fugue", styleLabel="bach", composer="Bach", title="WTC Book 1 Fugue No. 1 in C major BWV 846", scoreUrl=f"{_ASAP_RAW}/Bach/Fugue/bwv_846/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="bach_bwv_865_prelude", styleLabel="bach", composer="Bach", title="WTC Book 1 Prelude No. 20 in A minor BWV 865", scoreUrl=f"{_ASAP_RAW}/Bach/Prelude/bwv_865/xml_score.musicxml", scoreExt=".musicxml", liveAudioWikiTitle="File:Kimiko Ishizaka - Bach - Well-Tempered Clavier, Book 1 - 39 Prelude No. 20 in A minor, BWV 865.ogg"),
    ExternalScoreSpec(pieceId="bach_bwv_848_fugue", styleLabel="bach", composer="Bach", title="WTC Book 1 Fugue No. 3 in C# major BWV 848", scoreUrl=f"{_ASAP_RAW}/Bach/Fugue/bwv_848/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="bach_bwv_854_fugue", styleLabel="bach", composer="Bach", title="WTC Book 1 Fugue No. 9 in E major BWV 854", scoreUrl=f"{_ASAP_RAW}/Bach/Fugue/bwv_854/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="bach_bwv_856_fugue", styleLabel="bach", composer="Bach", title="WTC Book 1 Fugue No. 11 in F major BWV 856", scoreUrl=f"{_ASAP_RAW}/Bach/Fugue/bwv_856/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="mozart_k332_2", styleLabel="mozart", composer="Mozart", title="Piano Sonata No. 12 in F major K.332 II. Adagio", scoreUrl=f"{_ASAP_RAW}/Mozart/Piano_Sonatas/12-2/xml_score.musicxml", scoreExt=".musicxml", liveAudioWikiTitle="File:Mozart - Piano Sonata No. 12 in F Major, K.332 - II. Adagio.ogg"),
    ExternalScoreSpec(pieceId="mozart_k332_1", styleLabel="mozart", composer="Mozart", title="Piano Sonata No. 12 in F major K.332 I. Allegro", scoreUrl=f"{_ASAP_RAW}/Mozart/Piano_Sonatas/12-1/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="mozart_k332_3", styleLabel="mozart", composer="Mozart", title="Piano Sonata No. 12 in F major K.332 III. Allegro assai", scoreUrl=f"{_ASAP_RAW}/Mozart/Piano_Sonatas/12-3/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="mozart_k310_1", styleLabel="mozart", composer="Mozart", title="Piano Sonata No. 8 in A minor K.310 I. Allegro maestoso", scoreUrl=f"{_ASAP_RAW}/Mozart/Piano_Sonatas/8-1/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="mozart_fantasie_475", styleLabel="mozart", composer="Mozart", title="Fantasie in C minor K.475", scoreUrl=f"{_ASAP_RAW}/Mozart/Fantasie_475/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="chopin_scherzo_20", styleLabel="chopin", composer="Chopin", title="Scherzo No. 1 in B minor Op. 20", scoreUrl=f"{_ASAP_RAW}/Chopin/Scherzos/20/xml_score.musicxml", scoreExt=".musicxml", liveAudioWikiTitle="File:Chopin Scherzo no. 1 in B minor, Op. 20, Alice Gi-Young Hwang.ogg"),
    ExternalScoreSpec(pieceId="chopin_scherzo_39", styleLabel="chopin", composer="Chopin", title="Scherzo No. 3 in C# minor Op. 39", scoreUrl=f"{_ASAP_RAW}/Chopin/Scherzos/39/xml_score.musicxml", scoreExt=".musicxml", liveAudioWikiTitle="File:Chopin - Scherzo No. 3.ogg"),
    ExternalScoreSpec(pieceId="chopin_etude_10_12", styleLabel="chopin", composer="Chopin", title="Etude Op. 10 No. 12 Revolutionary", scoreUrl=f"{_ASAP_RAW}/Chopin/Etudes_op_10/12/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="chopin_etude_25_1", styleLabel="chopin", composer="Chopin", title="Etude Op. 25 No. 1 Aeolian Harp", scoreUrl=f"{_ASAP_RAW}/Chopin/Etudes_op_25/1/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="chopin_etude_25_12", styleLabel="chopin", composer="Chopin", title="Etude Op. 25 No. 12 Ocean", scoreUrl=f"{_ASAP_RAW}/Chopin/Etudes_op_25/12/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="chopin_barcarolle", styleLabel="chopin", composer="Chopin", title="Barcarolle in F# major Op. 60", scoreUrl=f"{_ASAP_RAW}/Chopin/Barcarolle/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="liszt_sonata_b_minor", styleLabel="liszt", composer="Liszt", title="Piano Sonata in B minor S.178", scoreUrl=f"{_ASAP_RAW}/Liszt/Sonata/xml_score.musicxml", scoreExt=".musicxml", liveAudioWikiTitle="File:Liszt- sonata In B Minor (piano - Jorge Bolet - 1960).mp3"),
    ExternalScoreSpec(pieceId="liszt_la_campanella", styleLabel="liszt", composer="Liszt", title="Grandes Etudes de Paganini No. 3 La Campanella", scoreUrl=f"{_ASAP_RAW}/Liszt/Gran_Etudes_de_Paganini/2_La_campanella/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="liszt_hungarian_rhapsody_6", styleLabel="liszt", composer="Liszt", title="Hungarian Rhapsody No. 6 in Db major", scoreUrl=f"{_ASAP_RAW}/Liszt/Hungarian_Rhapsodies/6/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="liszt_concert_etude_s145_1", styleLabel="liszt", composer="Liszt", title="Concert Etude S.145 No. 1 Waldesrauschen", scoreUrl=f"{_ASAP_RAW}/Liszt/Concert_Etude_S145/1/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="liszt_ballade_2", styleLabel="liszt", composer="Liszt", title="Ballade No. 2 in B minor S.171", scoreUrl=f"{_ASAP_RAW}/Liszt/Ballade_2/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="mahler_kindertotenlieder_1", styleLabel="mahler", composer="Mahler", title="Kindertotenlieder No. 1 Nun will die Sonn so hell aufgehn", scoreUrl=f"{_OPENSCORE_LIEDER_RAW}/Mahler,_Gustav/Kindertotenlieder/1_Nun_will_die_Sonn%E2%80%99_so_hell_aufgeh%E2%80%99n/lc5054519.mxl", scoreExt=".mxl"),
    ExternalScoreSpec(pieceId="mahler_kindertotenlieder_2", styleLabel="mahler", composer="Mahler", title="Kindertotenlieder No. 2 Nun seh ich wohl", scoreUrl=f"{_OPENSCORE_LIEDER_RAW}/Mahler,_Gustav/Kindertotenlieder/2_Nun_seh%E2%80%99_ich_wohl,_warum_so_dunkle_Flammen/lc5054520.mxl", scoreExt=".mxl"),
    ExternalScoreSpec(pieceId="mahler_kindertotenlieder_3", styleLabel="mahler", composer="Mahler", title="Kindertotenlieder No. 3 Wenn dein Mutterlein", scoreUrl=f"{_OPENSCORE_LIEDER_RAW}/Mahler,_Gustav/Kindertotenlieder/3_Wenn_dein_M%C3%BCtterlein/lc5054521.mxl", scoreExt=".mxl"),
    ExternalScoreSpec(pieceId="mahler_kindertotenlieder_4", styleLabel="mahler", composer="Mahler", title="Kindertotenlieder No. 4 Oft denk ich", scoreUrl=f"{_OPENSCORE_LIEDER_RAW}/Mahler,_Gustav/Kindertotenlieder/4_Oft_denk%E2%80%99_ich,_sie_sind_nur_ausgegangen/lc5054522.mxl", scoreExt=".mxl"),
    ExternalScoreSpec(pieceId="mahler_kindertotenlieder_5", styleLabel="mahler", composer="Mahler", title="Kindertotenlieder No. 5 In diesem Wetter", scoreUrl=f"{_OPENSCORE_LIEDER_RAW}/Mahler,_Gustav/Kindertotenlieder/5_In_diesem_Wetter/lc5054523.mxl", scoreExt=".mxl"),
    ExternalScoreSpec(pieceId="debussy_reflets_dans_leau", styleLabel="extended_modern", composer="Debussy", title="Images Book 1 No. 1 Reflets dans l'eau", scoreUrl=f"{_ASAP_RAW}/Debussy/Images_Book_1/1_Reflets_dans_lEau/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="ravel_ondine", styleLabel="extended_modern", composer="Ravel", title="Gaspard de la Nuit No. 1 Ondine", scoreUrl=f"{_ASAP_RAW}/Ravel/Gaspard_de_la_Nuit/1_Ondine/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="ravel_alborada", styleLabel="extended_modern", composer="Ravel", title="Miroirs No. 4 Alborada del gracioso", scoreUrl=f"{_ASAP_RAW}/Ravel/Miroirs/4_Alborada_del_gracioso/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="scriabin_sonata_5", styleLabel="extended_modern", composer="Scriabin", title="Piano Sonata No. 5 Op. 53", scoreUrl=f"{_ASAP_RAW}/Scriabin/Sonatas/5/xml_score.musicxml", scoreExt=".musicxml"),
    ExternalScoreSpec(pieceId="prokofiev_toccata", styleLabel="extended_modern", composer="Prokofiev", title="Toccata in D minor Op. 11", scoreUrl=f"{_ASAP_RAW}/Prokofiev/Toccata/xml_score.musicxml", scoreExt=".musicxml"),
]

BLIND_BENCHMARK_SPECS: dict[str, dict[str, str]] = {
    "chopin_winter_wind": {
        "title": "Chopin Etude Op. 25 No. 11 in A minor (Winter Wind)",
        "preset": "solo_piano",
        "expected_style": "chopin",
        "score_url": f"{_ASAP_RAW}/Chopin/Etudes_op_25/11/xml_score.musicxml",
        "score_ext": ".musicxml",
        "wiki_audio_title": "File:Chopin - 12 Études, Op. 25 - No. 11 in A minor 'Winter Wind' (Edward Neeman).flac",
        "wiki_audio_fallback": "File:Frederic Chopin - Opus 25 - Twelve Grand Etudes - a minor (2).ogg",
    },
    "grieg_mountain_king": {
        "title": "Edvard Grieg Peer Gynt Suite No. 1 Op. 46 IV. In the Hall of the Mountain King",
        "preset": "full_orchestra",
        "expected_style": "mahler",
        "score_url": "https://bitmidi.com/uploads/75763.mid",
        "score_ext": ".mid",
        "wiki_audio_title": "File:Musopen - In the Hall Of The Mountain King.ogg",
        "wiki_audio_fallback": "File:Grieg - Peer Gynt Suite No. 1, Op. 46 - IV. In the Hall of the Mountain King (Musopen Symphony).flac",
    },
}

SCALED_LIVE_AUDIO_MAP: dict[str, str] = {
    "bach/prelude/bwv_846": "File:JS Bach - Well Tempered Clavier - Prelude in Fugue No.1 in C major.ogg",
    "bach/prelude/bwv_847": "File:Kimiko Ishizaka - Bach - Well-Tempered Clavier, Book 1 - 03 Prelude No. 2 in C minor, BWV 847.ogg",
    "bach/fugue/bwv_847": "File:Kimiko Ishizaka - Bach - Well-Tempered Clavier, Book 1 - 04 Fugue No. 2 in C minor, BWV 847.ogg",
    "bach/fugue/bwv_856": "File:Kimiko Ishizaka - Bach - Well-Tempered Clavier, Book 1 - 22 Fugue No. 11 in F major, BWV 856.ogg",
    "bach/fugue/bwv_861": "File:Kimiko Ishizaka - Bach - Well-Tempered Clavier, Book 1 - 32 Fugue No. 16 in G minor, BWV 861.ogg",
    "bach/prelude/bwv_864": "File:Kimiko Ishizaka - Bach - Well-Tempered Clavier, Book 1 - 37 Prelude No. 19 in A major, BWV 864.ogg",
    "bach/prelude/bwv_865": "File:Kimiko Ishizaka - Bach - Well-Tempered Clavier, Book 1 - 39 Prelude No. 20 in A minor, BWV 865.ogg",
    "bach/prelude/bwv_868": "File:Kimiko Ishizaka - Bach - Well-Tempered Clavier, Book 1 - 45 Prelude No. 23 in B major, BWV 868.ogg",
    "bach/fugue/bwv_868": "File:Kimiko Ishizaka - Bach - Well-Tempered Clavier, Book 1 - 46 Fugue No. 23 in B major, BWV 868.ogg",
    "mozart/piano_sonatas/12-1": "File:Mozart - Piano Sonata No. 12 in F major - I. Allegro.ogg",
    "mozart/piano_sonatas/12-2": "File:Mozart - Piano Sonata No. 12 in F Major, K.332 - II. Adagio.ogg",
    "mozart/piano_sonatas/11-1": "File:Mozart - Piano Sonata No. 11 in A major - I. Andante grazioso.ogg",
    "mozart/piano_sonatas/8-2": "File:Mozart Piano Sonata Amin2.ogg",
    "mozart/piano_sonatas/8-3": "File:Mozart Piano Sonata Amin3.ogg",
    "k465/1": "File:Mozart - String Quartet No. 19 in C major, K465 'Dissonance' - I. Adagio - Allegro (Musopen String Quartet).flac",
    "chopin/scherzos/20": "File:Chopin Scherzo no. 1 in B minor, Op. 20, Alice Gi-Young Hwang.ogg",
    "chopin/scherzos/39": "File:Chopin - Scherzo No. 3.ogg",
    "chopin/ballades/2": "File:Chopin - Ballade No. 2 in F major, Op. 38 (Frank Levy).flac",
    "chopin/ballades/3": "File:Chopin - Ballade No. 3 in A-flat major, Op. 47 (Frank Levy).flac",
    "chopin/ballades/4": "File:Chopin - Ballade No. 4 in F minor, Op. 52 (Frank Levy).flac",
    "chopin/etudes_op_10/5": "File:Chopin - 12 Études, Op. 10 - No. 5 in G-Flat major 'Black Keys' (Edward Neeman).flac",
    "chopin/etudes_op_10/12": "File:Chopin Etude Op.10 No.12 Revolutionary - JMC, Han (Modern Piano Harmony).ogg",
    "chopin/etudes_op_25/12": "File:Chopin - 12 Études, Op. 25 - No. 12 in C minor 'Ocean' (Edward Neeman).flac",
    "liszt/sonata": "File:Liszt- sonata In B Minor (piano - Jorge Bolet - 1960).mp3",
    "liszt/gran_etudes_de_paganini/2_la_campanella": "File:Liszt-La Campanella-Greiss.ogg",
    "mahler,_gustav/kindertotenlieder/1_": "File:Mahler - Kindertotenlieder, I (Anderson, Monteux, 1950).ogg",
    "mahler,_gustav/kindertotenlieder/3_": "File:Mahler - Kindertotenlieder, III (Fischer-Dieskau, Kempe, 1955).ogg",
    "mahler,_gustav/kindertotenlieder/4_": "File:Mahler - Kindertotenlieder, IV (Fischer-Dieskau, Kempe, 1955).ogg",
    "op.96/1": "File:Dvořák - String Quartet No. 12 in F major, Op. 96 'American' - I. Allegro ma non troppo (Musopen String Quartet).flac",
    "op.96/2": "File:Dvořák - String Quartet No. 12 in F major, Op. 96 'American' - II. Lento (Musopen String Quartet).flac",
    "op.96/3": "File:Dvořák - String Quartet No. 12 in F major, Op. 96 'American' - III. Molto vivace (Musopen String Quartet).flac",
    "debussy/images_book_1/1_reflets": "File:Debussy , Reflets dans l'eau.ogg",
    "ravel/miroirs/4_alborada": "File:Maurice Ravel - Miroirs - 4. Alborada del gracioso.flac",
    "prokofiev/toccata": "File:Serge Prokofiev - Toccata, op. 11 (Martha Argerich, 1962).flac",
}


def _foldAccents(raw: str) -> str:
    decomposed = unicodedata.normalize("NFKD", raw)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalizeHoldoutText(raw: str) -> str:
    """Iteratively URL-unquote (max 5 passes), NFKD-fold, split CamelCase & letter-digit boundaries, and normalize spaces."""
    decoded = str(raw)
    for _ in range(5):
        nxt = unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt
    folded = _foldAccents(decoded)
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
    re.compile(r"(?<![a-z0-9])(?:urmp|music\s*net|maestro)(?:\s+v\s*3)?\s+test(?![a-z])"),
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


def _filterDictRows(items: Any) -> list[dict[str, Any]]:
    return [r for r in items if isinstance(r, dict)]


def _loadManifestRecords(manifestPath: Path) -> list[dict[str, Any]]:
    suf = manifestPath.suffix.lower()
    if suf == ".jsonl":
        lines = manifestPath.read_text(encoding="utf-8").splitlines()
        return _filterDictRows(json.loads(ln) for ln in lines if ln.strip())
    if suf == ".csv":
        with manifestPath.open("r", encoding="utf-8", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh)]
    raw = json.loads(manifestPath.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return _filterDictRows(raw)
    if isinstance(raw, dict):
        for key in ("items", "entries", "records"):
            if isinstance(raw.get(key), list):
                return _filterDictRows(raw[key])
    raise ValueError(f"Unsupported dataset manifest structure in {manifestPath}")


def _collectBlockedHashes(
    holdoutHashes: Iterable[str] | dict[str, str] | None,
    holdoutAudioDirs: Sequence[Path] | None,
) -> set[str]:
    blocked: set[str] = set()
    if isinstance(holdoutHashes, dict):
        blocked.update(str(v).strip().lower() for v in holdoutHashes.values() if str(v).strip())
    elif holdoutHashes is not None:
        blocked.update(str(v).strip().lower() for v in holdoutHashes if str(v).strip())
    for d in holdoutAudioDirs or ():
        root = Path(d)
        if root.is_dir():
            for p in root.rglob("*"):
                if p.is_file():
                    blocked.add(_sha256File(p))
    return blocked


def verifyDatasetHoldoutFirewall(
    datasetManifestPath: Path | str,
    holdoutHashes: Iterable[str] | dict[str, str] | None = None,
    holdoutAudioDirs: Sequence[Path] | None = None,
) -> dict[str, int]:
    """Fail-loud holdout firewall verifying normalized work keys/paths AND audio SHA-256 digests."""
    mPath = Path(datasetManifestPath)
    if not mPath.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {mPath}")
    records = _loadManifestRecords(mPath)
    blocked = _collectBlockedHashes(holdoutHashes, holdoutAudioDirs)
    leaks: list[str] = []
    for idx, rec in enumerate(records):
        for keyField in ("work_key", "workKey", "piece_id", "pieceId", "path", "audio_path", "score_path"):
            val = rec.get(keyField)
            if val and isHeldOutPath(str(val)):
                leaks.append(f"row[{idx}].{keyField}={val!r}")
        for hashField in ("audio_sha256", "audioSha256", "sha256"):
            hVal = str(rec.get(hashField) or "").strip().lower()
            if hVal and hVal in blocked:
                leaks.append(f"row[{idx}].{hashField}={hVal[:12]} (sha256 holdout match)")
    if leaks:
        raise ValueError(f"Holdout firewall violation ({len(leaks)} leaks): " + "; ".join(leaks[:8]))
    return {"checked": len(records), "leaks": 0, "blockedHashesCount": len(blocked)}


def _slugifyPieceId(raw: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", raw.lower()).strip("_")
    return clean[:80] if clean else "piece"


def _mapAsapComposerToStyle(composer: str, scoreRel: str) -> str:
    c, rel = composer.strip().lower(), scoreRel.lower()
    direct = {
        "bach": "bach", "mozart": "mozart", "haydn": "mozart", "chopin": "chopin",
        "schumann": "chopin", "schubert": "chopin", "brahms": "mahler",
        "liszt": "liszt", "rachmaninoff": "liszt", "balakirev": "liszt", "glinka": "liszt",
        "debussy": "extended_modern", "ravel": "extended_modern", "scriabin": "extended_modern", "prokofiev": "extended_modern",
    }
    if c in direct:
        return direct[c]
    if c == "beethoven" and any(k in rel for k in ("21-", "23-", "26-", "29-", "30-", "31-", "32-", "57", "106", "111")):
        return "liszt"
    return "mozart"


def _mapOpenscoreComposerToStyle(folder: str) -> str | None:
    f = _foldAccents(folder).lower()
    if "bach" in f:
        return "bach"
    if any(k in f for k in ("mozart", "haydn", "beethoven")):
        return "mozart"
    if any(k in f for k in ("schubert", "schumann", "chopin", "mendelssohn")):
        return "chopin"
    if any(k in f for k in ("mahler", "dvorak", "brahms", "wolf", "reger", "borodin", "tchaikovsky")):
        return "mahler"
    if any(k in f for k in ("debussy", "ravel", "faure", "scriabin", "bartok", "janacek", "zemlinsky", "busoni", "bridge")):
        return "extended_modern"
    return None


def _matchScaledLiveAudio(scoreRel: str) -> str | None:
    low = scoreRel.lower().replace("\\", "/")
    return next((wt for key, wt in SCALED_LIVE_AUDIO_MAP.items() if key in low), None)
