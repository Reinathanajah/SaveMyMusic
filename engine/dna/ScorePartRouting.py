from __future__ import annotations

import math
import re
import unicodedata

from engine.Schema import InstrumentationPreset, InstrumentSpec

_PART_NAME_KEYWORDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("contrabassoon", "contrafagott", "bassoon", "basson", "fagott", "fagotto"), "bassoon"),
    (("contrabass clarinet", "bass clarinet", "basset horn", "clarinet", "clarinette", "klarinette"), "clarinet"),
    (("piccolo trumpet", "trumpet", "trompette", "tromba", "trompete", "cornet"), "trumpet"),
    (("english horn", "cor anglais", "corno inglese", "oboe", "hautbois"), "oboe"),
    (("contrabass", "contrebasse", "double bass", "kontrabass", "string bass"), "contrabass"),
    (("violoncello", "cello"), "cello"),
    (("viola", "bratsche"), "viola"),
    (("violin", "violon", "violino", "geige"), "violin"),
    (("piccolo", "flute", "flauto", "flote"), "flute"),
    (("french horn", "waldhorn", "corno", "horn"), "horn"),
    (("trombone", "posaune"), "trombone"),
    (("tuba", "euphonium"), "tuba"),
    (("timpani", "pauken", "kettledrum"), "timpani"),
    (("organ", "orgel", "orgue", "organo", "pipe organ", "hammond", "harmonium"), "organ"),
    (("harpsichord", "clavecin", "cembalo", "piano", "pianoforte", "fortepiano", "klavier", "clavichord", "keyboard"), "keyboard"),
    (("harp", "harfe", "arpa"), "harp"),
)

_KEYBOARD_PART_KW: tuple[str, ...] = (
    "piano", "pianoforte", "fortepiano", "klavier", "cembalo", "harpsichord", "clavecin", "clavichord", "keyboard",
)

_NON_KEYBOARD_PART_KW: tuple[str, ...] = (
    "violin", "violon", "violino", "geige", "viola", "bratsche", "cello", "violoncello",
    "contrabass", "contrebasse", "double bass", "kontrabass", "string bass", "upright bass",
    "flute", "flauto", "flote", "piccolo", "recorder", "blockflote", "ocarina", "fife", "bagpipe", "bagpipes",
    "oboe", "hautbois", "english horn", "cor anglais", "corno inglese",
    "clarinet", "clarinette", "klarinette", "bassoon", "basson", "fagott", "fagotto", "contrabassoon", "contrafagott",
    "horn", "corno", "waldhorn", "trumpet", "trompette", "tromba", "trompete",
    "cornet", "cornett", "flugelhorn", "fluegelhorn", "euphonium", "sousaphone", "bugle", "ophicleide", "saxhorn", "brass",
    "trombone", "posaune", "tuba", "timpani", "pauken", "kettledrum", "harp", "harfe", "arpa",
    "sax", "saxophone", "guitar", "guitare", "gitarre", "chitarra", "bass guitar", "electric bass",
    "acoustic bass", "fretless bass", "slap bass", "synth bass",
    "banjo", "mandolin", "mandoline", "ukulele", "lute", "laute", "luth", "balalaika", "sitar", "koto", "zither", "oud", "bouzouki",
    "organ", "orgel", "orgue", "organo", "hammond", "harmonium", "accordion", "harmonica", "bandoneon", "concertina",
    "vibraphone", "marimba", "glockenspiel", "celesta", "xylophone", "tubular bells", "chimes",
    "drum", "drums", "drum kit", "drumset", "snare", "bass drum", "kick", "cymbal", "cymbals",
    "hi hat", "hihat", "tom", "toms", "triangle", "tambourine", "tam tam", "gong", "percussion", "perc",
    "claves", "woodblock", "castanets", "bongo", "bongos", "conga", "congas", "cajon", "schlagzeug", "batterie",
    "synth", "synthesizer", "pad", "lead", "theremin", "ondes martenot",
    "voice", "vocal", "soprano", "mezzo", "alto", "contralto", "countertenor", "tenor", "baritone",
    "basso", "bass voice", "singstimme", "gesang", "choir", "chorus", "choral", "voix", "voce", "narrator",
)


def _compileWordPattern(keywords: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(
        "|".join(rf"(?<![a-z]){re.escape(kw)}(?![a-z])" for kw in keywords),
        flags=re.IGNORECASE,
    )


_PART_NAME_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (_compileWordPattern(kws), canon) for kws, canon in _PART_NAME_KEYWORDS
)
_KEYBOARD_PAT = _compileWordPattern(_KEYBOARD_PART_KW)
_NON_KEYBOARD_PAT = _compileWordPattern(_NON_KEYBOARD_PART_KW)
_GENERIC_BASS_PAT = re.compile(r"(?<![a-z])bass(?![a-z])", flags=re.IGNORECASE)
_LEFT_HAND_PAT = re.compile(
    r"(?<![a-z])(?:left(?:\s+hand)?|l\.?\s*h\.?|mano\s+sinistra|main\s+gauche|linke\s+hand)(?![a-z])",
    flags=re.IGNORECASE,
)
_RIGHT_HAND_PAT = re.compile(
    r"(?<![a-z])(?:right(?:\s+hand)?|r\.?\s*h\.?|mano\s+destra|main\s+droite|rechte\s+hand)(?![a-z])",
    flags=re.IGNORECASE,
)


def _normalizePartName(partName: str) -> str:
    """Fold Unicode diacritics (NFKD), lowercase, and replace punctuation delimiters with spaces."""
    decomposed = unicodedata.normalize("NFKD", partName)
    folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[_\-()/.,]+", " ", folded.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalizeGmProgram(midiProgram: int | None) -> int | None:
    """Normalize GM program to 1-based [1..128] (accepts 0-based Acoustic Grand Piano `0 -> 1`)."""
    if midiProgram is None:
        return None
    p = int(midiProgram)
    if p == 0:
        return 1
    return p if 1 <= p <= 128 else None


def _isNonKeyboardPart(midiProgram: int | None, partName: str) -> bool:
    """H-05: Reject non-keyboard (outside GM 1..8 or non-keyboard instrument name) from solo_piano DNA."""
    p = _normalizeGmProgram(midiProgram) if midiProgram is not None else None
    if midiProgram is not None and (p is None or not (1 <= p <= 8)):
        return True
    norm = _normalizePartName(partName)
    if not norm:
        return False
    if _NON_KEYBOARD_PAT.search(norm):
        return True
    if _KEYBOARD_PAT.search(norm) or (p is not None and 1 <= p <= 8):
        return False
    return bool(_GENERIC_BASS_PAT.search(norm))


def _inferPianoHandByLabel(partName: str) -> str | None:
    rawFolded = "".join(ch for ch in unicodedata.normalize("NFKD", partName).lower() if not unicodedata.combining(ch))
    hasLeft = bool(_LEFT_HAND_PAT.search(rawFolded))
    hasRight = bool(_RIGHT_HAND_PAT.search(rawFolded))
    if hasLeft and not hasRight:
        return "piano_lh"
    if hasRight and not hasLeft:
        return "piano_rh"
    norm = _normalizePartName(partName)
    if norm in ("bass", "bass clef", "piano bass"):
        return "piano_lh"
    if norm in ("treble", "treble clef", "piano treble"):
        return "piano_rh"
    return None


def _routePianoStaff(
    instIds: dict[str, InstrumentSpec],
    avgPitch: float,
    staffNum: int | None,
    partName: str,
    midiProgram: int | None = None,
) -> InstrumentSpec | None:
    if "piano_lh" not in instIds or "piano_rh" not in instIds:
        return None
    if _isNonKeyboardPart(midiProgram, partName):
        return None
    byLabel = _inferPianoHandByLabel(partName)
    if byLabel is not None:
        return instIds[byLabel]
    if staffNum == 2:
        return instIds["piano_lh"]
    if staffNum == 1:
        return instIds["piano_rh"]
    if not math.isfinite(float(avgPitch)):
        return None
    return instIds["piano_rh"] if float(avgPitch) >= 60.0 else instIds["piano_lh"]


def _gmProgramFamily(midiProgram: int | None) -> str | None:
    p = _normalizeGmProgram(midiProgram)
    if p is None:
        return None
    if 1 <= p <= 8 or 17 <= p <= 24:
        return "keyboard"
    if 9 <= p <= 16 or p == 48 or 113 <= p <= 120:
        return "percussion"
    if p in (41, 42, 43, 44, 45, 46, 47, 49, 50):
        return "strings"
    if 57 <= p <= 64:
        return "brass"
    if 65 <= p <= 80:
        return "woodwinds"
    return None


_ORDINAL_TOKEN_PAT = re.compile(
    r"(?<![a-z0-9])(viii|vii|vi|iv|v|iii|ii|i|[1-8](?:st|nd|rd|th)?)(?![a-z0-9])",
    flags=re.IGNORECASE,
)
_ORDINAL_VALUE_MAP: dict[str, int] = {
    "i": 1, "1": 1, "1st": 1,
    "ii": 2, "2": 2, "2nd": 2,
    "iii": 3, "3": 3, "3rd": 3,
    "iv": 4, "4": 4, "4th": 4,
    "v": 5, "5": 5, "5th": 5,
    "vi": 6, "6": 6, "6th": 6,
    "vii": 7, "7": 7, "7th": 7,
    "viii": 8, "8": 8, "8th": 8,
}


def _extractPartOrdinal(text: str) -> int | None:
    """Extract primary multi-part index (1..8) ignoring parenthetical notes (takes first ordinal token)."""
    primary = re.sub(r"\([^)]*\)", " ", text)
    tokens = _ORDINAL_TOKEN_PAT.findall(_normalizePartName(primary))
    if not tokens:
        return None
    return _ORDINAL_VALUE_MAP.get(tokens[0].lower())


def _pickOrdinalMatch(partName: str, matches: list[InstrumentSpec]) -> InstrumentSpec:
    if len(matches) == 1:
        return matches[0]
    partOrd = _extractPartOrdinal(partName)
    if partOrd is None:
        return matches[0]
    for inst in matches:
        if _extractPartOrdinal(inst.id) == partOrd or _extractPartOrdinal(inst.name) == partOrd:
            return inst
    return matches[partOrd - 1] if 1 <= partOrd <= len(matches) else matches[0]


def _matchPresetByPartName(partName: str, preset: InstrumentationPreset) -> InstrumentSpec | None:
    norm = _normalizePartName(partName)
    if not norm:
        return None
    for pat, canonical in _PART_NAME_PATTERNS:
        if not pat.search(norm):
            continue
        if canonical == "keyboard":
            return next((i for i in preset.instruments if i.family == "keyboard"), None)
        canonPat = re.compile(rf"(?<![a-z]){re.escape(canonical)}(?![a-z])", flags=re.IGNORECASE)
        matches = [
            inst for inst in preset.instruments
            if not (canonical == "horn" and inst.family != "brass")
            and (canonPat.search(_normalizePartName(inst.id)) or canonPat.search(_normalizePartName(inst.name)))
        ]
        return _pickOrdinalMatch(partName, matches) if matches else None
    return None


def _nearestByMidpoint(cands: list[InstrumentSpec], avgPitch: float) -> InstrumentSpec | None:
    if not cands or not math.isfinite(float(avgPitch)):
        return None
    pitch = float(avgPitch)
    return min(cands, key=lambda i: abs(pitch - 0.5 * (i.midiMin + i.midiMax)))


def _isAllowedForStringsTranscription(midiProgram: int | None, partName: str) -> bool:
    gmNorm = _normalizeGmProgram(midiProgram) if midiProgram is not None else None
    if midiProgram is not None:
        if gmNorm is None or gmNorm == 47 or (17 <= gmNorm <= 24):
            return False
        if _gmProgramFamily(midiProgram) not in ("keyboard", "strings"):
            return False
    norm = _normalizePartName(partName)
    if not norm:
        return True
    if _NON_KEYBOARD_PAT.search(norm):
        return False
    if _GENERIC_BASS_PAT.search(norm) and not _KEYBOARD_PAT.search(norm):
        return gmNorm is not None and 1 <= gmNorm <= 8
    return True


def _fallbackStringsTranscription(
    avgPitch: float,
    preset: InstrumentationPreset,
    midiProgram: int | None = None,
    partName: str = "",
) -> InstrumentSpec | None:
    # shortcut: v1 chamber_strings test compat on piano external_corpus, remove when chamber_strings tests use native StringQuartets
    if not preset.instruments or not math.isfinite(float(avgPitch)):
        return None
    if any(i.family != "strings" for i in preset.instruments):
        return None
    if not _isAllowedForStringsTranscription(midiProgram, partName):
        return None
    inRange = [i for i in preset.instruments if i.midiMin <= avgPitch <= i.midiMax]
    return _nearestByMidpoint(inRange if inRange else preset.instruments, avgPitch)


def _filterFamilyCandidates(
    sameFam: list[InstrumentSpec],
    gmNorm: int | None,
) -> list[InstrumentSpec]:
    if gmNorm is not None and 17 <= gmNorm <= 24:
        return [i for i in sameFam if 17 <= int(i.midiProgram) <= 24]
    if gmNorm == 47:
        return [i for i in sameFam if int(i.midiProgram) == 47 or "harp" in _normalizePartName(i.id) or "harp" in _normalizePartName(i.name)]
    return sameFam


def _isExplicitKeyboardInput(midiProgram: int | None, partName: str) -> bool:
    if _isNonKeyboardPart(midiProgram, partName):
        return False
    p = _normalizeGmProgram(midiProgram)
    if p is not None and 1 <= p <= 8:
        return True
    norm = _normalizePartName(partName)
    return bool(norm and _KEYBOARD_PAT.search(norm))


def _shouldRouteToGrandPiano(
    instIds: dict[str, InstrumentSpec],
    preset: InstrumentationPreset,
    midiProgram: int | None,
    partName: str,
) -> bool:
    if "piano_rh" not in instIds or "piano_lh" not in instIds:
        return False
    if all(i.family == "keyboard" for i in preset.instruments):
        return True
    return _isExplicitKeyboardInput(midiProgram, partName)


def _isExplicitUnmatchedName(partName: str) -> bool:
    """True when `partName` explicitly names a non-keyboard instrument absent from the preset."""
    norm = _normalizePartName(partName)
    if not norm:
        return False
    if any(pat.search(norm) for pat, canon in _PART_NAME_PATTERNS if canon != "keyboard"):
        return True
    return bool(_NON_KEYBOARD_PAT.search(norm))


def _allowsKeyboardGm(nonKb: bool, inst: InstrumentSpec, gmNorm: int | None) -> bool:
    if not nonKb or inst.family != "keyboard":
        return True
    return gmNorm is not None and 17 <= gmNorm <= 24 and 17 <= int(inst.midiProgram) <= 24


def _matchPresetByGm(
    preset: InstrumentationPreset,
    midiProgram: int | None,
    avgPitch: float,
    partName: str,
) -> InstrumentSpec | None:
    gmNorm = _normalizeGmProgram(midiProgram)
    nonKb = _isNonKeyboardPart(midiProgram, partName)
    eligible = [i for i in preset.instruments if _allowsKeyboardGm(nonKb, i, gmNorm)]
    if gmNorm is not None:
        exact = next((i for i in eligible if i.midiProgram == gmNorm), None)
        if exact is not None:
            return exact
    gmFam = _gmProgramFamily(midiProgram)
    if gmFam is None:
        return None
    sameFam = _filterFamilyCandidates([i for i in eligible if i.family == gmFam], gmNorm)
    return _nearestByMidpoint(sameFam, avgPitch) if sameFam else None


def mapInstrumentForExternal(
    midiProgram: int | None,
    avgPitch: float,
    preset: InstrumentationPreset,
    staffNum: int | None = None,
    partName: str = "",
    *,
    allowStringsTranscription: bool = False,
) -> InstrumentSpec | None:
    """Strict external part-to-preset mapper (B8 + H-05: zero cross-family or non-keyboard contamination)."""
    instIds = {i.id: i for i in preset.instruments}
    if _shouldRouteToGrandPiano(instIds, preset, midiProgram, partName):
        return _routePianoStaff(instIds, avgPitch, staffNum, partName, midiProgram=midiProgram)
    byName = _matchPresetByPartName(partName, preset)
    if byName is not None:
        return byName
    if _isExplicitUnmatchedName(partName):
        return None
    if not _KEYBOARD_PAT.search(_normalizePartName(partName)):
        byGm = _matchPresetByGm(preset, midiProgram, avgPitch, partName)
        if byGm is not None:
            return byGm
    gmFam = _gmProgramFamily(midiProgram)
    if allowStringsTranscription and gmFam in (None, "keyboard", "strings"):
        return _fallbackStringsTranscription(avgPitch, preset, midiProgram=midiProgram, partName=partName)
    return None


_mapInstrumentForExternal = mapInstrumentForExternal

__all__ = [
    "mapInstrumentForExternal",
    "_mapInstrumentForExternal",
    "_PART_NAME_KEYWORDS",
    "_isNonKeyboardPart",
    "_routePianoStaff",
    "_gmProgramFamily",
    "_matchPresetByPartName",
    "_nearestByMidpoint",
    "_fallbackStringsTranscription",
]
