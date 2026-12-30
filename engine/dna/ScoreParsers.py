from __future__ import annotations

import math
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from bisect import bisect_right
from collections import deque
from pathlib import Path

import mido
import numpy as np

from engine.Schema import (
    DYNAMICS_ORDER_8,
    CandidateNoteGraph,
    InstrumentationPreset,
    InstrumentSpec,
    NoteEvent,
    TempoChangeEvent,
)
from engine.structure.KeyDetector import detectKeyFromNotes

_STEP_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_BEAT_UNIT_Q = {"whole": 4.0, "half": 2.0, "quarter": 1.0, "eighth": 0.5, "16th": 0.25}
_VALID_DYNS = frozenset(DYNAMICS_ORDER_8)
_BPM_MIN = 20.0
_BPM_MAX = 360.0
_MIN_NOTE_DUR_SEC = 0.015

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
    """Reject non-keyboard (outside GM 1..8 or non-keyboard instrument name) from solo_piano parsing."""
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
            inst
            for inst in preset.instruments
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


def _filterFamilyCandidates(sameFam: list[InstrumentSpec], gmNorm: int | None) -> list[InstrumentSpec]:
    if gmNorm is not None and 17 <= gmNorm <= 24:
        return [i for i in sameFam if 17 <= int(i.midiProgram) <= 24]
    if gmNorm == 47:
        return [
            i
            for i in sameFam
            if int(i.midiProgram) == 47
            or "harp" in _normalizePartName(i.id)
            or "harp" in _normalizePartName(i.name)
        ]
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
) -> InstrumentSpec | None:
    """Strict external part-to-preset mapper (zero cross-family or non-keyboard contamination)."""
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
    return None


def _dynFromVelocity(vel: int) -> str:
    for thresh, dyn in ((28, "ppp"), (44, "pp"), (60, "p"), (74, "mp"), (88, "mf"), (104, "f"), (118, "ff")):
        if vel < thresh:
            return dyn
    return "fff"


def _velFromDyn(dyn: str) -> int:
    return {"ppp": 24, "pp": 36, "p": 52, "mp": 68, "mf": 84, "f": 100, "ff": 116, "fff": 124}.get(dyn, 84)


def _stripXmlNamespaces(root: ET.Element) -> ET.Element:
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
        if any("}" in k for k in el.attrib):
            el.attrib = {k.split("}", 1)[1] if "}" in k else k: v for k, v in el.attrib.items()}
    return root


def _loadMusicxmlRoot(xmlPath: Path) -> ET.Element | None:
    try:
        if xmlPath.suffix.lower() != ".mxl":
            return _stripXmlNamespaces(ET.parse(xmlPath).getroot())
        with zipfile.ZipFile(xmlPath, "r") as zf:
            names = zf.namelist()
            lowerMap = {n.lower(): n for n in names}
            target: str | None = None
            if "meta-inf/container.xml" in lowerMap:
                rf = ET.fromstring(zf.read(lowerMap["meta-inf/container.xml"])).find(".//{*}rootfile")
                fp = rf.attrib.get("full-path") if rf is not None else None
                if fp:
                    target = fp if fp in names else lowerMap.get(fp.lower())
            if target is None:
                target = next(
                    (
                        n
                        for n in names
                        if n.lower().endswith((".musicxml", ".xml")) and not n.lower().startswith("meta-inf/")
                    ),
                    None,
                )
            return _stripXmlNamespaces(ET.fromstring(zf.read(target))) if target else None
    except (ET.ParseError, zipfile.BadZipFile, OSError, KeyError):
        return None


def _safeFloat(text: str | None, default: float) -> float:
    if not text or not text.strip():
        return default
    try:
        val = float(text.strip())
        return val if math.isfinite(val) else default
    except ValueError:
        return default


def _safeInt(text: str | None, default: int) -> int:
    val = _safeFloat(text, float("nan"))
    return int(round(val)) if math.isfinite(val) else default


def _qToSec(qPos: float, mStartSec: float, segTempos: list[tuple[float, float]]) -> float:
    if qPos <= 0.0:
        return mStartSec
    elapsed = 0.0
    for idx, (segQ, segBpm) in enumerate(segTempos):
        if segQ >= qPos:
            break
        nextQ = segTempos[idx + 1][0] if idx + 1 < len(segTempos) else qPos
        elapsed += (min(qPos, max(segQ, nextQ)) - segQ) * (60.0 / segBpm)
    return mStartSec + elapsed


def _recordSegTempo(segTempos: list[tuple[float, float]], qPos: float, bpm: float) -> None:
    for idx, (sq, _) in enumerate(segTempos):
        if abs(sq - qPos) <= 1e-6:
            segTempos[idx] = (qPos, bpm)
            return
        if qPos < sq:
            segTempos.insert(idx, (qPos, bpm))
            return
    segTempos.append((qPos, bpm))


def _extractXmlArticulation(noteEl: ET.Element) -> str:
    if noteEl.find(".//articulations/staccato") is not None:
        return "staccato"
    if noteEl.find(".//articulations/accent") is not None:
        return "accent"
    if noteEl.find(".//articulations/tenuto") is not None:
        return "tenuto"
    if noteEl.find(".//notations/slur") is not None:
        return "legato"
    return "none"


def _walkXmlMeasure(
    measure: ET.Element,
    pid: str,
    mBpm: float,
    divisions: int,
    transposeSt: int,
    mStartSec: float,
    curDyn: str,
    staffDyns: dict[int, str],
    barQuarters: float,
    rawPartNotes: dict[tuple[str, int], list[tuple[int, float, float, str, str, int]]],
    partStaffSets: dict[str, set[int]],
    baseSegTempos: list[tuple[float, float]] | None = None,
) -> tuple[int, int, float, str, float, list[tuple[float, float]], float]:
    cursorQ = 0.0
    lastOnsetQ = 0.0
    maxQ = 0.0
    segTempos: list[tuple[float, float]] = list(baseSegTempos) if baseSegTempos else [(0.0, mBpm)]
    curBpm = segTempos[0][1]
    sawWholeRest = False
    for child in measure:
        tag = child.tag
        if tag == "attributes":
            dTxt = child.findtext("divisions")
            if dTxt:
                divisions = max(1, _safeInt(dTxt, divisions))
            bTxt = child.findtext("time/beats")
            btTxt = child.findtext("time/beat-type")
            if bTxt and btTxt:
                barQuarters = max(1, min(32, _safeInt(bTxt, 4))) * (4.0 / max(1, min(32, _safeInt(btTxt, 4))))
            tr = child.find("transpose")
            if tr is not None:
                transposeSt = _safeInt(tr.findtext("chromatic"), 0) + 12 * _safeInt(tr.findtext("octave-change"), 0)
        elif tag == "sound" and "tempo" in child.attrib:
            curBpm = float(np.clip(_safeFloat(child.attrib["tempo"], curBpm), _BPM_MIN, _BPM_MAX))
            _recordSegTempo(segTempos, cursorQ, curBpm)
        elif tag == "direction":
            sDir = child.find("sound[@tempo]")
            if sDir is not None and "tempo" in sDir.attrib:
                newBpm = float(np.clip(_safeFloat(sDir.attrib["tempo"], curBpm), _BPM_MIN, _BPM_MAX))
                if abs(newBpm - curBpm) > 1e-4:
                    curBpm = newBpm
                    _recordSegTempo(segTempos, cursorQ, curBpm)
            dp = child.find(".//dynamics")
            if dp is not None and len(list(dp)) > 0:
                cand = list(dp)[0].tag.lower()
                if cand in _VALID_DYNS:
                    curDyn = cand
                    staffDyns[max(1, _safeInt(child.findtext("staff"), 1))] = curDyn
        elif tag == "backup":
            cursorQ = max(0.0, cursorQ - (_safeFloat(child.findtext("duration"), 0.0) / divisions))
        elif tag == "forward":
            cursorQ += _safeFloat(child.findtext("duration"), 0.0) / divisions
            maxQ = max(maxQ, cursorQ)
        elif tag == "note":
            isGrace = child.find("grace") is not None
            isChord = child.find("chord") is not None
            restEl = child.find("rest")
            rawDur = _safeFloat(child.findtext("duration"), 0.0)
            isWholeRest = restEl is not None and (restEl.attrib.get("measure") == "yes" or rawDur <= 0.0)
            if isWholeRest:
                durQ = barQuarters
            elif isGrace:
                durQ = 0.12
            else:
                durQ = rawDur / divisions
            onsetQ = lastOnsetQ if isChord else cursorQ
            onsetSec = _qToSec(onsetQ, mStartSec, segTempos)
            endSec = onsetSec + durQ * (60.0 / curBpm) if isGrace else _qToSec(onsetQ + durQ, mStartSec, segTempos)
            pitchEl = child.find("pitch")
            if restEl is None and endSec > onsetSec and pitchEl is not None:
                stepTxt = pitchEl.findtext("step")
                octVal = _safeInt(pitchEl.findtext("octave"), -999)
                if stepTxt and -2 <= octVal <= 10:
                    midi = (
                        (octVal + 1) * 12
                        + _STEP_TO_PC.get(stepTxt.strip().upper(), 0)
                        + _safeInt(pitchEl.findtext("alter"), 0)
                        + transposeSt
                    )
                    if 21 <= midi <= 108:
                        sNum = max(1, _safeInt(child.findtext("staff"), 1))
                        vClamped = max(1, min(4, _safeInt(child.findtext("voice"), 1)))
                        partStaffSets.setdefault(pid, set()).add(sNum)
                        bucket = rawPartNotes.setdefault((pid, sNum), [])
                        isTieStop = any(t.attrib.get("type") == "stop" for t in child.findall("tie"))
                        extended = False
                        if isTieStop:
                            for idx in range(len(bucket) - 1, max(-1, len(bucket) - 64), -1):
                                pm, t0, t1, d, a, pv = bucket[idx]
                                if pm == midi and pv == vClamped and abs(t1 - onsetSec) <= 0.03:
                                    bucket[idx] = (pm, t0, max(t1, endSec), d, a, pv)
                                    extended = True
                                    break
                        if not extended:
                            art = _extractXmlArticulation(child)
                            bucket.append((midi, onsetSec, endSec, staffDyns.get(sNum, curDyn), art, vClamped))
            if not isChord and not isGrace:
                lastOnsetQ = onsetQ
                cursorQ = cursorQ + durQ
                maxQ = max(maxQ, cursorQ)
            sawWholeRest = sawWholeRest or isWholeRest
    finalQ = max(maxQ, barQuarters) if (sawWholeRest or maxQ <= 1e-6) else maxQ
    return divisions, transposeSt, _qToSec(finalQ, mStartSec, segTempos), curDyn, barQuarters, segTempos, finalQ


def parseExternalMusicxmlToGraph(
    xmlPath: Path,
    preset: InstrumentationPreset,
    maxBars: int = 32,
) -> CandidateNoteGraph | None:
    if not preset.instruments:
        return None
    root = _loadMusicxmlRoot(xmlPath)
    if root is None:
        return None
    partPrograms: dict[str, int | None] = {}
    partNames: dict[str, str] = {}
    for sp in root.findall("./part-list/score-part"):
        pid = sp.attrib.get("id", "")
        progVal = _safeInt(sp.findtext(".//midi-instrument/midi-program"), -1)
        partPrograms[pid] = progVal if 0 <= progVal <= 128 else None
        partNames[pid] = (sp.findtext("part-name") or "").strip()

    bpm = 96.0
    soundEl = root.find(".//sound[@tempo]")
    met = root.find(".//direction-type/metronome")
    if soundEl is not None and "tempo" in soundEl.attrib:
        bpm = float(np.clip(_safeFloat(soundEl.attrib["tempo"], 96.0), _BPM_MIN, _BPM_MAX))
    elif met is not None and met.findtext("per-minute"):
        unitQ = _BEAT_UNIT_Q.get((met.findtext("beat-unit") or "quarter").strip().lower(), 1.0)
        dotMult = 1.5 if met.find("beat-unit-dot") is not None else 1.0
        bpm = float(np.clip(_safeFloat(met.findtext("per-minute"), 96.0) * unitQ * dotMult, _BPM_MIN, _BPM_MAX))
    tsNum = max(1, min(32, _safeInt(root.findtext(".//attributes/time/beats"), 4)))
    tsDen = max(1, min(32, _safeInt(root.findtext(".//attributes/time/beat-type"), 4)))
    fifths = int(np.clip(_safeInt(root.findtext(".//attributes/key/fifths"), 0), -7, 7))
    mode = "minor" if (root.findtext(".//attributes/key/mode") or "").strip().lower() == "minor" else "major"

    rawPartNotes: dict[tuple[str, int], list[tuple[int, float, float, str, str, int]]] = {}
    partStaffSets: dict[str, set[int]] = {}
    tempoChanges: list[TempoChangeEvent] = []
    beatTimesSec: list[float] = []
    canonStarts: dict[int, float] = {0: 0.0}
    canonSegTempos: dict[int, list[tuple[float, float]]] = {}
    lastBpm = bpm

    for pIdx, part in enumerate(root.findall("part")):
        pid = part.attrib.get("id", f"P{pIdx + 1}")
        divisions = 1
        transposeSt = 0
        cursorSec = 0.0
        curDyn = "mf"
        barQ = tsNum * (4.0 / tsDen)
        partBpm = bpm
        staffDyns: dict[int, str] = {}
        for mIdx, measure in enumerate(part.findall("measure")[:maxBars]):
            mStart = canonStarts.get(mIdx, cursorSec)
            baseSeg = canonSegTempos.get(mIdx) if pIdx > 0 else None
            divisions, transposeSt, cursorSec, curDyn, barQ, segTempos, finalQ = _walkXmlMeasure(
                measure,
                pid,
                baseSeg[0][1] if baseSeg else partBpm,
                divisions,
                transposeSt,
                mStart,
                curDyn,
                staffDyns,
                barQ,
                rawPartNotes,
                partStaffSets,
                baseSegTempos=baseSeg,
            )
            partBpm = segTempos[-1][1]
            if pIdx == 0:
                canonSegTempos[mIdx] = list(segTempos)
                canonStarts[mIdx + 1] = cursorSec
                for qSeg, segBpm in segTempos:
                    if abs(segBpm - lastBpm) > 1e-4:
                        tempoChanges.append(
                            TempoChangeEvent(
                                measureNumber=mIdx + 1,
                                timeSec=round(_qToSec(qSeg, mStart, segTempos), 4),
                                tempoBpm=round(segBpm, 3),
                            )
                        )
                        lastBpm = segBpm
                if tsDen == 8 and tsNum >= 6 and tsNum % 3 == 0:
                    stepQ = 1.5
                elif abs(barQ - round(barQ)) > 1e-4:
                    stepQ = 0.5
                else:
                    stepQ = 1.0
                for k in range(max(1, int(np.ceil((finalQ - 1e-6) / stepQ)))):
                    tB = _qToSec(k * stepQ, mStart, segTempos)
                    if k == 0 or tB < cursorSec - 1e-4:
                        beatTimesSec.append(round(tB, 4))

    notes: list[NoteEvent] = []
    for (pid, sNum), evts in rawPartNotes.items():
        effStaff = sNum if len(partStaffSets.get(pid, set())) >= 2 else None
        spec = mapInstrumentForExternal(
            partPrograms.get(pid),
            float(np.mean([e[0] for e in evts])),
            preset,
            effStaff,
            partNames.get(pid, ""),
        )
        if spec is None:
            continue
        for midi, t0, t1, dyn, art, voice in evts:
            if t1 >= t0 + _MIN_NOTE_DUR_SEC and spec.midiMin <= midi <= spec.midiMax:
                notes.append(
                    NoteEvent(
                        instrumentId=spec.id,
                        midiPitch=midi,
                        onsetSec=t0,
                        offsetSec=t1,
                        velocity=_velFromDyn(dyn),
                        dynamic=dyn,  # type: ignore[arg-type]
                        articulation=art,  # type: ignore[arg-type]
                        voice=voice,
                    )
                )
    if not notes:
        return None
    notes.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.midiPitch))
    actualDur = max(max(n.offsetSec for n in notes), canonStarts.get(max(canonStarts), 0.0))
    return CandidateNoteGraph(
        presetName=preset.name,
        tempoBpm=bpm,
        timeSigNum=tsNum,
        timeSigDen=tsDen,
        keyMode=mode,  # type: ignore[arg-type]
        keyFifths=fifths,
        durationSec=actualDur,
        notes=notes,
        tempoChanges=tempoChanges,
        beatTimesSec=beatTimesSec,
    )


def parseExternalMidiToGraph(
    midiPath: Path,
    preset: InstrumentationPreset,
    maxBars: int = 32,
) -> CandidateNoteGraph | None:
    if not preset.instruments:
        return None
    try:
        mid = mido.MidiFile(str(midiPath))
    except (OSError, ValueError, EOFError, TypeError):
        return None
    if getattr(mid, "type", 1) == 2:
        return None
    tpb = max(1, int(getattr(mid, "ticks_per_beat", 480)))
    tempoEvts: dict[int, int] = {}
    tsNum = 4
    tsDen = 4
    firstTsTick: int | None = None
    for track in mid.tracks:
        absTick = 0
        for msg in track:
            absTick += int(msg.time)
            if msg.is_meta and msg.type == "set_tempo" and msg.tempo > 0:
                tempoEvts[absTick] = int(msg.tempo)
            elif msg.is_meta and msg.type == "time_signature" and (firstTsTick is None or absTick < firstTsTick):
                tsNum = max(1, min(32, int(msg.numerator)))
                tsDen = max(1, min(32, int(msg.denominator)))
                firstTsTick = absTick
    tempoEvts.setdefault(0, int(mido.bpm2tempo(96.0)))
    ticks = sorted(tempoEvts)
    table: list[tuple[int, float, int]] = []
    curSec = 0.0
    prevTick = 0
    prevUs = tempoEvts[0]
    for tk in ticks:
        curSec += ((tk - prevTick) / float(tpb)) * (prevUs / 1_000_000.0)
        table.append((tk, curSec, tempoEvts[tk]))
        prevTick = tk
        prevUs = tempoEvts[tk]

    def _tk2sec(tick: int) -> float:
        baseTk, baseSec, us = table[max(0, bisect_right(ticks, tick) - 1)]
        return baseSec + ((tick - baseTk) / float(tpb)) * (us / 1_000_000.0)

    rawStreams: dict[tuple[int, int, int | None], list[tuple[int, float, float, int]]] = {}
    trackNames: dict[int, str] = {}
    for trIdx, track in enumerate(mid.tracks):
        absTick = 0
        chProg: dict[int, int] = {}
        active: dict[tuple[int, int], deque[tuple[float, int, int | None]]] = {}
        for msg in track:
            absTick += int(msg.time)
            if msg.is_meta:
                if msg.type == "track_name" and getattr(msg, "name", "").strip():
                    trackNames[trIdx] = msg.name.strip()
                continue
            ch = getattr(msg, "channel", -1)
            if ch < 0 or ch == 9:
                continue
            tSec = _tk2sec(absTick)
            if msg.type == "program_change":
                chProg[ch] = int(msg.program) + 1
            elif msg.type == "note_on" and msg.velocity > 0:
                active.setdefault((ch, int(msg.note)), deque()).append((tSec, int(msg.velocity), chProg.get(ch)))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                q = active.get((ch, int(msg.note)))
                if q:
                    t0, vel, prog = q.popleft()
                    if tSec >= t0 + _MIN_NOTE_DUR_SEC and 21 <= int(msg.note) <= 108:
                        rawStreams.setdefault((trIdx, ch, prog), []).append((int(msg.note), t0, tSec, vel))
    if not rawStreams:
        return None
    barTicks = max(1, int(round(tpb * tsNum * (4.0 / tsDen))))
    maxSec = _tk2sec(maxBars * barTicks)
    notes: list[NoteEvent] = []
    for (trIdx, _, prog), evts in rawStreams.items():
        spec = mapInstrumentForExternal(
            prog,
            float(np.mean([e[0] for e in evts])),
            preset,
            partName=trackNames.get(trIdx, ""),
        )
        if spec is None:
            continue
        for pitch, t0, t1, vel in evts:
            endT = min(maxSec, t1)
            if t0 < maxSec - _MIN_NOTE_DUR_SEC and endT >= t0 + _MIN_NOTE_DUR_SEC and spec.midiMin <= pitch <= spec.midiMax:
                notes.append(
                    NoteEvent(
                        instrumentId=spec.id,
                        midiPitch=pitch,
                        onsetSec=t0,
                        offsetSec=endT,
                        velocity=vel,
                        dynamic=_dynFromVelocity(vel),  # type: ignore[arg-type]
                    )
                )
    if not notes:
        return None
    notes.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.midiPitch))
    maxNoteEnd = max(n.offsetSec for n in notes)
    finalBar = next((b for b in range(1, maxBars + 1) if _tk2sec(b * barTicks) >= maxNoteEnd - 1e-4), maxBars)
    finalTick = finalBar * barTicks
    bpm = float(np.clip(mido.tempo2bpm(table[0][2]), _BPM_MIN, _BPM_MAX))
    tempoChanges = [
        TempoChangeEvent(
            measureNumber=max(1, (tk // barTicks) + 1),
            timeSec=round(sec, 4),
            tempoBpm=round(float(np.clip(mido.tempo2bpm(us), _BPM_MIN, _BPM_MAX)), 3),
        )
        for tk, sec, us in table[1:]
        if tk <= finalTick
    ]
    beatTimesSec = [round(_tk2sec(bt), 4) for bt in range(0, finalTick + 1, tpb)]
    _, keyMode, keyFifths, _ = detectKeyFromNotes(notes)
    return CandidateNoteGraph(
        presetName=preset.name,
        tempoBpm=bpm,
        timeSigNum=tsNum,
        timeSigDen=tsDen,
        keyMode=keyMode,
        keyFifths=keyFifths,
        durationSec=_tk2sec(finalTick),
        notes=notes,
        tempoChanges=tempoChanges,
        beatTimesSec=beatTimesSec,
    )
