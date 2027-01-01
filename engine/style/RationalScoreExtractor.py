"""Lossless rational-time MusicXML / MXL extractor and Gold-vs-Silver engraving quality gate."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

_STEP_TO_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_STEP_TO_BASE_TPC: dict[str, int] = {"F": -1, "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5}
_KNOWN_DYNAMICS: frozenset[str] = frozenset({
    "pppp", "ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "ffff",
    "sf", "sfp", "sfpp", "fp", "rf", "rfz", "sfz", "sffz", "fz", "pf", "sfzp",
})
_ARTICULATION_TAGS: tuple[str, ...] = (
    "staccato", "staccatissimo", "accent", "strong-accent", "tenuto",
    "detached-legato", "spiccato", "scoop", "plop", "doit", "falloff",
    "breath-mark", "caesura", "stress", "unstress",
)
_ORNAMENT_TAGS: tuple[str, ...] = (
    "trill-mark", "turn", "delayed-turn", "inverted-turn", "delayed-inverted-turn",
    "mordent", "inverted-mordent", "schleifer", "tremolo", "wavy-line",
)
_TECHNICAL_TAGS: tuple[str, ...] = (
    "up-bow", "down-bow", "harmonic", "open-string", "stopped",
    "snap-pizzicato", "double-tongue", "triple-tongue", "fingering", "string",
)


def _localTag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _childByTag(el: ET.Element, name: str) -> ET.Element | None:
    for ch in el:
        if _localTag(ch.tag) == name:
            return ch
    return None


def _childrenByTag(el: ET.Element, name: str) -> list[ET.Element]:
    return [ch for ch in el if _localTag(ch.tag) == name]


def _childText(el: ET.Element, name: str) -> str | None:
    ch = _childByTag(el, name)
    return ch.text.strip() if (ch is not None and ch.text is not None) else None


def pitchToLineOfFifthsTpc(step: str, alter: float) -> int:
    """Map `(step, alter)` to line-of-fifths tonal pitch class (`C=0, G=1, F=-1, F#=6, Bb=-2`)."""
    upStep = step.strip().upper()
    if upStep not in _STEP_TO_BASE_TPC:
        raise ValueError(f"Invalid MusicXML pitch step: {step!r}")
    return _STEP_TO_BASE_TPC[upStep] + 7 * int(round(float(alter)))


@dataclass(frozen=True)
class PartMetadata:
    partId: str
    name: str
    instrumentSound: str
    midiProgram: int | None
    transposeChromatic: int
    transposeOctaveChange: int
    staves: int


@dataclass(frozen=True)
class KeySigMark:
    partId: str
    measureNumber: int
    onsetQuarter: Fraction
    fifths: int
    mode: str


@dataclass(frozen=True)
class TimeSigMark:
    partId: str
    measureNumber: int
    onsetQuarter: Fraction
    beats: int
    beatType: int


@dataclass(frozen=True)
class ClefMark:
    partId: str
    staff: int
    measureNumber: int
    onsetQuarter: Fraction
    sign: str
    line: int
    octaveChange: int


@dataclass(frozen=True)
class DirectionMark:
    partId: str
    staff: int
    measureNumber: int
    onsetQuarter: Fraction
    kind: str  # "dynamic" | "wedge" | "pedal" | "octave_shift" | "words" | "tempo"
    value: str
    hidden: bool = False


@dataclass(frozen=True)
class RationalNote:
    partId: str
    staff: int
    voice: int
    measureNumber: int
    onsetQuarter: Fraction
    durationQuarter: Fraction
    measureOffsetQuarter: Fraction
    isGrace: bool
    graceSlash: bool
    isChord: bool
    isUnpitched: bool
    midiPitch: int | None
    step: str | None
    alter: float
    octave: int | None
    tpc: int | None
    noteType: str
    dots: int
    tupletActual: int
    tupletNormal: int
    tieStart: bool
    tieStop: bool
    slurStarts: tuple[int, ...]
    slurStops: tuple[int, ...]
    articulations: tuple[str, ...]
    ornaments: tuple[str, ...]
    technicals: tuple[str, ...]
    hasFermata: bool
    arpeggiateDirection: str | None
    velocityPct: float | None


@dataclass(frozen=True)
class RationalScore:
    sourcePath: str
    title: str
    composer: str
    parts: tuple[PartMetadata, ...]
    totalMeasures: int
    notes: tuple[RationalNote, ...]
    keyChanges: tuple[KeySigMark, ...]
    timeChanges: tuple[TimeSigMark, ...]
    clefChanges: tuple[ClefMark, ...]
    directions: tuple[DirectionMark, ...]
    measureDurationsQuarter: dict[tuple[str, int], Fraction]
    expectedMeasureDurationsQuarter: dict[tuple[str, int], Fraction]


@dataclass(frozen=True)
class ScoreQualityReport:
    tier: str  # "gold" | "silver" | "reject"
    totalNotes: int
    totalMeasures: int
    durationIntegrityRatio: float
    dynamicDensityPerBar: float
    slurDensityPerNote: float
    articulationDensityPerNote: float
    hasFlatSpellingVariety: bool
    reasons: tuple[str, ...]


def _loadXmlRootFromPath(path: Path) -> ET.Element:
    if not path.is_file():
        raise FileNotFoundError(f"Score file not found: {path}")
    suf = path.suffix.lower()
    if suf == ".mxl":
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            targetName: str | None = None
            if "META-INF/container.xml" in names:
                cRoot = ET.fromstring(zf.read("META-INF/container.xml"))
                for elem in cRoot.iter():
                    if _localTag(elem.tag) == "rootfile" and elem.attrib.get("full-path"):
                        cand = elem.attrib["full-path"].strip()
                        if cand in names:
                            targetName = cand
                            break
            if targetName is None:
                xmlNames = [n for n in names if n.lower().endswith((".musicxml", ".xml")) and not n.startswith("META-INF/")]
                if not xmlNames:
                    raise ValueError(f"No MusicXML root file found inside archive: {path}")
                targetName = xmlNames[0]
            return ET.fromstring(zf.read(targetName))
    return ET.parse(path).getroot()


def _parseHeaderMetadata(root: ET.Element) -> tuple[str, str]:
    title = ""
    workEl = _childByTag(root, "work")
    if workEl is not None:
        title = _childText(workEl, "work-title") or ""
    if not title:
        title = _childText(root, "movement-title") or ""
    composer = ""
    idEl = _childByTag(root, "identification")
    if idEl is not None:
        for cr in _childrenByTag(idEl, "creator"):
            if cr.attrib.get("type", "").strip().lower() == "composer" and cr.text:
                composer = cr.text.strip()
                break
        if not composer:
            for cr in _childrenByTag(idEl, "creator"):
                if cr.text and cr.text.strip():
                    composer = cr.text.strip()
                    break
    return title, composer


def _parsePartList(root: ET.Element) -> dict[str, tuple[str, str, int | None]]:
    out: dict[str, tuple[str, str, int | None]] = {}
    plEl = _childByTag(root, "part-list")
    if plEl is None:
        return out
    for sp in _childrenByTag(plEl, "score-part"):
        pid = sp.attrib.get("id", "").strip()
        if not pid:
            continue
        name = _childText(sp, "part-name") or pid
        sound = ""
        si = _childByTag(sp, "score-instrument")
        if si is not None:
            sound = _childText(si, "instrument-sound") or ""
        prog: int | None = None
        mi = _childByTag(sp, "midi-instrument")
        if mi is not None:
            pTxt = _childText(mi, "midi-program")
            if pTxt and pTxt.lstrip("-").isdigit():
                prog = int(pTxt)
        out[pid] = (name, sound, prog)
    return out


def _parseIntOrDefault(txt: str | None, default: int) -> int:
    if txt is None:
        return default
    try:
        return int(round(float(txt)))
    except ValueError:
        return default


def _parseFloatOrDefault(txt: str | None, default: float) -> float:
    if txt is None:
        return default
    try:
        val = float(txt)
        return val if math.isfinite(val) else default
    except ValueError:
        return default


def _parseNotations(
    noteEl: ET.Element,
) -> tuple[bool, bool, tuple[int, ...], tuple[int, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...], bool, str | None]:
    tieStart = False
    tieStop = False
    for tEl in _childrenByTag(noteEl, "tie"):
        tType = tEl.attrib.get("type", "").strip().lower()
        if tType == "start":
            tieStart = True
        elif tType == "stop":
            tieStop = True

    slurStarts: list[int] = []
    slurStops: list[int] = []
    arts: list[str] = []
    orns: list[str] = []
    techs: list[str] = []
    hasFermata = False
    arpDir: str | None = None

    for notEl in _childrenByTag(noteEl, "notations"):
        for ch in notEl:
            tag = _localTag(ch.tag)
            if tag == "tied":
                tt = ch.attrib.get("type", "").strip().lower()
                if tt == "start":
                    tieStart = True
                elif tt == "stop":
                    tieStop = True
            elif tag == "slur":
                st = ch.attrib.get("type", "").strip().lower()
                sNum = _parseIntOrDefault(ch.attrib.get("number"), 1)
                if st == "start":
                    slurStarts.append(sNum)
                elif st == "stop":
                    slurStops.append(sNum)
            elif tag == "fermata":
                hasFermata = True
            elif tag == "arpeggiate":
                dAttr = ch.attrib.get("direction", "").strip().lower()
                arpDir = dAttr if dAttr in ("up", "down") else "up"
            elif tag == "glissando" or tag == "slide":
                if tag not in orns:
                    orns.append(tag)
            elif tag == "articulations":
                for aCh in ch:
                    aTag = _localTag(aCh.tag)
                    if aTag in _ARTICULATION_TAGS and aTag not in arts:
                        arts.append(aTag)
            elif tag == "ornaments":
                for oCh in ch:
                    oTag = _localTag(oCh.tag)
                    if oTag in _ORNAMENT_TAGS and oTag not in orns:
                        orns.append(oTag)
            elif tag == "technical":
                for tcCh in ch:
                    tcTag = _localTag(tcCh.tag)
                    if tcTag in _TECHNICAL_TAGS and tcTag not in techs:
                        techs.append(tcTag)
    return (
        tieStart,
        tieStop,
        tuple(slurStarts),
        tuple(slurStops),
        tuple(arts),
        tuple(orns),
        tuple(techs),
        hasFermata,
        arpDir,
    )


def _parseDirectionMarks(
    dirEl: ET.Element,
    pid: str,
    mNum: int,
    baseQuarter: Fraction,
    divisions: int,
) -> list[DirectionMark]:
    marks: list[DirectionMark] = []
    staff = max(1, _parseIntOrDefault(_childText(dirEl, "staff"), 1))
    offDivs = _parseIntOrDefault(_childText(dirEl, "offset"), 0)
    onsetQ = max(Fraction(0), baseQuarter + Fraction(offDivs, max(1, divisions)))
    dirHidden = dirEl.attrib.get("print-object", "").strip().lower() == "no"

    for dt in _childrenByTag(dirEl, "direction-type"):
        for ch in dt:
            tag = _localTag(ch.tag)
            hidden = dirHidden or (ch.attrib.get("print-object", "").strip().lower() == "no")
            if tag == "dynamics":
                for dCh in ch:
                    dTag = _localTag(dCh.tag).lower()
                    if dTag in _KNOWN_DYNAMICS:
                        marks.append(DirectionMark(pid, staff, mNum, onsetQ, "dynamic", dTag, hidden=hidden))
                    elif dTag == "other-dynamics" and dCh.text and dCh.text.strip():
                        marks.append(DirectionMark(pid, staff, mNum, onsetQ, "dynamic", dCh.text.strip().lower(), hidden=hidden))
            elif tag == "wedge":
                wType = ch.attrib.get("type", "").strip().lower()
                if wType:
                    marks.append(DirectionMark(pid, staff, mNum, onsetQ, "wedge", wType, hidden=hidden))
            elif tag == "pedal":
                pType = ch.attrib.get("type", "").strip().lower()
                if pType:
                    marks.append(DirectionMark(pid, staff, mNum, onsetQ, "pedal", pType, hidden=hidden))
            elif tag == "octave-shift":
                oType = ch.attrib.get("type", "").strip().lower()
                oSize = ch.attrib.get("size", "8").strip()
                if oType:
                    marks.append(DirectionMark(pid, staff, mNum, onsetQ, "octave_shift", f"{oType}:{oSize}", hidden=hidden))
            elif tag == "words" and ch.text and ch.text.strip():
                marks.append(DirectionMark(pid, staff, mNum, onsetQ, "words", ch.text.strip(), hidden=hidden))

    snd = _childByTag(dirEl, "sound")
    if snd is not None and snd.attrib.get("tempo"):
        bpm = _parseFloatOrDefault(snd.attrib.get("tempo"), 0.0)
        if bpm > 0.0:
            marks.append(DirectionMark(pid, staff, mNum, onsetQ, "tempo", f"{bpm:.2f}", hidden=True))
    return marks


def extractRationalMusicxml(path: str | Path, maxMeasures: int | None = None) -> RationalScore:
    """Parse MusicXML / MXL into exact rational-time notation events with zero spelling/tuplet/voice loss."""
    srcPath = Path(path)
    root = _loadXmlRootFromPath(srcPath)
    if _localTag(root.tag) != "score-partwise":
        raise ValueError(f"Unsupported MusicXML root tag {_localTag(root.tag)!r} in {srcPath} (expected score-partwise)")

    title, composer = _parseHeaderMetadata(root)
    partMetaRaw = _parsePartList(root)
    partEls = _childrenByTag(root, "part")
    if not partEls:
        raise ValueError(f"No <part> elements found in {srcPath}")

    partsOut: list[PartMetadata] = []
    notesOut: list[RationalNote] = []
    keysOut: list[KeySigMark] = []
    timesOut: list[TimeSigMark] = []
    clefsOut: list[ClefMark] = []
    dirsOut: list[DirectionMark] = []
    measDurs: dict[tuple[str, int], Fraction] = {}
    expMeasDurs: dict[tuple[str, int], Fraction] = {}
    maxM = 0

    for pIdx, partEl in enumerate(partEls, start=1):
        pid = partEl.attrib.get("id", f"P{pIdx}").strip() or f"P{pIdx}"
        pName, pSound, pProg = partMetaRaw.get(pid, (pid, "", None))
        divisions = 1
        curBeats = 4
        curBeatType = 4
        transChrom = 0
        transOct = 0
        nStaves = 1
        cumQuarter = Fraction(0)

        measures = _childrenByTag(partEl, "measure")
        if maxMeasures is not None:
            measures = measures[: max(0, int(maxMeasures))]
        maxM = max(maxM, len(measures))

        for mIdx, mEl in enumerate(measures, start=1):
            cursorDivs = 0
            lastOnsetDivs = 0
            maxCursorDivs = 0
            for ch in mEl:
                tag = _localTag(ch.tag)
                if tag == "attributes":
                    divTxt = _childText(ch, "divisions")
                    if divTxt is not None:
                        newDiv = _parseIntOrDefault(divTxt, divisions)
                        if newDiv <= 0:
                            raise ValueError(f"Invalid <divisions>={divTxt!r} in {srcPath} part={pid} m={mIdx}")
                        if newDiv != divisions and cursorDivs != 0:
                            cursorDivs = int(round(cursorDivs * (newDiv / float(divisions))))
                            lastOnsetDivs = int(round(lastOnsetDivs * (newDiv / float(divisions))))
                            maxCursorDivs = int(round(maxCursorDivs * (newDiv / float(divisions))))
                        divisions = newDiv
                    stTxt = _childText(ch, "staves")
                    if stTxt is not None:
                        nStaves = max(nStaves, _parseIntOrDefault(stTxt, nStaves))
                    trEl = _childByTag(ch, "transpose")
                    if trEl is not None:
                        transChrom = _parseIntOrDefault(_childText(trEl, "chromatic"), transChrom)
                        transOct = _parseIntOrDefault(_childText(trEl, "octave-change"), transOct)
                    attrQ = cumQuarter + Fraction(cursorDivs, divisions)
                    for kEl in _childrenByTag(ch, "key"):
                        fifths = _parseIntOrDefault(_childText(kEl, "fifths"), 0)
                        mode = (_childText(kEl, "mode") or "major").lower()
                        keysOut.append(KeySigMark(pid, mIdx, attrQ, fifths, mode))
                    for tEl in _childrenByTag(ch, "time"):
                        bNum = _parseIntOrDefault(_childText(tEl, "beats"), curBeats)
                        bDen = _parseIntOrDefault(_childText(tEl, "beat-type"), curBeatType)
                        if bNum > 0 and bDen > 0:
                            curBeats, curBeatType = bNum, bDen
                            timesOut.append(TimeSigMark(pid, mIdx, attrQ, bNum, bDen))
                    for cEl in _childrenByTag(ch, "clef"):
                        cStaff = max(1, _parseIntOrDefault(cEl.attrib.get("number"), 1))
                        cSign = (_childText(cEl, "sign") or "G").upper()
                        cLine = _parseIntOrDefault(_childText(cEl, "line"), 2 if cSign == "G" else 4)
                        cOct = _parseIntOrDefault(_childText(cEl, "clef-octave-change"), 0)
                        clefsOut.append(ClefMark(pid, cStaff, mIdx, attrQ, cSign, cLine, cOct))
                elif tag == "backup":
                    durD = max(0, _parseIntOrDefault(_childText(ch, "duration"), 0))
                    cursorDivs = max(0, cursorDivs - durD)
                elif tag == "forward":
                    durD = max(0, _parseIntOrDefault(_childText(ch, "duration"), 0))
                    cursorDivs += durD
                    maxCursorDivs = max(maxCursorDivs, cursorDivs)
                elif tag == "direction":
                    dirsOut.extend(_parseDirectionMarks(ch, pid, mIdx, cumQuarter + Fraction(cursorDivs, divisions), divisions))
                elif tag == "sound" and ch.attrib.get("tempo"):
                    bpm = _parseFloatOrDefault(ch.attrib.get("tempo"), 0.0)
                    if bpm > 0.0:
                        dirsOut.append(
                            DirectionMark(pid, 1, mIdx, cumQuarter + Fraction(cursorDivs, divisions), "tempo", f"{bpm:.2f}", hidden=True)
                        )
                elif tag == "note":
                    isGrace = _childByTag(ch, "grace") is not None
                    graceEl = _childByTag(ch, "grace")
                    graceSlash = bool(graceEl is not None and graceEl.attrib.get("slash", "").strip().lower() == "yes")
                    isChord = _childByTag(ch, "chord") is not None
                    isRest = _childByTag(ch, "rest") is not None
                    durD = 0 if isGrace else max(0, _parseIntOrDefault(_childText(ch, "duration"), 0))
                    noteStartDivs = lastOnsetDivs if isChord else cursorDivs
                    if not isChord and not isGrace:
                        lastOnsetDivs = cursorDivs
                        cursorDivs += durD
                        maxCursorDivs = max(maxCursorDivs, cursorDivs)
                    if isRest:
                        continue

                    voice = max(1, _parseIntOrDefault(_childText(ch, "voice"), 1))
                    staff = max(1, _parseIntOrDefault(_childText(ch, "staff"), 1))
                    nStaves = max(nStaves, staff)
                    pitchEl = _childByTag(ch, "pitch")
                    unpEl = _childByTag(ch, "unpitched")
                    isUnpitched = unpEl is not None and pitchEl is None
                    step: str | None = None
                    alter = 0.0
                    octave: int | None = None
                    midiPitch: int | None = None
                    tpc: int | None = None
                    if pitchEl is not None:
                        rawStep = (_childText(pitchEl, "step") or "C").upper()
                        if rawStep in _STEP_TO_PC:
                            step = rawStep
                            alter = _parseFloatOrDefault(_childText(pitchEl, "alter"), 0.0)
                            octave = _parseIntOrDefault(_childText(pitchEl, "octave"), 4)
                            midiPitch = int(round((octave + 1) * 12 + _STEP_TO_PC[step] + alter))
                            tpc = pitchToLineOfFifthsTpc(step, alter)
                    elif unpEl is not None:
                        step = (_childText(unpEl, "display-step") or "C").upper()
                        octave = _parseIntOrDefault(_childText(unpEl, "display-octave"), 4)

                    noteType = _childText(ch, "type") or ""
                    dots = len(_childrenByTag(ch, "dot"))
                    tmEl = _childByTag(ch, "time-modification")
                    tAct = _parseIntOrDefault(_childText(tmEl, "actual-notes"), 1) if tmEl is not None else 1
                    tNorm = _parseIntOrDefault(_childText(tmEl, "normal-notes"), 1) if tmEl is not None else 1
                    dynAttr = ch.attrib.get("dynamics")
                    velPct = _parseFloatOrDefault(dynAttr, -1.0) if dynAttr is not None else -1.0
                    (
                        tieStart, tieStop, slurStarts, slurStops,
                        arts, orns, techs, hasFermata, arpDir,
                    ) = _parseNotations(ch)

                    mOffQ = Fraction(noteStartDivs, divisions)
                    notesOut.append(
                        RationalNote(
                            partId=pid,
                            staff=staff,
                            voice=voice,
                            measureNumber=mIdx,
                            onsetQuarter=cumQuarter + mOffQ,
                            durationQuarter=Fraction(durD, divisions),
                            measureOffsetQuarter=mOffQ,
                            isGrace=isGrace,
                            graceSlash=graceSlash,
                            isChord=isChord,
                            isUnpitched=isUnpitched,
                            midiPitch=midiPitch,
                            step=step,
                            alter=alter,
                            octave=octave,
                            tpc=tpc,
                            noteType=noteType,
                            dots=dots,
                            tupletActual=max(1, tAct),
                            tupletNormal=max(1, tNorm),
                            tieStart=tieStart,
                            tieStop=tieStop,
                            slurStarts=slurStarts,
                            slurStops=slurStops,
                            articulations=arts,
                            ornaments=orns,
                            technicals=techs,
                            hasFermata=hasFermata,
                            arpeggiateDirection=arpDir,
                            velocityPct=velPct if velPct > 0.0 else None,
                        )
                    )

            expQ = Fraction(curBeats * 4, curBeatType)
            obsQ = Fraction(maxCursorDivs, divisions) if maxCursorDivs > 0 else expQ
            measDurs[(pid, mIdx)] = obsQ
            expMeasDurs[(pid, mIdx)] = expQ
            cumQuarter += obsQ

        partsOut.append(PartMetadata(pid, pName, pSound, pProg, transChrom, transOct, nStaves))

    return RationalScore(
        sourcePath=str(srcPath),
        title=title,
        composer=composer,
        parts=tuple(partsOut),
        totalMeasures=maxM,
        notes=tuple(notesOut),
        keyChanges=tuple(keysOut),
        timeChanges=tuple(timesOut),
        clefChanges=tuple(clefsOut),
        directions=tuple(dirsOut),
        measureDurationsQuarter=measDurs,
        expectedMeasureDurationsQuarter=expMeasDurs,
    )


def extractNotePairsForMinHash(score: RationalScore) -> list[tuple[int, float]]:
    """Project pitched non-grace, non-tie-continuation notes into `(midiPitch, onsetQuarter)` for `CorpusCatalog` MinHash."""
    return [
        (int(n.midiPitch), float(n.onsetQuarter))
        for n in score.notes
        if (not n.isGrace) and (not n.tieStop) and (not n.isUnpitched) and (n.midiPitch is not None)
    ]


def evaluateScoreEngravingQuality(score: RationalScore) -> ScoreQualityReport:
    """Classify a parsed `RationalScore` as `'gold'`, `'silver'`, or `'reject'` to block amateur MIDI-import poisoning."""
    reasons: list[str] = []
    nNotes = len(score.notes)
    nBars = score.totalMeasures
    if nBars < 4 or nNotes < 16:
        reasons.append("too_short")

    # Measure duration integrity excluding Bar 1 (anacrusis) and final bar (incomplete closing bar)
    interiorKeys = [k for k in score.measureDurationsQuarter if 1 < k[1] < nBars]
    checkKeys = interiorKeys if interiorKeys else list(score.measureDurationsQuarter.keys())
    exactCount = sum(
        1 for k in checkKeys
        if score.measureDurationsQuarter[k] == score.expectedMeasureDurationsQuarter[k]
    )
    durRatio = float(exactCount) / float(max(1, len(checkKeys)))
    if durRatio < 0.90:
        reasons.append(f"broken_measure_durations:{durRatio:.3f}")

    # Detect sharp-only MIDI-export bias: chromatic altered notes in flat-key or rich scores with zero flats
    alteredNotes = [n for n in score.notes if (not n.isUnpitched) and abs(n.alter) >= 1.0]
    flatAlters = sum(1 for n in alteredNotes if n.alter < 0.0)
    flatKeyBars = sum(1 for k in score.keyChanges if k.fifths < 0)
    hasFlatVariety = (flatAlters > 0) or (len(alteredNotes) < 20 and flatKeyBars == 0)
    if flatKeyBars > 0 and len(alteredNotes) >= 20 and flatAlters == 0:
        reasons.append("sharp_only_midi_export_bias")

    visDyns = sum(1 for d in score.directions if d.kind == "dynamic" and not d.hidden)
    dynPerBar = float(visDyns) / float(max(1, nBars))
    slurNotes = sum(1 for n in score.notes if n.slurStarts or n.slurStops)
    slurPerNote = float(slurNotes) / float(max(1, nNotes))
    artNotes = sum(1 for n in score.notes if n.articulations or n.ornaments or n.technicals or n.arpeggiateDirection)
    artPerNote = float(artNotes) / float(max(1, nNotes))

    # Reject completely unnotated raw MIDI dumps (0 dynamics, 0 slurs, 0 articulations across >=16 bars)
    if nBars >= 16 and visDyns == 0 and slurNotes == 0 and artNotes == 0:
        reasons.append("unnotated_bare_midi_dump")

    if reasons:
        tier = "reject"
    elif durRatio >= 0.95 and (visDyns >= 2 or slurNotes >= 4 or artNotes >= 4):
        tier = "gold"
    else:
        tier = "silver"

    return ScoreQualityReport(
        tier=tier,
        totalNotes=nNotes,
        totalMeasures=nBars,
        durationIntegrityRatio=round(durRatio, 4),
        dynamicDensityPerBar=round(dynPerBar, 4),
        slurDensityPerNote=round(slurPerNote, 4),
        articulationDensityPerNote=round(artPerNote, 4),
        hasFlatSpellingVariety=hasFlatVariety,
        reasons=tuple(reasons),
    )
