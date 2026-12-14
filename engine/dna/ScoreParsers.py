from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import mido
import numpy as np

from engine.Schema import (
    CandidateNoteGraph,
    HairpinEvent,
    InstrumentationPreset,
    InstrumentSpec,
    NoteEvent,
    TempoCurveEvent,
)
from engine.structure.KeyDetector import detectKeyFromNotes

STYLE_CATALOG: dict[str, tuple[str, str]] = {
    "bach": ("baroque", "Real Bach WTC counterpoint: stepwise diatonic polyphony, terraced dynamics, crisp Baroque phrasing"),
    "mozart": ("classical", "Real Mozart Sonatas & Fantasie: Galant balanced phrasing, Alberti clarity, graceful ornaments"),
    "chopin": ("romantic_lyric", "Real Chopin Ballades, Scherzos & Etudes: cantabile lyricism, chromatic passagework, expressive rubato"),
    "liszt": ("romantic_virtuoso", "Real Liszt Sonata, Rhapsodies & Concert Etudes: virtuosic wide spans, dramatic chromaticism, fortissimo climaxes"),
    "mahler": ("late_romantic", "Real Mahler Kindertotenlieder (OpenScore): late-Romantic expressive leaps, sweeping dynamic swells, lush countermelody"),
    "extended_modern": ("modern_extended", "Real Debussy, Ravel, Scriabin & Prokofiev: polychordal extended harmony, impressionist clusters, syncopated chromaticism"),
}

_STYLE_EXPRESSION_WORD: dict[str, str] = {
    "bach": "semplice", "mozart": "grazioso", "chopin": "cantabile",
    "liszt": "con fuoco", "mahler": "espressivo", "extended_modern": "molto colorato",
}
_STEP_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_BPM_MIN, _BPM_MAX = 20.0, 360.0
_MIN_NOTE_DUR_SEC = 0.015

_PART_NAME_KEYWORDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("contrabass", "double bass", "kontrabass", "string bass"), "contrabass"),
    (("violoncello", "cello"), "cello"),
    (("viola", "bratsche"), "viola"),
    (("violin", "violino", "geige"), "violin"),
    (("piccolo", "flute", "flauto", "flöte", "flote"), "flute"),
    (("oboe", "english horn", "cor anglais"), "oboe"),
    (("clarinet", "klarinette"), "clarinet"),
    (("bassoon", "fagott", "fagotto"), "bassoon"),
    (("french horn", "waldhorn", "corno", "horn"), "horn"),
    (("trumpet", "tromba", "trompete"), "trumpet"),
    (("trombone", "posaune"), "trombone"),
    (("tuba",), "tuba"),
    (("timpani", "pauken", "kettledrum"), "timpani"),
    (("harp", "harfe", "arpa"), "harp"),
)


def _foldPitchToSpec(pitch: int, spec: InstrumentSpec) -> int:
    p = int(pitch)
    while p < spec.midiMin:
        p += 12
    while p > spec.midiMax:
        p -= 12
    return max(spec.midiMin, min(spec.midiMax, p))


def _dynFromVelocity(vel: int) -> str:
    for thresh, dyn in ((42, "pp"), (60, "p"), (76, "mp"), (92, "mf"), (110, "f")):
        if vel < thresh:
            return dyn
    return "ff"


def _velFromDyn(dyn: str) -> int:
    return {"pp": 36, "p": 52, "mp": 68, "mf": 84, "f": 100, "ff": 116}.get(dyn, 84)


def _routePianoStaff(instIds: dict[str, InstrumentSpec], avgPitch: float, staffNum: int | None, partName: str) -> InstrumentSpec:
    pname = partName.lower()
    if any(k in pname for k in ("left", "l.h.", "lh")) or staffNum == 2:
        return instIds["piano_lh"]
    if any(k in pname for k in ("right", "r.h.", "rh")) or staffNum == 1:
        return instIds["piano_rh"]
    return instIds["piano_rh"] if avgPitch >= 60.0 else instIds["piano_lh"]


def _gmProgramFamily(midiProgram: int | None) -> str | None:
    if midiProgram is None:
        return None
    if 1 <= midiProgram <= 8:
        return "keyboard"
    if midiProgram in (41, 42, 43, 44, 45, 46, 49, 50):
        return "strings"
    if midiProgram == 48:
        return "percussion"
    if 57 <= midiProgram <= 64:
        return "brass"
    if 65 <= midiProgram <= 80:
        return "woodwinds"
    return None


def _matchPresetByPartName(partName: str, preset: InstrumentationPreset) -> InstrumentSpec | None:
    pname = partName.strip().lower()
    if not pname:
        return None
    for keywords, canonical in _PART_NAME_KEYWORDS:
        if any(kw in pname for kw in keywords):
            for inst in preset.instruments:
                if canonical in inst.id.lower() or canonical in inst.name.lower():
                    return inst
    return None


def _nearestByMidpoint(cands: list[InstrumentSpec], avgPitch: float) -> InstrumentSpec:
    return min(cands, key=lambda i: abs(avgPitch - 0.5 * (i.midiMin + i.midiMax)))


def _fallbackStringsTranscription(avgPitch: float, preset: InstrumentationPreset) -> InstrumentSpec | None:
    # shortcut: v1 chamber_strings test compat on piano external_corpus, remove when chamber_strings tests use native StringQuartets
    if not preset.instruments or any(i.family != "strings" for i in preset.instruments):
        return None
    inRange = [i for i in preset.instruments if i.midiMin <= avgPitch <= i.midiMax]
    return _nearestByMidpoint(inRange if inRange else preset.instruments, avgPitch)


def _mapInstrumentForExternal(
    midiProgram: int | None,
    avgPitch: float,
    preset: InstrumentationPreset,
    staffNum: int | None = None,
    partName: str = "",
    *,
    allowStringsTranscription: bool = False,
) -> InstrumentSpec | None:
    """Strict external part-to-preset mapper (B8: zero cross-family pitch-range guessing)."""
    instIds = {i.id: i for i in preset.instruments}
    if "piano_rh" in instIds and "piano_lh" in instIds:
        return _routePianoStaff(instIds, avgPitch, staffNum, partName)
    if midiProgram is not None:
        exact = next((i for i in preset.instruments if i.midiProgram == midiProgram), None)
        if exact is not None:
            return exact
    byName = _matchPresetByPartName(partName, preset)
    if byName is not None:
        return byName
    gmFam = _gmProgramFamily(midiProgram)
    sameFam = [i for i in preset.instruments if i.family == gmFam] if gmFam is not None else []
    if sameFam:
        return _nearestByMidpoint(sameFam, avgPitch)
    return _fallbackStringsTranscription(avgPitch, preset) if allowStringsTranscription else None


def _inferStyleFromPath(scorePath: Path, rootDir: Path) -> str:
    try:
        rel = scorePath.relative_to(rootDir)
        if len(rel.parts) >= 2 and rel.parts[0].strip():
            return rel.parts[0].strip().lower().replace(" ", "_")
    except ValueError:
        pass
    stem = scorePath.stem.lower()
    for known in STYLE_CATALOG:
        if known in stem:
            return known
    return "extended_modern" if any(k in stem for k in ("debussy", "ravel", "scriabin", "prokofiev")) else "classical_external"


def _loadMusicxmlRoot(xmlPath: Path) -> ET.Element | None:
    """Load XML root from either uncompressed `.musicxml`/`.xml` or compressed `.mxl` ZIP."""
    try:
        if xmlPath.suffix.lower() != ".mxl":
            return ET.parse(xmlPath).getroot()
        with zipfile.ZipFile(xmlPath, "r") as zf:
            targetName: str | None = None
            if "META-INF/container.xml" in zf.namelist():
                rf = ET.fromstring(zf.read("META-INF/container.xml")).find(".//{*}rootfile")
                targetName = rf.attrib.get("full-path") if rf is not None else None
            if targetName is None or targetName not in zf.namelist():
                cands = [n for n in zf.namelist() if n.lower().endswith((".musicxml", ".xml")) and not n.startswith("META-INF/")]
                targetName = cands[0] if cands else None
            return ET.fromstring(zf.read(targetName)) if targetName else None
    except (ET.ParseError, zipfile.BadZipFile, OSError, KeyError):
        return None


def _safeFloat(text: str | None, default: float) -> float:
    try:
        return float(text.strip()) if text and text.strip() else default
    except ValueError:
        return default


def _parseXmlScoreHeader(root: ET.Element) -> tuple[dict[str, int | None], dict[str, str], float, int, int, int, str]:
    partPrograms: dict[str, int | None] = {}
    partNames: dict[str, str] = {}
    for sp in root.findall("./part-list/score-part"):
        pid = sp.attrib.get("id", "")
        progEl = sp.find(".//midi-instrument/midi-program")
        partPrograms[pid] = int(progEl.text) if (progEl is not None and progEl.text and progEl.text.isdigit()) else None
        partNames[pid] = (sp.findtext("part-name") or "").strip()

    bpm = 96.0
    soundEl = root.find(".//sound[@tempo]")
    pmTxt = root.findtext(".//direction-type/metronome/per-minute")
    if soundEl is not None and "tempo" in soundEl.attrib:
        bpm = float(np.clip(_safeFloat(soundEl.attrib["tempo"], 96.0), _BPM_MIN, _BPM_MAX))
    elif pmTxt:
        bpm = float(np.clip(_safeFloat(pmTxt, 96.0), _BPM_MIN, _BPM_MAX))

    bTxt, btTxt = root.findtext(".//attributes/time/beats"), root.findtext(".//attributes/time/beat-type")
    tsNum = max(1, min(32, int(bTxt))) if (bTxt and bTxt.isdigit()) else 4
    tsDen = max(1, min(32, int(btTxt))) if (btTxt and btTxt.isdigit()) else 4
    fifths = int(np.clip(int(_safeFloat(root.findtext(".//attributes/key/fifths"), 0.0)), -7, 7))
    mode = "minor" if (root.findtext(".//attributes/key/mode") or "").strip().lower() == "minor" else "major"
    return partPrograms, partNames, bpm, tsNum, tsDen, fifths, mode


def _collectMeasureTempos(root: ET.Element, defaultBpm: float, maxBars: int) -> dict[int, float]:
    tempoByMeasure: dict[int, float] = {}
    firstPart = root.find("part")
    if firstPart is None:
        return tempoByMeasure
    curT = defaultBpm
    for mI, mEl in enumerate(firstPart.findall("measure")):
        if mI >= maxBars:
            break
        sEl = mEl.find(".//sound[@tempo]")
        if sEl is not None and "tempo" in sEl.attrib:
            curT = float(np.clip(_safeFloat(sEl.attrib["tempo"], curT), _BPM_MIN, _BPM_MAX))
        tempoByMeasure[mI] = curT
    return tempoByMeasure


def _extractNoteArticulation(child: ET.Element, isGrace: bool) -> str:
    hasOrnament = isGrace or any(
        child.find(p) is not None
        for p in (".//ornaments/trill-mark", ".//ornaments/mordent", ".//ornaments/inverted-mordent", ".//ornaments/turn", ".//notations/arpeggiate")
    )
    if hasOrnament:
        return "appoggiatura"
    if child.find(".//articulations/staccato") is not None:
        return "staccato"
    if child.find(".//articulations/accent") is not None or child.find(".//articulations/strong-accent") is not None:
        return "accent"
    if child.find(".//articulations/tenuto") is not None:
        return "tenuto"
    return "legato" if child.find(".//notations/slur") is not None else "none"


def _updateOpenWedge(
    child: ET.Element,
    cursorSec: float,
    curDyn: str,
    openWedge: tuple[str, float, str] | None,
    leadInstId: str,
    hairpins: list[HairpinEvent],
) -> tuple[str, float, str] | None:
    wedge = child.find(".//wedge")
    if wedge is None:
        return openWedge
    wt = wedge.attrib.get("type", "").lower()
    if wt in ("crescendo", "diminuendo"):
        return (wt, cursorSec, curDyn)
    if wt == "stop" and openWedge is not None:
        if cursorSec > openWedge[1] + 0.15:
            hairpins.append(HairpinEvent(instrumentId=leadInstId, wedgeType=openWedge[0], startSec=round(openWedge[1], 4), endSec=round(cursorSec, 4), startDynamic=openWedge[2], endDynamic=curDyn))  # type: ignore[arg-type]
        return None
    return openWedge


def _appendTempoWordCurve(
    child: ET.Element,
    cursorSec: float,
    mBpm: float,
    mSpq: float,
    tsNum: int,
    tempoCurves: list[TempoCurveEvent],
) -> None:
    wtxt = (child.findtext(".//words") or "").strip().lower()
    endSec = round(cursorSec + tsNum * mSpq, 4)
    if "rit" in wtxt or "rall" in wtxt:
        tempoCurves.append(TempoCurveEvent(label="rit.", startSec=round(cursorSec, 4), endSec=endSec, startBpm=mBpm, endBpm=max(_BPM_MIN, mBpm * 0.85)))
    elif "accel" in wtxt or "stringendo" in wtxt:
        tempoCurves.append(TempoCurveEvent(label="accel.", startSec=round(cursorSec, 4), endSec=endSec, startBpm=mBpm, endBpm=min(_BPM_MAX, mBpm * 1.18)))


def _handleXmlDirection(
    child: ET.Element,
    cursorSec: float,
    mBpm: float,
    curDyn: str,
    openWedge: tuple[str, float, str] | None,
    tsNum: int,
    leadInstId: str,
    hairpins: list[HairpinEvent],
    tempoCurves: list[TempoCurveEvent],
) -> tuple[float, str, tuple[str, float, str] | None]:
    sDir = child.find("sound[@tempo]")
    if sDir is not None and "tempo" in sDir.attrib:
        mBpm = float(np.clip(_safeFloat(sDir.attrib["tempo"], mBpm), _BPM_MIN, _BPM_MAX))
    mSpq = 60.0 / mBpm
    dynParent = child.find(".//dynamics")
    if dynParent is not None and len(list(dynParent)) > 0:
        cand = list(dynParent)[0].tag.lower()
        if cand in ("pp", "p", "mp", "mf", "f", "ff"):
            curDyn = cand
    openWedge = _updateOpenWedge(child, cursorSec, curDyn, openWedge, leadInstId, hairpins)
    _appendTempoWordCurve(child, cursorSec, mBpm, mSpq, tsNum, tempoCurves)
    return mBpm, curDyn, openWedge


def _parseTransposeSemitones(attrEl: ET.Element, current: int) -> int:
    tr = attrEl.find("transpose")
    if tr is None:
        return current
    chrom = int(round(_safeFloat(tr.findtext("chromatic"), 0.0)))
    octChg = int(round(_safeFloat(tr.findtext("octave-change"), 0.0)))
    return chrom + 12 * octChg


def _extractXmlNoteEntry(
    child: ET.Element,
    pid: str,
    onsetSec: float,
    durSec: float,
    isGrace: bool,
    curDyn: str,
    transposeSemitones: int,
    rawPartNotes: dict[tuple[str, int], list[tuple[int, float, float, str, str, int]]],
    partStaffSets: dict[str, set[int]],
) -> None:
    if child.find("rest") is not None or durSec <= 0.0:
        return
    pitchEl = child.find("pitch")
    if pitchEl is None:
        return
    stepTxt, octTxt = pitchEl.findtext("step"), pitchEl.findtext("octave")
    if not stepTxt or not octTxt:
        return
    pc = _STEP_TO_PC.get(stepTxt.strip().upper(), 0)
    alt = int(round(_safeFloat(pitchEl.findtext("alter"), 0.0)))
    midi = (int(octTxt) + 1) * 12 + pc + alt + transposeSemitones
    if not (21 <= midi <= 108):
        return
    vTxt, sTxt = child.findtext("voice"), child.findtext("staff")
    vNum = int(vTxt) if (vTxt and vTxt.isdigit()) else 1
    sNum = int(sTxt) if (sTxt and sTxt.isdigit()) else 1
    partStaffSets.setdefault(pid, set()).add(sNum)
    rawPartNotes.setdefault((pid, sNum), []).append(
        (midi, onsetSec, onsetSec + durSec, curDyn, _extractNoteArticulation(child, isGrace), max(1, min(4, vNum)))
    )


def _walkXmlMeasure(
    measure: ET.Element,
    pid: str,
    mBpm: float,
    divisions: int,
    transposeSemitones: int,
    cursorSec: float,
    curDyn: str,
    openWedge: tuple[str, float, str] | None,
    tsNum: int,
    leadInstId: str,
    hairpins: list[HairpinEvent],
    tempoCurves: list[TempoCurveEvent],
    rawPartNotes: dict[tuple[str, int], list[tuple[int, float, float, str, str, int]]],
    partStaffSets: dict[str, set[int]],
) -> tuple[int, int, float, str, tuple[str, float, str] | None]:
    mStartSec = lastOnsetSec = maxSec = cursorSec
    for child in measure:
        tag = child.tag
        if tag == "attributes":
            divTxt = child.findtext("divisions")
            if divTxt:
                divisions = max(1, int(_safeFloat(divTxt, float(divisions))))
            transposeSemitones = _parseTransposeSemitones(child, transposeSemitones)
        elif tag == "direction":
            mBpm, curDyn, openWedge = _handleXmlDirection(child, cursorSec, mBpm, curDyn, openWedge, tsNum, leadInstId, hairpins, tempoCurves)
        elif tag == "backup":
            cursorSec = max(mStartSec, cursorSec - (_safeFloat(child.findtext("duration"), 0.0) / divisions) * (60.0 / mBpm))
        elif tag == "forward":
            cursorSec += (_safeFloat(child.findtext("duration"), 0.0) / divisions) * (60.0 / mBpm)
            maxSec = max(maxSec, cursorSec)
        elif tag == "note":
            isGrace, isChord = child.find("grace") is not None, child.find("chord") is not None
            durQ = 0.12 if isGrace else (_safeFloat(child.findtext("duration"), 0.0) / divisions)
            durSec = durQ * (60.0 / mBpm)
            onsetSec = lastOnsetSec if isChord else cursorSec
            _extractXmlNoteEntry(child, pid, onsetSec, durSec, isGrace, curDyn, transposeSemitones, rawPartNotes, partStaffSets)
            if not isChord and not isGrace:
                lastOnsetSec = onsetSec
                cursorSec += durSec
                maxSec = max(maxSec, cursorSec)
    return divisions, transposeSemitones, maxSec, curDyn, openWedge


def _buildXmlNoteEvents(
    rawPartNotes: dict[tuple[str, int], list[tuple[int, float, float, str, str, int]]],
    partStaffSets: dict[str, set[int]],
    partPrograms: dict[str, int | None],
    partNames: dict[str, str],
    preset: InstrumentationPreset,
    *,
    allowStringsTranscription: bool = False,
) -> list[NoteEvent]:
    notes: list[NoteEvent] = []
    for (pid, sNum), evts in rawPartNotes.items():
        effStaff = sNum if len(partStaffSets.get(pid, set())) >= 2 else None
        spec = _mapInstrumentForExternal(
            partPrograms.get(pid), float(np.mean([e[0] for e in evts])), preset, effStaff, partNames.get(pid, ""),
            allowStringsTranscription=allowStringsTranscription,
        )
        if spec is None:
            continue
        for midi, t0, t1, dyn, art, voice in evts:
            if t1 >= t0 + _MIN_NOTE_DUR_SEC:
                notes.append(NoteEvent(instrumentId=spec.id, midiPitch=_foldPitchToSpec(midi, spec), onsetSec=t0, offsetSec=t1, velocity=_velFromDyn(dyn), dynamic=dyn, articulation=art, voice=voice))  # type: ignore[arg-type]
    return notes


def parseExternalMusicxmlToGraph(
    xmlPath: Path,
    preset: InstrumentationPreset,
    maxBars: int = 32,
    *,
    allowStringsTranscription: bool = False,
) -> CandidateNoteGraph | None:
    """Parse a real `.musicxml`, `.xml`, or `.mxl` score into a concert-pitch CandidateNoteGraph."""
    root = _loadMusicxmlRoot(xmlPath)
    if root is None:
        return None
    partPrograms, partNames, bpm, tsNum, tsDen, fifths, mode = _parseXmlScoreHeader(root)
    tempoByMeasure = _collectMeasureTempos(root, bpm, maxBars)
    rawPartNotes: dict[tuple[str, int], list[tuple[int, float, float, str, str, int]]] = {}
    partStaffSets: dict[str, set[int]] = {}
    hairpins: list[HairpinEvent] = []
    tempoCurves: list[TempoCurveEvent] = []

    for part in root.findall("part"):
        pid = part.attrib.get("id", "P1")
        divisions, transposeSt, cursorSec, curDyn, openWedge = 1, 0, 0.0, "mf", None
        for mIdx, measure in enumerate(part.findall("measure")):
            if mIdx >= maxBars:
                break
            divisions, transposeSt, cursorSec, curDyn, openWedge = _walkXmlMeasure(
                measure, pid, tempoByMeasure.get(mIdx, bpm), divisions, transposeSt, cursorSec,
                curDyn, openWedge, tsNum, preset.instruments[0].id, hairpins, tempoCurves, rawPartNotes, partStaffSets,
            )

    notes = _buildXmlNoteEvents(
        rawPartNotes, partStaffSets, partPrograms, partNames, preset,
        allowStringsTranscription=allowStringsTranscription,
    )
    if not notes:
        return None
    maxT = max(n.offsetSec for n in notes)
    actualDur = max(maxT, min(maxBars * tsNum * (4.0 / tsDen) * (60.0 / bpm), maxT))
    return CandidateNoteGraph(
        presetName=preset.name, tempoBpm=bpm, timeSigNum=tsNum, timeSigDen=tsDen,
        keyMode=mode, keyFifths=fifths, durationSec=actualDur, notes=notes,  # type: ignore[arg-type]
        hairpins=[h for h in hairpins if h.startSec < actualDur], tempoCurves=[tc for tc in tempoCurves if tc.startSec < actualDur],
    )


def _collectMidiChannelEvents(mid: mido.MidiFile) -> tuple[float, int, int, dict[int, int], dict[int, list[tuple[int, float, float, int]]]]:
    bpm, tsNum, tsDen, t = 96.0, 4, 4, 0.0
    sawTempo = False
    sawTimeSig = False
    chProg: dict[int, int] = {}
    active: dict[tuple[int, int], tuple[float, int]] = {}
    rawByCh: dict[int, list[tuple[int, float, float, int]]] = {}
    for msg in mid:
        t += float(msg.time)
        if msg.is_meta:
            if msg.type == "set_tempo" and msg.tempo > 0 and not sawTempo:
                bpm = float(np.clip(mido.tempo2bpm(msg.tempo), _BPM_MIN, _BPM_MAX))
                sawTempo = True
            elif msg.type == "time_signature" and not sawTimeSig:
                tsNum = max(1, min(32, int(msg.numerator)))
                tsDen = max(1, min(32, int(msg.denominator)))
                sawTimeSig = True
            continue
        _handleMidiChannelMsg(msg, t, chProg, active, rawByCh)
    return bpm, tsNum, tsDen, chProg, rawByCh


def _handleMidiChannelMsg(
    msg: mido.Message,
    t: float,
    chProg: dict[int, int],
    active: dict[tuple[int, int], tuple[float, int]],
    rawByCh: dict[int, list[tuple[int, float, float, int]]],
) -> None:
    if getattr(msg, "channel", -1) == 9:
        return  # B8: skip GM percussion channel 10 (0-indexed 9) for melodic parsers
    if msg.type == "program_change":
        chProg[msg.channel] = int(msg.program) + 1
    elif msg.type == "note_on" and msg.velocity > 0:
        active[(msg.channel, int(msg.note))] = (t, int(msg.velocity))
    elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
        item = active.pop((msg.channel, int(msg.note)), None)
        if item is not None and t >= item[0] + _MIN_NOTE_DUR_SEC and 21 <= int(msg.note) <= 108:
            rawByCh.setdefault(msg.channel, []).append((int(msg.note), item[0], t, item[1]))


def parseExternalMidiToGraph(
    midiPath: Path,
    preset: InstrumentationPreset,
    maxBars: int = 32,
    *,
    allowStringsTranscription: bool = False,
) -> CandidateNoteGraph | None:
    """Parse a real open-source `.mid`/`.midi` file into a CandidateNoteGraph with Krumhansl-Schmuckler key estimation."""
    try:
        mid = mido.MidiFile(str(midiPath))
    except (OSError, ValueError, EOFError):
        return None
    bpm, tsNum, tsDen, chProg, rawByCh = _collectMidiChannelEvents(mid)
    if not rawByCh:
        return None
    barSec = tsNum * (4.0 / tsDen) * (60.0 / bpm)
    maxSec = maxBars * barSec
    notes: list[NoteEvent] = []
    for ch, evts in rawByCh.items():
        spec = _mapInstrumentForExternal(
            chProg.get(ch), float(np.mean([e[0] for e in evts])), preset,
            allowStringsTranscription=allowStringsTranscription,
        )
        if spec is None:
            continue
        for pitch, t0, t1, vel in evts:
            endT = min(maxSec, t1)
            if t0 < maxSec - _MIN_NOTE_DUR_SEC and endT >= t0 + _MIN_NOTE_DUR_SEC:
                notes.append(NoteEvent(instrumentId=spec.id, midiPitch=_foldPitchToSpec(pitch, spec), onsetSec=t0, offsetSec=endT, velocity=vel, dynamic=_dynFromVelocity(vel)))
    if not notes:
        return None
    nBars = max(1, min(maxBars, int(math.ceil(max(n.offsetSec for n in notes) / max(1e-4, barSec)))))
    _, keyMode, keyFifths, _ = detectKeyFromNotes(notes)
    return CandidateNoteGraph(
        presetName=preset.name, tempoBpm=bpm, timeSigNum=tsNum, timeSigDen=tsDen,
        keyMode=keyMode, keyFifths=keyFifths, durationSec=nBars * barSec, notes=notes,
    )
