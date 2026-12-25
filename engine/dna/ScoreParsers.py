from __future__ import annotations

from bisect import bisect_right
from collections import deque
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import mido
import numpy as np

from engine.dna.ScorePartRouting import _mapInstrumentForExternal
from engine.Schema import (
    _DYNAMICS_RANK, CandidateNoteGraph, HairpinEvent, InstrumentationPreset, InstrumentSpec,
    NoteEvent, TempoChangeEvent, TempoCurveEvent,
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
_BEAT_UNIT_Q = {"whole": 4.0, "half": 2.0, "quarter": 1.0, "eighth": 0.5, "16th": 0.25}
_VALID_DYNS = frozenset(("ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"))
_DYN_NORM_MAP = {"ppp": "pp", "fff": "ff"}
_RIT_PAT = re.compile(r"\b(?:rit(?:ardando|enuto)?|rall(?:entando)?)\b\.?", re.IGNORECASE)
_ACCEL_PAT = re.compile(r"\b(?:accel(?:erando)?|stringendo)\b\.?", re.IGNORECASE)
_BPM_MIN, _BPM_MAX, _MIN_NOTE_DUR_SEC = 20.0, 360.0, 0.015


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
    return {"ppp": 24, "pp": 36, "p": 52, "mp": 68, "mf": 84, "f": 100, "ff": 116, "fff": 124}.get(dyn, 84)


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


def _stripXmlNamespaces(root: ET.Element) -> ET.Element:
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
        if any("}" in k for k in el.attrib):
            el.attrib = {k.split("}", 1)[1] if "}" in k else k: v for k, v in el.attrib.items()}
    return root


def _resolveMxlTarget(zf: zipfile.ZipFile) -> str | None:
    names = zf.namelist()
    lowerMap = {n.lower(): n for n in names}
    containerKey = lowerMap.get("meta-inf/container.xml")
    if containerKey is not None:
        rf = ET.fromstring(zf.read(containerKey)).find(".//{*}rootfile")
        rawTarget = rf.attrib.get("full-path") if rf is not None else None
        if rawTarget:
            return rawTarget if rawTarget in names else lowerMap.get(rawTarget.lower())
    cands = [n for n in names if n.lower().endswith((".musicxml", ".xml")) and not n.lower().startswith("meta-inf/")]
    return cands[0] if cands else None


def _loadMusicxmlRoot(xmlPath: Path) -> ET.Element | None:
    """Load XML root from `.musicxml`/`.xml`/`.mxl` and strip XML namespaces cleanly."""
    try:
        if xmlPath.suffix.lower() != ".mxl":
            return _stripXmlNamespaces(ET.parse(xmlPath).getroot())
        with zipfile.ZipFile(xmlPath, "r") as zf:
            target = _resolveMxlTarget(zf)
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


def _parseXmlScoreHeader(root: ET.Element) -> tuple[dict[str, int | None], dict[str, str], float, int, int, int, str]:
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
        unit = (met.findtext("beat-unit") or "quarter").strip().lower()
        mult = _BEAT_UNIT_Q.get(unit, 1.0) * (1.5 if met.find("beat-unit-dot") is not None else 1.0)
        bpm = float(np.clip(_safeFloat(met.findtext("per-minute"), 96.0) * mult, _BPM_MIN, _BPM_MAX))

    tsNum = max(1, min(32, _safeInt(root.findtext(".//attributes/time/beats"), 4)))
    tsDen = max(1, min(32, _safeInt(root.findtext(".//attributes/time/beat-type"), 4)))
    fifths = int(np.clip(_safeInt(root.findtext(".//attributes/key/fifths"), 0), -7, 7))
    mode = "minor" if (root.findtext(".//attributes/key/mode") or "").strip().lower() == "minor" else "major"
    return partPrograms, partNames, bpm, tsNum, tsDen, fifths, mode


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


def _extractNoteArticulation(child: ET.Element, isGrace: bool) -> str:
    if isGrace or any(child.find(p) is not None for p in (".//ornaments/trill-mark", ".//ornaments/mordent", ".//ornaments/inverted-mordent", ".//ornaments/turn")):
        return "appoggiatura"
    if child.find(".//articulations/staccato") is not None:
        return "staccato"
    if child.find(".//articulations/accent") is not None or child.find(".//articulations/strong-accent") is not None:
        return "accent"
    if child.find(".//articulations/tenuto") is not None:
        return "tenuto"
    return "legato" if child.find(".//notations/slur") is not None else "none"


def _updateOpenWedge(child: ET.Element, pid: str, cursorSec: float, curDyn: str, openWedges: dict[tuple[str, int, str], tuple[str, float, str]], rawHairpins: list[tuple[str, int, str, float, float, str, str]]) -> None:
    wedge = child.find(".//wedge")
    if wedge is None:
        return
    wt = wedge.attrib.get("type", "").lower()
    sNum = max(1, _safeInt(child.findtext("staff"), 1))
    key = (pid, sNum, wedge.attrib.get("number", "1").strip() or "1")
    if wt in ("crescendo", "diminuendo"):
        openWedges[key] = (wt, cursorSec, curDyn)
    elif wt == "stop":
        opened = openWedges.pop(key, None)
        if opened is None:
            alt = next((k for k in openWedges if k[0] == pid and k[1] == sNum), None)
            opened = openWedges.pop(alt, None) if alt is not None else None
        if opened is not None and cursorSec > opened[1] + 0.15:
            rawHairpins.append((pid, sNum, opened[0], round(opened[1], 4), round(cursorSec, 4), opened[2], curDyn))


def _appendTempoWordCurve(child: ET.Element, cursorSec: float, mBpm: float, barQuarters: float, tempoCurves: list[TempoCurveEvent]) -> None:
    wtxt = (child.findtext(".//words") or "").strip()
    if not wtxt:
        return
    endSec = round(cursorSec + barQuarters * (60.0 / mBpm), 4)
    if _RIT_PAT.search(wtxt):
        tempoCurves.append(TempoCurveEvent(label="rit.", startSec=round(cursorSec, 4), endSec=endSec, startBpm=mBpm, endBpm=max(_BPM_MIN, mBpm * 0.85)))
    elif _ACCEL_PAT.search(wtxt):
        tempoCurves.append(TempoCurveEvent(label="accel.", startSec=round(cursorSec, 4), endSec=endSec, startBpm=mBpm, endBpm=min(_BPM_MAX, mBpm * 1.18)))


def _handleXmlDirection(child: ET.Element, pid: str, cursorSec: float, mBpm: float, curDyn: str, staffDyns: dict[int, str], barQuarters: float, openWedges: dict[tuple[str, int, str], tuple[str, float, str]], rawHairpins: list[tuple[str, int, str, float, float, str, str]], tempoCurves: list[TempoCurveEvent]) -> tuple[float, str, bool]:
    changed = False
    sDir = child.find("sound[@tempo]")
    if sDir is not None and "tempo" in sDir.attrib:
        newBpm = float(np.clip(_safeFloat(sDir.attrib["tempo"], mBpm), _BPM_MIN, _BPM_MAX))
        changed = abs(newBpm - mBpm) > 1e-4
        mBpm = newBpm
    sNum = max(1, _safeInt(child.findtext("staff"), 1))
    dynParent = child.find(".//dynamics")
    if dynParent is not None and len(list(dynParent)) > 0:
        cand = list(dynParent)[0].tag.lower()
        if cand in _VALID_DYNS:
            curDyn = _DYN_NORM_MAP.get(cand, cand)
            staffDyns[sNum] = curDyn
    _updateOpenWedge(child, pid, cursorSec, staffDyns.get(sNum, curDyn), openWedges, rawHairpins)
    _appendTempoWordCurve(child, cursorSec, mBpm, barQuarters, tempoCurves)
    return mBpm, curDyn, changed


def _applyXmlAttributes(attrEl: ET.Element, divisions: int, transposeSt: int, barQuarters: float) -> tuple[int, int, float]:
    divTxt = attrEl.findtext("divisions")
    if divTxt:
        divisions = max(1, _safeInt(divTxt, divisions))
    bTxt, btTxt = attrEl.findtext("time/beats"), attrEl.findtext("time/beat-type")
    if bTxt and btTxt:
        barQuarters = max(1, min(32, _safeInt(bTxt, 4))) * (4.0 / max(1, min(32, _safeInt(btTxt, 4))))
    tr = attrEl.find("transpose")
    if tr is not None:
        transposeSt = _safeInt(tr.findtext("chromatic"), 0) + 12 * _safeInt(tr.findtext("octave-change"), 0)
    return divisions, transposeSt, barQuarters


def _extendTiedXmlNote(bucket: list[tuple[int, float, float, str, str, int]], midi: int, vClamped: int, onsetSec: float, endSec: float) -> bool:
    for idx in range(len(bucket) - 1, max(-1, len(bucket) - 64), -1):
        pm, t0, t1, dyn, art, pv = bucket[idx]
        if pm == midi and pv == vClamped and abs(t1 - onsetSec) <= 0.03:
            bucket[idx] = (pm, t0, max(t1, endSec), dyn, art, pv)
            return True
    return False


def _extractXmlNoteEntry(child: ET.Element, pid: str, onsetSec: float, durSec: float, isGrace: bool, curDyn: str, transposeSt: int, rawPartNotes: dict[tuple[str, int], list[tuple[int, float, float, str, str, int]]], partStaffSets: dict[str, set[int]]) -> None:
    if child.find("rest") is not None or durSec <= 0.0:
        return
    pitchEl = child.find("pitch")
    stepTxt = pitchEl.findtext("step") if pitchEl is not None else None
    octVal = _safeInt(pitchEl.findtext("octave") if pitchEl is not None else None, -999)
    if not stepTxt or not (-2 <= octVal <= 10):
        return
    midi = (octVal + 1) * 12 + _STEP_TO_PC.get(stepTxt.strip().upper(), 0) + _safeInt(pitchEl.findtext("alter"), 0) + transposeSt  # type: ignore[union-attr]
    if not (21 <= midi <= 108):
        return
    sNum = max(1, _safeInt(child.findtext("staff"), 1))
    vClamped = max(1, min(4, _safeInt(child.findtext("voice"), 1)))
    partStaffSets.setdefault(pid, set()).add(sNum)
    bucket = rawPartNotes.setdefault((pid, sNum), [])
    isTieStop = any(t.attrib.get("type") == "stop" for t in child.findall("tie"))
    if isTieStop and _extendTiedXmlNote(bucket, midi, vClamped, onsetSec, onsetSec + durSec):
        return
    bucket.append((midi, onsetSec, onsetSec + durSec, curDyn, _extractNoteArticulation(child, isGrace), vClamped))


def _handleXmlMeasureNote(child: ET.Element, pid: str, divisions: int, curBpm: float, mStartSec: float, cursorQ: float, lastOnsetQ: float, maxQ: float, curDyn: str, transposeSt: int, barQuarters: float, segTempos: list[tuple[float, float]], rawPartNotes: dict[tuple[str, int], list[tuple[int, float, float, str, str, int]]], partStaffSets: dict[str, set[int]]) -> tuple[float, float, float, bool]:
    isGrace, isChord = child.find("grace") is not None, child.find("chord") is not None
    restEl = child.find("rest")
    rawDur = _safeFloat(child.findtext("duration"), 0.0)
    isWholeRest = restEl is not None and (restEl.attrib.get("measure") == "yes" or rawDur <= 0.0)
    durQ = barQuarters if isWholeRest else (0.12 if isGrace else (rawDur / divisions))
    onsetQ = lastOnsetQ if isChord else cursorQ
    onsetSec = _qToSec(onsetQ, mStartSec, segTempos)
    endSec = onsetSec + durQ * (60.0 / curBpm) if isGrace else _qToSec(onsetQ + durQ, mStartSec, segTempos)
    _extractXmlNoteEntry(child, pid, onsetSec, max(0.0, endSec - onsetSec), isGrace, curDyn, transposeSt, rawPartNotes, partStaffSets)
    if not isChord and not isGrace:
        lastOnsetQ, cursorQ = onsetQ, cursorQ + durQ
        maxQ = max(maxQ, cursorQ)
    return cursorQ, lastOnsetQ, maxQ, isWholeRest


def _walkXmlMeasure(measure: ET.Element, pid: str, mBpm: float, divisions: int, transposeSt: int, mStartSec: float, curDyn: str, staffDyns: dict[int, str], barQuarters: float, openWedges: dict[tuple[str, int, str], tuple[str, float, str]], rawHairpins: list[tuple[str, int, str, float, float, str, str]], tempoCurves: list[TempoCurveEvent], rawPartNotes: dict[tuple[str, int], list[tuple[int, float, float, str, str, int]]], partStaffSets: dict[str, set[int]], baseSegTempos: list[tuple[float, float]] | None = None) -> tuple[int, int, float, str, float, list[tuple[float, float]], float]:
    cursorQ = lastOnsetQ = maxQ = 0.0
    segTempos: list[tuple[float, float]] = list(baseSegTempos) if baseSegTempos else [(0.0, mBpm)]
    curBpm, sawWholeRest = segTempos[0][1], False
    for child in measure:
        tag = child.tag
        if tag == "attributes":
            divisions, transposeSt, barQuarters = _applyXmlAttributes(child, divisions, transposeSt, barQuarters)
        elif tag == "sound" and "tempo" in child.attrib:
            curBpm = float(np.clip(_safeFloat(child.attrib["tempo"], curBpm), _BPM_MIN, _BPM_MAX))
            _recordSegTempo(segTempos, cursorQ, curBpm)
        elif tag == "direction":
            curBpm, curDyn, changed = _handleXmlDirection(child, pid, _qToSec(cursorQ, mStartSec, segTempos), curBpm, curDyn, staffDyns, barQuarters, openWedges, rawHairpins, tempoCurves)
            if changed:
                _recordSegTempo(segTempos, cursorQ, curBpm)
        elif tag == "backup":
            cursorQ = max(0.0, cursorQ - (_safeFloat(child.findtext("duration"), 0.0) / divisions))
        elif tag == "forward":
            cursorQ += _safeFloat(child.findtext("duration"), 0.0) / divisions
            maxQ = max(maxQ, cursorQ)
        elif tag == "note":
            sNum = max(1, _safeInt(child.findtext("staff"), 1))
            cursorQ, lastOnsetQ, maxQ, wRest = _handleXmlMeasureNote(child, pid, divisions, curBpm, mStartSec, cursorQ, lastOnsetQ, maxQ, staffDyns.get(sNum, curDyn), transposeSt, barQuarters, segTempos, rawPartNotes, partStaffSets)
            sawWholeRest = sawWholeRest or wRest
    finalQ = max(maxQ, barQuarters) if (sawWholeRest or maxQ <= 1e-6) else maxQ
    return divisions, transposeSt, _qToSec(finalQ, mStartSec, segTempos), curDyn, barQuarters, segTempos, finalQ


def _buildXmlNoteEvents(rawPartNotes: dict[tuple[str, int], list[tuple[int, float, float, str, str, int]]], partStaffSets: dict[str, set[int]], partPrograms: dict[str, int | None], partNames: dict[str, str], preset: InstrumentationPreset, *, allowStringsTranscription: bool = False) -> tuple[list[NoteEvent], dict[tuple[str, int], str]]:
    notes: list[NoteEvent] = []
    staffInstMap: dict[tuple[str, int], str] = {}
    for (pid, sNum), evts in rawPartNotes.items():
        effStaff = sNum if len(partStaffSets.get(pid, set())) >= 2 else None
        spec = _mapInstrumentForExternal(partPrograms.get(pid), float(np.mean([e[0] for e in evts])), preset, effStaff, partNames.get(pid, ""), allowStringsTranscription=allowStringsTranscription)
        if spec is None:
            continue
        staffInstMap[(pid, sNum)] = spec.id
        for midi, t0, t1, dyn, art, voice in evts:
            if t1 >= t0 + _MIN_NOTE_DUR_SEC:
                notes.append(NoteEvent(instrumentId=spec.id, midiPitch=_foldPitchToSpec(midi, spec), onsetSec=t0, offsetSec=t1, velocity=_velFromDyn(dyn), dynamic=dyn, articulation=art, voice=voice))  # type: ignore[arg-type]
    notes.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.midiPitch))
    return notes, staffInstMap


def _reconcileSubitoEndDyn(wt: str, d0: str, d1: str) -> str:
    r0, r1 = _DYNAMICS_RANK.get(d0, 4), _DYNAMICS_RANK.get(d1, 4)
    if (wt == "crescendo" and r1 < r0) or (wt == "diminuendo" and r1 > r0):
        return d0
    return d1


def _finalizeXmlDecorations(rawHairpins: list[tuple[str, int, str, float, float, str, str]], staffInstMap: dict[tuple[str, int], str], tempoCurves: list[TempoCurveEvent], actualDur: float) -> tuple[list[HairpinEvent], list[TempoCurveEvent]]:
    hairpins: list[HairpinEvent] = []
    for pid, sNum, wt, t0, t1, d0, d1 in rawHairpins:
        endSec = min(actualDur, t1)
        instId = (staffInstMap.get((pid, sNum)) or next((v for (p, _), v in staffInstMap.items() if p == pid), None)) if endSec > t0 else None
        if instId is not None:
            hairpins.append(HairpinEvent(instrumentId=instId, wedgeType=wt, startSec=t0, endSec=endSec, startDynamic=d0, endDynamic=_reconcileSubitoEndDyn(wt, d0, d1)))  # type: ignore[arg-type]
    seen: set[tuple[str, int]] = set()
    curves: list[TempoCurveEvent] = []
    for tc in sorted(tempoCurves, key=lambda x: (x.startSec, x.label)):
        key = (tc.label, int(round(tc.startSec * 20.0)))
        if tc.startSec < actualDur and key not in seen:
            seen.add(key)
            curves.append(tc)
    return hairpins, curves


def _recordCanonicalMeasureTimeline(mIdx: int, mStart: float, endSec: float, barQuarters: float, finalQ: float, segTempos: list[tuple[float, float]], lastLoggedBpm: float, canonStarts: dict[int, float], tempoChanges: list[TempoChangeEvent], beatTimesSec: list[float]) -> float:
    canonStarts[mIdx + 1] = endSec
    for qSeg, segBpm in segTempos:
        if abs(segBpm - lastLoggedBpm) > 1e-4:
            tempoChanges.append(TempoChangeEvent(measureNumber=mIdx + 1, timeSec=round(_qToSec(qSeg, mStart, segTempos), 4), tempoBpm=round(segBpm, 3)))
            lastLoggedBpm = segBpm
    stepQ = 0.5 if abs(barQuarters - round(barQuarters)) > 1e-4 else 1.0
    nSteps = max(1, int(np.ceil((finalQ - 1e-6) / stepQ)))
    for k in range(nSteps):
        tB = _qToSec(k * stepQ, mStart, segTempos)
        if k == 0 or tB < endSec - 1e-4:
            beatTimesSec.append(round(tB, 4))
    return lastLoggedBpm


def parseExternalMusicxmlToGraph(xmlPath: Path, preset: InstrumentationPreset, maxBars: int = 32, *, allowStringsTranscription: bool = False) -> CandidateNoteGraph | None:
    """Parse a real `.musicxml`, `.xml`, or `.mxl` score into a concert-pitch CandidateNoteGraph."""
    if not preset.instruments:
        return None
    root = _loadMusicxmlRoot(xmlPath)
    if root is None:
        return None
    partPrograms, partNames, bpm, tsNum, tsDen, fifths, mode = _parseXmlScoreHeader(root)
    rawPartNotes: dict[tuple[str, int], list[tuple[int, float, float, str, str, int]]] = {}
    partStaffSets: dict[str, set[int]] = {}
    rawHairpins: list[tuple[str, int, str, float, float, str, str]] = []
    tempoCurves: list[TempoCurveEvent] = []
    tempoChanges: list[TempoChangeEvent] = []
    beatTimesSec: list[float] = []
    canonStarts: dict[int, float] = {0: 0.0}
    canonSegTempos: dict[int, list[tuple[float, float]]] = {}
    lastBpm = bpm

    for pIdx, part in enumerate(root.findall("part")):
        pid = part.attrib.get("id", f"P{pIdx + 1}")
        divisions, transposeSt, cursorSec, curDyn, barQ, partBpm = 1, 0, 0.0, "mf", tsNum * (4.0 / tsDen), bpm
        staffDyns: dict[int, str] = {}
        openWedges: dict[tuple[str, int, str], tuple[str, float, str]] = {}
        for mIdx, measure in enumerate(part.findall("measure")[:maxBars]):
            mStart = canonStarts.get(mIdx, cursorSec)
            baseSeg = canonSegTempos.get(mIdx) if pIdx > 0 else None
            mBpmIn = baseSeg[0][1] if baseSeg else partBpm
            divisions, transposeSt, cursorSec, curDyn, barQ, segTempos, finalQ = _walkXmlMeasure(measure, pid, mBpmIn, divisions, transposeSt, mStart, curDyn, staffDyns, barQ, openWedges, rawHairpins, tempoCurves, rawPartNotes, partStaffSets, baseSegTempos=baseSeg)
            partBpm = segTempos[-1][1]
            if pIdx == 0:
                canonSegTempos[mIdx] = list(segTempos)
                lastBpm = _recordCanonicalMeasureTimeline(mIdx, mStart, cursorSec, barQ, finalQ, segTempos, lastBpm, canonStarts, tempoChanges, beatTimesSec)

    notes, staffInstMap = _buildXmlNoteEvents(rawPartNotes, partStaffSets, partPrograms, partNames, preset, allowStringsTranscription=allowStringsTranscription)
    if not notes:
        return None
    actualDur = max(max(n.offsetSec for n in notes), canonStarts.get(max(canonStarts), 0.0))
    hairpins, curves = _finalizeXmlDecorations(rawHairpins, staffInstMap, tempoCurves, actualDur)
    return CandidateNoteGraph(
        presetName=preset.name, tempoBpm=bpm, timeSigNum=tsNum, timeSigDen=tsDen,
        keyMode=mode, keyFifths=fifths, durationSec=actualDur, notes=notes,  # type: ignore[arg-type]
        hairpins=hairpins, tempoCurves=curves, tempoChanges=tempoChanges, beatTimesSec=beatTimesSec,
    )


def _buildMidiTempoTable(mid: mido.MidiFile) -> tuple[float, int, int, list[int], list[tuple[int, float, int]]]:
    tpb = max(1, int(getattr(mid, "ticks_per_beat", 480)))
    tempoEvts: dict[int, int] = {}
    tsNum, tsDen, firstTsTick = 4, 4, None
    for track in mid.tracks:
        absTick = 0
        for msg in track:
            absTick += int(msg.time)
            if msg.is_meta and msg.type == "set_tempo" and msg.tempo > 0:
                tempoEvts[absTick] = int(msg.tempo)
            elif msg.is_meta and msg.type == "time_signature" and (firstTsTick is None or absTick < firstTsTick):
                tsNum, tsDen, firstTsTick = max(1, min(32, int(msg.numerator))), max(1, min(32, int(msg.denominator))), absTick
    tempoEvts.setdefault(0, int(mido.bpm2tempo(96.0)))
    ticks = sorted(tempoEvts)
    table: list[tuple[int, float, int]] = []
    curSec, prevTick, prevUs = 0.0, 0, tempoEvts[0]
    for tk in ticks:
        curSec += ((tk - prevTick) / float(tpb)) * (prevUs / 1_000_000.0)
        table.append((tk, curSec, tempoEvts[tk]))
        prevTick, prevUs = tk, tempoEvts[tk]
    return float(np.clip(mido.tempo2bpm(table[0][2]), _BPM_MIN, _BPM_MAX)), tsNum, tsDen, ticks, table


def _midiTickToSec(tick: int, tpb: int, ticks: list[int], table: list[tuple[int, float, int]]) -> float:
    baseTk, baseSec, us = table[max(0, bisect_right(ticks, tick) - 1)]
    return baseSec + ((tick - baseTk) / float(tpb)) * (us / 1_000_000.0)


def _handleTrackMidiMsg(msg: mido.Message, trIdx: int, tSec: float, chProg: dict[int, int], active: dict[tuple[int, int], deque[tuple[float, int, int | None]]], rawStreams: dict[tuple[int, int, int | None], list[tuple[int, float, float, int]]]) -> None:
    ch = getattr(msg, "channel", -1)
    if ch < 0 or ch == 9:
        return  # B8: skip GM percussion channel 10 (0-indexed 9)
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


def _collectMidiTrackStreams(mid: mido.MidiFile, ticks: list[int], table: list[tuple[int, float, int]]) -> tuple[dict[tuple[int, int, int | None], list[tuple[int, float, float, int]]], dict[int, str]]:
    tpb = max(1, int(getattr(mid, "ticks_per_beat", 480)))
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
            _handleTrackMidiMsg(msg, trIdx, _midiTickToSec(absTick, tpb, ticks, table), chProg, active, rawStreams)
    return rawStreams, trackNames


def _buildMidiNotes(rawStreams: dict[tuple[int, int, int | None], list[tuple[int, float, float, int]]], trackNames: dict[int, str], preset: InstrumentationPreset, maxSec: float, allowStringsTranscription: bool) -> list[NoteEvent]:
    notes: list[NoteEvent] = []
    for (trIdx, _, prog), evts in rawStreams.items():
        spec = _mapInstrumentForExternal(prog, float(np.mean([e[0] for e in evts])), preset, partName=trackNames.get(trIdx, ""), allowStringsTranscription=allowStringsTranscription)
        if spec is None:
            continue
        for pitch, t0, t1, vel in evts:
            endT = min(maxSec, t1)
            if t0 < maxSec - _MIN_NOTE_DUR_SEC and endT >= t0 + _MIN_NOTE_DUR_SEC:
                notes.append(NoteEvent(instrumentId=spec.id, midiPitch=_foldPitchToSpec(pitch, spec), onsetSec=t0, offsetSec=endT, velocity=vel, dynamic=_dynFromVelocity(vel)))
    notes.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.midiPitch))
    return notes


def parseExternalMidiToGraph(midiPath: Path, preset: InstrumentationPreset, maxBars: int = 32, *, allowStringsTranscription: bool = False) -> CandidateNoteGraph | None:
    """Parse a real `.mid`/`.midi` file into a CandidateNoteGraph with per-track isolation & dynamic tempo."""
    if not preset.instruments:
        return None
    try:
        mid = mido.MidiFile(str(midiPath))
    except (OSError, ValueError, EOFError, TypeError):
        return None
    if getattr(mid, "type", 1) == 2:
        return None
    bpm, tsNum, tsDen, ticks, table = _buildMidiTempoTable(mid)
    rawStreams, trackNames = _collectMidiTrackStreams(mid, ticks, table)
    if not rawStreams:
        return None
    tpb = max(1, int(getattr(mid, "ticks_per_beat", 480)))
    barTicks = max(1, int(round(tpb * tsNum * (4.0 / tsDen))))
    notes = _buildMidiNotes(rawStreams, trackNames, preset, _midiTickToSec(maxBars * barTicks, tpb, ticks, table), allowStringsTranscription)
    if not notes:
        return None
    maxNoteEnd = max(n.offsetSec for n in notes)
    finalBar = next((b for b in range(1, maxBars + 1) if _midiTickToSec(b * barTicks, tpb, ticks, table) >= maxNoteEnd - 1e-4), maxBars)
    finalTick = finalBar * barTicks
    tempoChanges = [
        TempoChangeEvent(measureNumber=max(1, (tk // barTicks) + 1), timeSec=round(sec, 4), tempoBpm=round(float(np.clip(mido.tempo2bpm(us), _BPM_MIN, _BPM_MAX)), 3))
        for tk, sec, us in table[1:] if tk <= finalTick
    ]
    beatTimesSec = [round(_midiTickToSec(bt, tpb, ticks, table), 4) for bt in range(0, finalTick + 1, tpb)]
    _, keyMode, keyFifths, _ = detectKeyFromNotes(notes)
    return CandidateNoteGraph(
        presetName=preset.name, tempoBpm=bpm, timeSigNum=tsNum, timeSigDen=tsDen,
        keyMode=keyMode, keyFifths=keyFifths, durationSec=_midiTickToSec(finalTick, tpb, ticks, table),
        notes=notes, tempoChanges=tempoChanges, beatTimesSec=beatTimesSec,
    )
