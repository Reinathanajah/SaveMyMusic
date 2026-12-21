"""Shared namespace-aware MusicXML / MSCZ inspection and empirical F1 helpers for tests."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

_STEP_TO_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _stripNamespaces(root: ET.Element) -> ET.Element:
    for elem in root.iter():
        if isinstance(elem.tag, str) and "}" in elem.tag:
            elem.tag = elem.tag.split("}", 1)[1]
    return root


def parseXmlRootNoNs(xmlSource: Path | str) -> ET.Element:
    """Parse a MusicXML/MSCX file path or raw XML string and strip XML namespaces."""
    if isinstance(xmlSource, Path):
        root = ET.parse(str(xmlSource)).getroot()
    else:
        raw = xmlSource.lstrip()
        if raw.startswith("<"):
            root = ET.fromstring(raw)
        else:
            root = ET.parse(xmlSource).getroot()
    return _stripNamespaces(root)


def _parseSafeInt(text: str | None, default: int) -> int:
    if text is None or not text.strip():
        return default
    return int(round(float(text.strip())))


def _parseNoteMidi(pitchEl: ET.Element) -> int:
    step = pitchEl.findtext("step", "C") or "C"
    alter = _parseSafeInt(pitchEl.findtext("alter"), 0)
    octave = _parseSafeInt(pitchEl.findtext("octave"), 4)
    return (octave + 1) * 12 + _STEP_TO_PC[step] + alter


def _extractMeasurePitches(
    measure: ET.Element,
    divisions: int,
    mStart: float,
) -> tuple[list[tuple[int, float]], int, float]:
    vCursor = mStart
    mEnd = mStart
    lastNonChordOnset = mStart
    events: list[tuple[int, float]] = []

    for child in list(measure):
        if child.tag == "attributes":
            if child.find("divisions") is not None:
                divisions = max(1, _parseSafeInt(child.findtext("divisions"), divisions))
        elif child.tag == "backup":
            dur = _parseSafeInt(child.findtext("duration"), 0)
            vCursor = max(mStart, vCursor - dur / float(divisions))
            lastNonChordOnset = vCursor
        elif child.tag == "forward":
            dur = _parseSafeInt(child.findtext("duration"), 0)
            vCursor += dur / float(divisions)
            mEnd = max(mEnd, vCursor)
            lastNonChordOnset = vCursor
        elif child.tag == "note":
            isGrace = child.find("grace") is not None
            isChord = child.find("chord") is not None
            dur = 0 if isGrace else _parseSafeInt(child.findtext("duration"), 0)
            pitchEl = child.find("pitch")
            tieStop = any(t.attrib.get("type") == "stop" for t in child.findall("tie"))
            onsetB = lastNonChordOnset if isChord else vCursor
            if pitchEl is not None and not tieStop:
                events.append((_parseNoteMidi(pitchEl), onsetB))
            if not isChord and not isGrace:
                lastNonChordOnset = vCursor
                vCursor += dur / float(divisions)
                mEnd = max(mEnd, vCursor)

    return events, divisions, mEnd


def extractMusicxmlPitchesByPart(xmlPath: Path | str) -> dict[str, list[tuple[int, float]]]:
    """Parse MusicXML into `{partId: [(midiPitch, onsetBeats), ...]}` with accurate chord & multi-voice tracking."""
    root = parseXmlRootNoNs(xmlPath)
    out: dict[str, list[tuple[int, float]]] = {}
    for part in root.findall("part"):
        pid = part.attrib["id"]
        divisions = 24
        curBeat = 0.0
        events: list[tuple[int, float]] = []
        for measure in part.findall("measure"):
            mEvents, divisions, mEnd = _extractMeasurePitches(measure, divisions, curBeat)
            events.extend(mEvents)
            curBeat = mEnd
        out[pid] = events
    return out


def computePitchF1(
    gtPitches: list[int],
    predPitches: list[int],
) -> tuple[float, float, float]:
    """O(N) multiset pitch precision / recall / F1 via collections.Counter."""
    gtCnt = Counter(gtPitches)
    predCnt = Counter(predPitches)
    tp = sum((gtCnt & predCnt).values())
    prec = tp / len(predPitches) if predPitches else 0.0
    rec = tp / len(gtPitches) if gtPitches else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return prec, rec, f1


def computeOnsetPitchF1(
    gtEvents: list[tuple[str, int, float]],
    predEvents: list[tuple[str, int, float]],
    onsetTolSec: float = 0.25,
) -> tuple[float, float, float]:
    """Optimal 1D bipartite matching F1 for `(instrument, pitch, onsetSec)` within `onsetTolSec`."""
    gtByKey: dict[tuple[str, int], list[float]] = defaultdict(list)
    predByKey: dict[tuple[str, int], list[float]] = defaultdict(list)
    for inst, pitch, onset in gtEvents:
        gtByKey[(inst, pitch)].append(float(onset))
    for inst, pitch, onset in predEvents:
        predByKey[(inst, pitch)].append(float(onset))

    tp = 0
    for key, pTimes in predByKey.items():
        gTimes = gtByKey.get(key)
        if not gTimes:
            continue
        gSorted = sorted(gTimes)
        pSorted = sorted(pTimes)
        gi, pi = 0, 0
        while gi < len(gSorted) and pi < len(pSorted):
            diff = pSorted[pi] - gSorted[gi]
            if abs(diff) <= onsetTolSec:
                tp += 1
                gi += 1
                pi += 1
            elif diff < -onsetTolSec:
                pi += 1
            else:
                gi += 1

    prec = tp / len(predEvents) if predEvents else 0.0
    rec = tp / len(gtEvents) if gtEvents else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return prec, rec, f1


def _updatePartAttributes(
    measure: ET.Element, divisions: int, beats: int, beatType: int, nStaves: int
) -> tuple[int, int, int, int]:
    for attr in measure.findall("attributes"):
        if attr.find("divisions") is not None:
            divisions = max(1, _parseSafeInt(attr.findtext("divisions"), divisions))
        timeEl = attr.find("time")
        if timeEl is not None:
            beats = max(1, _parseSafeInt(timeEl.findtext("beats"), beats))
            beatType = max(1, _parseSafeInt(timeEl.findtext("beat-type"), beatType))
        if attr.find("staves") is not None:
            nStaves = max(1, _parseSafeInt(attr.findtext("staves"), nStaves))
    return divisions, beats, beatType, nStaves


def _auditSingleMeasure(
    pid: str,
    measure: ET.Element,
    expDivs: int,
) -> list[str]:
    mNum = measure.attrib.get("number", "?")
    mErrors: list[str] = []
    voiceTotals: dict[str, int] = {}
    for child in list(measure):
        if child.tag == "forward":
            v = child.findtext("voice", "1") or "1"
            d = _parseSafeInt(child.findtext("duration"), 0)
            if d <= 0:
                mErrors.append(f"Part {pid} measure {mNum} voice {v}: non-positive <forward> duration {d}")
            else:
                voiceTotals[v] = voiceTotals.get(v, 0) + d
        elif child.tag == "note" and child.find("grace") is None:
            v = child.findtext("voice", "1") or "1"
            d = _parseSafeInt(child.findtext("duration"), 0)
            if d <= 0:
                mErrors.append(f"Part {pid} measure {mNum} voice {v}: non-grace note has non-positive duration {d}")
            if child.find("chord") is None:
                voiceTotals[v] = voiceTotals.get(v, 0) + d
    if not voiceTotals:
        mErrors.append(f"Part {pid} measure {mNum}: empty measure")
        return mErrors
    for v, total in voiceTotals.items():
        if total != expDivs:
            mErrors.append(f"Part {pid} measure {mNum} voice {v}: expected {expDivs}, got {total}")
    return mErrors


def auditMusicxmlDurationConservation(
    xmlPath: Path | str,
    expectedDivsPerMeasure: int | None = None,
) -> dict[str, object]:
    """Verify every measure/voice sums strictly to beats*divisions*(4/beatType), flag empty/non-positive durations, and read true `<staves>`."""
    root = parseXmlRootNoNs(xmlPath)
    errors: list[str] = []
    stavesByPart: dict[str, int] = {}
    measuresChecked = 0

    for part in root.findall("part"):
        pid = part.attrib.get("id", "?")
        divisions, beats, beatType, nStaves = 24, 4, 4, 1
        measures = part.findall("measure")
        if not measures:
            errors.append(f"Part {pid}: part has 0 measures")
        for measure in measures:
            measuresChecked += 1
            divisions, beats, beatType, nStaves = _updatePartAttributes(measure, divisions, beats, beatType, nStaves)
            expDivs = (
                expectedDivsPerMeasure
                if expectedDivsPerMeasure is not None
                else int(round(beats * divisions * (4.0 / float(beatType))))
            )
            errors.extend(_auditSingleMeasure(pid, measure, expDivs))
        stavesByPart[pid] = nStaves

    return {
        "durErr": len(errors),
        "errors": errors,
        "measuresChecked": measuresChecked,
        "stavesByPart": stavesByPart,
    }


def inspectMsczArchive(msczPath: Path | str) -> dict[str, object]:
    """Validate a `.mscz` ZIP archive by parsing its internal `.mscx` XML and verifying `<Score>`/`<Measure>`."""
    msczPath = Path(msczPath)
    if not msczPath.is_file() or not zipfile.is_zipfile(msczPath):
        raise ValueError(f"Invalid or missing .mscz archive: {msczPath}")
    try:
        with zipfile.ZipFile(msczPath, "r") as zf:
            mscxNames = [name for name in zf.namelist() if name.lower().endswith(".mscx")]
            if not mscxNames:
                raise ValueError(f"Corrupt .mscz archive (missing .mscx): {msczPath}")
            mscxName = mscxNames[0]
            rawXml = zf.read(mscxName).decode("utf-8", errors="strict")
        root = parseXmlRootNoNs(rawXml)
    except (ET.ParseError, UnicodeDecodeError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Corrupt .mscx XML inside '{msczPath.name}': {exc}") from exc
    scoreEl = root.find(".//Score")
    hasScore = scoreEl is not None or root.tag == "Score"
    measureCount = len(root.findall(".//Measure"))
    return {
        "mscxName": mscxName,
        "hasScore": hasScore,
        "measureCount": measureCount,
    }
