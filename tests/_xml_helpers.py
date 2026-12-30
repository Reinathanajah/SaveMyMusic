"""Shared namespace-aware MusicXML / MSCZ structural inspection helpers for tests."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile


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


def _updatePartAttributes(
    measure: ET.Element,
    divisions: int,
    beats: int,
    beatType: int,
    nStaves: int,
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


def _auditSingleMeasure(pid: str, measure: ET.Element, expDivs: int) -> list[str]:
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
    """Verify every measure/voice sums strictly to beats*divisions*(4/beatType) and read true `<staves>`."""
    root = parseXmlRootNoNs(xmlPath)
    errors: list[str] = []
    stavesByPart: dict[str, int] = {}
    measuresChecked = 0

    for part in root.findall("part"):
        pid = part.attrib.get("id", "?")
        divisions = 24
        beats = 4
        beatType = 4
        nStaves = 1
        measures = part.findall("measure")
        if not measures:
            errors.append(f"Part {pid}: part has 0 measures")
        for measure in measures:
            measuresChecked += 1
            divisions, beats, beatType, nStaves = _updatePartAttributes(
                measure, divisions, beats, beatType, nStaves
            )
            if expectedDivsPerMeasure is not None:
                expDivs = expectedDivsPerMeasure
            else:
                expDivs = int(round(beats * divisions * (4.0 / float(beatType))))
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
