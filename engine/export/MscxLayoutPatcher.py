from __future__ import annotations

import os
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction
from pathlib import Path

_DETERMINISTIC_ZIP_DATE: tuple[int, int, int, int, int, int] = (2020, 1, 1, 0, 0, 0)
_DURATION_FRACS: dict[str, Fraction] = {
    "long": Fraction(4, 1), "breve": Fraction(2, 1), "whole": Fraction(1, 1),
    "half": Fraction(1, 2), "quarter": Fraction(1, 4), "eighth": Fraction(1, 8),
    "16th": Fraction(1, 16), "32nd": Fraction(1, 32), "64th": Fraction(1, 64),
    "128th": Fraction(1, 128), "256th": Fraction(1, 256),
}
_GRACE_TAGS: frozenset[str] = frozenset({
    "appoggiatura", "acciaccatura", "grace4", "grace8", "grace16", "grace32",
    "grace8after", "grace16after", "grace32after",
})
_INVIS_DYN_CLEAR_SP: dict[str, float] = {
    "p": 1.25, "f": 1.25, "pp": 1.75, "mp": 1.75, "mf": 1.75, "ff": 1.75,
    "fp": 1.75, "sf": 1.75, "fz": 1.75, "ppp": 2.20, "fff": 2.20, "sfz": 2.20,
    "rfz": 2.20, "sfp": 2.20, "rf": 2.20, "sffz": 2.55, "pppp": 2.55, "ffff": 2.55,
}
_MSS_HAIRPIN_DEFAULTS: tuple[tuple[str, str], ...] = (
    ("snapToDynamics", "1"),
    ("dynamicsHairpinsAutoCenterOnGrandStaff", "1"),
    ("autoplaceHairpinDynamicsDistance", "0.5"),
    ("hairpinMinDistance", "0.8"),
    ("dynamicsMinDistance", "0.8"),
)


def _patchStyleTag(xmlText: str, tag: str, value: str) -> tuple[str, bool]:
    pattern = rf"<{tag}>[^<]*</{tag}>"
    replacement = f"<{tag}>{value}</{tag}>"
    if re.search(pattern, xmlText):
        updated = re.sub(pattern, replacement, xmlText, count=1)
        return updated, updated != xmlText
    if "</Style>" in xmlText:
        return xmlText.replace("</Style>", f"  {replacement}\n</Style>", 1), True
    return xmlText, False


def _copyZipInfoDet(info: zipfile.ZipInfo) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(filename=info.filename, date_time=_DETERMINISTIC_ZIP_DATE)
    zi.compress_type, zi.external_attr, zi.create_system = info.compress_type, info.external_attr, info.create_system
    zi.extra, zi.comment, zi.flag_bits = info.extra, info.comment, info.flag_bits
    return zi


def _extractXmlTupletMeta(xmlPath: Path | None) -> dict[tuple[int, int, int], tuple[str | None, str | None, str | None]]:
    if xmlPath is None or not xmlPath.exists():
        return {}
    xmlRoot = ET.parse(xmlPath).getroot()
    out: dict[tuple[int, int, int], tuple[str | None, str | None, str | None]] = {}
    staffOffset = 0
    for part in xmlRoot.findall("./part"):
        maxLocalSt = 1
        for mIdx, m in enumerate(part.findall("measure")):
            stEl = m.find("./attributes/staves")
            if stEl is not None and stEl.text and stEl.text.strip().isdigit():
                maxLocalSt = max(maxLocalSt, int(stEl.text.strip()))
            cntBySt: dict[int, int] = {}
            for n in m.findall("note"):
                localSt = int(n.findtext("staff") or "1")
                maxLocalSt = max(maxLocalSt, localSt)
                st = staffOffset + localSt
                for t in n.findall("./notations/tuplet"):
                    if t.attrib.get("type") == "start":
                        ti = cntBySt.get(st, 0)
                        cntBySt[st] = ti + 1
                        place, showNum, bracket = t.attrib.get("placement"), t.attrib.get("show-number"), t.attrib.get("bracket")
                        if place in ("above", "below") or showNum == "none" or bracket == "no":
                            out[(st, mIdx, ti)] = (place, showNum, bracket)
        staffOffset += maxLocalSt
    return out


def _setChildText(parent: ET.Element, tag: str, val: str) -> None:
    el = parent.find(tag)
    if el is None:
        el = ET.SubElement(parent, tag)
    el.text = val


def _applyTupletPatchesToRoot(
    root: ET.Element, xmlMeta: dict[tuple[int, int, int], tuple[str | None, str | None, str | None]],
) -> bool:
    if not xmlMeta:
        return False
    changed = False
    for stIdx, st in enumerate(root.findall("./Score/Staff"), 1):
        for mIdx, m in enumerate(st.findall("Measure")):
            for ti, tup in enumerate(m.findall(".//Tuplet")):
                meta = xmlMeta.get((stIdx, mIdx, ti))
                if meta is None:
                    continue
                place, showNum, bracket = meta
                if place in ("above", "below"):
                    _setChildText(tup, "direction", "up" if place == "above" else "down")
                    changed = True
                if showNum == "none":
                    _setChildText(tup, "numberType", "2")
                    _setChildText(tup, "bracketType", "2")
                    changed = True
                elif bracket == "no":
                    _setChildText(tup, "bracketType", "2")
                    changed = True
    return changed


def _parseFrac(text: str | None) -> Fraction:
    s = (text or "").strip()
    return Fraction(s) if s else Fraction(0, 1)


def _fmtSp(val: float) -> str:
    if abs(val) < 1e-6:
        return "0"
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _invisDynClearSp(subtype: str, isShortSpan: bool) -> float:
    base = _INVIS_DYN_CLEAR_SP.get(subtype, max(1.25, 0.55 * len(subtype) + 0.65))
    return min(base, 1.15) if isShortSpan else base


def _measureLengthsForStaff(measures: list[ET.Element]) -> list[Fraction]:
    curSig = Fraction(4, 4)
    lens: list[Fraction] = []
    for m in measures:
        ts = m.find("./voice/TimeSig")
        if ts is not None and ts.findtext("sigN") and ts.findtext("sigD"):
            curSig = Fraction(int(ts.findtext("sigN") or "4"), int(ts.findtext("sigD") or "4"))
        lenAttr = m.attrib.get("len")
        lens.append(_parseFrac(lenAttr) if lenAttr else curSig)
    return lens


def _chordOrRestDuration(el: ET.Element, measureLen: Fraction, tupletStack: list[Fraction]) -> Fraction:
    if el.tag == "Chord" and any(ch.tag in _GRACE_TAGS for ch in el):
        return Fraction(0, 1)
    durType = (el.findtext("durationType") or "").strip()
    if durType == "measure":
        dTxt = el.findtext("duration")
        return _parseFrac(dTxt) if dTxt else measureLen
    base = _DURATION_FRACS.get(durType)
    if base is None:
        return Fraction(0, 1)
    dots = int((el.findtext("dots") or "0").strip())
    if dots > 0:
        base = base * (Fraction(2, 1) - Fraction(1, 1 << dots))
    for ratio in tupletStack:
        base = base * ratio
    return base


def _normalizeMeasureTick(mIdx: int, tick: Fraction, measureLens: list[Fraction]) -> tuple[int, Fraction]:
    nM = len(measureLens)
    while 0 <= mIdx < nM - 1 and tick >= measureLens[mIdx]:
        tick -= measureLens[mIdx]
        mIdx += 1
    while mIdx > 0 and tick < 0:
        mIdx -= 1
        tick += measureLens[mIdx]
    return mIdx, tick


def _recordSpannerHairpin(
    el: ET.Element,
    mIdx: int,
    tick: Fraction,
    measureLens: list[Fraction],
    hairpins: list[tuple[ET.Element, tuple[int, Fraction], tuple[int, Fraction]]],
) -> None:
    if el.attrib.get("type") != "HairPin":
        return
    hpEl = el.find("HairPin")
    loc = el.find("./next/location")
    if hpEl is None or loc is None:
        return
    dm = int((loc.findtext("measures") or "0").strip())
    df = _parseFrac(loc.findtext("fractions"))
    hairpins.append((hpEl, (mIdx, tick), _normalizeMeasureTick(mIdx + dm, tick + df, measureLens)))


def _scanVoiceForDynAndHairpins(
    voiceEl: ET.Element,
    mIdx: int,
    measureLens: list[Fraction],
    invisDyns: dict[tuple[int, Fraction], str],
    hairpins: list[tuple[ET.Element, tuple[int, Fraction], tuple[int, Fraction]]],
) -> None:
    tick = Fraction(0, 1)
    tupletStack: list[Fraction] = []
    mLen = measureLens[mIdx]
    for el in voiceEl:
        tag = el.tag
        if tag == "Dynamic" and (el.findtext("visible") or "1").strip() == "0":
            invisDyns[(mIdx, tick)] = (el.findtext("subtype") or "mf").strip()
        elif tag == "Spanner":
            _recordSpannerHairpin(el, mIdx, tick, measureLens, hairpins)
        elif tag == "Tuplet":
            nNorm = max(1, int((el.findtext("normalNotes") or "2").strip()))
            nAct = max(1, int((el.findtext("actualNotes") or "3").strip()))
            tupletStack.append(Fraction(nNorm, nAct))
        elif tag == "endTuplet" and tupletStack:
            tupletStack.pop()
        elif tag == "location":
            tick += _parseFrac(el.findtext("fractions"))
        elif tag in ("Chord", "Rest"):
            tick += _chordOrRestDuration(el, mLen, tupletStack)


def _setPointAttr(parent: ET.Element, tag: str, xStr: str, yStr: str) -> bool:
    el = parent.find(tag)
    if el is None:
        el = ET.SubElement(parent, tag, x=xStr, y=yStr)
        return True
    if el.attrib.get("x") == xStr and el.attrib.get("y") == yStr:
        return False
    el.attrib["x"] = xStr
    el.attrib["y"] = yStr
    return True


def _stripNonZeroYOffset(seg: ET.Element) -> bool:
    offEl = seg.find("offset")
    if offEl is None:
        return False
    yTxt = (offEl.attrib.get("y") or "0").strip()
    try:
        hasDrift = abs(float(yTxt)) > 1e-6
    except ValueError:
        hasDrift = yTxt != "0"
    if not hasDrift:
        return False
    offEl.attrib["y"] = "0"
    return True


def _applyHairpinSegmentOffsets(hpEl: ET.Element, dL: float, dR: float) -> bool:
    segs = hpEl.findall("Segment")
    if segs:
        changed = False
        for seg in segs:
            segType = (seg.findtext("subtype") or "0").strip()
            sL = dL if segType in ("0", "1") else 0.0
            sR = dR if segType in ("0", "3") else 0.0
            if abs(sL) < 1e-6 and abs(sR) < 1e-6:
                changed = _stripNonZeroYOffset(seg) or changed
                continue
            c1 = _setPointAttr(seg, "offset", _fmtSp(sL), "0")
            c2 = _setPointAttr(seg, "off2", _fmtSp(-(sL + sR)), "0")
            changed = changed or c1 or c2
        return changed
    if dL <= 0.0 and dR <= 0.0:
        return False
    seg = ET.SubElement(hpEl, "Segment")
    ET.SubElement(seg, "subtype").text = "0"
    ET.SubElement(seg, "offset", x=_fmtSp(dL), y="0")
    ET.SubElement(seg, "off2", x=_fmtSp(-(dL + dR)), y="0")
    return True


def _hairpinSpanFrac(
    startPos: tuple[int, Fraction], endPos: tuple[int, Fraction], measureLens: list[Fraction],
) -> Fraction:
    sM, sT = startPos
    eM, eT = endPos
    if sM == eM:
        return eT - sT
    if eM < sM:
        return Fraction(0, 1)
    return (measureLens[sM] - sT) + sum(measureLens[sM + 1 : eM], Fraction(0, 1)) + eT


def _applyHairpinPatchesToRoot(root: ET.Element) -> bool:
    changed = False
    for staffEl in root.findall("./Score/Staff"):
        measures = staffEl.findall("Measure")
        if not measures:
            continue
        measureLens = _measureLengthsForStaff(measures)
        invisDyns: dict[tuple[int, Fraction], str] = {}
        hairpins: list[tuple[ET.Element, tuple[int, Fraction], tuple[int, Fraction]]] = []
        for mIdx, mEl in enumerate(measures):
            for voiceEl in mEl.findall("voice"):
                _scanVoiceForDynAndHairpins(voiceEl, mIdx, measureLens, invisDyns, hairpins)
        for hpEl, startPos, endPos in hairpins:
            isShort = _hairpinSpanFrac(startPos, endPos, measureLens) <= Fraction(1, 4)
            sSub = invisDyns.get(startPos)
            eSub = invisDyns.get(endPos)
            dL = _invisDynClearSp(sSub, isShort) if sSub else 0.0
            dR = _invisDynClearSp(eSub, isShort) if eSub else 0.0
            if _applyHairpinSegmentOffsets(hpEl, dL, dR):
                changed = True
    return changed


def _serializeMscx(root: ET.Element) -> bytes:
    ET.indent(root, space="  ")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n").encode("utf-8")


def _patchMscxTuplets(
    mscxBytes: bytes, xmlMeta: dict[tuple[int, int, int], tuple[str | None, str | None, str | None]],
) -> tuple[bytes, bool]:
    if not xmlMeta:
        return mscxBytes, False
    root = ET.fromstring(mscxBytes)
    if not _applyTupletPatchesToRoot(root, xmlMeta):
        return mscxBytes, False
    return _serializeMscx(root), True


def _patchMscxHairpinDynamics(mscxBytes: bytes) -> tuple[bytes, bool]:
    root = ET.fromstring(mscxBytes)
    if not _applyHairpinPatchesToRoot(root):
        return mscxBytes, False
    return _serializeMscx(root), True


def _patchMscxScoreXml(
    mscxBytes: bytes, xmlMeta: dict[tuple[int, int, int], tuple[str | None, str | None, str | None]],
) -> tuple[bytes, bool]:
    root = ET.fromstring(mscxBytes)
    chT = _applyTupletPatchesToRoot(root, xmlMeta)
    chH = _applyHairpinPatchesToRoot(root)
    if not (chT or chH):
        return mscxBytes, False
    return _serializeMscx(root), True


def _applyMsczEntryPatches(
    entries: list[tuple[zipfile.ZipInfo, bytes]],
    xmlMeta: dict[tuple[int, int, int], tuple[str | None, str | None, str | None]],
    maxAkkoladeDistance: float,
    staffDistance: float,
) -> tuple[list[tuple[zipfile.ZipInfo, bytes]], bool]:
    newEntries: list[tuple[zipfile.ZipInfo, bytes]] = []
    anyChanged = False
    for info, data in entries:
        low = info.filename.lower()
        if low.endswith(".mss"):
            txt = data.decode("utf-8", errors="replace")
            tags = (
                ("maxAkkoladeDistance", f"{maxAkkoladeDistance:.1f}"),
                ("staffDistance", f"{staffDistance:.1f}"),
                *_MSS_HAIRPIN_DEFAULTS,
            )
            mssChanged = False
            for tag, val in tags:
                txt, ch = _patchStyleTag(txt, tag, val)
                mssChanged = mssChanged or ch
            if mssChanged:
                data, anyChanged = txt.encode("utf-8"), True
        elif low.endswith(".mscx") and "/" not in low and "\\" not in low:
            data, chM = _patchMscxScoreXml(data, xmlMeta)
            anyChanged = anyChanged or chM
        newEntries.append((info, data))
    return newEntries, anyChanged


def patchMsczLayoutStyle(
    msczPath: str | Path,
    maxAkkoladeDistance: float = 12.0,
    staffDistance: float = 8.5,
    xmlPath: Path | None = None,
) -> bool:
    dst = Path(msczPath)
    if not dst.exists():
        return False
    with zipfile.ZipFile(dst, "r") as zin:
        entries = [(info, zin.read(info.filename)) for info in zin.infolist()]
    xmlMeta = _extractXmlTupletMeta(xmlPath)
    newEntries, anyChanged = _applyMsczEntryPatches(entries, xmlMeta, maxAkkoladeDistance, staffDistance)
    if not anyChanged:
        return False
    fd, tmpStr = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.stem}.", suffix=".mscz.stytmp")
    os.close(fd)
    tmpPath = Path(tmpStr)
    try:
        with zipfile.ZipFile(tmpPath, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for info, data in newEntries:
                zout.writestr(_copyZipInfoDet(info), data)
        os.replace(tmpPath, dst)
    except Exception:
        if tmpPath.exists():
            tmpPath.unlink()
        raise
    return True
