from __future__ import annotations

import math
import os
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

from engine.calibration.MuseScoreOracle import convertMusicxmlToMscz, runMusescoreBatch
from engine.Config import ExportConfig
from engine.export.DurationDecomposer import MUSESCORE_FERMATA_STRETCH, computeTokenEffectiveTempo
from engine.export.EngravingLayoutPass import appendScoreDefaults, patchMsczLayoutStyle
from engine.export.NoteXMLBuilder import ADVISORY_RED_HEX, ADVISORY_RED_RGB, _sanitizeXmlText
from engine.export.ScoreXMLAssembler import (
    _isGrandStaffPiano,
    _prepareScoreMaps,
    _writeGrandStaffPiano,
    _writeMultipartEnsemble,
)
from engine.Schema import CandidateNoteGraph, InstrumentationPreset

__all__ = [
    "BatchExportSpec",
    "MUSESCORE_FERMATA_STRETCH",
    "applyRedNotePlaybackPolicyToMscz",
    "computeTokenEffectiveTempo",
    "exportCandidateGraph",
    "exportCandidateGraphBatch",
    "writeMusicxmlScore",
]

_DETERMINISTIC_ZIP_DATE: tuple[int, int, int, int, int, int] = (2020, 1, 1, 0, 0, 0)
_VALID_RED_NOTE_PLAYBACK: frozenset[str] = frozenset({"off", "on"})
_RED_RGB_STR: tuple[str, str, str] = (str(ADVISORY_RED_RGB[0]), str(ADVISORY_RED_RGB[1]), str(ADVISORY_RED_RGB[2]))


@dataclass(frozen=True)
class BatchExportSpec:
    """One score target for single-process batched `exportCandidateGraphBatch`."""

    graph: CandidateNoteGraph
    preset: InstrumentationPreset
    outMusicxml: str | Path
    outMscz: str | Path | None = None
    title: str = "SaveMyMusic Recovered Score"
    lockedTotalMeasures: int | None = None
    editorialUrtext: bool = False


def _hasAdvisoryRedNote(graph: CandidateNoteGraph) -> bool:
    for n in graph.notes:
        if (
            n.isAdvisoryRedNote
            or n.source == "advisory_red_imputation"
            or bool(getattr(n, "advisoryReason", None))
            or getattr(n, "advisoryConfidence", None) is not None
        ):
            return True
    for s in graph.quantizedSlots:
        if (
            s.isAdvisoryRedNote
            or getattr(s, "source", None) == "advisory_red_imputation"
            or bool(getattr(s, "advisoryReason", None))
        ):
            return True
    return False


def _assertTrackAFirewall(graph: CandidateNoteGraph, editorialUrtext: bool) -> None:
    """Hard Track-A Firewall: advisory red notes are strictly forbidden on non-editorial Track A."""
    if editorialUrtext:
        return
    if _hasAdvisoryRedNote(graph):
        raise AssertionError("Track-A Firewall violation: advisory red notes are forbidden on Track A")


def _validateWriteInputs(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    exportCfg: ExportConfig | None,
    lockedTotalMeasures: int | None,
    editorialUrtext: bool,
) -> tuple[ExportConfig, int, float]:
    _assertTrackAFirewall(graph, editorialUrtext)
    cfg = exportCfg if exportCfg is not None else ExportConfig()
    if cfg.redNotePlayback not in _VALID_RED_NOTE_PLAYBACK:
        raise ValueError(f"Invalid redNotePlayback policy: {cfg.redNotePlayback!r}")
    divisions = int(cfg.divisionsPerQuarter)
    if divisions != 24:
        raise ValueError(f"ExportConfig.divisionsPerQuarter must be 24, got {divisions}")
    if lockedTotalMeasures is not None and int(lockedTotalMeasures) <= 0:
        raise ValueError(f"lockedTotalMeasures must be > 0, got {lockedTotalMeasures!r}")
    if not preset.instruments:
        raise ValueError("InstrumentationPreset must contain at least one instrument")
    leadIn = float(graph.leadInSec)
    if not math.isfinite(leadIn) or leadIn < 0.0:
        raise ValueError(f"Invalid graph.leadInSec: {graph.leadInSec!r} (must be finite >= 0)")
    return cfg, divisions, leadIn


def _isMscxRedColor(el: ET.Element) -> bool:
    for col in el.findall("color"):
        if (col.attrib.get("r"), col.attrib.get("g"), col.attrib.get("b")) == _RED_RGB_STR:
            return True
    return False


def _isMscxRedNote(noteEl: ET.Element) -> bool:
    if _isMscxRedColor(noteEl):
        return True
    headEl = noteEl.find("Notehead")
    return headEl is not None and _isMscxRedColor(headEl)


def _applyRedNotePolicyToMscxBytes(
    mscxBytes: bytes, redNotePlayback: str, entryName: str, msczPath: Path,
) -> tuple[bytes, int, bool]:
    try:
        root = ET.fromstring(mscxBytes)
    except ET.ParseError as exc:
        raise ValueError(f"Corrupt .mscx XML '{entryName}' in {msczPath}: {exc}") from exc

    targetPlay = "0" if redNotePlayback == "off" else "1"
    redFound = 0
    changed = False
    for noteEl in root.iter("Note"):
        if not _isMscxRedNote(noteEl):
            continue
        redFound += 1
        playEl = noteEl.find("play")
        if redNotePlayback == "off":
            if playEl is None:
                playEl = ET.Element("play")
                pitchIdx = next((i for i, ch in enumerate(noteEl) if ch.tag == "pitch"), len(noteEl))
                noteEl.insert(pitchIdx, playEl)
                playEl.text = "0"
                changed = True
            elif (playEl.text or "").strip() != "0":
                playEl.text = "0"
                changed = True
        elif playEl is not None and (playEl.text or "").strip() != targetPlay:
            playEl.text = targetPlay
            changed = True

    if not changed:
        return mscxBytes, redFound, False
    ET.indent(root, space="  ")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n").encode("utf-8"), redFound, True


def _copyDeterministicZipInfo(info: zipfile.ZipInfo) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(filename=info.filename, date_time=_DETERMINISTIC_ZIP_DATE)
    zi.compress_type = info.compress_type
    zi.external_attr = info.external_attr
    zi.create_system = info.create_system
    zi.extra = info.extra
    zi.comment = info.comment
    zi.flag_bits = info.flag_bits
    return zi


def _atomicWriteZip(dst: Path, entries: list[tuple[zipfile.ZipInfo, bytes]]) -> None:
    fd, tmpStr = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.stem}.", suffix=".mscz.tmp")
    os.close(fd)
    tmpPath = Path(tmpStr)
    try:
        with zipfile.ZipFile(tmpPath, "w") as zout:
            for info, raw in entries:
                zout.writestr(_copyDeterministicZipInfo(info), raw)
        os.replace(tmpPath, dst)
    except Exception:
        if tmpPath.exists():
            tmpPath.unlink()
        raise


def applyRedNotePlaybackPolicyToMscz(
    msczPath: str | Path,
    redNotePlayback: str = "off",
    expectedMinRedNotes: int = 0,
) -> int:
    """Atomically apply `<play>0|1</play>` on `#CC0000` `<Note>` elements inside `.mscz` with deterministic ZipInfo."""
    if redNotePlayback not in _VALID_RED_NOTE_PLAYBACK:
        raise ValueError(f"Invalid redNotePlayback policy: {redNotePlayback!r} (expected 'off' or 'on')")
    dst = Path(msczPath)
    entries: list[tuple[zipfile.ZipInfo, bytes]] = []
    redFoundTotal = 0
    mscxCount = 0
    anyChanged = False
    anyNonDetDate = False
    try:
        with zipfile.ZipFile(dst, "r") as zin:
            for info in zin.infolist():
                raw = zin.read(info.filename)
                if info.date_time != _DETERMINISTIC_ZIP_DATE:
                    anyNonDetDate = True
                if info.filename.lower().endswith(".mscx"):
                    mscxCount += 1
                    raw, cnt, chg = _applyRedNotePolicyToMscxBytes(raw, redNotePlayback, info.filename, dst)
                    redFoundTotal += cnt
                    anyChanged = anyChanged or chg
                entries.append((info, raw))
    except zipfile.BadZipFile as exc:
        raise zipfile.BadZipFile(f"Corrupt .mscz archive {dst}: {exc}") from exc

    if mscxCount == 0:
        raise ValueError(f"Corrupt .mscz archive {dst}: missing .mscx score entry")
    if redNotePlayback == "off" and expectedMinRedNotes > 0 and redFoundTotal < expectedMinRedNotes:
        raise RuntimeError(
            f"Red-note mute fail-open in {dst}: expected >= {expectedMinRedNotes} red notes, found {redFoundTotal}"
        )
    if anyChanged or anyNonDetDate:
        _atomicWriteZip(dst, entries)
    return redFoundTotal if redNotePlayback == "off" else 0


def _applyRedNoteXmlPlaybackParity(score: ET.Element, ident: ET.Element, redNotePlayback: str) -> None:
    """Sync MusicXML 4.0 red-note playback metadata with `.mscz` without adding `dynamics` attr."""
    redNotes = [n for n in score.findall(".//note") if n.attrib.get("color") == ADVISORY_RED_HEX]
    if not redNotes:
        return
    misc = ident.find("miscellaneous")
    if misc is None:
        misc = ET.SubElement(ident, "miscellaneous")
    ET.SubElement(misc, "miscellaneous-field", name="savemymusic:red-note-playback").text = redNotePlayback
    if redNotePlayback == "off":
        for noteEl in redNotes:
            playEl = ET.SubElement(noteEl, "play")
            ET.SubElement(playEl, "other-play", type="mute").text = "true"


def _atomicWriteText(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmpStr = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.stem}.", suffix=".musicxml.tmp")
    tmpPath = Path(tmpStr)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmpPath, dst)
    except Exception:
        if tmpPath.exists():
            tmpPath.unlink()
        raise


def writeMusicxmlScore(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    outMusicxml: str | Path,
    title: str = "SaveMyMusic Recovered Score",
    exportCfg: ExportConfig | None = None,
    lockedTotalMeasures: int | None = None,
    editorialUrtext: bool = False,
) -> Path:
    """Serialize a CandidateNoteGraph into publication-clean MusicXML 4.0."""
    cfg, divisions, leadIn = _validateWriteInputs(graph, preset, exportCfg, lockedTotalMeasures, editorialUrtext)
    smaps = _prepareScoreMaps(
        graph, preset, divisions, cfg,
        lockedTotalMeasures=lockedTotalMeasures, editorialUrtext=editorialUrtext,
    )

    score = ET.Element("score-partwise", version="4.0")
    ET.SubElement(ET.SubElement(score, "work"), "work-title").text = _sanitizeXmlText(title)
    ident = ET.SubElement(score, "identification")
    ET.SubElement(ET.SubElement(ident, "encoding"), "software").text = "SaveMyMusic 0.2.0"
    if leadIn > 0.0:
        mf = ET.SubElement(ET.SubElement(ident, "miscellaneous"), "miscellaneous-field", name="savemymusic:lead-in-sec")
        mf.text = f"{leadIn:.4f}"

    isGrand = _isGrandStaffPiano(preset)
    appendScoreDefaults(score, isGrandStaff=isGrand)
    partList = ET.SubElement(score, "part-list")
    if isGrand:
        _writeGrandStaffPiano(score, partList, graph, preset, smaps)
    else:
        _writeMultipartEnsemble(score, partList, graph, preset, smaps)

    if editorialUrtext:
        _applyRedNoteXmlPlaybackParity(score, ident, cfg.redNotePlayback)

    ET.indent(score, space="  ")
    xmlText = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(score, encoding="unicode") + "\n"
    dst = Path(outMusicxml)
    _atomicWriteText(dst, xmlText)
    return dst


def _maybeApplyAcousticLayer(
    msczResult: Path,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    exportCfg: ExportConfig | None,
) -> None:
    cfgEff = exportCfg if exportCfg is not None else ExportConfig()
    if not cfgEff.applyMusescoreMixerAdapter:
        return

    vstSpec = None
    if cfgEff.externalVst3PluginPath is not None:
        if not cfgEff.externalVst3PluginPath.exists():
            raise FileNotFoundError(
                f"Configured externalVst3PluginPath does not exist: {cfgEff.externalVst3PluginPath}"
            )
        from engine.export.AcousticLayer import ExternalVST3Spec

        vstSpec = ExternalVST3Spec(
            pluginId=cfgEff.externalVst3PluginPath.stem,
            vendor="External",
            vst3Path=cfgEff.externalVst3PluginPath,
        )

    if graph.sphereProfile is None and graph.hallProfile is None and vstSpec is None:
        return
    from engine.export.AcousticLayer import applyAcousticLayerToMscz

    applyAcousticLayerToMscz(
        msczPath=msczResult,
        graph=graph,
        preset=preset,
        stageBaseline=cfgEff.acousticStageBaseline,
        externalVst3=vstSpec,
    )


def _countXmlRedNotes(xmlPath: Path) -> int:
    root = ET.parse(xmlPath).getroot()
    return sum(1 for n in root.findall(".//note") if n.attrib.get("color") == ADVISORY_RED_HEX)


def _postprocessMscz(
    msczPath: Path,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    exportCfg: ExportConfig | None,
    editorialUrtext: bool,
    xmlPath: Path | None = None,
) -> None:
    patchMsczLayoutStyle(msczPath, xmlPath=xmlPath)
    _maybeApplyAcousticLayer(msczPath, graph, preset, exportCfg)
    if editorialUrtext:
        cfgEff = exportCfg if exportCfg is not None else ExportConfig()
        minRed = _countXmlRedNotes(xmlPath) if xmlPath is not None else (1 if _hasAdvisoryRedNote(graph) else 0)
        applyRedNotePlaybackPolicyToMscz(
            msczPath, redNotePlayback=cfgEff.redNotePlayback, expectedMinRedNotes=minRed,
        )


def exportCandidateGraph(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    outMusicxml: str | Path,
    outMscz: str | Path | None = None,
    title: str = "SaveMyMusic Recovered Score",
    exportCfg: ExportConfig | None = None,
    musescorePath: Path | None = None,
    lockedTotalMeasures: int | None = None,
    editorialUrtext: bool = False,
) -> tuple[Path, Path | None]:
    """Write MusicXML 4.0 and optionally convert to native `.mscz` via MuseScore 4 CLI."""
    xmlPath = writeMusicxmlScore(
        graph=graph,
        preset=preset,
        outMusicxml=outMusicxml,
        title=title,
        exportCfg=exportCfg,
        lockedTotalMeasures=lockedTotalMeasures,
        editorialUrtext=editorialUrtext,
    )
    msczResult: Path | None = None
    if outMscz is not None:
        msczResult = convertMusicxmlToMscz(musicxmlPath=xmlPath, msczPath=outMscz, musescorePath=musescorePath)
        _postprocessMscz(msczResult, graph, preset, exportCfg, editorialUrtext, xmlPath=xmlPath)
    return xmlPath.resolve(), (msczResult.resolve() if msczResult is not None else None)


def _preflightValidateBatch(specs: list[BatchExportSpec], exportCfg: ExportConfig | None) -> None:
    seenPaths: set[Path] = set()
    for sp in specs:
        _validateWriteInputs(sp.graph, sp.preset, exportCfg, sp.lockedTotalMeasures, sp.editorialUrtext)
        xmlResolved = Path(sp.outMusicxml).resolve()
        if xmlResolved in seenPaths:
            raise ValueError(f"Batch export path collision on outMusicxml: {xmlResolved}")
        seenPaths.add(xmlResolved)
        if sp.outMscz is not None:
            msczResolved = Path(sp.outMscz).resolve()
            if msczResolved in seenPaths:
                raise ValueError(f"Batch export path collision on outMscz: {msczResolved}")
            seenPaths.add(msczResolved)


def exportCandidateGraphBatch(
    specs: list[BatchExportSpec],
    exportCfg: ExportConfig | None = None,
    musescorePath: Path | None = None,
) -> list[tuple[Path, Path | None]]:
    """Write multiple MusicXML 4.0 scores and convert all `.mscz` targets in 1x `MuseScore4.exe -j`."""
    if not specs:
        return []
    _preflightValidateBatch(specs, exportCfg)
    xmlPaths: list[Path] = []
    ms4Jobs: list[tuple[Path, Path]] = []
    msczTargets: list[Path | None] = []
    for sp in specs:
        xmlP = writeMusicxmlScore(
            graph=sp.graph,
            preset=sp.preset,
            outMusicxml=sp.outMusicxml,
            title=sp.title,
            exportCfg=exportCfg,
            lockedTotalMeasures=sp.lockedTotalMeasures,
            editorialUrtext=sp.editorialUrtext,
        ).resolve()
        xmlPaths.append(xmlP)
        if sp.outMscz is not None:
            dstMscz = Path(sp.outMscz).resolve()
            ms4Jobs.append((xmlP, dstMscz))
            msczTargets.append(dstMscz)
        else:
            msczTargets.append(None)

    if ms4Jobs:
        runMusescoreBatch(ms4Jobs, musescorePath=musescorePath)
        for sp, xmlP, dstMscz in zip(specs, xmlPaths, msczTargets):
            if dstMscz is not None:
                _postprocessMscz(dstMscz, sp.graph, sp.preset, exportCfg, sp.editorialUrtext, xmlPath=xmlP)

    return list(zip(xmlPaths, msczTargets))
