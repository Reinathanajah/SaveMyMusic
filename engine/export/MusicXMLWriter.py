from __future__ import annotations

import os
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

from engine.calibration.MuseScoreOracle import convertMusicxmlToMscz, runMusescoreBatch
from engine.conductor.RhythmQuantizer import DIVISIONS_PER_QUARTER
from engine.Config import ExportConfig
from engine.export.DurationDecomposer import (  # noqa: F401
    MUSESCORE_FERMATA_STRETCH,
    _DURATION_TABLE,
    _VALID_DYNAMICS,
    _DurationChunk,
    _MeasureEvent,
    _computeTupletMarks,
    _decomposeDuration,
    _decomposeWithMidpoint,
    computeTokenEffectiveTempo,
)
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure  # noqa: F401
from engine.export.NoteXMLBuilder import (  # noqa: F401
    _appendBarlineElements,
    _appendDynamicDirection,
    _appendFormDirection,
    _appendNoteElement,
    _appendOctaveShiftDirection,
    _appendPedalDirection,
    _appendTempoChangeDirection,
    _appendTempoWordDirection,
    _appendWedgeDirection,
)
from engine.export.ScoreXMLAssembler import (  # noqa: F401
    _isGrandStaffPiano,
    _prepareScoreMaps,
    _timeToAbsDiv,
    _writeGrandStaffPiano,
    _writeMultipartEnsemble,
)
from engine.Schema import CandidateNoteGraph, InstrumentationPreset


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


_DETERMINISTIC_ZIP_DATE: tuple[int, int, int, int, int, int] = (2020, 1, 1, 0, 0, 0)


def _assertTrackAFirewall(graph: CandidateNoteGraph, editorialUrtext: bool) -> None:
    """Hard Track-A Firewall: advisory red notes are strictly forbidden on non-editorial Track A."""
    if editorialUrtext:
        return
    if any(n.isAdvisoryRedNote for n in graph.notes) or any(s.isAdvisoryRedNote for s in graph.quantizedSlots):
        raise AssertionError("Track-A Firewall violation: advisory red notes are forbidden on Track A")


def _isMscxRedNote(noteEl: ET.Element) -> bool:
    for col in noteEl.findall("color"):
        if col.attrib.get("r") == "204" and col.attrib.get("g") == "0" and col.attrib.get("b") == "0":
            return True
    return False


def _muteRedNotesInMscxBytes(mscxBytes: bytes) -> tuple[bytes, int]:
    root = ET.fromstring(mscxBytes)
    muted = 0
    for noteEl in root.iter("Note"):
        if not _isMscxRedNote(noteEl):
            continue
        playEl = noteEl.find("play")
        if playEl is None:
            playEl = ET.Element("play")
            pitchIdx = next((i for i, ch in enumerate(noteEl) if ch.tag == "pitch"), len(noteEl))
            noteEl.insert(pitchIdx, playEl)
        playEl.text = "0"
        muted += 1
    if muted == 0:
        return mscxBytes, 0
    ET.indent(root, space="  ")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n").encode("utf-8"), muted


def applyRedNotePlaybackPolicyToMscz(msczPath: str | Path, redNotePlayback: str = "off") -> int:
    """Atomically inject `<play>0</play>` on `#CC0000` `<Note>` elements inside `.mscz` with deterministic ZipInfo."""
    if redNotePlayback != "off":
        return 0
    dst = Path(msczPath)
    entries: list[tuple[zipfile.ZipInfo, bytes]] = []
    mutedTotal = 0
    with zipfile.ZipFile(dst, "r") as zin:
        for info in zin.infolist():
            raw = zin.read(info.filename)
            if info.filename.lower().endswith(".mscx"):
                raw, cnt = _muteRedNotesInMscxBytes(raw)
                mutedTotal += cnt
            entries.append((info, raw))
    if mutedTotal == 0:
        return 0
    tmpPath = dst.with_suffix(".mscz.tmp")
    with zipfile.ZipFile(tmpPath, "w") as zout:
        for info, raw in entries:
            zi = zipfile.ZipInfo(filename=info.filename, date_time=_DETERMINISTIC_ZIP_DATE)
            zi.compress_type = info.compress_type
            zout.writestr(zi, raw)
    os.replace(tmpPath, dst)
    return mutedTotal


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
    _assertTrackAFirewall(graph, editorialUrtext)
    cfg = exportCfg or ExportConfig(divisionsPerQuarter=DIVISIONS_PER_QUARTER, gridSubdivision=4)
    smaps = _prepareScoreMaps(
        graph, preset, DIVISIONS_PER_QUARTER, cfg,
        lockedTotalMeasures=lockedTotalMeasures, editorialUrtext=editorialUrtext,
    )

    score = ET.Element("score-partwise", version="4.0")
    ET.SubElement(ET.SubElement(score, "work"), "work-title").text = title
    ident = ET.SubElement(score, "identification")
    ET.SubElement(ET.SubElement(ident, "encoding"), "software").text = "SaveMyMusic 0.2.0"
    if float(graph.leadInSec) > 0.0:
        mf = ET.SubElement(ET.SubElement(ident, "miscellaneous"), "miscellaneous-field", name="savemymusic:lead-in-sec")
        mf.text = f"{float(graph.leadInSec):.4f}"

    partList = ET.SubElement(score, "part-list")
    if _isGrandStaffPiano(preset):
        _writeGrandStaffPiano(score, partList, graph, preset, smaps)
    else:
        _writeMultipartEnsemble(score, partList, graph, preset, smaps)

    ET.indent(score, space="  ")
    xmlText = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(score, encoding="unicode") + "\n"
    dst = Path(outMusicxml)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(xmlText, encoding="utf-8")
    return dst


def _maybeApplyAcousticLayer(
    msczResult: Path,
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    exportCfg: ExportConfig | None,
) -> None:
    cfgEff = exportCfg or ExportConfig()
    if not (cfgEff.applyMusescoreMixerAdapter and (graph.sphereProfile is not None or graph.hallProfile is not None)):
        return
    from engine.export.AcousticLayer import ExternalVST3Spec, applyAcousticLayerToMscz

    vstSpec = (
        ExternalVST3Spec(
            pluginId=cfgEff.externalVst3PluginPath.stem,
            vendor="External",
            vst3Path=cfgEff.externalVst3PluginPath,
        )
        if (cfgEff.externalVst3PluginPath is not None and cfgEff.externalVst3PluginPath.exists())
        else None
    )
    applyAcousticLayerToMscz(
        msczPath=msczResult,
        graph=graph,
        preset=preset,
        stageBaseline=cfgEff.acousticStageBaseline,
        externalVst3=vstSpec,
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
        if editorialUrtext:
            cfgEff = exportCfg or ExportConfig()
            applyRedNotePlaybackPolicyToMscz(msczResult, redNotePlayback=cfgEff.redNotePlayback)
        _maybeApplyAcousticLayer(msczResult, graph, preset, exportCfg)
    return xmlPath, msczResult


def exportCandidateGraphBatch(
    specs: list[BatchExportSpec],
    exportCfg: ExportConfig | None = None,
    musescorePath: Path | None = None,
) -> list[tuple[Path, Path | None]]:
    """Write multiple MusicXML 4.0 scores and convert all `.mscz` targets in 1x `MuseScore4.exe -j`."""
    if not specs:
        return []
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
        )
        xmlPaths.append(xmlP)
        if sp.outMscz is not None:
            dstMscz = Path(sp.outMscz)
            ms4Jobs.append((xmlP, dstMscz))
            msczTargets.append(dstMscz)
        else:
            msczTargets.append(None)

    if ms4Jobs:
        runMusescoreBatch(ms4Jobs, musescorePath=musescorePath)
        cfgEff = exportCfg or ExportConfig()
        for sp, dstMscz in zip(specs, msczTargets):
            if dstMscz is not None:
                if sp.editorialUrtext:
                    applyRedNotePlaybackPolicyToMscz(dstMscz, redNotePlayback=cfgEff.redNotePlayback)
                _maybeApplyAcousticLayer(dstMscz, sp.graph, sp.preset, exportCfg)

    return list(zip(xmlPaths, msczTargets))
