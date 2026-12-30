from __future__ import annotations

import math
import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from engine.export.MuseScoreBridge import convertMusicxmlToMscz, runMusescoreBatch
from engine.Config import ExportConfig
from engine.export.DurationDecomposer import MUSESCORE_FERMATA_STRETCH, computeTokenEffectiveTempo
from engine.export.EngravingLayoutPass import appendScoreDefaults
from engine.export.NoteXMLBuilder import _sanitizeXmlText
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
    "computeTokenEffectiveTempo",
    "exportCandidateGraph",
    "exportCandidateGraphBatch",
    "writeMusicxmlScore",
]


@dataclass(frozen=True)
class BatchExportSpec:
    """One score target for single-process batched `exportCandidateGraphBatch`."""

    graph: CandidateNoteGraph
    preset: InstrumentationPreset
    outMusicxml: str | Path
    outMscz: str | Path | None = None
    title: str = "SaveMyMusic Recovered Score"
    lockedTotalMeasures: int | None = None


def _validateWriteInputs(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    exportCfg: ExportConfig | None,
    lockedTotalMeasures: int | None,
) -> tuple[ExportConfig, int, float]:
    cfg = exportCfg if exportCfg is not None else ExportConfig()
    divisions = int(cfg.divisionsPerQuarter)
    if divisions != 24:
        raise ValueError(f"ExportConfig.divisionsPerQuarter must be 24, got {divisions}")
    if lockedTotalMeasures is not None and int(lockedTotalMeasures) <= 0:
        raise ValueError(f"lockedTotalMeasures must be > 0, got {lockedTotalMeasures!r}")
    if not preset.instruments:
        raise ValueError("InstrumentationPreset must contain at least one instrument")
    leadIn = float(graph.leadInSec)
    if not math.isfinite(leadIn) or leadIn < 0.0:
        raise ValueError(f"Invalid graph.leadInSec: {graph.leadInSec!r}")
    return cfg, divisions, leadIn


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
) -> Path:
    """Serialize a CandidateNoteGraph into clean MusicXML 4.0."""
    cfg, divisions, leadIn = _validateWriteInputs(graph, preset, exportCfg, lockedTotalMeasures)
    smaps = _prepareScoreMaps(graph, preset, divisions, cfg, lockedTotalMeasures=lockedTotalMeasures)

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

    ET.indent(score, space="  ")
    xmlText = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(score, encoding="unicode") + "\n"
    dst = Path(outMusicxml)
    _atomicWriteText(dst, xmlText)
    return dst


def exportCandidateGraph(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    outMusicxml: str | Path,
    outMscz: str | Path | None = None,
    title: str = "SaveMyMusic Recovered Score",
    exportCfg: ExportConfig | None = None,
    musescorePath: Path | None = None,
    lockedTotalMeasures: int | None = None,
) -> tuple[Path, Path | None]:
    """Write MusicXML 4.0 and optionally convert to native `.mscz` via MuseScore 4 CLI."""
    xmlPath = writeMusicxmlScore(
        graph=graph, preset=preset, outMusicxml=outMusicxml,
        title=title, exportCfg=exportCfg, lockedTotalMeasures=lockedTotalMeasures,
    )
    msczResult: Path | None = None
    if outMscz is not None:
        msczResult = convertMusicxmlToMscz(musicxmlPath=xmlPath, msczPath=outMscz, musescorePath=musescorePath)
    return xmlPath.resolve(), (msczResult.resolve() if msczResult is not None else None)


def exportCandidateGraphBatch(
    specs: list[BatchExportSpec],
    exportCfg: ExportConfig | None = None,
    musescorePath: Path | None = None,
) -> list[tuple[Path, Path | None]]:
    """Write multiple MusicXML 4.0 scores and convert all `.mscz` targets in 1x `MuseScore4.exe -f -j`."""
    if not specs:
        return []
    seenPaths: set[Path] = set()
    for sp in specs:
        _validateWriteInputs(sp.graph, sp.preset, exportCfg, sp.lockedTotalMeasures)
        for p in (sp.outMusicxml, sp.outMscz):
            if p is not None:
                rp = Path(p).resolve()
                if rp in seenPaths:
                    raise ValueError(f"Batch export path collision: {rp}")
                seenPaths.add(rp)
    xmlPaths: list[Path] = []
    ms4Jobs: list[tuple[Path, Path]] = []
    msczTargets: list[Path | None] = []
    for sp in specs:
        xmlP = writeMusicxmlScore(
            graph=sp.graph, preset=sp.preset, outMusicxml=sp.outMusicxml,
            title=sp.title, exportCfg=exportCfg, lockedTotalMeasures=sp.lockedTotalMeasures,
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
    return list(zip(xmlPaths, msczTargets))
