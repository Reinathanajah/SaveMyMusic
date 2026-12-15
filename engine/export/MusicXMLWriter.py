from __future__ import annotations

import xml.etree.ElementTree as ET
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
        for sp, dstMscz in zip(specs, msczTargets):
            if dstMscz is not None:
                _maybeApplyAcousticLayer(dstMscz, sp.graph, sp.preset, exportCfg)

    return list(zip(xmlPaths, msczTargets))
