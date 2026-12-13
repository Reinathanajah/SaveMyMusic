from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from engine.CLI import _buildParser
from engine.conductor.ConductorPass import runConductorPass
from engine.conductor.RTree2D import RTree2D
from engine.Config import ConductorConfig, EngineConfig, loadPreset
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.Schema import CandidateNoteGraph, NoteEvent, SegmentStructure, StructureMap


def test_youtube_lossy_active_by_default() -> None:
    cfg = EngineConfig()
    assert cfg.calibration.youtubeCodec == "youtube_opus128"

    parser = _buildParser()
    cal_args = parser.parse_args(["calibrate"])
    rec_args = parser.parse_args(["recover", "dummy.mp4"])
    assert cal_args.youtube_codec == "youtube_opus128"
    assert rec_args.youtube_codec == "youtube_opus128"


def test_rtree_2d_dual_circle_spatial_queries() -> None:
    chamber = loadPreset("chamber_strings")  # 4 strings: violin, viola, cello, contrabass
    notes: list[NoteEvent] = []
    # 20 measures across all 4 string instruments (80 notes) to test multi-level STR R-Tree
    for bar in range(20):
        t0 = bar * 2.0
        for instId, pitch in [("violin", 76), ("viola", 64), ("cello", 48), ("contrabass", 36)]:
            notes.append(
                NoteEvent(
                    instrumentId=instId,
                    midiPitch=pitch,
                    onsetSec=t0,
                    offsetSec=t0 + 1.8,
                )
            )

    rtree = RTree2D(notes, chamber, maxEntries=8)
    assert len(rtree) == 80
    assert rtree.height >= 2

    # Dual circle at t = 10.5 s (bar 5):
    # - Horizontal Circle 1 (radius 2.1s on violin): catches bars 4, 5, 6 on violin only
    # - Vertical Circle 2 (radius 0.5s on strings family): catches all 4 string instruments in bar 5
    horiz, vert = rtree.queryDualCircle(
        tCenter=10.5,
        timeRadiusSec=2.1,
        verticalRadiusSec=0.5,
        instrumentId="violin",
        family="strings",
    )
    assert all(h.note.instrumentId == "violin" for h in horiz)
    assert len(horiz) >= 3
    assert {v.note.instrumentId for v in vert} == {"violin", "viola", "cello", "contrabass"}


def test_conductor_family_promotion_hairpins_and_mscz_export(
    tmp_path: Path, musescore_bin: Path
) -> None:
    chamber = loadPreset("chamber_strings")
    beat = 0.5  # 120 BPM

    notes = [
        # Measure 1 (0..2s): 3 strings at 'f', masked Viola outlier at 'mf' -> promoted to 'f'
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=0.0, offsetSec=1.9, dynamic="f"),
        NoteEvent(instrumentId="viola", midiPitch=64, onsetSec=0.0, offsetSec=1.9, dynamic="mf"),
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=1.9, dynamic="f"),
        NoteEvent(instrumentId="contrabass", midiPitch=36, onsetSec=0.0, offsetSec=1.9, dynamic="f"),
        # Measures 2-3 (2..6s): Violin crescendo ramp pp -> p -> mp -> mf -> f
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=4 * beat, offsetSec=5 * beat, dynamic="pp"),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=5 * beat, offsetSec=6 * beat, dynamic="p"),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=6 * beat, offsetSec=7 * beat, dynamic="mp"),
        NoteEvent(instrumentId="violin", midiPitch=77, onsetSec=7 * beat, offsetSec=8 * beat, dynamic="mf"),
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=8 * beat, offsetSec=9 * beat, dynamic="f"),
        # Measures 4-5 (6..10s): Violin diminuendo ramp f -> mf -> mp -> p
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=12 * beat, offsetSec=13 * beat, dynamic="f"),
        NoteEvent(instrumentId="violin", midiPitch=77, onsetSec=13 * beat, offsetSec=14 * beat, dynamic="mf"),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=14 * beat, offsetSec=15 * beat, dynamic="mp"),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=15 * beat, offsetSec=16 * beat, dynamic="p"),
    ]

    graph = CandidateNoteGraph(
        presetName=chamber.name,
        durationSec=10.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        notes=notes,
    )
    outGraph, report = runConductorPass(graph, chamber, cfg=ConductorConfig())

    assert report.familyPromotions >= 1
    violaBar1 = [n for n in outGraph.notes if n.instrumentId == "viola"][0]
    assert violaBar1.dynamic == "f"

    wedgeTypes = [h.wedgeType for h in report.hairpins]
    assert "crescendo" in wedgeTypes
    assert "diminuendo" in wedgeTypes

    # Verify MusicXML 4.0 <wedge> serialization and native MuseScore 4 .mscz import
    xmlPath, msczPath = exportCandidateGraph(
        graph=outGraph,
        preset=chamber,
        outMusicxml=tmp_path / "conducted.musicxml",
        outMscz=tmp_path / "conducted.mscz",
        musescorePath=musescore_bin,
    )
    root = ET.parse(str(xmlPath)).getroot()
    emittedWedges = [w.attrib["type"] for w in root.findall(".//wedge")]
    assert "crescendo" in emittedWedges
    assert "diminuendo" in emittedWedges
    assert "stop" in emittedWedges
    assert msczPath is not None and zipfile.is_zipfile(msczPath)


def test_conductor_detects_ritardando_and_accelerando_tempo_curves(tmp_path: Path) -> None:
    chamber = loadPreset("chamber_strings")

    # Build beat times with a clear rit. (dt: 0.50 -> 0.56 -> 0.63 -> 0.72 -> 0.82)
    # followed by steady tempo and an accel. (dt: 0.75 -> 0.67 -> 0.59 -> 0.51 -> 0.44)
    dts = [0.50, 0.50, 0.50, 0.56, 0.63, 0.72, 0.82, 0.80, 0.80, 0.75, 0.67, 0.59, 0.51, 0.44]
    beats = [0.0]
    for dt in dts:
        beats.append(round(beats[-1] + dt, 4))

    structure = StructureMap(
        sourcePath=tmp_path / "tempo.wav",
        durationSec=beats[-1] + 0.5,
        sampleRate=44100,
        globalTempoBpm=100.0,
        segments=[
            SegmentStructure(
                segmentIndex=0,
                startSec=0.0,
                endSec=beats[-1] + 0.5,
                tempoBpm=100.0,
                beatTimesSec=beats,
            )
        ],
    )
    notes = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=t, offsetSec=t + 0.35)
        for t in beats[:-1]
    ]
    graph = CandidateNoteGraph(
        presetName=chamber.name,
        durationSec=beats[-1] + 0.5,
        tempoBpm=100.0,
        notes=notes,
    )
    outGraph, report = runConductorPass(graph, chamber, structure=structure, cfg=ConductorConfig())
    labels = [c.label for c in report.tempoCurves]
    assert "rit." in labels
    assert "accel." in labels

    xmlPath, _ = exportCandidateGraph(
        graph=outGraph,
        preset=chamber,
        outMusicxml=tmp_path / "tempo_curves.musicxml",
        outMscz=None,
    )
    root = ET.parse(str(xmlPath)).getroot()
    words = [w.text for w in root.findall(".//direction-type/words")]
    assert "rit." in words
    assert "accel." in words
