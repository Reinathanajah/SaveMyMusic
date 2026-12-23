from __future__ import annotations

from pathlib import Path

import pytest

from engine.CLI import buildParser
from engine.conductor.ConductorPass import runConductorPass
from engine.conductor.RTree2D import RTree2D
from engine.Config import ConductorConfig, EngineConfig, loadPreset
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.Schema import CandidateNoteGraph, NoteEvent, SegmentStructure, StructureMap
from tests._xml_helpers import inspectMsczArchive, parseXmlRootNoNs


def test_youtube_lossy_active_by_default() -> None:
    cfg = EngineConfig()
    assert cfg.calibration.youtubeCodec == "youtube_opus128", (
        f"Expected default youtubeCodec='youtube_opus128', got {cfg.calibration.youtubeCodec!r}"
    )
    assert cfg.calibration.youtubeCodec == cfg.dna.codecProfile, (
        f"Codec split-brain: calibration={cfg.calibration.youtubeCodec!r} != dna={cfg.dna.codecProfile!r}"
    )

    parser = buildParser()
    calArgs = parser.parse_args(["calibrate"])
    recArgs = parser.parse_args(["recover", "dummy.mp4"])
    assert calArgs.youtube_codec == "youtube_opus128", f"calibrate default codec={calArgs.youtube_codec!r}"
    assert recArgs.youtube_codec == "youtube_opus128", f"recover default codec={recArgs.youtube_codec!r}"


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
    # Append unregistered instrument note to prove Ghost Rank-0 cannot leak into violin or strings
    notesWithGhost = notes + [
        NoteEvent(instrumentId="timpani", midiPitch=45, onsetSec=10.2, offsetSec=10.9)
    ]

    rtree = RTree2D(notesWithGhost, chamber, maxEntries=8)
    assert len(rtree) == 80, f"Unregistered instrument polluted RTree count: expected 80, got {len(rtree)}"
    assert rtree.height >= 2, f"Expected multi-level STR height >= 2, got {rtree.height}"

    # Dual circle at t = 10.5 s (bar 5):
    # - Horizontal Circle 1 (radius 2.1s -> [8.4, 12.6] on violin): exact bars 4, 5, 6 (t=8.0, 10.0, 12.0)
    # - Vertical Circle 2 (radius 0.5s -> [10.0, 11.0] on strings): exact 4 instruments in bar 5 (t=10.0)
    horiz, vert = rtree.queryDualCircle(
        tCenter=10.5,
        timeRadiusSec=2.1,
        verticalRadiusSec=0.5,
        instrumentId="violin",
        family="strings",
    )
    horizExact = {(h.note.instrumentId, h.note.midiPitch, round(h.note.onsetSec, 4)) for h in horiz}
    expectedHoriz = {("violin", 76, 8.0), ("violin", 76, 10.0), ("violin", 76, 12.0)}
    assert len(horiz) == 3 and horizExact == expectedHoriz, (
        f"Horizontal query exact set mismatch: got {horizExact} (len={len(horiz)}), expected {expectedHoriz}"
    )

    vertExact = {(v.note.instrumentId, v.note.midiPitch, round(v.note.onsetSec, 4)) for v in vert}
    expectedVert = {
        ("violin", 76, 10.0),
        ("viola", 64, 10.0),
        ("cello", 48, 10.0),
        ("contrabass", 36, 10.0),
    }
    assert len(vert) == 4 and vertExact == expectedVert, (
        f"Vertical query exact set mismatch: got {vertExact} (len={len(vert)}), expected {expectedVert}"
    )

    # Negative guard: radiusSec < 0 must fail loud (no superset-containment inversion)
    with pytest.raises(ValueError):
        rtree.queryTimeCircle(10.5, -0.5, "violin")
    with pytest.raises(ValueError):
        rtree.queryEnsembleCircle(10.5, -0.25, "strings")


def _buildChamberConductorGraph(chamber) -> CandidateNoteGraph:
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
    return CandidateNoteGraph(
        presetName=chamber.name,
        durationSec=10.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        notes=notes,
    )


def _extractWedgesByPart(xmlPath: Path) -> tuple[str, dict[str, list[str]]]:
    root = parseXmlRootNoNs(xmlPath)
    partNames = {
        sp.attrib["id"]: (sp.findtext("part-name") or "").lower()
        for sp in root.findall(".//part-list/score-part")
    }
    wedgesByPart = {
        part.attrib["id"]: [w.attrib["type"] for w in part.findall(".//wedge")]
        for part in root.findall("part")
    }
    violinPid = next(pid for pid, name in partNames.items() if "violin" in name)
    return violinPid, wedgesByPart


def test_conductor_soloist_protection_no_demotion() -> None:
    """F-02: Soloist violin at 'f' over 3 accompaniment strings at 'mp' must NOT be demoted."""
    chamber = loadPreset("chamber_strings")
    soloGraph = CandidateNoteGraph(
        presetName=chamber.name,
        durationSec=2.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=0.0, offsetSec=1.8, dynamic="f"),
            NoteEvent(instrumentId="viola", midiPitch=64, onsetSec=0.0, offsetSec=1.8, dynamic="mp"),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=1.8, dynamic="mp"),
            NoteEvent(instrumentId="contrabass", midiPitch=36, onsetSec=0.0, offsetSec=1.8, dynamic="mp"),
        ],
    )
    soloOut, soloRep = runConductorPass(soloGraph, chamber, cfg=ConductorConfig())
    soloViolin = next(n for n in soloOut.notes if n.instrumentId == "violin")
    assert soloRep.familyPromotions == 0, f"Unexpected demotion count: {soloRep.familyPromotions}"
    assert soloViolin.dynamic == "f", f"Soloist violin was falsely demoted to {soloViolin.dynamic!r}"


def _assertBalancedViolinWedges(xmlPath: Path) -> None:
    violinPid, wedgesByPart = _extractWedgesByPart(xmlPath)
    vlnWedges = wedgesByPart[violinPid]
    nOpen = vlnWedges.count("crescendo") + vlnWedges.count("diminuendo")
    nStop = vlnWedges.count("stop")
    assert vlnWedges.count("crescendo") >= 1, f"Missing crescendo wedge on violin {violinPid}: {vlnWedges}"
    assert vlnWedges.count("diminuendo") >= 1, f"Missing diminuendo wedge on violin {violinPid}: {vlnWedges}"
    assert nOpen == nStop, f"Unbalanced <wedge> tags on violin: open={nOpen} != stop={nStop} ({vlnWedges})"
    nonViolinWedges = {pid: w for pid, w in wedgesByPart.items() if pid != violinPid and w}
    assert nonViolinWedges == {}, f"Non-violin parts received unexpected wedges: {nonViolinWedges}"


def test_conductor_family_promotion_and_balanced_xml_wedges(tmp_path: Path) -> None:
    """Verify upward family promotion and balanced violin <wedge> XML via tests._xml_helpers."""
    chamber = loadPreset("chamber_strings")
    graph = _buildChamberConductorGraph(chamber)
    origDyns = [n.dynamic for n in graph.notes]

    outGraph, report = runConductorPass(graph, chamber, cfg=ConductorConfig())
    assert [n.dynamic for n in graph.notes] == origDyns, "Input graph notes were mutated in-place"
    assert report.familyPromotions == 1, f"Expected exactly 1 viola promotion, got {report.familyPromotions}"
    violaBar1 = next(n for n in outGraph.notes if n.instrumentId == "viola")
    assert violaBar1.dynamic == "f", f"Masked viola should promote mf->f, got {violaBar1.dynamic!r}"

    cresc = [h for h in report.hairpins if h.wedgeType == "crescendo"]
    dimin = [h for h in report.hairpins if h.wedgeType == "diminuendo"]
    assert len(cresc) == 1 and cresc[0].instrumentId == "violin", f"Unexpected crescendo hairpins: {cresc}"
    assert len(dimin) == 1 and dimin[0].instrumentId == "violin", f"Unexpected diminuendo hairpins: {dimin}"
    assert 2.0 <= cresc[0].startSec < cresc[0].endSec <= 6.0, f"Crescendo out of measures 2-3: {cresc[0]}"
    assert 6.0 <= dimin[0].startSec < dimin[0].endSec <= 10.0, f"Diminuendo out of measures 4-5: {dimin[0]}"

    xmlPath, _ = exportCandidateGraph(
        graph=outGraph,
        preset=chamber,
        outMusicxml=tmp_path / "conducted.musicxml",
        outMscz=None,
    )
    _assertBalancedViolinWedges(xmlPath)


@pytest.mark.live_ms4
def test_conductor_family_promotion_hairpins_and_mscz_export(
    tmp_path: Path, musescore_bin: Path
) -> None:
    chamber = loadPreset("chamber_strings")
    outGraph, _ = runConductorPass(_buildChamberConductorGraph(chamber), chamber, cfg=ConductorConfig())
    xmlPath, msczPath = exportCandidateGraph(
        graph=outGraph,
        preset=chamber,
        outMusicxml=tmp_path / "conducted_live.musicxml",
        outMscz=tmp_path / "conducted_live.mscz",
        musescorePath=musescore_bin,
    )
    assert xmlPath.is_file() and msczPath is not None, "Expected MusicXML and MSCZ outputs"
    archive = inspectMsczArchive(msczPath)
    assert archive["hasScore"] is True and int(archive["measureCount"]) >= 5, (
        f"Corrupt or incomplete .mscz archive: {archive}"
    )


def _assertTempoCurveDirections(curves) -> None:
    ritCurves = [c for c in curves if c.label == "rit."]
    accelCurves = [c for c in curves if c.label == "accel."]
    assert len(ritCurves) == 1, f"Expected exactly 1 rit. curve, got {curves}"
    assert len(accelCurves) == 1, f"Expected exactly 1 accel. curve, got {curves}"
    rit, acc = ritCurves[0], accelCurves[0]
    assert rit.endSec > rit.startSec and rit.endBpm < rit.startBpm, f"rit. must slow down: {rit}"
    assert rit.endSec <= 5.5, f"rit. drifted past first half: {rit}"
    assert acc.endSec > acc.startSec and acc.endBpm > acc.startBpm, f"accel. must speed up: {acc}"
    assert acc.startSec >= rit.endSec, f"accel. overlapped or preceded rit.: rit={rit}, acc={acc}"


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
    _assertTempoCurveDirections(report.tempoCurves)

    xmlPath, _ = exportCandidateGraph(
        graph=outGraph,
        preset=chamber,
        outMusicxml=tmp_path / "tempo_curves.musicxml",
        outMscz=None,
    )
    root = parseXmlRootNoNs(xmlPath)
    words = [w.text for w in root.findall(".//direction-type/words")]
    assert "rit." in words, f"Missing 'rit.' in MusicXML words: {words}"
    assert "accel." in words, f"Missing 'accel.' in MusicXML words: {words}"
