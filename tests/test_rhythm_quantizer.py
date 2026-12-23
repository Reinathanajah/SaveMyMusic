from __future__ import annotations

from pathlib import Path

import pytest

from engine.conductor.BeamingRules import (
    BeamableToken,
    computeMeasureBeams,
    meterBeatGroupsDivs,
)
from engine.conductor.RhythmQuantizer import (
    DIVISIONS_PER_QUARTER,
    quantizeGraphDp,
    splitSlotAcrossBarlines,
)
from engine.Config import ConductorConfig, loadPreset
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.Schema import CandidateNoteGraph, NoteEvent
from tests._xml_helpers import (
    auditMusicxmlDurationConservation,
    inspectMsczArchive,
    parseXmlRootNoNs,
)


def _buildThreeGridNotes(beat: float) -> list[NoteEvent]:
    notes: list[NoteEvent] = []
    for b in (0, 1):
        for k in range(4):
            on = (b + k * 0.25) * beat
            notes.append(NoteEvent(instrumentId="violin", midiPitch=72 + k, onsetSec=on, offsetSec=on + 0.24 * beat))
    for b in (2, 3):
        for k in range(3):
            on = (b + k / 3.0) * beat
            notes.append(NoteEvent(instrumentId="violin", midiPitch=76 + k, onsetSec=on, offsetSec=on + 0.32 * beat))
    for b in (4, 5):
        for k in range(8):
            on = (b + k * 0.125) * beat
            notes.append(NoteEvent(instrumentId="violin", midiPitch=72 + (k % 4), onsetSec=on, offsetSec=on + 0.12 * beat))
    return notes


def test_dp_quantizer_selects_16th_triplet_12th_and_32nd_grids() -> None:
    """
    Verify deterministic Viterbi DP beat-grid selection, note conservation, and division alignment:
      - Beats 0-1: binary 16th-note subdivisions -> '1/16' (6-div step)
      - Beats 2-3: eighth-note triplets -> '1/12' (8-div step)
      - Beats 4-5: 32nd-note subdivisions -> '1/32' (3-div step)
    """
    chamber = loadPreset("chamber_strings")
    beat = 0.5  # 120 BPM
    notes = _buildThreeGridNotes(beat)

    graph = CandidateNoteGraph(presetName=chamber.name, durationSec=6 * beat, tempoBpm=120.0, notes=notes)
    qGraph, beatGrids = quantizeGraphDp(graph, cfg=ConductorConfig())

    assert len(qGraph.quantizedSlots) == len(notes), (
        f"Note count mismatch: expected {len(notes)}, got {len(qGraph.quantizedSlots)}"
    )
    assert beatGrids[:6] == ["1/16", "1/16", "1/12", "1/12", "1/32", "1/32"], f"Unexpected beatGrids: {beatGrids}"

    beat0Starts = [s.startDiv for s in qGraph.quantizedSlots if 0 <= s.startDiv < 24]
    tripStarts = [s.startDiv for s in qGraph.quantizedSlots if 48 <= s.startDiv < 72]
    beat4Starts = [s.startDiv for s in qGraph.quantizedSlots if 96 <= s.startDiv < 120]
    assert beat0Starts == [0, 6, 12, 18], f"16th beat-0 alignment mismatch: {beat0Starts}"
    assert tripStarts == [48, 56, 64], f"Triplet beat-2 alignment mismatch: {tripStarts}"
    assert beat4Starts == [96, 99, 102, 105, 108, 111, 114, 117], f"32nd beat-4 alignment mismatch: {beat4Starts}"
    assert all(s.endDiv > s.startDiv for s in qGraph.quantizedSlots), "Detected non-positive quantized slot duration"


def _buildBarlineTripletGraph(chamber) -> CandidateNoteGraph:
    beat = 0.5  # 120 BPM, 4/4 -> 96 divs/bar
    notes = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0 * beat, offsetSec=0.33 * beat),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.333 * beat, offsetSec=0.66 * beat),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=0.667 * beat, offsetSec=0.99 * beat),
        NoteEvent(instrumentId="violin", midiPitch=77, onsetSec=1.0 * beat, offsetSec=1.49 * beat),
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=1.5 * beat, offsetSec=1.99 * beat),
        # Crosses barline between measure 1 and measure 2 -> MUST tie!
        NoteEvent(instrumentId="violin", midiPitch=81, onsetSec=3.5 * beat, offsetSec=5.0 * beat),
    ]
    return CandidateNoteGraph(
        presetName=chamber.name, durationSec=8 * beat, tempoBpm=120.0, timeSigNum=4, timeSigDen=4, notes=notes
    )


def _assertXmlTupletsAndBeams(root) -> None:
    timeMods = root.findall(".//time-modification")
    assert timeMods, "Expected <time-modification> tags for 1/12 triplets"
    ratios = {(tm.findtext("actual-notes"), tm.findtext("normal-notes")) for tm in timeMods}
    assert ratios == {("3", "2")}, f"Expected 3:2 triplet <time-modification>, got {ratios}"

    tupletTypes = [t.attrib.get("type") for t in root.findall(".//notations/tuplet")]
    assert tupletTypes.count("start") >= 1, f"Missing <tuplet type='start'>: {tupletTypes}"
    assert tupletTypes.count("start") == tupletTypes.count("stop"), f"Unbalanced <tuplet> tags: {tupletTypes}"

    beamTexts = [(b.text or "").strip() for b in root.findall(".//beam")]
    assert beamTexts.count("begin") >= 1, f"Missing <beam>begin</beam>: {beamTexts}"
    assert beamTexts.count("begin") == beamTexts.count("end"), f"Unbalanced <beam> tags: {beamTexts}"


def _assertXmlTieTupletAndBeams(xmlPath: Path) -> None:
    audit = auditMusicxmlDurationConservation(xmlPath)
    assert audit["durErr"] == 0, f"MusicXML duration conservation failed: {audit['errors']}"
    assert int(audit["measuresChecked"]) >= 2, f"Expected >= 2 non-empty measures checked, got {audit}"

    root = parseXmlRootNoNs(xmlPath)
    _assertXmlTupletsAndBeams(root)

    # Verify explicit <tie type="start"> in bar 1 and <tie type="stop"> in bar 2 on A5 (midiPitch=81)
    measures = root.findall("part")[0].findall("measure")
    bar1Ties = [t.attrib.get("type") for t in measures[0].findall(".//note/tie")]
    bar2Ties = [t.attrib.get("type") for t in measures[1].findall(".//note/tie")]
    assert "start" in bar1Ties, f"Missing <tie type='start'> in measure 1: {bar1Ties}"
    assert "stop" in bar2Ties, f"Missing <tie type='stop'> in measure 2: {bar2Ties}"


def test_barline_tie_splitting_and_triplet_musicxml_integrity(tmp_path: Path) -> None:
    """FX132.1: Verify exact barline split divs, <tie> start/stop, 3:2 triplet, and _xml_helpers audit."""
    chamber = loadPreset("chamber_strings")
    qGraph, _ = quantizeGraphDp(_buildBarlineTripletGraph(chamber), cfg=ConductorConfig())

    crossSlot = next(s for s in qGraph.quantizedSlots if s.midiPitch == 81)
    segs = splitSlotAcrossBarlines(crossSlot, measureDivs=96, totalMeasures=2)
    assert len(segs) == 2, f"Expected 2 tied segments across barline, got {segs}"
    assert (segs[0].measureIndex, segs[0].startDiv, segs[0].endDiv) == (0, 84, 96), f"Bad bar-1 segment: {segs[0]}"
    assert segs[0].tiedToNext is True and segs[0].tiedFromPrev is False, f"Bad bar-1 tie flags: {segs[0]}"
    assert (segs[1].measureIndex, segs[1].startDiv, segs[1].endDiv) == (1, 0, 24), f"Bad bar-2 segment: {segs[1]}"
    assert segs[1].tiedFromPrev is True and segs[1].tiedToNext is False, f"Bad bar-2 tie flags: {segs[1]}"

    xmlPath, _ = exportCandidateGraph(
        graph=qGraph,
        preset=chamber,
        outMusicxml=tmp_path / "quantized_triplet.musicxml",
        outMscz=None,
    )
    _assertXmlTieTupletAndBeams(xmlPath)


@pytest.mark.live_ms4
def test_barline_tie_splitting_and_triplet_mscz_integrity(
    tmp_path: Path, musescore_bin: Path
) -> None:
    """Live MuseScore 4 .mscz export integrity check via tests._xml_helpers.inspectMsczArchive."""
    chamber = loadPreset("chamber_strings")
    qGraph, _ = quantizeGraphDp(_buildBarlineTripletGraph(chamber), cfg=ConductorConfig())
    xmlPath, msczPath = exportCandidateGraph(
        graph=qGraph,
        preset=chamber,
        outMusicxml=tmp_path / "quantized_triplet_live.musicxml",
        outMscz=tmp_path / "quantized_triplet_live.mscz",
        musescorePath=musescore_bin,
    )
    assert xmlPath.is_file() and msczPath is not None, "Expected MusicXML and MSCZ outputs"
    archive = inspectMsczArchive(msczPath)
    assert archive["hasScore"] is True and int(archive["measureCount"]) >= 2, f"Invalid .mscz archive: {archive}"


def test_dp_quantizer_dynamic_grid_rubato_and_leadin(tmp_path: Path) -> None:
    """FX132.2: Exercise production useDynamicGrid=True with rubato beatTimesSec, leadInSec=0.75, 3/4, and 6/8."""
    chamber = loadPreset("chamber_strings")
    leadInSec = 0.75

    # (a) 3/4 rubato (2 bars = 6 beats starting at leadInSec=0.75)
    rubatoDts = [0.48, 0.54, 0.62, 0.50, 0.56, 0.60]
    beats34 = [leadInSec]
    for dt in rubatoDts:
        beats34.append(round(beats34[-1] + dt, 4))

    notes34 = [
        NoteEvent(
            instrumentId="violin",
            midiPitch=72 + k,
            onsetSec=beats34[k],
            offsetSec=beats34[k] + 0.85 * rubatoDts[k],
        )
        for k in range(6)
    ]
    g34 = CandidateNoteGraph(
        presetName=chamber.name,
        durationSec=beats34[-1] + 0.1,
        tempoBpm=110.0,
        timeSigNum=3,
        timeSigDen=4,
        beatTimesSec=beats34,
        notes=notes34,
    )
    q34, _ = quantizeGraphDp(g34, cfg=ConductorConfig())
    starts34 = [s.startDiv for s in q34.quantizedSlots]
    assert starts34 == [0, 24, 48, 72, 96, 120], f"Rubato 3/4 with leadInSec=0.75 misaligned: {starts34}"
    xml34, _ = exportCandidateGraph(q34, chamber, tmp_path / "rubato_34.musicxml", outMscz=None)
    audit34 = auditMusicxmlDurationConservation(xml34, expectedDivsPerMeasure=72)
    assert audit34["durErr"] == 0, f"3/4 rubato MusicXML duration error: {audit34['errors']}"

    # (b) 6/8 compound meter (2 bars = 4 dotted-quarter beats, 72 divs/bar) with leadInSec=0.75
    beats68 = [leadInSec + k * 0.75 for k in range(5)]  # 0.75s per dotted quarter -> 0.25s per eighth
    notes68 = [
        NoteEvent(
            instrumentId="violin",
            midiPitch=69 + (k % 6),
            onsetSec=leadInSec + k * 0.25,
            offsetSec=leadInSec + k * 0.25 + 0.22,
        )
        for k in range(12)
    ]
    g68 = CandidateNoteGraph(
        presetName=chamber.name,
        durationSec=beats68[-1] + 0.1,
        tempoBpm=120.0,
        timeSigNum=6,
        timeSigDen=8,
        beatTimesSec=beats68,
        notes=notes68,
    )
    q68, _ = quantizeGraphDp(g68, cfg=ConductorConfig())
    assert len(q68.quantizedSlots) == 12, f"6/8 compound meter lost notes: {len(q68.quantizedSlots)}"
    xml68, _ = exportCandidateGraph(q68, chamber, tmp_path / "compound_68.musicxml", outMscz=None)
    audit68 = auditMusicxmlDurationConservation(xml68, expectedDivsPerMeasure=72)
    assert audit68["durErr"] == 0, f"6/8 MusicXML duration error: {audit68['errors']}"


def test_standard_meter_beaming_44_34_and_68() -> None:
    """FX132.2: Verify 4/4, 3/4, 6/8, 5/8 beaming plus multi-level 16th (L1+L2) and 32nd (L1+L2+L3) beams."""
    # 4/4: 8 eighth notes -> 4 separate quarter-beat beamed pairs
    assert meterBeatGroupsDivs(4, 4, DIVISIONS_PER_QUARTER) == [(0, 24), (24, 48), (48, 72), (72, 96)]
    toks44 = [BeamableToken(i * 12, 12, "eighth", isRest=False) for i in range(8)]
    beams44 = computeMeasureBeams(toks44, 4, 4, DIVISIONS_PER_QUARTER)
    assert beams44 == [[(1, "begin")], [(1, "end")]] * 4, f"4/4 eighth beams mismatch: {beams44}"

    # 3/4: 6 eighth notes -> 3 quarter-beat beamed pairs
    assert meterBeatGroupsDivs(3, 4, DIVISIONS_PER_QUARTER) == [(0, 24), (24, 48), (48, 72)]
    toks34 = [BeamableToken(i * 12, 12, "eighth", isRest=False) for i in range(6)]
    beams34 = computeMeasureBeams(toks34, 3, 4, DIVISIONS_PER_QUARTER)
    assert beams34 == [[(1, "begin")], [(1, "end")]] * 3, f"3/4 eighth beams mismatch: {beams34}"

    # 6/8: 6 eighth notes -> 2 compound dotted-quarter groups of 3 eighths each
    assert meterBeatGroupsDivs(6, 8, DIVISIONS_PER_QUARTER) == [(0, 36), (36, 72)]
    toks68 = [BeamableToken(i * 12, 12, "eighth", isRest=False) for i in range(6)]
    beams68 = computeMeasureBeams(toks68, 6, 8, DIVISIONS_PER_QUARTER)
    assert beams68 == [
        [(1, "begin")], [(1, "continue")], [(1, "end")],
        [(1, "begin")], [(1, "continue")], [(1, "end")],
    ], f"6/8 compound beams mismatch: {beams68}"

    # Rest interruption prevents beaming across silence
    toksRest = [
        BeamableToken(0, 12, "eighth", isRest=False),
        BeamableToken(12, 12, "eighth", isRest=True),
        BeamableToken(24, 12, "eighth", isRest=False),
    ]
    assert computeMeasureBeams(toksRest, 3, 4, DIVISIONS_PER_QUARTER) == [[], [], []]


def test_multilevel_16th_32nd_and_additive_58_beaming() -> None:
    """FX132.2: Verify 5/8 additive beaming, multi-level 16th (L1+L2) & 32nd (L1+L2+L3) beams, and beatType=0 guard."""
    assert meterBeatGroupsDivs(5, 8, DIVISIONS_PER_QUARTER) == [(0, 36), (36, 60)]
    toks58 = [BeamableToken(i * 12, 12, "eighth", isRest=False) for i in range(5)]
    beams58 = computeMeasureBeams(toks58, 5, 8, DIVISIONS_PER_QUARTER)
    assert beams58 == [
        [(1, "begin")], [(1, "continue")], [(1, "end")],
        [(1, "begin")], [(1, "end")],
    ], f"5/8 additive beams mismatch: {beams58}"

    toks16 = [BeamableToken(i * 6, 6, "16th", isRest=False) for i in range(4)]
    beams16 = computeMeasureBeams(toks16, 4, 4, DIVISIONS_PER_QUARTER)
    assert beams16 == [
        [(1, "begin"), (2, "begin")],
        [(1, "continue"), (2, "continue")],
        [(1, "continue"), (2, "continue")],
        [(1, "end"), (2, "end")],
    ], f"16th multi-level beams mismatch: {beams16}"

    toks32 = [BeamableToken(i * 3, 3, "32nd", isRest=False) for i in range(4)]
    beams32 = computeMeasureBeams(toks32, 4, 4, DIVISIONS_PER_QUARTER)
    assert beams32 == [
        [(1, "begin"), (2, "begin"), (3, "begin")],
        [(1, "continue"), (2, "continue"), (3, "continue")],
        [(1, "continue"), (2, "continue"), (3, "continue")],
        [(1, "end"), (2, "end"), (3, "end")],
    ], f"32nd multi-level beams mismatch: {beams32}"

    with pytest.raises(ValueError):
        meterBeatGroupsDivs(4, 0, DIVISIONS_PER_QUARTER)
