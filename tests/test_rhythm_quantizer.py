from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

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


def test_dp_quantizer_selects_16th_triplet_12th_and_32nd_grids() -> None:
    """
    Verify deterministic Viterbi DP beat-grid selection across:
      - Beats 0-1: binary 16th-note subdivisions -> '1/16' (6-div step)
      - Beats 2-3: eighth-note triplets -> '1/12' (8-div step)
      - Beats 4-5: 32nd-note subdivisions -> '1/32' (3-div step)
    """
    chamber = loadPreset("chamber_strings")
    beat = 0.5  # 120 BPM
    notes: list[NoteEvent] = []

    # Beats 0-1: 16th notes
    for b in (0, 1):
        for k in range(4):
            on = (b + k * 0.25) * beat
            notes.append(NoteEvent(instrumentId="violin", midiPitch=72 + k, onsetSec=on, offsetSec=on + 0.24 * beat))

    # Beats 2-3: true eighth-note triplets (1/3 beat = 8 divs)
    for b in (2, 3):
        for k in range(3):
            on = (b + k / 3.0) * beat
            notes.append(NoteEvent(instrumentId="violin", midiPitch=76 + k, onsetSec=on, offsetSec=on + 0.32 * beat))

    # Beats 4-5: 32nd-note run (1/8 beat = 3 divs)
    for b in (4, 5):
        for k in range(8):
            on = (b + k * 0.125) * beat
            notes.append(NoteEvent(instrumentId="violin", midiPitch=72 + (k % 4), onsetSec=on, offsetSec=on + 0.12 * beat))

    graph = CandidateNoteGraph(
        presetName=chamber.name,
        durationSec=6 * beat,
        tempoBpm=120.0,
        notes=notes,
    )
    qGraph, beatGrids = quantizeGraphDp(graph, cfg=ConductorConfig())

    assert beatGrids[0] == "1/16" and beatGrids[1] == "1/16"
    assert beatGrids[2] == "1/12" and beatGrids[3] == "1/12"
    assert beatGrids[4] == "1/32" and beatGrids[5] == "1/32"

    # Verify exact integer division alignment for triplet beat 2 (48, 56, 64)
    tripStarts = [s.startDiv for s in qGraph.quantizedSlots if 48 <= s.startDiv < 72]
    assert tripStarts == [48, 56, 64]


def test_barline_tie_splitting_and_triplet_musicxml_mscz_integrity(
    tmp_path: Path, musescore_bin: Path
) -> None:
    chamber = loadPreset("chamber_strings")
    beat = 0.5  # 120 BPM, 4/4 -> 4 beats/bar = 96 divs/bar

    notes = [
        # Beat 0: eighth-note triplet (0, 1/3, 2/3)
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0 * beat, offsetSec=0.33 * beat),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.333 * beat, offsetSec=0.66 * beat),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=0.667 * beat, offsetSec=0.99 * beat),
        # Beats 1-2: beamed eighth notes
        NoteEvent(instrumentId="violin", midiPitch=77, onsetSec=1.0 * beat, offsetSec=1.49 * beat),
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=1.5 * beat, offsetSec=1.99 * beat),
        # Beat 3.5 -> Beat 5.0: crosses barline between measure 1 and measure 2 -> MUST tie!
        NoteEvent(instrumentId="violin", midiPitch=81, onsetSec=3.5 * beat, offsetSec=5.0 * beat),
    ]
    graph = CandidateNoteGraph(
        presetName=chamber.name,
        durationSec=8 * beat,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        notes=notes,
    )
    qGraph, _ = quantizeGraphDp(graph, cfg=ConductorConfig())

    # Check deterministic barline split on the crossing note (84..120 -> [84..96 tied_to_next], [0..24 tied_from_prev])
    crossSlot = [s for s in qGraph.quantizedSlots if s.midiPitch == 81][0]
    segs = splitSlotAcrossBarlines(crossSlot, measureDivs=96, totalMeasures=2)
    assert len(segs) == 2
    assert segs[0].measureIndex == 0 and segs[0].tiedToNext is True and segs[0].tiedFromPrev is False
    assert segs[1].measureIndex == 1 and segs[1].tiedFromPrev is True and segs[1].tiedToNext is False

    xmlPath, msczPath = exportCandidateGraph(
        graph=qGraph,
        preset=chamber,
        outMusicxml=tmp_path / "quantized_triplet.musicxml",
        outMscz=tmp_path / "quantized_triplet.mscz",
        musescorePath=musescore_bin,
    )
    root = ET.parse(str(xmlPath)).getroot()

    # Verify <time-modification> triplet tags and <beam> tags are emitted
    assert root.findall(".//time-modification"), "Expected <time-modification> tags for 1/12 triplets"
    assert root.findall(".//beam"), "Expected <beam> tags for beamed eighth/triplet groups"

    # Strict measure duration sum invariant (96 divs/bar across all parts & voices)
    for part in root.findall("part"):
        for measure in part.findall("measure"):
            voiceTotals: dict[str, int] = {}
            for note in measure.findall("note"):
                if note.find("chord") is not None:
                    continue
                v = note.findtext("voice", "1")
                voiceTotals[v] = voiceTotals.get(v, 0) + int(note.findtext("duration", "0"))
            for v, total in voiceTotals.items():
                assert total == 96, f"Part {part.attrib['id']} bar {measure.attrib['number']} v{v}: {total} != 96"

    assert msczPath is not None and zipfile.is_zipfile(msczPath)
    with zipfile.ZipFile(msczPath, "r") as zf:
        assert any(name.endswith(".mscx") for name in zf.namelist())


def test_standard_meter_beaming_44_34_and_68() -> None:
    # 4/4: 8 eighth notes -> 4 separate quarter-beat beamed pairs (never beams across beat 2->3)
    assert meterBeatGroupsDivs(4, 4, DIVISIONS_PER_QUARTER) == [(0, 24), (24, 48), (48, 72), (72, 96)]
    toks44 = [BeamableToken(i * 12, 12, "eighth", isRest=False) for i in range(8)]
    beams44 = computeMeasureBeams(toks44, 4, 4, DIVISIONS_PER_QUARTER)
    assert beams44 == [
        [(1, "begin")],
        [(1, "end")],
        [(1, "begin")],
        [(1, "end")],
        [(1, "begin")],
        [(1, "end")],
        [(1, "begin")],
        [(1, "end")],
    ]

    # 6/8: 6 eighth notes -> 2 compound dotted-quarter groups of 3 eighths each!
    assert meterBeatGroupsDivs(6, 8, DIVISIONS_PER_QUARTER) == [(0, 36), (36, 72)]
    toks68 = [BeamableToken(i * 12, 12, "eighth", isRest=False) for i in range(6)]
    beams68 = computeMeasureBeams(toks68, 6, 8, DIVISIONS_PER_QUARTER)
    assert beams68 == [
        [(1, "begin")],
        [(1, "continue")],
        [(1, "end")],
        [(1, "begin")],
        [(1, "continue")],
        [(1, "end")],
    ]

    # Rest interruption prevents beaming across silence
    toksRest = [
        BeamableToken(0, 12, "eighth", isRest=False),
        BeamableToken(12, 12, "eighth", isRest=True),
        BeamableToken(24, 12, "eighth", isRest=False),
    ]
    assert computeMeasureBeams(toksRest, 3, 4, DIVISIONS_PER_QUARTER) == [[], [], []]
