"""Unit & real-score calibration tests for `EngravingForensicGate` (`E1..E7`) & `ForensicVisualCropper` (`E8`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from engine.evaluation.EngravingForensicGate import evaluateEngravingForensics
from engine.evaluation.ForensicVisualCropper import (
    generateE8AuditCrops,
    mapScorePagesMidpoint,
)
from engine.Schema import NoteEvent

ROOT = Path(__file__).resolve().parents[1]
GT_XML = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"


def _wrapMeasures(measuresXml: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="4.0">'
        '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
        f'<part id="P1">{measuresXml}</part></score-partwise>'
    )


def test_clean_score_triggers_zero_forensic_defects(tmp_path: Path) -> None:
    """A well-engraved 2-bar grand-staff score must yield 0 across all E1..E7 defect counters."""
    xml = _wrapMeasures(
        '<measure number="1">'
        '<attributes><divisions>24</divisions><key><fifths>0</fifths></key>'
        '<time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>'
        '<clef number="1"><sign>G</sign><line>2</line></clef>'
        '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
        '<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit>'
        '<per-minute>120</per-minute></metronome></direction-type><sound tempo="120"/></direction>'
        '<direction placement="below"><direction-type><dynamics><mf/></dynamics></direction-type><staff>1</staff></direction>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><type>half</type><staff>1</staff></note>'
        '<note><rest/><duration>48</duration><voice>1</voice><type>half</type><staff>1</staff></note>'
        '<backup><duration>96</duration></backup>'
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>96</duration><voice>5</voice><type>whole</type><staff>2</staff></note>'
        '</measure>'
        '<measure number="2">'
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>96</duration><voice>1</voice><type>whole</type><staff>1</staff></note>'
        '<backup><duration>96</duration></backup>'
        '<note><pitch><step>G</step><octave>2</octave></pitch><duration>96</duration><voice>5</voice><type>whole</type><staff>2</staff></note>'
        '</measure>'
    )
    p = tmp_path / "clean.musicxml"
    p.write_text(xml, encoding="utf-8")
    rep = evaluateEngravingForensics(p)
    assert rep.totalBars == 2
    assert rep.durErr == 0
    assert rep.totalMixedTups == 0
    assert rep.restInTuplets == 0
    assert rep.gouldIllegalRests == 0
    assert rep.choppyMicroRests == 0
    assert rep.adjacentUnconsolidatedRests == 0
    assert rep.ledger5PlusNotes == 0
    assert rep.emptyRestSoundTempos == 0
    assert rep.trailingRestTempos == 0
    assert rep.beat0HiddenVisInversions == 0
    assert rep.tempoWordBpmContradictions == 0
    assert rep.unmotivatedBpmPlunges == 0
    assert rep.tieSlurCollisions == 0
    assert rep.unclosedSlurs == 0
    assert rep.floatingCrossRestSlurs == 0
    assert rep.simultaneousTupletCollisions == 0
    assert rep.negativeOffsetPedals == 0
    assert rep.spuriousKeyChanges == 0


def test_detects_e1_e2_e4_e5_e6_e7_real_defects(tmp_path: Path) -> None:
    """Verify exact detection of mixed tuplets, rest-in-tuplet, Gould rests, 5-ledger, E5b, E6, and E7 collisions."""
    xml = _wrapMeasures(
        '<measure number="1">'
        '<attributes><divisions>24</divisions><key><fifths>0</fifths></key>'
        '<time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>'
        '<clef number="1"><sign>G</sign><line>2</line></clef>'
        '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
        '<direction placement="above"><direction-type><words>rit.</words></direction-type><sound tempo="100"/></direction>'
        '<direction placement="below"><direction-type><dynamics><f/></dynamics></direction-type><staff>1</staff></direction>'
        '<direction placement="below"><direction-type><dynamics print-object="no"><p/></dynamics></direction-type><staff>1</staff></direction>'
        '<direction placement="below"><direction-type><pedal type="start" line="yes"/></direction-type><offset>-6</offset><staff>2</staff></direction>'
        # Beat 1 RH: mixed tuplet [8,4,4,4,4] with rest inside + simultaneous LH tuplet without placement
        '<note><pitch><step>C</step><octave>7</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff>'
        '<tie type="start"/><notations><tuplet type="start"/><tied type="start"/><slur type="start" number="1"/></notations></note>'
        '<note><rest/><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff>'
        '<notations><tuplet type="stop"/><slur type="stop" number="1"/></notations></note>'
        # Beat 2..4 RH: illegal dotted-quarter rest (36) + trailing sound tempo on silence
        '<note><pitch><step>D</step><octave>5</octave></pitch><duration>36</duration><voice>1</voice><staff>1</staff></note>'
        '<direction><sound tempo="125"/></direction>'
        '<note><rest/><duration>36</duration><voice>1</voice><staff>1</staff></note>'
        '<backup><duration>96</duration></backup>'
        # Beat 1 LH: simultaneous tuplet without placement="below"
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><voice>5</voice><staff>2</staff>'
        '<notations><tuplet type="start"/></notations></note>'
        '<note><pitch><step>D</step><octave>3</octave></pitch><duration>8</duration><voice>5</voice><staff>2</staff></note>'
        '<note><pitch><step>E</step><octave>3</octave></pitch><duration>8</duration><voice>5</voice><staff>2</staff>'
        '<notations><tuplet type="stop"/></notations></note>'
        '<note><rest/><duration>24</duration><voice>5</voice><staff>2</staff></note>'
        '<note><rest/><duration>24</duration><voice>5</voice><staff>2</staff></note>'
        '<note><rest/><duration>24</duration><voice>5</voice><staff>2</staff></note>'
        '</measure>'
        '<measure number="2">'
        '<attributes><key><fifths>0</fifths></key></attributes>'
        '<direction placement="above"><direction-type><octave-shift type="up" size="8"/></direction-type><staff>2</staff></direction>'
        '<direction placement="above"><direction-type><octave-shift type="stop" size="8"/></direction-type><staff>2</staff></direction>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>96</duration><voice>1</voice><staff>1</staff></note>'
        '<backup><duration>96</duration></backup>'
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>96</duration><voice>5</voice><staff>2</staff></note>'
        '</measure>'
    )
    p = tmp_path / "defects.musicxml"
    p.write_text(xml, encoding="utf-8")
    rawNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=84 - i, onsetSec=0.05 * i, offsetSec=0.05 * i + 0.04, velocity=80)
        for i in range(6)
    ]
    rep = evaluateEngravingForensics(p, rawNotes=rawNotes)
    assert rep.totalMixedTups == 1
    assert rep.uniformRawMixedTups == 1
    assert rep.restInTuplets == 1
    assert rep.gouldIllegalRests >= 1
    assert rep.adjacentUnconsolidatedRests >= 1
    assert rep.ledger5PlusNotes == 1
    assert rep.beat0HiddenVisInversions == 1
    assert rep.trailingRestTempos == 1
    assert rep.tempoWordBpmContradictions == 1
    assert rep.unmotivatedBpmPlunges == 1
    assert rep.tieSlurCollisions == 1
    assert rep.floatingCrossRestSlurs == 1
    assert rep.simultaneousTupletCollisions == 1
    assert rep.negativeOffsetPedals == 1
    assert rep.spuriousKeyChanges == 1
    assert rep.phantomZeroDurOctShifts == 1
    assert rep.octaveShiftPlacementErrors == 1
    assert 1 in rep.topWorstBars


def test_e3_detects_shattered_rolled_chord_without_arpeggiate(tmp_path: Path) -> None:
    """Wide monotonic 3-note roll in rawNotes without <arpeggiate/> must increment E3; with <arpeggiate/> must be 0."""
    base = (
        '<measure number="1">'
        '<attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>'
        '<clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
        '<direction><sound tempo="120"/></direction>'
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>96</duration><voice>5</voice><staff>2</staff>{NOTS}</note>'
        '</measure>'
    )
    rawRoll = [
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.00, offsetSec=0.40, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=84, onsetSec=0.02, offsetSec=0.06, velocity=70),
        NoteEvent(instrumentId="piano_lh", midiPitch=55, onsetSec=0.04, offsetSec=0.40, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=79, onsetSec=0.06, offsetSec=0.10, velocity=70),
        NoteEvent(instrumentId="piano_lh", midiPitch=64, onsetSec=0.08, offsetSec=0.40, velocity=80),
    ]
    pBad = tmp_path / "no_arp.musicxml"
    pBad.write_text(_wrapMeasures(base.format(NOTS="")), encoding="utf-8")
    assert evaluateEngravingForensics(pBad, rawNotes=rawRoll).shatteredRolledChords == 1

    pGood = tmp_path / "with_arp.musicxml"
    pGood.write_text(_wrapMeasures(base.format(NOTS="<notations><arpeggiate/></notations>")), encoding="utf-8")
    repGood = evaluateEngravingForensics(pGood, rawNotes=rawRoll)
    assert repGood.shatteredRolledChords == 0
    assert repGood.arpeggiateNoteheads == 1


def test_e8_midpoint_cropper_zero_bleed_and_fail_loud(tmp_path: Path) -> None:
    """Verify exact midpoint Y-bounds between 2 synthetic grand-staff systems and fail-loud on missing PNG."""
    with pytest.raises(ValueError, match="non-empty"):
        mapScorePagesMidpoint([])
    with pytest.raises(FileNotFoundError):
        mapScorePagesMidpoint([tmp_path / "missing.png"])

    # Draw 2 grand-staff systems (each 2 staves x 150px high) with 3 vertical barlines -> 2 measures/system = 4 bars
    img = np.full((2400, 1800), 255, dtype=np.uint8)
    sysCoords = [(300, 460, 620, 780), (1300, 1460, 1620, 1780)]
    for rhT, rhB, lhT, lhB in sysCoords:
        for top in (rhT, lhT):
            for k in range(5):
                y = top + k * 40
                img[y : y + 3, 120:1680] = 0
        for xBar in (120, 900, 1675):
            img[rhT : lhB + 3, xBar : xBar + 4] = 0
    pagePath = tmp_path / "page1.png"
    Image.fromarray(img, mode="L").save(pagePath)

    boxes = mapScorePagesMidpoint([pagePath])
    assert len(boxes) == 4
    # Exact midpoint between sys 0 lhBot (782) and sys 1 rhTop (1300) guarantees zero bleed!
    assert boxes[1].y1 == boxes[3].y0
    assert 1030 <= boxes[1].y1 <= 1050

    xml = _wrapMeasures(
        "".join(
            f'<measure number="{i}"><attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>'
            '<note><pitch><step>C</step><octave>4</octave></pitch><duration>96</duration><voice>1</voice><staff>1</staff></note></measure>'
            for i in range(1, 5)
        )
    )
    xmlPath = tmp_path / "four.musicxml"
    xmlPath.write_text(xml, encoding="utf-8")
    rep = evaluateEngravingForensics(xmlPath)
    outCrops = generateE8AuditCrops([pagePath], rep, tmp_path / "e8_out")
    assert outCrops and all(p.exists() for p in outCrops)


def test_real_chopin_gt_calibration_low_false_positives() -> None:
    """Anti-Goodhart self-calibration on real Chopin GT: core structural defect counters must stay 0."""
    assert GT_XML.exists(), f"Missing real Chopin GT: {GT_XML}"
    rep = evaluateEngravingForensics(GT_XML)
    assert rep.totalBars == 96
    assert rep.durErr == 0
    assert rep.gouldIllegalRests == 0
    assert rep.barlineScaleOverflows == 0
    assert rep.emptyRestSoundTempos == 0
    assert rep.trailingRestTempos == 0
    assert rep.beat0HiddenVisInversions == 0
    assert rep.tempoWordBpmContradictions == 0
    assert rep.unmotivatedBpmPlunges == 0
    assert rep.spuriousKeyChanges == 0
    assert rep.negativeOffsetPedals == 0
    assert rep.stackedPedals == 0
    assert rep.phantomZeroDurOctShifts == 0
    assert rep.octaveShiftPlacementErrors == 0
    assert rep.arpeggiateNoteheads >= 50
    assert rep.graceNotes >= 1
