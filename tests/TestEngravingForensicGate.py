"""Deterministic MusicXML structural integrity validator tests for `EngravingForensicGate`."""
from __future__ import annotations

from pathlib import Path

import pytest

from engine.evaluation.EngravingForensicGate import evaluateEngravingForensics


def _wrapMeasures(measuresXml: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="4.0">'
        '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
        f'<part id="P1">{measuresXml}</part></score-partwise>'
    )


def test_clean_score_triggers_zero_structural_defects(tmp_path: Path) -> None:
    xml = _wrapMeasures(
        '<measure number="1">'
        '<attributes><divisions>24</divisions><key><fifths>0</fifths></key>'
        '<time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>'
        '<clef number="1"><sign>G</sign><line>2</line></clef>'
        '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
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
    assert rep.tieSlurCollisions == 0
    assert rep.unclosedSlurs == 0
    assert rep.floatingCrossRestSlurs == 0
    assert rep.negativeOffsetPedals == 0
    assert rep.spuriousKeyChanges == 0
    assert rep.phantomZeroDurOctShifts == 0
    assert rep.octaveShiftPlacementErrors == 0


def test_detects_real_structural_defects(tmp_path: Path) -> None:
    xml = _wrapMeasures(
        '<measure number="1">'
        '<attributes><divisions>24</divisions><key><fifths>0</fifths></key>'
        '<time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>'
        '<clef number="1"><sign>G</sign><line>2</line></clef>'
        '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
        '<direction placement="below"><direction-type><pedal type="start" line="yes"/></direction-type><offset>-6</offset><staff>2</staff></direction>'
        '<note><pitch><step>C</step><octave>7</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff>'
        '<tie type="start"/><notations><tuplet type="start"/><tied type="start"/><slur type="start" number="1"/></notations></note>'
        '<note><rest/><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff>'
        '<notations><tuplet type="stop"/><slur type="stop" number="1"/></notations></note>'
        '<note><pitch><step>D</step><octave>5</octave></pitch><duration>36</duration><voice>1</voice><staff>1</staff></note>'
        '<note><rest/><duration>36</duration><voice>1</voice><staff>1</staff></note>'
        '<backup><duration>96</duration></backup>'
        '<note><rest/><duration>24</duration><voice>5</voice><staff>2</staff></note>'
        '<note><rest/><duration>24</duration><voice>5</voice><staff>2</staff></note>'
        '<note><rest/><duration>48</duration><voice>5</voice><staff>2</staff></note>'
        '</measure>'
        '<measure number="2">'
        '<attributes><key><fifths>0</fifths></key></attributes>'
        '<direction placement="above"><direction-type><octave-shift type="up" size="8"/></direction-type><staff>2</staff></direction>'
        '<direction placement="above"><direction-type><octave-shift type="stop" size="8"/></direction-type><staff>2</staff></direction>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><staff>1</staff></note>'
        '<backup><duration>48</duration></backup>'
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>96</duration><voice>5</voice><staff>2</staff></note>'
        '</measure>'
    )
    p = tmp_path / "defects.musicxml"
    p.write_text(xml, encoding="utf-8")
    rep = evaluateEngravingForensics(p)
    assert rep.durErr == 1
    assert rep.totalMixedTups == 1
    assert rep.restInTuplets == 1
    assert rep.gouldIllegalRests >= 1
    assert rep.adjacentUnconsolidatedRests >= 1
    assert rep.ledger5PlusNotes == 1
    assert rep.tieSlurCollisions == 1
    assert rep.floatingCrossRestSlurs == 1
    assert rep.negativeOffsetPedals == 1
    assert rep.spuriousKeyChanges == 1
    assert rep.phantomZeroDurOctShifts == 1
    assert rep.octaveShiftPlacementErrors == 1
    assert 1 in rep.findingsByBar
    assert 2 in rep.findingsByBar


def test_missing_or_empty_musicxml_fails_loud(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        evaluateEngravingForensics(tmp_path / "missing.musicxml")
    bad = tmp_path / "empty.musicxml"
    bad.write_text('<score-partwise version="4.0"></score-partwise>', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing <part>"):
        evaluateEngravingForensics(bad)


def test_dynamic_wedge_overlap_audit_covers_both_visible_and_hidden_hairpins(tmp_path: Path) -> None:
    """EngravingForensicGate catches dynamic overlaps inside both visible and hidden wedges, and passes clean splits."""
    xmlOverlap = _wrapMeasures(
        '<measure number="1">'
        '<attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>'
        '<clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
        '<direction placement="below"><direction-type><wedge type="crescendo" number="1"/></direction-type><staff>1</staff></direction>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><staff>1</staff></note>'
        '<direction placement="below"><direction-type><dynamics><f/></dynamics></direction-type><staff>1</staff></direction>'
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><staff>1</staff></note>'
        '<direction placement="below"><direction-type><wedge type="stop" number="1"/></direction-type><staff>1</staff></direction>'
        '<backup><duration>96</duration></backup>'
        '<direction placement="below"><direction-type><wedge type="diminuendo" number="2" print-object="no"/></direction-type><staff>2</staff></direction>'
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>48</duration><voice>5</voice><staff>2</staff></note>'
        '<direction placement="below"><direction-type><dynamics print-object="no"><pp/></dynamics></direction-type><staff>2</staff></direction>'
        '<note><pitch><step>G</step><octave>2</octave></pitch><duration>48</duration><voice>5</voice><staff>2</staff></note>'
        '<direction placement="below"><direction-type><wedge type="stop" number="2" print-object="no"/></direction-type><staff>2</staff></direction>'
        '</measure>'
    )
    pBad = tmp_path / "dyn_wedge_overlap.musicxml"
    pBad.write_text(xmlOverlap, encoding="utf-8")
    repBad = evaluateEngravingForensics(pBad)
    assert repBad.dynamicWedgeOverlaps == 2

    xmlClean = _wrapMeasures(
        '<measure number="1">'
        '<attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>'
        '<clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
        '<direction placement="below"><direction-type><dynamics><p/></dynamics></direction-type><staff>1</staff></direction>'
        '<direction placement="below"><direction-type><wedge type="crescendo" number="1" print-object="no"/></direction-type><staff>1</staff></direction>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><staff>1</staff></note>'
        '<direction placement="below"><direction-type><wedge type="stop" number="1" print-object="no"/></direction-type><staff>1</staff></direction>'
        '<direction placement="below"><direction-type><dynamics><f/></dynamics></direction-type><staff>1</staff></direction>'
        '<direction placement="below"><direction-type><wedge type="diminuendo" number="1"/></direction-type><staff>1</staff></direction>'
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><staff>1</staff></note>'
        '<direction placement="below"><direction-type><wedge type="stop" number="1"/></direction-type><staff>1</staff></direction>'
        '<backup><duration>96</duration></backup>'
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>96</duration><voice>5</voice><staff>2</staff></note>'
        '</measure>'
    )
    pClean = tmp_path / "dyn_wedge_clean.musicxml"
    pClean.write_text(xmlClean, encoding="utf-8")
    repClean = evaluateEngravingForensics(pClean)
    assert repClean.dynamicWedgeOverlaps == 0
    assert repClean.durErr == 0
