"""Unit tests for shared namespace-aware MusicXML duration conservation and MSCZ archive helpers."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from tests._xml_helpers import (
    auditMusicxmlDurationConservation,
    inspectMsczArchive,
    parseXmlRootNoNs,
)


def test_parse_xml_root_strips_namespace_and_duration_audit_catches_empty_and_clef(tmp_path: Path) -> None:
    """Empty measure flagged as durErr>=1, clef change does not inflate nStaves, xmlns stripped cleanly."""
    xmlBad = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise xmlns="http://www.musicxml.org/ns/musicxml" version="4.0">
  <part-list><score-part id="P1"><part-name>Cello</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>24</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>48</duration><voice>1</voice></note>
      <attributes><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>48</duration><voice>1</voice></note>
    </measure>
    <measure number="2"/>
  </part>
</score-partwise>
"""
    xmlPath = tmp_path / "empty_and_clef.musicxml"
    xmlPath.write_text(xmlBad, encoding="utf-8")

    root = parseXmlRootNoNs(xmlPath)
    assert root.tag == "score-partwise" and root.find("part[@id='P1']") is not None

    audit = auditMusicxmlDurationConservation(xmlPath)
    assert audit["durErr"] >= 1
    assert audit["stavesByPart"]["P1"] == 1


def test_duration_audit_forward_nonpositive_and_zero_measure_part(tmp_path: Path) -> None:
    """Include <forward> per voice, flag non-grace duration<=0, and flag <part> with 0 measures."""
    xmlForward = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>96</duration><voice>1</voice></note>
      <backup><duration>96</duration></backup>
      <forward><duration>48</duration><voice>2</voice></forward>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>48</duration><voice>2</voice></note>
    </measure>
  </part>
</score-partwise>
"""
    pFwd = tmp_path / "forward_ok.musicxml"
    pFwd.write_text(xmlForward, encoding="utf-8")
    assert auditMusicxmlDurationConservation(pFwd)["durErr"] == 0

    xmlNegDur = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>-24</duration><voice>1</voice></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>120</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>
"""
    pNeg = tmp_path / "neg_dur.musicxml"
    pNeg.write_text(xmlNegDur, encoding="utf-8")
    assert auditMusicxmlDurationConservation(pNeg)["durErr"] >= 1

    xmlZeroMeasures = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Violin</part-name></score-part>
    <score-part id="P2"><part-name>Cello</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>96</duration><voice>1</voice></note>
    </measure>
  </part>
  <part id="P2"/>
</score-partwise>
"""
    pZero = tmp_path / "zero_measure_part.musicxml"
    pZero.write_text(xmlZeroMeasures, encoding="utf-8")
    assert auditMusicxmlDurationConservation(pZero)["durErr"] >= 1


def test_mscz_inspect_valid_corrupt_dir_and_bad_utf8(tmp_path: Path) -> None:
    """inspectMsczArchive validates real .mscx XML and fails loud on corrupt archives/dirs/UTF-8."""
    goodMscz = tmp_path / "good.mscz"
    with zipfile.ZipFile(goodMscz, "w") as zf:
        zf.writestr("score.mscx", "<museScore version='4.0'><Score><Staff id='1'><Measure/></Staff></Score></museScore>")
    info = inspectMsczArchive(goodMscz)
    assert info["hasScore"] is True and info["measureCount"] == 1
    assert inspectMsczArchive(str(goodMscz))["measureCount"] == 1  # type: ignore[arg-type]

    badMscz = tmp_path / "corrupt_xml.mscz"
    with zipfile.ZipFile(badMscz, "w") as zf:
        zf.writestr("score.mscx", "<museScore><unclosed")
    with pytest.raises(ValueError, match="mscx"):
        inspectMsczArchive(badMscz)

    with pytest.raises(ValueError, match="Invalid or missing"):
        inspectMsczArchive(tmp_path)

    badUtf8 = tmp_path / "bad_utf8.mscz"
    with zipfile.ZipFile(badUtf8, "w") as zf:
        zf.writestr("score.mscx", b"\xff\xfe\x00<Score/>")
    with pytest.raises(ValueError, match="mscx"):
        inspectMsczArchive(badUtf8)
