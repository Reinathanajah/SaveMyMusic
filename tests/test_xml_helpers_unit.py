"""FX36 unit tests for shared namespace-aware MusicXML/MSCZ helpers (Audit Tests #12 + 19 XML Parsers)."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest


def test_fx36_1_chord_onset_multivoice_cursor_xmlns_and_microtone_alter(tmp_path: Path) -> None:
    """FX36.1: Fix chord tone onset (0.0 not 1.0), multi-voice bar cursor (4.0 not 2.0), xmlns stripping, and float alter."""
    from tests._xml_helpers import extractMusicxmlPitchesByPart

    # Exact 2-measure reproducer from Audit Tests #12 [F-01] + xmlns + alter="0.5" + grace note
    xmlContent = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise xmlns="http://www.musicxml.org/ns/musicxml" version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>24</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>48</duration><voice>1</voice>
      </note>
      <note>
        <chord/>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>24</duration><voice>1</voice>
      </note>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>48</duration><voice>1</voice>
      </note>
      <backup><duration>96</duration></backup>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>48</duration><voice>2</voice>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>D</step><alter>0.5</alter><octave>4</octave></pitch>
        <duration>96</duration><voice>1</voice>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    xmlPath = tmp_path / "chord_multivoice_ns.musicxml"
    xmlPath.write_text(xmlContent, encoding="utf-8")

    byPart = extractMusicxmlPitchesByPart(xmlPath)
    assert "P1" in byPart, "XML with xmlns failed to parse <part>"
    # Exact expected onsets: C4@0.0, E4@0.0 (NOT 1.0!), G4@2.0, C3@0.0, D4@4.0 (NOT 2.0!)
    assert byPart["P1"] == [
        (60, 0.0),
        (64, 0.0),
        (67, 2.0),
        (48, 0.0),
        (62, 4.0),
    ], f"Onset corruption detected: {byPart['P1']}"


def test_fx36_2a_duration_conservation_empty_measure_clef_change_and_f1(tmp_path: Path) -> None:
    """FX36.2a: Empty measure flagged as durErr>=1, clef change does not inflate nStaves, and F1 helpers match O(N) math."""
    from tests._xml_helpers import (
        auditMusicxmlDurationConservation,
        computeOnsetPitchF1,
        computePitchF1,
    )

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

    audit = auditMusicxmlDurationConservation(xmlPath)
    assert audit["durErr"] >= 1, f"Empty measure was silently missed: {audit}"
    assert audit["stavesByPart"]["P1"] == 1, f"Clef change inflated nStaves: {audit['stavesByPart']}"

    p, r, f1 = computePitchF1([60, 60, 64], [60, 64, 67])
    assert abs(p - 2 / 3) < 1e-9 and abs(r - 2 / 3) < 1e-9 and abs(f1 - 2 / 3) < 1e-9

    op, orec, of1 = computeOnsetPitchF1(
        [("violin", 60, 0.0), ("violin", 60, 0.5)],
        [("violin", 60, 0.05), ("violin", 60, 0.52)],
        onsetTolSec=0.20,
    )
    assert op == 1.0 and orec == 1.0 and of1 == 1.0


def test_fx36_2b_mscz_inspect_and_roundtrip_reexports(tmp_path: Path) -> None:
    """FX36.2b: inspectMsczArchive validates real .mscx XML and tests.test_export_roundtrip preserves backward-compat re-exports."""
    from tests._xml_helpers import inspectMsczArchive
    import tests.test_export_roundtrip as ert

    goodMscz = tmp_path / "good.mscz"
    with zipfile.ZipFile(goodMscz, "w") as zf:
        zf.writestr("score.mscx", "<museScore version='4.0'><Score><Staff id='1'><Measure/></Staff></Score></museScore>")
    info = inspectMsczArchive(goodMscz)
    assert info["hasScore"] is True and info["measureCount"] == 1

    badMscz = tmp_path / "corrupt_xml.mscz"
    with zipfile.ZipFile(badMscz, "w") as zf:
        zf.writestr("score.mscx", "<museScore><unclosed")
    with pytest.raises(ValueError, match="mscx"):
        inspectMsczArchive(badMscz)

    assert ert._extractMusicxmlPitchesByPart is not None
    assert ert._computePitchF1 is not None and ert._computeOnsetPitchF1 is not None


def test_rf18_r8_01_duration_audit_forward_nonpositive_and_zero_measure_part(tmp_path: Path) -> None:
    """[RF18 / R8-01] Include <forward> per voice, flag non-grace duration<=0, and flag <part> with 0 measures."""
    from tests._xml_helpers import auditMusicxmlDurationConservation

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
    auditFwd = auditMusicxmlDurationConservation(pFwd)
    assert auditFwd["durErr"] == 0, f"<forward> caused false positive: {auditFwd}"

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
    assert auditMusicxmlDurationConservation(pNeg)["durErr"] >= 1, "Negative note duration was silently accepted!"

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
    assert auditMusicxmlDurationConservation(pZero)["durErr"] >= 1, "0-measure <part> was silently accepted!"


def test_rf18_r8_02_mid_measure_divisions_and_mscz_error_handling(tmp_path: Path) -> None:
    """[RF18 / R8-02] Sequential mid-measure <attributes><divisions>, str msczPath, dir check, and UnicodeDecodeError->ValueError."""
    from tests._xml_helpers import extractMusicxmlPitchesByPart, inspectMsczArchive

    xmlMidDiv = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>48</duration><voice>1</voice></note>
      <attributes><divisions>48</divisions></attributes>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>24</duration><voice>1</voice></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>72</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>
"""
    pMid = tmp_path / "mid_divisions.musicxml"
    pMid.write_text(xmlMidDiv, encoding="utf-8")
    byPart = extractMusicxmlPitchesByPart(pMid)
    assert byPart["P1"] == [(60, 0.0), (62, 2.0), (64, 2.5)], f"Mid-measure divisions failed: {byPart['P1']}"

    goodMscz = tmp_path / "good_str.mscz"
    with zipfile.ZipFile(goodMscz, "w") as zf:
        zf.writestr("score.mscx", "<museScore version='4.0'><Score><Staff id='1'><Measure/></Staff></Score></museScore>")
    info = inspectMsczArchive(str(goodMscz))  # type: ignore[arg-type]
    assert info["hasScore"] is True and info["measureCount"] == 1

    with pytest.raises(ValueError, match="Invalid or missing"):
        inspectMsczArchive(tmp_path)

    badUtf8 = tmp_path / "bad_utf8.mscz"
    with zipfile.ZipFile(badUtf8, "w") as zf:
        zf.writestr("score.mscx", b"\xff\xfe\x00<Score/>")
    with pytest.raises(ValueError, match="mscx"):
        inspectMsczArchive(badUtf8)


def test_rf18_r8_03_export_config_marker_stage1_audit_and_alter() -> None:
    """[RF18 / R8-03] Clean CalibrationConfig(youtubeCodec='none'), live marker on test_cli_verify_and_help, Stage1 audit, alter==0 tie."""
    import ast
    from engine.Config import PROJECT_ROOT

    src = (PROJECT_ROOT / "tests" / "test_export_roundtrip.py").read_text(encoding="utf-8")
    assert "cfg.calibration.youtubeCodec =" not in src, "Post-hoc split-brain youtubeCodec mutation still present"
    assert "CalibrationConfig(" in src

    tree = ast.parse(src)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    cliFn = funcs["test_cli_verify_and_help"]
    decNames = [ast.unparse(d) for d in cliFn.decorator_list]
    assert any("live_ms4" in d for d in decNames), f"test_cli_verify_and_help missing live_ms4 marker: {decNames}"

    s1Src = ast.get_source_segment(src, funcs["test_end_to_end_musescore4_roundtrip_recovery"]) or ""
    assert "auditMusicxmlDurationConservation" in s1Src, "Stage 1 roundtrip missing auditMusicxmlDurationConservation"

    tieFn = funcs.get("_hasG4Voice2Tie") or funcs["test_musicxml_measure_durations_invariant"]
    tieSrc = ast.get_source_segment(src, tieFn) or ""
    assert "alter" in tieSrc, "_hasG4Voice2Tie does not verify alter == 0"
