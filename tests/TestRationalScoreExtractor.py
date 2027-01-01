"""Unit tests for lossless rational-time MusicXML/MXL extraction and engraving quality gating."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import zipfile

import pytest

from engine.dna.CorpusCatalog import computeSymbolicShingles, matchSymbolicHoldout
from engine.style import (
    evaluateScoreEngravingQuality,
    extractNotePairsForMinHash,
    extractRationalMusicxml,
    pitchToLineOfFifthsTpc,
)


def _sampleRichMusicxml(nMeasures: int = 40) -> str:
    measures: list[str] = []
    for m in range(1, nMeasures + 1):
        attrs = ""
        if m == 1:
            attrs = (
                "<attributes><divisions>12</divisions>"
                "<key><fifths>-2</fifths><mode>minor</mode></key>"
                "<time><beats>3</beats><beat-type>4</beat-type></time>"
                "<staves>2</staves>"
                "<clef number='1'><sign>G</sign><line>2</line></clef>"
                "<clef number='2'><sign>F</sign><line>4</line></clef>"
                "</attributes>"
            )
        elif m == 20:
            attrs = (
                "<attributes><divisions>24</divisions>"
                "<key><fifths>1</fifths><mode>major</mode></key>"
                "<time><beats>4</beats><beat-type>4</beat-type></time>"
                "</attributes>"
            )
        divs = 12 if m < 20 else 24
        beats = 3 if m < 20 else 4
        qDur = divs
        if m == 1:
            # Measure 1 (3/4, divs=12): grace + triplet 3:2 on beat 1 (4+4+4=12), Bb4 quarter with multi-art + slur,
            # quarter-sharp C quarter, plus backup + LH voice 5 (must NOT be clamped to 4!).
            body = (
                "<direction placement='below'><direction-type><dynamics><f/></dynamics></direction-type></direction>"
                "<direction placement='below'><direction-type><wedge type='crescendo'/></direction-type></direction>"
                "<note><grace slash='yes'/><pitch><step>A</step><octave>4</octave></pitch><voice>1</voice><type>16th</type><staff>1</staff></note>"
                "<note dynamics='92.5'><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type>"
                "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><staff>1</staff>"
                "<notations><slur type='start' number='1'/><articulations><staccato/><accent/></articulations><ornaments><trill-mark/></ornaments></notations></note>"
                "<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type>"
                "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><staff>1</staff></note>"
                "<note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type>"
                "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><staff>1</staff>"
                "<notations><slur type='stop' number='1'/></notations></note>"
                "<note><pitch><step>E</step><alter>-1</alter><octave>5</octave></pitch><duration>12</duration><voice>1</voice><type>quarter</type><staff>1</staff>"
                "<notations><arpeggiate direction='up'/><technical><up-bow/></technical></notations></note>"
                "<note><pitch><step>C</step><alter>0.5</alter><octave>5</octave></pitch><duration>12</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>"
                "<direction placement='below'><direction-type><wedge type='stop'/></direction-type></direction>"
                "<backup><duration>36</duration></backup>"
                "<note><pitch><step>G</step><octave>1</octave></pitch><duration>36</duration><voice>5</voice><type>half</type><dot/><staff>2</staff></note>"
            )
        else:
            if m == 2:
                dynDir = "<direction placement='below'><direction-type><dynamics print-object='no'><mf/></dynamics></direction-type></direction>"
            elif m == 20:
                dynDir = "<direction placement='below'><direction-type><dynamics><p/></dynamics></direction-type></direction>"
            else:
                dynDir = ""
            notesXml = "".join(
                f"<note><pitch><step>{'G' if b % 2 == 0 else 'B'}</step>{'<alter>-1</alter>' if b % 2 == 1 else ''}<octave>4</octave></pitch>"
                f"<duration>{qDur}</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>"
                for b in range(beats)
            )
            body = dynDir + notesXml
        measures.append(f"<measure number='{m}'>{attrs}{body}</measure>")
    return (
        "<?xml version='1.0' encoding='UTF-8'?>"
        "<score-partwise version='4.0'>"
        "<work><work-title>Test Suite</work-title></work>"
        "<identification><creator type='composer'>Zoltan Kodaly</creator></identification>"
        "<part-list><score-part id='P1'><part-name>Piano</part-name>"
        "<score-instrument id='P1-I1'><instrument-sound>keyboard.piano</instrument-sound></score-instrument>"
        "<midi-instrument id='P1-I1'><midi-program>1</midi-program></midi-instrument>"
        "</score-part></part-list>"
        f"<part id='P1'>{''.join(measures)}</part>"
        "</score-partwise>"
    )


def test_rational_extractor_lossless_fields_mxl_and_no_32bar_truncation(tmp_path: Path) -> None:
    """Preserves >32 bars, exact Fraction triplets, real grace duration=0, LH voice 5, microtones, multi-art, and .mxl."""
    xmlStr = _sampleRichMusicxml(nMeasures=40)
    xmlPath = tmp_path / "suite_40.musicxml"
    xmlPath.write_text(xmlStr, encoding="utf-8")

    mxlPath = tmp_path / "suite_40.mxl"
    with zipfile.ZipFile(mxlPath, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            "<container><rootfiles><rootfile full-path='score.musicxml'/></rootfiles></container>",
        )
        zf.writestr("score.musicxml", xmlStr)

    score = extractRationalMusicxml(mxlPath)
    assert score.title == "Test Suite"
    assert score.composer == "Zoltan Kodaly"
    assert score.totalMeasures == 40
    assert len(score.keyChanges) == 2 and score.keyChanges[1].fifths == 1 and score.keyChanges[1].measureNumber == 20
    assert len(score.timeChanges) == 2 and (score.timeChanges[1].beats, score.timeChanges[1].beatType) == (4, 4)

    m1Notes = [n for n in score.notes if n.measureNumber == 1]
    grace = m1Notes[0]
    assert grace.isGrace is True and grace.graceSlash is True and grace.durationQuarter == Fraction(0)

    trip0 = m1Notes[1]
    assert trip0.durationQuarter == Fraction(1, 3)
    assert (trip0.tupletActual, trip0.tupletNormal) == (3, 2)
    assert trip0.step == "B" and trip0.alter == -1.0 and trip0.tpc == pitchToLineOfFifthsTpc("B", -1)
    assert trip0.articulations == ("staccato", "accent")
    assert trip0.ornaments == ("trill-mark",)
    assert trip0.slurStarts == (1,) and trip0.velocityPct == pytest.approx(92.5)

    arpNote = m1Notes[4]
    assert arpNote.arpeggiateDirection == "up" and arpNote.technicals == ("up-bow",)

    microNote = m1Notes[5]
    assert microNote.step == "C" and microNote.alter == 0.5

    lhVoice5 = m1Notes[6]
    assert lhVoice5.voice == 5 and lhVoice5.staff == 2 and lhVoice5.midiPitch == 31 and lhVoice5.dots == 1

    hidDyn = [d for d in score.directions if d.kind == "dynamic" and d.hidden]
    assert len(hidDyn) == 1 and hidDyn[0].value == "mf"

    qual = evaluateScoreEngravingQuality(score)
    assert qual.tier == "gold" and qual.durationIntegrityRatio == 1.0 and qual.reasons == ()


def test_quality_gate_rejects_bare_midi_dumps_broken_bars_and_sharp_bias(tmp_path: Path) -> None:
    """Rejects unnotated MIDI dumps, broken measure durations, and flat-key sharp-only MIDI exports."""
    bareMeasures = "".join(
        f"<measure number='{m}'>"
        + ("<attributes><divisions>4</divisions><key><fifths>-3</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>" if m == 1 else "")
        + "<note><pitch><step>C</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>"
        + "<note><pitch><step>D</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>"
        + "<note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>"
        + "<note><pitch><step>G</step><alter>1</alter><octave>4</octave></pitch><duration>2</duration><voice>1</voice></note>"
        + "</measure>"
        for m in range(1, 21)
    )
    badXml = (
        "<score-partwise version='4.0'><part-list><score-part id='P1'><part-name>Pno</part-name></score-part></part-list>"
        f"<part id='P1'>{bareMeasures}</part></score-partwise>"
    )
    pBad = tmp_path / "bad_midi_dump.musicxml"
    pBad.write_text(badXml, encoding="utf-8")
    rep = evaluateScoreEngravingQuality(extractRationalMusicxml(pBad))
    assert rep.tier == "reject"
    assert any(r.startswith("broken_measure_durations") for r in rep.reasons)
    assert "sharp_only_midi_export_bias" in rep.reasons
    assert "unnotated_bare_midi_dump" in rep.reasons


def test_rational_extractor_feeds_symbolic_holdout_minhash_and_fails_loud(tmp_path: Path) -> None:
    """Extracted note pairs feed `CorpusCatalog.computeSymbolicShingles` cleanly; bad inputs fail loud."""
    with pytest.raises(FileNotFoundError):
        extractRationalMusicxml(tmp_path / "missing.musicxml")
    badRoot = tmp_path / "bad_root.xml"
    badRoot.write_text("<score-timewise/>", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported MusicXML root tag"):
        extractRationalMusicxml(badRoot)

    gtPath = Path(__file__).resolve().parents[1] / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
    if gtPath.is_file():
        gtScore = extractRationalMusicxml(gtPath, maxMeasures=24)
        pairs = extractNotePairsForMinHash(gtScore)
        refSh = computeSymbolicShingles(pairs)
        assert len(refSh) >= 30
        transposed = computeSymbolicShingles([(p + 4, t * 1.25) for p, t in pairs[:40]])
        hit = matchSymbolicHoldout(transposed, {"chopin_winter_wind": refSh})
        assert hit is not None and hit[0] == "chopin_winter_wind" and hit[1] >= 0.85


def test_dynamic_musicxml_tag_extraction_is_instrument_agnostic(tmp_path: Path) -> None:
    """Captures all MusicXML 4.0 technical/articulation/ornament/dynamic tags across keyboard, wind, brass, and plucked parts."""
    xmlStr = (
        "<?xml version='1.0' encoding='UTF-8'?>"
        "<score-partwise version='4.0'>"
        "<part-list><score-part id='P1'><part-name>Organ / Brass / Guitar</part-name></score-part></part-list>"
        "<part id='P1'><measure number='1'>"
        "<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time>"
        "<clef><sign>C</sign></clef></attributes>"
        "<direction><direction-type><dynamics><n/><ppppp/><other-dynamics>  Subito  pp </other-dynamics><other-dynamics/></dynamics></direction-type></direction>"
        "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice>"
        "<notations><articulations><soft-accent/><other-articulation>Martellato</other-articulation></articulations>"
        "<technical><heel/><toe/><fingering>3</fingering><other-technical> Half  Pedal </other-technical></technical></notations></note>"
        "<note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice>"
        "<notations><ornaments><haydn/><shake/><accidental-mark>sharp</accidental-mark><other-ornament>trill-flat</other-ornament></ornaments>"
        "<technical><brass-bend/><half-muted/><hole/><other-technical>flutter</other-technical></technical></notations></note>"
        "<note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice>"
        "<notations><technical><hammer-on/><pull-off/><pluck>p</pluck><fret>5</fret></technical></notations></note>"
        "</measure></part></score-partwise>"
    )
    xmlPath = tmp_path / "multi_inst_tags.musicxml"
    xmlPath.write_text(xmlStr, encoding="utf-8")

    score = extractRationalMusicxml(xmlPath)
    assert score.clefChanges[0].sign == "C" and score.clefChanges[0].line == 3
    dynVals = [d.value for d in score.directions if d.kind == "dynamic"]
    assert dynVals == ["n", "ppppp", "subito pp"]

    n0, n1, n2 = score.notes
    assert n0.articulations == ("soft-accent", "martellato")
    assert n0.technicals == ("heel", "toe", "fingering", "half pedal")
    assert n1.ornaments == ("haydn", "shake", "trill-flat")
    assert "accidental-mark" not in n1.ornaments
    assert n1.technicals == ("brass-bend", "half-muted", "hole", "flutter")
    assert n2.technicals == ("hammer-on", "pull-off", "pluck", "fret")
