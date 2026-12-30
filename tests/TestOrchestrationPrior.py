"""FX175 Red-to-Green unit tests for engine/ropetree/OrchestrationPrior.py (Audit #60/#104)."""
from __future__ import annotations

import ast
import math
import sqlite3
from pathlib import Path

import mido
import pytest

from engine.Config import loadPreset
from engine.ropetree.OrchestrationPrior import OrchestrationPrior


def test_fx175_1_chord_voice_leading_tutti_pairs_and_units(tmp_path: Path) -> None:
    """FX175.1: Group chords before VL, unify beat units + sustain, remove limitJ=25."""
    piano = loadPreset("solo_piano")
    prior = OrchestrationPrior(presetName=piano.name)

    # 1. Repeated identical 4-note C major chords -> true VL delta is 0 (no vertical 3/4/5, no fake octave 12!)
    chordEvents = [
        ("piano_rh", p, float(k) * 0.5)
        for k in range(4)
        for p in (60, 64, 67, 72)
    ]
    prior.fitFromEvents(chordEvents)
    vlRh = prior.voiceLeading.get("piano_rh", {})
    assert vlRh.get("0", 0.0) >= 12.0, f"Repeated chords lost delta=0 VL transitions: {vlRh}"
    assert vlRh.get("3", 0.0) == 0.0 and vlRh.get("4", 0.0) == 0.0 and vlRh.get("5", 0.0) == 0.0, (
        f"Vertical chord intervals polluted voiceLeading: {vlRh}"
    )
    assert vlRh.get("12", 0.0) == 0.0, f"Fake C5->C4 octave jump polluted voiceLeading: {vlRh}"

    # 2. Tutti 39-note simultaneous orchestral chord: NO limitJ=25 truncation!
    orch = loadPreset("full_orchestra")
    orchPrior = OrchestrationPrior(presetName=orch.name)
    instIds = [i.id for i in orch.instruments]
    # Pick 13 distinct instruments (including first & last alphabetically), 3 notes each = 39 simultaneous notes
    chosen = sorted(instIds)[:13]
    tuttiEvents = [(iid, 60 + k, 0.0) for iid in chosen for k in range(3)]
    orchPrior.fitFromEvents(tuttiEvents)
    firstLastKey = OrchestrationPrior._pairKey(chosen[0], chosen[-1])
    pairTotal = sum(orchPrior.cooccurrence.get(firstLastKey, {}).values())
    assert pairTotal == 9.0, (
        f"limitJ=25 truncated tutti pair {firstLastKey}: expected 9.0, got {pairTotal}"
    )

    # 4. Unified beat units + sustain overlap: sustained LH bass 0.0..2.0 beats overlaps RH notes at 0.5, 1.0, 1.5
    mid = mido.MidiFile(ticks_per_beat=480)
    trBass = mido.MidiTrack()
    trTreb = mido.MidiTrack()
    mid.tracks.extend([trBass, trTreb])
    trBass.append(mido.MetaMessage("set_tempo", tempo=1000000, time=0))  # 60 BPM (1 beat = 1.0s)
    trBass.append(mido.Message("program_change", program=0, channel=0, time=0))
    trBass.append(mido.Message("note_on", note=48, velocity=80, channel=0, time=0))
    trBass.append(mido.Message("note_off", note=48, velocity=0, channel=0, time=960))  # 2.0 beats
    trTreb.append(mido.Message("program_change", program=0, channel=1, time=0))
    trTreb.append(mido.Message("note_on", note=72, velocity=80, channel=1, time=240))  # 0.5 beat
    trTreb.append(mido.Message("note_off", note=72, velocity=0, channel=1, time=240))  # 1.0 beat
    trTreb.append(mido.Message("note_on", note=76, velocity=80, channel=1, time=0))    # 1.0 beat
    trTreb.append(mido.Message("note_off", note=76, velocity=0, channel=1, time=240))  # 1.5 beat
    midiDir = tmp_path / "midi_fit"
    midiDir.mkdir()
    midiPath = midiDir / "sustained_piano.mid"
    mid.save(str(midiPath))

    sustainPrior = OrchestrationPrior(presetName=piano.name)
    assert sustainPrior.fitFromDirectory(midiDir, piano, enforceHoldout=False) == 1
    pkPiano = OrchestrationPrior._pairKey("piano_lh", "piano_rh")
    assert sum(sustainPrior.cooccurrence.get(pkPiano, {}).values()) >= 2.0, (
        f"Sustained bass overlap failed to record cooccurrence: {sustainPrior.cooccurrence}"
    )


def test_fx175_2_musicxml_5_bugs_and_solo_piano_firewall(tmp_path: Path) -> None:
    """FX175.2: OrchestrationPrior.fitFromDirectory uses ScoreParsers cleanly for namespaced MusicXML & firewalls."""
    from engine.dna.ScoreParsers import parseExternalMusicxmlToGraph

    orch = loadPreset("full_orchestra")
    piano = loadPreset("solo_piano")

    # 1. Namespaced MusicXML with:
    #    - Clarinet in Bb (<transpose><chromatic>-2</chromatic></transpose>, written D4 -> sounding C4=60)
    #    - Violin playing Bar 1 (4 beats) + Bar 2 (onset 4.0)
    #    - Cello with <rest measure="yes"/> (no <duration>) in Bar 1, then G3(55) in Bar 2 (must be onset 4.0!)
    #    - Piano part with different-duration <chord/> (C4 dur=48, <chord/> E4 dur=24, <grace/><chord/> G4)
    #      AND mid-measure <attributes><divisions>48</divisions></attributes>
    #    - English Horn part (must NOT match brass French Horn!)
    xmlContent = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise xmlns="http://www.musicxml.org/ns/score-partwise" version="4.0">
  <part-list>
    <score-part id="P1">
      <part-name>Clarinet in Bb</part-name>
      <score-instrument id="P1-I1"><instrument-name>Clarinet in Bb</instrument-name><instrument-sound>wind.reed.clarinet</instrument-sound></score-instrument>
      <midi-instrument id="P1-I1"><midi-program> 72 </midi-program></midi-instrument>
    </score-part>
    <score-part id="P2">
      <part-name>Violin</part-name>
      <score-instrument id="P2-I1"><instrument-name>Violin</instrument-name><instrument-sound>strings.violin</instrument-sound></score-instrument>
      <midi-instrument id="P2-I1"><midi-program>41</midi-program></midi-instrument>
    </score-part>
    <score-part id="P3">
      <part-name>Violoncello</part-name>
      <score-instrument id="P3-I1"><instrument-name>Violoncello</instrument-name><instrument-sound>strings.cello</instrument-sound></score-instrument>
      <midi-instrument id="P3-I1"><midi-program>43</midi-program></midi-instrument>
    </score-part>
    <score-part id="P4">
      <part-name>Piano</part-name>
      <score-instrument id="P4-I1"><instrument-name>Piano</instrument-name><instrument-sound>keyboard.piano</instrument-sound></score-instrument>
      <midi-instrument id="P4-I1"><midi-program>1</midi-program></midi-instrument>
    </score-part>
    <score-part id="P5">
      <part-name>English Horn</part-name>
      <score-instrument id="P5-I1"><instrument-name>English Horn</instrument-name><instrument-sound>wind.reed.english-horn</instrument-sound></score-instrument>
      <midi-instrument id="P5-I1"><midi-program>70</midi-program></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>24</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>
      </attributes>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>96</duration></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>96</duration></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>96</duration></note>
    </measure>
  </part>
  <part id="P3">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><rest measure="yes"/></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>96</duration></note>
    </measure>
  </part>
  <part id="P4">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>48</duration><staff>1</staff></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>24</duration><staff>1</staff></note>
      <note><grace/><chord/><pitch><step>G</step><octave>4</octave></pitch><staff>1</staff></note>
      <attributes><divisions>48</divisions></attributes>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>48</duration><staff>1</staff></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>48</duration><staff>1</staff></note>
    </measure>
  </part>
  <part id="P5">
    <measure number="1">
      <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>96</duration></note>
    </measure>
  </part>
</score-partwise>
"""
    xmlPath = tmp_path / "orchestra_edge.musicxml"
    xmlPath.write_text(xmlContent, encoding="utf-8")

    gOrch = parseExternalMusicxmlToGraph(xmlPath, orch, maxBars=4)
    assert gOrch is not None and len(gOrch.notes) > 0
    clarEvts = [n for n in gOrch.notes if "clarinet" in n.instrumentId]
    assert len(clarEvts) == 1 and clarEvts[0].midiPitch == 60
    celloEvts = [n for n in gOrch.notes if "cello" in n.instrumentId]
    assert len(celloEvts) == 1 and celloEvts[0].midiPitch == 55 and celloEvts[0].onsetSec > 1.5
    assert not any(n.instrumentId == "horn" for n in gOrch.notes)

    gPiano = parseExternalMusicxmlToGraph(xmlPath, piano, maxBars=4)
    assert gPiano is not None and {n.midiPitch for n in gPiano.notes} >= {60, 62, 64, 65}


def test_fx175_3_alpha_nan_normalization_and_atomic_sqlite(tmp_path: Path) -> None:
    """FX175.3: Guard alpha<=0/NaN, normalized VL distribution, atomic SQLite + RO load, lazy mido."""
    # 1. Constructor validation & defensive dict copy
    for badAlpha in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            OrchestrationPrior(smoothingAlpha=badAlpha)

    extVl = {"piano_rh": {"2": 10.0}}
    pCopy = OrchestrationPrior(presetName="solo_piano", voiceLeading=extVl)
    pCopy.fitFromEvents([("piano_rh", 60, 0.0), ("piano_rh", 62, 0.5)])
    assert extVl["piano_rh"]["2"] == 10.0, "Constructor aliased caller voiceLeading dict!"

    # 2. Cold-start consonance invariant & normalized VL distribution over 0..40 (must NOT exceed 1.0!)
    pk = OrchestrationPrior._pairKey("piano_lh", "piano_rh")
    coldPrior = OrchestrationPrior(presetName="solo_piano")
    assert coldPrior.logProbCooccurrence("piano_lh", "piano_rh", 7) > coldPrior.logProbCooccurrence("piano_lh", "piano_rh", 1)
    assert coldPrior.logProbVoiceLeading("piano_rh", 2) > coldPrior.logProbVoiceLeading("piano_rh", 6)

    totalProb = sum(math.exp(coldPrior.logProbVoiceLeading("piano_rh", d)) for d in range(41))
    assert totalProb <= 1.0 + 1e-6, f"VL distribution unnormalized: sum(0..40)={totalProb:.5f}"

    # 3. Atomic SQLite save, hyperparameter persistence, NaN rejection, and read-only load
    dbPath = tmp_path / "prior_atomic.sqlite"
    saved = OrchestrationPrior(
        presetName="solo_piano",
        scoresParsed=7,
        smoothingAlpha=1.75,
        cooccurrence={pk: {"7": 42.0}},
    )
    saved.saveToSqlite(dbPath)

    connCheck = sqlite3.connect(str(dbPath))
    modeBefore = connCheck.execute("PRAGMA journal_mode;").fetchone()[0]
    connCheck.close()
    loaded = OrchestrationPrior.loadFromSqlite(dbPath, "solo_piano")
    connCheck2 = sqlite3.connect(str(dbPath))
    modeAfter = connCheck2.execute("PRAGMA journal_mode;").fetchone()[0]
    connCheck2.close()
    assert loaded.scoresParsed == 7
    assert abs(loaded.smoothingAlpha - 1.75) < 1e-6, f"smoothingAlpha lost in SQLite: {loaded.smoothingAlpha}"
    assert modeBefore == modeAfter and modeAfter.lower() != "wal", (
        f"loadFromSqlite mutated journal_mode: {modeBefore} -> {modeAfter}"
    )

    badPrior = OrchestrationPrior(presetName="solo_piano", cooccurrence={pk: {"7": float("nan")}})
    with pytest.raises(ValueError):
        badPrior.saveToSqlite(dbPath)
    stillGood = OrchestrationPrior.loadFromSqlite(dbPath, "solo_piano")
    assert stillGood.scoresParsed == 7 and stillGood.cooccurrence[pk]["7"] == 42.0

    # 4. No eager top-level `import mido`
    tree = ast.parse(Path("engine/ropetree/OrchestrationPrior.py").read_text(encoding="utf-8"))
    topImports = [
        node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    for node in topImports:
        if isinstance(node, ast.Import):
            assert all(a.name != "mido" for a in node.names), "mido is still eagerly imported at top level!"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "mido", "mido is still eagerly imported at top level!"


def test_wal_coexistence(tmp_path: Path) -> None:
    """saveToSqlite preserves WAL SQLite coexistence without copy/replace hazards."""
    dbPath = tmp_path / "shared_wal.sqlite"
    writerConn = sqlite3.connect(str(dbPath), timeout=30.0)
    writerConn.execute("PRAGMA journal_mode=WAL;")
    writerConn.execute("CREATE TABLE IF NOT EXISTS user_notes (id INTEGER PRIMARY KEY, pitch INTEGER);")
    writerConn.execute("INSERT INTO user_notes (pitch) VALUES (60);")
    writerConn.commit()

    readerConn = sqlite3.connect(str(dbPath), timeout=30.0)
    try:
        readerConn.execute("BEGIN DEFERRED;")
        assert readerConn.execute("SELECT COUNT(*) FROM user_notes").fetchone()[0] == 1

        writerConn.execute("INSERT INTO user_notes (pitch) VALUES (64);")
        writerConn.commit()

        pk = OrchestrationPrior._pairKey("piano_lh", "piano_rh")
        prior = OrchestrationPrior(presetName="solo_piano", scoresParsed=9, cooccurrence={pk: {"7": 12.0}})
        prior.saveToSqlite(dbPath)
    finally:
        readerConn.close()
        writerConn.close()

    checkConn = sqlite3.connect(str(dbPath), timeout=30.0)
    try:
        rowCount = checkConn.execute("SELECT COUNT(*) FROM user_notes").fetchone()[0]
        integrity = checkConn.execute("PRAGMA integrity_check;").fetchone()[0]
        jMode = checkConn.execute("PRAGMA journal_mode;").fetchone()[0]
    finally:
        checkConn.close()
    assert rowCount == 2
    assert integrity == "ok"
    assert jMode.lower() == "wal"

    loaded = OrchestrationPrior.loadFromSqlite(dbPath, "solo_piano")
    assert loaded.scoresParsed == 9 and loaded.cooccurrence[pk]["7"] == 12.0

    src = Path("engine/ropetree/OrchestrationPrior.py").read_text(encoding="utf-8")
    assert "shutil.copy2" not in src and "os.replace" not in src

