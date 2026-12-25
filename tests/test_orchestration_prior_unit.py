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
from engine.Schema import NoteEvent


def test_fx175_1_chord_voice_leading_tutti_pairs_and_units(tmp_path: Path) -> None:
    """FX175.1: Group chords before VL (train & eval), unify beat units + sustain, remove limitJ=25."""
    piano = loadPreset("solo_piano")
    prior = OrchestrationPrior(presetName=piano.name)

    # 1. Repeated identical 4-note C major chords -> true VL delta is 0 (no vertical 3/4/5, no fake octave 12!)
    chordEvents = [
        ("piano_rh", p, float(k) * 0.5)
        for k in range(4)
        for p in (60, 64, 67, 72)
    ]
    prior.fitFromEvents(chordEvents, piano)
    vlRh = prior.voiceLeading.get("piano_rh", {})
    assert vlRh.get("0", 0.0) >= 12.0, f"Repeated chords lost delta=0 VL transitions: {vlRh}"
    assert vlRh.get("3", 0.0) == 0.0 and vlRh.get("4", 0.0) == 0.0 and vlRh.get("5", 0.0) == 0.0, (
        f"Vertical chord intervals polluted voiceLeading: {vlRh}"
    )
    assert vlRh.get("12", 0.0) == 0.0, f"Fake C5->C4 octave jump polluted voiceLeading: {vlRh}"

    # 2. scoreNotes on repeated 4-note chord must match repeated monophonic note (no C5-C4=+12 bug!)
    basePrior = OrchestrationPrior(presetName=piano.name)
    repChords = [
        NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=float(k) * 0.5, offsetSec=float(k) * 0.5 + 0.4)
        for k in range(4)
        for p in (60, 64, 67, 72)
    ]
    repMono = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=float(k) * 0.5, offsetSec=float(k) * 0.5 + 0.4)
        for k in range(4)
    ]
    scChords = basePrior.scoreNotes(repChords)
    scMono = basePrior.scoreNotes(repMono)
    assert abs(scChords - scMono) < 1e-6, (
        f"Repeated chord scoreNotes ({scChords:.5f}) diverged from repeated mono ({scMono:.5f})!"
    )

    # Sequential non-overlapping notes separated by 70ms MUST NOT be scored as simultaneous m2 clash
    seqNotes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.0, offsetSec=0.50),
        NoteEvent(instrumentId="piano_rh", midiPitch=61, onsetSec=0.57, offsetSec=1.00),
    ]
    assert basePrior.scoreNotes(seqNotes) > -2.5, (
        f"Non-overlapping 70ms sequential notes penalized as simultaneous m2 clash: {basePrior.scoreNotes(seqNotes)}"
    )

    # 3. Tutti 39-note simultaneous orchestral chord: NO limitJ=25 truncation!
    orch = loadPreset("full_orchestra")
    orchPrior = OrchestrationPrior(presetName=orch.name)
    instIds = [i.id for i in orch.instruments]
    # Pick 13 distinct instruments (including first & last alphabetically), 3 notes each = 39 simultaneous notes
    chosen = sorted(instIds)[:13]
    tuttiEvents = [(iid, 60 + k, 0.0) for iid in chosen for k in range(3)]
    orchPrior.fitFromEvents(tuttiEvents, orch)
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
    midiPath = tmp_path / "sustained_piano.mid"
    mid.save(str(midiPath))

    evts = prior._extractEventsFromMidi(midiPath, piano)
    # Times must be in quarter-note beats (0.0, 0.5, 1.0), NOT seconds (at 60 BPM both happen to match, so test 120 BPM!)
    midFast = mido.MidiFile(ticks_per_beat=480)
    trFast = mido.MidiTrack()
    midFast.tracks.append(trFast)
    trFast.append(mido.MetaMessage("set_tempo", tempo=250000, time=0))  # 240 BPM (1 beat = 0.25s)
    trFast.append(mido.Message("program_change", program=0, channel=0, time=0))
    trFast.append(mido.Message("note_on", note=72, velocity=80, channel=0, time=480))  # exact beat 1.0
    trFast.append(mido.Message("note_off", note=72, velocity=0, channel=0, time=480))
    fastPath = tmp_path / "fast_240bpm.mid"
    midFast.save(str(fastPath))
    fastEvts = prior._extractEventsFromMidi(fastPath, piano)
    assert len(fastEvts) == 1 and abs(fastEvts[0][2] - 1.0) < 1e-4, (
        f"MIDI time unit not normalized to quarter-note beats: {fastEvts}"
    )

    sustainPrior = OrchestrationPrior(presetName=piano.name)
    sustainPrior.fitFromEvents(evts, piano)
    pkPiano = OrchestrationPrior._pairKey("piano_lh", "piano_rh")
    assert sum(sustainPrior.cooccurrence.get(pkPiano, {}).values()) >= 2.0, (
        f"Sustained bass overlap failed to record cooccurrence: {sustainPrior.cooccurrence}"
    )


def test_fx175_2_musicxml_5_bugs_and_solo_piano_firewall(tmp_path: Path) -> None:
    """FX175.2: Fix 5 MusicXML bugs (xmlns, transpose, chord anchor, rest measure='yes', mid-bar divisions) + firewall."""
    orch = loadPreset("full_orchestra")
    piano = loadPreset("solo_piano")
    prior = OrchestrationPrior(presetName=orch.name)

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

    # Check full_orchestra extraction:
    orchEvts = prior._extractEventsFromMusicxml(xmlPath, orch)
    assert len(orchEvts) > 0, "Namespaced MusicXML returned 0 events!"

    # (a) Clarinet Bb transpose: written D4(62) + (-2) = sounding C4(60)
    clarEvts = [e for e in orchEvts if "clarinet" in e[0]]
    assert len(clarEvts) == 1 and clarEvts[0][1] == 60, f"Clarinet Bb <transpose> failed: {clarEvts}"

    # (b) Cello <rest measure='yes'/> advanced Bar 1 by 4.0 beats so Bar 2 G3(55) is at beat 4.0
    celloEvts = [e for e in orchEvts if "cello" in e[0]]
    assert len(celloEvts) == 1 and celloEvts[0][1] == 55 and abs(celloEvts[0][2] - 4.0) < 1e-4, (
        f"Cello <rest measure='yes'/> failed to advance Bar 1: {celloEvts}"
    )

    # (c) English Horn MUST NOT be routed to French Horn ('horn')
    hornEvts = [e for e in orchEvts if e[0] == "horn"]
    assert not hornEvts, f"English Horn/Piano leaked into French Horn: {hornEvts}"

    # (d) Piano part (not in full_orchestra) MUST NOT scatter into brass/viola/trumpet!
    for badInst in ("horn", "viola", "trumpet"):
        assert not any(e[0] == badInst for e in orchEvts), (
            f"Unmatched Piano part scattered into {badInst}: {orchEvts}"
        )

    # Check solo_piano extraction on same file:
    # (e) Firewall B8/H-05: Clarinet/Violin/Cello/English Horn MUST NOT leak into piano_rh/piano_lh!
    #     Only P4 (Piano) should be extracted: C4@0.0, E4@0.0 (grace G4 skipped!), D4@2.0, F4@3.0!
    pianoPrior = OrchestrationPrior(presetName=piano.name)
    pianoEvts = pianoPrior._extractEventsFromMusicxml(xmlPath, piano)
    pitchesOnsets = sorted((e[1], round(e[2], 3)) for e in pianoEvts)
    assert pitchesOnsets == [(60, 0.0), (62, 2.0), (64, 0.0), (65, 3.0)], (
        f"Piano extraction failed firewall / <chord/> anchor / <grace/> skip / mid-bar <divisions>: {pitchesOnsets}"
    )

    # (f) MIDI firewall: Violin (GM 41) on solo_piano -> None; String Ensemble 1 (GM 49) on full_orchestra -> strings only!
    assert OrchestrationPrior._mapProgram(41, 60, piano) is None, (
        "MIDI Violin (GM 41) leaked into solo_piano!"
    )
    for p in (36, 48, 60, 67, 73):
        mapped = OrchestrationPrior._mapProgram(49, p, orch)
        assert mapped is not None and orch.byId(mapped).family == "strings", (
            f"GM 49 String Ensemble pitch {p} hijacked to non-strings: {mapped}"
        )


def test_fx175_3_alpha_nan_chromatic_postfit_and_atomic_sqlite(tmp_path: Path) -> None:
    """FX175.3: Guard alpha<=0/NaN, active chromaticTolerance post-fit, atomic SQLite + RO load, lazy mido."""
    # 1. Constructor validation & defensive dict copy
    for badAlpha in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            OrchestrationPrior(smoothingAlpha=badAlpha)
    for badTol in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            OrchestrationPrior(chromaticTolerance=badTol)

    extVl = {"piano_rh": {"2": 10.0}}
    pCopy = OrchestrationPrior(presetName="solo_piano", voiceLeading=extVl)
    pCopy.fitFromEvents([("piano_rh", 60, 0.0), ("piano_rh", 62, 0.5)], loadPreset("solo_piano"))
    assert extVl["piano_rh"]["2"] == 10.0, "Constructor aliased caller voiceLeading dict!"

    # 2. Active chromaticTolerance post-fit (50,000-observation corpus must NOT swamp chromaticTolerance!)
    heavyCounts = {str(ic): (10000.0 if ic in (0, 3, 4, 7, 9) else 20.0) for ic in range(12)}
    pk = OrchestrationPrior._pairKey("piano_lh", "piano_rh")
    bachPrior = OrchestrationPrior(presetName="solo_piano", cooccurrence={pk: dict(heavyCounts)}, chromaticTolerance=0.0)
    debussyPrior = OrchestrationPrior(presetName="solo_piano", cooccurrence={pk: dict(heavyCounts)}, chromaticTolerance=0.95)
    lpBachM2 = bachPrior.logProbCooccurrence("piano_lh", "piano_rh", 1)
    lpDebM2 = debussyPrior.logProbCooccurrence("piano_lh", "piano_rh", 1)
    assert (lpDebM2 - lpBachM2) >= 0.5, (
        f"Empirical count swamping killed chromaticTolerance post-fit: delta={lpDebM2 - lpBachM2:.5f}"
    )

    # Cold-start consonance invariant: even at chromaticTolerance=1.0, P5 (7) > m2 (1) and step (2) > tritone (6)
    coldChrom = OrchestrationPrior(presetName="solo_piano", chromaticTolerance=1.0)
    assert coldChrom.logProbCooccurrence("piano_lh", "piano_rh", 7) > coldChrom.logProbCooccurrence("piano_lh", "piano_rh", 1)
    assert coldChrom.logProbVoiceLeading("piano_rh", 2) > coldChrom.logProbVoiceLeading("piano_rh", 6)

    # Normalized VL distribution over 0..40 (must NOT exceed 1.0!)
    totalProb = sum(math.exp(coldChrom.logProbVoiceLeading("piano_rh", d)) for d in range(41))
    assert totalProb <= 1.0 + 1e-6, f"VL distribution unnormalized: sum(0..40)={totalProb:.5f}"

    # 3. Atomic SQLite save, hyperparameter persistence, NaN rejection, and read-only load
    dbPath = tmp_path / "prior_atomic.sqlite"
    saved = OrchestrationPrior(
        presetName="solo_piano",
        scoresParsed=7,
        smoothingAlpha=1.75,
        chromaticTolerance=0.65,
        cooccurrence={pk: {"7": 42.0}},
    )
    saved.saveToSqlite(dbPath)

    # Verify read-only load preserves smoothingAlpha, chromaticTolerance, and does NOT mutate journal_mode to WAL
    connCheck = sqlite3.connect(str(dbPath))
    modeBefore = connCheck.execute("PRAGMA journal_mode;").fetchone()[0]
    connCheck.close()
    loaded = OrchestrationPrior.loadFromSqlite(dbPath, "solo_piano")
    connCheck2 = sqlite3.connect(str(dbPath))
    modeAfter = connCheck2.execute("PRAGMA journal_mode;").fetchone()[0]
    connCheck2.close()
    assert loaded.scoresParsed == 7
    assert abs(loaded.smoothingAlpha - 1.75) < 1e-6, f"smoothingAlpha lost in SQLite: {loaded.smoothingAlpha}"
    assert abs(loaded.chromaticTolerance - 0.65) < 1e-6, f"chromaticTolerance lost in SQLite: {loaded.chromaticTolerance}"
    assert modeBefore == modeAfter and modeAfter.lower() != "wal", (
        f"loadFromSqlite mutated journal_mode: {modeBefore} -> {modeAfter}"
    )

    # Corrupt NaN save must fail loud WITHOUT destroying existing valid DB
    badPrior = OrchestrationPrior(presetName="solo_piano", cooccurrence={pk: {"7": float("nan")}})
    with pytest.raises(ValueError):
        badPrior.saveToSqlite(dbPath)
    stillGood = OrchestrationPrior.loadFromSqlite(dbPath, "solo_piano")
    assert stillGood.scoresParsed == 7 and stillGood.cooccurrence[pk]["7"] == 42.0

    # 4. _safeFloatInt overflow safety + no eager top-level `import mido`
    assert OrchestrationPrior._safeFloatInt("1e309", 0) == 0
    assert OrchestrationPrior._safeFloatInt("nan", 0) == 0
    tree = ast.parse(Path("engine/ropetree/OrchestrationPrior.py").read_text(encoding="utf-8"))
    topImports = [
        node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    for node in topImports:
        if isinstance(node, ast.Import):
            assert all(a.name != "mido" for a in node.names), "mido is still eagerly imported at top level!"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "mido", "mido is still eagerly imported at top level!"


def test_rf2b4_55_56_wal_detailstore_coexistence_and_score_notes_true_overlap(tmp_path: Path) -> None:
    """[RF2B4-55/56] saveToSqlite preserves WAL DeTailStore integrity; scoreNotes requires true overlap unless point event."""
    import numpy as np
    from engine.calibration.DeTailStore import DeTailStore
    from engine.Config import CQTConfig
    from engine.Schema import DeTailRecord

    # 1. RF2B4-55: Live WAL DeTailStore + active reader + OrchestrationPrior.saveToSqlite on same SQLite DB
    dbPath = tmp_path / "calibration.sqlite"
    store = DeTailStore(dbPath)
    ccfg = CQTConfig()
    vec = np.ones(ccfg.nBins, dtype=np.float32) * 0.5
    rec1 = DeTailRecord(
        instrumentId="piano_rh", midiPitch=60, dynamic="mf",
        sampleRate=ccfg.sampleRate, nCqtBins=ccfg.nBins,
        spectralCentroidHz=440.0, attackRms=0.2, sustainRms=0.1,
        tailDecaySec=0.4, harmonicRatios=[1.0, 0.5],
    )
    store.upsertTemplate("solo_piano", rec1, vec, vec * 0.5)

    # Hold an open WAL read transaction so -wal/-shm sidecars are actively pinned (just like live pipeline)
    readerConn = sqlite3.connect(str(dbPath), timeout=30.0)
    try:
        readerConn.execute("BEGIN DEFERRED;")
        assert readerConn.execute("SELECT COUNT(*) FROM calibration_templates").fetchone()[0] == 1

        # Add a 2nd template into the active WAL file before saveToSqlite runs
        rec2 = rec1.model_copy(update={"midiPitch": 64})
        store.upsertTemplate("solo_piano", rec2, vec, vec * 0.4)

        pk = OrchestrationPrior._pairKey("piano_lh", "piano_rh")
        prior = OrchestrationPrior(presetName="solo_piano", scoresParsed=9, cooccurrence={pk: {"7": 12.0}})
        prior.saveToSqlite(dbPath)
    finally:
        readerConn.close()

    # Both DeTailStore templates and OrchestrationPrior MUST be intact with healthy WAL integrity
    assert store.countTemplates("solo_piano", "mf") == 2, "DeTailStore WAL writes lost or corrupted after saveToSqlite!"
    checkConn = sqlite3.connect(str(dbPath), timeout=30.0)
    try:
        integrity = checkConn.execute("PRAGMA integrity_check;").fetchone()[0]
        jMode = checkConn.execute("PRAGMA journal_mode;").fetchone()[0]
    finally:
        checkConn.close()
    assert integrity == "ok", f"SQLite integrity check failed: {integrity}"
    assert jMode.lower() == "wal", f"saveToSqlite destroyed DeTailStore WAL mode: {jMode}"

    loaded = OrchestrationPrior.loadFromSqlite(dbPath, "solo_piano")
    assert loaded.scoresParsed == 9 and loaded.cooccurrence[pk]["7"] == 12.0

    # Verify saveToSqlite no longer uses shutil.copy2 / os.replace
    src = Path("engine/ropetree/OrchestrationPrior.py").read_text(encoding="utf-8")
    assert "shutil.copy2" not in src and "os.replace" not in src, "Unsafe shutil.copy2/os.replace still present!"

    # 2. RF2B4-56: Fast sequential non-overlapping staccato notes separated by 30ms (onset delta 60ms <= tol=80ms)
    basePrior = OrchestrationPrior(presetName="solo_piano")
    fastSeq = [
        NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.00, offsetSec=0.03),
        NoteEvent(instrumentId="piano_rh", midiPitch=61, onsetSec=0.06, offsetSec=0.10),
    ]
    assert basePrior.scoreNotes(fastSeq, overlapTolSec=0.08) == pytest.approx(-2.2, abs=1e-6), (
        f"Non-overlapping 30ms-gap staccatos falsely scored as simultaneous m2 clash: {basePrior.scoreNotes(fastSeq)}"
    )

    # Point event (offsetSec <= onsetSec + 1e-4) within overlapTolSec MUST still score co-occurrence
    pointEvents = [
        NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.00, offsetSec=0.00005),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.05, offsetSec=0.20),
    ]
    expectedP5 = basePrior.logProbCooccurrence("piano_lh", "piano_rh", -7)
    assert basePrior.scoreNotes(pointEvents, overlapTolSec=0.08) == pytest.approx(expectedP5, abs=1e-6)


def test_ghp38_chromatic_relaxation_weights_restored_30_30_24() -> None:
    """[GHP-38] OrchestrationPrior chromatic relaxation restored to 3.0 (ic 1/6/11), 3.0 (ic 2/10), 2.4 (vl 6/8/9/10/11)."""
    p = OrchestrationPrior(presetName="solo_piano", chromaticTolerance=1.0)
    assert p._effectiveIntervalWeight(1) == pytest.approx(3.0, abs=1e-6)
    assert p._effectiveIntervalWeight(6) == pytest.approx(3.0, abs=1e-6)
    assert p._effectiveIntervalWeight(2) == pytest.approx(3.0, abs=1e-6)
    assert p._effectiveIntervalWeight(10) == pytest.approx(3.0, abs=1e-6)
    assert p._effectiveVlWeight(6) == pytest.approx(2.4, abs=1e-6)
    assert p._effectiveVlWeight(11) == pytest.approx(2.4, abs=1e-6)

