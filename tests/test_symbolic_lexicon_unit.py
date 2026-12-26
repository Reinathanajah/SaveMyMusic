from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.Config import loadPreset
from engine.coupled.StateTensor import SINGLE_WRITER_OWNERS, StateTensor
from engine.Schema import CandidateNoteGraph, HairpinEvent, NoteEvent, TempoChangeEvent, TempoCurveEvent
from engine.SchemaBase import SoftDnaSummary


def test_cp3b_abrsm_catalog_has_105_plus_unique_symbols_across_4_tracks() -> None:
    """[CP3B R-03b] Pure data catalog holds >= 105 unique ABRSM Grade 1-5+ symbols across all 4 tracks."""
    from engine.conductor.SymbolicLexicon import ABRSM_SYMBOL_CATALOG, classifyTempoHeading

    symbols = [e.symbol for e in ABRSM_SYMBOL_CATALOG]
    assert len(symbols) >= 105, f"Expected >= 105 ABRSM symbols, got {len(symbols)}"
    assert len(set(s.lower() for s in symbols)) == len(symbols), "Duplicate symbol in ABRSM_SYMBOL_CATALOG"

    tracks = {e.track for e in ABRSM_SYMBOL_CATALOG}
    assert tracks == {"tempo_heading", "tempo_transition", "character", "technique_dynamic"}

    # Monotonic Track-A tempo headings (zero hardcoded 5-word table)
    assert classifyTempoHeading(36.0) == "Larghissimo"
    assert classifyTempoHeading(57.0) == "Lento"
    assert classifyTempoHeading(66.0) == "Adagio"
    assert classifyTempoHeading(94.0) == "Moderato"
    assert classifyTempoHeading(129.0) == "Allegro"
    assert classifyTempoHeading(155.0) == "Vivace"
    assert classifyTempoHeading(178.0) == "Presto"
    assert classifyTempoHeading(204.0) == "Prestissimo"

    # Anti-hardcode static audit: no `== "con fuoco"` or `== "mesto"` cheats in SymbolicLexicon.py
    src = Path("engine/conductor/SymbolicLexicon.py").read_text(encoding="utf-8")
    assert '== "con fuoco"' not in src and '== "mesto"' not in src


def test_cp3b_prefix_sum_fastest_span_dp_and_ood_jazz_zero_italian_words() -> None:
    """[CP3B R-03b] Prefix-sum DP segments slow minor -> fast fiery cleanly; OOD alphaBar < 0.15 emits 0 Italian words."""
    from engine.conductor.SymbolicLexicon import (
        BAR_FEAT_DIM,
        solveSymbolicRegimeSpans,
    )

    # 20 bars: Bars 1..4 slow (57 BPM, L_dyn=-28 dB, NPS=1.5, minor); Bars 5..20 fast loud fiery (130 BPM, L_dyn=-10 dB, NPS=12, minor)
    feats = np.zeros((20, BAR_FEAT_DIM), dtype=np.float64)
    for m in range(4):
        feats[m] = [np.log2(57.0 / 90.0), -28.0 / 6.0, np.log2(1.0 + 1.5), 0.35, (64.0 - 60.0) / 24.0, 1.2]
    for m in range(4, 20):
        feats[m] = [np.log2(130.0 / 90.0), -10.0 / 6.0, np.log2(1.0 + 12.0), -0.10, (70.0 - 60.0) / 24.0, 3.0]

    spans = solveSymbolicRegimeSpans(
        barFeats6d=feats,
        breakBars={4},
        barModes=["minor"] * 20,
        dominantEra="romantic",
        alphaBar=0.75,
    )
    assert len(spans) == 2, f"Expected 2 clean spans split at breakBar 4, got {spans}"
    assert spans[0].startBar == 1 and spans[0].endBar == 4
    assert spans[0].symbol in {"mesto", "dolente", "lagrimoso"}, f"Slow minor opening got {spans[0]}"
    assert spans[1].startBar == 5 and spans[1].endBar == 20
    assert spans[1].symbol in {"con fuoco", "appassionato", "agitato", "tempestoso"}, f"Fast fiery Allegro got {spans[1]}"

    # OOD Jazz guard (alphaBar = 0.08 < 0.15): MUST emit 0 Italian character words!
    oodSpans = solveSymbolicRegimeSpans(
        barFeats6d=feats,
        breakBars={4},
        barModes=["minor"] * 20,
        dominantEra="modern",
        alphaBar=0.08,
    )
    assert oodSpans == [], f"OOD piece (alphaBar=0.08) leaked Italian character words: {oodSpans}"


def test_cp3b_wave10a_symbolic_lexicon_ssa_slot_multibar_cresc_and_a_tempo() -> None:
    """[CP3B W10a + N5] Wave 10a commits symbolicRegimeLedger SSA slot, emits multi-bar cresc./dim. text & a tempo after rit."""
    from engine.conductor.SymbolicLexicon import applySymbolicLexiconWave10a

    assert SINGLE_WRITER_OWNERS.get("symbolicRegimeLedger") == "SymbolicLexicon"

    # 16-bar piece @ 120 BPM (2.0s/bar): steady Allegro, Bars 5-8 ritardando -> Bar 9 resumes 120 BPM (a tempo!),
    # plus a 4-bar continuous crescendo hairpin spanning Bars 10..13 (8.0s -> N5 italic "cresc." text!).
    notes: list[NoteEvent] = []
    for m in range(16):
        for k in range(4):
            t = m * 2.0 + k * 0.5
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=64 + (k % 4), onsetSec=t, offsetSec=t + 0.4, velocity=88))
    beatTempos = [120.0] * 16 + [112.0, 104.0, 96.0, 88.0, 84.0, 82.0, 80.0, 78.0] + [120.0] * 40
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=32.0,
        tempoBpm=120.0,
        beatTimesSec=[k * 0.5 for k in range(65)],
        beatTemposBpm=beatTempos,
        tempoChanges=[TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=120.0, label="Allegro")],
        tempoCurves=[TempoCurveEvent(label="rit.", startSec=8.0, endSec=12.0, startBpm=112.0, endBpm=78.0)],
        hairpins=[HairpinEvent(instrumentId="piano_rh", startSec=18.0, endSec=26.0, wedgeType="crescendo", hidden=False)],
        notes=notes,
        softDnaSummary=SoftDnaSummary(dominantStyle="chopin", alphaBar=0.65),
    )
    preset = loadPreset("solo_piano")
    with StateTensor.openRun("cp3b_w10a_ssa", sampleRate=22050, durationSec=32.0) as z:
        outG, ledger = applySymbolicLexiconWave10a(g, preset, songDna=None, stateTensor=z)
        assert "symbolicRegimeLedger" in z.slots
        assert z.readSlot("symbolicRegimeLedger", "test") == ledger
        with pytest.raises(RuntimeError):
            z.commitSlot("symbolicRegimeLedger", "SymbolicLexicon", ledger)

        # N5: 4-bar crescendo hairpin emits italic "cresc." ExpressionEvent on Bar 10
        exprTexts = {(e.measureNumber, e.text.strip().lower()) for e in outG.expressions}
        assert (10, "cresc.") in exprTexts, f"Missing N5 multi-bar 'cresc.' text: {exprTexts}"
        # Track B: resumption after rit. emits "a tempo" TempoCurveEvent at Bar 7 (t=12.0s)
        curveLabels = {(int(round(c.startSec / 2.0)) + 1, c.label.strip().lower()) for c in outG.tempoCurves}
        assert any(lbl == "a tempo" for _, lbl in curveLabels), f"Missing 'a tempo' resumption after rit.: {outG.tempoCurves}"


def test_cp3b_zero_hardcoded_dna_expressions_ood_guard_and_e6_hidden_tempo_sign_filter() -> None:
    """[CP3B R-03b + E6] Zero hardcoded con fuoco/mesto in DNASolver/DNABridge, OOD alphaBar guard, and E6 hidden-BPM filter."""
    from engine.conductor.SymbolicLexicon import applySymbolicLexiconWave10a
    from engine.dna.DNASolver import BarDNAResult, SongDNAProfile
    from engine.export.ScoreMapBuilder import _filterContradictoryTempoWords

    solverSrc = Path("engine/dna/DNASolver.py").read_text(encoding="utf-8")
    bridgeSrc = Path("engine/dna/DNABridge.py").read_text(encoding="utf-8")
    for banned in ("_STYLE_EXPRESSION_WORD", "_resolveBarExpression", "_resolveEnergeticExpr", "_shouldUpgradeSemplice"):
        assert banned not in solverSrc, f"Legacy hardcoded helper {banned!r} still in DNASolver.py!"
    assert '== "con fuoco"' not in bridgeSrc, "Hardcoded 'con fuoco' cheat still in DNABridge.py!"

    # OOD alphaBar < 0.15 emits 0 DNA character expressions via live SymbolicLexicon
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=8.0, tempoBpm=120.0, notes=[])
    oodDna = SongDNAProfile(
        pieceId="jazz", universeDigest="0", dominantStyle="chopin", alphaBar=0.05,
        barDna=[BarDNAResult(measureNumber=1, dominantStyle="chopin", eraGroup="romantic", localConfidence=0.8, recursiveConfidence=0.8, meanInternalNorm=0.2, recommendedExpression="con fuoco", barDnaU64=0)],
        recommendedExpressions=[(1, "con fuoco")],
    )
    gOut, _ = applySymbolicLexiconWave10a(g, loadPreset("solo_piano"), songDna=oodDna)
    assert len(gOut.expressions) == 0, f"OOD DNA (alphaBar=0.05) leaked expressions: {gOut.expressions}"

    # E6: accel. on a bar whose actual emitted hiddenBeatTempos drops 120 -> 92 MUST be suppressed even without a <metronome>!
    filtered = _filterContradictoryTempoWords(
        tempoWords={5: ["accel."], 8: ["rit."]},
        tempoChangeByM={0: TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=120.0, label="Allegro")},
        hiddenTempoByM={
            4: {0: 122.0, 24: 120.0},
            5: {0: 118.0, 24: 104.0, 48: 92.0},
            6: {0: 90.0},
            7: {0: 95.0},
            8: {0: 105.0, 24: 118.0},
            9: {0: 124.0},
        },
    )
    assert 5 not in filtered, f"Contradictory accel. survived on BPM plunge 120->92: {filtered}"
    assert 8 not in filtered, f"Contradictory rit. survived on BPM surge 95->124: {filtered}"


def test_cp3b_concert_hall_mastering_gain_invariant_character_classification() -> None:
    """[CP3B R-03b] Quiet concert-hall mastering (-24 dBFS ff climax) must still classify stormy Allegro as fiery, not leggiero."""
    from engine.conductor.SymbolicLexicon import applySymbolicLexiconWave10a

    notes: list[NoteEvent] = []
    # Bars 1..4 slow Lento (57 BPM, sparse); Bars 5..12 fast dense Allegro (129 BPM, 24 notes/bar)
    beatTimes: list[float] = [0.0]
    for _ in range(16):
        beatTimes.append(beatTimes[-1] + 60.0 / 57.0)
    for _ in range(32):
        beatTimes.append(beatTimes[-1] + 60.0 / 129.0)
    for b in range(16):
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=beatTimes[b], offsetSec=beatTimes[b] + 0.8, velocity=56))
    for b in range(16, 48):
        dt = (beatTimes[b + 1] - beatTimes[b]) / 6.0
        for s in range(6):
            t0 = beatTimes[b] + s * dt
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=76 - (s % 4), onsetSec=t0, offsetSec=t0 + 0.06, velocity=108))
        notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=beatTimes[b], offsetSec=beatTimes[b] + 0.3, velocity=102))

    # Realistic concert-hall excCurveLDyn: Lento at -39 dBFS, Allegro ff climax at -25 dBFS (NOT -10 dBFS!)
    excArr = np.array([-39.0] * 16 + [-25.0] * 32, dtype=np.float64)
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=beatTimes[-1] + 0.5,
        tempoBpm=129.0,
        keyMode="minor",
        beatTimesSec=beatTimes,
        beatTemposBpm=[57.0] * 16 + [129.0] * 32,
        tempoChanges=[
            TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=57.0, label="Lento"),
            TempoChangeEvent(measureNumber=5, timeSec=beatTimes[16], tempoBpm=129.0, label="Allegro"),
        ],
        notes=notes,
        softDnaSummary=SoftDnaSummary(dominantStyle="chopin", alphaBar=0.75),
    )
    with StateTensor.openRun("cp3b_hall_gain", sampleRate=22050, durationSec=g.durationSec) as z:
        z.commitSlot("excCurveLDyn", "GlobalController", excArr)
        outG, ledger = applySymbolicLexiconWave10a(g, loadPreset("solo_piano"), stateTensor=z)
    byBar = {e.measureNumber: e.text for e in outG.expressions}
    assert byBar.get(1) == "mesto", f"Expected Bar 1 mesto, got {byBar}"
    assert byBar.get(5) in {"con fuoco", "appassionato", "agitato", "tempestoso"}, (
        f"Concert-hall -25 dBFS ff Allegro misclassified as {byBar.get(5)!r} (ledger={ledger.spans})"
    )
