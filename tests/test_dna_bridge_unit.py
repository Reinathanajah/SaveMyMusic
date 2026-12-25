"""FX159 unit tests for engine/dna/DNABridge.py (Audit #100 F-01..F-05)."""
from __future__ import annotations

import pytest

from engine.Config import loadPreset
from engine.dna.DNABridge import (
    DNAHarmonicJudgment,
    _canApplyTripleDelete,
    applyDnaHarmonicPruning,
    isProtectedNoteOvercorrection,
    judgeAnomaliesWithDnaAndPopulis,
)
from engine.dna.DNASolver import SongDNAProfile
from engine.Schema import CandidateNoteGraph, NoteEvent, QuantizedSlot


def _makeDna(protBars: list[int], chromTol: float = 0.95) -> SongDNAProfile:
    return SongDNAProfile(
        pieceId="fx159_unit",
        dominantStyle="extended_modern" if chromTol >= 0.8 else "chopin",
        chromaticTolerance=chromTol,
        dissonanceProtectionBars=protBars,
    )


def test_fx159_1_chromatic_protection_zero_deficit_delete_and_b7() -> None:
    """[FX159.1] Inverted chromatic protection fixed, zero-deficit/isProt delete blocked, & B7 loud-ghost works."""
    preset = loadPreset("solo_piano")
    # Bar 1 [0..2s]: C major + chromatic F#4 (66) & diatonic G4 (67)
    # Bar 2 [2..4s]: reprise of Bar 1 (C4, E4, G4) + passing F#4 (66) + loud vacuum ghost Bb5 (82)
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80, rawVelocity=80, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.5, offsetSec=1.0, velocity=80, rawVelocity=80, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.0, offsetSec=1.5, velocity=80, rawVelocity=80, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=66, onsetSec=1.5, offsetSec=1.9, velocity=70, rawVelocity=70, confidence=0.80),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=2.0, offsetSec=2.5, velocity=80, rawVelocity=80, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=2.5, offsetSec=3.0, velocity=80, rawVelocity=80, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=3.0, offsetSec=3.5, velocity=80, rawVelocity=80, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=66, onsetSec=3.5, offsetSec=3.8, velocity=48, rawVelocity=48, confidence=0.45),
        NoteEvent(instrumentId="piano_rh", midiPitch=82, onsetSec=3.6, offsetSec=3.9, velocity=90, rawVelocity=90, confidence=0.85),
    ]
    graph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=4.0,
        keyFifths=0, keyMode="major", notes=notes, populisMotifAnchors={2: 1},
        barLocalKeys={1: (0, "major"), 2: (0, "major")},
    )
    dna = _makeDna(protBars=[1, 2], chromTol=0.95)
    ctx = {
        "paired_swap_candidates": [
            # Chromatic F#4 (66) -> diatonic G4 (67) on protected Bar 1 with weak acoustic evidence: MUST PROTECT
            {"note_index": 3, "measure": 1, "inst": "piano_rh", "from_pitch": 66, "to_pitch": 67, "surplus_db": 2.0, "deficit_db": -3.0, "coherence_delta": 0.05},
            # Diatonic G4 (67) -> chromatic F#4 (66) on protected Bar 1 with strong acoustic evidence: MUST ALLOW SWAP
            {"note_index": 2, "measure": 1, "inst": "piano_rh", "from_pitch": 67, "to_pitch": 66, "surplus_db": 8.0, "deficit_db": -12.0, "coherence_delta": 0.30},
        ],
        "spurious_note_candidates": [
            # Zero-deficit real passing tone on protected Bar 2 (even if ancAbsent): MUST PROTECT
            {"note_index": 7, "measure": 2, "inst": "piano_rh", "midi": 66, "deficit_db": 0.0, "h1_support": 1.0, "phase_coherence": 0.90},
            # B7 loud vacuum ghost (rawV=90, -18 dB, H1=0.005, coh=0.12) on Bar 2: MUST DELETE (H1 < 0.02 -> not protected!)
            {"note_index": 8, "measure": 2, "inst": "piano_rh", "midi": 82, "deficit_db": -18.0, "h1_support": 0.005, "phase_coherence": 0.12},
        ],
    }
    judgments, _ = judgeAnomaliesWithDnaAndPopulis(graph, ctx, dna)
    byKey = {(j.anomalyType, j.noteIndex): j for j in judgments}
    assert byKey[("paired_swap", 3)].verdict == "protect_chromatic", (
        f"Chromatic F#4 on protected Bar 1 was NOT protected: {byKey[('paired_swap', 3)]}"
    )
    assert byKey[("paired_swap", 2)].verdict == "confirm_swap", (
        f"Strong acoustic swap G4->F#4 was wrongly blocked: {byKey[('paired_swap', 2)]}"
    )
    assert byKey[("spurious_note", 7)].verdict == "protect_chromatic", (
        f"Zero-deficit passing note on protected bar wrongly judged: {byKey[('spurious_note', 7)]}"
    )
    assert byKey[("spurious_note", 8)].verdict == "confirm_delete"

    # Non-protected bar with ancAbsent but ZERO acoustic deficit must NEVER confirm_delete
    graphUnprot = graph.model_copy(update={"notes": [n for idx, n in enumerate(notes) if idx != 3]})
    ctxZeroDef = {
        "spurious_note_candidates": [
            {"note_index": 6, "measure": 2, "inst": "piano_rh", "midi": 66, "deficit_db": 0.0, "h1_support": 0.90, "phase_coherence": 0.85},
        ],
    }
    jUnprot, _ = judgeAnomaliesWithDnaAndPopulis(graphUnprot, ctxZeroDef, _makeDna(protBars=[], chromTol=0.25))
    assert jUnprot[0].verdict != "confirm_delete", f"Zero-deficit ancAbsent note wrongly confirmed for delete: {jUnprot[0]}"
    assert _canApplyTripleDelete(jUnprot[0], graphUnprot.notes[6], ctxZeroDef["spurious_note_candidates"][0]) is False

    # _canApplyTripleDelete must always respect isProt=True and B7 phase_coherence
    jDelFake = DNAHarmonicJudgment(
        anomalyType="spurious_note", measureNumber=2, noteIndex=7, midiPitch=66,
        verdict="confirm_delete", anchorSupportsAction=True,
    )
    assert _canApplyTripleDelete(jDelFake, notes[7], {"deficit_db": -14.0, "h1_support": 0.01, "phase_coherence": 0.2}, isProt=True) is False
    assert _canApplyTripleDelete(byKey[("spurious_note", 8)], notes[8], ctx["spurious_note_candidates"][1]) is True
    assert _canApplyTripleDelete(byKey[("spurious_note", 8)], notes[8], {"deficit_db": -18.0, "h1_support": 0.005, "phase_coherence": 0.85}) is False

    # End-to-end B7 loud-ghost pruning deletes index 8 while preserving index 7
    pruned, _, ghN = applyDnaHarmonicPruning(graph, preset, [byKey[("spurious_note", 7)], byKey[("spurious_note", 8)]], ctx)
    assert ghN == 1 and 82 not in [n.midiPitch for n in pruned.notes] and 66 in [n.midiPitch for n in pruned.notes]


def test_fx159_2_octave_dominant_reprise_noise_inpaint_and_anacrusis() -> None:
    """[FX159.2] Octave (+12) & dominant (+7) reprise, reject 0.1dB/coh=0 inpaint, & anacrusis/leadInSec alignment."""
    # (a) Exact octave-up reprise (+12): Bar 1 [60, 64, 67] -> Bar 2 [72, 76, 79]
    octNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.5, offsetSec=1.0, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.0, offsetSec=1.5, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=2.0, offsetSec=2.5, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=2.5, offsetSec=3.0, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=79, onsetSec=3.0, offsetSec=3.5, velocity=80),
    ]
    gOct = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=4.0,
        notes=octNotes, populisMotifAnchors={2: 1},
    )
    _, compsOct = judgeAnomaliesWithDnaAndPopulis(gOct, {"missing_note_candidates": []}, None, flaggedMeasures=[2])
    assert len(compsOct) == 1 and compsOct[0]["transposition_semitones"] == 12
    assert compsOct[0]["anchor_pitches_missing_in_reprise"] == [] and compsOct[0]["extra_pitches_not_in_anchor"] == []

    # Octave swap support (60 -> 72 in Bar 2 alongside 76, 79)
    octErrNotes = list(octNotes)
    octErrNotes[3] = octNotes[3].model_copy(update={"midiPitch": 60})
    gOctErr = gOct.model_copy(update={"notes": octErrNotes})
    jOctSw, _ = judgeAnomaliesWithDnaAndPopulis(
        gOctErr,
        {"paired_swap_candidates": [{"note_index": 3, "measure": 2, "from_pitch": 60, "to_pitch": 72, "surplus_db": 6.0, "deficit_db": -7.0, "coherence_delta": 0.20}]},
        None,
    )
    assert jOctSw[0].anchorSupportsAction is True and jOctSw[0].verdict == "confirm_swap"

    # (b) Dominant reprise (+7): Bar 1 [60, 64, 67] -> Bar 2 [67, 71, 74]
    domNotes = octNotes[:3] + [
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=2.0, offsetSec=2.5, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=71, onsetSec=2.5, offsetSec=3.0, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=3.0, offsetSec=3.5, velocity=80),
    ]
    gDom = gOct.model_copy(update={"notes": domNotes})
    _, compsDom = judgeAnomaliesWithDnaAndPopulis(gDom, {"missing_note_candidates": []}, None, flaggedMeasures=[2])
    assert len(compsDom) == 1 and compsDom[0]["transposition_semitones"] == 7
    assert compsDom[0]["anchor_pitches_missing_in_reprise"] == [] and compsDom[0]["extra_pitches_not_in_anchor"] == []

    # (c) Reject confirm_inpaint on noise (0.1 dB / coh=0.0) and on 3-octave-off pitch C1 (MIDI 24)
    jMiss, _ = judgeAnomaliesWithDnaAndPopulis(
        gOct,
        {
            "missing_note_candidates": [
                {"measure": 2, "midi": 24, "surplus_db": 0.1, "phase_coherence": 0.0},
                {"measure": 2, "midi": 72, "surplus_db": 0.1, "phase_coherence": 0.0},
                {"measure": 2, "midi": 72, "surplus_db": 4.2, "phase_coherence": 0.60},
            ],
        },
        None,
    )
    assert jMiss[0].verdict == "neutral", f"3-octave-off noise C1 wrongly inpainted: {jMiss[0]}"
    assert jMiss[1].verdict == "neutral", f"0.1 dB / coh=0.0 noise wrongly inpainted: {jMiss[1]}"
    assert jMiss[2].verdict == "confirm_inpaint"

    # (d) Anacrusis pickup & leadInSec alignment in isProtectedNoteOvercorrection + timeSigDen=0 guard
    btsPickup = [0.5 * k for k in range(14)]  # downbeats [1, 5, 9, 13] => Bar 1=[0..0.5), Bar 2=[0.5..2.5)
    dnaBar2 = _makeDna(protBars=[2], chromTol=0.30)
    assert isProtectedNoteOvercorrection(
        0.5, 66, 21, 108, 120.0, 4, 4, dnaBar2, beatTimesSec=btsPickup, downbeatBeatIndices=[1, 5, 9, 13],
    ) is True
    assert isProtectedNoteOvercorrection(
        0.1, 66, 21, 108, 120.0, 4, 4, dnaBar2, beatTimesSec=btsPickup, downbeatBeatIndices=[1, 5, 9, 13],
    ) is False
    dnaBar1 = _makeDna(protBars=[1], chromTol=0.30)
    assert isProtectedNoteOvercorrection(
        2.6, 66, 21, 108, 120.0, 4, 4, dnaBar1, beatTimesSec=None, leadInSec=2.5,
    ) is True
    with pytest.raises(ValueError):
        isProtectedNoteOvercorrection(0.5, 66, 21, 108, 120.0, 4, 0, dnaBar1)


def test_fx159_3_unison_dup_delete_swap_order_stale_slots_and_immutability() -> None:
    """[FX159.3] Block unison duplicate swap, enforce swap-before-delete order safety, clear stale quantizedSlots."""
    preset = loadPreset("solo_piano")
    # (a) Swap 66 -> 67 at t=2.0s where G4 (67) ALREADY exists on piano_rh: MUST NOT create duplicate unison!
    notesDup = [
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=2.0, offsetSec=2.5, velocity=82, rawVelocity=82, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=66, onsetSec=2.0, offsetSec=2.5, velocity=70, rawVelocity=70, confidence=0.75),
    ]
    gDup = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, durationSec=4.0, notes=notesDup,
        quantizedSlots=[QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=66, startDiv=96, endDiv=120)],
    )
    jDup = [
        DNAHarmonicJudgment(
            anomalyType="paired_swap", measureNumber=2, noteIndex=1, midiPitch=66, targetMidiPitch=67,
            verdict="confirm_swap", anchorSupportsAction=True,
        )
    ]
    ctxDup = {
        "paired_swap_candidates": [
            {"note_index": 1, "measure": 2, "from_pitch": 66, "to_pitch": 67, "surplus_db": 7.0, "deficit_db": -8.0, "coherence_delta": 0.25},
        ],
    }
    resDup, swDup, delDup = applyDnaHarmonicPruning(gDup, preset, jDup, ctxDup)
    assert swDup == 0 and delDup == 0 and resDup is gDup

    # (b) Delete judgment BEFORE Swap judgment on SAME noteIndex=0: must apply swap, NOT double-count & delete!
    notesOrd = [
        NoteEvent(instrumentId="piano_rh", midiPitch=66, onsetSec=0.5, offsetSec=1.0, velocity=40, rawVelocity=40, confidence=0.40),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=85, rawVelocity=85, confidence=0.95),
    ]
    staleSlot = QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=66, startDiv=24, endDiv=48)
    gOrd = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, durationSec=2.0, notes=notesOrd, quantizedSlots=[staleSlot],
    )
    jDel = DNAHarmonicJudgment(
        anomalyType="spurious_note", measureNumber=1, noteIndex=0, midiPitch=66,
        verdict="confirm_delete", anchorSupportsAction=True,
    )
    jSw = DNAHarmonicJudgment(
        anomalyType="paired_swap", measureNumber=1, noteIndex=0, midiPitch=66, targetMidiPitch=67,
        verdict="confirm_swap", anchorSupportsAction=True,
    )
    ctxOrd = {
        "paired_swap_candidates": [
            {"note_index": 0, "measure": 1, "from_pitch": 66, "to_pitch": 67, "surplus_db": 7.5, "deficit_db": -8.5, "coherence_delta": 0.25},
        ],
        "spurious_note_candidates": [
            {"note_index": 0, "measure": 1, "midi": 66, "deficit_db": -12.0, "h1_support": 0.01, "phase_coherence": 0.20},
        ],
    }
    pruned1, sw1, del1 = applyDnaHarmonicPruning(gOrd, preset, [jDel, jSw], ctxOrd)
    pruned2, sw2, del2 = applyDnaHarmonicPruning(gOrd, preset, [jSw, jDel], ctxOrd)
    assert (sw1, del1) == (1, 0) and (sw2, del2) == (1, 0)
    assert sorted(n.midiPitch for n in pruned1.notes) == [60, 67]
    assert sorted(n.midiPitch for n in pruned2.notes) == [60, 67]
    # Stale quantizedSlots cleared on pruned graph, while original graph remains 100% immutable
    assert pruned1.quantizedSlots == []
    assert len(gOrd.quantizedSlots) == 1 and gOrd.quantizedSlots[0].midiPitch == 66
    assert gOrd.notes[0].midiPitch == 66


def test_ghp36_missing_note_octave_pc_support_and_spurious_anc_absent_unprotects() -> None:
    """[GHP-36] Missing note allows octave pitch-class anchor support (>=4dB, coh>=0.55); spurious isProt requires not ancAbsent."""
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.5, velocity=90),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.5, offsetSec=1.0, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.0, offsetSec=1.5, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=2.0, offsetSec=2.5, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=2.5, offsetSec=3.0, velocity=85),
        NoteEvent(instrumentId="piano_rh", midiPitch=66, onsetSec=3.0, offsetSec=3.5, velocity=40),
    ]
    graph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, durationSec=4.0, notes=notes,
        keyFifths=0, keyMode="major", populisMotifAnchors={2: 1},
    )
    dna = SongDNAProfile(pieceId="ghp36", dissonanceProtectionBars=[2])
    ctx = {
        "missing_note_candidates": [
            {"measure": 2, "midi": 60, "surplus_db": 4.5, "phase_coherence": 0.60},
            {"measure": 2, "midi": 60, "surplus_db": 3.5, "phase_coherence": 0.60},
        ],
        "spurious_note_candidates": [
            {"note_index": 5, "measure": 2, "midi": 66, "deficit_db": -8.0, "h1_support": 0.03, "phase_coherence": 0.20},
        ],
    }
    judgments, _ = judgeAnomaliesWithDnaAndPopulis(graph, ctx, dna)
    missingJ = [j for j in judgments if j.anomalyType == "missing_note"]
    spuriousJ = [j for j in judgments if j.anomalyType == "spurious_note"]
    assert missingJ[0].verdict == "confirm_inpaint" and missingJ[0].anchorSupportsAction is True
    assert missingJ[1].verdict == "neutral"
    assert spuriousJ[0].verdict == "confirm_delete"


def test_b5_05b_smooth_chromatic_tolerance_no_cliff_and_cc_cap() -> None:
    """[B5-05b] Remove binary cliff at chromaticTolerance==0.60; smooth alphaBar shrinkage; DNABridge CC <= 14."""
    import ast
    from pathlib import Path
    from engine.dna.DNABridge import chromaticProtectionScore, effectiveChromaticTolerance

    # 1. Smooth monotonic effectiveChromaticTolerance & chromaticProtectionScore across 0.59..0.61 (0 cliff!)
    vals = [
        chromaticProtectionScore(
            SongDNAProfile(pieceId="cliff", chromaticTolerance=ct, alphaBar=0.50, dissonanceProtectionBars=[]),
            measureNumber=1,
        )
        for ct in (0.59, 0.60, 0.61)
    ]
    assert vals[0] < vals[1] < vals[2]
    assert (vals[1] - vals[0]) < 0.02 and (vals[2] - vals[1]) < 0.02

    dnaZeroAlpha = SongDNAProfile(pieceId="ood", chromaticTolerance=0.95, alphaBar=0.0, dissonanceProtectionBars=[])
    assert effectiveChromaticTolerance(dnaZeroAlpha) == pytest.approx(0.35, abs=1e-4)

    # 2. Non-protected bar MUST NOT abruptly flip True solely due to chromaticTolerance=0.61 cliff
    dnaUnprot = SongDNAProfile(pieceId="no_cliff", chromaticTolerance=0.61, alphaBar=0.50, dissonanceProtectionBars=[2])
    assert isProtectedNoteOvercorrection(0.1, 66, 21, 108, 120.0, 4, 4, dnaUnprot) is False
    assert isProtectedNoteOvercorrection(2.1, 66, 21, 108, 120.0, 4, 4, dnaUnprot) is True

    # 3. Strict CI gate: DNABridge.py LOC <= 550 and max McCabe CC <= 14
    src = Path("engine/dna/DNABridge.py").read_text(encoding="utf-8")
    assert len(src.splitlines()) <= 550
    tree = ast.parse(src)
    branchTypes = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp)
    maxCc = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cc = 1
            for sub in ast.walk(node):
                if isinstance(sub, branchTypes):
                    cc += 1
                elif isinstance(sub, ast.BoolOp):
                    cc += len(sub.values) - 1
                elif isinstance(sub, ast.comprehension):
                    cc += 1 + len(sub.ifs)
            maxCc = max(maxCc, cc)
    assert maxCc <= 14, f"DNABridge.py violated strict CC <= 14 cap: maxCC={maxCc}"


def test_b5b_03_soft_dna_summary_compatible_with_bridge() -> None:
    """[B5B-03] DNABridge effectiveChromaticTolerance & adaptPriorToDna accept SoftDnaSummary smoothly."""
    from engine.dna.DNABridge import adaptPriorToDna, effectiveChromaticTolerance
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior
    from engine.SchemaBase import SoftDnaSummary

    oodSum = SoftDnaSummary(dominantStyle="unknown", alphaBar=0.0, chromaticTolerance=0.95)
    assert effectiveChromaticTolerance(oodSum) == pytest.approx(0.35, abs=1e-4)
    vals = [
        effectiveChromaticTolerance(SoftDnaSummary(dominantStyle="chopin", alphaBar=0.50, chromaticTolerance=ct))
        for ct in (0.59, 0.60, 0.61)
    ]
    assert vals[0] < vals[1] < vals[2]
    assert (vals[1] - vals[0]) < 0.02 and (vals[2] - vals[1]) < 0.02
    prior = adaptPriorToDna(OrchestrationPrior(presetName="solo_piano"), oodSum)
    assert prior.chromaticTolerance == pytest.approx(0.35, abs=1e-4)



