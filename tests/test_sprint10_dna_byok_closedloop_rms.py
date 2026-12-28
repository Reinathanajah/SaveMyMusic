"""
Sprint 10 Isolated Unit Verification (`S10`: F11/F29 Contextual Voice-Leading Spelling,
F29 DNA Harmonic Judge + Triple-Judge Pruning, and F25 Closed-Loop Bar RMS Calibration).
"""
from __future__ import annotations

import numpy as np

from engine.calibration.MuseScoreOracle import midiToStepAlterOctave
from engine.conductor.GlobalController import calibrateBeatDynamicsClosedLoopRms
from engine.conductor.RoutingPolicy import MUSESOUNDS_DYN_ORDER
from engine.Config import loadPreset
from engine.dna.DNABridge import (
    applyDnaHarmonicPruning,
    judgeAnomaliesWithDnaAndPopulis,
)
from engine.dna.DNASolver import BarDNAResult, SongDNAProfile
from engine.Schema import CandidateNoteGraph, NoteEvent


def _makeBarChordNotes(
    barDynamics: list[str],
    beatSec: float = 0.5,
    beatsPerBar: int = 4,
) -> list[NoteEvent]:
    """Build real 3-note piano chords on every beat across all bars with explicit printed dynamics."""
    notes: list[NoteEvent] = []
    for barIdx, dyn in enumerate(barDynamics):
        for b in range(beatsPerBar):
            t0 = (barIdx * beatsPerBar + b) * beatSec
            for pitch, inst in ((48, "piano_lh"), (60, "piano_rh"), (67, "piano_rh")):
                notes.append(
                    NoteEvent(
                        instrumentId=inst,
                        midiPitch=pitch,
                        onsetSec=t0,
                        offsetSec=t0 + beatSec * 0.85,
                        velocity=82 if dyn != "p" else 48,
                        rawVelocity=82 if dyn != "p" else 48,
                        dynamic=dyn,
                        confidence=0.95,
                    )
                )
    return notes


def test_s10_f11_f29_contextual_voice_leading_spelling() -> None:
    """FX138.1: Assert full 3-tuple (step, alter, octave) including B#3/Cb4/E#4/Fb4 octave boundaries."""
    cases = [
        # A minor (fifths=0, minor): descending Eb4 vs ascending D#4
        (63, 0, "minor", -1, ("E", -1, 4)),
        (63, 0, "minor", 1, ("D", 1, 4)),
        # Descending Bb4 vs ascending A#4
        (70, 0, "minor", -1, ("B", -1, 4)),
        (70, 0, "minor", 1, ("A", 1, 4)),
        # Harmonic-minor leading tones G#4 (A minor) & C#4 (D minor) stay sharp even descending
        (68, 0, "minor", -1, ("G", 1, 4)),
        (61, -1, "minor", -1, ("C", 1, 4)),
        # 1-sharp (E minor) default PC 10 is Bb4 when melodicDir=0
        (70, 1, "minor", 0, ("B", -1, 4)),
        # Key-signature F#4 in D major (+2 sharps) never flips to Gb4 when descending
        (66, 2, "major", -1, ("F", 1, 4)),
        # FX31 octave-carry enharmonic boundaries: B#3 (MIDI 60) and Cb4 (MIDI 59)
        (60, 7, "major", 0, ("B", 1, 3)),
        (60, 4, "minor", -1, ("B", 1, 3)),
        (59, -6, "major", 0, ("C", -1, 4)),
        (59, -7, "major", 0, ("C", -1, 4)),
        # Extreme sharp/flat diatonic E#4 (MIDI 65, F# major) & Fb4 (MIDI 64, Cb major)
        (65, 6, "major", 0, ("E", 1, 4)),
        (64, -7, "major", 0, ("F", -1, 4)),
    ]
    for midi, fifths, mode, mDir, expected in cases:
        got = midiToStepAlterOctave(midi, keyFifths=fifths, keyMode=mode, melodicDir=mDir)
        assert got == expected, (
            f"Spelling mismatch for midi={midi} (fifths={fifths}, mode={mode}, dir={mDir}): "
            f"got {got}, expected {expected}"
        )


def _buildRubatoDnaGraph() -> tuple[CandidateNoteGraph, SongDNAProfile, dict]:
    # Rubato 0.65s/beat (beats 0..35) with nominal tempoBpm=120.0 (0.5s/beat):
    # Bar 1 starts at 0.0s, Bar 5 starts at 10.4s (would mis-bucket to Bar 6 if beatTimesSec ignored!),
    # Bar 9 starts at 20.8s (would mis-bucket to Bar 11 if beatTimesSec ignored!).
    beatSec = 0.65
    bts = [round(k * beatSec, 4) for k in range(37)]
    downbeats = [m * 4 for m in range(9)]
    b1, b5, b9 = bts[0], bts[16], bts[32]
    notes = [
        # Bar 1: A minor exposition (A4, C5, E5, A3)
        NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=b1, offsetSec=b1 + 0.5, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=b1 + beatSec, offsetSec=b1 + beatSec + 0.5, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=b1 + 2 * beatSec, offsetSec=b1 + 2 * beatSec + 0.5, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=b1, offsetSec=b1 + 2 * beatSec, velocity=80, rawVelocity=80, confidence=0.95),
        # Bar 5: DNA-protected chromatic dissonance (Bb4=70)
        NoteEvent(instrumentId="piano_rh", midiPitch=70, onsetSec=b5, offsetSec=b5 + 0.5, velocity=48, rawVelocity=48, confidence=0.74),
        # Bar 9: Reprise of Bar 1 with wrong semitone 70->69 (idx 5) + vacuum ghost 90 (idx 6)
        NoteEvent(instrumentId="piano_rh", midiPitch=70, onsetSec=b9, offsetSec=b9 + 0.5, velocity=56, rawVelocity=56, confidence=0.76),
        NoteEvent(instrumentId="piano_rh", midiPitch=90, onsetSec=b9 + beatSec, offsetSec=b9 + beatSec + 0.3, velocity=40, rawVelocity=40, confidence=0.42),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=b9 + beatSec, offsetSec=b9 + beatSec + 0.5, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=b9 + 2 * beatSec, offsetSec=b9 + 2 * beatSec + 0.5, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=b9, offsetSec=b9 + 2 * beatSec, velocity=80, rawVelocity=80, confidence=0.95),
    ]
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=bts[-1],
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        keyFifths=0,
        keyMode="minor",
        beatTimesSec=bts,
        downbeatBeatIndices=downbeats,
        notes=notes,
        populisMotifAnchors={9: 1},
        barLocalKeys={1: (0, "minor"), 5: (0, "minor"), 9: (0, "minor")},
    )
    songDna = SongDNAProfile(
        pieceId="synthetic_s10",
        dominantStyle="chopin",
        isHybridStyle=False,
        songDnaU64=123456,
        songDnaHex="000000000001e240",
        chromaticTolerance=0.62,
        dissonanceProtectionBars=[5],
        barDna=[
            BarDNAResult(
                measureNumber=m,
                dominantStyle="chopin",
                eraGroup="romantic",
                localConfidence=0.80,
                recursiveConfidence=0.82,
                meanInternalNorm=0.25,
                protectChromaticHarmony=(m == 5),
                barDnaU64=123456,
            )
            for m in (1, 5, 9)
        ],
    )
    eigenCtx = {
        "paired_swap_candidates": [
            {"note_index": 5, "measure": 9, "inst": "piano_rh", "from_pitch": 70, "to_pitch": 69, "swap_kind": "semitone", "onset_sec": b9, "surplus_db": 7.5, "deficit_db": -8.2, "coherence_delta": 0.30},
        ],
        "spurious_note_candidates": [
            {"note_index": 4, "measure": 5, "inst": "piano_rh", "midi": 70, "onset_sec": b5, "velocity": 48, "deficit_db": -8.0, "h1_support": 0.03},
            {"note_index": 6, "measure": 9, "inst": "piano_rh", "midi": 90, "onset_sec": b9 + beatSec, "velocity": 40, "deficit_db": -12.5, "h1_support": 0.012},
        ],
        "missing_note_candidates": [],
    }
    return graph, songDna, eigenCtx


def _assertDnaBoundaryControls(graph: CandidateNoteGraph, preset, b9: float) -> None:
    emptyJ, emptyM = judgeAnomaliesWithDnaAndPopulis(graph, {}, None)
    assert emptyJ == [] and emptyM == []
    oobCtx = {
        "spurious_note_candidates": [
            {"note_index": 999, "measure": 9, "inst": "piano_rh", "midi": 90, "onset_sec": b9, "velocity": 35, "deficit_db": -14.0, "h1_support": 0.01},
        ]
    }
    oobJ, _ = judgeAnomaliesWithDnaAndPopulis(graph, oobCtx, None)
    sameG, oobSw, oobGh = applyDnaHarmonicPruning(graph, preset, oobJ, oobCtx)
    assert sameG is graph and oobSw == 0 and oobGh == 0


def test_s10_f29_dna_harmonic_judge_and_triple_pruning() -> None:
    """FX138.1: Exercise real rubato beatTimesSec/downbeatBeatIndices, assert graph immutability, & boundary inputs."""
    preset = loadPreset("solo_piano")
    graph, songDna, eigenCtx = _buildRubatoDnaGraph()
    origSnapshot = [(n.instrumentId, n.midiPitch, n.onsetSec, n.offsetSec, n.source) for n in graph.notes]
    b5, b9 = graph.beatTimesSec[16], graph.beatTimesSec[32]

    judgments, motifComps = judgeAnomaliesWithDnaAndPopulis(graph, eigenCtx, songDna, flaggedMeasures=[9])
    byKey = {(j.anomalyType, j.noteIndex): j for j in judgments}
    assert (
        byKey[("paired_swap", 5)].verdict == "confirm_swap"
        and byKey[("paired_swap", 5)].anchorSupportsAction is True
        and byKey[("spurious_note", 4)].verdict == "protect_chromatic"
        and byKey[("spurious_note", 6)].verdict == "confirm_delete"
    ), f"Unexpected DNA judgments: {byKey}"
    assert len(motifComps) == 1 and motifComps[0]["anchor_bar"] == 1
    assert 69 in motifComps[0]["anchor_pitches_missing_in_reprise"]

    pruned, swN, ghN = applyDnaHarmonicPruning(graph, preset, judgments, eigenCtx)
    assert pruned is not graph and swN == 1 and ghN == 1
    assert len(graph.notes) == 10
    assert [(n.instrumentId, n.midiPitch, n.onsetSec, n.offsetSec, n.source) for n in graph.notes] == origSnapshot

    bar5P = [n.midiPitch for n in pruned.notes if b5 - 0.1 <= n.onsetSec <= b5 + 2.5]
    bar9P = sorted(n.midiPitch for n in pruned.notes if b9 - 0.1 <= n.onsetSec <= b9 + 2.5)
    assert bar5P == [70] and bar9P == [57, 69, 72, 76], f"Unexpected pruned pitches: bar5={bar5P}, bar9={bar9P}"
    _assertDnaBoundaryControls(graph, preset, b9)


def _assertPrintedPianoTimbralCeiling(live: np.ndarray, syn: np.ndarray, bts: list[float], preset, sr: int) -> None:
    softNotes = _makeBarChordNotes(["p", "p", "mf", "mf"], beatSec=0.5, beatsPerBar=4)
    softGraph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=8.0,
        tempoBpm=120.0,
        beatTimesSec=bts,
        beatTemposBpm=[120.0] * 16,
        beatPlaybackDynamics=["p"] * 8 + ["f"] * 8,
        notes=softNotes,
        globalControllerReport={"sudden_dynamic_breakpoints": [3]},
    )
    calSoft, _ = calibrateBeatDynamicsClosedLoopRms(softGraph, live, syn, preset, sampleRate=sr)
    mfRank = MUSESOUNDS_DYN_ORDER.index("mf")
    assert all(MUSESOUNDS_DYN_ORDER.index(d) <= mfRank for d in calSoft.beatPlaybackDynamics[:8]), (
        f"Printed 'p' Bar 1-2 violated timbral ceiling (> mf): {calSoft.beatPlaybackDynamics[:8]}"
    )


def test_s10_f25_closed_loop_bar_rms_calibration() -> None:
    """FX138.2: Populate real notes in every bar, verify Bar 3 breakpoint breaks dwell/smoothing lock, & verify p ceiling."""
    sr = 44100
    preset = loadPreset("solo_piano")
    t = np.arange(int(8.0 * sr), dtype=np.float64) / float(sr)
    baseWave = np.sin(2.0 * np.pi * 440.0 * t)
    live = (0.18 * baseWave).astype(np.float32)
    syn = np.empty_like(live)
    half = int(4.0 * sr)
    syn[:half] = (0.056 * baseWave[:half]).astype(np.float32)
    syn[half:] = (0.226 * baseWave[half:]).astype(np.float32)

    bts = [k * 0.5 for k in range(16)]
    realNotes = _makeBarChordNotes(["mf", "mf", "mf", "mf"], beatSec=0.5, beatsPerBar=4)
    assert len(realNotes) == 48

    baseKwargs = dict(
        presetName="solo_piano",
        durationSec=8.0,
        tempoBpm=120.0,
        beatTimesSec=bts,
        beatTemposBpm=[120.0] * 16,
        beatPlaybackDynamics=["mf"] * 8 + ["f"] * 8,
        notes=realNotes,
    )
    graphWithBp = CandidateNoteGraph(**baseKwargs, globalControllerReport={"sudden_dynamic_breakpoints": [3]})
    graphNoBp = CandidateNoteGraph(**baseKwargs, globalControllerReport={})

    calBp, repBp = calibrateBeatDynamicsClosedLoopRms(graphWithBp, live, syn, preset, sampleRate=sr)
    calNoBp, _ = calibrateBeatDynamicsClosedLoopRms(graphNoBp, live, syn, preset, sampleRate=sr)
    assert repBp.barRmsMaeDb >= 4.0 and repBp.dynamicLevelsChanged >= 8, f"Closed-loop RMS report unexpected: {repBp}"

    ranksBp = [MUSESOUNDS_DYN_ORDER.index(d) for d in calBp.beatPlaybackDynamics]
    ranksNoBp = [MUSESOUNDS_DYN_ORDER.index(d) for d in calNoBp.beatPlaybackDynamics]
    mfRank = MUSESOUNDS_DYN_ORDER.index("mf")
    assert ranksBp[0] == mfRank and all(abs(r - mfRank) <= 1 for r in ranksBp), (
        f"Closed-loop RMS violated CP4D-3 |hid - vis| <= 1 coherence law: {calBp.beatPlaybackDynamics}"
    )
    rB2, rB34 = float(np.mean(ranksBp[4:8])), float(np.mean(ranksBp[8:]))
    assert rB2 >= rB34 + 1.0, f"Quiet Bar 2 not boosted above loud Bar 3-4: {calBp.beatPlaybackDynamics}"

    dropWithBp = ranksBp[7] - ranksBp[8]
    dropNoBp = ranksNoBp[7] - ranksNoBp[8]
    assert dropWithBp >= 1 and ranksNoBp[8] > ranksBp[8] and dropWithBp > dropNoBp, (
        f"Expected sudden_dynamic_breakpoints=[3] to break dwell/smoothing lock at beat 8 vs no-breakpoint: "
        f"withBp={calBp.beatPlaybackDynamics[6:10]} (drop={dropWithBp}), "
        f"noBp={calNoBp.beatPlaybackDynamics[6:10]} (drop={dropNoBp})"
    )
    _assertPrintedPianoTimbralCeiling(live, syn, bts, preset, sr)
