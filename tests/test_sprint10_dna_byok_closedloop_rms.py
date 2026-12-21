"""
Sprint 10 Isolated Verification (`S10`: F29 DNA Harmonic Judge + Contextual Voice-Leading Spelling,
and F25 1-Pass Closed-Loop Bar RMS Calibration against REAL MuseScore 4.7.8 dry renders).
ZERO mocks, ZERO `assert` statements!
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.calibration.MuseScoreOracle import midiToStepAlterOctave
from engine.conductor.GlobalController import (
    _MUSESOUNDS_DYN_ORDER,
    calibrateBeatDynamicsClosedLoopRms,
)
from engine.Config import loadPreset
from engine.dna.DNABridge import (
    applyDnaHarmonicPruning,
    judgeAnomaliesWithDnaAndPopulis,
)
from engine.dna.DNASolver import BarDNAResult, SongDNAProfile
from engine.Schema import CandidateNoteGraph, NoteEvent


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"SPRINT 10 VERIFICATION FAILED: {msg}")


def test_s10_f11_f29_contextual_voice_leading_spelling() -> None:
    # A minor (fifths=0, mode="minor"):
    # Descending E -> Eb -> D must spell Eb ("E", -1); ascending D -> D# -> E must spell D# ("D", 1)
    stEb, alEb, _ = midiToStepAlterOctave(63, keyFifths=0, keyMode="minor", melodicDir=-1)
    stDs, alDs, _ = midiToStepAlterOctave(63, keyFifths=0, keyMode="minor", melodicDir=1)
    _require((stEb, alEb) == ("E", -1), f"Descending Eb failed: {(stEb, alEb)}")
    _require((stDs, alDs) == ("D", 1), f"Ascending D# failed: {(stDs, alDs)}")

    # Descending B -> Bb -> A vs ascending A -> A# -> B
    stBb, alBb, _ = midiToStepAlterOctave(70, keyFifths=0, keyMode="minor", melodicDir=-1)
    stAs, alAs, _ = midiToStepAlterOctave(70, keyFifths=0, keyMode="minor", melodicDir=1)
    _require((stBb, alBb) == ("B", -1), f"Descending Bb failed: {(stBb, alBb)}")
    _require((stAs, alAs) == ("A", 1), f"Ascending A# failed: {(stAs, alAs)}")

    # Harmonic-minor leading tone G# in A minor & C# in D minor MUST stay sharp even when melodic_dir=-1!
    stGs, alGs, _ = midiToStepAlterOctave(68, keyFifths=0, keyMode="minor", melodicDir=-1)
    stCs, alCs, _ = midiToStepAlterOctave(61, keyFifths=-1, keyMode="minor", melodicDir=-1)
    _require((stGs, alGs) == ("G", 1), f"A minor leading tone G# corrupted: {(stGs, alGs)}")
    _require((stCs, alCs) == ("C", 1), f"D minor leading tone C# corrupted: {(stCs, alCs)}")

    # 1-sharp (E minor / G major) default PC 10 must be Bb (not A#) when melodic_dir=0
    st1s, al1s, _ = midiToStepAlterOctave(70, keyFifths=1, keyMode="minor", melodicDir=0)
    _require((st1s, al1s) == ("B", -1), f"1-sharp default PC10 failed: {(st1s, al1s)}")

    # Key-signature F# in D major (+2 sharps) MUST NEVER flip to Gb even when descending!
    stFs, alFs, _ = midiToStepAlterOctave(66, keyFifths=2, keyMode="major", melodicDir=-1)
    _require((stFs, alFs) == ("F", 1), f"D major key-sig F# corrupted: {(stFs, alFs)}")
    print("[S10-1] F11/F29 Contextual Voice-Leading & Harmonic-Minor Spelling PASS")


def test_s10_f29_dna_harmonic_judge_and_triple_pruning() -> None:
    preset = loadPreset("solo_piano")
    # Build 9-bar graph (120 BPM => 2.0s/bar): Bar 1 = A minor exposition (A4, C5, E5, A3);
    # Bar 5 = DNA-protected chromatic bar; Bar 9 = Reprise anchored to Bar 1 (`populis_motif_anchors={9: 1}`)
    # with one wrong semitone note (Bb4=70 instead of A4=69) and one vacuum ghost (F#6=90)
    notes = [
        # Bar 1 (0..2s)
        NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=0.0, offsetSec=0.5, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.5, offsetSec=1.0, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=1.0, offsetSec=1.5, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=0.0, offsetSec=1.5, velocity=80, rawVelocity=80, confidence=0.95),
        # Bar 5 (8..10s) - intentional chromatic dissonance (Bb4=70)
        NoteEvent(instrumentId="piano_rh", midiPitch=70, onsetSec=8.0, offsetSec=8.5, velocity=48, rawVelocity=48, confidence=0.74),
        # Bar 9 (16..18s) - Reprise of Bar 1 with wrong semitone 70->69 (idx 5) + vacuum ghost 90 (idx 6)
        NoteEvent(instrumentId="piano_rh", midiPitch=70, onsetSec=16.0, offsetSec=16.5, velocity=56, rawVelocity=56, confidence=0.76),
        NoteEvent(instrumentId="piano_rh", midiPitch=90, onsetSec=16.5, offsetSec=16.8, velocity=40, rawVelocity=40, confidence=0.42),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=16.5, offsetSec=17.0, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=17.0, offsetSec=17.5, velocity=84, rawVelocity=84, confidence=0.95),
        NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=16.0, offsetSec=17.5, velocity=80, rawVelocity=80, confidence=0.95),
    ]
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=18.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        keyFifths=0,
        keyMode="minor",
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
            {"note_index": 5, "measure": 9, "inst": "piano_rh", "from_pitch": 70, "to_pitch": 69, "swap_kind": "semitone", "onset_sec": 16.0, "surplus_db": 7.5, "deficit_db": -8.2, "coherence_delta": 0.30},
        ],
        "spurious_note_candidates": [
            {"note_index": 4, "measure": 5, "inst": "piano_rh", "midi": 70, "onset_sec": 8.0, "velocity": 48, "deficit_db": -8.0, "h1_support": 0.03},
            {"note_index": 6, "measure": 9, "inst": "piano_rh", "midi": 90, "onset_sec": 16.5, "velocity": 40, "deficit_db": -12.5, "h1_support": 0.012},
        ],
        "missing_note_candidates": [],
    }
    judgments, motifComps = judgeAnomaliesWithDnaAndPopulis(graph, eigenCtx, songDna, flaggedMeasures=[9])
    byKey = {(j.anomalyType, j.noteIndex): j for j in judgments}
    _require(byKey[("paired_swap", 5)].verdict == "confirm_swap" and byKey[("paired_swap", 5)].anchorSupportsAction, f"Swap judgment failed: {byKey[('paired_swap', 5)]}")
    _require(byKey[("spurious_note", 4)].verdict == "protect_chromatic", f"Bar 5 chromatic protection failed: {byKey[('spurious_note', 4)]}")
    _require(byKey[("spurious_note", 6)].verdict == "confirm_delete", f"Bar 9 ghost delete judgment failed: {byKey[('spurious_note', 6)]}")
    _require(len(motifComps) == 1 and motifComps[0]["anchor_bar"] == 1 and 69 in motifComps[0]["anchor_pitches_missing_in_reprise"], f"Motif comparison failed: {motifComps}")

    pruned, swN, ghN = applyDnaHarmonicPruning(graph, preset, judgments, eigenCtx)
    _require(swN == 1 and ghN == 1, f"Expected 1 swap + 1 ghost pruned, got swaps={swN}, ghosts={ghN}")
    bar5P = [n.midiPitch for n in pruned.notes if 7.9 <= n.onsetSec <= 9.9]
    bar9P = sorted(n.midiPitch for n in pruned.notes if 15.9 <= n.onsetSec <= 17.9)
    _require(bar5P == [70], f"DNA-protected Bar 5 chromatic note was altered: {bar5P}")
    _require(bar9P == [57, 69, 72, 76], f"Bar 9 reprise not repaired cleanly: {bar9P}")
    print("[S10-2] F29 DNA Harmonic Judge + Populis Anchor + Triple-Judge Pruning PASS (swaps=1, ghosts=1, Bar5 protected)")


def test_s10_f25_closed_loop_bar_rms_calibration() -> None:
    sr = 44100
    preset = loadPreset("solo_piano")
    # 4 bars at 120 BPM = 16 beats (0.5s/beat, 8.0s total).
    # Live audio has uniform -18 dBFS across all 4 bars.
    # Pass-1 syn has Bar 1-2 rendered -10 dB too quiet ("mf") and Bar 3-4 rendered +2 dB too loud ("f").
    t = np.arange(int(8.0 * sr), dtype=np.float64) / float(sr)
    baseWave = np.sin(2.0 * np.pi * 440.0 * t)
    live = (0.18 * baseWave).astype(np.float32)
    syn = np.empty_like(live)
    half = int(4.0 * sr)
    syn[:half] = (0.056 * baseWave[:half]).astype(np.float32)  # -10.1 dB below live
    syn[half:] = (0.226 * baseWave[half:]).astype(np.float32)  # +2.0 dB above live

    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=8.0,
        tempoBpm=120.0,
        beatTemposBpm=[120.0] * 16,
        beatPlaybackDynamics=["mf"] * 8 + ["f"] * 8,
        globalControllerReport={"sudden_tempo_breakpoints": [8], "sudden_dynamic_breakpoints": [3]},
    )
    calG, rep = calibrateBeatDynamicsClosedLoopRms(graph, live, syn, preset, sampleRate=sr)
    _require(rep.barRmsMaeDb >= 4.0 and rep.dynamicLevelsChanged >= 8, f"Closed-loop RMS report unexpected: {rep}")
    rB12 = float(np.mean([_MUSESOUNDS_DYN_ORDER.index(d) for d in calG.beatPlaybackDynamics[:8]]))
    rB34 = float(np.mean([_MUSESOUNDS_DYN_ORDER.index(d) for d in calG.beatPlaybackDynamics[8:]]))
    _require(rB12 >= rB34 + 1.0, f"Closed-loop RMS failed to boost quiet Bar1-2 above loud Bar3-4: {calG.beatPlaybackDynamics}")
    print(f"[S10-4] F25 Closed-Loop Bar RMS Calibration PASS: pre_MAE={rep.barRmsMaeDb:.2f}dB, shift={rep.headroomShiftDb:+.2f}dB, dyn_changed={rep.dynamicLevelsChanged}, Bar1-2_rank={rB12:.1f} > Bar3-4_rank={rB34:.1f}")
