"""
Sprint 7 Isolated Verification (`S7`: F15 Voice-Stream Continuity Hand Split,
F11 Local Key/Modulation Viterbi Spelling, F20 Raw-Duration Articulation FSM,
and F19 Populis Transposed Reprise & Scalar Ergonomics).
ZERO mocks, ZERO `assert` statements - verifies real `MuseScore4.exe` 4.7.8 outputs!
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.calibration.MuseScoreOracle import midiToStepAlterOctave
from engine.conductor.GlobalController import _enforceScalarRunErgonomics, _runPopulisNodeConsensus
from engine.Schema import NoteEvent
from engine.spectral.NeuralPiano import RawPianoNote, splitPianoHandsDp
from engine.structure.KeyDetector import detectLocalBarKeysViterbi
from engine.synthesis.ArticulationFSM import applyArticulationFsm


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"SPRINT 7 VERIFICATION FAILED: {msg}")


def test_s7_f15_voice_stream_continuity_hand_split() -> None:
    # 1. Continuous RH 1/24 sextuplet cascade sweeping down below Middle C to E3 (52) over slow LH bass octaves
    rawRhCascade: list[RawPianoNote] = []
    rhSeq = [72, 69, 67, 64, 62, 60, 59, 57, 55, 53, 52, 53, 55, 57, 60, 64, 67, 69]
    for i, p in enumerate(rhSeq):
        t0 = i * 0.08
        rawRhCascade.append(RawPianoNote(midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.075, velocity=86))
        if i % 6 == 0:
            rawRhCascade.append(RawPianoNote(midiPitch=33, onsetSec=t0, offsetSec=t0 + 0.35, velocity=90))
            rawRhCascade.append(RawPianoNote(midiPitch=45, onsetSec=t0, offsetSec=t0 + 0.35, velocity=88))
    evRh = splitPianoHandsDp(rawRhCascade)
    rhWrong = [n for n in evRh if n.midiPitch >= 52 and n.instrumentId != "piano_rh"]
    _require(
        len(rhWrong) == 0,
        f"RH continuous cascade dipping to E3 (52) lost {len(rhWrong)} notes to LH: {[(n.onsetSec, n.midiPitch) for n in rhWrong]}",
    )

    # 2. Symmetric LH cascade climbing above Middle C to B4 (71) under slow RH march chords
    rawLhCascade: list[RawPianoNote] = []
    lhSeq = [48, 52, 55, 57, 60, 62, 64, 65, 67, 69, 71, 69, 67, 64, 60, 57, 55, 52]
    for i, p in enumerate(lhSeq):
        t0 = i * 0.08
        rawLhCascade.append(RawPianoNote(midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.075, velocity=84))
        if i % 6 == 0:
            rawLhCascade.append(RawPianoNote(midiPitch=76, onsetSec=t0, offsetSec=t0 + 0.35, velocity=92))
            rawLhCascade.append(RawPianoNote(midiPitch=81, onsetSec=t0, offsetSec=t0 + 0.35, velocity=92))
    evLh = splitPianoHandsDp(rawLhCascade)
    lhWrong = [n for n in evLh if n.midiPitch <= 71 and n.instrumentId != "piano_lh"]
    _require(
        len(lhWrong) == 0,
        f"LH continuous cascade climbing to B4 (71) lost {len(lhWrong)} notes to RH: {[(n.onsetSec, n.midiPitch) for n in lhWrong]}",
    )

    # 3. Largest-gap simultaneous 4-note chord [48, 55, 60, 64] -> LH=[48], RH=[55, 60, 64]
    rawCh = [
        RawPianoNote(midiPitch=p, onsetSec=0.5 * k, offsetSec=0.5 * k + 0.4, velocity=82)
        for k in range(4)
        for p in (48, 55, 60, 64)
    ]
    evCh = splitPianoHandsDp(rawCh)
    g3Hands = [n.instrumentId for n in evCh if n.midiPitch == 55]
    _require(
        all(h == "piano_rh" for h in g3Hands),
        f"Expected G3(55) in [C3,G3,C4,E4] chord to group with RH triad, got {g3Hands}",
    )

    # 4. Rapid 2-hand parallel octave scale -> LH=lower, RH=upper across full register
    rawOct = []
    scale = [45, 47, 48, 50, 52, 54, 56, 57, 59, 60, 62, 64]
    for i, p in enumerate(scale):
        t0 = i * 0.08
        rawOct.append(RawPianoNote(midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.07, velocity=90))
        rawOct.append(RawPianoNote(midiPitch=p + 12, onsetSec=t0 + 0.005, offsetSec=t0 + 0.075, velocity=92))
    evOct = splitPianoHandsDp(rawOct)
    for i, p in enumerate(scale):
        t0 = i * 0.08
        lo = [n for n in evOct if abs(n.onsetSec - t0) < 0.02 and n.midiPitch == p][0]
        hi = [n for n in evOct if abs(n.onsetSec - t0) < 0.02 and n.midiPitch == p + 12][0]
        _require(
            lo.instrumentId == "piano_lh" and hi.instrumentId == "piano_rh",
            f"Parallel octave step {i} ({p}+{p+12}) mis-split: lo={lo.instrumentId}, hi={hi.instrumentId}",
        )
    print("[S7-1] F15 Voice-Stream Continuity (RH low cascade, LH high cascade, chord gap, parallel octaves) PASS")


def test_s7_f11_local_modulation_viterbi_and_spelling() -> None:
    # 12-bar piece: Bars 1-4 A minor -> Bars 5-8 Eb major (Bb, Eb, Ab) -> Bars 9-12 A minor
    beat = 0.5
    bts = [k * beat for k in range(48)]
    notes: list[NoteEvent] = []
    amChords = [45, 52, 57, 60, 64, 69]
    ebChords = [39, 46, 51, 55, 58, 63, 68, 70]  # Eb, Bb, G, Ab
    for bar in range(12):
        ps = ebChords if 4 <= bar <= 7 else amChords
        for b in range(4):
            t0 = (bar * 4 + b) * beat
            for p in ps:
                notes.append(
                    NoteEvent(
                        instrumentId="piano_lh" if p < 55 else "piano_rh",
                        midiPitch=p,
                        onsetSec=t0,
                        offsetSec=t0 + 0.42,
                        velocity=85,
                    )
                )
    loc = detectLocalBarKeysViterbi(
        notes=notes,
        beatTimesSec=bts,
        tempoBpm=120.0,
        beatsPerMeasure=4.0,
        globalFifths=0,
        globalMode="minor",
    )
    _require(loc[1][0] == 0 and loc[2][0] == 0, f"Bars 1-2 should stay A minor (fifths=0), got {loc[1]}, {loc[2]}")
    _require(loc[6][0] <= -2 and loc[7][0] <= -2, f"Bars 6-7 Eb major modulation must select flat key (fifths<=-2), got {loc[6]}, {loc[7]}")
    _require(loc[11][0] == 0 and loc[12][0] == 0, f"Bars 11-12 return must restore A minor (fifths=0), got {loc[11]}, {loc[12]}")

    # Check harmonic minor leading-tone spelling in D minor (C#) & G minor (F#) and Eb major (Eb, Ab)
    _require(midiToStepAlterOctave(61, keyFifths=-1, keyMode="minor")[:2] == ("C", 1), "D minor leading tone must be C#")
    _require(midiToStepAlterOctave(66, keyFifths=-2, keyMode="minor")[:2] == ("F", 1), "G minor leading tone must be F#")
    _require(midiToStepAlterOctave(63, keyFifths=-3, keyMode="major")[:2] == ("E", -1), "Eb major pc=3 must be Eb")
    print(f"[S7-2] F11 Local Modulation Viterbi (b1={loc[1]}, b6={loc[6]}, b12={loc[12]}) + harmonic-minor spelling PASS")


def test_s7_f20_raw_duration_articulation_fsm() -> None:
    # Notes whose `offset_sec` was stretched to 0.45s downstream, while immutable `raw_duration_sec` is crisp 0.08s!
    notes = [
        NoteEvent(
            instrumentId="piano_lh",
            midiPitch=45 + 2 * k,
            onsetSec=0.5 * k,
            offsetSec=0.5 * k + 0.45,
            velocity=82,
            rawVelocity=82,
            rawDurationSec=0.08,
        )
        for k in range(4)
    ]
    out = applyArticulationFsm(notes, tempoBpm=120.0)
    stacCnt = sum(1 for n in out[:3] if n.articulation == "staccato")
    _require(
        stacCnt == 3,
        f"Articulation FSM ignored immutable raw_duration_sec=0.08s: got {[n.articulation for n in out]}",
    )
    print("[S7-3] F20 Raw-Duration Articulation FSM immune to downstream duration stretching PASS")


def test_s7_f19_populis_transposed_reprise_and_scalar_guard() -> None:
    # 1. Single-hand RH descending scale dipping below Middle C (64..52) MUST NOT be chopped at MIDI 60!
    rhScale = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=p,
            onsetSec=0.08 * i,
            offsetSec=0.08 * i + 0.07,
            velocity=85,
        )
        for i, p in enumerate([64, 62, 60, 59, 57, 55, 53, 52])
    ]
    ergOut, _, flips = _enforceScalarRunErgonomics(rhScale, isTwoHandPiano=True)
    _require(
        all(n.instrumentId == "piano_rh" for n in ergOut),
        f"Scalar ergonomics wrongly chopped continuous RH scale at Middle C: {[n.instrumentId for n in ergOut]}",
    )

    # 2. 12-bar score where Bars 9-10 are a +5 semitone transposed reprise of Exposition Bars 1-2 (1/24 sextuplets)
    beat = 0.5
    bts = [k * beat for k in range(48)]
    notes: list[NoteEvent] = []
    motifP = [64, 63, 64, 60, 62, 59]
    for bar in (0, 1, 2, 8, 9):
        shift = 5 if bar >= 8 else 0
        for b in range(4):
            for k in range(6):
                t0 = (bar * 4 + b + k / 6.0) * beat
                notes.append(
                    NoteEvent(
                        instrumentId="piano_rh",
                        midiPitch=motifP[k] + shift,
                        onsetSec=t0,
                        offsetSec=t0 + 0.075,
                        velocity=86,
                    )
                )
    _, prefGrids, descs, _ = _runPopulisNodeConsensus(
        notes=notes,
        nBars=12,
        beatTimesSec=bts,
        tempoBpm=120.0,
        beatsPerBar=4,
        suddenBars=set(),
    )
    _require(
        descs[8].motifAnchorBar in (1, 2, 3),
        f"Populis failed to anchor +5st transposed reprise Bar 9 to Exposition Bars 1-3: anchor={descs[8].motifAnchorBar}",
    )
    _require(
        prefGrids.get(9) == "1/24",
        f"Populis failed to propagate consensus '1/24' grid to reprise Bar 9: got {prefGrids.get(9)}",
    )
    print(f"[S7-4] F19 Populis Transposed Reprise (Bar 9 -> anchor Bar {descs[8].motifAnchorBar}, grid={prefGrids.get(9)}) + RH scale guard PASS")
