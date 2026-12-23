"""
Sprint 7 Isolated Unit Verification (`S7`: F15 Voice-Stream Continuity Hand Split,
F11 Local Key/Modulation Viterbi Spelling, F20 Raw-Duration Articulation FSM,
and F19 Populis Transposed Reprise & Scalar Ergonomics).
"""
from __future__ import annotations

from engine.calibration.MuseScoreOracle import midiToStepAlterOctave
from engine.conductor.PopulisConsensus import _enforceScalarRunErgonomics, _runPopulisNodeConsensus
from engine.Schema import NoteEvent
from engine.spectral.NeuralPiano import RawPianoNote, splitPianoHandsDp
from engine.structure.KeyDetector import detectLocalBarKeysViterbi
from engine.synthesis.ArticulationFSM import applyArticulationFsm


def _assertParallelOctaveSplit(scale: list[int]) -> None:
    rawOct: list[RawPianoNote] = []
    for i, p in enumerate(scale):
        t0 = i * 0.08
        rawOct.append(RawPianoNote(midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.07, velocity=90))
        rawOct.append(RawPianoNote(midiPitch=p + 12, onsetSec=t0 + 0.005, offsetSec=t0 + 0.075, velocity=92))
    evOct = splitPianoHandsDp(rawOct)
    assert len(evOct) == len(rawOct), f"Parallel octaves note count mismatch: {len(evOct)} != {len(rawOct)}"
    for i, p in enumerate(scale):
        t0 = i * 0.08
        loList = [n for n in evOct if abs(n.onsetSec - t0) < 0.02 and n.midiPitch == p]
        hiList = [n for n in evOct if abs(n.onsetSec - t0) < 0.02 and n.midiPitch == p + 12]
        assert len(loList) == 1 and len(hiList) == 1, f"Missing/dup octave pair at step {i}: lo={loList}, hi={hiList}"
        assert loList[0].instrumentId == "piano_lh" and hiList[0].instrumentId == "piano_rh", (
            f"Parallel octave step {i} ({p}+{p + 12}) mis-split: lo={loList[0].instrumentId}, hi={hiList[0].instrumentId}"
        )


def _assertCascadeHandSplit(
    seq: list[int],
    companionPitches: tuple[int, int],
    seqHand: str,
    compHand: str,
    isSeqPitch,
) -> None:
    raw: list[RawPianoNote] = []
    for i, p in enumerate(seq):
        t0 = i * 0.08
        raw.append(RawPianoNote(midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.075, velocity=86))
        if i % 6 == 0:
            for cp in companionPitches:
                raw.append(RawPianoNote(midiPitch=cp, onsetSec=t0, offsetSec=t0 + 0.35, velocity=90))
    ev = splitPianoHandsDp(raw)
    assert len(ev) == len(raw), f"Cascade note loss ({seqHand}): {len(ev)} != {len(raw)}"
    assert all(n.instrumentId == seqHand for n in ev if isSeqPitch(n.midiPitch)), f"{seqHand} cascade leaked"
    assert all(n.instrumentId == compHand for n in ev if not isSeqPitch(n.midiPitch)), f"{compHand} companion collapsed"


def test_s7_f15_voice_stream_continuity_hand_split() -> None:
    """FX137.1: Verify BOTH hands (anti single-hand collapse) across RH cascade, LH cascade, chord gap, & octaves."""
    # 1. RH sextuplet cascade sweeping to E3(52) over slow LH bass octaves (33, 45)
    _assertCascadeHandSplit(
        [72, 69, 67, 64, 62, 60, 59, 57, 55, 53, 52, 53, 55, 57, 60, 64, 67, 69],
        (33, 45), "piano_rh", "piano_lh", lambda p: p >= 52,
    )
    # 2. Symmetric LH cascade climbing to B4(71) under slow RH march chords (76, 81)
    _assertCascadeHandSplit(
        [48, 52, 55, 57, 60, 62, 64, 65, 67, 69, 71, 69, 67, 64, 60, 57, 55, 52],
        (76, 81), "piano_lh", "piano_rh", lambda p: p <= 71,
    )
    # 3. Largest-gap simultaneous 4-note chord [48, 55, 60, 64] -> LH=[48], RH=[55, 60, 64]
    rawCh = [
        RawPianoNote(midiPitch=p, onsetSec=0.5 * k, offsetSec=0.5 * k + 0.4, velocity=82)
        for k in range(4)
        for p in (48, 55, 60, 64)
    ]
    evCh = splitPianoHandsDp(rawCh)
    assert len(evCh) == len(rawCh), f"Chord split note loss: {len(evCh)} != {len(rawCh)}"
    assert all(n.instrumentId == "piano_lh" for n in evCh if n.midiPitch == 48), "Bass C3(48) collapsed into RH"
    assert all(n.instrumentId == "piano_rh" for n in evCh if n.midiPitch in (55, 60, 64)), (
        f"Expected [G3,C4,E4] in RH, got {[(n.midiPitch, n.instrumentId) for n in evCh if n.midiPitch >= 55]}"
    )
    # 4. Rapid 2-hand parallel octave scale
    _assertParallelOctaveSplit([45, 47, 48, 50, 52, 54, 56, 57, 59, 60, 62, 64])


def test_s7_f11_local_modulation_viterbi_and_spelling() -> None:
    """FX137.1: Verify all 12/12 bars (fifths + mode) across A minor -> Eb major -> A minor and full octave spelling."""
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
    assert len(loc) == 12, f"Expected 12 bar keys, got {len(loc)}"
    expectedLoc = {
        b: ((-3, "major") if 5 <= b <= 8 else (0, "minor"))
        for b in range(1, 13)
    }
    assert loc == expectedLoc, f"12-bar local modulation mismatch: got {loc}, expected {expectedLoc}"

    # Full (step, alter, octave) verification including octave boundary
    spellingCases = [
        (61, -1, "minor", ("C", 1, 4)),
        (66, -2, "minor", ("F", 1, 4)),
        (63, -3, "major", ("E", -1, 4)),
        (60, 0, "major", ("C", 0, 4)),
        (71, 0, "major", ("B", 0, 4)),
    ]
    for midi, fifths, mode, expected in spellingCases:
        got = midiToStepAlterOctave(midi, keyFifths=fifths, keyMode=mode)
        assert got == expected, f"Spelling mismatch for midi={midi} ({fifths},{mode}): got {got}, expected {expected}"


def test_s7_f20_raw_duration_articulation_fsm() -> None:
    """FX137.2: Assert all 4 notes (including out[3]) under rawDurationSec=0.08 AND control rawDurationSec=None."""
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
    arts = [n.articulation for n in out]
    assert arts[:3] == ["staccato", "staccato", "staccato"], f"Expected staccato for rawDurationSec=0.08, got {arts}"
    assert out[3].articulation == "staccato", f"Final short note out[3] expected staccato, got {out[3].articulation}"
    assert all(abs((n.rawDurationSec or 0.0) - 0.08) < 1e-6 for n in out), "rawDurationSec mutated"

    # Control: identical offsetSec=+0.45s with rawDurationSec=None -> defaults to 0.45s -> legato + none
    ctrlNotes = [
        NoteEvent(
            instrumentId="piano_lh",
            midiPitch=45 + 2 * k,
            onsetSec=0.5 * k,
            offsetSec=0.5 * k + 0.45,
            velocity=82,
            rawVelocity=82,
            rawDurationSec=None,
        )
        for k in range(4)
    ]
    outCtrl = applyArticulationFsm(ctrlNotes, tempoBpm=120.0)
    ctrlArts = [n.articulation for n in outCtrl]
    assert ctrlArts == ["legato", "legato", "legato", "none"], (
        f"rawDurationSec=None control (0.45s sustained) expected legato/none, got {ctrlArts}"
    )


def _buildFull12BarRepriseNotes(beat: float) -> list[NoteEvent]:
    """Populate ALL 12 bars: Bars 1-3 & 9-10 (+5st reprise) are 1/24 sextuplets; Bars 4-8 & 11-12 are 1/16 chords."""
    notes: list[NoteEvent] = []
    motifP = [64, 63, 64, 60, 62, 59]
    for bar in range(12):
        if bar in (0, 1, 2, 8, 9):
            shift = 5 if bar >= 8 else 0
            for b in range(4):
                for k in range(6):
                    t0 = (bar * 4 + b + k / 6.0) * beat
                    notes.append(
                        NoteEvent(instrumentId="piano_rh", midiPitch=motifP[k] + shift, onsetSec=t0, offsetSec=t0 + 0.075, velocity=86)
                    )
        else:
            # Contrasting sparse quarter-note chord distractor bars (zero empty bars!)
            root = 48 + (bar % 5) * 2
            for b in range(4):
                t0 = (bar * 4 + b) * beat
                for off in (0, 4, 7):
                    notes.append(
                        NoteEvent(instrumentId="piano_lh", midiPitch=root + off, onsetSec=t0, offsetSec=t0 + 0.42, velocity=76)
                    )
    return notes


def _assertScalarRunGuardAndFlipRepair() -> None:
    rhScale = [
        NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=0.08 * i, offsetSec=0.08 * i + 0.07, velocity=85)
        for i, p in enumerate([64, 62, 60, 59, 57, 55, 53, 52])
    ]
    ergOut, _, flips = _enforceScalarRunErgonomics(rhScale, isTwoHandPiano=True)
    assert flips == 0, f"Clean RH scale should need 0 flips, got {flips}"
    assert all(n.instrumentId == "piano_rh" for n in ergOut), (
        f"Scalar ergonomics wrongly chopped continuous RH scale: {[n.instrumentId for n in ergOut]}"
    )

    glitchedScale = [
        n.model_copy(update={"instrumentId": "piano_lh"}) if idx == 3 else n for idx, n in enumerate(rhScale)
    ]
    ergRepaired, _, flipsPos = _enforceScalarRunErgonomics(glitchedScale, isTwoHandPiano=True)
    assert flipsPos == 1, f"Expected 1 isolated hand-flip repair, got {flipsPos}"
    assert all(n.instrumentId == "piano_rh" for n in ergRepaired), (
        f"Isolated LH flip was not repaired to piano_rh: {[n.instrumentId for n in ergRepaired]}"
    )


def test_s7_f19_populis_transposed_reprise_and_scalar_guard() -> None:
    """FX137.2: Assert flips==0 clean + flips>=1 positive repair, populate all 12 bars, & verify Bar 9 & Bar 10."""
    _assertScalarRunGuardAndFlipRepair()

    # Full 12-bar score (zero empty bars!) with +5st transposed reprise at Bars 9-10
    beat = 0.5
    bts = [k * beat for k in range(49)]
    notes = _buildFull12BarRepriseNotes(beat)
    _, prefGrids, descs, _ = _runPopulisNodeConsensus(
        notes=notes, nBars=12, beatTimesSec=bts, tempoBpm=120.0, beatsPerBar=4, suddenBars=set(),
    )
    assert all(d.noteCount > 0 for d in descs), f"Empty distractor bars detected: {[d.noteCount for d in descs]}"
    assert descs[8].motifAnchorBar in (1, 2, 3), f"Bar 9 failed to anchor to Bars 1-3: {descs[8].motifAnchorBar}"
    assert descs[9].motifAnchorBar in (1, 2, 3), f"Bar 10 failed to anchor to Bars 1-3: {descs[9].motifAnchorBar}"
    assert prefGrids.get(9) == "1/24" and prefGrids.get(10) == "1/24", (
        f"Expected 1/24 consensus propagated to Bars 9 & 10, got Bar9={prefGrids.get(9)}, Bar10={prefGrids.get(10)}"
    )
    assert all(prefGrids.get(m) != "1/24" for m in range(4, 9)), (
        f"Distractor chord bars 4-8 falsely polluted with 1/24: { {m: prefGrids.get(m) for m in range(4, 9)} }"
    )
