from __future__ import annotations

import math

import numpy as np
import pytest

from engine.Schema import NoteEvent
from engine.structure.KeyDetector import (
    _buildBarChromaAndBass,
    _scorePitchClassProfile,
    detectKey,
    detectKeyFromNotes,
    detectLocalBarKeysViterbi,
)
from tests.conftest import SR, synthesizeHarmonicTone


def _makeBarChordNotes(
    barChords: list[list[int]],
    beatSec: float = 0.5,
    beatsPerBar: int = 4,
) -> tuple[list[NoteEvent], list[float]]:
    """Build deterministic piano notes (LH bass + RH chord) and beatTimesSec for a bar sequence."""
    notes: list[NoteEvent] = []
    nBars = len(barChords)
    bts = [k * beatSec for k in range(nBars * beatsPerBar)]
    for barIdx, pitches in enumerate(barChords):
        for b in range(beatsPerBar):
            t0 = (barIdx * beatsPerBar + b) * beatSec
            for p in pitches:
                notes.append(
                    NoteEvent(
                        instrumentId="piano_lh" if p < 55 else "piano_rh",
                        midiPitch=p,
                        onsetSec=round(t0, 4),
                        offsetSec=round(t0 + beatSec * 0.85, 4),
                        velocity=84,
                        rawVelocity=84,
                        rawDurationSec=beatSec * 0.85,
                    )
                )
    return notes, bts


def test_fx51_relative_and_parallel_major_modulation_and_tacet_stability() -> None:
    """FX51.1: Detect Relative Major (Am->C, 8 bars) & Parallel Major (Am->A, 6 bars) via Circle-of-Fifths Viterbi."""
    amBar = [45, 52, 57, 60, 64, 69]  # A minor (A, E, C)
    cMajBar = [48, 55, 60, 64, 67, 72]  # C major (C, G, E)
    aMajBar = [45, 52, 57, 61, 64, 69]  # A major (A, E, C#)

    # 1) Relative Major: 4 bars Am -> 8 bars C major -> 4 bars Am (with globalKeyPrior=0.38 as in PipelineFrontend)
    relBars = [amBar] * 4 + [cMajBar] * 8 + [amBar] * 4
    notesRel, btsRel = _makeBarChordNotes(relBars)
    locRel = detectLocalBarKeysViterbi(
        notesRel,
        btsRel,
        tempoBpm=120.0,
        beatsPerMeasure=4.0,
        globalFifths=0,
        globalMode="minor",
        switchPenalty=0.72,
        globalKeyPrior=0.38,
    )
    cMajorHits = sum(1 for m in range(5, 13) if locRel[m] == (0, "major"))
    assert cMajorHits >= 6, f"Relative Major C major (8 bars) blocked: got {cMajorHits}/8 ({[locRel[m] for m in range(5, 13)]})"
    assert locRel[1] == (0, "minor") and locRel[16] == (0, "minor")

    # 2) Parallel Major: 4 bars Am -> 6 bars A major -> 4 bars Am (with globalKeyPrior=0.38)
    parBars = [amBar] * 4 + [aMajBar] * 6 + [amBar] * 4
    notesPar, btsPar = _makeBarChordNotes(parBars)
    locPar = detectLocalBarKeysViterbi(
        notesPar,
        btsPar,
        tempoBpm=120.0,
        beatsPerMeasure=4.0,
        globalFifths=0,
        globalMode="minor",
        switchPenalty=0.72,
        globalKeyPrior=0.38,
    )
    aMajorHits = sum(1 for m in range(5, 11) if locPar[m] == (3, "major"))
    assert aMajorHits >= 4, f"Parallel Major A major (6 bars) blocked: got {aMajorHits}/6 ({[locPar[m] for m in range(5, 11)]})"

    # 3) Tacet stability: 6 empty bars inside an Eb major modulation must NOT snap back to global A minor!
    ebBar = [39, 46, 51, 55, 58, 63]
    tacetBars = [amBar] * 4 + [ebBar] * 4 + [[]] * 6 + [ebBar] * 4
    notesTac, btsTac = _makeBarChordNotes(tacetBars)
    locTac = detectLocalBarKeysViterbi(
        notesTac,
        btsTac,
        tempoBpm=120.0,
        beatsPerMeasure=4.0,
        globalFifths=0,
        globalMode="minor",
        switchPenalty=0.72,
        globalKeyPrior=0.38,
    )
    assert all(locTac[m][0] <= -2 for m in range(9, 15)), (
        f"Silent tacet bars snapped back to global A minor: {[locTac[m] for m in range(9, 15)]}"
    )


def test_fx51_confidence_margin_symmetry_and_raised_leading_tone() -> None:
    """FX51.2: 50/50 ambiguous tie gives confidence < 0.5 (not 1.0), remove 2.25x minor bias, use leading-tone pc+11."""
    # 1) 50/50 ambiguous mix of C major and G major with equal bass -> confidence must be LOW (< 0.5, NOT 1.0!)
    cMajProf = np.array([1, 0, 0.4, 0, 0.8, 0.5, 0, 0.9, 0, 0.4, 0, 0.4], dtype=np.float64)
    gMajProf = np.roll(cMajProf, 7)
    tieProf = 0.5 * cMajProf + 0.5 * gMajProf
    tieBass = np.zeros(12, dtype=np.float64)
    tieBass[0] = 0.5
    tieBass[7] = 0.5
    _, _, _, confTie = _scorePitchClassProfile(tieProf, bassProfile=tieBass, cadencePcs=[0, 7])
    assert confTie < 0.5, f"Ambiguous 50/50 C/G tie saturated confidence to {confTie:.4f}"

    # 2) Clear unambiguous C major profile must retain healthy confidence (> 0.5)
    cBass = np.zeros(12, dtype=np.float64)
    cBass[0] = 1.0
    tonic, mode, fifths, confClear = _scorePitchClassProfile(cMajProf, bassProfile=cBass, cadencePcs=[0])
    assert (tonic, mode, fifths) == ("C", "major", 0) and confClear > 0.5

    # 3) Symmetry check: identical-strength pure major triad vs pure minor triad must have symmetric major/minor bias
    pureCMaj = np.zeros(12, dtype=np.float64)
    pureCMaj[[0, 4, 7]] = [1.0, 1.0, 1.0]
    pureCMin = np.zeros(12, dtype=np.float64)
    pureCMin[[0, 3, 7]] = [1.0, 1.0, 1.0]
    _, modeMaj, _, confMaj = _scorePitchClassProfile(pureCMaj, bassProfile=cBass, cadencePcs=[0])
    _, modeMin, _, confMin = _scorePitchClassProfile(pureCMin, bassProfile=cBass, cadencePcs=[0])
    assert modeMaj == "major" and modeMin == "minor"
    # Before fix, 2.25x asymmetric minor clipping gave minor a huge extra confidence boost over major
    assert abs(confMin - confMaj) < 0.15, f"Asymmetric minor bias: confMaj={confMaj:.4f}, confMin={confMin:.4f}"

    # 4) Raised leading tone (pc+11 = G# for A minor) must boost A harmonic minor over C major on ambiguous A/C pool
    ambigAC = np.zeros(12, dtype=np.float64)
    ambigAC[[0, 4, 7, 9, 2, 5]] = [1.0, 1.0, 0.5, 1.0, 0.5, 0.4]
    ambigAC[8] = 0.75  # G# = (9 + 11) % 12 raised leading tone of A harmonic minor!
    tonicHm, modeHm, fifthsHm, _ = _scorePitchClassProfile(ambigAC)
    assert (tonicHm, modeHm, fifthsHm) == ("A", "minor", 0), (
        f"Raised leading tone G# failed to confirm A harmonic minor: got {(tonicHm, modeHm, fifthsHm)}"
    )


def test_fx51_enharmonic_extreme_keys_plus_minus_6_and_7() -> None:
    """FX51.3: All 6 enharmonic +-6/+-7 keys (Gb, Cb, C#, D#m, A#m, Abm) map to true globalIdx (NOT 0 = C major!)."""
    extremeCases = [
        # (globalFifths, globalMode, tonicPc, thirdOffset)
        (-6, "major", 6, 4),   # Gb major (pc=6)
        (-7, "major", 11, 4),  # Cb major (pc=11)
        (7, "major", 1, 4),    # C# major (pc=1)
        (6, "minor", 3, 3),    # D# minor (pc=3)
        (7, "minor", 10, 3),   # A# minor (pc=10)
        (-7, "minor", 8, 3),   # Ab minor (pc=8)
    ]
    for gFifths, gMode, tonicPc, thirdOff in extremeCases:
        # 2-bar ambiguous triad with strong globalKeyPrior -> MUST lock to the true enharmonic key, NEVER C major (0)!
        triad = [36 + tonicPc, 48 + tonicPc, 60 + tonicPc, 60 + ((tonicPc + thirdOff) % 12), 60 + ((tonicPc + 7) % 12)]
        notes, bts = _makeBarChordNotes([triad, triad])
        loc = detectLocalBarKeysViterbi(
            notes,
            bts,
            tempoBpm=120.0,
            beatsPerMeasure=4.0,
            globalFifths=gFifths,
            globalMode=gMode,  # type: ignore[arg-type]
            switchPenalty=0.72,
            globalKeyPrior=0.35,
        )
        assert loc[1] == (gFifths, gMode), (
            f"Enharmonic key ({gFifths}, {gMode}) hijacked to {loc[1]} instead of preserving true key!"
        )


def test_fx52_detect_key_from_notes_filters_red_notes_and_prevents_cadence_hijack() -> None:
    """FX52.1: Filter isAdvisoryRedNote & pitch<0; prevent 18s/ghost-note cadencePcs hijack."""
    # Clear A minor piece lasting 120s, ending on sustained A2 (45) + A3 (57) + C4 (60) + E4 (64)
    # Inject an earlier dominant pedal E1 (28) at t=117.5s (2.5s before end) AND Track-B red notes in F# major!
    notes: list[NoteEvent] = []
    for k in range(236):
        t0 = k * 0.5
        for p in (45, 52, 57, 60, 64):
            notes.append(
                NoteEvent(
                    instrumentId="piano_lh" if p < 55 else "piano_rh",
                    midiPitch=p,
                    onsetSec=t0,
                    offsetSec=t0 + 0.45,
                    velocity=84,
                )
            )
    # Brief low E1 (28) passing bass 2.5s before end (must NOT hijack cadencePcs!)
    notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=28, onsetSec=117.4, offsetSec=117.46, velocity=60))
    # Final sustained A minor chord at t=118.5..120.0s
    for p in (45, 57, 60, 64):
        notes.append(NoteEvent(instrumentId="piano_lh" if p < 55 else "piano_rh", midiPitch=p, onsetSec=118.5, offsetSec=120.0, velocity=96))

    # Flood with Track-B advisory red notes in F# major (must be 100% ignored!)
    for k in range(300):
        for p in (42, 46, 49, 54, 58, 61):
            notes.append(
                NoteEvent(
                    instrumentId="piano_rh",
                    midiPitch=p,
                    onsetSec=k * 0.3,
                    offsetSec=k * 0.3 + 0.5,
                    velocity=110,
                    source="advisory_red_imputation",
                    isAdvisoryRedNote=True,
                )
            )

    tonic, mode, fifths, conf = detectKeyFromNotes(notes)
    assert (tonic, mode, fifths) == ("A", "minor", 0) and conf > 0.4

    # Cadence hijack test: ambiguous C-major / A-minor note pool with a 30ms ghost C1 (24) at t=117.5s
    # followed by a strong sustained final A minor cadence (A2+C4+E4) at t=119.0..120.0s!
    ambigNotes: list[NoteEvent] = []
    for k in range(10):
        t0 = k * 10.0
        for p in (48, 60, 64, 67):  # C major
            ambigNotes.append(NoteEvent(instrumentId="piano_lh" if p < 55 else "piano_rh", midiPitch=p, onsetSec=t0, offsetSec=t0 + 1.0, velocity=80))
        for p in (45, 57, 60, 64):  # A minor
            ambigNotes.append(NoteEvent(instrumentId="piano_lh" if p < 55 else "piano_rh", midiPitch=p, onsetSec=t0 + 2.0, offsetSec=t0 + 3.0, velocity=80))
    # Tiny 30ms ghost C1 (24) 2.5s before end (inside old 3.0s window, lowest pitch!)
    ambigNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=24, onsetSec=117.5, offsetSec=117.53, velocity=40))
    # True sustained final cadence on A2 (45) + A3 (57) + C4 (60) + E4 (64)
    for p in (45, 57, 60, 64):
        ambigNotes.append(NoteEvent(instrumentId="piano_lh" if p < 55 else "piano_rh", midiPitch=p, onsetSec=118.8, offsetSec=120.0, velocity=100))
    tCad, mCad, fCad, _ = detectKeyFromNotes(ambigNotes)
    assert (tCad, mCad, fCad) == ("A", "minor", 0), f"30ms ghost C1 hijacked final cadence: got {(tCad, mCad, fCad)}"

    # Verify negative bassProfile guard in _scorePitchClassProfile
    cProf = np.array([1.0, 0, 0.3, 0, 0.8, 0.4, 0, 0.9, 0, 0.3, 0, 0.3], dtype=np.float64)
    negBass = np.array([0.5, -9.0, 0, 0, 0, 0, 0, 0.2, 0, 0, 0, 0], dtype=np.float64)
    tNeg, mNeg, fNeg, cNeg = _scorePitchClassProfile(cProf, bassProfile=negBass)
    assert (tNeg, mNeg, fNeg) == ("C", "major", 0) and math.isfinite(cNeg)


def test_fx52_detect_key_audio_energy_weighted_no_hiss_poison_and_guards() -> None:
    """FX52.2: Audio detectKey ignores -75 dBFS hiss tail (no norm=np.inf poison), handles stereo/NaN/sr<=0/silence."""
    # 2s C major progression followed by 8s of -75 dBFS random hiss (80% of file is quiet hiss!)
    rng = np.random.default_rng(42)
    chords = [(48, 52, 55, 60), (53, 57, 60, 65), (55, 59, 62, 67), (48, 52, 55, 60)]
    music = np.concatenate(
        [sum(synthesizeHarmonicTone(p, 0.5, sr=SR, amplitude=0.14) for p in ch) for ch in chords]
    ).astype(np.float32)
    hiss = (rng.standard_normal(SR * 8) * (10.0 ** (-75.0 / 20.0))).astype(np.float32)
    audioWithHiss = np.concatenate([music, hiss])

    tonic, mode, fifths, conf = detectKey(audioWithHiss, SR)
    assert (tonic, mode, fifths) == ("C", "major", 0) and conf > 0.4, (
        f"Hiss tail poisoned detectKey (norm=inf bug): got {(tonic, mode, fifths, conf)}"
    )

    # Invalid sr<=0 / hopLength<=0 must fail loud with ValueError (checked before stereo)
    with pytest.raises(ValueError):
        detectKey(music, 0)
    with pytest.raises(ValueError):
        detectKey(music, SR, hopLength=0)

    # Stereo 2D both (N, 2) and (2, N) must succeed cleanly
    stereoNx2 = np.column_stack([music, music * 0.8])
    stereo2xN = np.vstack([music, music * 0.8])
    assert detectKey(stereoNx2, SR)[:3] == ("C", "major", 0)
    assert detectKey(stereo2xN, SR)[:3] == ("C", "major", 0)

    # NaN contamination must not produce NaN or break key detection
    nanMusic = music.copy()
    nanMusic[100] = np.nan
    nanMusic[200] = np.inf
    tN, mN, fN, cN = detectKey(nanMusic, SR)
    assert (tN, mN, fN) == ("C", "major", 0) and math.isfinite(cN)

    # Silence returns C major conf=0.0
    assert detectKey(np.zeros(SR * 3, dtype=np.float32), SR) == ("C", "major", 0, 0.0)


def test_fx52_build_bar_chroma_guards_n0_overflow_red_notes_and_no_last_bar_corrupt() -> None:
    """FX52.3: _buildBarChromaAndBass guards nBars==0, +inf, red notes, and never dumps future bars into last bar."""
    # 1) nBars == 0 must return empty (0, 12) arrays without IndexError
    c0, b0 = _buildBarChromaAndBass([], [], False, 120.0, 0.5, 4.0, nBars=0)
    assert c0.shape == (0, 12) and b0.shape == (0, 12)

    # 2) Notes past bar 4 (in bars 5..8, F# major) must NOT be clamped onto Bar 4 (C major)!
    bts4 = [k * 0.5 for k in range(16)]  # 4 bars (0..8s)
    notes: list[NoteEvent] = []
    for bar in range(4):
        for b in range(4):
            t0 = (bar * 4 + b) * 0.5
            for p in (48, 55, 60, 64, 67):  # C major
                notes.append(NoteEvent(instrumentId="piano_lh" if p < 55 else "piano_rh", midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.4, velocity=84))
    # Future bars 5..8 in F# major (beyond bts4!)
    for bar in range(4, 8):
        for b in range(4):
            t0 = (bar * 4 + b) * 0.5
            for p in (42, 49, 54, 58, 61):  # F# major
                notes.append(NoteEvent(instrumentId="piano_lh" if p < 55 else "piano_rh", midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.4, velocity=100))
    # Also inject a Track-B advisory red note in Bar 1 (F#)
    notes.append(
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=66,
            onsetSec=0.25,
            offsetSec=0.75,
            velocity=120,
            source="advisory_red_imputation",
            isAdvisoryRedNote=True,
        )
    )

    barChroma, _ = _buildBarChromaAndBass(notes, bts4, True, 120.0, 0.5, 4.0, nBars=4)
    # Bar 1 (idx 0) must have zero F# (pc=6) from the red note!
    assert barChroma[0, 6] == 0.0, f"Advisory red note leaked into barChroma: {barChroma[0, 6]}"
    # Bar 4 (idx 3) must remain C major (pc=0,4,7 > 0; pc=6,10,1 == 0 — NOT corrupted by bars 5..8!)
    assert barChroma[3, 6] == 0.0 and barChroma[3, 0] > 0.0, (
        f"Future bars 5..8 corrupted final bar 4 chroma: F#={barChroma[3, 6]}, C={barChroma[3, 0]}"
    )

    # 3) No lazy `import math` inside _buildBarChromaAndBass source
    import inspect
    src = inspect.getsource(_buildBarChromaAndBass)
    assert "import math" not in src
