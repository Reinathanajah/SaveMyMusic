"""FX127 Red-to-Green unit tests for engine/conductor/PopulisConsensus.py (Audit #58)."""
from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from engine.conductor.PopulisConsensus import (
    PopulisBarDescriptor,
    _clearBarStaccatoGlitches,
    _clusterNotesForErgonomics,
    _computeBarThematicFeatures,
    _enforceScalarRunErgonomics,
    _findMotifAnchor,
    _inferGridFromDensity,
    _runPopulisNodeConsensus,
)
from engine.coupled.ScoreMotifGraph import buildScoreMotifGraph
from engine.Schema import NoteEvent


def _n(
    pitch: int,
    onset: float,
    dur: float = 0.12,
    inst: str = "piano_rh",
    vel: int = 84,
    art: str = "none",
    red: bool = False,
) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=onset + dur,
        velocity=vel,
        articulation=art,
        source="advisory_red_imputation" if red else "nmf",
        isAdvisoryRedNote=red,
    )


# ---------------------------------------------------------------------------
# FX127.1: Octave split, non-octave rejection, 1-hand bravura, overlap, flips
# ---------------------------------------------------------------------------


def test_fx127_1_rejects_maj7_min9_and_non_parallel_intervals() -> None:
    """F-01: Major 7th (11), Minor 9th (13), and non-parallel intervals must NOT be split as octaves."""
    # 4 Major 7th dyads (diff=11) moving stepwise
    maj7 = []
    for k, lo in enumerate([48, 50, 52, 53]):
        t = k * 0.10
        maj7.append(_n(lo, t, 0.08, inst="piano_rh"))
        maj7.append(_n(lo + 11, t, 0.08, inst="piano_rh"))
    outMaj7, octMaj7, _ = _enforceScalarRunErgonomics(maj7, isTwoHandPiano=True)
    assert octMaj7 == 0
    assert all(n.instrumentId == "piano_rh" for n in outMaj7)

    # 4 Minor 9th dyads (diff=13)
    min9 = []
    for k, lo in enumerate([48, 50, 52, 53]):
        t = k * 0.10
        min9.append(_n(lo, t, 0.08, inst="piano_rh"))
        min9.append(_n(lo + 13, t, 0.08, inst="piano_rh"))
    outMin9, octMin9, _ = _enforceScalarRunErgonomics(min9, isTwoHandPiano=True)
    assert octMin9 == 0
    assert all(n.instrumentId == "piano_rh" for n in outMin9)

    # Non-parallel: upper moves +1,+1,+1 while lower jumps 24->12->24->12
    nonPar = [
        _n(48, 0.00, 0.08, inst="piano_rh"), _n(72, 0.00, 0.08, inst="piano_rh"),  # diff=24
        _n(61, 0.10, 0.08, inst="piano_rh"), _n(73, 0.10, 0.08, inst="piano_rh"),  # diff=12
        _n(50, 0.20, 0.08, inst="piano_rh"), _n(74, 0.20, 0.08, inst="piano_rh"),  # diff=24
        _n(63, 0.30, 0.08, inst="piano_rh"), _n(75, 0.30, 0.08, inst="piano_rh"),  # diff=12
    ]
    _, octNonPar, _ = _enforceScalarRunErgonomics(nonPar, isTwoHandPiano=True)
    assert octNonPar == 0


def test_fx127_1_preserves_single_hand_bravura_octaves_and_splits_two_octave_without_overlap() -> None:
    """F-01 + H-01: 1-hand RH octaves (C5+C6) must stay RH; 2-octave runs split cleanly without overlap."""
    # Single-hand RH bravura octaves (all piano_rh, 1 octave)
    bravuraRh = []
    for k, lo in enumerate([72, 74, 76, 77]):
        t = k * 0.10
        bravuraRh.append(_n(lo, t, 0.08, inst="piano_rh"))
        bravuraRh.append(_n(lo + 12, t, 0.08, inst="piano_rh"))
    outRh, octRh, _ = _enforceScalarRunErgonomics(bravuraRh, isTwoHandPiano=True)
    assert octRh == 0
    assert all(n.instrumentId == "piano_rh" for n in outRh)

    # Genuine two-octave parallel run (24 st -> physically impossible for 1 hand) with fast local IOI (0.04s)
    # Followed by slower IOIs (0.16s) so median IOI > fast local IOI -> must NOT overlap next onset!
    times = [0.00, 0.04, 0.20, 0.36]
    twoOct = []
    for k, (t, lo) in enumerate(zip(times, [48, 50, 52, 53])):
        twoOct.append(_n(lo, t, 0.025, inst="piano_rh"))
        twoOct.append(_n(lo + 24, t + 0.010, 0.025, inst="piano_rh"))
    outTwo, octTwo, _ = _enforceScalarRunErgonomics(twoOct, isTwoHandPiano=True)
    assert octTwo == 4
    lhNotes = sorted([n for n in outTwo if n.instrumentId == "piano_lh"], key=lambda n: n.onsetSec)
    rhNotes = sorted([n for n in outTwo if n.instrumentId == "piano_rh"], key=lambda n: n.onsetSec)
    assert len(lhNotes) == 4 and len(rhNotes) == 4
    assert lhNotes[0].offsetSec <= lhNotes[1].onsetSec
    assert rhNotes[0].offsetSec <= rhNotes[1].onsetSec

    # Non-piano two-staff IDs (harp_lh/harp_rh) must NEVER be rewritten to piano_lh/piano_rh
    harpRun = []
    for k, lo in enumerate([48, 50, 52, 53]):
        t = k * 0.10
        harpRun.append(_n(lo, t, 0.08, inst="harp_rh"))
        harpRun.append(_n(lo + 24, t, 0.08, inst="harp_rh"))
    outHarp, octHarp, _ = _enforceScalarRunErgonomics(harpRun, isTwoHandPiano=True)
    assert octHarp == 4
    assert {n.instrumentId for n in outHarp} == {"harp_lh", "harp_rh"}


def test_fx127_1_preserves_alternating_hand_scale_no_cascade() -> None:
    """F-05: Alternating-hand scale [RH, LH, RH, LH, RH, LH] must NOT collapse to [RH, RH, RH, RH, RH, LH]."""
    pitches = [60, 62, 64, 65, 67, 69, 71, 72]
    altScale = [
        _n(p, k * 0.08, 0.06, inst="piano_rh" if (k % 2 == 0) else "piano_lh")
        for k, p in enumerate(pitches)
    ]
    out, _, flips = _enforceScalarRunErgonomics(altScale, isTwoHandPiano=True)
    assert flips == 0
    gotInsts = [n.instrumentId for n in sorted(out, key=lambda n: n.onsetSec)]
    expected = ["piano_rh" if (k % 2 == 0) else "piano_lh" for k in range(len(pitches))]
    assert gotInsts == expected


# ---------------------------------------------------------------------------
# FX127.2: Grid inference, texture over-merging, motif anchor, chord staccato
# ---------------------------------------------------------------------------


def test_fx127_2_binary_bars_with_rest_not_misclassified_as_tuplets() -> None:
    """F-02: 1/16 bar with 1 beat rest (12 notes/4 beats) must stay 1/16; 1/32 with 1 beat rest stays 1/32."""
    # 3 beats of pure 1/16 notes (dt=0.125s at 120 BPM) + 1 beat rest = 12 attacks / 4 beats = 3.0
    bar16WithRest = [_n(60 + (k % 7), k * 0.125, 0.10) for k in range(12)]
    _, _, _, grid16, _ = _computeBarThematicFeatures(bar16WithRest, beatsPerBar=4, tempoBpm=120.0)
    assert grid16 == "1/16"

    # 3 beats of pure 1/32 notes (dt=0.0625s at 120 BPM) + 1 beat rest = 24 attacks / 4 beats = 6.0
    bar32WithRest = [_n(60 + (k % 12), k * 0.0625, 0.05) for k in range(24)]
    _, _, _, grid32, _ = _computeBarThematicFeatures(bar32WithRest, beatsPerBar=4, tempoBpm=120.0)
    assert grid32 == "1/32"

    # True 1/12 triplet bar (dt=0.5/3 = 0.1667s) -> "1/12"
    bar12 = [_n(60 + (k % 5), k * (0.5 / 3.0), 0.12) for k in range(12)]
    _, _, _, grid12, _ = _computeBarThematicFeatures(bar12, beatsPerBar=4, tempoBpm=120.0)
    assert grid12 == "1/12"

    # Legacy 1-arg signature still works for UrtextTrackBuilder
    assert _inferGridFromDensity(6.0) == "1/24"
    assert _inferGridFromDensity(4.0) == "1/16"


def test_fx127_2_no_positive_octant_over_merging_and_static_chord_slope_zero() -> None:
    """F-03 + F-06: Distinct rhythmic textures must NOT chain together; static repeated chords have zero slope."""
    # Bar 1: 1/16 chords (C major), Bar 2: 1/12 triplet run (F# major), Bar 3: 1/24 sextuplet run (C# major),
    # Bar 4: 1/32 scale (G major). All 4 have different grids & textures -> MUST NOT merge into 1 chain!
    notes: list[NoteEvent] = []
    # Bar 1 (0..2s): 1/16 3-note chords
    for k in range(16):
        t = k * 0.125
        for p in (60, 64, 67):
            notes.append(_n(p, t, 0.09))
    # Bar 2 (2..4s): 1/12 triplets
    for k in range(12):
        t = 2.0 + k * (0.5 / 3.0)
        notes.append(_n(66 + (k % 5), t, 0.12))
    # Bar 3 (4..6s): 1/24 sextuplets
    for k in range(24):
        t = 4.0 + k * (0.5 / 6.0)
        notes.append(_n(61 + (k % 7), t, 0.06))
    # Bar 4 (6..8s): 1/32 scale
    for k in range(32):
        t = 6.0 + k * 0.0625
        notes.append(_n(67 + (k % 8), t, 0.04))

    bts = [k * 0.5 for k in range(16)]
    _, prefGrids, descs, _ = _runPopulisNodeConsensus(
        notes=notes, nBars=4, beatTimesSec=bts, tempoBpm=120.0, beatsPerBar=4, suddenBars=set(),
    )
    chainIds = [d.chainId for d in descs]
    assert len(set(chainIds)) == 4, f"Distinct rhythmic bars over-merged into chains {chainIds}"
    assert [d.dominantGrid for d in descs] == ["1/16", "1/12", "1/24", "1/32"]
    assert prefGrids == {}

    # F-06: Static repeated chord [C4, E4, G4] has slope component == 0.5 (slopeNorm == 0.0), order-independent
    staticA = [
        _n(60, 0.0, 0.4), _n(64, 0.0, 0.4), _n(67, 0.0, 0.4),
        _n(67, 0.5, 0.4), _n(64, 0.5, 0.4), _n(60, 0.5, 0.4),
    ]
    _, _, texA, _, _ = _computeBarThematicFeatures(staticA, beatsPerBar=4, tempoBpm=120.0)
    assert abs(float(texA[3]) - 0.5) < 1e-6

    # F-03 Monte Carlo: random [0, 1]^4 texture pairs must have < 5% false-merge rate (was 50.7%)
    from engine.conductor.PopulisConsensus import _textureSimilarity

    rng = np.random.default_rng(42)
    a = rng.uniform(0.0, 1.0, size=(2000, 4))
    b = rng.uniform(0.0, 1.0, size=(2000, 4))
    overMergeRate = float(np.mean([_textureSimilarity(a[k], b[k]) >= 0.80 for k in range(2000)]))
    assert overMergeRate < 0.05, f"Positive-octant texture over-merge rate too high: {overMergeRate:.3f}"


def test_fx127_2_chord_staccato_atomic_and_presto_bar_preserved() -> None:
    """F-04: Simultaneous staccato chord is never split half-on/half-off; whole-bar Presto staccato survives."""
    # Chord [C5, E5, G5] at t=0.00 followed by note at t=0.10 (within 0.02..0.13s)
    chordNotes = [
        _n(72, 0.00, 0.06, vel=80, art="staccato"),
        _n(76, 0.00, 0.06, vel=80, art="staccato"),
        _n(79, 0.00, 0.06, vel=80, art="staccato"),
        _n(74, 0.10, 0.25, vel=80, art="legato"),
        _n(76, 0.40, 0.25, vel=80, art="legato"),
        _n(77, 0.80, 0.25, vel=80, art="legato"),
        _n(79, 1.20, 0.25, vel=80, art="legato"),
    ]
    work = [n.model_copy() for n in chordNotes]
    _clearBarStaccatoGlitches(list(range(len(work))), work)
    chordArts = {work[0].articulation, work[1].articulation, work[2].articulation}
    assert len(chordArts) == 1, f"Chord staccato split inconsistently: {chordArts}"

    # Whole-bar Presto staccato (8/8 rapid staccato attacks, vel=80) must NOT be wiped
    prestoBar = [_n(72 + (k % 5), k * 0.10, 0.05, vel=80, art="staccato") for k in range(8)]
    workP = [n.model_copy() for n in prestoBar]
    clearedP = _clearBarStaccatoGlitches(list(range(len(workP))), workP)
    assert clearedP == 0
    assert all(n.articulation == "staccato" for n in workP)


# ---------------------------------------------------------------------------
# FX127.3: Red-note isolation, edge-case guards, motifGraph KeyError, Literal
# ---------------------------------------------------------------------------


def test_fx127_3_red_notes_excluded_and_edge_guards() -> None:
    """H-03 + H-04 + M-03 + M-04: Red notes untouched; empty/NaN/bad-param/extra-bar motifGraph guarded."""
    # Red note inside a scalar run must not be mutated or break ergonomics
    scaleWithRed = [
        _n(60, 0.00, 0.08, inst="piano_rh"),
        _n(62, 0.08, 0.08, inst="piano_rh"),
        _n(64, 0.16, 0.08, inst="piano_lh"),  # isolated flip to repair
        _n(65, 0.24, 0.08, inst="piano_rh"),
        _n(67, 0.32, 0.08, inst="piano_rh"),
        _n(69, 0.40, 0.08, inst="piano_rh"),
        _n(88, 0.16, 0.08, inst="piano_lh", red=True),  # advisory red note at same onset!
    ]
    out, _, flips = _enforceScalarRunErgonomics(scaleWithRed, isTwoHandPiano=True)
    assert flips == 1
    redOut = [n for n in out if n.isAdvisoryRedNote]
    assert len(redOut) == 1 and redOut[0].instrumentId == "piano_lh" and redOut[0].midiPitch == 88

    # Red notes excluded from thematic bar features
    blackNotes = [_n(60, k * 0.5, 0.4) for k in range(4)]
    withReds = blackNotes + [_n(84, k * 0.08, 0.05, red=True) for k in range(20)]
    _, _, _, gWithRed, (cntWithRed, _, _) = _computeBarThematicFeatures(withReds, beatsPerBar=4)
    assert gWithRed == "1/16" and cntWithRed == 4

    # Empty clustering never crashes with IndexError
    assert _clusterNotesForErgonomics([]) == []

    # Invalid beatsPerBar / tempoBpm / nBars fail loud
    with pytest.raises(ValueError):
        _runPopulisNodeConsensus(blackNotes, nBars=1, beatTimesSec=[0.0, 0.5], tempoBpm=0.0, beatsPerBar=4, suddenBars=set())
    with pytest.raises(ValueError):
        _runPopulisNodeConsensus(blackNotes, nBars=1, beatTimesSec=[0.0, 0.5], tempoBpm=120.0, beatsPerBar=0, suddenBars=set())
    with pytest.raises(ValueError):
        _runPopulisNodeConsensus(blackNotes, nBars=-1, beatTimesSec=[0.0, 0.5], tempoBpm=120.0, beatsPerBar=4, suddenBars=set())

    # NaN onset fails loud
    badNan = _n(60, 0.0, 0.2).model_copy(update={"onsetSec": float("nan")})
    with pytest.raises(ValueError):
        _enforceScalarRunErgonomics([badNan], isTwoHandPiano=True)

    # Extra-bar external motifGraph never causes KeyError in _findMotifAnchor
    tenBarNotes = [_n(60 + (m % 4), m * 2.0, 0.4) for m in range(10)]
    bigGraph = buildScoreMotifGraph(tenBarNotes, nBars=10, beatTimesSec=[k * 0.5 for k in range(40)], tempoBpm=120.0, beatsPerBar=4)
    barVecs = {m: np.ones(16) / 4.0 for m in range(1, 5)}
    barChromas = {m: np.ones(12) / np.sqrt(12.0) for m in range(1, 5)}
    barTex = {m: np.array([0.5, 0.5, 0.5, 0.5]) for m in range(1, 5)}
    anch = _findMotifAnchor(2, barVecs, barChromas, barTex, motifGraph=bigGraph)
    assert anch is None or anch in barVecs

    # PopulisBarDescriptor locks dominantGrid Literal and numeric constraints
    with pytest.raises(ValidationError):
        PopulisBarDescriptor(measureNumber=1, chainId=0, dominantGrid="1/7")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        PopulisBarDescriptor(measureNumber=1, chainId=0, noteCount=-1)
    with pytest.raises(ValidationError):
        PopulisBarDescriptor(measureNumber=1, chainId=0, similarityToPrev=float("nan"))


def test_rf2b3_45_piano_concerto_strings_never_hijacked_by_octave_or_hand_flip() -> None:
    """[RF2B3-45] In a piano concerto, violin/cello parallel octaves and scale notes must NEVER become piano_rh/lh."""
    # (a) Piano active at t=0.0s; violin + cello play 4 parallel octaves at t=1.00..1.36s
    concertoOct = [
        _n(48, 0.00, 0.20, inst="piano_lh"),
        _n(60, 0.00, 0.20, inst="piano_rh"),
    ]
    for k, lo in enumerate([48, 50, 52, 53]):
        t = 1.00 + k * 0.12
        concertoOct.append(_n(lo, t, 0.09, inst="cello"))
        concertoOct.append(_n(lo + 24, t, 0.09, inst="violin"))
    outOct, octFixed, _ = _enforceScalarRunErgonomics(concertoOct, isTwoHandPiano=True)
    assert octFixed == 0
    stringNotes = [n for n in outOct if n.onsetSec >= 0.9]
    assert len(stringNotes) == 8
    assert sorted(n.instrumentId for n in stringNotes) == ["cello"] * 4 + ["violin"] * 4

    # (b) Violin note at t=0.30s inside a piano_rh scalar run (0.00..0.60s) must stay violin (flipsFixed == 0)
    concertoScale = [
        _n(60, 0.00, 0.08, inst="piano_rh"),
        _n(62, 0.10, 0.08, inst="piano_rh"),
        _n(64, 0.20, 0.08, inst="piano_rh"),
        _n(65, 0.30, 0.08, inst="violin"),
        _n(67, 0.40, 0.08, inst="piano_rh"),
        _n(69, 0.50, 0.08, inst="piano_rh"),
        _n(71, 0.60, 0.08, inst="piano_rh"),
    ]
    outScale, _, flipsFixed = _enforceScalarRunErgonomics(concertoScale, isTwoHandPiano=True)
    assert flipsFixed == 0
    vlnOut = [n for n in outScale if abs(n.onsetSec - 0.30) < 1e-6]
    assert len(vlnOut) == 1 and vlnOut[0].instrumentId == "violin"


def test_ghp12_populis_wider_sextuplet_density_band() -> None:
    """[GHP-12] PopulisConsensus._inferGridFromDensity preserves 1/24 across rubato [4.95..7.10] (fallback [5.0..7.0])."""
    assert _inferGridFromDensity(5.05, ioisSec=[0.5 / 5.05] * 10, tempoBpm=120.0) == "1/24"
    assert _inferGridFromDensity(7.05, ioisSec=[0.5 / 7.05] * 10, tempoBpm=120.0) == "1/24"
    assert _inferGridFromDensity(5.1) == "1/24"
    assert _inferGridFromDensity(6.95) == "1/24"

