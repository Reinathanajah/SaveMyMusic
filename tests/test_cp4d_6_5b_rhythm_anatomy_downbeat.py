"""Wave CP4D-6.5B RED->GREEN multi-regime unit tests: Voronoi triplet/dotted-16th, compact sextuplet, fast-RH guard & downbeat protection."""
from __future__ import annotations

from engine.conductor.ChordSlotHelpers import _collapseClustersToChords
from engine.conductor.GridGateRules import _detectClearTripletBeats
from engine.conductor.GridViterbiDP import selectOptimalBeatGridsDp
from engine.Schema import NoteEvent
from engine.spectral.HandAnatomyCosts import _handPartitionCost


def _n(inst: str, pitch: int, onset: float, offset: float, vel: int = 80) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=offset,
        velocity=vel,
        rawVelocity=vel,
        rawDurationSec=max(0.01, offset - onset),
        confidence=0.95,
    )


def test_p65_05_voronoi_2attack_dotted16th_vs_swing_and_shifted_3attack_triplet() -> None:
    # 1. False 3:2 rejections: B45b3-like [0.0, 0.26], B47b2-like [0.05, 0.693] isolated, B49b3-like [0.0, 0.613], B49b4-like [0.0, 0.574]
    attacksFalse = [
        [0.0],
        [0.0, 0.26],
        [0.052, 0.693],
        [0.0, 0.613],
        [0.0, 0.574],
    ]
    flagsFalse = _detectClearTripletBeats(attacksFalse)
    assert flagsFalse == [False, False, False, False, False], f"False 3:2 triggered: {flagsFalse}"

    # 2. Textbook swing [0.0, 0.667] MUST still pass as clear triplet
    flagsSwing = _detectClearTripletBeats([[0.0], [0.0, 0.667], [0.0]])
    assert flagsSwing[1] is True, f"Textbook swing [0.0, 0.667] rejected: {flagsSwing}"

    # 3. Early-downbeat shifted 3-attack triplet (B50b4-like [2.969, 3.267, 3.567] at 120 BPM => spb=0.5s) MUST select 1/12
    bts = [i * 0.5 for i in range(6)]
    notes = [
        _n("piano_lh", 51, 0.0, 0.45),
        _n("piano_lh", 48, 0.5, 0.95),
        _n("piano_lh", 51, 1.0, 1.45),
        _n("piano_lh", 53, 2.969 * 0.5, 2.969 * 0.5 + 0.10),
        _n("piano_lh", 54, 3.267 * 0.5, 3.267 * 0.5 + 0.10),
        _n("piano_lh", 55, 3.567 * 0.5, 3.567 * 0.5 + 0.10),
        _n("piano_lh", 56, 2.0, 2.45),
    ]
    grids = selectOptimalBeatGridsDp(notes, tempoBpm=120.0, totalBeats=5, beatTimesSec=bts)
    assert grids[3] == "1/12", f"Shifted 3-attack triplet missed 1/12: {grids}"

    # 4. Straight 3-of-4 16th [0.0, 0.25, 0.50] MUST stay 1/16 (never false 1/12!)
    notes16 = [
        _n("piano_lh", 48, 0.0, 0.10),
        _n("piano_lh", 50, 0.125, 0.22),
        _n("piano_lh", 52, 0.25, 0.35),
        _n("piano_lh", 55, 0.50, 0.95),
    ]
    grids16 = selectOptimalBeatGridsDp(notes16, tempoBpm=120.0, totalBeats=2, beatTimesSec=bts[:3])
    assert grids16[0] == "1/16", f"3-of-4 16th corrupted to {grids16[0]}"


def test_p65_06_isolated_compact_4note_sextuplet_cell_locks_1_24_without_breaking_16ths() -> None:
    bts = [i * 0.5 for i in range(6)]
    # Isolated B65b3-like 4-note sextuplet cell [0.001, 0.181, 0.318, 0.454] flanked by rest beats!
    notesSext = [
        _n("piano_rh", 77, (2.001) * 0.5, (2.001) * 0.5 + 0.06, 55),
        _n("piano_rh", 74, (2.181) * 0.5, (2.181) * 0.5 + 0.06, 55),
        _n("piano_rh", 76, (2.318) * 0.5, (2.318) * 0.5 + 0.06, 59),
        _n("piano_rh", 68, (2.454) * 0.5, (2.454) * 0.5 + 0.06, 59),
    ]
    gridsSext = selectOptimalBeatGridsDp(notesSext, tempoBpm=120.0, totalBeats=4, beatTimesSec=bts[:5])
    assert gridsSext[2] == "1/24", f"Isolated compact 4-note sextuplet fell back to {gridsSext[2]}"

    # Straight 4x16th [0.0, 0.25, 0.50, 0.75] flanked by rests MUST stay 1/16!
    notes16 = [
        _n("piano_rh", 77, (2.00) * 0.5, (2.00) * 0.5 + 0.09, 70),
        _n("piano_rh", 74, (2.25) * 0.5, (2.25) * 0.5 + 0.09, 70),
        _n("piano_rh", 76, (2.50) * 0.5, (2.50) * 0.5 + 0.09, 70),
        _n("piano_rh", 68, (2.75) * 0.5, (2.75) * 0.5 + 0.09, 70),
    ]
    grids16 = selectOptimalBeatGridsDp(notes16, tempoBpm=120.0, totalBeats=4, beatTimesSec=bts[:5])
    assert grids16[2] == "1/16", f"Straight 4x16th corrupted to {grids16[2]}"


def test_p65_07_fast_rh_stream_guard_returns_tenor_to_lh_and_preserves_octaves_and_sixths() -> None:
    # 1. B37 Beat 2: RH streaming at prevRh=64, LH jumped from B1/B2 (prevLh=41) up to G3 (55) + RH F4 (65)
    cSplit = _handPartitionCost(
        [55], [65], prevLh=41.0, prevRh=64.0, dtLh=0.48, dtRh=0.08,
        rhStreaming=True, rhDominantFast=True,
    )
    cAbsorb = _handPartitionCost(
        [], [55, 65], prevLh=41.0, prevRh=64.0, dtLh=0.48, dtRh=0.08,
        rhStreaming=True, rhDominantFast=True,
    )
    assert cSplit < cAbsorb, f"Fast RH stream swallowed LH G3(55): split={cSplit:.2f} vs absorb={cAbsorb:.2f}"

    # 2. Pure RH octave etude (Op. 25 No. 10, span == 12, [60, 72]): MUST NOT be penalized against keeping octave in RH
    cOctRh = _handPartitionCost(
        [], [60, 72], prevLh=36.0, prevRh=68.0, dtLh=0.50, dtRh=0.08,
        rhStreaming=True, rhDominantFast=True,
    )
    cOctSplit = _handPartitionCost(
        [60], [72], prevLh=36.0, prevRh=68.0, dtLh=0.50, dtRh=0.08,
        rhStreaming=True, rhDominantFast=True,
    )
    assert cOctRh < cOctSplit, f"Pure RH octave wrongly split: rh={cOctRh:.2f} vs split={cOctSplit:.2f}"

    # 3. RH 6ths in upper register [64, 73] (p0 > 61) with active LH bass: MUST stay intact in RH
    cSixthRh = _handPartitionCost(
        [40], [64, 73], prevLh=40.0, prevRh=68.0, dtLh=0.50, dtRh=0.08,
        rhStreaming=True, rhDominantFast=True,
    )
    assert cSixthRh < 10.0


def test_p65_08_downbeat_protected_from_previous_beat_tail_spill() -> None:
    # B76-like scenario at 120 BPM (spb=0.5s): Beat 1 (divs 24..48) has 1/24 sextuplet;
    # tail note B5 (83) at b=1.86 (0.93s) quantizes onto beat 2 downbeat div=48,
    # colliding with true beat 2 downbeat climax E7 (100, vel=109) at b=2.001 (1.0005s).
    bts = [i * 0.5 for i in range(5)]
    beatGrids = ["1/24", "1/24", "1/16", "1/16"]
    nPrevPrev = _n("piano_rh", 92, 0.85, 0.91, 82)
    nTail = _n("piano_rh", 83, 0.93, 0.98, 80)
    nDownbeat = _n("piano_rh", 100, 1.001, 1.05, 109)
    clusters = [
        [(0.85, 0.91, nPrevPrev, 40, 44, "1/24")],
        [(0.93, 0.98, nTail, 48, 52, "1/24")],
        [(1.001, 1.05, nDownbeat, 48, 54, "1/16")],
    ]
    chords = _collapseClustersToChords(clusters, measureDivs=96, beatGrids=beatGrids, bts=bts, tempoBpm=120.0, spbFallback=0.5)
    e7Starts = [s for s, _e, _g, ns in chords if any(n.midiPitch == 100 for n in ns)]
    b5Starts = [s for s, _e, _g, ns in chords if any(n.midiPitch == 83 for n in ns)]
    assert e7Starts == [48], f"True downbeat E7 was shoved off div 48: {chords}"
    assert b5Starts and b5Starts[0] < 48, f"Spilled tail B5 was not pulled back into beat 1: {chords}"

    # Anticipated barline note after a rest MUST NOT be yanked into the empty previous beat
    nRestBefore = _n("piano_rh", 76, 0.94, 1.00, 70)
    nAfter = _n("piano_rh", 68, 1.005, 1.06, 80)
    chordsAnt = _collapseClustersToChords(
        [[(0.0, 0.1, _n("piano_rh", 60, 0.0, 0.1), 0, 6, "1/16")], [(0.94, 1.00, nRestBefore, 48, 54, "1/16")], [(1.005, 1.06, nAfter, 48, 54, "1/16")]],
        measureDivs=96, beatGrids=["1/16", "1/16", "1/16", "1/16"], bts=bts, tempoBpm=120.0, spbFallback=0.5,
    )
    p76Starts = [s for s, _e, _g, ns in chordsAnt if any(n.midiPitch == 76 for n in ns)]
    assert len(p76Starts) >= 1 and all(s >= 48 for s in p76Starts)

    # Half-beat relBeat==12 sextuplet note followed by beat rest extends to 12-div 8th (0 tuplet rest!)
    from engine.conductor.VoiceSlotFillHelpers import _applyGouldBeatUnitStaccatoPass
    from engine.Schema import QuantizedSlot
    sextCell = [
        (QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=77, startDiv=48, endDiv=52, gridName="1/24"), 1.00),
        (QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=74, startDiv=52, endDiv=56, gridName="1/24"), 1.08),
        (QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=76, startDiv=56, endDiv=60, gridName="1/24"), 1.16),
        (QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=68, startDiv=60, endDiv=64, gridName="1/24", articulation="staccato"), 1.24),
    ]
    filled = _applyGouldBeatUnitStaccatoPass(sextCell, measureDivs=96, maxTotalDivs=96)
    assert filled[-1][0].endDiv == 72, f"Half-beat sextuplet note left 8-div tuplet rest: {filled[-1][0]}"
