from __future__ import annotations

import numpy as np

from engine.coupled.ScoreMotifGraph import (
    HUB_MAX_DF,
    _buildFactorOracleArrays,
    _isVerifiedOraclePeak,
    _mapOnsetsToMeasures,
    buildScoreMotifGraph,
    buildScoreMotifGraphFromArrays,
    encodeContourQ5Key,
    encodeExactQ4Key,
)
from engine.Schema import NoteEvent


def test_fx147_1a_prev_iois_stream_isolation_and_key_encoder_parity() -> None:
    """[FX147.1|FATAL] Isolate prevIois per stream & match encodeExactQ4Key/encodeContourQ5Key 100% with hub keys."""
    motif6 = [60, 62, 64, 65, 67, 65]
    iois5 = [0.25, 0.25, 0.50, 0.25, 0.25]
    notes: list[NoteEvent] = []
    # inst_0 ends late at t=100.0s (triggers negative jump aOn[s]-aOn[s-1] = -99.5s into inst_1 if unisolated!)
    notes.append(NoteEvent(instrumentId="inst_0", midiPitch=48, onsetSec=100.0, offsetSec=100.5, velocity=80))
    # inst_1 plays identical motif at Bar 1 (t=0.5s, stream start) and Bar 4 (t=6.0s, preceded by 4.0s rest!)
    for barStart in (0.5, 6.0):
        t = barStart
        for idx, p in enumerate(motif6):
            notes.append(NoteEvent(instrumentId="inst_1", midiPitch=p, onsetSec=round(t, 4), offsetSec=round(t + 0.15, 4), velocity=80))
            if idx < len(iois5):
                t += iois5[idx]

    g = buildScoreMotifGraph(notes, nBars=60, tempoBpm=120.0, beatsPerBar=4)
    q4Key = encodeExactQ4Key(motif6[:5], iois5[:4])
    q5Key = encodeContourQ5Key(motif6, iois5)
    assert g.lookupExactHub(q4Key) >= 0, "encodeExactQ4Key missed hub due to prevIois/j==0 mismatch or cross-stream pollution!"
    assert g.lookupContourHub(q5Key) >= 0, "encodeContourQ5Key missed hub due to prevIois/j==0 mismatch!"


def test_fx147_1b_live_top_voice_rolled_chord_and_fast_run_no_collapse() -> None:
    """[FX147.1|FATAL] Rolled chords keep top-voice melody (not earlier bass) & 25ms fast runs do not chain-collapse."""
    # 1. Rolled chord: bass arrives at t, melody arrives 6ms later (t+0.006 <= 32ms) across Bars 1 and 3
    melody = [72, 74, 76, 77, 79]
    bass = [48, 50, 52, 53, 55]
    notesRolled: list[NoteEvent] = []
    for barStart in (0.0, 4.0):
        for k in range(5):
            t = barStart + k * 0.25
            notesRolled.append(NoteEvent(instrumentId="piano_rh", midiPitch=bass[k], onsetSec=t, offsetSec=t + 0.2, velocity=70))
            notesRolled.append(NoteEvent(instrumentId="piano_rh", midiPitch=melody[k], onsetSec=t + 0.006, offsetSec=t + 0.2, velocity=85))
    gRoll = buildScoreMotifGraph(notesRolled, nBars=4, tempoBpm=120.0, beatsPerBar=4)
    melKey = encodeExactQ4Key(melody, [0.25, 0.25, 0.25, 0.25])
    assert gRoll.lookupExactHub(melKey) >= 0, "Rolled-chord top-voice melody was wiped by earlier bass note!"

    # 2. Fast monophonic run with 25ms IOI (<= old 32ms chaining threshold!) across Bars 1 and 3
    runP = [60, 62, 64, 65, 67, 69, 71, 72]
    notesFast: list[NoteEvent] = []
    for barStart in (0.0, 4.0):
        for k, p in enumerate(runP):
            t = round(barStart + k * 0.025, 4)
            notesFast.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=t, offsetSec=round(t + 0.02, 4), velocity=80))
    gFast = buildScoreMotifGraph(notesFast, nBars=4, tempoBpm=120.0, beatsPerBar=4)
    fastKey = encodeExactQ4Key(runP[:5], [0.025, 0.025, 0.025, 0.025])
    assert gFast.lookupExactHub(fastKey) >= 0, "Fast 25ms run chain-collapsed to 1 note!"


def test_fx147_2a_factor_oracle_exact_lrs_first_repeat_and_ostinato_support() -> None:
    """[FX147.2|FATAL] Factor Oracle lrs must not collapse to 1 on first theme repeat & must accept periodic ostinatos."""
    # 1. Exact lrs on first repeat when s-1 != prevSfx and lrs[s-1] == 0:
    # Earlier stray '10' at pos 0 hijacks sfx at start of 2nd theme, then '11' jumps to 1st theme where lrs[s-1]==0!
    theme = [10, 11, 12, 13, 14, 15, 16, 17]
    seq = [10, 99] + theme + [20, 21, 22, 23] + theme
    sfx, lrs = _buildFactorOracleArrays(seq)
    assert lrs[-1] == len(theme), f"Factor Oracle lrs collapsed on first theme repeat: expected {len(theme)}, got {lrs[-1]} (lrs={lrs})"

    # 2. Periodic ostinato (period=6 repeating 4 times -> total L=18 > period=6!)
    ostP = [60, 64, 67, 72, 67, 64]
    notesOst: list[NoteEvent] = []
    for m in range(6):
        t0 = m * 2.0
        for k, p in enumerate(ostP):
            on = round(t0 + k * 0.25, 4)
            notesOst.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=on, offsetSec=round(on + 0.2, 4), velocity=80))
    gOst = buildScoreMotifGraph(notesOst, nBars=6, tempoBpm=120.0, beatsPerBar=4)
    assert gOst.foSrcNode.size > 0, "Factor Oracle rejected genuine periodic ostinato ((i-s) < L bug)!"
    # Direct peak check on periodic array (period=6, L=12 > period=6)
    dpArr = np.array([4, 3, 5, -5, -3, -4] * 4, dtype=np.int32)
    sfxO, lrsO = _buildFactorOracleArrays(dpArr.tolist())
    peaks = [p for i in range(5, len(dpArr) + 1) if (p := _isVerifiedOraclePeak(i, len(dpArr), lrsO, sfxO, dpArr)) is not None]
    assert len(peaks) > 0, f"_isVerifiedOraclePeak rejected periodic ostinato: lrs={lrsO}"


def test_fx147_3a_dominant_ostinato_gt_32_bars_subsampled_not_dropped() -> None:
    """[FX147.3|FATAL] Dominant ostinato with df > HUB_MAX_DF (48 bars) must be subsampled & retained, not 100% dropped."""
    ostP = [60, 64, 67, 72, 67, 64]
    notes: list[NoteEvent] = []
    for m in range(48):
        t0 = m * 2.0
        for k, p in enumerate(ostP):
            on = round(t0 + k * 0.25, 4)
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=on, offsetSec=round(on + 0.2, 4), velocity=80))
    g = buildScoreMotifGraph(notes, nBars=48, tempoBpm=120.0, beatsPerBar=4)
    assert g.nHubs > 0, "48-bar dominant ostinato had 100% of its hubs destroyed by counts > HUB_MAX_DF!"
    hubSizes = np.diff(g.hubIndptr)
    assert int(np.max(hubSizes)) <= HUB_MAX_DF
    ostKey = encodeExactQ4Key(ostP[:5], [0.25, 0.25, 0.25, 0.25])
    assert g.lookupExactHub(ostKey, includeOstinato=True) >= 0
    # Every bar 1..48 must receive motif witness peers (prevents WP-E2 shutdown!)
    repBars = sum(1 for m in range(1, 49) if g.candidateBarsForMeasure(m))
    assert repBars == 48, f"Expected all 48 ostinato bars to have witness peers, got {repBars}/48"


def test_fx147_3b_per_instrument_hub_isolation_and_bar_grid_ssot_odd_meter() -> None:
    """[FX147.3|FATAL] Isolate hubs per instrument (0 cross-inst hub bleed) & align _mapOnsetsToMeasures via BarGridSSOT."""
    # 1. inst_a has motif in Bar 1 ONLY; inst_b has identical motif in Bar 5 ONLY -> df=1 per inst -> 0 hubs!
    motif = [60, 62, 64, 65, 67, 69]
    notes: list[NoteEvent] = []
    for instId, barStart in (("inst_a", 0.0), ("inst_b", 8.0)):
        for k, p in enumerate(motif):
            on = round(barStart + k * 0.25, 4)
            notes.append(NoteEvent(instrumentId=instId, midiPitch=p, onsetSec=on, offsetSec=round(on + 0.2, 4), velocity=80))
    g = buildScoreMotifGraph(notes, nBars=8, tempoBpm=120.0, beatsPerBar=4)
    assert g.nHubs == 0, f"Cross-instrument hub contamination merged inst_a and inst_b: nHubs={g.nHubs}"

    # 2. Odd meter 5/8 (1.25s per bar at 120 BPM): onset at 1.30s MUST map to Bar 2 (index 1), not Bar 1 (index 0)!
    onsets = np.array([0.0, 1.30, 2.55], dtype=np.float64)
    meas = _mapOnsetsToMeasures(onsets, nMeasures=4, beatTimesSec=(), tempoBpm=120.0, beatsPerBar=2, timeSigNum=5, timeSigDen=8)
    assert meas.tolist() == [0, 1, 2], f"5/8 BarGridSSOT mapping drifted: expected [0, 1, 2], got {meas.tolist()}"


def test_fx147_3c_bar_active_inst_mask_supports_gt_32_instruments() -> None:
    """[FX147.3|FATAL] barActiveInstMask must use unbounded Python int (no uint32 truncation for >32 instruments)."""
    nInsts = 40
    names = [f"inst_{i:02d}" for i in range(nInsts)]
    instIdx = np.array([0, 31, 32, 35, 39], dtype=np.int32)
    measIdx = np.array([0, 0, 0, 0, 1], dtype=np.int32)
    onset = np.array([0.0, 0.0, 0.0, 0.0, 2.0], dtype=np.float64)
    pitches = np.array([60, 62, 64, 65, 67], dtype=np.int32)
    weights = np.ones(5, dtype=np.float32)

    g = buildScoreMotifGraphFromArrays(instIdx, measIdx, onset, pitches, weights, nMeasures=2, instNames=names)
    mask0 = int(g.barActiveInstMask[0])
    mask1 = int(g.barActiveInstMask[1])
    assert (mask0 >> 0) & 1 == 1
    assert (mask0 >> 31) & 1 == 1
    assert (mask0 >> 32) & 1 == 1, "barActiveInstMask truncated instrument 32 (uint32 overflow)!"
    assert (mask0 >> 35) & 1 == 1, "barActiveInstMask truncated instrument 35!"
    assert (mask1 >> 39) & 1 == 1, "barActiveInstMask truncated instrument 39!"
