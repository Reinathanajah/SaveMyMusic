"""Fail-loud verification suite for W4D2-09 (E-H4 Bayes factor, Cadenza guards, E-H1/E-H5 active sweep, commitStaffMutation)."""
from __future__ import annotations

import numpy as np
import pytest

from engine.calibration.NeuralVoicePrior import boundedVoiceLogOdds, extractVoiceNoteFeatures
from engine.calibration.VoiceAllocator import commitStaffMutation
from engine.conductor.CadenzaAndGraceHelpers import _isCrushedStepwiseGracePair, detectFreeCadenzaRuns
from engine.conductor.NeuralOrnamentPrior import (
    fuseCadenzaPriorBudget,
    isRegularMetronomicRun,
    ornamentStageUnaryBias,
)
from engine.conductor.OrnamentPromoter import promoteHigherOrderOrnaments
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, InstrumentSpec, NoteEvent
from engine.spectral.NeuralHandPrior import extractNoteHandFeatures
from engine.spectral.PianoHandSplitter import _barNodeHandPriorCosts, _boundNeuralClusterCosts


def _n(pitch: int, onset: float, offset: float, inst: str = "piano_rh", vel: int = 80, notatedOff: float | None = None) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst, midiPitch=pitch, onsetSec=onset, offsetSec=offset,
        notatedOffsetSec=notatedOff, velocity=vel, rawVelocity=vel,
        rawDurationSec=round(offset - onset, 4), confidence=0.9,
    )


def test_w4d2_09_eh4_pure_bayes_factor_regularity_guard_and_unified_cadenza_budget() -> None:
    """[PROD-03/LIVE-17/DQ32] E-H4 Bayes factor rescues real graces above base rate; CV<0.18 run blocks grace."""
    probs = np.array([
        [0.85, 0.14, 0.005, 0.005],
        [0.999, 0.0004, 0.0003, 0.0003],
    ], dtype=np.float64)
    assert ornamentStageUnaryBias(probs, 0, 1) > 0.25, "Genuine grace above 0.4% base rate must receive positive Bayes bias"
    assert ornamentStageUnaryBias(probs, 1, 1) < -0.20, "Normal note below 0.4% base rate must receive negative Bayes bias"

    run32nd = [k * 0.0625 for k in range(8)]
    assert isRegularMetronomicRun(run32nd, 2, 0.5) is True
    gRun = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0],
        notes=[_n(60 + k, t, t + 0.055, "piano_rh", 80) for k, t in enumerate(run32nd)],
    )
    _, orns = promoteHigherOrderOrnaments(gRun)
    assert not any(o.ornamentType == "acciaccatura" for o in orns), f"Uniform 32nd run triggered false grace: {orns}"

    fused = fuseCadenzaPriorBudget(eh4Prob=0.999, bh2Prob=0.999, barNodeBias=5.0)
    assert fused == pytest.approx(3.0), f"Unified cadenza budget exceeded B2(1.8)+B3Pos(1.2): {fused}"
    assert fuseCadenzaPriorBudget(eh4Prob=0.5, bh2Prob=0.5, barNodeBias=-5.0) == pytest.approx(0.0)


def test_w4d2_09_cadenza_and_grace_helpers_w5b_sustain_safe() -> None:
    """[LIVE-18] Crushed grace survives pedaled offsetSec=1.5s; solo cadenza tolerates 1 sustained bass chord."""
    gPed = _n(62, 1.000, 2.500, "piano_rh", vel=68, notatedOff=1.020)
    hPed = _n(64, 1.008, 2.500, "piano_rh", vel=84, notatedOff=1.500)
    assert _isCrushedStepwiseGracePair(gPed, hPed, 0.008) is True

    notes: list[NoteEvent] = []
    for bar in range(4):
        t0 = bar * 2.0
        if bar == 2:
            notes.append(_n(36, t0, t0 + 1.8, "piano_lh", vel=88))
            for k in range(30):
                notes.append(_n(60 + (k % 24), t0 + k * 0.06, t0 + k * 0.06 + 0.05, "piano_rh", vel=84))
        else:
            for k in range(4):
                notes.append(_n(48, t0 + k * 0.5, t0 + k * 0.5 + 0.4, "piano_lh", vel=76))
                notes.append(_n(64 + k, t0 + k * 0.5, t0 + k * 0.5 + 0.4, "piano_rh", vel=78))
    byStaff = {
        "piano_rh": [i for i, x in enumerate(notes) if x.instrumentId == "piano_rh"],
        "piano_lh": [i for i, x in enumerate(notes) if x.instrumentId == "piano_lh"],
    }
    bounds = [(b + 1, b * 2.0, (b + 1) * 2.0) for b in range(4)]
    hits = detectFreeCadenzaRuns(notes, byStaff, bounds, beatsPerBar=4.0, legacyKeptBars=set())
    assert ("piano_rh", 3) in hits, f"Solo cadenza over 1 sustained C2 bass chord was killed: {hits}"


def test_w4d2_09_hand_split_sqrt_m_ratio_and_active_interval_sweep_beyond_60_notes() -> None:
    """[PROD-29/PROD-47/LIVE-19] Hand split cap ratio B2/B3 == 2.17x; active sweep tracks bass pedal after 60 RH notes."""
    b2Cap4 = float(_boundNeuralClusterCosts(np.array([0.0, 20.0, 20.0, 20.0, 20.0]), 4).max())
    b3Costs4 = _barNodeHandPriorCosts([48, 55, 60, 64], 0.5, [(1, 0.0, 2.0)], {1: (2.5, 58.0)})
    assert b3Costs4 is not None
    b3Cap4 = max(abs(x) for x in b3Costs4)
    assert b2Cap4 == pytest.approx(5.0)
    assert b3Cap4 == pytest.approx(2.3)
    assert (b2Cap4 / b3Cap4) == pytest.approx(2.5 / 1.15, rel=0.05)

    pitches = np.array([36] + [72 + (k % 12) for k in range(60)], dtype=np.float64)
    onsets = np.array([0.0] + [0.05 + k * 0.06 for k in range(60)], dtype=np.float64)
    offsets = np.array([6.0] + [0.10 + k * 0.06 for k in range(60)], dtype=np.float64)
    hFeats = extractNoteHandFeatures(pitches, onsets, offsets)
    assert float(hFeats[-1, 18]) > 0.0, "E-H1 active sweep lost bass pedal-point after 60 RH notes"
    assert float(hFeats[-1, 16]) >= 2.5, f"E-H1 distMin lost C2 pedal after 60 notes: {hFeats[-1, 16]}"

    vNotes = [_n(36, 0.0, 6.0, "piano_rh", notatedOff=6.0)] + [
        _n(72 + (k % 12), 0.05 + k * 0.06, 6.0, "piano_rh", notatedOff=0.10 + k * 0.06) for k in range(60)
    ]
    vFeats = extractVoiceNoteFeatures(vNotes, localSpb=0.5)
    assert float(vFeats[-1, 1]) > 0.0, "E-H5 active sweep lost held bass note after 60 notes"
    assert float(vFeats[5, 12]) < 0.5, f"E-H5 used pedaled offsetSec instead of notatedOffsetSec: {vFeats[5, 12]}"
    assert abs(boundedVoiceLogOdds(0.999)) == pytest.approx(0.80)


def test_w4d2_09_commit_staff_mutation_barrier() -> None:
    """[DQ70/PROD-80] commitStaffMutation atomically updates voices and notesPerInstrument."""
    from engine.Config import loadPreset

    preset = loadPreset("solo_piano")
    notes = [_n(72, 0.0, 1.0, "piano_rh"), _n(64, 0.0, 0.25, "piano_rh"), _n(65, 0.25, 0.5, "piano_rh"), _n(67, 0.5, 0.75, "piano_rh")]
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0], notes=notes)
    out = commitStaffMutation(g, dirtyBars={1}, preset=preset)
    assert out.notesPerInstrument == {"piano_rh": 4, "piano_lh": 0}
