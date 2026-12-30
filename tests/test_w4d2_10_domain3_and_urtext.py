"""Fail-loud verification suite for W4D2-10 (BarNodeMatrix sign cure, DNA OOD/vacuum, DampedBP A2/V1, Urtext OR-veto & subgraph slicing)."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from engine.coupled.AcousticGrayZoneOracle import AcousticGrayZoneResult
from engine.coupled.DampedBeliefReinforcement import _restVetoReason, acousticUncertaintyBell
from engine.coupled.GapMotifWitness import GapWitnessProposal
from engine.coupled.StateTensor import StateTensor
from engine.coupled.UrtextArbitrator import _passesAcousticDeleteGuard
from engine.coupled.UrtextTrackBuilder import _buildDirtySubGraph
from engine.dna.BarNodeMatrix import buildBarNodeMatrix, runTrackABarNodeBeliefPropagation
from engine.dna.DNABridge import _canApplyTripleDelete, _judgeSpuriousNote, effectiveChromaticTolerance
from engine.dna.DNASolver import SongDNAProfile
from engine.Schema import BarNodeStructuralPriors, CandidateNoteGraph, NoteEvent, OrnamentEvent


def _n(pitch: int, onset: float, offset: float, inst: str = "piano_rh", vel: int = 80) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst, midiPitch=pitch, onsetSec=onset, offsetSec=offset,
        velocity=vel, rawVelocity=vel, rawDurationSec=round(offset - onset, 4), confidence=0.92,
    )


def test_w4d2_10_bar_node_matrix_sign_inversion_cured_and_cadenza_quarantined() -> None:
    """[PROD-10/DQ41/DQ48/DQ56] 10 unanimous 1/16+grace bars emit negative 1/16 bonus and positive-only grace bias; cadenza quarantined."""
    notes: list[NoteEvent] = []
    orns: list[OrnamentEvent] = []
    for m in range(1, 11):
        t0 = (m - 1) * 2.0
        for k in range(4):
            notes.append(_n(60 + k * 2, t0 + k * 0.5, t0 + k * 0.5 + 0.4, "piano_rh"))
            notes.append(_n(48, t0 + k * 0.5, t0 + k * 0.5 + 0.4, "piano_lh"))
        orns.append(OrnamentEvent(
            ornamentId=f"orn_grc_{m}", ornamentType="acciaccatura", instrumentId="piano_rh",
            barNumber=m, startSec=t0, endSec=t0 + 0.04, anchorOnsetSec=t0 + 0.04,
            memberNoteIndices=(0,), memberPitches=(60,), realizedNoteCount=1,
        ))
    # Bar 11: cadenza_fioritura (must be quarantined from affinity matrix!)
    for k in range(16):
        notes.append(_n(60 + (k % 12), 20.0 + k * 0.1, 20.0 + k * 0.1 + 0.08, "piano_rh"))
    orns.append(OrnamentEvent(
        ornamentId="orn_cad_11", ornamentType="cadenza_fioritura", instrumentId="piano_rh",
        barNumber=11, startSec=20.0, endSec=22.0, anchorOnsetSec=20.0,
        memberNoteIndices=(0,), memberPitches=(60,), realizedNoteCount=16,
    ))
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=22.0, tempoBpm=120.0, notes=notes, ornaments=orns)
    mat = buildBarNodeMatrix(g)
    assert float(np.max(np.abs(mat.fusedAffinity[10, :]))) == 0.0, "Cadenza bar 11 was not quarantined from affinity matrix"
    priors, _ = runTrackABarNodeBeliefPropagation(g, mat)
    assert priors.gridBiases, "Expected non-empty gridBiases for 10 unanimous bars"
    for m, gMap in priors.gridBiases.items():
        assert gMap["1/16"] <= 0.0, f"PROD-10 sign inversion persisted on Bar {m}: {gMap}"
    for m, oMap in priors.ornamentBiases.items():
        assert all(v >= 0.0 for v in oMap.values()), f"Negative ornament bias violated DQ48 on Bar {m}: {oMap}"


def test_w4d2_10_urtext_disjunctive_or_veto_and_bar_node_subgraph_slicing() -> None:
    """[PROD-15/PROD-16] s0=+8.0 with hotVeto=False MUST veto delete; Bar 50..52 subgraph slices bar 50..52 priors."""
    st = StateTensor(runId="test_or")
    s0 = np.full((88, 200), -5.0, dtype=np.float32)
    s0[60 - 21, 40:46] = 8.0
    st.transkunFrameS0 = s0
    st.transkunHopSec = 0.0232199546
    fakeHot = SimpleNamespace(queryPitchWindow=lambda p, t0, t1: -40.0)
    nDrop = _n(60, 1.0, 1.2, "piano_rh", vel=75)
    nKeep = _n(61, 1.0, 1.2, "piano_rh", vel=80)
    assert _passesAcousticDeleteGuard(nDrop, nKeep, stateTensor=st, hotDb=fakeHot) is False

    priors = BarNodeStructuralPriors(
        totalBars=60,
        gridBiases={1: {"1/16": -0.02}, 50: {"1/24": -0.018}, 51: {"1/12": -0.015}},
        chordCardPriors={1: 1.0, 50: 3.5},
    )
    gFull = CandidateNoteGraph(presetName="solo_piano", durationSec=120.0, tempoBpm=120.0, barNodePriors=priors)
    spanNotes = [_n(60, 98.0, 99.0)]
    sub = _buildDirtySubGraph(gFull, spanNotes, [98.0, 98.5, 99.0, 99.5, 100.0, 100.5, 101.0, 101.5, 102.0], [], 196, 204, 4.0)
    assert sub.barNodePriors is not None
    assert 1 in sub.barNodePriors.gridBiases and "1/24" in sub.barNodePriors.gridBiases[1]
    assert sub.barNodePriors.chordCardPriors.get(1) == pytest.approx(3.5)


def test_w4d2_10_damped_bp_a2_masked_gain_v1_reverb_tacet_and_dna_vacuum() -> None:
    """[PROD-36/DQ57/DQ58] A2_masked gain >= 0.55 at bmrDb=16; V1 reverb-tacet veto fires; dissonanceProtection never hides vacuum."""
    acMasked = AcousticGrayZoneResult(
        midiPitch=60, tSec=1.0, durSec=0.4, channel="A2_masked", passesAcoustic=True,
        zScore=2.4, marginS0=-10.0, bmrDb=16.0, cohS4=0.6, medSnrDb=8.0, atkJumpDb=1.2,
        eigenDeltaDb=-1.0, frameRmsRelDb=-4.0, reason="masked",
    )
    assert acousticUncertaintyBell(acMasked) >= 0.55

    st = StateTensor(runId="reverb_tacet")
    st.busBaseline = {
        2: SimpleNamespace(carryIn=np.full((12, 10), 1.0), vObsBar=np.full((12, 10), 1.05)),
    }
    prop = GapWitnessProposal(
        measureNumber=2, beatInBar=0, slotIndex=0, instrumentId="piano_rh", midiPitch=60,
        onsetSec=2.0, expectedDurSec=0.4, sourceKind="S1_subset4", witnessCount=3, contraCount=0,
        witnessBars=(1, 3, 4), transpositionSemitones=0, structuralConfidence=0.90, reason="test",
    )
    veto = _restVetoReason(prop, acMasked, 4, set(), {"piano_rh": {4, 5}}, stateTensor=st)
    assert veto == "V1_reverb_tacet"

    g = CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, notes=[_n(61, 0.5, 0.7, vel=40)])
    scVac = {"measure": 1, "note_index": 0, "midi": 61, "deficit_db": -10.5, "h1_support": 0.01, "s0_cal": -6.0}
    jVac = _judgeSpuriousNote(scVac, g, protectedBars={1}, anchors={}, barPcs={1: {1}}, barMidis={1: {61: 1}})
    assert jVac.verdict == "confirm_delete"

    scStrong = {"measure": 1, "note_index": 0, "midi": 61, "deficit_db": -12.5, "h1_support": 0.01, "phase_coherence": 0.2, "s0_cal": 4.2}
    assert _canApplyTripleDelete(jVac, g.notes[0], scStrong) is False
    assert effectiveChromaticTolerance(SongDNAProfile(alphaBar=0.10, chromaticTolerance=0.90)) == pytest.approx(0.35)
