from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from engine.coupled.AcousticGrayZoneOracle import AcousticGrayZoneResult
from engine.coupled.DampedBeliefReinforcement import (
    KM_LAMBDA,
    MAX_BP_ITERS,
    _activeBeatsByInst,
    _buildBpOperators,
    _buildCandidateFactorGraph,
    _computeCandidatePhi,
    _resolveMeterBeatStep,
    _restVetoReason,
    bpOneStepOperator,
    runDampedBeliefReinforcement,
    runDampedFactorBp,
)
from engine.coupled.GapMotifWitness import GapWitnessProposal
from engine.coupled.StateTensor import StateTensor
from engine.coupled.UrtextArbitrator import IDIOM_PRIOR_TABLE, UrtextArbitrationResult
from engine.Schema import CandidateNoteGraph, FormMarkerEvent, NoteEvent


def _makeArb() -> UrtextArbitrationResult:
    return UrtextArbitrationResult(applied=True, mode="single_instrument", idiomPriors=IDIOM_PRIOR_TABLE["chopin"])


def _makeGraph(nBars: int = 4, notesPerBar: int = 20, timeSigNum: int = 4, timeSigDen: int = 4, tempoBpm: float = 120.0) -> CandidateNoteGraph:
    spb = 60.0 / tempoBpm
    bpb = max(1, int(round(timeSigNum * (4.0 / timeSigDen))))
    beats = [round(k * spb, 4) for k in range(nBars * bpb + 1)]
    barSec = bpb * spb
    notes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=60 + ((m * notesPerBar + k) % 12),
            onsetSec=round(m * barSec + k * (barSec / notesPerBar), 4),
            offsetSec=round(m * barSec + k * (barSec / notesPerBar) + 0.08, 4),
            velocity=80,
        )
        for m in range(nBars) for k in range(notesPerBar)
    ]
    return CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=round(nBars * barSec, 4),
        tempoBpm=tempoBpm,
        timeSigNum=timeSigNum,
        timeSigDen=timeSigDen,
        beatTimesSec=beats,
        notes=notes,
    )


def _makeAc(pitch: int, tSec: float, zScore: float, *, passesAcoustic: bool = True, frameRmsRelDb: float = -3.0) -> AcousticGrayZoneResult:
    return AcousticGrayZoneResult(
        midiPitch=pitch, tSec=tSec, durSec=0.12, channel="A1_signal" if passesAcoustic else "abstain",
        passesAcoustic=passesAcoustic, zScore=zScore, marginS0=-1.0, bmrDb=0.0, cohS4=0.6,
        medSnrDb=8.0, atkJumpDb=5.0, eigenDeltaDb=1.0, frameRmsRelDb=frameRmsRelDb, reason="unit_test",
    )


def test_fx142_1a_dual_evidence_law_rejects_non_positive_acoustic_zscore(tmp_path: Path) -> None:
    """[FX142.1|FATAL] Dual-Evidence Law: zScore <= 0 must NEVER be accepted even with strong symbolic prior."""
    g = _makeGraph(nBars=4, notesPerBar=25)  # 100 notes
    arb = _makeArb()
    propNeg = GapWitnessProposal(2, 0, 1, "piano_rh", 64, 2.10, 0.12, "S1_subset4", 4, 0, (1, 3, 4), 0, 0.95, "strong_sym")
    propZero = GapWitnessProposal(3, 0, 1, "piano_rh", 67, 4.10, 0.12, "S1_subset4", 4, 0, (1, 2, 4), 0, 0.95, "zero_z")

    # 1. Mocked oracle returns passesAcoustic=True but zScore <= 0 (-0.10 and 0.0)
    def _fakeOracle(pitch: int, tSec: float, *_args, **_kwargs) -> AcousticGrayZoneResult:
        return _makeAc(pitch, tSec, -0.10 if pitch == 64 else 0.0, passesAcoustic=True)

    with StateTensor.openRun("fx142_1a", scratchRoot=tmp_path) as z:
        with patch("engine.coupled.DampedBeliefReinforcement.queryAcousticGrayZone", side_effect=_fakeOracle):
            out = runDampedBeliefReinforcement(g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=[propNeg, propZero])
        assert len(out.decisions) == 0, f"Dual-Evidence Law violated! Accepted zScore<=0 decisions: {out.decisions}"

        # 2. Real StateTensor with transkunFrameS0=-3.4 (passes A1 margin >= -3.5, yields zScore = -0.355 <= 0)
        z.transkunFrameS0 = np.full((88, 400), -3.4, dtype=np.float16)
        outReal = runDampedBeliefReinforcement(g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=[propNeg])
        assert len(outReal.decisions) == 0, f"Real oracle negative zScore slipped through: {outReal.decisions}"

        # 3. Positive acoustic evidence (zScore = +1.10) IS accepted
        with patch("engine.coupled.DampedBeliefReinforcement.queryAcousticGrayZone", return_value=_makeAc(64, 2.10, 1.10)):
            outPos = runDampedBeliefReinforcement(g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=[propNeg])
        assert len(outPos.decisions) == 1 and outPos.decisions[0].acousticZScore > 0.0


def test_fx142_1b_nan_structural_confidence_raises_and_nan_frame_rms_triggers_v2_veto(tmp_path: Path) -> None:
    """[FX142.1|FATAL] structuralConfidence=NaN must raise ValueError (no min(2.8, NaN)==2.8 trap) & NaN RMS triggers V2."""
    g = _makeGraph(nBars=4, notesPerBar=25)
    arb = _makeArb()
    nanProp = GapWitnessProposal(2, 0, 1, "piano_rh", 64, 2.10, 0.12, "S1_subset4", 3, 0, (1, 3, 4), 0, float("nan"), "nan_conf")
    acOk = _makeAc(64, 2.10, 1.50)

    with pytest.raises(ValueError, match="structuralConfidence"):
        _computeCandidatePhi([nanProp], [acOk], [None], 0)

    with StateTensor.openRun("fx142_1b", scratchRoot=tmp_path) as z:
        with patch("engine.coupled.DampedBeliefReinforcement.queryAcousticGrayZone", return_value=acOk):
            with pytest.raises(ValueError, match="structuralConfidence"):
                runDampedBeliefReinforcement(g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=[nanProp])

    # NaN frameRmsRelDb on a phrase-final bar MUST NOT bypass V2_phrase_final_drop!
    pfProp = GapWitnessProposal(4, 3, 0, "piano_rh", 64, 7.50, 0.12, "S1_subset4", 3, 0, (1, 2, 3), 0, 0.90, "pf")
    acNanRms = _makeAc(64, 7.50, 1.50, frameRmsRelDb=float("nan"))
    veto = _restVetoReason(pfProp, acNanRms, 4, {4}, {"piano_rh": {14, 15}})
    assert veto == "V2_phrase_final_drop", f"NaN frameRmsRelDb bypassed V2 veto: got {veto!r}"


def test_fx142_2a_v2_v3_veto_indices_own_beat_1_4_meter_and_compound_6_8(tmp_path: Path) -> None:
    """[FX142.2|FATAL] Fix V3 own-beat inclusion, V2 on 1/4 & 4/4 last-2-beats, and compound 6/8 beat stepping."""
    acOk = _makeAc(64, 2.0, 1.50, frameRmsRelDb=-3.0)
    acDrop = _makeAc(64, 2.0, 1.50, frameRmsRelDb=-10.0)

    # 1. V3 MUST include bAbs itself (isolated chord on beat 4 = Measure 2 Beat 0, tacet on beats 2,3,5,6)
    propOwnBeat = GapWitnessProposal(2, 0, 0, "piano_rh", 64, 2.0, 0.12, "S3_vertical_octave", 3, 0, (1, 3), 0, 0.90, "own_beat")
    assert _restVetoReason(propOwnBeat, acOk, 4, set(), {"piano_rh": {4}}) is None, "V3 wrongly vetoed active own beat!"
    assert _restVetoReason(propOwnBeat, acOk, 4, set(), {"piano_rh": {0, 10}}) == "V3_multi_beat_tacet"

    # 2. V2 on 1/4 (bpb=1, beatInBar=0) & 4/4 (bpb=4, beatInBar=2 = 3rd beat of bar, last 2 beats)
    prop14 = GapWitnessProposal(2, 0, 0, "piano_rh", 64, 0.5, 0.12, "S1_subset4", 3, 0, (1, 3), 0, 0.90, "m14")
    assert _restVetoReason(prop14, acDrop, 1, {2}, {"piano_rh": {1}}) == "V2_phrase_final_drop"
    prop44Beat3 = GapWitnessProposal(4, 2, 0, "piano_rh", 64, 7.0, 0.12, "S1_subset4", 3, 0, (1, 2), 0, 0.90, "m44_b3")
    assert _restVetoReason(prop44Beat3, acDrop, 4, {4}, {"piano_rh": {14}}) == "V2_phrase_final_drop"

    # 3. Compound 6/8 with dotted-quarter beats (medDt = 0.75 s at 120 BPM -> 2 beats/bar, NOT 3!)
    g68 = CandidateNoteGraph(
        presetName="solo_piano", durationSec=6.0, tempoBpm=120.0, timeSigNum=6, timeSigDen=8,
        beatTimesSec=[round(k * 0.75, 4) for k in range(9)],  # 4 bars * 2 dotted-quarter beats
        notes=[
            NoteEvent(instrumentId="piano_rh", midiPitch=60 + (k % 5), onsetSec=round(3.0 + k * 0.05, 4), offsetSec=round(3.0 + k * 0.05 + 0.04, 4), velocity=80)
            for k in range(20)
        ] + [
            NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=round(k * 0.75, 4), offsetSec=round(k * 0.75 + 0.5, 4), velocity=75)
            for k in range(8)
        ],
        formMarkers=[FormMarkerEvent(measureNumber=4, markerType="final_barline")],
    )
    active68 = _activeBeatsByInst(g68)
    assert 4 in active68["piano_rh"]  # Measure 3 Beat 0 (t=3.0s) is beat index 4 in 2-beat 6/8!
    prop68 = GapWitnessProposal(3, 0, 0, "piano_rh", 67, 3.05, 0.12, "S3_vertical_octave", 3, 0, (1, 2, 4), 0, 0.90, "c68")
    with StateTensor.openRun("fx142_2a", scratchRoot=tmp_path) as z:
        with patch("engine.coupled.DampedBeliefReinforcement.queryAcousticGrayZone", return_value=_makeAc(67, 3.05, 1.60)):
            out68 = runDampedBeliefReinforcement(g68, _makeArb(), stateTensor=z, totalMeasures=4, proposalsOverride=[prop68])
    assert len(out68.decisions) == 1, f"Compound 6/8 beat stepping falsely vetoed valid Measure 3 Beat 0 proposal: {out68.ledger}"


def test_fx142_2b_post_oracle_circuit_breaker_and_no_motif_double_counting(tmp_path: Path) -> None:
    """[FX142.2|FATAL] Circuit breaker must run post-oracle, and motif witnessCount must NOT be double-counted."""
    g = _makeGraph(nBars=4, notesPerBar=25)  # 100 notes -> solo cbLimit=5% (5 eligible)
    arb = _makeArb()

    # 9 noisy proposals (zScore=-1.0 -> vetoed by oracle) + 1 verified proposal (zScore=+1.5) = 10 raw (>5%) but 1 eligible (1%<=5%)
    noisy = [
        GapWitnessProposal(1 + (k % 4), k % 4, 1, "piano_rh", 60 + k, round(0.1 + k * 0.5, 4), 0.10, "S1_subset4", 3, 0, (1, 2, 3), 0, 0.90, "noise")
        for k in range(9)
    ]
    good = GapWitnessProposal(2, 1, 2, "piano_rh", 76, 2.55, 0.12, "S1_subset4", 3, 0, (1, 3, 4), 0, 0.90, "good")

    def _oracleNoiseVsGood(pitch: int, tSec: float, *_args, **_kwargs) -> AcousticGrayZoneResult:
        return _makeAc(pitch, tSec, 1.50 if pitch == 76 else -1.0, passesAcoustic=(pitch == 76))

    with StateTensor.openRun("fx142_2b", scratchRoot=tmp_path) as z:
        with patch("engine.coupled.DampedBeliefReinforcement.queryAcousticGrayZone", side_effect=_oracleNoiseVsGood):
            out = runDampedBeliefReinforcement(g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=noisy + [good])
        assert out.circuitBreakerTripped is False, "Circuit breaker tripped prematurely on noisy pre-oracle proposals!"
        assert len(out.decisions) == 1 and out.decisions[0].midiPitch == 76

        # When 8/100 proposals ALL pass acoustic oracle (8% > 5%), post-oracle breaker MUST trip!
        with patch("engine.coupled.DampedBeliefReinforcement.queryAcousticGrayZone", side_effect=lambda p, t, *a, **kw: _makeAc(p, t, 1.50)):
            outTrip = runDampedBeliefReinforcement(g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=noisy[:8])
        assert outTrip.circuitBreakerTripped is True and outTrip.decisions == []

    # No motif double-counting: a single lone proposal must NOT receive artificial +4.0 anchor boost in BP!
    phi1, fac1 = _buildCandidateFactorGraph([good], [_makeAc(76, 2.55, 1.50)], [None], {1, 3})
    _, bpDelta1, _ = runDampedFactorBp(phi1, fac1, nIters=MAX_BP_ITERS, dampingLambda=KM_LAMBDA)
    assert abs(float(bpDelta1[0])) < 1e-9, f"Lone proposal received double-counted motif anchor boost: bpDelta={bpDelta1[0]}"

    # Two active proposals sharing witnessBars=(1, 3, 4) DO reinforce each other positively (no reverse dilution!)
    peer = GapWitnessProposal(3, 1, 2, "piano_rh", 76, 4.55, 0.12, "S1_subset4", 3, 0, (1, 2, 4), 0, 0.90, "peer")
    phi2, fac2 = _buildCandidateFactorGraph([good, peer], [_makeAc(76, 2.55, 1.50), _makeAc(76, 4.55, 1.50)], [None, None], set())
    _, bpDelta2, _ = runDampedFactorBp(phi2, fac2, nIters=MAX_BP_ITERS, dampingLambda=KM_LAMBDA)
    assert float(bpDelta2[0]) > 0.0 and float(bpDelta2[1]) > 0.0


def test_fx142_3a_honest_max_contraction_ratio_and_bp_param_validation() -> None:
    """[FX142.3|HIGH] runDampedFactorBp must validate nIters>=1 & 0<dampingLambda<1 and return true contraction ratio."""
    phi = np.array([2.5, 2.5, 2.5, 2.5], dtype=np.float64)
    factors = [
        ("mot", [0, 1, 2], [0.95, 0.95, 0.95]),
        ("temp", [1, 2, 3], [0.95, 0.95, 0.95]),
        ("vert", [0, 3], [0.95, 0.95]),
    ]

    for badIters in (0, -1, True):
        with pytest.raises(ValueError, match="nIters"):
            runDampedFactorBp(phi, factors, nIters=badIters)  # type: ignore[arg-type]
    for badLam in (0.0, 1.0, -0.5, 1.5, float("nan")):
        with pytest.raises(ValueError, match="dampingLambda"):
            runDampedFactorBp(phi, factors, dampingLambda=badLam)

    # Compute exact consecutive step-norm contraction ratio independently and compare!
    ops = _buildBpOperators(len(phi), factors)
    mu = np.zeros(int(ops[3].size), dtype=np.float64)
    stepNorms: list[float] = []
    for _ in range(MAX_BP_ITERS):
        muTilde, _ = bpOneStepOperator(mu, phi, *ops)
        muNext = (1.0 - KM_LAMBDA) * mu + KM_LAMBDA * muTilde
        stepNorms.append(float(np.max(np.abs(muNext - mu))))
        mu = muNext
    expectedMaxRatio = max(stepNorms[k] / stepNorms[k - 1] for k in range(1, len(stepNorms)) if stepNorms[k - 1] > 1e-12)
    rawMaxStep = max(stepNorms)
    assert abs(expectedMaxRatio - rawMaxStep) > 1e-3  # Ensure test truly distinguishes contraction ratio vs step norm!

    _, _, reportedRatio = runDampedFactorBp(phi, factors, nIters=MAX_BP_ITERS, dampingLambda=KM_LAMBDA)
    assert 0.0 <= reportedRatio < 1.0
    assert abs(reportedRatio - round(expectedMaxRatio, 6)) <= 1e-5, (
        f"maxContractionRatio lied! Expected true ratio {expectedMaxRatio:.6f}, got {reportedRatio:.6f} (raw maxStep={rawMaxStep:.6f})"
    )


def test_fx142_3b_dedup_before_vert_factor_and_short_excerpt_max_global_ge_1(tmp_path: Path) -> None:
    """[FX142.3|HIGH] Deduplicate proposals before vert factor, block same-inst rival reinforcement, & keep maxGlobal>=1."""
    # Short 2-bar, 24-note solo piano excerpt (old maxGlobal = min(floor(0.015*24)=0, floor(0.30*2)=0) == 0!)
    gShort = _makeGraph(nBars=2, notesPerBar=12)  # 24 notes, 2 bars
    arb = _makeArb()
    dupA = GapWitnessProposal(1, 1, 1, "piano_rh", 67, 0.55, 0.12, "S1_subset4", 3, 0, (1, 2), 0, 0.90, "dup_a")
    dupB = GapWitnessProposal(1, 1, 1, "piano_rh", 67, 0.55, 0.12, "S1_subset4", 3, 0, (1, 2), 0, 0.85, "dup_b")

    # 1. Duplicate proposals on short excerpt: deduplicated to 1 (no circuit breaker trip at 1/24=4.17%<=5%), maxGlobal>=1 accepts 1!
    with StateTensor.openRun("fx142_3b", scratchRoot=tmp_path) as z:
        with patch("engine.coupled.DampedBeliefReinforcement.queryAcousticGrayZone", return_value=_makeAc(67, 0.55, 1.80)):
            out = runDampedBeliefReinforcement(gShort, arb, stateTensor=z, totalMeasures=2, proposalsOverride=[dupA, dupB])
        assert out.circuitBreakerTripped is False
        assert len(out.decisions) == 1, f"Short excerpt dropped verified red note (maxGlobal==0) or emitted dup: {out.decisions}"

    # 2. Competing non-octave pitch hypotheses on the SAME (instrument, measure, beat, slot) must NOT form a positive vert factor!
    rival1 = GapWitnessProposal(2, 0, 1, "piano_rh", 64, 2.10, 0.12, "S1_subset4", 3, 0, (1, 3), 0, 0.90, "r1")
    rival2 = GapWitnessProposal(2, 0, 1, "piano_rh", 65, 2.10, 0.12, "S1_subset4", 3, 0, (1, 3), 0, 0.90, "r2")
    _, facRival = _buildCandidateFactorGraph([rival1, rival2], [_makeAc(64, 2.10, 1.2), _makeAc(65, 2.10, 1.2)], [None, None], set())
    vertFactors = [f for f in facRival if f[0] == "vert"]
    assert len(vertFactors) == 0, f"Competing same-instrument same-slot pitches reinforced each other in vert: {vertFactors}"


def test_rf2b4_03_short_solo_excerpt_single_valid_proposal_not_killed_by_circuit_breaker(tmp_path: Path) -> None:
    """[RF2B4-03|HIGH] Post-oracle circuit breaker requires nEligible >= 2 so 1 valid proposal on nBlack < 20 survives."""
    gTiny = _makeGraph(nBars=1, notesPerBar=10)
    arb = _makeArb()
    p1 = GapWitnessProposal(1, 1, 1, "piano_rh", 67, 0.55, 0.12, "S1_subset4", 3, 0, (1, 2), 0, 0.90, "solo_one")
    p2 = GapWitnessProposal(1, 2, 1, "piano_rh", 69, 1.05, 0.12, "S1_subset4", 3, 0, (1, 2), 0, 0.90, "solo_two")

    with StateTensor.openRun("rf2b4_03", scratchRoot=tmp_path) as z:
        with patch("engine.coupled.DampedBeliefReinforcement.queryAcousticGrayZone", side_effect=lambda p, t, *a, **kw: _makeAc(p, t, 1.80)):
            outOne = runDampedBeliefReinforcement(gTiny, arb, stateTensor=z, totalMeasures=1, proposalsOverride=[p1])
            outTwo = runDampedBeliefReinforcement(gTiny, arb, stateTensor=z, totalMeasures=1, proposalsOverride=[p1, p2])
    assert outOne.circuitBreakerTripped is False and len(outOne.decisions) == 1, f"1 valid proposal killed on nBlack=10: {outOne}"
    assert outTwo.circuitBreakerTripped is True and outTwo.decisions == [], f"2/10 (20%>5%) should trip breaker: {outTwo}"


def test_rf2b4_04_vert_factor_blocks_same_inst_rivals_even_with_other_instrument() -> None:
    """[RF2B4-04|HIGH] Multi-instrument vert factor must select at most 1 candidate per instrument (except valid S3 octaves)."""
    rh60 = GapWitnessProposal(2, 0, 1, "piano_rh", 60, 2.10, 0.12, "S1_subset4", 3, 0, (1, 3), 0, 0.92, "rh60")
    rh61 = GapWitnessProposal(2, 0, 1, "piano_rh", 61, 2.10, 0.12, "S1_subset4", 3, 0, (1, 3), 0, 0.85, "rh61")
    lh48 = GapWitnessProposal(2, 0, 1, "piano_lh", 48, 2.10, 0.12, "S1_subset4", 3, 0, (1, 3), 0, 0.90, "lh48")
    _, facs = _buildCandidateFactorGraph(
        [rh60, rh61, lh48],
        [_makeAc(60, 2.10, 1.5), _makeAc(61, 2.10, 1.1), _makeAc(48, 2.10, 1.4)],
        [None, None, None],
        set(),
    )
    verts = [f[1] for f in facs if f[0] == "vert"]
    assert len(verts) == 1, f"Expected 1 cross-instrument vert factor, got {verts}"
    assert not ({0, 1}.issubset(set(verts[0]))), f"Rival piano_rh:60 & piano_rh:61 reinforced each other in vert: {verts}"
    assert set(verts[0]) == {0, 2}

    octA = GapWitnessProposal(2, 0, 1, "piano_rh", 60, 2.10, 0.12, "S3_vertical_octave", 3, 0, (1, 3), 0, 0.90, "oct60")
    octB = GapWitnessProposal(2, 0, 1, "piano_rh", 72, 2.10, 0.12, "S3_vertical_octave", 3, 0, (1, 3), 0, 0.90, "oct72")
    _, facsOct = _buildCandidateFactorGraph([octA, octB], [_makeAc(60, 2.10, 1.4), _makeAc(72, 2.10, 1.4)], [None, None], set())
    assert [f[1] for f in facsOct if f[0] == "vert"] == [[0, 1]]


def test_rf2b4_05_resolve_meter_beat_step_rejects_invalid_tempo_bpm() -> None:
    """[RF2B4-05|MED] _resolveMeterBeatStep must fail-loud with ValueError on bool/NaN/Inf/<=0 tempoBpm."""
    base = _makeGraph(nBars=1, notesPerBar=4)
    for badBpm in (0.0, -120.0, float("nan"), float("inf"), True):
        badG = base.model_copy(update={"tempoBpm": badBpm})
        with pytest.raises(ValueError, match="tempoBpm"):
            _resolveMeterBeatStep(badG)


def test_b5_05b_acoustic_uncertainty_bell_vacuum_firewall_and_bounded_dna_bias(tmp_path: Path) -> None:
    """[B5-05b] g_ac vacuum==0, loud S0=+8.5 <0.10, gray S0=-1.34 >0.95, |d_ell|<=1.20, 0 engine.dna imports."""
    import ast
    from engine.coupled.DampedBeliefReinforcement import (
        DNA_LOG_ODDS_CAP,
        acousticUncertaintyBell,
        computeBoundedDnaBias,
    )

    # 1. Zero engine.dna.* imports in DampedBeliefReinforcement.py (no circular import)
    src = Path("engine/coupled/DampedBeliefReinforcement.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    dnaImports = [
        node.module for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("engine.dna")
    ]
    assert dnaImports == [], f"Forbidden engine.dna import in DampedBeliefReinforcement: {dnaImports}"

    # 2. Acoustic uncertainty bell calibration & Hallucination Firewall
    acVac = AcousticGrayZoneResult(
        midiPitch=64, tSec=2.1, durSec=0.12, channel="veto_silence", passesAcoustic=False,
        zScore=0.0, marginS0=-12.0, bmrDb=0.0, cohS4=0.0, medSnrDb=0.0, atkJumpDb=0.0,
        eigenDeltaDb=0.0, frameRmsRelDb=-40.0, reason="vacuum",
    )
    acLoud = AcousticGrayZoneResult(
        midiPitch=64, tSec=2.1, durSec=0.12, channel="A1_signal", passesAcoustic=True,
        zScore=3.5, marginS0=8.5, bmrDb=0.0, cohS4=0.9, medSnrDb=14.0, atkJumpDb=8.0,
        eigenDeltaDb=2.0, frameRmsRelDb=-1.0, reason="loud",
    )
    acGray = AcousticGrayZoneResult(
        midiPitch=64, tSec=2.1, durSec=0.12, channel="A1_signal", passesAcoustic=True,
        zScore=0.65, marginS0=-1.34, bmrDb=0.0, cohS4=0.65, medSnrDb=7.0, atkJumpDb=4.0,
        eigenDeltaDb=0.8, frameRmsRelDb=-4.0, reason="gray",
    )
    assert acousticUncertaintyBell(acVac) == 0.0
    assert acousticUncertaintyBell(acLoud) < 0.10
    assert acousticUncertaintyBell(acGray) > 0.95

    # 3. DNA bias strictly clipped to [-1.20, +1.20] and == 0.0 in vacuum
    assert DNA_LOG_ODDS_CAP == pytest.approx(1.20, abs=1e-9)
    assert computeBoundedDnaBias(acVac, 1.0, 99.0) == 0.0
    assert computeBoundedDnaBias(acGray, 1.0, 50.0) == pytest.approx(1.20, abs=1e-9)
    assert computeBoundedDnaBias(acGray, 1.0, -50.0) == pytest.approx(-1.20, abs=1e-9)

    # 4. Run end-to-end BP with DNA bias: vacuum still invents 0 notes, gray-zone gets bounded lift, contraction < 1.0
    g = _makeGraph(nBars=4, notesPerBar=25)
    arb = _makeArb()
    propGray = GapWitnessProposal(2, 0, 1, "piano_rh", 64, 2.10, 0.12, "S1_subset4", 3, 0, (1, 3, 4), 0, 0.72, "gray")
    with StateTensor.openRun("b5_05b_bp", scratchRoot=tmp_path) as z:
        with patch("engine.coupled.DampedBeliefReinforcement.queryAcousticGrayZone", return_value=acVac):
            outVac = runDampedBeliefReinforcement(
                g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=[propGray],
                dnaAlphaBar=1.0, dnaBarAlphas={2: 1.0}, dnaPitchLogPriors={(2, 64): 50.0},
            )
        assert outVac.decisions == []

        with patch("engine.coupled.DampedBeliefReinforcement.queryAcousticGrayZone", return_value=acGray):
            outNoDna = runDampedBeliefReinforcement(
                g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=[propGray],
            )
            outWithDna = runDampedBeliefReinforcement(
                g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=[propGray],
                dnaAlphaBar=0.80, dnaBarAlphas={2: 0.80}, dnaPitchLogPriors={(2, 64): 1.50},
            )
        assert outWithDna.maxContractionRatio < 1.0
        assert len(outWithDna.decisions) == 1
        assert len(outNoDna.decisions) == 1
        assert outWithDna.decisions[0].finalLogOdds > outNoDna.decisions[0].finalLogOdds


def test_b5b_03_soft_dna_summary_leaf_wiring_zero_dna_imports(tmp_path: Path) -> None:
    """[B5B-03] runDampedBeliefReinforcement reads SoftDnaSummary from SchemaBase (0 engine.dna imports)."""
    from engine.SchemaBase import SoftDnaSummary

    g = _makeGraph(nBars=4, notesPerBar=25)
    arb = _makeArb()
    propGray = GapWitnessProposal(2, 0, 1, "piano_rh", 64, 2.10, 0.12, "S1_subset4", 3, 0, (1, 3, 4), 0, 0.72, "gray")
    acGray = AcousticGrayZoneResult(
        midiPitch=64, tSec=2.1, durSec=0.12, channel="A1_signal", passesAcoustic=True,
        zScore=0.65, marginS0=-1.34, bmrDb=0.0, cohS4=0.65, medSnrDb=7.0, atkJumpDb=4.0,
        eigenDeltaDb=0.8, frameRmsRelDb=-4.0, reason="gray",
    )
    soft = SoftDnaSummary(dominantStyle="chopin", alphaBar=0.80, chromaticTolerance=0.52, barAlphas={2: 0.80}, barStyles={2: "chopin"})
    with StateTensor.openRun("b5b_03_soft", scratchRoot=tmp_path) as z:
        with patch("engine.coupled.DampedBeliefReinforcement.queryAcousticGrayZone", return_value=acGray):
            outScalar = runDampedBeliefReinforcement(
                g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=[propGray],
                dnaAlphaBar=0.80, dnaBarAlphas={2: 0.80}, dnaPitchLogPriors={(2, 64): 1.50},
            )
            outSoft = runDampedBeliefReinforcement(
                g, arb, stateTensor=z, totalMeasures=4, proposalsOverride=[propGray],
                softDna=soft, dnaPitchLogPriors={(2, 64): 1.50},
            )
    assert len(outSoft.decisions) == 1
    assert outSoft.decisions[0].finalLogOdds == pytest.approx(outScalar.decisions[0].finalLogOdds, abs=1e-9)
    assert outSoft.maxContractionRatio < 1.0



