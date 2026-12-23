from __future__ import annotations

import math
from pathlib import Path
import warnings

import numpy as np
import pytest
from scipy.linalg import LinAlgWarning
from scipy.optimize import nnls

from engine.calibration.DeTailStore import DeTailStore, MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import DeTailRecord, NoteEvent
import engine.synthesis.BusPhysics as bp
from engine.synthesis.BusModels import FrozenBarNuisanceState
from engine.synthesis.BusPhysics import (
    _fitBarEqTiltDb,
    _makeEqGainCurve,
    _solveGramNnls3x3,
    _solveSmallNnls,
    evaluateFrozenNuisanceResidual,
)


def _buildSyntheticBasis(dbPath: Path, cqtCfg: CQTConfig) -> MultiDynamicBasis:
    store = DeTailStore(dbPath)
    nBins = int(cqtCfg.nBins)
    items: list[tuple[DeTailRecord, np.ndarray, np.ndarray]] = []
    for pitch in (60, 67, 72, 84):
        f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
        baseBin = int(round((pitch - int(cqtCfg.fminMidi)) * (cqtCfg.binsPerOctave / 12.0)))
        vec = np.zeros(nBins, dtype=np.float32)
        for mult, amp in ((1, 1.0), (2, 0.45)):
            hb = int(round(baseBin + cqtCfg.binsPerOctave * math.log2(mult)))
            for off, w in ((-1, 0.25), (0, 1.0), (1, 0.25)):
                if 0 <= hb + off < nBins:
                    vec[hb + off] += float(amp * w)
        nrm = float(np.linalg.norm(vec))
        if nrm > 0.0:
            vec /= nrm
        rec = DeTailRecord(
            instrumentId="piano_rh",
            midiPitch=pitch,
            dynamic="mf",
            sampleRate=cqtCfg.sampleRate,
            nCqtBins=nBins,
            spectralCentroidHz=f0 * 1.2,
            attackRms=0.2,
            sustainRms=0.15,
            sustainCqtNorm=1.0,
            tailDecaySec=0.35,
        )
        items.append((rec, vec, (vec * 0.6).astype(np.float32)))
    store.upsertMany("solo_piano", items)
    return store.loadMultiDynamicBasis("solo_piano", ["piano_rh"], codecProfile="none", cqtCfg=cqtCfg)


def test_solve_gram_nnls_3x3_resolves_2x2_after_carry_clamp() -> None:
    """When `coeffs[2]` hits the `1.6` clamp, `(alpha, beta)` must be re-solved optimally."""
    rng = np.random.default_rng(42)
    xDry = np.abs(rng.normal(1.0, 0.2, size=(32, 16)))
    xTh = np.abs(rng.normal(0.5, 0.2, size=(32, 16)))
    xCarry = xDry + 0.03 * np.abs(rng.normal(0.0, 1.0, size=(32, 16)))
    y = 5.0 * xCarry

    alpha, beta, gamma, res = _solveSmallNnls(y, xDry, xTh, xCarry)
    assert gamma == pytest.approx(1.6, abs=1e-9)
    assert alpha > 2.5

    # Compare directly against exact constrained 2-var NNLS with gamma fixed at 1.6
    yRem = (y - 1.6 * xCarry).ravel()
    aMat = np.column_stack([xDry.ravel(), xTh.ravel()])
    solRef, normRef = nnls(aMat, yRem)
    resRef = float(normRef / (np.linalg.norm(y) + 1e-9))

    assert alpha == pytest.approx(float(solRef[0]), rel=1e-3, abs=1e-3)
    assert beta == pytest.approx(float(solRef[1]), rel=1e-3, abs=1e-3)
    assert res == pytest.approx(resRef, abs=1e-4)
    assert res < 0.05


def test_solve_gram_nnls_3x3_avoids_nullspace_explosion_and_guards_nan() -> None:
    """Rank-deficient/collinear Gram matrices must not blow up `rhs` or emit `LinAlgWarning`; NaN fails loud."""
    # Exact rank-1 Gram matrix with float32 ULP perturbation along null-space
    gRank1 = np.array(
        [[1e6, 1e6, 0.0], [1e6, 1e6, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    bPert = np.array([1e6 + 5e-7, 1e6 - 5e-7, 0.0], dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", LinAlgWarning)
        a, b, g, res = _solveGramNnls3x3(gRank1, bPert, yNorm2=1e6)
    assert not caught, f"Unexpected LinAlgWarning: {caught}"
    assert math.isfinite(a) and math.isfinite(b) and math.isfinite(g)
    assert a + b == pytest.approx(1.0, abs=1e-3)
    assert res < 1e-3

    # Near-collinear columns with float32 rounding
    rng = np.random.default_rng(7)
    x1 = np.abs(rng.normal(1.0, 0.3, size=(24, 12)))
    x2 = x1 + 1e-5 * np.abs(rng.normal(0.0, 1.0, size=(24, 12)))
    x3 = np.zeros_like(x1)
    y32 = x1.astype(np.float32).astype(np.float64)
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always", LinAlgWarning)
        a2, b2, g2, res2 = _solveSmallNnls(y32, x1, x2, x3)
    assert not caught2, f"Unexpected LinAlgWarning on near-collinear inputs: {caught2}"
    assert a2 + b2 == pytest.approx(1.0, abs=1e-3)
    assert res2 < 1e-3

    # Fail loud on NaN / Inf
    gBad = gRank1.copy()
    gBad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        _solveGramNnls3x3(gBad, bPert, yNorm2=1e6)
    with pytest.raises(ValueError):
        _solveGramNnls3x3(gRank1, np.array([float("inf"), 1.0, 0.0]), yNorm2=1e6)
    with pytest.raises(ValueError):
        _solveGramNnls3x3(gRank1, bPert, yNorm2=float("nan"))


def test_fit_bar_eq_tilt_db_exact_1x_and_rejects_single_note_hijack() -> None:
    """`_fitBarEqTiltDb` recovers exact 1.0x tilt dB (no 2.0x bias) and refuses single-note hijack."""
    nBins, nFrames = 264, 40
    weights = np.ones(nBins, dtype=np.float64)
    vHat = np.ones((nBins, nFrames), dtype=np.float64)

    for trueTilt in (-6.0, -4.0, 3.0, 4.0, 6.0):
        gain = _makeEqGainCurve(nBins, trueTilt)
        vObs = gain[:, None] * vHat
        est = _fitBarEqTiltDb(vObs, vHat, weights, maxTiltDb=8.0)
        assert est == pytest.approx(trueTilt, abs=0.05), f"Expected {trueTilt} dB, got {est} dB"

    # Single missing high note with zero broadband tilt must NOT hijack EQ tilt to +6 dB
    vHatSingle = np.zeros((nBins, nFrames), dtype=np.float64)
    vObsSingle = np.zeros((nBins, nFrames), dtype=np.float64)
    vHatSingle[60, :] = 1.0
    vObsSingle[60, :] = 1.0
    vObsSingle[200, :] = 1.0
    estHijack = _fitBarEqTiltDb(vObsSingle, vHatSingle, weights, maxTiltDb=6.0)
    assert abs(estHijack) < 0.25, f"Single missing note hijacked EQ tilt to {estHijack} dB"


def test_evaluate_frozen_nuisance_residual_diag0_whitening_not_inverted(tmp_path: Path) -> None:
    """`diag0` must whiten (`1/diag0`), not suppress missing-note detection by 2.6x."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 80
    multiBasis = _buildSyntheticBasis(tmp_path / "phys_cal.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=0.4, wetDryRatio=0.1, hfDampingRatio=0.8)
    weights = np.ones(F, dtype=np.float64)

    nC4 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.80, velocity=86)
    nC6 = NoteEvent(instrumentId="piano_rh", midiPitch=84, onsetSec=0.05, offsetSec=0.80, velocity=86)

    # Synthesize observed audio containing BOTH C4 (loud) and C6 (missing in Pass-1)
    frozenUnweighted = FrozenBarNuisanceState(
        measureNumber=1,
        startSec=0.0,
        endSec=1.0,
        alphaDry=1.0,
        betaHall=0.0,
        betaCarry=0.0,
        eqTiltDb=0.0,
        gainCurve=np.ones(F, dtype=np.float64),
        carryIn=np.zeros(F, dtype=np.float64),
        carryOut=np.zeros(F, dtype=np.float64),
        diag0=np.ones(F, dtype=np.float64),
        baselineResidual=0.2,
    )
    _, vObsBoth, _ = evaluateFrozenNuisanceResidual(
        [nC4, nC6], 0.0, np.ones((F, T), dtype=np.float64), weights, multiBasis, cqtCfg, hallProf, frozenUnweighted
    )
    # Pass-1 only had C4 -> high diag0 (2.0) on C4 bins, low diag0 (0.5) on missing C6 bins
    _, vHatC4Only, _ = evaluateFrozenNuisanceResidual(
        [nC4], 0.0, vObsBoth, weights, multiBasis, cqtCfg, hallProf, frozenUnweighted
    )
    binRms = np.sqrt(np.mean(vHatC4Only * vHatC4Only, axis=1) + 1e-8)
    diag0 = np.clip(binRms / (float(np.median(binRms)) + 1e-8), 0.5, 2.0)

    frozenWithDiag = FrozenBarNuisanceState(
        measureNumber=1,
        startSec=0.0,
        endSec=1.0,
        alphaDry=1.0,
        betaHall=0.0,
        betaCarry=0.0,
        eqTiltDb=0.0,
        gainCurve=np.ones(F, dtype=np.float64),
        carryIn=np.zeros(F, dtype=np.float64),
        carryOut=np.zeros(F, dtype=np.float64),
        diag0=diag0,
        baselineResidual=0.2,
    )

    rBaseUnw, _, _ = evaluateFrozenNuisanceResidual([nC4], 0.0, vObsBoth, weights, multiBasis, cqtCfg, hallProf, frozenUnweighted)
    rAddUnw, _, _ = evaluateFrozenNuisanceResidual([nC4, nC6], 0.0, vObsBoth, weights, multiBasis, cqtCfg, hallProf, frozenUnweighted)
    deltaUnw = rBaseUnw - rAddUnw

    rBaseDiag, _, _ = evaluateFrozenNuisanceResidual([nC4], 0.0, vObsBoth, weights, multiBasis, cqtCfg, hallProf, frozenWithDiag)
    rAddDiag, _, _ = evaluateFrozenNuisanceResidual([nC4, nC6], 0.0, vObsBoth, weights, multiBasis, cqtCfg, hallProf, frozenWithDiag)
    deltaDiag = rBaseDiag - rAddDiag

    assert deltaUnw > 0.1
    assert deltaDiag >= deltaUnw, f"diag0 inverted: suppressed missing-note gain ({deltaDiag:.4f} < {deltaUnw:.4f})"

    # Non-finite diag0 fails loud
    badDiag = diag0.copy()
    badDiag[0] = float("nan")
    frozenBad = FrozenBarNuisanceState(
        measureNumber=1, startSec=0.0, endSec=1.0, alphaDry=1.0, betaHall=0.0, betaCarry=0.0,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F), carryOut=np.zeros(F),
        diag0=badDiag, baselineResidual=0.2,
    )
    with pytest.raises(ValueError):
        evaluateFrozenNuisanceResidual([nC4], 0.0, vObsBoth, weights, multiBasis, cqtCfg, hallProf, frozenBad)


def test_evaluate_frozen_nuisance_residual_silent_bar_ghosts_and_unclipped_regression(tmp_path: Path) -> None:
    """Silent bar (`vObs==0`) must penalize ghost notes (>0), and regressions must not clip at 2.0."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 60
    multiBasis = _buildSyntheticBasis(tmp_path / "silent_cal.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=0.3, wetDryRatio=0.1, hfDampingRatio=0.8)
    weights = np.ones(F, dtype=np.float64)
    frozen = FrozenBarNuisanceState(
        measureNumber=1, startSec=0.0, endSec=1.0, alphaDry=1.0, betaHall=0.0, betaCarry=0.0,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F), carryOut=np.zeros(F),
        diag0=np.ones(F), baselineResidual=0.0,
    )

    vSilent = np.zeros((F, T), dtype=np.float64)
    ghosts1 = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.60, velocity=86)]
    ghosts10 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + (i % 3) * 6, onsetSec=0.05 * i, offsetSec=0.05 * i + 0.4, velocity=86)
        for i in range(10)
    ]

    rEmpty, _, _ = evaluateFrozenNuisanceResidual([], 0.0, vSilent, weights, multiBasis, cqtCfg, hallProf, frozen)
    r1, _, _ = evaluateFrozenNuisanceResidual(ghosts1, 0.0, vSilent, weights, multiBasis, cqtCfg, hallProf, frozen)
    r10, _, _ = evaluateFrozenNuisanceResidual(ghosts10, 0.0, vSilent, weights, multiBasis, cqtCfg, hallProf, frozen)
    assert rEmpty == 0.0
    assert r1 > 0.0
    assert r10 > r1

    # Quiet bar: 1 ghost vs 5 ghosts must distinguish above 2.0 (no clip at 2.0!)
    vQuiet = np.full((F, T), 1e-3, dtype=np.float64)
    rQuiet1, _, _ = evaluateFrozenNuisanceResidual(ghosts1, 0.0, vQuiet, weights, multiBasis, cqtCfg, hallProf, frozen)
    rQuiet5, _, _ = evaluateFrozenNuisanceResidual(ghosts10[:5], 0.0, vQuiet, weights, multiBasis, cqtCfg, hallProf, frozen)
    assert rQuiet1 > 2.0
    assert rQuiet5 > rQuiet1


def test_evaluate_frozen_nuisance_residual_skips_unused_gram_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`evaluateFrozenNuisanceResidual` must not call `_buildBarFactors` (skips 6 unused Gram blocks)."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 40
    multiBasis = _buildSyntheticBasis(tmp_path / "skip_gram.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=0.4, wetDryRatio=0.1, hfDampingRatio=0.8)
    weights = np.ones(F, dtype=np.float64)
    frozen = FrozenBarNuisanceState(
        measureNumber=1, startSec=0.0, endSec=1.0, alphaDry=1.0, betaHall=0.2, betaCarry=0.1,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F), carryOut=np.zeros(F),
        diag0=np.ones(F), baselineResidual=0.1,
    )
    notes = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.5, velocity=86)]
    vObs = np.full((F, T), 0.1, dtype=np.float64)

    def _failIfCalled(*_args, **_kwargs):
        raise AssertionError("_buildBarFactors must not be invoked by evaluateFrozenNuisanceResidual")

    monkeypatch.setattr(bp, "_buildBarFactors", _failIfCalled)
    rFrozen, vHat, carryOut = evaluateFrozenNuisanceResidual(
        notes, 0.0, vObs, weights, multiBasis, cqtCfg, hallProf, frozen
    )
    assert math.isfinite(rFrozen) and rFrozen >= 0.0
    assert vHat.shape == (F, T)
    assert carryOut.shape == (F,)


def test_template_lookup_isolates_instruments_no_flute_to_tuba_or_piano_fallback(tmp_path: Path) -> None:
    """Orchestral instruments must never steal another instrument via `pitchMaps` or fall back to `piano_rh`."""
    cqtCfg = CQTConfig()
    F = int(cqtCfg.nBins)
    store = DeTailStore(tmp_path / "orch_cal.sqlite")
    vec = np.zeros(F, dtype=np.float32)
    vec[117] = 1.0
    items = [
        (
            DeTailRecord(
                instrumentId="tuba", midiPitch=60, dynamic="mf", sampleRate=cqtCfg.sampleRate,
                nCqtBins=F, spectralCentroidHz=261.6, attackRms=0.2, sustainRms=0.2,
                sustainCqtNorm=3.5, tailDecaySec=1.2,
            ),
            vec,
            (vec * 0.8).astype(np.float32),
        ),
        (
            DeTailRecord(
                instrumentId="piano_rh", midiPitch=60, dynamic="mf", sampleRate=cqtCfg.sampleRate,
                nCqtBins=F, spectralCentroidHz=261.6, attackRms=0.2, sustainRms=0.2,
                sustainCqtNorm=2.5, tailDecaySec=0.9,
            ),
            vec,
            (vec * 0.5).astype(np.float32),
        ),
    ]
    store.upsertMany("full_orchestra", items)
    basis = store.loadMultiDynamicBasis("full_orchestra", ["tuba", "piano_rh"], codecProfile="none", cqtCfg=cqtCfg)

    # Flute must NOT steal tuba via pitchMaps
    assert bp._interpolateCalibratedTemplate(basis, "flute", 60, 86) is None

    # Single-layer anchor exactness: tuba calibrated at dynamic="p" (anchor velocity 54) -> norm stays 3.5 (not 0.6288x!)
    tubaP = (
        DeTailRecord(
            instrumentId="tuba", midiPitch=60, dynamic="p", sampleRate=cqtCfg.sampleRate,
            nCqtBins=F, spectralCentroidHz=261.6, attackRms=0.2, sustainRms=0.2,
            sustainCqtNorm=3.5, tailDecaySec=1.2,
        ),
        vec,
        (vec * 0.8).astype(np.float32),
    )
    tubaOnlyStore = DeTailStore(tmp_path / "tuba_p_only.sqlite")
    tubaOnlyStore.upsertMany("full_orchestra", [tubaP])
    tubaBasis = tubaOnlyStore.loadMultiDynamicBasis("full_orchestra", ["tuba"], codecProfile="none", cqtCfg=cqtCfg)
    assert bp._interpolateCalibratedTemplate(tubaBasis, "flute", 60, 54) is None
    tubaInterp = bp._interpolateCalibratedTemplate(tubaBasis, "tuba", 60, 54)
    assert tubaInterp is not None
    assert float(np.linalg.norm(tubaInterp[0])) == pytest.approx(3.5, rel=1e-3)

    # _buildBarFactors for flute must NOT hijack piano_rh (norm 2.5) or tuba (norm 3.5)
    hallProf = HallAcousticProfile(rt60Sec=0.8, wetDryRatio=0.2, hfDampingRatio=0.7)
    gammaF, hfCurve = bp._hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProf.rt60Sec, hallProf.hfDampingRatio)
    fluteNote = NoteEvent(instrumentId="flute", midiPitch=60, onsetSec=0.1, offsetSec=1.0, velocity=84)
    fac = bp._buildBarFactors(
        barNotes=[fluteNote], barStartSec=0.0, tBar=100, yW=np.zeros((F, 100)),
        weights=np.ones(F), gainCurve=np.ones(F), multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallProf, gammaF=gammaF, hfCurve=hfCurve,
    )
    assert float(np.linalg.norm(fac.uDryRaw[:, 0])) < 1.6, "Flute hijacked tuba or piano_rh calibrated template!"


def test_orchestra_sustain_envelope_no_piano_decay_or_hammer_spike(tmp_path: Path) -> None:
    """Sustained orchestral instruments (`flute`, `violin_1`, `cello`) must not get piano decay or 1.18x hammer spike."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 180
    basis = _buildSyntheticBasis(tmp_path / "env_cal.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=0.5, wetDryRatio=0.1, hfDampingRatio=0.8)
    gammaF, hfCurve = bp._hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProf.rt60Sec, hallProf.hfDampingRatio)

    for inst in ("flute", "violin_1", "cello"):
        note = NoteEvent(instrumentId=inst, midiPitch=96, onsetSec=0.0, offsetSec=2.0, velocity=84)
        fac = bp._buildBarFactors(
            barNotes=[note], barStartSec=0.0, tBar=T, yW=np.zeros((F, T)),
            weights=np.ones(F), gainCurve=np.ones(F), multiBasis=basis, cqtCfg=cqtCfg,
            hallProfile=hallProf, gammaF=gammaF, hfCurve=hfCurve,
        )
        env = fac.eDry[0, fac.noteF0[0] : fac.noteF1[0]]
        assert float(env[0]) <= 1.0 + 1e-6, f"{inst} received percussive hammer spike {env[0]}"
        assert float(env[-1]) >= 0.85 * float(env[0]), f"{inst} suffered piano string decay ({env[-1]:.3f})"

    # Piano retains hammer attack + natural string decay
    pianoNote = NoteEvent(instrumentId="piano_rh", midiPitch=96, onsetSec=0.0, offsetSec=2.0, velocity=84)
    facP = bp._buildBarFactors(
        barNotes=[pianoNote], barStartSec=0.0, tBar=T, yW=np.zeros((F, T)),
        weights=np.ones(F), gainCurve=np.ones(F), multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallProf, gammaF=gammaF, hfCurve=hfCurve,
    )
    envP = facP.eDry[0, facP.noteF0[0] : facP.noteF1[0]]
    assert float(envP[0]) > 1.1
    assert float(envP[-1]) < 0.25


def test_hall_reverb_includes_release_tail_carryout_continuity_and_lfilter_matrix(tmp_path: Path) -> None:
    """`eHall` must filter `eDry + eTail`, `carryOut` has zero 2x EQ seam jump, and `_causalExpFilterMatrix` matches exact IIR."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 100
    basis = _buildSyntheticBasis(tmp_path / "hall_cal.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=1.5, wetDryRatio=0.3, hfDampingRatio=0.7)
    gammaF, hfCurve = bp._hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProf.rt60Sec, hallProf.hfDampingRatio)

    # Short 50 ms note with release tail: eHall must exceed dry-only reverb
    shortNote = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.10, velocity=86)
    fac = bp._buildBarFactors(
        barNotes=[shortNote], barStartSec=0.0, tBar=T, yW=np.zeros((F, T)),
        weights=np.ones(F), gainCurve=np.ones(F), multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallProf, gammaF=gammaF, hfCurve=hfCurve,
    )
    gNote = float(gammaF[bp._midiToCqtBin(60, cqtCfg)])
    dryOnlyHall = bp._causalExpFilter1d(fac.eDry[0, :], gNote)
    assert float(np.max(fac.eHall[0, :])) > 1.5 * float(np.max(dryOnlyHall))

    # Carryover seam continuity across +6 dB (Bar 1) -> -6 dB (Bar 2): no 2.0x jump at treble bin
    gain1 = _makeEqGainCurve(F, +6.0)
    gain2 = _makeEqGainCurve(F, -6.0)
    vCarry1 = np.zeros((F, T), dtype=np.float64)
    vHat1, _, carryOut1 = bp._materializeSpecOutputs(
        fac, fac.sNominal, alpha=1.0, beta=0.8, gamma=0.0, gainCurve=gain1, vCarryRaw=vCarry1, gammaF=gammaF
    )
    vCarry2 = bp._buildCarryoverMatrix(carryOut1, gammaF, T)
    emptyFac = bp._buildBarFactors(
        barNotes=[], barStartSec=2.0, tBar=T, yW=np.zeros((F, T)),
        weights=np.ones(F), gainCurve=gain2, multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallProf, gammaF=gammaF, hfCurve=hfCurve,
    )
    vHat2, _, _ = bp._materializeSpecOutputs(
        emptyFac, emptyFac.sNominal, alpha=1.0, beta=0.8, gamma=1.0, gainCurve=gain2, vCarryRaw=vCarry2, gammaF=gammaF
    )
    # Bar 2 first frame must equal gammaF * carryOut1 (no gain2 rescaling!)
    np.testing.assert_allclose(vHat2[:, 0], gammaF * carryOut1, rtol=1e-10, atol=1e-12)
    # And carryOut1 must include gain1 scaling so Bar 1 -> Bar 2 transition has no 2.0x treble drop
    hiIdx = int(np.argmax(vHat1[:, -1]))
    assert vHat2[hiIdx, 0] / max(1e-12, vHat1[hiIdx, -1]) == pytest.approx(
        (gammaF[hiIdx] * carryOut1[hiIdx]) / max(1e-12, vHat1[hiIdx, -1]), rel=1e-6
    )
    # Verify gain1 was actually baked into carryOut1 (comparing +6 dB vs 0 dB gain1)
    _, _, carryOutFlat = bp._materializeSpecOutputs(
        fac, fac.sNominal, alpha=1.0, beta=0.8, gamma=0.0, gainCurve=np.ones(F), vCarryRaw=vCarry1, gammaF=gammaF
    )
    assert carryOut1[hiIdx] == pytest.approx(gain1[hiIdx] * carryOutFlat[hiIdx], rel=1e-6)

    # _causalExpFilterMatrix exact numerical match against reference recurrence
    rng = np.random.default_rng(11)
    vDry = np.abs(rng.normal(0.5, 0.2, size=(16, 48)))
    gVec = np.linspace(0.3, 0.95, 16, dtype=np.float64)
    ref = np.zeros_like(vDry)
    for t in range(vDry.shape[1]):
        ref[:, t] = (gVec * ref[:, t - 1] if t > 0 else 0.0) + (1.0 - gVec) * vDry[:, t]
    got = bp._causalExpFilterMatrix(vDry, gVec)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_hall_decay_per_bin_guards_dry_rt60_zero_nan_and_zero_frame_sec() -> None:
    """Dry audio `rt60Sec=0.0` must give `gammaF==0.0` (no 207ms floor); `NaN` and `frameSec<=0` fail loud."""
    gammaDry, hfDry = bp._hallDecayPerBin(64, 512 / 44100.0, rt60Sec=0.0, hfDampingRatio=0.7)
    np.testing.assert_allclose(gammaDry, 0.0, atol=1e-12)
    assert hfDry.shape == (64,)

    with pytest.raises(ValueError):
        bp._hallDecayPerBin(64, 512 / 44100.0, rt60Sec=float("nan"), hfDampingRatio=0.7)
    with pytest.raises(ValueError):
        bp._hallDecayPerBin(64, 512 / 44100.0, rt60Sec=1.0, hfDampingRatio=float("nan"))
    with pytest.raises(ValueError):
        bp._hallDecayPerBin(64, frameSec=0.0, rt60Sec=1.0, hfDampingRatio=0.7)


def test_bar_factors_carryover_and_midi_bin_edge_guards(tmp_path: Path) -> None:
    """Out-of-bar notes produce zero spikes, `tBar==0` keeps `noteF1==0`, carryover rejects negative/empty, `_midiToCqtBin >= 0`."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 172
    basis = _buildSyntheticBasis(tmp_path / "edge_cal.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=0.8, wetDryRatio=0.2, hfDampingRatio=0.7)
    gammaF, hfCurve = bp._hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProf.rt60Sec, hallProf.hfDampingRatio)

    # Out-of-bar notes in Bar [2.0..4.0 s] must NOT inject 1-frame 1.18x edge spikes
    nBefore = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=86)
    nAfter = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=4.5, offsetSec=5.0, velocity=86)
    facOut = bp._buildBarFactors(
        barNotes=[nBefore, nAfter], barStartSec=2.0, tBar=T, yW=np.zeros((F, T)),
        weights=np.ones(F), gainCurve=np.ones(F), multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallProf, gammaF=gammaF, hfCurve=hfCurve,
    )
    assert float(np.max(np.abs(facOut.eDry))) == 0.0
    assert float(np.max(np.abs(facOut.eHall))) == 0.0

    # tBar == 0 must NOT produce noteF1 > tBar
    nIn = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.5, velocity=86)
    facZero = bp._buildBarFactors(
        barNotes=[nIn], barStartSec=0.0, tBar=0, yW=np.zeros((F, 0)),
        weights=np.ones(F), gainCurve=np.ones(F), multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallProf, gammaF=gammaF, hfCurve=hfCurve,
    )
    assert int(facZero.noteF1[0]) == 0

    # Carryover empty F==0 and mixed negative/positive vector
    cEmpty = bp._buildCarryoverMatrix(np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 10)
    assert cEmpty.shape == (0, 10)
    cMixed = bp._buildCarryoverMatrix(np.array([-5.0, 1.0, 0.0]), np.array([0.8, 0.8, 0.8]), 5)
    assert float(np.min(cMixed)) >= 0.0
    assert float(cMixed[1, 0]) == pytest.approx(0.8)

    # _midiToCqtBin clamped >= 0 and follows hotDb when provided
    assert bp._midiToCqtBin(12, cqtCfg) == 0

    class _FakeHotDb:
        fminMidi = 36
        binsPerOctave = 24
        vCqt = np.zeros((120, 10), dtype=np.float64)

    assert bp._midiToCqtBin(48, cqtCfg, hotDb=_FakeHotDb()) == 24


def test_tpl_cache_key_isolates_hall_hf_damping(tmp_path: Path) -> None:
    """Shared `tplCache` must key by hall HF damping so synthetic `uT = uS * hfCurve` never leaks stale profiles."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 40
    basis = _buildSyntheticBasis(tmp_path / "cache_cal.sqlite", cqtCfg)
    sharedCache: dict = {}
    note = NoteEvent(instrumentId="flute", midiPitch=75, onsetSec=0.05, offsetSec=0.4, velocity=84)

    hallDry = HallAcousticProfile(rt60Sec=0.8, wetDryRatio=0.2, hfDampingRatio=1.0)
    g1, hf1 = bp._hallDecayPerBin(F, cqtCfg.frameDurationSec, hallDry.rt60Sec, hallDry.hfDampingRatio)
    facDry = bp._buildBarFactors(
        barNotes=[note], barStartSec=0.0, tBar=T, yW=np.zeros((F, T)),
        weights=np.ones(F), gainCurve=np.ones(F), multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallDry, gammaF=g1, hfCurve=hf1, tplCache=sharedCache,
    )

    hallDark = HallAcousticProfile(rt60Sec=0.8, wetDryRatio=0.2, hfDampingRatio=0.25)
    g2, hf2 = bp._hallDecayPerBin(F, cqtCfg.frameDurationSec, hallDark.rt60Sec, hallDark.hfDampingRatio)
    facDark = bp._buildBarFactors(
        barNotes=[note], barStartSec=0.0, tBar=T, yW=np.zeros((F, T)),
        weights=np.ones(F), gainCurve=np.ones(F), multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallDark, gammaF=g2, hfCurve=hf2, tplCache=sharedCache,
    )
    assert not np.allclose(facDry.uTailRaw[:, 0], facDark.uTailRaw[:, 0])


def test_rf2b3_06_dry_studio_rt60_zero_gives_zero_hall_envelope_and_exact_nnls(tmp_path: Path) -> None:
    """[RF2B3-06] Dry studio `rt60Sec=0.0` must produce `eHall == 0.0` and exact NNLS `alpha=1.0, beta=1.0, res<1e-6`."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 60
    basis = _buildSyntheticBasis(tmp_path / "dry_studio.sqlite", cqtCfg)
    gammaF, hfCurve = bp._hallDecayPerBin(F, cqtCfg.frameDurationSec, 0.0, 1.0)
    note = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.35, velocity=86)

    _, _, eDry, eTail, eHall = bp._computeNoteEnvelopes(
        note, barStartSec=0.0, tBar=T, fsec=cqtCfg.frameDurationSec, tailDecaySec=0.35, gammaF=gammaF, cqtCfg=cqtCfg,
    )
    assert float(np.max(np.abs(eHall))) == 0.0, f"Dry studio rt60=0.0 leaked non-zero hall envelope: max={np.max(eHall)}"
    assert float(np.max(eDry)) > 0.0 and float(np.max(eTail)) > 0.0

    weights = np.ones(F, dtype=np.float64)
    fac = bp._buildBarFactors(
        barNotes=[note], barStartSec=0.0, tBar=T, yW=np.zeros((F, T)),
        weights=weights, gainCurve=np.ones(F), multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=None, gammaF=gammaF, hfCurve=hfCurve,
    )
    vDry = fac.uDry @ fac.eDry
    vTail = fac.uTail @ fac.eTail
    vTh = vTail + (fac.uHall @ fac.eHall)
    vObs = 1.0 * vDry + 1.0 * vTail
    alpha, beta, gamma, res = _solveSmallNnls(vObs, vDry, vTh, np.zeros_like(vObs))
    assert alpha == pytest.approx(1.0, abs=1e-5)
    assert beta == pytest.approx(1.0, abs=1e-5)
    assert gamma == pytest.approx(0.0, abs=1e-6)
    assert res < 1e-6, f"Dry studio NNLS failed exact recovery: res={res:.6f}"


def test_rf2b3_07_evaluate_frozen_nuisance_rejects_diag0_len_mismatch_and_nonfinite_inputs(tmp_path: Path) -> None:
    """[RF2B3-07] `evaluateFrozenNuisanceResidual` must reject `len(diag0) != F` and non-finite `vObsBar`/`weights`."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 30
    basis = _buildSyntheticBasis(tmp_path / "rf2b3_07.sqlite", cqtCfg)
    hall = HallAcousticProfile(rt60Sec=0.4, wetDryRatio=0.1, hfDampingRatio=0.8)
    weights = np.ones(F, dtype=np.float64)
    vObs = np.full((F, T), 0.1, dtype=np.float64)
    notes = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.35, velocity=86)]

    frozenBadDiagLen = FrozenBarNuisanceState(
        measureNumber=1, startSec=0.0, endSec=1.0, alphaDry=1.0, betaHall=0.1, betaCarry=0.0,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F), carryOut=np.zeros(F),
        diag0=np.ones(10, dtype=np.float64), baselineResidual=0.1,
    )
    with pytest.raises(ValueError, match="diag0"):
        evaluateFrozenNuisanceResidual(notes, 0.0, vObs, weights, basis, cqtCfg, hall, frozenBadDiagLen)

    frozenOk = FrozenBarNuisanceState(
        measureNumber=1, startSec=0.0, endSec=1.0, alphaDry=1.0, betaHall=0.1, betaCarry=0.0,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F), carryOut=np.zeros(F),
        diag0=np.ones(F, dtype=np.float64), baselineResidual=0.1,
    )
    vObsNan = vObs.copy()
    vObsNan[0, 0] = float("nan")
    with pytest.raises(ValueError):
        evaluateFrozenNuisanceResidual(notes, 0.0, vObsNan, weights, basis, cqtCfg, hall, frozenOk)

    wInf = weights.copy()
    wInf[5] = float("inf")
    with pytest.raises(ValueError):
        evaluateFrozenNuisanceResidual(notes, 0.0, vObs, wInf, basis, cqtCfg, hall, frozenOk)
