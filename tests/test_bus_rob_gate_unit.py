from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from engine.calibration.DeTailStore import DeTailStore, MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import DeTailRecord, NoteEvent
from engine.synthesis.BusModels import FrozenBarNuisanceState, RobConfig
from engine.synthesis.BusPhysics import evaluateFrozenNuisanceResidual
from engine.synthesis.BusRobGate import (
    computeJRob,
    computeMicroFluxResidual,
    evaluateRob4Gate,
)


def _fakeHotDb(
    flux: np.ndarray,
    dt: float = 256 / 44100.0,
    jumpDb: float = 8.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        pitchAttackFlux=flux,
        microFrameDurationSec=dt,
        pitchAttackJumpDb=lambda _p, _t: jumpDb,
    )


def _buildBasis(dbPath: Path, cqtCfg: CQTConfig) -> MultiDynamicBasis:
    store = DeTailStore(dbPath)
    nBins = int(cqtCfg.nBins)
    items: list[tuple[DeTailRecord, np.ndarray, np.ndarray]] = []
    for pitch in (60, 67, 72):
        f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
        baseBin = int(round((pitch - int(cqtCfg.fminMidi)) * (cqtCfg.binsPerOctave / 12.0)))
        vec = np.zeros(nBins, dtype=np.float32)
        for mult, amp in ((1, 1.0), (2, 0.45)):
            hb = int(round(baseBin + cqtCfg.binsPerOctave * math.log2(mult)))
            if 0 <= hb < nBins:
                vec[hb] = float(amp)
        vec /= float(np.linalg.norm(vec)) + 1e-9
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
            tailDecaySec=0.45,
        )
        items.append((rec, vec, (vec * 0.6).astype(np.float32)))
    store.upsertMany("solo_piano", items)
    return store.loadMultiDynamicBasis("solo_piano", ["piano_rh"], codecProfile="none", cqtCfg=cqtCfg)


def test_compute_j_rob_rewards_valid_s0_note_and_penalizes_hallucinations() -> None:
    """Adding a positive-`S_0` note must lower `J_ROB`; adding 5 unverified hallucinations must raise `J_ROB`."""
    dt = 256 / 44100.0
    flux = np.zeros((88, 350), dtype=np.float32)
    robCfg = RobConfig(lambdaFlux=0.0, lambdaMdl=0.015, lambdaCrf=0.025, tauS0Floor=4.0)
    hotDb = _fakeHotDb(flux, dt=dt)

    # Case 1a: 5 notes with s0=+4.0, add 1 strong valid note with s0=+12.0 -> mean S_0 rises enough to beat MDL
    base5 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + i, onsetSec=0.2 * (i + 1), offsetSec=0.2 * (i + 1) + 0.3, velocity=86)
        for i in range(5)
    ]
    addedValid = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=1.4, offsetSec=1.8, velocity=86)
    s0Map1 = {(n.midiPitch, int(round(n.onsetSec / 0.025))): 4.0 for n in base5}
    s0Map1[(72, int(round(1.4 / 0.025)))] = 12.0

    jBefore = computeJRob(base5, 0.0, 2.0, 0.20, hotDb, s0Map1, robCfg)
    jAfter = computeJRob(base5 + [addedValid], 0.0, 2.0, 0.20, hotDb, s0Map1, robCfg)
    assert jAfter < jBefore, f"Adding valid strong s0=+12.0 note was penalized: {jBefore:.5f} -> {jAfter:.5f}"

    # Case 1b: 5 valid notes (s0=+4.0), add 5 hallucinated notes (s0=None) -> strongly raises J_ROB
    halluc5 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=70 + i, onsetSec=0.4 + 0.2 * i, offsetSec=0.7 + 0.2 * i, velocity=86)
        for i in range(5)
    ]
    jHalluc = computeJRob(base5 + halluc5, 0.0, 2.0, 0.20, hotDb, s0Map1, robCfg)
    assert jHalluc > jBefore, f"Adding 5 hallucinations was rewarded: {jBefore:.5f} -> {jHalluc:.5f}"

    # Non-finite rCqtFrozen fails loud
    with pytest.raises(ValueError):
        computeJRob(base5, 0.0, 2.0, float("nan"), hotDb, s0Map1, robCfg)


def test_compute_micro_flux_residual_two_sided_smooth_and_guards_zero_dt() -> None:
    """`computeMicroFluxResidual` penalizes 80 ghosts, has no 1e-6 cliff, and guards `dt == 0.0`."""
    dt = 256 / 44100.0
    flux = np.zeros((88, 350), dtype=np.float32)
    c4Idx = 60 - 21
    fC4 = int(round(0.5 / dt))
    flux[c4Idx, fC4] = 10.0
    hotDb = _fakeHotDb(flux, dt=dt)

    trueNote = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.5, offsetSec=1.0, velocity=86)]
    ghosts80 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=24 + (i % 70), onsetSec=0.05 + 0.02 * i, offsetSec=0.25 + 0.02 * i, velocity=80)
        for i in range(80)
        if 24 + (i % 70) != 60
    ]
    rTrue = computeMicroFluxResidual(trueNote, 0.0, 2.0, hotDb)
    rGhosts = computeMicroFluxResidual(trueNote + ghosts80, 0.0, 2.0, hotDb)
    assert rTrue < 0.05
    assert rGhosts > 0.35, f"80 hallucinated notes escaped micro-flux penalty: rGhosts={rGhosts:.6f}"

    # Smoothness across obsNorm = 0.9e-6 vs 1.1e-6 (no 1.0 -> 0.0009 discontinuity cliff!)
    fluxLo = np.zeros((88, 350), dtype=np.float32)
    fluxHi = np.zeros((88, 350), dtype=np.float32)
    notes10 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=40 + i, onsetSec=0.1 * (i + 1), offsetSec=0.1 * (i + 1) + 0.2, velocity=80)
        for i in range(10)
    ]
    for n in notes10:
        fluxLo[n.midiPitch - 21, int(round(n.onsetSec / dt))] = 0.9e-6 / math.sqrt(10.0)
        fluxHi[n.midiPitch - 21, int(round(n.onsetSec / dt))] = 1.1e-6 / math.sqrt(10.0)
    rLo = computeMicroFluxResidual(notes10, 0.0, 2.0, _fakeHotDb(fluxLo, dt=dt))
    rHi = computeMicroFluxResidual(notes10, 0.0, 2.0, _fakeHotDb(fluxHi, dt=dt))
    assert abs(rLo - rHi) < 0.05, f"Discontinuity cliff at obsNorm=1e-6: {rLo:.4f} vs {rHi:.4f}"

    # Guard dt == 0.0 and inverted bar span
    with pytest.raises(ValueError):
        computeMicroFluxResidual(trueNote, 0.0, 2.0, _fakeHotDb(flux, dt=0.0))
    with pytest.raises(ValueError):
        computeMicroFluxResidual(trueNote, 2.0, 1.0, hotDb)


def test_gate4_scale_parity_identical_bar_never_rejected(tmp_path: Path) -> None:
    """Gate G4 must compare `carryOutSpec` vs `carryOutBase` (both `s=1.0`), so `spec==base` gives `regression==0.0`."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 90
    basis = _buildBasis(tmp_path / "g4_parity.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=1.5, wetDryRatio=0.35, hfDampingRatio=0.75)
    weights = np.ones(F, dtype=np.float64)
    nLate = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.6, offsetSec=1.0, velocity=95)

    # Synthesize Bar 1 and Bar 2 where frozenState.carryOut came from KM sFinal=0.35 (different from s=1.0!)
    frozenInit = FrozenBarNuisanceState(
        measureNumber=1, startSec=0.0, endSec=1.0, alphaDry=1.0, betaHall=0.5, betaCarry=0.0,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F), carryOut=np.zeros(F),
        diag0=np.ones(F), baselineResidual=0.0,
    )
    _, vObs1, carryNominal = evaluateFrozenNuisanceResidual(
        [nLate], 0.0, np.ones((F, T)), weights, basis, cqtCfg, hallProf, frozenInit
    )
    # Simulate KM sFinal = 0.35 carryOut stored in frozenState (scaled differently from nominal!)
    frozenBar1 = FrozenBarNuisanceState(
        measureNumber=1, startSec=0.0, endSec=1.0, alphaDry=1.0, betaHall=0.5, betaCarry=0.0,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F), carryOut=0.35 * carryNominal,
        diag0=np.ones(F), baselineResidual=0.0,
    )
    frozenBar2 = FrozenBarNuisanceState(
        measureNumber=2, startSec=1.0, endSec=2.0, alphaDry=1.0, betaHall=0.5, betaCarry=1.0,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=0.35 * carryNominal, carryOut=np.zeros(F),
        diag0=np.ones(F), baselineResidual=0.0,
    )
    _, vObs2, _ = evaluateFrozenNuisanceResidual(
        [], 1.0, np.ones((F, T)), weights, basis, cqtCfg, hallProf, frozenBar2, carryVecOverride=0.35 * carryNominal
    )
    hotDb = _fakeHotDb(np.zeros((88, 350), dtype=np.float32))
    robCfg = RobConfig(carryRt60Min=0.8)

    # Identical bar (specNotes == baseNotes) MUST pass G4 with 0.0 regression!
    verdict, _ = evaluateRob4Gate(
        baseNotes=[nLate], specNotes=[nLate], barStartSec=0.0, barEndSec=1.0,
        vObsBar=vObs1, weights=weights, hotDb=hotDb, multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallProf, frozenState=frozenBar1,
        nextBarContext=([], vObs2, frozenBar2), robCfg=robCfg,
    )
    assert verdict.g4CarryInPass is True
    assert verdict.nextBarRegression == 0.0


def test_nan_guards_reject_across_g2_g4_and_r_cqt_frozen(tmp_path: Path) -> None:
    """`NaN` in `pitchAttackJumpDb`, `vObsNext` (G4), or `vObsBar` (`rCqtFrozen`) must NEVER bypass ROB gates."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 90
    basis = _buildBasis(tmp_path / "nan_gates.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=1.2, wetDryRatio=0.25, hfDampingRatio=0.75)
    weights = np.ones(F, dtype=np.float64)
    n0 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.7, velocity=86)
    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.2, offsetSec=0.8, velocity=86)
    frozen1 = FrozenBarNuisanceState(
        measureNumber=1, startSec=0.0, endSec=1.0, alphaDry=1.0, betaHall=0.3, betaCarry=0.0,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F), carryOut=np.zeros(F),
        diag0=np.ones(F), baselineResidual=0.1,
    )
    _, vObsBoth, _ = evaluateFrozenNuisanceResidual(
        [n0, n1], 0.0, np.ones((F, T)), weights, basis, cqtCfg, hallProf, frozen1
    )

    # 1. NaN pitchAttackJumpDb on added note -> G2 must reject (NOT pass via NaN < tauFluxDb == False!)
    hotNanJump = _fakeHotDb(np.zeros((88, 350), dtype=np.float32), jumpDb=float("nan"))
    vG2, _ = evaluateRob4Gate(
        baseNotes=[n0], specNotes=[n0, n1], barStartSec=0.0, barEndSec=1.0,
        vObsBar=vObsBoth, weights=weights, hotDb=hotNanJump, multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallProf, frozenState=frozen1, robCfg=RobConfig(carryRt60Min=0.8),
    )
    assert vG2.g2NarrowbandPass is False and vG2.committed is False

    # 2. NaN in vObsNext -> G4 must reject (NOT pass via max(0.0, NaN) == 0.0!)
    vObsNextNan = np.ones((F, T), dtype=np.float64)
    vObsNextNan[0, 0] = float("nan")
    frozen2 = FrozenBarNuisanceState(
        measureNumber=2, startSec=1.0, endSec=2.0, alphaDry=1.0, betaHall=0.3, betaCarry=0.5,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F), carryOut=np.zeros(F),
        diag0=np.ones(F), baselineResidual=0.1,
    )
    hotOk = _fakeHotDb(np.zeros((88, 350), dtype=np.float32), jumpDb=10.0)
    vG4, _ = evaluateRob4Gate(
        baseNotes=[n0], specNotes=[n0, n1], barStartSec=0.0, barEndSec=1.0,
        vObsBar=vObsBoth, weights=weights, hotDb=hotOk, multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallProf, frozenState=frozen1,
        nextBarContext=([], vObsNextNan, frozen2), robCfg=RobConfig(carryRt60Min=0.8),
    )
    assert vG4.g4CarryInPass is False and vG4.committed is False

    # 3. NaN in vObsBar -> fails loud with ValueError
    vObsBarNan = vObsBoth.copy()
    vObsBarNan[0, 0] = float("nan")
    with pytest.raises(ValueError):
        evaluateRob4Gate(
            baseNotes=[n0], specNotes=[n0, n1], barStartSec=0.0, barEndSec=1.0,
            vObsBar=vObsBarNan, weights=weights, hotDb=hotOk, multiBasis=basis, cqtCfg=cqtCfg,
            hallProfile=hallProf, frozenState=frozen1, robCfg=RobConfig(carryRt60Min=0.8),
        )


def test_diff_bar_notes_detects_inst_offset_vel_voice_and_nearest_match() -> None:
    """`_diffBarNotes` detects inst/offset/vel/voice changes and matches by nearest onset (not greedy first-match)."""
    from engine.synthesis.BusRobGate import _diffBarNotes

    # 1. Instrument/duration/velocity mutation at identical pitch & onset must NOT bypass Gate G2
    nFlute = NoteEvent(instrumentId="flute", midiPitch=60, onsetSec=0.5, offsetSec=0.55, velocity=20, rawVelocity=20)
    nTuba = NoteEvent(instrumentId="tuba", midiPitch=60, onsetSec=0.5, offsetSec=2.50, velocity=127, rawVelocity=127)
    dPlus, dMinus = _diffBarNotes([nFlute], [nTuba])
    assert len(dPlus) == 1 and len(dMinus) == 1

    # 2. Voice mutation must be detected
    nV1 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.5, offsetSec=1.0, velocity=80, voice=1)
    nV2 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.5, offsetSec=1.0, velocity=80, voice=2)
    dPlusV, dMinusV = _diffBarNotes([nV1], [nV2])
    assert len(dPlusV) == 1 and len(dMinusV) == 1

    # 3. Nearest-onset matching prevents false diff on [1.000, 1.030] vs [1.030, 0.970]
    bA = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.000, offsetSec=1.200, velocity=80)
    bB = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.030, offsetSec=1.230, velocity=80)
    sA = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.030, offsetSec=1.230, velocity=80)
    sB = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.970, offsetSec=1.170, velocity=80)
    dPlusM, dMinusM = _diffBarNotes([bA, bB], [sA, sB])
    assert dPlusM == [] and dMinusM == []


def test_hash_bar_notes_tracks_raw_velocity_voice_articulation_not_dead_velocity() -> None:
    """`hashBarNotes` must hash `rawVelocity`, `voice`, `articulation` and ignore acoustically dead `velocity` drift."""
    from engine.synthesis.BusRobGate import hashBarNotes

    nBase = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.5, offsetSec=1.0, velocity=80, rawVelocity=80, voice=1, articulation="none")
    nRawDiff = nBase.model_copy(update={"rawVelocity": 115})
    nVoiceDiff = nBase.model_copy(update={"voice": 2})
    nArtDiff = nBase.model_copy(update={"articulation": "staccato"})
    nDeadVel = nBase.model_copy(update={"velocity": 81})  # rawVelocity stays 80

    assert hashBarNotes([nBase]) != hashBarNotes([nRawDiff])
    assert hashBarNotes([nBase]) != hashBarNotes([nVoiceDiff])
    assert hashBarNotes([nBase]) != hashBarNotes([nArtDiff])
    assert hashBarNotes([nBase]) == hashBarNotes([nDeadVel])


def test_gate3_playability_fixes_all_5_bugs() -> None:
    """Gate G3 enforces range (`preset=None` & unknown inst), `<=5` fingers, held-note span, per-inst restrike, & nested overlap."""
    from engine.Config import loadPreset
    from engine.synthesis.BusRobGate import _checkGate3Playability

    hotLowJump = _fakeHotDb(np.zeros((88, 350), dtype=np.float32), jumpDb=0.5)
    robCfg = RobConfig(maxHandSpanSemitones=16, minFragmentGapSec=0.035, tauFluxDb=3.0)

    # 1a. Violin C1 (MIDI 24) rejected even when preset=None
    vBad = [NoteEvent(instrumentId="violin_1", midiPitch=24, onsetSec=0.1, offsetSec=0.8, velocity=80)]
    okRange, _ = _checkGate3Playability([], vBad, hotLowJump, None, robCfg)
    assert okRange is False

    # 1b. Unknown instrument rejected when preset is supplied
    preset = loadPreset("solo_piano")
    bogus = [NoteEvent(instrumentId="bogus_inst", midiPitch=60, onsetSec=0.1, offsetSec=0.8, velocity=80)]
    okBogus, _ = _checkGate3Playability([], bogus, hotLowJump, preset, robCfg)
    assert okBogus is False

    # 2. >5 simultaneous fingers in one hand rejected
    sixFingers = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + 2 * i, onsetSec=0.2, offsetSec=0.8, velocity=80)
        for i in range(6)
    ]
    okFingers, msgFingers = _checkGate3Playability([], sixFingers, hotLowJump, preset, robCfg)
    assert okFingers is False and "finger" in msgFingers

    # 3a. Held-note span (C3 held [0..1.5], G5 struck at 0.5 -> 31 st) rejected
    nHeld = NoteEvent(instrumentId="piano_rh", midiPitch=48, onsetSec=0.0, offsetSec=1.5, velocity=80)
    nHigh = NoteEvent(instrumentId="piano_rh", midiPitch=79, onsetSec=0.5, offsetSec=1.0, velocity=80)
    okHeld, msgHeld = _checkGate3Playability([nHeld], [nHeld, nHigh], hotLowJump, preset, robCfg)
    assert okHeld is False and "hand_span" in msgHeld

    # 3b. Global-max loophole closed: base has 1 18-st chord, spec adds a 2nd 18-st chord -> rejected
    c1a = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.4, velocity=80)
    c1b = NoteEvent(instrumentId="piano_rh", midiPitch=78, onsetSec=0.0, offsetSec=0.4, velocity=80)
    c2a = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.8, offsetSec=1.2, velocity=80)
    c2b = NoteEvent(instrumentId="piano_rh", midiPitch=78, onsetSec=0.8, offsetSec=1.2, velocity=80)
    okDupWide, _ = _checkGate3Playability([c1a, c1b], [c1a, c1b, c2a, c2b], hotLowJump, preset, robCfg)
    assert okDupWide is False

    # 4. Cross-instrument flute C5 [0..0.50] then violin C5 [0.51..1.00] MUST PASS
    fNote = NoteEvent(instrumentId="flute", midiPitch=72, onsetSec=0.0, offsetSec=0.50, velocity=80)
    vNote = NoteEvent(instrumentId="violin_1", midiPitch=72, onsetSec=0.51, offsetSec=1.00, velocity=80)
    okCross, _ = _checkGate3Playability([fNote], [fNote, vNote], hotLowJump, None, robCfg)
    assert okCross is True

    # 5a. Nested overlap ([0..1.5], [0.2..0.3], added [0.8..1.2] same pitch+inst) MUST REJECT
    nLong = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.5, velocity=80)
    nShort = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.2, offsetSec=0.3, velocity=80)
    nNest = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.8, offsetSec=1.2, velocity=80)
    okNest, _ = _checkGate3Playability([nLong, nShort], [nLong, nShort, nNest], hotLowJump, preset, robCfg)
    assert okNest is False

    # 5b. Shifting an existing short-gap restrike by +14 ms (1.012 -> 1.026) MUST PASS (no bucket false fragmentation!)
    nPre = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.500, offsetSec=0.995, velocity=80)
    nRestBase = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.012, offsetSec=1.400, velocity=80)
    nRestShift = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.026, offsetSec=1.400, velocity=80)
    okShift, _ = _checkGate3Playability([nPre, nRestBase], [nPre, nRestShift], hotLowJump, preset, robCfg)
    assert okShift is True


def test_local_narrowband_codec_weights_and_unbiased_s0_lookup() -> None:
    """`_localNarrowbandError` applies codec `weights`, and `_noteS0Lookup` picks nearest bucket without `-1` bias."""
    from engine.synthesis.BusRobGate import _localNarrowbandError, _noteS0Lookup

    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 40
    n = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.5, velocity=80)
    vObs = np.ones((F, T), dtype=np.float64)
    vHat = np.zeros((F, T), dtype=np.float64)
    zeroW = np.zeros(F, dtype=np.float64)
    assert _localNarrowbandError(n, 0.0, vObs, vHat, cqtCfg, weights=zeroW) == 0.0

    # Unbiased nearest bucket: onset=0.051s -> exact=2.04 -> bucket 3 (dist 0.96) is closer than bucket 1 (dist 1.04)
    nBias = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.051, offsetSec=0.5, velocity=80)
    s0Map = {(60, 1): -10.0, (60, 3): 10.0}
    assert _noteS0Lookup(nBias, s0Map) == pytest.approx(10.0)


def test_run_cycle_safe_rob_bar_cumulative_delta_j_updated_carry_and_no_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`runCycleSafeRobBar` reports cumulative `deltaJRob`, updates `frozenState.carryOut` between rounds, and copies lists."""
    import engine.synthesis.BusRobGate as brg
    from engine.synthesis.BusModels import RobGateVerdict

    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 40
    basis = _buildBasis(tmp_path / "loop_cal.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=1.2, wetDryRatio=0.25, hfDampingRatio=0.75)
    weights = np.ones(F, dtype=np.float64)
    hotDb = _fakeHotDb(np.zeros((88, 350), dtype=np.float32))
    vObs = np.ones((F, T), dtype=np.float64) * 0.2

    n0 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.6, velocity=86)
    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.2, offsetSec=0.7, velocity=86)
    n2 = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.3, offsetSec=0.8, velocity=86)
    frozen0 = FrozenBarNuisanceState(
        measureNumber=1, startSec=0.0, endSec=1.0, alphaDry=1.0, betaHall=0.2, betaCarry=0.0,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F), carryOut=np.full(F, 0.1),
        diag0=np.ones(F), baselineResidual=0.60, baselineJRob=0.60,
    )

    seenFrozenCarryNorms: list[float] = []
    roundResults = [
        (0.60, 0.45, np.full(F, 2.0)),  # Round 1: j 0.60 -> 0.45, carryOut norm changes!
        (0.45, 0.40, np.full(F, 3.0)),  # Round 2: j 0.45 -> 0.40
    ]
    callIdx = 0

    def _fakeEvalGate(**kwargs):
        nonlocal callIdx
        seenFrozenCarryNorms.append(float(np.linalg.norm(kwargs["frozenState"].carryOut)))
        jB, jS, cOut = roundResults[callIdx]
        callIdx += 1
        v = RobGateVerdict(
            committed=True, g1GlobalPass=True, g2NarrowbandPass=True, g3PlayabilityPass=True, g4CarryInPass=True,
            jRobBase=jB, jRobSpec=jS, deltaJRob=round(jB - jS, 6), rCqtFrozenBase=jB, rCqtFrozenSpec=jS,
        )
        return v, cOut

    monkeypatch.setattr(brg, "evaluateRob4Gate", _fakeEvalGate)

    def _proposer(cur: list[NoteEvent], rIdx: int) -> list[NoteEvent]:
        return [n0, n1] if rIdx == 1 else [n0, n1, n2]

    res = brg.runCycleSafeRobBar(
        baseNotes=[n0], candidateGenerator=_proposer, barStartSec=0.0, barEndSec=1.0,
        vObsBar=vObs, weights=weights, hotDb=hotDb, multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallProf, frozenState=frozen0, robCfg=RobConfig(maxRounds=2),
    )
    assert res.verdict.committed is True
    assert res.verdict.jRobBase == pytest.approx(0.60, abs=1e-5)
    assert res.verdict.jRobSpec == pytest.approx(0.40, abs=1e-5)
    assert res.verdict.deltaJRob == pytest.approx(0.20, abs=1e-5)
    assert seenFrozenCarryNorms[1] > seenFrozenCarryNorms[0] * 5.0
    assert res.committedNotes is not res.bestCandidateNotes


def test_rf2b3_09_micro_flux_ignores_cross_bar_tied_sustain_notes() -> None:
    """[RF2B3-09] Tied sustain notes entering Bar 2 from Bar 1 must not be penalized as false-positive onsets."""
    from engine.synthesis.BusRobGate import computeMicroFluxResidual

    flux = np.zeros((88, 800), dtype=np.float32)
    dt = 0.005805
    # Valid onset in Bar 2 [2.0..4.0s] at t=2.5s (MIDI 60 -> idx 39)
    fIdx = int(round(2.5 / dt))
    flux[60 - 21, fIdx] = 5.0
    hotDb = _fakeHotDb(flux)

    inBar = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=2.5, offsetSec=3.2, velocity=86)
    tiedFromBar1 = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=1.0, offsetSec=3.5, velocity=86)
    rMix = computeMicroFluxResidual([inBar, tiedFromBar1], 2.0, 4.0, hotDb)
    assert rMix == pytest.approx(0.0, abs=1e-6), f"Cross-bar tied sustain note penalized rFlux={rMix:.4f}"

    # Bar 2 containing ONLY 2 cross-bar tied sustain notes on silent attack flux -> rFp == 0.0
    hotSilent = _fakeHotDb(np.zeros((88, 800), dtype=np.float32))
    tied2 = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.2, offsetSec=3.8, velocity=80)
    rTiedOnly = computeMicroFluxResidual([tiedFromBar1, tied2], 2.0, 4.0, hotSilent)
    assert rTiedOnly == pytest.approx(0.0, abs=1e-6), f"Tied-only bar got false rFp={rTiedOnly:.4f}"


def test_rf2b3_10_ssot_instrument_pitch_bounds_parity_and_anti_substring_hijack() -> None:
    """[RF2B3-10] Default pitch bounds match InstrumentTaxonomy SSOT and resist substring hijacks."""
    from engine.dna.InstrumentTaxonomy import CANONICAL_INSTRUMENTS
    from engine.synthesis.BusRobGate import _resolveDefaultRange

    for spec in CANONICAL_INSTRUMENTS:
        assert _resolveDefaultRange(spec.canonicalName) == (spec.midiMin, spec.midiMax), (
            f"Drift vs InstrumentTaxonomy for {spec.canonicalName}: got {_resolveDefaultRange(spec.canonicalName)}"
        )

    assert _resolveDefaultRange("contrabassoon") == (22, 58)
    assert _resolveDefaultRange("english_horn") == (52, 81)
    assert _resolveDefaultRange("cor_anglais") == (52, 81)
    assert _resolveDefaultRange("bass_clarinet") == (38, 84)
    assert _resolveDefaultRange("piccolo") == (74, 108)


def test_rf2b3_11_multi_round_rob_preserves_carryover_scale_across_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[RF2B3-11] Multi-round `runCycleSafeRobBar` must keep initial 2.0x carryover scale in Round 2 (not collapse to 1.0)."""
    import engine.synthesis.BusRobGate as brg
    from engine.synthesis.BusPhysics import evaluateFrozenNuisanceResidual

    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 40
    basis = _buildBasis(tmp_path / "rf2b3_11.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=1.2, wetDryRatio=0.25, hfDampingRatio=0.75)
    weights = np.ones(F, dtype=np.float64)
    flux = np.zeros((88, 400), dtype=np.float32)
    dt = 0.005805
    for p, tSec in ((60, 0.05), (67, 0.15), (72, 0.25)):
        flux[p - 21, int(round(tSec / dt))] = 8.0
    hotDb = _fakeHotDb(flux)

    n0 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.45, velocity=86)
    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.15, offsetSec=0.45, velocity=86)
    n2 = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.25, offsetSec=0.45, velocity=86)

    tmpFrozen = FrozenBarNuisanceState(
        measureNumber=1, startSec=0.0, endSec=0.46, alphaDry=1.0, betaHall=0.25, betaCarry=0.0,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F), carryOut=np.zeros(F),
        diag0=np.ones(F), baselineResidual=0.5, baselineJRob=0.5,
    )
    _, vObsAll, nomCarryAll = evaluateFrozenNuisanceResidual([n0, n1, n2], 0.0, np.ones((F, T)), weights, basis, cqtCfg, hallProf, tmpFrozen)
    _, _, nomCarry0 = evaluateFrozenNuisanceResidual([n0], 0.0, vObsAll, weights, basis, cqtCfg, hallProf, tmpFrozen)
    assert float(np.linalg.norm(nomCarry0)) > 1e-4

    frozenScaled = FrozenBarNuisanceState(
        measureNumber=1, startSec=0.0, endSec=0.46, alphaDry=1.0, betaHall=0.25, betaCarry=0.0,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F), carryOut=2.0 * nomCarry0,
        diag0=np.ones(F), baselineResidual=0.5, baselineJRob=0.5,
    )
    nextFrozen = FrozenBarNuisanceState(
        measureNumber=2, startSec=0.46, endSec=0.92, alphaDry=1.0, betaHall=0.25, betaCarry=0.5,
        eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=2.0 * nomCarryAll, carryOut=np.zeros(F),
        diag0=np.ones(F), baselineResidual=0.1, baselineJRob=0.1,
    )
    _, vObsNext, _ = evaluateFrozenNuisanceResidual([], 0.46, np.ones((F, T)), weights, basis, cqtCfg, hallProf, nextFrozen)

    observedScales: list[float] = []
    origG4 = brg._checkGate4CarryIn

    def _spyG4(carryOutBase, carryOutSpec, frozenState, *args, **kwargs):
        bNorm = float(np.linalg.norm(carryOutBase))
        fNorm = float(np.linalg.norm(frozenState.carryOut))
        observedScales.append(fNorm / bNorm if bNorm > 1e-8 else 1.0)
        return origG4(carryOutBase, carryOutSpec, frozenState, *args, **kwargs)

    monkeypatch.setattr(brg, "_checkGate4CarryIn", _spyG4)
    res = brg.runCycleSafeRobBar(
        baseNotes=[n0],
        candidateGenerator=lambda cur, r: [n0, n1] if r == 1 else [n0, n1, n2],
        barStartSec=0.0, barEndSec=0.46, vObsBar=vObsAll, weights=weights, hotDb=hotDb,
        multiBasis=basis, cqtCfg=cqtCfg, hallProfile=hallProf, frozenState=frozenScaled,
        nextBarContext=([], vObsNext, nextFrozen),
        robCfg=RobConfig(maxRounds=2, epsRob=1e-4, lambdaCrf=0.0, lambdaMdl=0.0),
    )
    assert res.verdict.committed is True and len(observedScales) == 2
    assert observedScales[0] == pytest.approx(2.0, rel=1e-4)
    assert observedScales[1] == pytest.approx(2.0, rel=1e-4), f"Carryover scale collapsed in Round 2: {observedScales}"


def test_rf2b3_12_gate3_rejects_second_illegal_six_finger_chord() -> None:
    """[RF2B3-12] `_checkGate3Playability` must reject adding a 2nd illegal 6-finger chord even if base already had one."""
    from engine.synthesis.BusRobGate import _checkGate3Playability

    hotDb = _fakeHotDb(np.zeros((88, 200), dtype=np.float32))
    chord1 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=0.1, offsetSec=0.4, velocity=80)
        for p in (60, 62, 64, 65, 67, 69)
    ]
    chord2 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=0.6, offsetSec=0.9, velocity=80)
        for p in (60, 62, 64, 65, 67, 69)
    ]
    ok, reason = _checkGate3Playability(chord1, chord1 + chord2, hotDb, preset=None, robCfg=RobConfig())
    assert ok is False and "g3_hand_fingers_exceeded" in reason, f"2nd 6-finger chord slipped past G3: {(ok, reason)}"


def test_ghp33_compute_j_rob_crf_term_scaled_by_note_count_density_invariant() -> None:
    """[GHP-33] computeJRob must scale crfTerm by tauScale * max(1.0, len(barNotes)) for note-density invariance."""
    dt = 256 / 44100.0
    hotDb = _fakeHotDb(np.zeros((88, 350), dtype=np.float32), dt=dt)
    robCfg = RobConfig(lambdaFlux=0.0, lambdaMdl=0.0, lambdaCrf=0.025, tauS0Floor=4.0)

    notes4 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + i, onsetSec=0.2 * (i + 1), offsetSec=0.2 * (i + 1) + 0.2, velocity=86)
        for i in range(4)
    ]
    notes40 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=48 + (i % 36), onsetSec=round(0.04 * (i + 1), 4), offsetSec=round(0.04 * (i + 1) + 0.1, 4), velocity=86)
        for i in range(40)
    ]
    s0Map4 = {(n.midiPitch, int(round(n.onsetSec / 0.025))): 8.0 for n in notes4}
    s0Map40 = {(n.midiPitch, int(round(n.onsetSec / 0.025))): 8.0 for n in notes40}

    j4 = computeJRob(notes4, 0.0, 2.0, 0.20, hotDb, s0Map4, robCfg)
    j40 = computeJRob(notes40, 0.0, 2.0, 0.20, hotDb, s0Map40, robCfg)
    assert j4 == pytest.approx(0.15, abs=1e-6), f"4-note bar crfTerm wrong: j4={j4}"
    assert j40 == pytest.approx(0.15, abs=1e-6), f"40-note bar crfTerm exploded with density: j40={j40}"


def test_b5b_01_bus_rob_gate_s0_calibration_invariance() -> None:
    """[B5B-01] BusRobGate normalizes S0 via (rawS0 - s0Bias)/max(1e-3, s0Temperature) in J_ROB and Gate G2."""
    from engine.Config import CQTConfig
    from engine.synthesis.BusRobGate import _checkGate2AddNote

    dt = 256 / 44100.0
    cqtCfg = CQTConfig()
    fluxMat = np.zeros((88, 350), dtype=np.float32)
    atkF = int(round(0.2 / dt))
    fluxMat[60 - 21, atkF : atkF + 20] = 1.0
    hotDb = _fakeHotDb(fluxMat, dt=dt)
    robCfg = RobConfig(lambdaFlux=0.0, lambdaMdl=0.0, lambdaCrf=0.025, tauS0Floor=4.0, tauFluxDb=0.0)
    note = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.2, offsetSec=0.5, velocity=86)
    bucket = int(round(0.2 / 0.025))
    temp, bias = 1.5, -0.25

    jBase = computeJRob([note], 0.0, 2.0, 0.20, hotDb, {(60, bucket): 4.0}, robCfg)
    jCal = computeJRob(
        [note], 0.0, 2.0, 0.20, hotDb, {(60, bucket): 4.0 * temp + bias}, robCfg,
        s0Temperature=temp, s0Bias=bias,
    )
    assert jCal == pytest.approx(jBase, abs=1e-6)

    vObs = np.ones((cqtCfg.nBins, 120), dtype=np.float64)
    vBase = np.zeros_like(vObs)
    vSpec = vObs.copy()
    okBasePass, _ = _checkGate2AddNote(note, 0.0, vObs, vBase, vSpec, hotDb, cqtCfg, {(60, bucket): -3.5}, robCfg)
    okCalPass, _ = _checkGate2AddNote(
        note, 0.0, vObs, vBase, vSpec, hotDb, cqtCfg, {(60, bucket): -3.5 * temp + bias}, robCfg,
        s0Temperature=temp, s0Bias=bias,
    )
    okBaseFail, msgBase = _checkGate2AddNote(note, 0.0, vObs, vBase, vSpec, hotDb, cqtCfg, {(60, bucket): -4.5}, robCfg)
    okCalFail, msgCal = _checkGate2AddNote(
        note, 0.0, vObs, vBase, vSpec, hotDb, cqtCfg, {(60, bucket): -4.5 * temp + bias}, robCfg,
        s0Temperature=temp, s0Bias=bias,
    )
    assert okBasePass is True and okCalPass is True
    assert okBaseFail is False and okCalFail is False and "s0_below_floor" in msgBase and "s0_below_floor" in msgCal


