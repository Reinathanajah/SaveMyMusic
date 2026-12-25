from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from engine.calibration.DeTailBasis import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import DeTailRecord, NoteEvent
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.synthesis.BusFeatureExtract import (
    _fillBarNoteFeatures,
    computeBusSelfSupervisedTargets,
    extractBusNoteFeatures,
)
from engine.synthesis.BusModels import BUS_NOTE_FEAT_DIM, _InnerSolveResult
from engine.synthesis.BusPhysics import _buildBarFactors, _hallDecayPerBin, _midiToCqtBin


def _mkTpl(p: int, cqtCfg: CQTConfig) -> np.ndarray:
    v = np.zeros(cqtCfg.nBins, dtype=np.float64)
    b0 = _midiToCqtBin(p, cqtCfg)
    for mult, amp in ((1, 1.0), (2, 0.45), (3, 0.22)):
        hb = int(round(b0 + cqtCfg.binsPerOctave * math.log2(mult)))
        if 0 <= hb < cqtCfg.nBins:
            v[hb] = amp
    return v / (float(np.linalg.norm(v)) + 1e-9)


def _mkBasis(pitches: list[int], cqtCfg: CQTConfig) -> MultiDynamicBasis:
    wSCols, wTCols, keys, recs = [], [], [], []
    for p in pitches:
        u = _mkTpl(p, cqtCfg)
        wSCols.append(u)
        wTCols.append(u * 0.5)
        keys.append(("piano_rh", p))
        recs.append(
            DeTailRecord(
                instrumentId="piano_rh", midiPitch=p, dynamic="mf",
                spectralCentroidHz=440.0, attackRms=0.1, sustainRms=0.1,
                sustainCqtNorm=1.0, tailDecaySec=0.45, harmonicRatios=[1.0, 0.5],
            )
        )
    wS = np.column_stack(wSCols).astype(np.float64)
    wT = np.column_stack(wTCols).astype(np.float64)
    return MultiDynamicBasis(
        presetName="solo_piano", codecProfile="none", synTuningBins=0.0,
        layers={"mf": (wS, keys, recs, wT)},
        keyMaps={"mf": {k: i for i, k in enumerate(keys)}},
        pitchMaps={"mf": {p: i for i, (_, p) in enumerate(keys)}},
        dynAnchors=(("mf", 86.0),),
    )


def _mkHotDb(vCqt: np.ndarray, cqtCfg: CQTConfig) -> HotSpectralDB:
    F, nT = vCqt.shape
    nMicro = max(2, nT * 2)
    return HotSpectralDB(
        sampleRate=cqtCfg.sampleRate, hopLength=cqtCfg.hopLength,
        frameDurationSec=cqtCfg.frameDurationSec,
        microHopLength=256, microFrameDurationSec=256.0 / float(cqtCfg.sampleRate),
        tuningBins=0.0, vCqt=vCqt.astype(np.float32),
        cqtFreqsHz=np.zeros(F, dtype=np.float32),
        pitchMagH1=np.zeros((88, nMicro), dtype=np.float32),
        pitchMagH2=np.zeros((88, nMicro), dtype=np.float32),
        pitchSnrDb=np.full((88, nMicro), 18.0, dtype=np.float32),
        pitchD2PhiS4=np.zeros((88, nMicro), dtype=np.float32),
        pitchAttackFlux=np.zeros((88, nMicro), dtype=np.float32),
        transientFlux=np.ones(max(1, nT), dtype=np.float32),
    )


def _mkHall(tuningCents: float = 0.0) -> HallAcousticProfile:
    return HallAcousticProfile(rt60Sec=0.6, hfDampingRatio=0.75, tuningCents=tuningCents)


def test_outside_notes_masked_invalid_and_zero_weight_not_corrupt_prune() -> None:
    cqtCfg = CQTConfig()
    F, nT = cqtCfg.nBins, 260
    vCqt = _mkTpl(60, cqtCfg)[:, None] * np.ones((1, nT))
    hot = _mkHotDb(vCqt, cqtCfg)
    mb = _mkBasis([60], cqtCfg)
    hall = _mkHall()

    anacrusis = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.20, velocity=84)
    inBar = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.60, offsetSec=1.20, velocity=84)
    tailOut = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=2.60, offsetSec=2.90, velocity=84)
    notes = [anacrusis, inBar, tailOut]
    bounds = [(1, 0.5, 2.0)]

    ss = computeBusSelfSupervisedTargets(
        notes=notes, hotDb=hot, multiBasis=mb, barBounds=bounds, hallProfile=hall, cqtCfg=cqtCfg,
    )
    assert ss["bus_features"].shape == (3, BUS_NOTE_FEAT_DIM)
    assert "note_valid_mask" in ss
    assert ss["note_valid_mask"].tolist() == [False, True, False]
    assert ss["note_weight"][0] == pytest.approx(0.0)
    assert ss["note_weight"][2] == pytest.approx(0.0)
    assert ss["note_weight"][1] > 0.0
    assert ss["soft_keep_prob"][0] == pytest.approx(0.5)
    assert ss["soft_prune_prob"][0] == pytest.approx(0.5)

    feats, _, validMask = extractBusNoteFeatures(
        notes=notes, hotDb=hot, multiBasis=mb, barBounds=bounds, hallProfile=hall, cqtCfg=cqtCfg,
        returnValidMask=True,
    )
    assert feats.shape == (3, BUS_NOTE_FEAT_DIM)
    assert validMask.tolist() == [False, True, False]


def test_silence_zero_error_not_0db_and_ghost_in_silence_zero_surplus() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 40
    n60 = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.35, velocity=84)]

    # (a) Perfect silence (obs == 0, pred == 0): must match zero-error floor (-30 dB), NOT 0.0 dB (100% error!)
    vZero = np.zeros((F, tBar), dtype=np.float64)
    hotZero = _mkHotDb(vZero, cqtCfg)
    solZero = _InnerSolveResult(
        sFinal=np.array([0.0]), sNominal=np.array([1.0]), residualHistory=[0.0],
        nominalResidual=0.0, finalResidual=0.0, alphaDry=0.0, betaHall=0.0, betaCarry=0.0,
        eqTiltDb=0.0, itersExecuted=0, stopReason="clean_freeze", stateSignFlips=0,
        vHatUnweighted=np.zeros((F, tBar)), vSurrDryTail=np.zeros((F, tBar)), carryOut=np.zeros(F),
    )
    featsSil = np.zeros((1, BUS_NOTE_FEAT_DIM), dtype=np.float32)
    _fillBarNoteFeatures(featsSil, n60, [0], 0.0, 0, vZero, solZero, 0.0, hotZero, cqtCfg)
    assert featsSil[0, 0] == pytest.approx(-30.0)
    assert featsSil[0, 1] == pytest.approx(-30.0)

    # (b) Ghost note in silence (obs == 0, pred == 2.0): surplus must be -30 dB (zero unexplained audio!),
    #     deficit bounded at 0.0 dB (NOT blindly clipped to +12.0 dB!)
    vHatGhost = np.full((F, tBar), 2.0, dtype=np.float64)
    solGhost = _InnerSolveResult(
        sFinal=np.array([1.0]), sNominal=np.array([1.0]), residualHistory=[1.0],
        nominalResidual=1.0, finalResidual=1.0, alphaDry=1.0, betaHall=0.0, betaCarry=0.0,
        eqTiltDb=0.0, itersExecuted=0, stopReason="clean_freeze", stateSignFlips=0,
        vHatUnweighted=vHatGhost, vSurrDryTail=vHatGhost, carryOut=np.zeros(F),
    )
    featsGhost = np.zeros((1, BUS_NOTE_FEAT_DIM), dtype=np.float32)
    _fillBarNoteFeatures(featsGhost, n60, [0], 0.0, 0, vZero, solGhost, 0.0, hotZero, cqtCfg)
    assert featsGhost[0, 0] == pytest.approx(-30.0)
    assert featsGhost[0, 1] == pytest.approx(0.0, abs=1e-3)


def test_fail_loud_on_nan_inf_no_nan_to_num_and_zero_frame_guard() -> None:
    src = Path("engine/synthesis/BusFeatureExtract.py").read_text(encoding="utf-8")
    assert "nan_to_num" not in src
    assert "EigenNewton" not in src

    cqtCfg = CQTConfig()
    F = cqtCfg.nBins
    mb = _mkBasis([60], cqtCfg)
    hall = _mkHall()
    notes = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.5, velocity=84)]

    # (a) NaN in hotDb.vCqt -> fail-loud ValueError
    vNan = np.ones((F, 40), dtype=np.float64)
    vNan[10, 5] = float("nan")
    with pytest.raises(ValueError):
        extractBusNoteFeatures(notes, _mkHotDb(vNan, cqtCfg), mb, [(1, 0.0, 1.0)], hall, cqtCfg)

    # (b) NaN returned by pitchPhaseCoherence -> fail-loud ValueError
    vOk = _mkTpl(60, cqtCfg)[:, None] * np.ones((1, 60))
    hotBadCoh = _mkHotDb(vOk, cqtCfg)
    hotBadCoh.pitchPhaseCoherence = lambda *a, **kw: float("nan")  # type: ignore[method-assign]
    with pytest.raises(ValueError):
        extractBusNoteFeatures(notes, hotBadCoh, mb, [(1, 0.0, 1.0)], hall, cqtCfg)

    # (c) 0-frame vCqt -> fail-loud ValueError
    with pytest.raises(ValueError):
        extractBusNoteFeatures(notes, _mkHotDb(np.zeros((F, 0)), cqtCfg), mb, [(1, 0.0, 1.0)], hall, cqtCfg)


def test_gauge_invariant_s_ratio_max_state_scale_and_dup_bar_bounds() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 50
    vObs = _mkTpl(60, cqtCfg)[:, None] * np.ones((1, tBar))
    mb = _mkBasis([60], cqtCfg)
    hall = _mkHall()
    hot = _mkHotDb(vObs, cqtCfg)
    n60 = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.45, velocity=84)]
    gF, hfC = _hallDecayPerBin(F, cqtCfg.frameDurationSec, hall.rt60Sec, hall.hfDampingRatio)
    w = np.ones(F, dtype=np.float64)
    fac = _buildBarFactors(n60, 0.0, tBar, vObs, w, w, mb, cqtCfg, hallProfile=hall, gammaF=gF, hfCurve=hfC)

    # (a) Exact bilinear gauge invariance: (s*2, alpha/2, beta/2) -> identical bus_state_ratio!
    solA = _InnerSolveResult(
        sFinal=np.array([1.2]), sNominal=np.array([1.0]), residualHistory=[0.1],
        nominalResidual=0.1, finalResidual=0.1, alphaDry=1.0, betaHall=0.2, betaCarry=0.0,
        eqTiltDb=0.0, itersExecuted=1, stopReason="hysteresis_converged", stateSignFlips=0,
        vHatUnweighted=vObs.copy(), vSurrDryTail=vObs.copy(), carryOut=np.zeros(F), fac=fac,
    )
    solB = _InnerSolveResult(
        sFinal=np.array([2.4]), sNominal=np.array([1.0]), residualHistory=[0.1],
        nominalResidual=0.1, finalResidual=0.1, alphaDry=0.5, betaHall=0.1, betaCarry=0.0,
        eqTiltDb=0.0, itersExecuted=1, stopReason="hysteresis_converged", stateSignFlips=0,
        vHatUnweighted=vObs.copy(), vSurrDryTail=vObs.copy(), carryOut=np.zeros(F), fac=fac,
    )
    fA = np.zeros((1, BUS_NOTE_FEAT_DIM), dtype=np.float32)
    fB = np.zeros((1, BUS_NOTE_FEAT_DIM), dtype=np.float32)
    _fillBarNoteFeatures(fA, n60, [0], 0.0, 0, vObs, solA, 0.0, hot, cqtCfg, weights=w, maxStateScale=5.5)
    _fillBarNoteFeatures(fB, n60, [0], 0.0, 0, vObs, solB, 0.0, hot, cqtCfg, weights=w, maxStateScale=5.5)
    assert fA[0, 5] == pytest.approx(fB[0, 5], rel=1e-4)

    # (b) Clip respects config.maxStateScale (5.5), NOT hardcoded 3.0!
    solHigh = _InnerSolveResult(
        sFinal=np.array([4.5]), sNominal=np.array([1.0]), residualHistory=[0.1],
        nominalResidual=0.1, finalResidual=0.1, alphaDry=1.0, betaHall=0.0, betaCarry=0.0,
        eqTiltDb=0.0, itersExecuted=1, stopReason="hysteresis_converged", stateSignFlips=0,
        vHatUnweighted=vObs.copy(), vSurrDryTail=vObs.copy(), carryOut=np.zeros(F), fac=None,
    )
    fHigh = np.zeros((1, BUS_NOTE_FEAT_DIM), dtype=np.float32)
    _fillBarNoteFeatures(fHigh, n60, [0], 0.0, 0, vObs, solHigh, 0.0, hot, cqtCfg, weights=w, maxStateScale=5.5)
    assert fHigh[0, 5] == pytest.approx(4.5, abs=1e-4)

    # (c) Duplicate & unsorted barBounds deduplicated & sorted chronologically!
    vFull = _mkTpl(60, cqtCfg)[:, None] * np.ones((1, 400))
    hotFull = _mkHotDb(vFull, cqtCfg)
    dupBounds = [(2, 2.0, 4.0), (1, 0.0, 2.0), (1, 0.0, 2.0)]
    _, rep = extractBusNoteFeatures(n60, hotFull, mb, dupBounds, hall, cqtCfg)
    assert rep.totalBars == 2
    assert [t.measureNumber for t in rep.barTraces] == [1, 2]


def test_uses_codec_weights_and_tuning_cents() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 40
    n60 = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.35, velocity=84)]
    b60 = _midiToCqtBin(60, cqtCfg)
    vObs = np.zeros((F, tBar), dtype=np.float64)
    # Put energy shifted +1 bin (~+33 cents) from nominal b60
    vObs[b60 + 2, :] = 3.0
    hot = _mkHotDb(vObs, cqtCfg)
    sol = _InnerSolveResult(
        sFinal=np.array([1.0]), sNominal=np.array([1.0]), residualHistory=[0.5],
        nominalResidual=0.5, finalResidual=0.5, alphaDry=1.0, betaHall=0.0, betaCarry=0.0,
        eqTiltDb=0.0, itersExecuted=0, stopReason="clean_freeze", stateSignFlips=0,
        vHatUnweighted=np.zeros((F, tBar)), vSurrDryTail=np.zeros((F, tBar)), carryOut=np.zeros(F),
    )

    # Without tuning shift, b60 +/- 1 misses b60 + 2 (surplus stays -30 dB); with +67 cents (+2 bins), sees 0 dB!
    fUntuned = np.zeros((1, BUS_NOTE_FEAT_DIM), dtype=np.float32)
    fTuned = np.zeros((1, BUS_NOTE_FEAT_DIM), dtype=np.float32)
    _fillBarNoteFeatures(fUntuned, n60, [0], 0.0, 0, vObs, sol, 0.0, hot, cqtCfg, tuningCents=0.0)
    _fillBarNoteFeatures(fTuned, n60, [0], 0.0, 0, vObs, sol, 0.0, hot, cqtCfg, tuningCents=67.0)
    assert fUntuned[0, 0] == pytest.approx(-30.0)
    assert fTuned[0, 0] == pytest.approx(0.0, abs=1e-3)

    # Zeroing codec weight at b60 + 2 suppresses surplus back to -30 dB!
    wZeroBin = np.ones(F, dtype=np.float64)
    wZeroBin[b60 + 2] = 0.0
    fWeighted = np.zeros((1, BUS_NOTE_FEAT_DIM), dtype=np.float32)
    _fillBarNoteFeatures(fWeighted, n60, [0], 0.0, 0, vObs, sol, 0.0, hot, cqtCfg, weights=wZeroBin, tuningCents=67.0)
    assert fWeighted[0, 0] == pytest.approx(-30.0)


def test_rf2b3_19_residual_tuning_shift_prevents_double_shift_on_tuned_hotdb() -> None:
    """[RF2B3-19] Pre-tuned `HotSpectralDB` (`tuningCents=+-50`) must NOT double-shift; untuned `hotDb` still shifts."""
    cqtCfg = CQTConfig()
    F, tBar = int(cqtCfg.nBins), 50
    bG4 = _midiToCqtBin(67, cqtCfg)
    assert bG4 == 138
    mb = _mkBasis([67], cqtCfg)
    nG4 = [NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.05, offsetSec=0.45, velocity=84)]

    # 1. Pre-tuned HotSpectralDB (+50c and -50c): G4 peak already sits at integer bin 138
    vAligned = np.zeros((F, tBar), dtype=np.float64)
    vAligned[bG4, :] = 3.0
    for tc in (50.0, -50.0):
        hotTuned = _mkHotDb(vAligned, cqtCfg)
        hotTuned.tuningCents = tc
        feats, _ = extractBusNoteFeatures(
            notes=nG4, hotDb=hotTuned, multiBasis=mb, barBounds=[(1, 0.0, tBar * cqtCfg.frameDurationSec)],
            hallProfile=_mkHall(tuningCents=tc), cqtCfg=cqtCfg,
        )
        assert feats[0, 0] > -15.0 or feats[0, 1] > -15.0, (
            f"Double tuning shift at tuningCents={tc:+.1f} dropped G4 to floor: surp={feats[0,0]:.2f}, def={feats[0,1]:.2f}"
        )

    # 2. Untuned HotSpectralDB (tuningCents=0.0) with hallProfile.tuningCents=+50.0 (+1.5 bins -> round(139.5)=140):
    #    peak placed at bin 140 must be read strongly via residual +1.5 bin shift!
    vShifted = np.zeros((F, tBar), dtype=np.float64)
    vShifted[bG4 + 2, :] = 3.0
    hotRaw = _mkHotDb(vShifted, cqtCfg)
    hotRaw.tuningCents = 0.0
    featsRaw, _ = extractBusNoteFeatures(
        notes=nG4, hotDb=hotRaw, multiBasis=mb, barBounds=[(1, 0.0, tBar * cqtCfg.frameDurationSec)],
        hallProfile=_mkHall(tuningCents=50.0), cqtCfg=cqtCfg,
    )
    assert featsRaw[0, 0] > -5.0, f"Untuned HotSpectralDB failed residual +1.5 bin shift: surp={featsRaw[0,0]:.2f}"


def test_b5_01_archetype_forwarding_and_cross_bar_sustain_carryover() -> None:
    """[B5-01] Forward archetype to pitchPhaseCoherence & include cross-bar sustained notes in activeBarMap."""
    from engine.synthesis.BusFeatureExtract import _mapNoteIndicesToBars

    cqtCfg = CQTConfig()
    F, nT = cqtCfg.nBins, 400
    tpl60 = _mkTpl(60, cqtCfg)
    tpl64 = _mkTpl(64, cqtCfg)
    vCqt = np.zeros((F, nT), dtype=np.float64)
    fsec = cqtCfg.frameDurationSec
    fStart1, fEnd1 = int(round(0.2 / fsec)), min(nT, int(round(3.8 / fsec)))
    fStart2, fEnd2 = int(round(2.2 / fsec)), min(nT, int(round(3.5 / fsec)))
    vCqt[:, fStart1:fEnd1] += tpl60[:, None] * 1.5
    vCqt[:, fStart2:fEnd2] += tpl64[:, None] * 1.0
    hot = _mkHotDb(vCqt, cqtCfg)
    mb = _mkBasis([60, 64], cqtCfg)
    hall = _mkHall()

    seenArchetypes: list[str] = []
    origCoh = hot.pitchPhaseCoherence

    def _spyCoh(midiPitch: int, f0Idx: int, f1Idx: int, archetype: str = "hammered_plucked_poly") -> float:
        seenArchetypes.append(archetype)
        return origCoh(midiPitch, f0Idx, f1Idx, archetype=archetype)

    hot.pitchPhaseCoherence = _spyCoh  # type: ignore[method-assign]
    nSust = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.2, offsetSec=3.8, velocity=84)
    nBar2 = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=2.2, offsetSec=3.5, velocity=80)
    bounds = [(1, 0.0, 2.0), (2, 2.0, 4.0)]

    mapped = _mapNoteIndicesToBars([nSust, nBar2], bounds)
    assert len(mapped) == 3, f"Expected (onsetBarMap, activeBarMap, validMask), got len={len(mapped)}"
    onsetMap, activeMap, validMask = mapped
    assert onsetMap[1] == [0] and onsetMap[2] == [1]
    assert activeMap[1] == [0] and activeMap[2] == [0, 1]
    assert bool(validMask.all())

    feats, rep, maskOut = extractBusNoteFeatures(
        notes=[nSust, nBar2], hotDb=hot, multiBasis=mb, barBounds=bounds,
        hallProfile=hall, cqtCfg=cqtCfg, archetype="bowed_strings", returnValidMask=True,
    )
    assert seenArchetypes and all(a == "bowed_strings" for a in seenArchetypes)
    assert bool(maskOut.all())
    assert rep.barTraces[1].finalResidual < 0.45, f"Bar 2 missed cross-bar carryover sustain: res={rep.barTraces[1].finalResidual}"

    ss = computeBusSelfSupervisedTargets(
        notes=[nSust, nBar2], hotDb=hot, multiBasis=mb, barBounds=bounds,
        hallProfile=hall, cqtCfg=cqtCfg, archetype="bowed_strings",
    )
    assert bool(ss["note_valid_mask"].all())
    assert feats.shape == (2, BUS_NOTE_FEAT_DIM)
