from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import engine.synthesis.BusOuterLoop as outerMod
from engine.Config import CQTConfig, loadPreset
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import (
    CandidateNoteGraph,
    ExpressionEvent,
    HairpinEvent,
    NoteEvent,
    PedalEvent,
)
from engine.synthesis.BusModels import BusBarTrace, DualClockBusConfig
from engine.synthesis.BusOuterLoop import (
    _decodeRenderedBarCqt,
    _evaluateMs4CqtWithHallOperator,
    _localizeBarNotes,
    _partitionNotesByBar,
    _renderBarsMusescoreCqt,
    _verifyAndCommitOuterBars,
)


def _mkNote(
    midi: int,
    on: float,
    off: float,
    inst: str = "piano_rh",
    vel: int = 84,
) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=midi,
        onsetSec=on,
        offsetSec=off,
        velocity=vel,
        rawVelocity=vel,
        confidence=0.9,
        source="neural_piano",
    )


def _mkHall(rt60: float = 0.8) -> HallAcousticProfile:
    return HallAcousticProfile(
        rt60Sec=rt60,
        hfDampingRatio=0.75,
        tuningCents=0.0,
    )


def test_hot_spectral_db_direct_import_no_eigen_newton() -> None:
    src = Path("engine/synthesis/BusOuterLoop.py").read_text(encoding="utf-8")
    assert "from engine.spectral.HotSpectralDB import HotSpectralDB" in src
    assert "EigenNewton" not in src


def test_render_bars_preserves_musical_context_and_unique_filenames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preset = loadPreset("solo_piano")
    cqtCfg = CQTConfig()
    baseGraph = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=4.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        keyFifths=0,
        keyMode="major",
        notes=[_mkNote(60, 0.1, 1.8)],
        instrumentGains={"piano_rh": 1.25, "piano_lh": 0.75},
        mixerBypassed=False,
        pedals=[PedalEvent(ccNumber=64, startSec=0.2, endSec=2.6)],
        hairpins=[
            HairpinEvent(
                instrumentId="piano_rh",
                wedgeType="crescendo",
                startSec=0.1,
                endSec=1.9,
                startDynamic="p",
                endDynamic="f",
            )
        ],
        expressions=[ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="espressivo")],
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        beatTemposBpm=[96.0, 104.0, 112.0, 108.0, 120.0, 120.0, 120.0, 120.0],
        beatPlaybackDynamics=["p", "mp", "mf", "f", "f", "mf", "mp", "p"],
    )

    capturedGraphs: list[CandidateNoteGraph] = []
    capturedJobs: list[tuple[Path, Path]] = []

    def fakeWriteMusicxml(graph, preset, outMusicxml, title="", exportCfg=None):
        capturedGraphs.append(graph)
        outMusicxml.write_text("<score-partwise/>", encoding="utf-8")

    def fakeRunMusescoreBatch(jobs, musescorePath=None):
        capturedJobs.extend(jobs)
        for _, wavP in jobs:
            wavP.write_bytes(b"RIFFmock")

    def fakeDecode(wavP, nFramesTarget, cqtCfg, codecProfile, synTuningBins, ffmpegPath):
        return np.ones((cqtCfg.nBins, nFramesTarget), dtype=np.float64)

    monkeypatch.setattr(outerMod, "writeMusicxmlScore", fakeWriteMusicxml)
    monkeypatch.setattr(outerMod, "runMusescoreBatch", fakeRunMusescoreBatch)
    monkeypatch.setattr(outerMod, "_decodeRenderedBarCqt", fakeDecode)

    # Duplicate measNum=1 entries + a short 0.25s pickup bar to test collision safety & duration fidelity
    barSpecs = [
        (1, 0.0, 2.0, [_mkNote(60, 0.1, 1.8)]),
        (1, 0.0, 2.0, [_mkNote(64, 0.2, 1.5)]),
        (2, 2.0, 2.25, [_mkNote(67, 2.02, 2.22)]),
    ]
    out = _renderBarsMusescoreCqt(
        barSpecs=barSpecs,
        baseGraph=baseGraph,
        preset=preset,
        cqtCfg=cqtCfg,
        codecProfile="none",
        synTuningBins=0.0,
    )
    assert 1 in out and 2 in out
    assert len(capturedGraphs) == 3

    g1 = capturedGraphs[0]
    assert len(g1.pedals) == 1
    assert g1.pedals[0].startSec == pytest.approx(0.2, abs=1e-3)
    assert g1.pedals[0].endSec == pytest.approx(2.0, abs=1e-3)
    assert len(g1.hairpins) == 1
    assert g1.hairpins[0].wedgeType == "crescendo"
    assert g1.beatTemposBpm == [96.0, 104.0, 112.0, 108.0]
    assert g1.beatPlaybackDynamics == ["p", "mp", "mf", "f"]
    assert g1.tempoBpm == pytest.approx(105.0, abs=0.1)
    assert g1.instrumentGains == {"piano_rh": 1.25, "piano_lh": 0.75}
    assert g1.mixerBypassed is False
    assert len(g1.expressions) == 1 and g1.expressions[0].measureNumber == 1

    # Short 0.25s pickup bar must NOT be forcibly widened to 0.5s
    gPickup = capturedGraphs[2]
    assert gPickup.durationSec == pytest.approx(0.25, abs=1e-3)

    # Unique temp filenames even when measNum repeats
    xmlNames = [xmlP.name for xmlP, _ in capturedJobs]
    wavNames = [wavP.name for _, wavP in capturedJobs]
    assert len(set(xmlNames)) == 3
    assert len(set(wavNames)) == 3


def test_localize_tail_grace_notes_and_partition_cross_bar_sustain() -> None:
    bounds = [(1, 0.0, 2.0), (2, 2.0, 4.0)]
    sustainBass = _mkNote(36, 1.5, 3.8, inst="piano_lh")
    tailLastBar = _mkNote(72, 4.10, 4.40, inst="piano_rh")
    barNotes, outside = _partitionNotesByBar([sustainBass, tailLastBar], bounds)

    assert outside == []
    # Cross-bar sustain C2 (1.5..3.8) must exist in BOTH Bar 1 and Bar 2 without destructive truncation
    assert len(barNotes[1]) == 1
    assert barNotes[1][0].onsetSec == pytest.approx(1.5)
    assert barNotes[1][0].offsetSec == pytest.approx(3.8)
    assert any(n.midiPitch == 36 and n.offsetSec == pytest.approx(3.8) for n in barNotes[2])
    assert any(n.midiPitch == 72 and n.onsetSec == pytest.approx(4.10) for n in barNotes[2])

    # Localizing Bar 2 must keep BOTH the cross-bar sustain (0.0..1.8) AND the [bE, bE+0.25] tail note (2.10..2.40)
    locBar2 = _localizeBarNotes(barNotes[2], bStart=2.0, bDur=2.0)
    byPitch = {n.midiPitch: n for n in locBar2}
    assert 36 in byPitch
    assert byPitch[36].onsetSec == pytest.approx(0.0, abs=1e-3)
    assert byPitch[36].offsetSec == pytest.approx(1.8, abs=1e-3)
    assert 72 in byPitch
    assert byPitch[72].onsetSec == pytest.approx(2.10, abs=1e-3)
    assert byPitch[72].offsetSec == pytest.approx(2.40, abs=1e-3)

    # Short 25 ms grace note & last-10ms pickup note must be preserved without 2x stretching or silent drop
    grace = _mkNote(76, 0.50, 0.525)
    barEndPickup = _mkNote(79, 1.99, 2.05)
    locSpecial = _localizeBarNotes([grace, barEndPickup], bStart=0.0, bDur=2.0)
    assert len(locSpecial) == 2
    assert (locSpecial[0].offsetSec - locSpecial[0].onsetSec) == pytest.approx(0.025, abs=1e-3)
    assert locSpecial[1].onsetSec == pytest.approx(1.99, abs=1e-3)


def test_decode_missing_wav_fails_loud_and_eval_zero_frames_not_zero(tmp_path: Path) -> None:
    cqtCfg = CQTConfig()
    missingWav = tmp_path / "does_not_exist.wav"
    with pytest.raises(FileNotFoundError):
        _decodeRenderedBarCqt(missingWav, 10, cqtCfg, "none", 0.0, None)

    F = cqtCfg.nBins
    resZeroT = _evaluateMs4CqtWithHallOperator(
        vObsBar=np.ones((F, 10), dtype=np.float64),
        vMs4Dry=np.zeros((F, 0), dtype=np.float64),
        carryVecIn=np.zeros(F, dtype=np.float64),
        weights=np.ones(F, dtype=np.float64),
        cqtCfg=cqtCfg,
        hallProfile=_mkHall(),
    )
    assert not math.isfinite(resZeroT)


def test_verify_clock2_rollback_on_missing_wav_nan_and_trace_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cqtCfg = CQTConfig()
    F, T = cqtCfg.nBins, 60
    hotDb = SimpleNamespace(vCqt=np.ones((F, T), dtype=np.float64))
    weights = np.ones(F, dtype=np.float64)
    hall = _mkHall()
    cfg = DualClockBusConfig(outerRollbackTol=0.002)

    origNotes = [_mkNote(60, 0.1, 1.0), _mkNote(64, 0.2, 1.0)]
    mutNotes = [_mkNote(60, 0.1, 1.0)]

    def mkTrace(m: int) -> BusBarTrace:
        return BusBarTrace(
            measureNumber=m,
            startSec=0.0,
            endSec=2.0,
            noteCountBefore=2,
            noteCountAfter=1,
            dirty=True,
            frozen=False,
            nominalResidualBefore=0.80,
            nominalResidualAfter=0.45,
            initialResidual=0.75,
            finalResidual=0.40,
            residualHistory=[0.75, 0.55, 0.40],
            stateSignFlips=3,
            itersExecuted=3,
            stopReason="hysteresis_converged",
            notesPruned=1,
            notesSwapped=0,
            notesAdded=0,
        )

    # Case 1: Modified bar missing from ms4AfterCqts (WAV missing) -> MUST rollback!
    barInit1 = {1: [n.model_copy() for n in origNotes]}
    barRef1 = {1: [n.model_copy() for n in mutNotes]}
    traces1 = {1: mkTrace(1)}
    checked, rb = _verifyAndCommitOuterBars(
        selected=[(0.80, 1, 0.0, 2.0)],
        ms4ResBefore={1: 0.40},
        ms4AfterCqts={},
        barNotesInit=barInit1,
        barNotesRefined=barRef1,
        barTraces=traces1,
        carryInByBar={1: np.zeros(F, dtype=np.float64)},
        hotDb=hotDb,  # type: ignore[arg-type]
        weights=weights,
        cqtCfg=cqtCfg,
        hallProfile=hall,
        cfg=cfg,
    )
    assert checked == 1 and rb == 1
    assert traces1[1].outerRolledBack is True
    assert len(barRef1[1]) == 2
    assert traces1[1].notesPruned == 0
    assert traces1[1].finalResidual == pytest.approx(0.75)
    assert traces1[1].nominalResidualAfter == pytest.approx(0.80)

    # Case 2: rAft is NaN -> MUST rollback and never store NaN in trace!
    monkeypatch.setattr(outerMod, "_evaluateMs4CqtWithHallOperator", lambda *a, **kw: float("nan"))
    barInit2 = {1: [n.model_copy() for n in origNotes]}
    barRef2 = {1: [n.model_copy() for n in mutNotes]}
    traces2 = {1: mkTrace(1)}
    checked, rb = _verifyAndCommitOuterBars(
        selected=[(0.80, 1, 0.0, 2.0)],
        ms4ResBefore={1: 0.40},
        ms4AfterCqts={1: np.ones((F, 20), dtype=np.float64)},
        barNotesInit=barInit2,
        barNotesRefined=barRef2,
        barTraces=traces2,
        carryInByBar={1: np.zeros(F, dtype=np.float64)},
        hotDb=hotDb,  # type: ignore[arg-type]
        weights=weights,
        cqtCfg=cqtCfg,
        hallProfile=hall,
        cfg=cfg,
    )
    assert checked == 1 and rb == 1
    assert traces2[1].outerRolledBack is True
    assert traces2[1].outerMs4ResidualAfter == pytest.approx(0.40)
    assert math.isfinite(traces2[1].outerMs4ResidualAfter)
    assert len(barRef2[1]) == 2

    # Case 3: Genuine regression rollback (rBef=0.40 -> rAft=0.70) -> full trace & note sync
    monkeypatch.setattr(outerMod, "_evaluateMs4CqtWithHallOperator", lambda *a, **kw: 0.70)
    barInit3 = {1: [n.model_copy() for n in origNotes]}
    barRef3 = {1: [n.model_copy() for n in mutNotes]}
    traces3 = {1: mkTrace(1)}
    checked, rb = _verifyAndCommitOuterBars(
        selected=[(0.80, 1, 0.0, 2.0)],
        ms4ResBefore={1: 0.40},
        ms4AfterCqts={1: np.ones((F, 20), dtype=np.float64)},
        barNotesInit=barInit3,
        barNotesRefined=barRef3,
        barTraces=traces3,
        carryInByBar={1: np.zeros(F, dtype=np.float64)},
        hotDb=hotDb,  # type: ignore[arg-type]
        weights=weights,
        cqtCfg=cqtCfg,
        hallProfile=hall,
        cfg=cfg,
    )
    assert checked == 1 and rb == 1
    assert traces3[1].outerRolledBack is True
    assert traces3[1].outerMs4ResidualBefore == pytest.approx(0.40)
    assert traces3[1].outerMs4ResidualAfter == pytest.approx(0.40)
    assert traces3[1].finalResidual == pytest.approx(0.75)
    assert traces3[1].nominalResidualAfter == pytest.approx(0.80)
    assert traces3[1].residualHistory == [0.75]
    assert traces3[1].stateSignFlips == 0
    assert traces3[1].noteCountAfter == 2
    assert traces3[1].notesPruned == 0
    assert len(barRef3[1]) == 2


def test_fit_surrogate_calibration_energy_weighted_codec_weights_and_nan_guard() -> None:
    F, T = 264, 24
    # (a) Energy weighting: quiet noise bar (1e-6, 2x HF tilt) must NOT distort loud tutti bar (10.0, 1.0x)
    sQuiet = np.full((F, T), 1e-6, dtype=np.float64)
    mQuiet = sQuiet.copy()
    mQuiet[F // 2 :, :] *= 2.0
    sLoud = np.full((F, T), 10.0, dtype=np.float64)
    mLoud = sLoud.copy()
    wAll = np.ones(F, dtype=np.float64)
    gCal, _, _ = outerMod._fitSurrogateCalibrationCurve({1: mQuiet, 2: mLoud}, {1: sQuiet, 2: sLoud}, wAll)
    assert np.allclose(gCal, 1.0, atol=1e-2)

    # (b) Codec weights: attenuated HF bins (w=0.01) with 3x ratio must NOT warp passband calibration
    sBar = np.ones((F, T), dtype=np.float64)
    mBar = np.ones((F, T), dtype=np.float64)
    mBar[160:, :] = 3.0
    wCodec = np.ones(F, dtype=np.float64)
    wCodec[160:] = 0.01
    gCalW, _, _ = outerMod._fitSurrogateCalibrationCurve({1: mBar}, {1: sBar}, wCodec)
    assert np.allclose(gCalW[:140], 1.0, atol=0.05)
    assert float(np.max(gCalW[175:])) < 1.15

    # (c) NaN weights must be rejected cleanly (no nan >= nan == False bypass!)
    wNan = np.ones(F, dtype=np.float64)
    wNan[0] = float("nan")
    gNan, gBef, gAft = outerMod._fitSurrogateCalibrationCurve({1: mBar}, {1: sBar}, wNan)
    assert np.allclose(gNan, 1.0)
    assert math.isfinite(gBef) and math.isfinite(gAft)


def test_clock2_surr_orig_uses_nominal_not_km_warped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from engine.calibration.DeTailStore import MultiDynamicBasis

    cqtCfg = CQTConfig()
    F, T = cqtCfg.nBins, 48
    preset = loadPreset("solo_piano")
    hall = _mkHall(rt60=0.4)
    cfg = DualClockBusConfig(enableOuterMs4=True, maxOuterRounds=2, enableDiscreteRefinement=False)
    notes = [_mkNote(60, 0.1, 1.0), _mkNote(84, 0.1, 1.0)]
    graph = CandidateNoteGraph(
        presetName=preset.name, durationSec=2.0, tempoBpm=120.0,
        timeSigNum=4, timeSigDen=4, notes=notes,
    )
    multiBasis = MultiDynamicBasis(
        presetName=preset.name, codecProfile="none", synTuningBins=0.0,
        layers={"mf": (np.zeros((F, 0)), [], [], np.zeros((F, 0)))},
        keyMaps={"mf": {}}, pitchMaps={"mf": {}}, dynAnchors=(("mf", 84.0),),
    )
    # Build nominal surrogate directly to represent an identical-timbre MS4 oracle
    weights = np.ones(F, dtype=np.float64)
    vObs = np.zeros((F, T), dtype=np.float64)
    vObs[110:122, 2:30] = 5.0  # Only C4 exists in audio; C6 (84) is a ghost note!
    hotDb = SimpleNamespace(vCqt=vObs)
    gammaF, hfCurve = outerMod._hallDecayPerBin(F, cqtCfg.frameDurationSec, hall.rt60Sec, hall.hfDampingRatio)
    from engine.synthesis.BusPhysics import _buildBarFactors

    facNom = _buildBarFactors(
        notes, 0.0, T, weights[:, None] * vObs, weights, np.ones(F), multiBasis, cqtCfg,
        hallProfile=hall, gammaF=gammaF, hfCurve=hfCurve,
    )
    vNomMs4 = facNom.uDryRaw @ facNom.eDry + facNom.uTailRaw @ facNom.eTail
    capturedGCal: list[np.ndarray] = []

    def fakeRender(*args, **kwargs):
        return {1: vNomMs4.copy()}

    origFit = outerMod._fitSurrogateCalibrationCurve

    def spyFit(ms4Cqts, surrCqts, w):
        res = origFit(ms4Cqts, surrCqts, w)
        capturedGCal.append(res[0].copy())
        return res

    monkeypatch.setattr(outerMod, "_renderBarsMusescoreCqt", fakeRender)
    monkeypatch.setattr(outerMod, "_fitSurrogateCalibrationCurve", spyFit)
    monkeypatch.setattr(outerMod, "_runOuterRound2Repass", lambda *a, **kw: None)

    tr = BusBarTrace(
        measureNumber=1, startSec=0.0, endSec=2.0, noteCountBefore=2, noteCountAfter=2,
        dirty=True, frozen=False, nominalResidualBefore=0.6, nominalResidualAfter=0.5,
        initialResidual=0.6, finalResidual=0.5, residualHistory=[0.6, 0.5], stopReason="max_iters",
    )
    outerMod._runClock2OuterCheckpoint(
        graph=graph, barBounds=[(1, 0.0, 2.0)], barNotesInit={1: notes}, barNotesRefined={1: list(notes)},
        barTraces={1: tr}, barSolves={}, carryInByBar={1: np.zeros(F)}, prevNotesInByBar={1: []},
        hotDb=hotDb, multiBasis=multiBasis, hallProfile=hall, cqtCfg=cqtCfg, codecProfile="none",  # type: ignore[arg-type]
        weights=weights, preset=preset, exportCfg=None, musescorePath=None, ffmpegPath=None, cfg=cfg,
    )
    assert len(capturedGCal) == 1
    assert np.allclose(capturedGCal[0], 1.0, atol=1e-3)


def test_bar_bounds_sorted_deduped_and_canonical_sort_preserves_zero_note_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from engine.calibration.DeTailStore import MultiDynamicBasis
    from engine.synthesis.BusModels import _InnerSolveResult

    cqtCfg = CQTConfig()
    F, T = cqtCfg.nBins, 120
    hotDb = SimpleNamespace(vCqt=np.ones((F, T), dtype=np.float64))
    multiBasis = MultiDynamicBasis(
        presetName="solo_piano", codecProfile="none", synTuningBins=0.0,
        layers={}, keyMaps={}, pitchMaps={}, dynAnchors=(),
    )
    hall = _mkHall()
    cfg = DualClockBusConfig(enableOuterMs4=False, enableDiscreteRefinement=False)

    # Same-onset notes across instruments/voices + cross-bar sustain note
    notes = [
        _mkNote(64, 0.5, 1.0, inst="piano_rh").model_copy(update={"voice": 2}),
        _mkNote(72, 0.5, 1.0, inst="piano_rh").model_copy(update={"voice": 1}),
        _mkNote(36, 1.5, 3.8, inst="piano_rh").model_copy(update={"voice": 1}),
    ]
    graph = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0,
        timeSigNum=4, timeSigDen=4, notes=notes,
        notesPerInstrument={"piano_rh": 3, "piano_lh": 0},
    )

    seenOrder: list[tuple[int, float]] = []

    def fakeInner(**kwargs):
        m = kwargs["measureNumber"]
        bS = kwargs["barStartSec"]
        bE = kwargs["barEndSec"]
        carryIn = kwargs["carryVecIn"]
        seenOrder.append((m, float(np.linalg.norm(carryIn))))
        bNotes = [n.model_copy() for n in kwargs["barNotes"]]
        tr = BusBarTrace(
            measureNumber=m, startSec=bS, endSec=bE, noteCountBefore=len(bNotes),
            noteCountAfter=len(bNotes), dirty=False, frozen=True,
            nominalResidualBefore=0.2, nominalResidualAfter=0.2,
            initialResidual=0.2, finalResidual=0.2, residualHistory=[0.2, 0.2], stopReason="clean_freeze",
        )
        solve = _InnerSolveResult(
            sFinal=np.ones(len(bNotes)), sNominal=np.ones(len(bNotes)),
            residualHistory=[0.2, 0.2], nominalResidual=0.2, finalResidual=0.2,
            alphaDry=1.0, betaHall=0.1, betaCarry=0.0, eqTiltDb=0.0,
            itersExecuted=0, stopReason="clean_freeze", stateSignFlips=0,
            vHatUnweighted=np.zeros((F, 10)), vSurrDryTail=np.zeros((F, 10)),
            carryOut=np.full(F, float(m), dtype=np.float64),
        )
        return bNotes, tr, solve

    monkeypatch.setattr(outerMod, "runInnerFastBusBar", fakeInner)

    # Unsorted AND duplicated barBounds!
    badBounds = [(2, 2.0, 4.0), (1, 0.0, 2.0), (1, 0.0, 2.0)]
    outGraph, rep = outerMod.runDualClockBus(
        graph=graph, hotDb=hotDb, multiBasis=multiBasis, barBounds=badBounds,  # type: ignore[arg-type]
        hallProfile=hall, cqtCfg=cqtCfg, config=cfg,
    )
    # Bar 1 must run first with 0.0 carryIn; Bar 2 second with Bar 1's carryOut (no reverse-time carry, no dup bar 1)
    assert [m for m, _ in seenOrder] == [1, 2]
    assert seenOrder[0][1] == pytest.approx(0.0)
    assert seenOrder[1][1] > 0.0
    assert rep.totalBars == 2

    # Cross-bar sustain C2 (1.5..3.8) & duplicate bar 1 must NOT duplicate notes
    assert len(outGraph.notes) == 3
    # Canonical sort: (onsetSec, instrumentId, voice, -midiPitch) -> voice 1 pitch 72 before voice 2 pitch 64
    assert [(n.onsetSec, n.voice, n.midiPitch) for n in outGraph.notes] == [
        (0.5, 1, 72), (0.5, 2, 64), (1.5, 1, 36)
    ]
    # 0-note instrument key must be preserved!
    assert "piano_lh" in outGraph.notesPerInstrument
    assert outGraph.notesPerInstrument["piano_lh"] == 0
    assert outGraph.notesPerInstrument["piano_rh"] == 3


def test_round2_runs_chronologically_with_fresh_carry_and_no_asymmetric_erasure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from engine.synthesis.BusModels import _InnerSolveResult

    cqtCfg = CQTConfig()
    F = cqtCfg.nBins
    hotDb = SimpleNamespace(vCqt=np.ones((F, 120), dtype=np.float64))
    cfg = DualClockBusConfig(enableOuterMs4=True, maxOuterRounds=2)

    barNotesInit = {1: [_mkNote(60, 0.2, 1.0)], 2: [_mkNote(64, 2.2, 3.0)]}
    barNotesRefined = {1: [_mkNote(60, 0.2, 1.0)], 2: [_mkNote(64, 2.2, 3.0)]}
    barTraces = {
        1: BusBarTrace(
            measureNumber=1, startSec=0.0, endSec=2.0, noteCountBefore=1, noteCountAfter=1,
            dirty=True, frozen=False, nominalResidualBefore=0.7, nominalResidualAfter=0.500,
            initialResidual=0.7, finalResidual=0.500, residualHistory=[0.7, 0.500],
            stopReason="hysteresis_converged", notesPruned=1,
        ),
        2: BusBarTrace(
            measureNumber=2, startSec=2.0, endSec=4.0, noteCountBefore=1, noteCountAfter=1,
            dirty=True, frozen=False, nominalResidualBefore=0.9, nominalResidualAfter=0.600,
            initialResidual=0.9, finalResidual=0.600, residualHistory=[0.9, 0.600],
            stopReason="hysteresis_converged", notesPruned=0,
        ),
    }
    carryInByBar = {1: np.zeros(F, dtype=np.float64), 2: np.full(F, 1.0, dtype=np.float64)}
    prevNotesInByBar = {1: [], 2: []}
    barSolves = {
        1: _InnerSolveResult(
            sFinal=np.ones(1), sNominal=np.ones(1), residualHistory=[0.7, 0.5],
            nominalResidual=0.5, finalResidual=0.5, alphaDry=1.0, betaHall=0.0, betaCarry=0.0,
            eqTiltDb=0.0, itersExecuted=1, stopReason="hysteresis_converged", stateSignFlips=0,
            vHatUnweighted=np.zeros((F, 10)), vSurrDryTail=np.zeros((F, 10)), carryOut=np.full(F, 9.0),
        ),
        2: _InnerSolveResult(
            sFinal=np.ones(1), sNominal=np.ones(1), residualHistory=[0.9, 0.6],
            nominalResidual=0.6, finalResidual=0.6, alphaDry=1.0, betaHall=0.0, betaCarry=0.0,
            eqTiltDb=0.0, itersExecuted=1, stopReason="hysteresis_converged", stateSignFlips=0,
            vHatUnweighted=np.zeros((F, 10)), vSurrDryTail=np.zeros((F, 10)), carryOut=np.full(F, 2.0),
        ),
    }
    callOrder: list[tuple[int, float]] = []

    def fakeInner(**kwargs):
        m = kwargs["measureNumber"]
        callOrder.append((m, float(kwargs["carryVecIn"][0])))
        if m == 1:
            # Worse by +0.004 than Round 1 (0.500) -> MUST NOT erase Round 1's notesPruned=1!
            tr = barTraces[1].model_copy(update={"nominalResidualAfter": 0.504, "notesPruned": 0})
            slv = barSolves[1]
            return list(barNotesInit[1]), tr, slv
        tr = barTraces[2].model_copy(update={"nominalResidualAfter": 0.450})
        slv = barSolves[2]
        return list(barNotesInit[2]), tr, slv

    monkeypatch.setattr(outerMod, "runInnerFastBusBar", fakeInner)

    # Selected is ordered descending by nominalResidualBefore: Bar 2 (0.9) before Bar 1 (0.7)
    selected = [(0.9, 2, 2.0, 4.0), (0.7, 1, 0.0, 2.0)]
    outerMod._runOuterRound2Repass(
        selected=selected, barNotesInit=barNotesInit, barNotesRefined=barNotesRefined,
        barTraces=barTraces, barSolves=barSolves, carryInByBar=carryInByBar,
        prevNotesInByBar=prevNotesInByBar, gCal=np.ones(F), hotDb=hotDb,  # type: ignore[arg-type]
        multiBasis=None, cqtCfg=cqtCfg, hallProfile=_mkHall(), weights=np.ones(F), cfg=cfg,  # type: ignore[arg-type]
    )
    # Must execute chronologically: Bar 1 before Bar 2, and Bar 2 receives Bar 1's fresh carryOut (9.0)
    assert [m for m, _ in callOrder] == [1, 2]
    assert callOrder[1][1] == pytest.approx(9.0)
    # Round 1's improvement on Bar 1 must NOT be erased by +0.004 worse Round 2!
    assert barTraces[1].notesPruned == 1
    assert barTraces[1].nominalResidualAfter == pytest.approx(0.500)
    # Bar 2 strictly improved (0.600 -> 0.450) -> accepted!
    assert barTraces[2].nominalResidualAfter == pytest.approx(0.450)


def test_ssa_bus_baseline_guard_and_zero_frame_dim_mismatch_fail_loud() -> None:
    from engine.calibration.DeTailStore import MultiDynamicBasis
    from engine.coupled.StateTensor import StateTensor
    from engine.synthesis.BusModels import _InnerSolveResult

    cqtCfg = CQTConfig()
    F = cqtCfg.nBins
    hall = _mkHall()
    multiBasis = MultiDynamicBasis(
        presetName="solo_piano", codecProfile="none", synTuningBins=0.0,
        layers={}, keyMaps={}, pitchMaps={}, dynAnchors=(),
    )
    graph = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0,
        timeSigNum=4, timeSigDen=4, notes=[_mkNote(60, 0.1, 1.0)],
    )

    # (a) SSA guard: second write to busBaseline MUST raise RuntimeError without mutating busBaseline (no split-brain!)
    z = StateTensor(runId="fx99_ssa")
    sentinel = {99: "existing"}
    z.commitSlot("busBaseline", "DualClockBus", sentinel)
    z.busBaseline = sentinel  # type: ignore[assignment]
    slv = _InnerSolveResult(
        sFinal=np.ones(1), sNominal=np.ones(1), residualHistory=[0.5, 0.4],
        nominalResidual=0.5, finalResidual=0.4, alphaDry=1.0, betaHall=0.0, betaCarry=0.0,
        eqTiltDb=0.0, itersExecuted=1, stopReason="hysteresis_converged", stateSignFlips=0,
        vHatUnweighted=np.zeros((F, 10)), vSurrDryTail=np.zeros((F, 10)), carryOut=np.zeros(F),
    )
    with pytest.raises(RuntimeError, match="SSA"):
        outerMod._recordFrozenBaselineToStateTensor(
            z, [(1, 0.0, 2.0)], {1: slv}, {1: np.zeros(F)}, F
        )
    assert z.busBaseline is sentinel
    assert z.slots["busBaseline"] is sentinel

    # (b) 0-frame hotDb.vCqt MUST fail-loud (not return fake 0.0 residual!)
    with pytest.raises(ValueError, match="frames|0"):
        outerMod.runDualClockBus(
            graph=graph, hotDb=SimpleNamespace(vCqt=np.zeros((F, 0))),  # type: ignore[arg-type]
            multiBasis=multiBasis, barBounds=[(1, 0.0, 2.0)], hallProfile=hall, cqtCfg=cqtCfg,
        )

    # (c) Bin mismatch hotDb.vCqt vs weights MUST fail-loud with ValueError
    with pytest.raises(ValueError, match="bin|mismatch|shape"):
        outerMod.runDualClockBus(
            graph=graph, hotDb=SimpleNamespace(vCqt=np.ones((176, 20))),  # type: ignore[arg-type]
            multiBasis=multiBasis, barBounds=[(1, 0.0, 2.0)], hallProfile=hall, cqtCfg=cqtCfg,
        )

    # (d) enableOuterMs4=True with preset=None MUST fail-loud (no silent skip!)
    with pytest.raises(ValueError, match="preset"):
        outerMod.runDualClockBus(
            graph=graph, hotDb=SimpleNamespace(vCqt=np.ones((F, 40))),  # type: ignore[arg-type]
            multiBasis=multiBasis, barBounds=[(1, 0.0, 2.0)], hallProfile=hall, cqtCfg=cqtCfg,
            preset=None, config=DualClockBusConfig(enableOuterMs4=True),
        )

    # (e) Empty/1-element history must NOT inflate _isMonotonicHistory
    assert outerMod._isMonotonicHistory([]) is False
    assert outerMod._isMonotonicHistory([0.9]) is False
    assert outerMod._isMonotonicHistory([0.9, 0.7, 0.5]) is True


def test_rf2b3_13_merge_bar_notes_anti_ghost_resurrection_and_anti_swap_duplication() -> None:
    """[RF2B3-13] Cross-bar sustain copies in Bar 2+ are read-only context: no ghost resurrection, no swap duplication."""
    bounds = [(1, 0.0, 2.0), (2, 2.0, 4.0)]
    tr1 = BusBarTrace(
        measureNumber=1, startSec=0.0, endSec=2.0, noteCountBefore=1, noteCountAfter=0,
        dirty=True, frozen=False, notesPruned=1, stopReason="max_iters",
    )
    tr2 = BusBarTrace(
        measureNumber=2, startSec=2.0, endSec=4.0, noteCountBefore=1, noteCountAfter=1,
        dirty=False, frozen=True, stopReason="clean_freeze",
    )
    ghost = _mkNote(36, 0.5, 3.5, inst="piano_lh")

    # (a) Anti Ghost Resurrection: Bar 1 pruned ghost [0.5..3.5s], frozen Bar 2 still carries sustain copy -> 0 notes!
    mergedA, _ = outerMod._mergeBarNotesDedup([], bounds, {1: [], 2: [ghost]}, {1: tr1, 2: tr2})
    assert mergedA == [], f"Cross-bar ghost resurrected by frozen Bar 2: {mergedA}"

    # (b) Anti Duplikasi Swap: Bar 1 owns (36, 0.5, 3.5), Bar 2 swapped its copy to (37, 0.5, 3.5) -> only Bar 1's 36!
    swappedCopy = ghost.model_copy(update={"midiPitch": 37})
    mergedB, _ = outerMod._mergeBarNotesDedup([], bounds, {1: [ghost], 2: [swappedCopy]}, {1: tr1, 2: tr2})
    assert [(n.midiPitch, n.onsetSec, n.offsetSec) for n in mergedB] == [(36, 0.5, 3.5)], (
        f"Bar 2 cross-bar sustain swap duplicated Bar 1 note: {mergedB}"
    )


def test_rf2b3_14_run_dual_clock_bus_forwards_preset_tplcache_and_lossless_rob_bandwidth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[RF2B3-14] `runDualClockBus` syncs `codecBandwidthHz` for lossless `none`, shares `tplCache`, and prunes G#7 ghost."""
    from engine.calibration.DeTailStore import DeTailStore
    from engine.Schema import DeTailRecord
    from engine.spectral.HotSpectralDB import HotSpectralDB
    from engine.synthesis.BusModels import resolveRobCodecBandwidthHz
    from engine.synthesis.BusPhysics import _midiToCqtBin

    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 40
    fsec = float(cqtCfg.frameDurationSec)
    preset = loadPreset("solo_piano")
    hall = _mkHall(rt60=0.4)

    # Calibrate C4 (60) + treble ghost G#7 (MIDI 104, 3322 Hz > 2600 Hz default lossy ceiling!)
    store = DeTailStore(tmp_path / "rf2b3_14.sqlite")
    vec60 = np.zeros(F, dtype=np.float32)
    vec60[_midiToCqtBin(60, cqtCfg)] = 1.0
    vec104 = np.zeros(F, dtype=np.float32)
    vec104[_midiToCqtBin(104, cqtCfg)] = 1.0
    rec60 = DeTailRecord(
        instrumentId="piano_rh", midiPitch=60, dynamic="mf", sampleRate=cqtCfg.sampleRate,
        nCqtBins=F, spectralCentroidHz=261.6, attackRms=0.2, sustainRms=0.15,
        sustainCqtNorm=1.0, tailDecaySec=0.25,
    )
    rec104 = DeTailRecord(
        instrumentId="piano_rh", midiPitch=104, dynamic="mf", sampleRate=cqtCfg.sampleRate,
        nCqtBins=F, spectralCentroidHz=3322.4, attackRms=0.2, sustainRms=0.15,
        sustainCqtNorm=1.0, tailDecaySec=0.25,
    )
    store.upsertMany("solo_piano", [(rec60, vec60, (vec60 * 0.5).astype(np.float32)), (rec104, vec104, (vec104 * 0.5).astype(np.float32))])
    basis = store.loadMultiDynamicBasis("solo_piano", ["piano_rh"], codecProfile="none", cqtCfg=cqtCfg)

    # Observed lossless audio contains ONLY C4 (60), making G#7 (104, 3322 Hz) a pure treble ghost
    vObs = np.zeros((F, T), dtype=np.float32)
    vObs[_midiToCqtBin(60, cqtCfg), 4:32] = 2.0
    nMicro = max(2, T * 2)
    flux = np.zeros((88, nMicro), dtype=np.float32)
    flux[60 - 21, int(round(0.05 / (256.0 / float(cqtCfg.sampleRate))))] = 8.0
    snr = np.full((88, nMicro), -20.0, dtype=np.float32)
    snr[60 - 21, :] = 18.0
    hotDb = HotSpectralDB(
        sampleRate=cqtCfg.sampleRate, hopLength=cqtCfg.hopLength, frameDurationSec=fsec,
        microHopLength=256, microFrameDurationSec=256.0 / float(cqtCfg.sampleRate),
        tuningBins=0.0, vCqt=vObs, cqtFreqsHz=np.zeros(F, dtype=np.float32),
        pitchMagH1=np.zeros((88, nMicro), dtype=np.float32),
        pitchMagH2=np.zeros((88, nMicro), dtype=np.float32),
        pitchSnrDb=snr,
        pitchD2PhiS4=np.zeros((88, nMicro), dtype=np.float32),
        pitchAttackFlux=flux,
        transientFlux=np.zeros(T, dtype=np.float32),
    )
    realC4 = _mkNote(60, 0.05, 0.35, inst="piano_rh")
    ghost = _mkNote(104, 0.05, 0.35, inst="piano_rh")
    graph = CandidateNoteGraph(
        presetName="solo_piano", durationSec=T * fsec, tempoBpm=120.0,
        timeSigNum=4, timeSigDen=4, notes=[realC4, ghost],
    )

    seenBw: list[float] = []
    seenPresets: list[object] = []
    seenCaches: list[object] = []
    origInner = outerMod.runInnerFastBusBar

    def _spyInner(*args, **kwargs):
        seenBw.append(float(kwargs["config"].robConfig.codecBandwidthHz))
        seenPresets.append(kwargs.get("preset"))
        seenCaches.append(kwargs.get("tplCache"))
        return origInner(*args, **kwargs)

    monkeypatch.setattr(outerMod, "runInnerFastBusBar", _spyInner)
    cfg = DualClockBusConfig(
        dirtyBarThreshold=0.05, enableDiscreteRefinement=True, enableFrozenRob=True, enableOuterMs4=False,
    )
    outGraph, rep = outerMod.runDualClockBus(
        graph=graph, hotDb=hotDb, multiBasis=basis, barBounds=[(1, 0.0, T * fsec)],
        hallProfile=hall, cqtCfg=cqtCfg, codecProfile="none", preset=preset, config=cfg,
    )
    expectedBw = resolveRobCodecBandwidthHz("none", cqtCfg.sampleRate)
    assert seenBw == [pytest.approx(expectedBw)], f"Expected lossless ROB bandwidth {expectedBw}, got {seenBw}"
    assert seenPresets == [preset], f"preset not forwarded to runInnerFastBusBar: {seenPresets}"
    assert seenCaches[0] is not None and isinstance(seenCaches[0], dict), "Shared tplCache not forwarded"
    assert [n.midiPitch for n in outGraph.notes] == [60] and rep.totalPruned == 1, (
        f"Lossless G#7 ghost (3322 Hz) was NOT pruned (blocked by stale 2600 Hz ceiling?): notes={outGraph.notes}"
    )
