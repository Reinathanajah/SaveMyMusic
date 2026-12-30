from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import engine.PipelineFrontend as fe_mod
from engine.conductor.GlobalController import _fermataBeatIndices
from engine.conductor.GridGateRules import _barNumberForBeatIndex
from engine.conductor.RMSGainCalibrator import _extractBreakBeatsFromReport
from engine.conductor.RoutingPolicy import FeatureRoutingPlan, validateRoutingPlanExecutable
from engine.conductor.TempoWaveSmoother import (
    _isPrintedBarTransition,
    _noteBarIndex,
    _printedBarAnchorIdx,
    _printedRankBoundsForBeat,
)
from engine.Config import DNAUniverseConfig, EngineConfig, loadPreset
from engine.coupled.DampedBeliefReinforcement import _restVetoReason
from engine.evaluation.AudioFlowPolarEvaluator import _computeLoudnessAxis
from engine.export.ScoreMapBuilder import _buildBeatIndexedMap
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph, FormMarkerEvent, NoteEvent, SegmentStructure, StructureMap
from engine.structure import analyzeIngressStructure
from engine.structure.BarGridSSOT import (
    beatIndexToMeasureBeat,
    measureBeatSpan,
    measureBeatToBeatIndex,
    measureTimeBounds,
)
from engine.structure.BeatDPTracker import _solve1stateEllisDp, _solve4stateBarPhaseDp
from engine.structure.BeatTracker import _alignRegimeBoundaryBeats
from engine.structure.KeyDetector import _KS_MAJOR, _KS_MINOR
from engine.structure.MeterTempoMap import _detectTempoCurves, _meterPeriodBic
from engine.structure.NeuralKeyPrior import _TEMPERLEY_MAJOR, _TEMPERLEY_MINOR, extractBarKeyFeatures
from engine.structure.PickupAndCadenzaHelpers import disambiguateHalfTimeBeats


def test_w4d2_03_bargrid_ssot_anacrusis_and_all_consumers() -> None:
    """[PROD-06 / LIVE-11a / LIVE-12] Pickup downbeats=[1, 5, 9] maps beat 0 -> M1 and beat 1 -> M2 across consumers."""
    dbs = [1, 5, 9]
    bts = [0.5 * k for k in range(13)]
    assert beatIndexToMeasureBeat(0, dbs, 4, 13) == (1, 0)
    assert beatIndexToMeasureBeat(1, dbs, 4, 13) == (2, 0)
    assert beatIndexToMeasureBeat(4, dbs, 4, 13) == (2, 3)
    assert beatIndexToMeasureBeat(5, dbs, 4, 13) == (3, 0)
    assert measureBeatToBeatIndex(1, 0, dbs, 4, 13) == 0
    assert measureBeatToBeatIndex(2, 0, dbs, 4, 13) == 1
    assert measureBeatToBeatIndex(3, 0, dbs, 4, 13) == 5
    assert measureBeatSpan(1, dbs, 4, 13) == (0, 1)
    assert measureBeatSpan(2, dbs, 4, 13) == (1, 5)
    assert measureTimeBounds(1, bts, dbs, 4) == (0.0, 0.5)
    assert measureTimeBounds(2, bts, dbs, 4) == (0.5, 2.5)

    assert _barNumberForBeatIndex(0, 4.0, dbs) == 1
    assert _barNumberForBeatIndex(1, 4.0, dbs) == 2
    assert _barNumberForBeatIndex(5, 4.0, dbs) == 3

    assert _noteBarIndex(0.05, bts, 120.0, 4, dbs) == 1
    assert _noteBarIndex(0.55, bts, 120.0, 4, dbs) == 2
    printed = ["p", "f", "ff"]
    levels = ("ppp", "pp", "p", "mp", "mf", "f", "ff", "fff")
    assert _isPrintedBarTransition(1, 4, printed, dbs) is True
    assert _isPrintedBarTransition(4, 4, printed, dbs) is False
    assert _printedBarAnchorIdx(1, 4, printed, levels, dbs) == levels.index("f")
    assert _printedRankBoundsForBeat(1, 4, printed, levels, maxDelta=1, downbeatBeatIndices=dbs) == (4, 6)

    bMap = _buildBeatIndexedMap([100.0, 120.0, 121.0, 122.0, 123.0, 130.0], 96, 4, 24, float, dbs, 4)
    assert bMap[0] == {0: 100.0}
    assert bMap[1][0] == 120.0 and bMap[2][0] == 130.0

    brk, _ = _extractBreakBeatsFromReport({"suddenDynamicBreakpoints": [2, 3]}, 4, 13, dbs)
    assert brk == {1, 5}
    ferm = _fermataBeatIndices([FormMarkerEvent(measureNumber=2, markerType="fermata")], 4, 13, dbs)
    assert ferm == {4}

    prop = SimpleNamespace(measureNumber=2, beatInBar=0, instrumentId="piano_rh")
    ac = SimpleNamespace(passesAcoustic=True, zScore=2.5, frameRmsRelDb=-3.0, channel="ok")
    assert _restVetoReason(prop, ac, 4, set(), {"piano_rh": {1}}, dbs) is None  # type: ignore[arg-type]

    liveDb = np.array([-30.0, -20.0, -20.0, -20.0, -20.0, -10.0, -10.0, -10.0, -10.0])
    synDb = liveDb.copy()
    valid = np.ones(len(liveDb), dtype=bool)
    _, _, barCorr, barMae, _ = _computeLoudnessAxis(liveDb, synDb, valid, 4, dbs)
    assert barCorr >= 0.99 and barMae == 0.0


def test_w4d2_03_beat_dp_fermata_no_truncation_and_half_time_disambiguation() -> None:
    """[PROD-05 / PROD-42 / PROD-54] BeatDP survives a 3.5s fermata pause; half-time 80 BPM -> 160 BPM."""
    fpsDp = 50
    nDp = 700
    obs = np.zeros(nDp, dtype=np.float64)
    trueBeats = [0.5 * k for k in range(10)] + [8.0 + 0.5 * k for k in range(10)]
    for t in trueBeats:
        idx = int(round(t * fpsDp))
        if 0 <= idx < nDp:
            obs[max(0, idx - 1) : min(nDp, idx + 2)] = 1.0
    tau50 = np.full(nDp, 25.0, dtype=np.float64)
    segDb100 = np.repeat(obs, 2)
    dp4 = _solve4stateBarPhaseDp(obs, tau50, segDb100, 18.0, 0.85, beatsPerBar=4, decim=2)
    dp1 = _solve1stateEllisDp(obs, tau50, 18.0)
    assert len(dp4) >= 14 and dp4[0] * 0.02 <= 1.2 and dp4[-1] * 0.02 >= 11.5
    assert len(dp1) >= 14 and dp1[0] * 0.02 <= 1.2 and dp1[-1] * 0.02 >= 11.5

    prestoBeats = [0.22 * k for k in range(10)]
    _alignRegimeBoundaryBeats(prestoBeats, newT0=2.20, envBeat=np.ones(400), fps=100, beatsPerBar=4)
    assert len(prestoBeats) == 10

    halfBeats = [0.75 * k for k in range(12)]
    clusters = [(0.75 * k + 0.09375 * j, []) for k in range(11) for j in range(8)]
    fixedBeats, _ = disambiguateHalfTimeBeats(halfBeats, clusters, [], bpmMax=260.0)
    assert len(fixedBeats) == 23
    assert np.median(np.diff(fixedBeats)) == pytest.approx(0.375, abs=0.02)


def test_w4d2_03_meter_bic_68_curve_and_temperley_1999() -> None:
    """[PROD-04 / PROD-52 / PROD-88] 4/4 beats 2/4 across small intro regime; 6/8 curve exact 1x; Temperley 1999 active."""
    rng = np.random.default_rng(7)
    pat4 = np.array([1.2, -0.5, 0.3, -0.8], dtype=np.float64)
    sig = np.tile(pat4, 80) + rng.normal(0.0, 0.15, 320)
    assert _meterPeriodBic(sig, 4, [16]) < _meterPeriodBic(sig, 2, [16])

    smoothBpms = np.array([90.0, 100.0, 110.0, 120.0], dtype=np.float64)
    barStarts = [0.0, 2.0, 3.8, 5.44]
    curves = _detectTempoCurves(smoothBpms, barStarts, timeSigNum=6, regimeBarSet=set(), timeSigDen=8)
    assert len(curves) == 1
    expectedDurLastBar = 60.0 * 3.0 / 120.0
    assert curves[0].endSec == pytest.approx(barStarts[-1] + expectedDurLastBar, abs=0.02)

    assert np.allclose(_KS_MAJOR, [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0])
    assert np.allclose(_KS_MINOR, [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0])
    assert np.allclose(_TEMPERLEY_MAJOR, _KS_MAJOR) and np.allclose(_TEMPERLEY_MINOR, _KS_MINOR)
    fNew = extractBarKeyFeatures(np.ones((2, 12)), np.ones((2, 12)), profileVersion="temperley1999")
    fOld = extractBarKeyFeatures(np.ones((2, 12)), np.ones((2, 12)), profileVersion="ks1982")
    assert fNew.shape == (2, 52) and fOld.shape == (2, 52)


def test_w4d2_03_frontend_universe_v2_causal_order_leadin_and_routing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """[PROD-17 / PROD-44 / PROD-51 / LIVE-10 / LIVE-22] v2 DB priority, causal order, long applause, monophonic fail-loud."""
    v2Path = tmp_path / "dna_universe_v2.smmdna"
    pianoPath = tmp_path / "dna_universe_piano.smmdna"
    basePath = tmp_path / "dna_universe.smmdna"
    v2Path.write_bytes(b"v2")
    pianoPath.write_bytes(b"piano")
    cfg = EngineConfig(preset="solo_piano", dna=DNAUniverseConfig(universeDbPath=basePath))
    assert fe_mod._resolveUniversePath(cfg, loadPreset("solo_piano"), soloPianoMode=True) == v2Path

    expanded = fe_mod._expandAllowedStyleAliases(["baroque", "romantic"])
    assert expanded is not None and {"bach", "chopin", "liszt", "mahler"}.issubset(expanded)

    longNotes = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=22.4, offsetSec=23.0, velocity=80)]
    assert fe_mod._resolveSafeLeadInSec(0.0, [22.4, 22.9, 23.4], longNotes) == pytest.approx(22.4)

    monoPlan = FeatureRoutingPlan(
        presetName="solo_violin", ensembleTier="tier_1a_solo_melodic",
        presetInstrumentCount=1, logicalPlayerCount=1,
        primaryArchetype="bowed_strings", pitchFrontend="monophonic_f0",
    )
    with pytest.raises(NotImplementedError):
        validateRoutingPlanExecutable(monoPlan, soloPianoMode=False, durationSec=12.0, nInstruments=1)

    order: list[str] = []
    baseG = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=4.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.2, offsetSec=0.7, velocity=80)],
    )
    st = StructureMap(
        sourcePath=Path("x.wav"), durationSec=4.0, sampleRate=44100, globalTempoBpm=120.0,
        globalTimeSigNum=4, globalTimeSigDen=4, globalKeyTonic="C", globalKeyMode="major",
        globalKeyFifths=0, globalKeyConfidence=0.0, beatTimesSec=[], leadInSec=0.0,
        segments=[SegmentStructure(segmentIndex=0, startSec=0.0, endSec=4.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=4, keyTonic="C", keyMode="major", keyFifths=0, keyConfidence=0.0, beatTimesSec=[])],
    )
    monkeypatch.setattr(fe_mod, "transcribeSoloPianoNeural", lambda **k: (order.append("decode") or baseG, []))
    monkeypatch.setattr(fe_mod, "applyT5OnsetAndDualOffsetFusion", lambda **k: (order.append("t5") or k["graph"], SimpleNamespace()))
    monkeypatch.setattr(fe_mod, "sanitizeAcousticBleedAndEchoes", lambda **k: (order.append("bleed") or k["graph"], SimpleNamespace()))
    monkeypatch.setattr(fe_mod, "_syncNeuralBeatsAndKeys", lambda **k: (order.append("sync") or k["graph"], k["structure"]))
    fe_mod._runNeuralFrontend(
        audio=np.zeros(44100 * 4, dtype=np.float32), sr=44100, structure=st, preset=loadPreset("solo_piano"),
        hallProf=HallAcousticProfile(rt60Sec=0.2, referenceA4Hz=440.0), soloPianoMode=True, seedNotes=None,
        stateTensor=SimpleNamespace(), hotDb=SimpleNamespace(), runPostCleanup=True,  # type: ignore[arg-type]
    )
    assert order == ["decode", "bleed", "sync", "t5"]

    sIng = analyzeIngressStructure(np.zeros(44100 * 2, dtype=np.float32), 44100, tmp_path / "x.wav")
    assert sIng.beatTimesSec == [] and sIng.durationSec == pytest.approx(2.0)


def test_w4d2_03_cadenza_scaled_divisions_companion_staff_parity() -> None:
    """[NEW PROD BUG] Companion staff in single-staff cadenza (divisions=168, scale=7) must preserve exact 6:4 16ths."""
    import xml.etree.ElementTree as ET
    from engine.export.DurationDecomposer import _decomposeWithMidpoint
    from engine.export.MeasureXMLEmitter import _emitVoiceMeasure

    scale = 7
    divs = 24 * scale
    mDivs = 96 * scale
    chunks = _decomposeWithMidpoint(0, 4 * scale, mDivs, 4, 4, isRest=False, divisions=divs)
    assert chunks == [(28, "16th", 0, True, "16th")]

    evts = [
        (k * 4 * scale, (k + 1) * 4 * scale, 60 + (k % 6), False, False, "mf", "none", 80, False)
        for k in range(24)
    ]
    mEl = ET.Element("measure", number="67")
    _emitVoiceMeasure(mEl, evts, mDivs, voice=1, timeSigNum=4, timeSigDen=4, divisions=divs, staffNum=1)
    notes = mEl.findall("note")
    assert len(notes) == 24
    assert sum(int(n.findtext("duration") or "0") for n in notes) == mDivs
    assert all(n.findtext("type") == "16th" for n in notes)
    assert all(n.findtext("time-modification/actual-notes") == "6" for n in notes)
    assert all(n.findtext("time-modification/normal-notes") == "4" for n in notes)
