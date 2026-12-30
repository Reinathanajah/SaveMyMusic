"""RED->GREEN unit tests for W4D2-07: Spectral physics, clock parity, PedalCleaner RAM, PosteriorFuser & ArticulationFSM."""
from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

import librosa
import numpy as np
import pytest

from engine.Config import CQTConfig, SynthesisConfig
from engine.coupled.AcousticGrayZoneOracle import _resolveTranskunTimeScale, _tuningTimeScale
from engine.coupled.PosteriorAttributeFuser import applyT5OnsetAndDualOffsetFusion
from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.spectral import PedalCleaner as pcMod
from engine.spectral.AcousticBleedAndEchoSanitizer import sanitizeAcousticBleedAndEchoes
from engine.spectral.CQTNMF import _consistentStructureBeats
from engine.spectral.GaussNewtonSolver import _stratifiedSubsampleIndices
from engine.spectral.HotSpectralDB import MIDI_MIN_88, buildHotSpectralDb, transkunFrameToWallSec
from engine.spectral.NeuralPiano import PedalSpan, RawPianoNote, transcribePianoPhysicsMultiview
import engine.spectral.NeuralPiano as npMod
from engine.synthesis.ArticulationFSM import applyArticulationFsm


def test_w4d2_07_transkun_clock_zero_drift_at_15c_600s() -> None:
    """PROD-07: transkunFrameToWallSec & AcousticGrayZoneOracle agree with NeuralPiano at +15c, t=600s (< 1 ms)."""
    tc = 15.0
    rho = 2.0 ** (tc / 1200.0)
    targetWall = 600.0
    samples = int(round(targetWall * 44100.0 * rho)) + 352800
    totalFrames = int(round(samples / 1024.0))
    segIdx, frameIdx = divmod(totalFrames, 345)
    tWall = transkunFrameToWallSec(segIdx, frameIdx, tuningCents=tc)
    assert abs(tWall - targetWall) < 0.025
    tExplicit = transkunFrameToWallSec(segIdx, frameIdx, tuningCents=0.0, timeScale=rho)
    assert abs(tWall - tExplicit) < 1e-6
    assert abs(_tuningTimeScale(tc) - rho) < 1e-9
    with StateTensor.openRun("w4d2_07_clock", tuningCents=tc) as st:
        assert abs(_resolveTranskunTimeScale(st) - rho) < 1e-9


def test_w4d2_07_hot_spectral_db_a0_vs_bb0_separation_and_no_midgain_boost() -> None:
    """PROD-08 & PROD-55: A0 vs Bb0 pitchMagH1 separation >= 12 dB and MIDI 58 vs 72 flux sum unity parity."""
    ccfg = CQTConfig()
    sr = ccfg.sampleRate
    t = np.arange(int(sr * 2.5), dtype=np.float64) / float(sr)
    env = np.where(t >= 0.3, 1.0, 0.0)
    yA0 = (0.35 * env * np.sin(2.0 * math.pi * float(librosa.midi_to_hz(21)) * t)).astype(np.float32)
    dbA0 = buildHotSpectralDb(yA0, ccfg)
    h1A0 = float(np.median(dbA0.pitchMagH1[0, 180:360]))
    h1Bb0 = float(np.median(dbA0.pitchMagH1[1, 180:360]))
    sepDb = 20.0 * math.log10((h1A0 + 1e-9) / (h1Bb0 + 1e-9))
    assert sepDb >= 12.0, f"A0 vs Bb0 pitchMagH1 separation too low: {sepDb:.2f} dB (A0={h1A0:.4f}, Bb0={h1Bb0:.4f})"

    y58 = (0.30 * env * np.sin(2.0 * math.pi * float(librosa.midi_to_hz(58)) * t)).astype(np.float32)
    y72 = (0.30 * env * np.sin(2.0 * math.pi * float(librosa.midi_to_hz(72)) * t)).astype(np.float32)
    db58, db72 = buildHotSpectralDb(y58, ccfg), buildHotSpectralDb(y72, ccfg)
    sum58 = float(np.sum(db58.pitchAttackFlux[58 - MIDI_MIN_88]))
    sum72 = float(np.sum(db72.pitchAttackFlux[72 - MIDI_MIN_88]))
    diffDb = 20.0 * math.log10((sum58 + 1e-9) / (sum72 + 1e-9))
    assert abs(diffDb) <= 1.0, f"MIDI 58 midGain still inflated vs MIDI 72: {diffDb:+.2f} dB"


def test_w4d2_07_articulation_120bpm_16th_and_acoustic_offsets_wiring() -> None:
    """PROD-18 & PROD-13: 16th @ 120 BPM unlocks staccato & legato, and acousticOffsetsSec is consumed."""
    ioi = 0.125
    stacNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64 + (i % 4), onsetSec=round(i * ioi, 4), offsetSec=round(i * ioi + 0.040, 4), velocity=80)
        for i in range(4)
    ]
    outStac = applyArticulationFsm(stacNotes, tempoBpm=120.0, synthCfg=SynthesisConfig())
    assert [n.articulation for n in outStac[:3]] == ["staccato", "staccato", "staccato"]

    legNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64 + (i % 4), onsetSec=round(i * ioi, 4), offsetSec=round(i * ioi + 0.122, 4), velocity=80)
        for i in range(4)
    ]
    outLeg = applyArticulationFsm(legNotes, tempoBpm=120.0, synthCfg=SynthesisConfig())
    assert [n.articulation for n in outLeg[:3]] == ["legato", "legato", "legato"]

    # acousticOffsetsSec overrides short notated offsetSec (0.14s -> acoustic 0.48s -> legato on 0.50s IOI)
    shortNotated = [
        NoteEvent(instrumentId="violin", midiPitch=72 + i, onsetSec=0.5 * i, offsetSec=0.5 * i + 0.14, velocity=80)
        for i in range(3)
    ]
    acOffs = [0.48, 0.98, 1.48]
    outAc = applyArticulationFsm(shortNotated, tempoBpm=120.0, acousticOffsetsSec=acOffs)
    assert outAc[0].articulation == "legato" and outAc[1].articulation == "legato"


def test_w4d2_07_pedal_cleaner_hoists_mono_conversion_once() -> None:
    """PROD-57: 200 sustain pedals invoke _audioToFiniteMono exactly once (eliminating 14.8 GB RAM churn)."""
    sr = 16000
    audio = np.zeros(sr * 60, dtype=np.float32)
    pedals = [
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=round(i * 0.28, 4), endSec=round(i * 0.28 + 0.22, 4))
        for i in range(200)
    ]
    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=round(i * 0.28, 4), offsetSec=round(i * 0.28 + 0.20, 4), velocity=80)
        for i in range(200)
    ]
    callCount = 0
    origFn = pcMod._audioToFiniteMono

    def _countingMono(a):
        nonlocal callCount
        callCount += 1
        return origFn(a)

    with patch.object(pcMod, "_audioToFiniteMono", side_effect=_countingMono):
        pcMod._demudPedalsHarmonicHalfpedal(pedals, notes, audio, sr, durationSec=60.0, hallRt60Sec=1.6)
    assert callCount == 1, f"_audioToFiniteMono called {callCount} times instead of 1"


def test_w4d2_07_posterior_fuser_forwards_active_pitches_and_preserves_raw_s0(tmp_path: Path) -> None:
    """PROD-13: PosteriorAttributeFuser forwards concurrent activePitches to DamperOffsetRefiner and separates s0Cal."""
    ccfg = CQTConfig()
    sr = ccfg.sampleRate
    t = np.arange(int(sr * 1.5), dtype=np.float64) / float(sr)
    y = (0.3 * np.sin(2.0 * math.pi * 261.63 * t) + 0.3 * np.sin(2.0 * math.pi * 523.25 * t)).astype(np.float32)
    hotDb = buildHotSpectralDb(y, ccfg, hallProfile=HallAcousticProfile(rt60Sec=0.4))
    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.20, offsetSec=0.90, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.20, offsetSec=0.90, velocity=80),
    ]
    graph = CandidateNoteGraph(presetName="solo_piano", durationSec=1.5, tempoBpm=120.0, notes=notes)
    seenActive: list[set[int] | None] = []
    from engine.coupled import PosteriorAttributeFuser as pafMod
    origRefine = pafMod.refineUnpedaledOffsetA7

    def _spyRefine(midiPitch, onsetSec, notatedOff, hallTrimmed, hotDbArg, hallRt60Sec, activePitches=None):
        seenActive.append(activePitches)
        return origRefine(midiPitch, onsetSec, notatedOff, hallTrimmed, hotDbArg, hallRt60Sec, activePitches=activePitches)

    with StateTensor.openRun("w4d2_07_paf", scratchRoot=tmp_path) as z:
        z.s0Temperature, z.s0Bias = 2.0, 1.0
        z.posteriors = [
            NotePosteriorRecord(48, 0.20, 0.90, 0.90, 0.90, 0.95, 0.95, 0.1, 7.0, 80.0),
            NotePosteriorRecord(60, 0.20, 0.90, 0.90, 0.90, 0.95, 0.95, 0.1, 7.0, 80.0),
        ]
        with patch.object(pafMod, "refineUnpedaledOffsetA7", side_effect=_spyRefine):
            _, rep = applyT5OnsetAndDualOffsetFusion(graph, hotDb, z, hallRt60Sec=0.4)
        assert len(seenActive) == 2 and all(s is not None and len(s) == 1 for s in seenActive)
        assert rep.fusedPosteriors[0].s0Nat == pytest.approx(3.0)
        assert rep.fusedPosteriors[0].s0Cal == pytest.approx(3.0)
        assert z.posteriors[0].s0Nat == pytest.approx(7.0)
        assert z.posteriors[0].s0Cal == pytest.approx(3.0)


def test_w4d2_07_multiview_atomic_state_tensor_gn_stratified_and_nmf_rubato(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """PROD-09, PROD-56, PROD-60, PROD-78: atomic multiview stateTensor, stratified GN, +-25% rubato, bleed rawDurationSec."""
    yLong = (0.3 * np.sin(2.0 * math.pi * 440.0 * np.arange(44100 * 5, dtype=np.float32) / 44100.0)).astype(np.float32)
    stCalls: list[tuple[bool, float]] = []

    def _spyRaw(**kwargs):
        st = kwargs.get("stateTensor")
        ts = float(kwargs.get("timeScale", 1.0))
        stCalls.append((st is not None, ts))
        if st is not None:
            st.posteriors = [NotePosteriorRecord(60, 0.5, 1.0, 1.0, 1.0, 0.9, 0.9, 0.1, 3.0, 80.0)]
        return [RawPianoNote(midiPitch=60, onsetSec=0.5, offsetSec=1.0, velocity=80)], [PedalSpan(ccNumber=64, startSec=0.5, endSec=1.2)]

    monkeypatch.setattr(npMod, "transcribePianoRawTranskun", _spyRaw)
    with StateTensor.openRun("w4d2_07_mv", scratchRoot=tmp_path) as z:
        views, peds = transcribePianoPhysicsMultiview(yLong, sampleRate=44100, tuningCents=15.0, hallRt60Sec=1.8, stateTensor=z)
        assert 3 in views and z.dereverbedProfile is not None
        assert [hasSt for hasSt, _ in stCalls] == [False, False, True]
        assert len(peds) == 1

    # Stratified subsample preserves onset peaks & <= maxTimeSamples
    vObs = np.zeros((16, 1000), dtype=np.float64)
    vObs[:, 123] = 10.0
    vObs[:, 777] = 12.0
    idx = _stratifiedSubsampleIndices(vObs, 120)
    assert len(idx) <= 120 and 123 in idx and 777 in idx

    # CQTNMF rubato tolerance up to 25%
    from engine.Schema import StructureMap
    stRubato = StructureMap(
        sourcePath=Path("r.wav"), durationSec=4.0, sampleRate=44100, globalTempoBpm=100.0,
        beatTimesSec=[0.0, 0.52, 1.04, 1.56, 2.08], segments=[],
    )
    assert len(_consistentStructureBeats(stRubato)) == 5

    # Bleed Pass-1 merge updates rawDurationSec
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    aud = (0.4 * np.sin(2.0 * math.pi * 73.42 * t) * np.exp(-1.5 * t)).astype(np.float32)
    n1 = NoteEvent(instrumentId="piano_lh", midiPitch=38, onsetSec=0.20, offsetSec=0.34, rawDurationSec=0.14, velocity=70)
    n2 = NoteEvent(instrumentId="piano_lh", midiPitch=38, onsetSec=0.34, offsetSec=1.20, rawDurationSec=0.86, velocity=62)
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=[n1, n2])
    outG, _ = sanitizeAcousticBleedAndEchoes(g, aud, sr)
    assert len(outG.notes) == 1 and outG.notes[0].rawDurationSec == pytest.approx(1.0, abs=1e-3)
