from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from engine.Config import CQTConfig, SynthesisConfig
from engine.coupled.PosteriorAttributeFuser import (
    applyT5OnsetAndDualOffsetFusion,
    computeDualOffsetsA7,
    fuseVelocityA9A20,
    refineOnsetA9A3,
)
from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.coupled.TranskunCacheBridge import _mergeSegmentNotes
from engine.ingress.HallReverb import HallAcousticProfile
from engine.neural.transkun.Data import Note
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.spectral.DualBandInterpolator import (
    _demudPedalsHarmonicHalfpedal,
    applyDualBandPerNoteInterpolation,
)
from engine.spectral.HotSpectralDB import buildHotSpectralDb
from engine.synthesis.ArticulationFSM import applyArticulationFsm


def _synthToneAudio(
    notesSpec: list[tuple[int, float, float, float]],
    durationSec: float = 3.0,
    sr: int = 44100,
) -> np.ndarray:
    t = np.arange(int(round(durationSec * sr)), dtype=np.float64) / float(sr)
    y = np.zeros_like(t)
    for midi, t0, t1, decay in notesSpec:
        f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
        mask = (t >= t0) & (t < t1)
        dt = np.maximum(0.0, t[mask] - t0)
        env = np.minimum(1.0, dt / 0.004) * np.exp(-decay * dt)
        y[mask] += 0.35 * env * (np.sin(2.0 * math.pi * f0 * t[mask]) + 0.35 * np.sin(4.0 * math.pi * f0 * t[mask]))
    return y.astype(np.float32)


def test_transkun_8s_stitching_prevents_l813_overwrite_and_dropped_offset() -> None:
    """Verify fixed 8s seam stitching preserves distinct overlapping re-strikes and closes unclosed notes."""
    eventsByType: dict[int, list[Note]] = defaultdict(list)

    # Seg 0: note A [6.00..8.12] (complete) and note B [7.20..8.00] (incomplete across 8s boundary)
    seg0 = [
        Note(start=6.00, end=8.12, pitch=60, velocity=82, hasOnset=True, hasOffset=True),
        Note(start=7.20, end=8.00, pitch=64, velocity=78, hasOnset=True, hasOffset=False),
        Note(start=7.50, end=8.00, pitch=67, velocity=80, hasOnset=True, hasOffset=False),
    ]
    _mergeSegmentNotes(eventsByType, seg0, beginTime=0.0)

    # Seg 1 (shifted by beginTime=8.00):
    # - pitch 60: distinct re-strike at 8.08 (< 8.12): MUST truncate prev to 8.08 and KEEP BOTH notes!
    # - pitch 64: continuation tail at 8.025 (25ms ofValue jitter after 8.00) with hasOnset=False: MUST merge!
    # - pitch 67: unclosed note at 7.50..8.00 followed by new note at 8.40: MUST close prev hasOffset=True!
    seg1 = [
        Note(start=0.08, end=0.55, pitch=60, velocity=88, hasOnset=True, hasOffset=True),
        Note(start=0.025, end=0.60, pitch=64, velocity=78, hasOnset=False, hasOffset=True),
        Note(start=0.40, end=0.90, pitch=67, velocity=84, hasOnset=True, hasOffset=True),
    ]
    _mergeSegmentNotes(eventsByType, seg1, beginTime=8.00)

    # Pitch 60: 2 distinct notes preserved (no destructive L813 deletion!)
    assert len(eventsByType[60]) == 2
    assert abs(eventsByType[60][0].start - 6.00) < 1e-6
    assert abs(eventsByType[60][0].end - 8.08) < 1e-6
    assert eventsByType[60][0].hasOffset is True
    assert abs(eventsByType[60][1].start - 8.08) < 1e-6

    # Pitch 64: stitched cleanly across 25ms boundary jitter
    assert len(eventsByType[64]) == 1
    assert abs(eventsByType[64][0].start - 7.20) < 1e-6
    assert abs(eventsByType[64][0].end - 8.60) < 1e-6
    assert eventsByType[64][0].hasOffset is True

    # Pitch 67: earlier boundary-crossing note closed cleanly instead of silently dropped
    assert len(eventsByType[67]) == 2
    assert eventsByType[67][0].hasOffset is True
    assert abs(eventsByType[67][1].start - 8.40) < 1e-6

    # Duplicate seam re-decode within 45ms deduplicates cleanly
    _mergeSegmentNotes(
        eventsByType,
        [Note(start=0.41, end=0.92, pitch=67, velocity=85, hasOnset=True, hasOffset=True)],
        beginTime=8.00,
    )
    assert len(eventsByType[67]) == 2
    assert abs(eventsByType[67][1].end - 8.92) < 1e-6


def test_t5_posterior_fusion_velocity_onset_and_dual_offsets() -> None:
    """Verify T5 single fusion: A9+A20 velocity, A9+A3 entropy-gated onset, and A7 dual offsets."""
    # 1. A9+A20 entropy-gated Bayesian velocity fusion
    lowEntRec = NotePosteriorRecord(
        midiPitch=60, onsetSec=0.5, offsetSec=1.0, acousticOffsetSec=1.0, notatedOffsetSec=1.0,
        pOnset=0.98, pActive=0.95, hBound=0.15, s0Nat=4.5, velocityMean=96.0, velocityEntropy=0.10,
    )
    hiEntRec = NotePosteriorRecord(
        midiPitch=60, onsetSec=0.5, offsetSec=1.0, acousticOffsetSec=1.0, notatedOffsetSec=1.0,
        pOnset=0.72, pActive=0.70, hBound=1.10, s0Nat=1.2, velocityMean=96.0, velocityEntropy=0.95,
    )
    vLowEnt = fuseVelocityA9A20(rawVelocity=90.0, acousticTarget=60.0, phiDelta=0.0, voicingDelta=0.0, posterior=lowEntRec)
    vHiEnt = fuseVelocityA9A20(rawVelocity=90.0, acousticTarget=60.0, phiDelta=0.0, voicingDelta=0.0, posterior=hiEntRec)
    assert vLowEnt > vHiEnt + 4  # low entropy trusts A9 MSE mean more; high entropy leans toward A20 RMS target

    # 2. Synthesize clean audio: C4(60) attack at 0.500s (sustains to 1.40s under CC64), E4(64) at 1.60s decaying fast by 1.85s
    cqtCfg = CQTConfig()
    audio = _synthToneAudio([(60, 0.500, 1.45, 0.8), (64, 1.600, 1.82, 3.0)], durationSec=2.6, sr=cqtCfg.sampleRate)
    hotDb = buildHotSpectralDb(audio, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=1.8))

    # Confident onset (hBound=0.10, pOnset=0.99) MUST NOT be shifted
    onConf = refineOnsetA9A3(60, 0.508, 0.90, lowEntRec, hotDb)
    assert onConf == 0.508

    # Uncertain onset shifted late (+10ms) moves cleanly toward true attack within +-14ms
    onUnc = refineOnsetA9A3(60, 0.510, 0.90, hiEntRec, hotDb)
    assert abs(onUnc - 0.510) <= 0.0145

    # 3. A7 dual offsets via full applyT5OnsetAndDualOffsetFusion
    pedals = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.45, endSec=1.40)]
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.500, offsetSec=0.800, velocity=88, confidence=0.98),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.600, offsetSec=2.050, velocity=82, confidence=0.96),
    ]
    graph = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.6, tempoBpm=120.0, notes=notes, pedals=pedals,
    )
    with StateTensor.openRun("s08_t5_unit") as z:
        z.posteriors = [
            NotePosteriorRecord(60, 0.500, 0.800, 0.800, 0.800, 0.98, 0.97, 0.12, 4.2, 92.0, 0.25),
            NotePosteriorRecord(64, 1.600, 2.050, 2.050, 2.050, 0.96, 0.92, 0.20, 3.8, 80.0, 0.30),
        ]
        fusedGraph, rep = applyT5OnsetAndDualOffsetFusion(graph, hotDb, z, hallRt60Sec=1.8)
        assert rep.notesProcessed == 2
        assert rep.dualOffsetsSplit == 1
        assert rep.hallTailsTrimmed == 1
        assert "t5Fusion" in z.slots

        # Pedal notation MUST stay intact (not deleted or baked into NoteEvent.offsetSec!)
        assert len(fusedGraph.pedals) == 1
        assert fusedGraph.pedals[0].startSec == 0.45 and fusedGraph.pedals[0].endSec == 1.40

        nC4 = [n for n in fusedGraph.notes if n.midiPitch == 60][0]
        nE4 = [n for n in fusedGraph.notes if n.midiPitch == 64][0]
        rC4 = [r for r in z.posteriors if r.midiPitch == 60][0]
        # C4 notated offset stays at key release ~0.80s, while acousticOffset extends under CC64 toward ~1.40s
        assert abs(nC4.offsetSec - 0.800) < 0.02
        assert abs(rC4.notatedOffsetSec - nC4.offsetSec) < 1e-4
        assert rC4.acousticOffsetSec > rC4.notatedOffsetSec + 0.30
        # Unpedaled E4 dead hall tail (1.82..2.05s silence) trimmed cleanly on notated offset
        assert nE4.offsetSec < 2.02


def test_r8_hall_rt60_wired_to_dualband_and_articulation_fsm() -> None:
    """Verify R8: HallReverb.rt60Sec actively governs DualBandInterpolator & ArticulationFSM."""
    sr = 44100
    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.0, offsetSec=0.40, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.50, offsetSec=0.94, velocity=80),  # D=0.44, IOI=0.50 -> 0.88
        NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=1.00, offsetSec=1.18, velocity=78),  # D=0.18, IOI=0.50 -> 0.36
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.50, offsetSec=2.00, velocity=80),
    ]
    pedals = [
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.98, endSec=1.95),
        PedalEvent(ccNumber=67, pedalType="una_corda", startSec=0.20, endSec=1.20),
    ]
    dummyAudio = np.zeros(sr * 3, dtype=np.float32)

    # 1. DualBandInterpolator R8: hallRt60Sec=2.0 trims overhang vs dry hallRt60Sec=0.0, preserves CC67
    dryPeds = _demudPedalsHarmonicHalfpedal(pedals, notes, dummyAudio, sr, durationSec=3.0, hallRt60Sec=0.0)
    wetPeds = _demudPedalsHarmonicHalfpedal(pedals, notes, dummyAudio, sr, durationSec=3.0, hallRt60Sec=2.0)
    drySust = [p for p in dryPeds if p.pedalType == "sustain"]
    wetSust = [p for p in wetPeds if p.pedalType == "sustain"]
    assert drySust and wetSust
    assert wetSust[0].endSec < drySust[0].endSec - 0.10
    assert any(p.pedalType == "una_corda" for p in wetPeds)

    # 2. DualBandInterpolator skipOnsetShift=True guarantees 0 onset shift (single writer = T5)
    cqtCfg = CQTConfig()
    audio = _synthToneAudio([(60, 0.50, 0.94, 1.5), (62, 1.00, 1.18, 2.0), (64, 1.50, 2.00, 1.5)], 2.5, sr)
    hotDb = buildHotSpectralDb(audio, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=1.8))
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.5, tempoBpm=120.0, notes=notes, pedals=pedals)
    gDb, repDb = applyDualBandPerNoteInterpolation(g, hotDb, audio, sr, cqtCfg, hallRt60Sec=1.8, skipOnsetShift=True)
    assert repDb.notesInterpolated == 0
    assert [n.onsetSec for n in gDb.notes] == [n.onsetSec for n in sorted(notes, key=lambda x: (x.onsetSec, x.instrumentId, x.voice, -x.midiPitch))]

    # 3. ArticulationFSM R8: reverb tail compensation prevents false legato on note 60 (D=0.44, IOI=0.50)
    #    and active CC64 sustain protects note 62 (D=0.18, IOI=0.50) from spurious staccato
    artDry = applyArticulationFsm(notes, tempoBpm=120.0, synthCfg=SynthesisConfig(), hallRt60Sec=0.0, pedals=None)
    artWet = applyArticulationFsm(notes, tempoBpm=120.0, synthCfg=SynthesisConfig(), hallRt60Sec=2.0, pedals=pedals)
    dryByP = {n.midiPitch: n.articulation for n in artDry}
    wetByP = {n.midiPitch: n.articulation for n in artWet}
    assert dryByP[60] == "legato" and wetByP[60] != "legato"
    assert dryByP[62] == "staccato" and wetByP[62] == "none"
