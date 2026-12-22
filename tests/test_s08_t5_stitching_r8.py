from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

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
from engine.spectral.DualBandInterpolator import applyDualBandPerNoteInterpolation
from engine.spectral.HotSpectralDB import buildHotSpectralDb
from engine.spectral.PedalCleaner import _demudPedalsHarmonicHalfpedal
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
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.95:
        y = y * (0.95 / peak)
    return y.astype(np.float32)


def test_transkun_8s_stitching_prevents_l813_overwrite_and_dropped_offset() -> None:
    """Verify 8s seam stitching for notes, 3-segment pedals (-64/-67), and tight 10ms re-strikes."""
    eventsByType: dict[int, list[Note]] = defaultdict(list)

    # Seg 0 (0..8s): pitched notes + sustained pedals -64/-67 crossing seam
    seg0 = [
        Note(start=6.00, end=8.12, pitch=60, velocity=82, hasOnset=True, hasOffset=True),
        Note(start=7.20, end=8.00, pitch=64, velocity=78, hasOnset=True, hasOffset=False),
        Note(start=7.50, end=8.00, pitch=67, velocity=80, hasOnset=True, hasOffset=False),
        Note(start=7.995, end=8.35, pitch=72, velocity=82, hasOnset=True, hasOffset=True),
        Note(start=6.00, end=8.00, pitch=-64, velocity=127, hasOnset=True, hasOffset=False),
        Note(start=7.00, end=8.00, pitch=-67, velocity=127, hasOnset=True, hasOffset=False),
    ]
    _mergeSegmentNotes(eventsByType, seg0, beginTime=0.0)

    # Seg 1 (8..16s): re-strike pitch 60, 25ms jitter pitch 64, close pitch 67, tight 10ms re-strike pitch 72, continue pedals
    seg1 = [
        Note(start=0.08, end=0.55, pitch=60, velocity=88, hasOnset=True, hasOffset=True),
        Note(start=0.025, end=0.60, pitch=64, velocity=78, hasOnset=False, hasOffset=True),
        Note(start=0.40, end=0.90, pitch=67, velocity=84, hasOnset=True, hasOffset=True),
        Note(start=0.005, end=0.50, pitch=72, velocity=86, hasOnset=True, hasOffset=True),
        Note(start=0.00, end=8.00, pitch=-64, velocity=127, hasOnset=False, hasOffset=False),
        Note(start=0.00, end=8.00, pitch=-67, velocity=127, hasOnset=False, hasOffset=False),
    ]
    _mergeSegmentNotes(eventsByType, seg1, beginTime=8.00)

    # Seg 2 (16..24s): close multi-segment sustain (-64) & una_corda (-67)
    seg2 = [
        Note(start=0.00, end=2.50, pitch=-64, velocity=127, hasOnset=False, hasOffset=True),
        Note(start=0.00, end=1.50, pitch=-67, velocity=127, hasOnset=False, hasOffset=True),
    ]
    _mergeSegmentNotes(eventsByType, seg2, beginTime=16.00)

    # Pitch 60: 2 distinct notes preserved
    assert len(eventsByType[60]) == 2, f"Expected 2 pitch-60 notes, got {eventsByType[60]}"
    assert abs(eventsByType[60][0].start - 6.00) < 1e-6 and abs(eventsByType[60][0].end - 8.08) < 1e-6
    assert eventsByType[60][0].hasOffset is True and abs(eventsByType[60][1].start - 8.08) < 1e-6

    # Pitch 64: stitched cleanly across 25ms boundary jitter
    assert len(eventsByType[64]) == 1, f"Expected 1 stitched pitch-64 note, got {eventsByType[64]}"
    assert abs(eventsByType[64][0].start - 7.20) < 1e-6 and abs(eventsByType[64][0].end - 8.60) < 1e-6
    assert eventsByType[64][0].hasOffset is True

    # Pitch 67: earlier boundary-crossing note closed cleanly
    assert len(eventsByType[67]) == 2 and eventsByType[67][0].hasOffset is True and abs(eventsByType[67][1].start - 8.40) < 1e-6

    # Duplicate seam re-decode within 45ms deduplicates cleanly
    _mergeSegmentNotes(
        eventsByType,
        [Note(start=0.41, end=0.92, pitch=67, velocity=85, hasOnset=True, hasOffset=True)],
        beginTime=8.00,
    )
    assert len(eventsByType[67]) == 2 and abs(eventsByType[67][1].end - 8.92) < 1e-6

    # Tight 10ms re-strike (pitch 72): NEVER produces illegal end <= start
    assert len(eventsByType[72]) >= 1
    for ev in eventsByType[72]:
        assert ev.end > ev.start, f"Illegal truncated note with end <= start: {ev}"

    # 3-segment continuous pedals (-64 sustain & -67 una_corda) stitched intact across 0 -> 8 -> 16s
    assert len(eventsByType[-64]) == 1, f"3-segment -64 pedal fractured: {eventsByType[-64]}"
    assert abs(eventsByType[-64][0].start - 6.00) < 1e-6 and abs(eventsByType[-64][0].end - 18.50) < 1e-6
    assert eventsByType[-64][0].hasOffset is True
    assert len(eventsByType[-67]) == 1, f"3-segment -67 pedal fractured: {eventsByType[-67]}"
    assert abs(eventsByType[-67][0].start - 7.00) < 1e-6 and abs(eventsByType[-67][0].end - 17.50) < 1e-6
    assert eventsByType[-67][0].hasOffset is True


def test_t5_posterior_fusion_velocity_onset_and_dual_offsets(tmp_path: Path) -> None:
    """Verify T5 single fusion: A9+A20 velocity (incl. phiDelta/voicingDelta/None), non-vacuous A9+A3 onset, and A7 dual offsets."""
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
    assert vLowEnt > vHiEnt + 4, f"Expected low-entropy vel > high-entropy vel + 4, got {vLowEnt} vs {vHiEnt}"

    # Verify non-zero phiDelta/voicingDelta & posterior=None paths
    vBoosted = fuseVelocityA9A20(rawVelocity=75.0, acousticTarget=75.0, phiDelta=6.0, voicingDelta=4.0, posterior=lowEntRec)
    vBase = fuseVelocityA9A20(rawVelocity=75.0, acousticTarget=75.0, phiDelta=0.0, voicingDelta=0.0, posterior=lowEntRec)
    assert vBoosted > vBase, f"phiDelta/voicingDelta had no upward effect: boosted={vBoosted}, base={vBase}"
    vNoPost = fuseVelocityA9A20(rawVelocity=80.0, acousticTarget=70.0, phiDelta=-3.0, voicingDelta=2.0, posterior=None)
    assert 42 <= vNoPost <= 116, f"posterior=None fused velocity out of bounds: {vNoPost}"

    # 2. Synthesize clean audio: staccato G4(67) at 0.30..0.42s, C4(60) at 0.500..1.45s, E4(64) at 1.60..1.82s
    cqtCfg = CQTConfig()
    audio = _synthToneAudio(
        [(67, 0.300, 0.42, 4.0), (60, 0.500, 1.45, 0.8), (64, 1.600, 1.82, 3.0)],
        durationSec=2.6,
        sr=cqtCfg.sampleRate,
    )
    assert float(np.max(np.abs(audio))) <= 0.96, f"Synthesized audio clipped: peak={float(np.max(np.abs(audio))):.3f}"
    hotDb = buildHotSpectralDb(audio, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=1.8))

    # Confident onset (hBound=0.15, pOnset=0.98) MUST NOT be shifted
    onConf = refineOnsetA9A3(60, 0.508, 0.90, lowEntRec, hotDb)
    assert onConf == 0.508, f"Confident onset was shifted: {onConf}"

    # Non-vacuous check: uncertain onset (+10ms late at 0.510s) MUST move earlier toward true attack 0.500s!
    onUnc = refineOnsetA9A3(60, 0.510, 0.90, hiEntRec, hotDb)
    assert onUnc < 0.510 and abs(onUnc - 0.500) <= 0.008, (
        f"Uncertain onset did not move toward 0.500s: got {onUnc:.4f}s (input=0.510s)"
    )

    # Direct computeDualOffsetsA7 checks: staccato 20ms before pedal + overlapping sustain spans
    stacNotated, stacAcoustic, _ = computeDualOffsetsA7(
        midiPitch=67, onsetSec=0.30, offsetSec=0.43, sustainSpans=[(0.45, 1.40)],
        nextSamePitchOnset=None, hotDb=hotDb, hallRt60Sec=1.8,
    )
    assert stacNotated <= 0.44 and stacAcoustic <= 0.55, (
        f"Staccato note 20ms before pedal falsely extended to full pedal: notated={stacNotated}, acoustic={stacAcoustic}"
    )
    ovNotated, ovAcoustic, _ = computeDualOffsetsA7(
        midiPitch=60, onsetSec=0.50, offsetSec=0.80, sustainSpans=[(0.45, 1.15), (1.05, 1.40)],
        nextSamePitchOnset=None, hotDb=hotDb, hallRt60Sec=1.8,
    )
    assert abs(ovNotated - 0.80) < 0.02 and ovAcoustic >= 1.10, (
        f"Overlapping sustain spans failed to extend acoustic offset: notated={ovNotated}, acoustic={ovAcoustic}"
    )

    # 3. Full applyT5OnsetAndDualOffsetFusion with scratchRoot=tmp_path & tightened E4 hall-tail trim
    pedals = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.45, endSec=1.40)]
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.500, offsetSec=0.800, velocity=88, confidence=0.98),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.600, offsetSec=2.050, velocity=82, confidence=0.96),
    ]
    graph = CandidateNoteGraph(presetName="solo_piano", durationSec=2.6, tempoBpm=120.0, notes=notes, pedals=pedals)
    with StateTensor.openRun("s08_t5_unit", scratchRoot=tmp_path) as z:
        z.posteriors = [
            NotePosteriorRecord(60, 0.500, 0.800, 0.800, 0.800, 0.98, 0.97, 0.12, 4.2, 92.0, 0.25),
            NotePosteriorRecord(64, 1.600, 2.050, 2.050, 2.050, 0.96, 0.92, 0.20, 3.8, 80.0, 0.30),
        ]
        fusedGraph, rep = applyT5OnsetAndDualOffsetFusion(graph, hotDb, z, hallRt60Sec=1.8)
        assert rep.notesProcessed == 2 and rep.dualOffsetsSplit == 1 and rep.hallTailsTrimmed == 1
        assert "t5Fusion" in z.slots
        assert len(fusedGraph.pedals) == 1 and fusedGraph.pedals[0].startSec == 0.45 and fusedGraph.pedals[0].endSec == 1.40

        nC4 = [n for n in fusedGraph.notes if n.midiPitch == 60][0]
        nE4 = [n for n in fusedGraph.notes if n.midiPitch == 64][0]
        rC4 = [r for r in z.posteriors if r.midiPitch == 60][0]
        rE4 = [r for r in z.posteriors if r.midiPitch == 64][0]
        assert abs(nC4.offsetSec - 0.800) < 0.02 and abs(rC4.notatedOffsetSec - nC4.offsetSec) < 1e-4
        assert rC4.acousticOffsetSec > rC4.notatedOffsetSec + 0.30
        assert 1.80 <= nE4.offsetSec <= 1.94, f"E4 dead hall tail trim outside [1.80..1.94]: {nE4.offsetSec}"
        assert abs(rE4.notatedOffsetSec - nE4.offsetSec) < 1e-4, (
            f"rE4.notatedOffsetSec ({rE4.notatedOffsetSec}) desynced from nE4.offsetSec ({nE4.offsetSec})"
        )


def test_r8_hall_rt60_wired_to_dualband_and_articulation_fsm() -> None:
    """Verify R8 with real reverb audio + RT60=0.99/1.01 continuity & 3 decoupled ArticulationFSM calls."""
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
    # Real synthetic reverb audio (0.50..1.75s active, decaying cleanly before 1.95s)
    reverbAudio = _synthToneAudio(
        [(45, 0.00, 0.45, 1.5), (60, 0.50, 0.94, 1.5), (62, 1.00, 1.18, 2.0), (64, 1.50, 1.75, 4.0)],
        durationSec=3.0,
        sr=sr,
    )
    assert float(np.max(np.abs(reverbAudio))) > 0.10, "Synthetic reverb audio unexpectedly silent"

    # 1. PedalCleaner R8: real reverb overhang trim (RT60=2.0 vs 0.0), smooth continuity at RT60=0.99 vs 1.01, & CC67 preserved
    dryPeds = _demudPedalsHarmonicHalfpedal(pedals, notes, reverbAudio, sr, durationSec=3.0, hallRt60Sec=0.0)
    rt99Peds = _demudPedalsHarmonicHalfpedal(pedals, notes, reverbAudio, sr, durationSec=3.0, hallRt60Sec=0.99)
    rt101Peds = _demudPedalsHarmonicHalfpedal(pedals, notes, reverbAudio, sr, durationSec=3.0, hallRt60Sec=1.01)
    wetPeds = _demudPedalsHarmonicHalfpedal(pedals, notes, reverbAudio, sr, durationSec=3.0, hallRt60Sec=2.0)

    drySust = [p for p in dryPeds if p.pedalType == "sustain"]
    rt99Sust = [p for p in rt99Peds if p.pedalType == "sustain"]
    rt101Sust = [p for p in rt101Peds if p.pedalType == "sustain"]
    wetSust = [p for p in wetPeds if p.pedalType == "sustain"]
    assert drySust and rt99Sust and rt101Sust and wetSust
    assert wetSust[0].endSec < drySust[0].endSec - 0.10, f"Wet RT60=2.0 failed overhang trim: {wetSust[0]} vs {drySust[0]}"
    assert abs(rt99Sust[0].endSec - rt101Sust[0].endSec) < 0.02, (
        f"Discontinuity cliff at RT60=1.0s: 0.99->{rt99Sust[0].endSec}, 1.01->{rt101Sust[0].endSec}"
    )
    assert any(p.pedalType == "una_corda" for p in wetPeds), f"Soft una_corda CC67 dropped: {wetPeds}"

    # 2. DualBandInterpolator skipOnsetShift=True guarantees 0 onset shift (multiset identity)
    cqtCfg = CQTConfig()
    hotDb = buildHotSpectralDb(reverbAudio, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=1.8))
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=3.0, tempoBpm=120.0, notes=notes, pedals=pedals)
    gDb, repDb = applyDualBandPerNoteInterpolation(g, hotDb, reverbAudio, sr, cqtCfg, hallRt60Sec=1.8, skipOnsetShift=True)
    assert repDb.notesInterpolated == 0, f"skipOnsetShift=True still shifted {repDb.notesInterpolated} notes"
    assert Counter((n.instrumentId, n.midiPitch, n.onsetSec) for n in gDb.notes) == Counter(
        (n.instrumentId, n.midiPitch, n.onsetSec) for n in notes
    ), "skipOnsetShift=True altered note identities or onsets"

    # 3. Decoupled ArticulationFSM R8: 3 isolated calls indexed by (onsetSec, midiPitch) — ZERO confounding!
    artDryNoPed = applyArticulationFsm(notes, tempoBpm=120.0, synthCfg=SynthesisConfig(), hallRt60Sec=0.0, pedals=None)
    artWetNoPed = applyArticulationFsm(notes, tempoBpm=120.0, synthCfg=SynthesisConfig(), hallRt60Sec=2.0, pedals=None)
    artDryWithPed = applyArticulationFsm(notes, tempoBpm=120.0, synthCfg=SynthesisConfig(), hallRt60Sec=0.0, pedals=pedals)

    dryNoPed = {(n.onsetSec, n.midiPitch): n.articulation for n in artDryNoPed}
    wetNoPed = {(n.onsetSec, n.midiPitch): n.articulation for n in artWetNoPed}
    dryWithPed = {(n.onsetSec, n.midiPitch): n.articulation for n in artDryWithPed}

    # Factor A (hallRt60Sec alone, pedals=None): reverb tail compensation prevents false legato on (0.50, 60)
    assert dryNoPed[(0.50, 60)] == "legato", f"Expected dry (0.50, 60) legato, got {dryNoPed[(0.50, 60)]}"
    assert wetNoPed[(0.50, 60)] != "legato", f"Wet RT60=2.0 alone failed to suppress false legato: {wetNoPed[(0.50, 60)]}"
    # Factor B (pedals alone, hallRt60Sec=0.0): active CC64 sustain protects (1.00, 62) from spurious staccato
    assert dryNoPed[(1.00, 62)] == "staccato", f"Expected dry unpedaled (1.00, 62) staccato, got {dryNoPed[(1.00, 62)]}"
    assert dryWithPed[(1.00, 62)] == "none", f"Pedals alone failed to suppress staccato on (1.00, 62): {dryWithPed[(1.00, 62)]}"
