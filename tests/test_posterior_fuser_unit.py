from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from engine.Config import CQTConfig
from engine.coupled.PosteriorAttributeFuser import (
    _buildNextOnsetLookup,
    _estimateAcousticDecayStopSec,
    _estimateSubFrameRiseSec,
    _findActiveSustainEnd,
    _trimUnpedaledHallTail,
    applyT5OnsetAndDualOffsetFusion,
    computeDualOffsetsA7,
    fuseVelocityA9A20,
    refineOnsetA9A3,
)
from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.spectral.HotSpectralDB import MIDI_MIN_88, buildHotSpectralDb


def _synthTone(notes: list[tuple[int, float, float, float]], durationSec: float = 2.5, sr: int = 44100) -> np.ndarray:
    t = np.arange(int(round(durationSec * sr)), dtype=np.float64) / float(sr)
    y = np.zeros_like(t)
    for midi, t0, t1, decay in notes:
        f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
        mask = (t >= t0) & (t < t1)
        dt = np.maximum(0.0, t[mask] - t0)
        env = np.minimum(1.0, dt / 0.004) * np.exp(-decay * dt)
        y[mask] += 0.35 * env * (np.sin(2.0 * math.pi * f0 * t[mask]) + 0.30 * np.sin(4.0 * math.pi * f0 * t[mask]))
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.95:
        y = y * (0.95 / peak)
    return y.astype(np.float32)


def test_t5_fx148_1a_stft_center_true_peak_alignment_and_context_median() -> None:
    """[FX148.1|FATAL] center=True STFT flux peaks at t0 (no -25ms early bias), ctx excludes own attack, no lo-1 jump."""
    microSec = 256.0 / 44100.0  # ~5.805 ms
    nMicro = 200
    tGrid = np.arange(nMicro, dtype=np.float64) * microSec
    t0 = 0.500
    # Symmetric Hann/Gaussian attack flux pulse peaking exactly at t0 (modeling center=True STFT n_fft=4096)
    fluxRow = np.exp(-0.5 * ((tGrid - t0) / 0.016) ** 2).astype(np.float32)
    fluxRow[fluxRow < 1e-3] = 0.0

    tRise, pkVal = _estimateSubFrameRiseSec(fluxRow, microSec, t0)
    assert tRise is not None and pkVal > 0.9, f"Clean isolated note rejected by own attack slope: {(tRise, pkVal)}"
    assert abs(tRise - t0) <= 0.003, f"center=True peak biased early/late: got {tRise:.4f}s vs true {t0:.4f}s"

    # Left-edge saturation case: fluxRow[lo - 1] >= 0.35 * pkVal must NEVER jump outside [lo, hi)
    mOn = int(round(t0 / microSec))
    lo = max(0, mOn - 3)
    flatHigh = np.zeros(nMicro, dtype=np.float32)
    flatHigh[lo - 2 : lo + 4] = np.array([0.80, 0.85, 0.90, 0.95, 1.00, 0.70], dtype=np.float32)
    tEdge, _ = _estimateSubFrameRiseSec(flatHigh, microSec, t0)
    assert tEdge is not None and tEdge >= lo * microSec - 1e-9, (
        f"Left-edge jumped before search window lo ({lo * microSec:.4f}s): got {tEdge}"
    )

    # Zero/negative microSec must fail safely instead of ZeroDivisionError
    assert _estimateSubFrameRiseSec(fluxRow, 0.0, t0) == (None, 0.0)
    assert _estimateSubFrameRiseSec(fluxRow, -0.005, t0) == (None, 0.0)


def test_t5_fx148_1b_nan_guards_close_zero_teleportation_and_gate_bypass() -> None:
    """[FX148.1|FATAL] NaN in onsetSec/hBound/pOnset/fluxRow/atkJumpDb/gTonal never teleports to 0.0s or bypasses gates."""
    microSec = 256.0 / 44100.0
    nMicro = 600
    flux = np.zeros((88, nMicro), dtype=np.float32)
    t0 = 1.000
    m0 = int(round(t0 / microSec))
    flux[60 - MIDI_MIN_88, m0 - 2 : m0 + 3] = np.array([0.3, 0.7, 1.0, 0.6, 0.2], dtype=np.float32)

    stubHotDb = SimpleNamespace(
        pitchAttackFlux=flux,
        microFrameDurationSec=microSec,
        pitchAttackJumpDb=lambda p, t: 18.0,
        pitchTonalMetrics=lambda p, t0s, t1s, archetype="hammered_plucked_poly": (0.9, 20.0, 1.0),
    )
    uncPost = NotePosteriorRecord(60, 1.008, 1.40, 1.40, 1.40, 0.70, 0.70, 1.10, 2.0, 80.0, 0.5)

    # 1. Non-finite onsetSec/offsetSec MUST raise ValueError (never return 0.0)
    with pytest.raises(ValueError):
        refineOnsetA9A3(60, float("nan"), 1.40, uncPost, stubHotDb)
    with pytest.raises(ValueError):
        refineOnsetA9A3(60, 1.008, float("nan"), uncPost, stubHotDb)

    # 2. NaN posterior.hBound MUST NOT teleport onsetSec=1.008 -> 0.0
    nanBoundPost = NotePosteriorRecord(60, 1.008, 1.40, 1.40, 1.40, 0.70, 0.70, float("nan"), 2.0, 80.0, 0.5)
    outNanBound = refineOnsetA9A3(60, 1.008, 1.40, nanBoundPost, stubHotDb)
    assert outNanBound == 1.008, f"NaN hBound teleported/mutated onset: {outNanBound}"

    # 3. NaN inside fluxRow window MUST NOT teleport onsetSec=1.008 -> 0.0
    fluxNan = flux.copy()
    fluxNan[60 - MIDI_MIN_88, m0] = np.nan
    stubNanFlux = SimpleNamespace(
        pitchAttackFlux=fluxNan,
        microFrameDurationSec=microSec,
        pitchAttackJumpDb=lambda p, t: 18.0,
        pitchTonalMetrics=lambda p, t0s, t1s, archetype="hammered_plucked_poly": (0.9, 20.0, 1.0),
    )
    assert refineOnsetA9A3(60, 1.008, 1.40, uncPost, stubNanFlux) == 1.008

    # 4. NaN atkJumpDb or NaN gTonal MUST NOT bypass >= 8.0 / > 0.0 gates
    stubNanAtk = SimpleNamespace(
        pitchAttackFlux=flux,
        microFrameDurationSec=microSec,
        pitchAttackJumpDb=lambda p, t: float("nan"),
        pitchTonalMetrics=lambda p, t0s, t1s, archetype="hammered_plucked_poly": (0.9, 20.0, 1.0),
    )
    assert refineOnsetA9A3(60, 1.008, 1.40, uncPost, stubNanAtk) == 1.008

    stubNanTonal = SimpleNamespace(
        pitchAttackFlux=flux,
        microFrameDurationSec=microSec,
        pitchAttackJumpDb=lambda p, t: 18.0,
        pitchTonalMetrics=lambda p, t0s, t1s, archetype="hammered_plucked_poly": (0.9, 20.0, float("nan")),
    )
    assert refineOnsetA9A3(60, 1.008, 1.40, uncPost, stubNanTonal) == 1.008

    # 5. NaN velocity inputs MUST raise ValueError cleanly
    with pytest.raises(ValueError):
        fuseVelocityA9A20(80.0, float("nan"), 0.0, 0.0, None)


def test_t5_fx148_2a_per_inst_post_shift_next_onset_lookup_and_raw_duration_sync(tmp_path: Path) -> None:
    """[FX148.2|FATAL] _buildNextOnsetLookup isolates per (instrumentId, midiPitch), rebuilds post-shift, syncs rawDurationSec."""
    cqtCfg = CQTConfig()
    audio = _synthTone([(60, 0.50, 1.30, 0.5)], durationSec=2.2, sr=cqtCfg.sampleRate)
    hotDb = buildHotSpectralDb(audio, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=0.4))

    nRh = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.500, offsetSec=1.200, velocity=85, confidence=0.98)
    nLh = NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.700, offsetSec=1.100, velocity=82, confidence=0.98)

    lookup = _buildNextOnsetLookup([nRh, nLh])
    assert ("piano_rh", 60) in lookup and ("piano_lh", 60) in lookup, (
        f"_buildNextOnsetLookup not keyed by (instrumentId, midiPitch): {list(lookup.keys())}"
    )

    graph = CandidateNoteGraph(presetName="solo_piano", durationSec=2.2, tempoBpm=120.0, notes=[nRh, nLh])
    with StateTensor.openRun("fx148_per_inst", scratchRoot=tmp_path) as z:
        z.posteriors = [
            NotePosteriorRecord(60, 0.500, 1.200, 1.200, 1.200, 0.98, 0.95, 0.10, 4.0, 85.0, 0.2),
            NotePosteriorRecord(60, 0.700, 1.100, 1.100, 1.100, 0.98, 0.95, 0.10, 4.0, 82.0, 0.2),
        ]
        fused, _ = applyT5OnsetAndDualOffsetFusion(graph, hotDb, z, hallRt60Sec=0.4)
        outRh = [n for n in fused.notes if n.instrumentId == "piano_rh"][0]
        assert abs(outRh.offsetSec - 1.200) < 1e-3, (
            f"piano_lh C4 at 0.700s cross-truncated piano_rh C4 offsetSec to {outRh.offsetSec}!"
        )
        assert abs((outRh.rawDurationSec or 0.0) - (outRh.offsetSec - outRh.onsetSec)) < 1e-4

    # Preserve rawDurationSec immutable when already set even after T5 trims hall tail (FIX-10 / RF2B4-14)
    audioTrim = _synthTone([(64, 0.50, 0.72, 3.0)], durationSec=2.0, sr=cqtCfg.sampleRate)
    hotDbTrim = buildHotSpectralDb(audioTrim, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=1.6))
    nTrim = NoteEvent(
        instrumentId="piano_rh", midiPitch=64, onsetSec=0.50, offsetSec=0.95,
        velocity=80, confidence=0.98, rawDurationSec=0.45,
    )
    gTrim = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=[nTrim])
    with StateTensor.openRun("fx148_rawdur", scratchRoot=tmp_path) as z2:
        z2.posteriors = [NotePosteriorRecord(64, 0.50, 0.95, 0.95, 0.95, 0.98, 0.95, 0.15, 4.0, 80.0, 0.2)]
        fusedTrim, _ = applyT5OnsetAndDualOffsetFusion(gTrim, hotDbTrim, z2, hallRt60Sec=1.6)
        nt = fusedTrim.notes[0]
        assert nt.offsetSec < 0.90
        assert nt.rawDurationSec == 0.45, (
            f"T5 overwrote immutable rawDurationSec: expected 0.45, got {nt.rawDurationSec}"
        )

    # Tight fast-note re-strike (15ms gap < _MIN_NOTE_DUR_SEC): MUST NOT force overlap notatedOff > nextSamePitchOnset
    fastNotated, _, _ = computeDualOffsetsA7(
        midiPitch=60, onsetSec=0.500, offsetSec=0.530, sustainSpans=[],
        nextSamePitchOnset=0.515, hotDb=hotDb, hallRt60Sec=0.4,
    )
    assert fastNotated <= 0.515 and fastNotated > 0.500, f"Fast re-strike forced overlap: {fastNotated}"


def test_t5_fx148_2b_sustain_end_no_next_pedal_capture_and_hall_tail_protects_sustained() -> None:
    """[FX148.2|FATAL] No next-pedal false capture, merge overlapping pedals, ghost decay stop, protect sustained treble."""
    # 1. Staccato released 20ms BEFORE next pedal starts MUST return None (not 1.40)
    assert _findActiveSustainEnd(0.30, 0.43, [(0.45, 1.40)]) is None, (
        "Staccato note 20ms before next pedal falsely captured next pedal!"
    )

    # 2. Overlapping sustain spans MUST merge and return full merged end 1.40 (not 1.15)
    assert _findActiveSustainEnd(0.50, 0.80, [(0.45, 1.15), (1.05, 1.40)]) == 1.40

    # 3. Silent ghost note (atkPeak <= 1e-6) MUST stop at startCheckSec (NOT extend to maxEndSec=1.40!)
    microSec = 256.0 / 44100.0
    zeroMag = np.zeros(400, dtype=np.float32)
    stopSec = _estimateAcousticDecayStopSec(zeroMag, microSec, onsetSec=0.50, startCheckSec=0.80, maxEndSec=1.40)
    assert stopSec == 0.80, f"Silent ghost note extended to {stopSec} instead of startCheckSec=0.80"

    # 4. Sustained high-register note decaying naturally to 0.06*atkPeak with active SNR=4.0 dB MUST NOT be chopped
    nMicro = 400
    magRow = np.zeros(nMicro, dtype=np.float32)
    snrRow = np.zeros(nMicro, dtype=np.float32)
    mOn = int(round(0.50 / microSec))
    mOff = int(round(0.95 / microSec))
    magRow[mOn : mOff + 1] = np.linspace(1.0, 0.06, mOff - mOn + 1, dtype=np.float32)
    snrRow[mOn : mOff + 1] = 4.0
    keptOff, trimmed = _trimUnpedaledHallTail(magRow, snrRow, microSec, 0.50, 0.95, hallRt60Sec=1.6, midiPitch=84)
    assert not trimmed and abs(keptOff - 0.95) < 1e-4, (
        f"Valid sustained high-register note chopped: keptOff={keptOff}, trimmed={trimmed}"
    )


def test_t5_fx148_3a_velocity_bounds_16_126_and_high_entropy_weight() -> None:
    """[FX148.3|FATAL] Widen default velocity bounds to [16..126] (ppp/fff reachable) & scale high-entropy wA20."""
    vPpp = fuseVelocityA9A20(rawVelocity=20.0, acousticTarget=18.0, phiDelta=0.0, voicingDelta=0.0, posterior=None)
    vFff = fuseVelocityA9A20(rawVelocity=124.0, acousticTarget=126.0, phiDelta=0.0, voicingDelta=0.0, posterior=None)
    assert 16 <= vPpp < 42, f"ppp clamped up to {vPpp} (expected in [16, 42))"
    assert 116 < vFff <= 126, f"fff clamped down to {vFff} (expected in (116, 126])"

    # Uniform maximum-entropy neural posterior (velocityEntropy=1.0) scales wA20 up to 0.56 (natural ceiling)
    maxEntPost = NotePosteriorRecord(60, 0.5, 1.0, 1.0, 1.0, 0.70, 0.70, 1.0, 1.0, 100.0, 1.0)
    vMaxEnt = fuseVelocityA9A20(rawVelocity=100.0, acousticTarget=40.0, phiDelta=0.0, voicingDelta=0.0, posterior=maxEntPost)
    assert 64 <= vMaxEnt <= 68, f"Uniform-entropy posterior wA20=0.56 expected ~66, got {vMaxEnt}"


def test_t5_fx148_3b_ssa_posterior_non_mutation_1to1_matching_and_archetype(tmp_path: Path) -> None:
    """[FX148.3|FATAL] Respect SSA 'posteriors' slot lock, 1-to-1 matching without duplication/loss, & forward archetype."""
    cqtCfg = CQTConfig()
    audio = _synthTone([(60, 0.50, 1.40, 0.7)], durationSec=2.2, sr=cqtCfg.sampleRate)
    hotDb = buildHotSpectralDb(audio, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=1.2))

    # 1. When 'posteriors' SSA slot is already committed by NeuralFrontend, stateTensor.posteriors MUST NOT be overwritten
    pedals = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.45, endSec=1.35)]
    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.500, offsetSec=0.800, velocity=85, confidence=0.98)
    n2 = NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.510, offsetSec=0.820, velocity=82, confidence=0.98)
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.2, tempoBpm=120.0, notes=[n1, n2], pedals=pedals)

    recShared = NotePosteriorRecord(60, 0.500, 0.800, 0.800, 0.800, 0.98, 0.97, 0.12, 4.2, 92.0, 0.25)
    recUnmatched = NotePosteriorRecord(72, 1.500, 1.900, 1.900, 1.900, 0.95, 0.90, 0.15, 3.8, 80.0, 0.20)
    with StateTensor.openRun("fx148_ssa", scratchRoot=tmp_path) as z:
        origList = [recShared, recUnmatched]
        z.posteriors = origList
        z.commitSlot("posteriors", "NeuralFrontend", len(origList))
        _, rep = applyT5OnsetAndDualOffsetFusion(g, hotDb, z, hallRt60Sec=1.2)
        # SSA lock respected: z.posteriors untouched and origList never mutated
        assert z.posteriors is origList and z.posteriors == [recShared, recUnmatched], (
            f"SSA violation: PosteriorAttributeFuser overwrote committed 'posteriors': {z.posteriors}"
        )
        # Fused posteriors published via SSA-owned 't5Fusion' report without duplicating recShared or dropping recUnmatched
        assert len(rep.fusedPosteriors) == 2, (
            f"Expected 2 unique posteriors (1 fused + 1 unmatched preserved), got {len(rep.fusedPosteriors)}"
        )
        pitches = sorted(r.midiPitch for r in rep.fusedPosteriors)
        assert pitches == [60, 72], f"1-to-1 matching aliased or dropped unmatched posterior: pitches={pitches}"

    # 2. Forward archetype='bowed_strings' into hotDb.pitchTonalMetrics
    seenArchetypes: list[str] = []
    microSec = 256.0 / 44100.0
    flux = np.zeros((88, 400), dtype=np.float32)
    m0 = int(round(0.500 / microSec))
    flux[60 - MIDI_MIN_88, m0 - 2 : m0 + 3] = np.array([0.3, 0.7, 1.0, 0.6, 0.2], dtype=np.float32)

    def _mockTonal(p: int, t0s: float, t1s: float, archetype: str = "hammered_plucked_poly") -> tuple[float, float, float]:
        seenArchetypes.append(archetype)
        return (0.2, 14.0, 1.0 if archetype == "bowed_strings" else 0.0)

    stubBowed = SimpleNamespace(
        pitchAttackFlux=flux,
        microFrameDurationSec=microSec,
        pitchAttackJumpDb=lambda p, t: 18.0,
        pitchTonalMetrics=_mockTonal,
    )
    uncPost = NotePosteriorRecord(60, 0.508, 0.90, 0.90, 0.90, 0.72, 0.70, 1.10, 1.5, 80.0, 0.4)
    refinedBowed = refineOnsetA9A3(60, 0.508, 0.90, uncPost, stubBowed, archetype="bowed_strings")
    assert seenArchetypes == ["bowed_strings"] and refinedBowed < 0.508

    # 3. Out-of-range MIDI pitch (outside 21..108) must NOT silently read A0/C8 spectral rows
    oobNotated, oobAcoustic, oobTrimmed = computeDualOffsetsA7(
        midiPitch=12, onsetSec=0.50, offsetSec=0.95, sustainSpans=[(0.45, 1.35)],
        nextSamePitchOnset=None, hotDb=hotDb, hallRt60Sec=1.6,
    )
    assert not oobTrimmed and abs(oobNotated - 0.95) < 1e-4 and abs(oobAcoustic - 1.35) < 1e-4


def test_rf2b4_14_15_raw_duration_immutability_and_past_eof_guards(tmp_path: Path) -> None:
    """[RF2B4-14/15] Keep pre-set rawDurationSec immutable across T5 trim, and guard past-EOF frame indexing."""
    # 1. RF2B4-14: Pre-set rawDurationSec stays immutable; rawDurationSec=None is populated
    cqtCfg = CQTConfig()
    audio = _synthTone([(60, 0.50, 0.72, 3.0)], durationSec=2.0, sr=cqtCfg.sampleRate)
    hotDb = buildHotSpectralDb(audio, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=1.6))
    nFixed = NoteEvent(
        instrumentId="piano_rh", midiPitch=60, onsetSec=0.50, offsetSec=0.95,
        velocity=80, confidence=0.98, rawDurationSec=0.4321,
    )
    nNone = NoteEvent(
        instrumentId="piano_lh", midiPitch=48, onsetSec=0.50, offsetSec=0.95,
        velocity=80, confidence=0.98, rawDurationSec=None,
    )
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=[nFixed, nNone])
    with StateTensor.openRun("rf2b4_14", scratchRoot=tmp_path) as z:
        z.posteriors = [
            NotePosteriorRecord(60, 0.50, 0.95, 0.95, 0.95, 0.98, 0.95, 0.15, 4.0, 80.0, 0.2),
            NotePosteriorRecord(48, 0.50, 0.95, 0.95, 0.95, 0.98, 0.95, 0.15, 4.0, 80.0, 0.2),
        ]
        fused, _ = applyT5OnsetAndDualOffsetFusion(g, hotDb, z, hallRt60Sec=1.6)
        byInst = {n.instrumentId: n for n in fused.notes}
        assert byInst["piano_rh"].offsetSec < 0.90
        assert byInst["piano_rh"].rawDurationSec == 0.4321, (
            f"RF2B4-14: rawDurationSec mutated from 0.4321 to {byInst['piano_rh'].rawDurationSec}"
        )
        assert byInst["piano_lh"].rawDurationSec is not None and byInst["piano_lh"].rawDurationSec > 0.0

    # 2. RF2B4-15: Past-EOF guards in _estimateSubFrameRiseSec, _estimateAcousticDecayStopSec, _trimUnpedaledHallTail
    microSec = 256.0 / 44100.0
    nMicro = 200
    eofSec = nMicro * microSec

    flux = np.zeros(nMicro, dtype=np.float32)
    flux[-1] = 1.0
    assert _estimateSubFrameRiseSec(flux, microSec, eofSec) == (None, 0.0)
    assert _estimateSubFrameRiseSec(flux, microSec, eofSec + 0.50) == (None, 0.0)

    mag = np.zeros(nMicro, dtype=np.float32)
    mag[-1] = 1.0
    assert _estimateAcousticDecayStopSec(mag, microSec, onsetSec=eofSec, startCheckSec=eofSec + 0.1, maxEndSec=eofSec + 0.5) == pytest.approx(eofSec + 0.1)
    assert _estimateAcousticDecayStopSec(mag, microSec, onsetSec=eofSec + 0.2, startCheckSec=eofSec + 0.3, maxEndSec=eofSec + 0.8) == pytest.approx(eofSec + 0.3)

    magTrim = np.zeros(nMicro, dtype=np.float32)
    snrTrim = np.zeros(nMicro, dtype=np.float32)
    mOn = int(round(0.50 / microSec))
    magTrim[mOn : mOn + 20] = 1.0
    snrTrim[mOn : mOn + 20] = 20.0
    pastOff = (nMicro - 1) * microSec + 0.10
    assert _trimUnpedaledHallTail(magTrim, snrTrim, microSec, onsetSec=0.50, notatedOff=pastOff, hallRt60Sec=1.6) == (pastOff, False)
    assert _trimUnpedaledHallTail(magTrim, snrTrim, microSec, onsetSec=eofSec, notatedOff=eofSec + 0.50, hallRt60Sec=1.6) == (eofSec + 0.50, False)


def test_ghp09_syncopated_sustain_tolerance_and_natural_velocity_bounds() -> None:
    """[GHP-09] Syncopated +25ms sustain tolerance for held chords; natural velocity bounds [28..122] & wA20<=0.56."""
    assert _findActiveSustainEnd(0.30, 0.48, [(0.50, 1.50)]) == pytest.approx(1.50)
    assert _findActiveSustainEnd(0.30, 0.43, [(0.45, 1.40)]) is None

    assert fuseVelocityA9A20(18.0, 16.0, 0.0, 0.0, None) == 28
    assert fuseVelocityA9A20(125.0, 126.0, 0.0, 0.0, None) == 122
    maxEntPost = NotePosteriorRecord(60, 0.5, 1.0, 1.0, 1.0, 0.70, 0.70, 1.0, 1.0, 100.0, 1.0)
    vMaxEnt = fuseVelocityA9A20(100.0, 40.0, 0.0, 0.0, maxEntPost)
    assert 65 <= vMaxEnt <= 67, f"Expected wA20=0.56 -> 66, got {vMaxEnt}"


def test_b5b_01_posterior_fuser_normalizes_calibrated_s0(tmp_path: Path) -> None:
    """[B5B-01] PosteriorAttributeFuser normalizes fused posterior s0Nat via StateTensor s0Temperature/s0Bias."""
    cqtCfg = CQTConfig()
    audio = _synthTone([(60, 0.50, 1.10, 0.5)], durationSec=1.8, sr=cqtCfg.sampleRate)
    hotDb = buildHotSpectralDb(audio, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=0.3))
    note = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.50, offsetSec=1.10, velocity=85, confidence=0.98)
    graph = CandidateNoteGraph(presetName="solo_piano", durationSec=1.8, tempoBpm=120.0, notes=[note])
    temp, bias = 1.5, -0.25
    rawS0 = 3.0 * temp + bias

    with StateTensor.openRun("b5b_01_t5", scratchRoot=tmp_path) as z:
        z.s0Temperature = temp
        z.s0Bias = bias
        z.posteriors = [NotePosteriorRecord(60, 0.50, 1.10, 1.10, 1.10, 0.98, 0.95, 0.10, rawS0, 85.0, 0.2)]
        _, rep = applyT5OnsetAndDualOffsetFusion(graph, hotDb, z, hallRt60Sec=0.3)
        assert len(rep.fusedPosteriors) == 1
        assert rep.fusedPosteriors[0].s0Nat == pytest.approx(3.0, abs=1e-5)


