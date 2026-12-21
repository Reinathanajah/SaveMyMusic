"""
Sprint WP3 Verification Suite (`tests/test_wp3_dual_clock_bus.py`) - ZERO mocks, ZERO `assert`.

Verifies all 5 real-world gates for the Dual-Clock Von Neumann Single-Bus (`dual_clock_bus.py`):
  [WP3-1] Exact Krasnoselskii-Mann `I/2` Monotonic Convergence vs Undamped Oscillation + Statelessness
          on real Evgeny Kissin concert audio (`live_recording.m4a`, 16 bars, real DeTailStore + HotSpectralDB).
  [WP3-2] Inner Fast Bus CPU Speed Gate (`< 50 ms/bar` measured on real Kissin 16-bar concert excerpt).
  [WP3-3] Zero Hall-Reverb Ghost Hallucination Gate on real MuseSounds Core 4.7.8 piano render
          convolved with `RT60 = 2.0s` concert hall reverb + `youtube_opus128` lossy codec.
  [WP3-4] Clean-Bar Zero-Regression Freeze + Dirty-Bar Repair + REAL `MuseScore4.exe` 4.7.8
          Outer Checkpoint Bus calibration & monotonic WAV residual verification.
  [WP3-5] Real Concert Virtuoso Integration & WP4/WP5 Feature Export Check on Arcadi Volodos
          (*Turkish March*) and Yuja Wang (*Flight of the Bumblebee*).
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import EngineConfig, loadPreset
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import CodecProfile, applyForwardCodecArray
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import HallAcousticProfile, estimateHallAcoustics
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.spectral.EigenNewton import buildHotSpectralDb
from engine.spectral.NeuralPiano import splitPianoHandsDp, transcribePianoPhysicsMultiview
from engine.structure.BeatTracker import trackDynamicBeatsAndTempo
from engine.synthesis.DualClockBus import (
    BUS_NOTE_FEAT_DIM,
    DualClockBusConfig,
    computeBusSelfSupervisedTargets,
    extractBusNoteFeatures,
    runDualClockBus,
)
from scipy.signal import fftconvolve
import hashlib
import librosa


def augmentSyntheticPianoWav(
    dryPcm: np.ndarray,
    sampleRate: int,
    rt60Sec: float,
    tuningCents: float,
    codecProfile: str,
    seedKey: str,
    ffmpegPath: Path | None = None,
) -> np.ndarray:
    y = dryPcm.astype(np.float32, copy=True)
    nOrig = len(y)
    if nOrig < 1024:
        return y
    if abs(float(tuningCents)) >= 1.5:
        y = librosa.effects.pitch_shift(
            y=y, sr=sampleRate, n_steps=float(tuningCents) / 100.0, bins_per_octave=12
        ).astype(np.float32)
        y = y[:nOrig] if len(y) >= nOrig else np.pad(y, (0, nOrig - len(y))).astype(np.float32)
    rt60 = float(max(0.0, min(3.0, rt60Sec)))
    if rt60 >= 0.15:
        seed = int(hashlib.sha256(seedKey.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        irLen = min(int(round(rt60 * 1.15 * sampleRate)), int(2.6 * sampleRate))
        tIr = np.arange(irLen, dtype=np.float64) / float(sampleRate)
        tail = rng.standard_normal(irLen) * np.exp(-tIr / max(0.04, rt60 / 6.907755))
        tail = np.convolve(tail, np.array([0.2, 0.3, 0.3, 0.2], dtype=np.float64), mode="same")
        ir = np.zeros(irLen, dtype=np.float64)
        ir[0] = 1.0
        for ms, amp in ((18.0, 0.16), (31.0, -0.12), (47.0, 0.09), (68.0, -0.06)):
            idxR = int(round((ms / 1000.0) * sampleRate))
            if 0 < idxR < irLen:
                ir[idxR] += amp
        tailRms = float(np.sqrt(np.mean(tail * tail))) + 1e-9
        wetGain = float(np.clip(0.18 + 0.14 * rt60, 0.18, 0.48))
        ir += (wetGain / (tailRms * math.sqrt(irLen / 600.0))) * tail
        ir /= float(np.sqrt(np.sum(ir * ir))) + 1e-9
        conv = fftconvolve(y.astype(np.float64), ir, mode="full")[:nOrig]
        rmsIn = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) + 1e-8
        rmsOut = float(np.sqrt(np.mean(conv * conv))) + 1e-8
        y = np.clip(conv * (rmsIn / rmsOut), -0.98, 0.98).astype(np.float32)
    if codecProfile and codecProfile != "none":
        y = applyForwardCodecArray(
            audio=y, codecProfile=codecProfile, sampleRate=sampleRate, ffmpegPath=ffmpegPath  # type: ignore[arg-type]
        )
        y = y[:nOrig] if len(y) >= nOrig else np.pad(y, (0, nOrig - len(y))).astype(np.float32)
    return y.astype(np.float32)


@pytest.fixture(scope="module")
def ecfg() -> EngineConfig:
    return EngineConfig()


@pytest.fixture(scope="module")
def preset():
    return loadPreset("solo_piano")


@pytest.fixture(scope="module")
def store(ecfg: EngineConfig) -> DeTailStore:
    return DeTailStore(ecfg.calibration.calibrationDbPath)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[WP3 VERIFY FAIL] {msg}")


def _buildBarBoundsFromBeats(
    beatTimesSec: list[float],
    beatsPerBar: int,
    maxBars: int,
    durationSec: float,
) -> list[tuple[int, float, float]]:
    bounds: list[tuple[int, float, float]] = []
    if len(beatTimesSec) < beatsPerBar + 1:
        step = max(1.0, durationSec / max(1, maxBars))
        t = 0.0
        m = 1
        while t + 0.4 < durationSec and m <= maxBars:
            bounds.append((m, round(t, 4), round(min(durationSec, t + step), 4)))
            t += step
            m += 1
        return bounds

    m = 1
    i = 0
    while i < len(beatTimesSec) and m <= maxBars:
        t0 = float(beatTimesSec[i])
        j = i + beatsPerBar
        t1 = float(beatTimesSec[j]) if j < len(beatTimesSec) else min(durationSec, t0 + 2.0)
        if t1 > t0 + 0.30 and t0 < durationSec - 0.15:
            bounds.append((m, round(t0, 4), round(min(durationSec, t1), 4)))
            m += 1
        i = j
    return bounds


def _loadRealShardExcerptNotes(
    shardPath: Path,
    maxSec: float,
) -> tuple[list[NoteEvent], list[tuple[int, float, float]]]:
    data = np.load(shardPath, allow_pickle=False)
    mids = data["note_midi"]
    ons = data["note_onset_sec"]
    offs = data["note_offset_sec"]
    vels = data["note_velocity"]
    hands = data["note_pred_hand"]
    beats = [float(b) for b in data["beat_times_sec"] if float(b) <= maxSec + 0.25]

    notes: list[NoteEvent] = []
    for p, t0, t1, v, h in zip(mids, ons, offs, vels, hands):
        if float(t0) >= maxSec - 0.05:
            continue
        t1C = min(maxSec, max(float(t0) + 0.05, float(t1)))
        notes.append(
            NoteEvent(
                instrumentId="piano_rh" if int(h) == 1 else "piano_lh",
                midiPitch=int(p),
                onsetSec=round(float(t0), 4),
                offsetSec=round(t1C, 4),
                velocity=int(np.clip(int(v), 1, 127)),
                rawVelocity=int(np.clip(int(v), 1, 127)),
                confidence=0.88,
                source="neural_piano",
            )
        )
    bounds = _buildBarBoundsFromBeats(beats, beatsPerBar=4, maxBars=12, durationSec=maxSec)
    return notes, bounds


def test_wp3_1_and_2_kissin_i2_convergence_and_speed(
    ecfg: EngineConfig,
    store: DeTailStore,
    preset,
) -> dict[str, object]:
    print("\n=== [WP3-1 & WP3-2] Kissin 16-Bar Real Audio: I/2 Convergence, Oscillation, Statelessness & Speed ===")
    kissinAudio = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind_kissin" / "live_recording.m4a"
    _require(kissinAudio.exists(), f"Missing Kissin concert recording: {kissinAudio}")

    # Decode first 34 seconds (covers slow Lento intro + fiery Allegro con brio virtuoso onset!)
    pcmFull, sr = decodeAudio(kissinAudio, sampleRate=ecfg.cqt.sampleRate, ffmpegPath=ecfg.ffmpegPath)
    excerptSec = 34.0
    pcm = pcmFull[: int(round(excerptSec * sr))]
    hallProf = estimateHallAcoustics(pcm, sampleRate=sr, cqtCfg=ecfg.cqt)
    hotDb = buildHotSpectralDb(pcm, ecfg.cqt, hallProfile=hallProf)

    views, _ = transcribePianoPhysicsMultiview(
        audio=pcm,
        sampleRate=sr,
        tuningCents=hallProf.tuningCents,
        hallRt60Sec=hallProf.rt60Sec,
        enableMultiview=False,
    )
    notes = splitPianoHandsDp(list(views.get(1, [])), rhId="piano_rh", lhId="piano_lh")
    beatRes = trackDynamicBeatsAndTempo(audio=pcm, sampleRate=sr, notes=notes)
    barBounds = _buildBarBoundsFromBeats(beatRes.beatTimesSec, beatsPerBar=4, maxBars=16, durationSec=excerptSec)
    _require(len(barBounds) >= 12, f"Expected >= 12 bars in 34s Kissin excerpt, got {len(barBounds)}")

    codecProf: CodecProfile = "social_lossy_mix"
    multiBasis = store.loadMultiDynamicBasis(
        presetName=preset.name,
        instrumentIds=[i.id for i in preset.instruments],
        codecProfile=codecProf,
    )
    empLoaded = store.loadCodecWeights(preset.name, codecProf)
    empW = empLoaded[0] if empLoaded is not None else None

    graph = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=excerptSec,
        tempoBpm=beatRes.globalTempoBpm,
        timeSigNum=4,
        timeSigDen=4,
        keyFifths=0,
        keyMode="minor",
        notes=notes,
        mixerBypassed=True,
    )

    # Compare pure Krasnoselskii-Mann `I/2` (lam=0.5) vs Undamped full-step (lam=1.0)
    cfgI2 = DualClockBusConfig(
        dampingLambda=0.5,
        operatorStepGamma=1.90,
        maxInnerIters=8,
        hysteresisEps=0.0015,
        enableDiscreteRefinement=False,
        enableEqTilt=False,
        enableOuterMs4=False,
    )
    cfgUndamped = cfgI2.model_copy(update={"dampingLambda": 1.0})

    _, repI2A = runDualClockBus(
        graph=graph,
        hotDb=hotDb,
        multiBasis=multiBasis,
        barBounds=barBounds,
        hallProfile=hallProf,
        cqtCfg=ecfg.cqt,
        codecProfile=codecProf,
        empiricalWeights=empW,
        config=cfgI2,
    )
    _, repI2B = runDualClockBus(
        graph=graph,
        hotDb=hotDb,
        multiBasis=multiBasis,
        barBounds=barBounds,
        hallProfile=hallProf,
        cqtCfg=ecfg.cqt,
        codecProfile=codecProf,
        empiricalWeights=empW,
        config=cfgI2,
    )
    _, repUndamped = runDualClockBus(
        graph=graph,
        hotDb=hotDb,
        multiBasis=multiBasis,
        barBounds=barBounds,
        hallProfile=hallProf,
        cqtCfg=ecfg.cqt,
        codecProfile=codecProf,
        empiricalWeights=empW,
        config=cfgUndamped,
    )

    # Also measure FULL Inner Fast Bus speed WITH EQ tilt + discrete refinement enabled
    cfgFullInner = DualClockBusConfig(
        dampingLambda=0.5,
        maxInnerIters=8,
        enableDiscreteRefinement=True,
        enableEqTilt=True,
        enableOuterMs4=False,
    )
    _, repFullInner = runDualClockBus(
        graph=graph,
        hotDb=hotDb,
        multiBasis=multiBasis,
        barBounds=barBounds,
        hallProfile=hallProf,
        cqtCfg=ecfg.cqt,
        codecProfile=codecProf,
        empiricalWeights=empW,
        config=cfgFullInner,
    )

    print(
        f"  I/2 (lam=0.5): mono={repI2A.monotonicBarsRatio:.4f}, "
        f"res {repI2A.meanResidualBefore:.4f} -> {repI2A.meanResidualAfter:.4f}, "
        f"sign_flips={repI2A.totalStateSignFlips}, speed={repI2A.meanInnerMsPerBar:.2f} ms/bar"
    )
    print(
        f"  Undamped (1.0): mono={repUndamped.monotonicBarsRatio:.4f}, "
        f"res {repUndamped.meanResidualBefore:.4f} -> {repUndamped.meanResidualAfter:.4f}, "
        f"sign_flips={repUndamped.totalStateSignFlips}, speed={repUndamped.meanInnerMsPerBar:.2f} ms/bar"
    )
    print(
        f"  Full Inner Bus (with EQ + discrete): "
        f"res {repFullInner.meanResidualBefore:.4f} -> {repFullInner.meanResidualAfter:.4f}, "
        f"mean_speed={repFullInner.meanInnerMsPerBar:.2f} ms/bar, max_speed={repFullInner.maxInnerMsPerBar:.2f} ms/bar"
    )

    # WP3-1 Gates
    _require(repI2A.monotonicBarsRatio == 1.0, f"I/2 must be 100% monotonic, got {repI2A.monotonicBarsRatio}")
    _require(
        repI2A.meanResidualAfter < repI2A.meanResidualBefore - 0.01,
        f"I/2 failed to decrease residual: {repI2A.meanResidualBefore} -> {repI2A.meanResidualAfter}",
    )
    _require(
        all(t.itersExecuted <= 8 for t in repI2A.barTraces),
        "I/2 exceeded max_inner_iters=8",
    )
    _require(
        repI2A.totalStateSignFlips < repUndamped.totalStateSignFlips,
        f"Expected I/2 sign_flips ({repI2A.totalStateSignFlips}) < Undamped ({repUndamped.totalStateSignFlips})",
    )
    _require(
        repI2A.meanResidualAfter <= repUndamped.meanResidualAfter + 0.005,
        f"I/2 final residual ({repI2A.meanResidualAfter}) worse than undamped ({repUndamped.meanResidualAfter})",
    )
    # Exact stateless reproducibility check across 2 runs
    histA = [t.residualHistory for t in repI2A.barTraces]
    histB = [t.residualHistory for t in repI2B.barTraces]
    _require(histA == histB, "Dual-Clock Bus is NOT pure stateless: 2 identical runs differed!")

    # WP3-2 Speed Gate (< 50 ms/bar on CPU!)
    _require(
        repI2A.meanInnerMsPerBar < 50.0,
        f"I/2 Inner Bus too slow: {repI2A.meanInnerMsPerBar:.2f} ms/bar >= 50 ms/bar",
    )
    _require(
        repFullInner.meanInnerMsPerBar < 50.0,
        f"Full Inner Bus too slow: {repFullInner.meanInnerMsPerBar:.2f} ms/bar >= 50 ms/bar",
    )
    return {
        "kissin_bars": len(barBounds),
        "i2_mono": repI2A.monotonicBarsRatio,
        "i2_res_before": repI2A.meanResidualBefore,
        "i2_res_after": repI2A.meanResidualAfter,
        "i2_sign_flips": repI2A.totalStateSignFlips,
        "undamped_sign_flips": repUndamped.totalStateSignFlips,
        "i2_ms_per_bar": repI2A.meanInnerMsPerBar,
        "full_inner_ms_per_bar": repFullInner.meanInnerMsPerBar,
    }


def test_wp3_3_zero_reverb_tail_hallucination(
    ecfg: EngineConfig,
    store: DeTailStore,
    preset,
) -> dict[str, object]:
    print("\n=== [WP3-3] Zero Hall-Reverb Ghost Hallucination Gate (RT60 = 2.0s Real MuseSounds Piano) ===")
    # 4 bars at 120 BPM (2.0s/bar): Bar 1 fortissimo C-major chords (beats 1 & 4, right into barline!),
    # Bar 2 PURE REST (loud 2.0s hall reverb tail crashing into silent Bar 2!),
    # Bar 3 fortissimo G-major chords (beats 1 & 4), Bar 4 PURE REST (loud 2.0s hall tail!)
    trueNotes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=1.35, velocity=108, rawVelocity=108, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.35, velocity=108, rawVelocity=108, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=1.35, velocity=104, rawVelocity=104, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.0, offsetSec=1.35, velocity=106, rawVelocity=106, source="neural_piano"),
        # Fortissimo beat-4 hit right before silent Bar 2 -> full RT60=2.0s concert-hall bloom into Bar 2!
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=1.50, offsetSec=1.92, velocity=114, rawVelocity=114, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=55, onsetSec=1.50, offsetSec=1.92, velocity=110, rawVelocity=110, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.50, offsetSec=1.92, velocity=114, rawVelocity=114, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.50, offsetSec=1.92, velocity=110, rawVelocity=110, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.50, offsetSec=1.92, velocity=112, rawVelocity=112, source="neural_piano"),
        # Bar 2 [2.0, 4.0): SILENT SCORE -> LOUD 2.0s CONCERT HALL REVERB TAIL IN AUDIO!
        # Bar 3 [4.0, 6.0): G-major chords (beats 1 & 4)
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=4.0, offsetSec=5.35, velocity=108, rawVelocity=108, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=59, onsetSec=4.0, offsetSec=5.35, velocity=104, rawVelocity=104, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=4.0, offsetSec=5.35, velocity=106, rawVelocity=106, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=4.0, offsetSec=5.35, velocity=108, rawVelocity=108, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=5.50, offsetSec=5.92, velocity=114, rawVelocity=114, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=50, onsetSec=5.50, offsetSec=5.92, velocity=110, rawVelocity=110, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=59, onsetSec=5.50, offsetSec=5.92, velocity=110, rawVelocity=110, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=5.50, offsetSec=5.92, velocity=112, rawVelocity=112, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=5.50, offsetSec=5.92, velocity=114, rawVelocity=114, source="neural_piano"),
        # Bar 4 [6.0, 8.0): SILENT SCORE -> LOUD 2.0s CONCERT HALL REVERB TAIL IN AUDIO!
    ]
    barBounds = [(1, 0.0, 2.0), (2, 2.0, 4.0), (3, 4.0, 6.0), (4, 6.0, 8.0)]
    graph = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=8.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        keyFifths=0,
        keyMode="major",
        notes=trueNotes,
        mixerBypassed=True,
    )

    with tempfile.TemporaryDirectory(prefix="smm_wp3_rt60_") as tmpdir:
        tmp = Path(tmpdir)
        xmlP = tmp / "rt60_probe.musicxml"
        wavP = tmp / "rt60_probe.wav"
        writeMusicxmlScore(graph=graph, preset=preset, outMusicxml=xmlP, title="WP3 RT60 Probe", exportCfg=ecfg.export)
        runMusescoreBatch([(xmlP, wavP)], musescorePath=ecfg.musescorePath)
        _require(wavP.exists(), "MuseScore4.exe failed to render WP3 RT60 probe WAV!")
        dryPcm, sr = decodeAudio(wavP, sampleRate=ecfg.cqt.sampleRate, ffmpegPath=ecfg.ffmpegPath)
        nTarget = int(round(8.0 * sr))
        if len(dryPcm) < nTarget:
            dryPcm = np.pad(dryPcm, (0, nTarget - len(dryPcm)), mode="constant").astype(np.float32)
        else:
            dryPcm = dryPcm[:nTarget]

        # Physical RT60 = 2.0s concert-hall convolution (45% wet energy) + real YouTube Opus 128k codec
        from scipy.signal import fftconvolve

        rng = np.random.default_rng(20261212)
        rt60 = 2.0
        irLen = int(round(2.4 * sr))
        tIr = np.arange(irLen, dtype=np.float64) / float(sr)
        tau = rt60 / 6.907755
        tail = rng.standard_normal(irLen) * np.exp(-tIr / tau)
        # Gentle hall air-absorption smoothing
        tail = np.convolve(tail, np.array([0.2, 0.3, 0.3, 0.2], dtype=np.float64), mode="same")
        tailEnergy = float(np.sqrt(np.sum(tail * tail))) + 1e-9
        # Wet-to-dry energy ratio = 0.70 (true reverberant concert hall!)
        ir = (0.70 / tailEnergy) * tail
        ir[0] += 1.0
        for ms, amp in ((19.0, 0.18), (34.0, -0.14), (53.0, 0.11), (78.0, -0.08)):
            ir[int(round((ms / 1000.0) * sr))] += amp
        wetRaw = fftconvolve(dryPcm.astype(np.float64), ir, mode="full")[:nTarget]
        rmsIn = float(np.sqrt(np.mean(dryPcm.astype(np.float64) ** 2))) + 1e-8
        rmsOut = float(np.sqrt(np.mean(wetRaw * wetRaw))) + 1e-8
        wetPcm = np.clip(wetRaw * (rmsIn / rmsOut), -0.98, 0.98).astype(np.float32)
        wetPcm = applyForwardCodecArray(
            audio=wetPcm,
            codecProfile="youtube_opus128",
            sampleRate=sr,
            ffmpegPath=ecfg.ffmpegPath,
        )[:nTarget]

    # Confirm reverb tail genuinely carries LOUD audible energy entering Bar 2 & Bar 4!
    bar2Rms = float(np.sqrt(np.mean(wetPcm[int(2.05 * sr) : int(3.05 * sr)] ** 2)))
    bar1Rms = float(np.sqrt(np.mean(wetPcm[: int(1.95 * sr)] ** 2)))
    print(f"  Verified loud RT60=2.0s hall tail: Bar 2 RMS = {bar2Rms:.5f} ({bar2Rms / (bar1Rms + 1e-9):.3f}x Bar 1)")
    _require(bar2Rms > 0.08 * bar1Rms, f"Reverb tail too quiet in Bar 2 ({bar2Rms:.5f} vs {bar1Rms:.5f})")

    hallProf = HallAcousticProfile(rt60Sec=2.0, hfDampingRatio=0.65, wetDryRatio=0.45, hallClass="concert_hall")
    hotDb = buildHotSpectralDb(wetPcm, ecfg.cqt, hallProfile=hallProf)
    codecProf: CodecProfile = "youtube_opus128"
    multiBasis = store.loadMultiDynamicBasis(
        presetName=preset.name,
        instrumentIds=[i.id for i in preset.instruments],
        codecProfile=codecProf,
    )
    empLoaded = store.loadCodecWeights(preset.name, codecProf)
    empW = empLoaded[0] if empLoaded is not None else None

    # Deliberately aggressive dirty_bar_threshold=0.15 so EVERY bar (including silent Bars 2 & 4!) is audited
    cfgReverb = DualClockBusConfig(
        dampingLambda=0.5,
        dirtyBarThreshold=0.15,
        enableDiscreteRefinement=True,
        enableOuterMs4=False,
    )
    outGraph, rep = runDualClockBus(
        graph=graph,
        hotDb=hotDb,
        multiBasis=multiBasis,
        barBounds=barBounds,
        hallProfile=hallProf,
        cqtCfg=ecfg.cqt,
        codecProfile=codecProf,
        empiricalWeights=empW,
        config=cfgReverb,
    )

    for tr in rep.barTraces:
        print(
            f"  Bar {tr.measureNumber}: notes {tr.noteCountBefore}->{tr.noteCountAfter} "
            f"(+{tr.notesAdded}/-{tr.notesPruned}/~{tr.notesSwapped}), "
            f"res {tr.initialResidual:.4f}->{tr.finalResidual:.4f}, "
            f"beta_hall={tr.betaHall:.3f}, beta_carry={tr.betaCarry:.3f}"
        )

    bar2Tr = rep.barTraces[1]
    bar4Tr = rep.barTraces[3]
    _require(bar2Tr.notesAdded == 0 and bar2Tr.noteCountAfter == 0, f"Hallucinated notes in RT60=2.0s Bar 2: {bar2Tr}")
    _require(bar4Tr.notesAdded == 0 and bar4Tr.noteCountAfter == 0, f"Hallucinated notes in RT60=2.0s Bar 4: {bar4Tr}")
    _require(rep.totalAdded == 0, f"Unexpectedly hallucinated {rep.totalAdded} notes under RT60=2.0s reverb!")
    _require(rep.totalPruned == 0, f"False pruned {rep.totalPruned} true chord notes under RT60=2.0s reverb!")
    _require(len(outGraph.notes) == len(trueNotes), f"Note count drifted: {len(outGraph.notes)} vs {len(trueNotes)}")

    return {
        "rt60_bar2_rms_ratio": round(bar2Rms / (bar1Rms + 1e-9), 4),
        "bar2_carry_beta": bar2Tr.betaCarry,
        "bar4_carry_beta": bar4Tr.betaCarry,
        "total_hallucinated": rep.totalAdded,
        "total_false_pruned": rep.totalPruned,
    }


def test_wp3_4_dirty_bar_repair_clean_freeze_and_outer_ms4(
    ecfg: EngineConfig,
    store: DeTailStore,
    preset,
) -> dict[str, object]:
    print("\n=== [WP3-4] Clean-Bar Freeze + Dirty-Bar Repair + REAL MuseScore4.exe 4.7.8 Outer Checkpoint Bus ===")
    # Ground-truth 4-bar solo piano piece (120 BPM, 4/4, 2.0s/bar):
    #   Bar 1 [0.0..2.0]: Clean C-major arpeggio + bass (CLEAN)
    #   Bar 2 [2.0..4.0]: Clean F-major -> G-major progression (CLEAN)
    #   Bar 3 [4.0..6.0]: Clean A-minor chords -> we will inject 1 GHOST (F#5) + 1 SEMITONE ERROR (E4->F4)!
    #   Bar 4 [6.0..8.0]: Clean C-major cadence -> we will DELETE 1 prominent struck note (G5 at t=7.0s)!
    gtNotes = [
        # Bar 1
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=1.9, velocity=86, rawVelocity=86, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.95, velocity=88, rawVelocity=88, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.5, offsetSec=1.45, velocity=86, rawVelocity=86, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.0, offsetSec=1.95, velocity=90, rawVelocity=90, source="neural_piano"),
        # Bar 2
        NoteEvent(instrumentId="piano_lh", midiPitch=41, onsetSec=2.0, offsetSec=2.95, velocity=86, rawVelocity=86, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=65, onsetSec=2.0, offsetSec=2.95, velocity=88, rawVelocity=88, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=3.0, offsetSec=3.95, velocity=88, rawVelocity=88, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=3.0, offsetSec=3.95, velocity=86, rawVelocity=86, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=3.0, offsetSec=3.95, velocity=90, rawVelocity=90, source="neural_piano"),
        # Bar 3 (true notes: A2 + E4 + A4 + C5 on beat 1, then E3 + G#4 + B4 on beat 3)
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=4.0, offsetSec=4.95, velocity=90, rawVelocity=90, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=4.0, offsetSec=4.95, velocity=92, rawVelocity=92, source="neural_piano"),  # will be corrupted 64->65!
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=4.0, offsetSec=4.95, velocity=88, rawVelocity=88, source="neural_piano"),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=5.0, offsetSec=5.95, velocity=86, rawVelocity=86, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=68, onsetSec=5.0, offsetSec=5.95, velocity=90, rawVelocity=90, source="neural_piano"),
        # Bar 4 (true notes: C3 + C5 on beat 1, then prominent high G5 on beat 3 -> will be DELETED!)
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=6.0, offsetSec=6.95, velocity=88, rawVelocity=88, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=6.0, offsetSec=6.95, velocity=90, rawVelocity=90, source="neural_piano"),
        NoteEvent(instrumentId="piano_rh", midiPitch=79, onsetSec=7.0, offsetSec=7.90, velocity=98, rawVelocity=98, source="neural_piano"),  # will be DELETED!
    ]
    barBounds = [(1, 0.0, 2.0), (2, 2.0, 4.0), (3, 4.0, 6.0), (4, 6.0, 8.0)]
    gtGraph = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=8.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        keyFifths=0,
        keyMode="major",
        notes=gtNotes,
        mixerBypassed=True,
    )

    with tempfile.TemporaryDirectory(prefix="smm_wp3_outer_gt_") as tmpdir:
        tmp = Path(tmpdir)
        xmlP = tmp / "gt_4bar.musicxml"
        wavP = tmp / "gt_4bar.wav"
        writeMusicxmlScore(graph=gtGraph, preset=preset, outMusicxml=xmlP, title="WP3 4-Bar GT", exportCfg=ecfg.export)
        runMusescoreBatch([(xmlP, wavP)], musescorePath=ecfg.musescorePath)
        _require(wavP.exists(), "MuseScore4.exe failed to render WP3 4-bar GT WAV!")
        dryPcm, sr = decodeAudio(wavP, sampleRate=ecfg.cqt.sampleRate, ffmpegPath=ecfg.ffmpegPath)
        nTarget = int(round(8.0 * sr))
        dryPcm = dryPcm[:nTarget] if len(dryPcm) >= nTarget else np.pad(dryPcm, (0, nTarget - len(dryPcm))).astype(np.float32)

        obsPcm = augmentSyntheticPianoWav(
            dryPcm=dryPcm,
            sampleRate=sr,
            rt60Sec=1.1,
            tuningCents=6.0,
            codecProfile="youtube_opus128",
            seedKey="wp3_4bar_outer_test",
            ffmpegPath=ecfg.ffmpegPath,
        )

    # Build corrupted hypothesis graph (Bars 1-2 clean; Bar 3 wrong pitch + ghost; Bar 4 missing G5!)
    corruptedNotes: list[NoteEvent] = []
    for n in gtNotes:
        if abs(n.onsetSec - 4.0) < 0.05 and n.midiPitch == 64:
            # Corrupt E4 (64) -> F4 (65) (semitone error!)
            corruptedNotes.append(n.model_copy(update={"midiPitch": 65}))
        elif abs(n.onsetSec - 7.0) < 0.05 and n.midiPitch == 79:
            # Drop G5 (79) completely (missing note!)
            continue
        else:
            corruptedNotes.append(n.model_copy())
    # Inject a completely fake ghost note in Bar 3 beat 3 (F#5 = 78, absent from audio!)
    corruptedNotes.append(
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=78,
            onsetSec=5.0,
            offsetSec=5.90,
            velocity=94,
            rawVelocity=94,
            source="neural_piano",
        )
    )
    corruptedNotes.sort(key=lambda n: (n.onsetSec, n.midiPitch))

    hypGraph = gtGraph.model_copy(update={"notes": corruptedNotes})
    hallProf = estimateHallAcoustics(obsPcm, sampleRate=sr, cqtCfg=ecfg.cqt)
    hotDb = buildHotSpectralDb(obsPcm, ecfg.cqt, hallProfile=hallProf)
    codecProf: CodecProfile = "youtube_opus128"
    multiBasis = store.loadMultiDynamicBasis(
        presetName=preset.name,
        instrumentIds=[i.id for i in preset.instruments],
        codecProfile=codecProf,
    )
    empLoaded = store.loadCodecWeights(preset.name, codecProf)
    empW = empLoaded[0] if empLoaded is not None else None

    # Set dirty threshold cleanly between clean bars (~0.18-0.30) and corrupted bars (~0.45-0.75)
    cfgOuter = DualClockBusConfig(
        dampingLambda=0.5,
        dirtyBarThreshold=0.38,
        enableDiscreteRefinement=True,
        enableEqTilt=True,
        enableOuterMs4=True,
        maxOuterRounds=2,
        topKDirtyBars=4,
    )
    repairedGraph, rep = runDualClockBus(
        graph=hypGraph,
        hotDb=hotDb,
        multiBasis=multiBasis,
        barBounds=barBounds,
        hallProfile=hallProf,
        cqtCfg=ecfg.cqt,
        codecProfile=codecProf,
        empiricalWeights=empW,
        preset=preset,
        exportCfg=ecfg.export,
        musescorePath=ecfg.musescorePath,
        ffmpegPath=ecfg.ffmpegPath,
        config=cfgOuter,
    )

    for tr in rep.barTraces:
        print(
            f"  Bar {tr.measureNumber}: dirty={tr.dirty}, frozen={tr.frozen}, "
            f"notes {tr.noteCountBefore}->{tr.noteCountAfter} (+{tr.notesAdded}/-{tr.notesPruned}/~{tr.notesSwapped}), "
            f"nom_res {tr.nominalResidualBefore:.4f}->{tr.nominalResidualAfter:.4f}, "
            f"outer_ms4={tr.outerMs4ResidualBefore}->{tr.outerMs4ResidualAfter} (rb={tr.outerRolledBack})"
        )
    print(
        f"  Outer Checkpoint Bus: rounds={rep.outerRoundsExecuted}, checked={rep.outerBarsChecked}, "
        f"surrogate_gap {rep.surrogateGapBefore} -> {rep.surrogateGapAfter}"
    )

    tr1, tr2, tr3, tr4 = rep.barTraces
    # Clean bars 1 & 2 MUST have ZERO edits / zero regressions!
    _require(
        (tr1.notesPruned + tr1.notesSwapped + tr1.notesAdded) == 0,
        f"Clean Bar 1 was mutated! {tr1}",
    )
    _require(
        (tr2.notesPruned + tr2.notesSwapped + tr2.notesAdded) == 0,
        f"Clean Bar 2 was mutated! {tr2}",
    )
    # Bar 3 (ghost + semitone error) MUST be detected as dirty, repaired, and improved in REAL MS4.7.8 WAV!
    _require(tr3.dirty and tr3.outerChecked, f"Dirty Bar 3 was not checked by Outer MS4 Bus: {tr3}")
    _require(
        (tr3.notesPruned + tr3.notesSwapped) >= 1,
        f"Dirty Bar 3 failed to prune ghost or swap semitone error: {tr3}",
    )
    _require(
        tr3.outerMs4ResidualBefore is not None
        and tr3.outerMs4ResidualAfter is not None
        and tr3.outerMs4ResidualAfter < tr3.outerMs4ResidualBefore - 0.01,
        f"Bar 3 REAL MS4.7.8 WAV residual did not improve: {tr3.outerMs4ResidualBefore} -> {tr3.outerMs4ResidualAfter}",
    )
    # Verify ghost F#5 (78) removed and E4 (64) restored in Bar 3
    bar3Pitches = sorted(n.midiPitch for n in repairedGraph.notes if 4.0 <= n.onsetSec < 6.0)
    print(f"  Bar 3 repaired pitches: {bar3Pitches} (expected true: [45, 52, 64, 68, 72])")
    _require(78 not in bar3Pitches, f"Injected ghost F#5 (78) survived in Bar 3: {bar3Pitches}")
    _require(64 in bar3Pitches, f"Semitone error F4->E4 (64) was not repaired in Bar 3: {bar3Pitches}")

    # Bar 4 (missing G5 = 79) MUST be detected as dirty, recovered, and improved in REAL MS4.7.8 WAV!
    _require(tr4.dirty and tr4.outerChecked, f"Dirty Bar 4 was not checked by Outer MS4 Bus: {tr4}")
    _require(tr4.notesAdded >= 1, f"Missing G5 note was not recovered in Bar 4: {tr4}")
    _require(
        tr4.outerMs4ResidualBefore is not None
        and tr4.outerMs4ResidualAfter is not None
        and tr4.outerMs4ResidualAfter < tr4.outerMs4ResidualBefore - 0.01,
        f"Bar 4 REAL MS4.7.8 WAV residual did not improve: {tr4.outerMs4ResidualBefore} -> {tr4.outerMs4ResidualAfter}",
    )
    bar4Pitches = sorted(n.midiPitch for n in repairedGraph.notes if 6.0 <= n.onsetSec <= 8.0)
    print(f"  Bar 4 repaired pitches: {bar4Pitches} (expected true: [48, 72, 79])")
    _require(79 in bar4Pitches, f"Missing G5 (79) was not recovered in Bar 4: {bar4Pitches}")

    _require(rep.outerRoundsExecuted >= 1, "Outer Checkpoint Bus did not execute!")
    _require(
        rep.surrogateGapBefore is not None
        and rep.surrogateGapAfter is not None
        and rep.surrogateGapAfter <= rep.surrogateGapBefore + 1e-6,
        f"Outer surrogate calibration gap regressed: {rep.surrogateGapBefore} -> {rep.surrogateGapAfter}",
    )

    return {
        "clean_bars_edits": (tr1.notesPruned + tr1.notesSwapped + tr1.notesAdded) + (tr2.notesPruned + tr2.notesSwapped + tr2.notesAdded),
        "bar3_ms4_before": tr3.outerMs4ResidualBefore,
        "bar3_ms4_after": tr3.outerMs4ResidualAfter,
        "bar3_pitches": bar3Pitches,
        "bar4_ms4_before": tr4.outerMs4ResidualBefore,
        "bar4_ms4_after": tr4.outerMs4ResidualAfter,
        "bar4_pitches": bar4Pitches,
        "outer_rounds": rep.outerRoundsExecuted,
        "surrogate_gap_before": rep.surrogateGapBefore,
        "surrogate_gap_after": rep.surrogateGapAfter,
    }


def test_wp3_5_virtuoso_volodos_yuja_feature_export(
    ecfg: EngineConfig,
    store: DeTailStore,
    preset,
) -> dict[str, object]:
    print("\n=== [WP3-5] Real Virtuoso Integration & WP4/WP5 Self-Supervised Bus Export (Volodos & Yuja Wang) ===")
    cases = [
        (
            "volodos_turkish_march",
            PROJECT_ROOT / "data" / "training_audio" / "virtuoso_unaligned" / "volodos_turkish_march.m4a",
            PROJECT_ROOT / "data" / "training_shards" / "piano" / "strict_blind_holdout" / "volodos_turkish_march.npz",
            24.0,
        ),
        (
            "yuja_wang_bumblebee",
            PROJECT_ROOT / "data" / "training_audio" / "virtuoso_unaligned" / "yuja_wang_bumblebee.m4a",
            PROJECT_ROOT / "data" / "training_shards" / "piano" / "strict_blind_holdout" / "yuja_wang_bumblebee.npz",
            24.0,
        ),
    ]

    codecProf: CodecProfile = "social_lossy_mix"
    multiBasis = store.loadMultiDynamicBasis(
        presetName=preset.name,
        instrumentIds=[i.id for i in preset.instruments],
        codecProfile=codecProf,
    )
    empLoaded = store.loadCodecWeights(preset.name, codecProf)
    empW = empLoaded[0] if empLoaded is not None else None

    results: dict[str, object] = {}
    for name, audioP, shardP, maxSec in cases:
        _require(audioP.exists(), f"Missing virtuoso audio: {audioP}")
        _require(shardP.exists(), f"Missing WP2 shard: {shardP}")

        pcmFull, sr = decodeAudio(audioP, sampleRate=ecfg.cqt.sampleRate, ffmpegPath=ecfg.ffmpegPath)
        pcm = pcmFull[: int(round(maxSec * sr))]
        hallProf = estimateHallAcoustics(pcm, sampleRate=sr, cqtCfg=ecfg.cqt)
        hotDb = buildHotSpectralDb(pcm, ecfg.cqt, hallProfile=hallProf)
        notes, barBounds = _loadRealShardExcerptNotes(shardP, maxSec=maxSec)
        _require(len(notes) >= 50 and len(barBounds) >= 8, f"Insufficient notes/bars for {name}: {len(notes)}/{len(barBounds)}")

        feats, rep = extractBusNoteFeatures(
            notes=notes,
            hotDb=hotDb,
            multiBasis=multiBasis,
            barBounds=barBounds,
            hallProfile=hallProf,
            cqtCfg=ecfg.cqt,
            codecProfile=codecProf,
            empiricalWeights=empW,
        )
        ssTargets = computeBusSelfSupervisedTargets(
            notes=notes,
            hotDb=hotDb,
            multiBasis=multiBasis,
            barBounds=barBounds,
            hallProfile=hallProf,
            cqtCfg=ecfg.cqt,
            codecProfile=codecProf,
            empiricalWeights=empW,
        )

        print(
            f"  {name}: notes={len(notes)}, bars={rep.totalBars}, mono={rep.monotonicBarsRatio:.4f}, "
            f"res {rep.meanResidualBefore:.4f}->{rep.meanResidualAfter:.4f}, "
            f"speed={rep.meanInnerMsPerBar:.2f} ms/bar, "
            f"mean_keep_p={float(np.mean(ssTargets['soft_keep_prob'])):.3f}"
        )

        _require(feats.shape == (len(notes), BUS_NOTE_FEAT_DIM), f"Bad Bus feature shape: {feats.shape}")
        _require(bool(np.all(np.isfinite(feats))), f"NaN/Inf in Bus features for {name}!")
        for kArr, arr in ssTargets.items():
            _require(bool(np.all(np.isfinite(arr))), f"NaN/Inf in self-supervised target '{kArr}' for {name}!")
        _require(
            float(np.min(ssTargets["soft_keep_prob"])) >= 0.0
            and float(np.max(ssTargets["soft_keep_prob"])) <= 1.0,
            f"soft_keep_prob out of [0, 1] for {name}!",
        )
        _require(rep.monotonicBarsRatio == 1.0, f"Non-monotonic I/2 on {name}: {rep.monotonicBarsRatio}")
        _require(
            rep.meanResidualAfter < rep.meanResidualBefore,
            f"Residual did not improve on {name}: {rep.meanResidualBefore} -> {rep.meanResidualAfter}",
        )
        _require(
            rep.meanInnerMsPerBar < 50.0,
            f"Inner Bus speed >= 50 ms/bar on {name}: {rep.meanInnerMsPerBar:.2f} ms/bar",
        )
        results[name] = {
            "notes": len(notes),
            "bars": rep.totalBars,
            "mono": rep.monotonicBarsRatio,
            "res_before": rep.meanResidualBefore,
            "res_after": rep.meanResidualAfter,
            "ms_per_bar": rep.meanInnerMsPerBar,
            "mean_keep_prob": round(float(np.mean(ssTargets["soft_keep_prob"])), 4),
        }
    return results


def main() -> int:
    ecfg = EngineConfig()
    preset = loadPreset("solo_piano")
    store = DeTailStore(ecfg.calibration.calibrationDbPath)
    summary: dict[str, object] = {}

    summary["wp3_1_2_kissin"] = test_wp3_1_and_2_kissin_i2_convergence_and_speed(ecfg, store, preset)
    summary["wp3_3_rt60_2s"] = test_wp3_3_zero_reverb_tail_hallucination(ecfg, store, preset)
    summary["wp3_4_dirty_outer_ms4"] = test_wp3_4_dirty_bar_repair_clean_freeze_and_outer_ms4(ecfg, store, preset)
    summary["wp3_5_virtuoso_export"] = test_wp3_5_virtuoso_volodos_yuja_feature_export(ecfg, store, preset)

    print("\n=====================================================================")
    print("ALL 5 WP3 DUAL-CLOCK VON NEUMANN BUS VERIFICATION GATES PASSED!")
    print("=====================================================================")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
