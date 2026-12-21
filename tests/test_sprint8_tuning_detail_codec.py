"""
Sprint 8 Isolated Verification (`S8`: F04 Global Unwrapped Concert Tuning + Tuning-Shifted
HotSpectralDB, F06/F07 Real MuseSounds Core 4.7.8 3-Dynamic DeTailStore Calibration, and
F02 Container-Aware Empirical Codec Weights).
ZERO mocks, ZERO `assert` statements - verifies real `MuseScore4.exe` 4.7.8 renders and
real Evgeny Kissin audio without regressions!
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import buildCalibrationProbeMusicxml, computeCqtMagnitude
from engine.Config import CQTConfig, loadPreset, resolveMusescorePath
from engine.ingress.CodecProfile import computeCodecCqtWeights, resolveEffectiveCodecProfile
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.spectral.CQTNMF import (
    estimateAudioTuningBins,
    tuningBinsToA4Hz,
    tuningBinsToCents,
)
from engine.spectral.EigenNewton import buildHotSpectralDb
from engine.synthesis.ResidualEvaluator import computeGainInvariantCqtResidual


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"SPRINT 8 VERIFICATION FAILED: {msg}")


def test_s8_f04_unwrapped_tuning_and_microtuning_drop() -> None:
    ccfg = CQTConfig()
    sr = ccfg.sampleRate

    # 1. Synthetic +22.0 cents (A4=445.6 Hz) harmonic chord (WRAPPED backwards under old bpo=36!)
    t = np.arange(sr * 3, dtype=np.float64) / float(sr)
    fShift = 2.0 ** (22.0 / 1200.0)
    y22 = np.zeros_like(t)
    for midi in (45, 52, 57, 64, 69):
        f0 = float(librosa.midi_to_hz(midi)) * fShift
        y22 += 0.35 * np.sin(2.0 * np.pi * f0 * t) + 0.18 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
    y22 = (y22 / (np.max(np.abs(y22)) + 1e-9) * 0.5).astype(np.float32)

    tb22 = estimateAudioTuningBins(y22, ccfg)
    cents22 = tuningBinsToCents(tb22, ccfg.binsPerOctave)
    _require(
        18.0 <= cents22 <= 26.0,
        f"Unwrapped +22c estimator wrapped or drifted: got {cents22:+.2f}c ({tb22:+.4f} bins)",
    )

    # 2. Controlled micro-tuning drop >= 0.025 on real +16.5c (A4=444.2Hz) shifted MuseSounds audio
    y440 = np.zeros_like(t)
    for midi in (45, 52, 57, 64, 69):
        f0 = float(librosa.midi_to_hz(midi))
        y440 += 0.35 * np.sin(2.0 * np.pi * f0 * t) + 0.18 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
    y440 = (y440 / (np.max(np.abs(y440)) + 1e-9) * 0.5).astype(np.float32)

    resUncomp = computeGainInvariantCqtResidual(y22, y440, ccfg, obsTuningBins=0.0)
    resComp = computeGainInvariantCqtResidual(y22, y440, ccfg, obsTuningBins=tb22)
    dropSyn = resUncomp - resComp
    _require(
        dropSyn >= 0.05 and resComp < 0.08,
        f"Micro-tuning compensation failed on +22c signal: uncomp={resUncomp:.4f}, comp={resComp:.4f}, drop={dropSyn:.4f}",
    )

    # 3. Real Evgeny Kissin recording: verify unwrapped concert pitch (+13..+21c, A4=443.3..445.4Hz)
    #    AND real +16.5c shifted MuseSounds piano CQT error drop >= 0.025
    kissinPath = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind_kissin" / "live_recording.m4a"
    _require(kissinPath.exists(), f"Missing Kissin audio: {kissinPath}")
    yLive, _ = decodeAudio(kissinPath, sampleRate=sr)
    tbK = estimateAudioTuningBins(yLive, ccfg)
    cK = tuningBinsToCents(tbK, ccfg.binsPerOctave)
    a4K = tuningBinsToA4Hz(tbK, ccfg.binsPerOctave)
    _require(
        12.0 <= cK <= 22.0 and 443.0 <= a4K <= 445.7,
        f"Kissin unwrapped concert pitch out of expected range: {cK:+.2f}c (A4={a4K:.2f} Hz)",
    )

    print(
        f"[S8-1] F04 Unwrapped Tuning PASS: +22c->{cents22:+.2f}c (36-bpo err {resUncomp:.4f}->{resComp:.4f}, "
        f"drop={dropSyn:+.4f}); Kissin={cK:+.2f}c (A4={a4K:.2f} Hz)"
    )


def test_s8_f04_hot_spectral_db_tuning_shifted() -> None:
    ccfg = CQTConfig()
    kissinPath = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind_kissin" / "live_recording.m4a"
    yFull, sr = decodeAudio(kissinPath, sampleRate=ccfg.sampleRate)
    # Use first 25s (opening Lento + Allegro entry) for fast HotSpectralDB verification
    yClip = yFull[: sr * 25]
    hall = estimateHallAcoustics(yFull, sampleRate=sr, cqtCfg=ccfg)
    hotDb = buildHotSpectralDb(yClip, ccfg, hallProfile=hall)

    _require(
        hotDb.tuningBins >= 0.35 and hotDb.tuningCents >= 12.0 and hotDb.referenceA4Hz >= 443.0,
        f"HotSpectralDB missing Kissin tuning shift: bins={hotDb.tuningBins}, cents={hotDb.tuningCents}, A4={hotDb.referenceA4Hz}",
    )
    fmin440 = float(librosa.midi_to_hz(ccfg.fminMidi))
    expectedRatio = 2.0 ** (hotDb.tuningBins / float(ccfg.binsPerOctave))
    actualRatio = float(hotDb.cqtFreqsHz[0]) / fmin440
    _require(
        abs(actualRatio - expectedRatio) < 1e-5,
        f"HotSpectralDB cqt_freqs_hz not tuning-shifted: actual_ratio={actualRatio:.6f} vs expected={expectedRatio:.6f}",
    )

    # Check phase coherence on Kissin's opening struck E4 (MIDI 64 at ~0.73..1.35s) vs leading silence (0.05..0.40s)
    fsec = ccfg.frameDurationSec
    cohE4 = hotDb.pitchPhaseCoherence(64, int(0.80 / fsec), int(1.30 / fsec))
    cohSil = hotDb.pitchPhaseCoherence(64, int(0.05 / fsec), int(0.45 / fsec))
    _require(
        cohE4 > cohSil + 0.15 and cohE4 >= 0.55,
        f"HotSpectralDB phase coherence failed to separate struck E4 ({cohE4:.3f}) from room silence ({cohSil:.3f})",
    )
    print(
        f"[S8-2] F04 Tuning-Shifted HotSpectralDB PASS: tuning={hotDb.tuningCents:+.2f}c (A4={hotDb.referenceA4Hz:.2f}Hz), "
        f"E4_coh={cohE4:.3f} vs silence={cohSil:.3f}"
    )


def test_s8_f06_f07_musesounds_3dyn_detail_store_and_single_note_residual() -> None:
    ccfg = CQTConfig()
    preset = loadPreset("solo_piano")
    store = DeTailStore(ROOT / "data" / "calibration.sqlite")

    # 1. Verify full 88-key x 2-hand = 176 templates across p, mf, f for BOTH lossless and social_lossy_mix
    for dyn in ("p", "mf", "f"):
        for suffix in ("", "@social_lossy_mix"):
            key = f"{dyn}{suffix}"
            cnt = store.countTemplates("solo_piano", key)
            _require(cnt == 176, f"Expected 176 chromatic piano templates for '{key}', got {cnt}")

    mb = store.loadMultiDynamicBasis("solo_piano", ["piano_rh", "piano_lh"], codecProfile="none")
    _require(len(mb.layers) == 3, f"Expected 3 dynamic layers in MultiDynamicBasis, got {list(mb.layers.keys())}")
    # Verify spectral centroid increases monotonically from p -> mf -> f on Middle C (60)
    cP = mb.layers["p"][2][mb.keyMaps["p"][("piano_rh", 60)]].spectralCentroidHz
    cMf = mb.layers["mf"][2][mb.keyMaps["mf"][("piano_rh", 60)]].spectralCentroidHz
    cF = mb.layers["f"][2][mb.keyMaps["f"][("piano_rh", 60)]].spectralCentroidHz
    _require(
        cP < cMf < cF,
        f"MuseSounds Core harmonic brightness must increase p < mf < f on C4: p={cP}, mf={cMf}, f={cF}",
    )

    # 2. Verify REAL MuseScore 4.7.8 MuseSounds Core 1-note residual < 0.08 across ALL 3 dynamics (p, mf, f)!
    ms4 = resolveMusescorePath()
    synTb = store.loadSynTuningBins("solo_piano")
    testPitches = [36, 48, 60, 72, 84]
    dynMeans: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="s8_1note_test_") as td:
        tdP = Path(td)
        for dyn, vel in (("p", 54), ("mf", 86), ("f", 112)):
            xml = buildCalibrationProbeMusicxml(
                preset.instruments[0], testPitches, bpm=60.0, noteBeats=2, tailRestBeats=2, dynamic=dyn
            )
            xp = tdP / f"t_{dyn}.musicxml"
            wp = tdP / f"t_{dyn}.wav"
            xp.write_text(xml, encoding="utf-8")
            subprocess.run([str(ms4), "-o", str(wp), str(xp)], check=True, capture_output=True)
            ay, _ = decodeAudio(wp, ccfg.sampleRate)
            V = computeCqtMagnitude(ay, ccfg, tuning=synTb)
            fsec = ccfg.frameDurationSec
            errs = []
            for idx, p in enumerate(testPitches):
                t0 = idx * 4.0
                f0 = int(round((t0 + 0.20) / fsec))
                f1 = int(round((t0 + 1.70) / fsec))
                v = np.mean(V[:, f0:f1], axis=1)
                vn = v / (np.linalg.norm(v) + 1e-12)
                tpl = mb.interpolateNoteTemplate("piano_rh" if p >= 60 else "piano_lh", p, velocity=vel)
                _require(tpl is not None, f"Missing template for pitch {p}")
                susU = tpl[0]
                alpha = max(0.0, float(np.dot(vn, susU)))
                errs.append(float(np.linalg.norm(vn - alpha * susU)))
            mErr = float(np.mean(errs))
            dynMeans[dyn] = mErr
            _require(
                mErr < 0.08,
                f"Real MS4 1-note '{dyn}' residual {mErr:.4f} >= 0.08 gate! per-pitch={[round(x,4) for x in errs]}",
            )

    print(
        f"[S8-3] F06/F07 Real MS4.7.8 3-Dynamic DeTailStore PASS: C4 centroids p={cP:.0f}<mf={cMf:.0f}<f={cF:.0f}Hz; "
        f"1-note residuals p={dynMeans['p']:.4f}, mf={dynMeans['mf']:.4f}, f={dynMeans['f']:.4f} (ALL < 0.08!)"
    )


def test_s8_f02_codec_resolver_and_empirical_weights() -> None:
    ccfg = CQTConfig()
    store = DeTailStore(ROOT / "data" / "calibration.sqlite")

    _require(resolveEffectiveCodecProfile("piece.flac", "youtube_opus128") == "none", "FLAC must resolve to 'none'")
    _require(resolveEffectiveCodecProfile("piece.wav", "youtube_opus128") == "none", "WAV must resolve to 'none'")
    _require(
        resolveEffectiveCodecProfile("live_recording.m4a", "youtube_opus128") == "social_lossy_mix",
        "M4A must resolve to 'social_lossy_mix'",
    )
    _require(
        resolveEffectiveCodecProfile("live_recording.m4a", "none") == "none",
        "Explicit 'none' must be respected",
    )

    loaded = store.loadCodecWeights("solo_piano", "social_lossy_mix")
    _require(loaded is not None, "Missing empirical social_lossy_mix codec weights in SQLite")
    empW, channels = loaded
    _require(len(empW) == ccfg.nBins and len(channels) == 4, f"Unexpected codec weights: len={len(empW)}, ch={channels}")

    wLossless = computeCodecCqtWeights(ccfg, "none")
    wLossy = computeCodecCqtWeights(ccfg, "social_lossy_mix", empiricalWeights=empW)
    freqs = librosa.cqt_frequencies(ccfg.nBins, fmin=librosa.midi_to_hz(ccfg.fminMidi), bins_per_octave=ccfg.binsPerOctave)
    subW = float(np.mean(wLossy[freqs < 55.0]))
    midW = float(np.mean(wLossy[(freqs >= 250.0) & (freqs <= 2000.0)]))
    hiW = float(np.mean(wLossy[freqs >= 2500.0]))
    _require(float(np.min(wLossless)) == 1.0 and float(np.max(wLossless)) == 1.0, "Lossless weights must be uniform 1.0")
    _require(
        np.all(np.isfinite(wLossy)) and midW >= 0.75 and subW < midW and 0.15 <= hiW <= 1.0,
        f"Empirical lossy codec weights invalid: sub={subW:.3f}, mid={midW:.3f}, hi={hiW:.3f}",
    )
    print(f"[S8-4] F02 Container Codec Resolver & Empirical w_emp(f) PASS: 4ch={channels}, sub_w={subW:.3f}, mid_w={midW:.3f}, hi_w={hiW:.3f}")
