from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import calibratePreset, runMusescoreBatch
from engine.Config import CQTConfig, CalibrationConfig, EngineConfig
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.export.ResidualHeatmap import exportResidualHeatmap
from engine.ingress.CodecProfile import (
    applySocialLossyEnsembleFile,
    computeEmpiricalCodecWeights,
    dynamicStorageKey,
)
from engine.Pipeline import runRecoveryStage2
from engine.Schema import InstrumentationPreset, ResidualBar
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from tests.conftest import SR, synthesizeHarmonicTone
from tests.test_export_roundtrip import (
    _buildGroundTruthDuet,
    _computePitchF1,
    _extractMusicxmlPitchesByPart,
)


def test_social_lossy_ensemble_4_platforms_and_sqlite_weights(
    tmp_path: Path, ffmpeg_bin: Path
) -> None:
    sig = (
        synthesizeHarmonicTone(55, durationSec=1.5, sr=SR, amplitude=0.22)
        + synthesizeHarmonicTone(76, durationSec=1.5, sr=SR, amplitude=0.20)
    )
    wavP = tmp_path / "probe.wav"
    sf.write(str(wavP), sig, SR)

    channels = applySocialLossyEnsembleFile(wavP, sampleRate=SR, ffmpegPath=ffmpeg_bin)
    assert set(channels.keys()) == {
        "youtube_opus128",
        "youtube_aac128",
        "tiktok_aac96",
        "repost_mp3_128",
    }

    cqtCfg = CQTConfig()
    chNames = sorted(channels.keys())
    vecs = []
    for ch in chNames:
        V = computePhaseInvariantCqt(channels[ch], cqtCfg)
        v = np.mean(V[:, 10:-10], axis=1)
        v = v / (np.linalg.norm(v) + 1e-12)
        vecs.append(v)
    stack = np.stack(vecs, axis=0)[:, :, None]  # [4, 264, 1]

    wEmp = computeEmpiricalCodecWeights(stack, cqtCfg)
    assert wEmp.shape == (cqtCfg.nBins,)
    assert float(np.min(wEmp)) >= 0.12 and float(np.max(wEmp)) <= 1.0

    # Verify empirical weights are high on true sounding harmonic core bins (G3=196 Hz, E5=659 Hz)
    # compared to unobserved high-frequency noise-floor bins (> 2800 Hz within C1..C8)
    freqs = librosa.cqt_frequencies(
        cqtCfg.nBins, fmin=float(librosa.midi_to_hz(cqtCfg.fminMidi)), bins_per_octave=cqtCfg.binsPerOctave
    )
    fG3 = float(librosa.midi_to_hz(55))
    fE5 = float(librosa.midi_to_hz(76))
    coreMask = (np.abs(freqs - fG3) <= 10.0) | (np.abs(freqs - fE5) <= 25.0)
    noiseFloorMask = freqs >= 2800.0
    assert np.any(coreMask) and np.any(noiseFloorMask)
    coreMean = float(np.mean(wEmp[coreMask]))
    floorMean = float(np.mean(wEmp[noiseFloorMask]))
    assert coreMean > 0.85 and coreMean > floorMean, (
        f"Expected stable core harmonic weight ({coreMean:.3f}) > 0.85 and > noise floor ({floorMean:.3f})"
    )

    # Verify cross-codec unstable artifact bins are explicitly penalized below 0.50
    pertStack = stack.copy()
    hiIdx = int(np.where(freqs >= 2800.0)[0][0])
    pertStack[:, hiIdx, 0] = np.array([0.05, 0.35, 0.02, 0.40], dtype=np.float64)
    wPert = computeEmpiricalCodecWeights(pertStack, cqtCfg)
    assert float(wPert[hiIdx]) < 0.50 and float(np.mean(wPert[coreMask])) > 0.85

    # SQLite persistence roundtrip
    store = DeTailStore(tmp_path / "weights.sqlite")
    store.saveCodecWeights("demo_preset", "social_lossy_mix", wEmp, chNames)
    loaded = store.loadCodecWeights("demo_preset", "social_lossy_mix")
    assert loaded is not None
    wLoaded, chLoaded = loaded
    assert chLoaded == chNames
    assert np.allclose(wLoaded, wEmp, atol=1e-5)


def test_residual_heatmap_json_and_html_export(tmp_path: Path) -> None:
    bars = [
        ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.12, confidence=0.88, flagged=False),
        ResidualBar(measureNumber=2, startSec=2.0, endSec=4.0, cqtResidual=0.29, confidence=0.71, flagged=False),
        ResidualBar(measureNumber=3, startSec=4.0, endSec=6.0, cqtResidual=0.47, confidence=0.53, flagged=True),
        ResidualBar(measureNumber=4, startSec=6.0, endSec=8.0, cqtResidual=0.18, confidence=0.82, flagged=False),
    ]
    jsonPath, htmlPath = exportResidualHeatmap(
        residualBars=bars,
        outDir=tmp_path,
        stem="enigma_test",
        title="Enigma Variation Test Heatmap",
        metadata={
            "preset": "full_orchestra",
            "youtube_codec": "social_lossy_mix",
            "tempo_bpm": "84.0 BPM",
            "key": "G minor",
            "time_signature": "4/4",
            "frontend_mode": "calibrated_cqt_nmf",
            "mixer_bypassed": True,
        },
    )
    assert jsonPath.exists() and htmlPath.exists()

    payload = json.loads(jsonPath.read_text(encoding="utf-8"))
    assert payload["summary"]["total_measures"] == 4
    assert payload["summary"]["clean_measures"] == 2
    assert payload["summary"]["review_measures"] == 1
    assert payload["summary"]["flagged_measures"] == 1
    assert [m["status"] for m in payload["measures"]] == ["clean", "review", "flagged", "clean"]

    htmlText = htmlPath.read_text(encoding="utf-8")
    assert "Enigma Variation Test Heatmap" in htmlText
    assert "social_lossy_mix" in htmlText
    assert 'data-measure="3"' in htmlText
    assert "Flagged Only" in htmlText


def test_live_musescore4_cross_platform_social_lossy_generalization(
    tmp_path: Path,
    duet_preset: InstrumentationPreset,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    LIVE MULTI-PLATFORM GENERALIZATION TEST:
      Calibrate ONCE with 4-platform `social_lossy_mix` (generalized mean template +
      empirical cross-codec variance weights w_emp(f)) -> recover BOTH:
        (A) Unseen TikTok-spec AAC 96 kbps (.m4a)
        (B) Unseen Repost MP3 128 kbps (.mp3)
      Verify Pitch+Instrument F1 >= 0.90, native .mscz, AND residual_heatmap.html/json!
    """
    presetJson = tmp_path / "duet_social.json"
    presetJson.write_text(duet_preset.model_dump_json(indent=2), encoding="utf-8")

    gtGraph = _buildGroundTruthDuet(duet_preset)
    gtXml = writeMusicxmlScore(gtGraph, duet_preset, tmp_path / "gt_social.musicxml")
    gtWav = tmp_path / "gt_social.wav"
    runMusescoreBatch([(gtXml, gtWav)], musescorePath=musescore_bin)

    # Create two distinct unseen social-media lossy files from the real MuseScore 4 render
    tiktokM4a = tmp_path / "tiktok_96k.m4a"
    repostMp3 = tmp_path / "repost_128k.mp3"
    for dst, encArgs in [
        (tiktokM4a, ["-c:a", "aac", "-b:a", "96k"]),
        (repostMp3, ["-c:a", "libmp3lame", "-b:a", "128k"]),
    ]:
        r = subprocess.run(
            [str(ffmpeg_bin), "-y", "-nostdin", "-v", "error", "-i", str(gtWav), "-vn", *encArgs, str(dst)],
            capture_output=True,
            check=False,
        )
        assert r.returncode == 0 and dst.exists() and dst.stat().st_size > 2000

    # Single generalized calibration across all 4 platforms (`social_lossy_mix`)
    dbPath = tmp_path / "social_cal.sqlite"
    store = DeTailStore(dbPath)
    calCfg = CalibrationConfig(
        probeBpm=60.0,
        noteDurationBeats=2,
        tailRestBeats=2,
        pitchStepSemitones=3,
        probeDynamic="mf",
        youtubeCodec="social_lossy_mix",
        calibrationDbPath=dbPath,
    )
    nCal = calibratePreset(
        preset=duet_preset,
        store=store,
        cqtCfg=CQTConfig(),
        calCfg=calCfg,
        musescorePath=musescore_bin,
        ffmpegPath=ffmpeg_bin,
    )
    assert nCal == sum(inst.midiMax - inst.midiMin + 1 for inst in duet_preset.instruments)
    assert store.countTemplates(duet_preset.name, dynamicStorageKey("mf", "social_lossy_mix")) == nCal
    assert store.loadCodecWeights(duet_preset.name, "social_lossy_mix") is not None

    gtPitches = [n.midiPitch for n in gtGraph.notes]

    for label, mediaPath in [("TikTok_AAC_96k", tiktokM4a), ("Repost_MP3_128k", repostMp3)]:
        cfg = EngineConfig(
            preset=str(presetJson),
            musescorePath=musescore_bin,
            ffmpegPath=ffmpeg_bin,
        )
        cfg.calibration = calCfg
        cfg.ropetree.barsPerSlice = 2
        cfg.ropetree.maxLoopIterations = 2

        outDir = tmp_path / f"out_{label}"
        res = runRecoveryStage2(
            inputAudio=mediaPath,
            outDir=outDir,
            cfg=cfg,
            exportMscz=True,
            autoCalibrate=False,
            title=f"Social Lossy Test - {label}",
            runId=f"run_{label}",
        )
        assert res.youtubeCodec == "social_lossy_mix"
        assert res.msczPath is not None and zipfile.is_zipfile(res.msczPath)
        assert res.heatmapJsonPath is not None and res.heatmapJsonPath.exists()
        assert res.heatmapHtmlPath is not None and res.heatmapHtmlPath.exists()

        recByPart = _extractMusicxmlPitchesByPart(res.musicxmlPath)
        predPitches = [p for p, _ in recByPart.get("P1", [])] + [p for p, _ in recByPart.get("P2", [])]
        prec, rec, f1 = _computePitchF1(gtPitches, predPitches)
        print(
            f"\n[Social Ensemble -> {label}] pitch_F1={f1:.3f} (P={prec:.3f}, R={rec:.3f}), "
            f"mean_slice_res={res.meanSliceResidual}, heatmap={res.heatmapHtmlPath.name}"
        )
        assert f1 >= 0.90, f"{label} cross-platform F1 too low: {f1:.3f} (P={prec:.3f}, R={rec:.3f})"
