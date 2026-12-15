from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CQTConfig, DEFAULT_CALIBRATION_DB, loadPreset, resolveFfmpegPath, resolveMusescorePath
from engine.dna.CorpusBuilder import parseExternalMusicxmlToGraph
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import applySocialLossyEnsembleFile, computeEmpiricalCodecWeights
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import (
    computeHallMatchedCqtResidual,
    estimateHallAcoustics,
)
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.synthesis.ResidualEvaluator import computeGainInvariantCqtResidual


def runUnit1aVerification() -> dict[str, object]:
    """
    UNIT 1A ISOLATED VERIFICATION ON CHOPIN WINTER WIND LIVE CONCERT AUDIO:
      1. Concert pitch tuning estimator (`reference_a4_hz`, `tuning_cents`).
      2. Concert Hall Reverb RT60 + dual-band HF damping estimator (`hall_reverb.py`).
      3. 4-platform `social_lossy_mix` empirical codec weights `w_emp(f)` persisted into `calibration.sqlite`.
      4. Ablation proof on real MuseSounds Core render of Winter Wind opening (Bars 1-8):
         Raw un-matched dry CQT residual vs Tuning + Hall-RT60 + Codec-Weighted CQT residual!
    """
    livePath = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "live_recording.flac"
    gtXml = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
    outDir = PROJECT_ROOT / "out" / "fase1_ablation"
    outDir.mkdir(parents=True, exist_ok=True)

    ccfg = CQTConfig()
    ms4 = resolveMusescorePath()
    ffmpeg = resolveFfmpegPath()
    yLive, sr = decodeAudio(livePath, sampleRate=ccfg.sampleRate, ffmpegPath=ffmpeg)

    # 1 & 2. Estimate live concert tuning & Hall RT60 acoustics directly from Winter Wind
    hall = estimateHallAcoustics(yLive, sampleRate=sr, cqtCfg=ccfg)
    print(f"[Unit 1A] Winter Wind Hall Acoustics: {hall.model_dump()}")

    # 3. Compute & persist 4-platform empirical social codec weights `w_emp(f)` into calibration.sqlite
    # Render a clean 8-bar MuseSounds Core piano clip of Winter Wind opening for codec ensemble & Hall ablation
    piano = loadPreset("solo_piano")
    recXml = PROJECT_ROOT / "out" / "blind_live_benchmarks" / "chopin_winter_wind" / "ChopinWinterWindLiveRecovered.musicxml"
    if not recXml.exists():
        raise FileNotFoundError(
            f"Missing live recovered MusicXML fixture for Unit 1A (never fall back to hidden GT): {recXml}"
        )
    recGraph = parseExternalMusicxmlToGraph(recXml, piano, maxBars=8)
    if recGraph is None or not recGraph.notes:
        raise RuntimeError("Failed parsing Winter Wind recovered MusicXML for Unit 1A test")

    with tempfile.TemporaryDirectory(prefix="smm_unit1a_") as tmpdir:
        tmp = Path(tmpdir)
        subXml = tmp / "ww_8bars.musicxml"
        subWav = tmp / "ww_8bars_musesounds.wav"
        writeMusicxmlScore(recGraph, piano, subXml, title="Unit 1A Probe")
        runMusescoreBatch([(subXml, subWav)], musescorePath=ms4, timeoutSec=180)
        if not subWav.exists() or subWav.stat().st_size < 8192:
            raise RuntimeError("MuseScore 4.7.8 MuseSounds render failed in Unit 1A")

        dryPcm, _ = decodeAudio(subWav, sampleRate=sr, ffmpegPath=ffmpeg)

        # Social 4-platform lossy ensemble (Opus 128k, AAC 128k, AAC 96k, MP3 128k) -> empirical w_emp(f)
        chPcms = applySocialLossyEnsembleFile(subWav, sampleRate=sr, ffmpegPath=ffmpeg)
        chSpecs: list[np.ndarray] = []
        for chPcm in chPcms.values():
            vCh = computePhaseInvariantCqt(chPcm, ccfg, tuning=0.0)
            # Unit-normalize mean spectrum across time
            col = np.mean(vCh, axis=1)
            col /= max(1e-9, float(np.linalg.norm(col)))
            chSpecs.append(col)
        wEmp = computeEmpiricalCodecWeights(np.stack(chSpecs, axis=0), ccfg)

        store = DeTailStore(DEFAULT_CALIBRATION_DB)
        chList = sorted(chPcms.keys())
        store.saveCodecWeights(
            presetName="solo_piano",
            codecProfile="social_lossy_mix",
            weights=wEmp,
            channels=chList,
        )
        store.saveCodecWeights(
            presetName="solo_piano",
            codecProfile="youtube_opus128",
            weights=wEmp,
            channels=chList,
        )
        loadedPair = store.loadCodecWeights("solo_piano", "social_lossy_mix")
        if loadedPair is None or len(loadedPair[0]) != ccfg.nBins:
            raise RuntimeError("Failed persisting/loading codec_weights in calibration.sqlite")
        loadedW, _ = loadedPair

        # 4. Ablation on Winter Wind opening (align to first note onset at t=0.82s for apples-to-apples check)
        liveClip = yLive[int(0.82 * sr) : int(0.82 * sr) + len(dryPcm)]
        rawDryRes = computeGainInvariantCqtResidual(liveClip, dryPcm, ccfg)
        hallRes, alphaDry, betaWet = computeHallMatchedCqtResidual(
            liveAudio=liveClip,
            dryRenderAudio=dryPcm,
            hallProfile=hall,
            cqtCfg=ccfg,
            codecWeights=loadedW,
        )

    summary = {
        "hall_profile": hall.model_dump(),
        "codec_channels_tested": sorted(chPcms.keys()),
        "w_emp_min": round(float(np.min(wEmp)), 4),
        "w_emp_median": round(float(np.median(wEmp)), 4),
        "w_emp_max": round(float(np.max(wEmp)), 4),
        "ablation_raw_dry_cqt_residual": rawDryRes,
        "ablation_hall_tuning_codec_cqt_residual": hallRes,
        "ablation_delta": round(hallRes - rawDryRes, 5),
        "nnls_alpha_dry": alphaDry,
        "nnls_beta_hall_wet": betaWet,
    }
    (outDir / "unit1a_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== UNIT 1A VERIFICATION (WINTER WIND: HALL RT60 + TUNING + CODEC WEIGHTS) ===")
    print(json.dumps(summary, indent=2))

    # Hard criteria (ZERO assert!)
    failures: list[str] = []
    if not (0.20 <= hall.rt60Sec <= 3.8):
        failures.append(f"Unrealistic RT60={hall.rt60Sec}s")
    if hall.decaySegmentsUsed < 3:
        failures.append(f"Too few acoustic decay segments measured: {hall.decaySegmentsUsed}")
    if len(chPcms) < 3:
        failures.append(f"Expected >= 3 social codec channels, got {len(chPcms)}")
    if hallRes > rawDryRes:
        failures.append(f"Hall+Tuning+Codec residual ({hallRes}) did not beat raw dry residual ({rawDryRes})")
    if failures:
        raise RuntimeError("UNIT 1A FAILED: " + "; ".join(failures))
    print("\nUNIT 1A PASSED ALL CRITERIA!")
    return summary


if __name__ == "__main__":
    runUnit1aVerification()
