"""UNIT-ONLY STATIC SNAPSHOT HARNESS (ANTI-GOODHART §3.5 NOTICE).

Reads pre-saved `out/gate1_verification/winter_wind_transkun_raw.json` strictly to
benchmark SphereManifold & MuseScoreAdapter in isolation. NEVER cite this script as
live HEAD audio-to-score E2E proof — run fresh HEAD inference + `tests/test_live_kissin_truth_gate.py`.
"""
from __future__ import annotations

STATIC_SNAPSHOT_ONLY = True

import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import CQTConfig, ConductorConfig, PROJECT_ROOT, loadPreset, resolveMusescorePath
from engine.export.MuseScoreAdapter import adaptMsczVirtualAcoustics, apply3bandEqTiltPcm
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.spectral.NeuralPiano import RawPianoNote, splitPianoHandsDp
from engine.structure import analyzeMusicalForm, detectKeyFromNotes, trackDynamicBeatsAndTempo
from engine.synthesis.SphereManifold import buildSphereEmotionalManifold


def _computeLogSpectralAndEnvMetrics(
    livePcm: np.ndarray,
    synPcm: np.ndarray,
    sr: int,
    cqtCfg: CQTConfig,
    tuningBins: float,
) -> tuple[float, float, float]:
    """
    Compare live concert recording vs MuseScore rendered WAV on:
      - Phase-invariant CQT log-magnitude relative error (`||log(1+V_live) - log(1+a*V_syn)|| / ||log(1+V_live)||`)
      - 20 Hz temporal RMS envelope Pearson correlation
      - Duration mismatch in seconds
    """
    durDiff = abs(len(livePcm) - len(synPcm)) / float(sr)
    n = min(len(livePcm), len(synPcm))
    # Trim both to active musical region [0.5s .. min_dur - 1.5s]
    s0 = int(0.5 * sr)
    s1 = max(s0 + sr, n - int(1.5 * sr))
    x = livePcm[s0:s1].astype(np.float64)
    y = synPcm[s0:s1].astype(np.float64)

    # 20 Hz RMS envelope correlation
    hop = sr // 20
    nb = min(len(x), len(y)) // hop
    ex = np.sqrt(np.mean(x[: nb * hop].reshape(nb, hop) ** 2, axis=1) + 1e-12)
    ey = np.sqrt(np.mean(y[: nb * hop].reshape(nb, hop) ** 2, axis=1) + 1e-12)
    envCorr = float(np.corrcoef(ex, ey)[0, 1]) if nb > 4 else 0.0

    # Phase-invariant CQT log-spectral normalized residual (RMS-normalized)
    vX = computePhaseInvariantCqt(x.astype(np.float32), cqtCfg, tuning=tuningBins)
    vY = computePhaseInvariantCqt(y.astype(np.float32), cqtCfg, tuning=0.0)
    T = min(vX.shape[1], vY.shape[1])
    Vx = np.log1p(12.0 * vX[:, :T] / (float(np.mean(vX[:, :T])) + 1e-8))
    Vy = np.log1p(12.0 * vY[:, :T] / (float(np.mean(vY[:, :T])) + 1e-8))
    scale = float(np.dot(Vx.ravel(), Vy.ravel()) / (np.dot(Vy.ravel(), Vy.ravel()) + 1e-12))
    logSpecErr = float(np.linalg.norm(Vx - scale * Vy) / (np.linalg.norm(Vx) + 1e-12))
    return round(logSpecErr, 4), round(envCorr, 4), round(durDiff, 2)


def runStep3Verification() -> None:
    preset = loadPreset(PROJECT_ROOT / "data/instrumentation_presets/solo_piano.json")
    prior = OrchestrationPrior.loadFromSqlite(PROJECT_ROOT / "data/calibration.sqlite", preset.name)
    ccfg = CQTConfig()
    ms = str(resolveMusescorePath())

    audioPath = PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind/live_recording.flac"
    rawJson = PROJECT_ROOT / "out/gate1_verification/winter_wind_transkun_raw.json"
    yLive, sr = decodeAudio(audioPath, sampleRate=44100)
    hall = estimateHallAcoustics(yLive, sampleRate=sr, cqtCfg=ccfg)
    rawD = json.loads(rawJson.read_text(encoding="utf-8"))
    rawNotes = [RawPianoNote(**n) for n in rawD["notes"]]
    notes = splitPianoHandsDp(rawNotes, prior=prior)
    pedals = [
        PedalEvent(
            ccNumber=64 if int(p.get("cc_number", 64)) == 64 else 67,
            pedalType="sustain" if int(p.get("cc_number", 64)) == 64 else "una_corda",
            startSec=float(p["start_sec"]),
            endSec=max(float(p["start_sec"]) + 0.05, float(p["end_sec"])),
        )
        for p in rawD.get("pedals", [])
    ]

    # Slice first 35 seconds (Opening Lento Bars 1-4 + Allegro Bars 5-12) for fast A/B MuseScore render test!
    clipSec = 35.0
    yClip = yLive[: int(clipSec * sr)]
    notesClip = [n for n in notes if n.onsetSec < clipSec - 0.5]
    pedsClip = [p for p in pedals if p.startSec < clipSec - 0.5]

    beatRes = trackDynamicBeatsAndTempo(yClip, sampleRate=sr, notes=notesClip)
    _, kMode, kFifths, _ = detectKeyFromNotes(notesClip)

    baseGraph = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=clipSec,
        tempoBpm=beatRes.globalTempoBpm,
        timeSigNum=beatRes.timeSigNum,
        timeSigDen=beatRes.timeSigDen,
        keyFifths=kFifths,
        keyMode=kMode,
        notes=notesClip,
        pedals=pedsClip,
        beatTimesSec=beatRes.beatTimesSec,
        downbeatBeatIndices=beatRes.downbeatBeatIndices,
        tempoChanges=beatRes.tempoChanges,
        tempoCurves=beatRes.tempoCurves,
    )
    forms, osh = analyzeMusicalForm(baseGraph, preset)
    baseGraph = baseGraph.model_copy(update={"formMarkers": forms, "octaveShifts": osh})

    # Mode A: Baseline (NO Sphere hidden beat tempos, NO virtual acoustic adapter)
    qBase, _ = quantizeGraphDp(baseGraph, cfg=ConductorConfig())

    # Mode B: Sphere Manifold (S^2 x R_+) + Hidden Performance XML + MuseScore 4.7.8 Virtual Hall Adapter
    sphereGraph, sphereProf = buildSphereEmotionalManifold(
        graph=baseGraph,
        audio=yClip,
        sampleRate=sr,
        hallProfile=hall,
    )
    sphereGraph = sphereGraph.model_copy(update={"hallProfile": hall.model_dump()})
    qSphere, _ = quantizeGraphDp(sphereGraph, cfg=ConductorConfig())

    print("=== SPHERE MANIFOLD SUMMARY (35s Opening Clip) ===")
    print(f"Total beats={sphereProf.totalBeats}, bars={sphereProf.totalBars}, rubato_std={sphereProf.rubatoStdPct}%, dyn_range={sphereProf.dynamicRangeDb} dB")
    print("First 16 hidden beat tempos (BPM):", sphereProf.beatTemposBpm[:16])
    print("Virtual Acoustic Mix Target:", sphereProf.acousticMix.model_dump())

    with tempfile.TemporaryDirectory(prefix="smm_step3_") as tdStr:
        td = Path(tdStr)
        # Export Baseline WITHOUT adapter (hall_profile=None, sphere_profile=None)
        xmlA, msczA = exportCandidateGraph(
            qBase, preset, td / "baseline.musicxml", outMscz=td / "baseline.mscz", title="Baseline"
        )
        # Export Sphere + Auto-Adapted MSCZ (Muse Reverb Aux + Send + Master Balance!)
        xmlB, msczB = exportCandidateGraph(
            qSphere, preset, td / "sphere.musicxml", outMscz=td / "sphere.mscz", title="Sphere Adapted"
        )
        if msczA is None or msczB is None:
            raise RuntimeError("Failed to generate MSCZ archives for Step 3 A/B comparison!")

        # Verify MSCZ B internal `audiosettings.json` AND `.mscx` invisible `<Tempo>` tags!
        with zipfile.ZipFile(msczB, "r") as zf:
            asCfg = json.loads(zf.read("audiosettings.json").decode("utf-8"))
            mscxName = [n for n in zf.namelist() if n.endswith(".mscx")][0]
            mscxTxt = zf.read(mscxName).decode("utf-8", errors="replace")
        nHiddenTempos = mscxTxt.count("<visible>0</visible>")
        print(f"MSCZ B activeSoundProfile={asCfg['activeSoundProfile']}, aux_count={len(asCfg['aux'])}, tracks={len(asCfg['tracks'])}, hidden_tempos_in_mscx={nHiddenTempos}")
        if asCfg["activeSoundProfile"] != "MuseSounds" or len(asCfg["aux"]) < 1 or len(asCfg["tracks"]) < 1:
            raise RuntimeError(f"MSCZ virtual acoustic adapter failed to configure audiosettings.json: {asCfg}")
        if nHiddenTempos < 8:
            raise RuntimeError(f"Expected >= 8 invisible rubato tempos in MSCX, got {nHiddenTempos}")

        # Render BOTH through real MuseScore 4.7.8 MuseSounds Core!
        wavA = td / "baseline.wav"
        wavB = td / "sphere.wav"
        subprocess.run([ms, "-o", str(wavA), str(msczA)], check=True, capture_output=True)
        subprocess.run([ms, "-o", str(wavB), str(msczB)], check=True, capture_output=True)

        ya, sra = sf.read(str(wavA), dtype="float32")
        yb, srb = sf.read(str(wavB), dtype="float32")
        if ya.ndim > 1:
            ya = ya.mean(axis=1)
        if yb.ndim > 1:
            yb = yb.mean(axis=1)

        # Also evaluate Sphere + 3-band EQ tilt parity
        ybEq = apply3bandEqTiltPcm(
            yb,
            sampleRate=srb,
            lowShelfDb=sphereProf.acousticMix.lowShelfDb,
            midGainDb=sphereProf.acousticMix.midGainDb,
            trebleShelfDb=sphereProf.acousticMix.trebleShelfDb,
        )

        # Shift by live leading silence (0.817s) so Beat 1 aligns cleanly at t=0
        leadSamples = int(round(beatRes.beatTimesSec[0] * sr))
        yLiveAligned = yClip[leadSamples:]

        errA, corrA, durA = _computeLogSpectralAndEnvMetrics(yLiveAligned, ya, sr, ccfg, hall.tuningBins)
        errB, corrB, durB = _computeLogSpectralAndEnvMetrics(yLiveAligned, yb, sr, ccfg, hall.tuningBins)
        errBeq, corrBeq, durBeq = _computeLogSpectralAndEnvMetrics(yLiveAligned, ybEq, sr, ccfg, hall.tuningBins)

        print("\n=== MUSESCORE 4.7.8 PLAYBACK PARITY (35s Winter Wind Live vs Rendered) ===")
        print(f"Baseline (static tempo, dry):      log_spec_err={errA:.4f}, env_corr={corrA:.4f}, dur_diff={durA:.2f}s (len={len(ya)/sra:.2f}s)")
        print(f"Sphere + MuseScore Reverb Adapter: log_spec_err={errB:.4f}, env_corr={corrB:.4f}, dur_diff={durB:.2f}s (len={len(yb)/srb:.2f}s)")
        print(f"Sphere + Reverb + 3-Band EQ Tilt:  log_spec_err={errBeq:.4f}, env_corr={corrBeq:.4f}, dur_diff={durBeq:.2f}s")

        if corrB <= corrA:
            raise RuntimeError(
                f"Expected Sphere hidden rubato + velocity to improve envelope correlation vs baseline! ({corrB} <= {corrA})"
            )

    print("\nSTEP 3 SPHERE MANIFOLD + MUSESCORE 4.7.8 VIRTUAL ACOUSTIC ADAPTER PASSED!")


if __name__ == "__main__":
    runStep3Verification()
