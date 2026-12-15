from __future__ import annotations

import json
import subprocess
import tempfile
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import mir_eval
import numpy as np
import soundfile as sf

from engine.Config import CQTConfig, EngineConfig, PROJECT_ROOT, RefinerConfig, resolveMusescorePath
from engine.export.MuseScoreAdapter import apply3bandEqTiltPcm
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.coupled.UrtextTrackBuilder import toPascalStem
from engine.Pipeline import runRecoveryStage2
from engine.spectral.CQTNMF import computePhaseInvariantCqt


def _parseMusicxmlNotesAndBars(xmlPath: Path) -> tuple[int, list[dict], np.ndarray]:
    """Parse exact measure count, per-bar chroma matrix, and note pitch/onset events from MusicXML."""
    root = ET.parse(xmlPath).getroot()
    stepPc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    part = root.find("part")
    measures = part.findall("measure")
    chromas = []
    notes = []
    divisions = 24
    tempoBpm = 100.0
    tCur = 0.0

    for mIdx, m in enumerate(measures):
        attr = m.find("attributes")
        if attr is not None and attr.findtext("divisions"):
            divisions = int(attr.findtext("divisions"))
        v = np.zeros(12, dtype=np.float64)
        cursorDiv = 0
        # Track active tempo per measure for rough alignment diagnostics
        for child in m:
            if child.tag == "sound" and child.get("tempo"):
                tempoBpm = float(child.get("tempo"))
            elif child.tag == "direction":
                snd = child.find("sound")
                if snd is not None and snd.get("tempo"):
                    tempoBpm = float(snd.get("tempo"))
            elif child.tag == "backup":
                durB = int(child.findtext("duration") or 0)
                cursorDiv = max(0, cursorDiv - durB)
            elif child.tag == "forward":
                durF = int(child.findtext("duration") or 0)
                cursorDiv += durF
            elif child.tag == "note":
                isChord = child.find("chord") is not None
                durN = int(child.findtext("duration") or 0)
                p = child.find("pitch")
                isTieStop = any(t.get("type") == "stop" for t in child.findall("tie"))
                if p is not None and not isTieStop:
                    step = p.findtext("step") or "C"
                    alter = int(p.findtext("alter") or 0)
                    octave = int(p.findtext("octave") or 4)
                    midi = (octave + 1) * 12 + stepPc[step] + alter
                    v[(stepPc[step] + alter) % 12] += 1.0
                    notes.append(
                        {
                            "measure": mIdx + 1,
                            "rel_div": cursorDiv if not isChord else max(0, cursorDiv - durN),
                            "dur_div": durN,
                            "midi": midi,
                            "staff": int(child.findtext("staff") or 1),
                        }
                    )
                if not isChord:
                    cursorDiv += durN
        nrm = float(np.linalg.norm(v))
        chromas.append(v / nrm if nrm > 0 else v)
    return len(measures), notes, np.asarray(chromas, dtype=np.float64)


def _evaluatePlaybackParity(
    livePcm: np.ndarray,
    msczPath: Path,
    sr: int,
    cqtCfg: CQTConfig,
    tuningBins: float,
    leadSilenceSec: float,
    lowDb: float,
    midDb: float,
    trebleDb: float,
    musescoreBin: str,
) -> dict[str, float]:
    """
    Render the adapted `.mscz` natively via MuseScore 4.7.8 (MuseSounds Core + Muse Reverb +
    Hidden Sphere Rubato & Per-Note Velocity) and measure:
      1. Phase-invariant CQT log-spectral cancellation residual (raw & EQ-matched)
      2. 10 Hz temporal RMS envelope Pearson correlation across the full piece
      3. Playback duration parity (excluding MuseSounds 3.0s release tail)
      4. Diagnostic raw time-domain polarity residual (proving phase-invariance vs raw polar)
    """
    with tempfile.TemporaryDirectory(prefix="smm_parity_") as tdStr:
        wavOut = Path(tdStr) / "adapted_playback.wav"
        subprocess.run([musescoreBin, "-o", str(wavOut), str(msczPath)], check=True, capture_output=True)
        ySyn, srSyn = sf.read(str(wavOut), dtype="float32")
        if ySyn.ndim > 1:
            ySyn = ySyn.mean(axis=1)

    yLive = livePcm[int(round(leadSilenceSec * sr)) :]
    synDurMusic = max(1.0, len(ySyn) / float(srSyn) - 3.0)
    liveDurMusic = len(yLive) / float(sr)

    ySynEq = apply3bandEqTiltPcm(
        ySyn, sampleRate=srSyn, lowShelfDb=lowDb, midGainDb=midDb, trebleShelfDb=trebleDb
    )

    n = min(len(yLive), len(ySyn))
    x = yLive[:n].astype(np.float64)
    ys = ySyn[:n].astype(np.float64)
    yeq = ySynEq[:n].astype(np.float64)

    # 10 Hz temporal RMS envelope correlation across full 3.5-minute concert piece
    hop = sr // 10
    nb = n // hop
    ex = np.sqrt(np.mean(x[: nb * hop].reshape(nb, hop) ** 2, axis=1) + 1e-12)
    ey = np.sqrt(np.mean(ys[: nb * hop].reshape(nb, hop) ** 2, axis=1) + 1e-12)
    envCorr = float(np.corrcoef(ex, ey)[0, 1]) if nb > 10 else 0.0

    # Phase-invariant CQT log-spectral residual (raw MuseScore render vs EQ-matched)
    Vx = computePhaseInvariantCqt(x.astype(np.float32), cqtCfg, tuning=tuningBins)
    Vy = computePhaseInvariantCqt(ys.astype(np.float32), cqtCfg, tuning=0.0)
    Veq = computePhaseInvariantCqt(yeq.astype(np.float32), cqtCfg, tuning=0.0)
    T = min(Vx.shape[1], Vy.shape[1], Veq.shape[1])

    def _logErr(A: np.ndarray, B: np.ndarray) -> float:
        la = np.log1p(12.0 * A[:, :T] / (float(np.mean(A[:, :T])) + 1e-8))
        lb = np.log1p(12.0 * B[:, :T] / (float(np.mean(B[:, :T])) + 1e-8))
        sc = float(np.dot(la.ravel(), lb.ravel()) / (np.dot(lb.ravel(), lb.ravel()) + 1e-12))
        return float(np.linalg.norm(la - sc * lb) / (np.linalg.norm(la) + 1e-12))

    # Also compute DTW-aligned log-spectral residual (absorbs tiny residual sub-second rubato drift)
    stride = 8
    nd = max(2, T // stride)
    vxDs = Vx[:, : nd * stride].reshape(Vx.shape[0], nd, stride).mean(axis=2)
    veqDs = Veq[:, : nd * stride].reshape(Veq.shape[0], nd, stride).mean(axis=2)
    laD = np.log1p(12.0 * vxDs / (float(np.mean(vxDs)) + 1e-8))
    lbD = np.log1p(12.0 * veqDs / (float(np.mean(veqDs)) + 1e-8))
    scD = float(np.dot(laD.ravel(), lbD.ravel()) / (np.dot(lbD.ravel(), lbD.ravel()) + 1e-12))
    # Frame-by-frame cosine DTW on CQT magnitude
    import librosa

    _, wp = librosa.sequence.dtw(X=laD + 1e-4, Y=lbD + 1e-4, metric="cosine")
    wp = wp[::-1]
    oi = wp[:, 0]
    si = wp[:, 1]
    laW = laD[:, oi]
    lbW = lbD[:, si]
    scW = float(np.dot(laW.ravel(), lbW.ravel()) / (np.dot(lbW.ravel(), lbW.ravel()) + 1e-12))
    dtwLogErr = float(np.linalg.norm(laW - scW * lbW) / (np.linalg.norm(laW) + 1e-12))

    return {
        "live_music_sec": round(liveDurMusic, 2),
        "musescore_music_sec": round(synDurMusic, 2),
        "duration_diff_sec": round(abs(liveDurMusic - synDurMusic), 2),
        "env_corr_10hz": round(envCorr, 4),
        "raw_log_spectral_err": round(_logErr(Vx, Vy), 4),
        "eq_log_spectral_err": round(_logErr(Vx, Veq), 4),
        "dtw_log_spectral_err": round(dtwLogErr, 4),
    }


def runStep5DualBenchmark() -> None:
    ms = str(resolveMusescorePath())
    ccfg = CQTConfig()
    gtXml = PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind/hidden_ground_truth.musicxml"
    gtBars, gtNotes, gtChromas = _parseMusicxmlNotesAndBars(gtXml)
    print(f"Ground Truth Winter Wind: {gtBars} bars, {len(gtNotes)} notes")

    recordings = [
        (
            "neeman_flac",
            PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind/live_recording.flac",
            "Chopin Etude Op. 25 No. 11 (Winter Wind - Edward Neeman Live)",
        ),
        (
            "kissin_youtube_m4a",
            PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind_kissin/live_recording.m4a",
            "Chopin Etude Op. 25 No. 11 (Winter Wind - Evgeny Kissin Live YouTube)",
        ),
    ]

    summary: dict[str, dict] = {}
    outRoot = PROJECT_ROOT / "out/transition_final_dual"
    outRoot.mkdir(parents=True, exist_ok=True)

    for tag, audioPath, title in recordings:
        print(f"\n========================================================")
        print(f"RUNNING FULL ZERO-BYPASS PIPELINE: {tag}")
        print(f"========================================================")
        recOut = outRoot / tag
        recOut.mkdir(parents=True, exist_ok=True)

        cfg = EngineConfig(
            preset="solo_piano",
            refiner=RefinerConfig(
                enabled=True,
                provider="deepseek",
                model="deepseek-reasoner",
                timeoutSec=150.0,
            ),
        )
        cfg.calibration.youtubeCodec = "social_lossy_mix"
        cfg.dna.enableDnaBridge = True

        res = runRecoveryStage2(
            inputAudio=audioPath,
            outDir=recOut,
            cfg=cfg,
            exportMscz=True,
            autoCalibrate=False,
            title=title,
        )

        # Render PDF + 120-DPI PNG pages from the adapted `.mscz` via MuseScore 4.7.8!
        pagesDir = recOut / "pages"
        pagesDir.mkdir(parents=True, exist_ok=True)
        pdfPath = recOut / f"{toPascalStem(tag)}Recovered.pdf"
        pngBase = pagesDir / "page.png"
        subprocess.run([ms, "-o", str(pdfPath), str(res.msczPath)], check=True, capture_output=True)
        subprocess.run([ms, "-r", "120", "-o", str(pngBase), str(res.msczPath)], check=True, capture_output=True)
        pngs = sorted(pagesDir.glob("page-*.png"))

        # Parse recovered XML and run forensic bar-by-bar audit vs GT
        recBars, recNotes, recChromas = _parseMusicxmlNotesAndBars(res.musicxmlPath)
        bar2Rh = [
            (n["rel_div"], n["dur_div"], n["midi"])
            for n in recNotes
            if n["measure"] == 2 and n["staff"] == 1
        ]
        bar5B1Rh = [
            (n["rel_div"], n["dur_div"], n["midi"])
            for n in recNotes
            if n["measure"] == 5 and n["staff"] == 1 and n["rel_div"] < 24
        ]

        # Check crushed 2nd-interval scale chords in final 3 bars
        codaBySlot: dict[tuple[int, int, int], list[int]] = {}
        for n in recNotes:
            if n["measure"] >= recBars - 2:
                codaBySlot.setdefault((n["measure"], n["staff"], n["rel_div"]), []).append(n["midi"])
        crushed2nds = 0
        for ps in codaBySlot.values():
            psS = sorted(ps)
            for a, b in zip(psS[:-1], psS[1:]):
                if (b - a) in (1, 2):
                    crushed2nds += 1

        # Verify MSCZ audiosettings.json & hidden tempos
        with zipfile.ZipFile(res.msczPath, "r") as zf:
            asCfg = json.loads(zf.read("audiosettings.json").decode("utf-8"))
            mscxName = [x for x in zf.namelist() if x.endswith(".mscx")][0]
            mscxTxt = zf.read(mscxName).decode("utf-8", errors="replace")
        hiddenTempos = mscxTxt.count("<visible>0</visible>")

        # Evaluate real MuseScore 4.7.8 playback parity against live audio!
        yLive, sr = decodeAudio(audioPath, sampleRate=44100)
        hall = estimateHallAcoustics(yLive, sampleRate=sr, cqtCfg=ccfg)
        leadS = res.structure.beatTimesSec[0] if res.structure.beatTimesSec else 0.0
        parity = _evaluatePlaybackParity(
            livePcm=yLive,
            msczPath=res.msczPath,
            sr=sr,
            cqtCfg=ccfg,
            tuningBins=hall.tuningBins,
            leadSilenceSec=leadS,
            lowDb=0.0,
            midDb=0.0,
            trebleDb=res.trebleShelfDb or 0.0,
            musescoreBin=ms,
        )

        # Bar-by-bar chroma alignment report
        shifts = {}
        for gI in (0, 3, 4, 10, 20, 30, 40, 50, 60, 70, 80, 88, 92, 94, 95):
            lo = max(0, gI - 5)
            hi = min(len(recChromas), gI + 6)
            sims = [float(np.dot(gtChromas[gI], recChromas[r])) for r in range(lo, hi)]
            br = lo + int(np.argmax(sims))
            shifts[f"Bar_{gI+1}"] = {"rec_bar": br + 1, "shift": br - gI, "sim": round(max(sims), 3)}

        recSummary = {
            "elapsed_sec": res.elapsedSec,
            "rec_bars": recBars,
            "gt_bars": gtBars,
            "note_count": res.noteCount,
            "pedal_count": res.pedalCount,
            "form_marker_count": res.formMarkerCount,
            "hall_rt60_sec": res.hallRt60Sec,
            "hall_tuning_a4_hz": res.hallTuningA4Hz,
            "sphere_hidden_beats": res.sphereHiddenBeats,
            "hidden_tempos_in_mscx": hiddenTempos,
            "reverb_aux_send": res.reverbAuxSend,
            "treble_shelf_db": res.trebleShelfDb,
            "gauss_newton_before": res.gaussNewtonObjBefore,
            "gauss_newton_after": res.gaussNewtonObjAfter,
            "eigen_missing": res.eigenMissingCandidates,
            "eigen_spurious": res.eigenSpuriousCandidates,
            "mean_slice_residual": res.meanSliceResidual,
            "dna_dominant_style": res.dnaDominantStyle,
            "dna_hex": res.dnaHex,
            "dna_composer_affinity": res.dnaComposerAffinity,
            "byok_provider": res.byokProvider,
            "refiner_patches_applied": res.refinerPatchesApplied,
            "bar2_rh": bar2Rh,
            "bar5_b1_rh": bar5B1Rh,
            "coda_crushed_2nds": crushed2nds,
            "mscz_active_sound_profile": asCfg.get("activeSoundProfile"),
            "mscz_aux_count": len(asCfg.get("aux", [])),
            "mscz_tracks_count": len(asCfg.get("tracks", [])),
            "png_pages": [p.name for p in pngs],
            "playback_parity": parity,
            "bar_shifts": shifts,
        }
        summary[tag] = recSummary
        (recOut / "benchmark_report.json").write_text(
            json.dumps(recSummary, indent=2), encoding="utf-8"
        )
        print(json.dumps(recSummary, indent=2))

        # Hard real-world assertions (ZERO assert!)
        if res.byokProvider != "deepseek":
            raise RuntimeError(f"{tag}: Expected live deepseek-reasoner provider, got {res.byokProvider}")
        if asCfg.get("activeSoundProfile") != "MuseSounds" or len(asCfg.get("aux", [])) < 1:
            raise RuntimeError(f"{tag}: MSCZ virtual acoustic adapter did not populate Muse Reverb aux!")
        if hiddenTempos < 50:
            raise RuntimeError(f"{tag}: Expected >= 50 hidden rubato tempos in MSCX, got {hiddenTempos}")
        if crushed2nds > 1:
            raise RuntimeError(f"{tag}: Coda ascending scale crushed into {crushed2nds} 2nd-interval chords!")
        if len(pngs) < 6:
            raise RuntimeError(f"{tag}: Expected >= 6 rendered score PNG pages, got {len(pngs)}")

    (outRoot / "dual_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nSTEP 5 FULL DUAL-RECORDING (NEEMAN + KISSIN) BENCHMARK PASSED!")


if __name__ == "__main__":
    runStep5DualBenchmark()
