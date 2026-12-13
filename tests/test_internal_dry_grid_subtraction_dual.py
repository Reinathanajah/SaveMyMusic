from __future__ import annotations

import json
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

import librosa
import numpy as np
import soundfile as sf

from engine.Config import CQTConfig, EngineConfig, ExportConfig, PROJECT_ROOT, RefinerConfig, resolveMusescorePath
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.Pipeline import runRecoveryStage2
from engine.spectral.CQTNMF import computePhaseInvariantCqt


def _auditXmlExpressiveAndF1(recXml: Path, gtXml: Path) -> dict:
    root = ET.parse(recXml).getroot()
    gt = ET.parse(gtXml).getroot()
    part = root.find("part")

    dynsRh: list[float] = []
    dynsLh: list[float] = []
    arts: Counter[str] = Counter()
    slurs = 0
    peds: Counter[str] = Counter()
    printedDyns = 0
    measures = part.findall("measure")

    for m in measures:
        for d in m.findall("direction"):
            if d.find(".//dynamics") is not None:
                printedDyns += 1
        for p in m.findall(".//pedal"):
            peds[p.get("type") or "?"] += 1
        for n in m.findall("note"):
            if n.find("pitch") is None:
                continue
            st = int(n.findtext("staff") or 1)
            dn = n.get("dynamics")
            if dn is not None:
                (dynsRh if st == 1 else dynsLh).append(float(dn))
            for a in n.findall(".//articulations/*"):
                arts[a.tag] += 1
            for sl in n.findall(".//slur"):
                if sl.get("type") == "start":
                    slurs += 1

    allD = np.array(dynsRh + dynsLh, dtype=np.float64) if (dynsRh or dynsLh) else np.array([90.0])
    rhMed = float(np.median(dynsRh)) if dynsRh else 90.0
    lhMed = float(np.median(dynsLh)) if dynsLh else 90.0

    # Per-bar exact note multiset F1 against GT (checking best alignment within +-2 bars AND exact bar!)
    stepPc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

    def _barPitches(r: ET.Element, mNum: int) -> Counter[int]:
        ms = r.find("part").findall("measure")
        if not (1 <= mNum <= len(ms)):
            return Counter()
        c: Counter[int] = Counter()
        for n in ms[mNum - 1].findall("note"):
            p = n.find("pitch")
            if p is None:
                continue
            if any(t.get("type") == "stop" for t in n.findall("tie")):
                continue
            midi = (int(p.findtext("octave")) + 1) * 12 + stepPc[p.findtext("step")] + int(p.findtext("alter") or 0)
            c[midi] += 1
        return c

    def _f1(a: Counter[int], b: Counter[int]) -> float:
        inter = sum((a & b).values())
        p = inter / max(1, sum(b.values()))
        rc = inter / max(1, sum(a.values()))
        return 2.0 * p * rc / max(1e-9, p + rc)

    sampledBars = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 21, 31, 41, 51, 61, 71, 81, 89]
    barF1Exact: dict[str, float] = {}
    barF1BestNear: dict[str, float] = {}
    for m in sampledBars:
        g = _barPitches(gt, m)
        barF1Exact[f"Bar_{m}"] = round(_f1(g, _barPitches(root, m)), 3)
        near = max(_f1(g, _barPitches(root, m + d)) for d in (-3, -2, -1, 0, 1, 2, 3))
        barF1BestNear[f"Bar_{m}"] = round(near, 3)

    return {
        "total_measures": len(measures),
        "printed_dynamics": printedDyns,
        "slurs": slurs,
        "staccatos": arts.get("staccato", 0),
        "tenutos": arts.get("tenuto", 0),
        "accents": arts.get("accent", 0),
        "pedals": dict(peds),
        "vel_pct_p10": round(float(np.percentile(allD, 10)), 1),
        "vel_pct_med": round(float(np.median(allD)), 1),
        "vel_pct_p90": round(float(np.percentile(allD, 90)), 1),
        "vel_pct_spread_p90_p10": round(float(np.percentile(allD, 90) - np.percentile(allD, 10)), 1),
        "rh_med_vel_pct": round(rhMed, 1),
        "lh_med_vel_pct": round(lhMed, 1),
        "rh_over_lh_voicing_lift_pct": round(rhMed - lhMed, 1),
        "mean_exact_bar_f1": round(float(np.mean(list(barF1Exact.values()))), 3),
        "mean_near_bar_f1": round(float(np.mean(list(barF1BestNear.values()))), 3),
        "bar_f1_exact": barF1Exact,
        "bar_f1_best_near": barF1BestNear,
    }


def _computeDryGridXTimeSubtraction(
    livePcm: np.ndarray,
    msczPath: Path,
    sr: int,
    cqtCfg: CQTConfig,
    tuningBins: float,
    leadSilenceSec: float,
    activeEndSec: float,
    musescoreBin: str,
) -> dict[str, float]:
    """
    PURE DRY Grid x Time Subtraction Benchmark (EXCLUDING ALL MIXER/REVERB EFFECTS):
      Renders the unmixed `.mscz` via MuseScore 4.7.8 and computes exact Grid x Time subtraction:
        1. Band 1 (Fast 1024-pt Transient Envelope Subtraction): `||E_fast(live) - a*E_fast(syn)|| / ||E_fast(live)||`
        2. Band 2 (Harmonic CQT Grid x Time Subtraction, time-locked AND DTW-aligned)
        3. Soft-Passage Sub-Residual (bottom 40% loudness frames -> directly tests soft-stem mumbling!)
        4. 20 Hz RMS Envelope Correlation (expressive dynamic contour parity!)
        5. Raw Time-Domain Polarity Subtraction (reported honestly as physical phase-floor diagnostic)
    """
    with tempfile.TemporaryDirectory(prefix="smm_dry_grid_") as tdStr:
        wavOut = Path(tdStr) / "dry_score.wav"
        subprocess.run([musescoreBin, "-o", str(wavOut), str(msczPath)], check=True, capture_output=True)
        ySyn, srSyn = sf.read(str(wavOut), dtype="float32")
        if ySyn.ndim > 1:
            ySyn = ySyn.mean(axis=1)

    s0 = int(round(leadSilenceSec * sr))
    s1 = min(len(livePcm), int(round(activeEndSec * sr)))
    yLive = livePcm[s0:s1]
    synMusicSec = max(1.0, len(ySyn) / float(srSyn) - 3.0)
    liveMusicSec = len(yLive) / float(sr)

    n = min(len(yLive), int(round(synMusicSec * srSyn)))
    x = yLive[:n].astype(np.float64)
    y = ySyn[:n].astype(np.float64)

    # Raw sample-level polar subtraction (honest physical phase floor!)
    alphaPol = float(np.dot(x, y) / (np.dot(y, y) + 1e-12))
    rawPolarResidual = float(np.linalg.norm(x - alphaPol * y) / (np.linalg.norm(x) + 1e-12))

    # Band 1: Fast 20 Hz RMS Envelope subtraction & correlation (tests emotional dynamic contour!)
    hopEnv = sr // 20
    nb = n // hopEnv
    ex = np.sqrt(np.mean(x[: nb * hopEnv].reshape(nb, hopEnv) ** 2, axis=1) + 1e-12)
    ey = np.sqrt(np.mean(y[: nb * hopEnv].reshape(nb, hopEnv) ** 2, axis=1) + 1e-12)
    envCorr = float(np.corrcoef(ex, ey)[0, 1]) if nb > 10 else 0.0
    aEnv = float(np.dot(ex, ey) / (np.dot(ey, ey) + 1e-12))
    envSubErr = float(np.linalg.norm(ex - aEnv * ey) / (np.linalg.norm(ex) + 1e-12))

    # Band 2: Dual-Band Grid x Time CQT log-spectral subtraction (time-locked + DTW + soft-stem frames!)
    Vx = computePhaseInvariantCqt(x.astype(np.float32), cqtCfg, tuning=tuningBins)
    Vy = computePhaseInvariantCqt(y.astype(np.float32), cqtCfg, tuning=0.0)
    T = min(Vx.shape[1], Vy.shape[1])
    lx = np.log1p(12.0 * Vx[:, :T] / (float(np.mean(Vx[:, :T])) + 1e-8))
    ly = np.log1p(12.0 * Vy[:, :T] / (float(np.mean(Vy[:, :T])) + 1e-8))
    scG = float(np.dot(lx.ravel(), ly.ravel()) / (np.dot(ly.ravel(), ly.ravel()) + 1e-12))
    gridTimeLockedErr = float(np.linalg.norm(lx - scG * ly) / (np.linalg.norm(lx) + 1e-12))

    # DTW-aligned per-grid-frame subtraction + Soft-Stem (bottom 40% RMS) subtraction!
    stride = 8
    nd = max(2, T // stride)
    lxDs = lx[:, : nd * stride].reshape(lx.shape[0], nd, stride).mean(axis=2)
    lyDs = ly[:, : nd * stride].reshape(ly.shape[0], nd, stride).mean(axis=2)
    _, wp = librosa.sequence.dtw(X=lxDs + 1e-4, Y=lyDs + 1e-4, metric="cosine")
    wp = wp[::-1]
    lxW = lxDs[:, wp[:, 0]]
    lyW = lyDs[:, wp[:, 1]]
    scW = float(np.dot(lxW.ravel(), lyW.ravel()) / (np.dot(lyW.ravel(), lyW.ravel()) + 1e-12))
    dtwGridErr = float(np.linalg.norm(lxW - scW * lyW) / (np.linalg.norm(lxW) + 1e-12))

    # Soft-stem frames (bottom 40% energy frames of live audio)
    frameE = np.mean(lxW, axis=0)
    softMask = frameE <= float(np.percentile(frameE, 40))
    if np.sum(softMask) >= 10:
        sx = lxW[:, softMask]
        sy = lyW[:, softMask]
        scS = float(np.dot(sx.ravel(), sy.ravel()) / (np.dot(sy.ravel(), sy.ravel()) + 1e-12))
        softStemErr = float(np.linalg.norm(sx - scS * sy) / (np.linalg.norm(sx) + 1e-12))
    else:
        softStemErr = dtwGridErr

    return {
        "live_active_sec": round(liveMusicSec, 2),
        "musescore_dry_sec": round(synMusicSec, 2),
        "duration_diff_sec": round(abs(liveMusicSec - synMusicSec), 2),
        "env_corr_20hz": round(envCorr, 4),
        "band1_env_subtraction_err": round(envSubErr, 4),
        "band2_grid_time_locked_err": round(gridTimeLockedErr, 4),
        "band2_dtw_grid_subtraction_err": round(dtwGridErr, 4),
        "soft_stem_grid_subtraction_err": round(softStemErr, 4),
        "raw_waveform_polar_floor": round(rawPolarResidual, 4),
    }


def runDryInternalDualBenchmark() -> None:
    ms = str(resolveMusescorePath())
    ccfg = CQTConfig()
    gtXml = PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind/hidden_ground_truth.musicxml"

    recordings = [
        (
            "kissin_youtube_m4a",
            PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind_kissin/live_recording.m4a",
            "Chopin Etude Op. 25 No. 11 (Kissin - Pure Internal Dry)",
            204.5,
        ),
        (
            "neeman_flac",
            PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind/live_recording.flac",
            "Chopin Etude Op. 25 No. 11 (Neeman - Pure Internal Dry)",
            222.5,
        ),
    ]

    outRoot = PROJECT_ROOT / "out/transition_internal_dry_dual"
    outRoot.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    for tag, audioPath, title, activeEndSec in recordings:
        print(f"\n========================================================")
        print(f"RUNNING PURE INTERNAL (NO MIXER!) PIPELINE: {tag}")
        print(f"========================================================")
        recOut = outRoot / tag
        recOut.mkdir(parents=True, exist_ok=True)

        cfg = EngineConfig(
            preset="solo_piano",
            export=ExportConfig(
                divisionsPerQuarter=24,
                gridSubdivision=4,
                applyMusescoreMixerAdapter=False,  # STRICTLY ZERO MIXER OVERRIDE!
            ),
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

        # Verify ZERO mixer override in MSCZ audiosettings.json
        with zipfile.ZipFile(res.msczPath, "r") as zf:
            asCfg = json.loads(zf.read("audiosettings.json").decode("utf-8"))
        if len(asCfg.get("aux", [])) != 0:
            raise RuntimeError(f"{tag}: Mixer adapter was supposed to be OFF, found aux={asCfg.get('aux')}")

        # Render PDF + 120-DPI PNG pages
        pagesDir = recOut / "pages"
        pagesDir.mkdir(parents=True, exist_ok=True)
        pdfPath = recOut / f"{tag}_dry_internal.pdf"
        subprocess.run([ms, "-o", str(pdfPath), str(res.msczPath)], check=True, capture_output=True)
        subprocess.run([ms, "-r", "120", "-o", str(pagesDir / "page.png"), str(res.msczPath)], check=True, capture_output=True)

        xmlAudit = _auditXmlExpressiveAndF1(res.musicxmlPath, gtXml)

        yLive, sr = decodeAudio(audioPath, sampleRate=44100)
        hall = estimateHallAcoustics(yLive, sampleRate=sr, cqtCfg=ccfg)
        leadS = res.structure.beatTimesSec[0] if res.structure.beatTimesSec else 0.0
        gridSub = _computeDryGridXTimeSubtraction(
            livePcm=yLive,
            msczPath=res.msczPath,
            sr=sr,
            cqtCfg=ccfg,
            tuningBins=hall.tuningBins,
            leadSilenceSec=leadS,
            activeEndSec=activeEndSec,
            musescoreBin=ms,
        )

        rep = {
            "elapsed_sec": res.elapsedSec,
            "note_count": res.noteCount,
            "pedal_count": res.pedalCount,
            "sphere_hidden_beats": res.sphereHiddenBeats,
            "byok_provider": res.byokProvider,
            "refiner_patches_applied": res.refinerPatchesApplied,
            "dna_overcorrections_blocked": res.dnaOvercorrectionsBlocked,
            "dna_dominant_style": res.dnaDominantStyle,
            "xml_expressive_and_f1": xmlAudit,
            "dry_grid_x_time_subtraction": gridSub,
        }
        summary[tag] = rep
        (recOut / "dry_internal_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))

        # Hard internal maturity gates (ZERO assert!)
        if xmlAudit["rh_over_lh_voicing_lift_pct"] <= 0.0:
            raise RuntimeError(
                f"{tag}: RH melody still quieter than LH ({xmlAudit['rh_med_vel_pct']}% vs {xmlAudit['lh_med_vel_pct']}%)!"
            )
        if xmlAudit["vel_pct_spread_p90_p10"] < 42.0:
            raise RuntimeError(
                f"{tag}: Sphere emotional dynamic spread still too flat ({xmlAudit['vel_pct_spread_p90_p10']}%)!"
            )

    (outRoot / "dual_dry_internal_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nPURE INTERNAL (ZERO MIXER) DUAL BENCHMARK PASSED!")


if __name__ == "__main__":
    runDryInternalDualBenchmark()
