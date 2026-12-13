from __future__ import annotations

import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.Config import (
    CalibrationConfig,
    ConductorConfig,
    CQTConfig,
    DATA_DIR,
    DEFAULT_CALIBRATION_DB,
    DNAUniverseConfig,
    EngineConfig,
    ExportConfig,
    RefinerConfig,
    RopeTreeConfig,
    SynthesisConfig,
    loadPreset,
    resolveMusescorePath,
)
from engine.dna.CorpusBuilder import parseExternalMusicxmlToGraph
from engine.Pipeline import runRecoveryStage2
from engine.refiner.LLMClient import listConfiguredByokProviders
from tests.test_gate1_neural_piano import evaluateGate1AgainstGt


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"UNIT 1G FASE 1 FAILURE: {msg}")


def runFullFase1WinterWind() -> dict:
    t0 = time.perf_counter()
    audioPath = DATA_DIR / "blind_benchmarks" / "chopin_winter_wind" / "live_recording.flac"
    gtXml = DATA_DIR / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
    outDir = ROOT / "out" / "fase1_winter_wind_final"
    outDir.mkdir(parents=True, exist_ok=True)

    _require(audioPath.exists(), f"Missing Winter Wind live audio: {audioPath}")
    _require(gtXml.exists(), f"Missing Winter Wind GT XML: {gtXml}")
    _require(
        "deepseek" in listConfiguredByokProviders(),
        "DEEPSEEK_API_KEY not found in .env — required for Unit 1G deepseek-reasoner verification!",
    )

    cfg = EngineConfig(
        preset="solo_piano",
        cqt=CQTConfig(),
        calibration=CalibrationConfig(
            probeDynamic="mf",
            youtubeCodec="social_lossy_mix",
            calibrationDbPath=DEFAULT_CALIBRATION_DB,
        ),
        ropetree=RopeTreeConfig(barsPerSlice=4),
        synthesis=SynthesisConfig(renderDirtySlices=True),
        conductor=ConductorConfig(enableConductorPass=True, enableDpQuantizer=True),
        dna=DNAUniverseConfig(
            universeDbPath=DATA_DIR / "dna_universe_piano.smmdna",
            codecProfile="social_lossy_mix",
            enableDnaBridge=True,
        ),
        refiner=RefinerConfig(
            enabled=True,
            provider="deepseek",
            model="deepseek-reasoner",
            timeoutSec=150.0,
            maxFlaggedBars=8,
        ),
        export=ExportConfig(divisionsPerQuarter=24, gridSubdivision=4),
    )

    # FULL ZERO-BYPASS END-TO-END RUN OF run_recovery_stage2!
    result = runRecoveryStage2(
        inputAudio=audioPath,
        outDir=outDir,
        cfg=cfg,
        exportMscz=True,
        autoCalibrate=False,
        title="Etude Op. 25 No. 11 in A minor (Winter Wind)",
        runId="fase1_winter_wind_final",
    )

    # 1. Audit final MusicXML 4.0 thoroughly
    xmlPath = result.musicxmlPath
    msczPath = result.msczPath
    _require(xmlPath.exists(), f"Missing output MusicXML: {xmlPath}")
    _require(msczPath is not None and msczPath.exists(), f"Missing output MSCZ: {msczPath}")

    root = ET.parse(str(xmlPath)).getroot()
    measures = root.findall("./part[1]/measure")
    nMeasures = len(measures)

    durErrors = 0
    rest32nd = 0
    sextupletNotes = 0
    tripletNotes = 0
    tupletStarts = 0
    tupletStops = 0
    pedalStarts = 0
    pedalChanges = 0
    pedalStops = 0
    octDowns = 0
    octStops = 0
    fermatas = 0
    doubleBarlines: list[int] = []
    finalBarlines: list[int] = []
    expressionsEmitted: list[tuple[int, str]] = []

    for m in measures:
        mNum = int(m.attrib["number"])
        vSums: dict[str, int] = {}
        for child in list(m):
            if child.tag == "note":
                isChord = child.find("chord") is not None
                dur = int(child.findtext("duration", "0"))
                v = child.findtext("voice", "1")
                if not isChord:
                    vSums[v] = vSums.get(v, 0) + dur
                if child.find("rest") is not None and child.findtext("type") == "32nd":
                    rest32nd += 1
                tm = child.find("time-modification")
                if tm is not None and not isChord:
                    act = tm.findtext("actual-notes")
                    if act == "6":
                        sextupletNotes += 1
                    elif act == "3":
                        tripletNotes += 1
                for tup in child.findall("./notations/tuplet"):
                    if tup.attrib.get("type") == "start":
                        tupletStarts += 1
                    elif tup.attrib.get("type") == "stop":
                        tupletStops += 1
                if child.find("./notations/fermata") is not None:
                    fermatas += 1
            elif child.tag == "direction":
                for ped in child.findall(".//pedal"):
                    pt = ped.attrib.get("type")
                    if pt == "start":
                        pedalStarts += 1
                    elif pt == "change":
                        pedalChanges += 1
                    elif pt == "stop":
                        pedalStops += 1
                for osh in child.findall(".//octave-shift"):
                    ot = osh.attrib.get("type")
                    if ot == "down":
                        octDowns += 1
                    elif ot == "stop":
                        octStops += 1
                for wEl in child.findall("./direction-type/words"):
                    txt = (wEl.text or "").strip()
                    if txt and wEl.attrib.get("font-style") == "italic":
                        expressionsEmitted.append((mNum, txt))
            elif child.tag == "barline":
                bs = child.findtext("bar-style", "")
                if bs == "light-light":
                    doubleBarlines.append(mNum)
                elif bs == "light-heavy":
                    finalBarlines.append(mNum)

        for v, sDiv in vSums.items():
            if sDiv != 96:
                durErrors += 1

    # Check anti-spam expression invariant (zero identical consecutive expression within 8 bars)
    spamViolations = 0
    lastSeen: dict[str, int] = {}
    for mNum, txt in expressionsEmitted:
        k = txt.lower()
        if k in ("rit.", "accel.", "una corda", "tre corde"):
            continue
        if k in lastSeen and (mNum - lastSeen[k]) < 8:
            spamViolations += 1
        lastSeen[k] = mNum

    # 2. Evaluate recovered MusicXML score against hidden Ground Truth via DTW + mir_eval!
    preset = loadPreset("solo_piano")
    gtGraph = parseExternalMusicxmlToGraph(gtXml, preset, maxBars=200)
    estGraph = parseExternalMusicxmlToGraph(xmlPath, preset, maxBars=200)
    _require(gtGraph is not None and estGraph is not None, "Failed parsing GT or recovered MusicXML")
    mirMetrics = evaluateGate1AgainstGt(estGraph.notes, gtGraph, estGraph.durationSec)

    # 3. Export final PDF & 120-DPI PNG pages via MuseScore 4.7.8
    mscore = resolveMusescorePath()
    pdfPath = outDir / "winter_wind_recovered.pdf"
    pagesDir = outDir / "pages"
    pagesDir.mkdir(parents=True, exist_ok=True)
    for oldPng in pagesDir.glob("page-*.png"):
        oldPng.unlink(missing_ok=True)

    subprocess.run(
        [str(mscore), "-o", str(pdfPath), str(msczPath)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    subprocess.run(
        [str(mscore), "-r", "120", "-o", str(pagesDir / "page.png"), str(msczPath)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    pngPages = sorted(
        pagesDir.glob("page-*.png"),
        key=lambda p: int(p.stem.split("-")[-1]),
    )

    # 4. Enforce EVERY hard Fase 1 acceptance criterion!
    _require(95 <= nMeasures <= 97, f"Measure count out of [95..97]: {nMeasures}")
    _require(
        result.structure.globalKeyTonic == "A" and result.structure.globalKeyMode == "minor",
        f"Expected A minor, got {result.structure.globalKeyTonic} {result.structure.globalKeyMode}",
    )
    _require(result.dnaDominantStyle == "chopin", f"Expected blind DNA chopin, got {result.dnaDominantStyle}")
    _require(result.byokProvider == "deepseek", f"Expected live deepseek-reasoner BYOK, got {result.byokProvider}")
    _require(durErrors == 0, f"Duration errors found: {durErrors}")
    _require(rest32nd == 0, f"32nd rests found: {rest32nd}")
    _require(spamViolations == 0, f"Expression spam violations: {spamViolations}, exprs={expressionsEmitted}")
    _require(sextupletNotes >= 1200, f"Too few 6:4 sextuplets: {sextupletNotes}")
    _require(tupletStarts == tupletStops, f"Unbalanced tuplets: {tupletStarts}/{tupletStops}")
    _require(pedalStarts >= 10 and (pedalStarts + pedalChanges) >= 40 and pedalStarts == pedalStops,
             f"Pedal check failed: {pedalStarts}+{pedalChanges}/{pedalStops}")
    _require(octDowns >= 5 and octDowns == octStops, f"8va check failed: {octDowns}/{octStops}")
    _require(5 in doubleBarlines and nMeasures in finalBarlines and fermatas >= 1,
             f"Form barlines/fermata failed: dbl={doubleBarlines}, fbl={finalBarlines}, ferm={fermatas}")
    _require(len(result.residualBars) == nMeasures, f"ResidualBars {len(result.residualBars)} != {nMeasures}")
    _require(
        result.heatmapHtmlPath is not None and result.heatmapHtmlPath.exists(),
        "Missing residual_heatmap.html",
    )
    _require(
        mirMetrics["mir_eval_onset_100ms_F1"] >= 0.87,
        f"Quantized score mir_eval_onset_100ms_F1 too low: {mirMetrics['mir_eval_onset_100ms_F1']}",
    )
    _require(
        mirMetrics["exact_MIDI_frame_F1"] >= 0.80,
        f"Quantized score exact_MIDI_frame_F1 too low: {mirMetrics['exact_MIDI_frame_F1']}",
    )
    _require(
        mirMetrics["hand_split_accuracy"] >= 0.96,
        f"Hand split accuracy too low: {mirMetrics['hand_split_accuracy']}",
    )
    _require(
        mirMetrics["rh_lh_duplicate_notes"] == 0,
        f"RH/LH duplicate notes found: {mirMetrics['rh_lh_duplicate_notes']}",
    )
    _require(
        result.meanSliceResidual is not None and result.meanSliceResidual <= 0.74,
        f"Closed-loop MuseSounds+Hall mean_slice_residual too high: {result.meanSliceResidual}",
    )
    _require(pdfPath.exists() and pdfPath.stat().st_size > 10_000, f"Missing/tiny PDF: {pdfPath}")
    _require(len(pngPages) >= 8, f"Expected >= 8 PNG pages, got {len(pngPages)}")

    report = {
        "unit": "1G_full_fase1_winter_wind_deepseek_reasoner",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "pipeline_result": {
            "frontend_mode": result.frontendMode,
            "note_count": result.noteCount,
            "notes_per_instrument": result.notesPerInstrument,
            "key": f"{result.structure.globalKeyTonic} {result.structure.globalKeyMode}",
            "measures": nMeasures,
            "hall_rt60_sec": result.hallRt60Sec,
            "hall_tuning_a4_hz": result.hallTuningA4Hz,
            "pedal_count": result.pedalCount,
            "form_marker_count": result.formMarkerCount,
            "mean_slice_residual": result.meanSliceResidual,
            "residual_bars_count": len(result.residualBars),
            "stage2_iterations": result.stage2Iterations,
            "dna_dominant_style": result.dnaDominantStyle,
            "dna_composer_affinity": result.dnaComposerAffinity,
            "dna_hex": result.dnaHex,
            "dna_norm_before": result.dnaNormBefore,
            "dna_norm_after": result.dnaNormAfter,
            "byok_provider": result.byokProvider,
            "byok_model": "deepseek-reasoner",
            "refiner_patches_applied": result.refinerPatchesApplied,
            "dna_overcorrections_blocked": result.dnaOvercorrectionsBlocked,
        },
        "engraving_audit": {
            "duration_errors": durErrors,
            "rest_32nd_count": rest32nd,
            "sextuplet_6_4_notes": sextupletNotes,
            "triplet_3_2_notes": tripletNotes,
            "tuplet_balance": f"{tupletStarts}/{tupletStops}",
            "pedal_starts": pedalStarts,
            "pedal_changes": pedalChanges,
            "pedal_stops": pedalStops,
            "octave_8va_balance": f"{octDowns}/{octStops}",
            "double_barlines": doubleBarlines,
            "final_barlines": finalBarlines,
            "fermatas": fermatas,
            "expressions_emitted": expressionsEmitted,
            "spam_violations": spamViolations,
        },
        "mir_score_vs_gt": {
            "exact_MIDI_frame_F1": mirMetrics["exact_MIDI_frame_F1"],
            "chroma_frame_F1": mirMetrics["chroma_frame_F1"],
            "mir_eval_onset_50ms_F1": mirMetrics["mir_eval_onset_50ms_F1"],
            "mir_eval_onset_100ms_F1": mirMetrics["mir_eval_onset_100ms_F1"],
            "hand_split_accuracy": mirMetrics["hand_split_accuracy"],
            "rh_lh_duplicate_notes": mirMetrics["rh_lh_duplicate_notes"],
        },
        "outputs": {
            "musicxml": str(xmlPath),
            "mscz": str(msczPath),
            "pdf": str(pdfPath),
            "heatmap_html": str(result.heatmapHtmlPath),
            "png_page_count": len(pngPages),
            "page_first": str(pngPages[0]),
            "page_mid": str(pngPages[len(pngPages) // 2]),
            "page_last": str(pngPages[-1]),
        },
        "status": "PASSED",
    }

    repPath = ROOT / "out" / "fase1_ablation" / "unit1g_fase1_final_report.json"
    repPath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    runFullFase1WinterWind()
