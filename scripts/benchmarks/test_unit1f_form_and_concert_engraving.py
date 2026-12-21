"""UNIT-ONLY STATIC SNAPSHOT HARNESS (ANTI-GOODHART §3.5 NOTICE).

Reads pre-saved `out/gate1_verification/winter_wind_transkun_raw.json` strictly to
benchmark FormAnalyzer & concert engraving helpers in isolation. NEVER cite this
script as live HEAD audio-to-score E2E proof — run fresh HEAD inference +
`tests/test_live_kissin_truth_gate.py`.
"""
from __future__ import annotations

STATIC_SNAPSHOT_ONLY = True

import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.calibration.DeTailStore import DeTailStore
from engine.conductor.ConductorPass import runConductorPass
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import (
    ConductorConfig,
    CQTConfig,
    DATA_DIR,
    DEFAULT_CALIBRATION_DB,
    ExportConfig,
    SynthesisConfig,
    loadPreset,
    resolveMusescorePath,
)
from engine.dna.DNABridge import applyDnaConductorReinforcement
from engine.dna.DNASolver import solveSongDna
from engine.dna.VEBUniverse import DNAUniverseStore
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ingress.HallReverb import estimateHallAcoustics
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, PedalEvent, SegmentStructure, StructureMap
from engine.spectral.NeuralPiano import PedalSpan, RawPianoNote, splitPianoHandsDp
from engine.structure.BeatTracker import trackDynamicBeatsAndTempo
from engine.structure.FormAnalyzer import analyzeMusicalForm
from engine.structure.KeyDetector import detectKeyFromNotes
from engine.synthesis.ArticulationFSM import applyArticulationFsm
from engine.synthesis.DynamicMixerSolver import solveDynamicsAndMixer


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"UNIT 1F FAILURE: {msg}")


def runUnit1f() -> dict:
    t0 = time.perf_counter()
    audioPath = DATA_DIR / "blind_benchmarks" / "chopin_winter_wind" / "live_recording.flac"
    rawCache = ROOT / "out" / "gate1_verification" / "winter_wind_transkun_raw.json"
    dnaDb = DATA_DIR / "dna_universe_piano.smmdna"

    preset = loadPreset("solo_piano")
    cqtCfg = CQTConfig()
    store = DeTailStore(DEFAULT_CALIBRATION_DB)
    prior = OrchestrationPrior.loadFromSqlite(DEFAULT_CALIBRATION_DB, "solo_piano")
    y, sr = decodeAudio(audioPath, sampleRate=cqtCfg.sampleRate)
    durSec = len(y) / float(sr)
    hall = estimateHallAcoustics(y, sampleRate=sr, cqtCfg=cqtCfg)

    rawPayload = json.loads(rawCache.read_text(encoding="utf-8"))
    rawNotes = [RawPianoNote(**x) for x in rawPayload["notes"]]
    rawPedals = [PedalSpan(**x) for x in rawPayload["pedals"]]

    initStruct = StructureMap(
        sourcePath=audioPath,
        durationSec=durSec,
        sampleRate=sr,
        globalTempoBpm=112.0,
        segments=[SegmentStructure(segmentIndex=0, startSec=0.0, endSec=durSec, tempoBpm=112.0)],
    )

    splitNotes = splitPianoHandsDp(rawNotes, rhId="piano_rh", lhId="piano_lh")
    counts = {"piano_rh": 0, "piano_lh": 0}
    for n in splitNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    graph = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=initStruct.durationSec,
        tempoBpm=initStruct.globalTempoBpm,
        notes=splitNotes,
        notesPerInstrument=counts,
        pedals=[
            PedalEvent(ccNumber=p.ccNumber, startSec=round(p.startSec, 4), endSec=round(max(p.startSec + 0.04, p.endSec), 4), instrumentId="piano_lh")
            for p in rawPedals
            if (p.endSec - p.startSec) >= 0.04
        ],
        hallProfile=hall.model_dump(),
    )
    beatRes = trackDynamicBeatsAndTempo(y, sr, notes=graph.notes)
    kTonic, kMode, kFifths, _ = detectKeyFromNotes(graph.notes)

    struct = initStruct.model_copy(
        update={
            "globalTempoBpm": beatRes.globalTempoBpm,
            "globalTimeSigNum": beatRes.timeSigNum,
            "globalTimeSigDen": beatRes.timeSigDen,
            "globalKeyTonic": kTonic,
            "globalKeyMode": kMode,
            "globalKeyFifths": kFifths,
            "beatTimesSec": beatRes.beatTimesSec,
            "downbeatBeatIndices": beatRes.downbeatBeatIndices,
            "tempoChanges": beatRes.tempoChanges,
        }
    )
    graph = graph.model_copy(
        update={
            "tempoBpm": beatRes.globalTempoBpm,
            "timeSigNum": beatRes.timeSigNum,
            "timeSigDen": beatRes.timeSigDen,
            "keyFifths": kFifths,
            "keyMode": kMode,
            "beatTimesSec": beatRes.beatTimesSec,
            "downbeatBeatIndices": beatRes.downbeatBeatIndices,
            "tempoChanges": beatRes.tempoChanges,
            "tempoCurves": beatRes.tempoCurves,
        }
    )

    artNotes = applyArticulationFsm(
        graph.notes, tempoBpm=graph.tempoBpm, synthCfg=SynthesisConfig(), store=store, presetName=preset.name
    )
    graph = graph.model_copy(update={"notes": artNotes})
    graph, _ = solveDynamicsAndMixer(
        graph, y, preset, store, cqtCfg=cqtCfg, synthCfg=SynthesisConfig(), dynamicRef="mf@social_lossy_mix"
    )
    graph, _ = runConductorPass(graph, preset, struct, cfg=ConductorConfig())

    # Unit 1F Form Analyzer + 8va/8vb
    formMarkers, octaveShifts = analyzeMusicalForm(graph=graph, preset=preset)
    graph = graph.model_copy(update={"formMarkers": formMarkers, "octaveShifts": octaveShifts})

    # DNA expressions + DP quantizer
    universe = DNAUniverseStore(dnaDb)
    songDna = solveSongDna(
        graph=graph,
        preset=preset,
        universeStore=universe,
        audio=y,
        sampleRate=sr,
        calibrationStore=store,
        dynamicKey="mf@social_lossy_mix",
        cqtCfg=cqtCfg,
        pieceId="winter_wind_unit1f",
    )
    graph, _ = applyDnaConductorReinforcement(graph, preset, songDna)
    graph, _ = quantizeGraphDp(graph, cfg=ConductorConfig())

    outDir = ROOT / "out" / "fase1_ablation" / "unit1f_winter_wind"
    outDir.mkdir(parents=True, exist_ok=True)
    xmlPath = outDir / "winter_wind_unit1f.musicxml"
    msczPath = outDir / "winter_wind_unit1f.mscz"

    exportCandidateGraph(
        graph=graph,
        preset=preset,
        outMusicxml=xmlPath,
        outMscz=msczPath,
        title="Etude Op. 25 No. 11 (Winter Wind) - SaveMyMusic Hybrid",
        exportCfg=ExportConfig(),
    )

    # Audit serialized MusicXML 4.0 thoroughly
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
    octUps = 0
    octStops = 0
    fermatas = 0
    doubleBarlines = []
    finalBarlines = []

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
                    elif ot == "up":
                        octUps += 1
                    elif ot == "stop":
                        octStops += 1
            elif child.tag == "barline":
                bs = child.findtext("bar-style", "")
                if bs == "light-light":
                    doubleBarlines.append(mNum)
                elif bs == "light-heavy":
                    finalBarlines.append(mNum)

        for v, sDiv in vSums.items():
            if sDiv != 96:
                durErrors += 1

    # Export 120-DPI PNG pages via MuseScore 4.7.8 for direct visual inspection!
    mscore = resolveMusescorePath()
    pngStem = outDir / "page.png"
    resPng = subprocess.run(
        [str(mscore), "-r", "120", "-o", str(pngStem), str(msczPath)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    pngPages = sorted(outDir.glob("page-*.png"))
    _require(len(pngPages) >= 5, f"Expected >= 5 rendered PNG pages from MuseScore, got {len(pngPages)} (rc={resPng.returncode})")

    # Hard Unit 1F acceptance gates
    _require(95 <= nMeasures <= 97, f"Expected 95..97 measures, got {nMeasures}")
    _require(durErrors == 0, f"Found {durErrors} voice duration conservation errors!")
    _require(rest32nd == 0, f"Found {rest32nd} 32nd-note rests!")
    _require(sextupletNotes >= 120, f"Expected >= 120 true 6:4 beamed sextuplet notes, got {sextupletNotes}")
    _require(tupletStarts == tupletStops, f"Unbalanced tuplets: starts={tupletStarts}, stops={tupletStops}")
    _require(pedalStarts >= 10 and (pedalStarts + pedalChanges) >= 40, f"Too few pedals: starts={pedalStarts}, changes={pedalChanges}")
    _require(pedalStarts == pedalStops, f"Unbalanced pedal lines: starts={pedalStarts}, stops={pedalStops}")
    _require(octDowns >= 1 and (octDowns + octUps) == octStops, f"Unbalanced 8va/8vb: downs={octDowns}, ups={octUps}, stops={octStops}")
    _require(5 in doubleBarlines, f"Missing Bar 5 Double Barline (light-light): got {doubleBarlines}")
    _require(nMeasures in finalBarlines, f"Missing Final Barline (light-heavy) at bar {nMeasures}: got {finalBarlines}")
    _require(fermatas >= 1, f"Expected >= 1 fermata (Bar 4 hold), got {fermatas}")

    report = {
        "unit": "1F_form_analyzer_and_concert_engraving",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "measures": nMeasures,
        "duration_errors": durErrors,
        "rest_32nd_count": rest32nd,
        "sextuplet_6_4_notes": sextupletNotes,
        "triplet_3_2_notes": tripletNotes,
        "tuplet_starts": tupletStarts,
        "tuplet_stops": tupletStops,
        "pedal_starts": pedalStarts,
        "pedal_changes": pedalChanges,
        "pedal_stops": pedalStops,
        "octave_8va_spans": octDowns,
        "octave_8vb_spans": octUps,
        "octave_stops": octStops,
        "double_barlines": doubleBarlines,
        "final_barlines": finalBarlines,
        "fermatas": fermatas,
        "form_markers": [fm.model_dump() for fm in formMarkers],
        "png_page_count": len(pngPages),
        "png_pages_sample": [str(pngPages[0]), str(pngPages[len(pngPages) // 2]), str(pngPages[-1])],
        "mscz_path": str(msczPath),
        "status": "PASSED",
    }
    repPath = ROOT / "out" / "fase1_ablation" / "unit1f_report.json"
    repPath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    runUnit1f()

