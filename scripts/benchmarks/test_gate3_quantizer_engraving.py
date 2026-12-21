"""UNIT-ONLY STATIC SNAPSHOT HARNESS (ANTI-GOODHART §3.5 NOTICE).

Reads pre-saved `out/gate1_verification/winter_wind_transkun_raw.json` strictly to
benchmark quantizer/engraving helpers in isolation. NEVER cite this script as live
HEAD audio-to-score E2E proof — run fresh HEAD inference + `tests/test_live_kissin_truth_gate.py`.
"""
from __future__ import annotations

STATIC_SNAPSHOT_ONLY = True

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.calibration.DeTailStore import assignDuplicateTailVoices
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import ConductorConfig, loadPreset, resolveMusescorePath
from engine.dna.CorpusBuilder import parseExternalMusicxmlToGraph
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import CandidateNoteGraph
from engine.spectral.NeuralPiano import RawPianoNote, splitPianoHandsDp
from engine.structure.BeatTracker import trackDynamicBeatsAndTempo
from scripts.benchmarks.test_gate1_neural_piano import evaluateGate1AgainstGt


def auditMusicxmlEngraving(xmlPath: Path) -> dict[str, object]:
    root = ET.parse(xmlPath).getroot()
    parts = root.findall("part")
    measures = parts[0].findall("measure") if parts else []
    noteEls = [n for n in root.findall(".//note") if n.find("rest") is None]
    restEls = [n for n in root.findall(".//note") if n.find("rest") is not None]
    types = Counter((n.find("type").text if n.find("type") is not None else "measure_rest") for n in noteEls)
    restTypes = Counter((n.find("type").text if n.find("type") is not None else "measure_rest") for n in restEls)
    dots = sum(len(n.findall("dot")) for n in noteEls + restEls)
    chords = sum(1 for n in noteEls if n.find("chord") is not None)
    tuplets = sum(1 for n in noteEls if n.find("time-modification") is not None)
    voices = Counter((n.find("voice").text if n.find("voice") is not None else "1") for n in noteEls)
    staves = len(root.findall(".//attributes/clef"))
    nStaves = max(1, staves)

    # Strict MusicXML measure duration conservation check per (part, measure, voice)
    durationErrors = 0
    for part in parts:
        div = 24
        beats = 4
        btype = 4
        for m in part.findall("measure"):
            dEl = m.find("./attributes/divisions")
            if dEl is not None and dEl.text:
                div = int(dEl.text)
            bEl = m.find("./attributes/time/beats")
            btEl = m.find("./attributes/time/beat-type")
            if bEl is not None and btEl is not None and bEl.text and btEl.text:
                beats = int(bEl.text)
                btype = int(btEl.text)
            expectedMDivs = int(round(beats * (4.0 / btype) * div))
            vSums: dict[str, int] = {}
            for child in m:
                if child.tag == "note" and child.find("chord") is None:
                    v = child.find("voice").text if child.find("voice") is not None else "1"
                    dur = int(child.find("duration").text) if child.find("duration") is not None else 0
                    vSums[v] = vSums.get(v, 0) + dur
            for v, sVal in vSums.items():
                if sVal != expectedMDivs:
                    durationErrors += 1

    return {
        "parts": len(parts),
        "staves": nStaves,
        "measures": len(measures),
        "notes": len(noteEls),
        "chord_notes": chords,
        "tuplets": tuplets,
        "rests": len(restEls),
        "rests_per_measure_per_staff": round(len(restEls) / max(1, len(measures) * nStaves), 2),
        "note_types": dict(types.most_common(8)),
        "rest_types": dict(restTypes.most_common(8)),
        "dotted_tokens": dots,
        "voices": dict(voices),
        "measure_duration_errors": durationErrors,
    }


def main() -> None:
    audioPath = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "live_recording.flac"
    gtXmlPath = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
    rawCache = PROJECT_ROOT / "out" / "gate1_verification" / "winter_wind_transkun_raw.json"
    outDir = PROJECT_ROOT / "out" / "gate3_verification"
    outDir.mkdir(parents=True, exist_ok=True)

    if not rawCache.exists():
        raise FileNotFoundError(
            f"[UNIT-ONLY STATIC SNAPSHOT] Missing static cache {rawCache}. "
            "For live HEAD proof, run fresh inference + tests/test_live_kissin_truth_gate.py."
        )
    print("[UNIT-ONLY STATIC SNAPSHOT — NOT LIVE HEAD E2E PROOF] Reading", rawCache)
    preset = loadPreset("solo_piano")
    y, sr = decodeAudio(audioPath, sampleRate=44100)
    payload = json.loads(rawCache.read_text(encoding="utf-8"))
    rawNotes = [RawPianoNote(**item) for item in payload["notes"]]

    # Gate 1: Neural hand split
    notes = splitPianoHandsDp(rawNotes)
    # Gate 2: Dynamic beat & multi-tempo map
    beatRes = trackDynamicBeatsAndTempo(audio=y, sampleRate=sr, notes=notes)
    # Gate 3: Chord-preserving voices (neutralize per-note dynamics to 'mf' during pure Gate 3 test)
    voicedNotes = assignDuplicateTailVoices(notes)
    cleanNotes = [n.model_copy(update={"dynamic": "mf", "articulation": "none"}) for n in voicedNotes]

    graph = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=len(y) / float(sr),
        tempoBpm=beatRes.globalTempoBpm,
        timeSigNum=beatRes.timeSigNum,
        timeSigDen=beatRes.timeSigDen,
        keyFifths=0,
        keyMode="minor",
        notes=cleanNotes,
        beatTimesSec=beatRes.beatTimesSec,
        downbeatBeatIndices=beatRes.downbeatBeatIndices,
        tempoChanges=beatRes.tempoChanges,
        tempoCurves=beatRes.tempoCurves,
    )

    # Gate 3: Beat-relative DP quantization + Grand Staff MusicXML 4.0 export
    qGraph, _ = quantizeGraphDp(graph, cfg=ConductorConfig())
    xmlOut = outDir / "winter_wind_gate3.musicxml"
    msczOut = outDir / "winter_wind_gate3.mscz"
    ms4 = resolveMusescorePath()
    exportCandidateGraph(
        graph=qGraph,
        preset=preset,
        outMusicxml=xmlOut,
        outMscz=msczOut,
        title="Chopin Etude Op. 25 No. 11 - Gate 3 Verification",
        musescorePath=ms4,
    )

    # Render PDF and 120-DPI PNG via MuseScore 4.7.8 for direct visual inspection!
    pdfOut = outDir / "winter_wind_gate3.pdf"
    pngOut = outDir / "winter_wind_gate3.png"
    subprocess.run([str(ms4), "-o", str(pdfOut), str(msczOut)], check=True)
    subprocess.run([str(ms4), "-r", "120", "-o", str(pngOut), str(msczOut)], check=True)

    gtStats = auditMusicxmlEngraving(gtXmlPath)
    g3Stats = auditMusicxmlEngraving(xmlOut)

    # Re-parse exported MusicXML and verify musical pitch/onset fidelity wasn't damaged by quantization!
    gtGraph = parseExternalMusicxmlToGraph(gtXmlPath, preset, maxBars=200)
    recGraph = parseExternalMusicxmlToGraph(xmlOut, preset, maxBars=200)
    if gtGraph is None or recGraph is None:
        raise RuntimeError("Failed to parse GT or Gate 3 MusicXML")
    mirMetrics = evaluateGate1AgainstGt(recGraph.notes, gtGraph, audioDurationSec=recGraph.durationSec)

    report = {"gt_engraving": gtStats, "gate3_engraving": g3Stats, "gate3_exported_mir": mirMetrics}
    (outDir / "gate3_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== GATE 3 ENGRAVING AUDIT (WINTER WIND) ===")
    print("GT    :", json.dumps(gtStats))
    print("GATE 3:", json.dumps(g3Stats))
    print("GATE 3 EXPORTED XML MIR:", json.dumps(mirMetrics, indent=2))

    # Hard Gate 3 criteria (zero assert!)
    failures: list[str] = []
    if int(g3Stats["measure_duration_errors"]) != 0:
        failures.append(f"measure_duration_errors={g3Stats['measure_duration_errors']} != 0")
    if float(g3Stats["rests_per_measure_per_staff"]) > 1.8:
        failures.append(f"rests_per_measure_per_staff={g3Stats['rests_per_measure_per_staff']} > 1.8")
    r32 = int(g3Stats["rest_types"].get("32nd", 0))  # type: ignore[union-attr]
    n32 = int(g3Stats["note_types"].get("32nd", 0))  # type: ignore[union-attr]
    if r32 > 15:
        failures.append(f"32nd_rests={r32} > 15")
    if n32 > 30:
        failures.append(f"32nd_notes={n32} > 30")
    if float(mirMetrics["exact_MIDI_frame_F1"]) < 0.70:
        failures.append(f"exported exact_MIDI_frame_F1={mirMetrics['exact_MIDI_frame_F1']} < 0.70")
    if not (outDir / "winter_wind_gate3-1.png").exists():
        failures.append("MuseScore 4.7.8 Page-1 PNG was not rendered!")

    if failures:
        raise RuntimeError("GATE 3 FAILED: " + "; ".join(failures))
    print("\n[UNIT-ONLY STATIC SNAPSHOT] GATE 3 HARNESS PASSED (NOT LIVE HEAD E2E PROOF).")


if __name__ == "__main__":
    main()
