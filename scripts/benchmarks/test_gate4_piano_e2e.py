"""UNIT-ONLY STATIC SNAPSHOT HARNESS (ANTI-GOODHART §3.5 NOTICE).

Reads pre-saved `out/gate1_verification/winter_wind_transkun_raw.json` and writes
`out/gate4_verification/winter_wind_gate4.musicxml` strictly for isolated Gate-4
sub-stage checks. NEVER cite this script as live HEAD E2E proof — run fresh HEAD
inference + `tests/test_live_kissin_truth_gate.py`.
"""
from __future__ import annotations

STATIC_SNAPSHOT_ONLY = True

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.conductor.ConductorPass import runConductorPass
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import ConductorConfig, CQTConfig, SynthesisConfig, loadPreset, resolveMusescorePath
from engine.dna.CorpusBuilder import parseExternalMusicxmlToGraph
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import CandidateNoteGraph
from engine.spectral.NeuralPiano import RawPianoNote, splitPianoHandsDp
from engine.structure import detectKey, detectKeyFromNotes, trackDynamicBeatsAndTempo
from engine.synthesis.ArticulationFSM import applyArticulationFsm
from engine.synthesis.DynamicMixerSolver import solveDynamicsAndMixer
from scripts.benchmarks.test_gate1_neural_piano import evaluateGate1AgainstGt
from scripts.benchmarks.test_gate3_quantizer_engraving import auditMusicxmlEngraving


def main() -> None:
    wwAudioP = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "live_recording.flac"
    wwGtXml = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
    mkAudioP = PROJECT_ROOT / "data" / "blind_benchmarks" / "grieg_mountain_king" / "live_recording.ogg"
    rawCache = PROJECT_ROOT / "out" / "gate1_verification" / "winter_wind_transkun_raw.json"
    outDir = PROJECT_ROOT / "out" / "gate4_verification"
    outDir.mkdir(parents=True, exist_ok=True)

    if not rawCache.exists():
        raise FileNotFoundError(
            f"[UNIT-ONLY STATIC SNAPSHOT] Missing static cache {rawCache}. "
            "For live HEAD proof, run fresh inference + tests/test_live_kissin_truth_gate.py."
        )
    print("[UNIT-ONLY STATIC SNAPSHOT — NOT LIVE HEAD E2E PROOF] Reading", rawCache)
    preset = loadPreset("solo_piano")
    yWw, sr = decodeAudio(wwAudioP, sampleRate=44100)
    payload = json.loads(rawCache.read_text(encoding="utf-8"))
    rawNotes = [RawPianoNote(**item) for item in payload["notes"]]

    # Gate 1
    notes = splitPianoHandsDp(rawNotes)
    # Gate 2
    beatRes = trackDynamicBeatsAndTempo(audio=yWw, sampleRate=sr, notes=notes)
    # Gate 4A: Symbolic Key Signature on BOTH Winter Wind (Gate 1 notes) and Mountain King (GT notes check)
    wwTonic, wwMode, wwFifths, wwConf = detectKeyFromNotes(notes)
    from engine.dna.CorpusBuilder import parseExternalMidiToGraph
    mkGtMid = PROJECT_ROOT / "data" / "blind_benchmarks" / "grieg_mountain_king" / "hidden_ground_truth.mid"
    mkGtGraph = parseExternalMidiToGraph(mkGtMid, loadPreset("full_orchestra"), maxBars=200)
    mkTonic, mkMode, mkFifths, mkConf = detectKeyFromNotes(mkGtGraph.notes if mkGtGraph else [])
    print(f"Winter Wind Symbolic Key : {wwTonic} {wwMode} (fifths={wwFifths}, conf={wwConf:.3f}) [GT: A minor, fifths=0]")
    print(f"Mountain King Symbolic Key: {mkTonic} {mkMode} (fifths={mkFifths}, conf={mkConf:.3f}) [GT: B minor, fifths=2]")

    # Gate 4B: Calibrated Articulation FSM
    artNotes = applyArticulationFsm(
        notes=notes,
        tempoBpm=beatRes.globalTempoBpm,
        synthCfg=SynthesisConfig(),
    )

    graph = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=len(yWw) / float(sr),
        tempoBpm=beatRes.globalTempoBpm,
        timeSigNum=beatRes.timeSigNum,
        timeSigDen=beatRes.timeSigDen,
        keyFifths=wwFifths,
        keyMode=wwMode,
        notes=artNotes,
        beatTimesSec=beatRes.beatTimesSec,
        downbeatBeatIndices=beatRes.downbeatBeatIndices,
        tempoChanges=beatRes.tempoChanges,
        tempoCurves=beatRes.tempoCurves,
    )

    # Gate 4C: Global Phrase-Level Dynamics
    graph, mixerSol = solveDynamicsAndMixer(
        graph=graph,
        audio=yWw,
        preset=preset,
        store=None,
        cqtCfg=CQTConfig(),
        synthCfg=SynthesisConfig(),
    )
    graph, condRep = runConductorPass(graph=graph, preset=preset, cfg=ConductorConfig())

    # Gate 3: Beat-Relative Quantization + Grand Staff MusicXML 4.0 + MuseScore 4.7.8 render
    qGraph, _ = quantizeGraphDp(graph, cfg=ConductorConfig())
    xmlOut = outDir / "winter_wind_gate4.musicxml"
    msczOut = outDir / "winter_wind_gate4.mscz"
    ms4 = resolveMusescorePath()
    exportCandidateGraph(
        graph=qGraph,
        preset=preset,
        outMusicxml=xmlOut,
        outMscz=msczOut,
        title="Chopin Etude Op. 25 No. 11 - Recovered (Gates 1-4)",
        musescorePath=ms4,
    )
    pdfOut = outDir / "winter_wind_gate4.pdf"
    pngOut = outDir / "winter_wind_gate4.png"
    subprocess.run([str(ms4), "-o", str(pdfOut), str(msczOut)], check=True)
    subprocess.run([str(ms4), "-r", "120", "-o", str(pngOut), str(msczOut)], check=True)

    # Audit XML dynamics, articulations, engraving & MIR accuracy
    eng = auditMusicxmlEngraving(xmlOut)
    root = ET.parse(xmlOut).getroot()
    dynsAll = [list(d)[0].tag for d in root.findall(".//direction-type/dynamics") if len(list(d)) > 0]
    wedges = len(root.findall(".//direction-type/wedge[@type='crescendo']")) + len(
        root.findall(".//direction-type/wedge[@type='diminuendo']")
    )
    slurs = len(root.findall(".//notations/slur[@type='start']"))
    stacc = len(root.findall(".//articulations/staccato"))
    accents = len(root.findall(".//articulations/accent"))
    measures = len(root.findall("./part/measure"))
    dynsPerBar = round(len(dynsAll) / max(1, measures), 2)

    # Check Bar 1..4 vs Bar 5 dynamics specifically
    mEls = root.findall("./part/measure")
    barDyns: dict[int, list[str]] = {}
    for idxM, m in enumerate(mEls[:16], start=1):
        ds = [list(d)[0].tag for d in m.findall(".//direction-type/dynamics") if len(list(d)) > 0]
        if ds:
            barDyns[idxM] = ds

    gtGraph = parseExternalMusicxmlToGraph(wwGtXml, preset, maxBars=200)
    recGraph = parseExternalMusicxmlToGraph(xmlOut, preset, maxBars=200)
    if gtGraph is None or recGraph is None:
        raise RuntimeError("Failed to parse GT or Gate 4 MusicXML")
    mir = evaluateGate1AgainstGt(recGraph.notes, gtGraph, audioDurationSec=recGraph.durationSec)

    summary = {
        "winter_wind_key": f"{wwTonic} {wwMode} (fifths={wwFifths})",
        "mountain_king_key": f"{mkTonic} {mkMode} (fifths={mkFifths})",
        "dynamics_count": len(dynsAll),
        "dyns_per_bar": dynsPerBar,
        "first_16_bar_dynamics": barDyns,
        "wedges": wedges,
        "slurs": slurs,
        "staccato": stacc,
        "accents": accents,
        "engraving": eng,
        "exported_mir": mir,
    }
    (outDir / "gate4_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== GATE 4 COMPLETE AUDIT ===")
    print(json.dumps(summary, indent=2))

    # Hard Gate 4 criteria (ZERO assert!)
    failures: list[str] = []
    if (wwTonic, wwMode, wwFifths) != ("A", "minor", 0):
        failures.append(f"Winter Wind key wrong: {wwTonic} {wwMode} (fifths={wwFifths}) != A minor (0)")
    if (mkTonic, mkMode, mkFifths) != ("B", "minor", 2):
        failures.append(f"Mountain King key wrong: {mkTonic} {mkMode} (fifths={mkFifths}) != B minor (2)")
    if dynsPerBar > 1.0:
        failures.append(f"dyns_per_bar={dynsPerBar} > 1.0 (dynamic spam!)")
    if not barDyns.get(1) or barDyns[1][0] not in {"pp", "p", "mp"}:
        failures.append(f"Winter Wind Bar 1 dynamic={barDyns.get(1)} not soft (expected pp/p/mp!)")
    if not any(d in {"mf", "f", "ff"} for mK in (5, 6) for d in barDyns.get(mK, [])):
        failures.append(f"Winter Wind Bar 5 Allegro did not jump to strong dynamic: {barDyns}")
    if stacc > 220:
        failures.append(f"staccato spam: {stacc} > 220")
    if int(eng["measure_duration_errors"]) != 0:
        failures.append(f"measure_duration_errors={eng['measure_duration_errors']} != 0")
    if float(mir["exact_MIDI_frame_F1"]) < 0.75:
        failures.append(f"exported exact_MIDI_frame_F1={mir['exact_MIDI_frame_F1']} < 0.75")

    if failures:
        raise RuntimeError("GATE 4 FAILED: " + "; ".join(failures))
    print("\n[UNIT-ONLY STATIC SNAPSHOT] GATE 4 HARNESS PASSED (NOT LIVE HEAD E2E PROOF).")


if __name__ == "__main__":
    main()
