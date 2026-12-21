from __future__ import annotations

import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import pretty_midi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.conductor.ConductorPass import runConductorPass
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import ConductorConfig, CQTConfig, SynthesisConfig, loadPreset, resolveMusescorePath
from engine.dna.CorpusBuilder import parseExternalMusicxmlToGraph
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.spectral.NeuralOrchestra import (
    RawMT3Note,
    mapYourmt3ToOrchestraPreset,
    transcribeOrchestraRawYourmt3,
)
from engine.structure import detectKeyFromNotes, trackDynamicBeatsAndTempo
from engine.synthesis.ArticulationFSM import applyArticulationFsm
from engine.synthesis.DynamicMixerSolver import solveDynamicsAndMixer
from scripts.benchmarks.test_gate3_quantizer_engraving import auditMusicxmlEngraving


def evaluateOrchestraAgainstUnalignedGtAndAudio(
    exportedNotes: list[NoteEvent],
    rawNotes: list[NoteEvent],
    gtMidPath: Path,
    audio: np.ndarray,
    sampleRate: int,
) -> dict[str, object]:
    """
    Evaluate an orchestral transcription against:
      1. Unfolded (non-horn-clamped) reference GT MIDI (DTW-aligned chroma F1 + pitch-class distribution)
         — necessary because live concert recordings have independent tempo/rubato curves vs reference MIDI.
      2. Direct frame-level acoustic CQT chroma cosine against the SAME live recording audio (zero tempo lag).
      3. Ordered subsequence check for Grieg's iconic 7-note B-minor opening motif (B-C#-D-E-F#-D-F#).
    """
    pm = pretty_midi.PrettyMIDI(str(gtMidPath))
    gtTuples = [(float(n.start), float(n.end), int(n.pitch)) for ins in pm.instruments for n in ins.notes]
    gtDur = max(1.0, float(pm.get_end_time()))
    recDur = max(1.0, max((n.offsetSec for n in exportedNotes), default=1.0))

    # 1. Global pitch-class distribution cosine (unfolded GT vs exported MusicXML)
    gtPc = np.zeros(12, dtype=np.float64)
    for t0, t1, p in gtTuples:
        gtPc[p % 12] += max(0.05, t1 - t0)
    recPc = np.zeros(12, dtype=np.float64)
    for n in exportedNotes:
        recPc[n.midiPitch % 12] += max(0.05, n.durationSec)
    pcCos = float(
        np.dot(gtPc, recPc) / max(1e-9, float(np.linalg.norm(gtPc) * np.linalg.norm(recPc)))
    )

    # 2. DTW-aligned chroma frame F1 (50 ms frames) between exported MusicXML and unfolded GT MIDI
    hop = 0.05
    tGt = int(np.ceil(gtDur / hop)) + 1
    tRec = int(np.ceil(recDur / hop)) + 1
    gtCh = np.zeros((12, tGt), dtype=np.float32)
    for t0, t1, p in gtTuples:
        i0 = max(0, min(tGt - 1, int(round(t0 / hop))))
        i1 = max(i0 + 1, min(tGt, int(round(t1 / hop))))
        gtCh[p % 12, i0:i1] = 1.0
    recCh = np.zeros((12, tRec), dtype=np.float32)
    for n in exportedNotes:
        i0 = max(0, min(tRec - 1, int(round(n.onsetSec / hop))))
        i1 = max(i0 + 1, min(tRec, int(round(n.offsetSec / hop))))
        recCh[n.midiPitch % 12, i0:i1] = 1.0

    _, wp = librosa.sequence.dtw(X=recCh + 1e-4, Y=gtCh + 1e-4, metric="cosine")
    wp = wp[::-1]
    rW = recCh[:, wp[:, 0]] > 0.5
    gW = gtCh[:, wp[:, 1]] > 0.5
    tp = float(np.sum(rW & gW))
    fp = float(np.sum(rW & (~gW)))
    fn = float(np.sum((~rW) & gW))
    dtwP = tp / max(1.0, tp + fp)
    dtwR = tp / max(1.0, tp + fn)
    dtwF1 = 2.0 * dtwP * dtwR / max(1e-9, dtwP + dtwR)

    # 3. Direct frame-by-frame acoustic chroma cosine (raw timeline vs live recording CQT — zero drift!)
    hopSamples = int(round(0.05 * sampleRate))
    cAud = librosa.feature.chroma_cqt(
        y=audio.astype(np.float32, copy=False),
        sr=sampleRate,
        hop_length=hopSamples,
    )
    nF = cAud.shape[1]
    cRaw = np.zeros_like(cAud)
    for n in rawNotes:
        i0 = max(0, min(nF - 1, int(round(n.onsetSec / 0.05))))
        i1 = max(i0 + 1, min(nF, int(round(n.offsetSec / 0.05))))
        cRaw[n.midiPitch % 12, i0:i1] += max(0.2, n.velocity / 127.0)
    rawNorm = np.linalg.norm(cRaw, axis=0)
    audNorm = np.linalg.norm(cAud, axis=0)
    active = (rawNorm > 1e-5) & (audNorm > 1e-5)
    directAudioCos = (
        float(np.mean(np.sum(cAud[:, active] * cRaw[:, active], axis=0) / (audNorm[active] * rawNorm[active])))
        if np.any(active)
        else 0.0
    )

    # 4. Opening iconic theme subsequence check (B, C#, D, E, F#, D, F# = [11, 1, 2, 4, 6, 2, 6])
    openingLow = sorted(
        [n for n in exportedNotes if n.onsetSec < 12.0 and n.instrumentId in ("cello", "contrabass", "bassoon")],
        key=lambda n: (n.onsetSec, n.midiPitch),
    )
    targetMotif = [11, 1, 2, 4, 6, 2, 6]
    mIdx = 0
    for n in openingLow:
        if mIdx < len(targetMotif) and (n.midiPitch % 12) == targetMotif[mIdx]:
            mIdx += 1
    motifMatched = mIdx == len(targetMotif)

    return {
        "gt_note_count": len(gtTuples),
        "exported_note_count": len(exportedNotes),
        "pitch_class_cosine_unfolded_gt": round(pcCos, 4),
        "dtw_chroma_F1": round(dtwF1, 4),
        "dtw_chroma_P": round(dtwP, 4),
        "dtw_chroma_R": round(dtwR, 4),
        "direct_audio_chroma_cosine": round(directAudioCos, 4),
        "opening_b_minor_motif_7of7": motifMatched,
    }


def runGate5Verification(useCache: bool = False) -> dict[str, object]:
    audioPath = PROJECT_ROOT / "data" / "blind_benchmarks" / "grieg_mountain_king" / "live_recording.ogg"
    gtMidPath = PROJECT_ROOT / "data" / "blind_benchmarks" / "grieg_mountain_king" / "hidden_ground_truth.mid"
    outDir = PROJECT_ROOT / "out" / "gate5_verification"
    outDir.mkdir(parents=True, exist_ok=True)
    rawCache = outDir / "mountain_king_yourmt3_raw.json"

    preset = loadPreset("full_orchestra")
    y, sr = decodeAudio(audioPath, sampleRate=44100)
    durSec = len(y) / float(sr)

    t0 = time.perf_counter()
    if useCache and rawCache.exists():
        payload = json.loads(rawCache.read_text(encoding="utf-8"))
        rawNotes = [RawMT3Note(**item) for item in payload["notes"]]
        infSec = 0.0
    else:
        rawNotes = transcribeOrchestraRawYourmt3(y, sampleRate=sr)
        infSec = time.perf_counter() - t0
        rawCache.write_text(
            json.dumps(
                {
                    "audio_duration_sec": round(durSec, 4),
                    "inference_sec": round(infSec, 2),
                    "notes": [
                        {
                            "gm_program": n.gmProgram,
                            "is_drum": n.isDrum,
                            "midi_pitch": n.midiPitch,
                            "onset_sec": n.onsetSec,
                            "offset_sec": n.offsetSec,
                            "velocity": n.velocity,
                        }
                        for n in rawNotes
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Map multi-track YourMT3+ GM output into 13-instrument full_orchestra preset
    notes = mapYourmt3ToOrchestraPreset(rawNotes, preset)

    # Gate 2: Dynamic beat & continuous accelerando tracking (105 -> 188 BPM)
    beatRes = trackDynamicBeatsAndTempo(audio=y, sampleRate=sr, notes=None)

    # Gate 4A: Symbolic Key Signature Detection (immune to acoustic 3rd-harmonic overtone shift!)
    kTonic, kMode, kFifths, kConf = detectKeyFromNotes(notes)
    print(f"Mountain King Gate 5 Symbolic Key: {kTonic} {kMode} (fifths={kFifths}, conf={kConf:.3f}) [GT: B minor]")

    # Gate 4B: Calibrated Articulations & Voice Splitting
    artNotes = applyArticulationFsm(
        notes=notes,
        tempoBpm=beatRes.globalTempoBpm,
        synthCfg=SynthesisConfig(),
    )

    counts = {i.id: 0 for i in preset.instruments}
    for n in artNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1

    graph = CandidateNoteGraph(
        presetName=preset.name,
        durationSec=durSec,
        tempoBpm=beatRes.globalTempoBpm,
        timeSigNum=beatRes.timeSigNum,
        timeSigDen=beatRes.timeSigDen,
        keyFifths=kFifths,
        keyMode=kMode,
        notes=artNotes,
        notesPerInstrument=counts,
        beatTimesSec=beatRes.beatTimesSec,
        downbeatBeatIndices=beatRes.downbeatBeatIndices,
        tempoChanges=beatRes.tempoChanges,
        tempoCurves=beatRes.tempoCurves,
    )

    # Gate 4C: Global Phrase-Level Dynamics (preserves pp intro -> ff climax!)
    graph, _ = solveDynamicsAndMixer(
        graph=graph,
        audio=y,
        preset=preset,
        store=None,
        cqtCfg=CQTConfig(),
        synthCfg=SynthesisConfig(),
    )
    graph, _ = runConductorPass(graph=graph, preset=preset, cfg=ConductorConfig())

    # Gate 3: Beat-relative DP quantization + Clean Multi-Part MusicXML 4.0 + MuseScore 4.7.8 render
    qGraph, _ = quantizeGraphDp(graph, cfg=ConductorConfig())
    xmlOut = outDir / "mountain_king_gate5.musicxml"
    msczOut = outDir / "mountain_king_gate5.mscz"
    ms4 = resolveMusescorePath()
    exportCandidateGraph(
        graph=qGraph,
        preset=preset,
        outMusicxml=xmlOut,
        outMscz=msczOut,
        title="In the Hall of the Mountain King",
        musescorePath=ms4,
    )
    pdfOut = outDir / "mountain_king_gate5.pdf"
    pngOut = outDir / "mountain_king_gate5.png"
    subprocess.run([str(ms4), "-o", str(pdfOut), str(msczOut)], check=True)
    subprocess.run([str(ms4), "-r", "120", "-o", str(pngOut), str(msczOut)], check=True)

    # Audit engraving, quiet intro cleanliness, climax richness, and unfolded MIR accuracy
    eng = auditMusicxmlEngraving(xmlOut)
    introNotes = [n for n in graph.notes if n.onsetSec < 22.0]
    climaxNotes = [n for n in graph.notes if n.onsetSec > 105.0]
    introInsts = dict(Counter(n.instrumentId for n in introNotes))
    introDyns = dict(Counter(n.dynamic for n in introNotes))
    climaxInsts = dict(Counter(n.instrumentId for n in climaxNotes))
    climaxDyns = dict(Counter(n.dynamic for n in climaxNotes))

    recGraph = parseExternalMusicxmlToGraph(xmlOut, preset, maxBars=250)
    if recGraph is None:
        raise RuntimeError("Failed parsing Gate 5 Mountain King MusicXML")

    mir = evaluateOrchestraAgainstUnalignedGtAndAudio(
        exportedNotes=recGraph.notes,
        rawNotes=graph.notes,
        gtMidPath=gtMidPath,
        audio=y,
        sampleRate=sr,
    )
    root = ET.parse(xmlOut).getroot()
    dynsAll = root.findall(".//direction-type/dynamics")
    nBars = len(root.findall("./part[1]/measure"))
    specFam = {i.id: i.family for i in preset.instruments}
    climaxFamilies = sorted({specFam[iId] for iId in climaxInsts if iId in specFam})

    summary = {
        "inference_sec": round(infSec, 2),
        "raw_yourmt3_notes": len(rawNotes),
        "routed_notes": len(graph.notes),
        "key": f"{kTonic} {kMode} (fifths={kFifths})",
        "meter": f"{beatRes.timeSigNum}/{beatRes.timeSigDen}",
        "tempo_changes": [(tc.measureNumber, tc.tempoBpm) for tc in beatRes.tempoChanges],
        "notes_per_instrument": {k: v for k, v in counts.items() if v > 0},
        "intro_under_22s_instruments": introInsts,
        "intro_under_22s_dynamics": introDyns,
        "climax_over_105s_instruments": climaxInsts,
        "climax_over_105s_families": climaxFamilies,
        "climax_over_105s_dynamics": climaxDyns,
        "total_dynamics": len(dynsAll),
        "dyns_per_bar_total": round(len(dynsAll) / max(1, nBars), 2),
        "engraving": eng,
        "exported_mir": mir,
    }
    (outDir / "gate5_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== GATE 5 ISOLATED VERIFICATION (GRIEG MOUNTAIN KING LIVE 154.1s) ===")
    print(json.dumps(summary, indent=2))

    # Hard objective Gate 5 criteria (ZERO assert!)
    failures: list[str] = []
    if (kTonic, kMode, kFifths) != ("B", "minor", 2):
        failures.append(f"Mountain King key={kTonic} {kMode} (fifths={kFifths}) != B minor (2)")
    bar1Bpm = beatRes.tempoChanges[0].tempoBpm if beatRes.tempoChanges else 0.0
    maxBpm = max((tc.tempoBpm for tc in beatRes.tempoChanges), default=0.0)
    if not (90.0 <= bar1Bpm <= 122.0):
        failures.append(f"Bar 1 opening tempo={bar1Bpm} outside [90..122] BPM")
    if maxBpm < 165.0:
        failures.append(f"Climax tempo={maxBpm} < 165 BPM (failed accelerando tracking)")
    if int(eng["measure_duration_errors"]) != 0:
        failures.append(f"measure_duration_errors={eng['measure_duration_errors']} != 0")
    restTypes = eng.get("rest_types", {})
    n32Rests = int(restTypes.get("32nd", 0)) if isinstance(restTypes, dict) else 0
    if n32Rests != 0:
        failures.append(f"32nd_rests={n32Rests} != 0")
    if float(eng["rests_per_measure_per_staff"]) > 1.6:
        failures.append(f"rests_per_measure_per_staff={eng['rests_per_measure_per_staff']} > 1.6")
    # Quiet intro MUST be soft (pp/p/mp), NOT f/ff!
    loudIntro = introDyns.get("f", 0) + introDyns.get("ff", 0)
    if loudIntro > 0:
        failures.append(f"Quiet intro (<22s) had loud dynamics f/ff: {introDyns}")
    # Quiet intro MUST NOT have Tuba/Timpani/Trombone bleed explosion!
    bleedIntro = introInsts.get("tuba", 0) + introInsts.get("timpani", 0) + introInsts.get("trombone", 0)
    if bleedIntro > 4:
        failures.append(f"Quiet intro (<22s) had heavy brass/timpani bleed: {introInsts}")
    # Loud climax MUST recruit all 4 orchestral families (strings + woodwinds + brass + percussion)
    if len(climaxFamilies) < 4:
        failures.append(f"Climax (>105s) missing orchestral families: {climaxFamilies}")
    if not mir["opening_b_minor_motif_7of7"]:
        failures.append("Opening Bars 3-5 missed iconic 7-note B-minor motif (B-C#-D-E-F#-D-F#)")
    if float(mir["pitch_class_cosine_unfolded_gt"]) < 0.90:
        failures.append(f"pitch_class_cosine={mir['pitch_class_cosine_unfolded_gt']} < 0.90")
    if float(mir["dtw_chroma_F1"]) < 0.55:
        failures.append(f"dtw_chroma_F1={mir['dtw_chroma_F1']} < 0.55")
    if float(mir["direct_audio_chroma_cosine"]) < 0.50:
        failures.append(f"direct_audio_chroma_cosine={mir['direct_audio_chroma_cosine']} < 0.50")
    if not (outDir / "mountain_king_gate5-1.png").exists():
        failures.append("MuseScore 4.7.8 Page-1 PNG was not rendered!")

    if failures:
        raise RuntimeError("GATE 5 FAILED: " + "; ".join(failures))
    print("\nGATE 5 PASSED ALL HARD CRITERIA! Inspect Page 1 & Climax PNGs now!")
    return summary


if __name__ == "__main__":
    runGate5Verification(useCache="--cached" in sys.argv)
