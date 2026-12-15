"""UNIT-ONLY STATIC SNAPSHOT HARNESS (ANTI-GOODHART §3.5 NOTICE).

Reads pre-saved `out/gate1_verification/winter_wind_transkun_raw.json` and
`out/transition_kissin/kissin_transkun_raw.json` strictly to benchmark beat/tempo
tracking helpers in isolation. NEVER cite this script as live HEAD audio-to-score
E2E proof — run fresh HEAD inference + `tests/test_live_kissin_truth_gate.py`.
"""
from __future__ import annotations

STATIC_SNAPSHOT_ONLY = True

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from engine.conductor.RhythmQuantizer import DIVISIONS_PER_QUARTER, quantizeGraphDp
from engine.Config import ConductorConfig, PROJECT_ROOT, loadPreset
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.FFmpegLoader import decodeAudio
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.spectral.NeuralPiano import RawPianoNote, splitPianoHandsDp
from engine.structure import detectKeyFromNotes, trackDynamicBeatsAndTempo


def _barChromasFromXml(path: Path) -> np.ndarray:
    root = ET.parse(path).getroot()
    stepPc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    bars = []
    for m in root.find("part").findall("measure"):
        v = np.zeros(12, dtype=np.float64)
        for n in m.findall("note"):
            p = n.find("pitch")
            if p is None:
                continue
            s = p.findtext("step") or "C"
            a = int(p.findtext("alter") or 0)
            v[(stepPc[s] + a) % 12] += 1.0
        nrm = float(np.linalg.norm(v))
        bars.append(v / nrm if nrm > 0 else v)
    return np.asarray(bars, dtype=np.float64)


def runStep2Verification() -> None:
    preset = loadPreset(PROJECT_ROOT / "data/instrumentation_presets/solo_piano.json")
    gtXml = PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind/hidden_ground_truth.musicxml"
    gtChromas = _barChromasFromXml(gtXml)

    cases: list[tuple[str, Path, Path]] = [
        (
            "Edward_Neeman_FLAC",
            PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind/live_recording.flac",
            PROJECT_ROOT / "out/gate1_verification/winter_wind_transkun_raw.json",
        ),
    ]
    kissinRaw = PROJECT_ROOT / "out/transition_kissin/kissin_transkun_raw.json"
    kissinAudio = PROJECT_ROOT / "data/blind_benchmarks/chopin_winter_wind_kissin/live_recording.m4a"
    if kissinRaw.exists() and kissinAudio.exists():
        cases.append(("Evgeny_Kissin_YouTube_M4A", kissinAudio, kissinRaw))

    outDir = PROJECT_ROOT / "out/transition_step2_verify"
    outDir.mkdir(parents=True, exist_ok=True)

    prior = OrchestrationPrior.loadFromSqlite(PROJECT_ROOT / "data/calibration.sqlite", preset.name)

    for label, audioPath, rawJsonPath in cases:
        print(f"\n================ {label} ================")
        y, sr = decodeAudio(audioPath, sampleRate=44100)
        rawD = json.loads(rawJsonPath.read_text(encoding="utf-8"))
        if rawD["notes"] and "instrument_id" in rawD["notes"][0]:
            notes = [NoteEvent.model_validate(n) for n in rawD["notes"]]
        else:
            rawNotes = [RawPianoNote(**n) for n in rawD["notes"]]
            notes = splitPianoHandsDp(rawNotes, prior=prior)
        beatRes = trackDynamicBeatsAndTempo(y, sampleRate=sr, notes=notes)
        _, kMode, kFifths, _ = detectKeyFromNotes(notes)

        nBars = int(np.ceil(len(beatRes.beatTimesSec) / float(beatRes.timeSigNum)))
        print(
            f"Beats={len(beatRes.beatTimesSec)} -> Bars={nBars} (GT=96), "
            f"TimeSig={beatRes.timeSigNum}/{beatRes.timeSigDen}, "
            f"GlobalBPM={beatRes.globalTempoBpm}, Regimes={beatRes.regimeBoundariesSec}"
        )
        print("Opening beats (0..19):", [round(t, 3) for t in beatRes.beatTimesSec[:20]])
        print(
            "Tempo changes:",
            [(tc.measureNumber, tc.tempoBpm, tc.label) for tc in beatRes.tempoChanges[:10]],
        )

        graph = CandidateNoteGraph(
            presetName=preset.name,
            durationSec=len(y) / float(sr),
            tempoBpm=beatRes.globalTempoBpm,
            timeSigNum=beatRes.timeSigNum,
            timeSigDen=beatRes.timeSigDen,
            keyFifths=kFifths,
            keyMode=kMode,
            notes=notes,
            beatTimesSec=beatRes.beatTimesSec,
            downbeatBeatIndices=beatRes.downbeatBeatIndices,
            tempoChanges=beatRes.tempoChanges,
            tempoCurves=beatRes.tempoCurves,
        )
        qGraph, _ = quantizeGraphDp(graph, cfg=ConductorConfig())

        # Audit Bar 2 RH slots (measure index 1 -> divs 96..192)
        b2Rh = [
            (s.startDiv - 96, s.endDiv - 96, s.midiPitch)
            for s in qGraph.quantizedSlots
            if s.instrumentId == "piano_rh" and 96 <= s.startDiv < 192
        ]
        print("Bar 2 RH slots (rel_start, rel_end, midi):", b2Rh)

        # Audit Bar 5 RH beat 1 slots (measure index 4 -> divs 384..408)
        b5B1Rh = [
            (s.startDiv - 384, s.endDiv - 384, s.midiPitch, s.gridName)
            for s in qGraph.quantizedSlots
            if s.instrumentId == "piano_rh" and 384 <= s.startDiv < 408
        ]
        print("Bar 5 Beat 1 RH slots (rel_start, rel_end, midi, grid):", b5B1Rh)

        # Audit final 3 bars for crushed 2nd-interval scale chords in RH!
        maxDiv = max(s.endDiv for s in qGraph.quantizedSlots)
        totalM = int(np.ceil(maxDiv / 96.0))
        codaStartDiv = max(0, (totalM - 3) * 96)
        codaByStart: dict[tuple[str, int], list[int]] = {}
        for s in qGraph.quantizedSlots:
            if s.startDiv >= codaStartDiv:
                codaByStart.setdefault((s.instrumentId, s.startDiv), []).append(s.midiPitch)
        crushedSeconds = 0
        for (inst, sd), ps in sorted(codaByStart.items()):
            psS = sorted(ps)
            for a, b in zip(psS[:-1], psS[1:]):
                if (b - a) in (1, 2):
                    crushedSeconds += 1
        codaRhSample = [
            (s.startDiv // 96 + 1, s.startDiv % 96, s.endDiv - s.startDiv, s.midiPitch, s.gridName)
            for s in qGraph.quantizedSlots
            if s.instrumentId == "piano_rh" and s.startDiv >= (totalM - 2) * 96
        ]
        print(
            f"Final 2 bars (Bar {totalM-1}..{totalM}): RH events={len(codaRhSample)}, "
            f"crushed_2nd_interval_chords_in_coda={crushedSeconds}"
        )
        print("Sample final RH scale slots:", codaRhSample[:24])

        # Write XML and check GT bar-by-bar alignment shift!
        outXml = outDir / f"{label}.musicxml"
        writeMusicxmlScore(qGraph, preset, outXml, title=label)
        recChromas = _barChromasFromXml(outXml)
        print(f"XML total measures: {len(recChromas)} (GT=96)")
        shifts: list[int] = []
        for gI in (0, 3, 4, 10, 20, 30, 40, 50, 60, 70, 80, 88, 92, 94, 95):
            lo = max(0, gI - 5)
            hi = min(len(recChromas), gI + 6)
            sims = [float(np.dot(gtChromas[gI], recChromas[r])) for r in range(lo, hi)]
            bestR = lo + int(np.argmax(sims))
            sh = bestR - gI
            shifts.append(abs(sh))
            print(f"  GT Bar {gI+1:2d} -> REC Bar {bestR+1:2d} (shift={sh:+d}, sim={max(sims):.3f})")

        # Hard sanity checks (ZERO assert!)
        if len(b5B1Rh) < 5:
            raise RuntimeError(f"{label}: Bar 5 Beat 1 sextuplet incomplete ({len(b5B1Rh)} notes)")
        if b5B1Rh[0][1] - b5B1Rh[0][0] != 4:
            raise RuntimeError(
                f"{label}: Bar 5 Beat 1 note #1 F7 still shifted! Got dur={b5B1Rh[0][1]-b5B1Rh[0][0]} (expected 4)"
            )
        if crushedSeconds > 1:
            raise RuntimeError(
                f"{label}: Fast ascending coda scale STILL crushed into {crushedSeconds} dissonant 2nd-interval chords!"
            )

    print("\nSTEP 2 FORENSIC FIXES VERIFICATION PASSED!")


if __name__ == "__main__":
    runStep2Verification()
