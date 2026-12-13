from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import mir_eval
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import NoteEvent
from engine.spectral.NeuralPiano import RawPianoNote, splitPianoHandsDp, transcribePianoRawTranskun
from engine.structure.BeatTracker import trackDynamicBeatsAndTempo


def _verifyWinterWindGate2() -> dict[str, object]:
    audioPath = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "live_recording.flac"
    y, sr = decodeAudio(audioPath, sampleRate=44100)
    rawCache = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / ".transkun_raw_cache.json"
    if rawCache.exists():
        payload = json.loads(rawCache.read_text(encoding="utf-8"))
        rawNotes = [RawPianoNote(**item) for item in payload["notes"]]
    else:
        rawNotes, _ = transcribePianoRawTranskun(y, sampleRate=sr)
        rawCache.write_text(
            json.dumps({"notes": [n.__dict__ for n in rawNotes]}),
            encoding="utf-8",
        )
    notes = splitPianoHandsDp(rawNotes)

    res = trackDynamicBeatsAndTempo(audio=y, sampleRate=sr, notes=notes)

    nMeasures = len(res.beatTimesSec) // max(1, res.timeSigNum)
    print("\n=== GATE 2: CHOPIN WINTER WIND LIVE (226.2s) ===")
    print(f"Meter: {res.timeSigNum}/{res.timeSigDen}, Beats: {len(res.beatTimesSec)}, Measures: {nMeasures} (GT=96)")
    print(f"Global median BPM: {res.globalTempoBpm}")
    print(f"Regime boundaries (sec): {res.regimeBoundariesSec}")
    print("First 24 beats (sec):", [round(b, 2) for b in res.beatTimesSec[:24]])
    print("Tempo changes:")
    for tc in res.tempoChanges[:12]:
        print(f"  Bar {tc.measureNumber:3d} (t={tc.timeSec:6.2f}s): {tc.tempoBpm:5.1f} BPM  {tc.label}")

    # Check Bar 1-4 Lento BPM vs Bar 5+ Allegro BPM
    initBpm = res.tempoChanges[0].tempoBpm if res.tempoChanges else res.globalTempoBpm
    allegroBpms = [tc.tempoBpm for tc in res.tempoChanges if tc.timeSec >= 16.0 and tc.timeSec <= 45.0]
    allegroBpm = allegroBpms[0] if allegroBpms else res.globalTempoBpm

    return {
        "meter": f"{res.timeSigNum}/{res.timeSigDen}",
        "total_beats": len(res.beatTimesSec),
        "total_measures": nMeasures,
        "gt_measures": 96,
        "init_lento_bpm": initBpm,
        "allegro_bpm": allegroBpm,
        "regime_boundaries_sec": res.regimeBoundariesSec,
        "tempo_change_count": len(res.tempoChanges),
    }


def _verifyMountainKingGate2() -> dict[str, object]:
    audioPath = PROJECT_ROOT / "data" / "blind_benchmarks" / "grieg_mountain_king" / "live_recording.ogg"
    y, sr = decodeAudio(audioPath, sampleRate=44100)
    res = trackDynamicBeatsAndTempo(audio=y, sampleRate=sr, notes=None)

    bts = np.asarray(res.beatTimesSec, dtype=np.float64)
    dts = np.diff(bts)
    earlyMask = (bts[:-1] >= 10.0) & (bts[:-1] <= 40.0)
    lateMask = (bts[:-1] >= 110.0) & (bts[:-1] <= 145.0)
    earlyBpm = float(60.0 / np.median(dts[earlyMask])) if np.any(earlyMask) else res.globalTempoBpm
    lateBpm = float(60.0 / np.median(dts[lateMask])) if np.any(lateMask) else res.globalTempoBpm

    print("\n=== GATE 2: GRIEG MOUNTAIN KING LIVE ORCHESTRA (154.1s) ===")
    print(f"Meter: {res.timeSigNum}/{res.timeSigDen}, Beats: {len(res.beatTimesSec)}, Measures: {len(res.beatTimesSec)//res.timeSigNum}")
    print(f"Early BPM (10-40s): {earlyBpm:.1f}, Late BPM (110-145s): {lateBpm:.1f}, Ratio: {lateBpm/max(1.0, earlyBpm):.2f}x")
    print("Tempo changes:")
    for tc in res.tempoChanges[:12]:
        print(f"  Bar {tc.measureNumber:3d} (t={tc.timeSec:6.2f}s): {tc.tempoBpm:5.1f} BPM  {tc.label}")
    print("Tempo curves:", [(c.label, round(c.startSec, 1), round(c.endSec, 1), c.startBpm, c.endBpm) for c in res.tempoCurves[:6]])

    return {
        "meter": f"{res.timeSigNum}/{res.timeSigDen}",
        "total_beats": len(res.beatTimesSec),
        "early_bpm": round(earlyBpm, 1),
        "late_bpm": round(lateBpm, 1),
        "accel_ratio": round(lateBpm / max(1.0, earlyBpm), 3),
        "tempo_change_count": len(res.tempoChanges),
        "tempo_curve_count": len(res.tempoCurves),
    }


def _verifyAsapHumanBeatsGate2() -> dict[str, object]:
    """
    Validate Gate 2 symbolic+tempo tracker directly against REAL ASAP human-annotated
    performances (`midi_performance` + `*_annotations.txt`) using `mir_eval.beat`!
    """
    import pretty_midi

    asapRaw = "https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master"
    testCases = [
        ("bach_bwv_846_perf", "Bach/Prelude/bwv_846/Shi05M.mid", "Bach/Prelude/bwv_846/Shi05M_annotations.txt"),
        ("mozart_k332_2_perf", "Mozart/Piano_Sonatas/12-2/MunA04.mid", "Mozart/Piano_Sonatas/12-2/MunA04_annotations.txt"),
        ("chopin_scherzo_20_perf", "Chopin/Scherzos/20/Kurz04M.mid", "Chopin/Scherzos/20/Kurz04M_annotations.txt"),
    ]
    cacheDir = PROJECT_ROOT / "out" / "gate2_verification" / "asap_beats"
    cacheDir.mkdir(parents=True, exist_ok=True)

    results = {}
    with httpx.Client(timeout=25, follow_redirects=True) as client:
        for name, midRel, annRel in testCases:
            midP = cacheDir / f"{name}.mid"
            annP = cacheDir / f"{name}_annotations.txt"
            if not midP.exists():
                r1 = client.get(f"{asapRaw}/{midRel}")
                if r1.status_code != 200:
                    continue
                midP.write_bytes(r1.content)
            if not annP.exists():
                r2 = client.get(f"{asapRaw}/{annRel}")
                if r2.status_code != 200:
                    continue
                annP.write_bytes(r2.content)

            # Parse ASAP human beat annotations (col 0 = sec, col 2 = 'b' or 'db')
            refBeats: list[float] = []
            for line in annP.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2:
                    try:
                        refBeats.append(float(parts[0]))
                    except ValueError:
                        pass
            if len(refBeats) < 8:
                continue

            pm = pretty_midi.PrettyMIDI(str(midP))
            rawNotes = []
            for inst in pm.instruments:
                if inst.isDrum:
                    continue
                for n in inst.notes:
                    if 21 <= n.pitch <= 108 and n.end > n.start + 0.02:
                        rawNotes.append(
                            RawPianoNote(
                                midiPitch=int(n.pitch),
                                onsetSec=float(n.start),
                                offsetSec=float(n.end),
                                velocity=max(1, min(127, int(n.velocity))),
                            )
                        )
            notes = splitPianoHandsDp(rawNotes)
            dur = max(refBeats[-1] + 1.0, max(n.offsetSec for n in notes))
            # Run with empty audio (pure symbolic) to test symbolic beat tracking directly
            dummyAudio = np.zeros(int(dur * 1000), dtype=np.float32)
            res = trackDynamicBeatsAndTempo(audio=dummyAudio, sampleRate=1000, notes=notes)

            refArr = np.asarray(refBeats, dtype=np.float64)
            estArr = np.asarray(res.beatTimesSec, dtype=np.float64)
            # Standard MIR beat metrics (F-measure 70ms + Continuity CMLt / AMLt allowing half/double meter!)
            fMeas = float(mir_eval.beat.f_measure(refArr, estArr, f_measure_threshold=0.07))
            cmlC, cmlT, amlC, amlT = mir_eval.beat.continuity(refArr, estArr)
            results[name] = {
                "ref_beats": len(refBeats),
                "est_beats": len(res.beatTimesSec),
                "f_measure_70ms": round(fMeas, 4),
                "CMLt": round(float(cmlT), 4),
                "AMLt": round(float(amlT), 4),
            }
            print(f"ASAP {name}: {results[name]}")

    return results


def main() -> None:
    ww = _verifyWinterWindGate2()
    mk = _verifyMountainKingGate2()
    asap = _verifyAsapHumanBeatsGate2()

    outDir = PROJECT_ROOT / "out" / "gate2_verification"
    outDir.mkdir(parents=True, exist_ok=True)
    report = {"winter_wind": ww, "mountain_king": mk, "asap_human_beats": asap}
    (outDir / "gate2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    failures: list[str] = []
    if ww["meter"] != "4/4":
        failures.append(f"Winter Wind meter={ww['meter']} != 4/4")
    if not (38.0 <= float(ww["init_lento_bpm"]) <= 82.0):
        failures.append(f"Winter Wind Lento BPM={ww['init_lento_bpm']} out of [38, 82]")
    if not (105.0 <= float(ww["allegro_bpm"]) <= 155.0):
        failures.append(f"Winter Wind Allegro BPM={ww['allegro_bpm']} out of [105, 155]")
    if not ww["regime_boundaries_sec"] or not (15.5 <= float(ww["regime_boundaries_sec"][0]) <= 20.5):
        failures.append(f"Winter Wind missed Bar 5 Lento->Allegro jump (~18.0s): {ww['regime_boundaries_sec']}")
    if not (80 <= int(ww["total_measures"]) <= 115):
        failures.append(f"Winter Wind total_measures={ww['total_measures']} too far from GT=96")

    if mk["meter"] != "4/4":
        failures.append(f"Mountain King meter={mk['meter']} != 4/4")
    if float(mk["accel_ratio"]) < 1.35:
        failures.append(f"Mountain King accel_ratio={mk['accel_ratio']} < 1.35 (failed to track accelerando!)")

    if failures:
        raise RuntimeError("GATE 2 FAILED: " + "; ".join(failures))
    print("\nGATE 2 PASSED ALL HARD CRITERIA!")


if __name__ == "__main__":
    main()
