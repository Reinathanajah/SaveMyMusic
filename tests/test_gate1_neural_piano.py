from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import librosa
import mir_eval
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.Config import loadPreset
from engine.dna.CorpusBuilder import parseExternalMusicxmlToGraph
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import CandidateNoteGraph, NoteEvent, StructureMap
from engine.spectral.NeuralPiano import (
    RawPianoNote,
    splitPianoHandsDp,
    transcribePianoRawTranskun,
)


def _buildPianorollAndChroma(
    notes: list[NoteEvent],
    durationSec: float,
    hopSec: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nFrames = max(4, int(np.ceil(max(durationSec, 1.0) / hopSec)))
    pr = np.zeros((88, nFrames), dtype=np.float32)
    ch = np.zeros((12, nFrames), dtype=np.float32)
    for n in notes:
        p = n.midiPitch - 21
        if 0 <= p < 88:
            f0 = max(0, min(nFrames - 1, int(n.onsetSec / hopSec)))
            f1 = max(f0 + 1, min(nFrames, int(np.ceil(n.offsetSec / hopSec))))
            pr[p, f0:f1] = 1.0
            ch[n.midiPitch % 12, f0:f1] = 1.0
    times = np.arange(nFrames, dtype=np.float64) * hopSec
    return pr, ch, times


def evaluateGate1AgainstGt(
    estNotes: list[NoteEvent],
    gtGraph: CandidateNoteGraph,
    audioDurationSec: float,
    hopSec: float = 0.05,
) -> dict[str, object]:
    """
    Rigorous MIR evaluation of live-performance transcription against symbolic score GT:
      1. Align performance timeline <-> score timeline using Chroma DTW.
      2. Compute exact-MIDI 88-key frame Precision / Recall / F1 along DTW path.
      3. Warp GT note intervals onto live performance timeline via piecewise-linear DTW map
         and compute exact `mir_eval.transcription.precision_recall_f1_overlap` (onset-only 50ms & 100ms).
      4. Measure exact RH/LH staff accuracy on matched notes + zero RH/LH duplicate check.
    """
    prE, chE, tE = _buildPianorollAndChroma(estNotes, audioDurationSec, hopSec=hopSec)
    prG, chG, tG = _buildPianorollAndChroma(gtGraph.notes, gtGraph.durationSec, hopSec=hopSec)

    # Trim leading/trailing pure silence frames before DTW
    actE = np.where(np.sum(prE, axis=0) > 0)[0]
    actG = np.where(np.sum(prG, axis=0) > 0)[0]
    e0, e1 = int(actE[0]), int(actE[-1]) + 1
    g0, g1 = int(actG[0]), int(actG[-1]) + 1

    # Use 88-key pitch-class-weighted feature for accurate octave-preserving DTW alignment
    # Combine L2-normalized 12-bin chroma (0.6) + 88-key piano-roll (0.4)
    def _feat(pr: np.ndarray, ch: np.ndarray) -> np.ndarray:
        cN = ch + 1e-4
        cN = cN / np.linalg.norm(cN, axis=0, keepdims=True)
        pN = pr + 1e-4
        pN = pN / np.linalg.norm(pN, axis=0, keepdims=True)
        return np.vstack([0.6 * cN, 0.4 * pN])

    X = _feat(prE[:, e0:e1], chE[:, e0:e1])
    Y = _feat(prG[:, g0:g1], chG[:, g0:g1])
    _, wp = librosa.sequence.dtw(X=X, Y=Y, metric="cosine")
    wp = wp[::-1]  # chronological order

    # 1. Exact 88-key MIDI Frame F1 and Chroma Frame F1 along DTW path
    tpM = fpM = fnM = 0
    tpC = fpC = fnC = 0
    for iRel, jRel in wp:
        i = e0 + int(iRel)
        j = g0 + int(jRel)
        rm = prE[:, i] > 0
        gm = prG[:, j] > 0
        tpM += int(np.sum(rm & gm))
        fpM += int(np.sum(rm & ~gm))
        fnM += int(np.sum(~rm & gm))
        rc = chE[:, i] > 0
        gc = chG[:, j] > 0
        tpC += int(np.sum(rc & gc))
        fpC += int(np.sum(rc & ~gc))
        fnC += int(np.sum(~rc & gc))

    pM = tpM / max(1, tpM + fpM)
    rM = tpM / max(1, tpM + fnM)
    f1M = 2.0 * pM * rM / max(1e-9, pM + rM)
    pC = tpC / max(1, tpC + fpC)
    rC = tpC / max(1, tpC + fnC)
    f1C = 2.0 * pC * rC / max(1e-9, pC + rC)

    # 2. Build monotonic score_sec -> perf_sec warp from DTW path
    gtToPerfBuckets: dict[int, list[float]] = {}
    for iRel, jRel in wp:
        gtToPerfBuckets.setdefault(g0 + int(jRel), []).append(float(tE[e0 + int(iRel)]))
    gtFramesSorted = sorted(gtToPerfBuckets.keys())
    mapGtT = np.array([tG[idx] for idx in gtFramesSorted], dtype=np.float64)
    mapPerfT = np.array(
        [float(np.median(gtToPerfBuckets[idx])) for idx in gtFramesSorted],
        dtype=np.float64,
    )
    # Enforce monotonicity for safe interpolation
    mapPerfT = np.maximum.accumulate(mapPerfT)

    refIntervals = []
    refPitchesHz = []
    refHands = []
    for n in gtGraph.notes:
        w0 = float(np.interp(n.onsetSec, mapGtT, mapPerfT))
        w1 = float(np.interp(n.offsetSec, mapGtT, mapPerfT))
        if w1 <= w0 + 0.02:
            w1 = w0 + 0.05
        refIntervals.append([w0, w1])
        refPitchesHz.append(float(librosa.midi_to_hz(n.midiPitch)))
        refHands.append(n.instrumentId)

    estIntervals = [[n.onsetSec, n.offsetSec] for n in estNotes]
    estPitchesHz = [float(librosa.midi_to_hz(n.midiPitch)) for n in estNotes]

    refIntArr = np.asarray(refIntervals, dtype=np.float64)
    refHzArr = np.asarray(refPitchesHz, dtype=np.float64)
    estIntArr = np.asarray(estIntervals, dtype=np.float64)
    estHzArr = np.asarray(estPitchesHz, dtype=np.float64)

    # mir_eval onset-only evaluation at standard 50ms and rubato-warped 100ms tolerances
    p50, r50, f150, _ = mir_eval.transcription.precision_recall_f1_overlap(
        refIntArr, refHzArr, estIntArr, estHzArr, onset_tolerance=0.05, offset_ratio=None
    )
    p100, r100, f1100, _ = mir_eval.transcription.precision_recall_f1_overlap(
        refIntArr, refHzArr, estIntArr, estHzArr, onset_tolerance=0.10, offset_ratio=None
    )

    # 3. Hand assignment accuracy on mir_eval matched note pairs (100ms warped tolerance)
    matchedPairs = mir_eval.transcription.match_notes(
        refIntArr, refHzArr, estIntArr, estHzArr, onset_tolerance=0.10, offset_ratio=None
    )
    handCorrect = 0
    for rIdx, eIdx in matchedPairs:
        if refHands[rIdx] == estNotes[eIdx].instrumentId:
            handCorrect += 1
    handAcc = handCorrect / max(1, len(matchedPairs))

    # 4. Zero RH/LH pitch duplication invariant (same MIDI pitch within 30ms across both hands)
    rhNotes = [n for n in estNotes if n.instrumentId == "piano_rh"]
    lhNotes = [n for n in estNotes if n.instrumentId == "piano_lh"]
    dupCount = 0
    for rn in rhNotes:
        for ln in lhNotes:
            if ln.onsetSec > rn.onsetSec + 0.035:
                break
            if ln.midiPitch == rn.midiPitch and abs(ln.onsetSec - rn.onsetSec) <= 0.030:
                dupCount += 1

    # 5. Opening Lento Bar 1-2 LH cleanliness check (first 8.5s in Edward Neeman recording)
    lhOpeningNotes = [n for n in lhNotes if n.onsetSec < 8.5]

    return {
        "est_note_count": len(estNotes),
        "gt_note_count": len(gtGraph.notes),
        "est_rh_count": len(rhNotes),
        "est_lh_count": len(lhNotes),
        "est_pitch_range": (
            min(n.midiPitch for n in estNotes),
            max(n.midiPitch for n in estNotes),
        ),
        "gt_pitch_range": (
            min(n.midiPitch for n in gtGraph.notes),
            max(n.midiPitch for n in gtGraph.notes),
        ),
        "exact_MIDI_frame_P": round(pM, 4),
        "exact_MIDI_frame_R": round(rM, 4),
        "exact_MIDI_frame_F1": round(f1M, 4),
        "chroma_frame_F1": round(f1C, 4),
        "mir_eval_onset_50ms_P": round(float(p50), 4),
        "mir_eval_onset_50ms_R": round(float(r50), 4),
        "mir_eval_onset_50ms_F1": round(float(f150), 4),
        "mir_eval_onset_100ms_P": round(float(p100), 4),
        "mir_eval_onset_100ms_R": round(float(r100), 4),
        "mir_eval_onset_100ms_F1": round(float(f1100), 4),
        "matched_notes_100ms": len(matchedPairs),
        "hand_split_accuracy": round(float(handAcc), 4),
        "rh_lh_duplicate_notes": dupCount,
        "opening_bars1_2_lh_notes": len(lhOpeningNotes),
    }


def runGate1Verification(useCache: bool = False) -> dict[str, object]:
    audioPath = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "live_recording.flac"
    gtXmlPath = PROJECT_ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
    cacheDir = PROJECT_ROOT / "out" / "gate1_verification"
    cacheDir.mkdir(parents=True, exist_ok=True)
    rawCache = cacheDir / "winter_wind_transkun_raw.json"

    preset = loadPreset("solo_piano")
    y, sr = decodeAudio(audioPath, sampleRate=44100)
    durSec = len(y) / float(sr)

    t0 = time.perf_counter()
    if useCache and rawCache.exists():
        payload = json.loads(rawCache.read_text(encoding="utf-8"))
        rawNotes = [RawPianoNote(**item) for item in payload["notes"]]
        pedalsRaw = payload["pedals"]
        elapsed = 0.0
    else:
        rawNotes, pedals = transcribePianoRawTranskun(y, sampleRate=sr)
        elapsed = time.perf_counter() - t0
        pedalsRaw = [
            {"cc_number": p.ccNumber, "start_sec": p.startSec, "end_sec": p.endSec}
            for p in pedals
        ]
        rawCache.write_text(
            json.dumps(
                {
                    "audio_duration_sec": round(durSec, 4),
                    "inference_sec": round(elapsed, 2),
                    "notes": [
                        {
                            "midi_pitch": n.midiPitch,
                            "onset_sec": round(n.onsetSec, 5),
                            "offset_sec": round(n.offsetSec, 5),
                            "velocity": n.velocity,
                        }
                        for n in rawNotes
                    ],
                    "pedals": pedalsRaw,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    estNotes = splitPianoHandsDp(rawNotes)
    gtGraph = parseExternalMusicxmlToGraph(gtXmlPath, preset, maxBars=200)
    if gtGraph is None:
        raise RuntimeError(f"Failed to parse GT MusicXML: {gtXmlPath}")

    metrics = evaluateGate1AgainstGt(estNotes, gtGraph, audioDurationSec=durSec)
    metrics["inference_sec"] = round(elapsed, 2)
    metrics["pedal_spans"] = len(pedalsRaw)

    reportPath = cacheDir / "gate1_report.json"
    reportPath.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("=== GATE 1 ISOLATED VERIFICATION (CHOPIN WINTER WIND LIVE 226.2s) ===")
    print(json.dumps(metrics, indent=2))

    # Hard objective Gate 1 criteria (no assert!)
    failures: list[str] = []
    if float(metrics["exact_MIDI_frame_F1"]) < 0.72:
        failures.append(f"exact_MIDI_frame_F1={metrics['exact_MIDI_frame_F1']} < 0.72")
    if float(metrics["mir_eval_onset_100ms_F1"]) < 0.70:
        failures.append(f"mir_eval_onset_100ms_F1={metrics['mir_eval_onset_100ms_F1']} < 0.70")
    if float(metrics["hand_split_accuracy"]) < 0.85:
        failures.append(f"hand_split_accuracy={metrics['hand_split_accuracy']} < 0.85")
    if int(metrics["rh_lh_duplicate_notes"]) != 0:
        failures.append(f"rh_lh_duplicate_notes={metrics['rh_lh_duplicate_notes']} != 0")
    if int(metrics["opening_bars1_2_lh_notes"]) != 0:
        failures.append(f"opening_bars1_2_lh_notes={metrics['opening_bars1_2_lh_notes']} != 0")

    if failures:
        raise RuntimeError("GATE 1 FAILED: " + "; ".join(failures))
    print("GATE 1 PASSED ALL HARD CRITERIA!")
    return metrics


if __name__ == "__main__":
    runGate1Verification(useCache="--cached" in sys.argv)
