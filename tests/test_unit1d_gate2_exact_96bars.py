"""UNIT-ONLY STATIC SNAPSHOT HARNESS (ANTI-GOODHART §3.5 NOTICE).

Reads pre-saved `out/gate1_verification/winter_wind_transkun_raw.json` strictly to
benchmark BeatTracker 96-bar alignment in isolation. NEVER cite this script as live
HEAD audio-to-score E2E proof — run fresh HEAD inference + `tests/test_live_kissin_truth_gate.py`.
"""
from __future__ import annotations

STATIC_SNAPSHOT_ONLY = True

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.Config import DATA_DIR
from engine.ingress.FFmpegLoader import decodeAudio
from engine.spectral.NeuralPiano import RawPianoNote, splitPianoHandsDp
from engine.structure.BeatTracker import trackDynamicBeatsAndTempo


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"UNIT 1D FAILURE: {msg}")


def runUnit1d() -> dict:
    t0 = time.perf_counter()

    # 1. Chopin Winter Wind (GT = 96 measures, 4/4, Bar 1-4 Lento -> Bar 5 Allegro at ~18.78s)
    wwAudioPath = DATA_DIR / "blind_benchmarks" / "chopin_winter_wind" / "live_recording.flac"
    wwRawCache = ROOT / "out" / "gate1_verification" / "winter_wind_transkun_raw.json"
    _require(wwAudioPath.exists(), f"Missing Winter Wind audio: {wwAudioPath}")
    _require(wwRawCache.exists(), f"Missing Winter Wind raw Transkun cache: {wwRawCache}")

    yWw, srWw = decodeAudio(wwAudioPath, sampleRate=44100)
    rawPayload = json.loads(wwRawCache.read_text(encoding="utf-8"))
    wwNotes = splitPianoHandsDp([RawPianoNote(**x) for x in rawPayload["notes"]])

    wwRes = trackDynamicBeatsAndTempo(yWw, srWw, notes=wwNotes)
    nBeatsWw = len(wwRes.beatTimesSec)
    nBarsWw = int(math.ceil(nBeatsWw / float(wwRes.timeSigNum)))

    bts = np.asarray(wwRes.beatTimesSec, dtype=np.float64)
    barBpms = [
        round(240.0 / max(0.2, float(bts[min(len(bts) - 1, (m + 1) * 4)] - bts[m * 4])), 1)
        for m in range(len(bts) // 4)
    ]
    maxBarBpm = max(barBpms) if barBpms else 0.0
    allegroBpms = barBpms[4:] if len(barBpms) > 4 else barBpms
    medAllegroBpm = float(np.median(allegroBpms)) if allegroBpms else 0.0
    bar5Sec = float(bts[16]) if len(bts) > 16 else -1.0

    print(f"[Winter Wind] beats={nBeatsWw}, bars={nBarsWw} (GT=96), bar5_sec={bar5Sec:.3f}s, "
          f"med_allegro={medAllegroBpm:.1f} BPM, max_bar_bpm={maxBarBpm:.1f} BPM")
    print(f"[Winter Wind] regimes={wwRes.regimeBoundariesSec}")
    print(f"[Winter Wind] tempo_changes={[(tc.measureNumber, round(tc.timeSec, 2), tc.tempoBpm, tc.label) for tc in wwRes.tempoChanges]}")

    # 2. Grieg Mountain King zero-regression check (pure acoustic accelerando ~105 -> 180+ BPM)
    mkAudioPath = DATA_DIR / "blind_benchmarks" / "grieg_mountain_king" / "live_recording.ogg"
    _require(mkAudioPath.exists(), f"Missing Mountain King audio: {mkAudioPath}")
    yMk, srMk = decodeAudio(mkAudioPath, sampleRate=44100)
    mkRes = trackDynamicBeatsAndTempo(yMk, srMk, notes=None)
    mkTcs = [(tc.measureNumber, round(tc.timeSec, 2), tc.tempoBpm) for tc in mkRes.tempoChanges]
    mkStartBpm = mkRes.tempoChanges[0].tempoBpm if mkRes.tempoChanges else 0.0
    mkMaxBpm = max((tc.tempoBpm for tc in mkRes.tempoChanges), default=0.0)
    mkRatio = mkMaxBpm / max(20.0, mkStartBpm)
    print(f"[Mountain King] start={mkStartBpm} BPM, max={mkMaxBpm} BPM, ratio={mkRatio:.2f}x, changes={mkTcs}")

    # Hard Unit 1D acceptance gates
    _require(
        95 <= nBarsWw <= 97,
        f"Winter Wind bar count out of [95..97] target (GT=96): got {nBarsWw} bars ({nBeatsWw} beats)",
    )
    _require(
        abs(bar5Sec - 18.78) <= 0.20,
        f"Winter Wind Bar 5 Allegro downbeat drifted from 18.78s: got {bar5Sec:.3f}s",
    )
    _require(
        maxBarBpm <= 155.0,
        f"Winter Wind still has phantom >155 BPM sub-beat spike: max={maxBarBpm:.1f} BPM",
    )
    _require(
        108.0 <= medAllegroBpm <= 132.0,
        f"Winter Wind Allegro median BPM out of [108..132]: got {medAllegroBpm:.1f}",
    )
    _require(
        85.0 <= mkStartBpm <= 130.0 and mkMaxBpm >= 165.0 and mkRatio >= 1.50,
        f"Mountain King accelerando regression: start={mkStartBpm}, max={mkMaxBpm}, ratio={mkRatio:.2f}x",
    )

    report = {
        "unit": "1D_gate2_exact_96bars_dynamic_tempo",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "winter_wind": {
            "before_bars": 115,
            "after_bars": nBarsWw,
            "gt_bars": 96,
            "beat_count": nBeatsWw,
            "bar5_allegro_sec": round(bar5Sec, 4),
            "median_allegro_bpm": round(medAllegroBpm, 2),
            "max_bar_bpm": round(maxBarBpm, 2),
            "regime_boundaries_sec": wwRes.regimeBoundariesSec,
            "tempo_changes": [tc.model_dump() for tc in wwRes.tempoChanges],
        },
        "mountain_king_zero_regression": {
            "start_bpm": mkStartBpm,
            "max_bpm": mkMaxBpm,
            "accel_ratio": round(mkRatio, 3),
            "tempo_changes": mkTcs,
        },
        "status": "PASSED",
    }
    outPath = ROOT / "out" / "fase1_ablation" / "unit1d_report.json"
    outPath.parent.mkdir(parents=True, exist_ok=True)
    outPath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    runUnit1d()

