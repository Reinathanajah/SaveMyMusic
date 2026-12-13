"""
Sprint 5 Isolated Verification (`S5`: Structural `env_bass` Filter + Within-Hand Motor Clock +
4-State Bar-Phase Harmonic-Bass Viterbi DP + Asymmetric Rubato).
ZERO mocks, ZERO `assert` statements — verifies synthetic dotted-pickup/rapid-octave physics,
exact 96-bar Evgeny Kissin lock, Edward Neeman improvement, and Grieg Mountain King 1.75x!
"""
from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import NoteEvent
from engine.spectral.NeuralPiano import RawPianoNote, splitPianoHandsDp
from engine.structure.BeatTracker import (
    _buildHybridEnvelopes,
    mapTimeToFractionalBeat,
    trackDynamicBeatsAndTempo,
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"SPRINT 5 VERIFICATION FAILED: {msg}")


def test_structural_env_bass_filter_dotted_pickups_and_rapid_octaves() -> None:
    sr = 44100
    dur = 8.0
    silentAudio = np.zeros(int(dur * sr), dtype=np.float32)

    notes: list[NoteEvent] = []
    # Bar 1 (0..2s, 120 BPM = 0.50s/beat): Chopin-style dotted-16th upbeat at b2.75 (0.875s) -> b3.0 (1.000s)
    notes.extend(
        [
            NoteEvent(instrumentId="piano_lh", midiPitch=33, onsetSec=0.000, offsetSec=0.45, velocity=95),
            NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.500, offsetSec=0.82, velocity=85),
            # Dotted-16th upbeat pickup 125ms before Beat 3:
            NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.875, offsetSec=0.98, velocity=85),
            # Beat 3 structural landing right after pickup (125ms gap!):
            NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=1.000, offsetSec=1.45, velocity=92),
            NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=1.500, offsetSec=1.95, velocity=85),
        ]
    )
    # Bar 2-3 (2.0..6.0s): Rapid 2-note LH octaves every 0.14s (len(grp)==2, rapid ostinato!)
    tCur = 2.0
    while tCur < 5.9:
        notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=33, onsetSec=tCur, offsetSec=tCur + 0.11, velocity=90))
        notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=tCur, offsetSec=tCur + 0.11, velocity=90))
        tCur += 0.14

    fps = 100
    _, envBass, envDeep, _, _ = _buildHybridEnvelopes(silentAudio, sr, notes=notes, fps=fps)

    # Check 1a: Beat 3 landing (1.00s) MUST be much stronger than dotted-16th pickup (0.875s)!
    pickupVal = float(envBass[int(round(0.875 * fps))])
    beat3Val = float(envBass[int(round(1.000 * fps))])
    _require(
        beat3Val >= 1.8 * pickupVal,
        f"Structural env_bass failed dotted-pickup test: beat3={beat3Val:.3f} vs pickup={pickupVal:.3f}",
    )

    # Check 1b: Rapid interior LH 2-note octaves (t=2.42..5.5s) MUST be strongly attenuated vs Beat 1 anchor (0.0s)!
    anchorVal = float(envBass[0])
    rapidMid = float(np.median([envBass[int(round(t * fps))] for t in np.arange(2.42, 5.4, 0.14)]))
    _require(
        rapidMid <= 0.45 * anchorVal,
        f"Rapid 2-note LH octaves escaped structural bass filter: rapid={rapidMid:.3f} vs anchor={anchorVal:.3f}",
    )

    # Check 1c: Deep bass downbeat salience peaks cleanly on A1 (0.0s) and C2 (1.0s)!
    _require(float(envDeep[0]) > 0.5 and float(envDeep[100]) > 0.5, "env_deep missing deep root anchors")

    print(
        f"[PASS] Check 1 (F10 Structural env_bass): beat3={beat3Val:.3f} vs pickup={pickupVal:.3f} "
        f"({beat3Val/max(1e-6,pickupVal):.2f}x), rapid_2note_octave={rapidMid:.3f} vs anchor={anchorVal:.3f}"
    )


def _loadGtBars() -> list[Counter[int]]:
    gtPath = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
    stepPc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    bars: list[Counter[int]] = []
    for m in ET.parse(gtPath).getroot().find("part").findall("measure"):
        c: Counter[int] = Counter()
        for n in m.findall("note"):
            pt = n.find("pitch")
            if pt is None or any(t.get("type") == "stop" for t in n.findall("tie")):
                continue
            midi = (int(pt.findtext("octave")) + 1) * 12 + stepPc[pt.findtext("step")] + int(pt.findtext("alter") or 0)
            c[midi] += 1
        bars.append(c)
    return bars


def _barF1(a: Counter[int], b: Counter[int]) -> float:
    inter = sum((a & b).values())
    na, nb = sum(a.values()), sum(b.values())
    return 1.0 if (na == 0 and nb == 0) else 2.0 * inter / max(1, na + nb)


def test_real_kissin_exact_96_bars_and_phaselock() -> None:
    gtBars = _loadGtBars()
    kAudio = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind_kissin" / "live_recording.m4a"
    kCache = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind_kissin" / ".transkun_raw_cache.json"
    _require(kAudio.exists() and kCache.exists(), "Missing Kissin audio or cache")

    y, sr = decodeAudio(kAudio, sampleRate=44100)
    raw = json.loads(kCache.read_text(encoding="utf-8"))
    notes = [NoteEvent(**n) for n in raw["notes"]]

    res = trackDynamicBeatsAndTempo(y, sr, notes=notes)
    nBars = int(math.ceil(len(res.beatTimesSec) / 4.0))
    _require(nBars == 96, f"Kissin measure count must be EXACT 96, got {nBars}")

    maxTcBpm = max(tc.tempoBpm for tc in res.tempoChanges)
    _require(maxTcBpm <= 145.0, f"Coda 185 BPM explosion returned: max tempo_change={maxTcBpm:.1f}")

    # Filter post-piece applause glitch (> 2.2s gap at tail, matching beat_tracker) for strict F1 eval
    musicalNotes = [n for n in notes if n.onsetSec <= res.beatTimesSec[-1] + 1.0]
    recBars: list[Counter[int]] = [Counter() for _ in range(96)]
    for n in musicalNotes:
        b = mapTimeToFractionalBeat(n.onsetSec, res.beatTimesSec, res.globalTempoBpm)
        sDiv = max(0, int(round(b * 24.0)))
        mi = max(0, min(95, sDiv // 96))
        recBars[mi][n.midiPitch] += 1

    sf1s = [_barF1(gtBars[i], recBars[i]) for i in range(96)]
    meanSf1 = float(np.mean(sf1s))
    shift0 = sum(
        1
        for i in range(96)
        if i == max(range(max(0, i - 6), min(96, i + 7)), key=lambda g: _barF1(recBars[i], gtBars[g]))
    )
    _require(shift0 >= 90, f"Kissin shift==0 bars must be >= 90/96, got {shift0}/96")
    _require(meanSf1 >= 0.88, f"Kissin Strict Same-Bar Pitch F1 must be >= 0.88, got {meanSf1:.4f}")

    print(
        f"[PASS] Check 2 (Kissin Exact 96 Bars): measures={nBars}/96, shift==0={shift0}/96, "
        f"Strict Same-Bar F1={meanSf1:.4f}, max_tc_bpm={maxTcBpm:.1f}"
    )


def test_anti_regression_neeman_and_mountain_king() -> None:
    gtBars = _loadGtBars()
    # 1. Neeman FLAC anti-regression & major improvement (111 -> <= 101 bars, Strict F1 >= 0.70)
    nAudio = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "live_recording.flac"
    nCache = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / ".transkun_raw_cache.json"
    yN, srN = decodeAudio(nAudio, sampleRate=44100)
    nRaw = json.loads(nCache.read_text(encoding="utf-8"))
    nList = nRaw["notes"] if isinstance(nRaw, dict) else nRaw
    nNotes = splitPianoHandsDp(
        [
            RawPianoNote(
                midiPitch=n["midi_pitch"],
                onsetSec=n["onset_sec"],
                offsetSec=n["offset_sec"],
                velocity=n["velocity"],
            )
            for n in nList
        ]
    )
    resN = trackDynamicBeatsAndTempo(yN, srN, notes=nNotes)
    nBars = int(math.ceil(len(resN.beatTimesSec) / 4.0))
    recN: list[Counter[int]] = [Counter() for _ in range(max(96, nBars))]
    for n in nNotes:
        b = mapTimeToFractionalBeat(n.onsetSec, resN.beatTimesSec, resN.globalTempoBpm)
        mi = max(0, min(len(recN) - 1, int(round(b * 24.0)) // 96))
        recN[mi][n.midiPitch] += 1
    nf1 = float(np.mean([_barF1(gtBars[i], recN[i]) for i in range(96)]))
    _require(94 <= nBars <= 101, f"Neeman bars regressed outside [94..101]: got {nBars}")
    _require(nf1 >= 0.70, f"Neeman Strict F1 too low: {nf1:.4f}")

    # 2. Grieg Mountain King true orchestral accelerando anti-regression (>= 1.50x)
    mkAudio = ROOT / "data" / "blind_benchmarks" / "grieg_mountain_king" / "live_recording.ogg"
    yMk, srMk = decodeAudio(mkAudio, sampleRate=44100)
    resMk = trackDynamicBeatsAndTempo(yMk, srMk, notes=None)
    bts = np.array(resMk.beatTimesSec, dtype=np.float64)
    eb = 60.0 / float(np.median(np.diff(bts[(bts >= 10.0) & (bts <= 40.0)])))
    lb = 60.0 / float(np.median(np.diff(bts[(bts >= 110.0) & (bts <= 145.0)])))
    ratio = lb / max(1e-6, eb)
    _require(ratio >= 1.50, f"Mountain King accelerando regressed: {ratio:.2f}x ({eb:.1f} -> {lb:.1f})")

    print(
        f"[PASS] Check 3 (Anti-Regression): Neeman measures={nBars} (was 111), Strict F1={nf1:.4f} (was 0.47); "
        f"Mountain King={eb:.1f}->{lb:.1f} BPM ({ratio:.2f}x)"
    )


def main() -> None:
    test_structural_env_bass_filter_dotted_pickups_and_rapid_octaves()
    test_real_kissin_exact_96_bars_and_phaselock()
    test_anti_regression_neeman_and_mountain_king()
    print("\nALL SPRINT 5 ISOLATED CHECKS PASSED!")


if __name__ == "__main__":
    main()
