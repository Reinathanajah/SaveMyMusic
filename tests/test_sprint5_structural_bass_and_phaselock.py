"""
Sprint 5 Verification (`S5`: Structural `env_bass` Filter + Within-Hand Motor Clock +
4-State Bar-Phase Harmonic-Bass Viterbi DP + Asymmetric Rubato).
Splits pure synthetic unit verification from `@pytest.mark.live_assets` real-concert gates.
"""
from __future__ import annotations

from bisect import bisect_right
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import NoteEvent
from engine.spectral.NeuralPiano import RawPianoNote, splitPianoHandsDp
from engine.structure.BeatTracker import (
    _buildHybridEnvelopes,
    mapTimeToFractionalBeat,
    trackDynamicBeatsAndTempo,
)
from tests._audio_helpers import SR, synthesizeHarmonicTone
from tests._xml_helpers import _parseNoteMidi, parseXmlRootNoNs

ROOT = Path(__file__).resolve().parents[1]


def _renderSynthAudio(notes: list[NoteEvent], durSec: float, sr: int = SR) -> np.ndarray:
    """Render deterministic non-zero acoustic piano audio aligned to synthetic notes."""
    nSamples = int(round(durSec * sr))
    audio = np.zeros(nSamples, dtype=np.float32)
    for n in notes:
        dur = min(durSec - n.onsetSec, max(0.05, n.offsetSec - n.onsetSec))
        if dur <= 0.02:
            continue
        amp = 0.08 * (n.velocity / 100.0)
        tone = synthesizeHarmonicTone(n.midiPitch, durationSec=dur, sr=sr, amplitude=amp, attackSec=0.005, releaseSec=0.02)
        i0 = int(round(n.onsetSec * sr))
        i1 = min(nSamples, i0 + len(tone))
        audio[i0:i1] += tone[: i1 - i0]
    peak = float(np.max(np.abs(audio)))
    if peak > 0.9:
        audio = (audio * (0.9 / peak)).astype(np.float32)
    return audio


def test_structural_env_bass_filter_dotted_pickups_and_rapid_octaves() -> None:
    dur = 8.0
    notes: list[NoteEvent] = [
        # Bar 1 (0..2s, 120 BPM = 0.50s/beat): Chopin-style dotted-16th upbeat at b2.75 (0.875s) -> b3.0 (1.000s)
        NoteEvent(instrumentId="piano_lh", midiPitch=33, onsetSec=0.000, offsetSec=0.45, velocity=95),
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.500, offsetSec=0.82, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=0.875, offsetSec=0.98, velocity=85),
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=1.000, offsetSec=1.45, velocity=92),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=1.500, offsetSec=1.95, velocity=85),
    ]
    # Bar 2-3 (2.0..5.92s): Rapid 2-note LH octaves at exact 2.0 + 0.14*k timestamps (zero float accumulation drift!)
    for k in range(28):
        tCur = 2.0 + 0.14 * k
        notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=33, onsetSec=tCur, offsetSec=tCur + 0.11, velocity=90))
        notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=tCur, offsetSec=tCur + 0.11, velocity=90))

    # Overlay rapid RH 16th-note figuration (MIDI 69..81) to verify RH never pollutes envBass while envAll captures it
    rhPitches = [69, 72, 76, 79, 81, 79, 76, 72]
    for rIdx in range(48):
        tRh = 0.0625 + rIdx * 0.125
        notes.append(
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=rhPitches[rIdx % len(rhPitches)],
                onsetSec=tRh,
                offsetSec=tRh + 0.10,
                velocity=82,
            )
        )

    fps = 100
    rapidIndices = [int(round((2.0 + 0.14 * k) * fps)) for k in range(3, 25)]
    silentAudio = np.zeros(int(dur * SR), dtype=np.float32)
    realAudio = _renderSynthAudio(notes, durSec=dur, sr=SR)
    assert float(np.max(np.abs(realAudio))) > 0.05, "Rendered non-zero synthetic audio unexpectedly silent"

    for modeName, audioBuf in (("symbolic_only", silentAudio), ("hybrid_audio", realAudio)):
        envAll, envBass, envDeep, _, _ = _buildHybridEnvelopes(audioBuf, SR, notes=notes, fps=fps)
        assert float(np.max(envAll)) > 0.5, f"[{modeName}] envAll collapsed: max={float(np.max(envAll)):.4f}"
        # Check RH onset activity is captured in envAll (e.g. t=0.1875s where no LH note starts)
        rhProbe = float(np.max(envAll[17:21]))
        assert rhProbe > 0.05, f"[{modeName}] envAll missed RH figuration around 0.1875s: {rhProbe:.4f}"

        # Check 1a: Beat 3 landing (1.00s) MUST be much stronger than dotted-16th pickup (0.875s)
        pickupVal = float(envBass[int(round(0.875 * fps))])
        beat3Val = float(envBass[int(round(1.000 * fps))])
        assert beat3Val >= 1.8 * pickupVal, (
            f"[{modeName}] Structural env_bass failed dotted-pickup test: beat3={beat3Val:.3f} vs pickup={pickupVal:.3f}"
        )

        # Check 1b: Rapid interior LH 2-note octaves (exact indices k=3..24) MUST be strongly attenuated vs Beat 1 anchor
        anchorVal = float(envBass[0])
        rapidMid = float(np.median([envBass[idx] for idx in rapidIndices]))
        assert rapidMid <= 0.45 * anchorVal, (
            f"[{modeName}] Rapid 2-note LH octaves escaped filter: rapid={rapidMid:.3f} vs anchor={anchorVal:.3f}"
        )

        # Check 1c: Deep bass downbeat salience peaks cleanly on A1 (0.0s) and C2 (1.0s)
        assert float(envDeep[0]) > 0.5 and float(envDeep[100]) > 0.5, (
            f"[{modeName}] env_deep missing deep root anchors: t0={float(envDeep[0]):.3f}, t1={float(envDeep[100]):.3f}"
        )


def _loadGtBars(gtPath: Path) -> list[Counter[int]]:
    """Namespace-aware MusicXML measure pitch histogram loader delegating to tests._xml_helpers."""
    assert gtPath.exists(), f"Missing ground truth MusicXML: {gtPath}"
    root = parseXmlRootNoNs(gtPath)
    part = root.find("part")
    assert part is not None, f"No <part> element found in {gtPath}"
    bars: list[Counter[int]] = []
    for measure in part.findall("measure"):
        c: Counter[int] = Counter()
        for note in measure.findall("note"):
            pt = note.find("pitch")
            if pt is None or any(t.get("type") == "stop" for t in note.findall("tie")):
                continue
            c[_parseNoteMidi(pt)] += 1
        bars.append(c)
    return bars


def _barF1(a: Counter[int], b: Counter[int]) -> float:
    inter = sum((a & b).values())
    na, nb = sum(a.values()), sum(b.values())
    return 1.0 if (na == 0 and nb == 0) else 2.0 * inter / max(1, na + nb)


def _mapNotesToDownbeatBars(notes: list[NoteEvent], beatTimesSec: list[float], downbeatIdx: list[int], globalBpm: float) -> list[Counter[int]]:
    """Map note onsets into measures using `downbeatBeatIndices` (no hardcoded 4/4 `sDiv // 96` clamping)."""
    dbSorted = sorted(set(int(i) for i in downbeatIdx)) if downbeatIdx else list(range(0, max(1, len(beatTimesSec)), 4))
    nBars = max(1, len(dbSorted))
    bars: list[Counter[int]] = [Counter() for _ in range(nBars)]
    for n in notes:
        b = mapTimeToFractionalBeat(n.onsetSec, beatTimesSec, globalBpm)
        mi = max(0, min(nBars - 1, bisect_right(dbSorted, b + 1e-3) - 1))
        bars[mi][n.midiPitch] += 1
    return bars


def _fullRangeMeanF1(gtBars: list[Counter[int]], recBars: list[Counter[int]]) -> float:
    """Compute mean same-bar F1 across max(len(gtBars), len(recBars)) so extra bars 97+ are penalized."""
    totalBars = max(len(gtBars), len(recBars))
    f1s = [
        _barF1(gtBars[i] if i < len(gtBars) else Counter(), recBars[i] if i < len(recBars) else Counter())
        for i in range(totalBars)
    ]
    return float(np.mean(f1s)) if f1s else 0.0


@pytest.mark.live_assets
def test_real_kissin_exact_96_bars_and_phaselock() -> None:
    gtPath = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
    kAudio = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind_kissin" / "live_recording.m4a"
    kCache = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind_kissin" / ".transkun_raw_cache.json"
    assert gtPath.exists(), f"Missing Kissin ground truth: {gtPath}"
    assert kAudio.exists(), f"Missing Kissin audio: {kAudio}"
    assert kCache.exists(), f"Missing Kissin cache: {kCache}"

    gtBars = _loadGtBars(gtPath)
    y, sr = decodeAudio(kAudio, sampleRate=SR)
    raw = json.loads(kCache.read_text(encoding="utf-8"))
    notes = [NoteEvent(**n) for n in raw["notes"]]

    res = trackDynamicBeatsAndTempo(y, sr, notes=notes)
    assert len(res.beatTimesSec) >= 380, f"Too few Kissin beats tracked: {len(res.beatTimesSec)}"
    assert len(res.downbeatBeatIndices) == 96, f"Kissin downbeat bar count must be EXACT 96, got {len(res.downbeatBeatIndices)}"
    assert len(res.tempoChanges) >= 2, f"Expected >= 2 tempo changes (Lento + Allegro), got {res.tempoChanges}"
    assert 40.0 <= res.tempoChanges[0].tempoBpm <= 80.0, (
        f"Expected Bar 1-4 Lento tempo in [40..80], got {res.tempoChanges[0].tempoBpm:.1f}"
    )
    maxTcBpm = max(tc.tempoBpm for tc in res.tempoChanges)
    assert maxTcBpm <= 145.0, f"Coda 185 BPM explosion returned: max tempo_change={maxTcBpm:.1f}"

    musicalNotes = [n for n in notes if n.onsetSec <= res.beatTimesSec[-1] + 1.0]
    recBars = _mapNotesToDownbeatBars(musicalNotes, res.beatTimesSec, res.downbeatBeatIndices, res.globalTempoBpm)
    meanSf1 = _fullRangeMeanF1(gtBars, recBars)

    shift0 = 0
    for i in range(len(gtBars)):
        selfF1 = _barF1(recBars[i], gtBars[i]) if i < len(recBars) else 0.0
        neighMax = max(_barF1(recBars[i], gtBars[g]) for g in range(max(0, i - 6), min(len(gtBars), i + 7)))
        if selfF1 >= 0.50 and selfF1 >= neighMax - 1e-6:
            shift0 += 1

    assert shift0 >= 90, f"Kissin shift==0 bars must be >= 90/96, got {shift0}/96"
    assert meanSf1 >= 0.88, f"Kissin Strict Same-Bar Pitch F1 must be >= 0.88, got {meanSf1:.4f}"


@pytest.mark.live_assets
def test_anti_regression_neeman_and_mountain_king() -> None:
    gtPath = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
    nAudio = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "live_recording.flac"
    nCache = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / ".transkun_raw_cache.json"
    mkAudio = ROOT / "data" / "blind_benchmarks" / "grieg_mountain_king" / "live_recording.ogg"
    assert gtPath.exists(), f"Missing Neeman GT: {gtPath}"
    assert nAudio.exists(), f"Missing Neeman audio: {nAudio}"
    assert nCache.exists(), f"Missing Neeman cache: {nCache}"
    assert mkAudio.exists(), f"Missing Mountain King audio: {mkAudio}"

    gtBars = _loadGtBars(gtPath)
    yN, srN = decodeAudio(nAudio, sampleRate=SR)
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
    nBars = len(resN.downbeatBeatIndices) if resN.downbeatBeatIndices else (len(resN.beatTimesSec) + 3) // 4
    recN = _mapNotesToDownbeatBars(nNotes, resN.beatTimesSec, resN.downbeatBeatIndices, resN.globalTempoBpm)
    nf1 = _fullRangeMeanF1(gtBars, recN)
    assert 94 <= nBars <= 101, f"Neeman bars regressed outside [94..101]: got {nBars}"
    assert nf1 >= 0.70, f"Neeman Strict F1 (over max(96, {nBars}) bars) too low: {nf1:.4f}"

    # Grieg Mountain King true orchestral accelerando anti-regression with empty-diff & absolute BPM guards
    yMk, srMk = decodeAudio(mkAudio, sampleRate=SR)
    resMk = trackDynamicBeatsAndTempo(yMk, srMk, notes=None)
    bts = np.array(resMk.beatTimesSec, dtype=np.float64)
    earlyBts = bts[(bts >= 10.0) & (bts <= 40.0)]
    lateBts = bts[(bts >= 110.0) & (bts <= 145.0)]
    assert len(earlyBts) >= 4, f"Too few early beats in [10..40s]: {len(earlyBts)}"
    assert len(lateBts) >= 4, f"Too few late beats in [110..145s]: {len(lateBts)}"
    eb = 60.0 / float(np.median(np.diff(earlyBts)))
    lb = 60.0 / float(np.median(np.diff(lateBts)))
    ratio = lb / max(1e-6, eb)
    assert 90.0 <= eb <= 125.0, f"Mountain King early BPM out of [90..125]: {eb:.1f}"
    assert lb >= 165.0, f"Mountain King late BPM below 165: {lb:.1f}"
    assert ratio >= 1.50, f"Mountain King accelerando regressed: {ratio:.2f}x ({eb:.1f} -> {lb:.1f})"
