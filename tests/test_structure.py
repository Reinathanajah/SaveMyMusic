from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from engine.Config import PRESETS_DIR, StructureConfig, loadPreset
from engine.ingress.FFmpegLoader import decodeAudio, exportSlice, probeAudio
from engine.structure import analyzeStructure
from engine.structure.KeyDetector import detectKey
from engine.structure.MeterTempo import buildOverlappingWindows, estimateTempoAndMeter
from engine.structure.SilenceSegmenter import segmentBySilence
from tests._audio_helpers import SR, synthesizeHarmonicTone


def _makePulseTrain(
    bpm: float,
    beatsPerBar: int,
    nBars: int,
    sr: int = SR,
) -> np.ndarray:
    """Create a clear rhythmic pulse signal with accented downbeats for tempo & meter testing."""
    secPerBeat = 60.0 / bpm
    totalBeats = beatsPerBar * nBars
    totalSec = totalBeats * secPerBeat + 0.25
    audio = np.zeros(int(round(totalSec * sr)), dtype=np.float32)

    for b in range(totalBeats):
        isDownbeat = (b % beatsPerBar) == 0
        midi = 60 if isDownbeat else 67
        amp = 0.45 if isDownbeat else 0.16
        tone = synthesizeHarmonicTone(
            midiPitch=midi,
            durationSec=min(0.18, secPerBeat * 0.45),
            sr=sr,
            amplitude=amp,
            attackSec=0.005,
            releaseSec=0.05,
        )
        i0 = int(round(b * secPerBeat * sr))
        i1 = min(len(audio), i0 + len(tone))
        audio[i0:i1] += tone[: i1 - i0]
    return audio


def _synthChordProgression(chords: list[tuple[int, ...]], durSec: float = 1.0) -> np.ndarray:
    """Synthesize a harmonic chord sequence using vectorized np.sum(..., axis=0)."""
    segments = [
        np.sum([synthesizeHarmonicTone(p, durSec, sr=SR, amplitude=0.12) for p in chord], axis=0).astype(np.float32)
        for chord in chords
    ]
    return np.concatenate(segments)


def test_presets_load_cleanly() -> None:
    chamber = loadPreset("chamber_strings")
    orchestra = loadPreset("full_orchestra")
    piano = loadPreset("solo_piano")

    assert len(chamber.instruments) == 4, f"Expected 4 chamber_strings instruments, got {len(chamber.instruments)}"
    assert [i.id for i in chamber.instruments] == ["violin", "viola", "cello", "contrabass"]
    assert len(orchestra.instruments) == 13, f"Expected 13 full_orchestra instruments, got {len(orchestra.instruments)}"
    assert orchestra.byId("timpani").family == "percussion"
    assert [i.id for i in piano.instruments] == ["piano_rh", "piano_lh"], (
        f"Unexpected solo_piano instruments: {[i.id for i in piano.instruments]}"
    )

    presetFiles = sorted(PRESETS_DIR.glob("*.json"))
    assert len(presetFiles) >= 3, f"Expected >= 3 preset JSON files in {PRESETS_DIR}, got {len(presetFiles)}"
    for pFile in presetFiles:
        preset = loadPreset(pFile.stem)
        ids = [inst.id for inst in preset.instruments]
        assert len(ids) == len(set(ids)), f"Duplicate instrument IDs in {pFile.name}: {ids}"
        for inst in preset.instruments:
            assert 21 <= inst.midiMin < inst.midiMax <= 108, (
                f"Invalid MIDI range for {pFile.stem}/{inst.id}: [{inst.midiMin}, {inst.midiMax}]"
            )

    with pytest.raises((FileNotFoundError, KeyError, ValueError)):
        loadPreset("nonexistent_preset_xyz")


@pytest.mark.live_ffmpeg
def test_ffmpeg_probe_decode_slice_and_mp4(tmp_path: Path, ffmpeg_bin: Path) -> None:
    # Two-tone signal: 440 Hz (A4) in [0.0..0.5 s], 880 Hz (A5) in [0.5..3.0 s]
    tone440 = synthesizeHarmonicTone(69, durationSec=0.5, sr=SR, amplitude=0.3, harmonics=(1.0,))
    tone880 = synthesizeHarmonicTone(81, durationSec=2.5, sr=SR, amplitude=0.3, harmonics=(1.0,))
    twoTone = np.concatenate([tone440, tone880])
    wavPath = tmp_path / "tone.wav"
    sf.write(str(wavPath), twoTone, SR)

    meta = probeAudio(wavPath, ffmpegPath=ffmpeg_bin)
    assert abs(meta.durationSec - 3.0) < 0.05, f"Unexpected probed duration: {meta.durationSec}"
    assert meta.sampleRate == SR, f"Unexpected probed sampleRate: {meta.sampleRate}"
    assert meta.channels == 1, f"Unexpected probed channels: {meta.channels}"

    # Mux into an actual .mp4 container via FFmpeg with mandatory timeout=60
    mp4Path = tmp_path / "tone.mp4"
    res = subprocess.run(
        [
            str(ffmpeg_bin),
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(wavPath),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(mp4Path),
        ],
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert res.returncode == 0 and mp4Path.exists(), f"FFmpeg mux failed (rc={res.returncode}): {res.stderr!r}"

    pcm, sr = decodeAudio(mp4Path, sampleRate=SR, ffmpegPath=ffmpeg_bin)
    assert sr == SR, f"Decoded sr mismatch: {sr}"
    assert pcm.dtype == np.float32, f"Decoded dtype mismatch: {pcm.dtype}"
    assert abs(len(pcm) / float(SR) - 3.0) < 0.15, f"Decoded duration mismatch: {len(pcm) / float(SR):.3f}s"
    assert float(np.sqrt(np.mean(pcm**2))) > 0.05, "Decoded PCM RMS too low"

    sliceWav = tmp_path / "slice.wav"
    exportSlice(mp4Path, sliceWav, startSec=0.5, endSec=2.0, sampleRate=SR, ffmpegPath=ffmpeg_bin)
    sPcm, sSr = decodeAudio(sliceWav, sampleRate=SR, ffmpegPath=ffmpeg_bin)
    assert sSr == SR, f"Sliced sr mismatch: {sSr}"
    assert abs(len(sPcm) / float(SR) - 1.5) < 0.12, f"Sliced duration mismatch: {len(sPcm) / float(SR):.3f}s"
    sliceRms = float(np.sqrt(np.mean(sPcm**2)))
    assert sliceRms > 0.05, f"Sliced audio appears silent: RMS={sliceRms:.5f}"

    # Verify FFT of sliced [0.5..2.0 s] region is dominated by 880 Hz (not 440 Hz!)
    spec = np.abs(np.fft.rfft(sPcm * np.hanning(len(sPcm))))
    freqs = np.fft.rfftfreq(len(sPcm), d=1.0 / float(SR))
    peakHz = float(freqs[int(np.argmax(spec))])
    assert abs(peakHz - 880.0) <= 15.0, f"exportSlice FFT peak={peakHz:.1f} Hz (expected ~880 Hz, not 440 Hz)"


def test_silence_segmenter_splits_two_movements() -> None:
    mvt1 = synthesizeHarmonicTone(60, durationSec=2.5, sr=SR, amplitude=0.25)
    silence = np.zeros(int(round(2.0 * SR)), dtype=np.float32)  # 2.0 s >= 1.5 s pause
    mvt2 = synthesizeHarmonicTone(67, durationSec=2.5, sr=SR, amplitude=0.25)
    combined = np.concatenate([mvt1, silence, mvt2])

    segs = segmentBySilence(combined, SR, minSilenceSec=1.5, thresholdDbfs=-50.0)
    assert len(segs) == 2, f"Expected 2 movements for 2.0s silence, got {segs}"
    assert segs[0][0] < 0.15 and 2.3 <= segs[0][1] <= 2.65, f"Unexpected seg0 bounds: {segs[0]}"
    assert 4.35 <= segs[1][0] <= 4.65 and segs[1][1] >= 6.85, f"Unexpected seg1 bounds: {segs[1]}"

    # Short pause (1.0 s < 1.5 s) MUST remain 1 continuous segment
    shortGap = np.zeros(int(round(1.0 * SR)), dtype=np.float32)
    segsShort = segmentBySilence(np.concatenate([mvt1, shortGap, mvt2]), SR, minSilenceSec=1.5, thresholdDbfs=-50.0)
    assert len(segsShort) == 1, f"Short 1.0s gap (<1.5s) wrongly split into {segsShort}"

    # Low noise floor (-58 dBFS, >50 dB below -3.5 dBFS movements) MUST still split cleanly into 2 movements
    rng = np.random.default_rng(42)
    mvtLoud1 = synthesizeHarmonicTone(60, durationSec=2.5, sr=SR, amplitude=0.95, harmonics=(1.0,))
    mvtLoud2 = synthesizeHarmonicTone(67, durationSec=2.5, sr=SR, amplitude=0.95, harmonics=(1.0,))
    noiseAmp = 10.0 ** (-58.0 / 20.0)
    noisyPause = rng.normal(0.0, noiseAmp, size=int(round(2.0 * SR))).astype(np.float32)
    segsNoisy = segmentBySilence(
        np.concatenate([mvtLoud1, noisyPause, mvtLoud2]), SR, minSilenceSec=1.5, thresholdDbfs=-50.0
    )
    assert len(segsNoisy) == 2, f"Failed to split across -58 dBFS noise floor: {segsNoisy}"

    # Stereo 2D input (2, N) MUST also split cleanly into 2 movements
    stereo = np.stack([combined, combined], axis=0)
    segsStereo = segmentBySilence(stereo, SR, minSilenceSec=1.5, thresholdDbfs=-50.0)
    assert len(segsStereo) == 2, f"Stereo 2D segmentation failed: {segsStereo}"


def test_tempo_meter_and_overlapping_windows() -> None:
    audio34 = _makePulseTrain(bpm=108.0, beatsPerBar=3, nBars=8)
    bpm, num, den, beats = estimateTempoAndMeter(audio34, SR)
    assert 100.0 <= bpm <= 116.0, f"Expected 3/4 BPM in [100, 116], got {bpm:.2f}"
    assert num == 3 and den == 4, f"Expected 3/4 meter, got {num}/{den}"
    assert len(beats) >= 16, f"Expected >= 16 beats for 8 bars of 3/4, got {len(beats)}"
    beatBpm = 60.0 / float(np.median(np.diff(beats)))
    assert abs(beatBpm - bpm) <= 5.0, f"Beat-interval BPM {beatBpm:.2f} desynced from tempo {bpm:.2f}"

    audio44 = _makePulseTrain(bpm=100.0, beatsPerBar=4, nBars=6)
    bpm4, num4, den4, beats4 = estimateTempoAndMeter(audio44, SR)
    assert 92.0 <= bpm4 <= 108.0, f"Expected 4/4 BPM in [92, 108], got {bpm4:.2f}"
    assert num4 == 4 and den4 == 4, f"Expected 4/4 meter, got {num4}/{den4}"
    beatBpm4 = 60.0 / float(np.median(np.diff(beats4)))
    assert abs(beatBpm4 - bpm4) <= 5.0, f"4/4 beat-interval BPM {beatBpm4:.2f} desynced from tempo {bpm4:.2f}"

    # FX48 half-open 1-indexed unit span labels for 3/4, bounded <= segmentEndSec=6.0
    windows = buildOverlappingWindows(
        segmentStartSec=0.0,
        segmentEndSec=6.0,
        tempoBpm=120.0,
        timeSigNum=3,
        timeSigDen=4,
        hopBeats=1,
    )
    assert len(windows) >= 5, f"Expected >= 5 windows, got {len(windows)}"
    assert windows[0].label == "1/4-4/4", f"Unexpected window[0] label: {windows[0].label}"
    assert windows[1].label == "2/4-5/4", f"Unexpected window[1] label: {windows[1].label}"
    assert windows[2].label == "3/4-6/4", f"Unexpected window[2] label: {windows[2].label}"
    assert abs(windows[1].startSec - 0.5) < 1e-3, f"Unexpected window[1].startSec: {windows[1].startSec}"
    assert windows[-1].endSec <= 6.0, f"Last window exceeded segmentEndSec=6.0: {windows[-1]}"

    # Non-integer truncated segment & 6/8 denominator scaling (FX48)
    winTrunc = buildOverlappingWindows(0.0, 1.2, tempoBpm=120.0, timeSigNum=3, timeSigDen=4, hopBeats=1)
    assert winTrunc[0].endSec == 1.2 and abs(winTrunc[0].endBeat - 2.4) < 1e-3, f"Truncated window mismatch: {winTrunc[0]}"
    win68 = buildOverlappingWindows(0.0, 3.0, tempoBpm=120.0, timeSigNum=6, timeSigDen=8, hopBeats=1)
    assert win68[0].label == "1/8-7/8" and win68[-1].endSec <= 3.0, f"6/8 window mismatch: {win68[0]}, {win68[-1]}"


def test_key_detection_major_and_minor() -> None:
    # C major: C - F - G - C
    segCmaj = _synthChordProgression([(48, 52, 55, 60), (53, 57, 60, 65), (55, 59, 62, 67), (48, 52, 55, 60)])
    tonic, mode, fifths, conf = detectKey(segCmaj, SR)
    assert (tonic, mode, fifths) == ("C", "major", 0), f"Expected C major (0), got {(tonic, mode, fifths, conf)}"
    assert conf > 0.5, f"Low confidence for C major: {conf}"

    # G minor: Gm - Cm - D7 - Gm
    segGmin = _synthChordProgression([(43, 46, 50, 55), (48, 51, 55, 60), (50, 54, 57, 60), (43, 46, 50, 55)])
    tonicM, modeM, fifthsM, confM = detectKey(segGmin, SR)
    assert (tonicM, modeM, fifthsM) == ("G", "minor", -2), f"Expected G minor (-2), got {(tonicM, modeM, fifthsM, confM)}"
    assert confM > 0.5, f"Low confidence for G minor: {confM}"

    # Relative minor of C major — A minor: Am - Dm - E7 - Am
    segAmin = _synthChordProgression([(45, 48, 52, 57), (50, 53, 57, 62), (52, 56, 59, 62), (45, 48, 52, 57)])
    tonicA, modeA, fifthsA, confA = detectKey(segAmin, SR)
    assert (tonicA, modeA, fifthsA) == ("A", "minor", 0), f"Expected A minor (0), got {(tonicA, modeA, fifthsA, confA)}"
    assert confA > 0.5, f"Low confidence for A minor: {confA}"

    # Sharp major — D major: D - G - A7 - D
    segDmaj = _synthChordProgression([(50, 54, 57, 62), (55, 59, 62, 67), (57, 61, 64, 67), (50, 54, 57, 62)])
    tonicD, modeD, fifthsD, confD = detectKey(segDmaj, SR)
    assert (tonicD, modeD, fifthsD) == ("D", "major", 2), f"Expected D major (+2), got {(tonicD, modeD, fifthsD, confD)}"
    assert confD > 0.5, f"Low confidence for D major: {confD}"

    # Sharp minor — F# minor: F#m - Bm - C#7 - F#m
    segFsMin = _synthChordProgression([(42, 45, 49, 54), (47, 50, 54, 59), (49, 53, 56, 59), (42, 45, 49, 54)])
    tonicF, modeF, fifthsF, confF = detectKey(segFsMin, SR)
    assert (tonicF, modeF, fifthsF) == ("F#", "minor", 3), (
        f"Expected F# minor (+3), got {(tonicF, modeF, fifthsF, confF)}"
    )
    assert confF > 0.5, f"Low confidence for F# minor: {confF}"

    # White noise must return finite low confidence without crashing/NaN
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.05, size=2 * SR).astype(np.float32)
    tonicN, modeN, _, confN = detectKey(noise, SR)
    assert isinstance(tonicN, str) and modeN in ("major", "minor"), f"Invalid noise key result: {(tonicN, modeN)}"
    assert math.isfinite(confN) and 0.0 <= confN < 0.65, f"Unexpected noise key confidence: {confN}"


def test_analyze_structure_full_pipeline(tmp_path: Path) -> None:
    seg1 = _makePulseTrain(bpm=100.0, beatsPerBar=4, nBars=4)
    gap = np.zeros(int(round(1.8 * SR)), dtype=np.float32)
    seg2 = _makePulseTrain(bpm=100.0, beatsPerBar=3, nBars=6)
    full = np.concatenate([seg1, gap, seg2])
    smap = analyzeStructure(full, SR, sourcePath=tmp_path / "dummy.wav", cfg=StructureConfig())

    assert len(smap.segments) == 2, f"Expected 2 segments, got {len(smap.segments)}"
    s0, s1 = smap.segments[0], smap.segments[1]
    assert s0.windows and s1.windows, "Expected non-empty overlapping beat windows on both segments"
    assert 92.0 <= s0.tempoBpm <= 108.0, f"Segment 0 tempo out of range [92, 108]: {s0.tempoBpm:.2f}"
    assert 92.0 <= s1.tempoBpm <= 108.0, f"Segment 1 tempo out of range [92, 108]: {s1.tempoBpm:.2f}"
    assert s0.timeSigNum == 4 and s0.timeSigDen == 4, f"Segment 0 expected 4/4, got {s0.timeSigNum}/{s0.timeSigDen}"
    assert s1.timeSigNum == 3 and s1.timeSigDen == 4, f"Segment 1 expected 3/4, got {s1.timeSigNum}/{s1.timeSigDen}"
    assert len(s0.beatTimesSec) >= 12, f"Segment 0 expected >= 12 beats, got {len(s0.beatTimesSec)}"
    assert len(s1.beatTimesSec) >= 12, f"Segment 1 expected >= 12 beats, got {len(s1.beatTimesSec)}"
    assert s1.startSec > s0.endSec + 1.4, (
        f"Segment gap too small: seg0.endSec={s0.endSec:.3f}, seg1.startSec={s1.startSec:.3f}"
    )


def test_rf2b2_08_analyze_structure_populates_global_beats_and_key_confidence(tmp_path: Path) -> None:
    """[RF2B2-08] StructureMap.beatTimesSec aggregates sorted segment beats & globalKeyConfidence mirrors primary."""
    seg1 = _makePulseTrain(bpm=100.0, beatsPerBar=4, nBars=4)
    gap = np.zeros(int(round(1.8 * SR)), dtype=np.float32)
    seg2 = _makePulseTrain(bpm=100.0, beatsPerBar=3, nBars=6)
    smap = analyzeStructure(np.concatenate([seg1, gap, seg2]), SR, sourcePath=tmp_path / "rf2b2_08.wav", cfg=StructureConfig())
    expectedBeats = sorted(bt for s in smap.segments for bt in s.beatTimesSec)
    primary = max(smap.segments, key=lambda s: s.durationSec)
    assert len(expectedBeats) >= 24
    assert smap.beatTimesSec == expectedBeats, f"StructureMap.beatTimesSec empty/unsynced: len={len(smap.beatTimesSec)}"
    assert smap.globalKeyConfidence == pytest.approx(primary.keyConfidence, abs=1e-6)
