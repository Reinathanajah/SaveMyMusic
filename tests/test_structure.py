from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from engine.Config import StructureConfig, loadPreset
from engine.ingress.FFmpegLoader import decodeAudio, exportSlice, probeAudio
from engine.structure import analyzeStructure
from engine.structure.KeyDetector import detectKey
from engine.structure.MeterTempo import buildOverlappingWindows, estimateTempoAndMeter
from engine.structure.SilenceSegmenter import segmentBySilence
from tests.conftest import SR, synthesizeHarmonicTone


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


def test_presets_load_cleanly() -> None:
    chamber = loadPreset("chamber_strings")
    orchestra = loadPreset("full_orchestra")
    assert len(chamber.instruments) == 4
    assert [i.id for i in chamber.instruments] == ["violin", "viola", "cello", "contrabass"]
    assert len(orchestra.instruments) == 13
    assert orchestra.byId("timpani").family == "percussion"


def test_ffmpeg_probe_decode_slice_and_mp4(tmp_path: Path, ffmpeg_bin: Path) -> None:
    tone = synthesizeHarmonicTone(69, durationSec=3.0, sr=SR, amplitude=0.3)
    wavPath = tmp_path / "tone.wav"
    sf.write(str(wavPath), tone, SR)

    meta = probeAudio(wavPath, ffmpegPath=ffmpeg_bin)
    assert abs(meta.durationSec - 3.0) < 0.05
    assert meta.sampleRate == SR
    assert meta.channels == 1

    # Mux into an actual .mp4 container via FFmpeg to verify video-audio ingress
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
    )
    assert res.returncode == 0 and mp4Path.exists()

    pcm, sr = decodeAudio(mp4Path, sampleRate=SR, ffmpegPath=ffmpeg_bin)
    assert sr == SR
    assert pcm.dtype == np.float32
    assert abs(len(pcm) / float(SR) - 3.0) < 0.15
    assert float(np.sqrt(np.mean(pcm**2))) > 0.05

    sliceWav = tmp_path / "slice.wav"
    exportSlice(mp4Path, sliceWav, startSec=0.5, endSec=2.0, sampleRate=SR, ffmpegPath=ffmpeg_bin)
    sPcm, sSr = decodeAudio(sliceWav, sampleRate=SR, ffmpegPath=ffmpeg_bin)
    assert sSr == SR
    assert abs(len(sPcm) / float(SR) - 1.5) < 0.12


def test_silence_segmenter_splits_two_movements() -> None:
    mvt1 = synthesizeHarmonicTone(60, durationSec=2.5, sr=SR, amplitude=0.25)
    silence = np.zeros(int(round(2.0 * SR)), dtype=np.float32)  # 2.0 s >= 1.5 s pause
    mvt2 = synthesizeHarmonicTone(67, durationSec=2.5, sr=SR, amplitude=0.25)
    combined = np.concatenate([mvt1, silence, mvt2])

    segs = segmentBySilence(combined, SR, minSilenceSec=1.5, thresholdDbfs=-50.0)
    assert len(segs) == 2
    assert segs[0][0] < 0.15 and 2.3 <= segs[0][1] <= 2.65
    assert 4.35 <= segs[1][0] <= 4.65 and segs[1][1] >= 6.85


def test_tempo_meter_and_overlapping_windows() -> None:
    audio34 = _makePulseTrain(bpm=108.0, beatsPerBar=3, nBars=8)
    bpm, num, den, beats = estimateTempoAndMeter(audio34, SR)
    assert 100.0 <= bpm <= 116.0
    assert num == 3 and den == 4
    assert len(beats) >= 16

    windows = buildOverlappingWindows(
        segmentStartSec=0.0,
        segmentEndSec=6.0,
        tempoBpm=120.0,
        timeSigNum=3,
        timeSigDen=4,
        hopBeats=1,
    )
    assert len(windows) >= 5
    assert windows[0].label == "1/4-4/4"
    assert windows[1].label == "2/4-5/4"
    assert windows[2].label == "3/4-6/4"
    assert abs(windows[1].startSec - 0.5) < 1e-3


def test_key_detection_major_and_minor() -> None:
    # C major chord progression: C - F - G - C
    chordsCmaj = [(48, 52, 55, 60), (53, 57, 60, 65), (55, 59, 62, 67), (48, 52, 55, 60)]
    segCmaj = np.concatenate(
        [
            sum(synthesizeHarmonicTone(p, 1.0, sr=SR, amplitude=0.12) for p in chord)
            for chord in chordsCmaj
        ]
    )
    tonic, mode, fifths, conf = detectKey(segCmaj, SR)
    assert tonic == "C" and mode == "major" and fifths == 0
    assert conf > 0.5

    # G minor chord progression: Gm - Cm - D7 - Gm
    chordsGmin = [(43, 46, 50, 55), (48, 51, 55, 60), (50, 54, 57, 60), (43, 46, 50, 55)]
    segGmin = np.concatenate(
        [
            sum(synthesizeHarmonicTone(p, 1.0, sr=SR, amplitude=0.12) for p in chord)
            for chord in chordsGmin
        ]
    )
    tonicM, modeM, fifthsM, confM = detectKey(segGmin, SR)
    assert tonicM == "G" and modeM == "minor" and fifthsM == -2
    assert confM > 0.5


def test_analyze_structure_full_pipeline(tmp_path: Path) -> None:
    seg1 = _makePulseTrain(bpm=100.0, beatsPerBar=4, nBars=4)
    gap = np.zeros(int(round(1.8 * SR)), dtype=np.float32)
    seg2 = _makePulseTrain(bpm=100.0, beatsPerBar=3, nBars=6)
    full = np.concatenate([seg1, gap, seg2])
    smap = analyzeStructure(full, SR, sourcePath=tmp_path / "dummy.wav", cfg=StructureConfig())
    assert len(smap.segments) == 2
    assert smap.segments[0].windows
    assert smap.segments[1].windows
