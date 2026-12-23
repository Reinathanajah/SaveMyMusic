"""
Sprint 4 Isolated Verification (`S4`: F01 Lead-In Alignment + F14 Exact Fermata & Tempo Realization).
Splits pure synthetic unit checks from `@pytest.mark.live_assets` (Kissin audio) and `@pytest.mark.live_ms4`.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pretty_midi
import pytest

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import ExportConfig, loadPreset
from engine.export.MusicXMLWriter import (
    MUSESCORE_FERMATA_STRETCH,
    computeTokenEffectiveTempo,
    writeMusicxmlScore,
)
from engine.ingress.FFmpegLoader import alignAudioToLeadIn, decodeAudio, detectAudioLeadInSec
from engine.Schema import (
    CandidateNoteGraph,
    FormMarkerEvent,
    NoteEvent,
    QuantizedSlot,
    TempoChangeEvent,
)
from tests._xml_helpers import auditMusicxmlDurationConservation, parseXmlRootNoNs

ROOT = Path(__file__).resolve().parents[1]

_BEAT_BPMS: list[float] = [
    58.0, 56.0, 54.0, 52.0,       # Bar 1
    50.0, 46.0, 40.0, 32.0,       # Bar 2
    45.0, 44.0, 42.0, 30.0,       # Bar 3 (8th fermata on beat 4.5)
    48.0, 44.0, 36.0, 26.56,      # Bar 4 (quarter fermata on beat 4)
    125.81, 120.0, 48.0, 36.0,    # Bar 5 (half fermata on beats 3-4)
    124.0, 124.0, 124.0, 124.0,   # Bar 6
]


def _divToAnalyticalSec(div: int, beatBpms: list[float], divisions: int = 24) -> float:
    """Map an absolute division index to exact cumulative seconds under `beatBpms`."""
    beatIdx = div // divisions
    remFrac = (div % divisions) / float(divisions)
    tSec = sum(60.0 / b for b in beatBpms[: min(beatIdx, len(beatBpms))])
    if remFrac > 0.0 and beatIdx < len(beatBpms):
        tSec += remFrac * (60.0 / beatBpms[beatIdx])
    return round(tSec, 6)


def _hasPos0TempoCollision(measure) -> bool:
    """Track measure division cursor including <forward> & <backup> (Staff-1 pass only)."""
    pos = 0
    dirT = 0
    bareT = 0
    for ch in measure:
        if ch.tag == "backup":
            break
        if ch.tag == "sound" and "tempo" in ch.attrib and pos == 0:
            bareT += 1
        elif ch.tag == "direction" and pos == 0 and ch.find("sound[@tempo]") is not None:
            dirT += 1
        elif ch.tag == "forward":
            pos += int(ch.findtext("duration", "0"))
        elif ch.tag == "note" and ch.find("chord") is None and ch.find("grace") is None:
            pos += int(ch.findtext("duration", "0"))
    return dirT > 0 and bareT > 0


def _buildS4SixBarGraph() -> tuple[CandidateNoteGraph, list[float]]:
    targetBarStarts = [0.0]
    for bI in range(0, len(_BEAT_BPMS), 4):
        targetBarStarts.append(targetBarStarts[-1] + sum(60.0 / b for b in _BEAT_BPMS[bI : bI + 4]))

    slots: list[QuantizedSlot] = [
        # Bar 1: 4 quarters
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=0, endDiv=24, velocity=70),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=24, endDiv=48, velocity=70),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=48, endDiv=72, velocity=70),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=65, startDiv=72, endDiv=96, velocity=70),
        # Bar 2: quarter, quarter, HALF (beats 3-4)
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=96, endDiv=120, velocity=72),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=120, endDiv=144, velocity=72),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=144, endDiv=192, velocity=72),
        # Bar 3: dotted half (0..72), eighth (72..84), eighth fermata (84..96)
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=67, startDiv=192, endDiv=264, velocity=74),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=65, startDiv=264, endDiv=276, velocity=74),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=276, endDiv=288, velocity=74),
        # Bar 4: 4 quarters on BOTH RH & LH, quarter fermata at beat 4
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=288, endDiv=312, velocity=76),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=312, endDiv=336, velocity=76),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=336, endDiv=360, velocity=76),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=62, startDiv=360, endDiv=384, velocity=68),
        QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=36, startDiv=288, endDiv=312, velocity=72),
        QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=41, startDiv=312, endDiv=336, velocity=72),
        QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=36, startDiv=336, endDiv=360, velocity=72),
        QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=35, startDiv=360, endDiv=384, velocity=66),
        # Bar 5: Allegro 128 printed, half note + HALF FERMATA
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=101, startDiv=384, endDiv=432, velocity=96),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=93, startDiv=432, endDiv=480, velocity=90),
        QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=33, startDiv=384, endDiv=432, velocity=88),
        # Bar 6: Marker note C6
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=84, startDiv=480, endDiv=576, velocity=88),
    ]

    # Physically aligned NoteEvent onsetSec/offsetSec matching targetBarStarts (~28.744s total!)
    notes = [
        NoteEvent(
            instrumentId=s.instrumentId,
            midiPitch=s.midiPitch,
            onsetSec=_divToAnalyticalSec(s.startDiv, _BEAT_BPMS),
            offsetSec=_divToAnalyticalSec(s.endDiv, _BEAT_BPMS),
            velocity=s.velocity,
        )
        for s in slots
    ]
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=targetBarStarts[-1],
        tempoBpm=55.0,
        timeSigNum=4,
        timeSigDen=4,
        keyFifths=0,
        keyMode="minor",
        leadInSec=0.7300,
        notes=notes,
        quantizedSlots=slots,
        beatTemposBpm=_BEAT_BPMS,
        tempoChanges=[
            TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=42.0, label="Lento"),
            TempoChangeEvent(measureNumber=5, timeSec=targetBarStarts[4], tempoBpm=128.0, label="Allegro"),
        ],
        formMarkers=[
            FormMarkerEvent(measureNumber=3, markerType="fermata", placement="right"),
            FormMarkerEvent(measureNumber=4, markerType="fermata", placement="right"),
            FormMarkerEvent(measureNumber=5, markerType="fermata", placement="right"),
            FormMarkerEvent(measureNumber=5, markerType="double_barline", placement="left"),
            FormMarkerEvent(measureNumber=6, markerType="final_barline", placement="right"),
        ],
    )
    return graph, targetBarStarts


def test_f01_lead_in_detection_synthetic() -> None:
    """FX135.1: Pure synthetic F01 lead-in detection & alignAudioToLeadIn signal-content/no-alias check."""
    sr = 44100
    tArr = np.arange(sr * 2, dtype=np.float64) / float(sr)

    # 1. Immediate-start 440 Hz tone -> lead-in ~0.0s; silent zero buffer -> 0.0s
    sigImm = (0.35 * np.sin(2.0 * np.pi * 440.0 * tArr)).astype(np.float32)
    liImm = detectAudioLeadInSec(sigImm, sr)
    assert liImm <= 0.010, f"Immediate-start lead_in should be ~0.0s, got {liImm:.4f}s"
    assert detectAudioLeadInSec(np.zeros(sr, dtype=np.float32), sr) == 0.0, "Silent audio must yield 0.0s lead-in"

    # 2. 0.500s 45 Hz rumble (-41.4 dBFS RMS / -38.4 dBFS peak) + 330 Hz E4 onset at 0.500s
    sig500 = (0.012 * np.sin(2.0 * np.pi * 45.0 * tArr)).astype(np.float64)
    n0 = int(round(0.500 * sr))
    sig500[n0:] += 0.30 * np.sin(2.0 * np.pi * 329.63 * tArr[: len(tArr) - n0])
    sigArr = sig500.astype(np.float32)
    origSnapshot = sigArr.copy()

    li500 = detectAudioLeadInSec(sigArr, sr)
    assert abs(li500 - 0.500) <= 0.012, f"0.500s synthetic lead_in err > 12ms: got {li500:.4f}s"

    trimmed = alignAudioToLeadIn(sigArr, sr, li500)
    assert len(trimmed) < len(sigArr), "alignAudioToLeadIn failed to shorten array"
    assert abs((len(sigArr) - len(trimmed)) / float(sr) - li500) <= 0.001, "Sample trim count mismatch"
    # Verify signal content: leading 0..20ms of trimmed MUST carry the 330 Hz E4 onset (not 0.012 rumble!)
    leadPeak = float(np.max(np.abs(trimmed[: int(0.020 * sr)])))
    assert leadPeak > 0.15, f"alignAudioToLeadIn trimmed wrong end: 0..20ms peak={leadPeak:.4f} (expected >0.15)"
    # Verify non-aliasing (returned array does not share memory with caller input)
    assert not np.shares_memory(trimmed, sigArr), "alignAudioToLeadIn returned an aliased view instead of a copy"
    trimmed[0] = 9.0
    assert np.array_equal(sigArr, origSnapshot), "Mutating trimmed audio corrupted caller input array"


@pytest.mark.live_assets
def test_f01_lead_in_detection_kissin_live() -> None:
    """FX135.1: Live Kissin M4A rejects 0.215s room rumble and locks onto E4 attack (~0.73s)."""
    kissinPath = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind_kissin" / "live_recording.m4a"
    assert kissinPath.exists(), f"Missing Kissin benchmark: {kissinPath}"
    yK, srK = decodeAudio(kissinPath, sampleRate=44100)
    liK = detectAudioLeadInSec(yK, srK)
    assert 0.68 <= liK <= 0.76, f"Kissin lead_in must reject 0.215s rumble and hit ~0.73s, got {liK:.4f}s"


def test_compute_token_effective_tempo_and_fermata_stretch() -> None:
    """FX135.1 (F-06): Direct analytical unit verification of computeTokenEffectiveTempo & MUSESCORE_FERMATA_STRETCH."""
    assert math.isclose(MUSESCORE_FERMATA_STRETCH, 2.0, abs_tol=1e-9), (
        f"Unexpected MUSESCORE_FERMATA_STRETCH={MUSESCORE_FERMATA_STRETCH}"
    )
    # Single beat at 60 BPM
    assert computeTokenEffectiveTempo(0, 24, {0: 60.0}) == 60.0
    # 2-beat half note spanning 40 BPM + 60 BPM -> exact harmonic mean = 2 / (1/40 + 1/60) = 48.0 BPM
    assert computeTokenEffectiveTempo(0, 48, {0: 40.0, 24: 60.0}) == 48.0
    # Quarter fermata at 40 BPM -> compensated 2x to 80.0 BPM so MS4 2x stretch plays exact 1.5s
    assert computeTokenEffectiveTempo(0, 24, {0: 40.0}, isFermata=True) == 80.0
    # Non-positive durDivs & empty tempo map fall back cleanly to clamped fallbackBpm
    assert computeTokenEffectiveTempo(0, 0, {0: 40.0}, fallbackBpm=92.0) == 92.0
    assert computeTokenEffectiveTempo(0, 24, {}, fallbackBpm=88.0) == 88.0


def test_f14_musicxml_tempo_fermata_and_forward_collision_unit(tmp_path: Path) -> None:
    """FX135.2: Pure XML unit test for aligned durations, lead-in metadata, fermatas, barlines, & <forward> cursor."""
    preset = loadPreset("solo_piano")
    graph, targetBarStarts = _buildS4SixBarGraph()
    maxNoteEnd = max(n.offsetSec for n in graph.notes)
    assert math.isclose(maxNoteEnd, targetBarStarts[-1], abs_tol=1e-3), (
        f"NoteEvent timeline ({maxNoteEnd:.3f}s) misaligned with targetBarStarts[-1] ({targetBarStarts[-1]:.3f}s)"
    )

    xmlPath = tmp_path / "s4_unit_verify.musicxml"
    writeMusicxmlScore(
        graph=graph,
        preset=preset,
        outMusicxml=xmlPath,
        title="S4 Timing & Fermata Unit Verify",
        exportCfg=ExportConfig(applyMusescoreMixerAdapter=False),
    )
    audit = auditMusicxmlDurationConservation(xmlPath)
    assert audit["durErr"] == 0, f"MusicXML duration conservation failed: {audit['errors']}"

    root = parseXmlRootNoNs(xmlPath)
    mf = root.find("./identification/miscellaneous/miscellaneous-field[@name='savemymusic:lead-in-sec']")
    assert mf is not None and mf.text is not None and abs(float(mf.text) - 0.73) < 1e-4, (
        f"Missing or invalid lead-in-sec metadata: {mf.text if mf is not None else None}"
    )

    measures = root.findall("part")[0].findall("measure")
    assert len(measures) == 6, f"Expected 6 measures, got {len(measures)}"
    for m in measures:
        assert not _hasPos0TempoCollision(m), f"Bar {m.attrib['number']} has pos=0 tempo collision"

    # Verify fermatas in bars 3, 4, 5 and double/final barlines
    fermBars = [int(m.attrib["number"]) for m in measures if m.findall(".//fermata")]
    assert fermBars == [3, 4, 5], f"Expected fermatas in bars [3, 4, 5], got {fermBars}"
    barStyles = [bs.text for bs in root.findall(".//barline/bar-style")]
    assert "light-light" in barStyles and "light-heavy" in barStyles, f"Missing double/final barlines: {barStyles}"


def test_pos0_tempo_collision_tracks_forward_and_backup() -> None:
    """FX135.2 (F-02): <forward> advances cursor past pos=0 and <backup> separates Staff-2 pass."""
    forwardMeasure = parseXmlRootNoNs(
        "<measure number='1'>"
        "<direction><sound tempo='42'/></direction>"
        "<forward><duration>24</duration></forward>"
        "<sound tempo='56'/>"
        "</measure>"
    )
    assert not _hasPos0TempoCollision(forwardMeasure), "<forward> cursor failed to advance past pos=0!"
    collidingMeasure = parseXmlRootNoNs(
        "<measure number='1'>"
        "<direction><sound tempo='42'/></direction>"
        "<sound tempo='56'/>"
        "</measure>"
    )
    assert _hasPos0TempoCollision(collidingMeasure), "True pos=0 collision was not detected!"


@pytest.mark.live_ms4
def test_f14_exact_musescore4_tempo_and_fermata_realization(tmp_path: Path) -> None:
    """FX135.2: Live MuseScore 4 MIDI verification of 6/6 bar arrival times and exact bar-start pitches."""
    preset = loadPreset("solo_piano")
    graph, targetBarStarts = _buildS4SixBarGraph()
    xmlPath = tmp_path / "s4_live_verify.musicxml"
    midPath = tmp_path / "s4_live_verify.mid"
    writeMusicxmlScore(
        graph=graph,
        preset=preset,
        outMusicxml=xmlPath,
        title="S4 Timing & Fermata Live Verification",
        exportCfg=ExportConfig(applyMusescoreMixerAdapter=False),
    )

    runMusescoreBatch([(xmlPath, midPath)])
    assert midPath.exists() and midPath.stat().st_size > 0, f"MuseScore 4 failed to write MIDI at {midPath}"
    pm = pretty_midi.PrettyMIDI(str(midPath))
    rhNotes = sorted(
        [n for inst in pm.instruments for n in inst.notes if n.pitch >= 60],
        key=lambda x: x.start,
    )
    barNoteIndices = [0, 4, 7, 10, 14, 16]
    expectedBarPitches = [64, 64, 67, 64, 101, 84]
    assert len(rhNotes) == 17, f"Expected exactly 17 RH notes, got {len(rhNotes)}"
    actualBarPitches = [rhNotes[i].pitch for i in barNoteIndices]
    assert actualBarPitches == expectedBarPitches, (
        f"Bar-start pitch mismatch: got {actualBarPitches}, expected {expectedBarPitches}"
    )

    for barI, nI in enumerate(barNoteIndices):
        actualT = float(rhNotes[nI].start)
        targetT = float(targetBarStarts[barI])
        errMs = abs(actualT - targetT) * 1000.0
        assert errMs <= 25.0, (
            f"Bar {barI + 1} timing error {errMs:.1f} ms > 25 ms (target={targetT:.3f}s, actual={actualT:.3f}s)"
        )
    b1Step = float(rhNotes[1].start - rhNotes[0].start)
    assert abs(b1Step - 60.0 / 58.0) <= 0.015, (
        f"Bar 1 Beat 1 clobbered by printed Lento 42: step={b1Step:.3f}s vs {60.0 / 58.0:.3f}s"
    )
