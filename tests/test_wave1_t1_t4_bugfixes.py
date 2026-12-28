"""Wave 1 (T1 + T4) bug-bounty regression suite covering T1-B1..B5, BONUS-1..2, and T4-B1..B4."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import librosa
import numpy as np

from engine.Config import ExportConfig, loadPreset
from engine.evaluation.AudioFlowPolarEvaluator import evaluateAudioFlowPolar
from engine.export.DurationDecomposer import computeTokenEffectiveTempo
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.Schema import (
    CandidateNoteGraph,
    HairpinEvent,
    NoteEvent,
    QuantizedSlot,
    SoftDnaSummary,
    TempoChangeEvent,
)
from engine.structure.BeatTracker import _estimateFastRegimeBarPhase, trackDynamicBeatsAndTempo
from engine.structure.FormAnalyzer import analyzeMusicalForm
from engine.structure.MeterTempoMap import _alignMeterAndDownbeats, _buildPiecewiseTempoMap
from engine.structure.TempogramViterbi import _estimateBassPriorAndAccelerando, _estimateRegimeTempoCurve


def _synthBeats(pitches: list[int], dts: list[float], gainsDb: list[float], sr: int = 22050) -> tuple[np.ndarray, list[float]]:
    starts = [0.0]
    for dt in dts:
        starts.append(starts[-1] + dt)
    out = np.zeros(int(round(starts[-1] * sr)) + 1024, dtype=np.float64)
    for k, (p, dt, gDb) in enumerate(zip(pitches, dts, gainsDb)):
        s0 = int(round(starts[k] * sr))
        nS = max(64, int(round(dt * 0.88 * sr)))
        t = np.arange(nS, dtype=np.float64) / float(sr)
        f0 = float(librosa.midi_to_hz(p))
        sig = (np.sin(2.0 * np.pi * f0 * t) + 0.4 * np.sin(4.0 * np.pi * f0 * t)) * np.exp(-3.0 * t)
        end = min(len(out), s0 + nS)
        out[s0:end] += (10.0 ** (gDb / 20.0)) * sig[: end - s0]
    return out.astype(np.float32), starts


def test_t1_b1_b3_no_spurious_repeats_and_exact_bar4_double_barline() -> None:
    """[T1-B1 + T1-B3] Linear through-composed scores emit 0 playback repeats; double_barline sits on Bar 4 right."""
    piano = loadPreset("solo_piano")
    bts = [k * 0.5 for k in range(65)]
    notes = []
    for bar in range(16):
        srcBar = bar - 8 if bar >= 8 else bar
        for b in range(4):
            t0 = (bar * 4 + b) * 0.5
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=60 + (srcBar % 7), onsetSec=t0, offsetSec=t0 + 0.4, velocity=85))
    graph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4,
        durationSec=32.0, beatTimesSec=bts, notes=notes,
        tempoChanges=[
            TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=52.0, label="Lento"),
            TempoChangeEvent(measureNumber=5, timeSec=8.0, tempoBpm=128.0, label="Allegro"),
        ],
    )
    markers, _ = analyzeMusicalForm(graph, piano)
    assert not any(m.markerType in ("repeat_start", "repeat_end") for m in markers), f"Spurious repeat on linear score: {markers}"
    dbls = [m for m in markers if m.markerType == "double_barline"]
    assert len(dbls) == 1 and dbls[0].measureNumber == 4 and dbls[0].placement == "right", f"Off-by-one double_barline: {dbls}"

    markersOpt, _ = analyzeMusicalForm(graph, piano, emitPlaybackRepeats=True)
    assert any(m.markerType == "repeat_start" for m in markersOpt), "Opt-in emitPlaybackRepeats=True failed"


def test_t1_b2_multivoice_fermata_segment_tempo_and_audio_flow_anti_goodhart() -> None:
    """[T1-B2] Polyphonic half-note fermata stretches only 1st segment; AudioFlow catches 60 vs 120 BPM, flat DR, & quiet piano."""
    bpmPoly = computeTokenEffectiveTempo(48, 48, {48: 26.34, 72: 26.34}, divisions=24, isFermata=True, fermataSegDivs=24)
    assert math.isclose(bpmPoly, 39.51, abs_tol=0.05), f"Expected 1.5x polyphonic segment tempo ~39.51, got {bpmPoly}"
    bpmMono = computeTokenEffectiveTempo(48, 48, {48: 26.34, 72: 26.34}, divisions=24, isFermata=True, fermataSegDivs=None)
    assert math.isclose(bpmMono, 52.68, abs_tol=0.05), f"Expected 2.0x monophonic fermata tempo ~52.68, got {bpmMono}"

    sr = 22050
    pitches = [60, 62, 64, 65, 67, 69, 71, 72] * 2
    gains = [-32.0, -29.0, -26.0, -23.0, -20.0, -17.0, -14.0, -12.0, -14.0, -17.0, -20.0, -23.0, -26.0, -29.0, -31.0, -33.0]
    live60, _ = _synthBeats(pitches, [1.0] * 16, gains, sr=sr)
    syn120, _ = _synthBeats(pitches, [0.5] * 16, gains, sr=sr)
    repTempo = evaluateAudioFlowPolar(live60, syn120, [120.0] * 16, beatsPerBar=4, sampleRate=sr, applyHallMatch=False)
    assert repTempo.tempoAxisScore < 0.35, f"Tempo tautology hid 60 vs 120 BPM mismatch: {repTempo}"

    liveDyn, bts = _synthBeats(pitches, [0.5] * 16, gains, sr=sr)
    synFlat, _ = _synthBeats(pitches, [0.5] * 16, [-20.0] * 16, sr=sr)
    repFlat = evaluateAudioFlowPolar(liveDyn, synFlat, [120.0] * 16, beatsPerBar=4, sampleRate=sr, liveBeatTimesSec=bts, synBeatTimesSec=bts, applyHallMatch=False)
    assert repFlat.loudnessAxisScore < 0.55, f"Flat DR synth scored too high on loudnessAxisScore: {repFlat}"

    synQuiet = (liveDyn * (10.0 ** (-28.0 / 20.0))).astype(np.float32)
    repQuiet = evaluateAudioFlowPolar(liveDyn, synQuiet, [120.0] * 16, beatsPerBar=4, sampleRate=sr, liveBeatTimesSec=bts, synBeatTimesSec=bts, applyHallMatch=False)
    assert repQuiet.contaminatedBeats == 0, f"Quiet harmonic solo piano falsely flagged as applause: {repQuiet}"


def test_t1_b4_b5_leading_rest_wedge_order_no_orphan_stop_and_beat0_hidden_anchor() -> None:
    """[T1-B4 + T1-B5] Leading rests keep chronological wedge start->stop; orphan stops suppressed; Beat-0 hidden anchor preserved."""
    mLead = ET.Element("measure", number="71")
    activeW, activeHid = [False], [None]
    _emitVoiceMeasure(
        mLead,
        events=[(72, 96, 72, False, False, "mf", "none", 85, False)],
        measureDivs=96, voice=1, staffNum=1,
        wedgeStarts={0: ("crescendo", False)}, wedgeStops={48: False},
        activeWedgeState=activeW, activeWedgeHidden=activeHid, emitDynamics=False,
    )
    wTypes = [w.attrib["type"] for w in mLead.findall(".//wedge")]
    assert wTypes == ["crescendo", "stop"], f"Leading-rest wedge inverted or dropped: {wTypes}"

    mOrph = ET.Element("measure", number="72")
    activeClosed, hidClosed = [False], [None]
    _emitVoiceMeasure(
        mOrph,
        events=[(0, 96, 60, False, False, "mf", "none", 80, False)],
        measureDivs=96, voice=1, staffNum=1,
        wedgeStops={24: False}, activeWedgeState=activeClosed, activeWedgeHidden=hidClosed, emitDynamics=False,
    )
    assert mOrph.findall(".//wedge") == [], f"Orphan <wedge type='stop'/> leaked: {ET.tostring(mOrph, 'unicode')}"

    mBeat0 = ET.Element("measure", number="1")
    dynSt, lastP, actW, actH = [None], [None], [False], [None]
    _emitVoiceMeasure(
        mBeat0,
        events=[(k * 24, (k + 1) * 24, 60 + k, False, False, "f", "none", 85, False) for k in range(4)],
        measureDivs=96, voice=1, staffNum=1,
        dynState=dynSt, lastPlaybackDyn=lastP,
        wedgeStarts={0: ("crescendo", True)}, wedgeStops={72: True},
        activeWedgeState=actW, activeWedgeHidden=actH,
        hiddenBeatDynamics={0: "p", 72: "f"}, emitDynamics=True,
    )
    dirTags = [
        (next(iter(d)).tag, d.attrib.get("print-object") == "no")
        for d in mBeat0.findall("./direction/direction-type/dynamics")
    ]
    assert ("f", False) in dirTags and ("p", True) in dirTags, f"Beat-0 hidden playback anchor swallowed: {dirTags}"


def test_bonus1_soft_dna_summary_reaches_harmonic_pitch_speller(tmp_path: Path) -> None:
    """[BONUS-1] ScoreXMLAssembler forwards graph.softDnaSummary to HarmonicPitchSpeller (enables F##4 in romantic D#7->G#m)."""
    preset = loadPreset("solo_piano")
    slots = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=63, startDiv=0, endDiv=48, velocity=85),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=67, startDiv=0, endDiv=48, velocity=85),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=70, startDiv=0, endDiv=48, velocity=85),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=68, startDiv=48, endDiv=96, velocity=88),
    ]
    gRom = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, keyFifths=5, keyMode="minor",
        quantizedSlots=slots,
        softDnaSummary=SoftDnaSummary(alphaBar=0.80, styleAffinities={"romantic": 0.90}),
    )
    gOod = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, keyFifths=5, keyMode="minor",
        quantizedSlots=slots,
        softDnaSummary=SoftDnaSummary(alphaBar=0.0, styleAffinities={}),
    )
    xmlRom = writeMusicxmlScore(gRom, preset, tmp_path / "rom.musicxml", exportCfg=ExportConfig(applyMusescoreMixerAdapter=False))
    xmlOod = writeMusicxmlScore(gOod, preset, tmp_path / "ood.musicxml", exportCfg=ExportConfig(applyMusescoreMixerAdapter=False))
    altersRom = [int(a.text) for a in ET.parse(xmlRom).getroot().findall(".//pitch/alter") if a.text]
    altersOod = [int(a.text) for a in ET.parse(xmlOod).getroot().findall(".//pitch/alter") if a.text]
    assert 2 in altersRom, f"Romantic SoftDnaSummary did not reach HarmonicPitchSpeller: alters={altersRom}"
    assert 2 not in altersOod, f"OOD alphaBar=0 emitted double-sharp: alters={altersOod}"


def test_t4_b1_6_8_dotted_quarter_tempo_and_pickup_step_period() -> None:
    """[T4-B1] 6/8 dotted-quarter beats (stepPeriod=2) compute 180 quarter-BPM (dotted-quarter=120), NOT 60 BPM Grave."""
    fps = 100
    nBeats = 24
    bts = [k * 0.5 for k in range(nBeats)]
    envBass = np.zeros(int(nBeats * 0.5 * fps) + 40, dtype=np.float64)
    for k in range(nBeats):
        t0 = bts[k]
        envBass[int(round(t0 * fps))] = 1.0 if (k % 2 == 0) else 0.40
        envBass[int(round((t0 + 0.5 / 3.0) * fps))] = 0.35
        envBass[int(round((t0 + 1.0 / 3.0) * fps))] = 0.35
    num, den, dbs = _alignMeterAndDownbeats(bts, envBass, np.zeros(22050 * 13, dtype=np.float32), 22050, [], fps=fps)
    assert (num, den) == (6, 8) and len(dbs) >= 10 and (dbs[1] - dbs[0]) == 2
    gBpm, tChanges, _ = _buildPiecewiseTempoMap(bts, timeSigNum=num, regimeBoundaryBeats=[], downbeats=dbs, timeSigDen=den)
    assert 170.0 <= gBpm <= 190.0, f"6/8 dotted-quarter tempo collapsed to {gBpm} BPM (expected ~180 quarter-BPM)"
    assert tChanges[0].label != "Grave", f"6/8 Allegro mislabeled as {tChanges[0].label}"


def test_t4_b2_fast_3_4_waltz_regime_phase_locks_to_3() -> None:
    """[T4-B2] Fast 3/4 waltz envDownbeat locks DP bar-phase to 3 (not hardcoded 4)."""
    fps = 100
    dur = 18.0
    envDb = np.zeros(int(dur * fps), dtype=np.float64)
    for k in range(int(dur / 0.40)):
        if k % 3 == 0:
            envDb[int(round(k * 0.40 * fps))] = 1.0
    bpmCurve = np.full(len(envDb), 150.0, dtype=np.float64)
    assert _estimateFastRegimeBarPhase(envDb, bpmCurve, 0.0, dur, fps) == 3

    env44 = np.zeros(int(dur * fps), dtype=np.float64)
    for k in range(int(dur / 0.40)):
        if k % 4 == 0:
            env44[int(round(k * 0.40 * fps))] = 1.0
    assert _estimateFastRegimeBarPhase(env44, bpmCurve, 0.0, dur, fps) == 4


def test_t4_b3_b4_alberti_120bpm_and_prestissimo_228bpm() -> None:
    """[T4-B3 + T4-B4] Alberti 120 BPM stays at 120 (not 60/240); Prestissimo 228 BPM tracks ~228 (not clipped to 220/148)."""
    albertiClusters: list[tuple[float, list[NoteEvent]]] = []
    albertiPitches = [48, 55, 52, 55, 48, 55, 52, 55]
    for k in range(80):
        t0 = k * 0.25
        grp = [NoteEvent(instrumentId="piano_lh", midiPitch=albertiPitches[k % 8], onsetSec=t0, offsetSec=t0 + 0.22, velocity=78)]
        if k % 2 == 0:
            grp.append(NoteEvent(instrumentId="piano_rh", midiPitch=72 + (k % 5), onsetSec=t0, offsetSec=t0 + 0.45, velocity=86))
        albertiClusters.append((t0, grp))
    priorAlb, _, _ = _estimateBassPriorAndAccelerando(albertiClusters, 0.0, 20.0, bpmMin=36.0, bpmMax=252.0)
    assert 110.0 <= priorAlb <= 130.0, f"Alberti 120 BPM (2-beat deep) collapsed/doubled to {priorAlb:.2f}"

    alberti4x = [
        (k * 0.25, [NoteEvent(instrumentId="piano_lh", midiPitch=[48, 55, 53, 55][k % 4], onsetSec=k * 0.25, offsetSec=k * 0.25 + 0.22, velocity=78)])
        for k in range(80)
    ]
    priorAlb4, _, _ = _estimateBassPriorAndAccelerando(alberti4x, 0.0, 20.0, bpmMin=36.0, bpmMax=252.0)
    assert 110.0 <= priorAlb4 <= 130.0, f"Alberti 120 BPM (4x deep) collapsed/doubled to {priorAlb4:.2f}"

    fps = 100
    dur = 12.0
    beatDt = 60.0 / 228.0
    subDt = beatDt / 4.0
    prestClusters: list[tuple[float, list[NoteEvent]]] = []
    envBeat = np.zeros(int(dur * fps) + 20, dtype=np.float64)
    envBass = np.zeros(int(dur * fps) + 20, dtype=np.float64)
    tCur = 0.0
    idx = 0
    while tCur < dur - 0.1:
        grp = [NoteEvent(instrumentId="piano_rh", midiPitch=64 + (idx % 12), onsetSec=tCur, offsetSec=tCur + subDt * 0.8, velocity=92)]
        fIdx = int(round(tCur * fps))
        if fIdx < len(envBeat):
            envBeat[fIdx] = 1.0
        if idx % 4 == 0:
            grp.append(NoteEvent(instrumentId="piano_lh", midiPitch=45 + ((idx // 4) % 4), onsetSec=tCur, offsetSec=tCur + beatDt * 0.8, velocity=96))
            if fIdx < len(envBass):
                envBass[fIdx] = 1.0
        prestClusters.append((tCur, grp))
        tCur += subDt
        idx += 1
    curve = _estimateRegimeTempoCurve(envBeat, envBass, 0.0, dur, clusterRateHz=len(prestClusters) / dur, clusters=prestClusters, fps=fps, bpmMin=36.0, bpmMax=252.0)
    medBpm = float(np.median(curve))
    assert 218.0 <= medBpm <= 238.0, f"Prestissimo 228 BPM clipped or plunged to {medBpm:.2f}"
