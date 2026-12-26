from __future__ import annotations

import numpy as np
import pytest

from engine.Config import loadPreset
from engine.Schema import CandidateNoteGraph, HairpinEvent, NoteEvent, TempoChangeEvent, TempoCurveEvent
from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.conductor.GlobalController import runGlobalController
from engine.conductor.SphereHairpinBuilder import syncDualEntitySphereHairpins
from engine.conductor.SymbolicLexicon import _detectATempoResumptions, _extractBarFeatures6d
from engine.structure.BarGridSSOT import canonicalBarBoundsFromGraph
from engine.structure.BeatDPTracker import _solve4stateBarPhaseDp, _trackBeatsTimeVaryingDp
from engine.structure.MeterTempoMap import (
    _alignMeterAndDownbeats,
    _buildPiecewiseTempoMap,
    _emitTempoChangeEvents,
)
from engine.structure.OnsetEnvelopes import _classifyBassClusterRoles, _clusterNoteOnsets
from engine.SymbolicCatalog import classifyTempoHeading

SR = 44100


def _bassNote(pitch: int, onset: float, dur: float = 0.25, vel: int = 86) -> NoteEvent:
    return NoteEvent(
        instrumentId="piano_lh",
        midiPitch=pitch,
        onsetSec=round(onset, 4),
        offsetSec=round(onset + dur, 4),
        velocity=vel,
        source="neural_piano",
    )


def test_p4d_05_expressive_octave_pickup_local_beat_fraction_multi_tempo() -> None:
    """[P4D-05] Pre-downbeat octave/harmonic pickup scales with local beat period across Adagio, Allegro, Presto."""
    for bpm in (55.0, 120.0, 185.0):
        spb = 60.0 / bpm
        t = 0.0
        notes: list[NoteEvent] = []
        for k in range(4):
            notes.append(_bassNote(40, t, dur=0.8 * spb))
            t += spb
        t += 0.55 * spb
        tPickup = t
        tLanding = tPickup + 0.30 * spb
        notes.append(_bassNote(28, tPickup, dur=0.22 * spb))
        notes.append(_bassNote(40, tLanding, dur=0.8 * spb))
        notes.append(_bassNote(43, tLanding + spb, dur=0.8 * spb))
        notes.append(_bassNote(40, tLanding + 2.0 * spb, dur=0.8 * spb))

        clusters = _clusterNoteOnsets(notes)
        _, roles = _classifyBassClusterRoles(clusters)
        assert roles[4] == "pickup", f"bpm={bpm}: expressive octave pickup missed (role={roles[4]!r})"
        assert roles[5] == "anchor", f"bpm={bpm}: landing downbeat not anchor (role={roles[5]!r})"

    spbSlow = 60.0 / 55.0
    nonHarmNotes = [
        _bassNote(40, k * spbSlow, dur=0.8 * spbSlow) for k in range(4)
    ] + [
        _bassNote(37, 5.55 * spbSlow, dur=0.22 * spbSlow),
        _bassNote(40, 5.85 * spbSlow, dur=0.8 * spbSlow),
        _bassNote(43, 6.85 * spbSlow, dur=0.8 * spbSlow),
    ]
    _, nonHarmRoles = _classifyBassClusterRoles(_clusterNoteOnsets(nonHarmNotes))
    assert nonHarmRoles[4] == "anchor", f"Non-harmonic bass note falsely demoted to pickup: {nonHarmRoles[4]!r}"


def test_p4d_06_motor_lock_prevents_5_into_4_compression_while_sparse_cadence_stays_free() -> None:
    """[P4D-06] Locked motor passage (M>=4) resists 5-into-4 beat compression; sparse rubato cadence stays unconstrained."""
    fps = 100
    spb = 0.50
    nTrueBeats = 20
    durSec = nTrueBeats * spb + 0.6
    nFrames = int(round(durSec * fps))

    motorNotes: list[NoteEvent] = []
    env = np.zeros(nFrames, dtype=np.float64)
    dbEnv = np.zeros(nFrames, dtype=np.float64)
    for b in range(nTrueBeats):
        tB = b * spb
        idx = int(round(tB * fps))
        env[max(0, idx - 1) : min(nFrames, idx + 2)] = 1.2
        if b < 8 and b % 4 == 0:
            dbEnv[idx] = 2.4
        elif b >= 16 and b % 4 == 0:
            dbEnv[idx] = 2.4
        for s in range(6):
            ts = tB + s * (spb / 6.0)
            motorNotes.append(
                NoteEvent(
                    instrumentId="piano_rh",
                    midiPitch=64 + (s % 4),
                    onsetSec=round(ts, 4),
                    offsetSec=round(ts + 0.06, 4),
                    velocity=85,
                )
            )
    for lureIdx in (int(round(4.62 * fps)), int(round(5.24 * fps)), int(round(5.86 * fps)), int(round(6.50 * fps))):
        env[lureIdx] = 2.40
    dbEnv[int(round(6.50 * fps))] = 2.8

    clusters = _clusterNoteOnsets(motorNotes)
    bpmCurve = np.full(nFrames, 120.0, dtype=np.float64)
    legacyBeats = _trackBeatsTimeVaryingDp(
        env=env,
        bpmCurve=bpmCurve,
        regimeStartSec=0.0,
        regimeEndSec=durSec,
        clusters=[],
        fps=fps,
        tightness=28.0,
        downbeatEnv=dbEnv,
        enablePhaseLock=True,
        downbeatWeight=0.85,
        beatsPerBar=4,
    )
    legacyMid = [bt for bt in legacyBeats if 3.9 <= bt <= 6.6]
    assert float(np.max(np.diff(legacyMid))) >= 0.60, f"Test fixture did not trigger legacy 5-into-4 lure: {legacyMid}"

    beats = _trackBeatsTimeVaryingDp(
        env=env,
        bpmCurve=bpmCurve,
        regimeStartSec=0.0,
        regimeEndSec=durSec,
        clusters=clusters,
        fps=fps,
        tightness=28.0,
        downbeatEnv=dbEnv,
        enablePhaseLock=True,
        downbeatWeight=0.85,
        beatsPerBar=4,
    )
    midBeats = [bt for bt in beats if 3.9 <= bt <= 6.6]
    assert len(midBeats) >= 6, f"Motor-locked 5-beat span compressed into {len(midBeats)} points: {midBeats}"
    maxDt = float(np.max(np.diff(midBeats)))
    assert maxDt <= 0.58, f"Motor-locked beat stretched into BPM plunge (maxDt={maxDt:.3f}s): {midBeats}"

    sparseObs = np.full(260, -0.3, dtype=np.float64)
    sparseDb = np.zeros(520, dtype=np.float64)
    sparsePos = [0, 25, 50, 75, 118, 143, 168, 193, 218]
    for f in sparsePos:
        sparseObs[f] = 1.8
    for fDb in (0, 118, 218):
        sparseDb[2 * fDb] = 3.0
    cumSparse = np.zeros(261, dtype=np.int32)
    for f in sparsePos:
        cumSparse[f + 1 :] += 1
    sparseFrames = _solve4stateBarPhaseDp(
        sparseObs,
        np.full(260, 25.0, dtype=np.float64),
        sparseDb,
        tightness=28.0,
        downbeatWeight=0.85,
        beatsPerBar=4,
        clusterCumCounts=cumSparse,
    )
    assert 118 in sparseFrames, f"Sparse rubato cadence bar stretch lost downbeat f=118: {sparseFrames}"


def test_p4d_07_bar1_tempo_heading_always_emitted_and_metronome_scaled() -> None:
    """[P4D-07] Emit Bar-1 classifyTempoHeading for ALL pieces (fast/slow/single-tempo) scaled by metronome beat unit."""
    starts6 = [k * 1.6 for k in range(6)]
    chFast = _emitTempoChangeEvents(np.full(6, 150.0, dtype=np.float64), starts6, regimeBarBounds=[])
    assert chFast[0].label == classifyTempoHeading(150.0) and chFast[0].label != ""

    chSlow = _emitTempoChangeEvents(np.full(6, 58.0, dtype=np.float64), starts6, regimeBarBounds=[])
    assert chSlow[0].label == classifyTempoHeading(58.0) and chSlow[0].label == "Lento"

    ch68 = _emitTempoChangeEvents(
        np.full(6, 180.0, dtype=np.float64), starts6, regimeBarBounds=[], timeSigNum=6, timeSigDen=8
    )
    assert ch68[0].label == classifyTempoHeading(120.0), f"6/8 180 quarter-BPM should label dotted-quarter 120: {ch68[0]}"

    ch22 = _emitTempoChangeEvents(
        np.full(6, 180.0, dtype=np.float64), starts6, regimeBarBounds=[], timeSigNum=2, timeSigDen=2
    )
    assert ch22[0].label == classifyTempoHeading(90.0), f"2/2 180 quarter-BPM should label half-note 90: {ch22[0]}"

    btsFast = [k * (60.0 / 150.0) for k in range(25)]
    _, e2eChanges, _ = _buildPiecewiseTempoMap(btsFast, timeSigNum=4, regimeBoundaryBeats=[], timeSigDen=4)
    assert e2eChanges[0].label == classifyTempoHeading(150.0)


@pytest.mark.parametrize(
    ("expectedMeter", "beatDur", "pattern", "subBeatMode"),
    [
        ((2, 4), 0.50, [1.0, 0.15], "duple"),
        ((3, 4), 0.50, [1.0, 0.15, 0.15], "duple"),
        ((4, 4), 0.50, [1.0, 0.15, 0.45, 0.15], "duple"),
        ((6, 8), 0.75, [1.0, 0.15], "triple"),
        ((6, 8), 0.25, [1.0, 0.10, 0.10, 0.55, 0.10, 0.10], "none"),
        ((5, 4), 0.50, [1.0, 0.15, 0.15, 0.50, 0.15], "none"),
        ((7, 8), 0.25, [1.0, 0.10, 0.50, 0.10, 0.50, 0.10, 0.10], "none"),
    ],
)
def test_p4d_07_multi_meter_detector_bic_and_subbeat_grouping(
    expectedMeter: tuple[int, int],
    beatDur: float,
    pattern: list[float],
    subBeatMode: str,
) -> None:
    """[P4D-07] Detect {2/4, 3/4, 4/4, 6/8, 5/4, 7/8} via normalized autocorr + sub-beat grouping + BIC."""
    fps = 100
    nCycles = 6 if len(pattern) <= 4 else 5
    nBeats = len(pattern) * nCycles
    beatTimes = [round(k * beatDur, 4) for k in range(nBeats)]
    durSec = nBeats * beatDur + 0.5
    envBass = np.zeros(int(round(durSec * fps)) + 10, dtype=np.float64)
    for k, bt in enumerate(beatTimes):
        idx = int(round(bt * fps))
        envBass[idx] = pattern[k % len(pattern)]
        if k + 1 < nBeats:
            if subBeatMode == "duple":
                envBass[int(round((bt + 0.50 * beatDur) * fps))] = 0.40
            elif subBeatMode == "triple":
                envBass[int(round((bt + beatDur / 3.0) * fps))] = 0.45
                envBass[int(round((bt + 2.0 * beatDur / 3.0) * fps))] = 0.45
    silentAudio = np.zeros(int(round(durSec * SR)), dtype=np.float32)
    num, den, dbs = _alignMeterAndDownbeats(beatTimes, envBass, silentAudio, SR, [], fps=fps)
    assert (num, den) == expectedMeter, f"Expected {expectedMeter}, got {(num, den)} (dbs={dbs[:6]})"
    assert dbs[0] == 0


def test_p4d_08_bar_grid_ssot_no_drift_6_8_and_7_8_across_four_callers() -> None:
    """[P4D-08] SymbolicLexicon, GlobalController, SphereHairpinBuilder, and VoiceAllocator use canonicalBarBoundsFromGraph without drift."""
    from engine.structure.BarGridSSOT import canonicalBarBeatRanges

    bts68 = [round(k * 0.75, 4) for k in range(13)]
    g68 = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=9.0,
        tempoBpm=120.0,
        timeSigNum=6,
        timeSigDen=8,
        beatTimesSec=bts68,
        beatTemposBpm=[120.0, 120.0, 80.0, 80.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0],
        beatPlaybackDynamics=["p", "p", "mp", "mp", "mf", "mf", "f", "f", "f", "f", "ff", "ff"],
        tempoCurves=[TempoCurveEvent(label="rit.", startSec=1.5, endSec=3.0, startBpm=120.0, endBpm=80.0)],
        notes=[
            NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=round(k * 0.75, 4), offsetSec=round(k * 0.75 + 0.5, 4), velocity=80)
            for k in range(12)
        ],
    )
    bounds68 = canonicalBarBoundsFromGraph(g68)
    assert len(bounds68) == 6
    ranges68 = canonicalBarBeatRanges(bounds68, g68.beatTimesSec, 12)
    assert ranges68 == [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12)]

    feats68, _, _ = _extractBarFeatures6d(g68, bounds68, excCurveLDyn=None)
    assert abs(feats68[1, 0] - np.log2(80.0 / 90.0)) < 0.05, f"SymbolicLexicon drifted on 6/8 Bar 2 BPM: {feats68[1, 0]}"
    res68 = _detectATempoResumptions(g68, bounds68)
    assert any(r.label == "a tempo" and abs(r.startSec - 3.0) < 0.1 for r in res68), f"6/8 a tempo drifted: {res68}"

    bts78 = [round(k * 0.25, 4) for k in range(28)]
    notes78 = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60 + (k % 7), onsetSec=round(k * 0.25, 4), offsetSec=round(k * 0.25 + 0.20, 4), velocity=75 + (k % 4) * 5)
        for k in range(28)
    ]
    g78 = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=7.0,
        tempoBpm=120.0,
        timeSigNum=7,
        timeSigDen=8,
        beatTimesSec=bts78,
        beatTemposBpm=[120.0] * 28,
        beatPlaybackDynamics=(["p"] * 7 + ["mp"] * 7 + ["mf"] * 7 + ["f"] * 7),
        hairpins=[HairpinEvent(instrumentId="piano_rh", startSec=0.0, endSec=7.0, wedgeType="crescendo", hidden=False)],
        notes=notes78,
    )
    bounds78 = canonicalBarBoundsFromGraph(g78)
    assert len(bounds78) == 4
    ranges78 = canonicalBarBeatRanges(bounds78, g78.beatTimesSec, 28)
    assert ranges78 == [(0, 7), (7, 14), (14, 21), (21, 28)]

    preset = loadPreset("solo_piano")
    audio78 = np.zeros(int(7.2 * SR), dtype=np.float32)
    _, _, gcRep = runGlobalController(g78, audio78, preset, sampleRate=SR)
    assert gcRep.totalBars == len(bounds78), f"GlobalController drifted on 7/8 bar count: {gcRep.totalBars} vs {len(bounds78)}"

    synced78 = syncDualEntitySphereHairpins(g78, audio78, preset, sampleRate=SR)
    assert synced78.timeSigNum == 7 and synced78.timeSigDen == 8

    v2OnlyBar2 = [
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=1.5, velocity=85, voice=1),
        NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.0, offsetSec=0.4, velocity=85, voice=1),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=1.55, offsetSec=2.2, velocity=82, voice=2),
    ]
    voiced68 = assignDuplicateTailVoices(
        v2OnlyBar2,
        tempoBpm=120.0,
        beatTimesSec=bts68,
        barBounds=bounds68,
    )
    bar2Notes = [n for n in voiced68 if n.onsetSec >= 1.5]
    assert bar2Notes and all(n.voice == 1 for n in bar2Notes), f"VoiceAllocator missed canonical 6/8 bar promotion: {bar2Notes}"
