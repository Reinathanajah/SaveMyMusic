from __future__ import annotations

import numpy as np
import pytest

from engine.Schema import NoteEvent
from engine.structure.BeatTracker import trackDynamicBeatsAndTempo
from engine.structure.MeterTempoMap import _alignMeterAndDownbeats, _selectMeterWithBic
from engine.structure.MotorTempoClock import _estimateMotorSubdivisionClock
from engine.structure.OnsetEnvelopes import _clusterNoteOnsets
from engine.structure.TempogramViterbi import _estimateBassPriorAndAccelerando, _suppressDottedSubharmonicAlias

SR = 44100


def _synthNotesAudio(notes: list[NoteEvent], durSec: float, sr: int = SR) -> np.ndarray:
    y = np.zeros(int(round(durSec * sr)), dtype=np.float64)
    for n in notes:
        s0 = max(0, int(round(n.onsetSec * sr)))
        s1 = min(len(y), int(round(n.offsetSec * sr)))
        if s1 <= s0:
            continue
        t = np.arange(s1 - s0, dtype=np.float64) / float(sr)
        freq = 440.0 * (2.0 ** ((n.midiPitch - 69) / 12.0))
        env = np.exp(-t * 5.0) * np.minimum(1.0, t / 0.005)
        y[s0:s1] += (n.velocity / 127.0) * 0.15 * env * (np.sin(2.0 * np.pi * freq * t) + 0.3 * np.sin(4.0 * np.pi * freq * t))
    return y


def _mkNote(inst: str, pitch: int, onset: float, offset: float, vel: int = 78) -> NoteEvent:
    return NoteEvent(instrumentId=inst, midiPitch=pitch, onsetSec=round(onset, 4), offsetSec=round(offset, 4), velocity=vel)


def test_t4_01_jensen_free_2_4_dominance_vs_4_4_strong_1_3_and_six_meters() -> None:
    rng = np.random.default_rng(7)
    nBeats = 128
    march24 = np.array([1.0 if (k % 2 == 0) else -1.0 for k in range(nBeats)], dtype=np.float64)
    march24 += 0.30 * rng.standard_normal(nBeats)
    corrs24 = {2: 0.33, 3: 0.18, 4: 0.22, 5: 0.08, 6: 0.12, 7: 0.06}
    phaseScores24 = {2: 0.42, 3: 0.10, 4: 0.50, 5: 0.10, 6: 0.10, 7: 0.10}
    num, den, step = _selectMeterWithBic(march24, corrs24, phaseScores24, tripleRatio=0.34, regimeBoundaryBeats=[])
    assert (num, den, step) == (2, 4, 2)

    strong13 = np.tile(np.array([1.0, -0.8, 0.72, -0.8], dtype=np.float64), 16)
    corrs44 = {2: 0.32, 3: 0.20, 4: 0.32, 5: 0.10, 6: 0.12, 7: 0.08}
    phaseScores44 = {2: 0.40, 3: 0.10, 4: 0.50, 5: 0.10, 6: 0.10, 7: 0.10}
    num4, den4, step4 = _selectMeterWithBic(strong13, corrs44, phaseScores44, tripleRatio=0.45, regimeBoundaryBeats=[])
    assert (num4, den4, step4) == (4, 4, 4)

    fps = 100
    for expected, beatDur, pat, mode in (
        ((2, 4), 0.50, [1.0, 0.15], "duple"),
        ((3, 4), 0.50, [1.0, 0.15, 0.15], "duple"),
        ((4, 4), 0.50, [1.0, 0.15, 0.45, 0.15], "duple"),
        ((6, 8), 0.75, [1.0, 0.15], "triple"),
        ((5, 4), 0.50, [1.0, 0.15, 0.15, 0.50, 0.15], "none"),
        ((7, 8), 0.25, [1.0, 0.10, 0.50, 0.10, 0.50, 0.10, 0.10], "none"),
    ):
        nB = len(pat) * 6
        bts = [round(k * beatDur, 4) for k in range(nB)]
        dur = nB * beatDur + 0.5
        env = np.zeros(int(round(dur * fps)) + 10, dtype=np.float64)
        for k, bt in enumerate(bts):
            env[int(round(bt * fps))] = pat[k % len(pat)]
            if k + 1 < nB:
                if mode == "duple":
                    env[int(round((bt + 0.50 * beatDur) * fps))] = 0.40
                elif mode == "triple":
                    env[int(round((bt + beatDur / 3.0) * fps))] = 0.45
                    env[int(round((bt + 2.0 * beatDur / 3.0) * fps))] = 0.45
        silent = np.zeros(int(round(dur * SR)), dtype=np.float32)
        gNum, gDen, _ = _alignMeterAndDownbeats(bts, env, silent, SR, [], fps=fps)
        assert (gNum, gDen) == expected


def test_t4_02_unimodal_motor_clock_rejects_bimodal_variations_and_keeps_etude() -> None:
    varNotes: list[NoteEvent] = []
    t = 0.0
    while t < 8.0 - 1e-4:
        varNotes.append(_mkNote("piano_rh", 67, t, t + 0.10))
        t += 0.125
    while t < 16.0 - 1e-4:
        varNotes.append(_mkNote("piano_rh", 72, t, t + 0.05))
        t += 0.0625
    varClusters = _clusterNoteOnsets(varNotes)
    _, _, hasVarClock = _estimateMotorSubdivisionClock(
        varClusters, 0.0, 16.0, nSteps=64, hopTg=25, fps=100, priorCenterBpm=120.0,
    )
    assert hasVarClock is False

    etudeNotes: list[NoteEvent] = []
    t = 0.0
    while t < 16.0 - 1e-4:
        etudeNotes.append(_mkNote("piano_rh", 72 + (int(round(t / 0.082)) % 6), t, t + 0.07))
        t += 0.082
    etudeClusters = _clusterNoteOnsets(etudeNotes)
    mCenter, _, hasEtudeClock = _estimateMotorSubdivisionClock(
        etudeClusters, 0.0, 16.0, nSteps=64, hopTg=25, fps=100, priorCenterBpm=122.0,
    )
    assert hasEtudeClock is True
    assert 116.0 <= float(np.median(mCenter)) <= 128.0


def test_t4_03_dotted_subharmonic_suppression_and_5_4_vs_80bpm_ballad() -> None:
    ac = np.zeros(300, dtype=np.float64)
    ac[46] = 0.34
    ac[69] = 0.42
    ac[92] = 0.76
    bpms = np.array([87.0, 130.4], dtype=np.float64)
    lags = np.array([69, 46], dtype=int)
    valid = np.array([True, True])
    c1 = np.array([ac[69], ac[46]], dtype=np.float64)
    val = np.array([0.80, 0.60], dtype=np.float64)
    out = _suppressDottedSubharmonicAlias(val, ac, c1, valid, bpms, lags, W=300, priorCenterBpm=120.0)
    assert out[0] == pytest.approx(0.80 * 0.45, rel=1e-6)
    assert out[1] == pytest.approx(0.60, rel=1e-6)

    acPure = np.zeros(300, dtype=np.float64)
    acPure[69] = 0.70
    outPure = _suppressDottedSubharmonicAlias(
        np.array([0.80]), acPure, np.array([0.70]), np.array([True]),
        np.array([87.0]), np.array([69]), W=300, priorCenterBpm=120.0,
    )
    assert outPure[0] == pytest.approx(0.80, rel=1e-6)

    spb160 = 60.0 / 160.0
    bar54 = 5.0 * spb160
    notes54: list[NoteEvent] = []
    for b in range(12):
        t0 = b * bar54
        for off, p in ((0.0, 39), (2.0, 46), (3.0, 43)):
            notes54.append(_mkNote("piano_lh", p, t0 + off * spb160, t0 + (off + 0.9) * spb160, 82))
        for off, p in ((0.0, 70), (1.0, 72), (2.0, 73), (3.0, 75), (4.0, 73)):
            notes54.append(_mkNote("piano_rh", p, t0 + off * spb160, t0 + (off + 0.8) * spb160, 78))
    res54 = trackDynamicBeatsAndTempo(_synthNotesAudio(notes54, 12 * bar54), SR, notes54)
    assert (res54.timeSigNum, res54.timeSigDen) == (5, 4)
    assert 150.0 <= res54.globalTempoBpm <= 170.0

    spb80 = 60.0 / 80.0
    bar44 = 4.0 * spb80
    notes80: list[NoteEvent] = []
    for b in range(10):
        t0 = b * bar44
        for k in range(4):
            notes80.append(_mkNote("piano_lh", 48 if k == 0 else 55, t0 + k * spb80, t0 + (k + 0.85) * spb80, 75))
            notes80.append(_mkNote("piano_rh", 64 + (k % 3), t0 + k * spb80, t0 + (k + 0.4) * spb80, 72))
            notes80.append(_mkNote("piano_rh", 67 + (k % 2), t0 + (k + 0.5) * spb80, t0 + (k + 0.9) * spb80, 68))
    res80 = trackDynamicBeatsAndTempo(_synthNotesAudio(notes80, 10 * bar44), SR, notes80)
    assert (res80.timeSigNum, res80.timeSigDen) == (4, 4)
    assert 74.0 <= res80.globalTempoBpm <= 86.0

    clQuiet = []
    for k in range(60):
        tC = k * 0.395
        grp = [_mkNote("piano_rh", 64, tC, tC + 0.35, 55)]
        if k % 4 == 0:
            grp.append(_mkNote("piano_lh", 48, tC, tC + 1.4, 55))
        clQuiet.append((tC, grp))
    priorQuiet, _, _ = _estimateBassPriorAndAccelerando(clQuiet, 0.0, 24.0, bpmMin=36.0, bpmMax=220.0)
    assert 68.0 <= priorQuiet <= 84.0


def test_t4_04_oompah_offbeat_lh_chords_do_not_double_bass_tempo_prior() -> None:
    clOompah = []
    spb = 0.50
    for k in range(28):
        tBeat = k * spb
        clOompah.append((tBeat, [_mkNote("piano_lh", 45, tBeat, tBeat + 0.18, 86)]))
        tOff = tBeat + (0.29 if (k % 3 == 0) else 0.24)
        clOompah.append(
            (
                tOff,
                [
                    _mkNote("piano_lh", 57, tOff, tOff + 0.16, 76),
                    _mkNote("piano_lh", 60, tOff, tOff + 0.16, 76),
                    _mkNote("piano_lh", 64, tOff, tOff + 0.16, 76),
                ],
            )
        )
    priorBpm, _, _ = _estimateBassPriorAndAccelerando(clOompah, 0.0, 14.5, bpmMin=36.0, bpmMax=220.0)
    assert 112.0 <= priorBpm <= 128.0, f"Oom-pah off-beat LH chords doubled 120 BPM prior to {priorBpm:.2f}"

