"""Unit tests for canonical `BarGridSSOT` bar windows, meters, lead-in, and caller parity."""
from __future__ import annotations

import pytest

from engine.conductor.BeamingRules import meterBeatGroupsDivs
from engine.structure.BarGridSSOT import (
    beatsPerBarForMeter,
    buildCanonicalBarWindows,
    canonicalBarBoundsFromGraph,
    isOddAsymmetricMeter,
    resolveBeatStepForMeter,
)
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.synthesis.PhraseDynamics import _makeBarIndexFn


def test_multibar_lead_in_guards_all_initial_windows() -> None:
    beats = [0.5 * i for i in range(21)]
    wins = buildCanonicalBarWindows(
        beatTimesSec=beats, downbeatBeatIndices=None, timeSigNum=4, timeSigDen=4,
        tempoBpm=120.0, durationSec=10.0, leadInSec=5.0,
    )
    assert len(wins) >= 3
    assert all(w.startSec >= 5.0 - 1e-6 for w in wins)
    assert wins[0].startSec == pytest.approx(5.0, abs=1e-4)
    assert wins[0].endSec == pytest.approx(6.0, abs=1e-4)
    assert wins[0].actualBeatsInBar == pytest.approx(2.0, abs=1e-3)
    assert wins[1].startSec == pytest.approx(6.0, abs=1e-4)
    assert wins[1].endSec == pytest.approx(8.0, abs=1e-4)

    winsFallback = buildCanonicalBarWindows(
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0], downbeatBeatIndices=None,
        timeSigNum=4, timeSigDen=4, tempoBpm=120.0, durationSec=9.0, leadInSec=5.0,
    )
    assert len(winsFallback) >= 2 and winsFallback[0].startSec == pytest.approx(5.0, abs=1e-4)


def test_rejects_non_finite_bool_and_remaps_filtered_downbeats() -> None:
    validBeats = [0.5 * i for i in range(9)]
    for badKw in (
        {"tempoBpm": float("nan")}, {"tempoBpm": float("inf")}, {"tempoBpm": 0.0},
        {"durationSec": float("nan")}, {"durationSec": -1.0}, {"leadInSec": float("nan")},
        {"leadInSec": -0.5}, {"timeSigDen": 0}, {"tempoBpm": True},
        {"beatTimesSec": [0.0, float("nan"), 1.0]}, {"beatTimesSec": [0.0, True, 1.0]},
    ):
        params = dict(
            beatTimesSec=validBeats, downbeatBeatIndices=None, timeSigNum=4, timeSigDen=4,
            tempoBpm=120.0, durationSec=4.0, leadInSec=0.0,
        )
        params.update(badKw)
        with pytest.raises(ValueError):
            buildCanonicalBarWindows(**params)  # type: ignore[arg-type]

    dirtyBeats = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    wins = buildCanonicalBarWindows(
        beatTimesSec=dirtyBeats, downbeatBeatIndices=[2, 6],
        timeSigNum=4, timeSigDen=4, tempoBpm=120.0, durationSec=4.0,
    )
    assert [(round(w.startSec, 3), round(w.endSec, 3)) for w in wins] == [(0.0, 2.0), (2.0, 4.0)]


def test_compound_odd_and_lead_in_caller_parity() -> None:
    beats68 = [0.75 * i for i in range(8)]
    g68 = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=6, timeSigDen=8, durationSec=6.0,
        beatTimesSec=beats68,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.6, offsetSec=2.0, velocity=80)],
    )
    got = canonicalBarBoundsFromGraph(g68)
    assert [(m, round(s, 3), round(e, 3)) for m, s, e in got] == [
        (1, 0.0, 1.5), (2, 1.5, 3.0), (3, 3.0, 4.5), (4, 4.5, 6.0),
    ]
    assert _makeBarIndexFn(beats68, 120.0, 6, 8)(1.6) == 1

    for num, barDur in ((7, 1.75), (3, 0.75)):
        gOdd = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, timeSigNum=num, timeSigDen=8, durationSec=barDur * 4.0)
        gotOdd = canonicalBarBoundsFromGraph(gOdd)
        assert len(gotOdd) == 4 and gotOdd[0][2] == pytest.approx(barDur, abs=1e-3)

    gLead = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=7.5, leadInSec=1.5,
        beatTimesSec=[1.5 + 0.5 * i for i in range(12)],
    )
    assert canonicalBarBoundsFromGraph(gLead)[0][1] == pytest.approx(1.5, abs=1e-3)


def test_odd_eighth_meter_beat_step_asymmetric_ssot_and_6_8_beaming() -> None:
    for num, nBeats in ((5, 10), (7, 14), (11, 22), (2, 8), (3, 9)):
        btsEighth = [round(0.25 * i, 4) for i in range(nBeats)]
        assert resolveBeatStepForMeter(num, 8, btsEighth, 0.50, None) == pytest.approx(float(num), abs=1e-6)
    for num, expectedQ in ((5, 2.5), (7, 3.5)):
        assert resolveBeatStepForMeter(num, 8, [round(0.50 * i, 4) for i in range(12)], 0.50, None) == pytest.approx(expectedQ, abs=1e-6)
    for num, expectedCompound in ((6, 2.0), (9, 3.0), (12, 4.0)):
        assert resolveBeatStepForMeter(num, 8, [round(0.75 * i, 4) for i in range(12)], 0.50, None) == pytest.approx(expectedCompound, abs=1e-6)
        assert beatsPerBarForMeter(num, 8) == pytest.approx(num * 0.5, abs=1e-6)

    for num, den in ((5, 4), (7, 8), (10, 8), (14, 8), (15, 8), (5, 8), (11, 8), (5, 16), (7, 4)):
        assert isOddAsymmetricMeter(num, den) is True
    for num, den in ((2, 4), (3, 4), (4, 4), (2, 2), (3, 8), (6, 8), (9, 8), (12, 8), (8, 8), (6, 4)):
        assert isOddAsymmetricMeter(num, den) is False
    assert meterBeatGroupsDivs(6, 8, divisions=24) == [(0, 36), (36, 72)]
