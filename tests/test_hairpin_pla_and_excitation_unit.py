from __future__ import annotations

import numpy as np
import pytest

from engine.conductor.ExcitationCurve import (
    computeDeconfoundedExcitationCurve,
    detectTransientSpikes,
)
from engine.conductor.HairpinPlaSolver import solvePlane2HairpinPlaDp
from engine.conductor.RoutingPolicy import MUSESOUNDS_1NOTE_DBFS, _MUSESOUNDS_DYN_ORDER
from engine.conductor.SphereHairpinBuilder import buildDualEntitySphereHairpins
from engine.coupled.StateTensor import SINGLE_WRITER_OWNERS, StateTensor
from engine.Schema import NoteEvent, PedalEvent, TransientDynamicEvent


def test_cp3a_r06_plane1_deconfounds_polyphony_register_and_tracks_sustain_decay() -> None:
    """[CP3A R-06] Plane-1 excitation curve removes +6 dB 4-note chord jump and C2->C6 register drop."""
    beatSpans = [(k * 0.5, (k + 1) * 0.5) for k in range(8)]
    # Beats 0..3: 1 note at C4 (60), audio = -30 dB.
    # Beats 4..7: 4-note chord around C4, audio rises +6.02 dB (-23.98 dB) strictly from polyphony -> L_dyn stays flat!
    notes: list[NoteEvent] = []
    for k in range(4):
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=k * 0.5, offsetSec=(k + 1) * 0.5, velocity=80))
    for k in range(4, 8):
        for p in (57, 60, 64, 67):
            notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=k * 0.5, offsetSec=(k + 1) * 0.5, velocity=80))
    rmsDb = np.array([-30.0] * 4 + [-23.98] * 4, dtype=np.float64)
    lDyn, nPhys, hasNotes = computeDeconfoundedExcitationCurve(notes, [], beatSpans, rmsDb, breakBeats=set())
    assert bool(np.all(hasNotes))
    assert float(nPhys[4]) >= 3.2 * float(nPhys[0])
    assert abs(float(np.mean(lDyn[4:])) - float(np.mean(lDyn[:4]))) < 1.2, (
        f"Polyphony jump +6 dB leaked into L_dyn: {lDyn}"
    )

    # Register check: bass C2(36) has higher acoustic weight than high C6(84)
    notesBass = [NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.0, offsetSec=0.5, velocity=80)]
    notesHigh = [NoteEvent(instrumentId="piano_rh", midiPitch=84, onsetSec=0.0, offsetSec=0.5, velocity=80)]
    _, nBass, _ = computeDeconfoundedExcitationCurve(notesBass, [], [(0.0, 0.5)], np.array([-20.0]), set())
    _, nHigh, _ = computeDeconfoundedExcitationCurve(notesHigh, [], [(0.0, 0.5)], np.array([-20.0]), set())
    assert float(nBass[0]) > float(nHigh[0]) * 1.5, f"Register weight missing: bass={nBass[0]}, high={nHigh[0]}"

    # Exponential sustain decay: pedaled note decays smoothly across beats 0..3 (monotonically decreasing N_phys!)
    ped = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=2.5)]
    nOne = [NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=0.3, velocity=80)]
    _, nDec, hasDec = computeDeconfoundedExcitationCurve(nOne, ped, beatSpans[:4], np.full(4, -28.0), set())
    assert bool(np.all(hasDec))
    assert float(nDec[0]) > float(nDec[1]) > float(nDec[2]) > float(nDec[3]) > 0.0


def test_cp3a_r06_plane2_pla_dp_plateau_ramp_subito_messa_di_voce_and_satie_5db() -> None:
    """[CP3A R-06] Plane-2 3-regime PLA DP: flat Satie 5 dB -> 0 ramps; crescendo+dim -> 0-div touching; subito preserved."""
    table = MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"]
    levelDbs = np.array([table[lv] for lv in _MUSESOUNDS_DYN_ORDER], dtype=np.float64)

    # (a) Quiet Satie 5 dB ripple around -45 dB (pp..p) -> Regime P plateau, ZERO phantom ramps!
    rng = np.random.default_rng(7)
    satieLDyn = -45.0 + 0.9 * np.sin(np.linspace(0.0, 4.0 * np.pi, 32)) + 0.25 * rng.standard_normal(32)
    segsSatie = solvePlane2HairpinPlaDp(satieLDyn, np.ones(32, dtype=bool), levelDbs, breakBeats=set())
    rampsSatie = [s for s in segsSatie if s.regime == "R"]
    assert len(rampsSatie) == 0, f"Satie flat quiet piece fabricated phantom ramps: {rampsSatie}"

    # (b) Messa di voce: Beats 0..4 crescendo (-46 -> -34 dB), Beats 4..8 diminuendo (-34 -> -46 dB) -> C^0 0-div touching!
    lMdv = np.array([-46.0, -43.0, -40.0, -37.0, -34.0, -37.0, -40.0, -43.0, -46.0], dtype=np.float64)
    beatSpans = [(k * 0.5, (k + 1) * 0.5) for k in range(9)]
    dynsMdv = ["pp", "p", "mp", "mf", "f", "mf", "mp", "p", "pp"]
    hps, nPrint, _nPerf, _ = buildDualEntitySphereHairpins(
        beatPlaybackDynamics=dynsMdv,
        beatSpans=beatSpans,
        smoothBeatRmsDb=lMdv,
        printedBarDyns=["pp", "f", "pp"],
        suddenBeats=set(),
        suddenBars=set(),
        beatsPerBar=4,
        leadInstrumentId="piano_rh",
        excCurveLDyn=lMdv,
    )
    assert len(hps) == 2 and [h.wedgeType for h in hps] == ["crescendo", "diminuendo"]
    assert hps[0].endSec == pytest.approx(hps[1].startSec, abs=1e-6), (
        f"Broken gap trim tore messa di voce apart: {hps[0].endSec} vs {hps[1].startSec}"
    )

    # (c) Hard subito cliff at beat 8 (+14 dB jump) with breakBeats={8} -> zero ramp smearing across beat 8!
    lSubito = np.array([-46.0] * 8 + [-32.0] * 8, dtype=np.float64)
    segsSub = solvePlane2HairpinPlaDp(lSubito, np.ones(16, dtype=bool), levelDbs, breakBeats={8})
    assert len(segsSub) >= 2
    for seg in segsSub:
        assert not (seg.startBeat < 8 < seg.endBeat), f"PLA DP smeared across subito break beat 8: {seg}"


def test_cp3a_n5_transient_fz_and_fp_spike_detector_and_state_tensor_ssa_slot() -> None:
    """[CP3A N5 + SSA] Detect single-attack fz & fp acoustic impulses and enforce excCurveLDyn SSA single-writer."""
    sr = 22050
    t = np.arange(sr * 5, dtype=np.float64) / float(sr)
    # 10 beats @ 120 BPM (0.5s/beat): quiet 0.03 background, huge spike at beat 2 (t=1.0s) dropping back to 0.03 (fp!),
    # and strong spike at beat 6 (t=3.0s, 4 beats later) staying relatively loud (fz!).
    amp = np.full_like(t, 0.03)
    amp[(t >= 1.00) & (t < 1.12)] = 0.25  # fp spike then drops back to 0.03!
    amp[(t >= 3.00) & (t < 3.15)] = 0.42  # fz spike
    amp[(t >= 3.15) & (t < 4.50)] = 0.20  # stays relatively loud (< 8 dB drop)
    audio = (amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    beatSpans = [(k * 0.5, (k + 1) * 0.5) for k in range(10)]
    vels = [62, 64, 114, 58, 60, 62, 120, 96, 94, 92]
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4, velocity=vels[k])
        for k in range(10)
    ]
    events = detectTransientSpikes(notes, audio, sr, beatSpans, leadInstrumentId="piano_rh")
    assert all(isinstance(e, TransientDynamicEvent) for e in events)
    marksByBeat = {int(round(e.onsetSec / 0.5)): e.mark for e in events}
    assert marksByBeat.get(2) == "fp", f"Expected fp at beat 2 (loud spike -> quiet drop), got {events}"
    assert marksByBeat.get(6) in ("fz", "sfz"), f"Expected fz/sfz at beat 6 (loud spike staying loud), got {events}"
    assert 7 not in marksByBeat, f"Flat loud continuation at beat 7 must NOT fire transient spike: {events}"

    # StateTensor SSA ownership for excCurveLDyn
    assert SINGLE_WRITER_OWNERS.get("excCurveLDyn") == "GlobalController"
    with StateTensor.openRun("cp3a_ssa_test", sampleRate=sr, durationSec=4.0) as z:
        z.commitSlot("excCurveLDyn", "GlobalController", np.zeros(8, dtype=np.float64))
        with pytest.raises(RuntimeError):
            z.commitSlot("excCurveLDyn", "GlobalController", np.ones(8, dtype=np.float64))


def test_cp3a_global_controller_matrix_coupling_exc_curve_and_by_instrument_dyns() -> None:
    """[CP3A R-06b] GlobalController commits excCurveLDyn to StateTensor and populates beatPlaybackDynamicsByInstrument."""
    from engine.conductor.GlobalController import runGlobalController
    from engine.Config import loadPreset
    from engine.Schema import CandidateNoteGraph

    sr = 22050
    t = np.arange(sr * 8, dtype=np.float64) / float(sr)
    env = np.linspace(0.05, 0.35, len(t))
    audio = (env * np.sin(2.0 * np.pi * 261.63 * t)).astype(np.float32)
    notes = [
        NoteEvent(
            instrumentId="piano_rh" if i % 2 == 0 else "piano_lh",
            midiPitch=64 if i % 2 == 0 else 48,
            onsetSec=i * 0.5,
            offsetSec=i * 0.5 + 0.45,
            velocity=65 + min(50, i * 3),
        )
        for i in range(16)
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=8.0,
        tempoBpm=120.0,
        beatTimesSec=[i * 0.5 for i in range(17)],
        notes=notes,
    )
    preset = loadPreset("solo_piano")
    with StateTensor.openRun("cp3a_gc_matrix", sampleRate=sr, durationSec=8.0) as z:
        outG, _, _ = runGlobalController(g, audio, preset, sampleRate=sr, stateTensor=z)
        assert "excCurveLDyn" in z.slots, "GlobalController failed to commit excCurveLDyn to StateTensor!"
        excArr = z.readSlot("excCurveLDyn", "test")
        assert len(excArr) == len(outG.beatPlaybackDynamics)
        assert "piano_rh" in outG.beatPlaybackDynamicsByInstrument
        assert outG.beatPlaybackDynamicsByInstrument["piano_rh"] == outG.beatPlaybackDynamics
