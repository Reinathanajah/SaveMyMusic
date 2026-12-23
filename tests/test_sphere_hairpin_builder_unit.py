from __future__ import annotations

import numpy as np
import pytest

from engine.conductor.SphereHairpinBuilder import (
    _extendMonotonicRamp,
    _extractRawRamps,
    _selectVisiblePrintRamps,
    buildDualEntitySphereHairpins,
    syncDualEntitySphereHairpins,
)
from engine.Config import loadPreset
from engine.Schema import CandidateNoteGraph, NoteEvent


def test_fx121_1_extract_raw_ramps_signed_drms_blocks_inverted_crescendo_and_diminuendo() -> None:
    """
    Audit #42 [F-01]:
      _extractRawRamps MUST check directional signed dRms (crescendo requires eDb[kEnd] > eDb[kStart],
      diminuendo requires eDb[kEnd] < eDb[kStart]) instead of abs(eDb[kEnd] - eDb[kStart]).
      NaN in eDb must also be rejected cleanly.
    """
    # (a) Dynamics rise p(2) -> mp(3) -> f(5), but live RMS DROPS -5.0 dB (-24 -> -29 dB)
    idxsUp = [2, 2, 3, 4, 5, 5]
    eDbDrop = np.array([-24.0, -24.0, -25.5, -27.2, -29.0, -29.0], dtype=np.float64)
    rampsInvCresc = _extractRawRamps(idxsUp, eDbDrop, [(0, 5)], set())
    assert rampsInvCresc == [], (
        f"abs(dRms) emitted inverted crescendo over -5 dB audio drop: {rampsInvCresc}"
    )

    # (b) Dynamics fall f(5) -> mp(3) -> p(2), but live RMS RISES +5.0 dB (-30 -> -25 dB)
    idxsDown = [5, 5, 4, 3, 2, 2]
    eDbRise = np.array([-30.0, -30.0, -28.5, -26.8, -25.0, -25.0], dtype=np.float64)
    rampsInvDim = _extractRawRamps(idxsDown, eDbRise, [(0, 5)], set())
    assert rampsInvDim == [], (
        f"abs(dRms) emitted inverted diminuendo over +5 dB audio rise: {rampsInvDim}"
    )

    # (c) Genuine directional crescendo & diminuendo ARE emitted with positive directional magnitude
    rampsOkCresc = _extractRawRamps(idxsUp, eDbRise, [(0, 5)], set())
    assert len(rampsOkCresc) == 1 and rampsOkCresc[0][2] == 1 and rampsOkCresc[0][3] > 4.0

    rampsOkDim = _extractRawRamps(idxsDown, eDbDrop, [(0, 5)], set())
    assert len(rampsOkDim) == 1 and rampsOkDim[0][2] == -1 and rampsOkDim[0][3] > 4.0

    # (d) NaN in eDb must NOT leak into rawRamps
    eDbNan = eDbRise.copy()
    eDbNan[4] = float("nan")
    assert _extractRawRamps(idxsUp, eDbNan, [(0, 5)], set()) == []


def test_fx121_2_messa_di_voce_preserved_and_long_piece_second_half_not_starved() -> None:
    """
    Audit #42 [F-04]:
      (a) Classic messa di voce (< followed immediately by >) MUST keep BOTH hairpins visible.
      (b) Long 140-bar piece MUST NOT be capped at 24 visible hairpins or starve the second half.
    """
    # (a) Messa di voce: beats 1..4 crescendo (p -> f, +8 dB), beats 4..8 diminuendo (f -> p, -8 dB)
    beatDyns = ["p", "p", "mp", "mf", "f", "mf", "mp", "p", "p", "p", "p", "p"]
    beatSpans = [(k * 0.5, (k + 1) * 0.5) for k in range(12)]
    rmsDb = np.array(
        [-34.0, -34.0, -31.0, -28.0, -25.0, -27.5, -30.5, -33.5, -34.0, -34.0, -34.0, -34.0],
        dtype=np.float64,
    )
    hps, nPrint, _nPerf, _ = buildDualEntitySphereHairpins(
        beatPlaybackDynamics=beatDyns,
        beatSpans=beatSpans,
        smoothBeatRmsDb=rmsDb,
        printedBarDyns=["p", "f", "p"],
        suddenBeats=set(),
        suddenBars=set(),
        beatsPerBar=4,
        leadInstrumentId="piano_rh",
    )
    visTypes = [h.wedgeType for h in hps if not h.hidden]
    assert nPrint >= 2 and visTypes == ["crescendo", "diminuendo"], (
        f"Messa di voce (< >) was killed by rigid 4-beat spacing: {hps}"
    )

    # (b) Long 140-bar (560-beat) piece: 28 strong ramps in first half (dRms=9 dB) + 10 in second half (dRms=5 dB)
    nBeats = 560
    idxs = [2] * nBeats
    rawRamps: list[tuple[int, int, int, float, bool]] = []
    # First half: 28 spaced ramps (beats 0..279, every 10 beats)
    for i in range(28):
        k0, k1 = i * 10, i * 10 + 4
        idxs[k0], idxs[k1] = 2, 5
        rawRamps.append((k0, k1, 1, 9.0, True))
    # Second half: 10 spaced ramps (beats 320..520, every 20 beats)
    for j in range(10):
        k0, k1 = 320 + j * 20, 320 + j * 20 + 4
        idxs[k0], idxs[k1] = 2, 5
        rawRamps.append((k0, k1, 1, 5.0, True))

    chosen = _selectVisiblePrintRamps(rawRamps, idxs, nBeats=nBeats, bpb=4)
    assert len(chosen) > 24, f"Hard cap min(24, ...) truncated 140-bar piece to {len(chosen)} visible hairpins!"
    secondHalfChosen = [ri for ri in chosen if rawRamps[ri][0] >= 280]
    assert len(secondHalfChosen) >= 5, (
        f"Second half of 140-bar piece starved of visible hairpins: {len(secondHalfChosen)}"
    )


def test_fx121_2_sync_reads_camel_and_snake_case_breakpoints_for_subito() -> None:
    """
    Audit #42 [F-03]:
      syncDualEntitySphereHairpins MUST read camelCase (suddenTempoBreakpoints / suddenDynamicBreakpoints)
      as well as snake_case so subito dynamic breaks split ramp segments cleanly.
    """
    sr = 22050
    preset = loadPreset("solo_piano")
    # 4 bars (16 beats @ 120 BPM = 8.0 s): Bars 1-2 rise p -> ff, then SUBITO drop at Bar 3 (beat 8) to pp!
    bts = [k * 0.5 for k in range(16)]
    t = np.arange(int(8.0 * sr), dtype=np.float64) / float(sr)
    amp = np.where(t < 4.0, np.linspace(0.03, 0.35, len(t)), 0.02)
    audio = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    dyns = ["p", "p", "mp", "mf", "f", "f", "ff", "ff", "pp", "pp", "pp", "pp", "pp", "pp", "pp", "pp"]
    notes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=64, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4,
            velocity=80, dynamic=dyns[k],
        )
        for k in range(16)
    ]
    gCamel = CandidateNoteGraph(
        presetName="solo_piano", durationSec=8.0, tempoBpm=120.0,
        beatTimesSec=bts, beatTemposBpm=[120.0] * 16, beatPlaybackDynamics=dyns, notes=notes,
        globalControllerReport={"suddenTempoBreakpoints": [], "suddenDynamicBreakpoints": [3]},
    )
    gSnake = gCamel.model_copy(
        update={"globalControllerReport": {"sudden_tempo_breakpoints": [], "sudden_dynamic_breakpoints": [3]}}
    )

    outCamel = syncDualEntitySphereHairpins(gCamel, audio, preset, sampleRate=sr)
    outSnake = syncDualEntitySphereHairpins(gSnake, audio, preset, sampleRate=sr)

    # No hairpin may cross the subito Bar 3 boundary at t = 4.0 s!
    for hp in outCamel.hairpins:
        assert not (hp.startSec < 4.0 - 1e-3 and hp.endSec > 4.0 + 1e-3), (
            f"camelCase suddenDynamicBreakpoints ignored; hairpin crossed subito t=4.0s: {hp}"
        )
    assert [(h.startSec, h.endSec, h.wedgeType) for h in outCamel.hairpins] == [
        (h.startSec, h.endSec, h.wedgeType) for h in outSnake.hairpins
    ], f"camelCase vs snake_case sync diverged: {outCamel.hairpins} vs {outSnake.hairpins}"
    assert "spherePrintHairpins" in (outCamel.globalControllerReport or {})
    assert "sphere_print_hairpins" not in (outCamel.globalControllerReport or {})


def test_fx121_2_extend_monotonic_ramp_dwell_plateau_and_no_overshoot() -> None:
    """
    Audit #42 [F-02, H-06]:
      (a) _extendMonotonicRamp bridges RMSGainCalibrator's 8-beat dwell plateau (p -> mp -> mf).
      (b) _extendMonotonicRamp strictly respects its max span bound without overshooting by +1..+2 beats.
    """
    # (a) 8-beat dwell plateau: p (0..7) -> mp (8..15) -> mf (16..23)
    idxsDwell = [2] * 8 + [3] * 8 + [4] * 8
    kEnd = _extendMonotonicRamp(idxsDwell, kChg=8, p=0, bIncl=23, sgn=1)
    assert kEnd == 16, f"_extendMonotonicRamp failed to bridge 8-beat dwell plateau: got kEnd={kEnd}"

    # (b) Strict cap enforcement (no overshoot on +2 step at boundary!)
    # Monotonic step every 2 beats across 24 beats -> with maxSpan=6, kEnd - max(p, kChg-1) MUST be <= 6!
    idxsStep = [i // 2 for i in range(24)]  # 0,0, 1,1, 2,2, 3,3, 4,4, ...
    # kChg=2, baseStart=max(0, 1)=1: at kEnd=6 (span=5), next step is at q=8 (span=7 > 6!) -> MUST stop at 6!
    kEndCapped = _extendMonotonicRamp(idxsStep, kChg=2, p=0, bIncl=23, sgn=1, maxSpan=6)
    assert (kEndCapped - 1) <= 6, f"_extendMonotonicRamp overshot maxSpan=6: kEnd={kEndCapped} (span={kEndCapped - 1})"


def test_fx122_1_extract_printed_bar_dyns_no_wraparound_includes_lh_and_voice2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Audit #42 [F-05]:
      (a) _extractPrintedBarDyns MUST clamp bar index >= 0 (no negative barFirstDyn[-1] wraparound).
      (b) Bars where piano_rh Voice 1 is tacet MUST still read piano_lh / Voice 2 dynamics.
    """
    import engine.conductor.SphereHairpinBuilder as shbMod

    preset = loadPreset("solo_piano")
    bts = [k * 0.5 for k in range(16)]
    # Bar 1: RH Voice 1 plays pp; Bar 2: RH Voice 1 tacet, LH plays ff; Bar 3: RH Voice 2 plays p; Bar 4: RH Voice 1 plays mf
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.1, offsetSec=0.4, velocity=48, voice=1, dynamic="pp"),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=2.1, offsetSec=2.4, velocity=108, voice=1, dynamic="ff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=4.1, offsetSec=4.4, velocity=56, voice=2, dynamic="p"),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=6.1, offsetSec=6.4, velocity=80, voice=1, dynamic="mf"),
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=8.0, tempoBpm=120.0, beatTimesSec=bts, notes=notes,
    )
    printed = shbMod._extractPrintedBarDyns(g, preset, "piano_rh", nBars=4, beatsPerBar=4)
    assert printed == ["pp", "ff", "p", "mf"], f"LH / Voice-2 blind in _extractPrintedBarDyns: {printed}"

    # Anacrusis / 0-index must clamp to Bar 0, NEVER wrap into Bar -1 (last bar)!
    monkeypatch.setattr(shbMod, "_noteBarIndex", lambda *a, **k: 0)
    gWrap = CandidateNoteGraph(
        presetName="solo_piano", durationSec=8.0, tempoBpm=120.0, beatTimesSec=bts,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.4, velocity=100, dynamic="ff")],
    )
    pWrap = shbMod._extractPrintedBarDyns(gWrap, preset, "piano_rh", nBars=4, beatsPerBar=4)
    assert pWrap[0] == "ff", f"0-index wrapped into barFirstDyn[-1] instead of bar 0: {pWrap}"


def test_fx122_1_reconcile_interior_monotonicity_hidden_vs_visible_and_no_drift() -> None:
    """
    Audit #42 [F-06, H-04, H-05, M-05]:
      (a) reconcileHairpinsToCalibratedDynamics drops crescendo with interior valley/overshoot
          (p -> pp -> mf or p -> ff -> mf) and diminuendo with interior spike (f -> ff -> p).
      (b) Visible (hidden=False) hairpin contradicted by printed note dynamics (ff -> pp) is dropped,
          while hidden (hidden=True) playback hairpin on monotonic beatPlaybackDynamics is preserved.
      (c) Handles empty beatTimesSec without silently skipping & updates globalControllerReport counts.
    """
    from engine.conductor.SphereHairpinBuilder import reconcileHairpinsToCalibratedDynamics
    from engine.Schema import HairpinEvent

    bts = [k * 0.5 for k in range(12)]
    # Beats 0..3: p -> pp -> mf (valley below start!); Beats 4..7: f -> ff -> p (spike above start!);
    # Beats 8..11: genuine monotonic p -> mp -> mf -> f
    dyns = ["p", "pp", "mp", "mf", "f", "ff", "mp", "p", "p", "mp", "mf", "f"]
    notes = [
        # On beats 8..11, printed dynamics are REVERSED (ff -> pp) to contradict visible hairpin!
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=4.0, offsetSec=4.4, velocity=110, dynamic="ff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=5.5, offsetSec=5.9, velocity=45, dynamic="pp"),
    ]
    hps = [
        HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=0.0, endSec=1.5, startDynamic="p", endDynamic="mf", hidden=False, source="sphere_print"),
        HairpinEvent(instrumentId="piano_rh", wedgeType="diminuendo", startSec=2.0, endSec=3.5, startDynamic="f", endDynamic="p", hidden=False, source="sphere_print"),
        HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=4.0, endSec=5.5, startDynamic="p", endDynamic="f", hidden=False, source="sphere_print"),
        HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=4.0, endSec=5.5, startDynamic="p", endDynamic="f", hidden=True, source="sphere_perform"),
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=6.0, tempoBpm=120.0,
        beatTimesSec=bts, beatTemposBpm=[120.0] * 12, beatPlaybackDynamics=dyns,
        notes=notes, hairpins=hps,
        globalControllerReport={"spherePrintHairpins": 3, "spherePerformHairpins": 1},
    )
    out = reconcileHairpinsToCalibratedDynamics(g)
    # Only the hidden monotonic crescendo on beats 8..11 survives!
    assert len(out.hairpins) == 1 and out.hairpins[0].hidden is True, (
        f"Non-monotonic interior or contradicted visible hairpin survived reconcile: {out.hairpins}"
    )
    assert (out.globalControllerReport or {}).get("spherePrintHairpins") == 0
    assert (out.globalControllerReport or {}).get("spherePerformHairpins") == 1

    # Empty beatTimesSec must still reconcile using tempoBpm fallback (not silent skip!)
    gNoBts = g.model_copy(update={"beatTimesSec": []})
    outNoBts = reconcileHairpinsToCalibratedDynamics(gNoBts)
    assert len(outNoBts.hairpins) == 1 and outNoBts.hairpins[0].hidden is True


def test_fx122_2_measure_beat_spans_stereo_nan_sr_back_to_back_and_ensemble() -> None:
    """
    Audit #42 [F-07, H-01, H-02, H-03, H-06, M-03]:
      (a) _measureBeatSpansAndRms supports stereo (2,N)/(N,2), handles empty audio safely,
          and fails loud on NaN/Inf or sampleRate <= 0 (NEVER masks NaN as -100 dB!).
      (b) Back-to-back ramps never emit endSec == startSec (strict prev.endSec < next.startSec & endSec > startSec).
      (c) syncDualEntitySphereHairpins fails loud on timeSigDen == 0 & supports multi-instrument ensembles.
    """
    from engine.conductor.SphereHairpinBuilder import _measureBeatSpansAndRms

    sr = 22050
    t = np.arange(sr * 4, dtype=np.float64) / float(sr)
    mono = (0.20 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereoChF = np.stack([mono, mono], axis=0)  # (2, N)
    stereoChL = np.stack([mono, mono], axis=1)  # (N, 2)
    bts = [k * 0.5 for k in range(8)]

    _, rmsMono = _measureBeatSpansAndRms(mono, sr, bts, 4.0, 120.0, 8)
    _, rmsChF = _measureBeatSpansAndRms(stereoChF, sr, bts, 4.0, 120.0, 8)
    _, rmsChL = _measureBeatSpansAndRms(stereoChL, sr, bts, 4.0, 120.0, 8)
    assert np.allclose(rmsChF, rmsMono, atol=1e-4), f"Stereo (2,N) corrupted RMS: {rmsChF} vs {rmsMono}"
    assert np.allclose(rmsChL, rmsMono, atol=1e-4), f"Stereo (N,2) corrupted RMS: {rmsChL} vs {rmsMono}"

    # Empty audio handled cleanly without IndexError
    spansEmpty, rmsEmpty = _measureBeatSpansAndRms(np.zeros(0, dtype=np.float32), sr, bts, 4.0, 120.0, 4)
    assert len(spansEmpty) == 4 and np.allclose(rmsEmpty, -100.0)

    # NaN in audio MUST fail-loud (never silently become -100 dB!) & sampleRate <= 0 MUST fail-loud
    nanAudio = mono.copy()
    nanAudio[100] = float("nan")
    with pytest.raises(ValueError):
        _measureBeatSpansAndRms(nanAudio, sr, bts, 4.0, 120.0, 8)
    with pytest.raises(ValueError):
        _measureBeatSpansAndRms(mono, 0, bts, 4.0, 120.0, 8)

    # (b) Back-to-back messa di voce ramps MUST satisfy strict prev.endSec < cur.startSec & endSec > startSec
    beatDyns = ["p", "p", "mp", "mf", "f", "mf", "mp", "p", "p", "p", "p", "p"]
    beatSpans = [(k * 0.5, (k + 1) * 0.5) for k in range(12)]
    rmsDb = np.array([-34.0, -34.0, -31.0, -28.0, -25.0, -27.5, -30.5, -33.5, -34.0, -34.0, -34.0, -34.0])
    hps, _, _, _ = buildDualEntitySphereHairpins(
        beatDyns, beatSpans, rmsDb, ["p", "f", "p"], set(), set(), 4, "piano_rh",
    )
    assert len(hps) >= 2
    for hp in hps:
        assert hp.endSec > hp.startSec
    for i in range(1, len(hps)):
        assert hps[i - 1].endSec < hps[i].startSec, (
            f"Back-to-back hairpins share exact timestamp endSec==startSec: {hps[i - 1]} vs {hps[i]}"
        )

    # (c) timeSigDen == 0 fails loud & multi-instrument ensemble (chamber_strings) is synchronized (not silent no-op!)
    ensPreset = loadPreset("chamber_strings")
    t8 = np.arange(sr * 6, dtype=np.float64) / float(sr)
    rampAudio = (np.linspace(0.03, 0.35, len(t8)) * np.sin(2.0 * np.pi * 440.0 * t8)).astype(np.float32)
    ensNotes = [
        NoteEvent(instrumentId=ensPreset.instruments[0].id, midiPitch=69, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4, velocity=80)
        for k in range(12)
    ]
    gEns = CandidateNoteGraph(
        presetName=ensPreset.name, durationSec=6.0, tempoBpm=120.0,
        beatTimesSec=[k * 0.5 for k in range(12)], beatTemposBpm=[120.0] * 12,
        beatPlaybackDynamics=["p", "p", "mp", "mf", "f", "ff", "ff", "ff", "ff", "ff", "ff", "ff"],
        notes=ensNotes,
    )
    outEns = syncDualEntitySphereHairpins(gEns, rampAudio, ensPreset, sampleRate=sr)
    assert len(outEns.hairpins) >= 1 and outEns.hairpins[0].instrumentId == ensPreset.instruments[0].id, (
        f"Ensemble syncDualEntitySphereHairpins was silent no-op: {outEns.hairpins}"
    )

    gBadDen = gEns.model_construct(
        presetName=ensPreset.name, durationSec=6.0, tempoBpm=120.0,
        timeSigNum=4, timeSigDen=0,
        beatTimesSec=[k * 0.5 for k in range(12)], beatTemposBpm=[120.0] * 12,
        beatPlaybackDynamics=["p", "p", "mp", "mf", "f", "ff", "ff", "ff", "ff", "ff", "ff", "ff"],
        notes=ensNotes,
    )
    with pytest.raises(ValueError):
        syncDualEntitySphereHairpins(gBadDen, rampAudio, ensPreset, sampleRate=sr)


def test_rf2b3_39_rollercoaster_interior_monotonicity_rejected() -> None:
    """[RF2B3-39] Rollercoaster [2,5,2,5]/[1,6,1,6]/[5,2,5,2] rejected; monotonic ramps & plateaus accepted."""
    from engine.conductor.SphereHairpinBuilder import (
        _isHairpinMonotonic,
        reconcileHairpinsToCalibratedDynamics,
    )
    from engine.Schema import HairpinEvent

    assert _isHairpinMonotonic("crescendo", [2, 5, 2, 5]) is False
    assert _isHairpinMonotonic("crescendo", [1, 6, 1, 6]) is False
    assert _isHairpinMonotonic("diminuendo", [5, 2, 5, 2]) is False
    assert _isHairpinMonotonic("crescendo", [2, 3, 4, 5]) is True
    assert _isHairpinMonotonic("crescendo", [2, 2, 4, 5]) is True
    assert _isHairpinMonotonic("diminuendo", [5, 4, 3, 2]) is True

    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5],
        beatTemposBpm=[120.0] * 4,
        beatPlaybackDynamics=["p", "f", "p", "f"],
        hairpins=[
            HairpinEvent(
                instrumentId="piano_rh", wedgeType="crescendo",
                startSec=0.0, endSec=1.5, startDynamic="p", endDynamic="f",
                hidden=True, source="sphere_perform",
            )
        ],
    )
    out = reconcileHairpinsToCalibratedDynamics(g)
    assert len(out.hairpins) == 0


def test_rf2b3_40_duet_preserves_other_inst_hairpins_and_generic_two_staff_lead() -> None:
    """[RF2B3-40] syncDualEntitySphereHairpins preserves non-sphere hairpins of other instruments & generic 2-staff lead."""
    from engine.conductor.SphereHairpinBuilder import _selectSyncLeadInstrument
    from engine.Schema import HairpinEvent, InstrumentationPreset, InstrumentSpec

    sr = 22050
    duetPreset = InstrumentationPreset(
        name="vln_cello",
        instruments=[
            InstrumentSpec(
                id="violin", name="Violin", abbreviation="Vln", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=103,
            ),
            InstrumentSpec(
                id="cello", name="Cello", abbreviation="Vc", family="strings",
                musicxmlSound="strings.cello", midiProgram=43, midiMin=36, midiMax=76,
            ),
        ],
    )
    t = np.arange(sr * 6, dtype=np.float64) / float(sr)
    rampAudio = (np.linspace(0.03, 0.35, len(t)) * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    notes = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4, velocity=80)
        for k in range(12)
    ] + [
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.4, velocity=70)
        for k in range(6)
    ]
    celloHp = HairpinEvent(
        instrumentId="cello", wedgeType="diminuendo",
        startSec=0.5, endSec=2.5, startDynamic="f", endDynamic="p",
        hidden=False, source="conductor",
    )
    gDuet = CandidateNoteGraph(
        presetName="vln_cello", durationSec=6.0, tempoBpm=120.0,
        beatTimesSec=[k * 0.5 for k in range(12)], beatTemposBpm=[120.0] * 12,
        beatPlaybackDynamics=["p", "p", "mp", "mf", "f", "ff", "ff", "ff", "ff", "ff", "ff", "ff"],
        notes=notes, hairpins=[celloHp],
    )
    outDuet = syncDualEntitySphereHairpins(gDuet, rampAudio, duetPreset, sampleRate=sr)
    assert any(h.instrumentId == "cello" and h.wedgeType == "diminuendo" for h in outDuet.hairpins)

    harpPreset = InstrumentationPreset(
        name="solo_harp",
        instruments=[
            InstrumentSpec(
                id="harp_rh", name="Harp RH", abbreviation="Hrp", family="strings",
                musicxmlSound="pluck.harp", midiProgram=47, midiMin=48, midiMax=103,
            ),
            InstrumentSpec(
                id="harp_lh", name="Harp LH", abbreviation="Hrp", family="strings",
                musicxmlSound="pluck.harp", midiProgram=47, midiMin=24, midiMax=72,
            ),
        ],
    )
    gHarp = CandidateNoteGraph(
        presetName="solo_harp", durationSec=2.0, tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="harp_lh", midiPitch=48, onsetSec=0.0, offsetSec=0.5)],
    )
    assert _selectSyncLeadInstrument(harpPreset, gHarp) == "harp_lh"


def test_rf2b3_41_compound_68_eighth_note_splits_hairpin_at_bar2_and_no_unused_import() -> None:
    """[RF2B3-41] 6/8 eighth-note (24 beats, dt=0.25s) splits suddenDynamicBreakpoints=[2] at beat 6 (1.50s)."""
    import engine.conductor.SphereHairpinBuilder as shbMod

    sr = 22050
    preset = loadPreset("solo_piano")
    bts = [0.25 * i for i in range(24)]
    t = np.arange(int(6.0 * sr), dtype=np.float64) / float(sr)
    amp = np.linspace(0.02, 0.35, len(t))
    audio = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    dyns = (
        ["pp", "pp", "pp", "p", "p", "mp"]
        + ["mf", "f", "ff", "ff", "ff", "ff"]
        + ["ff"] * 12
    )
    notes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=64, onsetSec=bts[k], offsetSec=bts[k] + 0.20,
            velocity=80, dynamic="mf",
        )
        for k in range(24)
    ]
    g68 = CandidateNoteGraph(
        presetName="solo_piano", durationSec=6.0, tempoBpm=120.0,
        timeSigNum=6, timeSigDen=8,
        beatTimesSec=bts, beatTemposBpm=[240.0] * 24, beatPlaybackDynamics=dyns,
        notes=notes,
        globalControllerReport={"suddenTempoBreakpoints": [], "suddenDynamicBreakpoints": [2]},
    )
    out68 = syncDualEntitySphereHairpins(g68, audio, preset, sampleRate=sr)
    assert len(out68.hairpins) >= 1
    for hp in out68.hairpins:
        assert not (hp.startSec < 1.50 - 1e-3 and hp.endSec > 1.50 + 1e-3), (
            f"6/8 eighth-note Bar 2 sudden break at 1.50s was ignored (wrong beatsPerBar): {hp}"
        )
    assert not hasattr(shbMod, "mapTimeToFractionalBeat")

