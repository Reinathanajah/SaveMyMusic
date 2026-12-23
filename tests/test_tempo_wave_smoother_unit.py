from __future__ import annotations

import time

import numpy as np
import pytest

import engine.conductor.TempoWaveSmoother as twsMod
from engine.conductor.RoutingPolicy import MUSESOUNDS_1NOTE_DBFS, _MUSESOUNDS_DYN_ORDER
from engine.conductor.TempoWaveSmoother import (
    _computeRawPrintedRanks,
    _estimateBeatEffectivePolyphony,
    _printedRankBoundsForBeat,
    _shouldStepPrintedDynamic,
    _solveGlobalPrintedDynamics,
    _stepInverseBeatDynamics,
)
from engine.Schema import NoteEvent, PedalEvent


def test_fx123_1_estimate_polyphony_o_n_log_b_pedal_contract_and_a7_sustain() -> None:
    """
    Audit #43 [F-01, F-02, H-02]:
      (a) _estimateBeatEffectivePolyphony runs in O((N + P) log B) via searchsorted (fast on 4k notes x 1k beats).
      (b) Recognizes PedalEvent sustain (pedalType=='sustain' / ccNumber==64) & extends A7-trimmed notatedOffsetSec
          under active sustain pedal so ringing beats stay hasNotes=True, nEff>0, including monophonic arpeggios.
      (c) Ignores una_corda (ccNumber=67) and does not inflate tiny 1 ms spillover from prior beat to 0.18.
    """
    # (a) O((N + P) log B) performance test: 4,000 notes across 1,000 beats
    beatSpansLong = [(k * 0.5, (k + 1) * 0.5) for k in range(1000)]
    notesLong = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=60 + (i % 12),
            onsetSec=(i % 1000) * 0.5, offsetSec=(i % 1000) * 0.5 + 0.4, velocity=80,
        )
        for i in range(4000)
    ]
    t0 = time.perf_counter()
    nEffLong, hasLong = _estimateBeatEffectivePolyphony(notesLong, [], beatSpansLong)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.35, f"_estimateBeatEffectivePolyphony still O(N*B) slow: {elapsed:.3f}s"
    assert bool(np.all(hasLong)) and float(np.mean(nEffLong)) == pytest.approx(3.2, abs=0.2)

    # (b) A7 dual-offset sustain awareness: short notated key release (0.25 s) under sustain pedal [0.0, 2.0]
    beatSpans4 = [(k * 0.5, (k + 1) * 0.5) for k in range(4)]
    shortPedNote = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.25, velocity=80)
    ]
    sustainPed = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=2.0)]
    nEffSus, hasSus = _estimateBeatEffectivePolyphony(shortPedNote, sustainPed, beatSpans4)
    assert hasSus[1] and hasSus[2] and hasSus[3], (
        f"A7 pedaled string ringing on beats 1..3 lost (hasNotes={hasSus}, nEff={nEffSus})"
    )
    assert nEffSus[0] > 1.0, f"Monophonic pedaled note missed sustain boost: nEff[0]={nEffSus[0]}"

    # (c) Una corda (ccNumber=67) does NOT sustain; 1 ms overhang into beat 1 does not inflate to 0.18
    unaCorda = [PedalEvent(ccNumber=67, pedalType="una_corda", startSec=0.0, endSec=2.0)]
    overhangNote = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.501, velocity=80)
    ]
    nEffUc, _ = _estimateBeatEffectivePolyphony(overhangNote, unaCorda, beatSpans4)
    assert nEffUc[1] < 0.05, f"1 ms spillover inflated beat 1 nEff to {nEffUc[1]}"


def test_fx123_2_step_inverse_honors_hysteresis_post_rest_opening_and_dynamic_mf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Audit #43 [F-03, M-01]:
      (a) _stepInverseBeatDynamics honors caller hysteresisDb (e.g. 1.0 dB) instead of forcing 3.4 dB floor.
      (b) Opening rest on beat 0 followed by ppp at beat 1 lands directly on 'ppp' (not stuck at 'p' for 8 beats).
      (c) Dynamic 'mf' index lookup (not hardcoded 4).
    """
    table = MUSESOUNDS_1NOTE_DBFS["hammered_plucked_poly"]
    levelDbs = np.array([table[lv] for lv in _MUSESOUNDS_DYN_ORDER], dtype=np.float64)

    # (a) Beat 0..7 at 'f' (-33.67 dB), Beat 8..11 rise +1.65 dB -> 'ff' (-32.02 dB, nearest 'ff'=-31.99, < old 3.4 hijack!)
    hasNotes = np.ones(12, dtype=bool)
    rmsDb = np.array([-20.0] * 8 + [-18.35] * 4, dtype=np.float64)
    boostDb = np.zeros(12, dtype=np.float64)
    climaxDb = table["f"] + 1.65  # beat 0..7 req = -33.67 ('f'), beat 8..11 req = -32.02 ('ff')
    dynsTight, trTight = _stepInverseBeatDynamics(
        hasNotes, rmsDb, boostDb, set(), levelDbs,
        climaxTotalSynDb=climaxDb, liveP95Db=-18.35, hysteresisDb=1.0, beatsPerBar=4, printedBarDyns=None,
    )
    assert dynsTight[0] == "f" and dynsTight[8] == "ff" and trTight >= 1, (
        f"hysteresisDb=1.0 was hijacked to 3.4 dB: {dynsTight}"
    )

    dynsWide, trWide = _stepInverseBeatDynamics(
        hasNotes, rmsDb, boostDb, set(), levelDbs,
        climaxTotalSynDb=climaxDb, liveP95Db=-18.35, hysteresisDb=4.0, beatsPerBar=4, printedBarDyns=None,
    )
    assert dynsWide[8] == "f" and trWide == 0

    # (b) Beat 0 rest, Beat 1 enters at ppp (-60.35 dB) -> MUST land directly on 'ppp' (not clipped to 'p'!)
    hasRestOpen = np.array([False] + [True] * 7, dtype=bool)
    rmsQuiet = np.full(8, -60.35, dtype=np.float64)
    dynsOpen, _ = _stepInverseBeatDynamics(
        hasRestOpen, rmsQuiet, np.zeros(8), set(), levelDbs,
        climaxTotalSynDb=-60.35, liveP95Db=-60.35, hysteresisDb=1.5, beatsPerBar=4, printedBarDyns=None,
    )
    assert dynsOpen[1] == "ppp", f"Post-rest opening trapped above ppp: {dynsOpen}"

    # (c) Dynamic 'mf' lookup when _MUSESOUNDS_DYN_ORDER has 'mf' at index 3 (6-level ladder)
    shortLevels = ("pp", "p", "mp", "mf", "f", "ff")
    shortDbs = np.array([table[lv] for lv in shortLevels], dtype=np.float64)
    monkeypatch.setattr(twsMod, "_MUSESOUNDS_DYN_ORDER", shortLevels)
    dynsNoNotes, _ = _stepInverseBeatDynamics(
        np.zeros(4, dtype=bool), np.full(4, -30.0), np.zeros(4), set(), shortDbs,
        climaxTotalSynDb=-30.0, liveP95Db=-30.0, hysteresisDb=1.5, beatsPerBar=4, printedBarDyns=None,
    )
    assert dynsNoNotes == ["mf"] * 4, f"Hardcoded index 4 selected '{dynsNoNotes[0]}' instead of 'mf' (index 3)!"


def test_fx123_2_printed_bounds_symmetry_eight_level_last_bar_and_tacet_isolation() -> None:
    """
    Audit #43 [F-04, F-05, H-03]:
      (a) _printedRankBoundsForBeat is symmetric +/-2 (no -1/+4 asymmetry on ppp/pp or ff).
      (b) _solveGlobalPrintedDynamics supports full 8-level ppp..fff, allows genuine last-bar dynamic
          changes (no last-bar blindspot), and does not bypass barsSince>=2 on mI<=6.
      (c) _computeRawPrintedRanks excludes tacet bars from rmsP10 & uses absolute anchor against flat-quiet stretch.
    """
    # (a) Symmetric +/-2 bounds
    assert _printedRankBoundsForBeat(0, 4, ["ppp"], _MUSESOUNDS_DYN_ORDER) == (0, 2)
    assert _printedRankBoundsForBeat(0, 4, ["pp"], _MUSESOUNDS_DYN_ORDER) == (0, 3)
    assert _printedRankBoundsForBeat(0, 4, ["ff"], _MUSESOUNDS_DYN_ORDER) == (4, 7)

    # (b) Opening bar oscillation guard (mI<=6 must NOT bypass barsSince >= 2!)
    assert not _shouldStepPrintedDynamic(
        mI=2, curRank=2, tgt=4, barsSince=1, isSudden=False, nxtConfirms=True, minHoldBars=4,
    ), "_shouldStepPrintedDynamic bypassed barsSince>=2 for mI<=6!"

    # Full 8-level ppp..fff + last-bar dynamic change allowed
    barRmsWide = np.array([-48.0, -48.0, -48.0, -48.0, -10.0, -10.0, -10.0, -10.0], dtype=np.float64)
    barVelWide = np.array([24.0, 24.0, 24.0, 24.0, 120.0, 120.0, 120.0, 120.0], dtype=np.float64)
    dynsWide, _ = _solveGlobalPrintedDynamics(8, barRmsWide, barVelWide, [4] * 8, {4}, minHoldBars=4)
    assert dynsWide[0] == "ppp" and dynsWide[-1] == "fff", f"8-level ppp..fff truncated: {dynsWide}"

    # Last bar genuine crescendo step (delta==1 after minHoldBars, non-sudden) MUST be allowed
    barRmsEnd = np.array([-34.0, -34.0, -34.0, -34.0, -34.0, -24.0], dtype=np.float64)
    barVelEnd = np.array([62.0, 62.0, 62.0, 62.0, 62.0, 96.0], dtype=np.float64)
    dynsEnd, _ = _solveGlobalPrintedDynamics(6, barRmsEnd, barVelEnd, [4] * 6, set(), minHoldBars=4)
    assert _MUSESOUNDS_DYN_ORDER.index(dynsEnd[-1]) > _MUSESOUNDS_DYN_ORDER.index(dynsEnd[0]), (
        f"Last-bar dynamic change blocked by nxtConfirms=False blindspot: {dynsEnd}"
    )

    # (c) 20% tacet bars (-60 dB, 0 notes) must NOT pollute rmsP10 and push quiet -38 dB music into f/ff!
    barRmsTacet = np.array([-60.0, -60.0, -39.0, -38.5, -38.0, -38.5, -39.0, -38.0, -38.5, -38.0], dtype=np.float64)
    barVelTacet = np.array([0.0, 0.0, 44.0, 45.0, 46.0, 45.0, 44.0, 46.0, 45.0, 46.0], dtype=np.float64)
    barCountsTacet = [0, 0, 4, 4, 4, 4, 4, 4, 4, 4]
    _, smoothTacet = _computeRawPrintedRanks(10, barRmsTacet, barVelTacet, barCountsTacet, set())
    # Quiet -38 dB / vel 45 music should stay in pp..p..mp (rank <= 3.0), NEVER pushed to f/ff (>= 4.5)!
    assert float(np.max(smoothTacet[2:])) <= 3.0, (
        f"Tacet bars polluted rmsP10 / stretched quiet music into forte: {smoothTacet}"
    )


def test_fx124_1_form_markers_double_final_barline_and_tempo_cliffs_edges_2beat() -> None:
    """
    Audit #43 [F-06, H-01, H-04, H-06, M-03]:
      (a) _addFormMarkerBreakpoints puts 'double_barline' & 'final_barline' at END of measureNumber
          (cut at mIdx + 1, not mIdx!) while 'rehearsal'/'coda'/'segno' stay at START (mIdx).
      (b) _addTempoCliffBreakpoints detects cliffs at k=1, k=nBeats-1, and 2-beat transitions.
      (c) NaN in beatBpms/regimeBoundariesSec and bar array mismatch fail loud with ValueError.
    """
    from engine.Schema import FormMarkerEvent

    # (a) double_barline on Bar 4 & final_barline on Bar 6 (in 8-bar 4/4 piece = 32 beats)
    sb: set[int] = set()
    sbar: set[int] = set()
    markers = [
        FormMarkerEvent(measureNumber=4, markerType="double_barline"),
        FormMarkerEvent(measureNumber=6, markerType="final_barline"),
        FormMarkerEvent(measureNumber=2, markerType="rehearsal"),
    ]
    twsMod._addFormMarkerBreakpoints(markers, beatsPerBar=4, nBeats=32, nBars=8, suddenBeats=sb, suddenBars=sbar)
    # Bar 2 rehearsal -> start of bar 2 (mIdx=1, beat 4)
    # Bar 4 double_barline -> end of bar 4 / start of bar 5 (mIdx=4, beat 16 — NOT bar 3/beat 12!)
    # Bar 6 final_barline -> end of bar 6 / start of bar 7 (mIdx=6, beat 24)
    assert sbar == {1, 4, 6}, f"Wrong form marker bar offsets: {sbar}"
    assert sb == {4, 16, 24}, f"Wrong form marker beat offsets: {sb}"

    # (b) Tempo cliffs at k=1, k=nBeats-1, and 2-beat transition (100 -> 124 -> 160)
    sbEdge: set[int] = set()
    sbarEdge: set[int] = set()
    bpmsK1 = [70.0, 140.0, 140.0, 140.0, 140.0, 140.0, 140.0, 70.0]
    twsMod._addTempoCliffBreakpoints(bpmsK1, beatsPerBar=4, nBars=2, suddenBeats=sbEdge, suddenBars=sbarEdge)
    assert 1 in sbEdge and 7 in sbEdge, f"Edge tempo cliffs at k=1 and k=nBeats-1 missed: {sbEdge}"

    sb2b: set[int] = set()
    sbar2b: set[int] = set()
    # 2-beat jump: 100 -> 122 (+0.287? Use 100 -> 118 -> 150: each step ~0.24..0.34; 100->118 is 0.239 < 0.28, 118->140 is 0.247 < 0.28, 100->140 is 0.485 >= 0.36!)
    bpms2Beat = [100.0, 100.0, 100.0, 100.0, 118.0, 142.0, 142.0, 142.0, 142.0]
    twsMod._addTempoCliffBreakpoints(bpms2Beat, beatsPerBar=4, nBars=3, suddenBeats=sb2b, suddenBars=sbar2b)
    assert (4 in sb2b or 5 in sb2b), f"2-beat tempo transition missed: {sb2b}"

    # (c) NaN & length mismatch fail loud
    with pytest.raises(ValueError):
        twsMod._addTempoCliffBreakpoints([120.0, 120.0, float("nan"), 120.0, 120.0, 120.0], 4, 2, set(), set())
    with pytest.raises(ValueError):
        twsMod._detectIntentionalBreakpoints(
            [120.0] * 8, np.array([-20.0, -20.0, -20.0]), np.array([80.0]), 4, [],
        )


def test_fx124_2_tempo_wave_conservation_240_ceiling_honest_drift_and_nan_sigma_guards() -> None:
    """
    Audit #43 [F-07, H-01, M-02, M-05, R-01]:
      (a) _smoothConnectedTempoWave uses consistent [15, 240] ceiling (no 240->235 crush),
          clamps short segments (segLen<=2) consistently, conserves segment duration, and
          reports honest post-rounding per-segment driftMs.
      (b) NaN/Inf in _smoothConnectedTempoWave, _smoothConnectedEnergyWave, _smoothSegmentArray,
          and _noteBarIndex fails loud (never propagates NaN through gaussian_filter1d!).
      (c) sigma <= 0 and OOB cuts fail loud; dead branch removed; FormMarkerEvent/PedalEvent typed.
    """
    import inspect

    # (a) Fast Presto 238 BPM must NOT be crushed down to 235.0; short segment <= 2 clamped to [15, 240]
    fastBpms = [238.0, 239.0, 237.5, 238.5, 238.0, 239.0, 237.5, 238.5]
    smFast, _, _, driftFast = twsMod._smoothConnectedTempoWave(fastBpms, set(), set(), sigmaBeats=1.65)
    assert min(smFast) > 236.5 and max(smFast) <= 240.0, f"Asymmetric 235 cap crushed Presto 238 BPM: {smFast}"
    assert driftFast < 10.0, f"Time conservation violated on Presto segment: driftMs={driftFast}"

    # Short segment (len 2) with extreme/negative BPM clamped to [15, 240]
    smShort, _, _, _ = twsMod._smoothConnectedTempoWave([300.0, 5.0], set(), set(), sigmaBeats=1.65)
    assert smShort == [240.0, 15.0], f"Short segment bypassed [15, 240] clamp: {smShort}"

    # (b) NaN/Inf fail-loud (never spreads via gaussian_filter1d!)
    with pytest.raises(ValueError):
        twsMod._smoothConnectedTempoWave([120.0, 120.0, float("nan"), 120.0, 120.0], set(), set())
    with pytest.raises(ValueError):
        twsMod._smoothConnectedEnergyWave(np.array([-20.0, float("nan"), -20.0, -20.0]), set(), set(), 4)
    with pytest.raises(ValueError):
        twsMod._smoothSegmentArray(np.array([1.0, float("nan"), 2.0, 3.0]), [0, 4], sigma=1.0)
    with pytest.raises(ValueError):
        twsMod._noteBarIndex(float("nan"), [0.0, 0.5], 120.0, 4)

    # (c) sigma <= 0 & OOB cuts fail-loud
    with pytest.raises(ValueError):
        twsMod._smoothConnectedTempoWave([120.0] * 6, set(), set(), sigmaBeats=0.0)
    with pytest.raises(ValueError):
        twsMod._smoothConnectedEnergyWave(np.full(6, -20.0), set(), set(), 4, sigmaBeats=-1.0)
    with pytest.raises(ValueError):
        twsMod._smoothSegmentArray(np.ones(6), [0, 6], sigma=0.0)
    with pytest.raises(ValueError):
        twsMod._smoothSegmentArray(np.ones(6), [-1, 6], sigma=1.0)
    with pytest.raises(ValueError):
        twsMod._smoothSegmentArray(np.ones(6), [0, 99], sigma=1.0)

    # (d) Dead branch removed & strict FormMarkerEvent / PedalEvent type annotations
    srcTempo = inspect.getsource(twsMod._smoothConnectedTempoWave)
    assert "a in fermataBeatIndices and segLen == 1" not in srcTempo, "Dead branch still present!"
    assert "FormMarkerEvent" in str(inspect.signature(twsMod._addFormMarkerBreakpoints).parameters["formMarkers"].annotation)
    assert "PedalEvent" in str(inspect.signature(twsMod._estimateBeatEffectivePolyphony).parameters["pedals"].annotation)


def test_rf2b3_42_beat_spans_nan_guard_and_overlapping_sustain_pedals() -> None:
    """[RF2B3-42] NaN in beatSpans fails loud; overlapping sustain pedals [(0,2),(0.5,1)] preserve sustain to 2.0s."""
    from engine.Schema import NoteEvent, PedalEvent

    with pytest.raises(ValueError, match="beatSpans|finite"):
        twsMod._estimateBeatEffectivePolyphony([], [], [(0.0, 0.5), (float("nan"), 1.0), (1.0, 1.5)])

    pedals = [
        PedalEvent(pedalType="sustain", startSec=0.0, endSec=2.0),
        PedalEvent(pedalType="sustain", startSec=0.5, endSec=1.0),
    ]
    note = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=1.2, velocity=80)
    spans = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0)]
    nEff, hasNotes = twsMod._estimateBeatEffectivePolyphony([note], pedals, spans)
    assert bool(hasNotes[3]) is True
    assert float(nEff[3]) > 0.0


def test_rf2b3_43_tacet_bars_do_not_bleed_into_adjacent_active_printed_dynamics() -> None:
    """[RF2B3-43] Opening/mid tacet bars must NOT bleed rank ~0 into neighboring active bars during smoothing."""
    # (a) 2 opening tacet bars + 6 uniform mp bars
    rmsOpen = np.array([-36.0, -36.0] + [-31.0] * 6, dtype=np.float64)
    velOpen = np.array([0.0, 0.0] + [72.0] * 6, dtype=np.float64)
    cntOpen = [0, 0, 4, 4, 4, 4, 4, 4]
    dynsOpen, _ = twsMod._solveGlobalPrintedDynamics(8, rmsOpen, velOpen, cntOpen, suddenBars=set(), minHoldBars=4)
    assert dynsOpen[2:] == ["mp"] * 6, f"Opening tacet bars dragged active mp bars down: {dynsOpen}"

    # (b) 1 middle tacet bar (Bar 4) inside an 8-bar ff passage without suddenBars cut
    rmsMid = np.array([-16.0, -16.0, -16.0, -16.0, -46.0, -16.0, -16.0, -16.0], dtype=np.float64)
    velMid = np.array([104.0, 104.0, 104.0, 104.0, 0.0, 104.0, 104.0, 104.0], dtype=np.float64)
    cntMid = [8, 8, 8, 8, 0, 8, 8, 8]
    dynsMid, _ = twsMod._solveGlobalPrintedDynamics(8, rmsMid, velMid, cntMid, suddenBars=set(), minHoldBars=4)
    assert dynsMid[5] in {"f", "ff", "fff"} and dynsMid[5] != "mf", f"Middle tacet dragged Bar 5 down: {dynsMid}"

