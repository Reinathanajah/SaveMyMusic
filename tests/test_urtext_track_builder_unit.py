from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from engine.conductor.RhythmQuantizer import DIVISIONS_PER_QUARTER, quantizeGraphDp
from engine.conductor.RoutingPolicy import FeatureRoutingPlan
from engine.Config import EngineConfig, loadPreset
from engine.coupled.DampedBeliefReinforcement import BeliefReinforcementOutput, RedNoteDecision
from engine.coupled.UrtextArbitrator import (
    IDIOM_PRIOR_TABLE,
    UrtextArbitrationResult,
    UrtextEditRecord,
    computeBarBounds,
)
from engine.coupled.UrtextTrackBuilder import (
    _canonicalizeBeliefLedger,
    _quantizeDirtySpanSlots,
    _refineDirtyWindowNotes,
    _refreshEditedBarPopulisGrids,
    _requantizeEditedBarsLocked,
    _shallowForkGraph,
    buildDeterministicUrtextDiff,
    buildUrtextTrackB,
    writeUrtextDiffJson,
)
from engine.Schema import (
    CandidateNoteGraph,
    ExpressionEvent,
    FormMarkerEvent,
    HairpinEvent,
    NoteEvent,
    OctaveShiftEvent,
    PedalEvent,
    ResidualBar,
    TempoChangeEvent,
    TempoCurveEvent,
)


def _pianoPlan() -> FeatureRoutingPlan:
    return FeatureRoutingPlan(
        ensembleTier="tier_1b_solo_polyphonic",
        presetName="solo_piano",
        presetInstrumentCount=2,
        logicalPlayerCount=1,
        primaryArchetype="hammered_plucked_poly",
        urtextArbitratorMode="single_instrument",
    )


def _makeRepriseGraph(
    nBars: int = 8,
    slipOnBar: int = 2,
    tempoBpm: float = 120.0,
    truncateBeatsToBars: int | None = None,
    slipOffsetFromBarStartSec: float | None = None,
) -> CandidateNoteGraph:
    spb = 60.0 / tempoBpm
    barSec = 4.0 * spb
    nBeatBars = nBars if truncateBeatsToBars is None else truncateBeatsToBars
    beats = [round(k * spb, 4) for k in range(nBeatBars * 4 + 1)]
    dbs = [k * 4 for k in range(nBars) if k * 4 < len(beats)]
    motif = [76, 72, 75, 71, 74, 69, 72, 67, 71, 65, 69, 64]
    notes: list[NoteEvent] = []
    for m in range(nBars):
        shift = 2 if m in (3, 7) else 0
        tBar = m * barSec
        notes.append(NoteEvent(
            instrumentId="piano_lh", midiPitch=45 + shift,
            onsetSec=round(tBar, 4), offsetSec=round(tBar + 1.8 * spb, 4),
            velocity=70, dynamic="mf", confidence=0.98,
        ))
        notes.append(NoteEvent(
            instrumentId="piano_lh", midiPitch=52 + shift,
            onsetSec=round(tBar + 2.0 * spb, 4), offsetSec=round(tBar + 3.7 * spb, 4),
            velocity=68, dynamic="mf", confidence=0.98,
        ))
        for sIdx, p in enumerate(motif):
            onT = round(tBar + sIdx * (barSec / 12.0), 4)
            offT = round(onT + 0.16 * spb, 4)
            if slipOffsetFromBarStartSec is not None and sIdx == 11:
                onT = round(tBar + slipOffsetFromBarStartSec, 4)
                offT = round(onT + 0.16 * spb, 4)
            notes.append(NoteEvent(
                instrumentId="piano_rh", midiPitch=p + shift,
                onsetSec=onT, offsetSec=offT, velocity=74, dynamic="mf", confidence=0.9964,
            ))
            targetSlot = 11 if slipOffsetFromBarStartSec is not None else 1
            if (m + 1 == slipOnBar) and sIdx == targetSlot:
                notes.append(NoteEvent(
                    instrumentId="piano_rh", midiPitch=p + shift + 2,
                    onsetSec=round(onT + 0.002, 4), offsetSec=round(offT + 0.002, 4),
                    velocity=82, dynamic="mf", confidence=0.9971,
                ))
    return CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=round(nBars * barSec, 4),
        tempoBpm=tempoBpm,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=beats,
        downbeatBeatIndices=dbs,
        notes=notes,
    )


def test_fx141_1a_short_beat_span_does_not_silently_drop_edited_bar_notes() -> None:
    """[FX141.1|FATAL] Editing Bar 1 or tail bar when bEnd - bStart < 2 must NEVER silently drop all bar notes."""
    cfg = EngineConfig(preset="solo_piano")
    preset = loadPreset("solo_piano")
    plan = _pianoPlan()

    # Case 1: Tail bar edit (Bar 8) when beatTimesSec stops at Bar 8 beat 0 (len=29) -> bEnd - bStart == 1 < 2!
    gPre = _makeRepriseGraph(nBars=8, slipOnBar=8, truncateBeatsToBars=7)
    gPost, _ = quantizeGraphDp(gPre, cfg=cfg.conductor)
    measureDivs = 4 * DIVISIONS_PER_QUARTER
    bar8Notes = [n for n in gPre.notes if n.onsetSec >= 14.0]
    # Direct _requantizeEditedBarsLocked on 1-bar tail span (lo=8, hi=8) where bStart=28, bEnd=29 -> bEnd-bStart=1 < 2
    lockedTail = _requantizeEditedBarsLocked(
        gPre, gPost, {(8, 8): bar8Notes}, {8}, {"piano_rh"}, 4.0, measureDivs, 8, cfg,
    )
    bar8RhLocked = [
        sl for sl in lockedTail
        if sl.instrumentId == "piano_rh" and ((sl.startDiv // measureDivs) + 1) == 8
    ]
    assert len(bar8RhLocked) >= 12, f"Silent note drop when bEnd-bStart<2 in Bar 8! Got {len(bar8RhLocked)} slots"

    # Case 2: Full buildUrtextTrackB on tail-truncated beatTimesSec preserves all 12 surviving RH slots in Bar 8
    out = buildUrtextTrackB(gPre, gPost, preset, cfg, plan, "tail_trunc_piece", styleOverride="chopin")
    assert len(out.arbitration.edits) == 1 and out.arbitration.edits[0].measure == 8
    bar8RhSlots = [
        sl for sl in out.graphB.quantizedSlots
        if sl.instrumentId == "piano_rh" and ((sl.startDiv // measureDivs) + 1) == 8
    ]
    assert len(bar8RhSlots) == 12, f"Silent note drop in tail edited Bar 8! Expected 12 RH slots, got {len(bar8RhSlots)}"

    # Case 3: Direct _quantizeDirtySpanSlots call with 1-element beatTimesSec (len(bts) < 2) on Bar 1
    gShort = gPre.model_copy(update={"beatTimesSec": [0.0]})
    bar1Notes = [n for n in gShort.notes if n.onsetSec < 2.0]
    slotsBar1 = _quantizeDirtySpanSlots(gShort, bar1Notes, 1, 1, {1}, 4.0, measureDivs, cfg)
    assert len(slotsBar1) >= 12, f"_quantizeDirtySpanSlots dropped all Bar 1 notes when len(bts)<2: got {len(slotsBar1)}"


def test_fx141_1b_bar_grid_ssot_zero_ghost_slots_across_barline_60bpm_and_180bpm() -> None:
    """[FX141.1|FATAL] Unify bar coordinates via BarGridSSOT so deleted boundary notes leave 0 ghost/duplicate slots."""
    cfg = EngineConfig(preset="solo_piano")
    preset = loadPreset("solo_piano")
    plan = _pianoPlan()

    # 60 BPM (spb = 1.0 s): Bar 2 starts at 4.0 s. Slip note sits 35 ms before Bar 2 (3.965 s).
    # Old +25 ms put it in Bar 1 while RhythmQuantizer (+45 ms / 1/16 snap) placed its Track-A slot in Bar 2 (div 96)!
    g60 = _makeRepriseGraph(nBars=8, slipOnBar=1, tempoBpm=60.0, slipOffsetFromBarStartSec=3.965)
    g60Post, _ = quantizeGraphDp(g60, cfg=cfg.conductor)
    out60 = buildUrtextTrackB(g60, g60Post, preset, cfg, plan, "slow_60bpm", styleOverride="chopin")

    assert len(out60.arbitration.edits) == 1
    droppedPitch = out60.arbitration.edits[0].droppedPitch  # 64 + 2 = 66
    measureDivs = 4 * DIVISIONS_PER_QUARTER
    # Verify 0 ghost slots of the deleted slip pitch around the Bar 1 / Bar 2 boundary (div 84..104)
    ghostSlots = [
        sl for sl in out60.graphB.quantizedSlots
        if sl.instrumentId == "piano_rh" and sl.midiPitch == droppedPitch and 84 <= sl.startDiv <= 104
    ]
    assert len(ghostSlots) == 0, f"Ghost slot of deleted note survived at Bar 1/2 boundary: {ghostSlots}"

    # 180 BPM (spb = 1/3 s, barSec = 4/3 s = 1.3333 s): note 20 ms before Bar 2 (1.3133 s)
    g180 = _makeRepriseGraph(nBars=8, slipOnBar=2, tempoBpm=180.0, slipOffsetFromBarStartSec=4.0 / 3.0 - 0.020)
    g180Post, _ = quantizeGraphDp(g180, cfg=cfg.conductor)
    out180 = buildUrtextTrackB(g180, g180Post, preset, cfg, plan, "fast_180bpm", styleOverride="chopin")
    # Every RH bar must have exact surviving note count (no cross-barline duplicate slots!)
    rhNoteCount = sum(1 for n in out180.graphB.notes if n.instrumentId == "piano_rh")
    rhSlotCount = sum(1 for sl in out180.graphB.quantizedSlots if sl.instrumentId == "piano_rh")
    assert rhSlotCount == rhNoteCount, f"Cross-barline slot mismatch at 180 BPM: notes={rhNoteCount}, slots={rhSlotCount}"
    assert measureDivs == 96


def test_fx141_2a_preserves_track_a_rms_calibration_on_untouched_bars_and_intrabar_contour() -> None:
    """[FX141.2|FATAL] When arb.edits is non-empty, untouched bars keep Track-A post-RMS dynamics/velocity & metadata."""
    cfg = EngineConfig(preset="solo_piano")
    preset = loadPreset("solo_piano")
    plan = _pianoPlan()

    gPre = _makeRepriseGraph(nBars=8, slipOnBar=2)
    gPostBase, _ = quantizeGraphDp(gPre, cfg=cfg.conductor)

    # Simulate Closed-Loop RMS calibration on Track A:
    # - Untouched Bars 1, 3..8 get calibrated to distinct RMS dynamics/velocities ("pp"/36 or "ff"/114)
    # - Edited Bar 2 has a genuine intra-bar crescendo ("p" in beats 1-2, "ff" in beats 3-4)
    calibratedNotes: list[NoteEvent] = []
    for n in gPostBase.notes:
        barIdx = int(n.onsetSec // 2.0) + 1
        if barIdx == 1:
            calibratedNotes.append(n.model_copy(update={"dynamic": "pp", "velocity": 36, "rawVelocity": 36}))
        elif barIdx == 2:
            inBar = n.onsetSec - 2.0
            dyn, vel = ("p", 48) if inBar < 1.0 else ("ff", 112)
            calibratedNotes.append(n.model_copy(update={"dynamic": dyn, "velocity": vel, "rawVelocity": vel}))
        else:
            calibratedNotes.append(n.model_copy(update={"dynamic": "ff", "velocity": 114, "rawVelocity": 114}))

    gPostRms = gPostBase.model_copy(update={
        "notes": calibratedNotes,
        "beatTemposBpm": [118.5] * 32,
        "sphereProfile": {"calibrated": True, "rms_passes": 2},
    })
    gPostRms, _ = quantizeGraphDp(gPostRms, cfg=cfg.conductor)

    out = buildUrtextTrackB(gPre, gPostRms, preset, cfg, plan, "rms_preserve", styleOverride="chopin")
    assert len(out.arbitration.edits) == 1 and out.arbitration.edits[0].measure == 2

    # Untouched Bar 1 MUST remain "pp" / vel=36 (NOT reverted to pre-RMS "mf" / 74!)
    bar1Notes = [n for n in out.graphB.notes if n.onsetSec < 1.95]
    assert bar1Notes and all(n.dynamic == "pp" and n.velocity == 36 for n in bar1Notes), (
        f"Untouched Bar 1 lost Track-A RMS calibration: {[(n.dynamic, n.velocity) for n in bar1Notes[:4]]}"
    )
    # Untouched Bars 3..8 MUST remain "ff" / vel=114
    bar3Plus = [n for n in out.graphB.notes if n.onsetSec >= 4.0]
    assert bar3Plus and all(n.dynamic == "ff" and n.velocity == 114 for n in bar3Plus), (
        f"Untouched Bars 3..8 lost Track-A RMS calibration: {[(n.dynamic, n.velocity) for n in bar3Plus[:4]]}"
    )
    # Edited Bar 2 must preserve intra-bar crescendo ("p" early, "ff" late), NOT flatten to single bar mode
    bar2Early = [n for n in out.graphB.notes if 2.0 <= n.onsetSec < 2.95]
    bar2Late = [n for n in out.graphB.notes if 3.0 <= n.onsetSec < 3.95]
    assert any(n.dynamic == "p" for n in bar2Early) and any(n.dynamic == "ff" for n in bar2Late), (
        "Intra-bar dynamic contour in edited Bar 2 was flattened!"
    )
    # Post-RMS metadata inherited from Track A
    assert out.graphB.sphereProfile == {"calibrated": True, "rms_passes": 2}
    assert out.graphB.beatTemposBpm == [118.5] * 32


def test_fx141_2b_resync_octave_shifts_and_hairpins_post_wp_e2_red_note_overlay() -> None:
    """[FX141.2|FATAL] Post-WP-E2 red notes must trigger octaveShifts, Populis, notesPerInstrument & hairpin re-sync."""
    cfg = EngineConfig(preset="solo_piano")
    cfg.export.enableRedNoteImputation = True
    preset = loadPreset("solo_piano")
    plan = _pianoPlan()

    # Clean piece with NO Urtext deletions, contradictory hairpin, and existing Track-A 8va on untouched Bar 7..8.
    # Place Bar 2 RH notes in upper register (G5..D6, MIDI 79..86: below 8va trigger, above minSafeHigh=67) so
    # injecting extreme-high WP-E2 red notes (C7..G7, MIDI 96..103) triggers a genuine 8va shift over Bar 2!
    gPre = _makeRepriseGraph(nBars=8, slipOnBar=99)
    highBar2Notes = [
        (n.model_copy(update={"midiPitch": min(86, n.midiPitch + 12)}) if (n.instrumentId == "piano_rh" and 2.0 <= n.onsetSec < 4.0) else n)
        for n in gPre.notes
    ]
    gPre = gPre.model_copy(update={"notes": highBar2Notes})
    gPost, _ = quantizeGraphDp(gPre, cfg=cfg.conductor)
    untouchedShift = OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=12.0, endSec=16.0)
    badHairpin = HairpinEvent(
        instrumentId="piano_rh", wedgeType="crescendo", startSec=0.0, endSec=2.0, startDynamic="p", endDynamic="f"
    )
    gPost = gPost.model_copy(update={
        "octaveShifts": [untouchedShift],
        "beatPlaybackDynamics": ["ff", "f", "mf", "p"] + ["mf"] * 28,
        "hairpins": [badHairpin],
    })

    # Inject 6 extreme-high WP-E2 red notes (MIDI 96..103 = C7..G7) across Bar 2 (2.0..4.0 s)
    redDecs = [
        RedNoteDecision(
            measureNumber=2, beatInBar=k // 2, slotIndex=(k % 2) * 2, instrumentId="piano_rh",
            midiPitch=98 + (k % 5), onsetSec=round(2.0 + k * 0.25, 4), expectedDurSec=0.20,
            sourceKind="S3_vertical_octave", acousticChannel="eigen_pitch", acousticZScore=4.2,
            bpDeltaNats=2.8, witnessCount=3, contraCount=0, finalLogOdds=5.2,
            posteriorProb=0.96, witnessBars=[1, 3, 4], reason="high_8va_red_test",
        )
        for k in range(6)
    ]
    fakeBp = BeliefReinforcementOutput(
        decisions=redDecs,
        ledger={"schema_version": "1.0", "status": "applied", "accepted_count": len(redDecs), "entries": []},
        circuitBreakerTripped=False,
        rawProposalCount=len(redDecs),
        bpIterations=2,
        maxContractionRatio=0.35,
    )

    with patch("engine.coupled.UrtextTrackBuilder.runDampedBeliefReinforcement", return_value=fakeBp):
        out = buildUrtextTrackB(gPre, gPost, preset, cfg, plan, "wp_e2_sync", styleOverride="chopin", stateTensor=object())

    # 1. Track-A Firewall intact: 0 red notes in Track A
    assert not any(n.isAdvisoryRedNote for n in gPost.notes)
    assert not any(s.isAdvisoryRedNote for s in gPost.quantizedSlots)
    # 2. WP-E2 red notes overlaid in Track B AND notesPerInstrument accurately updated
    redInB = [n for n in out.graphB.notes if n.isAdvisoryRedNote]
    assert len(redInB) == 6
    assert out.graphB.notesPerInstrument["piano_rh"] == sum(1 for n in out.graphB.notes if n.instrumentId == "piano_rh")
    # 3. octaveShifts re-synced post-WP-E2 so extreme-high red notes in Bar 2 get an 8va shift, while untouched Bar 7-8 8va survives
    hasBar2Octave = any(
        s.instrumentId == "piano_rh" and s.shiftType == "8va" and s.startSec <= 2.5 and s.endSec >= 3.0
        for s in out.graphB.octaveShifts
    )
    assert hasBar2Octave, f"Post-WP-E2 extreme high red notes missing 8va re-sync: {out.graphB.octaveShifts}"
    assert any(s.startSec == 12.0 and s.endSec == 16.0 for s in out.graphB.octaveShifts), (
        f"Untouched Bar 7-8 Track-A 8va was wiped: {out.graphB.octaveShifts}"
    )
    # 4. Contradictory crescendo hairpin over ff->p beatPlaybackDynamics reconciled symmetrically even with 0 arb.edits!
    assert len(out.graphB.hairpins) == 0, f"Contradictory hairpin was not reconciled: {out.graphB.hairpins}"


def test_fx141_3a_shallow_fork_graph_has_zero_mutable_aliasing() -> None:
    """[FX141.3|HIGH] _shallowForkGraph must never alias ANY mutable list/dict container between Track A and Track B."""
    src = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5)],
        notesPerInstrument={"piano_rh": 1},
        instrumentGains={"piano_rh": 1.0},
        residualBars=[ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.1, confidence=0.9)],
        hairpins=[HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=0.0, endSec=2.0)],
        tempoCurves=[TempoCurveEvent(label="accel.", startSec=0.0, endSec=2.0, startBpm=100.0, endBpm=120.0)],
        tempoChanges=[TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=120.0)],
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0],
        downbeatBeatIndices=[0, 4],
        regimeBoundariesSec=[0.0, 2.0],
        expressions=[ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="espressivo")],
        pedals=[PedalEvent(startSec=0.0, endSec=1.5)],
        formMarkers=[FormMarkerEvent(measureNumber=2, markerType="final_barline")],
        octaveShifts=[OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=0.0, endSec=2.0)],
        hallProfile={"rt60_sec": 0.8, "bands": [1.0, 2.0]},
        beatTemposBpm=[120.0, 120.0],
        beatPlaybackDynamics=["mf", "f"],
        sphereProfile={"bars": [{"id": 1}]},
        populisPreferredGrids={1: "1/16"},
        populisMotifAnchors={2: 1},
        barLocalKeys={1: (0, "major")},
        globalControllerReport={"nested": {"count": 1}},
        featureRoutingPlan={"tier": "solo", "flags": ["a"]},
    )
    forked = _shallowForkGraph(src)

    mutableFields = (
        "notes", "notesPerInstrument", "instrumentGains", "residualBars", "hairpins",
        "tempoCurves", "tempoChanges", "beatTimesSec", "downbeatBeatIndices", "regimeBoundariesSec",
        "expressions", "quantizedSlots", "pedals", "formMarkers", "octaveShifts", "hallProfile",
        "beatTemposBpm", "beatPlaybackDynamics", "sphereProfile", "populisPreferredGrids",
        "populisMotifAnchors", "barLocalKeys", "globalControllerReport", "featureRoutingPlan",
    )
    for field in mutableFields:
        aVal = getattr(src, field)
        bVal = getattr(forked, field)
        assert bVal is not aVal, f"Mutable aliasing detected on field `{field}` between Track A and Track B!"

    # Mutate Track B in place (including nested dicts/lists) and confirm Track A is completely unaffected
    forked.pedals.clear()
    forked.beatTimesSec.append(99.0)
    forked.downbeatBeatIndices.append(8)
    forked.expressions.clear()
    forked.formMarkers.clear()
    forked.instrumentGains["piano_rh"] = 0.0
    forked.barLocalKeys[2] = (1, "minor")
    assert forked.hallProfile is not None
    forked.hallProfile["bands"].append(9.9)
    assert forked.sphereProfile is not None
    forked.sphereProfile["bars"][0]["id"] = 999
    assert forked.globalControllerReport is not None
    forked.globalControllerReport["nested"]["count"] = 999
    assert forked.featureRoutingPlan is not None
    forked.featureRoutingPlan["flags"].append("mutated")

    assert len(src.pedals) == 1
    assert src.beatTimesSec == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert src.downbeatBeatIndices == [0, 4]
    assert len(src.expressions) == 1 and len(src.formMarkers) == 1
    assert src.instrumentGains["piano_rh"] == 1.0
    assert 2 not in src.barLocalKeys
    assert src.hallProfile == {"rt60_sec": 0.8, "bands": [1.0, 2.0]}
    assert src.sphereProfile == {"bars": [{"id": 1}]}
    assert src.globalControllerReport == {"nested": {"count": 1}}
    assert src.featureRoutingPlan == {"tier": "solo", "flags": ["a"]}


def test_fx141_3b_populis_refresh_counts_unique_attack_clusters_not_chord_notes() -> None:
    """[FX141.3|HIGH] 4 quarter-note 6-note chords = 4 attacks (density 1.0 -> '1/16'), NOT 24 notes ('1/24')."""
    # Bar 1: 4 quarter-note beats, each has a 6-note chord (24 NoteEvents, only 4 unique attack clusters!)
    chordNotes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=60 + k * 2,
            onsetSec=round(b * 0.5 + (k * 0.002), 4), offsetSec=round(b * 0.5 + 0.45, 4),
            velocity=75,
        )
        for b in range(4) for k in range(6)
    ]
    # Bar 2: 24 genuine monophonic sextuplet attacks (density 6.0 -> '1/24')
    sextupletNotes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=72 + (k % 6),
            onsetSec=round(2.0 + k * (2.0 / 24.0), 4), offsetSec=round(2.0 + (k + 0.8) * (2.0 / 24.0), 4),
            velocity=75,
        )
        for k in range(24)
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.0, tempoBpm=120.0,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        notes=chordNotes + sextupletNotes,
    )
    bounds = computeBarBounds(g)
    starts = np.array([b[1] for b in bounds], dtype=np.float64)
    grids = _refreshEditedBarPopulisGrids(g, {1, 2}, starts, len(bounds))
    assert grids[1] == "1/16", f"4 quarter-note 6-note chords misclassified as {grids[1]!r} instead of '1/16'!"
    assert grids[2] == "1/24", f"24 monophonic sextuplet attacks misclassified as {grids[2]!r} instead of '1/24'!"


def test_fx141_3c_urtext_diff_json_is_byte_deterministic_with_sorted_keys(tmp_path: Path) -> None:
    """[FX141.3|HIGH] buildDeterministicUrtextDiff & writeUrtextDiffJson must sort keys, red_notes & belief_ledger."""
    edit = UrtextEditRecord(
        measure=2, slotIndex=1, instrumentId="piano_rh", droppedPitch=74, keptPitch=72,
        onsetSec=2.167, offsetSec=2.247, dtOnMs=2.0, dtOffMs=2.0, localMonophony=0.92,
        witnessCount=4, witnessBars=[1, 3, 4, 5], contraCount=0, pieceClusterRate=0.01,
        logOddsNats=8.5, posteriorProb=0.9998,
    )
    arb = UrtextArbitrationResult(
        applied=True, archetype="hammered_plucked_poly", mode="single_instrument",
        idiomPriors=IDIOM_PRIOR_TABLE["chopin"], pieceClusterRate=0.01,
        edits=[edit], removedNoteIndices=[1], keptNoteIndices=[0],
    )
    redA = {"pitch": 98, "measure": 5, "beat": 0, "slot": 1, "instrument": "piano_rh", "voice": 1, "start_div": 388, "end_div": 392}
    redB = {"slot": 2, "measure": 2, "pitch": 76, "beat": 1, "instrument": "piano_rh", "voice": 1, "start_div": 128, "end_div": 132}
    ledger1 = {"status": "applied", "schema_version": "1.0", "accepted_count": 2, "overlay_mode_counts": {"b": 1, "a": 1}, "entries": [{"z": 2, "a": 1}]}
    ledger2 = {"entries": [{"a": 1, "z": 2}], "overlay_mode_counts": {"a": 1, "b": 1}, "accepted_count": 2, "schema_version": "1.0", "status": "applied"}

    p1 = buildDeterministicUrtextDiff("chopin_etude", 100, 101, 8, arb, beliefLedger=ledger1, redNotes=[redA, redB])
    p2 = buildDeterministicUrtextDiff("chopin_etude", 100, 101, 8, arb, beliefLedger=ledger2, redNotes=[redB, redA])

    out1 = writeUrtextDiffJson(tmp_path / "d1.json", p1)
    out2 = writeUrtextDiffJson(tmp_path / "d2.json", p2)
    raw1, raw2 = out1.read_text(encoding="utf-8"), out2.read_text(encoding="utf-8")
    assert raw1 == raw2, "UrtextDiff JSON is not byte-deterministic across input ordering!"
    assert raw1 == json.dumps(p1, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert [r["measure"] for r in p1["red_notes"]] == [2, 5]


def test_fx141_3d_refine_halo_preserves_articulation_across_hand_swap_and_syncs_halo_context() -> None:
    """[FX141.3|HIGH] _refineSingleHaloSpan must preserve untouched articulations after hand swap and sync haloBySpan."""
    cfg = EngineConfig(preset="solo_piano")
    preset = loadPreset("solo_piano")

    # Build 3-bar piano span: Bar 2 is edited on BOTH hands; Bar 1 & Bar 3 are halo neighbors.
    # Place an untouched staccato note at t=3.20s (far from edit at t=2.00s) initially assigned to piano_lh at pitch 76 (E5)
    # so reassignPianoHandsOnNotes swaps it to piano_rh!
    notes = [
        # Bar 1 (untouched halo neighbor) with a short "tenuto" note that FSM would overwrite to "staccato" if unsynced
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.50, offsetSec=0.58, velocity=74, articulation="tenuto"),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=1.00, offsetSec=1.48, velocity=74, articulation="none"),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.50, offsetSec=0.95, velocity=70, articulation="none"),
        # Bar 2 (edited bar): edits near t=2.00s on both hands, plus untouched short high E5(76) tagged piano_lh at t=3.20s!
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=2.00, offsetSec=2.20, velocity=76, source="urtext_repaired"),
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=2.00, offsetSec=2.40, velocity=70, source="urtext_repaired"),
        NoteEvent(instrumentId="piano_lh", midiPitch=76, onsetSec=3.20, offsetSec=3.28, velocity=74, articulation="tenuto"),
        NoteEvent(instrumentId="piano_rh", midiPitch=77, onsetSec=3.70, offsetSec=3.95, velocity=74, articulation="none"),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=3.20, offsetSec=3.65, velocity=68, articulation="none"),
        # Bar 3 (untouched halo neighbor)
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=4.50, offsetSec=4.70, velocity=74, articulation="staccato"),
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=6.0, tempoBpm=120.0,
        beatTimesSec=[k * 0.5 for k in range(13)], notes=notes,
    )
    starts = np.array([0.0, 2.0, 4.0], dtype=np.float64)
    finalNotes, haloBySpan = _refineDirtyWindowNotes(
        notes, {2}, starts, 3, g, preset, cfg, None, None, 0.0,
        {("piano_rh", 74, 2.0), ("piano_lh", 45, 2.0)},
        {("piano_rh", 1), ("piano_lh", 1)},
        {("piano_rh", 1): [2.0], ("piano_lh", 1): [2.0]},
    )

    # Swapped E5(76) at t=3.20s must retain its Track-A "tenuto" articulation even after piano_lh -> piano_rh swap!
    e5Notes = [n for n in finalNotes if n.midiPitch == 76 and abs(n.onsetSec - 3.20) < 1e-4]
    assert len(e5Notes) == 1 and e5Notes[0].instrumentId == "piano_rh", f"Expected hand swap to piano_rh: {e5Notes}"
    assert e5Notes[0].articulation == "tenuto", (
        f"Untouched articulation lost after hand swap in _refineSingleHaloSpan: {e5Notes}"
    )
    # haloBySpan[(1, 3)] must match finalNotes on untouched halo neighbor bars (Bar 1 & Bar 3)!
    spanNotes = haloBySpan[(1, 3)]
    finalBar1 = [(n.instrumentId, n.midiPitch, n.onsetSec, n.articulation) for n in finalNotes if n.onsetSec < 2.0]
    haloBar1 = [(n.instrumentId, n.midiPitch, n.onsetSec, n.articulation) for n in spanNotes if n.onsetSec < 2.0]
    assert haloBar1 == finalBar1, f"haloBySpan Bar 1 desynced from finalNotes: {haloBar1} != {finalBar1}"


def test_rf2b4_01_build_urtext_track_b_forwards_state_tensor_and_hot_db() -> None:
    """[RF2B4-01|HIGH] buildUrtextTrackB must forward stateTensor and stateTensor.slots['hotSpectralDb'] to arbitrateUrtextGraph."""
    from types import SimpleNamespace
    import engine.coupled.UrtextTrackBuilder as utb

    cfg = EngineConfig(preset="solo_piano")
    cfg.export.enableRedNoteImputation = True
    preset = loadPreset("solo_piano")
    plan = _pianoPlan()
    gPre = _makeRepriseGraph(nBars=8, slipOnBar=2)
    gPost, _ = quantizeGraphDp(gPre, cfg=cfg.conductor)

    sentinelHotDb = object()
    fakeTensor = SimpleNamespace(slots={"hotSpectralDb": sentinelHotDb})
    captured: dict[str, object] = {}
    origArb = utb.arbitrateUrtextGraph

    def _spyArb(*args, **kwargs):
        captured["stateTensor"] = kwargs.get("stateTensor")
        captured["hotDb"] = kwargs.get("hotDb")
        return origArb(*args, **kwargs)

    fakeBp = BeliefReinforcementOutput(
        decisions=[],
        ledger={"schema_version": "1.0", "status": "abstained", "accepted_count": 0, "entries": []},
        circuitBreakerTripped=False,
        rawProposalCount=0,
        bpIterations=0,
        maxContractionRatio=0.0,
    )
    with patch("engine.coupled.UrtextTrackBuilder.arbitrateUrtextGraph", side_effect=_spyArb), patch(
        "engine.coupled.UrtextTrackBuilder.runDampedBeliefReinforcement", return_value=fakeBp,
    ):
        buildUrtextTrackB(gPre, gPost, preset, cfg, plan, "forward_guard", styleOverride="chopin", stateTensor=fakeTensor)

    assert captured.get("stateTensor") is fakeTensor, f"stateTensor was not forwarded: {captured}"
    assert captured.get("hotDb") is sentinelHotDb, f"hotDb from stateTensor.slots was not forwarded: {captured}"


def test_rf2b4_02_canonicalize_ledger_and_write_diff_reject_nan_inf(tmp_path: Path) -> None:
    """[RF2B4-02|MED] _canonicalizeBeliefLedger and writeUrtextDiffJson must reject NaN/Inf via allow_nan=False."""
    import pytest

    with pytest.raises(ValueError):
        _canonicalizeBeliefLedger({"schema_version": "1.0", "entries": [{"z": float("nan")}]})
    with pytest.raises(ValueError):
        writeUrtextDiffJson(tmp_path / "nan_diff.json", {"piece_cluster_rate": float("inf")})

