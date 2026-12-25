from __future__ import annotations

import pytest

from engine.conductor import RhythmQuantizer as rqMod
from engine.conductor.RhythmQuantizer import (
    _alignBarBoundarySlotDynamics,
    _computeTotalBeats,
    _dedupPianoCrossHandSlots,
    quantizeGraphDp,
    splitSlotAcrossBarlines,
)
from engine.Config import ConductorConfig
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent, QuantizedSlot


def test_compound_meter_68_98_128_time_sig_den_zero_and_tail_beats() -> None:
    """[FX110.1 / Audit F-01, F-02] Compound 6/8 dotted-quarter beats align to 72-div bars; tail beats preserved; den==0 fails loud."""
    # (a) 6/8 at 120 BPM with dotted-quarter beats (0.75s each -> 2 beats/bar = 1.50s/bar = 72 divs/bar)
    beats68 = [0.75 * i for i in range(6)]  # 3 bars = 4.5s
    notes68 = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.00, offsetSec=0.40),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=1.50, offsetSec=1.90),  # Exact Bar 2 downbeat!
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=3.00, offsetSec=3.40),  # Exact Bar 3 downbeat!
    ]
    g68 = CandidateNoteGraph(
        presetName="chamber_strings", durationSec=4.5, tempoBpm=120.0,
        timeSigNum=6, timeSigDen=8, beatTimesSec=beats68, notes=notes68,
    )
    q68, _ = quantizeGraphDp(g68, cfg=ConductorConfig())
    starts = [s.startDiv for s in q68.quantizedSlots]
    # In 6/8 (72 divs/bar), Bar 1=0, Bar 2=72, Bar 3=144 (old bug put Bar 2 at 48, Bar 3 at 96!)
    assert starts == [0, 72, 144]

    # (b) Tail note extending well past beatTimesSec[-1] MUST expand totalBeats (not clipped to len(beatTimesSec)!)
    gTail = CandidateNoteGraph(
        presetName="solo_piano", durationSec=6.0, tempoBpm=120.0,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5],  # stops at 1.5s (4 beats)
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=2.0, offsetSec=5.5)],
    )
    totBeats = _computeTotalBeats(gTail, useDynamic=True, secPerBeat=0.5)
    assert totBeats >= 11  # 5.5s @ 120 BPM = 11 beats (old bug returned 4!)

    # (c) timeSigDen == 0 & non-monotonic / NaN beatTimesSec fail loud with ValueError
    gBadDen = CandidateNoteGraph.model_construct(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0,
        timeSigNum=4, timeSigDen=0, beatTimesSec=[], notes=[], pedals=[], populisPreferredGrids={},
    )
    with pytest.raises(ValueError):
        quantizeGraphDp(gBadDen)

    gBadBts = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0,
        beatTimesSec=[0.0, 1.0, 0.5, 1.5],  # non-monotonic!
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.5)],
    )
    with pytest.raises(ValueError):
        quantizeGraphDp(gBadBts)


def test_split_slot_no_plus3_inflation_no_bar0_tied_from_prev_and_measure_divs_guard() -> None:
    """[FX110.2 / Audit F-03] No +3 div inflation spilling across barline, no Bar 0 tiedFromPrev, measureDivs<=0 fails loud."""
    # (a) 1-div slot at end of Bar 0 [95, 96] MUST NOT inflate to [95, 98] and spill into Bar 1!
    sl1Div = QuantizedSlot(
        instrumentId="piano_rh", voice=1, midiPitch=72, startDiv=95, endDiv=96, gridName="1/32",
    )
    segs = splitSlotAcrossBarlines(sl1Div, measureDivs=96, totalMeasures=2)
    assert len(segs) == 1
    assert segs[0].measureIndex == 0
    assert segs[0].startDiv == 95 and segs[0].endDiv == 96
    assert segs[0].tiedToNext is False and segs[0].tiedFromPrev is False

    # (b) Corrupt negative startDiv (via model_construct) clamped to 0 MUST NOT emit dangling tiedFromPrev=True at Bar 0!
    slNeg = QuantizedSlot.model_construct(
        instrumentId="piano_rh", voice=1, midiPitch=60, startDiv=-4, endDiv=12,
        gridName="1/16", dynamic="mf", articulation="none", velocity=80, isAdvisoryRedNote=False,
    )
    segsNeg = splitSlotAcrossBarlines(slNeg, measureDivs=96, totalMeasures=2)
    assert len(segsNeg) == 1
    assert segsNeg[0].measureIndex == 0 and segsNeg[0].tiedFromPrev is False

    # (c) measureDivs <= 0 raises ValueError (no ZeroDivisionError!)
    with pytest.raises(ValueError):
        splitSlotAcrossBarlines(sl1Div, measureDivs=0, totalMeasures=2)


def test_unison_preservation_crescendo_alignment_piano_only_pedals_rubato_run_and_red_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[FX110.3 / Audit F-04, F-05, F-06, H-01, M-05] Unison, boundary dynamics, piano-only pedals, beat isRunNote, red notes."""
    # (a) _dedupPianoCrossHandSlots preserves SAME-HAND polyphonic unison (Voice 1 + Voice 2 on piano_rh!)
    #     while still deduplicating true simultaneous CROSS-HAND duplicates (piano_rh + piano_lh <= 25ms)
    sRhV1 = QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=64, startDiv=0, endDiv=24, gridName="1/16")
    sRhV2 = QuantizedSlot(instrumentId="piano_rh", voice=2, midiPitch=64, startDiv=0, endDiv=48, gridName="1/16")
    sLhDup = QuantizedSlot(instrumentId="piano_lh", voice=1, midiPitch=64, startDiv=0, endDiv=24, gridName="1/16")
    kept = _dedupPianoCrossHandSlots([(sRhV1, 0.0), (sRhV2, 0.0), (sLhDup, 0.005)])
    assert len(kept) == 2
    assert {(s.instrumentId, s.voice) for s in kept} == {("piano_rh", 1), ("piano_rh", 2)}

    # (b) _alignBarBoundarySlotDynamics MUST NOT erase genuine Beat 1 / Beat 4 subito/crescendo dynamics!
    #     Bar 0 is 'p', Bar 1 starts on Beat 1 (rel=12, half-beat inside bar) at 'p', mid at 'mf', Beat 4 (rel=72) crescendo to 'f', Bar 2 is 'f'
    slotsDyn = [
        QuantizedSlot(instrumentId="violin", voice=1, midiPitch=72, startDiv=0, endDiv=24, gridName="1/16", dynamic="p"),
        QuantizedSlot(instrumentId="violin", voice=1, midiPitch=74, startDiv=108, endDiv=120, gridName="1/16", dynamic="p"),   # Bar 1 rel=12
        QuantizedSlot(instrumentId="violin", voice=1, midiPitch=76, startDiv=120, endDiv=144, gridName="1/16", dynamic="mf"),  # Bar 1 rel=24
        QuantizedSlot(instrumentId="violin", voice=1, midiPitch=77, startDiv=168, endDiv=192, gridName="1/16", dynamic="f"),   # Bar 1 rel=72 (Beat 4!)
        QuantizedSlot(instrumentId="violin", voice=1, midiPitch=79, startDiv=192, endDiv=216, gridName="1/16", dynamic="f"),   # Bar 2 rel=0
    ]
    aligned = _alignBarBoundarySlotDynamics(slotsDyn, measureDivs=96)
    byStart = {s.startDiv: s.dynamic for s in aligned}
    assert byStart[108] == "p"  # Beat 1.5 genuine dynamic preserved (old earlyLim=24 wiped it to 'mf'!)
    assert byStart[168] == "f"  # Beat 4 genuine crescendo preserved (old lateStart=72 wiped it to 'mf'!)

    # (c) Piano CC64 sustain pedals MUST NOT be passed to orchestral instruments (violin/flute)!
    seenPedalsByInst: dict[str, list[tuple[float, float]]] = {}
    origClean = rqMod._cleanVoiceSlots

    def _spyClean(vItems, *args, **kwargs):
        if vItems:
            seenPedalsByInst[vItems[0][2].instrumentId] = list(kwargs.get("sustainSpansSec") or [])
        return origClean(vItems, *args, **kwargs)

    # Also spy on isRunNote passed to _snapBeatPosToGrid at Lento 45 BPM (16th note = 0.333s > 0.16s wall-clock,
    # yet 0.25 beats -> MUST be isRunNote=True!)
    seenRunFlags: list[bool] = []
    origSnap = rqMod._snapBeatPosToGrid

    def _spySnap(bPos, beatGrids, *args, **kwargs):
        if "isRunNote" in kwargs:
            seenRunFlags.append(bool(kwargs["isRunNote"]))
        return origSnap(bPos, beatGrids, *args, **kwargs)

    monkeypatch.setattr(rqMod, "_cleanVoiceSlots", _spyClean)
    monkeypatch.setattr(rqMod, "_snapBeatPosToGrid", _spySnap)

    # Lento 45 BPM -> 1 beat = 1.333s, 16th note = 0.333s (0.25 beat)
    spbLento = 60.0 / 45.0
    gOrch = CandidateNoteGraph(
        presetName="concerto", durationSec=4.0 * spbLento, tempoBpm=45.0,
        pedals=[PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=3.5 * spbLento)],
        notes=[
            NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.25 * spbLento),
            NoteEvent(
                instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=0.25 * spbLento,
                source="advisory_red_imputation", isAdvisoryRedNote=True,
            ),
        ],
    )
    gqOrch, _ = quantizeGraphDp(gOrch, cfg=ConductorConfig())
    assert len(seenPedalsByInst["piano_rh"]) == 1
    assert seenPedalsByInst["violin"] == []
    # Both Lento 16th notes (0.333s = 0.25 beats) must be classified as isRunNote=True!
    assert len(seenRunFlags) == 2 and all(seenRunFlags)
    # Advisory red note flag MUST survive quantizeGraphDp!
    vlnSlots = [s for s in gqOrch.quantizedSlots if s.instrumentId == "violin"]
    assert len(vlnSlots) == 1 and vlnSlots[0].isAdvisoryRedNote is True


def test_rf2b3_28_anacrusis_downbeats_forwarded_and_cluster_beat_onsets_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[RF2B3-28] quantizeGraphDp forwards (and scales) downbeatBeatIndices; dead _clusterBeatOnsets removed."""
    from engine.conductor import GridViterbiDP as gvMod

    seenDownbeats: list[list[int] | None] = []
    origSelect = rqMod.selectOptimalBeatGridsDp

    def _spySelect(*args, **kwargs):
        seenDownbeats.append(kwargs.get("downbeatBeatIndices"))
        return origSelect(*args, **kwargs)

    monkeypatch.setattr(rqMod, "selectOptimalBeatGridsDp", _spySelect)

    # (a) 4/4 anacrusis piece: pickup Beat 0 (1/16), Measure 1 starts at Beat 1 (1/24) -> downbeatBeatIndices=[1, 5, 9]
    bts44 = [0.5 * i for i in range(11)]
    notes44: list[NoteEvent] = []
    for bi in range(10):
        nAtt = 6 if bi in (1, 2, 3, 4) else 4
        for k in range(nAtt):
            notes44.append(
                NoteEvent(
                    instrumentId="piano_rh",
                    midiPitch=60 + (k % 6),
                    onsetSec=bts44[bi] + 0.5 * (k / float(nAtt)),
                    offsetSec=bts44[bi] + 0.5 * ((k + 0.8) / float(nAtt)),
                )
            )
    gAna = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=5.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=bts44,
        downbeatBeatIndices=[1, 5, 9],
        populisPreferredGrids={1: "1/24"},
        notes=notes44,
    )
    _, grids44 = quantizeGraphDp(gAna, cfg=ConductorConfig())
    assert seenDownbeats[-1] == [1, 5, 9]
    assert grids44[0] == "1/16"
    assert grids44[1] == "1/24"

    # (b) Compound 6/8 dotted-quarter beats (scaleToQuarter=1.5): downbeats [2, 4, 6] -> [3, 6, 9]
    bts68 = [0.75 * i for i in range(8)]
    g68 = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=5.25,
        tempoBpm=120.0,
        timeSigNum=6,
        timeSigDen=8,
        beatTimesSec=bts68,
        downbeatBeatIndices=[2, 4, 6],
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=0.5)],
    )
    quantizeGraphDp(g68, cfg=ConductorConfig())
    assert seenDownbeats[-1] == [3, 6, 9]

    # (c) Dead shim _clusterBeatOnsets removed from GridViterbiDP and RhythmQuantizer
    assert not hasattr(gvMod, "_clusterBeatOnsets")
    assert "_clusterBeatOnsets" not in rqMod.__all__
    assert not hasattr(rqMod, "_clusterBeatOnsets")


def test_ghp16_boundary_dynamics_snaps_6div_rubato_spill_while_protecting_beat15_and_beat4() -> None:
    """[GHP-16] Raise earlyLim to min(8, measureDivs//12) so 5-7 div rubato spill snaps cleanly without touching rel=12/72."""
    slots = [
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=72, startDiv=0, endDiv=24, gridName="1/16", dynamic="p"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=74, startDiv=102, endDiv=108, gridName="1/16", dynamic="p"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=76, startDiv=120, endDiv=144, gridName="1/16", dynamic="mf"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=77, startDiv=144, endDiv=168, gridName="1/16", dynamic="mf"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=79, startDiv=186, endDiv=192, gridName="1/16", dynamic="f"),
        QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=81, startDiv=192, endDiv=216, gridName="1/16", dynamic="f"),
    ]
    aligned = _alignBarBoundarySlotDynamics(slots, measureDivs=96)
    byStart = {s.startDiv: s.dynamic for s in aligned}
    assert byStart[102] == "mf", f"6-div early rubato spill not snapped: {byStart}"
    assert byStart[186] == "mf", f"6-div late rubato spill not snapped: {byStart}"

