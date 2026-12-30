from __future__ import annotations

import numpy as np
import pytest

from engine.conductor.ChordClusterMerger import (
    _alignEqualCardinalityBeatClusters,
    _isUniformSubdivisionBeat,
    _leftAlignLeadingSextupletBeat,
)
from engine.conductor.ChordSlotHelpers import _groupOnsetClusters
from engine.conductor.GridGateRules import _detectClearTripletBeats
from engine.conductor.GridViterbiDP import selectOptimalBeatGridsDp
from engine.conductor.OrnamentPromoter import promoteHigherOrderOrnaments
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.conductor.VoiceSlotCleaner import _cleanVoiceSlots
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.spectral.AcousticBleedAndEchoSanitizer import sanitizeAcousticBleedAndEchoes


def test_p4d13_rubato_shifted_triplet_early_trim_and_neighbor_binary_guard() -> None:
    """[P4D-13] Shift-invariant +0.10 beat rubato triplet & f>0.88 trim pass; dropped-note 4x16th stays 1/16."""
    attacks = [
        [0.10, 0.433, 0.767],
        [0.00, 0.333, 0.667, 0.93],
        [0.00, 0.25, 0.50, 0.75],
        [0.00, 0.28, 0.71],
        [0.00, 0.25, 0.50, 0.75],
        [0.00],
        [0.00, 0.28, 0.57],
        [0.00],
    ]
    flags = _detectClearTripletBeats(attacks)
    assert flags[0] is True, f"Rubato-shifted +0.10 beat triplet killed: {flags}"
    assert flags[1] is True, f"Triplet with f>0.88 anticipation tail killed: {flags}"
    assert flags[3] is False, f"Dropped-note binary 16th beat inside 4x16th context flipped to 3:2: {flags}"
    assert flags[6] is True, f"Brisk rubato isolated triplet [0, 0.28, 0.57] killed: {flags}"

    bts = [k * 0.5 for k in range(5)]
    notesBinaryDrop: list[NoteEvent] = []
    for bi, fracs in enumerate([[0.0, 0.25, 0.50, 0.75], [0.0, 0.28, 0.71], [0.0, 0.25, 0.50, 0.75], [0.0, 0.25, 0.50, 0.75]]):
        for k, f in enumerate(fracs):
            on = (bi + f) * 0.5
            notesBinaryDrop.append(NoteEvent(instrumentId="piano_lh", midiPitch=48 + k, onsetSec=on, offsetSec=on + 0.10))
    grids = selectOptimalBeatGridsDp(notesBinaryDrop, tempoBpm=120.0, totalBeats=4, beatTimesSec=bts)
    assert grids == ["1/16", "1/16", "1/16", "1/16"], f"Binary 4x16th with 1 dropped note leaked 1/12: {grids}"


def test_p4d14_gould_beat_unit_staccato_conservation_44_34_60_160bpm_and_tuplet_fill() -> None:
    """[P4D-14] Gould p.117 beat-start short note -> quarter staccato (or dotted-8th before +18) across 4/4, 3/4, 60/160 BPM."""
    for measureDivs, nBeats in ((96, 4), (72, 3)):
        for bpm in (60.0, 160.0):
            spb = 60.0 / bpm
            bts = [k * spb for k in range(nBeats + 1)]
            nDown = NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.0, offsetSec=0.22 * spb, velocity=86)
            nBeat2 = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=spb, offsetSec=spb + 0.20 * spb, velocity=82)
            nDot16 = NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=spb + 0.75 * spb, offsetSec=spb + 0.95 * spb, velocity=80)
            raw = [
                (nDown.onsetSec, nDown.offsetSec, nDown, 0, 6, "1/16"),
                (nBeat2.onsetSec, nBeat2.offsetSec, nBeat2, 24, 30, "1/16"),
                (nDot16.onsetSec, nDot16.offsetSec, nDot16, 42, 48, "1/16"),
            ]
            cleaned = _cleanVoiceSlots(raw, measureDivs=measureDivs, beatGrids=["1/16"] * nBeats, beatTimesSec=bts, tempoBpm=bpm)
            byStart = {sl.startDiv: sl for sl, _ in cleaned}
            assert byStart[0].endDiv == 24 and byStart[0].articulation == "staccato", (
                f"Gould quarter-staccato failed (mDivs={measureDivs}, bpm={bpm}): {byStart[0]}"
            )
            assert byStart[24].endDiv == 42, (
                f"Dotted-8th before +18 16th failed (mDivs={measureDivs}, bpm={bpm}): {byStart[24]}"
            )

    nTerm = NoteEvent(instrumentId="piano_rh", midiPitch=81, onsetSec=0.0, offsetSec=0.10, velocity=105)
    cleanedTerm = _cleanVoiceSlots(
        [(0.0, 0.10, nTerm, 0, 6, "1/16")], measureDivs=96, beatGrids=["1/16"] * 4,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0], tempoBpm=120.0,
    )
    assert cleanedTerm[0][0].endDiv == 24 and cleanedTerm[0][0].articulation == "staccato"


def test_p4d15_bilateral_sync_polyrhythm_isolation_fast_unchording_and_gap_collapse_veto() -> None:
    """[P4D-15] 3-vs-4 polyrhythm stays uncoupled; synced 6:4 with dropped LH locks 1/24; fast-run unchording & 1.65x veto."""
    bts = [k * 0.5 for k in range(5)]

    polyNotes: list[NoteEvent] = []
    for bi in range(4):
        for k in range(4):
            on = (bi + k * 0.25) * 0.5
            polyNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=72 + k, onsetSec=on, offsetSec=on + 0.10))
        for k in range(3):
            on = (bi + k / 3.0) * 0.5
            polyNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=48 + k, onsetSec=on, offsetSec=on + 0.14))
    gPoly = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, beatTimesSec=bts, notes=polyNotes)
    qPoly, _ = quantizeGraphDp(gPoly)
    rhGridsPoly = {s.gridName for s in qPoly.quantizedSlots if s.instrumentId == "piano_rh"}
    lhGridsPoly = {s.gridName for s in qPoly.quantizedSlots if s.instrumentId == "piano_lh"}
    assert rhGridsPoly == {"1/16"} and lhGridsPoly == {"1/12"}, (
        f"3-vs-4 polyrhythm wrongly coupled: RH={rhGridsPoly}, LH={lhGridsPoly}"
    )

    poly64Notes: list[NoteEvent] = []
    for bi in range(4):
        for k in range(6):
            on = (bi + k / 6.0) * 0.5
            poly64Notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=72 + k, onsetSec=on, offsetSec=on + 0.07))
        for k, f in enumerate((0.00, 0.23, 0.50, 0.75)):
            on = (bi + f) * 0.5
            poly64Notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=44 + k, onsetSec=on, offsetSec=on + 0.10))
    gPoly64 = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, beatTimesSec=bts, notes=poly64Notes)
    qPoly64, _ = quantizeGraphDp(gPoly64)
    lh64 = {s.gridName for s in qPoly64.quantizedSlots if s.instrumentId == "piano_lh"}
    assert lh64 == {"1/16"}, f"6-vs-4 polyrhythm wrongly aliased LH to tuplet: {lh64}"

    syncNotes: list[NoteEvent] = []
    for bi in range(4):
        for k in range(6):
            on = (bi + k / 6.0) * 0.5
            syncNotes.append(NoteEvent(instrumentId="piano_rh", midiPitch=72 + k, onsetSec=on, offsetSec=on + 0.07))
        lhSlots = [0, 1, 2, 4, 5] if bi < 2 else [0, 1, 3, 5]
        for k in lhSlots:
            on = (bi + k / 6.0 + 0.006) * 0.5
            syncNotes.append(NoteEvent(instrumentId="piano_lh", midiPitch=48 + k, onsetSec=on, offsetSec=on + 0.07))
    gSync = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, beatTimesSec=bts, notes=syncNotes)
    qSync, _ = quantizeGraphDp(gSync)
    lhBeat23Grids = {s.gridName for s in qSync.quantizedSlots if s.instrumentId == "piano_lh" and s.startDiv >= 48}
    assert lhBeat23Grids == {"1/24"}, f"Synchronized 6:4 with dropped LH notes failed bilateral 1/24 lock: {lhBeat23Grids}"

    for bpm in (120.0, 180.0):
        slotDur = (60.0 / bpm) / 6.0
        dtPair = 0.34 * slotDur
        runTimes = [0.0, slotDur, 2.0 * slotDur, 2.0 * slotDur + dtPair, 4.0 * slotDur, 5.0 * slotDur]
        runRaw = [
            (t, t + 0.85 * slotDur, NoteEvent(instrumentId="piano_rh", midiPitch=70 + (k % 5) * 3, onsetSec=t, offsetSec=t + 0.85 * slotDur), k * 4, (k + 1) * 4, "1/24")
            for k, t in enumerate(runTimes)
        ]
        clRun = _groupOnsetClusters(runRaw)
        assert len(clRun) == 6, f"Fast run at {bpm} BPM crushed dt={dtPair:.4f}s into vertical chord ({len(clRun)} clusters)"

    echoGapFracs = [0.00, 0.04, 0.35, 0.50, 0.67, 0.83]
    assert _isUniformSubdivisionBeat([0, 1, 2, 3, 4, 5], echoGapFracs, bIdx=0, kReq=6) is False

    clLate = [0.11, 0.35, 0.58, 0.82]
    alignedLate = [
        [(b * 0.5, b * 0.5 + 0.07, NoteEvent(instrumentId="piano_rh", midiPitch=72 + k, onsetSec=b * 0.5, offsetSec=b * 0.5 + 0.07), int(round(b * 24)), int(round(b * 24)) + 4, "1/24")]
        for k, b in enumerate(clLate)
    ]
    _leftAlignLeadingSextupletBeat(alignedLate, [0, 1, 2, 3], clLate, bIdx=0, prevBeatDense=True)
    assert alignedLate[0][0][3] == 0, f"Leading sextuplet beat at f0=0.11 failed left-align: {[c[0][3] for c in alignedLate]}"
    clGenuineRest = [0.32, 0.50, 0.67, 0.84]
    alignedRest = [
        [(b * 0.5, b * 0.5 + 0.07, NoteEvent(instrumentId="piano_rh", midiPitch=72 + k, onsetSec=b * 0.5, offsetSec=b * 0.5 + 0.07), int(round(b * 24)), int(round(b * 24)) + 4, "1/24")]
        for k, b in enumerate(clGenuineRest)
    ]
    _leftAlignLeadingSextupletBeat(alignedRest, [0, 1, 2, 3], clGenuineRest, bIdx=0, prevBeatDense=True)
    assert alignedRest[0][0][3] > 0, "Genuine leading rest at f0=0.32 must not be crushed to @0"


def test_p4d16_spb_scaled_wide_arpeggiate_leak_filter_and_echo_sanitizer_presto_adagio() -> None:
    """[P4D-16] Wide 3-note roll at 100 BPM detected; isolated weak high-leak rejected; Presto 190 BPM 32nds protected."""
    spb100 = 60.0 / 100.0
    bts100 = [k * spb100 for k in range(9)]
    wide3 = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=1.20, offsetSec=1.29, velocity=86),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=1.30, offsetSec=1.39, velocity=88),
        NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=1.395, offsetSec=1.52, velocity=90),
        NoteEvent(instrumentId="piano_lh", midiPitch=41, onsetSec=2.40, offsetSec=2.90, velocity=82),
    ]
    gWide = CandidateNoteGraph(
        presetName="solo_piano", durationSec=4.8, tempoBpm=100.0, beatTimesSec=bts100,
        downbeatBeatIndices=[0, 4, 8], notes=wide3,
    )
    _, ornsWide = promoteHigherOrderOrnaments(gWide)
    arpsWide = [o for o in ornsWide if o.ornamentType == "arpeggiate"]
    assert len(arpsWide) == 1 and len(arpsWide[0].memberPitches) == 3, f"Wide 3-note 195ms roll at 100 BPM missed: {ornsWide}"

    leak3 = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=1.20, offsetSec=1.35, velocity=96),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=1.23, offsetSec=1.38, velocity=94),
        NoteEvent(instrumentId="piano_lh", midiPitch=58, onsetSec=1.34, offsetSec=1.38, velocity=50),
        NoteEvent(instrumentId="piano_lh", midiPitch=41, onsetSec=2.40, offsetSec=2.90, velocity=82),
    ]
    gLeak = gWide.model_copy(update={"notes": leak3})
    _, ornsLeak = promoteHigherOrderOrnaments(gLeak)
    assert [o for o in ornsLeak if o.ornamentType == "arpeggiate"] == [], f"Isolated weak high-leak promoted to arpeggiate: {ornsLeak}"

    sr = 22050
    spbPresto = 60.0 / 190.0
    dt32 = spbPresto / 8.0
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    audio = np.zeros_like(t)
    prestoNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.20 + k * dt32, offsetSec=0.20 + (k + 0.8) * dt32, velocity=85, rawVelocity=85)
        for k in range(2)
    ]
    for n in prestoNotes:
        m = (t >= n.onsetSec) & (t < n.offsetSec)
        audio[m] += 0.4 * np.sin(2.0 * np.pi * 523.25 * (t[m] - n.onsetSec))
    gPresto = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=190.0,
        beatTimesSec=[k * spbPresto for k in range(7)], notes=prestoNotes,
    )
    outPresto, repPresto = sanitizeAcousticBleedAndEchoes(gPresto, audio, sr)
    assert len(outPresto.notes) == 2 and repPresto.mergedEchoes == 0, (
        f"Presto 190 BPM genuine 32nd re-attack ({dt32*1000:.1f}ms) killed by fixed 45ms refractory: {repPresto}"
    )
