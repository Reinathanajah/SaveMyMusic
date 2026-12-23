from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import SynthesisConfig
from engine.Schema import DeTailRecord, NoteEvent, PedalEvent
from engine.synthesis.ArticulationFSM import applyArticulationFsm, extractLegatoSlurGroups


def _idxKey(n: NoteEvent) -> tuple[float, int, int]:
    return (round(n.onsetSec, 4), n.voice, n.midiPitch)


def test_lookahead_staccato_legato_tenuto_accent_appoggiatura() -> None:
    """
    Verify 1-step look-ahead articulation FSM rules, immutability, and slur resolution:
      - note 0: 50 ms stepwise anticipation into note 1 -> appoggiatura
      - note 1: D=0.18s, IOI=0.50s (ratio=0.36 <= 0.50) -> staccato
      - note 2: D=0.49s, IOI=0.50s (ratio=0.98 ~ 1.0) -> legato
      - note 3: D=0.48s, IOI=0.50s (ratio=0.96 ~ 1.0) -> legato
      - note 4: D=0.38s, IOI=0.50s (ratio=0.76) -> tenuto
      - note 5: D=0.30s, IOI=0.50s (ratio=0.60), vel=116 -> accent
      - note 6: phrase-ending sustained note (vel=80) -> none
    """
    notes = [
        NoteEvent(instrumentId="violin", midiPitch=73, onsetSec=0.00, offsetSec=0.05, velocity=78),
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.06, offsetSec=0.24, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.56, offsetSec=1.05, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=1.06, offsetSec=1.54, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=77, onsetSec=1.56, offsetSec=1.94, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=2.06, offsetSec=2.36, velocity=116),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=2.56, offsetSec=3.10, velocity=80),
    ]
    origSnapshot = [(n.voice, n.articulation) for n in notes]
    out = applyArticulationFsm(notes, tempoBpm=120.0, synthCfg=SynthesisConfig())

    assert len(out) == len(notes), f"Note count changed: expected {len(notes)}, got {len(out)}"
    assert [(n.voice, n.articulation) for n in notes] == origSnapshot, "Input notes mutated in-place"

    arts = [n.articulation for n in out]
    expected = [
        "appoggiatura",
        "staccato",
        "legato",
        "legato",
        "tenuto",
        "accent",
        "none",
    ]
    assert arts == expected, f"Articulation sequence mismatch: got {arts}, expected {expected}"

    slurs = extractLegatoSlurGroups(out)
    assert ("violin", 1) in slurs, f"Missing ('violin', 1) slur key in {slurs}"
    assert slurs[("violin", 1)] == [(2, 4)], f"Expected legato slur [(2, 4)], got {slurs[('violin', 1)]}"


def test_articulation_fsm_voice1_voice2_simultaneous_split() -> None:
    """
    Simultaneous double-stop notes on Violin must split into Voice 1 (upper) & Voice 2 (lower)
    BEFORE computing IOI so upper staccato notes are not corrupted by a sustained lower pedal.
    Uses collision-free (onsetSec, voice, midiPitch) indexing and checks ALL 4 notes' articulations.
    """
    notes = [
        # Sustained lower pedal (Voice 2)
        NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.0, offsetSec=1.5, velocity=75),
        # Upper staccato notes (Voice 1): D=0.15s, IOI=0.50s -> ratio=0.30 -> staccato
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=0.15, velocity=82),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.5, offsetSec=0.65, velocity=82),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=1.0, offsetSec=1.45, velocity=82),
    ]
    out = applyArticulationFsm(notes, tempoBpm=120.0)
    byKey = {_idxKey(n): n for n in out}
    assert len(byKey) == len(notes), f"Key collision in output indexing: {list(byKey.keys())}"

    n60 = byKey[(0.0, 2, 60)]
    n72 = byKey[(0.0, 1, 72)]
    n74 = byKey[(0.5, 1, 74)]
    n76 = byKey[(1.0, 1, 76)]

    assert n60.voice == 2 and n60.articulation == "none", (
        f"Lower sustained pedal (60) expected voice=2/none, got voice={n60.voice}/{n60.articulation}"
    )
    assert n72.voice == 1 and n72.articulation == "staccato", (
        f"Upper note 72 expected voice=1/staccato, got voice={n72.voice}/{n72.articulation}"
    )
    assert n74.voice == 1 and n74.articulation == "staccato", (
        f"Upper note 74 expected voice=1/staccato, got voice={n74.voice}/{n74.articulation}"
    )
    assert n76.voice == 1 and n76.articulation == "none", (
        f"Phrase-ending note 76 expected voice=1/none, got voice={n76.voice}/{n76.articulation}"
    )


def test_articulation_fsm_cc64_pedal_piano_only_isolation() -> None:
    """FX129.1(a): CC64 sustain suppresses spurious piano staccato without contaminating orchestral violin."""
    notes = [
        # Piano RH short finger taps under CC64 sustain -> staccato suppressed to 'none'
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.14, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.5, offsetSec=0.64, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=1.0, offsetSec=1.45, velocity=80),
        # Violin identical short strokes during the same CC64 sustain -> MUST stay 'staccato'
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=0.14, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.5, offsetSec=0.64, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=1.0, offsetSec=1.45, velocity=80),
    ]
    pedals = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=1.8)]
    out = applyArticulationFsm(notes, tempoBpm=120.0, pedals=pedals)
    byInstKey = {(n.instrumentId, round(n.onsetSec, 4), n.voice, n.midiPitch): n for n in out}
    assert len(byInstKey) == len(notes), f"Unexpected key collision: {len(byInstKey)} != {len(notes)}"

    assert byInstKey[("piano_rh", 0.0, 1, 72)].articulation == "none", (
        f"Piano RH under CC64 sustain should suppress staccato, got {byInstKey[('piano_rh', 0.0, 1, 72)].articulation}"
    )
    assert byInstKey[("piano_rh", 0.5, 1, 74)].articulation == "none", (
        f"Piano RH beat 2 under CC64 sustain should suppress staccato, got {byInstKey[('piano_rh', 0.5, 1, 74)].articulation}"
    )
    assert byInstKey[("violin", 0.0, 1, 72)].articulation == "staccato", (
        f"Violin must be isolated from CC64 sustain, got {byInstKey[('violin', 0.0, 1, 72)].articulation}"
    )
    assert byInstKey[("violin", 0.5, 1, 74)].articulation == "staccato", (
        f"Violin beat 2 must stay staccato despite CC64, got {byInstKey[('violin', 0.5, 1, 74)].articulation}"
    )


def test_articulation_fsm_advisory_red_note_preserves_track_a() -> None:
    """FX129.1(b): isAdvisoryRedNote=True preserves its own tag and never overwrites Track A articulations."""
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.14, velocity=82),
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=64,
            onsetSec=0.0,
            offsetSec=0.45,
            velocity=65,
            articulation="tenuto",
            source="advisory_red_imputation",
            isAdvisoryRedNote=True,
        ),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.5, offsetSec=0.64, velocity=82),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=1.0, offsetSec=1.45, velocity=82),
    ]
    out = applyArticulationFsm(notes, tempoBpm=120.0)
    redOut = [n for n in out if n.isAdvisoryRedNote]
    blackByOnset = {(round(n.onsetSec, 4), n.midiPitch): n for n in out if not n.isAdvisoryRedNote}

    assert len(redOut) == 1 and redOut[0].articulation == "tenuto", (
        f"Advisory red note articulation was altered: {redOut}"
    )
    assert blackByOnset[(0.0, 72)].articulation == "staccato", (
        f"Track A note 72 corrupted by advisory red note: {blackByOnset[(0.0, 72)].articulation}"
    )
    assert blackByOnset[(0.5, 74)].articulation == "staccato", (
        f"Track A note 74 corrupted by advisory red note: {blackByOnset[(0.5, 74)].articulation}"
    )


def test_articulation_fsm_polyphonic_chord_slurs_and_rest_breaks() -> None:
    """FX129.1(c) + H-01: 3-note legato chords emit zero intra-chord vertical slurs and break across rests."""
    chordNotes: list[NoteEvent] = []
    # Phrase 1: 3 legato 3-note chords at t=0.0, 0.5, 1.0 (resolving onto chord at t=1.5)
    for k, root in enumerate([60, 62, 64, 65]):
        t0 = k * 0.5
        dur = 0.49 if k < 3 else 0.40
        for off in (0, 4, 7):
            chordNotes.append(
                NoteEvent(instrumentId="piano_rh", midiPitch=root + off, onsetSec=t0, offsetSec=t0 + dur, velocity=82)
            )
    # Long 1.2s rest gap, then Phrase 2: 2 legato chords at t=3.1, 3.6
    for k, root in enumerate([67, 69]):
        t0 = 3.1 + k * 0.5
        dur = 0.49 if k == 0 else 0.40
        for off in (0, 4, 7):
            chordNotes.append(
                NoteEvent(instrumentId="piano_rh", midiPitch=root + off, onsetSec=t0, offsetSec=t0 + dur, velocity=82)
            )

    out = applyArticulationFsm(chordNotes, tempoBpm=120.0)
    slurs = extractLegatoSlurGroups(out, maxGapSec=0.35)
    assert ("piano_rh", 1) in slurs, f"Expected piano_rh voice 1 slur groups, got {slurs}"

    v1Seq = sorted(
        [n for n in out if n.instrumentId == "piano_rh" and n.voice == 1],
        key=lambda x: (x.onsetSec, -x.midiPitch, -x.offsetSec),
    )
    groups = slurs[("piano_rh", 1)]
    assert len(groups) == 2, f"Long rest must split into 2 separate slur groups, got {groups}"
    for sIdx, eIdx in groups:
        assert v1Seq[eIdx].onsetSec > v1Seq[sIdx].onsetSec + 0.05, (
            f"Zero-duration intra-chord slur detected: ({sIdx}@{v1Seq[sIdx].onsetSec}, {eIdx}@{v1Seq[eIdx].onsetSec})"
        )


def test_articulation_fsm_detail_store_raw_duration_and_upstream_preservation(tmp_path: Path) -> None:
    """FX129.1(d) + H-04: DeTailStore integration, counterpoint voice split, rawDurationSec, & upstream tags."""
    store = DeTailStore(tmp_path / "detail.sqlite")
    cqt = np.ones(264, dtype=np.float32) / np.sqrt(264.0)
    rec = DeTailRecord(
        instrumentId="violin",
        midiPitch=60,
        dynamic="mf",
        sampleRate=44100,
        nCqtBins=264,
        spectralCentroidHz=800.0,
        attackRms=0.2,
        sustainRms=0.15,
        tailDecaySec=0.45,
        harmonicRatios=[1.0] + [0.1] * 9,
    )
    store.upsertTemplate("duet_test", rec, cqt, cqt * 0.5)

    # Repeated pitch 60 + staggered counterpoint entry under sustained E5 (0.0..1.2s) via DeTailStore path
    contraNotes = [
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=0.00, offsetSec=1.20, velocity=82),
        NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.25, offsetSec=0.40, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.75, offsetSec=0.90, velocity=80),
    ]
    outStore = applyArticulationFsm(contraNotes, tempoBpm=120.0, store=store, presetName="duet_test")
    byKey = {_idxKey(n): n for n in outStore}
    assert len(byKey) == 3, f"Repeated pitch 60 collided in dict: {list(byKey.keys())}"
    assert byKey[(0.0, 1, 76)].voice == 1 and byKey[(0.0, 1, 76)].articulation == "none", (
        f"Sustained upper melody 76 expected voice=1/none, got {byKey[(0.0, 1, 76)]}"
    )
    assert byKey[(0.25, 2, 60)].voice == 2 and byKey[(0.25, 2, 60)].articulation == "staccato", (
        f"Staggered counterpoint note 60@0.25 expected voice=2/staccato, got {byKey[(0.25, 2, 60)]}"
    )
    assert byKey[(0.75, 2, 60)].voice == 2, (
        f"Repeated pitch 60@0.75 expected voice=2, got {byKey[(0.75, 2, 60)]}"
    )

    # rawDurationSec=0.14 overrides longer notated offsetSec=0.48 (D_raw/IOI = 0.28 -> staccato)
    rawDurNotes = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=0.48, rawDurationSec=0.14, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.5, offsetSec=0.95, rawDurationSec=0.45, velocity=80),
    ]
    outRaw = applyArticulationFsm(rawDurNotes, tempoBpm=120.0)
    rawByKey = {_idxKey(n): n for n in outRaw}
    assert rawByKey[(0.0, 1, 72)].articulation == "staccato", (
        f"rawDurationSec=0.14 should classify as staccato, got {rawByKey[(0.0, 1, 72)].articulation}"
    )

    # Upstream non-default playing techniques (e.g. pizzicato / tenuto) must NEVER be overwritten
    pizzNote = NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=0.0, offsetSec=0.12, velocity=80).model_copy(
        update={"articulation": "pizzicato"}
    )
    tenutoNote = NoteEvent(
        instrumentId="violin", midiPitch=69, onsetSec=0.5, offsetSec=0.62, velocity=80, articulation="tenuto"
    )
    outUp = applyArticulationFsm([pizzNote, tenutoNote], tempoBpm=120.0)
    upByKey = {_idxKey(n): n for n in outUp}
    assert upByKey[(0.0, 1, 67)].articulation == "pizzicato", (
        f"Upstream pizzicato overwritten: {upByKey[(0.0, 1, 67)].articulation}"
    )
    assert upByKey[(0.5, 1, 69)].articulation == "tenuto", (
        f"Upstream tenuto overwritten: {upByKey[(0.5, 1, 69)].articulation}"
    )


def test_articulation_fsm_edge_cases_custom_config_and_tempo_guards() -> None:
    """H-02, H-03, M-02, M-03: Empty/single/reversed input, invalid tempo, flat ff, custom SynthesisConfig."""
    assert applyArticulationFsm([]) == [], "Empty note list must return []"

    single = [NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0, offsetSec=0.40, velocity=80)]
    outSingle = applyArticulationFsm(single, tempoBpm=120.0)
    assert len(outSingle) == 1 and outSingle[0].articulation == "none", f"Single sustained note got {outSingle}"

    # Reversed input order must yield identical sorted classification
    seq = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=0.15, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.5, offsetSec=0.98, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=1.0, offsetSec=1.45, velocity=80),
    ]
    outFwd = applyArticulationFsm(seq, tempoBpm=120.0)
    outRev = applyArticulationFsm(list(reversed(seq)), tempoBpm=120.0)
    assert [(n.onsetSec, n.midiPitch, n.articulation) for n in outFwd] == [
        (n.onsetSec, n.midiPitch, n.articulation) for n in outRev
    ], "Reversed input order altered articulation classification"

    # Custom SynthesisConfig tighter staccatoRatioMax=0.25 turns ratio=0.30 from staccato -> none
    outDefault = applyArticulationFsm(seq, tempoBpm=120.0, synthCfg=SynthesisConfig())
    outTight = applyArticulationFsm(seq, tempoBpm=120.0, synthCfg=SynthesisConfig(staccatoRatioMax=0.25))
    assert outDefault[0].articulation == "staccato", f"Expected staccato under default cfg, got {outDefault[0].articulation}"
    assert outTight[0].articulation == "none", f"Expected none under tight staccatoRatioMax=0.25, got {outTight[0].articulation}"

    # Flat ff passage (all vel=116) must produce ZERO false accents
    flatFf = [
        NoteEvent(instrumentId="violin", midiPitch=72 + k, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.30, velocity=116)
        for k in range(5)
    ]
    outFf = applyArticulationFsm(flatFf, tempoBpm=120.0)
    assert all(n.articulation != "accent" for n in outFf), f"Flat ff passage emitted false accent: {[n.articulation for n in outFf]}"

    # Invalid tempoBpm must fail loud
    with pytest.raises(ValueError):
        applyArticulationFsm(single, tempoBpm=0.0)
    with pytest.raises(ValueError):
        applyArticulationFsm(single, tempoBpm=float("nan"))
