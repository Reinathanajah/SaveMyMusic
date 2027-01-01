from __future__ import annotations

import pytest

from engine.conductor.ChordClusterSSOT import clusterNotesByOnset
from engine.Config import SynthesisConfig, loadPreset
from engine.Schema import NoteEvent, PedalEvent
from engine.synthesis.ArticulationFSM import (
    _articulateStream,
    _effectiveClusterDuration,
    _isPedalSuppressedStaccato,
    _isReleaseUnderSustain,
    applyArticulationFsm,
)


def _idxKey(n: NoteEvent) -> tuple[float, int, int]:
    return (round(n.onsetSec, 4), n.voice, n.midiPitch)


def test_lookahead_staccato_legato_tenuto_accent_appoggiatura() -> None:
    """Verify 1-step look-ahead articulation FSM rules, immutability, and slur resolution."""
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
    expected = ["none", "staccato", "legato", "legato", "tenuto", "accent", "none"]
    assert arts == expected, f"Articulation sequence mismatch: got {arts}, expected {expected}"


def test_articulation_fsm_voice1_voice2_simultaneous_split() -> None:
    """Simultaneous double-stop notes split into Voice 1 (upper) & Voice 2 (lower) before IOI."""
    notes = [
        NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.0, offsetSec=1.5, velocity=75),
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=0.15, velocity=82),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.5, offsetSec=0.65, velocity=82),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=1.0, offsetSec=1.45, velocity=82),
    ]
    out = applyArticulationFsm(notes, tempoBpm=120.0)
    byKey = {_idxKey(n): n for n in out}
    assert len(byKey) == len(notes), f"Key collision in output indexing: {list(byKey.keys())}"

    assert byKey[(0.0, 2, 60)].voice == 2 and byKey[(0.0, 2, 60)].articulation == "none"
    assert byKey[(0.0, 1, 72)].voice == 1 and byKey[(0.0, 1, 72)].articulation == "staccato"
    assert byKey[(0.5, 1, 74)].voice == 1 and byKey[(0.5, 1, 74)].articulation == "staccato"
    assert byKey[(1.0, 1, 76)].voice == 1 and byKey[(1.0, 1, 76)].articulation == "none"


def test_articulation_fsm_cc64_pedal_piano_only_isolation() -> None:
    """CC64 sustain suppresses spurious piano staccato without contaminating orchestral violin."""
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.14, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.5, offsetSec=0.64, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=1.0, offsetSec=1.45, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=0.14, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.5, offsetSec=0.64, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=1.0, offsetSec=1.45, velocity=80),
    ]
    pedals = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=1.8)]
    out = applyArticulationFsm(notes, tempoBpm=120.0, pedals=pedals)
    byInstKey = {(n.instrumentId, round(n.onsetSec, 4), n.voice, n.midiPitch): n for n in out}
    assert len(byInstKey) == len(notes)
    assert byInstKey[("piano_rh", 0.0, 1, 72)].articulation == "none"
    assert byInstKey[("piano_rh", 0.5, 1, 74)].articulation == "none"
    assert byInstKey[("violin", 0.0, 1, 72)].articulation == "staccato"
    assert byInstKey[("violin", 0.5, 1, 74)].articulation == "staccato"


def test_articulation_fsm_counterpoint_raw_duration_and_upstream_preservation() -> None:
    """Counterpoint voice split, rawDurationSec classification, & upstream playing technique preservation."""
    contraNotes = [
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=0.00, offsetSec=1.20, velocity=82),
        NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.25, offsetSec=0.40, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.75, offsetSec=0.90, velocity=80),
    ]
    outContra = applyArticulationFsm(contraNotes, tempoBpm=120.0)
    byKey = {_idxKey(n): n for n in outContra}
    assert len(byKey) == 3
    assert byKey[(0.0, 1, 76)].voice == 1 and byKey[(0.0, 1, 76)].articulation == "none"
    assert byKey[(0.25, 2, 60)].voice == 2 and byKey[(0.25, 2, 60)].articulation == "staccato"
    assert byKey[(0.75, 2, 60)].voice == 2

    rawDurNotes = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=0.48, rawDurationSec=0.14, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.5, offsetSec=0.95, rawDurationSec=0.45, velocity=80),
    ]
    outRaw = applyArticulationFsm(rawDurNotes, tempoBpm=120.0)
    rawByKey = {_idxKey(n): n for n in outRaw}
    assert rawByKey[(0.0, 1, 72)].articulation == "staccato"

    pizzNote = NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=0.0, offsetSec=0.12, velocity=80).model_copy(
        update={"articulation": "pizzicato"}
    )
    tenutoNote = NoteEvent(
        instrumentId="violin", midiPitch=69, onsetSec=0.5, offsetSec=0.62, velocity=80, articulation="tenuto"
    )
    outUp = applyArticulationFsm([pizzNote, tenutoNote], tempoBpm=120.0)
    upByKey = {_idxKey(n): n for n in outUp}
    assert upByKey[(0.0, 1, 67)].articulation == "pizzicato"
    assert upByKey[(0.5, 1, 69)].articulation == "tenuto"


def test_articulation_fsm_edge_cases_custom_config_and_tempo_guards() -> None:
    """Empty/single/reversed input, invalid tempo, flat ff, custom SynthesisConfig."""
    assert applyArticulationFsm([]) == []

    single = [NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0, offsetSec=0.40, velocity=80)]
    outSingle = applyArticulationFsm(single, tempoBpm=120.0)
    assert len(outSingle) == 1 and outSingle[0].articulation == "none"

    seq = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=0.15, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.5, offsetSec=0.98, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=1.0, offsetSec=1.45, velocity=80),
    ]
    outFwd = applyArticulationFsm(seq, tempoBpm=120.0)
    outRev = applyArticulationFsm(list(reversed(seq)), tempoBpm=120.0)
    assert [(n.onsetSec, n.midiPitch, n.articulation) for n in outFwd] == [
        (n.onsetSec, n.midiPitch, n.articulation) for n in outRev
    ]

    outDefault = applyArticulationFsm(seq, tempoBpm=120.0, synthCfg=SynthesisConfig())
    outTight = applyArticulationFsm(seq, tempoBpm=120.0, synthCfg=SynthesisConfig(staccatoRatioMax=0.25))
    assert outDefault[0].articulation == "staccato"
    assert outTight[0].articulation == "none"

    flatFf = [
        NoteEvent(instrumentId="violin", midiPitch=72 + k, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.30, velocity=116)
        for k in range(5)
    ]
    outFf = applyArticulationFsm(flatFf, tempoBpm=120.0)
    assert all(n.articulation != "accent" for n in outFf)

    with pytest.raises(ValueError):
        applyArticulationFsm(single, tempoBpm=0.0)
    with pytest.raises(ValueError):
        applyArticulationFsm(single, tempoBpm=float("nan"))


def test_piano_sustain_pedal_isolated_from_orchestral_instruments() -> None:
    """Piano CC64 sustain must NOT suppress violin/flute staccato."""
    cfg = SynthesisConfig()
    violinStac = [
        NoteEvent(instrumentId="violin", voice=1, midiPitch=72 + i, onsetSec=i * 0.5, offsetSec=i * 0.5 + 0.12, velocity=78)
        for i in range(4)
    ]
    pianoPedal = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=3.0)]
    out = applyArticulationFsm(violinStac, tempoBpm=120.0, synthCfg=cfg, pedals=pianoPedal)
    assert [n.articulation for n in out[:3]] == ["staccato", "staccato", "staccato"]


def test_sustain_causality_flutter_pedal_and_lead_note_duration() -> None:
    """Causal sustain (no future pedal), flutter pedal <0.05s, and lead-note duration."""
    assert _isReleaseUnderSustain(0.80, 0.185, [(1.0, 2.0)]) is False
    assert _isReleaseUnderSustain(0.90, 0.12, [(1.00, 1.04)]) is True

    cfg = SynthesisConfig()
    seq = [
        NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=67, onsetSec=0.0, offsetSec=0.10, velocity=80),
        NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=60, onsetSec=0.0, offsetSec=0.48, velocity=75),
        NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=69, onsetSec=0.5, offsetSec=0.95, velocity=80),
    ]
    art = _articulateStream(seq, effAccentVel=115, secPerBeat=0.5, maxPhraseIoi=2.0, cfg=cfg)
    topFirst = [n for n in art if n.onsetSec == 0.0 and n.midiPitch == 67][0]
    assert topFirst.articulation == "staccato"


def test_per_instrument_accent_threshold_and_no_first_note_false_positive() -> None:
    """Brass ff must not blind flute accents; 1st note of stream gets no FP accent."""
    cfg = SynthesisConfig(accentVelocityMin=95)
    brass = [
        NoteEvent(instrumentId="trumpet", voice=1, midiPitch=70 + (i % 3), onsetSec=i * 0.5, offsetSec=i * 0.5 + 0.30, velocity=124)
        for i in range(14)
    ]
    flute = [
        NoteEvent(instrumentId="flute", voice=1, midiPitch=76, onsetSec=0.0, offsetSec=0.30, velocity=100),
        NoteEvent(instrumentId="flute", voice=1, midiPitch=77, onsetSec=0.5, offsetSec=0.80, velocity=60),
        NoteEvent(instrumentId="flute", voice=1, midiPitch=79, onsetSec=1.0, offsetSec=1.30, velocity=102),
        NoteEvent(instrumentId="flute", voice=1, midiPitch=77, onsetSec=1.5, offsetSec=1.80, velocity=65),
    ]
    out = applyArticulationFsm(brass + flute, tempoBpm=120.0, synthCfg=cfg)
    fluteOut = sorted([n for n in out if n.instrumentId == "flute"], key=lambda n: n.onsetSec)
    assert fluteOut[0].articulation != "accent"
    assert fluteOut[2].articulation == "accent"


def test_preserves_upstream_articulations_and_no_inplace_mutation() -> None:
    """Keep upstream non-default articulation and never mutate input list."""
    cfg = SynthesisConfig()
    nUpstream = NoteEvent.model_construct(
        instrumentId="violin", voice=1, midiPitch=72, onsetSec=0.0, offsetSec=0.48,
        velocity=80, rawVelocity=80, rawDurationSec=0.48, dynamic="mf",
        articulation="pizzicato", source="neural_orchestra",
    )
    nNormal = NoteEvent(
        instrumentId="violin", voice=1, midiPitch=76, onsetSec=1.0, offsetSec=1.12,
        velocity=80, articulation="none",
    )
    nEnd = NoteEvent(
        instrumentId="violin", voice=1, midiPitch=77, onsetSec=1.5, offsetSec=1.95,
        velocity=80, articulation="none",
    )
    inputs = [nUpstream, nNormal, nEnd]
    beforeArts = [n.articulation for n in inputs]
    out = applyArticulationFsm(inputs, tempoBpm=120.0, synthCfg=cfg)

    assert [n.articulation for n in inputs] == beforeArts
    byOnset = {n.onsetSec: n for n in out}
    assert byOnset[0.0].articulation == "pizzicato"
    assert byOnset[1.0].articulation == "staccato"


def test_tempo_scaled_thresholds_empty_cluster_grace_chord_and_nan_guards() -> None:
    """Tempo scaling, empty clustering, grace chord, and fail-loud NaN/length guards."""
    cfg = SynthesisConfig()

    leg120 = [
        NoteEvent(instrumentId="flute", voice=1, midiPitch=72 + (i % 4), onsetSec=i * 0.25, offsetSec=i * 0.25 + 0.24, velocity=78)
        for i in range(6)
    ]
    art120 = _articulateStream(leg120, effAccentVel=115, secPerBeat=0.5, maxPhraseIoi=2.0, cfg=cfg)
    assert sum(1 for n in art120[:-1] if n.articulation == "legato") >= 4

    ioi140 = 60.0 / 280.0
    stac140 = [
        NoteEvent(instrumentId="flute", voice=1, midiPitch=72 + (i % 4), onsetSec=i * ioi140, offsetSec=i * ioi140 + 0.08, velocity=78)
        for i in range(6)
    ]
    art140 = _articulateStream(stac140, effAccentVel=115, secPerBeat=60.0 / 140.0, maxPhraseIoi=2.0, cfg=cfg)
    assert sum(1 for n in art140[:-1] if n.articulation == "staccato") >= 4

    stac50 = [
        NoteEvent(instrumentId="cello", voice=1, midiPitch=48 + i, onsetSec=i * 1.2, offsetSec=i * 1.2 + 0.40, velocity=78)
        for i in range(4)
    ]
    art50 = _articulateStream(stac50, effAccentVel=115, secPerBeat=1.2, maxPhraseIoi=4.8, cfg=cfg)
    assert [n.articulation for n in art50[:3]] == ["staccato", "staccato", "staccato"]

    assert clusterNotesByOnset([], windowSec=0.035) == []
    dLo, _ = _effectiveClusterDuration(0.0, 0.120, 0.085, [])
    dHi, _ = _effectiveClusterDuration(0.0, 0.121, 0.085, [])
    assert abs(dHi - dLo) < 0.01

    nA = NoteEvent(instrumentId="piano_rh", midiPitch=73, onsetSec=0.0, offsetSec=0.05)
    nTgt = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.06, offsetSec=0.40)
    assert all(n.articulation != "appoggiatura" for n in applyArticulationFsm([nA, nTgt], tempoBpm=120.0, synthCfg=cfg))

    with pytest.raises(ValueError):
        applyArticulationFsm(leg120, tempoBpm=float("nan"))
    with pytest.raises(ValueError, match="acousticOffsetsSec"):
        applyArticulationFsm([nA, nTgt], tempoBpm=120.0, acousticOffsetsSec=[0.05])
    with pytest.raises(ValueError, match="Non-finite acoustic offset"):
        applyArticulationFsm([nA, nTgt], tempoBpm=120.0, acousticOffsetsSec=[0.05, float("nan")])


def test_pedaled_staccato_suppression_at_allegro_ioi() -> None:
    """Pedaled Allegro LH notes with ioi in [0.22, 0.35) must suppress spurious staccato."""
    assert _isPedalSuppressedStaccato(
        cDur=0.09, cVel=80, ioi=0.25, effAccentVel=115, underSustain=True
    ) is True
    assert _isPedalSuppressedStaccato(
        cDur=0.09, cVel=80, ioi=0.25, effAccentVel=115, underSustain=False
    ) is False
    assert _isPedalSuppressedStaccato(
        cDur=0.08, cVel=112, ioi=0.25, effAccentVel=115, underSustain=True
    ) is False


def test_syncopated_keydown_pedal_sustain_preserves_pre_pedal_causality() -> None:
    """Syncopated pedal pressed at key-down catches release while dry staccato survives."""
    assert _isReleaseUnderSustain(0.80, 0.08, [(0.895, 1.60)]) is True
    assert _isReleaseUnderSustain(0.80, 0.185, [(1.00, 2.00)]) is False
    assert _isReleaseUnderSustain(0.80, 0.04, [(0.895, 1.60)]) is False
    assert _isReleaseUnderSustain(0.80, 0.07, [(0.91, 1.60)]) is False

    cfg = SynthesisConfig()
    dryStacNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.80, offsetSec=0.87, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.30, offsetSec=1.70, velocity=80),
    ]
    outDry = _articulateStream(
        dryStacNotes, effAccentVel=115, secPerBeat=0.50, maxPhraseIoi=2.0, cfg=cfg, sustainSpans=[(0.91, 1.60)]
    )
    assert outDry[0].articulation == "staccato"


def test_per_staff_lh_accents_staccatissimo_and_no_pedaled_tenuto() -> None:
    """Per-staff piano_lh accent calibration, local rolling median accents, unpedaled staccatissimo, no pedaled tenuto."""
    cfg = SynthesisConfig(accentVelocityMin=95)
    rh = [
        NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=76 + (i % 4), onsetSec=i * 0.25, offsetSec=i * 0.25 + 0.20, velocity=120)
        for i in range(16)
    ]
    lhVels = [100, 72, 74, 70, 72, 102, 104, 72, 70, 74, 72, 70, 72, 74]
    lh = [
        NoteEvent(instrumentId="piano_lh", voice=1, midiPitch=45 + (i % 3), onsetSec=i * 0.50, offsetSec=i * 0.50 + 0.30, velocity=v)
        for i, v in enumerate(lhVels)
    ]
    out = applyArticulationFsm(rh + lh, tempoBpm=120.0, synthCfg=cfg)
    lhOut = sorted([n for n in out if n.instrumentId == "piano_lh"], key=lambda n: n.onsetSec)
    assert lhOut[0].articulation != "accent"
    assert lhOut[5].articulation == "accent"
    assert lhOut[6].articulation == "accent"

    crispSeq = [
        NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=72, onsetSec=0.0, offsetSec=0.055, velocity=98),
        NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=74, onsetSec=0.5, offsetSec=0.95, velocity=80),
    ]
    crispOut = _articulateStream(crispSeq, effAccentVel=115, secPerBeat=0.50, maxPhraseIoi=2.0, cfg=cfg)
    assert crispOut[0].articulation == "staccatissimo"

    pedTenSeq = [
        NoteEvent(instrumentId="piano_lh", voice=1, midiPitch=48, onsetSec=0.0, offsetSec=0.40, velocity=80),
        NoteEvent(instrumentId="piano_lh", voice=1, midiPitch=52, onsetSec=0.5, offsetSec=0.95, velocity=80),
    ]
    pedTenOut = _articulateStream(
        pedTenSeq, effAccentVel=115, secPerBeat=0.50, maxPhraseIoi=2.0, cfg=cfg, sustainSpans=[(0.0, 1.0)]
    )
    assert pedTenOut[0].articulation != "tenuto"


def test_phase3_d5_archetype_physics_drums_and_timpani_articulation_gates() -> None:
    """D5: Unpitched drums emit zero staccato/legato/tenuto; Timpani emits zero legato/tenuto while keeping crisp staccato."""
    drumSeq = [
        NoteEvent(instrumentId="drums", midiPitch=38, onsetSec=0.0, offsetSec=0.08, velocity=78),
        NoteEvent(instrumentId="drums", midiPitch=38, onsetSec=0.5, offsetSec=0.98, velocity=80),
        NoteEvent(instrumentId="drums", midiPitch=38, onsetSec=1.0, offsetSec=1.45, velocity=118),
        NoteEvent(instrumentId="drums", midiPitch=38, onsetSec=1.5, offsetSec=1.95, velocity=80),
    ]
    outDrums = applyArticulationFsm(drumSeq, tempoBpm=120.0, preset=loadPreset("solo_drums"))
    assert all(n.articulation in ("none", "accent") for n in outDrums)
    assert outDrums[2].articulation == "accent"

    timpSeq = [
        NoteEvent(instrumentId="timpani", midiPitch=45, onsetSec=0.0, offsetSec=0.10, velocity=82),
        NoteEvent(instrumentId="timpani", midiPitch=45, onsetSec=0.5, offsetSec=0.98, velocity=82),
        NoteEvent(instrumentId="timpani", midiPitch=45, onsetSec=1.0, offsetSec=1.48, velocity=82),
    ]
    outTimp = applyArticulationFsm(timpSeq, tempoBpm=120.0, preset=loadPreset("solo_timpani"))
    assert outTimp[0].articulation == "staccato"
    assert all(n.articulation not in ("legato", "tenuto") for n in outTimp)


def test_eighth_note_tenuto_and_sub_ceiling_local_accent_without_16th_clutter() -> None:
    """Eighth notes (0.30s @ 100 BPM) emit tenuto while 16ths (0.15s) do not; sharp local velocity peaks emit accent."""
    cello = loadPreset("solo_cello")
    eighths = [
        NoteEvent(instrumentId="cello", midiPitch=55 + (k % 3), onsetSec=round(k * 0.30, 4), offsetSec=round(k * 0.30 + 0.235, 4), velocity=80)
        for k in range(5)
    ]
    out8 = applyArticulationFsm(eighths, tempoBpm=100.0, preset=cello)
    assert all(n.articulation == "tenuto" for n in out8[:-1]), f"8th-note tenuto missed: {[n.articulation for n in out8]}"

    sixteenths = [
        NoteEvent(instrumentId="cello", midiPitch=55 + (k % 3), onsetSec=round(k * 0.15, 4), offsetSec=round(k * 0.15 + 0.118, 4), velocity=80)
        for k in range(5)
    ]
    out16 = applyArticulationFsm(sixteenths, tempoBpm=100.0, preset=cello)
    assert all(n.articulation != "tenuto" for n in out16), f"16th-note run cluttered with tenuto: {[n.articulation for n in out16]}"

    accentSeq = [
        NoteEvent(instrumentId="cello", midiPitch=57 + (k % 4), onsetSec=round(k * 0.40, 4), offsetSec=round(k * 0.40 + 0.26, 4), velocity=v)
        for k, v in enumerate([76, 78, 76, 98, 78, 76, 78])
    ]
    outAcc = applyArticulationFsm(accentSeq, tempoBpm=100.0, preset=cello)
    assert outAcc[3].articulation == "accent", f"Local +22 sf peak missed accent: {[n.articulation for n in outAcc]}"
    assert all(outAcc[i].articulation != "accent" for i in (0, 1, 2, 4, 5, 6))


def test_pedaled_hand_leap_chord_suppresses_spurious_staccato() -> None:
    """Loud sustained multi-note chord with quick hand-jump release under CC64 must not be stamped staccato."""
    assert _isPedalSuppressedStaccato(0.08, 108, ioi=0.95, effAccentVel=106, underSustain=True, chordSize=3, secPerBeat=0.50) is True
    assert _isPedalSuppressedStaccato(0.08, 108, ioi=0.50, effAccentVel=106, underSustain=True, chordSize=1, secPerBeat=0.50) is False
