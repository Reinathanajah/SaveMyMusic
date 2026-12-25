"""FX33 unit tests for engine/calibration/VoiceAllocator.py (Audit #56)."""
from __future__ import annotations

import inspect

import pytest

import engine.calibration.VoiceAllocator as va
from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.Schema import NoteEvent


def _note(
    pitch: int,
    onset: float,
    offset: float,
    inst: str = "piano_rh",
    voice: int = 1,
    isRed: bool = False,
) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst,
        midiPitch=pitch,
        onsetSec=onset,
        offsetSec=offset,
        velocity=80,
        confidence=0.9,
        voice=voice,
        isAdvisoryRedNote=isRed,
        source="advisory_red_imputation" if isRed else "nmf",
    )


def test_fx33_1_rolled_chord_no_inversion_and_v2offset_v1offset_tracking() -> None:
    """FX33.1: 10ms rolled chord never inverts Voice 1<->2; v2Offset prevents Voice 2 self-collision; v1Offset keeps max."""
    # (a1) 10ms rolled chord: short bass C3 (0.000..0.300) + long soprano E5 (0.010..2.010)
    rolledLongTop = [
        _note(48, 0.000, 0.300),  # C3 short bass struck 10ms earlier
        _note(76, 0.010, 2.010),  # E5 long soprano struck 10ms later
    ]
    res1 = assignDuplicateTailVoices(rolledLongTop)
    byP1 = {n.midiPitch: n.voice for n in res1}
    assert byP1[76] == 1 and byP1[48] == 2, f"10ms rolled chord inverted voices (long soprano): {byP1}"

    # (a2) 10ms rolled chord: long bass C3 (0.000..2.000) + short soprano E5 (0.010..0.310)
    rolledLongBass = [
        _note(48, 0.000, 2.000),  # C3 long pedal bass struck 10ms earlier
        _note(76, 0.010, 0.310),  # E5 short soprano struck 10ms later
    ]
    res2 = assignDuplicateTailVoices(rolledLongBass)
    byP2 = {n.midiPitch: n.voice for n in res2}
    assert byP2[76] == 1 and byP2[48] == 2, f"10ms rolled chord failed bass pedal split: {byP2}"

    # (b) v2Offset prevents Voice 2 self-collision: active 4s Voice 2 pedal blocks overlapping mid-note from Voice 2
    v2CollisionCase = [
        _note(79, 0.0, 0.4),   # G5 short top -> V1
        _note(48, 0.0, 4.0),   # C3 long pedal -> V2 (v2Offset = 4.0)
        _note(76, 0.5, 3.5),   # E5 held melody -> V1 (v1Offset = 3.5)
        _note(60, 0.8, 1.2),   # C4 enters while V2 is STILL busy until 4.0 -> must NOT collide in V2!
    ]
    resV2 = assignDuplicateTailVoices(v2CollisionCase)
    v2Notes = sorted([n for n in resV2 if n.voice == 2], key=lambda x: x.onsetSec)
    for prevN, nextN in zip(v2Notes, v2Notes[1:]):
        assert nextN.onsetSec >= prevN.offsetSec - 0.04, (
            f"Voice 2 self-collision: {prevN.midiPitch}@[{prevN.onsetSec},{prevN.offsetSec}] vs "
            f"{nextN.midiPitch}@[{nextN.onsetSec},{nextN.offsetSec}]"
        )

    # Non-overlapping sequential Voice 2 notes under held V1 still both get Voice 2
    seqV2 = [
        _note(76, 0.0, 3.0, inst="violin"),
        _note(64, 0.5, 1.0, inst="violin"),
        _note(67, 1.0, 1.5, inst="violin"),
    ]
    resSeq = assignDuplicateTailVoices(seqV2)
    assert {n.midiPitch: n.voice for n in resSeq} == {76: 1, 64: 2, 67: 2}


def test_fx33_2_sustained_soprano_bach_suspension_2nd_step_and_guards() -> None:
    """FX33.2: Held soprano over short chords stays V1; Bach suspensions & 2nd steps preserved; no id(x); chordWindowSec guard."""
    # (c) Sustained soprano C5 (0..2.0) over 2 short accompaniment notes E4, C4 (0..0.3) + moving alto F4, G4
    sopranoHeld = [
        _note(72, 0.0, 2.0),  # C5 held soprano
        _note(64, 0.0, 0.3),  # E4 short accomp
        _note(60, 0.0, 0.3),  # C4 short accomp
        _note(65, 0.3, 0.6),  # F4 moving alto
        _note(67, 0.6, 0.9),  # G4 moving alto
    ]
    resSop = assignDuplicateTailVoices(sopranoHeld)
    byPSop = {n.midiPitch: n.voice for n in resSop}
    assert byPSop[72] == 1, f"Held soprano C5 lost Voice 1: {byPSop}"
    assert byPSop[65] == 2 and byPSop[67] == 2, f"Moving alto under held soprano was not placed in Voice 2: {byPSop}"

    # (d1) Bach suspension: V1 holds G4 (0..1.0), V2 enters C4 (0.5..1.5, extending past V1 offset 1.0)
    suspension = [
        _note(67, 0.0, 1.0, inst="violin"),
        _note(60, 0.5, 1.5, inst="violin"),
    ]
    resSusp = assignDuplicateTailVoices(suspension)
    assert {n.midiPitch: n.voice for n in resSusp} == {67: 1, 60: 2}

    # (d2) 2nd-step counterpoint (major 2nd & minor 2nd below held V1 D5=74)
    step2nd = [
        _note(74, 0.0, 2.0, inst="violin"),
        _note(72, 0.5, 1.0, inst="violin"),  # C5 (2 semitones below D5)
        _note(73, 1.0, 1.5, inst="violin"),  # C#5 (1 semitone below D5)
    ]
    resStep = assignDuplicateTailVoices(step2nd)
    assert {n.midiPitch: n.voice for n in resStep} == {74: 1, 72: 2, 73: 2}

    # No fragile id(x) usage in _splitClusterPedalNotes + fail-loud chordWindowSec < 0 + empty instNotes safe
    assert "id(" not in inspect.getsource(va._splitClusterPedalNotes)
    assert va._assignInstrumentVoices([], chordWindowSec=0.045) == []
    with pytest.raises(ValueError, match="chordWindowSec"):
        assignDuplicateTailVoices([_note(60, 0.0, 1.0)], chordWindowSec=-0.01)


def test_fx33_3a_no_inplace_mutation() -> None:
    """FX33.3a: Direct call to _assignInstrumentVoices must NOT mutate input NoteEvent.voice or list order in-place."""
    rawInputs = [
        _note(60, 0.5, 1.0, inst="violin", voice=1),
        _note(76, 0.0, 2.0, inst="violin", voice=1),
    ]
    origOrder = [n.midiPitch for n in rawInputs]
    outDirect = va._assignInstrumentVoices(rawInputs, chordWindowSec=0.045, instrumentId="violin")
    assert [n.midiPitch for n in rawInputs] == origOrder, "_assignInstrumentVoices mutated input list order in-place"
    assert all(n.voice == 1 for n in rawInputs), "_assignInstrumentVoices mutated input NoteEvent.voice in-place"
    assert {n.midiPitch: n.voice for n in outDirect} == {76: 1, 60: 2}


def test_fx33_3b_advisory_red_note_isolation_and_h06() -> None:
    """FX33.3b: Advisory red note does not pollute black-note allocation, and H-06 piano_lh pedal stays Voice 1."""
    withRed = [
        _note(88, 0.0, 0.1, voice=1, isRed=True),   # Advisory red ghost note (0.1s)
        _note(60, 0.0, 1.0, voice=1, isRed=False),  # Real black chord note (1.0s)
        _note(67, 0.0, 1.0, voice=1, isRed=False),  # Real black chord note (1.0s)
    ]
    resRed = assignDuplicateTailVoices(withRed)
    blackVoices = {n.midiPitch: n.voice for n in resRed if not n.isAdvisoryRedNote}
    assert blackVoices == {60: 1, 67: 1}, f"Advisory red note polluted black-note voices: {blackVoices}"
    assert len([n for n in resRed if n.isAdvisoryRedNote]) == 1

    # Preserve H-06 (piano_lh single-note pedal stays Voice 1)
    lhChord = [
        _note(52, 0.0, 0.2, inst="piano_lh"),
        _note(43, 0.0, 0.8, inst="piano_lh"),
    ]
    assert all(n.voice == 1 for n in assignDuplicateTailVoices(lhChord))


def test_fx34_1_waltz_3_4_and_4_4_lh_patterns_and_generalized_lh() -> None:
    """FX34.1: Waltz 3/4 LH (bass C2 + 2 upper chords) and 4/4 LH separate bass Voice 2 & chords Voice 1 across generalized *_lh staves."""
    # (a1) Waltz 3/4 LH Pattern W1: Beat 1 solo bass C2 (0..1.5s), Beat 2 chord (0.5..0.9s), Beat 3 chord (1.0..1.4s)
    for instId in ("piano_lh", "harp_lh", "organ_lh"):
        waltzSoloBass = [
            _note(36, 0.0, 1.5, inst=instId),  # C2 dotted-half bass
            _note(52, 0.5, 0.9, inst=instId),  # E3 beat 2
            _note(55, 0.5, 0.9, inst=instId),  # G3 beat 2
            _note(52, 1.0, 1.4, inst=instId),  # E3 beat 3
            _note(55, 1.0, 1.4, inst=instId),  # G3 beat 3
        ]
        resW1 = assignDuplicateTailVoices(waltzSoloBass)
        bassV = [n.voice for n in resW1 if n.midiPitch == 36]
        chordV = [n.voice for n in resW1 if n.midiPitch in (52, 55)]
        assert bassV == [2], f"{instId} Waltz 3/4 solo bass C2 must be Voice 2, got {bassV}"
        assert all(v == 1 for v in chordV), f"{instId} Waltz 3/4 upper chords must be Voice 1, got {chordV}"

    # (a2) Waltz 3/4 LH Pattern W2: Beat 1 bass C2 (0..1.5s) + E3 (0..0.4s), Beat 2 chord (0.5..0.9s), Beat 3 chord (1.0..1.4s)
    waltzSimul = [
        _note(36, 0.0, 1.5, inst="piano_lh"),
        _note(52, 0.0, 0.4, inst="piano_lh"),
        _note(55, 0.5, 0.9, inst="piano_lh"),
        _note(55, 1.0, 1.4, inst="piano_lh"),
    ]
    resW2 = assignDuplicateTailVoices(waltzSimul)
    assert [n.voice for n in resW2 if n.midiPitch == 36] == [2]
    assert all(n.voice == 1 for n in resW2 if n.midiPitch > 36)


def test_fx34_2_tempo_aware_trill_chronological_sort_and_guards() -> None:
    """FX34.2 & FX34.3: 30ms trill at 180 BPM stays unmerged, output is sorted chronologically, empty/invalid guards & legacy kwargs work."""
    # (b) 30ms trill at 180 BPM must NOT merge into simultaneous chords when tempoBpm=180.0 is passed
    trillNotes = [
        _note(72, 0.000, 0.030),
        _note(74, 0.030, 0.060),
        _note(72, 0.060, 0.090),
        _note(74, 0.090, 0.120),
    ]
    effWin180 = va._resolveEffectiveChordWindow(0.045, tempoBpm=180.0)
    assert effWin180 < 0.030, f"Expected tempo-aware chordWindowSec < 0.030 at 180 BPM, got {effWin180:.4f}"
    clusters180 = va._clusterChordOnsets(trillNotes, effWin180)
    assert len(clusters180) == 4, f"30ms trill at 180 BPM was merged into {len(clusters180)} clusters!"

    # (c) Output must be chronologically sorted by (onsetSec, instrumentId, voice, -midiPitch)
    contra = [
        _note(76, 0.0, 2.0, inst="violin"),
        _note(64, 0.5, 1.0, inst="violin"),
        _note(67, 1.0, 1.5, inst="violin"),
        _note(74, 2.0, 3.0, inst="violin"),
    ]
    outChron = assignDuplicateTailVoices(contra, store=None, presetName="duet", tempoBpm=120.0)
    onsets = [n.onsetSec for n in outChron]
    assert onsets == sorted(onsets), f"Output not chronologically sorted by onsetSec: {onsets}"
    assert [(n.onsetSec, n.midiPitch, n.voice) for n in outChron] == [
        (0.0, 76, 1),
        (0.5, 64, 2),
        (1.0, 67, 2),
        (2.0, 74, 1),
    ]

    # (d) Empty input [] returns [], invalid chordWindowSec < 0 or tempoBpm <= 0 raises ValueError
    assert assignDuplicateTailVoices([]) == []
    with pytest.raises(ValueError, match="chordWindowSec"):
        assignDuplicateTailVoices(contra, chordWindowSec=-0.01)
    with pytest.raises(ValueError, match="tempoBpm"):
        assignDuplicateTailVoices(contra, tempoBpm=0.0)


def test_rf10_r7_09_non_lh_staff_never_triggers_waltz_bass_voice2() -> None:
    """RF10 / R7-09 (CRITICAL): Solo violin/flute/piano_rh opening held low note must stay Voice 1, not Waltz LH Voice 2."""
    for instId in ("violin", "flute", "piano_rh"):
        phrase = [
            _note(55, 0.0, 1.5, inst=instId),  # G3 sustained opening note
            _note(67, 0.5, 0.9, inst=instId),  # G4 upper note
            _note(69, 1.0, 1.4, inst=instId),  # A4 upper note
        ]
        out = assignDuplicateTailVoices(phrase)
        byPitch = {n.midiPitch: n.voice for n in out}
        assert byPitch[55] == 1, f"{instId} opening low note was misassigned to Voice 2: {byPitch}"


def test_rf10_r7_06_three_note_cluster_case_b_no_pitch_inversion() -> None:
    """RF10 / R7-06 (HIGH): Case B contiguous upper split prevents long bass C2 from jumping into Voice 1 over short C4."""
    threeNote = [
        _note(76, 0.0, 2.00, inst="piano_rh"),  # E5 long soprano
        _note(60, 0.0, 0.25, inst="piano_rh"),  # C4 short inner note
        _note(36, 0.0, 2.00, inst="piano_rh"),  # C2 long bass note
    ]
    out = assignDuplicateTailVoices(threeNote)
    byPitch = {n.midiPitch: n.voice for n in out}
    assert byPitch == {76: 1, 60: 2, 36: 2}, f"Pitch inversion in Case B 3-note cluster: {byPitch}"

    # Contiguous sustained soprano dyad above short inner + long bass still keeps {G5, E5} in V1 and {C4, C2} in V2
    fourNote = [
        _note(79, 0.0, 2.00, inst="piano_rh"),  # G5 long soprano
        _note(76, 0.0, 2.00, inst="piano_rh"),  # E5 long soprano
        _note(60, 0.0, 0.25, inst="piano_rh"),  # C4 short inner
        _note(36, 0.0, 2.00, inst="piano_rh"),  # C2 long bass
    ]
    out4 = assignDuplicateTailVoices(fourNote)
    assert {n.midiPitch: n.voice for n in out4} == {79: 1, 76: 1, 60: 2, 36: 2}


def test_rf10_r7_07_full_precision_sort_zero_chord_window() -> None:
    """RF10 / R7-07 (MED): chordWindowSec==0.0 must only merge identical onsets, not sub-0.1ms distinct onsets."""
    distinctSubMs = [
        _note(72, 1.00004, 3.00004, inst="piano_rh"),  # C5 long, later onset
        _note(60, 1.00001, 1.25001, inst="piano_rh"),  # C4 short, earlier onset (30 us earlier)
    ]
    out = assignDuplicateTailVoices(distinctSubMs, chordWindowSec=0.0)
    # Must NOT cluster together -> neither triggers simultaneous Case B split; chronological order preserved
    assert [(n.midiPitch, n.voice) for n in out] == [(60, 1), (72, 1)]

    # Exact identical onsetSec still clusters and splits Case B cleanly
    identicalOnset = [
        _note(72, 1.00001, 3.00001, inst="piano_rh"),
        _note(60, 1.00001, 1.25001, inst="piano_rh"),
    ]
    outSame = assignDuplicateTailVoices(identicalOnset, chordWindowSec=0.0)
    assert {n.midiPitch: n.voice for n in outSame} == {72: 1, 60: 2}


def test_rf10_r7_08_r7_11_dead_param_generalized_lh_and_single_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """RF10 / R7-08 & R7-11: Remove dead cOffset, generalize LH staff detection, avoid double internal validation."""
    params = inspect.signature(va._isTrueCounterpointEntry).parameters
    assert "cOffset" not in params, f"Dead parameter cOffset still present: {list(params)}"

    for lhId in ("piano_lh", "harp_lh", "organ_lh", "lh", "left_hand", "piano_left", "organ_pedal", "piano_lh_2"):
        assert va._isLeftHandStaff(lhId), f"Expected LH staff=True for {lhId!r}"
        waltz = [
            _note(36, 0.0, 1.5, inst=lhId),
            _note(52, 0.5, 0.9, inst=lhId),
            _note(55, 1.0, 1.4, inst=lhId),
        ]
        res = assignDuplicateTailVoices(waltz)
        assert {n.midiPitch: n.voice for n in res} == {36: 2, 52: 1, 55: 1}, f"Waltz failed for {lhId!r}"

    for nonLhId in ("piano_rh", "violin", "flute", "right_hand", "piano_right", "pedal_harp", ""):
        assert not va._isLeftHandStaff(nonLhId), f"Expected LH staff=False for {nonLhId!r}"

    # Single validation pass when called via assignDuplicateTailVoices across 2 instruments
    valCalls = 0
    resCalls = 0
    origVal = va._validateTimingParams
    origRes = va._resolveEffectiveChordWindow

    def _spyVal(cw: float, tol: float) -> None:
        nonlocal valCalls
        valCalls += 1
        origVal(cw, tol)

    def _spyRes(cw: float, tempoBpm: float | None = None) -> float:
        nonlocal resCalls
        resCalls += 1
        return origRes(cw, tempoBpm)

    monkeypatch.setattr(va, "_validateTimingParams", _spyVal)
    monkeypatch.setattr(va, "_resolveEffectiveChordWindow", _spyRes)
    assignDuplicateTailVoices([_note(60, 0.0, 1.0, inst="piano_rh"), _note(48, 0.0, 1.0, inst="piano_lh")], tempoBpm=120.0)
    assert valCalls == 1, f"Expected 1 _validateTimingParams call, got {valCalls}"
    assert resCalls == 1, f"Expected 1 _resolveEffectiveChordWindow call, got {resCalls}"


def test_rf10_r7_10_production_callers_wire_tempo_bpm(monkeypatch: pytest.MonkeyPatch) -> None:
    """RF10 / R7-10 (HIGH): All 5 production call sites pass tempoBpm to assignDuplicateTailVoices."""
    import ast
    from pathlib import Path
    import engine.ropetree.RopeCoordinator as rc_mod
    import engine.spectral.MIDISeed as ms_mod
    import engine.synthesis.ArticulationFSM as af_mod
    from engine.Schema import CandidateNoteGraph

    # 1. Static AST audit: every production call to assignDuplicateTailVoices must pass tempoBpm=
    expectedCounts = {
        "engine/ropetree/RopeCoordinator.py": 2,
        "engine/spectral/CQTNMF.py": 1,
        "engine/spectral/MIDISeed.py": 1,
        "engine/synthesis/ArticulationFSM.py": 1,
    }
    for relPath, expected in expectedCounts.items():
        tree = ast.parse(Path(relPath).read_text(encoding="utf-8"))
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "assignDuplicateTailVoices"
        ]
        assert len(calls) == expected, f"{relPath}: expected {expected} calls, found {len(calls)}"
        for call in calls:
            kwNames = {kw.arg for kw in call.keywords}
            assert "tempoBpm" in kwNames, f"{relPath}:{call.lineno} missing tempoBpm= kwarg"

    # 2. Runtime spy on MIDISeed.fuseSeedMidi
    seenMidiTempos: list[float | None] = []
    origMidiAssign = ms_mod.assignDuplicateTailVoices

    def _spyMidi(*args, **kwargs):
        seenMidiTempos.append(kwargs.get("tempoBpm"))
        return origMidiAssign(*args, **kwargs)

    monkeypatch.setattr(ms_mod, "assignDuplicateTailVoices", _spyMidi)
    graph = CandidateNoteGraph(presetName="piano_solo", durationSec=2.0, tempoBpm=180.0, notes=[_note(60, 0.0, 0.5)])
    ms_mod.fuseSeedMidi(graph, [_note(64, 0.5, 1.0)])
    assert seenMidiTempos == [180.0], f"MIDISeed did not forward tempoBpm=180.0: {seenMidiTempos}"

    # 3. Runtime spy on ArticulationFSM.applyArticulationFsm
    seenArtTempos: list[float | None] = []
    origArtAssign = af_mod.assignDuplicateTailVoices

    def _spyArt(*args, **kwargs):
        seenArtTempos.append(kwargs.get("tempoBpm"))
        return origArtAssign(*args, **kwargs)

    monkeypatch.setattr(af_mod, "assignDuplicateTailVoices", _spyArt)
    af_mod.applyArticulationFsm([_note(60, 0.0, 0.5), _note(64, 0.5, 1.0)], tempoBpm=180.0)
    assert seenArtTempos == [180.0], f"ArticulationFSM did not forward tempoBpm=180.0: {seenArtTempos}"

    # 4. Signature check on RopeCoordinator functions
    for fnName in ("_beamSearchTuttiSlice", "refineDirtySlice", "runAdaptiveRefinementLoop"):
        sig = inspect.signature(getattr(rc_mod, fnName))
        assert "tempoBpm" in sig.parameters, f"RopeCoordinator.{fnName} missing tempoBpm parameter"


def test_rf2_05_case_a_contiguous_bottom_up_prevents_pitch_crossing() -> None:
    """[RF2-05] Case A scans bottom-up contiguously so inner sustained notes never cause Voice 1/2 pitch crossing."""
    # 1. Inner sustained note [E5 (0.25s), C4 (2.0s), C2 (0.25s)] must NOT split into crossed V1={E5,C2} / V2={C4}
    innerSustained = [_note(76, 0.0, 0.25), _note(60, 0.0, 2.0), _note(36, 0.0, 0.25)]
    resInner = assignDuplicateTailVoices(innerSustained)
    v1Inner = [n.midiPitch for n in resInner if n.voice == 1]
    v2Inner = [n.midiPitch for n in resInner if n.voice == 2]
    assert v2Inner == [] and sorted(v1Inner) == [36, 60, 76], f"Illegal Voice 1/2 pitch crossing: {resInner}"

    # 2. 2-note sustained bass under short melody: [C5 (0.25s), C3 (2.0s)] -> V1={72}, V2={48}
    resTwo = assignDuplicateTailVoices([_note(72, 0.0, 0.25), _note(48, 0.0, 2.0)])
    assert {n.midiPitch: n.voice for n in resTwo} == {72: 1, 48: 2}

    # 3. 3-note melody dyad over sustained bass pedal: [E5 (0.25s), C4 (0.25s), C2 (2.0s)] -> {76:1, 60:1, 36:2}
    resDyad = assignDuplicateTailVoices([_note(76, 0.0, 0.25), _note(60, 0.0, 0.25), _note(36, 0.0, 2.0)])
    assert {n.midiPitch: n.voice for n in resDyad} == {76: 1, 60: 1, 36: 2}

    # 4. 3-note melody over sustained bass fifth: [E5 (0.25s), G3 (2.0s), C3 (2.0s)] -> {76:1, 55:2, 48:2}
    resFifth = assignDuplicateTailVoices([_note(76, 0.0, 0.25), _note(55, 0.0, 2.0), _note(48, 0.0, 2.0)])
    assert {n.midiPitch: n.voice for n in resFifth} == {76: 1, 55: 2, 48: 2}

    # 5. Case B regression: [E5 (2.0s), C4 (0.25s), C2 (2.0s)] -> {76:1, 60:2, 36:2}
    resCaseB = assignDuplicateTailVoices([_note(76, 0.0, 2.0), _note(60, 0.0, 0.25), _note(36, 0.0, 2.0)])
    assert {n.midiPitch: n.voice for n in resCaseB} == {76: 1, 60: 2, 36: 2}


def test_rf3b2_10_piano_lh_case_b_blocked_without_two_moving_lower_attacks() -> None:
    """[RF3B2-10] piano_lh Case B (upper longer than lower) must stay Voice 1 unless >=2 lower attacks move beneath it."""
    # (a) Isolated LH chord where upper note holds longer (0 moving lower attacks) -> NO spurious Voice 2 (XML Voice 6)!
    lhChord = [
        _note(55, 0.0, 1.2, inst="piano_lh"),
        _note(43, 0.0, 0.25, inst="piano_lh"),
    ]
    resSingle = assignDuplicateTailVoices(lhChord, tempoBpm=128.0)
    assert all(n.voice == 1 for n in resSingle), f"Spurious LH Voice 2 created without moving lower voice: {resSingle}"

    # (b) True LH counterpoint: sustained upper note (1.5s) over >=2 moving lower bass attacks -> splits cleanly into V1/V2
    lhContra = [
        _note(60, 0.0, 1.5, inst="piano_lh"),
        _note(48, 0.0, 0.35, inst="piano_lh"),
        _note(45, 0.45, 0.85, inst="piano_lh"),
        _note(43, 0.90, 1.30, inst="piano_lh"),
    ]
    resContra = assignDuplicateTailVoices(lhContra, tempoBpm=120.0)
    assert {n.midiPitch: n.voice for n in resContra} == {60: 1, 48: 2, 45: 2, 43: 2}


def test_ghp10_no_false_lh_counterpoint_voice6_and_rh_fermata_case_b_guard() -> None:
    """[GHP-10] Block non-simultaneous LH Voice 6 when no LH Voice 2 is active, and require >=0.90s & >=3.0x for non-moving RH Case B."""
    lhArp = [
        _note(52, 0.0, 1.2, inst="piano_lh"),
        _note(45, 0.4, 0.9, inst="piano_lh"),
    ]
    resLh = assignDuplicateTailVoices(lhArp, tempoBpm=128.0)
    assert all(n.voice == 1 for n in resLh), f"Non-simultaneous LH entry spawned false Voice 6: {resLh}"

    rhFermata = [
        _note(76, 0.0, 1.15, inst="piano_rh"),
        _note(72, 0.0, 0.50, inst="piano_rh"),
    ]
    resRh = assignDuplicateTailVoices(rhFermata, tempoBpm=58.0)
    assert all(n.voice == 1 for n in resRh), f"RH Bar-4 fermata chord split into Voice 2 without moving lower voice: {resRh}"


