from __future__ import annotations

import ast
import pathlib
from collections import Counter

import pytest

from engine.neural.yourmt3.utils import event2note as e2n
from engine.neural.yourmt3.utils.event2note import (
    event2note_event,
    merge_zipped_note_events_and_ties_to_notes,
    note_event2note,
)
from engine.neural.yourmt3.utils.note_event_dataclasses import Event, NoteEvent


def test_fx83_no_16s_leak_on_shift205_zero_ms_glitch_and_backward_shift() -> None:
    """[FX83.1 / F-01, F-02] Closes all 3 16.0s leak vectors (shift=205 boundary, 0ms glitch, backward shift) & preserves legato."""
    # 1) Segment boundary inversion: shift=205 (2.050s) > seg1 start_time (2.0479375s)
    seg0_ev = [
        Event("tie", 0),
        Event("shift", 205),
        Event("program", 0),
        Event("velocity", 1),
        Event("pitch", 60),
        Event("EOS", 0),
    ]
    seg1_ev = [Event("tie", 0), Event("EOS", 0)]
    seg0 = (*event2note_event(seg0_ev, start_time=0.0)[:3], 0.0)
    seg1 = (*event2note_event(seg1_ev, start_time=2.0479375)[:3], 2.0479375)
    notes_bnd, _ = merge_zipped_note_events_and_ties_to_notes([seg0, seg1], end_time=30.0)
    assert len(notes_bnd) == 1
    assert (notes_bnd[0].offset - notes_bnd[0].onset) < 0.1, (
        f"shift=205 boundary inverted forced Note-OFF and leaked {notes_bnd[0].offset - notes_bnd[0].onset:.2f}s!"
    )

    # 2) Zero-duration glitch (ON + OFF on same tick without prior open note) MUST NOT leak 16.0s
    glitch_evs = [
        Event("tie", 0),
        Event("shift", 50),
        Event("program", 0),
        Event("velocity", 1),
        Event("pitch", 64),
        Event("velocity", 0),
        Event("pitch", 64),
        Event("EOS", 0),
    ]
    nes_g, _, _, _ = event2note_event(glitch_evs, start_time=0.0)
    notes_g, _ = note_event2note(nes_g, end_time=20.0)
    assert all((n.offset - n.onset) < 1.0 for n in notes_g), f"0ms glitch leaked into long note: {notes_g}"

    # Direct note_event2note 0ms glitch must also not leak 16s, while TRUE legato (OFF+ON at 0.50) stays intact!
    direct_glitch = [
        NoteEvent(is_drum=False, program=0, time=0.50, velocity=1, pitch=60),
        NoteEvent(is_drum=False, program=0, time=0.50, velocity=0, pitch=60),
    ]
    notes_dg, _ = note_event2note(direct_glitch, end_time=20.0)
    assert notes_dg == [], f"Direct 0ms glitch leaked: {notes_dg}"

    legato = [
        NoteEvent(is_drum=False, program=0, time=0.10, velocity=1, pitch=60),
        NoteEvent(is_drum=False, program=0, time=0.50, velocity=0, pitch=60),
        NoteEvent(is_drum=False, program=0, time=0.50, velocity=1, pitch=60),
        NoteEvent(is_drum=False, program=0, time=0.90, velocity=0, pitch=60),
    ]
    notes_leg, _ = note_event2note(legato, end_time=2.0)
    assert len(notes_leg) == 2
    assert abs(notes_leg[0].onset - 0.10) < 1e-4 and abs(notes_leg[0].offset - 0.50) < 1e-4
    assert abs(notes_leg[1].onset - 0.50) < 1e-4 and abs(notes_leg[1].offset - 0.90) < 1e-4

    # 3) Backward shift (shift=50 ON -> shift=10 OFF) MUST NOT leak 16.0s
    back_evs = [
        Event("tie", 0),
        Event("shift", 50),
        Event("program", 0),
        Event("velocity", 1),
        Event("pitch", 67),
        Event("shift", 10),
        Event("velocity", 0),
        Event("pitch", 67),
        Event("EOS", 0),
    ]
    nes_b, _, _, err_b = event2note_event(back_evs, start_time=0.0)
    notes_b, _ = note_event2note(nes_b, end_time=20.0)
    assert err_b["Err/Shift out of range"] >= 1
    assert all((n.offset - n.onset) < 1.0 for n in notes_b), f"Backward shift leaked into long note: {notes_b}"


def test_fx83_tie_time_none_velocity_non_binary_eos_stop_dedup_and_counter() -> None:
    """[FX83.2 / F-03..F-06] Tie time=None safe, velocity 2..127 kept, tie stops at EOS, dedup last_activity, Counter.update."""
    # 1) tie_note_events with time=None MUST NOT crash TypeError or emit Note(onset=None)
    tie_ne = [NoteEvent(is_drum=False, program=0, time=None, velocity=1, pitch=60)]
    close_ne = [
        NoteEvent(is_drum=False, program=0, time=0.50, velocity=0, pitch=60),
        NoteEvent(is_drum=False, program=0, time=0.60, velocity=1, pitch=62),
        NoteEvent(is_drum=False, program=0, time=1.00, velocity=0, pitch=62),
    ]
    notes_tie, _ = note_event2note(close_ne, tie_note_events=tie_ne, end_time=2.0)
    assert len(notes_tie) == 1 and notes_tie[0].pitch == 62 and notes_tie[0].onset == 0.60

    # 2) Non-binary velocity (2..127) MUST be preserved (NOT dropped by `velocity == 1`!)
    vel_nes = [
        NoteEvent(is_drum=False, program=0, time=0.20, velocity=80, pitch=64),
        NoteEvent(is_drum=False, program=0, time=0.70, velocity=0, pitch=64),
        NoteEvent(is_drum=True, program=128, time=0.30, velocity=96, pitch=36),
    ]
    notes_v, err_v = note_event2note(vel_nes, end_time=2.0)
    assert len(notes_v) == 2, f"Non-binary velocity notes dropped: {notes_v}"
    p64 = [n for n in notes_v if not n.is_drum][0]
    assert p64.velocity == 80 and err_v.get("Err/onset not found", 0) == 0

    # 3) Tie scan MUST stop at EOS (ignore garbage `tie` token placed after EOS)
    eos_before_tie = [
        Event("program", 0),
        Event("EOS", 0),
        Event("tie", 0),
        Event("shift", 10),
        Event("velocity", 1),
        Event("pitch", 60),
    ]
    nes_eos, _, _, err_eos = event2note_event(eos_before_tie, start_time=0.0)
    assert nes_eos == [] and err_eos["Err/Missing tie"] == 1

    # 4) Duplicate double Note-ON deduplicates last_activity
    dup_on = [
        Event("tie", 0),
        Event("shift", 10),
        Event("program", 0),
        Event("velocity", 1),
        Event("pitch", 60),
        Event("shift", 20),
        Event("pitch", 60),
        Event("EOS", 0),
    ]
    _, _, last_act, err_dup = event2note_event(dup_on, start_time=0.0)
    assert last_act.count((0, 60)) == 1, f"Duplicate entries in last_activity: {last_act}"
    assert isinstance(err_dup, Counter)

    # 5) merge_zipped returns a real collections.Counter with integer counts (no dict.update overwrite)
    segA = (
        [NoteEvent(is_drum=False, program=0, time=0.1, velocity=1, pitch=60)],
        [],
        [(0, 60)],
        0.0,
    )
    segB = ([], [], [], 2.0)
    _, merged_err = merge_zipped_note_events_and_ties_to_notes([segA, segB], end_time=4.0)
    assert isinstance(merged_err, Counter), f"Expected collections.Counter, got {type(merged_err)}"
    assert all(isinstance(v, int) for v in merged_err.values())


def test_fx83_no_inplace_sort_end_time_clamp_guards_dead_imports_and_mccabe_cc() -> None:
    """[FX83.1 & FX83.3 / H-01..H-04, L-01] No in-place sort, clamps overshoot end_time, ValueError guards, dead imports, CC<=15."""
    # 1) note_event2note MUST NOT mutate caller's note_events list in-place
    orig = [
        NoteEvent(is_drum=False, program=0, time=0.8, velocity=0, pitch=60),
        NoteEvent(is_drum=False, program=0, time=0.2, velocity=1, pitch=60),
    ]
    snapshot = list(orig)
    note_event2note(orig, sort=True, end_time=2.0)
    assert orig == snapshot, "note_event2note mutated caller's note_events list in-place!"

    # 2) Post-EOF overshoot clamped/dropped cleanly against end_time
    post_eof = [
        NoteEvent(is_drum=False, program=0, time=10.20, velocity=1, pitch=60),
        NoteEvent(is_drum=False, program=0, time=9.995, velocity=1, pitch=62),
    ]
    notes_clamped, _ = note_event2note(post_eof, end_time=10.0)
    assert all(n.onset < 10.0 and n.offset <= 10.0 for n in notes_clamped), (
        f"Notes overshot end_time=10.0: {notes_clamped}"
    )

    # 3) ValueError (not AssertionError/ZeroDivisionError) for tps <= 0 and start_time < 0
    with pytest.raises(ValueError):
        event2note_event([], start_time=-0.1)
    with pytest.raises(ValueError):
        event2note_event([], start_time=0.0, tps=0)
    with pytest.raises(ValueError):
        event2note_event([], start_time=0.0, tps=-100)

    # 4) Dead imports removed, no typing.Counter shadowing, no asserts, and ALL functions CC <= 15
    src = pathlib.Path("engine/neural/yourmt3/utils/event2note.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert asserts == [], f"Assert statements remain at lines: {asserts}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name != "warnings", "Unused import `warnings` remains"
        elif isinstance(node, ast.ImportFrom) and node.module == "typing":
            names = {a.name for a in node.names}
            assert "Dict" not in names, "Unused import `Dict` remains"
            assert "Counter" not in names, "typing.Counter shadows collections.Counter"

    cc_nodes = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp, ast.comprehension)
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cc = 1 + sum(1 for c in ast.walk(fn) if isinstance(c, cc_nodes)) + sum(
                len(c.values) - 1 for c in ast.walk(fn) if isinstance(c, ast.BoolOp)
            )
            assert cc <= 15, f"{fn.name} McCabe CC={cc} exceeds 15"


def test_rf2b2_32_shift205_collision_and_50pct_overlap_solo_stride() -> None:
    """[RF2B2-32] Skip synthetic OFF when incoming segment already re-onsets key at time <= off_time."""
    # 1) shift=205 collision: seg0 ON at 2.050s (no OFF), seg1 starts at 2.0479375s with ON(2.0479375) -> OFF(2.50)
    seg0 = (
        [NoteEvent(is_drum=False, program=0, time=2.050, velocity=1, pitch=60)],
        [],
        [(0, 60)],
        0.0,
    )
    seg1 = (
        [
            NoteEvent(is_drum=False, program=0, time=2.0479375, velocity=1, pitch=60),
            NoteEvent(is_drum=False, program=0, time=2.500, velocity=0, pitch=60),
        ],
        [],
        [],
        2.0479375,
    )
    notesCol, errCol = merge_zipped_note_events_and_ties_to_notes([seg0, seg1], end_time=4.0)
    assert max(n.offset for n in notesCol) == pytest.approx(2.500, abs=1e-4), (
        f"Synthetic OFF truncated seg1 note at 2.06s: {notesCol}"
    )
    assert errCol.get("Err/onset not found", 0) == 0

    # 2) 50%-overlap solo stride: seg0 ON at 1.50s (open), seg1 (start=1.024s) re-transcribes ON(1.50) -> OFF(2.20)
    s0 = (
        [NoteEvent(is_drum=False, program=0, time=1.50, velocity=1, pitch=64)],
        [],
        [(0, 64)],
        0.0,
    )
    s1 = (
        [
            NoteEvent(is_drum=False, program=0, time=1.50, velocity=1, pitch=64),
            NoteEvent(is_drum=False, program=0, time=2.20, velocity=0, pitch=64),
        ],
        [],
        [],
        1.024,
    )
    notesOv, errOv = merge_zipped_note_events_and_ties_to_notes([s0, s1], end_time=4.0)
    assert max(n.offset for n in notesOv) == pytest.approx(2.20, abs=1e-4), (
        f"50%-overlap synthetic OFF chopped note to 10ms stub: {notesOv}"
    )
    assert errOv.get("Err/onset not found", 0) == 0

