# Copyright 2024 The YourMT3 Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Please see the details in the LICENSE file.
"""event2note.py:

Event to NoteEvent:
• event2note_event

NoteEvent to Note:
• note_event2note
• merge_zipped_note_events_and_ties_to_notes
"""
from __future__ import annotations

import math
from collections import Counter
from typing import List, Optional, Tuple

from engine.neural.yourmt3.utils.note2event import trim_overlapping_notes, validate_notes
from engine.neural.yourmt3.utils.note_event_dataclasses import Event, Note, NoteEvent

MINIMUM_OFFSET_SEC = 0.01
_DRUM_PROGRAM = 128
_DEFAULT_TPS = 100
_DEFAULT_MAX_NOTE_DURATION_SEC = 16.0

DECODING_ERR_TYPES = [
    "decoding_time",
    "Err/Missing prg in tie",
    "Err/Missing tie",
    "Err/Shift out of range",
    "Err/Missing prg",
    "Err/Missing vel",
    "Err/Note off without note on",
    "Err/Multi-tie type 1",
    "Err/Multi-tie type 2",
    "Err/Unknown event",
    "Err/onset not found",
    "Err/active ne incomplete",
    "Err/merging segment tie",
    "Err/long note > 10s",
]


def _append_unique_activity(last_activity: List[Tuple[int, int]], key: Tuple[int, int]) -> None:
    if key not in last_activity:
        last_activity.append(key)


def _collect_tie_events(
    events: List[Event],
    error_counter: Counter[str],
) -> Tuple[Optional[int], Optional[int], List[NoteEvent], List[Tuple[int, int]]]:
    tie_index: Optional[int] = None
    program_state: Optional[int] = None
    tie_note_events: List[NoteEvent] = []
    last_activity: List[Tuple[int, int]] = []

    for i, e in enumerate(events):
        if e.type == "tie":
            tie_index = i
            break
        if e.type in ("shift", "EOS"):
            break
        if e.type == "program":
            program_state = e.value
        elif e.type == "pitch":
            if program_state is None:
                error_counter["Err/Missing prg in tie"] += 1
                continue
            tie_note_events.append(NoteEvent(is_drum=False, program=program_state, time=None, velocity=1, pitch=e.value))
            _append_unique_activity(last_activity, (program_state, e.value))
    return tie_index, program_state, tie_note_events, last_activity


def _handle_pitch_event(
    pitch: int,
    program_state: Optional[int],
    velocity_state: Optional[int],
    event_time: float,
    note_events: List[NoteEvent],
    last_activity: List[Tuple[int, int]],
) -> None:
    if program_state is None:
        raise ValueError("Err/Missing prg")
    if velocity_state is None or velocity_state < 0:
        raise ValueError("Err/Missing vel")
    key = (program_state, pitch)
    if velocity_state > 0:
        _append_unique_activity(last_activity, key)
    elif velocity_state == 0 and key in last_activity:
        last_activity.remove(key)
    else:
        raise ValueError("Err/Note off without note on")
    note_events.append(
        NoteEvent(is_drum=False, program=program_state, time=event_time, velocity=velocity_state, pitch=pitch)
    )


def _process_main_event(
    e: Event,
    state: dict,
    start_tick: int,
    tps: int,
    note_events: List[NoteEvent],
    last_activity: List[Tuple[int, int]],
    max_shift_ticks: Optional[int] = None,
) -> bool:
    """Process one post-tie event; returns True if EOS reached."""
    ev_type = e.type
    if ev_type == "EOS":
        return True
    if ev_type in ("PAD", "UNK"):
        return False
    if ev_type == "shift":
        if e.value <= 0 or e.value < state["last_shift"] or (max_shift_ticks is not None and e.value > max_shift_ticks):
            raise ValueError("Err/Shift out of range")
        state["last_shift"] = e.value
        state["tick_state"] = start_tick + e.value
        return False
    if ev_type == "drum":
        note_events.append(
            NoteEvent(is_drum=True, program=_DRUM_PROGRAM, time=state["tick_state"] / tps, velocity=1, pitch=e.value)
        )
        return False
    if ev_type == "program":
        state["program_state"] = e.value
        return False
    if ev_type == "velocity":
        state["velocity_state"] = e.value
        return False
    if ev_type == "pitch":
        _handle_pitch_event(
            e.value, state["program_state"], state["velocity_state"], state["tick_state"] / tps, note_events, last_activity
        )
        return False
    if ev_type == "tie":
        raise ValueError("Err/Multi-tie type 1" if state["tick_state"] == start_tick else "Err/Multi-tie type 2")
    raise ValueError("Err/Unknown event")


def event2note_event(
    events: List[Event],
    start_time: float = 0.0,
    sort: bool = True,
    tps: int = _DEFAULT_TPS,
    max_shift_ticks: Optional[int] = None,
) -> Tuple[List[NoteEvent], List[NoteEvent], List[Tuple[int, int]], Counter[str]]:
    """Convert raw codec `Event` stream to `(note_events, tie_note_events, last_activity, error_counter)`."""
    if not isinstance(start_time, (int, float)) or not math.isfinite(float(start_time)) or float(start_time) < 0.0:
        raise ValueError(f"start_time must be a finite float >= 0, got {start_time!r}")
    if not isinstance(tps, int) or isinstance(tps, bool) or tps <= 0:
        raise ValueError(f"tps must be a positive int, got {tps!r}")

    error_counter: Counter[str] = Counter()
    tie_index, program_state, tie_note_events, last_activity = _collect_tie_events(events, error_counter)
    if tie_index is None:
        error_counter["Err/Missing tie"] += 1
        return [], [], [], error_counter

    note_events: List[NoteEvent] = []
    start_tick = round(float(start_time) * tps)
    state = {"program_state": program_state, "velocity_state": None, "tick_state": start_tick, "last_shift": 0}

    for e in events[tie_index + 1 :]:
        try:
            if _process_main_event(e, state, start_tick, tps, note_events, last_activity, max_shift_ticks=max_shift_ticks):
                break
        except ValueError as ve:
            error_counter[str(ve)] += 1

    note_events = _drop_zero_duration_glitches(note_events)
    if sort:
        note_events = sorted(note_events, key=lambda n_ev: (n_ev.time, n_ev.is_drum, n_ev.program, n_ev.velocity, n_ev.pitch))
        tie_note_events = sorted(tie_note_events, key=lambda n_ev: (n_ev.is_drum, n_ev.program, n_ev.pitch))

    return note_events, tie_note_events, last_activity, error_counter


def _drop_zero_duration_glitches(note_events: List[NoteEvent]) -> List[NoteEvent]:
    """Drop same-tick ON->OFF 0ms glitches (when no prior note was open) while preserving true legato OFF->ON."""
    open_onset: dict[Tuple[int, int], Tuple[int, float]] = {}
    dropped_indices: set[int] = set()

    for idx, ne in enumerate(note_events):
        if ne.time is None or ne.is_drum:
            continue
        key = (ne.program, ne.pitch)
        if ne.velocity > 0:
            if key not in open_onset:
                open_onset[key] = (idx, float(ne.time))
        elif ne.velocity == 0:
            prev = open_onset.pop(key, None)
            if prev is not None and prev[1] == float(ne.time):
                dropped_indices.add(prev[0])
                dropped_indices.add(idx)

    if not dropped_indices:
        return [ne for ne in note_events if ne.time is not None]
    return [ne for idx, ne in enumerate(note_events) if idx not in dropped_indices and ne.time is not None]


def _apply_note_event(
    ne: NoteEvent,
    active_note_events: dict[Tuple[int, int], NoteEvent],
    notes: List[Note],
) -> None:
    if ne.is_drum:
        if ne.velocity > 0:
            notes.append(
                Note(
                    is_drum=True,
                    program=_DRUM_PROGRAM,
                    onset=ne.time,
                    offset=ne.time + MINIMUM_OFFSET_SEC,
                    pitch=ne.pitch,
                    velocity=ne.velocity,
                )
            )
        return

    key = (ne.pitch, ne.program)
    if ne.velocity > 0:
        active_ne = active_note_events.get(key)
        if active_ne is not None:
            active_note_events.pop(key)
            if active_ne.time is not None:
                notes.append(Note(False, active_ne.program, active_ne.time, ne.time, active_ne.pitch, active_ne.velocity))
        active_note_events[key] = ne
    elif ne.velocity == 0:
        active_ne = active_note_events.pop(key, None)
        if active_ne is None:
            raise ValueError("Err/onset not found")
        if active_ne.time is not None:
            notes.append(Note(False, active_ne.program, active_ne.time, ne.time, active_ne.pitch, active_ne.velocity))


def _close_active_notes(
    active_note_events: dict[Tuple[int, int], NoteEvent],
    notes: List[Note],
    end_time: Optional[float],
    max_note_duration_sec: float,
    error_counter: Counter[str],
) -> None:
    end_lim = float(end_time) if end_time is not None else None
    for ne in active_note_events.values():
        if ne.velocity <= 0:
            continue
        if ne.program is None or ne.pitch is None:
            error_counter["Err/active ne incomplete"] += 1
            continue
        if ne.time is None:
            continue
        if end_lim is not None:
            if ne.time >= end_lim:
                continue
            eof_offset = min(end_lim, ne.time + max_note_duration_sec)
        else:
            eof_offset = ne.time + MINIMUM_OFFSET_SEC
        notes.append(
            Note(is_drum=False, program=ne.program, onset=ne.time, offset=eof_offset, pitch=ne.pitch, velocity=ne.velocity)
        )


def _clamp_notes_to_end_time(notes: List[Note], end_time: Optional[float]) -> List[Note]:
    if end_time is None:
        return notes
    end_lim = float(end_time)
    clamped: List[Note] = []
    for n in notes:
        if n.onset is None or n.offset is None or n.onset >= end_lim:
            continue
        if n.offset > end_lim:
            n.offset = end_lim
        if n.offset > n.onset:
            clamped.append(n)
    return clamped


def note_event2note(
    note_events: List[NoteEvent],
    tie_note_events: Optional[List[NoteEvent]] = None,
    sort: bool = True,
    fix_offset: bool = True,
    trim_overlap: bool = True,
    end_time: Optional[float] = None,
    max_note_duration_sec: float = _DEFAULT_MAX_NOTE_DURATION_SEC,
) -> Tuple[List[Note], Counter[str]]:
    """Convert `NoteEvent` sequence to validated `Note` objects without mutating caller's input list."""
    notes: List[Note] = []
    active_note_events: dict[Tuple[int, int], NoteEvent] = {}
    error_counter: Counter[str] = Counter()

    if tie_note_events is not None:
        for ne in tie_note_events:
            active_note_events[(ne.pitch, ne.program)] = ne

    cleaned = _drop_zero_duration_glitches(note_events)
    ordered = (
        sorted(cleaned, key=lambda ne: (ne.time, ne.is_drum, ne.pitch, ne.velocity, ne.program))
        if sort
        else cleaned
    )

    for ne in ordered:
        try:
            _apply_note_event(ne, active_note_events, notes)
        except ValueError as ve:
            error_counter[str(ve)] += 1

    _close_active_notes(active_note_events, notes, end_time, max_note_duration_sec, error_counter)

    if fix_offset:
        for n in notes:
            if n.offset - n.onset > max_note_duration_sec:
                n.offset = n.onset + max_note_duration_sec
                error_counter["Err/long note > 10s"] += 1

    if sort:
        notes = sorted(notes, key=lambda note: (note.onset, note.is_drum, note.program, note.velocity, note.pitch))
    if fix_offset:
        notes = validate_notes(notes, fix=True)
    if trim_overlap:
        notes = trim_overlapping_notes(notes, sort=True)
    notes = _clamp_notes_to_end_time(notes, end_time)
    return notes, error_counter


def _has_early_reonset(nes: List[NoteEvent], key: Tuple[int, int], off_time: float) -> bool:
    return any(
        (not ne.is_drum) and ne.velocity > 0 and ne.time is not None and (ne.program, ne.pitch) == key and float(ne.time) <= off_time
        for ne in nes
    )


def merge_zipped_note_events_and_ties_to_notes(
    zipped_note_events_and_ties,
    force_note_off_missing_tie: bool = True,
    fix_offset: bool = True,
    end_time: Optional[float] = None,
    max_note_duration_sec: float = _DEFAULT_MAX_NOTE_DURATION_SEC,
) -> Tuple[List[Note], Counter[str]]:
    """Merge multi-segment `(note_events, tie_note_events, last_activity, start_time)` tuples into `Note`s."""
    merged_note_events: List[NoteEvent] = []
    prev_last_activity: Optional[List[Tuple[int, int]]] = None
    last_onset_time: dict[Tuple[int, int], float] = {}
    seg_merge_err_cnt: Counter[str] = Counter()

    for nes, tie_nes, last_activity, start_time in zipped_note_events_and_ties:
        if prev_last_activity is not None and force_note_off_missing_tie:
            prog_pitch_tie = {(ne.program, ne.pitch) for ne in tie_nes}
            for prog_pitch_pla in dict.fromkeys(prev_last_activity):
                if prog_pitch_pla not in prog_pitch_tie:
                    prev_onset = last_onset_time.pop(prog_pitch_pla, None)
                    off_time = (
                        max(float(start_time), prev_onset + MINIMUM_OFFSET_SEC)
                        if prev_onset is not None
                        else float(start_time)
                    )
                    if not _has_early_reonset(nes, prog_pitch_pla, off_time):
                        merged_note_events.append(
                            NoteEvent(is_drum=False, program=prog_pitch_pla[0], time=off_time, velocity=0, pitch=prog_pitch_pla[1])
                        )
                        seg_merge_err_cnt["Err/merging segment tie"] += 1
        for ne in nes:
            if not ne.is_drum and ne.time is not None:
                key = (ne.program, ne.pitch)
                if ne.velocity > 0:
                    last_onset_time[key] = float(ne.time)
                elif ne.velocity == 0:
                    last_onset_time.pop(key, None)
        merged_note_events.extend(nes)
        prev_last_activity = last_activity

    notes, err_cnt = note_event2note(
        merged_note_events,
        tie_note_events=None,
        fix_offset=fix_offset,
        end_time=end_time,
        max_note_duration_sec=max_note_duration_sec,
    )
    err_cnt.update(seg_merge_err_cnt)
    return notes, err_cnt
