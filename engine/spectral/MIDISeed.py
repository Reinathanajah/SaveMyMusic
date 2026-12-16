from __future__ import annotations

from pathlib import Path

import mido

from engine.calibration.DeTailStore import assignDuplicateTailVoices
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent


def _mapProgramToInstrument(
    midiProgram1based: int | None,
    midiPitch: int,
    preset: InstrumentationPreset,
) -> str:
    if midiProgram1based is not None:
        for inst in preset.instruments:
            if inst.midiProgram == midiProgram1based:
                return inst.id
    # Fallback: pick instrument whose playable range best centers around midi_pitch
    inRange = [i for i in preset.instruments if i.midiMin <= midiPitch <= i.midiMax]
    candidates = inRange if inRange else preset.instruments
    best = min(
        candidates,
        key=lambda i: abs(midiPitch - 0.5 * (i.midiMin + i.midiMax)),
    )
    return best.id


def _closeSeedNote(
    item: tuple[float, int, int | None],
    pitch: int,
    endT: float,
    minDurationSec: float,
    preset: InstrumentationPreset,
    confidence: float,
    notes: list[NoteEvent],
) -> None:
    startT, vel, prog = item
    if endT - startT < minDurationSec or not (21 <= pitch <= 108):
        return
    notes.append(
        NoteEvent(
            instrumentId=_mapProgramToInstrument(prog, pitch, preset),
            midiPitch=pitch,
            onsetSec=round(startT, 4),
            offsetSec=round(endT, 4),
            velocity=max(1, min(127, vel)),
            confidence=confidence,
            voice=1,
            source="midi_seed",
        )
    )


def loadSeedMidi(
    midiPath: str | Path,
    preset: InstrumentationPreset,
    minDurationSec: float = 0.04,
) -> list[NoteEvent]:
    """Load an external AMT MIDI file (`--seed-midi`) into typed NoteEvents mapped to `preset`."""
    path = Path(midiPath)
    if not path.exists():
        raise FileNotFoundError(f"Seed MIDI not found: {path}")

    mid = mido.MidiFile(str(path))
    channelPrograms: dict[int, int] = {}
    active: dict[tuple[int, int], tuple[float, int, int | None]] = {}
    notes: list[NoteEvent] = []

    tSec = 0.0
    for msg in mid:
        tSec += float(msg.time)
        if getattr(msg, "channel", None) == 9:
            continue
        if msg.type == "program_change":
            channelPrograms[msg.channel] = int(msg.program) + 1  # GM 1-based
        elif msg.type == "note_on" and msg.velocity > 0:
            key = (msg.channel, int(msg.note))
            if key in active:
                _closeSeedNote(active.pop(key), int(msg.note), tSec, minDurationSec, preset, 0.75, notes)
            active[key] = (tSec, int(msg.velocity), channelPrograms.get(msg.channel))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, int(msg.note))
            if key in active:
                _closeSeedNote(active.pop(key), int(msg.note), tSec, minDurationSec, preset, 0.75, notes)

    # Flush unclosed notes at file end
    endT = max(tSec, 0.1)
    for (_ch, pitch), item in active.items():
        _closeSeedNote(item, pitch, endT, minDurationSec, preset, 0.70, notes)

    notes.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return notes


def fuseSeedMidi(
    graph: CandidateNoteGraph,
    seedNotes: list[NoteEvent],
    onsetTolSec: float = 0.10,
) -> CandidateNoteGraph:
    """
    Fuse external `--seed-midi` events with NMF proposals:
    - Matching pitch & onset boosts confidence and marks source='fused'.
    - Unmatched seed notes are merged in so quiet inner voices are preserved.
    """
    if not seedNotes:
        return graph

    fusedNotes = [n.model_copy() for n in graph.notes]
    for sn in seedNotes:
        matched = False
        for nmfN in fusedNotes:
            if (
                nmfN.midiPitch == sn.midiPitch
                and nmfN.instrumentId == sn.instrumentId
                and abs(nmfN.onsetSec - sn.onsetSec) <= onsetTolSec
            ):
                nmfN.confidence = round(min(1.0, max(nmfN.confidence, sn.confidence) + 0.15), 4)
                nmfN.source = "fused"
                matched = True
                break
        if not matched:
            fusedNotes.append(sn.model_copy())

    fusedNotes = assignDuplicateTailVoices(fusedNotes)
    counts: dict[str, int] = dict(graph.notesPerInstrument)
    for k in counts:
        counts[k] = 0
    for n in fusedNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1

    return graph.model_copy(
        update={
            "notes": fusedNotes,
            "notesPerInstrument": counts,
        }
    )
