from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from engine.Schema import NoteEvent

if TYPE_CHECKING:
    from engine.calibration.DeTailStore import DeTailStore


def _clusterChordOnsets(
    instNotes: list[NoteEvent],
    chordWindowSec: float,
) -> list[list[NoteEvent]]:
    """Group simultaneous or near-simultaneous onsets into chord clusters."""
    clusters: list[list[NoteEvent]] = []
    curC: list[NoteEvent] = [instNotes[0]]
    curT0 = instNotes[0].onsetSec
    for n in instNotes[1:]:
        if n.onsetSec - curT0 <= chordWindowSec:
            curC.append(n)
        else:
            clusters.append(curC)
            curC = [n]
            curT0 = n.onsetSec
    clusters.append(curC)
    return clusters


def _splitClusterPedalNotes(
    cluster: list[NoteEvent],
) -> tuple[list[NoteEvent], list[NoteEvent]] | None:
    """
    Detect a simultaneous cluster mixing a sustained lower pedal
    (>= 0.50s longer AND >= 2.5x duration) with a short upper melody note.
    Returns `(upper_notes, pedal_notes)` when detected, else `None`.
    """
    if len(cluster) < 2:
        return None
    topDur = max(0.02, cluster[0].durationSec)
    pedalNotes = [
        n for n in cluster[1:]
        if (n.durationSec - topDur) >= 0.50 and n.durationSec >= 2.5 * topDur
    ]
    if not pedalNotes:
        return None
    pedalIds = {id(x) for x in pedalNotes}
    upperNotes = [n for n in cluster if id(n) not in pedalIds]
    return upperNotes, pedalNotes


def _isTrueCounterpointEntry(
    cOnset: float,
    cOffset: float,
    cMaxPitch: int,
    v1Onset: float,
    v1Offset: float,
    v1MinPitch: int,
) -> bool:
    """
    Return True when Voice 1 holds a genuinely long sustained note (>= 0.65s total
    with >= 0.38s remaining after this entry) while an independent inner/bass voice moves.
    """
    v1Remaining = v1Offset - cOnset
    v1Total = v1Offset - v1Onset
    cDur = max(0.03, cOffset - cOnset)
    return (
        v1Remaining >= 0.38
        and v1Total >= 0.65
        and (cOnset - v1Onset) >= 0.12
        and cMaxPitch < v1MinPitch - 2
        and (cOnset + cDur) <= v1Offset + 0.10
    )


def _pianoLhPedalHasMovingUpperVoice(
    clusters: list[list[NoteEvent]],
    cIdx: int,
    pedalNotes: list[NoteEvent],
) -> bool:
    """Only split a piano_lh pedal into Voice 2 if it genuinely holds >= 1.2s under >= 4 moving upper attacks."""
    maxPedDur = max(float(n.durationSec) for n in pedalNotes)
    if maxPedDur < 1.20:
        return False
    pedOnset = min(float(n.onsetSec) for n in pedalNotes)
    pedEnd = max(float(n.offsetSec) for n in pedalNotes)
    pedTopPitch = max(int(n.midiPitch) for n in pedalNotes)
    movingUpper = 0
    for nxt in clusters[cIdx + 1 :]:
        nxtOn = float(nxt[0].onsetSec)
        if nxtOn >= pedEnd - 0.12:
            break
        if nxtOn > pedOnset + 0.08 and min(int(n.midiPitch) for n in nxt) > pedTopPitch + 2:
            movingUpper += 1
            if movingUpper >= 4:
                return True
    return False


def _appendClusterVoice(assigned: list[NoteEvent], notes: list[NoteEvent], voice: int) -> None:
    for n in notes:
        n.voice = voice
        assigned.append(n)


def _assignInstrumentVoices(
    instNotes: list[NoteEvent],
    chordWindowSec: float,
    instrumentId: str = "",
) -> list[NoteEvent]:
    """Assign Voice 1 / Voice 2 across sorted clusters of a single instrument."""
    instNotes.sort(key=lambda x: (round(x.onsetSec, 4), -x.midiPitch))
    clusters = _clusterChordOnsets(instNotes, chordWindowSec)

    assigned: list[NoteEvent] = []
    v1Onset = -10.0
    v1Offset = -10.0
    v1MinPitch = 128

    for cIdx, cluster in enumerate(clusters):
        pedalSplit = _splitClusterPedalNotes(cluster)
        if pedalSplit is not None and instrumentId == "piano_lh":
            if not _pianoLhPedalHasMovingUpperVoice(clusters, cIdx, pedalSplit[1]):
                pedalSplit = None
        if pedalSplit is not None:
            upperNotes, pedalNotes = pedalSplit
            _appendClusterVoice(assigned, upperNotes, 1)
            _appendClusterVoice(assigned, pedalNotes, 2)
            v1Onset = float(np.mean([n.onsetSec for n in upperNotes]))
            v1Offset = float(np.median([n.offsetSec for n in upperNotes]))
            v1MinPitch = min(n.midiPitch for n in upperNotes)
            continue

        cOnset = float(np.mean([n.onsetSec for n in cluster]))
        cOffset = float(np.median([n.offsetSec for n in cluster]))
        cMaxPitch = max(n.midiPitch for n in cluster)
        cMinPitch = min(n.midiPitch for n in cluster)

        isCounterpoint = _isTrueCounterpointEntry(
            cOnset, cOffset, cMaxPitch, v1Onset, v1Offset, v1MinPitch
        )
        targetVoice = 2 if isCounterpoint else 1
        _appendClusterVoice(assigned, cluster, targetVoice)

        if targetVoice == 1:
            v1Onset = cOnset
            v1Offset = max(cOnset + 0.03, cOffset)
            v1MinPitch = cMinPitch

    return assigned


def assignDuplicateTailVoices(
    notes: list[NoteEvent],
    store: DeTailStore | None = None,
    presetName: str | None = None,
    overlapToleranceSec: float = 0.04,
    chordWindowSec: float = 0.045,
) -> list[NoteEvent]:
    """
    Chord-preserving Voice 1 / Voice 2 splitter:
      - Simultaneous or near-simultaneous notes on the same staff (within `chord_window_sec`)
        STAY TOGETHER in Voice 1 so MusicXML emits crisp `<chord/>` stacks instead of
        breaking every chord into colliding Voice 1/Voice 2 rest clutter!
      - Voice 2 is ONLY spawned when a genuinely independent contrapuntal line enters
        strictly mid-sustain of a much longer held Voice 1 note (remaining sustain >= 0.35s
        and different duration class), preventing legato-overlap false voice splits.
    """
    if not notes:
        return []

    byInst: dict[str, list[NoteEvent]] = {}
    for n in notes:
        byInst.setdefault(n.instrumentId, []).append(n.model_copy())

    assigned: list[NoteEvent] = []
    for instId, instNotes in byInst.items():
        assigned.extend(_assignInstrumentVoices(instNotes, chordWindowSec, instrumentId=instId))

    assigned.sort(key=lambda x: (x.instrumentId, x.voice, x.onsetSec, -x.midiPitch))
    return assigned
