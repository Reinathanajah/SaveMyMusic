from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from engine.calibration.DeTailStore import assignDuplicateTailVoices
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, InstrumentSpec, NoteEvent
from engine.spectral.PianoHandSplitter import _velocityToInitialDynamic

_DEFAULT_TEMPO_US = 500_000
_MAX_EOF_ZOMBIE_SEC = 4.0
_FAMILY_TIE_RANK: dict[str, int] = {
    "strings": 0,
    "keyboard": 1,
    "woodwinds": 2,
    "brass": 3,
    "percussion": 4,
}
_NoteItem = tuple[float, int, int | None]


@dataclass
class _TrackState:
    preset: InstrumentationPreset
    minDurationSec: float
    trackName: str
    channelPrograms: dict[int, int]
    notes: list[NoteEvent]
    active: dict[tuple[int, int], deque[_NoteItem]] = field(default_factory=dict)
    sustainDown: dict[int, bool] = field(default_factory=dict)
    sustained: dict[int, list[tuple[int, _NoteItem]]] = field(default_factory=dict)
    sostenutoDown: dict[int, bool] = field(default_factory=dict)
    sostenutoLatched: dict[int, set[int]] = field(default_factory=dict)
    sostenutoHeld: dict[int, list[tuple[int, _NoteItem]]] = field(default_factory=dict)
    lastMusicalSec: float = 0.0


def _gmProgramToFamily(prog1Based: int) -> str | None:
    if (1 <= prog1Based <= 8) or (17 <= prog1Based <= 24):
        return "keyboard"
    if (9 <= prog1Based <= 16) or prog1Based == 48 or (113 <= prog1Based <= 120):
        return "percussion"
    if 25 <= prog1Based <= 52:
        return "strings"
    if 57 <= prog1Based <= 64:
        return "brass"
    if 65 <= prog1Based <= 80:
        return "woodwinds"
    return None


def _pianoHandFromTrackName(trackName: str) -> str | None:
    low = trackName.lower()
    if not low:
        return None
    tokens = set(low.replace("-", " ").replace("_", " ").split())
    isLeft = bool(tokens & {"left", "lh"}) or "left hand" in low
    isRight = bool(tokens & {"right", "rh"}) or "right hand" in low
    if isLeft and not isRight:
        return "piano_lh"
    if isRight and not isLeft:
        return "piano_rh"
    return None


def _pickByPitch(pool: list[InstrumentSpec], midiPitch: int, trackName: str = "") -> str:
    ids = {i.id for i in pool}
    if ids == {"piano_rh", "piano_lh"}:
        hint = _pianoHandFromTrackName(trackName)
        return hint if hint is not None else ("piano_rh" if midiPitch >= 60 else "piano_lh")
    inRange = [i for i in pool if i.midiMin <= midiPitch <= i.midiMax]
    candidates = inRange if inRange else pool
    return min(
        candidates,
        key=lambda i: (
            abs(midiPitch - 0.5 * (i.midiMin + i.midiMax)),
            0 if (i.clefSign == "G" and midiPitch >= 60) or (i.clefSign == "F" and midiPitch < 60) else 1,
            _FAMILY_TIE_RANK.get(i.family, 5),
        ),
    ).id


def _mapProgramToInstrument(
    midiProgram1based: int | None,
    midiPitch: int,
    preset: InstrumentationPreset,
    trackName: str = "",
) -> str:
    if midiProgram1based is not None:
        sameProg = [
            i for i in preset.instruments
            if i.midiProgram == midiProgram1based and i.midiMin <= midiPitch <= i.midiMax
        ]
        if sameProg:
            return sameProg[0].id if len(sameProg) == 1 else _pickByPitch(sameProg, midiPitch, trackName)
        family = _gmProgramToFamily(midiProgram1based)
        if family is not None:
            sameFam = [
                i for i in preset.instruments if i.family == family and i.midiMin <= midiPitch <= i.midiMax
            ]
            if sameFam:
                return _pickByPitch(sameFam, midiPitch, trackName)
    return _pickByPitch(preset.instruments, midiPitch, trackName)


def _closeSeedNote(
    item: _NoteItem,
    pitch: int,
    endT: float,
    minDurationSec: float,
    preset: InstrumentationPreset,
    confidence: float,
    notes: list[NoteEvent],
    trackName: str = "",
) -> None:
    startT, vel, prog = item
    if not (21 <= pitch <= 108) or not (math.isfinite(startT) and math.isfinite(endT)):
        return
    startC = max(0.0, float(startT))
    rawDur = float(endT) - startC
    if rawDur < minDurationSec:
        return
    onR, offR = round(startC, 4), round(float(endT), 4)
    if offR <= onR or (offR - onR) + 1e-9 < minDurationSec:
        return
    clampedVel = max(1, min(127, int(vel)))
    notes.append(
        NoteEvent(
            instrumentId=_mapProgramToInstrument(prog, pitch, preset, trackName=trackName),
            midiPitch=pitch,
            onsetSec=onR,
            offsetSec=offR,
            velocity=clampedVel,
            rawVelocity=clampedVel,
            rawDurationSec=max(1e-6, round(rawDur, 6)),
            confidence=confidence,
            voice=1,
            dynamic=_velocityToInitialDynamic(clampedVel),
            source="midi_seed",
        )
    )


def _buildTempoMap(mid: Any) -> tuple[list[int], list[tuple[int, float, int]]]:
    events: list[tuple[int, int, int]] = []
    order = 0
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += int(msg.time)
            if msg.type == "set_tempo":
                events.append((tick, order, max(1, int(msg.tempo))))
                order += 1
    events.sort(key=lambda e: (e[0], e[1]))
    dedup: list[tuple[int, int]] = []
    for tick, _ord, tempoUs in events:
        if dedup and dedup[-1][0] == tick:
            dedup[-1] = (tick, tempoUs)
        else:
            dedup.append((tick, tempoUs))
    if not dedup or dedup[0][0] > 0:
        dedup.insert(0, (0, _DEFAULT_TEMPO_US))
    tpb = int(mid.ticks_per_beat)
    segs: list[tuple[int, float, int]] = []
    prevTick, curSec, prevTempo = 0, 0.0, dedup[0][1]
    for tick, tempoUs in dedup:
        if tick > prevTick:
            curSec += (tick - prevTick) * (prevTempo / 1_000_000.0) / tpb
        segs.append((tick, curSec, tempoUs))
        prevTick, prevTempo = tick, tempoUs
    return [s[0] for s in segs], segs


def _ticksToSec(tick: int, segTicks: list[int], segs: list[tuple[int, float, int]], tpb: int) -> float:
    idx = max(0, bisect_right(segTicks, tick) - 1)
    segTick, segSec, tempoUs = segs[idx]
    return segSec + (tick - segTick) * (tempoUs / 1_000_000.0) / tpb


def _scanTrackHeader(track: Any) -> tuple[str, dict[int, int]]:
    names: list[str] = []
    tick0Progs: dict[int, int] = {}
    tick = 0
    for msg in track:
        tick += int(msg.time)
        if msg.type in ("track_name", "instrument_name"):
            nm = str(getattr(msg, "name", "") or "").strip()
            if nm and nm not in names:
                names.append(nm)
        elif tick == 0 and msg.type == "program_change":
            tick0Progs[int(msg.channel)] = int(msg.program) + 1
    return " ".join(names), tick0Progs


def _flushHeld(st: _TrackState, ch: int, tSec: float, heldMap: dict[int, list[tuple[int, _NoteItem]]]) -> None:
    for pitch, item in heldMap.pop(ch, ()):
        _closeSeedNote(item, pitch, tSec, st.minDurationSec, st.preset, 0.75, st.notes, st.trackName)


def _handleAllNotesOff(st: _TrackState, ch: int, tSec: float) -> None:
    for key in [k for k in st.active if k[0] == ch]:
        q = st.active.pop(key)
        while q:
            _closeSeedNote(q.popleft(), key[1], tSec, st.minDurationSec, st.preset, 0.75, st.notes, st.trackName)
    _flushHeld(st, ch, tSec, st.sustained)
    _flushHeld(st, ch, tSec, st.sostenutoHeld)


def _handleControlChange(st: _TrackState, ch: int, cc: int, val: int, tSec: float) -> None:
    if cc == 64:
        wasDown, nowDown = st.sustainDown.get(ch, False), val >= 64
        st.sustainDown[ch] = nowDown
        if wasDown and not nowDown:
            _flushHeld(st, ch, tSec, st.sustained)
    elif cc == 66:
        wasDown, nowDown = st.sostenutoDown.get(ch, False), val >= 64
        st.sostenutoDown[ch] = nowDown
        if nowDown and not wasDown:
            st.sostenutoLatched[ch] = {p for (c, p), q in st.active.items() if c == ch and q}
        elif wasDown and not nowDown:
            st.sostenutoLatched.pop(ch, None)
            _flushHeld(st, ch, tSec, st.sostenutoHeld)
    elif cc in (120, 123):
        _handleAllNotesOff(st, ch, tSec)


def _handleNoteOn(st: _TrackState, ch: int, pitch: int, vel: int, tSec: float) -> None:
    held = st.sustained.get(ch)
    if held:
        keep: list[tuple[int, _NoteItem]] = []
        for p, item in held:
            if p == pitch:
                _closeSeedNote(item, p, tSec, st.minDurationSec, st.preset, 0.75, st.notes, st.trackName)
            else:
                keep.append((p, item))
        st.sustained[ch] = keep
    prog = 48 if ch == 9 else st.channelPrograms.get(ch, 1)
    st.active.setdefault((ch, pitch), deque()).append((tSec, vel, prog))


def _handleNoteOff(st: _TrackState, ch: int, pitch: int, tSec: float) -> None:
    q = st.active.get((ch, pitch))
    if not q:
        return
    item = q.popleft()
    if st.sustainDown.get(ch, False):
        st.sustained.setdefault(ch, []).append((pitch, item))
    elif st.sostenutoDown.get(ch, False) and pitch in st.sostenutoLatched.get(ch, ()):
        st.sostenutoHeld.setdefault(ch, []).append((pitch, item))
    else:
        _closeSeedNote(item, pitch, tSec, st.minDurationSec, st.preset, 0.75, st.notes, st.trackName)


def _flushTrackEof(st: _TrackState) -> None:
    for (_ch, pitch), q in st.active.items():
        while q:
            item = q.popleft()
            capEnd = min(st.lastMusicalSec, item[0] + _MAX_EOF_ZOMBIE_SEC)
            _closeSeedNote(item, pitch, capEnd, st.minDurationSec, st.preset, 0.70, st.notes, st.trackName)
    for heldMap in (st.sustained, st.sostenutoHeld):
        for held in heldMap.values():
            for pitch, item in held:
                capEnd = min(st.lastMusicalSec, item[0] + _MAX_EOF_ZOMBIE_SEC)
                _closeSeedNote(item, pitch, capEnd, st.minDurationSec, st.preset, 0.70, st.notes, st.trackName)


def _parseTrackNotes(
    track: Any,
    segTicks: list[int],
    segs: list[tuple[int, float, int]],
    ticksPerBeat: int,
    preset: InstrumentationPreset,
    minDurationSec: float,
    hasPercussion: bool,
    notes: list[NoteEvent],
) -> None:
    trackName, channelPrograms = _scanTrackHeader(track)
    st = _TrackState(preset, minDurationSec, trackName, channelPrograms, notes)
    tick = 0
    for msg in track:
        tick += int(msg.time)
        ch = getattr(msg, "channel", None)
        if ch is None or (ch == 9 and not hasPercussion):
            continue
        tSec = _ticksToSec(tick, segTicks, segs, ticksPerBeat)
        if msg.type == "program_change":
            st.channelPrograms[ch] = int(msg.program) + 1
        elif msg.type == "control_change":
            st.lastMusicalSec = max(st.lastMusicalSec, tSec)
            _handleControlChange(st, ch, int(msg.control), int(msg.value), tSec)
        elif msg.type == "note_on" and msg.velocity > 0:
            st.lastMusicalSec = max(st.lastMusicalSec, tSec)
            _handleNoteOn(st, ch, int(msg.note), int(msg.velocity), tSec)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            st.lastMusicalSec = max(st.lastMusicalSec, tSec)
            _handleNoteOff(st, ch, int(msg.note), tSec)
    _flushTrackEof(st)


def loadSeedMidi(
    midiPath: str | Path,
    preset: InstrumentationPreset,
    minDurationSec: float = 0.04,
) -> list[NoteEvent]:
    """Load an external AMT MIDI file (`--seed-midi`) into typed NoteEvents mapped to `preset`."""
    path = Path(midiPath)
    if not path.is_file():
        raise FileNotFoundError(f"Seed MIDI not found: {path}")

    import mido

    mid = mido.MidiFile(str(path), clip=True)
    if mid.type == 2:
        raise ValueError(f"Unsupported SMF Type 2 (asynchronous) MIDI file: {path}")
    if int(mid.ticks_per_beat) <= 0:
        raise ValueError(f"Unsupported SMPTE/non-positive ticks_per_beat ({mid.ticks_per_beat}): {path}")

    segTicks, segs = _buildTempoMap(mid)
    hasPercussion = any(i.family == "percussion" for i in preset.instruments)
    notes: list[NoteEvent] = []
    for track in mid.tracks:
        _parseTrackNotes(
            track, segTicks, segs, int(mid.ticks_per_beat), preset, minDurationSec, hasPercussion, notes
        )

    notes.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return notes


def _countPitchMatches(
    baseByPitch: dict[int, list[float]],
    seedNotes: list[NoteEvent],
    shiftSec: float,
    onsetTolSec: float,
) -> int:
    hits = 0
    for sn in seedNotes:
        onsets = baseByPitch.get(sn.midiPitch)
        if not onsets:
            continue
        t = sn.onsetSec + shiftSec
        pos = bisect_left(onsets, t - onsetTolSec)
        if pos < len(onsets) and abs(onsets[pos] - t) <= onsetTolSec:
            hits += 1
    return hits


def _estimateLeadInShift(
    graph: CandidateNoteGraph,
    seedNotes: list[NoteEvent],
    onsetTolSec: float,
) -> float:
    if graph.leadInSec <= onsetTolSec or min(sn.onsetSec for sn in seedNotes) >= 0.5 * graph.leadInSec:
        return 0.0
    if not graph.notes:
        return graph.leadInSec
    baseByPitch: dict[int, list[float]] = {}
    for n in graph.notes:
        baseByPitch.setdefault(n.midiPitch, []).append(n.onsetSec)
    for onsets in baseByPitch.values():
        onsets.sort()
    rawHits = _countPitchMatches(baseByPitch, seedNotes, 0.0, onsetTolSec)
    shiftedHits = _countPitchMatches(baseByPitch, seedNotes, graph.leadInSec, onsetTolSec)
    return graph.leadInSec if shiftedHits > rawHits else 0.0


def _searchBucketNearest(
    bucket: list[tuple[float, int]],
    targetOnset: float,
    onsetTolSec: float,
    matchedBase: set[int],
) -> int | None:
    pos = bisect_left(bucket, (targetOnset - onsetTolSec, -1))
    bestIdx: int | None = None
    bestDist = onsetTolSec + 1e-9
    while pos < len(bucket) and bucket[pos][0] <= targetOnset + onsetTolSec + 1e-9:
        candOnset, baseIdx = bucket[pos]
        pos += 1
        if baseIdx in matchedBase:
            continue
        dist = abs(candOnset - targetOnset)
        if dist <= onsetTolSec and dist < bestDist:
            bestDist = dist
            bestIdx = baseIdx
    return bestIdx


def _findBestBaseMatch(
    sn: NoteEvent,
    buckets: dict[tuple[str, int], list[tuple[float, int]]],
    matchedBase: set[int],
    onsetTolSec: float,
) -> int | None:
    primary = buckets.get((sn.instrumentId, sn.midiPitch))
    if primary:
        hit = _searchBucketNearest(primary, sn.onsetSec, onsetTolSec, matchedBase)
        if hit is not None:
            return hit
    if sn.instrumentId in ("piano_rh", "piano_lh"):
        otherHand = "piano_lh" if sn.instrumentId == "piano_rh" else "piano_rh"
        secondary = buckets.get((otherHand, sn.midiPitch))
        if secondary:
            return _searchBucketNearest(secondary, sn.onsetSec, onsetTolSec, matchedBase)
    return None


def fuseSeedMidi(
    graph: CandidateNoteGraph,
    seedNotes: list[NoteEvent],
    onsetTolSec: float = 0.10,
) -> CandidateNoteGraph:
    """
    Fuse external `--seed-midi` events with frontend proposals:
    - Strict 1-to-1 nearest-onset matching against original graph.notes (no self-matching).
    - Probabilistic noisy-OR confidence boost marks matched notes source='fused'.
    - Unmatched seed notes within [0, graph.durationSec] are merged to preserve inner voices.
    """
    if not seedNotes:
        return graph

    leadShift = _estimateLeadInShift(graph, seedNotes, onsetTolSec)
    baseNotes = [n.model_copy() for n in graph.notes]
    buckets: dict[tuple[str, int], list[tuple[float, int]]] = {}
    for idx, bn in enumerate(baseNotes):
        buckets.setdefault((bn.instrumentId, bn.midiPitch), []).append((bn.onsetSec, idx))
    for bucket in buckets.values():
        bucket.sort(key=lambda x: x[0])

    matchedBase: set[int] = set()
    unmatchedSeeds: list[NoteEvent] = []
    for sn in seedNotes:
        onS = round(max(0.0, sn.onsetSec + leadShift), 4)
        offS = round(min(sn.offsetSec + leadShift, graph.durationSec), 4)
        if onS >= graph.durationSec or offS <= onS:
            continue
        snAdj = sn.model_copy(
            update={"onsetSec": onS, "offsetSec": offS, "rawDurationSec": max(1e-6, round(offS - onS, 6))}
        )
        bestIdx = _findBestBaseMatch(snAdj, buckets, matchedBase, onsetTolSec)
        if bestIdx is not None:
            matchedBase.add(bestIdx)
            nmfN = baseNotes[bestIdx]
            # Probabilistic noisy-OR preserves distinction between weak vs strong base confidence
            boosted = round(min(1.0, 1.0 - (1.0 - nmfN.confidence) * (1.0 - snAdj.confidence)), 4)
            baseNotes[bestIdx] = nmfN.model_copy(
                update={
                    "confidence": boosted,
                    "source": "fused",
                    "isAdvisoryRedNote": False,
                    "advisoryReason": None,
                    "advisoryConfidence": None,
                }
            )
        else:
            unmatchedSeeds.append(snAdj)

    fusedNotes = assignDuplicateTailVoices(baseNotes + unmatchedSeeds, tempoBpm=graph.tempoBpm)
    fusedNotes.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))

    counts: dict[str, int] = {k: 0 for k in graph.notesPerInstrument}
    for n in fusedNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1

    return graph.model_copy(update={"notes": fusedNotes, "notesPerInstrument": counts})
