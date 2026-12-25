from __future__ import annotations

from collections.abc import Iterable
import math
import re
from typing import TYPE_CHECKING

from engine.Schema import NoteEvent

if TYPE_CHECKING:
    from engine.calibration.DeTailStore import DeTailStore

_LH_TOKEN_RE = re.compile(r"[^a-z0-9]+")


def _clusterChordOnsets(
    instNotes: list[NoteEvent],
    chordWindowSec: float,
) -> list[list[NoteEvent]]:
    """Group simultaneous or near-simultaneous onsets into chord clusters."""
    if not instNotes:
        return []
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


def _partitionCluster(cluster: list[NoteEvent], primaryIdx: set[int]) -> tuple[list[NoteEvent], list[NoteEvent]]:
    primary: list[NoteEvent] = []
    secondary: list[NoteEvent] = []
    for i, note in enumerate(cluster):
        (primary if i in primaryIdx else secondary).append(note)
    return primary, secondary


def _collectContiguousSustainedIndices(
    cluster: list[NoteEvent],
    orderedIndices: Iterable[int],
    refDur: float,
) -> set[int]:
    """Collect a contiguous prefix of indices whose duration exceeds `refDur` by >= 0.50s and >= 2.5x."""
    selected: set[int] = set()
    for i in orderedIndices:
        dur = float(cluster[i].durationSec)
        if (dur - refDur) >= 0.50 and dur >= 2.5 * refDur:
            selected.add(i)
        else:
            break
    return selected


def _splitClusterPedalNotes(
    cluster: list[NoteEvent],
) -> tuple[list[NoteEvent], list[NoteEvent]] | None:
    """
    Detect a simultaneous/rolled cluster mixing two distinct duration tiers:
      - Sustained lower pedal (>= 0.50s longer AND >= 2.5x duration) under shorter upper melody, OR
      - Sustained upper soprano melody (>= 0.50s longer AND >= 2.5x duration) over shorter accompaniment.
    Both branches scan contiguously from their respective pitch extremes so Voice 1 never drops below Voice 2.
    Returns `(upperNotes, lowerNotes)` when split, else `None`.
    """
    if len(cluster) < 2:
        return None
    byPitchDesc = sorted(range(len(cluster)), key=lambda i: (-cluster[i].midiPitch, cluster[i].onsetSec))
    topDur = max(0.02, float(cluster[byPitchDesc[0]].durationSec))

    # Case A: sustained lower pedal beneath shorter upper melody (contiguous from lowest pitch upward)
    pedalIdxSet = _collectContiguousSustainedIndices(cluster, reversed(byPitchDesc[1:]), topDur)
    if pedalIdxSet:
        pedalNotes, upperNotes = _partitionCluster(cluster, pedalIdxSet)
        return upperNotes, pedalNotes

    # Case B: sustained upper soprano melody above shorter lower accompaniment (contiguous from top downward)
    botMinDur = min(max(0.02, float(cluster[i].durationSec)) for i in byPitchDesc[1:])
    if (topDur - botMinDur) >= 0.50 and topDur >= 2.5 * botMinDur:
        upperIdxSet = _collectContiguousSustainedIndices(cluster, byPitchDesc, botMinDur)
        if upperIdxSet and len(upperIdxSet) < len(cluster):
            return _partitionCluster(cluster, upperIdxSet)

    return None


def _isTrueCounterpointEntry(
    cOnset: float,
    cMaxPitch: int,
    v1Onset: float,
    v1Offset: float,
    v1MinPitch: int,
) -> bool:
    """
    Return True when Voice 1 holds a genuinely long sustained note (>= 0.65s total
    with >= 0.38s remaining after this entry) while an independent inner/bass voice moves.
    Preserves Bach suspensions (allowing Voice 2 to sustain past v1Offset) and 2nd-step voice leading.
    """
    v1Remaining = v1Offset - cOnset
    v1Total = v1Offset - v1Onset
    return (
        v1Remaining >= 0.38
        and v1Total >= 0.65
        and (cOnset - v1Onset) >= 0.12
        and cMaxPitch < v1MinPitch
    )


def _isLeftHandStaff(instrumentId: str) -> bool:
    tokens = [t for t in _LH_TOKEN_RE.split(instrumentId.strip().lower()) if t]
    if not tokens:
        return False
    if any(t == "lh" or t == "left" or (t.startswith("lh") and t[2:].isdigit()) for t in tokens):
        return True
    return "organ" in tokens and "pedal" in tokens


def _resolveEffectiveChordWindow(chordWindowSec: float, tempoBpm: float | None = None) -> float:
    if not math.isfinite(chordWindowSec) or chordWindowSec < 0.0:
        raise ValueError(f"chordWindowSec must be finite and >= 0, got {chordWindowSec}")
    if tempoBpm is None:
        return float(chordWindowSec)
    if not math.isfinite(tempoBpm) or tempoBpm <= 0.0:
        raise ValueError(f"tempoBpm must be finite and > 0, got {tempoBpm}")
    thirtySecondSec = (60.0 / float(tempoBpm)) / 8.0
    return min(float(chordWindowSec), 0.5 * thirtySecondSec)


def _pianoLhPedalHasMovingUpperVoice(
    clusters: list[list[NoteEvent]],
    cIdx: int,
    pedalNotes: list[NoteEvent],
    tempoBpm: float | None = None,
) -> bool:
    """Split a left-hand pedal into Voice 2 when it holds under >= 2 moving upper attacks (Waltz 3/4 & 4/4)."""
    spb = (60.0 / float(tempoBpm)) if tempoBpm is not None else None
    minPedDur = 1.20 if spb is None else max(1.20, 2.5 * spb)
    pedOnset, pedEnd, _, pedTopPitch = _clusterBounds(pedalNotes)
    if (pedEnd - pedOnset) < minPedDur:
        return False
    maxFirstGap = 0.90 if spb is None else 1.6 * spb
    wideUpper = 0
    for nxt in clusters[cIdx + 1 :]:
        nxtOn, _, nxtMinP, _ = _clusterBounds(nxt)
        if nxtOn >= pedEnd - 0.12:
            break
        if nxtOn <= pedOnset + 0.08 or nxtMinP < pedTopPitch + 12:
            continue
        if wideUpper == 0 and (nxtOn - pedOnset) > maxFirstGap:
            return False
        wideUpper += 1
        if wideUpper >= 2:
            return True
    return False


def _pianoLhUpperHasMovingLowerVoice(
    clusters: list[list[NoteEvent]],
    cIdx: int,
    upperNotes: list[NoteEvent],
    tempoBpm: float | None = None,
) -> bool:
    """Split a left-hand upper held note only when >= 2 independent lower attacks move beneath it."""
    minHeldDur = 0.90 if tempoBpm is None else min(0.90, 1.8 * (60.0 / float(tempoBpm)))
    maxUpperDur = max(float(n.durationSec) for n in upperNotes)
    if maxUpperDur < minHeldDur:
        return False
    upOnset = min(float(n.onsetSec) for n in upperNotes)
    upEnd = max(float(n.offsetSec) for n in upperNotes)
    upBotPitch = min(int(n.midiPitch) for n in upperNotes)
    movingLower = 0
    for nxt in clusters[cIdx + 1 :]:
        nxtOn = float(nxt[0].onsetSec)
        if nxtOn >= upEnd - 0.12:
            break
        if nxtOn > upOnset + 0.08 and max(int(n.midiPitch) for n in nxt) < upBotPitch - 2:
            movingLower += 1
            if movingLower >= 2:
                return True
    return False


def _appendClusterVoice(assigned: list[NoteEvent], notes: list[NoteEvent], voice: int) -> None:
    for n in notes:
        assigned.append(n.model_copy(update={"voice": voice}))


def _updateV1State(
    cOnset: float,
    cOffset: float,
    cMinPitch: int,
    v1Onset: float,
    v1Offset: float,
    v1MinPitch: int,
) -> tuple[float, float, int]:
    """Update Voice 1 envelope without letting a shorter overlapping note clobber a held v1Offset."""
    safeEnd = max(cOnset + 0.03, cOffset)
    if cOnset >= v1Offset - 0.02:
        return cOnset, safeEnd, cMinPitch
    if safeEnd >= v1Offset:
        return cOnset, safeEnd, cMinPitch
    return v1Onset, v1Offset, v1MinPitch


def _clusterBounds(notes: list[NoteEvent]) -> tuple[float, float, int, int]:
    """Return (meanOnset, maxOffset >= meanOnset+0.03, minPitch, maxPitch) for a non-empty note group."""
    onSum = 0.0
    maxOff = -1e18
    minP = 128
    maxP = -1
    for n in notes:
        onSum += float(n.onsetSec)
        if float(n.offsetSec) > maxOff:
            maxOff = float(n.offsetSec)
        if n.midiPitch < minP:
            minP = n.midiPitch
        if n.midiPitch > maxP:
            maxP = n.midiPitch
    meanOn = onSum / float(len(notes))
    return meanOn, max(meanOn + 0.03, maxOff), minP, maxP


def _validateTimingParams(chordWindowSec: float, overlapToleranceSec: float) -> None:
    if not math.isfinite(chordWindowSec) or chordWindowSec < 0.0:
        raise ValueError(f"chordWindowSec must be finite and >= 0, got {chordWindowSec}")
    if not math.isfinite(overlapToleranceSec) or overlapToleranceSec < 0.0:
        raise ValueError(f"overlapToleranceSec must be finite and >= 0, got {overlapToleranceSec}")


def _canSplitCluster(
    clusters: list[list[NoteEvent]],
    cIdx: int,
    pedalSplit: tuple[list[NoteEvent], list[NoteEvent]] | None,
    instrumentId: str,
    v2Offset: float,
    overlapToleranceSec: float,
    tempoBpm: float | None = None,
) -> tuple[list[NoteEvent], list[NoteEvent]] | None:
    if pedalSplit is None:
        return None
    upperCand, lowerCand = pedalSplit
    maxLowerDur = max(float(n.durationSec) for n in lowerCand)
    maxUpperDur = max(float(n.durationSec) for n in upperCand)
    if _isLeftHandStaff(instrumentId):
        if maxLowerDur > maxUpperDur and not _pianoLhPedalHasMovingUpperVoice(clusters, cIdx, lowerCand, tempoBpm):
            return None
        if maxUpperDur > maxLowerDur and not _pianoLhUpperHasMovingLowerVoice(clusters, cIdx, upperCand, tempoBpm):
            return None
    elif maxUpperDur > maxLowerDur and not _pianoLhUpperHasMovingLowerVoice(clusters, cIdx, upperCand, tempoBpm):
        minLowerDur = min(float(n.durationSec) for n in lowerCand)
        if (maxUpperDur - minLowerDur) < 0.90 or maxUpperDur < 3.0 * max(0.03, minLowerDur):
            return None
    lowerOn, _, _, _ = _clusterBounds(lowerCand)
    if lowerOn < v2Offset - overlapToleranceSec:
        return None
    return upperCand, lowerCand


def _partitionAdvisoryNotes(instNotes: list[NoteEvent]) -> tuple[list[NoteEvent], list[NoteEvent]]:
    blackNotes: list[NoteEvent] = []
    redNotes: list[NoteEvent] = []
    for n in instNotes:
        if n.isAdvisoryRedNote:
            redNotes.append(n.model_copy())
        else:
            if not (math.isfinite(n.onsetSec) and math.isfinite(n.offsetSec)):
                raise ValueError("NoteEvent onsetSec/offsetSec must be finite for voice allocation")
            blackNotes.append(n)
    return blackNotes, redNotes


def _assignValidatedInstrumentVoices(
    instNotes: list[NoteEvent],
    effChordWindow: float,
    instrumentId: str,
    overlapToleranceSec: float,
    tempoBpm: float | None,
) -> list[NoteEvent]:
    """Core single-instrument voice allocator assuming timing params are pre-validated."""
    if not instNotes:
        return []

    blackNotes, redNotes = _partitionAdvisoryNotes(instNotes)
    if not blackNotes:
        return redNotes

    sortedNotes = sorted(blackNotes, key=lambda x: (x.onsetSec, -x.midiPitch))
    clusters = _clusterChordOnsets(sortedNotes, effChordWindow)
    isLhStaff = _isLeftHandStaff(instrumentId)

    assigned: list[NoteEvent] = []
    v1Onset, v1Offset, v1MinPitch = -10.0, -10.0, 128
    v2Offset = -10.0
    v2OpenedForV1 = False

    for cIdx, cluster in enumerate(clusters):
        splitPair = _canSplitCluster(
            clusters, cIdx, _splitClusterPedalNotes(cluster), instrumentId, v2Offset, overlapToleranceSec, tempoBpm
        )
        if splitPair is not None:
            upperNotes, lowerNotes = splitPair
            _appendClusterVoice(assigned, upperNotes, 1)
            _appendClusterVoice(assigned, lowerNotes, 2)
            uOn, uOff, uMinP, _ = _clusterBounds(upperNotes)
            _, lOff, _, _ = _clusterBounds(lowerNotes)
            v1Onset, v1Offset, v1MinPitch = _updateV1State(uOn, uOff, uMinP, v1Onset, v1Offset, v1MinPitch)
            v2Offset = max(v2Offset, lOff)
            v2OpenedForV1 = True
            continue

        cOnset, cOffset, cMinPitch, cMaxPitch = _clusterBounds(cluster)
        v2Free = cOnset >= v2Offset - overlapToleranceSec
        isHeldBassPedal = v2Free and isLhStaff and _pianoLhPedalHasMovingUpperVoice(clusters, cIdx, cluster, tempoBpm)
        allowCounterpoint = (not isLhStaff) or v2OpenedForV1
        isCounterpoint = v2Free and allowCounterpoint and _isTrueCounterpointEntry(
            cOnset, cMaxPitch, v1Onset, v1Offset, v1MinPitch
        )
        targetVoice = 2 if (isHeldBassPedal or isCounterpoint) else 1
        _appendClusterVoice(assigned, cluster, targetVoice)

        if targetVoice == 2:
            v2Offset = max(v2Offset, cOffset)
        else:
            prevV1On = v1Onset
            v1Onset, v1Offset, v1MinPitch = _updateV1State(
                cOnset, cOffset, cMinPitch, v1Onset, v1Offset, v1MinPitch
            )
            if v1Onset != prevV1On:
                v2OpenedForV1 = False

    assigned.extend(redNotes)
    return assigned


def _assignInstrumentVoices(
    instNotes: list[NoteEvent],
    chordWindowSec: float,
    instrumentId: str = "",
    overlapToleranceSec: float = 0.04,
    tempoBpm: float | None = None,
) -> list[NoteEvent]:
    """Assign Voice 1 / Voice 2 across sorted clusters of a single instrument without in-place mutation."""
    _validateTimingParams(chordWindowSec, overlapToleranceSec)
    effChordWindow = _resolveEffectiveChordWindow(chordWindowSec, tempoBpm)
    return _assignValidatedInstrumentVoices(instNotes, effChordWindow, instrumentId, overlapToleranceSec, tempoBpm)


def assignDuplicateTailVoices(
    notes: list[NoteEvent],
    store: DeTailStore | None = None,
    presetName: str | None = None,
    overlapToleranceSec: float = 0.04,
    chordWindowSec: float = 0.045,
    tempoBpm: float | None = None,
) -> list[NoteEvent]:
    """
    Tempo-aware, chord-preserving Voice 1 / Voice 2 splitter returning notes in chronological order:
      - Simultaneous/near-simultaneous notes (within tempo-capped `chordWindowSec`) stay in Voice 1
        unless distinct sustained/short voice tiers are present (duration diff >= 0.50s and >= 2.5x).
      - Voice 2 is spawned for independent contrapuntal lines (V1 total >= 0.65s, remaining >= 0.38s)
        or sustained bass pedals under >= 2 moving upper chords (Waltz 3/4 & 4/4) when Voice 2 is free
        within `overlapToleranceSec`.
      - `store` and `presetName` are retained for backward-compatible caller signatures; allocation
        operates purely symbolically on note timings, pitches, and optional `tempoBpm`.
    """
    _validateTimingParams(chordWindowSec, overlapToleranceSec)
    effChordWindow = _resolveEffectiveChordWindow(chordWindowSec, tempoBpm)
    if not notes:
        return []

    byInst: dict[str, list[NoteEvent]] = {}
    for n in notes:
        byInst.setdefault(n.instrumentId, []).append(n)

    assigned: list[NoteEvent] = []
    for instId, instNotes in byInst.items():
        assigned.extend(
            _assignValidatedInstrumentVoices(
                instNotes,
                effChordWindow,
                instrumentId=instId,
                overlapToleranceSec=overlapToleranceSec,
                tempoBpm=tempoBpm,
            )
        )

    assigned.sort(key=lambda x: (x.onsetSec, x.instrumentId, x.voice, -x.midiPitch))
    return assigned
