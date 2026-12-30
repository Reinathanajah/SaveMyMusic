from __future__ import annotations

import bisect
from collections.abc import Iterable, Sequence
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING

from engine.calibration.NeuralVoicePrior import (
    DEFAULT_VOICE_PRIOR_MODEL_PATH,
    computeNoteLocalSpbs,
    predictVoiceAllocationProbs,
    resolveNeuralCounterpointFlags,
    resolveNeuralSplitTier,
)
from engine.Schema import NoteEvent
from engine.structure.BarGridSSOT import buildCanonicalBarWindows, canonicalBarBoundsFromGraph

if TYPE_CHECKING:
    from engine.calibration.DeTailStore import DeTailStore

_LH_TOKEN_RE = re.compile(r"[^a-z0-9]+")


def _clusterChordOnsets(
    instNotes: list[NoteEvent],
    chordWindowSec: float,
) -> list[list[NoteEvent]]:
    """Group simultaneous or near-simultaneous onsets into chord clusters via `ChordClusterSSOT`."""
    from engine.conductor.ChordClusterSSOT import clusterNotesByOnset

    return clusterNotesByOnset(instNotes, windowSec=chordWindowSec)


def _partitionCluster(cluster: list[NoteEvent], primaryIdx: set[int]) -> tuple[list[NoteEvent], list[NoteEvent]]:
    primary: list[NoteEvent] = []
    secondary: list[NoteEvent] = []
    for i, note in enumerate(cluster):
        (primary if i in primaryIdx else secondary).append(note)
    return primary, secondary


def _collectContiguousSustainedIndices(
    cluster: list[NoteEvent], orderedIndices: Iterable[int], refDur: float, minDiff: float = 0.50, minRatio: float = 2.5,
) -> set[int]:
    """Collect a contiguous prefix of indices whose duration exceeds `refDur` by >= `minDiff` and >= `minRatio`x."""
    selected: set[int] = set()
    for i in orderedIndices:
        dur = float(cluster[i].durationSec)
        if (dur - refDur) >= minDiff and dur >= minRatio * refDur:
            selected.add(i)
        else:
            break
    return selected


def _clusterOrnamentIds(cluster: list[NoteEvent]) -> set[str]:
    return {str(n.ornamentId) for n in cluster if n.ornamentId}


def _splitClusterPedalNotes(
    cluster: list[NoteEvent], minDiff: float = 0.50, minRatio: float = 2.5,
) -> tuple[list[NoteEvent], list[NoteEvent]] | None:
    """Detect a simultaneous/rolled cluster mixing two distinct duration tiers without splitting shared ornaments."""
    if len(cluster) < 2:
        return None
    byPitchDesc = sorted(range(len(cluster)), key=lambda i: (-cluster[i].midiPitch, cluster[i].onsetSec))
    topDur = max(0.02, float(cluster[byPitchDesc[0]].durationSec))

    pedalIdxSet = _collectContiguousSustainedIndices(cluster, reversed(byPitchDesc[1:]), topDur, minDiff, minRatio)
    if pedalIdxSet:
        pedalNotes, upperNotes = _partitionCluster(cluster, pedalIdxSet)
        if not (_clusterOrnamentIds(upperNotes) & _clusterOrnamentIds(pedalNotes)):
            return upperNotes, pedalNotes
        return None

    botMinDur = min(max(0.02, float(cluster[i].durationSec)) for i in byPitchDesc[1:])
    if (topDur - botMinDur) >= minDiff and topDur >= minRatio * botMinDur:
        upperIdxSet = _collectContiguousSustainedIndices(cluster, byPitchDesc, botMinDur, minDiff, minRatio)
        if upperIdxSet and len(upperIdxSet) < len(cluster):
            upperNotes, lowerNotes = _partitionCluster(cluster, upperIdxSet)
            if not (_clusterOrnamentIds(upperNotes) & _clusterOrnamentIds(lowerNotes)):
                return upperNotes, lowerNotes
    return None


def _localSpbAt(tSec: float, beatTimesSec: Sequence[float] | None, tempoBpm: float | None) -> float | None:
    if beatTimesSec is not None and len(beatTimesSec) >= 2:
        hi = min(len(beatTimesSec) - 1, max(1, bisect.bisect_right(beatTimesSec, float(tSec))))
        dt = float(beatTimesSec[hi]) - float(beatTimesSec[hi - 1])
        if math.isfinite(dt) and dt > 0.05:
            return float(max(0.22, min(2.50, dt)))
    return (60.0 / float(tempoBpm)) if tempoBpm is not None else None


def _isTrueCounterpointEntry(
    cOnset: float, cMaxPitch: int, v1Onset: float, v1Offset: float, v1MinPitch: int, localSpb: float | None = None,
) -> bool:
    """Return True when Voice 1 holds a genuinely long sustained note while an independent inner/bass voice moves."""
    if localSpb is None:
        minRem, minTot, minLag = 0.38, 0.65, 0.12
    else:
        minRem, minTot, minLag = max(0.24, 0.68 * float(localSpb)), max(0.42, 1.15 * float(localSpb)), max(0.08, min(0.22, 0.22 * float(localSpb)))
    return (v1Offset - cOnset) >= minRem and (v1Offset - v1Onset) >= minTot and (cOnset - v1Onset) >= minLag and cMaxPitch < v1MinPitch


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
    minPedDur = 0.70 if spb is None else max(0.70, 1.75 * spb)
    pedOnset, pedEnd, _, pedTopPitch = _clusterBounds(pedalNotes)
    if (pedEnd - pedOnset) < minPedDur:
        return False
    maxFirstGap = 0.90 if spb is None else 1.6 * spb
    wideUpper = 0
    for nxt in clusters[cIdx + 1 :]:
        nxtOn, _, nxtMinP, _ = _clusterBounds(nxt)
        if nxtOn >= pedEnd - 0.12:
            break
        if nxtOn <= pedOnset + 0.08 or nxtMinP < pedTopPitch + 5:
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


def _updateV1State(cOnset: float, cOffset: float, cMinPitch: int, v1Onset: float, v1Offset: float, v1MinPitch: int) -> tuple[float, float, int]:
    """Update Voice 1 envelope without letting a shorter overlapping note clobber a held v1Offset."""
    safeEnd = max(cOnset + 0.03, cOffset)
    return (cOnset, safeEnd, cMinPitch) if (cOnset >= v1Offset - 0.02 or safeEnd >= v1Offset) else (v1Onset, v1Offset, v1MinPitch)


def _clusterBounds(notes: list[NoteEvent]) -> tuple[float, float, int, int]:
    """Return (meanOnset, maxOffset >= meanOnset+0.03, minPitch, maxPitch) for a non-empty note group."""
    meanOn = sum(float(n.onsetSec) for n in notes) / float(len(notes))
    return meanOn, max(meanOn + 0.03, max(float(n.offsetSec) for n in notes)), min(n.midiPitch for n in notes), max(n.midiPitch for n in notes)


def _validateTimingParams(chordWindowSec: float, overlapToleranceSec: float) -> None:
    if not math.isfinite(chordWindowSec) or chordWindowSec < 0.0:
        raise ValueError(f"chordWindowSec must be finite and >= 0, got {chordWindowSec}")
    if not math.isfinite(overlapToleranceSec) or overlapToleranceSec < 0.0:
        raise ValueError(f"overlapToleranceSec must be finite and >= 0, got {overlapToleranceSec}")


def _hasPitchRestrikeBeforeEnd(
    clusters: list[list[NoteEvent]], cIdx: int, heldNotes: list[NoteEvent],
) -> bool:
    heldPitches = {int(n.midiPitch) for n in heldNotes}
    heldEnd = max(float(n.offsetSec) for n in heldNotes)
    for nxt in clusters[cIdx + 1 :]:
        nxtOn = float(nxt[0].onsetSec)
        if nxtOn >= heldEnd + 0.04:
            break
        if any(int(n.midiPitch) in heldPitches for n in nxt):
            return True
    return False


def _rhPedalHasMovingUpperVoice(
    clusters: list[list[NoteEvent]], cIdx: int, lowerCand: list[NoteEvent],
) -> bool:
    if cIdx + 1 >= len(clusters):
        return True
    if _hasPitchRestrikeBeforeEnd(clusters, cIdx, lowerCand):
        return False
    pedOn, pedEnd, _, pedTop = _clusterBounds(lowerCand)
    for nxt in clusters[cIdx + 1 :]:
        nxtOn, _, nxtMinP, _ = _clusterBounds(nxt)
        if nxtOn >= pedEnd - 0.08:
            break
        if nxtOn > pedOn + 0.06 and nxtMinP > pedTop:
            return True
    return False


def _canSplitRhCluster(
    clusters: list[list[NoteEvent]], cIdx: int, upperCand: list[NoteEvent], lowerCand: list[NoteEvent],
    maxUpperDur: float, maxLowerDur: float, tempoBpm: float | None,
) -> bool:
    if maxLowerDur > maxUpperDur:
        return _rhPedalHasMovingUpperVoice(clusters, cIdx, lowerCand)
    if maxUpperDur > maxLowerDur and not _pianoLhUpperHasMovingLowerVoice(clusters, cIdx, upperCand, tempoBpm):
        if cIdx + 1 < len(clusters) and _hasPitchRestrikeBeforeEnd(clusters, cIdx, upperCand):
            return False
        minLowerDur = min(float(n.durationSec) for n in lowerCand)
        if (maxUpperDur - minLowerDur) < 0.90 or maxUpperDur < 3.0 * max(0.03, minLowerDur):
            return False
    return True


def _canSplitCluster(
    clusters: list[list[NoteEvent]], cIdx: int, pedalSplit: tuple[list[NoteEvent], list[NoteEvent]] | None,
    instrumentId: str, v2Offset: float, overlapToleranceSec: float, tempoBpm: float | None = None,
) -> tuple[list[NoteEvent], list[NoteEvent]] | None:
    if pedalSplit is None:
        return None
    upperCand, lowerCand = pedalSplit
    maxLowerDur, maxUpperDur = max(float(n.durationSec) for n in lowerCand), max(float(n.durationSec) for n in upperCand)
    if _isLeftHandStaff(instrumentId):
        if maxLowerDur > maxUpperDur and not _pianoLhPedalHasMovingUpperVoice(clusters, cIdx, lowerCand, tempoBpm):
            return None
        if maxUpperDur > maxLowerDur and not _pianoLhUpperHasMovingLowerVoice(clusters, cIdx, upperCand, tempoBpm):
            return None
    elif not _canSplitRhCluster(clusters, cIdx, upperCand, lowerCand, maxUpperDur, maxLowerDur, tempoBpm):
        return None
    lowerOn, _, _, _ = _clusterBounds(lowerCand)
    return None if lowerOn < v2Offset - overlapToleranceSec else (upperCand, lowerCand)


def _partitionAdvisoryNotes(instNotes: list[NoteEvent]) -> tuple[list[NoteEvent], list[NoteEvent]]:
    blackNotes, redNotes = [], []
    for n in instNotes:
        if n.isAdvisoryRedNote:
            redNotes.append(n.model_copy())
        else:
            if not (math.isfinite(n.onsetSec) and math.isfinite(n.offsetSec)):
                raise ValueError("NoteEvent onsetSec/offsetSec must be finite for voice allocation")
            blackNotes.append(n)
    return blackNotes, redNotes


def _buildBarSpansFromBeats(
    beatTimesSec: Sequence[float] | None, beatsPerBar: int,
    barBounds: Sequence[tuple[int, float, float]] | None = None, tempoBpm: float | None = None,
) -> list[tuple[float, float]]:
    if barBounds:
        return [(float(s), float(e)) for _, s, e in barBounds if float(e) > float(s)]
    if beatTimesSec is None or len(beatTimesSec) < 2:
        return []
    bpb = max(1, int(beatsPerBar))
    effBpm = float(tempoBpm) if (tempoBpm is not None and math.isfinite(float(tempoBpm)) and float(tempoBpm) > 0.0) else 100.0
    wins = buildCanonicalBarWindows(
        beatTimesSec=beatTimesSec, downbeatBeatIndices=None, timeSigNum=bpb, timeSigDen=4,
        tempoBpm=effBpm, durationSec=float(beatTimesSec[-1]) + 0.01, beatsPerBarOverride=float(bpb),
    )
    return [(w.startSec, w.endSec) for w in wins if w.endSec > w.startSec]


def _barHasPrimaryVoice(assigned: list[NoteEvent], b0: float, b1: float) -> bool:
    return any(n.voice == 1 and not n.isAdvisoryRedNote and float(n.onsetSec) < b1 - 0.02 and float(n.offsetSec) > b0 + 0.02 for n in assigned)


def _collectBarV2PromotionIndices(assigned: list[NoteEvent], b0: float, b1: float) -> set[int]:
    return {idx for idx, n in enumerate(assigned) if n.voice == 2 and not n.isAdvisoryRedNote and b0 - 0.02 <= float(n.onsetSec) < b1 - 0.02}


def _promoteVoicesToPrimary(assigned: list[NoteEvent], indices: set[int] | None = None) -> list[NoteEvent]:
    if indices is None:
        return [n.model_copy(update={"voice": 1}) if not n.isAdvisoryRedNote else n for n in assigned]
    return [n.model_copy(update={"voice": 1}) if idx in indices else n for idx, n in enumerate(assigned)]


def _ensureNonEmptyPrimaryVoice(
    assigned: list[NoteEvent], beatTimesSec: Sequence[float] | None, beatsPerBar: int = 4,
    barBounds: Sequence[tuple[int, float, float]] | None = None, tempoBpm: float | None = None,
) -> list[NoteEvent]:
    if not assigned:
        return assigned
    if not any(n.voice == 1 and not n.isAdvisoryRedNote for n in assigned):
        return _promoteVoicesToPrimary(assigned)
    if not barBounds and (beatTimesSec is None or len(beatTimesSec) < max(2, beatsPerBar) + 1):
        return assigned
    promoteIdx: set[int] = set()
    for b0, b1 in _buildBarSpansFromBeats(beatTimesSec, beatsPerBar, barBounds=barBounds, tempoBpm=tempoBpm):
        if not _barHasPrimaryVoice(assigned, b0, b1):
            promoteIdx.update(_collectBarV2PromotionIndices(assigned, b0, b1))
    return _promoteVoicesToPrimary(assigned, promoteIdx) if promoteIdx else assigned


def _resolveLockedOrnamentVoice(cluster: list[NoteEvent], ornamentVoice: dict[str, int]) -> int | None:
    for oid in _clusterOrnamentIds(cluster):
        if oid in ornamentVoice:
            return ornamentVoice[oid]
    return None


def _recordOrnamentVoices(ornamentVoice: dict[str, int], notes: list[NoteEvent], voice: int, overwrite: bool = False) -> None:
    for oid in _clusterOrnamentIds(notes):
        if overwrite or oid not in ornamentVoice:
            ornamentVoice[oid] = voice


def _isNeuralTailCont(
    cOnset: float, cMaxPitch: int, v1Onset: float, v1Offset: float, v1MinPitch: int,
    v2OpenedForV1: bool, localSpb: float | None,
) -> bool:
    if not v2OpenedForV1 or cMaxPitch >= v1MinPitch:
        return False
    minTailRem = max(0.08, 0.25 * (float(localSpb) if localSpb is not None else 0.50))
    return (cOnset - v1Onset) >= 0.08 and (v1Offset - cOnset) >= minTailRem


def _selectUnsplitClusterVoice(
    clusters: list[list[NoteEvent]], cIdx: int, cluster: list[NoteEvent], cOnset: float, cMaxPitch: int,
    lockedVoice: int | None, isLhStaff: bool, v2Offset: float, overlapToleranceSec: float,
    v1Onset: float, v1Offset: float, v1MinPitch: int, v2OpenedForV1: bool,
    effTempo: float | None, localSpb: float | None, neuralBoost: bool = False, neuralVeto: bool = False,
) -> int:
    if lockedVoice is not None:
        return lockedVoice
    if cOnset < v2Offset - overlapToleranceSec:
        return 1
    if isLhStaff and _pianoLhPedalHasMovingUpperVoice(clusters, cIdx, cluster, effTempo):
        return 2
    nSafe = neuralBoost and not _hasPitchRestrikeBeforeEnd(clusters, cIdx, cluster)
    if (not isLhStaff or v2OpenedForV1 or nSafe) and not neuralVeto:
        if _isTrueCounterpointEntry(cOnset, cMaxPitch, v1Onset, v1Offset, v1MinPitch, localSpb=localSpb):
            return 2
    if nSafe and _isNeuralTailCont(cOnset, cMaxPitch, v1Onset, v1Offset, v1MinPitch, v2OpenedForV1, localSpb):
        return 2
    return 1


def _assignValidatedInstrumentVoices(
    instNotes: list[NoteEvent], effChordWindow: float, instrumentId: str, overlapToleranceSec: float,
    tempoBpm: float | None, beatTimesSec: Sequence[float] | None = None, beatsPerBar: int = 4,
    barBounds: Sequence[tuple[int, float, float]] | None = None,
    voicePriorPath: Path | None = DEFAULT_VOICE_PRIOR_MODEL_PATH,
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
    localSpbVec = computeNoteLocalSpbs(sortedNotes, beatTimesSec, tempoBpm)
    voicePriors = (
        predictVoiceAllocationProbs(
            sortedNotes, effChordWindow=effChordWindow, localSpb=float(localSpbVec[0]),
            modelPath=voicePriorPath, localSpbs=localSpbVec,
        )
        if (voicePriorPath is not None and len(sortedNotes) >= 4)
        else None
    )

    assigned: list[NoteEvent] = []
    ornamentVoice: dict[str, int] = {}
    v1Onset, v1Offset, v1MinPitch = -10.0, -10.0, 128
    v2Offset, v2OpenedForV1, noteCursor = -10.0, False, 0

    for cIdx, cluster in enumerate(clusters):
        cLen = len(cluster)
        cOnset, cOffset, cMinPitch, cMaxPitch = _clusterBounds(cluster)
        localSpb = _localSpbAt(cOnset, beatTimesSec, tempoBpm) if beatTimesSec is not None else None
        effTempo = (60.0 / localSpb) if localSpb is not None else tempoBpm
        lockedVoice = _resolveLockedOrnamentVoice(cluster, ornamentVoice)
        minDiff, minRatio = resolveNeuralSplitTier(voicePriors, noteCursor, cLen, localSpb)
        nBoost, nVeto = resolveNeuralCounterpointFlags(voicePriors, noteCursor, cLen)
        noteCursor += cLen
        splitPair = (
            None
            if lockedVoice is not None
            else _canSplitCluster(
                clusters, cIdx, _splitClusterPedalNotes(cluster, minDiff, minRatio),
                instrumentId, v2Offset, overlapToleranceSec, effTempo,
            )
        )
        if splitPair is not None:
            upperNotes, lowerNotes = splitPair
            _appendClusterVoice(assigned, upperNotes, 1)
            _appendClusterVoice(assigned, lowerNotes, 2)
            _recordOrnamentVoices(ornamentVoice, upperNotes, 1, overwrite=True)
            _recordOrnamentVoices(ornamentVoice, lowerNotes, 2, overwrite=True)
            uOn, uOff, uMinP, _ = _clusterBounds(upperNotes)
            _, lOff, _, _ = _clusterBounds(lowerNotes)
            v1Onset, v1Offset, v1MinPitch = _updateV1State(uOn, uOff, uMinP, v1Onset, v1Offset, v1MinPitch)
            v2Offset, v2OpenedForV1 = max(v2Offset, lOff), True
            continue

        targetVoice = _selectUnsplitClusterVoice(
            clusters, cIdx, cluster, cOnset, cMaxPitch, lockedVoice, isLhStaff, v2Offset,
            overlapToleranceSec, v1Onset, v1Offset, v1MinPitch, v2OpenedForV1, effTempo, localSpb, nBoost, nVeto,
        )
        _appendClusterVoice(assigned, cluster, targetVoice)
        _recordOrnamentVoices(ornamentVoice, cluster, targetVoice, overwrite=False)
        if targetVoice == 2:
            v2Offset = max(v2Offset, cOffset)
        else:
            prevV1On = v1Onset
            v1Onset, v1Offset, v1MinPitch = _updateV1State(cOnset, cOffset, cMinPitch, v1Onset, v1Offset, v1MinPitch)
            if v1Onset != prevV1On:
                v2OpenedForV1 = False

    assigned = _ensureNonEmptyPrimaryVoice(assigned, beatTimesSec, beatsPerBar=beatsPerBar, barBounds=barBounds, tempoBpm=tempoBpm)
    assigned.extend(redNotes)
    return assigned


def _assignInstrumentVoices(
    instNotes: list[NoteEvent], chordWindowSec: float, instrumentId: str = "", overlapToleranceSec: float = 0.04,
    tempoBpm: float | None = None, beatTimesSec: Sequence[float] | None = None, beatsPerBar: int = 4,
    barBounds: Sequence[tuple[int, float, float]] | None = None, voicePriorPath: Path | None = DEFAULT_VOICE_PRIOR_MODEL_PATH,
) -> list[NoteEvent]:
    _validateTimingParams(chordWindowSec, overlapToleranceSec)
    return _assignValidatedInstrumentVoices(
        instNotes, _resolveEffectiveChordWindow(chordWindowSec, tempoBpm),
        instrumentId, overlapToleranceSec, tempoBpm, beatTimesSec, beatsPerBar, barBounds, voicePriorPath,
    )


def assignDuplicateTailVoices(
    notes: list[NoteEvent], store: DeTailStore | None = None, presetName: str | None = None,
    overlapToleranceSec: float = 0.04, chordWindowSec: float = 0.045, tempoBpm: float | None = None,
    beatTimesSec: Sequence[float] | None = None, beatsPerBar: int = 4,
    barBounds: Sequence[tuple[int, float, float]] | None = None, graph: object | None = None,
    voicePriorPath: Path | None = DEFAULT_VOICE_PRIOR_MODEL_PATH,
) -> list[NoteEvent]:
    """Tempo-aware, chord-preserving Voice 1 / Voice 2 splitter returning notes in chronological order."""
    _validateTimingParams(chordWindowSec, overlapToleranceSec)
    if not notes:
        return []
    effChordWindow = _resolveEffectiveChordWindow(chordWindowSec, tempoBpm)
    resolvedBounds = barBounds if barBounds is not None else (canonicalBarBoundsFromGraph(graph) if graph is not None else None)
    byInst: dict[str, list[NoteEvent]] = {}
    for n in notes:
        byInst.setdefault(n.instrumentId, []).append(n)
    assigned = [
        x for instId, instNotes in byInst.items()
        for x in _assignValidatedInstrumentVoices(
            instNotes, effChordWindow, instrumentId=instId, overlapToleranceSec=overlapToleranceSec,
            tempoBpm=tempoBpm, beatTimesSec=beatTimesSec, beatsPerBar=beatsPerBar,
            barBounds=resolvedBounds, voicePriorPath=voicePriorPath,
        )
    ]
    assigned.sort(key=lambda x: (x.onsetSec, x.instrumentId, x.voice, -x.midiPitch))
    return assigned


def _partitionDirtyBarNotes(
    notes: list[NoteEvent], bounds: Sequence[tuple[int, float, float]], dirtyBars: set[int],
) -> tuple[list[NoteEvent], list[NoteEvent]]:
    windows = [(s, e) for m, s, e in bounds if m in dirtyBars]
    dirty, clean = [], []
    for n in notes:
        t = float(n.onsetSec)
        (dirty if any((s - 0.02) <= t < (e - 0.01) for s, e in windows) else clean).append(n)
    return dirty, clean


def _countInstrumentNotes(notes: list[NoteEvent], preset: object | None) -> dict[str, int]:
    counts: dict[str, int] = {inst.id: 0 for inst in getattr(preset, "instruments", ())} if preset is not None else {}
    for n in notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return counts


def commitStaffMutation(
    graph: object, dirtyBars: set[int] | None = None, preset: object | None = None,
    *, overlapToleranceSec: float = 0.04, chordWindowSec: float = 0.045,
    voicePriorPath: Path | None = DEFAULT_VOICE_PRIOR_MODEL_PATH,
) -> object:
    """Single post-mutation barrier re-allocating voices, cluster IDs, and `notesPerInstrument` atomically."""
    notes = list(getattr(graph, "notes", ()) or ())
    if not notes:
        return graph
    bounds = canonicalBarBoundsFromGraph(graph)
    tempoBpm = float(getattr(graph, "tempoBpm", 120.0) or 120.0)
    bts = list(getattr(graph, "beatTimesSec", ()) or ()) or None
    bpb = max(1, int(round(float(getattr(graph, "timeSigNum", 4)) * (4.0 / max(1.0, float(getattr(graph, "timeSigDen", 4)))))))
    kw = dict(overlapToleranceSec=overlapToleranceSec, chordWindowSec=chordWindowSec, tempoBpm=tempoBpm, beatTimesSec=bts, beatsPerBar=bpb, barBounds=bounds, voicePriorPath=voicePriorPath)
    if dirtyBars is not None and bounds:
        dirtyNotes, cleanNotes = _partitionDirtyBarNotes(notes, bounds, dirtyBars)
        updated = sorted(cleanNotes + assignDuplicateTailVoices(dirtyNotes, **kw), key=lambda x: (x.onsetSec, x.instrumentId, x.voice, -x.midiPitch))
    else:
        updated = assignDuplicateTailVoices(notes, **kw)
    if any(n.chordClusterId is not None for n in updated):
        from engine.conductor.ChordClusterSSOT import assignChordClusterIds

        updated = assignChordClusterIds(updated, localSpb=60.0 / max(20.0, tempoBpm))
    return graph.model_copy(update={"notes": updated, "notesPerInstrument": _countInstrumentNotes(updated, preset)})
