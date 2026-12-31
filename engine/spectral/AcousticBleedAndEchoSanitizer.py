"""Wave 2b physics-verified sanitizer for same-pitch echoes, post-chord sympathetic ghosts, and sub-contra bass bleeds."""
from __future__ import annotations

import bisect
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from engine.conductor.RoutingPolicy import ArchetypePhysicsProfile, resolvePresetPhysics
from engine.ingress.FFmpegLoader import toMonoFiniteFloat32
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, PedalEvent

_REFRACTORY_HARD_SEC = 0.045
_FRACTURE_MAX_GAP_SEC = 0.015
_FRACTURE_HF_DB_MAX = 4.5
_TREMOLO_RATIO_MAX = 1.85

_POST_CHORD_DT_MIN_SEC = 0.015
_POST_CHORD_ANCHOR_VEL_MIN = 72
_POST_CHORD_VEL_DROP_MIN = 25
_POST_CHORD_CHORD_SPREAD_SEC = 0.025
_POST_CHORD_CHORD_SPAN_ST = 14
_POST_CHORD_S0_MAX = 1.5
_POST_CHORD_CONF_MAX = 0.78
_POST_CHORD_HF_DB_MAX = 8.0

_SUB_CONTRA_MAX_MIDI = 35
_SUB_CONTRA_PEER_MAX_MIDI = 37
_SUB_CONTRA_DT_MAX_SEC = 0.018
_SUB_CONTRA_DUR_MAX_SEC = 0.065
_SUB_CONTRA_VEL_GAP_MIN = 5

_PARTIAL_SNR_DB_MIN = 5.0


@dataclass(frozen=True)
class AcousticSanitizeReport:
    mergedEchoes: int
    prunedPostChordGhosts: int
    prunedSubContraBleeds: int
    notesBefore: int
    notesAfter: int


def _localSpbAt(tSec: float, beatTimes: list[float], fallbackSpb: float) -> float:
    if len(beatTimes) < 2:
        return fallbackSpb
    idx = max(0, min(len(beatTimes) - 2, bisect.bisect_right(beatTimes, tSec) - 1))
    dt = float(beatTimes[idx + 1] - beatTimes[idx])
    return dt if 0.15 <= dt <= 2.5 else fallbackSpb


def _toFiniteMono(audio: np.ndarray | None) -> np.ndarray:
    """Convert audio tensor `[N]` or `[C, N]` / `[N, C]` to finite float64 mono `[N]`."""
    if audio is None:
        return np.empty(0, dtype=np.float64)
    return toMonoFiniteFloat32(audio).astype(np.float64)


def _noteRawVel(n: NoteEvent) -> int:
    return int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)


def _midiHz(midiPitch: int, tuningCents: float) -> float:
    return 440.0 * (2.0 ** ((float(midiPitch) - 69.0 + float(tuningCents) / 100.0) / 12.0))


def _bandRms(mono: np.ndarray, sr: int, ta: float, tb: float, fLo: float, fHi: float) -> float:
    ia = max(0, int(round(ta * sr)))
    ib = min(int(mono.size), int(round(tb * sr)))
    n = ib - ia
    if n < 64:
        return 1e-12
    seg = mono[ia:ib]
    spec = np.abs(np.fft.rfft(seg * np.hanning(n))) / float(n)
    freqs = np.fft.rfftfreq(n, 1.0 / float(sr))
    mask = (freqs >= fLo) & (freqs <= fHi)
    if not np.any(mask):
        return 1e-12
    return float(np.sqrt(np.mean(spec[mask] ** 2))) + 1e-12


def _bandOnsetSurgeDb(
    mono: np.ndarray,
    sr: int,
    onsetSec: float,
    winSec: float,
    fLo: float,
    fHi: float,
    preGapSec: float = 0.0,
) -> float:
    """Measure band-limited onset energy surge (dB) across equal attack and pre-onset windows."""
    if mono.size < 256 or sr <= 0:
        return 0.0
    atkStart = onsetSec - 0.005
    atkEnd = atkStart + winSec
    preEnd = atkStart - preGapSec
    preStart = preEnd - winSec
    atk = _bandRms(mono, sr, atkStart, atkEnd, fLo, fHi)
    pre = _bandRms(mono, sr, preStart, preEnd, fLo, fHi)
    ia = max(0, int(round(preStart * sr)))
    ib = min(int(mono.size), int(round(atkEnd * sr)))
    broadFloor = (1e-4 * float(np.sqrt(np.mean(mono[ia:ib] ** 2)))) if ib > ia else 1e-12
    return float(20.0 * math.log10((atk + broadFloor) / max(1e-12, pre + broadFloor)))


def _hfHammerTransientDb(mono: np.ndarray, sr: int, onsetSec: float) -> float:
    """Measure 2-8 kHz percussive felt-hammer transient surge (dB) across equal 30ms windows."""
    return _bandOnsetSurgeDb(mono, sr, onsetSec, winSec=0.030, fLo=2000.0, fHi=8000.0, preGapSec=0.005)


def _broadbandOnsetSurgeDb(mono: np.ndarray, sr: int, onsetSec: float) -> float:
    """Measure 80-4000 Hz sustained-envelope surge (dB) across equal 40ms windows."""
    return _bandOnsetSurgeDb(mono, sr, onsetSec, winSec=0.040, fLo=80.0, fHi=4000.0)


def _countDisjointPartialHits(
    mono: np.ndarray,
    sr: int,
    midiPitch: int,
    onsetSec: float,
    peerPitches: list[int],
    tuningCents: float,
    winLen: int,
    hMin: int,
    hMax: int,
) -> int:
    """Count harmonics `hMin..hMax` disjoint from all peer harmonics `H1..H15` with bilateral trough prominence >= 5 dB."""
    if mono.size < 256 or sr <= 0:
        return hMax - hMin + 1
    i0 = max(0, int(round((onsetSec + 0.012) * sr)))
    seg = mono[i0 : i0 + winLen]
    if seg.size < winLen:
        seg = np.pad(seg, (0, winLen - seg.size))
    nFft = winLen * 2
    spec = np.abs(np.fft.rfft(seg * np.hanning(winLen), n=nFft)) + 1e-12
    df = float(sr) / float(nFft)
    peerFreqs = [float(k) * _midiHz(pp, tuningCents) for pp in peerPitches for k in range(1, 16)]
    peerArr = np.asarray(peerFreqs, dtype=np.float64) if peerFreqs else np.empty(0, dtype=np.float64)
    f0 = _midiHz(midiPitch, tuningCents)
    fMax = min(6500.0, 0.45 * float(sr))
    hits = 0
    for k in range(hMin, hMax + 1):
        fk = float(k) * f0
        if fk > fMax:
            break
        if peerArr.size and float(np.min(np.abs(peerArr - fk))) < max(3.5 * df, 0.018 * fk):
            continue
        b = int(round(fk / df))
        if b < 5 or b >= spec.size - 5:
            continue
        pk = float(np.max(spec[b - 1 : b + 2]))
        lTrough = float(np.min(spec[b - 4 : b - 1])) + 1e-12
        rTrough = float(np.min(spec[b + 2 : b + 5])) + 1e-12
        if 20.0 * math.log10(pk / max(lTrough, rTrough)) >= _PARTIAL_SNR_DB_MIN:
            hits += 1
    return hits


def _isPartOfRepeatedRun(onsets: list[float], idx: int, spb: float) -> bool:
    """Protect genuine >=3-note rapid repeated-note runs / tremolos from refractory merging."""
    tremMax = min(0.18, max(0.11, 0.29 * spb))
    dt = onsets[idx] - onsets[idx - 1]
    if idx >= 2:
        dtPrev = onsets[idx - 1] - onsets[idx - 2]
        if dt <= tremMax and dtPrev <= tremMax and max(dt, dtPrev) / max(1e-4, min(dt, dtPrev)) <= _TREMOLO_RATIO_MAX:
            return True
    if idx + 1 < len(onsets):
        dtNext = onsets[idx + 1] - onsets[idx]
        if dt <= tremMax and dtNext <= tremMax and max(dt, dtNext) / max(1e-4, min(dt, dtNext)) <= _TREMOLO_RATIO_MAX:
            return True
    return False


def _isUnderSustainPedal(tSec: float, pedals: list[PedalEvent]) -> bool:
    return any(
        p.ccNumber == 64 and float(p.startSec) - 0.01 <= tSec <= float(p.endSec) + 0.03
        for p in pedals
    )


def _hasInterveningRegisterNote(
    sortedOnsets: list[tuple[float, int]],
    onsetTimes: list[float],
    pitch: int,
    tPrev: float,
    tCur: float,
) -> bool:
    lo = bisect.bisect_right(onsetTimes, tPrev + 0.015)
    hi = bisect.bisect_left(onsetTimes, tCur - 0.015)
    for idx in range(lo, hi):
        midPitch = sortedOnsets[idx][1]
        if midPitch != pitch and abs(midPitch - pitch) <= 19:
            return True
    return False


def _shouldMergeSamePitchNote(
    pitch: int,
    prevN: NoteEvent,
    curN: NoteEvent,
    mono: np.ndarray,
    sr: int,
    pedals: list[PedalEvent],
    spb: float,
    hasIntervening: bool = False,
    profile: ArchetypePhysicsProfile | None = None,
) -> bool:
    dt = float(curN.onsetSec) - float(prevN.onsetSec)
    baseRef = profile.hardRefractorySec if profile is not None else _REFRACTORY_HARD_SEC
    hardRef = min(baseRef, 0.095 * spb)
    if dt < hardRef:
        return True
    if profile is not None and profile.isUnpitched:
        return False
    prevV = _noteRawVel(prevN)
    curV = _noteRawVel(curN)
    if hasIntervening:
        curDur = float(curN.offsetSec) - float(curN.onsetSec)
        if curV > prevV - 22 or curDur >= 0.045:
            return False
    gap = float(curN.onsetSec) - float(prevN.offsetSec)
    maxDt = min(0.32, 0.50 * spb)
    shortDt = min(0.075, 0.12 * spb)
    if dt > maxDt or gap > _FRACTURE_MAX_GAP_SEC or curV > prevV + 2:
        return False
    if dt > shortDt:
        if curV > prevV - 6 or (pitch > 52 and not _isUnderSustainPedal(float(curN.onsetSec), pedals)):
            return False
    return _hfHammerTransientDb(mono, sr, float(curN.onsetSec)) < _FRACTURE_HF_DB_MAX


def _pitchGroupKey(note: NoteEvent) -> tuple[str, int]:
    instGroup = "piano" if note.instrumentId in ("piano_rh", "piano_lh") else note.instrumentId
    return instGroup, int(note.midiPitch)


def _isSustainedNonPianoFracture(
    prevN: NoteEvent,
    curN: NoteEvent,
    prevChunkOnsetSec: float,
    mono: np.ndarray,
    sr: int,
    spb: float,
    profile: ArchetypePhysicsProfile | None = None,
) -> bool:
    if prevN.source != "neural_orchestra" or curN.source != "neural_orchestra":
        return False
    if profile is not None:
        if profile.sustainedFractureHfDb is None or profile.sustainedFractureBbDb is None:
            return False
        hfMax = profile.sustainedFractureHfDb
        bbMax = profile.sustainedFractureBbDb
    else:
        hfMax = 2.5
        bbMax = 1.5
    stepDt = float(curN.onsetSec) - float(prevChunkOnsetSec)
    gap = float(curN.onsetSec) - float(prevN.offsetSec)
    if stepDt < 0.0 or stepDt > min(0.32, 0.55 * spb) or gap > 0.025:
        return False
    tCur = float(curN.onsetSec)
    return _hfHammerTransientDb(mono, sr, tCur) < hfMax and _broadbandOnsetSurgeDb(mono, sr, tCur) < bbMax


def _mergeRefractoryAndFractureEchoes(
    notes: list[NoteEvent],
    mono: np.ndarray,
    sr: int,
    pedals: list[PedalEvent],
    beatTimes: list[float],
    fallbackSpb: float,
    physicsByInst: dict[str, ArchetypePhysicsProfile] | None = None,
) -> tuple[list[NoteEvent], list[tuple[int, float]], int]:
    """Pass 1: Merge tempo-scaled mechanical echoes and zero-gap sustained-tail fractures lacking attack transients."""
    byGroupPitch: dict[tuple[str, int], list[int]] = {}
    for idx, n in enumerate(notes):
        byGroupPitch.setdefault(_pitchGroupKey(n), []).append(idx)
    sortedOnsets = sorted((float(n.onsetSec), int(n.midiPitch)) for n in notes)
    onsetTimes = [x[0] for x in sortedOnsets]

    updated: list[NoteEvent | None] = list(notes)
    removedKeys: list[tuple[int, float]] = []
    merged = 0
    for (_, pitch), idxs in byGroupPitch.items():
        if len(idxs) < 2:
            continue
        idxs.sort(key=lambda i: (float(notes[i].onsetSec), float(notes[i].offsetSec)))
        onsets = [float(notes[i].onsetSec) for i in idxs]
        keepPtr = idxs[0]
        for pos in range(1, len(idxs)):
            curIdx = idxs[pos]
            prevN = updated[keepPtr]
            curN = updated[curIdx]
            if prevN is None or curN is None:
                keepPtr = curIdx
                continue
            spb = _localSpbAt(float(curN.onsetSec), beatTimes, fallbackSpb)
            prof = physicsByInst.get(curN.instrumentId) if physicsByInst else None
            sustainedFrac = _isSustainedNonPianoFracture(prevN, curN, onsets[pos - 1], mono, sr, spb, profile=prof)
            if (not sustainedFrac) and _isPartOfRepeatedRun(onsets, pos, spb):
                keepPtr = curIdx
                continue
            hasMid = _hasInterveningRegisterNote(
                sortedOnsets, onsetTimes, pitch, float(prevN.onsetSec), float(curN.onsetSec)
            )
            if sustainedFrac or _shouldMergeSamePitchNote(
                pitch, prevN, curN, mono, sr, pedals, spb, hasIntervening=hasMid, profile=prof,
            ):
                newOff = max(float(prevN.offsetSec), float(curN.offsetSec))
                newDur = max(1e-4, round(newOff - float(prevN.onsetSec), 4))
                updated[keepPtr] = prevN.model_copy(update={"offsetSec": round(newOff, 4), "rawDurationSec": newDur})
                updated[curIdx] = None
                removedKeys.append((pitch, float(curN.onsetSec)))
                merged += 1
            else:
                keepPtr = curIdx
    return [n for n in updated if n is not None], removedKeys, merged


def _buildPosteriorLookup(stateTensor: Any | None) -> dict[int, list[tuple[float, float]]]:
    from engine.coupled.StateTensor import normalizeCalibratedS0
    lookup: dict[int, list[tuple[float, float]]] = {}
    if stateTensor is None:
        return lookup
    posteriors = getattr(stateTensor, "posteriors", None) or []
    for rec in posteriors:
        s0Cal = getattr(rec, "s0Cal", None)
        effS0 = float(s0Cal) if (s0Cal is not None and math.isfinite(float(s0Cal))) else normalizeCalibratedS0(float(rec.s0Nat), stateTensor)
        lookup.setdefault(int(rec.midiPitch), []).append((float(rec.onsetSec), effS0))
    return lookup


def _lookupS0Nat(note: NoteEvent, lookup: dict[int, list[tuple[float, float]]]) -> float | None:
    cands = lookup.get(int(note.midiPitch))
    if not cands:
        return None
    t = float(note.onsetSec)
    bestDt = 0.035
    bestS0: float | None = None
    for ot, s0 in cands:
        d = abs(ot - t)
        if d <= bestDt:
            bestDt = d
            bestS0 = s0
    return bestS0


def _anchorHasLocalChordPeer(anchor: NoteEvent, notes: list[NoteEvent]) -> bool:
    aOn = float(anchor.onsetSec)
    aP = int(anchor.midiPitch)
    return any(
        m is not anchor
        and abs(float(m.onsetSec) - aOn) <= _POST_CHORD_CHORD_SPREAD_SEC
        and 1 <= abs(int(m.midiPitch) - aP) <= _POST_CHORD_CHORD_SPAN_ST
        for m in notes
    )


def _simultaneousPeerPitches(note: NoteEvent, notes: list[NoteEvent], windowSec: float = 0.12) -> list[int]:
    t = float(note.onsetSec)
    return [
        int(m.midiPitch)
        for m in notes
        if m is not note
        and (abs(float(m.onsetSec) - t) <= windowSec or (float(m.onsetSec) <= t <= float(m.offsetSec)))
    ]


def _findPostChordGhostAnchors(note: NoteEvent, notes: list[NoteEvent], dtMax: float) -> list[NoteEvent]:
    curV = _noteRawVel(note)
    onsetSec = float(note.onsetSec)
    midiPitch = int(note.midiPitch)
    return [
        o for o in notes
        if o is not note
        and _POST_CHORD_DT_MIN_SEC <= (onsetSec - float(o.onsetSec)) <= dtMax
        and 1 <= abs(int(o.midiPitch) - midiPitch) <= 2
        and _noteRawVel(o) >= _POST_CHORD_ANCHOR_VEL_MIN
        and curV <= _noteRawVel(o) - _POST_CHORD_VEL_DROP_MIN
    ]


def _isPostChordSympatheticGhost(
    note: NoteEvent,
    notes: list[NoteEvent],
    mono: np.ndarray,
    sr: int,
    tuningCents: float,
    s0Lookup: dict[int, list[tuple[float, float]]],
    spb: float,
) -> bool:
    """Pass 2: Strict conjunction pruner for fleeting tempo-scaled post-chord +-1..2st sympathetic ghosts."""
    dur = float(note.offsetSec) - float(note.onsetSec)
    durMax = min(0.085, max(0.050, 0.13 * spb))
    dtMax = min(0.095, max(0.055, 0.15 * spb))
    if int(note.midiPitch) < 36 or dur > durMax:
        return False
    anchors = _findPostChordGhostAnchors(note, notes, dtMax)
    if not any(_anchorHasLocalChordPeer(a, notes) for a in anchors):
        return False
    s0 = _lookupS0Nat(note, s0Lookup)
    lowCertainty = (s0 < _POST_CHORD_S0_MAX) if s0 is not None else (float(note.confidence) < _POST_CHORD_CONF_MAX)
    if not lowCertainty:
        return False
    t = float(note.onsetSec)
    peers = _simultaneousPeerPitches(note, notes)
    hits = _countDisjointPartialHits(mono, sr, int(note.midiPitch), t, peers, tuningCents, winLen=2048, hMin=2, hMax=5)
    if hits >= 2:
        return False
    return hits == 0 or _hfHammerTransientDb(mono, sr, t) < _POST_CHORD_HF_DB_MAX


def _isSubContraBassBleed(
    note: NoteEvent,
    notes: list[NoteEvent],
    mono: np.ndarray,
    sr: int,
    tuningCents: float,
) -> bool:
    """Pass 3: Strict conjunction pruner for sub-contra (MIDI <= 35, f0 <= 61.7 Hz) +-1..2st bleed ghosts."""
    p = int(note.midiPitch)
    dur = float(note.offsetSec) - float(note.onsetSec)
    if p > _SUB_CONTRA_MAX_MIDI or dur > _SUB_CONTRA_DUR_MAX_SEC:
        return False
    t = float(note.onsetSec)
    curV = _noteRawVel(note)
    hasLouderNeighbor = any(
        o is not note
        and int(o.midiPitch) <= _SUB_CONTRA_PEER_MAX_MIDI
        and 1 <= abs(int(o.midiPitch) - p) <= 2
        and abs(float(o.onsetSec) - t) <= _SUB_CONTRA_DT_MAX_SEC
        and _noteRawVel(o) >= curV + _SUB_CONTRA_VEL_GAP_MIN
        for o in notes
    )
    if not hasLouderNeighbor:
        return False
    peers = _simultaneousPeerPitches(note, notes)
    hits = _countDisjointPartialHits(mono, sr, p, t, peers, tuningCents, winLen=4096, hMin=4, hMax=10)
    return hits <= 1


def _syncRemovedPosteriors(stateTensor: Any | None, removedKeys: list[tuple[int, float]]) -> None:
    if stateTensor is None or not removedKeys or not getattr(stateTensor, "posteriors", None):
        return
    remainingKeys = list(removedKeys)
    kept = []
    for rec in stateTensor.posteriors:
        matchedIdx = -1
        for kIdx, (rp, rt) in enumerate(remainingKeys):
            if int(rec.midiPitch) == rp and abs(float(rec.onsetSec) - rt) <= 0.004:
                matchedIdx = kIdx
                break
        if matchedIdx >= 0:
            remainingKeys.pop(matchedIdx)
        else:
            kept.append(rec)
    stateTensor.posteriors = kept


def _inferPreBeatFallbackSpb(notes: list[NoteEvent], defaultSpb: float) -> float:
    """Protect Prestissimo pieces when sanitizing before beat sync without altering normal-tempo thresholds."""
    if len(notes) < 8:
        return defaultSpb
    onsets = sorted(float(n.onsetSec) for n in notes)
    clusters: list[float] = [onsets[0]]
    for t in onsets[1:]:
        if t - clusters[-1] > 0.025:
            clusters.append(t)
    if len(clusters) < 7:
        return defaultSpb
    iois = np.diff(np.asarray(clusters, dtype=np.float64))
    valid = iois[(iois >= 0.04) & (iois <= 1.50)]
    if valid.size < 6:
        return defaultSpb
    p50 = float(np.median(valid))
    return min(defaultSpb, max(0.24, 4.0 * p50)) if p50 < 0.105 else defaultSpb


def sanitizeAcousticBleedAndEchoes(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    sampleRate: int,
    tuningCents: float = 0.0,
    stateTensor: Any | None = None,
    preset: InstrumentationPreset | None = None,
) -> tuple[CandidateNoteGraph, AcousticSanitizeReport]:
    """Wave 2b physics-verified cleaner with `localSpb`-scaled echo, post-chord ghost, and sub-contra bleed passes."""
    origNotes = list(graph.notes)
    if len(origNotes) < 2:
        return graph, AcousticSanitizeReport(0, 0, 0, len(origNotes), len(origNotes))
    mono = _toFiniteMono(audio)
    if mono.size < 256 or sampleRate <= 0:
        return graph, AcousticSanitizeReport(0, 0, 0, len(origNotes), len(origNotes))

    physicsByInst = resolvePresetPhysics(preset)
    beatTimes = list(graph.beatTimesSec or ())
    fallbackSpb = 60.0 / max(20.0, float(graph.tempoBpm))
    if not beatTimes:
        fallbackSpb = _inferPreBeatFallbackSpb(origNotes, fallbackSpb)
    afterPass1, removedKeys, mergedCount = _mergeRefractoryAndFractureEchoes(
        origNotes, mono, int(sampleRate), list(graph.pedals or []), beatTimes, fallbackSpb,
        physicsByInst=physicsByInst,
    )
    s0Lookup = _buildPosteriorLookup(stateTensor)
    keptNotes: list[NoteEvent] = []
    postChordPruned = 0
    subContraPruned = 0
    for n in afterPass1:
        if n.source == "neural_orchestra":
            keptNotes.append(n)
            continue
        spb = _localSpbAt(float(n.onsetSec), beatTimes, fallbackSpb)
        if _isPostChordSympatheticGhost(n, afterPass1, mono, int(sampleRate), tuningCents, s0Lookup, spb):
            removedKeys.append((int(n.midiPitch), float(n.onsetSec)))
            postChordPruned += 1
            continue
        if _isSubContraBassBleed(n, afterPass1, mono, int(sampleRate), tuningCents):
            removedKeys.append((int(n.midiPitch), float(n.onsetSec)))
            subContraPruned += 1
            continue
        keptNotes.append(n)

    if mergedCount == 0 and postChordPruned == 0 and subContraPruned == 0:
        return graph, AcousticSanitizeReport(0, 0, 0, len(origNotes), len(origNotes))

    _syncRemovedPosteriors(stateTensor, removedKeys)
    counts: dict[str, int] = {k: 0 for k in graph.notesPerInstrument}
    for n in keptNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    cleanGraph = graph.model_copy(update={"notes": keptNotes, "notesPerInstrument": counts})
    report = AcousticSanitizeReport(
        mergedEchoes=mergedCount,
        prunedPostChordGhosts=postChordPruned,
        prunedSubContraBleeds=subContraPruned,
        notesBefore=len(origNotes),
        notesAfter=len(keptNotes),
    )
    return cleanGraph, report
