from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from engine.conductor.RoutingPolicy import _MUSESOUNDS_DYN_ORDER
from engine.coupled.PosteriorAttributeFuser import fuseVelocityA9A20, indexPosteriorsByPitch, matchPosteriorRecord
from engine.coupled.StateTensor import StateTensor
from engine.Schema import MixerSolution, NoteEvent


def _flagGroupTopVoices(indices: list[int], notes: list[NoteEvent], out: list[bool]) -> None:
    ordered = sorted(indices, key=lambda i: (notes[i].onsetSec, -notes[i].midiPitch))
    clS = 0
    while clS < len(ordered):
        tR = notes[ordered[clS]].onsetSec
        clE = clS + 1
        while clE < len(ordered) and (notes[ordered[clE]].onsetSec - tR) <= 0.032:
            clE += 1
        cluster = ordered[clS:clE]
        maxPitch = max(notes[i].midiPitch for i in cluster)
        for i in cluster:
            if notes[i].midiPitch == maxPitch:
                out[i] = True
        clS = clE


def _flagTopVoiceNotes(notes: list[NoteEvent], isMultiInst: bool = False) -> list[bool]:
    isTopVoice = [False] * len(notes)
    if not notes:
        return isTopVoice
    if isMultiInst:
        byInst: dict[str, list[int]] = {}
        for idx, n in enumerate(notes):
            byInst.setdefault(n.instrumentId, []).append(idx)
        for idxs in byInst.values():
            _flagGroupTopVoices(idxs, notes, isTopVoice)
    else:
        _flagGroupTopVoices(list(range(len(notes))), notes, isTopVoice)
    return isTopVoice


def _noteVoicingDelta(instrumentId: str, isTop: bool, isTwoHandPiano: bool) -> float:
    if isTwoHandPiano:
        if isTop:
            return 3.0
        return 1.0 if instrumentId.endswith("_rh") else 0.0
    return 2.0 if isTop else 0.0


def _resolveNoteDynamicWithMixer(
    baseDyn: str,
    instrumentId: str,
    isMultiInst: bool,
    mixerDynamics: dict[str, str] | None,
) -> str:
    """R11: Blend per-instrument `MixerSolution.instrumentDynamics` across full 8-level `ppp..fff`."""
    if not isMultiInst or not mixerDynamics:
        return baseDyn
    instDyn = mixerDynamics.get(instrumentId)
    if instDyn not in _MUSESOUNDS_DYN_ORDER or baseDyn not in _MUSESOUNDS_DYN_ORDER:
        return baseDyn
    mfIdx = _MUSESOUNDS_DYN_ORDER.index("mf")
    baseRank = _MUSESOUNDS_DYN_ORDER.index(baseDyn)
    instRank = _MUSESOUNDS_DYN_ORDER.index(instDyn)
    adjRank = max(0, min(len(_MUSESOUNDS_DYN_ORDER) - 1, baseRank + int(np.clip(instRank - mfIdx, -1, 1))))
    return _MUSESOUNDS_DYN_ORDER[adjRank]


def _noteBeatIndex(
    onsetSec: float,
    beatStarts: np.ndarray,
    beatSpans: list[tuple[float, float]],
    maxIdx: int,
) -> int:
    """Match GridViterbiDP's +0.045-beat early-downbeat wraparound guard so bar dynamics land on div 0."""
    if not beatSpans or maxIdx < 0:
        return 0
    kBeat = max(0, min(maxIdx, int(np.searchsorted(beatStarts, onsetSec, side="right")) - 1))
    if kBeat + 1 < len(beatSpans):
        bT0, bT1 = beatSpans[kBeat]
        if onsetSec >= bT1 - 0.045 * max(0.05, bT1 - bT0):
            kBeat = min(maxIdx, kBeat + 1)
    return kBeat


def _validateBeatSpansAndRms(
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    phisArr: np.ndarray,
) -> None:
    if not np.all(np.isfinite(smoothBeatRmsDb)):
        raise ValueError("Non-finite value in smoothBeatRmsDb")
    if phisArr.size > 0 and not np.all(np.isfinite(phisArr)):
        raise ValueError("Non-finite value in phisArr")
    prevStart = -math.inf
    for t0, t1 in beatSpans:
        if not (math.isfinite(t0) and math.isfinite(t1)) or t1 < t0 or t0 < prevStart:
            raise ValueError(f"beatSpans must be finite and monotonically non-decreasing, got ({t0}, {t1})")
        prevStart = t0


def _blendSingleNoteVelocity(
    n: NoteEvent, eDb: float, bP06: float, relSpan: float, spanTrust: float,
    phiDelta: float, voicingDelta: float, barDyn: str, isMultiInst: bool,
    mixerDyns: dict[str, str] | None, postIdx: object | None,
) -> NoteEvent:
    absNorm = float(np.clip((eDb + 48.0) / 36.0, 0.0, 1.0))
    relNorm = float(np.clip((eDb - bP06) / relSpan, 0.0, 1.0))
    acousticTarget = 32.0 + 88.0 * ((1.0 - 0.5 * spanTrust) * absNorm + 0.5 * spanTrust * relNorm)
    rawV = float(n.rawVelocity if n.rawVelocity is not None else n.velocity)
    rec = matchPosteriorRecord(n.midiPitch, float(n.onsetSec), postIdx) if postIdx is not None else None
    vFinal = fuseVelocityA9A20(rawV, acousticTarget, phiDelta, voicingDelta, rec)
    dynLbl = _resolveNoteDynamicWithMixer(barDyn, n.instrumentId, isMultiInst, mixerDyns)
    if dynLbl != barDyn and dynLbl in _MUSESOUNDS_DYN_ORDER and barDyn in _MUSESOUNDS_DYN_ORDER:
        deltaRank = _MUSESOUNDS_DYN_ORDER.index(dynLbl) - _MUSESOUNDS_DYN_ORDER.index(barDyn)
        vFinal = max(1, min(127, vFinal + 6 * deltaRank))
    return n.model_copy(update={"velocity": vFinal, "dynamic": dynLbl})


def _shapeConnectedNoteVelocities(
    ergNotes: list[NoteEvent], beatSpans: list[tuple[float, float]], smoothBeatRmsDb: np.ndarray,
    phisArr: np.ndarray, printedBarDyns: list[str], suddenBeats: set[int], suddenBars: set[int],
    nBars: int, beatsPerBar: int, isTwoHandPiano: bool, stateTensor: StateTensor | None = None,
    mixerSolution: MixerSolution | None = None, nPresetInstruments: int = 1,
    flagTopVoiceFn: Callable[..., list[bool]] = _flagTopVoiceNotes,
) -> list[NoteEvent]:
    if not ergNotes:
        return []
    if not beatSpans or smoothBeatRmsDb.size == 0:
        return [n.model_copy() for n in ergNotes]
    _validateBeatSpansAndRms(beatSpans, smoothBeatRmsDb, phisArr)
    maxBeatIdx = min(len(beatSpans), int(smoothBeatRmsDb.size)) - 1
    bpb, nBarsSafe = max(1, beatsPerBar), max(1, nBars)
    bP06 = float(np.percentile(smoothBeatRmsDb, 6))
    rawSpan = float(np.percentile(smoothBeatRmsDb, 95)) - bP06
    spanTrust, relSpan = float(np.clip(rawSpan / 18.0, 0.0, 1.0)), max(6.0, rawSpan)
    beatStarts = np.array([s[0] for s in beatSpans[: maxBeatIdx + 1]], dtype=np.float64)
    isMultiInst = (not isTwoHandPiano) and nPresetInstruments > 1
    isTopVoice = flagTopVoiceFn(ergNotes, isMultiInst=isMultiInst)
    breakBeats = set(suddenBeats) | {m * bpb for m in suddenBars}
    postIdx = indexPosteriorsByPitch(stateTensor.posteriors) if (stateTensor is not None and stateTensor.posteriors) else None
    mixerDyns = mixerSolution.instrumentDynamics if mixerSolution is not None else None

    finalNotes: list[NoteEvent] = []
    for idxN, n in enumerate(ergNotes):
        kBeat = _noteBeatIndex(n.onsetSec, beatStarts, beatSpans, maxBeatIdx)
        mI = max(0, min(nBarsSafe - 1, kBeat // bpb))
        bT0, bT1 = beatSpans[kBeat]
        frac = float(np.clip((n.onsetSec - bT0) / max(0.05, bT1 - bT0), 0.0, 1.0))
        nxtK = min(maxBeatIdx, kBeat + 1)
        eDb = float(smoothBeatRmsDb[kBeat]) if nxtK in breakBeats else float((1.0 - frac) * smoothBeatRmsDb[kBeat] + frac * smoothBeatRmsDb[nxtK])
        phiDelta = 2.5 * math.sin(float(phisArr[mI])) if mI < len(phisArr) else 0.0
        voicingDelta = _noteVoicingDelta(n.instrumentId, isTopVoice[idxN], isTwoHandPiano)
        barDyn = printedBarDyns[mI] if mI < len(printedBarDyns) else n.dynamic
        finalNotes.append(_blendSingleNoteVelocity(
            n, eDb, bP06, relSpan, spanTrust, phiDelta, voicingDelta, barDyn, isMultiInst, mixerDyns, postIdx,
        ))
    return finalNotes


def _buildAlignedPosteriorProxy(
    origNotes: list[NoteEvent],
    ergNotes: list[NoteEvent],
    stateTensor: StateTensor | None,
) -> StateTensor | None:
    """Preserve posterior velocity matching after ergonomics octave shifts without mutating `stateTensor`."""
    if stateTensor is None or not stateTensor.posteriors or not origNotes or not ergNotes:
        return stateTensor
    origByKey = {(n.midiPitch, round(float(n.onsetSec), 3)) for n in origNotes}
    shifted = [n for n in ergNotes if (n.midiPitch, round(float(n.onsetSec), 3)) not in origByKey]
    if not shifted:
        return stateTensor

    postIdx = indexPosteriorsByPitch(stateTensor.posteriors)
    extra = []
    for n in shifted:
        if matchPosteriorRecord(n.midiPitch, float(n.onsetSec), postIdx) is not None:
            continue
        for delta in (-12, 12, -24, 24):
            rec = matchPosteriorRecord(n.midiPitch + delta, float(n.onsetSec), postIdx)
            if rec is not None:
                extra.append(replace(rec, midiPitch=n.midiPitch, onsetSec=float(n.onsetSec)))
                break
    if not extra:
        return stateTensor
    return SimpleNamespace(posteriors=list(stateTensor.posteriors) + extra)  # type: ignore[return-value]
