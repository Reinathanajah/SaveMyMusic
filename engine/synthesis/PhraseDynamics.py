from __future__ import annotations

import math
from collections.abc import Callable

import librosa
import numpy as np

from engine.conductor.RoutingPolicy import planFeatureRouting
from engine.Schema import DYNAMICS_ORDER_8, InstrumentationPreset, NoteEvent, PedalEvent
from engine.structure.BarGridSSOT import interpBeatTime, resolveBeatStepForMeter
from engine.structure.BeatTracker import mapTimeToFractionalBeat

_DYN_LEVELS: tuple[str, ...] = DYNAMICS_ORDER_8
_MAX_RANK: int = len(_DYN_LEVELS) - 1
_DEFAULT_RANK: int = _DYN_LEVELS.index("mf")
_ACTIVE_RMS_FLOOR: float = 5e-4  # ~-66 dBFS (above -86 dBFS noise floor)
_ABSOLUTE_REF_FLOOR_DB: float = -18.5  # Concert-headroom anchor for polyphonic/ensemble renders
_SOLO_MELODIC_REF_FLOOR_DB: float = -22.5  # Monophonic solo instruments sit ~4 dB below 10-finger piano chords


def _roundHalfUp(val: float) -> int:
    """Deterministic round-half-up quantization (avoids Python banker's rounding bias)."""
    return int(math.floor(float(val) + 0.5))


def _clampRank(val: float) -> int:
    return max(0, min(_MAX_RANK, _roundHalfUp(val)))


def _rmsWindowAndHop(sampleRate: int) -> tuple[int, int]:
    """Scale RMS window (~46.4 ms) and hop (~11.6 ms) linearly with `sampleRate`."""
    if isinstance(sampleRate, bool) or sampleRate <= 0:
        raise ValueError(f"sampleRate must be int > 0 (not bool), got {sampleRate!r}")
    frameLen = max(256, int(round(0.0464399 * sampleRate)))
    hopLen = max(64, int(round(0.01160998 * sampleRate)))
    return frameLen, hopLen


def _toMonoFiniteAudio(audio: np.ndarray) -> np.ndarray:
    """Fold 1D or stereo `(2, N)` / `(N, 2)` audio to finite 1D `float64`; fail-loud on NaN/Inf."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("audio contains non-finite values (NaN or Inf)")
    if arr.ndim == 2:
        return np.mean(arr, axis=1) if (arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]) else np.mean(arr, axis=0)
    return arr.reshape(-1)


def _validateBeatTimes(beatTimesSec: list[float] | None) -> list[float]:
    bts: list[float] = []
    prevBt: float | None = None
    for bt in beatTimesSec or ():
        if isinstance(bt, bool) or not math.isfinite(bt):
            raise ValueError(f"beatTimesSec must contain finite floats, got {bt!r}")
        btF = float(bt)
        if prevBt is not None and btF < prevBt:
            raise ValueError(f"beatTimesSec must be monotonically non-decreasing, got {btF} after {prevBt}")
        bts.append(btF)
        prevBt = btF
    return bts


def _makeBarIndexFn(
    beatTimesSec: list[float] | None,
    tempoBpm: float,
    timeSigNum: int,
    timeSigDen: int,
) -> Callable[[float], int]:
    """Return `tSec -> 0-based bar index` using `BarGridSSOT` compound/odd meter stepping."""
    if isinstance(tempoBpm, bool) or not math.isfinite(tempoBpm) or tempoBpm <= 0.0:
        raise ValueError(f"tempoBpm must be finite and > 0, got {tempoBpm!r}")
    bts = _validateBeatTimes(beatTimesSec)
    useDynBeats = len(bts) >= 2
    spb = 60.0 / max(20.0, float(tempoBpm))
    stepBeats = resolveBeatStepForMeter(timeSigNum, timeSigDen, bts, spb, None)

    def _noteBarIdx(tSec: float) -> int:
        if not math.isfinite(tSec):
            raise ValueError(f"Non-finite note timestamp: {tSec!r}")
        b = mapTimeToFractionalBeat(tSec, bts, tempoBpm) if useDynBeats else max(0.0, tSec / spb)
        return max(0, int(b // stepBeats))

    return _noteBarIdx


def _barTimeSpan(
    bIdx: int,
    bts: list[float],
    spb: float,
    stepBeats: float,
) -> tuple[float, float]:
    """Compute canonical `[barStartSec, barEndSec]` for 0-based bar index `bIdx`."""
    if len(bts) >= 2:
        t0 = interpBeatTime(bts, bIdx * stepBeats, spb)
        t1 = interpBeatTime(bts, (bIdx + 1) * stepBeats, spb)
        return t0, max(t0 + 0.05, t1)
    barDur = stepBeats * spb
    return bIdx * barDur, (bIdx + 1) * barDur


def _globalRmsDb(audio: np.ndarray, sampleRate: int = 44100) -> tuple[bool, np.ndarray, float]:
    """Sample-rate-scaled mono RMS dB envelope (reflect-padded) plus active p95 reference."""
    frameLen, hopLen = _rmsWindowAndHop(sampleRate)
    mono = _toMonoFiniteAudio(audio)
    if len(mono) < frameLen or float(np.max(np.abs(mono))) < _ACTIVE_RMS_FLOOR:
        return False, np.zeros(1, dtype=np.float64), -66.0
    rms = librosa.feature.rms(
        y=mono.astype(np.float32, copy=False),
        frame_length=frameLen,
        hop_length=hopLen,
        center=True,
        pad_mode="reflect",
    )[0].astype(np.float64)
    rmsDb = 20.0 * np.log10(np.maximum(rms, 1e-7))
    activeDb = rmsDb[rms >= _ACTIVE_RMS_FLOOR]
    if len(activeDb) == 0:
        return False, np.zeros(1, dtype=np.float64), -66.0
    refPeakDb = float(np.percentile(activeDb, 95)) if len(activeDb) >= 8 else float(np.max(activeDb))
    return True, rmsDb, refPeakDb


def _collectActiveBarRmsFrames(
    bNotes: list[NoteEvent],
    rmsDb: np.ndarray,
    sampleRate: int,
    hopLen: int,
    barStartSec: float | None,
    barEndSec: float | None,
) -> np.ndarray:
    """Collect RMS dB frames strictly inside `[barStartSec, barEndSec]` overlapping active notes."""
    nFrames = len(rmsDb)
    mask = np.zeros(nFrames, dtype=bool)
    for n in bNotes:
        t0 = float(n.onsetSec) if barStartSec is None else max(barStartSec, float(n.onsetSec))
        t1 = float(n.offsetSec) if barEndSec is None else min(barEndSec, float(n.offsetSec))
        if t1 <= t0:
            t1 = t0 + (hopLen / float(sampleRate))
        f0 = int(round(t0 * sampleRate / hopLen))
        f1 = max(f0 + 1, int(round(t1 * sampleRate / hopLen)))
        if f0 >= nFrames or f1 <= 0:
            continue
        mask[max(0, f0) : min(nFrames, f1)] = True
    return rmsDb[mask]


def _extractUnaCordaSpans(pedals: list[PedalEvent] | None) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    for p in pedals or ():
        if p.pedalType == "una_corda" or int(p.ccNumber) == 67:
            s0 = float(p.startSec)
            e0 = float(p.endSec)
            if math.isfinite(s0) and math.isfinite(e0) and e0 > s0:
                spans.append((s0, e0))
    spans.sort()
    return spans


def _isBarUnderUnaCorda(bNotes: list[NoteEvent], unaSpans: list[tuple[float, float]]) -> bool:
    if not unaSpans or not bNotes:
        return False
    covered = sum(
        1
        for n in bNotes
        if any(s0 - 0.04 <= float(n.onsetSec) <= e0 + 0.04 for s0, e0 in unaSpans)
    )
    return covered >= max(1, (len(bNotes) + 1) // 2)


def _barMeanPolyphony(bNotes: list[NoteEvent]) -> float:
    if len(bNotes) <= 1:
        return float(len(bNotes))
    ordered = sorted(float(n.onsetSec) for n in bNotes)
    clusters = 1
    anchor = ordered[0]
    for t in ordered[1:]:
        if (t - anchor) > 0.04:
            clusters += 1
            anchor = t
    return float(len(bNotes)) / float(max(1, clusters))


def _blendRmsAndVelocityRank(rmsRank: float, velRank: float) -> float:
    """Symmetric RMS-velocity rank blend guarding both velocity overshoot and AGC-lifted quiet strikes."""
    if rmsRank <= 3.0 and velRank >= rmsRank + 2.0:
        velWeight = 0.12
    elif velRank <= 3.5 and rmsRank >= velRank + 1.4:
        velWeight = 0.62
    elif rmsRank >= 6.4 and velRank <= 5.0:
        velWeight = 0.50
    else:
        velWeight = 0.28
    return (1.0 - velWeight) * rmsRank + velWeight * velRank


def _barRawRank(
    bNotes: list[NoteEvent],
    rmsDb: np.ndarray,
    refPeakDb: float,
    hasAudio: bool,
    hasVelRange: bool,
    sampleRate: int,
    barStartSec: float | None = None,
    barEndSec: float | None = None,
    isMultiInstrument: bool = False,
    hopLen: int | None = None,
    refFloorDb: float = _ABSOLUTE_REF_FLOOR_DB,
    unaCordaActive: bool = False,
) -> float:
    """Raw 8-level loudness rank `[0..7]` (`ppp..fff`) clipped to bar bounds & active note frames."""
    effHopLen = _rmsWindowAndHop(sampleRate)[1] if hopLen is None else hopLen
    rmsRank: float | None = None
    if hasAudio and len(rmsDb) > 0:
        activeFrames = _collectActiveBarRmsFrames(bNotes, rmsDb, sampleRate, effHopLen, barStartSec, barEndSec)
        if len(activeFrames) > 0:
            barDb = float(np.percentile(activeFrames, 85))
            effectiveRefDb = max(float(refPeakDb), float(refFloorDb))
            relDb = barDb - effectiveRefDb
            # Map [-24.5 dB .. 0.0 dB] -> [0.0 (ppp) .. 7.0 (fff)] (3.5 dB/rank)
            rmsRank = float(np.clip((relDb + 24.5) / 3.5, 0.0, float(_MAX_RANK)))

    rawVels = [int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity) for n in bNotes]
    hasNonDefaultMultiVel = isMultiInstrument and any(v != 80 for v in rawVels)
    if not rawVels or (not hasVelRange and not hasNonDefaultMultiVel):
        base = rmsRank if rmsRank is not None else float(_DEFAULT_RANK)
        return max(0.0, base - (1.5 if unaCordaActive else 0.0))

    bVel = float(np.percentile(rawVels, 75))
    velRank = float(np.clip((bVel - 20.0) / 14.0, 0.0, float(_MAX_RANK)))
    if rmsRank is None or isMultiInstrument:
        return max(0.0, velRank - (1.5 if unaCordaActive else 0.0))
    blended = _blendRmsAndVelocityRank(rmsRank, velRank)
    if velRank <= 3.4 and rmsRank >= velRank + 1.4 and _barMeanPolyphony(bNotes) <= 1.25:
        blended -= 0.75
    if unaCordaActive:
        blended -= 1.5
        if velRank <= 3.6:
            blended = min(blended, 2.4)
    return float(np.clip(blended, 0.0, float(_MAX_RANK)))


def _smoothOpeningBars(activeBars: list[int], rawRanks: dict[int, float]) -> None:
    """Smooth true opening Bars 0 & 1 only when nearly flat (never crush opening crescendos or mid-piece entries)."""
    if len(activeBars) < 2 or activeBars[0] != 0 or activeBars[1] != 1:
        return
    r0 = rawRanks[0]
    r1 = rawRanks[1]
    if abs(r0 - r1) > 0.75:
        return
    if len(activeBars) >= 3 and activeBars[2] == 2:
        r2 = rawRanks[2]
        if (r2 - r1) * (r1 - r0) > 0.0 and abs(r2 - r0) >= 1.2:
            return
    avgOpen = 0.5 * (r0 + r1)
    rawRanks[0] = avgOpen
    rawRanks[1] = avgOpen


def _nextBarSupports(activeBars: list[int], rawRanks: dict[int, float], pos: int, curRank: int, target: int) -> bool:
    """True only when the IMMEDIATELY contiguous next bar (`bIdx + 1`) moves in the same direction."""
    if pos + 1 >= len(activeBars) or activeBars[pos + 1] != activeBars[pos] + 1:
        return False
    nxtT = _clampRank(rawRanks[activeBars[pos + 1]])
    return (nxtT - curRank) * (target - curRank) > 0


def _hysteresisRanks(activeBars: list[int], rawRanks: dict[int, float]) -> dict[int, int]:
    """
    Phrase-level 8-level hysteresis smoothing:
      - Resets cleanly after >= 2-bar rest gaps (`bIdx - prevBar > 2`).
      - Preserves smooth 1-rank-per-bar crescendos/diminuendos and final-bar cadence shifts.
      - Accepts subito >= 2-rank jumps while damping alternating 1-bar ping-pong (`[p, f, p, f]`).
    """
    out: dict[int, int] = {}
    curRank: int | None = None
    lastChangeBar = -10
    prevBar: int | None = None
    nAct = len(activeBars)

    for pos, bIdx in enumerate(activeBars):
        target = _clampRank(rawRanks[bIdx])
        isLast = pos == nAct - 1
        if curRank is None or (prevBar is not None and (bIdx - prevBar) > 2):
            curRank = target
            lastChangeBar = bIdx
        else:
            delta = abs(target - curRank)
            barsSince = bIdx - lastChangeBar
            supported = _nextBarSupports(activeBars, rawRanks, pos, curRank, target)
            if delta >= 2 and (supported or isLast):
                curRank = target
                lastChangeBar = bIdx
            elif delta == 1 and (supported or barsSince >= 3 or (isLast and barsSince >= 1)):
                curRank = target
                lastChangeBar = bIdx
        out[bIdx] = curRank
        prevBar = bIdx
    return out


def _groupVelRange(barsDict: dict[int, list[NoteEvent]]) -> bool:
    """True when this instrument/group carries genuine per-note velocity variance."""
    vels = [
        int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
        for bNotes in barsDict.values()
        for n in bNotes
    ]
    if len(vels) < 2:
        return False
    arr = np.asarray(vels, dtype=np.float64)
    return float(np.std(arr)) >= 6.0 or (float(np.percentile(arr, 95)) - float(np.percentile(arr, 5))) >= 16.0


def _solveGroupBarDynamics(
    barsDict: dict[int, list[NoteEvent]],
    rmsDb: np.ndarray,
    refPeakDb: float,
    hasAudio: bool,
    sampleRate: int,
    hopLen: int,
    bts: list[float],
    spb: float,
    stepBeats: float,
    isMultiInstrument: bool,
    refFloorDb: float = _ABSOLUTE_REF_FLOOR_DB,
    unaCordaSpans: list[tuple[float, float]] | None = None,
) -> dict[int, int]:
    """Compute hysteresis-smoothed 8-level bar ranks for one logical instrument group."""
    activeBars = sorted(barsDict.keys())
    grpHasVel = _groupVelRange(barsDict)
    rawRanks: dict[int, float] = {}
    for bIdx in activeBars:
        bStart, bEnd = _barTimeSpan(bIdx, bts, spb, stepBeats)
        unaActive = bool(unaCordaSpans) and _isBarUnderUnaCorda(barsDict[bIdx], unaCordaSpans)
        rawRanks[bIdx] = _barRawRank(
            barsDict[bIdx], rmsDb, refPeakDb, hasAudio, grpHasVel, sampleRate,
            barStartSec=bStart, barEndSec=bEnd, isMultiInstrument=isMultiInstrument,
            hopLen=hopLen, refFloorDb=refFloorDb, unaCordaActive=unaActive,
        )
    _smoothOpeningBars(activeBars, rawRanks)
    return _hysteresisRanks(activeBars, rawRanks)


def _instrumentGroupKey(instId: str, hasGrandPiano: bool) -> str:
    return "piano_grand" if (hasGrandPiano and instId in {"piano_rh", "piano_lh"}) else instId


def _activeDynamicSpanDb(rmsDb: np.ndarray, refPeakDb: float) -> float:
    activeDb = rmsDb[rmsDb > -66.0]
    if len(activeDb) < 8:
        return 0.0
    return max(0.0, float(refPeakDb) - float(np.percentile(activeDb, 10)))


def _resolveEffectiveRefFloorDb(
    baseFloorDb: float,
    refPeakDb: float,
    rmsDb: np.ndarray,
    hasAudio: bool,
) -> float:
    """Relax absolute dBFS floor for wide-dynamic-range recordings mastered quietly while protecting flat quiet pieces."""
    if not hasAudio or refPeakDb >= baseFloorDb:
        return baseFloorDb
    spanDb = _activeDynamicSpanDb(rmsDb, refPeakDb)
    if spanDb <= 12.0:
        return baseFloorDb
    spanTrust = float(np.clip((spanDb - 12.0) / 6.0, 0.0, 1.0))
    targetFloor = min(baseFloorDb, float(refPeakDb) + 2.0)
    return baseFloorDb - spanTrust * max(0.0, baseFloorDb - targetFloor)


def estimatePhraseDynamics(
    notes: list[NoteEvent],
    audio: np.ndarray,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
    tempoBpm: float = 100.0,
    timeSigNum: int = 4,
    timeSigDen: int = 4,
    beatTimesSec: list[float] | None = None,
    pedals: list[PedalEvent] | None = None,
) -> list[NoteEvent]:
    """
    Gate 4 Global Phrase-Level Dynamic Estimator (`ppp..fff`, SSOT `DYNAMICS_ORDER_8`):
      - Sample-rate-scaled mono RMS envelope with hybrid absolute anchor (quiet pieces stay soft).
      - Clamps each bar strictly to `[barStartSec, barEndSec]` over active-note frames only.
      - Respects soft-pedal (`una corda`, CC67) attenuation and guards AGC-lifted sparse piano openings.
      - Isolates orchestral parts from mix-RMS bleed.
    """
    instIds = list(dict.fromkeys(i.id for i in preset.instruments))
    if not notes:
        return []

    bts = list(beatTimesSec or ())
    noteBarIdx = _makeBarIndexFn(bts, tempoBpm, timeSigNum, timeSigDen)
    spb = 60.0 / max(20.0, float(tempoBpm))
    stepBeats = resolveBeatStepForMeter(timeSigNum, timeSigDen, bts, spb, None)
    _, hopLen = _rmsWindowAndHop(sampleRate)

    hasGrandPiano = {"piano_rh", "piano_lh"}.issubset(set(instIds))
    isMultiInstrument = len({_instrumentGroupKey(i, hasGrandPiano) for i in instIds}) >= 2
    unaSpans = _extractUnaCordaSpans(pedals)

    noteBars = [(n, _instrumentGroupKey(n.instrumentId, hasGrandPiano), noteBarIdx(n.onsetSec)) for n in notes]
    groupBarNotes: dict[str, dict[int, list[NoteEvent]]] = {}
    for n, gk, bIdx in noteBars:
        groupBarNotes.setdefault(gk, {}).setdefault(bIdx, []).append(n)

    skipMixRms = isMultiInstrument and all(_groupVelRange(bd) for bd in groupBarNotes.values())
    if skipMixRms:
        _toMonoFiniteAudio(audio)
        hasAudio = False
        rmsDb = np.zeros(1, dtype=np.float64)
        refPeakDb = -66.0
    else:
        hasAudio, rmsDb, refPeakDb = _globalRmsDb(audio, sampleRate=sampleRate)

    isSoloMelodic = planFeatureRouting(preset).ensembleTier == "tier_1a_solo_melodic"
    baseFloorDb = _SOLO_MELODIC_REF_FLOOR_DB if isSoloMelodic else _ABSOLUTE_REF_FLOOR_DB
    refFloorDb = _resolveEffectiveRefFloorDb(baseFloorDb, refPeakDb, rmsDb, hasAudio)

    groupBarDyn: dict[tuple[str, int], str] = {}
    for gk, barsDict in groupBarNotes.items():
        grpUna = unaSpans if (gk == "piano_grand" or gk.startswith("piano")) else None
        ranks = _solveGroupBarDynamics(
            barsDict, rmsDb, refPeakDb, hasAudio, sampleRate, hopLen, bts, spb, stepBeats,
            isMultiInstrument, refFloorDb=refFloorDb, unaCordaSpans=grpUna,
        )
        for bIdx, rank in ranks.items():
            groupBarDyn[(gk, bIdx)] = _DYN_LEVELS[rank]

    return [n.model_copy(update={"dynamic": groupBarDyn.get((gk, bIdx), "mf")}) for n, gk, bIdx in noteBars]
