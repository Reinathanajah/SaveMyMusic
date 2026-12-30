from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import hashlib
import math
from typing import Any

import numpy as np

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.coupled.StateTensor import normalizeCalibratedS0
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import InstrumentationPreset, NoteEvent
from engine.spectral.HotSpectralDB import MIDI_MIN_88, HotSpectralDB
from engine.synthesis.BusModels import (
    FrozenBarNuisanceState, RobConfig, RobGateVerdict, RobLoopResult, resolveInstrumentPitchBounds,
)
from engine.synthesis.BusPhysics import _midiToCqtBin, evaluateFrozenNuisanceResidual

_SUSTAINED_ARCHETYPES: frozenset[str] = frozenset(("bowed_strings", "sustained_winds", "vocal"))


def _effVelocity(note: NoteEvent) -> int:
    return int(note.rawVelocity) if note.rawVelocity is not None else int(note.velocity)


def hashBarNotes(notes: list[NoteEvent]) -> str:
    """Deterministic canonical SHA-256 digest of a bar's acoustically active note set."""
    rows = sorted(
        (
            n.instrumentId, int(n.midiPitch), round(float(n.onsetSec), 3),
            round(float(n.offsetSec), 3), _effVelocity(n), int(n.voice), str(n.articulation),
        )
        for n in notes
    )
    payload = "|".join(f"{i}:{p}:{a:.3f}:{b:.3f}:{v}:{vc}:{ar}" for i, p, a, b, v, vc, ar in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _noteS0Lookup(
    note: NoteEvent,
    s0ByNoteKey: dict[tuple[int, int], float] | None,
) -> float | None:
    """Lookup un-gated Pass-1 Semi-CRF score `S_0` by nearest `25 ms` bucket `(midiPitch, round(onsetSec / 0.025))`."""
    if not s0ByNoteKey:
        return None
    exact = float(note.onsetSec) / 0.025
    center = int(round(exact))
    candidates = sorted((center, center - 1, center + 1), key=lambda b: abs(float(b) - exact))
    for bucket in candidates:
        val = s0ByNoteKey.get((int(note.midiPitch), bucket))
        if val is not None:
            return float(val)
    return None


def _accumulateInBarFluxSupport(
    barNotes: list[NoteEvent], barStartSec: float, barEndSec: float, dt: float, obsFlux: np.ndarray,
) -> tuple[np.ndarray, float, int]:
    predMask = np.zeros_like(obsFlux, dtype=np.float32)
    tLen = obsFlux.shape[1]
    refFlux = max(1e-3, 0.15 * (float(np.max(obsFlux)) if obsFlux.size > 0 else 0.0))
    supportSum, inBarCount = 0.0, 0
    for n in barNotes:
        onset = float(n.onsetSec)
        if onset < barStartSec - 2.0 * dt or onset > barEndSec + 2.0 * dt:
            continue
        inBarCount += 1
        pIdx = int(n.midiPitch) - MIDI_MIN_88
        if not (0 <= pIdx < obsFlux.shape[0]):
            continue
        fRel = int(round((onset - barStartSec) / dt))
        lo, hi = max(0, fRel - 2), min(tLen, fRel + 3)
        if lo < hi:
            velW = min(1.0, max(0.05, (float(_effVelocity(n)) / 64.0) ** 0.7))
            predMask[pIdx, lo:hi] = np.maximum(predMask[pIdx, lo:hi], np.float32(velW))
            supportSum += min(1.0, float(np.max(obsFlux[pIdx, lo:hi])) / refFlux)
    return predMask, supportSum, inBarCount


def computeMicroFluxResidual(
    barNotes: list[NoteEvent], barStartSec: float, barEndSec: float, hotDb: HotSpectralDB,
) -> float:
    """Compute smooth symmetric `[0, 1]` `5.805 ms` micro-flux residual across in-bar note onsets."""
    dt = float(hotDb.microFrameDurationSec)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"microFrameDurationSec must be positive and finite, got {dt!r}")
    if not math.isfinite(float(barStartSec)) or not math.isfinite(float(barEndSec)) or float(barEndSec) <= float(barStartSec):
        raise ValueError(f"Invalid bar span: [{barStartSec}, {barEndSec}]")
    nMicro = hotDb.pitchAttackFlux.shape[1]
    if nMicro < 2:
        return 0.0
    m0 = max(0, min(nMicro - 1, int(round(barStartSec / dt))))
    m1 = max(m0 + 1, min(nMicro, int(round(barEndSec / dt))))
    obsFlux = hotDb.pitchAttackFlux[:, m0:m1]
    if not np.all(np.isfinite(obsFlux)):
        raise ValueError("hotDb.pitchAttackFlux contains non-finite values (NaN or Inf)")

    obsNorm = float(np.linalg.norm(obsFlux))
    obsWeight = obsNorm / (obsNorm + 1e-4)
    if not barNotes:
        return float(np.clip(obsWeight, 0.0, 1.0))

    predMask, supportSum, inBarCount = _accumulateInBarFluxSupport(barNotes, barStartSec, barEndSec, dt, obsFlux)
    explained = float(np.linalg.norm(obsFlux * predMask))
    rMiss = obsWeight * (1.0 - explained / (obsNorm + 1e-9))
    rFp = 0.0 if inBarCount == 0 else (1.0 - supportSum / float(inBarCount))
    rSym = 0.5 * rMiss + (1.0 - 0.5 * obsWeight) * rFp
    return float(np.clip(rSym, 0.0, 1.0))


def computeJRob(
    barNotes: list[NoteEvent], barStartSec: float, barEndSec: float, rCqtFrozen: float,
    hotDb: HotSpectralDB, s0ByNoteKey: dict[tuple[int, int], float] | None, robCfg: RobConfig,
    s0Temperature: float = 1.0, s0Bias: float = 0.0,
    nBaselineNotes: int | None = None, archetype: str = "hammered_plucked_poly",
) -> float:
    """Frozen-Nuisance ROB objective with fixed baseline denominator & sustained-archetype flux scaling."""
    if not math.isfinite(float(rCqtFrozen)):
        raise ValueError(f"rCqtFrozen must be finite, got {rCqtFrozen!r}")
    tDur = max(0.25, float(barEndSec - barStartSec))
    rFlux = computeMicroFluxResidual(barNotes, barStartSec, barEndSec, hotDb)
    mdlTerm = float(robCfg.lambdaMdl) * (float(len(barNotes)) / tDur)
    s0Sum = 0.0
    if s0ByNoteKey:
        for n in barNotes:
            sVal = _noteS0Lookup(n, s0ByNoteKey)
            if sVal is not None:
                if not math.isfinite(float(sVal)):
                    raise ValueError(f"Non-finite S_0 score {sVal!r} for midi={n.midiPitch}")
                sCal = normalizeCalibratedS0(float(sVal), s0Temperature=s0Temperature, s0Bias=s0Bias)
                s0Sum += float(np.clip(sCal, -12.0, 12.0))
    tauScale = max(1.0, float(robCfg.tauS0Floor))
    denomNotes = float(max(1, int(nBaselineNotes))) if nBaselineNotes is not None else float(max(1, len(barNotes)))
    effLamFlux = float(robCfg.lambdaFlux) * (0.25 if archetype in _SUSTAINED_ARCHETYPES else 1.0)
    crfTerm = float(robCfg.lambdaCrf) * (s0Sum / (tauScale * denomNotes))
    return float(rCqtFrozen) + effLamFlux * rFlux + mdlTerm - crfTerm


def _notesMatchForDiff(bn: NoteEvent, sn: NoteEvent, tolSec: float) -> bool:
    return (
        bn.instrumentId == sn.instrumentId
        and bn.midiPitch == sn.midiPitch
        and int(bn.voice) == int(sn.voice)
        and abs(float(bn.onsetSec) - float(sn.onsetSec)) <= tolSec
        and abs(float(bn.offsetSec) - float(sn.offsetSec)) <= tolSec
        and abs(_effVelocity(bn) - _effVelocity(sn)) <= 4
    )


def _diffBarNotes(
    baseNotes: list[NoteEvent],
    specNotes: list[NoteEvent],
    tolSec: float = 0.035,
) -> tuple[list[NoteEvent], list[NoteEvent]]:
    """Return `(deltaPlus, deltaMinus)` matched 1-to-1 by nearest onset with inst/offset/vel/voice parity."""
    pairs: list[tuple[float, int, int]] = []
    for si, sn in enumerate(specNotes):
        for bi, bn in enumerate(baseNotes):
            if _notesMatchForDiff(bn, sn, tolSec):
                pairs.append((abs(float(bn.onsetSec) - float(sn.onsetSec)), bi, si))
    pairs.sort(key=lambda t: (t[0], t[1], t[2]))
    usedBase: set[int] = set()
    usedSpec: set[int] = set()
    for _, bi, si in pairs:
        if bi not in usedBase and si not in usedSpec:
            usedBase.add(bi)
            usedSpec.add(si)
    deltaPlus = [sn for si, sn in enumerate(specNotes) if si not in usedSpec]
    deltaMinus = [bn for bi, bn in enumerate(baseNotes) if bi not in usedBase]
    return deltaPlus, deltaMinus


def _localNarrowbandError(
    note: NoteEvent,
    barStartSec: float,
    vObsBar: np.ndarray,
    vHatBar: np.ndarray,
    cqtCfg: CQTConfig,
    weights: np.ndarray | None = None,
) -> float:
    """Measure codec-weighted `[t_on - 15ms, t_on + 45ms]` `(f0, 2f0, 3f0)` narrowband L2 residual."""
    F, tBar = vObsBar.shape
    if tBar <= 0:
        return float("nan")
    fsec = cqtCfg.frameDurationSec
    f0 = max(0, min(tBar - 1, int(round((note.onsetSec - 0.015 - barStartSec) / fsec))))
    f1 = max(f0 + 1, min(tBar, int(round((note.onsetSec + 0.045 - barStartSec) / fsec)) + 1))
    baseBin = _midiToCqtBin(note.midiPitch, cqtCfg)
    bins = sorted(
        {
            hb + off
            for mult in (1, 2, 3)
            for hb in (int(round(baseBin + cqtCfg.binsPerOctave * math.log2(mult))),)
            for off in (-1, 0, 1)
            if 0 <= hb + off < F
        }
    )
    if not bins:
        return 0.0
    diff = vObsBar[bins, f0:f1] - vHatBar[bins, f0:f1]
    if weights is not None:
        diff = np.asarray(weights, dtype=np.float64)[bins, None] * diff
    return float(np.linalg.norm(diff))


def _passesAddOnsetOrTonalGate(note: NoteEvent, hotDb: HotSpectralDB, robCfg: RobConfig, archetype: str) -> tuple[bool, str]:
    if archetype in _SUSTAINED_ARCHETYPES and hasattr(hotDb, "pitchTonalMetrics"):
        _, steadySnr, _ = hotDb.pitchTonalMetrics(note.midiPitch, note.onsetSec, note.offsetSec, archetype=archetype)
        if not math.isfinite(float(steadySnr)) or float(steadySnr) < 8.0:
            return False, f"g2_add_low_steady_snr(midi={note.midiPitch},snr={steadySnr})"
        return True, ""
    atkJump = float(hotDb.pitchAttackJumpDb(note.midiPitch, note.onsetSec))
    if not math.isfinite(atkJump) or atkJump < float(robCfg.tauFluxDb):
        return False, f"g2_add_low_flux(midi={note.midiPitch},jump={atkJump})"
    return True, ""


def _checkGate2AddNote(
    note: NoteEvent, barStartSec: float, vObsBar: np.ndarray, vHatBase: np.ndarray, vHatSpec: np.ndarray,
    hotDb: HotSpectralDB, cqtCfg: CQTConfig, s0ByNoteKey: dict[tuple[int, int], float] | None,
    robCfg: RobConfig, weights: np.ndarray | None = None, s0Temperature: float = 1.0, s0Bias: float = 0.0,
    archetype: str = "hammered_plucked_poly",
) -> tuple[bool, str]:
    errBase = _localNarrowbandError(note, barStartSec, vObsBar, vHatBase, cqtCfg, weights=weights)
    errSpec = _localNarrowbandError(note, barStartSec, vObsBar, vHatSpec, cqtCfg, weights=weights)
    if not (math.isfinite(errBase) and math.isfinite(errSpec)) or errSpec >= errBase - 1e-5:
        return False, f"g2_add_narrowband_no_drop(midi={note.midiPitch})"
    okAtk, msgAtk = _passesAddOnsetOrTonalGate(note, hotDb, robCfg, archetype)
    if not okAtk:
        return False, msgAtk
    s0Val = _noteS0Lookup(note, s0ByNoteKey)
    if s0Val is not None:
        if not math.isfinite(float(s0Val)):
            return False, f"g2_add_s0_below_floor(midi={note.midiPitch},s0={s0Val})"
        s0Cal = normalizeCalibratedS0(float(s0Val), s0Temperature=s0Temperature, s0Bias=s0Bias)
        if s0Cal <= -float(robCfg.tauS0Floor):
            return False, f"g2_add_s0_below_floor(midi={note.midiPitch},s0={s0Cal})"
    return True, ""


def _checkGate2Narrowband(
    deltaPlus: list[NoteEvent], deltaMinus: list[NoteEvent], barStartSec: float,
    vObsBar: np.ndarray, vHatBase: np.ndarray, vHatSpec: np.ndarray, hotDb: HotSpectralDB,
    cqtCfg: CQTConfig, s0ByNoteKey: dict[tuple[int, int], float] | None, robCfg: RobConfig,
    weights: np.ndarray | None = None, s0Temperature: float = 1.0, s0Bias: float = 0.0,
    archetype: str = "hammered_plucked_poly",
) -> tuple[bool, str]:
    """Gate G2: Per-changed-note codec-weighted narrowband, micro-flux/tonal, `S_0` floor, `f_bw` & silent-pitch immunity."""
    extrapSet = set(robCfg.extrapolatedPitches)
    for n in deltaPlus:
        ok, msg = _checkGate2AddNote(
            n, barStartSec, vObsBar, vHatBase, vHatSpec, hotDb, cqtCfg, s0ByNoteKey, robCfg,
            weights=weights, s0Temperature=s0Temperature, s0Bias=s0Bias, archetype=archetype,
        )
        if not ok:
            return False, msg
    for n in deltaMinus:
        if int(n.midiPitch) in extrapSet:
            return False, f"g2_delete_extrapolated_exempt(midi={n.midiPitch})"
        f0Hz = 440.0 * (2.0 ** ((float(n.midiPitch) - 69.0) / 12.0))
        if f0Hz > float(robCfg.codecBandwidthHz):
            return False, f"g2_delete_above_codec_fbw(midi={n.midiPitch},f0={f0Hz:.0f}Hz)"
        errBase = _localNarrowbandError(n, barStartSec, vObsBar, vHatBase, cqtCfg, weights=weights)
        errSpec = _localNarrowbandError(n, barStartSec, vObsBar, vHatSpec, cqtCfg, weights=weights)
        if not (math.isfinite(errBase) and math.isfinite(errSpec)) or errSpec > errBase + 1e-5:
            return False, f"g2_delete_narrowband_regressed(midi={n.midiPitch})"
    return True, ""


def _isSingleArpeggiateRoll(activeNotes: list[NoteEvent]) -> bool:
    ornIds = {b.ornamentId for b in activeNotes if b.ornamentId is not None}
    return len(ornIds) == 1 and all(b.ornamentId in ornIds for b in activeNotes)


def _handSoundingMetrics(notes: list[NoteEvent], handId: str, maxSpan: int) -> tuple[int, int, int, int]:
    """Return `(maxFingers, maxSpanSemitones, wideEventCount, overFiveCount)` across simultaneous & held notes."""
    handNotes = sorted((n for n in notes if n.instrumentId == handId), key=lambda x: x.onsetSec)
    maxFingers, maxSpanFound, wideEvents, overFive = 0, 0, 0, 0
    for a in handNotes:
        t = float(a.onsetSec)
        activeNotes = [
            b for b in handNotes
            if abs(float(b.onsetSec) - t) <= 0.035 or (float(b.onsetSec) <= t < float(b.offsetSec) - 0.005)
        ]
        active = {b.midiPitch for b in activeNotes}
        nAct = len(active)
        maxFingers = max(maxFingers, nAct)
        overFive += int(nAct > 5)
        if nAct >= 2:
            span = max(active) - min(active)
            maxSpanFound = max(maxSpanFound, span)
            if span > maxSpan and not _isSingleArpeggiateRoll(activeNotes):
                wideEvents += 1
    return maxFingers, maxSpanFound, wideEvents, overFive


def _shortGapOnsets(notes: list[NoteEvent], minGapSec: float) -> dict[tuple[str, int], list[float]]:
    """Collect per-`(instrumentId, midiPitch)` short-gap / nested-overlap onset times."""
    gaps: dict[tuple[str, int], list[float]] = {}
    maxOff: dict[tuple[str, int], float] = {}
    for n in sorted(notes, key=lambda x: x.onsetSec):
        key = (n.instrumentId, int(n.midiPitch))
        prevEnd = maxOff.get(key)
        if prevEnd is not None and (float(n.onsetSec) - prevEnd) < minGapSec:
            gaps.setdefault(key, []).append(float(n.onsetSec))
        maxOff[key] = float(n.offsetSec) if prevEnd is None else max(prevEnd, float(n.offsetSec))
    return gaps


def _findFragmentedRestrike(
    baseNotes: list[NoteEvent], specNotes: list[NoteEvent], hotDb: HotSpectralDB, robCfg: RobConfig
) -> int | None:
    minGap = float(robCfg.minFragmentGapSec)
    baseGaps = _shortGapOnsets(baseNotes, minGap)
    specGaps = _shortGapOnsets(specNotes, minGap)
    for key, onsets in specGaps.items():
        baseOns = baseGaps.get(key, ())
        for tOn in onsets:
            if any(abs(tOn - bt) <= 0.035 for bt in baseOns):
                continue
            atkJump = float(hotDb.pitchAttackJumpDb(key[1], tOn))
            if not math.isfinite(atkJump) or atkJump < float(robCfg.tauFluxDb):
                return key[1]
    return None


def _resolveDefaultRange(instrumentId: str) -> tuple[int, int]:
    return resolveInstrumentPitchBounds(instrumentId, None, rejectUnknownWithPreset=False)


def _checkGate3Playability(
    baseNotes: list[NoteEvent], specNotes: list[NoteEvent], hotDb: HotSpectralDB,
    preset: InstrumentationPreset | None, robCfg: RobConfig,
) -> tuple[bool, str]:
    """Gate G3: Preset/fallback pitch range, `<=5` fingers & held-note span, and per-inst nested restrike guard."""
    for n in specNotes:
        lo, hi = resolveInstrumentPitchBounds(n.instrumentId, preset, rejectUnknownWithPreset=True)
        if lo > hi:
            return False, f"g3_unknown_instrument(inst={n.instrumentId})"
        if not (lo <= n.midiPitch <= hi):
            return False, f"g3_out_of_range(inst={n.instrumentId},midi={n.midiPitch})"

    maxSpan = int(robCfg.maxHandSpanSemitones)
    for handId in ("piano_rh", "piano_lh"):
        specFingers, specSpan, specWide, specOver5 = _handSoundingMetrics(specNotes, handId, maxSpan)
        baseFingers, baseSpan, baseWide, baseOver5 = _handSoundingMetrics(baseNotes, handId, maxSpan)
        if specOver5 > baseOver5 or (specFingers > 5 and specFingers > baseFingers):
            return False, f"g3_hand_fingers_exceeded(hand={handId},fingers={specFingers})"
        if specWide > baseWide or (specSpan > maxSpan and specSpan > baseSpan):
            return False, f"g3_hand_span_exceeded(hand={handId},span={specSpan})"

    fragPitch = _findFragmentedRestrike(baseNotes, specNotes, hotDb, robCfg)
    if fragPitch is not None:
        return False, f"g3_fragmented_restrike(midi={fragPitch})"
    return True, ""


def _checkGate4CarryIn(
    carryOutBase: np.ndarray, carryOutSpec: np.ndarray, frozenState: FrozenBarNuisanceState, deltaJ: float,
    weights: np.ndarray, multiBasis: MultiDynamicBasis, cqtCfg: CQTConfig, hallProfile: HallAcousticProfile,
    nextBarContext: tuple[list[NoteEvent], np.ndarray, FrozenBarNuisanceState] | None,
    cfg: RobConfig, tplCache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float]] | None,
) -> tuple[bool, float, str]:
    """Gate G4: Scale-aligned carry-in regression check on bar `m+1` with NaN rejection."""
    if hallProfile.rt60Sec < float(cfg.carryRt60Min) or nextBarContext is None:
        return True, 0.0, ""
    nextNotes, vObsNext, nextFrozen = nextBarContext
    if not np.all(np.isfinite(vObsNext)):
        return False, 0.0, "g4_non_finite_next_bar_residual"
    baseCarryNorm = float(np.linalg.norm(carryOutBase))
    frozenCarryNorm = float(np.linalg.norm(frozenState.carryOut))
    carryScale = (frozenCarryNorm / baseCarryNorm) if (baseCarryNorm > 1e-8 and frozenCarryNorm > 1e-8) else 1.0
    rNextBase, _, _ = evaluateFrozenNuisanceResidual(
        nextNotes, nextFrozen.startSec, vObsNext, weights, multiBasis, cqtCfg, hallProfile,
        nextFrozen, carryVecOverride=carryScale * carryOutBase, tplCache=tplCache,
    )
    rNextSpec, _, _ = evaluateFrozenNuisanceResidual(
        nextNotes, nextFrozen.startSec, vObsNext, weights, multiBasis, cqtCfg, hallProfile,
        nextFrozen, carryVecOverride=carryScale * carryOutSpec, tplCache=tplCache,
    )
    if not (math.isfinite(rNextBase) and math.isfinite(rNextSpec)):
        return False, 0.0, "g4_non_finite_next_bar_residual"
    nextReg = max(0.0, rNextSpec - rNextBase)
    if not math.isfinite(nextReg) or nextReg > 0.5 * max(0.0, deltaJ):
        return False, nextReg, f"g4_next_bar_carry_regressed({nextReg:.5f})"
    return True, nextReg, ""


def evaluateRob4Gate(
    baseNotes: list[NoteEvent], specNotes: list[NoteEvent], barStartSec: float, barEndSec: float,
    vObsBar: np.ndarray, weights: np.ndarray, hotDb: HotSpectralDB, multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig, hallProfile: HallAcousticProfile, frozenState: FrozenBarNuisanceState,
    s0ByNoteKey: dict[tuple[int, int], float] | None = None, preset: InstrumentationPreset | None = None,
    nextBarContext: tuple[list[NoteEvent], np.ndarray, FrozenBarNuisanceState] | None = None,
    robCfg: RobConfig | None = None,
    tplCache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float]] | None = None,
    s0Temperature: float = 1.0, s0Bias: float = 0.0, archetype: str = "hammered_plucked_poly",
) -> tuple[RobGateVerdict, np.ndarray]:
    """Evaluate all 4 Frozen-Nuisance ROB gates (`G1`..`G4`) and return `(verdict, carryOutSpec)`."""
    cfg = robCfg or RobConfig()
    rBase, vHatBase, carryOutBase = evaluateFrozenNuisanceResidual(
        baseNotes, barStartSec, vObsBar, weights, multiBasis, cqtCfg, hallProfile, frozenState, tplCache=tplCache
    )
    rSpec, vHatSpec, carryOutSpec = evaluateFrozenNuisanceResidual(
        specNotes, barStartSec, vObsBar, weights, multiBasis, cqtCfg, hallProfile, frozenState, tplCache=tplCache
    )
    if not (math.isfinite(rBase) and math.isfinite(rSpec)):
        raise ValueError(f"Non-finite frozen CQT residual in evaluateRob4Gate: rBase={rBase!r}, rSpec={rSpec!r}")
    nBase = max(1, len(baseNotes))
    jBase = computeJRob(baseNotes, barStartSec, barEndSec, rBase, hotDb, s0ByNoteKey, cfg, s0Temperature=s0Temperature, s0Bias=s0Bias, nBaselineNotes=nBase, archetype=archetype)
    jSpec = computeJRob(specNotes, barStartSec, barEndSec, rSpec, hotDb, s0ByNoteKey, cfg, s0Temperature=s0Temperature, s0Bias=s0Bias, nBaselineNotes=nBase, archetype=archetype)
    deltaJ = jBase - jSpec

    g1Pass = math.isfinite(deltaJ) and (deltaJ > float(cfg.epsRob))
    deltaPlus, deltaMinus = _diffBarNotes(baseNotes, specNotes)
    g2Pass, g2Reason = _checkGate2Narrowband(
        deltaPlus, deltaMinus, barStartSec, vObsBar, vHatBase, vHatSpec, hotDb, cqtCfg, s0ByNoteKey, cfg,
        weights=weights, s0Temperature=s0Temperature, s0Bias=s0Bias, archetype=archetype,
    )
    g3Pass, g3Reason = _checkGate3Playability(baseNotes, specNotes, hotDb, preset, cfg)
    g4Pass, nextReg, g4Reason = _checkGate4CarryIn(
        carryOutBase, carryOutSpec, frozenState, deltaJ, weights, multiBasis, cqtCfg, hallProfile,
        nextBarContext, cfg, tplCache,
    )

    committed = g1Pass and g2Pass and g3Pass and g4Pass
    rejectReason = "" if committed else ";".join(r for r in ("" if g1Pass else "g1_insufficient_jrob_drop", g2Reason, g3Reason, g4Reason) if r)
    verdict = RobGateVerdict(
        committed=committed, g1GlobalPass=g1Pass, g2NarrowbandPass=g2Pass, g3PlayabilityPass=g3Pass, g4CarryInPass=g4Pass,
        jRobBase=round(jBase, 6), jRobSpec=round(jSpec, 6), deltaJRob=round(deltaJ, 6),
        rCqtFrozenBase=round(rBase, 6), rCqtFrozenSpec=round(rSpec, 6), nextBarRegression=round(nextReg, 6), rejectReason=rejectReason,
    )
    return verdict, carryOutSpec


def _cloneNotes(notes: list[NoteEvent]) -> list[NoteEvent]:
    return [n.model_copy() for n in notes]


def _initialCarryScale(
    baseNotes: list[NoteEvent], barStartSec: float, vObsBar: np.ndarray, weights: np.ndarray,
    multiBasis: MultiDynamicBasis, cqtCfg: CQTConfig, hallProfile: HallAcousticProfile,
    frozenState: FrozenBarNuisanceState, tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]],
) -> float:
    frozenNorm = float(np.linalg.norm(frozenState.carryOut))
    if frozenNorm <= 1e-8:
        return 1.0
    _, _, nomCarry = evaluateFrozenNuisanceResidual(
        baseNotes, barStartSec, vObsBar, weights, multiBasis, cqtCfg, hallProfile, frozenState, tplCache=tplCache
    )
    nomNorm = float(np.linalg.norm(nomCarry))
    return (frozenNorm / nomNorm) if nomNorm > 1e-8 else 1.0


def runCycleSafeRobBar(
    baseNotes: list[NoteEvent], candidateGenerator: Callable[[list[NoteEvent], int], list[NoteEvent]],
    barStartSec: float, barEndSec: float, vObsBar: np.ndarray, weights: np.ndarray,
    hotDb: HotSpectralDB, multiBasis: MultiDynamicBasis, cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile, frozenState: FrozenBarNuisanceState,
    s0ByNoteKey: dict[tuple[int, int], float] | None = None, preset: InstrumentationPreset | None = None,
    nextBarContext: tuple[list[NoteEvent], np.ndarray, FrozenBarNuisanceState] | None = None,
    robCfg: RobConfig | None = None, s0Temperature: float = 1.0, s0Bias: float = 0.0,
    archetype: str = "hammered_plucked_poly",
) -> RobLoopResult:
    """Cycle-safe speculative bar loop (`R_max <= 3`, `seenHashes`, cumulative `deltaJRob`, & updated `carryOut`)."""
    cfg = robCfg or RobConfig()
    rMax = int(cfg.maxRounds)
    seenHashes: list[str] = [hashBarNotes(baseNotes)]
    seenSet: set[str] = {seenHashes[0]}

    bestNotes, curNotes, curFrozen = _cloneNotes(baseNotes), _cloneNotes(baseNotes), frozenState
    bestCarry = frozenState.carryOut.copy()
    bestVerdict = RobGateVerdict(
        committed=False, g1GlobalPass=False, g2NarrowbandPass=True, g3PlayabilityPass=True, g4CarryInPass=True,
        jRobBase=frozenState.baselineJRob, jRobSpec=frozenState.baselineJRob, deltaJRob=0.0,
        rCqtFrozenBase=frozenState.baselineResidual, rCqtFrozenSpec=frozenState.baselineResidual,
        rejectReason="baseline_unchanged",
    )
    j0Base: float | None = None
    r0Base: float | None = None
    bestJ, cycleDetected, roundsDone = float("inf"), False, 0
    tplCache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] = {}
    carryScale = _initialCarryScale(
        baseNotes, barStartSec, vObsBar, weights, multiBasis, cqtCfg, hallProfile, frozenState, tplCache
    )

    for rIdx in range(1, rMax + 1):
        specNotes = candidateGenerator(curNotes, rIdx)
        candHash = hashBarNotes(specNotes)
        if candHash in seenSet:
            cycleDetected = True
            break
        seenSet.add(candHash)
        seenHashes.append(candHash)
        roundsDone = rIdx

        verdict, carrySpec = evaluateRob4Gate(
            baseNotes=bestNotes, specNotes=specNotes, barStartSec=barStartSec, barEndSec=barEndSec,
            vObsBar=vObsBar, weights=weights, hotDb=hotDb, multiBasis=multiBasis, cqtCfg=cqtCfg,
            hallProfile=hallProfile, frozenState=curFrozen, s0ByNoteKey=s0ByNoteKey, preset=preset,
            nextBarContext=nextBarContext, robCfg=cfg, tplCache=tplCache,
            s0Temperature=s0Temperature, s0Bias=s0Bias, archetype=archetype,
        )
        if j0Base is None:
            j0Base, r0Base = verdict.jRobBase, verdict.rCqtFrozenBase
        if verdict.committed and verdict.jRobSpec < bestJ:
            bestJ, bestNotes, bestCarry = verdict.jRobSpec, _cloneNotes(specNotes), (carryScale * carrySpec).copy()
            bestVerdict = verdict.model_copy(
                update={
                    "jRobBase": round(j0Base, 6),
                    "deltaJRob": round(j0Base - verdict.jRobSpec, 6),
                    "rCqtFrozenBase": round(r0Base if r0Base is not None else verdict.rCqtFrozenBase, 6),
                }
            )
            curFrozen = replace(
                curFrozen, carryOut=bestCarry.copy(),
                baselineResidual=verdict.rCqtFrozenSpec, baselineJRob=verdict.jRobSpec,
            )
            curNotes = _cloneNotes(specNotes)
        else:
            if not bestVerdict.committed:
                bestVerdict = verdict
            curNotes = _cloneNotes(bestNotes)

    return RobLoopResult(
        committedNotes=_cloneNotes(bestNotes), bestCandidateNotes=_cloneNotes(bestNotes),
        verdict=bestVerdict, roundsExecuted=roundsDone, cycleDetected=cycleDetected,
        seenHashes=tuple(seenHashes), carryOut=bestCarry,
    )
