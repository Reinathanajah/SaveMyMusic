from __future__ import annotations

import hashlib
import math
from collections.abc import Callable

import numpy as np

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import InstrumentationPreset, NoteEvent
from engine.spectral.HotSpectralDB import MIDI_MAX_88, MIDI_MIN_88, HotSpectralDB
from engine.synthesis.BusModels import (
    FrozenBarNuisanceState,
    RobConfig,
    RobGateVerdict,
    RobLoopResult,
)
from engine.synthesis.BusPhysics import _midiToCqtBin, evaluateFrozenNuisanceResidual


def hashBarNotes(notes: list[NoteEvent]) -> str:
    """Deterministic canonical SHA-256 digest of a bar's note set (breaks discrete limit cycles)."""
    rows = sorted(
        (
            n.instrumentId,
            int(n.midiPitch),
            round(float(n.onsetSec), 3),
            round(float(n.offsetSec), 3),
            int(n.velocity),
        )
        for n in notes
    )
    payload = "|".join(f"{i}:{p}:{a:.3f}:{b:.3f}:{v}" for i, p, a, b, v in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _noteS0Lookup(
    note: NoteEvent,
    s0ByNoteKey: dict[tuple[int, int], float] | None,
) -> float | None:
    """Lookup un-gated Pass-1 Semi-CRF score `S_0` by `(midiPitch, onsetMs // 25)`."""
    if not s0ByNoteKey:
        return None
    bucket = int(round(float(note.onsetSec) / 0.025))
    for db in (0, -1, 1):
        val = s0ByNoteKey.get((int(note.midiPitch), bucket + db))
        if val is not None:
            return float(val)
    return None


def computeMicroFluxResidual(
    barNotes: list[NoteEvent],
    barStartSec: float,
    barEndSec: float,
    hotDb: HotSpectralDB,
) -> float:
    """
    Compute `[0, 1]` `5.805 ms` micro-flux residual measuring mismatch between `barNotes` onsets
    and pitch-resolved observed attack peaks in `hotDb.pitchAttackFlux` (`hop=256`).
    """
    nMicro = hotDb.pitchAttackFlux.shape[1]
    if nMicro < 2:
        return 0.0
    m0 = max(0, min(nMicro - 1, int(round(barStartSec / hotDb.microFrameDurationSec))))
    m1 = max(m0 + 1, min(nMicro, int(round(barEndSec / hotDb.microFrameDurationSec))))
    obsFlux = hotDb.pitchAttackFlux[:, m0:m1]  # [88, T_m]
    obsNorm = float(np.linalg.norm(obsFlux))
    if obsNorm < 1e-6:
        return 0.0 if not barNotes else min(1.0, 0.1 * len(barNotes))

    predMask = np.zeros_like(obsFlux, dtype=np.float32)
    tLen = obsFlux.shape[1]
    for n in barNotes:
        pIdx = int(n.midiPitch) - MIDI_MIN_88
        if not (0 <= pIdx < obsFlux.shape[0]):
            continue
        fRel = int(round((float(n.onsetSec) - barStartSec) / hotDb.microFrameDurationSec))
        lo, hi = max(0, fRel - 2), min(tLen, fRel + 3)
        if lo < hi:
            predMask[pIdx, lo:hi] = 1.0

    explained = float(np.linalg.norm(obsFlux * predMask))
    return float(np.clip(1.0 - explained / (obsNorm + 1e-9), 0.0, 1.0))


def computeJRob(
    barNotes: list[NoteEvent],
    barStartSec: float,
    barEndSec: float,
    rCqtFrozen: float,
    hotDb: HotSpectralDB,
    s0ByNoteKey: dict[tuple[int, int], float] | None,
    robCfg: RobConfig,
) -> float:
    """
    Frozen-Nuisance ROB objective anchored strictly to un-gated `S_0`:
        J_ROB(Y_m) = r_CQT_frozen(Y_m) + lam_flux * r_5.8ms_flux(Y_m)
                     + lam_MDL * |Y_m| / T_m - lam_CRF * evalPath(Y_m; S_0) / (|Y_m| + 1)
    """
    tDur = max(0.25, float(barEndSec - barStartSec))
    rFlux = computeMicroFluxResidual(barNotes, barStartSec, barEndSec, hotDb)
    mdlTerm = float(robCfg.lambdaMdl) * (float(len(barNotes)) / tDur)
    s0Sum = 0.0
    if s0ByNoteKey:
        for n in barNotes:
            sVal = _noteS0Lookup(n, s0ByNoteKey)
            if sVal is not None:
                s0Sum += float(np.clip(sVal, -12.0, 12.0))
    crfTerm = float(robCfg.lambdaCrf) * (s0Sum / float(len(barNotes) + 1))
    return float(rCqtFrozen) + float(robCfg.lambdaFlux) * rFlux + mdlTerm - crfTerm


def _diffBarNotes(
    baseNotes: list[NoteEvent],
    specNotes: list[NoteEvent],
    tolSec: float = 0.035,
) -> tuple[list[NoteEvent], list[NoteEvent]]:
    """Return `(deltaPlus, deltaMinus)` matched by `(midiPitch, |dt| <= tolSec)`."""
    usedBase: set[int] = set()
    deltaPlus: list[NoteEvent] = []
    for sn in specNotes:
        matchIdx = -1
        for bi, bn in enumerate(baseNotes):
            if bi not in usedBase and bn.midiPitch == sn.midiPitch and abs(bn.onsetSec - sn.onsetSec) <= tolSec:
                matchIdx = bi
                break
        if matchIdx >= 0:
            usedBase.add(matchIdx)
        else:
            deltaPlus.append(sn)
    deltaMinus = [bn for bi, bn in enumerate(baseNotes) if bi not in usedBase]
    return deltaPlus, deltaMinus


def _localNarrowbandError(
    note: NoteEvent,
    barStartSec: float,
    vObsBar: np.ndarray,
    vHatBar: np.ndarray,
    cqtCfg: CQTConfig,
) -> float:
    """Measure local `[t_on - 15ms, t_on + 45ms]` `(f0, 2f0, 3f0)` narrowband L2 residual."""
    F, tBar = vObsBar.shape
    fsec = cqtCfg.frameDurationSec
    f0 = max(0, min(tBar - 1, int(round((note.onsetSec - 0.015 - barStartSec) / fsec))))
    f1 = max(f0 + 1, min(tBar, int(round((note.onsetSec + 0.045 - barStartSec) / fsec)) + 1))
    baseBin = _midiToCqtBin(note.midiPitch, cqtCfg)
    bins: set[int] = set()
    for mult in (1, 2, 3):
        hb = int(round(baseBin + cqtCfg.binsPerOctave * math.log2(mult)))
        for off in (-1, 0, 1):
            if 0 <= hb + off < F:
                bins.add(hb + off)
    if not bins:
        return 0.0
    bIdx = sorted(bins)
    diff = vObsBar[bIdx, f0:f1] - vHatBar[bIdx, f0:f1]
    return float(np.linalg.norm(diff))


def _checkGate2Narrowband(
    deltaPlus: list[NoteEvent],
    deltaMinus: list[NoteEvent],
    barStartSec: float,
    vObsBar: np.ndarray,
    vHatBase: np.ndarray,
    vHatSpec: np.ndarray,
    hotDb: HotSpectralDB,
    cqtCfg: CQTConfig,
    s0ByNoteKey: dict[tuple[int, int], float] | None,
    robCfg: RobConfig,
) -> tuple[bool, str]:
    """Gate G2: Per-changed-note local `(f0, 2f0, 3f0)` narrowband, micro-flux, `S_0` floor, `f_bw` & silent-pitch immunity."""
    extrapSet = set(robCfg.extrapolatedPitches)
    for n in deltaPlus:
        errBase = _localNarrowbandError(n, barStartSec, vObsBar, vHatBase, cqtCfg)
        errSpec = _localNarrowbandError(n, barStartSec, vObsBar, vHatSpec, cqtCfg)
        if errSpec >= errBase - 1e-5:
            return False, f"g2_add_narrowband_no_drop(midi={n.midiPitch})"
        atkJump = hotDb.pitchAttackJumpDb(n.midiPitch, n.onsetSec)
        if atkJump < float(robCfg.tauFluxDb):
            return False, f"g2_add_low_flux(midi={n.midiPitch},jump={atkJump:.2f}dB)"
        s0Val = _noteS0Lookup(n, s0ByNoteKey)
        if s0Val is not None and s0Val <= -float(robCfg.tauS0Floor):
            return False, f"g2_add_s0_below_floor(midi={n.midiPitch},s0={s0Val:.2f})"

    for n in deltaMinus:
        if int(n.midiPitch) in extrapSet:
            return False, f"g2_delete_extrapolated_exempt(midi={n.midiPitch})"
        f0Hz = 440.0 * (2.0 ** ((float(n.midiPitch) - 69.0) / 12.0))
        if f0Hz > float(robCfg.codecBandwidthHz):
            return False, f"g2_delete_above_codec_fbw(midi={n.midiPitch},f0={f0Hz:.0f}Hz)"
        errBase = _localNarrowbandError(n, barStartSec, vObsBar, vHatBase, cqtCfg)
        errSpec = _localNarrowbandError(n, barStartSec, vObsBar, vHatSpec, cqtCfg)
        if errSpec > errBase + 1e-5:
            return False, f"g2_delete_narrowband_regressed(midi={n.midiPitch})"
    return True, ""


def _maxChordSpan(notes: list[NoteEvent], instId: str) -> int:
    instNotes = sorted((n for n in notes if n.instrumentId == instId), key=lambda x: x.onsetSec)
    maxSpan = 0
    for i, a in enumerate(instNotes):
        pitches = [a.midiPitch]
        for b in instNotes[i + 1 :]:
            if b.onsetSec - a.onsetSec <= 0.035:
                pitches.append(b.midiPitch)
            else:
                break
        if len(pitches) >= 2:
            maxSpan = max(maxSpan, max(pitches) - min(pitches))
    return maxSpan


def _shortGapKeys(notes: list[NoteEvent], minGapSec: float) -> set[tuple[int, int]]:
    gaps: set[tuple[int, int]] = set()
    byPitch: dict[int, list[NoteEvent]] = {}
    for n in sorted(notes, key=lambda x: x.onsetSec):
        prev = byPitch.setdefault(n.midiPitch, [])
        if prev and (n.onsetSec - prev[-1].offsetSec) < minGapSec:
            gaps.add((n.midiPitch, int(round(n.onsetSec / 0.025))))
        prev.append(n)
    return gaps


def _findFragmentedRestrike(
    baseNotes: list[NoteEvent],
    specNotes: list[NoteEvent],
    hotDb: HotSpectralDB,
    robCfg: RobConfig,
) -> int | None:
    minGap = float(robCfg.minFragmentGapSec)
    baseGaps = _shortGapKeys(baseNotes, minGap)
    byPitch: dict[int, list[NoteEvent]] = {}
    for n in sorted(specNotes, key=lambda x: x.onsetSec):
        prev = byPitch.setdefault(n.midiPitch, [])
        if prev and (n.onsetSec - prev[-1].offsetSec) < minGap:
            key = (n.midiPitch, int(round(n.onsetSec / 0.025)))
            if key not in baseGaps and hotDb.pitchAttackJumpDb(n.midiPitch, n.onsetSec) < float(robCfg.tauFluxDb):
                return int(n.midiPitch)
        prev.append(n)
    return None


def _checkGate3Playability(
    baseNotes: list[NoteEvent],
    specNotes: list[NoteEvent],
    hotDb: HotSpectralDB,
    preset: InstrumentationPreset | None,
    robCfg: RobConfig,
) -> tuple[bool, str]:
    """Gate G3: Preset `[midiMin, midiMax]`, valid hand span, and zero newly fragmented `< 35ms` re-strikes."""
    instBounds = {i.id: (i.midiMin, i.midiMax) for i in preset.instruments} if preset is not None else {}
    for n in specNotes:
        lo, hi = instBounds.get(n.instrumentId, (MIDI_MIN_88, MIDI_MAX_88))
        if not (lo <= n.midiPitch <= hi):
            return False, f"g3_out_of_range(inst={n.instrumentId},midi={n.midiPitch})"

    for handId in ("piano_rh", "piano_lh"):
        specSpan = _maxChordSpan(specNotes, handId)
        baseSpan = _maxChordSpan(baseNotes, handId)
        if specSpan > int(robCfg.maxHandSpanSemitones) and specSpan > baseSpan:
            return False, f"g3_hand_span_exceeded(hand={handId},span={specSpan})"

    fragPitch = _findFragmentedRestrike(baseNotes, specNotes, hotDb, robCfg)
    if fragPitch is not None:
        return False, f"g3_fragmented_restrike(midi={fragPitch})"
    return True, ""


def evaluateRob4Gate(
    baseNotes: list[NoteEvent],
    specNotes: list[NoteEvent],
    barStartSec: float,
    barEndSec: float,
    vObsBar: np.ndarray,
    weights: np.ndarray,
    hotDb: HotSpectralDB,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
    frozenState: FrozenBarNuisanceState,
    s0ByNoteKey: dict[tuple[int, int], float] | None = None,
    preset: InstrumentationPreset | None = None,
    nextBarContext: tuple[list[NoteEvent], np.ndarray, FrozenBarNuisanceState] | None = None,
    robCfg: RobConfig | None = None,
    tplCache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float]] | None = None,
) -> tuple[RobGateVerdict, np.ndarray]:
    """
    Evaluate all 4 Frozen-Nuisance ROB gates (`G1`, `G2`, `G3`, `G4`) for a speculative bar edit.
    Commit iff ALL 4 gates hold; returns `(verdict, carryOutSpec)`.
    """
    cfg = robCfg or RobConfig()
    rBase, vHatBase, _ = evaluateFrozenNuisanceResidual(
        baseNotes, barStartSec, vObsBar, weights, multiBasis, cqtCfg, hallProfile, frozenState, tplCache=tplCache
    )
    rSpec, vHatSpec, carryOutSpec = evaluateFrozenNuisanceResidual(
        specNotes, barStartSec, vObsBar, weights, multiBasis, cqtCfg, hallProfile, frozenState, tplCache=tplCache
    )
    jBase = computeJRob(baseNotes, barStartSec, barEndSec, rBase, hotDb, s0ByNoteKey, cfg)
    jSpec = computeJRob(specNotes, barStartSec, barEndSec, rSpec, hotDb, s0ByNoteKey, cfg)
    deltaJ = jBase - jSpec

    g1Pass = deltaJ > float(cfg.epsRob)
    deltaPlus, deltaMinus = _diffBarNotes(baseNotes, specNotes)
    g2Pass, g2Reason = _checkGate2Narrowband(
        deltaPlus, deltaMinus, barStartSec, vObsBar, vHatBase, vHatSpec, hotDb, cqtCfg, s0ByNoteKey, cfg
    )
    g3Pass, g3Reason = _checkGate3Playability(baseNotes, specNotes, hotDb, preset, cfg)

    g4Pass = True
    nextReg = 0.0
    g4Reason = ""
    if hallProfile.rt60Sec >= float(cfg.carryRt60Min) and nextBarContext is not None:
        nextNotes, vObsNext, nextFrozen = nextBarContext
        rNextBase, _, _ = evaluateFrozenNuisanceResidual(
            nextNotes, nextFrozen.startSec, vObsNext, weights, multiBasis, cqtCfg, hallProfile,
            nextFrozen, carryVecOverride=frozenState.carryOut, tplCache=tplCache,
        )
        rNextSpec, _, _ = evaluateFrozenNuisanceResidual(
            nextNotes, nextFrozen.startSec, vObsNext, weights, multiBasis, cqtCfg, hallProfile,
            nextFrozen, carryVecOverride=carryOutSpec, tplCache=tplCache,
        )
        nextReg = max(0.0, rNextSpec - rNextBase)
        if nextReg > 0.5 * max(0.0, deltaJ):
            g4Pass = False
            g4Reason = f"g4_next_bar_carry_regressed({nextReg:.5f})"

    committed = g1Pass and g2Pass and g3Pass and g4Pass
    rejectReason = ""
    if not committed:
        reasons = [r for r in ("" if g1Pass else "g1_insufficient_jrob_drop", g2Reason, g3Reason, g4Reason) if r]
        rejectReason = ";".join(reasons)

    verdict = RobGateVerdict(
        committed=committed,
        g1GlobalPass=g1Pass,
        g2NarrowbandPass=g2Pass,
        g3PlayabilityPass=g3Pass,
        g4CarryInPass=g4Pass,
        jRobBase=round(jBase, 6),
        jRobSpec=round(jSpec, 6),
        deltaJRob=round(deltaJ, 6),
        rCqtFrozenBase=round(rBase, 6),
        rCqtFrozenSpec=round(rSpec, 6),
        nextBarRegression=round(nextReg, 6),
        rejectReason=rejectReason,
    )
    return verdict, carryOutSpec


def runCycleSafeRobBar(
    baseNotes: list[NoteEvent],
    candidateGenerator: Callable[[list[NoteEvent], int], list[NoteEvent]],
    barStartSec: float,
    barEndSec: float,
    vObsBar: np.ndarray,
    weights: np.ndarray,
    hotDb: HotSpectralDB,
    multiBasis: MultiDynamicBasis,
    cqtCfg: CQTConfig,
    hallProfile: HallAcousticProfile,
    frozenState: FrozenBarNuisanceState,
    s0ByNoteKey: dict[tuple[int, int], float] | None = None,
    preset: InstrumentationPreset | None = None,
    nextBarContext: tuple[list[NoteEvent], np.ndarray, FrozenBarNuisanceState] | None = None,
    robCfg: RobConfig | None = None,
) -> RobLoopResult:
    """
    Cycle-safe discrete speculative bar loop enforcing `R_max <= 3`, `seenHashes: set[str]`,
    and `bestCandidate` register (breaks period-2 limit cycles & guarantees atomic rollback).
    """
    cfg = robCfg or RobConfig()
    rMax = min(3, max(1, int(cfg.maxRounds)))
    seenHashes: list[str] = [hashBarNotes(baseNotes)]
    seenSet: set[str] = {seenHashes[0]}

    bestNotes = [n.model_copy() for n in baseNotes]
    curNotes = [n.model_copy() for n in baseNotes]
    bestCarry = frozenState.carryOut.copy()
    bestVerdict = RobGateVerdict(
        committed=False,
        g1GlobalPass=False,
        g2NarrowbandPass=True,
        g3PlayabilityPass=True,
        g4CarryInPass=True,
        jRobBase=frozenState.baselineJRob,
        jRobSpec=frozenState.baselineJRob,
        deltaJRob=0.0,
        rCqtFrozenBase=frozenState.baselineResidual,
        rCqtFrozenSpec=frozenState.baselineResidual,
        rejectReason="baseline_unchanged",
    )
    bestJ = float("inf")
    cycleDetected = False
    roundsDone = 0
    tplCache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, float]] = {}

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
            baseNotes=bestNotes,
            specNotes=specNotes,
            barStartSec=barStartSec,
            barEndSec=barEndSec,
            vObsBar=vObsBar,
            weights=weights,
            hotDb=hotDb,
            multiBasis=multiBasis,
            cqtCfg=cqtCfg,
            hallProfile=hallProfile,
            frozenState=frozenState,
            s0ByNoteKey=s0ByNoteKey,
            preset=preset,
            nextBarContext=nextBarContext,
            robCfg=cfg,
            tplCache=tplCache,
        )
        if verdict.committed and verdict.jRobSpec < bestJ:
            bestJ = verdict.jRobSpec
            bestNotes = [n.model_copy() for n in specNotes]
            bestVerdict = verdict
            bestCarry = carrySpec
            curNotes = [n.model_copy() for n in specNotes]
        else:
            # Atomic flush: preserve best verified candidate; allow next proposal from bestNotes.
            if not bestVerdict.committed:
                bestVerdict = verdict
            curNotes = [n.model_copy() for n in bestNotes]

    return RobLoopResult(
        committedNotes=bestNotes,
        bestCandidateNotes=bestNotes,
        verdict=bestVerdict,
        roundsExecuted=roundsDone,
        cycleDetected=cycleDetected,
        seenHashes=tuple(seenHashes),
        carryOut=bestCarry,
    )
