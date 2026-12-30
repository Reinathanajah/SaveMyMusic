from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from engine.coupled.AcousticGrayZoneOracle import AcousticGrayZoneResult, queryAcousticGrayZone
from engine.coupled.GapMotifWitness import GapWitnessProposal, findGapMotifWitnesses
from engine.coupled.StateTensor import StateTensor
from engine.coupled.UrtextArbitrator import UrtextArbitrationResult
from engine.Schema import BarNodeStructuralPriors, CandidateNoteGraph
from engine.SchemaBase import SoftDnaSummary
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.structure.BarGridSSOT import beatsPerBarForMeter, buildCanonicalBarWindows, resolveBeatStepForMeter
from engine.structure.BeatTracker import mapTimeToFractionalBeat

BETA_TEMP, BETA_VERT, BETA_MOT = 0.20, 0.25, 0.35
BETA_BY_TYPE: tuple[float, float, float] = (BETA_TEMP, BETA_VERT, BETA_MOT)
BETA_SUM = BETA_TEMP + BETA_VERT + BETA_MOT
TYPE_INDEX: dict[str, int] = {"temp": 0, "vert": 1, "mot": 2}
KM_LAMBDA, MAX_BP_ITERS, MU_MAX, MU_TOT = 0.5, 3, 1.5, 2.5
TAU_RED_PROB = 0.80
TAU_RED_LOG_ODDS = math.log(0.80 / 0.20)
Z_ABSTAIN_FLOOR, SYM_PRIOR_CAP, BASE_GAP_LOG_PRIOR = 0.0, 2.8, -1.60
DNA_LOG_ODDS_CAP, _AC_BELL_CENTER_S0, _AC_BELL_SCALE_S0 = 1.20, -1.34, 0.40
MAX_SOLO_RED_FRAC, MAX_TUTTI_RED_FRAC = 0.015, 0.050
MAX_SOLO_RED_PER_BAR, MAX_TUTTI_RED_PER_BAR = 0.30, 0.60
CIRCUIT_BREAKER_SOLO_FRAC, CIRCUIT_BREAKER_TUTTI_FRAC = 0.050, 0.120
_TUPLET_KINDS = frozenset({"S1_subset4", "S2A_alternating_pivot", "S2B_cyclic_ostinato", "S2C_octave_cell"})


@dataclass(frozen=True)
class RedNoteDecision:
    """Verified WP-E2 advisory red-note decision passing Dual-Evidence Law + KM-damped BP + fatigue caps."""

    measureNumber: int
    beatInBar: int
    slotIndex: int
    instrumentId: str
    midiPitch: int
    onsetSec: float
    expectedDurSec: float
    sourceKind: str
    witnessCount: int
    contraCount: int
    witnessBars: tuple[int, ...]
    acousticChannel: str
    acousticZScore: float
    bpDeltaNats: float
    finalLogOdds: float
    posteriorProb: float
    reason: str


@dataclass(frozen=True)
class BeliefReinforcementOutput:
    """Deterministic run-local output of `runDampedBeliefReinforcement` (ZERO `.smmdna` mutation)."""

    decisions: list[RedNoteDecision]
    ledger: dict[str, Any]
    circuitBreakerTripped: bool
    rawProposalCount: int
    bpIterations: int
    maxContractionRatio: float


def _validateProposal(prop: GapWitnessProposal) -> None:
    if isinstance(prop.structuralConfidence, bool) or not math.isfinite(float(prop.structuralConfidence)):
        raise ValueError(f"structuralConfidence must be finite, got {prop.structuralConfidence!r}")
    if not (0.0 <= float(prop.structuralConfidence) <= 1.0):
        raise ValueError(f"structuralConfidence must be in [0, 1], got {prop.structuralConfidence!r}")
    if prop.contraCount < 0:
        raise ValueError(f"contraCount must be >= 0, got {prop.contraCount!r}")
    if not (math.isfinite(float(prop.onsetSec)) and math.isfinite(float(prop.expectedDurSec))):
        raise ValueError(f"Non-finite proposal timing: onset={prop.onsetSec!r}, dur={prop.expectedDurSec!r}")


def _dedupProposals(proposals: list[GapWitnessProposal]) -> list[GapWitnessProposal]:
    """Validate every proposal and deduplicate identical (measure, beat, slot, inst, pitch) hypotheses."""
    bestByKey: dict[tuple[int, int, int, str, int], GapWitnessProposal] = {}
    orderKeys: list[tuple[int, int, int, str, int]] = []
    for prop in proposals:
        _validateProposal(prop)
        key = (prop.measureNumber, prop.beatInBar, prop.slotIndex, prop.instrumentId, prop.midiPitch)
        prev = bestByKey.get(key)
        if prev is None:
            bestByKey[key] = prop
            orderKeys.append(key)
        else:
            prevRank = (float(prev.structuralConfidence), int(prev.witnessCount), -int(prev.contraCount))
            curRank = (float(prop.structuralConfidence), int(prop.witnessCount), -int(prop.contraCount))
            if curRank > prevRank:
                bestByKey[key] = prop
    return [bestByKey[k] for k in orderKeys]


def _buildBpOperators(nNodes: int, factorGroups: list[tuple[str, list[int], list[float]]]) -> tuple:
    eF: list[int] = []
    eU: list[int] = []
    eT: list[int] = []
    eW: list[float] = []
    fDeg: list[float] = []
    fIdx = 0
    for kind, nodes, weights in factorGroups:
        if len(nodes) != len(weights):
            raise ValueError(f"Factor {kind!r} nodes ({len(nodes)}) != weights ({len(weights)})")
        if len(nodes) < 2 or kind not in TYPE_INDEX:
            continue
        tId = TYPE_INDEX[kind]
        for u, w in zip(nodes, weights):
            eF.append(fIdx)
            eU.append(int(u))
            eT.append(tId)
            eW.append(float(np.clip(w, 0.0, 1.0)))
        fDeg.append(float(len(nodes)))
        fIdx += 1
    nEdges = len(eU)
    if nEdges == 0:
        return (
            [csr_matrix((nNodes, 0))] * 3,
            csr_matrix((0, 0)),
            np.empty(0, np.int32),
            np.empty(0, np.int32),
            np.empty(0, np.int32),
            np.empty(0),
            np.zeros((3, nNodes)),
            np.empty(0),
        )
    eFArr = np.asarray(eF, np.int32)
    eUArr = np.asarray(eU, np.int32)
    eTArr = np.asarray(eT, np.int32)
    eWArr = np.asarray(eW, np.float64)
    edgeIdx = np.arange(nEdges, dtype=np.int32)
    cMats: list[csr_matrix] = []
    degNodeType = np.zeros((3, nNodes), dtype=np.float64)
    for tId in range(3):
        mask = eTArr == tId
        mat = csr_matrix((np.ones(int(mask.sum()), dtype=np.float64), (eUArr[mask], edgeIdx[mask])), shape=(nNodes, nEdges))
        cMats.append(mat)
        degNodeType[tId] = np.asarray(mat.sum(axis=1)).ravel()
    fMat = csr_matrix((np.ones(nEdges, dtype=np.float64), (eFArr, edgeIdx)), shape=(fIdx, nEdges))
    return cMats, fMat, eFArr, eUArr, eTArr, eWArr, degNodeType, np.asarray(fDeg, dtype=np.float64)


def bpOneStepOperator(
    mu: np.ndarray, phiAc: np.ndarray, cMats: list[csr_matrix], fMat: csr_matrix,
    eF: np.ndarray, eU: np.ndarray, eT: np.ndarray, eW: np.ndarray, degNodeType: np.ndarray, fDeg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Single double-normalized cavity-excluded BP operator T(mu) via SciPy CSR SpMM (L_T <= 0.80)."""
    sMat = np.vstack([cMats[t] @ mu for t in range(3)])
    nodeMeans = np.where(degNodeType > 0.0, sMat / np.maximum(1.0, degNodeType), 0.0)
    nodeTotal = BETA_TEMP * nodeMeans[0] + BETA_VERT * nodeMeans[1] + BETA_MOT * nodeMeans[2]
    degSame = degNodeType[eT, eU]
    meanSameCav = np.where(degSame > 1.0, (sMat[eT, eU] - mu) / np.maximum(1.0, degSame - 1.0), 0.0)
    betaEdge = np.asarray(BETA_BY_TYPE, dtype=np.float64)[eT]
    mCav = np.clip(nodeTotal[eU] - betaEdge * nodeMeans[eT, eU] + betaEdge * meanSameCav, -MU_TOT, MU_TOT)
    qEdge = phiAc[eU] + mCav
    zEdge = np.where(np.isfinite(qEdge), eW * np.tanh(np.clip(qEdge, -20.0, 20.0) * 0.5), 0.0)
    fSum = fMat @ zEdge
    muTilde = np.clip((fSum[eF] - zEdge) / np.maximum(1.0, fDeg[eF] - 1.0), -MU_MAX, MU_MAX)
    return muTilde, np.clip(nodeTotal, -MU_TOT, MU_TOT)


def runDampedFactorBp(
    phiAc: np.ndarray, factorGroups: list[tuple[str, list[int], list[float]]],
    *, nIters: int = MAX_BP_ITERS, dampingLambda: float = KM_LAMBDA,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run KM-damped cavity-excluded CSR SpMM BP; returns (finalQ, bpDelta, maxContractionRatio)."""
    if isinstance(nIters, bool) or not isinstance(nIters, int) or nIters < 1:
        raise ValueError(f"nIters must be an int >= 1, got {nIters!r}")
    if isinstance(dampingLambda, bool) or not math.isfinite(float(dampingLambda)) or not (0.0 < float(dampingLambda) < 1.0):
        raise ValueError(f"dampingLambda must satisfy 0 < dampingLambda < 1, got {dampingLambda!r}")
    lam = float(dampingLambda)
    phi = np.asarray(phiAc, dtype=np.float64)
    nNodes = int(phi.shape[0])
    ops = _buildBpOperators(nNodes, factorGroups)
    if ops[3].size == 0 or nNodes == 0:
        return phi.copy(), np.zeros(nNodes, dtype=np.float64), 0.0
    mu = np.zeros(ops[3].size, dtype=np.float64)
    prevDelta: float | None = None
    maxContraction = 0.0
    for _ in range(nIters):
        muTilde, _ = bpOneStepOperator(mu, phi, *ops)
        muNext = (1.0 - lam) * mu + lam * muTilde
        stepDelta = float(np.max(np.abs(muNext - mu)))
        if prevDelta is not None and prevDelta > 1e-12:
            maxContraction = max(maxContraction, stepDelta / prevDelta)
        prevDelta = stepDelta
        mu = muNext
    _, bpDelta = bpOneStepOperator(mu, phi, *ops)
    return np.where(np.isfinite(phi), phi + bpDelta, -np.inf), bpDelta, round(maxContraction, 6)


def _resolveMeterBeatStep(graph: CandidateNoteGraph) -> tuple[int, float, float]:
    bpm = graph.tempoBpm
    if isinstance(bpm, bool) or not math.isfinite(float(bpm)) or float(bpm) <= 0.0:
        raise ValueError(f"tempoBpm must be finite and > 0, got {bpm!r}")
    quarterBpb = beatsPerBarForMeter(int(graph.timeSigNum), int(graph.timeSigDen))
    spb = 60.0 / max(20.0, float(bpm))
    stepBeats = resolveBeatStepForMeter(int(graph.timeSigNum), int(graph.timeSigDen), graph.beatTimesSec, spb, None)
    beatSec = spb * (quarterBpb / max(0.25, stepBeats))
    return max(1, int(round(stepBeats))), stepBeats, beatSec


def _activeBeatsByInst(graph: CandidateNoteGraph) -> dict[str, set[int]]:
    _, _, beatSec = _resolveMeterBeatStep(graph)
    bts = graph.beatTimesSec
    useDyn = len(bts) >= 2
    out: dict[str, set[int]] = defaultdict(set)
    for n in graph.notes:
        bp = mapTimeToFractionalBeat(float(n.onsetSec), bts, graph.tempoBpm) if useDyn else max(0.0, float(n.onsetSec) / beatSec)
        out[n.instrumentId].add(max(0, int(math.floor(max(0.0, bp) + 0.045))))
    return out


def _restVetoReason(
    prop: GapWitnessProposal, ac: AcousticGrayZoneResult, bpb: int,
    phraseFinalBars: set[int], activeBeats: dict[str, set[int]],
    downbeatBeatIndices: list[int] | None = None,
) -> str | None:
    """Enforce Dual-Evidence Law (zScore > 0), V2 phrase-final drop (NaN-safe), and V3 active-beat window."""
    if (not ac.passesAcoustic) or (not math.isfinite(float(ac.zScore))) or float(ac.zScore) <= Z_ABSTAIN_FLOOR:
        return f"A_veto:{ac.channel}"
    phraseTailStart = 0 if bpb <= 1 else (bpb // 2)
    rmsFinite = math.isfinite(float(ac.frameRmsRelDb))
    if prop.measureNumber in phraseFinalBars and prop.beatInBar >= phraseTailStart and ((not rmsFinite) or float(ac.frameRmsRelDb) <= -8.0):
        return "V2_phrase_final_drop"
    if not rmsFinite:
        return "A_veto:non_finite_rms"
    from engine.structure.BarGridSSOT import measureBeatToBeatIndex

    bAbs = measureBeatToBeatIndex(prop.measureNumber, prop.beatInBar, downbeatBeatIndices, bpb)
    instSet = activeBeats.get(prop.instrumentId, set())
    if not ({bAbs - 2, bAbs - 1, bAbs, bAbs + 1, bAbs + 2} & instSet):
        return "V3_multi_beat_tacet"
    return None


def acousticUncertaintyBell(ac: AcousticGrayZoneResult) -> float:
    if (not ac.passesAcoustic) or ac.channel in ("veto_silence", "veto_vacuum", "abstain"):
        return 0.0
    if (not math.isfinite(float(ac.zScore))) or float(ac.zScore) <= Z_ABSTAIN_FLOOR:
        return 0.0
    if math.isfinite(float(ac.marginS0)) and abs(float(ac.marginS0)) < 1e6:
        logit = float(np.clip(_AC_BELL_SCALE_S0 * (float(ac.marginS0) - _AC_BELL_CENTER_S0), -40.0, 40.0))
    else:
        logit = float(np.clip(0.85 * float(ac.zScore), -40.0, 40.0))
    pAc = 1.0 / (1.0 + math.exp(-logit))
    return float(np.clip(4.0 * pAc * (1.0 - pAc), 0.0, 1.0))


def computeBoundedDnaBias(ac: AcousticGrayZoneResult, barAlpha: float, rawDnaLogOdds: float) -> float:
    if (not math.isfinite(float(barAlpha))) or (not math.isfinite(float(rawDnaLogOdds))):
        raise ValueError(f"DNA bias inputs must be finite, got alpha={barAlpha!r}, raw={rawDnaLogOdds!r}")
    alpha = float(np.clip(float(barAlpha), 0.0, 1.0))
    return float(np.clip(acousticUncertaintyBell(ac) * alpha * float(rawDnaLogOdds), -DNA_LOG_ODDS_CAP, DNA_LOG_ODDS_CAP))


def _computeCandidatePhi(
    proposals: list[GapWitnessProposal], acResults: list[AcousticGrayZoneResult], vetoes: list[str | None],
    nAnchors: int = 0, dnaAlphaBar: float = 0.0, dnaBarAlphas: dict[int, float] | None = None,
    dnaPitchLogPriors: dict[tuple[int, int], float] | None = None,
) -> np.ndarray:
    phi = np.full(len(proposals) + max(0, int(nAnchors)), -np.inf, dtype=np.float64)
    for idx, (prop, ac, veto) in enumerate(zip(proposals, acResults, vetoes)):
        _validateProposal(prop)
        if veto is not None or prop.contraCount > 0 or (not math.isfinite(float(ac.zScore))) or float(ac.zScore) <= Z_ABSTAIN_FLOOR:
            phi[idx] = -np.inf
        else:
            rawSym = 1.15 + 0.45 * min(prop.witnessCount, 4) + 0.60 * (float(prop.structuralConfidence) - 0.70)
            phiSym = min(SYM_PRIOR_CAP, rawSym)
            rawDna = dnaPitchLogPriors.get((prop.measureNumber, prop.midiPitch), 0.0) if dnaPitchLogPriors else 0.0
            barAlpha = dnaBarAlphas.get(prop.measureNumber, dnaAlphaBar) if dnaBarAlphas else dnaAlphaBar
            dnaBias = computeBoundedDnaBias(ac, barAlpha, rawDna) if rawDna != 0.0 else 0.0
            phi[idx] = BASE_GAP_LOG_PRIOR + phiSym + 0.85 * float(ac.zScore) + dnaBias
    return phi


def _bestInstVertGroup(proposals: list[GapWitnessProposal], gIdxs: list[int], phi: np.ndarray) -> list[int]:
    if len(gIdxs) <= 1:
        return gIdxs
    s3ByPc: dict[int, list[int]] = defaultdict(list)
    for i in gIdxs:
        if proposals[i].sourceKind == "S3_vertical_octave":
            s3ByPc[proposals[i].midiPitch % 12].append(i)
    bestOct = max(
        (grp for grp in s3ByPc.values() if len({proposals[i].midiPitch for i in grp}) >= 2),
        key=lambda grp: (len(grp), sum(float(phi[i]) for i in grp)),
        default=[],
    )
    if bestOct:
        return sorted(bestOct)
    return [max(gIdxs, key=lambda i: (float(phi[i]), -proposals[i].midiPitch, -i))]


def _selectVerticalFactorMembers(
    proposals: list[GapWitnessProposal], idxs: list[int], phi: np.ndarray,
) -> list[int]:
    byInst: dict[str, list[int]] = defaultdict(list)
    for i in idxs:
        byInst[proposals[i].instrumentId].append(i)
    chosen = sorted(i for grp in byInst.values() for i in _bestInstVertGroup(proposals, grp, phi))
    return chosen if len(chosen) >= 2 else []


def _buildCandidateFactorGraph(
    proposals: list[GapWitnessProposal], acResults: list[AcousticGrayZoneResult],
    vetoes: list[str | None], cleanedAnchorBars: set[int],
    dnaAlphaBar: float = 0.0, dnaBarAlphas: dict[int, float] | None = None,
    dnaPitchLogPriors: dict[tuple[int, int], float] | None = None,
) -> tuple[np.ndarray, list[tuple[str, list[int], list[float]]]]:
    """Build peer-only cavity-excluded factor graph without motif double-counting or vetoed-node dilution."""
    _ = cleanedAnchorBars
    phi = _computeCandidatePhi(proposals, acResults, vetoes, 0, dnaAlphaBar, dnaBarAlphas, dnaPitchLogPriors)
    motG: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    tempG: dict[tuple[str, int], list[int]] = defaultdict(list)
    vertG: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for idx, (prop, veto) in enumerate(zip(proposals, vetoes)):
        if veto is not None or prop.contraCount > 0 or not math.isfinite(float(phi[idx])):
            continue
        tempG[(prop.instrumentId, prop.measureNumber)].append(idx)
        vertG[(prop.measureNumber, prop.beatInBar, prop.slotIndex)].append(idx)
        for wBar in sorted(set(prop.witnessBars)):
            motG[(prop.instrumentId, prop.sourceKind, wBar)].append(idx)
    factors: list[tuple[str, list[int], list[float]]] = []
    for _, idxs in sorted(motG.items()):
        if len(idxs) >= 2:
            factors.append(("mot", idxs, [0.90] * len(idxs)))
    for _, idxs in sorted(tempG.items()):
        if len(idxs) >= 2:
            factors.append(("temp", idxs, [0.85] * len(idxs)))
    for _, idxs in sorted(vertG.items()):
        vertIdxs = _selectVerticalFactorMembers(proposals, idxs, phi)
        if vertIdxs:
            factors.append(("vert", vertIdxs, [0.85] * len(vertIdxs)))
    return phi, factors


def _isUnanimousTupletBar(ds: list[RedNoteDecision]) -> bool:
    strongTuplets = sum(
        1 for d in ds
        if d.sourceKind in _TUPLET_KINDS and d.witnessCount >= 3 and d.contraCount == 0 and d.posteriorProb >= 0.85
    )
    return strongTuplets >= 2


def _computeUnanimousSets(ranked: list[RedNoteDecision]) -> tuple[set[tuple[str, int]], set[int]]:
    byInstBar: dict[tuple[str, int], list[RedNoteDecision]] = defaultdict(list)
    for d in ranked:
        byInstBar[(d.instrumentId, d.measureNumber)].append(d)
    uPairs = {k for k, ds in byInstBar.items() if _isUnanimousTupletBar(ds)}
    return uPairs, {m for _, m in uPairs}


def _applyFatigueCaps(accepted: list[RedNoteDecision], nBlack: int, nBars: int, isTutti: bool) -> list[RedNoteDecision]:
    if not accepted:
        return []
    ranked = sorted(accepted, key=lambda d: (-d.posteriorProb, -d.witnessCount, d.measureNumber, d.beatInBar, d.slotIndex, d.instrumentId, d.midiPitch))
    uPairs, uBars = _computeUnanimousSets(ranked)
    fracCap = MAX_TUTTI_RED_FRAC if isTutti else MAX_SOLO_RED_FRAC
    barRate = MAX_TUTTI_RED_PER_BAR if isTutti else MAX_SOLO_RED_PER_BAR
    maxGlobal = max(1, min(int(math.floor(fracCap * max(1, nBlack))), int(math.floor(barRate * max(1, nBars)))))
    chosen: list[RedNoteDecision] = []
    cntInstBar: dict[tuple[str, int], int] = defaultdict(int)
    cntBar: dict[int, int] = defaultdict(int)
    for d in ranked:
        if len(chosen) >= maxGlobal:
            break
        ibKey = (d.instrumentId, d.measureNumber)
        ibCap = 2 if ibKey in uPairs else 1
        barCap = max(3, ibCap + 2) if isTutti else (3 if d.measureNumber in uBars else 2)
        if cntInstBar[ibKey] < ibCap and cntBar[d.measureNumber] < barCap:
            chosen.append(d)
            cntInstBar[ibKey] += 1
            cntBar[d.measureNumber] += 1
    chosen.sort(key=lambda d: (d.measureNumber, d.beatInBar, d.slotIndex, d.instrumentId, d.midiPitch))
    return chosen


def _buildLedgerDict(
    status: str, cleanedAnchors: set[int], rawCount: int, postBp: int,
    chosen: list[RedNoteDecision], bpIters: int, maxContraction: float,
    vetoCounts: dict[str, int] | None = None,
) -> dict[str, Any]:
    entries = [
        {
            "measure": d.measureNumber, "beat": d.beatInBar, "slot": d.slotIndex, "instrument": d.instrumentId,
            "pitch": d.midiPitch, "onset_sec": d.onsetSec, "source": d.sourceKind, "acoustic_channel": d.acousticChannel,
            "z_score": d.acousticZScore, "bp_delta_nats": d.bpDeltaNats, "log_odds": d.finalLogOdds,
            "prob": d.posteriorProb, "witness_bars": list(d.witnessBars),
        }
        for d in chosen
    ]
    return {
        "schema_version": "1.0", "status": status, "beta_sum": BETA_SUM, "km_lambda": KM_LAMBDA, "bp_iters": bpIters,
        "max_contraction_ratio": maxContraction, "cleaned_anchor_bars": sorted(cleanedAnchors),
        "raw_proposals": rawCount, "post_bp_eligible": postBp, "accepted_count": len(chosen),
        "veto_counts": dict(sorted((vetoCounts or {}).items())), "entries": entries,
    }


def _collectAcceptedDecisions(
    proposals: list[GapWitnessProposal], acResults: list[AcousticGrayZoneResult],
    vetoes: list[str | None], finalQ: np.ndarray, bpDelta: np.ndarray,
) -> list[RedNoteDecision]:
    accepted: list[RedNoteDecision] = []
    for idx, (prop, ac, veto) in enumerate(zip(proposals, acResults, vetoes)):
        qVal = float(finalQ[idx])
        if veto is not None or prop.contraCount > 0 or (not math.isfinite(float(ac.zScore))) or float(ac.zScore) <= Z_ABSTAIN_FLOOR:
            continue
        if (not math.isfinite(qVal)) or qVal < TAU_RED_LOG_ODDS:
            continue
        prob = 1.0 / (1.0 + math.exp(-min(40.0, qVal)))
        accepted.append(RedNoteDecision(
            prop.measureNumber, prop.beatInBar, prop.slotIndex, prop.instrumentId, prop.midiPitch,
            prop.onsetSec, prop.expectedDurSec, prop.sourceKind, prop.witnessCount, prop.contraCount,
            prop.witnessBars, ac.channel, round(float(ac.zScore), 3), round(float(bpDelta[idx]), 4),
            round(qVal, 4), round(prob, 4), f"{prop.sourceKind}+{ac.channel} ({prop.reason}; {ac.reason})",
        ))
    return accepted


def _resolveInputs(
    graphCleaned: CandidateNoteGraph, arb: UrtextArbitrationResult,
    hotDb: HotSpectralDB | None, stateTensor: StateTensor | None,
    proposalsOverride: list[GapWitnessProposal] | None,
) -> tuple[HotSpectralDB | None, list[GapWitnessProposal], set[int]]:
    rawHot = hotDb if hotDb is not None else (stateTensor.slots.get("hotSpectralDb") if stateTensor is not None else None)
    effHotDb = rawHot if isinstance(rawHot, HotSpectralDB) else None
    rawProposals = list(proposalsOverride) if proposalsOverride is not None else findGapMotifWitnesses(
        graphCleaned, rhoImp=arb.idiomPriors.rhoImp, rhoOdd=arb.idiomPriors.rhoOdd,
    )
    return effHotDb, _dedupProposals(rawProposals), {e.measure for e in arb.edits}


def _evaluateAllCandidates(
    graphCleaned: CandidateNoteGraph, proposals: list[GapWitnessProposal], bpb: int,
    effHotDb: HotSpectralDB | None, stateTensor: StateTensor | None, codecBandwidthHz: float | None,
) -> tuple[list[AcousticGrayZoneResult], list[str | None]]:
    phraseFinalBars = {fm.measureNumber for fm in graphCleaned.formMarkers if fm.markerType in ("fermata", "double_barline", "final_barline")}
    activeBeats = _activeBeatsByInst(graphCleaned)
    acResults = [queryAcousticGrayZone(p.midiPitch, p.onsetSec, p.expectedDurSec, effHotDb, stateTensor, codecBandwidthHz) for p in proposals]
    vetoes = [_restVetoReason(p, ac, bpb, phraseFinalBars, activeBeats, graphCleaned.downbeatBeatIndices or None) for p, ac in zip(proposals, acResults)]
    return acResults, vetoes


def _resolveTotalBars(graph: CandidateNoteGraph, totalMeasures: int | None) -> int:
    if totalMeasures is not None:
        return max(1, int(totalMeasures))
    return max(1, len(buildCanonicalBarWindows(
        graph.beatTimesSec, graph.downbeatBeatIndices,
        int(graph.timeSigNum), int(graph.timeSigDen),
        float(graph.tempoBpm), float(graph.durationSec), leadInSec=float(graph.leadInSec),
    )))


def _earlyOutput(
    status: str, tripped: bool, cleanedAnchors: set[int], rawCount: int, vetoCounts: dict[str, int] | None = None,
) -> BeliefReinforcementOutput:
    return BeliefReinforcementOutput([], _buildLedgerDict(status, cleanedAnchors, rawCount, 0, [], 0, 0.0, vetoCounts), tripped, rawCount, 0, 0.0)


def _shouldTripPostOracleBreaker(nBlack: int, proposals: list[GapWitnessProposal], vetoes: list[str | None], cbLimit: float) -> bool:
    nEligible = sum(1 for prop, veto in zip(proposals, vetoes) if veto is None and prop.contraCount == 0)
    return nBlack > 0 and nEligible >= 2 and (nEligible / float(nBlack)) > cbLimit


def runDampedBeliefReinforcement(
    graphCleaned: CandidateNoteGraph, arb: UrtextArbitrationResult, *, hotDb: HotSpectralDB | None = None,
    stateTensor: StateTensor | None = None, totalMeasures: int | None = None, isTutti: bool = False,
    codecBandwidthHz: float | None = None, proposalsOverride: list[GapWitnessProposal] | None = None,
    dnaAlphaBar: float = 0.0, dnaBarAlphas: dict[int, float] | None = None,
    dnaPitchLogPriors: dict[tuple[int, int], float] | None = None, softDna: SoftDnaSummary | None = None,
) -> BeliefReinforcementOutput:
    """Run WP-E2 Dual-Evidence KM-damped CSR SpMM BP (zero `.smmdna` mutation, deterministic ledger)."""
    nBlack = len(graphCleaned.notes)
    bpb, _, _ = _resolveMeterBeatStep(graphCleaned)
    nBars = _resolveTotalBars(graphCleaned, totalMeasures)
    effHotDb, proposals, cleanedAnchors = _resolveInputs(graphCleaned, arb, hotDb, stateTensor, proposalsOverride)
    cbLimit = CIRCUIT_BREAKER_TUTTI_FRAC if isTutti else CIRCUIT_BREAKER_SOLO_FRAC
    if not proposals:
        return _earlyOutput("abstained", False, cleanedAnchors, 0)
    if effHotDb is None and stateTensor is None:
        if nBlack > 0 and (len(proposals) / float(nBlack)) > cbLimit:
            return _earlyOutput("red_note_circuit_breaker_tripped", True, cleanedAnchors, len(proposals))
        return _earlyOutput("abstained", False, cleanedAnchors, len(proposals))
    acResults, vetoes = _evaluateAllCandidates(graphCleaned, proposals, bpb, effHotDb, stateTensor, codecBandwidthHz)
    vetoCounts = dict(Counter(v for v in vetoes if v is not None))
    if _shouldTripPostOracleBreaker(nBlack, proposals, vetoes, cbLimit):
        return _earlyOutput("red_note_circuit_breaker_tripped", True, cleanedAnchors, len(proposals), vetoCounts)
    effAlphaBar = softDna.alphaBar if (softDna is not None and dnaAlphaBar == 0.0) else dnaAlphaBar
    effBarAlphas = softDna.barAlphas if (softDna is not None and dnaBarAlphas is None) else dnaBarAlphas
    phi, factors = _buildCandidateFactorGraph(
        proposals, acResults, vetoes, cleanedAnchors, effAlphaBar, effBarAlphas, dnaPitchLogPriors,
    )
    finalQ, bpDelta, maxContraction = runDampedFactorBp(phi, factors, nIters=MAX_BP_ITERS, dampingLambda=KM_LAMBDA)
    accepted = _collectAcceptedDecisions(proposals, acResults, vetoes, finalQ, bpDelta)
    chosen = _applyFatigueCaps(accepted, nBlack, nBars, isTutti)
    status = "applied" if chosen else "abstained"
    ledger = _buildLedgerDict(status, cleanedAnchors, len(proposals), len(accepted), chosen, MAX_BP_ITERS, maxContraction, vetoCounts)
    return BeliefReinforcementOutput(chosen, ledger, False, len(proposals), MAX_BP_ITERS, maxContraction)


def runTrackABarNodeBeliefPropagation(
    graph: CandidateNoteGraph, barMatrix: Any, *,
    songDna: Any | None = None, stateTensor: StateTensor | None = None,
    dnaHeads: Any | None = None, nIters: int = MAX_BP_ITERS, dampingLambda: float = KM_LAMBDA,
) -> tuple[BarNodeStructuralPriors, list[dict[str, Any]]]:
    """Track-A KM-damped Banach-contractive DNA-H3 propagation (4 bounded soft priors, 0 pitch mutation)."""
    heads = dnaHeads if dnaHeads is not None else barMatrix.dnaHeads
    x0 = np.asarray(barMatrix.barFeaturesX0, dtype=np.float32)
    aff, embZ = barMatrix.fusedAffinity, barMatrix.barEmbeddingsZ
    pMat = heads.computeAttentionMatrix(aff, embZ)
    xCur, kEff, lam = x0.copy(), min(MAX_BP_ITERS, max(1, int(nIters))), float(dampingLambda)
    prevStep, maxCont = None, 0.0
    for _ in range(kEff):
        msg = heads.propagateGatH3(xCur, aff, embZ, precomputedP=pMat)
        xNext = (1.0 - lam) * xCur + lam * ((1.0 - BETA_SUM) * x0 + BETA_SUM * msg)
        step = float(np.max(np.abs(xNext - xCur))) if xNext.size > 0 else 0.0
        if prevStep is not None and prevStep > 1e-12:
            maxCont = max(maxCont, step / prevStep)
        prevStep, xCur = step, xNext
    extOodClamped = (songDna is None) or (float(getattr(songDna, "alphaBar", 0.0)) < 0.15)
    priors = barMatrix.decodeStructuralPriors(xCur, extOodClamped, kEff, maxCont, float(heads.empiricalLipschitz))
    probes = barMatrix.extractSiblingConflictProbes(graph)
    if stateTensor is not None:
        stateTensor.dnaSiblingConflictProbes = list(probes)
    return priors, probes
