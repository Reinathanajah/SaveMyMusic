from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from engine.coupled.AcousticGrayZoneOracle import AcousticGrayZoneResult, queryAcousticGrayZone
from engine.coupled.GapMotifWitness import GapWitnessProposal, findGapMotifWitnesses
from engine.coupled.StateTensor import StateTensor
from engine.coupled.UrtextArbitrator import UrtextArbitrationResult
from engine.Schema import CandidateNoteGraph
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.structure.BeatTracker import mapTimeToFractionalBeat

BETA_TEMP, BETA_VERT, BETA_MOT = 0.20, 0.25, 0.35
BETA_BY_TYPE: tuple[float, float, float] = (BETA_TEMP, BETA_VERT, BETA_MOT)
BETA_SUM, TYPE_INDEX = BETA_TEMP + BETA_VERT + BETA_MOT, {"temp": 0, "vert": 1, "mot": 2}
KM_LAMBDA, MAX_BP_ITERS, MU_MAX, MU_TOT = 0.5, 3, 1.5, 2.5
TAU_RED_PROB, TAU_RED_LOG_ODDS = 0.80, math.log(0.80 / 0.20)
Z_ABSTAIN_FLOOR, SYM_PRIOR_CAP, BASE_GAP_LOG_PRIOR = -2.5, 2.8, -1.60
MAX_SOLO_RED_FRAC, MAX_TUTTI_RED_FRAC, MAX_SOLO_RED_PER_BAR, MAX_TUTTI_RED_PER_BAR = 0.015, 0.050, 0.30, 0.60
CIRCUIT_BREAKER_SOLO_FRAC, CIRCUIT_BREAKER_TUTTI_FRAC = 0.050, 0.120
_TUPLET_KINDS = frozenset({"S1_subset4", "S2A_alternating_pivot", "S2B_cyclic_ostinato", "S2C_octave_cell"})

@dataclass(frozen=True)
class RedNoteDecision:
    """Verified WP-E2 advisory red-note decision passing Dual-Evidence Law + KM-damped BP + fatigue caps."""
    measureNumber: int; beatInBar: int; slotIndex: int; instrumentId: str; midiPitch: int
    onsetSec: float; expectedDurSec: float; sourceKind: str; witnessCount: int; contraCount: int
    witnessBars: tuple[int, ...]; acousticChannel: str; acousticZScore: float
    bpDeltaNats: float; finalLogOdds: float; posteriorProb: float; reason: str

@dataclass(frozen=True)
class BeliefReinforcementOutput:
    """Deterministic run-local output of `runDampedBeliefReinforcement` (ZERO `.smmdna` mutation)."""
    decisions: list[RedNoteDecision]; ledger: dict[str, Any]; circuitBreakerTripped: bool
    rawProposalCount: int; bpIterations: int; maxContractionRatio: float

def _buildBpOperators(nNodes: int, factorGroups: list[tuple[str, list[int], list[float]]]) -> tuple:
    eF, eU, eT, eW, fDeg, fIdx = [], [], [], [], [], 0
    for kind, nodes, weights in factorGroups:
        if len(nodes) < 2 or kind not in TYPE_INDEX:
            continue
        tId = TYPE_INDEX[kind]
        for u, w in zip(nodes, weights):
            eF.append(fIdx); eU.append(int(u)); eT.append(tId); eW.append(float(np.clip(w, 0.0, 1.0)))
        fDeg.append(float(len(nodes))); fIdx += 1
    nEdges = len(eU)
    if nEdges == 0:
        return [csr_matrix((nNodes, 0))] * 3, csr_matrix((0, 0)), np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0), np.zeros((3, nNodes)), np.empty(0)
    eFArr, eUArr, eTArr, eWArr = np.asarray(eF, np.int32), np.asarray(eU, np.int32), np.asarray(eT, np.int32), np.asarray(eW, np.float64)
    edgeIdx, cMats, degNodeType = np.arange(nEdges, dtype=np.int32), [], np.zeros((3, nNodes), dtype=np.float64)
    for tId in range(3):
        mask = eTArr == tId
        mat = csr_matrix((np.ones(int(mask.sum()), dtype=np.float64), (eUArr[mask], edgeIdx[mask])), shape=(nNodes, nEdges))
        cMats.append(mat); degNodeType[tId] = np.asarray(mat.sum(axis=1)).ravel()
    return cMats, csr_matrix((np.ones(nEdges, dtype=np.float64), (eFArr, edgeIdx)), shape=(fIdx, nEdges)), eFArr, eUArr, eTArr, eWArr, degNodeType, np.asarray(fDeg, dtype=np.float64)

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
    """Run K<=3 KM-damped (lambda=0.5) cavity-excluded CSR SpMM BP; returns (finalQ, bpDelta, maxStepDelta)."""
    phi = np.asarray(phiAc, dtype=np.float64)
    nNodes = int(phi.shape[0])
    ops = _buildBpOperators(nNodes, factorGroups)
    if ops[3].size == 0 or nNodes == 0:
        return phi.copy(), np.zeros(nNodes, dtype=np.float64), 0.0
    mu, maxDelta = np.zeros(ops[3].size, dtype=np.float64), 0.0
    for _ in range(max(1, min(MAX_BP_ITERS, int(nIters)))):
        muTilde, _ = bpOneStepOperator(mu, phi, *ops)
        muNext = (1.0 - dampingLambda) * mu + dampingLambda * muTilde
        maxDelta = max(maxDelta, float(np.max(np.abs(muNext - mu))))
        mu = muNext
    _, bpDelta = bpOneStepOperator(mu, phi, *ops)
    return np.where(np.isfinite(phi), phi + bpDelta, -np.inf), bpDelta, round(maxDelta, 6)

def _activeBeatsByInst(graph: CandidateNoteGraph) -> dict[str, set[int]]:
    bts, spb, useDyn = graph.beatTimesSec, 60.0 / max(20.0, float(graph.tempoBpm)), len(graph.beatTimesSec) >= 2
    out: dict[str, set[int]] = defaultdict(set)
    for n in graph.notes:
        bp = mapTimeToFractionalBeat(float(n.onsetSec), bts, graph.tempoBpm) if useDyn else max(0.0, float(n.onsetSec) / spb)
        out[n.instrumentId].add(max(0, int(math.floor(max(0.0, bp) + 0.045))))
    return out

def _restVetoReason(prop: GapWitnessProposal, ac: AcousticGrayZoneResult, bpb: int, phraseFinalBars: set[int], activeBeats: dict[str, set[int]]) -> str | None:
    if (not ac.passesAcoustic) or ac.zScore < Z_ABSTAIN_FLOOR:
        return f"A_veto:{ac.channel}"
    if prop.measureNumber in phraseFinalBars and prop.beatInBar >= max(1, bpb - 1) and ac.frameRmsRelDb <= -8.0:
        return "V2_phrase_final_drop"
    bAbs, instSet = (prop.measureNumber - 1) * bpb + prop.beatInBar, activeBeats.get(prop.instrumentId, set())
    if not ({bAbs - 2, bAbs - 1, bAbs + 1, bAbs + 2} & instSet):
        return "V3_multi_beat_tacet"
    return None

def _computeCandidatePhi(proposals: list[GapWitnessProposal], acResults: list[AcousticGrayZoneResult], vetoes: list[str | None], nAnchors: int) -> np.ndarray:
    phi = np.full(len(proposals) + nAnchors, 4.0, dtype=np.float64)
    for idx, (prop, ac, veto) in enumerate(zip(proposals, acResults, vetoes)):
        if veto is not None or prop.contraCount > 0:
            phi[idx] = -np.inf
        else:
            phiSym = min(SYM_PRIOR_CAP, 1.15 + 0.45 * min(prop.witnessCount, 4) + 0.60 * (prop.structuralConfidence - 0.70))
            phi[idx] = BASE_GAP_LOG_PRIOR + phiSym + 0.85 * float(ac.zScore)
    return phi

def _buildCandidateFactorGraph(
    proposals: list[GapWitnessProposal], acResults: list[AcousticGrayZoneResult], vetoes: list[str | None], cleanedAnchorBars: set[int],
) -> tuple[np.ndarray, list[tuple[str, list[int], list[float]]]]:
    anchorSet = set(cleanedAnchorBars)
    for p in proposals:
        anchorSet.update(p.witnessBars)
    barToAnchor = {b: len(proposals) + idx for idx, b in enumerate(sorted(anchorSet))}
    phi = _computeCandidatePhi(proposals, acResults, vetoes, len(barToAnchor))
    motG, tempG, vertG = defaultdict(list), defaultdict(list), defaultdict(list)
    for idx, prop in enumerate(proposals):
        tempG[(prop.instrumentId, prop.measureNumber)].append(idx)
        vertG[(prop.measureNumber, prop.beatInBar, prop.slotIndex)].append(idx)
        for wBar in prop.witnessBars:
            motG[(prop.instrumentId, prop.sourceKind, wBar)].append(idx)
    factors: list[tuple[str, list[int], list[float]]] = [
        ("mot", idxs + [barToAnchor[wBar]], [0.90] * len(idxs) + [1.0 if wBar in cleanedAnchorBars else 0.85])
        for (_, _, wBar), idxs in sorted(motG.items())
    ]
    for kind, grp in (("temp", tempG), ("vert", vertG)):
        for _, idxs in sorted(grp.items()):
            if len(idxs) >= 2:
                factors.append((kind, idxs, [0.85] * len(idxs)))
    return phi, factors

def _isUnanimousTupletBar(ds: list[RedNoteDecision]) -> bool:
    if len(ds) < 2:
        return False
    for d in ds:
        if d.sourceKind not in _TUPLET_KINDS or d.witnessCount < 3 or d.contraCount != 0 or d.posteriorProb < 0.85:
            return False
    return True

def _computeUnanimousSets(ranked: list[RedNoteDecision]) -> tuple[set[tuple[str, int]], set[int]]:
    byInstBar: dict[tuple[str, int], list[RedNoteDecision]] = defaultdict(list)
    for d in ranked:
        byInstBar[(d.instrumentId, d.measureNumber)].append(d)
    uPairs = {k for k, ds in byInstBar.items() if _isUnanimousTupletBar(ds)}
    return uPairs, {m for _, m in uPairs}

def _applyFatigueCaps(accepted: list[RedNoteDecision], nBlack: int, nBars: int, isTutti: bool) -> list[RedNoteDecision]:
    ranked = sorted(accepted, key=lambda d: (-d.posteriorProb, -d.witnessCount, d.measureNumber, d.beatInBar, d.slotIndex, d.instrumentId, d.midiPitch))
    uPairs, uBars = _computeUnanimousSets(ranked)
    fracCap = MAX_TUTTI_RED_FRAC if isTutti else MAX_SOLO_RED_FRAC
    barRate = MAX_TUTTI_RED_PER_BAR if isTutti else MAX_SOLO_RED_PER_BAR
    maxGlobal = min(int(math.floor(fracCap * max(1, nBlack))), int(math.floor(barRate * max(1, nBars))))
    chosen, cntInstBar, cntBar = [], defaultdict(int), defaultdict(int)
    for d in ranked:
        if len(chosen) >= maxGlobal:
            break
        ibKey = (d.instrumentId, d.measureNumber)
        ibCap = 2 if ibKey in uPairs else 1
        barCap = max(3, ibCap + 2) if isTutti else (3 if d.measureNumber in uBars else 2)
        if cntInstBar[ibKey] < ibCap and cntBar[d.measureNumber] < barCap:
            chosen.append(d); cntInstBar[ibKey] += 1; cntBar[d.measureNumber] += 1
    chosen.sort(key=lambda d: (d.measureNumber, d.beatInBar, d.slotIndex, d.instrumentId, d.midiPitch))
    return chosen

def _buildLedgerDict(status: str, cleanedAnchors: set[int], rawCount: int, postBp: int, chosen: list[RedNoteDecision], bpIters: int, maxStep: float) -> dict[str, Any]:
    entries = [
        {"measure": d.measureNumber, "beat": d.beatInBar, "slot": d.slotIndex, "instrument": d.instrumentId,
         "pitch": d.midiPitch, "onset_sec": d.onsetSec, "source": d.sourceKind, "acoustic_channel": d.acousticChannel,
         "z_score": d.acousticZScore, "bp_delta_nats": d.bpDeltaNats, "log_odds": d.finalLogOdds,
         "prob": d.posteriorProb, "witness_bars": list(d.witnessBars)} for d in chosen
    ]
    return {
        "schema_version": "1.0", "status": status, "beta_sum": BETA_SUM, "km_lambda": KM_LAMBDA, "bp_iters": bpIters,
        "max_step_delta": maxStep, "cleaned_anchor_bars": sorted(cleanedAnchors), "raw_proposals": rawCount,
        "post_bp_eligible": postBp, "accepted_count": len(chosen), "entries": entries,
    }

def _collectAcceptedDecisions(proposals: list[GapWitnessProposal], acResults: list[AcousticGrayZoneResult], vetoes: list[str | None], finalQ: np.ndarray, bpDelta: np.ndarray) -> list[RedNoteDecision]:
    accepted: list[RedNoteDecision] = []
    for idx, (prop, ac, veto) in enumerate(zip(proposals, acResults, vetoes)):
        qVal = float(finalQ[idx])
        if veto is not None or not math.isfinite(qVal) or qVal < TAU_RED_LOG_ODDS:
            continue
        prob = 1.0 / (1.0 + math.exp(-min(40.0, qVal)))
        accepted.append(RedNoteDecision(prop.measureNumber, prop.beatInBar, prop.slotIndex, prop.instrumentId, prop.midiPitch, prop.onsetSec, prop.expectedDurSec, prop.sourceKind, prop.witnessCount, prop.contraCount, prop.witnessBars, ac.channel, round(ac.zScore, 3), round(float(bpDelta[idx]), 4), round(qVal, 4), round(prob, 4), f"{prop.sourceKind}+{ac.channel} ({prop.reason}; {ac.reason})"))
    return accepted

def _resolveInputs(graphCleaned: CandidateNoteGraph, arb: UrtextArbitrationResult, hotDb: HotSpectralDB | None, stateTensor: StateTensor | None, proposalsOverride: list[GapWitnessProposal] | None) -> tuple[HotSpectralDB | None, list[GapWitnessProposal], set[int]]:
    rawHot = hotDb if hotDb is not None else (stateTensor.slots.get("hotSpectralDb") if stateTensor is not None else None)
    effHotDb = rawHot if isinstance(rawHot, HotSpectralDB) else None
    proposals = list(proposalsOverride) if proposalsOverride is not None else findGapMotifWitnesses(graphCleaned, rhoImp=arb.idiomPriors.rhoImp, rhoOdd=arb.idiomPriors.rhoOdd)
    return effHotDb, proposals, {e.measure for e in arb.edits}

def _evaluateAllCandidates(graphCleaned: CandidateNoteGraph, proposals: list[GapWitnessProposal], bpb: int, effHotDb: HotSpectralDB | None, stateTensor: StateTensor | None, codecBandwidthHz: float | None) -> tuple[list[AcousticGrayZoneResult], list[str | None]]:
    phraseFinalBars = {fm.measureNumber for fm in graphCleaned.formMarkers if fm.markerType in ("fermata", "double_barline", "final_barline")}
    activeBeats = _activeBeatsByInst(graphCleaned)
    acResults = [queryAcousticGrayZone(p.midiPitch, p.onsetSec, p.expectedDurSec, effHotDb, stateTensor, codecBandwidthHz) for p in proposals]
    return acResults, [_restVetoReason(p, ac, bpb, phraseFinalBars, activeBeats) for p, ac in zip(proposals, acResults)]

def runDampedBeliefReinforcement(
    graphCleaned: CandidateNoteGraph, arb: UrtextArbitrationResult, *, hotDb: HotSpectralDB | None = None,
    stateTensor: StateTensor | None = None, totalMeasures: int | None = None, isTutti: bool = False,
    codecBandwidthHz: float | None = None, proposalsOverride: list[GapWitnessProposal] | None = None,
) -> BeliefReinforcementOutput:
    """Run WP-E2 Dual-Evidence KM-damped CSR SpMM BP (zero `.smmdna` mutation, deterministic ledger)."""
    nBlack = len(graphCleaned.notes)
    bpb = max(1, int(round(graphCleaned.timeSigNum * (4.0 / max(1, int(graphCleaned.timeSigDen))))))
    nBars = int(totalMeasures) if totalMeasures is not None else max(1, len(graphCleaned.beatTimesSec) // bpb)
    effHotDb, proposals, cleanedAnchors = _resolveInputs(graphCleaned, arb, hotDb, stateTensor, proposalsOverride)
    cbLimit = CIRCUIT_BREAKER_TUTTI_FRAC if isTutti else CIRCUIT_BREAKER_SOLO_FRAC
    if nBlack > 0 and (len(proposals) / float(nBlack)) > cbLimit:
        return BeliefReinforcementOutput([], _buildLedgerDict("red_note_circuit_breaker_tripped", cleanedAnchors, len(proposals), 0, [], 0, 0.0), True, len(proposals), 0, 0.0)
    if not proposals or (effHotDb is None and stateTensor is None):
        return BeliefReinforcementOutput([], _buildLedgerDict("abstained", cleanedAnchors, len(proposals), 0, [], 0, 0.0), False, len(proposals), 0, 0.0)
    acResults, vetoes = _evaluateAllCandidates(graphCleaned, proposals, bpb, effHotDb, stateTensor, codecBandwidthHz)
    phi, factors = _buildCandidateFactorGraph(proposals, acResults, vetoes, cleanedAnchors)
    finalQ, bpDelta, maxStep = runDampedFactorBp(phi, factors, nIters=MAX_BP_ITERS, dampingLambda=KM_LAMBDA)
    accepted = _collectAcceptedDecisions(proposals, acResults, vetoes, finalQ, bpDelta)
    chosen = _applyFatigueCaps(accepted, nBlack, nBars, isTutti)
    return BeliefReinforcementOutput(chosen, _buildLedgerDict("applied" if chosen else "abstained", cleanedAnchors, len(proposals), len(accepted), chosen, MAX_BP_ITERS, maxStep), False, len(proposals), MAX_BP_ITERS, maxStep)
