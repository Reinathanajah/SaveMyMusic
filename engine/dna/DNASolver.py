from __future__ import annotations

import math

import numpy as np
from pydantic import Field

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig
from engine.dna.BarPacker import packGraphToBarFootprints
from engine.dna.BitstringCodec import MASK_ALL, MASK_BASIS1
from engine.dna.CorpusBuilder import STYLE_CATALOG
from engine.dna.CSRIndex import viterbiStyleTrajectory
from engine.dna.Schema import BarFootprintNode
from engine.dna.VEBUniverse import DNAUniverseStore, UniverseManifest
from engine.Schema import CamelModel, CandidateNoteGraph, InstrumentationPreset

# Style-level expressive & harmonic guardrails (used downstream by Stage 3++ Part D)
_STYLE_EXPRESSION_WORD: dict[str, str] = {
    "bach": "semplice",
    "mozart": "grazioso",
    "chopin": "cantabile",
    "liszt": "con fuoco",
    "mahler": "espressivo",
    "extended_modern": "molto colorato",
}

_STYLE_CHROMATIC_BASE_TOLERANCE: dict[str, float] = {
    "bach": 0.18,
    "mozart": 0.20,
    "chopin": 0.52,
    "liszt": 0.72,
    "mahler": 0.68,
    "extended_modern": 0.95,
}


class BarPairMatch(CamelModel):
    """Single (bar, instrument) pairing against the invariant vEB blackbox universe."""

    measureNumber: int = Field(ge=1)
    instrumentId: str
    targetBitstringU64: int = Field(ge=0)
    targetMortonU24: int = Field(ge=0)
    matchedNodeId: int
    matchedStyle: str
    matchedBitstringU64: int = Field(ge=0)
    internalNorm: float = Field(ge=0.0, le=1.0)
    maskedHamming: float = Field(ge=0.0, le=1.0)
    pairConfidence: float = Field(ge=0.0, le=1.0)
    exemplarHint: str


class StyleTransition(CamelModel):
    measureNumber: int = Field(ge=1)
    fromStyle: str
    toStyle: str
    confidence: float = Field(ge=0.0, le=1.0)


class BarDNAResult(CamelModel):
    """Dijkstra-smoothed stylistic DNA assignment for one measure of the target song."""

    measureNumber: int = Field(ge=1)
    dominantStyle: str
    eraGroup: str
    localConfidence: float = Field(ge=0.0, le=1.0)
    recursiveConfidence: float = Field(ge=0.0, le=1.0)
    meanInternalNorm: float = Field(ge=0.0, le=1.0)
    stylePosteriors: dict[str, float] = Field(default_factory=dict)
    recommendedExpression: str = "espressivo"
    protectChromaticHarmony: bool = False
    barDnaU64: int = Field(ge=0)
    pairMatches: list[BarPairMatch] = Field(default_factory=list)


class SongDNAProfile(CamelModel):
    """
    Dynamic, song-specific Music DNA synthesized by summing all piecewise complex data tree
    pairings across the invariant Van Emde Boas universe via Dijkstra trajectory optimization.
    """

    pieceId: str = "target"
    universeDigest: str = ""
    totalBarsAnalyzed: int = Field(default=0, ge=0)
    totalBarInstrumentPairs: int = Field(default=0, ge=0)
    dominantStyle: str = "unknown"
    isHybridStyle: bool = False
    composerAffinity: dict[str, float] = Field(default_factory=dict)
    styleTransitions: list[StyleTransition] = Field(default_factory=list)
    barDna: list[BarDNAResult] = Field(default_factory=list)
    songDnaU64: int = Field(default=0, ge=0)
    songDnaHex: str = "0000000000000000"
    dnaBitCertainty: float = Field(default=0.0, ge=0.0, le=1.0)
    meanInternalNorm: float = Field(default=1.0, ge=0.0, le=1.0)
    meanRecursiveConfidence: float = Field(default=0.0, ge=0.0, le=1.0)
    dijkstraTotalCost: float = Field(default=0.0, ge=0.0)
    chromaticTolerance: float = Field(default=0.35, ge=0.0, le=1.0)
    dissonanceProtectionBars: list[int] = Field(default_factory=list)
    recommendedExpressions: list[tuple[int, str]] = Field(default_factory=list)


def _styleEra(styleLabel: str) -> str:
    if styleLabel in STYLE_CATALOG:
        return STYLE_CATALOG[styleLabel][0]
    return "external"


def _similarityKernel(internalNorm: float, tau: float = 0.22) -> float:
    return math.exp(-((internalNorm / max(1e-4, tau)) ** 2) * 0.5)


def _accumulatePiecewiseBitstring(
    weightedPairs: list[tuple[int, int, float]],
) -> tuple[int, float]:
    """
    Sum piecewise bipolar bit-votes across all paired (target_u64, matched_u64, weight)
    nodes to produce a single measurable 64-bit DNA bitstring + bit certainty in [0, 1].
    """
    if not weightedPairs:
        return 0, 0.0
    acc = np.zeros(64, dtype=np.float64)
    totalW = 0.0
    for tU64, mU64, w in weightedPairs:
        weight = max(1e-4, float(w))
        totalW += weight
        for bit in range(64):
            tb = 1.0 if ((tU64 >> bit) & 1) else -1.0
            mb = 1.0 if ((mU64 >> bit) & 1) else -1.0
            acc[bit] += weight * (0.60 * tb + 0.40 * mb)

    outU64 = 0
    for bit in range(64):
        if acc[bit] >= 0.0:
            outU64 |= 1 << bit
    certainty = float(np.mean(np.abs(acc) / max(1e-9, totalW)))
    return outU64, round(float(np.clip(certainty, 0.0, 1.0)), 4)


def _dijkstraStyleTrajectory(
    barPosteriors: list[dict[str, float]],
    styles: list[str],
    switchPenalty: float = 0.75,
    crossEraBonus: float = 0.35,
) -> tuple[list[str], list[float], float]:
    """Exact min-cost style trajectory across bars using vectorized forward+backward NumPy Viterbi."""
    nBars, nStyles = len(barPosteriors), len(styles)
    if nBars == 0 or nStyles == 0:
        return [], [], 0.0
    eps = 1e-4
    obsCost = np.array(
        [[-math.log(max(eps, min(1.0, float(post.get(st, eps))))) for st in styles] for post in barPosteriors],
        dtype=np.float64,
    )
    eras = [_styleEra(s) for s in styles]
    sameEraMat = np.array([[eras[i] == eras[j] for j in range(nStyles)] for i in range(nStyles)], dtype=bool)
    trans = np.where(
        sameEraMat,
        max(0.0, switchPenalty),
        max(0.0, switchPenalty * (1.0 + crossEraBonus)),
    )
    np.fill_diagonal(trans, 0.0)

    distFwd, pathIdx, totalCost, distBwd = viterbiStyleTrajectory(obsCost, trans)
    through = distFwd + distBwd - obsCost
    shifted = through - np.min(through, axis=1, keepdims=True)
    weights = np.exp(-np.clip(shifted, 0.0, 40.0))
    rowSums = np.sum(weights, axis=1) + 1e-12
    chosenStyles = [styles[sBest] for sBest in pathIdx]
    recursiveConfs = [
        round(float(np.clip(weights[b, sBest] / rowSums[b], 0.0, 1.0)), 4)
        for b, sBest in enumerate(pathIdx)
    ]
    return chosenStyles, recursiveConfs, round(totalCost, 4)


def _blendTop2AndKde(perTop2: np.ndarray, perKde: np.ndarray, priorVec: np.ndarray) -> np.ndarray:
    """Blend peak-confidence-weighted sharpened per-idiom top-2 (`tau/2`) with prior-corrected local KDE."""
    top2 = np.maximum(perTop2, 0.0)
    peak = np.max(top2, axis=1, keepdims=True)
    sharpTop2 = np.power(top2, 4.0)
    pTop2 = peak * (sharpTop2 / np.maximum(np.sum(sharpTop2, axis=1, keepdims=True), 1e-12))
    kdeAdj = np.maximum(perKde, 0.0) * priorVec[None, :]
    pKde = peak * (kdeAdj / np.maximum(np.sum(kdeAdj, axis=1, keepdims=True), 1e-12))
    return 0.55 * pTop2 + 0.45 * pKde


def _accumulateUniverseVotes(
    orderedNodes: list[BarFootprintNode],
    universeStore: DNAUniverseStore,
    availableStyles: list[str],
    stylePriorWeight: dict[str, float],
    effTopKAll: int,
    effTopKB1: int,
    effVebRadius: int,
    similarityTau: float,
) -> tuple[dict[int, list[BarPairMatch]], dict[int, list[BarFootprintNode]], dict[int, dict[str, float]]]:
    nprobe = max(16, effVebRadius // 2)
    # H-05: Weight 0.70*MASK_BASIS1 + 0.30*MASK_ALL & blend 0.55*perIdiomTop2 + 0.45*localKDE
    perAllKde, styleNames, top1All = universeStore.queryBatchForSolver(
        orderedNodes, basisMask=MASK_ALL, similarityTau=similarityTau, nprobe=nprobe, topK=effTopKAll,
    )
    perAllTop2, _, _ = universeStore.queryBatchForSolver(
        orderedNodes, basisMask=MASK_ALL, similarityTau=similarityTau, nprobe=nprobe, topK=None,
    )
    perB1Kde, _, _ = universeStore.queryBatchForSolver(
        orderedNodes, basisMask=MASK_BASIS1, similarityTau=similarityTau, nprobe=nprobe, topK=effTopKB1,
    )
    perB1Top2, _, _ = universeStore.queryBatchForSolver(
        orderedNodes, basisMask=MASK_BASIS1, similarityTau=similarityTau, nprobe=nprobe, topK=None,
    )
    priorVec = np.array([stylePriorWeight.get(stLbl, 1.0) for stLbl in styleNames], dtype=np.float64)
    perAll = _blendTop2AndKde(perAllTop2, perAllKde, priorVec)
    perB1 = _blendTop2AndKde(perB1Top2, perB1Kde, priorVec)
    matchesByBar: dict[int, list[BarPairMatch]] = {}
    nodesByBar: dict[int, list[BarFootprintNode]] = {}
    votesByBar: dict[int, dict[str, float]] = {}

    for rowI, node in enumerate(orderedNodes):
        mNum = node.measureNumber
        nodesByBar.setdefault(mNum, []).append(node)
        top1 = top1All[rowI]
        if top1 is None:
            continue
        matchedNodeId, matchedStyle, matchedU64, topNorm, topHam, topHint = top1
        # Transition-aware information weight (no topNorm double-counting; Gaussian kernel weights by distance)
        infoW = (0.25 + math.log1p(max(0, node.noteCount - 1))) * (
            1.0 + 0.55 * (node.basis1.chromaticRatio + node.basis1.harmonicTension + node.basis1.syncopationRatio)
        )
        barVotes = votesByBar.setdefault(mNum, {st: 0.0 for st in availableStyles})
        for sIdx, stLbl in enumerate(styleNames):
            simCombined = 0.70 * float(perB1[rowI, sIdx]) + 0.30 * float(perAll[rowI, sIdx])
            if simCombined > 0.0:
                barVotes[stLbl] = barVotes.get(stLbl, 0.0) + infoW * simCombined

        matchesByBar.setdefault(mNum, []).append(
            BarPairMatch(
                measureNumber=mNum, instrumentId=node.instrumentId,
                targetBitstringU64=node.bitstringU64, targetMortonU24=node.mortonU24,
                matchedNodeId=matchedNodeId, matchedStyle=matchedStyle,
                matchedBitstringU64=matchedU64, internalNorm=round(topNorm, 5),
                maskedHamming=round(topHam, 5),
                pairConfidence=round(float(np.clip(1.0 - topNorm, 0.0, 1.0)), 4),
                exemplarHint=topHint,
            )
        )
    return matchesByBar, nodesByBar, votesByBar


def _buildBarPosteriors(
    measureNumbers: list[int],
    votesByBar: dict[int, dict[str, float]],
    availableStyles: list[str],
) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for mNum in measureNumbers:
        rawV = votesByBar[mNum]
        total = sum(rawV.values())
        smoothEps = 0.01 * max(1e-6, total) / len(availableStyles)
        denom = max(1e-12, total + smoothEps * len(availableStyles))
        out.append({st: round((rawV.get(st, 0.0) + smoothEps) / denom, 5) for st in availableStyles})
    return out


def _barProtectsChromaticHarmony(st: str, barNodes: list[BarFootprintNode]) -> bool:
    maxTens = max((n.basis1.harmonicTension for n in barNodes), default=0.0)
    maxChrom = max((n.basis1.chromaticRatio for n in barNodes), default=0.0)
    extended = st in ("extended_modern", "liszt", "mahler") and (maxTens >= 0.25 or maxChrom >= 0.20)
    return bool(extended or (_STYLE_CHROMATIC_BASE_TOLERANCE.get(st, 0.35) >= 0.75))


def _barRateStats(barNodes: list[BarFootprintNode]) -> tuple[int, float, float]:
    totalNotes = sum(n.noteCount for n in barNodes)
    barDur = max(0.1, max((n.endSec - n.startSec for n in barNodes), default=1.0))
    return totalNotes, barDur, totalNotes / barDur


def _resolveLoudCodaExpr(expr: str, barNodes: list[BarFootprintNode], tempoBpm: float) -> str:
    if expr != "cantabile":
        return expr
    maxDyn = max((n.basis2.dynamicLevelNorm for n in barNodes), default=0.6)
    if maxDyn >= 0.75:
        return "con fuoco" if tempoBpm > 105.0 else "appassionato"
    return expr


def _resolveBarExpression(
    st: str,
    barNodes: list[BarFootprintNode],
    tempoBpm: float,
    keyMode: str = "major",
) -> str:
    expr = _STYLE_EXPRESSION_WORD.get(st, "espressivo")
    totalNotes, barDur, nps = _barRateStats(barNodes)
    if 0 < totalNotes and nps < 2.5 and expr != "semplice":
        if keyMode == "minor":
            return "mesto"
        if expr in ("cantabile", "espressivo", "grazioso", "appassionato", "con fuoco"):
            return "espressivo"
    if expr not in ("semplice", "cantabile", "espressivo", "grazioso", "appassionato", "con fuoco"):
        return expr
    if expr == "semplice":
        return "con fuoco" if (nps > 8.0 or (tempoBpm > 105.0 and barDur < 2.6)) else expr
    if nps > 10.0 or (expr in ("cantabile", "espressivo") and tempoBpm > 135.0 and nps >= 5.0):
        return "con fuoco"
    return _resolveLoudCodaExpr(expr, barNodes, tempoBpm)


def _assemblePiecewiseDnaBars(
    measureNumbers: list[int],
    chosenStyles: list[str],
    recursiveConfs: list[float],
    barPosteriors: list[dict[str, float]],
    matchesByBar: dict[int, list[BarPairMatch]],
    nodesByBar: dict[int, list[BarFootprintNode]],
    availableStyles: list[str],
    tempoBpm: float = 96.0,
    keyMode: str = "major",
) -> tuple[list[BarDNAResult], list[tuple[int, int, float]], dict[str, float], list[StyleTransition], list[tuple[int, str]], list[int], list[float]]:
    barResults: list[BarDNAResult] = []
    allPairs: list[tuple[int, int, float]] = []
    affinityAcc: dict[str, float] = {st: 0.0 for st in availableStyles}
    transitions: list[StyleTransition] = []
    recommendedExprs: list[tuple[int, str]] = []
    protectionBars: list[int] = []
    allNorms: list[float] = []
    prevStyle: str | None = None
    prevExpr: str | None = None

    for idx, mNum in enumerate(measureNumbers):
        st, recConf, post = chosenStyles[idx], recursiveConfs[idx], barPosteriors[idx]
        pMatches, barNodes = matchesByBar[mNum], nodesByBar[mNum]
        allNorms.extend([pm.internalNorm for pm in pMatches])
        barBitPairs = [(pm.targetBitstringU64, pm.matchedBitstringU64, recConf * max(0.05, 1.0 - pm.internalNorm)) for pm in pMatches]
        barU64, _ = _accumulatePiecewiseBitstring(barBitPairs)
        allPairs.extend(barBitPairs)
        for sK, pK in post.items():
            affinityAcc[sK] = affinityAcc.get(sK, 0.0) + 0.35 * pK
        affinityAcc[st] = affinityAcc.get(st, 0.0) + 0.65 * max(0.25, recConf)

        protect = _barProtectsChromaticHarmony(st, barNodes)
        if protect:
            protectionBars.append(mNum)
        expr = _resolveBarExpression(st, barNodes, tempoBpm, keyMode=keyMode)
        if prevStyle is None or st != prevStyle or expr != prevExpr:
            recommendedExprs.append((mNum, expr))
            if prevStyle is not None and st != prevStyle:
                transitions.append(StyleTransition(measureNumber=mNum, fromStyle=prevStyle, toStyle=st, confidence=recConf))
        prevStyle, prevExpr = st, expr
        barResults.append(
            BarDNAResult(
                measureNumber=mNum, dominantStyle=st, eraGroup=_styleEra(st),
                localConfidence=round(float(post.get(st, 0.0)), 4), recursiveConfidence=recConf,
                meanInternalNorm=round(float(np.mean([pm.internalNorm for pm in pMatches])), 5),
                stylePosteriors=post, recommendedExpression=expr, protectChromaticHarmony=protect,
                barDnaU64=barU64, pairMatches=pMatches,
            )
        )
    return barResults, allPairs, affinityAcc, transitions, recommendedExprs, protectionBars, allNorms


def _universeSearchParams(
    manifest: UniverseManifest,
    availableStyles: list[str],
    topK: int,
    vebKeyRadius: int,
) -> tuple[dict[str, float], int, int, int]:
    meanStyleCnt = float(np.mean([max(1, manifest.styleCounts.get(st, 1)) for st in availableStyles]))
    stylePriorWeight = {
        st: float(np.clip((meanStyleCnt / max(1.0, float(manifest.styleCounts.get(st, 1)))) ** 0.35, 0.65, 1.50))
        for st in availableStyles
    }
    big = manifest.totalNodes >= 2000
    effTopKAll = max(24 if big else 10, topK)
    effTopKB1 = max(18 if big else 8, topK)
    effVebRadius = max(48 if big else 32, vebKeyRadius)
    return stylePriorWeight, effTopKAll, effTopKB1, effVebRadius


def _summarizeSongProfile(
    pieceId: str,
    digest: str,
    chosenStyles: list[str],
    recursiveConfs: list[float],
    totalDijkstraCost: float,
    assembled: tuple,
) -> SongDNAProfile:
    barResults, allPairs, affinityAcc, transitions, recommendedExprs, protectionBars, allNorms = assembled
    affTotal = sum(affinityAcc.values())
    normAffinity = {k: round(v / max(1e-12, affTotal), 4) for k, v in sorted(affinityAcc.items(), key=lambda kv: (-kv[1], kv[0])) if v > 1e-6}
    orderedAff = list(normAffinity.items())
    dominantStyle = orderedAff[0][0] if orderedAff else "unknown"
    isHybrid = bool(len(set(chosenStyles)) >= 2 or (len(orderedAff) >= 2 and orderedAff[1][1] >= 0.22))
    songDnaU64, bitCertainty = _accumulatePiecewiseBitstring(allPairs)
    chromTol = sum(w * _STYLE_CHROMATIC_BASE_TOLERANCE.get(st, 0.35) for st, w in normAffinity.items())
    return SongDNAProfile(
        pieceId=pieceId, universeDigest=digest,
        totalBarsAnalyzed=len(barResults), totalBarInstrumentPairs=len(allNorms),
        dominantStyle=dominantStyle, isHybridStyle=isHybrid, composerAffinity=normAffinity,
        styleTransitions=transitions, barDna=barResults, songDnaU64=songDnaU64,
        songDnaHex=f"{songDnaU64:016x}", dnaBitCertainty=bitCertainty,
        meanInternalNorm=round(float(np.mean(allNorms)), 5) if allNorms else 1.0,
        meanRecursiveConfidence=round(float(np.mean(recursiveConfs)), 4) if recursiveConfs else 0.0,
        dijkstraTotalCost=totalDijkstraCost, chromaticTolerance=round(float(np.clip(chromTol, 0.0, 1.0)), 4),
        dissonanceProtectionBars=protectionBars, recommendedExpressions=recommendedExprs,
    )


def solveSongDna(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    universeStore: DNAUniverseStore,
    audio: np.ndarray | None = None,
    sampleRate: int = 44100,
    calibrationStore: DeTailStore | None = None,
    dynamicKey: str = "mf",
    cqtCfg: CQTConfig | None = None,
    pieceId: str = "target",
    topK: int = 8,
    vebKeyRadius: int = 32,
    switchPenalty: float = 0.75,
    similarityTau: float = 0.22,
    prepackedNodes: list[BarFootprintNode] | None = None,
) -> SongDNAProfile:
    """Stage 3++ Part C: Dynamic Per-Song Queue + Masked Joint Universe Lookup + Dijkstra."""
    manifest = universeStore.readManifest()
    if manifest is None or manifest.totalNodes == 0:
        raise RuntimeError(f"Compiled DNA blackbox universe at '{universeStore.dbPath}' is empty or missing manifest.")
    if not universeStore.verifyIntegrity():
        raise RuntimeError(f"Compiled DNA blackbox universe at '{universeStore.dbPath}' failed SHA-256 integrity check.")

    universeStore.loadHotIndex()
    availableStyles = sorted(manifest.styleCounts.keys())
    if not availableStyles:
        raise RuntimeError("DNA universe manifest contains no styles.")

    stylePriorWeight, effTopKAll, effTopKB1, effVebRadius = _universeSearchParams(manifest, availableStyles, topK, vebKeyRadius)

    _ = audio  # Style matching is strictly symbolic (wComplex=0.0, audio-invariant Basis3)
    footprints = list(prepackedNodes) if prepackedNodes is not None else packGraphToBarFootprints(
        graph=graph, preset=preset, audio=None, sampleRate=sampleRate,
        store=calibrationStore, dynamicKey=dynamicKey, cqtCfg=cqtCfg,
        pieceId=pieceId, styleLabel="target", includeEmptyBars=False,
    )
    if not footprints:
        return SongDNAProfile(pieceId=pieceId, universeDigest=manifest.sha256Digest)

    instRank = {spec.id: idx for idx, spec in enumerate(preset.instruments)}
    orderedNodes = sorted(footprints, key=lambda n: (n.measureNumber, instRank.get(n.instrumentId, 999), n.instrumentId))
    matchesByBar, nodesByBar, votesByBar = _accumulateUniverseVotes(
        orderedNodes, universeStore, availableStyles, stylePriorWeight, effTopKAll, effTopKB1, effVebRadius, similarityTau
    )
    measureNumbers = sorted(matchesByBar.keys())
    if not measureNumbers:
        return SongDNAProfile(pieceId=pieceId, universeDigest=manifest.sha256Digest)

    barPosteriors = _buildBarPosteriors(measureNumbers, votesByBar, availableStyles)
    chosenStyles, recursiveConfs, totalDijkstraCost = _dijkstraStyleTrajectory(barPosteriors, availableStyles, switchPenalty)
    assembled = _assemblePiecewiseDnaBars(
        measureNumbers, chosenStyles, recursiveConfs, barPosteriors, matchesByBar, nodesByBar, availableStyles,
        tempoBpm=float(graph.tempoBpm), keyMode=str(graph.keyMode),
    )
    return _summarizeSongProfile(pieceId, manifest.sha256Digest, chosenStyles, recursiveConfs, totalDijkstraCost, assembled)
