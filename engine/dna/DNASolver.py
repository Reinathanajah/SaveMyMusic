from __future__ import annotations

import logging
import math

import numpy as np
from pydantic import Field

from engine.calibration.DeTailStore import DeTailStore
from engine.coupled.DomainFusionContract import OOD_ALPHA_FLOOR
from engine.SymbolicCatalog import classifyBarCharacterSymbol
from engine.Config import CQTConfig
from engine.dna.BarPacker import packGraphToBarFootprints
from engine.dna.BitstringCodec import MASK_BASIS1, MASK_MELODY_ORNAMENT
from engine.dna.CorpusBuilder import STYLE_CATALOG
from engine.dna.CSRIndex import selectActiveStyleShelves, viterbiStyleTrajectory
from engine.dna.Schema import BarFootprintNode
from engine.dna.VEBUniverse import DNAUniverseStore, UniverseManifest
from engine.Schema import CamelModel, CandidateNoteGraph, InstrumentationPreset
from engine.SchemaBase import SoftDnaSummary
from engine.structure.BarGridSSOT import beatsPerBarForMeter, isOddAsymmetricMeter as _isOddAsymmetricMeter

_LOGGER = logging.getLogger(__name__)

_STYLE_CHROMATIC_BASE_TOLERANCE: dict[str, float] = {
    "bach": 0.18, "mozart": 0.20, "chopin": 0.52,
    "liszt": 0.72, "mahler": 0.68, "extended_modern": 0.95,
}
_BROAD_ERA_MAP: dict[str, str] = {
    "baroque": "baroque", "classical": "classical",
    "romantic_lyric": "romantic", "romantic_virtuoso": "romantic",
    "late_romantic": "romantic", "modern_extended": "modern",
}
_CHROMATIC_STYLE_KEYWORDS: tuple[str, ...] = (
    "atonal", "serial", "dodecaphon", "twelve_tone", "bartok", "scriabin",
    "prokofiev", "debussy", "ravel", "modern", "expressionis", "late_romantic",
    "chromatic", "jazz", "bebop", "fusion", "prog",
)
_BIT_SHIFTS_U64 = np.arange(64, dtype=np.uint64)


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
    betaOod: float = Field(default=1.0, ge=0.0, le=1.0)
    gammaCons: float = Field(default=1.0, ge=0.0, le=1.0)
    softAlpha: float = Field(default=1.0, ge=0.0, le=1.0)


class SongDNAProfile(CamelModel):
    """Dynamic, song-specific Music DNA synthesized across the invariant vEB universe via Dijkstra."""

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
    alphaBar: float = Field(default=1.0, ge=0.0, le=1.0)
    barAlphas: dict[int, float] = Field(default_factory=dict)


def _styleEra(styleLabel: str) -> str:
    return STYLE_CATALOG[styleLabel][0] if styleLabel in STYLE_CATALOG else "external"


def _styleBroadEra(styleLabel: str) -> str:
    """Map style to broad historical era without collapsing unrelated external styles together."""
    if styleLabel in STYLE_CATALOG:
        rawEra = STYLE_CATALOG[styleLabel][0]
        return _BROAD_ERA_MAP.get(rawEra, rawEra)
    low = styleLabel.lower()
    for key, broad in (
        ("baroque", "baroque"), ("classic", "classical"), ("romantic", "romantic"),
        ("modern", "modern"), ("atonal", "modern"), ("serial", "modern"),
    ):
        if key in low:
            return broad
    return f"external:{low}"


def _styleChromaticTolerance(styleLabel: str) -> float:
    if styleLabel in _STYLE_CHROMATIC_BASE_TOLERANCE:
        return _STYLE_CHROMATIC_BASE_TOLERANCE[styleLabel]
    low = styleLabel.lower()
    return 0.85 if any(k in low for k in _CHROMATIC_STYLE_KEYWORDS) else 0.35


def _accumulatePiecewiseBitstring(weightedPairs: list[tuple[int, int, float]]) -> tuple[int, float]:
    """Symmetric 50/50 bipolar bit-votes across (targetU64, matchedU64, weight); strict > 0 tie-break."""
    if not weightedPairs:
        return 0, 0.0
    acc = np.zeros(64, dtype=np.float64)
    totalW = 0.0
    for tU64, mU64, w in weightedPairs:
        fw = float(w)
        if not math.isfinite(fw):
            raise ValueError(f"Non-finite bitstring vote weight: {w}")
        weight = max(1e-4, fw)
        totalW += weight
        tBits = ((np.uint64(int(tU64)) >> _BIT_SHIFTS_U64) & np.uint64(1)).astype(np.float64) * 2.0 - 1.0
        mBits = ((np.uint64(int(mU64)) >> _BIT_SHIFTS_U64) & np.uint64(1)).astype(np.float64) * 2.0 - 1.0
        acc += weight * (0.50 * tBits + 0.50 * mBits)
    outU64 = sum(1 << bit for bit in range(64) if acc[bit] > 0.0)
    certainty = float(np.mean(np.abs(acc) / max(1e-9, totalW)))
    return outU64, round(float(np.clip(certainty, 0.0, 1.0)), 4)


def _dijkstraStyleTrajectory(
    barPosteriors: list[dict[str, float]], styles: list[str], switchPenalty: float = 0.75, crossEraBonus: float = 0.35,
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
    broadEras = [_styleBroadEra(s) for s in styles]
    sameEraMat = np.array([[broadEras[i] == broadEras[j] for j in range(nStyles)] for i in range(nStyles)], dtype=bool)
    trans = np.where(sameEraMat, max(0.0, switchPenalty), max(0.0, switchPenalty * (1.0 + crossEraBonus)))
    np.fill_diagonal(trans, 0.0)
    distFwd, pathIdx, totalCost, distBwd = viterbiStyleTrajectory(obsCost, trans)
    through = distFwd + distBwd - obsCost
    weights = np.exp(-np.clip(through - np.min(through, axis=1, keepdims=True), 0.0, 40.0))
    rowSums = np.sum(weights, axis=1) + 1e-12
    chosenStyles = [styles[sBest] for sBest in pathIdx]
    recursiveConfs = [round(float(np.clip(weights[b, sBest] / rowSums[b], 0.0, 1.0)), 4) for b, sBest in enumerate(pathIdx)]
    return chosenStyles, recursiveConfs, round(totalCost, 4)


def _blendTop2AndKde(perTop2: np.ndarray, perKde: np.ndarray, priorVec: np.ndarray) -> np.ndarray:
    """Blend prior-corrected sharpened top-2 with prior-corrected KDE using log-sum-exp stabilization."""
    top2 = np.maximum(perTop2, 0.0)
    priorRow = np.maximum(priorVec, 0.0)[None, :]
    peak = np.max(np.where(priorRow > 0.0, top2, 0.0), axis=1, keepdims=True)

    posTop2 = (top2 > 0.0) & (priorRow > 0.0)
    logSharp = np.where(posTop2, 4.0 * np.log(np.where(posTop2, top2, 1.0)) + np.log(np.where(posTop2, priorRow, 1.0)), -np.inf)
    maxLog = np.max(logSharp, axis=1, keepdims=True)
    hasPos = np.isfinite(maxLog)
    expShift = np.where(hasPos & posTop2, np.exp(np.clip(logSharp - np.where(hasPos, maxLog, 0.0), -60.0, 0.0)), 0.0)
    sumSharp = np.sum(expShift, axis=1, keepdims=True)
    pTop2 = np.where(sumSharp > 0.0, peak * (expShift / np.where(sumSharp > 0.0, sumSharp, 1.0)), 0.0)

    kdeAdj = np.maximum(perKde, 0.0) * priorRow
    kdeSum = np.sum(kdeAdj, axis=1, keepdims=True)
    pKde = np.where(kdeSum > 0.0, peak * (kdeAdj / np.where(kdeSum > 0.0, kdeSum, 1.0)), 0.0)
    return 0.55 * pTop2 + 0.45 * pKde


def _computeSingleStyleConsensus(
    dIntB1: float, rawKde: dict[str, float], availableStyles: list[str], restrictedSingleStyle: bool,
) -> float:
    if not availableStyles or float(rawKde.get(availableStyles[0], 0.0)) <= 1e-12:
        return 0.0
    if not restrictedSingleStyle:
        return 1.0
    excess = max(0.0, float(dIntB1) - 0.10)
    return math.exp(-((excess / 0.06) ** 2))


def _computeBarSoftAlpha(
    dIntB1: float, rawKde: dict[str, float], availableStyles: list[str], timeSigNum: int,
    totalNodes: int = 2000, timeSigDen: int = 4, restrictedSingleStyle: bool = False,
) -> tuple[float, float, float]:
    nScale = float(np.clip((2000.0 / float(max(totalNodes, 64))) ** (1.0 / 6.0), 0.75, 1.80))
    excess, sigma = max(0.0, float(dIntB1) - 0.14 * nScale), 0.07 * nScale
    betaOod = math.exp(-(excess * excess) / (2.0 * sigma * sigma)) * (0.15 if _isOddAsymmetricMeter(timeSigNum, timeSigDen) else 1.0)
    nStyles = len(availableStyles)
    if nStyles <= 1:
        gammaCons = _computeSingleStyleConsensus(dIntB1, rawKde, availableStyles, restrictedSingleStyle)
    else:
        raw = np.array([max(0.0, float(rawKde.get(st, 0.0))) for st in availableStyles], dtype=np.float64)
        total = float(np.sum(raw))
        if total <= 1e-12:
            gammaCons = 0.0
        else:
            p = raw / total
            pTilde = (p * p * p) / max(1e-12, float(np.sum(p * p * p)))
            pos = pTilde[pTilde > 1e-15]
            entTerm = max(0.0, min(1.0, 1.0 - float(-np.sum(pos * np.log(pos))) / math.log(float(nStyles))))
            topTwo = np.sort(p)[-2:]
            gammaCons = entTerm * min(1.0, max(0.0, (float(topTwo[1]) - float(topTwo[0])) / (0.25 * max(1e-12, float(topTwo[1])))))
    return round(float(np.clip(betaOod, 0.0, 1.0)), 4), round(float(np.clip(gammaCons, 0.0, 1.0)), 4), round(float(np.clip(betaOod * gammaCons, 0.0, 1.0)), 4)


def _computeAllBarSoftMetrics(
    measureNumbers: list[int], b1NormsByBar: dict[int, list[float]],
    rawB1KdeByBar: dict[int, dict[str, float]], availableStyles: list[str], timeSigNum: int,
    totalNodes: int = 2000, timeSigDen: int = 4, restrictedSingleStyle: bool = False,
) -> tuple[dict[int, tuple[float, float, float]], float]:
    metrics: dict[int, tuple[float, float, float]] = {}
    for m in measureNumbers:
        norms = b1NormsByBar.get(m)
        dInt = float(np.median(norms)) if norms else 1.0
        metrics[m] = _computeBarSoftAlpha(
            dInt, rawB1KdeByBar.get(m, {}), availableStyles, timeSigNum, totalNodes, timeSigDen,
            restrictedSingleStyle=restrictedSingleStyle,
        )
    alphaBar = float(np.mean([metrics[m][2] for m in measureNumbers])) if measureNumbers else 0.0
    return metrics, alphaBar


def _accumulateUniverseVotes(
    orderedNodes: list[BarFootprintNode], universeStore: DNAUniverseStore, availableStyles: list[str],
    stylePriorWeight: dict[str, float], effTopKAll: int, effTopKB1: int, effVebRadius: int, similarityTau: float,
    allowedStyles: set[str] | frozenset[str] | None = None,
) -> tuple[dict[int, list[BarPairMatch]], dict[int, list[BarFootprintNode]], dict[int, dict[str, float]], dict[int, list[float]], dict[int, dict[str, float]]]:
    nprobe = max(16, effVebRadius // 2)
    perAllKde, styleNames, top1All = universeStore.queryBatchForSolver(orderedNodes, basisMask=MASK_MELODY_ORNAMENT, similarityTau=similarityTau, nprobe=nprobe, topK=effTopKAll, allowedStyles=allowedStyles)
    perAllTop2, _, _ = universeStore.queryBatchForSolver(orderedNodes, basisMask=MASK_MELODY_ORNAMENT, similarityTau=similarityTau, nprobe=nprobe, topK=None, allowedStyles=allowedStyles)
    perB1Kde, _, top1B1 = universeStore.queryBatchForSolver(orderedNodes, basisMask=MASK_BASIS1, similarityTau=similarityTau, nprobe=nprobe, topK=effTopKB1, allowedStyles=allowedStyles)
    perB1Top2, _, _ = universeStore.queryBatchForSolver(orderedNodes, basisMask=MASK_BASIS1, similarityTau=similarityTau, nprobe=nprobe, topK=None, allowedStyles=allowedStyles)
    activeSet = set(availableStyles)
    priorVec = np.array([stylePriorWeight.get(stLbl, 0.0) if stLbl in activeSet else 0.0 for stLbl in styleNames], dtype=np.float64)
    perAll = _blendTop2AndKde(perAllTop2, perAllKde, priorVec)
    perB1 = _blendTop2AndKde(perB1Top2, perB1Kde, priorVec)
    matchesByBar: dict[int, list[BarPairMatch]] = {}
    nodesByBar: dict[int, list[BarFootprintNode]] = {}
    votesByBar: dict[int, dict[str, float]] = {}
    b1NormsByBar: dict[int, list[float]] = {}
    rawB1KdeByBar: dict[int, dict[str, float]] = {}

    for rowI, node in enumerate(orderedNodes):
        top1 = top1All[rowI]
        if top1 is None:
            continue
        mNum = node.measureNumber
        nodesByBar.setdefault(mNum, []).append(node)
        matchedNodeId, matchedStyle, matchedU64, topNorm, topHam, topHint = top1
        if top1B1[rowI] is not None:
            b1NormsByBar.setdefault(mNum, []).append(float(top1B1[rowI][3]))
        infoW = (0.25 + math.log1p(max(0, node.noteCount - 1))) * (1.0 + 0.55 * (node.basis1.chromaticRatio + node.basis1.harmonicTension + node.basis1.syncopationRatio))
        barVotes = votesByBar.setdefault(mNum, {st: 0.0 for st in availableStyles})
        barRawKde = rawB1KdeByBar.setdefault(mNum, {st: 0.0 for st in availableStyles})
        for sIdx, stLbl in enumerate(styleNames):
            if stLbl not in activeSet:
                continue
            simCombined = 0.70 * float(perB1[rowI, sIdx]) + 0.30 * float(perAll[rowI, sIdx])
            if simCombined > 0.0:
                barVotes[stLbl] = barVotes.get(stLbl, 0.0) + infoW * simCombined
            kdeVal = float(perB1Kde[rowI, sIdx]) * float(priorVec[sIdx])
            if kdeVal > 0.0:
                barRawKde[stLbl] = barRawKde.get(stLbl, 0.0) + infoW * kdeVal

        matchesByBar.setdefault(mNum, []).append(BarPairMatch(
            measureNumber=mNum, instrumentId=node.instrumentId, targetBitstringU64=node.bitstringU64,
            targetMortonU24=node.mortonU24, matchedNodeId=matchedNodeId, matchedStyle=matchedStyle,
            matchedBitstringU64=matchedU64, internalNorm=round(topNorm, 5), maskedHamming=round(topHam, 5),
            pairConfidence=round(float(np.clip(1.0 - topNorm, 0.0, 1.0)), 4), exemplarHint=topHint,
        ))
    return matchesByBar, nodesByBar, votesByBar, b1NormsByBar, rawB1KdeByBar


def _buildBarPosteriors(
    measureNumbers: list[int], votesByBar: dict[int, dict[str, float]], availableStyles: list[str],
) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    nStyles = max(1, len(availableStyles))
    for mNum in measureNumbers:
        rawV = votesByBar[mNum]
        # Sum strictly over availableStyles so unlisted keys never break sum == 1.0
        total = sum(max(0.0, float(rawV.get(st, 0.0))) for st in availableStyles)
        smoothEps = 0.01 * max(1e-6, total) / nStyles
        denom = max(1e-12, total + smoothEps * nStyles)
        out.append({st: round((max(0.0, float(rawV.get(st, 0.0))) + smoothEps) / denom, 5) for st in availableStyles})
    return out


def _barProtectsChromaticHarmony(st: str, barNodes: list[BarFootprintNode]) -> bool:
    maxTens = max((n.basis1.harmonicTension for n in barNodes), default=0.0)
    maxChrom = max((n.basis1.chromaticRatio for n in barNodes), default=0.0)
    if maxTens >= 0.45 or maxChrom >= 0.45:
        return True
    isChromIdiom = st in ("extended_modern", "liszt", "mahler", "chopin") or _styleChromaticTolerance(st) >= 0.75
    return bool(isChromIdiom and (maxTens >= 0.25 or maxChrom >= 0.20))


def _barRateStats(barNodes: list[BarFootprintNode]) -> tuple[int, float, float]:
    totalNotes = sum(n.noteCount for n in barNodes)
    barDur = max(0.1, max((n.endSec - n.startSec for n in barNodes), default=1.0))
    nStaves = max(1, len(barNodes))
    return totalNotes, barDur, totalNotes / (barDur * nStaves)


def _barAcousticCharacterSymbol(
    st: str, barNodes: list[BarFootprintNode], tempoBpm: float, keyMode: str = "major", beatsPerBar: float = 4.0,
) -> str:
    totalNotes, _, perStaffNps = _barRateStats(barNodes)
    maxDyn = max((n.basis2.dynamicLevelNorm for n in barNodes), default=0.55)
    lDynDb = -40.0 + 30.0 * float(maxDyn)
    legDiff = float(np.mean([n.basis2.legatoRatio - n.basis2.staccatoRatio for n in barNodes])) if barNodes else 0.0
    poly = float(totalNotes) / (max(1.0, float(beatsPerBar)) * float(max(1, len(barNodes))))
    return classifyBarCharacterSymbol(
        tempoBpm=tempoBpm, lDynDb=lDynDb, perStaffNps=perStaffNps,
        legMinusStac=legDiff, meanPitch=64.0, polyDensity=min(6.0, poly),
        keyMode=keyMode, styleOrEra=st,
    )


def _buildBarLocalContext(graph: CandidateNoteGraph, measureNumbers: list[int]) -> tuple[dict[int, float], dict[int, str]]:
    barTempos: dict[int, float] = {}
    curTempo = float(graph.tempoBpm)
    sortedTc = sorted(graph.tempoChanges, key=lambda x: x.measureNumber)
    tcIdx = 0
    for mNum in measureNumbers:
        while tcIdx < len(sortedTc) and sortedTc[tcIdx].measureNumber <= mNum:
            curTempo = float(sortedTc[tcIdx].tempoBpm)
            tcIdx += 1
        barTempos[mNum] = curTempo
    barModes: dict[int, str] = {}
    for mNum in measureNumbers:
        localKey = graph.barLocalKeys.get(mNum)
        if isinstance(localKey, (tuple, list)) and len(localKey) >= 2:
            modeTxt = str(localKey[1]).strip().lower()
            barModes[mNum] = "minor" if ("minor" in modeTxt or modeTxt == "m") else ("major" if modeTxt else str(graph.keyMode))
        elif isinstance(localKey, str) and localKey.strip():
            low = localKey.strip().lower()
            barModes[mNum] = "minor" if ("minor" in low or low.endswith("m")) else "major"
        else:
            barModes[mNum] = str(graph.keyMode)
    return barTempos, barModes


def _assemblePiecewiseDnaBars(
    measureNumbers: list[int], chosenStyles: list[str], recursiveConfs: list[float],
    barPosteriors: list[dict[str, float]], matchesByBar: dict[int, list[BarPairMatch]],
    nodesByBar: dict[int, list[BarFootprintNode]], availableStyles: list[str],
    tempoBpm: float = 96.0, keyMode: str = "major", barTempos: dict[int, float] | None = None,
    barKeyModes: dict[int, str] | None = None, barSoftMetrics: dict[int, tuple[float, float, float]] | None = None,
    beatsPerBar: float = 4.0,
) -> tuple[list[BarDNAResult], list[tuple[int, int, float]], dict[str, float], list[StyleTransition], list[int], list[float]]:
    barResults, allPairs, transitions, protectionBars, allNorms = [], [], [], [], []
    affinityAcc: dict[str, float] = {st: 0.0 for st in availableStyles}
    prevStyle: str | None = None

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
        expr = _barAcousticCharacterSymbol(
            st, barNodes, barTempos.get(mNum, tempoBpm) if barTempos else tempoBpm,
            keyMode=barKeyModes.get(mNum, keyMode) if barKeyModes else keyMode, beatsPerBar=beatsPerBar,
        )
        if prevStyle is not None and st != prevStyle:
            transitions.append(StyleTransition(measureNumber=mNum, fromStyle=prevStyle, toStyle=st, confidence=recConf))
        prevStyle = st
        betaOod, gammaCons, softAlpha = barSoftMetrics.get(mNum, (1.0, 1.0, 1.0)) if barSoftMetrics else (1.0, 1.0, 1.0)
        barResults.append(BarDNAResult(
            measureNumber=mNum, dominantStyle=st, eraGroup=_styleEra(st),
            localConfidence=round(float(post.get(st, 0.0)), 4), recursiveConfidence=recConf,
            meanInternalNorm=round(float(np.mean([pm.internalNorm for pm in pMatches])), 5),
            stylePosteriors=post, recommendedExpression=expr, protectChromaticHarmony=protect,
            barDnaU64=barU64, pairMatches=pMatches, betaOod=betaOod, gammaCons=gammaCons, softAlpha=softAlpha,
        ))
    return barResults, allPairs, affinityAcc, transitions, protectionBars, allNorms


def _universeSearchParams(
    manifest: UniverseManifest, availableStyles: list[str], topK: int, vebKeyRadius: int,
) -> tuple[dict[str, float], int, int, int]:
    posCounts = [manifest.styleCounts.get(st, 0) for st in availableStyles if manifest.styleCounts.get(st, 0) > 0]
    meanStyleCnt = float(np.mean(posCounts)) if posCounts else 1.0
    stylePriorWeight = {
        st: (float(np.clip((meanStyleCnt / float(manifest.styleCounts[st])) ** 0.35, 0.65, 1.50)) if manifest.styleCounts.get(st, 0) > 0 else 0.0)
        for st in availableStyles
    }
    big = manifest.totalNodes >= 2000
    return stylePriorWeight, max(24 if big else 10, topK), max(18 if big else 8, topK), max(48 if big else 32, vebKeyRadius)


def _summarizeSongProfile(
    pieceId: str, digest: str, chosenStyles: list[str], recursiveConfs: list[float],
    totalDijkstraCost: float, assembled: tuple, alphaBar: float | None = None,
) -> SongDNAProfile:
    barResults, allPairs, affinityAcc, transitions = assembled[0], assembled[1], assembled[2], assembled[3]
    protectionBars, allNorms = assembled[-2], assembled[-1]
    affTotal = sum(affinityAcc.values())
    normAffinity = {k: round(v / max(1e-12, affTotal), 4) for k, v in sorted(affinityAcc.items(), key=lambda kv: (-kv[1], kv[0])) if v > 1e-6}
    orderedAff = list(normAffinity.items())
    dominantStyle = orderedAff[0][0] if orderedAff else "unknown"
    barAlphas = {b.measureNumber: b.softAlpha for b in barResults}
    if alphaBar is not None:
        effAlphaBar = round(float(np.clip(alphaBar, 0.0, 1.0)), 4)
        if effAlphaBar < OOD_ALPHA_FLOOR:
            dominantStyle = "unknown"
    else:
        effAlphaBar = round(float(np.mean([b.softAlpha for b in barResults])), 4) if barResults else 1.0
    isHybrid = bool(len(set(chosenStyles)) >= 2 or (len(orderedAff) >= 2 and orderedAff[1][1] >= 0.22))
    songDnaU64, bitCertainty = _accumulatePiecewiseBitstring(allPairs)
    chromTol = sum(w * _styleChromaticTolerance(st) for st, w in normAffinity.items()) if normAffinity else 0.35
    return SongDNAProfile(
        pieceId=pieceId, universeDigest=digest,
        totalBarsAnalyzed=len(barResults), totalBarInstrumentPairs=len(allNorms),
        dominantStyle=dominantStyle, isHybridStyle=isHybrid, composerAffinity=normAffinity,
        styleTransitions=transitions, barDna=barResults, songDnaU64=songDnaU64,
        songDnaHex=f"{songDnaU64:016x}", dnaBitCertainty=bitCertainty,
        meanInternalNorm=round(float(np.mean(allNorms)), 5) if allNorms else 1.0,
        meanRecursiveConfidence=round(float(np.mean(recursiveConfs)), 4) if recursiveConfs else 0.0,
        dijkstraTotalCost=totalDijkstraCost, chromaticTolerance=round(float(np.clip(chromTol, 0.0, 1.0)), 4),
        dissonanceProtectionBars=protectionBars, alphaBar=effAlphaBar, barAlphas=barAlphas,
    )


def _loadValidatedManifest(universeStore: DNAUniverseStore, preset: InstrumentationPreset) -> tuple[UniverseManifest, list[str]]:
    manifest = universeStore.readManifest()
    if manifest is None or manifest.totalNodes == 0:
        raise RuntimeError(f"Compiled DNA blackbox universe at '{universeStore.dbPath}' is empty or missing manifest.")
    if not universeStore.verifyIntegrity():
        raise RuntimeError(f"Compiled DNA blackbox universe at '{universeStore.dbPath}' failed SHA-256 integrity check.")
    if manifest.presetName and preset.name and manifest.presetName != preset.name and not manifest.presetName.startswith("universe_v2"):
        _LOGGER.warning("DNA universe preset mismatch: manifest.presetName=%r != preset.name=%r", manifest.presetName, preset.name)
    availableStyles = sorted(st for st, cnt in manifest.styleCounts.items() if cnt > 0)
    if not availableStyles:
        raise RuntimeError("DNA universe manifest contains no styles with positive node counts.")
    return manifest, availableStyles


def _resolveEffectiveStyles(
    universeStore: DNAUniverseStore, orderedNodes: list[BarFootprintNode],
    availableStyles: list[str], allowedStyles: set[str] | frozenset[str] | None,
) -> tuple[list[str], set[str] | None]:
    idx = universeStore.getHotIndex()
    if idx is None:
        if allowedStyles is not None and len(allowedStyles) == 0:
            raise ValueError("allowedStyles cannot be empty; pass None for all shelves")
        effSet = set(allowedStyles) if allowedStyles is not None else None
        return ([st for st in availableStyles if st in effSet] if effSet is not None else availableStyles), effSet
    qRaw48 = np.stack([n.planarVector48() for n in orderedNodes], axis=0).astype(np.float32, copy=False)
    effAllowed = selectActiveStyleShelves(idx, qRaw48, explicitAllowed=allowedStyles)
    return ([st for st in availableStyles if st in effAllowed], effAllowed) if effAllowed is not None else (availableStyles, None)


def solveSongDna(
    graph: CandidateNoteGraph, preset: InstrumentationPreset, universeStore: DNAUniverseStore,
    audio: np.ndarray | None = None, sampleRate: int = 44100, calibrationStore: DeTailStore | None = None,
    dynamicKey: str = "mf", cqtCfg: CQTConfig | None = None, pieceId: str = "target", topK: int = 8,
    vebKeyRadius: int = 32, switchPenalty: float = 0.75, similarityTau: float = 0.22,
    prepackedNodes: list[BarFootprintNode] | None = None,
    allowedStyles: set[str] | frozenset[str] | None = None,
) -> SongDNAProfile:
    """Stage 3++ Part C: Dynamic Per-Song Queue + Masked Joint Universe Lookup + Dijkstra."""
    manifest, availableStyles = _loadValidatedManifest(universeStore, preset)
    universeStore.loadHotIndex()
    footprints = list(prepackedNodes) if prepackedNodes is not None else packGraphToBarFootprints(
        graph=graph, preset=preset, audio=None, sampleRate=sampleRate, store=calibrationStore,
        dynamicKey=dynamicKey, cqtCfg=cqtCfg, pieceId=pieceId, styleLabel="target", includeEmptyBars=False,
    )
    if not footprints:
        return SongDNAProfile(pieceId=pieceId, universeDigest=manifest.sha256Digest, alphaBar=0.0)

    instRank = {spec.id: idx for idx, spec in enumerate(preset.instruments)}
    orderedNodes = sorted(footprints, key=lambda n: (n.measureNumber, instRank.get(n.instrumentId, 999), n.instrumentId))
    activeStyles, effAllowed = _resolveEffectiveStyles(universeStore, orderedNodes, availableStyles, allowedStyles)
    if not activeStyles:
        return SongDNAProfile(pieceId=pieceId, universeDigest=manifest.sha256Digest, alphaBar=0.0)
    stylePriorWeight, effTopKAll, effTopKB1, effVebRadius = _universeSearchParams(manifest, activeStyles, topK, vebKeyRadius)
    matchesByBar, nodesByBar, votesByBar, b1NormsByBar, rawB1KdeByBar = _accumulateUniverseVotes(
        orderedNodes, universeStore, activeStyles, stylePriorWeight, effTopKAll, effTopKB1, effVebRadius, similarityTau,
        allowedStyles=effAllowed,
    )
    measureNumbers = sorted(matchesByBar.keys())
    if not measureNumbers:
        return SongDNAProfile(pieceId=pieceId, universeDigest=manifest.sha256Digest, alphaBar=0.0)

    barPosteriors = _buildBarPosteriors(measureNumbers, votesByBar, activeStyles)
    chosenStyles, recursiveConfs, totalDijkstraCost = _dijkstraStyleTrajectory(barPosteriors, activeStyles, switchPenalty)
    barTempos, barModes = _buildBarLocalContext(graph, measureNumbers)
    barSoftMetrics, alphaBar = _computeAllBarSoftMetrics(
        measureNumbers, b1NormsByBar, rawB1KdeByBar, activeStyles, int(graph.timeSigNum), manifest.totalNodes, int(graph.timeSigDen),
        restrictedSingleStyle=(len(activeStyles) == 1 and len(availableStyles) > 1),
    )
    assembled = _assemblePiecewiseDnaBars(
        measureNumbers, chosenStyles, recursiveConfs, barPosteriors, matchesByBar, nodesByBar, activeStyles,
        tempoBpm=float(graph.tempoBpm), keyMode=str(graph.keyMode), barTempos=barTempos, barKeyModes=barModes,
        barSoftMetrics=barSoftMetrics, beatsPerBar=beatsPerBarForMeter(int(graph.timeSigNum), int(graph.timeSigDen)),
    )
    return _summarizeSongProfile(pieceId, manifest.sha256Digest, chosenStyles, recursiveConfs, totalDijkstraCost, assembled, alphaBar=alphaBar)


def summarizeSoftDna(profile: SongDNAProfile) -> SoftDnaSummary:
    if float(profile.alphaBar) < OOD_ALPHA_FLOOR:
        return SoftDnaSummary(dominantStyle="unknown", alphaBar=0.0, chromaticTolerance=0.35)
    barAlphas = dict(profile.barAlphas) if profile.barAlphas else {b.measureNumber: b.softAlpha for b in profile.barDna}
    barStyles = {b.measureNumber: b.dominantStyle for b in profile.barDna}
    return SoftDnaSummary(
        dominantStyle=profile.dominantStyle, alphaBar=profile.alphaBar,
        chromaticTolerance=profile.chromaticTolerance, barAlphas=barAlphas,
        barStyles=barStyles, styleAffinities=dict(profile.composerAffinity),
    )
