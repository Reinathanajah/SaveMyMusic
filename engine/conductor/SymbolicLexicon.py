"""Wave-10a Feed-Forward ABRSM Symbolic Lexicon & Lagrangian Prefix-Sum Fastest-Span DP."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from engine.Schema import CandidateNoteGraph, ExpressionEvent, InstrumentationPreset, TempoCurveEvent
from engine.structure.BarGridSSOT import canonicalBarBeatRanges, canonicalBarBoundsFromGraph
from engine.SymbolicCatalog import (  # noqa: F401
    ABRSM_SYMBOL_CATALOG,
    ARCHETYPE_PROTOTYPES,
    BAR_FEAT_DIM,
    CHARACTER_ARCHETYPES,
    FEAT_WEIGHTS,
    AbrsmSymbolEntry,
    SymbolTrack,
    archetypeEraBias,
    classifyBarCharacterSymbol,
    classifyTempoHeading,
    defaultEraExpression,
    resolveEra,
    selectSymbolForArchetype,
)

_OOD_ALPHA_FLOOR: float = 0.15
_DYNAMIC_TEXT_SET: frozenset[str] = frozenset({"cresc.", "dim."})
_DYN_RANK_MAP: dict[str, float] = {
    "ppp": 0.0, "pp": 1.0, "p": 2.0, "mp": 3.0, "mf": 4.0, "f": 5.0, "ff": 6.0, "fff": 7.0,
}


@dataclass(frozen=True)
class SymbolicRegimeSpan:
    startBar: int
    endBar: int
    archetypeId: str
    symbol: str
    cost: float
    spanPriorKind: str


@dataclass(frozen=True)
class SymbolicRegimeLedger:
    spans: tuple[SymbolicRegimeSpan, ...]
    dominantEra: str
    alphaBar: float
    multibarDynamicTexts: tuple[tuple[int, str], ...]
    resumptionMarkers: tuple[tuple[int, str], ...]


def _openingSpanDynRank(dynPrefix: np.ndarray | None, r: int, m: int) -> float | None:
    if dynPrefix is None:
        return None
    startR = float(dynPrefix[r + 1] - dynPrefix[r])
    if startR <= 3.0 or startR >= 5.5:
        return startR
    nOpen = min(4, max(1, m - r))
    openR = float(dynPrefix[r + nOpen] - dynPrefix[r]) / float(nOpen)
    meanR = float(dynPrefix[m] - dynPrefix[r]) / float(max(1, m - r))
    return openR if (openR <= 3.2 or openR >= 5.5) else meanR


def _spanBestArchetype(
    r: int,
    m: int,
    p1: np.ndarray,
    p2: np.ndarray,
    minorPrefix: np.ndarray,
    era: str,
    dynPrefix: np.ndarray | None = None,
) -> tuple[int, float]:
    n = float(m - r)
    s1 = p1[m] - p1[r]
    s2 = p2[m] - p2[r]
    meanZ = s1 / n
    withinVar = np.maximum(0.0, s2 - n * meanZ * meanZ)
    baseVar = float(np.dot(FEAT_WEIGHTS, withinVar))
    minorFrac = float(minorPrefix[m] - minorPrefix[r]) / n
    meanDynRank = _openingSpanDynRank(dynPrefix, r, m)
    meanNps = max(0.0, math.pow(2.0, float(meanZ[2])) - 1.0)
    bestK, bestCost = 0, float("inf")
    for k in range(len(CHARACTER_ARCHETYPES)):
        diff = meanZ - ARCHETYPE_PROTOTYPES[k]
        loudLightPen = 18.0 if (meanDynRank is not None and meanDynRank >= 5.5 and CHARACTER_ARCHETYPES[k] == "arch_light_playful") else 0.0
        protoCost = n * (float(np.dot(FEAT_WEIGHTS, diff * diff)) + archetypeEraBias(k, era, minorFrac, meanNps, meanDynRank=meanDynRank) + loudLightPen)
        tot = baseVar + protoCost
        if tot < bestCost:
            bestCost, bestK = tot, k
    return bestK, bestCost


def _mergeAdjacentDuplicateSpans(spans: list[SymbolicRegimeSpan]) -> list[SymbolicRegimeSpan]:
    merged: list[SymbolicRegimeSpan] = []
    for sp in spans:
        if merged and merged[-1].symbol.lower() == sp.symbol.lower():
            prev = merged[-1]
            merged[-1] = SymbolicRegimeSpan(prev.startBar, sp.endBar, prev.archetypeId, prev.symbol, prev.cost + sp.cost, prev.spanPriorKind)
        else:
            merged.append(sp)
    return merged


def _reconstructSpans(
    nBars: int,
    back: list[tuple[int, int, float]],
    p1: np.ndarray,
    era: str,
    dynPrefix: np.ndarray | None = None,
) -> list[SymbolicRegimeSpan]:
    raw: list[SymbolicRegimeSpan] = []
    cur = nBars
    while cur > 0:
        prevR, kBest, segCost = back[cur]
        nSeg = float(max(1, cur - prevR))
        spanMeanZ = (p1[cur] - p1[prevR]) / nSeg
        meanDyn = _openingSpanDynRank(dynPrefix, prevR, cur)
        ent = selectSymbolForArchetype(CHARACTER_ARCHETYPES[kBest], era, featVec=spanMeanZ, meanDynRank=meanDyn)
        raw.append(SymbolicRegimeSpan(prevR + 1, cur, ent.archetypeId, ent.symbol, round(segCost, 3), ent.spanPriorKind))
        cur = prevR
    raw.reverse()
    return _mergeAdjacentDuplicateSpans(raw)


def _runSpanDp(
    nBars: int,
    p1: np.ndarray,
    p2: np.ndarray,
    minorPrefix: np.ndarray,
    breakBars: set[int],
    era: str,
    betaSpan: float,
    minInteriorSpan: int,
    dynPrefix: np.ndarray | None = None,
) -> list[tuple[int, int, float]]:
    dp = np.full(nBars + 1, 1e18, dtype=np.float64)
    dp[0] = 0.0
    back: list[tuple[int, int, float]] = [(0, 0, 0.0)] * (nBars + 1)
    for m in range(1, nBars + 1):
        for r in range(0, m):
            isBreak = r == 0 or (r in breakBars)
            if (m - r) < minInteriorSpan and m < nBars and not (isBreak and (m in breakBars)):
                continue
            kBest, segCost = _spanBestArchetype(r, m, p1, p2, minorPrefix, era, dynPrefix=dynPrefix)
            cand = float(dp[r]) + segCost + (0.0 if isBreak else betaSpan)
            if cand < dp[m]:
                dp[m] = cand
                back[m] = (r, kBest, segCost)
    return back


def _bisectLagrangianBeta(
    nBars: int,
    p1: np.ndarray,
    p2: np.ndarray,
    minorPrefix: np.ndarray,
    breakBars: set[int],
    era: str,
    initBeta: float,
    minInteriorSpan: int,
    maxSpans: int,
    dynPrefix: np.ndarray | None = None,
) -> list[SymbolicRegimeSpan]:
    spans = _reconstructSpans(nBars, _runSpanDp(nBars, p1, p2, minorPrefix, breakBars, era, initBeta, minInteriorSpan, dynPrefix), p1, era, dynPrefix)
    if len(spans) <= maxSpans:
        return spans
    loBeta, hiBeta = initBeta, initBeta * 2.0
    bestSpans = spans
    for _ in range(10):
        cand = _reconstructSpans(nBars, _runSpanDp(nBars, p1, p2, minorPrefix, breakBars, era, hiBeta, minInteriorSpan, dynPrefix), p1, era, dynPrefix)
        if len(cand) <= maxSpans:
            bestSpans = cand
            break
        loBeta = hiBeta
        hiBeta *= 2.0
    for _ in range(8):
        mid = 0.5 * (loBeta + hiBeta)
        cand = _reconstructSpans(nBars, _runSpanDp(nBars, p1, p2, minorPrefix, breakBars, era, mid, minInteriorSpan, dynPrefix), p1, era, dynPrefix)
        if len(cand) <= maxSpans:
            bestSpans = cand
            hiBeta = mid
        else:
            loBeta = mid
    return bestSpans


def solveSymbolicRegimeSpans(
    barFeats6d: np.ndarray,
    breakBars: set[int],
    barModes: list[str],
    dominantEra: str = "romantic",
    alphaBar: float = 1.0,
    minInteriorSpan: int = 8,
    barDynRanks: list[float] | None = None,
) -> list[SymbolicRegimeSpan]:
    """Exact prefix-sum fastest-span DP over 6D features with Lagrangian `betaSpan` bisection & OOD guard."""
    if float(alphaBar) < _OOD_ALPHA_FLOOR:
        return []
    feats = np.asarray(barFeats6d, dtype=np.float64)
    if feats.ndim != 2 or feats.shape[0] == 0 or feats.shape[1] != BAR_FEAT_DIM:
        return []
    if not np.all(np.isfinite(feats)):
        raise ValueError("Non-finite barFeats6d in solveSymbolicRegimeSpans")
    nBars = int(feats.shape[0])
    era = resolveEra(dominantEra)
    p1 = np.vstack([np.zeros((1, BAR_FEAT_DIM), dtype=np.float64), np.cumsum(feats, axis=0)])
    p2 = np.vstack([np.zeros((1, BAR_FEAT_DIM), dtype=np.float64), np.cumsum(feats * feats, axis=0)])
    minorArr = np.array([1.0 if (i < len(barModes) and str(barModes[i]).lower() == "minor") else 0.0 for i in range(nBars)], dtype=np.float64)
    minorPrefix = np.concatenate(([0.0], np.cumsum(minorArr)))
    dynPrefix = (
        np.concatenate(([0.0], np.cumsum(np.asarray(barDynRanks[:nBars], dtype=np.float64))))
        if (barDynRanks is not None and len(barDynRanks) >= nBars)
        else None
    )
    madScale = float(np.median(np.abs(feats - np.median(feats, axis=0))))
    betaSpan = max(14.0, 28.0 * max(0.5, madScale))
    maxSpans = max(2, nBars // 16)
    return _bisectLagrangianBeta(nBars, p1, p2, minorPrefix, breakBars, era, betaSpan, minInteriorSpan, maxSpans, dynPrefix=dynPrefix)


def _collectBreakBars(graph: CandidateNoteGraph, starts: np.ndarray, nBars: int) -> set[int]:
    breakBars: set[int] = set()
    for tSec in graph.regimeBoundariesSec or ():
        bi = int(np.searchsorted(starts, float(tSec) + 0.05, side="right")) - 1
        if 0 < bi < nBars:
            breakBars.add(bi)
    for tc in graph.tempoChanges:
        if 1 < tc.measureNumber <= nBars and tc.label:
            breakBars.add(tc.measureNumber - 1)
    for fm in graph.formMarkers:
        if fm.markerType in ("fermata", "double_barline") and 1 <= fm.measureNumber < nBars:
            breakBars.add(fm.measureNumber)
    return breakBars


def _meanChordPolyphony(bn: list[Any], localSpb: float = 0.50) -> float:
    if not bn:
        return 1.0
    from engine.conductor.ChordClusterSSOT import clusterNotesByOnset

    ordered = sorted(bn, key=lambda x: float(x.onsetSec))
    nClusters = max(1, len(clusterNotesByOnset(ordered, 0.04, onsetKey=lambda x: float(x.onsetSec), localSpb=localSpb)))
    return min(6.0, float(len(bn)) / float(nClusters))


def _computeSingleBarFeat6d(
    bn: list[Any],
    dur: float,
    b0: int,
    b1: int,
    nStaves: int,
    fallbackBpm: float,
    beatBpms: list[float],
    excCurveLDyn: np.ndarray | None,
) -> list[float]:
    bpm = float(np.median(beatBpms[b0:b1])) if b0 < b1 else fallbackBpm
    meanVel = float(np.mean([int(x.rawVelocity) if x.rawVelocity is not None else int(x.velocity) for x in bn])) if bn else 64.0
    lVel = -46.0 + 40.0 * (meanVel / 127.0)
    if excCurveLDyn is not None and b0 < min(len(excCurveLDyn), b1):
        rawL = float(np.median(excCurveLDyn[b0 : min(len(excCurveLDyn), b1)]))
        lDyn = max(-48.0, min(-6.0, 0.35 * rawL + 0.65 * lVel))
    else:
        lDyn = max(-48.0, min(-6.0, lVel))
    nps = float(len(bn)) / (dur * float(nStaves))
    nLeg = sum(1 for x in bn if x.articulation == "legato")
    nStac = sum(1 for x in bn if x.articulation in ("staccato", "staccatissimo"))
    meanP = float(np.mean([x.midiPitch for x in bn])) if bn else 60.0
    return [
        math.log2(max(20.0, bpm) / 90.0), lDyn / 6.0, math.log2(1.0 + nps),
        float(nLeg - nStac) / float(max(1, len(bn))), (meanP - 60.0) / 24.0,
        _meanChordPolyphony(bn, localSpb=60.0 / max(20.0, bpm)),
    ]


def _extractBarFeatures6d(
    graph: CandidateNoteGraph,
    barBounds: list[tuple[int, float, float]],
    excCurveLDyn: np.ndarray | None,
) -> tuple[np.ndarray, list[str], set[int]]:
    nBars = len(barBounds)
    feats = np.zeros((nBars, BAR_FEAT_DIM), dtype=np.float64)
    starts = np.fromiter((b[1] for b in barBounds), dtype=np.float64, count=nBars)
    nStaves = max(1, len({n.instrumentId for n in graph.notes}))
    barNotes: list[list[Any]] = [[] for _ in range(nBars)]
    for n in graph.notes:
        if not n.isAdvisoryRedNote:
            idx = max(0, min(nBars - 1, int(np.searchsorted(starts, float(n.onsetSec) + 0.02, side="right")) - 1))
            barNotes[idx].append(n)

    beatBpms = list(graph.beatTemposBpm or ())
    barBeatRanges = canonicalBarBeatRanges(barBounds, graph.beatTimesSec, len(beatBpms))
    barModes: list[str] = []
    lastActiveFeat: list[float] | None = None
    for mIdx, (mNum, sT, eT) in enumerate(barBounds):
        b0, b1 = barBeatRanges[mIdx]
        if barNotes[mIdx]:
            row = _computeSingleBarFeat6d(
                barNotes[mIdx], max(0.2, float(eT - sT)), b0, b1, nStaves, float(graph.tempoBpm), beatBpms, excCurveLDyn
            )
            lastActiveFeat = row
        elif lastActiveFeat is not None:
            row = list(lastActiveFeat)
        else:
            row = _computeSingleBarFeat6d(
                [], max(0.2, float(eT - sT)), b0, b1, nStaves, float(graph.tempoBpm), beatBpms, excCurveLDyn
            )
        feats[mIdx] = row
        locKey = graph.barLocalKeys.get(mNum)
        barModes.append(str(locKey[1]).lower() if isinstance(locKey, (tuple, list)) and len(locKey) >= 2 else str(graph.keyMode).lower())
    return feats, barModes, _collectBreakBars(graph, starts, nBars)


def _collectBarDynRanks(
    graph: CandidateNoteGraph, t0: float, t1: float,
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for n in graph.notes:
        if not n.isAdvisoryRedNote and str(n.dynamic) in _DYN_RANK_MAP:
            tOn = float(n.onsetSec)
            if t0 - 0.02 <= tOn < t1 - 0.02:
                out.append((tOn, _DYN_RANK_MAP[str(n.dynamic)]))
    return out


def _multibarDynamicContradicts(
    graph: CandidateNoteGraph, barBounds: list[tuple[int, float, float]], m0: int, m1: int, wType: str,
) -> bool:
    m0Ranks = sorted(_collectBarDynRanks(graph, float(barBounds[m0][1]), float(barBounds[m0][2])))
    if not m0Ranks:
        return False
    m1Ranks = [r for _, r in _collectBarDynRanks(graph, float(barBounds[m1][1]), float(barBounds[m1][2]) + 0.04)]
    r0First = m0Ranks[0][1]
    r0Vals = [r for _, r in m0Ranks]
    rEndMed = float(np.median(m1Ranks)) if m1Ranks else float(np.median(r0Vals))
    if wType == "diminuendo":
        return r0First >= 7.5 or max(r0Vals) > r0First or rEndMed > r0First
    if wType == "crescendo":
        return r0First <= 1.5 or min(r0Vals) < r0First or rEndMed < r0First
    return False


def _detectMultibarDynamicTexts(
    graph: CandidateNoteGraph, barBounds: list[tuple[int, float, float]],
) -> list[tuple[int, str]]:
    """Emit italic `cresc.` / `dim.` text for continuous monotone ramps or chained Gould sub-wedges spanning >= 3 bars."""
    if not graph.hairpins or not barBounds:
        return []
    starts = np.fromiter((b[1] for b in barBounds), dtype=np.float64, count=len(barBounds))
    ordered = sorted(graph.hairpins, key=lambda h: (h.startSec, h.endSec))
    chains: list[tuple[float, float, str, bool]] = []
    for hp in ordered:
        hasVis = not hp.hidden
        if chains and chains[-1][2] == hp.wedgeType and (hp.startSec - chains[-1][1]) <= 0.15:
            prevS, prevE, wT, prevV = chains[-1]
            chains[-1] = (prevS, max(prevE, hp.endSec), wT, prevV or hasVis)
        else:
            chains.append((hp.startSec, hp.endSec, hp.wedgeType, hasVis))
    out: list[tuple[int, str]] = []
    seenBars: set[int] = set()
    for sT, eT, wType, hasVis in chains:
        if not hasVis:
            continue
        m0 = max(0, min(len(barBounds) - 1, int(np.searchsorted(starts, float(sT) + 0.05, side="right")) - 1))
        m1 = max(0, min(len(barBounds) - 1, int(np.searchsorted(starts, float(eT) - 0.05, side="right")) - 1))
        if (m1 - m0 + 1) >= 3 and (m0 + 1) not in seenBars and not _multibarDynamicContradicts(graph, barBounds, m0, m1, wType):
            out.append((m0 + 1, "cresc." if wType == "crescendo" else "dim."))
            seenBars.add(m0 + 1)
    return out


def _detectATempoResumptions(
    graph: CandidateNoteGraph, barBounds: list[tuple[int, float, float]],
) -> list[TempoCurveEvent]:
    """Emit `a tempo` when tempo cleanly resumes after a `rit.`/`rall.` transition."""
    if not graph.tempoCurves or not graph.beatTemposBpm or not barBounds:
        return []
    starts = np.fromiter((b[1] for b in barBounds), dtype=np.float64, count=len(barBounds))
    barBeatRanges = canonicalBarBeatRanges(barBounds, graph.beatTimesSec, len(graph.beatTemposBpm))
    blocked = {tc.measureNumber for tc in graph.tempoChanges if tc.label} | {
        max(1, int(np.searchsorted(starts, float(c.startSec) + 0.05, side="right"))) for c in graph.tempoCurves
    }
    resumptions: list[TempoCurveEvent] = []
    for tc in graph.tempoCurves:
        if not tc.label.strip().lower().startswith(("rit", "rall")):
            continue
        endIdx = max(0, min(len(barBounds) - 1, int(np.searchsorted(starts, float(tc.endSec) + 0.05, side="right")) - 1))
        mRes = endIdx + 1
        b0, b1 = barBeatRanges[endIdx]
        if mRes in blocked or endIdx >= len(barBounds) - 1 or b0 >= b1:
            continue
        resBpm = float(np.median(graph.beatTemposBpm[b0:b1]))
        if resBpm >= float(tc.endBpm) * 1.12:
            tStart = float(barBounds[endIdx][1])
            resumptions.append(TempoCurveEvent(label="a tempo", startSec=round(tStart, 4), endSec=round(tStart + 0.5, 4), startBpm=round(resBpm, 1), endBpm=round(resBpm, 1)))
            blocked.add(mRes)
    return resumptions


def _selectLeadInstrumentId(preset: InstrumentationPreset) -> str:
    return sorted(preset.instruments, key=lambda s: (0 if s.clefSign == "G" else 1, -(s.midiMin + s.midiMax), s.id))[0].id


def _mergeWave10aExpressions(
    existing: list[ExpressionEvent], leadId: str, spans: list[SymbolicRegimeSpan], multibarTexts: list[tuple[int, str]],
) -> list[ExpressionEvent]:
    out = [e.model_copy() for e in existing]
    seenPairs = {(e.measureNumber, e.text.strip().lower()) for e in out}
    seenBars = {(e.instrumentId, e.measureNumber) for e in out}
    for sp in spans:
        if (leadId, sp.startBar) not in seenBars and (sp.startBar, sp.symbol.lower()) not in seenPairs:
            out.append(ExpressionEvent(instrumentId=leadId, measureNumber=sp.startBar, text=sp.symbol))
            seenBars.add((leadId, sp.startBar))
            seenPairs.add((sp.startBar, sp.symbol.lower()))
    for mNum, dynTxt in multibarTexts:
        if (mNum, dynTxt.lower()) not in seenPairs:
            out.append(ExpressionEvent(instrumentId=leadId, measureNumber=mNum, text=dynTxt))
            seenPairs.add((mNum, dynTxt.lower()))
    out.sort(key=lambda e: (e.measureNumber, e.instrumentId, e.text))
    return out


def syncMultibarDynamicTexts(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
) -> CandidateNoteGraph:
    """Re-synchronize multi-bar `cresc.`/`dim.` text directives after Wave-11 RMS hairpin calibration."""
    barBounds = canonicalBarBoundsFromGraph(graph)
    if not barBounds or not preset.instruments:
        return graph
    leadId = _selectLeadInstrumentId(preset)
    kept = [e.model_copy() for e in graph.expressions if e.text.strip().lower() not in _DYNAMIC_TEXT_SET]
    multibarTexts = _detectMultibarDynamicTexts(graph, barBounds)
    seenPairs = {(e.measureNumber, e.text.strip().lower()) for e in kept}
    for mNum, dynTxt in multibarTexts:
        if (mNum, dynTxt.lower()) not in seenPairs:
            kept.append(ExpressionEvent(instrumentId=leadId, measureNumber=mNum, text=dynTxt))
            seenPairs.add((mNum, dynTxt.lower()))
    kept.sort(key=lambda e: (e.measureNumber, e.instrumentId, e.text))
    return graph.model_copy(update={"expressions": kept})


def _extractBarDynamicRanks(
    graph: CandidateNoteGraph, barBounds: list[tuple[int, float, float]],
) -> list[float]:
    nBars = len(barBounds)
    starts = np.fromiter((b[1] for b in barBounds), dtype=np.float64, count=nBars)
    buckets: list[list[float]] = [[] for _ in range(nBars)]
    for n in graph.notes:
        if not n.isAdvisoryRedNote and str(n.dynamic) in _DYN_RANK_MAP:
            idx = max(0, min(nBars - 1, int(np.searchsorted(starts, float(n.onsetSec) + 0.02, side="right")) - 1))
            buckets[idx].append(_DYN_RANK_MAP[str(n.dynamic)])
    ranks: list[float] = []
    lastR = 4.0
    ucSpans = [(float(p.startSec), float(p.endSec)) for p in graph.pedals if int(p.ccNumber) == 67 and float(p.endSec) > float(p.startSec)]
    for barIdx, vals in enumerate(buckets):
        if vals:
            lastR = float(np.median(vals))
        bStart, bEnd = float(barBounds[barIdx][1]), float(barBounds[barIdx][2])
        hasUc = any(s < bEnd - 0.05 and e > bStart + 0.05 for s, e in ucSpans)
        ranks.append(min(lastR, 2.0) if hasUc else lastR)
    return ranks


def applySymbolicLexiconWave10a(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    songDna: Any | None = None,
    stateTensor: Any | None = None,
) -> tuple[CandidateNoteGraph, SymbolicRegimeLedger]:
    """Wave-10a feed-forward ABRSM Symbolic Lexicon pass (Lagrangian DP + multi-bar text + a tempo)."""
    barBounds = canonicalBarBoundsFromGraph(graph)
    if not barBounds or not preset.instruments:
        empty = SymbolicRegimeLedger((), "any", 0.0, (), ())
        if stateTensor is not None and "symbolicRegimeLedger" not in stateTensor.slots:
            stateTensor.commitSlot("symbolicRegimeLedger", "SymbolicLexicon", empty)
        return graph, empty

    excArr = stateTensor.readSlot("excCurveLDyn", "SymbolicLexicon") if (stateTensor is not None and "excCurveLDyn" in stateTensor.slots) else None
    feats, barModes, breakBars = _extractBarFeatures6d(graph, barBounds, excArr)
    barDynRanks = _extractBarDynamicRanks(graph, barBounds)
    dnaSrc = songDna if songDna is not None else graph.softDnaSummary
    domEra = str(getattr(dnaSrc, "eraGroup", getattr(dnaSrc, "dominantStyle", "romantic"))) if dnaSrc is not None else "romantic"
    alphaBar = float(getattr(dnaSrc, "alphaBar", 1.0)) if dnaSrc is not None else 0.0

    spans = solveSymbolicRegimeSpans(feats, breakBars, barModes, dominantEra=domEra, alphaBar=alphaBar, barDynRanks=barDynRanks)
    multibarTexts = _detectMultibarDynamicTexts(graph, barBounds)
    resumptions = _detectATempoResumptions(graph, barBounds)
    starts = [b[1] for b in barBounds]
    ledger = SymbolicRegimeLedger(
        spans=tuple(spans), dominantEra=resolveEra(domEra), alphaBar=alphaBar,
        multibarDynamicTexts=tuple(multibarTexts),
        resumptionMarkers=tuple((max(1, int(np.searchsorted(starts, r.startSec + 0.05, side="right"))), r.label) for r in resumptions),
    )
    if stateTensor is not None and "symbolicRegimeLedger" not in stateTensor.slots:
        stateTensor.commitSlot("symbolicRegimeLedger", "SymbolicLexicon", ledger)

    leadId = _selectLeadInstrumentId(preset)
    expressions = _mergeWave10aExpressions(graph.expressions, leadId, spans, multibarTexts)
    curves = sorted(list(graph.tempoCurves) + resumptions, key=lambda c: c.startSec)
    return graph.model_copy(update={"expressions": expressions, "tempoCurves": curves}), ledger
