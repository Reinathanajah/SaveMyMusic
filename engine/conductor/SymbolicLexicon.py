"""Wave-10a Feed-Forward ABRSM Symbolic Lexicon & Prefix-Sum Fastest-Span DP."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from engine.Schema import CandidateNoteGraph, ExpressionEvent, InstrumentationPreset, TempoCurveEvent
from engine.structure.BarGridSSOT import canonicalBarBoundsFromGraph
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


def _spanBestArchetype(
    r: int,
    m: int,
    p1: np.ndarray,
    p2: np.ndarray,
    minorPrefix: np.ndarray,
    era: str,
) -> tuple[int, float]:
    n = float(m - r)
    s1 = p1[m] - p1[r]
    s2 = p2[m] - p2[r]
    meanZ = s1 / n
    withinVar = np.maximum(0.0, s2 - n * meanZ * meanZ)
    baseVar = float(np.dot(FEAT_WEIGHTS, withinVar))
    minorFrac = float(minorPrefix[m] - minorPrefix[r]) / n
    meanNps = max(0.0, math.pow(2.0, float(meanZ[2])) - 1.0)
    bestK, bestCost = 0, float("inf")
    for k in range(len(CHARACTER_ARCHETYPES)):
        diff = meanZ - ARCHETYPE_PROTOTYPES[k]
        protoCost = n * (float(np.dot(FEAT_WEIGHTS, diff * diff)) + archetypeEraBias(k, era, minorFrac, meanNps))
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
    nBars: int, back: list[tuple[int, int, float]], era: str,
) -> list[SymbolicRegimeSpan]:
    raw: list[SymbolicRegimeSpan] = []
    cur = nBars
    while cur > 0:
        prevR, kBest, segCost = back[cur]
        ent = selectSymbolForArchetype(CHARACTER_ARCHETYPES[kBest], era)
        raw.append(SymbolicRegimeSpan(prevR + 1, cur, ent.archetypeId, ent.symbol, round(segCost, 3), ent.spanPriorKind))
        cur = prevR
    raw.reverse()
    return _mergeAdjacentDuplicateSpans(raw)[: max(2, nBars // 16)]


def _runSpanDp(
    nBars: int,
    p1: np.ndarray,
    p2: np.ndarray,
    minorPrefix: np.ndarray,
    breakBars: set[int],
    era: str,
    betaSpan: float,
    minInteriorSpan: int,
) -> list[tuple[int, int, float]]:
    dp = np.full(nBars + 1, 1e18, dtype=np.float64)
    dp[0] = 0.0
    back: list[tuple[int, int, float]] = [(0, 0, 0.0)] * (nBars + 1)
    for m in range(1, nBars + 1):
        for r in range(0, m):
            isBreak = r == 0 or (r in breakBars)
            if (not isBreak) and (m - r) < minInteriorSpan and m < nBars:
                continue
            kBest, segCost = _spanBestArchetype(r, m, p1, p2, minorPrefix, era)
            cand = float(dp[r]) + segCost + (0.0 if isBreak else betaSpan)
            if cand < dp[m]:
                dp[m] = cand
                back[m] = (r, kBest, segCost)
    return back


def solveSymbolicRegimeSpans(
    barFeats6d: np.ndarray,
    breakBars: set[int],
    barModes: list[str],
    dominantEra: str = "romantic",
    alphaBar: float = 1.0,
    minInteriorSpan: int = 8,
) -> list[SymbolicRegimeSpan]:
    """Exact O(M) prefix-sum fastest-span DP over 6D acoustic features with OOD guard & Gov-2A cap."""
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
    madScale = float(np.median(np.abs(feats - np.median(feats, axis=0))))
    betaSpan = max(14.0, 28.0 * max(0.5, madScale))
    back = _runSpanDp(nBars, p1, p2, minorPrefix, breakBars, era, betaSpan, minInteriorSpan)
    return _reconstructSpans(nBars, back, era)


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


def _meanChordPolyphony(bn: list[Any]) -> float:
    if not bn:
        return 1.0
    onsets = sorted(float(x.onsetSec) for x in bn)
    nClusters = 1
    prevT = onsets[0]
    for t in onsets[1:]:
        if t - prevT > 0.04:
            nClusters += 1
            prevT = t
    return min(6.0, float(len(bn)) / float(nClusters))


def _computeSingleBarFeat6d(
    bn: list[Any],
    dur: float,
    b0: int,
    b1: int,
    bpb: int,
    nStaves: int,
    fallbackBpm: float,
    beatBpms: list[float],
    excCurveLDyn: np.ndarray | None,
    excRefDb: float | None = None,
) -> list[float]:
    bpm = float(np.median(beatBpms[b0:b1])) if b0 < b1 else fallbackBpm
    if excCurveLDyn is not None and b0 < min(len(excCurveLDyn), b1):
        rawL = float(np.median(excCurveLDyn[b0 : min(len(excCurveLDyn), b1)]))
        lDyn = max(-48.0, min(-6.0, -11.5 + (rawL - excRefDb))) if excRefDb is not None else rawL
    else:
        meanVel = float(np.mean([x.velocity for x in bn])) if bn else 64.0
        lDyn = -42.0 + 32.0 * (meanVel / 127.0)
    nps = float(len(bn)) / (dur * float(nStaves))
    nLeg = sum(1 for x in bn if x.articulation == "legato")
    nStac = sum(1 for x in bn if x.articulation in ("staccato", "staccatissimo"))
    meanP = float(np.mean([x.midiPitch for x in bn])) if bn else 60.0
    return [
        math.log2(max(20.0, bpm) / 90.0), lDyn / 6.0, math.log2(1.0 + nps),
        float(nLeg - nStac) / float(max(1, len(bn))), (meanP - 60.0) / 24.0, _meanChordPolyphony(bn),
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

    bpb = max(1, int(round(graph.timeSigNum * (4.0 / float(max(1, graph.timeSigDen))))))
    beatBpms = list(graph.beatTemposBpm or ())
    excRefDb = max(float(np.percentile(excCurveLDyn, 95)), -30.0) if (excCurveLDyn is not None and len(excCurveLDyn) > 0) else None
    barModes: list[str] = []
    for mIdx, (mNum, sT, eT) in enumerate(barBounds):
        b0, b1 = mIdx * bpb, min(len(beatBpms), (mIdx + 1) * bpb)
        feats[mIdx] = _computeSingleBarFeat6d(
            barNotes[mIdx], max(0.2, float(eT - sT)), b0, b1, bpb, nStaves, float(graph.tempoBpm), beatBpms, excCurveLDyn, excRefDb=excRefDb
        )
        locKey = graph.barLocalKeys.get(mNum)
        barModes.append(str(locKey[1]).lower() if isinstance(locKey, (tuple, list)) and len(locKey) >= 2 else str(graph.keyMode).lower())
    return feats, barModes, _collectBreakBars(graph, starts, nBars)


def _detectMultibarDynamicTexts(
    graph: CandidateNoteGraph, barBounds: list[tuple[int, float, float]],
) -> list[tuple[int, str]]:
    """N5: Emit italic `cresc.` / `dim.` text for continuous monotone ramps spanning >= 3 bars."""
    if not graph.hairpins or not barBounds:
        return []
    starts = np.fromiter((b[1] for b in barBounds), dtype=np.float64, count=len(barBounds))
    out: list[tuple[int, str]] = []
    seenBars: set[int] = set()
    for hp in graph.hairpins:
        if hp.hidden:
            continue
        m0 = max(0, min(len(barBounds) - 1, int(np.searchsorted(starts, float(hp.startSec) + 0.05, side="right")) - 1))
        m1 = max(0, min(len(barBounds) - 1, int(np.searchsorted(starts, float(hp.endSec) - 0.05, side="right")) - 1))
        if (m1 - m0 + 1) >= 3 and (m0 + 1) not in seenBars:
            out.append((m0 + 1, "cresc." if hp.wedgeType == "crescendo" else "dim."))
            seenBars.add(m0 + 1)
    return out


def _detectATempoResumptions(
    graph: CandidateNoteGraph, barBounds: list[tuple[int, float, float]],
) -> list[TempoCurveEvent]:
    """Track B: Emit `a tempo` when tempo cleanly resumes after a `rit.`/`rall.` transition."""
    if not graph.tempoCurves or not graph.beatTemposBpm or not barBounds:
        return []
    starts = np.fromiter((b[1] for b in barBounds), dtype=np.float64, count=len(barBounds))
    bpb = max(1, int(round(graph.timeSigNum * (4.0 / float(max(1, graph.timeSigDen))))))
    blocked = {tc.measureNumber for tc in graph.tempoChanges if tc.label} | {
        max(1, int(np.searchsorted(starts, float(c.startSec) + 0.05, side="right"))) for c in graph.tempoCurves
    }
    resumptions: list[TempoCurveEvent] = []
    for tc in graph.tempoCurves:
        if not tc.label.strip().lower().startswith(("rit", "rall")):
            continue
        endIdx = max(0, min(len(barBounds) - 1, int(np.searchsorted(starts, float(tc.endSec) + 0.05, side="right")) - 1))
        mRes = endIdx + 1
        b0, b1 = endIdx * bpb, min(len(graph.beatTemposBpm), (endIdx + 1) * bpb)
        if mRes in blocked or endIdx >= len(barBounds) - 1 or b0 >= b1:
            continue
        resBpm = float(np.median(graph.beatTemposBpm[b0:b1]))
        if resBpm >= float(tc.endBpm) * 1.12:
            tStart = float(barBounds[endIdx][1])
            resumptions.append(TempoCurveEvent(label="a tempo", startSec=round(tStart, 4), endSec=round(tStart + 0.5, 4), startBpm=round(resBpm, 1), endBpm=round(resBpm, 1)))
            blocked.add(mRes)
    return resumptions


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


def applySymbolicLexiconWave10a(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    songDna: Any | None = None,
    stateTensor: Any | None = None,
) -> tuple[CandidateNoteGraph, SymbolicRegimeLedger]:
    """Wave-10a feed-forward ABRSM Symbolic Lexicon pass (prefix-sum DP + N5 multi-bar text + a tempo)."""
    barBounds = canonicalBarBoundsFromGraph(graph)
    if not barBounds or not preset.instruments:
        empty = SymbolicRegimeLedger((), "any", 0.0, (), ())
        if stateTensor is not None and "symbolicRegimeLedger" not in stateTensor.slots:
            stateTensor.commitSlot("symbolicRegimeLedger", "SymbolicLexicon", empty)
        return graph, empty

    excArr = stateTensor.readSlot("excCurveLDyn", "SymbolicLexicon") if (stateTensor is not None and "excCurveLDyn" in stateTensor.slots) else None
    feats, barModes, breakBars = _extractBarFeatures6d(graph, barBounds, excArr)
    dnaSrc = songDna if songDna is not None else graph.softDnaSummary
    domEra = str(getattr(dnaSrc, "eraGroup", getattr(dnaSrc, "dominantStyle", "romantic"))) if dnaSrc is not None else "romantic"
    alphaBar = float(getattr(dnaSrc, "alphaBar", 1.0)) if dnaSrc is not None else 0.0

    spans = solveSymbolicRegimeSpans(feats, breakBars, barModes, dominantEra=domEra, alphaBar=alphaBar)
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

    leadId = sorted(preset.instruments, key=lambda s: (0 if s.clefSign == "G" else 1, -(s.midiMin + s.midiMax), s.id))[0].id
    expressions = _mergeWave10aExpressions(graph.expressions, leadId, spans, multibarTexts)
    curves = sorted(list(graph.tempoCurves) + resumptions, key=lambda c: c.startSec)
    return graph.model_copy(update={"expressions": expressions, "tempoCurves": curves}), ledger
