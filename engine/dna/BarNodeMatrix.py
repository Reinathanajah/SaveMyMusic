from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from engine.conductor.ChordClusterSSOT import clusterNotesByOnset
from engine.coupled.DomainFusionContract import DOMAIN_BUDGETS
from engine.coupled.StateTensor import normalizeCalibratedS0
from engine.dna.DNASolver import SongDNAProfile
from engine.dna.NeuralDnaHeads import (
    DNA_H1_IN_DIM, DNA_H3_NODE_DIM, NeuralDnaHeads, extractTranspositionInvariantContour24, loadNeuralDnaHeads,
)
from engine.dna.VEBTree import RootedVebHierarchy, nextPowerOfTwo
from engine.Schema import BarNodeStructuralPriors, CandidateNoteGraph, InstrumentationPreset, NoteEvent
from engine.SchemaBase import isAdvisoryNote
from engine.structure.BarGridSSOT import beatsPerBarForMeter, buildCanonicalBarWindows

TAU_A_AFFINITY: float = 0.12
TAU_DNA_ANCHOR: float = 0.35
TAU_CQT_ANCHOR: float = 0.40
EQUIV_CLASS_THRESHOLD: float = 0.68
SIBLING_CONFLICT_MIN_AFFINITY: float = 0.78
TRACK_A_BETA_SUM: float = 0.65
TRACK_A_KM_LAMBDA: float = 0.5
TRACK_A_MAX_BP_ITERS: int = 3
_FAMILY_ORDER_5: tuple[str, ...] = ("strings", "woodwind", "brass", "percussion", "keyboard")
_WEIGHT_Z: float = 0.45
_WEIGHT_C: float = 0.35
_WEIGHT_R: float = 0.20
_H1_Z_SCALE: float = math.sqrt(0.55)
_H4_Z_SCALE: float = math.sqrt(0.45)
_GRID_ORDER_4: tuple[str, ...] = ("1/16", "1/12", "1/24", "1/32")


@dataclass(slots=True)
class BarNodeStructuralGraph:
    """Domain-3 Level-0 (2^k x 2^k) + Level-1 (N x N) Bar-Node Matrix and Rooted Bar-1 vEB Tree."""

    totalBars: int
    level0Dim: int
    level1Dim: int
    barBounds: tuple[tuple[int, float, float], ...]
    level0Affinity: np.ndarray
    level1Affinity: np.ndarray
    fusedAffinity: np.ndarray
    barEmbeddingsZ: np.ndarray
    barFeaturesX0: np.ndarray
    shelfLogits: np.ndarray
    vebTree: RootedVebHierarchy
    sectionRoots: tuple[int, ...]
    equivalenceClasses: dict[int, tuple[int, ...]]
    anchorWeights: dict[int, float]
    exemplarBarByBar: dict[int, int]
    repriseBridges: tuple[tuple[int, int, int, int, float], ...]
    barStats: dict[int, dict[str, Any]]
    dnaHeads: NeuralDnaHeads

    def decodeStructuralPriors(self, xFinal: np.ndarray, extOodClamped: bool, kmIters: int, maxCont: float, empLip: float) -> BarNodeStructuralPriors:
        return decodeBarNodeStructuralPriors(self, xFinal, extOodClamped, kmIters, maxCont, empLip)

    def extractSiblingConflictProbes(self, graph: CandidateNoteGraph) -> list[dict[str, Any]]:
        return extractSiblingConflictProbes(graph, self)


def _l2Rows(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.where(norms > eps, mat / np.maximum(norms, eps), 0.0).astype(np.float32)


def _resolveBarBounds(graph: CandidateNoteGraph) -> list[tuple[int, float, float]]:
    active = [n for n in graph.notes if not isAdvisoryNote(n)]
    durSec = max(float(graph.durationSec), max((float(n.offsetSec) for n in active), default=0.5))
    wins = buildCanonicalBarWindows(
        beatTimesSec=graph.beatTimesSec, downbeatBeatIndices=graph.downbeatBeatIndices,
        timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen, tempoBpm=graph.tempoBpm,
        durationSec=durSec, leadInSec=float(graph.leadInSec),
    )
    return [(int(w.measureNumber), float(w.startSec), float(w.endSec)) for w in wins]


def _bucketNotesByBar(notes: list[NoteEvent], bounds: list[tuple[int, float, float]]) -> dict[int, list[NoteEvent]]:
    byBar: dict[int, list[NoteEvent]] = {b[0]: [] for b in bounds}
    if not notes or not bounds:
        return byBar
    starts = np.fromiter((b[1] for b in bounds), dtype=np.float64, count=len(bounds))
    for nt in notes:
        if not isAdvisoryNote(nt):
            idx = max(0, min(len(bounds) - 1, int(np.searchsorted(starts, float(nt.onsetSec) + 1e-4, side="right")) - 1))
            byBar[bounds[idx][0]].append(nt)
    return byBar


def _clusterOnsetsForBar(barNotes: list[NoteEvent], gapSec: float = 0.032, localSpb: float | None = None) -> list[list[NoteEvent]]:
    ordered = sorted(barNotes, key=lambda n: (n.onsetSec, n.midiPitch))
    return clusterNotesByOnset(ordered, gapSec, onsetKey=lambda n: float(n.onsetSec), localSpb=localSpb)


def _familyOnehotFromPreset(preset: InstrumentationPreset | None) -> np.ndarray:
    vec = np.zeros(5, dtype=np.float32)
    if preset is not None and preset.instruments:
        for inst in preset.instruments:
            fam = str(getattr(inst, "family", "keyboard") or "keyboard").lower()
            idx = _FAMILY_ORDER_5.index(fam) if fam in _FAMILY_ORDER_5 else 4
            vec[idx] += 1.0
        s = float(np.sum(vec))
        if s > 0.0:
            return vec / np.float32(s)
    vec[4] = 1.0
    return vec


def _estimateBarGridDist4(clusters: list[list[NoteEvent]], barStart: float, barDur: float, beatsInBar: float = 4.0) -> np.ndarray:
    if len(clusters) < 2:
        return np.array([0.70, 0.12, 0.10, 0.08], dtype=np.float32)
    bScale = max(1.0, float(beatsInBar))
    rel = np.clip((np.array([float(c[0].onsetSec) for c in clusters]) - barStart) / max(0.1, barDur), 0.0, 0.9999)
    bf = (rel * bScale) % 1.0
    errs = np.array([float(np.mean(np.abs(bf - np.round(bf * s) / float(s)))) for s in (4, 3, 6, 8)], dtype=np.float32)
    d = float(len(clusters)) / bScale
    pen = np.array([0.0, 0.015 if d < 2.2 else 0.005, 0.035 if d < 4.0 else 0.004, 0.055 if d < 6.0 else 0.008], dtype=np.float32)
    logits = -(errs + pen) / np.float32(0.035)
    exps = np.exp(np.clip(logits - float(np.max(logits)), -20.0, 0.0))
    return (exps / max(1e-8, float(np.sum(exps)))).astype(np.float32)


def _barHandAndSlotSummary(barNotes: list[NoteEvent], clusters: list[list[NoteEvent]], barStart: float, barDur: float) -> tuple[float, float, float, dict[int, set[int]]]:
    rhMin, lhMax, lhCnt, allP = 128, -1, 0, []
    for n in barNotes:
        p = int(n.midiPitch)
        allP.append(p)
        if n.instrumentId.endswith("_rh"):
            rhMin = min(rhMin, p)
        elif n.instrumentId.endswith("_lh"):
            lhMax = max(lhMax, p)
            lhCnt += 1
    splitPitch = 0.5 * float(lhMax + rhMin) if (rhMin < 128 and lhMax >= 0) else float(np.median(allP))
    twoHandCnt = 0
    slotPitches: dict[int, set[int]] = defaultdict(set)
    for cl in clusters:
        insts = {n.instrumentId for n in cl}
        twoHandCnt += int(len(insts) >= 2)
        slot = min(7, max(0, int(round(((float(cl[0].onsetSec) - barStart) / barDur) * 8.0))))
        slotPitches[slot].update(int(nt.midiPitch) for nt in cl)
    return splitPitch, float(twoHandCnt) / float(max(1, len(clusters))), float(lhCnt) / float(max(1, len(barNotes))), dict(slotPitches)


def _fillChromaAndRhythm(barNotes: list[NoteEvent], barStart: float, barDur: float) -> tuple[np.ndarray, np.ndarray]:
    chroma, rhythm = np.zeros(12, dtype=np.float32), np.zeros(16, dtype=np.float32)
    for nt in barNotes:
        chroma[int(nt.midiPitch) % 12] += max(0.2, float(nt.velocity) / 127.0)
        rhythm[min(15, max(0, int(math.floor(((float(nt.onsetSec) - barStart) / barDur) * 16.0))))] += 1.0
    return chroma, rhythm


def _extractOneBarVectors(
    mNum: int, barNotes: list[NoteEvent], barStart: float, barEnd: float, ornTypesByBar: dict[int, set[str]],
    beatsInBar: float = 4.0, familyOnehot5: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    barDur = max(0.10, barEnd - barStart)
    feat75, x0 = np.zeros(DNA_H1_IN_DIM, dtype=np.float32), np.zeros(DNA_H3_NODE_DIM, dtype=np.float32)
    contour24 = extractTranspositionInvariantContour24(barNotes, barStart, barEnd, beatsInBar=beatsInBar)
    if not barNotes:
        x0[:4] = np.array([0.85, 0.05, 0.05, 0.05], dtype=np.float32)
        return feat75, contour24, np.zeros(12, dtype=np.float32), np.zeros(16, dtype=np.float32), x0, {
            "noteCount": 0, "meanCard": 0.0, "splitPitch": 60.0, "twoHandFrac": 0.0, "slotPitches": {}, "meanConf": 0.5, "ornTypes": set(),
        }
    clusters = _clusterOnsetsForBar(barNotes, localSpb=max(0.10, barDur / max(1.0, float(beatsInBar))))
    chroma, rhythm = _fillChromaAndRhythm(barNotes, barStart, barDur)
    splitPitch, twoHandFrac, lhFrac, slotPitches = _barHandAndSlotSummary(barNotes, clusters, barStart, barDur)
    pitches = np.fromiter((int(n.midiPitch) for n in barNotes), dtype=np.float32, count=len(barNotes))
    vels = np.fromiter((int(n.velocity) for n in barNotes), dtype=np.float32, count=len(barNotes))
    meanConf = float(np.clip(float(np.mean([float(n.confidence) for n in barNotes])), 0.05, 1.0))
    cards = [len(cl) for cl in clusters]
    feat75[0:3] = [min(1.0, len(barNotes) / 24.0), float(np.clip((float(np.mean(pitches)) - 21.0) / 87.0, 0.0, 1.0)), float(np.clip((float(np.max(pitches) - np.min(pitches))) / 60.0, 0.0, 1.0))]
    feat75[3:6], feat75[10], feat75[12] = contour24[17:20], float(contour24[22]), float(contour24[21])
    feat75[6] = float(contour24[4] + contour24[5] + contour24[7] + contour24[8])
    feat75[7], feat75[14:20] = float(max(0.0, 1.0 - feat75[6] - contour24[6])), np.clip(contour24[6:12], 0.0, 1.0)
    feat75[20], feat75[21] = float(np.clip(float(np.mean(vels)) / 127.0, 0.0, 1.0)), float(np.clip(float(np.std(vels)) / 40.0, 0.0, 1.0))
    feat75[32:37], feat75[37] = (familyOnehot5 if familyOnehot5 is not None else np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)), feat75[1]
    feat75[48:60], feat75[60:75] = chroma / max(1e-6, float(np.sum(chroma))), rhythm[:15] / max(1e-6, float(np.sum(rhythm)))
    oTypes = ornTypesByBar.get(mNum, set())
    x0[0:4] = _estimateBarGridDist4(clusters, barStart, barDur, beatsInBar=beatsInBar)
    x0[4:10] = [min(1.0, float(np.mean(cards)) / 6.0), min(1.0, float(max(cards)) / 8.0), float(contour24[21]), float(np.clip((splitPitch - 21.0) / 87.0, 0.0, 1.0)), twoHandFrac, lhFrac]
    x0[10:16] = [1.0 if ("acciaccatura" in oTypes or "appoggiatura" in oTypes) else 0.0, 1.0 if "arpeggiate" in oTypes else 0.0, 1.0 if "cadenza_fioritura" in oTypes else 0.0, feat75[0], feat75[20], meanConf]
    return feat75, contour24, chroma, rhythm, x0, {
        "noteCount": len(barNotes), "meanCard": float(np.mean(cards)), "splitPitch": splitPitch,
        "twoHandFrac": twoHandFrac, "slotPitches": slotPitches, "meanConf": meanConf, "ornTypes": set(oTypes),
        "p20": float(np.percentile(pitches, 20)), "p80": float(np.percentile(pitches, 80)),
        "pMin": float(np.min(pitches)), "pMax": float(np.max(pitches)), "highS0Pitches": set(),
    }


def _computeAffinityMatrix(zNorm: np.ndarray, cNorm: np.ndarray, rNorm: np.ndarray, tauA: float) -> np.ndarray:
    raw = (_WEIGHT_Z * (zNorm @ zNorm.T)) + (_WEIGHT_C * (cNorm @ cNorm.T)) + (_WEIGHT_R * (rNorm @ rNorm.T)) - np.float32(tauA)
    aff = np.maximum(raw, np.float32(0.0)).astype(np.float32)
    return 0.5 * (aff + aff.T)


def _computeLevel1PhraseAffinity(zNorm: np.ndarray, cNorm: np.ndarray, rNorm: np.ndarray, tauA: float) -> np.ndarray:
    m, nPairs = int(zNorm.shape[0]), (int(zNorm.shape[0]) + 1) // 2
    def _pair(mat: np.ndarray) -> np.ndarray:
        padded = np.vstack([mat, np.zeros((1, mat.shape[1]), dtype=np.float32)]) if (nPairs * 2 > m) else mat
        return _l2Rows(padded.reshape(nPairs, mat.shape[1] * 2))
    return _computeAffinityMatrix(_pair(zNorm), _pair(cNorm), _pair(rNorm), tauA)


def _buildFusedAffinity(a0Core: np.ndarray, a1: np.ndarray, zH4: np.ndarray, cNorm: np.ndarray, rNorm: np.ndarray, tauA: float) -> np.ndarray:
    m = int(a0Core.shape[0])
    fused = a0Core.copy()
    eyeMask = np.kron(np.where(a1 > 0.40, a1, np.float32(0.0)), np.eye(2, dtype=np.float32))[:m, :m]
    np.fill_diagonal(eyeMask, 0.0)
    fused = np.maximum(fused, np.where(eyeMask > 0.0, 0.65 * fused + 0.35 * eyeMask, fused))
    h4Cos = zH4 @ zH4.T
    if np.any(h4Cos >= 0.90):
        cTrans = cNorm @ cNorm.T
        for shift in range(1, 12):
            cTrans = np.maximum(cTrans, cNorm @ np.roll(cNorm, shift, axis=1).T)
        transAff = np.maximum(0.55 * h4Cos + 0.25 * cTrans + 0.20 * (rNorm @ rNorm.T) - np.float32(tauA), np.float32(0.0))
        fused = np.where(h4Cos >= 0.90, np.maximum(fused, transAff), fused)
    return (0.5 * (fused + fused.T)).astype(np.float32)


def _footeNoveltyPeaks(a0Core: np.ndarray, a1: np.ndarray, formBars: set[int]) -> list[int]:
    m = int(a0Core.shape[0])
    roots: set[int] = {1} | {b for b in formBars if 1 <= b <= m}
    if m < 12:
        return sorted(roots)
    halfL = min(4, max(2, m // 12))
    coords = np.arange(-halfL, halfL + 1, dtype=np.float32)
    kernel = np.outer(np.sign(coords) * np.exp(-0.5 * (coords / max(1.0, 0.5 * halfL)) ** 2), np.sign(coords) * np.exp(-0.5 * (coords / max(1.0, 0.5 * halfL)) ** 2))
    pad = np.pad(a0Core, ((halfL, halfL), (halfL, halfL)), mode="edge")
    nov = np.array([max(0.0, float(np.sum(pad[i : i + 2 * halfL + 1, i : i + 2 * halfL + 1] * kernel))) for i in range(m)], dtype=np.float32)
    thr, lastRoot = float(np.mean(nov)) + 1.35 * float(np.std(nov)), 1
    for i in range(halfL, m - halfL):
        if nov[i] >= thr and nov[i] >= nov[i - 1] and nov[i] >= nov[i + 1] and (i + 1 - lastRoot) >= 6:
            roots.add(i + 1)
            lastRoot = i + 1
    return sorted(roots)


def _clusterEquivalenceClasses(fused: np.ndarray, threshold: float = EQUIV_CLASS_THRESHOLD) -> dict[int, tuple[int, ...]]:
    m = int(fused.shape[0])
    strongCnt = np.sum(fused >= threshold, axis=1)
    order = sorted(range(m), key=lambda i: (-int(strongCnt[i]), i))
    assigned = [False] * m
    groups: list[list[int]] = []
    for seed in order:
        if assigned[seed]:
            continue
        assigned[seed] = True
        grp = [seed + 1]
        cands = sorted(
            (j for j in range(m) if not assigned[j] and float(fused[seed, j]) >= threshold),
            key=lambda j: (-float(fused[seed, j]), j),
        )
        for j in cands:
            if all(float(fused[j, b - 1]) >= (threshold - 0.08) for b in grp):
                assigned[j] = True
                grp.append(j + 1)
        groups.append(sorted(grp))
    groups.sort(key=lambda g: g[0])
    return {cid: tuple(g) for cid, g in enumerate(groups, start=1)}


def computeAnchorWeights(
    level0Affinity: np.ndarray, totalBars: int, equivalenceClasses: dict[int, tuple[int, ...]],
    barDnaNorm: dict[int, float] | None = None, barOnsetProb: dict[int, float] | None = None,
    barCqtResidual: dict[int, float] | None = None, tauDna: float = TAU_DNA_ANCHOR, tauCqt: float = TAU_CQT_ANCHOR,
) -> dict[int, float]:
    """Compute canonical exemplar anchor weight w_anchor(m) = exp(-d_DNA/tau)*P_on*exp(-r_CQT/tau)*mean_k A0[m,k]."""
    dnaMap, onMap, cqtMap, out = barDnaNorm or {}, barOnsetProb or {}, barCqtResidual or {}, {}
    invDna, invCqt = 1.0 / max(1e-4, float(tauDna)), 1.0 / max(1e-4, float(tauCqt))
    for bars in equivalenceClasses.values():
        idxs = [b - 1 for b in bars if 1 <= b <= totalBars]
        for b in bars:
            if 1 <= b <= totalBars:
                cent = float(np.mean(level0Affinity[b - 1, idxs])) if idxs else 0.0
                w = math.exp(-max(0.0, float(dnaMap.get(b, 0.25))) * invDna) * float(np.clip(float(onMap.get(b, 0.80)), 0.05, 1.0)) * math.exp(-max(0.0, float(cqtMap.get(b, 0.25))) * invCqt) * max(1e-4, cent)
                out[b] = round(float(w), 6)
    return out


def _updateOnsetProbsFromPosteriors(pOn: dict[int, float], barBounds: list[tuple[int, float, float]], posteriors: Any) -> None:
    if not posteriors:
        return
    starts = np.fromiter((b[1] for b in barBounds), dtype=np.float64, count=len(barBounds))
    byBarP: dict[int, list[float]] = defaultdict(list)
    for rec in posteriors:
        idx = max(0, min(len(barBounds) - 1, int(np.searchsorted(starts, float(rec.onsetSec) + 1e-4, side="right")) - 1))
        byBarP[barBounds[idx][0]].append(float(rec.pOnset))
    for mNum, vals in byBarP.items():
        pOn[mNum] = float(np.clip(float(np.mean(vals)), 0.05, 1.0))


def _collectBarQualitySignals(
    graph: CandidateNoteGraph, barBounds: list[tuple[int, float, float]], barStats: dict[int, dict[str, Any]],
    songDna: SongDNAProfile | None, stateTensor: Any | None,
) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    alpha = float(getattr(songDna, "alphaBar", 0.0) or 0.0) if songDna is not None else 0.0
    barDnaList = getattr(songDna, "barDna", ()) or () if songDna is not None else ()
    dNorm = {int(bd.measureNumber): float(bd.meanInternalNorm) for bd in barDnaList} if alpha >= 0.15 else {}
    rCqt = {int(rb.measureNumber): float(rb.cqtResidual) for rb in graph.residualBars}
    for mNum, bn in (getattr(stateTensor, "busBaseline", None) or {}).items():
        rCqt.setdefault(int(mNum), float(bn.baselineResidual))
    pOn = {m: float(st["meanConf"]) for m, st in barStats.items()}
    _updateOnsetProbsFromPosteriors(pOn, barBounds, getattr(stateTensor, "posteriors", None))
    return dNorm, pOn, rCqt


def _buildRepriseBridges(veb: RootedVebHierarchy, fused: np.ndarray, equivalenceClasses: dict[int, tuple[int, ...]]) -> tuple[tuple[int, int, int, int, float], ...]:
    bridges: list[tuple[int, int, int, int, float]] = []
    seen: set[tuple[int, int]] = set()
    for bars in equivalenceClasses.values():
        if len(bars) < 2:
            continue
        bySec: dict[int, list[int]] = defaultdict(list)
        for b in bars:
            bySec[veb.sectionForBar(b)].append(b)
        secs = sorted(bySec.keys())
        for i, sA in enumerate(secs):
            for sB in secs[i + 1 :]:
                score = float(fused[bySec[sA][0] - 1, bySec[sB][0] - 1])
                if (sA, sB) not in seen and score >= EQUIV_CLASS_THRESHOLD:
                    bridges.append((sA, sB, bySec[sA][0], bySec[sB][0], round(score, 4)))
                    seen.add((sA, sB))
    bridges.sort(key=lambda t: (-t[4], t[0], t[1]))
    veb.repriseBridges = list(bridges)
    return tuple(bridges)


def extractSiblingConflictProbes(graph: CandidateNoteGraph, barMatrix: BarNodeStructuralGraph, *, minAffinity: float = SIBLING_CONFLICT_MIN_AFFINITY) -> list[dict[str, Any]]:
    """Detect dirty bars (A[m, m*] >= 0.78) missing attacks/chords present in exemplar m* (for W6-AB)."""
    _ = graph
    probes: list[dict[str, Any]] = []
    for mNum in range(1, barMatrix.totalBars + 1):
        exBar = barMatrix.exemplarBarByBar.get(mNum, mNum)
        aff = float(barMatrix.fusedAffinity[mNum - 1, exBar - 1])
        if exBar == mNum or aff < float(minAffinity):
            continue
        curSt, exSt = barMatrix.barStats.get(mNum), barMatrix.barStats.get(exBar)
        if not curSt or not exSt:
            continue
        missingFracs, missingPitches, maxDeficit = [], [], 0
        for slot, exP in sorted(exSt["slotPitches"].items()):
            curP = curSt["slotPitches"].get(slot, set())
            if len(exP) - len(curP) >= 1:
                maxDeficit = max(maxDeficit, len(exP) - len(curP))
                missingFracs.append(round(slot / 8.0, 3))
                missingPitches.extend(sorted(exP - curP)[:4])
        if maxDeficit >= 1:
            probes.append({
                "measureNumber": mNum, "exemplarMeasure": exBar, "affinity": round(aff, 4),
                "missingBeatFracs": missingFracs[:8], "missingPitchesHint": sorted(set(missingPitches))[:8],
                "cardinalityDeficit": int(maxDeficit), "anchorWeight": float(barMatrix.anchorWeights.get(exBar, 0.0)),
            })
    return probes


def buildBarNodeMatrix(
    graph: CandidateNoteGraph, preset: InstrumentationPreset | None = None, *,
    songDna: SongDNAProfile | None = None, stateTensor: Any | None = None,
    dnaHeads: NeuralDnaHeads | None = None, tauA: float = TAU_A_AFFINITY,
) -> BarNodeStructuralGraph:
    """Build Domain-3 Level-0 (2^k x 2^k) + Level-1 (N x N) matrices, Rooted Bar-1 vEB tree, and anchor weights."""
    beatsInBar = max(1.0, float(beatsPerBarForMeter(int(graph.timeSigNum), int(graph.timeSigDen))))
    famVec = _familyOnehotFromPreset(preset)
    bounds = _resolveBarBounds(graph)
    m, nSq, nPairs = max(1, len(bounds)), nextPowerOfTwo(max(1, len(bounds))), (max(1, len(bounds)) + 1) // 2
    byBar = _bucketNotesByBar(graph.notes, bounds)
    ornByBar: dict[int, set[str]] = defaultdict(set)
    for orn in graph.ornaments:
        ornByBar[int(orn.barNumber)].add(str(orn.ornamentType))

    feats75, contours24 = np.zeros((m, DNA_H1_IN_DIM), dtype=np.float32), np.zeros((m, 24), dtype=np.float32)
    chromas, rhythms, x0Mat = np.zeros((m, 12), dtype=np.float32), np.zeros((m, 16), dtype=np.float32), np.zeros((m, DNA_H3_NODE_DIM), dtype=np.float32)
    barStats: dict[int, dict[str, Any]] = {}
    for i, (mNum, t0, t1) in enumerate(bounds):
        feats75[i], contours24[i], chromas[i], rhythms[i], x0Mat[i], barStats[mNum] = _extractOneBarVectors(
            mNum, byBar.get(mNum, []), t0, t1, ornByBar, beatsInBar=beatsInBar, familyOnehot5=famVec,
        )
    _attachHighS0Pitches(barStats, bounds, stateTensor)

    heads = dnaHeads if dnaHeads is not None else loadNeuralDnaHeads()
    zH1, shelfLogits = heads.encodeSwitchbarH1(feats75)
    zH4 = heads.encodeMotifH4(contours24)
    embZ = _l2Rows(np.concatenate([zH1 * np.float32(_H1_Z_SCALE), zH4 * np.float32(_H4_Z_SCALE)], axis=1))
    cNorm, rNorm = _l2Rows(chromas), _l2Rows(rhythms)
    a0Core = _computeAffinityMatrix(embZ, cNorm, rNorm, tauA)
    level0 = np.zeros((nSq, nSq), dtype=np.float32)
    level0[:m, :m] = a0Core
    level1 = _computeLevel1PhraseAffinity(embZ, cNorm, rNorm, tauA)
    fused = _buildFusedAffinity(a0Core, level1, zH4, cNorm, rNorm, tauA)
    _quarantineCadenzaRows(fused, ornByBar, m)

    formBars = {int(fm.measureNumber) for fm in graph.formMarkers if fm.markerType in ("double_barline", "repeat_start", "repeat_end", "rehearsal")}
    sectionRoots = _footeNoveltyPeaks(a0Core, level1, formBars)
    veb = RootedVebHierarchy(totalBars=m, universeSize=nSq)
    for rBar in sectionRoots:
        veb.insert(rBar)

    eqClasses = _clusterEquivalenceClasses(fused)
    dNorm, pOn, rCqt = _collectBarQualitySignals(graph, bounds, barStats, songDna, stateTensor)
    anchorWeights = computeAnchorWeights(level0, m, eqClasses, dNorm, pOn, rCqt)
    exemplarByBar: dict[int, int] = {}
    for cid, bars in eqClasses.items():
        exBar = max(bars, key=lambda b: (anchorWeights.get(b, 0.0), -b))
        veb.registerMotifClass(cid, bars, exBar)
        for b in bars:
            exemplarByBar[b] = exBar
    bridges = _buildRepriseBridges(veb, fused, eqClasses)
    return BarNodeStructuralGraph(
        m, nSq, nPairs, tuple(bounds), level0, level1, fused, embZ, x0Mat, shelfLogits,
        veb, tuple(sectionRoots), eqClasses, anchorWeights, exemplarByBar, bridges, barStats, heads,
    )


def _attachHighS0Pitches(barStats: dict[int, dict[str, Any]], bounds: list[tuple[int, float, float]], stateTensor: Any | None) -> None:
    posts = getattr(stateTensor, "posteriors", None) if stateTensor is not None else None
    if not posts or not bounds:
        return
    starts = np.fromiter((b[1] for b in bounds), dtype=np.float64, count=len(bounds))
    for rec in posts:
        s0Raw = rec.s0Cal if getattr(rec, "s0Cal", None) is not None else rec.s0Nat
        if s0Raw is None or normalizeCalibratedS0(float(s0Raw), stateTensor) <= 3.5:
            continue
        idx = max(0, min(len(bounds) - 1, int(np.searchsorted(starts, float(rec.onsetSec) + 1e-4, side="right")) - 1))
        if (st := barStats.get(bounds[idx][0])) is not None:
            st.setdefault("highS0Pitches", set()).add(int(rec.midiPitch))


def _quarantineCadenzaRows(fused: np.ndarray, ornByBar: dict[int, set[str]], totalBars: int) -> None:
    for mNum, oTypes in ornByBar.items():
        if "cadenza_fioritura" in oTypes and 1 <= mNum <= totalBars:
            fused[mNum - 1, :], fused[:, mNum - 1] = 0.0, 0.0


def _isVariedReprise(curSt: dict[str, Any], exSt: dict[str, Any]) -> bool:
    nM, nEx = int(curSt.get("noteCount", 0)), int(exSt.get("noteCount", 0))
    if nEx > 0 and abs(nM - nEx) / float(max(1, nEx)) > 0.25:
        return True
    return len((curSt.get("highS0Pitches") or set()) - (exSt.get("highS0Pitches") or set())) >= 2


def _transposedSplitPitch(curSt: dict[str, Any], exSt: dict[str, Any]) -> float:
    exSp = float(exSt.get("splitPitch", 60.0))
    if "p20" not in curSt or "p20" not in exSt:
        return exSp
    d20, d80 = float(curSt["p20"]) - float(exSt["p20"]), float(curSt["p80"]) - float(exSt["p80"])
    sh = round(0.5 * (d20 + d80))
    effSh = float(sh) if (sh != 0 and d20 * sh > 0.0 and d80 * sh > 0.0 and min(abs(d20), abs(d80)) >= 0.7 * abs(sh)) else 0.0
    return max(float(curSt.get("pMin", 21.0)), min(float(curSt.get("pMax", 108.0)), exSp + effSh))


def _normalizedExemplarGridProbs(xEx: list[float]) -> list[float]:
    raw = [max(0.0, float(xEx[i])) for i in range(4)]
    tot = sum(raw)
    return [v / tot for v in raw] if tot > 1e-6 else [0.25, 0.25, 0.25, 0.25]


def decodeBarNodeStructuralPriors(
    barMatrix: BarNodeStructuralGraph, xFinal: np.ndarray,
    extOodClamped: bool, kmIters: int, maxCont: float, empLip: float,
) -> BarNodeStructuralPriors:
    """Decode bounded sign-consistent 4-channel soft priors from KM-propagated exemplar states (0 pitch mutation)."""
    xFinList, affList = xFinal.tolist(), barMatrix.fusedAffinity.tolist()
    exMap, stats = barMatrix.exemplarBarByBar, barMatrix.barStats
    b3Cap = float(DOMAIN_BUDGETS["grid"]["B3"])
    prefGrids, gridBiases, cardPriors, handBiases, splitPriors, ornBiases = {}, {}, {}, {}, {}, {}
    for m in range(1, barMatrix.totalBars + 1):
        ex = exMap.get(m, m)
        w = max(0.0, min(1.0, float(affList[m - 1][ex - 1])))
        if ex == m or w < 0.72:
            continue
        xEx = xFinList[ex - 1]
        curSt, exSt = stats.get(m, {}), stats.get(ex, {})
        varied = _isVariedReprise(curSt, exSt)
        if not varied:
            pEx = _normalizedExemplarGridProbs(xEx)
            gridBiases[m] = {g: round(max(-b3Cap, min(b3Cap, -b3Cap * ((pEx[i] - 0.25) / 0.75) * w)), 5) for i, g in enumerate(_GRID_ORDER_4)}
            bestIdx = max(range(4), key=lambda i: pEx[i])
            if w >= 0.78 and pEx[bestIdx] >= 0.50:
                prefGrids[m] = _GRID_ORDER_4[bestIdx]
            cardPriors[m] = round(max(1.0, min(6.0, float(xEx[4]) * 6.0)), 3)
        if w >= 0.78:
            tSp = _transposedSplitPitch(curSt, exSt)
            scale = 1.0 if abs(float(curSt.get("splitPitch", 60.0)) - tSp) >= 2.0 else 0.45
            handBiases[m] = round(max(-2.5, min(2.5, 2.5 * w * (0.45 + 0.55 * float(xEx[8])) * scale)), 4)
            splitPriors[m] = round(tSp, 2)
            if not varied:
                ornBiases[m] = {k: round(max(0.0, min(0.35, 0.35 * w * max(0.0, float(xEx[10 + i])))), 4) for i, k in enumerate(("acciaccatura", "arpeggiate", "cadenza_fioritura"))}
    return BarNodeStructuralPriors(
        level0Dim=barMatrix.level0Dim, level1Dim=barMatrix.level1Dim, totalBars=barMatrix.totalBars,
        sectionRoots=list(barMatrix.sectionRoots), exemplarBarByBar=dict(exMap),
        anchorScores=dict(barMatrix.anchorWeights), preferredGrids=prefGrids, gridBiases=gridBiases,
        chordCardPriors=cardPriors, handSymmetryBiases=handBiases, handSplitPitchPriors=splitPriors,
        ornamentBiases=ornBiases, externalOodClamped=extOodClamped,
        kmIterations=kmIters, maxContractionRatio=round(maxCont, 6), empiricalLipschitz=round(empLip, 6),
    )


def runTrackABarNodeBeliefPropagation(
    graph: CandidateNoteGraph, barMatrix: BarNodeStructuralGraph, *,
    songDna: Any | None = None, stateTensor: Any | None = None,
    dnaHeads: NeuralDnaHeads | None = None, nIters: int = TRACK_A_MAX_BP_ITERS, dampingLambda: float = TRACK_A_KM_LAMBDA,
) -> tuple[BarNodeStructuralPriors, list[dict[str, Any]]]:
    """Track-A APPNP-teleported KM-damped Banach GAT propagation (`A >= 0.72` pruned, `beta <= 0.65`, 0 pitch mutation)."""
    heads = dnaHeads if dnaHeads is not None else barMatrix.dnaHeads
    x0 = np.asarray(barMatrix.barFeaturesX0, dtype=np.float32)
    affPruned = np.where(barMatrix.fusedAffinity >= np.float32(0.72), barMatrix.fusedAffinity, np.float32(0.0))
    embZ = barMatrix.barEmbeddingsZ
    pMat = heads.computeAttentionMatrix(affPruned, embZ)
    xCur, kEff, lam = x0.copy(), min(TRACK_A_MAX_BP_ITERS, max(1, int(nIters))), float(dampingLambda)
    prevStep, maxCont = None, 0.0
    for _ in range(kEff):
        msg = heads.propagateGatH3(xCur, affPruned, embZ, precomputedP=pMat)
        xNext = (1.0 - lam) * xCur + lam * ((1.0 - TRACK_A_BETA_SUM) * x0 + TRACK_A_BETA_SUM * msg)
        step = float(np.max(np.abs(xNext - xCur))) if xNext.size > 0 else 0.0
        if prevStep is not None and prevStep > 1e-12:
            maxCont = max(maxCont, step / prevStep)
        prevStep, xCur = step, xNext
    extOodClamped = (songDna is None) or (float(getattr(songDna, "alphaBar", 0.0) or 0.0) < 0.15)
    priors = barMatrix.decodeStructuralPriors(xCur, extOodClamped, kEff, maxCont, float(heads.empiricalLipschitz))
    probes = barMatrix.extractSiblingConflictProbes(graph)
    if stateTensor is not None:
        stateTensor.dnaSiblingConflictProbes = list(probes)
    return priors, probes
