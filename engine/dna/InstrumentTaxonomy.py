from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)

from engine.dna.BitstringCodec import MASK_ALL
from engine.dna.CorpusCatalog import isHeldOutPath
from engine.dna.CSRIndex import (
    _SQRT_W_48,
    CSRHotIndex,
    _maskSlicesAndWeightSum,
    buildCsrIndex,
)

TIER_A_MAX_DEATH_YEAR = 1955
TIER_A_MAX_PUB_YEAR = 1930
MIN_PIONEER_COMPOSERS_FLOOR = 5
MIN_PIONEER_ERAS_FLOOR = 4
DEFAULT_PER_COMPOSER_CAP = 200
MAX_PER_COMPOSER_CAP = 250
EB_PRIOR_STRENGTH = 250.0
EB_SHRINK_THRESHOLD = 400


@dataclass(frozen=True, slots=True)
class CanonicalInstrumentSpec:
    instId: int
    canonicalName: str
    family: str
    familyIdx: int
    prototypeBudget: int
    rhythmicOnly: bool
    midiMin: int
    midiMax: int


# 18 canonical uint8 unique physical instruments (total budget = 43,800 <= 50,000).
# Separates 17 pitched_percussion from 18 unpitched_percussion (rhythmic-only mask) and keeps 10 saxophone.
# Boundary note (R4-01): harp (16) lives in `strings` (familyIdx=0, concert pedal range MIDI 24..103 C1..G7)
# to stay aligned with GM 47 / ScorePartRouting non-keyboard classification; midiMin..midiMax are SSOT register bounds.
CANONICAL_INSTRUMENTS: tuple[CanonicalInstrumentSpec, ...] = (
    CanonicalInstrumentSpec(1, "piano", "keyboard", 4, 6000, False, 21, 108),
    CanonicalInstrumentSpec(2, "violin", "strings", 0, 4000, False, 55, 103),
    CanonicalInstrumentSpec(3, "viola", "strings", 0, 2500, False, 48, 91),
    CanonicalInstrumentSpec(4, "cello", "strings", 0, 3500, False, 36, 84),
    CanonicalInstrumentSpec(5, "contrabass", "strings", 0, 2000, False, 28, 67),
    CanonicalInstrumentSpec(6, "flute", "woodwinds", 1, 2500, False, 60, 98),
    CanonicalInstrumentSpec(7, "oboe", "woodwinds", 1, 2200, False, 58, 91),
    CanonicalInstrumentSpec(8, "clarinet", "woodwinds", 1, 2500, False, 50, 94),
    CanonicalInstrumentSpec(9, "bassoon", "woodwinds", 1, 2200, False, 34, 75),
    CanonicalInstrumentSpec(10, "saxophone", "woodwinds", 1, 2000, False, 44, 87),
    CanonicalInstrumentSpec(11, "horn", "brass", 2, 2500, False, 41, 77),
    CanonicalInstrumentSpec(12, "trumpet", "brass", 2, 2500, False, 52, 84),
    CanonicalInstrumentSpec(13, "trombone", "brass", 2, 2000, False, 40, 72),
    CanonicalInstrumentSpec(14, "tuba", "brass", 2, 1200, False, 28, 58),
    CanonicalInstrumentSpec(15, "timpani", "percussion", 3, 1500, False, 38, 57),
    CanonicalInstrumentSpec(16, "harp", "strings", 0, 2000, False, 24, 103),
    CanonicalInstrumentSpec(17, "pitched_percussion", "percussion", 3, 1200, False, 48, 108),
    CanonicalInstrumentSpec(18, "unpitched_percussion", "percussion", 3, 1500, True, 35, 81),
)

INSTRUMENT_BY_ID: dict[int, CanonicalInstrumentSpec] = {s.instId: s for s in CANONICAL_INSTRUMENTS}
INSTRUMENT_ID_BY_NAME: dict[str, int] = {s.canonicalName: s.instId for s in CANONICAL_INSTRUMENTS}
TOTAL_PROTOTYPE_BUDGET: int = sum(s.prototypeBudget for s in CANONICAL_INSTRUMENTS)

# 48D rhythmic-only mask for instId=18 (unpitched_percussion): keeps density/syncopation/triplet/polyphony,
# Basis2 dynamics/articulation/tempo/duty-cycle, and Basis3 family+tailDecay; zeroes pitch/contour/harmony.
UNPITCHED_RHYTHMIC_MASK_48: np.ndarray = np.array(
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    + [1.0] * 12
    + [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    + [0.0] * 8,
    dtype=np.float32,
)

_ALIAS_KEYWORDS: tuple[tuple[tuple[str, ...], int], ...] = (
    (("unpitched percussion", "unpitched", "drum kit", "snare", "bass drum", "cymbal", "tam tam", "triangle", "tambourine"), 18),
    (("pitched percussion", "percussion pitched", "celesta", "glockenspiel", "xylophone", "marimba", "vibraphone", "tubular bells", "chimes"), 17),
    (("harpsichord", "clavecin", "cembalo", "piano", "pianoforte", "fortepiano", "clavichord", "klavier", "organ", "keyboard"), 1),
    (("contrabass clarinet", "bass clarinet", "basset horn", "clarinet", "clarinette", "klarinette"), 8),
    (("piccolo trumpet", "trumpet", "trompette", "cornet", "tromba", "trompete"), 12),
    (("english horn", "cor anglais", "corno inglese", "oboe", "hautbois"), 7),
    (("timpani", "pauken", "kettledrum"), 15),
    (("harp", "harfe", "arpa"), 16),
    (("contrabassoon", "contrafagott", "bassoon", "basson", "fagott", "fagotto"), 9),
    (("contrabass", "contrebasse", "double bass", "kontrabass", "string bass"), 5),
    (("violoncello", "cello"), 4),
    (("viola", "bratsche"), 3),
    (("violin", "violon", "violino", "geige"), 2),
    (("piccolo", "flute", "flauto", "flote"), 6),
    (("saxophone", "sax", "alto sax", "tenor sax", "soprano sax", "baritone sax"), 10),
    (("french horn", "waldhorn", "corno", "horn"), 11),
    (("trombone", "posaune"), 13),
    (("tuba", "euphonium"), 14),
    (("percussion", "drums"), 18),
)

_ALIAS_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = tuple(
    (
        re.compile(
            "|".join(rf"(?<![a-z]){re.escape(kw)}(?![a-z])" for kw in keywords),
            flags=re.IGNORECASE,
        ),
        instId,
    )
    for keywords, instId in _ALIAS_KEYWORDS
)

_GM_DIRECT_MAP: dict[int, int] = {
    41: 2, 42: 3, 43: 4, 44: 5, 45: 2, 46: 2, 47: 16, 48: 15, 49: 2, 50: 2,
    57: 12, 58: 13, 59: 14, 60: 12, 61: 11, 62: 11, 63: 11, 64: 11, 69: 7, 70: 7, 71: 9, 72: 8,
}


def _foldAccents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalizeComposerKey(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value).strip().lower())


def _resolveFromGmProgram(midiProgram: int) -> int:
    """Map 1-based GM program [1..128] (plus 0-based grand piano 0->1) to canonical uint8 ID (0 if unmapped)."""
    p = int(midiProgram)
    if p == 0 or 1 <= p <= 8 or 17 <= p <= 24:
        return 1
    if 9 <= p <= 16 or 113 <= p <= 115:
        return 17
    if 116 <= p <= 120:
        return 18
    if 65 <= p <= 68:
        return 10
    if 73 <= p <= 80:
        return 6
    return _GM_DIRECT_MAP.get(p, 0)


def resolveCanonicalInstrumentId(
    nameOrId: str = "",
    midiProgram: int | None = None,
    isDrumChannel: bool = False,
) -> int:
    """Resolve instrument name/id (with NFKD accent folding) or GM program to canonical ID in [1..18] (0 if unknown)."""
    if not isinstance(isDrumChannel, bool) or isinstance(midiProgram, bool):
        raise ValueError(f"midiProgram must not be bool and isDrumChannel must be bool, got {midiProgram!r}, {isDrumChannel!r}")
    if isDrumChannel:
        return 18
    clean = _foldAccents(nameOrId).strip().lower()
    if clean in INSTRUMENT_ID_BY_NAME:
        return INSTRUMENT_ID_BY_NAME[clean]
    if clean:
        norm = re.sub(r"[_\-()/.,]+", " ", clean)
        norm = re.sub(r"\s+", " ", norm).strip()
        for pat, instId in _ALIAS_PATTERNS:
            if pat.search(norm):
                return instId
    return _resolveFromGmProgram(midiProgram) if midiProgram is not None else 0


def applyInstrumentFeatureMask(vec48: np.ndarray, instId: int) -> np.ndarray:
    """Apply rhythmic-only mask for unpitched_percussion (instId=18); copy-consistent for [1..17]."""
    arr = np.asarray(vec48, dtype=np.float32)
    if arr.shape[-1] != 48:
        raise ValueError(f"Expected 48D footprint vector, got shape {arr.shape}")
    return (arr * UNPITCHED_RHYTHMIC_MASK_48) if int(instId) == 18 else arr.copy()


def empiricalBayesAlpha(instPartitionCount: int, priorStrength: float = EB_PRIOR_STRENGTH) -> float:
    """Empirical-Bayes instrument shrinkage weight alpha = N / (N + 250) in [0, 1)."""
    n = max(0.0, float(instPartitionCount))
    return n / (n + max(1e-6, float(priorStrength)))


def shrinkToFamilySimilarity(
    instSim: np.ndarray | float,
    familySim: np.ndarray | float,
    instPartitionCount: int,
    priorStrength: float = EB_PRIOR_STRENGTH,
    shrinkThreshold: int = EB_SHRINK_THRESHOLD,
) -> np.ndarray | float:
    """Continuously shrink sparse instrument similarity toward family similarity on [0, shrinkThreshold]."""
    n = max(0.0, float(instPartitionCount))
    if n <= 0.0:
        return familySim
    thr = max(0.0, float(shrinkThreshold))
    if thr <= 0.0 or n >= thr:
        return instSim
    prior = max(1e-6, float(priorStrength))
    if thr <= prior:
        alpha = n / thr
    elif n <= prior:
        alpha = empiricalBayesAlpha(instPartitionCount, priorStrength=prior)
    else:
        a0 = prior / (2.0 * prior)  # == empiricalBayesAlpha(prior, prior) == 0.5
        alpha = a0 + (1.0 - a0) * ((n - prior) / (thr - prior))
    return alpha * instSim + (1.0 - alpha) * familySim


def isTierAGlobalPd(deathYear: int | None, pubYear: int | None, isCc0: bool = False) -> bool:
    """Strict Tier-A Global Public Domain gate: CC0 OR (death <= 1955 AND pub <= 1930 when known, years > 0)."""
    if isinstance(deathYear, bool) or isinstance(pubYear, bool) or not isinstance(isCc0, bool):
        raise ValueError(f"deathYear/pubYear must be int|None and isCc0 must be bool, got {deathYear!r}, {pubYear!r}, {isCc0!r}")
    if deathYear is not None and int(deathYear) <= 0:
        return False
    if pubYear is not None and int(pubYear) <= 0:
        return False
    if isCc0:
        return True
    if deathYear is None or int(deathYear) > TIER_A_MAX_DEATH_YEAR:
        return False
    return True if pubYear is None else (int(pubYear) <= TIER_A_MAX_PUB_YEAR)


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    pieceId: str
    sourcePath: str
    composer: str
    era: str
    styleLabel: str
    instId: int
    deathYear: int | None = None
    pubYear: int | None = None
    isCc0: bool = False
    measureNumber: int = 1
    noteCount: int = 1


@dataclass(slots=True)
class CompiledUniverseV2:
    """Unified 3pp.v2 branched CSR-IVF float16 DNA index (~8.9 MB at 43.8k inst + 25k ensemble)."""

    csrIndex: CSRHotIndex
    instIds: np.ndarray
    instCounts: dict[int, int]
    coverageAudit: dict[int, tuple[int, int, bool]]
    rejectedHoldout: int
    rejectedNonTierA: int
    ensemblePrototypesFp16: np.ndarray | None = None

    def ramBytes(self) -> int:
        idx = self.csrIndex
        arrays = (
            idx.uX, idx.nodeIds, idx.styleIdx, idx.mortonU24, idx.bitstringU64,
            idx.instFamily, idx.measureNumber, idx.noteCount,
            idx.normSqB1, idx.normSqB2, idx.normSqB3, idx.centroids, idx.indptr,
            self.instIds,
        )
        total = sum(int(a.nbytes) for a in arrays)
        if self.ensemblePrototypesFp16 is not None:
            total += int(self.ensemblePrototypesFp16.nbytes)
        return total

    def queryBranchedPerIdiom(
        self,
        qRaw48: np.ndarray,
        instId: int,
        basisMask: int = MASK_ALL,
        similarityTau: float = 0.22,
        topK: int | None = 16,
    ) -> np.ndarray:
        """Query 3pp.v2 with unpitched mask + continuous EB shrinkage (self excluded from famPool)."""
        instIdInt = int(instId)
        if instIdInt not in INSTRUMENT_BY_ID:
            raise ValueError(f"Unknown canonical instId: {instId} (expected 1..18)")
        if topK is not None and int(topK) <= 0:
            raise ValueError(f"topK must be > 0 or None, got {topK}")
        if isinstance(similarityTau, bool) or not math.isfinite(float(similarityTau)) or float(similarityTau) <= 0.0:
            raise ValueError(f"similarityTau must be finite and > 0, got {similarityTau}")
        qMasked = applyInstrumentFeatureMask(qRaw48, instIdInt)
        if qMasked.ndim == 1:
            qMasked = qMasked[None, :]
        elif qMasked.ndim != 2:
            raise ValueError(f"Expected 1D (48,) or 2D (B, 48) query, got shape {qMasked.shape}")
        if not np.all(np.isfinite(qMasked)):
            raise ValueError("queryBranchedPerIdiom received non-finite query values (NaN or Inf)")
        idx = self.csrIndex
        nQ, nS = qMasked.shape[0], idx.nStyles
        if nQ == 0 or nS == 0 or idx.nNodes == 0:
            return np.zeros((nQ, nS), dtype=np.float64)
        rhythmicOnly = INSTRUMENT_BY_ID[instIdInt].rhythmicOnly
        famIdx = INSTRUMENT_BY_ID[instIdInt].familyIdx
        famPool = np.flatnonzero((idx.instFamily == famIdx) & (self.instIds != instIdInt)).astype(np.int32)
        instPool = np.flatnonzero(self.instIds == instIdInt).astype(np.int32)
        nInst = int(instPool.size)
        if nInst == 0:
            return _scorePoolPerIdiom(idx, qMasked, famPool, basisMask, similarityTau, topK, rhythmicOnly=rhythmicOnly)
        instScores = _scorePoolPerIdiom(idx, qMasked, instPool, basisMask, similarityTau, topK, rhythmicOnly=rhythmicOnly)
        if famPool.size == 0:
            return instScores
        famScores = _scorePoolPerIdiom(idx, qMasked, famPool, basisMask, similarityTau, topK, rhythmicOnly=rhythmicOnly)
        return np.asarray(shrinkToFamilySimilarity(instScores, famScores, nInst), dtype=np.float64)


def _computeRhythmicMaskedDistMatrix(
    idx: CSRHotIndex,
    qRaw48: np.ndarray,
    basisMask: int,
    poolIdx: np.ndarray,
) -> np.ndarray:
    cols, _wFull, _ = _maskSlicesAndWeightSum(basisMask)
    activeCols = cols[UNPITCHED_RHYTHMIC_MASK_48[cols] > 0.0]
    if activeCols.size == 0 or poolIdx.size == 0:
        return np.zeros((qRaw48.shape[0], poolIdx.size), dtype=np.float32)
    wActive = float(np.sum(_SQRT_W_48[activeCols] ** 2))
    qW = qRaw48[:, activeCols].astype(np.float32, copy=False) * _SQRT_W_48[None, activeCols]
    uSub = idx.uX[poolIdx][:, activeCols].astype(np.float32, copy=False)
    qNormSq = np.sum(qW * qW, axis=1, keepdims=True)
    uNormSq = np.sum(uSub * uSub, axis=1, keepdims=True).T
    dSq = np.maximum(0.0, qNormSq + uNormSq - 2.0 * (qW @ uSub.T))
    return np.clip(np.sqrt(dSq / np.float32(max(1e-6, wActive))) * np.float32(1.8), 0.0, 1.0)


def _scorePoolPerIdiom(
    idx: CSRHotIndex,
    qRaw48: np.ndarray,
    poolIdx: np.ndarray,
    basisMask: int,
    similarityTau: float,
    topK: int | None,
    rhythmicOnly: bool = False,
) -> np.ndarray:
    nQ, nS = qRaw48.shape[0], idx.nStyles
    out = np.zeros((nQ, nS), dtype=np.float64)
    if poolIdx.size == 0:
        return out
    dists = (
        _computeRhythmicMaskedDistMatrix(idx, qRaw48, basisMask, poolIdx)
        if rhythmicOnly
        else idx._computeMaskedDistMatrix(qRaw48, basisMask, poolIdx)
    )
    invDen = -0.5 / (max(1e-4, float(similarityTau)) ** 2)
    styles = idx.styleIdx[poolIdx]
    kEff = min(poolIdx.size, int(topK)) if topK is not None else poolIdx.size
    cols = np.argpartition(dists, kEff - 1, axis=1)[:, :kEff] if kEff < poolIdx.size else np.broadcast_to(np.arange(poolIdx.size)[None, :], (nQ, poolIdx.size))
    sims = np.exp((np.take_along_axis(dists, cols, axis=1).astype(np.float64) ** 2) * invDen)
    stSel = styles[cols]
    for b in range(nQ):
        np.add.at(out[b], stSel[b], sims[b])
    return out / max(1.0, float(kEff))


def _selectDiverseCap(vecs48: np.ndarray, indices: np.ndarray, cap: int) -> np.ndarray:
    """Deterministic greedy farthest-point prototype subsampling capped at <= cap (NaN & cap<=0 safe)."""
    if cap <= 0 or indices.size == 0:
        return np.empty(0, dtype=np.int32)
    subAll = vecs48[indices].astype(np.float32, copy=False)
    finiteMask = np.all(np.isfinite(subAll), axis=1)
    validIdx = indices[finiteMask]
    if validIdx.size == 0:
        logger.warning("_selectDiverseCap dropped all %d candidate rows due to non-finite values.", int(indices.size))
        return np.empty(0, dtype=np.int32)
    if validIdx.size <= cap:
        return np.sort(validIdx.astype(np.int32, copy=False))
    sub = subAll[finiteMask]
    centroid = np.mean(sub, axis=0)
    first = int(np.argmin(np.sum((sub - centroid) ** 2, axis=1)))
    chosen = np.empty(cap, dtype=np.int32)
    chosen[0] = first
    minSq = np.sum((sub - sub[first]) ** 2, axis=1)
    minSq[first] = -1.0
    for k in range(1, cap):
        nxt = int(np.argmax(minSq))
        chosen[k] = nxt
        dSq = np.sum((sub - sub[nxt]) ** 2, axis=1)
        np.minimum(minSq, dSq, out=minSq)
        minSq[nxt] = -1.0
    return np.sort(validIdx[chosen])


def auditCoverageFloor(records: Sequence[ProvenanceRecord]) -> dict[int, tuple[int, int, bool]]:
    """Audit K>=5 pioneer composers across >=4 eras for all 18 canonical instruments (ignores empty metadata)."""
    compByInst: dict[int, set[str]] = {i: set() for i in range(1, 19)}
    eraByInst: dict[int, set[str]] = {i: set() for i in range(1, 19)}
    for rec in records:
        if rec.instId not in INSTRUMENT_BY_ID:
            continue
        comp = _normalizeComposerKey(rec.composer)
        era = _normalizeComposerKey(rec.era)
        if comp:
            compByInst[rec.instId].add(comp)
        if era:
            eraByInst[rec.instId].add(era)
    out: dict[int, tuple[int, int, bool]] = {}
    for instId in range(1, 19):
        nC, nE = len(compByInst[instId]), len(eraByInst[instId])
        out[instId] = (nC, nE, nC >= MIN_PIONEER_COMPOSERS_FLOOR and nE >= MIN_PIONEER_ERAS_FLOOR)
    return out


def _filterEligibleRows(records: Sequence[ProvenanceRecord]) -> tuple[list[int], int, int]:
    kept: list[int] = []
    rejHold, rejPd = 0, 0
    for i, rec in enumerate(records):
        pid = unicodedata.normalize("NFC", rec.pieceId)
        sp = unicodedata.normalize("NFC", rec.sourcePath)
        if isHeldOutPath(pid) or isHeldOutPath(sp):
            rejHold += 1
            continue
        if not isTierAGlobalPd(rec.deathYear, rec.pubYear, rec.isCc0):
            rejPd += 1
            continue
        if rec.instId in INSTRUMENT_BY_ID:
            kept.append(i)
    return kept, rejHold, rejPd


def _capByInstrumentAndComposer(
    rawVec48: np.ndarray,
    records: Sequence[ProvenanceRecord],
    eligible: list[int],
    perComposerCap: int,
) -> np.ndarray:
    if int(perComposerCap) <= 0:
        raise ValueError(f"perComposerCap must be > 0, got {perComposerCap}")
    effCap = min(MAX_PER_COMPOSER_CAP, int(perComposerCap))
    vecsForCap = rawVec48.astype(np.float32, copy=True)
    unpIdxs = [i for i in eligible if records[i].instId == 18]
    if unpIdxs:
        vecsForCap[unpIdxs] *= UNPITCHED_RHYTHMIC_MASK_48[None, :]
    byInstComp: dict[tuple[int, str], list[int]] = {}
    for i in eligible:
        rec = records[i]
        byInstComp.setdefault((rec.instId, _normalizeComposerKey(rec.composer)), []).append(i)
    byInst: dict[int, list[int]] = {}
    for (instId, _comp), idxs in sorted(byInstComp.items()):
        sel = _selectDiverseCap(vecsForCap, np.array(idxs, dtype=np.int32), effCap)
        byInst.setdefault(instId, []).extend(sel.tolist())
    finalIdxs: list[int] = []
    for instId, idxs in sorted(byInst.items()):
        budget = INSTRUMENT_BY_ID[instId].prototypeBudget
        sel = _selectDiverseCap(vecsForCap, np.array(idxs, dtype=np.int32), budget)
        finalIdxs.extend(sel.tolist())
    return np.array(sorted(finalIdxs), dtype=np.int32)


def _extractRecordMetaArrays(
    keptRecs: Sequence[ProvenanceRecord],
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    styleNames = sorted({r.styleLabel for r in keptRecs})
    styleToIdx = {s: i for i, s in enumerate(styleNames)}
    eraVotes: dict[str, Counter[str]] = {}
    for r in keptRecs:
        eraVotes.setdefault(r.styleLabel, Counter())[r.era] += 1
    eraNames = [sorted(eraVotes[s].items(), key=lambda kv: (-kv[1], kv[0]))[0][0] for s in styleNames]
    n = len(keptRecs)
    instArr = np.empty(n, dtype=np.uint8)
    famArr = np.empty(n, dtype=np.uint8)
    styleIdx = np.empty(n, dtype=np.uint16)
    measArr = np.empty(n, dtype=np.uint16)
    cntArr = np.empty(n, dtype=np.uint16)
    for idx, rec in enumerate(keptRecs):
        instArr[idx] = rec.instId
        famArr[idx] = INSTRUMENT_BY_ID[rec.instId].familyIdx
        styleIdx[idx] = styleToIdx[rec.styleLabel]
        measArr[idx] = max(1, min(65535, rec.measureNumber))
        cntArr[idx] = max(0, min(65535, rec.noteCount))
    return styleNames, eraNames, instArr, famArr, styleIdx, measArr, cntArr


def _buildV2CsrIndex(
    rawVec48: np.ndarray,
    bitstringsU64: np.ndarray,
    mortonU24: np.ndarray,
    selected: np.ndarray,
    keptRecs: Sequence[ProvenanceRecord],
    digest: str,
) -> tuple[CSRHotIndex, np.ndarray]:
    n = int(selected.size)
    styleNames, eraNames, instArr, famArr, styleIdx, measArr, cntArr = _extractRecordMetaArrays(keptRecs)
    if n == 0:
        csr = buildCsrIndex(
            digest=digest, styleNames=styleNames, eraNames=eraNames,
            rawVec48=np.empty((0, 48), dtype=np.float32), nodeIds=np.empty(0, dtype=np.int32),
            styleIdx=styleIdx, mortonU24=np.empty(0, dtype=np.uint32),
            bitstringU64=np.empty(0, dtype=np.uint64), instFamily=famArr,
            measureNumber=measArr, noteCount=cntArr,
        )
        return csr, instArr
    vecs = rawVec48[selected].astype(np.float32, copy=True)
    unpitchedMask = instArr == 18
    if np.any(unpitchedMask):
        vecs[unpitchedMask] *= UNPITCHED_RHYTHMIC_MASK_48[None, :]
    csr = buildCsrIndex(
        digest=digest, styleNames=styleNames, eraNames=eraNames, rawVec48=vecs,
        nodeIds=np.arange(1, n + 1, dtype=np.int32), styleIdx=styleIdx,
        mortonU24=mortonU24[selected].astype(np.uint32, copy=False),
        bitstringU64=bitstringsU64[selected].astype(np.uint64, copy=False),
        instFamily=famArr, measureNumber=measArr, noteCount=cntArr,
    )
    return csr, instArr[csr.nodeIds - 1]


def _validateCompileInputs(
    rawVec48: np.ndarray,
    bitstringsU64: np.ndarray,
    mortonU24: np.ndarray,
    nRec: int,
    ensemblePrototypesFp16: np.ndarray | None,
) -> None:
    if rawVec48.ndim != 2 or rawVec48.shape[1] != 48 or rawVec48.shape[0] != nRec:
        raise ValueError(f"Expected rawVec48 shape [N, 48] matching {nRec} records, got {rawVec48.shape}")
    if bitstringsU64.ndim != 1 or bitstringsU64.shape[0] != nRec:
        raise ValueError(f"Expected bitstringsU64 shape ({nRec},), got {bitstringsU64.shape}")
    if mortonU24.ndim != 1 or mortonU24.shape[0] != nRec:
        raise ValueError(f"Expected mortonU24 shape ({nRec},), got {mortonU24.shape}")
    if ensemblePrototypesFp16 is None:
        return
    if ensemblePrototypesFp16.ndim != 2 or ensemblePrototypesFp16.shape[1] != 48 or ensemblePrototypesFp16.dtype != np.float16:
        raise ValueError(f"Expected ensemblePrototypesFp16 as (M, 48) float16, got {ensemblePrototypesFp16.shape} {ensemblePrototypesFp16.dtype}")
    if not np.all(np.isfinite(ensemblePrototypesFp16)):
        raise ValueError("ensemblePrototypesFp16 contains non-finite values (NaN or Inf)")


def compileUniverseV2(
    rawVec48: np.ndarray,
    bitstringsU64: np.ndarray,
    mortonU24: np.ndarray,
    records: Sequence[ProvenanceRecord],
    perComposerCap: int = DEFAULT_PER_COMPOSER_CAP,
    digest: str = "v2_local",
    ensemblePrototypesFp16: np.ndarray | None = None,
) -> CompiledUniverseV2:
    """Compile branched 3pp.v2 CSR-IVF float16 universe: Tier-A PD only, 0% holdout, K>=5 floor, <=250/composer cap."""
    _validateCompileInputs(rawVec48, bitstringsU64, mortonU24, len(records), ensemblePrototypesFp16)
    eligible, rejHold, rejPd = _filterEligibleRows(records)
    selected = _capByInstrumentAndComposer(rawVec48, records, eligible, perComposerCap)
    keptRecs = [records[int(i)] for i in selected.tolist()]
    coverage = auditCoverageFloor(keptRecs)
    csr, instReordered = _buildV2CsrIndex(rawVec48, bitstringsU64, mortonU24, selected, keptRecs, digest)
    countsArr = np.bincount(instReordered, minlength=19) if instReordered.size > 0 else np.zeros(19, dtype=np.int64)
    instCounts = {i: int(countsArr[i]) for i in range(1, 19) if countsArr[i] > 0}
    return CompiledUniverseV2(
        csrIndex=csr, instIds=instReordered, instCounts=instCounts,
        coverageAudit=coverage, rejectedHoldout=rejHold, rejectedNonTierA=rejPd,
        ensemblePrototypesFp16=ensemblePrototypesFp16,
    )
