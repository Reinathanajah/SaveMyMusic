from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from engine.dna.BitstringCodec import MASK_ALL
from engine.dna.CorpusCatalog import isHeldOutPath
from engine.dna.CSRIndex import CSRHotIndex, buildCsrIndex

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
    CanonicalInstrumentSpec(15, "timpani", "percussion", 3, 1500, False, 40, 60),
    CanonicalInstrumentSpec(16, "harp", "keyboard", 4, 2000, False, 24, 103),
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
    (("unpitched_percussion", "unpitched", "drum_kit", "drum kit", "snare", "bass_drum", "bass drum", "cymbal", "tam-tam", "triangle", "tambourine"), 18),
    (("pitched_percussion", "celesta", "glockenspiel", "xylophone", "marimba", "vibraphone", "tubular_bells", "chimes"), 17),
    (("timpani", "pauken", "kettledrum"), 15),
    (("harp", "harfe", "arpa"), 16),
    (("contrabassoon", "bassoon", "fagott"), 9),
    (("contrabass", "double_bass", "double bass", "kontrabass", "string_bass"), 5),
    (("violoncello", "cello"), 4),
    (("viola", "bratsche"), 3),
    (("violin", "violino", "geige"), 2),
    (("piccolo", "flute", "flauto", "flote", "flöte"), 6),
    (("english_horn", "english horn", "cor_anglais", "cor anglais", "oboe"), 7),
    (("bass_clarinet", "clarinet", "klarinette"), 8),
    (("saxophone", "sax", "alto_sax", "tenor_sax", "soprano_sax", "baritone_sax"), 10),
    (("french_horn", "french horn", "waldhorn", "corno", "horn"), 11),
    (("trumpet", "cornet", "tromba", "trompete"), 12),
    (("trombone", "posaune"), 13),
    (("tuba", "euphonium"), 14),
    (("piano", "klavier", "harpsichord", "organ", "keyboard"), 1),
    (("percussion", "drums"), 18),
)


def _resolveFromGmProgram(midiProgram: int) -> int:
    """Map 1-based GM program [1..128] to canonical uint8 instrument ID (0 if unmapped)."""
    p = int(midiProgram)
    if 1 <= p <= 8 or 17 <= p <= 24:
        return 1
    if 9 <= p <= 16:
        return 17
    if 65 <= p <= 68:
        return 10
    if 73 <= p <= 80:
        return 6
    direct = {41: 2, 42: 3, 43: 4, 44: 5, 47: 16, 48: 15, 57: 12, 58: 13, 59: 14, 61: 11, 69: 7, 70: 7, 71: 9, 72: 8}
    return direct.get(p, 0)


def resolveCanonicalInstrumentId(
    nameOrId: str = "",
    midiProgram: int | None = None,
    isDrumChannel: bool = False,
) -> int:
    """Resolve instrument name/id or 1-based GM program to canonical uint8 ID in [1..18] (0 if unknown)."""
    if isDrumChannel:
        return 18
    clean = nameOrId.strip().lower()
    if clean in INSTRUMENT_ID_BY_NAME:
        return INSTRUMENT_ID_BY_NAME[clean]
    if clean:
        for keywords, instId in _ALIAS_KEYWORDS:
            if any(kw in clean for kw in keywords):
                return instId
    return _resolveFromGmProgram(midiProgram) if midiProgram is not None else 0


def applyInstrumentFeatureMask(vec48: np.ndarray, instId: int) -> np.ndarray:
    """Apply rhythmic-only mask for unpitched_percussion (instId=18); identity for pitched instruments [1..17]."""
    arr = np.asarray(vec48, dtype=np.float32)
    if arr.shape[-1] != 48:
        raise ValueError(f"Expected 48D footprint vector, got shape {arr.shape}")
    return arr * UNPITCHED_RHYTHMIC_MASK_48 if int(instId) == 18 else arr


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
    """Shrink sparse instrument partition similarity toward family similarity when N_inst < 400."""
    if int(instPartitionCount) >= int(shrinkThreshold):
        return instSim
    alpha = empiricalBayesAlpha(instPartitionCount, priorStrength=priorStrength)
    return alpha * instSim + (1.0 - alpha) * familySim


def isTierAGlobalPd(deathYear: int | None, pubYear: int | None, isCc0: bool = False) -> bool:
    """Strict Tier-A Global Public Domain gate: CC0 OR (composer d. <= 1955 AND first pub <= 1930)."""
    if isCc0:
        return True
    if deathYear is None or pubYear is None:
        return False
    return int(deathYear) <= TIER_A_MAX_DEATH_YEAR and int(pubYear) <= TIER_A_MAX_PUB_YEAR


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
        """Query 3pp.v2 with unpitched mask + Empirical-Bayes family shrinkage alpha=N/(N+250)."""
        qMasked = applyInstrumentFeatureMask(qRaw48, instId)
        idx = self.csrIndex
        nQ, nS = qMasked.shape[0], idx.nStyles
        if nQ == 0 or nS == 0 or idx.nNodes == 0:
            return np.zeros((nQ, nS), dtype=np.float64)
        famIdx = INSTRUMENT_BY_ID[instId].familyIdx if instId in INSTRUMENT_BY_ID else -1
        famPool = np.flatnonzero(idx.instFamily == famIdx).astype(np.int32)
        instPool = np.flatnonzero(self.instIds == instId).astype(np.int32)
        famScores = _scorePoolPerIdiom(idx, qMasked, famPool, basisMask, similarityTau, topK)
        nInst = int(instPool.size)
        if nInst == 0:
            return famScores
        instScores = _scorePoolPerIdiom(idx, qMasked, instPool, basisMask, similarityTau, topK)
        return np.asarray(shrinkToFamilySimilarity(instScores, famScores, nInst), dtype=np.float64)


def _scorePoolPerIdiom(
    idx: CSRHotIndex,
    qRaw48: np.ndarray,
    poolIdx: np.ndarray,
    basisMask: int,
    similarityTau: float,
    topK: int | None,
) -> np.ndarray:
    nQ, nS = qRaw48.shape[0], idx.nStyles
    out = np.zeros((nQ, nS), dtype=np.float64)
    if poolIdx.size == 0:
        return out
    dists = idx._computeMaskedDistMatrix(qRaw48, basisMask, poolIdx)
    invDen = -0.5 / (max(1e-4, float(similarityTau)) ** 2)
    styles = idx.styleIdx[poolIdx]
    kEff = min(poolIdx.size, int(topK)) if (topK is not None and topK > 0) else poolIdx.size
    cols = np.argpartition(dists, kEff - 1, axis=1)[:, :kEff] if kEff < poolIdx.size else np.broadcast_to(np.arange(poolIdx.size)[None, :], (nQ, poolIdx.size))
    sims = np.exp((np.take_along_axis(dists, cols, axis=1).astype(np.float64) ** 2) * invDen)
    stSel = styles[cols]
    for b in range(nQ):
        np.add.at(out[b], stSel[b], sims[b])
    return out / max(1.0, float(kEff))


def _selectDiverseCap(vecs48: np.ndarray, indices: np.ndarray, cap: int) -> np.ndarray:
    """Deterministic greedy farthest-point prototype subsampling capped at <= cap."""
    n = indices.size
    if n <= cap:
        return indices
    sub = vecs48[indices].astype(np.float32, copy=False)
    centroid = np.mean(sub, axis=0)
    first = int(np.argmin(np.sum((sub - centroid) ** 2, axis=1)))
    chosen = np.empty(cap, dtype=np.int32)
    chosen[0] = first
    minSq = np.sum((sub - sub[first]) ** 2, axis=1)
    for k in range(1, cap):
        nxt = int(np.argmax(minSq))
        chosen[k] = nxt
        dSq = np.sum((sub - sub[nxt]) ** 2, axis=1)
        np.minimum(minSq, dSq, out=minSq)
    return np.sort(indices[chosen])


def auditCoverageFloor(records: Sequence[ProvenanceRecord]) -> dict[int, tuple[int, int, bool]]:
    """Audit K>=5 pioneer composers across >=4 eras as a MINIMUM FLOOR (never a hard cap)."""
    compByInst: dict[int, set[str]] = {}
    eraByInst: dict[int, set[str]] = {}
    for rec in records:
        if rec.instId in INSTRUMENT_BY_ID:
            compByInst.setdefault(rec.instId, set()).add(rec.composer.strip().lower())
            eraByInst.setdefault(rec.instId, set()).add(rec.era.strip().lower())
    out: dict[int, tuple[int, int, bool]] = {}
    for instId in sorted(compByInst):
        nC, nE = len(compByInst[instId]), len(eraByInst[instId])
        out[instId] = (nC, nE, nC >= MIN_PIONEER_COMPOSERS_FLOOR and nE >= MIN_PIONEER_ERAS_FLOOR)
    return out


def _filterEligibleRows(records: Sequence[ProvenanceRecord]) -> tuple[list[int], int, int]:
    kept: list[int] = []
    rejHold, rejPd = 0, 0
    for i, rec in enumerate(records):
        if isHeldOutPath(rec.pieceId) or isHeldOutPath(rec.sourcePath):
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
    effCap = max(1, min(MAX_PER_COMPOSER_CAP, int(perComposerCap)))
    byInstComp: dict[tuple[int, str], list[int]] = {}
    for i in eligible:
        rec = records[i]
        byInstComp.setdefault((rec.instId, rec.composer.strip().lower()), []).append(i)
    byInst: dict[int, list[int]] = {}
    for (instId, _comp), idxs in sorted(byInstComp.items()):
        sel = _selectDiverseCap(rawVec48, np.array(idxs, dtype=np.int32), effCap)
        byInst.setdefault(instId, []).extend(sel.tolist())
    finalIdxs: list[int] = []
    for instId, idxs in sorted(byInst.items()):
        budget = INSTRUMENT_BY_ID[instId].prototypeBudget
        sel = _selectDiverseCap(rawVec48, np.array(idxs, dtype=np.int32), budget)
        finalIdxs.extend(sel.tolist())
    return np.array(sorted(finalIdxs), dtype=np.int32)


def _extractRecordMetaArrays(
    keptRecs: Sequence[ProvenanceRecord],
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    styleNames = sorted({r.styleLabel for r in keptRecs})
    styleToIdx = {s: i for i, s in enumerate(styleNames)}
    eraByStyle = {r.styleLabel: r.era for r in keptRecs}
    eraNames = [eraByStyle[s] for s in styleNames]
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
    if rawVec48.ndim != 2 or rawVec48.shape[1] != 48 or rawVec48.shape[0] != len(records):
        raise ValueError(f"Expected rawVec48 shape [N, 48] matching {len(records)} records, got {rawVec48.shape}")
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
