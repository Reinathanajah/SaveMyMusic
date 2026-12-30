from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence
import zipfile

import numpy as np

from engine.conductor.ChordClusterSSOT import clusterNotesByOnset
from engine.Schema import NoteEvent

DEFAULT_DNA_HEADS_MODEL_PATH: Path = Path(__file__).resolve().parents[2] / "data" / "models" / "dna_domain3_v2.npz"
DNA_H1_IN_DIM: int = 75
DNA_H1_OUT_DIM: int = 64
DNA_H1_NUM_SHELVES: int = 18
DNA_H4_IN_DIM: int = 24
DNA_H4_OUT_DIM: int = 32
DNA_H3_NODE_DIM: int = 16
DNA_H3_Z_DIM: int = DNA_H1_OUT_DIM + DNA_H4_OUT_DIM
DNA_H3_LIPSCHITZ_CAP: float = 0.75
_IC_BUCKET: dict[int, int] = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 3}
_REQUIRED_NPZ_KEYS: tuple[str, ...] = (
    "h1_w1", "h1_b1", "h1_ln1_w", "h1_ln1_b", "h1_w2", "h1_b2", "h1_ln2_w", "h1_ln2_b",
    "h1_w3", "h1_b3", "h1_shelf_w", "h1_shelf_b",
    "h3_wq", "h3_wk", "h3_wv", "h3_bv", "h3_wmid", "h3_bmid", "h3_wout", "h3_bout",
    "h4_w1", "h4_b1", "h4_w2", "h4_b2", "h4_w3", "h4_b3",
)


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * (x * x * x))))


def _layerNorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + np.float32(eps))) * weight + bias


def _l2NormalizeRows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(norms > eps, x / np.maximum(norms, eps), 0.0).astype(np.float32)


def _spectralNorm2(mat: np.ndarray) -> float:
    if mat.size == 0:
        return 0.0
    svals = np.linalg.svd(mat.astype(np.float64, copy=False), compute_uv=False)
    return float(svals[0]) if svals.size > 0 else 0.0


def _clusterBarOnsetsSimple(notes: Sequence[NoteEvent], gapSec: float = 0.032, localSpb: float | None = None) -> list[list[NoteEvent]]:
    ordered = sorted(notes, key=lambda n: (n.onsetSec, n.midiPitch))
    return clusterNotesByOnset(ordered, gapSec, onsetKey=lambda n: float(n.onsetSec), localSpb=localSpb)


def _fillMelodicStepContour(out: np.ndarray, clusters: list[list[NoteEvent]]) -> None:
    if len(clusters) < 2:
        return
    topP = np.array([max(n.midiPitch for n in cl) for cl in clusters], dtype=np.int32)
    diffs = np.diff(topP)
    inv = 1.0 / float(diffs.size)
    out[:13] = np.bincount(np.clip(diffs + 6, 0, 12), minlength=13).astype(np.float32) * inv
    out[17] = float(np.count_nonzero(diffs > 0)) * inv
    out[18] = float(np.count_nonzero(diffs < 0)) * inv
    nz = diffs[diffs != 0]
    out[19] = float(np.mean((nz[:-1] * nz[1:]) < 0)) if nz.size >= 2 else 0.0


def _fillChordIntervalClasses(out: np.ndarray, clusters: list[list[NoteEvent]]) -> int:
    icCounts = np.zeros(4, dtype=np.float32)
    polyClusters = 0
    for cl in clusters:
        if len(cl) < 2:
            continue
        polyClusters += 1
        ps = sorted({int(n.midiPitch) for n in cl})
        for a, pa in enumerate(ps):
            for pb in ps[a + 1 :]:
                bIdx = _IC_BUCKET.get(min((pb - pa) % 12, 12 - ((pb - pa) % 12)))
                if bIdx is not None:
                    icCounts[bIdx] += 1.0
    tot = float(np.sum(icCounts))
    if tot > 0.0:
        out[13:17] = icCounts / tot
    return polyClusters


def _fillRhythmTexture(
    out: np.ndarray, clusters: list[list[NoteEvent]], nNotes: int, polyClusters: int,
    barStart: float, barEnd: float, beatsInBar: float = 4.0,
) -> None:
    barDur = max(0.10, float(barEnd) - float(barStart))
    bScale = max(1.0, float(beatsInBar))
    clTimes = np.array([float(cl[0].onsetSec) for cl in clusters], dtype=np.float64)
    relPos = np.clip((clTimes - float(barStart)) / barDur, 0.0, 0.9999)
    nCl = float(max(1, len(clusters)))
    out[20] = float(min(1.0, float(nNotes) / 24.0))
    out[21] = float(polyClusters) / nCl
    out[22] = float(np.sum(np.abs(relPos * bScale - np.round(relPos * bScale)) > 0.18)) / nCl
    if len(clusters) >= 3:
        iois = np.diff(clTimes)
        med = float(np.median(iois))
        cv = float(np.std(iois) / max(1e-4, med)) if med > 1e-4 else 1.0
        out[23] = float(np.clip(1.0 / (1.0 + cv), 0.0, 1.0))
    else:
        out[23] = 0.5


def extractTranspositionInvariantContour24(
    barNotes: Sequence[NoteEvent], barStartSec: float, barEndSec: float, beatsInBar: float = 4.0,
) -> np.ndarray:
    """Extract 24D strictly pitch-interval-invariant motif contour vector (exact under p -> p + dp)."""
    out = np.zeros(DNA_H4_IN_DIM, dtype=np.float32)
    if not barNotes:
        return out
    localSpb = max(0.10, (float(barEndSec) - float(barStartSec)) / max(1.0, float(beatsInBar)))
    clusters = _clusterBarOnsetsSimple(barNotes, localSpb=localSpb)
    _fillMelodicStepContour(out, clusters)
    polyClusters = _fillChordIntervalClasses(out, clusters)
    _fillRhythmTexture(out, clusters, len(barNotes), polyClusters, barStartSec, barEndSec, beatsInBar=beatsInBar)
    return out


def _orthogonalProjection(inDim: int, outDim: int, seed: int) -> np.ndarray:
    mat = np.random.default_rng(seed).standard_normal((inDim, outDim)).astype(np.float64)
    q, _ = np.linalg.qr(mat if inDim >= outDim else mat.T)
    return (q[:, :outDim] if inDim >= outDim else q[:inDim, :]).astype(np.float32)


def _symmetricNormalizedAttention(affinity: np.ndarray, embZ: np.ndarray, wq: np.ndarray | None, wk: np.ndarray | None) -> np.ndarray:
    m = int(affinity.shape[0])
    if m == 0:
        return np.zeros((0, 0), dtype=np.float32)
    aff = np.maximum(np.asarray(affinity, dtype=np.float32), 0.0)
    if wq is not None and wk is not None:
        q, k = embZ @ wq, embZ @ wk
        scores = np.clip((q @ k.T) * np.float32(1.0 / math.sqrt(float(max(1, q.shape[1])))), -12.0, 12.0)
        active = aff > 1e-4
        mask = active | np.eye(m, dtype=bool)
        logBias = np.where(active, np.log(np.maximum(aff, 1e-4)), np.float32(-2.0))
        logits = np.where(mask, scores + logBias, np.float32(-1e9))
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.where(mask, np.exp(np.clip(logits, -30.0, 0.0)), np.float32(0.0))
        pMat = np.where(np.sum(exps, axis=1, keepdims=True) > 1e-8, exps / np.maximum(np.sum(exps, axis=1, keepdims=True), 1e-8), np.eye(m, dtype=np.float32))
    else:
        base = aff + np.float32(0.15) * np.eye(m, dtype=np.float32)
        pMat = np.where(np.sum(base, axis=1, keepdims=True) > 1e-8, base / np.maximum(np.sum(base, axis=1, keepdims=True), 1e-8), np.eye(m, dtype=np.float32))
    sym = 0.5 * (pMat + pMat.T)
    deg = np.sum(sym, axis=1)
    invSqrt = np.where(deg > 1e-8, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0).astype(np.float32)
    return (invSqrt[:, None] * sym * invSqrt[None, :]).astype(np.float32)


@dataclass(frozen=True)
class NeuralDnaHeads:
    """Pure-NumPy runtime for Domain-3 DNA-H1 (Switchbar), DNA-H3 (Spectral-Normed GAT), and DNA-H4 (Motif)."""

    weights: dict[str, np.ndarray] | None
    isTrained: bool
    empiricalLipschitz: float
    fallbackH1Proj: np.ndarray
    fallbackH4Proj: np.ndarray

    def encodeSwitchbarH1(self, feats75: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(feats75, dtype=np.float32)
        x = x[None, :] if x.ndim == 1 else x
        if x.shape[1] != DNA_H1_IN_DIM or not np.all(np.isfinite(x)):
            raise ValueError(f"DNA-H1 invalid input shape/finiteness: {x.shape}")
        if self.weights is None:
            logits = np.zeros((x.shape[0], DNA_H1_NUM_SHELVES), dtype=np.float32)
            logits[:, 0] = 0.5
            return _l2NormalizeRows(x @ self.fallbackH1Proj), logits
        w = self.weights
        h1 = _gelu(_layerNorm(x @ w["h1_w1"] + w["h1_b1"], w["h1_ln1_w"], w["h1_ln1_b"]))
        h2 = _gelu(_layerNorm(h1 @ w["h1_w2"] + w["h1_b2"], w["h1_ln2_w"], w["h1_ln2_b"]))
        z = _l2NormalizeRows(h2 @ w["h1_w3"] + w["h1_b3"])
        return z, (z @ w["h1_shelf_w"] + w["h1_shelf_b"]).astype(np.float32)

    def encodeMotifH4(self, contour24: np.ndarray) -> np.ndarray:
        x = np.asarray(contour24, dtype=np.float32)
        x = x[None, :] if x.ndim == 1 else x
        if x.shape[1] != DNA_H4_IN_DIM or not np.all(np.isfinite(x)):
            raise ValueError(f"DNA-H4 invalid input shape/finiteness: {x.shape}")
        if self.weights is None:
            return _l2NormalizeRows(x @ self.fallbackH4Proj)
        w = self.weights
        h1 = _gelu(x @ w["h4_w1"] + w["h4_b1"])
        h2 = _gelu(h1 @ w["h4_w2"] + w["h4_b2"])
        return _l2NormalizeRows(h2 @ w["h4_w3"] + w["h4_b3"])

    def computeAttentionMatrix(self, affinity: np.ndarray, embZ: np.ndarray) -> np.ndarray:
        wq = self.weights["h3_wq"] if self.weights is not None else None
        wk = self.weights["h3_wk"] if self.weights is not None else None
        return _symmetricNormalizedAttention(affinity, np.asarray(embZ, dtype=np.float32), wq, wk)

    def propagateGatH3(self, nodeX: np.ndarray, affinity: np.ndarray, embZ: np.ndarray, precomputedP: np.ndarray | None = None) -> np.ndarray:
        x = np.asarray(nodeX, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != DNA_H3_NODE_DIM or not np.all(np.isfinite(x)):
            raise ValueError(f"DNA-H3 invalid nodeX shape/finiteness: {x.shape}")
        pMat = self.computeAttentionMatrix(affinity, embZ) if precomputedP is None else precomputedP
        if self.weights is None:
            return (np.float32(0.65) * np.tanh(pMat @ x)).astype(np.float32)
        w = self.weights
        v = pMat @ (x @ w["h3_wv"] + w["h3_bv"])
        return (np.tanh(v @ w["h3_wmid"] + w["h3_bmid"]) @ w["h3_wout"] + w["h3_bout"]).astype(np.float32)


def verifyEmpiricalLipschitzBound(heads: NeuralDnaHeads, affinity: np.ndarray, embZ: np.ndarray, *, nTrials: int = 24, seed: int = 42) -> float:
    """Empirically bound Lip_X(DNA-H3) over random perturbations against the fixed graph attention."""
    m = int(affinity.shape[0])
    if m == 0:
        return 0.0
    pMat, rng, maxRatio = heads.computeAttentionMatrix(affinity, embZ), np.random.default_rng(seed), 0.0
    for trial in range(max(4, int(nTrials))):
        base = np.zeros((m, DNA_H3_NODE_DIM), dtype=np.float32) if trial == 0 else rng.normal(0.0, 0.5, size=(m, DNA_H3_NODE_DIM)).astype(np.float32)
        delta = rng.normal(0.0, 1e-2 if trial < 6 else 0.25, size=(m, DNA_H3_NODE_DIM)).astype(np.float32)
        dNorm = float(np.linalg.norm(delta))
        if dNorm <= 1e-12:
            continue
        f0 = heads.propagateGatH3(base, affinity, embZ, precomputedP=pMat)
        f1 = heads.propagateGatH3(base + delta, affinity, embZ, precomputedP=pMat)
        maxRatio = max(maxRatio, float(np.linalg.norm(f1 - f0)) / dNorm)
    return round(float(maxRatio), 6)


def _buildFallbackHeads() -> NeuralDnaHeads:
    return NeuralDnaHeads(
        weights=None, isTrained=False, empiricalLipschitz=0.65,
        fallbackH1Proj=_orthogonalProjection(DNA_H1_IN_DIM, DNA_H1_OUT_DIM, 20260401),
        fallbackH4Proj=_orthogonalProjection(DNA_H4_IN_DIM, DNA_H4_OUT_DIM, 20260404),
    )


def _validateTrainedWeights(loaded: dict[str, np.ndarray]) -> float:
    missing = [k for k in _REQUIRED_NPZ_KEYS if k not in loaded]
    if missing:
        raise ValueError(f"DNA Domain-3 model archive missing keys: {missing[:6]}")
    if any(loaded[k].ndim == 0 or not np.all(np.isfinite(loaded[k])) for k in _REQUIRED_NPZ_KEYS):
        raise ValueError("DNA Domain-3 weight array is empty or non-finite")
    lipBound = _spectralNorm2(loaded["h3_wv"]) * _spectralNorm2(loaded["h3_wmid"]) * _spectralNorm2(loaded["h3_wout"])
    if not math.isfinite(lipBound) or lipBound > DNA_H3_LIPSCHITZ_CAP + 1e-4:
        raise ValueError(f"DNA-H3 spectral norm bound {lipBound:.4f} exceeds cap {DNA_H3_LIPSCHITZ_CAP}")
    return round(float(lipBound), 6)


def loadNeuralDnaHeads(modelPath: Path | str | None = DEFAULT_DNA_HEADS_MODEL_PATH) -> NeuralDnaHeads:
    """Load pure-NumPy Domain-3 DNA heads from `.npz` (fallback when default absent; fail-loud on corrupt file)."""
    if modelPath is None:
        return _buildFallbackHeads()
    path = Path(modelPath)
    if not path.is_file():
        if path.resolve() == DEFAULT_DNA_HEADS_MODEL_PATH.resolve():
            return _buildFallbackHeads()
        raise FileNotFoundError(f"Explicit DNA Domain-3 model not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as arc:
            loaded = {k: np.asarray(arc[k], dtype=np.float32) for k in arc.files}
    except (OSError, ValueError, zipfile.BadZipFile, EOFError) as exc:
        raise ValueError(f"Failed to load DNA Domain-3 archive '{path}': {exc}") from exc
    return NeuralDnaHeads(
        weights=loaded, isTrained=True, empiricalLipschitz=_validateTrainedWeights(loaded),
        fallbackH1Proj=_orthogonalProjection(DNA_H1_IN_DIM, DNA_H1_OUT_DIM, 20260401),
        fallbackH4Proj=_orthogonalProjection(DNA_H4_IN_DIM, DNA_H4_OUT_DIM, 20260404),
    )
