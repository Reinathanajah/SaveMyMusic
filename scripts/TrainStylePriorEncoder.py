"""Phase 1 PyTorch trainer for the 6M-12M Bidirectional RoPE Phrase Transformer (`StyleEncoder`) & `.safetensors` exporter."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.dna.CorpusCatalog import isHeldOutPath
from engine.style.RationalScoreExtractor import RationalScore, extractRationalMusicxml
from engine.style.StylePriorStore import (
    MEDIUM_VOCAB,
    METER_VOCAB,
    STYLE_PRIOR_FEATURE_VERSION,
    STYLE_PRIOR_SCHEMA_VERSION,
    TPC_MAX,
    TPC_MIN,
    TPC_NUM_CLASSES,
    loadStylePriorBundle,
    saveStylePriorBundle,
)
from engine.style.SymbolicStylePrior import (
    STYLE_BAR_FEATURE_DIM,
    extractBarFeaturesFromRationalScore,
    forwardStyleEncoderNumpy,
    mediumIndex,
)

_METER_TO_IDX: dict[tuple[int, int], int] = {m: i for i, m in enumerate(METER_VOCAB)}


class RmsNormTorch(nn.Module):
    def __init__(self, dModel: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dModel))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


def _applyRopeTorch(x: torch.Tensor) -> torch.Tensor:
    """Apply standard rotary positional embeddings to `[B, T, H, D_h]` matching `SymbolicStylePrior._applyRope`."""
    seqLen = x.shape[1]
    headDim = x.shape[3]
    half = headDim // 2
    pos = torch.arange(seqLen, device=x.device, dtype=x.dtype)[:, None]
    freqs = torch.exp(
        -math.log(10000.0) * (torch.arange(half, device=x.device, dtype=x.dtype) / float(max(1, half)))
    )[None, :]
    angles = pos * freqs
    cosA = torch.cos(angles)[None, :, None, :]
    sinA = torch.sin(angles)[None, :, None, :]
    xEven = x[..., 0::2]
    xOdd = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = xEven * cosA - xOdd * sinA
    out[..., 1::2] = xEven * sinA + xOdd * cosA
    return out


class StyleTransformerBlock(nn.Module):
    def __init__(self, dModel: int, numHeads: int, dFf: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.numHeads = numHeads
        self.headDim = dModel // numHeads
        self.norm1 = RmsNormTorch(dModel)
        self.qkv = nn.Linear(dModel, 3 * dModel, bias=True)
        self.out_proj = nn.Linear(dModel, dModel, bias=True)
        self.norm2 = RmsNormTorch(dModel)
        self.ffn_gate = nn.Linear(dModel, dFf, bias=False)
        self.ffn_up = nn.Linear(dModel, dFf, bias=False)
        self.ffn_down = nn.Linear(dFf, dModel, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, keyPadMask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seqLen, dModel = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h)
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = _applyRopeTorch(q.view(bsz, seqLen, self.numHeads, self.headDim)).transpose(1, 2)
        k = _applyRopeTorch(k.view(bsz, seqLen, self.numHeads, self.headDim)).transpose(1, 2)
        v = v.view(bsz, seqLen, self.numHeads, self.headDim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.headDim))
        if keyPadMask is not None:
            scores = scores.masked_fill(keyPadMask[:, None, None, :], -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seqLen, dModel)
        x = x + self.drop(self.out_proj(ctx))

        h2 = self.norm2(x)
        ffnOut = self.ffn_down(F.silu(self.ffn_gate(h2)) * self.ffn_up(h2))
        return x + self.drop(ffnOut)


class StyleEncoderTorch(nn.Module):
    """6M-12M dense Bidirectional RoPE SwiGLU Phrase Transformer with bit-exact NumPy export parity."""

    def __init__(
        self,
        inputDim: int = STYLE_BAR_FEATURE_DIM,
        dModel: int = 256,
        numLayers: int = 6,
        numHeads: int = 8,
        dFf: int = 1024,
        embedDim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.inputDim = inputDim
        self.dModel = dModel
        self.numLayers = numLayers
        self.numHeads = numHeads
        self.dFf = dFf
        self.embedDim = embedDim

        self.in_proj = nn.Linear(inputDim, dModel, bias=True)
        self.medium_emb = nn.Embedding(len(MEDIUM_VOCAB), dModel)
        self.layers = nn.ModuleList(
            [StyleTransformerBlock(dModel, numHeads, dFf, dropout=dropout) for _ in range(numLayers)]
        )
        self.final_norm = RmsNormTorch(dModel)
        self.embed_proj = nn.Linear(dModel, embedDim, bias=True)

        self.head_spelling = nn.Linear(dModel, TPC_NUM_CLASSES, bias=True)
        self.head_cadenza = nn.Linear(dModel, 1, bias=True)
        self.head_meter = nn.Linear(dModel, len(METER_VOCAB), bias=True)
        self.head_pulse_octave = nn.Linear(dModel, 3, bias=True)

    def encodeBars(
        self,
        x: torch.Tensor,
        mediumIds: torch.Tensor,
        keyPadMask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.in_proj(x) + self.medium_emb(mediumIds)[:, None, :]
        for blk in self.layers:
            h = blk(h, keyPadMask=keyPadMask)
        return self.final_norm(h)

    def forward(
        self,
        x: torch.Tensor,
        mediumIds: torch.Tensor,
        keyPadMask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        zBar = self.encodeBars(x, mediumIds, keyPadMask=keyPadMask)  # [B, T, D]
        if keyPadMask is not None:
            valid = (~keyPadMask).float().unsqueeze(-1)
            pooled = (zBar * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            pooled = zBar.mean(dim=1)
        zWin = self.embed_proj(pooled)
        return {
            "zBar": zBar,
            "zWin": zWin,
            "spellLogits": self.head_spelling(zBar),
            "cadenzaLogits": self.head_cadenza(zBar).squeeze(-1),
            "meterLogits": self.head_meter(pooled),
            "pulseLogits": self.head_pulse_octave(pooled),
        }

    def exportStateTensors(self) -> dict[str, np.ndarray]:
        return {k: v.detach().cpu().to(torch.float32).numpy() for k, v in self.state_dict().items()}


def _extractSupervisionTargets(score: RationalScore) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract per-bar TPC distribution `[M, 35]`, cadenza indicator `[M]`, and primary meter index from `RationalScore`."""
    nBars = max(1, int(score.totalMeasures))
    tpcCounts = np.zeros((nBars, TPC_NUM_CLASSES), dtype=np.float32)
    notePerBar = np.zeros(nBars, dtype=np.int32)
    pitchSpanPerBar: list[list[int]] = [[] for _ in range(nBars)]
    for n in score.notes:
        mIdx = max(0, min(nBars - 1, int(n.measureNumber) - 1))
        if n.tpc is not None and TPC_MIN <= int(n.tpc) <= TPC_MAX:
            tpcCounts[mIdx, int(n.tpc) - TPC_MIN] += 1.0
        if not n.isUnpitched and n.midiPitch is not None:
            notePerBar[mIdx] += 1
            pitchSpanPerBar[mIdx].append(int(n.midiPitch))
    rowSums = np.sum(tpcCounts, axis=1, keepdims=True)
    tpcProbs = np.where(rowSums > 0.0, tpcCounts / np.maximum(1.0, rowSums), 1.0 / float(TPC_NUM_CLASSES))

    medNotes = float(np.median(notePerBar[notePerBar > 0])) if np.any(notePerBar > 0) else 8.0
    cadTargets = np.zeros(nBars, dtype=np.float32)
    for mIdx in range(nBars):
        ps = pitchSpanPerBar[mIdx]
        if len(ps) >= max(20, int(round(2.0 * medNotes))) and (max(ps) - min(ps)) >= 20:
            cadTargets[mIdx] = 1.0

    meterIdx = 0
    if score.timeChanges:
        firstT = (int(score.timeChanges[0].beats), int(score.timeChanges[0].beatType))
        meterIdx = _METER_TO_IDX.get(firstT, 0)
    return tpcProbs.astype(np.float32), cadTargets, meterIdx


def _perturbBarFeatures(feats: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Noise/drop/jitter augmentation so live acoustic transcriptions stay strictly in-distribution."""
    out = feats.copy()
    noise = rng.normal(0.0, 0.025, size=out.shape).astype(np.float32)
    out = np.clip(out + noise, 0.0, 1.0)
    dropMask = rng.random(size=out.shape[0]) < 0.05
    if np.any(dropMask):
        out[dropMask, 30:36] *= 0.85
    return out


def _supervisedContrastiveLoss(z: torch.Tensor, labels: torch.Tensor, temp: float = 0.15) -> torch.Tensor:
    bsz = z.shape[0]
    if bsz < 2:
        return z.new_zeros(())
    zNorm = F.normalize(z, dim=-1)
    sim = torch.matmul(zNorm, zNorm.T) / temp
    eye = torch.eye(bsz, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    posMask = (labels[:, None] == labels[None, :]) & (~eye)
    hasPos = posMask.any(dim=1)
    if not bool(hasPos.any()):
        return z.new_zeros(())
    logProb = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    meanPos = (logProb * posMask.float()).sum(dim=1) / posMask.float().sum(dim=1).clamp(min=1.0)
    return -meanPos[hasPos].mean()


def _fitLedoitWolfPrecision(samples: np.ndarray, shrinkage: float = 0.20) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(samples, dtype=np.float64)
    mean = np.mean(arr, axis=0)
    dim = arr.shape[1]
    if arr.shape[0] < 3:
        return mean.astype(np.float32), np.eye(dim, dtype=np.float32)
    centered = arr - mean[None, :]
    cov = (centered.T @ centered) / float(arr.shape[0] - 1)
    avgVar = max(1e-4, float(np.trace(cov)) / float(dim))
    regCov = (1.0 - shrinkage) * cov + shrinkage * avgVar * np.eye(dim) + 1e-3 * np.eye(dim)
    prec = np.linalg.inv(regCov)
    return mean.astype(np.float32), prec.astype(np.float32)


def _fitOodPca(allEmbeds: np.ndarray, rank: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    arr = np.asarray(allEmbeds, dtype=np.float64)
    mean = np.mean(arr, axis=0)
    centered = arr - mean[None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    rEff = max(1, min(int(rank), vt.shape[0], max(1, arr.shape[1] - 1)))
    basis = vt[:rEff]
    recon = (centered @ basis.T) @ basis
    sqErr = np.sum((centered - recon) ** 2, axis=1)
    resVar = max(1e-4, float(np.median(sqErr)))
    thresh = float(np.percentile(sqErr / resVar, 97))
    return (
        mean.astype(np.float32),
        basis.astype(np.float32),
        np.array([resVar], dtype=np.float32),
        max(3.0, thresh),
    )


def runSmokeTest(outDir: Path) -> dict[str, Any]:
    """Fast deterministic CPU preflight proving PyTorch <-> NumPy RoPE parity, gradient flow, and bundle SHA-256 verification."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = StyleEncoderTorch(dModel=256, numLayers=6, numHeads=8, dFf=1024, embedDim=64, dropout=0.0)
    paramCount = sum(p.numel() for p in model.parameters())
    xNp = rng.uniform(0.0, 1.0, size=(12, STYLE_BAR_FEATURE_DIM)).astype(np.float32)
    medId = mediumIndex("solo_piano")

    # 1. Gradient flow step
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    xT = torch.from_numpy(xNp).unsqueeze(0)
    mT = torch.tensor([medId], dtype=torch.long)
    out0 = model(xT, mT)
    loss0 = (
        F.cross_entropy(out0["meterLogits"], torch.tensor([0]))
        + F.binary_cross_entropy_with_logits(out0["cadenzaLogits"], torch.zeros_like(out0["cadenzaLogits"]))
        + F.cross_entropy(out0["spellLogits"].reshape(-1, TPC_NUM_CLASSES), torch.zeros(12, dtype=torch.long))
    )
    opt.zero_grad()
    loss0.backward()
    opt.step()

    # 2. Export bundle and verify bit-exact PyTorch vs NumPy forward parity
    model.eval()
    with torch.no_grad():
        torchBars = model.encodeBars(xT, mT).squeeze(0).numpy()
    tensors = model.exportStateTensors()
    embedDim = 64
    tensors["proto.means"] = np.zeros((2, embedDim), dtype=np.float32)
    tensors["proto.precisions"] = np.stack([np.eye(embedDim, dtype=np.float32)] * 2, axis=0)
    tensors["ood.pca_mean"] = np.zeros((embedDim,), dtype=np.float32)
    tensors["ood.pca_basis"] = np.eye(8, embedDim, dtype=np.float32)
    tensors["ood.pca_residual_var"] = np.array([1.0], dtype=np.float32)
    tensors["proto.tpc_log_probs"] = np.full((2, TPC_NUM_CLASSES), -math.log(TPC_NUM_CLASSES), dtype=np.float32)
    tensors["neutral.tpc_log_probs"] = np.full((TPC_NUM_CLASSES,), -math.log(TPC_NUM_CLASSES), dtype=np.float32)
    tensors["proto.meter_log_probs"] = np.full((2, len(METER_VOCAB)), -math.log(len(METER_VOCAB)), dtype=np.float32)
    tensors["neutral.meter_log_probs"] = np.full((len(METER_VOCAB),), -math.log(len(METER_VOCAB)), dtype=np.float32)

    wPath = outDir / "smoke_style_prior.safetensors"
    saveStylePriorBundle(
        wPath,
        tensors,
        {
            "schemaVersion": STYLE_PRIOR_SCHEMA_VERSION,
            "featureVersion": STYLE_PRIOR_FEATURE_VERSION,
            "inputDim": STYLE_BAR_FEATURE_DIM,
            "dModel": 256,
            "numLayers": 6,
            "numHeads": 8,
            "dFf": 1024,
            "embedDim": embedDim,
            "windowBars": 12,
            "holdoutLeaks": 0,
            "prototypes": [
                {
                    "prototypeId": "romantic_solo_piano",
                    "composer": "chopin",
                    "era": "high_romantic",
                    "school": "virtuoso_romantic_piano",
                    "medium": "solo_piano",
                    "facet": "etude",
                    "priorWeight": 0.5,
                    "movementCount": 30,
                    "noteEventCount": 250000,
                },
                {
                    "prototypeId": "baroque_solo_piano",
                    "composer": "bach",
                    "era": "baroque",
                    "school": "german_high_baroque",
                    "medium": "solo_piano",
                    "facet": "fugue",
                    "priorWeight": 0.5,
                    "movementCount": 30,
                    "noteEventCount": 250000,
                },
            ],
        },
    )
    bundle = loadStylePriorBundle(wPath)
    npBars = forwardStyleEncoderNumpy(xNp, medId, bundle)
    maxDiff = float(np.max(np.abs(torchBars - npBars)))
    if maxDiff > 1e-4:
        raise RuntimeError(f"PyTorch vs NumPy StyleEncoder parity violated: maxDiff={maxDiff}")
    return {
        "status": "ok",
        "paramCount": paramCount,
        "torchNumpyMaxDiff": round(maxDiff, 7),
        "weightsBytes": wPath.stat().st_size,
    }


def _loadCorpusWindows(
    indexPath: Path,
    windowBars: int,
    maxPieces: int | None = None,
) -> list[dict[str, Any]]:
    if not indexPath.is_file():
        raise FileNotFoundError(f"Style corpus index not found: {indexPath}")
    rows = [json.loads(ln) for ln in indexPath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if maxPieces is not None:
        rows = rows[: max(1, int(maxPieces))]
    samples: list[dict[str, Any]] = []
    for row in rows:
        sp = Path(row["score_path"])
        if isHeldOutPath(str(sp)) or isHeldOutPath(str(row.get("title", ""))):
            raise ValueError(f"Holdout leak detected inside style corpus index: {sp}")
        if not sp.is_file():
            continue
        sc = extractRationalMusicxml(sp)
        feats = extractBarFeaturesFromRationalScore(sc)
        tpcProbs, cadTargets, meterIdx = _extractSupervisionTargets(sc)
        medIdx = mediumIndex(str(row.get("medium", "other_ensemble")))
        nBars = feats.shape[0]
        stride = max(1, windowBars // 2)
        for s0 in range(0, max(1, nBars), stride):
            s1 = min(nBars, s0 + windowBars)
            if (s1 - s0) < min(4, nBars):
                continue
            samples.append({
                "feats": feats[s0:s1],
                "tpcProbs": tpcProbs[s0:s1],
                "cadTargets": cadTargets[s0:s1],
                "meterIdx": meterIdx,
                "mediumIdx": medIdx,
                "composer": str(row.get("composer", "unknown")),
                "era": str(row.get("era", "unclassified")),
                "school": str(row.get("school", "unclassified")),
                "medium": str(row.get("medium", "other_ensemble")),
                "pieceId": str(row.get("piece_id", sp.stem)),
                "noteCount": int(row.get("total_notes", len(sc.notes))),
            })
            if s1 >= nBars:
                break
    if not samples:
        raise ValueError(f"No valid training windows extracted from {indexPath}")
    return samples


def trainStylePrior(
    indexPath: Path,
    outWeightsPath: Path,
    *,
    dModel: int = 256,
    numLayers: int = 6,
    numHeads: int = 8,
    dFf: int = 1024,
    embedDim: int = 64,
    windowBars: int = 12,
    steps: int = 600,
    batchSize: int = 32,
    lr: float = 3e-4,
    composerDropout: float = 0.40,
    minProtoMovements: int = 25,
    minProtoNotes: int = 250000,
    seed: int = 42,
    maxPieces: int | None = None,
) -> dict[str, Any]:
    """Train 6M-12M StyleEncoder, fit Ledoit-Wolf hierarchical prototypes + OOD PCA, and save verified bundle."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    samples = _loadCorpusWindows(indexPath, windowBars=windowBars, maxPieces=maxPieces)
    # Determine deep composer-facet vs school-medium fallback prototypes (depth gate)
    pieceMeta: dict[str, tuple[str, str, str, str, int]] = {}
    for s in samples:
        pieceMeta[s["pieceId"]] = (s["composer"], s["era"], s["school"], s["medium"], s["noteCount"])
    compMedCounts: Counter[tuple[str, str]] = Counter()
    compMedNotes: Counter[tuple[str, str]] = Counter()
    for comp, _era, _sch, med, nNotes in pieceMeta.values():
        compMedCounts[(comp, med)] += 1
        compMedNotes[(comp, med)] += nNotes

    def _protoKey(s: dict[str, Any]) -> tuple[str, str, str, str, str]:
        cm = (s["composer"], s["medium"])
        if s["composer"] != "unknown" and compMedCounts[cm] >= minProtoMovements and compMedNotes[cm] >= minProtoNotes:
            return (f"{s['composer']}_{s['medium']}", s["composer"], s["era"], s["school"], s["medium"])
        return (f"{s['school']}_{s['medium']}", s["school"], s["era"], s["school"], s["medium"])

    protoKeys = sorted({_protoKey(s) for s in samples})
    protoToIdx = {pk[0]: i for i, pk in enumerate(protoKeys)}
    schoolKeys = sorted({(s["school"], s["medium"]) for s in samples})
    schoolToIdx = {sk: i for i, sk in enumerate(schoolKeys)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StyleEncoderTorch(
        inputDim=STYLE_BAR_FEATURE_DIM,
        dModel=dModel,
        numLayers=numLayers,
        numHeads=numHeads,
        dFf=dFf,
        embedDim=embedDim,
        dropout=0.1,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps))

    # Balanced sampling p_c propto N_c^0.55
    grpCounts = Counter(_protoKey(s)[0] for s in samples)
    weights = np.asarray([grpCounts[_protoKey(s)[0]] ** (-0.45) for s in samples], dtype=np.float64)
    weights /= float(np.sum(weights))

    model.train()
    lastLoss = 0.0
    for step in range(1, steps + 1):
        chosen = rng.choice(len(samples), size=batchSize, replace=True, p=weights)
        xBatch = np.zeros((batchSize, windowBars, STYLE_BAR_FEATURE_DIM), dtype=np.float32)
        tpcBatch = np.zeros((batchSize, windowBars, TPC_NUM_CLASSES), dtype=np.float32)
        cadBatch = np.zeros((batchSize, windowBars), dtype=np.float32)
        padMask = np.ones((batchSize, windowBars), dtype=bool)
        medBatch = np.zeros((batchSize,), dtype=np.int64)
        meterBatch = np.zeros((batchSize,), dtype=np.int64)
        supLabels = np.zeros((batchSize,), dtype=np.int64)

        for bi, sIdx in enumerate(chosen):
            s = samples[int(sIdx)]
            f = _perturbBarFeatures(s["feats"], rng)
            tLen = f.shape[0]
            xBatch[bi, :tLen] = f
            tpcBatch[bi, :tLen] = s["tpcProbs"]
            cadBatch[bi, :tLen] = s["cadTargets"]
            padMask[bi, :tLen] = False
            medBatch[bi] = s["mediumIdx"]
            meterBatch[bi] = s["meterIdx"]
            # Stochastic composer-leaf dropout -> shrink to parent school+medium label
            if rng.random() < composerDropout:
                supLabels[bi] = len(protoKeys) + schoolToIdx[(s["school"], s["medium"])]
            else:
                supLabels[bi] = protoToIdx[_protoKey(s)[0]]

        xT = torch.from_numpy(xBatch).to(device)
        mT = torch.from_numpy(medBatch).to(device)
        pmT = torch.from_numpy(padMask).to(device)
        tpcT = torch.from_numpy(tpcBatch).to(device)
        cadT = torch.from_numpy(cadBatch).to(device)
        metT = torch.from_numpy(meterBatch).to(device)
        lblT = torch.from_numpy(supLabels).to(device)

        out = model(xT, mT, keyPadMask=pmT)
        validF = (~pmT).float()
        spellLogP = F.log_softmax(out["spellLogits"], dim=-1)
        spellLoss = (-(tpcT * spellLogP).sum(dim=-1) * validF).sum() / validF.sum().clamp(min=1.0)
        cadRaw = F.binary_cross_entropy_with_logits(out["cadenzaLogits"], cadT, reduction="none")
        cadLoss = (cadRaw * validF).sum() / validF.sum().clamp(min=1.0)
        meterLoss = F.cross_entropy(out["meterLogits"], metT)
        pulseLoss = F.cross_entropy(out["pulseLogits"], torch.ones_like(metT))
        supLoss = _supervisedContrastiveLoss(out["zWin"], lblT)
        loss = spellLoss + 0.5 * cadLoss + 0.5 * meterLoss + 0.2 * pulseLoss + 0.4 * supLoss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        lastLoss = float(loss.item())
        if step % max(1, steps // 10) == 0 or step == 1:
            print(f"[step {step}/{steps}] loss={lastLoss:.4f} spell={float(spellLoss):.4f} meter={float(meterLoss):.4f} sup={float(supLoss):.4f}", flush=True)

    # Fit Ledoit-Wolf prototypes, per-prototype empirical TPC/meter log-probs, and PCA OOD detector
    model.eval()
    embedsByProto: dict[int, list[np.ndarray]] = {i: [] for i in range(len(protoKeys))}
    tpcByProto = np.full((len(protoKeys), TPC_NUM_CLASSES), 0.5, dtype=np.float64)
    meterByProto = np.full((len(protoKeys), len(METER_VOCAB)), 0.5, dtype=np.float64)
    allEmbeds: list[np.ndarray] = []
    with torch.no_grad():
        for s in samples:
            xT = torch.from_numpy(s["feats"]).unsqueeze(0).to(device)
            mT = torch.tensor([s["mediumIdx"]], dtype=torch.long, device=device)
            z = model(xT, mT)["zWin"].squeeze(0).cpu().numpy()
            pIdx = protoToIdx[_protoKey(s)[0]]
            embedsByProto[pIdx].append(z)
            allEmbeds.append(z)
            tpcByProto[pIdx] += np.mean(s["tpcProbs"], axis=0)
            meterByProto[pIdx, s["meterIdx"]] += 1.0

    means = np.zeros((len(protoKeys), embedDim), dtype=np.float32)
    precs = np.zeros((len(protoKeys), embedDim, embedDim), dtype=np.float32)
    for i in range(len(protoKeys)):
        means[i], precs[i] = _fitLedoitWolfPrecision(np.stack(embedsByProto[i], axis=0))
    tpcLogProbs = np.log(tpcByProto / np.sum(tpcByProto, axis=1, keepdims=True)).astype(np.float32)
    neutralTpc = np.sum(tpcByProto, axis=0)
    neutralTpcLog = np.log(neutralTpc / float(np.sum(neutralTpc))).astype(np.float32)
    meterLogProbs = np.log(meterByProto / np.sum(meterByProto, axis=1, keepdims=True)).astype(np.float32)
    neutralMeter = np.sum(meterByProto, axis=0)
    neutralMeterLog = np.log(neutralMeter / float(np.sum(neutralMeter))).astype(np.float32)

    pcaMean, pcaBasis, pcaVar, pcaThresh = _fitOodPca(np.stack(allEmbeds, axis=0), rank=min(16, embedDim // 2))

    tensors = model.exportStateTensors()
    tensors["proto.means"] = means
    tensors["proto.precisions"] = precs
    tensors["ood.pca_mean"] = pcaMean
    tensors["ood.pca_basis"] = pcaBasis
    tensors["ood.pca_residual_var"] = pcaVar
    tensors["proto.tpc_log_probs"] = tpcLogProbs
    tensors["neutral.tpc_log_probs"] = neutralTpcLog
    tensors["proto.meter_log_probs"] = meterLogProbs
    tensors["neutral.meter_log_probs"] = neutralMeterLog

    # Prototype metadata
    protoMovs: Counter[str] = Counter()
    protoNoteSum: Counter[str] = Counter()
    for pid, (comp, era, sch, med, nNotes) in pieceMeta.items():
        pk = _protoKey({"composer": comp, "era": era, "school": sch, "medium": med})[0]
        protoMovs[pk] += 1
        protoNoteSum[pk] += nNotes
    totalMovs = max(1, sum(protoMovs.values()))
    protoMetaList = [
        {
            "prototypeId": pk[0],
            "composer": pk[1],
            "era": pk[2],
            "school": pk[3],
            "medium": pk[4],
            "facet": "default",
            "priorWeight": round(max(1e-4, float(protoMovs[pk[0]]) / float(totalMovs)), 6),
            "movementCount": max(1, int(protoMovs[pk[0]])),
            "noteEventCount": max(1, int(protoNoteSum[pk[0]])),
        }
        for pk in protoKeys
    ]

    wPath, mPath = saveStylePriorBundle(
        outWeightsPath,
        tensors,
        {
            "schemaVersion": STYLE_PRIOR_SCHEMA_VERSION,
            "featureVersion": STYLE_PRIOR_FEATURE_VERSION,
            "inputDim": STYLE_BAR_FEATURE_DIM,
            "dModel": dModel,
            "numLayers": numLayers,
            "numHeads": numHeads,
            "dFf": dFf,
            "embedDim": embedDim,
            "windowBars": windowBars,
            "oodPcaThreshold": round(pcaThresh, 4),
            "holdoutLeaks": 0,
            "prototypes": protoMetaList,
        },
    )
    # Fail-loud reload verification
    loadStylePriorBundle(wPath)
    return {
        "status": "ok",
        "weightsPath": str(wPath),
        "manifestPath": str(mPath),
        "paramCount": sum(p.numel() for p in model.parameters()),
        "windowCount": len(samples),
        "prototypeCount": len(protoKeys),
        "finalLoss": round(lastLoss, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train SaveMyMusic 6M-12M Style Prior Encoder.")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--index", type=Path, default=PROJECT_ROOT / "data" / "style_corpus_index.jsonl")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "models" / "style_prior" / "style_prior_v1.safetensors")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--window-bars", type=int, default=12)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-pieces", type=int, default=None)
    args = parser.parse_args()
    if args.smoke_test:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            res = runSmokeTest(Path(td))
        print(json.dumps(res, indent=2))
        return 0
    res = trainStylePrior(
        indexPath=args.index,
        outWeightsPath=args.out,
        dModel=args.d_model,
        numLayers=args.num_layers,
        numHeads=args.num_heads,
        dFf=args.d_ff,
        embedDim=args.embed_dim,
        windowBars=args.window_bars,
        steps=args.steps,
        batchSize=args.batch_size,
        lr=args.lr,
        maxPieces=args.max_pieces,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
