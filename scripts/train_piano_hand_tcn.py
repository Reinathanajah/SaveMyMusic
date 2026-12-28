"""Train, fold BatchNorm, and temperature-calibrate the CPU Dilated-TCN hand-split prior (`Wave T3`)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import save_file

from engine.dna.CorpusCatalog import isHeldOutPath
from scripts.train_transkun_adapter import isTranskunHoldoutPath
from engine.spectral.NeuralHandPrior import (
    DEFAULT_HAND_PRIOR_MODEL_PATH,
    HAND_PRIOR_DILATIONS,
    HAND_PRIOR_FEATURE_DIM,
    extractNoteHandFeatures,
)

STEP_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
HOLDOUT_TOKENS: tuple[str, ...] = (
    "bwv_846", "bwv_856", "bwv_866", "beethoven_14_3", "beethoven_piano_sonatas_14_3",
    "moonlight", "op_27_2", "pour_le_piano", "winter_wind", "25_11", "volodos",
    "turkish_march", "k331", "yuja", "bumblebee", "mozart_12_1", "mozart_12_2", "mozart_12_3",
    "mozart_piano_sonatas_12_", "k332", "ballades_1", "ballade_1", "op_23",
)
CORPUS_ROOTS: tuple[Path, ...] = (
    ROOT / "data/external_corpus",
    ROOT / "data/external_corpus_scaled",
    ROOT / "data/reference_scores",
    ROOT / "data/blind_benchmarks",
)


def _parseTempoVal(raw: str | None, fallback: float) -> float:
    if raw is None:
        return fallback
    txt = raw.strip()
    if not txt:
        return fallback
    try:
        val = float(txt)
    except ValueError:
        return fallback
    return max(25.0, min(320.0, val)) if math.isfinite(val) else fallback


def parseDualStaffMusicxml(xmlPath: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Parse 2-staff piano MusicXML into sorted `(pitches, onsets, offsets, isRh)` arrays."""
    try:
        root = ET.parse(xmlPath).getroot()
    except (ET.ParseError, OSError):
        return None
    parts = root.findall("part")
    if len(parts) != 1 or parts[0].findtext(".//attributes/staves") != "2":
        return None
    curDiv, curBpm, tBar = 24, 120.0, 0.0
    rows: list[list[float | int]] = []
    openTies: dict[tuple[str, str, int], int] = {}
    for meas in parts[0].findall("measure"):
        attr = meas.find("attributes")
        if attr is not None and attr.findtext("divisions"):
            curDiv = max(1, int(attr.findtext("divisions") or "24"))
        pos = maxPos = 0
        posSec = 0.0
        maxBarSec = 0.0
        for child in meas:
            if child.tag == "sound" and child.get("tempo"):
                curBpm = _parseTempoVal(child.get("tempo"), curBpm)
            elif child.tag == "direction":
                snd = child.find("sound[@tempo]")
                if snd is not None and snd.get("tempo"):
                    curBpm = _parseTempoVal(snd.get("tempo"), curBpm)
            elif child.tag == "backup":
                d = int(child.findtext("duration") or "0")
                pos = max(0, pos - d)
                posSec = max(0.0, posSec - (d / float(curDiv)) * (60.0 / curBpm))
            elif child.tag == "forward":
                d = int(child.findtext("duration") or "0")
                pos += d
                posSec += (d / float(curDiv)) * (60.0 / curBpm)
            elif child.tag == "note":
                spb = 60.0 / curBpm
                isChord = child.find("chord") is not None
                isGrace = child.find("grace") is not None
                dur = int(child.findtext("duration") or "0")
                durSec = max(0.03, (max(1, dur) / float(curDiv)) * spb) if not isGrace else 0.04
                st = child.findtext("staff") or ""
                vStr = child.findtext("voice") or "1"
                pEl = child.find("pitch")
                tieTypes = {t.get("type") for t in child.findall("tie")}
                isTieStop = "stop" in tieTypes
                isTieStart = "start" in tieTypes
                if pEl is not None and child.find("rest") is None and st in ("1", "2"):
                    step = pEl.findtext("step") or "C"
                    if step in STEP_PC:
                        midi = (int(pEl.findtext("octave") or "4") + 1) * 12 + STEP_PC[step] + int(float(pEl.findtext("alter") or "0"))
                        if 21 <= midi <= 108:
                            t0 = tBar + (max(0.0, posSec - durSec) if isChord else posSec)
                            tKey = (st, vStr, midi)
                            if isTieStop and tKey in openTies:
                                origIdx = openTies[tKey]
                                rows[origIdx][2] = max(float(rows[origIdx][2]), t0 + durSec)
                                if not isTieStart:
                                    openTies.pop(tKey, None)
                            elif not isTieStop:
                                rowIdx = len(rows)
                                rows.append([t0, midi, t0 + durSec, 1 if st == "1" else 0])
                                if isTieStart:
                                    openTies[tKey] = rowIdx
                if not isChord and not isGrace:
                    pos += dur
                    posSec += (dur / float(curDiv)) * spb
                    maxPos = max(maxPos, pos)
                    maxBarSec = max(maxBarSec, posSec)
        tBar += maxBarSec if maxBarSec > 0.0 else (maxPos / float(curDiv)) * (60.0 / curBpm)
    if len(rows) < 40:
        return None
    rows.sort(key=lambda r: (float(r[0]), int(r[1])))
    pitches = np.array([int(r[1]) for r in rows], dtype=np.int32)
    onsets = np.array([float(r[0]) for r in rows], dtype=np.float64)
    offsets = np.array([float(r[2]) for r in rows], dtype=np.float64)
    labels = np.array([int(r[3]) for r in rows], dtype=np.float32)
    return pitches, onsets, offsets, labels


def _normWorkKey(fp: Path) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", fp.stem.lower()).strip("_")
    s = re.sub(r"^(bach|chopin|liszt|mozart|mahler|extended_modern|beethoven|debussy|schubert|schumann|brahms|haydn|ravel|scriabin|prokofiev)_[0-9]+_", "", s)
    return s


def _contentFingerprint(pitches: np.ndarray) -> str:
    deltas = np.diff(pitches[:48]).astype(np.int16).tobytes()
    bucket = int(len(pitches) // 16)
    return hashlib.sha1(deltas + str(bucket).encode("ascii")).hexdigest()[:16]


def collectDeduplicatedDataset() -> tuple[list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]], list[tuple[str, Path, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]]:
    """Collect deduplicated non-holdout train/val works and strictly isolated blind holdout works."""
    holdouts: list[tuple[str, Path, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
    holdoutFps: set[str] = set()
    candidates: list[tuple[Path, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
    for xr in CORPUS_ROOTS:
        if not xr.exists():
            continue
        for fp in sorted(list(xr.rglob("*.musicxml")) + list(xr.rglob("*.xml"))):
            parsed = parseDualStaffMusicxml(fp)
            if parsed is None:
                continue
            sLow = str(fp).lower().replace("\\", "/")
            isHo = isTranskunHoldoutPath(str(fp)) or ("blind_benchmarks" in sLow)
            if isHo:
                fprint = _contentFingerprint(parsed[0])
                if fprint not in holdoutFps:
                    holdoutFps.add(fprint)
                    holdouts.append((fp.stem, fp, parsed))
            else:
                candidates.append((fp, parsed))

    byKey: dict[str, tuple[int, str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    seenContent: set[str] = set()
    for fp, parsed in candidates:
        fprint = _contentFingerprint(parsed[0])
        if fprint in holdoutFps or fprint in seenContent:
            continue
        key = _normWorkKey(fp)
        n = int(parsed[0].shape[0])
        if key not in byKey or n > byKey[key][0]:
            byKey[key] = (n, f"{fp.parent.name}/{fp.stem}", parsed)
            seenContent.add(fprint)

    works = sorted([(name, data) for _, name, data in byKey.values()], key=lambda x: x[0])
    return works, holdouts


class DilatedTcnBlock(nn.Module):
    def __init__(self, hid: int, dilation: int, dropout: float = 0.08) -> None:
        super().__init__()
        self.dw = nn.Conv1d(hid, hid, kernel_size=3, padding=dilation, dilation=dilation, groups=hid)
        self.bn1 = nn.BatchNorm1d(hid)
        self.pw = nn.Conv1d(hid, hid, kernel_size=1)
        self.bn2 = nn.BatchNorm1d(hid)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.relu(self.bn1(self.dw(x)))
        z = self.drop(self.bn2(self.pw(z)))
        return x + z


class DilatedTCNHandSplitter(nn.Module):
    def __init__(
        self,
        inCh: int = HAND_PRIOR_FEATURE_DIM,
        hid: int = 64,
        dilations: tuple[int, ...] = HAND_PRIOR_DILATIONS,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.stem = nn.Linear(inCh, hid)
        self.stemBn = nn.BatchNorm1d(hid)
        self.blocks = nn.ModuleList([DilatedTcnBlock(hid, d, dropout=dropout) for d in dilations])
        self.head = nn.Linear(hid, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).transpose(1, 2)
        h = torch.relu(self.stemBn(h))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h.transpose(1, 2)).squeeze(-1)


def _foldBnIntoLinear(lin: nn.Linear, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = lin.weight * scale[:, None]
    b = (lin.bias - bn.running_mean) * scale + bn.bias
    return w.detach().cpu().float().contiguous(), b.detach().cpu().float().contiguous()


def _foldBnIntoConv1d(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * scale[:, None, None]
    b = (conv.bias - bn.running_mean) * scale + bn.bias
    return w.detach().cpu().float().contiguous(), b.detach().cpu().float().contiguous()


def exportFoldedStateDict(model: DilatedTCNHandSplitter) -> dict[str, torch.Tensor]:
    """Fold all BatchNorm1d layers exactly into Linear/Conv1d weights for 0.000ms norm inference."""
    model.eval()
    out: dict[str, torch.Tensor] = {}
    out["stem.weight"], out["stem.bias"] = _foldBnIntoLinear(model.stem, model.stemBn)
    for idx, blk in enumerate(model.blocks):
        assert isinstance(blk, DilatedTcnBlock)
        out[f"blocks.{idx}.dw.weight"], out[f"blocks.{idx}.dw.bias"] = _foldBnIntoConv1d(blk.dw, blk.bn1)
        out[f"blocks.{idx}.pw.weight"], out[f"blocks.{idx}.pw.bias"] = _foldBnIntoConv1d(blk.pw, blk.bn2)
    out["head.weight"] = model.head.weight.detach().cpu().float().contiguous()
    out["head.bias"] = model.head.bias.detach().cpu().float().contiguous()
    return out


def _augmentAndExtractChunk(
    pitches: np.ndarray,
    onsets: np.ndarray,
    offsets: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    chunkLen: int,
    augment: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n = int(pitches.shape[0])
    if n > chunkLen:
        s0 = int(rng.integers(0, n - chunkLen + 1))
        s1 = s0 + chunkLen
        p, on, off, y = pitches[s0:s1].copy(), onsets[s0:s1].copy(), offsets[s0:s1].copy(), labels[s0:s1].copy()
    else:
        p, on, off, y = pitches.copy(), onsets.copy(), offsets.copy(), labels.copy()
    if augment and len(p) >= 20:
        rTrans = rng.random()
        if rTrans < 0.28:
            octShift = int(rng.choice([12, 24, -12], p=[0.50, 0.25, 0.25]))
            if int(p.min()) + octShift >= 21 and int(p.max()) + octShift <= 108:
                p = p + octShift
        elif rTrans < 0.85:
            shift = int(rng.integers(-6, 7))
            if int(p.min()) + shift >= 21 and int(p.max()) + shift <= 108:
                p = p + shift
        tempoScale = float(rng.uniform(0.55, 1.55))
        tBase = float(on[0])
        durs = np.maximum(0.025, (off - on) * tempoScale * rng.uniform(0.75, 1.25, size=len(p)))
        on = (on - tBase) * tempoScale + rng.normal(0.0, 0.012, size=len(p))
        off = on + durs
        if rng.random() < 0.35 and len(p) >= 24:
            tSpan = float(on[-1] - on[0])
            if tSpan >= 2.0:
                pStart = float(on[0]) + float(rng.uniform(0.0, max(0.2, tSpan - 1.5)))
                pEnd = pStart + float(rng.uniform(1.5, 4.0))
                inPed = (on >= pStart) & (on <= pEnd)
                off = np.where(inPed, np.maximum(off, pEnd), off)
        if rng.random() < 0.60 and len(p) > 40:
            dropProb = float(rng.uniform(0.03, 0.55))
            keep = rng.random(len(p)) >= dropProb
            if int(keep.sum()) >= 20:
                p, on, off, y = p[keep], on[keep], off[keep], y[keep]
        order = np.lexsort((p, on))
        p, on, off, y = p[order], on[order], off[order], y[order]
    return extractNoteHandFeatures(p, on, off, featureVersion=2), y


def _makeBatch(
    works: list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    workWeights: np.ndarray,
    rng: np.random.Generator,
    batchSize: int,
    chunkLen: int,
    augment: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    chosen = rng.choice(len(works), size=batchSize, replace=True, p=workWeights)
    xs = np.zeros((batchSize, chunkLen, HAND_PRIOR_FEATURE_DIM), dtype=np.float32)
    ys = np.zeros((batchSize, chunkLen), dtype=np.float32)
    ms = np.zeros((batchSize, chunkLen), dtype=np.float32)
    for b, idx in enumerate(chosen):
        p, on, off, lab = works[int(idx)][1]
        f, y = _augmentAndExtractChunk(p, on, off, lab, rng, chunkLen, augment=augment)
        k = min(chunkLen, int(f.shape[0]))
        xs[b, :k] = f[:k]
        ys[b, :k] = y[:k]
        ms[b, :k] = 1.0
    return torch.from_numpy(xs), torch.from_numpy(ys), torch.from_numpy(ms)


@torch.no_grad()
def _evalWorksLogits(
    model: nn.Module,
    works: list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    allLogits: list[np.ndarray] = []
    allLabels: list[np.ndarray] = []
    for _, (p, on, off, lab) in works:
        feats = extractNoteHandFeatures(p, on, off, featureVersion=2)
        logits = model(torch.from_numpy(feats[None, :, :]))[0].numpy().astype(np.float64)
        allLogits.append(logits)
        allLabels.append(lab.astype(np.float64))
    return np.concatenate(allLogits), np.concatenate(allLabels)


def _calibrateTemperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logT = torch.zeros(1, requires_grad=True, dtype=torch.float64)
    lT = torch.from_numpy(logits)
    yT = torch.from_numpy(labels)
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS([logT], lr=0.25, max_iter=60)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(logT).clamp(0.25, 4.0)
        loss = bce(lT / temp, yT)
        loss.backward()
        return loss

    opt.step(_closure)
    return round(float(torch.exp(logT).clamp(0.25, 4.0).item()), 4)


def main() -> None:
    tStart = time.perf_counter()
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    works, holdouts = collectDeduplicatedDataset()
    print(f"[T3 v2 Train] Deduped non-holdout works={len(works)} ({sum(len(w[1][0]) for w in works):,} notes) | Blind holdouts={len(holdouts)} ({sum(len(h[2][0]) for h in holdouts):,} notes)", flush=True)
    if len(works) < 40:
        raise RuntimeError(f"Insufficient non-holdout dual-staff works: {len(works)}")

    perm = rng.permutation(len(works))
    nVal = max(18, int(round(0.12 * len(works))))
    valIdx = set(int(i) for i in perm[:nVal])
    trainWorks = [works[i] for i in range(len(works)) if i not in valIdx]
    valWorks = [works[i] for i in range(len(works)) if i in valIdx]
    lengths = np.array([math.sqrt(float(len(w[1][0]))) for w in trainWorks], dtype=np.float64)
    workWeights = lengths / lengths.sum()
    print(f"[T3 v2 Train] Split: train={len(trainWorks)} works, val={len(valWorks)} works", flush=True)

    model = DilatedTCNHandSplitter(inCh=HAND_PRIOR_FEATURE_DIM, hid=64, dilations=HAND_PRIOR_DILATIONS, dropout=0.08)
    nParams = sum(p.numel() for p in model.parameters())
    print(f"[T3 v2 Train] Model params={nParams:,} | in_ch={HAND_PRIOR_FEATURE_DIM} | dilations={HAND_PRIOR_DILATIONS}", flush=True)

    nEpochs = 36
    stepsPerEpoch = 85
    batchSize = 20
    chunkLen = 512
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=nEpochs, eta_min=1e-4)
    bceRaw = nn.BCEWithLogitsLoss(reduction="none")

    bestValLoss = float("inf")
    bestState: dict[str, torch.Tensor] | None = None
    for ep in range(1, nEpochs + 1):
        model.train()
        trLoss = 0.0
        for _ in range(stepsPerEpoch):
            bx, by, bm = _makeBatch(trainWorks, workWeights, rng, batchSize, chunkLen, augment=True)
            opt.zero_grad(set_to_none=True)
            logits = model(bx)
            bceLoss = (bceRaw(logits, by) * bm).sum() / bm.sum().clamp_min(1.0)
            bmSum = bm.sum(dim=1).clamp_min(1.0)
            trueRate = (by * bm).sum(dim=1) / bmSum
            predRate = (torch.sigmoid(logits) * bm).sum(dim=1) / bmSum
            bothHands = ((trueRate >= 0.10) & (trueRate <= 0.90)).float()
            balLoss = (((predRate - trueRate) ** 2) * bothHands).sum() / bothHands.sum().clamp_min(1.0)
            loss = bceLoss + 0.35 * balLoss
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite training loss at epoch {ep}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            trLoss += float(loss.item())
        sched.step()

        vLogits, vLabels = _evalWorksLogits(model, valWorks)
        vProb = 1.0 / (1.0 + np.exp(-np.clip(vLogits, -30.0, 30.0)))
        vLoss = float(-np.mean(vLabels * np.log(np.clip(vProb, 1e-7, 1.0)) + (1.0 - vLabels) * np.log(np.clip(1.0 - vProb, 1e-7, 1.0))))
        vAcc = float(np.mean((vProb >= 0.5) == (vLabels >= 0.5)))
        if vLoss < bestValLoss:
            bestValLoss = vLoss
            bestState = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20, 25, 30, 35, nEpochs):
            print(f"  ep {ep:2d}/{nEpochs} | tr_bce={trLoss/stepsPerEpoch:.4f} | val_bce={vLoss:.4f} | val_acc={vAcc*100:.2f}% | elapsed={time.perf_counter()-tStart:.1f}s", flush=True)

    assert bestState is not None
    model.load_state_dict(bestState)
    vLogits, vLabels = _evalWorksLogits(model, valWorks)
    temperature = _calibrateTemperature(vLogits, vLabels)
    vProbCal = 1.0 / (1.0 + np.exp(-np.clip(vLogits / temperature, -30.0, 30.0)))
    vNllCal = float(-np.mean(vLabels * np.log(np.clip(vProbCal, 1e-7, 1.0)) + (1.0 - vLabels) * np.log(np.clip(1.0 - vProbCal, 1e-7, 1.0))))
    vAccCal = float(np.mean((vProbCal >= 0.5) == (vLabels >= 0.5)))
    print(f"[T3 v2 Calib] Optimal T={temperature:.4f} | Val NLL: {bestValLoss:.4f} -> {vNllCal:.4f} | Val Raw TCN Acc={vAccCal*100:.2f}%", flush=True)

    outPath = DEFAULT_HAND_PRIOR_MODEL_PATH
    outPath.parent.mkdir(parents=True, exist_ok=True)
    folded = exportFoldedStateDict(model)
    meta = {
        "architecture": "DilatedTCNHandSplitterFoldedBN",
        "feature_version": "2",
        "in_ch": str(HAND_PRIOR_FEATURE_DIM),
        "hid": "64",
        "dilations": ",".join(str(d) for d in HAND_PRIOR_DILATIONS),
        "temperature": f"{temperature:.4f}",
        "default_lambda": "1.8000",
        "train_works": str(len(trainWorks)),
        "val_works": str(len(valWorks)),
        "val_nll": f"{vNllCal:.5f}",
        "val_acc": f"{vAccCal:.5f}",
    }
    save_file(folded, str(outPath), metadata=meta)
    summaryPath = Path(r"D:\SaveMyMusicScratch\t3_train\t3_train_report.json")
    summaryPath.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_path": str(outPath),
        "size_bytes": outPath.stat().st_size,
        "params": nParams,
        "elapsed_sec": round(time.perf_counter() - tStart, 2),
        "train_works": len(trainWorks),
        "val_works": len(valWorks),
        "holdout_works_excluded": [h[0] for h in holdouts],
        "temperature": temperature,
        "val_nll_raw": round(bestValLoss, 5),
        "val_nll_calibrated": round(vNllCal, 5),
        "val_raw_tcn_acc": round(vAccCal, 5),
    }
    summaryPath.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[T3 v2 Saved] {outPath} ({outPath.stat().st_size/1024:.1f} KB) in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
