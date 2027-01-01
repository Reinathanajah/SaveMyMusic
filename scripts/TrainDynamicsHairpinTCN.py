"""Train, fold BatchNorm, and calibrate CPU Bar Dynamics, Hairpin & `sfz` Dilated-TCN (`E-H9`)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from engine.synthesis.NeuralDynamicsPrior import (
    DEFAULT_DYNAMICS_PRIOR_MODEL_PATH,
    DYN_PRIOR_DILATIONS,
    DYN_PRIOR_FEATURE_DIM,
    WEDGE_CLASSES,
    extractBarDynamicsFeatures,
)
from scripts._TcnTrainCommon import (
    DilatedTcnBlock,
    calibrateBinaryTempAndBias,
    calibrateMulticlassTempAndBias,
    discoverCleanCorpusScores,
    foldBnConvNumpy,
    foldBnLinearNumpy,
    formatPerClassF1,
    parseXmlPitch,
    readMusicxmlRoot,
)

_DYN_TO_RANK: dict[str, float] = {
    "ppp": 0.0, "pp": 1.0, "p": 2.0, "mp": 3.0, "mf": 4.0, "f": 5.0, "ff": 6.0, "fff": 7.0,
}
_SFZ_TAGS: frozenset[str] = frozenset({"sf", "sfz", "sffz", "fz", "fp", "sfp", "rfz"})


def parseMusicxmlDynamicsBars(
    path: Path,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Parse `.musicxml`/`.mxl` into per-part bar arrays `(baseRank, density, chordSz, medP, maxP, una, act, wedgeY, sfzY)`."""
    root = readMusicxmlRoot(path)
    if root is None:
        return []
    out = []
    for part in root.findall("part")[:2]:
        measures = part.findall("measure")
        if len(measures) < 12:
            continue
        curRank = 4.0
        curWedge = 0
        unaOpen = False
        ranks, dens, csz, medP, maxP, unas, wYs, sYs, acts = [], [], [], [], [], [], [], [], []
        for meas in measures:
            barWedge = curWedge
            barSfz = 0
            barPitches: list[int] = []
            barAttacks = 0
            for ch in meas:
                tag = ch.tag.split("}")[-1]
                if tag == "direction":
                    wEl = ch.find(".//wedge")
                    if wEl is not None:
                        wt = wEl.attrib.get("type", "")
                        if wt == "crescendo":
                            curWedge = 1
                            barWedge = 1
                        elif wt == "diminuendo":
                            curWedge = 2
                            barWedge = 2
                        elif wt == "stop":
                            curWedge = 0
                    dynEl = ch.find(".//dynamics")
                    if dynEl is not None:
                        for dch in dynEl:
                            dt = dch.tag.split("}")[-1]
                            if dt in _DYN_TO_RANK:
                                curRank = _DYN_TO_RANK[dt]
                            elif dt in _SFZ_TAGS:
                                barSfz = 1
                    wTxt = (ch.findtext(".//words") or "").lower()
                    if "una corda" in wTxt:
                        unaOpen = True
                    elif "tre corde" in wTxt:
                        unaOpen = False
                elif tag == "note":
                    if ch.find("rest") is None and ch.find("grace") is None:
                        midi = parseXmlPitch(ch)
                        if midi is not None:
                            barPitches.append(midi)
                            if ch.find("chord") is None:
                                barAttacks += 1
            if barWedge == 1:
                curRank = min(7.0, curRank + 0.45)
            elif barWedge == 2:
                curRank = max(0.0, curRank - 0.45)
            ranks.append(curRank)
            dens.append(float(barAttacks))
            csz.append(float(len(barPitches)) / float(max(1, barAttacks)) if barPitches else 1.0)
            medP.append(float(np.median(barPitches)) if barPitches else 60.0)
            maxP.append(float(max(barPitches)) if barPitches else 60.0)
            unas.append(1.0 if unaOpen else 0.0)
            acts.append(1.0 if barPitches else 0.0)
            wYs.append(barWedge)
            sYs.append(barSfz)

        wArr = np.asarray(wYs, dtype=np.int64)
        sArr = np.asarray(sYs, dtype=np.int64)
        if int(np.sum(wArr > 0)) == 0 and int(np.sum(sArr > 0)) == 0:
            continue
        out.append((
            np.asarray(ranks, dtype=np.float64),
            np.asarray(dens, dtype=np.float64),
            np.asarray(csz, dtype=np.float64),
            np.asarray(medP, dtype=np.float64),
            np.asarray(maxP, dtype=np.float64),
            np.asarray(unas, dtype=np.float64),
            np.asarray(acts, dtype=np.float64),
            wArr,
            sArr,
        ))
    return out


def _simulateBarFeatures(
    item: tuple[np.ndarray, ...],
    rng: np.random.Generator,
    augment: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    baseRank, dens, csz, medP, maxP, unas, acts, wY, sY = item
    m = int(baseRank.shape[0])
    rankJitter = rng.normal(0.0, 0.30, size=m) if augment else np.zeros(m)
    rankShift = float(rng.uniform(-0.8, 0.8)) if augment else 0.0
    ranks = np.clip(baseRank + rankShift + rankJitter, 0.0, 7.0)
    velMed = np.clip(26.0 + 13.5 * ranks + (rng.normal(0.0, 4.0, size=m) if augment else 0.0), 20.0, 118.0)
    spike = np.where(sY > 0, rng.uniform(22.0, 40.0, size=m) if augment else 30.0, rng.uniform(3.0, 13.0, size=m) if augment else 8.0)
    velP95 = np.clip(velMed + spike, 25.0, 127.0)
    if augment:
        pShift = float(rng.integers(-6, 7))
        medP = np.clip(medP + pShift, 21.0, 108.0)
        maxP = np.clip(maxP + pShift, 21.0, 108.0)
    feats = extractBarDynamicsFeatures(ranks, velP95, velMed, dens, csz, medP, maxP, unas, acts)
    return feats, wY, sY


class DynamicsHairpinTcnModel(nn.Module):
    def __init__(self, inDim: int = DYN_PRIOR_FEATURE_DIM, hid: int = 48, dilations: tuple[int, ...] = DYN_PRIOR_DILATIONS) -> None:
        super().__init__()
        self.stem = nn.Linear(inDim, hid)
        self.stemBn = nn.BatchNorm1d(hid)
        self.blocks = nn.ModuleList([DilatedTcnBlock(hid, d, dropout=0.10) for d in dilations])
        self.wedgeHead = nn.Linear(hid, len(WEDGE_CLASSES))
        self.sfzHead = nn.Linear(hid, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x).transpose(1, 2)
        h = torch.relu(self.stemBn(h))
        for blk in self.blocks:
            h = blk(h)
        ht = h.transpose(1, 2)
        return self.wedgeHead(ht), self.sfzHead(ht).squeeze(-1)


def trainDynamicsHairpinTcn(
    outPath: Path = DEFAULT_DYNAMICS_PRIOR_MODEL_PATH,
    epochs: int = 28,
    seed: int = 42,
) -> dict[str, object]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    files = discoverCleanCorpusScores()
    trainItems, valItems = [], []
    for wk, fp in files:
        parsed = parseMusicxmlDynamicsBars(fp)
        if not parsed:
            continue
        h = int(hashlib.md5(wk.encode("utf-8")).hexdigest()[:8], 16) % 10
        (valItems if h < 2 else trainItems).extend(parsed)
    if not trainItems or not valItems:
        raise RuntimeError(f"Insufficient dynamics streams: train={len(trainItems)}, val={len(valItems)}")

    wCounts = np.zeros(len(WEDGE_CLASSES), dtype=np.float64)
    sPos = 0.0
    sTot = 0.0
    for it in trainItems:
        wCounts += np.bincount(it[7], minlength=len(WEDGE_CLASSES))
        sPos += float(np.sum(it[8] > 0))
        sTot += float(len(it[8]))

    wPriors = (wCounts + 1.0) / float(np.sum(wCounts) + len(WEDGE_CLASSES))
    wWeights = torch.tensor(1.0 / np.power(wPriors, 0.45), dtype=torch.float32)
    wWeights = (wWeights / wWeights.mean()).clamp(0.5, 5.0)
    sfzPrior = max(1e-4, min(0.5, (sPos + 1.0) / (sTot + 2.0)))
    posW = torch.tensor([min(12.0, (1.0 - sfzPrior) / sfzPrior)], dtype=torch.float32)

    print(f"[E-H9] parts train={len(trainItems)} val={len(valItems)} wedgeCounts={wCounts.astype(int).tolist()} sfzPos={int(sPos)}", flush=True)

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    model = DynamicsHairpinTcnModel()
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    ceW = nn.CrossEntropyLoss(weight=wWeights, reduction="none")
    bceS = nn.BCEWithLogitsLoss(pos_weight=posW, reduction="none")
    ceWEval = nn.CrossEntropyLoss(weight=wWeights)
    bceSEval = nn.BCEWithLogitsLoss(pos_weight=posW)

    valCache = [_simulateBarFeatures(it, np.random.default_rng(seed + i), augment=False) for i, it in enumerate(valItems)]
    bestVal = 1e9
    bestState: dict[str, torch.Tensor] | None = None
    winLen = 128
    batchSize = 16
    stepsPerEpoch = 40

    for ep in range(1, epochs + 1):
        model.train()
        trLoss = 0.0
        for _ in range(stepsPerEpoch):
            xs = np.zeros((batchSize, winLen, DYN_PRIOR_FEATURE_DIM), dtype=np.float32)
            wYs = np.zeros((batchSize, winLen), dtype=np.int64)
            sYs = np.zeros((batchSize, winLen), dtype=np.float32)
            vm = np.zeros((batchSize, winLen), dtype=np.float32)
            idxs = rng.integers(0, len(trainItems), size=batchSize)
            for bi, sIdx in enumerate(idxs):
                feats, wy, sy = _simulateBarFeatures(trainItems[int(sIdx)], rng, augment=True)
                n = feats.shape[0]
                if n > winLen:
                    s0 = int(rng.integers(0, n - winLen))
                    feats, wy, sy = feats[s0 : s0 + winLen], wy[s0 : s0 + winLen], sy[s0 : s0 + winLen]
                k = min(winLen, feats.shape[0])
                xs[bi, :k] = feats[:k]
                wYs[bi, :k] = wy[:k]
                sYs[bi, :k] = sy[:k].astype(np.float32)
                vm[bi, :k] = 1.0
            opt.zero_grad(set_to_none=True)
            wLog, sLog = model(torch.from_numpy(xs))
            vmT = torch.from_numpy(vm).reshape(-1)
            denom = vmT.sum().clamp_min(1.0)
            lossW = (ceW(wLog.reshape(-1, len(WEDGE_CLASSES)), torch.from_numpy(wYs).reshape(-1)) * vmT).sum() / denom
            lossS = (bceS(sLog.reshape(-1), torch.from_numpy(sYs).reshape(-1)) * vmT).sum() / denom
            loss = lossW + 0.65 * lossS
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            trLoss += float(loss.item())
        sched.step()

        model.eval()
        vLoss = 0.0
        with torch.no_grad():
            for feats, wy, sy in valCache:
                wLog, sLog = model(torch.from_numpy(feats[None, :, :]))
                vLoss += float(ceWEval(wLog[0], torch.from_numpy(wy)).item() + 0.65 * bceSEval(sLog[0], torch.from_numpy(sy.astype(np.float32))).item())
        vLoss /= max(1, len(valCache))
        if vLoss < bestVal:
            bestVal = vLoss
            bestState = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 7 == 0 or ep == epochs:
            print(f"[E-H9] ep={ep:02d}/{epochs} tr={trLoss/stepsPerEpoch:.4f} val={vLoss:.4f} best={bestVal:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    assert bestState is not None
    model.load_state_dict(bestState)
    model.eval()

    allWLog, allWY, allSLog, allSY = [], [], [], []
    with torch.no_grad():
        for feats, wy, sy in valCache:
            wLog, sLog = model(torch.from_numpy(feats[None, :, :]))
            allWLog.append(wLog[0].numpy())
            allWY.append(wy)
            allSLog.append(sLog[0].numpy())
            allSY.append(sy)
    catWLog = np.vstack(allWLog)
    catWY = np.concatenate(allWY)
    catSLog = np.concatenate(allSLog)
    catSY = np.concatenate(allSY)

    wTemp, wBiasOff = calibrateMulticlassTempAndBias(catWLog, catWY, numClasses=len(WEDGE_CLASSES))
    sTemp, sBiasOff = calibrateBinaryTempAndBias(catSLog, catSY)
    wPred = np.argmax((catWLog + wBiasOff[None, :]) / wTemp, axis=1)
    sPred = ((catSLog + sBiasOff) / sTemp > 0.0).astype(np.int64)
    wF1 = formatPerClassF1(wPred, catWY, WEDGE_CLASSES)
    sF1 = formatPerClassF1(sPred, catSY, ("normal", "sfz"))

    stemW, stemB = foldBnLinearNumpy(model.stem, model.stemBn)
    arrays: dict[str, np.ndarray] = {
        "stem.weight": stemW,
        "stem.bias": stemB,
        "wedge_head.weight": np.ascontiguousarray(model.wedgeHead.weight.detach().cpu().numpy().astype(np.float32)),
        "wedge_head.bias": np.ascontiguousarray((model.wedgeHead.bias.detach().cpu().numpy() + wBiasOff).astype(np.float32)),
        "sfz_head.weight": np.ascontiguousarray(model.sfzHead.weight.detach().cpu().numpy().astype(np.float32)),
        "sfz_head.bias": np.ascontiguousarray((model.sfzHead.bias.detach().cpu().numpy() + sBiasOff).astype(np.float32)),
        "meta_dilations": np.asarray(DYN_PRIOR_DILATIONS, dtype=np.int32),
        "meta_wedge_temperature": np.asarray([wTemp], dtype=np.float32),
        "meta_sfz_temperature": np.asarray([sTemp], dtype=np.float32),
        "meta_wedge_log_priors": np.log(np.maximum(wPriors, 1e-6)).astype(np.float32),
        "meta_sfz_log_prior": np.asarray([math.log(sfzPrior)], dtype=np.float32),
    }
    for idx, blk in enumerate(model.blocks):
        dwW, dwB = foldBnConvNumpy(blk.dw, blk.bn1)
        pwW, pwB = foldBnConvNumpy(blk.pw, blk.bn2)
        arrays[f"blocks.{idx}.dw.weight"] = dwW
        arrays[f"blocks.{idx}.dw.bias"] = dwB
        arrays[f"blocks.{idx}.pw.weight"] = pwW
        arrays[f"blocks.{idx}.pw.bias"] = pwB

    outPath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(outPath), **arrays)
    summary = {
        "outPath": str(outPath),
        "bytes": int(outPath.stat().st_size),
        "wedgeF1": wF1,
        "sfzF1": sF1,
        "wTemp": wTemp,
        "sTemp": sTemp,
        "elapsedSec": round(time.perf_counter() - t0, 1),
    }
    print(f"[E-H9 DONE] {summary}", flush=True)
    return summary


if __name__ == "__main__":
    trainDynamicsHairpinTcn()
