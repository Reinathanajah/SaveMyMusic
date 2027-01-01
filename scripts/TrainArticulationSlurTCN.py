"""Train, fold BatchNorm, and calibrate CPU Articulation, Marcato & Slur-Phrase Dilated-TCN (`E-H8`)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from engine.synthesis.NeuralArticulationPrior import (
    ART_CLASSES,
    ART_PRIOR_DILATIONS,
    ART_PRIOR_FEATURE_DIM,
    DEFAULT_ARTICULATION_PRIOR_MODEL_PATH,
    SLUR_CLASSES,
    extractClusterArticulationFeatures,
)
from scripts._TcnTrainCommon import (
    DilatedTcnBlock,
    calibrateMulticlassTempAndBias,
    discoverCleanCorpusScores,
    foldBnConvNumpy,
    foldBnLinearNumpy,
    formatPerClassF1,
    parseXmlPitch,
    readMusicxmlRoot,
)

_ART_TAG_TO_CLS: dict[str, int] = {
    "staccato": 1,
    "staccatissimo": 2,
    "tenuto": 3,
    "accent": 4,
    "strong-accent": 5,
}


def _extractNoteArticulationAndSlur(noteEl: ET.Element) -> tuple[int, bool, bool]:
    artCls = 0
    slurStart = False
    slurStop = False
    notEl = noteEl.find("notations")
    if notEl is None:
        return artCls, slurStart, slurStop
    artEl = notEl.find("articulations")
    if artEl is not None:
        for child in artEl:
            tag = child.tag.split("}")[-1]
            c = _ART_TAG_TO_CLS.get(tag, 0)
            if c > artCls:
                artCls = c
    for sl in notEl.findall("slur"):
        t = sl.attrib.get("type", "")
        if t == "start":
            slurStart = True
        elif t == "stop":
            slurStop = True
    return artCls, slurStart, slurStop


def parseMusicxmlArticulationStreams(
    path: Path,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Parse `.musicxml`/`.mxl` per staff into cluster arrays `(onQ, durQ, pitch, card, artY, slurY, pedFlag, beatPhase, bpm)`."""
    root = readMusicxmlRoot(path)
    if root is None:
        return []
    parts = root.findall("part")
    if not parts:
        return []
    streams = []
    for part in parts[:2]:
        curDiv = 24
        curBpm = 110.0
        curQPerBar = 4.0
        barStartQ = 0.0
        # staff -> list of (absQ, durQ, pitch, artCls, slurStart, slurStop, pedActive, beatPhase, bpm)
        byStaff: dict[str, list[tuple[float, float, int, int, bool, bool, float, float, float]]] = {}
        pedOpen = False
        for meas in part.findall("measure"):
            attr = meas.find("attributes")
            if attr is not None:
                if attr.findtext("divisions"):
                    curDiv = max(1, int(attr.findtext("divisions") or "24"))
                tEl = attr.find("time")
                if tEl is not None and tEl.findtext("beats") and tEl.findtext("beat-type"):
                    curQPerBar = float(max(1, int(tEl.findtext("beats") or "4"))) * (
                        4.0 / float(max(1, int(tEl.findtext("beat-type") or "4")))
                    )
            snd = meas.find(".//sound[@tempo]")
            if snd is not None and snd.get("tempo"):
                try:
                    val = float(snd.get("tempo") or "110")
                    if math.isfinite(val) and 25.0 <= val <= 320.0:
                        curBpm = val
                except ValueError:
                    pass
            pos = 0
            maxPos = 0
            for ch in meas:
                tag = ch.tag.split("}")[-1]
                if tag == "backup":
                    pos = max(0, pos - int(ch.findtext("duration") or "0"))
                elif tag == "forward":
                    pos += int(ch.findtext("duration") or "0")
                elif tag == "direction":
                    pEl = ch.find(".//pedal")
                    if pEl is not None:
                        pt = pEl.attrib.get("type", "")
                        if pt in ("start", "change", "continue"):
                            pedOpen = True
                        elif pt == "stop":
                            pedOpen = False
                elif tag == "note":
                    isChord = ch.find("chord") is not None
                    isGrace = ch.find("grace") is not None
                    dur = int(ch.findtext("duration") or "0")
                    if not isGrace and ch.find("rest") is None:
                        midi = parseXmlPitch(ch)
                        tieStop = any(t.get("type") == "stop" for t in ch.findall("tie"))
                        if midi is not None and not tieStop:
                            st = ch.findtext("staff") or "1"
                            atkPos = max(0, pos - dur) if isChord else pos
                            absQ = barStartQ + (float(atkPos) / float(curDiv))
                            durQ = max(0.0625, float(dur) / float(curDiv))
                            artCls, slStart, slStop = _extractNoteArticulationAndSlur(ch)
                            bPhase = (float(atkPos) / float(curDiv)) % 1.0
                            byStaff.setdefault(st, []).append(
                                (absQ, durQ, midi, artCls, slStart, slStop, 1.0 if pedOpen else 0.0, bPhase, curBpm)
                            )
                    if not isChord and not isGrace:
                        pos += dur
                        maxPos = max(maxPos, pos)
            barQ = max(0.25, (float(maxPos) / float(curDiv)) if maxPos > 0 else curQPerBar)
            barStartQ += barQ

        for rawEvs in byStaff.values():
            if len(rawEvs) < 24:
                continue
            rawEvs.sort(key=lambda e: (e[0], -e[2]))
            # Aggregate simultaneous onset clusters
            onList: list[float] = []
            durList: list[float] = []
            pList: list[float] = []
            cardList: list[float] = []
            artList: list[int] = []
            slurList: list[int] = []
            pedList: list[float] = []
            bpList: list[float] = []
            bpmList: list[float] = []

            slurDepth = 0
            idx = 0
            nRaw = len(rawEvs)
            while idx < nRaw:
                q0 = rawEvs[idx][0]
                grp = [rawEvs[idx]]
                j = idx + 1
                while j < nRaw and abs(rawEvs[j][0] - q0) <= 1e-3:
                    grp.append(rawEvs[j])
                    j += 1
                artC = max(e[3] for e in grp)
                hasStart = any(e[4] for e in grp)
                hasStop = any(e[5] for e in grp)
                if hasStart:
                    slLbl = 2
                    slurDepth += 1
                elif slurDepth > 0:
                    slLbl = 1
                else:
                    slLbl = 0
                if hasStop:
                    slurDepth = max(0, slurDepth - 1)
                onList.append(q0)
                durList.append(max(e[1] for e in grp))
                pList.append(float(max(e[2] for e in grp)))
                cardList.append(float(len(grp)))
                artList.append(artC)
                slurList.append(slLbl)
                pedList.append(max(e[6] for e in grp))
                bpList.append(grp[0][7])
                bpmList.append(grp[0][8])
                idx = j

            # Skip unannotated scores that have zero articulations and zero slurs
            artArr = np.asarray(artList, dtype=np.int64)
            slArr = np.asarray(slurList, dtype=np.int64)
            if int(np.sum(artArr > 0)) == 0 and int(np.sum(slArr > 0)) == 0:
                continue
            streams.append((
                np.asarray(onList, dtype=np.float64),
                np.asarray(durList, dtype=np.float64),
                np.asarray(pList, dtype=np.float64),
                np.asarray(cardList, dtype=np.float64),
                artArr,
                slArr,
                np.asarray(pedList, dtype=np.float64),
                np.asarray(bpList, dtype=np.float64),
                np.asarray(bpmList, dtype=np.float64),
            ))
    return streams


def _simulatePerformedFeatures(
    item: tuple[np.ndarray, ...],
    rng: np.random.Generator,
    augment: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    onQ, durQ, pitches, cards, artY, slurY, pedFlag, bPhase, bpms = item
    n = int(onQ.shape[0])
    scaleTempo = float(rng.uniform(0.75, 1.35)) if augment else 1.0
    spbs = (60.0 / np.clip(bpms, 35.0, 220.0)) * scaleTempo
    onSec = onQ * spbs
    if augment and n > 2:
        jitter = rng.normal(0.0, 0.008, size=n)
        onSec = np.maximum.accumulate(np.maximum(0.0, onSec + jitter))
    iois = np.full(n, 0.5, dtype=np.float64)
    if n > 1:
        iois[:-1] = np.maximum(0.025, np.diff(onSec))

    # Realistic performed acoustic duration ratio + velocity per engraved articulation/slur label
    baseDuty = np.where(slurY > 0, rng.uniform(0.92, 1.08, size=n) if augment else 0.98, rng.uniform(0.62, 0.85, size=n) if augment else 0.74)
    baseDuty = np.where(artY == 1, rng.uniform(0.28, 0.48, size=n) if augment else 0.38, baseDuty)
    baseDuty = np.where(artY == 2, rng.uniform(0.14, 0.26, size=n) if augment else 0.20, baseDuty)
    baseDuty = np.where(artY == 3, rng.uniform(0.78, 0.96, size=n) if augment else 0.86, baseDuty)
    perfDurs = np.maximum(0.025, np.minimum(durQ * spbs * 1.15, iois * baseDuty))

    # Realistic performed velocity with phrase wave + articulation spikes
    phaseWave = 72.0 + 10.0 * np.sin(np.linspace(0.0, max(1.0, n / 16.0) * math.pi, n))
    noiseV = rng.normal(0.0, 5.5, size=n) if augment else np.zeros(n)
    vels = phaseWave + noiseV + 2.5 * np.minimum(4.0, cards - 1.0)
    vels = np.where(artY == 4, vels + (rng.uniform(16.0, 28.0, size=n) if augment else 22.0), vels)
    vels = np.where(artY == 5, vels + (rng.uniform(24.0, 40.0, size=n) if augment else 32.0), vels)
    vels = np.clip(vels, 22.0, 127.0)

    # Random pedal dropout/addition augmentation
    effPed = pedFlag.copy()
    if augment and float(rng.random()) < 0.25:
        effPed = np.where(slurY > 0, (rng.random(n) < 0.35).astype(np.float64), effPed)
    if augment:
        pShift = float(rng.integers(-6, 7))
        pitches = np.clip(pitches + pShift, 21.0, 108.0)

    feats = extractClusterArticulationFeatures(onSec, perfDurs, pitches, vels, cards, effPed, bPhase, spbs)
    return feats, artY, slurY


class ArticulationSlurTcnModel(nn.Module):
    def __init__(self, inDim: int = ART_PRIOR_FEATURE_DIM, hid: int = 56, dilations: tuple[int, ...] = ART_PRIOR_DILATIONS) -> None:
        super().__init__()
        self.stem = nn.Linear(inDim, hid)
        self.stemBn = nn.BatchNorm1d(hid)
        self.blocks = nn.ModuleList([DilatedTcnBlock(hid, d, dropout=0.10) for d in dilations])
        self.artHead = nn.Linear(hid, len(ART_CLASSES))
        self.slurHead = nn.Linear(hid, len(SLUR_CLASSES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, F]
        h = self.stem(x).transpose(1, 2)
        h = torch.relu(self.stemBn(h))
        for blk in self.blocks:
            h = blk(h)
        ht = h.transpose(1, 2)
        return self.artHead(ht), self.slurHead(ht)


def trainArticulationSlurTcn(
    outPath: Path = DEFAULT_ARTICULATION_PRIOR_MODEL_PATH,
    epochs: int = 24,
    seed: int = 42,
) -> dict[str, object]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    files = discoverCleanCorpusScores()
    trainStreams: list[tuple[np.ndarray, ...]] = []
    valStreams: list[tuple[np.ndarray, ...]] = []
    for wk, fp in files:
        stList = parseMusicxmlArticulationStreams(fp)
        if not stList:
            continue
        h = int(hashlib.md5(wk.encode("utf-8")).hexdigest()[:8], 16) % 10
        (valStreams if h < 2 else trainStreams).extend(stList)
    if not trainStreams or not valStreams:
        raise RuntimeError(f"Insufficient annotated streams: train={len(trainStreams)}, val={len(valStreams)}")

    artCounts = np.zeros(len(ART_CLASSES), dtype=np.float64)
    slurCounts = np.zeros(len(SLUR_CLASSES), dtype=np.float64)
    for it in trainStreams:
        artCounts += np.bincount(it[4], minlength=len(ART_CLASSES))
        slurCounts += np.bincount(it[5], minlength=len(SLUR_CLASSES))

    artPriors = (artCounts + 1.0) / float(np.sum(artCounts) + len(ART_CLASSES))
    slurPriors = (slurCounts + 1.0) / float(np.sum(slurCounts) + len(SLUR_CLASSES))
    artW = torch.tensor((1.0 / np.power(artPriors, 0.45)), dtype=torch.float32)
    artW = (artW / artW.mean()).clamp(0.4, 8.0)
    slurW = torch.tensor((1.0 / np.power(slurPriors, 0.35)), dtype=torch.float32)
    slurW = (slurW / slurW.mean()).clamp(0.5, 4.0)

    print(
        f"[E-H8] streams train={len(trainStreams)} val={len(valStreams)} "
        f"artCounts={artCounts.astype(int).tolist()} slurCounts={slurCounts.astype(int).tolist()}",
        flush=True,
    )

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    model = ArticulationSlurTcnModel()
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    ceArt = nn.CrossEntropyLoss(weight=artW, reduction="none")
    ceSlur = nn.CrossEntropyLoss(weight=slurW, reduction="none")
    ceArtEval = nn.CrossEntropyLoss(weight=artW)
    ceSlurEval = nn.CrossEntropyLoss(weight=slurW)

    valCache = [_simulatePerformedFeatures(it, np.random.default_rng(seed + i), augment=False) for i, it in enumerate(valStreams)]
    bestValLoss = 1e9
    bestState: dict[str, torch.Tensor] | None = None
    winLen = 256
    batchSize = 24
    stepsPerEpoch = 55

    for ep in range(1, epochs + 1):
        model.train()
        trLoss = 0.0
        for _ in range(stepsPerEpoch):
            xs = np.zeros((batchSize, winLen, ART_PRIOR_FEATURE_DIM), dtype=np.float32)
            aYs = np.zeros((batchSize, winLen), dtype=np.int64)
            sYs = np.zeros((batchSize, winLen), dtype=np.int64)
            vm = np.zeros((batchSize, winLen), dtype=np.float32)
            idxs = rng.integers(0, len(trainStreams), size=batchSize)
            for bi, sIdx in enumerate(idxs):
                feats, ay, sy = _simulatePerformedFeatures(trainStreams[int(sIdx)], rng, augment=True)
                n = feats.shape[0]
                if n > winLen:
                    s0 = int(rng.integers(0, n - winLen))
                    feats, ay, sy = feats[s0 : s0 + winLen], ay[s0 : s0 + winLen], sy[s0 : s0 + winLen]
                k = min(winLen, feats.shape[0])
                xs[bi, :k] = feats[:k]
                aYs[bi, :k] = ay[:k]
                sYs[bi, :k] = sy[:k]
                vm[bi, :k] = 1.0
            opt.zero_grad(set_to_none=True)
            aLog, sLog = model(torch.from_numpy(xs))
            vmT = torch.from_numpy(vm).reshape(-1)
            denom = vmT.sum().clamp_min(1.0)
            lossA = (ceArt(aLog.reshape(-1, len(ART_CLASSES)), torch.from_numpy(aYs).reshape(-1)) * vmT).sum() / denom
            lossS = (ceSlur(sLog.reshape(-1, len(SLUR_CLASSES)), torch.from_numpy(sYs).reshape(-1)) * vmT).sum() / denom
            loss = lossA + 0.85 * lossS
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            trLoss += float(loss.item())
        sched.step()

        model.eval()
        vLoss = 0.0
        with torch.no_grad():
            for feats, ay, sy in valCache:
                aLog, sLog = model(torch.from_numpy(feats[None, :, :]))
                vLoss += float(ceArtEval(aLog[0], torch.from_numpy(ay)).item() + 0.85 * ceSlurEval(sLog[0], torch.from_numpy(sy)).item())
        vLoss /= max(1, len(valCache))
        if vLoss < bestValLoss:
            bestValLoss = vLoss
            bestState = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 6 == 0 or ep == epochs:
            print(f"[E-H8] ep={ep:02d}/{epochs} tr={trLoss/stepsPerEpoch:.4f} val={vLoss:.4f} best={bestValLoss:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    assert bestState is not None
    model.load_state_dict(bestState)
    model.eval()

    allALog, allAY, allSLog, allSY = [], [], [], []
    with torch.no_grad():
        for feats, ay, sy in valCache:
            aLog, sLog = model(torch.from_numpy(feats[None, :, :]))
            allALog.append(aLog[0].numpy())
            allAY.append(ay)
            allSLog.append(sLog[0].numpy())
            allSY.append(sy)
    catALog = np.vstack(allALog)
    catAY = np.concatenate(allAY)
    catSLog = np.vstack(allSLog)
    catSY = np.concatenate(allSY)

    artTemp, artBiasOff = calibrateMulticlassTempAndBias(catALog, catAY, numClasses=len(ART_CLASSES))
    slurTemp, slurBiasOff = calibrateMulticlassTempAndBias(catSLog, catSY, numClasses=len(SLUR_CLASSES))

    aPred = np.argmax((catALog + artBiasOff[None, :]) / artTemp, axis=1)
    sPred = np.argmax((catSLog + slurBiasOff[None, :]) / slurTemp, axis=1)
    artF1 = formatPerClassF1(aPred, catAY, ART_CLASSES)
    slurF1 = formatPerClassF1(sPred, catSY, SLUR_CLASSES)

    # Fold BatchNorm into pure-NumPy artifact
    stemW, stemB = foldBnLinearNumpy(model.stem, model.stemBn)
    arrays: dict[str, np.ndarray] = {
        "stem.weight": stemW,
        "stem.bias": stemB,
        "art_head.weight": np.ascontiguousarray(model.artHead.weight.detach().cpu().numpy().astype(np.float32)),
        "art_head.bias": np.ascontiguousarray((model.artHead.bias.detach().cpu().numpy() + artBiasOff).astype(np.float32)),
        "slur_head.weight": np.ascontiguousarray(model.slurHead.weight.detach().cpu().numpy().astype(np.float32)),
        "slur_head.bias": np.ascontiguousarray((model.slurHead.bias.detach().cpu().numpy() + slurBiasOff).astype(np.float32)),
        "meta_dilations": np.asarray(ART_PRIOR_DILATIONS, dtype=np.int32),
        "meta_art_temperature": np.asarray([artTemp], dtype=np.float32),
        "meta_slur_temperature": np.asarray([slurTemp], dtype=np.float32),
        "meta_art_log_priors": np.log(np.maximum(artPriors, 1e-6)).astype(np.float32),
        "meta_slur_log_priors": np.log(np.maximum(slurPriors, 1e-6)).astype(np.float32),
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
        "artF1": artF1,
        "slurF1": slurF1,
        "artTemp": artTemp,
        "slurTemp": slurTemp,
        "elapsedSec": round(time.perf_counter() - t0, 1),
    }
    print(f"[E-H8 DONE] {summary}", flush=True)
    return summary


if __name__ == "__main__":
    trainArticulationSlurTcn()
