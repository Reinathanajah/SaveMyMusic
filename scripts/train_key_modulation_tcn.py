"""Train, fold BatchNorm, and temperature-calibrate the CPU Key/Modulation Edge TCN (`Blok 3`)."""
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
from engine.structure.KeyDetector import _KS_MAJOR, _KS_MINOR, _MAJOR_FIFTHS, _MINOR_FIFTHS, _pearson
from engine.structure.NeuralKeyPrior import (
    DEFAULT_KEY_PRIOR_MODEL_PATH,
    KEY_PRIOR_DILATIONS,
    KEY_PRIOR_FEATURE_DIM,
    KEY_PRIOR_NUM_STATES,
    extractBarKeyFeatures,
)

STEP_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
HOLDOUT_TOKENS: tuple[str, ...] = (
    "bwv_846", "bwv_856", "bwv_866", "beethoven_14_3", "beethoven_piano_sonatas_14_3",
    "moonlight", "op_27_2", "pour_le_piano", "winter_wind", "25_11", "volodos",
    "turkish_march", "k331", "yuja", "bumblebee", "mozart_12_1", "mozart_12_2", "mozart_12_3",
    "mozart_piano_sonatas_12_", "k332", "ballades_1", "ballade_1", "op_23", "kissin",
)
CORPUS_ROOTS: tuple[Path, ...] = (
    ROOT / "data/external_corpus",
    ROOT / "data/external_corpus_scaled",
    ROOT / "data/reference_scores",
    ROOT / "data/blind_benchmarks",
)


def _fifthsAndModeToState(fifths: int, mode: str) -> int:
    f = max(-7, min(7, int(fifths)))
    isMin = mode.strip().lower() == "minor"
    pc = ((9 + 7 * f) if isMin else (7 * f)) % 12
    return (12 + pc) if isMin else pc


def _inferModeFromSegmentChroma(fifths: int, chroma: np.ndarray, bass: np.ndarray) -> str:
    majPc = (7 * int(fifths)) % 12
    minPc = (9 + 7 * int(fifths)) % 12
    cSum = float(np.sum(chroma))
    if cSum <= 1e-9:
        return "major"
    bSum = float(np.sum(bass))
    bNorm = (bass / bSum) if bSum > 1e-9 else np.zeros(12, dtype=np.float64)
    sMaj = _pearson(chroma, np.roll(_KS_MAJOR, majPc)) + 0.30 * float(bNorm[majPc])
    sMin = _pearson(chroma, np.roll(_KS_MINOR, minPc)) + 0.30 * float(bNorm[minPc])
    return "minor" if sMin > sMaj else "major"


def parseMusicxmlBarKeys(xmlPath: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Parse MusicXML into `(barChroma[M,12], barBass[M,12], stateIdx[M] in 0..23)`."""
    try:
        root = ET.parse(xmlPath).getroot()
    except (ET.ParseError, OSError):
        return None
    parts = root.findall("part")
    if not parts:
        return None
    nMeas = max(len(p.findall("measure")) for p in parts)
    if nMeas < 12:
        return None
    barChroma = np.zeros((nMeas, 12), dtype=np.float64)
    barBass = np.zeros((nMeas, 12), dtype=np.float64)
    rawFifths: list[int] = []
    rawModes: list[str] = []
    curFifths, curMode = 0, ""

    firstMeas = parts[0].findall("measure")
    for mIdx in range(nMeas):
        if mIdx < len(firstMeas):
            keyEl = firstMeas[mIdx].find("./attributes/key")
            if keyEl is not None and keyEl.findtext("fifths") is not None:
                curFifths = max(-7, min(7, int(keyEl.findtext("fifths") or "0")))
                curMode = (keyEl.findtext("mode") or "").strip().lower()
        rawFifths.append(curFifths)
        rawModes.append(curMode)

    for part in parts:
        curDiv = 24
        for mIdx, meas in enumerate(part.findall("measure")):
            if mIdx >= nMeas:
                break
            attr = meas.find("attributes")
            if attr is not None and attr.findtext("divisions"):
                curDiv = max(1, int(attr.findtext("divisions") or "24"))
            for note in meas.findall("note"):
                if note.find("rest") is not None or note.find("grace") is not None:
                    continue
                pEl = note.find("pitch")
                if pEl is None:
                    continue
                step = pEl.findtext("step") or ""
                if step not in STEP_PC:
                    continue
                midi = (int(pEl.findtext("octave") or "4") + 1) * 12 + STEP_PC[step] + int(float(pEl.findtext("alter") or "0"))
                if not (21 <= midi <= 108):
                    continue
                dur = max(0.05, min(2.0, float(int(note.findtext("duration") or "1")) / float(curDiv)))
                pc = midi % 12
                barChroma[mIdx, pc] += dur
                if midi <= 55 or (note.findtext("staff") or "") == "2":
                    barBass[mIdx, pc] += dur * (1.5 if midi <= 48 else 1.0)

    if int(np.sum(np.sum(barChroma, axis=1) > 1e-6)) < 10:
        return None
    states = np.zeros(nMeas, dtype=np.int64)
    segStart = 0
    while segStart < nMeas:
        fCur = rawFifths[segStart]
        segEnd = segStart + 1
        while segEnd < nMeas and rawFifths[segEnd] == fCur:
            segEnd += 1
        explicitModes = [m for m in rawModes[segStart:segEnd] if m in ("major", "minor")]
        if explicitModes:
            mode = explicitModes[0]
        else:
            mode = _inferModeFromSegmentChroma(
                fCur, np.sum(barChroma[segStart:segEnd], axis=0), np.sum(barBass[segStart:segEnd], axis=0),
            )
        states[segStart:segEnd] = _fifthsAndModeToState(fCur, mode)
        segStart = segEnd
    return barChroma, barBass, states


def _normWorkKey(fp: Path) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", fp.stem.lower()).strip("_")
    return re.sub(r"^(bach|chopin|liszt|mozart|mahler|extended_modern|beethoven|debussy|schubert|schumann|brahms|haydn|ravel|scriabin|prokofiev)_[0-9]+_", "", s)


def _contentFingerprint(chroma: np.ndarray) -> str:
    top = np.argmax(chroma[:32], axis=1).astype(np.uint8).tobytes()
    return hashlib.sha1(top + str(len(chroma) // 4).encode("ascii")).hexdigest()[:16]


def collectKeyDataset() -> tuple[list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray]]], list[str]]:
    holdoutFps: set[str] = set()
    holdoutNames: list[str] = []
    cands: list[tuple[Path, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
    for xr in CORPUS_ROOTS:
        if not xr.exists():
            continue
        for fp in sorted(list(xr.rglob("*.musicxml")) + list(xr.rglob("*.xml"))):
            parsed = parseMusicxmlBarKeys(fp)
            if parsed is None:
                continue
            sLow = str(fp).lower().replace("\\", "/")
            isHo = isTranskunHoldoutPath(str(fp)) or ("blind_benchmarks" in sLow)
            fprint = _contentFingerprint(parsed[0])
            if isHo:
                if fprint not in holdoutFps:
                    holdoutFps.add(fprint)
                    holdoutNames.append(fp.stem)
            else:
                cands.append((fp, parsed))
    byKey: dict[str, tuple[int, str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    seen: set[str] = set()
    for fp, parsed in cands:
        fprint = _contentFingerprint(parsed[0])
        if fprint in holdoutFps or fprint in seen:
            continue
        k = _normWorkKey(fp)
        n = int(parsed[0].shape[0])
        if k not in byKey or n > byKey[k][0]:
            byKey[k] = (n, f"{fp.parent.name}/{fp.stem}", parsed)
            seen.add(fprint)
    return sorted([(name, data) for _, name, data in byKey.values()], key=lambda x: x[0]), holdoutNames


def _transposeState(state: np.ndarray, shift: int) -> np.ndarray:
    isMin = state >= 12
    pc = (state % 12 + shift) % 12
    return np.where(isMin, 12 + pc, pc)


def _augmentKeyChunk(
    works: list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray]]],
    weights: np.ndarray,
    rng: np.random.Generator,
    chunkLen: int,
    augment: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idxA = int(rng.choice(len(works), p=weights))
    cA, bA, yA = works[idxA][1]
    if augment and rng.random() < 0.45 and len(cA) >= 16:
        idxB = int(rng.choice(len(works), p=weights))
        cB, bB, yB = works[idxB][1]
        cut = int(rng.integers(max(8, chunkLen // 4), max(9, (3 * chunkLen) // 4)))
        sA = int(rng.integers(0, max(1, len(cA) - min(cut, len(cA)) + 1)))
        sB = int(rng.integers(0, max(1, len(cB) - min(chunkLen - cut, len(cB)) + 1)))
        shA, shB = int(rng.integers(0, 12)), int(rng.integers(0, 12))
        cSegA, bSegA = np.roll(cA[sA : sA + cut], shA, axis=1), np.roll(bA[sA : sA + cut], shA, axis=1)
        ySegA = _transposeState(yA[sA : sA + cut], shA)
        rem = max(8, chunkLen - len(cSegA))
        cSegB, bSegB = np.roll(cB[sB : sB + rem], shB, axis=1), np.roll(bB[sB : sB + rem], shB, axis=1)
        ySegB = _transposeState(yB[sB : sB + rem], shB)
        c, b, y = np.vstack([cSegA, cSegB]), np.vstack([bSegA, bSegB]), np.concatenate([ySegA, ySegB])
    else:
        s0 = int(rng.integers(0, max(1, len(cA) - chunkLen + 1)))
        sh = int(rng.integers(0, 12)) if augment else 0
        c = np.roll(cA[s0 : s0 + chunkLen].copy(), sh, axis=1)
        b = np.roll(bA[s0 : s0 + chunkLen].copy(), sh, axis=1)
        y = _transposeState(yA[s0 : s0 + chunkLen].copy(), sh)
    if augment:
        if rng.random() < 0.65:
            chromNoise = rng.uniform(0.0, 0.22) * rng.random(c.shape) * np.maximum(0.1, c.mean(axis=1, keepdims=True))
            c = c + chromNoise
        if rng.random() < 0.35:
            b = b * rng.uniform(0.4, 1.4, size=(len(b), 1))
        if rng.random() < 0.20 and len(c) > 12:
            dropMask = rng.random(len(c)) < 0.06
            c[dropMask] = 0.0
            b[dropMask] = 0.0
    feats = extractBarKeyFeatures(c, b)
    modY = np.zeros(len(y), dtype=np.float32)
    if len(y) > 1:
        modY[1:] = (y[1:] != y[:-1]).astype(np.float32)
    valid = (np.sum(c, axis=1) > 1e-6).astype(np.float32)
    return feats, y.astype(np.int64), modY, valid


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


class KeyModTcnModel(nn.Module):
    def __init__(self, inCh: int = KEY_PRIOR_FEATURE_DIM, hid: int = 48, dilations: tuple[int, ...] = KEY_PRIOR_DILATIONS) -> None:
        super().__init__()
        self.stem = nn.Linear(inCh, hid)
        self.stemBn = nn.BatchNorm1d(hid)
        self.blocks = nn.ModuleList([DilatedTcnBlock(hid, d, dropout=0.08) for d in dilations])
        self.key_head = nn.Linear(hid, KEY_PRIOR_NUM_STATES)
        self.mod_head = nn.Linear(hid, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.relu(self.stemBn(self.stem(x).transpose(1, 2)))
        for blk in self.blocks:
            h = blk(h)
        ht = h.transpose(1, 2)
        return self.key_head(ht), self.mod_head(ht).squeeze(-1)


def _foldBnLinear(lin: nn.Linear, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return (lin.weight * s[:, None]).detach().cpu().float().contiguous(), ((lin.bias - bn.running_mean) * s + bn.bias).detach().cpu().float().contiguous()


def _foldBnConv(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return (conv.weight * s[:, None, None]).detach().cpu().float().contiguous(), ((conv.bias - bn.running_mean) * s + bn.bias).detach().cpu().float().contiguous()


def exportFoldedKeyTcn(model: KeyModTcnModel) -> dict[str, torch.Tensor]:
    model.eval()
    out: dict[str, torch.Tensor] = {}
    out["stem.weight"], out["stem.bias"] = _foldBnLinear(model.stem, model.stemBn)
    for idx, blk in enumerate(model.blocks):
        out[f"blocks.{idx}.dw.weight"], out[f"blocks.{idx}.dw.bias"] = _foldBnConv(blk.dw, blk.bn1)
        out[f"blocks.{idx}.pw.weight"], out[f"blocks.{idx}.pw.bias"] = _foldBnConv(blk.pw, blk.bn2)
    out["key_head.weight"] = model.key_head.weight.detach().cpu().float().contiguous()
    out["key_head.bias"] = model.key_head.bias.detach().cpu().float().contiguous()
    out["mod_head.weight"] = model.mod_head.weight.detach().cpu().float().contiguous()
    out["mod_head.bias"] = model.mod_head.bias.detach().cpu().float().contiguous()
    return out


def _calibrateSoftmaxTemp(logits: np.ndarray, targets: np.ndarray) -> float:
    logT = torch.zeros(1, requires_grad=True, dtype=torch.float64)
    lT = torch.from_numpy(logits.astype(np.float64))
    yT = torch.from_numpy(targets.astype(np.int64))
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.LBFGS([logT], lr=0.25, max_iter=50)
    def _closure() -> torch.Tensor:
        opt.zero_grad()
        loss = ce(lT / torch.exp(logT).clamp(0.25, 4.0), yT)
        loss.backward()
        return loss
    opt.step(_closure)
    return round(float(torch.exp(logT).clamp(0.25, 4.0).item()), 4)


def _calibrateBinaryTemp(logits: np.ndarray, targets: np.ndarray) -> float:
    logT = torch.zeros(1, requires_grad=True, dtype=torch.float64)
    lT = torch.from_numpy(logits.astype(np.float64))
    yT = torch.from_numpy(targets.astype(np.float64))
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS([logT], lr=0.25, max_iter=50)
    def _closure() -> torch.Tensor:
        opt.zero_grad()
        loss = bce(lT / torch.exp(logT).clamp(0.25, 4.0), yT)
        loss.backward()
        return loss
    opt.step(_closure)
    return round(float(torch.exp(logT).clamp(0.25, 4.0).item()), 4)


@torch.no_grad()
def _evalKeyWorks(model: KeyModTcnModel, valWorks: list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    kLogList, kTgtList, mLogList, mTgtList = [], [], [], []
    for _, (c, b, y) in valWorks:
        for sh in (0, 5, 7):
            cR, bR, yR = np.roll(c, sh, axis=1), np.roll(b, sh, axis=1), _transposeState(y, sh)
            feats = extractBarKeyFeatures(cR, bR)
            valid = np.sum(cR, axis=1) > 1e-6
            kLog, mLog = model(torch.from_numpy(feats[None, :, :]))
            kNp, mNp = kLog[0].numpy(), mLog[0].numpy()
            modY = np.zeros(len(yR), dtype=np.float32)
            if len(yR) > 1:
                modY[1:] = (yR[1:] != yR[:-1]).astype(np.float32)
            kLogList.append(kNp[valid])
            kTgtList.append(yR[valid])
            mLogList.append(mNp)
            mTgtList.append(modY)
    return np.vstack(kLogList), np.concatenate(kTgtList), np.concatenate(mLogList), np.concatenate(mTgtList)


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    works, holdouts = collectKeyDataset()
    print(f"[KeyMod TCN] Deduped non-holdout works={len(works)} ({sum(len(w[1][2]) for w in works):,} bars) | Holdouts excluded={len(holdouts)}", flush=True)
    if len(works) < 40:
        raise RuntimeError(f"Insufficient works for KeyMod TCN: {len(works)}")

    perm = rng.permutation(len(works))
    nVal = max(20, int(round(0.12 * len(works))))
    valIdx = set(int(i) for i in perm[:nVal])
    trainWorks = [works[i] for i in range(len(works)) if i not in valIdx]
    valWorks = [works[i] for i in range(len(works)) if i in valIdx]
    wLens = np.array([math.sqrt(float(len(w[1][2]))) for w in trainWorks], dtype=np.float64)
    wProbs = wLens / wLens.sum()

    model = KeyModTcnModel(inCh=KEY_PRIOR_FEATURE_DIM, hid=48, dilations=KEY_PRIOR_DILATIONS)
    nParams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    nEpochs, stepsPerEpoch, batchSize, chunkLen = 32, 70, 24, 96
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=nEpochs, eta_min=1e-4)
    ceRaw = nn.CrossEntropyLoss(reduction="none")
    bceRaw = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([12.0]))

    bestLoss = float("inf")
    bestState: dict[str, torch.Tensor] | None = None
    for ep in range(1, nEpochs + 1):
        model.train()
        for _ in range(stepsPerEpoch):
            xs = np.zeros((batchSize, chunkLen, KEY_PRIOR_FEATURE_DIM), dtype=np.float32)
            ky = np.zeros((batchSize, chunkLen), dtype=np.int64)
            my = np.zeros((batchSize, chunkLen), dtype=np.float32)
            vm = np.zeros((batchSize, chunkLen), dtype=np.float32)
            for bi in range(batchSize):
                f, y, m, v = _augmentKeyChunk(trainWorks, wProbs, rng, chunkLen, augment=True)
                k = min(chunkLen, len(f))
                xs[bi, :k], ky[bi, :k], my[bi, :k], vm[bi, :k] = f[:k], y[:k], m[:k], v[:k]
            opt.zero_grad(set_to_none=True)
            kLog, mLog = model(torch.from_numpy(xs))
            vmT = torch.from_numpy(vm)
            kLoss = (ceRaw(kLog.reshape(-1, KEY_PRIOR_NUM_STATES), torch.from_numpy(ky).reshape(-1)) * vmT.reshape(-1)).sum() / vmT.sum().clamp_min(1.0)
            mLoss = (bceRaw(mLog, torch.from_numpy(my)) * vmT).sum() / vmT.sum().clamp_min(1.0)
            loss = kLoss + 0.25 * mLoss
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite KeyMod TCN training loss at epoch {ep}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        vkLog, vkTgt, vmLog, vmTgt = _evalKeyWorks(model, valWorks)
        valCe = float(nn.CrossEntropyLoss()(torch.from_numpy(vkLog), torch.from_numpy(vkTgt)).item())
        valAcc = float(np.mean(np.argmax(vkLog, axis=1) == vkTgt))
        if valCe < bestLoss:
            bestLoss = valCe
            bestState = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 8, 16, 24, nEpochs):
            print(f"  ep {ep:2d}/{nEpochs} | val_ce={valCe:.4f} | val_acc={valAcc*100:.2f}% | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    assert bestState is not None
    model.load_state_dict(bestState)
    vkLog, vkTgt, vmLog, vmTgt = _evalKeyWorks(model, valWorks)
    kTemp = _calibrateSoftmaxTemp(vkLog, vkTgt)
    mTemp = _calibrateBinaryTemp(vmLog, vmTgt)
    valAcc = float(np.mean(np.argmax(vkLog, axis=1) == vkTgt))

    outPath = DEFAULT_KEY_PRIOR_MODEL_PATH
    outPath.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        exportFoldedKeyTcn(model),
        str(outPath),
        metadata={
            "architecture": "KeyModDilatedTCNFoldedBN",
            "in_ch": str(KEY_PRIOR_FEATURE_DIM),
            "hid": "48",
            "dilations": ",".join(str(d) for d in KEY_PRIOR_DILATIONS),
            "key_temperature": f"{kTemp:.4f}",
            "mod_temperature": f"{mTemp:.4f}",
            "default_local_lambda": "0.3500",
            "default_global_lambda": "0.2800",
            "val_acc": f"{valAcc:.5f}",
            "params": str(nParams),
        },
    )
    print(f"[KeyMod TCN Saved] {outPath} ({outPath.stat().st_size/1024:.1f} KB) | params={nParams:,} | T_key={kTemp} T_mod={mTemp} | val_acc={valAcc*100:.2f}% | {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
