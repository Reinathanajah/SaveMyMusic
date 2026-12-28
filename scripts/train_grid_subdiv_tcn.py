"""Train, fold BatchNorm, and temperature-calibrate the CPU Beat-Subdivision Grid Edge TCN (`Blok 3`)."""
from __future__ import annotations

import hashlib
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

from engine.conductor.NeuralGridPrior import (
    DEFAULT_GRID_PRIOR_MODEL_PATH,
    GRID_PRIOR_DILATIONS,
    GRID_PRIOR_FEATURE_DIM,
    extractBeatGridFeatures,
)
from engine.dna.CorpusCatalog import isHeldOutPath
from scripts.train_transkun_adapter import isTranskunHoldoutPath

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


def _classifyBeatGridLabel(fracs: list[float], tupletActuals: set[int]) -> int:
    """Map beat attacks + MusicXML actual-notes tuplet tags to `{0:1/16, 1:1/12, 2:1/24, 3:1/32}`."""
    if not fracs:
        return 0
    if any(a in (6, 12) for a in tupletActuals):
        return 2
    if 3 in tupletActuals:
        if len(fracs) >= 5:
            return 2
        return 1
    e16 = max(abs(f - round(f * 4.0) / 4.0) for f in fracs)
    e32 = max(abs(f - round(f * 8.0) / 8.0) for f in fracs)
    if len(fracs) >= 6 and e32 < 0.02 and e16 > 0.05:
        return 3
    if len(fracs) >= 5 and e16 > 0.04:
        e24 = max(abs(f - round(f * 6.0) / 6.0) for f in fracs)
        return 2 if e24 <= e32 else 3
    return 0


def parseMusicxmlBeatGrids(xmlPath: Path) -> list[tuple[list[list[float]], list[int], float]] | None:
    """Parse MusicXML per staff into `[(beatAttacks, beatLabels, baseBpm), ...]`."""
    try:
        root = ET.parse(xmlPath).getroot()
    except (ET.ParseError, OSError):
        return None
    parts = root.findall("part")
    if not parts:
        return None
    outStreams: list[tuple[list[list[float]], list[int], float]] = []
    for part in parts[:2]:
        curDiv = 24
        curBpm = 120.0
        beatOffset = 0
        byStaffBeat: dict[tuple[str, int], tuple[set[float], set[int]]] = {}
        for meas in part.findall("measure"):
            attr = meas.find("attributes")
            if attr is not None and attr.findtext("divisions"):
                curDiv = max(1, int(attr.findtext("divisions") or "24"))
            snd = meas.find(".//sound[@tempo]")
            if snd is not None and snd.get("tempo"):
                try:
                    val = float(snd.get("tempo") or "120")
                    if math.isfinite(val) and 25.0 <= val <= 320.0:
                        curBpm = val
                except ValueError:
                    curBpm = curBpm
            pos = maxPos = 0
            for ch in meas:
                if ch.tag == "backup":
                    pos = max(0, pos - int(ch.findtext("duration") or "0"))
                elif ch.tag == "forward":
                    pos += int(ch.findtext("duration") or "0")
                elif ch.tag == "note":
                    isChord = ch.find("chord") is not None
                    isGrace = ch.find("grace") is not None
                    dur = int(ch.findtext("duration") or "0")
                    if not isGrace and ch.find("rest") is None and ch.find("pitch") is not None:
                        tieStop = any(t.get("type") == "stop" for t in ch.findall("tie"))
                        if not tieStop:
                            st = ch.findtext("staff") or "1"
                            atkPos = max(0, pos - dur) if isChord else pos
                            bLocal = atkPos // curDiv
                            frac = float(atkPos % curDiv) / float(curDiv)
                            slot = byStaffBeat.setdefault((st, beatOffset + bLocal), (set(), set()))
                            slot[0].add(round(frac, 5))
                            tm = ch.find("time-modification/actual-notes")
                            if tm is not None and tm.text and tm.text.isdigit():
                                slot[1].add(int(tm.text))
                    if not isChord and not isGrace:
                        pos += dur
                        maxPos = max(maxPos, pos)
            beatOffset += max(1, int(math.ceil(maxPos / float(curDiv)))) if maxPos > 0 else 4
        if beatOffset < 24:
            continue
        staves = sorted({st for st, _ in byStaffBeat})
        for st in staves:
            attList: list[list[float]] = []
            labList: list[int] = []
            nonEmpty = 0
            for b in range(beatOffset):
                raw = byStaffBeat.get((st, b))
                if raw is None:
                    attList.append([])
                    labList.append(0)
                else:
                    sFracs = sorted(raw[0])
                    attList.append(sFracs)
                    labList.append(_classifyBeatGridLabel(sFracs, raw[1]))
                    nonEmpty += 1
            if nonEmpty >= 20:
                outStreams.append((attList, labList, curBpm))
    return outStreams if outStreams else None


def _normWorkKey(fp: Path) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", fp.stem.lower()).strip("_")
    return re.sub(r"^(bach|chopin|liszt|mozart|mahler|extended_modern|beethoven|debussy|schubert|schumann|brahms|haydn|ravel|scriabin|prokofiev)_[0-9]+_", "", s)


def _contentFingerprint(streams: list[tuple[list[list[float]], list[int], float]]) -> str:
    sig = bytes(min(15, len(a)) for a in streams[0][0][:48])
    return hashlib.sha1(sig + str(len(streams[0][0]) // 8).encode("ascii")).hexdigest()[:16]


def collectGridDataset() -> tuple[list[tuple[str, list[list[float]], list[int], float]], list[str]]:
    holdoutFps: set[str] = set()
    holdoutNames: list[str] = []
    cands: list[tuple[Path, list[tuple[list[list[float]], list[int], float]]]] = []
    for xr in CORPUS_ROOTS:
        if not xr.exists():
            continue
        for fp in sorted(list(xr.rglob("*.musicxml")) + list(xr.rglob("*.xml"))):
            parsed = parseMusicxmlBeatGrids(fp)
            if parsed is None:
                continue
            sLow = str(fp).lower().replace("\\", "/")
            isHo = isTranskunHoldoutPath(str(fp)) or ("blind_benchmarks" in sLow)
            fprint = _contentFingerprint(parsed)
            if isHo:
                if fprint not in holdoutFps:
                    holdoutFps.add(fprint)
                    holdoutNames.append(fp.stem)
            else:
                cands.append((fp, parsed))
    byKey: dict[str, tuple[int, str, list[tuple[list[list[float]], list[int], float]]]] = {}
    seen: set[str] = set()
    for fp, parsed in cands:
        fprint = _contentFingerprint(parsed)
        if fprint in holdoutFps or fprint in seen:
            continue
        k = _normWorkKey(fp)
        n = len(parsed[0][0])
        if k not in byKey or n > byKey[k][0]:
            byKey[k] = (n, f"{fp.parent.name}/{fp.stem}", parsed)
            seen.add(fprint)
    streamsOut: list[tuple[str, list[list[float]], list[int], float]] = []
    for _, name, parsed in sorted(byKey.values(), key=lambda x: x[1]):
        for sIdx, (att, lab, bpm) in enumerate(parsed):
            streamsOut.append((f"{name}#s{sIdx}", att, lab, bpm))
    return streamsOut, holdoutNames


def _augmentBeatAttacks(
    attSlice: list[list[float]],
    labSlice: list[int],
    baseBpm: float,
    rng: np.random.Generator,
    augment: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nB = len(attSlice)
    bpm = float(rng.uniform(45.0, 240.0)) if augment else float(baseBpm)
    baseSpb = 60.0 / bpm
    beatDurs = [baseSpb * (float(rng.uniform(0.84, 1.18)) if augment else 1.0) for _ in range(nB)]
    hopQuant = augment and (rng.random() < 0.70)
    hopSec = 1024.0 / 44100.0
    dropRate = float(rng.uniform(0.0, 0.42)) if (augment and rng.random() < 0.55) else 0.0
    jitterSec = float(rng.uniform(0.004, 0.018)) if augment else 0.0

    augAtt: list[list[float]] = []
    valid = np.zeros(nB, dtype=np.float32)
    for b in range(nB):
        spb = beatDurs[b]
        orig = attSlice[b]
        if not orig:
            augAtt.append([])
            continue
        cur: list[float] = []
        for f in orig:
            if dropRate > 0.0 and len(orig) >= 3 and rng.random() < dropRate:
                continue
            t = f * spb
            if jitterSec > 0.0:
                t += float(rng.normal(0.0, jitterSec))
            if hopQuant:
                t = round(t / hopSec) * hopSec
            fNew = float(np.clip(t / spb, 0.0, 0.995))
            cur.append(fNew)
        if not cur:
            cur = [orig[0]]
        cur.sort()
        dedup: list[float] = [cur[0]]
        for x in cur[1:]:
            if x - dedup[-1] > 0.025:
                dedup.append(x)
        augAtt.append(dedup)
        valid[b] = 1.0
    feats = extractBeatGridFeatures(augAtt, beatDurs, baseSpb)
    return feats, np.array(labSlice, dtype=np.int64), valid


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


class GridSubdivTcnModel(nn.Module):
    def __init__(self, inCh: int = GRID_PRIOR_FEATURE_DIM, hid: int = 48, dilations: tuple[int, ...] = GRID_PRIOR_DILATIONS) -> None:
        super().__init__()
        self.stem = nn.Linear(inCh, hid)
        self.stemBn = nn.BatchNorm1d(hid)
        self.blocks = nn.ModuleList([DilatedTcnBlock(hid, d, dropout=0.08) for d in dilations])
        self.head = nn.Linear(hid, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.stemBn(self.stem(x).transpose(1, 2)))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h.transpose(1, 2))


def _foldBnLinear(lin: nn.Linear, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return (lin.weight * s[:, None]).detach().cpu().float().contiguous(), ((lin.bias - bn.running_mean) * s + bn.bias).detach().cpu().float().contiguous()


def _foldBnConv(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return (conv.weight * s[:, None, None]).detach().cpu().float().contiguous(), ((conv.bias - bn.running_mean) * s + bn.bias).detach().cpu().float().contiguous()


def exportFoldedGridTcn(model: GridSubdivTcnModel) -> dict[str, torch.Tensor]:
    model.eval()
    out: dict[str, torch.Tensor] = {}
    out["stem.weight"], out["stem.bias"] = _foldBnLinear(model.stem, model.stemBn)
    for idx, blk in enumerate(model.blocks):
        out[f"blocks.{idx}.dw.weight"], out[f"blocks.{idx}.dw.bias"] = _foldBnConv(blk.dw, blk.bn1)
        out[f"blocks.{idx}.pw.weight"], out[f"blocks.{idx}.pw.bias"] = _foldBnConv(blk.pw, blk.bn2)
    out["head.weight"] = model.head.weight.detach().cpu().float().contiguous()
    out["head.bias"] = model.head.bias.detach().cpu().float().contiguous()
    return out


def _calibrateTemp(logits: np.ndarray, targets: np.ndarray) -> float:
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


@torch.no_grad()
def _evalGridStreams(model: GridSubdivTcnModel, valStreams: list[tuple[str, list[list[float]], list[int], float]]) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    rngEval = np.random.default_rng(777)
    logList, tgtList = [], []
    for _, att, lab, bpm in valStreams:
        for aug in (False, True):
            f, y, v = _augmentBeatAttacks(att, lab, bpm, rngEval, augment=aug)
            logits = model(torch.from_numpy(f[None, :, :]))[0].numpy()
            mask = v > 0.5
            if bool(np.any(mask)):
                logList.append(logits[mask])
                tgtList.append(y[mask])
    return np.vstack(logList), np.concatenate(tgtList)


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    streams, holdouts = collectGridDataset()
    print(f"[GridSubdiv TCN] Non-holdout streams={len(streams)} ({sum(len(s[1]) for s in streams):,} beats) | Holdouts excluded={len(holdouts)}", flush=True)
    if len(streams) < 40:
        raise RuntimeError(f"Insufficient streams for GridSubdiv TCN: {len(streams)}")

    perm = rng.permutation(len(streams))
    nVal = max(25, int(round(0.12 * len(streams))))
    valIdx = set(int(i) for i in perm[:nVal])
    trainStreams = [streams[i] for i in range(len(streams)) if i not in valIdx]
    valStreams = [streams[i] for i in range(len(streams)) if i in valIdx]

    counts = np.zeros(4, dtype=np.float64)
    streamWeights = np.zeros(len(trainStreams), dtype=np.float64)
    for idx, (_, _, lab, _) in enumerate(trainStreams):
        arr = np.array(lab, dtype=np.int64)
        for c in range(4):
            counts[c] += float(np.sum(arr == c))
        hasRare = bool(np.any(arr > 0))
        streamWeights[idx] = math.sqrt(float(len(arr))) * (2.5 if hasRare else 1.0)
    streamWeights /= streamWeights.sum()
    clsW = np.clip((counts.sum() / np.maximum(1.0, 4.0 * counts)) ** 0.35, 0.7, 3.0)
    print(f"[GridSubdiv TCN] Class counts={counts.astype(int).tolist()} | classWeights={np.round(clsW, 2).tolist()}", flush=True)

    model = GridSubdivTcnModel(inCh=GRID_PRIOR_FEATURE_DIM, hid=48, dilations=GRID_PRIOR_DILATIONS)
    nParams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    nEpochs, stepsPerEpoch, batchSize, chunkLen = 28, 70, 24, 128
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=nEpochs, eta_min=1e-4)
    ceRaw = nn.CrossEntropyLoss(weight=torch.tensor(clsW, dtype=torch.float32), reduction="none")

    bestLoss = float("inf")
    bestState: dict[str, torch.Tensor] | None = None
    for ep in range(1, nEpochs + 1):
        model.train()
        for _ in range(stepsPerEpoch):
            xs = np.zeros((batchSize, chunkLen, GRID_PRIOR_FEATURE_DIM), dtype=np.float32)
            ys = np.zeros((batchSize, chunkLen), dtype=np.int64)
            vm = np.zeros((batchSize, chunkLen), dtype=np.float32)
            idxs = rng.choice(len(trainStreams), size=batchSize, p=streamWeights)
            for bi, sIdx in enumerate(idxs):
                _, att, lab, bpm = trainStreams[int(sIdx)]
                s0 = int(rng.integers(0, max(1, len(att) - chunkLen + 1)))
                f, y, v = _augmentBeatAttacks(att[s0 : s0 + chunkLen], lab[s0 : s0 + chunkLen], bpm, rng, augment=True)
                k = min(chunkLen, len(f))
                xs[bi, :k], ys[bi, :k], vm[bi, :k] = f[:k], y[:k], v[:k]
            opt.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(xs))
            vmT = torch.from_numpy(vm).reshape(-1)
            loss = (ceRaw(logits.reshape(-1, 4), torch.from_numpy(ys).reshape(-1)) * vmT).sum() / vmT.sum().clamp_min(1.0)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite GridSubdiv TCN training loss at epoch {ep}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        vLog, vTgt = _evalGridStreams(model, valStreams)
        valCe = float(nn.CrossEntropyLoss()(torch.from_numpy(vLog), torch.from_numpy(vTgt)).item())
        valAcc = float(np.mean(np.argmax(vLog, axis=1) == vTgt))
        if valCe < bestLoss:
            bestLoss = valCe
            bestState = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 7, 14, 21, nEpochs):
            print(f"  ep {ep:2d}/{nEpochs} | val_ce={valCe:.4f} | val_acc={valAcc*100:.2f}% | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    assert bestState is not None
    model.load_state_dict(bestState)
    vLog, vTgt = _evalGridStreams(model, valStreams)
    temp = _calibrateTemp(vLog, vTgt)
    valAcc = float(np.mean(np.argmax(vLog, axis=1) == vTgt))

    outPath = DEFAULT_GRID_PRIOR_MODEL_PATH
    outPath.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        exportFoldedGridTcn(model),
        str(outPath),
        metadata={
            "architecture": "GridSubdivDilatedTCNFoldedBN",
            "in_ch": str(GRID_PRIOR_FEATURE_DIM),
            "hid": "48",
            "dilations": ",".join(str(d) for d in GRID_PRIOR_DILATIONS),
            "temperature": f"{temp:.4f}",
            "default_lambda": "0.0240",
            "val_acc": f"{valAcc:.5f}",
            "params": str(nParams),
        },
    )
    print(f"[GridSubdiv TCN Saved] {outPath} ({outPath.stat().st_size/1024:.1f} KB) | params={nParams:,} | T={temp} | val_acc={valAcc*100:.2f}% | {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
