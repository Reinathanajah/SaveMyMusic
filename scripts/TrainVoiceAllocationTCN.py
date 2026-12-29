"""Train, fold BatchNorm, and calibrate CPU Voice Allocation Dilated-TCN (`W4A-03 / E-H5`)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
import sys
import time
from typing import Any, cast
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from engine.calibration.NeuralVoicePrior import (
    DEFAULT_VOICE_PRIOR_MODEL_PATH,
    VOICE_PRIOR_DILATIONS,
    VOICE_PRIOR_FEATURE_DIM,
    extractVoiceNoteFeatures,
)
from scripts.TrainTranskunAdapter import isTranskunHoldoutPath

STEP_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
CORPUS_ROOTS: tuple[Path, ...] = (
    ROOT / "data/external_corpus",
    ROOT / "data/external_corpus_scaled",
    ROOT / "data/reference_scores",
    ROOT / "data/blind_benchmarks",
)


@dataclass(slots=True)
class _VoiceNote:
    midiPitch: int
    onsetSec: float
    offsetSec: float


def _parseXmlPitch(noteEl: ET.Element) -> int | None:
    pEl = noteEl.find("pitch")
    if pEl is None:
        return None
    step = pEl.findtext("step") or ""
    if step not in STEP_PC:
        return None
    midi = (int(pEl.findtext("octave") or "4") + 1) * 12 + STEP_PC[step] + int(float(pEl.findtext("alter") or "0"))
    return midi if 21 <= midi <= 108 else None


def parseMusicxmlVoiceStreams(
    xmlPath: Path,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] | None:
    """Parse MusicXML per staff into `(pitches, onsets, offsets, ySplit, yV2, baseBpm)` arrays."""
    try:
        root = ET.parse(xmlPath).getroot()
    except (ET.ParseError, OSError):
        return None
    parts = root.findall("part")
    if not parts:
        return None
    outStreams: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for part in parts[:2]:
        curDiv, curBpm, tBar = 24, 120.0, 0.0
        byStaff: dict[str, list[list[float | int | str]]] = {}
        openTies: dict[tuple[str, str, int], int] = {}
        for mIdx, meas in enumerate(part.findall("measure")):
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
            spb = 60.0 / curBpm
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
                    if not isGrace and ch.find("rest") is None:
                        midi = _parseXmlPitch(ch)
                        if midi is not None:
                            st = ch.findtext("staff") or "1"
                            vStr = ch.findtext("voice") or "1"
                            atkPos = max(0, pos - dur) if isChord else pos
                            t0 = tBar + (float(atkPos) / float(curDiv)) * spb
                            t1 = max(t0 + 0.03, t0 + (float(max(1, dur)) / float(curDiv)) * spb)
                            tieTypes = {t.get("type") for t in ch.findall("tie")}
                            tKey = (st, vStr, midi)
                            rows = byStaff.setdefault(st, [])
                            if "stop" in tieTypes and tKey in openTies:
                                orig = openTies[tKey]
                                rows[orig][2] = max(float(rows[orig][2]), t1)
                                if "start" not in tieTypes:
                                    openTies.pop(tKey, None)
                            elif "stop" not in tieTypes:
                                rIdx = len(rows)
                                rows.append([t0, midi, t1, vStr, mIdx])
                                if "start" in tieTypes:
                                    openTies[tKey] = rIdx
                    if not isChord and not isGrace:
                        pos += dur
                        maxPos = max(maxPos, pos)
            tBar += (float(max(curDiv, maxPos)) / float(curDiv)) * spb

        for st, rows in sorted(byStaff.items()):
            if len(rows) < 40:
                continue
            byMeasVoice: dict[tuple[int, str], list[int]] = {}
            for idx, r in enumerate(rows):
                byMeasVoice.setdefault((int(r[4]), str(r[3])), []).append(idx)
            measVoices: dict[int, list[str]] = {}
            for mIdx, vStr in byMeasVoice:
                measVoices.setdefault(mIdx, []).append(vStr)

            ySplit = np.zeros(len(rows), dtype=np.float32)
            yV2 = np.zeros(len(rows), dtype=np.float32)
            for mIdx, vList in measVoices.items():
                if len(vList) < 2:
                    continue
                voiceMeans = [
                    (float(np.mean([int(rows[i][1]) for i in byMeasVoice[(mIdx, v)]])), v)
                    for v in vList
                ]
                voiceMeans.sort(key=lambda x: -x[0])
                primaryV = voiceMeans[0][1]
                primNotes = [rows[i] for i in byMeasVoice[(mIdx, primaryV)]]
                secNotes = [rows[i] for v in vList if v != primaryV for i in byMeasVoice[(mIdx, v)]]
                hasOverlap = any(
                    float(a[0]) < float(b[2]) - 0.03 and float(b[0]) < float(a[2]) - 0.03
                    and (abs(float(a[0]) - float(b[0])) >= 0.06 or abs(float(a[2]) - float(b[2])) >= 0.06)
                    for a in primNotes
                    for b in secNotes
                )
                if not hasOverlap:
                    continue
                for v in vList:
                    isSec = v != primaryV
                    for i in byMeasVoice[(mIdx, v)]:
                        ySplit[i] = 1.0
                        if isSec:
                            yV2[i] = 1.0

            order = sorted(range(len(rows)), key=lambda i: (float(rows[i][0]), -int(rows[i][1])))
            pArr = np.asarray([int(rows[i][1]) for i in order], dtype=np.int32)
            onArr = np.asarray([float(rows[i][0]) for i in order], dtype=np.float64)
            offArr = np.asarray([float(rows[i][2]) for i in order], dtype=np.float64)
            outStreams.append((pArr, onArr, offArr, ySplit[order], yV2[order], curBpm))
    return outStreams if outStreams else None


def _normWorkKey(fp: Path) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", fp.stem.lower()).strip("_")
    return re.sub(
        r"^(bach|chopin|liszt|mozart|mahler|extended_modern|beethoven|debussy|schubert|schumann|brahms|haydn|ravel|scriabin|prokofiev)_[0-9]+_",
        "",
        s,
    )


def _contentFingerprint(streams: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]) -> str:
    sig = np.diff(streams[0][0][:48]).astype(np.int16).tobytes()
    return hashlib.sha1(sig + str(len(streams[0][0]) // 8).encode("ascii")).hexdigest()[:16]


def collectVoiceDataset() -> tuple[
    list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
    list[str],
]:
    holdoutFps: set[str] = set()
    holdoutNames: list[str] = []
    cands: list[tuple[Path, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]]] = []
    for xr in CORPUS_ROOTS:
        if not xr.exists():
            continue
        for fp in sorted(list(xr.rglob("*.musicxml")) + list(xr.rglob("*.xml"))):
            parsed = parseMusicxmlVoiceStreams(fp)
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
    byKey: dict[str, tuple[int, str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]]] = {}
    seen: set[str] = set()
    for fp, parsed in cands:
        fprint = _contentFingerprint(parsed)
        if fprint in holdoutFps or fprint in seen:
            continue
        k = _normWorkKey(fp)
        n = int(parsed[0][0].shape[0])
        if k not in byKey or n > byKey[k][0]:
            byKey[k] = (n, f"{fp.parent.name}/{fp.stem}", parsed)
            seen.add(fprint)
    out: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for _, name, parsed in sorted(byKey.values(), key=lambda x: x[1]):
        for sIdx, (p, on, off, ys, yv, bpm) in enumerate(parsed):
            out.append((f"{name}#s{sIdx}", p, on, off, ys, yv, bpm))
    return out, holdoutNames


def _injectHomophonicRestrikeNegatives(
    p: np.ndarray, on: np.ndarray, off: np.ndarray, ys: np.ndarray, yv: np.ndarray, spb: float, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize Kissin-B03-style homophonic restrike chords (upper released early, lower restruck -> 100% single-voice)."""
    baseP = int(rng.integers(50, 72))
    t0 = float(on[-1] + spb) if on.size else 0.0
    pList, onList, offList = [], [], []
    for k in range(4):
        tk = t0 + k * spb
        pList.extend([baseP + 9, baseP + 4, baseP])
        onList.extend([tk, tk + float(rng.uniform(0.0, 0.012)), tk + float(rng.uniform(0.0, 0.016))])
        offList.extend([tk + 0.45 * spb, tk + 1.05 * spb, tk + 1.05 * spb])
    nAdd = len(pList)
    return (
        np.concatenate([p, np.asarray(pList, dtype=np.int32)]),
        np.concatenate([on, np.asarray(onList, dtype=np.float64)]),
        np.concatenate([off, np.asarray(offList, dtype=np.float64)]),
        np.concatenate([ys, np.zeros(nAdd, dtype=np.float32)]),
        np.concatenate([yv, np.zeros(nAdd, dtype=np.float32)]),
    )


def _augmentVoiceChunk(
    p: np.ndarray, on: np.ndarray, off: np.ndarray, ys: np.ndarray, yv: np.ndarray,
    baseBpm: float, rng: np.random.Generator, chunkLen: int, augment: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(p.shape[0])
    s0 = int(rng.integers(0, max(1, n - chunkLen + 1))) if (augment and n > chunkLen) else 0
    s1 = min(n, s0 + chunkLen)
    pc, onc, offc, ysc, yvc = p[s0:s1].copy(), on[s0:s1].copy(), off[s0:s1].copy(), ys[s0:s1].copy(), yv[s0:s1].copy()
    scale = float(rng.uniform(0.65, 1.45)) if augment else 1.0
    effBpm = float(np.clip(baseBpm / scale, 45.0, 220.0))
    spb = 60.0 / effBpm
    tBase = float(onc[0]) if onc.size else 0.0
    durs = np.maximum(0.025, (offc - onc) * scale * (rng.uniform(0.82, 1.18, size=len(pc)) if augment else 1.0))
    onc = (onc - tBase) * scale + (rng.normal(0.0, 0.008, size=len(pc)) if augment else 0.0)
    onc = np.maximum(0.0, onc)
    offc = onc + durs
    if augment:
        legatoExt = np.where(ysc < 0.5, rng.uniform(0.0, 0.045, size=len(pc)), 0.0)
        offc = offc + legatoExt
        sh = int(rng.integers(-6, 7))
        pc = np.clip(pc + sh, 21, 108)
        if rng.random() < 0.25 and len(pc) <= chunkLen - 14:
            pc, onc, offc, ysc, yvc = _injectHomophonicRestrikeNegatives(pc, onc, offc, ysc, yvc, spb, rng)
    order = np.lexsort((-pc, onc))
    pc, onc, offc, ysc, yvc = pc[order], onc[order], offc[order], ysc[order], yvc[order]
    notes = [_VoiceNote(int(pc[i]), float(onc[i]), float(offc[i])) for i in range(len(pc))]
    effWin = min(0.045, 0.5 * (spb / 8.0))
    feats = extractVoiceNoteFeatures(cast(Any, notes), effChordWindow=effWin, localSpb=spb)
    return feats, ysc, yvc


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


class VoiceAllocationTcnModel(nn.Module):
    def __init__(
        self,
        inCh: int = VOICE_PRIOR_FEATURE_DIM,
        hid: int = 52,
        dilations: tuple[int, ...] = VOICE_PRIOR_DILATIONS,
    ) -> None:
        super().__init__()
        self.stem = nn.Linear(inCh, hid)
        self.stemBn = nn.BatchNorm1d(hid)
        self.blocks = nn.ModuleList([DilatedTcnBlock(hid, d, dropout=0.08) for d in dilations])
        self.splitHead = nn.Linear(hid, 1)
        self.v2Head = nn.Linear(hid, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.relu(self.stemBn(self.stem(x).transpose(1, 2)))
        for blk in self.blocks:
            h = blk(h)
        ht = h.transpose(1, 2)
        return self.splitHead(ht).squeeze(-1), self.v2Head(ht).squeeze(-1)


def _foldBnLinear(lin: nn.Linear, bn: nn.BatchNorm1d) -> tuple[np.ndarray, np.ndarray]:
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = (lin.weight * s[:, None]).detach().cpu().numpy().astype(np.float32)
    b = ((lin.bias - bn.running_mean) * s + bn.bias).detach().cpu().numpy().astype(np.float32)
    return np.ascontiguousarray(w), np.ascontiguousarray(b)


def _foldBnConv(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[np.ndarray, np.ndarray]:
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = (conv.weight * s[:, None, None]).detach().cpu().numpy().astype(np.float32)
    b = ((conv.bias - bn.running_mean) * s + bn.bias).detach().cpu().numpy().astype(np.float32)
    return np.ascontiguousarray(w), np.ascontiguousarray(b)


def exportFoldedVoiceTcn(model: VoiceAllocationTcnModel) -> dict[str, np.ndarray]:
    model.eval()
    out: dict[str, np.ndarray] = {}
    out["stem.weight"], out["stem.bias"] = _foldBnLinear(model.stem, model.stemBn)
    for idx, blk in enumerate(model.blocks):
        assert isinstance(blk, DilatedTcnBlock)
        out[f"blocks.{idx}.dw.weight"], out[f"blocks.{idx}.dw.bias"] = _foldBnConv(blk.dw, blk.bn1)
        out[f"blocks.{idx}.pw.weight"], out[f"blocks.{idx}.pw.bias"] = _foldBnConv(blk.pw, blk.bn2)
    out["split_head.weight"] = np.ascontiguousarray(model.splitHead.weight.detach().cpu().numpy().astype(np.float32))
    out["split_head.bias"] = np.ascontiguousarray(model.splitHead.bias.detach().cpu().numpy().astype(np.float32))
    out["v2_head.weight"] = np.ascontiguousarray(model.v2Head.weight.detach().cpu().numpy().astype(np.float32))
    out["v2_head.bias"] = np.ascontiguousarray(model.v2Head.bias.detach().cpu().numpy().astype(np.float32))
    return out


def _calibrateBinaryTempAndBias(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    logT = torch.zeros(1, requires_grad=True, dtype=torch.float64)
    bias = torch.zeros(1, requires_grad=True, dtype=torch.float64)
    lT = torch.from_numpy(logits.astype(np.float64))
    yT = torch.from_numpy(targets.astype(np.float64))
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS([logT, bias], lr=0.25, max_iter=50)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        loss = bce((lT + bias) / torch.exp(logT).clamp(0.25, 4.0), yT)
        loss.backward()
        return loss

    opt.step(_closure)
    return round(float(torch.exp(logT).clamp(0.25, 4.0).item()), 4), float(bias.detach().item())


@torch.no_grad()
def _evalVoiceChunks(
    model: VoiceAllocationTcnModel,
    valChunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    sLogs, vLogs, sTgts, vTgts = [], [], [], []
    for f, ys, yv in valChunks:
        sl, vl = model(torch.from_numpy(f[None, :, :]))
        sLogs.append(sl[0].numpy())
        vLogs.append(vl[0].numpy())
        sTgts.append(ys)
        vTgts.append(yv)
    return np.concatenate(sLogs), np.concatenate(vLogs), np.concatenate(sTgts), np.concatenate(vTgts)


def _binF1(probs: np.ndarray, tgts: np.ndarray) -> float:
    pred = probs >= 0.5
    pos = tgts >= 0.5
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & (~pos)))
    fn = int(np.sum((~pred) & pos))
    return (2.0 * tp) / max(1, 2 * tp + fp + fn)


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(5051)
    rng = np.random.default_rng(5051)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    streams, holdouts = collectVoiceDataset()
    pieces = sorted({s[0].split("#s")[0] for s in streams})
    print(
        f"[VoiceAllocation TCN E-H5] Non-holdout pieces={len(pieces)}, streams={len(streams)} | Holdouts excluded={len(holdouts)}",
        flush=True,
    )
    if len(pieces) < 30:
        raise RuntimeError(f"Insufficient pieces for VoiceAllocation TCN: {len(pieces)}")

    perm = rng.permutation(len(pieces))
    nValPieces = max(20, int(round(0.12 * len(pieces))))
    valPieces = {pieces[int(i)] for i in perm[:nValPieces]}
    trainStreams = [s for s in streams if s[0].split("#s")[0] not in valPieces]
    valStreams = [s for s in streams if s[0].split("#s")[0] in valPieces]
    assert not ({s[0].split("#s")[0] for s in trainStreams} & {s[0].split("#s")[0] for s in valStreams}), "Work-level split leakage!"

    sWeights = np.zeros(len(trainStreams), dtype=np.float64)
    for i, (_, _, _, _, ys, _, _) in enumerate(trainStreams):
        hasPoly = float(np.mean(ys)) > 0.02
        sWeights[i] = math.sqrt(float(len(ys))) * (2.5 if hasPoly else 1.0)
    sWeights /= sWeights.sum()

    rngVal = np.random.default_rng(888)
    valChunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for _, p, on, off, ys, yv, bpm in valStreams:
        for aug in (False, True):
            f, yS, yV = _augmentVoiceChunk(p, on, off, ys, yv, bpm, rngVal, chunkLen=384, augment=aug)
            if len(yS) >= 24:
                valChunks.append((f, yS, yV))

    model = VoiceAllocationTcnModel(inCh=VOICE_PRIOR_FEATURE_DIM, hid=52, dilations=VOICE_PRIOR_DILATIONS)
    nParams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    nEpochs, stepsPerEpoch, batchSize, chunkLen = 28, 65, 20, 224
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=nEpochs, eta_min=1e-4)
    bceSplit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.8]), reduction="none")
    bceV2 = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.4]), reduction="none")

    bestLoss = float("inf")
    bestState: dict[str, torch.Tensor] | None = None
    for ep in range(1, nEpochs + 1):
        model.train()
        for _ in range(stepsPerEpoch):
            xs = np.zeros((batchSize, chunkLen, VOICE_PRIOR_FEATURE_DIM), dtype=np.float32)
            yS = np.zeros((batchSize, chunkLen), dtype=np.float32)
            yV = np.zeros((batchSize, chunkLen), dtype=np.float32)
            vm = np.zeros((batchSize, chunkLen), dtype=np.float32)
            idxs = rng.choice(len(trainStreams), size=batchSize, p=sWeights)
            for bi, sIdx in enumerate(idxs):
                _, p, on, off, ys, yv, bpm = trainStreams[int(sIdx)]
                f, ysC, yvC = _augmentVoiceChunk(p, on, off, ys, yv, bpm, rng, chunkLen=chunkLen, augment=True)
                k = min(chunkLen, len(f))
                xs[bi, :k], yS[bi, :k], yV[bi, :k], vm[bi, :k] = f[:k], ysC[:k], yvC[:k], 1.0
            opt.zero_grad(set_to_none=True)
            sLog, vLog = model(torch.from_numpy(xs))
            vmT = torch.from_numpy(vm)
            denom = vmT.sum().clamp_min(1.0)
            loss = (
                (bceSplit(sLog, torch.from_numpy(yS)) * vmT).sum()
                + (bceV2(vLog, torch.from_numpy(yV)) * vmT).sum()
            ) / denom
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite VoiceAllocation TCN loss at epoch {ep}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        sL, vL, sY, vY = _evalVoiceChunks(model, valChunks)
        valLoss = float(
            nn.BCEWithLogitsLoss()(torch.from_numpy(sL), torch.from_numpy(sY)).item()
            + nn.BCEWithLogitsLoss()(torch.from_numpy(vL), torch.from_numpy(vY)).item()
        )
        if valLoss < bestLoss:
            bestLoss = valLoss
            bestState = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, nEpochs):
            sp = 1.0 / (1.0 + np.exp(-np.clip(sL, -30, 30)))
            vp = 1.0 / (1.0 + np.exp(-np.clip(vL, -30, 30)))
            print(
                f"  ep {ep:2d}/{nEpochs} | val_bce={valLoss:.4f} | split_f1={_binF1(sp, sY):.3f} | "
                f"v2_f1={_binF1(vp, vY):.3f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    assert bestState is not None
    model.load_state_dict(bestState)
    sL, vL, sY, vY = _evalVoiceChunks(model, valChunks)
    sTemp, sBias = _calibrateBinaryTempAndBias(sL, sY)
    vTemp, vBias = _calibrateBinaryTempAndBias(vL, vY)
    with torch.no_grad():
        model.splitHead.bias.add_(float(sBias))
        model.v2Head.bias.add_(float(vBias))
    sProb = 1.0 / (1.0 + np.exp(-np.clip((sL + sBias) / sTemp, -30, 30)))
    vProb = 1.0 / (1.0 + np.exp(-np.clip((vL + vBias) / vTemp, -30, 30)))
    sAcc = float(np.mean((sProb >= 0.5) == (sY >= 0.5)))
    vAcc = float(np.mean((vProb >= 0.5) == (vY >= 0.5)))
    print(
        f"[VoiceAllocation TCN Calib] sT={sTemp} vT={vTemp} | split_acc={sAcc*100:.2f}% (f1={_binF1(sProb, sY):.3f}) | "
        f"v2_acc={vAcc*100:.2f}% (f1={_binF1(vProb, vY):.3f})",
        flush=True,
    )

    outPath = DEFAULT_VOICE_PRIOR_MODEL_PATH
    outPath.parent.mkdir(parents=True, exist_ok=True)
    payload = exportFoldedVoiceTcn(model)
    payload["meta_dilations"] = np.asarray(VOICE_PRIOR_DILATIONS, dtype=np.int32)
    payload["meta_split_temperature"] = np.asarray([sTemp], dtype=np.float32)
    payload["meta_v2_temperature"] = np.asarray([vTemp], dtype=np.float32)
    payload["meta_split_acc"] = np.asarray([sAcc], dtype=np.float32)
    payload["meta_v2_acc"] = np.asarray([vAcc], dtype=np.float32)
    payload["meta_params"] = np.asarray([nParams], dtype=np.int32)
    np.savez(str(outPath), **payload)
    if outPath.stat().st_size >= 80 * 1024:
        np.savez_compressed(str(outPath), **payload)
    print(
        f"[VoiceAllocation TCN Saved] {outPath} ({outPath.stat().st_size/1024:.1f} KB) | "
        f"params={nParams:,} | {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
