"""Train, fold BatchNorm, and calibrate CPU Ornament & Cadenza Dilated-TCN (`W4A-02 / E-H4`)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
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

from engine.conductor.NeuralOrnamentPrior import (
    DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
    ORNAMENT_PRIOR_DILATIONS,
    ORNAMENT_PRIOR_FEATURE_DIM,
    extractOrnamentStageFeatures,
)
from scripts._TcnTrainCommon import (
    CORPUS_ROOTS,
    DilatedTcnBlock,
    calibrateMulticlassTempAndBias,
    foldBnConvNumpy,
    foldBnLinearNumpy,
    formatPerClassF1,
    normWorkKey,
    parseXmlPitch,
    readMusicxmlRoot,
)
from scripts.TrainTranskunAdapter import isTranskunHoldoutPath


@dataclass(slots=True)
class _StageNote:
    midiPitch: int
    onsetSec: float
    offsetSec: float
    velocity: int


def parseMusicxmlOrnamentStreams(
    xmlPath: Path,
) -> list[tuple[list[tuple[float, list[int], int]], list[tuple[int, float, float]], float]] | None:
    """Parse MusicXML/MXL per staff into `(rawEvents[(absQ, pitches, label)], barBoundsQ, baseBpm)`."""
    root = readMusicxmlRoot(xmlPath)
    if root is None:
        return None
    parts = root.findall("part")
    if not parts:
        return None
    outStreams: list[tuple[list[tuple[float, list[int], int]], list[tuple[int, float, float]], float]] = []
    for part in parts[:2]:
        curDiv = 24
        curBpm = 120.0
        curQPerBar = 4.0
        barStartQ = 0.0
        barBoundsQ: list[tuple[int, float, float]] = []
        staffEvents: dict[str, list[tuple[float, int, int]]] = {}
        for mIdx, meas in enumerate(part.findall("measure")):
            bNum = mIdx + 1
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
                val = float(snd.get("tempo") or "120")
                if math.isfinite(val) and 25.0 <= val <= 320.0:
                    curBpm = val
            pos = 0
            maxPos = 0
            pendingGraces: dict[str, list[int]] = {}
            for ch in meas:
                if ch.tag == "backup":
                    pos = max(0, pos - int(ch.findtext("duration") or "0"))
                elif ch.tag == "forward":
                    pos += int(ch.findtext("duration") or "0")
                elif ch.tag == "note":
                    isChord = ch.find("chord") is not None
                    isGrace = ch.find("grace") is not None
                    dur = int(ch.findtext("duration") or "0")
                    if ch.find("rest") is None:
                        midi = parseXmlPitch(ch)
                        tieStop = any(t.get("type") == "stop" for t in ch.findall("tie"))
                        if midi is not None and not tieStop:
                            st = ch.findtext("staff") or "1"
                            if isGrace:
                                pendingGraces.setdefault(st, []).append(midi)
                            else:
                                atkPos = max(0, pos - dur) if isChord else pos
                                absQ = barStartQ + (float(atkPos) / float(curDiv))
                                if st in pendingGraces:
                                    gPitches = pendingGraces.pop(st)
                                    nG = len(gPitches)
                                    for gi, gp in enumerate(gPitches):
                                        gQ = max(barStartQ - 0.15, absQ - 0.08 * float(nG - gi))
                                        staffEvents.setdefault(st, []).append((gQ, gp, 1))
                                hasArp = ch.find("./notations/arpeggiate") is not None
                                hasTrill = (
                                    ch.find("./notations/ornaments/trill-mark") is not None
                                    or ch.find("./notations/ornaments/tremolo") is not None
                                )
                                hasMordTurn = any(
                                    ch.find(f"./notations/ornaments/{tag}") is not None
                                    for tag in ("mordent", "inverted-mordent", "turn", "inverted-turn")
                                )
                                typeEl = ch.find("type")
                                isCue = typeEl is not None and typeEl.attrib.get("size") == "cue"
                                if isCue:
                                    lbl = 3
                                elif hasTrill:
                                    lbl = 4
                                elif hasMordTurn:
                                    lbl = 5
                                elif hasArp:
                                    lbl = 2
                                else:
                                    lbl = 0
                                staffEvents.setdefault(st, []).append((absQ, midi, lbl))
                    if not isChord and not isGrace:
                        pos += dur
                        maxPos = max(maxPos, pos)
            barQ = max(0.25, (float(maxPos) / float(curDiv)) if maxPos > 0 else curQPerBar)
            barBoundsQ.append((bNum, barStartQ, barStartQ + barQ))
            barStartQ += barQ

        for st, rawList in sorted(staffEvents.items()):
            if len(rawList) < 32:
                continue
            byTime: dict[tuple[int, int], list[int]] = {}
            for absQ, pitch, lbl in rawList:
                key = (int(round(absQ * 96.0)), lbl)
                byTime.setdefault(key, []).append(pitch)
            grouped: list[tuple[float, list[int], int]] = []
            for (qKey, lbl), ps in sorted(byTime.items()):
                grouped.append((float(qKey) / 96.0, sorted(set(ps)), lbl))
            if len(grouped) >= 24:
                outStreams.append((grouped, barBoundsQ, curBpm))
    return outStreams if outStreams else None


def _contentFingerprint(streams: list[tuple[list[tuple[float, list[int], int]], list[tuple[int, float, float]], float]]) -> str:
    ps = [ev[1][-1] for ev in streams[0][0][:48]]
    sig = np.diff(np.asarray(ps, dtype=np.int16)).tobytes() if len(ps) >= 2 else b""
    return hashlib.sha1(sig + str(len(streams[0][0]) // 8).encode("ascii")).hexdigest()[:16]


def collectOrnamentDataset() -> tuple[
    list[tuple[str, list[tuple[float, list[int], int]], list[tuple[int, float, float]], float]],
    list[str],
]:
    holdoutFps: set[str] = set()
    holdoutNames: list[str] = []
    cands: list[tuple[Path, list[tuple[list[tuple[float, list[int], int]], list[tuple[int, float, float]], float]]]] = []
    for xr in CORPUS_ROOTS:
        if not xr.exists():
            continue
        for fp in sorted(list(xr.rglob("*.musicxml")) + list(xr.rglob("*.xml")) + list(xr.rglob("*.mxl"))):
            parsed = parseMusicxmlOrnamentStreams(fp)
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
    byKey: dict[str, tuple[int, str, list[tuple[list[tuple[float, list[int], int]], list[tuple[int, float, float]], float]]]] = {}
    seen: set[str] = set()
    for fp, parsed in cands:
        fprint = _contentFingerprint(parsed)
        if fprint in holdoutFps or fprint in seen:
            continue
        k = normWorkKey(fp)
        n = len(parsed[0][0])
        if k not in byKey or n > byKey[k][0]:
            byKey[k] = (n, f"{fp.parent.name}/{fp.stem}", parsed)
            seen.add(fprint)
    out: list[tuple[str, list[tuple[float, list[int], int]], list[tuple[int, float, float]], float]] = []
    for _, name, parsed in sorted(byKey.values(), key=lambda x: x[1]):
        for sIdx, (ev, bnds, bpm) in enumerate(parsed):
            out.append((f"{name}#s{sIdx}", ev, bnds, bpm))
    return out, holdoutNames


def _synthesizeOrnamentStageSequence(
    events: list[tuple[float, list[int], int]],
    barBoundsQ: list[tuple[int, float, float]],
    baseBpm: float,
    rng: np.random.Generator,
    augment: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Realize score ornament events into performed inter-onset stages with realistic graces, rolls, & free cadenzas."""
    bpm = float(rng.uniform(55.0, 210.0)) if augment else float(baseBpm)
    spb = 60.0 / bpm
    pShift = int(rng.integers(-6, 7)) if augment else 0
    injectCad = augment and (rng.random() < 0.25) and len(events) >= 36
    cadInsertIdx = int(rng.integers(10, max(11, len(events) - 16))) if injectCad else -1
    injectGrace = augment and (rng.random() < 0.40)
    inject2StageNeg = augment and (rng.random() < 0.30)

    notes: list[_StageNote] = []
    stages: list[list[int]] = []
    labels: list[int] = []
    tShift = 0.0
    cadOnsetQ = -1.0
    q0 = events[0][0] if events else 0.0
    qEnd = events[-1][0] if events else q0 + 4.0

    for idx, (absQ, pitches, lbl) in enumerate(events):
        tSec = max(0.0, (absQ - q0) * spb + tShift)
        if augment:
            tSec = max(0.0, tSec + float(rng.normal(0.0, 0.006)))
        ps = [max(21, min(108, p + pShift)) for p in pitches]

        if idx == cadInsertIdx:
            cadOnsetQ = absQ
            nCad = int(rng.integers(16, 30))
            cadStep = float(rng.uniform(0.032, 0.068))
            baseP = int(rng.integers(58, 78))
            zigzag = bool(rng.random() < 0.55)
            direction = 1 if rng.random() < 0.5 else -1
            for ck in range(nCad):
                if zigzag:
                    pC = max(28, min(102, baseP + direction * (ck // 2) * 2 + (3 if ck % 2 == 0 else -1)))
                else:
                    pC = max(28, min(102, baseP + direction * ck))
                tC = tSec + ck * cadStep
                nIdx = len(notes)
                notes.append(_StageNote(pC, tC, tC + 0.05, int(rng.integers(72, 96))))
                stages.append([nIdx])
                labels.append(3)
            tShift += max(0.0, nCad * cadStep - 0.5 * spb)
            tSec = max(0.0, (absQ - q0) * spb + tShift)

        if lbl == 4 or (augment and lbl == 0 and len(ps) == 1 and idx + 1 < len(events) and ((events[idx + 1][0] - absQ) * spb) >= 0.45 and rng.random() < 0.025):
            # Realize trill / tremolo into 6-12 rapid alternating stages
            spanAvail = ((events[idx + 1][0] - absQ) * spb) if idx + 1 < len(events) else (0.75 * spb)
            nOsc = int(rng.integers(6, 13))
            oscStep = min(0.082, max(0.032, (spanAvail * 0.90) / float(nOsc)))
            isWideTrem = bool(rng.random() < 0.25)
            auxDelta = int(rng.choice([3, 4, 5, 7, 12])) if isWideTrem else int(rng.choice([1, 2]))
            pMain = ps[-1]
            pAux = max(21, min(108, pMain + auxDelta))
            for oj in range(nOsc):
                tO = tSec + oj * oscStep
                pO = pMain if (oj % 2 == 0) else pAux
                nIdx = len(notes)
                notes.append(_StageNote(pO, tO, tO + oscStep * 0.92, int(rng.integers(68, 92))))
                stages.append([nIdx])
                labels.append(4)
            continue

        if lbl == 5 or (augment and lbl == 0 and len(ps) == 1 and idx + 1 < len(events) and ((events[idx + 1][0] - absQ) * spb) >= 0.35 and rng.random() < 0.02):
            # Realize mordent (A->B->A) or turn (A+s->A->A-s->A) into performed rapid neighbor stages
            pMain = ps[-1]
            isTurn = bool(rng.random() < 0.35)
            dtM = float(rng.uniform(0.028, min(0.068, 0.16 * spb)))
            if isTurn:
                upS = int(rng.choice([1, 2]))
                dnS = int(rng.choice([1, 2]))
                seqPs = [min(108, pMain + upS), pMain, max(21, pMain - dnS), pMain]
            else:
                stepS = int(rng.choice([-2, -1, 1, 2]))
                seqPs = [pMain, max(21, min(108, pMain + stepS)), pMain]
            for mj, mp in enumerate(seqPs):
                tM = tSec + mj * dtM
                dM = dtM * 0.92 if mj < len(seqPs) - 1 else float(rng.uniform(0.20, 0.55))
                nIdx = len(notes)
                notes.append(_StageNote(mp, tM, tM + dM, int(rng.integers(70, 92))))
                stages.append([nIdx])
                labels.append(5)
            continue

        if lbl == 1:
            gVel = int(rng.integers(62, 82))
            nIdx = len(notes)
            notes.append(_StageNote(ps[0], tSec, tSec + float(rng.uniform(0.04, 0.28)), gVel))
            stages.append([nIdx])
            labels.append(1)
            continue

        if lbl == 2 and len(ps) >= 3:
            stepDt = float(rng.uniform(0.024, 0.052))
            rollPs = ps if rng.random() < 0.85 else list(reversed(ps))
            for rj, rp in enumerate(rollPs[:6]):
                nIdx = len(notes)
                tR = tSec + rj * stepDt
                notes.append(_StageNote(rp, tR, tR + float(rng.uniform(0.25, 0.90)), int(rng.integers(72, 92))))
                stages.append([nIdx])
                labels.append(2)
            continue

        if injectGrace and lbl == 0 and idx > 2 and idx + 2 < len(events) and rng.random() < 0.035:
            prevDt = (absQ - events[idx - 1][0]) * spb
            nextDt = (events[idx + 1][0] - absQ) * spb
            if prevDt >= max(0.18, 0.36 * spb) and nextDt >= max(0.18, 0.36 * spb):
                step = int(rng.choice([-2, -1, 1, 2]))
                gp = max(21, min(108, ps[-1] + step))
                gDt = float(rng.uniform(0.018, min(0.072, 0.18 * spb)))
                hVel = int(rng.integers(76, 94))
                gVel = max(40, int(round(hVel * float(rng.uniform(0.65, 1.02)))))
                gIdx = len(notes)
                notes.append(_StageNote(gp, max(0.0, tSec - gDt), tSec + float(rng.uniform(0.05, 0.28)), gVel))
                stages.append([gIdx])
                labels.append(1)

        if inject2StageNeg and lbl == 0 and len(ps) >= 3 and (ps[-1] - ps[0]) >= 12 and rng.random() < 0.12:
            st1, st2 = ps[:-1], [ps[-1]]
            dt2 = float(rng.uniform(0.018, 0.048))
            id1 = []
            for p in st1:
                id1.append(len(notes))
                notes.append(_StageNote(p, tSec, tSec + 0.35, 80))
            stages.append(id1)
            labels.append(0)
            id2 = len(notes)
            notes.append(_StageNote(st2[0], tSec + dt2, tSec + dt2 + 0.35, 84))
            stages.append([id2])
            labels.append(0)
            continue

        stIds = []
        vel = int(rng.integers(68, 94))
        for p in ps:
            stIds.append(len(notes))
            notes.append(_StageNote(p, tSec, tSec + float(rng.uniform(0.12, 0.65)), vel))
        stages.append(stIds)
        labels.append(3 if lbl == 3 else 0)

    order = sorted(range(len(stages)), key=lambda k: notes[stages[k][0]].onsetSec)
    stages = [stages[k] for k in order]
    labels = [labels[k] for k in order]
    tEnd = (notes[stages[-1][0]].onsetSec + 1.0) if stages else 4.0
    bts = [round(k * spb, 4) for k in range(int(math.ceil(tEnd / spb)) + 2)]
    bndsSec: list[tuple[int, float, float]] = []
    for bn, s, e in barBoundsQ:
        if e < q0 - 0.1 or s > qEnd + 0.1:
            continue
        shS = tShift if (cadOnsetQ >= 0.0 and s > cadOnsetQ) else 0.0
        shE = tShift if (cadOnsetQ >= 0.0 and e >= cadOnsetQ) else 0.0
        sSec = max(0.0, (s - q0) * spb + shS)
        eSec = max(sSec + 0.25, (e - q0) * spb + shE)
        bndsSec.append((bn, sSec, eSec))
    feats = extractOrnamentStageFeatures(cast(Any, notes), stages, bts, bndsSec, spb)
    return feats, np.asarray(labels, dtype=np.int64)


class OrnamentCadenzaTcnModel(nn.Module):
    def __init__(
        self,
        inCh: int = ORNAMENT_PRIOR_FEATURE_DIM,
        hid: int = 52,
        dilations: tuple[int, ...] = ORNAMENT_PRIOR_DILATIONS,
    ) -> None:
        super().__init__()
        self.stem = nn.Linear(inCh, hid)
        self.stemBn = nn.BatchNorm1d(hid)
        self.blocks = nn.ModuleList([DilatedTcnBlock(hid, d, dropout=0.08) for d in dilations])
        self.head = nn.Linear(hid, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.stemBn(self.stem(x).transpose(1, 2)))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h.transpose(1, 2))


def exportFoldedOrnamentTcn(model: OrnamentCadenzaTcnModel) -> dict[str, np.ndarray]:
    model.eval()
    out: dict[str, np.ndarray] = {}
    out["stem.weight"], out["stem.bias"] = foldBnLinearNumpy(model.stem, model.stemBn)
    for idx, blk in enumerate(model.blocks):
        assert isinstance(blk, DilatedTcnBlock)
        out[f"blocks.{idx}.dw.weight"], out[f"blocks.{idx}.dw.bias"] = foldBnConvNumpy(blk.dw, blk.bn1)
        out[f"blocks.{idx}.pw.weight"], out[f"blocks.{idx}.pw.bias"] = foldBnConvNumpy(blk.pw, blk.bn2)
    out["head.weight"] = np.ascontiguousarray(model.head.weight.detach().cpu().numpy().astype(np.float32))
    out["head.bias"] = np.ascontiguousarray(model.head.bias.detach().cpu().numpy().astype(np.float32))
    return out


@torch.no_grad()
def _evalOrnamentStreams(
    model: OrnamentCadenzaTcnModel,
    valChunks: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logs: list[np.ndarray] = []
    tgts: list[np.ndarray] = []
    for f, y in valChunks:
        logits = model(torch.from_numpy(f[None, :, :]))[0].numpy()
        logs.append(logits)
        tgts.append(y)
    return np.vstack(logs), np.concatenate(tgts)


_ORN_CLASS_NAMES: tuple[str, ...] = ("norm", "grace", "arp", "cad", "trill", "mord_turn")


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(4041)
    rng = np.random.default_rng(4041)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    streams, holdouts = collectOrnamentDataset()
    pieces = sorted({s[0].split("#s")[0] for s in streams})
    print(
        f"[OrnamentCadenza TCN E-H4] Non-holdout pieces={len(pieces)}, streams={len(streams)} | Holdouts excluded={len(holdouts)}",
        flush=True,
    )
    if len(pieces) < 30:
        raise RuntimeError(f"Insufficient pieces for OrnamentCadenza TCN: {len(pieces)}")

    perm = rng.permutation(len(pieces))
    nValPieces = max(20, int(round(0.12 * len(pieces))))
    valPieces = {pieces[int(i)] for i in perm[:nValPieces]}
    trainStreams = [s for s in streams if s[0].split("#s")[0] not in valPieces]
    valStreams = [s for s in streams if s[0].split("#s")[0] in valPieces]
    assert not ({s[0].split("#s")[0] for s in trainStreams} & {s[0].split("#s")[0] for s in valStreams}), "Work-level split leakage!"

    sWeights = np.zeros(len(trainStreams), dtype=np.float64)
    for i, (_, evs, _, _) in enumerate(trainStreams):
        hasOrn = any(e[2] > 0 for e in evs)
        sWeights[i] = math.sqrt(float(len(evs))) * (2.5 if hasOrn else 1.0)
    sWeights /= sWeights.sum()

    rngVal = np.random.default_rng(999)
    valChunks: list[tuple[np.ndarray, np.ndarray]] = []
    for _, evs, bnds, bpm in valStreams:
        for aug in (False, True):
            f, y = _synthesizeOrnamentStageSequence(evs[:384], bnds, bpm, rngVal, augment=aug)
            if len(y) >= 16:
                valChunks.append((f, y))

    model = OrnamentCadenzaTcnModel(inCh=ORNAMENT_PRIOR_FEATURE_DIM, hid=52, dilations=ORNAMENT_PRIOR_DILATIONS)
    nParams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    nEpochs = 28
    stepsPerEpoch = 65
    batchSize = 20
    chunkLen = 192
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=nEpochs, eta_min=1e-4)
    ceRaw = nn.CrossEntropyLoss(weight=torch.tensor([0.70, 2.2, 2.2, 2.0, 2.2, 2.4], dtype=torch.float32), reduction="none")

    bestLoss = float("inf")
    bestState: dict[str, torch.Tensor] | None = None
    for ep in range(1, nEpochs + 1):
        model.train()
        for _ in range(stepsPerEpoch):
            xs = np.zeros((batchSize, chunkLen, ORNAMENT_PRIOR_FEATURE_DIM), dtype=np.float32)
            ys = np.zeros((batchSize, chunkLen), dtype=np.int64)
            vm = np.zeros((batchSize, chunkLen), dtype=np.float32)
            idxs = rng.choice(len(trainStreams), size=batchSize, p=sWeights)
            for bi, sIdx in enumerate(idxs):
                _, evs, bnds, bpm = trainStreams[int(sIdx)]
                s0 = int(rng.integers(0, max(1, len(evs) - chunkLen + 1)))
                sub = evs[s0 : s0 + chunkLen]
                f, y = _synthesizeOrnamentStageSequence(sub, bnds, bpm, rng, augment=True)
                k = min(chunkLen, len(f))
                xs[bi, :k] = f[:k]
                ys[bi, :k] = y[:k]
                vm[bi, :k] = 1.0
            opt.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(xs))
            vmT = torch.from_numpy(vm).reshape(-1)
            loss = (ceRaw(logits.reshape(-1, 6), torch.from_numpy(ys).reshape(-1)) * vmT).sum() / vmT.sum().clamp_min(1.0)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite OrnamentCadenza TCN loss at epoch {ep}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        vLog, vTgt = _evalOrnamentStreams(model, valChunks)
        valCe = float(nn.CrossEntropyLoss()(torch.from_numpy(vLog), torch.from_numpy(vTgt)).item())
        valAcc = float(np.mean(np.argmax(vLog, axis=1) == vTgt))
        if valCe < bestLoss:
            bestLoss = valCe
            bestState = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, nEpochs):
            print(
                f"  ep {ep:2d}/{nEpochs} | val_ce={valCe:.4f} | val_acc={valAcc*100:.2f}% | "
                f"{formatPerClassF1(np.argmax(vLog, axis=1), vTgt, _ORN_CLASS_NAMES)} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    assert bestState is not None
    model.load_state_dict(bestState)
    vLog, vTgt = _evalOrnamentStreams(model, valChunks)
    temp, priorBias = calibrateMulticlassTempAndBias(vLog, vTgt, numClasses=6)
    with torch.no_grad():
        model.head.bias.add_(torch.from_numpy(priorBias).to(model.head.bias.dtype))
    vCal = (vLog + priorBias[None, :]) / temp
    valCeCal = float(nn.CrossEntropyLoss()(torch.from_numpy(vCal), torch.from_numpy(vTgt)).item())
    valAccCal = float(np.mean(np.argmax(vCal, axis=1) == vTgt))
    print(
        f"[OrnamentCadenza TCN Calib] T={temp} bias={np.round(priorBias, 3).tolist()} | "
        f"val_ce={bestLoss:.4f}->{valCeCal:.4f} | val_acc={valAccCal*100:.2f}% | "
        f"{formatPerClassF1(np.argmax(vCal, axis=1), vTgt, _ORN_CLASS_NAMES)}",
        flush=True,
    )

    outPath = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH
    outPath.parent.mkdir(parents=True, exist_ok=True)
    payload = exportFoldedOrnamentTcn(model)
    valCounts = np.bincount(vTgt, minlength=6).astype(np.float64)
    logPriors = np.log(np.clip(valCounts / max(1.0, float(valCounts.sum())), 1e-4, 1.0)).astype(np.float32)
    payload["meta_dilations"] = np.asarray(ORNAMENT_PRIOR_DILATIONS, dtype=np.int32)
    payload["meta_temperature"] = np.asarray([temp], dtype=np.float32)
    payload["meta_log_class_priors"] = logPriors
    payload["meta_val_acc"] = np.asarray([valAccCal], dtype=np.float32)
    payload["meta_params"] = np.asarray([nParams], dtype=np.int32)
    np.savez(str(outPath), **payload)
    if outPath.stat().st_size >= 80 * 1024:
        np.savez_compressed(str(outPath), **payload)
    print(
        f"[OrnamentCadenza TCN Saved] {outPath} ({outPath.stat().st_size/1024:.1f} KB) | "
        f"params={nParams:,} | {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
